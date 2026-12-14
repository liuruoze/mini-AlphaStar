#!/usr/bin/env python3
"""无限重启 supervisor：卡死就记现场、杀掉、重跑。

为什么需要它（2026-11-23，DS+HY）：
  看门狗装在 batch server **进程内**，它只能覆盖"主线程卡住、守护线程还能跑"。
  如果整个进程冻死（所有线程陷在 C 层），进程内取证全部失效——#6 当时
  faulthandler 一条栈都没打出来，很可能就是这种。所以需要**进程外**的第三只眼。

它做三件事：
  1. 每 SUP_CHECK 秒看一次心跳文件；超过 SUP_HB_STALE 秒没更新 → 判定僵死；
  2. 判定僵死后，从**外部**抓四份证据（心跳停 / SM 利用率 / 进程状态 / GPU 进程表）；
  3. 杀掉整个进程组，换一个带时间戳的目录重跑，把每次尝试记进 sup_index.txt。

用法：
  setsid nohup python experiments/rl/sup_loop.py > /tmp/sup.log 2>&1 &

环境变量：
  SUP_SECS      每轮时长（秒），默认 3000
  SUP_PAR/SUP_ACT  并行 Worker 数 / 每 Worker 的 actor 数，默认 15 / 2
  SUP_MAX       最多尝试几次（0=无限），默认 0
  SUP_CHECK     心跳检查间隔（秒），默认 30
  SUP_HB_STALE  v_steps 多久没涨 / 心跳多久没更新判僵死（秒），默认 180
  SUP_STOP_ON_OK  正常结束（rc=0）就停，默认 0（诱捕模式：一直重跑）
  MAS_RL_INIT_MODEL  透传给 _soak_run.sh
  SUP_RESUME   none/weights/metered/full 四档续训（默认 none）
"""
import datetime
import io
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_DIR = os.path.join(ROOT, "log")
RUNNER = os.path.join(ROOT, "experiments", "_soak_run.sh")

SECS = os.environ.get("SUP_SECS", "3000")
PAR = os.environ.get("SUP_PAR", "15")
ACT = os.environ.get("SUP_ACT", "2")
MAX_ATTEMPTS = int(os.environ.get("SUP_MAX", "0"))
STOP_ON_OK = os.environ.get("SUP_STOP_ON_OK", "0") == "1"
CHECK = float(os.environ.get("SUP_CHECK", "30"))
HB_STALE = float(os.environ.get("SUP_HB_STALE", "180"))

# HY_RESUME_SUP: 三档续训开关
#   none(默认)=每轮从SL冷启动; weights=续权重; metered=权重+计量; full=完整(含optimizer)
RESUME = os.environ.get("SUP_RESUME", "none").strip().lower()
if RESUME not in ("none", "weights", "metered", "full"):
    print("[sup] 非法 SUP_RESUME=%r，回落 none" % RESUME, flush=True)
    RESUME = "none"
SL_WEIGHT = os.environ.get("MAS_RL_INIT_MODEL", "")  # 档none的基线SL权重
CKPT_GLOB = "rl_*.pth"  # PS存盘前缀（排除 .meta.json / .opt.pth）
# HY_RESUME_SUP: 续训状态用**固定路径**，不与 checkpoint 文件名绑定，
# 避免"选到新ckpt但opt/meta还是旧的"错配。PS 每次存盘也会更新固定meta。
RESUME_META_FIXED = os.path.join(ROOT, "model", "resume_state.meta.json")
RESUME_OPT_FIXED = os.path.join(ROOT, "model", "resume_state.opt.pth")


def _stamp():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _read_meta_field(meta_path, key, default):
    """HY_RESUME_SUP: 安全读 meta 字段；损坏返回 default。"""
    try:
        import json as _j
        with io.open(meta_path, "r", encoding="utf-8") as _f:
            return _j.load(_f).get(key, default)
    except Exception:
        return default


def _latest_resume_assets():
    """HY_RESUME_SUP: 找最新的 checkpoint + meta + opt（按 mtime）。返回 (ckpt, meta, opt) 或 (None,None,None)。"""
    import glob as _g
    model_dir = os.path.join(ROOT, "model")
    cands = []
    for p in _g.glob(os.path.join(model_dir, CKPT_GLOB)):
        if p.endswith(".meta.json") or p.endswith(".opt.pth"):
            continue
        try:
            cands.append((os.path.getmtime(p), p))
        except Exception:
            pass
    if not cands:
        return None, None, None
    cands.sort(reverse=True)
    ckpt = cands[0][1]
    meta = ckpt + ".meta.json"
    opt = ckpt + ".opt.pth"
    return ckpt, (meta if os.path.exists(meta) else ""), (opt if os.path.exists(opt) else "")


def _sh(cmd, timeout=8):
    """跑一条外部命令，失败返回说明字符串而不是抛异常。"""
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout, check=False)
        return r.stdout.decode("utf-8", "replace").strip()
    except Exception as e:                     # noqa: BLE001
        return "<失败: %r>" % (e,)


def _group_pids(pgid):
    """取出该进程组里的所有 pid（外部读 /proc，不依赖 psutil）。"""
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % name) as f:
                fields = f.read().split()
            # stat 的第 5 个字段是 pgrp（字段 1 是 pid，2 是 comm，可能含空格）
            if int(fields[4]) == pgid:
                pids.append(int(name))
        except Exception:
            pass
    return pids


def capture(tag, reason, pgid):
    """抓四份证据，写进该轮目录下的 ext_evidence/。"""
    base = os.path.join(LOG_DIR, "soak_" + tag)
    out = os.path.join(base, "ext_evidence")
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "reason.txt"), "w") as f:
        f.write("时间: %s\n原因: %s\n进程组: %s\n" % (_stamp(), reason, pgid))

    with open(os.path.join(out, "gpu.csv"), "w") as f:
        f.write("# 四张卡：利用率 + 显存\n")
        f.write(_sh(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                     "--format=csv,noheader"]) + "\n")
        f.write("\n# 谁在这张卡上\n")
        f.write(_sh(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
                     "--format=csv,noheader"]) + "\n")

    pids = _group_pids(pgid)
    with open(os.path.join(out, "procs.txt"), "w") as f:
        f.write("进程组 %s 共 %d 个进程\n\n" % (pgid, len(pids)))
        f.write(_sh(["ps", "-o", "pid,ppid,stat,etime,wchan:32,args", "-g", str(pgid)]) + "\n")
        for pid in pids[:40]:
            try:
                with open("/proc/%d/status" % pid) as pf:
                    head = [next(pf) for _ in range(12)]
                with open("/proc/%d/stat" % pid) as sf:
                    st = sf.read().split()
                f.write("\n==== pid %d  state=%s  threads=%s  rss_pages=%s\n"
                        % (pid, st[2], st[19], st[23]))
                f.write("".join(head))
            except Exception:
                pass

    print("[sup] 证据已写入 %s" % out, flush=True)
    return out


def main():
    # [guard][DS三次] supervisor 启动时校验 loss profile，拿不到就拒绝启动
    _lp = os.environ.get("MAS_RL_LOSS_PROFILE", "").strip().lower()
    if _lp not in ("minimal", "official"):
        print("[sup] MAS_RL_LOSS_PROFILE 必须是 minimal|official（当前=%r）。"
              "supervisor 拒绝启动，避免无限重启一个必定失败的任务。" % _lp, flush=True)
        return 2
    if not os.path.exists(RUNNER):
        print("[sup] 找不到 %s" % RUNNER, flush=True)
        return 2
    os.makedirs(LOG_DIR, exist_ok=True)
    index = os.path.join(LOG_DIR, "sup_index.txt")

    attempt = 0
    fast_fail = 0   # [DS三次] 连续快速失败计数（疑似配置错误）
    while True:
        attempt += 1
        if MAX_ATTEMPTS and attempt > MAX_ATTEMPTS:
            print("[sup] 已达上限 %d 次，退出" % MAX_ATTEMPTS, flush=True)
            return 0

        tag = "sup_%s_%02d" % (_stamp(), attempt)
        print("[sup] 第 %d 次启动 tag=%s secs=%s par=%s act=%s"
              % (attempt, tag, SECS, PAR, ACT), flush=True)

        env = dict(os.environ)
        env.setdefault("SUP_TAG", tag)
        # HY_RESUME_SUP: 按档位设置续训环境变量
        env["MAS_RESUME_MODE"] = RESUME
        env["MAS_RESUME_ROUND"] = str(attempt)
        if RESUME in ("weights", "metered", "full"):
            ckpt, _ckpt_meta, _ckpt_opt = _latest_resume_assets()
            if ckpt:
                env["MAS_RL_INIT_MODEL"] = ckpt
                print("[sup] 续训权重: %s" % os.path.basename(ckpt), flush=True)
            elif SL_WEIGHT:
                env["MAS_RL_INIT_MODEL"] = SL_WEIGHT
                print("[sup] 无 checkpoint，回落 SL 权重: %s" % SL_WEIGHT, flush=True)
            # 用固定路径读写续训状态（与ckpt名解耦，避免错配）
            _meta = RESUME_META_FIXED
            _opt = RESUME_OPT_FIXED
            if RESUME in ("metered", "full") and os.path.exists(_meta):
                env["MAS_RESUME_META"] = _meta
                env["MAS_RESUME_BASE_STEPS"] = str(
                    int(_read_meta_field(_meta, "total_steps", 0)))
                env["MAS_RESUME_BASE_WALL"] = str(
                    float(_read_meta_field(_meta, "total_wall_time_sec", 0)))
                env["MAS_RESUME_BASE_UPDATES"] = str(
                    int(_read_meta_field(_meta, "total_optimizer_updates", 0)))
                print("[sup] 续训计量基线: steps=%s"
                      % env["MAS_RESUME_BASE_STEPS"], flush=True)
            if RESUME == "full" and os.path.exists(_opt):
                env["MAS_RESUME_OPT"] = _opt
            # 输出回固定路径（PS写meta、父进程退出写opt）
            env["MAS_RESUME_META_OUT"] = _meta
            env["MAS_RESUME_OPT_OUT"] = _opt
        else:
            if SL_WEIGHT:
                env["MAS_RL_INIT_MODEL"] = SL_WEIGHT
        proc = subprocess.Popen(
            ["bash", RUNNER, tag, SECS, "1", PAR, ACT, "1"],
            cwd=ROOT, env=env, preexec_fn=os.setsid)

        hb = os.path.join(LOG_DIR, "soak_" + tag, "heartbeat.txt")
        # ⚠️ 只看心跳文件的 mtime 是**错的**：心跳由**父进程**写，batch server 停摆时
        # 父进程照写，只是 v_steps 不再增长（这正是 #6 的形态：actor 全停但进程全活）。
        # 所以主判据是 **v_steps 是否还在涨**，mtime 只作"父进程也冻住"的兜底。
        stall_reason = ""
        t0 = time.time()
        last_v, last_change, last_mtime = None, time.time(), time.time()
        while proc.poll() is None:
            time.sleep(CHECK)
            if proc.poll() is not None:
                break
            if not os.path.exists(hb):
                if time.time() - t0 > HB_STALE * 3:
                    stall_reason = "心跳文件在 %.0fs 后仍未创建" % (time.time() - t0)
                    break
                continue

            mt = os.path.getmtime(hb)
            if mt != last_mtime:
                last_mtime = mt
            # 读最后一行里的 v_steps
            try:
                with open(hb, "rb") as f:
                    f.seek(0, os.SEEK_END)
                    f.seek(max(0, f.tell() - 4096))
                    tail = f.read().decode("utf-8", "replace").strip().splitlines()
                v = None
                for line in reversed(tail):
                    if "v_steps=" in line:
                        v = line.split("v_steps=")[1].split()[0]
                        break
            except Exception:
                v = None

            if v is not None and v != last_v:
                last_v, last_change = v, time.time()

            # 训练到点后 v_steps 会自然停住（不是僵死），所以要按 SECS 区分：
            # SECS 之前 → 停住就是卡死；SECS 之后 → 只是收尾，给一段宽限再强杀。
            _elapsed = time.time() - t0
            _train_done = _elapsed > float(SECS) + 120
            if _train_done:
                if _elapsed > float(SECS) + 600:
                    stall_reason = "收尾超过 600s 仍未退出（训练已结束 %.0fs）" % (float(SECS),)
                    break
                continue
            if time.time() - last_change > HB_STALE:
                stall_reason = ("v_steps 停在 %s 已 %.0fs（阈值 %.0fs）"
                                % (last_v, time.time() - last_change, HB_STALE))
                break
            if time.time() - last_mtime > HB_STALE * 2:
                stall_reason = "心跳文件 %.0fs 未更新（父进程可能也冻住）" % (time.time() - last_mtime)
                break

        if stall_reason:
            print("[sup] 外部判定僵死：%s" % stall_reason, flush=True)
            try:
                capture(tag, stall_reason, os.getpgid(proc.pid))
            except Exception as e:             # noqa: BLE001
                print("[sup] 取证失败: %r" % (e,), flush=True)
            # 先 TERM 再 KILL，给 python 一次写日志的机会
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            for _ in range(20):
                if proc.poll() is not None:
                    break
                time.sleep(1)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        rc = proc.wait()
        dur = time.time() - t0
        # 把退出码翻译成人话，否则 rc=72（spawn 超时）会被误读成"正常结束"。
        _rc_note = {72: "spawn 启动超时（看门狗 killpg）",
                    124: "shell 硬超时",
                    143: "被 SIGTERM（外部终止或硬超时）",
                    70: "进程内看门狗判定僵死"}.get(rc, "")
        with open(index, "a") as f:
            _note = stall_reason or _rc_note or ("正常结束" if rc == 0 else "异常退出")
            f.write("%s  attempt=%d  tag=%s  rc=%s  dur=%.0fs  %s\n"
                    % (_stamp(), attempt, tag, rc, dur, _note))
        print("[sup] 第 %d 次结束 rc=%s 用时 %.0fs %s"
              % (attempt, rc, dur, ("（" + stall_reason + "）") if stall_reason else ""),
              flush=True)
        # 诱捕模式（默认）一直重跑；接真实训练时用 SUP_STOP_ON_OK=1，
        # 正常跑完就退出，只在僵死（rc=70 / 外部判定）后才重启。
        if rc == 0 and STOP_ON_OK:
            print("[sup] 正常结束且 SUP_STOP_ON_OK=1，不再重启", flush=True)
            return 0

        # [DS三次] 连续快速失败熔断：配置错误（如未设 profile）会让 _soak_run.sh 秒退，
        # 没有熔断会每秒重启几十次、刷爆日志。3 次 <10s 失败 → 中止。
        if rc != 0 and dur < 10:
            fast_fail += 1
            if fast_fail >= 3:
                print("[sup] 连续 %d 次在 10s 内失败（rc=%s），疑似配置错误；"
                      "中止重启，避免刷爆日志。请检查 MAS_RL_LOSS_PROFILE 等变量。"
                      % (fast_fail, rc), flush=True)
                return 3
            time.sleep(60)   # 退避，不要 spin
        else:
            fast_fail = 0


if __name__ == "__main__":
    sys.exit(main())
