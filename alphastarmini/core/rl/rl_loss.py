#!/usr/bin/env python
# -*- coding: utf-8 -*-

"Library for RL losses."

# modified from AlphaStar pseudo-code
import os
import traceback
import collections
import itertools
import gc

import numpy as np

import torch
import torch.nn.functional as F  # [s2]
import torch.nn as nn

from alphastarmini.core.rl.rl_utils import Trajectory
from alphastarmini.core.rl.action import ArgsActionLogits
from alphastarmini.core.rl.action import ArgsAction

from alphastarmini.core.rl import rl_algo as RA
from alphastarmini.core.rl import rl_utils as RU
from alphastarmini.core.rl import pseudo_reward as PR

from alphastarmini.lib import utils as L

from alphastarmini.lib.hyper_parameters import Arch_Hyper_Parameters as AHP
from alphastarmini.lib.hyper_parameters import StarCraft_Hyper_Parameters as SCHP
from alphastarmini.lib.hyper_parameters import Label_Size as LS
from alphastarmini.lib.hyper_parameters import Scalar_Feature_Size as SFS


__author__ = "Ruo-Ze Liu"

# ---- 第 84 轮（DS，#51）：调试打印必须门控 ----
# 原实现是三处 `print(...) if 1 else None`，即**无条件打印**。
# 实测：一次 4 分钟、4 actor 的冒烟产生 14,213 行日志（约 60 行/秒），
# 其中 6,300 行是同一个 `selected_mask` 张量的续行 —— 心跳、episode、loss 全被淹没，
# 出问题时根本没法读日志。loss 值本身已经写进 tensorboard，屏幕打印只在调试时需要。
#   MAS_RL_DEBUG=1  -> 恢复原有逐张量打印
_RL_DEBUG = os.environ.get("MAS_RL_DEBUG", "0") == "1"
# 2026-11-16 设计裁定 #2：只读诊断开关，默认关闭；打开只打印、不改 loss。
_RL_VS_DIAG = os.environ.get("MAS_RL_VS_DIAG", "0") == "1"
# [ADV PROBE 12-04] 只读: reward/value/advantage 分布与符号
_ADV_PROBE = os.environ.get("MAS_ADV_PROBE", "0") == "1"
_ADV_PROBE_N = [0]
_ADV_PROBE_EVERY = int(os.environ.get("MAS_ADV_PROBE_EVERY", "20") or 20)

debug = False
_VTRACE_LAM_PRINTED = False  # [只读打印] VTrace lambda一次性 observed
_ADV_CENTER = os.environ.get("MAS_ADV_CENTER") == "1"  # [DS建议] advantage零均值化(防策略锐化)

# ---- 2026-11-16 设计裁定 #3：FIELDS_WEIGHT 默认值不动，开放 A/B 入口 ----
# 历史依据（`.workbuddy/memory/2026-11-02.md`）：delay 头有梯度但两个 FIELDS_WEIGHT
# 数组的索引 1 都是 0，即 delay 只被熵项顺带训练、从未被策略梯度训练；
# 而 delay 决定 step_mul（决策频率）。原文标为"既有设计问题，值得上游关注"，
# 未给设计依据；units=0.01 同样无出处。
# 裁定：不擅自改默认（会同时改变 V-trace 与 KL 的语义），但把两组权重环境变量化，
# 默认逐位等于原值，后续可用 MAS_RL_FIELDS_W1 / MAS_RL_FIELDS_W2 做单变量 A/B。
# 格式：逗号分隔 6 个数，顺序 action_type,delay,queue,units,target_unit,target_location。
def _read_fields_weight(env_name, default):
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return list(default)
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != len(default):
            raise ValueError("需要 %d 个数" % len(default))
        print("[rl_loss] %s = %s（覆盖默认 %s）" % (env_name, vals, default), flush=True)
        return vals
    except Exception as e:
        raise RuntimeError("%s 格式错误（应 6 个逗号分隔数）: %r" % (env_name, e))


FIELDS_WEIGHT_1 = _read_fields_weight("MAS_RL_FIELDS_W1", [1, 0, 1, 0.01, 1, 1])
FIELDS_WEIGHT_2 = _read_fields_weight("MAS_RL_FIELDS_W2", [1, 0, 1, 1, 1, 1])

def _read_costs_w():
    # [costsw] 默认 (10,5) 保持历史（用户当年实测有效的主动偏离）；
    # =official 时用 AlphaStar 官方附件 detailed-architecture.txt:201 的 (1,10)。
    _m = os.environ.get("MAS_RL_COSTS_W", "").strip().lower()
    if _m in ("official", "alpha", "1"):
        print("[costsw] WINLOSS_BASELINE_COSTS = (1.0, 10.0) 官方值", flush=True)
        return (1.0, 10.0, "winloss_baseline")
    print("[costsw] WINLOSS_BASELINE_COSTS = (10.0, 5.0) 历史默认", flush=True)
    return (10.0, 5.0, "winloss_baseline")

WINLOSS_BASELINE_COSTS = _read_costs_w()

ACTION_FIELDS = [
    'action_type',  
    'delay',
    'queue',
    'units',
    'target_unit',
    'target_location',
]


def filter_by_for_lists(action_fields, target_list, device):
    return torch.cat([getattr(b, action_fields).to(device) for a in target_list for b in a], dim=0)


def filter_by_for_masks(action_fields, target_mask, device):
    return torch.tensor(target_mask, device=device)[:, :, ACTION_FIELDS.index(action_fields)]


def entropy_loss(target_logits, trajectories, selected_mask, entity_mask):
    """Computes the entropy loss for a set of logits."""

    device = target_logits.action_type.device
    mask = torch.tensor(trajectories.masks, device=device)
    unit_type_entity_mask = torch.tensor(np.array(trajectories.unit_type_entity_mask), dtype=torch.float32, device=device)
    [selected_mask, entity_mask, unit_type_entity_mask] = [x.view(-1, x.shape[-1]) for x in [selected_mask, entity_mask, unit_type_entity_mask]]

    loss = 0 
    for i, field in enumerate(ACTION_FIELDS):  
        x = get_kl_or_entropy(target_logits, field, RA.entropy, mask, selected_mask, entity_mask, unit_type_entity_mask)
        loss = loss + x * FIELDS_WEIGHT_2[i]
        del x

    del mask, unit_type_entity_mask, selected_mask, entity_mask

    return loss


def pad_teacher_units_logits(t_logits, entity_num_tensor, device):
    """把 teacher 的 units logits 从 `max_selected` 宽补到 `max_selected + 1` 宽。

    FIX(第12轮 缺陷③): 真实 SL 模型的 `units` logits 是 `[B, 12, 128]`
    （`forward` 的输出），而 `rl_unroll -> mimic_forward` 的 target 是 `[B, 13, 128]`。
    KL 要比较两个**同宽**的分布，否则 `get_kl_or_entropy` 里
        logit.view(seq*batch, max_selected+1, max_entities)
    对 12 宽的那个必然报 `invalid for input of size 98304`（=64*12*128）。

    第 11 轮已用真实 SL 权重实测确认：`units (1, 12, 128)` vs target 的 13。

    补的那一列语义与 `change_units_and_logits`（rl_loss.py:333）保持一致：
      在 entity_num 指向的"有效实体"位置填 0，其余填 -1e9。
    这样 padding 位置上 target 与 teacher 的 log_softmax 都只落在有效实体上，KL 才有意义。
    **不能简单补零** —— target 那一列是 -1e9 量级的极端值，补零会让 KL 爆掉。
    """
    if t_logits.dim() != 3 or t_logits.shape[1] != AHP.max_selected:
        # 已经是 13 宽（调用方提前补过）或形状不符：原样返回，不重复补
        return t_logits

    B = int(t_logits.shape[0])
    en = entity_num_tensor.reshape(-1).long().to(device)
    if en.shape[0] != B:
        # 长度对不上时不硬补（宁可让下游报形状错，也不静默错位）
        print("[pad_teacher_units] entity_num 长度 %d 与 batch %d 不符，跳过 padding"
              % (en.shape[0], B))
        return t_logits

    # ⚠️ 必须用非 in-place 的 clamp，不能用 clamp_：
    #    `en` 来自 `entity_num_tensor.reshape(-1).long().to(device)`，
    #    当元素已在目标 device 且 dtype 已匹配时，`.reshape`/`.long`/`.to` 都**可能返回同一个张量**
    #    （不拷贝），此时 `clamp_` 会就地改写调用方的 `entity_num`。
    #    合法值（≤127）虽不受影响，但会把异常值静默夹住、掩盖上游数据问题。
    onehot = torch.zeros(B, AHP.max_entities, device=device)
    onehot.scatter_(1, en.unsqueeze(1).clamp(0, AHP.max_entities - 1), 1.0)
    pad = ((onehot - 1.0) * 1e9).unsqueeze(1)          # [B, 1, max_entities]
    return torch.cat([t_logits, pad], dim=1)           # [B, 12+1, max_entities]


def human_policy_kl_loss(target_logits, trajectories, selected_mask, entity_mask):
    """Computes the KL loss to the human policy."""

    device = target_logits.action_type.device
    mask = torch.tensor(trajectories.masks, device=device)
    unit_type_entity_mask = torch.tensor(np.array(trajectories.unit_type_entity_mask), dtype=torch.float32, device=device)
    [selected_mask, entity_mask, unit_type_entity_mask] = [x.view(-1, x.shape[-1]) for x in [selected_mask, entity_mask, unit_type_entity_mask]]

    loss = 0  
    loss_dict = {}
    for i, field in enumerate(ACTION_FIELDS):
        t_logits = filter_by_for_lists(field, trajectories.teacher_logits, device) 
        if field == "units":
            # FIX(第12轮 缺陷③)：teacher 从 forward 来是 12 宽，target 是 13 宽，必须先补齐
            t_logits = pad_teacher_units_logits(
                t_logits, torch.tensor(trajectories.entity_num, device=device), device)
        x = get_kl_or_entropy(target_logits, field, RA.kl, mask, selected_mask, entity_mask, unit_type_entity_mask, t_logits)
        x = x * FIELDS_WEIGHT_2[i]

        loss = loss + x
        loss_dict[field] = x.item()
        del x, t_logits

    del mask, unit_type_entity_mask, selected_mask, entity_mask

    return loss, loss_dict


def get_kl_or_entropy(target_logits, field, func, mask, selected_mask, entity_mask, unit_type_entity_mask, t_logits=None):
    logits = getattr(target_logits, field)
    logits = logits.view(AHP.sequence_length * AHP.learner_batch_size, *tuple(logits.shape[2:]))
    all_logits = [logits]
    if t_logits is not None:
        all_logits.append(t_logits)

    if field == "units":
        #all_logits = [change_units_logits(logit, select_units_num, entity_nums) for logit in all_logits]
        # 【更正 第10轮】这里第 9 轮被我改成了 AHP.max_selected（12），**是错的，已回滚**。
        # 依据：`rl_unroll` 走 `action_logits_on_actions_for_unroll -> mimic_forward`，
        # 它输出的 units logits 本来就是 `max_selected + 1`（13）宽 —— 比 forward 的 12 宽多一列。
        # 证据：用 12 去 view 时报 `invalid for input of size 106496` = 64 * 13 * 128，
        # 说明张量里确实是 13 列。
        # 第 9 轮之所以判定"这是缺陷"，是因为我给 teacher_logits 的占位只有 12 宽，
        # 于是 `[logit.view(64,13,128) for logit in all_logits]` 里第二个元素炸了。
        # **那是我的测试数据不对，不是既有代码的问题。**
        max_selected = AHP.max_selected + 1
        all_logits = [logit.view(AHP.sequence_length * AHP.learner_batch_size, max_selected, AHP.max_entities) for logit in all_logits]
    elif field == "target_unit":
        all_logits = [logit.view(AHP.sequence_length * AHP.learner_batch_size * 1, AHP.max_entities) for logit in all_logits]     
    elif field == "target_location":
        all_logits = [logit.view(AHP.sequence_length * AHP.learner_batch_size, SCHP.world_size * SCHP.world_size) for logit in all_logits]

    if field == "units":
        x = func(all_logits, selected_mask, entity_mask.unsqueeze(-2), unit_type_entity_mask.unsqueeze(-2))
        x = x.sum(dim=-2)
    else:
        if field == "target_unit":
            x = func(all_logits, entity_mask=entity_mask, unit_type_entity_mask=unit_type_entity_mask)
        else:
            x = func(all_logits)
    x = x.sum(dim=-1)
    if t_logits is None:
        x = x / torch.log(torch.tensor(logits.shape[-1], dtype=torch.float32, device=logits.device))     # Normalize by actions available.

    mask = mask[:, :, ACTION_FIELDS.index(field)].view(-1, 1)
    x = torch.mean(x * mask)

    del logits, t_logits, all_logits, mask, selected_mask, entity_mask, unit_type_entity_mask

    return x


def human_policy_kl_loss_action(target_logits, trajectories):

    device = target_logits.action_type.device
    seconds = torch.tensor(trajectories.game_loop, device=device).view(AHP.sequence_length * AHP.learner_batch_size) / 22.4
    flag = seconds < (4 * 60)  # the first 4 minutes
    i = 0  # index for action_type
    field = ACTION_FIELDS[i]  # action_type
    mask = torch.tensor(trajectories.masks, device=device)[:, :, i].view(-1, 1)

    logits = getattr(target_logits, field) 
    logits = logits.view(AHP.sequence_length * AHP.learner_batch_size, *tuple(logits.shape[2:]))
    t_logits = filter_by_for_lists(field, trajectories.teacher_logits, device) 

    kl = RA.kl([logits, t_logits]).sum(dim=-1) * flag
    kl = torch.mean(kl * mask)

    del seconds, flag, mask, logits, t_logits

    return kl


def human_policy_kl_loss_doctrine(target_logits, trajectories):  # [s0]
    """[s0] doctrine KL: same as action version but NO 4-min time window."""
    device = target_logits.action_type.device
    i = 0
    field = ACTION_FIELDS[i]
    mask = torch.tensor(trajectories.masks, device=device)[:, :, i].view(-1, 1)
    logits = getattr(target_logits, field)
    logits = logits.view(AHP.sequence_length * AHP.learner_batch_size, *tuple(logits.shape[2:]))
    t_logits = filter_by_for_lists(field, trajectories.teacher_logits, device)
    kl = RA.kl([logits, t_logits]).sum(dim=-1)  # [s0] no flag
    kl = torch.mean(kl * mask)
    del mask, logits, t_logits
    return kl


def human_policy_ce_doctrine(target_logits, trajectories):  # [s2]
    """[s2] CE against expert action id (teacher argmax). Only active on steps
    where doctrine bias changed teacher argmax away from student argmax."""
    i = 0
    field = ACTION_FIELDS[i]
    B, T = AHP.learner_batch_size, AHP.sequence_length
    logits = getattr(target_logits, field).view(B * T, -1)
    t_logits = filter_by_for_lists(field, trajectories.teacher_logits, logits.device)
    t_arg = t_logits.argmax(dim=-1)
    s_arg = logits.detach().argmax(dim=-1)
    active = (t_arg != s_arg).float()  # only doctrine-changed steps
    if active.sum().item() == 0:
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits, t_arg, reduction="none")
    mask = torch.tensor(trajectories.masks, device=logits.device)[:, :, i].view(-1).float()
    return (ce * active * mask).sum() / active.sum().clamp_min(1.0)


def td_lambda_loss(baselines, rewards, trajectories, device, lambdas=0.8): 
    if os.environ.get("MAS_REWARD_PROBE","0")=="1":
        try:
            _r = rewards.reshape(-1).float()
            _non = int((_r != 0).sum())
            _nf = int(np.array(trajectories.is_final).sum())
            _printit = (_non > 0) or (_nf > 0)
            if _printit: print("[RPROBE] T=%d nonzero=%d is_final=%d last3=%s first_nonzero_idx=%s"
                  % (rewards.numel(), _non, _nf,
                     [round(float(x),3) for x in rewards.reshape(-1)[-3:].tolist()],
                     (torch.nonzero(_r).flatten()[:3].tolist() if _non else [])), flush=True)
        except Exception as _e:
            print("[RPROBE] err=%r" % (_e,), flush=True)

    discounts = ~np.array(trajectories.is_final[:-1], dtype=np.bool_)  # note, use '~' must ensure the type is bool
    discounts = torch.tensor(discounts, device=device)

    baselines = baselines
    rewards = rewards[:-1]  # rewards should be T_0 -> T_{n-1}

    with torch.no_grad():
        returns = RA.lambda_returns(baselines[1:], rewards, discounts, lambdas=lambdas)

    print('returns', returns) if debug else None
    print('baselines[0]', baselines[0]) if debug else None

    result = returns - baselines[:-1]
    if os.environ.get("MAS_EV_DIAG", "0") == "1":  # [ev] read-only value accuracy probe
        # [M4 16:10修正] 96.7% batch reward全0时var(returns)≈0,EV测的是时序自洽性非预测胜负
        # 只在 var(returns)>阈值 的batch上算EV;跳过的单独计数
        _r = returns.reshape(-1).float()
        _rv = float(_r.var(unbiased=False))
        if _rv > 0.05:
            _e = 1.0 - result.reshape(-1).float().var(unbiased=False) / max(_rv, 1e-8)
            print("[value] EV=%.4f rv=%.4f" % (float(_e), _rv), flush=True)
        else:
            print("[value] EV_SKIP rv=%.6f" % _rv, flush=True)
        # [M4 16:10建议2] 按game_loop分组看value,检测是否学成"时间越久越高"
        try:
            _bv = baselines[:-1].reshape(-1).float()
            _gl = torch.tensor(trajectories.game_loop, device=device).reshape(-1).float() / 22.4
            # 2026-12-07 修：game_loop 是 [T,B]，baselines[:-1] 是 [T-1,B]，长度恒不等。
            # 截到相同元素数（行主序下等价 t=0..T-2），修复后探针才真正输出。
            _gl = _gl[:_bv.numel()]
            if _gl.numel() == _bv.numel():
                _bins = [0, 120, 300, 600, 1e9]  # 秒: 0-2min/2-5min/5-10min/10min+
                _parts = []
                for _i in range(len(_bins)-1):
                    _m = (_gl >= _bins[_i]) & (_gl < _bins[_i+1])
                    if _m.sum().item() > 0:
                        _parts.append("%d-%ds:n=%d,v=%.3f" % (_bins[_i], _bins[_i+1], int(_m.sum()), float(_bv[_m].mean())))
                print("[VALUE-BY-TIME] " + " | ".join(_parts), flush=True)
        except Exception as _e:
            if not globals().get("_VBT_WARNED"):
                globals()["_VBT_WARNED"] = True
                print("[VALUE-BY-TIME] 探针异常（后续静默）: %r" % (_e,), flush=True)
    print('result', result) if debug else None

    del discounts, baselines, rewards, returns

    # ---- [P3 FIX] 按有效步数归一化，避免 padding 步稀释 value 梯度 ----
    # P3 padding 步 is_final=True、masks=0，其 result 恒为 0。
    # 若计入 mean 分母会稀释真实步的梯度（实测 3 真实 + 5 padding 时仅 43% 有效）。
    # 用 is_final 之前的位置数作有效步数；MAS_P3_FIX=0 时保持原行为便于对照。
    if os.environ.get("MAS_P3_FIX", "1") == "1":
        # [P3 FIX v2] 用 is_padding 而非 is_final：真实终局步(is_final=True,
        # is_padding=False)必须计入有效步数——它正是唯一带 reward 的步。
        # M4 验收指出 v1 用 ~is_final 会把真实终局步误剔除（尾段仅1步时100%丢梯度）。
        _valid = (~np.array(trajectories.is_padding[:-1], dtype=np.bool_)).astype(np.float32)
        _valid = torch.tensor(_valid, device=device)
        _n_valid = _valid.sum().clamp_min(1.0)
        td_lambda_loss = 0.5 * (torch.square(result) * _valid).sum() / _n_valid
    else:
        td_lambda_loss = 0.5 * torch.mean(torch.square(result))
    # [TD-LAMBDA PROBE] 只读:M4裁定的TDλ路径唯一可靠判据
    # valid=N/T 用原始有效步数(非clamp后),便于验证P3 v2(real=1段应为1/7且loss非零)
    if os.environ.get("MAS_TD_PROBE", "0") == "1":
        _vcount = int(_valid.sum().item()) if os.environ.get("MAS_P3_FIX", "1") == "1" else -1
        _total = int(_valid.numel()) if os.environ.get("MAS_P3_FIX", "1") == "1" else -1
        print("[TD-LAMBDA] loss_baseline=%.6e valid=%d/%d"
              % (float(td_lambda_loss.item()), _vcount, _total), flush=True)
    print('td_lambda_loss', td_lambda_loss.item()) if debug else None

    del result

    return td_lambda_loss


def get_baseline_hyperparameters():
    # Accroding to detailed_architecture.txt, baselines contains the following 5 items:
    # Thus BASELINE_COSTS_AND_REWARDS also have 5 entry
    # winloss_baseline_costs = (1.0, 10.0, "winloss_baseline") 
    winloss_baseline_costs = WINLOSS_BASELINE_COSTS

    # AlphaStar: The updates are computed similar to Winloss, except without UPGO, applied using Build Order baseline, and 
    # with relative weightings 4.0 for the policy and 1.0 for the baseline.
    build_order_baseline_costs = (4.0, 1.0, "build_order_baseline")

    # AlphaStar: The updates are computed similar to Winloss, except without UPGO, applied using Built Units baseline, 
    # and with relative weightings 6.0 for the policy and 1.0 for the baseline.
    built_units_baseline_costs = (6.0, 1.0, "built_units_baseline")

    # AlphaStar: The updates are computed similar to Winloss, except without UpGO, applied using Upgrades baseline, and 
    # with relative weightings 6.0 for the policy and 1.0 for the baseline.
    upgrades_baseline_costs = (6.0, 1.0, "upgrades_baseline")

    # AlphaStar: The updates are computed similar to Winloss, except without UPGO, applied using Effects baseline, and 
    # with relative weightings 6.0 for the policy and 1.0 for the baseline.
    effects_baseline_costs = (6.0, 1.0, "effects_baseline")

    # [pseudo_v2] 通过 MAS_RL_PSEUDO_V2 切换奖励来源（不新增baseline head，保持5路=模型5个head）
    # 旧 build_order/built_units 两路的 reward_name 换成 v2，复用同一个baseline网络
    _v2 = __import__("os").environ.get("MAS_RL_PSEUDO_V2", "0") == "1"
    if _v2:
        build_order_baseline_costs = (build_order_baseline_costs[0], build_order_baseline_costs[1],
                                      "build_order_baseline_v2")
        built_units_baseline_costs = (built_units_baseline_costs[0], built_units_baseline_costs[1],
                                      "built_units_baseline_v2")
    BASELINE_COSTS_AND_REWARDS = [winloss_baseline_costs, build_order_baseline_costs, built_units_baseline_costs,
                                  upgrades_baseline_costs, effects_baseline_costs]

    return BASELINE_COSTS_AND_REWARDS


def transpose_target_logits(target_logits):
    for i, field in enumerate(ACTION_FIELDS):  
        logits = getattr(target_logits, field) 
        #logits = logits.view(AHP.learner_batch_size, AHP.sequence_length, *tuple(logits.shape[1:]))
        logits = logits.transpose(0, 1).contiguous()
        logits = logits.view(AHP.sequence_length, AHP.learner_batch_size, *tuple(logits.shape[2:]))
        setattr(target_logits, field, logits)

    del logits
    return target_logits


def transpose_baselines(baseline_list):
    baselines = [baseline.view(AHP.learner_batch_size, AHP.sequence_length).transpose(0, 1).contiguous() for baseline in baseline_list]
    return baselines


def transpose_sth(x):
    x = x.view(AHP.learner_batch_size, AHP.sequence_length).transpose(0, 1).contiguous()
    return x


def get_useful_masks(select_units_num, entity_num, device):
    max_selected = AHP.max_selected + 1
    extend_select_units_num = select_units_num + 1

    print('extend_select_units_num', extend_select_units_num) if _RL_DEBUG else None

    selected_mask = torch.arange(max_selected, device=device).float()
    selected_mask = selected_mask.repeat(AHP.sequence_length * AHP.learner_batch_size, 1)
    selected_mask = selected_mask < extend_select_units_num.reshape(-1).unsqueeze(dim=-1)

    print('selected_mask', selected_mask) if _RL_DEBUG else None

    entity_mask = torch.arange(AHP.max_entities, device=device).float()
    entity_mask = entity_mask.repeat(AHP.sequence_length * AHP.learner_batch_size, 1)
    entity_mask = entity_mask < entity_num.reshape(-1).unsqueeze(dim=-1)

    selected_mask = selected_mask.reshape(AHP.sequence_length, AHP.learner_batch_size, max_selected)
    entity_mask = entity_mask.reshape(AHP.sequence_length, AHP.learner_batch_size, AHP.max_entities)

    del select_units_num, entity_num

    return selected_mask, entity_mask


def sum_vtrace_loss(target_logits_all, trajectories, baselines, rewards, selected_mask, entity_mask, device):
    """Computes the split v-trace policy gradient loss."""
    print('sum_vtrace_pg_loss') if debug else None

    trajectories = Trajectory(*tuple(item[:-1] for item in trajectories))
    discounts = torch.tensor(~np.array(trajectories.is_final, dtype=np.bool_), dtype=torch.float32, device=device)
    unit_type_entity_mask = torch.tensor(np.array(trajectories.unit_type_entity_mask), dtype=torch.float32, device=device)

    values = baselines[:-1]
    [rewards, selected_mask, entity_mask] = [a[:-1] for a in [rewards, selected_mask, entity_mask]]
    mask_provided = [selected_mask, entity_mask, unit_type_entity_mask]

    #fields_weight = [0, 0, 0, 0, 0, 0]
    #fields_weight = [1, 0, 1, 0, 1, 1]
    fields_weight = FIELDS_WEIGHT_1

    loss = 0.
    for i, field in enumerate(ACTION_FIELDS):
        target_log_prob, clipped_rhos, masks = get_logprob_and_rhos(target_logits_all, field, trajectories, mask_provided)
        with torch.no_grad():
            # ---- 2026-11-16 设计裁定 #2：默认保持 TD(λ)，只读诊断 vs 差异 ----
            # 现状：VTraceReturns.vs 算出后被丢弃（只取 [1] pg_advantages），
            # value 由独立 td_lambda_loss(λ=0.8) 训练。历史只记录"loss = VTrace+UPGO+TD(λ)"，
            # 没有依据判定这是刻意偏离 IMPALA 还是未完成重构，所以不改默认语义。
            # 打开 MAS_RL_VS_DIAG=1 时打印 vs 与 TD target 的逐 field 差异统计量，
            # 为将来裁定提供实测数据；不参与 loss，不改变任何梯度。
            # [VTRACE LAMBDA] 12-04用户裁定: VTrace λ 0.8 -> 1.0
            # 理由: 减少坏value对advantage的污染(DI-Star VTrace用lambda_=1.0)
            # 环境变量可控: MAS_VTRACE_LAMBDA (默认1.0); 设0.8可回滚对照
            _vn = os.environ.get("MAS_POLICY_VTRACE_LAMBDA", "").strip()
            if _vn == "":
                _vn = os.environ.get("MAS_VTRACE_LAMBDA", "").strip()
                if _vn != "":
                    print("[DEPRECATED] MAS_VTRACE_LAMBDA -> MAS_POLICY_VTRACE_LAMBDA（旧名仍可用）", flush=True)
            _vtrace_lam = float(_vn) if _vn != "" else 1.0
            if _vn != "":
                global _VTRACE_LAM_PRINTED
                if not _VTRACE_LAM_PRINTED:
                    print("[VTRACE-LAMBDA] lam=%.2f (field=%s)" % (_vtrace_lam, field), flush=True)
                    _VTRACE_LAM_PRINTED = True
            if os.environ.get("MAS_IS_PROBE", "0") == "1":
                try:
                    _c = clipped_rhos.detach().float().flatten()
                    _n = _c.numel()
                    if _n > 0:
                        _q = torch.quantile(_c, torch.tensor(
                            [0.5, 0.9, 0.99], device=_c.device, dtype=_c.dtype))
                        print("[IS-RATIO] n=%d p50=%.4f p90=%.4f p99=%.4f max=%.4f at1=%.1f%%"
                              % (_n, float(_q[0]), float(_q[1]), float(_q[2]),
                                 float(_c.max()),
                                 100.0 * float((_c >= 0.999).float().mean())), flush=True)
                except Exception as _e:
                    print("[IS-RATIO] err=%r" % (_e,), flush=True)
            _vt = RA.vtrace_advantages(clipped_rhos, rewards, discounts, values, baselines[-1],
                                       lamda=_vtrace_lam)
            _adv_raw = _vt[1]          # [ADV-SPLIT] 保留原形状
            weighted_advantage = _vt[1].reshape(-1)
            # [ADV-CENTER] DS 11:00建议: adv零均值化,防策略锐化. 默认0保持历史
            if _ADV_CENTER:
                _ac_before = float(weighted_advantage.mean().item()) if (_ADV_PROBE and i == 0) else 0.0
                weighted_advantage = weighted_advantage - weighted_advantage.mean()
                if _ADV_PROBE and i == 0 and _ADV_PROBE_N[0] % _ADV_PROBE_EVERY == 0:
                    print("[ADV-CENTER] before=%.6f after=%.6f" % (_ac_before, float(weighted_advantage.mean().item())), flush=True)
            if _ADV_PROBE and i == 0:
                _ADV_PROBE_N[0] += 1
                if _ADV_PROBE_N[0] % _ADV_PROBE_EVERY == 0:
                    _a = weighted_advantage.detach().float().flatten()
                    _v = values.detach().float().flatten()
                    if _a.numel() > 0:
                        print("[ADV-A] n=%d adv_mean=%.5f adv_std=%.5f pos=%.1f%% neg=%.1f%% "
                              "val_mean=%.5f val_std=%.5f val_near0=%.1f%%"
                              % (_ADV_PROBE_N[0], _a.mean().item(), _a.std().item(),
                                 100.0*(_a>0).float().mean().item(), 100.0*(_a<0).float().mean().item(),
                                 _v.mean().item(), _v.std().item(),
                                 100.0*(_v.abs()<0.01).float().mean().item()), flush=True)
                    # [ADV-SPLIT] 含 reward 的步 vs 不含 reward 的步，各自的 |A| 幅值。
                    # 若前者远大于后者，说明非终局切片几乎不产生策略梯度信号。
                    try:
                        _ar = _adv_raw.detach().float().flatten()
                        _rw = rewards.detach().float().flatten()
                        if _ar.numel() == _rw.numel():
                            _hit = _rw.abs() > 0
                            _nh = int(_hit.sum())
                            if _nh > 0 and _nh < _ar.numel():
                                _ma = float(_ar.abs()[_hit].mean())
                                _mb = float(_ar.abs()[~_hit].mean())
                                print("[ADV-SPLIT] steps=%d with_reward=%d mean|A|_hit=%.6f "
                                      "mean|A|_no=%.6f ratio=%.2f"
                                      % (_ar.numel(), _nh, _ma, _mb,
                                         (_ma / _mb) if _mb > 1e-12 else float('inf')),
                                      flush=True)
                    except Exception as _e:
                        print("[ADV-SPLIT] err=%r" % (_e,), flush=True)
            if _RL_VS_DIAG and i == 0:
                # 只统计 VTraceReturns 自己返回的 vs，不再重算 TD target ——
                # 后者形状需与 rewards[:-1] 对齐（values[1:] 7 vs 6），
                # 2026-11-16 首轮冒烟已因这段对齐崩过一次，故只保留零副作用的只读统计。
                with torch.no_grad():
                    _vs = _vt[0].reshape(-1).float()
                    if _vs.numel() > 0:
                        print("[VS-DIAG] field=%s vs_mean=%.5f vs_std=%.5f vs_min=%.5f vs_max=%.5f"
                              % (field, _vs.mean().item(), _vs.std().item(),
                                 _vs.min().item(), _vs.max().item()), flush=True)

        loss_field = (-target_log_prob) * weighted_advantage * masks.reshape(-1)
        loss_field = loss_field.mean() * fields_weight[i]
        print('field', field, 'loss_val', loss_field.item()) if _RL_DEBUG else None

        loss = loss + loss_field 
        del loss_field, weighted_advantage, target_log_prob, clipped_rhos, masks

    del trajectories, discounts, unit_type_entity_mask, rewards
    del values, selected_mask, entity_mask, mask_provided, fields_weight

    return loss


def sum_upgo_loss(target_logits_all, trajectories, baselines, selected_mask, entity_mask, device):
    """Computes the split upgo policy gradient loss."""
    print('sum_upgo_loss') if debug else None

    trajectories = Trajectory(*tuple(item[:-1] for item in trajectories))
    discounts = torch.tensor(~np.array(trajectories.is_final, dtype=np.bool_), dtype=torch.float32, device=device)
    unit_type_entity_mask = torch.tensor(np.array(trajectories.unit_type_entity_mask), dtype=torch.float32, device=device)
    reward = torch.tensor(np.array(trajectories.reward), dtype=torch.float32, device=device)

    values = baselines[:-1]
    returns = RA.upgo_returns(values, reward, discounts, baselines[-1])
    [selected_mask, entity_mask] = [a[:-1] for a in [selected_mask, entity_mask]]
    mask_provided = [selected_mask, entity_mask, unit_type_entity_mask]

    #fields_weight = [0, 0, 0, 0, 0, 0]
    #fields_weight = [1, 0, 1, 0, 1, 1]
    fields_weight = FIELDS_WEIGHT_1

    loss = 0.
    for i, field in enumerate(ACTION_FIELDS):
        target_log_prob, clipped_rhos, masks = get_logprob_and_rhos(target_logits_all, field, trajectories, mask_provided)
        with torch.no_grad():
            weighted_advantage = ((returns - values) * clipped_rhos).reshape(-1)

        loss_field = (-target_log_prob) * weighted_advantage * masks.reshape(-1)
        loss_field = loss_field.mean() * fields_weight[i]
        print('field', field, 'loss_val', loss_field.item()) if debug else None

        loss = loss + loss_field
        del loss_field, weighted_advantage, target_log_prob, clipped_rhos, masks

    del trajectories, discounts, unit_type_entity_mask, reward, fields_weight
    del values, returns, selected_mask, entity_mask, mask_provided

    return loss


def change_units_and_logits(behavior_logits, gt_units, select_units_num, entity_nums):
    [batch_size, select_size, units_size] = behavior_logits.shape
    padding = torch.zeros(batch_size, 1, units_size, dtype=behavior_logits.dtype, device=behavior_logits.device)
    token = torch.tensor(AHP.max_entities - 1, dtype=torch.long, device=padding.device)

    padding[:, 0] = L.tensor_one_hot(token, units_size).reshape(-1).float()
    behavior_logits = torch.cat([behavior_logits, padding], dim=1)
    select_units_num = select_units_num.reshape(-1).long()
    entity_nums = entity_nums.reshape(-1).long()

    # print('behavior_logits[0][1]', behavior_logits[0][1]) if 1 else None
    # print('behavior_logits.shape', behavior_logits.shape) if 1 else None

    behavior_logits[torch.arange(batch_size), -1] = (L.tensor_one_hot(entity_nums, units_size).float() - 1) * 1e9

    # print('behavior_logits[0][1]', behavior_logits[0][1]) if 1 else None
    # print('behavior_logits[0][-1]', behavior_logits[0][-1]) if 1 else None
    # print('behavior_logits.shape', behavior_logits.shape) if 1 else None

    gt_units = gt_units.long()

    padding = torch.zeros(batch_size, 1, 1, dtype=gt_units.dtype, device=gt_units.device)
    token = torch.tensor(AHP.max_entities - 1, dtype=padding.dtype, device=padding.device)
    padding[:, 0] = token

    gt_units = torch.cat([gt_units, padding], dim=1)

    # print('gt_units[0][1]', gt_units[0][1]) if 1 else None
    # print('gt_units.shape', gt_units.shape) if 1 else None

    gt_units[torch.arange(batch_size), -1] = entity_nums.unsqueeze(dim=1)

    # print('gt_units[0][1]', gt_units[0][1]) if 1 else None
    # print('gt_units.shape', gt_units.shape) if 1 else None

    # print('stop', stop)

    del padding, token, select_units_num, entity_nums

    gt_units = gt_units.long()

    return behavior_logits, gt_units


def get_logprob_and_rhos(target_logits_all, field, trajectories, mask_provided):
    target_logits = getattr(target_logits_all, field)[:-1]
    device = target_logits.device
    [selected_mask, entity_mask, unit_type_entity_mask] = mask_provided
    mask_used = [None, None, None] 

    [sequence_length, batch_size] = target_logits.shape[0:2]
    seqbatch_shape = sequence_length * batch_size
    target_logits = target_logits.view(seqbatch_shape, *tuple(target_logits.shape[2:]))

    behavior_logits = filter_by_for_lists(field, trajectories.behavior_logits, device)
    actions = filter_by_for_lists(field, trajectories.action, device)
    masks = filter_by_for_masks(field, trajectories.masks, device)
    max_selected = AHP.max_selected + 1

    all_logits = [target_logits, behavior_logits]
    show = False
    if field == "units":
        select_units_num = torch.tensor(trajectories.player_select_units_num, dtype=torch.float32, device=device)
        entity_num = torch.tensor(trajectories.entity_num, dtype=torch.float32, device=device)
        modified_behavior_logits, actions = change_units_and_logits(behavior_logits, actions, select_units_num, entity_num)
        all_logits = [target_logits, modified_behavior_logits]
        all_logits = [logit.reshape(sequence_length * batch_size, max_selected, AHP.max_entities) for logit in all_logits]
        mask_used = [selected_mask, entity_mask, unit_type_entity_mask]
        show = True
    elif field == "target_unit":
        all_logits = [logit.reshape(sequence_length * batch_size, 1, AHP.max_entities) for logit in all_logits]
        mask_used = [None, entity_mask, None]
    elif field == "target_location":
        all_logits = [logit.reshape(sequence_length * batch_size, SCHP.world_size * SCHP.world_size) for logit in all_logits]
        actions_tmp = torch.zeros(seqbatch_shape, 1, dtype=torch.int64, device=device)
        for i, pos in enumerate(actions):
            [x, y] = pos
            index = SCHP.world_size * y + x
            actions_tmp[i][0] = index
        actions = actions_tmp

    [target_logits, behavior_logits] = all_logits

    target_log_prob = RA.log_prob(target_logits, actions, mask_used, max_selected, show=show)
    behavior_log_prob = RA.log_prob(behavior_logits, actions, mask_used, max_selected, show=show)

    # print('target_log_prob', target_log_prob) if show else None
    # print('target_log_prob.shape', target_log_prob.shape) if show else None

    # print('behavior_log_prob', behavior_log_prob) if show else None
    # print('behavior_log_prob.shape', behavior_log_prob.shape) if show else None

    # [IS-RAW] 截断**之前**的原始比值 pi/mu，只在 action_type 这一层统计一次。
    # 之前读 clipped_rhos 恒为 1.0 是截断造成的假象，不是真实的 off-policy 程度。
    if os.environ.get("MAS_IS_PROBE", "0") == "1" and field == "action_type":
        try:
            with torch.no_grad():
                _raw = torch.exp(target_log_prob.float() - behavior_log_prob.float()).flatten()
                _n = _raw.numel()
                if _n > 0:
                    _q = torch.quantile(_raw, torch.tensor([0.5, 0.9, 0.99],
                                                           device=_raw.device, dtype=_raw.dtype))
                    print("[IS-RAW] n=%d p50=%.4f p90=%.4f p99=%.4f max=%.3f gt1=%.1f%% gt2=%.1f%%"
                          % (_n, float(_q[0]), float(_q[1]), float(_q[2]), float(_raw.max()),
                             100.0 * float((_raw > 1.0).float().mean()),
                             100.0 * float((_raw > 2.0).float().mean())), flush=True)
        except Exception as _e:
            print("[IS-RAW] err=%r" % (_e,), flush=True)

    with torch.no_grad():
        clipped_rhos = RA.compute_cliped_importance_weights(target_log_prob, behavior_log_prob)

    if field == 'units':
        clipped_rhos = clipped_rhos.reshape(seqbatch_shape, -1).sum(dim=-1)
        # print('clipped_rhos', clipped_rhos) if show else None
        # print('clipped_rhos.shape', clipped_rhos.shape) if show else None

    clipped_rhos = clipped_rhos.reshape(sequence_length, batch_size)

    del behavior_log_prob, target_logits, behavior_logits, all_logits, target_logits_all
    del actions, selected_mask, entity_mask, unit_type_entity_mask, mask_used, max_selected

    return target_log_prob, clipped_rhos, masks


def loss_function(agent, trajectories, use_opponent_state=True, 
                  no_replay_learn=False, only_update_baseline=False,
                  learner_baseline_weight=1, show=False):
    """Computes the loss of trajectories given weights."""

    # === [minimal] loss profile 强制开关（2026-12-03，DeepSeek 审查建议）===
    # MAS_RL_LOSS_PROFILE 必须显式设置：minimal | official
    #   minimal  = winloss + VTrace only（默认各细开关关）
    #   official = 组件全开（历史行为）
    # 四个细开关若显式设置，覆盖 profile 默认值；未设/空字符串 → 用 profile 默认。
    # 目的：产物可自证跑的是哪套 loss，避免历史结果不可比（DS 问题①）。
    _profile = os.environ.get("MAS_RL_LOSS_PROFILE", "").strip().lower()
    if _profile == "":
        raise RuntimeError(
            "MAS_RL_LOSS_PROFILE 未设置：必须显式指定 'minimal' 或 'official'。\n"
            "  minimal  = winloss+VTrace 最小集（TDλ/UPGO/KL/熵默认关）\n"
            "  official = 全部组件（历史行为）\n"
            "  细开关 MAS_RL_USE_TDLAMBDA/UPGO/KL/ENTROPY 可显式覆盖 profile 默认值。")
    if _profile not in ("minimal", "official"):
        raise RuntimeError(
            "MAS_RL_LOSS_PROFILE 非法值 %r，只接受 'minimal' 或 'official'。" % _profile)
    _prof_default = "1" if _profile == "official" else "0"

    def _sw(name):
        # 空字符串当"未设"（DS 小问题①）
        _v = os.environ.get(name, "").strip()
        if _v == "":
            _v = _prof_default
        if _v not in ("0", "1"):
            raise ValueError(
                "[开关非法] %s=%r，只接受 '0' 或 '1'。"
                "例如 MAS_RL_USE_UPGO=1 打开 UPGO，=0 关闭。" % (name, _v))
        return _v == "1"
    USE_TDLAMBDA = _sw("MAS_RL_USE_TDLAMBDA")
    USE_UPGO     = _sw("MAS_RL_USE_UPGO")
    USE_KL       = _sw("MAS_RL_USE_KL")
    USE_ENTROPY  = _sw("MAS_RL_USE_ENTROPY")

    # TD(λ) 的 λ 可配（DS 问题②）：official 默认 0.8；minimal 若开了 TDλ 默认 0.0(TD(0))
    # DS 二次 Q2：λ 默认与 profile 解耦——只要 TDλ 打开，默认 0.8（符合直觉）；
    # 要 TD(0) 必须显式 MAS_RL_TDLAMBDA=0。避免"开 TDλ 却拿 TD(0)"的语义陷阱。
    _lam_raw = os.environ.get("MAS_VALUE_TD_LAMBDA", "").strip()
    if _lam_raw == "":
        _lam_raw = os.environ.get("MAS_RL_TDLAMBDA", "").strip()
        if _lam_raw != "":
            print("[DEPRECATED] MAS_RL_TDLAMBDA -> MAS_VALUE_TD_LAMBDA（旧名仍可用）", flush=True)
    if _lam_raw == "":
        # 2026-12-07: 默认 0.8 -> 1.0。理由：gamma=1 且奖励只在终局，
        # lambda=0.8 的目标视野仅 1/(1-0.8)=5 步，段长 32 步时后 27 步被忽略。
        # 1.0 = 段内 MC 回报 + 段末自举，才与 seq 的延长匹配。
        TD_LAMBDA = 1.0
    else:
        try:
            TD_LAMBDA = float(_lam_raw)
        except ValueError:
            raise ValueError("MAS_VALUE_TD_LAMBDA 非法值 %r，需 0.0~1.0 的浮点。" % _lam_raw)
        if not (0.0 <= TD_LAMBDA <= 1.0):
            raise ValueError("MAS_VALUE_TD_LAMBDA 越界 %r，需 0.0~1.0。" % _lam_raw)

    if not globals().get("_LAM_CFG_PRINTED"):
        globals()["_LAM_CFG_PRINTED"] = True
        _pol_lam = (os.environ.get("MAS_POLICY_VTRACE_LAMBDA")
                    or os.environ.get("MAS_VTRACE_LAMBDA") or "1.0(默认)")
        print("[LAMBDA-CFG] value_TD=%.2f  policy_vtrace=%s" % (TD_LAMBDA, _pol_lam), flush=True)

    # 空转校验（DS 问题③）：only_update_baseline 且所有能产生梯度的组件都关 → 无梯度
    if only_update_baseline and not (USE_TDLAMBDA or USE_UPGO):
        raise RuntimeError(
            "[空转] only_update_baseline=True 但 TDλ 和 UPGO 都关闭："
            "loss_all 恒为 0，backward 无梯度（看起来在训练实际什么都没学）。"
            "修复：打开 MAS_RL_USE_TDLAMBDA=1 或 MAS_RL_USE_UPGO=1，或关掉 only_update_baseline。")

    # DS三次 §五：tdlambda 关闭时显示 lam=-，避免误读成"开了 TDλ 且 λ=0.8"
    _lam_show = ("%.2f" % TD_LAMBDA) if USE_TDLAMBDA else "-"
    _pol_lam_show = os.environ.get("MAS_POLICY_VTRACE_LAMBDA") or os.environ.get("MAS_VTRACE_LAMBDA") or "1.00"
    _minimal_log = ("[loss profile][pid=%d] profile=%s tdlambda=%d(val_lam=%s pol_lam=%s) upgo=%d kl=%d entropy=%d pseudo=%s "
                    "only_update_baseline=%s" %
                    (os.getpid(), _profile, USE_TDLAMBDA, _lam_show, _pol_lam_show, USE_UPGO, USE_KL, USE_ENTROPY,
                     "OFF" if no_replay_learn else "ON", only_update_baseline))
    if not hasattr(loss_function, "_logged"):
        print(_minimal_log, flush=True)
        loss_function._logged = True

    # target_logits: ArgsActionLogits
    target_logits, baselines, select_units_num, entity_num = agent.rl_unroll(trajectories, 
                                                                             use_opponent_state, 
                                                                             show=show)
    device = target_logits.action_type.device

    # transpose to [seq_size x batch_size x -1]
    target_logits = transpose_target_logits(target_logits)
    baselines = transpose_baselines(baselines)

    # transpose to [seq_size x batch_size x -1]
    select_units_num = transpose_sth(select_units_num)
    entity_num = transpose_sth(entity_num)

    # get used masks
    selected_mask, entity_mask = get_useful_masks(select_units_num, entity_num, device)
    del select_units_num, entity_num

    # note, we change the structure of the trajectories
    # shape before: [dict_name x batch_size x seq_size]
    trajectories = RU.stack_namedtuple(trajectories) 

    # shape after: [dict_name x seq_size x batch_size]
    trajectories = RU.namedtuple_zip(trajectories) 

    # === [friendly errors] 依赖校验：开关打开但依赖缺失时，给出可操作的提示 ===
    def _is_missing(v):
        # namedtuple_zip 会把 None 字段变成 [None]*seq，所以要检查元素本身
        if v is None:
            return True
        if hasattr(v, "__len__"):
            if len(v) == 0:
                return True
            try:
                if v[0] is None:
                    return True
            except Exception:
                pass
        return False

    # (a) KL 需要 teacher_logits（SL teacher 的监督信号）
    if USE_KL and _is_missing(getattr(trajectories, "teacher_logits", None)):
        raise RuntimeError(
            "[依赖缺失] MAS_RL_USE_KL=1 但 trajectories.teacher_logits 为空。\n"
            "  KL 蒸馏需要 SL teacher 的 logits 作为目标。\n"
            "  修复：训练时确保 teacher 模型已加载（get_supervised_agent restore=True，\n"
            "        设 MAS_RL_INIT_MODEL 指向有效 SL 权重）；或关闭 MAS_RL_USE_KL=0。")

    # (b) 伪奖励需要 5 个 z/build 字段；no_replay_learn=False 时才会用到
    if not no_replay_learn:
        _pseudo_fields = ["build_order", "z_build_order", "unit_counts",
                          "z_unit_counts", "game_loop"]
        _missing = [f for f in _pseudo_fields if _is_missing(getattr(trajectories, f, None))]
        if _missing:
            raise RuntimeError(
                "[依赖缺失] 伪奖励已开启（no_replay_learn=False，即 MAS_RL_PSEUDO=1），"
                "但 Trajectory 缺字段: %s。\n"
                "  伪奖励（BO/BU/upgrades/effects）需要采样时记录的人类 Z 信息：\n"
                "    build_order / z_build_order（build order 编辑距离）\n"
                "    unit_counts / z_unit_counts（累计单位 Hamming 距离）\n"
                "    game_loop（时间衰减）\n"
                "  修复：确认 actor 采样时这些字段非空（rl_vs_inner_bot_mp.py 的 "
                "z_build_order=(player_bo if not NO_REPLAY_LEARN else None) 等）；\n"
                "        或关闭伪奖励 MAS_RL_PSEUDO=0，回到最小集（只有 winloss+VTrace）。" % _missing)

    # We use a number of actor-critic losses - one for the winloss baseline, which
    # outputs the probability of victory, and one for each pseudo-reward
    # associated with following the human strategy statistic z.
    BASELINE_COSTS_AND_REWARDS = get_baseline_hyperparameters()

    loss_all = 0.
    loss_dict = {}

    # Vtrace Loss:
    reward_index = 0
    loss_actor_critic = 0.

    for baseline, costs_and_rewards in zip(baselines, BASELINE_COSTS_AND_REWARDS):
        if no_replay_learn:
            if reward_index != 0:
                break

        vtrace_cost, baseline_cost, reward_name = costs_and_rewards
        print("reward_name:", reward_name) if debug else None

        rewards = PR.compute_pseudoreward(trajectories, reward_name, device)
        if _ADV_PROBE:
            with torch.no_grad():
                _r = rewards.detach().float().flatten()
                if _r.numel() > 0:
                    print("[ADV-R] reward=%s mean=%.5f std=%.5f pos=%.1f%% neg=%.1f%% zero=%.1f%% max=%.3f min=%.3f"
                          % (reward_name, _r.mean().item(), _r.std().item(),
                             100.0*(_r>0).float().mean().item(), 100.0*(_r<0).float().mean().item(),
                             100.0*(_r==0).float().mean().item(), _r.max().item(), _r.min().item()), flush=True)
        print("rewards:", rewards) if 0 else None
        print("rewards not 0:", rewards[rewards != 0]) if 0 else None

        # The action_type argument, delay, and all other arguments are separately updated 
        # using a separate ("split") VTrace Actor-Critic losses. 
        baseline_weight = learner_baseline_weight
        if USE_TDLAMBDA:
            loss_baseline = td_lambda_loss(baseline, rewards, trajectories, device, lambdas=TD_LAMBDA)
            loss_baseline = baseline_cost * loss_baseline
            loss_baseline = baseline_weight * loss_baseline
            loss_dict.update({reward_name + "-loss_baseline:": loss_baseline.item()})
            loss_actor_critic += loss_baseline
        else:
            loss_baseline = 0.0

        # we add vtrace loss
        vtrace_weight = 0 if only_update_baseline else 1
        loss_vtrace = sum_vtrace_loss(target_logits, trajectories, baseline, rewards, selected_mask, entity_mask, device)
        loss_vtrace = vtrace_cost * loss_vtrace
        #loss_vtrace = vtrace_weight * loss_vtrace
        loss_vtrace = vtrace_weight * loss_vtrace
        loss_dict.update({reward_name + "-loss_vtrace:": loss_vtrace.item()})
        loss_actor_critic += loss_vtrace
        reward_index += 1
        del loss_baseline, loss_vtrace, rewards

    # Upgo Loss:
    # The weighting of these updates will be considered 1.0. action_type, delay, and other arguments are 
    # also similarly separately updated using UPGO, in the same way as the VTrace Actor-Critic loss, with relative weight 1.0. 
    # AlphaStar: loss_upgo = UPGO_WEIGHT * split_upgo_loss(target_logits, baselines.winloss_baseline, trajectories)
    UPGO_COST = 1.0
    winloss_baseline = baselines[0]
    upgo_weight = 0 if only_update_baseline else 1
    if USE_UPGO:
        if len(baselines) == 0 or winloss_baseline is None:
            raise RuntimeError(
                "[依赖缺失] USE_UPGO=1 但 baselines 里没有 winloss 头。"
                "UPGO 用 winloss baseline 算离策略优势；请确认模型有 5 个 baseline head。")
        loss_upgo = sum_upgo_loss(target_logits, trajectories, winloss_baseline, selected_mask, entity_mask, device)
        loss_upgo = UPGO_COST * loss_upgo
        loss_upgo = upgo_weight * loss_upgo
    else:
        loss_upgo = 0.0
    loss_dict.update({"loss_upgo:": (loss_upgo.item() if hasattr(loss_upgo, "item") else loss_upgo)})
    del baselines, BASELINE_COSTS_AND_REWARDS

    # Distillation Loss:
    # There is an distillation loss with weight 2e-3 on all action arguments, to match the output logits of the fine-tuned supervised policy 
    # which has been given the same observation. If the trajectory was conditioned on `cumulative_statistics`, there is an additional 
    # distillation loss of weight 1e-1 on the action type logits for the first four minutes of the game.
    # Thus ALL_KL_COST = 2e-3 and ACTION_TYPE_KL_COST = 1e-1
    ALL_KL_COST = float(os.environ.get("MAS_KL_ALL_COST") or "2e-3")  # [KL锚强度] 默认2e-3保持历史; DS建议可提到1e-2
    ACTION_TYPE_KL_COST = 1e-1
    if os.environ.get("MAS_KL_ALL_COST", "") != "":
        print("[KL-STRENGTH] ALL_KL_COST=%.5f (默认0.00200)" % ALL_KL_COST, flush=True)

    if USE_KL:
      # for all arguments
      all_kl_loss, all_kl_loss_dict = human_policy_kl_loss(target_logits, trajectories, selected_mask, entity_mask)
      all_kl_loss = ALL_KL_COST * all_kl_loss
      loss_dict.update({"all_kl_loss:": all_kl_loss.item()})
      for key, value in all_kl_loss_dict.items():
          loss_dict.update({"all_kl_loss_" + key + ":": value})
  
      action_type_kl_loss = human_policy_kl_loss_action(target_logits, trajectories)
      action_type_kl_loss = ACTION_TYPE_KL_COST * action_type_kl_loss
      loss_dict.update({"action_type_kl_loss:": action_type_kl_loss.item()})
  
      loss_kl = all_kl_loss + action_type_kl_loss
      # [s0] doctrine KL channel (default off; official path unchanged)
      # 【已否证 2026-11-29，勿启用】放开4分钟窗口的0.05档3run：裸模型56.2% vs SL60.9%(-4.7pp p=0.424)。
      # 信号全程注入成功(doctrine_kl 100%非零)但胜率更差——中后期policy更新本身有害(过度好战/方向冲突)。
      # 保留开关仅为复现否证，生产环境务必保持 MAS_KL_DOCTRINE_COST=0。
      _doc_c = float(os.environ.get("MAS_KL_DOCTRINE_COST", "0"))  # [s0]
      if _doc_c > 0:  # [s0]
          _doc_kl = human_policy_kl_loss_doctrine(target_logits, trajectories)
          _doc_kl = _doc_c * _doc_kl
          loss_dict.update({"doctrine_kl:": _doc_kl.item()})
          loss_kl = loss_kl + _doc_kl
      # [s2] CE against expert action id (default off)
      _ce_c = float(os.environ.get("MAS_CE_DOCTRINE_COST", "0"))  # [s2]
      if _ce_c > 0:  # [s2]
          _ce = _ce_c * human_policy_ce_doctrine(target_logits, trajectories)
          loss_dict.update({"doctrine_ce:": _ce.item()})
          loss_kl = loss_kl + _ce
      #loss_kl = 0 * loss_kl
      loss_dict.update({"loss_kl:": loss_kl.item()})
      del all_kl_loss, action_type_kl_loss
    else:
      loss_kl = 0.0
      loss_dict.update({"loss_kl:": loss_kl})

    # Entropy Loss:
    # There is an entropy loss with weight 1e-4 on all action arguments, masked by which arguments are possible for a given action type.
    # Thus ENT_WEIGHT = 1e-4
    ENT_COST = 1e-4

    # note: we want to maximize the entropy so we gradient descent the -entropy. Original AlphaStar pseudocode is wrong
    # AlphaStar: loss_ent = entropy_loss(trajectories.behavior_logits, trajectories.masks)
    if USE_ENTROPY:
        loss_ent = -entropy_loss(target_logits, trajectories, selected_mask, entity_mask)
        loss_ent = ENT_COST * loss_ent
        loss_dict.update({"loss_ent:": loss_ent.item()})
    else:
        loss_ent = 0.0
        loss_dict.update({"loss_ent:": loss_ent})
    del trajectories, selected_mask, entity_mask, target_logits

    loss_all = loss_actor_critic + loss_upgo + loss_kl + loss_ent
    del loss_actor_critic, loss_upgo, loss_kl, loss_ent

    return loss_all, loss_dict


def test():

    pass
