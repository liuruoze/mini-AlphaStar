#!/usr/bin/env python
# -*- coding: utf-8 -*-

" Train for RL by fighting against built-in AI (computer), using no replays"

# import objgraph

from time import time, sleep, strftime, localtime
import gc
import io  # HY_RESUME_V2: meta.json 读写
import json
import os
import hashlib
import queue as _queue

# FIX(T3a): 多进程 RL 必设。nproc=128 时每个进程的 BLAS/OMP 默认开 128 个线程，
# 8 个 actor 就是 1024 个线程抢 128 核，实测把 preprocess_state_all 从 10 ms 拖到 200 ms（20 倍），
# 吞吐从 85 step/s 掉到 14 step/s。必须在 import numpy / torch 之前设置才有效。
for _env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import random
import traceback
import threading
import datetime
# import multiprocessing as mp

import numpy as np

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from tensorboardX import SummaryWriter

from pysc2.env.sc2_env import SC2Env, AgentInterfaceFormat, Agent, Race, Bot, Difficulty, BotBuild
from pysc2.lib import actions as sc2_actions
from pysc2.lib import units as sc2_units

from alphastarmini.core.rl.rl_utils import Trajectory, get_supervised_agent
from alphastarmini.core.rl.learner import Learner
from alphastarmini.core.rl.actor_inference import ActorInferenceClient   # 第 18 轮：推理路由
from alphastarmini.core.rl.batch_server import AsyncBatchInferenceServer   # 第 23 轮：中心批推理
from alphastarmini.core.rl.batch_server import SharedSnapshot   # 第 73 轮：全局不可变快照
from alphastarmini.core.rl.batch_server import _abort_process_group   # 2026-11-23：卡死自愈
from alphastarmini.core.rl import rl_utils as RU
from alphastarmini.core.rl import shared_adam as SA

from alphastarmini.lib import utils as L

from alphastarmini.core.ma.league import League
from alphastarmini.core.ma.coordinator import Coordinator

from alphastarmini.lib.hyper_parameters import Arch_Hyper_Parameters as AHP
from alphastarmini.lib.hyper_parameters import AlphaStar_Agent_Interface_Format_Params as AAIFP
from alphastarmini.lib.hyper_parameters import StarCraft_Hyper_Parameters as SCHP
from alphastarmini.lib.hyper_parameters import RL_Training_Hyper_Parameters as THP

from alphastarmini.lib.sc2 import raw_actions_mapping_protoss as RAMP

import param as P
# [MAS_BO_TAG_DEDUP] 12-01 switch
_MAS_BO_TAG_DEDUP = os.environ.get("MAS_BO_TAG_DEDUP", "0") == "1"
# [pseudo_v2] built_unit/battle：思路参考 DI-Star (opendilab/DI-star, Apache-2.0)，本项目自行改写
_MAS_PSEUDO_BUILTUNIT_V2 = os.environ.get("MAS_PSEUDO_BUILTUNIT_V2", "0") == "1"
_MAS_PSEUDO_BATTLE = os.environ.get("MAS_PSEUDO_BATTLE", "0") == "1"
# [bo_v2] build_order正确版 + 真实Z replay（思路参考DI-Star Apache-2.0，本项目自行实现）
_MAS_BO_V2 = os.environ.get("MAS_PSEUDO_BO_V2", "0") == "1"
_MAS_BO_Z_REPLAY = os.environ.get("MAS_PSEUDO_Z_REPLAY", "0") == "1"
from alphastarmini.core.rl.pseudo_reward import BuildOrderTracker as _Bot2, load_z_pool as _load_z
_bo_tracker = _Bot2()
_Z_POOL = _load_z("./bo_events_dir1_withloc_20261201.json") if (_MAS_BO_V2 and _MAS_BO_Z_REPLAY) else []
from alphastarmini.core.rl.pseudo_reward import BuiltUnitTracker as _But, BattleTracker as _Btt
_bu_tracker = _But()
_battle_tracker = _Btt(norm=float(os.environ.get("MAS_PSEUDO_BATTLE_NORM", "1000")),
                       use_opponent=os.environ.get("MAS_PSEUDO_BATTLE_OPPONENT", "0") == "1")

__author__ = "Ruo-Ze Liu"

debug = False
speed = False


# ---- 第 84 轮（DS，#50）：spawn 子进程的常量必须与父进程一致 ----
# spawn 模式会**重新 import 本模块**，而 `P.on_server` 来自 param.py（硬编码 False），
# 于是子进程里 SIMPLE_TEST = True -> MAX_EPISODES=1 / ACTOR_NUMS=1 / PARALLEL=1
# -> TRAIN_ITERS = 1。而 `Parameter_Server` **正是一个子进程**：
# 它会在收到第 1 局后满足 `while update_counter < train_iters` 而退出，
# 之后 Worker 还在跑，`q_winloss` 很快被填满（maxsize=TRAIN_ITERS*24=24）→ actor 的 put 阻塞 → 看起来像死锁。
# 环境变量会被子进程继承，所以以 MAS_ON_SERVER 为准（父进程 run_rl.py 已设置它）。
SIMPLE_TEST = not (P.on_server or os.environ.get("MAS_ON_SERVER", "0") == "1")
if SIMPLE_TEST:
    MAX_EPISODES = 1
    ACTOR_NUMS = 1
    PARALLEL = 1
    GAME_STEPS_PER_EPISODE = 18000  
    MAX_FRAMES = 18000 * 5
else:
    MAX_EPISODES = 4 * 4 * 500
    ACTOR_NUMS = 2  # 2
    PARALLEL = 8 + 7 * 1
    GAME_STEPS_PER_EPISODE = 18000
    MAX_FRAMES = 18000 * MAX_EPISODES

# T2/T4 灰度与扩容：允许环境变量覆盖并发度（不改变默认行为）
#   MAS_PARALLEL=4 MAS_ACTOR_NUMS=12  -> 4 个 Worker，各 12 个 actor
ACTOR_NUMS = int(os.environ.get("MAS_ACTOR_NUMS", ACTOR_NUMS))
PARALLEL = int(os.environ.get("MAS_PARALLEL", PARALLEL))
# HY_SPAWN_CAP_FIX: 实测 worker 进程数 >=17 时最后一个 spawn 的进程 fork 卡死
# （探针确认：17个worker全部start完成，卡在Parameter_Server的ps.start()）。
# 保留 cap=16 作为兜底；PS 已改为优先启动。MAS_SPAWN_CAP=0 可关闭（诊断用）。
_SPAWN_CAP = int(os.environ.get("MAS_SPAWN_CAP", "16"))
if _SPAWN_CAP > 0 and PARALLEL > _SPAWN_CAP:
    if not os.environ.get("HY_CAP_WARNED"):
        os.environ["HY_CAP_WARNED"] = "1"
        print("[spawn] HY_SPAWN_CAP_FIX: PARALLEL=%d 超过上限 %d，自动降到 %d"
              % (PARALLEL, _SPAWN_CAP, _SPAWN_CAP), flush=True)
    PARALLEL = _SPAWN_CAP

# ---- 第 84 轮（DS，#48a）：胜率聚合窗口可配 ----
# 原实现硬编码 100：`Parameter_Server` 只有凑满 100 局才算一次 win_rate 并写 tensorboard。
# 按 8 actor、约 5 分钟一局估算，30-45 分钟最多 40-70 局 —— **win_rate 曲线根本不会出现**。
# 用户本轮的要求是"各 loss 能正常采集，最好看到胜率"，所以必须能调小。
#   MAS_STATIC_NUM=10  -> 每 10 局出一个点
STATIC_NUM = int(os.environ.get("MAS_STATIC_NUM", "100"))
TRAIN_ITERS = MAX_EPISODES * ACTOR_NUMS * PARALLEL

USE_UPDATE_LOCK = False
# 2026-11-17：难度原先写死 1。D1 对 SL 初始化太容易（胜率 0.8–1.0 饱和），
# 无法作为 A/B 判据。做成开关，默认仍为 1（历史可比）。
# 2026-12-03：难度必须显式指定，禁止默认值。
# D1 reward 饱和（100%胜、无学习信号），历史消融曾因漏设掉回 d1 全部作废。
# require_difficulty() 在训练入口强制校验；模块级保留 None 哨兵，避免误伤
# 只 import 辅助函数的测试脚本。
def require_difficulty():
    raw = os.environ.get("MAS_RL_DIFFICULTY", None)
    if raw is None or str(raw).strip() == "":
        raise RuntimeError(
            "MAS_RL_DIFFICULTY 未设置：RL 训练必须显式指定难度（通常用 3）。"
            "禁止使用默认值——d1 reward 饱和会导致训练无学习信号。")
    try:
        v = int(raw)
    except ValueError:
        raise RuntimeError("MAS_RL_DIFFICULTY 非法值: %r（需整数，通常 3）" % raw)
    if not (1 <= v <= 7):
        raise RuntimeError("MAS_RL_DIFFICULTY 越界: %d（应为 1-7，训练通常用 3）" % v)
    print("[guard] MAS_RL_DIFFICULTY=%d (显式指定，已校验)" % v, flush=True)
    return v

DIFFICULTY = int(os.environ.get("MAS_RL_DIFFICULTY", "3")) if os.environ.get("MAS_SKIP_DIFFICULTY_GUARD", "0") == "1" else 3  # 模块级默认=3(非1)；真实训练由test()强制校验

ONLY_UPDATE_BASELINE = os.environ.get("MAS_RL_VALUE_ONLY", "0") == "1"  # [s3] value pretrain
SAVE_LATEST = False
# 第 97 轮（DS，Kimi 启动前提醒 1.2）：按"统计块"存 ckpt。
# `SAVE_LATEST` 的分支全部写 `model_path + ".pth"` 同一个路径，
# 所以它只能留下"最后一次"，拿不到 70/140/210 三个点。
# 本开关打开后，每个统计块写 `model_path_ep070.pth` 这样的独立文件。
SAVE_EVERY_BLOCK = os.environ.get("MAS_SAVE_EVERY_BLOCK", "0") == "1"
BASELINE_WEIGHT = 1
# 2026-11-17：学习率原先写死 1e-6（THP 里的 1e-5 从未生效）。做成开关，默认值不变，
# 便于做 1e-6 / 3e-6 的 A/B；改默认必须写进 manifest，否则历史结果不可比。
from alphastarmini.lib.utils import validate_lr as _validate_lr
LR = _validate_lr(os.environ.get("MAS_RL_LR", "1e-6"))
WEIGHT_DECAY = float(os.environ.get("MAS_RL_WD", "1e-5"))  # [WD] 可配，默认原值

MAX_TIME_FOR_TRAINING = 60 * 60 * 24 * 7

# ---- 第 24 轮：smoke test 用的时长覆盖（不影响默认行为）----
# 为什么需要：`ActorVSComputer.__init__` 的默认参数是 `max_time_for_training=MAX_TIME_FOR_TRAINING`
# 这种写法，**默认参数在函数定义时求值** —— 所以测试脚本里 `M.MAX_TIME_FOR_TRAINING = 120`
# 是无效的（函数早已绑定旧值）。必须在模块加载时、函数定义之前覆盖，环境变量是唯一干净的办法。
#   MAS_MAX_TIME=120 MAS_MAX_EPISODES=1 MAS_ACTOR_NUMS=1 MAS_PARALLEL=1
MAX_TIME_FOR_TRAINING = int(os.environ.get("MAS_MAX_TIME", MAX_TIME_FOR_TRAINING))

# ---- 第 84 轮（DS，#52）：单局帧上限**不能**跟着训练时长缩小 ----
# 原实现：`ActorVSComputer.__init__(max_frames_per_episode=22.4 * MAX_TIME_FOR_TRAINING)`。
# 冒烟/短跑时 MAS_MAX_TIME=240 -> 上限 5376 帧，而一局正常要打满 ~21000 帧。
# 后果：每局都在 5376 帧被 `break`，而那个分支**不投递 outcome**
#   （只有 `is_final` 分支才 put 到 q_winloss），于是：
#   队列永远为空 -> Parameter_Server 等 timeout -> 整个训练看似"跑起来了"但一局都没记。
# 实测：4 分钟冒烟，v_steps 涨到 5568、optimizer_steps=46，但 native_outcome 计数 = 0。
# 现在默认 0（不限制，由 SC2 自己在 ~21000 帧结束），需要时用 MAS_MAX_FRAMES_PER_EP 覆盖。
MAX_FRAMES_PER_EPISODE = int(os.environ.get("MAS_MAX_FRAMES_PER_EP", "0"))
MAX_EPISODES = int(os.environ.get("MAS_MAX_EPISODES", MAX_EPISODES))
MAX_FRAMES = int(os.environ.get("MAS_MAX_FRAMES", MAX_FRAMES))
TRAIN_ITERS = MAX_EPISODES * ACTOR_NUMS * PARALLEL

USE_MIDDLE_REWARD = False

# [DENSE REWARD v2] 2026-12-07: 有符号战损差（killed-lost），DI-Star 风格
# 0=关, 1=开(带时间因子), 2=开(无时间因子)
MAS_DENSE_REWARD = int(os.environ.get("MAS_DENSE_REWARD", "0") or "0")
MAS_DENSE_W = float(os.environ.get("MAS_DENSE_W", "1.0") or "1.0")
MAS_DENSE_SCALE = float(os.environ.get("MAS_DENSE_SCALE", "3000.0") or "3000.0")

# [REWARD SPREAD] 2026-12-06 夜间：把终局 ±1 均摊到最后 K 步，提高信号密度
# 1=关（默认），K>1=均摊到 K 步；总回报不变
MAS_REWARD_SPREAD = int(os.environ.get("MAS_REWARD_SPREAD", "1") or "1")
USE_DEFINED_REWARD_AS_REWARD = False
# [DRAW REWARD ZERO] 12-04用户裁定: 训练reward平局给0(AlphaStar/DI-Star标准三值)
# 默认0保持旧行为(平局=killed_points/4000),设1时平局=0,便于同批对照
TRAIN_REWARD_DRAW0 = os.environ.get("MAS_TRAIN_REWARD_DRAW0", "0") == "1"
USE_RESULT_REWARD = True
REWARD_SCALE = 1e-3
WINRATE_SCALE = 2

# ---- 2026-11-16 技术债 D15：buffer 策略环境变量化（默认 False，行为零变化）----
# 原为硬编码常量，无法在不改代码的情况下做 USE_BUFFER=True/False 的 A/B。
# 默认仍走 False 分支（buffer=2 / epochs=2 / 无随机采样），与历史完全一致；
# 设 MAS_RL_USE_BUFFER=1 可切到已写好的 True 分支（buffer=10 / epochs=1 / 随机采样），
# 用于检验"样本相关性是否限制 RL"这一假设，不宣称任何性能结论。
USE_BUFFER = os.environ.get("MAS_RL_USE_BUFFER", "0") == "1"
if USE_BUFFER:
    # 2026-11-18：开 buffer 后原本固定 10；做成开关，便于单独扫 buffer 大小，
    # 配合 MAS_RL_MIN_TRAJ 固定更新节奏，可把「采样窗口」与「更新频率」分开。
    BUFFER_SIZE = int(os.environ.get("MAS_RL_BUFFER_SIZE", "10"))
    COUNT_OF_BATCHES = 1
    NUM_EPOCHS = 1
    USE_RANDOM_SAMPLE = True
else:
    BUFFER_SIZE = 2
    COUNT_OF_BATCHES = 1
    NUM_EPOCHS = 2
    USE_RANDOM_SAMPLE = False

STEP_MUL = 8
UPDATE_PARAMS_INTERVAL = 10

RESTORE = True
SAVE_STATISTIC = True
# 2026-11-18：种子原先写死 1，多次 run 只能靠非确定性区分。做成开关，默认仍为 1。
RANDOM_SEED = int(os.environ.get("MAS_RL_SEED", "1"))

# model path
MODEL_TYPE = "sl"
MODEL_PATH = "./model/"
OUTPUT_FILE = './outputs/rl_vs_inner_bot.txt'

VERSION = SCHP.game_version
MAP_NAME = SCHP.map_name

SAVE_REPLAY = False
IS_TRAINING = True

WIN_THRESHOLD = 4000
USE_OPPONENT_STATE = False
NO_REPLAY_LEARN = os.environ.get("MAS_RL_PSEUDO", "0") != "1"  # [pseudo] 默认True保持历史
print("[pseudo] NO_REPLAY_LEARN=%s" % NO_REPLAY_LEARN, flush=True)
NEED_SAVE_RESULT = True

NOW = datetime.datetime.now()
now_str = NOW.strftime("%Y%m%d-%H%M%S")
now_model_str = NOW.strftime("%y-%m-%d_%H-%M-%S")
SUMMARY_PATH = "./log/" + now_str

model_save_type = "rl"
MODEL_SAVE_PATH = os.path.join("./model/", model_save_type + "_" + now_model_str)

# strftime("%y-%m-%d_%H-%M-%S", localtime()

# gpu setting
ON_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda:0" if ON_GPU else "cpu")
if torch.backends.cudnn.is_available():
    print('cudnn available')
    print('cudnn version', torch.backends.cudnn.version())
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False

# torch.manual_seed(RANDOM_SEED)
# np.random.seed(RANDOM_SEED)

# TODO: fix the bug ValueError: The game didn't advance to the expected game loop. Expected: 2512, got: 2507


class ActorVSComputer:
    """A single actor loop that generates trajectories by playing with built-in AI (computer).

    We don't use batched inference here, but it was used in practice.
    """

    def __init__(self, player, q_winloss, q_points, device, global_model, coordinator, 
                 teacher, idx, buffer_lock=None, results_lock=None, 
                 writer=None, max_time_for_training=MAX_TIME_FOR_TRAINING,
                 max_time_per_one_opponent=MAX_TIME_FOR_TRAINING,
                 max_frames_per_episode=MAX_FRAMES_PER_EPISODE, max_frames=MAX_FRAMES, 
                 max_episodes=MAX_EPISODES, is_training=IS_TRAINING,
                 replay_dir="./added_simple64_replays/",
                 update_params_interval=UPDATE_PARAMS_INTERVAL,
                 need_save_result=NEED_SAVE_RESULT,
                 batch_srv=None, batch_idx=None):
        self.player = player
        self.player.add_actor(self)
        self.idx = idx
        self.name = 'agent_' + str(self.idx)
        self.teacher = teacher

        self.q_winloss = q_winloss
        self.q_points = q_points

        self.global_model = global_model
        self.coordinator = coordinator

        # self.agent = self.player.agent
        self.agent = get_supervised_agent(player.race, path=MODEL_PATH, model_type=MODEL_TYPE, restore=RESTORE, device=device)

        # ---- 第 64 轮（Kimi-06 P0）：acting 必须在 eval 模式下 ----
        # 原实现**从来没调用过 eval()**：nn.Module 默认 training=True，
        # 而模型里有 4 层 BatchNorm2d（spatial_encoder）+ 1 层 Dropout（entity_encoder），
        # 所以 local actor 采样时：
        #   ① BN 用**当前单样本的统计量**归一化，而不是 running stats；
        #   ② BN 的 running_mean/var 被**持续改写** —— 这条最致命：
        #      行为策略不再只是权重的函数，而是"权重 + 被采样过程自己改写的 BN 统计量"；
        #   ③ dropout 生效，动作带一层与策略无关的噪声。
        # 后果：`Trajectory.behavior_logits` 记的不是策略分布，rho 失去意义。
        # 注意执行顺序：必须在**被 global_model 替换之前**调用。
        # eval() 是 in-place 的，若放到 batch 分支之后调用，就会改掉 learner 的共享模型。
        try:
            self.agent.agent_nn.model.eval()
        except Exception as e:
            print("[ActorVSComputer %d] eval() 失败: %r" % (self.idx, e))
        if self.idx == 0:
            audit_model_mode("actor_0", self.agent.agent_nn.model)

        # ---- 第 22 轮：batch 模式下复用「共享内存的模型」，不再各持一份 ----
        # 为什么必须做：`get_supervised_agent` 会**新建**一个模型并加载权重，
        # 于是每个 Worker/actor 各占一份显存。第 16 轮已量过模型是 2,664,028 参数
        # （且 32.9% 不训练），N 个 actor 就是 N 份。
        # batch 模式下 actor 侧**不做 forward**，模型只是为了 preprocess_state_all 等
        # 不需要权重的工具方法而存在，所以直接指向 `global_model`（= test() 里
        # `model_learner.share_memory()` 的那份）即可 —— 权重天然与 learner 同步，
        # 连 `set_weights` 都不需要了。
        if batch_srv is not None and os.environ.get("MAS_BATCH_ACTING", "0") == "1":
            if global_model is not None:
                self.agent.agent_nn.model = global_model
                # ⚠️ **不要**在这里调 `.to(device)`：`nn.Module.to()` 是 **in-place** 的，
                #    而 global_model 是 learner 正在用的共享内存模型 ——
                #    若 actor 的 device 与 learner 不同，这一步会把 learner 的模型搬走。
                #    actor 侧只用 `preprocess_state_all`（纯 CPU 张量运算，不需要权重），
                #    所以模型留在原卡上完全没问题。
            print("[ActorVSComputer %d] batch 模式：复用共享模型（只省显存，不 forward、不写）"
                  % self.idx)
        # self.agent = get_supervised_agent(player.race, path=MODEL_PATH, model_type=MODEL_TYPE, restore=RESTORE, device=device)
        # if ON_GPU:
        #     self.agent.agent_nn.to(device)

        self.max_time_for_training = max_time_for_training
        self.max_time_per_one_opponent = max_time_per_one_opponent
        self.max_frames_per_episode = max_frames_per_episode
        self.max_frames = max_frames
        self.max_episodes = max_episodes
        self.is_training = is_training

        self.thread = threading.Thread(target=self.run, args=())

        self.thread.daemon = True                            # Daemonize thread
        self.buffer_lock = buffer_lock
        self.results_lock = results_lock

        self.is_running = True
        self.is_start = False

        # 第 33 轮：轻量步数统计。
        # 为什么需要：local 模式不经过 batch server，拿不到 `srv.async_summary()` 的
        # steps/rounds，于是「local vs batch」的吞吐对照**没法用同一个口径比**。
        # 这个计数器对两种模式都生效，退出时打印一行，便于直接对比。
        self.step_count = 0

        # ---- 第 18 轮：推理路由 ----
        # `self.infer` 在 run() 里、env 建好（拿到 action_spec）之后才创建。
        # `batch_srv=None`（默认）时它是 local 模式，`step()` 直接转调
        # `self.agent.step_from_state()`，**与改造前逐位等价**（见 _test_r15_client.py [D]）。
        self._batch_srv = batch_srv
        self._batch_idx = batch_idx
        self.infer = None

        self.replay_dir = replay_dir
        self.writer = writer
        self.update_params_interval = update_params_interval
        self.need_save_result = need_save_result

    def start(self):
        self.is_start = True
        self.thread.start()

    # background
    def run(self):
        try:
            with torch.no_grad():
                self.is_running = True

                """A run loop to have agents and an environment interact."""
                total_frames = 0
                total_episodes = 0

                # the total numberv_for_all_episodes as [loss, draw, win]
                # results = [0, 0, 0]

                # statistic list
                # food_used_list, army_count_list, collected_points_list, used_points_list, killed_points_list, steps_list = [], [], [], [], [], []

                training_start_time = time()
                print("start_time before training:", strftime("%Y-%m-%d %H:%M:%S", localtime(training_start_time)))

                # judge the trajectory whether contains final
                is_final_trajectory = False
                is_win_trajectory = False

                player_bo = None

                # use max_episodes to end the loop
                while time() - training_start_time < self.max_time_for_training:
                    agents = [self.agent]

                    with self.create_env_one_player(self.player) as env:

                        # set the obs and action spec
                        observation_spec = env.observation_spec()
                        action_spec = env.action_spec()

                        for agent, obs_spec, act_spec in zip(agents, observation_spec, action_spec):
                            agent.setup(obs_spec, act_spec)

                        self.teacher.setup(self.agent.obs_spec, self.agent.action_spec)

                        # ---- 第 18 轮：建立推理路由 ----
                        # 必须放在这里：client 需要 action_spec，而它上面几行才由 agent.setup() 设好。
                        # 默认（batch_srv=None 或 MAS_BATCH_ACTING!=1）走 local，
                        # 此时 `step()` 就是 `self.agent.step_from_state()` 的薄封装，
                        # **行为与改造前逐位一致**，所以这个改动对现有训练是零风险的。
                        self.infer = ActorInferenceClient(
                            agent=self.agent,
                            action_spec=self.agent.action_spec,
                            srv=(self._batch_srv
                                 if os.environ.get("MAS_BATCH_ACTING", "0") == "1" else None),
                            idx=(self._batch_idx if self._batch_idx is not None else self.idx))

                        print('player:', self.player) if debug else None
                        print('opponent:', "Computer bot") if debug else None

                        trajectory = []

                        update_params_timer = time()

                        opponent_start_time = time()  # in seconds.
                        print("opponent_start_time before reset:", strftime("%Y-%m-%d %H:%M:%S", localtime(opponent_start_time)))

                        # one opponent match (may include several games) defaultly lasts for no more than 2 hour
                        while time() - opponent_start_time < self.max_time_per_one_opponent:

                            # Note: the pysc2 environment don't return z
                            # AlphaStar: home_observation, away_observation, is_final, z = env.reset()
                            total_episodes += 1
                            print(self.name, "total_episodes:", total_episodes)

                            timesteps = env.reset()
                            for a in agents:
                                a.reset()

                            [home_obs] = timesteps
                            is_final = home_obs.last()

                            player_memory = self.agent.initial_state()
                            # 第 18 轮：batch 模式下 hidden 存在 server 里，actor 拿不到也清不了，
                            # 必须显式通知 server 清零 —— 否则新 episode 第一步会读到**上一局**
                            # 的 LSTM 状态，不崩不报错，但策略在错的状态上决策。
                            if self.infer is not None and self.infer.is_batch:
                                self.infer.reset_hidden()
                            # teacher_memory = self.teacher.initial_state()

                            episode_frames = 0

                            # initial build order
                            if player_bo is not None:
                                del player_bo
                            player_bo = []
                            # [MAS_BO_TAG_DEDUP] episode级：用开局已有的我方单位tag初始化，
                            # 否则开局12个Probe会被误记为"新建造"
                            ever_seen_tags = set()
                            if _MAS_BO_TAG_DEDUP:
                                from pysc2.lib.features import FeatureUnit as _FU
                                _raw0 = home_obs.observation.raw_units
                                _my0 = _raw0[_raw0[:, _FU.alliance] == 1]
                                ever_seen_tags.update(int(t) for t in _my0[:, _FU.tag])
                            # [pseudo_v2] episode 级 tracker reset
                            if _MAS_PSEUDO_BUILTUNIT_V2:
                                _bu_tracker.reset()
                            if _MAS_PSEUDO_BATTLE:
                                _battle_tracker.reset()
                            # [bo_v2] 每局随机抽一条真实replay当Z
                            if _MAS_BO_V2 and _MAS_BO_Z_REPLAY and _Z_POOL:
                                _z_events = random.choice(_Z_POOL)
                                _bo_tracker.set_target(_z_events)
                            elif _MAS_BO_V2:
                                _bo_tracker.reset()

                            # default outcome is 0 (means draw)
                            outcome = 0

                            # initial last list
                            last_list = [0, 0, 0]

                            # points for defined reward
                            points, last_points = 0, None
                            last_trade, dense_sum = None, 0.0

                            # in one episode (game)
                            start_episode_time = time()  # in seconds.
                            print("start_episode_time before is_final:", strftime("%Y-%m-%d %H:%M:%S", localtime(start_episode_time)))

                            # growth = objgraph.growth(limit=5)
                            # if len(growth):
                            #     print(self.name, os.getpid(), "after one episode", growth)

                            while not is_final:

                                t = time()

                                # every 10s, the actor get the params from the learner
                                # if time() - update_params_timer > self.update_params_interval:
                                #     print("agent_{:d} update params".format(self.idx)) if debug else None
                                #     self.agent.set_weights(self.player.agent.get_weights())
                                #     self.agent.agent_nn.model.load_state_dict(self.global_model.state_dict())
                                #     update_params_timer = time()

                                # every 10s, the actor get the params from the learner
                                if time() - update_params_timer > self.update_params_interval:
                                    # 第 23 轮：batch 模式下**必须**跳过 set_weights。
                                    # 原因：`self.agent.agent_nn.model` 已指向共享的 global_model
                                    # （见 __init__），而 set_weights 会**写**它 ——
                                    # 与 learner 的 optimizer.step() 抢写，产生权重错乱。
                                    # batch 模式下 actor 根本不做 forward，也不需要本地权重。
                                    if self.infer is None or not self.infer.is_batch:
                                        print("agent_{:d} update params".format(self.idx)) if debug else None
                                        self.agent.set_weights(self.player.agent.get_weights())
                                    update_params_timer = time()

                                state = self.agent.agent_nn.preprocess_state_all(home_obs.observation, 
                                                                                 build_order=player_bo, 
                                                                                 last_list=last_list)
                                baseline_state = self.agent.agent_nn.get_baseline_state_from_multi_source_state(home_obs.observation, state)

                                with torch.no_grad():
                                    # 第 18 轮：改走推理路由。local 模式下 `self.infer.step`
                                    # 就是 `self.agent.step_from_state` 的薄封装（逐位等价，
                                    # 见 _test_r15_client.py），所以这条改动对现有训练零风险。
                                    player_function_call, player_action, player_logits, \
                                        player_new_memory, player_select_units_num, entity_num = self.infer.step(state, 
                                                                                                                    player_memory, 
                                                                                                                    home_obs.observation)

                                print("player_function_call:", player_function_call) if debug else None
                                print("player_action.delay:", player_action.delay) if debug else None

                                print("entity_num:", entity_num) if debug else None
                                print("player_select_units_num:", player_select_units_num) if debug else None
                                print("player_action:", player_action) if debug else None

                                if False:
                                    show_sth(home_obs, player_action)

                                expected_delay = player_action.delay.item()
                                # ---- 第 73 轮（GLM，Kimi-13）：delay 设计决定 ----
                                # 原来这里算 `step_mul = max(1, expected_delay)`，但下面
                                # env.step 传的是常量 STEP_MUL —— 算了不用，日志却宣称
                                # "delay 决定决策频率"。这是误导。
                                # 设计决定（冻结）：固定决策频率 STEP_MUL=8；
                                # delay 头照常输出（其主 loss 权重为 0，见 DS 记录），
                                # 但**不**驱动 env.step。若将来启用动态频率，必须：
                                #   ① 把 step_mul 接进 env.step 并做有界裁剪；
                                #   ② 给 delay 监督非零权重；
                                #   ③ 单独做消融。三者缺一不可，不许只改其一。
                                # step_mul_local = max(1, expected_delay)   # 冻结，见上
                                print("step_mul(冻结为常量):", STEP_MUL) if debug else None

                                with torch.no_grad():
                                    # TODO[DS二次]: profile=minimal 且 USE_KL=0 时这份 teacher 前向是浪费；
                                    # 但 teacher_logits 无条件存进 Trajectory(:850)，official 的 KL 需要它，
                                    # 跳过会牵动轨迹构造与校验。SC2 步进是主开销，收益小，暂不优化。
                                    teacher_logits = self.teacher.step_based_on_actions(state, player_memory, player_action, player_select_units_num)
                                    print("teacher_logits:", teacher_logits) if debug else None
                                    # [distill] 【已否证 2026-11-29，勿启用】
                                    # 两轮143种子实测：W=3 +0.9pp p=0.872、W=10 +0.7pp p=0.904，都是零效果；
                                    # 且蒸馏权重叠加推理干预反而 79.0%→73.4%(-5.6pp)，是负资产。
                                    # 根因：KL量级0.000046被VTrace 0.221淹没4800倍，KL匹配分布≠强化目标动作。
                                    # 唯一有效方案：原始SL权重 + MAS_HYBRID=1 doctrine bias=3.0（79.0%）。
                                    # 保留开关仅为复现否证实验，生产环境务必保持默认0。
                                    _dw = os.environ.get("MAS_DISTILL_DOCTRINE", "0").strip()
                                    if _dw == "1":  # [distill]
                                        try:
                                            import sys as _sys
                                            _sys.path.insert(0, os.path.join(os.path.expanduser("~"), "mini-AlphaStar", "experiments", "hybrid"))
                                            from commander_v3 import state_from_obs, pick_command
                                            from arbiter import ACTIONS
                                            from doctrine import decide_bits
                                            _st = state_from_obs(home_obs.observation)
                                            _bits = decide_bits(t=_st["t_s"], used=_st["used"], cap=_st["cap"],
                                                                workers=_st["workers"], army=_st["army"], gw=_st["gw"],
                                                                minerals=_st["minerals"], pylons=_st["pylons"])
                                            _cmd, _name = pick_command(_bits)
                                            if _cmd is not None:
                                                _key = ("build:" + _cmd.target) if _cmd.kind == "build" else _cmd.kind
                                                _ids = sorted(ACTIONS.get(_key, set()))
                                                _w = float(os.environ.get("MAS_DISTILL_W", "3.0"))
                                                _at = teacher_logits.action_type
                                                _idx = torch.tensor(_ids, dtype=torch.long, device=_at.device)
                                                _idx = _idx[(_idx >= 0) & (_idx < _at.shape[-1])]
                                                if _idx.numel() > 0:
                                                    teacher_logits.action_type = _at + torch.zeros_like(_at).index_fill_(-1, _idx, _w)
                                            if not hasattr(self, "_distill_log_n") or self._distill_log_n < 3:  # [distill]
                                                self._distill_log_n = getattr(self, "_distill_log_n", 0) + 1
                                                print("[distill] cmd=%s bits=%s ids=%s w=%s" % (_name, _bits, _ids if _cmd is not None else [], os.environ.get("MAS_DISTILL_W","3.0")), flush=True)
                                        except Exception as _e:
                                            print("[distill] hook failed: %r" % (_e,), flush=True)

                                env_actions = [player_function_call]

                                player_action_spec = action_spec[0]
                                action_masks = RU.get_mask(player_action, player_action_spec)
                                unit_type_entity_mask = RU.get_unit_type_mask(player_action, home_obs.observation)
                                print('unit_type_entity_mask', unit_type_entity_mask) if debug else None

                                z = None

                                timesteps = env.step(env_actions, step_mul=STEP_MUL)  # STEP_MUL step_mul
                                [home_next_obs] = timesteps
                                total_frames += 1 * STEP_MUL
                                episode_frames += 1 * STEP_MUL

                                # 第 84 轮（DS，#55）：actor 进度写**独立 trace 文件**。
                                # 目的：soak#2/#3 在 t≈240 s 后"全部安静"，需要区分
                                #   ① actor 停了 ② actor 在跑但 episode 不结束 ③ 只是日志被覆盖。
                                # 每 100 步一行，append 模式，不与任何进程共享 fd。
                                _tr = os.environ.get("MAS_ACTOR_TRACE", "").strip()
                                if _tr:
                                    _sc = getattr(self, "step_count", 0)
                                    if _sc % 100 == 0:
                                        try:
                                            with open(_tr, "a") as _tf:
                                                _tf.write("[a%02d] step=%d ep_frames=%d total=%d\n"
                                                          % (self.idx, _sc, episode_frames, total_frames))
                                        except Exception:
                                            pass
                                del env_actions, timesteps

                                # fix the action delay
                                # player_action.delay = torch.tensor([[STEP_MUL]], dtype=player_action.delay.dtype,
                                #                                    device=player_action.delay.device)

                                reward = float(home_next_obs.reward)
                                print("reward: ", reward) if 0 else None

                                is_final = home_next_obs.last()

                                # calculate the build order
                                # [MAS_BO_TAG_DEDUP] =1 用tag历史去重，避免采气进出污染BO
                                _bu_new_types = []
                                if _MAS_BO_TAG_DEDUP:
                                    # [pseudo_v2] 收集本步新造种类(built_unit v2用)
                                    if _MAS_PSEUDO_BUILTUNIT_V2 or _MAS_BO_V2:  # [bo_v2] 两个奖励都需要新单位信息
                                        from pysc2.lib.features import FeatureUnit as _FU2
                                        _raw_bu = home_next_obs.observation["raw_units"]
                                        _my_bu = _raw_bu[_raw_bu[:, _FU2.alliance] == 1]
                                        _bu_new_units = [(int(ut), (round(float(x),1), round(float(y),1)))
                                                         for t, ut, x, y in zip(_my_bu[:, _FU2.tag], _my_bu[:, _FU2.unit_type], _my_bu[:, _FU2.x], _my_bu[:, _FU2.y])
                                                         if int(t) not in ever_seen_tags]
                                        _bu_new_types = [ut for ut, pos in _bu_new_units]
                                    player_bo = L.calculate_build_order_by_tag(player_bo, ever_seen_tags, home_obs.observation, home_next_obs.observation)
                                else:
                                    player_bo = L.calculate_build_order(player_bo, home_obs.observation, home_next_obs.observation)
                                print("player build order:", player_bo) if debug else None

                                # calculate the unit counts of bag
                                player_ucb = (L.calculate_unit_counts_bow(home_obs.observation).reshape(-1).numpy().tolist()
                                  if not NO_REPLAY_LEARN else None)  # [pseudo]

                                game_loop = home_obs.observation.game_loop[0]
                                print("game_loop", game_loop) if debug else None

                                # [pseudo_v2] 伪奖励预计算到独立字段（不进winloss reward）
                                _pseudo_bo_reward = 0.0
                                _pseudo_bu_reward = 0.0
                                if _MAS_BO_V2:
                                    for _ut, _pos in _bu_new_units:
                                        _pseudo_bo_reward += _bo_tracker.step(_ut, _pos)
                                if _MAS_PSEUDO_BUILTUNIT_V2:
                                    _pseudo_bu_reward = _bu_tracker.step(_bu_new_types, game_loop)
                                # battle/unit_loss 暂不接loss（无专属baseline），保留计算供调试
                                _pseudo_battle_debug = 0.0
                                if _MAS_PSEUDO_BATTLE:
                                    _sc = home_next_obs.observation.get("score_by_category", None)
                                    if _sc is not None:
                                        _km = float(np.sum(_sc["killed_minerals"]))
                                        _kv = float(np.sum(_sc["killed_vespene"]))
                                        _pseudo_battle_debug = _battle_tracker.step(_km, _kv, None)

                                # 2026-11-20：宏观指标时序采样（每 15 游戏秒一次）。
                                # 供 experiments/macro_metrics.py 计算 APU/PBR/RUR/TR；
                                # 不设 EVAL_MACRO_TRACE 时零开销。只写本进程自己的文件，不共享 fd。
                                _mt = os.environ.get("EVAL_MACRO_TRACE", "").strip()
                                if _mt and (_mt.endswith(os.sep) or os.path.isdir(_mt)):
                                    # 传目录时按局命名，避免并发多局写同一个文件
                                    _base = os.path.basename(os.environ.get("EVAL_OUT", "eval.txt"))
                                    _mt = os.path.join(_mt, _base.replace(".txt", "") + ".jsonl")
                                if _mt:
                                    _last = getattr(self, "_macro_last_loop", -10 ** 9)
                                    if game_loop - _last >= 15 * 22.4:
                                        self._macro_last_loop = game_loop
                                        try:
                                            _ob = home_obs.observation
                                            _pl = _ob.player
                                            _rec = {
                                                "loop": int(game_loop),
                                                "t_s": round(game_loop / 22.4, 1),
                                                "food_used": int(_pl.food_used),
                                                "food_cap": int(_pl.food_cap),
                                                "minerals": int(_pl.minerals),
                                                "vespene": int(_pl.vespene),
                                                "army": int(getattr(_pl, "army_count", -1)),
                                                "idle_workers": int(getattr(_pl, "idle_worker_count", -1)),
                                                "workers": int(getattr(_pl, "food_workers", -1)),
                                            }
                                            _sc = getattr(_ob, "score_by_category", None)
                                            if _sc is not None:
                                                try:
                                                    _rec["collected_minerals"] = float(_sc["collected_minerals"])
                                                    _rec["collected_vespene"] = float(_sc["collected_vespene"])
                                                    _rec["killed_minerals"] = float(_sc["killed_minerals"])
                                                except Exception:
                                                    pass
                                            # 自己的建筑/单位类型计数：用 id 记录，离线再映射成名字
                                            try:
                                                _cnt = {}
                                                for _u in _ob.raw_units:
                                                    if _u.alliance == 1:
                                                        _k = str(int(_u.unit_type))
                                                        _cnt[_k] = _cnt.get(_k, 0) + 1
                                                _rec["own"] = _cnt
                                            except Exception:
                                                _rec["own"] = {}
                                            with open(_mt, "a") as _mf:
                                                _mf.write(json.dumps(_rec, ensure_ascii=False) + "\n")
                                        except Exception as _e:
                                            # 采样失败要留下痕迹，否则"没生成文件"无法定位
                                            try:
                                                import traceback as _tb
                                                with open(str(_mt) + ".err", "a") as _ef:
                                                    _ef.write("loop=%s %r\n%s\n" % (game_loop, _e, _tb.format_exc()[:800]))
                                            except Exception:
                                                pass

                                points = get_points(home_next_obs)

                                if MAS_DENSE_REWARD and not is_final:
                                    _o2 = home_next_obs.observation
                                    _sbc2 = _o2['score_by_category']
                                    _k = float(np.sum(_sbc2['killed_minerals']) + np.sum(_sbc2['killed_vespene']))
                                    _l = float(np.sum(_sbc2['lost_minerals']) + np.sum(_sbc2['lost_vespene']))
                                    _trade = _k - _l
                                    _d = 0.0 if last_trade is None else (_trade - last_trade)
                                    last_trade = _trade
                                    if MAS_DENSE_REWARD == 1:
                                        _gl2 = float(np.sum(home_next_obs.observation['game_loop']))
                                        if _gl2 < 10000: _tf = 1.0
                                        elif _gl2 < 20000: _tf = 0.5
                                        elif _gl2 < 30000: _tf = 0.25
                                        else: _tf = 0.0
                                    else:
                                        _tf = 1.0
                                    reward = MAS_DENSE_W * _d / MAS_DENSE_SCALE * _tf
                                    dense_sum += reward
                                elif USE_MIDDLE_REWARD:
                                    if last_points is not None:
                                        reward = points - last_points
                                    else:
                                        reward = 0.
                                last_points = points
                                if os.environ.get("MAS_SCORE_TRACE","0")=="1" and (self.step_count % 200 == 0):
                                    _o3 = home_next_obs.observation
                                    _sbc3 = _o3['score_by_category']
                                    _sc3 = _o3['score_cumulative']
                                    print('[SCORE] gl=%s col=%s kill=%s lost=%s food=%s'
                                          % (float(game_loop),
                                             int(np.sum(_sc3['collected_minerals'])),
                                             int(np.sum(_sbc3['killed_minerals'])),
                                             int(np.sum(_sbc3['lost_minerals'])),
                                             int(_o3['player']['food_used'])), flush=True)

                                if is_final:
                                    game_outcome = home_next_obs.reward

                                    o = home_next_obs.observation
                                    killed_minerals = np.sum(o['score_by_category']['killed_minerals'])
                                    killed_vespene = np.sum(o['score_by_category']['killed_vespene'])

                                    killed_points = float(killed_minerals + killed_vespene)
                                    if MAS_DENSE_REWARD and os.environ.get("MAS_SCORE_TRACE","0")=="1":
                                        print("[DENSE-EP] outcome=%s dense_sum=%.3f kill=%s lost=%s" % (
                                            game_outcome, dense_sum,
                                            int(killed_minerals), int(np.sum(o['score_by_category']['lost_minerals']))), flush=True)
                                    if os.environ.get("MAS_SCORE_TRACE","0")=="1":
                                        _os = home_next_obs.observation
                                        print("[FINAL-SCORE] outcome=%s kill=%s lost=%s col=%s gl=%s" % (
                                            game_outcome,
                                            int(np.sum(_os['score_by_category']['killed_minerals'])),
                                            int(np.sum(_os['score_by_category']['lost_minerals'])),
                                            int(np.sum(_os['score_cumulative']['collected_minerals'])),
                                            _os['game_loop']), flush=True)

                                    del killed_minerals, killed_vespene, o

                                    if game_outcome == 1:
                                        outcome = 1
                                    elif game_outcome == 0:
                                        # outcome = 0
                                        if killed_points > WIN_THRESHOLD:
                                            outcome = 1
                                        else:
                                            outcome = 0
                                        #     # if killed_points > 1000 and killed_points <= WIN_THRESHOLD:
                                        #     #     outcome = 0
                                        #     # else:
                                        #     #     outcome = -1
                                        #     outcome = 0
                                        #     # print("agent_{:d} get outcome".format(self.idx), outcome) if 1 else None
                                    else:
                                        outcome = -1

                                    if not USE_DEFINED_REWARD_AS_REWARD:
                                        reward = float(outcome)
                                        if outcome == 0 and not TRAIN_REWARD_DRAW0:
                                            reward = killed_points / float(WIN_THRESHOLD)
                                        # [DRAW REWARD ZERO] MAS_TRAIN_REWARD_DRAW0=1时
                                        # 平局reward保持outcome=0.0,不再按击杀给正分

                                    print("agent_{:d} get final reward".format(self.idx), reward) if 1 else None
                                    # ---- 第 73 轮（GLM，Kimi-13）：native 与 custom 分开记 ----
                                    # `game_outcome` 是 SC2 原生结果（1胜/0平/-1负）；
                                    # `outcome` 是自定义口径（平局按 killed_points 重分类）。
                                    # **对外报告的"胜率"默认只用 native**，custom 另名，
                                    # 两者混用会把"击杀多的平局"算成胜利，虚高涨势。
                                    native_outcome = int(game_outcome)
                                    print("agent_{:d} get outcome".format(self.idx), outcome,
                                          flush=True) if 1 else None          # custom 口径（旧 grep 兼容）
                                    print("agent_{:d} get native_outcome".format(self.idx),
                                          native_outcome, flush=True) if 1 else None  # SC2 原生口径

                                    final_outcome = outcome
                                    final_points = points  # killed_points / float(WIN_THRESHOLD)

                                    # 第 97 轮（DS，Kimi 1.3）：队列同时带 native 与 custom。
                                    # 统计用 native（真胜），但奖励仍走 custom（平局击杀>4000 记 +1），
                                    # 所以必须**两个都记**：若 custom 涨而 native 不涨，那是刷击杀，不是学赢。
                                    # [pv tracking][DS 12-03] 带本局最后一步的 policy_version，
                                    # 让 PS 能记录胜率窗口跨了多少模型版本
                                    _pv_for_winloss = -1
                                    try:
                                        if self._batch_srv is not None:
                                            _pv_for_winloss = int(self._batch_srv.read_policy_version())
                                    except Exception:
                                        pass
                                    self.q_winloss.put((int(native_outcome), int(final_outcome), _pv_for_winloss))
                                    # 第 86 轮（DS，#93）：G6 的**触发开关**。
                                    # 正常运行时两个 put 间隔是微秒级，points 侧永远不会 Empty，
                                    # 于是"错位"这条路径**测不出来**（这正是它活着这么久的原因）。
                                    # MAS_TEST_PUT_GAP=3 人为拉开 3 秒，配合 MAS_QUEUE_TIMEOUT=1，
                                    # 保证 points.get 至少 Timeout 一次 —— 旧代码在这里就会永久错位。
                                    # 默认 0 = 不改变任何行为。
                                    _test_gap = float(os.environ.get("MAS_TEST_PUT_GAP", "0") or 0)
                                    if _test_gap > 0:
                                        sleep(_test_gap)
                                    self.q_points.put(final_points)

                                    reward = final_outcome

                                    is_final_trajectory = True
                                    if outcome == 1:
                                        is_win_trajectory = True

                                    gc.collect() 
                                else:
                                    pass

                                # note, original AlphaStar pseudo-code has some mistakes, we modified 
                                # them here

                                del points

                                if 0:
                                    state.to('cpu')
                                    baseline_state = [l.to('cpu') for l in baseline_state]
                                    player_memory = [l.to('cpu') for l in player_memory]
                                    player_logits.to('cpu')
                                    teacher_logits.to('cpu')
                                    player_action.to('cpu')
                                    player_select_units_num = player_select_units_num.to('cpu')
                                    entity_num = entity_num.to('cpu')

                                print("agent_{:d} get reward".format(self.idx), reward) if 0 else None
                                print("player_action.delay:", player_action.delay) if debug else None

                                traj_step = Trajectory(
                                    state=state,
                                    baseline_state=baseline_state,
                                    baseline_state_op=None,  # when fighting with computer, we don't use opponent state
                                    # 第 18 轮：Trajectory.memory 要的是「本步 forward **之前**」的
                                    # hidden。local 模式下 `last_trajectory_memory` 就是传进去的
                                    # `player_memory`（R15 [D] 实测 0.000e+00），两者等价；
                                    # batch 模式下 actor 不再持有 hidden，只能由 server 回传。
                                    memory=(self.infer.last_trajectory_memory
                                            if self.infer is not None else player_memory),
                                    z=z,
                                    masks=action_masks,
                                    unit_type_entity_mask=unit_type_entity_mask,
                                    action=player_action,
                                    behavior_logits=player_logits,
                                    teacher_logits=teacher_logits,      
                                    is_final=is_final,                                          
                                    reward=reward,
                                    player_select_units_num=player_select_units_num,
                                    entity_num=entity_num,
                                    build_order=player_bo,
                                    z_build_order=(player_bo if not NO_REPLAY_LEARN else None),  # [pseudo]
                                    unit_counts=(player_ucb if not NO_REPLAY_LEARN else None),  # [pseudo]
                                    z_unit_counts=(player_ucb if not NO_REPLAY_LEARN else None),  # [pseudo]
                                    game_loop=game_loop,
                                    last_list=last_list,
                                    # [pseudo_v2] 预计算伪奖励（独立baseline用，不进winloss reward）
                                    r_bo_v2=(_pseudo_bo_reward if _MAS_BO_V2 else 0.0),
                                    r_bu_v2=(_pseudo_bu_reward if _MAS_PSEUDO_BUILTUNIT_V2 else 0.0),
                                    is_padding=False,
                                )

                                del state, baseline_state, player_memory, z
                                del action_masks, unit_type_entity_mask, player_logits, teacher_logits
                                del player_select_units_num, entity_num
                                _last_r = float(reward)
                                del reward, game_loop
                                if last_list is not None:
                                    del last_list

                                if self.is_training:
                                    print('is_final_trajectory', is_final_trajectory) if debug else None
                                    trajectory.append(traj_step)
                                    if MAS_REWARD_SPREAD > 1 and is_final and len(trajectory) > 1:
                                        _K = min(MAS_REWARD_SPREAD, len(trajectory))
                                        for _i in range(len(trajectory) - _K, len(trajectory)):
                                            trajectory[_i] = trajectory[_i]._replace(reward=_last_r / _K)
                                        if os.environ.get("MAS_SPREAD_TRACE", "0") == "1":
                                            print("[SPREAD] K=%d last_r=%.3f sum=%.3f" % (_K, _last_r, _last_r), flush=True)
                                del traj_step
                                self.step_count += 1

                                # player_memory = tuple(h.detach().clone() for h in player_new_memory)
                                # 第 24 轮修正（重要）：这里**必须**给 `player_memory` 重新绑定，
                                # 无论哪种模式。原因：上面第 563 行有
                                #     del state, baseline_state, player_memory, z
                                # 把它**解绑**了，而下一帧 `self.infer.step(state, player_memory, ...)`
                                # 和第 419 行的 `teacher.step_based_on_actions(..., player_memory, ...)`
                                # 仍然引用它 —— 不重新绑定就是
                                #     UnboundLocalError: local variable 'player_memory' referenced before assignment
                                # （第 18 轮我在这里加了 `if not is_batch:` 守卫，batch 模式下跳过了赋值，
                                #   于是第一次 smoke test 就撞上这个错误。守卫"少做一件事"和
                                #   "多做一件事"一样会破坏既有假设。）
                                #
                                # batch 模式下赋什么：用 `last_trajectory_memory`（server 回传的
                                # **本步输入** hidden）。这样：
                                #   - 语义一致（与填进 Trajectory.memory 的是同一个量）；
                                #   - teacher 的 teacher-forcing 也用同一份 hidden，不会错位；
                                #   - `step()` 在 batch 模式本来就会忽略这个入参，所以不会双重推进。
                                if self.infer is None or not self.infer.is_batch:
                                    player_memory = player_new_memory
                                else:
                                    player_memory = self.infer.last_trajectory_memory
                                del home_obs
                                home_obs = home_next_obs
                                del home_next_obs
                                last_delay = expected_delay
                                last_action_type = player_action.action_type.item()
                                last_repeat_queued = player_action.queue.item()
                                last_list = [last_delay, last_action_type, last_repeat_queued]

                                del last_delay, last_action_type, last_repeat_queued
                                del player_action, player_new_memory

                                if self.is_training and len(trajectory) >= AHP.sequence_length:                    
                                    # [FLOW PROBE] actor送出前: 检查这批段里reward是否含非零
                                    if os.environ.get("MAS_FLOW_PROBE", "0") == "1" and self.idx == 0:
                                        _rs = [float(t.reward) for t in trajectory]
                                        _nz = sum(1 for x in _rs if x != 0)
                                        print("[FLOW-ACTOR] send n=%d reward非零=%d 值=%s"
                                              % (len(_rs), _nz, [x for x in _rs if x != 0][:5]), flush=True)
                                    trajectories = RU.stack_namedtuple(trajectory)
                                    del trajectory

                                    if self.player.learner is not None:
                                        if self.player.learner.is_running:
                                            print("Learner send_trajectory!") if debug else None
                                            # with self.buffer_lock:

                                            self.player.learner.send_trajectory(trajectories)

                                            # ---- 第 58 轮：真实轨迹落盘（只用于验收，默认关闭）----
                                            # 为什么需要：T8/T9 的 rho 都是在**手工拼的 tensor** 或
                                            # 假 reward 上算的。要证明「batch 路径产出的轨迹能直接喂
                                            # 训练」，必须拿**真实 env 观测 + 真实权重**跑出来的轨迹，
                                            # 再离线重算 rho。
                                            # 触发：MAS_DUMP_TRAJ=<文件路径>；只落**第一条**（幂等）。
                                            # 计时开销：每个 16 步做一次 os.path.exists，可忽略。
                                            #
                                            # ⚠️ 必须把**当时的权重**一起落盘：rho 的分母是
                                            # behavior_logits，分子要拿同一份权重重算才有意义。
                                            # 只存轨迹、事后用 SL checkpoint 重算，rho 天然不等于 1，
                                            # 那样测出来的是「训练进程走了多远」，不是「链路对不对」。
                                            _dump = os.environ.get("MAS_DUMP_TRAJ", "")
                                            # ⚠️ 只让 actor 0 攒：8 条轨迹的 state 是实体级张量
                                            # （128×1856×4B×8 步 ≈ 60 MB/条），30 个 actor 一起攒
                                            # 就是 ~14 GB，会直接把显存/内存打爆。
                                            if _dump and self.idx == 0 and not os.path.exists(_dump):
                                                try:
                                                    # ---- 第 66 轮：落**一整批**轨迹，不是一条 ----
                                                    # 为什么：`rl_loss` 里的 `AHP.sequence_length × AHP.learner_batch_size`
                                                    # 是硬编码的（= 8 × 8），所以离线复算六头 rho 必须
                                                    # 凑够 `batch_size` 条轨迹，否则形状永远对不上
                                                    # （第 64 轮四次失败的根因，见 DS11 §64.13）。
                                                    _need = int(AHP.learner_batch_size)
                                                    if not hasattr(self, "_dump_buf"):
                                                        self._dump_buf = []
                                                    if len(self._dump_buf) < _need:
                                                        self._dump_buf.append(trajectories)
                                                    if len(self._dump_buf) == _need:
                                                        # 第 73 轮（Kimi-05 第 3 条）：**优先落共享快照**。
                                                        # 原来落的是 `global_model` 的当前权重，而这条轨迹是 server 当时的快照产生的 ——
                                                        # 两者可能差很多个 step，拿它去离线重算 rho 等于换了一份权重。
                                                        _snap = (getattr(self._batch_srv, "snapshot", None)
                                                                 if self._batch_srv is not None else None)
                                                        _snap_got = _snap.read() if _snap is not None else None
                                                        if _snap_got is not None:
                                                            _pv_snap, _hash, _sd = _snap_got
                                                            _src_name = "shared_snapshot"
                                                        else:
                                                            _sd_src = (self.global_model
                                                                       if self.global_model is not None
                                                                       else self.agent.agent_nn.model)
                                                            _sd = {k: v.detach().cpu().clone()
                                                                   for k, v in _sd_src.state_dict().items()}
                                                            _hash = ""
                                                            _src_name = "global_model"
                                                        # 30 个 actor 会同时看到"文件不存在"，
                                                        # 直接 save 到同一路径会互相截断 -> 先写临时文件再原子替换。
                                                        _tmp = "%s.tmp%d" % (_dump, os.getpid())
                                                        _pv = (int(self._batch_srv.read_policy_version())
                                                               if self._batch_srv is not None else -1)
                                                        torch.save({"trajs": self._dump_buf,
                                                                    "traj": self._dump_buf[0],
                                                                    "state_dict": _sd,
                                                                    "policy_version": _pv,
                                                                    "actor": self.idx,
                                                                    "batch_size": _need},
                                                                   _tmp)
                                                        os.replace(_tmp, _dump)
                                                        self._dump_buf = []   # 落盘后立刻释放
                                                        print("[%s] 已落盘 %d 条真实轨迹 -> %s（mode=%s, %d 个参数张量, pv=%d, src=%s, hash=%s）"
                                                              % (self.name, _need, _dump,
                                                                 "batch" if (self.infer is not None
                                                                             and self.infer.is_batch) else "local",
                                                                 len(_sd), _pv, _src_name,
                                                                 _hash or "n/a"),
                                                              flush=True)
                                                except Exception as _e:
                                                    print("[%s] 轨迹落盘失败: %r" % (self.name, _e), flush=True)

                                            # if 0 and is_final_trajectory:
                                            #     self.player.learner.send_final_trajectory(trajectories)

                                            # if 0 and is_win_trajectory:
                                            #     self.player.learner.send_win_trajectory(trajectories)

                                        else:
                                            print("Learner stops!")

                                            print("Actor also stops!")
                                            return

                                    trajectory = []
                                    del trajectories

                                    is_final_trajectory = False
                                    is_win_trajectory = False

                                # use max_frames to end the loop
                                # whether to stop the run
                                if self.max_frames and total_frames >= self.max_frames:
                                    print("Beyond the max_frames, return!")
                                    raise Exception

                                # use max_frames_per_episode to end the episode
                                if self.max_frames_per_episode and episode_frames >= self.max_frames_per_episode:
                                    print("Beyond the max_frames_per_episode, break!")
                                    break

                            # ---- [P3 FIX] 终局段单独成段，禁止跨局拼接 ----
                            # :428 的 trajectory=[] 在 opponent 循环之前（每对手一次），
                            # 而 :922 只在 len>=8 送段、送后清空；while not is_final 退出时
                            # 残留的 1-7 步（含 is_final=True、唯一带 reward 的步）
                            # 会在下一局继续累加，拼成跨局段（state/reward 错位、
                            # LSTM hidden 不连续、discount 截断失效）。
                            # 修法：episode 结束时把尾段 padding 到 8 步，padding 步
                            # masks=0（官方语义 "0 if final_step"）→ 被 VTrace/UPGO/KL/熵
                            # 自动屏蔽，无需改 17 处 sequence_length 硬编码。
                            # 开关：MAS_P3_FIX=0 可关闭，便于同批对照。
                            if os.environ.get("MAS_P3_FIX", "1") == "1" and \
                                    self.is_training and 0 < len(trajectory) < AHP.sequence_length:
                                _r = len(trajectory)
                                _pad_n = AHP.sequence_length - _r
                                _tmpl = trajectory[-1]
                                for _i in range(_pad_n):
                                    trajectory.append(_tmpl._replace(
                                        is_final=True,
                                        reward=0.0,
                                        masks=[0, 0, 0, 0, 0, 0],
                                        r_bo_v2=0.0,
                                        r_bu_v2=0.0,
                                        is_padding=True,
                                    ))
                                if os.environ.get("MAS_P3_TRACE", "0") == "1":
                                    _rs = [float(t.reward) for t in trajectory]
                                    _nz = sum(1 for x in _rs if x != 0)
                                    _pos = [i for i, x in enumerate(_rs) if x != 0]
                                    print("[P3-REWARD] actor=%d real=%d pad=%d 非零=%d 位置=%s"
                                          % (self.idx, _r, _pad_n, _nz, _pos), flush=True)
                                _segs = RU.stack_namedtuple(trajectory)
                                if _segs is not None and self.player.learner is not None \
                                        and self.player.learner.is_running:
                                    self.player.learner.send_trajectory(_segs)
                                    if os.environ.get("MAS_P3_TRACE", "0") == "1":
                                        print("[P3-SEG] actor=%d real=%d pad=%d total=%d"
                                              % (self.idx, _r, _pad_n, AHP.sequence_length), flush=True)
                                trajectory = []
                                del _segs, _tmpl, _r, _pad_n

                            # if False:
                            #     with self.results_lock:
                            #         self.coordinator.only_send_outcome(self.player, outcome)

                            # use max_frames_per_episode to end the episode
                            if self.max_episodes and total_episodes >= self.max_episodes:
                                print("Beyond the max_episodes, return!")
                                raise Exception

        except Exception as e:
            print("ActorLoop.run() Exception cause return, Detials of the Exception:", e) if debug else None
            print(traceback.format_exc()) if 1 else None
            pass

        finally:
            # print("results: ", results) if debug else None
            # print("win rate: ", results[2] / (1e-9 + sum(results))) if debug else None

            total_time = time() - training_start_time

            # 第 33 轮：local / batch 通用的吞吐口径。
            # local 模式不经过 batch server，拿不到 `srv.async_summary()`，
            # 所以这里自己算一份，保证两种模式可以用同一个数字对比。
            try:
                _st = getattr(self, "step_count", 0)
                if total_time > 0:
                    print("[%s] steps=%d | 总耗时 %.1f s | 吞吐 %.2f step/s（mode=%s）"
                          % (self.name, _st, total_time, _st / total_time,
                             "batch" if (self.infer is not None and self.infer.is_batch) else "local"),
                          flush=True)
            except Exception:
                pass
            # print('agent_', self.idx, "total_time: ", total_time / 60.0, "min") if debug else None

            # if debug and SAVE_STATISTIC: 
            #     with self.results_lock:
            #         self.coordinator.send_eval_results(self.player, DIFFICULTY, food_used_list, army_count_list, 
            #                                            collected_points_list, used_points_list, 
            #                                            killed_points_list, steps_list, total_time)

            self.is_running = False

            # 第 50 轮：actor 退出时向 server 注销槽位。
            # 作用：让 `AsyncBatchInferenceServer.run()` 的 `alive == 0` 条件**立刻**成立，
            # 而不是靠 `idle_timeout=120 s` 兜底 —— 长跑收尾从 2 min 降到 <1 s。
            # 幂等：重复调用只是再写一次同一个 Array 元素。
            try:
                if self.infer is not None:
                    self.infer.close()
            except Exception:
                pass

    # create env function
    def create_env_one_player(self, player, game_steps_per_episode=GAME_STEPS_PER_EPISODE, 
                              step_mul=STEP_MUL, version=VERSION, 
                              map_name=MAP_NAME, random_seed=RANDOM_SEED):

        player_aif = AgentInterfaceFormat(**AAIFP._asdict())
        agent_interface_format = [player_aif]

        # create env
        print('map name:', map_name) 
        print('player.name:', player.name)
        print('player.race:', player.race)

        # class BotBuild(enum.IntEnum):
        #   """Bot build strategies."""
        #   random = sc_pb.RandomBuild
        #   rush = sc_pb.Rush
        #   timing = sc_pb.Timing
        #   power = sc_pb.Power
        #   macro = sc_pb.Macro
        #   air = sc_pb.Air

        sc2_computer = Bot([Race.terran],
                           Difficulty(DIFFICULTY),
                           [BotBuild.random])

        env = SC2Env(map_name=map_name,
                     players=[Agent(player.race, player.name),
                              sc2_computer],
                     step_mul=step_mul,
                     game_steps_per_episode=game_steps_per_episode,
                     agent_interface_format=agent_interface_format,
                     version=version,
                     random_seed=random_seed)

        return env


def get_points(obs):
    o = obs.observation
    p = o['player']

    food_used = p['food_used']
    army_count = p['army_count']

    collected_minerals = np.sum(o['score_cumulative']['collected_minerals'])
    collected_vespene = np.sum(o['score_cumulative']['collected_vespene'])

    collected_points = collected_minerals + collected_vespene

    used_minerals = np.sum(o['score_by_category']['used_minerals'])
    used_vespene = np.sum(o['score_by_category']['used_vespene'])

    used_points = used_minerals + used_vespene

    killed_minerals = np.sum(o['score_by_category']['killed_minerals'])
    killed_vespene = np.sum(o['score_by_category']['killed_vespene'])

    killed_points = killed_minerals + killed_vespene

    # points = float(0.1 * collected_points + 0.3 * used_points + 0.6 * killed_points)
    # points = points * REWARD_SCALE

    points = min(float(killed_points) / float(WIN_THRESHOLD), 1.0)

    return points


def audit_model_mode(tag, model):
    """第 64 轮（Kimi-06）：打印模型**实际**处于什么模式，而不是假设它已经是 eval。

    为什么需要：R15 我把"两次结果不同"直接归因为 dropout，但从没做过消融；
    而模型里真正会受模式影响的是 **4 层 BatchNorm2d**（spatial_encoder）——
    train 模式下 BN 用当前 batch 的统计量并改写 running_mean/var，
    batch=1 时等于"用单个样本自己归一化自己"。这比 dropout 更隐蔽。
    """
    try:
        bn = [m for m in model.modules()
              if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        do = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
        # 第一个 BN 的 running 统计量：用来判断它有没有被采样过程改写
        rm = float(bn[0].running_mean.abs().mean()) if bn and bn[0].running_mean is not None else -1
        # 只汇总"非零 p"的层数，别把 85 个模块的 p 全打出来（日志会被刷屏）
        _nz = [m for m in do if float(m.p) > 0]
        ds = ("%d 个非零（p=%s）" % (len(_nz), "/".join(sorted({("%.2f" % m.p) for m in _nz})))
              if _nz else "全 0")
        print("[mode] %-16s training=%-5s | BatchNorm %d 个（首个 |running_mean|=%.3g）| Dropout %d 个（p=%s）"
              % (tag, model.training, len(bn), rm, len(do), ds), flush=True)
    except Exception as e:
        print("[mode] %s 审计失败: %r" % (tag, e), flush=True)


def pick_cuda_device(rank, use_cuda_device=True):
    """按 rank 选择设备（T0 修复 cuda 越界 bug，抽成函数以便单测）。

    原实现有两个越界分支：
      rank < 8   -> cuda:<rank>            rank 4-7 在 4 卡机器上不存在
      rank >= 8  -> cuda:(rank-8)%7+1      rank 8-14 映射到 cuda:1-7，同样越界
    现改为按实际可见卡数取模；MAS_GPU_LIST 可指定白名单（实测 cuda:0 偏慢 20~45%）。
    """
    if not (use_cuda_device and torch.cuda.is_available()):
        return 'cpu'
    env = os.environ.get("MAS_GPU_LIST", "").strip()
    if env:
        gpus = [int(x) for x in env.replace(" ", "").split(",") if x != ""]
    else:
        gpus = list(range(torch.cuda.device_count()))
    if not gpus:
        return 'cpu'
    return "cuda:" + str(gpus[rank % len(gpus)])


def make_batch_state_shapes():
    """批推理 server 需要的共享内存形状（第 23 轮）。

    这些数值来自 `_probe_state_shape.py` 的实测（第 3 轮）：
      entity (128, 1856) / map (24, 64, 64) / 16 个 scalar 项。
    ⚠️ 不能从模型动态推导：`StateShapes` 必须在 **fork 之前** 用来分配共享内存，
       而那时还没有任何真实 obs。
    """
    from alphastarmini.core.rl.batch_server import StateShapes
    return StateShapes(
        entity_shape=(128, 1856), map_shape=(24, 64, 64),
        scalar_shapes=[(10,), (5,), (5,), (320,), (320,), (64,), (564,), (259,), (7,),
                       (259,), (13,), (320,), (20, 259), (128,), (564,), (2,)])


def Batch_Server_Worker(srv, model_learner, device, ready_ev, idle_timeout=120.0,
                        sync_interval=8.0, pub_lock=None, pv=None, snapshot=None):
    """中心批推理 server 进程（第 23 轮）。

    职责：持有**一份**可 forward 的 agent，跑 `AsyncBatchInferenceServer.run()`。

    ## ⚠️ 为什么不能直接 `a.model = model_learner`（第 23 轮自我更正）

    第一版写的就是「直接指向父进程 share_memory 的那份模型」，理由是"权重天然同步、
    省一份显存"。**这是错的**，它破坏了两件事：

    1. **on-policy 假设**：learner 进程随时在 `optimizer.step()` 写共享模型，
       而 server 随时可能在做 forward —— 一次 forward 内部可能读到"半新半旧"的权重，
       采样分布与任何时刻的策略都对不上，VTrace 的 rho 也就失去意义。
       `batch_server` 原本设计了 `pending_weights`，**只在批边界应用**，正是为了避免这个。
    2. **`ActorVSComputer.set_weights` 会写它**：actor 里定期
       `self.agent.set_weights(...)` 会直接改写共享模型，与 learner 抢写。

    ## 正确做法

    - server 用**自己的模型副本**（1 份，不是每 Worker 一份）；
    - 起一个同步线程，定期把 `model_learner` 的权重塞进 `srv.pending_weights`，
      由 `_serve_batch` 在**批边界**应用 —— 保持原有的正确语义；
    - `ActorVSComputer` 在 batch 模式下**禁用** `set_weights`（见那边的注释）。

    ## ready_ev 的必要性

    **不能**用 `srv.model` 这种 Python 属性通知父进程 —— fork 后是写时复制，
    父进程读不到子进程设的属性（第 21 轮踩过，父进程卡 60 秒超时）。
    """
    try:
        import threading
        from alphastarmini.core.arch.agent import Agent

        a = Agent()                      # 自己的副本（不指向 model_learner）
        a.model.to(device)
        a.model.eval()
        audit_model_mode("batch_server", a.model)
        srv.agent = a

        # 先把当前权重灌一次，避免 server 用随机初始化跑第一批
        try:
            srv.pending_weights = {k: v.detach().clone()
                                   for k, v in model_learner.state_dict().items()}
        except Exception as e:
            print("[batch_server] 初始权重拷贝失败（下一轮会重试）: %r" % e, flush=True)

        stop_ev = threading.Event()

        def _sync_loop():
            _last = -1
            while not stop_ev.is_set():
                try:
                    if snapshot is not None:
                        # 第 73 轮（Kimi-05）：从**全局唯一快照**读。
                        # 只读变化的版本，且读到的字节与 (ver, hash) 严格对应。
                        # 轮询 0.5 s 只是检查版本号，真正拷贝只在版本变化时发生。
                        got = snapshot.read_if_newer(_last)
                        if got is not None:
                            _ver, _hash, _sd = got
                            srv.pending_weights = _sd
                            srv.pending_version = _ver
                            srv.pending_hash = _hash
                            _last = _ver
                    else:
                        # 回落路径：无共享快照时维持旧行为（每 Worker 各拷一份）
                        if pub_lock is not None:
                            pub_lock.acquire()
                        try:
                            _sd = {k: v.detach().clone()
                                   for k, v in model_learner.state_dict().items()}
                            _ver = int(pv.value) if pv is not None else -1
                        finally:
                            if pub_lock is not None:
                                pub_lock.release()
                        srv.pending_weights = _sd
                        srv.pending_version = _ver
                except Exception:
                    pass
                stop_ev.wait(0.5 if snapshot is not None else sync_interval)

        th = threading.Thread(target=_sync_loop, daemon=True)
        th.start()

        srv.policy_version_ref = pv
        print("[batch_server] 就绪（独立模型副本 + %.0fs 周期同步到批边界，pub_lock=%s，"
              "snapshot=%s），device=%s"
              % (sync_interval, pub_lock is not None,
                 "共享快照" if snapshot is not None else "各自拷贝", device), flush=True)
        ready_ev.set()

        rounds = srv.run(max_rounds=None, idle_timeout=idle_timeout, supervise=False)
        stop_ev.set()
        print("[batch_server] 退出，rounds=%s %s" % (rounds, srv.async_summary()), flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            srv.mark_exited(0)
        except Exception:
            pass
        ready_ev.set()
        print("[batch_server] 异常退出: %r" % e, flush=True)


def Worker(synchronizer, rank, optimizer, q_winloss, q_points, v_steps, use_cuda_device, model_learner, device_learner, log_path, model_teacher=None, device_teacher=None, batch_srv=None, pub_lock=None, pv=None, sum_update_norm=None):
    torch.manual_seed(RANDOM_SEED + rank)

    # ---- 第 24 轮：spawn 子进程必须自己把 absl flags 解析掉 ----
    # 现象：spawn 模式下子进程重新 import 本模块，flags 处于「未解析」状态；
    #       而创建 SC2Env 时会访问 `--sc2_run_config`，于是抛
    #         absl.flags._exceptions.UnparsedFlagAccessError:
    #         Trying to access flag --sc2_run_config before flags were parsed.
    #       fork 模式不会有这个问题（继承父进程已解析的状态），
    #       但 `test()` 在父进程已经初始化了 CUDA，fork 又会报
    #         Cannot re-initialize CUDA in forked subprocess
    #       —— 所以只能 spawn + 在这里补解析。这是 spawn 的常规做法。
    try:
        from absl import flags as _absl_flags
        if not _absl_flags.FLAGS.is_parsed():
            try:
                _absl_flags.FLAGS(["x"])          # 用全部默认值解析
            except Exception:
                _absl_flags.FLAGS.mark_as_parsed()
    except Exception:
        pass

    # with synchronizer:
    #     print('module name:', "worker")
    #     print('parent process:', os.getppid())
    #     print('process id:', os.getpid())

    # ---- 第 66 轮：把 policy_version 的共享变量挂到**本进程**的 srv 上 ----
    # 踩过的坑：`Batch_Server_Worker` 里也有一行 `srv.policy_version_ref = pv`，
    # 但那是在 **server 进程**里设的，actor 所在的 Worker 进程看不到
    # （fork/spawn 后是两份内存，同第 21 轮"父进程 getattr(srv,'model') 永远 None"）。
    # 结果 `read_policy_version()` 回落到 `applied_version`（也只有 server 进程有），
    # 落盘里记成 -1。这里在 Worker 进程里再挂一次，actor 就能读到真正的版本号。
    if batch_srv is not None and pv is not None:
        try:
            batch_srv.policy_version_ref = pv
        except Exception:
            pass

    # FIX(T0): 原实现 `str(rank)` 在 rank>=4 时会取到不存在的 cuda:4..7，
    # 且 rank>=8 分支 `(rank-8)%7+1` 同样越界 -> 真实训练配置下必然报错。
    cuda_device = pick_cuda_device(rank, use_cuda_device)
    # 2026-12-08: 把进程的"当前设备"显式设到自己的卡上。
    # 不设的话默认是 cuda:0，任何 CUDA 初始化（上下文+kernel ≈1.13GB）都记在 GPU0 上，
    # 18 个进程 × 1.13GB ≈ 20GB 白白占住 GPU0。
    if use_cuda_device and torch.cuda.is_available() and str(cuda_device).startswith('cuda:'):
        try:
            torch.cuda.set_device(int(str(cuda_device).split(':')[1]))
        except Exception as _e:
            print('[DEV] set_device 失败:', _e, flush=True)
    if os.environ.get('MAS_ALLOC_DBG','0')=='1':
        import torch as _t
        print('[ALLOC] rank=%d 设备=%s  进Worker时 GPU0分配=%.1fMB 当前device=%d'
              % (rank, cuda_device, _t.cuda.memory_allocated(0)/1048576.0,
                 _t.cuda.current_device()), flush=True)

    league = League(
        initial_agents={
            race: get_supervised_agent(race, path=MODEL_PATH, model_type=MODEL_TYPE, 
                                       restore=True, device=cuda_device)
            for race in [Race.protoss]
        },
        main_players=1, 
        main_exploiters=0,
        league_exploiters=0)

    # we only call the first process (rank 0) to save the loss info
    if os.environ.get('MAS_ALLOC_DBG','0')=='1':
        import torch as _t
        print('[ALLOC] rank=%d 建完联盟后 GPU0分配=%.1fMB'
              % (rank, _t.cuda.memory_allocated(0)/1048576.0), flush=True)
    if rank == 0:
        need_save_result = NEED_SAVE_RESULT
    else:
        need_save_result = 0

    if need_save_result:
        summary_path = log_path + "_" + str(rank) + "/"
        writer = SummaryWriter(summary_path) if need_save_result else None
    else:
        writer = None

    # results_lock = threading.Lock()
    # coordinator = Coordinator(league, winrate_scale=WINRATE_SCALE, output_file=OUTPUT_FILE, results_lock=results_lock, writer=writer)
    # coordinator.set_uninitialed_results(actor_nums=ACTOR_NUMS, episode_nums=MAX_EPISODES)

    learners = []
    actors = []

    process_lock = synchronizer if USE_UPDATE_LOCK else None

    try:

        for idx in range(league.get_learning_players_num()):
            player = league.get_learning_player(idx)

            # player.agent.agent_nn.model = model_learner
            # player.agent.agent_nn.model.load_state_dict(model_learner.state_dict())
            if use_cuda_device:
                player.agent.agent_nn.model.to(cuda_device)

            player.agent.set_rl_training(IS_TRAINING)

            buffer_lock = threading.Lock()
            learner = Learner(player, rank, v_steps, cuda_device, optimizer=optimizer, global_model=model_learner,
                              sum_update_norm=sum_update_norm,
                              max_time_for_training=MAX_TIME_FOR_TRAINING, lr=LR, 
                              weight_decay=WEIGHT_DECAY, baseline_weight=BASELINE_WEIGHT, is_training=IS_TRAINING, 
                              buffer_lock=buffer_lock, writer=writer, use_opponent_state=USE_OPPONENT_STATE,
                              no_replay_learn=NO_REPLAY_LEARN, num_epochs=NUM_EPOCHS,
                              count_of_batches=COUNT_OF_BATCHES, buffer_size=BUFFER_SIZE,
                              use_random_sample=USE_RANDOM_SAMPLE, only_update_baseline=ONLY_UPDATE_BASELINE,
                              need_save_result=need_save_result, process_lock=process_lock,
                              update_params_interval=UPDATE_PARAMS_INTERVAL,
                              # 第 86 轮（DS，#95）：H4 的修复**在 Worker→Learner 这条链上一直是缺的**。
                              # `Worker(..., pub_lock=None, pv=None)` 收得到这两个参数，但构造 Learner 时没往下传，
                              # 于是 `self.policy_version is None` → `pv.value += 1` 永不执行。
                              # 实测（00:27 冒烟）：4 次 optimizer step，`[PV]` 一行都没有 = pv 是 None。
                              # 传下去之后，pv 才会随 step 增长，轨迹里的 policy_version 才有意义。
                              pub_lock=pub_lock, policy_version=pv)
            learners.append(learner)

            # ==== 2026-12-11 教师锚点显式化（MAS_RL_TEACHER_PATH）====
            # 原实现：get_supervised_agent 默认 path="./model/" + 文件名词典序取最后一个
            #   ⇒ 往 model/ 里放任何一个新 sl_*.pth 就会静默改变 KL 的锚点（可复现性炸弹）。
            # 新优先级：MAS_RL_TEACHER_PATH（精确文件）> MAS_RL_INIT_MODEL（复用起点）> 旧逻辑
            #   + 无论哪支，启动时打印绝对路径与 sha256 前 8 位，便于肉眼审计。
            _tfile = os.environ.get("MAS_RL_TEACHER_PATH") or os.environ.get("MAS_RL_INIT_MODEL") or ""
            if _tfile and os.path.isfile(_tfile):
                _abs = os.path.abspath(_tfile)
                try:
                    _h = hashlib.sha256(open(_abs, "rb").read()).hexdigest()[:8]
                except Exception:
                    _h = "n/a"
                _init_abs = os.path.abspath(os.environ.get("MAS_RL_INIT_MODEL", "")) if os.environ.get("MAS_RL_INIT_MODEL") else "(未设置)"
                print("[TEACHER] path=%s sha256=%s" % (_abs, _h), flush=True)
                print("[TEACHER] init=%s" % _init_abs, flush=True)
                teacher = get_supervised_agent(player.race, device=cuda_device,
                                               path="./model/", model_type="sl", restore=False)
                _sd = torch.load(_abs, map_location=cuda_device)
                _missing, _unexpected = teacher.agent_nn.model.load_state_dict(_sd, strict=False)
                print("[TEACHER] loaded exact file; missing_keys=%d unexpected_keys=%d"
                      % (len(list(_missing)), len(list(_unexpected))), flush=True)
                del _sd
            else:
                if _tfile:
                    raise RuntimeError(
                        "[TEACHER] MAS_RL_TEACHER_PATH/INIT_MODEL 指向的文件不存在: %r" % _tfile)
                print("[TEACHER][WARN] 未指定显式路径，回退到 ./model/ 字典序取最后（有漂移风险）", flush=True)
                teacher = get_supervised_agent(player.race, model_type="sl", restore=True, device=cuda_device)

            teacher.set_rl_training(IS_TRAINING)
            # 第 64 轮（Kimi-06）：teacher 是**固定的参考分布**，必须 eval。
            # train 模式下 BN 会用单样本统计量，teacher_logits 会随每个状态抖动，
            # 而 KL(student||teacher) 的 teacher 一侧本应是确定的。
            try:
                teacher.agent_nn.model.eval()
            except Exception as e:
                print("[Worker %d] teacher.eval() 失败: %r" % (rank, e))
            if rank == 0:
                audit_model_mode("teacher", teacher.agent_nn.model)

            # teacher.agent_nn.model = model_teacher
            if use_cuda_device:
                teacher.agent_nn.model.to(cuda_device)

            for z in range(ACTOR_NUMS):
                device = torch.device(cuda_device if use_cuda_device else "cpu")
                agent_id = rank * ACTOR_NUMS + z
                # 第 22 轮：把中心批推理 server 传到 actor 里。
                # `batch_idx` 用 **agent_id**（= rank*ACTOR_NUMS+z，全局唯一），
                # 不是 rank —— server 的 N 是「总 actor 数」，用 rank 会撞车。
                actor = ActorVSComputer(player, q_winloss, q_points, device, model_learner, None, teacher, agent_id, None, None, None,
                                        batch_srv=batch_srv, batch_idx=agent_id)
                actors.append(actor)

        threads = []
        for l in learners:
            l.start()
            threads.append(l.thread)
            sleep(1)
        for a in actors:
            a.start()
            threads.append(a.thread)
            sleep(1)

        # Wait for training to finish.
        for t in threads:
            t.join()

        # coordinator.write_eval_results()

    except Exception as e:
        print("Worker Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())
        pass

    finally:
        # 第 64 轮（Kimi-02）：把"Learner 到底更新了几次"打出来。
        # 之前只有 loss 有限/backward 不报错这类一次性证据，
        # 无法区分"真的在学"和"Learner 线程早就静默退出了但主进程 rc=0"。
        try:
            _tot = 0
            for _i, _l in enumerate(learners):
                _n = int(getattr(_l, "update_count", -1))
                _tot += max(_n, 0)
                print("[Worker %d] learner[%d] optimizer_steps=%d last_loss=%s"
                      % (rank, _i, _n, getattr(_l, "last_loss", None)), flush=True)
                # 第 73 轮（Kimi-02）：更新是否健康 / 轨迹吞吐
                # ⚠️ 打印不能用 `x or -1`：update_norm 合法值可能是 0.0，
                #    `0.0 or -1` 会变成 -1，看起来像"没测"。第一版就栽在这里。
                _gn_last = getattr(_l, "grad_norm_last", None)
                _un_last = getattr(_l, "update_norm_last", None)
                print("[Worker %d] learner[%d] grad_norm last=%s max=%.4g nan=%d skip=%d | "
                      "update_norm last=%s max=%s | traj recv=%s"
                      % (rank, _i,
                         "n/a" if _gn_last is None else "%.4g" % _gn_last,
                         getattr(_l, "grad_norm_max", -1),
                         getattr(_l, "nan_grad_steps", -1),
                         getattr(_l, "nan_guard_skips", -1),
                         "n/a" if _un_last is None else "%.4g" % _un_last,
                         getattr(_l, "update_norm_max", None),
                         getattr(_l, "traj_recv", {})), flush=True)
                _klmin = getattr(_l, "kl_min", {}) or {}
                if _klmin:
                    print("[Worker %d] KL 极值（renorm 下应全部 >= 0）: %s"
                          % (rank, ", ".join("%s∈[%.3e, %.3e]"
                                             % (k, _klmin[k], (_l.kl_max or {}).get(k, float("nan")))
                                             for k in sorted(_klmin))), flush=True)
            print("[Worker %d] optimizer_steps 合计=%d" % (rank, _tot), flush=True)
        except Exception as _e:
            print("[Worker %d] 更新计数打印失败: %r" % (rank, _e), flush=True)


    # 2026-11-23：Worker 自己的 SummaryWriter 也要关。不关的话，进程退出时它的后台线程
    # 还在 queue.get() 上，会打一条 EOFError Traceback —— 今晚冒烟测试里抓到的正是这条
    # （位置在 Worker 结束时，不在日志末尾，所以不是"退出噪音"那么无辜）。
    try:
        if writer is not None:
            _ew = _tb_event_writer(writer)
            _wk = getattr(_ew, "_worker", None)
            if _wk is None or _wk.is_alive():
                writer.close()
    except Exception:
        pass


def _tb_event_writer(writer):
    """拿到真正的 EventFileWriter。

    实测 tensorboardX 2.2 的层级是 `SummaryWriter.file_writer.event_writer`；
    旧版/别的分支可能是 `_file_writer` 或直接 `event_writer`，所以逐条尝试。
    拿错的后果很严重：探活永远返回 None，护栏形同虚设（2026-11-22 踩过一次）。
    """
    for path in (("file_writer", "event_writer"), ("event_writer",),
                 ("_file_writer", "_writer"), ("_file_writer",)):
        obj = writer
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        # 判据必须是 `_worker`（护栏要用的就是它）——用 `_event_queue` 判会出现
        # "对象有队列但没有 worker"时静默退回 writer 本身，护栏等于没装（单测抓到过）。
        if obj is not None and hasattr(obj, "_worker"):
            return obj
    return writer


def _safe_scalar(writer, tag, value, step):
    """写 tensorboard 之前先探活。

    背景（2026-11-22）：tensorboardX 的 `EventFileWriter` 用
    `multiprocessing.Queue(max_queue_size=10)` 做中转，`add_event` 里是阻塞的 `put()`；
    而消费者 `_EventLoggerThread.run()` **只捕获 queue.Empty**，任何其它异常都会让
    这个 daemon 线程静默死掉。线程一死，队列 10 个槽填满后 `add_scalar` 就**永久阻塞**，
    于是 Parameter_Server 不再消费 q_winloss、不再发布权重，所有 actor 同时停在同一 step，
    进程全活、faulthandler 零栈 —— 正是 soak#6 的签名。

    这里宁可丢一条曲线，也不让日志把训练拖死。
    """
    if os.environ.get("MAS_TB_GUARD", "1") != "1":
        writer.add_scalar(tag, value, step)   # 关掉护栏（仅用于对照实验）
        return
    try:
        w = getattr(_tb_event_writer(writer), "_worker", None)
        if w is not None and not w.is_alive():
            raise RuntimeError("tensorboard writer thread is dead")
        writer.add_scalar(tag, value, step)   # 这里必须是原调用，不能再走 _safe_scalar（会自递归）
    except Exception as e:
        print("[tb] 跳过写入 %s（%s）" % (tag, e), flush=True)


def Parameter_Server(synchronizer, q_winloss, q_points, v_steps, use_cuda_device, model, log_path, model_path,
                      sum_update_norm=None):
    # HY_RESUME_V2: 三档续训——PS 存盘时附带写 meta.json（计量/溯源/统计）+ opt 文件
    import json as _json

    _resume_mode = os.environ.get("MAS_RESUME_MODE", "none")
    _base_steps = float(os.environ.get("MAS_RESUME_BASE_STEPS", "0") or 0)
    _base_updates = int(os.environ.get("MAS_RESUME_BASE_UPDATES", "0") or 0)
    _base_wall = float(os.environ.get("MAS_RESUME_BASE_WALL", "0") or 0)
    _round_no = int(os.environ.get("MAS_RESUME_ROUND", "1") or 1)
    _run_t0 = time()

    def _save_with_meta(_path, extra=None):
        """存权重 + sidecar meta + opt（档2）。主 checkpoint 格式永不变。
        extra: EMA选模附加字段（ema/windows/episode/best_by）。"""
        with synchronizer:
            torch.save(model.state_dict(), _path)
        try:
            _sd = model.state_dict()
            _n = sum(v.numel() for v in _sd.values())
            _norm = float(sum(float(v.float().norm(2) ** 2)
                              for v in _sd.values() if v.is_floating_point()) ** 0.5)
            _meta = {
                # A. 计量
                # HY26 fix: v_steps 已是全局累计(恢复时载入上轮total+本轮递增)，
                # 不能再加 _base_steps，否则每轮翻倍(实测比值精确=2.000000)。
                "total_steps": float(v_steps.value),
                "total_wall_time_sec": _base_wall + (time() - _run_t0),
                "total_optimizer_updates": _base_updates,
                "rounds_completed": _round_no,
                "steps_this_round": max(0.0, float(v_steps.value) - _base_steps),
                "wall_this_round": time() - _run_t0,
                # B. 溯源
                "checkpoint": os.path.basename(_path),
                "weight_l2_norm": _norm,
                "weight_param_count": _n,
                "schema_version": 2,
                # D. 配置快照
                "seed": RANDOM_SEED,
                "par": int(os.environ.get("MAS_PARALLEL", "0") or 0),
                "actor_nums": int(os.environ.get("MAS_ACTOR_NUMS", "0") or 0),
                "lr": LR,
                "batch_acting": os.environ.get("MAS_BATCH_ACTING", "0"),
                "notify_mode": os.environ.get("MAS_NOTIFY", "sem"),
                "git_head": os.environ.get("MAS_GIT_HEAD", ""),
                "timestamp": time(),
                "resume_mode": _resume_mode,
                # C. PS统计（档2完整续训用；闭包可直接访问 PS 内变量）
                "ps_stats": {
                    "win_rate_list": list(win_rate_list),
                    "mean_points_list": list(mean_points_list),
                    "outcome_list": list(outcome_list),
                    "points_list": list(points_list),
                    "native_outcome_list": list(native_outcome_list),
                    "max_win_rate": max_win_rate,
                    "latest_win_rate": latest_win_rate,
                    "max_mean_points": max_mean_points,
                    "latest_mean_points": latest_mean_points,
                },
            }
            if extra:
                _meta.update(extra)
            with io.open(_path + ".meta.json", "w", encoding="utf-8") as _mf:
                _json.dump(_meta, _mf, ensure_ascii=False, indent=2)
            # HY_RESUME_V2: 同时写固定 meta 路径（供 supervisor 下轮读取，与ckpt名解耦）
            _fixed = os.environ.get("MAS_RESUME_META_OUT", "")
            if _fixed and _fixed != _path + ".meta.json":
                with io.open(_fixed, "w", encoding="utf-8") as _mf:
                    _json.dump(_meta, _mf, ensure_ascii=False, indent=2)
        except Exception as _e:
            print("[meta] 写 meta 失败（不影响权重）: %r" % (_e,), flush=True)
        # 档2 optimizer 由父进程在退出时写（PS 不持有 optimizer 引用）

    torch.manual_seed(RANDOM_SEED)

    # with synchronizer:
    #     print('module name:', "Parameter_Server")
    #     print('parent process:', os.getppid())
    #     print('process id:', os.getpid())

    summary_path = log_path + "/"
    writer = SummaryWriter(summary_path)

    update_counter = 0
    max_win_rate, latest_win_rate = 0., 0.
    # [EMA选模][DS 12-03] 3窗加权选best，避免"单窗最高=噪声窗"
    SELECT_MODE = os.environ.get("MAS_SELECT_MODE", "ema").strip().lower()
    if SELECT_MODE not in ("ema", "legacy"):
        raise RuntimeError("MAS_SELECT_MODE 非法值 %r，只接受 ema|legacy" % SELECT_MODE)
    EMA_HYST = float(os.environ.get("MAS_EMA_HYST", "0.02"))  # 迟滞2pp
    wr_hist = []            # 最近窗口胜率历史
    pv_window = []          # [pv tracking] 当前窗口每局的policy_version
    _last_sum_un = 0.0      # [pv tracking] 上窗口末的Σupdate_norm快照
    best_ema = -1.0         # 历史最好EMA
    best_meta_extra = {}    # 覆盖best时写入meta的附加信息
    max_mean_points, latest_mean_points = 0., 0.
    outcome_list, points_list = [], []          # custom（旧口径，保留用于对照）
    native_outcome_list = []                    # native（SC2 原生：1 胜 / 0 平 / -1 负）
    win_rate_list, mean_points_list = [], []
    # HY_RESUME_V2: 档2 从 meta 恢复 PS 统计（存在则用，不存在保持空）
    if _resume_mode == "full":
        _mp = os.environ.get("MAS_RESUME_META", "")
        if _mp and os.path.exists(_mp):
            try:
                with io.open(_mp, "r", encoding="utf-8") as _mf:
                    _pm = _json.load(_mf).get("ps_stats", {})
                win_rate_list = _pm.get("win_rate_list", [])
                mean_points_list = _pm.get("mean_points_list", [])
                outcome_list = _pm.get("outcome_list", [])
                points_list = _pm.get("points_list", [])
                native_outcome_list = _pm.get("native_outcome_list", [])
                max_win_rate = float(_pm.get("max_win_rate", 0.))
                max_mean_points = float(_pm.get("max_mean_points", 0.))
                try:
                    wr_hist = [float(x) for x in win_rate_list[-3:]]
                    best_ema = float(_pm.get("best_ema", -1.0))
                except Exception:
                    wr_hist, best_ema = [], -1.0
                print("[resume] PS统计已恢复: win_rate_list=%d 条 max_wr=%.3f"
                      % (len(win_rate_list), max_win_rate), flush=True)
            except Exception as _e:
                print("[resume] PS统计恢复失败（保持空）: %r" % (_e,), flush=True)

    # 第 50 轮：队列超时可配（默认保持 1800 s，不改变既有行为）。
    # 原来硬编码 `60*30`：所有 actor 退出后，Parameter_Server 还要**空转等 30 min**
    # 才因 `queue.Empty` 退出，而 `test()` 是在 `p.join()` 上等它 ——
    # 一次 30 min 的长跑会变成 60 min 才返回（长跑测试的成本直接翻倍）。
    # 现在有两条更快的退出路径：① 结束哨兵（test() 的 reaper 投递）；
    # ② 把本变量调小。哨兵是主路径，超时是兜底。
    # 第 84 轮（DS，#57）：它现在只是"多久检查一次父进程还活着"的节拍，不再是退出条件。
    # 默认从 600 s 放宽到 3600 s（仍可用 MAS_QUEUE_TIMEOUT 覆盖）。
    _q_timeout = float(os.environ.get("MAS_QUEUE_TIMEOUT", 60 * 60))

    train_iters = TRAIN_ITERS 
    static_num = STATIC_NUM

    # 第 84 轮（DS，#48b）：`int(train_iters / static_num)` 在小规模验证时会算成 0，
    # 于是 shape = (0, static_num)，第一次 `episode_outcome[row, col] = ...` 就 IndexError。
    # 冒烟/短跑（MAX_EPISODES × ACTOR_NUMS × PARALLEL < STATIC_NUM）必然触发。
    # 至少留一行，`row` 已经有 min(row, shape[0]-1) 的钳位。
    _n_rows = max(1, int(train_iters / static_num))
    episode_outcome = np.ones([_n_rows, static_num], dtype=np.float64) * (-1e9)
    episode_native = np.ones([_n_rows, static_num], dtype=np.float64) * (-1e9)
    episode_points = np.ones([_n_rows, static_num], dtype=np.float64) * (-1e9)

    # ---- 第 97 轮（DS，Kimi 1.2）：每个统计块一个独立 ckpt ----
    # 只用 `model_path + ".pth"` 会被后一块覆盖；这里按块编号写不同文件。
    # 同一个块可能从 win_rate 与 mean_points 两个分支各触发一次，用集合去重。
    _saved_rows = set()

    def _save_block(_row):
        if _row in _saved_rows:
            return
        _path = "%s_ep%03d.pth" % (model_path, (_row + 1) * static_num)
        _save_with_meta(_path)
        _saved_rows.add(_row)
        print("[ckpt] saved %s" % _path, flush=True)

    # --- 故障注入（仅诊断用）：模拟"写盘线程已死、队列已满" ---
    if os.environ.get("MAS_FAULT_TB_DEAD") == "1":
        # 让写盘线程**真的退出**（不是换个空队列），从而复现"线程已死、队列仍在"的状态：
        # 之后 add_event 仍然会 put，但没人消费，10 个槽填满后 put 永久阻塞。
        try:
            _w = getattr(_tb_event_writer(writer), "_worker", None)
            _w._queue.put(_w._shutdown_signal)
            _w.join(timeout=3)
            print("[fault] 已注入：tensorboard 写盘线程 alive=%s" % (_w.is_alive() if _w else "null"), flush=True)
            # 队列上限 10；线程已死，第 11 条 put 必然永久阻塞 —— 用来在几十秒内判定因果
            for _i in range(12):
                _safe_scalar(writer, "fault/probe", _i, _i)
                print("[fault] probe %d 写入未阻塞" % _i, flush=True)
        except Exception as _e:
            print("[fault] 注入失败：%s" % _e, flush=True)

    print("[Parameter_Server] STATIC_NUM=%d  train_iters=%d  统计表 shape=%s"
          % (static_num, train_iters, episode_outcome.shape), flush=True)

    # ---- 第 86 轮（DS，#93）：G6 的**严格配对**修复 ----
    # 旧写法把 `outcome_list.append(outcome)` 放在取 points **之前**：
    #   一旦 points 侧 Empty 走 `continue`，outcome 已入账、真正的 points 还留在队列里，
    #   下一轮取到的是"下一个 outcome"配"上一个 points" → **此后永久错位**，
    #   win_rate / mean_points 全部记在错的那一局上，而且不报错。
    # 这条不是静态猜测：下面两段代码的先后顺序就是证据（append 在 get 之前）。
    # 新写法：outcome 先存进 `_pending_outcome`，**两边都到手才一起入账**；
    #   points 侧 Empty 时 `_pending_outcome` 保留，下一轮继续等，不会丢也不会错位。
    _pending_outcome = None

    try: 
        while update_counter < train_iters:
            # ---- 第 84 轮（DS，#57）：Empty **不是**退出条件 ----
            # 这是本轮找到的真正根因（DS12 84.15）：
            #   一局要 800~1300 秒（2250 步 × ~2 步/s），而 `MAS_QUEUE_TIMEOUT` 曾是 600 秒。
            #   Parameter_Server 在 600 秒时因"队列空"直接 break 退出，
            #   之后**没有任何进程消费 outcome**，`q_winloss` 一路积压，
            #   统计链（win_rate / mean_points / checkpoint 保存）全部断裂。
            #   表现是"proc=3/4 + q_winloss=6"——看起来像死锁，其实是消费者先自杀了。
            # 现在：队列空只说明"这一局还没打完"，只要**父进程还活着**就继续等。
            if _pending_outcome is None:
                try:
                    _pending_outcome = q_winloss.get(timeout=_q_timeout)
                except _queue.Empty:
                    try:
                        os.kill(os.getppid(), 0)          # 父进程还在？
                        continue                           # 在 -> 继续等（一局可能 20 分钟）
                    except OSError:
                        print("[Parameter_Server] 父进程已退出，停止等待", flush=True)
                        break
                # 第 50 轮：结束哨兵。`test()` 在所有 Worker 退出后投递 None，
                # 这里必须**先判空**再入账 —— 否则 None 会流进 `(outcome == 1)` 的统计里。
                if _pending_outcome is None:
                    print("[Parameter_Server] 收到结束哨兵（Worker 已全部退出），正常收尾", flush=True)
                    break

            try:
                points = q_points.get(timeout=_q_timeout)
            except _queue.Empty:
                try:
                    os.kill(os.getppid(), 0)
                    continue      # outcome 留在 _pending_outcome，下轮继续等它的 points
                except OSError:
                    break
            if points is None:
                print("[Parameter_Server] 收到结束哨兵（points 队列），正常收尾", flush=True)
                break

            _payload = _pending_outcome
            _pending_outcome = None
            # 第 97 轮：新 actor 投 (native, custom)；旧 actor 投 int，这里兼容，
            # 避免"改了父进程、子进程还是旧代码"时直接解包崩溃。
            if isinstance(_payload, tuple):
                native_outcome, outcome = int(_payload[0]), int(_payload[1])
                _pv_of_episode = int(_payload[2]) if len(_payload) >= 3 else -1
            else:
                native_outcome, outcome = int(_payload), int(_payload)
                _pv_of_episode = -1
            native_outcome_list.append(native_outcome)
            outcome_list.append(outcome)
            points_list.append(points)
            print("Parameter_Server native_list", native_outcome_list[-8:], flush=True) if 1 else None
            print("Parameter_Server custom_list ", outcome_list[-8:], flush=True) if 1 else None

            row = int(update_counter / static_num)
            col = int(update_counter % static_num)
            row = min(row, episode_outcome.shape[0] - 1)
            col = min(col, episode_outcome.shape[1] - 1)

            episode_outcome[row, col] = outcome
            pv_window.append(_pv_of_episode)  # [pv tracking] 收集本局pv
            episode_native[row, col] = native_outcome
            print("episode_outcome", episode_outcome) if debug else None

            single_episode_outcome = episode_outcome[row]
            if not (single_episode_outcome == (-1e9)).any():
                win_rate = (single_episode_outcome == 1).sum() / len(single_episode_outcome)
                print("Iter:", row, "win_rate(custom):", win_rate) if 1 else None

                _safe_scalar(writer, 'winrate/every_' + str(static_num) + '_episodes', win_rate, row + 1)
                _safe_scalar(writer, 'winrate/update_steps', win_rate, int(v_steps.value))
                win_rate_list.append(format(win_rate, '.3f'))

                # [pv tracking][DS 12-03] 记录窗口的pv跨度 + Σupdate_norm（真正的严重度指标）
                _pv_valid = [x for x in pv_window if x >= 0]
                _pv_min = min(_pv_valid) if _pv_valid else -1
                _pv_max = max(_pv_valid) if _pv_valid else -1
                _sum_un_delta = 0.0
                if sum_update_norm is not None:
                    _cur_sum = float(sum_update_norm.value)
                    _sum_un_delta = max(0.0, _cur_sum - _last_sum_un)
                    _last_sum_un = _cur_sum
                print("[window] wr=%.3f pv=[%d..%d](span=%d) sum_update_norm=%.5f"
                      % (win_rate, _pv_min, _pv_max,
                         (_pv_max - _pv_min) if _pv_min >= 0 else -1, _sum_un_delta), flush=True)
                _safe_scalar(writer, 'window/pv_span', float(_pv_max - _pv_min) if _pv_min >= 0 else -1.0, row + 1)
                _safe_scalar(writer, 'window/sum_update_norm', _sum_un_delta, row + 1)
                pv_window = []   # 清空，下一窗口重新收集

                # always save last（DS: best 与 last 经常不是一个东西）
                _save_with_meta(model_path + "_last.pth")

                if SELECT_MODE == "legacy":
                    if win_rate >= max_win_rate:
                        _save_with_meta(model_path + ".pth")
                        max_win_rate = win_rate
                    elif ONLY_UPDATE_BASELINE or SAVE_LATEST:
                        _save_with_meta(model_path + ".pth")
                else:
                    wr_hist.append(win_rate)
                    if len(wr_hist) > 3:
                        wr_hist.pop(0)
                    if len(wr_hist) >= 3:
                        _cur_ema = 0.5 * wr_hist[-1] + 0.3 * wr_hist[-2] + 0.2 * wr_hist[-3]
                        print("[EMA] wr=%s ema=%.4f best=%.4f hyst=%.2f"
                              % ([round(x, 3) for x in wr_hist], _cur_ema, best_ema, EMA_HYST), flush=True)
                        if _cur_ema > best_ema + EMA_HYST:
                            best_ema = _cur_ema
                            max_win_rate = max(max_win_rate, win_rate)
                            best_meta_extra = {
                                "best_by": "ema3",
                                "ema": round(_cur_ema, 6),
                                "windows": [round(x, 6) for x in wr_hist],
                                "episode": row + 1,
                            }
                            _save_with_meta(model_path + ".pth", extra=best_meta_extra)
                    else:
                        # 不足3窗：用last兜底，标注 best_by
                        if not os.path.exists(model_path + ".pth"):
                            _save_with_meta(model_path + ".pth", extra={
                                "best_by": "last_too_short", "windows": [round(x, 6) for x in wr_hist]})

                # 第 97 轮（DS，Kimi 1.2）：块级 ckpt，独立文件名
                if SAVE_EVERY_BLOCK:
                    _save_block(row)

                latest_win_rate = win_rate
                del win_rate

            # ---- 第 97 轮（DS，Kimi 1.3）：native 胜率单独统计 ----
            # custom 是"平局击杀>4000 算赢"，会把刷击杀算成胜；native 才是 SC2 原生结果。
            single_native = episode_native[row]
            if not (single_native == (-1e9)).any():
                native_win_rate = (single_native == 1).sum() / len(single_native)
                # [WIN PROBE 12-04] 只读: 拆解custom胜率的来源
                if os.environ.get("MAS_WIN_PROBE", "0") == "1":
                    _c = episode_outcome[row]
                    _n = single_native
                    _p = episode_points[row]
                    _valid = _n != (-1e9)
                    _nw = int((_n == 1).sum()); _nd = int((_n == 0).sum()); _nl = int((_n == -1).sum())
                    _cw = int((_c == 1).sum())
                    _promoted = int(((_n != 1) & (_c == 1)).sum())
                    _pp = _p[(_n != 1) & (_c == 1)]
                    print("[WIN-PROBE] row=%d N=%d native_W/D/L=%d/%d/%d custom_W=%d promoted=%d "
                          "promoted_pts_mean=%.0f custom_rate=%.3f native_rate=%.3f"
                          % (row, int(_valid.sum()), _nw, _nd, _nl, _cw, _promoted,
                             float(_pp.mean()) if _pp.size else -1.0,
                             _cw/max(1,int(_valid.sum())), _nw/max(1,int(_valid.sum()))), flush=True)
                print("Iter:", row, "win_rate(native):", native_win_rate, flush=True) if 1 else None
                _safe_scalar(writer, 'winrate_native/every_' + str(static_num) + '_episodes',
                                  native_win_rate, row + 1)
                _safe_scalar(writer, 'winrate_native/update_steps', native_win_rate, int(v_steps.value))

                if SAVE_EVERY_BLOCK:
                    _save_block(row)

            del single_native
            del single_episode_outcome

            episode_points[row, col] = points
            print("episode_points", episode_points) if debug else None

            single_episode_points = episode_points[row]
            if not (single_episode_points == (-1e9)).any():
                mean_points = np.mean(single_episode_points)
                print("Iter:", row, "mean_points:", mean_points, flush=True) if 1 else None

                _safe_scalar(writer, 'meanpoints/every_' + str(static_num) + '_episodes', mean_points, row + 1)
                _safe_scalar(writer, 'meanpoints/update_steps', mean_points, int(v_steps.value))
                mean_points_list.append(format(mean_points, '.3f'))

                # [FIX 12-04] mean_points 的 best 必须存独立文件，
                # 不能共用 model_path + ".pth"（那是 win_rate EMA 的 best，
                # 旧代码每窗覆盖一次，把 EMA 的 extra 字段和权重都冲掉了）
                if mean_points >= max_mean_points:
                    _save_with_meta(model_path + "_meanbest.pth")
                    max_mean_points = mean_points
                elif ONLY_UPDATE_BASELINE or SAVE_LATEST:
                    _save_with_meta(model_path + "_meanbest.pth")

                if SAVE_EVERY_BLOCK:
                    _save_block(row)

                latest_mean_points = mean_points
                del mean_points

            del single_episode_points

            # print("Parameter_Server", os.getpid())
            # objgraph.show_growth(limit=5)

            update_counter += 1
            gc.collect()

    except Exception as e: 
        print("Parameter_Server Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())
        pass

    finally:
        print("Parameter_Server end:")
        print("--------------------")
        # 第 64 轮（Kimi-02）：全局样本计数（由各 Learner 累加，注意 mp.Value 无锁，
        # 是多进程 read-modify-write，可能少计；这里只做量级校验，不做精确统计）
        try:
            print("v_steps(samples)=%.0f  ≈ optimizer 更新数 %.0f（按 bs×seq 反算）"
                  % (v_steps.value,
                     v_steps.value / max(1, AHP.learner_batch_size * AHP.sequence_length)), flush=True)
        except Exception:
            pass
        print("mean_points_list:", mean_points_list)
        print("latest_mean_points:", latest_mean_points)
        print("max_mean_points:", max_mean_points)
        print("win_rate_list:", win_rate_list)
        print("native_list:", native_outcome_list[-20:])
        print("native_counts: W=%d D=%d L=%d"
              % (sum(1 for _v in native_outcome_list if _v == 1),
                 sum(1 for _v in native_outcome_list if _v == 0),
                 sum(1 for _v in native_outcome_list if _v == -1)))
        print("latest_win_rate:", latest_win_rate)
        print("max_win_rate:", max_win_rate)
        # 第 86 轮（DS，#93）：G6 的**可证伪判据**落成一行。
        # 严格配对 → 两个长度必须恒等；若不等，说明仍有丢/错配路径。
        print("[PAIRS] outcomes=%d points=%d equal=%s pending=%s"
              % (len(outcome_list), len(points_list),
                 len(outcome_list) == len(points_list),
                 "yes" if _pending_outcome is not None else "no"), flush=True)
        print("--------------------")

    # 2026-11-19：显式关闭 SummaryWriter。
    # 不关的话，退出时它的后台线程还阻塞在队列 get 上，会打一条 threading 的 Traceback，
    # 在日志里看起来像真故障（今天两次排查都被它误导）。关闭后退出干净。
    # 2026-11-23：探活后再关。`close()` 内部是 put(shutdown)+join，
    # 线程已死且队列满时会永久阻塞——不能无条件调用。
    try:
        _ew = _tb_event_writer(writer)
        _wk = getattr(_ew, "_worker", None)
        if _wk is None or _wk.is_alive():
            writer.close()
    except Exception:
        pass


def test(on_server=False, replay_path=None):
    global DIFFICULTY
    DIFFICULTY = require_difficulty()   # [guard] 训练入口强制校验，禁止默认难度
    # [guard][DS二次] loss profile 也在入口 fail-fast，避免 60s 后在热路径才炸
    _lp = os.environ.get("MAS_RL_LOSS_PROFILE", "").strip().lower()
    if _lp not in ("minimal", "official"):
        raise RuntimeError(
            "MAS_RL_LOSS_PROFILE 必须是 minimal|official（当前=%r）。\n"
            "  minimal  = winloss+VTrace 最小集\n"
            "  official = 全部组件（历史行为）\n"
            "  在启动命令里显式 export MAS_RL_LOSS_PROFILE=minimal 或 official。" % _lp)
    print("[guard] MAS_RL_LOSS_PROFILE=%s (入口已校验)" % _lp, flush=True)

    # [guard][DS诊断] MAS_GPU_LIST 强制校验（2026-12-03 用户要求）
    # 背景：不设时 pick_cuda_device 用全部可见卡，worker 会落到 GPU0——
    # GPU0 是 learner 的卡（device_learner 硬编码 cuda:0）+ batch server 副本，
    # 默认 PARALLEL=16 时会 CUDA OOM（DS 实测：设 MAS_GPU_LIST=1,2,3 后 16worker 零 OOM）。
    # 规则：①必须显式设置 ②禁止含 GPU0 ③单卡/共用GPU0 需显式逃生阀 MAS_ALLOW_LEARNER_GPU=1。
    _gl_raw = os.environ.get("MAS_GPU_LIST", "").strip()
    if _gl_raw == "":
        raise RuntimeError(
            "MAS_GPU_LIST 未设置：RL 训练必须显式指定 actor 用哪些 GPU。\n"
            "  4卡机器标准配置：CUDA_VISIBLE_DEVICES=0,1,2,3 MAS_GPU_LIST=1,2,3"
            "（GPU0 留给 learner 和 batch server）\n"
            "  单卡/调试：MAS_GPU_LIST=0 且同时设 MAS_ALLOW_LEARNER_GPU=1（见下方逃生阀）")
    try:
        _gl = [int(x.strip()) for x in _gl_raw.split(",") if x.strip() != ""]
    except ValueError:
        raise RuntimeError("MAS_GPU_LIST 非法值 %r（需逗号分隔整数，如 1,2,3）" % _gl_raw)
    if not _gl:
        raise RuntimeError("MAS_GPU_LIST=%r 空列表，需至少一个 GPU 索引" % _gl_raw)
    if any(g < 0 for g in _gl):
        raise RuntimeError("MAS_GPU_LIST 含负数 %r，GPU 索引必须 >=0" % _gl_raw)
    if len(set(_gl)) != len(_gl):
        raise RuntimeError("MAS_GPU_LIST 含重复索引 %r" % _gl_raw)
    if 0 in _gl:
        _escape = os.environ.get("MAS_ALLOW_LEARNER_GPU", "0").strip() == "1"
        if not _escape:
            raise RuntimeError(
                "MAS_GPU_LIST=%s 含 GPU0，但 GPU0 是 learner 卡（device_learner 硬编码 cuda:0）"
                "+ batch server 副本，多卡高并行会 OOM。\n"
                "  修复：改用 MAS_GPU_LIST=1,2,3（4卡机器标准配置）。\n"
                "  若确实要在单卡/小并行下与 learner 共用 GPU0，需显式设 "
                "MAS_ALLOW_LEARNER_GPU=1（高风险，仅限调试）。" % _gl_raw)
        print("[guard][WARNING] MAS_GPU_LIST 含 GPU0 且 MAS_ALLOW_LEARNER_GPU=1："
              "actor 与 learner/batch server 共用 GPU0，仅适合单卡小并行；高并行会 OOM。", flush=True)
    print("[guard] MAS_GPU_LIST=%s (入口已校验)" % _gl_raw, flush=True)
    # [snapshot][用户要求] 配置快照：把本轮生效配置写进 manifest，产物自证。
    # 不用 YAML 改造，保留环境变量开关的灵活；启动时一次性落盘，之后不可变。
    try:
        import json as _json
        _keys = ["MAS_RL_LOSS_PROFILE", "MAS_RL_DIFFICULTY", "MAS_RL_LR",
                 "MAS_RL_INIT_MODEL", "MAS_RL_USE_TDLAMBDA", "MAS_VALUE_TD_LAMBDA",
                 "MAS_RL_TDLAMBDA", "MAS_POLICY_VTRACE_LAMBDA", "MAS_VTRACE_LAMBDA",
                 "MAS_RL_USE_UPGO", "MAS_RL_USE_KL", "MAS_RL_USE_ENTROPY",
                 "MAS_RL_PSEUDO", "MAS_RL_PSEUDO_V2", "MAS_RL_BETA1",
                 "MAS_RL_WD", "MAS_SEQ_SCALE", "MAS_BATCH_SCALE",
                 "MAS_TRUST_R", "MAS_TRUST_EVERY", "MAS_BASELINE_DETACH",
                 "MAS_RL_BASELINE_W", "MAS_STATIC_NUM", "MAS_RL_CLIP",
                 "MAS_RL_CLIP_NORM", "MAS_TRAIN_REWARD_DRAW0",
                 "MAS_PARALLEL", "MAS_ACTOR_NUMS", "MAS_ON_SERVER",
                 "MAS_GPU_LIST", "MAS_ALLOW_LEARNER_GPU", "CUDA_VISIBLE_DEVICES"]
        _snap = {k: os.environ.get(k, "") for k in _keys}
        _snap["_written_at"] = strftime("%Y-%m-%d %H:%M:%S")
        _snap["_note"] = "生效配置快照；空字符串=未显式设置(按profile默认值)"
        _mdir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                             "log")  # 四级: rl/ -> core/ -> alphastarmini/ -> 仓库根
        if os.path.isdir(_mdir):
            _mpath = os.path.join(_mdir, "config_snapshot_%s.json"
                                  % strftime("%Y%m%d-%H%M%S"))
            with open(_mpath, "w") as _mf:
                _json.dump(_snap, _mf, ensure_ascii=False, indent=2)
            print("[snapshot] 配置快照已写入 %s" % os.path.basename(_mpath), flush=True)
    except Exception as _e:
        print("[snapshot] 配置快照写入失败（不影响训练）: %r" % (_e,), flush=True)
    _resume_wall_t0 = time()  # HY_RESUME_V2: 本轮墙钟起点（收尾累计 total_wall_time）
    if SIMPLE_TEST:
        use_cuda_device = False
    else:
        use_cuda_device = True

    torch.manual_seed(RANDOM_SEED)
    # 第 24 轮：原实现是无条件 `mp.set_start_method('spawn')`，实测抛
    #   RuntimeError: context has already been set
    # 而 `test()` 崩在开头会让已启动的子进程没人 join，父进程卡死（实测 rc=124 超时 290 s）。
    #
    # 另外：**spawn 对本项目不友好** —— 子进程会重新 import 主模块，
    # 若调用方脚本没有 `if __name__ == "__main__":` 保护，会递归再跑一遍 `test()`
    # （实测 `[test] start method` 打印了两次，然后抛空消息的 RuntimeError，
    #   那正是 spawn 的 "bootstrapping phase" 保护触发的）。
    # fork 不重新 import，且共享内存张量直接继承 —— 对本项目的 `batch_srv` 更可靠。
    # 默认仍保持 spawn（不改变原有行为），需要 fork 时用环境变量：
    #   MAS_START_METHOD=fork
    _method = os.environ.get("MAS_START_METHOD", "spawn")
    try:
        mp.set_start_method(_method, force=True)
    except Exception as e:
        print("[test] set_start_method(%r) 失败: %r" % (_method, e), flush=True)
    print("[test] multiprocessing start method = %s（请求 %s）"
          % (mp.get_start_method(), _method), flush=True)

    model_save_path = MODEL_SAVE_PATH 

    log_path = SUMMARY_PATH

    device_learner = torch.device("cuda:0" if use_cuda_device else "cpu")
    league = League(
        initial_agents={
            race: get_supervised_agent(race, path=MODEL_PATH, model_type=MODEL_TYPE, 
                                       restore=RESTORE, device=device_learner)
            for race in [Race.protoss]
        },
        main_players=1, 
        main_exploiters=0,
        league_exploiters=0)

    player = league.get_learning_player(0)
    player.agent.set_rl_training(IS_TRAINING)
    if ON_GPU:
        player.agent.agent_nn.to(device_learner)

    model_learner = player.agent.agent_nn.model
    model_learner.share_memory()

    # HY_RESUME_V2: 续训档位与基线（必须在 optimizer / v_steps 之前定义）
    import json as _json  # HY_RESUME_V2: 父进程 meta 读写
    _resume_mode = os.environ.get("MAS_RESUME_MODE", "none")
    _resume_meta_path = os.environ.get("MAS_RESUME_META", "")
    _resume_ok = False

    # HY27: Adam beta1 开关——对齐官方/DI-Star(beta1=0, 去动量, 减 Hogwild 放大)。
    # 依据 DISTAR_RL_ANALYSIS.md §二②。默认 0.9 与历史完全一致；=0 对齐官方。
    _beta1 = float(os.environ.get("MAS_RL_BETA1") or str(THP.beta1))
    # [ADAM整流] 10:35用户授权自主实验: beta2可调(默认0.999保持历史)
    # 设0.9让二阶矩v快速跟上当前梯度,减少 Adam m/√v 的单向整流效应
    _beta2 = float(os.environ.get("MAS_RL_BETA2") or str(THP.beta2))
    print("[opt] Adam lr=%.2e beta1=%.4f beta2=%.4f eps=%.2e weight_decay=%.1e"
          " | seq=%d batch=%d (Seq_Scale=%d Batch_Scale=%d)"
          " | trust_R=%s every=%s"
          % (LR, _beta1, _beta2, THP.epsilon, WEIGHT_DECAY,
             int(AHP.sequence_length), int(AHP.learner_batch_size),
             int(getattr(P, "Seq_Scale", 0)), int(getattr(P, "Batch_Scale", 0)),
             os.environ.get("MAS_TRUST_R", "0(off)"),
             os.environ.get("MAS_TRUST_EVERY", "-")), flush=True)
    if 0:
        optimizer = SA.MorvanZhouSharedAdam(model_learner.parameters(), lr=LR, betas=(_beta1, _beta2), 
                                            eps=THP.epsilon, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = SA.IkostrikovSharedAdam(model_learner.parameters(), lr=LR, betas=(_beta1, _beta2), 
                                            eps=THP.epsilon, weight_decay=WEIGHT_DECAY)
        optimizer.share_memory()
        # HY_RESUME_V2: 档2 恢复 optimizer state（单独 .opt.pth，不污染主 checkpoint）
        if _resume_mode == "full":
            _opt_path = os.environ.get("MAS_RESUME_OPT", "")
            if _opt_path and os.path.exists(_opt_path):
                try:
                    _osd = torch.load(_opt_path, map_location="cpu")
                    optimizer.load_state_dict(_osd)
                    print("[resume] optimizer state 已恢复: %s" % _opt_path, flush=True)
                except Exception as _e:
                    print("[resume] optimizer 恢复失败（用全新）: %r" % (_e,), flush=True)

    synchronizer = mp.Lock()
    processes = []

    q_winloss = mp.Queue(maxsize=TRAIN_ITERS * 24)
    q_points = mp.Queue(maxsize=TRAIN_ITERS * 24)
    v_steps = mp.Value('d', 0.0)

    # HY_RESUME_V2: 档1.5/档2 从 meta 恢复累计计数（_resume_mode 已在 optimizer 前定义）
    if _resume_mode in ("metered", "full") and _resume_meta_path:
        try:
            with io.open(_resume_meta_path, "r", encoding="utf-8") as _mf:
                _rm = _json.load(_mf)
            v_steps.value = float(_rm.get("total_steps", 0.))
            _resume_ok = True
            print("[resume] 计量恢复: total_steps=%.0f from %s"
                  % (v_steps.value, _resume_meta_path), flush=True)
        except Exception as _e:
            print("[resume] meta 读取失败，回落 v_steps=0: %r" % (_e,), flush=True)
    elif _resume_mode not in ("none", "weights"):
        print("[resume] 档 %s 但未给 meta，回落 v_steps=0" % _resume_mode, flush=True)

    # ---- 第 65 轮（Kimi-05 P0）：原子权重发布 + policy_version ----
    # pub_lock: Learner 的 optimizer.step() 与 server 的"拷快照"互斥，
    #           保证快照只会落在某次更新的前/后，不会跨张量半新半旧。
    # policy_version: 每次更新 +1，单调递增，供 server/轨迹追溯"这一步用的是哪版策略"。
    pub_lock = mp.Lock()
    policy_version = mp.Value('i', 0)
    sum_update_norm = mp.Value('d', 0.0)  # [pv tracking] 所有learner累计的update_norm

    # ---- 第 73 轮（Kimi-05）：全局唯一不可变快照 ----
    # 原实现是"每个 Worker 各拷一份 state_dict"，问题：15 份拷贝、版本不可比、
    # 而且没有哈希能证明"这份字节 = 那个版本"。改成一块共享缓冲：
    # 父进程的发布线程写入字节 -> 版本 +1 -> 记 md5；所有 server 从同一块缓冲读。
    snapshot = None
    if os.environ.get("MAS_BATCH_ACTING", "0") == "1":
        try:
            snapshot = SharedSnapshot(model_learner.state_dict())
            print("[snapshot] 共享快照缓冲就绪：%d 个张量 / %.2f MB"
                  % (len(snapshot.meta), snapshot.total / 1024.0 / 1024.0), flush=True)
        except Exception as e:
            print("[snapshot] 建立失败，回落到每 Worker 各自拷贝: %r" % (e,), flush=True)
            snapshot = None

    if snapshot is not None:
        _freeze = os.environ.get("MAS_DUMP_FREEZE", "0") == "1"
        _snap_int = float(os.environ.get("MAS_SNAPSHOT_INTERVAL", "8.0"))

        def _publish_loop():
            _logged = False
            while True:
                try:
                    if pub_lock is not None:
                        pub_lock.acquire()
                    try:
                        _v, _h = snapshot.publish(model_learner.state_dict())
                    finally:
                        if pub_lock is not None:
                            pub_lock.release()
                    if not _logged:
                        _logged = True
                        print("[snapshot] 首次发布 ver=%d hash=%s" % (_v, _h), flush=True)
                    if _freeze:
                        print("[snapshot] MAS_DUMP_FREEZE=1 -> 首发布后冻结（ver=%d, hash=%s）"
                              % (_v, _h), flush=True)
                        return
                except Exception as e:
                    print("[snapshot] 发布失败: %r" % (e,), flush=True)
                sleep(_snap_int)

        threading.Thread(target=_publish_loop, daemon=True).start()

    # ---- 第 23 轮：中心批推理 server ----
    # ⚠️ 必须在 fork Worker **之前**创建 `AsyncBatchInferenceServer`：
    #    它的所有槽位（state / 结果 / hidden / logits）都是 share_memory 张量，
    #    创建之后再 fork 才能让所有 Worker 看到同一块。
    #    若在 Worker 里创建，每个 Worker 会拿到**各自独立**的缓冲，批推理彻底失效。
    batch_srv = None
    if os.environ.get("MAS_BATCH_ACTING", "0") == "1":
        total_actors = ACTOR_NUMS * PARALLEL
        # 第 64 轮（Kimi-14 第 3 条）：允许把 server 放到**指定的一张卡**上。
        # 动机：现在 batch_dev = pick_cuda_device(0) = cuda:1，与 rank0 的 Worker 撞车；
        # §61.4 已测出 forward 在抢卡时慢 7.7 倍（斜率 3.5 vs 0.455 ms/sample）。
        # 默认不设 -> 行为与之前**完全一致**；设 MAS_SERVER_GPU=3 则 server 独占 cuda:3。
        # ⚠️ 注意：Worker 的卡由 MAS_GPU_LIST 决定，两者要配合着改，否则又会撞。
        _srv_gpu = os.environ.get("MAS_SERVER_GPU", "").strip()
        batch_dev = torch.device(("cuda:" + _srv_gpu) if _srv_gpu
                                 else pick_cuda_device(0, use_cuda_device))
        batch_srv = AsyncBatchInferenceServer(
            None, total_actors, batch_dev, make_batch_state_shapes(),
            max_units=128, max_selected=AHP.max_selected,
            max_batch=total_actors, return_logits=True)
        # 挂到 batch_srv 上：fork 之前设置，所有 Worker/actor 都能读到同一块缓冲。
        # 轨迹落盘要用的正是"产生这条轨迹的那份权重"，而不是 global_model 的当前值。
        batch_srv.snapshot = snapshot
        ready_ev = mp.Event()
        bs = mp.Process(target=Batch_Server_Worker,
                        args=(batch_srv, model_learner, batch_dev, ready_ev),
                        kwargs=dict(pub_lock=pub_lock, pv=policy_version,
                                    snapshot=snapshot), daemon=True)
        bs.start()
        processes.append(bs)
        if not ready_ev.wait(timeout=180):
            raise RuntimeError("batch server 180 s 内未就绪，拒绝继续（避免 Worker 空转死等）")
        print("[test] batch acting 已开启：%d 个 actor 共用一个 server（%s）"
              % (total_actors, batch_dev), flush=True)

    # ---- 2026-11-24：spawn 启动看门狗 ----
    # 现象（11-23 晚实测）：PARALLEL=20 时父进程会卡在某个 `p.start()` 里，
    # `wchan=pipe_wait`（spawn 的管道握手），**永远不返回**。
    # 已起的少数 worker 照常训练，所以表面只表现为"吞吐偏低"；
    # 而且心跳线程在 spawn 循环**之后**才创建，日志里连 heartbeat.txt 都没有。
    # 这是"静默假死"，与六号僵死同类但不同源，必须变成可见错误。
    #
    # 做法：起一个守护线程，在 spawn 期间盯着进度；超时仍未起完就 dump 栈并终止整组。
    # 守护线程能跑是因为 `p.start()` 内部在读管道时会释放 GIL。
    # HY_WATCHDOG_STAGE: 区分卡在 PS 还是 worker，避免 rank=-1 误导
    _spawn_state = {"rank": -1, "started": 0, "done": False, "stage": "init"}
    _spawn_limit = float(os.environ.get("MAS_SPAWN_TIMEOUT", "180"))

    def _spawn_watch():
        _t0 = time()
        while not _spawn_state["done"]:
            sleep(2)
            if _spawn_state["done"]:
                return
            if time() - _t0 > _spawn_limit:
                import faulthandler
                import sys as _sys
                _stage = _spawn_state.get("stage", "init")
                if _stage == "PS":
                    _where = "卡在 Parameter_Server 的 start()（worker 尚未开始）"
                elif _stage == "worker":
                    _where = "卡在 worker rank=%d" % _spawn_state["rank"]
                else:
                    _where = "卡在启动初始化（stage=%s）" % _stage
                print("[spawn] 启动超过 %.0fs 仍未完成：已起 %d/%d，%s"
                      % (time() - _t0, _spawn_state["started"], PARALLEL, _where), flush=True)
                faulthandler.dump_traceback(file=_sys.stderr, all_threads=True)
                _abort_process_group(72)
                return

    try:
        import threading as _th
        _th.Thread(target=_spawn_watch, daemon=True).start()
    except Exception:
        pass

    # HY_PS_FIRST_FIX: 先起 PS 再起 workers——实测卡在最后一个进程(PS)的 fork
    _spawn_state["stage"] = "PS"
    ps = mp.Process(target=Parameter_Server, args=(synchronizer, q_winloss, q_points, v_steps,
                                                   use_cuda_device, model_learner, log_path, model_save_path),
                    kwargs=dict(sum_update_norm=sum_update_norm))
    ps.start()
    processes.append(ps)

    worker_procs = []
    _spawn_state["stage"] = "worker"
    for rank in range(PARALLEL):
        _spawn_state["rank"] = rank
        p = mp.Process(target=Worker, args=(synchronizer, rank, optimizer, q_winloss, q_points, v_steps,
                                            use_cuda_device, model_learner, device_learner, log_path,
                                            None, None, batch_srv),
                       kwargs=dict(pub_lock=pub_lock, pv=policy_version, sum_update_norm=sum_update_norm))
        p.start()
        processes.append(p)
        worker_procs.append(p)
        _spawn_state["started"] = len(worker_procs)

    # 全部 worker 起完 → 通知看门狗收工（PS 已在前面启动）
    _spawn_state["done"] = True

    # ---- 第 50 轮：收尾哨兵 ----
    # 为什么需要：`Parameter_Server` 的唯一退出条件是「收满 TRAIN_ITERS 条 episode 结果」，
    # 而 actor 是**按墙钟**退出的（`max_time_for_training`）——
    # 长跑里两者永远对不上，于是 4 个 actor 都退出后 Parameter_Server 还在
    # `q_winloss.get()` 上阻塞最多 30 min，`p.join()` 也就跟着卡 30 min。
    # 实测一次 MAS_MAX_TIME=1800 的跑要 60 min 才返回，长跑测试成本翻倍。
    #
    # 解法：起一个 reaper 线程，只等 **Worker** 进程（不含 Parameter_Server，否则死锁），
    # 全部退出后投递哨兵。投 2 份是因为两个队列各要一份，且可能有竞态下多取一次。
    def _reaper():
        for p in worker_procs:
            try:
                p.join()
            except Exception:
                pass
        print("[test] 所有 Worker 已退出，向 Parameter_Server 投递结束哨兵", flush=True)
        for _ in range(2):
            try:
                q_winloss.put_nowait(None)
                q_points.put_nowait(None)
            except Exception as e:
                print("[test] 投递哨兵失败（不影响正确性，最多等满队列超时）: %r" % (e,), flush=True)

    threading.Thread(target=_reaper, daemon=True).start()

    # ---- 第 84 轮（DS，#49）：运行期心跳 ----
    # 为什么需要：RL 是 8+ 个进程，出问题时日志会"一片安静"——分不清是
    #   ① 在正常跑（只是慢）② 死锁 ③ 某个 Worker 已经崩了但父进程还在 join。
    # 前几轮的教训是"没有观测就没有诊断"，这里每 N 秒打一行可判读的状态。
    #   MAS_HEARTBEAT_SEC=60
    _hb_interval = float(os.environ.get("MAS_HEARTBEAT_SEC", "0") or 0)
    if _hb_interval > 0:
        def _mem_avail_gb():
            try:
                with open("/proc/meminfo") as _f:
                    for _ln in _f:
                        if _ln.startswith("MemAvailable:"):
                            return int(_ln.split()[1]) / 1024.0 / 1024.0
            except Exception:
                pass
            return -1.0

        # 第 84 轮（DS，#54）：心跳**必须写独立文件**，不能再走 stdout。
        # 理由（本轮实测）：Python 主进程 + 6~8 个 SC2 子进程共享同一个 stdout，
        # 即使 `-u` + `>>`，每条 print 仍要抢 TextIOWrapper 的锁；
        # soak#2/#3 的心跳都在 t≈240 s 停住，而同刻进程明明还活着 ——
        # 分不清是"线程死了"还是"抢不到 stdout 锁"。
        # 独立文件（每次 open/append/close）没有共享锁，也不受 SC2 输出影响。
        _hb_path = os.environ.get("MAS_HB_FILE", "").strip()

        def _hb_write(line):
            if _hb_path:
                try:
                    with open(_hb_path, "a") as _f:
                        _f.write(line + "\n")
                    return
                except Exception:
                    pass
            print(line, flush=True)

        # 2026-11-23（HY 复核 + DS）：子进程死亡检测与内存守卫。
        # 背景：dmesg 里有 39 次 OOM 击杀，其中 4 次是 ~51 GB 的巨型进程。
        # 原来心跳只打印 `proc=N/N`，**发现有人死了也不做任何事**，活着的进程继续等一个
        # 不会来的东西 —— 这种"沉默"与「六号僵死」的表现无法区分，会把排查带偏。
        _hb_state = {"joining": False, "dead_since": None, "rss_max": 0.0}

        def _proc_rss_gb(pid):
            try:
                with open("/proc/%d/status" % pid) as _f:
                    for _line in _f:
                        if _line.startswith("VmRSS:"):
                            return float(_line.split()[1]) / (1024.0 * 1024.0)
            except Exception:
                pass
            return 0.0

        def _heartbeat():
            _t0 = time()
            while True:
                sleep(_hb_interval)
                try:
                    _alive = sum(1 for _p in processes if _p.is_alive())
                    try:
                        _q = q_winloss.qsize()
                    except Exception:
                        _q = -1

                    # ---- 子进程死亡检测 ----
                    if not _hb_state["joining"] and _alive < len(processes):
                        if _hb_state["dead_since"] is None:
                            _hb_state["dead_since"] = time()
                            print("[hb] 检测到子进程减少：%d/%d，开始计时" % (_alive, len(processes)),
                                  flush=True)
                            for _p in processes:
                                if not _p.is_alive():
                                    print("[hb]   已退出: name=%s pid=%s exitcode=%s"
                                          % (_p.name, _p.pid, _p.exitcode), flush=True)
                        elif time() - _hb_state["dead_since"] > 60:
                            print("[hb] 子进程缺失已持续 %.0fs，终止整组（避免活进程空等）"
                                  % (time() - _hb_state["dead_since"]), flush=True)
                            for _p in processes:
                                if not _p.is_alive():
                                    print("[hb]   缺失: name=%s pid=%s exitcode=%s"
                                          % (_p.name, _p.pid, _p.exitcode), flush=True)
                            _abort_process_group(70)
                    else:
                        _hb_state["dead_since"] = None

                    # ---- 内存守卫：只报告，超阈值才动手 ----
                    _rss = [(_p.pid, _proc_rss_gb(_p.pid)) for _p in processes if _p.is_alive()]
                    if _rss:
                        _pid_max, _gb_max = max(_rss, key=lambda x: x[1])
                        _hb_state["rss_max"] = max(_hb_state["rss_max"], _gb_max)
                        _limit = float(os.environ.get("MAS_RSS_LIMIT_GB", "0") or 0)
                        if _limit > 0 and _gb_max > _limit:
                            print("[hb] 进程 %s RSS %.1fGB 超过上限 %.1fGB，终止整组（防止拖垮整机）"
                                  % (_pid_max, _gb_max, _limit), flush=True)
                            _abort_process_group(71)
                    # ⚠️ 不再调 torch.cuda.memory_allocated(0)：它会**在父进程初始化 CUDA 上下文**，
                    # 而父进程已经 spawn 过 CUDA 子进程，这个调用本身就有风险，收益又几乎为零。
                    _hb_write("[hb] t=%5.0fs  proc=%d/%d  q_winloss=%d  v_steps=%.0f  mem_avail=%.1fGB  rss_max=%.1fGB"
                              % (time() - _t0, _alive, len(processes), _q,
                                 v_steps.value, _mem_avail_gb(), _hb_state["rss_max"]))
                except Exception as _e:
                    _hb_write("[hb] 心跳失败: %r" % (_e,))

        threading.Thread(target=_heartbeat, daemon=True).start()
        print("[test] 心跳已开启：每 %.0f 秒一行 [hb]" % _hb_interval, flush=True)

    # 正常收尾：告诉心跳线程"现在是主动 join"，别把正常退出当成子进程故障
    try:
        _hb_state["joining"] = True
    except Exception:
        pass
    for p in processes:
        p.join()

    # HY_RESUME_V2: 训练结束后写"收尾状态"到固定路径。
    # 为什么必须写：短轮次（如诱捕 50min）可能凑不满 static_num 局，PS 的
    # _save_with_meta 根本没被调用 → meta 不更新 → 续训计数断掉。
    # 固定路径（RESUME_META_FIXED）与 checkpoint 名解耦，不存在覆盖错配。
    try:
        _fixed_meta = os.environ.get("MAS_RESUME_META_OUT", "")
        if _resume_mode in ("metered", "full") and _fixed_meta:
            _final = {}
            if os.path.exists(_fixed_meta):
                try:
                    with io.open(_fixed_meta, "r", encoding="utf-8") as _mf:
                        _final = _json.load(_mf)
                except Exception:
                    pass
            # HY26 fix: 同 PS 段——v_steps 已是全局累计，禁止再加 BASE(否则翻倍)。
            _final["total_steps"] = float(v_steps.value)
            _final["total_wall_time_sec"] = float(os.environ.get("MAS_RESUME_BASE_WALL", "0") or 0) + (time() - _resume_wall_t0)
            _final["rounds_completed"] = int(os.environ.get("MAS_RESUME_ROUND", "1") or 1)
            _final["timestamp"] = time()
            with io.open(_fixed_meta, "w", encoding="utf-8") as _mf:
                _json.dump(_final, _mf, ensure_ascii=False, indent=2)
            print("[resume] 收尾 meta 已写: total_steps=%.0f -> %s"
                  % (_final["total_steps"], _fixed_meta), flush=True)
        if _resume_mode == "full" and os.environ.get("MAS_RESUME_OPT_OUT"):
            torch.save(optimizer.state_dict(), os.environ["MAS_RESUME_OPT_OUT"])
            print("[resume] 收尾 optimizer state 已写: %s" % os.environ["MAS_RESUME_OPT_OUT"], flush=True)
    except Exception as _e:
        print("[resume] 收尾状态写入失败: %r" % (_e,), flush=True)
