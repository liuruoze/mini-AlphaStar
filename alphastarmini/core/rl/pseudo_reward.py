#!/usr/bin/env python
# -*- coding: utf-8 -*-

"Computing the pseudo-reward (based on distance between the agent and a human player)."

# ---- 2026-11-16 设计裁定 #5：伪奖励四路保留，不删除 ----
# 现状：`NO_REPLAY_LEARN=True`（rl_vs_inner_bot_mp.py:173）时 loss_function 在
# reward_index != 0 处 break，只有 winloss 一路真正训练；effects/upgrades 两路
# 在 :173/:182 权重显式置 0，奖励恒为 0。
# 但历史依据（`.workbuddy/memory/2026-11-02.md`）明确：
#   1) 这 4 个辅助 baseline 约占 368 个无梯度参数（95%），**不占优化器显存**
#      （Adam 对 grad is None 惰性初始化 state）；
#   2) 设 no_replay_learn=False 会激活它们，**删了会破坏已有 checkpoint**；
#   3) 无 camera 约束、无 gen_z、无 value pretrain。
# 结论：这是"默认关闭的功能"，不是废弃代码。保留原样；要启用需同时改
# NO_REPLAY_LEARN 与 replay 采集链路，属于后续研究议题，不在本次技术债修复范围。

# code for computing the pseudo-reward

import time
import random

import numpy as np

import torch

import Levenshtein

from alphastarmini.core.rl import rl_utils as U
from alphastarmini.lib.hyper_parameters import StarCraft_Hyper_Parameters as SCHP
import alphastarmini.lib.edit_distance as ED


__author__ = "Ruo-Ze Liu"

debug = False

class _PRV2LogState: pass
PR_V2_LOG_STATE = _PRV2LogState()  # [pseudo_v2] 接线可观测性


def list2str(l):
    # note: the maximus accept number for chr() is 1114111, else raise a ValueError
    return ''.join([chr(int(i)) for i in l])


def reward_by_build_order(bo, z_bo, gl=0):
    str1 = list2str(bo)
    str2 = list2str(z_bo)

    dist = Levenshtein.distance(str1, str2)
    print('dist:', dist) if debug else None

    # the cost is the squared distance between the 
    # true built entity and the agent's entity
    reward = dist * dist 

    # rescaled to be within [0, 0.8] with the maximum of 0.8 when it is more than two gateways away.
    # Question: how to do it ?
    reward = min(reward, 50) / 50.0 * 0.8
    reward = -reward
    print('reward:', reward) if debug else None

    scale = time_decay_scale(game_loop=gl)
    # note, build_order seems not to use time decay scale

    return reward


def reward_by_unit_counts(ucb, z_ucb, gl=0):
    str1 = list2str(ucb)
    str2 = list2str(z_ucb)

    dist = Levenshtein.hamming(str1, str2)
    print('dist:', dist) if debug else None

    reward = - dist
    print('reward:', reward) if debug else None

    scale = time_decay_scale(game_loop=gl)
    print('scale:', scale) if debug else None

    # hamming distance use time decay scale
    return reward * scale


def time_decay_scale(game_loop):

    time_seconds = int(game_loop / 22.4)
    time_minutes = int(time_seconds / 60)

    scale = 1.
    if time_minutes > 24:
        scale = 0.
    elif time_minutes > 16:
        scale = 0.25
    elif time_minutes > 8:
        scale = 0.5

    return scale


def compute_pseudoreward(trajectories, reward_name, device):
    """Computes the relevant pseudoreward from trajectories.

    See Methods and detailed_architecture.txt for details.

    Paper description:
      These pseudo-rewards measure the edit distance between sampled 
      and executed build orders, and the Hamming distance 
      between sampled and executed cumulative statistics.
    """

    # The build order reward is the negative Levenshtein distance between 
    # the true (human replay) build order and the agent's build order, except 
    # that in the case $lev_{a, b}(i - 1, j - 1) + 1_{\(a != b\)}$, 
    # instead of $1_{\(a != b\)}$ in the case where the types of the units 
    # are the same, the cost is the squared distance between the 
    # true built entity and the agent's entity, rescaled to be within [0, 0.8] 
    # with the maximum of 0.8 when it is more than two gateways away. A reward 
    # is given whenever the agent's build order changes (because 
    # it has built something new). Units that aren't built (like 
    # auto turrets or larva), worker units, and supply buildings are 
    # skipped in the build order. 

    ''' 
    my notes: Actually, there are so many ambiguous descriptions in this place, e.g., what 
    are the "two gateways away"? and why the units aren't built includes "auto turrets" (I think 
    they are built by players). Moreover, is it the supply buildings that mean the building 
    for the supplement, so, do they include "overlords" or "pylons"? The except case in the 
    calculation of Levenshtein distance is also unclear.

    '''

    # The built units reward is the Hamming distance between the entities built 
    # in some human replay and the entities the agent has built. After 8 minutes, 
    # the reward is multiplied by 0.5. After 16 minutes, the reward is multiplied 
    # by an additional 0.5. After 24 minutes, there are no more rewards.

    ''' 
    my notes: First, it seems here don't use the build order, actually, it should be seen that 
    it use the bag-of-words here. One question: is the reward be calculated in every step? Another 
    question: if the reward is calculated in each step, does it means the agent accept a negative (I 
    think the reward will be the negatived distance) reward every time until the agent builds the 
    same unit counts as the human player (which is a very strong assumption, meaning that we want 
    the agent do nearly the same as the human player). However, we can see that the restriction is 
    smaller as the time passed (e.g, after 8 minutes, the reward is halved). However, is the choice 
    of the "8" too experiential? I think here brings too much human knowledge here..

    '''

    print("reward name:", reward_name) if debug else None

    # add to use reward_name to judge to use the win loss reward
    if reward_name == 'winloss_baseline':
        print('trajectories.reward', trajectories.reward) if debug else None

        rewards_tensor = torch.tensor(trajectories.reward, dtype=torch.float32, device=device)
        return rewards_tensor

    # [pseudo_v2] v2 reward: read per-step precomputed values (independent baseline channel)
    # Must return BEFORE the old 5-field zip below (those fields are None when NO_REPLAY_LEARN=True)
    if reward_name == "build_order_baseline_v2":
        _r = torch.tensor(trajectories.r_bo_v2, dtype=torch.float32, device=device)
        if not hasattr(PR_V2_LOG_STATE, "bo"):
            PR_V2_LOG_STATE.bo = 0
            PR_V2_LOG_STATE.bo_nz = 0
        PR_V2_LOG_STATE.bo += 1
        PR_V2_LOG_STATE.bo_nz += int((_r != 0).sum().item())
        if PR_V2_LOG_STATE.bo == 1 or PR_V2_LOG_STATE.bo % 50 == 0:
            print("[pseudo_v2] BO batch=%d nonzero_total=%d last=%d/%d" % (
                PR_V2_LOG_STATE.bo, PR_V2_LOG_STATE.bo_nz,
                int((_r != 0).sum().item()), _r.numel()), flush=True)
        return _r
    if reward_name == "built_units_baseline_v2":
        _r = torch.tensor(trajectories.r_bu_v2, dtype=torch.float32, device=device)
        if not hasattr(PR_V2_LOG_STATE, "bu"):
            PR_V2_LOG_STATE.bu = 0
            PR_V2_LOG_STATE.bu_nz = 0
        PR_V2_LOG_STATE.bu += 1
        PR_V2_LOG_STATE.bu_nz += int((_r != 0).sum().item())
        if PR_V2_LOG_STATE.bu == 1 or PR_V2_LOG_STATE.bu % 50 == 0:
            print("[pseudo_v2] BU batch=%d nonzero_total=%d last=%d/%d" % (
                PR_V2_LOG_STATE.bu, PR_V2_LOG_STATE.bu_nz,
                int((_r != 0).sum().item()), _r.numel()), flush=True)
        return _r

    # if we don't use replays to generate reward, just return the result reward
    # if trajectories.build_order[0][0] is None and trajectories.z_build_order[0][0] is None:
    #     rewards_tensor = torch.tensor(trajectories.reward, dtype=torch.float32, device=device)
    #     return rewards_tensor

    print("trajectories.build_order", trajectories.build_order) if debug else None
    print("trajectories.z_build_order", trajectories.z_build_order) if debug else None
    print("trajectories.unit_counts", trajectories.unit_counts) if debug else None
    print("trajectories.z_unit_counts", trajectories.z_unit_counts) if debug else None
    print("trajectories.game_loop", trajectories.game_loop) if debug else None

    # mAS: note we use scale to make the reward of leven and hamming not to much
    scale_leven = 0.05
    scale_hamming = 0.05

    weight_leven = 1.0 * scale_leven
    weight_hamming = 1.0 * scale_hamming

    # in order to distinguish between build_order and built_units 
    if reward_name == 'build_order_baseline':
        weight_hamming = 0.0
    if reward_name == 'built_units_baseline':
        weight_leven = 0.0    

    # AlphaStar: The built units reward is the Hamming distance between the effects in some human replay 
    # and the effects the agent has created. After 8 minutes, the reward is multiplied by 0.5. 
    # After 16 minutes, the reward is multiplied by an additional 0.5. After 24 minutes, there are no more rewards.
    if reward_name == 'effects_baseline':
        # now we don't separate the effects from the unit, 
        # so we ignore this reward now
        weight_hamming = 0.0
        weight_leven = 0.0

    # AlphaStar: The built units reward is the Hamming distance between the upgrades in some human replay and the upgrades 
    # the agent has researched. After 8 minutes, the reward is multiplied by 0.5. After 16 minutes, the reward is 
    # multiplied by an additional 0.5. After 24 minutes, there are no more rewards.
    if reward_name == 'upgrades_baseline':
        # now we don't separate the upgrades from the unit, 
        # so we ignore this reward now
        weight_hamming = 0.0
        weight_leven = 0.0

    rewards_traj = []
    for t1, t2, t3, t4, t5 in zip(trajectories.build_order, trajectories.z_build_order,
                                  trajectories.unit_counts, trajectories.z_unit_counts,
                                  trajectories.game_loop):
        # Calculate the Levenshtein distance,
        leven_batch = []
        for b1, b2, b5 in zip(t1, t2, t5):
            r = reward_by_build_order(b1, b2, b5)
            leven_batch.append(r)
        print('leven_batch:', leven_batch) if debug else None

        # Calculate the Hamming distance,
        hamming_batch = []
        for b1, b2, b5 in zip(t3, t4, t5):
            r = reward_by_unit_counts(b1, b2, b5)
            hamming_batch.append(r)
        print('hamming_batch:', hamming_batch) if debug else None

        reward_batch = []
        for r1, r2 in zip(leven_batch, hamming_batch):
            reward_batch.append(weight_leven * r1 + weight_hamming * r2)
        print('reward_batch:', reward_batch) if debug else None

        rewards_traj.append(reward_batch)

    print('rewards_traj:', rewards_traj) if debug else None 

    rewards_numpy = np.array(rewards_traj)
    rewards_tensor = torch.tensor(rewards_numpy, dtype=torch.float32, device=device)

    return rewards_tensor


def test():
    levenshtein = ED.levenshtein_recur
    hammingDist = ED.hammingDist

    Start = 0
    Stop = SCHP.max_unit_type

    print("Stop is :", Stop) if debug else None

    limit = 5

    l_1 = []
    l_2 = []

    # random
    #[l_1.append(random.randrange(Start, Stop)) for i in range(limit)]
    #[l_2.append(random.randrange(Start, Stop)) for i in range(limit)]

    # specfic
    l_1 = [13, 23, 45, 1114111]
    l_2 = [13, 45, 1114110]

    s_1 = list2str(l_1)
    s_2 = list2str(l_2)

    print("edit distance between 'l_1', 'l_2'", Levenshtein.distance(s_1, s_2))

    # note: hamming distance need the two lists have equal length
    l_1 = [13, 23, 45, 1114111]
    l_2 = [13, 21, 45, 1114110]

    s_1 = list2str(l_1)
    s_2 = list2str(l_2)

    print("hamming distance between 'l_1', 'l_2'", Levenshtein.hamming(s_1, s_2))  

    return


if __name__ == '__main__':
    test()
# -*- coding: utf-8 -*-
"""追加到 the training host 的 pseudo_reward.py 末尾。
built_unit v2 + battle：思路参考 DI-Star (opendilab/DI-star, Apache-2.0)，
用本项目自己的方式重写，非逐行复制。原作者版权归 opendilab，特此标注。
"""
import os as _os

# ============ built_unit v2：累计造过种类(bool) + 边际奖励 ============
# 参考 DI-Star 的 built_unit reward 思路（Apache-2.0），本项目自行实现：
#   - 统计"造过哪些种类"（bool），不是"当前在场数量"（会误罚单位死亡）
#   - Hamming 距离 = 目标种类集合 与 已造种类集合 的不一致数
#   - 边际奖励 = -(new_dist - old_dist) / norm
#   - 时间衰减：8/16/24 分钟 ×1/0.5/0.25/0（复用 time_decay_scale）
class BuiltUnitTracker:
    def __init__(self):
        self.built = set()          # 累计造过的 unit_type（bool 语义）
        self.target = set()         # Z 造过的种类
        self.old_dist = None
        self.norm = 1

    def set_target(self, z_unit_types):
        self.target = set(int(t) for t in z_unit_types)
        self.norm = max(len(self.target), 1)
        self.reset()

    def reset(self):
        self.built = set()
        # [BUGFIX 12-02] 对齐DI-Star agent.py:252：
        # old_cum_reward = -hamming(空, target)/norm = -len(target)/norm
        # 即 old_dist = len(target)。第一步造对才有正边际奖励。
        self.old_dist = len(self.target)

    def step(self, new_unit_types, game_loop):
        """new_unit_types: 本步新造出来的 unit_type 列表（累计集合由 tracker 维护）。
        返回边际奖励 (float)。"""
        self.built.update(int(t) for t in new_unit_types)
        # Hamming on bool sets: 对称差的元素数
        dist = len(self.target.symmetric_difference(self.built))
        if self.old_dist is None:
            self.old_dist = dist
            return 0.0
        marginal = -(dist - self.old_dist) / self.norm
        marginal *= time_decay_scale(game_loop=game_loop)
        self.old_dist = dist
        return marginal


# ============ battle：战斗分差（我方 killed 变化 - 对手 killed 变化）============
# 参考 DI-Star 的 battle reward 思路（Apache-2.0），本项目自行实现：
#   battle_score = killed_minerals + 1.5 * killed_vespene
#   battle_reward = (我方 battle_score 变化 - 对手变化) / norm
# 注：本项目对内置 bot 对战时 fog 下拿不到对手 score，
#     默认只算单边（我方 killed 变化）；若环境提供 opponent score 可传入 opponent_score。
class BattleTracker:
    def __init__(self, norm=None, use_opponent=True):
        self.norm = float(norm) if norm else 1000.0   # 默认尺度，避免奖励过大
        self.use_opponent = use_opponent
        self.prev_my = None
        self.prev_op = None

    def reset(self):
        self.prev_my = None
        self.prev_op = None

    @staticmethod
    def _score(killed_minerals, killed_vespene):
        return float(killed_minerals) + 1.5 * float(killed_vespene)

    def step(self, killed_minerals, killed_vespene, opponent_score=None):
        my = self._score(killed_minerals, killed_vespene)
        if self.prev_my is None:
            self.prev_my = my
            self.prev_op = opponent_score
            return 0.0
        delta = my - self.prev_my
        if self.use_opponent and opponent_score is not None and self.prev_op is not None:
            delta -= (opponent_score - self.prev_op)
        self.prev_my = my
        self.prev_op = opponent_score
        return delta / self.norm


# ============ 开关（默认0，保持历史行为）============
PSEUDO_BUILTUNIT_V2 = _os.environ.get("MAS_PSEUDO_BUILTUNIT_V2", "0") == "1"
PSEUDO_BATTLE = _os.environ.get("MAS_PSEUDO_BATTLE", "0") == "1"
PSEUDO_BATTLE_NORM = float(_os.environ.get("MAS_PSEUDO_BATTLE_NORM", "1000"))
PSEUDO_BATTLE_USE_OPP = _os.environ.get("MAS_PSEUDO_BATTLE_OPPONENT", "0") == "1"
# -*- coding: utf-8 -*-
"""追加到 pseudo_reward.py：BuildOrderTracker（正确版 build_order 奖励）
思路参考 DI-Star (opendilab/DI-star, Apache-2.0) 的 build_order reward，
结合本项目今天定论：相对坐标 + 修改版 Levenshtein。本项目自行实现，非逐行复制。
"""
import json as _json

class BuildOrderTracker:
    """正确版 build_order 边际奖励（事件序号对齐 clip，不感知时间）。
    Z 事件: [{"type": unit_type, "pos": [dx,dy] or None}, ...] 已转相对出生点。
    """
    def __init__(self, threshold=4.0, max_cost=0.8):
        self.target_types = []
        self.target_pos = []
        self.agent_types = []
        self.agent_pos = []
        self.old_dist = None
        self.norm = 1
        self.threshold = threshold
        self.max_cost = max_cost

    def set_target(self, z_events):
        self.target_types = [int(e["type"]) for e in z_events]
        self.target_pos = [e.get("pos") for e in z_events]
        self.norm = max(len(self.target_types), 1)
        self.reset()

    def reset(self):
        self.agent_types = []
        self.agent_pos = []
        self.old_dist = None

    @staticmethod
    def _pos_cost(p1, p2, threshold, max_cost):
        if p1 is None or p2 is None:
            return 0.0
        d = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5
        return min(d / threshold, max_cost)

    def _lev(self, at, ap, zt, zp):
        """修改版 Levenshtein：类型不同罚1，类型相同加位置距离"""
        n, m = len(at), len(zt)
        dp = [[0.0] * (m + 1) for _ in range(n + 1)]
        for j in range(m + 1): dp[0][j] = float(j)
        for i in range(n + 1): dp[i][0] = float(i)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if at[i-1] == zt[j-1]:
                    dp[i][j] = dp[i-1][j-1] + self._pos_cost(ap[i-1], zp[j-1], self.threshold, self.max_cost)
                else:
                    dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + 1)
        return dp[n][m]

    def step(self, new_type, new_pos):
        """agent造了一个新事件 → 边际奖励。事件序号对齐：Z截到agent当前长度。"""
        if new_type is None:
            return 0.0
        self.agent_types.append(int(new_type))
        self.agent_pos.append(new_pos)
        k = len(self.agent_types)
        zt = self.target_types[:k]
        zp = self.target_pos[:k]
        d = self._lev(self.agent_types, self.agent_pos, zt, zp)
        if self.old_dist is None:
            self.old_dist = d
            return 0.0
        marginal = -(d - self.old_dist) / self.norm   # 距离减少=正奖励
        self.old_dist = d
        return marginal


# ============ Z 数据加载（dir1 60局，相对出生点）============
def load_z_pool(path):
    """加载 60 局 BO 事件 + 出生点，转成相对偏移的 Z pool"""
    data = _json.load(open(path))
    spawns = _json.load(open("/tmp/human_spawns.json"))
    pool = []
    for r in data:
        spawn = spawns.get(r["replay"])
        ev = []
        for e in r["events"]:
            pos = e.get("pos")
            rel = [round(pos[0]-spawn[0], 1), round(pos[1]-spawn[1], 1)] if (pos and spawn) else pos
            ev.append({"gl": e["gl"], "type": e["new_type"], "pos": rel})
        pool.append(ev)
    return pool


# ============ 开关 ============
MAS_BO_V2 = _os.environ.get("MAS_PSEUDO_BO_V2", "0") == "1"
MAS_BO_Z_REPLAY = _os.environ.get("MAS_PSEUDO_Z_REPLAY", "0") == "1"
# -*- coding: utf-8 -*-
"""追加到 pseudo_reward.py：UnitLossTracker 我方单位损失追踪器
思路：tag 消失=真实死亡，按 SC2 单位成本加权，补 battle 单边缺陷（对手杀我信号）。
借鉴 DI-Star "战斗净收益" 思想（Apache-2.0），本项目自行实现。
"""
import os as _os2

# SC2 标准单位成本 (mineral, vespene)，与 DI-Star battle_score 口径一致：mineral + 1.5*vespene
_SC2_UNIT_COST = {
    84: (50, 0),    # Probe
    73: (100, 0),   # Zealot
    74: (125, 50),  # Stalker
    77: (50, 100),  # Sentry
    311: (25, 75),  # Adept
    60: (100, 0),   # Pylon
    61: (75, 25),   # Assimilator
    62: (150, 0),   # Gateway
    72: (150, 0),   # Cybernetics Core
    63: (150, 0),   # Forge
    66: (6, 0),     # Photon Cannon
    67: (150, 0),   # Stargate
    70: (200, 100), # Robotics Bay
    71: (200, 100), # Robotics Facility
    59: (400, 0),   # Nexus
}

class UnitLossTracker:
    """追踪我方单位真实损失（tag消失），返回损失价值（battle_score口径）。
    关键：用 tag 而非数量——一减一加不会抵消（用户 12-02 洞察）。
    排除假消失：Probe 进 Assimilator 会从 raw_units 消失，用宽限帧过滤。
    """
    def __init__(self, norm=30.0, grace_steps=100):
        self.norm = float(norm)          # 对齐 DI-Star battle_norm 默认30
        self.grace_steps = grace_steps   # tag消失后宽限N步，若回来则不算死亡
        self.tag_type = {}               # tag -> unit_type
        self.pending = {}                # tag -> (unit_type, 剩余宽限步数)
        self.total_loss = 0.0            # 累计损失价值(未归一)
        self.last_loss = 0.0

    def reset(self):
        self.tag_type = {}
        self.pending = {}
        self.total_loss = 0.0
        self.last_loss = 0.0

    def seed(self, tag_type_dict):
        """开局用当前单位初始化，避免开局单位被当死亡"""
        self.tag_type = {int(t): int(ut) for t, ut in tag_type_dict.items()}

    @staticmethod
    def _value(unit_type):
        km, kv = _SC2_UNIT_COST.get(int(unit_type), (0, 0))
        return km + 1.5 * kv   # DI-Star battle_score 口径

    def step(self, current_tag_type):
        """current_tag_type: {tag: unit_type} 当前帧我方单位。
        返回本步损失奖励（负值，已归一 /norm）。"""
        cur = {int(t): int(ut) for t, ut in current_tag_type.items()}

        # 1) pending 中若 tag 回来了 → 假消失(如采气Probe)，取消
        for t in list(self.pending.keys()):
            if t in cur:
                del self.pending[t]

        # 2) pending 中宽限耗尽的 → 确认为真实死亡
        step_loss = 0.0
        for t, (ut, left) in list(self.pending.items()):
            if left <= 1:
                step_loss += self._value(ut)
                del self.pending[t]
            else:
                self.pending[t] = (ut, left - 1)

        # 3) 本帧新消失的 tag → 进 pending
        # Probe(84)进矿会消失很久 → 用长grace；战斗单位用短grace及时计罚
        for t, ut in self.tag_type.items():
            if t not in cur and t not in self.pending:
                g = 200 if ut == 84 else min(self.grace_steps, 5)
                self.pending[t] = (ut, g)

        # 4) 新出现的 tag → 加入（新造单位）
        for t, ut in cur.items():
            if t not in self.tag_type:
                self.tag_type[t] = ut

        # 5) 从 tag_type 移除已确认死亡的
        for t, (ut, left) in list(self.pending.items()):
            if t not in cur and left <= 1:
                self.tag_type.pop(t, None)

        self.total_loss += step_loss
        self.last_loss = step_loss
        return -step_loss / self.norm   # 损失=负奖励

MAS_UNIT_LOSS = _os2.environ.get("MAS_UNIT_LOSS", "0") == "1"
MAS_UNIT_LOSS_NORM = float(_os2.environ.get("MAS_UNIT_LOSS_NORM", "30"))
