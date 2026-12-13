#!/usr/bin/env python
# -*- coding: utf-8 -*-

" Help code for rl training "

# modified from AlphaStar pseudo-code
import os
import traceback
import collections
import copy

import numpy as np

import torch

from pysc2.lib.features import FeatureUnit

from alphastarmini.core.rl.alphastar_agent import AlphaStarAgent

from alphastarmini.lib.hyper_parameters import Arch_Hyper_Parameters as AHP
from alphastarmini.lib.utils import load_latest_model, initial_model_state_dict, get_batch_unit_type_mask

from alphastarmini.third import action_dict as AD

__author__ = "Ruo-Ze Liu"

debug = False

TRAJECTORY_FIELDS = [
    'state',  # Player observation.
    'baseline_state',  # Opponent observation, used for value network.
    'baseline_state_op',
    'memory',  # State of the agent (used for initial LSTM state).
    'z',  # Conditioning information for the policy.
    'is_final',  # If this is the last step.
    # namedtuple of masks for each action component. 0/False if final_step of
    # trajectory, or the argument is not used; else 1/True.
    'masks',
    'unit_type_entity_mask',
    'action',  # Action taken by the agent.
    'behavior_logits',  # namedtuple of logits of the behavior policy.
    'teacher_logits',  # namedtuple of logits of the supervised policy.
    'reward',  # Reward for the agent after taking the step.
    'player_select_units_num',  # action select units num
    'entity_num',  # the entity nums in this state
    'build_order',  # build_order
    'z_build_order',  # the build_order for the sampled replay
    'unit_counts',  # unit_counts
    'z_unit_counts',  # the unit_counts for the sampled replay
    'game_loop',  # seconds = int(game_loop / 22.4) 
    'last_list',  # [last_delay, last_action_type, last_repeat_queued]
    # [pseudo_v2] 每步预计算的伪奖励（float，非None，供独立baseline使用）
    'r_bo_v2',
    'r_bu_v2',
    # [P3 FIX] 区分"真实终局"与"padding填充"，供 td_lambda_loss 精确归一化。
    # is_final 仍保留原语义（控制 discounts 截断）；is_padding 只用于 loss 分母。
    'is_padding',
]

Trajectory = collections.namedtuple('Trajectory', TRAJECTORY_FIELDS)


def get_supervised_agent(race, device, path="./model/", model_type="sl", restore=True):
    as_agent = AlphaStarAgent(name='supervised', race=race, initial_weights=None)

    if restore:
        # sl_model = load_latest_model(model_type=model_type, path=path)
        # if sl_model is not None:
        #     as_agent.agent_nn.model = sl_model
        # ---- 2026-11-16 RL 技术债 D10：权重加载失败必须显式报错 ----
        # 原实现不检查 initial_model_state_dict 的返回值：目录里没有匹配权重时
        # 它只 print("No models are found!") 就 return None，这里继续返回随机初始化的
        # agent —— 训练/评测照常跑、曲线照常出，但结果毫无意义。
        # 显式指定 MAS_RL_INIT_MODEL / EVAL_MODEL 且路径写错时，torch.load 会自己抛
        # FileNotFoundError（这条路径本来就安全）；这里补的是"未指定且目录为空"的静默分支。
        _loaded = initial_model_state_dict(model_type=model_type, path=path,
                                           model=as_agent.agent_nn.model, device=device)
        if _loaded is None:
            raise RuntimeError(
                "get_supervised_agent: restore=True 但没有加载到任何权重 "
                "(model_type=%s, path=%s)。请设 MAS_RL_INIT_MODEL / EVAL_MODEL 显式指定 .pth，"
                "或确认目录内有匹配文件；拒绝用随机初始化继续。" % (model_type, path))

    return as_agent


def namedtuple_one_list(trajectory_list):
    try:           
        d = [list(itertools.chain(*l)) for l in zip(*trajectory_list)]
        #print('len(d):', len(d))
        new = Trajectory._make(d)
        del d

    except Exception as e:
        print("stack_namedtuple Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())

        return None

    return new


def stack_namedtuple(trajectory):
    try:           
        d = list(zip(*trajectory))
        #print('len(d):', len(d))
        new = Trajectory._make(d)
        del d

    except Exception as e:
        print("stack_namedtuple Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())

        return None

    return new


def namedtuple_zip(trajectory):
    """把 [batch][seq] 的字段转置成 [seq][batch]。

    FIX(第9轮 缺陷①): 原实现是
        d = [list(zip(*z)) for z in trajectory]
    对**任何为 None 的字段**都会炸 `TypeError: 'NoneType' object is not iterable`，
    而 `rl_vs_inner_bot_mp.py:469` 构造 Trajectory 时就有 5 个字段是 None
    （baseline_state_op / z / z_build_order / unit_counts / z_unit_counts）。

    后果不是"这一项丢了"，而是整个函数 catch 后 **return None**
    -> 下游 `compute_pseudoreward(trajectories=None)` 报
       `AttributeError: 'NoneType' object has no attribute 'reward'`
    -> **loss_function 在真实训练里必然断在这里**。

    修法：None 字段填成 [None] * seq_len。
    为什么必须是"长度为 seq 的 None 列表"而不是保持 None：
      下游 `sum_upgo_loss` 里有 `Trajectory(*tuple(item[:-1] for item in trajectories))`
      对**每个字段**做切片，None 不能切片，[None]*T 可以。
    """
    try:
        # 转置后的长度 = 每个样本的步数，从第一个**有效**字段推断。
        # 「有效」= 不是 None、非空、第一个元素不是 None、且元素可求 len。
        # 最后一条必要：像 is_final 这种字段每步是 python bool，len(False) 会抛 TypeError。
        #
        # ⚠️ 只判 `z is None` 不够：`stack_namedtuple` 已经把单值变成了 tuple，
        #    所以 z 实际上是 (None, None, ..., None) —— 8 个 None 的 tuple。
        #    这时 `zip(*z)` = zip(None, None, ...) 仍然会炸。
        #    （第一版就是这么漏的：改了 `z is None` 但没覆盖 tuple-of-None。）
        seq_len = None
        for z in trajectory:
            if z is not None and len(z) > 0 and z[0] is not None:
                try:
                    seq_len = len(z[0])
                    break
                except TypeError:
                    continue

        d = []
        for z in trajectory:
            is_empty = (z is None) or (len(z) == 0) or (z[0] is None)
            if is_empty:
                d.append([None] * (seq_len if seq_len is not None else 0))
            else:
                # 保持与原实现完全一致的输出结构（元素是 tuple，不是 list），
                # 尽量不改变下游 torch.tensor(...) 吃到的类型。
                d.append(list(zip(*z)))
        new = Trajectory._make(d)
        del d

    except Exception as e:
        print("namedtuple_zip Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())

        return None

    return new


def namedtuple_deepcopy(trajectories):
    try:
        # shape before: [batch_size x dict_name x seq_size]
        # 
        #trajectory = stack_namedtuple(trajectories)
        batch_list = [] 
        for trajectory in trajectories:
            d = [copy.deepcopy(z) for z in trajectory]
            new = Trajectory._make(d)
            batch_list.append(new)

        # batch_list = [] 
        # for batch_item in batch_seq_trajectory:
        #     seq_list = []
        #     for seq_item in batch_item:
        #         d = [copy.deepcopy(z) for z in seq_item]
        #         d = Trajectory._make(d)
        #         seq_list.append(d)
        #         del seq_item
        #     del batch_item
        #     batch_list.append(seq_list)
        # del batch_seq_trajectory

    except Exception as e:
        print("namedtuple_zip Exception cause return, Detials of the Exception:", e)
        print(traceback.format_exc())

        return None

    return batch_list


def get_unit_type_mask(action, obs):
    function_id = action.action_type
    obs_list = [obs]
    action_types = [function_id]

    unit_type_masks = get_batch_unit_type_mask(action_types, obs_list)
    unit_type_mask = unit_type_masks[0].reshape(-1)
    del unit_type_masks, obs_list, action_types, function_id

    return unit_type_mask


def get_mask(action, action_spec):
    function_id = action.action_type.item()
    need_args = action_spec.functions[function_id].args

    # action type and delay is always enable
    action_mask = [1, 1, 0, 0, 0, 0]

    for arg in need_args:
        print("arg:", arg) if debug else None
        if arg.name == 'queued':
            action_mask[2] = 1
        elif arg.name == 'unit_tags':
            action_mask[3] = 1
        elif arg.name == 'target_unit_tag':
            action_mask[4] = 1
        elif arg.name == 'world':
            action_mask[5] = 1                       

    print('action_mask:', action_mask) if debug else None
    del action, function_id, need_args

    return action_mask
