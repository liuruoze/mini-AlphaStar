#!/usr/bin/env python
# -*- coding: utf-8 -*-

"Library for RL algorithms."

# modified from AlphaStar pseudo-code
import os
import traceback
import collections
import itertools
import gc

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphastarmini.core.rl.rl_utils import Trajectory
from alphastarmini.core.rl.action import ArgsActionLogits

from alphastarmini.lib.hyper_parameters import Arch_Hyper_Parameters as AHP
from alphastarmini.lib.hyper_parameters import StarCraft_Hyper_Parameters as SCHP
from alphastarmini.lib.hyper_parameters import Label_Size as LS
from alphastarmini.lib.hyper_parameters import Scalar_Feature_Size as SFS

__author__ = "Ruo-Ze Liu"

debug = False


def reverse_seq(sequence):
    """Reverse sequence along dim 0.
    Args:
      sequence: Tensor of shape [T, B, ...].
    Returns:
      Tensor of same shape as sequence with dim 0 reversed up to sequence_lengths.
    """
    return torch.flip(sequence, [0])


def lambda_returns(values_tp1, rewards, discounts, lambdas=0.8):
    """Computes lambda returns.
    """
    # assert v_tp1 = torch.concat([values[1:, :], torch.unsqueeze(bootstrap_value, 0)], axis=0)
    # `back_prop=False` prevents gradients flowing into values and
    # bootstrap_value, which is what you want when using the bootstrapped
    # lambda-returns in an update as targets for values.
    return multistep_forward_view(rewards, discounts, values_tp1, lambdas)


def multistep_forward_view(rewards, pcontinues, state_values, lambda_,):
    """Evaluates complex backups (forward view of eligibility traces).
      ```python
      result[t] = rewards[t] + pcontinues[t] * (lambda_[t] * result[t+1] + (1-lambda_[t]) * state_values[t])
      result[last] = rewards[last] + pcontinues[last] * state_values[last]
      ```
      This operation evaluates multistep returns where lambda_ parameter controls
      mixing between full returns and boostrapping.
      ```
    Args:
      rewards: Tensor of shape `[T, B]` containing rewards.
      pcontinues: Tensor of shape `[T, B]` containing discounts.
      state_values: Tensor of shape `[T, B]` containing state values.
      lambda_: Mixing parameter lambda.
    Returns:
        Tensor of shape `[T, B]` containing multistep returns.
    """
    # Regroup:
    #   result[t] = (rewards[t] + pcontinues[t]*(1-lambda_)*state_values[t]) +
    #               pcontinues[t]*lambda_*result[t + 1]
    # Define:
    #   sequence[t] = rewards[t] + pcontinues[t]*(1-lambda_)*state_values[t]
    #   discount[t] = pcontinues[t]*lambda_
    # Substitute:
    #   result[t] = sequence[t] + discount[t]*result[t + 1]
    # Boundary condition:
    #   result[last] = rewards[last] + pcontinues[last]*state_values[last]
    # Add and subtract the same quantity at BC:
    #   state_values[last] =
    #       lambda_*state_values[last] + (1-lambda_)*state_values[last]
    # This makes:
    #   result[last] =
    #       (rewards[last] + pcontinues[last]*(1-lambda_)*state_values[last]) +
    #       pcontinues[last]*lambda_*state_values[last]
    # Substitute in definitions for sequence and discount:
    #   result[last] = sequence[last] + discount[last]*state_values[last]
    # Define:
    #   initial_value=state_values[last]
    # We get the following recurrent relationship:
    #   result[last] = sequence[last] + discount[last] * initial_value
    #   result[k] = sequence[k] + discount[k] * result[k + 1]
    # This matches the form of scan_discounted_sum:
    #   result = scan_sum_with_discount(sequence, discount,
    #                                   initial_value = state_values[last])

    sequence = rewards + pcontinues * state_values * (1 - lambda_)
    discount = pcontinues * lambda_

    return scan_discounted_sum(sequence, discount, state_values[-1], reverse=True)


def scan_discounted_sum(sequence, decay, initial_value, reverse=False):
    """Evaluates a cumulative discounted sum along dimension 0.
      ```python
      if reverse = False:
        result[1] = sequence[1] + decay[1] * initial_value
        result[k] = sequence[k] + decay[k] * result[k - 1]
      if reverse = True:
        result[last] = sequence[last] + decay[last] * initial_value
        result[k] = sequence[k] + decay[k] * result[k + 1]
      ```
    Respective dimensions T, B and ... have to be the same for all input tensors.
    T: temporal dimension of the sequence; B: batch dimension of the sequence.
    Args:
      sequence: Tensor of shape `[T, B, ...]` containing values to be summed.
      decay: Tensor of shape `[T, B, ...]` containing decays/discounts.
      initial_value: Tensor of shape `[B, ...]` containing initial value.
      reverse: Whether to process the sum in a reverse order.
    Returns:
      Cumulative sum with discount. Same shape and type as `sequence`.
    """

    elems = [sequence, decay]
    if reverse:
        elems = [reverse_seq(s) for s in elems]
        [sequence, decay] = elems

    elems = [s.unsqueeze(0) for s in elems]
    elems = torch.cat(elems, dim=0) 
    elems = torch.transpose(elems, 0, 1)

    def scan(foo, x, initial_value, debug=False):
        res = []
        a_ = initial_value.clone().detach()
        res.append(foo(a_, x[0]).unsqueeze(0))
        a_ = foo(a_, x[0])

        for i in range(1, len(x)):
            res.append(foo(a_, x[i]).unsqueeze(0))
            a_ = foo(a_, x[i])

        del a_

        return torch.cat(res)

    result = scan(lambda a, x: x[0] + x[1] * a, elems, initial_value=initial_value)

    del scan

    if reverse:
        result = reverse_seq(result)

    del elems

    return result


def vtrace_advantages(clipped_rhos, rewards, discounts, values, bootstrap_value, lamda=0.8):
    """Computes v-trace return advantages.

    see below function "vtrace_from_importance_weights"
    """
    return vtrace_from_importance_weights(rhos=clipped_rhos, discounts=discounts, rewards=rewards, 
                                          values=values, bootstrap_value=bootstrap_value,
                                          lamda=lamda)


VTraceReturns = collections.namedtuple('VTraceReturns', 'vs pg_advantages')


def vtrace_from_importance_weights(
        rhos, discounts, rewards, values, bootstrap_value,
        clip_rho_threshold=1.0, clip_pg_rho_threshold=1.0, lamda=0.8):
    r"""
    https://github.com/deepmind/trfl/blob/40884d4bb39f99e4a642acdbe26113914ad0acec/trfl/vtrace_ops.py#L154
    V-trace from log importance weights.Calculates V-trace actor critic targets as described in
    "IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures"
    by Espeholt, Soyer, Munos et al. In the notation used throughout documentation and comments, T refers to the
    time dimension ranging from 0 to T-1. B refers to the batch size and NUM_ACTIONS refers to the number of actions. 
    This code also supports the case where all tensors have the same number of additional dimensions, e.g.,
    `rewards` is `[T, B, C]`, `values` is `[T, B, C]`, `bootstrap_value` is `[B, C]`.
    Args:
      log_rhos: A float32 tensor of shape `[T, B, NUM_ACTIONS]` representing the
        log importance sampling weights, i.e.
        log(target_policy(a) / behaviour_policy(a)). V-trace performs operations
        on rhos in log-space for numerical stability.
      discounts: A float32 tensor of shape `[T, B]` with discounts encountered when following the behaviour policy.
      rewards: A float32 tensor of shape `[T, B]` containing rewards generated by following the behaviour policy.
      values: A float32 tensor of shape `[T, B]` with the value function estimates wrt. the target policy.
      bootstrap_value: A float32 of shape `[B]` with the value function estimate at time T.
      clip_rho_threshold: A scalar float32 tensor with the clipping threshold for
        importance weights (rho) when calculating the baseline targets (vs).
        rho^bar in the paper. If None, no clipping is applied.
      clip_pg_rho_threshold: A scalar float32 tensor with the clipping threshold
        on rho_s in \rho_s \delta log \pi(a|x) (r + \gamma v_{s+1} - V(x_s)). If
        None, no clipping is applied.
      name: The name scope that all V-trace operations will be created in.
    Returns:
      A VTraceReturns namedtuple (vs, pg_advantages) where:
        vs: A float32 tensor of shape `[T, B]`. Can be used as target to
          train a baseline (V(x_t) - vs_t)^2.
        pg_advantages: A float32 tensor of shape `[T, B]`. Can be used as the
          advantage in the calculation of policy gradients.
    """

    if clip_rho_threshold is not None:
        clip_rho_threshold = torch.tensor(clip_rho_threshold, dtype=torch.float32, device=values.device)
    if clip_pg_rho_threshold is not None:
        clip_pg_rho_threshold = torch.tensor(clip_pg_rho_threshold, dtype=torch.float32, device=values.device)

    # Make sure tensor ranks are consistent.
    if clip_rho_threshold is not None:
        clipped_rhos = torch.clamp(rhos, max=clip_rho_threshold)
    else:
        clipped_rhos = rhos
    cs = torch.clamp(rhos, max=1.)

    # Append bootstrapped value to get [v1, ..., v_t+1]
    values_t_plus_1 = torch.cat(
        [values[1:], bootstrap_value.unsqueeze(0)], axis=0)

    deltas = clipped_rhos * (rewards + discounts * values_t_plus_1 - values)
    flip_discounts = torch.flip(discounts, dims=[0])
    flip_cs = torch.flip(cs, dims=[0])
    flip_deltas = torch.flip(deltas, dims=[0])

    sequences = [item for item in zip(flip_discounts, flip_cs, flip_deltas)]

    del flip_discounts, flip_cs, flip_deltas, deltas, values_t_plus_1, cs

    # V-trace vs are calculated through a 
    # scan from the back to the beginning
    # of the given trajectory.
    def scanfunc(acc, sequence_item):
        discount_t, c_t, delta_t = sequence_item
        return delta_t + lamda * discount_t * c_t * acc

    initial_values = torch.zeros_like(bootstrap_value, device=bootstrap_value.device)

    # our implemented scan function for pytorch
    def scan(foo, x, initial_value):
        res = []
        a_ = initial_value.clone().detach()
        res.append(foo(a_, x[0]).unsqueeze(0))

        # should not miss this line
        a_ = foo(a_, x[0])

        for i in range(1, len(x)):
            res.append(foo(a_, x[i]).unsqueeze(0))
            a_ = foo(a_, x[i])

        del a_

        return torch.cat(res)

    vs_minus_v_xs = scan(foo=scanfunc, x=sequences, initial_value=initial_values)
    del scanfunc, sequences, initial_values

    # Reverse the results back to original order.
    vs_minus_v_xs = torch.flip(vs_minus_v_xs, dims=[0])

    # Add V(x_s) to get v_s.
    vs = torch.add(vs_minus_v_xs, values)

    # Advantage for policy gradient.
    vs_t_plus_1 = torch.cat([vs[1:], bootstrap_value.unsqueeze(0)], axis=0)

    if clip_pg_rho_threshold is not None:
        clipped_pg_rhos = torch.clamp(rhos, max=clip_pg_rho_threshold)
    else:
        clipped_pg_rhos = rhos

    pg_advantages = (clipped_pg_rhos * (rewards + discounts * vs_t_plus_1 - values))

    del clipped_pg_rhos, rewards, discounts, vs_t_plus_1, values, vs_minus_v_xs, bootstrap_value

    # Make sure no gradients backpropagated through the returned values.
    return VTraceReturns(vs=vs.detach(), pg_advantages=pg_advantages.detach())


def simple_vtrace_advantages(clipped_rhos, rewards, discounts, values, bootstrap):
    '''Inspried by DI-Star '''
    lamda = 0.8  # 0.8

    bootstrap = bootstrap.unsqueeze(0)

    all_values = torch.cat([values, bootstrap], dim=0)
    values_tp1 = all_values[1:]
    delta = clipped_rhos * (rewards + discounts * values_tp1 - values)

    value_vtrace = torch.empty_like(all_values)
    value_vtrace[-1] = bootstrap
    for i in range(all_values.shape[0] - 2, -1, -1):
        value_vtrace[i] = all_values[i] + delta[i] + discounts[i] * lamda * clipped_rhos[i] * \
            (value_vtrace[i + 1] - all_values[i + 1])

    values_vtrace_tp1 = value_vtrace[1:]
    advantages = clipped_rhos * (rewards + discounts * values_vtrace_tp1 - values)
    return (value_vtrace[:-1].detach(), advantages.detach())


def upgo_returns(values, rewards, discounts, bootstrap, debug=False):
    """Computes the UPGO return targets.

    Args:
      values: Estimated state values. Shape [T, B].
      rewards: Rewards received moving to the next state. Shape [T, B].
      discounts: If the step is NOT final. Shape [T, B].
      bootstrap: Bootstrap values. Shape [B].
    Returns:
      UPGO return targets. Shape [T, B].
    """
    # we change it to pytorch version
    # next_values = np.concatenate((values[1:], np.expand_dims(bootstrap, axis=0)), axis=0)
    # next_values. Shape [T, B].
    next_values = torch.cat([values[1:], bootstrap.unsqueeze(dim=0)], dim=0)

    # print("next_values:", next_values) if debug else None
    # print("rewards:", rewards) if debug else None
    # print("discounts:", discounts) if debug else None
    # print("discounts * next_values:", discounts * next_values) if debug else None
    # print("rewards + discounts * next_values:", rewards + discounts * next_values) if debug else None
    # print("values:", values) if debug else None
    # print("(rewards + discounts * next_values) >= values:", (rewards + discounts * next_values) >= values) if debug else None

    # Upgo can be viewed as a lambda return! The trace continues (i.e. lambda =
    # 1.0) if r_t + V_tp1 > V_t. original G_t = r_t +  
    lambdas = (rewards + discounts * next_values) >= values
    print("lambdas:", lambdas) if debug else None

    # change the bool tensor to float tensor
    lambdas = lambdas.float()
    print("lambdas:", lambdas) if debug else None

    # Shift lambdas left one slot, such that V_t matches indices with lambda_tp1.
    # lambdas = np.concatenate((lambdas[1:], np.ones_like(lambdas[-1:])), axis=0)
    lambdas = torch.cat([lambdas[1:], torch.ones_like(lambdas[-1:], device=lambdas.device)], dim=0)
    print("lambdas:", lambdas) if debug else None

    return lambda_returns(next_values, rewards, discounts, lambdas)


def entropy(all_logits, selected_mask=None, entity_mask=None, unit_type_entity_mask=None, 
            outlier_remove=False):
    [policy_logits] = all_logits
    log_policy = F.log_softmax(policy_logits, dim=-1) 
    policy = torch.exp(log_policy)  # more stable than softmax(policy_logits)
    x = log_policy

    if selected_mask is not None:
        x = x * selected_mask.unsqueeze(-1)    
    if entity_mask is not None:
        x = x * entity_mask
    if unit_type_entity_mask is not None:
        x = x * unit_type_entity_mask

    x = -policy * x

    # if len(x.shape) == 3:
    #     print('policy[0, 1, 44]', policy[0, 1, 44])
    #     print('x[0, 1, 44]', x[0, 1, 44])
    #     print('policy[2, 1, 40]', policy[2, 1, 40])
    #     print('x[2, 1, 40]', x[2, 1, 40])

    x = remove_outlier(x, outlier_remove)

    # if len(x.shape) == 3:
    #     print(stop)

    #     print('entropy x', x)
    #     print('x.shape', x.shape)

    del all_logits, policy_logits, log_policy, policy
    del selected_mask, entity_mask, unit_type_entity_mask

    return x


# ---- 第 65 轮（Kimi-03 P0）：KL 到底算什么，必须二选一并写清楚 ----
# `MAS_KL_MODE`:
#   legacy（默认，保持历史可复现）—— 现状：在共同支撑集上求**部分和**，
#       Σ_m p_t(m)·(log p_t(m) − log p_s(m))，其中 p_t/p_s 是**全分布**的 softmax 值。
#       它**不是** KL：被排除位置的贡献被直接丢掉，没有任何重归一化，
#       所以既可能 < 0，概率质量之和也 < 1。历史上出现负数正是这个原因。
#   renorm —— 严格在共同支撑集上**重归一化后**再算 KL，数学上保证 ≥ 0。
#       空支撑集定义为 0（不参与 loss）。
# ---- 2026-11-16 设计裁定 #1：默认 legacy → renorm ----
# 依据（`.workbuddy/memory/2026-11-03.md` §65–68，实测非推断）：
#   1) legacy 当初默认只是"无消融证据前的保守选择"，原文即如此记录；
#   2) 同一批真实轨迹、同一权重：action_type legacy 0.4999 vs renorm 0.0212，
#      大 23.6 倍；设计意图是 0.0021 —— action_type 一直承受约 24 倍蒸馏压力；
#   3) renorm 三次 30 min 长跑零负 KL；legacy 一次 30 min 就有 2 个负值 head
#      （units −1.04e-3、target_unit −7.9e-4）；
#   4) 开销 T_serve 82.69 vs 82.15 ms，仅 +0.7%。
# 结论：legacy 无设计依据、有实测危害。默认切 renorm，
# 需要复现旧结果时显式设 MAS_KL_MODE=legacy（开关保留，不删代码）。
KL_MODE = os.environ.get("MAS_KL_MODE", "renorm").strip().lower()


def _merge_keep(x, masks):
    """把若干结构化掩码并成一个与 x 同形的 bool 掩码。"""
    keep = torch.ones_like(x, dtype=torch.bool)
    for m in masks:
        if m is None:
            continue
        b = (m > 0)
        if b.dim() < keep.dim():
            b = b.unsqueeze(-1) if b.dim() == keep.dim() - 1 else b
        try:
            keep = keep & b.expand_as(keep)
        except RuntimeError:
            # 形状对不上时不硬塞：宁可报错也不静默错掩码
            raise RuntimeError("kl_renorm: 掩码形状 %s 无法广播到 %s"
                               % (tuple(m.shape), tuple(x.shape)))
    return keep


def kl_renorm(all_logits, selected_mask=None, entity_mask=None,
              unit_type_entity_mask=None, outlier_remove=False):
    """在共同支撑集上**重归一化**后计算 KL（Kimi-03 的方案 2）。

    与 legacy 的区别只有一步：先把两侧 log-prob 在支撑集上重新归一化，
    再算 Σ p_t'·(log p_t' − log p_s')。这样：
      · 结果恒 ≥ 0（KL 的基本性质）；
      · 两侧概率质量和都为 1，不再出现"质量和 < 1"的怪象；
      · 空支撑集显式定义为 0，不产生 nan/inf。
    """
    [student_logits, teacher_logits] = all_logits
    s_lp = F.log_softmax(student_logits, dim=-1)
    t_lp = F.log_softmax(teacher_logits, dim=-1)

    # -1e9 哨兵 = 被屏蔽；结构化掩码（selected/entity/unit_type）同样是"不可选"
    keep = (t_lp > -1e8) & (s_lp > -1e8)
    if keep.dim() == 1:
        keep = keep.unsqueeze(0)
    keep = keep & _merge_keep(t_lp, [selected_mask, entity_mask, unit_type_entity_mask])

    NEG = -1e9
    t_k = t_lp.masked_fill(~keep, NEG)
    s_k = s_lp.masked_fill(~keep, NEG)

    t_lse = torch.logsumexp(t_k, dim=-1, keepdim=True)
    s_lse = torch.logsumexp(s_k, dim=-1, keepdim=True)
    has = keep.any(dim=-1, keepdim=True)

    t_r = t_k - t_lse
    s_r = s_k - s_lse
    x = torch.exp(t_r) * (t_r - s_r)
    x = torch.where(keep & has, x, torch.zeros_like(x))

    del all_logits, student_logits, teacher_logits, s_lp, t_lp, keep, t_k, s_k
    del t_lse, s_lse, has, t_r, s_r
    del selected_mask, entity_mask, unit_type_entity_mask
    return x


def kl(all_logits, selected_mask=None, entity_mask=None, 
       unit_type_entity_mask=None, outlier_remove=False):
    if KL_MODE == "renorm":
        return kl_renorm(all_logits, selected_mask, entity_mask,
                         unit_type_entity_mask, outlier_remove)

    [student_logits, teacher_logits] = all_logits
    s_logprobs = F.log_softmax(student_logits, dim=-1)
    t_logprobs = F.log_softmax(teacher_logits, dim=-1)
    teacher_probs = torch.exp(t_logprobs)  # more stable than softmax(teacher_logits)
    x = t_logprobs - s_logprobs

    # FIX(第13轮 缺陷⑤): 只在"共同支撑集"上算 KL。
    #
    # 问题：target 与 teacher 的被屏蔽位置**可能不一致**。
    #   - target 走 `rl_unroll -> mimic_forward`，且 `is_rl_training=True` 时
    #     action_type head 会把**本步所选 action** 位置也设为可用（见 action_type_head 的 mask 逻辑）；
    #   - teacher 走 SL 模型的 `forward`，没有这一步。
    #   于是同一个位置可能一边是 -1e9、另一边是正常 logit。
    #
    #   ⚠️ 这个错误是**非对称**的（第 14 轮 _audit_r14_fixes.py [G] 实测）：
    #     - **target 被 mask、teacher 正常**：x = t_lp - (-1e9) ≈ +1e9，
    #       而 teacher_probs = exp(t_lp) 是**正常概率**，乘积就是 1e8 量级 → **这才是爆炸源**；
    #     - teacher 被 mask、target 正常：teacher_probs = exp(-1e9) = 0，
    #       伪贡献被概率权重吃掉 → 本来就不会爆（实测 0.802645，正常）。
    #   所以不能只判一侧：teacher 侧虽然不爆，但那些位置的 KL 语义上也不该参与。
    #   实测后果：`all_kl_loss_action_type = 1.08e9`、loss 被拉到 1.1e8，
    #   并让 remove_outlier 报 35072 个 |x| > 1e8 的离群值。
    #
    # 修法：任一边 log_prob < -1e8 就视为"被屏蔽"，该位置不参与 KL。
    #
    # ⚠️ 第 65 轮更正（Kimi-03）：这里原来写的是「这不改变 KL 的数学语义」——**这句话是错的**。
    #   把被屏蔽位置**丢弃**、又不重归一化，得到的是"共同支撑集上的部分和"，
    #   不是 KL(teacher‖student)：被丢掉的那部分概率质量没有任何交代，
    #   所以它可以为负（历史上出现过负值），概率质量和也 < 1。
    #   要真正的 KL，请用 `kl_renorm`（`MAS_KL_MODE=renorm`）。
    #   本函数从此只作为"masked distillation surrogate（截断部分和）"保留，
    #   为了历史数字可复现而保持默认。
    _valid = (t_logprobs > -1e8) & (s_logprobs > -1e8)
    x = x * _valid.to(x.dtype)
    del _valid

    # if len(x.shape) == 3:
    #     print('x[0, 1, 44]', x[0, 1, 44])
    #     print('t_logprobs[0, 1, 44]', t_logprobs[0, 1, 44])
    #     print('s_logprobs[0, 1, 44]', s_logprobs[0, 1, 44])
    #     print('student_logits[0, 1, 44]', student_logits[0, 1, 44])
    #     print('teacher_logits[0, 1, 44]', teacher_logits[0, 1, 44])

    #     print('x[2, 1, 40]', x[2, 1, 40])

    # print('kl x', x)
    # print('x.shape', x.shape)

    if selected_mask is not None:
        x = x * selected_mask.unsqueeze(-1) 
    if entity_mask is not None:
        x = x * entity_mask
    if unit_type_entity_mask is not None:
        x = x * unit_type_entity_mask

    x = remove_outlier(x, outlier_remove)
    x = teacher_probs * x

    del all_logits, student_logits, teacher_logits, s_logprobs, t_logprobs, teacher_probs
    del selected_mask, entity_mask, unit_type_entity_mask

    return x


# [RHO PROBE 12-04] 只读统计：clamp前rho分布 + 被clamp比例。不改变返回值/梯度。
_RHO_PROBE = os.environ.get("MAS_RHO_PROBE", "0") == "1"
_RHO_PROBE_N = [0]
_RHO_PROBE_EVERY = int(os.environ.get("MAS_RHO_PROBE_EVERY", "50") or 50)

def compute_cliped_importance_weights(target_log_prob, behavior_log_prob):
    _raw = torch.exp(target_log_prob - behavior_log_prob)
    if _RHO_PROBE:
        _RHO_PROBE_N[0] += 1
        if _RHO_PROBE_N[0] % _RHO_PROBE_EVERY == 0:
            with torch.no_grad():
                _f = _raw.detach().float().flatten()
                _n = _f.numel()
                _q = torch.quantile(_f, torch.tensor([0.1, 0.5, 0.9], device=_f.device))
                print("[RHO] call=%d n=%d mean=%.4f p10=%.4f p50=%.4f p90=%.4f "
                      "clamp1=%.1f%% lt0.1=%.1f%% lt0.5=%.1f%%" % (
                          _RHO_PROBE_N[0], _n, _f.mean().item(),
                          _q[0].item(), _q[1].item(), _q[2].item(),
                          100.0 * (_f >= 1.0).float().mean().item(),
                          100.0 * (_f < 0.1).float().mean().item(),
                          100.0 * (_f < 0.5).float().mean().item()), flush=True)
    return torch.clamp(_raw, max=1.)


def remove_outlier(x, remove=False):
    outlier_mask = (torch.abs(x) > 1e8)
    if remove:
        x = x * ~outlier_mask
    else:
        if outlier_mask.any() > 0:
            index = outlier_mask.nonzero(as_tuple=True)
            # FIX(第8轮 T9): 原代码这里是 `print(stop)` —— stop 从未定义，
            # 属于遗留的调试语句。后果不是"少打一行日志"，而是：
            #   只要出现 |x| > 1e8 的离群值，就抛 NameError，**直接打断整个 loss_function**。
            # 调用链：loss_function -> human_policy_kl_loss -> get_kl_or_entropy -> RA.kl
            #         -> remove_outlier(remove=False) -> 这里
            # 也就是说 mini-AS 的 KL 蒸馏分支在出现离群值时 100% 不可用。
            # 改为打印可观测的计数（不打全量 index，避免刷屏）。
            print("[remove_outlier] 发现 %d 个 |x| > 1e8 的离群值（未剔除）"
                  % int(outlier_mask.sum()))
            del index

    del outlier_mask

    return x


def log_prob(logits, actions, mask_used, max_selected, show=False, outlier_remove=False):
    """Returns the log probability of taking an action given the logits."""
    [selected_mask, entity_mask, unit_type_entity_mask] = mask_used

    # print('logits.shape', logits.shape) if show else None
    # print('logits[0][0]', logits[0][0]) if show else None
    # print('logits[0][1]', logits[0][1]) if show else None

    # print('actions.shape', actions.shape) if show else None
    # print('actions[0][0]', actions[0][0]) if show else None
    # print('actions[0][1]', actions[0][1]) if show else None

    if unit_type_entity_mask is not None:
        unit_type_entity_mask = unit_type_entity_mask.reshape(-1, unit_type_entity_mask.shape[-1])
        # print('unit_type_entity_mask[0]', unit_type_entity_mask[0]) if show else None
        # print('unit_type_entity_mask.shape', unit_type_entity_mask.shape) if show else None

    if entity_mask is not None:
        entity_mask = entity_mask.reshape(-1, entity_mask.shape[-1])
        # print('entity_mask[0]', entity_mask[0]) if show else None
        # print('entity_mask.shape', entity_mask.shape) if show else None

    if len(logits.shape) == 3:
        select_size = logits.shape[1]
        logits = logits.view(-1, logits.shape[-1])

        if select_size > 1:
            unit_type_entity_mask = unit_type_entity_mask.unsqueeze(1).repeat(1, select_size, 1)
            entity_mask = entity_mask.unsqueeze(1).repeat(1, select_size, 1)
            unit_type_entity_mask = unit_type_entity_mask.view(-1, unit_type_entity_mask.shape[-1])
            entity_mask = entity_mask.view(-1, entity_mask.shape[-1])
            entity_mask = entity_mask * unit_type_entity_mask

            # print('entity_mask[0]', entity_mask[0]) if show else None
            # print('entity_mask.shape', entity_mask.shape) if show else None

    if len(actions.shape) == 3:
        actions = actions.view(-1, actions.shape[-1])

    del unit_type_entity_mask

    def cross_entropy_mask_class(pred, soft_targets, mask=None):
        x = F.log_softmax(pred, dim=-1)

        # print('x[12]', x[12]) if show else None
        # print('x[25]', x[25]) if show else None
        # print('x.shape', x.shape) if show else None

        x = - soft_targets * x

        # print('x[12]', x[12]) if show else None
        # print('x[25]', x[25]) if show else None
        # print('x.shape', x.shape) if show else None

        if mask is not None:
            x = x * mask

        # print('mask[0]', mask[0]) if show else None
        # print('mask[1]', mask[1]) if show else None
        # print('mask.shape', mask.shape) if show else None
        # print('x[0]', x[0]) if show else None
        # print('x[1]', x[1]) if show else None
        # print('x.shape', x.shape) if show else None

        # print('x[0]', x[0]) if show else None
        # print('x.shape', x.shape) if show else None        

        x = torch.sum(x, -1)
        # print('x[0]', x[0]) if show else None
        # print('x[1]', x[1]) if show else None
        # print('x.shape', x.shape) if show else None

        del soft_targets, pred

        return x

    # print('logits', logits[0]) if show else None
    # print('logits.shape', logits.shape) if show else None

    # print('actions', actions[0]) if show else None
    # print('actions.shape', actions.shape) if show else None

    # actions: shape [BATCH_SIZE, 1] to [BATCH_SIZE]
    actions = torch.squeeze(actions, dim=-1)
    actions = F.one_hot(actions, num_classes=logits.shape[-1])

    # print('actions[0]', actions[0]) if show else None
    # print('actions[1]', actions[1]) if show else None
    # print('actions.shape', actions.shape) if show else None

    # print('logits[0]', logits[0]) if show else None
    # print('logits[1]', logits[1]) if show else None
    # print('logits.shape', logits.shape) if show else None

    loss_result = cross_entropy_mask_class(logits, actions, entity_mask)

    del logits, actions, entity_mask

    if selected_mask is not None:
        selected_mask = selected_mask.view(-1, selected_mask.shape[-1])

        selected_mask_index = torch.sum(selected_mask.float(), dim=-1)
        # print('selected_mask_index', selected_mask_index) if show else None

        select_index = selected_mask_index > 2

        if len(loss_result.shape) == 1:
            loss_result = loss_result.view(-1, max_selected)

            #print(stop) if show else None

        # print('loss_result[0]', loss_result[0]) if show else None
        # print('loss_result.shape', loss_result.shape) if show else None    
        loss_result = loss_result * selected_mask

        # print('selected_mask[0]', selected_mask[0]) if show else None
        # print('selected_mask.shape', selected_mask.shape) if show else None

        # loss_result_2 = loss_result[select_index]
        # if len(loss_result_2):
        #     print('loss_result_2', torch.sum(loss_result_2, dim=-1)) if show else None

        loss_result = remove_outlier(loss_result, outlier_remove)
        loss_result = torch.sum(loss_result, dim=-1)

        # print('loss_result', loss_result) if show else None

        del selected_mask

    loss_result = -loss_result

    # print('loss_result', loss_result[0]) if show else None
    # print('loss_result.shape', loss_result.shape) if show else None

    return loss_result


def test(debug=True):

    test_td_lamda_loss = True
    test_upgo_return = True
    test_vtrace_advantage = True

    if test_td_lamda_loss:
        batch_size = 2
        seq_len = 4

        device = 'cpu'

        is_final = [[0, 0], [0, 1], [1, 0], [0, 0]]
        baselines = [[-0.5, 0.90], [-0.7, 0.95], [-0.95, 0.5], [0.5, 0.6]]
        rewards = [[0, 0], [0, 1], [-1, 0], [0, 0]]

        baselines = torch.tensor(baselines, dtype=torch.float, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)

        discounts = ~np.array(is_final[:-1], dtype=np.bool_)  # don't forget dtype=np.bool_!, or '~' ouput -1 instead of 1
        discounts = torch.tensor(discounts, dtype=torch.float, device=device)

        print("discounts:", discounts) if debug else None

        boostrapvales = baselines[1:]
        rewards_short = rewards[:-1]

        if 1:
            # The baseline is then updated using TDLambda, with relative weighting 10.0 and lambda 0.8.
            returns = lambda_returns(boostrapvales, rewards_short, discounts, lambdas=0.8)

            # returns = stop_gradient(returns)
            returns = returns.detach()
            print("returns:", returns) if debug else None

            result = returns - baselines[:-1]
            print("result:", result) if debug else None

            # change to pytorch version
            td_lambda_loss = 0.5 * torch.mean(torch.square(result))
            print('td_lambda_loss', td_lambda_loss)

        if 2:
            lambdas = 0.8

            returns = torch.empty_like(rewards_short)

            returns[-1, :] = rewards_short[-1, :] + discounts[-1, :] * boostrapvales[-1, :]
            for t in reversed(range(rewards_short.shape[0] - 1)):
                returns[t, :] = rewards_short[t, :] + discounts[t, :] * (lambdas * returns[t + 1, :] +
                                                                         (1 - lambdas) * boostrapvales[t, :])
            print("returns:", returns) if debug else None

            result = returns.detach() - baselines[:-1]
            print("result:", result) if debug else None

            td_lambda_loss_2 = 0.5 * torch.pow(result, 2).mean()
            print('td_lambda_loss_2', td_lambda_loss_2)

    if test_upgo_return:
        batch_size = 2
        seq_len = 4

        device = 'cpu'

        is_final = [[0, 0], [0, 1], [1, 0], [0, 0]]
        baselines = [[-0.5, 0.90], [-0.7, 0.95], [-0.95, 0.5], [0.5, 0.6]]
        rewards = [[0, 0], [0, 1], [-1, 0], [0, 0]]

        baselines = torch.tensor(baselines, dtype=torch.float, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)

        discounts = ~np.array(is_final[:-1], dtype=np.bool_)  # note the discount is not the similar indicies as in lamda returns
        discounts = torch.tensor(discounts, dtype=torch.float, device=device)

        rewards_short = rewards[:-1]

        if 1:
            values = baselines[:-1]
            bootstrap = baselines[-1]

            returns = upgo_returns(values, rewards_short, discounts, bootstrap)

            returns = returns.detach()
            print("upgo returns:", returns) if debug else None

            result = returns - values
            print("upgo result:", result) if debug else None

        if 2:
            pass

    if test_vtrace_advantage:
        batch_size = 2
        seq_len = 4

        device = 'cpu'

        is_final = [[0, 0], [0, 1], [1, 0], [0, 0]]
        baselines = [[-0.5, 0.90], [-0.7, 0.95], [-0.95, 0.5], [0.5, 0.6]]
        rewards = [[0, 0], [0, 1], [-1, 0], [0, 0]]

        baselines = torch.tensor(baselines, dtype=torch.float, device=device)
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)

        discounts = ~np.array(is_final[:-1], dtype=np.bool_)  # note the discount is not the similar indicies as in lamda returns
        discounts = torch.tensor(discounts, dtype=torch.float, device=device)

        rewards_short = rewards[:-1]
        values = baselines[:-1]
        bootstrap = baselines[-1]

        if 1:
            clipped_rhos = [[0.95, 0.99], [0.976, 1], [0.90, 0.74]]
            clipped_rhos = torch.tensor(clipped_rhos, dtype=torch.float, device=device)

            weighted_advantage = vtrace_advantages(clipped_rhos, rewards_short, discounts, values, bootstrap)[1]

            print('weighted_advantage_1', weighted_advantage) if debug else None
            print('weighted_advantage_1.shape', weighted_advantage.shape) if debug else None

        if 2:
            clipped_rhos = [[0.95, 0.99], [0.976, 1], [0.90, 0.74]]
            clipped_rhos = torch.tensor(clipped_rhos, dtype=torch.float, device=device)

            weighted_advantage = simple_vtrace_advantages(clipped_rhos, rewards_short, discounts, values, bootstrap)[1]

            print('weighted_advantage_2', weighted_advantage) if debug else None
            print('weighted_advantage_2.shape', weighted_advantage.shape) if debug else None            
