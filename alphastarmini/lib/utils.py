#!/usr/bin/env python
# -*- coding: utf-8 -*-

" Some useful lib functions "

import os

from time import time

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from pysc2.lib.features import FeatureUnit
from pysc2.lib import actions
from pysc2.lib.buffs import Buffs
from pysc2.lib.units import Neutral, Protoss, Terran, Zerg

from alphastarmini.lib.hyper_parameters import Arch_Hyper_Parameters as AHP
from alphastarmini.lib.hyper_parameters import StarCraft_Hyper_Parameters as SCHP
from alphastarmini.lib.hyper_parameters import Scalar_Feature_Size as SFS
from alphastarmini.lib.hyper_parameters import AlphaStar_Agent_Interface_Format_Params as AAIFP
from alphastarmini.lib.hyper_parameters import ConstSize

from alphastarmini.third import action_dict as AD

import param as P

__author__ = "Ruo-Ze Liu"

debug = False
speed = True


def unit_tpye_to_unit_type_index(unit_type):
    ''' 
    transform unique unit type in SC2 to unit index in one hot represent in mAS.
    '''
    unit_type_index = get_unit_tpye_index_fast(unit_type)
    del unit_type

    return unit_type_index


def get_unit_tpye_name_and_race(unit_type):
    for race in (Neutral, Protoss, Terran, Zerg):
        try:
            return race(unit_type), race
        except ValueError:
            pass  # Wrong race.


n = [item.value for item in Neutral]
p = [item.value for item in Protoss]
t = [item.value for item in Terran]
z = [item.value for item in Zerg]

all_list = n + p + t + z
all_dict = dict(zip(all_list, range(0, len(all_list))))
all_dict_inv = {v: k for k, v in all_dict.items()}

buff = [item.value for item in Buffs]
buff_list = buff
all_buff = dict(zip(buff_list, range(0, len(buff_list))))
all_buff_inv = {v: k for k, v in all_buff.items()}


def get_unit_tpye_index_fast(item):
    return all_dict[item]


def get_unit_tpye_from_index(index):
    return all_dict_inv[index]


def get_buff_index_fast(item):
    return all_buff.get(item, 0)


def get_buff_from_index(index):
    return all_buff_inv[index]


# we modify the DI-Star original file to the one we can use
SELECTED_UNITS_TYPES_MASK = torch.zeros(ConstSize.Actions_Size, ConstSize.All_Units_Size)
TARGET_UNITS_TYPES_MASK = torch.zeros(ConstSize.Actions_Size, ConstSize.All_Units_Size)

for i in range(ConstSize.Actions_Size):
    action_stat = AD.ACTIONS_STAT.get(i, None)
    if action_stat is not None:
        print('i', i, 'action_name', action_stat['action_name']) if debug else None

        type_set = set(action_stat['selected_type'])
        print('selected_type type_set', type_set) if debug else None

        reorder_type_list = [unit_tpye_to_unit_type_index(j) for j in type_set]
        print('reorder_type_list', reorder_type_list) if debug else None

        SELECTED_UNITS_TYPES_MASK[i, reorder_type_list] = 1

        type_set = set(action_stat['target_type'])
        print('target_type type_set', type_set) if debug else None

        reorder_type_list = [unit_tpye_to_unit_type_index(j) for j in type_set]
        print('reorder_type_list', reorder_type_list) if debug else None

        TARGET_UNITS_TYPES_MASK[i, reorder_type_list] = 1

        del type_set, reorder_type_list


def unpackbits_for_largenumber(x, num_bits):
    if np.issubdtype(x.dtype, np.floating):
        raise ValueError("numpy data type needs to be int-like")
    xshape = list(x.shape)
    x = x.reshape([-1, 1])
    mask = 2**np.arange(num_bits, dtype=x.dtype).reshape([1, num_bits])
    return (x & mask).astype(bool).astype(int).reshape(xshape + [num_bits])


def calculate_unit_counts_bow(obs):
    unit_counts = obs["unit_counts"] 
    print('unit_counts:', unit_counts) if debug else None

    unit_counts_bow = torch.zeros(1, SFS.unit_counts_bow)
    for u_c in unit_counts:
        unit_type = u_c[0]
        unit_count = u_c[1]
        print('unit_type', unit_type) if debug else None

        unit_type_index = unit_tpye_to_unit_type_index(unit_type)
        print('unit_type_index', unit_type_index) if debug else None

        if unit_type_index >= SFS.unit_counts_bow:
            unit_type_index = 0

        unit_counts_bow[0, unit_type_index] = unit_count

        del unit_type_index, unit_count

    del unit_counts

    return unit_counts_bow


def calculate_unit_buildings_numpy(obs):
    unit_counts = obs["unit_counts"] 
    print('unit_counts:', unit_counts) if debug else None

    unit_buildings = np.zeros([1, SFS.unit_counts_bow])
    for u_c in unit_counts:
        unit_type = u_c[0]
        unit_count = u_c[1]

        unit_type_index = unit_tpye_to_unit_type_index(unit_type)
        print('unit_type_index', unit_type_index) if debug else None

        if unit_type_index >= SFS.unit_counts_bow:
            unit_type_index = 0

        if unit_count >= 1:
            unit_buildings[0, unit_type_index] = 1

        del unit_type_index, unit_count

    del unit_counts

    return unit_buildings


def calculate_unit_counts_bow_numpy(obs):
    unit_counts = obs["unit_counts"] 
    print('unit_counts:', unit_counts) if debug else None

    unit_counts_bow = np.zeros([1, SFS.unit_counts_bow])
    for u_c in unit_counts:
        unit_type = u_c[0]
        unit_count = u_c[1]
        print('unit_type', unit_type) if debug else None

        unit_type_index = unit_tpye_to_unit_type_index(unit_type)
        print('unit_type_index', unit_type_index) if debug else None

        if unit_type_index >= SFS.unit_counts_bow:
            unit_type_index = 0

        unit_counts_bow[0, unit_type_index] = unit_count

        del unit_type_index, unit_count

    del unit_counts

    return unit_counts_bow


# the probe, drone, and SCV are not counted in build order
# the pylon, drone, and supplypot are not counted in build order
# [MAS_BO_INCLUDE_WORKERS] 12-01 新增开关：=1 时保留农民(Probe84)/水晶(Pylon60)等，
#   BO 里包含经济事件（真实建造顺序 Probe->Pylon->Gateway...）。默认 0 保持 mAS 原设计。
#   用途：Z 伪奖励实验对比"含/不含经济事件"的 build order 信号。
MAS_BO_INCLUDE_WORKERS = os.environ.get("MAS_BO_INCLUDE_WORKERS", "0") == "1"
outer_type_list = [84, 104, 45, 60, 106, 19] 
outer_type_index_list = [unit_tpye_to_unit_type_index(i) for i in outer_type_list]


# [MAS_BO_TAG_DEDUP] 12-01: tag 历史累积去重版 BO。
# 用 raw_units 的 tag 判断是否新单位，同一 tag 再次出现(采气进出气矿)不计为新事件。
# ever_seen_tags 由调用方在 episode 开始时重置为空 set。
def calculate_build_order_by_tag(previous_bo, ever_seen_tags, obs, next_obs):
    from pysc2.lib.features import FeatureUnit as FU
    def _my_units(o):
        raw = o["raw_units"] if isinstance(o, dict) else o.raw_units
        my = raw[raw[:, FU.alliance] == 1]
        return [(int(t), int(ut)) for t, ut in zip(my[:, FU.tag], my[:, FU.unit_type])]
    cur = _my_units(next_obs)
    bo = list(previous_bo)
    for tag, ut in cur:
        if tag not in ever_seen_tags:
            bo.append(ut)
    for tag, ut in cur:
        ever_seen_tags.add(tag)
    return bo

def calculate_build_order(previous_bo, obs, next_obs):
    # calculate the build order
    ucb = calculate_unit_counts_bow(obs)
    print("ucb:", ucb) if debug else None

    next_ucb = calculate_unit_counts_bow(next_obs)
    print("next_ucb:", next_ucb) if debug else None

    diff = next_ucb - ucb
    del next_ucb, ucb, obs, next_obs
    print("diff:", diff) if debug else None

    # remove types that should not be considered
    # [MAS_BO_INCLUDE_WORKERS] =1 时跳过过滤，农民/水晶进入 BO
    if not MAS_BO_INCLUDE_WORKERS:
        diff[0, outer_type_index_list] = 0

    diff_count = torch.sum(diff).item()
    print("diff between unit_counts_bow", diff_count) if debug else None

    index_list = []
    if diff_count >= 1.0:
        index = torch.nonzero(diff, as_tuple=True)[-1]
        print("index:", index) if debug else None

        index_list = index.detach().cpu().numpy().tolist()
        del index

    bo = previous_bo + index_list

    del diff_count, diff, previous_bo, index_list

    return bo


def get_batch_unit_type_mask(action_types, obs_list):
    # inpsired by the DI-Star project

    unit_type_mask_list = []
    for idx, action in enumerate(action_types):
        action = action.item()
        print('action', action) if debug else None
        info_1 = {"selected_units": False, "avail_unit_type_id": []} 
        if action in AD.GENERAL_ACTION_INFO_MASK:
            info_1 = AD.GENERAL_ACTION_INFO_MASK[action]
            print('info_1', info_1) if debug else None
        info_2 = {"selected_type": []}
        if action in AD.ACTIONS_STAT:
            info_2 = AD.ACTIONS_STAT[action]
            print('info_2', info_2) if debug else None

        unit_type_mask = np.zeros([1, AHP.max_entities])
        if info_1["selected_units"]:
            set_1 = set(info_1["avail_unit_type_id"])
            set_2 = set(info_2["selected_type"])
            del info_1, info_2
            set_all = set.union(set_1, set_2)
            del set_1, set_2
            print('set all', set_all) if debug else None

            # 【第 19 轮更正：这里原本写的"第 6 个阻断缺陷"是我的误判，已撤回】
            #
            # 第 17 轮我只有 `obs_list[idx]["raw_units"]` 这一种写法，据此**推断**
            # "pysc2 的 Observation 是 namedtuple，字符串索引必崩，所以真实训练路径跑不起来"。
            # 第 19 轮用真实 SC2 env 实测（`_test_r19_worker_obs.py` [B]）：
            #     obs 类型 = **NamedDict**（dict 子类），`obs["raw_units"]` 完全可用
            #     -> `step_from_state(state, mem, obs=真实obs)` 本来就跑得通（[A] PASS）
            # **原代码没有这个缺陷，我的推断错了。**
            #
            # 保留下面的兼容分支纯属**防御性**：让"传普通对象（只有属性、不是 dict 子类）"
            # 的用法也能工作（自测脚本里常见）。对真实路径零影响，等价于原写法。
            _obs = obs_list[idx]
            _raw = _obs["raw_units"] if isinstance(_obs, dict) else _obs.raw_units
            raw_units_types = _raw[:, FeatureUnit.unit_type]
            for i, t in enumerate(raw_units_types):
                if t in set_all and i < AHP.max_entities:
                    unit_type_mask[0, i] = 1
            del raw_units_types
        unit_type_mask_list.append(unit_type_mask)

    unit_type_masks = np.concatenate(unit_type_mask_list, axis=0)
    del unit_type_mask_list
    return unit_type_masks


def calculate_build_order_numpy(previous_bo, obs, next_obs):
    previous_bo = calculate_build_order(previous_bo, obs, next_obs)

    return previous_bo


def load_latest_model(model_type, path):
    models = list(filter(lambda x: model_type in x, os.listdir(path)))
    if len(models) == 0:
        print("No models are found!")
        return None

    models.sort()    
    model_path = os.path.join(path, models[-1])
    print("load model from {}".format(model_path))

    model = torch.load(model_path, map_location=torch.device(device))

    return model


def load_the_model(model_path):
    # we use new ways
    model = torch.load(model_path)
    return model


def validate_lr(x):
    """学习率合法性校验：必须落在 (0, 1]。

    2026-11-19：把单位写错（例如把 1e-6 写成 1e3）不会报错，只会静默训成垃圾。
    这里在模块加载时就拒绝，错误信息带上实际值。
    """
    v = float(x)
    if not (0.0 < v <= 1.0):
        raise ValueError("学习率 %r 不合理（应在 (0, 1] 之间）" % v)
    return v


def is_bad_norm(x):
    """True 表示 grad_norm 非有限（NaN 或 ±Inf）。

    2026-11-19：从 learner 里抽出来，便于离线单测。
    NaN 的判定必须用 `x != x`（不能写 `x == float("nan")`）。
    """
    try:
        _x = float(x)
    except Exception:
        return True  # None / 非数值：当作坏值，宁可跳过这一步
    return (_x != _x) or _x in (float("inf"), float("-inf"))


def initial_model_state_dict(model_type, path, model, device):
    # ---- 第 76 轮（GLM，#21）：允许显式指定 checkpoint（E0 胜率评测需要）----
    # 原来只能取"字典序最大"的一个（models.sort() 后取 [-1]），
    # 无法评测某个特定版本 —— 而胜率曲线恰恰是"对每个版本各评一次"。
    # EVAL_MODEL 指向具体 .pth 时忽略 path/model_type。
    # ---- 第 84 轮（DS，#47）：RL 必须能**明确指定**从哪个 SL 权重初始化 ----
    # 为什么必须修：原实现 `models.sort()[-1]` 取字典序最大，实测会选到
    #   `sl_26-11-04_15-28-45_ep01.pth` —— 那正是第 83 轮"微调失败后从零训 1 轮"的坏模型
    #   （DS12 83.9：19 局 1 胜 6 负、army 18.2）。
    # 更糟的是我们的冠军 `BEST_SL_v82_soup_prior3.pth` 是大写 `SL`，
    #   `"sl" in "BEST_SL_..."` == False，**永远不会被选中**。
    # 这类"静默选错权重"比崩溃更危险：不报错、曲线照样出来，但一切都没有意义。
    # 现在：MAS_RL_INIT_MODEL 显式指定（RL 用），EVAL_MODEL 保留（评测用）。
    _explicit = (os.environ.get("MAS_RL_INIT_MODEL", "").strip()
                 or os.environ.get("EVAL_MODEL", "").strip())
    if _explicit:
        _sd = torch.load(_explicit, map_location=device)
        # 2026-11-19：加载前先查非有限值。
        # 起因：用一份全 NaN 的权重做守卫测试，训练不会在加载时报错，而是 4 个 actor 先后
        # 在 forward 里崩掉，报的是 IndexError/CUDA 错误，看不出根因。
        # 这里提前拒绝，错误信息直指文件与张量名。
        _bad = []
        for _k, _v in _sd.items():
            if not hasattr(_v, "is_floating_point") or not _v.is_floating_point():
                continue
            try:
                if not bool(torch.isfinite(_v).all()):
                    _bad.append(_k)
                    if len(_bad) >= 3:
                        break
            except Exception:
                continue
        if _bad:
            raise RuntimeError(
                "[init] 权重含 NaN/Inf（%s），拒绝加载：%s%s"
                % (_explicit, ", ".join(_bad), " ..." if len(_bad) >= 3 else ""))
        _incompat = model.load_state_dict(_sd, strict=False)
        # 打印"加载证据"：文件名 + 参数数 + 权重的 L2 范数。
        # 范数能把"真的加载了"和"随机初始化"区分开（随机初始化的范数量级不同）。
        try:
            _n = sum(v.numel() for v in _sd.values())
            _norm = float(sum(float(v.float().norm(2) ** 2)
                              for v in _sd.values() if v.is_floating_point()) ** 0.5)
        except Exception:
            _n, _norm = -1, -1.0
        print("[init] 显式加载 SL 权重: %s" % _explicit, flush=True)
        print("[init] 参数量=%d  权重L2范数=%.3f  missing=%d  unexpected=%d"
              % (_n, _norm, len(getattr(_incompat, "missing_keys", []) or []),
                 len(getattr(_incompat, "unexpected_keys", []) or [])), flush=True)
        return model

    models = list(filter(lambda x: model_type in x, os.listdir(path)))
    if len(models) == 0:
        print("No models are found!")
        return None

    models.sort()
    model_path = os.path.join(path, models[-1])
    # 第 84 轮（DS，#47）：未显式指定时必须**大声说出来**选了什么。
    # 旧实现只打一行 "load model from ..."，在几千行日志里等于静默。
    print("[init] ⚠️ 未设 MAS_RL_INIT_MODEL，回落到字典序最大的 %r" % model_path, flush=True)
    print("[init] ⚠️ 这**不一定**是你要的模型；RL 训练务必显式指定 SL 权重", flush=True)

    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)

    return model


def show_map_data_test(obs, map_width=128, show_original=True, show_resacel=True):
    use_small_map = False
    small_map_width = 32

    resize_type = np.uint8
    save_type = np.float16

    # note, in pysc2-1.2, obs["feature_minimap"]["height_map"] can be shown straight,
    # however, in pysc-3.0, that can not be show straight, must be transformed to numpy arrary firstly;
    height_map = np.array(obs["feature_minimap"]["height_map"])
    if show_original:
        imgplot = plt.imshow(height_map)
        plt.show()

    visibility_map = np.array(obs["feature_minimap"]["visibility_map"])
    if show_original:
        imgplot = plt.imshow(visibility_map)
        plt.show()

    creep = np.array(obs["feature_minimap"]["creep"])
    if show_original:
        imgplot = plt.imshow(creep)
        plt.show()

    player_relative = np.array(obs["feature_minimap"]["player_relative"])
    if show_original:
        imgplot = plt.imshow(player_relative)
        plt.show()

    # the below three maps are all zero, this may due to we connnect to a 3.16.1 version SC2,
    # may be different when we connect to 4.10 version SC2.
    alerts = np.array(obs["feature_minimap"]["alerts"])
    if show_original:
        imgplot = plt.imshow(alerts)
        plt.show()

    pathable = np.array(obs["feature_minimap"]["pathable"])
    if show_original:
        imgplot = plt.imshow(pathable)
        plt.show()

    buildable = np.array(obs["feature_minimap"]["buildable"])
    if show_original:
        imgplot = plt.imshow(buildable)
        plt.show()

    return None


def show_numpy_image(numpy_image):
    """
    """
    imgplot = plt.imshow(numpy_image)
    plt.show()
    return None


def np_one_hot(targets, nb_classes):
    """This is for numpy array
    https://stackoverflow.com/questions/38592324/one-hot-encoding-using-numpy
    """

    print('nb_classes', nb_classes) if debug else None
    print('targets', targets) if debug else None

    res = np.eye(nb_classes)[np.array(targets).reshape(-1)]

    return res.reshape(list(targets.shape) + [nb_classes])


def np_one_hot_fast(targets, nb_classes):
    """

    """

    print('nb_classes', nb_classes) if debug else None
    print('targets', targets) if debug else None

    res = np.eye(nb_classes)[np.array(targets).reshape(-1)]

    return res.reshape(list(targets.shape) + [nb_classes])


_ONE_HOT_EYE_CACHE = {}


def tensor_one_hot(labels, num_classes):
    """Embedding labels to one-hot form.

    Args:
      labels: (LongTensor) class labels, sized [N,].
      num_classes: (int) number of classes.

    Returns:
      (tensor) encoded labels, sized [N, #classes].

    Note: torch.eye(num_classes) 原先每次调用都会新建一遍，而这个函数在自回归解码的
    12 步循环里被反复调用（实测每次前向 28 次 aten::eye，合计约 3.7 ms，占单步推理
    耗时 13%）。单位矩阵只跟 (num_classes, device) 有关，缓存即可，语义不变。
    """
    device = labels.device if hasattr(labels, "device") else None
    key = (num_classes, device)
    y = _ONE_HOT_EYE_CACHE.get(key)
    if y is None:
        # 只为小规模类别表做缓存，避免个别超大 num_classes 吃掉显存
        y = torch.eye(num_classes, device=device)
        if num_classes <= 8192:
            _ONE_HOT_EYE_CACHE[key] = y
    return y[labels]


def to_one_hot(y, n_dims=None):
    """ Take integer y (tensor or variable) with n dims and convert it to 1-hot representation with n+1 dims. """
    print('y', y) if debug else None
    cuda_check = y.is_cuda
    print('cuda_check', cuda_check) if debug else None

    if cuda_check:
        get_cuda_device = y.get_device()
        print('get_cuda_device', get_cuda_device) if debug else None

    y_tensor = y.data if isinstance(y, Variable) else y
    print('y_tensor', y_tensor) if debug else None
    y_tensor = y_tensor.type(torch.LongTensor).view(-1, 1)
    print('y_tensor', y_tensor) if debug else None

    n_dims = n_dims if n_dims is not None else int(torch.max(y_tensor)) + 1
    y_one_hot = torch.zeros(y_tensor.size()[0], n_dims).scatter_(1, y_tensor, 1)
    y_one_hot = y_one_hot.view(*y.shape, -1)

    if cuda_check:
        y_one_hot = y_one_hot.to(get_cuda_device)

    return Variable(y_one_hot) if isinstance(y, Variable) else y_one_hot


def action_can_be_queued(action_type):
    """
    test the action_type whether can be queued

    Inputs: action_type, int
    Outputs: true or false
    """
    need_args = actions.RAW_FUNCTIONS[action_type].args
    result = False
    for arg in need_args:
        if arg.name == 'queued':
            result = True
            break
    return result 


def action_can_be_queued_mask(action_types):
    """
    test the action_type whether can be queued

    Inputs: action_types
    Outputs: mask
    """
    mask = torch.zeros_like(action_types).bool()
    action_types = action_types.cpu().detach().numpy()

    for i, action_type in enumerate(action_types):
        action_type_index = action_type.item()
        print('i:', i, 'action_type_index:', action_type_index) if debug else None

        mask[i] = action_can_be_queued(action_type_index)
        del action_type, action_type_index

    del action_types

    return mask


def action_involve_selecting_units(action_type):
    """
    test the action_type whether involve selecting units

    Inputs: action_type
    Outputs: true or false
    """

    need_args = actions.RAW_FUNCTIONS[action_type].args
    result = False
    for arg in need_args:
        if arg.name == 'unit_tags':
            result = True
            break
    return result 


def action_involve_selecting_units_mask(action_types):
    """
    test the action_type whether involve selecting units

    Inputs: batch action_types
    Outputs: mask
    """

    mask = torch.zeros_like(action_types).bool()
    action_types = action_types.cpu().detach().numpy()

    for i, action_type in enumerate(action_types):
        action_type_index = action_type.item()
        print('i:', i, 'action_type_index:', action_type_index) if debug else None

        mask[i] = action_involve_selecting_units(action_type_index)
        del action_type_index, action_type

    del action_types

    return mask


def action_involve_targeting_unit(action_type):
    """
    test the action_type whether involve targeting units

    Inputs: action_type
    Outputs: true or false
    """
    need_args = actions.RAW_FUNCTIONS[action_type].args
    result = False
    for arg in need_args:
        if arg.name == 'target_unit_tag':
            result = True
            break
    return result 


def action_involve_targeting_unit_mask(action_types):
    """
    test the action_type whether involve targeting units

    Inputs: batch action_types
    Outputs: mask
    """

    mask = torch.zeros_like(action_types).bool()
    action_types = action_types.cpu().detach().numpy()

    for i, action_type in enumerate(action_types):
        action_type_index = action_type.item()
        print('i:', i, 'action_type_index:', action_type_index) if debug else None

        mask[i] = action_involve_targeting_unit(action_type_index)
        del action_type_index, action_type

    del action_types

    return mask


def action_involve_targeting_location(action_type):
    """
    test the action_type whether involve targeting location
    Inputs: action_type
    Outputs: true or false
    """
    need_args = actions.RAW_FUNCTIONS[action_type].args
    result = False
    for arg in need_args:
        if arg.name == 'world':
            result = True
            break
    return result 


def action_involve_targeting_location_mask(action_types):
    """
    test the action_type whether involve targeting location

    Inputs: batch action_types
    Outputs: mask
    """

    mask = torch.zeros_like(action_types).bool()
    action_types = action_types.cpu().detach().numpy()

    for i, action_type in enumerate(action_types):
        action_type_index = action_type.item()
        print('i:', i, 'action_type_index:', action_type_index) if debug else None

        mask[i] = action_involve_targeting_location(action_type_index)
        del action_type_index, action_type

    del action_types

    return mask


def action_can_apply_to_entity_types(action_type):
    """
    find the entity_types which the action_type can be applied to

    Inputs: action_type
    Outputs: mask of applied entity_types
    """
    mask = torch.ones(1, SCHP.max_unit_type)

    # note: this can be done when we know which action_type can apply
    # to certain unit_types which need strong prior knowledge, at present
    # I don't find there is such an api in pysc2
    # Thus now we only return a mask means all unit_types accept the action_type

    return mask


def action_can_apply_to_entity_types_mask(action_types):
    """
    find the entity_types which the action_type can be applied to

    Inputs: batch of action_type
    Outputs: mask
    """
    mask_list = []
    action_types = action_types.cpu().detach().numpy()

    for i, action_type in enumerate(action_types):
        action_type_index = action_type.item()
        print('i:', i, 'action_type_index:', action_type_index) if debug else None

        mask = action_can_apply_to_entity_types(action_type_index)
        mask_list.append(mask)
        del mask, action_type_index, action_type

    batch_mask = torch.cat(mask_list, dim=0)
    del mask_list, action_types

    return batch_mask


def action_can_apply_to_selected_mask(action_types):
    """
    find the entity_types which the action_type can be applied to

    # Updated in mAS 1.06
    # By the action_dict from the DI-Star project, we can implement
    # this in a relatively easy way. Thanks for their huge work!


    Inputs: batch of action_type
    Outputs: mask
    """

    # COMPAT(torch 2.x): torch 1.7 允许用 CUDA 张量索引 CPU 张量，torch 2.x 严格禁止
    # ("indices should be either on cpu or on the same device as the indexed tensor")。
    # 索引必须留在 CPU 上，结果再搬回 action_types 的 device。
    mask = SELECTED_UNITS_TYPES_MASK[action_types.squeeze(1).cpu()].to(action_types.device)
    del action_types

    return mask


def action_can_apply_to_targeted_mask(action_types):
    """
    find the entity_types which the action_type can be applied to

    # Updated in mAS 1.06
    # By the action_dict from the DI-Star project, we can implement
    # this in a relatively easy way. Thanks for their huge work!


    Inputs: batch of action_type
    Outputs: mask
    """

    # COMPAT(torch 2.x): 索引必须留在 CPU（torch 1.7 允许跨设备索引，2.x 严格禁止）
    mask = TARGET_UNITS_TYPES_MASK[action_types.squeeze(1).cpu()].to(action_types.device)
    del action_types

    return mask


def action_can_apply_to_entity(action_type):
    """
    find the entity_types which the action_type can be applied to
    TAG: TODO

    Inputs: action_type
    Outputs: the list of applied entity_types
    """
    if action_type % 2 == 0:
        return [0, 2, 4]
    else:
        return [1, 3, 7, 11]


def get_location_mask(mask):
    # mask shape [batch_size, output_map_size x output_map_size]
    mask = mask.reshape(mask.shape[0], SCHP.world_size, SCHP.world_size)

    map_size = (AAIFP.raw_resolution, AAIFP.raw_resolution)

    mask[:, :map_size[1], :map_size[0]] = 1. 
    print('mask[0]', mask[0]) if debug else None 
    print('mask[0].sum()', mask[0].sum()) if debug else None

    mask = mask.reshape(mask.shape[0], -1)

    return mask


def masked_softmax(vector: torch.Tensor,
                   mask: torch.Tensor,
                   dim: int = -1,
                   memory_efficient: bool = False,
                   mask_fill_value: float = -1e32) -> torch.Tensor:
    # from https://github.com/allenai/allennlp/blob/b6cc9d39651273e8ec2a7e334908ffa9de5c2026/allennlp/nn/util.py
    """
    ``torch.nn.functional.softmax(vector)`` does not work if some elements of ``vector`` should be
    masked.  This performs a softmax on just the non-masked portions of ``vector``.  Passing
    ``None`` in for the mask is also acceptable; you'll just get a regular softmax.
    ``vector`` can have an arbitrary number of dimensions; the only requirement is that ``mask`` is
    broadcastable to ``vector's`` shape.  If ``mask`` has fewer dimensions than ``vector``, we will
    unsqueeze on dimension 1 until they match.  If you need a different unsqueezing of your mask,
    do it yourself before passing the mask into this function.
    If ``memory_efficient`` is set to true, we will simply use a very large negative number for those
    masked positions so that the probabilities of those positions would be approximately 0.
    This is not accurate in math, but works for most cases and consumes less memory.
    In the case that the input vector is completely masked and ``memory_efficient`` is false, this function
    returns an array of ``0.0``. This behavior may cause ``NaN`` if this is used as the last layer of
    a model that uses categorical cross-entropy loss. Instead, if ``memory_efficient`` is true, this function
    will treat every element as equal, and do softmax over equal numbers.
    """
    if mask is None:
        result = torch.nn.functional.softmax(vector, dim=dim)
    else:
        mask = mask.float()
        while mask.dim() < vector.dim():
            mask = mask.unsqueeze(1)
        if not memory_efficient:
            # To limit numerical errors from large vector elements outside the mask, we zero these out.
            result = torch.nn.functional.softmax(vector * mask, dim=dim)
            result = result * mask
            result = result / (result.sum(dim=dim, keepdim=True) + 1e-13)
        else:
            masked_vector = vector.masked_fill((1 - mask).byte(), mask_fill_value)
            result = torch.nn.functional.softmax(masked_vector, dim=dim)
    return result


def positional_encoding(max_position, embedding_size, add_batch_dim=False):
    # from https://github.com/metataro/sc2_imitation_learning in spatial_decoder in utils.py
    # has modification
    positions = np.arange(max_position)
    angle_rates = 1 / np.power(10000, (2 * (np.arange(embedding_size) // 2)) / np.float32(embedding_size))
    angle_rads = positions[:, np.newaxis] * angle_rates[np.newaxis, :]

    # note: "A::B" means from A every intervel of B, 0::5 is 0, 5, 10... ]
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    if add_batch_dim:
        # before: [max_position x embedding_size]
        # after: [1 x max_position x embedding_size]
        angle_rads = angle_rads[np.newaxis, ...]

    del positions

    return angle_rads


def test():

    print("This is a test!") if debug else None


if __name__ == '__main__':
    test()
