import os
#!/usr/bin/env python
# -*- coding: utf-8 -*-

" shared adam by MorvanZhou and ikostrikov"

import math

import torch
import torch.optim as optim


class MorvanZhouSharedAdam(optim.Adam):
    '''
    https://github.com/MorvanZhou/pytorch-A3C/blob/master/shared_adam.py
    '''

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8,
                 weight_decay=0):
        super(MorvanZhouSharedAdam, self).__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        # State initialization
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p.data)
                state['exp_avg_sq'] = torch.zeros_like(p.data)

                # share in memory
                state['exp_avg'].share_memory_()
                state['exp_avg_sq'].share_memory_()


class IkostrikovSharedAdam(optim.Adam):
    """
    https://github.com/ikostrikov/pytorch-a3c/blob/master/my_optim.py
    Implements Adam algorithm with shared states.
    """

    def __init__(self,
                 params,
                 lr=1e-3,
                 betas=(0.9, 0.999),
                 eps=1e-8,
                 weight_decay=0):
        super(IkostrikovSharedAdam, self).__init__(params, lr, betas, eps, weight_decay)

        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = torch.zeros(1)
                state['exp_avg'] = p.data.new().resize_as_(p.data).zero_()
                state['exp_avg_sq'] = p.data.new().resize_as_(p.data).zero_()

                del state

    def share_memory(self):
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'].share_memory_()
                state['exp_avg'].share_memory_()
                state['exp_avg_sq'].share_memory_()

                del state

    def step(self, closure=None):
        """Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data
                state = self.state[p]

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                if group['weight_decay'] != 0:
                    grad = grad.add(group['weight_decay'], p.data)

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                denom = exp_avg_sq.sqrt().add_(group['eps'])

                bias_correction1 = 1 - beta1 ** state['step'].item()
                bias_correction2 = 1 - beta2 ** state['step'].item()
                step_size = group['lr'] * math.sqrt(
                    bias_correction2) / bias_correction1

                p.data.addcdiv_(exp_avg, denom, value=-step_size)

                del grad, state, exp_avg, exp_avg_sq, beta1, beta2
                del denom, bias_correction1, bias_correction2, step_size

        return loss


def show_grads(model, shared_model, debug):
    '''
    https://github.com/ikostrikov/pytorch-a3c/blob/master/train.py
    '''
    print('show_grads') if debug else None
    for param, shared_param in zip(model.named_parameters(),
                                   shared_model.named_parameters()):
        name = param[0]
        if "winloss_baseline.cumulatscore_fc" in name:
            print('param name', param[0]) if debug else None
            print('param device', param[1].device) if debug else None
            print('param grad[0]', param[1].grad[0]) if debug else None
            # print('shared_param name', shared_param[0]) if debug else None
            # print('shared_param device', shared_param[1].device) if debug else None
            # print('shared_param grad', shared_param[1].grad) if debug else None  
            # break
        del param, shared_param


def show_datas(model, shared_model, debug):
    '''
    https://github.com/ikostrikov/pytorch-a3c/blob/master/train.py
    '''
    print('show_datas') if debug else None
    for param, shared_param in zip(model.named_parameters(),
                                   shared_model.named_parameters()):
        name = param[0]
        if "winloss_baseline.cumulatscore_fc" in name:
            print('param name', param[0]) if debug else None
            print('param device', param[1].device) if debug else None
            print('param data[0]', param[1].data[0]) if debug else None
            # print('shared_param name', shared_param[0]) if debug else None
            # print('shared_param device', shared_param[1].device) if debug else None
            # print('shared_param data', shared_param[1].data) if debug else None
            # break
        del param, shared_param


_ASSERT_N = [0]


def ensure_shared_grads(model, shared_model, debug):
    '''
    https://github.com/ikostrikov/pytorch-a3c/blob/master/train.py
    '''
    # ---- 2026-11-16 RL 技术债 D4：提前 return 改为逐参数 continue ----
    # 原实现（A3C 经典写法）：一旦发现某个 global 参数已有 .grad 就 `return` 整个函数，
    # 导致该参数之后的**所有**参数都不搬运。配合 num_epochs=2 / count_of_batches=1 的
    # 双循环，第二轮 optimizer.zero_grad() 时机与残留 grad 会让这个分支反复触发，
    # 结果是"模型后半部分参数长期拿不到梯度"。
    # 修法：只跳过"已有梯度"的那一个参数，继续处理其余参数。
    # 注意 `_grad` 与 `grad` 在 torch 1.7 是同一对象（2026-11-16 生产环境实测
    # `p._grad is p.grad == True`），所以这里写入 `_grad` 优化器能正常读到。
    # 2026-12-08 修复（多方审核一致）：
    # 原实现 `if shared_param.grad is not None: continue` 在 torch>=1.0 下必然失效——
    # optimizer.zero_grad() 默认 set_to_none=False，把梯度置成**零张量**而非 None，
    # 于是"已有梯度"恒为真，第 2 步起所有参数都被跳过：
    # 本地梯度 norm≈114.6，共享侧恒为 0，optimizer.step() 只能靠 exp_avg 残余空转。
    # 实测：第 1 次调用跳过 0%，第 2 次起跳过 100%。
    # 新逻辑：每步无条件覆盖；本轮无梯度的参数显式置 None，避免 Adam 吃"零梯度"白走动量。
    for param, shared_param in zip(model.named_parameters(),
                                   shared_model.named_parameters()):
        if param[1].grad is None:
            shared_param[1].grad = None
            continue
        if shared_param[1].grad is None:
            shared_param[1].grad = param[1].grad.detach().to(shared_param[1].device).clone()
        else:
            shared_param[1].grad.copy_(param[1].grad.detach().to(shared_param[1].device))
        del param, shared_param

    # ==== 2026-12-10 梯度到达断言（MAS_GRAD_ASSERT，默认开） ====
    # 背景：2026-12-08 发现 ensure_shared_grads 从第二次调用起跳过全部参数，
    #       导致共享侧梯度恒为 0，训练"照常跑完、日志正常、参数几乎不动"，
    #       连续三个月未被任何日志暴露。本断言把这类静默失败变为当场报错。
    # 成本：每步按名对齐一次（约 750 个参数）+ 每 MAS_GRAD_ASSERT_EVERY 步全量核对范数。
    # 自检：MAS_GRAD_ASSERT_FAULT=1 时故意清零共享侧梯度，用于验证断言确实会触发。
    if os.environ.get("MAS_GRAD_ASSERT", "1") == "1":
        _ASSERT_N[0] += 1
        _every = int(os.environ.get("MAS_GRAD_ASSERT_EVERY", "50") or 50)
        _full = (_ASSERT_N[0] % max(1, _every) == 0)

        if os.environ.get("MAS_GRAD_ASSERT_FAULT", "0") == "1":
            for _fn, _fp in shared_model.named_parameters():
                if _fp.grad is not None:
                    _fp.grad.zero_()
                    print("[GRAD-ASSERT-FAULT] 人为清零 %s，预期断言触发" % _fn, flush=True)
                    break

        _sm = dict(shared_model.named_parameters())
        _n_local = 0
        _n_ok = 0
        _bad = []
        for _idx, (_ln, _lp) in enumerate(model.named_parameters()):
            if _lp.grad is None:
                continue
            _n_local += 1
            _sp = _sm.get(_ln, None)
            if _sp is None or _sp.grad is None:
                _bad.append("%s: 共享侧梯度为 None" % _ln)
                continue
            _n_ok += 1
            if _full or (_idx % 37 == 0):
                _a = float(_lp.grad.detach().float().norm())
                _b = float(_sp.grad.detach().float().norm())
                if _a > 0.0 and _b < 0.5 * _a:
                    _bad.append("%s: local=%.3e 共享=%.3e" % (_ln, _a, _b))

        if _n_local > 0 and _n_ok == 0:
            _bad.insert(0, "全部 %d 个有梯度的参数，共享侧一个都没收到" % _n_local)

        if _bad:
            raise RuntimeError(
                "[GRAD-ASSERT] 共享梯度未正确到达（这会让训练在零梯度上空转）：\n  "
                + "\n  ".join(_bad[:8])
                + "\n  本地有梯度参数数=%d，共享侧收到=%d\n"
                "  排查：ensure_shared_grads 的拷贝分支是否被执行；"
                "device 是否跨卡导致副本；zero_grad 是否在拷贝前清成零张量。"
                % (_n_local, _n_ok))

