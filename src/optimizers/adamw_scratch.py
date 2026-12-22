"""From-scratch AdamW optimizer and step-by-step verification against torch.optim.AdamW.

Implements Loshchilov & Hutter (2019) decoupled weight decay (Milestone 2 Brief, Slide 18):
    1. Decoupled weight decay:  theta <- theta - lr * weight_decay * theta
    2. First moment update:     m_t   <- beta1 * m_{t-1} + (1 - beta1) * g_t
    3. Second moment update:    v_t   <- beta2 * v_{t-1} + (1 - beta2) * g_t^2
    4. Bias corrections:        m_hat <- m_t / (1 - beta1^t),  v_hat <- v_t / (1 - beta2^t)
    5. Parameter update:        theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer


class AdamWScratch(Optimizer):
    """From-scratch AdamW matching torch.optim.AdamW defaults and update rule."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamWScratch does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                # 1. Decoupled weight decay directly on parameters
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)

                # 2. Update biased first and second raw moment estimates
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 3. Bias-corrected step size and denominator
                bias_correction1 = 1.0 - beta1**t
                bias_correction2 = 1.0 - beta2**t
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                # 4. Apply Adam update
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def verify_adamw_against_pytorch(
    num_steps: int = 10,
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    seed: int = 42,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify AdamWScratch step-by-step against torch.optim.AdamW on identical batches.

    Runs both optimizers on identical copies of a Conv+BN+Linear network for `num_steps`
    consecutive steps in float64 and float32 and checks exact numerical agreement.
    """
    torch.manual_seed(seed)

    def _make_net(dtype: torch.dtype) -> nn.Module:
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, 10),
        ).to(dtype=dtype)

    def _run_comparison(dtype: torch.dtype) -> Tuple[List[Dict[str, Any]], float]:
        net_scratch = _make_net(dtype)
        net_torch = _make_net(dtype)
        net_torch.load_state_dict(net_scratch.state_dict())

        opt_scratch = AdamWScratch(
            net_scratch.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
        opt_torch = torch.optim.AdamW(
            net_torch.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )

        gen = torch.Generator().manual_seed(seed + 100)
        step_logs: List[Dict[str, Any]] = []
        overall_max_diff = 0.0

        for step in range(1, num_steps + 1):
            x = torch.randn(8, 3, 16, 16, generator=gen, dtype=dtype)
            y = torch.randint(0, 10, (8,), generator=gen)

            opt_scratch.zero_grad()
            loss_s = nn.functional.cross_entropy(net_scratch(x), y)
            loss_s.backward()
            opt_scratch.step()

            opt_torch.zero_grad()
            loss_t = nn.functional.cross_entropy(net_torch(x), y)
            loss_t.backward()
            opt_torch.step()

            max_param_diff = max(
                float((ps - pt).abs().max().item())
                for ps, pt in zip(net_scratch.parameters(), net_torch.parameters())
            )
            loss_diff = abs(float(loss_s.item()) - float(loss_t.item()))
            overall_max_diff = max(overall_max_diff, max_param_diff)
            step_logs.append(
                {
                    "step": step,
                    "loss_scratch": round(float(loss_s.item()), 8),
                    "loss_torch": round(float(loss_t.item()), 8),
                    "loss_abs_diff": loss_diff,
                    "max_param_abs_diff": max_param_diff,
                }
            )
        return step_logs, overall_max_diff

    steps_f32, max_diff_f32 = _run_comparison(torch.float32)
    steps_f64, max_diff_f64 = _run_comparison(torch.float64)

    passed = (max_diff_f32 <= atol) and (max_diff_f64 <= 1e-12)
    result = {
        "verified": passed,
        "num_steps": num_steps,
        "hyperparameters": {
            "lr": lr,
            "betas": list(betas),
            "eps": eps,
            "weight_decay": weight_decay,
        },
        "max_param_abs_diff_float32": max_diff_f32,
        "max_param_abs_diff_float64": max_diff_f64,
        "tolerance_float32": atol,
        "tolerance_float64": 1e-12,
        "steps_float32": steps_f32,
        "steps_float64": steps_f64,
    }
    if not passed:
        raise AssertionError(
            f"AdamWScratch mismatch! max_diff_f32={max_diff_f32:.3e}, max_diff_f64={max_diff_f64:.3e}"
        )
    return result
