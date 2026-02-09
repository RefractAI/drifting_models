import math
import random
from collections import deque

import torch
import torch.nn.functional as F


def sample_from_queue(queue: deque[torch.Tensor], n: int, device: torch.device) -> torch.Tensor:
    if len(queue) < n:
        raise RuntimeError(f"Queue underflow: requested {n}, available {len(queue)}")
    samples = random.sample(list(queue), n)
    return torch.stack(samples, dim=0).to(device)


def sample_alpha_power_law(
    count: int,
    alpha_min: float,
    alpha_max: float,
    power: float,
    device: torch.device,
) -> torch.Tensor:
    if count <= 0:
        raise ValueError("count must be > 0")
    if alpha_min <= 0.0 or alpha_max <= 0.0:
        raise ValueError("alpha bounds must be positive")
    if alpha_max < alpha_min:
        raise ValueError("alpha_max must be >= alpha_min")

    u = torch.rand(count, device=device)
    if abs(power - 1.0) < 1e-6:
        # p(alpha) ∝ 1/alpha
        return alpha_min * (alpha_max / alpha_min) ** u

    exp = 1.0 - power
    lo = alpha_min**exp
    hi = alpha_max**exp
    return (u * (hi - lo) + lo).pow(1.0 / exp)


def build_negatives(
    x: torch.Tensor, y_unc: torch.Tensor | None, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    n_neg = x.size(0)
    if y_unc is None or y_unc.size(0) == 0:
        neg_weights = torch.ones(n_neg, device=x.device, dtype=x.dtype)
        return x, neg_weights

    n_unc = y_unc.size(0)
    # From alpha = ((N_neg - 1) + N_unc*w) / (N_neg - 1).
    w = (alpha - 1.0) * (n_neg - 1) / max(n_unc, 1)
    if w <= 0.0:
        neg_weights = torch.ones(n_neg, device=x.device, dtype=x.dtype)
        return x, neg_weights

    y_neg = torch.cat([x, y_unc], dim=0)
    neg_weights = torch.cat(
        [
            torch.ones(n_neg, device=x.device, dtype=x.dtype),
            torch.full((n_unc,), float(w), device=x.device, dtype=x.dtype),
        ],
        dim=0,
    )
    return y_neg, neg_weights


def compute_distance_scale(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    neg_weights: torch.Tensor,
    mask_self: bool,
) -> torch.Tensor:
    d = x.size(1)
    dist_pos = torch.cdist(x, y_pos)
    dist_neg = torch.cdist(x, y_neg)

    weighted_sum = dist_pos.sum() + (dist_neg * neg_weights.unsqueeze(0)).sum()
    denom = dist_pos.new_tensor(float(dist_pos.numel())) + x.size(0) * neg_weights.sum()

    if mask_self:
        denom = denom - neg_weights[: x.size(0)].sum()

    mean_dist = weighted_sum / denom.clamp_min(1.0)
    scale = mean_dist / math.sqrt(d)
    return scale.detach().clamp_min(1e-6)


def compute_v(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    tau_effective: float,
    neg_weights: torch.Tensor,
    mask_self: bool,
) -> torch.Tensor:
    n = x.size(0)
    n_pos = y_pos.size(0)

    dist_pos = torch.cdist(x, y_pos)
    dist_neg = torch.cdist(x, y_neg)

    if mask_self:
        dist_neg = dist_neg.clone()
        eye = torch.eye(n, device=x.device, dtype=x.dtype)
        dist_neg[:, :n] = dist_neg[:, :n] + eye * 1e6

    logit_pos = -dist_pos / tau_effective
    logit_neg = -dist_neg / tau_effective + torch.log(neg_weights.clamp_min(1e-8)).unsqueeze(0)
    logits = torch.cat([logit_pos, logit_neg], dim=1)

    a_row = torch.softmax(logits, dim=1)
    a_col = torch.softmax(logits, dim=0)
    a = torch.sqrt((a_row * a_col).clamp_min(1e-12))

    a_pos = a[:, :n_pos]
    a_neg = a[:, n_pos:]

    w_pos = a_pos * a_neg.sum(dim=1, keepdim=True)
    w_neg = a_neg * a_pos.sum(dim=1, keepdim=True)

    return w_pos @ y_pos - w_neg @ y_neg


def drifting_loss(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_unc: torch.Tensor | None,
    alpha: float,
    taus: list[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y_neg, neg_weights = build_negatives(x, y_unc, alpha)

    scale = compute_distance_scale(x, y_pos, y_neg, neg_weights, mask_self=True)
    x_norm = x / scale
    y_pos_norm = y_pos / scale
    y_neg_norm = y_neg / scale

    dim = x.size(1)
    tau_multiplier = math.sqrt(dim)
    v_total = torch.zeros_like(x_norm)

    for tau in taus:
        v_tau = compute_v(
            x=x_norm,
            y_pos=y_pos_norm,
            y_neg=y_neg_norm,
            tau_effective=tau * tau_multiplier,
            neg_weights=neg_weights,
            mask_self=True,
        )
        drift_scale = torch.sqrt((v_tau.pow(2).sum(dim=1) / dim).mean()).detach().clamp_min(1e-6)
        v_total = v_total + v_tau / drift_scale

    x_target = (x_norm + v_total).detach()
    loss = F.mse_loss(x_norm, x_target)
    drift_mag = torch.sqrt((v_total.pow(2).sum(dim=1) / dim).mean()).detach()
    return loss, scale.detach(), drift_mag
