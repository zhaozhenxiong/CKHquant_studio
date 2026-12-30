"""CPU-only, deterministic mixture of three experts for development research."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

FEATURES = ("p_up", "p_mild", "p_range", "p_choppy", "p_down", "p_crisis", "risk")
MIN_DAYS, STEP, SAMPLE, EPOCHS = 20, 21, 256, 30
ALPHA, PRIOR, LR, REGULARIZATION = 0.05, 0.10, 0.025, 0.001


def _train(market, ranks, quality, labels, seed):
    """Fit on equal-size daily batches. Each stock has its own non-trainable eligibility mask."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}
    from torch import nn

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            x, scores, q, y = (
                torch.as_tensor(a, dtype=torch.float64, device="cpu") for a in (market, ranks, quality, labels)
            )
            gate = nn.Sequential(nn.Linear(len(FEATURES), 12), nn.Tanh(), nn.Linear(12, 3)).double()
            optimizer = torch.optim.AdamW(gate.parameters(), lr=LR)
            for _ in range(EPOCHS):
                optimizer.zero_grad(set_to_none=True)
                prior = torch.softmax(gate(x), dim=1)
                weights = prior[:, None, :] * q
                pred = (weights * scores).sum(dim=2) / weights.sum(dim=2)
                loss = (pred - y).square().mean() + REGULARIZATION * (prior - 1 / 3).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("MoE 训练损失非有限。")
                loss.backward()
                optimizer.step()
            return {
                "status": "ready",
                "torch": str(torch.__version__),
                "device": "cpu",
                "loss": float(loss.detach()),
                "weights": {name: value.tolist() for name, value in gate.state_dict().items()},
            }
    finally:
        torch.set_num_threads(previous)


def fit(
    market: np.ndarray,
    ranks: np.ndarray,
    quality: np.ndarray,
    labels: np.ndarray,
    sessions: list[slice],
    *,
    seed: int,
) -> dict:
    """Caller supplies only completed training sessions and within-day target ranks.

    Fixed positive ridge, signed ridge and the neural gate use identical samples.
    Draw a uniform sample per date to bound memory and keep dates equally weighted.
    """
    rng = np.random.default_rng(seed)
    samples, dates = [], []
    for day, rows in enumerate(sessions):
        valid = np.flatnonzero(np.isfinite(labels[rows]) & (quality[rows].sum(axis=1) > 0))
        if len(valid) >= 2:
            samples.append(rows.start + rng.choice(valid, SAMPLE, replace=len(valid) < SAMPLE))
            dates.append(day)
    result = {"status": "warmup", "days": len(dates), "seed": seed}
    if len(dates) < MIN_DAYS:
        return result
    idx = np.stack(samples)
    score, q, y = ranks[idx], quality[idx], labels[idx]
    x = np.where(q > 0, score - 0.5, 0.0).reshape(-1, 3)
    target = (y - 0.5).ravel()
    coeff = {}
    for name, positive in (("fixed", True), ("ridge", False)):
        model = Ridge(
            alpha=ALPHA * SAMPLE,
            fit_intercept=False,
            positive=positive,
            tol=1e-8,
            solver="lbfgs" if positive else "svd",
        )
        c = model.fit(x, target).coef_
        if not np.isfinite(c).all():
            raise ValueError("岭回归参数非有限。")
        if positive:
            # A new research expert can recover from zero. Its hard eligibility mask always wins.
            c = (1 - PRIOR) * c / c.sum() + PRIOR / 3 if c.sum() > 0 else np.full(3, 1 / 3)
        coeff[name] = c.tolist()
    return result | dict(status="ready", **coeff, moe=_train(market[dates], score, q, y, seed))


def predict(model: dict, market: np.ndarray) -> np.ndarray:
    """Replay the saved CPU gate. Individual availability is applied after this daily prior."""
    w = model["moe"]["weights"]
    hidden = np.tanh(np.asarray(w["0.weight"]) @ market + w["0.bias"])
    logits = np.asarray(w["2.weight"]) @ hidden + w["2.bias"]
    p = np.exp(logits - logits.max())
    return p / p.sum()
