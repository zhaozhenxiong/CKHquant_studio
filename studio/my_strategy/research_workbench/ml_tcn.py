"""Frozen development comparison only: a two-layer causal 14-session rank predictor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead
from . import expert_replay, ml_rank
from .runner import _write_table, write_json

TRAIN, VALID = ml_rank.DEVELOPMENT
MODEL = "tcn14"
WINDOW, MIN_DAYS, EPOCHS, BATCH = 10, 20, 2, 2048
EXPERTS = ("knn", "multi", "rag")
PRICE = ("return_1d", "return_5d", "volume_change_5d", "volatility_20d")
FEATURES = (*EXPERTS, *(k + "_missing" for k in EXPERTS), *PRICE)


def _torch():
    try:
        import torch
    except (ImportError, OSError):
        return None
    return torch


def _windows(frame):
    """Map each endpoint to consecutive same-stock observations. Never compress gaps."""
    if (not frame.index.equals(pd.RangeIndex(len(frame))) or not frame.date.is_monotonic_increasing
            or frame[ml_rank.KEYS].isna().any(axis=None) or frame.duplicated(ml_rank.KEYS).any()
            or set(frame.fold) != {TRAIN, VALID}
            or frame.date[frame.fold.eq(TRAIN)].max() >= frame.date[frame.fold.eq(VALID)].min()):
        raise ValueError("TCN 开发折、交易日或股票键无效。")
    days = pd.factorize(frame.date)[0]
    stock = pd.factorize(frame.stock)[0]
    order = np.lexsort((days, stock)).astype(np.int32)
    result = np.full((len(frame), WINDOW), -1, dtype=np.int32)
    if len(order) >= WINDOW:
        windows = np.lib.stride_tricks.sliding_window_view(order, WINDOW)
        left, right = windows[:, 0], windows[:, -1]
        fold = frame.fold.eq(VALID).to_numpy()
        # Unique stock-day keys guarantee that every intervening session was observed.
        full = ((stock[left] == stock[right]) & (fold[left] == fold[right])
                & (days[right] - days[left] == WINDOW - 1))
        result[right[full]] = windows[full]
    return result


def _matrix(frame):
    if not validate_feature_columns_no_lookahead(list(FEATURES), label_columns=["y14", "end14"])["ok"]:
        raise ValueError("TCN 特征混入未来标签。")
    raw = frame[list(EXPERTS)]
    if (((raw > 1) | (raw < 0)).any(axis=None)
            or not np.isfinite(frame[list(PRICE)]).all(axis=None)):
        raise ValueError("TCN 专家分位或价格特征无效。")
    local = frame.groupby("date", sort=False)[list(PRICE)].rank(pct=True)
    features = pd.concat([raw.fillna(.5), raw.isna().add_suffix("_missing"), local], axis=1)
    return features[list(FEATURES)].to_numpy(dtype=np.float32)


def _train(torch, x, windows, rows, y, test, seed):
    """CPU only. Two valid convolutions end at the signal close with receptive field 4+2*3."""
    from torch import nn

    threads = torch.get_num_threads()
    rng = np.random.default_rng(seed)
    pred = np.empty(len(test), dtype=np.float32)
    values = torch.from_numpy(x)
    target = torch.from_numpy(y)
    def batches(indices):
        for start in range(0, len(indices), BATCH):
            idx = indices[start:start + BATCH]
            data = values[torch.from_numpy(windows[idx])].transpose(1, 2)
            yield start, idx, data

    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            net = nn.Sequential(nn.Conv1d(len(FEATURES), 8, 4), nn.SiLU(),
                                nn.Conv1d(8, 1, 3, dilation=3))
            optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
            for _ in range(EPOCHS):
                for _, idx, batch in batches(rng.permutation(rows)):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.mse_loss(net(batch).flatten(), target[idx])
                    if not torch.isfinite(loss):
                        raise ValueError("TCN 训练损失非有限。")
                    loss.backward()
                    optimizer.step()
            net.eval()
            with torch.no_grad():
                for start, idx, batch in batches(test):
                    pred[start:start + len(idx)] = net(batch).flatten().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("TCN 输出分数非有限。")
            return pred, {name: p.tolist() for name, p in net.state_dict().items()}
    finally:
        torch.set_num_threads(threads)


def run(frame, worker, seed=42):
    """Fit once on matured development 1 targets; fall back to the pinned score on uncovered rows."""
    replay, inputs, _, root = worker
    if set(inputs) != {TRAIN, VALID}:
        raise ValueError("TCN 仅允许两个冻结开发折。")
    windows = _windows(frame)
    for fold in (TRAIN, VALID):
        if not pd.DatetimeIndex(frame.date[frame.fold.eq(fold)].unique()).equals(inputs[fold][0].sessions):
            raise ValueError("TCN 缺少完整的折内交易日历。")
    target = ml_rank._target(frame, 14) if frame.y14.notna().any() else None
    active = frame.fold.eq(VALID)
    start = frame.date[active].min()
    full = windows[:, 0] >= 0
    train = (~active & full & frame.y14.notna() & frame.end14.lt(start))
    fit_days = int(frame.date[train].nunique())
    test = np.flatnonzero(active & full)
    raw = pd.Series(np.nan, index=frame.index, name=MODEL)
    torch = _torch()
    status, weights = "ready", {}
    if torch is None:
        status = "unavailable"
    elif target is None or fit_days < MIN_DAYS or not len(test):
        status = "insufficient"
    else:
        y = (target.target.where(train).groupby(frame.date).rank(pct=True) - .5).to_numpy(dtype=np.float32)
        pred, weights = _train(torch, _matrix(frame), windows, np.flatnonzero(train), y, test, seed)
        raw.iloc[test] = pred
    score = raw.groupby(frame.date).rank(pct=True)
    signals = ml_rank._signals(inputs, frame, score.to_frame())[MODEL]
    diagnostics = ml_rank._quality(frame.date[active], frame.y14[active], score[active].fillna(frame.base))
    coverage = float(score[active].notna().mean())
    model = root / "models" / "ml_tcn" / "weights.json"
    write_json(model, dict(status=status, weights=weights))
    path = root / "signals" / "ml_tcn.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_table(path, frame[[*ml_rank.KEYS, "fold"]].assign(tcn14=score, fallback=score.isna()))
    manifest = root / "models" / "ml_tcn" / "manifest.json"
    spec = dict(run_id=replay.run_id, status=status, seed=seed, features=list(FEATURES), horizon=14,
                window=WINDOW, min_days=MIN_DAYS, epochs=EPOCHS, batch=BATCH, optimizer="AdamW", lr=.003,
                architecture="Conv1d(10,8,4)-SiLU-Conv1d(8,1,3,dilation=3)", target="daily_rank_minus_half",
                device="cpu", threads=1, torch=str(torch.__version__) if torch else None,
                train=TRAIN, validation=VALID, train_days=fit_days, observations=int(train.sum()),
                last_label=str(frame.end14[train].max().date()) if fit_days else None,
                start=str(start.date()), end=str(frame.date.max().date()), code=expert_replay._sha(Path(__file__)),
                weights_sha256=expert_replay._sha(model), score_sha256=expert_replay._sha(path))
    write_json(manifest, spec)
    return diagnostics | dict(id=MODEL, horizon=14, status=status, coverage=coverage,
                              fallback_count=int(score[active].isna().sum()), fallback="incumbent",
                              train_days=fit_days, last_label=spec["last_label"], start=spec["start"],
                              end=spec["end"], research_only=True, manifest_sha256=expert_replay._sha(manifest),
                              score_sha256=spec["score_sha256"], weights_sha256=spec["weights_sha256"]), signals
