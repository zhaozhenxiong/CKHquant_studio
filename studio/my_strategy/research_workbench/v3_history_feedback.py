"""A chronological, research-only feedback simulation. No production observations or training writes."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import v3_history_scores as fixed
from . import v3_native as native
from . import v3_native_fusion as fusion
from .runner import _write_table

KEYS = native.data.KEYS
STABLE = ["V3-01", "V3-02", "V3-03", "V3-04", "V3-08", "V3-13", "V3-14"]


def _step(frozen, queue, state):
    day = state.date.iloc[0]
    if any(e[0] >= day for e in queue):
        raise ValueError("未成熟的复算结果不可用于当日能力。")
    if queue:
        history = queue[-120:]
        ic = np.vstack([frozen["ic"], [e[1] for e in history]])[-120:]
        context = np.vstack([frozen["context"], [e[2] for e in history]])[-120:]
        if history[-1][0] <= frozen["through"] or any(a[0] >= b[0] for a, b in itertools.pairwise(history)):
            raise ValueError("复算结果时序异常。")
        frozen = {**frozen, "through": history[-1][0], "ic": ic, "context": context}
    ic = frozen["ic"]
    now = state.iloc[0][fixed.experts.CONTEXT].to_numpy(float)
    strength = fusion._skill(ic, np.ones(len(ic)))
    recent = fusion._skill(ic, np.exp(-np.arange(len(ic))[::-1] / 20))
    local = fusion._skill(ic, np.exp(-5 * np.square(frozen["context"] - now).sum(axis=1)))
    skills = {
        f"ic_{i}_{k}": v
        for i, a in enumerate((strength, local, recent), 5)
        for k, v in zip(fusion.EXPERTS, np.exp(6 * a[:3]), strict=True)
    }
    return {**frozen, "strength": strength, "recent": recent}, skills


def simulate(n, paths, original, folder, receipt, *, bundle=None):
    """Release one five-session result at a time after its exit date. Never re-fit any model."""
    frozen = fixed._frozen(n, paths) if bundle is None else bundle
    scores = pd.read_parquet(original / "scores.parquet")
    states = pd.read_parquet(original / "states.parquet")
    dates = pd.DatetimeIndex(states.date)
    filters = [("date", ">=", dates[0]), ("date", "<=", dates[-1])]
    market = pd.read_parquet(
        paths["market"],
        filters=filters,
        columns=[*KEYS, "has_trade_price", "adjusted_verified", "volume", "open"],
    )
    benchmark = pd.read_parquet(paths["benchmark"], filters=filters, columns=["date", "open"])
    if (
        not dates.equals(pd.DatetimeIndex(benchmark.date))
        or not dates.is_monotonic_increasing
        or not dates.is_unique
    ):
        raise ValueError("历史反馈需要完整且有序的独立日历。")
    realised = native._outcomes(scores, market, benchmark)
    batches = scores.groupby("date", sort=True).indices
    panel, trace, queue = [], [], []
    for i, day in enumerate(dates):
        # Signal at j, entry at j+1, fifth open-to-open interval ends at j+6.
        j = i - 7
        if j >= 0:
            ix = batches[dates[j]]
            ret = realised.iloc[ix]
            if not ret.end5.eq(dates[i - 1]).all() or dates[i - 1] >= day:
                raise ValueError("反馈窗口越界。")
            if ret.y5.notna().any():
                features = scores.iloc[ix][fusion.SOURCES].to_numpy(float)
                ic = fusion._feedback(features, ret.y5.to_numpy(float))
                previous = states.iloc[j][fixed.experts.CONTEXT].to_numpy(float)
                queue.append((dates[i - 1], ic, previous))
        today = states.iloc[[i]]
        config, extra = _step(frozen, queue, today)
        x = scores.iloc[batches[day]]
        new, info = fixed._blend(x.drop(columns=[*fusion.LABELS, *fusion.WEIGHTS]), today, config)
        if not np.allclose(new[STABLE], x[STABLE], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("历史反馈影响了冻结策略。")
        panel.append(new)
        trace.append(info.assign(**extra))
    output = pd.concat(panel, ignore_index=True)
    timeline = pd.concat(trace, ignore_index=True)
    if not timeline.feedback_through.lt(timeline.date).all():
        raise ValueError("历史反馈包含未来标签。")
    files = {}
    for key, frame in (("scores", output), ("states", timeline)):
        path = folder / (key + ".parquet")
        _write_table(path, frame)
        files[key] = native.data.sha(path)
    return {
        **receipt,
        "frozen_files": receipt["files"],
        "files": files,
        "simulated": True,
        "simulated_releases": len(queue),
        "feedback_through": str(timeline.feedback_through.max().date()),
        "scored": {k: int(output[k].notna().sum()) for k in fusion.LABELS},
    }
