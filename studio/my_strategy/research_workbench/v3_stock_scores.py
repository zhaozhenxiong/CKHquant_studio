"""Point-in-time stock explanations from one verified V3 native scoring run."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd

from . import factor_library as factors
from . import v3_native_fusion as fusion

KEYS = ["date", "stock"]
DETAILS = (
    "knn_neighbors",
    "knn_distance",
    "rag_neighbors",
    "rag_mean_similarity",
    "rag_q10",
    "rag_q90",
    "win_5",
)
MARKET = (*factors.DIMENSIONS, *factors.PROBABILITIES)
CONTEXT = fusion.experts.CONTEXT
IC_ARMS = ("V3-05", "V3-06", "V3-07")


def _day(value):
    return None if pd.isna(value) else pd.Timestamp(value).date().isoformat()


def _number(value):
    if pd.isna(value):
        return None
    if not np.isfinite(value):
        raise ValueError("评分证据含非有限数值。")
    return value.item() if isinstance(value, np.generic) else value


def _ranks(paths, symbol, days, arm):
    """Use the same eligible universe and stock-code tiebreaker as execution._candidate_ranks."""
    filters = [("date", "in", list(days))]
    market = pd.read_parquet(paths["market"], columns=[*KEYS, "signal_eligible", "industry"], filters=filters)
    target = market.loc[market.stock.eq(symbol)].set_index("date")
    if "ic_scores" in paths:
        target = target.reindex(days)
    if not target.index.is_unique:
        raise ValueError("该股当日行情重复。")
    if target.empty:
        return {}
    scores = pd.read_parquet(paths["scores"], columns=[*KEYS, arm], filters=filters)
    pool = scores.loc[scores[arm].notna()].merge(market, on=KEYS, how="left", validate="one_to_one")
    if pool.signal_eligible.isna().any() or not pool[arm].between(0, 1).all():
        raise ValueError("评分与当日参选资格或分数范围不一致。")
    pool = pool.loc[pool.signal_eligible.eq(True)]
    current = pool.loc[pool.stock.eq(symbol)].set_index("date")[arm]
    reference = pool.date.map(current)
    group = pool.industry.eq(pool.date.map(target.industry))
    tied = pool[arm].eq(reference)
    better = pool[arm].gt(reference)
    ahead = better | (tied & pool.stock.lt(symbol))
    counts = pd.DataFrame(
        {
            "pool_size": 1,
            "ahead": ahead,
            "better": better,
            "ties": tied,
            "industry_size": group,
            "industry_ahead": group & ahead,
            "industry_better": group & better,
            "industry_ties": group & tied,
        }
    )
    by_day = counts.groupby(pool.date).sum().to_dict("index")
    ranks = {}
    for day, item in target.iterrows():
        industry = item.industry if pd.notna(item.industry) and item.industry not in ("", "unknown") else None
        totals = by_day.get(day, {})
        row = {
            "industry": industry,
            "eligible": bool(pd.notna(item.signal_eligible) and item.signal_eligible),
            "pool_size": int(totals.get("pool_size", 0)),
            "industry_size": int(totals.get("industry_size", 0)) if industry else None,
        }
        for prefix in ("", "industry_"):
            ranked = day in current.index and (not prefix or industry is not None)
            low = int(totals[prefix + "better"]) + 1 if ranked else None
            size = int(totals[prefix + "ties"]) if ranked else None
            row[prefix + "rank"] = int(totals[prefix + "ahead"]) + 1 if ranked else None
            row[prefix + "ties"] = size
            row[prefix + "rank_min"] = low
            row[prefix + "rank_max"] = low + size - 1 if ranked else None
        ranks[day] = row
    return ranks


def _ic_weights(paths, states, arm):
    """Replay expert skill from matured labels, only for the three arms that require a separate IC history."""
    from . import v3_native

    if "ic_scores" in paths and "ic_5_knn" in states:
        names = [f"ic_{int(arm[-2:])}_{name}" for name in fusion.EXPERTS]
        if not states.feedback_through.lt(states.index).all() or not np.isfinite(states[names]).all(
            axis=None
        ):
            raise ValueError("历史反馈轨迹不符合成熟边界。")
        return {day: row.to_numpy(float) for day, row in states[names].iterrows()}

    columns = [*KEYS, *fusion.EXPERTS, *CONTEXT]
    expert = pd.read_parquet(
        paths.get("ic_scores", paths["scores"]), columns=columns, filters=[("date", "<=", states.index[-1])]
    )
    labels = pd.read_parquet(paths["labels"], columns=[*KEYS, "end5", "y5"])
    panel = expert.merge(labels, on=KEYS, how="inner", validate="one_to_one")
    if states.fold.eq("live").any():
        observed = pd.read_parquet(paths["feedback"], columns=[*columns, "fold"])
        if not observed.empty:
            market = pd.read_parquet(
                paths["market"], columns=[*KEYS, "open", "volume", "adjusted_verified", "has_trade_price"]
            )
            bench = pd.read_parquet(paths["benchmark"], columns=["date", "open"])
            native_labels = v3_native._outcomes(observed, market, bench)
            panel = pd.concat([panel, observed.join(native_labels[["end5", "y5"]])], ignore_index=True)
    complete = panel.loc[
        panel.y5.notna() & panel.end5.lt(states.index[-1]), ["date", "end5"]
    ].drop_duplicates()
    if complete.date.duplicated().any() or not complete.date.lt(complete.end5).all():
        raise ValueError("五日反馈时点无效。")
    inputs = panel[fusion.EXPERTS].to_numpy(float)
    returns = panel.y5.to_numpy(float)
    indices = panel.groupby("date", sort=True).indices
    dates = complete.sort_values("date").set_index("date").end5
    ic = np.array([fusion._feedback(inputs[indices[d]], returns[indices[d]]) for d in dates.index]).reshape(
        -1, 3
    )
    context = panel.drop_duplicates("date").set_index("date").loc[dates.index, CONTEXT].to_numpy(float)
    result = {}
    for day, state in states.iterrows():
        history = np.flatnonzero((dates < day).to_numpy())[-120:]
        if len(history) != state.feedback_days or _day(dates.iloc[history].max()) != _day(
            state.feedback_through
        ):
            raise ValueError("未找到与当日封存记录一致的成熟反馈。")
        weights = np.ones(len(history))
        if arm == "V3-06":
            weights = np.exp(-5 * np.square(context[history] - state[CONTEXT].to_numpy(float)).sum(axis=1))
        elif arm == "V3-07":
            weights = np.exp(-np.arange(len(history))[::-1] / 20)
        result[day] = np.exp(6 * fusion._skill(ic[history], weights))
    return result


def _gate(model, state):
    """Run the day's frozen two-layer gate without creating or fitting a new network."""
    import torch
    from torch.nn.functional import linear

    if model["features"] != CONTEXT:
        raise ValueError("门控模型输入顺序不一致。")
    p = {k: torch.tensor(v, dtype=torch.float32) for k, v in model["network"].items()}
    x = torch.tensor(state[CONTEXT].to_numpy(float), dtype=torch.float32)
    hidden = linear(x, p["0.weight"], p["0.bias"]).tanh()
    return linear(hidden, p["2.weight"], p["2.bias"]).softmax(dim=0).numpy()


def _weights(arm, values, confidence, record, model, state, skill):
    valid = np.isfinite(values)
    quality = valid.astype(float)
    quality[:3] *= np.nan_to_num(confidence)
    weights = np.zeros(len(values))
    if arm in ("V3-01", "V3-02", "V3-03"):
        index = int(arm[-1]) - 1
        weights[index] = valid[index]
    elif arm == "V3-04":
        weights[:3] = quality[:3] > 0
    elif arm in IC_ARMS:
        weights[:3] = quality[:3] * skill
    elif arm == "V3-08" and model:
        weights[:3] = quality[:3] * _gate(model, state)
    elif arm in ("V3-09", "V3-10", "V3-11", "V3-12"):
        weights = np.array([record[k] for k in fusion.WEIGHTS], dtype=float)
        if arm == "V3-09":
            fixed = 0.2 if weights[:3].any() and valid[3:].any() else 0
            weights[:3] = fusion._normalize(weights[:3]) * (1 - fixed)
            weights[3:] = fusion._normalize(quality[3:]) * fixed
    elif arm in ("V3-13", "V3-14") and model:
        prior = np.asarray(
            model["evolution"][-1]["weights"] if arm == "V3-14" else model["pareto"], dtype=float
        )
        if prior.shape != weights.shape or not np.isclose(prior.sum(), 1) or (prior < 0).any():
            raise ValueError("进化搜索权重无效。")
        weights = quality * prior
    if not np.isfinite(weights).all() or (weights < 0).any() or weights[~valid].any():
        raise ValueError("模型权重或可用性不一致。")
    return fusion._normalize(weights)


def _check(arm, score, values, weights):
    if score is None and not weights.any():
        return
    total = np.nan_to_num(values) @ weights
    if score is None or not weights.any() or not np.isclose(total, score, atol=1e-10, rtol=0):
        raise ValueError(f"{arm} 分项贡献与当日封存评分不符。")


def _explain(record, state, model, arm, skill):
    day = state.name
    fit = _day(state.fit_through)
    feedback = _day(state.feedback_through)
    if (
        model
        and (
            model["sources"] != fusion.SOURCES
            or model["max_label_end"] != fit
            or not fit
            or fit >= model["date"]
        )
    ) or (not model and fit):
        raise ValueError("门控生效日、成熟标签或评分源不一致。")
    if feedback and feedback >= _day(day):
        raise ValueError("五日反馈尚未成熟。")
    row = {
        "date": _day(day),
        "fold": state.fold,
        "state": state.state,
        "risk": _number(state.risk),
        "market": {k: _number(state[k]) for k in MARKET},
        "skill": {k: _number(state["skill_" + k]) for k in fusion.NAMES},
        "model_date": model["date"] if model else None,
        "fit_through": fit,
        "feedback_through": feedback,
        "feedback_days": int(state.feedback_days),
    }
    raw = record or {}
    scores = {k: _number(raw.get(k)) for k in fusion.LABELS}
    components = {k: _number(raw.get(key)) for k, key in zip(fusion.NAMES, fusion.SOURCES, strict=True)}
    confidence = {k: _number(raw.get(k + "_confidence")) for k in fusion.EXPERTS}
    train_end = _day(raw.get("train_end"))
    rag_end = _day(raw.get("rag_latest_label_end"))
    ids = raw.get("rag_case_ids")
    cases = ids.split("|") if pd.notna(ids) and ids else []
    score = scores[arm]
    weights = contributions = dict.fromkeys(fusion.NAMES)
    if record:
        if (
            raw["fold"] != state.fold
            or raw["state"] != state.state
            or not train_end
            or train_end >= row["date"]
            or (components["rag"] is not None and not rag_end)
            or (rag_end and rag_end >= row["date"])
            or any(not rag_end or key.split("/")[0] >= rag_end.replace("-", "") for key in cases)
        ):
            raise ValueError("专家预测、检索案例或市场状态的时点不一致。")
        if any(
            not 0 <= value <= 1
            for obj in (scores, components, confidence)
            for value in obj.values()
            if value is not None
        ):
            raise ValueError("原生分数或置信度超出有效范围。")
        values = np.array(list(components.values()), dtype=float)
        quality = np.array(list(confidence.values()), dtype=float)
        evolved = _weights("V3-14", values, quality, record, model, state, None)
        _check("V3-14", scores["V3-14"], values, evolved)
        chosen = evolved if arm == "V3-14" else _weights(arm, values, quality, record, model, state, skill)
        _check(arm, score, values, chosen)
        if score is not None:
            weights = dict(zip(fusion.NAMES, chosen.tolist(), strict=True))
            contributions = {k: weights[k] * v if v is not None else None for k, v in components.items()}
    return {
        **row,
        "score": score,
        "scores": scores,
        "components": components,
        "confidence": confidence,
        "weights": weights,
        "contributions": contributions,
        "verified": score is not None,
        "train_end": train_end,
        "rag_latest_label_end": rag_end,
        "rag_case_ids": cases,
        **{k: _number(raw.get(k)) for k in DETAILS},
    }


def annotate_changes(row: dict, previous: dict | None) -> dict:
    """Populate changes in place. Callers joining runs must supply only a verified adjacent close."""
    if not previous or row["score"] is None or previous["score"] is None:
        previous = None
    row["previous_date"] = previous["date"] if previous else None
    row["score_change"] = row["score"] - previous["score"] if previous else None
    for key in ("rank", "industry_rank"):
        available = previous and previous[key] is not None and row[key] is not None
        if available and key == "industry_rank":
            available = row["industry"] == previous["industry"]
        row[key + "_change"] = previous[key] - row[key] if available else None
    return row


def build(paths: dict[str, Path], symbol: str, start: str, end: str, arm: str) -> dict:
    """Explain a single symbol from verified V3 native files. Do not interpolate missing sessions."""
    if arm not in fusion.LABELS:
        raise ValueError("没有该 V3 策略的原生评分。")
    response = {
        "arm": arm,
        "history": [],
        "score_days": 0,
        "rank_days": 0,
        "first_date": None,
        "last_date": None,
        "gaps": [],
        "sources": list(fusion.NAMES),
        "labels": dict(fusion.LABELS),
    }
    states = pd.read_parquet(paths["states"]).set_index("date").sort_index()
    if not states.index.is_unique:
        raise ValueError("原生市场状态日期重复。")
    days = states.loc[start:end].index
    if not len(days):
        return response
    calendar = pd.read_parquet(paths["benchmark"], columns=["date"]).date.sort_values()
    if calendar.duplicated().any() or not days.isin(calendar).all():
        raise ValueError("原生评分日期与交易日历不符。")
    previous = dict(zip(calendar, calendar.shift()))
    before = previous[days[0]]
    if before in states.index:
        days = days.insert(0, before)
    states = states.loc[days]
    ranks = _ranks(paths, symbol, days, arm)
    if not ranks:
        return response
    raw = pd.read_parquet(paths["scores"], filters=[("date", "in", list(days)), ("stock", "=", symbol)])
    records = raw.set_index("date").to_dict("index")
    models = json.loads(Path(paths["training"]).read_text(encoding="utf-8"))["fusion"]["models"]
    dates = [x["date"] for x in models]
    if dates != sorted(set(dates)):
        raise ValueError("发现重复或乱序的门控生效记录。")
    skills = _ic_weights(paths, states, arm) if arm in IC_ARMS else {}
    history = response["history"]
    last_day = prior = None
    for day, state in states.iterrows():
        if day not in ranks:
            continue
        index = bisect_right(dates, _day(day)) - 1
        model = models[index] if index >= 0 else None
        record = records.get(day)
        row = _explain(record, state, model, arm, skills.get(day))
        row.update(stock=symbol, **ranks[day])
        row["status"] = (
            "ineligible"
            if not row["eligible"]
            else "scored"
            if row["score"] is not None
            else "not_fitted"
            if record and not model and arm in ("V3-08", "V3-13", "V3-14")
            else "missing"
        )
        adjacent = last_day == previous[day] and not (
            state.fold == "live" and prior and prior["fold"] != "live"
        )
        annotate_changes(row, prior if adjacent else None)
        if row["date"] >= start:
            if history and not adjacent:
                response["gaps"].append({"after": history[-1]["date"], "before": row["date"]})
            history.append(row)
        last_day, prior = day, row
    if history:
        response.update(
            first_date=history[0]["date"],
            last_date=history[-1]["date"],
            score_days=sum(r["score"] is not None for r in history),
            rank_days=sum(r["rank"] is not None for r in history),
        )
    return response
