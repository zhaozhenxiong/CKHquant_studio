"""Development-only, walk-forward ranking on the production package's eligible stock days."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.validation.leakage import validate_feature_columns_no_lookahead, validate_feature_label_timing
from . import expert_replay
from .expert_full_rag_study import DEVELOPMENT
from .runner import _write_table, write_json

KEYS = ["date", "stock"]
HORIZONS = (1, 3, 5, 10, 14, 20)
PRIMARY = (5, 14)
WARMUP, STEP, TOP = 45, 63, 20
LOCAL = ("return_1d", "return_5d", "volume_change_5d", "volatility_20d", "st_distance", "log_amount")
FEATURES = ("knn", "multi", "rag", "knn_missing", "multi_missing", "rag_missing", "spread",
            "change3", "change5", "change10", *LOCAL, "breadth")
TREE = dict(num_leaves=9, min_data_in_leaf=128, learning_rate=.075, num_threads=4,
            deterministic=True, force_col_wise=True, verbosity=-1, max_bin=63)
ITERATIONS = 20
GRADES = (.5, .8, .95, .99)


def _labels(rows: pd.DataFrame, market: pd.DataFrame, bench: pd.Series) -> None:
    """Attach same-fold T+1 to T+h+1 adjusted open excess returns, without forward filling."""
    if (not bench.index.is_monotonic_increasing or not bench.index.is_unique or not bench.gt(0).all()
            or not np.isfinite(bench).all() or not rows.date.isin(bench.index).all()):
        raise ValueError("开发期日历或基准开盘价无效。")
    active = market.has_trade_price.eq(True) & market.trade_open.gt(0) & market.volume.gt(0)
    prices = market.open.where(active & market.open.gt(0) & np.isfinite(market.open))
    calendar = bench.index.to_series()

    def price(day):
        key = pd.MultiIndex.from_arrays([day, rows.stock])
        return prices.reindex(key).to_numpy()

    entry = rows.date.map(calendar.shift(-1))
    entry_price = price(entry)
    for h in HORIZONS:
        end = rows.date.map(calendar.shift(-1 - h))
        rows[f"end{h}"] = end
        rows[f"y{h}"] = price(end) / entry_price - end.map(bench) / entry.map(bench)


def panel(worker) -> pd.DataFrame:
    """Extract only the two frozen development windows. One row per scored stock day."""
    replay, inputs, _, _ = worker
    if set(inputs) != set(DEVELOPMENT):
        raise ValueError("只允许冻结的两个开发折。")
    pieces = []
    for fold in DEVELOPMENT:
        tape, signal, _ = inputs[fold]
        sessions = tape.sessions
        if (not signal.index.equals(tape.frame.index) or not tape.scores[KEYS].equals(tape.frame[KEYS])
                or not signal.index.is_unique or (pieces and sessions[0] <= pieces[-1].date.max())):
            raise ValueError("股票日键、折顺序或冻结信号错位。")
        cols = [*KEYS, "open", "close", "trade_open", "has_trade_price", "volume", *LOCAL, "breadth"]
        market = pd.read_parquet(replay.files["panel.parquet"], columns=cols,
                                 filters=[("date", ">=", sessions[0]), ("date", "<=", sessions[-1])])
        market = market.set_index(KEYS)
        if not market.index.is_unique:
            raise ValueError("开发行情包含重复股票日。")
        rows = tape.scores.loc[signal.notna()].rename(columns={"knn_rank": "knn", "multimodal_rank": "multi"})
        rows = rows.assign(base=signal.reindex(rows.index), fold=fold).sort_values(KEYS, ignore_index=True)
        if (not pd.DatetimeIndex(rows.date.unique()).equals(sessions) or rows.duplicated(KEYS).any()
                or not np.isfinite(rows.base).all()):
            raise ValueError("开发评分未覆盖全部交易日或存在重复。")
        rows = rows.join(tape.rag.set_index(KEYS).rag_q50, on=KEYS, validate="one_to_one")
        rows["rag"] = rows.pop("rag_q50").groupby(rows.date).rank(pct=True)
        rows = rows.join(market[["close", *LOCAL, "breadth"]], on=KEYS, validate="one_to_one")
        _labels(rows, market, replay.benchmark.loc[sessions, "open"])
        pieces.append(rows)
    return pd.concat(pieces, ignore_index=True)


def _features(frame: pd.DataFrame) -> np.ndarray:
    """Use contemporaneous experts, price ranks and exact-session lagged expert changes."""
    labels = [f"{prefix}{h}" for prefix in ("y", "end") for h in HORIZONS]
    if not validate_feature_columns_no_lookahead(list(FEATURES), label_columns=labels)["ok"]:
        raise ValueError("机器学习特征含未来字段。")
    raw = frame[["knn", "multi", "rag"]]
    if (np.isinf(raw).any(axis=None) or not np.isfinite(frame[[*LOCAL, "breadth", "close"]]).all(axis=None)
            or not frame.close.gt(0).all()):
        raise ValueError("股票特征或价格无效。")
    # Missing experts retain a separate indicator. The selected incumbent mix is NOT a feature.
    features = raw.fillna(.5).join(raw.isna().add_suffix("_missing"))
    features["spread"] = features[["knn", "multi", "rag"]].std(axis=1)
    features[list(LOCAL)] = frame.groupby("date")[list(LOCAL)].rank(pct=True)
    features["breadth"] = frame.breadth
    center = raw.mean(axis=1)
    clock = frame[["date", "fold"]].drop_duplicates().set_index("date")
    values = center.set_axis(pd.MultiIndex.from_frame(frame[KEYS]))
    for n in (3, 5, 10):
        lag = clock.index.to_series().groupby(clock.fold).shift(n)
        old = values.reindex(pd.MultiIndex.from_arrays([frame.date.map(lag), frame.stock]))
        features[f"change{n}"] = (center - old.to_numpy()).fillna(0.)
    return features[list(FEATURES)].to_numpy(dtype="float32")


def _grade(y: pd.Series, dates: pd.Series) -> np.ndarray:
    """Integer relevance by same-day excess-return quantile. Tied returns receive equal grades."""
    return np.searchsorted(GRADES, y.groupby(dates).rank(pct=True)).astype(np.int32)


def _fit(train, x, test, *, seed: int, primary: bool):
    """Fit deterministic controls and ranker with one query per signal day."""
    import lightgbm as lgb
    from sklearn.linear_model import Ridge

    counts = train.groupby("date", sort=False).size().to_numpy()
    if len(counts) < 20 or counts.min() < 2 or not train.date.is_monotonic_increasing:
        raise ValueError("成熟训练交易日不足或同日排序组不完整。")
    weights = np.repeat(counts.mean() / counts, counts)
    if primary:
        ridge = Ridge(alpha=10., solver="cholesky").fit(x, train.target.to_numpy(), sample_weight=weights)
        yield "ridge", ridge.predict(test), {"alpha": ridge.alpha, "coef": ridge.coef_.tolist(),
                                             "intercept": float(ridge.intercept_)}
    for name in (["lgb", "rank"] if primary else ["rank"]):
        params = TREE | dict(seed=seed, objective="regression")
        target, groups = train.target.to_numpy(), None
        if name == "rank":
            target, groups = _grade(train.target, train.date), counts
            params.update(objective="lambdarank", lambdarank_truncation_level=TOP + 3, eval_at=[TOP])
        data = lgb.Dataset(x, label=target, group=groups, weight=weights, feature_name=list(FEATURES))
        model = lgb.train(params, data, num_boost_round=ITERATIONS)
        yield name, model.predict(test, num_threads=TREE["num_threads"]), {
            "params": params, "iterations": ITERATIONS, "model": model.model_to_string()}


def _blocks(frame: pd.DataFrame):
    """Refit inside development 1 only. Development 2 sees one fixed set of model parameters."""
    if (set(frame.fold) != set(DEVELOPMENT) or not frame.date.is_monotonic_increasing
            or frame.duplicated(KEYS).any() or frame[KEYS].isna().any(axis=None)
            or not frame.index.equals(pd.RangeIndex(len(frame)))):
        raise ValueError("开发折、日期或股票键无效。")
    first, second = (frame.loc[frame.fold.eq(fold), "date"].unique() for fold in DEVELOPMENT)
    if len(first) <= WARMUP or first[-1] >= second[0]:
        raise ValueError("暖机窗口不足或开发折发生重叠。")
    for day in range(WARMUP, len(first), STEP):
        yield first[day], first[min(day + STEP, len(first)) - 1]
    yield second[0], second[-1]


def _target(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Require exact, within-fold label clocks before allowing a target into any fit."""
    rows = frame[["date", f"end{horizon}", f"y{horizon}"]].copy()
    rows.columns = ["date", "label_end", "target"]
    calendar = frame[["fold", "date"]].drop_duplicates().set_index("date")
    end = calendar.index.to_series().groupby(calendar.fold).shift(-horizon - 1)
    known = rows.target.notna()
    if (not rows.date.map(end).equals(rows.label_end) or not np.isfinite(rows.target[known]).all()
            or not validate_feature_label_timing(rows.loc[known, ["date", "label_end"]].drop_duplicates(),
                                                 label_end_col="label_end", label_horizon_days=horizon)["ok"]):
        raise ValueError(f"{horizon} 日标签与折内交易时点不符。")
    return rows


def _predict(frame, root: Path, seed: int):
    blocks = list(_blocks(frame))
    matrix = _features(frame)
    models, scores = [], pd.DataFrame(index=frame.index)
    for h in HORIZONS:
        target = _target(frame, h)
        for first, last in blocks:
            train = target.loc[target.label_end.lt(first) & target.target.notna()]
            test = frame.date.between(first, last)
            fit = _fit(train, matrix[train.index], matrix[test], seed=seed, primary=h in PRIMARY)
            for method, raw, params in fit:
                key = f"{method}{h}"
                if not np.isfinite(raw).all():
                    raise ValueError(f"{key} 产生非有限预测。")
                scores.loc[test, key] = raw
                recipe = dict(id=key, horizon=h, train_days=train.date.nunique(), train_rows=len(train),
                              train_start=str(train.date.min().date()), train_end=str(train.date.max().date()),
                              last_label=str(train.label_end.max().date()), start=str(first.date()),
                              end=str(last.date()), seed=seed, features=list(FEATURES))
                path = root / "models" / "ml_rank" / f"{key}-{recipe['start']}.json"
                write_json(path, dict(**recipe, parameters=params))
                models.append(dict(**recipe, path=path.relative_to(root).as_posix(), sha256=expert_replay._sha(path)))
    active = frame.date.ge(blocks[0][0])
    if not np.isfinite(scores[active]).all(axis=None) or scores[~active].notna().any(axis=None):
        raise ValueError("滚动样本外评分覆盖与暖机窗口不符。")
    return scores.groupby(frame.date).rank(pct=True), models


def _quality(dates: pd.Series, target: pd.Series, score: pd.Series) -> dict:
    """Choose before checking future price availability. Do not refill missing winners."""
    known = target.notna()
    actual = score[known].groupby(dates).rank()
    outcome = target[known].groupby(dates).rank()
    a = actual - actual.groupby(dates).transform("mean")
    b = outcome - outcome.groupby(dates).transform("mean")
    scale = np.sqrt(a.pow(2).groupby(dates).sum() * b.pow(2).groupby(dates).sum())
    ic = (a * b).groupby(dates).sum().div(scale.where(scale > 0)).dropna()
    gain = pd.Series(2. ** _grade(target[known], dates[known]) - 1., index=target[known].index)
    position = score.groupby(dates).rank(method="first", ascending=False)
    ideal = outcome.groupby(dates).rank(method="first", ascending=False)

    def dcg(rank):
        chosen = rank[rank <= TOP]
        values = gain.reindex(chosen.index) / np.log2(1. + chosen)
        return values.groupby(dates).sum(min_count=TOP)

    best = dcg(ideal)
    ndcg = dcg(position).div(best.where(best > 0)).dropna()
    picked = target[position <= TOP]
    top = picked.groupby(dates).mean().dropna()
    return dict(days=len(ic), ic=float(ic.mean()) if len(ic) else None, ndcg_days=len(ndcg),
                ndcg=float(ndcg.mean()) if len(ndcg) else None, top_excess=float(top.mean()) if len(top) else None,
                top_missing=int(picked.isna().sum()), top_count=int(picked.count()), labeled=int(known.sum()),
                label_coverage=float(known.mean()), coverage=float(score.notna().mean()),
                unique_fraction=float(score.groupby(dates).nunique().div(score.groupby(dates).size()).mean()))


def _metrics(frame: pd.DataFrame, scores: pd.DataFrame) -> list[dict]:
    """Report held-fixed second-window results separately from rolling development fits."""
    # Ranker quality excludes warm-up days. Execution uses identical incumbent scores on those days.
    active = frame.fold.eq(DEVELOPMENT[-1])
    results = []
    for h in HORIZONS:
        for model in (["base", "ridge", "lgb", "rank"] if h in PRIMARY else ["base", "rank"]):
            name = f"{model}{h}"
            values = frame.base if model == "base" else scores[name]
            quality = _quality(frame.date[active], frame[f"y{h}"][active], values[active])
            results.append(dict(id=name, horizon=h, **quality))
    return results


def _signals(inputs, panel: pd.DataFrame, scores: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """Preserve the exact incumbent missing mask and original tape order for broker replay."""
    output = {key: {} for key in scores}
    for fold in DEVELOPMENT:
        tape, base, _ = inputs[fold]
        rows = panel.fold.eq(fold)
        expected = pd.MultiIndex.from_frame(tape.frame.loc[base.notna(), KEYS])
        keys = pd.MultiIndex.from_frame(panel.loc[rows, KEYS])
        if not keys.is_unique or len(keys) != len(expected) or not keys.isin(expected).all():
            raise ValueError("预测股票池与冻结评分股票池不符。")
        aligned = scores.loc[rows].set_axis(keys).reindex(pd.MultiIndex.from_frame(tape.frame[KEYS]))
        aligned.index = tape.frame.index
        for key in scores:
            output[key][fold] = aligned[key].fillna(base)
    return output


def run(worker, *, seed: int = 42, frame: pd.DataFrame | None = None) -> tuple[dict, dict]:
    """Save replayable models, stocks and diagnostics under the caller's development RunContext."""
    replay, inputs, _, root = worker
    frame = panel(worker) if frame is None else frame
    scores, models = _predict(frame, root, seed)
    signals = _signals(inputs, frame, scores[[f"{m}{h}" for m in ("ridge", "lgb", "rank") for h in PRIMARY]])
    rank = _metrics(frame, scores)
    path = root / "signals" / "ml_rank.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_table(path, frame[[*KEYS, "fold", "base"]].join(scores))
    receipt = root / "models" / "ml_rank" / "manifest.json"
    write_json(receipt, dict(run_id=replay.run_id, seed=seed, versions={p: version(p) for p in (
        "lightgbm", "numpy", "pandas", "scikit-learn")}, models=models, grades=list(GRADES),
        code=expert_replay._sha(Path(__file__)), top_n=TOP, warmup=WARMUP, step=STEP, periods=list(DEVELOPMENT)))
    stamp = str(frame.date.max().date())
    latest = frame.loc[frame.date.eq(frame.date.max()), "stock"]
    stocks = {s: dict(symbol=s, date=stamp, scores={str(h): float(scores.at[i, f"rank{h}"]) for h in HORIZONS})
              for i, s in latest.items()}
    summary = dict(rank=rank, stocks=stocks, horizon_days=list(HORIZONS), warmup_days=WARMUP,
                   warmup_fallback="incumbent", evaluation_fold=DEVELOPMENT[-1], score_date=stamp,
                   score_sha256=expert_replay._sha(path), manifest_sha256=expert_replay._sha(receipt),
                   training_blocks=len(list(_blocks(frame))), top_n=TOP, observations=len(frame),
                   scored_observations=int(scores.rank5.count()))
    return summary, signals
