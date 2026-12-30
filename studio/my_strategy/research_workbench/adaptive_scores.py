"""Generate point-in-time expert, strategy and market scores. Read no future evaluation windows."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead

from . import (
    adaptive_fusion as fusion,
)
from . import (
    adaptive_inputs as inputs,
)
from . import (
    adaptive_market,
    factor_library,
    latent_api,
    ml_policy,
    ml_rank,
    moe_gate,
    v2_center,
)
from .runner import _write_table, write_json

KEYS = inputs.KEYS
WEIGHTS = ["w_" + key for key in (*fusion.NAMES, "base")]
SCORE_HOME = inputs.HOME / "scores"
FIELDS = [*fusion.SOURCES, *moe_gate.FEATURES]


def implementation() -> dict:
    return {
        Path(m.__file__).name: inputs.sha(Path(m.__file__))
        for m in (inputs, adaptive_market, fusion, factor_library, ml_policy, moe_gate)
    } | {
        "adaptive_scores.py": inputs.sha(Path(__file__)),
        "builder_dependencies": inputs.builder_code(),
        "versions": {name: version(name) for name in ("pandas", "numpy", "torch", "scikit-learn", "lightgbm")},
    }


def policy_id(source: dict) -> str:
    return stable_hash(
        {
            "package": source["package_id"],
            "center": source["center"],
            "frozen": source["frozen"],
            "code": implementation(),
            "arm": "A18",
            "seed": 42,
        }
    )


def features(frame, market, benchmark):
    market = market.sort_values(KEYS, ignore_index=True)
    factors, states = factor_library.build(market, benchmark)
    cols = ["date", "stock", "industry", "close"]
    panel = inputs.join_exact(
        frame.drop(columns=["close", "breadth"], errors="ignore"), market[cols].join(factors)
    )
    states = states.loc[states.date.isin(frame.date)]
    panel = panel.merge(states, on="date", validate="many_to_one", how="left")
    if panel.state.isna().any() or panel.close.isna().any() or panel.warmup.any():
        raise ValueError("当日行情、因子预热或市场状态不完整。")
    return panel.sort_values(KEYS, ignore_index=True)


def _tree(frame: pd.DataFrame, folder: Path) -> pd.Series:
    """An independent five-session tree comparator, trained on the first fold only."""
    import lightgbm as lgb

    if not validate_feature_columns_no_lookahead(FIELDS, label_columns=["y5", "end5"])["ok"]:
        raise ValueError("树模型特征含未来字段。")
    valid = frame.fold.eq("oos_2")
    cutoff = frame.loc[valid, "date"].min()
    train = frame.fold.eq("oos_1") & frame.end5.lt(cutoff) & frame.y5.notna()
    target = frame.loc[train, "y5"]
    if not len(target) or not np.isfinite(target).all():
        raise ValueError("树模型缺少已成熟标签。")
    dates = frame.loc[train, "date"]
    weights = 1 / dates.map(dates.value_counts())
    dataset = lgb.Dataset(frame.loc[train, FIELDS], label=target, weight=weights / weights.mean())
    params = ml_rank.TREE | {"objective": "regression", "seed": 42}
    model = lgb.train(params, dataset, num_boost_round=ml_rank.ITERATIONS)
    write_json(
        folder / "adaptive_tree.json",
        {
            "features": FIELDS,
            "params": params,
            "train": int(train.sum()),
            "max_label": str(frame.loc[train, "end5"].max()),
            "model": model.model_to_string(),
        },
    )
    scores = frame.base.copy()
    predict = ~frame.fold.eq("oos_1")
    raw = pd.Series(model.predict(frame.loc[predict, FIELDS], num_threads=3), index=frame.index[predict])
    scores.loc[predict] = raw.groupby(frame.date).rank(pct=True)
    return scores


def _prior(policy, day, prices, benchmark):
    """Only archived closes already observed by this policy can supply new feedback."""
    observations = []
    for index in sorted((SCORE_HOME / policy).glob("????-??-??.json")):
        if index.stem >= day:
            continue
        prev = latent_api._read(index)
        if prev["policy"] != policy or prev["as_of"] != index.stem:
            raise ValueError("此前的收盘评分身份冲突。")
        root = latent_api._run_folder(prev["run_id"])
        if prev.get("status") != "completed" or prev != latent_api._read(root / "status.json"):
            raise ValueError("历史评分快照缺少完成凭证。")
        observations.append(
            pd.read_parquet(
                v2_center._verified(root, "signals/close.parquet", prev["files"]["signals/close.parquet"])
            )
        )
        if observations[-1].empty or not observations[-1].date.eq(pd.Timestamp(index.stem)).all():
            raise ValueError("此前的收盘评分日期与清单不符。")
    if not observations:
        return []
    prior = pd.concat(observations, ignore_index=True)
    if not {"has_trade_price", "trade_open", "volume"}.issubset(prices):
        raise ValueError("缺少实际可成交标记、未复权开盘价或成交量。")
    prices = prices.set_index(KEYS)
    # Use only actual dated opens. Do not roll a missing quote forward.
    bench = benchmark.set_index("date").open
    if not prior.date.isin(bench.index).all():
        raise ValueError("历史观察超过当前真实开盘价面板，需重新核验来源。")
    ml_rank._labels(prior, prices, bench)
    return [prior]


def compute(paths, root, source, policy):
    dev = pd.read_parquet(paths["dev"])
    for h in (5, 14):
        ml_rank._target(dev, h)
    frame = features(dev, pd.read_parquet(paths["prices"]), pd.read_parquet(paths["bench"]))
    market, benchmark = pd.read_parquet(paths["close_prices"]), pd.read_parquet(paths["close_bench"])
    close = features(pd.read_parquet(paths["close"]), market, benchmark)
    if not close.date.eq(pd.Timestamp(source["as_of"])).all() or close.date.min() <= frame.date.max():
        raise ValueError("收盘与开发窗口重叠或日期错误。")
    _write_table(root / "signals" / "close.parquet", close)
    prior = _prior(policy, source["as_of"], market, benchmark)
    panel = pd.concat([frame, *prior, close], ignore_index=True)
    print("计算八类因子与三路专家门控", len(panel), flush=True)
    scores, trace = fusion.run(panel, model_dir=root / "models")
    scores["A0"] = panel.base
    scores["A1"] = panel.multi_v2
    scores["A2"] = panel.knn_v2
    scores["A3"] = panel.rag_rank
    scores["A6"] = panel.regime
    scores["A7"], _ = ml_policy.hedge(panel, source["portfolio"]["top_n"])
    scores["A19"] = scores.A18
    print("验证条件近邻与独立树模型", flush=True)
    knn = adaptive_market.conditional_knn(panel)
    scores["KnnState"] = knn
    scores["LightGBM"] = _tree(panel, root / "models")
    # Preserve the current RAG budget while holding the other two arms explicit.
    params = source["params"]
    r = panel.rag.notna().astype(float) * (params["rag_weight_pct"] / 100)
    k = params["knn_weight_pct"] / 100
    scores["MultiSwap"] = (k * panel.knn + (1 - k) * panel.multi_v2) * (1 - r) + panel.rag.fillna(0) * r
    scores["KnnAdd"] = (0.8 * panel.multi + 0.2 * panel.knn_v2) * (1 - r) + panel.rag.fillna(0) * r
    candidates = [name for name in scores if not name.startswith("w_")]
    for name in candidates:
        values = scores[name]
        if not values.dropna().between(0, 1).all() or (name != "A3" and values.isna().any()):
            raise ValueError(f"候选评分非法或缺失 {name}")
    verify_weights(panel, scores)
    lookup = panel.drop_duplicates("date").set_index("date")
    history = []
    available = panel.loc[panel.y5.notna(), "end5"].drop_duplicates().sort_values()
    for item in trace:
        row = lookup.loc[pd.Timestamp(item["date"])]
        values = {
            k: row[k]
            for k in (
                *factor_library.DIMENSIONS,
                *factor_library.PROBABILITIES,
                "anomaly",
                "state",
                "risk",
                "fold",
            )
        }
        item["weights"]["base"] = item["base_weight"]
        bound = available.loc[available.lt(pd.Timestamp(item["date"]))]
        item["feedback_through"] = str(bound.iloc[-1].date()) if len(bound) else None
        history.append({**item, **values})
    _write_table(root / "signals" / "panel.parquet", panel)
    _write_table(root / "signals" / "scores.parquet", panel[KEYS].join(scores))
    write_json(
        root / "reports" / "trajectory.json",
        {
            "history": history,
            "candidates": candidates,
            "conditional": knn.attrs["audit"],
            "coverage": {
                "development": len(frame),
                "live": len(close),
                "rag_scored": int(close.rag_rank.notna().sum()),
                "prior": sum(map(len, prior)),
            },
        },
    )


def verify_weights(panel, scores):
    weights = scores[WEIGHTS].to_numpy(dtype=float)
    values = panel[[*fusion.SOURCES, "base"]].to_numpy(dtype=float)
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-9)
        or (weights[~np.isfinite(values)] != 0).any()
        or not np.allclose(np.sum(weights * np.nan_to_num(values), axis=1), scores.A18, atol=1e-9, rtol=0)
    ):
        raise ValueError("A18 权重、证据或逐股贡献不能对账。")


def prepare(source: dict, snapshot: dict) -> dict:
    if any(source.get(k) != v for k, v in snapshot["config"]["source"].items()):
        raise ValueError("收盘面板版本与任务不一致。")
    policy = policy_id(source)
    index = SCORE_HOME / policy / (source["as_of"] + ".json")
    index.parent.mkdir(exist_ok=True, parents=True)
    config = {
        "source": source,
        "snapshot": snapshot["run_id"],
        "inputs": stable_hash(snapshot),
        "policy": policy,
        "code": implementation(),
        "seed": 42,
        "research_only": True,
    }
    if index.exists():
        receipt = latent_api._read(index)
        if receipt["config_hash"] != stable_hash(config):
            raise ValueError("同日冻结来源发生变化，拒绝覆盖原评分。")
        load(receipt)
        return receipt
    ctx = create_run_context(
        task="adaptive-scores", as_of_date=source["as_of"], config=config, data_version=stable_hash(snapshot)
    )
    root = ctx.run_dir()
    print(ctx.run_id, flush=True)
    try:
        compute(inputs.load_paths(snapshot, snapshot["config"]["source"]), root, source, policy)
        if implementation() != config["code"] or inputs.binding() != snapshot["config"]["source"]:
            raise ValueError("研究实现或正式账户在计算期间变化。")
        files = {
            p.relative_to(root).as_posix(): inputs.sha(p)
            for folder in ("signals", "models", "reports")
            for p in (root / folder).glob("*")
            if p.is_file()
        }
        receipt = {
            "run_id": ctx.run_id,
            "status": "completed",
            "policy": policy,
            "as_of": source["as_of"],
            "files": files,
            "config_hash": stable_hash(config),
        }
        write_json(root / "status.json", receipt)
        write_json(index, receipt)
        return receipt
    except Exception as exc:
        write_json(root / "status.json", {"status": "failed", "reason": str(exc), "run_id": ctx.run_id})
        raise


def load(receipt):
    root = latent_api._run_folder(receipt["run_id"])
    config = latent_api._read(root / "metadata.json")["config"]
    required = {
        "signals/close.parquet",
        "signals/panel.parquet",
        "signals/scores.parquet",
        "reports/trajectory.json",
        "models/adaptive_fusion.json",
        "models/adaptive_tree.json",
    }
    if (
        receipt["status"] != "completed"
        or receipt != latent_api._read(root / "status.json")
        or not required.issubset(receipt["files"])
        or stable_hash(config) != receipt["config_hash"]
        or config["policy"] != receipt["policy"]
        or config["source"]["as_of"] != receipt["as_of"]
        or not config["research_only"]
    ):
        raise ValueError("评分运行未完成或回执不匹配。")
    return {key: v2_center._verified(root, key, digest) for key, digest in receipt["files"].items()}


def generate(source):
    snapshot = inputs.prepare(source)
    with inputs.read_only_registry():
        record, _ = inputs.flexible_study._model(None)
    info = dict(source, params=record["selected"]["params"], portfolio=record["selected"]["portfolio"])
    return prepare(info, snapshot)


if __name__ == "__main__":
    print(generate(inputs.binding())["run_id"])
