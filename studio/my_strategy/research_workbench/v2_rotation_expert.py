"""Freeze and replay the P7 250-session multimodal expert without changing online KNN."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.validation import v2_experts as checks
from . import expert_replay, v2_experts as v2
from .runner import write_json

FEATURES = [*v2.LOCAL, *v2.MACRO_FEATURES]
TREE = {**v2.TREE, "seed": 42}


def load_panel(source: dict) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Load eligible rows from the sealed standard source, using only approved same-day releases."""
    folder, _, config = expert_replay._source(source["source_run_id"])
    files, digest = expert_replay._data_files(folder, config)
    macro_path = expert_replay._file(expert_replay.latent_api._run_folder(config["overseas_run_id"]),
                                     "data_snapshots/overseas.parquet")
    if (source["mode"] != "standard" or source["market_sources"] != digest
            or expert_replay._sha(expert_replay._file(folder, "config/study.json")) != source["source_config_sha256"]
            or expert_replay._sha(expert_replay._report_path(folder)) != source["source_sha256"]
            or expert_replay._sha(macro_path) != config["sources"]["overseas"]["sha256"]):
        raise ValueError("四批轮动普通专家、行情或宏观来源与封存摘要不符。")
    sessions = pd.DatetimeIndex(pd.read_parquet(files["benchmark.parquet"], columns=["date"]).date)
    macro = pd.read_parquet(macro_path, columns=[
        "date", *v2.MACRO_FEATURES, "fomc_availability_basis", "fomc_available_at", "cutoff_at"]).set_index("date")
    approved = checks.approved_macro(macro, v2.MACRO_FEATURES)
    frame = pd.read_parquet(files["panel.parquet"], filters=[("signal_eligible", "=", True)],
                            columns=[*v2.KEYS, "trade_date", "label_end", "target", *v2.LOCAL])
    frame = frame.sort_values(v2.KEYS, ignore_index=True).join(approved, on="date", validate="many_to_one")
    checks.check_panel(frame, sessions, v2.LOCAL)
    if frame.date.iloc[-1] != sessions[-1]:
        raise ValueError("四批轮动输入缺少末日合格股票。")
    return frame, sessions


def fit_tree(panel: pd.DataFrame, sessions: pd.DatetimeIndex, first: pd.Timestamp) -> tuple[object, dict]:
    """Reproduce the v2 250d tree using only D5 labels mature before the first forecast."""
    import lightgbm as lgb

    train = panel.loc[panel.label_end.lt(first) & panel.target.notna()].iloc[::-1]
    checks.check_training(train, first)
    offsets = sessions.get_indexer(train.date)
    if (offsets < 0).any() or not train.date.is_monotonic_decreasing:
        raise ValueError("四批轮动训练日期与交易日历不一致。")
    size = int(np.searchsorted(offsets[0] - offsets, v2.HISTORY["250d"]))
    train = train.iloc[:size]
    data = lgb.Dataset(train[FEATURES].astype("float32"), label=train.target.to_numpy(dtype=np.float32))
    tree = lgb.train(TREE, data, num_boost_round=v2.ITERATIONS)
    return tree, {"max_label_end": str(train.label_end.max().date()), "last_train_signal": str(train.date.iloc[0].date()),
                  "first_train_signal": str(train.date.iloc[-1].date()), "train_rows": size,
                  "actual_sessions": int(offsets[0] - offsets[size - 1]) + 1}


def rank(tree, frame: pd.DataFrame) -> pd.Series:
    """Rank the entire eligible cross section independently for each close, matching v2 publication."""
    if frame.empty or frame.duplicated(v2.KEYS).any() or not np.isfinite(frame[list(v2.LOCAL)]).all(axis=None):
        raise ValueError("四批轮动特征为空、重复或缺少本地特征。")
    scores = tree.predict(frame[FEATURES], num_threads=TREE["num_threads"])
    if not np.isfinite(scores).all():
        raise ValueError("四批轮动多模态预测有无效值。")
    return pd.Series(scores, index=frame.index).groupby(frame.date, sort=False).rank(pct=True).astype("float32")


def freeze(source: dict, folder: Path) -> dict:
    """Persist a fresh tree for signals strictly after the archived data cutoff."""
    import lightgbm as lgb

    path = folder.resolve() / "rotation-250d.json"
    if path.exists():
        raise FileExistsError(path)
    frame, sessions = load_panel(source)
    through = sessions[-1]
    tree, fit = fit_tree(frame, sessions, through + pd.Timedelta(days=1))
    valid = frame.loc[frame[list(v2.MACRO_FEATURES)].notna().all(axis=1), "date"]
    identity = {**fit, "source_run_id": source["source_run_id"], "market_sources": source["market_sources"],
                "through": str(through.date()), "macro_through": str(valid.max().date()) if len(valid) else None,
                "macro_policy": "approved_same_day_only_missing_as_nan", "features": FEATURES,
                "params": TREE, "iterations": v2.ITERATIONS, "lightgbm": lgb.__version__}
    write_json(path, {"identity": identity, "model": tree.model_to_string()})
    return {**identity, "path": str(path), "sha256": expert_replay._sha(path)}


def apply(inputs, history: pd.DataFrame, predictions: pd.DataFrame, sessions: pd.DatetimeIndex,
          receipt: dict) -> pd.DataFrame:
    """Replace only multimodal ranks in the pinned KNN forecast for new, complete cross sections."""
    import lightgbm as lgb

    path = Path(receipt["path"])
    if (not path.is_absolute() or not path.is_file() or expert_replay._sha(path) != receipt["sha256"]
            or inputs.identity["source_run_id"] != receipt["source_run_id"]
            or inputs.identity["datasets"] != receipt["market_sources"]):
        raise ValueError("四批轮动模型或预测来源与封存版本不同。")
    saved = expert_replay.latent_api._read(path)
    if (saved["identity"] != {k: v for k, v in receipt.items() if k not in ("sha256", "path")}
            or receipt["features"] != FEATURES or receipt["lightgbm"] != lgb.__version__
            or sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique
            or sessions[0] <= pd.Timestamp(receipt["through"]) or sessions[0] <= pd.Timestamp(receipt["max_label_end"])):
        raise ValueError("四批轮动模型版本或预测时点无效。")
    rows = history.loc[history.date.isin(sessions) & history.signal_eligible.eq(True), [*v2.KEYS, *v2.LOCAL]]
    if (len(rows) != len(predictions) or predictions.duplicated(v2.KEYS).any() or rows.duplicated(v2.KEYS).any()
            or not sessions.isin(rows.date).all() or not predictions.knn_rank.between(0, 1, inclusive="right").all()):
        raise ValueError("新增多模态股票日与原 KNN 有效评分不一致。")
    frame = predictions[v2.KEYS].join(rows.set_index(v2.KEYS), on=v2.KEYS, validate="one_to_one")
    # The sealed overseas snapshot does not extend beyond this source. Never forward-fill a release.
    frame[list(v2.MACRO_FEATURES)] = np.nan
    tree = lgb.Booster(model_str=saved["model"])
    return predictions.assign(multimodal_rank=rank(tree, frame).astype(float))
