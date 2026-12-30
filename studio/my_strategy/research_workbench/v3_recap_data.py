"""Continuous V3 research inputs. Preserve each stock page's sealed as-of scores."""

from __future__ import annotations

import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash

from . import v3_engine as engine
from . import v3_evidence_data as evidence
from . import v3_evidence_view as proofs
from . import v3_history as history
from . import v3_runtime as rt
from . import v3_stock as stock
from . import v3_stock_structure as chart
from .runner import write_json

HOME = rt.ARTIFACT_ROOT / "v3_recap"
INDEX = HOME / "current.json"
TASK = "v3-recap"
KEYS = engine.KEYS
TABLES = ("scores", "market", "states", "benchmark", "status", "roster", "warnings")
FLAGS = {"research_only": True, "publication_allowed": False, "forward": False}


@lru_cache(maxsize=1)
def implementation():
    """Bind checkpoints to the code of the running release, including execution and outcome labels."""
    modules = ("v3_recap_data", "v3_recap_replay", "v3_recap_outcomes", "v3_evidence_replay")
    return stable_hash(
        {
            "strategy": engine.strategy_id(),
            "research": {k: rt.checksum(Path(__file__).with_name(k + ".py")) for k in modules},
        }
    )


def paths(root: Path) -> dict[str, Path]:
    base = root / "data_snapshots"
    return {**{key: base / (key + ".parquet") for key in TABLES}, "training": base / "training.json"}


def linked(report, receipt):
    """Require exact account day, native model and historical version for all reads."""
    return (
        receipt.get("account") == report["run_id"]
        and receipt.get("native") == report["native_run"]
        and receipt.get("as_of") == report["date"]
        and receipt.get("data_code") == implementation()
        and receipt.get("history_run") == history._json(history.INDEX)["run_id"]
        and receipt.get("history_digest") == rt.checksum(history.INDEX)
        and all(receipt.get(k) is v for k, v in FLAGS.items())
    )


def _verify(path, digest):
    st = path.stat()
    history._verified(path, digest, st.st_mtime_ns, st.st_size, st.st_ino)


def load(run):
    root = rt.folder(run)
    if "-v3-recap-" not in root.name:
        raise ValueError("无效的连续复盘版本。")
    receipt = history._json(root / "reports/input.json")
    if receipt["run_id"] != run or any(receipt.get(k) is not v for k, v in FLAGS.items()):
        raise ValueError("复盘输入未隔离。")
    files = paths(root)
    for k, path in files.items():
        _verify(path, receipt["files"][k])
    return receipt, files


def _validate(scores, states, days):
    if (
        not days.is_monotonic_increasing
        or days.has_duplicates
        or len(days) < 2
        or not pd.DatetimeIndex(states.date).equals(days)
        or not pd.DatetimeIndex(scores.date.unique()).equals(days)
        or scores.duplicated(KEYS).any()
        or scores[KEYS].isna().any(axis=None)
        or states.state.isna().any()
    ):
        raise ValueError("复盘交易日缺失、顺序异常或证券日重复。")
    if (
        not scores.train_end.lt(scores.date).all()
        or (scores.rag.notna() & ~scores.rag_latest_label_end.lt(scores.date)).any()
        or (states.feedback_days.gt(0) & states.feedback_through.isna()).any()
        or scores.loc[scores["V3-14"].notna(), "date"]
        .isin(states.loc[states.fit_through.isna(), "date"])
        .any()
        or any(states[k].ge(states.date).any() for k in ("fit_through", "feedback_through"))
    ):
        raise ValueError("复盘训练、检索或反馈日期越界。")
    for arm in engine.ARMS:
        v = scores[arm].dropna()
        if not v.between(0, 1).all():
            raise ValueError("历史评分越界 " + arm)
    if not scores.groupby("date").state.nunique().eq(1).all() or not scores.drop_duplicates(
        "date"
    ).state.reset_index(drop=True).equals(states.state.reset_index(drop=True)):
        raise ValueError("日内行情状态不一致。")


def _previous(report, config):
    """Only append to a fully verified immediately preceding research snapshot."""
    if not INDEX.exists():
        return None
    pointer = history._json(INDEX)
    if pointer["account"] != report.get("previous_run"):
        return None
    _verify(rt.folder(pointer["run_id"]) / "reports/input.json", pointer["input_sha256"])
    receipt, source = load(pointer["run_id"])
    if not all(receipt.get(k) == config[k] for k in ("history_digest", "model_id", "policy", "data_code")):
        return None
    return receipt, source


def prepare(report, progress=print):
    n, latest = stock._load(report)
    digest = rt.checksum(history.INDEX)
    overlay = history.active(n)
    if not overlay:
        raise ValueError("当前模型没有匹配的、已核验的历史评分。")
    doc, past = overlay
    detail = proofs.load(doc)
    if not detail or not detail["risk"]["research_only"]:
        raise ValueError("缺少行情核验证据。")
    config = dict(
        account=report["run_id"],
        native=n["run_id"],
        as_of=report["date"],
        model_id=n["model_id"],
        policy=n["policy"],
        history_run=doc["run_id"],
        history_digest=digest,
        data_code=implementation(),
        start=n["start"],
        calendar=doc["calendar"],
        **FLAGS,
    )
    old = _previous(report, config)
    first = pd.Timestamp(n["start"])
    end = pd.Timestamp(report["date"])
    clock = chart._calendar(doc["calendar"])
    days = clock[(clock >= first) & (clock <= end)]
    if days[0] != first or days[-1] != end:
        raise ValueError("行情首尾与日历不符。")
    live = []
    for item in [report] if old else [*reversed(list(stock._previous_reports(report, doc["as_of"]))), report]:
        if item["date"] < doc["as_of"]:
            continue
        day = pd.Timestamp(item["date"])
        a, one = (n, latest) if item is report else stock._load(item)
        if a["policy"] != n["policy"] or a["model_id"] != n["model_id"]:
            raise ValueError("跨模型版本需要单独封存，禁止静默混用。")
        live.append((day, one, "live" if a["on_time"] else "recalculated", a["run_id"]))
    if old:
        prev, original = old
        if days[-2] != pd.Timestamp(prev["as_of"]):
            raise ValueError("上一版复盘不是相邻交易日。")
        config["parent"] = prev["run_id"]
    ctx = create_run_context(
        task=TASK, as_of_date=n["as_of"], config=config, seed=n["seed"], data_version=stable_hash(config)
    )
    root = ctx.run_dir()
    out = paths(root)
    progress("连续复盘 " + ctx.run_id)
    upper = pd.Timestamp(doc["scoring"]["end"])
    dev_end = pd.Timestamp(n["end"])
    for k in ("states", "scores", "benchmark", "status", "market"):
        if old:
            chunks = [pd.read_parquet(original[k])]
        elif k in ("states", "scores"):
            base = pd.read_parquet(latest[k], filters=[("date", "<=", dev_end)])
            mid = pd.read_parquet(past[k], filters=[("date", ">", dev_end), ("date", "<=", upper)])
            if k == "states":
                base["origin"] = base.fold
                mid["origin"] = "backfill"
                base["source_run"] = n["run_id"]
                mid["source_run"] = doc["run_id"]
            chunks = [base, mid]
        else:
            filters = [("date", "<=", upper)]
            if k == "benchmark":
                filters.append(("date", ">=", first))
            chunks = [pd.read_parquet(past[k], filters=filters)]
        for stamp, one, origin, run in live:
            item = pd.read_parquet(one[k], filters=[("date", "=", stamp)])
            if k == "states":
                item = item.assign(origin=origin, source_run=run)
            chunks.append(item)
        df = pd.concat(chunks, ignore_index=True)
        del chunks
        keys = KEYS if k in ("market", "scores", "status") else ["date"]
        df.sort_values(keys, ignore_index=True, inplace=True)
        if df.duplicated(keys).any():
            raise ValueError("重复记录 " + k)
        if k == "states":
            states = df
        if k == "scores":
            _validate(df, states, days)
            scored = df.groupby("date")[list(engine.ARMS)].count()
            if len(scored) != len(days):
                raise ValueError("缺少评分日期。")
            keys_scored = pd.MultiIndex.from_frame(df[KEYS])
        if k == "benchmark" and (
            not pd.DatetimeIndex(df.date).equals(days)
            or not np.isfinite(df.benchmark).all()
            or df.benchmark.le(-1).any()
        ):
            raise ValueError("基准行情不完整。")
        if k == "market":
            if not pd.DatetimeIndex(df.loc[df.date.ge(first), "date"].unique()).equals(days):
                raise ValueError("交易行情缺日。")
            ids = pd.MultiIndex.from_frame(df[KEYS])
            if not keys_scored.isin(ids).all():
                raise ValueError("股票评分缺少当日行情。")
            # Repaired prices do not retroactively grant admission to the original model pool.
            df["signal_eligible"] = df.signal_eligible & ids.isin(keys_scored)
            if not df.loc[df.signal_eligible, "has_trade_price"].all():
                raise ValueError("评分证券缺少成交价。")
            del ids, keys_scored
        df.to_parquet(out[k], index=False, row_group_size=12288)
        progress(k + " " + str(len(df)))
        del df
    for k in ("training", "roster"):
        shutil.copyfile(latest[k], out[k])
    warning_file = evidence.folder(doc["extension"]["batch"]) / "warnings/warnings.parquet"
    _verify(warning_file, history._json(warning_file.parent / "receipt.json")["files"][warning_file.name])
    warnings = pd.read_parquet(warning_file, filters=[("date", ">=", first), ("date", "<=", end)])
    warnings.sort_values(KEYS, inplace=True, ignore_index=True)
    warnings.to_parquet(out["warnings"], index=False, row_group_size=12288)
    if not linked(report, config):
        raise ValueError("生成期间历史版本已变化。")
    receipt = {
        **config,
        "run_id": ctx.run_id,
        "sessions": len(days),
        "valid_days": scored.gt(0).sum().to_dict(),
        "rows": scored.sum().to_dict(),
        "warning_through": detail["through"],
        "files": {k: rt.checksum(path) for k, path in out.items()},
    }
    write_json(root / "reports/input.json", receipt)
    return receipt
