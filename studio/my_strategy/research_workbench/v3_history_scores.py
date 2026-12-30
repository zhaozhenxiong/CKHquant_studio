"""Research-only V3 historical scores. Frozen feedback, exact trailing tapes, no account API."""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from my_strategy.core.run_context import stable_hash
from my_strategy.validation.leakage import validate_feature_label_timing

from . import latent_api, v3_native, v3_stock_scores
from . import v3_native_data as data
from . import v3_native_experts as experts
from . import v3_native_fusion as fusion
from . import v3_native_training as training
from .runner import _write_table, write_json
from .v3_stock_structure import _calendar

FIRST, LAST = "2026-05-25", "2026-12-25"
COLUMNS = [*data.KEYS, *data.PRICES, "trade_close", "amount", "feature_volume", "industry", "signal_eligible"]
PART_DAYS = 8
WORKERS = 3
OUTPUTS = ("scores", "states")


@contextmanager
def _cpu():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def _feedback(frozen):
    """Use the last 120 matured daily ICs, exactly as at the first post-validation signal."""
    keys = [*data.KEYS, "fold"]
    labels = pd.read_parquet(frozen["labels"], columns=[*keys, "end5", "y5"])
    timing = labels.loc[labels.y5.notna(), ["date", "end5"]].drop_duplicates().sort_values("date")
    if (
        timing.empty
        or timing.date.duplicated().any()
        or timing.end5.isna().any()
        or timing.end5.max() > pd.Timestamp(data.DEV_END)
        or not validate_feature_label_timing(timing, label_end_col="end5")["ok"]
    ):
        raise ValueError("冻结反馈含越界或冲突的标签。")
    timing = timing.tail(120)
    fields = [*keys, *fusion.SOURCES, *experts.CONTEXT]
    panel = pd.read_parquet(frozen["experts"], columns=fields, filters=[("date", "in", timing.date.tolist())])
    targets = labels.loc[labels.date.isin(timing.date)].reset_index(drop=True)
    if (
        not panel[keys].equals(targets[keys])
        or not panel.fold.isin(experts.CUTOFF).all()
        or panel.duplicated(data.KEYS).any()
        or not panel.date.is_monotonic_increasing
    ):
        raise ValueError("冻结反馈与专家截面未对齐。")
    values, y = panel[fusion.SOURCES].to_numpy(float), targets.y5.to_numpy(float)
    indices = panel.groupby("date", sort=False).indices
    ic = np.array([fusion._feedback(values[idx], y[idx]) for idx in indices.values()])
    context = panel.drop_duplicates("date")[experts.CONTEXT].to_numpy(float)
    return {
        "through": timing.end5.max(),
        "context": context,
        "ic": ic,
        "strength": fusion._skill(ic, np.ones(len(ic))),
        "recent": fusion._skill(ic, np.exp(-np.arange(len(ic))[::-1] / 20)),
    }


def _frozen(native, paths):
    receipt, frozen = training.read(native["training_run"])
    record = training._read(paths["training"])
    model = record["fusion"]["models"][-1]
    if (
        receipt["model_id"] != native["model_id"]
        or record["model_id"] != native["model_id"]
        or native["policy"] != v3_native._identity(native["model_id"], native["seed"])
        or record["policy"] != native["policy"]
        or record["run_id"] != native["training_run"]
        or native["seed"] != receipt["seed"]
        or native["end"] != data.DEV_END
        or model["date"] != data.VALID_START
        or model["fold"] != "oos_1"
        or model["max_label_end"] != native["gate_cutoff"]
        or model["max_label_end"] >= model["date"]
        or model["sources"] != fusion.SOURCES
        or model["features"] != experts.CONTEXT
    ):
        raise ValueError("历史评分必须使用同一冻结模型及首折已成熟门控。")
    return dict(model=model, files=frozen, **_feedback(frozen))


def _predictor(bundle):
    files = bundle["files"]
    network = training._read(files["oos_2"])
    memory = pd.read_parquet(files["oos_2_cases"])
    if (
        network["cutoff"] != data.VALID_START
        or network["memory"] != len(memory)
        or network["max_label_end"] >= network["cutoff"]
    ):
        raise ValueError("历史评分专家库越过训练边界。")
    return memory, network


def _blend(rows, state, bundle):
    day = state.date.iloc[0]
    model, cutoff = bundle["model"], bundle["through"]
    if (
        day <= cutoff
        or day <= pd.Timestamp(data.DEV_END)
        or not rows.date.eq(day).all()
        or not rows.fold.eq("live").all()
        or not rows.train_end.lt(day).all()
        or not rows.loc[rows.rag.notna(), "rag_latest_label_end"].lt(day).all()
        or rows.stock.duplicated().any()
        or state.warmup.any()
    ):
        raise ValueError("历史研究的截面日期、训练或检索边界异常。")
    x = rows[fusion.SOURCES].to_numpy(float)
    confidence = rows[fusion.CONFIDENCE].to_numpy(float)
    now = state.iloc[0][experts.CONTEXT].to_numpy(float)
    if any(np.isinf(a).any() or (a < 0).any() or (a > 1).any() for a in (x, confidence, now)):
        raise ValueError("历史专家输入或状态超出有效范围。")
    local = fusion._skill(bundle["ic"], np.exp(-5 * np.square(bundle["context"] - now).sum(axis=1)))
    prediction = v3_stock_scores._gate(model, state.iloc[0])
    scores, weights = fusion._blend(
        x,
        confidence,
        bundle["strength"],
        local,
        bundle["recent"],
        prediction,
        np.array(model["pareto"]),
        np.array(model["evolution"][-1]["weights"]),
    )
    if (
        np.isinf(scores).any()
        or np.nanmax(scores) > 1 + 1e-8
        or np.nanmin(scores) < -1e-8
        or not np.isfinite(weights).all()
        or not np.allclose(weights.sum(axis=1), 1, atol=1e-10)
        or not np.allclose(np.nansum(x * weights, axis=1), scores[:, 9], atol=1e-10)
    ):
        raise ValueError("复算总分或分项权重不一致。")
    output = np.hstack((scores, weights)).clip(0, 1)
    panel = rows.join(pd.DataFrame(output, index=rows.index, columns=[*fusion.LABELS, *fusion.WEIGHTS]))
    trace = state.assign(
        fold="live",
        feedback_days=len(bundle["ic"]),
        feedback_through=cutoff,
        fit_through=pd.Timestamp(model["max_label_end"]),
        **dict(zip(fusion.WEIGHTS, weights.mean(axis=0), strict=True)),
        **{
            "skill_" + k: 50 + 50 * np.tanh(5 * v)
            for k, v in zip(fusion.NAMES, bundle["strength"], strict=True)
        },
    )
    return panel, trace


def _clock(native, start, end):
    calendar = _calendar(native["market"]["files"]["calendar"])
    days = calendar[(calendar >= start) & (calendar <= end)]
    if not len(days) or str(days[0].date()) != start or str(days[-1].date()) != end:
        raise ValueError("复算区间的起止日期必须是已核验交易日。")
    left = calendar.get_loc(days[0]) - data.WARM + 1
    if left < 0:
        raise ValueError("复算缺少完整的 136 日预热行情。")
    return calendar[left : calendar.get_loc(days[-1]) + 1]


def _days(paths, calendar, bundle):
    """Read a small contiguous batch, then expose exactly 136 sessions to each independent calculation."""
    filters = [("date", ">=", calendar[0]), ("date", "<=", calendar[-1])]
    bars = pd.read_parquet(paths["market"], columns=COLUMNS, filters=filters)
    benchmark = pd.read_parquet(paths["benchmark"], filters=filters, columns=["date", "open", "close"])
    if not pd.DatetimeIndex(benchmark.date).equals(calendar):
        raise ValueError("复算基准日历不连续。")
    if not pd.DatetimeIndex(bars.date.unique()).equals(calendar) or not bars.date.is_monotonic_increasing:
        raise ValueError("历史原生行情存在跳日或乱序。")
    memory, network = _predictor(bundle)
    bounds = np.append(bars.date.searchsorted(calendar), len(bars))
    for i in range(data.WARM, len(calendar) + 1):
        left = i - data.WARM
        sample = bars.iloc[bounds[left] : bounds[i]].reset_index(drop=True)
        bench = benchmark.iloc[left:i].reset_index(drop=True)
        features, states = experts.features(sample, bench, live=True)
        raw = experts.infer(features, memory, network)
        yield _blend(raw, states.tail(1).reset_index(drop=True), bundle)


def compare(native: dict, paths: dict, progress=print) -> dict:
    """Read-only 12/28 parity check on the original unmodified native tape with no previous live feedback."""
    day = native["as_of"]
    if day != data.LIVE_START or native["coverage"]["prior"] != 0:
        raise ValueError("对照必须使用首个无前向反馈的原生收盘日。")
    progress("核对原始收盘日全池 14 策略、权重与排名")
    bundle = _frozen(native, paths)
    with _cpu():
        scores, states = next(_days(paths, _clock(native, day, day), bundle))
    filters = [("date", "==", pd.Timestamp(day))]
    expected = pd.read_parquet(paths["scores"], filters=filters)
    expected_state = pd.read_parquet(paths["states"], filters=filters)
    scores, expected = (x.sort_values("stock", ignore_index=True) for x in (scores, expected))
    for observed, archived in ((scores, expected), (states, expected_state)):
        pd.testing.assert_frame_equal(observed, archived, check_dtype=False, atol=1e-10, rtol=0)
    arms = list(fusion.LABELS)
    ranks = scores[arms].rank(method="first", ascending=False)
    original = expected[arms].rank(method="first", ascending=False)
    if not ranks.equals(original) or len(scores) != native["coverage"]["live"]:
        raise ValueError("复算与原生封存的全池排名或样本数不符。")
    return {
        "verified": True,
        "date": day,
        "rows": len(scores),
        "strategies": len(arms),
        "rank_mismatches": 0,
        "max_abs_error": float((scores[arms] - expected[arms]).abs().max().max()),
    }


def _part(job):
    paths, calendar, bundle, slot, key = job
    done = slot / "receipt.json"
    if done.is_file():
        saved = latent_api._read(done)
        if saved.get("key") != key or any(
            saved["files"][name] != data.sha(slot / (name + ".parquet")) for name in OUTPUTS
        ):
            raise ValueError("历史评分断点与本次输入不符或文件被改动。")
        return saved
    slot.mkdir(parents=True, exist_ok=True)
    with _cpu():
        rows = list(_days(paths, calendar, bundle))
    files = {}
    for name, tables in zip(OUTPUTS, zip(*rows, strict=True), strict=True):
        path = slot / (name + ".parquet")
        _write_table(path, pd.concat(tables, ignore_index=True))
        files[name] = data.sha(path)
    summary = {
        "key": key,
        "sessions": len(rows),
        "rows": sum(len(x) for x, _ in rows),
        "files": files,
        "scored": {k: sum(int(x[k].count()) for x, _ in rows) for k in fusion.LABELS},
    }
    write_json(done, summary)
    return summary


def _join(dest, jobs, receipts, name, schema):
    target = dest / (name + ".parquet")
    tmp = target.with_suffix(".parquet.tmp")
    with pq.ParquetWriter(tmp, schema, compression="snappy") as writer:
        for (_, _, _, slot, _), receipt in zip(jobs, receipts, strict=True):
            path = slot / target.name
            if data.sha(path) != receipt["files"][name]:
                raise ValueError("复算合并时发现分片被替换。")
            table = pq.read_table(path)
            if (
                table.num_rows != receipt["rows" if name == "scores" else "sessions"]
                or table.column_names != schema.names
            ):
                raise ValueError("复算分片字段或记录数量不符。")
            writer.write_table(table.cast(schema))
    digest = data.sha(tmp)
    if target.exists():
        if data.sha(target) != digest:
            raise FileExistsError(f"不覆盖已有的历史复算文件 {target.name}。")
        tmp.unlink()
    else:
        tmp.replace(target)
    return digest


def _identity(native, paths):
    return stable_hash(
        {
            "native": native["run_id"],
            "policy": native["policy"],
            "model": native["model_id"],
            "code": stable_hash(Path(__file__).read_text(encoding="utf-8-sig")),
            "inputs": {k: data.sha(paths[k]) for k in ("market", "benchmark", "training")},
        }
    )


def build(native: dict, paths: dict, dest: Path, start=FIRST, end=LAST, progress=print) -> dict:
    """Write only the requested historical days into an isolated RunContext, resuming verified batches."""
    if not FIRST <= start <= end <= LAST or end >= native["as_of"]:
        raise ValueError("历史复算仅允许在原生验证结束后、首个封存收盘日前。")
    dest = Path(dest)
    for name in OUTPUTS:
        if paths[name].resolve() == (dest / (name + ".parquet")).resolve():
            raise ValueError("复算不得覆盖原生信号或状态。")
    calendar = _clock(native, start, end)
    sessions = calendar[data.WARM - 1 :]
    progress(f"核验冻结专家、门控及 {len(sessions)} 日全市场窗口")
    bundle = _frozen(native, paths)
    identity = _identity(native, paths)
    jobs = []
    for i in range(0, len(sessions), PART_DAYS):
        part = calendar[i : i + PART_DAYS + data.WARM - 1]
        begin, finish = str(part[data.WARM - 1].date()), str(part[-1].date())
        slot = dest / "score_parts" / f"{begin}_{finish}"
        jobs.append((paths, part, bundle, slot, stable_hash([identity, begin, finish])))
    if len(jobs) == 1 or WORKERS == 1 or getattr(sys.modules["__main__"], "__file__", None) == "<stdin>":
        receipts = []
        for job in jobs:
            receipts.append(_part(job))
            progress(f"历史全池评分 {len(receipts)}/{len(jobs)} · {job[1][-1].date()}")
    else:
        with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
            receipts = []
            for result in pool.map(_part, jobs):
                receipts.append(result)
                progress(
                    f"历史全池评分 {len(receipts)}/{len(jobs)} · {jobs[len(receipts) - 1][1][-1].date()}"
                )
    if identity != _identity(native, paths):
        raise ValueError("复算过程中输入发生变化。")
    progress("合并复算分片并复核哈希")
    files = {k: _join(dest, jobs, receipts, k, pq.read_schema(paths[k])) for k in OUTPUTS}
    states = pd.read_parquet(dest / "states.parquet")
    if (
        not pd.DatetimeIndex(states.date).equals(sessions)
        or not states.fold.eq("live").all()
        or not states.feedback_through.eq(bundle["through"]).all()
        or not states.fit_through.lt(states.date).all()
        or not states.feedback_through.lt(states.date).all()
    ):
        raise ValueError("合并后评分日历或成熟边界不一致。")
    return {
        "start": start,
        "end": end,
        "sessions": len(sessions),
        "rows": sum(r["rows"] for r in receipts),
        "scored": {k: sum(r["scored"][k] for r in receipts) for k in fusion.LABELS},
        "feedback_days": len(bundle["ic"]),
        "feedback_through": str(bundle["through"].date()),
        "fit_through": bundle["model"]["max_label_end"],
        "source": identity,
        "files": files,
        "policy": native["policy"],
        "warmup": data.WARM,
        "prior": 0,
        "research_only": True,
        "publication_allowed": False,
    }
