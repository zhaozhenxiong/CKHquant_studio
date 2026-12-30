"""Standalone, retrospective price audit and paired research replay. Reads never launch a job."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from functools import lru_cache
import json
import logging
from pathlib import Path
import re

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, DATA_ROOT
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant import execution
from my_strategy.latent_quant.runner import _verify_ledger
from my_strategy.validation.leakage import validate_feature_columns_no_lookahead
from . import expert_full_data, price_repair_inputs as evidence, training_snapshot
from .runner import write_json

LOG = logging.getLogger(__name__)
INDEX = ARTIFACT_ROOT / "price_repair" / "latest.json"
TASK = "price-repair-study"
REPORT = "reports/price_repair.json"
SERIES = "signals/daily_scores.parquet"
POLICY = execution.Strategy(selection_mode="cross_sectional_rank", min_score=None)
LABEL = "短期动量与低波动 · 独立研究"
DETAIL = "同日合格全池按近 5 日涨幅和近 20 日低波动的百分位各占一半，得分相同按代码升序。"
LIMITS = ["仅供历史研究，未写入原始仓、冻结评分或策略别名。",
          "报价与复权因子来自事后归档，按交易日与生效日对齐。缺少逐条发布时间，无法证明当日已发布。",
          "独立规则未使用未来标签，不能代替现任策略、研究最优或独立确认结果。"]


def _rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Rank eligible observations within the close. No labels or parameters estimated from later dates."""
    x = frame.loc[frame.signal_eligible, ["date", "stock", "return_5d", "volatility_20d"]].copy()
    if x.empty or not np.isfinite(x[["return_5d", "volatility_20d"]].to_numpy(dtype=float)).all():
        raise ValueError("合格池无可用研究分或存在无效特征。")
    x = x.sort_values(["date", "stock"])
    groups = x.groupby("date", sort=False)
    x["score"] = (groups.return_5d.rank(pct=True) + groups.volatility_20d.rank(pct=True, ascending=False)) / 2
    x["rank"] = x.groupby("date").score.rank(method="first", ascending=False).astype(int)
    x["pool_size"] = groups.stock.transform("size")
    return x[["score", "rank", "pool_size"]]


def _save(root: Path, name: str, frame: pd.DataFrame) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    frame.to_parquet(tmp, index=False, compression="zstd", row_group_size=8192 if name == SERIES else 65536)
    tmp.replace(path)
    return evidence.digest(path)


def _replay(context, frame, days, folder, arm, hashes):
    from .expert_lifecycle_checks import risk_constraints

    roster = pd.read_parquet(folder / "roster.parquet").set_index("stock")
    market = pd.read_parquet(folder / "market_status.parquet")
    bench = pd.read_parquet(folder / "benchmark.parquet").set_index("date").daily_return.reindex(days)
    if not np.isfinite(bench).all():
        raise ValueError("沪深300日历与研究窗口不符。")
    account = execution.simulate(frame, frame.score, days, bench, run_id=context.run_id, strategy=POLICY,
                                 market_status=market, roster=roster)
    checks = _verify_ledger(account, days)
    checks["risk_verified"] = risk_constraints(account, POLICY)["verified"]
    if not all(checks.values()):
        raise ValueError("研究回放账本不一致。")
    for table in ("daily", "trades", "orders", "positions", "decision_sessions", "decision_candidates",
                  "decision_operations"):
        name = f"backtests/{arm}/{table}.parquet"
        hashes[name] = _save(context.run_dir(), name, account[table])
    metrics = account["metrics"]
    return {"checks": checks, **{k: metrics[k] for k in (
        "total_return", "benchmark_return", "max_drawdown", "fees", "trade_count", "mean_daily_turnover",
        "rejected_order_count", "stale_positions_at_end", "excess_return", "fills_with_unknown_market_status",
        "fills_at_possible_risk_warning_boundary", "modeled_slippage_paid") if k in metrics}}


def _audit_rows(x, baseline, days, folder):
    roster = pd.read_parquet(folder / "roster.parquet").set_index("stock")
    grid = pd.MultiIndex.from_product([roster.index, days], names=evidence.KEY).to_frame(index=False)
    end = grid.stock.map(roster.delist_date)
    live = grid.loc[grid.date.ge(grid.stock.map(roster.list_date)) & (end.isna() | grid.date.lt(end))]
    fields = [*evidence.KEY, "source", "reason", "eligible_before", "repaired", "independent_match", "repair_blocker",
              "raw_close", "trade_close", "ref_close", "bao_close", "close", "original_hfq_close", "hfq_factor",
              "effective_date", "return_5d", "volatility_20d", "signal_eligible", "score", "rank", "pool_size"]
    rows = x[fields].rename(columns={"signal_eligible": "eligible_after", "ref_close": "reference_close",
                                     "close": "adjusted_close", "trade_close": "research_close"})
    rows = rows.join(baseline[["score", "rank"]].add_prefix("before_"))
    out = live.merge(rows, how="outer", on=evidence.KEY, validate="one_to_one", indicator=True)
    if out._merge.eq("right_only").any() or not out.date.isin(days).all():
        raise ValueError("价格面板包含上市区间以外的记录。")
    absent = out._merge.eq("left_only")
    status = pd.read_parquet(folder / "market_status.parquet").set_index(evidence.KEY).market_status
    out.loc[absent, "reason"] = "missing_raw"
    out.loc[absent & pd.MultiIndex.from_frame(out[evidence.KEY]).isin(status[status.eq("suspended")].index),
            "reason"] = "not_traded"
    for field in ("eligible_before", "eligible_after", "repaired", "independent_match"):
        out[field] = out[field].eq(True).fillna(False)
    out["restored"] = out.eligible_after & ~out.eligible_before
    out["pool_size"] = out.date.map(rows.groupby("date").score.count())
    if (not out.eligible_after.eq(out.score.notna()).all() or (out.eligible_before & ~out.eligible_after).any()
            or not out["rank"].notna().eq(out.eligible_after).all()
            or out.duplicated(evidence.KEY).any() or out.pool_size.le(0).any()):
        raise ValueError("独立评分、资格和时点股票池不一致。")
    out["date"] = out.date.dt.strftime("%Y-%m-%d")
    out["effective_date"] = out.effective_date.dt.strftime("%Y-%m-%d")
    return out.drop(columns="_merge").sort_values(evidence.KEY).reset_index(drop=True)


def _counts(rows):
    grouped = rows.groupby("stock").agg(
        rows=("date", "size"), eligible_before=("eligible_before", "sum"), eligible_after=("eligible_after", "sum"),
        repaired_rows=("repaired", "sum"), restored_rows=("restored", "sum"))
    examples = grouped.sort_values("restored_rows", ascending=False).head(10)
    if "003012.SZ" in grouped.index:
        examples = grouped.loc[["003012.SZ", *examples.index.drop("003012.SZ", errors="ignore")]]
    reasons = [dict(reason=k, label=evidence.LABELS[k], count=int(len(group)), restored=int(group.restored.sum()))
               for k, group in rows.groupby("reason")]
    return dict(rows=len(rows), stocks=len(grouped), eligible_before=int(rows.eligible_before.sum()),
                eligible_after=int(rows.eligible_after.sum()), repaired_rows=int(rows.repaired.sum()),
                restored_rows=int(rows.restored.sum()), affected_stocks=int((grouped.rows > grouped.eligible_before).sum()),
                repaired_stocks=int(grouped.repaired_rows.gt(0).sum()), restored_stocks=int(grouped.restored_rows.gt(0).sum()),
                reasons=reasons, examples=examples.reset_index().to_dict("records"))


def run(*, snapshot_id: str | None = None, start: str | None = None, end: str | None = None) -> dict:
    """Publish a new research receipt after both matched account ledgers and the daily evidence verify."""
    manifest = training_snapshot.load(snapshot_id) if snapshot_id else training_snapshot.latest()
    if not manifest:
        raise ValueError("没有已封存的训练快照。")
    key = manifest["snapshot_id"]
    paths = training_snapshot.paths(key)
    cutoff = manifest["identity"]["end"]
    start = date.fromisoformat(start or cutoff[:4] + "-01-01").isoformat()
    end = date.fromisoformat(end or cutoff).isoformat()
    if start >= end or end > cutoff:
        raise ValueError("研究窗口须在快照范围内。")
    folder = ARTIFACT_ROOT / "expert_content" / f"training-{key}-main_star"
    spec = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["spec"]
    if spec.get("snapshot_id") != key:
        raise ValueError("研究快照与全量面板版本不符。")
    full = expert_full_data.read_expert_full_manifest(spec, folder)
    expert_full_data._verify_files(folder, full)
    hfq = DATA_ROOT / "raw/workbench_universe/20261120/hfq-market"
    if not validate_feature_columns_no_lookahead(evidence.FEATURES, label_columns=["target", "absolute_target"])["ok"]:
        raise ValueError("研究特征时点检查失败。")
    raw, calendar, sources = evidence.inputs(folder, paths, hfq, start, end)
    days = calendar[calendar >= start]
    if len(days) < 2 or len(calendar) - len(days) < 60:
        raise ValueError("回放交易日或前置观察窗不足。")
    sources.update(input_version=full["input_version"], freeze_files=full["files"], snapshot_id=key,
                   independent_source=evidence.PROVIDER, reference_source="sina_klc_reported",
                   repair_policy="equal OHLC and shares, amount within 0.5 CNY, undisputed as-of factor")
    settings = dict(start=start, end=end, label=LABEL, method=DETAIL, portfolio=asdict(POLICY), cash=1_000_000.,
                    costs=asdict(execution.StudyCostModel()), benchmark="沪深300", execution="close_to_next_open",
                    implementation={Path(module.__file__).name: evidence.digest(Path(module.__file__))
                                    for module in (execution, evidence.data, evidence)} | {
                                        "price_repair.py": evidence.digest(Path(__file__))})
    context = create_run_context(task=TASK, as_of_date=end, data_version=stable_hash(sources), config=settings)
    root = context.run_dir()
    write_json(root / "config/sources.json", sources)
    LOG.info("研究版本 %s 开始核验资格与排名", context.run_id)
    hashes = {"config/sources.json": evidence.digest(root / "config/sources.json")}
    corrected = evidence.rebuild(raw, calendar)
    warm = corrected.loc[corrected.repaired, [*evidence.KEY, "raw_close", "source", "hfq_factor", "effective_date",
                                              *evidence.data._TRADE_PRICES, *evidence.OHLC, "volume", "amount",
                                              *["bao_" + k for k in [*evidence.OHLC, "volume", "amount"]]]]
    name = "data_snapshots/price_corrections.parquet"
    hashes[name] = _save(root, name, warm)
    baseline = raw.loc[raw.date.ge(start)].copy()
    revised = corrected.loc[corrected.date.ge(start)].copy()
    del corrected, raw
    baseline = baseline.join(_rank(baseline))
    revised = revised.join(_rank(revised))
    rows = _audit_rows(revised, baseline, days, folder)
    hashes[SERIES] = _save(root, SERIES, rows)
    replay = {"status": "ready", "message": "同一规则、同一期间，收盘产生信号，次日开盘模拟成交并计入费用。"}
    for arm, frame in (("before", baseline), ("after", revised)):
        LOG.info("核验 %s 回放", arm)
        replay[arm] = _replay(context, frame, days, folder, arm, hashes)
    report = dict(status="ready", run_id=context.run_id, snapshot_id=key, start=str(days[0].date()), end=end,
                  sessions=len(days), strategy=dict(label=LABEL, description=DETAIL), replay=replay, **_counts(rows),
                  limitations=LIMITS, research_only=True, prospective=False, independent_files=len(sources["bao_files"]),
                  warmup_repairs=int(warm.date.lt(start).sum()), files=hashes)
    if any(evidence.digest(root / name) != expected for name, expected in hashes.items()):
        raise ValueError("研究文件未通过封存前核验。")
    write_json(root / REPORT, report)
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    write_json(INDEX, {"run_id": context.run_id, "sha256": evidence.digest(root / REPORT)})
    return report


def _latest():
    pointer = json.loads(INDEX.read_text(encoding="utf-8"))
    key = pointer["run_id"]
    if not re.fullmatch(r"[0-9-]+price-repair-study-[A-Za-z0-9_-]+", key):
        raise ValueError("版本编号无效。")
    root = ARTIFACT_ROOT / "runs" / key
    path = root / REPORT
    if path.resolve() != path or evidence.digest(path) != pointer["sha256"]:
        raise ValueError("研究报告校验失败。")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("run_id") != key or report.get("research_only") is not True:
        raise ValueError("研究版本不一致。")
    if SERIES not in report["files"]:
        raise ValueError("缺少逐日评分。")
    for relative, expected in report["files"].items():
        file = root / relative
        if not file.is_relative_to(root) or file.resolve() != file:
            raise ValueError("研究文件路径越界。")
        info = file.stat()
        _verified(file, expected, (info.st_ino, info.st_mtime_ns, info.st_size))
    return root, report


@lru_cache(maxsize=8)
def _verified(path: Path, sha: str, revision: tuple):
    if path.resolve() != path or evidence.digest(path) != sha:
        raise ValueError("逐日价格与评分摘要无效。")


def summary() -> dict:
    """Return the latest signed-off price audit, without creating files or running backtests."""
    try:
        return _latest()[1]
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "unavailable", "message": "尚无通过校验的独立价格研究版本。"}


@lru_cache(maxsize=2)
def _ties(path: Path, digest: str) -> pd.DataFrame:
    # Group original binary scores, never the values rounded for JSON display.
    ranks = pd.read_parquet(path, columns=["date", "score", "rank"]).dropna()
    limits = ranks.groupby(["date", "score"], sort=False)["rank"].agg(rank_from="min", rank_to="max")
    return limits.loc[limits.rank_from.ne(limits.rank_to)]


def symbol(symbol: str, start: str, end: str) -> dict:
    """Read inclusive ISO sessions for exactly one stock. Scores belong only to this study."""
    if (not re.fullmatch(r"[0-9]{6}\.(SH|SZ)", symbol)
            or date.fromisoformat(start) > date.fromisoformat(end)):
        raise ValueError("证券代码或审计日期范围无效。")
    try:
        root, result = _latest()
        path = root / SERIES
        rows = pd.read_parquet(path, filters=[("stock", "=", symbol), ("date", ">=", start), ("date", "<=", end)])
        if rows.empty:
            return {"status": "unavailable", "rows": [], "message": "此股或所选日期未在研究范围内。"}
        rows = rows.join(_ties(path, result["files"][SERIES]), on=["date", "score"], validate="many_to_one")
        for bound in ("rank_from", "rank_to"):
            rows[bound] = rows[bound].fillna(rows["rank"])
        rows["reason_label"] = rows.reason.map(evidence.LABELS)
        return {k: result[k] for k in ("status", "run_id", "snapshot_id", "start", "end", "research_only")} | {
            "stock": symbol, "rows": json.loads(rows.to_json(orient="records", double_precision=15))}
    except (KeyError, OSError, ValueError, TypeError):
        return {"status": "unavailable", "message": "独立研究版本缺失或未通过核验。", "rows": []}


def main() -> None:
    parser = argparse.ArgumentParser(description="核对历史价格、重建独立研究评分和双账户回放")
    parser.add_argument("--snapshot-id")
    parser.add_argument("--start")
    parser.add_argument("--end")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = run(snapshot_id=options.snapshot_id, start=options.start, end=options.end)
    LOG.info("%s", json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
