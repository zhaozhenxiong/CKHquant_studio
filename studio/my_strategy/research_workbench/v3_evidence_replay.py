"""Independent warning-aware D/E replays over one sealed historical V3 tape."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.run_context import create_run_context, stable_hash

from . import v3_history_replay as replay
from .runner import _write_table, write_json

engine = replay.engine
KEYS = engine.KEYS
TASK = "v3-warning-replay"
INPUTS = {"summary": "reports/summary.json", "warnings": "data_snapshots/warnings.parquet"}
STATES = {"normal", "ST", "*ST", "delisting", "unknown", "conflict"}
UNKNOWN = {"unknown", "conflict"}
STAMP = {"open": pd.Timedelta(hours=9, minutes=30), "close": pd.Timedelta(hours=15)}
FIELDS = ["warning_open", "warning_close", "available_at", "warning_url", "warning_sha256"]


def _effective(warnings):
    """Evaluate each clock independently, never forward-fill or leak a later same-day receipt."""
    if (
        not set(KEYS + FIELDS).issubset(warnings)
        or warnings.duplicated(KEYS).any()
        or warnings[KEYS].isna().any(axis=None)
        or not warnings.stock.str.fullmatch(r"[0-9]{6}\.(SH|SZ)").all()
        or not all(pd.api.types.is_datetime64_dtype(warnings[k]) for k in ("date", "available_at"))
        or not warnings.date.eq(warnings.date.dt.normalize()).all()
        or not warnings[["warning_open", "warning_close"]].isin(STATES).all(axis=None)
    ):
        raise ValueError("风险警示证券日缺失、重复、时间或状态无效。")
    out = warnings[[*KEYS, *FIELDS]].copy()
    official = r"https?://(?:[a-z0-9-]+\.)*(?:sse\.com\.cn|szse\.cn)/\S+"
    valid = (
        out.warning_url.astype("string").str.fullmatch(official, na=False)
        & out.warning_sha256.astype("string").str.fullmatch("[a-f0-9]{64}", na=False)
        & out.available_at.notna()
    )
    for clock, deadline in STAMP.items():
        field = "warning_" + clock
        known = valid & out.available_at.le(out.date + deadline)
        out[field] = out[field].where(known, "unknown")
    return out


def _prepare(tape, warnings, strict):
    """Return an isolated broker tape, a sidecar of actual evidence, and coverage counts."""
    frame = tape["frame"].copy(deep=False)
    # No vendor-supplied limits may be silently masked by a synthetic entry block.
    if any(k in frame and frame[k].notna().any() for k in ("limit_up", "limit_down", "limit_pct")):
        raise ValueError("封存行情已有独立涨跌幅输入，不可覆盖。")
    info = frame[[*KEYS, "board"]].merge(_effective(warnings), how="left", on=KEYS, validate="one_to_one")
    info.index = frame.index
    for field in ("warning_open", "warning_close"):
        info[field] = info[field].fillna("unknown")
    catalog = tape["evidence"]
    # Positive archived warnings only bind within their effective interval. A later
    # removal is not contradicted by an expired entry in the native catalogue.
    symbols = {stock for stock, kind in catalog.events if kind == "risk_warning"}
    prior = info.loc[info.stock.isin(symbols)]
    conflicts = pd.Series(False, index=info.index)
    for row in prior.itertuples():
        if catalog.event(row.stock, "risk_warning", row.date.date()) is None:
            continue
        for field in ("warning_open", "warning_close"):
            if getattr(row, field) == "normal":
                info.at[row.Index, field] = "conflict"
                conflicts.at[row.Index] = True
    status = info.warning_open
    normal = status.eq("normal")
    warned = status.isin(["ST", "*ST"])
    star = info.board.eq("star")
    main = info.board.isin(["sh_main", "sz_main"])
    ratio = pd.Series(np.nan, index=frame.index)
    ratio.loc[star & (normal | warned)] = 0.20
    ratio.loc[main & normal] = 0.10
    rule_ids = pd.Series(index=frame.index, dtype="str")
    rule_ids.loc[ratio.notna()] = "standard_board"
    for (board, day), rows in info.loc[main & warned].groupby(["board", "date"], sort=False):
        rule = catalog.rule(board, day.date())
        if rule is not None:
            ratio.loc[rows.index] = rule.ratio
            rule_ids.loc[rows.index] = rule.evidence.source_url
    frame["limit_pct"] = ratio
    info["rule"] = rule_ids
    info["entry_block"] = ~normal & strict
    close_block = frame.signal_eligible.eq(True) & ~info.warning_close.eq("normal") & strict
    if strict:
        frame["signal_eligible"] = frame.signal_eligible.eq(True) & ~close_block
        # The broker has a side-specific buy veto. Leave non-vetoed rows unset (False would
        # disable actual limit checks), then relabel the veto before publishing any ledger.
        frame["limit_up"] = pd.Series(pd.NA, index=frame.index, dtype="boolean").mask(info.entry_block, True)
    counts = {
        "open": info.warning_open.value_counts().to_dict(),
        "close": info.warning_close.value_counts().to_dict(),
        "filtered_close_rows": int(close_block.sum()),
        "known_limit_rows": int(ratio.notna().sum()),
        "native_conflicts": int(conflicts.sum()),
        "open_veto_rows": int(info.entry_block.sum()),
    }

    return {**tape, "frame": frame, "cache": {}}, info.set_index(KEYS), counts


def _orders(orders: pd.DataFrame, witness, strict):
    """Join signal and execution proof separately. Preserve prices, cash flows and actual fills."""
    out = orders.copy()
    for clock, date in (("close", "signal_date"), ("open", "date")):
        key = pd.MultiIndex.from_arrays([pd.to_datetime(out[date]), out.stock], names=KEYS)
        info = witness.reindex(key).set_axis(out.index)
        status = info["warning_" + clock].fillna("unknown")
        out["warning_" + clock] = status
        for field in ("warning_url", "warning_sha256", "available_at"):
            out[f"{clock}_{field}"] = info[field].where(~status.isin(UNKNOWN))
    buy = out.side.eq("BUY")
    filled = out.filled_shares.gt(0)
    blocked = (
        info.entry_block.eq(True)
        & buy
        & out.limit_basis.eq("observed_open_limit_flag")
        & out.reason.eq("price_limit")
    )
    if strict and (filled & buy & (~out.warning_close.eq("normal") | ~out.warning_open.eq("normal"))).any():
        raise ValueError("严格回放出现证据不足的买入成交。")
    if (blocked & filled).any() or (out.limit_basis.eq("observed_open_limit_flag") & ~blocked).any():
        raise ValueError("开盘准入拦截与交易账本不一致。")
    out.loc[blocked, "reason"] = "warning_open_" + out.loc[blocked, "warning_open"]
    out.loc[blocked, "limit_basis"] = "entry_veto"
    out.loc[blocked, "limit_rule_source"] = "strict_warning_policy"
    out["warning_rule_source"] = info.rule
    out["entry_veto"] = blocked
    out["unknown_evidence"] = out.warning_open.isin(UNKNOWN) | out.warning_close.isin(UNKNOWN)
    approximate = out.limit_basis.eq("approximate_board_limit") | out.warning_open.eq("delisting")
    return out, {
        "blocked_open": int(blocked.sum()),
        "unknown_open_fills": int((filled & out.warning_open.isin(UNKNOWN)).sum()),
        "unknown_warning": int((filled & out.warning_open.isin(UNKNOWN)).sum()),
        "unknown_close_fills": int((filled & out.warning_close.isin(UNKNOWN)).sum()),
        "unknown_fills": int((filled & out.unknown_evidence).sum()),
        "unknown_exit_fills": int((filled & ~buy & out.unknown_evidence).sum()),
        "approximate_fills": int((filled & approximate).sum()),
        "warning_fills": int((filled & out.warning_open.isin(["ST", "*ST"])).sum()),
        "delisting_fills": int((filled & out.warning_open.eq("delisting")).sum()),
        "buy_fills": int((filled & buy).sum()),
        "sell_fills": int((filled & ~buy).sum()),
    }


def _arm(ctx, tape, witness, strict, arm):
    root = ctx.run_dir()
    with TemporaryDirectory(dir=root / "backtests") as temp:
        scratch = Path(temp)
        stats, _, _ = engine._scenario(tape, ctx, scratch, engine.VALID, arm, replay.COST, 0)
        folder = scratch / engine._prefix(engine.VALID, arm, replay.COST, 0)
        tables = {
            k: pd.read_parquet(folder / f"{k}.parquet") for k in ("daily", "orders", "trades", "positions")
        }
        orders, checks = _orders(tables["orders"], witness, strict)
        tables["orders"] = orders
        fills = orders.loc[orders.filled_shares.gt(0)]
        checks["proxy_preclose_fills"] = int(
            fills.preclose_source.isin(["previous_raw_close_proxy", "signal_raw_close_proxy"]).sum()
        )
        checks["provider_preclose_fills"] = int(fills.preclose_source.eq("provider_preclose").sum())
        if checks["proxy_preclose_fills"] + checks["provider_preclose_fills"] != len(fills):
            raise ValueError("成交存在未标记的前收价来源。")
        _write_table(folder / "orders.parquet", orders)
        ledger = engine._verify_ledger(tables, tape["sessions"], initial_cash=engine.CASH)
        blocked = orders.loc[orders.filled_shares.eq(0)]
        daily = tables["daily"]
        verified = bool(
            stats["valid"]
            and not stats["unknown"]
            and not checks["unknown_fills"]
            and not checks["approximate_fills"]
            and ledger["next_session_verified"]
        )
        stats.update(
            **checks,
            fold=replay.history.SOURCE,
            label=replay.native.LABELS[arm],
            broker_unknown_warning=stats["unknown_warning"],
            broker_boundary_fills=stats["warning_fills"],
            blocked=len(blocked),
            blocked_reasons=blocked.reason.fillna("unknown").value_counts().to_dict(),
            verified=verified,
            broker_valid=stats["valid"],
            valid=verified,
            ending_equity=float(daily.equity.iloc[-1]),
            benchmark_return=float(daily.benchmark.iloc[-1] / engine.CASH - 1),
            stale_position_days=int(daily.stale_positions.sum()),
            signature=engine.ml_evaluation._signature(tables),
        )
        hashes = {k: engine._sha(folder / f"{k}.parquet") for k in engine.TABLES}
        write_json(
            folder / "receipt.json",
            dict(run_id=ctx.run_id, identity=ctx.config_hash, metrics=stats, files=hashes, **replay.FLAGS),
        )
        folder.rename(root / "backtests" / arm)
    return replay._checkpoint(root, arm, ctx.config_hash)["metrics"]


def build(doc: dict, files: dict, warnings: Path, *, strict: bool) -> dict:
    """Run a double-cost D or E replay. Never activate any history or registration pointer."""
    if type(strict) is not bool:
        raise ValueError("须明确选择是否执行严格准入。")
    paths = {**files, "roster": replay.native._verify(doc["native_run"])[1]["roster"]}
    source, checked = replay._source(doc["run_id"], paths)
    if checked != doc:
        raise ValueError("历史版本与输入不一致。")
    policy = {"variant": "E" if strict else "D", "strict": strict, "warning_hash": engine._sha(warnings)}
    config = dict(
        **source, **policy, code=engine._sha(Path(__file__)), clocks={"open": "09:30", "close": "15:00"}
    )
    ctx = create_run_context(
        task=TASK, as_of_date=replay.LAST, config=config, data_version=stable_hash(config), seed=42
    )
    root = ctx.run_dir()
    base = dict(
        run_id=ctx.run_id, source_history=doc["run_id"], config_hash=ctx.config_hash, **policy, **replay.FLAGS
    )
    try:
        snapshot = root / INPUTS["warnings"]
        temp = snapshot.with_suffix(".tmp")
        shutil.copyfile(warnings, temp)
        if engine._sha(temp) != policy["warning_hash"]:
            raise ValueError("警示资料复制期间发生变化。")
        temp.replace(snapshot)
        tape, coverage = replay._inputs(paths, checked)
        tape, witness, counts = _prepare(tape, pd.read_parquet(snapshot), strict)
        arms, proofs = [], {}
        for arm in engine.ARMS:
            arms.append(_arm(ctx, tape, witness, strict, arm))
            proofs[arm] = engine._sha(root / "backtests" / arm / "receipt.json")
        if (
            replay._source(doc["run_id"], paths)[0] != source
            or engine._sha(snapshot) != policy["warning_hash"]
            or engine._sha(warnings) != policy["warning_hash"]
            or engine._sha(Path(__file__)) != config["code"]
        ):
            raise ValueError("风险警示、来源或回放实现已变化。")
        note = (
            "历史研究，按上海时间 09:30 和 15:00 分别核对当日材料。"
            "主板风险警示按当日有效交易规则处理。退市整理等特殊限幅缺证时保留板块近似。"
            "订单 warning_open、warning_close 标明新增核验结果，risk_warning_status 保留原执行器记录。"
            "核验限于警示状态、限幅比例和账本，警示缺证或比例近似的成交不能通过。"
            "前收价缺失时仍沿用上一原价或信号参考价，另计代理前收成交数。"
        )
        note += (
            "严格模式仅在信号收盘和下一开盘均为普通股票时新增，退出保留。"
            if strict
            else "保留原选股，单列警示、缺证及近似限幅成交。"
        )
        report = dict(
            **base,
            status="completed",
            note=note,
            start=replay.FIRST,
            end=replay.LAST,
            period=engine.PERIOD,
            cost=replay.COST,
            cost_multiplier=engine.COSTS[replay.COST],
            initial_cash=engine.CASH,
            sessions=len(tape["sessions"]),
            portfolio=source["portfolio"],
            benchmark_return=arms[0]["benchmark_return"],
            coverage=coverage,
            coverage_complete=coverage["missing"] == 0,
            warning_coverage=counts,
            filtered_close_rows=counts["filtered_close_rows"],
            verified=not coverage["missing"] and all(a["verified"] for a in arms),
            unknown_fills=sum(a["unknown_fills"] for a in arms),
            proxy_preclose_fills=sum(a["proxy_preclose_fills"] for a in arms),
            provider_preclose_fills=sum(a["provider_preclose_fills"] for a in arms),
            blocked_open=sum(a["blocked_open"] for a in arms),
            arms=arms,
            checkpoints=proofs,
        )
        write_json(root / INPUTS["summary"], report)
        write_json(
            root / "status.json",
            dict(**base, status="completed", files={k: engine._sha(root / v) for k, v in INPUTS.items()}),
        )
        return summary(ctx.run_id, doc["run_id"])
    except Exception as exc:
        write_json(root / "status.json", dict(**base, status="failed", reason=str(exc)))
        raise


def _read(run_id, history_run):
    receipt, paths, config = replay.native.training.verify(run_id, TASK, INPUTS)
    report = replay.history._json(paths["summary"])
    expected = dict(
        **replay.FLAGS,
        source_history=history_run,
        warning_hash=receipt["files"]["warnings"],
        strict=config["strict"],
        variant="E" if config["strict"] else "D",
    )
    if (
        any(row.get(k) != value for row in (report, receipt, config) for k, value in expected.items())
        or report["config_hash"] != receipt["config_hash"]
        or report["run_id"] != run_id
        or report["status"] != "completed"
        or [a["id"] for a in report["arms"]] != list(engine.ARMS)
        or set(report["checkpoints"]) != set(engine.ARMS)
        or engine._sha(replay.history._folder(history_run) / "reports/history.json")
        != config["history_sha256"]
    ):
        raise ValueError("警示复盘输入、模式或摘要不一致。")
    return report


def summary(run_id: str, history_run: str) -> dict:
    """Return the verified report only for the named history and policy."""
    report = _read(run_id, history_run)
    report.pop("checkpoints")
    return report


def detail(run_id: str, history_run: str, arm: str, *, compact: bool = True) -> dict:
    """Verify the arm receipt and the broker's cash, order clock, positions and fills."""
    if arm not in engine.ARMS:
        raise ValueError("无效的警示回放策略。")
    report = _read(run_id, history_run)
    root = replay.history.rt.folder(run_id)
    folder = root / "backtests" / arm
    engine.v2_center._verified(root, f"backtests/{arm}/receipt.json", report["checkpoints"][arm])
    stats = replay._checkpoint(root, arm, report["config_hash"])["metrics"]
    if stats != report["arms"][engine.ARMS.index(arm)]:
        raise ValueError("警示回放结果或明细不一致。")
    keys = ("daily", "positions", "orders", "trades", "decision_sessions") if compact else engine.TABLES
    tables = {key: pd.read_parquet(folder / (key + ".parquet")) for key in keys}
    dates = pd.DatetimeIndex(tables["daily"].date)
    engine._verify_ledger(tables, dates, initial_cash=report["initial_cash"])
    if len(dates) != report["sessions"] or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("复盘日历缺失或乱序。")
    result = {k: v for k, v in report.items() if k not in ("arms", "checkpoints")}
    result.update(arm=arm, metrics=stats)
    for key, table in tables.items():
        result[key] = json.loads(table.to_json(orient="records", date_format="iso", double_precision=15))
    return result
