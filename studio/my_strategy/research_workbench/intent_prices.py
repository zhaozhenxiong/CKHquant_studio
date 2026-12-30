"""Read bounded, locally verified price and decision inputs for personal portfolios."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from my_strategy.data_manager.external_market import training_benchmark_timing
from my_strategy.latent_quant import execution as ex
from . import data_update, expert_config, expert_tail_replay, latent_api
from .data import attach_point_in_time_classifications, load_classification_history
from .score_snapshot import ScoreUnavailable


@dataclass(frozen=True)
class Bar:
    trade_open: float
    trade_close: float
    factor: float
    board: str
    industry: str
    provider_preclose: float | None = None
    volume: float | None = None


@dataclass
class Tape:
    days: list[str]
    next_day: str | None
    bars: dict[tuple[str, str], Bar]
    benchmark: dict[str, float]
    names: dict[str, str]
    evidence: ex.MarketEvidence
    states: dict = field(default_factory=dict)
    delisted: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    full: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    model_error: str = ""
    account: dict = field(default_factory=dict)
    pools: dict[str, int] = field(default_factory=dict)

    def state(self, day: str, stock: str) -> str:
        """Never infer a suspension merely from a missing trade."""
        row = self.bars.get((day, stock))
        status, _ = ex._market_status(stock, pd.Timestamp(day), row, self.states, self.delisted, self.evidence)
        if status in {"suspended", "delisted"}:
            return status
        return "tradable" if row else "missing"


def _bounded(paths, fields, symbols, start, end):
    frames = []
    for path in paths:
        if not path.is_file():
            continue
        dt = pq.read_schema(path).field("date").type
        convert = date.fromisoformat if pa.types.is_date(dt) else pd.Timestamp if pa.types.is_timestamp(dt) else str
        part = pd.read_parquet(path, columns=["date", "stock", *fields], filters=[
            ("date", ">=", convert(start)), ("date", "<=", convert(end)), ("stock", "in", symbols)])
        part["date"] = pd.to_datetime(part.date)
        if "factor_effective_date" in part:
            part["factor_effective_date"] = pd.to_datetime(part.factor_effective_date)
        frames.append(part)
    if not frames:
        raise ValueError("缺少本地已核验的价格文件。")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates()
    if frame.duplicated(["stock", "date"]).any():
        raise ValueError("同一证券交易日存在冲突的归档价格。")
    return frame


def _benchmark(days):
    frame = pd.read_parquet(expert_tail_replay.BENCHMARK)
    frame["date"] = pd.to_datetime(frame.date)
    frame = frame.loc[frame.date.isin(pd.to_datetime(days))].reset_index(drop=True)
    timing = training_benchmark_timing(frame)
    published = pd.to_datetime(frame.available_at, utc=True, errors="coerce", format="mixed")
    now = pd.Timestamp.now(tz="UTC")
    valid = (~timing.preclose & timing.known_update & timing.updated.ge(timing.published)
             & timing.updated.le(now) & published.ge(timing.published) & published.le(now))
    closes = frame.loc[valid].set_index("date").close
    if (not closes.index.is_unique or len(closes) != len(days)
            or not all(isfinite(v) and v > 0 for v in closes)):
        raise ValueError("沪深300缺少可核验的同期收盘价。")
    return {d.date().isoformat(): float(v) for d, v in closes.items()}


def _components(account, symbols, start, end):
    """Replay the same ranking rule as daily_insights.review beyond its recent 120 sessions."""
    from . import market_decisions, production_backtest_visuals

    arm = account["arm"]
    source = production_backtest_visuals.open_run(account["ledger_run_id"])
    frame = market_decisions.read(source, arm, "score_components")
    if frame is None:
        raise ScoreUnavailable("已封存的策略账本缺少历史评分。")
    mask = frame.signal_eligible.eq(True) & frame.score.notna() & frame.date.between(start, end)
    ranked = frame.loc[mask, ["date", "stock", "score"]].sort_values(["date", "stock"])
    del frame
    ranked["rank"] = ranked.groupby("date").score.rank(ascending=False, method="first")
    ranked["eligible"] = ranked.groupby("date").score.transform("size")
    return ranked if symbols is None else ranked.loc[ranked.stock.isin(symbols)]


def _rotation_rows(report, role, start, end):
    """Bound opt-in candidate selection to the same verified dates, ledger and account."""
    from my_strategy.core.paths import artifact_run_dir

    account = report["accounts"][role]
    proof = report.get("review", {}).get(role, {}).get("evidence")
    if not proof or start < account["history"][-120:][0]["date"]:
        return _components(account, None, start, end)
    if (proof["date"] != report["date"] or proof["ledger_run_id"] != account["ledger_run_id"]
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", proof["run_id"])):
        raise ScoreUnavailable("调仓评分与个人组合的日报记录不一致。")
    path = artifact_run_dir(proof["run_id"], create=False) / "reports" / "review" / f"{role}.parquet"
    with path.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
        if digest.hexdigest() != proof["sha256"]:
            raise ScoreUnavailable("调仓评分文件摘要不符。")
        handle.seek(0)
        return pd.read_parquet(handle, columns=["stock", "date", "rank", "score", "eligible"],
                               filters=[("date", ">=", pd.Timestamp(start)), ("date", "<=", pd.Timestamp(end))])


def _published_at(selected: dict, report: dict) -> str | None:
    """Publication can cross the open after the last export. Older reports only logged stages."""
    if "published_at" in selected:
        return selected["published_at"]
    completed = [step["finished_at"] for step in selected.get("stages", {}).values() if step.get("finished_at")]
    return max(completed, default=report.get("created_at"))


def _model(tape, symbols, role, *, bound_run=None):
    from . import daily_report, daily_stock

    catalog = daily_report._catalog()
    if not catalog:
        raise ScoreUnavailable("尚无已发布的收盘报告。")
    # Catalog orders newest first. Use the closest covering edition and restrict
    # every decision to its own signal date, including retrospective trials.
    covering = [entry for entry in catalog if entry["date"] >= tape.days[-1]
                and (not bound_run or entry["run_id"] == bound_run)]
    if not covering:
        raise ScoreUnavailable("所选模型的冻结账本未覆盖组合结束日。")
    selected = min(covering, key=lambda entry: entry["date"])
    report = daily_report._load(selected)
    account = report["accounts"][role]
    if account["status"] != "ready":
        raise ScoreUnavailable("当日模型账户尚未就绪。")
    if report["date"] < tape.days[-1] or account["as_of"] != report["date"]:
        raise ValueError("所选模型的冻结账本未覆盖组合结束日。")
    if (account["ledger_run_id"] != daily_report.role_ledger(report["source"], role)
            or account["arm"] not in {"baseline", "candidate"}):
        raise ValueError("所选账户与收盘报告的模型账本不一致。")
    history = account["history"]
    dates = [r["date"] for r in history]
    if not dates or dates != sorted(set(dates)) or dates[-1] != report["date"]:
        raise ValueError("所选模型的持仓账本存在日期冲突或缺少末日。")
    scores, pools = {}, {}
    if symbols or symbols is None:
        review = report.get("review", {}).get(role, {})
        if symbols is None:
            rows = _rotation_rows(report, role, tape.days[0], tape.days[-1])
        elif tape.days[0] < history[-120:][0]["date"] or not review.get("evidence"):
            rows = _components(account, symbols, tape.days[0], tape.days[-1])
        else:
            rows = daily_stock._evidence(report, role, symbols)
        for r in rows[["date", "stock", "score", "rank", "eligible"]].itertuples(index=False):
            day = pd.Timestamp(r.date).date().isoformat()
            if tape.days[0] <= day <= tape.days[-1] and pd.notna(r.score) and isfinite(r.score):
                if (day, r.stock) in scores or pd.isna(r.rank) or r.rank <= 0:
                    raise ValueError("所选模型的历史评分重复或缺少有效全池序位。")
                scores[day, r.stock] = (float(r.score), int(r.rank))
                if pools.setdefault(day, int(r.eligible)) != r.eligible or r.rank > r.eligible:
                    raise ValueError(f"{day} 合格池数量与序位不一致。")
    # Bind the report only after checking the full score tape. A failed read is
    # retryable, unlike a verified day on which a security really had no score.
    tape.account = account
    tape.full = {r["date"]: r["equity"] for r in history if tape.days[0] <= r["date"] <= tape.days[-1]}
    tape.source.update(report_run=report["run_id"], report_date=report["date"], model_id=account["model_id"],
                       account=role, arm=account["arm"], package_id=account["package_id"],
                       ledger_run_id=account["ledger_run_id"], report_created_at=_published_at(selected, report))
    tape.scores = scores
    tape.pools = pools


def _snapshot(account: dict, day: str, symbols: list[str]) -> dict:
    from . import score_snapshot

    try:
        return score_snapshot.for_account(account, day, symbols)
    except latent_api.RouteError as exc:
        raise ValueError(f"{day} 收盘评分账本不可用。") from exc


def _bound(pin: dict) -> bool:
    return bool(pin.get("report_run") or pin.get("package_id") or pin.get("ledger_run_id")
                or pin.get("model_id") or pin.get("scores") or pin.get("equity") is not None)


def _late(source: dict, opening: str | None, evaluated_at: str | None) -> bool:
    """Both publication and the personal proposal must precede the opening."""
    if not opening:
        return False
    cutoff = pd.Timestamp(opening + " 09:30", tz=data_update.SHANGHAI)
    for value in (source.get("report_created_at"), evaluated_at):
        if value:
            stamp = pd.Timestamp(value)
            if stamp.tzinfo is None or stamp >= cutoff:
                return True
    return False


def freeze_signals(tape: Tape, symbols: list[str], role: str, previous: dict, change_day: str, *,
                   evaluated_at: str | None = None) -> None:
    """Keep each settled signal's actual report and ranks across alias moves and restarts."""
    from dataclasses import replace
    from . import daily_report

    prior = previous.get("source", {})
    frozen = dict(prior.get("signals", {}))
    boundary = previous.get("date", "")
    if prior.get("report_run") and "signals" not in prior:
        # One-time compatibility path for editions issued before per-day pins.
        old = replace(tape, days=[d for d in tape.days if d <= boundary], source={}, scores={}, full={})
        _model(old, symbols, role, bound_run=prior["report_run"])
        frozen = {day:_pin(old, symbols, day) for day in old.days}
    pins = {}
    end = tape.days[-1]
    # A later edition may replace today's proposal only before the next opening.
    before_open = not _late(tape.source, tape.next_day, evaluated_at)
    for index, day in enumerate(tape.days):
        old_pin = frozen.get(day, {})
        locked = day <= boundary and day < change_day
        if locked and day not in frozen and "signals" in prior:
            raise ValueError(f"{day} 缺少已结算的模型信号，无法用新版本重写。")
        incoming = (day == end and tape.source.get("report_run") and tape.source.get("report_date") == day
                    and tape.source["report_run"] != old_pin.get("report_run") and before_open)
        if locked and _bound(old_pin) and not incoming:
            pin = old_pin
        elif day < end and (locked or tape.source.get("report_run") or tape.model_error):
            # Fill a missed close from that day's own publication. Never infer
            # yesterday's decision from today's new production model.
            entry = next((e for e in daily_report._catalog() if e["date"] == day), None)
            old = replace(tape, days=[day], source={}, scores={}, full={}, account={})
            if entry:
                _model(old, symbols, role, bound_run=entry["run_id"])
            pin = _pin(old, symbols, day)
            if not entry or old_pin.get("missed_open") or _late(old.source, tape.days[index+1], evaluated_at) or (
                    locked and day == boundary and previous.get("plan", {}).get("status") == "pending"):
                pin["missed_open"] = True
        else:
            pin = _pin(tape, symbols, day)
            if day == end and not before_open:
                pin["missed_open"] = True
        # Rotation may attach verified pool metadata to this new edition. The prior
        # edition supplied by a read-only request must remain byte-for-byte intact.
        pins[day] = dict(pin)
    tape.source["signals"] = pins
    tape.scores = {(day,s):tuple(value) for day,pin in pins.items() for s,value in pin["scores"].items()}
    tape.full = {day:pin["equity"] for day,pin in pins.items() if pin["equity"] is not None}


def _pin(tape: Tape, symbols: list[str], day: str) -> dict:
    return dict(report_run=tape.source.get("report_run"), package_id=tape.source.get("package_id"),
                model_id=tape.source.get("model_id"), ledger_run_id=tape.source.get("ledger_run_id"),
                pool_size=tape.pools.get(day), rotation=rotation_source(tape.account, day),
                equity=tape.full.get(day), scores={s:tape.scores[day,s] for s in symbols if (day,s) in tape.scores})


def rotation_source(account: dict, day: str) -> dict:
    """Only a published active rule for this exact session can drive follow-mode simulations."""
    rule = account.get("flexible") or {}
    return dict(revision=account.get("lifecycle_revision"),
                breadth=((account.get("_flexible") or {}).get("formal") or {}).get("breadth"),
                active=({k:rule.get(k) for k in ("version", "policy", "study_run_id")}
                        if rule.get("mode") == "active" and rule.get("as_of") == day else None))


def load(symbols: list[str], start: str, end: str, role: str, *, live_report: str | None = None) -> Tape:
    """Use the exchange calendar, unadjusted execution tape and effective-date HFQ factors."""
    calendar = data_update.trading_sessions().strftime("%Y-%m-%d").tolist()
    if start not in calendar or end not in calendar or start > end or end > data_update.latest_complete_session():
        raise ValueError("组合起止日期必须为已收盘的有效交易日。")
    days = [d for d in calendar if start <= d <= end]
    next_day = next((d for d in calendar if d > end), None)
    archive = expert_config._ARCHIVE
    roster = pd.read_csv(archive["roster"], dtype=str, keep_default_na=False).set_index("stock")
    missing = set(symbols) - set(roster.index)
    if missing:
        raise ValueError("当前已核验证券库未覆盖：" + "、".join(sorted(missing)))
    roster = roster.loc[symbols]
    tape = Tape(days, next_day, {}, _benchmark(days), roster.stock_name.to_dict(), ex.load_market_evidence())
    tape.delisted = pd.to_datetime(roster.delist_date.replace("", None)).dropna().to_dict()
    adj_tail, ref_tail, status_tail = expert_tail_replay._tail_evidence_paths()
    for path in [archive[k] for k in ("status_roster", "status_updates", "status_star")] + [status_tail]:
        if not path.is_file():
            continue
        states = pd.read_csv(path, dtype=str, keep_default_na=False)
        states = states.loc[states.stock.isin(symbols) & states.date.between(start, end)]
        for row in states.itertuples(index=False):
            if getattr(row, "published_date", "") > row.date:
                continue
            state = getattr(row, "market_status", "") or ("suspended" if getattr(row, "trade_status", "") == "0" else "")
            if state in {"suspended", "delisted"}:
                tape.states[row.stock, pd.Timestamp(row.date)] = state, row.source
    if symbols:
        frame = _bounded([archive["reference"], ref_tail], ["open", "close", "preclose", "volume"], symbols, start, end)
        adjusted = _bounded([archive["adjusted"], adj_tail], ["hfq_factor", "factor_effective_date"], symbols, start, end)
        frame = frame.merge(adjusted, on=["stock", "date"], validate="one_to_one")
        frame["exchange"] = frame.stock.str.rsplit(".", n=1).str[-1]
        classes = load_classification_history(archive["classification"])
        frame = attach_point_in_time_classifications(frame, classes.loc[classes.stock.isin(symbols)],
                                                     board_reference=roster.board)
        for r in frame.sort_values(["date", "stock"]).itertuples(index=False):
            if (not all(isfinite(v) and v > 0 for v in (r.open, r.close, r.volume, r.hfq_factor))
                    or pd.isna(r.factor_effective_date) or r.factor_effective_date > r.date):
                continue
            tape.bars[r.date.date().isoformat(), r.stock] = Bar(
                float(r.open), float(r.close), float(r.hfq_factor), r.board, r.industry,
                float(r.preclose) if pd.notna(r.preclose) and r.preclose > 0 else None, float(r.volume))
    tape.source.update(price_basis="verified_execution_reference_and_effective_hfq",
                       tail=ref_tail.parent.name, execution=ex.execution_evidence_identity(),
                       price_digest=sha256(repr((tape.bars, tape.benchmark, tape.states)).encode()).hexdigest())
    if live_report == "":
        tape.model_error = "等待当前版本收盘报告。"
        return tape
    try:
        _model(tape, symbols, role, bound_run=live_report)
    except (ScoreUnavailable, OSError) as exc:
        tape.model_error = str(exc) if isinstance(exc, ScoreUnavailable) else "评分文件暂不可读。"
    except latent_api.RouteError as exc:
        raise ValueError("评分账本来源未通过核验。") from exc
    return tape
