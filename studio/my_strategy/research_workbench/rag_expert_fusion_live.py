"""Seal and verify an independent, post-close fusion shadow journal."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from my_strategy.core.paths import ARTIFACT_ROOT, DATA_ROOT, artifact_run_dir, project_path
from my_strategy.core.run_context import create_run_context, stable_hash
from my_strategy.latent_quant.domestic_runner import FrozenInputs, _sha
from my_strategy.latent_quant.runner import COSTS, _verify_ledger
from my_strategy.model_registry import expert_fallback, expert_tuned_fallback
from my_strategy.storage.db_paths import raw_db_path
from . import expert_replay, expert_tail_replay, rag_shadow, rag_shadow_jobs
from .data_update import trading_sessions
from .evidence_build import _lock
from .runner import _write_table, write_json

DEVELOPMENT_SCHEMA = "khquant_rag_expert_fusion_development_v1"
LOCK_SCHEMA = "khquant_rag_expert_fusion_lock_v1"
CAPTURE_SCHEMA = "khquant_rag_expert_fusion_capture_v1"
ACCEPTANCE_SCHEMA = "khquant_rag_expert_fusion_acceptance_v1"
ACTION_SCHEMA = "khquant_verified_corporate_actions_v1"
REQUIRED_SESSIONS = 60
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}")
SHA256 = re.compile(r"[0-9a-f]{64}")
TABLES = ("market", "expert", "rag", "scores")
LEDGERS = ("daily", "orders", "trades", "positions")
GATE_CHECKS = {"exact_sixty_new_sessions", "valid_close_decisions", "cash_equity_and_next_open_verified",
               "corporate_action_and_recovery_reconciled", "positive_double_cost_net", "positive_double_cost_csi300_excess",
               "paired_double_cost_ci_above_zero", "double_cost_drawdown_no_worse"}
INTENTS = (
    "signal_date", "stock", "side", "signal_equity", "reference_close", "reference_date",
    "prior_amount", "target_weight", "desired_shares", "requested_shares", "plan_reason",
)


def root_path() -> Path:
    """Return the isolated fusion state directory."""
    return project_path(os.environ.get("KHQUANT_RAG_EXPERT_FUSION_ROOT", str(ARTIFACT_ROOT / "rag_expert_fusion")))


def _now() -> datetime:
    return rag_shadow._now()


def _timestamp(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("前瞻证据缺少可用时间的时区。")
    return stamp.astimezone(rag_shadow.MARKET_TIME)


def _run_dir(identifier: str) -> Path:
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
        raise ValueError("前瞻来源运行编号无效。")
    return artifact_run_dir(identifier, create=False)


def _read(path: Path) -> dict:
    return rag_shadow._read(path)


def _with_hash(value: dict) -> dict:
    return {**value, "sha256": stable_hash(value)}


def _checked(path: Path, schema: str) -> dict:
    record = _read(path)
    if record.get("schema") != schema or stable_hash({key: val for key, val in record.items() if key != "sha256"}) != record.get("sha256"):
        raise ValueError(f"前瞻记录摘要或架构不符。{path.name}")
    return record


def _policy_sha() -> dict:
    folder = Path(__file__).parent
    paths = (folder / "rag_expert_fusion.py", folder / "expert_blend_policy.py",
             folder / "rag_opt_execution.py", folder.parent / "latent_quant" / "execution.py")
    return {path.name: _sha(path) for path in paths}


def _development(report: Path) -> dict:
    from my_strategy.model_registry.rag_expert_fusion_release import compare_returns
    from . import rag_expert_fusion as fusion

    record = _read(report)
    path = _run_dir(record.get("run_id")) / "reports" / "rag-expert-fusion-development.json"
    if report.resolve() != path.resolve() or record.get("schema") != DEVELOPMENT_SCHEMA:
        raise ValueError("前瞻只能冻结已归档的融合开发报告。")
    expected = {
        "base_expert_release": fusion.BASE_EXPERT_RELEASE,
        "base_expert_version": fusion.BASE_EXPERT_VERSION,
        "rag_candidate_id": fusion.RAG_VERSION,
        "development_cutoff": fusion.DEVELOPMENT_CUTOFF,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("开发报告与锁定的 68/32 专家和 RAG 来源不符。")
    method = (record.get("spec") or {}).get("method_sha256") or {}
    if any(method.get(name) != sha for name, sha in _policy_sha().items()):
        raise ValueError("当前核心融合和撮合代码与已验收的开发方法不同。")
    comparison = compare_returns(record)
    if comparison["winner"] is None:
        raise ValueError("融合候选的同口径净收益未超过基线。")
    return {**record, "promotion": comparison}


def _lock_record(root: Path) -> dict:
    locked = _checked(root / "forward-lock.json", LOCK_SCHEMA)
    if locked.get("policy_sha256") != _policy_sha():
        raise ValueError("当前核心融合和撮合代码与前瞻冻结版本不同。")
    path = _run_dir(locked["development_run_id"]) / "reports" / "rag-expert-fusion-development.json"
    if _sha(path) != locked["development_sha256"]:
        raise ValueError("前瞻绑定的开发报告摘要发生变化。")
    return locked


def lock(development_report: Path, *, root: Path | None = None, now: datetime | None = None) -> dict:
    """Lock one eligible candidate ahead of the first actual forward session."""
    root = root or root_path()
    report = Path(development_report)
    digest = _sha(report)
    development = _development(report)
    roster = sorted(rag_shadow_jobs._roster().index)
    if sorted(development["scope"]) != roster or len(roster) != rag_shadow.SCOPE_COUNT:
        raise ValueError("开发与前瞻必须使用相同冻结股票池。")
    now = _timestamp((now or _now()).isoformat())
    calendar = trading_sessions()
    upcoming = calendar[calendar > pd.Timestamp(now.date())]
    if upcoming.empty:
        raise ValueError("交易日历缺少候选冻结之后的首个交易日。")
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root / "forward.lock"):
        path = root / "forward-lock.json"
        if path.is_file():
            existing = _lock_record(root)
            if (existing["development_sha256"] != digest
                    or existing["winner"] != development["promotion"]["winner"]):
                raise ValueError("此目录已封存另一融合策略。")
            return existing
        if _sha(report) != digest:
            raise ValueError("冻结期间开发报告发生变化。")
        identity_fields = ("base_expert_release", "base_expert_version", "rag_candidate_id", "development_cutoff")
        identity = {field: development[field] for field in identity_fields}
        record = _with_hash({
            "schema": LOCK_SCHEMA, **identity,
            "development_run_id": development["run_id"], "development_sha256": digest,
            "winner": development["promotion"]["winner"], "scope": roster,
            "locked_at": now.isoformat(timespec="seconds"), "first_session": upcoming[0].date().isoformat(),
            "required_sessions": REQUIRED_SESSIONS, "policy_sha256": _policy_sha(),
        })
        write_json(path, record)
    return record


def _directory(root: Path, day: str) -> Path:
    return root / "forward-captures" / rag_shadow._day(day)


def _journal(root: Path, locked: dict, calendar: pd.DatetimeIndex, *,
             through: str | None = None) -> list[dict]:
    dates = calendar[calendar >= pd.Timestamp(locked["first_session"])].strftime("%Y-%m-%d").tolist()
    directory = root / "forward-captures"
    recorded = sorted(path.name for path in directory.glob("????-??-??")
                      if path.is_dir() and (through is None or path.name <= through))
    if recorded != dates[:len(recorded)] or (recorded and len(recorded) >= len(dates)):
        raise ValueError("前瞻封存必须是从锁定首日开始的连续真实交易日。")
    journal = []
    for index, day in enumerate(recorded):
        folder = _directory(root, day)
        record = _checked(folder / "manifest.json", CAPTURE_SCHEMA)
        prior = journal[-1]["sha256"] if journal else None
        stamp = _timestamp(record["captured_at"])
        if (record.get("session") != day or record.get("next_session") != dates[index + 1]
                or record.get("sequence") != index + 1 or record.get("lock_sha256") != locked["sha256"]
                or record.get("previous_sha256") != prior or stamp.date().isoformat() != day
                or stamp.hour < 15 or stamp <= _timestamp(locked["locked_at"])
                or record.get("mode") not in {"fusion", "degraded_68_32"}):
            raise ValueError("前瞻记录的交易日、可用时间或哈希链不符。")
        names = {*(name + ".parquet" for name in TABLES), "plans.json"}
        if set(record.get("files", {})) != names:
            raise ValueError("前瞻每日证据文件清单不完整。")
        if any(_sha(folder / name) != digest for name, digest in record["files"].items()):
            raise ValueError("前瞻每日证据文件的摘要不符。")
        journal.append(record)
    return journal


def _attempt(root: Path, day: str, message: str) -> dict:
    result = {"status": "abstain", "as_of": day, "reason": message,
              "observed_at": _now().isoformat(timespec="seconds")}
    write_json(root / "forward-attempt.json", result)
    return result


def status(*, root: Path | None = None) -> dict:
    """Report verified capture progress and whether acceptance is ready."""
    root = root or root_path()
    base = {"state": "shadow", "prospective_sessions": 0, "required_sessions": REQUIRED_SESSIONS}
    if not (root / "forward-lock.json").is_file():
        return {**base, "status": "not_locked"}
    try:
        locked = _lock_record(root)
        calendar = trading_sessions()
        journal = _journal(root, locked, calendar)
        missing_index = len(journal)
        pending = calendar[calendar >= pd.Timestamp(locked["first_session"])]
        next_date = pending[missing_index].date().isoformat() if missing_index < len(pending) else None
        now = _now().date().isoformat()
        observed = sum(row["mode"] == "fusion" for row in journal)
        complete = len(journal) >= REQUIRED_SESSIONS and all(row["mode"] == "fusion" for row in journal[:REQUIRED_SESSIONS])
        state = "missing_session" if next_date and next_date < now else "ready_for_acceptance" if complete else "collecting"
        capturable = max(0, len(pending) - 1)
        calendar_last = calendar[-1].date().isoformat() if len(calendar) else None
        attempt = root / "forward-attempt.json"
        return {**base, "status": state, "prospective_sessions": observed,
                "shadow_sessions": missing_index, "degraded_sessions": missing_index - observed,
                "lock_sha256": locked["sha256"], "winner": locked["winner"], "first_session": locked["first_session"],
                "development_run_id": locked["development_run_id"],
                "calendar_last_session": calendar_last, "calendar_capturable_sessions": capturable,
                "calendar_warning": ("已核验的日历尚未覆盖 60 个交易日及其下一开盘日。"
                                     if capturable < REQUIRED_SESSIONS else None),
                "next_session": next_date, "as_of": journal[-1]["session"] if journal else None,
                "last_attempt": _read(attempt) if attempt.is_file() else None}
    except (OSError, ValueError, KeyError, TypeError, rag_shadow.ShadowIntegrityError) as error:
        return {**base, "status": "blocked", "reason": str(error)}


def _rag_for_day(locked: dict, day: str, dates: dict, now: datetime,
                 source: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    source = source or rag_shadow.root_path()
    rag_id = locked["rag_candidate_id"]
    candidate = rag_shadow._record(source, rag_id)
    if sorted(candidate["identity"]["scope"]) != locked["scope"]:
        raise ValueError("RAG 与融合模型锁定股票池不同。")
    path = rag_shadow._snapshot_path(source, rag_id, "shadow", day)
    digest = _sha(path)
    snap = rag_shadow._snapshot(source, rag_id, "shadow", day)
    if digest != _sha(path):
        raise ValueError("核验过程中影子快照发生变化。")
    meta = snap["metadata"]
    observed = _timestamp(snap["published_at"])
    if (meta["data_date"] != day or meta["index_date"] != day or meta["index_revision"] != dates["index_revision"]
            or observed > now or observed.date().isoformat() != day or observed.hour < 15):
        raise ValueError("缺少与原价仓和 RAG 索引一致的当日快照。")
    base = _run_dir(meta["run_id"]) / "data_snapshots"
    market, predictions = base / "market.parquet", base / "forecast.parquet"
    if _sha(market) != meta["market_sha256"] or _sha(predictions) != meta["forecast_sha256"]:
        raise ValueError("RAG 已封存行情或预测摘要不符。")
    quotes = pd.read_parquet(market)
    forecasts = pd.read_parquet(predictions).rename(columns={"q50": "rag_score"})
    fields = ["stock", "date", "rag_score", "absolute_q50", "rag_available"]
    return quotes, forecasts[fields], {"source_run_id": meta["run_id"], "snapshot_sha256": snap["sha256"],
                                      "file_sha256": digest, "bundle_sha256": meta.get("source", {}).get("bundle_sha256"),
                                      "benchmark_close": meta["benchmark_close"], "observed_at": observed.isoformat()}


def _fresh_expert(locked: dict, day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Infer using the registered frozen 68/32 component models and current verified bars."""
    from . import rag_expert_fusion as fusion

    # Access the archived baseline independently of the current mutable selection pointer.
    baseline_run = getattr(fusion, "BASE_EXPERT_RUN", "knn60-multimodal40-full-v1")
    base = expert_fallback.load(_run_dir(baseline_run))
    release = expert_tuned_fallback.resolve_version(base, locked["base_expert_version"])
    if not release or release["release_id"] != locked["base_expert_release"]:
        raise ValueError("未找到锁定专家版本的可复算登记。")
    spec = {"symbol": locked["scope"][0], "start": day, "end": day, "release": release,
            "arm": release["arm"], "release_id": release["release_id"], "cost": "normal",
            "source_run_id": release["source_run_id"], "model_version": release["model_version"]}
    inputs = expert_replay._inputs(spec)
    timeline = expert_replay._timeline(inputs)
    stamp = pd.Timestamp(day)
    if (list(timeline.requested) != [stamp] or timeline.assignment.get(stamp) != inputs.versions[-1]
            or day <= inputs.versions[-1].end):
        raise ValueError("专家模型未覆盖当日。")
    bounded = replace(timeline, sessions=pd.DatetimeIndex([stamp]), assignment={stamp: timeline.assignment[stamp]})
    market_status = pd.DataFrame(columns=["date", "stock", "market_status", "source"])
    trade, statuses, forecasts, evidence = expert_tail_replay.generate_tail(inputs, bounded, pd.DataFrame(), market_status)
    if (evidence.get("generated_dates") != [day]
            or expert_tail_replay.input_revision() != inputs.identity["local_tail_inputs"]):
        raise ValueError("专家当日的已核验原价或数据版本在推理时变化。")
    selected = forecasts.loc[forecasts["stock"].isin(locked["scope"])]
    if selected.empty:
        raise ValueError("当前锁定股票池缺少当日的专家分数。")
    columns = {"knn_q50": "knn_score", "multimodal_q50": "multimodal_score"}
    proof = {"release_id": release["release_id"], "model_version": release["model_version"],
             "model_fold": inputs.versions[-1].fold, "fit_label_end": inputs.versions[-1].last_fit_label,
             "inference": evidence, "benchmark_close": float(timeline.benchmark.loc[stamp, "close"])}
    return (trade.loc[trade["stock"].isin(locked["scope"])], statuses.loc[statuses["stock"].isin(locked["scope"])],
            selected[["date", "stock", *columns]].rename(columns=columns).reset_index(drop=True), proof)


def _expert_for_day(locked: dict, day: str, market: pd.DataFrame, benchmark_close: float) -> tuple[pd.DataFrame, dict]:
    trade, _, selected, proof = _fresh_expert(locked, day)
    prices = ("trade_open", "trade_close")
    quotes = trade[["stock", *prices]].merge(market[["stock", *prices]], on="stock", suffixes=("_expert", "_rag"))
    quotes = quotes.loc[quotes["stock"].isin(selected["stock"])]
    if (len(quotes) != len(selected) or not np.isclose(proof["benchmark_close"], benchmark_close, rtol=0, atol=1e-8)
            or not np.allclose(quotes[[name + "_expert" for name in prices]].to_numpy(dtype=float),
                               quotes[[name + "_rag" for name in prices]].to_numpy(dtype=float), rtol=0, atol=.00001)):
        raise ValueError("融合两路评分未使用同一日的已核验原价或沪深 300 收盘数据。")
    return selected, proof


def _fallback_market(trade: pd.DataFrame, statuses: pd.DataFrame, scope: list[str], day: str) -> pd.DataFrame:
    """Require verified execution evidence for each security before continuing the existing account."""
    stamp = pd.Timestamp(day)
    frame = trade.drop(columns=["market_status"], errors="ignore").set_index("stock").reindex(scope).rename_axis("stock")
    status = statuses.loc[pd.to_datetime(statuses["date"]).eq(stamp)].set_index("stock").reindex(scope)
    roster = rag_shadow_jobs._roster().reindex(scope)
    delisted = pd.to_datetime(roster["delist_date"]).le(stamp)
    if delisted.any():
        provenance = roster.loc[delisted, ["source", "source_url"]].astype("string").fillna("")
        if not provenance.map(lambda value: bool(value.strip())).all(axis=None):
            raise ValueError("回退名录存在来源未经核验的退市记录。")
        status.loc[delisted, "market_status"] = "delisted"
        status.loc[delisted, "source"] = roster.loc[delisted, "source"]
    state = status["market_status"]
    traded = frame["has_trade_price"].eq(True)
    known_nontrading = state.isin(["suspended", "delisted"])
    if (not (traded ^ known_nontrading).all()
            or not np.isfinite(frame.loc[traded, ["trade_open", "trade_close", "amount", "volume"]]).all(axis=None)
            or not (frame.loc[traded, ["trade_open", "trade_close", "amount", "volume"]] > 0).all(axis=None)
            or frame.loc[traded, "source"].isna().any() or status.loc[known_nontrading, "source"].isna().any()):
        raise ValueError("RAG 源缺失，68/32 回退无法核验锁定证券的原价或停牌状态。")
    frame["date"] = stamp
    frame["market_status"] = state.where(~traded, "trading")
    frame.loc[known_nontrading, "source"] = status.loc[known_nontrading, "source"]
    frame["signal_eligible"] = traded & frame["signal_eligible"].eq(True)
    return frame.reset_index()


def _history(root: Path, journal: list[dict], current: dict[str, pd.DataFrame], day: str,
             benchmark_close: float) -> tuple[FrozenInputs, pd.DataFrame, pd.DataFrame]:
    columns = ("market", "expert", "rag")
    batches = {name: [pd.read_parquet(_directory(root, row["session"]) / f"{name}.parquet") for row in journal]
               for name in columns}
    combined = {name: pd.concat([*batches[name], current[name]], ignore_index=True) for name in columns}
    closes = pd.Series([*(record["benchmark_close"] for record in journal), benchmark_close],
                      index=pd.to_datetime([*(record["session"] for record in journal), day]), dtype=float)
    market = combined["market"]
    statuses = market[["date", "stock", "market_status", "source"]]
    data = FrozenInputs(market, closes.index, closes.pct_change().fillna(0.), statuses, rag_shadow_jobs._roster(), {})
    return data, combined["expert"], combined["rag"]


def _records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def _check_intents(result: dict, *, root: Path, journal: list[dict], arm: str, cost: str) -> None:
    operations = result["decision_operations"]
    for prior in journal:
        day = prior["session"]
        reference = _read(_directory(root, day) / "plans.json")["arms"][arm][cost]["intents"]
        actual = _records(operations.loc[operations["signal_date"].eq(day), list(INTENTS)])
        if actual != reference:
            raise ValueError(f"{day} 已封存订单意图与重新结算不一致。")


def _plans(data: FrozenInputs, scored: pd.DataFrame, *, day: str, upcoming: str, winner: str, run_id: str,
           root: Path, journal: list[dict]) -> dict:
    from .rag_expert_fusion import run_policy

    # The next-session placeholder has no market rows. Its simulated rejection cannot appear in outputs.
    sessions = data.sessions.append(pd.DatetimeIndex([pd.Timestamp(upcoming)]))
    planning = replace(data, sessions=sessions, benchmark_returns=data.benchmark_returns.reindex(sessions, fill_value=0.))
    result = {"signal_date": day, "execution_date": upcoming, "arms": {}}
    for arm in ("A", winner):
        result["arms"][arm] = {}
        for cost in COSTS:
            ledger = run_policy(planning, scored, sessions, arm, run_id=run_id, cost=cost)
            _check_intents(ledger, root=root, journal=journal, arm=arm, cost=cost)
            operations = ledger["decision_operations"]
            result["arms"][arm][cost] = {
                "intents": _records(operations.loc[operations["signal_date"].eq(day), list(INTENTS)]),
                "settled_fills": _records(ledger["trades"].loc[ledger["trades"]["date"].eq(day)]),
            }
    return result


def _validated_market_update(record: dict | None, day: str, now: datetime) -> dict:
    if (not record or record.get("target_date") != day or record.get("status") not in {"completed", "partial"}
            or (record.get("coverage") or {}).get("passed") is not True or record.get("schema") != "khquant_market_update_v1"
            or Path(record.get("raw_db_path", "")).resolve() != raw_db_path().resolve()):
        raise ValueError("缺少当日通过覆盖校验的行情更新凭证。")
    finished = _timestamp(record["finished_at"])
    if finished.date().isoformat() != day or finished.hour < 15 or finished > now:
        raise ValueError("行情更新凭证不在当日收盘后可用区间。")
    return {"job_id": record["job_id"], "raw_db_path": record["raw_db_path"], "finished_at": finished.isoformat()}


def _approved_fallback(root: Path, locked: dict) -> bool:
    from my_strategy.model_registry.rag_expert_fusion_release import KIND, verify_release
    from my_strategy.model_registry.registry import default_registry

    entry = default_registry().champion(KIND)
    if (entry is None or entry.run_id != locked["development_run_id"]
            or entry.params.get("development_report_sha256") != locked["development_sha256"]):
        return False
    approved = verify_release(entry, root=root)
    return approved["lock_sha256"] == locked["sha256"]


def capture(day: str, *, root: Path | None = None, update: dict | None = None,
            shadow_root: Path | None = None) -> dict:
    """Capture actual closed-day data and immutable two-arm next-open plans."""
    from .rag_expert_fusion import MIN_RAG_COVERAGE, PORTFOLIO, build_scores

    root = root or root_path()
    day = rag_shadow._day(day)
    if not (root / "forward-lock.json").is_file():
        return {"status": "not_locked", "as_of": day}
    with _lock(root / "forward.lock"):
        try:
            locked = _lock_record(root)
            calendar = trading_sessions()
            journal = _journal(root, locked, calendar)
            if prior := next((item for item in journal if item["session"] == day), None):
                return prior
            now = _now()
            expected = calendar[calendar >= pd.Timestamp(locked["first_session"])].strftime("%Y-%m-%d").tolist()
            index = len(journal)
            if day != now.date().isoformat() or now.hour < 15 or len(expected) <= index + 1 or day != expected[index]:
                return _attempt(root, day, "前瞻只封存当日收盘后的连续交易日，缺少前一交易日证据时停止续算。")
            proof = _validated_market_update(update or rag_shadow_jobs._verified_update(day), day, now)
            dates = rag_shadow._data_dates()
            if dates["data_date"] != day:
                raise ValueError("原价仓缺少当日已验证数据，停止新信号。")
            mode = "fusion"
            try:
                if dates["index_date"] != day or not SHA256.fullmatch(dates["index_revision"] or ""):
                    raise ValueError("RAG 索引缺少当日的已验证数据。")
                raw, rag, rag_proof = (_rag_for_day(locked, day, dates, now, shadow_root) if shadow_root
                                       else _rag_for_day(locked, day, dates, now))
                expert, expert_proof = _expert_for_day(locked, day, raw, rag_proof["benchmark_close"])
                today = {"market": raw, "expert": expert, "rag": rag}
                data, expert_history, rag_history = _history(root, journal, today, day, rag_proof["benchmark_close"])
                scores = build_scores(data, expert_history, rag_history)
                latest = scores.loc[data.frame["date"].eq(pd.Timestamp(day))].copy()
                scorable = latest["base_score"].notna()
                paired = scorable & latest["rag_rank"].notna() & latest["absolute_q50"].notna()
                if int(scorable.sum()) < PORTFOLIO.top_n or int(paired.sum()) / int(scorable.sum()) < MIN_RAG_COVERAGE:
                    raise ValueError("当日共同有效评分覆盖不足。")
            except (OSError, ValueError, KeyError, rag_shadow.ShadowIntegrityError) as error:
                if shadow_root or not _approved_fallback(root, locked):
                    raise
                trade, statuses, expert, expert_proof = _fresh_expert(locked, day)
                raw = _fallback_market(trade, statuses, locked["scope"], day)
                rag = pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "stock": pd.Series(dtype="str"),
                                    "rag_score": pd.Series(dtype="float64"), "absolute_q50": pd.Series(dtype="float64"),
                                    "rag_available": pd.Series(dtype="bool")})
                today = {"market": raw, "expert": expert, "rag": rag}
                rag_proof = {"status": "unavailable", "reason": str(error), "benchmark_close": expert_proof["benchmark_close"]}
                data, expert_history, rag_history = _history(root, journal, today, day, rag_proof["benchmark_close"])
                scores = build_scores(data, expert_history, rag_history)
                latest = scores.loc[data.frame["date"].eq(pd.Timestamp(day))].copy()
                scorable = latest["base_score"].notna()
                paired = pd.Series(False, index=scorable.index)
                if int(scorable.sum()) < PORTFOLIO.top_n:
                    raise ValueError("回退专家分数不足，停止新信号。")
                mode = "degraded_68_32"
            context = create_run_context(task="rag-expert-fusion-forward-capture", as_of_date=day,
                                         data_version=dates["index_revision"] if mode == "fusion" else locked["base_expert_version"],
                                         config={"lock_sha256": locked["sha256"], "mode": mode})
            plans = _plans(data, scores, day=day, upcoming=expected[index + 1], winner=locked["winner"],
                           run_id=context.run_id, root=root, journal=journal)
            today["scores"] = latest.reset_index(drop=True)
            finished = _now()
            refreshed = rag_shadow._data_dates()
            if (finished.date().isoformat() != day or refreshed["data_date"] != day
                    or (mode == "fusion" and refreshed != dates)):
                raise ValueError("核验期间行情、索引或交易日期发生变化。")
            destination = _directory(root, day)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temporary:
                stage = Path(temporary)
                for name in TABLES:
                    _write_table(stage / f"{name}.parquet", today[name])
                write_json(stage / "plans.json", plans)
                record = _with_hash({
                    "schema": CAPTURE_SCHEMA, "status": "captured", "sequence": index + 1, "mode": mode,
                    "session": day, "next_session": expected[index + 1], "captured_at": finished.isoformat(timespec="seconds"),
                    "lock_sha256": locked["sha256"], "previous_sha256": journal[-1]["sha256"] if journal else None,
                    "run_id": context.run_id, "index_revision": dates["index_revision"] if mode == "fusion" else None,
                    "benchmark_close": rag_proof["benchmark_close"], "market_update": proof, "rag": rag_proof, "expert": expert_proof,
                    "coverage": {"expert_rows": int(scorable.sum()), "paired_rows": int(paired.sum())},
                    "files": {path.name: _sha(path) for path in sorted(stage.iterdir())},
                })
                write_json(stage / "manifest.json", record)
                context.write_metadata({"forward_capture_sha256": record["sha256"], "journal_manifest": str(destination / "manifest.json")})
                stage.rename(destination)
            return record
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
            return _attempt(root, day, str(error))


def _actions(path: Path | None, locked: dict) -> dict | None:
    if path is None:
        return None
    authority = (DATA_ROOT / "metadata" / "exchange_corporate_actions").resolve()
    source = Path(path).resolve(strict=True)
    if not source.is_relative_to(authority):
        raise ValueError("公司行动覆盖须来自已核验的交易所公司行动目录。")
    doc = _read(source)
    if (doc.get("schema") != ACTION_SCHEMA or doc.get("scope") != locked["scope"]
            or doc.get("complete") is not True or not isinstance(doc.get("files"), dict) or not doc["files"]):
        raise ValueError("公司行动覆盖证书与锁定股票池不符。")
    for name, checksum in doc["files"].items():
        artifact = (source.parent / name).resolve(strict=True)
        if (Path(name).is_absolute() or not artifact.is_relative_to(source.parent) or not isinstance(checksum, str)
                or not SHA256.fullmatch(checksum) or _sha(artifact) != checksum):
            raise ValueError("公司行动的已验证来源文件缺失或摘要不符。")
    return {**doc, "sha256": _sha(source)}


def _acceptance(root: Path, locked: dict, journal: list[dict]) -> dict:
    result = _checked(root / "forward-acceptance.json", ACCEPTANCE_SCHEMA)
    if (len(journal) != REQUIRED_SESSIONS or any(row["mode"] != "fusion" for row in journal)
            or result.get("lock_sha256") != locked["sha256"]
            or result.get("development_sha256") != locked["development_sha256"]
            or result.get("development_run_id") != locked["development_run_id"] or result.get("winner") != locked["winner"]
            or result.get("sessions") != [row["session"] for row in journal]
            or result.get("capture_sha256") != {row["session"]: row["sha256"] for row in journal}
            or not _timestamp(journal[-1]["captured_at"]) <= _timestamp(result["evaluated_at"]) <= _now()):
        raise ValueError("前瞻验收报告与实际封存的观察序列不同。")
    ledger_dir = _run_dir(result["evaluation_run_id"]) / "backtests"
    expected = {f"{cost}-{arm}-{kind}.parquet" for cost in COSTS for arm in ("A", locked["winner"]) for kind in LEDGERS}
    if (set(result.get("artifacts", {})) != expected
            or any(_sha(ledger_dir / name) != digest for name, digest in result["artifacts"].items())):
        raise ValueError("前瞻验收账本清单或摘要不符。")
    return result


def verify_acceptance(*, root: Path | None = None) -> dict:
    """Verify the optional independent observation report."""
    root = root or root_path()
    locked = _lock_record(root)
    journal = _journal(root, locked, trading_sessions())[:REQUIRED_SESSIONS]
    result = _acceptance(root, locked, journal)
    checks = result["gate"].get("checks") or {}
    if (result["status"] != "accepted" or result["gate"].get("state") != "forward_gate_passed"
            or result["accounting"].get("status") != "verified" or set(checks) != GATE_CHECKS
            or result["gate"].get("accounting") != result["accounting"]
            or not all(value is True for value in checks.values())):
        raise ValueError("融合策略尚未取得独立前瞻验收资格。")
    actions = _actions(Path(result["action_evidence_path"]), locked)
    if not actions or actions["sha256"] != result["action_evidence_sha256"] or actions["sha256"] != result["accounting"]["source_sha256"]:
        raise ValueError("已验收的公司行动覆盖文件发生变化。")
    return result


def accept(*, root: Path | None = None, action_evidence: Path | None = None) -> dict:
    """Rebuild both frozen accounts from the continuous journal and write a gated report."""
    from .rag_expert_fusion import build_scores, run_policy
    from .rag_expert_fusion_risk import accounting_status, forward_gate

    root = root or root_path()
    if not (root / "forward-lock.json").is_file():
        return {"status": "blocked", "reason": "融合策略尚未封存观察窗口。", "prospective_sessions": 0}
    with _lock(root / "forward.lock"):
        locked = _lock_record(root)
        calendar = trading_sessions()
        journal = _journal(root, locked, calendar)[:REQUIRED_SESSIONS]
        if len(journal) != REQUIRED_SESSIONS:
            return {"status": "blocked", "reason": "缺少已按真实盘后时间封存的连续 60 个交易日。",
                    "prospective_sessions": len(journal), "required_sessions": REQUIRED_SESSIONS}
        if any(row["mode"] != "fusion" for row in journal):
            return {"status": "blocked", "reason": "首个 60 日观察窗含 68/32 降级日。",
                    "prospective_sessions": sum(row["mode"] == "fusion" for row in journal),
                    "required_sessions": REQUIRED_SESSIONS}
        path = root / "forward-acceptance.json"
        actions = _actions(action_evidence, locked)
        actions_digest = actions["sha256"] if actions else None
        if path.is_file():
            previous = _acceptance(root, locked, journal)
            if previous["status"] == "accepted" or previous["action_evidence_sha256"] == actions_digest:
                return previous
        final = journal[-1]
        folder = _directory(root, final["session"])
        current = {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("market", "expert", "rag")}
        data, expert, rag = _history(root, journal[:-1], current, final["session"], final["benchmark_close"])
        scored = build_scores(data, expert, rag)
        winner = locked["winner"]
        context = create_run_context(task="rag-expert-fusion-forward-acceptance", as_of_date=final["session"],
                                     data_version=final["index_revision"], config={"lock_sha256": locked["sha256"]})
        scenarios = {cost: {} for cost in COSTS}
        artifacts = {}
        for cost in COSTS:
            for arm in ("A", winner):
                outcome = run_policy(data, scored, data.sessions, arm, run_id=context.run_id, cost=cost)
                _verify_ledger(outcome, data.sessions)
                # The final observation has tomorrow's intent in the journal; tomorrow's prices are outside these 60 days.
                _check_intents(outcome, root=root, journal=journal[:-1], arm=arm, cost=cost)
                scenarios[cost][arm] = outcome
                for name in LEDGERS:
                    filename = f"{cost}-{arm}-{name}.parquet"
                    file = context.subdir("backtests") / filename
                    _write_table(file, outcome[name])
                    artifacts[filename] = _sha(file)
        fold = {"fold": "forward", "scenarios": scenarios}
        accounting = accounting_status(fold, sessions=data.sessions, action_coverage=actions)
        gate = forward_gate(fold, candidate_name=winner, first_session=locked["first_session"],
                            expected_sessions=calendar, accounting=accounting)
        result = _with_hash({
            "schema": ACCEPTANCE_SCHEMA, "status": "accepted" if gate["state"] == "forward_gate_passed" else "blocked",
            "lock_sha256": locked["sha256"], "development_sha256": locked["development_sha256"],
            "development_run_id": locked["development_run_id"], "winner": winner, "evaluation_run_id": context.run_id,
            "sessions": [row["session"] for row in journal], "capture_sha256": {row["session"]: row["sha256"] for row in journal},
            "accounting": accounting, "gate": gate, "artifacts": artifacts, "action_evidence_sha256": actions_digest,
            "action_evidence_path": str(Path(action_evidence).resolve()) if action_evidence is not None else None,
            "evaluated_at": _now().isoformat(timespec="seconds"), "pending_execution_date": final["next_session"],
        })
        write_json(context.subdir("reports") / path.name, result)
        context.write_metadata({"fusion_forward_acceptance_sha256": result["sha256"]})
        write_json(path, result)
        return result


def notify_update(result: dict) -> dict | None:
    """Append an actual observation after the independent RAG shadow snapshot exists."""
    if (root_path() / "forward-lock.json").is_file():
        outcome = capture(result["target_date"], update=result)
        if outcome["status"] == "abstain":
            rag_shadow.LOG.warning("融合前瞻弃权。%s", outcome["reason"])
            return {"status": "skipped", "message": "融合前瞻弃权。" + outcome["reason"]}


def signal(day: str | None = None, *, root: Path | None = None) -> dict:
    """Read an exact-date plan. A stale day cannot stand in for the current plan."""
    root = root or root_path()
    requested = rag_shadow._day(day) if day is not None else None
    try:
        locked = _lock_record(root)
        dates = rag_shadow._data_dates()
        requested = requested or dates["data_date"]
        if requested is None or requested > _now().date().isoformat():
            raise ValueError("请求日期缺少已验证的原价行情。")
        journal = _journal(root, locked, trading_sessions())
        record = next((row for row in journal if row["session"] == requested), None)
        if record is None:
            raise ValueError("所选交易日没有已封存的融合计划。")
        if (requested == dates["data_date"] and record["mode"] == "fusion"
                and (dates["index_date"] != requested or dates["index_revision"] != record["index_revision"])):
            raise ValueError("当日计划的原价或 RAG 索引版本待核对。")
        path = _directory(root, requested)
        scores = pd.read_parquet(path / "scores.parquet")
        scores["date"] = pd.to_datetime(scores["date"]).dt.strftime("%Y-%m-%d")
        return {"status": "ready", "as_of": requested, "next_session": record["next_session"], "mode": record["mode"],
                "lock_sha256": locked["sha256"], "winner": locked["winner"], "run_id": record["run_id"],
                "source": {"rag": record["rag"], "expert": record["expert"], "index_revision": record["index_revision"]},
                "plans": _read(path / "plans.json"), "rows": _records(scores)}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error) as error:
        return {"status": "abstain", "as_of": requested, "reason": str(error)}
