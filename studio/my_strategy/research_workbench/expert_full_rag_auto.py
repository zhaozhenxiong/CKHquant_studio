"""Connect the full-pool RAG round to the existing post-close worker."""

from __future__ import annotations

from collections.abc import Callable
import logging
import os

from my_strategy.core.run_context import stable_hash

from . import evidence_store, expert_api, expert_full_rag_panel as panel, latent_api
from .data_update import trading_sessions


LOG = logging.getLogger(__name__)
REHEARSAL_SESSIONS = 12


def evidence_key(day: str) -> str | None:
    state = evidence_store.status()
    if state.get("status") != "ready" or state.get("latest_date") != day or not state.get("revision"):
        return None
    from . import expert_retraining

    trained = expert_retraining._read()
    source = ({key: trained.get(key) for key in ("snapshot_id", "source_pair")}
              if trained.get("state") == "completed" else {})
    return stable_hash({"mode": "full_pool_rag", "session": day, "index_revision": state["revision"],
                        **({"retraining": source} if source else {})})


class TrainingPending(ValueError):
    """A new candidate must wait for the paired training receipt."""


def training_wait(day: str, automatic: bool) -> str | None:
    """Check only new searches. An already frozen confirmation uses its original pair."""
    from . import expert_retraining

    trained = expert_retraining._read()
    state = trained.get("state", "idle")
    if state not in {"idle", "completed"}:
        if state == "blocked":
            return "完整重训已阻塞，处理训练失败后再生成候选。"
        return "等待本轮普通、趋势专家重训及同快照 RAG 评分全部完成。"
    if state == "idle" and not automatic:
        return None
    through = trained.get("completed_through")
    if not through or through > day or (automatic and expert_retraining._due(day, trained, False)):
        return "等待目标交易日对应的完整重训，暂停生成新候选。"
    if not trained.get("snapshot_id") or any(
        not (trained.get("panels") or {}).get(mode) or not (trained.get("jobs") or {}).get(mode)
        or trained["jobs"][mode] != (trained.get("source_pair") or {}).get(f"{mode}_run_id")
        for mode in ("standard", "trend")
    ):
        return "完整重训的快照、训练对或 RAG 评分记录不完整，暂停生成新候选。"
    return None


def sources() -> dict:
    """Pick the latest verified standard/trend pair with the same full-pool development dates."""
    from . import expert_retraining

    trained = expert_retraining._read()
    pair = trained.get("source_pair") if trained.get("state") == "completed" else None
    if not pair and trained.get("state", "idle") != "idle":
        raise TrainingPending("等待完整重训和评分完成，禁止使用旧训练对。")
    if pair:
        ids = dict.fromkeys(pair[key] for key in ("standard_run_id", "trend_run_id"))
    else:
        catalog = expert_api._rag_panel_overview()
        ids = dict.fromkeys(row["source_run_id"] for row in [*catalog["sources"], *catalog["items"]])
    eligible = []
    for source_id in ids:
        try:
            _, report, config, scope = panel.source_scope(source_id)
            if pair and (config.get("model_spec") or {}).get("snapshot_id") != trained["snapshot_id"]:
                raise ValueError("自动重训来源与封存快照不一致。")
            data_version = report["input_coverage"]["input_version"]
            comparison = stable_hash({"data_version": data_version, "cash": config["initial_cash"],
                                      "fees": config["execution_costs"]})
        except (OSError, ValueError, KeyError, latent_api.RouteError):
            if pair:
                raise
            continue
        eligible.append(scope | {"comparison": comparison})

    def order(row):
        return row["end"], row["start"], row["source_run_id"]

    regular = sorted((row for row in eligible if row["mode"] == "standard"), key=order, reverse=True)
    trend = sorted((row for row in eligible if row["mode"] == "supertrend"), key=order, reverse=True)
    for standard in regular:
        match = next((row for row in trend if all(row[key] == standard[key]
                      for key in ("scope", "windows", "comparison"))), None)
        if match is None:
            continue
        result = {"standard_run_id": standard["source_run_id"], "trend_run_id": match["source_run_id"]}
        if pair and result != pair:
            raise ValueError("自动重训普通、趋势专家的来源与训练记录不一致。")
        if pair and trained.get("panels"):
            reports = {}
            for mode, source in (("standard", standard), ("trend", match)):
                report = panel.metadata(trained["panels"][mode])
                if (any(report[key] != source[key] for key in ("mode", "source_run_id", "source_sha256", "windows"))
                        or report["end"] != trained["completed_through"]):
                    raise ValueError("自动重训 RAG 评分与封存训练来源不一致。")
                reports[mode] = report
            revision = reports["standard"]["index_revision"]
            if not revision or revision != reports["trend"]["index_revision"]:
                raise ValueError("自动重训 RAG 评分使用了不同索引。")
            # Between fits the index advances. Only pin panels that are still current.
            if revision == panel.index_revision():
                result.update({f"{mode}_panel_id": row["run_id"] for mode, row in reports.items()})
        return result
    raise ValueError("尚无股票池和开发交易日一致的全量普通与 SuperTrend 样本外模型。")


def prepare(run_id: str, day: str, *, direct: bool = False) -> dict:
    from . import expert_full_rag_round

    trials = int(os.environ.get("KHQUANT_RAG_TRIALS", expert_full_rag_round.DEFAULT_TRIALS))
    record = expert_full_rag_round.prepare(run_id=run_id, as_of_date=day, trials=trials,
                                           **({"direct": True} if direct else {}), **sources())
    try:
        _prepare_rehearsal(record, day)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, AssertionError, latent_api.RouteError):
        LOG.exception("自动训练候选的历史回测准备失败，等待回放核验。")
    return record


def _prepare_rehearsal(record: dict, day: str) -> None:
    from . import expert_full_rag_confirmation as confirmation

    from . import expert_full_rag_backfill as backfill

    reports = [latent_api._read(latent_api._run_folder(run_id) / confirmation.REPORT)
               for run_id in confirmation.rehearsal_ids()]
    matching = [row for row in reports if row.get("round_id") == record["run_id"]
                and row.get("frozen_selection_sha256") == record["selection_sha256"]]
    frozen_day = record["frozen_at"][:10]
    dates = [date for date in trading_sessions().strftime("%Y-%m-%d")
             if date <= day and date < frozen_day][-REHEARSAL_SESSIONS:]
    if len(dates) < 2:
        return
    complete = [row for row in matching if row.get("segments")]
    if complete:
        confirmation.verified_rehearsal(max(complete, key=lambda row: row["sessions"])["run_id"])
        return
    selected = record["selected"]
    _, _, _, scope = panel.source_scope(selected["source_run_id"])
    if scope["end"] >= dates[0]:
        # Fresh retraining already owns these historical sessions.  It has no
        # post-fit anchor yet, so use its genuine OOF fold predictions directly.
        first = scope["start"]
        last = min(day, scope["end"], dates[-1])
        backfill.build_from_oof(record["run_id"], first, last)
        return
    anchors = [row for row in matching if not row.get("segments")]
    anchor = (confirmation.verified_rehearsal(max(anchors, key=lambda row: row["sessions"])["run_id"])
              if anchors else confirmation.rehearse(record["run_id"], dates[0], dates[-1]))
    # Re-score the new candidate on the same available historical range before default selection.
    starts = [row["start"] for row in reports if row.get("scope") == record.get("scope")
              and row.get("scope_count") == record.get("scope_count") and row.get("segments")]
    if starts and min(starts) < anchor["start"]:
        backfill.build(record["run_id"], anchor["run_id"], min(starts))


def advance(run_id: str, day: str) -> dict:
    from . import expert_full_rag_confirmation

    return expert_full_rag_confirmation.advance(run_id, day)


def consider(run_id: str, *, enabled: bool | Callable[[], bool]) -> dict:
    from my_strategy.model_registry import expert_full_rag_release, strategy_lifecycle
    from . import direct_release

    if direct_release.enabled():
        return {"state": "observation_only", "reason": "已启用研究第一名接管，旧轮独立确认仅留作观察。"}

    if strategy_lifecycle.resolve("production"):
        from . import expert_lifecycle

        return expert_lifecycle.publish_confirmation(run_id, enabled=enabled)
    return expert_full_rag_release.consider(run_id, enabled=enabled)


def selection_summary(record: dict) -> dict:
    from .expert_full_rag_confirmation import calendar_warning

    selected = record["selected"]
    return {"round_id": record["run_id"], "first_session": record["first_session"],
            "calendar_warning": calendar_warning(record),
            "search_summary": record.get("development", {}).get("search_summary"),
            "confirmation_sessions": record["confirmation_sessions"], "selected": {
                key: selected[key] for key in ("entrypoint", "mode", "params", "development_net_return")}}
