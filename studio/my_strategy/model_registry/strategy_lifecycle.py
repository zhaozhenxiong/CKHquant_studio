"""Immutable strategy packages and transactional research/production aliases.

The model table remains the compatibility registry for individual experts. This
module owns complete strategies: an alias changes only with an immutable paired
evaluation, or an explicit, backed-up import of an existing operational release.
"""

from __future__ import annotations

from datetime import datetime
from contextlib import closing
from hashlib import file_digest
import json
import logging
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Any, Callable

from my_strategy.core.run_context import stable_hash
from .registry import ModelRegistry, default_registry
from . import direct_policy

SCHEMA = "khquant_strategy_package_v1"
EVALUATION_SCHEMA = "khquant_strategy_evaluation_v1"
POLICY = "comparable_net_return_v1"
CHECKS = ("cash", "equity", "next_session", "no_leakage", "independent_oos", "risk_constraints")
CHANNELS = ("production", "research_best")
LOG = logging.getLogger(__name__)


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Install additive tables; no existing alias is inferred or overwritten."""
    for sql in (
        "create table if not exists strategy_packages (package_id text primary key, manifest_json text not null, created_at text not null)",
        "create table if not exists strategy_evaluations (evaluation_id text primary key, package_id text not null, evidence_json text not null, created_at text not null)",
        "create table if not exists strategy_aliases (channel text primary key, package_id text not null, revision integer not null, evaluation_id text, updated_at text not null)",
        "create table if not exists strategy_events (event_id integer primary key autoincrement, channel text not null, action text not null, previous_package_id text, package_id text, revision integer not null, evaluation_id text, details_json text not null, created_at text not null)",
    ):
        conn.execute(sql)


def _v3_only(conn: sqlite3.Connection) -> bool:
    """Only the backed-up V3 cutover transaction installs this marker."""
    return conn.execute("select 1 from sqlite_master where type='table' and name='strategy_v3_cutover'").fetchone() is not None


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _snapshot(registry: ModelRegistry, result: dict) -> dict:
    """A failed compatibility export must not disguise a committed publication."""
    try:
        path = registry.export_snapshot()
        result["compatibility_snapshot"] = {"status": "written" if path else "disabled"}
    except (OSError, sqlite3.Error) as error:
        LOG.exception("Strategy alias committed but compatibility snapshot failed: %s", registry.path)
        result["compatibility_snapshot"] = {"status": "failed", "message": str(error)}
    return result


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _copy(value: dict) -> dict:
    return json.loads(_json(value))


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _artifacts(manifest: dict) -> None:
    for receipt in [*manifest.get("artifacts", []), *manifest.get("source_expert", {}).get("artifacts", [])]:
        path = Path(receipt["path"])
        if not path.is_absolute() or not path.is_file() or _sha(path) != receipt["sha256"]:
            raise ValueError(f"策略包产物缺失或摘要不符：{path}")


def _validate_manifest(manifest: dict, *, legacy: bool = False) -> None:
    if manifest.get("schema") != SCHEMA or any(not isinstance(manifest.get(k), str) or not manifest[k]
            for k in ("run_id", "label", "kind", "model_ref", "policy_version")):
        raise ValueError("策略包缺少版本、运行、名称或模型引用。")
    if manifest["policy_version"] != POLICY and not legacy:
        raise ValueError("新策略包须使用明确的统一晋升政策。")
    if legacy:
        if manifest.get("evidence_level") not in {"legacy_operational", "legacy_research"}:
            raise ValueError("历史导入须显式标识原证据等级。")
    else:
        for key in ("source_expert", "universe", "features", "rag", "blend", "portfolio", "execution", "coverage"):
            if not isinstance(manifest.get(key), dict) or not manifest[key]:
                raise ValueError(f"策略包缺少冻结的 {key}。")
        source = manifest["source_expert"]
        if not source.get("source_run_id") or not source.get("model_version") or not manifest.get("data_revision"):
            raise ValueError("策略包缺少专家版本或数据修订。")
        if not manifest["universe"].get("fingerprint") or type(manifest["universe"].get("count")) is not int or manifest["universe"]["count"] <= 0:
            raise ValueError("策略包缺少精确股票池身份。")
        blend = manifest["blend"]
        weights = [blend.get(k) for k in ("knn_weight_pct", "multimodal_weight_pct")]
        rag = manifest["rag"].get("weight_pct")
        if any(type(w) is not int or not 0 <= w <= 100 for w in [*weights, rag]) or sum(weights) != 100:
            raise ValueError("专家融合和 RAG 权重无效。")
        if rag and not manifest["rag"].get("index_revision"):
            raise ValueError("RAG 策略包缺少冻结索引修订。")
        if not manifest.get("artifacts") or not source.get("artifacts"):
            raise ValueError("新策略包须绑定策略和专家产物摘要。")
    _artifacts(manifest)


def register_package(manifest: dict, registry: ModelRegistry | None = None, *, legacy: bool = False) -> dict:
    """Store a content-addressed package without selecting or publishing it."""
    registry = registry or default_registry()
    sealed = _copy(manifest)
    _validate_manifest(sealed, legacy=legacy)
    package_id = stable_hash(sealed)
    payload = _json(sealed)
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if _v3_only(conn) or sealed["kind"] == "adaptive_v3":
            raise ValueError("V3 策略须经专属登记和准入检查。")
        conn.execute("insert or ignore into strategy_packages values (?, ?, ?)", (package_id, payload, _now()))
        row = conn.execute("select manifest_json from strategy_packages where package_id=?", (package_id,)).fetchone()
        if row["manifest_json"] != payload:
            raise ValueError("不可变策略包身份冲突。")
    return {"package_id": package_id, "manifest": sealed}


def _package(conn: sqlite3.Connection, package_id: str) -> dict:
    row = conn.execute("select manifest_json from strategy_packages where package_id=?", (package_id,)).fetchone()
    if row is None:
        raise ValueError("策略包未登记。")
    manifest = json.loads(row["manifest_json"])
    if stable_hash(manifest) != package_id:
        raise ValueError("不可变策略包摘要已经变化。")
    return manifest


def package(package_id: str, registry: ModelRegistry | None = None) -> dict:
    registry = registry or default_registry()
    with registry._connect() as conn:
        return {"package_id": package_id, "manifest": _package(conn, package_id)}


def _readable(package_id: str, manifest: dict, *, channel: str | None = None,
              revision: int = 0, evaluation_id: str | None = None) -> dict:
    legacy = manifest.get("legacy_release", {})
    return {
        "package_id": package_id, "model_id": package_id, "model_version": package_id,
        "backtest_model_id": manifest["model_ref"], "model_ref": manifest["model_ref"],
        "label": manifest["label"], "kind": manifest["kind"], "run_id": manifest["run_id"],
        "source_run_id": manifest.get("source_expert", {}).get("source_run_id", legacy.get("source_run_id")),
        "status": "production" if channel == "production" else "research_only",
        "evidence_level": ("independent_oos" if channel == "production" and evaluation_id else manifest.get("evidence_level", "development")),
        "coverage": manifest.get("coverage", {}), "revision": revision, "channel": channel,
        "evaluation_id": evaluation_id, "manifest": manifest,
    }


def _publication_evidence(conn: sqlite3.Connection, package_id: str, evaluation_id: str) -> dict:
    """Verify a committed publication using immutable small report receipts."""
    evidence = _evaluation(conn, package_id, evaluation_id)
    if evidence.get("basis") == direct_policy.POLICY:
        direct_policy.verify_publication(conn, package_id, evaluation_id, evidence)
        return evidence
    if (not all(evidence["checks"][key] for key in CHECKS)
            or _policy_blockers(_package(conn, package_id), evidence)
            or evidence["candidate_net_return"] <= evidence["incumbent_net_return"]):
        raise ValueError("生产策略的独立比较证据不再满足已发布政策。")
    event = conn.execute(
        "select * from strategy_events where channel='production' and action='activated' and package_id=? and evaluation_id=? order by revision desc limit 1",
        (package_id, evaluation_id),
    ).fetchone()
    if event is None or event["previous_package_id"] != evidence["compared_incumbent_id"]:
        raise ValueError("生产策略缺少与比较现任一致的实际发布事件。")
    details = json.loads(event["details_json"])
    if details.get("comparison_id") != evidence["comparison_id"] or details.get("policy_version") != POLICY:
        raise ValueError("实际发布事件与封存比较口径不同。")
    if (details.get("preflight") != evidence.get("preflight")
            or evidence.get("incumbent_revision", event["revision"] - 1) != event["revision"] - 1):
        raise ValueError("生产交接凭证或上一版修订号与发布事件不一致。")
    return evidence


def _policy_blockers(manifest: dict, evidence: dict) -> list[str]:
    """Enforce the sealed rule at commit and on reads. Legacy releases retain their policy."""
    gate = evidence.get("comparison", {}).get("promotion_gate") or {}
    if "selection_policy" in manifest or gate:
        if gate.get("passed") is not True or gate.get("blockers"):
            return list(gate.get("blockers") or ["promotion_gate"])
        handover = evidence.get("preflight") or {}
        cost = handover.get("switch_cost")
        if (handover.get("package_id") != evidence["package_id"] or not handover.get("ledger_run_id")
                or type(cost) not in (int, float) or not isfinite(cost) or cost < 0):
            return ["handover"]
        policy = manifest.get("selection_policy") or {}
        minimum = policy.get("gates", {}).get("min_edge")
        if (not policy.get("version") or gate.get("version") != policy["version"]
                or type(minimum) not in (float, int) or not isfinite(minimum) or minimum < 0
                or gate.get("switch_cost") != cost or gate.get("required_edge") != cost + minimum
                or not handover.get("previous_run_id") or not handover.get("day")
                or handover.get("previous_package_id") != evidence["compared_incumbent_id"]
                or not evidence.get("incumbent_revision")
                or handover.get("previous_revision") != evidence["incumbent_revision"]):
            return ["promotion_gate"]
        if evidence["candidate_net_return"] - evidence["incumbent_net_return"] <= cost + minimum + 1e-12:
            return ["switch_cost"]
    return []


def _report_artifacts(manifest: dict) -> None:
    # Native weights and large prediction tables are verified during activation;
    # reading production state rechecks the small package/configuration reports.
    reports = [item for item in manifest.get("artifacts", []) if Path(item["path"]).suffix == ".json"]
    _artifacts({"artifacts": reports})


def _resolve(conn: sqlite3.Connection, channel: str, *, verify_evidence: bool = True) -> dict | None:
    if conn.execute("select 1 from sqlite_master where type='table' and name='strategy_aliases'").fetchone() is None:
        return None
    row = conn.execute("select * from strategy_aliases where channel=?", (channel,)).fetchone()
    if _v3_only(conn):
        from . import v3_lifecycle

        return v3_lifecycle._resolve(conn, channel, row)
    if row is None:
        return None
    manifest = _package(conn, row["package_id"])
    if channel == "production" and verify_evidence:
        event = conn.execute("select package_id, evaluation_id from strategy_events where channel='production' and revision=? order by event_id desc limit 1", (row["revision"],)).fetchone()
        if event is None or (event["package_id"], event["evaluation_id"]) != (row["package_id"], row["evaluation_id"]):
            raise ValueError("生产通道与实际发布事件的版本或代次不一致。")
    evidence = {}
    if channel == "production" and row["evaluation_id"] and verify_evidence:
        evidence = _publication_evidence(conn, row["package_id"], row["evaluation_id"])
        _report_artifacts(manifest)
    result = _readable(row["package_id"], manifest, channel=channel,
                       revision=row["revision"], evaluation_id=row["evaluation_id"])
    if evidence.get("basis") == direct_policy.POLICY:
        result["evidence_level"] = "development"
    return result


def resolve(channel: str = "production", registry: ModelRegistry | None = None) -> dict | None:
    if channel not in CHANNELS:
        raise ValueError("未知策略通道。")
    registry = registry or default_registry()
    with registry._connect() as conn:
        return _resolve(conn, channel)


def candidate_identity(receipt: dict) -> dict:
    """Project the sealed policy receipt without its parameter-search trace."""
    return {key: value for key, value in receipt.items() if key != "trials"}


def published_archive(entry, registry: ModelRegistry | None = None) -> bool:
    """Allow a prospective compatibility archive only after real publication.

    Compatibility rows remain candidates: the authoritative lifecycle belongs
    to the package alias. A retired package remains readable as published history.
    """
    from .expert_full_rag_release import KIND, is_prospective

    if entry.kind != KIND or not is_prospective(entry):
        return False
    if not isinstance(entry.params.get("candidate"), dict) or not entry.params["candidate"]:
        return False
    registry = registry or default_registry()
    try:
        with registry._connect() as conn:
            if conn.execute("select 1 from sqlite_master where type='table' and name='strategy_events'").fetchone() is None:
                return False
            rows = conn.execute("select distinct package_id, evaluation_id from strategy_events where channel='production' and action='activated' and evaluation_id is not null").fetchall()
            for row in rows:
                manifest = _package(conn, row["package_id"])
                if (manifest["run_id"] != entry.run_id
                        or candidate_identity(manifest.get("candidate_receipt") or {}) != candidate_identity(entry.params["candidate"])):
                    continue
                evidence = _publication_evidence(conn, row["package_id"], row["evaluation_id"])
                report = evidence["report"]
                if (Path(entry.report_path).resolve() != Path(report["path"]).resolve()
                        or entry.params.get("comparison_sha256") != report["sha256"]):
                    return False
                _report_artifacts(manifest)
                return True
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        LOG.warning("Published archive cannot be verified for %s: %s", entry.model_id, error)
    return False


def _events(conn: sqlite3.Connection, limit: int = 30) -> list[dict]:
    if conn.execute("select 1 from sqlite_master where type='table' and name='strategy_events'").fetchone() is None:
        return []
    rows = conn.execute("select * from strategy_events order by event_id desc limit ?", (max(1, min(limit, 200)),)).fetchall()
    return [dict(row) | {"details": json.loads(row["details_json"])} for row in rows]


def events(registry: ModelRegistry | None = None, *, limit: int = 30) -> list[dict]:
    registry = registry or default_registry()
    with registry._connect() as conn:
        return _events(conn, limit)


def committed_publication(round_id: str, registry: ModelRegistry | None = None) -> dict | None:
    """Recover an interrupted release from its immutable activation, even after a later rollback."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin")
        if conn.execute("select 1 from sqlite_master where name='strategy_events' and type='table'").fetchone() is None:
            return None
        row = conn.execute("""
            select e.* from strategy_events e join strategy_packages p on e.package_id=p.package_id
            where e.channel='production' and e.action='activated' and json_extract(p.manifest_json, '$.run_id')=?
            order by e.revision desc limit 1
        """, (round_id,)).fetchone()
        if row is None:
            return None
        package_id, evaluation_id = row["package_id"], row["evaluation_id"]
        manifest = _package(conn, package_id)
        evidence = _publication_evidence(conn, package_id, evaluation_id)
        direct = evidence.get("basis") == direct_policy.POLICY
        previous = evidence["previous_package_id"] if direct else evidence["compared_incumbent_id"]
        if manifest["run_id"] != round_id or row["previous_package_id"] != previous:
            raise ValueError("生产发布记录和确认对照不一致。")
        active = conn.execute("select package_id,revision from strategy_aliases where channel='production'").fetchone()
        if (active is None or active["revision"] < row["revision"]
                or active["revision"] == row["revision"] and active["package_id"] != package_id):
            raise ValueError("当前生产版本与登记事件不一致。")
        publication_id = json.loads(row["details_json"]).get("publication_id")
        comparison = {**(evidence.get("comparison") or {}),
                      "compared_incumbent_id": evidence["compared_incumbent_id"],
                      "candidate_net_return": evidence["candidate_net_return"],
                      "incumbent_net_return": evidence["incumbent_net_return"]}
        return {"state": "activated", "package_id": package_id, "evaluation_id": evaluation_id,
                "revision": row["revision"], "publication_id": publication_id, "recovered": True,
                "superseded": active["revision"] > row["revision"], "comparison": None if direct else comparison,
                **({"basis": direct_policy.POLICY, "previous_package_id": previous} if direct else {}),
                "preflight": evidence.get("preflight")}


def context(registry: ModelRegistry | None = None) -> dict:
    """Return both aliases from one SQLite read snapshot and a separate expert."""
    from .expert_release import source_strategy

    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin")
        if _v3_only(conn):
            from . import v3_lifecycle

            return v3_lifecycle._context(conn)
        production, research = (_resolve(conn, lane) for lane in CHANNELS)
        restore = _rollback_plan(conn, production)
        manual_ids = list(dict.fromkeys(row["package_id"] for row in _manual_candidate_rows(conn)))
        history = _events(conn)
    source = source_strategy(registry, production_context=production)
    return {"production": production, "research_best": research, "source_expert": source,
            "migration_required": production is None, "rollback": restore, "manual_package_ids": manual_ids,
            "policy": {"version": POLICY, "min_gain": 0,
                "comparison_cost": "double", "required_checks": list(CHECKS)}, "events": history}


def _checked_evidence(evidence: dict, package_id: str) -> None:
    if (evidence.get("schema") != EVALUATION_SCHEMA or evidence.get("policy_version") != POLICY
            or evidence.get("package_id") != package_id or not evidence.get("comparison_id")
            or not isinstance(evidence.get("compared_incumbent_id"), (str, type(None)))):
        raise ValueError("比较证据缺少候选、现任、同口径身份或政策版本。")
    if any(type(evidence.get(key)) not in (int, float) or not isfinite(evidence[key])
           for key in ("candidate_net_return", "incumbent_net_return")):
        raise ValueError("比较收益必须是有限数值。")
    if not isinstance(evidence.get("checks"), dict) or any(type(evidence["checks"].get(key)) is not bool for key in CHECKS):
        raise ValueError("比较证据必须显式记录所有工程及独立样本外检查。")
    receipt = evidence.get("report", {})
    if not receipt.get("path") or not receipt.get("sha256"):
        raise ValueError("比较证据缺少封存报告。")
    _artifacts({"artifacts": [receipt]})


def record_evaluation(package_id: str, evidence: dict, registry: ModelRegistry | None = None) -> dict:
    registry = registry or default_registry()
    sealed = _copy(evidence)
    _checked_evidence(sealed, package_id)
    evaluation_id = stable_hash(sealed)
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if _v3_only(conn):
            raise ValueError("V3 不能使用旧版评估入口。")
        _package(conn, package_id)
        if sealed["compared_incumbent_id"] is not None:
            _package(conn, sealed["compared_incumbent_id"])
        # A report path is an immutable evidence receipt, including before an
        # alias is selected. Rehashing an edited cache cannot create new truth.
        rows = conn.execute("select evaluation_id, evidence_json from strategy_evaluations where json_extract(evidence_json, '$.report.path')=?",
                            (sealed["report"]["path"],)).fetchall()
        for row in rows:
            previous = json.loads(row["evidence_json"])
            if stable_hash(previous) != row["evaluation_id"]:
                raise ValueError("不可变比较证据已经变化。")
            if previous["report"]["sha256"] != sealed["report"]["sha256"]:
                raise ValueError("已登记比较报告的摘要与 SQLite 封存记录不同，不能重新登记改写后的报告。")
        conn.execute("insert or ignore into strategy_evaluations values (?, ?, ?, ?)",
                     (evaluation_id, package_id, _json(sealed), _now()))
    return {"evaluation_id": evaluation_id, **sealed}


def _evaluation(conn: sqlite3.Connection, package_id: str, evaluation_id: str) -> dict:
    row = conn.execute("select * from strategy_evaluations where evaluation_id=? and package_id=?", (evaluation_id, package_id)).fetchone()
    if row is None:
        raise ValueError("候选缺少登记的比较证据。")
    evidence = json.loads(row["evidence_json"])
    if stable_hash(evidence) != evaluation_id:
        raise ValueError("不可变比较证据已经变化。")
    _checked_evidence(evidence, package_id)
    return evidence


def _manual_candidate_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Inventory IDs only. The worker verifies receipts separately, never on every UI poll."""
    if conn.execute("select 1 from sqlite_master where type='table' and name='strategy_packages'").fetchone() is None:
        return []
    return conn.execute("""
        select p.package_id, e.evaluation_id from strategy_packages p
        left join strategy_evaluations e on e.package_id = p.package_id
        where json_extract(p.manifest_json, '$.kind') = 'expert_result'
          and json_extract(p.manifest_json, '$.variant') in ('portfolio', 'joint', 'blend_weight')
          and json_extract(p.manifest_json, '$.rag.panel_run_id') is not null
        order by p.package_id, e.evaluation_id
    """).fetchall()


def manual_rag_candidates(registry: ModelRegistry | None = None) -> list[dict]:
    """Read sealed manual winners and their checks, never import their performance into a new round."""
    registry = registry or default_registry()
    results = []
    with registry._connect() as conn:
        conn.execute("begin")
        for row in _manual_candidate_rows(conn):
            key = row["package_id"]
            item = {"package_id": key}
            try:
                manifest = _package(conn, key)
                evidence = _evaluation(conn, key, row["evaluation_id"])
                if not all(evidence["checks"].get(k) is True for k in CHECKS if k != "independent_oos"):
                    raise ValueError("手工候选账本、时点或组合约束未通过核验。")
                item.update(manifest=manifest, evaluation_id=row["evaluation_id"])
            except (ValueError, OSError, KeyError) as error:
                item["reason"] = str(error)
            results.append(item)
    return results


def _publication_id(action: str, package_id: str, revision: int, evaluation_id: str | None,
                    previous: str | None, preflight: dict | None) -> str:
    # Bind the handover independently of the new model's potentially unreadable files.
    return stable_hash({"action": action, "package_id": package_id, "revision": revision,
                        "evaluation_id": evaluation_id, "previous": previous,
                        **({"preflight": preflight} if preflight else {})})


def _switch(conn: sqlite3.Connection, channel: str, package_id: str, previous: dict | None,
            evaluation_id: str | None, action: str, details: dict, *, v3: bool = False) -> dict:
    if _v3_only(conn) != v3:
        raise ValueError("策略通道已隔离，禁止跨版本发布或回退。")
    revision = previous["revision"] + 1 if previous else 1
    stamp = _now()
    if channel == "production":
        details = {**details, "publication_id": _publication_id(action, package_id, revision, evaluation_id,
                   previous and previous["package_id"], details.get("preflight"))}
    conn.execute("insert into strategy_aliases values (?, ?, ?, ?, ?) on conflict(channel) do update set package_id=excluded.package_id, revision=excluded.revision, evaluation_id=excluded.evaluation_id, updated_at=excluded.updated_at",
                 (channel, package_id, revision, evaluation_id, stamp))
    conn.execute("insert into strategy_events(channel, action, previous_package_id, package_id, revision, evaluation_id, details_json, created_at) values (?, ?, ?, ?, ?, ?, ?, ?)",
                 (channel, action, previous["package_id"] if previous else None, package_id, revision, evaluation_id, _json(details), stamp))
    return {"state": action, **({"publication_id": details["publication_id"]} if channel == "production" else {}),
            **_readable(package_id, _package(conn, package_id), channel=channel,
                                       revision=revision, evaluation_id=evaluation_id)}


def consider_research(package_id: str, evaluation_id: str, registry: ModelRegistry | None = None,
                      *, new_cohort: bool = False, expected_revision: int | None = None) -> dict:
    """Replace research only with paired evidence against its captured incumbent.

    ``new_cohort`` remains a compatibility argument; a new data window never
    resets the incumbent's return or exempts a legacy import from comparison.
    """
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if _v3_only(conn):
            return {"state": "v3_only"}
        if direct_policy.configured(conn):
            return {"state": "direct_only"}
        evidence = _evaluation(conn, package_id, evaluation_id)
        if not all(evidence["checks"][key] for key in CHECKS if key != "independent_oos"):
            return {"state": "invalid_evidence"}
        current = _resolve(conn, "research_best")
        if expected_revision is not None and (current["revision"] if current else 0) != expected_revision:
            return {"state": "research_changed"}
        if current and current["package_id"] == package_id:
            return {"state": "already_selected", **current}
        if current:
            if expected_revision is None or evidence["compared_incumbent_id"] != current["package_id"]:
                return {"state": "comparison_pending", "reason": "须在同一开发口径重放当前研究最优，并绑定其版本与修订号。"}
            if evidence["candidate_net_return"] <= evidence["incumbent_net_return"]:
                return {"state": "not_replaced", **current,
                        "reason": "候选开发扣费净收益未严格超过现研究最优，保留原默认。",
                        "candidate_net_return": evidence["candidate_net_return"],
                        "incumbent_net_return": evidence["incumbent_net_return"]}
        result = _switch(conn, "research_best", package_id, current, evaluation_id, "selected", {"comparison_id": evidence["comparison_id"], "new_cohort": new_cohort})
    return _snapshot(registry, result)


def activate(package_id: str, *, expected_package_id: str | None, expected_revision: int,
             evaluation_id: str, enabled: bool = True, registry: ModelRegistry | None = None) -> dict:
    """Atomically publish a strictly better independently evaluated candidate."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if _v3_only(conn):
            return {"state": "v3_only"}
        if direct_policy.configured(conn):
            return {"state": "direct_only"}
        current = _resolve(conn, "production")
        if (current["package_id"] if current else None, current["revision"] if current else 0) != (expected_package_id, expected_revision):
            return {"state": "incumbent_changed"}
        if current is None:
            return {"state": "migration_required"}
        evidence = _evaluation(conn, package_id, evaluation_id)
        manifest = _package(conn, package_id)
        if current and current["package_id"] == package_id:
            return {"state": "already_active", **current}
        if evidence["compared_incumbent_id"] != expected_package_id:
            return {"state": "incumbent_changed"}
        if not enabled:
            return {"state": "promotion_disabled"}
        if manifest.get("evidence_level", "").startswith("legacy_"):
            return {"state": "legacy_evidence_only"}
        if not all(evidence["checks"][key] for key in CHECKS):
            return {"state": "evidence_incomplete", "blockers": [key for key in CHECKS if not evidence["checks"][key]]}
        if blockers := _policy_blockers(manifest, evidence):
            return {"state": "evidence_incomplete", "blockers": blockers,
                    "reason": (evidence.get("comparison", {}).get("promotion_gate") or {}).get("reason") or "新轮晋升证据不足。"}
        if evidence.get("incumbent_revision", expected_revision) != expected_revision:
            return {"state": "incumbent_changed"}
        _validate_manifest(manifest)
        if evidence["candidate_net_return"] <= evidence["incumbent_net_return"]:
            return {"state": "not_replaced"}
        retired = conn.execute("select 1 from strategy_events where channel='production' and action='rolled_back' and previous_package_id=? limit 1", (package_id,)).fetchone()
        if retired:
            return {"state": "rolled_back", "reason": "已回滚版本需新建候选并重新评估。"}
        details = {"comparison_id": evidence["comparison_id"], "policy_version": POLICY}
        if evidence.get("preflight"):
            details["preflight"] = evidence["preflight"]
        result = _switch(conn, "production", package_id, current, evaluation_id, "activated", details)
    return _snapshot(registry, result)


def _rollback_plan(conn: sqlite3.Connection, current: dict | None, *, verify_all: bool = False) -> dict:
    """Follow the original activation edge even after successive rollbacks."""
    if not current:
        return {"allowed": False, "state": "migration_required", "reason": "生产策略尚未迁入统一登记。"}
    event = conn.execute(
        "select revision, previous_package_id from strategy_events where channel='production' and action='activated' "
        "and package_id=? and revision<=? order by revision desc limit 1",
        (current["package_id"], current["revision"]),
    ).fetchone()
    if not event or not event["previous_package_id"]:
        return {"allowed": False, "state": "no_predecessor", "reason": "当前生产版本没有可恢复的上一版。"}
    previous_id = event["previous_package_id"]
    prior = conn.execute(
        "select package_id, evaluation_id from strategy_events where channel='production' and revision=?",
        (event["revision"] - 1,),
    ).fetchone()
    if not prior or prior["package_id"] != previous_id:
        return {"allowed": False, "state": "restore_unavailable", "reason": "生产发布记录缺少对应的上一版。"}
    try:
        previous = _package(conn, previous_id)
        if not prior["evaluation_id"] and previous.get("evidence_level") != "legacy_operational":
            raise ValueError("上一版缺少独立晋升记录。")
        # Polling verifies the small receipts. Rehash all weights before switching.
        if verify_all:
            _artifacts(previous)
        else:
            _report_artifacts(previous)
            _report_artifacts(previous.get("source_expert", {}))
        if prior["evaluation_id"]:
            _publication_evidence(conn, previous_id, prior["evaluation_id"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        LOG.warning("Cannot verify rollback predecessor %s: %s", previous_id, error)
        return {"allowed": False, "state": "restore_unavailable", "reason": "上一版生产策略的封存证据未通过核验。"}
    return {"allowed": True, "state": "available", "reason": "可恢复当前版本晋升前的生产策略。",
            "target_package_id": previous_id, "label": previous["label"], "evaluation_id": prior["evaluation_id"]}


def _recovery_identity(conn: sqlite3.Connection) -> dict | None:
    """Only the alias and matching publication event authorize a recovery target."""
    if conn.execute("select 1 from sqlite_master where name='strategy_aliases' and type='table'").fetchone() is None:
        return None
    alias = conn.execute("select package_id,revision,evaluation_id from strategy_aliases where channel='production'").fetchone()
    if alias is None:
        return None
    event = conn.execute("select package_id,evaluation_id from strategy_events where channel='production' and revision=?",
                         (alias["revision"],)).fetchall()
    if len(event) != 1 or any(alias[k] != event[0][k] for k in ("package_id", "evaluation_id")):
        raise ValueError("生产登记和发布历史不一致，停止回滚。")
    return dict(alias)


def _rollback_origin(conn: sqlite3.Connection, current: dict, target: str) -> dict | None:
    """Only the activation at this exact revision can authorize its outgoing close."""
    event = conn.execute("""select details_json from strategy_events where channel='production'
        and action='activated' and revision=? and package_id=? and evaluation_id=? and previous_package_id=?""",
        (current["revision"], current["package_id"], current["evaluation_id"], target)).fetchone()
    if event is None:
        return None
    details = json.loads(event["details_json"])
    proof = details.get("preflight") or {}
    if (not proof.get("previous_run_id") or not proof.get("day")
            or proof.get("package_id") != current["package_id"] or proof.get("previous_package_id") != target
            or proof.get("previous_revision") != current["revision"] - 1
            or details.get("publication_id") != _publication_id("activated", current["package_id"],
               current["revision"], current["evaluation_id"], target, proof)):
        return None
    return {k: proof[k] for k in ("day", "previous_run_id", "previous_package_id", "previous_revision")}


def rollback_origin(current: dict, target: str, registry: ModelRegistry | None = None) -> dict | None:
    """Allow recovery before the new release's first report, without trusting client data."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin")
        live = _recovery_identity(conn)
        if not live or any(live[k] != current[k] for k in ("package_id", "revision")):
            raise ValueError("生产版本已变化，请刷新后重新核对。")
        return _rollback_origin(conn, live, target)


def recovery_context(registry: ModelRegistry | None = None) -> dict:
    """Read-only rescue view. A damaged current report cannot hide the verified predecessor."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin")
        if _v3_only(conn):
            return {"production": _recovery_identity(conn), "rollback": {"allowed": False, "state": "v3_only"},
                    "warning": "仅允许 V3 专属交接。"}
        current = _recovery_identity(conn)
        warning = None
        if current:
            try:
                current["label"] = _resolve(conn, "production")["label"]
            except (OSError, ValueError, TypeError, KeyError) as error:
                LOG.warning("Current production evidence unavailable during recovery: %s", error)
                current["label"] = "当前生产凭证损坏"
                warning = "当前生产凭证未通过核验，仅允许恢复已核验的上一版。"
        return {"production": current, "rollback": _rollback_plan(conn, current), "warning": warning}


def rollback(*, expected_package_id: str, expected_revision: int, expected_target_package_id: str,
             registry: ModelRegistry | None = None, preflight: Callable[[str], dict] | None = None) -> dict:
    """Recheck the displayed current version, revision and restore target in one transaction."""
    registry = registry or default_registry()
    details = {"restored_from_revision": expected_revision}
    if preflight:
        rescue = recovery_context(registry)
        current = rescue["production"]
        if not current or (current["package_id"], current["revision"]) != (expected_package_id, expected_revision):
            return {"state": "incumbent_changed"}
        if not rescue["rollback"]["allowed"]:
            return rescue["rollback"]
        if rescue["rollback"]["target_package_id"] != expected_target_package_id:
            return {"state": "rollback_target_changed"}
        try:
            details["preflight"] = preflight(expected_target_package_id)
        except ValueError as error:
            return {"state": "preflight_pending", "reason": str(error)}
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if _v3_only(conn):
            return {"allowed": False, "state": "v3_only"}
        current = _recovery_identity(conn)
        if current is None or (current["package_id"], current["revision"]) != (expected_package_id, expected_revision):
            return {"state": "incumbent_changed"}
        plan = _rollback_plan(conn, current, verify_all=True)
        if not plan["allowed"]:
            return plan
        if plan["target_package_id"] != expected_target_package_id:
            return {"state": "rollback_target_changed"}
        if preflight:
            prepared = details["preflight"]
            if prepared.get("package_id") != expected_target_package_id:
                return {"state": "rollback_target_changed"}
            if (prepared.get("previous_package_id"), prepared.get("previous_revision")) != (
                    expected_package_id, expected_revision):
                origin = _rollback_origin(conn, current, expected_target_package_id)
                if not origin or any(prepared.get(k) != v for k, v in origin.items()):
                    return {"state": "preflight_pending", "reason": "回滚前的生产交接凭证已变化，须重新核验。"}
        result = _switch(conn, "production", expected_target_package_id, current, plan["evaluation_id"],
                         "rolled_back", details)
        if direct_policy.configured(conn):
            direct_policy.rollback(conn, expected_target_package_id, plan["evaluation_id"])
            result.update(_resolve(conn, "production"))
    return _snapshot(registry, result)


def _backup(registry: ModelRegistry, backup_dir: str | Path) -> Path:
    folder = Path(backup_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"model-registry-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.sqlite"
    with registry._connect() as conn, closing(sqlite3.connect(path)) as target:
        conn.backup(target)
        if target.execute("pragma integrity_check").fetchone()[0] != "ok":
            raise ValueError("迁移前数据库备份校验失败。")
    return path


def correct_import(production: dict, *, expected_package_id: str, expected_revision: int,
                   backup_dir: str | Path, apply: bool = False, registry: ModelRegistry | None = None) -> dict:
    """Correct an initial import only before any operational activation/rollback.

    This explicit operation preserves the wrong import as history, adds a new
    immutable package and correction event, and refuses a moving production alias.
    """
    registry = registry or default_registry()
    _validate_manifest(_copy(production), legacy=True)

    def checked(conn):
        current = _resolve(conn, "production")
        if current is None or (current["package_id"], current["revision"]) != (expected_package_id, expected_revision):
            raise ValueError("待纠正的导入版本已变化。")
        if conn.execute("select 1 from strategy_events where channel='production' and action not in ('imported', 'import_corrected') limit 1").fetchone():
            raise ValueError("生产通道已有实际发布或回滚，不能再纠正初始导入。")
        if current["manifest"].get("evidence_level") != "legacy_operational":
            raise ValueError("仅可纠正历史运行版本的初始导入。")
        return current

    with registry._connect() as conn:
        checked(conn)
    if not apply:
        return {"state": "preview", "previous_package_id": expected_package_id,
                "package_id": stable_hash(production), "backup_required": True}
    backup = _backup(registry, backup_dir)
    package_id = register_package(production, registry, legacy=True)["package_id"]
    with registry._connect() as conn:
        conn.execute("begin immediate")
        current = checked(conn)
        result = _switch(conn, "production", package_id, current, None, "import_corrected",
                         {"backup_path": str(backup), "reason": "explicit_initial_import_correction"})
    return _snapshot(registry, result | {"backup_path": str(backup), "backup_sha256": _sha(backup)})


def migrate(production: dict, *, research_best: dict | None = None,
            backup_dir: str | Path, apply: bool = False, registry: ModelRegistry | None = None) -> dict:
    """Preview or explicitly import existing releases after a verified DB backup."""
    registry = registry or default_registry()
    manifests = {"production": production, **({"research_best": research_best} if research_best else {})}
    _validate_manifest(_copy(production), legacy=True)
    if research_best is not None:
        _validate_manifest(_copy(research_best), legacy=research_best.get("evidence_level", "").startswith("legacy_"))
    with registry._connect() as conn:
        existing = {row["channel"]: row["package_id"] for row in conn.execute("select * from strategy_aliases")}
    intended = {lane: stable_hash(manifest) for lane, manifest in manifests.items()}
    if existing:
        if all(existing.get(lane) == identity for lane, identity in intended.items()):
            return {"state": "already_migrated", "aliases": existing}
        raise ValueError("已有统一生产通道，迁移不能覆盖当前版本。")
    if not apply:
        return {"state": "preview", "aliases": intended, "backup_required": True}
    backup = _backup(registry, backup_dir)
    for manifest in manifests.values():
        register_package(manifest, registry, legacy=manifest.get("evidence_level", "").startswith("legacy_"))
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if conn.execute("select 1 from strategy_aliases limit 1").fetchone():
            raise ValueError("备份后通道发生变化，迁移已停止。")
        for lane, identity in intended.items():
            _switch(conn, lane, identity, None, None, "imported", {"backup_path": str(backup), "evidence_level": manifests[lane]["evidence_level"]})
    return _snapshot(registry, {"state": "migrated", "aliases": intended, "backup_path": str(backup), "backup_sha256": _sha(backup)})
