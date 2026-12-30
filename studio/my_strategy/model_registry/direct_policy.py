"""SQLite queue and atomic publication of a sealed development winner.

Opt-in is explicit. Research and production are compatibility aliases for a
single active package. Never manufacture an independent evaluation on takeover.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3

from . import strategy_lifecycle as sl
from .registry import ModelRegistry

POLICY = "round_winner_v1"
RANKING = "development_winner_v1"
OPEN = ("pending", "blocked")
MAX_ATTEMPTS = 6


def configured(conn: sqlite3.Connection) -> bool:
    return not sl._v3_only(conn) and conn.execute(
        "select 1 from sqlite_master where type='table' and name='strategy_direct_rounds'"
    ).fetchone() is not None


def _latest(conn: sqlite3.Connection) -> dict | None:
    if not configured(conn):
        return None
    row = conn.execute("select * from strategy_direct_rounds order by id desc limit 1").fetchone()
    if not row:
        return None
    result = dict(row)
    if row["status"] == "blocked" and conn.execute(
            "select 1 from sqlite_master where type='table' and name='strategy_direct_failures'").fetchone():
        failure = conn.execute("""select evidence_key from strategy_direct_failures
            where round_row=? and attempt_day=? order by id desc limit 1""", (row["id"], row["attempt_day"])).fetchone()
        if failure:
            result["evidence_key"] = failure[0]
    return result


def latest(registry: ModelRegistry) -> dict | None:
    with registry._connect() as conn:
        return _latest(conn)


def development_id(conn: sqlite3.Connection, package_id: str) -> str:
    rows = conn.execute("""select evaluation_id from strategy_evaluations
        where package_id=? and json_extract(evidence_json,'$.basis')='frozen_development_selection'""",
        (package_id,)).fetchall()
    if len(rows) != 1:
        raise ValueError("策略包须有唯一的冻结开发评估。")
    return rows[0][0]


def _winner(conn, pkg, eid, bootstrap):
    manifest = sl._package(conn, pkg)
    evidence = sl._evaluation(conn, pkg, eid)
    if (manifest["kind"] != "expert_full_rag" or evidence.get("basis") != "frozen_development_selection"
            or evidence["report"] != manifest["artifacts"][0] or evidence["checks"]["independent_oos"]
            or not all(evidence["checks"][key] for key in sl.CHECKS if key != "independent_oos")):
        raise ValueError("冻结开发报告、交易时点、风险或资金权益核验未通过。")
    record = json.loads(Path(evidence["report"]["path"]).read_text(encoding="utf-8"))
    first = record["development"]["candidates"][0]
    if (record["run_id"] != manifest["run_id"] or record["frozen_at"] != manifest["frozen_at"]
            or "priority_rotation" in record or not bootstrap and record.get("ranking_policy") != RANKING
            or record["selected"] != sl.candidate_identity(first) or manifest["candidate_receipt"] != first
            or evidence["candidate_net_return"] != first["development_net_return"]):
        raise ValueError("策略包未绑定本轮封存的研究第一名。")
    return manifest, evidence, record


def _model_identity(manifest: dict) -> str:
    """Exclude search traces, report dates and run labels from an executable identity."""
    source = manifest.get("source_expert", {})
    rag = manifest.get("rag", {})
    keys = ("weight_pct", "index_revision", "scores_sha256") if rag.get("weight_pct") else ("weight_pct",)
    return sl.stable_hash({key: manifest.get(key) for key in (
        "kind", "data_revision", "universe", "features", "blend", "portfolio", "execution"
    )} | {"rag": {k: rag.get(k) for k in keys},
          "source": {k: source.get(k) for k in ("source_run_id", "model_version", "fit_end")}})


def _insert(conn, manifest, pkg, eid, current, research, *, bootstrap=False, bootstrap_batch=None):
    if current["package_id"] == pkg or not bootstrap and _model_identity(current["manifest"]) == _model_identity(manifest):
        state = "unchanged"
    else:
        state = "pending"
    conn.execute("""insert into strategy_direct_rounds
        (round_id, package_id, evaluation_id, expected_package_id, expected_revision, research_revision,
         bootstrap, status, reason, created_at, bootstrap_batch) values (?,?,?,?,?,?,?,?,?,?,?)""",
        (manifest["run_id"], pkg, eid, current["package_id"], current["revision"], research["revision"],
         int(bootstrap), state, "等待最新完整日结与账户交接核验。" if state == "pending" else "本轮第一名的模型和参数未变，继续沿用当前版本。",
         sl._now(), bootstrap_batch))
    return _latest(conn)


def enable(registry: ModelRegistry, production: str, research: str, backup_dir: Path, *, bootstrap_batch=None) -> dict:
    """Capture today's exact research alias after an integrity-checked backup."""
    if existing := latest(registry):
        return existing
    backup = sl._backup(registry, backup_dir)
    with registry._connect() as conn:
        conn.execute("begin immediate")
        if sl._v3_only(conn):
            raise ValueError("V3 已启用，旧研究第一名不能接管。")
        if existing := _latest(conn):
            return existing
        current, selected = (sl._resolve(conn, channel) for channel in sl.CHANNELS)
        if not current or not selected or (current["package_id"], selected["package_id"]) != (production, research):
            raise ValueError("接管前版本已改变。")
        eid = development_id(conn, research)
        manifest, _, _ = _winner(conn, research, eid, True)
        sl._validate_manifest(manifest)
        conn.execute("""create table strategy_direct_rounds(
            id integer primary key, round_id text unique not null, package_id text not null, evaluation_id text not null,
            expected_package_id text not null, expected_revision integer not null, research_revision integer not null,
            bootstrap integer not null, bootstrap_batch text, status text not null, reason text not null, created_at text not null,
            attempt_day text, attempts integer not null default 0, retry_at text, publication_eid text unique)""")
        row = _insert(conn, manifest, research, eid, current, selected, bootstrap=True, bootstrap_batch=bootstrap_batch)
    return row | {"backup": str(backup)}


def queue(registry: ModelRegistry, pkg: str, eid: str) -> dict:
    """Exclude late, replayed and legacy workers. Preserve bootstrap precedence."""
    with registry._connect() as conn:
        conn.execute("begin immediate")
        last = _latest(conn)
        if not last:
            raise ValueError("尚未启用研究第一名接管。")
        manifest, _, record = _winner(conn, pkg, eid, False)
        old = conn.execute("select status, package_id from strategy_direct_rounds where round_id=?",
                           (manifest["run_id"],)).fetchone()
        if old:
            if old["package_id"] != pkg:
                raise ValueError("同一轮不能更换已登记的第一名。")
            return {"state": "already_queued" if old["status"] in OPEN else "unchanged"}
        if last["bootstrap"] and last["status"] in OPEN:
            raise ValueError("首次接管尚未完成，保留新一轮等待重试。")
        cutoff = sl._package(conn, last["package_id"])["frozen_at"]
        if (datetime.fromisoformat(manifest["frozen_at"]), manifest["run_id"]) <= (
                datetime.fromisoformat(cutoff), last["round_id"]):
            raise ValueError("迟到的研究轮不能覆盖较新的第一名。")
        current, research = (sl._resolve(conn, channel) for channel in sl.CHANNELS)
        prior = record.get("incumbent") or {}
        if (prior.get("strategy_package_id"), prior.get("strategy_revision"), record.get("research_base_revision")) != (
                current["package_id"], current["revision"], research["revision"]):
            raise ValueError("评选期间发生版本切换或回滚，旧轮不能覆盖现任。")
        if last["status"] in OPEN:
            conn.execute("update strategy_direct_rounds set status='superseded' where id=?", (last["id"],))
        row = _insert(conn, manifest, pkg, eid, current, research, bootstrap_batch=last["bootstrap_batch"])
        return {"state": "queued" if row["status"] == "pending" else "unchanged"}


def _check(row, prepared):
    cost = prepared.get("switch_cost")
    costs = prepared.get("costs") or {}
    if (not all(prepared.get(k) for k in ("day", "model_id", "ledger_run_id", "previous_run_id", "inputs"))
            or not costs.get("normal") or not costs.get("double") or costs["normal"] == costs["double"]
            or prepared["ledger_run_id"] not in (costs["normal"], costs["double"])
            or prepared.get("package_id") != row["package_id"]
            or prepared.get("previous_package_id") != row["expected_package_id"]
            or prepared.get("previous_revision") != row["expected_revision"]
            or type(cost) not in (int, float) or not isfinite(cost) or cost < 0):
        raise ValueError("交接预检不匹配，拒绝发布。")


def _receipt(row, development, prepared):
    return {**development, "basis": POLICY, "development_evaluation_id": row["evaluation_id"],
            "round_id": row["round_id"], "incumbent_revision": row["expected_revision"],
            "previous_package_id": row["expected_package_id"], "preflight": prepared}


def verify_publication(conn, pkg, eid, evidence):
    """Verify the development receipt, durable queue entry and handover event together."""
    if not configured(conn):
        raise ValueError("未启用第一名交接。")
    row = conn.execute("select * from strategy_direct_rounds where publication_eid=? and status='active'", (eid,)).fetchone()
    event = conn.execute("""select * from strategy_events where channel='production'
        and action='activated' and package_id=? and evaluation_id=?""", (pkg, eid)).fetchone()
    if not row or row["package_id"] != pkg or not event:
        raise ValueError("缺少第一名的实际交接记录。")
    manifest, dev, _ = _winner(conn, pkg, row["evaluation_id"], row["bootstrap"])
    prepared = evidence.get("preflight") or {}
    _check(row, prepared)
    details = json.loads(event["details_json"])
    if (evidence != _receipt(row, dev, prepared) or manifest["run_id"] != row["round_id"]
            or event["previous_package_id"] != row["expected_package_id"]
            or event["revision"] != row["expected_revision"] + 1
            or details.get("policy_version") != POLICY or details.get("preflight") != prepared
            or details.get("publication_id") != sl._publication_id(
                "activated", pkg, event["revision"], eid, row["expected_package_id"], prepared)):
        raise ValueError("第一名发布事件与原始开发或交接凭证不一致。")


def publish(registry: ModelRegistry, expected: dict, prepared: dict) -> dict:
    """Compare both alias revisions and move them in a single transaction."""
    with registry._connect() as conn:
        conn.execute("begin immediate")
        row = _latest(conn)
        if not row or row["id"] != expected["id"] or row["status"] not in OPEN:
            return {"state": "unchanged"}
        _check(row, prepared)
        current, research = (sl._resolve(conn, channel) for channel in sl.CHANNELS)
        if (current["package_id"], current["revision"], research["revision"]) != (
                row["expected_package_id"], row["expected_revision"], row["research_revision"]):
            raise ValueError("交接期间策略版本已改变。")
        pkg = row["package_id"]
        manifest, dev, _ = _winner(conn, pkg, row["evaluation_id"], row["bootstrap"])
        sl._validate_manifest(manifest)
        evidence = _receipt(row, dev, prepared)
        eid = sl.stable_hash(evidence)
        conn.execute("insert into strategy_evaluations values (?,?,?,?)", (eid, pkg, sl._json(evidence), sl._now()))
        if research["package_id"] != pkg:
            sl._switch(conn, "research_best", pkg, research, row["evaluation_id"], "selected", {"policy_version": POLICY})
        details = dict(policy_version=POLICY, round_id=row["round_id"], preflight=prepared, comparison_id=dev["comparison_id"])
        result = sl._switch(conn, "production", pkg, current, eid, "activated", details)
        conn.execute("""update strategy_direct_rounds set status='active', publication_eid=?, reason=?, retry_at=null
                        where id=?""", (eid, "研究第一名已接管本地模拟账户，未经过独立样本外确认。", row["id"]))
        result.update(sl._resolve(conn, "production"))
    return sl._snapshot(registry, result)


def rollback(conn, target, evaluation_id):
    if not configured(conn):
        return
    conn.execute("update strategy_direct_rounds set status='superseded' where status in ('pending','blocked')")
    previous = conn.execute("select package_id,revision from strategy_aliases where channel='research_best'").fetchone()
    if previous["package_id"] != target and sl._package(conn, target)["kind"] == "expert_full_rag":
        sl._switch(conn, "research_best", target, previous, evaluation_id, "rolled_back", {"policy_version": POLICY})


def due(row, day, evidence_key=None):
    if row["status"] not in OPEN:
        return False
    if row["status"] == "pending" or row["attempt_day"] != day:
        return True
    if evidence_key and evidence_key != row.get("evidence_key"):
        return True
    return bool(row["attempts"] < MAX_ATTEMPTS and row["retry_at"]
                and datetime.now(timezone.utc) >= datetime.fromisoformat(row["retry_at"]))


def block(registry, row, day, reason, evidence_key=None, *, transient=False):
    """Charge only the observed queue generation. Retain prior proof on a new retry cycle."""
    same = row["attempt_day"] == day and row.get("evidence_key") == evidence_key
    attempts = row["attempts"] + 1 if same else 1
    retry = None
    if transient and attempts < MAX_ATTEMPTS:
        retry = (datetime.now(timezone.utc) + timedelta(minutes=min(2 ** attempts, 30))).isoformat()
    with registry._connect() as conn:
        conn.execute("begin immediate")
        latest_row = _latest(conn)
        if not latest_row or latest_row["status"] not in OPEN or any(
                latest_row.get(k) != row.get(k) for k in ("id", "status", "attempt_day", "attempts", "evidence_key")):
            return {"state": "unchanged"}
        conn.execute("""create table if not exists strategy_direct_failures(
            id integer primary key, round_row integer not null, attempt_day text not null,
            attempt integer not null, evidence_key text, reason text not null, failed_at text not null, retry_at text)""")
        conn.execute("""insert into strategy_direct_failures
            (round_row,attempt_day,attempt,evidence_key,reason,failed_at,retry_at) values(?,?,?,?,?,?,?)""",
            (row["id"], day, attempts, evidence_key, reason, sl._now(), retry))
        conn.execute("""update strategy_direct_rounds set status='blocked', reason=?, attempt_day=?,
            attempts=?, retry_at=? where id=? and status in ('pending','blocked')""",
            (reason, day, attempts, retry, row["id"]))
    return {"state": "blocked", "reason": reason}


def status(registry: ModelRegistry, *, history: bool) -> dict:
    with registry._connect() as conn:
        conn.execute("begin")
        row = _latest(conn)
        if not row:
            return {"enabled": False}
        current = conn.execute("select * from strategy_aliases where channel='production'").fetchone()
        blocked_type = None
        if row["status"] == "blocked":
            blocked_type = ("exhausted" if row["attempts"] >= MAX_ATTEMPTS else
                            "transient" if row["retry_at"] else "evidence")
        result = dict(enabled=True, policy=POLICY, state=row["status"] if row["status"] in OPEN else "active",
                      reason=row["reason"], round_id=row["round_id"], package_id=row["package_id"],
                      active_package_id=current["package_id"], retry_at=row["retry_at"],
                      attempts=row["attempts"] if blocked_type else 0, max_attempts=MAX_ATTEMPTS,
                      attempt_day=row["attempt_day"] if blocked_type else None, blocked_type=blocked_type,
                      bootstrap=bool(row["bootstrap"]), bootstrap_batch=row["bootstrap_batch"])
        if (row["status"] == "active" and row["package_id"] == current["package_id"]
                and current["evaluation_id"] == row["publication_eid"]):
            event = conn.execute("""select details_json, created_at from strategy_events
                where channel='production' and action='activated' and revision=? and package_id=?
                and evaluation_id=?""", (current["revision"], current["package_id"], current["evaluation_id"])).fetchone()
            if event:
                result.update(close_day=json.loads(event["details_json"])["preflight"]["day"],
                              activated_at=event["created_at"])
        if row["status"] == "unchanged" and current["package_id"] == row["expected_package_id"]:
            result.update(package_id=current["package_id"])
        elif row["status"] not in OPEN and current["package_id"] != row["package_id"]:
            result.update(reason="已回滚，当前沿用恢复版本。", package_id=current["package_id"],
                          round_id=sl._package(conn, current["package_id"])["run_id"])
        if history:
            events = []
            for event in conn.execute("""select e.*, p.manifest_json from strategy_events e
                join strategy_packages p on p.package_id=e.package_id where e.channel='production'
                and e.action in ('activated','rolled_back') and e.revision>(
                select min(expected_revision) from strategy_direct_rounds) order by e.revision desc limit 30"""):
                manifest = json.loads(event["manifest_json"])
                prepared = json.loads(event["details_json"]).get("preflight") or {}
                if prepared.get("day"):
                    events.append(dict(day=prepared["day"], package_id=event["package_id"],
                        previous_package_id=event["previous_package_id"], label=manifest["label"],
                        round_id=manifest["run_id"], revision=event["revision"], action=event["action"],
                        switch_cost=prepared.get("switch_cost")))
            result["events"] = events
        return result
