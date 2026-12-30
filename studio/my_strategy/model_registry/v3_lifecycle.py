"""One-way transition from legacy aliases to verified V3 simulated-account packages.

Automatic promotion requires a separate observation after research selection.
An explicit simulation appointment can leave protection without awarding either gate.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

from my_strategy.core.paths import ARTIFACT_RUNS_ROOT
from my_strategy.core.run_context import stable_hash

from . import strategy_lifecycle as sl
from .registry import ModelRegistry, default_registry, read_only_registry

POLICY = "v3_only_v1"
KIND = "adaptive_v3"
CONTROL = "V3-04"
COSTS = {"normal": 1, "double": 2, "stress": 3}
MIN_SESSIONS, MIN_CYCLES = 60, 5
MANUAL = "manual_simulation"
SHANGHAI = timezone(timedelta(hours=8))


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _amount(value):
    _require(type(value) in (int, float) and isfinite(value), "V3 核验数值缺失或非有限。")
    return value


def _day(value):
    _require(isinstance(value, str) and date.fromisoformat(value).isoformat() == value, "交易日期不规范。")
    return value


def _run(run_id, runs_root):
    _require(isinstance(run_id, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", run_id), "无效的运行编号。")
    path = Path(runs_root or ARTIFACT_RUNS_ROOT).resolve() / run_id
    _require(path.resolve() == path, "V3 运行路径不可重定向。")
    return path


def _read(path: Path, digest=None):
    _require(path.is_absolute() and path.resolve() == path and path.is_file(), "缺少原始 V3 证据文件。")
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    _require(digest is None or digest == checksum, "V3 证据校验码不一致。")
    return json.loads(raw), {"path": str(path), "sha256": checksum}


def _account(account, day, package_id=None, revision=None):
    """Reconcile the actual carried account, including any stranded holdings."""
    _require(
        account["status"] == "ready" and account["as_of"] == day and account["ledger_run_id"],
        "缺少当日可接续账户。",
    )
    _require(
        (package_id is None or account["package_id"] == package_id)
        and (revision is None or account["lifecycle_revision"] == revision),
        "交接日报与当前策略版本不一致。",
    )
    positions, history = account["positions"], account["history"]
    _require(
        len({p["stock"] for p in positions}) == len(positions) and history and history[-1]["date"] == day,
        "持仓重复或缺少同日权益历史。",
    )
    total = 0.0
    for p in positions:
        market = _amount(p["market_value"])
        _require(
            type(p["shares"]) is int
            and p["shares"] > 0
            and _amount(p["cost_price"]) > 0
            and _day(p["mark_date"]) <= day
            and isclose(p["shares"] * _amount(p["mark_price"]), market, rel_tol=0, abs_tol=0.01),
            "原持仓股数、价格或时点无效。",
        )
        total += market
    equity = _amount(account["equity"])
    _require(
        equity > 0
        and isclose(total, _amount(account["market_value"]), rel_tol=0, abs_tol=0.01)
        and isclose(total + _amount(account["cash"]), equity, rel_tol=0, abs_tol=0.01)
        and isclose(_amount(history[-1]["equity"]), equity, rel_tol=0, abs_tol=0.01),
        "持仓、市值、现金与历史权益不平。",
    )


def make_anchor(run_id: str, *, runs_root=None) -> dict:
    """Bind the original on-disk production account, before any presentation adjustments."""
    path = _run(run_id, runs_root) / "reports" / "daily_report.json"
    report, receipt = _read(path)
    day = _day(report["date"])
    _require(report["run_id"] == run_id and report["status"] in {"ready", "partial"}, "日报身份不符。")
    account = report["accounts"]["production"]
    _account(account, day)
    return {"run_id": run_id, "as_of": day, "account_sha256": stable_hash(account), "report": receipt}


def _anchor(anchor, package_id, revision):
    path = Path(anchor["report"]["path"])
    _require(
        path.name == "daily_report.json"
        and path.parent.name == "reports"
        and path.parent.parent.name == anchor["run_id"],
        "保护包必须来自原始收盘日报。",
    )
    report, _ = _read(path, anchor["report"]["sha256"])
    account = report["accounts"]["production"]
    _require(
        report["run_id"] == anchor["run_id"]
        and report["status"] in {"ready", "partial"}
        and report["date"] == _day(anchor["as_of"])
        and stable_hash(account) == anchor["account_sha256"],
        "保护包账户来源或摘要不一致。",
    )
    _account(account, anchor["as_of"], package_id, revision)


def _protect(anchor, package_id, revision):
    _anchor(anchor, package_id, revision)
    return {
        "schema": sl.SCHEMA,
        "kind": KIND,
        "mode": "protect",
        "candidate": None,
        "policy_version": POLICY,
        "evidence_level": "protected",
        "run_id": anchor["run_id"],
        "label": "V3 保护 · 暂停新交易",
        "model_ref": "v3-protect-" + stable_hash(anchor)[:16],
        "source_package_id": package_id,
        "source_revision": revision,
        "anchor": anchor,
        "artifacts": [anchor["report"]],
        "execution": {"trading_enabled": False},
    }


def enabled(registry: ModelRegistry | None = None) -> bool:
    """Read the cutover marker without creating a registry or updating its schema."""
    with read_only_registry():
        registry = registry or default_registry()
        if not registry.path.is_file():
            return False
        with registry._connect() as conn:
            return sl._v3_only(conn)


def _store(conn, manifest):
    key, payload = stable_hash(manifest), sl._json(manifest)
    conn.execute("insert or ignore into strategy_packages values (?,?,?)", (key, payload, sl._now()))
    _require(sl._package(conn, key) == manifest, "包身份冲突。")
    return key


def _switch(conn, lane, key, previous, action, *, evidence=None, **details):
    eid = None
    if evidence is not None:
        evidence = dict(evidence, package_id=key, policy_version=POLICY)
        eid = stable_hash(evidence)
        conn.execute(
            "insert or ignore into strategy_evaluations values (?,?,?,?)",
            (eid, key, sl._json(evidence), sl._now()),
        )
    sl._switch(conn, lane, key, previous, eid, action, dict(details, policy_version=POLICY), v3=True)


def _install(conn, key, backup):
    """SQLite also denies an already running legacy binary any future alias writes."""
    if sl.direct_policy.configured(conn):
        conn.execute("""update strategy_direct_rounds set status='superseded', retry_at=null,
                     reason='V3 已接管通道，旧策略不得恢复发布。' where status in ('pending','blocked')""")
    conn.execute("""create table strategy_v3_cutover(
                 singleton integer primary key check(singleton=1), guard_id text not null,
                 backup_path text not null, backup_sha256 text not null, created_at text not null)""")
    conn.execute(
        "insert into strategy_v3_cutover values(1,?,?,?,?)", (key, str(backup), sl._sha(backup), sl._now())
    )
    for method in ("insert", "update"):
        conn.execute(f"""create trigger v3_alias_{method} before {method} on strategy_aliases
            when new.channel not in ('production','research_best') or not exists (
                select 1 from strategy_packages where package_id=new.package_id
                and json_extract(manifest_json,'$.kind')='adaptive_v3'
                and json_extract(manifest_json,'$.policy_version')='v3_only_v1')
            begin select raise(abort,'V3 only'); end""")
    conn.execute("""create trigger v3_alias_delete before delete on strategy_aliases
                 begin select raise(abort,'V3 aliases cannot be removed'); end""")
    for method in ("insert", "update", "delete"):
        conn.execute(f"""create trigger v3_models_{method} before {method} on models
                     begin select raise(abort,'V3 legacy models are read-only'); end""")


def _guard(conn):
    row = conn.execute("select * from strategy_v3_cutover where singleton=1").fetchone()
    _require(row is not None, "V3 保护标识缺失。")
    return row


def _resolve(conn, lane, row):
    _require(row is not None, "V3 通道缺失，禁止回退旧版。")
    event = conn.execute(
        "select * from strategy_events where channel=? order by event_id desc limit 1", (lane,)
    ).fetchone()
    _require(
        event
        and all(event[k] == row[k] for k in ("revision", "package_id", "evaluation_id"))
        and json.loads(event["details_json"]).get("policy_version") == POLICY,
        "V3 通道与发布事件不对应。",
    )
    key = row["package_id"]
    package = sl._package(conn, key)
    _require(package["kind"] == KIND and package["policy_version"] == POLICY, "非 V3 包禁止接管。")
    protected = key == _guard(conn)["guard_id"]
    if protected:
        expected = _protect(package["anchor"], package["source_package_id"], package["source_revision"])
        _require(package == expected and row["evaluation_id"] is None, "保护包不能冒充通过评估的策略。")
        level = "protected"
    elif package["mode"] == MANUAL:
        _verify_manual(conn, row, event, package)
        level = MANUAL
    else:
        _verify_evaluation(conn, row, package)
        level = "independent_observation" if lane == "production" else "development"
    result = sl._readable(key, package, channel=lane, revision=row["revision"], evaluation_id=row["evaluation_id"])
    result.update(protected=protected, candidate=package["candidate"], evidence_level=level)
    return result


def _context(conn):
    prod, research = (sl._resolve(conn, lane) for lane in sl.CHANNELS)
    guard = _guard(conn)["guard_id"]
    target = None
    if not prod["protected"]:
        last = conn.execute(
            "select previous_package_id,action from strategy_events where channel='production' and revision=?",
            (prod["revision"],),
        ).fetchone()
        target = guard if last is None or last["action"] != "v3_activated" else last["previous_package_id"]
        prior = sl._package(conn, target)
        if prior["kind"] != KIND or prior.get("mode") == MANUAL:
            target = guard
    return {
        "enabled": True,
        "production": prod,
        "research_best": research,
        "guard_package_id": guard,
        "protected": prod["protected"],
        "candidate": research["candidate"],
        "migration_required": False,
        "source_expert": None,
        "manual_package_ids": [],
        "events": sl._events(conn),
        "policy": {"version": POLICY},
        "rollback": {
            "allowed": target is not None,
            "target_package_id": target,
            "state": "ready" if target else "protected",
        },
    }


def context(registry: ModelRegistry | None = None) -> dict:
    """Both channels are resolved from a single SQLite read snapshot."""
    with read_only_registry():
        registry = registry or default_registry()
        if not registry.path.is_file():
            return {"enabled": False}
        with registry._connect() as conn:
            conn.execute("begin")
            return _context(conn) if sl._v3_only(conn) else {"enabled": False}


def migrate(
    anchor: dict,
    *,
    expected_package_id: str,
    expected_revision: int,
    backup_dir,
    apply: bool = False,
    registry: ModelRegistry | None = None,
) -> dict:
    """Preview by default. Hold a reserved write lock while backing up the old committed state."""
    if registry is None and not apply:
        with read_only_registry():
            registry = default_registry()
    registry = registry or default_registry()
    manifest = _protect(sl._copy(anchor), expected_package_id, expected_revision)
    key = stable_hash(manifest)
    aliases = dict.fromkeys(sl.CHANNELS, key)
    with registry._connect() as conn:
        conn.execute("begin immediate" if apply else "begin")
        if sl._v3_only(conn):
            row = _guard(conn)
            _require(row["guard_id"] == key, "V3 已迁移，不可更换初始账户。")
            ctx = _context(conn)
            return {
                "state": "already_migrated",
                "aliases": {k: ctx[k]["package_id"] for k in sl.CHANNELS},
                "backup_path": row["backup_path"],
                "backup_sha256": row["backup_sha256"],
            }
        current = {k: sl._resolve(conn, k) for k in sl.CHANNELS}
        prod = current["production"]
        _require(
            prod and (prod["package_id"], prod["revision"]) == (expected_package_id, expected_revision),
            "交接前生产版本或修订号已变化。",
        )
        if not apply:
            return {"state": "preview", "aliases": aliases, "backup_required": True, "manifest": manifest}
        backup = sl._backup(registry, backup_dir)
        _install(conn, _store(conn, manifest), backup)
        for lane in sl.CHANNELS:
            _switch(
                conn,
                lane,
                key,
                current[lane],
                "v3_protected",
                anchor_run=anchor["run_id"],
                backup_path=str(backup),
            )
        row = _guard(conn)
        _context(conn)
    return sl._snapshot(
        registry,
        {
            "state": "migrated",
            "aliases": aliases,
            "backup_path": str(backup),
            "backup_sha256": row["backup_sha256"],
        },
    )


def _winner(data):
    """Recompute the first-window lock and second-window gates. Scores never override a failed gate."""
    arms = {f"V3-{i:02d}" for i in range(1, 15)}
    development = data["development"]
    profiles = {row["id"]: row for row in data["profiles"]}
    _require(
        data["control"] == CONTROL
        and data["publication_allowed"] is False
        and data["research_only"] is True
        and data["period"] == data["portfolio"]["rebalance_days"] == 14
        and data["costs"] == COSTS
        and len(data["profiles"]) == len(development) == len(arms)
        and set(profiles) == {row["id"] for row in development} == arms,
        "开发或复验方案、持仓周期、成本对照不完整。",
    )
    first, second = (data["windows"][fold] for fold in ("oos_1", "oos_2"))
    _require(
        _day(first["start"]) < _day(first["end"]) < _day(second["start"]) < _day(second["end"]) == data["end"],
        "开发折与复验折未按时间隔离。",
    )
    pool = [row for row in development if row["valid"] is True and row["id"] != CONTROL]
    top = max(pool, key=lambda row: _amount(row["score"]))["id"] if pool else None
    winner = data["winning_candidate"]
    passed = [row["id"] for row in profiles.values() if row["passed"] is True]
    _require(
        data["selected"] == top and passed == ([winner] if winner else []) and (winner is None or winner == top),
        "研究第一名未在第一折锁定，或复验结论冲突。",
    )
    if not winner:
        return None
    chosen, base = profiles[winner], profiles[CONTROL]
    gaps = [_amount(x) for x in chosen["differences"]]
    _require(
        chosen["reasons"] == []
        and all(
            row["valid"] is True and row["affected_paths"] == 0 and row["offsets"] == 14 and row["trades"] > 0
            for row in (chosen, base)
        )
        and chosen["signature"] != base["signature"]
        and len(gaps) == 14
        and chosen["wins"] == sum(x > 1e-10 for x in gaps) >= 9
        and sorted(gaps)[6] + sorted(gaps)[7] > 0
        and _amount(chosen["median_delta"]) > 0
        and _amount(chosen["interval"]["ci95_low"]) > 0
        and _amount(chosen["drawdown"]) >= _amount(base["drawdown"])
        and _amount(chosen["net_return"]) - _amount(base["net_return"]) > 1e-10
        and all(_amount(chosen[name]) >= _amount(base[name]) for name in ("normal_return", "stress_return")),
        "V3 成交、风险、成本、稳定性或配对置信区间未通过。",
    )
    return chosen


def _frozen(data, native, paths):
    """Only score-file dates may define a fixed replay. A changed summary is not a new window."""
    from my_strategy.research_workbench import v3_engine

    periods = v3_engine._periods(paths)
    windows = {
        fold: {"start": str(days[0].date()), "end": str(days[-1].date()), "sessions": len(days)}
        for fold, days in periods.items()
    }
    _require(
        data["windows"] == windows
        and all(data[k] == value for k, value in windows[v3_engine.VALID].items())
        and windows[v3_engine.DEV]["start"] == native["start"]
        and windows[v3_engine.VALID]["start"] == native["validation_start"]
        and windows[v3_engine.VALID]["end"] == native["end"]
        and data["source"] == v3_engine._manifest(paths),
        "固定复验窗口或评分源与冻结记录不符。",
    )


def _read_source(root):
    # Resolve immutable native artifacts only, never the moving production alias.
    from my_strategy.research_workbench import v3_engine, v3_native

    data = v3_engine.load(root)
    _require(data["strategy_id"] == v3_engine.strategy_id(), "执行规则版本已改变，需重新验证。")
    lock, _ = _read(root / "v3_engine" / "selection.json", data["files"]["selection.json"])
    keys = {"run_id", "native_run", "selected", "development", "source", "evidence", "control", "strategy_id"}
    if "rolling" in data:
        keys.add("rolling")
    _require(
        isinstance(lock, dict)
        and lock.keys() == keys
        and all(k in data and data[k] == v for k, v in lock.items()),
        "首折锁定信息缺失，或与最终复验不一致。",
    )
    native, paths = v3_native._verify(data["native_run"])
    _require(
        native["policy"] == v3_native._identity(native["model_id"], native["seed"]), "评分实现已改变，需重新验证。"
    )
    if "rolling" in data:
        from my_strategy.research_workbench import v3_rolling

        rolling = data["rolling"]
        _require(
            isinstance(rolling, dict)
            and rolling.get("release_date") == native["as_of"]
            and rolling.get("lock")
            and rolling.get("head")
            and native["on_time"] is True,
            "滚动复验缺少封存链或与发布收盘日期不符。",
        )
        v3_rolling.verify(data)
    else:
        _frozen(data, native, paths)
    return data, native


def _development(run_id, runs_root):
    root = _run(run_id, runs_root)
    data, native = _read_source(root)
    engine, receipt = _read(root / "v3_engine" / "summary.json")
    report, source = _read(_run(data["native_run"], runs_root) / "reports" / "summary.json")
    _require(
        data == engine
        and data["run_id"] == run_id
        and data["native_run"] == native["run_id"]
        and all(native[k] == report[k] for k in ("run_id", "policy", "model_id", "as_of"))
        and native["status"] == "completed"
        and native["research_only"] is True
        and _day(native["as_of"]) > _day(data["end"])
        and all(isinstance(x, str) and x for x in (native["policy"], native["model_id"], data["strategy_id"])),
        "V3 原生评分与冻结复验证据不一致。",
    )
    chosen = _winner(data)
    identity = {
        "candidate": chosen["id"] if chosen else None,
        "strategy_id": data["strategy_id"],
        "policy": native["policy"],
        "model_id": native["model_id"],
        "portfolio": data["portfolio"],
        "costs": data["costs"],
    }
    return {
        "identity": stable_hash(identity),
        **identity,
        "run_id": run_id,
        "native_run": native["run_id"],
        "as_of": native["as_of"],
        "end": data["end"],
        "artifacts": [receipt, source],
    }


def _verify_evaluation(conn, row, manifest):
    stored = conn.execute(
        "select * from strategy_evaluations where evaluation_id=?", (row["evaluation_id"],)
    ).fetchone()
    _require(stored and stored["package_id"] == row["package_id"], "V3 评估记录缺失。")
    evidence = json.loads(stored["evidence_json"])
    _require(
        stable_hash(evidence) == row["evaluation_id"]
        and evidence["policy_version"] == POLICY
        and evidence["package_id"] == row["package_id"]
        and evidence["identity"] == manifest["identity"]
        and manifest["mode"] == "candidate"
        and manifest["guard_package_id"] == _guard(conn)["guard_id"],
        "V3 评估与策略包不匹配。",
    )
    sl._artifacts(manifest)
    if row["channel"] == "production":
        publication = conn.execute(
            """select * from strategy_events where channel='production'
            and action='v3_activated' and package_id=? and evaluation_id=?""",
            (row["package_id"], row["evaluation_id"]),
        ).fetchone()
        _require(
            evidence["basis"] == "independent_observation"
            and evidence["sessions"] >= MIN_SESSIONS
            and evidence["cycles"] >= MIN_CYCLES
            and publication
            and publication["previous_package_id"] == evidence["incumbent_id"]
            and publication["revision"] == evidence["incumbent_revision"] + 1,
            "生产版缺少独立观察。",
        )
        sl._artifacts(evidence)
    else:
        _require(evidence["basis"] == "development", "研究证据类型不符。")
    return evidence


def _expect(conn, expected_package_id, expected_revision):
    _require(sl._v3_only(conn), "必须先完成 V3 保护迁移。")
    prod = sl._resolve(conn, "production")
    _require(
        (prod["package_id"], prod["revision"]) == (expected_package_id, expected_revision),
        "交接过程中生产版已改变。",
    )
    return prod, sl._resolve(conn, "research_best")


def sync_research(
    run_id: str,
    *,
    expected_package_id: str,
    expected_revision: int,
    registry: ModelRegistry | None = None,
    runs_root=None,
) -> dict:
    """Register a development winner only. Repeated closes never restart a surviving candidate."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        _, previous = _expect(conn, expected_package_id, expected_revision)
    source = _development(run_id, runs_root)
    with registry._connect() as conn:
        conn.execute("begin immediate")
        _, current = _expect(conn, expected_package_id, expected_revision)
        _require(current["revision"] == previous["revision"], "复验期间研究通道已变化。")
        guard = _guard(conn)["guard_id"]
        initial = sl._package(conn, guard)["anchor"]["as_of"]
        retired = conn.execute(
            """select 1 from strategy_events e join strategy_packages p
                                on e.previous_package_id=p.package_id where e.channel='production'
                                and e.action='v3_rolled_back' and json_extract(p.manifest_json,'$.identity')=?""",
            (source["identity"],),
        ).fetchone()
        if retired:
            return {"state": "retired", **current}
        _require(source["as_of"] >= current["manifest"].get("as_of", initial), "过期复验不能覆盖较新研究。")
        if (source["candidate"] is None and current["protected"]) or current["manifest"].get("identity") == source[
            "identity"
        ]:
            return {"state": "unchanged", **current}
        if source["candidate"] is None:
            _switch(conn, "research_best", guard, current, "v3_no_winner", engine_run=run_id)
        else:
            manifest = dict(
                source,
                kind=KIND,
                schema=sl.SCHEMA,
                mode="candidate",
                policy_version=POLICY,
                guard_package_id=guard,
                label="V3 · " + source["candidate"],
                model_ref="v3-" + source["identity"][:16],
                evidence_level="development",
            )
            key = _store(conn, manifest)
            _switch(
                conn,
                "research_best",
                key,
                current,
                "v3_selected",
                engine_run=run_id,
                evidence={"identity": source["identity"], "basis": "development"},
            )
        result = sl._resolve(conn, "research_best")
    return sl._snapshot(registry, {"state": "selected" if result["candidate"] else "no_winner", **result})


def _daily(run_id, root, digest=None, *, current=False):
    directory = _run(run_id, root)
    status, _ = _read(directory / "status.json")
    if current:
        pointer, _ = _read(directory.parent.parent / "v3_production" / "current.json")
        _require(pointer == status, "所选账户不是最新封存日结。")
    _require(
        status["status"] == "completed"
        and status["run_id"] == run_id
        and (digest is None or digest == status["sha256"]),
        "日结回执与前后日链接不一致。",
    )
    data, receipt = _read(directory / "reports" / "v3_account.json", status["sha256"])
    _require(
        data["run_id"] == run_id
        and data["production"]["ledger_run_id"] == run_id
        and _day(data["date"]) < _day(data["next_day"]),
        "日结身份、账本或日期不一致。",
    )
    return data, receipt


def _in_window(report, stamp=None):
    stamp = stamp or datetime.now(SHANGHAI)
    return stamp.tzinfo is not None and datetime.combine(
        date.fromisoformat(report["date"]), time(15), SHANGHAI
    ) <= stamp < datetime.combine(date.fromisoformat(report["next_day"]), time(9, 30), SHANGHAI)


def _sessions():
    from my_strategy.research_workbench.data_update import trading_sessions

    return trading_sessions().strftime("%Y-%m-%d").tolist()


def _current(account_run, root, prod):
    data, receipt = _daily(account_run, root, current=True)
    _account(data["production"], data["date"], prod["package_id"], prod["revision"])
    days = _sessions()
    index = days.index(data["date"]) if data["date"] in days else -1
    _require(
        0 <= index < len(days) - 1 and days[index + 1] == data["next_day"] and _in_window(data),
        "交接须在已核验的本日收盘至下一交易日开盘前。",
    )
    return data, receipt, days


def _native(report, manifest, root):
    native, _ = _read(_run(report["native_run"], root) / "reports" / "summary.json")
    _require(
        native["run_id"] == report["native_run"]
        and native["status"] == "completed"
        and native["policy"] == report["native_policy"] == manifest["policy"]
        and native["model_id"] == manifest["model_id"]
        and native["as_of"] == report["date"]
        and native["on_time"] is True,
        "观察信号不属于已锁定模型或未在开盘前封存。",
    )


def _chain(report, prod, best, days, root):
    """Reject backfills, same-close double counting and comparisons against a displaced incumbent."""
    obs = report["observation"]
    latest = days.index(report["date"])
    n = obs["sessions"]
    _require(type(n) is int and n <= latest, "观察天数超出日历。")
    window = days[latest - n : latest + 2]
    manifest = best["manifest"]
    _require(window[0] >= manifest["as_of"] > manifest["end"], "观察期与研究期重叠。")
    if prod["manifest"]["mode"] == MANUAL:
        _require(window[0] > prod["manifest"]["effective_after"], "不能补记手动接管当日或此前的独立观察。")
    expected = obs["seal"]
    for i in reversed(range(n + 1)):
        item = report["observation"]
        _require(
            item
            and item["seal"] == expected == stable_hash({k: v for k, v in item.items() if k != "seal"})
            and item["as_of"] == report["date"] == window[i]
            and item["next_day"] == report["next_day"] == window[i + 1]
            and item["sessions"] == i
            and item["cycles"] == i // 14
            and item["arm"] == best["candidate"]
            and item["package_id"] == report["research_best"]["package_id"] == best["package_id"]
            and report["production"]["package_id"] == prod["package_id"]
            and report["production"]["lifecycle_revision"] == prod["revision"]
            and item["incumbent_arm"] == prod["candidate"]
            and item["control"] == (prod["candidate"] or CONTROL),
            "独立观察链不连续，或候选与实际在任策略不一致。",
        )
        # A manual refresh may carry the original same-close observation without adding a session.
        original = report
        if item["run_id"] != report["run_id"]:
            original, _ = _daily(item["run_id"], root)
            _require(
                original["observation"] == item
                and original["date"] == report["date"]
                and original["next_day"] == report["next_day"],
                "同日观察原始封存不一致。",
            )
        _require(
            item["native_run"] == original["native_run"]
            and _in_window(original, datetime.fromisoformat(original["created_at"])),
            "观察回执过晚或评分不一致。",
        )
        _native(original, manifest, root)
        expected = item["previous_seal"]
        if i:
            report, _ = _daily(report["previous_run"], root, report["previous_sha256"])
    _require(expected is None, "观察起点不能承接其他观察。")
    return window[:-1]


def _metrics(obs, dates):
    """Independently recompute the cost-by-cost comparison and paired interval from the sealed curves."""
    import pandas as pd

    from my_strategy.latent_quant.evaluation import paired_block_interval

    _require(
        obs["min_sessions"] == MIN_SESSIONS
        and obs["min_cycles"] == MIN_CYCLES
        and obs["reasons"] == []
        and set(obs["accounts"]) == set(obs["metrics"]) == COSTS.keys(),
        "独立观察门槛或成本档不完整。",
    )
    for cost in COSTS:
        pair = obs["accounts"][cost]
        a, b = pair["candidate"], pair["control"]
        metric = obs["metrics"][cost]
        for row, arm in ((a, obs["arm"]), (b, obs["control"])):
            _account(row, obs["as_of"], obs["package_id"])
            _require(
                row["cost"] == cost
                and row["arm"] == arm
                and row["fills"] > 0
                and row["evidence_ok"] is True
                and row["ledger_run_id"] == obs["run_id"]
                and row["initial_cash"] == 1_000_000
                and not any(p["restricted"] for p in row["positions"])
                and [r["date"] for r in row["history"]] == dates
                and isclose(_amount(row["total_return"]), row["equity"] / row["initial_cash"] - 1, abs_tol=1e-10),
                "独立账户、成交风险或权益历史不符合门槛。",
            )
        delta = a["total_return"] - b["total_return"]
        _require(
            metric["valid"] is True
            and metric["different_path"] is True
            and a["path_hash"] != b["path_hash"]
            and delta == metric["delta"]
            and delta >= 0
            and (cost != "double" or delta > 0)
            and metric["net_return"] == a["total_return"]
            and metric["control_return"] == b["total_return"]
            and metric["drawdown"]
            == _amount(a["max_drawdown"])
            >= _amount(b["max_drawdown"])
            == metric["control_drawdown"],
            "独立观察未改善双倍净收益、成交路径重复、其他成本落后或最大回撤扩大。",
        )
    pair = obs["accounts"]["double"]
    curves = tuple(
        pd.DataFrame(pair[role]["history"][1:]).set_index("date").net_return for role in ("candidate", "control")
    )
    interval = paired_block_interval([curves], seed=42, block_size=14)
    _require(
        interval == obs["interval"]
        and interval["ci95_low"] > 0
        and isclose(interval["net_return_difference"], obs["metrics"]["double"]["delta"], abs_tol=1e-9),
        "配对净增区间与独立观察不符或下限不为正。",
    )


def _verify_live(report, manifest, root):
    _native(report, manifest, root)
    source = _development(report["engine_run"], root)
    _require(
        manifest["strategy_id"] == source["strategy_id"]
        and manifest["policy"] == source["policy"]
        and report["engine_sha256"] == source["artifacts"][0]["sha256"],
        "执行口径与当日复验不符。",
    )
    return source


def _recheck(account_run, root, receipt):
    data, current = _daily(account_run, root, current=True)
    _require(current == receipt and _in_window(data), "核验期间日结变化或已错过交接窗口。")


def activate(
    *,
    account_run: str,
    expected_package_id: str,
    expected_revision: int,
    expected_candidate_id: str,
    registry: ModelRegistry | None = None,
    runs_root=None,
) -> dict:
    """Promote the exact observed research package against the current production revision."""
    registry = registry or default_registry()
    with registry._connect() as conn:
        prod, best = _expect(conn, expected_package_id, expected_revision)
    _require(best["package_id"] == expected_candidate_id, "研究通道已改变。")
    if best["protected"] or expected_candidate_id == expected_package_id:
        return {"state": "blocked", "reason": "没有新的合格研究候选。"}
    report, receipt, days = _current(account_run, runs_root, prod)
    obs = report.get("observation")
    if not obs or obs["passed"] is not True or obs["sessions"] < MIN_SESSIONS or obs["cycles"] < MIN_CYCLES:
        return {"state": "blocked", "reason": "独立观察尚未通过。"}
    manifest = best["manifest"]
    source = _verify_live(report, manifest, runs_root)
    _require(
        source["identity"] == manifest["identity"] and report["research_best"]["revision"] == best["revision"],
        "最新复验不支持当前研究候选。",
    )
    dates = _chain(report, prod, best, days, runs_root)
    _metrics(obs, dates)
    evidence = {
        "identity": manifest["identity"],
        "basis": "independent_observation",
        "sessions": obs["sessions"],
        "cycles": obs["cycles"],
        "incumbent_id": expected_package_id,
        "incumbent_revision": expected_revision,
        "observation_seal": obs["seal"],
        "interval": obs["interval"],
        "metrics": obs["metrics"],
        "artifacts": [receipt, *source["artifacts"]],
    }
    with registry._connect() as conn:
        conn.execute("begin immediate")
        prod, current = _expect(conn, expected_package_id, expected_revision)
        _require(
            current["package_id"] == expected_candidate_id and current["revision"] == best["revision"],
            "复核期间研究通道已改变。",
        )
        _recheck(account_run, runs_root, receipt)
        _switch(
            conn,
            "production",
            expected_candidate_id,
            prod,
            "v3_activated",
            evidence=evidence,
            account_run=account_run,
        )
        result = sl._resolve(conn, "production")
    return sl._snapshot(registry, {"state": "activated", **result})


def rollback(
    *,
    account_run: str,
    expected_package_id: str,
    expected_revision: int,
    expected_target_package_id: str,
    registry: ModelRegistry | None = None,
    runs_root=None,
) -> dict:
    """Allow only the previous independently promoted V3 package or the original non-trading guard."""
    registry = registry or default_registry()
    target = expected_target_package_id
    with registry._connect() as conn:
        prod, _ = _expect(conn, expected_package_id, expected_revision)
        state = _context(conn)
        guard = state["guard_package_id"]
        _require(
            not prod["protected"] and target in (guard, state["rollback"]["target_package_id"]),
            "只能退回上一版已通过观察的 V3 策略或初始保护。",
        )
        manifest = sl._package(conn, target)
    report, receipt, _ = _current(account_run, runs_root, prod)
    if target != guard:
        _verify_live(report, manifest, runs_root)
    with registry._connect() as conn:
        conn.execute("begin immediate")
        prod, research = _expect(conn, expected_package_id, expected_revision)
        evidence = None
        if target != guard:
            previous = conn.execute(
                """select * from strategy_events where channel='production'
                                  and revision=? and package_id=?""",
                (expected_revision - 1, target),
            ).fetchone()
            _require(previous and previous["action"] in ("v3_activated", "v3_rolled_back"), "上一版缺少接管记录。")
            evidence = _verify_evaluation(conn, previous, manifest)
        _recheck(account_run, runs_root, receipt)
        _switch(conn, "production", target, prod, "v3_rolled_back", evidence=evidence, account_run=account_run)
        if not research["protected"]:
            _switch(conn, "research_best", guard, research, "v3_observation_reset", account_run=account_run)
        result = _context(conn)["production"]
    return sl._snapshot(registry, {"state": "rolled_back", **result})


def _verify_manual(conn, row, event, package):
    """A manual simulated-account appointment has an audit event and no evaluation credit."""
    details = json.loads(event["details_json"])
    appointed = datetime.fromisoformat(package["appointed_at"])
    _require(
        row["channel"] == "production"
        and row["evaluation_id"] is None
        and event["action"] == "v3_manual_simulation"
        and event["previous_package_id"] == package["guard_package_id"] == _guard(conn)["guard_id"]
        and package["evidence_level"] == MANUAL
        and package["automatic_promotion"] is False
        and appointed.utcoffset() == SHANGHAI.utcoffset(None)
        and appointed.date().isoformat() == package["effective_after"] >= package["account_date"]
        and all(
            details[k] == package[k]
            for k in ("account_run", "reason", "appointed_at", "effective_after", "candidate")
        ),
        "手动模拟接管记录与策略包不一致。",
    )
    sl._artifacts(package)


def _manual_hold(report, prod, best):
    account = report["production"]
    _account(account, report["date"], prod["package_id"], prod["revision"])
    research = report["research_best"]
    _require(
        prod["protected"]
        and best["protected"]
        and account.get("protected") is True
        and account.get("arm") is None
        and account.get("native_run") == report["native_run"]
        and research.get("package_id") == best["package_id"]
        and research.get("revision") == best["revision"]
        and research.get("protected") is True
        and research.get("candidate") is None,
        "手动模拟只允许从当前双保护账户接管。",
    )
    plan = account["plan"]
    _require(
        plan.get("status") == "hold"
        and plan.get("rebalance_due") is False
        and plan.get("signal_date") == report["date"]
        and plan.get("execution_date") == report["next_day"]
        and plan.get("owner_package_id") == prod["package_id"]
        and plan.get("instructions") is None
        and plan.get("instruction_hash") is None
        and isinstance(plan.get("items"), list)
        and all(
            row.get("delta_shares") == 0 and row.get("status", "hold") in {"hold", "blocked"}
            for row in plan["items"]
        ),
        "手动模拟接管要求保护持有，不能有调仓或待执行委托。",
    )


def _manual_source(report, root):
    source = _development(report["engine_run"], root)
    _require(
        source["artifacts"][0]["sha256"] == report["engine_sha256"]
        and source["as_of"] <= report["date"]
        and source["policy"] == report["native_policy"],
        "手动模拟的回放版本或评分身份不一致。",
    )
    # A guarded account can advance day by day while its last research run stays fixed.
    if source["native_run"] != report["native_run"]:
        from my_strategy.research_workbench import v3_native

        live = v3_native.report(report["native_run"])
        stored, receipt = _read(_run(report["native_run"], root) / "reports" / "summary.json")
        _require(
            stored == live
            and live["run_id"] == report["native_run"]
            and live["as_of"] == report["date"]
            and live["policy"] == source["policy"]
            and live["model_id"] == source["model_id"],
            "手动模拟缺少同版的账户日评分。",
        )
        source["artifacts"].append(receipt)
    else:
        _require(source["as_of"] == report["date"], "账户与评分收盘日不符。")
    return source


def manual_simulation(
    *,
    account_run: str,
    expected_package_id: str,
    expected_revision: int,
    arm: str,
    reason: str,
    registry: ModelRegistry | None = None,
    runs_root=None,
    apply: bool = False,
) -> dict:
    """Appoint a sealed arm to the local simulation. No orders through the Shanghai appointment date."""
    _require(isinstance(arm, str) and re.fullmatch(r"V3-(0[1-9]|1[0-4])", arm), "仅可指定已封存的 V3 策略。")
    _require(
        isinstance(reason, str) and reason.strip() and type(apply) is bool, "须明确登记手动模拟接管理由和操作。"
    )
    if registry is None and not apply:
        with read_only_registry():
            registry = default_registry()
    registry = registry or default_registry()
    with registry._connect() as conn:
        conn.execute("begin")
        prod, best = _expect(conn, expected_package_id, expected_revision)
        report, receipt = _daily(account_run, runs_root, current=True)
        _manual_hold(report, prod, best)
    source = _manual_source(report, runs_root)
    with registry._connect() as conn:
        conn.execute("begin immediate" if apply else "begin")
        prod, best = _expect(conn, expected_package_id, expected_revision)
        current, latest = _daily(account_run, runs_root, current=True)
        _require(receipt == latest, "核验期间账户发生变化。")
        _manual_hold(current, prod, best)
        stamp = datetime.now(SHANGHAI)
        _require(stamp.date().isoformat() >= report["date"], "不能指定未来日结。")
        details = {
            "candidate": arm,
            "reason": reason.strip(),
            "account_run": account_run,
            "appointed_at": stamp.isoformat(),
            "effective_after": stamp.date().isoformat(),
        }
        identity = stable_hash({"mode": MANUAL, "source": source["identity"], "arm": arm})
        manifest = {
            **source,
            **details,
            "kind": KIND,
            "schema": sl.SCHEMA,
            "mode": MANUAL,
            "policy_version": POLICY,
            "guard_package_id": expected_package_id,
            "account_date": report["date"],
            "account_native_run": report["native_run"],
            "artifacts": [*source["artifacts"], receipt],
            "label": f"V3 · {arm} · 手动模拟",
            "model_ref": "v3-manual-" + identity[:16],
            "identity": identity,
            "automatic_promotion": False,
            "evidence_level": MANUAL,
        }
        if not apply:
            preview = sl._readable(
                stable_hash(manifest), manifest, channel="production", revision=expected_revision + 1
            )
            return {**preview, "state": "preview", "protected": False, "candidate": arm}
        key = _store(conn, manifest)
        _switch(conn, "production", key, prod, "v3_manual_simulation", **details)
        result = sl._resolve(conn, "production")
    return sl._snapshot(registry, {"state": MANUAL, **result})
