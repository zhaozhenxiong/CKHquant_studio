"""Only temporary registries and sealed, synthetic accounts are used here."""

from __future__ import annotations

import json
import sqlite3
from hashlib import sha256

import pytest

from my_strategy.model_registry import direct_policy
from my_strategy.model_registry import strategy_lifecycle as lifecycle
from my_strategy.model_registry import v3_lifecycle as v3
from my_strategy.model_registry.registry import ModelRegistry


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _account(key, day, revision):
    return {
        "as_of": day,
        "package_id": key,
        "lifecycle_revision": revision,
        "status": "ready",
        "ledger_run_id": "ledger",
        "positions": [
            {
                "stock": "000001.SZ",
                "shares": 100,
                "cost_price": 10,
                "mark_price": 11,
                "mark_date": day,
                "market_value": 1100,
            }
        ],
        "cash": 2000,
        "market_value": 1100,
        "equity": 3100,
        "history": [{"date": day, "equity": 3100}],
    }


@pytest.fixture
def setup(tmp_path):
    registry = ModelRegistry(tmp_path / "db.sqlite", snapshot_path=tmp_path / "registry.json")
    manifest = {
        "schema": lifecycle.SCHEMA,
        "policy_version": lifecycle.POLICY,
        "evidence_level": "legacy_operational",
        "run_id": "old",
        "label": "old",
        "kind": "expert_full_rag",
        "model_ref": "old-model",
    }
    result = lifecycle.migrate(
        manifest,
        research_best={**manifest, "run_id": "prior-research"},
        registry=registry,
        backup_dir=tmp_path / "old",
        apply=True,
    )
    prod = result["aliases"]["production"]
    day = "2026-12-28"
    report = {
        "run_id": "original",
        "date": day,
        "status": "ready",
        "accounts": {"production": _account(prod, day, 1)},
    }
    _save(tmp_path / "original/reports/daily_report.json", report)
    return {
        "registry": registry,
        "anchor": v3.make_anchor("original", runs_root=tmp_path),
        "expected_package_id": prod,
        "expected_revision": 1,
        "backup_dir": tmp_path / "backup",
    }


def test_preview_backup_both_channels_and_idempotence(setup):
    registry = setup["registry"]
    before = registry.path.read_bytes()
    assert not v3.enabled(registry)
    preview = v3.migrate(**setup)
    assert preview["state"] == "preview" and not setup["backup_dir"].exists()
    assert registry.path.read_bytes() == before
    applied = v3.migrate(**setup, apply=True)
    assert applied["state"] == "migrated" and applied["aliases"] == preview["aliases"]
    key = applied["aliases"]["production"]
    assert applied["aliases"]["research_best"] == key
    with sqlite3.connect(applied["backup_path"]) as conn:
        assert conn.execute("pragma integrity_check").fetchone() == ("ok",)
        assert conn.execute("select package_id from strategy_aliases where channel='production'").fetchone() == (
            setup["expected_package_id"],
        )
        assert not lifecycle._v3_only(conn)
    context = v3.context(registry)
    assert v3.enabled(registry) and context["protected"] and not context["rollback"]["allowed"]
    assert context["candidate"] is None
    for lane in lifecycle.CHANNELS:
        item = lifecycle.resolve(lane, registry)
        assert item["candidate"] is None and item["evidence_level"] == "protected"
        assert item["protected"] and item["package_id"] == key and item["revision"] == 2
        assert item["manifest"]["anchor"] == setup["anchor"] and item["evaluation_id"] is None
        assert not item["manifest"]["execution"]["trading_enabled"]
    assert lifecycle.package(setup["expected_package_id"], registry)["manifest"]["run_id"] == "old"
    assert v3.migrate(**setup, apply=True)["state"] == "already_migrated"
    assert len(lifecycle.events(registry)) == 4
    assert lifecycle.context(registry)["guard_package_id"] == key


def test_no_half_migration_when_second_alias_fails(setup, monkeypatch):
    registry = setup["registry"]
    real = v3._switch

    def fail(conn, lane, *args, **kwargs):
        if lane == "research_best":
            raise ValueError("test interruption")
        return real(conn, lane, *args, **kwargs)

    monkeypatch.setattr(v3, "_switch", fail)
    with pytest.raises(ValueError, match="interruption"):
        v3.migrate(**setup, apply=True)
    assert not v3.enabled(registry)
    assert lifecycle.resolve(registry=registry)["package_id"] == setup["expected_package_id"]
    assert len(lifecycle.events(registry)) == 2


def test_supersedes_direct_queue_and_denies_old_writer_including_sql(setup):
    registry = setup["registry"]
    old = registry.register(kind="ml", name="old", run_id="old-ml", git_commit="fixture")
    registry.promote(old.model_id)
    assert registry.champion("ml").model_id == old.model_id
    with registry._connect() as conn:
        conn.execute("create table strategy_direct_rounds (id integer,status text,retry_at text,reason text)")
        conn.execute("insert into strategy_direct_rounds values(1,'pending','time','pending')")
    v3.migrate(**setup, apply=True)
    assert direct_policy.latest(registry) is None
    assert registry.champion("ml") is None
    assert [row.model_id for row in registry.entries(kind="ml")] == [old.model_id]
    with pytest.raises(sqlite3.IntegrityError, match="V3"):
        registry.promote(old.model_id)
    key = setup["expected_package_id"]
    assert lifecycle.consider_research(key, "old", registry=registry)["state"] == "v3_only"
    assert (
        lifecycle.activate(
            key, expected_package_id=key, expected_revision=1, evaluation_id="old", registry=registry
        )["state"]
        == "v3_only"
    )
    assert (
        lifecycle.rollback(
            expected_package_id=key, expected_revision=1, expected_target_package_id=key, registry=registry
        )["state"]
        == "v3_only"
    )
    with registry._connect() as conn:
        assert conn.execute("select status from strategy_direct_rounds").fetchone()[0] == "superseded"
        with pytest.raises(ValueError, match="跨版本"):
            lifecycle._switch(conn, "production", key, None, None, "imported", {})
        with pytest.raises(sqlite3.IntegrityError, match="V3"):
            conn.execute("update strategy_aliases set package_id=? where channel='production'", (key,))
        with pytest.raises(sqlite3.IntegrityError, match="V3"):
            conn.execute("delete from strategy_aliases")
    assert v3.context(registry)["protected"]


def test_bad_snapshot_or_revision_aborts_before_switch(setup):
    registry = setup["registry"]
    with pytest.raises(ValueError):
        v3.migrate(**(setup | {"expected_revision": 2}), apply=True)
    setup["anchor"]["account_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="摘要"):
        v3.migrate(**setup, apply=True)
    assert not v3.enabled(registry) and not setup["backup_dir"].exists()


@pytest.fixture
def migrated(setup, tmp_path, monkeypatch):
    result = v3.migrate(**setup, apply=True)
    root = tmp_path / "runs"

    def read_source(folder):
        engine = json.loads((folder / "v3_engine/summary.json").read_text())
        native = json.loads((root / engine["native_run"] / "reports/summary.json").read_text())
        return engine, native

    monkeypatch.setattr(v3, "_read_source", read_source)
    return {
        "expected_package_id": result["aliases"]["production"],
        "expected_revision": 2,
        "registry": setup["registry"],
        "runs_root": root,
    }


def _engine(root, winner="V3-14", name="study"):
    chosen = winner or "V3-14"
    development, profiles = [], []
    for i in range(1, 15):
        arm = f"V3-{i:02d}"
        value = 0.05 if arm == chosen else 0.0
        development.append({"id": arm, "valid": True, "score": value})
        profiles.append(
            {
                "id": arm,
                "valid": True,
                "passed": arm == winner,
                "trades": 3,
                "signature": arm,
                "net_return": value,
                "normal_return": value,
                "stress_return": value,
                "drawdown": -0.02,
                "wins": 14,
                "differences": [value] * 14,
                "median_delta": value,
                "reasons": [],
                "offsets": 14,
                "affected_paths": 0,
                "interval": {"ci95_low": value / 2},
            }
        )
    data = {
        "run_id": name,
        "strategy_id": "strategy",
        "native_run": "model",
        "control": v3.CONTROL,
        "portfolio": {"rebalance_days": 14},
        "period": 14,
        "costs": v3.COSTS,
        "development": development,
        "profiles": profiles,
        "research_only": True,
        "publication_allowed": False,
        "selected": chosen,
        "winning_candidate": winner,
        "end": "2026-05-22",
        "windows": {
            "oos_1": {"start": "2024-01-01", "end": "2025-01-01"},
            "oos_2": {"start": "2025-02-01", "end": "2026-05-22"},
        },
    }
    _save(root / "model/reports/summary.json", _native("model", "2026-12-28"))
    _save(root / name / "v3_engine/summary.json", data)
    return data


def _native(run, day):
    return {
        "run_id": run,
        "status": "completed",
        "policy": "native-policy",
        "model_id": "trained",
        "as_of": day,
        "on_time": True,
        "research_only": True,
    }


def test_research_requires_precommit_and_baseline_that_passes_all_gates(migrated):
    root = migrated["runs_root"]
    registry = migrated["registry"]
    _engine(root, None)
    assert v3.sync_research("study", **migrated)["candidate"] is None
    data = _engine(root)
    summary = root / "study/v3_engine/summary.json"
    for item, value in (
        ("affected_paths", 1),
        ("stress_return", -0.02),
        ("drawdown", -0.2),
        ("interval", {"ci95_low": 0}),
        ("signature", v3.CONTROL),
        ("trades", 0),
    ):
        changed = lifecycle._copy(data)
        changed["profiles"][-1][item] = value
        _save(summary, changed)
        with pytest.raises(ValueError, match="成交"):
            v3.sync_research("study", **migrated)
    _save(summary, data | {"selected": "V3-03"})
    with pytest.raises(ValueError, match="锁定"):
        v3.sync_research("study", **migrated)
    _save(summary, data)
    selected = v3.sync_research("study", **migrated)
    assert selected["candidate"] == "V3-14" and selected["state"] == "selected"
    assert v3.context(registry)["protected"]
    _engine(root, name="repeat")
    same = v3.sync_research("repeat", **migrated)
    assert same["state"] == "unchanged" and same["package_id"] == selected["package_id"]
    assert same["revision"] == selected["revision"]
    _engine(root, None, name="suspended")
    assert v3.sync_research("suspended", **migrated)["state"] == "no_winner"
    assert v3.context(registry)["candidate"] is None


def _publish(root, report):
    run = report["run_id"]
    digest = _save(root / run / "reports/v3_account.json", report)
    status = {"run_id": run, "status": "completed", "sha256": digest}
    _save(root / run / "status.json", status)
    _save(root.parent / "v3_production/current.json", status)
    return digest


def _observation(migrated, monkeypatch):
    """Produce a full, consecutive evidence chain over an isolated calendar."""
    import pandas as pd

    from my_strategy.latent_quant.evaluation import paired_block_interval

    root = migrated["runs_root"]
    _engine(root)
    digest = v3.sl._sha(root / "study/v3_engine/summary.json")
    best = v3.sync_research("study", **migrated)
    key = best["package_id"]
    prod = v3.context(migrated["registry"])["production"]
    incumbent = prod["candidate"]
    control = incumbent or v3.CONTROL
    first = pd.Timestamp(prod["manifest"]["effective_after"]) + pd.Timedelta(days=1) if incumbent else "2026-12-28"
    dates = pd.bdate_range(first, periods=72).strftime("%Y-%m-%d").tolist()
    monkeypatch.setattr(v3, "_sessions", lambda: dates)
    original = v3._in_window
    monkeypatch.setattr(v3, "_in_window", lambda data, stamp=None: stamp is None or original(data, stamp))
    previous = prior = seal = None
    history = {"candidate": [], "control": []}
    for i, day in enumerate(dates[:-1]):
        run = "report-" + str(i)
        native = "score-" + str(i)
        _save(root / native / "reports/summary.json", _native(native, day))
        accounts = {}
        for role, arm in (("candidate", "V3-14"), ("control", control)):
            rate = 0.001 if i and role == "candidate" else 0.0
            equity = 1e6 * (1.001**i if role == "candidate" else 1.0)
            history[role].append({"date": day, "equity": equity, "net_return": rate})
            accounts[role] = {
                "as_of": day,
                "arm": arm,
                "ledger_run_id": run,
                "positions": [],
                "history": history[role],
                "status": "ready",
                "initial_cash": 1e6,
                "cash": equity,
                "equity": equity,
                "market_value": 0,
                "total_return": equity / 1e6 - 1,
                "max_drawdown": 0.0,
                "package_id": key,
                "evidence_ok": True,
                "fills": i,
                "path_hash": role,
            }
        delta = accounts["candidate"]["total_return"]
        obs = {
            "package_id": key,
            "as_of": day,
            "next_day": dates[i + 1],
            "sessions": i,
            "cycles": i // 14,
            "min_sessions": 60,
            "min_cycles": 5,
            "previous_seal": seal,
            "run_id": run,
            "native_run": native,
            "arm": "V3-14",
            "control": control,
            "incumbent_arm": incumbent,
            "reasons": [],
            "passed": i >= 70,
            "accounts": {c: {k: v | {"cost": c} for k, v in accounts.items()} for c in v3.COSTS},
            "metrics": {
                c: {
                    "valid": True,
                    "different_path": True,
                    "delta": delta,
                    "net_return": delta,
                    "control_return": 0,
                    "drawdown": 0.0,
                    "control_drawdown": 0.0,
                }
                for c in v3.COSTS
            },
        }
        if i == 70:
            curves = tuple(
                pd.DataFrame(history[r][1:]).set_index("date").net_return for r in ("candidate", "control")
            )
            obs["interval"] = paired_block_interval([curves], seed=42, block_size=14)
        seal = v3.stable_hash(obs)
        obs["seal"] = seal
        prod = _account(migrated["expected_package_id"], day, migrated["expected_revision"])
        report = {
            "run_id": run,
            "native_run": native,
            "engine_run": "study",
            "engine_sha256": digest,
            "native_policy": "native-policy",
            "previous_run": previous,
            "previous_sha256": prior,
            "observation": obs,
            "date": day,
            "next_day": dates[i + 1],
            "production": prod | {"ledger_run_id": run},
            "research_best": {"package_id": key, "revision": best["revision"]},
            "created_at": day + "T16:00:00+08:00",
        }
        prior = _publish(root, report)
        previous = run
    return report, dict(**migrated, expected_candidate_id=key, account_run=report["run_id"])


def test_activation_recomputes_forward_evidence_and_protective_rollback_retirement(migrated, monkeypatch):
    root = migrated["runs_root"]
    registry = migrated["registry"]
    report, args = _observation(migrated, monkeypatch)
    with pytest.raises(ValueError, match="最新"):
        v3.activate(**(args | {"account_run": "report-69"}))
    for field, val in (("sessions", 59), ("cycles", 4), ("passed", False)):
        _publish(root, report | {"observation": report["observation"] | {field: val}})
        assert v3.activate(**args)["state"] == "blocked"
    bad = lifecycle._copy(report)
    obs = bad["observation"]
    del obs["seal"]
    obs["accounts"]["stress"]["control"]["fills"] = 0
    obs["seal"] = v3.stable_hash(obs)
    _publish(root, bad)
    with pytest.raises(ValueError, match="成交风险"):
        v3.activate(**args)
    _publish(root, report)
    assert v3.context(registry)["protected"]
    promoted = v3.activate(**args)
    assert promoted["state"] == "activated" and promoted["revision"] == 3
    assert not v3.context(registry)["protected"]
    assert v3.context(registry)["rollback"]["target_package_id"] == migrated["expected_package_id"]
    with pytest.raises(ValueError, match="生产版已改变"):
        v3.activate(**args)
    account = report["production"] | {
        "package_id": promoted["package_id"],
        "lifecycle_revision": 3,
        "ledger_run_id": "transition",
    }
    _publish(root, report | {"run_id": "transition", "production": account, "observation": None})
    back = {
        "account_run": "transition",
        "registry": registry,
        "runs_root": root,
        "expected_package_id": promoted["package_id"],
        "expected_revision": 3,
    }
    with pytest.raises(ValueError, match="只能退回"):
        v3.rollback(**back, expected_target_package_id="old")
    state = v3.rollback(**back, expected_target_package_id=migrated["expected_package_id"])
    assert state["state"] == "rolled_back" and state["protected"] and state["revision"] == 4
    assert v3.context(registry)["candidate"] is None
    assert v3.sync_research("study", **(migrated | {"expected_revision": 4}))["state"] == "retired"
    assert not v3.context(registry)["rollback"]["allowed"]


def test_stale_ledger_or_changed_archive_cannot_promote(migrated, monkeypatch):
    root = migrated["runs_root"]
    report, args = _observation(migrated, monkeypatch)
    _publish(root, report | {"created_at": report["next_day"] + "T09:30:00+08:00"})
    with pytest.raises(ValueError, match="过晚"):
        v3.activate(**args)
    _publish(root, report)
    (root / "report-10/reports/v3_account.json").write_text("{}")
    with pytest.raises(ValueError, match="校验码"):
        v3.activate(**args)
    (root / "study/v3_engine/summary.json").write_text("{}")
    with pytest.raises(ValueError, match="摘要"):
        v3.context(migrated["registry"])


@pytest.fixture
def locked_study(tmp_path, monkeypatch):
    import pandas as pd

    from my_strategy.research_workbench import v3_engine, v3_native

    root = tmp_path / "runs"
    data = _engine(root)
    folder = root / "study"
    native = _native("model", "2026-12-28") | {
        "seed": 42,
        "start": "2024-01-01",
        "validation_start": "2025-02-01",
        "end": "2026-05-22",
    }
    for window in data["windows"].values():
        window["sessions"] = 42
    data.update(data["windows"]["oos_2"])
    periods = {k: pd.date_range(w["start"], w["end"], periods=w["sessions"]) for k, w in data["windows"].items()}
    data.update(source={"scores": "original"}, evidence={"execution": "fixed"})
    lock = {
        k: data[k]
        for k in (
            "run_id",
            "native_run",
            "selected",
            "development",
            "source",
            "evidence",
            "control",
            "strategy_id",
        )
    }
    data["files"] = {"selection.json": _save(folder / "v3_engine/selection.json", lock)}
    _save(root / "model/reports/summary.json", native)
    monkeypatch.setattr(v3_engine, "load", lambda _: data)
    monkeypatch.setattr(v3_engine, "strategy_id", lambda: "strategy")
    monkeypatch.setattr(v3_engine, "_periods", lambda _: periods)
    monkeypatch.setattr(v3_engine, "_manifest", lambda _: {"scores": "original"})
    monkeypatch.setattr(v3_native, "_verify", lambda _: (native, {}))
    monkeypatch.setattr(v3_native, "_identity", lambda model, seed: native["policy"])
    return folder, data, lock


def test_nonrolling_windows_and_precommit_are_bound_to_source(locked_study):
    folder, data, lock = locked_study
    assert v3._read_source(folder)[0]["selected"] == "V3-14"
    data["windows"]["oos_1"]["end"] = "2025-01-02"
    with pytest.raises(ValueError, match="固定"):
        v3._read_source(folder)
    data["windows"]["oos_1"]["end"] = "2025-01-01"
    data["selected"] = "V3-02"
    with pytest.raises(ValueError, match="锁定"):
        v3._read_source(folder)
    data["selected"] = lock["selected"]
    data["files"]["selection.json"] = _save(folder / "v3_engine/selection.json", {})
    with pytest.raises(ValueError, match="锁定"):
        v3._read_source(folder)


def test_rolling_requires_sealed_selection_and_full_chain_verification(locked_study, monkeypatch):
    from types import SimpleNamespace

    from my_strategy import research_workbench

    folder, data, lock = locked_study
    visited = []

    def verify(result):
        visited.append(result["run_id"])
        if result["rolling"]["head"] != "genuine":
            raise ValueError("封存链断裂")

    monkeypatch.setattr(research_workbench, "v3_rolling", SimpleNamespace(verify=verify), raising=False)
    stamp = {"version": 1, "head": "genuine", "lock": "locked", "release_date": "2026-12-28"}
    # A rolling study has its own score archive, unlike the latest single-day native run.
    data["rolling"] = stamp
    data["source"] = {"scores": "rolling"}
    data["windows"]["oos_2"]["end"] = data["end"] = "2026-12-25"
    with pytest.raises(ValueError, match="锁定"):
        v3._read_source(folder)

    def seal():
        data["files"]["selection.json"] = _save(folder / "v3_engine/selection.json", lock)

    lock.update(rolling=stamp, source=data["source"])
    seal()
    assert v3._read_source(folder)[0]["source"] == {"scores": "rolling"}
    assert visited == ["study"]
    stamp["head"] = "broken"
    seal()
    with pytest.raises(ValueError, match="断裂"):
        v3._read_source(folder)
    del stamp["lock"]
    seal()
    with pytest.raises(ValueError, match="滚动复验缺少"):
        v3._read_source(folder)
    del lock["rolling"]
    del data["rolling"]
    seal()
    with pytest.raises(ValueError, match="固定复验"):
        v3._read_source(folder)


@pytest.fixture
def appointment(migrated):
    root = migrated["runs_root"]
    key = migrated["expected_package_id"]
    day = "2026-12-28"
    run = "protected-close"
    _engine(root, winner=None, name="fixed")
    plan = {
        "signal_date": day,
        "execution_date": "2026-12-29",
        "status": "hold",
        "rebalance_due": False,
        "next_rebalance_date": "2027-01-15",
        "next_execution_date": "2027-01-18",
        "items": [{"stock": "000001.SZ", "delta_shares": 0, "status": "hold"}],
        "owner_package_id": key,
    }
    account = _account(key, day, migrated["expected_revision"]) | {
        "ledger_run_id": run,
        "arm": None,
        "native_run": "model",
        "protected": True,
        "plan": plan,
    }
    report = {
        "run_id": run,
        "production": account,
        "date": day,
        "next_day": plan["execution_date"],
        "research_best": {"candidate": None, "protected": True, "package_id": key, "revision": 2},
        "engine_run": "fixed",
        "engine_sha256": lifecycle._sha(root / "fixed/v3_engine/summary.json"),
        "native_run": "model",
        "native_policy": "native-policy",
        "observation": None,
    }
    _publish(root, report)
    return report, dict(**migrated, account_run=run, reason="人工明确指定本地模拟")


@pytest.mark.parametrize("arm", ["V3-04", "V3-10", "V3-14"])
def test_manual_simulation_is_an_explicit_one_way_appointment_not_a_research_win(appointment, arm, monkeypatch):
    report, options = appointment
    registry = options["registry"]
    before = v3.context(registry)
    prior = registry.path.read_bytes()
    monkeypatch.setattr(v3, "_in_window", lambda _: False)
    preview = v3.manual_simulation(arm=arm, **options)
    assert preview["state"] == "preview" and preview["candidate"] == arm
    assert registry.path.read_bytes() == prior
    now = v3.datetime.now(v3.SHANGHAI)
    applied = v3.manual_simulation(arm=arm, **options, apply=True)
    state = v3.context(registry)
    prod = state["production"]
    manifest = prod["manifest"]
    stamp = v3.datetime.fromisoformat(manifest["appointed_at"])
    assert now <= stamp <= v3.datetime.now(v3.SHANGHAI)
    assert manifest["effective_after"] == stamp.date().isoformat() and stamp.utcoffset() == v3.timedelta(hours=8)
    assert manifest["mode"] == prod["evidence_level"] == applied["state"] == "manual_simulation"
    assert prod["candidate"] == arm and prod["package_id"] == applied["package_id"]
    assert manifest["reason"] == options["reason"] and prod["evaluation_id"] is None
    assert manifest["automatic_promotion"] is False and not state["protected"]
    assert state["candidate"] is None and state["research_best"] == before["research_best"]
    assert state["rollback"]["target_package_id"] == before["guard_package_id"]
    assert state["events"][0]["action"] == "v3_manual_simulation"
    assert v3._daily(report["run_id"], options["runs_root"], current=True)[0] == report
    with registry._connect() as conn:
        assert not conn.execute("select 1 from strategy_evaluations").fetchone()
    with pytest.raises(ValueError, match="生产版已改变"):
        v3.manual_simulation(arm=arm, apply=True, **options)
    with pytest.raises(ValueError, match="策略版本|双保护"):
        v3.manual_simulation(
            arm=arm, apply=True, **(options | {"expected_package_id": prod["package_id"], "expected_revision": 3})
        )


def test_manual_simulation_rejects_broken_identity_pending_or_nonprotected_accounts(appointment, migrated):
    report, args = appointment
    root = args["runs_root"]
    args["apply"] = True
    for arm in ("V3-00", "V3-15", "A18", ""):
        with pytest.raises(ValueError, match="封存"):
            v3.manual_simulation(arm=arm, **args)
    with pytest.raises(ValueError, match="理由"):
        v3.manual_simulation(arm="V3-10", **(args | {"reason": " "}))
    for part in (
        {"status": "ready"},
        {"rebalance_due": True},
        {"instructions": {"orders": []}},
        {"owner_package_id": "old"},
        {"items": [{"delta_shares": -100}]},
    ):
        altered = lifecycle._copy(report)
        altered["production"]["plan"].update(part)
        _publish(root, altered)
        with pytest.raises(ValueError, match="待执行委托"):
            v3.manual_simulation(arm="V3-10", **args)
    for part in ({"engine_sha256": "changed"}, {"native_policy": "changed"}):
        _publish(root, report | part)
        with pytest.raises(ValueError, match="回放版本"):
            v3.manual_simulation(arm="V3-10", **args)
    _publish(root, report)
    _engine(root)
    v3.sync_research("study", **migrated)
    with pytest.raises(ValueError, match="双保护"):
        v3.manual_simulation(arm="V3-10", **args)
    assert v3.context(args["registry"])["protected"]


def test_auto_promotion_over_manual_compares_actual_incumbent_but_may_only_restore_guard(
    appointment, migrated, monkeypatch
):
    _, options = appointment
    manual = v3.manual_simulation(arm="V3-10", apply=True, **options)
    after = migrated | {"expected_package_id": manual["package_id"], "expected_revision": manual["revision"]}
    day, args = _observation(after, monkeypatch)
    assert day["observation"]["control"] == "V3-10"
    assert v3.activate(**args)["state"] == "activated"
    state = v3.context(migrated["registry"])
    assert state["production"]["evidence_level"] == "independent_observation"
    assert state["rollback"]["target_package_id"] == state["guard_package_id"]
