"""An isolated 2+2 calendar exercises the full receipt protocol with a miniature replay grid."""

from datetime import timedelta
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import v3_rolling as rolling

engine, rt = rolling.engine, rolling.rt


@pytest.fixture
def tape(monkeypatch, tmp_path):
    home, root = tmp_path / "production", tmp_path / "runs"
    home.mkdir()
    root.mkdir()
    days = pd.bdate_range("2027-01-04", periods=12)
    dates = list(days.strftime("%Y-%m-%d"))
    live = SimpleNamespace(now=None, reports=[], dates=dates, evaluations=[], selected="V3-01")
    monkeypatch.setattr(rt, "HOME", home)
    monkeypatch.setattr(rt, "ROOT", root)
    monkeypatch.setattr(rt.data_update, "trading_sessions", lambda: days)
    monkeypatch.setattr(rolling, "_now", lambda: live.now)
    monkeypatch.setattr(rolling, "DEV_SIZE", 2)
    monkeypatch.setattr(rolling, "VALID_SIZE", 2)
    monkeypatch.setattr(rolling.native, "_identity", lambda *args: "policy")
    monkeypatch.setattr(engine, "ARMS", ("V3-01", "V3-04"))
    monkeypatch.setattr(engine, "GRID", (("normal", 0),))
    monkeypatch.setattr(engine, "TABLES", ("daily",))

    def context(task, as_of_date, seed, **kwargs):
        name = f"{task}-{as_of_date}"
        path = root / name
        (path / "data_snapshots").mkdir(parents=True)
        return SimpleNamespace(
            run_id=name,
            run_dir=lambda: path,
            seed=seed,
            to_dict=lambda: {"as_of_date": as_of_date, "run_id": name},
        )

    def native(run):
        path = root / run
        paths = {k: path / (k + ".parquet") for k in (*rolling.TABLES, "roster")}
        return rolling.latent_api._read(path / "reports/summary.json"), paths

    def close(i, *, timely=True, observed=False, incumbent=None, best=None, late=False, bad_fold=False):
        date = dates[i]
        now = days[i].tz_localize(rt.CLOCK) + timedelta(hours=16)
        live.now = (days[i + 1].tz_localize(rt.CLOCK) + timedelta(hours=10)) if late else now
        run, account = f"native{i}", f"account{i}"
        folder = root / run
        folder.mkdir()
        keys = pd.DataFrame({"date": [days[i] - timedelta(days=1), days[i]], "stock": ["000001.SZ"] * 2})
        market = keys.assign(close=[8.0, 10.0], fold=["warmup", "live"])
        scores = keys.assign(
            state="震荡",
            fold=[engine.DEV, engine.VALID if bad_fold else "live"],
            **{"V3-01": [0.9, i / 10], "V3-04": [0.2, 0.3]},
        )
        frames = {
            "scores": scores,
            "market": market,
            "status": keys[:0],
            "roster": pd.DataFrame({"stock": ["000001.SZ"]}),
            "benchmark": pd.DataFrame({"date": [days[i]], "benchmark": [0.01]}),
        }
        for key, frame in frames.items():
            rolling._write_table(folder / (key + ".parquet"), frame)
        summary = {
            "as_of": date,
            "run_id": run,
            "model_id": "model",
            "policy": "policy",
            "status": "completed",
            "on_time": timely,
            "captured_at": now.isoformat(),
            "previous_run": f"native{i - 1}",
            "seed": 42,
            "research_only": True,
            "gate_cutoff": dates[0],
        }
        rolling.write_json(folder / "reports/summary.json", summary)
        rolling.write_json(
            folder / "status.json",
            {
                "run_id": run,
                "status": "completed",
                "policy": "policy",
                "files": {
                    "roster": rt.checksum(folder / "roster.parquet"),
                    "summary": rt.checksum(folder / "reports/summary.json"),
                },
            },
        )
        old = rolling.latent_api._read(home / "current.json")
        report = {
            "run_id": account,
            "date": date,
            "next_day": dates[i + 1],
            "native_run": run,
            "native_policy": "policy",
            "previous_run": old.get("run_id"),
            "previous_sha256": old.get("sha256"),
            "created_at": now.isoformat(),
            "start": {"date": dates[0]},
            "observation": {"sessions": 4} if observed else None,
            "research_best": {
                "protected": not best,
                "candidate": "V3-01" if best else None,
                "package_id": best or "guard",
            },
            "verification": {
                "verified": True,
                "date": date,
                "job_id": run,
                "inputs": "test",
                "checked_at": now.isoformat(),
            },
            "production": {
                "protected": not incumbent,
                "arm": "V3-01" if incumbent else None,
                "package_id": incumbent or "guard",
                "lifecycle_revision": 1,
                "execution_package_id": incumbent or "guard",
                "ledger_run_id": account,
                "as_of": date,
            },
        }
        ctx = SimpleNamespace(run_id=account, run_dir=lambda: root / account)
        rt._publish(report, ctx)
        live.reports.append(report)
        return report

    def evaluate(ctx, paths, labels, sessions, fold, folder, progress, workers):
        frame = pd.read_parquet(paths["scores"])
        assert frame.date.max() <= live.now.tz_localize(None).normalize()
        if fold == engine.VALID:
            assert frame.date.max() < live.now.tz_localize(None).normalize()
        assert frame["V3-01"].tolist() == [days.get_loc(day) / 10 for day in frame.date]
        assert pd.DatetimeIndex(frame.loc[frame.fold == fold, "date"]).equals(sessions)
        if fold == engine.VALID:
            assert (folder / "selection.json").is_file()
        live.evaluations.append(fold)
        rows, files = [], {}
        for arm in engine.ARMS:
            rows.append({"id": arm, "score": 1.0, "valid": True, "passed": arm == live.selected, "reasons": []})
            name = engine._prefix(fold, arm, "normal", 0) + "/daily.parquet"
            path = folder / name
            path.parent.mkdir(parents=True)
            rolling._write_table(path, pd.DataFrame({"date": sessions}))
            files[name] = rt.checksum(path)
        name = fold + "/scenarios.json"
        rolling.write_json(folder / name, {"rows": rows})
        files[name] = rt.checksum(folder / name)
        return rows, files

    monkeypatch.setattr(rolling, "create_run_context", context)
    monkeypatch.setattr(rolling.native, "_verify", native)
    monkeypatch.setattr(engine, "_evaluate", evaluate)
    live.close = close
    close(0)
    return live


@pytest.mark.parametrize("winner", ["V3-01", None])
def test_release_is_separate_from_the_folds_and_historical_proof_persists(tape, winner):
    assert rolling.status()["required"] == 4 and not (rt.HOME / "rolling.json").exists()
    tape.selected = winner
    for i, stage in enumerate(("development", "validation", "validation", "await_release", "completed"), 1):
        report = tape.close(i)
        state = rolling.advance(report)
        assert rolling.advance(report) == rolling.status() == state
        assert state["stage"] == stage and state["sessions"] == min(i, 4)
        assert bool(state["engine_run"]) == (i == 5)
        if i == 2:
            assert state["lock"] and tape.evaluations == [engine.DEV]
    assert tape.evaluations == [engine.DEV, engine.DEV, engine.VALID]
    assert state["winning_candidate"] == winner
    folder = rt.folder(state["engine_run"])
    result = engine.load(folder)
    choice = rolling.latent_api._read(folder / engine.DIRECTORY / "selection.json")
    assert set(choice) == {
        "run_id",
        "native_run",
        "development",
        "selected",
        "source",
        "control",
        "strategy_id",
        "rolling",
        "evidence",
    }
    assert result["end"] == tape.dates[4] and result["native_run"] == "native5"
    assert rolling.advance(tape.close(6, observed=True))["stage"] == "paused"
    rolling.verify(result)
    with pytest.raises(ValueError):
        rolling.verify(result | {"rolling": dict(result["rolling"], head="fake")})
    proof = rt.folder(state["chain_run"]) / "samples/003/scores.parquet"
    proof.write_bytes(b"changed")
    with pytest.raises(ValueError, match="切片"):
        rolling.verify(result)


def test_late_days_pauses_and_skipped_days_never_backfill(tape):
    first = rolling.advance(tape.close(1))
    assert rolling.advance(tape.close(2, late=True))["stage"] == "gap"
    assert rolling.advance(tape.close(3, timely=False))["stage"] == "gap"
    assert rolling.advance(tape.close(4, observed=True))["stage"] == "paused"
    assert rolling.advance(tape.close(5))["stage"] == "paused"
    second = rolling.advance(tape.close(6))
    assert second["sessions"] == 1 and second["chain_run"] != first["chain_run"]
    old = tape.close(7)
    current = tape.close(8)
    with pytest.raises(ValueError, match="当前"):
        rolling.advance(old)
    assert rolling.advance(current)["sessions"] == 1
    assert tape.evaluations == []


def test_incumbent_can_evolve_but_no_handover_or_other_observation_can_enter(tape):
    assert rolling.advance(tape.close(1, observed=True, best="x"))["stage"] == "paused"
    assert rolling.advance(tape.close(2, incumbent="x", best="x"))["stage"] == "paused"
    first = rolling.advance(tape.close(3, incumbent="x", best="x"))
    assert first["sessions"] == 1 and first["owner"]["package_id"] == "x"
    assert rolling.advance(tape.close(4, incumbent="x"))["sessions"] == 2
    assert rolling.advance(tape.close(5, incumbent="x", best="y"))["stage"] == "paused"
    assert rolling.advance(tape.close(6, incumbent="y", best="y"))["stage"] == "paused"
    next_chain = rolling.advance(tape.close(7, incumbent="y"))
    assert next_chain["chain_run"] != first["chain_run"] and next_chain["sessions"] == 1
    assert rolling.advance(tape.close(8, incumbent="z", best="z"))["stage"] == "paused"


def test_wrong_fold_or_modified_development_lock_cannot_reach_validation(tape):
    with pytest.raises(ValueError, match="live"):
        rolling.advance(tape.close(1, bad_fold=True))
    rolling.advance(tape.close(2))
    state = rolling.advance(tape.close(3))
    path = rt.folder(state["chain_run"]) / "reports/lock.json"
    rolling.write_json(path, rolling.latent_api._read(path) | {"selected": engine.CONTROL})
    rolling.advance(tape.close(4))
    rolling.advance(tape.close(5))
    with pytest.raises(ValueError, match="开发选择"):
        rolling.advance(tape.close(6))
    assert tape.evaluations == [engine.DEV]


def test_min_variance_reconciliation_only_accepts_roundoff():
    frame = pd.DataFrame({"run_id": ["a"], "target_weight": [0.12], "filled_shares": [600], "price": [6.0]})
    assert rolling._same_execution(frame, frame.assign(run_id="b", target_weight=0.12 + 3.0e-16))
    assert not rolling._same_execution(frame, frame.assign(target_weight=0.12 + 2.0e-10))
    assert not rolling._same_execution(frame, frame.assign(filled_shares=599))
    assert not rolling._same_execution(frame, frame.assign(price=6.0 + 1.0e-13))
    assert not rolling._same_execution(frame, frame.assign(target_weight=float("nan")))
