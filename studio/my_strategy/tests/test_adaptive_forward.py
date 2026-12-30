import json
from itertools import count
from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_forward as forward
from my_strategy.research_workbench import adaptive_observations as observations


@pytest.fixture
def live(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-04-01", periods=8)
    names = ["600000.SH", "600001.SH"]
    clock = [None]
    source = {k: k for k in forward.IDENTITY}
    monkeypatch.setattr(forward.inputs, "HOME", tmp_path / "shadow")
    monkeypatch.setattr(forward.inputs, "binding", lambda: source.copy())
    monkeypatch.setattr(forward.latent_api, "_run_folder", lambda run: tmp_path / run)
    monkeypatch.setattr(forward, "_now", lambda: clock[0])
    monkeypatch.setattr(forward.data_update, "trading_sessions", lambda: days)
    monkeypatch.setattr(forward.execution, "execution_evidence_identity", lambda: {"test": "rules"})
    monkeypatch.setattr(
        forward.execution, "load_market_evidence", lambda: forward.execution.MarketEvidence({}, {})
    )
    archive = SimpleNamespace(
        folder=tmp_path,
        metadata={"end": str(days[0].date())},
        report={"initial_cash": 1_000_000, "expense_model": {}, "roster_sha256": forward.stable_hash(names)},
    )
    strategy = forward.execution.Strategy(
        top_n=1, rebalance_days=14, selection_mode="cross_sectional_rank", min_score=None
    )
    monkeypatch.setattr(forward, "_archive", lambda data: (archive, strategy))
    chunks = []
    for idx, day in enumerate(days[1:4], start=1):
        key = str(day.date())
        frame = pd.DataFrame(
            {
                "date": day,
                "stock": names,
                "trade_open": 10.0,
                "trade_close": 10.0,
                "has_trade_price": True,
                "amount": 20_000_000.0,
                "volume": 2_000_000.0,
                "board": "sh_main",
                "industry": "finance",
                "signal_eligible": True,
            }
        )
        tables = {
            "market": frame,
            "status": pd.DataFrame(columns=["date", "stock", "market_status", "source"]),
            "benchmark": pd.DataFrame({"date": [day], "daily_return": [0.003]}),
            "roster": pd.DataFrame({"stock": names, "delist_date": pd.NaT}),
        }
        folder = tmp_path / key / "data_snapshots"
        folder.mkdir(parents=True)
        files = {}
        for name in forward.tape.confirmation.TAPE_FILES:
            path = folder / f"{name}.parquet"
            tables.get(name, frame).to_parquet(path, index=False)
            files[name] = forward.inputs.sha(path)
        report = {
            "schema": forward.tape.SCHEMA,
            "run_id": key,
            "dates": [key],
            "files": files,
            "base": forward.stable_hash(archive.report),
            "previous_end": str(days[idx - 1].date()),
        }
        path = tmp_path / key / forward.tape.REPORT
        forward.write_json(path, report)
        chunks.append({"run_id": key, "dates": [key], "sha256": forward.inputs.sha(path)})
    forward.write_json(
        tmp_path / forward.tape.HEAD,
        {"schema": forward.tape.SCHEMA, "base": forward.stable_hash(archive.report), "items": chunks},
    )

    def step(i, *, at=None, hour=16, minute=0, swap=False, package="package_id", pairs=False, swap_a17=False):
        now = days[at if at is not None else i].to_pydatetime()
        clock[0] = now.replace(hour=hour, minute=minute, tzinfo=forward.data_update.SHANGHAI)
        source.update(as_of=str(days[i].date()), package_id=package, ledger=f"ledger_{i}")
        scores = pd.DataFrame(
            {"date": days[i], "stock": names, "base": [0.9, 0.1], "A18": [0.2, 0.8] if not swap else [0.8, 0.2]}
        )
        ctx = SimpleNamespace(run_id=f"run_{i}", run_dir=lambda: tmp_path / f"run_{i}")
        if pairs:
            scores["A17"] = [0.2, 0.8] if swap_a17 else [0.8, 0.2]
            scores["KnnAdd"] = [0.4, 0.6]
            return observations.observe(ctx, source.copy(), scores, policy="a" * 64, period=14)
        return forward.observe(ctx, source.copy(), scores, policy="a" * 64, period=14)

    return step, days


@pytest.fixture
def multi_live(live, tmp_path, monkeypatch):
    create = observations._engine
    sequence = count()

    def private(candidate):
        engine = create(candidate)
        engine._archive = forward._archive
        engine._now = forward._now
        return engine

    def child(*, task, config, **kwargs):
        assert config["research_only"] and config["parent"].startswith("run_")
        name = f"{task}-{next(sequence)}"
        return SimpleNamespace(run_id=name, run_dir=lambda: tmp_path / name)

    monkeypatch.setattr(observations, "_engine", private)
    monkeypatch.setattr(observations, "create_run_context", child)
    return live


def test_existing_a18_preserved_and_each_pair_has_separate_evidence(multi_live, tmp_path):
    step, days = multi_live
    legacy = step(1)
    old = {p: p.read_bytes() for p in (tmp_path / "shadow").rglob("*.json")}
    assert legacy["sessions"] == 1 and old
    first = step(1, pairs=True)
    assert first["A18"] == legacy
    assert all(p.read_bytes() == payload for p, payload in old.items())
    assert forward.ARMS == ("base", "A18")
    assert set(first) == {"A18", "A17", "KnnAdd"}
    assert len({result["policy"] for result in first.values()}) == 3
    assert len(list((tmp_path / "shadow").glob("forward/*/signals/*.json"))) == 3
    changed = step(1, pairs=True, swap_a17=True)
    assert changed["A17"]["status"] == "观察受阻"
    assert changed["A18"] == legacy and changed["KnnAdd"]["sessions"] == 1
    second = step(2, pairs=True)
    assert len({row["run_id"] for row in second.values()}) == 3
    for name, row in second.items():
        assert row["executed_sessions"] == 1 and not row["passed"]
        assert set(row["summaries"]) == {"base", name}
        if name != "A18":
            assert row["candidate"] == name and row["reference"] == "A0"
            assert row["observation_run"] == row["run_id"]
        root = tmp_path / row["run_id"] / "backtests/adaptive_forward"
        for arm in ("base", name):
            trades = pd.read_parquet(root / arm / "double/trades.parquet")
            assert trades.symbol.tolist() == ["600000.SH" if arm in {"base", "A17"} else "600001.SH"]
            assert trades.signal_date.tolist() == [str(days[1].date())]
            assert trades.date.tolist() == [str(days[2].date())]
    assert all(r["sessions"] == 3 for r in step(3, pairs=True).values())


def test_new_pairs_never_reconstruct_existing_a18_history(multi_live):
    step, days = multi_live
    assert step(1)["sessions"] == 1
    added = step(1, pairs=True, at=2, hour=12)
    assert added["A18"]["sessions"] == 1
    for name in observations.ADDITIONAL:
        assert added[name]["status"] == "已登记" and not added[name]["sessions"]
        assert added[name]["first_session"] == str(days[2].date())
    assert all(r["status"] == "观察受阻" for r in step(3, pairs=True).values())


def test_expired_day_registration_then_immutable_verified_next_open_replay(live, tmp_path):
    step, days = live
    registered = step(0, at=1, hour=13)
    assert registered["status"] == "已登记" and not registered["sessions"]
    assert registered["first_session"] == str(days[1].date())
    first = step(1)
    assert first["sessions"] == 1 and first["executed_sessions"] == 0
    assert step(1, at=2, hour=9, minute=29) == first
    assert step(1, swap=True)["status"] == "观察受阻"
    second = step(2)
    assert second["status"] == "观察中" and second["executed_sessions"] == 1
    for arm, symbol in zip(forward.ARMS, ("600000.SH", "600001.SH")):
        for name in forward.COSTS:
            metrics = second["summaries"][arm][name]
            assert metrics["checks"]["next_session_verified"] and metrics["risk"]["verified"]
            trades = pd.read_parquet(tmp_path / f"run_2/backtests/adaptive_forward/{arm}/{name}/trades.parquet")
            assert trades.symbol.tolist() == [symbol]
            assert trades.signal_date.iloc[0] == str(days[1].date()) and trades.date.iloc[0] == str(days[2].date())
    assert step(3)["sessions"] == 3
    assert step(3)["cycles"] == 0 and not step(3)["passed"]
    path = tmp_path / "run_3/backtests/adaptive_forward/A18/double/trades.parquet"
    path.write_bytes(b"tampered")
    assert step(3)["status"] == "观察受阻"


def test_no_backfill_after_open_or_on_missed_close(live):
    step, _ = live
    assert step(0, at=1, hour=12)["status"] == "已登记"
    assert step(1, at=2, hour=9, minute=30)["status"] == "观察受阻"
    assert step(2)["status"] == "观察受阻"
    fresh = step(2, package="other")
    assert fresh["sessions"] == 1 and fresh["executed_sessions"] == 0


@pytest.mark.parametrize("change", ["scores", "market"])
def test_tampering_blocks_forward_only(live, tmp_path, change):
    step, days = live
    assert step(1)["status"] == "观察中"
    if change == "market":
        (tmp_path / str(days[1].date()) / "data_snapshots/market.parquet").write_bytes(b"changed")
    else:
        path = next((tmp_path / "shadow").glob("forward/*/signals/*.json"))
        value = json.loads(path.read_text(encoding="utf-8"))
        value["data"]["scores"][0]["A18"] = 0.9
        forward.write_json(path, value)
    assert step(2)["status"] == "观察受阻"


@pytest.mark.parametrize("candidate", ["A18", "A17", "KnnAdd"])
def test_full_period_requires_71_closes_and_all_cost_checks(candidate):
    engine = forward if candidate == "A18" else observations._engine(candidate)
    seal = {"period": 14, "first_session": "first", "policy": "test", "run_id": "seal"}
    rows = [{"date": str(i)} for i in range(71)]
    base = {
        "total_return": 0.01,
        "max_drawdown": -0.04,
        "trade_count": 2,
        "fills_with_unknown_market_status": 0,
        "fills_at_possible_risk_warning_boundary": 0,
        "stale_positions_at_end": 0,
    }
    summary = {
        "run_id": "last",
        "summaries": {
            candidate: {c: base | {"total_return": 0.02} for c in forward.COSTS},
            "base": {c: base for c in forward.COSTS},
        },
    }
    assert not engine._result(seal, rows[:-1], summary)["passed"]
    result = engine._result(seal, rows, summary)
    assert result["passed"] and result["research_only"]
    assert set(result["summaries"]) == {"base", candidate}
    for cost, field, value in [
        ("triple", "total_return", -0.01),
        ("normal", "total_return", 0.009),
        ("double", "total_return", 0.01),
        ("double", "max_drawdown", -0.05),
        ("normal", "trade_count", 0),
        ("double", "fills_with_unknown_market_status", 1),
        ("triple", "stale_positions_at_end", 1),
        ("normal", "fills_at_possible_risk_warning_boundary", 1),
    ]:
        metrics = summary["summaries"][candidate][cost]
        previous = metrics[field]
        metrics[field] = value
        assert not engine._result(seal, rows, summary)["passed"]
        metrics[field] = previous
