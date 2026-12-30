import pandas as pd
import pytest

from my_strategy.core import paths
from my_strategy.latent_quant.domestic_runner import FrozenInputs
from my_strategy.research_workbench import expert_api, production_backtest, production_backtest_run as configured


MODEL = "0123456789abcdef"


@pytest.fixture
def archive(monkeypatch, tmp_path):
    report = {"scope": ["000001.SZ", "000002.SZ"], "market_evidence": configured.execution_evidence_identity(),
              "input_evidence": {}, "spec": {
        "initial_cash": 1000., "cost_model": {"commission": .0003, "slippage": .0005},
        "costs": {"normal": 1., "double": 2.}, "portfolio": {"top_n": 5},
    }}
    meta = {"model_id": MODEL, "run_id": "original", "policy_id": "D10", "scope_count": 2,
            "start": "2026-04-01", "end": "2026-04-13", "sessions": 6, "label": "RAG · D10", "report_url": "/study"}
    entry = production_backtest.Archive(tmp_path, meta, report, False)
    monkeypatch.setattr(production_backtest, "_pinned", lambda model_id, registry: entry)
    monkeypatch.setattr(configured, "_calendar", lambda archive: [
        ("oos_1", pd.DatetimeIndex(["2026-04-01", "2026-04-02", "2026-04-03"])),
        ("oos_2", pd.DatetimeIndex(["2026-04-09", "2026-04-10", "2026-04-13"])),
    ])
    monkeypatch.setattr(configured.d10_replay_tail, "coverage", lambda archive: {
        "dates": [], "archive_end": "2026-04-13", "end": "2026-04-13", "market_end": "2026-04-17",
        "next_required_session": "2026-04-14", "message": "缺少已核验评分。", "provenance": [],
    })
    return entry


def request(**overrides):
    return {"model_id": MODEL, "start": "2026-04-01", "end": "2026-04-13", "cost": "normal", **overrides}


def test_configuration_uses_sealed_dates_and_preparation_stays_pinned(archive):
    config = configured.configuration(MODEL)
    assert config["runnable"]
    assert config["portfolio"] == {"top_n": 5}
    assert config["symbols"] == ["000001.SZ", "000002.SZ"]
    assert "2026-04-06" not in config["dates"]
    spec = configured.prepare(request(symbols=["000002.SZ", "000002.SZ"], commission_bps="0.00000001"))
    assert spec["settings"]["symbols"] == ["000002.SZ"]
    assert spec["settings"]["commission_bps"] == 1e-8
    assert configured.prepare(spec["settings"]) == spec
    assert spec["source"]["study_run_id"] == "original"
    assert spec["source"]["policy_id"] == "D10"


@pytest.mark.parametrize(("params", "code"), [
    ({"end": "2026-12-07"}, "rag_backtest_coverage"),
    ({"start": "2026-04-13"}, "rag_backtest_short_fold"),
    ({"start": "2026-04-04", "end": "2026-04-08"}, "rag_backtest_empty"),
    ({"symbols": ["002436.SZ"]}, "rag_backtest_outside_pool"),
    ({"initial_cash": True}, "invalid_backtest_capital"),
    ({"cost": "double", "slippage_bps": "5000"}, "invalid_backtest_cost"),
])
def test_config_rejects_unavailable_days_outside_symbols_and_invalid_finance(archive, params, code):
    with pytest.raises(configured.RouteError) as error:
        configured.prepare(request(**params))
    assert error.value.code == code


@pytest.fixture
def continuation(archive, monkeypatch):
    tail = configured.d10_replay_tail
    dates = ["2026-04-14", "2026-04-15", "2026-04-16"]
    provenance = {"kind": "historical", "start": dates[0], "end": dates[-1], "sessions": len(dates)}
    monkeypatch.setattr(tail, "coverage", lambda archive: {
        "dates": dates, "archive_end": "2026-04-13", "end": dates[-1], "market_end": "2026-04-17",
        "next_required_session": "2026-04-17", "message": "缺少已核验评分。", "provenance": [provenance],
    })
    monkeypatch.setattr(tail, "pin", lambda archive, end: {"sessions": [
        {"session": day, "kind": "historical", "sha256": "a" * 64} for day in dates if day <= end
    ]})
    return dates, provenance


def test_config_advertises_only_the_continuous_verified_dates(archive, continuation):
    dates, provenance = continuation
    config = configured.configuration(MODEL)
    assert config["end"] == config["defaults"]["end"] == dates[-1]
    assert config["dates"][-3:] == dates
    assert config["sessions"] == 9
    assert config["coverage"]["market_end"] == "2026-04-17"
    assert config["coverage"]["provenance"][-1] == provenance
    assert "2026-04-17" not in config["dates"]
    with pytest.raises(configured.RouteError, match="缺少已核验评分"):
        configured.prepare(request(end="2026-04-17"))
    with pytest.raises(configured.RouteError, match="至少需要两个已核验交易日"):
        configured.prepare(request(start=dates[-1], end=dates[-1]))


@pytest.mark.parametrize("bind_package", [False, True])
def test_continuous_run_keeps_cash_positions_and_next_open_across_archive_boundary(
        archive, continuation, monkeypatch, tmp_path, bind_package):
    dates, provenance = continuation
    archive.report["spec"]["portfolio"] = {"top_n": 1, "rebalance_days": 2, "min_score": None,
                                          "selection_mode": "cross_sectional_rank"}
    stock = archive.report["scope"][0]
    roster = pd.DataFrame({"delist_date": pd.NaT}, index=pd.Index(archive.report["scope"], name="stock"))

    def data(days):
        sessions = pd.DatetimeIndex(days)
        frame = pd.DataFrame({"stock": stock, "date": sessions, "trade_open": 10., "trade_close": 10.,
                              "has_trade_price": True, "volume": 1_000_000., "amount": 10_000_000.,
                              "board": "main", "industry": "bank", "signal_eligible": True,
                              "provider_preclose": 10.})
        status = frame[["stock", "date"]].assign(market_status="tradable", source="test_fixture")
        return FrozenInputs(frame, sessions, pd.Series(0.01, index=sessions), status, roster, {})

    def scores(inputs):
        return inputs[["stock", "date"]].assign(base_score=.75, rag_rank=.80, absolute_q50=.10)

    def load(entry, pinned, start, end):
        assert start == dates[0] and end == dates[-1]
        assert [row["session"] for row in pinned["sessions"]] == dates
        inputs = data(dates)
        return inputs, scores(inputs.frame), [provenance]

    monkeypatch.setattr(configured.d10_replay_tail, "load", load)
    monkeypatch.setattr(configured, "_market_path", lambda *args: None)
    monkeypatch.setattr(configured, "_engineering_inputs", lambda start, end: data(["2026-04-13"]))
    monkeypatch.setattr(configured, "_scores", lambda archive, fold, frame, days: scores(frame))
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    package_options = {}
    if bind_package:
        from my_strategy.model_registry import strategy_lifecycle
        from my_strategy.research_workbench import expert_lifecycle

        manifest = {"model_ref": MODEL, "source": "sealed-source"}
        package_id = configured.stable_hash(manifest)
        monkeypatch.setattr(strategy_lifecycle, "package", lambda identity: {"package_id": identity, "manifest": manifest})
        monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda identity: {"model_id": MODEL})
        package_options["package_id"] = package_id
    spec = configured.prepare(request(start="2026-04-13", end=dates[-1], initial_cash=100_000., **package_options))
    # Simulating a later coverage refresh must not invalidate an already pinned job.
    monkeypatch.setattr(configured.d10_replay_tail, "coverage", lambda archive: pytest.fail("worker re-read coverage"))
    if bind_package:
        monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda identity: pytest.fail("worker re-resolved a package replay"))
    report_path = configured.run("tail-fixture", **spec)
    report = configured.latent_api._read(report_path)
    assert report["continuity"] == "continuous"
    assert report["sessions"] == 4 and report["end"] == dates[-1]
    assert [row["kind"] for row in report["provenance"]] == ["archive", "historical"]
    assert len(report["folds"]) == 1 and report["folds"][0]["id"] == "continuous"
    folder = tmp_path / "tail-fixture" / "backtests" / "continuous" / "candidate"
    daily = pd.read_parquet(folder / "daily.parquet").set_index("date")
    orders = pd.read_parquet(folder / "orders.parquet")
    assert orders.iloc[0]["signal_date"] == "2026-04-13" and orders.iloc[0]["date"] == dates[0]
    assert daily.loc[dates, "market_value"].gt(0).all()
    assert daily.loc[dates, "cash"].lt(100_000.).all()
    assert not orders["signal_date"].eq(dates[-1]).any()
    assert report["folds"][0]["metrics"]["candidate"]["verification"]["next_session_verified"]
    if bind_package:
        assert report["package_id"] == package_id
        assert report["source"]["strategy_package"] == {
            "package_id": package_id, "manifest_sha256": package_id, "model_id": MODEL}
        monkeypatch.setattr(configured.latent_api, "RUNS", tmp_path)
        configured.write_json(report_path.parent.parent / "status.json", {"status": "completed"})
        assert configured.result("tail-fixture")[1]["package_id"] == package_id
        report["package_id"] = "b" * 64
        configured.write_json(report_path, report)
        with pytest.raises(ValueError, match="完整策略包"):
            configured.result("tail-fixture")


def test_alias_receipt_checked_only_at_submission(archive, monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle
    from my_strategy.model_registry import strategy_lifecycle

    package = "a" * 64
    live = {"package_id": package, "revision": 3}
    monkeypatch.setattr(strategy_lifecycle, "resolve", lambda name: live)
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda key: {"model_id": MODEL})
    monkeypatch.setattr(configured, "_package_source", lambda key, model: {"package_id": key, "model_id": model})
    params = request(package_id=package, selection="research_best", lifecycle_revision=3)
    prepared = configured.prepare(params)
    live["revision"] += 1
    with pytest.raises(configured.RouteError) as exc:
        configured.prepare(params)
    assert exc.value.status == 409
    assert configured._inputs(prepared["settings"])[1] == prepared["settings"]
    assert configured.prepare(request(package_id=package))["settings"]["package_id"] == package
    for invalid in ({"selection": "production"}, {"lifecycle_revision": 2},
                    {"selection": "production", "lifecycle_revision": True}):
        with pytest.raises(configured.RouteError):
            configured.prepare(request(package_id=package, **invalid))


def test_package_and_archive_must_match_at_submission(archive, monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle

    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda identity: {"model_id": "different"})
    with pytest.raises(configured.RouteError) as error:
        configured.prepare(request(package_id="a" * 64))
    assert error.value.code == "strategy_package_mismatch"
    with pytest.raises(configured.RouteError) as error:
        configured.prepare(request(package_id="invalid"))
    assert error.value.code == "invalid_strategy_package"


def test_submit_uses_the_rag_replay_worker_and_exposes_the_pinned_spec(archive, monkeypatch, tmp_path):
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    monkeypatch.setattr(expert_api, "_json_body", lambda handler, limit: request())
    monkeypatch.setattr(expert_api.latent_api, "_process_token", lambda pid: "worker")
    captured = []

    def submit(kind, spec, identity, as_of):
        assert spec == identity
        assert spec["source"]["policy_id"] == "D10"
        assert as_of == "2026-04-13"
        return expert_api._status({"job_id": "rag-job", "run_id": "rag-job", "kind": kind, "status": "queued",
                                   "spec": spec, "message": "", "created_at": "2026-12-08", "pid": 1,
                                   "process_token": "worker"})

    monkeypatch.setattr(expert_api, "_submit", submit)

    class Handler:
        def _json(self, status, payload):
            captured.append((status, payload))

    assert expert_api.handle_post(Handler(), configured.URL)
    status, result = captured[0]
    assert status == 202
    assert result["kind"] == "rag-replay"
    assert result["model_id"] == MODEL
    assert result["result_url"] == "/api/expert/backtest-runs/rag-job"


def test_report_download_refuses_unknown_or_modified_ledger(monkeypatch, tmp_path):
    root = tmp_path / "example"
    report = root / configured.REPORT
    ledger = root / "backtests/oos_1/candidate/daily.parquet"
    ledger.parent.mkdir(parents=True)
    ledger.write_bytes(b"fixture")
    digest = configured.expert_replay._sha(ledger)
    configured.write_json(report, {"kind": "configured_rag", "run_id": "example",
        "downloads": [{"fold": "oos_1", "arm": "candidate", "table": "daily", "sha256": digest}]})
    configured.write_json(root / "status.json", {"status": "completed"})
    monkeypatch.setattr(configured.latent_api, "_run_folder", lambda run_id: root)
    assert configured.download("example", "oos_1", "candidate", "daily") == ledger
    with pytest.raises(configured.RouteError):
        configured.download("example", "oos_1", "candidate", "../../status.json")
    ledger.write_bytes(b"altered")
    with pytest.raises(ValueError, match="摘要"):
        configured.download("example", "oos_1", "candidate", "daily")



@pytest.fixture
def historical_candidate(tmp_path, monkeypatch, request):
    confirmation = configured.confirmation
    days = pd.DatetimeIndex(getattr(request, "param", ["2026-11-23", "2026-11-24", "2026-11-25"]))
    stocks = ["000001.SZ", "000002.SZ"]
    keys = ["date", "stock"]
    market = pd.MultiIndex.from_product([days, stocks], names=keys).to_frame(index=False)
    market = market.assign(trade_open=10., trade_close=[10.] * (len(market) - 2) + [10.25, 9.95],
                           has_trade_price=True, volume=1_000_000., amount=10_000_000.,
                           board="main", industry="bank", signal_eligible=True, provider_preclose=10.)
    forecasts = market[keys].assign(knn_rank=[.8, .95] * len(days), multimodal_rank=[.8, .95] * len(days))
    benchmark = [100 * 1.001 ** index for index in range(len(days))]
    tables = {"market": market, "status": market[keys].assign(market_status="tradable", source="fixture"),
              "benchmark": pd.DataFrame({"date": days, "daily_return": .001,
                                         "open": benchmark, "close": benchmark}),
              "roster": pd.DataFrame({"stock": stocks, "delist_date": pd.NaT}),
              "baseline": forecasts, "selected": forecasts,
              "rag": market[keys].assign(rag_q50=[.02, -.02] * len(days),
                                         rag_latest_label_end=days[0] - pd.offsets.BDay())}
    root = tmp_path / "history"
    snapshot = root / "data_snapshots"
    snapshot.mkdir(parents=True)
    path = snapshot / "roster.parquet"
    tables["roster"].to_parquet(path)
    proof = {"scope": "main_star", "initial_cash": 100_000., "roster_sha256": "roster",
             "expense_model": {"commission": .0003, "stamp_tax": .0005, "slippage": .0005,
                               "min_commission": 5., "transfer_fee": .00001}}
    params = {"knn_weight_pct": 68, "rag_weight_pct": 0, "top_n": 1, "rebalance_days": 10,
              "max_weight": .15, "max_industry_weight": .15}
    record = {"run_id": "round", "selection_sha256": "freeze", "frozen_at": "2026-12-09",
              "selected": {"params": params | {"rag_weight_pct": 50}},
              "incumbent": {"params": params, "label": "68/32"}}
    date_text = days.strftime("%Y-%m-%d").tolist()
    report = confirmation._archive(
        root, root.name, record, date_text, tables,
        [{"historical_tape_sha256": {"roster": configured.expert_replay._sha(path)}}], proof, mode="historical_rehearsal",
    )
    meta = {"model_id": MODEL, "run_id": root.name, "policy_id": "full_rag", "scope_count": len(stocks), "sessions": len(days),
            "start": date_text[0], "end": date_text[-1], "label": "RAG · 全量融合", "report_url": "/rehearsal",
            "status": "candidate", "default_cost": "double", "replay_basis": "historical_training_replay",
            "folds": [{"id": "confirmation", "start": date_text[0], "end": date_text[-1], "sessions": len(days)}]}
    archive = production_backtest.Archive(root, meta, report, True)
    monkeypatch.setattr(production_backtest, "_pinned", lambda model_id, registry: archive)
    monkeypatch.setattr(confirmation, "load_historical_tape", lambda run_id: (tables, report))
    monkeypatch.setattr(configured.full_tail, "market_end", lambda: date_text[-1])
    monkeypatch.setattr(configured.full_tail, "trading_sessions", lambda: pd.bdate_range("2026-11-01", "2026-12-31"))
    monkeypatch.setattr(paths, "ARTIFACT_RUNS_ROOT", tmp_path)
    return archive


CALENDAR_DATES = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25",
                  "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"]


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES], indirect=True)
@pytest.mark.parametrize("rotating", ["candidate", "incumbent"])
def test_configured_rotation_keeps_each_account_schedule_and_market_targets(historical_candidate, rotating, monkeypatch):
    from my_strategy.research_workbench import market_context

    archive = historical_candidate
    model = archive.report[rotating]
    model.update(rotation={"rotation_batches": 4, "locked_band": .02}, rotation_expert={"sha256": "a" * 64})
    model["params"] = {**model["params"], "top_n": 8, "rebalance_days": 20, "rag_weight_pct": 5}
    model["portfolio"] = {"top_n": 8, "rebalance_days": 20, "max_weight": .15, "max_industry_weight": .15,
                          "max_board_weight": .5, "cash_buffer": 0., "participation": .02,
                          "selection_mode": "cross_sectional_rank", "min_score": None}
    tables = configured.full_tail.base_tape(archive)
    market = tables["market"]
    # At the second rotation an equal-weight top-up would buy another lot.
    market.loc[market.date.eq(pd.Timestamp(CALENDAR_DATES[5])) & market.stock.eq("000002.SZ"), "trade_close"] = 9.4
    root = archive.folder.parent
    monkeypatch.setattr(configured.latent_api, "RUNS", root)
    config = configured.configuration(MODEL)
    if rotating == "candidate":
        assert config["portfolio"] == model["portfolio"]
    body = configured.prepare(config["defaults"] | {"model_id": MODEL, "symbols": ["000002.SZ"], "initial_cash": 101000.})
    run = "rotation-replay"
    configured.run(run, **body)
    configured.write_json(root / run / "status.json", {"status": "completed"})
    day = CALENDAR_DATES[5]
    for arm in ("candidate", "watchlist", "baseline"):
        active = arm == "baseline" if rotating == "incumbent" else arm != "baseline"
        query = f"run={run}&account={arm}&table=targets&date="
        signal = market_context.strategy(query + day)
        assert signal["context"]["last_rebalance"] == (day if active else CALENDAR_DATES[0])
        assert bool(signal["rows"]) == active
        assert not market_context.strategy(query + CALENDAR_DATES[6])["rows"]
        if active:
            first = market_context.strategy(query + CALENDAR_DATES[0])
            assert next(r["target_weight"] for r in first["rows"] if r["stock"] == "000002.SZ") == .125
            orders = pd.read_parquet(root / run / f"backtests/confirmation/{arm}/orders.parquet")
            assert orders.loc[orders.signal_date.eq(day) & orders.stock.eq("000002.SZ")].empty
            assert next(r["target_weight"] for r in signal["rows"] if r["stock"] == "000002.SZ") < .125


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES], indirect=True)
@pytest.mark.parametrize(("start", "end", "actual_start", "actual_end"), [
    ("2026-11-22", "2026-12-01", "2026-11-23", "2026-12-01"),
    ("2026-11-20", "2026-11-29", "2026-11-20", "2026-11-27"),
    ("2026-11-22", "2026-11-29", "2026-11-23", "2026-11-27"),
])
def test_full_rag_civil_dates_keep_request_and_execute_only_covered_sessions(
        historical_candidate, start, end, actual_start, actual_end, monkeypatch):
    body = configured.prepare(request(start=start, end=end, initial_cash=100_000.))
    # Once queued, a refresh of the live calendar or coverage cannot rewrite its window.
    monkeypatch.setattr(configured.full_tail, "trading_sessions", lambda: pytest.fail("worker re-read calendar"))
    monkeypatch.setattr(configured.full_tail, "coverage", lambda archive: pytest.fail("worker re-read coverage"))
    result = configured.latent_api._read(configured.run("civil-dates", **body))
    assert result["requested_start"] == result["settings"]["start"] == start
    assert result["requested_end"] == result["settings"]["end"] == end
    assert (result["start"], result["end"]) == (actual_start, actual_end)
    daily = pd.read_parquet(historical_candidate.folder.parent / "civil-dates/backtests/confirmation/candidate/daily.parquet")
    assert daily["date"].tolist() == pd.bdate_range(actual_start, actual_end).strftime("%Y-%m-%d").tolist()
    assert result["folds"][0]["metrics"]["candidate"]["verification"]["next_session_verified"]


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES], indirect=True)
@pytest.mark.parametrize(("start", "end", "code"), [
    ("2026-11-21", "2026-11-22", "rag_backtest_empty"),
    ("2026-11-22", "2026-11-23", "rag_backtest_short_fold"),
    ("2026-11-19", "2026-11-29", "rag_backtest_coverage"),
    ("2026-11-22", "2026-12-02", "rag_backtest_coverage"),
    ("2026-11-29", "2026-11-22", "rag_backtest_coverage"),
])
def test_full_rag_civil_dates_still_reject_empty_short_reversed_or_uncovered_ranges(
        historical_candidate, start, end, code):
    with pytest.raises(configured.RouteError) as error:
        configured.prepare(request(start=start, end=end))
    assert error.value.code == code


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES], indirect=True)
@pytest.mark.parametrize("missing", ["2026-11-23", "2026-11-24"])
def test_full_rag_does_not_treat_an_unverified_open_day_as_a_closed_boundary(historical_candidate, missing):
    historical_candidate.report["dates"].remove(missing)
    with pytest.raises(configured.RouteError, match=missing) as error:
        configured.prepare(request(start="2026-11-22", end="2026-11-29"))
    assert error.value.code == "rag_backtest_coverage"


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES[1:6]], indirect=True)
def test_full_rag_closed_end_before_the_first_tail_session_uses_only_archived_inputs(
        historical_candidate, monkeypatch):
    tail = configured.full_tail
    monkeypatch.setattr(tail, "coverage", lambda archive: {"end": "2026-11-30", "dates": ["2026-11-30"]})
    monkeypatch.setattr(tail, "pin", lambda *args: pytest.fail("no tail session falls inside this request"))
    body = configured.prepare(request(start="2026-11-23", end="2026-11-29", initial_cash=100_000.))
    assert body["source"]["full_tail"] == []
    monkeypatch.setattr(tail, "coverage", lambda archive: pytest.fail("worker re-read coverage"))
    monkeypatch.setattr(tail, "trading_sessions", lambda: pytest.fail("worker re-read calendar"))
    result = configured.latent_api._read(configured.run("closed-before-tail", **body))
    assert result["requested_end"] == "2026-11-29" and result["end"] == "2026-11-27"
    assert all(part["kind"] != tail.KIND for part in result["segments"])


@pytest.mark.parametrize("cost", ["normal", "double"])
def test_full_rag_historical_defaults_replay_original_cash_and_next_open(historical_candidate, cost):
    config = configured.configuration(MODEL)
    assert config["runnable"] and config["defaults"]["cost"] == "double"
    assert config["portfolio"]["top_n"] == 1 and len(config["symbols"]) == 2
    assert config["dates"] == historical_candidate.report["dates"]
    options = config["defaults"] | {"model_id": MODEL, "cost": cost}
    body = configured.prepare(options)
    path = configured.run(f"configured-{cost}", **body)
    result = configured.latent_api._read(path)
    assert result["status"] == "candidate" and result["replay_basis"] == "historical_training_replay"
    expected = historical_candidate.report["selected"][cost]["total_return"]
    assert result["metrics"]["candidate"]["net_return"] == pytest.approx(expected)
    assert result["metrics"]["candidate"]["net_return"] > result["metrics"]["baseline"]["net_return"]
    assert result["folds"][0]["metrics"]["candidate"]["verification"]["next_session_verified"]
    assert len(result["downloads"]) == 8


def test_full_rag_custom_dates_and_watchlist_stay_inside_the_verified_stock_pool(historical_candidate):
    config = configured.configuration(MODEL)
    settings = config["defaults"] | {"model_id": MODEL}
    with pytest.raises(configured.RouteError, match="可配置的日期"):
        configured.prepare(settings | {"end": "2026-11-26"})
    with pytest.raises(configured.RouteError, match="至少需要两个交易日"):
        configured.prepare(settings | {"start": config["end"]})
    with pytest.raises(configured.RouteError, match="冻结股票池"):
        configured.prepare(settings | {"symbols": ["002436.SZ"]})
    body = configured.prepare(settings | {"start": config["dates"][1], "symbols": ["000001.SZ"],
                                         "initial_cash": 200_000., "commission_bps": 4.})
    result = configured.latent_api._read(configured.run("configured-custom", **body))
    assert result["start"] == config["dates"][1] and result["sessions"] == 2
    assert "watchlist" in result["metrics"]
    assert result["folds"][0]["metrics"]["watchlist"]["verification"]["cash_verified"]


def test_full_rag_exposes_verified_segments_and_clips_configured_results(historical_candidate):
    days = historical_candidate.report["dates"]
    segments = [
        {"kind": "archived_oof", "start": days[0], "end": days[0], "sessions": 1},
        {"kind": "reconstructed_history", "start": days[1], "end": days[2], "sessions": 2},
    ]
    historical_candidate.report["segments"] = segments
    config = configured.configuration(MODEL)
    assert config["coverage"]["provenance"] == segments
    body = configured.prepare(config["defaults"] | {"model_id": MODEL, "end": days[1]})
    result = configured.latent_api._read(configured.run("configured-segments", **body))
    assert result["segments"] == [
        segments[0], {"kind": "reconstructed_history", "start": days[1], "end": days[1], "sessions": 1},
    ]

def test_full_rag_extension_uses_immutable_tape_and_continues_account(historical_candidate, monkeypatch):
    archive = historical_candidate
    tail = configured.full_tail
    dates = pd.DatetimeIndex([*archive.report["dates"], "2026-11-26", "2026-11-27", "2026-11-30"])
    monkeypatch.setattr(tail, "trading_sessions", lambda: dates)
    monkeypatch.setattr(tail, "market_end", lambda: "2026-11-30")
    monkeypatch.setattr(tail.latent_api, "RUNS", archive.folder.parent)
    from my_strategy.research_workbench import expert_full_rag_panel as panel
    monkeypatch.setattr(tail.confirmation, "_round", lambda run_id: {"selected": {"source_run_id": "source"}})
    monkeypatch.setattr(panel, "source_scope", lambda _: (None, None, None, {"end": "2026-11-25"}))
    monkeypatch.setattr(tail, "_archived_tape", lambda *_: pytest.fail("post-fold dates must use forecast inputs"))
    base = tail.base_tape(archive)
    forecast_calls = []

    def forecast(record, sessions):
        forecast_calls.append(sessions[0].date().isoformat())
        cut = dates.get_loc(sessions[0])
        proof = {key: archive.report[key] for key in
                 ("scope", "scope_count", "roster_sha256", "initial_cash", "expense_model")}
        suffix = {"roster": base["roster"]}
        for name in ("market", "status", "rag", "selected", "baseline"):
            frame = base[name].loc[base[name]["date"] == dates[1]].copy()
            suffix[name] = pd.concat([frame.assign(date=day) for day in sessions], ignore_index=True)
        closes = [100 * 1.001 ** index for index in range(cut, cut + len(sessions))]
        suffix["benchmark"] = pd.DataFrame({"date": sessions, "close": closes, "open": closes, "daily_return": .001})
        proof["experts"] = {"selected": {"daily_input_coverage": {
            day.date().isoformat(): {"missing_raw_or_status": []} for day in sessions
        }}}
        return suffix, proof

    monkeypatch.setattr(tail.confirmation, "_read_tape", forecast)
    before = configured.configuration(MODEL)
    assert before["coverage"]["next_session"] == "2026-11-26"
    old = before["defaults"] | {"model_id": MODEL}
    assert tail.extend(archive, "2026-11-27")["added"] == 2
    assert tail.extend(archive, "2026-11-27")["added"] == 0
    config = configured.configuration(MODEL)
    assert config["defaults"]["end"] == config["end"] == "2026-11-27"
    assert config["coverage"]["archive_end"] == "2026-11-25"
    assert config["coverage"]["next_session"] == "2026-11-30"
    assert config["coverage"]["market_end"] == "2026-11-30"
    assert config["coverage"]["provenance"][-1]["kind"] == tail.KIND
    pinned = configured.prepare(old | {"end": "2026-11-27"})
    assert tail.extend(archive, "2026-11-30")["added"] == 1
    assert forecast_calls == ["2026-11-26", "2026-11-30"]
    assert len(pinned["source"]["full_tail"]) == 1

    weekend = configured.prepare(old | {"end": "2026-11-29"})
    assert weekend["source"]["full_tail"] == pinned["source"]["full_tail"]
    closed_end = configured.latent_api._read(configured.run("closed-tail-end", **weekend))
    assert closed_end["requested_end"] == "2026-11-29" and closed_end["end"] == "2026-11-27"
    assert closed_end["sessions"] == 5

    outcome = configured.latent_api._read(configured.run("extended", **pinned))
    assert outcome["sessions"] == 5 and outcome["end"] == "2026-11-27"
    assert outcome["segments"][-1]["sessions"] == 2
    daily = pd.read_parquet(archive.folder.parent / "extended/backtests/confirmation/candidate/daily.parquet")
    assert daily.loc[daily["date"] > "2026-11-25", "market_value"].gt(0).all()
    assert outcome["folds"][0]["metrics"]["candidate"]["verification"]["next_session_verified"]
    sealed = configured.latent_api._read(configured.run("sealed", **configured.prepare(old)))
    assert sealed["metrics"]["candidate"]["net_return"] == pytest.approx(archive.report["selected"]["double"]["total_return"])
    with pytest.raises(configured.RouteError, match="至少需要两个交易日"):
        configured.prepare(old | {"start": "2026-11-28", "end": "2026-11-30"})

    first = pinned["source"]["full_tail"][0]["run_id"]
    (archive.folder.parent / first / "data_snapshots" / "rag.parquet").write_bytes(b"modified")
    fallback = configured.configuration(MODEL)
    assert fallback["end"] == before["end"]
    assert "未通过校验" in fallback["coverage"]["reason"]
    with pytest.raises(ValueError, match="摘要"):
        configured.run("invalid", **pinned)

def test_saved_results_are_only_completed_and_model_matched(monkeypatch, tmp_path):
    monkeypatch.setattr(configured.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(configured.latent_api, "_run_folder", lambda rid: tmp_path / rid)
    for rid, model, state in (("001", MODEL, "completed"), ("002", "other", "completed"), ("003",MODEL,"running")):
        root=tmp_path/rid
        configured.write_json(root/"status.json", {"status":state})
        configured.write_json(root/configured.REPORT, {
            "kind":"configured_rag","run_id":rid,"model_id":model,"settings":{"end":"2026-12-11"},
            "report_url":f"/reports/{rid}","start":"2025-03-03","end":"2026-12-11","cost":"double","sessions":435,
        })
    found=configured._recent_results(MODEL)
    assert [item["run_id"] for item in found]==["001"]
    assert found[0]["settings"]["end"]=="2026-12-11"


@pytest.mark.parametrize("historical_candidate", [CALENDAR_DATES], indirect=True)
def test_rotation_configured_accounts_verified_and_archived(historical_candidate, tmp_path, monkeypatch):
    from my_strategy.research_workbench import production_backtest_visuals as views, market_context

    config = configured.configuration(MODEL)
    assert config["rebalance"]["available"]
    options = config["defaults"] | {"model_id": MODEL, "symbols": ["000002.SZ"],
                                    "rebalance": {"mode": "hybrid", "period": 3, "compare": True, "stress": True}}
    job = configured.prepare(options)
    assert configured.prepare(job["settings"]) == job
    path = configured.run("hybrid-test", **job)
    monkeypatch.setattr(configured.latent_api, "_run_folder", lambda rid: tmp_path / rid)
    configured.write_json(path.parents[1]/"status.json", {"status": "completed"})
    run = views.open_run("hybrid-test")
    data = run.report["rotation_analysis"]
    assert {s["id"] for s in run.report["performance"]["series"]} == {
        "candidate", "fixed", "flexible", "watchlist", "baseline", "benchmark"}
    assert len(data["accounts"]) == 7
    for group in run.folds[0]["metrics"].values():
        assert all(group["verification"].values())
    assert configured.download("hybrid-test", "confirmation", "fixed_normal", "daily").is_file()
    query = "mode=archive&run=hybrid-test&account=watchlist&date=" + config["start"]
    rows = market_context.strategy(query + "&table=candidates")["rows"]
    assert len(rows) == 1 and rows[0]["rank"] == 2
    assert market_context.strategy(query + "&table=targets")["rows"][0]["stock"] == "000002.SZ"
    run.report["settings"]["rebalance"]["period"] = 1
    configured.write_json(path, run.report)
    with pytest.raises(ValueError, match="调仓参数"):
        configured.result("hybrid-test")


@pytest.mark.parametrize("rebalance", [None, {"mode": "bad"}, {"mode": "fixed", "period": True},
                          {"mode": "hybrid", "period": 0}, {"mode": "flexible", "compare": 1},
                          {"mode": "hybrid", "policy": {"weak_days": 1}},
                          {"mode": "hybrid", "policy": {"weak_score": .2}},
                          {"mode": "follow", "version": "stale"}])
def test_reject_invalid_configured_rotation(historical_candidate, rebalance):
    with pytest.raises(configured.RouteError):
        configured.prepare(configured.configuration(MODEL)["defaults"] | {"model_id": MODEL, "rebalance": rebalance})


def test_rotation_follows_only_at_submission(historical_candidate, monkeypatch):
    from my_strategy.research_workbench import rotation_control

    policy = {"version": "frozen", "period": 12, "policy": {"limit": 1}}
    monkeypatch.setattr(rotation_control, "effective_policy", lambda *_: policy)
    body = configured.configuration(MODEL)["defaults"] | {"model_id": MODEL, "rebalance": {"mode": "follow"}}
    job = configured.prepare(body)
    assert job["settings"]["rebalance"]["applied"] == "hybrid"
    monkeypatch.setattr(rotation_control, "effective_policy", lambda *_: {})
    result = configured.latent_api._read(configured.run("follow", **job))
    assert result["settings"]["rebalance"]["version"] == "frozen"
    assert result["settings"]["rebalance"]["policy"]["limit"] == 1
    assert configured.prepare(body)["settings"]["rebalance"]["applied"] == "fixed"
