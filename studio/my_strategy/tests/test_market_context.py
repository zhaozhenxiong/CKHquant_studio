"""Market identity, date isolation and absence semantics across replay types."""

from types import SimpleNamespace

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_api, latent_api, market_context as market, market_quotes


def test_stale_market_offers_pinned_close_but_keeps_live_signals_empty(monkeypatch):
    day = "2026-12-25"
    source = object()
    current = dict(close={"as_of":day}, close_run="published", quote_revision="signed", historical=False)
    monkeypatch.setattr(market, "_open", lambda options: (source, current))
    stale = dict(date=day, revision="signed", status="stale")
    live, meta, _ = market._live_source(dict(mode="latest"), stale)
    assert live is None and meta["verified_archive"] == {"run":"published", "date":day}
    assert market._live_source(dict(mode="archive", close_run="published"), stale)[0] is source


def test_tail_market_only_uses_signed_adjusted_prices(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_tail_replay, full_rag_replay_tail as tail

    day = "2026-12-15"
    folder = tmp_path / "data_snapshots"
    folder.mkdir()
    root = tmp_path / "tail"
    adjusted = root / "versions" / "signed" / "verified_tail_hfq.parquet"
    adjusted.parent.mkdir(parents=True)
    monkeypatch.setattr(expert_tail_replay, "TAIL_HFQ", root / adjusted.name)
    pd.DataFrame([dict(stock="000001.SZ", date=day, open=19., high=21., low=18., close=20.)]).to_parquet(adjusted)
    pd.DataFrame([dict(stock="000001.SZ", date=day, trade_close=10., amount=20., industry="J66", has_trade_price=True),
                  dict(stock="000002.SZ", date=day, trade_close=11., amount=25., industry="J66", has_trade_price=True)]
                 ).to_parquet(folder / "market.parquet")
    pd.DataFrame([dict(date=day, close=4000.)]).to_parquet(folder / "benchmark.parquet")
    ref = {"path": str(adjusted), "sha256": market.expert_replay._sha(adjusted)}
    report = {"dates": [day], "sources": {"input_revision": {"hfq": ref}}}
    monkeypatch.setattr(tail, "_manifest", lambda *a: (tmp_path, report))
    frame, benchmark = market._frozen_tail(None, [{}], {day})
    assert frame["close"].iloc[0] == 20. and pd.isna(frame["close"].iloc[1])
    assert benchmark.iloc[0] == 4000.
    adjusted.write_bytes(b"changed")
    with pytest.raises(ValueError, match="复权"):
        market._frozen_tail(None, [{}], {day})


DAYS = ["2026-12-09", "2026-12-10", "2026-12-11"]


class Source:
    run_id = "sealed-run"
    model_id = "a" * 16
    package_id = "b" * 64
    cost = "double"
    source_type = "run"
    accounts = ("candidate", "baseline")
    folds = ({"id": "confirmation", "start": DAYS[0], "end": DAYS[-1], "sessions": 3},)
    report = {"package_id": package_id, "label": "RAG test"}

    def read(self, account, table):
        assert account in self.accounts
        common = {"date": DAYS, "run_id": [self.run_id] * 3, "fold": ["confirmation"] * 3}
        return pd.DataFrame(common | {
            "daily": {"equity": [1000, 1002, 1003], "cash": [500, 500, 500], "market_value": [500, 502, 503]},
            "positions": {"stock": ["600001.SH"] * 3, "shares": [100] * 3, "market_value": [500, 502, 503],
                          "position_state": ["active", "active", "stranded_delisted"]},
            "orders": {"stock": ["600001.SH"] * 3, "signal_date": DAYS, "filled_shares": [100] * 3},
            "trades": {"symbol": ["600001.SH"] * 3, "signal_date": DAYS, "shares": [100] * 3},
        }[table])

    def downloads(self, account):
        return {"daily": "/sealed/download"}


@pytest.fixture
def source(monkeypatch):
    value = Source()
    monkeypatch.setattr(market, "_open", lambda options: (value, {"lifecycle_revision": 2}))
    monkeypatch.setattr(market, "_catalog", lambda *args: {"tables": ["decision_candidates"], "revision": "frozen"})
    monkeypatch.setattr(market, "_decision", lambda *_args: None)
    monkeypatch.setattr(market_quotes, "snapshot", lambda day=None: {
        "status": "available", "date": day or DAYS[-1], "dates": DAYS, "revision": "new-market",
        "summary": {"advance_count": 100}, "industries": [],
    })
    return value


@pytest.mark.parametrize("query", ["mode=other", "selection=other", "cost=free", "date=2026-02-30",
                                   "run=../escape", "model_id=old", "account=ghost", "date=x&date=y", "page=0"])
def test_invalid_input_rejected(query):
    with pytest.raises(latent_api.RouteError) as error:
        market.context(query)
    assert error.value.status == 400


@pytest.mark.parametrize("state", ["active", "pending", "paused", "blocked", "rolled_back"])
def test_direct_market_uses_live_production_for_both_reads_but_preserves_pins(source, monkeypatch, state):
    from my_strategy.research_workbench import direct_release

    direct = {"enabled": True, "state": state, "active_package_id": source.package_id}
    if state == "rolled_back":
        direct.update(state="active", reason="已回滚，当前沿用恢复版本。", package_id=source.package_id)
    monkeypatch.setattr(direct_release, "context", lambda: direct)
    monkeypatch.setattr(market, "_open", lambda opts: (
        source, {"selection": opts["selection"], "lifecycle_revision": 2}))
    for params, expected in (("", "production"), ("&close_run=original", "research_best"),
                             ("&run=original", "research_best"), ("&model_id=" + "b" * 16, "research_best"),
                             ("&package_id=" + "a" * 64, "research_best")):
        query = "mode=latest&selection=research_best" + params
        result = market.context(query)
        assert result["selection"] == expected and result["direct"] == direct
        assert result["strategy"]["selection"] == market.strategy(query)["context"]["selection"] == expected
        assert result["strategy"]["date"] == DAYS[-1] and result["strategy"]["package_id"] == source.package_id


def test_latest_quotes_and_fixed_strategy_have_independent_dates(source, monkeypatch):
    # The market snapshot has advanced while this strategy account has not.
    original = market_quotes.snapshot
    monkeypatch.setattr(market_quotes, "snapshot", lambda day=None: {
        **original(day), "date": day or "2026-12-14", "dates": [*DAYS, "2026-12-14"]})
    result = market.context("mode=latest&run=sealed-run&date=2026-12-14")
    assert result["date"] == "2026-12-14"
    assert result["market"]["date"] == "2026-12-14"
    assert result["strategy"]["date"] == DAYS[-1]
    assert result["strategy"]["run_id"] == source.run_id
    assert result["strategy"]["cost"] == "double"
    assert result["warnings"]


def test_missing_market_day_is_a_user_error_not_server_error(source):
    with pytest.raises(latent_api.RouteError) as error:
        market.context("mode=latest&date=2026-12-12")
    assert error.value.status == 422


def test_archive_date_cannot_escape_ledger(source):
    with pytest.raises(latent_api.RouteError) as error:
        market.context("run=sealed-run&date=2026-12-14")
    assert error.value.status == 422


def test_no_strategy_still_exposes_quotes(source, monkeypatch):
    monkeypatch.setattr(market, "_open", lambda options: (None, {"label": "pending model"}))
    result = market.context()
    assert result["market"]["summary"]["advance_count"] == 100
    assert result["strategy"]["status"] == "unavailable"


def test_missing_candidates_are_not_reconstructed_from_orders(source):
    result = market.strategy("table=candidates&date=2026-12-11")
    assert result["status"] == "unavailable"
    assert result["rows"] == [] and result["pagination"]["total"] == 0
    assert market.strategy("table=orders&date=2026-12-11")["pagination"]["total"] == 1


def test_legacy_decision_schema_without_run_id_requires_bound_hash(tmp_path, monkeypatch):
    file = tmp_path / "decision_sessions.parquet"
    pd.DataFrame({"signal_date": [DAYS[0]], "finite_score_rows": [10], "selected_targets": [1]}).to_parquet(file)
    digest = market.expert_replay._sha(file)
    selected = {"downloads": {"decision_sessions": "sealed-file"}, "ledger_run_id": "legacy-ledger"}
    report = {"source": {"cost": "normal"}, "terminal_evidence": {"decision_sessions": digest}}
    value = market.LegacySource("legacy-run", "normal", report, tmp_path, ("full_pool",), selected, "full_pool")
    monkeypatch.setattr(market.legacy, "ledger_file", lambda *_args: file)
    assert market._decision(value, "full_pool", "decision_sessions")["date"].tolist() == [DAYS[0]]
    report["terminal_evidence"].clear()
    assert market._decision(value, "full_pool", "decision_sessions") is None
    pd.DataFrame({"signal_date": [DAYS[0]], "run_id": ["wrong-account"]}).to_parquet(file)
    with pytest.raises(ValueError, match="身份"):
        market._decision(value, "full_pool", "decision_sessions")


def test_non_rebalance_keeps_actual_daily_scores_without_creating_targets(source, monkeypatch):
    parts = pd.DataFrame({"date": [DAYS[-1]] * 3, "stock": ["600001.SH", "600002.SH", "600003.SH"],
                          "score": [.8, .9, None], "signal_eligible": [True, False, True], "knn_rank": [.7, .9, None]})
    monkeypatch.setattr(market, "_decision", lambda _s, _a, table, day: parts.loc[parts.date.eq(day)]
                        if table == "score_components" else pd.DataFrame(columns=["date", "stock", "target_weight"]))
    result = market.strategy("table=candidates&date=2026-12-11")
    assert result["basis"] == "scores_only"
    assert [row["stock"] for row in result["rows"]] == ["600001.SH"]
    assert result["rows"][0]["rank"] == 1 and result["rows"][0]["comparison_reason"] == "前日账本缺失"
    targets = market.strategy("table=targets&date=2026-12-11")
    assert targets["status"] == "available" and targets["rows"] == []


def test_internal_pool_check_preserves_public_pagination(source, monkeypatch):
    size = market._PAGE_SIZE + 1
    parts = pd.DataFrame({"date": [DAYS[-1]] * size, "stock": [f"{600000 + i}.SH" for i in range(size)],
                          "score": [.7] * size, "signal_eligible": [True] * size})
    monkeypatch.setattr(market, "_decision", lambda _s, _a, table, day:
                        parts.loc[parts.date.eq(day)] if table == "score_components" else None)
    query = "table=candidates&date=2026-12-11"
    first = market.strategy(query)
    second = market.strategy(query + "&page=2")
    assert first["pagination"]["pages"] == 2 and len(second["rows"]) == 1
    full = market.strategy(query, all_rows=True)
    assert full["rows"] == first["rows"] + second["rows"]
    with pytest.raises(latent_api.RouteError):
        market.strategy(query + "&all_rows=true")


def test_candidate_contributions_join_by_signal_day_and_symbol(source, monkeypatch):
    selected = pd.DataFrame({"date": [DAYS[-1]], "stock": ["600001.SH"], "score": [.8], "target_weight": [.1]})
    parts = selected[["date", "stock"]].assign(knn_rank=.7, rag_rank=.9, fallback_reason="")
    monkeypatch.setattr(market, "_decision", lambda _s, _a, table, day: parts.loc[parts.date.eq(day)]
                        if table == "score_components" else selected.loc[selected.date.eq(day)])
    result = market.strategy("table=candidates&date=2026-12-11")
    assert result["rows"][0]["knn_rank"] == .7
    assert result["rows"][0]["rag_rank"] == .9
    assert result["rows"][0]["rank"] is None


def test_decision_shortlist_never_defines_daily_rank(source, monkeypatch):
    shortlist = pd.DataFrame([dict(date=DAYS[-1], stock="600001.SH", industry="A01", score=.4,
                                   qualified=True, score_rank=1, target_weight=.3)])
    parts = pd.DataFrame([dict(date=DAYS[-1], stock="600001.SH", industry="A01", score=.4, signal_eligible=True),
                          dict(date=DAYS[-1], stock="600002.SH", industry="A02", score=.9, signal_eligible=True)])
    tables = {"decision_candidates": shortlist, "score_components": parts}
    monkeypatch.setattr(market, "_decision", lambda _s, _a, table, day: tables.get(table) if day == DAYS[-1] else None)
    detail = market.strategy("table=candidates&industry=A01")
    assert detail["basis"] == "scores_only" and detail["rows"][0]["rank"] == 2
    assert market.strategy("table=targets")["rows"][0]["target_weight"] == .3
    del tables["score_components"]
    limited = market.strategy("table=candidates")
    assert limited["basis"] == "shortlist_only" and limited["rows"][0]["rank"] is None
    assert "全池" in limited["rows"][0]["comparison_reason"]


def test_invalid_account_or_fold_never_silently_falls_back(source):
    for query in ("account=watchlist", "fold=oos_1"):
        with pytest.raises(latent_api.RouteError) as error:
            market.context(query)
        assert error.value.status == 404


def test_future_strategy_day_is_empty_and_stranded_positions_preserved(source):
    result = market.strategy("table=positions&date=2026-12-14")
    assert result["status"] == "unavailable" and result["rows"] == []
    old = market.strategy("table=positions&date=2026-12-11")
    assert old["rows"][0]["position_state"] == "stranded_delisted"


def test_missing_industry_membership_never_returns_unfiltered_candidates(source):
    result = market.strategy("table=positions&date=2026-12-11&industry=I65")
    assert result["status"] == "unavailable" and not result["rows"]


def test_alias_revision_invalidates_context_without_changing_quotes(source, monkeypatch):
    first = market.context()
    monkeypatch.setattr(market, "_open", lambda options: (source, {"lifecycle_revision": 3}))
    second = market.context()
    assert first["market"] == second["market"]
    assert first["context_revision"] != second["context_revision"]


def test_explicit_run_rejects_model_cost_or_package_mismatch(tmp_path, monkeypatch):
    value = Source()
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/production_rag_replay.json").write_text("{}")
    monkeypatch.setattr(latent_api, "_run_folder", lambda run: tmp_path)
    monkeypatch.setattr(market.visuals, "open_run", lambda run: value)
    for query in ("cost=normal", f"model_id={'c' * 16}", f"package_id={'c' * 64}"):
        with pytest.raises(latent_api.RouteError) as error:
            market._open(market._options("run=sealed-run&" + query))
        assert error.value.status == 409


def test_new_rag_replay_catalog_and_pagination(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_api, "RUNS", tmp_path)
    jobs = [{"kind": "rag-replay", "status": "completed", "run_id": "rag-new", "created_at": "2026-12-12T18:00:00"}]
    monkeypatch.setattr(expert_api, "_jobs", lambda: jobs)
    monkeypatch.setattr(expert_api, "_status", lambda job: job)
    monkeypatch.setattr(market.production_backtest_run, "result", lambda run: (tmp_path, {
        "start": DAYS[0], "end": DAYS[-1], "requested_start": DAYS[0], "requested_end": DAYS[-1],
        "cost": "double", "model_id": "a" * 16, "package_id": "b" * 64,
    }))
    result = expert_api._market_runs({"page_size": "1"})
    assert result["runs"][0]["kind"] == "rag-replay"
    assert result["runs"][0]["actual_end"] == DAYS[-1]
    assert result["pagination"] == {"page": 1, "pages": 1, "total": 1, "page_size": 1}


class Handler:
    def _json(self, status, payload):
        self.status, self.payload = status, payload


def test_context_route_and_catalog_reject_duplicate_filters(source):
    handler = Handler()
    assert expert_api.handle_get(handler, "/api/expert/market/context", "mode=latest")
    assert handler.status == 200 and handler.payload["strategy"]["model_id"] == source.model_id
    assert expert_api.handle_get(handler, "/api/expert/market-runs", "page=1&page=2")
    assert handler.status == 400


def test_rag_run_links_back_to_rag_route(source):
    result = market.context("selection=research_best")
    assert "rag_run=sealed-run" in result["strategy"]["backtest_url"]
    assert result["strategy"]["lifecycle_status"] == "research_candidate"


def test_legacy_package_id_is_verified_against_native_strategy(tmp_path, monkeypatch):
    from my_strategy.research_workbench import expert_lifecycle

    report = {"source": {"cost": "normal", "model_version": "native-v1", "selection_policy": {"top_n": 5}},
              "accounts": {"full_pool": {}}}
    monkeypatch.setattr(market.activity, "_authorized", lambda *_: (tmp_path, report, {}))
    monkeypatch.setattr(expert_lifecycle, "resolve_package_backtest", lambda _: {
        "kind": "expert", "model_version": "native-v1", "portfolio": {"top_n": 8}})
    with pytest.raises(latent_api.RouteError) as error:
        market._open_legacy("legacy", {"package_id": "b" * 64})
    assert error.value.status == 409


def test_explicit_update_prepares_both_cost_score_views_without_get_writes(monkeypatch):
    from my_strategy.research_workbench import full_rag_replay_tail, market_decisions

    calls = []
    monkeypatch.setattr(market.production_backtest, "current_model", lambda **_: {
        "kind": "archived_rag", "model_id": "a" * 16, "default_cost": "double"})
    monkeypatch.setattr(market, "prepare_frozen", lambda **_: {"revision": "frozen"})
    monkeypatch.setattr(market.production_backtest, "_pinned", lambda *_: object())
    monkeypatch.setattr(full_rag_replay_tail, "supported", lambda _: True)
    monkeypatch.setattr(market.visuals, "open_archive", lambda _, cost: SimpleNamespace(cost=cost))
    monkeypatch.setattr(market_decisions, "materialize_components", lambda source: calls.append(source.cost) or source.cost)
    result = market.refresh_selected_frozen()
    assert calls == ["normal", "double"]
    assert set(result["selections"]) == {"research_best", "production"}
    assert result["selections"]["research_best"]["score_views"][1]["cost"] == "double"


def test_market_presentation_failure_does_not_invalidate_completed_cash_run(tmp_path, monkeypatch):
    import json

    (tmp_path / "status.json").write_text('{"status":"completed"}', encoding="utf-8")
    monkeypatch.setattr(market.latent_api, "_run_folder", lambda _: tmp_path)
    def unavailable(**_):
        raise ValueError("missing historical industry data")
    monkeypatch.setattr(market, "prepare_frozen", unavailable)
    result = market.prepare_run_view("sealed-run", "double")
    assert result["status"] == "failed" and result["recoverable"] is True
    assert json.loads((tmp_path / "status.json").read_text())["status"] == "completed"
    assert json.loads((tmp_path / "market-view-status.json").read_text())["status"] == "failed"


def test_production_legacy_is_resolved_beyond_catalog_first_page(monkeypatch):
    model = {"kind": "expert", "model_version": "native", "portfolio": {"top_n": 5}}
    calls = []
    def catalog(options):
        page = int(options["page"])
        calls.append(page)
        rows = ([{"kind": "rag-replay", "run_id": f"other-{n}"} for n in range(100)] if page == 1 else
                [{"kind": "replay", "run_id": "matching-production", "model_version": "native",
                  "portfolio": {"top_n": 5}, "cost": "double"}])
        return {"runs": rows, "pagination": {"pages": 2}}
    monkeypatch.setattr(market.production_backtest, "current_model", lambda **_: model)
    monkeypatch.setattr(expert_api, "_market_runs", catalog)
    monkeypatch.setattr(market, "_open_legacy", lambda run, _options: run)
    selected, actual = market._open(market._options("selection=production&cost=double"))
    assert calls == [1, 2]
    assert selected == "matching-production" and actual is model


def test_watchlist_cannot_borrow_full_pool_hash_for_idless_decisions(tmp_path, monkeypatch):
    file = tmp_path / "decision_sessions.parquet"
    pd.DataFrame({"signal_date": [DAYS[0]]}).to_parquet(file)
    digest = market.expert_replay._sha(file)
    report = {"terminal_evidence": {"decision_sessions": digest}}
    selected = {"downloads": {"decision_sessions": "own-file"}, "ledger_run_id": "watchlist-ledger"}
    value = market.LegacySource("legacy", "normal", report, tmp_path, ("watchlist",), selected, "watchlist")
    monkeypatch.setattr(market.legacy, "ledger_file", lambda *_: file)
    assert market._decision(value, "watchlist", "decision_sessions") is None


def test_active_and_stranded_counts_preserve_valuation(source):
    result = market.context()
    summary = result["strategy"]["summary"]
    assert summary["positions"] == 1 and summary["active_positions"] == 0
    assert summary["stranded_positions"] == 1 and summary["stranded_value"] == 503
    assert summary["equity"] == summary["cash"] + summary["market_value"]


def test_candidate_true_rag_case_evidence_is_not_discarded(source, monkeypatch):
    parts = pd.DataFrame({"date": [DAYS[-1]], "stock": ["600001.SH"], "score": [.8],
                          "rag_neighbors": [20], "rag_case_ids": [["case-1", "case-2"]],
                          "rag_latest_label_end": ["2026-12-08"]})
    monkeypatch.setattr(market, "_decision", lambda _s, _a, table, day: parts.loc[parts.date.eq(day)]
                        if table == "score_components" else None)
    result = market.strategy("table=candidates&date=2026-12-11")
    assert result["rows"][0]["rag_neighbors"] == 20
    assert result["rows"][0]["rag_case_ids"] == ["case-1", "case-2"]
    assert next(col for col in result["columns"] if col["key"] == "rag_latest_label_end")["label"] == "近邻标签截止"


def test_last_rebalance_belongs_to_selected_fold(source, monkeypatch):
    source.folds = ({"id": "oos_1", "start": DAYS[0], "end": DAYS[0], "sessions": 1},
                    {"id": "oos_2", "start": DAYS[1], "end": DAYS[2], "sessions": 2})
    original = source.read
    def read(account, table):
        frame = original(account, table)
        frame["fold"] = frame["date"].map(lambda day: "oos_1" if day == DAYS[0] else "oos_2")
        return frame.loc[frame["date"].eq(DAYS[0])] if table in {"orders", "trades"} else frame
    monkeypatch.setattr(source, "read", read)
    monkeypatch.setattr(market, "_catalog", lambda *_: {"tables": ["decision_sessions"], "revision": "fixed"})
    monkeypatch.setattr(market, "_decision", lambda *_: pd.DataFrame({"date": [DAYS[0]], "fold": ["oos_1"]}))
    result = market.context("fold=oos_2")
    assert result["strategy"]["last_rebalance"] is None
    assert market.context()["strategy"]["last_rebalance"] is None
