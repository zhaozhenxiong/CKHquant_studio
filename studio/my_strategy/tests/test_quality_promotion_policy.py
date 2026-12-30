from copy import deepcopy

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_full_rag_panel as panel, market_decisions, stock_score_sources


@pytest.mark.parametrize("knn,rag", [(60, 0), (20, 10), (40, 10), (0, 10), (0, 0)])
def test_sealed_ratio_runs_and_explains_the_same_policy_across_views(knn, rag):
    scores = pd.DataFrame({"date": pd.Timestamp("2026-11-04"), "stock": ["a", "b", "c"],
                           "knn_rank": [.9, .2, .6], "multimodal_rank": [.4, .5, float("nan")]})
    frame = scores[["date", "stock"]].copy()
    tape = {"selected": scores, "rag": frame.assign(rag_q50=[.03, float("nan"), .02])}
    params = {"knn_weight_pct": knn, "rag_weight_pct": rag}
    actual = panel.blend(scores, tape["rag"], **params, fixed_expert_mix=True)
    assert actual.iloc[0] == pytest.approx((.4 + .5 * knn / 100) * (1 - rag / 100) + rag / 100)
    if knn == 0:
        assert pd.isna(actual.iloc[2])  # cannot silently fall back to disabled KNN
    components = market_decisions.components(frame, tape, "selected", {"params": params})
    selected = stock_score_sources._ranked(components, "a").iloc[0]
    assert selected.knn_weight == pytest.approx((1 - rag / 100) * knn / 100)
    assert selected.score == pytest.approx(actual.iloc[0])


def example_report():
    from my_strategy.research_workbench import expert_promotion_policy as policy
    rows = {"selection_policy": policy.freeze(), "sessions": 20, "initial_cash": 1e6,
            "expense_model": {"commission": .0003, "stamp_tax": .0005, "slippage": .0005,
                              "transfer_fee": .00001, "min_commission": 5.},
            "candidate": {"params": {"top_n": 5}}, "incumbent": {"params": {"top_n": 5}}}
    for role, r in (("baseline", .1), ("selected", .125)):
        rows[role] = {cost: {"total_return": r + offset, "max_drawdown": -.04,
                             "mean_daily_turnover": .05, "sharpe": 1., "half_returns": [.04, r-.04]}
                      for cost, offset in (("normal", .001), ("double", 0.), ("stress", -.001))}
    return rows


def test_gate_refuses_fragile_upgrades_even_if_more_profitable():
    from my_strategy.research_workbench import expert_promotion_policy as policy
    report = example_report()
    assert policy.assess(report)["passed"]
    assert not policy.assess(report, .05)["passed"]
    for changes in ({"total_return": .100000001}, {"max_drawdown": -.16},
                    {"mean_daily_turnover": .31}, {"sharpe": -1.}, {"half_returns": [-.2, .4]}):
        invalid = deepcopy(report)
        invalid["selected"]["double"].update(changes)
        assert policy.assess(invalid, 0.)["blockers"]
    with pytest.raises(ValueError):
        policy.assess(report, float("nan"))
    report["selected"]["stress"]["total_return"] = .09
    assert not policy.assess(report)["passed"]


def test_quality_precheck_is_on_development_only_and_allows_independent_multimodal():
    from my_strategy.research_workbench import expert_promotion_policy as policy
    days = pd.bdate_range("2026-01-05", periods=6)
    rows = pd.DataFrame({"date": days.repeat(10), "stock": list("ABCDEFGHIJ") * 6,
                         "knn_rank": ([.5] * 8 + [.8, .9]) * 6, "multimodal_rank": [i/10 for i in range(1,11)] * 6})
    quality = policy.quality(rows, days)
    assert quality["knn_rank"]["longest_streak"] == 6
    assert policy.choices(quality) == [0]
    rows["multimodal_rank"] = .5
    assert not policy.choices(policy.quality(rows, days))


@pytest.mark.parametrize("direct", [False, True])
def test_adaptive_search_deduplicates_and_can_choose_nonmaximal_return(direct):
    from my_strategy.research_workbench import expert_full_rag_round as rd, expert_full_rag_study as study
    from my_strategy.research_workbench import expert_promotion_policy as risk

    class Replay:
        def __init__(self, mode):
            self.mode = mode
            self.calls = set()

        def summary(self, periods, params, cost, *, development_daily):
            assert periods == study.DEVELOPMENT and cost == "double"
            key = tuple(sorted(params.items()))
            assert key not in self.calls
            self.calls.add(key)
            if params["knn_weight_pct"] > 0:
                assert params == study.BASELINE  # preserved historical reference only
            unstable = params["rag_weight_pct"] == 10
            returns = ([.3, -.15] if unstable else [.002, .001]) * 24
            daily = pd.DataFrame({"net_return": returns, "turnover": float(unstable),
                                  "baseline": .0002, "regime": 1.})
            development_daily.append(daily)
            return {"aggregate": {"compounded_return": float((1+daily.net_return).prod()-1),
                                  "median_excess_return": .04, "worst_drawdown": -.15 if unstable else -.01,
                                  "mean_daily_turnover": float(unstable)}, "folds": {}}

    grid = {"blend": [f"0:{i}" for i in rd.AUTO_WEIGHTS], **study.portfolio.SEARCH_SPACE}
    sources = {mode: {**{key: mode for key in ("mode", "source_run_id", "rag_panel_run_id", "max_fit_end",
               "source_sha256", "source_config_sha256", "scores_sha256", "predictions_sha256", "hybrid_sha256")},
                      "search_space": grid} for mode in ("standard", "supertrend")}
    quality = {mode: {"knn_weights": [0], "knn_rank": {"passed": False},
                      "multimodal_rank": {"passed": True}} for mode in sources}
    ranked, _ = rd._select(Replay("standard"), Replay("supertrend"), sources, trials=2,
                           seed=42, status=lambda *_: None, quality=quality, weights=rd.AUTO_WEIGHTS, direct=direct)
    chosen = ranked[0]
    assert chosen["weight_policy"] == risk.VERSION and chosen["params"]["knn_weight_pct"] == 0
    assert chosen["params"]["rag_weight_pct"] != 10
    assert max(item["development_net_return"] for item in ranked) > chosen["development_net_return"]
    assert set(risk.WEIGHTS).issubset(chosen["selection_metrics"])
    assert all(item["selection_score"] <= chosen["selection_score"] for item in ranked)
    frozen = {"selection_policy": risk.freeze(), "selected": {k: v for k,v in chosen.items() if k != "trials"},
              "development": {"candidates": ranked, "quality": quality, "weight_policy": risk.VERSION},
              "standard": sources["standard"], "trend": sources["supertrend"]}
    for item in (frozen["selected"], *ranked, *sources.values()):
        for field in ("source_sha256", "source_config_sha256", "scores_sha256", "predictions_sha256", "hybrid_sha256"):
            item[field] = "a"*64
    if direct:
        frozen.update(request={"ranking_policy": rd.DIRECT_RANKING}, ranking_policy=rd.DIRECT_RANKING)
        # The archived finalist gets fresh ledger/decision proofs in addition to trial data.
        for item in ranked:
            item["development_folds"] = {"first": {"decision_verification": {"verified": True}}}
        frozen["selected"]["development_folds"] = chosen["development_folds"]
    rd._verify_selection(frozen, frozen)
    if direct:
        invalid = frozen | {"ranking_policy": "unrecognized"}
        with pytest.raises(ValueError, match="排名版本"):
            rd._verify_selection(invalid, invalid)
        altered = ranked[-1]["trials"][0]
        altered["selection_score"] += 1
        with pytest.raises(ValueError, match="评分"):
            rd._verify_selection(frozen, frozen)
        altered["selection_score"] -= 1
    ranked[0]["params"]["knn_weight_pct"] = 68
    with pytest.raises(ValueError, match="质量"):
        rd._verify_selection(frozen, frozen)


def test_native_development_replay_is_anchored_to_the_same_sessions_and_quote_rows(monkeypatch):
    from types import SimpleNamespace
    from my_strategy.research_workbench import expert_full_rag_historical_inputs as history
    from my_strategy.research_workbench import expert_full_rag_study as study

    days = pd.bdate_range("2025-01-02", periods=2)
    market = pd.DataFrame({"date": days, "stock": "A", "open": [4., 5.]})
    status = market[["date", "stock"]].assign(suspended=False)
    scores = market[["date", "stock"]].assign(knn_rank=.9, multimodal_rank=.6)
    benchmark = pd.Series([.01, -.01], index=days, name="daily_return")
    tape = SimpleNamespace(frame=market, sessions=days, scores=scores, status=status,
                           benchmark=benchmark, rag=pd.DataFrame())
    record = {"incumbent": {"params": {"knn_weight_pct": 60, "rag_weight_pct": 0}}}
    inputs = {"market": market.copy(), "selected": scores, "status": status,
              "benchmark": benchmark.rename_axis("date").reset_index(),
              "baseline": scores.assign(knn_rank=[.2, .4]).iloc[::-1]}

    def load(actual, dates):
        assert actual == record and dates.equals(days)
        return inputs, {"experts": {}}

    monkeypatch.setattr(history, "load", load)
    values, _ = study.Replay._native_ranks(tape, record)
    assert values.tolist() == pytest.approx([.36, .48])
    inputs["market"].loc[0, "open"] += .01
    with pytest.raises(ValueError, match="行情"):
        study.Replay._native_ranks(tape, record)
    with pytest.raises(ValueError, match="开发窗口"):
        study.Replay.summary(None, (study.HOLDOUT,), {}, "double", native_record=record)


def test_native_60_40_uses_manifest_digest_when_model_version_is_null(monkeypatch, tmp_path):
    from my_strategy.research_workbench import expert_full_rag_historical_inputs as history

    native = {"release_id": "original", "model_id": "id", "model_version": None,
              "fallback_manifest_sha256": "hash", "portfolio": {"top_n": 5}}
    monkeypatch.setattr(history.expert_fallback, "load", lambda root: native)
    model = native | {"kind": "expert_hybrid_fallback", "model_version": "hash",
                      "params": {"knn_weight_pct": 60}}
    assert history._release(tmp_path, model) == native
    with pytest.raises(ValueError, match="身份"):
        history._release(tmp_path, model | {"model_version": "altered"})
    with pytest.raises(ValueError, match="权重"):
        history._release(tmp_path, model | {"params": {"knn_weight_pct": 68}})
