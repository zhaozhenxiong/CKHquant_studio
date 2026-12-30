"""Synthetic V3 lab boundary checks. No account, prior model or market access."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import v3_lab as lab


@pytest.fixture
def temp(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "HOME", tmp_path / "experiments")
    monkeypatch.setattr(lab, "QUEUE", lab.HOME / "queue.json")
    monkeypatch.setattr(lab.v3_runtime, "HOME", tmp_path / "production")

    def forbidden(*a, **kw):
        pytest.fail("unexpected legacy/production access")

    for name in ["_inputs", "_request", "_prepare", "evaluate"]:
        monkeypatch.setattr(lab.lab, name, forbidden)
    monkeypatch.setattr(lab.v3_runtime, "settle", forbidden)
    monkeypatch.setattr(lab.v3_runtime, "submit", forbidden)
    monkeypatch.setattr(lab.lab.portal, "report", forbidden)
    return tmp_path


@pytest.mark.parametrize(
    "body",
    [
        {"signal": "A18"},
        {"signal": "KnnAdd"},
        {"signal": "V3-10", "weights": {"multi": 1}},
        {"weights": {"knn": -1, "rag": 2}},
        {"weights": {"rag": True}},
        {"weights": {"other": 1}},
        {"source_run": "old"},
        {"weights": {"multi": 0.9}},
        {"trials": 9},
        {"top_n": 5, "batches": 2},
        {"weights": {"trend": np.nan}},
        {"native_run": "legacy-run"},
        {"native_run": "../../archive"},
        {"mode": "live"},
        {"signal": "V3-15"},
        {"period": 1},
        {"risk": "old"},
        {"publication_allowed": True},
    ],
)
def test_no_invalid_or_old_parameters_can_reach_queue(temp, body):
    with pytest.raises(ValueError):
        lab.dispatch(body)
    assert not list(temp.iterdir())


def test_search_is_reproducible_and_zero_weights_stay_excluded():
    for signal in lab.SIGNALS:
        p = lab.parse({"signal": signal, "mode": "search", "trials": lab.MAX_TRIALS})
        trials = lab._recipes(p)
        assert trials == lab._recipes(p)
        assert len({lab.stable_hash(t) for t in trials}) == lab.MAX_TRIALS
        assert {t["signal"] for t in trials} == {signal}
        if signal == "fixed":
            assert all(sum(t["weights"].values()) == pytest.approx(1) for t in trials)
            assert all(t["weights"][k] == 0 for t in trials for k in lab.NAMES[3:])
    assert lab.parse({"signal": "V3-11"})["sizing"] == "risk_parity"
    assert lab.parse({"signal": "V3-12"})["sizing"] == "min_variance"


def test_evidence_alignment_excludes_absent_or_unmatured_experts():
    dates = pd.date_range("2025-10-13", periods=3)
    frame = pd.DataFrame({"date": dates, "stock": "a"})
    panel = frame.assign(
        fold="oos_2",
        train_end=dates - pd.Timedelta(days=2),
        risk=0.2,
        rag_latest_label_end=dates - pd.Timedelta(days=1),
    )
    for k in lab.native.fusion.SOURCES + lab.native.fusion.CONFIDENCE:
        panel[k] = 0.5
    panel["knn"] = [0.1, 0.4, np.nan]
    panel["rag"] = [0.9, np.nan, 0.3]
    panel["rag_confidence"] = [0.5, 0, 0]
    a, _, _ = lab._alignment(panel, frame, dates, "oos_2")
    a["signals"] = pd.DataFrame(index=frame.index)
    result = lab.lab._signal(a, lab.parse({"weights": {"knn": 0.25, "rag": 0.75}}))
    np.testing.assert_allclose(result, [0.7, 0.4, np.nan], equal_nan=True)
    for bad in [
        panel.assign(train_end=dates),
        panel.assign(rag_latest_label_end=dates),
        panel.assign(fold="live"),
        panel.assign(risk=np.nan),
        panel.assign(knn=np.inf),
    ]:
        with pytest.raises(ValueError):
            lab._alignment(bad, frame, dates, "oos_2")
    with pytest.raises(ValueError, match="开发折"):
        lab._inputs(None, {}, "live")


def test_selection_freezes_before_validation_and_recorded_costs_match(temp, monkeypatch):
    calls = []
    ctx = SimpleNamespace(run_dir=lambda: temp)
    dates = pd.bdate_range(lab.DATES[1], lab.DATES[2])
    path = temp / "reports" / "selection.json"

    def inputs(ctx, paths, fold):
        if fold == lab.engine.VALID:
            assert path.is_file()
        else:
            assert not path.exists()
        return fold

    def replay(pair, fold, p, key, cost, files):
        assert pair == fold and key != "base"
        if key == "control":
            assert p["signal"] == "V3-04" and p["sizing"] == "equal"
        if key == "candidate":
            assert p == lab.latent_api._read(path)["selected"]
        calls.append((fold, key, cost))
        days = pd.DataFrame({"net_return": 0.001, "baseline": 0}, index=dates.rename("date"))
        return {
            "net_return": 0.1 if key == "trial02" else 0,
            "drawdown": -0.2,
            "valid": True,
            "stale": 0,
            "warning_fills": 0,
            "signature": key,
            "missing_scores": 0,
        }, days

    monkeypatch.setattr(lab, "_inputs", inputs)
    monkeypatch.setattr(lab, "_replay", replay)
    monkeypatch.setattr(lab.engine.ml_evaluation, "_relative_score", lambda t, b, d: d)
    result = lab._evaluate(ctx, {}, lab.parse({"mode": "search", "trials": 2}), lambda _: None)
    assert result["selected"] == result["trials"][1]["params"]
    assert calls[:3] == [("oos_1", label, "double") for label in ("control", "trial01", "trial02")]
    assert calls[3:] == [
        ("oos_2", label, cost) for label in ("control", "candidate") for cost in lab.engine.COSTS
    ]
    assert result["forward"] is result["publication_allowed"] is False
    assert result["research_only"] is result["development_only"] is True
    with pytest.raises(ValueError, match="账本"):
        lab._verify_files(temp, result)


def test_overview_does_not_dispatch_and_queue_pins_the_source(temp, monkeypatch):
    request = {"params": lab.parse({}), "native_run": "test-v3-native-A"}
    monkeypatch.setattr(lab, "_request", lambda _: (request, {}))
    assert lab.overview(read_only=True)["can_run"] is False
    assert not list(temp.iterdir())
    submitted = []
    monkeypatch.setattr(lab.research_queue, "launch", lambda *args: submitted.append(args))
    out = lab.dispatch({})
    assert out["key"] == lab.stable_hash(request)
    assert submitted[0][0] == lab.QUEUE and submitted[0][1]["request"] == request
    assert submitted[0][2:] == (lab.MODULE, "--job")
    monkeypatch.setattr(lab.research_queue, "dispatch", lambda _: nullcontext(None))
    with pytest.raises(RuntimeError, match="正在运行"):
        lab.dispatch({})
    with pytest.raises(ValueError, match="排队"):
        lab.run({}, expected=request | {"native_run": "different"})
    assert not lab.v3_runtime.HOME.exists()
