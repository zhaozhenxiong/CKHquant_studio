import json
from dataclasses import asdict
from email.message import Message
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from my_strategy.research_workbench import adaptive_lab as lab


def _fixture(root):
    days = pd.bdate_range("2025-01-10", periods=68)
    symbols = [f"6000{i:02}.SH" for i in range(12)]
    frame = pd.MultiIndex.from_product([days, symbols], names=lab.KEYS).to_frame(index=False)
    rng = np.random.default_rng(41)
    panel = frame.assign(fold=np.where(frame.date < days[34], "oos_1", "oos_2"), risk=0.4)
    panel["close"] = 10 + 0.06 * rng.normal(size=len(frame))
    for col in lab.fusion.SOURCES:
        panel[col] = rng.uniform(0.01, 1, len(frame))
    panel = panel.assign(
        knn_confidence=0.7,
        multi_confidence=0.8,
        rag_neighbors=24,
        rag_q10=-0.07,
        rag_q90=0.07,
        rag_mean_similarity=0.8,
        win_5=0.6,
    )
    scores = frame.copy()
    for key in lab.SIGNALS:
        scores[key] = rng.uniform(0.01, 1, len(frame))
    tapes = {}
    for fold in (lab.study.TRAIN, lab.study.VALID):
        sub = panel[panel.fold.eq(fold)]
        sim = sub[lab.KEYS].assign(
            trade_open=10.0,
            trade_close=sub.close,
            has_trade_price=True,
            amount=20_000_000.0,
            volume=2_000_000.0,
            board="sh_main",
            suspended=False,
            industry=np.tile(["tech", "retail"], len(sub) // 2),
            signal_eligible=True,
        )
        calendar = pd.DatetimeIndex(sim.date.unique())
        tape = SimpleNamespace(
            frame=sim,
            sessions=calendar,
            benchmark=pd.Series(0.001, index=calendar),
            regime=pd.Series("flat", index=calendar),
            roster=None,
            status=None,
        )
        tapes[fold] = tape, scores.A0.reindex(sim.index), {}
    strategy = lab.execution.Strategy(
        top_n=6,
        rebalance_days=14,
        selection_mode="cross_sectional_rank",
        min_score=None,
        max_board_weight=0.95,
        max_weight=0.2,
    )
    replay = SimpleNamespace(
        cash=1e6,
        cost=lab.execution.StudyCostModel(),
        evidence=lab.execution.load_market_evidence(),
        run_id=root.name,
    )
    return (replay, tapes, {"selected": {"portfolio": asdict(strategy)}}, root), panel, scores


def test_search_fits_first_fold_only_and_uses_next_open_broker(tmp_path, monkeypatch):
    verified = []
    monkeypatch.setattr(lab.flexible_study, "_anchor", lambda rec, fold, sim: verified.append(fold))
    params = lab.parse(
        {
            "mode": "search",
            "signal": "fixed",
            "weights": {"knn": 0.4, "trend": 0.6},
            "top_n": 8,
            "period": 14,
            "batches": 2,
            "risk": "market",
            "sizing": "risk_parity",
            "trials": 3,
        }
    )
    worker, panel, scores = _fixture(tmp_path)
    result = lab.evaluate(worker, panel, scores, params, lambda _: None)
    assert verified == ["oos_1", "oos_2"] and result["sessions"] == 34
    assert result["selected"] in lab._recipes(params)
    assert result["development_only"] and not result["publication_allowed"]
    assert all(t["params"]["weights"]["multi"] == 0 for t in result["trials"])
    assert set(result["candidate"]) == {"normal", "double", "stress"}
    json.dumps(result, allow_nan=False)
    for cost in lab.study.COSTS:
        assert result["candidate"][cost]["checks"]["next_session_verified"]
        assert result["candidate"][cost]["risk"]["verified"]
        folder = tmp_path / "backtests/oos_2/candidate" / cost
        trades = pd.read_parquet(folder / "trades.parquet")
        assert len(trades) > 0 and (trades.signal_date < trades.date).all()
        assert trades.signal_date.min() == result["start"]
    assert result["equity"][-1]["candidate"] == pytest.approx(result["candidate"]["double"]["net_return"] + 1)
    assert all(lab.inputs.sha(tmp_path / path) == value for path, value in result["files"].items())
    saved = json.loads((tmp_path / "reports/selection.json").read_text())
    assert saved["selected"] == result["selected"] and saved["search_fold"] == lab.study.TRAIN
    assert saved["trials"][0]["sizing"].get("risk_parity", 0) > 0


@pytest.mark.parametrize("method", lab.sizing.METHODS)
def test_sizing_caps_and_future_prices_do_not_change_weights(method):
    days = pd.bdate_range("2025-01-01", periods=90)
    symbols = list("ABCDEF")
    rng = np.random.default_rng(2)
    changes = rng.normal(size=(90, 6)) * np.linspace(0.01, 0.09, 6)
    returns = pd.DataFrame(changes, index=days, columns=symbols)
    strategy = lab.execution.Strategy(top_n=6, max_weight=0.24, max_industry_weight=0.36, max_board_weight=0.48)
    marks = {s: SimpleNamespace(board=i % 2, industry=i % 3) for i, s in enumerate(symbols)}
    candidates = {s: {"score": 0.7 + 0.05 * i, "score_rank": i + 1} for i, s in enumerate(symbols)}
    base = dict.fromkeys(symbols, 0.14)
    args = base, marks, days[65], strategy, candidates, method, returns.abs()
    original = lab.sizing.resize(*args, returns)
    returns.loc[days[66] :] *= 500
    assert original == lab.sizing.resize(*args, returns)
    weights, reason = original
    assert reason == ("unchanged" if method == "equal" else method)
    assert max(weights.values()) <= 0.24 + 1e-10
    assert sum(weights.values()) <= 0.84 + 1e-10
    for field, cap in (("industry", 0.36), ("board", 0.48)):
        for key in range(3):
            assert sum(w for s, w in weights.items() if getattr(marks[s], field) == key) <= cap + 1e-10


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {"publish": True},
        {"signal": "unknown"},
        {"signal": "A19"},
        {"top_n": True},
        {"period": 32},
        {"risk": "auto"},
        {"sizing": "x"},
        {"max_weight": np.nan},
        {"exposure": 2},
        {"trials": 25},
        {"batches": 3},
        {"source_run": "../other"},
        {"signal": "fixed", "weights": {"knn": 0.5}},
        {"signal": "fixed", "weights": {"x": 1}},
        {"weights": {"knn": 1}},
        {"mode": "search", "signal": "LightGBM"},
    ],
)
def test_strict_requests(bad):
    with pytest.raises(ValueError):
        lab.parse(bad)


def test_fixed_abstention_and_holdout_rejection(tmp_path):
    worker, panel, scores = _fixture(tmp_path)
    panel.loc[0, "knn_v2"] = np.nan
    p = lab.parse({"signal": "fixed", "weights": {"knn": 1}})
    aligned = lab._prepare(worker, panel, scores)
    result = lab._signal(aligned["oos_1"], p)
    assert pd.isna(result.iloc[0]) and result.iloc[1] == pytest.approx(panel.knn_v2.iloc[1])
    panel.loc[0, "fold"] = "oos_3"
    with pytest.raises(ValueError):
        lab._prepare(worker, panel, scores)


def _client(blob=b"{}", role="production", release="v1"):
    headers = Message()
    headers["Content-Type"] = "application/json"
    headers["Content-Length"] = str(len(blob))
    headers["X-KHQuant-Release"] = release
    reply = []
    server = SimpleNamespace(release={"role": role, "release_id": "v1", "read_only": role != "production"})
    return SimpleNamespace(
        server=server,
        headers=headers,
        rfile=BytesIO(blob),
        _json=lambda code, body: reply.append((code, body)),
        reply=reply,
    )


def test_queue_requires_production_header_and_whitelisted_params(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "HOME", tmp_path / "lab")
    monkeypatch.setattr(lab, "QUEUE", tmp_path / "lab/queue.json")
    monkeypatch.setattr(
        lab.portal,
        "report",
        lambda _: {
            "run_id": "v3",
            "score_run": "score",
            "score_receipt": "ok",
            "package_id": "pkg",
            "policy": "policy",
            "request": {"source": {}},
        },
    )
    jobs = []
    monkeypatch.setattr(lab.research_queue, "launch", lambda path, job, *args: jobs.append(job))
    for c, code in (
        (_client(role="preview"), 403),
        (_client(release="old"), 409),
        (_client(b'{"risk":"none","risk":"market"}'), 400),
        (_client(b'{"publish":true}'), 400),
    ):
        lab.handle_post(c)
        assert c.reply[0][0] == code and not jobs
    c = _client(role="preview")
    lab.handle_get(c, "")
    assert c.reply[0][1]["status"] == "idle" and not c.reply[0][1]["can_run"] and not lab.HOME.exists()
    c = _client()
    lab.handle_post(c)
    assert c.reply[0][0] == 202 and jobs[0]["request"]["params"]["source_run"] == "v3"


def test_pinned_run_result_api_and_tampered_ledger(tmp_path, monkeypatch):
    """Exercise the run protocol and read path entirely in a synthetic isolated root."""
    from my_strategy.core import run_context

    def run_dir(run_id):
        root = tmp_path / "runs" / run_id
        root.mkdir(exist_ok=True, parents=True)
        return root

    def subdir(run_id, *parts):
        path = run_dir(run_id).joinpath(*parts)
        path.mkdir(exist_ok=True, parents=True)
        return path

    monkeypatch.setattr(run_context, "artifact_run_dir", run_dir)
    monkeypatch.setattr(run_context, "artifact_subdir", subdir)
    monkeypatch.setattr(lab.latent_api, "_run_folder", run_dir)
    monkeypatch.setattr(lab, "HOME", tmp_path / "lab")
    monkeypatch.setattr(lab, "QUEUE", tmp_path / "lab/queue.json")
    worker, _, _ = _fixture(tmp_path)
    dates = worker[1][lab.study.VALID][0].sessions
    data = {
        "run_id": "v3",
        "score_run": "score",
        "score_receipt": "ok",
        "package_id": "pkg",
        "policy": "policy",
        "start": str(dates[0].date()),
        "end": str(dates[-1].date()),
        "request": {"source": {}},
    }
    monkeypatch.setattr(lab.portal, "report", lambda _: data.copy())
    monkeypatch.setattr(lab, "_inputs", lambda data, run_id: _fixture(run_dir(run_id)))
    monkeypatch.setattr(lab.flexible_study, "_anchor", lambda *args: None)
    request = lab._request({"signal": "A18", "sizing": "min_variance"})
    run_id = lab.run(request, lambda stage: None)
    overview = lab.overview()
    assert overview["status"] == "ready" and overview["result"]["run_id"] == run_id
    assert len(overview["history"]) == 1 and not overview["result"]["trials"]
    assert set(overview["result"]["candidate"]) == set(lab.study.COSTS)
    assert lab.overview(run_id)["result"] == overview["result"]
    assert not overview["result"]["publication_allowed"]
    (run_dir(run_id) / "backtests/oos_2/candidate/normal/orders.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError):
        lab.overview(run_id)
