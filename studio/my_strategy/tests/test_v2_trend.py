"""Trend participation should be auditable even for intervals with zero trend scores."""
import json

import pandas as pd
import pytest

from my_strategy.research_workbench import stock_score_history as history

SYMBOL = "002436.SZ"
DAYS = ["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"]


def test_v2_missing_input_is_distinct_from_zero_and_missing_day(monkeypatch):
    frame = pd.DataFrame(dict(stock=SYMBOL, date=DAYS[:3], score=[.1,.3,.8],
                              trend=[0., .364, None], trend_weight=[.2,.4,0.]))
    meta = dict(source_end=DAYS[-1], source_label="V2", run_id="base")
    monkeypatch.setattr(history, "_v2", lambda *a: (frame, meta, {}))
    monkeypatch.setattr(history, "_market", lambda *a: (DAYS, {}, DAYS[-1]))
    monkeypatch.setattr(history.score_context, "diagnostics", lambda *a: ({}, {}))
    monkeypatch.setattr(history.center, "_structure", lambda *a: [])
    req = history.parse(dict(symbol=SYMBOL, start=DAYS[0], end=DAYS[-1], focus=DAYS[2]))
    result = history.read(req)
    s = result["stock"]
    assert [row["trend_status"] for row in s["history"]] == ["active","active","unknown","missing"]
    assert s["trend"] is None and s["trend_weight"] == 0 and s["trend_contribution"] == 0
    assert s["trend_reason"] == s["history"][2]["trend_reason"]
    assert s["history"][0]["trend_contribution"] == 0
    assert s["history"][1]["trend_contribution"] == pytest.approx(.1456)
    assert result["coverage"]["trend"] == dict(expected=4, available=2, excluded=0, unknown=1, last=DAYS[1])
    json.dumps(result, allow_nan=False)


def test_trend_exclusion_requires_a_verified_gate():
    from my_strategy.research_workbench import stock_trend as trend
    row = dict(score=.8, trend=None, close=26.78)
    excluded = trend.participation(row, 0., (-1, 28.17))
    assert excluded["trend_status"] == "excluded"
    assert "28.17" in excluded["trend_reason"] and "26.78" in excluded["trend_reason"]
    for w, gate in [(0., None), (0., (1, None)), (.25, (-1, None)), (None, (-1, None))]:
        assert trend.participation(row, w, gate)["trend_status"] == "unknown"
    assert trend.participation(dict(row, trend=.1), .3, (-1,None))["trend_status"] == "unknown"
    assert trend.participation(dict(row, trend=0.), .3, (1,None))["trend_status"] == "active"


def test_direction_keeps_warmup_and_uses_only_current_or_past_bars():
    from my_strategy.research_workbench import stock_trend as trend
    index = pd.bdate_range("2026-12-01", periods=17)
    prices = pd.DataFrame(dict(high=11.,low=9.,close=10.,factor=1.), index=index)
    prices.iloc[-2,:3] = [3.,1.,2.]
    policy = dict(atr_period=14, multiplier=3., atr_method="sma", ema_period=0)
    full = trend.states(prices, policy)
    assert index[13].date().isoformat() not in full
    assert full[index[14].date().isoformat()][0] == 1
    assert full[index[15].date().isoformat()] == (-1, 4.)
    assert trend.states(prices.iloc[:-1], policy).items() <= full.items()
    assert trend.states(prices, dict(policy, ema_period=2))[index[14].date().isoformat()][0] == 0
    # Do not explain a missing score as a downtrend if the original training panel disagrees.
    disagree = prices.assign(st_direction=1.)
    assert index[15].date().isoformat() not in trend.states(disagree, policy)


def test_price_receipt_rejects_future_factors_and_duplicates(tmp_path):
    from my_strategy.research_workbench import stock_trend as trend
    path = tmp_path / "daily.parquet"
    rows = pd.DataFrame(dict(stock=SYMBOL, date=DAYS[:2], high=11., low=9., close=10.,
                             hfq_factor=2., factor_effective_date=DAYS[0]))
    for bad in [rows.assign(factor_effective_date=DAYS[2]), pd.concat([rows, rows]), rows.assign(hfq_factor=0.)]:
        bad.to_parquet(path, index=False)
        with pytest.raises(ValueError):
            trend.tail_prices(path, SYMBOL, pd.to_datetime(DAYS[:2]))
    rows.to_parquet(path,index=False)
    data = trend.tail_prices(path, SYMBOL, pd.to_datetime(DAYS[:3]))
    assert data.factor.iloc[0] == 2 and pd.isna(data.close.iloc[2])


def test_tail_uses_each_publication_and_rejects_swapped_or_damaged_inputs(tmp_path, monkeypatch):
    from my_strategy.research_workbench import stock_trend as trend
    monkeypatch.setattr(trend.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(trend, "DATA_ROOT", tmp_path)
    meta = dict(tail_run_id="new", extension_run_id="frozen")
    base = dict(run_id="base", model_id="v2")
    chunks = []
    for i, (run, day) in enumerate(zip(["old", "new"], DAYS[:2])):
        folder = tmp_path / run
        folder.mkdir()
        price = folder / "adjusted"
        price.write_bytes(day.encode())
        rev = {"hfq": dict(path=str(price), sha256=trend.expert_replay._sha(price))}
        report_id = "tape-" + run
        report = tmp_path / report_id / trend.full_rag_replay_tail.REPORT
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps(dict(schema=trend.full_rag_replay_tail.SCHEMA, dates=[day], model_id="v2",
                                          run_id=report_id, sources=dict(input_revision=rev))))
        chunks.append(dict(dates=[day], run_id=report_id, sha256=trend.expert_replay._sha(report)))
        cfg = dict(base_run_id="base", extension_run_id="frozen", dates=[day], rag_chunks=chunks,
                   previous="old" if i else None)
        status = dict(**cfg, run_id=run, status="completed", start=DAYS[0], end=day, days=i+1)
        receipt = dict(run_id=run, data_version=trend.stable_hash(rev), config=cfg, config_hash=trend.stable_hash(cfg))
        (folder / "status.json").write_text(json.dumps(status))
        (folder / "metadata.json").write_text(json.dumps(receipt))
    batches = list(trend._batches(meta, base, DAYS[0], DAYS[1]))
    assert [b[3].parent.name for b in batches] == ["new", "old"]
    assert [len(b[1]) for b in batches] == [2, 1]
    assert [b[3].parent.name for b in trend._batches(meta, base, DAYS[0], DAYS[0])] == ["old"]
    (folder / "metadata.json").write_text(json.dumps(dict(receipt, config_hash="wrong")))
    assert [b[3].parent.name for b in trend._batches(meta, base, DAYS[0], DAYS[1])] == ["old"]
    (folder / "metadata.json").write_text(json.dumps(receipt))
    price.write_bytes(b"swapped input")
    assert [b[3].parent.name for b in trend._batches(meta, base, DAYS[0], DAYS[1])] == ["old"]
    (tmp_path / "old" / "adjusted").write_bytes(b"swapped input")
    assert list(trend._batches(meta, base, DAYS[0], DAYS[1])) == []


def test_daily_trend_after_refreeze_uses_only_verified_post_panel_sessions(tmp_path, monkeypatch):
    from my_strategy.research_workbench import stock_trend as trend
    monkeypatch.setattr(trend.full_rag_replay_tail, "trading_sessions", lambda: pd.to_datetime(DAYS))
    monkeypatch.setattr(trend.latent_api, "RUNS", tmp_path)
    monkeypatch.setattr(trend, "DATA_ROOT", tmp_path)
    frozen = dict(run_id="pinned", dates=DAYS[:1], sha256="a"*64)
    base = dict(run_id="base", model_id="v2", frozen_end=DAYS[0], frozen_replay=[frozen])
    meta = dict(tail_run_id="tail", extension_run_id="frozen")
    folder = tmp_path / "tail"
    folder.mkdir()
    price = folder / "hfq"
    price.write_bytes(b"new prices")
    revision = {"hfq": dict(path=str(price), sha256=trend.expert_replay._sha(price))}
    report = tmp_path / "delta" / trend.full_rag_replay_tail.REPORT
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(dict(run_id="delta", schema=trend.full_rag_replay_tail.SCHEMA, model_id="v2",
                                      dates=DAYS[1:3], sources=dict(input_revision=revision))))
    chunk = dict(run_id="delta", dates=DAYS[1:3], sha256=trend.expert_replay._sha(report))

    def read(chunks, through=DAYS[2]):
        config = dict(base_run_id="base", extension_run_id="frozen", previous=None, rag_chunks=chunks, dates=DAYS[1:3])
        batch = dict(**config, run_id="tail", status="completed", start=DAYS[1], end=DAYS[2], days=2)
        receipt = dict(run_id="tail", data_version=trend.stable_hash(revision), config=config,
                       config_hash=trend.stable_hash(config))
        (folder / "status.json").write_text(json.dumps(batch))
        (folder / "metadata.json").write_text(json.dumps(receipt))
        return list(trend._batches(meta, base, DAYS[0], through))

    verified = [frozen, chunk]
    assert read(verified)[0][1].strftime("%Y-%m-%d").tolist() == DAYS[1:3]
    assert read(verified, DAYS[1])[0][1].strftime("%Y-%m-%d").tolist() == DAYS[1:2]
    assert read([chunk]) == []
    assert read([dict(frozen, sha256="b"*64), chunk]) == []
    assert read([frozen, frozen, chunk]) == []
    base["frozen_end"] = DAYS[1]
    assert read(verified) == []
