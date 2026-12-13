"""Exercise the RAG reconstruction drilldown against paired frozen ledgers."""

import pandas as pd
import pytest

from my_strategy.research_workbench import expert_rag_attribution as report, latent_api


_BEFORE = "2026-07-28"
_DATES = ["2026-07-29", "2026-07-30", "2026-07-31"]
_AFTER = "2026-08-03"
_CANDIDATE = "000001.SZ"
_BASELINE = "600001.SH"
_SHARED = "600002.SH"


class Source:
    source_type = "archive"
    model_id = "14fd309d0f279892"
    run_id = "fixed-rehearsal"
    cost = "normal"
    report = {
        "segments": [{"kind": "reconstructed_history", "start": _DATES[0], "end": _DATES[-1], "sessions": len(_DATES)}],
        "scope_count": 10, "label": "RAG", "baseline_label": "68/32",
    }

    def __init__(self):
        self.ledgers = {}
        for arm, symbol, fee, slip in (("candidate", _CANDIDATE, 12., 2.), ("baseline", _BASELINE, 10., 1.)):
            days = [_BEFORE, *_DATES, _AFTER]
            securities = ["600999.SH", symbol, _SHARED, "600999.SH"]
            executions = [_BEFORE, _DATES[0], _DATES[-1], _AFTER]
            signals = ["2026-07-27", _BEFORE, _DATES[1], _DATES[-1]]
            self.ledgers[arm, "orders"] = pd.DataFrame({
                "date": executions, "signal_date": signals, "stock": securities, "side": ["BUY"] * 4,
                "status": ["filled"] * 4, "reason": [""] * 4, "requested_shares": [100] * 4,
                "filled_shares": [100] * 4, "target_weight": [.15] * 4, "execution_price": [10.] * 4,
            })
            self.ledgers[arm, "trades"] = pd.DataFrame({
                "date": executions, "signal_date": signals, "symbol": securities, "action": ["BUY"] * 4,
                "shares": [100] * 4, "price": [10.] * 4, "position_before": [0] * 4, "position_after": [100] * 4,
                "fee": [10., fee, 5., 10.], "modeled_slippage_paid": [1., slip, 1., 1.],
                "commission_paid": [9., fee - 1., 4., 9.], "stamp_tax_paid": [0.] * 4, "transfer_fee_paid": [1.] * 4,
            })
            end_equity = 990. if arm == "candidate" else 1020.
            self.ledgers[arm, "daily"] = pd.DataFrame({
                "date": days, "net_return": [0., -.01 if arm == "candidate" else .02, 0., 0., .25],
                "equity": [1000., end_equity, end_equity, end_equity, end_equity * 1.25],
                "fees": [10., fee, 0., 5., 10.], "modeled_slippage_paid": [1., slip, 0., 1., 1.],
                "fill_count": [1, 1, 0, 1, 1], "order_records": [1, 1, 0, 1, 1],
                "turnover": [.1, .15, 0., .02, .2],
            })

    def read(self, arm, table):
        return self.ledgers[arm, table]

    def downloads(self, arm):
        return {"orders": f"/orders/{arm}"}


@pytest.fixture
def source(monkeypatch):
    def market(_source, symbols, first, last):
        assert first == _DATES[0] and last == _DATES[-1]
        assert not set(symbols) - {_CANDIDATE, _BASELINE}
        return pd.DataFrame({
            "date": [*_DATES[:2], *_DATES[:2]], "stock": [_CANDIDATE, _CANDIDATE, _BASELINE, _BASELINE],
            "trade_open": [10., 11., 12., 13.], "trade_close": [11., 12., 13., 14.],
            "has_trade_price": [True, True, True, False],
        })

    monkeypatch.setattr(report, "_market", market)
    return Source()


def test_paired_order_attribution_uses_only_the_frozen_reconstruction(source):
    result = report.attribution(source)
    assert result["period"]["sessions"] == 3
    assert result["rebalance_dates"] == [_DATES[0], _DATES[-1]]
    assert result["summary"]["candidate"]["net_return"] == pytest.approx(-.01)
    assert result["summary"]["baseline"]["net_return"] == pytest.approx(.02)
    difference = result["summary"]["difference"]
    assert difference["fees"] == 2.
    assert difference["slippage"] == 1.
    assert difference["explicit_cost_return"] == pytest.approx(.003)
    assert difference["return_before_explicit_cost"] - difference["explicit_cost_return"] == pytest.approx(-.03)
    assert result["filtered"]["total"] == 2
    assert [row["date"] for row in result["sessions"]] == _DATES
    by_symbol = {row["symbol"]: row for row in result["rows"]}
    candidate = by_symbol[_CANDIDATE]
    assert candidate["candidate"]["position_effect"] == "opened"
    assert candidate["candidate"]["filled_shares"] == 100
    assert candidate["change"] == "candidate_only" and candidate["baseline"] is None
    assert candidate["signal_date"] == _BEFORE
    observed = candidate["subsequent_return"]
    assert observed["start_date"] == _DATES[0] and observed["end_date"] == _DATES[1]
    assert observed["price_return"] == pytest.approx(.2)
    assert by_symbol[_BASELINE]["subsequent_return"] is None
    assert result["downloads"]["baseline"]["orders"] == "/orders/baseline"


def test_archive_drilldown_pagination_and_matching_filters(source, monkeypatch):
    monkeypatch.setattr(report, "_PAGE_SIZE", 1)
    second = report.attribution(source, "page=2")
    assert second["filtered"] == {"page": 2, "pages": 2, "total": 2, "page_size": 1}
    assert second["rows"][0]["symbol"] == _BASELINE
    filtered = report.attribution(source, f"date={_DATES[0]}&symbol=000001.sz")
    assert filtered["filtered"]["total"] == 1
    assert filtered["rows"][0]["symbol"] == _CANDIDATE
    assert report.attribution(source, f"date={_DATES[1]}&symbol=000001")["rows"] == []


@pytest.mark.parametrize("query", ["date=2026-02-31", "date=2026-07-29&date=2026-07-30", "symbol=x", "page=0"])
def test_invalid_attribution_filter_is_rejected(source, query):
    with pytest.raises(latent_api.RouteError, match="日期、股票代码或页码无效"):
        report.attribution(source, query)


def test_unavailable_segment_uses_explicit_route_error(source):
    source.report = {**source.report, "segments": []}
    with pytest.raises(latent_api.RouteError, match="没有可核验"):
        report.attribution(source)


def test_tampered_daily_cost_fails_reconciliation(source):
    source.ledgers["candidate", "daily"].loc[1, "fees"] += 1.
    with pytest.raises(ValueError, match="逐笔账本不一致"):
        report.attribution(source)


def test_tampered_filled_quantity_fails_order_pairing(source):
    source.ledgers["baseline", "orders"].loc[1, "filled_shares"] = 99
    with pytest.raises(ValueError, match="股数、价格或时点不能对账"):
        report.attribution(source)
