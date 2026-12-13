"""Contract tests for derived stock research layers and frozen forecasts."""

import copy

import pandas as pd
import pytest

from my_strategy.research_workbench import stock_chart_research as research


def bars(count=90):
    rows = []
    for index in range(count):
        close = 10 + index * .03 + (index % 7 - 3) * .12
        rows.append({"time": str(__import__("pandas").Timestamp("2026-01-02") + __import__("pandas").Timedelta(days=index))[:10],
                     "open": close - .04, "high": close + .22, "low": close - .25, "close": close,
                     "volume": 1000 + index * 17, "status": "tradable"})
    return rows


def payload(**changes):
    result = {"symbol": "000001.SZ", "bars": bars(), "context": {}, "warnings": []}
    return result | changes


def prediction(chart):
    last = next(row for row in reversed(chart["bars"]) if row["close"] is not None)
    samples = []
    for sample in range(8):
        path = []
        for horizon in range(5):
            close = last["close"] * (1 + .002 * (horizon + 1) + sample * .0001)
            path.append([close - .01, close + .03, close - .04, close, 1000 + sample, 10000 + sample])
        samples.append(path)
    forecast = []
    for horizon in range(5):
        closes = [path[horizon][3] for path in samples]
        forecast.append({"date": str(__import__("pandas").Timestamp(last["time"]) + __import__("pandas").Timedelta(days=horizon + 1))[:10],
                         "close": float(__import__("numpy").quantile(closes, .5)),
                         "close_p10": float(__import__("numpy").quantile(closes, .1)),
                         "close_p90": float(__import__("numpy").quantile(closes, .9)), "volume": 1003.5})
    return {"schema": "khquant_stock_prediction_v1", "status": "completed", "symbol": "000001.SZ", "as_of": last["time"],
            "input": {"symbol": "000001.SZ", "history_end": last["time"], "last_close": last["close"], "horizon": 5},
            "identity": {"future_dates": [row["date"] for row in forecast], "parameters": {"horizon": 5, "samples": 8}},
            "forecast": forecast, "samples": samples,
            "quality": {"prediction_usable": True, "valid_mask": [True] * 8, "requested_samples": 8,
                        "valid_samples": 8, "invalid_samples": 0, "valid_fraction": 1.0,
                        "minimum_valid_samples": 8, "minimum_valid_fraction": .8}}


def test_three_calendar_month_default_and_derived_layers(study=None):
    result = research.build_research(payload())
    assert result["status"] == "available"
    assert result["meta"]["months"] == 3
    assert result["bars"] == result["layers"]["frequencies"]["日线"]["bars"]
    assert result["layers"]["frequencies"]["周线"]["bars"][-1]["is_closed"] is False
    daily = result["layers"]["frequencies"]["日线"]
    assert daily["indicators"]["rows"][-1]["ma20"] is not None
    assert daily["indicators"]["rows"][20]["volume_mean20_prior"] > 0
    assert daily["indicators"]["chip_profiles"]
    assert result["prediction"]["status"] == "not_executed"
    assert result["prediction"]["forecast"] == []


def test_duplicate_invalid_and_unclosed_history_never_becomes_chart_fact():
    duplicated = payload()
    duplicated["bars"][10] = copy.deepcopy(duplicated["bars"][9])
    with pytest.raises(ValueError, match="严格递增"):
        research.build_research(duplicated)
    invalid = payload()
    invalid["bars"][0]["high"] = 1
    with pytest.raises(ValueError, match="OHLC"):
        research.build_research(invalid)
    unclosed = payload()
    unclosed["bars"][-1]["is_closed"] = False
    with pytest.raises(ValueError, match="真实闭合"):
        research.build_research(unclosed)


def test_nontrading_slot_is_not_an_observed_candle():
    chart = payload()
    halted = chart["bars"][30]["time"]
    chart["bars"][30] = {"time": halted, "open": None, "high": None, "low": None,
                         "close": None, "volume": None, "status": "suspended"}
    result = research.build_research(chart)
    assert result["meta"]["closed_bars"] == 89
    assert result["meta"]["calendar_slots"] == 90
    assert result["bars"][30]["status"] == "suspended"
    assert all(row["time"] != halted for row in result["layers"]["frequencies"]["日线"]["indicators"]["rows"])


def test_chart_warmup_preserves_overlapping_indicators_and_only_shows_requested_bars():
    all_bars = bars(145)
    expected = research.build_research(payload(bars=all_bars))
    trimmed = research.build_research(payload(bars=all_bars[140:]), history_bars=all_bars[:140])
    before = expected["layers"]["frequencies"]["日线"]["indicators"]
    after = trimmed["layers"]["frequencies"]["日线"]["indicators"]
    assert [row["time"] for row in trimmed["bars"]] == [bar["time"] for bar in all_bars[140:]]
    assert after["rows"] == before["rows"][140:]
    assert after["chip_profiles"] == {row["time"]: before["chip_profiles"][row["time"]] for row in all_bars[140:]}
    assert {row["date"] for row in trimmed["layers"]["volume_rows"]} == {bar["time"] for bar in all_bars[140:]}
    with pytest.raises(ValueError, match="早于"):
        research.build_research(payload(bars=all_bars[140:]), history_bars=all_bars[:141])


def test_chip_profiles_distinguish_short_history_unknown_volume_and_verified_zero():
    history = bars(120)
    history[107].update(volume_shares=None, volume_status="unit_unverified")
    history[108].update(volume_shares=0, volume_status="zero_volume")
    shortly = research.build_research(payload(bars=history[-2:]))
    short_profile = shortly["layers"]["frequencies"]["日线"]["indicators"]["chip_profiles"][history[-1]["time"]]
    assert (short_profile["status"], short_profile["observed_bars"], short_profile["required_bars"]) == ("partial", 2, 120)
    result = research.build_research(payload(bars=history[-20:]), history_bars=history[:-20])
    daily = result["layers"]["frequencies"]["日线"]
    by_day = {row["time"]: row for row in result["bars"]}
    assert by_day[history[107]["time"]]["volume"] is None
    assert by_day[history[107]["time"]]["volume_status"] == "unit_unverified"
    assert by_day[history[108]["time"]]["volume"] == 0
    row = daily["indicators"]["rows"][-1]
    assert row["volume_mean20_prior"] is None
    assert row["volume_window_valid"] == 19
    profile = daily["indicators"]["chip_profiles"][history[-1]["time"]]
    assert profile["status"] == "partial"
    assert (profile["observed_bars"], profile["weighted_bars"], profile["missing_volume_bars"], profile["zero_volume_bars"]) == (120, 118, 1, 1)
    assert sum(item["mass_fraction"] for item in profile["bins"]) == pytest.approx(1)


@pytest.mark.parametrize("missing", [False, True])
def test_periods_aggregate_before_visible_cut_and_use_verified_holiday_calendar(missing):
    days = ["2026-09-28", "2026-09-29", "2026-09-30", "2026-10-08", "2026-10-09"]
    samples = [bar | {"time": day, "volume": 10} for day, bar in zip(days, bars(5), strict=True)]
    if missing:
        samples[1] = {"time": days[1], "status": "unavailable"}
    else:
        samples[1] = {"time": days[1], "status": "suspended"}
    result = research.build_research(payload(bars=[samples[2]]), history_bars=samples[:2], trading_sessions=pd.to_datetime(days))
    for scale in ("周线", "月线"):
        assert len(result["layers"]["frequencies"][scale]["bars"]) == 1
        period = result["layers"]["frequencies"][scale]["bars"][0]
        assert period["period_start"] == days[0] and period["period_end"] == days[2]
        assert period["open"] == samples[0]["open"]
        assert period["is_closed"] is not missing
        assert period["status"] == ("incomplete" if missing else "tradable")
        assert period["volume"] == (None if missing else 20)


def test_known_scheduled_sessions_after_cutoff_leave_period_forming_without_future_values():
    days = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07"]
    samples = [bar | {"time": day, "volume": 10} for day, bar in zip(days[:3], bars(3), strict=True)]
    result = research.build_research(payload(bars=samples[1:]), history_bars=samples[:1], trading_sessions=days)
    week = result["layers"]["frequencies"]["周线"]["bars"][-1]
    assert week["time"] == days[2] and week["period_end"] == days[4]
    assert week["status"] == "forming" and not week["is_closed"]
    assert (week["expected_sessions"], week["observed_sessions"], week["missing_sessions"], week["volume"]) == (5, 3, 0, 30)
    assert week["close"] == samples[-1]["close"]


def test_pass_fail_unavailable_and_not_executed_remain_distinct():
    chart = payload()
    frozen = prediction(chart)
    passed = research.build_research(chart, frozen)["prediction"]
    assert passed["status"] == "pass" and len(passed["forecast"]) == 5
    assert passed["validation"]["future_sessions_fabricated"] is False
    failed_payload = copy.deepcopy(frozen)
    failed_payload["quality"]["prediction_usable"] = False
    failed = research.build_research(chart, failed_payload)["prediction"]
    assert failed["status"] == "fail"
    assert len(failed["forecast"]) == 5 and len(failed["samples"]) == 8
    unavailable = research.build_research(chart, {"symbol": "000001.SZ", "status": "unavailable", "reason": "模型缺失"})["prediction"]
    assert unavailable["status"] == "unavailable" and unavailable["forecast"] == []
    not_executed = research.build_research(chart)["prediction"]
    assert not_executed["status"] == "not_executed" and not_executed["forecast"] == []


def test_prediction_cannot_invent_dates_change_cutoff_or_contradict_samples():
    chart = payload()
    wrong_date = prediction(chart)
    wrong_date["identity"]["future_dates"] = []
    with pytest.raises(ValueError, match="交易日历"):
        research.build_research(chart, wrong_date)
    wrong_close = prediction(chart)
    wrong_close["input"]["last_close"] += 1
    with pytest.raises(ValueError, match="末收盘"):
        research.build_research(chart, wrong_close)
    wrong_quantile = prediction(chart)
    wrong_quantile["forecast"][0]["close_p90"] += 1
    with pytest.raises(ValueError, match="分位数"):
        research.build_research(chart, wrong_quantile)
    wrong_fraction = prediction(chart)
    wrong_fraction["quality"]["valid_fraction"] = .5
    with pytest.raises(ValueError, match="有效率"):
        research.build_research(chart, wrong_fraction)
    wrong_mask = prediction(chart)
    wrong_mask["samples"][0][0][1] = 0
    with pytest.raises(ValueError, match="样本有效性"):
        research.build_research(chart, wrong_mask)


def test_attach_preserves_original_ledger_and_marks_bad_research_unavailable():
    chart = payload(strategies=[{"events": [{"stage": "fill", "price": 12.34}]}])
    original = copy.deepcopy(chart)
    result = research.attach(chart)
    assert result["strategies"] == original["strategies"]
    assert result["bars"] == original["bars"]
    assert result["research"]["status"] == "available"
    broken = payload(bars=[])
    result = research.attach(broken)
    assert result["research"]["status"] == "unavailable"
    assert result["research"]["prediction"]["status"] == "unavailable"


def test_invalid_prediction_keeps_derived_history_visible():
    chart = payload()
    broken = prediction(chart)
    broken["identity"]["future_dates"] = []
    chart["research_prediction"] = broken
    result = research.attach(chart)
    assert result["research"]["status"] == "available"
    assert result["research"]["prediction"]["status"] == "unavailable"
    assert len(result["research"]["layers"]["frequencies"]["日线"]["bars"]) == 90
    assert result["research"]["layers"]["frequencies"]["日线"]["pens"]
    assert any("预测" in warning for warning in result["warnings"])
