from datetime import date
import json

import pandas as pd
import pytest

from my_strategy.research_workbench import calendar_renewal as calendar, expert_full_rag_confirmation as confirm


def notice(year=2026):
    items = [("元旦", "1月1日", "1月3日", "1月5日"), ("春节", "2月15日", "2月23日", "2月24日"),
             ("清明节", "4月4日", "4月6日", "4月7日"), ("劳动节", "5月1日", "5月5日", "5月6日"),
             ("端午节", "6月19日", "6月21日", "6月22日"), ("中秋节", "9月25日", "9月27日", "9月28日"),
             ("国庆节", "10月1日", "10月7日", "10月8日")]
    return f"<strong>{year}年休市安排</strong><table>" + "".join(
        f"<tr><td>{name}：</td><td>{first}至{last}休市，{opened}起照常开市。</td></tr>"
        for name, first, last, opened in items) + "</table>"


def test_only_complete_published_next_year_can_extend(tmp_path):
    old = tmp_path / "calendar_20251231.csv"
    original = b"date,is_trading_day\n2025-12-31,1\n"
    old.write_bytes(original)
    assert calendar.extend(old, notice(2025), date(2025, 12, 12)) == old
    for bad in (notice().replace("中秋节", ""), notice().replace("1月5日", "1月6日"),
                notice().replace("端午节", "未知节日"), notice().replace("10月7日", "13月1日")):
        with pytest.raises(ValueError):
            calendar.extend(old, bad, date(2025, 12, 12))
    updated = calendar.extend(old, notice(), date(2025, 12, 12))
    assert updated != old and old.read_bytes() == original and updated.read_bytes().startswith(original)
    assert calendar.current(old) == updated
    assert calendar.extend(updated, notice(), date(2026, 1, 3)) == updated
    data = pd.read_csv(updated)
    assert data.loc[data.is_trading_day.eq(1), "date"].iloc[1] == "2026-01-05"
    metadata = json.loads(updated.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["sources"] == [calendar.SOURCE]
    updated.write_bytes(updated.read_bytes().replace(b"2025-12-31,1", b"2025-12-31,0"))
    with pytest.raises(ValueError):
        calendar.current(old)


def test_calendar_shortfall_does_not_count_as_observation(monkeypatch):
    record = {"run_id": "test", "first_session": "2026-12-14", "confirmation_sessions": 20}
    sessions = pd.bdate_range("2026-12-14", periods=14)
    monkeypatch.setattr(confirm, "trading_sessions", lambda: sessions)
    assert "还缺 6" in confirm.calendar_warning(record)
    assert confirm._state(record, [], "waiting")["observed_sessions"] == 0
    sessions = sessions.append(pd.bdate_range("2027-01-04", periods=6))
    assert not confirm.calendar_warning(record)
    assert confirm._state(record, [], "waiting")["observed_sessions"] == 0
