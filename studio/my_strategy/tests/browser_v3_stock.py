"""Read-only integration checks against the local pinned V3 workbench and its actual archives."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


def _response(page, endpoint):
    return page.expect_response(lambda r: urlsplit(r.url).path == "/api/v3/" + endpoint)


def _select_day(page, day):
    picker = page.locator("#vx-date")
    picker.fill(day)
    picker.dispatch_event("change")
    expect(picker).to_have_value(day)
    expect(page.locator("#vx-features")).to_contain_text(day)


def _closes(page, data):
    find = page.locator
    rows = {row["date"]: row for row in data["history"]}
    assert len(rows) == len(data["history"])
    prices = {"001205.SZ": ("11.50", "11.36"), "000001.SZ": ("12.08", "12.14")}
    for i, (day, on_time, title) in enumerate(
        [("2026-12-28", False, "收盘复算 · 不计前向"), ("2026-12-29", True, "收盘评分")]
    ):
        if day > data["end"]:
            assert day not in rows
            continue
        row = rows[day]
        assert row["fold"] == "live" and row["on_time"] is on_time
        assert row["verified"] and row["rank"] > 0
        _select_day(page, day)
        expect(find("#vx-features")).to_contain_text(title)
        expect(find("#vx-read strong").nth(0)).to_have_text(prices[data["stock"]][i])
        expect(find("#vx-read strong").nth(1)).to_have_text(f"{row['score']:.4f}")
        if on_time:
            expect(find("#vx-features")).not_to_contain_text("不计前向")
    find('[data-step="last"]').click()
    expect(find("#vx-date")).to_have_value(data["end"])


def _history(page, folder, width, initial):
    find = page.locator
    find('#vx-history a[href^="#market?tab=history"]').click()
    expect(find("#vh-rows")).to_be_visible()
    expect(find('#vh [data-vh="day"] option')).to_have_count(148)
    expect(find('#vh [data-vh="arm"] option')).to_have_count(14)
    expect(find("#vh")).to_contain_text("事后复算 · 只读")
    expect(find("#vh")).to_contain_text("不计入模拟账户、前向观察或策略晋级")
    day = "2026-05-25"
    with _response(page, "history-scores") as res:
        find('[data-vh="day"]').select_option(day)
    data = res.value.json()
    assert data["run_id"] == initial["retrospective"]["run_id"]
    assert (
        data["available"]
        and data["research_only"]
        and not data["on_time"]
        and not data["publication_allowed"]
    )
    assert data["start"] == data["day"] == day and data["end"] == "2026-12-25"
    assert data["sessions"] == len(data["days"]) == 148
    assert data["parity"]["verified"] and data["parity"]["rank_mismatches"] == 0
    assert len(data["stocks"]) == data["days"][0]["expected"]
    assert data["replay"]["research_only"] and not data["replay"]["forward"]
    assert len(data["replay"]["arms"]) == 14
    expect(find("#vh")).to_have_attribute("data-day", day)
    find('[data-vh-page="1"]').click()
    expect(find("#vh-rows tbody tr").first.locator("td").nth(1)).to_have_text("51")
    for symbol, arm in [("001205.SZ", "V3-14"), ("000001.SZ", "V3-10")]:
        if find('[data-vh="arm"]').input_value() != arm:
            find('[data-vh="arm"]').select_option(arm)
        expect(find("#vh")).to_have_attribute("data-arm", arm)
        find("[data-vh-search]").fill(symbol)
        item = next(r for r in data["stocks"] if r["stock"] == symbol)
        expect(find("#vh-rows tbody tr")).to_have_count(1)
        cells = find("#vh-rows tbody td")
        expect(cells.nth(1)).to_have_text(f"{item['ranks'][arm]:,.0f}")
        expect(cells.nth(2)).to_have_text(f"{item[arm] * 100:.2f}")
        link = cells.first.locator("a")
        expect(link).to_have_attribute("href", f"#stock-chart?stock={symbol}&focus={day}&arm={arm}")
        if symbol == "001205.SZ":
            row = next(r for r in initial["history"] if r["date"] == day)
            assert row["rank"] == item["ranks"][arm] and abs(item[arm] - row["score"]) < 1e-8
    page.screenshot(path=folder / f"{width}-history.png")
    with _response(page, "stock") as res:
        link.click()
    detail = res.value.json()
    assert detail["arm"] == "V3-10" and detail["stock"] == "000001.SZ"
    assert detail["retrospective"]["run_id"] == data["run_id"]
    row = next(r for r in detail["history"] if r["date"] == day)
    assert row["fold"] == "backfill" and row["on_time"] is False and row["verified"]
    assert row["rank"] == item["ranks"][arm] and abs(item[arm] - row["score"]) < 1e-8
    expect(find("#vx-date")).to_have_value(day)
    expect(find("#vx-features")).to_contain_text("历史补算 · 不计前向")
    expect(find("#v3-structure [data-price]")).to_contain_text(day)
    expect(find("#vx-read strong").nth(0)).to_have_text("10.68")
    expect(find("#vx-read strong").nth(1)).to_have_text(f"{row['score']:.4f}")
    _closes(page, detail)
    page.go_back()
    expect(find("#vh")).to_have_attribute("data-day", day)
    expect(find("#vh")).to_have_attribute("data-arm", "V3-10")
    with _response(page, "history-replay") as res:
        find(".vh-nav").get_by_text("组合复盘").click()
    replay = res.value.json()
    assert replay["arm"] == "V3-10" and replay["source_history"] == data["run_id"]
    assert len(replay["daily"]) == 148 and len(replay["decision_sessions"]) == 11
    assert replay["trades"] and all(t["signal_date"] < t["date"] for t in replay["trades"])
    expect(find("#vh")).to_contain_text("独立回放 · 双倍成本")
    expect(find("#vh")).to_contain_text("本日收盘无持仓")
    find('[data-vh="day"]').select_option("2026-05-26")
    expect(find("#vh")).to_have_attribute("data-day", "2026-05-26")
    expect(find("#vh")).to_contain_text("当日持仓 · 2026-05-26")
    expect(find("#vh")).not_to_contain_text("本日收盘无持仓")
    expect(find("#vh")).to_contain_text("区间成交账 · V3-10")
    page.screenshot(path=folder / f"{width}-history-replay.png")
    find(".vh-nav").get_by_text("行情质量").click()
    expect(find("#vh")).to_contain_text("逐日核验明细")
    daily = find("#vh table").filter(has_text="V3-14 评分")
    expect(daily.locator("tbody tr")).to_have_count(148)
    if data.get("evidence"):
        expect(find("#vh")).to_contain_text("历史风险警示")
        comparison = find("#vh table").filter(has_text="研究口径")
        expect(comparison.locator("tbody tr")).to_have_count(6)
        assert data["evidence"]["sessions"] == 627
        assert all(r["warning"]["research_only"] for r in data["stocks"])
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    daily.get_by_text(day, exact=True).click()
    expect(find("#vh")).to_have_attribute("data-day", day)
    expect(find("[data-vh-search]")).to_be_visible()
    expect(find("#vh")).to_have_attribute("data-arm", "V3-10")


def _charts(page, data, folder, width):
    find = page.locator
    sessions = data["sessions"]
    rows = {v["date"]: v for v in data["history"]}
    day = next(d for d in reversed(sessions) if rows.get(d, {}).get("industry_rank"))
    row = rows[day]
    _select_day(page, day)
    expect(find("#vx-day-index")).to_have_text(day)
    expect(find("#vx-daily [aria-current=date]")).to_have_text(day)
    expect(find("#vx-recap")).to_have_attribute(
        "href", f"#recap?day={day}&arm={data['arm']}&stock={data['stock']}"
    )
    expect(find("#vx-analysis-plot")).to_be_visible()
    expect(find('[data-val="pool"]')).to_have_text(f"{row['rank'] / row['pool_size']:.2%}")
    find('[data-vx-option="scale"]').select_option("raw")
    expect(find('[data-val="pool"]')).to_have_text(f"{row['rank']:,}")
    expect(find('[data-val="sector"]')).to_have_text(f"{row['industry_rank']:,}")
    find('[data-vx-option="threshold"]').select_option("20")
    expect(find("#vx-analysis-plot [data-guide]")).to_be_attached()
    find('[data-series="sector"]').uncheck()
    expect(find('[data-line="sector"]')).to_be_hidden()
    find('[data-series="sector"]').check()
    find('[data-vx-option="scale"]').select_option("relative")
    find('[data-vx-option="threshold"]').select_option("10%")
    find("#vx-history").screenshot(path=folder / f"{width}-rank.png")
    # A pointer on the secondary plot must update both cursors, the table and the date control.
    plot = find("#vx-analysis-plot")
    plot.hover()
    middle = find("#vx-date").input_value()
    assert sessions[0] < middle < sessions[-1]
    expect(find("#vx-day-index")).to_have_text(middle)
    assert find("#vx-cursor").get_attribute("x1") == find("#vx-analysis-cursor").get_attribute("x1")
    plot.click(position={"x": 4, "y": 20})
    expect(find("#vx-date")).to_have_value(sessions[0])
    find('[data-panel="weight"]').click()
    _select_day(page, day)
    expect(find('[data-val="w_knn"]')).to_have_text(f"{row['weights']['knn']:.2%}")
    find('[data-vx-option="chart"]').select_option("area")
    expect(find("#vx-analysis-plot [data-line]")).to_have_count(4)
    expect(find('#vx-analysis-plot path[opacity=".67"]')).to_have_count(4)
    for key in ("factors", "change", "shift"):
        find(f'[data-panel="{key}"]').click()
        expect(find(f'[data-panel="{key}"]')).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if key == "factors":
            expect(find("#vx-analysis [data-series]")).to_have_count(8)
        elif key == "change":
            expect(find("#vx-analysis [data-series]")).to_have_count(4)
            if "2026-05-25" in rows:
                _select_day(page, "2026-05-25")
                expect(find('[data-val="delta5"]')).to_have_text("—")
        else:
            find('[data-vx-option="period"]').select_option("10")
            expect(find("#vx-streak")).not_to_be_empty()
    find('[data-panel="rank"]').click()
    _select_day(page, data["as_of"])


def check(page, port: int, folder: Path, width: int, history_mode: str = "auto") -> None:
    page.set_viewport_size({"width": width, "height": 940})
    root = f"http://127.0.0.1:{port}/#stock-chart?stock="
    find = page.locator

    def visit(symbol):
        with _response(page, "stock") as response:
            page.goto(root + symbol)
        data = response.value.json()
        assert data["stock"] == symbol.split("&")[0]
        page.wait_for_load_state("networkidle")
        find("#vx-read").wait_for()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        return data

    initial = visit("001205.SZ")
    has_history = initial.get("retrospective") is not None
    if history_mode != "auto":
        assert has_history == (history_mode == "required"), (history_mode, initial.get("retrospective"))
    if has_history:
        assert initial["as_of"] >= "2026-12-29"
        rows = [r for r in initial["history"] if r["fold"] == "backfill"]
        assert len(rows) == 148 and rows[0]["date"] == "2026-05-25" and rows[-1]["date"] == "2026-12-25"
        assert all(r["on_time"] is False and r["origin"] == "historical_backfill" for r in rows)
        expect(find("#vx-history")).to_contain_text("148 日为历史补算")
    else:
        assert not any(r["fold"] == "backfill" for r in initial["history"])
    expect(find("#vx-features")).to_contain_text("三位专家")
    expect(find("#vx-cases table").first.locator("tbody tr")).to_have_count(12)
    today = find("#vx-date").input_value()
    assert today == initial["as_of"] and today >= "2026-12-28"
    page.screenshot(path=folder / f"{width}-scores.png")
    if today == "2026-12-28":
        expect(find("#vx-features")).to_contain_text("收盘复算")
    _closes(page, initial)
    _charts(page, initial, folder, width)
    find("#vx-daily summary").click()
    daily = find("#vx-daily button")
    daily.nth(1).click()
    expect(find("#vx-date")).to_have_value(daily.nth(1).inner_text())
    find("#vx-daily summary").click()
    find('[data-step="last"]').click()
    find('[data-step="-1"]').click()
    assert find("#vx-date").input_value() < today
    find('[data-step="last"]').click()
    expect(find("#vx-date")).to_have_value(today)
    find('[data-series="knn"]').uncheck()
    expect(find('[data-line="knn"]')).to_be_hidden()
    find('[data-series="knn"]').check()
    find('[data-jump="structure"]').first.click()
    chart = find("#stock-research-svg")
    expect(chart).to_be_visible()
    for frequency in ["周线", "月线", "日线"]:
        choice = find(f'[data-stock-frequency="{frequency}"]')
        choice.click()
        expect(choice).to_have_attribute("aria-pressed", "true")
    for layer in ["ma", "boll", "chips", "fractals", "divergences"]:
        find(f'[data-research-layer="{layer}"]').check()
    expect(find("#stock-research-chip-profile")).to_be_visible()
    find('[data-stock-window="20"]').click()
    find('[data-research-layer="chips"]').uncheck()
    find("#vx-structure").evaluate("(el)=>el.scrollIntoView()")
    page.screenshot(path=folder / f"{width}-chart.png")
    find('[data-stock-window="all"]').click()
    expect(find('[data-fill="replay"]').first).to_be_attached()
    find('[data-research-tab="vs-history"]').click()
    expect(find("#vs-history")).to_be_visible()
    _select_day(page, "2026-05-29")
    if has_history:
        expect(find("#vx-features")).to_contain_text("历史补算 · 不计前向")
        expect(find("#vx-features")).to_contain_text("贡献已核对")
        expect(find("#vx-read strong").first).to_have_text("13.84")
    else:
        expect(find("#vx-features")).to_contain_text("没有封存评分")
    find("#vx-date").fill("2025-10-13")
    find("#vx-date").dispatch_event("change")
    expect(find("#vx-features")).to_contain_text("验证回测")
    expect(find("#vx-features details tbody tr")).to_have_count(24)
    expect(find("#vx-cases")).to_contain_text("同股历史校准")
    find("#vx-features").evaluate("(el)=>el.scrollIntoView()")
    page.screenshot(path=folder / f"{width}-contributions.png")
    find("#theme").click()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    find("#theme").click()
    if port == 8129:
        expect(find("#vx-replay button")).to_be_disabled()
    else:
        expect(find("#vx-replay button")).to_be_enabled()
    if width >= 1000:
        find('#vx-window input[name="end"]').fill("2026-05-22")
        find("#vx-window button").first.click()
        expect(find("#vx-date")).to_have_value("2026-05-22", timeout=18000)
        expect(find("#vx-actions")).to_contain_text("历史区间")
        find('[aria-label="评分策略"]').select_option("V3-10")
        expect(find("#vx-read")).to_contain_text("V3-10 评分", timeout=18000)
        find("#vx-search input").fill("平安银行")
        find("#vx-search button").click()
        expect(find(".vx-toolbar h2")).to_contain_text("000001.SZ", timeout=18000)
        visit("000610.SZ&end=2026-12-25")
        expect(find("#vx-read")).to_contain_text("无核验收盘")
        expect(find("#v3-structure [data-price]")).to_contain_text("2026-12-25")
        visit("002168.SZ")
        expect(find("#vx-actions")).to_contain_text("连续账户 · 交接前")
        expect(find("#vx-actions")).to_contain_text("模拟持股")
        segment = visit("000001.SZ&start=2026-05-25&end=2026-06-10")
        if has_history:
            assert len(segment["history"]) == len(segment["sessions"]) == 13
            assert all(r["fold"] == "backfill" for r in segment["history"])
            expect(find("#vx-features")).to_contain_text("历史补算 · 不计前向")
            expect(find("#vx-read strong").first).to_have_text("11.32")
            _select_day(page, "2026-05-25")
            expect(find("#vx-features")).to_contain_text("贡献已核对")
        else:
            assert not segment["history"]
            expect(find("#vx-read")).to_contain_text("没有封存评分")
        expect(find("#vx-structure")).not_to_be_empty()
    if has_history:
        if width >= 1000:
            visit("001205.SZ")
        _history(page, folder, width, initial)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, choices=[8129, 8124], default=8129)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chrome")
    p.add_argument("--history", choices=["auto", "required", "absent"], default="auto")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=args.chrome)
        errors = []
        try:
            for width in [1360, 390]:
                page = browser.new_page()
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on("response", lambda r: errors.append((r.status, r.url)) if not r.ok else None)
                page.set_default_timeout(18000)
                try:
                    check(page, args.port, args.output, width, args.history)
                    print(width, "stock interactions passed", flush=True)
                except Exception:
                    print(errors, page.locator("#view").inner_text()[:340], flush=True)
                    page.screenshot(path=args.output / f"{width}-failed.png")
                    raise
                finally:
                    page.close()
            assert not errors, errors
        finally:
            browser.close()


if __name__ == "__main__":
    main()
