// Read-only end-to-end checks against the isolated V3 workbench and its pinned recap.
const { chromium } = require(process.env.KHQUANT_PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const origin = process.argv[2] || "http://127.0.0.1:8129";
const dir = process.env.KHQUANT_V3_SCREENSHOTS;

(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.KHQUANT_CHROMIUM_EXECUTABLE,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1374, height: 1080 } });
    const errors = [];
    const l = (s) => page.locator(s);
    const choice = (k, v) => l(`[data-vr-choice="${k}"][value="${v}"]`);
    const select = (k, v) => l(`[data-vr-select="${k}"]`).selectOption(v);
    const click = (k) => l(`[data-vr-click="${k}"]`).click();
    const response = (path) =>
      page.waitForResponse((r) => new URL(r.url()).pathname === "/api/v3/" + path).then((r) => r.json());
    const layout = async (name) => {
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1),
        name,
      );
      if (dir) await page.screenshot({ path: dir + "/recap-" + name + ".png" });
    };
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("response", (r) => {
      if (!r.ok()) errors.push([r.status(), r.url()]);
    });
    page.on("request", (r) => {
      if (r.method() !== "GET") errors.push([r.method(), r.url()]);
    });
    const recap = response("recap"),
      day = response("recap-day");
    await page.goto(origin + "/#recap");
    const summary = await recap;
    assert.equal(summary.status, "completed");
    const latest = summary.daily.at(-1).date;
    const p = await day;
    assert.equal(p.book, "replay");
    await l("#vr-list tbody").waitFor();
    assert.equal(await l("#vr3").getAttribute("data-day"), latest);
    assert.equal(await l("#vr-panels .vr-chart").count(), 3);
    assert.equal(await l("#vr-records tbody tr").count(), summary.daily.length);
    assert.equal(await l("#vr-list tbody tr").count(), Math.min(20, p.ranked));
    assert.doesNotMatch(await l("#vr3").innerText(), /连续账本|原始账本|接入前收益/);
    const curve = () => l(".vr-main-chart path").first().getAttribute("d");
    const original = await curve();
    await layout("desktop");
    const leader = p.stocks.find((x) => x.rank === 1);
    await l("#vr-search").fill(leader.stock);
    assert.equal(await l("#vr-list tbody tr").count(), 1);
    assert.ok((await l("#vr-list a").first().getAttribute("href")).includes("focus=" + latest));
    await click("reset");
    await select("limit", "100");
    await click("later");
    assert.equal(await l("#vr-list tbody tr").count(), 50);
    await click("reset");
    await select("filter", "industry");
    assert.match(await l("#vr-list tbody tr").first().locator("td").nth(5).innerText(), /· 1$/);
    await choice("category", "buy").click();
    assert.equal(
      await l("#vr-list tbody tr").count(),
      p.stocks.filter((s) => s.warning === "normal" && ["买入", "加仓"].includes(s.action)).length,
    );
    if (await choice("book", "account").count()) {
      const plan = await l("#vr-formal").innerText();
      assert.match(plan, /正式模拟计划/);
      const held = response("recap-day");
      await choice("book", "account").click();
      const a = await held;
      await l("#vr-list").waitFor();
      assert.equal(a.book, "account");
      await choice("category", "sell").click();
      assert.equal(
        await l("#vr-list tbody tr").count(),
        a.stocks.filter((s) => ["卖出", "减仓"].includes(s.action)).length,
      );
      assert.equal(await l("#vr-formal").innerText(), plan);
      assert.equal(await curve(), original);
      await layout("account");
    }
    const evidence = summary.orders.find((o) => o.warning_close !== "normal" && o.side === "BUY");
    if (evidence) {
      const prior = response("recap-day");
      await l("[data-vr-date=day]").fill(evidence.signal_date);
      const old = await prior;
      await l("#vr-list").waitFor();
      assert.equal(old.book, "replay");
      await choice("category", "buy").click();
      const safe = old.stocks.filter((s) => s.warning === "normal" && ["买入", "加仓"].includes(s.action));
      assert.equal(await l("#vr-list tbody tr").count(), safe.length);
      assert.equal(await l("#vr-list .vr-limit").count(), 0);
      await choice("category", "blocked").click();
      await l("#vr-search").fill(evidence.stock);
      assert.equal(await l("#vr-list tbody tr").count(), 1);
      assert.match(await l("#vr-list").innerText(), /受限/);
      await click("reset");
      await click("last");
      await l("#vr-list").waitFor();
    }
    await click("before");
    await l("#vr-list").waitFor();
    assert.equal(await choice("book", "account").count(), 0);
    assert.equal(await l("#vr-formal").innerText(), "");
    const kept = await l("#vr3").getAttribute("data-day");
    await l("[data-vr-date=start]").fill(latest);
    await l("[data-vr-date=end]").fill(summary.daily[0].date);
    await click("apply");
    assert.match(await l("#vr-message").innerText(), /有效区间/);
    assert.equal(await l("#vr3").getAttribute("data-day"), kept);
    await choice("range", "20").click();
    assert.equal(await l("#vr-records tbody tr").count(), 20);
    await choice("mode", "net").click();
    await select("roll", "5");
    await choice("range", "all").click();
    await l(".vr-main-chart .vr-chart").click({ position: { x: 0, y: 12 } });
    await l("#vr-list").waitFor();
    assert.equal(await l("#vr3").getAttribute("data-day"), summary.daily[0].date);
    assert.match(await l("#vr-market").innerText(), /没有可用评分/);
    await click("after");
    await l("#vr-list").waitFor();
    await choice("journal", "decisions").click();
    assert.equal(await l("#vr-records tbody tr").count(), summary.daily.filter((x) => x.rebalance).length);
    await choice("journal", "tickets").click();
    assert.equal(await l("#vr-records tbody tr").count(), summary.orders.length);
    await choice("journal", "contribution").click();
    assert.match(await l("#vr-records").innerText(), /回放盈亏/);
    const results = response("recap-outcomes");
    await choice("journal", "outcome").click();
    const outcomes = await results;
    await choice("horizon", "20").click();
    assert.equal(
      await l("#vr-records tbody").first().locator("tr").count(),
      outcomes.groups.filter((g) => g.horizon === 20).length,
    );
    assert.ok(outcomes.history.every((r) => r.date <= outcomes.date));
    await click("last");
    await l("#vr-list").waitFor();
    await l("#vr-records .vr-returns").waitFor();
    assert.match(await l("#vr-records").innerText(), /待验证/);
    const chosen = response("recap-day");
    await page.goto(origin + "/#recap?tab=outcomes&stock=" + leader.stock + "&day=" + latest);
    await chosen;
    await l("#vr-records .vr-returns").waitFor();
    await l("#vr-list tbody").waitFor();
    assert.equal(await l("#vr-search").inputValue(), leader.stock);
    assert.equal(await l("#vr-list tbody tr").count(), 1);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.evaluate(() => {
      document.documentElement.classList.add("dark");
      window.scrollTo(0, 0);
    });
    await layout("mobile");
    await l("#vr-picks").scrollIntoViewIfNeeded();
    await layout("mobile-picks");
    await l("#vr-journal").scrollIntoViewIfNeeded();
    await layout("mobile-outcomes");
    if (await choice("book", "account").count()) {
      const trial = response("recap-day");
      await page.goto(origin + "/#recap?tab=sell&book=account");
      assert.equal((await trial).book, "account");
      await l("#vr-list").waitFor();
      assert.equal(await choice("category", "sell").getAttribute("aria-pressed"), "true");
      const alternative = response("recap-day");
      await select("arm", summary.arm === "V3-10" ? "V3-14" : "V3-10");
      const viewed = await alternative;
      assert.equal(viewed.book, "replay");
      await l("#vr-list").waitFor();
      assert.equal(await choice("book", "account").count(), 0);
      const stress = response("recap-day");
      await select("cost", "stress");
      assert.equal((await stress).cost, "stress");
      await l("#vr-list").waitFor();
    }
    assert.deepEqual(errors, []);
    console.log("V3 recap OK", summary.arm, summary.daily.length, latest, p.ranked);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
