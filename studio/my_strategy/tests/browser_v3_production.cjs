/* Read-only smoke test for the pinned V3 workbench. Only changes this isolated browser's local watchlist. */
const { chromium } = require(process.env.KHQUANT_PLAYWRIGHT_MODULE || "playwright");
const assert = require("node:assert/strict");
const dir = process.env.KHQUANT_V3_SCREENSHOTS;
const origin = process.argv[2] || "http://127.0.0.1:8129";
(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.KHQUANT_CHROMIUM_EXECUTABLE,
  });
  const failures = [];
  try {
    const page = await browser.newPage();
    page.on("pageerror", (e) => failures.push(e.message));
    page.on("response", (r) => {
      if (!r.ok()) failures.push([r.status(), r.url()]);
    });
    await page.goto(origin + "/#daily");
    const routes = await page
      .locator("[data-page]")
      .evaluateAll((list) => list.filter((x) => x.tagName === "A").map((x) => x.dataset.page));
    assert.equal(routes.length, 15);
    for (const width of [1360, 390]) {
      await page.setViewportSize({ width, height: width > 800 ? 900 : 844 });
      const tabs = [
        "expert?tab=lifecycle",
        "adaptive?tab=stock",
        "expert?tab=evaluation",
        "expert?tab=training",
        "expert?tab=history",
        "adaptive?tab=weights",
        "adaptive?tab=observations",
        "expert?tab=history&run=anchor",
        "backtest?tab=custom",
        "adaptive?tab=recipes",
        "expert?tab=evolution",
      ];
      for (const route of [...routes, ...tabs]) {
        await page.goto(origin + "/#" + route);
        await page.waitForFunction(
          ([s]) =>
            location.hash === "#" + s &&
            document.querySelector("#view").getAttribute("aria-busy") === "false" &&
            ["error", s.split("?")[0]].includes(document.querySelector("#view").dataset.page),
          [route],
          { timeout: 18000 },
        );
        const bad = (await page.locator("#view").getAttribute("data-page")) === "error";
        if (bad) failures.push([route, await page.locator("#view").innerText()]);
        const issue = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
        if (issue) failures.push([width, route, "viewport overflow"]);
        if (
          dir &&
          ["daily", "expert?tab=lifecycle", "adaptive?tab=stock", "intent", "backtest"].includes(route)
        )
          await page.screenshot({ path: dir + "/" + width + "-" + route.split("?")[0] + ".png" });
      }
      console.log(width, routes.length + tabs.length, "routes", JSON.stringify(failures));
    }
    if (!failures.length) {
      await page.goto(origin + "/#stock-chart");
      await page.locator("[data-watch]").first().click();
      await page.waitForSelector('[data-watch]:has-text("取消自选")');
      await page.goto(origin + "/#watch");
      await page.waitForSelector("#view[data-page=watch] [data-watch]");
      await page.goto(origin + "/#backtest");
      await page.locator("select[data-p=cost]").selectOption("stress");
      await page.waitForSelector(
        "#view[data-page=backtest][aria-busy=false] select[data-p=cost] option[value=stress]:checked",
        { state: "attached" },
      );
      await page.locator("#theme").click();
      assert(await page.locator("html").evaluate((x) => x.classList.contains("dark")));
    }
    assert.deepEqual(failures, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
