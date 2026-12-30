/* End-to-end check of the real frontend against the real backend.
   Start the app first, then: npm run e2e            (BASE_URL defaults to http://localhost:8000)
   Set SHOTS=<folder> to save a screenshot of every page. */
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

const BASE = process.env.BASE_URL || "http://localhost:8000", SHOTS = process.env.SHOTS;
let passed = 0;
const check = async (name, fn) => { await fn(); passed += 1; console.log("  ok  " + name); };

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 900 }, colorScheme: "light", deviceScaleFactor: Number(process.env.SCALE || 1) });
  const problems = [];
  page.on("console", (m) => m.type() === "error" && !m.text().includes("422") && problems.push(m.text()));
  page.on("pageerror", (e) => problems.push(e.message));
  const shot = async (name) => { await layoutOk(); if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, fullPage: true }); };
  const ready = async () => { await page.waitForLoadState("networkidle"); await page.waitForFunction(() => ![...document.querySelectorAll("[role=status]")].some((e) => e.textContent.startsWith("Loading"))); };
  // Every top-level block must fill the content column; catches collapsed or clipped layouts
  const layoutOk = async () => {
    const bad = await page.evaluate(() => { const m = document.querySelector("main"), w = m.clientWidth - parseFloat(getComputedStyle(m).paddingLeft) * 2;
      return [...m.children].filter((e) => e.getBoundingClientRect().width < w * 0.95).map((e) => e.className); });
    assert.deepEqual(bad, [], "blocks narrower than the page");
  };
  const visible = (t) => page.getByText(t, { exact: false }).first().waitFor({ timeout: 8000 });

  await check("overview shows the API's own totals", async () => {
    await page.goto(BASE); await ready();
    const s = await (await page.request.get(BASE + "/api/portfolio/summary")).json();
    await visible(s.loans.toLocaleString("en-US")); await visible((s.default_rate * 100).toFixed(1) + "%"); await visible("Segments that need investigation"); await shot("overview");
  });

  let shownPd;
  await check("assessment form scores a borrower and saves it", async () => {
    await page.getByRole("link", { name: "Credit assessment" }).click(); await visible("Borrower and loan");
    await page.getByRole("button", { name: "Higher risk" }).click();
    const [res] = await Promise.all([page.waitForResponse((r) => r.url().endsWith("/api/predict")), page.getByRole("button", { name: "Assess risk" }).click()]);
    const body = await res.json(); shownPd = await page.getByTestId("pd").textContent();
    assert.equal(shownPd, (body.result.probability_of_default * 100).toFixed(1) + "%"); assert.equal(body.result.risk_category, "High");
    await visible("Refer to a senior analyst"); await ready(); await shot("assessment");
  });

  await check("server validation errors are shown to the user", async () => {
    await page.fill("[name=open_acc]", "50"); await page.getByRole("button", { name: "Assess risk" }).click(); await visible("open_acc cannot exceed total_acc");
  });

  await check("explanation page shows the same PD and SHAP bars", async () => {
    await page.getByRole("link", { name: "See full explanation" }).click(); await visible("What moved this estimate"); await ready();
    assert.equal(await page.getByTestId("pd").textContent(), shownPd); assert.ok((await page.locator(".shap .bar").count()) >= 10); await shot("explain-borrower");
  });

  await check("report downloads", async () => {
    const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Download report" }).click()]);
    assert.match(file.suggestedFilename(), /^credit-risk-report-\d+\.md$/);
  });

  await check("selected borrower carries over to the assistant", async () => {
    await page.getByRole("link", { name: "AI credit analyst" }).click(); await visible("Questions to try");
    await page.getByRole("button", { name: "Why did this borrower get this estimate?" }).click(); await page.locator(".msg.assistant").first().waitFor(); assert.ok((await page.locator(".msg.assistant").first().textContent()).includes(shownPd));
    await page.fill("[aria-label='Your question']", "What is the default rate by income group?"); await page.getByRole("button", { name: "Send" }).click();
    await page.locator(".msg.assistant table").first().waitFor(); await shot("assistant");
  });

  await check("sample borrower shows its recorded outcome", async () => {
    await page.goto(BASE + "/explain"); await ready(); await page.locator("tbody button").first().click(); await visible("What happened"); await ready();
  });

  await check("global SHAP view and feature picker work", async () => {
    await page.getByRole("tab", { name: "Whole model" }).click(); await visible("Most influential features"); assert.ok((await page.locator("circle").count()) > 1000);
    await page.selectOption("select", "dti"); await visible("Effect of debt-to-income ratio on risk"); await shot("explain-global");
  });

  await check("portfolio filters change the numbers", async () => {
    await page.goto(BASE + "/portfolio"); await ready(); await shot("portfolio"); const before = await page.locator(".tile .value").first().textContent();
    await page.selectOption("select >> nth=0", "60"); await ready(); await page.waitForFunction((b) => document.querySelector(".tile .value").textContent !== b, before);
    await page.selectOption("select >> nth=1", "2017"); await visible("Not yet known");
  });

  await check("loss, segment and drift tabs load", async () => {
    await page.getByRole("tab", { name: "Expected loss" }).click(); await ready(); await visible("Realised loss");
    await page.locator("input[type=range]").nth(1).fill("0.5"); await visible("LGD assumed"); await shot("loss");
    await page.getByRole("tab", { name: "Borrower segments" }).click(); await ready(); await visible("How the segments were made"); await shot("segments");
    await page.getByRole("tab", { name: "Drift monitoring" }).click(); await ready(); await visible("Population shift since training"); await shot("drift");
  });

  await check("model pages load and charts have a table view", async () => {
    await page.goto(BASE + "/models"); await ready(); await visible("Confusion matrix"); await shot("models");
    await page.getByRole("button", { name: "Table" }).first().click(); await visible("False positive rate");
    await page.getByRole("tab", { name: "Fairness" }).click(); await ready(); await visible("Age and sex audit"); await shot("fairness");
    await page.getByRole("tab", { name: "Data and design" }).click(); await ready(); await visible("Design choices tested"); await shot("data");
  });

  await check("dark theme and phone width have no sideways overflow", async () => {
    await page.getByRole("button", { name: "Dark theme" }).click(); await page.goto(BASE); await ready(); await shot("overview-dark"); await page.setViewportSize({ width: 390, height: 844 });
    for (const p of ["/", "/assess", "/explain", "/portfolio", "/portfolio?tab=loss", "/models", "/models?tab=fairness", "/analyst"]) {
      await page.goto(BASE + p); await ready();
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth); assert.ok(over <= 1, `${p} overflows by ${over}px`);
    }
    await page.goto(BASE + "/assess"); await ready(); await shot("assess-phone");
  });

  await check("no browser errors were logged", async () => assert.deepEqual(problems, []));
  await browser.close();
  console.log(`${passed} end-to-end checks passed`);
})().catch((e) => { console.error("FAILED:", e.message); process.exit(1); });
