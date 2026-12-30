import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { pct, usd } from "./api";
import { niceTicks, ShapBars } from "./components/charts";
import { RiskBadge } from "./components/ui";

const config = {
  bands: { low_max_pd: 0.132, high_min_pd: 0.223 }, base_rate: 0.167, purposes: { debt_consolidation: "Debt consolidation" }, home_ownership: { RENT: "Rent" },
  dimensions: {}, assistant_mode: "offline", model: { name: "LightGBM", version: "test" }, disclaimer: "Decision support only.", band_rules: {},
};
const factor = (label: string, log_odds: number, score_points: number) => ({ feature: label, label, value: "1", log_odds, score_points, assumed: false });
const result = {
  probability_of_default: 0.312, risk_category: "High", credit_score: 590, horizon_months: 36, bands: config.bands, portfolio_default_rate: 0.167, baseline_pd: 0.134,
  top_risk_increasing: [factor("Loan term", 0.4, -29)], top_risk_decreasing: [factor("Annual income", -0.2, 14)], all_factors: [],
  explanation: "Because.", verification_steps: [{ step: "Verify income", reason: "Large loan" }], data_warnings: ["FICO score was missing"],
  segment: { name: "Segment A", observed_default_rate: 0.2 }, expected_loss: { pd: 0.312, ead: 9000, lgd: 0.89, amount: 2500, basis: "observed" },
  model: config.model, disclaimer: config.disclaimer,
};

/** Fake backend: maps "METHOD path" to [status, body] and records what was sent. */
let routes: Record<string, [number, unknown]>, sent: { url: string; body: any }[];
beforeEach(() => {
  sent = [];
  routes = { "GET /api/config": [200, config], "GET /api/assessments": [200, []] };
  Element.prototype.scrollIntoView = vi.fn();
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.body) sent.push({ url, body: JSON.parse(String(init.body)) });
    const hit = routes[`${init?.method ?? "GET"} ${url.split("?")[0]}`];
    if (!hit) throw new TypeError("network down");
    return new Response(JSON.stringify(hit[1]), { status: hit[0] });
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
const open = (path: string) => render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>);

describe("formatting and chart helpers", () => {
  it("formats values and missing values", () => {
    expect([pct(0.1234), pct(null), usd(552_900_000), usd(5_180_000_000), usd(null)]).toEqual(["12.3%", "n/a", "$552.9M", "$5.18B", "n/a"]);
  });
  it("makes round axis ticks that cover the data", () => {
    expect(niceTicks(0, 0.23)).toEqual([0, 0.1, 0.2, 0.3]);
    const t = niceTicks(-0.37, 0.81);
    expect(t[0]).toBeLessThanOrEqual(-0.37); expect(t.at(-1)).toBeGreaterThanOrEqual(0.81);
  });
  it("names the risk band in words, not only colour", () => {
    render(<RiskBadge band="High" />); expect(screen.getByText("High risk")).toBeTruthy();
  });
  it("draws risk-raising factors right of centre and risk-lowering factors left", () => {
    render(<ShapBars factors={[factor("Up", 0.4, -29), factor("Down", -0.2, 14)] as any} />);
    const [up, down] = screen.getAllByRole("listitem").map((li) => li.querySelector<HTMLElement>(".bar")!.style);
    expect([up.left, up.width, down.right]).toEqual(["50%", "50%", "50%"]);
    expect(parseFloat(down.width)).toBeCloseTo((14 / 29) * 50, 3);
  });
});

describe("credit assessment", () => {
  it("sends the form and shows the result", async () => {
    routes["POST /api/predict"] = [200, { id: 7, reference: "", inputs: {}, result }];
    open("/assess");
    const income = await screen.findByLabelText("Annual income ($)");
    await userEvent.clear(income); await userEvent.type(income, "72000");
    await userEvent.clear(screen.getByLabelText("Revolving utilisation (%)"));
    await userEvent.click(screen.getByRole("button", { name: "Assess risk" }));
    const card = await screen.findByRole("region", { name: "Assessment 7" });
    expect(within(card).getByText("31.2%")).toBeTruthy(); expect(within(card).getByText("High risk")).toBeTruthy();
    expect(within(card).getByText(/FICO score was missing/)).toBeTruthy(); expect(screen.getByText("Verify income")).toBeTruthy();
    expect(sent[0].body.borrower).toMatchObject({ annual_inc: 72000, revol_util: null, term: 36 }); // empty means unknown, never zero
  });
  it("shows the server's reason when input is rejected", async () => {
    routes["POST /api/predict"] = [422, { detail: [{ loc: ["body", "borrower", "dti"], msg: "too large" }] }];
    open("/assess"); await userEvent.click(await screen.findByRole("button", { name: "Assess risk" }));
    expect((await screen.findByRole("alert")).textContent).toBe("dti: too large");
  });
  it("explains when the backend is unreachable", async () => {
    open("/assess"); await userEvent.click(await screen.findByRole("button", { name: "Assess risk" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/Can't reach the CreditWise server/);
  });
});

describe("AI credit analyst", () => {
  it("passes the borrower, shows sources and flags unverified figures", async () => {
    routes["POST /api/assistant/chat"] = [200, { answer: "PD is **99%**.", mode: "llm", sources: ["get_assessment"], unverified_figures: ["99%"] }];
    open("/analyst?assessment=7");
    await userEvent.type(await screen.findByLabelText("Your question"), "Why?{Enter}");
    expect(await screen.findByText(/Check these figures.*99%/)).toBeTruthy(); expect(screen.getByText(/Source: assessment/)).toBeTruthy();
    expect(sent[0].body).toMatchObject({ message: "Why?", assessment_id: 7, loan_id: null });
  });
  it("leaves failed replies out of the history it sends next", async () => {
    open("/analyst"); const box = await screen.findByLabelText("Your question");
    await userEvent.type(box, "First{Enter}"); await screen.findByRole("alert");
    await userEvent.type(box, "Second{Enter}"); await waitFor(() => expect(sent).toHaveLength(2));
    expect(sent[1].body.history).toEqual([{ role: "user", content: "First" }]);
  });
});
