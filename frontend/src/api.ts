import { useEffect, useState } from "react";

// --- Response types (only the fields the UI reads) ---
export type Band = "Low" | "Medium" | "High";
export interface Factor { feature: string; label: string; value: string; log_odds: number; score_points: number; assumed: boolean }
export interface Result {
  probability_of_default: number; risk_category: Band; credit_score: number; horizon_months: number;
  bands: { low_max_pd: number; high_min_pd: number }; portfolio_default_rate: number; baseline_pd: number;
  top_risk_increasing: Factor[]; top_risk_decreasing: Factor[]; all_factors: Factor[];
  explanation: string; verification_steps: { step: string; reason: string }[]; data_warnings: string[];
  segment: { name: string; observed_default_rate: number };
  expected_loss: { pd: number; ead: number; lgd: number; amount: number; basis: string };
  model: { name: string; version: string }; disclaimer: string;
}
export type Inputs = Record<string, string | number | null>;
export interface Assessment { id: number | null; reference: string; inputs: Inputs; result: Result }
export interface BorrowerDetail { loan_id: string; issue_date: string; inputs: Inputs; result: Result; actual_outcome: string; lender_grade: string; lender_interest_rate: number }
export interface Rates {
  loans: number; funded: number; outstanding: number; avg_loan: number; avg_interest_rate: number; avg_dti: number | null;
  loans_with_outcome: number; defaults: number; default_rate: number | null; default_rate_by_amount: number | null;
}
export interface BandRow { band: Band; n: number; share: number; mean_pd: number; observed_default_rate: number; share_of_defaults: number }
export interface Summary extends Rates { default_definition: string; expected_default_rate: number; risk_distribution: BandRow[]; risk_distribution_scope: string }
export interface Breakdown { dimension: string; label: string; rows: (Rates & { band: string })[] }
export interface Config {
  bands: { low_max_pd: number; high_min_pd: number }; base_rate: number; purposes: Record<string, string>; home_ownership: Record<string, string>;
  dimensions: Record<string, string>; assistant_mode: "llm" | "offline"; model: { name: string; version: string }; disclaimer: string;
  band_rules: Record<string, number>;
}

// --- Fetch helpers ---
function message(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => `${(d.loc ?? []).slice(-1)[0] ?? "input"}: ${d.msg}`).join("; ");
  return "The request failed.";
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new Error("Can't reach the CreditWise server. Check that the backend is running, then try again.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(message(body?.detail) || `Server error (${res.status})`);
  }
  return res;
}

export const get = async <T,>(url: string): Promise<T> => (await request(url)).json();
export const getText = async (url: string): Promise<string> => (await request(url)).text();
export const post = async <T,>(url: string, body: unknown): Promise<T> =>
  (await request(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();

/** Load a URL and keep the previous data on screen while a filter change refetches. */
export function useApi<T>(url: string | null) {
  const [state, set] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: !!url });
  useEffect(() => {
    if (!url) { set({ loading: false }); return; }
    let live = true; // ignore answers that arrive after the URL changed
    set((s) => ({ data: s.data, loading: true }));
    get<T>(url).then((data) => live && set({ data, loading: false }), (e) => live && set({ error: e.message, loading: false }));
    return () => { live = false; };
  }, [url]);
  return state;
}

// --- Formatting ---
export const pct = (v: number | null | undefined, d = 1) => (v == null ? "n/a" : `${(v * 100).toFixed(d)}%`);
export const num = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
export const usd = (v: number | null | undefined) => {
  if (v == null) return "n/a";
  const a = Math.abs(v);
  if (a >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `$${(v / 1e6).toFixed(1)}M`;
  if (a >= 1e5) return `$${(v / 1e3).toFixed(0)}K`;
  return `$${num(v)}`;
};
export const compact = (v: number) => new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(v);
