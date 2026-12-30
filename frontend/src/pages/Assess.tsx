import { useRef, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { post, pct, usd, useApi, type Assessment, type Inputs } from "../api";
import { useConfig } from "../App";
import { ShapBars } from "../components/charts";
import { ResultPanel, Verification } from "../components/ResultPanel";
import { Card, Failure, Load, Page, RiskBadge, Table } from "../components/ui";

type Field = { key: string; label: string; min?: number; max?: number; step?: number; hint?: string; required?: boolean };
const CORE: Field[] = [
  { key: "loan_amnt", label: "Loan amount ($)", min: 500, max: 100000, required: true }, { key: "annual_inc", label: "Annual income ($)", min: 1000, max: 10000000, required: true },
  { key: "fico_score", label: "FICO score", min: 300, max: 850, required: true }, { key: "dti", label: "Debt-to-income (%)", min: 0, max: 100, step: 0.1 },
  { key: "emp_length", label: "Years employed", min: 0, max: 60, step: 0.5 }, { key: "credit_history_years", label: "Credit history (years)", min: 0, max: 80, step: 0.1 },
];
const BUREAU: Field[] = [
  { key: "acc_open_past_24mths", label: "Accounts opened, last 24 months", max: 100 }, { key: "inq_last_6mths", label: "Inquiries, last 6 months", max: 100 },
  { key: "mths_since_recent_inq", label: "Months since last inquiry", max: 600, hint: "Empty means none on record" }, { key: "delinq_2yrs", label: "Delinquencies, last 2 years", max: 100 },
  { key: "mths_since_last_delinq", label: "Months since last delinquency", max: 600, hint: "Empty means none on record" }, { key: "pub_rec", label: "Derogatory public records", max: 100 },
  { key: "pub_rec_bankruptcies", label: "Bankruptcies", max: 20 }, { key: "open_acc", label: "Open accounts", max: 300 }, { key: "total_acc", label: "Total accounts", max: 500 },
  { key: "mort_acc", label: "Mortgage accounts", max: 100 }, { key: "revol_bal", label: "Revolving balance ($)", max: 10000000 }, { key: "revol_util", label: "Revolving utilisation (%)", max: 200, step: 0.1 },
  { key: "bc_util", label: "Bankcard utilisation (%)", max: 200, step: 0.1 }, { key: "total_rev_hi_lim", label: "Total revolving limit ($)", max: 100000000 }, { key: "tot_cur_bal", label: "Total current balance ($)", max: 100000000 },
];

// Fictional borrowers for trying the form
const base = { delinq_2yrs: 0, pub_rec: 0, pub_rec_bankruptcies: 0, mths_since_last_delinq: null };
const EXAMPLES: Record<string, Inputs> = {
  "Lower risk": { ...base, loan_amnt: 10000, term: 36, purpose: "credit_card", annual_inc: 120000, home_ownership: "MORTGAGE", fico_score: 770, dti: 9, emp_length: 10, credit_history_years: 22, acc_open_past_24mths: 1, inq_last_6mths: 0, mths_since_recent_inq: 18, open_acc: 11, total_acc: 28, mort_acc: 2, revol_bal: 9000, revol_util: 15, bc_util: 18, total_rev_hi_lim: 60000, tot_cur_bal: 260000 },
  "Middle risk": { ...base, loan_amnt: 15000, term: 36, purpose: "debt_consolidation", annual_inc: 65000, home_ownership: "RENT", fico_score: 690, dti: 18, emp_length: 5, credit_history_years: 12, acc_open_past_24mths: 4, inq_last_6mths: 1, mths_since_recent_inq: 5, open_acc: 10, total_acc: 22, mort_acc: 0, revol_bal: 12000, revol_util: 50, bc_util: 55, total_rev_hi_lim: 25000, tot_cur_bal: 40000 },
  "Higher risk": { ...base, loan_amnt: 24000, term: 60, purpose: "small_business", annual_inc: 48000, home_ownership: "RENT", fico_score: 665, dti: 29, emp_length: 1, credit_history_years: 6, acc_open_past_24mths: 9, inq_last_6mths: 3, mths_since_recent_inq: 1, delinq_2yrs: 1, mths_since_last_delinq: 14, open_acc: 14, total_acc: 20, mort_acc: 0, revol_bal: 19000, revol_util: 86, bc_util: 92, total_rev_hi_lim: 22000, tot_cur_bal: 46000 },
};

export default function Assess() {
  const cfg = useConfig(), resultRef = useRef<HTMLDivElement>(null);
  const [form, setForm] = useState<Inputs>(EXAMPLES["Middle risk"]);
  const [reference, setReference] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState(""), [out, setOut] = useState<Assessment>();
  const recent = useApi<any[]>(`/api/assessments?limit=8&after=${out?.id ?? 0}`);
  const set = (k: string, v: string | number | null) => setForm({ ...form, [k]: v });

  async function submit(e: FormEvent) {
    e.preventDefault(); setBusy(true); setError("");
    try {
      setOut(await post<Assessment>("/api/predict", { borrower: form, reference }));
      setTimeout(() => resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" }), 50);
    } catch (err) { setError((err as Error).message); } finally { setBusy(false); }
  }
  const field = (f: Field) => <label className="field" key={f.key}><span>{f.label}</span>
    <input type="number" name={f.key} required={f.required} min={f.min ?? 0} max={f.max} step={f.step ?? "any"} value={form[f.key] ?? ""} onChange={(e) => set(f.key, e.target.value === "" ? null : Number(e.target.value))} />{f.hint && <small>{f.hint}</small>}</label>;
  const choice = (k: string, label: string, opts: Record<string, string>) => <label className="field"><span>{label}</span>
    <select name={k} value={String(form[k])} onChange={(e) => set(k, k === "term" ? Number(e.target.value) : e.target.value)}>{Object.entries(opts).map(([v, t]) => <option key={v} value={v}>{t}</option>)}</select></label>;

  return <Page title="Credit assessment" intro="Enter an application to estimate its default risk and see what to verify. Each assessment is saved for audit.">
    <div className="grid">
      <form className="card c7 stack" onSubmit={submit}>
        <div className="row" style={{ justifyContent: "space-between" }}><h2>Borrower and loan</h2>
          <div className="row"><span className="sub">Fill with an example:</span>{Object.keys(EXAMPLES).map((n) => <button type="button" key={n} className="btn ghost small" onClick={() => setForm(EXAMPLES[n])}>{n}</button>)}</div></div>
        <div className="form">{CORE.slice(0, 1).map(field)}{choice("term", "Term", { 36: "36 months", 60: "60 months" })}{choice("purpose", "Purpose", cfg.purposes)}{CORE.slice(1).map(field)}{choice("home_ownership", "Home ownership", cfg.home_ownership)}</div>
        <h2>Credit file</h2><p className="sub">Leave a field empty if unknown. The result will list any typical values it assumed.</p>
        <div className="form">{BUREAU.map(field)}</div>
        <label className="field" style={{ maxWidth: 360 }}><span>Your reference (optional)</span><input value={reference} maxLength={80} onChange={(e) => setReference(e.target.value)} /><small>Don't enter names or ID numbers</small></label>
        {error && <Failure text={error} />}
        <div><button className="btn" disabled={busy}>{busy ? "Assessing…" : "Assess risk"}</button></div>
      </form>
      <div className="c5 stack" ref={resultRef} aria-live="polite">
        {out ? <><Card title={`Assessment ${out.id}`} sub={out.reference || "Saved"}><ResultPanel r={out.result} query={`assessment=${out.id}`} /></Card>
          <Card title="Main factors" sub="Effect on the score, in points"><ShapBars factors={[...out.result.top_risk_increasing.slice(0, 4), ...out.result.top_risk_decreasing.slice(0, 4)]} /></Card>
          <Card title="Suggested verification"><Verification r={out.result} /></Card></>
          : <Card title="Result"><p className="sub">Fill in the form and select Assess risk. You'll see the probability of default, risk category, main factors and suggested checks here.</p>
            <p style={{ marginTop: 14 }}>Risk categories, set on validation data:</p><ul style={{ paddingLeft: 18 }}><li>Low: under {pct(cfg.bands.low_max_pd)}</li><li>Medium: {pct(cfg.bands.low_max_pd)} to {pct(cfg.bands.high_min_pd)}</li><li>High: {pct(cfg.bands.high_min_pd)} or more</li></ul></Card>}
      </div>
    </div>
    <Card title="Recent assessments"><Load state={recent}>{(rows) => rows.length ? <Table rows={rows} cols={[{ head: "No.", cell: (a) => <Link to={`/explain?assessment=${a.id}`}>{a.id}</Link> }, { head: "Reference", cell: (a) => a.reference || "None" }, { head: "Purpose", cell: (a) => cfg.purposes[a.purpose] ?? a.purpose },
      { head: "Amount", num: true, cell: (a) => usd(a.loan_amnt) }, { head: "PD", num: true, cell: (a) => pct(a.pd) }, { head: "Score", num: true, cell: (a) => a.credit_score }, { head: "Category", cell: (a) => <RiskBadge band={a.risk_category} /> }]} /> : <p className="sub">No assessments yet.</p>}</Load></Card>
  </Page>;
}
