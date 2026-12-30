import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { getText, num, pct, usd, useApi, type Assessment, type Band, type BorrowerDetail } from "../api";
import { useConfig } from "../App";
import { Bars, Beeswarm, Lines, ShapBars } from "../components/charts";
import { ResultPanel, Verification } from "../components/ResultPanel";
import { Card, ChartCard, download, Load, Page, RiskBadge } from "../components/ui";

type Loan = { loan_id: string; pd: number; risk_band: Band; purpose_label: string; loan_amnt: number; annual_inc: number; defaulted: boolean };
type Global = { model: string; sample_size: number; features: { feature: string; label: string; mean_abs_log_odds: number; direction: number; effect: { x: number | string; shap: number; n: number }[]; points?: { shap: number; rank: number | null }[] }[] };

/** Pick one of the public sample loans. */
function Picker({ current, onPick }: { current: string | null; onPick: (id: string) => void }) {
  const [band, setBand] = useState(""), [offset, setOffset] = useState(0);
  const list = useApi<{ total: number; rows: Loan[] }>(`/api/borrowers?limit=8&offset=${offset}${band ? `&risk_band=${band}` : ""}`);
  return <Card span="c5" title="Sample borrowers" sub="Public 2015 loans the model never trained on" actions={<div className="filters"><select aria-label="Risk category" value={band} onChange={(e) => { setBand(e.target.value); setOffset(0); }}><option value="">All risk</option><option>Low</option><option>Medium</option><option>High</option></select></div>}>
    <Load state={list}>{(d) => <><div className="scroll"><table><thead><tr><th>Loan</th><th>Purpose</th><th className="n">PD</th><th>Category</th></tr></thead><tbody>
      {d.rows.map((l) => <tr key={l.loan_id} className={l.loan_id === current ? "pick" : ""}><td><button className="btn ghost small" onClick={() => onPick(l.loan_id)}>{l.loan_id}</button></td><td>{l.purpose_label}<div className="sub">{usd(l.loan_amnt)}</div></td><td className="n">{pct(l.pd)}</td><td><RiskBadge band={l.risk_band} /></td></tr>)}
    </tbody></table></div>
      <div className="row" style={{ marginTop: 10, justifyContent: "space-between" }}><span className="sub">{num(offset + 1)}-{num(Math.min(offset + 8, d.total))} of {num(d.total)}, highest PD first</span>
        <span className="row"><button className="btn ghost small" disabled={!offset} onClick={() => setOffset(offset - 8)}>Previous</button><button className="btn ghost small" disabled={offset + 8 >= d.total} onClick={() => setOffset(offset + 8)}>Next</button></span></div></>}</Load>
  </Card>;
}

function Individual() {
  const [params, setParams] = useSearchParams(), assessment = params.get("assessment"), loan = params.get("loan");
  const state = useApi<Assessment & BorrowerDetail>(assessment ? `/api/assessments/${assessment}` : loan ? `/api/explain/borrower/${loan}` : null);
  const [saveError, setSaveError] = useState("");
  const report = async () => {
    setSaveError("");
    try { download(`credit-risk-report-${assessment ?? loan}.md`, await getText(assessment ? `/api/reports/assessment/${assessment}` : `/api/reports/borrower/${loan}`)); } catch (e) { setSaveError((e as Error).message); }
  };
  const chosen = assessment || loan;
  return <><div className="grid">
    <Picker current={loan} onPick={(id) => setParams({ loan: id })} />
    <div className="c7 stack"><Card title={assessment ? `Assessment ${assessment}` : loan ? `Loan ${loan}` : "Selected borrower"} actions={chosen && state.data && <button className="btn ghost small noprint" onClick={report}>Download report</button>}>
      {!chosen ? <p className="sub">Choose a sample loan, or run a credit assessment, to see why the model reached its estimate.</p> : <Load state={state}>{(d) => <div className="stack"><ResultPanel r={d.result} />
        {d.actual_outcome && <p className="sub">What happened: <b>{d.actual_outcome}</b>. LendingClub graded this loan {d.lender_grade} at {d.lender_interest_rate}% interest.</p>}{saveError && <p role="alert">{saveError}</p>}</div>}</Load>}
    </Card>{chosen && state.data && <Card title="In plain words"><p>{state.data.result.explanation}</p></Card>}</div></div>
    {chosen && state.data && <div className="grid">
      <Card span="c7" title="What moved this estimate" sub={`Points added to or taken from the score, starting from the model average (${pct(state.data.result.baseline_pd)} PD)`}><ShapBars factors={state.data.result.all_factors.slice(0, 14)} /></Card>
      <Card span="c5" title="Suggested verification"><Verification r={state.data.result} /></Card>
    </div>}</>;
}

function GlobalView() {
  const cfg = useConfig(), state = useApi<Global>("/api/explain/global"), [picked, setPicked] = useState("fico_score");
  return <Load state={state}>{(g) => {
    const top = g.features.slice(0, 12), f = g.features.find((x) => x.feature === picked)!, cat = typeof f.effect[0].x === "string";
    const names: Record<string, string> = { ...cfg.purposes, ...cfg.home_ownership }, effect = f.effect.map((e) => ({ ...e, name: names[e.x] ?? String(e.x) })).sort((a, b) => (cat ? b.shap - a.shap : 0));
    const fmt = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`;
    return <div className="grid">
      <ChartCard span="c5" title="Most influential features" sub={`Average size of effect on log-odds, ${num(g.sample_size)} test loans`} rows={g.features} cols={[{ head: "Feature", cell: (x) => x.label }, { head: "Mean |SHAP|", num: true, cell: (x) => x.mean_abs_log_odds.toFixed(3) }, { head: "Constraint", cell: (x) => (x.direction ? (x.direction > 0 ? "Can only raise risk" : "Can only lower risk") : "None") }]}>
        <Bars rows={top} x="label" y="mean_abs_log_odds" name="Mean |SHAP|" fmt={(v) => v.toFixed(2)} /></ChartCard>
      <Card span="c7" title="How feature values affect risk" sub="Each dot is one of 250 borrowers"><Beeswarm features={top} /></Card>
      <ChartCard span="c12" title={`Effect of ${f.label.startsWith("FICO") ? f.label : f.label.toLowerCase()} on risk`} sub="Average SHAP value at each level. Above zero raises risk. This shows association, not cause." rows={effect} cols={[{ head: "Value", cell: (e) => e.name }, { head: "Effect (log-odds)", num: true, cell: (e) => fmt(e.shap) }, { head: "Loans", num: true, cell: (e) => num(e.n) }]}>
        <label className="field" style={{ maxWidth: 280, marginBottom: 10 }}><span>Feature</span><select value={picked} onChange={(e) => setPicked(e.target.value)}>{g.features.map((x) => <option key={x.feature} value={x.feature}>{x.label}</option>)}</select></label>
        {cat ? <Bars rows={effect} x="name" y="shap" name="Effect" fmt={fmt} /> : <Lines rows={effect} x="x" numericX xFmt={(v) => (Math.abs(v) >= 1000 ? num(v) : String(+(+v).toFixed(2)))} series={[{ key: "shap", name: "Effect (log-odds)", color: "var(--s1)" }]} fmt={fmt} domain="fit" reference={{ value: 0, label: "No effect" }} />}
      </ChartCard>
    </div>;
  }}</Load>;
}

export default function Explain() {
  const [tab, setTab] = useState("one");
  return <Page title="Explainability" intro="See why the model reached an estimate, for one borrower or across the portfolio.">
    <div className="tabs" role="tablist"><button role="tab" aria-selected={tab === "one"} onClick={() => setTab("one")}>One borrower</button><button role="tab" aria-selected={tab === "all"} onClick={() => setTab("all")}>Whole model</button></div>
    {tab === "one" ? <Individual /> : <GlobalView />}
  </Page>;
}
