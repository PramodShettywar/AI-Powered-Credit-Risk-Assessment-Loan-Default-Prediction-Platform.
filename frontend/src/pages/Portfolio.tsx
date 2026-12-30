import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { compact, num, pct, usd, useApi, type Breakdown, type Summary } from "../api";
import { useConfig } from "../App";
import { Bars, Columns, Lines } from "../components/charts";
import { Card, ChartCard, type Column, Load, Page, Table, Tile } from "../components/ui";

type Row = Breakdown["rows"][number];
const COLS: Column<Row>[] = [
  { head: "Group", cell: (r) => r.band }, { head: "Loans", num: true, cell: (r) => num(r.loans) }, { head: "Funded", num: true, cell: (r) => usd(r.funded) }, { head: "Default rate", num: true, cell: (r) => pct(r.default_rate) },
  { head: "Loans with outcome", num: true, cell: (r) => num(r.loans_with_outcome) }, { head: "Avg interest", num: true, cell: (r) => `${r.avg_interest_rate.toFixed(1)}%` }, { head: "Avg DTI", num: true, cell: (r) => r.avg_dti?.toFixed(1) ?? "n/a" }];
const LONG = ["purpose", "home_ownership", "region"], reported = (r: Row) => r.band !== "Not reported";

function Break({ dim, metric, title, sub, q, span = "c6", overall }: { dim: string; metric: "default_rate" | "loans" | "avg_interest_rate"; title: string; sub?: string; q: string; span?: string; overall?: number | null }) {
  const state = useApi<Breakdown>(`/api/portfolio/breakdown/${dim}${q}`);
  const fmt = metric === "loans" ? compact : metric === "default_rate" ? (v: number) => pct(v) : (v: number) => `${v.toFixed(1)}%`;
  const name = { default_rate: "Default rate", loans: "Loans", avg_interest_rate: "Average interest" }[metric];
  return <Load state={state}>{(d) => {
    let rows = d.rows.filter((r) => r[metric] != null && (metric !== "default_rate" || r.loans_with_outcome >= 100));
    if (!LONG.includes(dim)) rows = rows.filter(reported); else rows = [...rows].sort((a, b) => b[metric]! - a[metric]!);
    const props = { rows, x: "band", y: metric, name, fmt, extra: (r: any) => <div>{num(metric === "default_rate" ? r.loans_with_outcome : r.loans)} loans</div>, reference: metric === "default_rate" && overall != null ? { value: overall, label: `Average ${pct(overall)}` } : undefined };
    return <ChartCard span={span} title={title} sub={sub} rows={d.rows} cols={COLS}>{!rows.length ? <p className="sub">No complete outcomes for this period yet. Choose earlier years.</p> : LONG.includes(dim) ? <Bars {...props} /> : <Columns {...props} />}</ChartCard>;
  }}</Load>;
}

function Performance() {
  const cfg = useConfig(), [term, setTerm] = useState(""), [from, setFrom] = useState(2007), [to, setTo] = useState(2018), [dim, setDim] = useState("fico_band");
  const q = `?year_from=${from}&year_to=${to}${term ? `&term=${term}` : ""}`, summary = useApi<Summary>(`/api/portfolio/summary${q}`), monthly = useApi<Breakdown>(`/api/portfolio/breakdown/issue_month${q}`);
  const years = Array.from({ length: 12 }, (_, i) => 2007 + i), overall = summary.data?.default_rate;
  return <>
    <div className="row filters"><label className="row">Term <select value={term} onChange={(e) => setTerm(e.target.value)}><option value="">All terms</option><option value="36">36 months</option><option value="60">60 months</option></select></label>
      <label className="row">Issued from <select value={from} onChange={(e) => { const v = +e.target.value; setFrom(v); if (v > to) setTo(v); }}>{years.map((y) => <option key={y}>{y}</option>)}</select></label>
      <label className="row">to <select value={to} onChange={(e) => { const v = +e.target.value; setTo(v); if (v < from) setFrom(v); }}>{years.map((y) => <option key={y}>{y}</option>)}</select></label></div>
    <Load state={summary}>{(s) => <div className="grid"><Tile label="Loans" value={num(s.loans)} /><Tile label="Funded" value={usd(s.funded)} foot={`${usd(s.avg_loan)} average loan`} />
      <Tile label="Default rate (observed)" value={s.default_rate == null ? "Not yet known" : pct(s.default_rate)} foot={`${num(s.loans_with_outcome)} loans with a complete outcome`} /><Tile label="Average interest rate" value={`${s.avg_interest_rate.toFixed(1)}%`} foot={`Average DTI ${s.avg_dti?.toFixed(1)}`} /></div>}</Load>
    <Load state={monthly}>{(m) => { const rows = m.rows.filter((r) => r.default_rate != null && r.loans_with_outcome >= 100); return <ChartCard title="Default rate by origination month" sub="Observed within 36 months. Loans issued after October 2015 are left out because their outcome is incomplete; months under 100 loans are hidden." rows={rows} cols={COLS}>
      {rows.length ? <Lines rows={rows} x="band" series={[{ key: "default_rate", name: "Default rate", color: "var(--s1)" }]} fmt={(v) => pct(v)} extra={(r) => <div>{num(r.loans_with_outcome)} loans</div>} /> : <p className="sub">No complete outcomes for this period yet. Choose earlier years.</p>}</ChartCard>; }}</Load>
    <div className="grid">
      <Break dim="purpose" metric="default_rate" title="Default rate by loan purpose" q={q} overall={overall} /><div className="c6 stack"><Break dim="income_band" metric="default_rate" title="Default rate by annual income" q={q} overall={overall} span="" /><Break dim="dti_band" metric="default_rate" title="Default rate by debt-to-income ratio" q={q} overall={overall} span="" /></div>
      <Break dim="loan_amount_band" metric="loans" title="Loan amount distribution" sub="Number of loans" q={q} /><Break dim="interest_rate_band" metric="default_rate" title="Default rate by interest rate" sub="Higher rates were charged to riskier borrowers" q={q} overall={overall} />
      <Break dim="credit_history_band" metric="default_rate" title="Default rate by length of credit history" q={q} overall={overall} />
      <div className="c6 stack"><label className="field" style={{ maxWidth: 260 }}><span>Compare another dimension</span><select value={dim} onChange={(e) => setDim(e.target.value)}>{["fico_band", "grade", "employment_band", "home_ownership", "region", "loan_amount_band"].map((d) => <option key={d} value={d}>{cfg.dimensions[d]}</option>)}</select></label>
        <Break key={dim} dim={dim} metric="default_rate" title={`Default rate: ${cfg.dimensions[dim]}`} q={q} overall={overall} span="" /></div>
    </div></>;
}

/** Number with its source, so observed, estimated and assumed values are never confused. */
const Source = ({ text }: { text: string }) => <span className="tag">{text}</span>;

function Loss() {
  const risk = useApi<{ ecl: any }>("/api/portfolio/risk"), [mult, setMult] = useState(1), [lgd, setLgd] = useState<number | null>(null), [ead, setEad] = useState<number | null>(null);
  const custom = useApi<any>(`/api/portfolio/ecl?pd_multiplier=${mult}${lgd == null ? "" : `&lgd=${lgd}`}${ead == null ? "" : `&ead_factor=${ead}`}`);
  const slider = (label: string, v: number | null, set: (v: number | null) => void, min: number, max: number, start: number, show: (v: number) => string) => <label className="field"><span>{label}: <b>{v == null ? "observed by term" : show(v)}</b></span>
    <input type="range" min={min} max={max} step={0.01} value={v ?? start} onChange={(e) => set(+e.target.value)} />{v != null && <button type="button" className="btn ghost small" style={{ justifySelf: "start" }} onClick={() => set(null)}>Use observed value</button>}</label>;
  return <Load state={risk}>{({ ecl }) => {
    const p = ecl.parameters, rows = [...Object.entries<any>(ecl.scenarios).map(([k, v]) => ({ name: k[0].toUpperCase() + k.slice(1), ecl: v.ecl, rate: v.ecl_rate, detail: k === "base" ? "Model PD, observed LGD and EAD" : `PD x${v.pd_multiplier}, LGD ${v.lgd_add > 0 ? "+" : ""}${Math.round(v.lgd_add * 100)} points`, source: k === "base" ? "Estimated" : "Assumed" })), { name: "Realised loss", ecl: ecl.realised_loss, rate: ecl.realised_loss_rate, detail: "Recorded charge-offs less recoveries", source: "Observed" }];
    return <><div className="grid">
      <Card span="c7" title="Expected credit loss scenarios" sub={`${ecl.cohort}. ${num(ecl.loans)} loans, ${usd(ecl.funded)} funded.`}><Table rows={rows} cols={[{ head: "Scenario", cell: (r) => <>{r.name}<div className="sub">{r.detail}</div></> }, { head: "Loss", num: true, cell: (r) => usd(r.ecl) }, { head: "Share of funded", num: true, cell: (r) => pct(r.rate) }, { head: "Basis", cell: (r) => <Source text={r.source} /> }]} /></Card>
      <Card span="c5" title="Your own assumptions" sub="Move a slider to replace a value"><div className="stack">
        <label className="field"><span>Probability of default: <b>{mult.toFixed(2)}x model estimate</b></span><input type="range" min={0.5} max={2} step={0.05} value={mult} onChange={(e) => setMult(+e.target.value)} /></label>
        {slider("Loss given default", lgd, setLgd, 0, 1, 0.89, (v) => pct(v, 0))}{slider("Exposure at default", ead, setEad, 0, 1, 0.65, (v) => `${pct(v, 0)} of funded`)}
        <Load state={custom}>{(c) => <div><div className="hero" style={{ fontSize: 36 }}>{usd(c.ecl)}</div><p className="sub">{pct(c.ecl_rate)} of funded</p><div className="row" style={{ marginTop: 6 }}><Source text={`PD ${c.inputs.pd_multiplier.source}`} /><Source text={`LGD ${c.inputs.lgd.source}`} /><Source text={`EAD ${c.inputs.ead_factor.source}`} /></div></div>}</Load></div></Card>
    </div><div className="grid">
      <Card span="c6" title="Observed loss parameters" sub="From loans issued before 2015 that defaulted within 36 months"><Table rows={Object.entries<any>(p)} cols={[{ head: "Term", cell: ([t]) => `${t} months` }, { head: "LGD", num: true, cell: ([, v]) => pct(v.lgd) }, { head: "EAD, share of funded", num: true, cell: ([, v]) => pct(v.ead_factor) }, { head: "Defaults", num: true, cell: ([, v]) => num(v.n_defaults) }]} /></Card>
      <Card span="c6" title="Predicted against actual loss" sub="By risk category"><Table rows={["Low", "Medium", "High"].map((b) => (ecl.by_risk_band as any[]).find((r) => r.risk_band === b)).filter(Boolean)} cols={[{ head: "Category", cell: (r) => r.risk_band }, { head: "Funded", num: true, cell: (r) => usd(r.funded) }, { head: "Expected loss", num: true, cell: (r) => usd(r.ecl) }, { head: "Realised loss", num: true, cell: (r) => usd(r.realised) }]} /></Card>
    </div></>; }}</Load>;
}

function Segments() {
  const risk = useApi<any>("/api/portfolio/risk");
  return <Load state={risk}>{(r) => <><div className="grid">{r.segmentation.segments.map((s: any) => <Card key={s.id} span="c4" title={s.name} sub={`${num(s.loans)} loans, ${pct(s.share, 0)} of the total`}><div className="stack"><div><div className="hero" style={{ fontSize: 34 }}>{pct(s.observed_default_rate)}</div><p className="sub">Observed default rate; model estimated {pct(s.mean_pd)}</p></div>
    <Table rows={[["Income", usd(s.medians.annual_inc)], ["Loan amount", usd(s.medians.loan_amnt)], ["FICO score", num(s.medians.fico_score)], ["DTI", `${s.medians.dti.toFixed(1)}%`], ["Utilisation", `${s.medians.revol_util.toFixed(0)}%`], ["Credit history", `${s.medians.credit_history_years.toFixed(0)} years`]]} cols={[{ head: "Median", cell: (x) => x[0] }, { head: "Value", num: true, cell: (x) => x[1] }]} /></div></Card>)}</div>
    <Card title="How the segments were made"><p>K-means clustering on eight borrower features, without using the default outcome. {r.segmentation.k} segments gave the best silhouette score ({Math.max(...Object.values<number>(r.segmentation.silhouette_by_k)).toFixed(2)}). That score is low, which means the groups overlap: treat them as a descriptive summary, not as distinct borrower types.</p></Card></>}</Load>;
}

function Drift() {
  const state = useApi<any>("/api/portfolio/drift");
  return <Load state={state}>{(d) => { const last = d.historical.at(-1), perf = d.historical.filter((x: any) => x.roc_auc != null); return <><div className="grid">
    <ChartCard span="c6" title="Population shift since training" sub="PSI: under 0.10 is stable, 0.25 or more needs investigation" rows={d.historical as any[]} cols={[{ head: "Quarter", cell: (x) => x.quarter }, { head: "Score PSI", num: true, cell: (x) => x.score_psi.toFixed(3) }, { head: "Largest input PSI", num: true, cell: (x) => x.max_feature_psi.toFixed(3) }, { head: "Input", cell: (x) => x.top_features[0].feature }]}>
      <Lines rows={d.historical} x="quarter" series={[{ key: "score_psi", name: "Score", color: "var(--s1)" }, { key: "max_feature_psi", name: "Largest input shift", color: "var(--s2)" }]} fmt={(v) => v.toFixed(2)} reference={{ value: 0.25, label: "Investigate 0.25" }} extra={(x) => <div>Input: {x.top_features[0].feature}</div>} /></ChartCard>
    <ChartCard span="c6" title="Predicted and observed default rate" sub="Quarters with complete outcomes" rows={perf as any[]} cols={[{ head: "Quarter", cell: (x) => x.quarter }, { head: "Predicted", num: true, cell: (x) => pct(x.mean_pd) }, { head: "Observed", num: true, cell: (x) => pct(x.observed_default_rate) }, { head: "ROC-AUC", num: true, cell: (x) => x.roc_auc.toFixed(3) }]}>
      <Lines rows={perf} x="quarter" series={[{ key: "mean_pd", name: "Predicted", color: "var(--s1)" }, { key: "observed_default_rate", name: "Observed", color: "var(--s2)" }]} fmt={(v) => pct(v)} extra={(x) => <div>ROC-AUC: {x.roc_auc.toFixed(3)}</div>} /></ChartCard></div>
    <div className="grid"><Card span="c6" title={`Largest input shifts, ${last.quarter}`}><Table rows={last.top_features as any[]} cols={[{ head: "Input", cell: (f) => f.feature }, { head: "PSI", num: true, cell: (f) => f.psi.toFixed(3) }, { head: "Status", cell: (f) => (f.psi >= 0.25 ? "Investigate" : f.psi >= 0.1 ? "Watch" : "Stable") }]} /></Card>
      <Card span="c6" title="Live assessments" sub="Assessments made in this app against the 2015 sample">{d.live.status === "insufficient_data" ? <p>{d.live.assessments} of the {d.live.required} assessments needed for a meaningful check.</p> : <><p>Score PSI is <b>{d.live.score_psi.toFixed(3)}</b> ({d.live.status}) across {num(d.live.assessments)} assessments.</p><Table rows={d.live.features.slice(0, 5) as any[]} cols={[{ head: "Input", cell: (f) => f.feature }, { head: "PSI", num: true, cell: (f) => f.psi.toFixed(3) }]} /></>}</Card></div></>; }}</Load>;
}

const TABS: [string, string, () => React.JSX.Element][] = [["performance", "Default analysis", Performance], ["loss", "Expected loss", Loss], ["segments", "Borrower segments", Segments], ["drift", "Drift monitoring", Drift]];
export default function Portfolio() {
  const [params, setParams] = useSearchParams(), tab = params.get("tab") ?? "performance", View = (TABS.find((t) => t[0] === tab) ?? TABS[0])[2];
  return <Page title="Portfolio analytics" intro="Where defaults come from, what they cost, and whether the borrower population is changing.">
    <div className="tabs" role="tablist">{TABS.map(([k, n]) => <button key={k} role="tab" aria-selected={k === tab} onClick={() => setParams({ tab: k })}>{n}</button>)}</div><View /></Page>;
}
