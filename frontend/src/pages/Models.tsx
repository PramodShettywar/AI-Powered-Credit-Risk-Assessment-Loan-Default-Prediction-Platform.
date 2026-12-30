import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { num, pct, useApi } from "../api";
import { Lines } from "../components/charts";
import { Card, ChartCard, Load, Page, Table, Tile } from "../components/ui";

const f4 = (v: number) => v.toFixed(4);

function Confusion({ m }: { m: any }) {
  const c = m.confusion, total = c.tn + c.fp + c.fn + c.tp, wash = (v: number) => ({ background: `color-mix(in srgb, var(--s1) ${Math.round((v / total) * 60) + 6}%, var(--surface))` });
  const cell = (v: number, t: string) => <div className="cell" style={wash(v)}><b>{num(v)}</b>{t}</div>;
  return <div className="cm"><div /><div className="h">Not flagged</div><div className="h">Flagged</div><div className="h">Repaid</div>{cell(c.tn, "correctly passed")}{cell(c.fp, "flagged, but repaid")}<div className="h">Defaulted</div>{cell(c.fn, "missed defaults")}{cell(c.tp, "defaults caught")}</div>;
}

function Comparison() {
  const state = useApi<any>("/api/models/performance"), [other, setOther] = useState("logistic"), [cut, setCut] = useState("test_at_high_risk"), [key, setKey] = useState("");
  return <Load state={state}>{(d) => {
    const entries = Object.entries<any>(d.models), best = d.models[d.champion], alt = d.models[other], lg = d.benchmarks.lendingclub_sub_grade, shown = d.models[key || d.champion];
    const names = { a: best.name, b: alt.name }, merge = (k: string, x: string, y: string) => best[k].map((p: any, i: number) => ({ x: p[x], a: p[y], b: alt[k][i][y] }));
    const roc = merge("roc", "fpr", "tpr"), pr = merge("pr", "recall", "precision"), cal = best.calibration_curve.map((p: any) => ({ x: p.predicted, a: p.observed, n: p.n })), diag = Math.max(...cal.map((c: any) => c.x));
    const series = [{ key: "a", name: names.a, color: "var(--s1)" }, { key: "b", name: names.b, color: "var(--s2)" }], xy = (x: string, y: string) => [{ head: x, num: true, cell: (r: any) => pct(r.x) }, { head: `${names.a}: ${y}`, num: true, cell: (r: any) => pct(r.a) }, { head: `${names.b}: ${y}`, num: true, cell: (r: any) => pct(r.b) }], m = shown[cut];
    return <>
      <div className="grid"><Tile label="ROC-AUC" value={best.test.roc_auc.toFixed(3)} foot={`95% interval ${best.test_auc_ci95.map((v: number) => v.toFixed(3)).join(" to ")}`} /><Tile label="PR-AUC" value={best.test.pr_auc.toFixed(3)} foot={`A random model would score ${best.test.default_rate.toFixed(3)}`} />
        <Tile label="Brier score" value={best.test.brier.toFixed(3)} foot={`${pct(best.test.brier_skill)} better than predicting the average`} /><Tile label="Calibration error" value={pct(best.test.ece, 2)} foot="Average gap between predicted and observed rates" /></div>
      <Card title="Model comparison" sub={`Test loans issued ${d.splits.test.from} to ${d.splits.test.to}: ${num(d.splits.test.n)} loans, all issued after the training and validation loans`}>
        <div className="scroll"><table><thead><tr><th>Model</th><th className="n">ROC-AUC</th><th className="n">95% interval</th><th className="n">PR-AUC</th><th className="n">Precision</th><th className="n">Recall</th><th className="n">F1</th><th className="n">Brier</th><th className="n">Calibration error</th><th className="n">KS</th></tr></thead><tbody>
          {entries.map(([k, v]) => <tr key={k} className={k === d.champion ? "pick" : ""}><td>{v.name}{k === d.champion && <> <span className="tag">In use</span></>}</td><td className="n">{f4(v.test.roc_auc)}</td><td className="n">{v.test_auc_ci95.map((x: number) => x.toFixed(3)).join("-")}</td><td className="n">{f4(v.test.pr_auc)}</td><td className="n">{pct(v.test_at_best_f1.precision)}</td><td className="n">{pct(v.test_at_best_f1.recall)}</td><td className="n">{v.test_at_best_f1.f1.toFixed(3)}</td><td className="n">{f4(v.test.brier)}</td><td className="n">{f4(v.test.ece)}</td><td className="n">{v.test.ks.toFixed(3)}</td></tr>)}
          <tr><td>LendingClub sub-grade <span className="tag">Benchmark</span></td><td className="n">{f4(lg.roc_auc)}</td><td className="n" /><td className="n">{f4(lg.pr_auc)}</td><td className="n" colSpan={6} /></tr></tbody></table></div>
        <p className="sub" style={{ marginTop: 12 }}>Precision, recall and F1 use each model's best-F1 cut-off, chosen on validation data. {d.selection_reason} The three boosted models are statistically tied, so this choice is not a claim that {best.name} ranks better than the others.</p></Card>
      <div className="row filters"><label className="row">Compare {best.name} with <select value={other} onChange={(e) => setOther(e.target.value)}>{entries.filter(([k]) => k !== d.champion).map(([k, v]) => <option key={k} value={k}>{v.name}</option>)}</select></label></div>
      <div className="grid">
        <ChartCard span="c6" title="ROC curve" sub="Defaults caught against good loans wrongly flagged. The dashed line is chance." rows={roc} cols={xy("False positive rate", "true positive rate")}><Lines rows={roc} x="x" numericX xFmt={(v) => pct(v, 0)} series={series} fmt={(v) => pct(v)} domain={[0, 1]} diagonal={1} /></ChartCard>
        <ChartCard span="c6" title="Precision-recall curve" sub="Share of flagged loans that default, as more defaults are caught" rows={pr} cols={xy("Recall", "precision")}><Lines rows={pr} x="x" numericX xFmt={(v) => pct(v, 0)} series={series} fmt={(v) => pct(v)} domain={[0, 0.8]} reference={{ value: best.test.default_rate, label: `Chance ${pct(best.test.default_rate)}` }} /></ChartCard>
        <ChartCard span="c6" title={`Calibration, ${best.name}`} sub="Observed default rate at each predicted level. The dashed line is perfect calibration." rows={cal} cols={[{ head: "Predicted", num: true, cell: (r: any) => pct(r.x) }, { head: "Observed", num: true, cell: (r: any) => pct(r.a) }, { head: "Loans", num: true, cell: (r: any) => num(r.n) }]}><Lines rows={cal} x="x" numericX xFmt={(v) => pct(v, 0)} series={[{ key: "a", name: "Observed", color: "var(--s1)" }]} fmt={(v) => pct(v)} diagonal={diag} /></ChartCard>
        <Card span="c6" title="Confusion matrix" sub={`Flagged when PD is ${pct(m.threshold)} or more`} actions={<div className="stack filters" style={{ gap: 6 }}><select aria-label="Model" value={key || d.champion} onChange={(e) => setKey(e.target.value)}>{entries.map(([k, v]) => <option key={k} value={k}>{v.name}</option>)}</select><select aria-label="Cut-off" value={cut} onChange={(e) => setCut(e.target.value)}><option value="test_at_high_risk">High-risk cut-off</option><option value="test_at_best_f1">Best F1 cut-off</option><option value="test_at_0_5">PD 50%</option></select></div>}>
          <Confusion m={m} /><p style={{ marginTop: 12 }}>Precision {pct(m.precision)}, recall {pct(m.recall)}, F1 {m.f1.toFixed(3)}, accuracy {pct(m.accuracy)}.</p><p className="sub">Accuracy misleads here: approving everyone would score {pct(1 - best.test.default_rate)}.</p></Card></div></>;
  }}</Load>;
}

function Fairness() {
  const state = useApi<any>("/api/models/fairness"), [dim, setDim] = useState("income_band");
  const cols = [{ head: "Group", cell: (r: any) => r.group }, { head: "Borrowers", num: true, cell: (r: any) => num(r.n) }, { head: "Observed default rate", num: true, cell: (r: any) => pct(r.observed_default_rate) }, { head: "Mean PD", num: true, cell: (r: any) => pct(r.mean_pd) }, { head: "Observed / predicted", num: true, cell: (r: any) => r.calibration_ratio.toFixed(2) },
    { head: "ROC-AUC", num: true, cell: (r: any) => r.roc_auc.toFixed(3) }, { head: "Flagged", num: true, cell: (r: any) => pct(r.flag_rate) }, { head: "Repaid but flagged", num: true, cell: (r: any) => pct(r.false_positive_rate) }, { head: "Defaults caught", num: true, cell: (r: any) => pct(r.true_positive_rate) }];
  return <Load state={state}>{({ lendingclub: lc, german_credit: g }) => { const a = lc.groups[dim]; return <>
    <div className="alert">These are diagnostics, not a legal or regulatory compliance assessment. Age, sex, nationality and location are never model inputs.</div>
    <Card title="LendingClub test loans" sub={`Flagged means PD of ${pct(lc.high_threshold)} or more`} actions={<div className="filters"><select aria-label="Group by" value={dim} onChange={(e) => setDim(e.target.value)}>{Object.entries<any>(lc.groups).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}</select></div>}>
      <Table rows={a.groups as any[]} cols={cols} /><p style={{ marginTop: 12 }}>The least-flagged group is flagged at <b>{pct(a.flag_rate_ratio, 0)}</b> of the rate of the most-flagged group. Ratios under 80% are a common prompt for further review.</p></Card>
    <Card title="Age and sex audit on German Credit" sub={`${num(g.rows)} applicants, separate ${g.best_model} model, ${g.validation}`}><div className="stack">
      {Object.entries<any>(g.audit).map(([k, v]) => <div key={k}><h3>{k}: lowest flag rate is {pct(v.flag_rate_ratio, 0)} of the highest</h3><Table rows={v.groups as any[]} cols={cols} /></div>)}
      <p>LendingClub has no age or sex data, so this check uses a second public dataset. Age and sex were withheld from the model, yet younger applicants are still flagged more often because other inputs relate to age. Removing a protected field does not by itself remove a difference in outcomes.</p>
      <p className="sub">Logistic regression ROC-AUC: {g.auc_without_protected_features.toFixed(3)} without protected fields, {g.auc_with_protected_features.toFixed(3)} with them. Groups are small, so differences are uncertain.</p></div></Card>
    <Card title="Feature sensitivity" sub="Change in average PD when one input changes and everything else stays the same"><Table rows={lc.sensitivity as any[]} cols={[{ head: "Change", cell: (r) => r.change }, { head: "Average PD before", num: true, cell: (r) => pct(r.mean_pd_before) }, { head: "After", num: true, cell: (r) => pct(r.mean_pd_after) }, { head: "Difference", num: true, cell: (r) => `${r.mean_change >= 0 ? "+" : ""}${(r.mean_change * 100).toFixed(2)} pts` }]} /></Card></>; }}</Load>;
}

function DataTab() {
  const eda = useApi<any>("/api/models/data"), exp = useApi<any>("/api/models/experiments"), perf = useApi<any>("/api/models/performance");
  return <>
    <Load state={eda}>{(e) => <><div className="grid"><Tile label="Loans in the file" value={num(e.rows)} foot={`${e.issue_from.slice(0, 4)} to ${e.issue_to.slice(0, 4)}`} /><Tile label="Loans with a complete outcome" value={num(e.labelled_loans)} foot="Issued up to October 2015" /><Tile label="Training loans" value={num(e.class_balance_train.defaults + e.class_balance_train.non_defaults)} foot={`${pct(e.class_balance_train.default_rate)} defaulted`} /><Tile label="Impossible values removed" value={num(Object.values<number>(e.invalid_values_set_missing).reduce((a, b) => a + b, 0))} foot="Set to missing, such as DTI of 999" /></div>
      <ChartCard title="Why recent loans are excluded" sub="Share of loans already repaid or charged off, by year. Judging recent years only on finished loans overstates their default rate." rows={e.censoring as any[]} cols={[{ head: "Year", cell: (r) => r.year }, { head: "Finished loans", num: true, cell: (r) => pct(r.resolved_share) }, { head: "Default rate among finished loans", num: true, cell: (r) => pct(r.naive_default_rate) }]}>
        <Lines rows={e.censoring.map((r: any) => ({ ...r, year: String(r.year) }))} x="year" series={[{ key: "resolved_share", name: "Finished loans", color: "var(--s1)" }, { key: "naive_default_rate", name: "Default rate among finished loans", color: "var(--s2)" }]} fmt={(v) => pct(v)} domain={[0, 1]} /></ChartCard></>}</Load>
    <Load state={perf}>{(p) => <Card title="Data splits" sub="Each period comes strictly after the one before it"><Table rows={Object.entries<any>(p.splits)} cols={[{ head: "Split", cell: ([k]) => k[0].toUpperCase() + k.slice(1) }, { head: "Issued", cell: ([, v]) => `${v.from} to ${v.to}` }, { head: "Loans", num: true, cell: ([, v]) => num(v.n) }, { head: "Default rate", num: true, cell: ([, v]) => pct(v.default_rate) }]} /></Card>}</Load>
    <Load state={exp}>{(x) => <Card title="Design choices tested" sub="LightGBM on validation loans, before calibration"><Table rows={x.variants as any[]} cols={[{ head: "Variant", cell: (r) => <>{r.name}<div className="sub">{r.why}</div></> }, { head: "ROC-AUC", num: true, cell: (r) => f4(r.roc_auc) }, { head: "PR-AUC", num: true, cell: (r) => f4(r.pr_auc) }, { head: "Brier", num: true, cell: (r) => f4(r.brier) }, { head: "Calibration error", num: true, cell: (r) => f4(r.ece) }]} /></Card>}</Load>
    <Load state={eda}>{(e) => <Card title="Input quality" sub="Training loans. Outliers are values more than 3 interquartile ranges from the middle half."><Table rows={e.features as any[]} cols={[{ head: "Input", cell: (f) => f.label }, { head: "Missing", num: true, cell: (f) => pct(f.missing) }, { head: "Outliers", num: true, cell: (f) => pct(f.outlier_share) }, { head: "1st percentile", num: true, cell: (f) => f.p01.toLocaleString() }, { head: "Median", num: true, cell: (f) => f.median.toLocaleString() }, { head: "99th percentile", num: true, cell: (f) => f.p99.toLocaleString() }, { head: "ROC-AUC alone", num: true, cell: (f) => f.univariate_auc.toFixed(3) }]} /></Card>}</Load></>;
}

const TABS: [string, string, () => React.JSX.Element][] = [["compare", "Comparison", Comparison], ["fairness", "Fairness", Fairness], ["data", "Data and design", DataTab]];
export default function Models() {
  const [params, setParams] = useSearchParams(), tab = params.get("tab") ?? "compare", View = (TABS.find((t) => t[0] === tab) ?? TABS[0])[2];
  return <Page title="Model performance" intro="How the candidate models did on loans issued after everything they learned from.">
    <div className="tabs" role="tablist">{TABS.map(([k, n]) => <button key={k} role="tab" aria-selected={k === tab} onClick={() => setParams({ tab: k })}>{n}</button>)}</div><View /></Page>;
}
