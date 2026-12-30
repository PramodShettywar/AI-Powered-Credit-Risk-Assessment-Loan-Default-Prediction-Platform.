import { Link } from "react-router-dom";
import { pct, usd, type Result } from "../api";
import { PdMeter } from "./charts";
import { RiskBadge } from "./ui";

/** Headline result shared by the assessment and explainability pages. */
export function ResultPanel({ r, query }: { r: Result; query?: string }) {
  return <div className="stack">
    <div className="row" style={{ justifyContent: "space-between" }}>
      <div><div className="hero" data-testid="pd">{pct(r.probability_of_default)}</div><p className="sub">Estimated probability of default within {r.horizon_months} months</p></div>
      <RiskBadge band={r.risk_category} />
    </div>
    <PdMeter r={r} />
    <div className="grid">
      <div className="c6"><p className="sub">CreditWise score</p><b>{r.credit_score}</b> <span className="sub">of 850, higher is safer</span></div>
      <div className="c6"><p className="sub">Expected loss</p><b>{usd(r.expected_loss.amount)}</b> <span className="sub">at {pct(r.expected_loss.lgd, 0)} loss given default</span></div>
      <div className="c12"><p className="sub">Borrower segment</p>{r.segment.name} <span className="sub">({pct(r.segment.observed_default_rate)} observed default rate)</span></div>
    </div>
    {r.data_warnings.length > 0 && <div className="alert"><ul>{r.data_warnings.map((w) => <li key={w}>{w}</li>)}</ul></div>}
    {query && <div className="row noprint"><Link className="btn" to={`/explain?${query}`}>See full explanation</Link><Link className="btn ghost" to={`/analyst?${query}`}>Ask the AI analyst</Link></div>}
  </div>;
}

export function Verification({ r }: { r: Result }) {
  return <ul className="stack" style={{ margin: 0, paddingLeft: 18, gap: 9 }}>{r.verification_steps.map((s) => <li key={s.step}><b style={{ fontWeight: 600 }}>{s.step}</b><div className="sub">{s.reason}</div></li>)}</ul>;
}
