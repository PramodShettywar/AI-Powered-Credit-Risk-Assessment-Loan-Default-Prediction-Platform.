import { Link } from "react-router-dom";
import { compact, num, pct, usd, useApi, type Rates, type Summary } from "../api";
import { Columns, Lines } from "../components/charts";
import { Card, ChartCard, Load, Page, RiskBadge, Table, Tile } from "../components/ui";

const BAND_COLOR = { Low: "var(--good)", Medium: "var(--warn)", High: "var(--crit)" };
type Watch = { segment: string; dimensions: string[]; loans: number; observed_default_rate: number; mean_pd: number; reasons: string[] };

export default function Overview() {
  const summary = useApi<Summary>("/api/portfolio/summary");
  const trend = useApi<(Rates & { year: number })[]>("/api/portfolio/trend");
  const risk = useApi<{ ecl: any; watchlist: Watch[]; score_histogram: { from: number; to: number; n: number }[] }>("/api/portfolio/risk");
  return <Page title="Executive overview" intro="LendingClub consumer loans issued 2007 to 2018, as recorded in March 2019." actions={<Link className="btn" to="/assess">Assess a borrower</Link>}>
    <Load state={summary}>{(s) => <>
      <div className="grid">
        <Tile label="Loans" value={num(s.loans)} foot={`${usd(s.funded)} funded in total`} />
        <Tile label="Default rate (observed)" value={pct(s.default_rate)} foot={`Within 36 months, on ${compact(s.loans_with_outcome)} loans with a complete outcome`} />
        <Tile label="Outstanding exposure" value={usd(s.outstanding)} foot="Principal still owed at the snapshot" />
        <Tile label="Expected default rate (estimated)" value={pct(s.expected_default_rate)} foot="Average model PD, loans issued Jan-Oct 2015" />
      </div>
      <div className="grid">
        <Card span="c7" title="Risk distribution" sub={s.risk_distribution_scope}>
          <div style={{ display: "flex", gap: 2, height: 28, marginBottom: 14 }} role="img" aria-label={s.risk_distribution.map((b) => `${b.band} ${pct(b.share, 0)}`).join(", ")}>
            {s.risk_distribution.map((b) => <div key={b.band} title={`${b.band}: ${num(b.n)} loans`} style={{ width: `${b.share * 100}%`, background: BAND_COLOR[b.band], borderRadius: 4, color: b.band === "Medium" ? "#0b0b0b" : "#fff", padding: "3px 9px", fontWeight: 600, fontSize: 13 }}>{pct(b.share, 0)}</div>)}
          </div>
          <Table rows={s.risk_distribution} cols={[{ head: "Band", cell: (b) => <RiskBadge band={b.band} /> }, { head: "Loans", num: true, cell: (b) => num(b.n) }, { head: "Estimated PD", num: true, cell: (b) => pct(b.mean_pd) },
            { head: "Observed", num: true, cell: (b) => pct(b.observed_default_rate) }, { head: "Share of defaults", num: true, cell: (b) => pct(b.share_of_defaults) }]} />
        </Card>
        <Card span="c5" title="Expected credit loss" sub="Loans issued Jan-Oct 2015, predicted at origination">
          <Load state={risk}>{({ ecl }) => <div className="stack">
            <div><div className="hero" style={{ fontSize: 40 }}>{usd(ecl.scenarios.base.ecl)}</div><p className="sub">{pct(ecl.scenarios.base.ecl_rate)} of {usd(ecl.funded)} funded (estimated)</p></div>
            <p>The loss that actually occurred was <b>{usd(ecl.realised_loss)}</b>, so the estimate was {pct(Math.abs(1 - ecl.scenarios.base.ecl / ecl.realised_loss))} {ecl.scenarios.base.ecl < ecl.realised_loss ? "too low" : "too high"}.</p>
            <Link to="/portfolio?tab=loss">Test other loss assumptions</Link>
          </div>}</Load>
        </Card>
      </div>
    </>}</Load>
    <div className="grid">
      <Load state={trend}>{(t) => { const rows = t.filter((r) => r.default_rate != null).map((r) => ({ ...r, year: String(r.year) })); return <ChartCard span="c6" title="Default rate by origination year" sub="Observed within 36 months. 2015 covers January to October." rows={rows}
        cols={[{ head: "Year", cell: (r) => r.year }, { head: "Loans", num: true, cell: (r) => num(r.loans) }, { head: "Default rate", num: true, cell: (r) => pct(r.default_rate) }]}>
        <Lines rows={rows} x="year" series={[{ key: "default_rate", name: "Default rate", color: "var(--s1)" }]} fmt={(v) => pct(v)} extra={(r) => <div>{num(r.loans_with_outcome)} loans</div>} />
      </ChartCard>; }}</Load>
      <Load state={risk}>{(r) => { const rows = r.score_histogram.map((h) => ({ ...h, label: pct(h.from, 1) })); return <ChartCard span="c6" title="How estimated risk is spread" sub="Number of 2015 loans by estimated probability of default" rows={rows}
        cols={[{ head: "PD range", cell: (h) => `${pct(h.from)} to ${pct(h.to)}` }, { head: "Loans", num: true, cell: (h) => num(h.n) }]}>
        <Columns rows={rows} x="label" y="n" name="Loans" fmt={compact} extra={(h) => <div>PD {pct(h.from)} to {pct(h.to)}</div>} />
      </ChartCard>; }}</Load>
    </div>
    <Card title="Segments that need investigation" sub="Default rate reliably above 1.4x average, or defaults the model under-predicts (99% confidence)">
      <Load state={risk}>{(r) => <Table rows={r.watchlist} cols={[{ head: "Segment", cell: (w) => w.segment }, { head: "Loans", num: true, cell: (w) => num(w.loans) },
        { head: "Observed default rate", num: true, cell: (w) => pct(w.observed_default_rate) }, { head: "Estimated PD", num: true, cell: (w) => pct(w.mean_pd) }, { head: "Why", cell: (w) => w.reasons.join("; ") }]} />}</Load>
    </Card>
  </Page>;
}
