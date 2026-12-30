import type { ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { pct, type Factor, type Result } from "../api";

type Row = Record<string, any>;
export interface Series { key: string; name: string; color: string; dashed?: boolean }

/** Round, evenly spaced axis ticks covering lo..hi. */
export function niceTicks(lo: number, hi: number, count = 4): number[] {
  const raw = (hi - lo) / count || 1, mag = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999)!;
  const out: number[] = [];
  for (let i = Math.floor(lo / step + 1e-9); i <= Math.ceil(hi / step - 1e-9); i++) out.push(+(i * step).toPrecision(12));
  return out;
}
const span = (rows: Row[], keys: string[]) => { const v = rows.flatMap((r) => keys.map((k) => r[k])).filter((x) => typeof x === "number" && isFinite(x)); return [Math.min(...v), Math.max(...v)] as const; };

function Tip({ active, payload, label, series, fmt, labelFmt, extra }: any) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return <div className="tip"><b>{labelFmt ? labelFmt(label) : label}</b>
    {series.map((s: Series) => row[s.key] != null && <div key={s.key}>{s.name}: {fmt(row[s.key])}</div>)}{extra?.(row)}</div>;
}

export const Legend = ({ items }: { items: { name: string; color: string }[] }) =>
  <div className="legend">{items.map((s) => <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>)}</div>;

interface Common { rows: Row[]; x: string; fmt: (v: number) => string; height?: number; extra?: (r: Row) => ReactNode; reference?: { value: number; label: string } }

/** Drop needless zeros on tick labels: "10.0%" becomes "10%". */
const axis = (v: number, fmt: (v: number) => string) => fmt(v).replace(/\.0+(?=\D|$)/, "");

/** Names the dashed line above the plot, so the text never sits on top of the data. */
const RefKey = ({ label }: { label: string }) => <div className="legend"><span><i className="dash" />{label}</span></div>;

/** Vertical columns for ordered categories. */
export function Columns({ rows, x, y, name, fmt, height = 240, extra, reference }: Common & { y: string; name: string }) {
  const ticks = niceTicks(0, span(rows, [y])[1]);
  const few = rows.length <= 8; // named categories: show and wrap every label
  return <>{reference && <RefKey label={reference.label} />}<ResponsiveContainer width="100%" height={height}>
    <BarChart data={rows} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
      <CartesianGrid vertical={false} stroke="var(--line)" />
      <XAxis dataKey={x} tickLine={false} axisLine={{ stroke: "var(--axis)" }} interval={few ? 0 : "preserveStartEnd"} tick={few ? { width: 62 } : true} height={few ? 44 : 30} />
      <YAxis tickFormatter={(v) => axis(v, fmt)} tickLine={false} axisLine={false} width={52} ticks={ticks} domain={[0, ticks.at(-1)!]} />
      <Tooltip cursor={{ fill: "var(--sunken)" }} content={<Tip series={[{ key: y, name }]} fmt={fmt} extra={extra} />} />
      <Bar dataKey={y} fill="var(--s1)" maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
      {reference && <ReferenceLine y={reference.value} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" />}
    </BarChart>
  </ResponsiveContainer></>;
}

/** Horizontal bars for long category names, value printed at the tip. */
export function Bars({ rows, x, y, name, fmt, extra, reference }: Common & { y: string; name: string }) {
  return <ResponsiveContainer width="100%" height={rows.length * 30 + 34}>
    <BarChart data={rows} layout="vertical" margin={{ top: 18, right: 52, left: 0, bottom: 0 }}>
      <XAxis type="number" hide />
      <YAxis type="category" dataKey={x} width={150} tickLine={false} axisLine={{ stroke: "var(--axis)" }} interval={0} />
      <Tooltip cursor={{ fill: "var(--sunken)" }} content={<Tip series={[{ key: y, name }]} fmt={fmt} extra={extra} />} />
      <Bar dataKey={y} fill="var(--s1)" maxBarSize={16} radius={[0, 4, 4, 0]} isAnimationActive={false} label={{ position: "right", formatter: (v: any) => fmt(v), fill: "var(--ink)", stroke: "var(--surface)", strokeWidth: 5, paintOrder: "stroke" }} />
      {reference && <ReferenceLine x={reference.value} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" label={{ value: reference.label, position: "top" }} />}
    </BarChart>
  </ResponsiveContainer>;
}

/** One or more lines on a single axis. */
export function Lines({ rows, x, series, fmt, height = 250, extra, reference, numericX, xFmt, domain, diagonal }:
  Common & { series: Series[]; numericX?: boolean; xFmt?: (v: any) => string; domain?: [number, number] | "fit"; diagonal?: number }) {
  // Start at zero unless the caller asks to fit the data (used for signed SHAP effects)
  const [lo, hi] = span(rows, series.map((s) => s.key)), [xlo, xhi] = numericX ? span(rows, [x]) : [0, 0];
  const ticks = Array.isArray(domain) ? niceTicks(...domain) : niceTicks(domain === "fit" ? Math.min(lo, 0) : 0, Math.max(hi, reference?.value ?? 0));
  const xticks = numericX ? niceTicks(xlo, xhi, 5).filter((t) => t >= xlo - 1e-9 && t <= xhi + 1e-9) : undefined;
  return <>
    {series.length > 1 && <Legend items={series} />}{reference && <RefKey label={reference.label} />}
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={rows} margin={{ top: 14, right: 14, left: 0, bottom: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--line)" />
        <XAxis dataKey={x} type={numericX ? "number" : "category"} domain={numericX ? ["dataMin", "dataMax"] : undefined} ticks={xticks} tickFormatter={xFmt} tickLine={false} axisLine={{ stroke: "var(--axis)" }} minTickGap={28} />
        <YAxis tickFormatter={(v) => axis(v, fmt)} tickLine={false} axisLine={false} width={52} ticks={ticks} domain={[ticks[0], ticks.at(-1)!]} />
        <Tooltip content={<Tip series={series} fmt={fmt} labelFmt={xFmt} extra={extra} />} />
        {diagonal != null && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: diagonal, y: diagonal }]} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" />}
        {reference && <ReferenceLine y={reference.value} stroke="var(--ink-2)" strokeWidth={1.5} strokeDasharray="6 4" />}
        {series.map((s) => <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2} dot={rows.length <= 12 ? { r: 4, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 } : false}
          activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2 }} isAnimationActive={false} />)}
      </LineChart>
    </ResponsiveContainer>
  </>;
}

/** Diverging SHAP bars in score points. Red pushes risk up (score down), blue pushes it down. */
export function ShapBars({ factors }: { factors: Factor[] }) {
  const max = Math.max(...factors.map((f) => Math.abs(f.score_points)), 1);
  return <>
    <Legend items={[{ name: "Lowers risk", color: "var(--down)" }, { name: "Raises risk", color: "var(--up)" }]} />
    <div className="shap" role="list">
      {factors.map((f) => {
        const w = (Math.abs(f.score_points) / max) * 50, up = f.log_odds > 0;
        return <div role="listitem" key={f.feature} style={{ display: "contents" }}>
          <div className="name">{f.label}<small>{f.value}</small></div>
          <div className="track" title={`${f.label}: ${f.score_points > 0 ? "+" : ""}${f.score_points} score points`}>
            <div className="bar" style={{ width: `${w}%`, background: up ? "var(--up)" : "var(--down)", ...(up ? { left: "50%", borderRadius: "0 4px 4px 0" } : { right: "50%", borderRadius: "4px 0 0 4px" }) }} />
          </div>
          <div className="pts">{f.score_points > 0 ? "+" : ""}{f.score_points.toFixed(0)}</div>
        </div>;
      })}
    </div>
  </>;
}

/** PD on a scale split at the two configured band limits. */
export function PdMeter({ r }: { r: Result }) {
  const top = Math.max(0.5, Math.min(1, Math.ceil(r.probability_of_default * 10) / 10)), at = (v: number) => `${Math.min(100, (v / top) * 100)}%`;
  const { low_max_pd: lo, high_min_pd: hi } = r.bands;
  return <div className="meter" role="img" aria-label={`Probability of default ${pct(r.probability_of_default)}. Low is under ${pct(lo)}, High is ${pct(hi)} or more.`}>
    <div className="seg" style={{ left: 0, width: at(lo), background: "var(--good)" }} />
    <div className="seg" style={{ left: `calc(${at(lo)} + 2px)`, width: `calc(${at(hi - lo)} - 2px)`, background: "var(--warn)" }} />
    <div className="seg last" style={{ left: `calc(${at(hi)} + 2px)`, right: 0, background: "var(--crit)" }} />
    <div className="pin" style={{ left: at(r.probability_of_default) }} />
    <span className="tick" style={{ left: at(lo) }}>{pct(lo)}</span><span className="tick" style={{ left: at(hi) }}>{pct(hi)}</span>
  </div>;
}

/** SHAP beeswarm: each dot is a borrower, position is its effect, shade is how high the feature value is. */
export function Beeswarm({ features }: { features: { label: string; points?: { shap: number; rank: number | null }[] }[] }) {
  const rows = features.filter((f) => f.points), W = 700, left = 246, rowH = 34, H = rows.length * rowH + 34;
  const max = Math.max(...rows.flatMap((f) => f.points!.map((p) => Math.abs(p.shap)))), sx = (v: number) => left + ((v + max) / (2 * max)) * (W - left - 14);
  const ramp = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"];
  return <>
    <div className="legend"><span>Feature value:</span>{["Lowest", "", "", "", "Highest"].map((t, i) => <span key={i} style={{ marginRight: t ? 0 : -8 }}><i style={{ background: ramp[i], borderRadius: 9 }} />{t}</span>)}<span><i style={{ background: "var(--muted-mark)", borderRadius: 9 }} />Missing</span></div>
    <div className="scroll"><svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", minWidth: 520 }} role="img" aria-label="SHAP values by feature for 250 test borrowers">
      <line x1={sx(0)} x2={sx(0)} y1={0} y2={H - 26} stroke="var(--axis)" />
      {rows.map((f, i) => {
        const bins = new Map<number, number>(); // stack dots that share an x position
        return <g key={f.label}><text x={left - 12} y={i * rowH + 21} textAnchor="end" fontSize="13" fill="var(--ink)">{f.label}</text>
          {f.points!.map((p, j) => {
            const b = Math.round(sx(p.shap) / 4), n = bins.get(b) ?? 0; bins.set(b, n + 1);
            const dy = Math.min(13, Math.ceil(n / 2) * 2.4) * (n % 2 ? 1 : -1);
            return <circle key={j} cx={sx(p.shap)} cy={i * rowH + 17 + dy} r="2.6" fill={p.rank == null ? "var(--muted-mark)" : ramp[Math.min(4, Math.floor(p.rank * 5))]}><title>{`${f.label}: ${p.shap > 0 ? "+" : ""}${p.shap} log-odds`}</title></circle>;
          })}</g>;
      })}
      <text x={sx(-max)} y={H - 6} fontSize="12" fill="var(--ink-2)">Lowers risk</text><text x={sx(max)} y={H - 6} textAnchor="end" fontSize="12" fill="var(--ink-2)">Raises risk</text>
    </svg></div>
  </>;
}
