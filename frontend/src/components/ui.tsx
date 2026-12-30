import { useState, type ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Band } from "../api";

/** Risk band as shape + word + colour, so it never relies on colour alone. */
export function RiskBadge({ band }: { band: Band }) {
  const shape = {
    Low: <circle cx="6" cy="6" r="5" fill="var(--good)" />,
    Medium: <path d="M6 1 11 6 6 11 1 6Z" fill="var(--warn)" />,
    High: <path d="M6 1 11.5 11H.5Z" fill="var(--crit)" />,
  }[band];
  return <span className={`badge ${band}`}><svg width="12" height="12" aria-hidden>{shape}</svg>{band} risk</span>;
}

export function Page({ title, intro, actions, children }: { title: string; intro: string; actions?: ReactNode; children: ReactNode }) {
  return <>
    <div className="head"><div><h1>{title}</h1><p>{intro}</p></div>{actions}</div>
    {children}
  </>;
}

export function Card({ title, sub, span = "c12", actions, children }: { title?: string; sub?: ReactNode; span?: string; actions?: ReactNode; children: ReactNode }) {
  return <section className={`card ${span}`} aria-label={title}>
    {title && <header><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{actions}</header>}
    {children}
  </section>;
}

export type Column<T> = { head: string; cell: (r: T) => ReactNode; num?: boolean };
export function Table<T>({ rows, cols }: { rows: T[]; cols: Column<T>[] }) {
  return <div className="scroll"><table>
    <thead><tr>{cols.map((c) => <th key={c.head} className={c.num ? "n" : ""}>{c.head}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i}>{cols.map((c) => <td key={c.head} className={c.num ? "n" : ""}>{c.cell(r)}</td>)}</tr>)}</tbody>
  </table></div>;
}

/** Chart card with a switch to the same data as a table. */
export function ChartCard<T>({ rows, cols, children, ...card }: { title: string; sub?: ReactNode; span?: string; rows: T[]; cols: Column<T>[]; children: ReactNode }) {
  const [table, setTable] = useState(false);
  return <Card {...card} actions={<button className="btn ghost small" aria-pressed={table} onClick={() => setTable(!table)}>{table ? "Chart" : "Table"}</button>}>
    {table ? <Table rows={rows} cols={cols} /> : children}
  </Card>;
}

export function Tile({ label, value, foot, span = "c3" }: { label: string; value: ReactNode; foot?: ReactNode; span?: string }) {
  return <div className={`card tile ${span}`}><div className="label">{label}</div><div className="value">{value}</div>{foot && <div className="foot">{foot}</div>}</div>;
}

export const Loading = () => <p className="sub" role="status">Loading…</p>;
export const Failure = ({ text }: { text: string }) => <div className="alert error" role="alert">{text}</div>;

/** Show loading, error or content for one request. */
export function Load<T>({ state, children }: { state: { data?: T; error?: string; loading: boolean }; children: (d: T) => ReactNode }) {
  if (state.error) return <Failure text={state.error} />;
  return state.data ? <>{children(state.data)}</> : <Loading />;
}

export const Md = ({ children }: { children: string }) => <div className="md"><Markdown remarkPlugins={[remarkGfm]}>{children}</Markdown></div>;

/** Save text as a file from the browser. */
export function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  URL.revokeObjectURL(url);
}
