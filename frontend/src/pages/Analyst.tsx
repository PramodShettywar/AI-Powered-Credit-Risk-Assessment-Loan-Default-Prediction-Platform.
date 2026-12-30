import { useEffect, useRef, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { post } from "../api";
import { useConfig } from "../App";
import { Card, download, Md, Page } from "../components/ui";

type Msg = { role: "user" | "assistant"; content: string; mode?: string; sources?: string[]; unverified_figures?: string[]; notice?: string | null; failed?: boolean };
const GENERAL = ["Which loan categories have higher default rates?", "How does credit risk vary across income groups?", "What is the expected credit loss?", "Which segments require additional investigation?", "What are the major factors contributing to default?", "How accurate is the model?", "Is the model fair?", "Generate a portfolio report"];
const BORROWER = ["Why did this borrower get this estimate?", "What should I verify for this borrower?", "Generate a report for this borrower"];

export default function Analyst() {
  const cfg = useConfig(), [params, setParams] = useSearchParams(), assessment = params.get("assessment"), loan = params.get("loan");
  const [log, setLog] = useState<Msg[]>([]), [text, setText] = useState(""), [busy, setBusy] = useState(false), end = useRef<HTMLDivElement>(null);
  useEffect(() => { if (log.length) end.current?.scrollIntoView?.({ block: "nearest" }); }, [log, busy]);

  async function send(message: string) {
    if (!message.trim() || busy) return;
    const history = log.filter((m) => !m.failed).slice(-10).map(({ role, content }) => ({ role, content: content.slice(0, 20000) }));
    setLog((l) => [...l, { role: "user", content: message }]); setText(""); setBusy(true);
    try {
      const r = await post<any>("/api/assistant/chat", { message, history, assessment_id: assessment ? Number(assessment) : null, loan_id: loan });
      setLog((l) => [...l, { role: "assistant", content: r.answer, ...r }]);
    } catch (e) { setLog((l) => [...l, { role: "assistant", content: (e as Error).message, failed: true }]); } finally { setBusy(false); }
  }
  const subject = assessment ? `Assessment ${assessment}` : loan ? `Loan ${loan}` : null;
  return <Page title="AI credit analyst" intro={cfg.assistant_mode === "llm" ? "Answers are written by a language model that can only read this platform's results." : "Running in built-in mode: answers are assembled by rules from this platform's results, with no language model."}>
    <div className="grid">
      <section className="card chat c8" aria-label="Conversation">
        <div className="log" aria-live="polite">
          {!log.length && <p className="sub">Ask about a borrower, the portfolio or the model, or pick a question to start.</p>}
          {log.map((m, i) => <div key={i} className={`msg ${m.role}`} role={m.failed ? "alert" : undefined}>{m.role === "user" ? m.content : <Md>{m.content}</Md>}
            {m.notice && <p className="meta">{m.notice}</p>}
            {!!m.unverified_figures?.length && <div className="alert" style={{ marginTop: 8 }}>Check these figures, which do not appear in the source data: {m.unverified_figures.join(", ")}</div>}
            {!!m.sources?.length && <div className="meta row">Source: {m.sources.map((s) => s.replace(/^get_/, "").replace(/_/g, " ")).join(", ")}{m.content.startsWith("# ") && <button className="btn ghost small" onClick={() => download("creditwise-report.md", m.content)}>Download report</button>}</div>}</div>)}
          {busy && <p className="sub" role="status">Working on it…</p>}<div ref={end} />
        </div>
        <form className="composer" onSubmit={(e: FormEvent) => { e.preventDefault(); send(text); }}><input aria-label="Your question" value={text} maxLength={2000} onChange={(e) => setText(e.target.value)} placeholder="Ask a credit risk question" /><button className="btn" disabled={busy || !text.trim()}>Send</button></form>
      </section>
      <div className="c4 stack">
        <Card title={subject ?? "No borrower selected"} actions={subject && <button className="btn ghost small" onClick={() => setParams({})}>Clear</button>}>
          {subject ? <div className="chips">{BORROWER.map((q) => <button key={q} disabled={busy} onClick={() => send(q)}>{q}</button>)}</div> : <p className="sub">Open a borrower from Credit assessment or Explainability to ask about them here.</p>}</Card>
        <Card title="Questions to try"><div className="chips">{GENERAL.map((q) => <button key={q} disabled={busy} onClick={() => send(q)}>{q}</button>)}</div></Card>
      </div>
    </div>
  </Page>;
}
