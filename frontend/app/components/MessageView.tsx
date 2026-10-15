"use client";

import { Activity, Check, ChevronDown, Copy, RotateCcw, Undo2 } from "lucide-react";
import { useState } from "react";
import type { Message, TraceStep } from "../lib/api";
import Markdown from "./Markdown";
import { t } from "../lib/strings";

function replyText(m: Message): string {
  const meta = m.meta;
  if (!meta) return m.text;
  if (meta.kind === "tell") return t.told;
  if (meta.kind === "do") return t.cantDo;
  if (!meta.known) return t.dontKnow;
  return meta.text;
}

const pct = (x: unknown) => `${Math.round(Number(x) * 100)}%`;

function stepSummary(s: TraceStep): string {
  switch (s.stage) {
    case "hear":
      return t.heardAs[String(s.heard)] ?? String(s.heard);
    case "find":
      return s.detail ? String(s.detail) : `${pct(s.coverage)} of your question matched a memory`;
    case "read":
      return s.span ? `found "${s.span}"` : "found no answer in it";
    case "decide":
      return s.answered ? "answered" : "said it doesn't know";
    case "remember":
      return String(s.detail ?? "stored");
    default:
      return String(s.detail ?? "");
  }
}

function StepRaw({ s }: { s: TraceStep }) {
  const rows: [string, string][] = [];
  if (s.probabilities) {
    for (const [k, v] of Object.entries(s.probabilities as Record<string, number>)) rows.push([k, pct(v)]);
  }
  if (s.lead != null) rows.push(["lead over next memory", pct(s.lead)]);
  if (s.pointer_margin != null) rows.push(["answer score vs no answer", String(s.pointer_margin)]);
  if (s.p_know != null) rows.push(["probability it knows", pct(s.p_know)]);
  if (s.rule) rows.push(["rule", String(s.rule)]);
  const cands = s.candidates as { memory: number; text: string; matched: number }[] | undefined;
  if (!rows.length && !cands) return null;
  return (
    <div className="raw">
      {rows.map(([k, v]) => (
        <div key={k}>
          <span>{k}</span>
          <span>{v}</span>
        </div>
      ))}
      {cands && (
        <ol>
          {cands.map((c) => (
            <li key={c.memory}>
              <span className="muted">#{c.memory} · {pct(c.matched)}</span> {c.text}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

function Trace({ m }: { m: Message }) {
  const meta = m.meta!;
  const conf = meta.confidence ?? 0;
  return (
    <div className="trace">
      <div className="confRow">
        <span>{t.confidence}</span>
        <div className="bar" role="meter" aria-valuenow={Math.round(conf * 100)} aria-valuemin={0} aria-valuemax={100}>
          <div style={{ width: pct(conf) }} />
        </div>
        <strong>{pct(conf)}</strong>
      </div>
      <p className="muted small">{meta.kind === "ask" ? t.confAnswer : t.confHeard}</p>
      <ol className="steps">
        {(meta.trace ?? []).map((s, i) => (
          <li key={i}>
            <div className="stepHead">
              <span className="dot" />
              <strong>{t.stages[s.stage] ?? s.stage}</strong>
              <span className="muted">{stepSummary(s)}</span>
              <span className="ms">{s.ms} ms</span>
            </div>
            <StepRaw s={s} />
          </li>
        ))}
      </ol>
    </div>
  );
}

function Evidence({ m }: { m: Message }) {
  const [open, setOpen] = useState(false);
  const meta = m.meta!;
  if (!meta.evidence) return null;
  return (
    <div className="evidence">
      <button className="evidenceToggle" onClick={() => setOpen(!open)} aria-expanded={open}>
        {meta.known ? t.fromMemory : t.closestMemory}
        <ChevronDown size={14} className={open ? "rot" : ""} />
      </button>
      {open && (
        <blockquote>
          <Markdown text={meta.evidence} />
        </blockquote>
      )}
    </div>
  );
}

type Props = { m: Message; question?: string; onUndo: (ids: number[]) => Promise<void>; onRetry: (q: string) => void };

export default function MessageView({ m, question, onUndo, onRetry }: Props) {
  if (m.role === "user") {
    return (
      <div className="msg user">
        <div className="bubble">{m.text}</div>
      </div>
    );
  }

  if (m.pending && m.text) {
    return (
      <div className="msg assistant">
        <div className="answer streaming">
          <Markdown text={m.text} />
        </div>
      </div>
    );
  }

  if (m.pending) {
    return (
      <div className="msg assistant">
        <div className="thinking" aria-label="Thinking">
          <span />
          <span />
          <span />
        </div>
      </div>
    );
  }

  if (m.meta?.kind === "multi" && m.meta.parts?.length) {
    return (
      <div className="msg assistant">
        {m.meta.parts.map((part, i) => (
          <div className="part" key={i}>
            <p className="said">{part.said}</p>
            <ReplyBody
              m={{ id: m.id * 100 + i, role: "assistant", text: part.text, meta: part }}
              question={part.kind === "ask" ? part.said : undefined}
              onUndo={onUndo}
              onRetry={onRetry}
            />
          </div>
        ))}
      </div>
    );
  }

  return (
    <div className="msg assistant">
      <ReplyBody m={m} question={question} onUndo={onUndo} onRetry={onRetry} />
    </div>
  );
}

function ReplyBody({ m, question, onUndo, onRetry }: Props) {
  const [copied, setCopied] = useState(false);
  const [undone, setUndone] = useState(false);
  const [showTrace, setShowTrace] = useState(false);
  const text = replyText(m);
  const meta = m.meta;
  const refused = meta && meta.kind === "ask" && !meta.known;

  return (
    <>
      <div className={`answer ${refused ? "refused" : ""}`}>
        <Markdown text={text} />
      </div>
      {meta?.kind === "ask" && meta.known && meta.why?.source === "general" && (
        <p className="sourceNote">{t.generalAnswer}</p>
      )}
      {meta?.kind === "ask" && <Evidence m={m} />}
      <div className="actions">
        {meta?.kind === "tell" && meta.memory_ids.length > 0 && (
          <span className="chip">
            {undone ? t.undone : t.savedToMemory}
            {!undone && (
              <button
                onClick={async () => {
                  await onUndo(meta.memory_ids);
                  setUndone(true);
                }}
              >
                <Undo2 size={13} /> {t.undo}
              </button>
            )}
          </span>
        )}
        {meta?.kind === "ask" && meta.known && (
          <button
            className="iconBtn small"
            aria-label={t.copy}
            title={copied ? t.copied : t.copy}
            onClick={() => {
              navigator.clipboard?.writeText(text);
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? <Check size={15} /> : <Copy size={15} />}
          </button>
        )}
        {meta?.kind === "ask" && question && (
          <button className="iconBtn small" aria-label={t.retry} title={t.retry} onClick={() => onRetry(question)}>
            <RotateCcw size={15} />
          </button>
        )}
        {meta?.trace && (
          <button
            className={`iconBtn small ${showTrace ? "on" : ""}`}
            aria-label={t.details}
            title={t.details}
            aria-expanded={showTrace}
            onClick={() => setShowTrace(!showTrace)}
          >
            <Activity size={15} />
          </button>
        )}
        {meta?.confidence != null && !showTrace && <span className="confHint">{pct(meta.confidence)}</span>}
      </div>
      {showTrace && <Trace m={m} />}
    </>
  );
}
