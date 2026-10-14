"use client";

import { Plus, Search, Trash2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { Memory } from "../lib/api";
import { t } from "../lib/strings";

type Props = {
  open: boolean;
  memories: Memory[];
  onClose: () => void;
  onForget: (id: number) => void;
  onAdd: (text: string) => Promise<void>;
};

function when(ts: number): string {
  return new Date(ts * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

export default function MemoryPanel({ open, memories, onClose, onForget, onAdd }: Props) {
  const [q, setQ] = useState("");
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!open) return;
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [open, onClose]);
  const shown = useMemo(
    () => [...memories].reverse().filter((m) => m.text.toLowerCase().includes(q.toLowerCase())),
    [memories, q],
  );

  return (
    <>
      <div className={`scrim right ${open ? "show" : ""}`} onClick={onClose} />
      <aside className={`memoryPanel ${open ? "open" : ""}`} aria-label={t.memoryTitle} aria-hidden={!open}>
        <header>
          <h2>{t.memoryTitle}</h2>
          <button className="iconBtn" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </header>
        <p className="note">{t.memoryNote}</p>

        <form
          className="memAdd"
          onSubmit={async (e) => {
            e.preventDefault();
            if (!draft.trim() || busy) return;
            setBusy(true);
            try {
              await onAdd(draft.trim());
              setDraft("");
            } finally {
              setBusy(false);
            }
          }}
        >
          <input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder={t.memoryAdd} />
          <button className="iconBtn" type="submit" disabled={!draft.trim() || busy} aria-label={t.memoryAdd}>
            <Plus size={18} />
          </button>
        </form>

        {memories.length > 3 && (
          <label className="memSearch">
            <Search size={15} />
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder={t.memorySearch} />
          </label>
        )}

        <ul className="memList">
          {memories.length === 0 && <li className="empty">{t.memoryEmpty}</li>}
          {shown.map((m) => (
            <li key={m.id}>
              <div>
                <p>{m.text}</p>
                <span className="muted">
                  {when(m.created)}
                  {m.device ? ` · ${m.device}` : ""}
                </span>
              </div>
              <button className="iconBtn" onClick={() => onForget(m.id)} aria-label={`${t.forget}: ${m.text}`} title={t.forget}>
                <Trash2 size={16} />
              </button>
            </li>
          ))}
        </ul>
      </aside>
    </>
  );
}
