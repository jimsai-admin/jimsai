"use client";

import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { t } from "../lib/strings";

type Props = { busy: boolean; onSend: (text: string) => void; onStop: () => void; autoFocus?: boolean };

export default function Composer({ busy, onSend, onStop, autoFocus }: Props) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  const send = () => {
    const v = text.trim();
    if (!v || busy) return;
    onSend(v);
    setText("");
  };

  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        send();
      }}
    >
      <textarea
        ref={ref}
        rows={1}
        value={text}
        placeholder={t.placeholder}
        aria-label={t.placeholder}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            send();
          }
        }}
      />
      {busy ? (
        <button type="button" className="sendBtn" onClick={onStop} aria-label="Stop">
          <Square size={14} fill="currentColor" />
        </button>
      ) : (
        <button type="submit" className="sendBtn" disabled={!text.trim()} aria-label="Send">
          <ArrowUp size={18} strokeWidth={2.4} />
        </button>
      )}
    </form>
  );
}
