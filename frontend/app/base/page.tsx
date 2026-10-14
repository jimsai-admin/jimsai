"use client";

import { ArrowLeft } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError, type BaseInfo } from "../lib/api";
import { useSession } from "../lib/session";
import { t } from "../lib/strings";

type Dict = Record<string, unknown>;

function num(x: unknown): string {
  return typeof x === "number" ? x.toLocaleString() : "—";
}

export default function Base() {
  const session = useSession();
  const [info, setInfo] = useState<BaseInfo | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!session.user) return;
    api.base().then(setInfo).catch((e) => setError(e instanceof ApiError ? e.message : t.offline));
  }, [session.user]);

  const m = (info?.measurements ?? {}) as Dict;
  const hearing = m.hearing as Dict | undefined;
  const finding = (m.memory_finding as Dict | undefined)?.word_vote as Dict | undefined;
  const refusal = m.refusal as Dict | undefined;

  return (
    <main className="page">
      <header className="pageHead">
        <Link href="/" className="iconBtn" aria-label={t.chats}>
          <ArrowLeft size={18} />
        </Link>
        <h1>{t.base}</h1>
      </header>
      {error && <p className="formError" role="alert">{error}</p>}
      {info && (
        <>
          <section className="card stats">
            <div><span className="muted">Brain</span><strong>{info.name}</strong></div>
            <div><span className="muted">Parameters</span><strong>{num(info.parameters)}</strong></div>
            <div><span className="muted">Vocabulary</span><strong>{num(info.vocabulary)}</strong></div>
            <div><span className="muted">Words read in its life</span><strong>{num(info.lifetime_words)}</strong></div>
            <div><span className="muted">Layers</span><strong>{num(info.config.layers)}</strong></div>
            <div><span className="muted">Width</span><strong>{num(info.config.d)}</strong></div>
          </section>

          <section className="card">
            <h2>Measured on data it never trained on</h2>
            <table className="table">
              <tbody>
                {hearing && (
                  <tr>
                    <td>Hearing tell / ask / do: real queries vs web sentences</td>
                    <td className="right">{String((hearing.real_queries_vs_web_sentences as Dict)?.accuracy_pct)}%</td>
                  </tr>
                )}
                {hearing && (
                  <tr>
                    <td>Hearing tell / ask / do: real assistant requests (MASSIVE)</td>
                    <td className="right">{String((hearing.massive_test as Dict)?.accuracy_pct)}%</td>
                  </tr>
                )}
                {finding && (
                  <tr>
                    <td>Finding the right memory in long personal conversations (LoCoMo, first pick, {num(((finding.locomo as Dict)?.all as Dict)?.n)} questions)</td>
                    <td className="right">{String(((finding.locomo as Dict)?.all as Dict)?.top1_pct)}%</td>
                  </tr>
                )}
                {finding && (
                  <tr>
                    <td>Finding the right memory for real Google searches (Natural Questions, 100 questions)</td>
                    <td className="right">{String((finding.nq as Dict)?.top1_pct)}%</td>
                  </tr>
                )}
                {refusal && (
                  <tr>
                    <td>Knowing when it doesn&apos;t know (balanced accuracy)</td>
                    <td className="right">{String((refusal.test_balanced_accuracy as Dict)?.learned_three_signals)}</td>
                  </tr>
                )}
              </tbody>
            </table>
          </section>

          <section className="card">
            <h2>Training</h2>
            <p className="muted">
              {info.can_train
                ? "Your role may train the base model. Training runs on Kaggle GPUs from the experiments folder for now; launching it from here comes next."
                : "Your role can read the base model but not train it."}
            </p>
          </section>
        </>
      )}
    </main>
  );
}
