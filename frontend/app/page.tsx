"use client";

import { Brain, Moon, PanelLeft, SquarePen, Sun } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import Composer from "./components/Composer";
import MemoryPanel from "./components/MemoryPanel";
import MessageView from "./components/MessageView";
import Sidebar from "./components/Sidebar";
import { api, chat, type Memory, type Message, type Thread } from "./lib/api";
import { useSession } from "./lib/session";
import { t } from "./lib/strings";

export default function ChatApp() {
  const session = useSession();
  const [threads, setThreads] = useState<Thread[]>([]);
  const [activeId, setActiveId] = useState<number | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [memories, setMemories] = useState<Memory[]>([]);
  const [busy, setBusy] = useState(false);
  const [sidebar, setSidebar] = useState(false);
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [status, setStatus] = useState<"ok" | "warming" | "offline">("ok");
  const [dark, setDark] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const refresh = useCallback(async () => {
    try {
      const [th, mem] = await Promise.all([api.threads(), api.memories()]);
      setThreads(th);
      setMemories(mem);
      setStatus("ok");
    } catch {
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    if (!session.user) return;
    refresh();
    api.health().then((h) => setPreview(h.preview)).catch(() => undefined);
    setDark(document.documentElement.getAttribute("data-theme") === "dark" ||
      (!document.documentElement.getAttribute("data-theme") && matchMedia("(prefers-color-scheme: dark)").matches));
    if (window.innerWidth >= 900) setSidebar(true);
  }, [refresh, session.user]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  const toggleTheme = () => {
    const next = dark ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("jimsai:theme", next);
    } catch {}
    setDark(!dark);
  };

  const open = async (id: number) => {
    setActiveId(id);
    if (window.innerWidth < 900) setSidebar(false);
    try {
      setMessages(await api.messages(id));
    } catch {
      setStatus("offline");
    }
  };

  const newChat = () => {
    abort.current?.abort();
    setActiveId(null);
    setMessages([]);
    if (window.innerWidth < 900) setSidebar(false);
  };

  const send = async (text: string) => {
    setBusy(true);
    const temp = Date.now();
    setMessages((m) => [...m, { id: -temp, role: "user", text }, { id: -temp - 1, role: "assistant", text: "", pending: true }]);
    const ctrl = new AbortController();
    abort.current = ctrl;
    try {
      const health = await api.health();
      if (!health.ready) setStatus("warming");
      let thread = activeId;
      for await (const ev of chat(text, activeId, ctrl.signal)) {
        if (ev.event === "thread") {
          thread = ev.data.id;
          setActiveId(ev.data.id);
        } else if (ev.event === "user") {
          setMessages((m) => m.map((x) => (x.id === -temp ? ev.data : x)));
        } else if (ev.event === "token") {
          // the answer as it is being written
          setMessages((m) => m.map((x) => (x.id === -temp - 1 ? { ...x, text: x.text + ev.data.text } : x)));
        } else if (ev.event === "error") {
          throw new Error(ev.data.detail);
        } else if (ev.event === "reply") {
          setMessages((m) => m.map((x) => (x.id === -temp - 1 ? ev.data : x)));
        }
      }
      setStatus("ok");
      if (thread !== null) {
        const [th, mem] = await Promise.all([api.threads(), api.memories()]);
        setThreads(th);
        setMemories(mem);
      }
    } catch (e) {
      if ((e as Error).name !== "AbortError") setStatus("offline");
      setMessages((m) => m.filter((x) => !x.pending));
    } finally {
      setBusy(false);
      abort.current = null;
    }
  };

  const forget = async (ids: number[]) => {
    for (const id of ids) await api.forget(id).catch(() => undefined);
    setMemories(await api.memories());
  };

  const empty = messages.length === 0;
  if (!session.user) return <div className="app loading" aria-busy="true" />;

  return (
    <div className={`app ${sidebar ? "withSidebar" : ""}`}>
      <Sidebar
        threads={threads}
        activeId={activeId}
        open={sidebar}
        onSelect={open}
        onNew={newChat}
        onRename={async (id, title) => {
          await api.renameThread(id, title);
          setThreads(await api.threads());
        }}
        onDelete={async (id) => {
          await api.deleteThread(id);
          if (id === activeId) newChat();
          setThreads(await api.threads());
        }}
        onClose={() => setSidebar(false)}
        onMemory={() => setMemoryOpen(true)}
        memoryCount={memories.length}
        user={session.user}
        can={session.can}
        onSignOut={session.signOut}
      />

      <main className="main">
        <header className="topbar">
          <div className="left">
            {!sidebar && (
              <>
                <button className="iconBtn" onClick={() => setSidebar(true)} aria-label="Open sidebar" title="Open sidebar">
                  <PanelLeft size={18} />
                </button>
                <button className="iconBtn" onClick={newChat} aria-label={t.newChat} title={t.newChat}>
                  <SquarePen size={18} />
                </button>
              </>
            )}
            <span className="model">MLM · JimsAI</span>
          </div>
          <div className="right">
            <button className="iconBtn" onClick={toggleTheme} aria-label={t.theme} title={t.theme}>
              {dark ? <Sun size={18} /> : <Moon size={18} />}
            </button>
            <button className="pillBtn" onClick={() => setMemoryOpen(true)}>
              <Brain size={16} /> {t.memory}
            </button>
          </div>
        </header>

        {status !== "ok" && <div className={`banner ${status}`}>{status === "offline" ? t.offline : t.warming}</div>}
        {preview && <div className="banner previewBanner">{t.preview}: {preview}</div>}

        {empty ? (
          <div className="welcome">
            <h1>{t.greeting}</h1>
            <Composer busy={busy} onSend={send} onStop={() => abort.current?.abort()} autoFocus />
            <div className="suggestions">
              {t.suggestions.map((s) => (
                <button key={s} onClick={() => send(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            <div className="scroll">
              <div className="thread">
                {messages.map((m, i) => (
                  <MessageView
                    key={m.id}
                    m={m}
                    question={m.role === "assistant" && i > 0 && messages[i - 1].role === "user" ? messages[i - 1].text : undefined}
                    onUndo={forget}
                    onRetry={(q) => !busy && send(q)}
                  />
                ))}
                <div ref={bottom} />
              </div>
            </div>
            <div className="dock">
              <Composer busy={busy} onSend={send} onStop={() => abort.current?.abort()} autoFocus />
              <p className="disclaimer">{t.disclaimer}</p>
            </div>
          </>
        )}
      </main>

      <MemoryPanel
        open={memoryOpen}
        memories={memories}
        onClose={() => setMemoryOpen(false)}
        onForget={(id) => forget([id])}
        onAdd={async (text) => {
          await api.remember(text);
          setMemories(await api.memories());
        }}
      />
    </div>
  );
}
