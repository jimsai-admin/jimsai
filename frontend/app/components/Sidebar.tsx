"use client";

import { Brain, Cpu, LogOut, MoreHorizontal, PanelLeftClose, Pencil, SquarePen, Trash2, Users } from "lucide-react";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { api, type Thread, type User } from "../lib/api";
import { t } from "../lib/strings";

function group(threads: Thread[]): [string, Thread[]][] {
  const now = new Date();
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const buckets: Record<string, Thread[]> = { [t.today]: [], [t.yesterday]: [], [t.week]: [], [t.older]: [] };
  for (const th of threads) {
    const u = th.updated;
    const key = u >= start ? t.today : u >= start - 86400 ? t.yesterday : u >= start - 7 * 86400 ? t.week : t.older;
    buckets[key].push(th);
  }
  return Object.entries(buckets).filter(([, v]) => v.length);
}

type Props = {
  threads: Thread[];
  activeId: number | null;
  open: boolean;
  onSelect: (id: number) => void;
  onNew: () => void;
  onRename: (id: number, title: string) => void;
  onDelete: (id: number) => void;
  onClose: () => void;
  onMemory: () => void;
  memoryCount: number;
  user: User | null;
  can: (p: string) => boolean;
  onSignOut: () => void;
};

export default function Sidebar(p: Props) {
  const [menu, setMenu] = useState<number | null>(null);
  const [account, setAccount] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const close = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenu(null);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);

  const commit = (id: number) => {
    if (draft.trim()) p.onRename(id, draft.trim());
    setEditing(null);
  };

  return (
    <>
      <div className={`scrim ${p.open ? "show" : ""}`} onClick={p.onClose} />
      <aside className={`sidebar ${p.open ? "open" : ""}`} aria-label="Chats">
        <div className="sideTop">
          <div className="brand">
            <img src="/icon.svg" alt="" width={24} height={24} />
            <span>JimsAI</span>
          </div>
          <button className="iconBtn" onClick={p.onClose} aria-label="Close sidebar" title="Close sidebar">
            <PanelLeftClose size={18} />
          </button>
        </div>

        <button className="sideItem strong" onClick={p.onNew}>
          <SquarePen size={17} /> {t.newChat}
        </button>
        <button className="sideItem" onClick={p.onMemory}>
          <Brain size={17} /> {t.memory}
          {p.memoryCount > 0 && <span className="count">{p.memoryCount}</span>}
        </button>

        <nav className="threadList">
          {group(p.threads).map(([label, items]) => (
            <section key={label}>
              <h3>{label}</h3>
              {items.map((th) => (
                <div key={th.id} className={`threadRow ${th.id === p.activeId ? "active" : ""}`}>
                  {editing === th.id ? (
                    <input
                      className="renameInput"
                      autoFocus
                      value={draft}
                      onChange={(e) => setDraft(e.target.value)}
                      onBlur={() => commit(th.id)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") commit(th.id);
                        if (e.key === "Escape") setEditing(null);
                      }}
                    />
                  ) : (
                    <button className="threadTitle" onClick={() => p.onSelect(th.id)} title={th.title}>
                      {th.title}
                    </button>
                  )}
                  <button
                    className="iconBtn rowMenuBtn"
                    aria-label="Chat options"
                    onClick={() => setMenu(menu === th.id ? null : th.id)}
                  >
                    <MoreHorizontal size={16} />
                  </button>
                  {menu === th.id && (
                    <div className="menu" ref={menuRef} role="menu">
                      <button
                        role="menuitem"
                        onClick={() => {
                          setDraft(th.title);
                          setEditing(th.id);
                          setMenu(null);
                        }}
                      >
                        <Pencil size={15} /> {t.rename}
                      </button>
                      <button
                        role="menuitem"
                        className="danger"
                        onClick={() => {
                          p.onDelete(th.id);
                          setMenu(null);
                        }}
                      >
                        <Trash2 size={15} /> {t.delete}
                      </button>
                    </div>
                  )}
                </div>
              ))}
            </section>
          ))}
        </nav>

        <div className="accountWrap">
          {account && (
            <div className="menu up" role="menu">
              {p.can("users.manage") && (
                <Link href="/admin" role="menuitem">
                  <Users size={15} /> {t.admin}
                </Link>
              )}
              {p.can("base.read") && (
                <Link href="/base" role="menuitem">
                  <Cpu size={15} /> {t.base}
                </Link>
              )}
              <button role="menuitem" onClick={async () => { await api.signoutEverywhere().catch(() => undefined); p.onSignOut(); }}>
                <LogOut size={15} /> {t.signOutAll}
              </button>
              <button role="menuitem" onClick={p.onSignOut}>
                <LogOut size={15} /> {t.signOut}
              </button>
            </div>
          )}
          <button className="account" onClick={() => setAccount(!account)} aria-expanded={account}>
            <span className="avatar">{(p.user?.name || p.user?.email || "?").slice(0, 1).toUpperCase()}</span>
            <span className="who">
              <span>{p.user?.name}</span>
              <span className="muted">{p.user?.role}</span>
            </span>
          </button>
        </div>
      </aside>
    </>
  );
}
