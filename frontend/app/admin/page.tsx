"use client";

import { ArrowLeft, Check } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { api, ApiError, type User } from "../lib/api";
import { useSession } from "../lib/session";
import { t } from "../lib/strings";

export default function Admin() {
  const session = useSession();
  const [users, setUsers] = useState<User[]>([]);
  const [roles, setRoles] = useState<Record<string, string[]>>({});
  const [perms, setPerms] = useState<Record<string, string>>({});
  const [error, setError] = useState("");

  const load = async () => {
    try {
      const r = await api.users();
      setUsers(r.users);
      setRoles(r.roles);
      setPerms(r.permissions);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : t.offline);
    }
  };

  useEffect(() => {
    if (session.user) load();
  }, [session.user]);

  const update = async (id: number, patch: { role?: string; disabled?: boolean }) => {
    setError("");
    try {
      await api.updateUser(id, patch);
      await load();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : t.offline);
    }
  };

  return (
    <main className="page">
      <header className="pageHead">
        <Link href="/" className="iconBtn" aria-label={t.chats}>
          <ArrowLeft size={18} />
        </Link>
        <h1>{t.admin}</h1>
      </header>
      {error && <p className="formError" role="alert">{error}</p>}

      <section className="card">
        <table className="table">
          <thead>
            <tr>
              <th>Person</th>
              <th>Role</th>
              <th>Access</th>
            </tr>
          </thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.id} className={u.disabled ? "disabled" : ""}>
                <td>
                  <strong>{u.name}</strong>
                  <div className="muted small">{u.email}</div>
                </td>
                <td>
                  <select
                    value={u.role}
                    disabled={u.id === session.user?.id}
                    onChange={(e) => update(u.id, { role: e.target.value })}
                    aria-label={`Role for ${u.email}`}
                  >
                    {Object.keys(roles).map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                </td>
                <td>
                  <button
                    className="pillBtn"
                    disabled={u.id === session.user?.id}
                    onClick={() => update(u.id, { disabled: !u.disabled })}
                  >
                    {u.disabled ? "Enable" : "Disable"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h2>What each role can do</h2>
        <table className="table matrix">
          <thead>
            <tr>
              <th />
              {Object.keys(roles).map((r) => (
                <th key={r}>{r}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {Object.entries(perms).map(([p, desc]) => (
              <tr key={p}>
                <td>{desc}</td>
                {Object.entries(roles).map(([r, ps]) => (
                  <td key={r} className="center">
                    {ps.includes(p) && <Check size={16} strokeWidth={2.2} aria-label="allowed" className="ok" />}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </main>
  );
}
