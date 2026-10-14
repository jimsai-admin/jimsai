"use client";

import { useState } from "react";
import { api, ApiError, setToken } from "../lib/api";
import { t } from "../lib/strings";

export default function Login() {
  const [mode, setMode] = useState<"in" | "up">("in");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const r = mode === "in" ? await api.signin(email, password) : await api.signup(email, name, password);
      setToken(r.token);
      location.href = "/";
    } catch (err) {
      setError(err instanceof ApiError ? err.message : t.offline);
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="auth">
      <div className="authCard">
        <img src="/icon.svg" alt="" width={40} height={40} />
        <h1>{t.loginTitle}</h1>
        <p className="muted">{t.loginSub}</p>
        <form onSubmit={submit}>
          {mode === "up" && (
            <label>
              {t.name}
              <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
            </label>
          )}
          <label>
            {t.email}
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
          </label>
          <label>
            {t.password}
            <input
              type="password"
              required
              minLength={mode === "up" ? 8 : undefined}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={mode === "in" ? "current-password" : "new-password"}
            />
          </label>
          {error && <p className="formError" role="alert">{error}</p>}
          <button className="primary" type="submit" disabled={busy}>
            {mode === "in" ? t.signIn : t.signUp}
          </button>
        </form>
        <p className="switch">
          {mode === "in" ? t.noAccount : t.haveAccount}{" "}
          <button onClick={() => { setMode(mode === "in" ? "up" : "in"); setError(""); }}>
            {mode === "in" ? t.signUp : t.signIn}
          </button>
        </p>
      </div>
    </main>
  );
}
