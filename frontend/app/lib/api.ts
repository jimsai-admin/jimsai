export const API = process.env.NEXT_PUBLIC_JIMS_API ?? "http://localhost:8000";

export type Thread = { id: number; title: string; created: number; updated: number };

export type TraceStep = {
  stage: "hear" | "find" | "read" | "decide" | "remember" | "do" | "split" | "write" | "check";
  ms: number;
  [key: string]: unknown;
};

export type ReplyMeta = {
  kind: "tell" | "ask" | "do" | "multi";
  said?: string;
  parts?: ReplyMeta[];
  text: string;
  known: boolean;
  memory_ids: number[];
  evidence: string;
  confidence?: number;
  trace?: TraceStep[];
  why: { coverage?: number; lead?: number; confidence?: number; closest_memory?: number; ms_total?: number; reason?: string; source?: string };
};

export type User = {
  id: number;
  email: string;
  name: string;
  role: string;
  disabled: boolean;
  created: number;
  permissions: string[];
};

export type Message = {
  id: number;
  role: "user" | "assistant";
  text: string;
  meta?: ReplyMeta;
  created?: number;
  pending?: boolean;
};

export type Memory = { id: number; text: string; source: string; device: string; created: number };

const TOKEN = "jimsai:token";

export function token(): string | null {
  try {
    return localStorage.getItem(TOKEN);
  } catch {
    return null;
  }
}

export function setToken(t: string | null) {
  try {
    if (t) localStorage.setItem(TOKEN, t);
    else localStorage.removeItem(TOKEN);
  } catch {}
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

function headers(extra: HeadersInit = {}): HeadersInit {
  const t = token();
  return { "Content-Type": "application/json", ...(t ? { Authorization: `Bearer ${t}` } : {}), ...extra };
}

async function fail(res: Response): Promise<never> {
  let msg = res.statusText;
  try {
    msg = (await res.json()).detail ?? msg;
  } catch {}
  if (res.status === 401 && typeof window !== "undefined" && !location.pathname.startsWith("/login")) {
    setToken(null);
    location.href = "/login";
  }
  throw new ApiError(res.status, msg);
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${API}${path}`, { ...init, headers: headers(init.headers) });
  if (!res.ok) await fail(res);
  return res.json() as Promise<T>;
}

export type BaseInfo = {
  name: string;
  pointer: string;
  parameters: number;
  vocabulary: number;
  lifetime_words: number | null;
  grown_from: string | null;
  config: Record<string, unknown>;
  measurements: Record<string, unknown>;
  can_train: boolean;
};

export const api = {
  signup: (email: string, name: string, password: string) =>
    call<{ token: string; user: User }>("/api/auth/signup", { method: "POST", body: JSON.stringify({ email, name, password }) }),
  signin: (email: string, password: string) =>
    call<{ token: string; user: User }>("/api/auth/signin", { method: "POST", body: JSON.stringify({ email, password }) }),
  me: () => call<{ user: User; roles: Record<string, string[]>; permissions: Record<string, string> }>("/api/auth/me"),
  signoutEverywhere: () => call("/api/auth/signout-everywhere", { method: "POST" }),
  base: () => call<BaseInfo>("/api/base"),
  users: () => call<{ users: User[]; roles: Record<string, string[]>; permissions: Record<string, string> }>("/api/admin/users"),
  updateUser: (id: number, patch: { role?: string; disabled?: boolean }) =>
    call<User>(`/api/admin/users/${id}`, { method: "PATCH", body: JSON.stringify(patch) }),
  health: () => call<{ ok: boolean; ready: boolean; preview: string | null }>("/api/health"),
  threads: () => call<Thread[]>("/api/threads"),
  messages: (id: number) => call<Message[]>(`/api/threads/${id}/messages`),
  renameThread: (id: number, title: string) =>
    call(`/api/threads/${id}`, { method: "PATCH", body: JSON.stringify({ title }) }),
  deleteThread: (id: number) => call(`/api/threads/${id}`, { method: "DELETE" }),
  memories: () => call<Memory[]>("/api/memories"),
  remember: (text: string) => call<{ ids: number[] }>("/api/memories", { method: "POST", body: JSON.stringify({ text }) }),
  forget: (id: number) => call(`/api/memories/${id}`, { method: "DELETE" }),
};

export type ChatEvent =
  | { event: "thread"; data: { id: number; title: string } }
  | { event: "user"; data: Message }
  | { event: "token"; data: { text: string } }
  | { event: "error"; data: { detail: string } }
  | { event: "reply"; data: Message }
  | { event: "done"; data: object };

/** POST /api/chat and yield its server-sent events as they arrive. */
export async function* chat(text: string, threadId: number | null, signal?: AbortSignal): AsyncGenerator<ChatEvent> {
  const res = await fetch(`${API}/api/chat`, {
    method: "POST",
    headers: headers(),
    body: JSON.stringify({ text, thread_id: threadId, device: "web" }),
    signal,
  });
  if (!res.ok) await fail(res);
  if (!res.body) throw new ApiError(500, "no response body");
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      const ev = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (ev && data) yield { event: ev, data: JSON.parse(data) } as ChatEvent;
    }
  }
}
