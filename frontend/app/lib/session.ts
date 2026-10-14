"use client";

import { useEffect, useState } from "react";
import { api, setToken, token, type User } from "./api";

/** The signed-in person; sends anyone without a session to /login. */
export function useSession(): { user: User | null; can: (p: string) => boolean; signOut: () => void } {
  const [user, setUser] = useState<User | null>(null);

  useEffect(() => {
    if (!token()) {
      location.href = "/login";
      return;
    }
    api.me().then((r) => setUser(r.user)).catch(() => undefined);
  }, []);

  return {
    user,
    can: (p: string) => !!user?.permissions.includes(p),
    signOut: () => {
      setToken(null);
      location.href = "/login";
    },
  };
}
