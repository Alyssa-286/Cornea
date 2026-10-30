import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api } from "./api";
import type { Role, User } from "./types";

const RANK: Record<Role, number> = { viewer: 0, operator: 1, admin: 2 };

interface AuthState {
  user: User | null;
  checking: boolean;
  signIn: (u: string, p: string) => Promise<void>;
  signOut: () => Promise<void>;
  can: (role: Role) => boolean;
}

const Ctx = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [checking, setChecking] = useState(true);

  useEffect(() => {
    api.me().then(setUser).catch(() => setUser(null)).finally(() => setChecking(false));
    const onUnauthorized = () => setUser(null);
    window.addEventListener("cs:unauthorized", onUnauthorized);
    return () => window.removeEventListener("cs:unauthorized", onUnauthorized);
  }, []);

  const signIn = useCallback(async (u: string, p: string) => setUser(await api.login(u, p)), []);
  const signOut = useCallback(async () => { await api.logout().catch(() => undefined); setUser(null); }, []);
  const can = useCallback((role: Role) => !!user && RANK[user.role] >= RANK[role], [user]);

  return <Ctx.Provider value={{ user, checking, signIn, signOut, can }}>{children}</Ctx.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useAuth outside AuthProvider");
  return ctx;
}
