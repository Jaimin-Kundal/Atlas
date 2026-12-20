// The signed-in session lives in sessionStorage: it survives a page refresh but not closing the
// tab, and it is never written to localStorage (ADR-023). The token also expires server-side.

import type { User } from "./types";

const KEY = "atlas.session";

export interface Session {
  token: string;
  user: User;
  expiresAt: number; // epoch ms
}

export function loadSession(now: number = Date.now()): Session | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    if (!raw) return null;
    const session = JSON.parse(raw) as Session;
    if (typeof session.token !== "string" || session.expiresAt <= now) {
      sessionStorage.removeItem(KEY);
      return null;
    }
    return session;
  } catch {
    return null;
  }
}

export function saveSession(session: Session): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(session));
  } catch {
    // storage unavailable (private mode): the session just won't survive a refresh
  }
}

export function clearSession(): void {
  try {
    sessionStorage.removeItem(KEY);
  } catch {
    // ignore
  }
}
