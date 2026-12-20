import { useState, type FormEvent } from "react";
import { api, ApiError } from "../api";
import ErrorNotice from "../components/ErrorNotice";
import type { Session } from "../session";

interface Props {
  notice: string | null;
  onSignedIn: (session: Session) => void;
}

export default function Login({ notice, onSignedIn }: Props) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await api.login(email.trim(), password);
      onSignedIn({
        token: res.access_token,
        user: res.user,
        expiresAt: Date.now() + res.expires_in * 1000,
      });
    } catch (err) {
      const wrongCredentials = err instanceof ApiError && err.status === 401;
      setError(wrongCredentials ? new ApiError(401, "Email or password is incorrect.") : err);
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center px-4">
      <div className="w-full max-w-sm">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Atlas</h1>
        <p className="mt-1 text-sm text-slate-600">
          Answers with citations over your workspace's documents.
        </p>

        <form onSubmit={submit} className="mt-6 space-y-4 rounded-lg bg-white p-5 shadow-sm ring-1 ring-slate-200">
          {notice && (
            <p role="status" className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-900">
              {notice}
            </p>
          )}
          <label className="block text-sm">
            <span className="font-medium text-slate-800">Email</span>
            <input
              type="email"
              autoComplete="username"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="mt-1 block w-full rounded-md border border-slate-300 px-3 py-2"
            />
          </label>
          <label className="block text-sm">
            <span className="font-medium text-slate-800">Password</span>
            <input
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="mt-1 block w-full rounded-md border border-slate-300 px-3 py-2"
            />
          </label>
          <ErrorNotice error={error} />
          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-md bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
        <p className="mt-4 text-xs text-slate-500">
          Demo workspaces built from public IBM and Wix documentation. Read-only demo accounts are
          listed in the project README.
        </p>
      </div>
    </main>
  );
}
