import { useEffect, useState, type FormEvent } from "react";
import { api, ApiError } from "../api";
import ErrorNotice from "../components/ErrorNotice";
import type { Session } from "../session";
import type { DemoInfo, LoginResponse } from "../types";

interface Props {
  notice: string | null;
  onSignedIn: (session: Session) => void;
}

function toSession(res: LoginResponse): Session {
  return {
    token: res.access_token,
    user: res.user,
    expiresAt: Date.now() + res.expires_in * 1000,
  };
}

export default function Login({ notice, onSignedIn }: Props) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [demo, setDemo] = useState<DemoInfo | null>(null);

  useEffect(() => {
    api.demoInfo().then(setDemo, () => setDemo(null)); // without it, the form still works
  }, []);

  async function signIn(login: () => Promise<LoginResponse>) {
    setBusy(true);
    setError(null);
    try {
      onSignedIn(toSession(await login()));
    } catch (err) {
      const wrongCredentials = err instanceof ApiError && err.status === 401;
      setError(wrongCredentials ? new ApiError(401, "Email or password is incorrect.") : err);
      setBusy(false);
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    void signIn(() => api.login(email.trim(), password));
  }

  const hasDemo = demo !== null && demo.workspaces.length > 0;

  return (
    <main className="flex min-h-screen items-center justify-center px-4">
      <div className="w-full max-w-sm">
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Atlas</h1>
        <p className="mt-1 text-sm text-slate-600">
          Answers with citations over your workspace's documents.
        </p>

        <div className="mt-6 space-y-4">
          {notice && (
            <p role="status" className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-900">
              {notice}
            </p>
          )}
          <ErrorNotice error={error} />
        </div>

        {hasDemo && (
          <section
            aria-labelledby="demo-heading"
            className="mt-4 space-y-3 rounded-lg bg-white p-5 shadow-sm ring-1 ring-slate-200"
          >
            <h2 id="demo-heading" className="font-medium text-slate-900">
              Try the demo
            </h2>
            <p className="text-sm text-slate-600">
              No account needed. Read-only, with up to {demo.searches_per_day} searches a day.
            </p>
            {demo.workspaces.map((w) => (
              <button
                key={w.slug}
                type="button"
                disabled={busy}
                onClick={() => void signIn(() => api.demoLogin(w.slug))}
                className="w-full rounded-md bg-indigo-600 px-3 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-60"
              >
                {w.name}
              </button>
            ))}
          </section>
        )}

        <form
          onSubmit={submit}
          aria-label="Sign in with an account"
          className="mt-4 space-y-4 rounded-lg bg-white p-5 shadow-sm ring-1 ring-slate-200"
        >
          {hasDemo && <h2 className="font-medium text-slate-900">Sign in with an account</h2>}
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
          <button
            type="submit"
            disabled={busy}
            className={`w-full rounded-md px-3 py-2 text-sm font-medium disabled:opacity-60 ${
              hasDemo
                ? "bg-white text-slate-800 ring-1 ring-slate-300 hover:bg-slate-50"
                : "bg-indigo-600 text-white hover:bg-indigo-700"
            }`}
          >
            {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
        <p className="mt-4 text-xs text-slate-500">
          Demo workspaces built from public IBM and Wix documentation.
        </p>
      </div>
    </main>
  );
}
