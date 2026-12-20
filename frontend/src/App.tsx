import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type Client } from "./api";
import Disclaimer from "./components/Disclaimer";
import Header, { type Page } from "./components/Header";
import Documents from "./pages/Documents";
import Login from "./pages/Login";
import Playground from "./pages/Playground";
import Search from "./pages/Search";
import { clearSession, loadSession, saveSession, type Session } from "./session";
import type { Workspace } from "./types";

export default function App() {
  const [session, setSession] = useState<Session | null>(() => loadSession());
  const [page, setPage] = useState<Page>("search");
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const signOut = useCallback((message: string | null = null) => {
    clearSession();
    setSession(null);
    setWorkspace(null);
    setNotice(message);
  }, []);

  const client: Client = useMemo(
    () => ({
      token: session?.token ?? null,
      onUnauthorized: () => signOut("Your session has ended. Please sign in again."),
    }),
    [session, signOut],
  );

  const refreshWorkspace = useCallback(() => {
    if (!client.token) return;
    api.workspace(client).then(setWorkspace, () => setWorkspace(null));
  }, [client]);

  useEffect(refreshWorkspace, [refreshWorkspace]);

  if (!session) {
    return (
      <Login
        notice={notice}
        onSignedIn={(s) => {
          saveSession(s);
          setNotice(null);
          setPage("search");
          setSession(s);
        }}
      />
    );
  }

  return (
    <div className="flex min-h-screen flex-col">
      <Header
        user={session.user}
        workspace={workspace}
        page={page}
        onNavigate={setPage}
        onSignOut={() => signOut()}
      />
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6">
        {page === "search" && <Search client={client} />}
        {page === "documents" && (
          <Documents
            client={client}
            isAdmin={session.user.role === "admin"}
            workspace={workspace}
            onChanged={refreshWorkspace}
          />
        )}
        {page === "playground" && <Playground client={client} />}
      </main>
      <Disclaimer workspace={workspace} />
    </div>
  );
}
