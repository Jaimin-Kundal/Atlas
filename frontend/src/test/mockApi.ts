import { vi } from "vitest";

export interface Call {
  method: string;
  path: string;
  headers: Headers;
  body: unknown;
}

type Reply = { status?: number; body?: unknown; headers?: Record<string, string> };
type Handler = Reply | ((call: Call) => Reply);

/**
 * Replace fetch with canned API replies keyed by "METHOD /path" (path without /api and query).
 * Returns the list of calls made, so tests can check what the UI sent.
 */
export function mockApi(routes: Record<string, Handler>): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: string, init: RequestInit = {}) => {
      const url = new URL(input, "http://localhost");
      const path = url.pathname.replace(/^\/api/, "");
      const method = (init.method ?? "GET").toUpperCase();
      const body =
        typeof init.body === "string" ? JSON.parse(init.body) : (init.body ?? undefined);
      const call: Call = { method, path, headers: new Headers(init.headers), body };
      calls.push(call);
      const handler = routes[`${method} ${path}`];
      if (!handler) return new Response(JSON.stringify({ detail: "no mock" }), { status: 500 });
      const reply = typeof handler === "function" ? handler(call) : handler;
      const status = reply.status ?? 200;
      return new Response(status === 204 ? null : JSON.stringify(reply.body ?? {}), {
        status,
        headers: { "Content-Type": "application/json", ...reply.headers },
      });
    }),
  );
  return calls;
}

export const client = { token: "test-token", onUnauthorized: vi.fn() };

export function chunk(rank: number, overrides: Record<string, unknown> = {}) {
  return {
    rank,
    chunk_id: `chunk-${rank}`,
    document_id: `doc-${rank}`,
    source_id: `src-${rank}`,
    source_url: null,
    title: `Document ${rank}`,
    page: null,
    section: null,
    excerpt: `Passage text ${rank}`,
    score: 0.5,
    keyword_rank: null,
    semantic_rank: null,
    ...overrides,
  };
}
