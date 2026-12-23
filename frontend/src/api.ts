// The one place that talks to the backend. Every request goes to /api/* (Vite or Caddy forwards
// it to FastAPI). The token is sent as a bearer header; the organization is never sent: the
// backend derives it from the token alone.

import { wait } from "./format";
import type {
  Benchmark,
  DemoInfo,
  DocumentDetail,
  DocumentList,
  Job,
  LoginResponse,
  Method,
  RetrieveResponse,
  SearchResponse,
  SourceLink,
  UploadResponse,
  Workspace,
} from "./types";

export const API_BASE = "/api";

export class ApiError extends Error {
  readonly status: number;
  readonly retryAfter: number | null;

  constructor(status: number, message: string, retryAfter: number | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.retryAfter = retryAfter;
  }
}

/** Plain-language messages for the statuses the backend uses on purpose. */
function describe(status: number, detail: string | null, retryAfter: number | null): string {
  switch (status) {
    case 401:
      return "Your session has ended. Please sign in again.";
    case 403:
      return "Your role can't do this. Uploads and deletes are for workspace admins.";
    case 404:
      return "Not found in your workspace.";
    case 413:
      return "That file is too large.";
    case 415:
      return detail ?? "That file type isn't supported.";
    case 429:
      return retryAfter === null
        ? "Usage limit reached. Please try again later."
        : `Usage limit reached. Try again in ${wait(retryAfter)}.`;
    case 503:
      return detail === "answer generation is not configured"
        ? "Answer generation isn't configured on this server (no Gemini key). Retrieval still works."
        : "The service is temporarily unavailable. Please try again.";
    default:
      return detail ?? `Request failed (HTTP ${status}).`;
  }
}

async function readDetail(response: Response): Promise<string | null> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body) {
      const detail = (body as { detail: unknown }).detail;
      return typeof detail === "string" ? detail : null;
    }
  } catch {
    // not JSON
  }
  return null;
}

export interface Client {
  token: string | null;
  onUnauthorized: () => void;
}

async function request<T>(client: Client, path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (client.token) headers.set("Authorization", `Bearer ${client.token}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, "Can't reach the Atlas server. Is it running?");
  }

  if (!response.ok) {
    const retryHeader = response.headers.get("Retry-After");
    const retryAfter = retryHeader === null ? null : Number.parseInt(retryHeader, 10);
    const detail = await readDetail(response);
    if (response.status === 401 && client.token) client.onUnauthorized();
    throw new ApiError(
      response.status,
      describe(response.status, detail, Number.isNaN(retryAfter) ? null : retryAfter),
      Number.isNaN(retryAfter) ? null : retryAfter,
    );
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

/** Turn a link returned by the API into one the browser can open. */
export function browserUrl(url: string): string {
  return url.startsWith("/") ? `${API_BASE}${url}` : url; // local signed links are API paths
}

const ANONYMOUS: Client = { token: null, onUnauthorized: () => {} };

export const api = {
  login: (email: string, password: string) =>
    request<LoginResponse>(ANONYMOUS, "/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  demoInfo: () => request<DemoInfo>(ANONYMOUS, "/auth/demo"),
  demoLogin: (workspace: string) =>
    request<LoginResponse>(ANONYMOUS, "/auth/demo", {
      method: "POST",
      body: JSON.stringify({ workspace }),
    }),
  workspace: (c: Client) => request<Workspace>(c, "/workspace"),
  benchmark: (c: Client) => request<Benchmark>(c, "/benchmark"),
  search: (c: Client, query: string) =>
    request<SearchResponse>(c, "/search", { method: "POST", body: JSON.stringify({ query }) }),
  retrieve: (c: Client, query: string, method: Method, topK: number) =>
    request<RetrieveResponse>(c, "/retrieve", {
      method: "POST",
      body: JSON.stringify({ query, method, top_k: topK }),
    }),
  documents: (c: Client, limit: number, offset: number) =>
    request<DocumentList>(c, `/documents?limit=${limit}&offset=${offset}`),
  document: (c: Client, id: string) => request<DocumentDetail>(c, `/documents/${encodeURIComponent(id)}`),
  sourceLink: (c: Client, id: string) =>
    request<SourceLink>(c, `/documents/${encodeURIComponent(id)}/source`),
  upload: (c: Client, file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<UploadResponse>(c, "/documents", { method: "POST", body: form });
  },
  deleteDocument: (c: Client, id: string) =>
    request<void>(c, `/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  job: (c: Client, id: string) => request<Job>(c, `/jobs/${encodeURIComponent(id)}`),
};
