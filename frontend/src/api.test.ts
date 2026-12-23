import { describe, expect, it, vi } from "vitest";
import { api, ApiError, browserUrl } from "./api";
import { mockApi } from "./test/mockApi";

describe("api client", () => {
  it("sends the bearer token and never an organization", async () => {
    const calls = mockApi({ "POST /retrieve": { body: { results: [] } } });
    const client = { token: "abc", onUnauthorized: vi.fn() };
    await api.retrieve(client, "q", "hybrid", 5);
    expect(calls[0]?.headers.get("Authorization")).toBe("Bearer abc");
    expect(calls[0]?.body).toEqual({ query: "q", method: "hybrid", top_k: 5 });
  });

  it("explains a quota hit with the server's Retry-After", async () => {
    mockApi({ "POST /search": { status: 429, headers: { "Retry-After": "42" } } });
    const error = await api.search({ token: "t", onUnauthorized: vi.fn() }, "q").catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.retryAfter).toBe(42);
    expect(error.message).toBe("Usage limit reached. Try again in 42 s.");
  });

  it("shows a long wait in hours, not seconds", async () => {
    mockApi({ "POST /search": { status: 429, headers: { "Retry-After": "16201" } } });
    const error = await api.search({ token: "t", onUnauthorized: vi.fn() }, "q").catch((e) => e);
    expect(error.message).toBe("Usage limit reached. Try again in 5 h.");
  });

  it("signs the user out when the token is rejected", async () => {
    mockApi({ "GET /workspace": { status: 401 } });
    const onUnauthorized = vi.fn();
    await api.workspace({ token: "expired", onUnauthorized }).catch(() => undefined);
    expect(onUnauthorized).toHaveBeenCalledOnce();
  });

  it("says when answer generation isn't configured", async () => {
    mockApi({ "POST /search": { status: 503, body: { detail: "answer generation is not configured" } } });
    const error = await api.search({ token: "t", onUnauthorized: vi.fn() }, "q").catch((e) => e);
    expect(error.message).toMatch(/no Gemini key/);
  });

  it("routes local signed links through the API prefix", () => {
    expect(browserUrl("/documents/1/source/file?sig=x")).toBe("/api/documents/1/source/file?sig=x");
    expect(browserUrl("https://bucket.s3.amazonaws.com/k?X-Amz=1")).toBe(
      "https://bucket.s3.amazonaws.com/k?X-Amz=1",
    );
  });
});
