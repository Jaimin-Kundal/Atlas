import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { chunk, client, mockApi, type Call } from "../test/mockApi";
import Playground from "./Playground";

const TIMINGS: Record<string, number> = { keyword: 3.1, semantic: 61.7, hybrid: 77.9 };

function retrieveReply(call: Call) {
  const { method } = call.body as { method: string };
  return {
    body: {
      query: "q",
      method,
      results: [chunk(1, { title: `${method} top hit`, keyword_rank: 2, semantic_rank: 1 })],
      timings: {
        embed_ms: method === "keyword" ? null : 14.2,
        keyword_ms: null,
        semantic_ms: null,
        fusion_ms: null,
        total_ms: TIMINGS[method],
      },
    },
  };
}

const benchmark = {
  available: true,
  run: "benchmark-test-20261218T080345Z",
  run_at: "20261218T082142Z",
  split: "test",
  git_commit: "b150037f2f8a",
  git_dirty: true,
  corpus_documents: 1144,
  corpus_chunks: 4496,
  methods: [
    {
      method: "hybrid",
      questions: 30,
      means: { "recall@5": 1, "recall@10": 1, "mrr@10": 0.8606, "ndcg@10": 0.8945 },
      ci95: {
        "recall@5": [1, 1],
        "recall@10": [1, 1],
        "mrr@10": [0.7544, 0.9556],
        "ndcg@10": [0.8141, 0.9667],
      },
      latency_p50_ms: 80,
      latency_p95_ms: 95.4,
    },
  ],
};

describe("Retrieval playground", () => {
  it("runs all three methods and shows each one's measured time", async () => {
    const calls = mockApi({
      "POST /retrieve": retrieveReply,
      "GET /benchmark": { body: { available: false, methods: [] } },
    });
    render(<Playground client={client} />);
    await userEvent.type(screen.getByLabelText(/compare keyword/i), "reset password");
    await userEvent.click(screen.getByRole("button", { name: "Compare" }));

    for (const method of ["keyword", "semantic", "hybrid"]) {
      const column = await screen.findByRole("region", { name: `${method} results` });
      expect(within(column).getByText(`${method} top hit`)).toBeInTheDocument();
      expect(within(column).getByLabelText(`${method} timing`)).toHaveTextContent(
        `Measured ${TIMINGS[method]?.toFixed(1)} ms`,
      );
    }
    const hybrid = screen.getByRole("region", { name: "hybrid results" });
    expect(within(hybrid).getByText(/keyword rank 2 · semantic rank 1/)).toBeInTheDocument();
    expect(calls.filter((c) => c.path === "/retrieve").map((c) => (c.body as { method: string }).method))
      .toEqual(["keyword", "semantic", "hybrid"]);
    expect(calls.some((c) => c.path === "/search")).toBe(false); // never calls the LLM
  });

  it("shows the benchmark exactly as the API returned it", async () => {
    mockApi({ "GET /benchmark": { body: benchmark } });
    render(<Playground client={client} />);
    const table = await screen.findByRole("table");
    const row = within(table).getByRole("row", { name: /hybrid/i });
    expect(row).toHaveTextContent("0.861");
    expect(row).toHaveTextContent("[0.754, 0.956]");
    expect(row).toHaveTextContent("95.4 ms");
    expect(screen.getByText(/30 held-out test questions/)).toBeInTheDocument();
    expect(screen.getByText(/1144 documents, 4496 chunks/)).toBeInTheDocument();
    expect(screen.getByText(/with uncommitted changes/)).toBeInTheDocument();
  });

  it("says 'not measured' when there is no benchmark", async () => {
    mockApi({ "GET /benchmark": { body: { available: false, methods: [] } } });
    render(<Playground client={client} />);
    expect(await screen.findByText(/not measured for this workspace/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });
});
