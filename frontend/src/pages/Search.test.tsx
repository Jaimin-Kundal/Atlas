import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, describe, expect, it } from "vitest";
import { chunk, client, mockApi } from "../test/mockApi";
import Search from "./Search";

beforeAll(() => {
  Element.prototype.scrollIntoView = () => {}; // not implemented by jsdom
});

const answered = {
  query: "How do I reset?",
  method: "hybrid",
  answer: "Open Settings and choose Reset [S2]. It takes effect at once [S9].",
  abstained: false,
  abstain_reason: null,
  citations: [
    { label: "S2", chunk_id: "chunk-2", document_id: "doc-2", title: "Document 2", source_url: null, page: null, section: null },
  ],
  sources: [chunk(1), chunk(2, { excerpt: "Choose Reset in Settings." })],
  evidence: "keyword match",
  best_similarity: 0.8123,
  model: "model-under-test",
  usage: { input_tokens: 1711, output_tokens: 63 },
  timings: { total_ms: 2345.6 },
};

async function ask(question: string) {
  render(<Search client={client} />);
  await userEvent.type(screen.getByLabelText(/ask a question/i), question);
  await userEvent.click(screen.getByRole("button", { name: "Ask" }));
}

describe("Search page", () => {
  it("shows the answer with clickable, validated citations and the response's own numbers", async () => {
    mockApi({ "POST /search": { body: answered } });
    await ask("How do I reset?");

    const marker = await screen.findByRole("button", { name: "Show cited passage S2" });
    // S9 was not validated by the backend: it stays plain text, not a link.
    expect(screen.queryByRole("button", { name: /S9/ })).toBeNull();
    expect(screen.getByText(/\[S9\]/)).toBeInTheDocument();

    await userEvent.click(marker);
    expect(screen.getByRole("article", { name: "Passage S2" })).toHaveClass("ring-indigo-500");

    expect(screen.getByText(/1711 input \/ 63 output tokens/)).toBeInTheDocument();
    expect(screen.getByText(/2345\.6 ms/)).toBeInTheDocument();
    expect(screen.getByText(/model-under-test/)).toBeInTheDocument();
  });

  it("explains an abstention instead of showing an answer", async () => {
    mockApi({
      "POST /search": {
        body: {
          ...answered,
          answer: "",
          abstained: true,
          abstain_reason: "low_similarity",
          citations: [],
          sources: [],
          evidence: "no keyword match; best similarity 0.512 < 0.650",
          model: null,
          usage: null,
        },
      },
    });
    await ask("planets?");
    expect(await screen.findByText(/Atlas abstained/)).toBeInTheDocument();
    expect(screen.getByText(/didn't ask the model/)).toBeInTheDocument();
    expect(screen.getByText(/best similarity 0\.512 < 0\.650/)).toBeInTheDocument();
    expect(screen.getByText(/Model not called/)).toBeInTheDocument();
  });

  it("shows a readable error when generation is unavailable", async () => {
    mockApi({ "POST /search": { status: 503, body: { detail: "answer generation is not configured" } } });
    await ask("anything");
    expect(await screen.findByRole("alert")).toHaveTextContent(/no Gemini key/);
  });
});
