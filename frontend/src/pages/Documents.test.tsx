import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { client, mockApi } from "../test/mockApi";
import type { Workspace } from "../types";
import Documents from "./Documents";

const workspace: Workspace = {
  slug: "ibm-demo",
  name: "IBM watsonx docs (simulated workspace)",
  role: "member",
  documents: { indexed: 1143, failed: 1 },
  total_documents: 1144,
  chunks: 4496,
  corpora: [],
  upload_max_bytes: 10 * 1024 * 1024,
  upload_extensions: [".md", ".pdf", ".txt"],
};

const doc = {
  id: "11111111-1111-1111-1111-111111111111",
  source_id: "ibm-001",
  source_url: "https://example.test/page",
  title: "Prompt Lab basics",
  status: "indexed",
  created_at: "2026-12-18T10:00:00Z",
  updated_at: "2026-12-18T10:00:00Z",
};

function routes() {
  return {
    "GET /documents": { body: { items: [doc], limit: 50, offset: 0 } },
    [`GET /documents/${doc.id}`]: {
      body: {
        ...doc,
        chunk_count: 7,
        latest_job: { id: "j1", document_id: doc.id, state: "succeeded", attempts: 1, max_attempts: 3, last_error: null, created_at: doc.created_at, updated_at: doc.updated_at },
        source_metadata: { dataset: "ibm-research/watsonxDocsQA", revision: "f7da4b6d8a8c4609", license: "apache-2.0" },
      },
    },
    "GET /documents/not-mine": { status: 404, body: { detail: "document not found" } },
  };
}

describe("Documents page", () => {
  it("shows counts from the workspace and details from the API, without admin controls for members", async () => {
    mockApi(routes());
    render(<Documents client={client} isAdmin={false} workspace={workspace} onChanged={vi.fn()} />);
    expect(screen.getByText(/1144 documents \(1143 indexed, 1 failed\), 4496 chunks/)).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: /Prompt Lab basics/ }));
    expect(await screen.findByText("succeeded (attempt 1 of 3)")).toBeInTheDocument();
    expect(screen.getByText("7")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete" })).toBeNull();
    expect(screen.queryByRole("form", { name: "Upload a document" })).toBeNull();
  });

  it("gives admins upload and delete, with the limits the server reported", async () => {
    mockApi(routes());
    render(<Documents client={client} isAdmin workspace={{ ...workspace, role: "admin" }} onChanged={vi.fn()} />);
    expect(screen.getByRole("form", { name: "Upload a document" })).toBeInTheDocument();
    expect(screen.getByText(/\.md, \.pdf, \.txt; up to 10 MB/)).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: /Prompt Lab basics/ }));
    expect(await screen.findByRole("button", { name: "Delete" })).toBeInTheDocument();
  });

  it("reports another workspace's document ID as not found", async () => {
    mockApi(routes());
    render(<Documents client={client} isAdmin={false} workspace={workspace} onChanged={vi.fn()} />);
    await userEvent.type(screen.getByLabelText("Open a document by ID"), "not-mine");
    await userEvent.click(screen.getByRole("button", { name: "Open" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Not found in your workspace.");
  });
});
