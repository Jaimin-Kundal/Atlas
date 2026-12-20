import { useRef, useState, type FormEvent } from "react";
import { api, type Client } from "../api";
import AnswerText from "../components/AnswerText";
import ErrorNotice from "../components/ErrorNotice";
import PassageCard from "../components/PassageCard";
import { ABSTAIN_REASONS, ms } from "../format";
import type { SearchResponse } from "../types";

export default function Search({ client }: { client: Client }) {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [cited, setCited] = useState<string | null>(null);
  const passageRefs = useRef(new Map<string, HTMLElement>());

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    setResult(null);
    setCited(null);
    try {
      setResult(await api.search(client, query.trim()));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  // chunk_id -> citation label, so each context passage can show the label the answer used
  const labelOf = new Map(result?.citations.map((c) => [c.chunk_id, c.label]) ?? []);
  const labels = new Set(result?.citations.map((c) => c.label) ?? []);

  function showCitation(label: string) {
    setCited(label);
    const chunkId = result?.citations.find((c) => c.label === label)?.chunk_id;
    const el = chunkId ? passageRefs.current.get(chunkId) : undefined;
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
    el?.focus({ preventScroll: true });
  }

  return (
    <div className="space-y-6">
      <form onSubmit={submit} className="space-y-2">
        <label htmlFor="question" className="block text-sm font-medium text-slate-800">
          Ask a question about this workspace's documents
        </label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="question"
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={1000}
            className="flex-1 rounded-md border border-slate-300 px-3 py-2"
          />
          <button
            type="submit"
            disabled={busy || !query.trim()}
            className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            {busy ? "Searching…" : "Ask"}
          </button>
        </div>
      </form>

      {busy && (
        <p role="status" className="text-sm text-slate-600">
          Retrieving passages and generating an answer…
        </p>
      )}
      <ErrorNotice error={error} />

      {result && (
        <section aria-label="Answer" className="space-y-4">
          {result.abstained ? (
            <div role="status" className="rounded-md bg-amber-50 p-4 text-sm text-amber-950 ring-1 ring-amber-200">
              <p className="font-medium">No answer: Atlas abstained.</p>
              <p className="mt-1">
                {ABSTAIN_REASONS[result.abstain_reason ?? ""] ?? "The answer couldn't be verified."}
              </p>
              <p className="mt-1 text-amber-900/80">Evidence check: {result.evidence}</p>
            </div>
          ) : (
            <div className="rounded-md bg-white p-4 ring-1 ring-slate-200">
              <AnswerText text={result.answer} knownLabels={labels} onCite={showCitation} />
            </div>
          )}

          <p className="text-xs text-slate-500">
            {result.model ? <>Model {result.model}</> : <>Model not called</>}
            {result.usage && (
              <> · {result.usage.input_tokens} input / {result.usage.output_tokens} output tokens</>
            )}
            {" · "}total {ms(result.timings.total_ms)}
            {" · "}retrieval: {result.method}
          </p>

          {result.sources.length > 0 && (
            <div className="space-y-2">
              <h2 className="text-sm font-semibold text-slate-800">
                Passages given to the model ({result.sources.length})
              </h2>
              {result.sources.map((chunk) => {
                const label = labelOf.get(chunk.chunk_id);
                return (
                  <PassageCard
                    key={chunk.chunk_id}
                    ref={(el) => {
                      if (el) passageRefs.current.set(chunk.chunk_id, el);
                      else passageRefs.current.delete(chunk.chunk_id);
                    }}
                    chunk={chunk}
                    label={label}
                    highlighted={label !== undefined && label === cited}
                  />
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
