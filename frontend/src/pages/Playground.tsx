import { useEffect, useState, type FormEvent } from "react";
import { api, type Client } from "../api";
import BenchmarkTable from "../components/BenchmarkTable";
import ErrorNotice from "../components/ErrorNotice";
import PassageCard from "../components/PassageCard";
import { ms } from "../format";
import { METHODS, type Benchmark, type Method, type RetrieveResponse } from "../types";

const TOP_K_CHOICES = [5, 10];

const DESCRIPTION: Record<Method, string> = {
  keyword: "Postgres full-text search (websearch_to_tsquery + ts_rank_cd)",
  semantic: "bge-small embeddings, exact cosine search in pgvector",
  hybrid: "Reciprocal rank fusion of the two lists",
};

type Outcome = { ok: RetrieveResponse } | { error: unknown };

/** Compare the three retrieval methods on one query. No LLM is called on this page. */
export default function Playground({ client }: { client: Client }) {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(TOP_K_CHOICES[0] ?? 5);
  const [busy, setBusy] = useState(false);
  const [outcomes, setOutcomes] = useState<Partial<Record<Method, Outcome>>>({});
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const [benchmarkError, setBenchmarkError] = useState<unknown>(null);

  useEffect(() => {
    api.benchmark(client).then(setBenchmark, setBenchmarkError);
  }, [client]);

  async function submit(event: FormEvent) {
    event.preventDefault();
    const q = query.trim();
    if (!q) return;
    setBusy(true);
    setOutcomes({});
    const settled = await Promise.allSettled(METHODS.map((m) => api.retrieve(client, q, m, topK)));
    const next: Partial<Record<Method, Outcome>> = {};
    settled.forEach((s, i) => {
      const method = METHODS[i] as Method;
      next[method] = s.status === "fulfilled" ? { ok: s.value } : { error: s.reason };
    });
    setOutcomes(next);
    setBusy(false);
  }

  return (
    <div className="space-y-6">
      <form onSubmit={submit} className="space-y-2">
        <label htmlFor="playground-query" className="block text-sm font-medium text-slate-800">
          Compare keyword, semantic and hybrid retrieval (no answer generation)
        </label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            id="playground-query"
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            maxLength={1000}
            className="flex-1 rounded-md border border-slate-300 px-3 py-2"
          />
          <label className="flex items-center gap-2 text-sm text-slate-700">
            Top
            <select
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="rounded-md border border-slate-300 px-2 py-2"
            >
              {TOP_K_CHOICES.map((k) => (
                <option key={k} value={k}>{k}</option>
              ))}
            </select>
          </label>
          <button
            type="submit"
            disabled={busy || !query.trim()}
            className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            {busy ? "Retrieving…" : "Compare"}
          </button>
        </div>
      </form>

      <div className="grid gap-4 lg:grid-cols-3">
        {METHODS.map((method) => {
          const outcome = outcomes[method];
          return (
            <section key={method} aria-label={`${method} results`} className="space-y-2">
              <header>
                <h2 className="text-sm font-semibold capitalize text-slate-900">{method}</h2>
                <p className="text-xs text-slate-500">{DESCRIPTION[method]}</p>
                {outcome && "ok" in outcome && (
                  <p className="mt-1 text-xs text-slate-700" aria-label={`${method} timing`}>
                    Measured {ms(outcome.ok.timings.total_ms)}
                    {outcome.ok.timings.embed_ms !== null && (
                      <> (query embedding {ms(outcome.ok.timings.embed_ms)})</>
                    )}
                  </p>
                )}
              </header>
              {outcome && "error" in outcome && <ErrorNotice error={outcome.error} />}
              {outcome && "ok" in outcome && outcome.ok.results.length === 0 && (
                <p className="text-sm text-slate-600">No results.</p>
              )}
              {outcome &&
                "ok" in outcome &&
                outcome.ok.results.map((chunk) => (
                  <PassageCard key={chunk.chunk_id} chunk={chunk} showRanks={method === "hybrid"} />
                ))}
            </section>
          );
        })}
      </div>

      <ErrorNotice error={benchmarkError} />
      <BenchmarkTable benchmark={benchmark} />
    </div>
  );
}
