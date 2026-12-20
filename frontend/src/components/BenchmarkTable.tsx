import { date, ms, stampToIso } from "../format";
import { METRICS, type Benchmark, type Metric } from "../types";

const METRIC_LABEL: Record<Metric, string> = {
  "recall@5": "Recall@5",
  "recall@10": "Recall@10",
  "mrr@10": "MRR@10",
  "ndcg@10": "nDCG@10",
};

function fixed(value: number): string {
  return value.toFixed(3);
}

/** The M6 test-split results for this workspace, exactly as GET /benchmark returned them. */
export default function BenchmarkTable({ benchmark }: { benchmark: Benchmark | null }) {
  if (!benchmark) return null;
  if (!benchmark.available) {
    return (
      <p className="text-sm text-slate-600">
        Benchmark: not measured for this workspace.
      </p>
    );
  }
  const questions = benchmark.methods[0]?.questions;
  return (
    <section aria-label="Benchmark" className="space-y-2">
      <h2 className="text-sm font-semibold text-slate-800">Measured benchmark ({benchmark.split} split)</h2>
      <div className="overflow-x-auto rounded-md bg-white ring-1 ring-slate-200">
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Retrieval benchmark by method</caption>
          <thead className="bg-slate-50 text-xs text-slate-600">
            <tr>
              <th scope="col" className="px-3 py-2 font-medium">Method</th>
              {METRICS.map((m) => (
                <th key={m} scope="col" className="px-3 py-2 font-medium">{METRIC_LABEL[m]}</th>
              ))}
              <th scope="col" className="px-3 py-2 font-medium">P50</th>
              <th scope="col" className="px-3 py-2 font-medium">P95</th>
            </tr>
          </thead>
          <tbody>
            {benchmark.methods.map((row) => (
              <tr key={row.method} className="border-t border-slate-100">
                <th scope="row" className="px-3 py-2 font-medium capitalize text-slate-900">{row.method}</th>
                {METRICS.map((m) => (
                  <td key={m} className="px-3 py-2 tabular-nums text-slate-800">
                    {fixed(row.means[m])}
                    <span className="block text-xs text-slate-500">
                      [{fixed(row.ci95[m][0])}, {fixed(row.ci95[m][1])}]
                    </span>
                  </td>
                ))}
                <td className="px-3 py-2 tabular-nums text-slate-800">{ms(row.latency_p50_ms)}</td>
                <td className="px-3 py-2 tabular-nums text-slate-800">{ms(row.latency_p95_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-slate-500">
        Document level, mean over {questions} held-out test questions with a bootstrap 95% interval
        in brackets. With this few questions the intervals are wide: overlapping methods are not
        shown to differ. Latency is retrieval only (query embedding included), measured on the
        development laptop, not on the server. Corpus: {benchmark.corpus_documents ?? "unknown"}{" "}
        documents, {benchmark.corpus_chunks ?? "unknown"} chunks. Run {date(stampToIso(benchmark.run_at))}
        {benchmark.git_commit && <>, code <code>{benchmark.git_commit.slice(0, 7)}</code></>}
        {benchmark.git_dirty && <> with uncommitted changes</>}.
      </p>
    </section>
  );
}
