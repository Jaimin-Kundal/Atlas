import { forwardRef } from "react";
import { score } from "../format";
import type { RetrievedChunk } from "../types";

interface Props {
  chunk: RetrievedChunk;
  label?: string; // citation label, e.g. S1
  highlighted?: boolean;
  showRanks?: boolean;
}

/** One retrieved passage. Its text is shown as plain text: source content is never HTML. */
const PassageCard = forwardRef<HTMLElement, Props>(function PassageCard(
  { chunk, label, highlighted = false, showRanks = false },
  ref,
) {
  const where = [chunk.section, chunk.page !== null ? `page ${chunk.page}` : null]
    .filter(Boolean)
    .join(" · ");
  return (
    <article
      ref={ref}
      tabIndex={-1}
      aria-label={label ? `Passage ${label}` : `Passage ${chunk.rank}`}
      className={`rounded-md bg-white p-3 text-sm ring-1 ${
        highlighted ? "ring-2 ring-indigo-500" : "ring-slate-200"
      }`}
    >
      <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
        {label && (
          <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-xs font-semibold text-indigo-900">
            {label}
          </span>
        )}
        <span className="text-xs text-slate-500">#{chunk.rank}</span>
        {chunk.source_url ? (
          <a
            href={chunk.source_url}
            target="_blank"
            rel="noreferrer noopener"
            className="font-medium text-slate-900 underline decoration-slate-300 hover:decoration-slate-600"
          >
            {chunk.title}
          </a>
        ) : (
          <span className="font-medium text-slate-900">{chunk.title}</span>
        )}
        {where && <span className="text-xs text-slate-500">{where}</span>}
      </div>
      <p className="mt-2 whitespace-pre-line text-slate-700">{chunk.excerpt}</p>
      <p className="mt-2 text-xs text-slate-500">
        score {score(chunk.score)}
        {showRanks && (
          <>
            {" · "}keyword rank {chunk.keyword_rank ?? "none"}
            {" · "}semantic rank {chunk.semantic_rank ?? "none"}
          </>
        )}
      </p>
    </article>
  );
});

export default PassageCard;
