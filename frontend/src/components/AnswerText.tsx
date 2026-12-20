import { Fragment } from "react";

const MARKER = /\[(S\d+)\]/g;

interface Props {
  text: string;
  knownLabels: Set<string>;
  onCite: (label: string) => void;
}

/**
 * The answer as plain text, with each [S1]-style marker turned into a button that jumps to the
 * cited passage. Only labels the backend validated (knownLabels) become buttons.
 */
export default function AnswerText({ text, knownLabels, onCite }: Props) {
  const parts: (string | { label: string })[] = [];
  let last = 0;
  for (const match of text.matchAll(MARKER)) {
    const label = match[1] ?? "";
    parts.push(text.slice(last, match.index));
    parts.push({ label });
    last = match.index + match[0].length;
  }
  parts.push(text.slice(last));

  return (
    <p className="whitespace-pre-line leading-relaxed text-slate-900">
      {parts.map((part, i) =>
        typeof part === "string" ? (
          <Fragment key={i}>{part}</Fragment>
        ) : knownLabels.has(part.label) ? (
          <button
            key={i}
            type="button"
            onClick={() => onCite(part.label)}
            aria-label={`Show cited passage ${part.label}`}
            className="mx-0.5 rounded bg-indigo-100 px-1 text-xs font-semibold text-indigo-900 hover:bg-indigo-200"
          >
            {part.label}
          </button>
        ) : (
          <Fragment key={i}>[{part.label}]</Fragment>
        ),
      )}
    </p>
  );
}
