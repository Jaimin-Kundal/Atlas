// Display formatting only. Every value formatted here comes from an API response.

export function ms(value: number | null | undefined): string {
  if (value === null || value === undefined) return "not measured";
  return `${value.toFixed(1)} ms`;
}

export function score(value: number): string {
  return value.toFixed(3);
}

export function bytes(value: number): string {
  const mib = value / (1024 * 1024);
  return mib >= 1 ? `${Number(mib.toFixed(1))} MB` : `${Math.round(value / 1024)} KB`;
}

/** A wait in seconds, rounded up to the largest sensible unit: "42 s", "5 min", "7 h". */
export function wait(seconds: number): string {
  if (seconds < 60) return `${seconds} s`;
  if (seconds < 3600) return `${Math.ceil(seconds / 60)} min`;
  return `${Math.ceil(seconds / 3600)} h`;
}

export function date(iso: string | null | undefined): string {
  if (!iso) return "unknown";
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? iso
    : d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "unknown";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
}

/** "20261218T082142Z" (benchmark run stamp) → ISO string, or null. */
export function stampToIso(stamp: string | null): string | null {
  const m = stamp?.match(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$/);
  return m ? `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:${m[6]}Z` : null;
}

export const ABSTAIN_REASONS: Record<string, string> = {
  no_results: "No passage in this workspace matched the question.",
  low_similarity:
    "No passage was close enough to the question, so Atlas didn't ask the model (no keyword match and the best similarity was below the evidence threshold).",
  model_abstained: "The model read the passages and said they don't answer the question.",
  unparseable_output: "The model's reply couldn't be read, so no answer is shown.",
  missing_citation: "The model answered without citing a passage, so the answer was withheld.",
  invalid_citation:
    "The model cited a passage it wasn't given, so the answer was withheld.",
  generation_error: "The model couldn't be reached. Please try again.",
};
