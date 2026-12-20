// M7 acceptance criterion 3: no hard-coded or fake numbers in the UI. Every metric, timing and
// count must come from an API response. This scans the UI source (not tests) for literals that
// look like measurements: decimals (0.894, 95.4) and numbers with a unit (80 ms, 30 questions).

import { describe, expect, it } from "vitest";

// Every source file as raw text, loaded by Vite at test time.
const SOURCES = import.meta.glob<string>("./**/*.{ts,tsx}", {
  query: "?raw",
  import: "default",
  eager: true,
});

const UI_FILES = Object.entries(SOURCES).filter(
  ([path]) => !/\.test\.tsx?$/.test(path) && !path.startsWith("./test/"),
);

const SUSPICIOUS = [
  /(?<![\w.-])\d+\.\d+(?![\w.])/g, // decimal literal (not Tailwind classes like px-1.5)
  /\b\d+\s*(ms|s|seconds|questions|documents|chunks|tokens)\b/gi, // number with a unit
];

describe("UI source", () => {
  it("is scanned at all", () => {
    expect(UI_FILES.map(([path]) => path)).toContain("./pages/Playground.tsx");
  });

  it("contains no measurement-like number literals", () => {
    const offenders: string[] = [];
    for (const [path, source] of UI_FILES) {
      const text = source
        .replace(/\/\/.*$/gm, "") // comments may mention example values
        .replace(/\/\*[\s\S]*?\*\//g, "");
      for (const pattern of SUSPICIOUS) {
        for (const match of text.matchAll(pattern)) offenders.push(`${path}: ${match[0]}`);
      }
    }
    expect(offenders).toEqual([]);
  });
});
