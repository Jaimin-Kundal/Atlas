"""Inspect the real structure of the benchmark datasets before writing any importer.

    uv run --group data python -m scripts.inspect_datasets

MVP_PLAN section 2: "Inspect actual split names and feature schema before importing; do not
assume QA is always in the train split." For each dataset config this records the dataset
revision (commit sha), splits, row counts, feature schema and one truncated example, and writes it
to evaluation/manifests/dataset_inspection.json.
"""

import json
from pathlib import Path
from typing import Any

from datasets import get_dataset_config_names, load_dataset, load_dataset_builder

OUT = Path("evaluation/manifests/dataset_inspection.json")
DATASETS = ("ibm-research/watsonxDocsQA", "Wix/WixQA")
PREVIEW_CHARS = 300


def _preview(value: Any) -> Any:
    if isinstance(value, str):
        return value[:PREVIEW_CHARS] + ("..." if len(value) > PREVIEW_CHARS else "")
    if isinstance(value, list):
        return [_preview(v) for v in value[:5]]
    if isinstance(value, dict):
        return {k: _preview(v) for k, v in value.items()}
    return value


def inspect(name: str) -> dict[str, Any]:
    report: dict[str, Any] = {"configs": {}}
    for config in get_dataset_config_names(name):
        builder = load_dataset_builder(name, config)
        dataset = load_dataset(name, config)
        report["configs"][config] = {
            "revision": getattr(builder, "hash", None),
            "license": builder.info.license,
            "splits": {
                split: {
                    "rows": ds.num_rows,
                    "features": {k: str(v) for k, v in ds.features.items()},
                    "example": _preview(ds[0]) if ds.num_rows else None,
                }
                for split, ds in dataset.items()
            },
        }
    return report


def main() -> None:
    result = {name: inspect(name) for name in DATASETS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    for name, report in result.items():
        for config, info in report["configs"].items():
            for split, s in info["splits"].items():
                print(f"{name} [{config}] {split}: {s['rows']} rows, fields={list(s['features'])}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
