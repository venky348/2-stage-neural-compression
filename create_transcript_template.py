from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_BOOTSTRAP = Path("reports/reference_text_bootstrap.json")
DEFAULT_JSON_OUTPUT = Path("reports/manual_reference_template.json")
DEFAULT_MD_OUTPUT = Path("reports/manual_reference_template.md")


def infer_split(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.split("_")
    return parts[-1] if parts else ""


def load_bootstrap(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    normalized: dict[str, dict] = {}
    for name, value in data.items():
        if isinstance(value, dict):
            normalized[name] = value
        else:
            normalized[name] = {"text": str(value), "source": "unknown"}
    return normalized


def filter_entries(entries: dict[str, dict], split: str | None) -> dict[str, dict]:
    if split is None:
        return dict(sorted(entries.items()))
    return {
        name: value
        for name, value in sorted(entries.items())
        if infer_split(name) == split
    }


def write_json_template(entries: dict[str, dict], output: Path):
    template = {
        name: {
            "text": value.get("text", ""),
            "status": "needs_review",
            "notes": "",
            "source": value.get("source", "bootstrap"),
        }
        for name, value in entries.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(template, indent=2), encoding="utf-8")


def write_markdown_template(entries: dict[str, dict], output: Path):
    lines = [
        "# Manual Transcript Template",
        "",
        "Instructions:",
        "- Replace the bootstrapped text with the true transcript for each image.",
        "- Keep the filename exactly the same so it can be mapped back during evaluation.",
        "- When an entry is reviewed, set `status` to `verified` in the JSON template.",
        "",
    ]

    for name, value in entries.items():
        lines.extend(
            [
                f"## {name}",
                "",
                "```text",
                value.get("text", ""),
                "```",
                "",
            ]
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Create a human-editable transcript template from the bootstrap references.")
    parser.add_argument("--input", type=Path, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--md-output", type=Path, default=DEFAULT_MD_OUTPUT)
    parser.add_argument("--split", choices=["TR", "VA", "TE"], default=None)
    args = parser.parse_args()

    entries = filter_entries(load_bootstrap(args.input), args.split)
    write_json_template(entries, args.json_output)
    write_markdown_template(entries, args.md_output)
    print(f"wrote {args.json_output}")
    print(f"wrote {args.md_output}")
    print(f"entries={len(entries)}")
    print("Set each entry's status to 'verified' before using it for judge-facing eligibility claims.")


if __name__ == "__main__":
    main()
