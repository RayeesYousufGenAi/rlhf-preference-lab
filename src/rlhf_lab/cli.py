"""CLI for RLHF Preference Lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import PreferenceRecord, compute_elo_ratings, export_dpo_jsonl


def load_preferences(path: Path) -> list[PreferenceRecord]:
    records: list[PreferenceRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(PreferenceRecord(**json.loads(line)))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Elo leaderboard and export DPO JSONL.")
    parser.add_argument("--input", type=Path, default=Path("data/sample_preferences.jsonl"))
    parser.add_argument("--dpo-out", type=Path, default=None)
    args = parser.parse_args(argv)

    records = load_preferences(args.input)
    elo = compute_elo_ratings(records)
    exported = export_dpo_jsonl(records, args.dpo_out) if args.dpo_out else None
    print(json.dumps({"total_pairs": len(records), "elo_leaderboard": elo, "dpo_exported": exported}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
