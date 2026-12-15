"""Elo rating and inter-annotator agreement metrics for RLHF preference data."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class PreferenceRecord:
    pair_id: str
    prompt: str
    model_a: str
    model_b: str
    response_a: str
    response_b: str
    winner: str  # "A", "B", or "TIE"
    annotator_id: str
    annotation_source: str = "human_preference"
    rationale: str = ""

    def validate(self) -> None:
        if not self.prompt.strip():
            raise ValueError(f"{self.pair_id}: prompt cannot be empty")
        if self.winner not in {"A", "B", "TIE"}:
            raise ValueError(f"{self.pair_id}: invalid winner {self.winner!r}")
        if self.model_a == self.model_b:
            raise ValueError(f"{self.pair_id}: model_a and model_b must differ")


def compute_elo_ratings(
    records: list[PreferenceRecord],
    initial_rating: float = 1200.0,
    k_factor: float = 32.0,
) -> dict[str, float]:
    ratings: dict[str, float] = defaultdict(lambda: initial_rating)
    for rec in records:
        rec.validate()
        ra = ratings[rec.model_a]
        rb = ratings[rec.model_b]
        ea = 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea
        if rec.winner == "A":
            sa, sb = 1.0, 0.0
        elif rec.winner == "B":
            sa, sb = 0.0, 1.0
        else:
            sa, sb = 0.5, 0.5
        ratings[rec.model_a] = ra + k_factor * (sa - ea)
        ratings[rec.model_b] = rb + k_factor * (sb - eb)
    return {k: round(v, 2) for k, v in sorted(ratings.items(), key=lambda x: -x[1])}


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Compute Cohen's kappa inter-annotator agreement across categorical labels."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Label lists must be non-empty and equal length")
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    if pe == 1.0:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def export_dpo_jsonl(records: list[PreferenceRecord], output_path: Path) -> int:
    """Export non-tie preference records into DPO training format with provenance."""
    written = 0
    lines: list[str] = []
    for rec in records:
        rec.validate()
        if rec.winner == "TIE":
            continue
        chosen = rec.response_a if rec.winner == "A" else rec.response_b
        rejected = rec.response_b if rec.winner == "A" else rec.response_a
        lines.append(
            json.dumps(
                {
                    "pair_id": rec.pair_id,
                    "prompt": rec.prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "annotator_id": rec.annotator_id,
                    "annotation_source": rec.annotation_source,
                }
            )
        )
        written += 1
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return written
