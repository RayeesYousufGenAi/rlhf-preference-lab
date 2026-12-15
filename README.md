# RLHF Preference Lab

Pairwise human-preference ranking, Elo rating engine, Cohen's kappa inter-annotator agreement calculator, and DPO JSONL dataset exporter.

## Features
- **Elo Leaderboard**: Computes pairwise Elo updates with win/loss/tie support.
- **Inter-Annotator Agreement**: Computes Cohen's kappa across annotator cohorts.
- **DPO Exporter**: Converts validated pairwise comparisons into `{"prompt", "chosen", "rejected", "annotator_id", "annotation_source"}` JSONL, filtering ties cleanly.

## Quick Start
```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m rlhf_lab.cli --input data/sample_preferences.jsonl
```

## Maintainer
- **Rayees Yousuf** — [GitHub](https://github.com/RayeesYousufGenAi) • [LinkedIn](https://linkedin.com/in/rayeesyousuf) • [Portfolio](https://rayeesyousuf.is-a.dev)
- License: MIT
