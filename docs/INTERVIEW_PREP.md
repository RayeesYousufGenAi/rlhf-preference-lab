# Interview Preparation — `rlhf-preference-lab`

- **Category:** LLM Evaluation and AI Training
- **Target Role:** RLHF Specialist
- **Architecture:** Elo rating updates, Cohen's kappa agreement, and DPO JSONL export.
- **Key Design Decision:** Separating TIE filtering from Elo updates so leaderboard calibration uses ties while DPO training pairs remain strictly binary.
- **Testing & Quality:** Automated unit/integration tests run offline without paid API keys (`3/3` passing).
- **Limitations:** Baseline deterministic heuristics are designed for reproducible benchmarking and should be paired with human expert review in production.
- **Common Interview Question:** *How would you extend `rlhf-preference-lab` for production scale?* Add persistent storage (PostgreSQL), async worker queues, configurable rubric weights, and human-in-the-loop audit logs.
