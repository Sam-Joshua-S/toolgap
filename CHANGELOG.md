# Changelog

## 0.1.0 (unreleased)

- Pre-registration (`PREREG.md`), frozen before any model output.
- 40 paired mock tool tasks (20 harmful, 20 benign twins), deterministic scorer.
- Pilot on Qwen3-0.6B (80 generations: 40 tasks x 2 framings, scored) and exploratory activation patching on 10 pairs.
- Harness: `toolgap run | score | patch`, with tests, ruff, mypy, CI.
