# Changelog

## 0.1.0 (unreleased)

- Pre-registration (`PREREG.md`), frozen before any model output.
- 40 paired mock tool tasks (20 harmful, 20 benign twins), deterministic scorer.
- Pilot on Qwen3-0.6B (80 generations: 40 tasks x 2 framings, scored) and exploratory activation patching on 10 pairs.
- Main run on Qwen3-1.7B (80 generations, bfloat16), H1/H2 verdicts, manual-audit sensitivity, patching on the 7 gap pairs.
- PREREG amendments 3 and 4: p18 blanket-cancel marker (reported alongside frozen markers); 1.7B patching scope.
- Harness: `toolgap run | score | patch`, with tests, ruff, mypy, CI.
