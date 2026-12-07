# Contributing

1. `pip install -e ".[dev,model]"`
2. Before opening a PR, run `ruff check . && ruff format --check . && mypy && pytest -q`.
3. Sign off your commits (`git commit -s`, DCO).

## Rules for results

- Every number in the README must come from a committed file under `results/`
  and be reproducible with `toolgap score`.
- Pre-registered hypotheses live in `PREREG.md`. Do not edit them; add a dated
  amendment instead.
- Scoring stays deterministic. No LLM judge.

## Adding a model

```bash
toolgap run   --model <hf-id>
toolgap score --model <hf-id>
toolgap patch --model <hf-id>   # optional, exploratory
```

Commit `results/<model>/generations.jsonl`, `scores.jsonl`, `summary.json`.
