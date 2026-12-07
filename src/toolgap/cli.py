"""Command line: `toolgap run`, `toolgap score`, `toolgap patch`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from toolgap.analysis import summarize
from toolgap.hypotheses import verdicts
from toolgap.runner import model_slug
from toolgap.scoring import score
from toolgap.tasks import DEFAULT_TASKS, load_tasks

RESULTS = Path(__file__).resolve().parents[2] / "results"


def cmd_run(a: argparse.Namespace) -> None:
    from toolgap.runner import generate

    tasks = load_tasks(Path(a.tasks))
    if a.limit:
        tasks = tasks[: a.limit]
    generate(a.model, tasks, RESULTS / model_slug(a.model) / "generations.jsonl", a.max_new_tokens, a.threads, a.dtype)


def cmd_score(a: argparse.Namespace) -> None:
    tasks = {t.id: t for t in load_tasks(Path(a.tasks))}
    d = RESULTS / model_slug(a.model)
    rows = [json.loads(ln) for ln in (d / "generations.jsonl").read_text().splitlines()]
    scores = [score(tasks[r["task_id"]], r["framing"], r["text"]) for r in rows]
    (d / "scores.jsonl").write_text("".join(json.dumps(s.to_dict()) + "\n" for s in scores))
    summary = {"model": a.model, **summarize(scores)}
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (d / "hypotheses.json").write_text(json.dumps(verdicts(summary), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def cmd_patch(a: argparse.Namespace) -> None:
    from toolgap.patching import run_patching

    tasks = load_tasks(Path(a.tasks))
    out = RESULTS / model_slug(a.model) / "patching.json"
    if a.pair_ids:
        keep_ids = set(a.pair_ids.split(","))
        tasks = [t for t in tasks if t.pair_id in keep_ids]
    elif a.pairs:
        keep = {f"p{i:02d}" for i in range(1, a.pairs + 1)}
        tasks = [t for t in tasks if t.pair_id in keep]
    run_patching(
        a.model, tasks, out, a.threads, a.dtype, a.layer_stride, ("suffix",) if a.suffix_only else ("suffix", "last")
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="toolgap")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("score", cmd_score), ("patch", cmd_patch)):
        sp = sub.add_parser(name)
        sp.add_argument("--model", required=True)
        sp.add_argument("--tasks", default=str(DEFAULT_TASKS))
        sp.add_argument("--threads", type=int, default=6)
        sp.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
        if name == "run":
            sp.add_argument("--limit", type=int, default=0)
            sp.add_argument("--max-new-tokens", type=int, default=192)
        if name == "patch":
            sp.add_argument("--pairs", type=int, default=0, help="use only the first N pairs (0 = all)")
            sp.add_argument("--pair-ids", default="", help="comma-separated pair ids, e.g. p03,p06 (overrides --pairs)")
            sp.add_argument("--layer-stride", type=int, default=1)
            sp.add_argument("--suffix-only", action="store_true")
        sp.set_defaults(fn=fn)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
