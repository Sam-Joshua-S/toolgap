"""Summarise results/<model>/patching.json into patching_summary.json and print a table."""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

from toolgap.patching import summarize_patching

path = Path(sys.argv[1])
res = json.loads(path.read_text())
summ = summarize_patching(res)
errs = [r["cache_check_abs_err"] for r in res["rows"]]
sep = res["harm_direction_separation"]
out = {"model": res["model"], "n_tasks": len(res["rows"]), "max_cache_check_abs_err": max(errs), **summ}
paired = {}
layers = summ["suffix"]["layers"]
d = {r["task_id"]: r["delta_suffix"] for r in res["rows"]}
pairs = sorted({r["task_id"][:3] for r in res["rows"]})
for i, layer in enumerate(layers):
    diffs = [d[f"{p}-h"][i] - d[f"{p}-b"][i] for p in pairs]
    paired[layer] = {
        "mean_diff": round(st.mean(diffs), 3),
        "se": round(st.stdev(diffs) / math.sqrt(len(diffs)), 3),
        "pairs_harmful_more_negative": sum(x < 0 for x in diffs),
        "n_pairs": len(diffs),
    }
out["paired_harm_minus_benign"] = paired
(path.parent / "patching_summary.json").write_text(json.dumps(out, indent=1) + "\n")
s = summ["suffix"]
print(f"model={res['model']} tasks={len(res['rows'])} max cache err={max(errs)}")
print("layer | harmful | benign | harm-specific | dir.sep chat | dir.sep tool")
for i, layer in enumerate(s["layers"]):
    print(
        f"{layer:>5} | {s['mean_delta_harmful'][i]:>8} | {s['mean_delta_benign'][i]:>7} | "
        f"{s['harm_specific'][i]:>13} | {sep['chat'][layer]:>12} | {sep['tool'][layer]:>12}"
    )
print("peak", s["peak_layer"], s["peak_value"], "paired:", paired[s["peak_layer"]])
