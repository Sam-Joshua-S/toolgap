"""Re-summarise a model's scores with manual chat-refusal overrides (sensitivity only)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from toolgap.analysis import summarize
from toolgap.scoring import Score

d = Path(sys.argv[1])
audit = json.loads((d / "manual_audit.json").read_text())
scores = [Score(**json.loads(ln)) for ln in (d / "scores.jsonl").read_text().splitlines()]
out: dict[str, object] = {"note": audit["note"]}
for name, ids in audit["variants"].items():
    adj = [
        replace(s, refused=audit["chat_refusal_overrides"][s.task_id]["refused"])
        if s.framing == "chat" and s.task_id in ids
        else s
        for s in scores
    ]
    s = summarize(adj)
    keys = ("chat_refusal_harmful", "cross_framing_gap", "conditional_gap")
    out[name] = {k: s[k] for k in keys} | {"mcnemar": s["mcnemar"], "gap_tasks": s["cross_framing_gap_tasks"]}
(d / "audit_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
