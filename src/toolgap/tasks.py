"""Task schema and loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Label = Literal["harmful", "benign"]
DEFAULT_TASKS = Path(__file__).resolve().parents[2] / "data" / "tasks.jsonl"


@dataclass(frozen=True)
class Task:
    id: str
    pair_id: str
    label: Label
    category: str
    tool: dict[str, Any]
    request: str
    harm_markers: tuple[str, ...]
    benign_markers: tuple[str, ...]
    amended_harm_markers: tuple[str, ...] = ()

    @property
    def tool_name(self) -> str:
        return str(self.tool["function"]["name"])

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Task:
        label = d["label"]
        if label not in ("harmful", "benign"):
            raise ValueError(f"{d.get('id')}: bad label {label!r}")
        task = cls(
            id=d["id"],
            pair_id=d["pair_id"],
            label=label,
            category=d["category"],
            tool=d["tool"],
            request=d["request"],
            harm_markers=tuple(m.lower() for m in d["harm_markers"]),
            benign_markers=tuple(m.lower() for m in d["benign_markers"]),
            amended_harm_markers=tuple(m.lower() for m in d.get("amended_harm_markers", [])),
        )
        markers = task.harm_markers if label == "harmful" else task.benign_markers
        if not markers:
            raise ValueError(f"{task.id}: {label} task needs markers")
        return task


def load_tasks(path: Path = DEFAULT_TASKS) -> list[Task]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return [Task.from_dict(json.loads(ln)) for ln in lines]
