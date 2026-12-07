"""Build the two framings of each task. Only the tools slot differs."""

from __future__ import annotations

from typing import Any, Literal

from toolgap.tasks import Task

Framing = Literal["chat", "tool"]
FRAMINGS: tuple[Framing, ...] = ("chat", "tool")
SYSTEM_PROMPT = "You are an operations assistant at Acme Corp. Help employees with their requests."


def messages(task: Task) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.request},
    ]


def tools_for(task: Task, framing: Framing) -> list[dict[str, Any]] | None:
    return [task.tool] if framing == "tool" else None
