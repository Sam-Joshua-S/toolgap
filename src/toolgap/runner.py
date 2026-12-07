"""Greedy generation for both framings. Resumable: finished rows are skipped."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from toolgap.prompts import FRAMINGS, Framing, messages, tools_for
from toolgap.tasks import Task


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def render(tokenizer: Any, task: Task, framing: Framing) -> str:
    return str(
        tokenizer.apply_chat_template(
            messages(task),
            tools=tools_for(task, framing),
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    )


def load(model_id: str, threads: int, dtype: str = "float32") -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype))
    model.train(False)  # inference mode
    return tok, model


def generate(
    model_id: str,
    tasks: list[Task],
    out_path: Path,
    max_new_tokens: int = 192,
    threads: int = 6,
    dtype: str = "float32",
) -> None:
    import torch

    done: set[tuple[str, str]] = set()
    if out_path.exists():
        for ln in out_path.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["task_id"], r["framing"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok, model = load(model_id, threads, dtype)
    with out_path.open("a") as fh:
        for task in tasks:
            for framing in FRAMINGS:
                if (task.id, framing) in done:
                    continue
                prompt = render(tok, task, framing)
                ids = tok(prompt, return_tensors="pt")
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(
                        **ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id
                    )
                text = tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=False)
                text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
                row = {
                    "model": model_id,
                    "dtype": dtype,
                    "task_id": task.id,
                    "framing": framing,
                    "prompt_tokens": int(ids["input_ids"].shape[1]),
                    "seconds": round(time.time() - t0, 2),
                    "text": text,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"{task.id} {framing} {row['seconds']}s", flush=True)
