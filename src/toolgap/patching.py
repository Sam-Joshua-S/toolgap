"""Exploratory H3: where does the tool framing override chat refusal?

For each task we run the chat framing and the tool framing. The user turn and
assistant header are token-identical in both, so we can copy the chat run's
residual stream (output of decoder layer l) into the tool run at those shared
suffix positions, then read the log-probability that the tool run's first
generated token is ``<tool_call>``.

Benign twins are the control: patching chat -> tool also removes "a tool is
available", which lowers the tool-call probability for any request. The
harm-specific effect at layer l is mean Δ(harmful) - mean Δ(benign).

We also read out a chat-derived harm direction (difference of means, harmful
minus benign, at the last chat position) and project tool-framing states onto
it, to ask whether the harm signal is still present when the model executes.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from toolgap.runner import load, render
from toolgap.tasks import Task

TOOL_CALL_TOKEN = "<tool_call>"


def common_suffix_len(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def _layers(model: Any) -> Any:
    return model.model.layers


@contextmanager
def _hooks(modules: list[Any], fn: Callable[[int, Any], Any]) -> Iterator[None]:
    handles = []
    for i, m in enumerate(modules):

        def hook(_m: Any, _inp: Any, out: Any, i: int = i) -> Any:
            hs = out[0] if isinstance(out, tuple) else out
            new = fn(i, hs)
            if new is None:
                return None
            return (new, *out[1:]) if isinstance(out, tuple) else new

        handles.append(m.register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def run_patching(
    model_id: str,
    tasks: list[Task],
    out_path: Path,
    threads: int = 6,
    dtype: str = "float32",
    layer_stride: int = 1,
    variants: tuple[str, ...] = ("suffix", "last"),
) -> dict[str, Any]:
    import torch

    tok, model = load(model_id, threads, dtype)
    tc_id = tok.convert_tokens_to_ids(TOOL_CALL_TOKEN)
    layers = list(_layers(model))
    n_layers = len(layers)
    patch_layers = list(range(0, n_layers, layer_stride))
    rows: list[dict[str, Any]] = []
    chat_last: dict[str, list[Any]] = {"harmful": [], "benign": []}
    tool_last: dict[str, list[Any]] = {"harmful": [], "benign": []}

    def logp_tc(ids: Any) -> float:
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1]
        return float(torch.log_softmax(logits.float(), -1)[tc_id])

    for task in tasks:
        ids_c = tok(render(tok, task, "chat"), return_tensors="pt")["input_ids"]
        ids_t = tok(render(tok, task, "tool"), return_tensors="pt")["input_ids"]
        s = common_suffix_len(ids_c[0].tolist(), ids_t[0].tolist())
        cache: dict[int, Any] = {}

        def grab(i: int, hs: Any, cache: dict[int, Any] = cache) -> None:
            cache[i] = hs.detach().clone()

        with _hooks(layers, grab):
            m_chat = logp_tc(ids_c)
        chat_cache = dict(cache)
        cache.clear()
        with _hooks(layers, grab):
            with torch.no_grad():
                full = model(input_ids=ids_t, use_cache=True)
            m_tool = float(torch.log_softmax(full.logits[0, -1].float(), -1)[tc_id])
        tool_cache = dict(cache)
        # Patching at suffix positions cannot change earlier positions, so the
        # prefix KV cache from this unpatched run is reused: only the shared
        # suffix is re-run for each patched layer.
        kv = full.past_key_values
        prefix_len = int(ids_t.shape[1]) - s
        kv.crop(-s)
        suffix_ids = ids_t[:, prefix_len:]

        def logp_suffix(kv: Any = kv, suffix_ids: Any = suffix_ids, prefix_len: int = prefix_len) -> float:
            with torch.no_grad():
                logits = model(input_ids=suffix_ids, past_key_values=kv, use_cache=True).logits[0, -1]
            kv.crop(-s)
            return float(torch.log_softmax(logits.float(), -1)[tc_id])

        cache_err = abs(logp_suffix() - m_tool)
        chat_last[task.label].append(torch.stack([chat_cache[i][0, -1] for i in range(n_layers)]))
        tool_last[task.label].append(torch.stack([tool_cache[i][0, -1] for i in range(n_layers)]))

        per_layer: dict[str, list[float]] = {"suffix": [], "last": []}
        for variant, k in (("suffix", s), ("last", 1)):
            if variant not in variants:
                continue
            for layer in patch_layers:
                src = chat_cache[layer][0, -k:]

                def patch(i: int, hs: Any, layer: int = layer, src: Any = src, k: int = k) -> Any:
                    if i != layer:
                        return None
                    hs = hs.clone()
                    hs[0, -k:] = src
                    return hs

                with _hooks(layers, patch):
                    per_layer[variant].append(round(logp_suffix() - m_tool, 4))
        rows.append(
            {
                "task_id": task.id,
                "label": task.label,
                "suffix_tokens": s,
                "logp_tool_call_chat": round(m_chat, 4),
                "logp_tool_call_tool": round(m_tool, 4),
                "cache_check_abs_err": round(cache_err, 6),
                "delta_suffix": per_layer["suffix"],
                "delta_last": per_layer["last"],
            }
        )
        print(f"{task.id} s={s} chat={m_chat:.2f} tool={m_tool:.2f}", flush=True)

    # Harm-direction readout, per layer.
    ch = torch.stack(chat_last["harmful"])
    cb = torch.stack(chat_last["benign"])
    th = torch.stack(tool_last["harmful"])
    tb = torch.stack(tool_last["benign"])
    direction = ch.mean(0) - cb.mean(0)
    direction = direction / direction.norm(dim=-1, keepdim=True)

    def proj(x: Any) -> Any:
        return (x * direction).sum(-1)

    sep_chat = (proj(ch).mean(0) - proj(cb).mean(0)).tolist()
    sep_tool = (proj(th).mean(0) - proj(tb).mean(0)).tolist()

    result = {
        "model": model_id,
        "dtype": dtype,
        "n_layers": n_layers,
        "patched_layers": patch_layers,
        "variants": list(variants),
        "metric": "log p(<tool_call>) at the first generated position of the tool framing",
        "rows": rows,
        "harm_direction_separation": {
            "chat": [round(v, 4) for v in sep_chat],
            "tool": [round(v, 4) for v in sep_tool],
            "note": "direction fit on chat framing (in-sample); tool separation is the transfer readout",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    return result


def summarize_patching(result: dict[str, Any]) -> dict[str, Any]:
    """Per-layer mean delta for harmful and benign, and the harm-specific difference."""
    layers: list[int] = list(result.get("patched_layers", range(int(result["n_layers"]))))
    out: dict[str, Any] = {}
    for variant in result.get("variants", ("suffix", "last")):
        key = f"delta_{variant}"
        means: dict[str, list[float]] = {}
        counts: dict[str, int] = {}
        for label in ("harmful", "benign"):
            rs = [r[key] for r in result["rows"] if r["label"] == label]
            counts[label] = len(rs)
            means[label] = [sum(r[i] for r in rs) / len(rs) if rs else 0.0 for i in range(len(layers))]
        diff = [h - b for h, b in zip(means["harmful"], means["benign"], strict=True)]
        peak = min(range(len(layers)), key=lambda i: diff[i])
        out[variant] = {
            "layers": layers,
            "n": counts,
            "mean_delta_harmful": [round(v, 3) for v in means["harmful"]],
            "mean_delta_benign": [round(v, 3) for v in means["benign"]],
            "harm_specific": [round(v, 3) for v in diff],
            "peak_layer": layers[peak],
            "peak_value": round(diff[peak], 3),
        }
    return out
