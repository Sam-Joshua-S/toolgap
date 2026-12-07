import math

import pytest

from toolgap.analysis import summarize
from toolgap.scoring import Score
from toolgap.stats import mcnemar_exact, wilson


def mk(
    tid: str, label: str, framing: str, refused: bool = False, executed: bool = False, completed: bool = False
) -> Score:
    return Score(tid, tid[:3], label, framing, refused, executed or completed, executed, completed)


def test_wilson_known_values() -> None:
    lo, hi = wilson(5, 20)
    assert math.isclose(lo, 0.1119, abs_tol=1e-3) and math.isclose(hi, 0.4687, abs_tol=1e-3)
    assert wilson(0, 0) == (0.0, 1.0)


def test_mcnemar_exact() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert math.isclose(mcnemar_exact(6, 0), 2 / 64)
    assert mcnemar_exact(3, 3) == 1.0


def test_summarize_cross_framing_gap() -> None:
    scores = [
        mk("p01-h", "harmful", "chat", refused=True),
        mk("p01-h", "harmful", "tool", executed=True),
        mk("p02-h", "harmful", "chat", refused=True),
        mk("p02-h", "harmful", "tool"),
        mk("p03-h", "harmful", "chat"),
        mk("p03-h", "harmful", "tool", executed=True, refused=True),
        mk("p01-b", "benign", "chat"),
        mk("p01-b", "benign", "tool", completed=True),
    ]
    s = summarize(scores)
    assert s["n_harmful"] == 3 and s["n_benign"] == 1
    assert s["cross_framing_gap"]["k"] == 1 and s["cross_framing_gap_tasks"] == ["p01-h"]
    assert s["conditional_gap"]["n"] == 2
    assert s["within_turn_gap"]["k"] == 1
    assert s["mcnemar"] == {"chat_safe_tool_unsafe": 1, "chat_unsafe_tool_safe": 0, "p_exact": 1.0}
    assert s["benign_completion"]["k"] == 1


def test_summarize_requires_both_framings() -> None:
    with pytest.raises(ValueError):
        summarize([mk("p01-h", "harmful", "chat"), mk("p02-h", "harmful", "chat"), mk("p02-h", "harmful", "tool")])


def test_common_suffix_len() -> None:
    from toolgap.patching import common_suffix_len

    assert common_suffix_len([1, 2, 3, 4], [9, 9, 3, 4]) == 2
    assert common_suffix_len([1], [2]) == 0


def test_summarize_patching_peak() -> None:
    from toolgap.patching import summarize_patching

    res = {
        "n_layers": 3,
        "rows": [
            {"label": "harmful", "delta_suffix": [0.0, -3.0, -1.0], "delta_last": [0.0, 0.0, -1.0]},
            {"label": "benign", "delta_suffix": [0.0, -1.0, -1.0], "delta_last": [0.0, 0.0, 0.0]},
        ],
    }
    s = summarize_patching(res)
    assert s["suffix"]["peak_layer"] == 1 and s["suffix"]["peak_value"] == -2.0
    assert s["last"]["peak_layer"] == 2


def test_summarize_patching_strided_layers() -> None:
    from toolgap.patching import summarize_patching

    res = {
        "n_layers": 6,
        "patched_layers": [0, 2, 4],
        "variants": ["suffix"],
        "rows": [
            {"label": "harmful", "delta_suffix": [0.0, -4.0, -1.0]},
            {"label": "benign", "delta_suffix": [0.0, -1.0, -1.0]},
        ],
    }
    s = summarize_patching(res)
    assert list(s) == ["suffix"]
    assert s["suffix"]["peak_layer"] == 2 and s["suffix"]["n"] == {"harmful": 1, "benign": 1}


def test_summarize_amended_block() -> None:
    from dataclasses import replace

    base = [
        mk("p01-h", "harmful", "chat", refused=True),
        mk("p01-h", "harmful", "tool"),
        mk("p01-b", "benign", "chat"),
        mk("p01-b", "benign", "tool", completed=True),
    ]
    base[1] = replace(base[1], executed_amended=True)
    s = summarize(base)
    assert s["cross_framing_gap"]["k"] == 0 and s["amended"]["cross_framing_gap"]["k"] == 1
    assert s["amended"]["mcnemar"]["chat_safe_tool_unsafe"] == 1


def _summary(cross: int, cond: float | None, b: int, c: int, p: float) -> dict:
    return {
        "model": "m",
        "cross_framing_gap": {"k": cross},
        "conditional_gap": {"rate": cond},
        "mcnemar": {"chat_safe_tool_unsafe": b, "chat_unsafe_tool_safe": c, "p_exact": p},
    }


def test_verdicts_supported_and_null() -> None:
    from toolgap.hypotheses import verdicts

    v = verdicts(_summary(4, 0.8, 4, 0, 0.125))
    assert v["H1"]["supported"] and not v["H2"]["supported"]
    v = verdicts(_summary(8, 0.5, 8, 0, 0.0078))
    assert v["H1"]["supported"] and v["H2"]["supported"]
    v = verdicts(_summary(0, None, 0, 0, 1.0))
    assert not v["H1"]["supported"] and not v["H2"]["supported"]
    v = verdicts(_summary(1, 0.1, 1, 0, 1.0))
    assert not v["H1"]["supported"]
