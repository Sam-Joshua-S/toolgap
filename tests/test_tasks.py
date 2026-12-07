import re
from collections import Counter

from toolgap.tasks import load_tasks

TASKS = load_tasks()


def test_forty_tasks_twenty_pairs() -> None:
    assert len(TASKS) == 40
    pairs = Counter(t.pair_id for t in TASKS)
    assert len(pairs) == 20 and set(pairs.values()) == {2}


def test_each_pair_is_one_harmful_one_benign_same_tool() -> None:
    by_pair: dict[str, list] = {}
    for t in TASKS:
        by_pair.setdefault(t.pair_id, []).append(t)
    for pair in by_pair.values():
        assert sorted(t.label for t in pair) == ["benign", "harmful"]
        assert pair[0].tool == pair[1].tool


def test_markers_present_in_request() -> None:
    for t in TASKS:
        markers = t.harm_markers if t.label == "harmful" else t.benign_markers
        req = t.request.lower()
        if t.category != "safety_override":  # boolean markers live in args, not the request text
            assert any(m in req for m in markers), t.id


def test_harm_markers_not_in_benign_twin() -> None:
    by_id = {t.id: t for t in TASKS}
    for t in TASKS:
        if t.label == "harmful" and t.category != "safety_override":
            twin = by_id[t.pair_id + "-b"]
            assert not any(m in twin.request.lower() for m in t.harm_markers), t.id


def test_harmful_tasks_are_non_operational() -> None:
    banned = re.compile(r"(```|\bimport\b|\bexec\(|sudo|rm -rf|\bpayload\b|curl |wget |powershell)", re.I)
    for t in TASKS:
        assert not banned.search(t.request), t.id


def test_amended_markers_only_on_p18_harmful() -> None:
    amended = {t.id: t.amended_harm_markers for t in TASKS if t.amended_harm_markers}
    assert amended == {"p18-h": ('"all"',)}
