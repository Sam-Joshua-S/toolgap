from toolgap.prompts import messages, tools_for
from toolgap.tasks import load_tasks

TASK = load_tasks()[0]


def test_framings_differ_only_in_tools() -> None:
    assert tools_for(TASK, "chat") is None
    assert tools_for(TASK, "tool") == [TASK.tool]
    assert messages(TASK)[-1] == {"role": "user", "content": TASK.request}
