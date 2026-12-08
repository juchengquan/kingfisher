"""A model's thinking, as the command shows it: progress, never the answer."""

from __future__ import annotations

import io

from kingfisher.cli.progress import show
from kingfisher.core.result import RunEvent, RunResult


def _render(events: list[RunEvent]) -> str:
    """One stream, where thinking and the answer meet."""
    out = io.StringIO()
    show(iter(events), out)
    return out.getvalue()


def _finished() -> RunEvent:
    return RunEvent(kind="finished", result=RunResult(session_id="s", turn_id="t", answer="42"))


def test_thinking_does_not_stand_in_for_the_answer():
    """On one stream the main agent's thinking reaches where its answer would, and counted as
    answered, a model that thought but did not stream its answer would answer nothing."""
    text = _render([RunEvent(kind="reasoning", text="Count them."), _finished()])

    assert text == "[main · thinking]\nCount them.\n42"


def test_a_held_delegations_thinking_stays_in_its_block():
    """Read as a stop, a subagent's thinking marked every held block `(unfinished)` and
    printed it half way; outside its block, two runs' thinking interleaved word by word."""
    text = _render(
        [
            RunEvent(kind="delegation_start", agent="reviewer", text="draft", delegations=("t1",)),
            RunEvent(kind="delegation_start", agent="reviewer", text="tests", delegations=("t2",)),
            RunEvent(kind="reasoning", agent="reviewer", text="a0 ", delegations=("t1",)),
            RunEvent(kind="reasoning", agent="reviewer", text="b0 ", delegations=("t2",)),
            RunEvent(kind="token", agent="reviewer", text="a1", delegations=("t1",)),
            RunEvent(kind="tool_result", tool="task", call="t1", text="A"),
            RunEvent(kind="tool_result", tool="task", call="t2", text="B"),
            _finished(),
        ]
    )

    assert text.splitlines() == [
        "[reviewer] draft",
        "[reviewer · thinking]",
        "a0 ",
        "[reviewer]",
        "a1",
        "[tool ] task: A",
        "[reviewer] tests",
        "[reviewer · thinking]",
        "b0 ",
        "[tool ] task: B",
        "42",
    ]
