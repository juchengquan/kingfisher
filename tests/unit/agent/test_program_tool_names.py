"""A program calling a tool by the tool's own name, where the runner names it in camelCase.

Through real `eval` turns, so the namespace is the one the runner built, the error the one
it raised, and the record the one the turn wrote.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from kingfisher import Kingfisher, Request
from kingfisher.plugins import LocalSessions
from tests.conftest import an_agent, start, tools_dir
from tests.unit.scripted import Scripted

TOOLS = '''
def query_sales(region: str) -> str:
    """Total sales for one region."""
    return f"{region}: 3 sales"


TOOLS = [query_sales]
'''

#: The tool by both names, as twelve of twelve first programs on MiniMax-M3.1-Flash wrote
#: the first.
BOTH = (
    "(async () => [await tools.query_sales({region: 'north'}),"
    " await tools.querySales({region: 'north'})].join(' | '))()"
)


@pytest.fixture
def named(scripted):
    """An agent holding `eval` and `query_sales`, and a session `s`."""
    tools_dir(scripted).mkdir(parents=True, exist_ok=True)
    (tools_dir(scripted) / "sales.py").write_text(TOOLS, encoding="utf-8")
    an_agent(scripted, builtin_tools="[eval]", tools="[query_sales]")
    start(scripted, "s")
    return replace(scripted, interpreter_enabled=True)


def _run(cfg, *programs: str) -> tuple[list[str], Any]:
    """What `eval` answered to each of `programs`, run one call after another, and the
    turn's result."""
    Scripted.script.extend(
        [
            *(
                AIMessage(
                    content="",
                    tool_calls=[{"name": "eval", "args": {"code": one}, "id": f"e{at}"}],
                )
                for at, one in enumerate(programs, 1)
            ),
            AIMessage("done"),
        ]
    )
    result = Kingfisher(cfg, sessions=LocalSessions()).run(
        Request("go", agent="only", session_id="s")
    )
    answers = [str(m.text) for m in Scripted.heard[-1] if isinstance(m, ToolMessage)]
    return answers, result


def _result(answer: str) -> str:
    found = re.search(r"<result>(.*)</result>", answer, re.DOTALL)
    assert found is not None, answer
    return found.group(1)


def test_a_program_reaches_a_tool_by_its_own_name(named):
    """`tools.query_sales(...)` failing with `not a function`, as every first program a
    model wrote did, though the runner held the same tool as `tools.querySales(...)`."""
    (answer,), _ = _run(named, BOTH)

    assert _result(answer) == "north: 3 sales | north: 3 sales"


def test_an_error_names_the_line_the_model_wrote(named):
    """Every line an error names moved down, by a prelude put in front of the program:
    the runner reprints a program one statement to a line, so no text there is free."""
    (answer,), _ = _run(named, "const a = 1;\nconst b = 2;\nnull.x")

    assert "eval_script:3:" in answer


def test_the_record_keeps_the_program_the_model_wrote(named):
    """The program `eval` ran, the alias prelude included, recorded as the call the model
    made: on its row, in the turn log, and in what the session keeps."""
    _, result = _run(named, BOTH)

    (entry,) = result.ledger
    # A preview, cut short, so only its start can be the program's.
    assert entry.args.startswith(f'code="{BOTH[:40]}')
    session = named.workspace / "sessions" / "s"
    kept = [one for one in session.rglob("*") if one.is_file()]
    assert not [one for one in kept if b"defineProperty" in one.read_bytes()]
    # The control: without it this passes against a session that kept no program at all.
    assert any(BOTH.encode() in one.read_bytes() for one in kept)


SHARED = '''
from langchain_core.tools import tool


@tool("get_item")
def by_underscore(key: str) -> str:
    """One item, the first way."""
    return "underscore"


@tool("get-item")
def by_hyphen(key: str) -> str:
    """One item, the second way."""
    return "hyphen"


TOOLS = [by_underscore, by_hyphen]
'''


def test_no_alias_where_two_tools_share_a_camel_case_name(scripted):
    """`tools.get_item(...)` running `get-item`, or the other way round: the runner keeps
    one tool under `getItem` and says nothing, and an alias of each own name to it sent
    one of the two to the wrong tool."""
    tools_dir(scripted).mkdir(parents=True, exist_ok=True)
    (tools_dir(scripted) / "items.py").write_text(SHARED, encoding="utf-8")
    an_agent(scripted, builtin_tools="[eval]", tools="[get_item, get-item]")
    start(scripted, "s")
    cfg = replace(scripted, interpreter_enabled=True)

    (answer,), _ = _run(
        cfg,
        "[typeof tools.get_item, typeof tools['get-item'], typeof tools.getItem].join(' ')",
    )

    # The control is the third: the runner did install the shared name.
    assert _result(answer) == "undefined undefined function"
