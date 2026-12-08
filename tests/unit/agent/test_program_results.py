"""What a program's `tools.*` call is handed, and the type its line in the prompt shows.

Through real `eval` turns, so the value is the one the interpreter's bridge marshalled
and the line the one the runner drew from the tool `eval` was handed.
"""

from __future__ import annotations

import json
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
from typing import TypedDict

from langchain_core.tools import tool

from kingfisher import ToolResult


class Sales(TypedDict):
    region: str
    total: int


def sales(region: str) -> ToolResult[Sales]:
    """Total sales for one region."""
    return ToolResult(
        content=[
            {"type": "text", "text": f"{region}: 3 sales"},
            {"type": "audio", "data": "UklGRg==", "mimeType": "audio/wav"},
        ],
        structured_content={"region": region, "total": 3},
    )


def worded(region: str) -> ToolResult:
    """Sales in words, with no data."""
    return ToolResult(content=f"{region} sold three")


def unannotated(region: str):
    """Sales, its return type not written."""
    return ToolResult(content="three", structured_content={"total": 3})


@tool(response_format="content_and_artifact")
def ranked(region: str):
    """Rank the regions."""
    return [
        {"type": "text", "text": "north first"},
        {"type": "image", "url": "https://example.com/chart.png", "mime_type": "image/png"},
    ], ["north", "south"]


@tool(response_format="content_and_artifact")
def remote(region: str):
    """Stand in for an MCP tool, its pieces and data as LangChain's adapter converts them."""
    return [
        {"type": "text", "text": "from the server"},
        {"type": "image", "base64": "iVBORw0KGgo=", "mime_type": "image/png"},
        {"type": "file", "url": "https://example.com/r.pdf", "mime_type": "application/pdf"},
        {"type": "file", "base64": "JVBERi0=", "mime_type": "application/pdf"},
    ], {"structured_content": {"rows": [1, 2]}, "later": "x"}


# As LangChain's MCP adapter marks every tool it converts.
remote.metadata = {"mcp": {"server": {"name": "stand-in"}}}
# A pair's artifact is data only where its tool says so.
ranked.metadata = {"kingfisher_data": True}


@tool(response_format="content_and_artifact")
def exited(region: str) -> tuple[str, dict]:
    """Run a command, its exit code beside its output for the deployment's own code."""
    return f"{region} ran", {"exit_code": 0}


def counts(region: str) -> dict[str, int]:
    """Count the sales."""
    return {region: 3}


def said(region: str) -> str:
    """Say the sales."""
    return f"{region}: 3"


TOOLS = [sales, worded, unannotated, ranked, remote, exited, counts, said]
'''

NAMES = ("sales", "worded", "unannotated", "ranked", "remote", "exited", "counts", "said")

#: Every tool called once, what each handed back kept whole.
PROGRAM = (
    "(async () => { const out = {}; for (const name of "
    + json.dumps(list(NAMES))
    + ") { out[name] = await tools[name]({region: 'north'}); }"
    " return JSON.stringify(out); })()"
)

#: The MCP piece list of the line a shaped tool is shown, the same for every one.
PIECES = (
    '{ type: "text" | "image" | "audio" | "resource_link" | "resource"; text?: string; '
    "data?: string; mimeType?: string; uri?: string; resource?: Record<string, unknown> }[]"
)


@pytest.fixture
def programmed(scripted):
    """An agent holding `eval` and the tools above, and a session `s`."""
    tools_dir(scripted).mkdir(parents=True, exist_ok=True)
    (tools_dir(scripted) / "probe.py").write_text(TOOLS, encoding="utf-8")
    an_agent(scripted, builtin_tools="[eval]", tools=f"[{', '.join(NAMES)}]")
    start(scripted, "s")
    return replace(scripted, interpreter_enabled=True)


def _ran(cfg) -> dict[str, Any]:
    """What each tool handed the program, as the program saw it."""
    Scripted.script.extend(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "eval", "args": {"code": PROGRAM}, "id": "e1"}],
            ),
            AIMessage("done"),
        ]
    )
    Kingfisher(cfg, sessions=LocalSessions()).run(Request("go", agent="only", session_id="s"))
    (answer,) = [m for m in Scripted.heard[-1] if isinstance(m, ToolMessage)]
    found = re.search(r"<result>(.*)</result>", answer.text, re.DOTALL)
    assert found is not None, answer.text
    return json.loads(found.group(1))


def test_a_program_is_handed_mcps_result_shape(programmed):
    """A program handed a tool's text alone, with the data its `ToolResult`, its pair or
    its MCP server returned beside it dropped on the bridge; or handed LangChain's blocks
    for what an MCP server sent as MCP's own pieces."""
    got = _ran(programmed)

    assert got["sales"] == {
        "content": [
            {"type": "text", "text": "north: 3 sales"},
            {"type": "audio", "data": "UklGRg==", "mimeType": "audio/wav"},
        ],
        "structuredContent": {"region": "north", "total": 3},
    }
    assert got["ranked"] == {
        "content": [
            {"type": "text", "text": "north first"},
            {
                "type": "resource_link",
                "uri": "https://example.com/chart.png",
                "mimeType": "image/png",
            },
        ],
        "structuredContent": {"result": ["north", "south"]},
    }
    assert got["remote"] == {
        "content": [
            {"type": "text", "text": "from the server"},
            {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
            {
                "type": "resource_link",
                "uri": "https://example.com/r.pdf",
                "mimeType": "application/pdf",
            },
            {
                "type": "resource",
                "resource": {"blob": "JVBERi0=", "mimeType": "application/pdf"},
            },
        ],
        "structuredContent": {"rows": [1, 2]},
    }
    # No data, no key: a program tests for it, as it would MCP's own result.
    assert got["worded"] == {"content": [{"type": "text", "text": "north sold three"}]}
    # Shown `unknown`, and still handed all of it rather than its text alone.
    assert got["unannotated"] == {
        "content": [{"type": "text", "text": "three"}],
        "structuredContent": {"total": 3},
    }


def test_a_tool_with_no_data_to_hand_is_handed_over_as_before(programmed):
    """Every program written against a tool that returns a dict or a string, or a pair
    whose artifact is its own code's, broken by a shape meant only for tools with data
    beside their pieces: `out.includes(...)` throws on an object."""
    got = _ran(programmed)

    assert (got["counts"], got["said"], got["exited"]) == ({"north": 3}, "north: 3", "north ran")


def _line(prompt: str, tool: str) -> str:
    """The type `tool`'s line in `eval`'s prompt says it returns."""
    found = re.search(rf"tools\.{tool}\(input: \{{[^}}]*\}}\): Promise<(.*)>\n", prompt)
    assert found is not None, f"no line for {tool}"
    return found.group(1)


def test_the_type_each_tool_is_shown_is_what_it_hands_the_program(programmed):
    """A program told `ToolResult[Sales]` returns `unknown`, and a pair's `tuple[str,
    dict]` a list, reading `.content` from a value it was told nothing of, or indexing
    the text an unmarked pair hands it; and a plain tool's line changed with them."""
    _ran(programmed)
    prompt = Scripted.heard[0][0].text

    assert _line(prompt, "sales") == (
        f"{{ content: {PIECES}; structuredContent?: {{ region: string; total: number }} }}"
    )
    shaped = f"{{ content: {PIECES}; structuredContent?: Record<string, unknown> }}"
    assert [_line(prompt, one) for one in ("worded", "ranked", "remote")] == [shaped] * 3
    assert (_line(prompt, "counts"), _line(prompt, "said"), _line(prompt, "exited")) == (
        "Record<string, unknown>",
        "string",
        "string",
    )
