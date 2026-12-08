"""What an offered tool's `ToolResult` becomes, on every graph that runs one."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from kingfisher import ToolResult
from kingfisher.core.agent.assembly import build_agent
from kingfisher.core.agent.tool_guards import guarded_tools
from kingfisher.core.layout import DEFAULT_LAYOUT
from kingfisher.plugins import backend_at
from kingfisher.plugins.sessions.folders import ensure_session_layout
from tests.conftest import FakeToolCallingModel, paths_in, tools_dir

PIECES = [
    {"type": "text", "text": "3 sales"},
    {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"},
]
#: What the model is handed for `PIECES`, less the `id` LangChain gives every block.
BLOCKS = [
    {"type": "text", "text": "3 sales"},
    {"type": "image", "base64": "iVBORw0KGgo=", "mime_type": "image/png"},
]
DATA = {"total": 3, "regions": ["north"]}

#: One tool file per way a tool is written, since each is converted by its own path: a
#: function's body is wrapped, a coroutine's is awaited, and a subclass is run through
#: its own `_run`.
WRITTEN = {
    "a function": '''
from kingfisher import ToolResult


def answers(x: str) -> ToolResult:
    """Return sales. Use never; this is a fixture."""
    return ToolResult(content={pieces!r}, structured_content={data!r})


TOOLS = [answers]
''',
    "a coroutine": '''
from kingfisher import ToolResult


async def answers(x: str) -> ToolResult:
    """Return sales. Use never; this is a fixture."""
    return ToolResult(content={pieces!r}, structured_content={data!r})


TOOLS = [answers]
''',
    "a BaseTool subclass": '''
from langchain_core.tools import BaseTool

from kingfisher import ToolResult


class Answers(BaseTool):
    name: str = "answers"
    description: str = "Return sales. Use never; this is a fixture."

    def _run(self, x: str) -> ToolResult:
        return ToolResult(content={pieces!r}, structured_content={data!r})


TOOLS = [Answers()]
''',
}

PAIRED = '''
from langchain_core.tools import tool

from kingfisher import ToolResult


@tool(response_format="content_and_artifact")
def answers(x: str):
    """Return both. Use never; this is a fixture."""
    return {returned}


TOOLS = [answers]
'''


def _without_ids(content: Any) -> Any:
    if isinstance(content, str):
        return content
    return [{k: v for k, v in block.items() if k != "id"} for block in content]


def _results(cfg, session_dir, body: str, way: str = "async") -> list[ToolMessage]:
    """Install a tool with that body, have a model call it once, in an awaited turn unless
    `way` says otherwise, and return every tool result the turn produced."""
    tools_dir(cfg).mkdir(parents=True, exist_ok=True)
    (tools_dir(cfg) / "answers.py").write_text(body, encoding="utf-8")

    graph = build_agent(
        cfg,
        backend=backend_at(cfg, session_dir),
        model=FakeToolCallingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "answers", "args": {"x": "q"}, "id": "c1"}],
                ),
                AIMessage(content="done"),
            ]
        ),
    ).graph
    asked = {"messages": [{"role": "user", "content": "go"}]}
    config: Any = {"recursion_limit": 8}
    if way == "sync":
        out = graph.invoke(asked, config=config)
    else:
        out = asyncio.run(graph.ainvoke(asked, config=config))
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.parametrize(
    ("written", "way"),
    # Not a coroutine in a sync turn, which langchain cannot run at all.
    [(w, way) for w in sorted(WRITTEN) for way in ("sync", "async") if w != "a coroutine"]
    + [("a coroutine", "async")],
)
def test_a_tool_result_reaches_the_model_as_its_pieces(cfg, session_dir, written, way):
    """A `ToolResult` from an offered tool reaching the model as its `repr`, because
    langchain makes any value it does not know one string before a middleware sees it,
    with its data lost.
    """
    body = WRITTEN[written].format(pieces=PIECES, data=DATA)

    results = _results(cfg, session_dir, body, way)

    assert [_without_ids(m.content) for m in results] == [BLOCKS]
    assert [m.artifact for m in results] == [DATA]
    assert [m.status for m in results] == ["success"]


@pytest.mark.parametrize(
    ("returned", "content", "artifact"),
    [
        ('"counted", {"read": 1}', "counted", {"read": 1}),
        (
            'ToolResult(content="from the result", structured_content={"won": True})',
            "from the result",
            {"won": True},
        ),
    ],
    ids=["the pair", "a ToolResult over the pair"],
)
def test_a_declared_pair_is_kept_and_a_tool_result_wins_over_it(
    cfg, session_dir, returned, content, artifact
):
    """A tool declaring `content_and_artifact` losing its own artifact once every offered
    tool is run as one answering in pairs, or its `ToolResult` refused as no two-tuple."""
    results = _results(cfg, session_dir, PAIRED.format(returned=returned))

    assert [(m.content, m.artifact, m.status) for m in results] == [
        (content, artifact, "success")
    ]


@pytest.mark.parametrize(
    ("data", "said"),
    [
        ('{"seen": {1, 2}}', "cannot be written as JSON"),
        ('{"ratio": float("nan")}', "cannot be written as JSON"),
        ('["north", "south"]', "must be a dict or None"),
    ],
    ids=["a set inside", "NaN", "a list"],
)
def test_data_json_cannot_write_fails_the_call(cfg, session_dir, data, said):
    """A tool whose data cannot be kept running as though it could, so the typo is found
    only when someone looks for the data, rather than on the tool's first run."""
    body = PAIRED.replace('@tool(response_format="content_and_artifact")', "@tool").format(
        returned=f'ToolResult(content="ok", structured_content={data})'
    )

    results = _results(cfg, session_dir, body)

    assert [m.status for m in results] == ["error"]
    assert said in str(results[0].content)


@pytest.fixture
def paths(cfg):
    return paths_in(cfg, ensure_session_layout(cfg.workspace / "sessions" / "s", DEFAULT_LAYOUT))


def test_a_tool_result_survives_the_guards_a_compiled_subagent_and_eval_meet(paths, way):
    """A `ToolResult` from a tool a compiled subagent or `eval` holds arriving as its
    `repr`, since no middleware of kingfisher's runs there to convert it."""

    @tool
    def answers(x: str) -> ToolResult:
        """Return sales."""
        return ToolResult(content=PIECES, structured_content=DATA)

    wrapped = guarded_tools([answers], paths)[0]
    call = {"type": "tool_call", "id": "c1", "name": "answers", "args": {"x": "q"}}
    answer = wrapped.invoke(call) if way == "sync" else asyncio.run(wrapped.ainvoke(call))

    assert (_without_ids(answer.content), answer.artifact) == (BLOCKS, DATA)


def test_the_return_annotation_is_still_shown_to_eval(paths):
    """`eval`'s programs told a tool returns `unknown`, because the wrapper it is handed
    stopped showing the inner function's return annotation."""
    from langchain_quickjs._prompt import _render_return_type

    @tool
    def counts(x: str) -> dict[str, int]:
        """Count them."""
        return {x: 1}

    shown = _render_return_type(guarded_tools([counts], paths)[0])

    assert shown == _render_return_type(counts)
    assert shown != "unknown"
