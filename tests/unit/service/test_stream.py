"""`stream`: the events a turn yields, in order, ending in its result."""

from __future__ import annotations

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from kingfisher.core.request import Request
from kingfisher.core.run import stream
from kingfisher.plugins import LocalSessions
from tests.conftest import start
from tests.unit.stand_ins import StubAgent, anthropic_chunk, thinking


def _agent_with_a_tool_call() -> StubAgent:
    return StubAgent(
        "42",
        updates=[
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {"name": "execute", "args": {"command": "echo hi"}, "id": "c1"}
                            ],
                            usage_metadata={
                                "input_tokens": 100,
                                "output_tokens": 5,
                                "total_tokens": 105,
                                "input_token_details": {"cache_read": 80},
                            },
                        )
                    ]
                }
            },
            {"tools": {"messages": [ToolMessage(content="hi", name="execute", tool_call_id="c1")]}},
        ],
    )


def _events(cfg, agent):
    start(cfg, "s")
    return list(
        stream(
            Request("t", session_id="s"),
            cfg=cfg,
            graph=agent,
            sessions=LocalSessions(),
        )
    )


def test_stream_yields_progress_then_a_terminal_result(cfg):
    """The stream would not open with `run_start`, would drop the model call or tool
    result in between, or would carry the turn's result on an event other than its
    closing `finished`."""
    events = _events(cfg, _agent_with_a_tool_call())
    kinds = [e.kind for e in events]

    assert kinds[0] == "run_start"
    assert "model_call" in kinds
    assert "tool_result" in kinds
    assert kinds[-1] == "finished"
    # Only the terminal event carries the result.
    assert sum(e.result is not None for e in events) == 1


def test_stream_surfaces_tool_names_and_cache_usage(cfg):
    """A model call's event would not name the tools called or its `cache_read`, nor a
    tool result's its tool and text, leaving a caller unable to tell what ran or whether
    the cache was hit."""
    events = _events(cfg, _agent_with_a_tool_call())

    (call,) = [e for e in events if e.kind == "model_call"]
    assert call.tools == ("execute",)
    assert call.usage["cache_read"] == 80

    (tool,) = [e for e in events if e.kind == "tool_result"]
    assert tool.tool == "execute"
    assert tool.text == "hi"


def _agent_with_content_blocks() -> StubAgent:
    """What the Responses API returns: content as a list of blocks."""
    return StubAgent(
        "42",
        updates=[
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content=[
                                {"type": "reasoning", "summary": []},
                                {"type": "text", "text": "The answer is 42."},
                            ]
                        )
                    ]
                }
            },
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=[{"type": "text", "text": "hi"}],
                            name="execute",
                            tool_call_id="c1",
                        )
                    ]
                }
            },
        ],
    )


def test_content_blocks_are_read_as_text_not_repr(cfg):
    """`str(content)` on a block list renders its Python repr into the answer."""
    tool_result = next(
        e for e in _events(cfg, _agent_with_content_blocks()) if e.kind == "tool_result"
    )

    assert tool_result.text == "hi"
    assert "'type':" not in tool_result.text


def test_a_message_that_is_only_a_state_shuffle_emits_nothing(cfg):
    """No tools, no text, no usage: nobody took a turn, so there is nothing to say."""
    message = AIMessage(content=[{"type": "reasoning", "summary": []}])
    agent = StubAgent("42", updates=[{"agent": {"messages": [message]}}])

    assert not [e for e in _events(cfg, agent) if e.kind == "model_call"]


def test_a_turn_that_only_spoke_is_still_a_model_call(cfg):
    """`message` is collapsed: a completed turn is a completed turn."""
    agent = StubAgent(
        "ok", updates=[{"agent": {"messages": [AIMessage(content="thinking out loud")]}}]
    )
    events = _events(cfg, agent)

    assert "message" not in [e.kind for e in events]
    (call,) = [e for e in events if e.kind == "model_call"]
    assert call.tools == ()
    assert call.args == ()
    assert "thinking out loud" not in str(call)


def test_a_tool_call_carries_its_arguments(cfg):
    """The run log has recorded these all along; the terminal never showed them."""
    (call,) = [e for e in _events(cfg, _agent_with_a_tool_call()) if e.kind == "model_call"]

    assert call.tools == ("execute",)
    assert call.args == ({"command": "echo hi"},)
    assert len(call.args) == len(call.tools)
    assert "execute(command=echo hi)" in str(call)


def _two_calls_to_one_tool(*calls: dict) -> StubAgent:
    """One reply calling `sql_query` twice, its results answering in the other order."""
    answers = [
        ToolMessage(content=text, name="sql_query", tool_call_id=at)
        for text, at in (("B", "c2"), ("A", "c1"))
    ]
    return StubAgent(
        "ok",
        updates=[
            {"agent": {"messages": [AIMessage(content="", tool_calls=list(calls))]}},
            *({"tools": {"messages": [answer]}} for answer in answers),
        ],
    )


def test_a_call_and_its_result_carry_the_calls_id(cfg):
    """Two calls to one tool in one reply, and their two results, were told apart by
    nothing a caller could read."""
    agent = _two_calls_to_one_tool(
        {"name": "sql_query", "args": {"query": "a"}, "id": "c1"},
        {"name": "sql_query", "args": {"query": "b"}, "id": "c2"},
    )
    events = _events(cfg, agent)

    (call,) = [e for e in events if e.kind == "model_call"]
    assert call.calls == ("c1", "c2")
    answered = [(e.call, e.text) for e in events if e.kind == "tool_result"]
    assert answered == [("c2", "B"), ("c1", "A")]


def test_a_call_with_no_id_keeps_the_ids_in_step(cfg):
    """Dropped rather than kept as `""`, every id after a missing one would be read as
    the id of the call before it."""
    agent = _two_calls_to_one_tool(
        {"name": "sql_query", "args": {"query": "a"}, "id": None},
        {"name": "sql_query", "args": {"query": "b"}, "id": "c2"},
    )

    (call,) = [e for e in _events(cfg, agent) if e.kind == "model_call"]

    assert call.calls == ("", "c2")


def test_a_calls_id_stays_off_its_line(cfg):
    """A provider's id is noise to a reader; it is on the event for code to match on."""
    events = _events(cfg, _agent_with_a_tool_call())

    printed = [str(e) for e in events if e.kind in ("model_call", "tool_result")]

    assert len(printed) == 2
    assert not [line for line in printed if "c1" in line]


def test_a_large_tool_argument_cannot_flood_the_line(cfg):
    """`write_file` takes an entire file as one of its arguments."""
    agent = StubAgent(
        "ok",
        updates=[
            {
                "agent": {
                    "messages": [
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "write_file",
                                    "args": {"file_path": "/inputs/x", "content": "x" * 5000},
                                    "id": "c1",
                                }
                            ],
                        )
                    ]
                }
            }
        ],
    )
    (call,) = [e for e in _events(cfg, agent) if e.kind == "model_call"]

    assert "/inputs/x" in str(call)  # the argument you needed is there
    assert len(str(call)) < 300  # the one you did not is bounded
    assert "…" in str(call)


def test_tools_and_arguments_cannot_be_constructed_out_of_step():
    """Two parallel tuples are only safe if nothing can make them disagree."""
    import pytest as _pytest

    from kingfisher.core.result import RunEvent

    with _pytest.raises(ValueError, match="parallel"):
        RunEvent(kind="model_call", tools=("a", "b"), args=({},))
    with _pytest.raises(ValueError, match="calls"):
        RunEvent(kind="model_call", tools=("a", "b"), calls=("c1",))


def test_events_render_as_readable_lines(cfg):
    """`for e in stream(...): print(e)` should be useful with no formatting code."""
    rendered = [str(e) for e in _events(cfg, _agent_with_a_tool_call())]
    assert any("execute" in line for line in rendered)
    assert any("cached=80" in line for line in rendered)


def test_prose_arrives_as_token_fragments(cfg):
    """Chunks split mid-word; reassembly is the renderer's job, not the domain's."""
    agent = StubAgent(
        "42",
        tokens=[
            (AIMessageChunk(content="7 to"), {"langgraph_node": "model"}),
            (AIMessageChunk(content=" seven.txt"), {"langgraph_node": "model"}),
        ],
    )
    tokens = [e for e in _events(cfg, agent) if e.kind == "token"]

    assert [t.text for t in tokens] == ["7 to", " seven.txt"]


def test_a_token_renders_as_its_bare_text(cfg):
    """A fragment is not a line: a tag would assert a boundary that is not there."""
    agent = StubAgent("x", tokens=[(AIMessageChunk(content="a\n\nb"), {})])
    (token,) = [e for e in _events(cfg, agent) if e.kind == "token"]

    assert str(token) == "a\n\nb"  # neither collapsed nor prefixed


def test_token_content_blocks_are_read_as_text(cfg):
    """The Responses API shape reaches this stream too."""
    chunk = AIMessageChunk(content=[{"type": "text", "text": "The answer is 42."}])
    agent = StubAgent("42", tokens=[(chunk, {})])
    (token,) = [e for e in _events(cfg, agent) if e.kind == "token"]

    assert token.text == "The answer is 42."
    assert "'type':" not in token.text


def test_tool_results_on_the_token_stream_are_not_prose(cfg):
    """They arrive here untruncated; `tool_result` already carries them, bounded."""
    agent = StubAgent(
        "ok",
        tokens=[
            (
                ToolMessage(content="x" * 5000, name="read_file", tool_call_id="c"),
                {"langgraph_node": "tools"},
            )
        ],
    )

    assert not [e for e in _events(cfg, agent) if e.kind == "token"]


def test_a_usage_only_chunk_produces_no_token(cfg):
    """The last chunk of a turn carries the usage and no text."""
    agent = StubAgent("ok", tokens=[(AIMessageChunk(content=""), {"langgraph_node": "model"})])

    assert not [e for e in _events(cfg, agent) if e.kind == "token"]


def test_the_summarizer_is_not_streamed_as_the_answer(cfg):
    """The summarizer's model call runs inside the model node, so its summary streamed as reply."""
    agent = StubAgent(
        "42",
        tokens=[
            (
                AIMessageChunk(content="Here is a summary of the conversation"),
                {"langgraph_node": "model", "lc_source": "summarization"},
            ),
            # The answer's chunk beside it: dropping every token would pass without it.
            (AIMessageChunk(content="42"), {"langgraph_node": "model"}),
        ],
    )
    tokens = [e for e in _events(cfg, agent) if e.kind == "token"]

    assert [t.text for t in tokens] == ["42"]


def _said(events):
    return [(e.kind, e.text) for e in events if e.kind in ("reasoning", "token")]


def test_a_models_thinking_streams_as_reasoning(cfg):
    """A thinking piece's `.text` is `""`, so thinking was never streamed, and as a `token`
    it would have been spliced into the answer."""
    agent = StubAgent(
        "6",
        tokens=[
            (anthropic_chunk(thinking("Count the r's.")), {"langgraph_node": "model"}),
            (anthropic_chunk({"type": "text", "text": "6", "index": 1}), {}),
        ],
    )

    assert _said(_events(cfg, agent)) == [("reasoning", "Count the r's."), ("token", "6")]


def test_a_chunk_holding_thinking_and_text_streams_both_in_order(cfg):
    """A chunk holding both streamed only its text."""
    chunk = anthropic_chunk(thinking("Six, then."), {"type": "text", "text": "6", "index": 1})
    agent = StubAgent("6", tokens=[(chunk, {})])

    assert _said(_events(cfg, agent)) == [("reasoning", "Six, then."), ("token", "6")]


def test_thinking_with_no_text_makes_no_event(cfg):
    """A signature or a redacted piece would stream an empty `reasoning`, and the command a
    `[main · thinking]` tag with nothing under it, once per signature."""
    agent = StubAgent(
        "6",
        tokens=[
            (anthropic_chunk({"type": "thinking", "thinking": "", "signature": "Eq", "index": 0}),
             {}),
            (anthropic_chunk({"type": "redacted_thinking", "data": "Em", "index": 1}), {}),
            # The control: a piece with text beside them still streams.
            (anthropic_chunk(thinking("Six.")), {}),
        ],
    )

    assert _said(_events(cfg, agent)) == [("reasoning", "Six.")]


def test_the_summarisers_thinking_is_not_streamed(cfg):
    """The summariser's model call runs inside the model node, so its thinking would stream
    as the agent's."""
    agent = StubAgent(
        "6",
        tokens=[
            (anthropic_chunk(thinking("What to keep.")), {"lc_source": "summarization"}),
            (anthropic_chunk(thinking("Count the r's.")), {}),
        ],
    )

    assert _said(_events(cfg, agent)) == [("reasoning", "Count the r's.")]


def test_the_adapter_owns_the_stream_modes(cfg):
    """`values` and `messages` are LangGraph's words, not orchestration's."""
    from kingfisher.core.session import stream_chunks

    values = {"messages": [AIMessage(content="42")]}

    assert stream_chunks.answer_in((), "values", values) == "42"
    assert stream_chunks.answer_in((), "updates", values) is None
    assert list(
        stream_chunks.events_in(
            (), "values", values, stream_chunks.SubagentNames(), seen=stream_chunks.SeenMessages(),
            delegations=stream_chunks.Delegations(),
        )
    ) == []


def test_multiline_tool_output_renders_on_one_line(cfg):
    """Scannable progress: `text` keeps full fidelity, `__str__` collapses it."""
    agent = StubAgent(
        "ok",
        updates=[
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content="line one\nline two\n\nline three",
                            name="execute",
                            tool_call_id="c",
                        )
                    ]
                }
            }
        ],
    )
    (tool,) = [e for e in _events(cfg, agent) if e.kind == "tool_result"]

    assert "\n" in tool.text  # data preserved
    assert "\n" not in str(tool)  # display collapsed
    assert "line one line two line three" in str(tool)
