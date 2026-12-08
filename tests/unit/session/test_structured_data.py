"""The structured data a tool returns beside its text: saved beside the text's file as the
call returns, named to the model and on the row, read back by a caller, and gone with the
text.

Through real turns, so the files are the ones the recorder saved and the rows the ones
the turns wrote.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from typing import Any

import pytest
from deepagents.backends.protocol import FileUploadResponse
from langchain_core.messages import AIMessage, ToolMessage

from kingfisher import Kingfisher, Request, ResultError
from kingfisher.core.layout import HARNESS, LEDGER_FILE, OFF_PATH_RESULTS, RECORDS, TOOL_RESULTS
from kingfisher.core.result import LedgerEntry
from kingfisher.core.session.ledger import Ledger
from kingfisher.core.session.store import KeptLedger
from kingfisher.plugins import LocalSessions
from tests.conftest import EVERY_TOOL, an_agent, read_record, start, subagents_dir, tools_dir
from tests.unit.scripted import Scripted

TOOLS = '''
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool

from kingfisher import ToolResult


def sales(region: str) -> ToolResult:
    """Total sales for one region."""
    return ToolResult(
        content=f"{region}: 3 sales", structured_content={"region": region, "total": 3}
    )


@tool(response_format="content_and_artifact")
def ranked(region: str):
    """Rank the regions."""
    return "north first", ["north", "south"]


@tool(response_format="content_and_artifact")
def unwritable(region: str):
    """Return data JSON cannot write."""
    return "two seen", {"seen": {1, 2}}


@tool(response_format="content_and_artifact")
def remote(region: str):
    """Stand in for an MCP tool, its data as LangChain's adapter wraps it."""
    return "from the server", {"structured_content": {"rows": [1, 2]}, "later": "x"}


# As LangChain's MCP adapter marks every tool it converts.
remote.metadata = {"mcp": {"server": {"name": "stand-in"}}}


def captioned(region: str) -> list:
    """Return a caption and the line under it, as two text blocks."""
    return [
        {"type": "text", "text": "Sales by region, Q3"},
        {"type": "text", "text": "North highest"},
    ]


def refused(region: str, call: Annotated[str, InjectedToolCallId]) -> ToolMessage:
    """Fail, with data beside the failure."""
    return ToolMessage(
        "no such region", tool_call_id=call, status="error", artifact={"region": region}
    )


TOOLS = [sales, ranked, unwritable, remote, captioned, refused]
'''

RESEARCHER = """name: researcher
description: Researches.
tools: [sales]
system_prompt: |
  You research.
"""

DATA = {"region": "north", "total": 3}
SAVED = "/records/tool_results/A-0001-sales.structured.json"


@pytest.fixture
def structured(scripted):
    """Definitions with the tools above, `researcher`, an agent that consults it, and `s`."""
    tools_dir(scripted).mkdir(parents=True, exist_ok=True)
    (tools_dir(scripted) / "probe.py").write_text(TOOLS, encoding="utf-8")
    subagents_dir(scripted).mkdir(parents=True, exist_ok=True)
    (subagents_dir(scripted) / "researcher.yaml").write_text(RESEARCHER, encoding="utf-8")
    an_agent(scripted, subagents="[researcher]", **EVERY_TOOL)
    start(scripted, "s")
    return scripted


def _call(*made: tuple[str, dict[str, Any], str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": at} for name, args, at in made],
    )


def _asking(tool: str, at: str = "c1") -> AIMessage:
    return _call((tool, {"region": "north"}, at))


def _run(cfg, *script: AIMessage, kf: Kingfisher | None = None):
    Scripted.script.extend([*script, AIMessage("done")])
    service = kf or Kingfisher(cfg, sessions=LocalSessions())
    return service.run(Request("go", agent="only", session_id="s"))


def _folder(cfg):
    return cfg.workspace / "sessions" / "s" / RECORDS / TOOL_RESULTS


def _kept(cfg) -> list[str]:
    folder = _folder(cfg)
    return sorted(one.name for one in folder.iterdir()) if folder.exists() else []


def _saved(cfg, virtual: str) -> Any:
    return json.loads((cfg.workspace / "sessions" / "s" / virtual.lstrip("/")).read_bytes())


def _handed(call_id: str, call: int = -1) -> ToolMessage:
    return next(
        one
        for one in Scripted.heard[call]
        if isinstance(one, ToolMessage) and one.tool_call_id == call_id
    )


def _session(cfg):
    session = Kingfisher(cfg, sessions=LocalSessions()).session("s")
    assert session is not None
    return session


def test_a_tools_data_is_saved_beside_its_text_and_read_in_the_same_turn(structured):
    """Saved only as the result leaves the conversation, as its text is, the data would
    be nowhere the model could read in the turn that asked for it, since the conversation
    never holds it; and shown in the conversation, it would cost every later call its
    length."""
    result = _run(
        structured,
        _asking("sales"),
        _call(("read_file", {"file_path": SAVED}, "r1")),
    )

    (entry,) = result.ledger
    assert _kept(structured) == ["A-0001-sales.structured.json"]
    assert _saved(structured, SAVED) == DATA
    held = (_folder(structured) / "A-0001-sales.structured.json").read_bytes()
    assert (entry.structured_path, entry.structured_size) == (SAVED, len(held))
    assert entry.path is None, "the text is still filed only as it leaves the conversation"
    assert _handed("c1").content == f"north: 3 sales\nstructured data: {SAVED}\n[A-0001]"
    assert '"total": 3' in str(_handed("r1").content)


def test_the_next_message_lists_the_data_file_and_a_caller_reads_it_back(structured):
    """A row that names no data file leaves the model, a turn later, nothing saying the
    data exists; a caller with no way to read it has only the text; and the text, read
    back off a conversation whose copy ends in the data's line, was kept nowhere."""
    _run(structured, _asking("sales"), _asking("captioned", "c2"))
    _run(structured)

    asked = next(one for one in reversed(Scripted.heard[-1]) if one.type == "human").text
    assert f"A-0001 sales region='north' -> 14 B  structured data: {SAVED}" in asked
    session = _session(structured)
    assert session.structured("A-0001") == DATA
    assert session.result("A-0001") == "north: 3 sales"
    with pytest.raises(ResultError, match="A-0002 has no structured data"):
        session.structured("A-0002")
    with pytest.raises(ResultError, match="no result A-0009"):
        session.structured("A-0009")


@pytest.mark.parametrize(
    ("tool", "kept"),
    [
        ("remote", {"rows": [1, 2]}),
        ("ranked", {"result": ["north", "south"]}),
    ],
    ids=["an MCP tool", "a pair's list"],
)
def test_what_is_kept_is_a_json_object_whatever_the_tool_handed_over(structured, tool, kept):
    """Kept whole, an MCP tool's data is LangChain's wrapping of it, keys the adapter adds
    included, and not what the server sent; and a list kept as it is is not the object
    every reader of `structured_content` expects."""
    (entry,) = _run(structured, _asking(tool)).ledger

    assert _saved(structured, str(entry.structured_path)) == kept
    assert _session(structured).structured(entry.id) == kept


def _warned(caplog) -> list[tuple[Any, ...]]:
    """Each warning's event, tool and call, as a deployment's sink is handed them."""
    said = [one.kingfisher for one in caplog.records if hasattr(one, "kingfisher")]
    return [(one["event"], one["tool"], one["call"]) for one in said]


def test_data_json_cannot_write_is_dropped_with_a_warning_and_the_call_succeeds(
    structured, caplog
):
    """A tool author's artifact of any Python object failed the call the model was about
    to read, which it would make again, running the tool twice."""
    with caplog.at_level(logging.WARNING):
        result = _run(structured, _asking("unwritable"))

    (entry,) = result.ledger
    assert result.answer == "done"
    assert (entry.structured_path, entry.structured_size) == (None, None)
    assert _kept(structured) == []
    assert _handed("c1").content == "two seen\n[A-0001]"
    assert _warned(caplog) == [("structured_content_dropped", "unwritable", "c1")]


def test_a_failed_calls_data_is_never_saved(structured):
    """A failure's data saved beside nothing would be a file no row named, and read back
    as what the call found."""
    result = _run(structured, _asking("refused"))

    assert result.ledger == ()
    assert _kept(structured) == []


class _RefusingData(LocalSessions):
    """Kingfisher's own backends, refusing every file of structured data."""

    def open(self, cfg, session_id, /, *, catalogue=None):
        opened = super().open(cfg, session_id, catalogue=catalogue)
        upload = opened.upload_files

        def refused(files):
            return [
                FileUploadResponse(path=path, error="permission_denied")
                if path.endswith(".structured.json")
                else upload([(path, held)])[0]
                for path, held in files
            ]

        opened.upload_files = refused
        return opened


def test_data_the_backend_refused_is_named_nowhere(structured, caplog):
    """A row or a last line naming data the backend never kept sends the model and the
    caller to a file that is not there, and the call must not fail over it."""
    with caplog.at_level(logging.WARNING):
        kf = Kingfisher(structured, sessions=_RefusingData())
        result = _run(structured, _asking("sales"), kf=kf)

    (entry,) = result.ledger
    assert entry.structured_path is None
    assert entry.structured_size is not None, "the row still says the tool returned data"
    assert _handed("c1").content == "north: 3 sales\n[A-0001]"
    assert _warned(caplog) == [("structured_content_not_kept", "sales", "c1")]
    with pytest.raises(ResultError, match="backend refused"):
        _session(structured).structured("A-0001")


def test_a_subagents_tool_keeps_its_data_too(structured):
    """A subagent from an agent file runs the same recorder, and its offered tools are its
    own: told only the agent's, it would keep none of its tools' data."""
    result = _run(
        structured,
        _call(("task", {"description": "dig", "subagent_type": "researcher"}, "t1")),
        _asking("sales", "c1"),
        AIMessage("north sells"),
    )

    (data,) = [entry for entry in result.ledger if entry.tool == "sales"]
    assert (data.role, data.run) == ("working", "t1")
    assert _saved(structured, str(data.structured_path)) == DATA


def test_text_pieces_are_saved_a_line_each(structured):
    """LangChain's `.text` runs text blocks together, so a caption and the line under it
    were saved as `Sales by region, Q3North highest`; and the conversation the next turn
    replays joins them so too, so the text has to be filed before it is lost."""
    _run(structured, _asking("captioned"))
    _run(structured)

    assert _session(structured).result("A-0001") == "Sales by region, Q3\nNorth highest"


def _rounds(cfg, rounds: int):
    return replace(cfg, keep_results_rounds=rounds)


def test_the_data_expires_with_its_text(structured):
    """Kept past its text's rounds, a session's data files grow without bound, since no
    row would let the sweep take one."""
    cfg = _rounds(structured, 1)
    _run(cfg, _asking("sales"))
    assert _kept(cfg) == ["A-0001-sales.structured.json"]

    second = _run(cfg)

    assert _kept(cfg) == []
    rows = [json.loads(line) for line in read_record(
        cfg.workspace / "sessions" / "s" / HARNESS / LEDGER_FILE
    ).splitlines()]
    (row,) = [one for one in rows if "id" in one]
    assert (row["structured_path"], row["expired_in"]) == (None, second.turn_id)
    with pytest.raises(ResultError, match="expired"):
        _session(cfg).structured("A-0001")


def test_data_whose_text_the_backend_refused_still_expires():
    """A row whose text was never kept was passed over by expiry, so its data, which was
    kept, stayed for good."""
    entry = LedgerEntry(
        id="A-0001", turn="t1", call="c1", run=None, role="main", tool="sales", args="",
        access=None, size=14, path=None, summary="sales", unkept=True,
        structured_path=SAVED, structured_size=40,
    )
    kept = KeptLedger(lines=(json.dumps(asdict(entry)),), exchanges=((entry,),))

    (row,) = (json.loads(line) for line in Ledger("t2", kept, keep_rounds=1).earlier.lines)

    assert (row["structured_path"], row["expired_in"]) == (None, "t2")


def test_the_sweep_keeps_a_data_file_a_row_names(structured):
    """The sweep removes every result file no row names, and a row naming only its text
    would lose the data at the end of the turn that saved it, or of the next."""
    _run(structured, _asking("sales"))
    assert _kept(structured) == ["A-0001-sales.structured.json"]

    _run(structured)

    assert _kept(structured) == ["A-0001-sales.structured.json"]


def test_a_rewind_moves_the_data_with_its_text(structured):
    """Left in the results folder, a turn a rewind abandoned kept its data one `glob`
    away from the agent, while its text was hidden."""
    kf = Kingfisher(structured, sessions=LocalSessions())
    first = _run(structured, _asking("sales"), kf=kf)
    _run(structured, _asking("sales", "c2"), kf=kf)

    kf.session("s").rewind(first.turn_id)

    hidden = structured.workspace / "sessions" / "s" / HARNESS / OFF_PATH_RESULTS
    assert _kept(structured) == ["A-0001-sales.structured.json"]
    assert sorted(one.name for one in hidden.iterdir()) == ["A-0002-sales.structured.json"]
    assert _session(structured).structured("A-0002") == DATA
