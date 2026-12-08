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

from kingfisher import Capabilities, Kingfisher, Request, ResultError
from kingfisher.core.layout import HARNESS, LEDGER_FILE, OFF_PATH_RESULTS, RECORDS, TOOL_RESULTS
from kingfisher.core.request import Decision, Resume
from kingfisher.core.result import AWAITING, LedgerEntry
from kingfisher.core.session.ledger import Ledger
from kingfisher.core.session.store import KeptLedger
from kingfisher.plugins import LocalSessions, ShellSettings
from kingfisher.plugins.sessions.sandbox.confinement import EXTERNAL
from tests.conftest import EVERY_TOOL, an_agent, read_record, start, subagents_dir, tools_dir
from tests.unit.scripted import Scripted

TOOLS = '''
import threading
from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from pydantic import BaseModel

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


# Their artifacts are data for the model, which a pair's is only where its tool says so.
ranked.metadata = {"kingfisher_data": True}
unwritable.metadata = {"kingfisher_data": True}


@tool(response_format="content_and_artifact")
def exited(region: str):
    """Run a command, its exit code beside its output for the deployment's own code."""
    return "ran", {"exit_code": 0}


class Shape(BaseModel):
    rows: int


@tool(response_format="content_and_artifact")
def modelled(region: str):
    """Count the rows, handing the deployment's own code a pydantic model."""
    return "3 rows", Shape(rows=3)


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


#: Each call waits here for the one made beside it, so the two are running at once.
MET = threading.Barrier(2, timeout=10)


def met(region: str) -> ToolResult:
    """Wait for the call made beside this one, then return that region's data."""
    MET.wait()
    return ToolResult(content=f"{region} met", structured_content={"region": region})


TOOLS = [sales, ranked, unwritable, exited, modelled, remote, captioned, refused, met]
'''

RESEARCHER = """name: researcher
description: Researches.
tools: [sales]
system_prompt: |
  You research.
"""

#: A subagent its definition builds, whose calls no recorder sees.
SURVEYOR = '''SUBAGENTS = [
    {
        "name": "surveyor",
        "description": "Surveys sales, from a graph it built itself.",
        "tools": ["sales", "captioned", "met"],
        "build": lambda model, tools: _graph(model, tools),
    }
]


def _graph(model, tools):
    from langchain.agents import create_agent

    return create_agent(model, tools)
'''

DATA = {"region": "north", "total": 3}
SAVED = "/records/tool_results/A-0001-sales.structured.json"


@pytest.fixture
def structured(scripted):
    """Definitions with the tools above, `researcher`, `surveyor`, an agent that consults
    them, and `s`."""
    tools_dir(scripted).mkdir(parents=True, exist_ok=True)
    (tools_dir(scripted) / "probe.py").write_text(TOOLS, encoding="utf-8")
    subagents_dir(scripted).mkdir(parents=True, exist_ok=True)
    (subagents_dir(scripted) / "researcher.yaml").write_text(RESEARCHER, encoding="utf-8")
    (subagents_dir(scripted) / "surveyor.py").write_text(SURVEYOR, encoding="utf-8")
    an_agent(scripted, subagents="[researcher, surveyor]", **EVERY_TOOL)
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


@pytest.mark.parametrize(
    ("tool", "text"), [("exited", "ran"), ("modelled", "3 rows")], ids=["exit code", "model"]
)
def test_an_unmarked_pairs_artifact_is_left_to_the_tools_own_code(
    structured, caplog, tool, text
):
    """LangChain's artifact is for the tool's own code, and kept as data an exit code was a
    file and a line on every call, and a pydantic model a `structured_content_dropped`
    warning on every call."""
    with caplog.at_level(logging.WARNING):
        result = _run(structured, _asking(tool))

    (entry,) = result.ledger
    assert (entry.structured_path, entry.structured_size) == (None, None)
    assert _kept(structured) == []
    assert _handed("c1").content == f"{text}\n[A-0001]"
    assert _handed("c1").artifact is not None, "the artifact is still the tool's to read"
    assert not [one for one in caplog.records if hasattr(one, "kingfisher")]


def test_the_shells_exit_code_is_not_data(structured):
    """deepagents puts `execute`'s exit code on a `ToolMessage` it writes itself, not as a
    pair, so a rule asking only whether a pair is marked kept it as a file a command."""
    shelled = Kingfisher(structured, sessions=LocalSessions(shell=ShellSettings(sandbox=EXTERNAL)))

    result = _run(structured, _call(("execute", {"command": "echo hi"}, "c1")), kf=shelled)

    (entry,) = result.ledger
    assert "exit_code" in _handed("c1").artifact, "the control: the shell set its artifact"
    assert (entry.structured_path, entry.structured_size) == (None, None)
    assert _kept(structured) == []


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


# -- the calls no row is written for ----------------------------------------------------

#: Granted by name: a request granting nothing leaves `tools.*` off inside `eval`.
PROGRAMMED = Capabilities(
    builtin_tools=("eval", "task"),
    tools=("sales", "ranked", "captioned", "met", "exited"),
    subagents=("surveyor",),
)


def _programmed(cfg, *script: AIMessage):
    Scripted.script.extend([*script, AIMessage("done")])
    service = Kingfisher(replace(cfg, interpreter_enabled=True), sessions=LocalSessions())
    return service.run(Request("go", agent="only", session_id="s", capabilities=PROGRAMMED))


def _program(*calls: str) -> str:
    """A program making `calls`, each a `tools.*` call's JS, one after the other."""
    return "(async () => {" + "".join(f" await {one};" for one in calls) + " return 'ok'; })()"


def _eval(at: str, *calls: str) -> tuple[str, dict[str, Any], str]:
    return ("eval", {"code": _program(*calls)}, at)


def _survey(at: str) -> tuple[str, dict[str, Any], str]:
    return ("task", {"description": "survey", "subagent_type": "surveyor"}, at)


def _ran(tool: str, region: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"tool": tool, "args": {"region": region}, "structured_content": data}


def test_a_programs_data_is_saved_in_one_file_its_eval_row_names(structured):
    """A program's calls get no row, so the data each returned was dropped on the bridge
    and the agent, handed only what the program printed, could read none of it."""
    saved = "/records/tool_results/A-0001-eval.structured.json"
    result = _programmed(
        structured,
        _call(
            _eval(
                "e1",
                "tools.sales({region: 'north'})",
                "tools.captioned({region: 'north'})",
                "tools.exited({region: 'north'})",
                "tools.ranked({region: 'south'})",
            )
        ),
    )

    (entry,) = result.ledger
    held = (_folder(structured) / "A-0001-eval.structured.json").read_bytes()
    assert (entry.call, entry.structured_path, entry.structured_size) == ("e1", saved, len(held))
    # An object, as every data file is, so a reader of any row's data reads one shape; the
    # calls in the order they returned, and the calls with no data, an unmarked pair among
    # them, adding nothing.
    assert json.loads(held) == {
        "calls": [
            _ran("sales", "north", DATA),
            _ran("ranked", "south", {"result": ["north", "south"]}),
        ]
    }
    assert _handed("e1").text.endswith(f"structured data: {saved}\n[A-0001]")
    assert _session(structured).structured("A-0001") == json.loads(held)


def test_a_compiled_subagents_data_is_saved_in_one_file_its_task_row_names(structured):
    """A compiled subagent's calls run through no recorder, so the data its tools
    returned went nowhere the agent that handed it the work could read."""
    result = _run(
        structured,
        _call(_survey("t1")),
        _asking("sales", "s1"),
        _call(("sales", {"region": "south"}, "s2")),
        AIMessage("surveyed"),
    )

    (entry,) = result.ledger
    assert (entry.call, entry.structured_path) == (
        "t1",
        "/records/tool_results/A-0001-task.structured.json",
    )
    assert _saved(structured, str(entry.structured_path)) == {
        "calls": [
            _ran("sales", "north", DATA),
            _ran("sales", "south", {"region": "south", "total": 3}),
        ]
    }


def test_a_program_and_a_subagent_running_at_once_keep_their_own_data(structured):
    """Kept in one list for whichever call ran last, a program's data lands in a
    subagent's file, or the other way round, and each row names what the other found.

    Driven rather than arranged: each `met` call waits for the other, so the program and
    the subagent are both running when either returns, on every run.
    """
    result = _programmed(
        structured,
        _call(_eval("e1", "tools.met({region: 'north'})"), _survey("t1")),
        _call(("met", {"region": "south"}, "m1")),
        AIMessage("surveyed"),
    )

    rows = {entry.call: entry for entry in result.ledger}
    assert set(rows) == {"e1", "t1"}, "a call failed, so nothing overlapped"
    assert _saved(structured, str(rows["e1"].structured_path)) == {
        "calls": [_ran("met", "north", {"region": "north"})]
    }
    assert _saved(structured, str(rows["t1"].structured_path)) == {
        "calls": [_ran("met", "south", {"region": "south"})]
    }


def test_no_file_is_saved_where_no_call_returned_data(structured):
    """An empty list saved for every program and every subagent: a file, a data line and a
    list entry each, for nothing to read."""
    result = _programmed(
        structured,
        _call(_eval("e1", "tools.captioned({region: 'north'})")),
        _call(_survey("t1")),
        _asking("captioned", "s1"),
        AIMessage("surveyed"),
    )

    assert [(e.call, e.structured_path, e.structured_size) for e in result.ledger] == [
        ("e1", None, None),
        ("t1", None, None),
    ]
    assert _kept(structured) == []


# -- what a subagent's run kept, named in its answer -------------------------------------

#: A subagent that calls tools itself and hands work to a helper of each kind. Not
#: `eval`: a subagent is refused it.
ANALYST = """name: analyst
description: Analyses, with helpers.
builtin_tools: [task]
tools: [sales, captioned]
subagents: [researcher, surveyor]
system_prompt: |
  You analyse.
"""

RESEARCHING = Capabilities(
    builtin_tools=("eval", "task"),
    tools=("sales", "ranked", "captioned"),
    subagents=("analyst", "researcher", "surveyor"),
)


@pytest.fixture
def delegating(structured):
    """`structured`, with `analyst` among the subagents and `eval` on."""
    (subagents_dir(structured) / "analyst.yaml").write_text(ANALYST, encoding="utf-8")
    an_agent(structured, subagents="[researcher, surveyor, analyst]", **EVERY_TOOL)
    return replace(structured, interpreter_enabled=True)


def _delegated(cfg, *script: AIMessage, kf: Kingfisher | None = None):
    Scripted.script.extend([*script, AIMessage("done")])
    service = kf or Kingfisher(cfg, sessions=LocalSessions())
    return service.run(Request("go", agent="only", session_id="s", capabilities=RESEARCHING))


def _task(subagent: str, at: str = "t1") -> AIMessage:
    return _call(("task", {"description": "dig", "subagent_type": subagent}, at))


def _at(*names: str) -> str:
    return ", ".join(f"/records/tool_results/{one}.structured.json" for one in names)


def test_a_subagents_answer_names_every_data_file_its_run_kept(delegating):
    """The agent is handed a subagent's answer alone, and the list naming its calls'
    files arrives next turn, so in the turn that delegated it could read none of them.
    A helper's files count too: a compiled one's on its `task` row, and the calls of one
    built from an agent file."""
    result = _delegated(
        delegating,
        _task("analyst"),
        _asking("sales", "a1"),
        _asking("captioned", "a2"),
        _call(_survey("a3")),
        _asking("sales", "s1"),
        AIMessage("surveyed"),
        _task("researcher", "a4"),
        _call(("sales", {"region": "east"}, "r1")),
        AIMessage("east sells"),
        AIMessage("analysed"),
    )

    rows = {entry.call: entry.id for entry in result.ledger}
    assert rows == {
        "t1": "A-0001", "a1": "A-0002", "a2": "A-0003", "a3": "A-0004", "a4": "A-0005",
        "r1": "A-0006",
    }
    named = _at("A-0002-sales", "A-0004-task", "A-0006-sales")
    assert _handed("t1").content == f"analysed\nstructured data: {named}\n[A-0001]"


def test_a_runs_data_files_are_named_in_the_order_they_were_saved():
    """Calls made together finish in any order, and the rows are kept in id order, the
    order the calls started: named by id, the files read as saved in an order they
    were not."""
    def row(number: str) -> LedgerEntry:
        return LedgerEntry(
            id=number, turn="t1", call=number, run="t0", role="working", tool="sales",
            args="", access=None, size=14, path=None, summary="sales",
            structured_path=f"{number}.structured.json", structured_size=40,
        )

    ledger = Ledger("t1", KeptLedger())
    ledger.add(row("A-0003"))
    ledger.add(row("A-0002"))

    assert ledger.data_under("t0") == ("A-0003.structured.json", "A-0002.structured.json")


def test_a_subagents_answer_names_ten_files_and_counts_the_rest(delegating):
    """A subagent looping over a tool would put a path a call in its answer, which every
    later call in the conversation pays for."""
    regions = [f"r{n:02}" for n in range(12)]
    result = _delegated(
        delegating,
        _task("researcher"),
        *[_call(("sales", {"region": one}, one)) for one in regions],
        AIMessage("all sold"),
    )

    assert len(result.ledger) == 13
    named = _at(*[f"A-{n:04}-sales" for n in range(2, 12)])
    assert _handed("t1").content == f"all sold\nstructured data: {named} and 2 more\n[A-0001]"


def test_a_subagent_whose_run_kept_no_data_adds_no_line(delegating):
    """A line naming nothing sends the agent looking for files that were never saved."""
    _delegated(delegating, _task("analyst"), _asking("captioned", "a1"), AIMessage("seen"))

    assert _handed("t1").content == "seen\n[A-0001]"


def test_a_compiled_subagents_file_is_named_once(delegating):
    """Its calls have no rows, so its one file is on its own `task` row; counted again
    among its run's files, it is named twice."""
    _delegated(delegating, _call(_survey("t1")), _asking("sales", "s1"), AIMessage("surveyed"))

    assert _handed("t1").content == f"surveyed\nstructured data: {_at('A-0001-task')}\n[A-0001]"


def test_a_data_file_the_backend_refused_is_not_named_in_the_answer(delegating):
    """Named from the row as first recorded, the answer sends the agent to a file the
    backend never kept."""
    kf = Kingfisher(delegating, sessions=_RefusingData())
    _delegated(
        delegating, _task("researcher"), _asking("sales", "r1"), AIMessage("north sells"), kf=kf
    )

    assert _handed("t1").content == "north sells\n[A-0001]"


def test_a_subagents_answer_is_read_back_whole_past_its_line(delegating):
    """Read back off a conversation whose copy ends in a line naming other ids' files, the
    answer matched its row's size nowhere: kept nowhere, and filed by neither clearing nor
    the turn's end, which read it back the same way."""
    _delegated(delegating, _task("researcher"), _asking("sales", "r1"), AIMessage("north sells"))

    assert _session(delegating).result("A-0001") == "north sells"


def test_a_programs_answer_names_its_own_file_then_its_subagents(delegating):
    """A program's own file is its data line, and a subagent the program started is a run
    the agent is told of nowhere else in the turn."""
    program = _program(
        "tools.sales({region: 'south'})",
        "task({description: 'dig', subagentType: 'researcher'})",
    )
    _delegated(
        delegating,
        _call(("eval", {"code": program}, "e1")),
        _call(("sales", {"region": "east"}, "r1")),
        AIMessage("east sells"),
    )

    named = _at("A-0001-eval", "A-0002-sales")
    assert _handed("e1").text.endswith(f"structured data: {named}\n[A-0001]")


def test_a_subagent_paused_at_a_gate_names_what_it_kept_before_the_pause(delegating):
    """A subagent stopped at a gate answers in the next turn, and its calls before the
    pause are an earlier turn's rows: counted from this turn alone, their files go
    unnamed, and the agent was never handed the list that named them."""
    an_agent(
        delegating,
        subagents="[researcher, surveyor, analyst]",
        interrupt_on="[ranked]",
        **EVERY_TOOL,
    )
    (subagents_dir(delegating) / "researcher.yaml").write_text(
        RESEARCHER.replace("[sales]", "[sales, ranked]"), encoding="utf-8"
    )
    kf = Kingfisher(delegating, sessions=LocalSessions())
    Scripted.script.extend([_task("researcher"), _asking("sales", "r1"), _asking("ranked", "r2")])
    paused = kf.run(Request("go", agent="only", session_id="s", capabilities=RESEARCHING))
    assert paused.stop_reason == AWAITING, "the subagent never stopped at the gate"

    Scripted.script.extend([AIMessage("ranked"), AIMessage("done")])
    kf.run(
        Resume(
            session_id="s",
            agent="only",
            decisions=(Decision(call_id=paused.pending[0].call_id, action="approve"),),
        )
    )

    # Run again after the pause, the `task` takes a new id.
    named = _at("A-0002-sales", "A-0004-ranked")
    assert _handed("t1").content == f"ranked\nstructured data: {named}\n[A-0003]"
