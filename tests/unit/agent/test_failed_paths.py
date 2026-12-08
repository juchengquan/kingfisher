"""What a failed call tells the model about a path.

Driven through a graph kingfisher builds and the backend a turn gets, rather than against
the middleware alone: the spellings these rules are about are the composite's and an
`OSError`'s, and a stand-in would answer with whatever this file wrote into it.
"""

from __future__ import annotations

import asyncio
import shutil
import stat
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

from kingfisher import ToolContext
from kingfisher.core.access.capabilities import Capabilities
from kingfisher.core.agent.assembly import build_agent
from kingfisher.core.agent.middlewares.builtin_tools import kept_note, stray_note
from kingfisher.core.agent.permitted_backend import PermittedBackend
from kingfisher.core.agent.prompting import stray_save, what_you_make_goes
from kingfisher.core.agent.session_paths import as_asked, where_to_write
from kingfisher.core.agent.tool_guards import guarded_tools
from kingfisher.core.definitions.tools.catalogue import LocalToolRepository
from kingfisher.core.layout import DEFAULT_LAYOUT
from kingfisher.plugins import backend_at
from tests.conftest import FakeToolCallingModel, paths_in, tools_dir

#: Every builtin these rules call, granted together so one agent can be driven once.
TOOLS = ("read_file", "write_file", "edit_file", "delete", "ls", "glob", "grep", "execute")


def _answers(cfg, session_dir, *calls: tuple[str, dict[str, Any]]) -> dict[str, str]:
    """Each call's answer by `<n>:<tool>`, from one turn of a real graph."""
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": name, "args": args, "id": f"{n}:{name}"}
                    for n, (name, args) in enumerate(calls)
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    graph = build_agent(
        cfg,
        backend=backend_at(cfg, session_dir),
        model=model,
        capabilities=Capabilities(builtin_tools=TOOLS),
    ).graph
    sent = {"messages": [{"role": "user", "content": "go"}]}
    config: Any = {"recursion_limit": 8}
    out = (
        graph.invoke(sent, config=config)
    )
    return {
        str(one.tool_call_id): str(one.content)
        for one in out["messages"]
        if isinstance(one, ToolMessage)
    }


@pytest.mark.parametrize(
    "asked",
    [
        "/inputs/nope.txt",
        "/memory/nope.md",
        "/skills/nope/SKILL.md",
        "/records/tool_results/nope.txt",
        # A route's own root, which the composite hands its backend as `/`.
        "/records",
        # The control: a path under no route, which was right all along.
        "/scratchpad/nope.txt",
    ],
)
def test_a_miss_names_the_path_that_was_asked_for(cfg, session_dir, asked):
    """The composite strips a route before calling the backend holding it, and that
    backend reports its own root -- so `/inputs/nope.txt` came back as
    `File '/nope.txt' not found`, naming a path in a different place, which a model is
    left to retry or to write. Every route, because the one that matters most is
    `/inputs`, where a caller's files are and where a miss is ordinary.
    """
    said = _answers(cfg, session_dir, ("read_file", {"file_path": asked}))

    assert f"'{asked}'" in said["0:read_file"], said["0:read_file"]


def test_a_listing_that_misses_names_the_path_that_was_asked_for(cfg, session_dir):
    """`ls` says it in its own words, so the rule cannot be a rewrite of one message."""
    said = _answers(cfg, session_dir, ("ls", {"path": "/inputs/nowhere"}))

    assert "'/inputs/nowhere'" in said["0:ls"], said["0:ls"]


def test_a_listing_of_a_route_whose_folder_is_missing_names_the_route(cfg, session_dir):
    """`ls /` names every route whether its folder exists or not, and `ls /skills` with no
    skills folder answered `Path '/': path_not_found`: MiniMax spent four calls on a path
    it could not tell was wrong. Still `path_not_found`, which `off_path_results` matches."""
    shutil.rmtree(cfg.definitions / "skills")

    said = _answers(cfg, session_dir, ("ls", {"path": "/skills"}))

    assert "Path '/skills': path_not_found" in said["0:ls"], said["0:ls"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [("ls", {}), ("glob", {"pattern": "*"}), ("grep", {"pattern": "x"})],
)
def test_a_search_given_a_host_path_is_told_the_path_to_use(cfg, session_dir, tool, args):
    """Upstream's searches route without the hook `read_file` refuses a host path in, so
    `ls` of the session's own `outputs` folder answered `path_not_found` and `glob` "No
    files found", where the same path to `read_file` was told the one to use."""
    said = _answers(cfg, session_dir, (tool, {**args, "path": f"{session_dir}/outputs"}))

    assert "is a host path" in said[f"0:{tool}"], said[f"0:{tool}"]
    assert "Use '/outputs' instead" in said[f"0:{tool}"], said[f"0:{tool}"]


def test_a_failure_does_not_hand_over_the_host_path(cfg, session_dir):
    """An `OSError` carries the path it failed on, which is the host's: a refused write
    answered with `/private/.../sessions/<id>/scratchpad/...`, the spelling the file
    tools exist not to have and `reject_host_path` refuses when a model writes one.
    """
    shut = session_dir / "scratchpad" / "shut"
    shut.mkdir(parents=True, exist_ok=True)
    shut.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        said = _answers(
            cfg,
            session_dir,
            ("write_file", {"file_path": "/scratchpad/shut/x.txt", "content": "hi"}),
        )
    finally:
        shut.chmod(stat.S_IRWXU)

    answer = said["0:write_file"]
    assert str(session_dir) not in answer, answer
    # Not merely stripped: the path it failed on is still named, as the agent wrote it.
    assert answer.count("'/scratchpad/shut/x.txt'") == 2, answer


def test_a_failure_about_a_folder_above_the_path_names_it_as_asked(cfg, session_dir):
    """A file standing where the path wants a folder fails on that parent, and the
    `OSError` handed over the host's `.../sessions/<id>/outputs/a.txt`: the asked path is
    not its tail, nor it the asked path's, so no rule rewrote it."""
    (session_dir / "outputs" / "a.txt").write_text("x", encoding="utf-8")

    said = _answers(
        cfg, session_dir, ("write_file", {"file_path": "/outputs/a.txt/b.txt", "content": "y"})
    )

    answer = said["0:write_file"]
    assert str(session_dir) not in answer, answer
    assert "'/outputs/a.txt'" in answer, answer


def test_an_edit_that_misses_names_the_string_it_was_given(cfg, session_dir):
    """deepagents quotes an `old_string` it did not find, and one that is a tail of the
    file's path was rewritten into the path: the model was told its file was not found,
    not the string it sent."""
    (session_dir / "outputs" / "conf.sh").write_text("run /bin/tool\n", encoding="utf-8")

    said = _answers(
        cfg,
        session_dir,
        (
            "edit_file",
            {"file_path": "/outputs/conf.sh", "old_string": "/conf.sh", "new_string": "z"},
        ),
    )

    assert "'/conf.sh'" in said["0:edit_file"], said["0:edit_file"]
    assert "'/outputs/conf.sh'" not in said["0:edit_file"], said["0:edit_file"]


def test_only_an_argument_naming_a_path_is_a_spelling_to_restore():
    """Every string argument was a candidate, so a quoted host path ending in another
    argument's text came back as that text: a `content` of `/b.txt` stood in for the file
    the call wrote."""
    text = "Error: [Errno 13] Permission denied: '/private/w/sessions/s/outputs/a/b.txt'"

    said = as_asked(text, {"file_path": "/outputs/a/b.txt", "content": "/b.txt"})

    assert said == "Error: [Errno 13] Permission denied: '/outputs/a/b.txt'"


def test_a_file_whose_contents_name_a_path_comes_back_whole(cfg, session_dir):
    """The reason only a failure is rewritten: a file read whole is content, and a file
    saying `/notes.txt` is not a tool talking about a path.
    """
    (session_dir / "inputs").mkdir(exist_ok=True)
    (session_dir / "inputs" / "notes.txt").write_text(
        "see '/notes.txt' for the rest\n", encoding="utf-8"
    )

    said = _answers(cfg, session_dir, ("read_file", {"file_path": "/inputs/notes.txt"}))

    assert "'/notes.txt'" in said["0:read_file"], said["0:read_file"]


def test_the_shell_keeps_its_own_spelling(cfg, session_dir):
    """The shell's paths are the host's by design, so a command's own spelling is the one
    that would work again, and the model is handed what the shell said.

    `/bin/cat`, not this interpreter: the venv sits inside `$HOME` on a macOS runner,
    which the profile denies, so a command naming `sys.executable` never ran there and
    the rule passed on a message about permissions. A program both fences allow keeps the
    case the same on every machine.
    """
    said = _answers(
        cfg, session_dir, ("execute", {"command": "/bin/cat /scratchpad/missing.py"})
    )

    assert "/scratchpad/missing.py" in said["0:execute"], said["0:execute"]
    # Unquoted, as the shell wrote it: nothing here has turned it into a tool's spelling.
    assert "'/scratchpad/missing.py'" not in said["0:execute"], said["0:execute"]


def test_a_shell_message_is_left_as_the_shell_said_it():
    """A quoted path in a command's output is a tail of the whole command line, and while
    every string argument was a candidate the rewrite put the command where the path
    belongs. A `command` names no path, so its output is left alone even where `status`
    would not keep it out, pinned where no fence can refuse it.
    """
    said = "python3: can't open file '/scratchpad/missing.py': [Errno 2]"

    assert as_asked(said, {"command": "/usr/bin/python3 /scratchpad/missing.py"}) == said


# -- the one sentence every refusal of a write closes with ---------------------


def test_the_one_sentence_says_what_each_folder_is_for():
    """Naming the two folders is not the point; choosing between them is. The wording that
    only named them is the one this replaced, and a sentence that lost the purposes again
    would pass every rule below, which look for the paths.
    """
    said = what_you_make_goes(DEFAULT_LAYOUT.outputs_route, DEFAULT_LAYOUT.scratch_route)

    assert "`/outputs/<name>` to hand it back" in said
    assert "`/scratchpad/<name>` to work on it" in said


def test_every_refusal_that_offers_somewhere_to_write_ends_with_the_one_sentence(
    cfg, session_dir
):
    """Three refusals offered it in three wordings -- a deny rule's, a fence's, and a save
    outside the session's folders -- and a model reading three wordings for one rule reads
    three rules. Each refusal's own rule compares against the function that words it, so
    one reworded in place reddens nothing: this is what notices.

    Driven over all of them rather than asserted of the helper, since the helper having
    one wording is not the claim -- the claim is that nothing says it any other way. Every
    refusal added since joins this table, which is what the fourth did.
    """
    one = what_you_make_goes(DEFAULT_LAYOUT.outputs_route, DEFAULT_LAYOUT.scratch_route)
    offered = {
        "a deny rule": where_to_write(
            "Error: permission denied for write on /inputs/x.txt", paths_in(cfg, session_dir)
        ),
        "a fence": kept_note("inputs", DEFAULT_LAYOUT),
        "a save outside the folders": stray_save("/cleaned.csv", DEFAULT_LAYOUT),
        "a fence outside the folders": stray_note("/cleaned.csv", DEFAULT_LAYOUT),
    }

    for whose, said in offered.items():
        assert said.endswith(one), f"{whose} words it its own way: {said}"


# -- a write a deny rule refused -----------------------------------------------


@pytest.mark.parametrize("scope", DEFAULT_LAYOUT.denied_scopes())
def test_a_refused_write_says_where_a_write_may_go(cfg, session_dir, scope):
    """deepagents answers a deny rule with the code and the path and nothing else, while
    kingfisher's own refusal of a path *outside* the session names what to write instead
    -- so the ordinary case, a path inside the session that is kept, was the one taught
    nothing, and a model refused there spends the next call finding out where to go.

    Every scope the layout denies, read off `denied_scopes` rather than listed here: one
    sentence covers them all, and a scope the layout gains arrives with a case instead of
    passing uncovered. `blobs` is a folder nothing makes, and the rule refuses a write
    there all the same.
    """
    asked = scope.replace("**", "new.txt")

    said = _answers(cfg, session_dir, ("write_file", {"file_path": asked, "content": "x"}))

    answer = said["0:write_file"]
    assert f"on {asked}" in answer, answer
    assert "that path is not yours to write" in answer, answer
    assert "`/outputs/<name>`" in answer, answer
    assert "`/scratchpad/<name>`" in answer, answer


def test_a_refused_delete_says_it_too(cfg, session_dir):
    """`delete` is refused in its own words -- alone of the four it names the rule that
    refused it -- so the sentence cannot be a rewrite of one tool's message.
    """
    (session_dir / "inputs").mkdir(exist_ok=True)
    (session_dir / "inputs" / "given.txt").write_text("data", encoding="utf-8")

    said = _answers(cfg, session_dir, ("delete", {"file_path": "/inputs/given.txt"}))

    answer = said["0:delete"]
    assert "matches deny rule(s)" in answer, answer
    assert "that path is not yours to write" in answer, answer
    assert (session_dir / "inputs" / "given.txt").is_file(), "the file went anyway"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        # A write that lands. Told where to write after writing there, a model reads the
        # sentence as a correction and moves the file.
        ("write_file", {"file_path": "/outputs/made.txt", "content": "x"}),
        # A read a rule refused, not a write: `/.harness` is denied both ways, and the two
        # folders a write may land in are no answer to a read.
        ("read_file", {"file_path": "/.harness/agent.yaml"}),
        # A failure that is no refusal: a path that is missing is not a path that is kept,
        # and the two want different next calls.
        ("read_file", {"file_path": "/inputs/nope.txt"}),
    ],
)
def test_nothing_but_a_refused_write_is_told_where_to_write(cfg, session_dir, tool, args):
    """The controls, one per message the rule must leave alone: a rule that appended the
    sentence to every error would pass the ones above.
    """
    said = _answers(cfg, session_dir, (tool, args))

    answer = said[f"0:{tool}"]
    assert "not yours to write" not in answer, answer


#: A tool that opens what it is given with Python's own `open`, which is handed the host
#: path by design and so fails naming one.
OPENS = '''from langchain.tools import ToolRuntime

from kingfisher import ToolContext


def opener(path: str, runtime: ToolRuntime[ToolContext]) -> str:
    """Open `path` and return it. Use never; this is a fixture."""
    with open(path) as handle:  # noqa: PTH123
        return handle.read()


TOOLS = [opener]
'''


def test_an_offered_tools_failure_names_the_path_the_model_wrote(cfg, session_dir):
    """`translated` makes a tool's `path` real on purpose, so the tool's own `OSError`
    carries the host spelling -- the one case where the leak is the common one rather
    than an edge, since every offered tool that opens a file does this.
    """
    tools_dir(cfg).mkdir(parents=True, exist_ok=True)
    (tools_dir(cfg) / "opener.py").write_text(OPENS, encoding="utf-8")
    model = FakeToolCallingModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "opener", "args": {"path": "/inputs/missing.csv"}, "id": "c1"}
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    graph = build_agent(
        cfg,
        backend=backend_at(cfg, session_dir),
        model=model,
        capabilities=Capabilities(tools=("opener",)),
    ).graph
    sent = {"messages": [{"role": "user", "content": "go"}]}
    config: Any = {"recursion_limit": 8}
    out = graph.invoke(sent, config=config)

    (answer,) = [one for one in out["messages"] if isinstance(one, ToolMessage)]
    assert str(session_dir) not in str(answer.content), answer.content
    assert "'/inputs/missing.csv'" in str(answer.content), answer.content


def test_a_carried_guard_says_it_the_same_way(cfg, session_dir, way):
    """`GuardedTool` is what answers where no middleware reaches -- a compiled subagent's
    tools and a call from `eval`'s code -- and the two must answer alike, which is what
    its own docstring claims and nothing held. Both ways: `_arun` reporting the host path
    left every test green while `_run` was held.
    """
    tools_dir(cfg).mkdir(parents=True, exist_ok=True)
    (tools_dir(cfg) / "opener.py").write_text(OPENS, encoding="utf-8")
    loaded = {one.name: one.tool for one in LocalToolRepository(tools_dir(cfg)).found}
    (wrapped,) = guarded_tools([loaded["opener"]], paths_in(cfg, session_dir))
    graph = create_agent(
        FakeToolCallingModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "opener", "args": {"path": "/inputs/missing.csv"}, "id": "c1"}
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        tools=[wrapped],
        context_schema=ToolContext,
    )

    sent = {"messages": [{"role": "user", "content": "go"}]}
    context = ToolContext(backend=PermittedBackend(backend_at(cfg, session_dir), [], cfg.layout))
    out = (
        graph.invoke(sent, context=context)
        if way == "sync"
        else asyncio.run(graph.ainvoke(sent, context=context))
    )

    (answer,) = [one for one in out["messages"] if isinstance(one, ToolMessage)]
    assert str(session_dir) not in str(answer.content), answer.content
    assert "'/inputs/missing.csv'" in str(answer.content), answer.content


def test_a_path_the_call_never_named_is_left_alone():
    """The rule rewrites a path the call is a tail of, not every path in the message: a
    failure naming something else is reporting something else.
    """
    text = "Error: File '/elsewhere/other.txt' not found"

    assert as_asked(text, {"file_path": "/inputs/nope.txt"}) == text


def test_a_folder_the_call_never_named_is_left_alone():
    """The folders above the asked path stop short of `/`, which every quoted folder
    written with its slash ends with: matched, a failure about another folder named the
    session's root."""
    text = "Error: cannot list '/elsewhere/'"

    assert as_asked(text, {"file_path": "/outputs/a.txt/b.txt"}) == text


def test_a_short_path_the_folders_end_with_is_left_alone():
    """A folder above the asked path is matched only as the tail of a longer quoted path:
    the other way, an offered tool's `'/data' is not mounted` became `'/inputs/data'`,
    because the asked `/inputs/data/x.csv` runs through a folder ending so."""
    text = "Error: '/data' is not mounted"

    assert as_asked(text, {"path": "/inputs/data/x.csv"}) == text
