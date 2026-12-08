"""Every tool result a graph kingfisher built hands the model, recorded as it arrives."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from deepagents.middleware.filesystem import NUM_CHARS_PER_TOKEN
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from kingfisher.core.access import Audience, jointly, listed, stated, unlisted
from kingfisher.core.agent.prompting import FILE_TOOLS, WRITE_TODOS
from kingfisher.core.agent.tool_results import structured_part
from kingfisher.core.definitions.subagents import INTERPRETER_TOOL, TASK_TOOL
from kingfisher.core.logged import warn
from kingfisher.core.result import MAIN, WORKING, LedgerEntry, Listed

from .result_rows import (
    arguments,
    data_line,
    filed_at,
    stamp,
    structured_at,
    summary,
    text_of,
    unfiled,
)
from .results import answer_in, answered

if TYPE_CHECKING:
    from kingfisher.core.session.ledger import Filing, Ledger

#: The calls that start a run: `eval` as well as `task`, since a program can start a
#: subagent, whose results would otherwise read as calls the agent made itself.
RUNS = frozenset({TASK_TOOL, INTERPRETER_TOOL})

#: The agent's `task` or `eval` call a subagent runs inside, or `None` in the agent the
#: caller asked. Set around that call and read by every recorder inside it, on langgraph's
#: threads too.
RUN: ContextVar[str | None] = ContextVar("kingfisher_ledger_run", default=None)

#: Where a tool no recorder sees says it ran: set beside `RUN` by the recorder that named
#: the run, so a call from code or inside a compiled subagent widens nothing but its answer.
_RAN: ContextVar[Callable[[str], None] | None] = ContextVar("kingfisher_ledger_ran", default=None)


def ran(tool: str) -> None:
    """Count `tool` as read by the run it runs under, which no row will say."""
    if (note := _RAN.get()) is not None:
        note(tool)


#: The structured data of the calls under the innermost `eval` or `task` call a recorder
#: saw, in the order they returned: a program's, or a compiled subagent's, none of which
#: has a row to name a file of its own. Set around every such call, not only the one that
#: names the run, so an inner program's data goes on its own row.
_KEPT: ContextVar[list[dict[str, Any]] | None] = ContextVar("kingfisher_run_data", default=None)


def keep(tool: str, args: Mapping[str, Any], data: dict[str, Any]) -> None:
    """Keep the data `tool` returned, called with `args`, for the call it runs under."""
    if (kept := _KEPT.get()) is not None:
        # Through JSON now, so a value parsing made of an argument cannot fail the save.
        written = json.loads(json.dumps(dict(args), ensure_ascii=False, default=str))
        kept.append({"tool": tool, "args": written, "structured_content": data})


#: The id the tool call running here will be recorded under, taken before it runs, or
#: `None` where it will not be. Set around every call a recorder sees, unrecorded ones
#: too, so a subagent's file tool is not read as the `task` call it runs inside.
RESULT_ID: ContextVar[str | None] = ContextVar("kingfisher_result_id", default=None)


def result_id() -> str | None:
    """What `RESULT_ID` holds here: the `result_id` a middleware may want."""
    return RESULT_ID.get()


#: What a row would bury the rest of the ledger to say: the file tools, whose reads and
#: writes are a file already, and `write_todos`, one list the conversation carries. Not
#: `execute`: what a command did is what a later turn wants to read back.
UNRECORDED = frozenset({*FILE_TOOLS, WRITE_TODOS})

#: Above how many characters a result is shown as a preview rather than whole: the length
#: deepagents' `FilesystemMiddleware` offloads at, its offloading turned off in
#: `standing_middleware`, so a result is cut where deepagents would have cut it.
#: Characters, not the UTF-8 bytes a row's `size` counts -- bytes exceed characters for
#: anything but ASCII, and previewing on them would cut a result deepagents leaves whole.
PREVIEW_ABOVE = NUM_CHARS_PER_TOKEN * 20_000

#: How much of a previewed result the model is shown, split between its head and its tail.
#: Enough to judge the shape of an answer and read its end, at a twentieth of the length
#: that triggered the preview; the whole of it is one `read_file` away, and the last line
#: says where.
PREVIEW_CHARS = 4_000

#: Said where lines were left out, in deepagents' own words: a reader who has seen one
#: before should not have to learn a second spelling.
OMITTED = "... [{lines} lines truncated] ..."

#: Said where part of one line was left out, so a cut line is not read as all of it.
CUT = "... [{chars} characters truncated] ..."

#: A preview's last line where the backend would not keep the whole: the call is the way
#: back to the rest. Not `full result: ...`, from which a reader takes the path.
NOT_KEPT = "full result not kept; call {tool} again for less"


@dataclass(frozen=True)
class Audiences:
    """Who one definition offers each of its tools to: whoever opens it, held to the
    tool's own lock."""

    #: The definition's own audience, its datazone included.
    default: Audience
    #: Each tool's own audience by the name a call dispatches on, where it states one.
    #: Without it a result is stamped wider than the tool admits.
    own: Mapping[str, Audience] = field(default_factory=dict)

    @classmethod
    def of(
        cls, definition: object | None, *, own: Mapping[str, Audience] | None = None
    ) -> Audiences:
        return cls(default=stated(definition).audience, own=own or {})

    def offered(self, tool: str) -> Audience:
        if (own := self.own.get(tool)) is None:
            return self.default
        return jointly((self.default, own))


@contextmanager
def _running(
    call: Mapping[str, Any], note: Callable[[str, str], None]
) -> Iterator[str | None]:
    """Name the run a top-level `task` or `eval` call starts, for as long as it runs,
    and have `note` told each tool that runs under it unseen. Yields the run, or `None`
    where this call starts none.

    Only where none is named yet: everything inside a subagent, a nested helper's
    calls included, belongs to the run of the call that started it.
    """
    if call.get("name") not in RUNS or RUN.get() is not None:
        yield None
        return
    run = call.get("id") or ""
    token = RUN.set(run)
    noted = _RAN.set(lambda tool: note(run, tool))
    try:
        yield run
    finally:
        _RAN.reset(noted)
        RUN.reset(token)


@contextmanager
def _keeping(call: Mapping[str, Any]) -> Iterator[list[dict[str, Any]]]:
    """A list of its own for the data of what a `task` or `eval` call runs; any other
    call's is never read."""
    if call.get("name") not in RUNS:
        yield []
        return
    kept: list[dict[str, Any]] = []
    token = _KEPT.set(kept)
    try:
        yield kept
    finally:
        _KEPT.reset(token)


@contextmanager
def _numbered(number: str | None) -> Iterator[None]:
    token = RESULT_ID.set(number)
    try:
        yield
    finally:
        RESULT_ID.reset(token)


def made_together(call: Mapping[str, Any], state: Any) -> tuple[str, list[str]]:
    """The reply `call` was written in, and its recorded calls in the order the model
    wrote them.

    What `Ledger.reserve` numbers a batch by. Read off the conversation rather than
    counted as the calls arrive, which is a race: `findings.md` has `ToolNode` running a
    message's calls at once. Asked only of a call that takes a number, so it is one of
    these; a call the conversation does not hold is a batch of its own.
    """
    wanted = str(call.get("id") or "")
    for message in reversed(list(state.get("messages") or ())):
        together = getattr(message, "tool_calls", None) or ()
        if wanted not in {str(one.get("id") or "") for one in together}:
            continue
        # A tool that is never recorded takes no number, so counting it would leave a
        # gap no row names and number every call after it one too high.
        return str(getattr(message, "id", None) or ""), [
            str(one.get("id") or "")
            for one in together
            if str(one.get("name") or "") not in UNRECORDED
        ]
    return "", [wanted]


class RecorderMiddleware(AgentMiddleware):
    """Record each successful tool result and end what the model is handed with its id.

    A result is filed only where the conversation will not hold it whole: at once where
    it is too long to show or its text pieces would be run together, and when its run
    ends for a subagent's, whose conversation goes then. The rest are filed as they leave
    the conversation, by clearing or at the turn's end. Structured data, which the
    conversation never holds, is saved at once.

    Ahead of the guards in what `standing_middleware` returns, `GuardedCallsMiddleware` among
    them, so it records the arguments the model wrote rather than the host paths they
    become. Seeing what a deployment's middleware left does not depend on it: those go
    inside every standing one.
    """

    def __init__(
        self,
        ledger: Ledger,
        backend: Any,
        audiences: Audiences | None,
        tool_results_route: str,
    ) -> None:
        super().__init__()
        self._ledger = ledger
        #: The turn's backend itself: the file tools' rules deny the folder this writes.
        self._backend = backend
        #: `None` where no definition carries a lock.
        self._audiences = audiences
        #: Where a result is written: this layout's `/records/tool_results/`, which the
        #: backend reaches through the records' route.
        self._tool_results_route = tool_results_route
        #: The graph's offered tools, the only ones whose structured data is kept:
        #: deepagents' `execute` carries its exit code as an artifact on every command.
        #: Set by `standing_middleware`, where the graph's tools are known.
        self.offered: frozenset[str] = frozenset()

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        number = self._reserved(request)
        with (
            _running(request.tool_call, self._ran) as run,
            _numbered(number),
            _keeping(request.tool_call) as kept,
        ):
            try:
                result = handler(request)
            finally:
                # However the run ended: a cancelled or failed one's results are as gone.
                if run is not None and (wanted := self._ledger.held(run)):
                    self._ledger.filed(wanted, self._uploaded(wanted), lose=True)
        answer = answer_in(result, request.tool_call.get("id"))
        if (
            number is None
            or answer is None
            or (made := self._recorded(request, answer, number, kept)) is None
        ):
            return result
        entry, wanted, text = made
        if wanted:
            entry = self._unkept(entry, wanted, self._uploaded(wanted))
        ran = () if run is None else self._ledger.data_under(run)
        return _stamped(result, answer, entry, _shown(answer, entry, text), ran)

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        number = self._reserved(request)
        with (
            _running(request.tool_call, self._ran) as run,
            _numbered(number),
            _keeping(request.tool_call) as kept,
        ):
            try:
                result = await handler(request)
            finally:
                if run is not None and (wanted := self._ledger.held(run)):
                    self._ledger.filed(wanted, await self._auploaded(wanted), lose=True)
        answer = answer_in(result, request.tool_call.get("id"))
        if (
            number is None
            or answer is None
            or (made := self._recorded(request, answer, number, kept)) is None
        ):
            return result
        entry, wanted, text = made
        if wanted:
            entry = self._unkept(entry, wanted, await self._auploaded(wanted))
        ran = () if run is None else self._ledger.data_under(run)
        return _stamped(result, answer, entry, _shown(answer, entry, text), ran)

    def _uploaded(self, wanted: Sequence[Filing]) -> Any:
        """What the backend answered a save of `wanted`, or what it raised."""
        try:
            return self._backend.upload_files([(path, content) for _, path, content in wanted])
        except Exception as exc:  # noqa: BLE001 -- a save must never fail the call
            return exc

    async def _auploaded(self, wanted: Sequence[Filing]) -> Any:
        try:
            return await self._backend.aupload_files(
                [(path, content) for _, path, content in wanted]
            )
        except Exception as exc:  # noqa: BLE001 -- a save must never fail the call
            return exc

    def _reserved(self, request: Any) -> str | None:
        """The id this call's result will have if it is recorded, or `None` for a tool
        that never is.

        Taken before the call runs, so a middleware inside this one can name what it
        writes after the result; a call that then fails leaves its number unused.
        """
        call = request.tool_call
        if str(call.get("name") or "") in UNRECORDED:
            return None
        message, batch = made_together(call, request.state)
        return self._ledger.reserve(str(call.get("id") or ""), batch, message=message)

    def _recorded(
        self, request: Any, answer: ToolMessage, number: str, kept: list[dict[str, Any]]
    ) -> tuple[LedgerEntry, list[Filing], str] | None:
        """The entry for one call, what to save of it now and the result as text, or
        `None` to record nothing. `kept` is the data of the calls a `task` or `eval` call
        ran that no recorder saw."""
        call = request.tool_call
        tool = str(call.get("name") or "")
        # A failed call has nothing worth finding again, and the conversation shows it.
        if answer.status == "error":
            return None
        text = text_of(answer.content)
        # The text alone: an attachment the result carried is said in the summary instead.
        content = text.encode("utf-8")
        call_id = str(call.get("id") or "")
        run = RUN.get()
        args = arguments(call.get("args") or {})
        access = self._access(tool, run or call_id)
        path = filed_at(self._tool_results_route, number, tool, content)
        # Saved as the call returns, whatever the text's length, so the model can read it
        # in this turn: the conversation never holds it, to file it from later.
        data = (
            structured_part(request.tool, answer.artifact, call=answer.tool_call_id)
            if tool in self.offered
            # A program's calls, or a compiled subagent's, which no recorder saw. Under a
            # key, not bare: every data file holds an object.
            else {"calls": kept}
            if kept
            else None
        )
        held = None if data is None else _as_json(data)
        entry = LedgerEntry(
            id=number,
            turn=self._ledger.turn,
            call=call_id,
            run=run,
            role=MAIN if run is None else WORKING,
            tool=tool,
            args=args,
            access=access,
            size=len(content),
            # Named now only where it is filed now: shown as a preview, the whole of it is
            # what the preview's last line sends the model to. Filed now too where the
            # conversation, which runs text blocks together, could not file it later.
            path=path if len(text) > PREVIEW_ABOVE or text != answer.text else None,
            summary=summary(tool, args, text, answer.content_blocks),
            structured_path=None
            if held is None
            else structured_at(self._tool_results_route, number, tool),
            structured_size=None if held is None else len(held),
        )
        self._ledger.add(entry)
        if entry.path is None and run is not None:
            self._ledger.hold(entry, path, content)
        wanted: list[Filing] = []
        if entry.path is not None:
            wanted.append((entry.id, entry.path, content))
        if entry.structured_path is not None and held is not None:
            wanted.append((entry.id, entry.structured_path, held))
        return entry, wanted, text

    def _access(self, tool: str, inside: str) -> Listed | None:
        """The audience this result was produced under, as a row holds it.

        `inside` is the run a `task` or `eval` answer was produced in. That answer can
        repeat anything the run read, so it is reached by whoever reaches all of it.
        """
        if self._audiences is None:
            return None
        offered = self._audiences.offered(tool)
        if tool not in RUNS:
            return listed(offered)
        read = (unlisted(one) for one in self._ledger.access_in(inside))
        return listed(jointly((offered, *read)))

    def _ran(self, run: str, tool: str) -> None:
        if self._audiences is not None:
            self._ledger.ran(run, listed(self._audiences.offered(tool)))

    def _unkept(
        self, entry: LedgerEntry, wanted: Sequence[Filing], answers: Any
    ) -> LedgerEntry:
        """The entry with each path taken off whose file the backend would not keep.

        Reported on the row and in the log, never raised: the tool has run, and a failed
        call here is one the model may make again, running the tool twice. Handed back
        because the preview and the last line read it: built from the entry as it was,
        they would name a file that was never written.
        """
        for at, (_, path, _) in enumerate(wanted):
            if isinstance(answers, Exception):
                why = unfiled(answers)
            elif at < len(answers) and answers[at].error:
                why = unfiled(answers[at])
            else:
                continue
            data = path == entry.structured_path
            warn(
                "structured_content_not_kept" if data else "result_not_kept",
                f"the {'structured data' if data else 'result'} of {entry.tool} {entry.id} "
                f"was not kept at {path}: {why}",
                tool=entry.tool,
                call=entry.call,
                result=entry.id,
                path=path,
                reason=why,
            )
            entry = self._ledger.unkept(entry, structured=data)
        return entry


def _as_json(data: dict[str, Any]) -> bytes:
    # Indented: the model reads it with `read_file`, a range of lines at a time.
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")


def _preview(text: str, last: str) -> str:
    """A long result as its head and its tail, with `last` saying where the whole is.

    Lines rather than characters: a result cut mid-line reads as corrupt, and the head and
    tail of a table or a log are what a reader judges it by. Only a line too long to show
    at all is cut, and marked: minified JSON is one line, and whole lines alone showed the
    model nothing of it but a count.
    """
    half = PREVIEW_CHARS // 2
    lines = text.splitlines()
    head = _whole(lines, half)
    tail = _whole(lines[len(head) :][::-1], half)[::-1]
    left = lines[len(head) : len(lines) - len(tail)]
    if not left:
        return "\n".join([*head, *tail, last])
    starts = left[0][:half] if not head else ""
    ends = left[-1][-half:] if not tail else ""
    if len(left) == 1 and starts and ends:
        cut = len(left[0]) - len(starts) - len(ends)
        middle = [starts, CUT.format(chars=cut), ends] if cut > 0 else [left[0]]
    else:
        omitted = len(left) - bool(starts) - bool(ends)
        middle = [
            *([starts, CUT.format(chars=len(left[0]) - len(starts))] if starts else []),
            *([OMITTED.format(lines=omitted)] if omitted > 0 else []),
            *([CUT.format(chars=len(left[-1]) - len(ends)), ends] if ends else []),
        ]
    return "\n".join([*head, *middle, *tail, last])


def _whole(lines: list[str], room: int) -> list[str]:
    """As many of `lines`, in order, as fit in `room` characters with a newline each."""
    kept: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) > room:
            break
        kept.append(line)
        used += len(line) + 1
    return kept


def _shown(answer: ToolMessage, entry: LedgerEntry, text: str) -> Any | None:
    """The content the model is handed for this result, or `None` to hand it whole.

    The content and not a message: `answered` finds the original by identity, so a copy
    made here would not be found and the result would go back unchanged.

    A result made of blocks keeps every block that is not text -- an attachment is not
    something a preview can stand in for -- and its text becomes one preview block.
    """
    if len(text) <= PREVIEW_ABOVE:
        return None
    # Previewed though nothing was kept: a result not recorded can be any size, and handed
    # whole it can overflow the window.
    if entry.path is None:
        shown = _preview(text, NOT_KEPT.format(tool=entry.tool))
    else:
        shown = _preview(text, f"full result: {entry.path}")
    content = answer.content
    if isinstance(content, str):
        return shown
    # In place, where the first text block was: a caption before an image reads as its
    # caption, and moving the text to the end would say something the tool did not.
    def _text(one: Any) -> bool:
        return isinstance(one, dict) and one.get("type") == "text"

    at = next((n for n, one in enumerate(content) if _text(one)), len(content))
    rest = [one for n, one in enumerate(content) if not _text(one) and n > at]
    return [
        *[one for n, one in enumerate(content) if not _text(one) and n < at],
        {"type": "text", "text": shown},
        *rest,
    ]


def _stamped(
    result: Any,
    answer: ToolMessage,
    entry: LedgerEntry,
    shown: Any | None = None,
    ran: Sequence[str] = (),
) -> Any:
    """The result with its id as a last line, in what the model is handed, and above it
    the file its structured data is saved in, which the conversation never shows, and
    `ran`, those of the run a `task` or `eval` result answers for.

    Copied, not changed in place: a tool may hand back a message it still holds. A list of
    blocks gains one starting on a new line, because the turn log and `.text` join blocks
    with nothing between them. `shown` stands in for the content where the whole of it is
    too long to show; `answer` stays the one found by identity either way.
    """
    mark = f"{data_line(entry.structured_path, ran)}{stamp(entry.id)}"
    content = answer.content if shown is None else shown
    marked = answer.model_copy(
        update={
            "content": f"{content}{mark}"
            if isinstance(content, str)
            else [*content, {"type": "text", "text": mark}]
        }
    )
    return answered(result, answer, marked)

