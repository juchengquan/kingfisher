"""The shape of one turn: what it carries, the message it opens with and the ledger lines
in it, and the ways it can end early."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Any

from kingfisher.core.agent.middlewares.result_rows import DATA, readable_size
from kingfisher.core.agent.prompting import piece
from kingfisher.core.layout import Layout
from kingfisher.core.result import LedgerEntry, MemoryEntry, PendingDecision, RunEvent

from . import runtime
from .messages import Part
from .turnlog import TurnLog

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from kingfisher.core.agent.tool_context import ToolContext
    from kingfisher.core.config import Config

    from .conversation import ConversationRecord
    from .files import InputsChanged
    from .ledger import Ledger
    from .messages import Message
    from .model import Conversation, Turn
    from .runlog import RunLogger
    from .store import Drift, HarnessFiles, KeptLedger
    from .turnlog import Resuming


@dataclass(frozen=True)
class Prepared:
    """Everything a turn needs before the model is reached, once nothing can refuse it."""

    graph: Any
    #: The turn's message as the model is sent it once joined, each piece naming who wrote
    #: it; none for a resume.
    message: tuple[Part, ...]
    session: Conversation
    turn: Turn
    logger: RunLogger
    config: dict[str, Any]
    events: tuple[RunEvent, ...]
    deadline: float
    timeout_s: float
    #: When the turn started, as its log's opening line says it: the instant its tools are
    #: handed as `Caller.started`, in seconds since 1970.
    started: float
    #: The backend the session's files are reached through: the one the graph runs on,
    #: so what is placed and collected is what the agent read and wrote.
    files: Any
    #: What kingfisher keeps about the session under `/.harness`, through `files`.
    harness: HarnessFiles
    #: What this turn's tools returned, kept when it ends, or `None` for a graph the
    #: caller built, which nothing here can hook.
    ledger: Ledger | None
    #: What summaries replaced, kept current mid-turn by the agent's graph; `None` where
    #: the turn keeps no ledger, whose rows it lists.
    conversation: ConversationRecord | None = None
    #: The saver the turn ran on, which a turn stopping at a gate writes out before
    #: letting it go.
    saver: Any = None
    #: What a graph kingfisher built is driven with, or `None` for one the caller built,
    #: whose context is not known here.
    context: ToolContext | None = None
    #: The turn log as this turn read it, which the turn's end writes back with its own
    #: lines rather than reading it again. Its `conversation` is what was said in this
    #: session before now: the saver holds one turn only, so that is where one comes from.
    log: TurnLog = field(default_factory=TurnLog)
    #: Why `log.conversation` is shorter than the last turn left it, or `None` where it
    #: is whole.
    #: Carried to the end as well as announced, as `discarded` is.
    history_lost: str | None = None
    #: Whether this turn took over the claim of one that never let go, which the model,
    #: the caller and the operator are each told.
    earlier_turn_unfinished: bool = False
    #: Answers to a turn that stopped for them, in langgraph's shape, or `None`. Never
    #: beside a message: a resume continues a graph mid-superstep.
    resume: dict[str, Any] | None = None
    #: What the pause a resume answers left, read before the resume changes it; `None`
    #: for an asked turn.
    resuming: Resuming | None = None
    #: The agent this turn's graph was built from, by name, or `None` where none was
    #: resolved. Written beside a pause, so a resume naming a different agent can be refused.
    agent_name: str | None = None
    #: What the graph was built from, as `built_from` answers, or `None` for a graph the
    #: caller built. Written beside a pause, so a resume on changed files can be refused.
    built_from: Mapping[str, str] | None = None
    #: Tools an earlier turn was waiting on that this one superseded. Carried to the end
    #: as well as announced: `run` drains the stream, so its caller would otherwise never hear.
    discarded: tuple[str, ...] = ()
    #: The token the session's claim answered, which the turn's ending gives back: a
    #: claim is released only by the token that took it.
    claim: str = ""
    #: The memory file's entries as the turn found them, numbered; `None` where memory is
    #: off for this turn, so its ending reads nothing.
    memory: tuple[MemoryEntry, ...] | None = None
    #: The task as the caller wrote it, without what kingfisher adds to its message: the
    #: memory writer is shown what the user said and nothing the turn told the agent.
    task: str = ""
    #: The request's `context`, which no saved memory entry may contain.
    caller_context: Mapping[str, str] = field(default_factory=dict)
    #: Builds the model the memory writer runs on, or `None` for a graph the caller built.
    #: Built only when the writer runs, so a writer model that cannot be built fails that
    #: run and not the turn.
    memory_model: Callable[[], Any] | None = None
    #: Whose memory the turn's ending hands its changes to, as the `MemoryStore` named
    #: them; `None` keeps them in the session.
    memory_key: str | None = None
    #: The inputs folder as this turn's message described it, kept with the turn log
    #: that carries the message; `None` where there is nothing to keep.
    inputs_seen: Mapping[str, str | None] | None = None
    #: The files the last rewind left otherwise than this turn's conversation remembers them,
    #: which its message tells and its ending clears; `None` where no rewind left a notice.
    drift: Drift | None = None
    #: The tool names this turn's graph offers, as `Assembled.granted`; `None` where
    #: nothing narrows them or the caller built the graph.
    granted: tuple[str, ...] | None = None


def turn_message(  # noqa: PLR0913 -- one per fact a message can carry
    task: str,
    changed: InputsChanged,
    earlier: KeptLedger | None = None,
    *,
    layout: Layout,
    note: str = "",
    unavailable: tuple[str, ...] = (),
    drift: Drift | None = None,
    unfinished: bool = False,
) -> tuple[Part, ...]:
    """The task and the caller's note, plus this turn's facts and nothing more, each
    piece naming who wrote it.

    `earlier` is the ledger as the turn found it, or `None` for a graph the deployment
    supplied, which records nothing.
    """
    # Beside the task, as the caller wrote it: it is the caller's, and kingfisher's lines
    # after it are about where the work is done.
    noted = (Part(f"\n\n{note}", "caller"),) if note else ()
    # Straight after the ask, where it was measured, and kept with it: a later turn reads
    # why this one checked before acting.
    warned = (Part(f"\n\n{UNFINISHED}", "kingfisher"),) if unfinished else ()
    arrived = _inputs_changed(changed, layout)
    # Each call the conversation shows invites another; refused, it costs a model call,
    # and on MiniMax-M3 one agent said it had re-read a file it no longer could.
    lacking = (
        f" {piece('turn/not_available', tools=', '.join(unavailable))}" if unavailable else ""
    )
    # After a rewind, the conversation remembers each file as its last turn left it, and the
    # file may be otherwise: a version with no copy to put back, or one part taken back alone.
    drifted = _drifted(drift) if drift is not None else ""
    # Here, never in the system prompt: a line changing every turn in the cached prefix
    # would miss the cache on every call.
    shown = ledger_shown(earlier) if earlier is not None else ""
    ledger = f"\n\n{shown}" if shown else ""
    # Both spellings, though the system prompt states the rule: told only there, the
    # agent passed the virtual path to `execute` in 4 runs of 10, each failure costing
    # about three times the whole task.
    return (
        Part(task, "user"),
        *noted,
        *warned,
        Part(
            f"\n\n{piece('turn/scratchpad', layout)}{arrived}{drifted}{lacking}{ledger}",
            "kingfisher",
        ),
    )


def _drifted(drift: Drift) -> str:
    """The files a rewind left otherwise than the conversation remembers them, or nothing."""
    said = ""
    for name, files in (("turn/changed", drift.changed), ("turn/may_have_changed", drift.unsure)):
        if files:
            said += f" {piece(name, files=', '.join(f'/{one}' for one in files))}"
    return said


def not_offered(history: tuple[Message, ...], granted: tuple[str, ...] | None) -> tuple[str, ...]:
    """The tools the conversation shows called that this turn does not offer, or none where
    nothing narrows what it offers."""
    if granted is None:
        return ()
    called = {call.name for message in history for call in message.tool_calls}
    return tuple(sorted(called - set(granted)))


def _inputs_changed(changed: InputsChanged, layout: Layout) -> str:
    """The changes to the inputs folder, the folder named once, or nothing.

    Names alone: on MiniMax-M3 a sentence saying an earlier read is out of date sent the
    agent back to the file no more often than "Replaced" did.
    """
    said: list[str] = []
    for name, names in (
        ("turn/inputs_new", changed.new),
        ("turn/inputs_replaced", changed.replaced),
        ("turn/inputs_removed", changed.removed),
    ):
        if names:
            # The first names the folder, and the ones after it take it as read.
            said.append(
                piece(name, files=", ".join(names))
                if said
                else piece(f"{name}_first", layout, files=", ".join(names))
            )
    return "".join(f" {one}" for one in said)


#: How many of the latest exchanges that recorded anything the index lists in full.
IN_FULL = 5


def ledger_shown(earlier: KeptLedger) -> str:
    """What a new message says of the ledger: the delta, the index, or nothing.

    The index once a turn since the last message ended summarised, since the summary
    replaced the messages that listed the rest. Read off the summariser's own mark, not
    estimated from size, which would copy its threshold and drift.
    """
    if not earlier.summarised:
        return ledger_delta(earlier.since) if earlier.since else ""
    return ledger_index(earlier.exchanges) if any(earlier.exchanges) else ""


def ledger_delta(entries: Sequence[LedgerEntry]) -> str:
    """Entries the ledger recorded, a line each."""
    return _block("ledger_delta", _listed(entries))


def ledger_index(exchanges: Sequence[Sequence[LedgerEntry]]) -> str:
    """Every exchange that recorded anything: the latest few as the delta lists them,
    and each one before those as a line of its ids and a count by tool.
    """
    recorded = [one for one in exchanges if one]
    older, recent = recorded[:-IN_FULL], recorded[-IN_FULL:]
    return _block(
        "ledger_index",
        [*map(_rolled_up, older), *(line for one in recent for line in _listed(one))],
    )


def _block(tag: str, lines: Sequence[str]) -> str:
    return "\n".join([f"<{tag}>", *lines, f"</{tag}>"])


def _rolled_up(entries: Sequence[LedgerEntry]) -> str:
    """One exchange as a line: the ids it spans, then each tool, most results first."""
    first, last = entries[0].id, entries[-1].id
    span = first if first == last else f"{first}..{last}"
    counted = sorted(Counter(one.tool for one in entries).items(), key=lambda c: (-c[1], c[0]))
    return f"{span}: {', '.join(f'{n} {tool}' for tool, n in counted)}"


def _listed(entries: Sequence[LedgerEntry]) -> list[str]:
    """A line an entry, each `task` answer followed by its run's entries, indented.

    A run whose `task` never answered -- a pause superseded, a turn cut short -- has
    nothing to sit under, so its entries follow the rest, each saying why.
    """
    under: dict[str, list[LedgerEntry]] = {}
    for entry in entries:
        if entry.run is not None:
            under.setdefault(entry.run, []).append(entry)
    lines: list[str] = []
    for entry in entries:
        if entry.run is None:
            lines.append(ledger_line(entry))
            lines.extend(f"  {ledger_line(one)}" for one in under.pop(entry.call, ()))
    lines.extend(
        f"{ledger_line(one)}  (its task never answered)" for one in entries if one.run in under
    )
    return lines


def ledger_line(entry: LedgerEntry) -> str:
    """One entry, ending in its file; or in why it has none, saying nothing for one still
    in the conversation; then the file of its structured data, where it has one."""
    called = f"{entry.tool} {entry.args}" if entry.args else entry.tool
    line = f"{entry.id} {called} -> {readable_size(entry.size)}"
    if entry.path is not None:
        line = f"{line}  {entry.path}"
    elif entry.expired_in is not None:
        line = f"{line}  expired"
    elif entry.unkept:
        line = f"{line}  not kept"
    if entry.structured_path is not None:
        line = f"{line}  {DATA} {entry.structured_path}"
    return line


def decision_needed(waiting: tuple[PendingDecision, ...]) -> RunEvent:
    """The event a turn that stopped at a gate owes its caller.

    The calls ride on `tools`/`args`, as `model_call` publishes them. The ids are only
    on `RunResult.pending`, which a resume is built from, so there is one copy to keep.
    """
    # Named only where every call has one owner: the event is one, and naming the first of
    # two would put the wrong actor beside a call about to be approved.
    owners = {(item.agent, item.delegations) for item in waiting}
    agent, delegations = owners.pop() if len(owners) == 1 else (None, ())
    return RunEvent(
        kind="decision_needed",
        text=f"waiting on {', '.join(sorted({item.tool for item in waiting}))}",
        tools=tuple(item.tool for item in waiting),
        args=tuple(item.args for item in waiting),
        agent=agent,
        delegations=delegations,
    )


def decision_discarded(tools: tuple[str, ...]) -> RunEvent:
    """The event a turn owes for the gate it superseded."""
    return RunEvent(
        kind="decision_discarded",
        text=f"a pending decision on {', '.join(tools)} was dropped by this turn",
        tools=tools,
    )


#: What the model is told on a turn that took over a dead turn's claim. Measured on
#: MiniMax-M3 before kingfisher said it: a reminder already sent went out again 0 times in
#: 6 with it, and 6 in 6 without, where the model had no way to ask whether it was sent.
UNFINISHED = piece("turn/unfinished")


def earlier_turn_unfinished() -> RunEvent:
    """The event a turn opens with when it took over a claim whose turn never let go."""
    return RunEvent(
        kind="earlier_turn_unfinished",
        text=(
            "the previous turn in this session did not finish, and anything it did outside "
            "the session may have happened; this turn's agent is told to check first"
        ),
    )


def history_lost(read: int, *, cut: bool, written: int | None) -> RunEvent | None:
    """The event for a conversation that read back shorter than the last turn wrote it, or
    stopped at a damaged line; `None` for one that read back whole.

    `written` is what the ledger says the last turn wrote, or `None` where it says nothing.
    """
    if written is not None and read < written:
        text = (
            f"this turn read {read} of the {written} messages the last turn left in this "
            "session's conversation; the rest could not be read"
        )
    elif cut:
        text = (
            f"this session's conversation is damaged after message {read}; this turn read "
            "the messages before it"
        )
    else:
        return None
    return RunEvent(kind="history_lost", text=text)


def overrun(prepared: Prepared) -> RunEvent | None:
    """The cut-short event once a turn is out of time, else nothing."""
    if monotonic() <= prepared.deadline:
        return None
    return RunEvent(kind="cut_short", text=f"turn stopped after {prepared.timeout_s}s")


def out_of_steps(cfg: Config) -> RunEvent:
    """The same event for the other bound on a turn."""
    return RunEvent(
        kind="cut_short",
        text=(
            f"turn stopped after {cfg.recursion_limit} steps "
            f"(raise KINGFISHER_RECURSION_LIMIT)"
        ),
    )


def model_unavailable(why: str) -> RunEvent:
    """The same event for a turn whose model the provider could not serve."""
    return RunEvent(
        kind="cut_short",
        text=(
            f"turn stopped: the model could not answer ({why}); run it again on this "
            f"session to continue"
        ),
    )


def out_of_tokens(reply: Any) -> RunEvent:
    """The same event for a turn whose agent stopped on a reply cut off at its cap."""
    return RunEvent(
        kind="cut_short",
        text=(
            f"turn stopped: the agent's reply reached {runtime.output_limit(reply)} "
            f"(max_tokens in models.yaml)"
        ),
    )
