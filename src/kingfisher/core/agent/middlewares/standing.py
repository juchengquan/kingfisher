"""Which standing middleware each kind of graph kingfisher builds is wrapped in."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, Any, Literal

from deepagents.middleware.filesystem import NUM_CHARS_PER_TOKEN, FilesystemMiddleware
from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware

from kingfisher.core.agent.backend import (
    folders_of,
    session_root_of,
    shell_runs_here,
    shell_told,
)
from kingfisher.core.agent.prompting import EXECUTE, WRITE_TODOS, piece, skills_index
from kingfisher.core.agent.session_paths import SessionPaths
from kingfisher.core.config import ConfigError

from .attachments import AttachmentsMiddleware
from .builtin_tools import BuiltinToolsMiddleware, longest_command
from .caching import CACHING, PromptCachingMiddleware
from .clearing import ResultClearingMiddleware
from .current_graph import CurrentGraphMiddleware
from .guarded_calls import (
    GuardedCallsMiddleware,
    OfferedToolFailureMiddleware,
)
from .model_reply import ModelReplyMiddleware
from .narrowing import (
    GrantedOnlyMiddleware,
    NarrowedSkillsMiddleware,
)
from .recorder import RecorderMiddleware
from .scratch_runs import ScratchRunsMiddleware, limit_answer
from .signed_thinking import SignedThinkingMiddleware, signers_of
from .step_budget import StepBudget, StepBudgetMiddleware
from .stopping import StoppingMiddleware
from .summary_pointer import SummaryPointerMiddleware
from .tool_result import ToolResultMiddleware
from .turn_instructions import TurnInstructionsMiddleware

if TYPE_CHECKING:
    from kingfisher.core.agent.models import SummarizerCount
    from kingfisher.core.config import Config
    from kingfisher.core.interfaces import PdfAttachments, ScratchRunLimit
    from kingfisher.core.session.conversation import ConversationRecord
    from kingfisher.core.session.ledger import Ledger

#: The graphs kingfisher builds itself: the agent, a subagent a definition declares, and
#: deepagents' `general-purpose`, which is handed the agent's own tools. A compiled
#: subagent is not among them: deepagents runs it as given.
Kind = Literal["agent", "subagent", "general-purpose"]

#: The name deepagents merges its filesystem middleware by, which a deployment's may take.
FILESYSTEM = FilesystemMiddleware.__name__

#: The longest turn message kingfisher sends, in characters: past it deepagents would have
#: written the message aside and sent a cut-down copy, counted as it counts. Read off its
#: default, so an upgrade that moves the limit moves the refusal with it.
LONGEST_MESSAGE = NUM_CHARS_PER_TOKEN * (
    inspect.signature(FilesystemMiddleware.__init__)
    .parameters["human_message_token_limit_before_evict"]
    .default
)


def standing_middleware(  # noqa: PLR0913 -- one keyword per thing a standing one is built from
    kind: Kind,
    *,
    cfg: Config,
    name: str,
    names: frozenset[str],
    paths: SessionPaths,
    backend: Any,
    budget: StepBudget,
    trigger: int,
    count: SummarizerCount,
    permissions: Any,
    recorder: RecorderMiddleware | None,
    ledger: Ledger | None,
    clearing: Callable[[tuple[str, ...] | None], ResultClearingMiddleware] | None,
    tools: Sequence[str] | None,
    gated: Collection[str],
    tools_subject: str | None = None,
    skills: Sequence[str] | None,
    skill_sources: Sequence[Any] = (),
    indexed: bool = False,
    reachable: Sequence[str] | None = None,
    pdf_attachments: PdfAttachments | None,
    scratch_run_limit: ScratchRunLimit,
    inner: Sequence[AgentMiddleware[Any, Any, Any]] = (),
    turn_text: str | None,
    turn_cached: bool = True,
    hands_to_compiled: bool = False,
    conversation: ConversationRecord | None = None,
) -> list[AgentMiddleware[Any, Any, Any]]:
    """Every standing middleware for one graph, in the order it wraps it.

    Built here and nowhere else, so what kingfisher guarantees on a graph is read in one
    place. `tools` and `skills` are `None` where nothing narrows them, and `indexed` hands a
    graph whose `skills` is `None` every skill's index anyway. `budget` is the turn's, whose
    step limit reaches only the agent's own run, so a subagent is held to it in model calls.

    `inner` is what the deployment's settings switch on and what its definitions name, which
    go inside every standing one. Taken here rather than appended by each caller so that the
    one layer that must stay under them -- `OfferedToolFailureMiddleware`, which answers
    for what the tool raised and must not answer for them -- cannot be left off a graph.

    `turn_cached` is false only for a helper, whose stack its parent's own
    `SubAgentMiddleware` builds with no prompt caching. `conversation` is the turn's
    record of what summaries replaced, the agent's alone.
    """
    if kind != "agent" and (reachable is not None or conversation is not None):
        msg = f"the declared-subagent check is the agent's, not a {kind}'s"
        raise ValueError(msg)
    # Whatever this turn's text: refused only on some sessions, it would look intermittent.
    if turn_text is not None and any(m.name == CACHING for m in inner):
        msg = (
            f"{kind} middleware named {CACHING!r} replaces deepagents' prompt caching, the "
            f"slot kingfisher sends the text of turn_instructions= from, after the "
            f"cached part of the prompt; with both, that text would never be sent. Drop the "
            f"replacement, which the plugin is there to make unnecessary, or the plugin"
        )
        raise ConfigError(msg)

    # One grant for the handles and the filter, so a handle never names a tool it refuses.
    granted = None if tools is None else tuple(tools)
    # First, so it measures the request deepagents' summariser counted, before anything
    # adds to it.
    standing: list[AgentMiddleware[Any, Any, Any]] = (
        [] if clearing is None else [clearing(granted)]
    )
    # After clearing, which measures the summariser's request before this lengthens it.
    if conversation is not None:
        standing.append(SummaryPointerMiddleware(conversation))
    # Ahead of every tool wrapper here and in `inner`, so a deployment's reads what the tool
    # reads.
    standing.append(CurrentGraphMiddleware(None if kind == "agent" else name))
    # Ahead of the recorder, so a call refused here because its turn stopped takes no id.
    # An awaited call refused where its thread begins is past the recorder, and has one.
    standing.append(StoppingMiddleware())
    # After clearing, which measures what the summariser counted. Outside the step budget
    # and the reply checks, so the reply it records is the one kept and a call asked again
    # goes as they built it; and outside the caching slot, which marks what this sends.
    standing.append(SignedThinkingMiddleware(signers_of(cfg.models)))
    # The agent's always, since the built-ins are read off its stack; a subagent's only where
    # its grant holds the list, since it costs a step on every call; never `general-purpose`'s,
    # a helper for one job. Outside `BuiltinToolsMiddleware`, which takes its prose out where
    # `write_todos` was not granted.
    if kind == "agent" or (kind == "subagent" and (tools is None or WRITE_TODOS in tools)):
        standing.append(TodoListMiddleware())
    # Ahead of the guards, so it records the arguments the model wrote, before
    # `GuardedCallsMiddleware` rewrites them to host paths.
    if recorder is not None:
        recorder.offered = names
        standing.append(recorder)
    standing.append(
        StepBudgetMiddleware(budget, subagent=kind != "agent")
    )
    # Ahead of the rest, which have nothing to say about a call that is not run.
    standing.append(
        ModelReplyMiddleware(subagent=kind != "agent", outputs=cfg.layout.outputs_route)
    )
    # On every graph, narrowed or not. The agent's checks `task` whether or not this caller
    # narrowed anything: a subagent a future deepagents adds does not arrive unrestricted.
    # Ahead of the tools' own middleware, which read what it leaves in the request, so an
    # ungranted call is refused before anything splits or translates it.
    standing.append(
        GrantedOnlyMiddleware(
            granted,
            subagents=None if reachable is None else tuple(reachable),
            subject=piece("refusals/for_this_request") if tools_subject is None else tools_subject,
        )
    )
    # Outside `BuiltinToolsMiddleware`, so a `grep` it runs as several searches fails once,
    # as the call the model made, when its path is refused. Its translation rewrites the
    # arguments before anything after it judges them.
    standing.append(GuardedCallsMiddleware(names, paths))
    # Where the graph holds offered tools, whose calls it binds, or hands work to a compiled
    # subagent, whose tools run under this graph's rule and are in no `names` of its.
    if names or hands_to_compiled:
        standing.append(
            ScratchRunsMiddleware(
                names,
                backend=backend,
                tools=granted,
                gated=gated,
                seconds=cfg.execution_timeout_s,
                limit=limit_answer(scratch_run_limit, name, kind),
            )
        )
    # Inside the recorder, so a call whose only file was replaced fails and leaves no row.
    standing.append(AttachmentsMiddleware(trigger, count, pdf_attachments))
    longest = longest_command(cfg.execution_timeout_s)
    # deepagents merges by name, so this *replaces* the `FilesystemMiddleware` it would
    # build itself -- in this graph's stack and, through the spec, in each subagent's.
    # Its offloading is off: a result too long to show whole is kingfisher's to save, in
    # the one folder a ledger row names, and a second copy under a name only deepagents
    # knows cost a reconciliation at every turn's end to tell the two apart. Its longest
    # command is the setting: an `execute` from `eval`'s code meets no `wrap_tool_call`,
    # so this is the one check between it and a sandbox that honours any `timeout`.
    # deepagents refuses to merge it over its own unless the two hold the same rules.
    # Not beside one `inner` names: deepagents' merge keeps the later of the two, and a
    # helper's stack, which meets no merge, refused to build holding both.
    if not any(one.name == FILESYSTEM for one in inner):
        standing.append(
            FilesystemMiddleware(
                backend=backend,
                tool_token_limit_before_evict=None,
                # Off too: a message past `LONGEST_MESSAGE` is refused before the turn, so
                # the conversation is its one copy and none is written aside.
                human_message_token_limit_before_evict=None,
                max_execute_timeout=longest,
                permissions=permissions,
            )
        )
    shell = shell_told(backend)
    standing.append(
        BuiltinToolsMiddleware(
            cfg.layout,
            shell,
            root=session_root_of(backend),
            longest=longest,
            here=shell_runs_here(backend),
            expires_after=cfg.keep_results_rounds,
            ledger=ledger,
            folders=folders_of(cfg.layout, backend),
            skilled=skills is not None or indexed,
        )
    )
    if skills is not None:
        standing.append(
            NarrowedSkillsMiddleware(
                allowed=tuple(skills),
                backend=backend,
                sources=list(skill_sources),
                system_prompt=skills_index(
                    cfg.layout, shell, shelled=granted is None or EXECUTE in granted
                ),
            )
        )
    standing.extend(inner)
    # After `inner`: in deepagents' stack it takes the caching slot by name wherever it is
    # listed, and in a helper's, which has none, it must still follow all that writes the
    # prompt.
    if turn_text:
        standing.append(TurnInstructionsMiddleware(turn_text, cached=turn_cached))
    # A deployment's own caching keeps the slot; a helper has none to take.
    elif turn_cached and not any(m.name == CACHING for m in inner):
        standing.append(PromptCachingMiddleware())
    # Last of all, under `inner`. Left out where the graph holds no offered tool: there is
    # no name for it to answer for, and a middleware that cannot act reads as one that does.
    if names:
        standing.append(ToolResultMiddleware(names))
        standing.append(OfferedToolFailureMiddleware(names))
    return standing
