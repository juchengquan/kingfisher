"""Agent definitions: `/agents/<name>.yaml`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from kingfisher.core.access import ALL, Capabilities, bare_name
from kingfisher.core.definitions import fields
from kingfisher.core.definitions.definition import SpecBase
from kingfisher.core.definitions.prompts import read_prompt

# Other kinds' vocabulary: a `tools:` entry may be a `where::what` tool reference.
from kingfisher.core.definitions.subagents.spec import uncallable_helpers, unopenable_skills
from kingfisher.core.definitions.tools.spec import claimed_sources

DIRECTORY = "agents"


class AgentError(ValueError):
    """Raised when an agent definition cannot be read."""


#: Every field this format defines. Any other key is refused, not ignored: `tolls:` would
#: leave `tools` absent, so the agent would hold no tool and nothing would say why.
KNOWN: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "system_prompt",
        "builtin_tools",
        "tools",
        "skills",
        "subagents",
        "middlewares",
        "model",
        "memory",
        "metadata",
        "source_ids",
        "interrupt_on",
        "delegation",
    }
)

#: The fields a `delegation:` block defines. Any other key is refused, not ignored: a
#: `task_breif:` would leave the brief deepagents' own, so the agent would be described
#: in words the definition meant to replace.
DELEGATION_KNOWN: frozenset[str] = frozenset(
    {"task_tool", "task_brief", "general_purpose"}
)

#: Where deepagents' own `task` tool description holds the agents it may call, and where
#: a definition writing its own description must hold them too: a description without it
#: tells the model nothing about whom it may call.
AVAILABLE_AGENTS = "{available_agents}"

#: Fields other formats define that this one declines, each with the reason, which the
#: generic "unknown field" refusal would misstate as not done yet.
REFUSED: Mapping[str, str] = MappingProxyType(
    {
        "permissions": (
            "deepagents' permissions *replace* rather than narrow, so writing this "
            "here would drop the rules an agent already has -- including the ones "
            "making /inputs and /skills read-only"
        ),
        "datazone": (
            "an agent runs in whichever datazone its caller names with each call; a "
            "datazone belongs on the subagents and tools the agent holds"
        ),
        "response_format": (
            "an agent answers a real caller who may well want a schema, and there is "
            "nowhere to ask for one yet -- it changes what a *run returns*, so the "
            "result and streaming both have a stake in it"
        ),
    }
)


@dataclass(frozen=True, kw_only=True)
class Delegation:
    """The three texts deepagents writes for every agent, as one definition's own.

    Each is empty where the definition leaves it out, and an empty one means deepagents'
    own text is used unchanged. None of them is inherited: each reaches the graph of the
    definition that wrote it, and no other.
    """

    #: The `task` tool's own description, as the model is shown it. Must hold
    #: `{available_agents}`, where the agents this one may call are listed.
    task_tool: str = ""

    #: The text of the `task` tool's `description` argument: what the brief it carries is
    #: asked to say.
    task_brief: str = ""

    #: The `general-purpose` helper's description, as this agent's own `task` tool lists
    #: it. The helper a subagent holds is that subagent's own, and keeps deepagents' text.
    general_purpose: str = ""


@dataclass(frozen=True, kw_only=True)
class AgentSpec(SpecBase):
    """One agent, once its definition has been read."""

    #: `False` to run without the memory file a deployment wired. `None` is no opinion:
    #: the switch narrows like every other axis, and only `False` subtracts.
    memory: bool | None = None

    #: Tools whose every call stops for a person before it runs. Whole tools only: a pattern
    #: over shell commands can be phrased around (`x=rm; $x -rf`), and a gate that can be
    #: is worse than none. Not on `SpecBase`: a subagent inherits its parent's.
    interrupt_on: tuple[str, ...] = ()

    #: The texts this agent's own delegation surface is written in. Not on `SpecBase`: a
    #: subagent has no delegation of its own to describe.
    delegation: Delegation = field(default_factory=Delegation)

    def declares(self, held: frozenset[str] | None = None) -> Capabilities:
        """What this agent holds, as the narrowing a request is clamped by.

        `endpoints` and `models` open to everything, because an agent decides which model
        its subagents may run. `middlewares` stays narrowed, deliberately: a looser cap is
        not a smaller grant, so a subagent free to name any registered middleware could
        pick one that escapes the bound its parent runs under.
        """
        return replace(
            super().declares(held), endpoints=ALL, models=ALL, memory=self.memory
        )


_NO_FOLDER = (
    "an agent has no folder of its own for it to come from. Put the file in the "
    "definitions folder's catalogue and name it plainly, or hand it to a subagent, whose own "
    "folder keeps it from every agent"
)


def parse(document: Mapping[str, object], source: Path) -> AgentSpec:
    """One definition, from its decoded fields."""
    read = fields.Reader(source=source.name, error=AgentError)

    # Before the required-field check, so `nmae:` reads as a typo, not a missing `name`.
    read.refuse_unrecognised(document, known=KNOWN, declined=REFUSED)
    read.require(document, "name", "description")
    prompt = read_prompt(document, read)

    # `source: shared` is accepted so an entry reads the same here as in a subagent file.
    written_tools, _ = read.sourced(
        document.get("tools"),
        key="tools",
        same=bare_name,
        refuse_bundled=_NO_FOLDER,
        locked=fields.TOOL_LOCK,
    )
    written_skills, _ = read.sourced(
        document.get("skills"),
        key="skills",
        refuse_bundled=_NO_FOLDER,
        locked=fields.SKILL_LOCK,
    )
    written_subagents = read.names_only(
        # No `refuse_all`: `["*"]` loops only for a subagent, which would name itself.
        document.get("subagents"),
        key="subagents",
        locked=fields.SUBAGENT_LOCK,
    )
    builtin = read.selection(document.get("builtin_tools"), key="builtin_tools")
    # At load: at the call the allowlist refuses `task`, and the model quietly answers
    # without its subagents -- or `read_file`, and it spends a call on every skill it opens.
    complaint = uncallable_helpers(builtin, written_subagents) or unopenable_skills(
        builtin, written_skills
    )
    if complaint is not None:
        msg = f"{source.name}: {complaint}"
        raise AgentError(msg)
    source_ids = read.source_ids(document.get("source_ids"))
    # No audience, deliberately: `middlewares` names code the deployment registered,
    # which is granted rather than reachable.
    written_middleware, middleware_settings = read.selection_with_settings(
        document.get("middlewares"), key="middlewares"
    )

    return AgentSpec(
        name=fields.text(document["name"]),
        description=fields.text(document["description"]),
        system_prompt=prompt.text,
        slots=prompt.slots,
        builtin_tools=builtin,
        tools=written_tools,
        tool_sources=claimed_sources(written_tools),
        skills=written_skills,
        subagents=written_subagents,
        source_ids=source_ids,
        middlewares=written_middleware,
        middleware_settings=middleware_settings,
        wanted=fields.wanted_model(document, read),
        memory=read.flag(document.get("memory"), key="memory"),
        metadata=read.mapping(document.get("metadata"), key="metadata"),
        interrupt_on=_gated_tools(document.get("interrupt_on"), read),
        delegation=_delegation(document.get("delegation"), read),
    )


def _delegation(written: object, read: fields.Reader) -> Delegation:
    """The three texts, each falling back to deepagents' own where it is left out."""
    block = read.mapping(written, key="delegation")
    unknown = sorted(str(one) for one in block if one not in DELEGATION_KNOWN)
    if unknown:
        msg = (
            f"{read.source}: delegation has no field {', '.join(repr(one) for one in unknown)}; "
            f"it takes {', '.join(sorted(DELEGATION_KNOWN))}"
        )
        raise read.error(msg)
    task_tool = fields.text(block.get("task_tool"))
    if task_tool and AVAILABLE_AGENTS not in task_tool:
        msg = (
            f"{read.source}: delegation.task_tool must hold {AVAILABLE_AGENTS}, where the "
            f"agents this one may call are listed. A description without it tells the "
            f"model nothing about whom it may call, and the tool then names no agent "
            f"the model can reach"
        )
        raise read.error(msg)
    return Delegation(
        task_tool=task_tool,
        task_brief=fields.text(block.get("task_brief")),
        general_purpose=fields.text(block.get("general_purpose")),
    )


def _gated_tools(written: object, read: fields.Reader) -> tuple[str, ...]:
    """The tools this agent stops on, as names."""
    if isinstance(written, Mapping):
        # Before `selection`, whose mapping refusal is about who reaches an entry: this is
        # deepagents' `{tool: settings}`, and kingfisher writes that from the names.
        msg = (
            f"{read.source}: interrupt_on is a mapping; this field takes a list of tool "
            f"names -- write [{', '.join(map(str, written))}]"
        )
        raise read.error(msg)
    names = read.selection(
        written,
        key="interrupt_on",
        refuse_all=(
            "everywhere else in this file the star means 'no limit', and gating every "
            "tool is the opposite. Name the tools that need a person."
        ),
    )
    if not isinstance(names, tuple):
        # Absent: no tool is gated. The star never gets here; `refuse_all` raises on it.
        return ()
    # Not a `where::what` reference, which `tools:` takes and this field cannot: a pause is
    # keyed by the name the call carries, so a reference reached deepagents matching nothing
    # and the gated tool ran. Refused rather than resolved to the bare name, because the
    # bare name stops every tool answering to it and the reference asks for one of them.
    if written_by_file := tuple(one for one in names if bare_name(one) != one):
        msg = (
            f"{read.source}: interrupt_on names {', '.join(written_by_file)} by file, "
            f"and a gate is keyed by the name a call carries -- write "
            f"{', '.join(bare_name(one) for one in written_by_file)}. A call carries "
            f"the name alone, so the gate stops every tool answering to it, wherever "
            f"each one is defined."
        )
        raise read.error(msg)
    return tuple(dict.fromkeys(names))
