"""The three texts an agent definition writes its own delegation surface in.

deepagents fixes them for every agent: the `task` tool's description, the text of the
brief its `description` argument asks for, and the `general-purpose` helper's
description. A definition writes them in its own words, and each reaches that
definition's graph alone.
"""

from __future__ import annotations

from typing import Any

from deepagents.middleware.subagents import (
    GENERAL_PURPOSE_SUBAGENT,
    TaskToolSchema,
)
from langchain_core.messages import AIMessage
from pydantic import Field

from kingfisher.core.agent.assembly import build_agent
from kingfisher.core.agent.middlewares.task_text import TaskTextMiddleware
from kingfisher.core.definitions.agents.spec import AgentSpec, Delegation
from kingfisher.plugins import backend_at
from tests.conftest import FakeToolCallingModel

#: What deepagents' own brief asks for, which a definition that writes none keeps.
DEEPAGENTS_BRIEF = TaskToolSchema.model_fields["description"].description


class Bound(FakeToolCallingModel):
    """Keeps the tools every call was bound with."""

    bound: list[list[Any]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound.append(list(tools))
        return self


def _built(cfg, session_dir, delegation: Delegation | None = None, name: str = "probed"):
    """One agent built on the given definition, and the model it was bound with."""
    model = Bound(responses=[AIMessage(content="ok")])
    agent = AgentSpec(
        name=name,
        description="An agent.",
        system_prompt="You work.",
        # `task`, so the model is shown the tool the texts are written for.
        builtin_tools=("task",),
        delegation=delegation or Delegation(),
    )
    built = build_agent(cfg, backend=backend_at(cfg, session_dir), model=model, agent=agent)
    built.graph.invoke(
        {"messages": [{"role": "user", "content": "go"}]}, context=built.context
    )
    return built, model


def _task_tool(model: Bound):
    """The `task` tool as the model was shown it."""
    (found,) = [one for one in model.bound[-1] if getattr(one, "name", None) == "task"]
    return found


def _brief(tool: Any) -> str:
    """What the `description` argument of a `task` tool asks for."""
    return tool.args_schema.model_fields["description"].description


def test_the_task_tool_is_described_in_the_definition_s_words(cfg, session_dir):
    """A description the definition wrote, with the agents it may call listed in it.

    The listing is deepagents' own, read off the same specs: a description that listed
    them differently would tell the model something the tool beside it does not.
    """
    _, model = _built(
        cfg, session_dir, Delegation(task_tool="Hand one job to {available_agents}.")
    )

    description = _task_tool(model).description
    assert description.startswith("Hand one job to ")
    assert f"- general-purpose: {GENERAL_PURPOSE_SUBAGENT['description']}" in description


def test_the_brief_is_asked_for_in_the_definition_s_words(cfg, session_dir):
    """The text of the `description` argument, which deepagents fixes in its own schema."""
    _, model = _built(
        cfg, session_dir, Delegation(task_brief="What the helper must bring back.")
    )

    assert _brief(_task_tool(model)) == "What the helper must bring back."


def test_the_helper_is_described_in_the_definition_s_words(cfg, session_dir):
    """The `general-purpose` helper the agent is offered, as its own `task` tool lists it."""
    built, _ = _built(cfg, session_dir, Delegation(general_purpose="A helper of your own."))

    (helper,) = [one for one in built.subagents if one["name"] == "general-purpose"]
    assert helper["description"] == "A helper of your own."


def test_a_definition_that_writes_none_keeps_deepagents_own_text(cfg, session_dir):
    """The fallback: an agent whose file says nothing about its delegation is shown
    exactly what every other agent is shown."""
    built, model = _built(cfg, session_dir)

    tool = _task_tool(model)
    assert tool.description.startswith("Launch an ephemeral subagent")
    assert _brief(tool) == DEEPAGENTS_BRIEF
    (helper,) = [one for one in built.subagents if one["name"] == "general-purpose"]
    assert helper["description"] == GENERAL_PURPOSE_SUBAGENT["description"]


def test_one_definition_s_texts_reach_no_other_graph(cfg, session_dir):
    """The texts belong to the definition that wrote them: a subagent's own `task` tool
    keeps deepagents', since a subagent has no texts of its own to write."""
    built, _ = _built(cfg, session_dir, Delegation(task_tool="Hand one job to {available_agents}."))

    assert any(isinstance(one, TaskTextMiddleware) for one in built.middleware)
    for helper in built.subagents:
        stack = helper.get("middleware") or ()
        assert not any(isinstance(one, TaskTextMiddleware) for one in stack)
