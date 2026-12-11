"""The words one agent's own `task` tool is described in.

deepagents writes three texts itself and fixes them for every agent: the `task` tool's
description, the text of the brief its `description` argument asks for, and the
`general-purpose` helper's description. A definition may write the first two in its own
words; the third belongs to a helper and is set where the helper is built.

Only the model's view of the tool changes. The tool node keeps deepagents' own tool, so
a call the model writes is dispatched and validated as deepagents wrote it.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from deepagents.middleware.subagents import TaskToolSchema
from langchain.agents.middleware import AgentMiddleware
from pydantic import Field

from kingfisher.core.definitions.agents.spec import AVAILABLE_AGENTS
from kingfisher.core.definitions.subagents import TASK_TOOL

from .narrowing import requested_tool_name


def brief_schema(text: str) -> type[TaskToolSchema]:
    """deepagents' own `task` arguments, with the brief's text on `description`.

    deepagents fixes that text in the schema it builds, and no argument of its own
    changes it: only a schema of its own does.
    """

    class Brief(TaskToolSchema):
        """The arguments of a `task` call, as one definition describes them."""

        description: str = Field(description=text)

    return Brief


def available_agents(specs: Any) -> str:
    """The agents a `task` tool may call, as deepagents' own description lists them.

    Read off the same specs deepagents lists them from, in the same order and the same
    words, so a description written over `{available_agents}` says what the tool beside
    it says.
    """
    return "\n".join(f"- {spec['name']}: {spec['description']}" for spec in specs)


class TaskTextMiddleware(AgentMiddleware):
    """The `task` tool as one definition describes it.

    Swapped per model call rather than rebuilt, because the tool itself is deepagents':
    its dispatch, its gates and its arguments are not this one's to write.
    """

    def __init__(
        self,
        *,
        description: str | None = None,
        brief: str | None = None,
        agents: str = "",
    ) -> None:
        self._description = description
        self._schema = brief_schema(brief) if brief else None
        self._agents = agents
        super().__init__()

    def _rewritten(self, tool: Any) -> Any:
        """The tool as this definition describes it, or the one it was handed."""
        update: dict[str, Any] = {}
        if self._description is not None:
            # Replaced, not formatted: the text is the definition's, and a brace in it
            # is the definition's too, not a placeholder deepagents has not filled.
            update["description"] = self._description.replace(AVAILABLE_AGENTS, self._agents)
        if self._schema is not None:
            update["args_schema"] = self._schema
        if not update:
            return tool
        return tool.model_copy(update=update)

    def _swap(self, request: Any) -> Any:
        """The request with its `task` tool described as this definition describes it."""
        if self._description is None and self._schema is None:
            return request
        tools = [
            self._rewritten(tool)
            if requested_tool_name(tool) == TASK_TOOL and hasattr(tool, "model_copy")
            else tool
            for tool in request.tools
        ]
        # `override`: langchain deprecated mutating a ModelRequest in place.
        return request.override(tools=tools)

    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._swap(request))

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        return await handler(self._swap(request))
