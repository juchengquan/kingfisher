"""An offered tool's `ToolResult` reaching the model as its pieces, its data kept beside."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware

from kingfisher.core.agent.tool_results import reporting


class ToolResultMiddleware(AgentMiddleware):
    """Run an offered tool as one answering in pairs, so a `ToolResult` it returns becomes
    the message's content and artifact. `GuardedTool` does the same where no middleware
    reaches.

    Under a deployment's own middleware, which sees the tool it offered and the result
    converted.
    """

    def __init__(self, names: frozenset[str]) -> None:
        super().__init__()
        self.names = names

    def _reporting(self, request: Any) -> Any:
        if request.tool is None or request.tool_call.get("name") not in self.names:
            return request
        return request.override(tool=reporting(request.tool))

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        return handler(self._reporting(request))

    async def awrap_tool_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        return await handler(self._reporting(request))
