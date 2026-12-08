"""An offered tool's `ToolResult` made the content and artifact a `ToolMessage` carries."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, Tool

# langchain's own reading of what a `_run` takes, so a wrapped tool is handed exactly what
# its `run` would hand it. It finds the config parameter by resolving the annotation, so
# `RunnableConfig` above is imported to run, not only to type.
from langchain_core.tools.base import _get_runnable_config_param, _signature_parameters

from kingfisher.core.definitions.tools.result import ToolResult, blocks
from kingfisher.core.logged import warn

PAIR = "content_and_artifact"


def as_pair(value: Any, *, declared: bool) -> Any:
    """What a tool answering in pairs returns for `value`, which the tool itself returned.

    `declared` is whether the tool asked for the pair itself, and so returns one already.
    """
    if isinstance(value, ToolResult):
        return blocks(value.content), value.structured_content
    return value if declared else (value, None)


def structured_part(tool: Any, message: Any) -> dict[str, Any] | None:
    """The structured data `message`, what `tool` answered, carries to keep, or `None`.

    A `ToolResult`'s data, or a pair's artifact, as a JSON object: a value that is not one
    is kept as `{"result": value}`, as MCP's own SDK wraps it. An MCP tool, which
    LangChain marks with `metadata["mcp"]`, keeps only its artifact's
    `structured_content`, whatever else LangChain adds beside it. An artifact JSON cannot
    write is dropped with a warning, and the call goes on.
    """
    artifact = getattr(message, "artifact", None)
    if artifact is not None and "mcp" in (getattr(tool, "metadata", None) or {}):
        artifact = artifact.get("structured_content") if isinstance(artifact, Mapping) else None
    if artifact is None:
        return None
    try:
        # `allow_nan=False`: Python writes `NaN`, which no JSON reader takes back.
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError):
        name = str(getattr(message, "name", None) or getattr(tool, "name", ""))
        warn(
            "structured_content_dropped",
            f"the structured data {name} returned was dropped: JSON cannot write it",
            tool=name,
            call=getattr(message, "tool_call_id", None),
        )
        return None
    return artifact if isinstance(artifact, dict) else {"result": artifact}


def reporting(tool: BaseTool) -> BaseTool:
    """`tool`, answering a `ToolResult` as content and artifact, and anything else as before.

    Caught on the tool because langchain makes its return one JSON string before any
    middleware sees it.
    """
    declared = tool.response_format == PAIR
    if isinstance(tool, (StructuredTool, Tool)):
        # A copy of the same class, so it is parsed, run and threaded exactly as the tool.
        return tool.model_copy(
            update={
                "func": _paired(tool.func, declared=declared),
                "coroutine": _paired_async(tool.coroutine, declared=declared),
                "response_format": PAIR,
            }
        )
    # Every field as the tool has it, its schema too, so its input is parsed as the tool's
    # own would be: no schema is no parsing, not a schema read off `_run`.
    fields: dict[str, Any] = {name: getattr(tool, name) for name in BaseTool.model_fields}
    fields["response_format"] = PAIR
    return _Reporting(**fields, inner=tool, declared=declared)


def _paired(body: Any, *, declared: bool) -> Any:
    if body is None:
        return None

    # `wraps`, which langchain and langgraph read through for the signature and the hints.
    @functools.wraps(body)
    def run(*args: Any, **kwargs: Any) -> Any:
        return as_pair(body(*args, **kwargs), declared=declared)

    return run


def _paired_async(body: Any, *, declared: bool) -> Any:
    if body is None:
        return None

    @functools.wraps(body)
    async def run(*args: Any, **kwargs: Any) -> Any:
        return as_pair(await body(*args, **kwargs), declared=declared)

    return run


def handed(run: Any, config: RunnableConfig, manager: Any) -> dict[str, Any]:
    """What a tool's `run` would pass its `_run`, or `_arun`, besides the arguments.

    The inner method is called, not its `invoke`: a second run would report every call
    twice to each callback, the run log and a deployment's tracer alike.
    """
    given: dict[str, Any] = {}
    if manager is not None and _signature_parameters(run).get("run_manager"):
        given["run_manager"] = manager
    if param := _get_runnable_config_param(run):
        given[param] = config
    return given


class _Reporting(BaseTool):
    """A `BaseTool` subclass's tool, which has no function to wrap, run through its own
    `_run` and `_arun`. Never shown to a model: it is swapped in once one has called."""

    inner: Any
    declared: bool

    def _run(
        self,
        *args: Any,
        config: RunnableConfig,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        given = handed(self.inner._run, config, run_manager)
        return as_pair(self.inner._run(*args, **kwargs, **given), declared=self.declared)

    async def _arun(
        self,
        *args: Any,
        config: RunnableConfig,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> Any:
        # Read as `arun` reads it: a tool with no `_arun` of its own runs its `_run`.
        own = type(self.inner)._arun is not BaseTool._arun
        given = handed(self.inner._arun if own else self.inner._run, config, run_manager)
        answer = await self.inner._arun(*args, **kwargs, **given)
        return as_pair(answer, declared=self.declared)
