"""An offered tool's `ToolResult` made the content and artifact a `ToolMessage` carries."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from typing import Any, get_args, get_origin, get_type_hints

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, Tool

# langchain's own reading of what a `_run` takes, so a wrapped tool is handed exactly what
# its `run` would hand it. It finds the config parameter by resolving the annotation, so
# `RunnableConfig` above is imported to run, not only to type.
from langchain_core.tools.base import _get_runnable_config_param, _signature_parameters

from kingfisher.core.definitions.tools.result import PAIR, ToolResult, artifact_is_data, blocks
from kingfisher.core.logged import warn


class _Returned(dict):
    """A `ToolResult`'s data as the message's artifact, told apart by its type from an
    artifact the tool's own code reads -- `execute`'s exit code on a `ToolMessage` it
    writes itself among them, which no rule on the tool could see."""


def as_pair(value: Any, *, declared: bool) -> Any:
    """What a tool answering in pairs returns for `value`, which the tool itself returned.

    `declared` is whether the tool asked for the pair itself, and so returns one already.
    """
    if isinstance(value, ToolResult):
        data = value.structured_content
        return blocks(value.content), None if data is None else _Returned(data)
    return value if declared else (value, None)


def structured_part(tool: Any, artifact: Any, *, call: str | None) -> dict[str, Any] | None:
    """The structured data `artifact`, what `tool` answered beside its content, carries
    to keep, or `None`.

    A `ToolResult`'s data, or the artifact of a tool `artifact_is_data` says hands data,
    as a JSON object: a value that is not one is kept as `{"result": value}`, as MCP's own
    SDK wraps it. An MCP tool keeps only its artifact's `structured_content`, whatever
    else LangChain adds beside it. An artifact JSON cannot write is dropped with a
    warning, and the call goes on.
    """
    if isinstance(artifact, _Returned):
        return dict(artifact)
    # Before the JSON check: an unmarked pair's artifact is the tool's own code's, a
    # pydantic model as often as not, and warning on it would warn on every call.
    if artifact is None or not artifact_is_data(tool):
        return None
    if "mcp" in (getattr(tool, "metadata", None) or {}):
        artifact = artifact.get("structured_content") if isinstance(artifact, Mapping) else None
        if artifact is None:
            return None
    try:
        # `allow_nan=False`: Python writes `NaN`, which no JSON reader takes back.
        json.dumps(artifact, allow_nan=False)
    except (TypeError, ValueError):
        name = str(getattr(tool, "name", ""))
        warn(
            "structured_content_dropped",
            f"the structured data {name} returned was dropped: JSON cannot write it",
            tool=name,
            call=call,
        )
        return None
    return artifact if isinstance(artifact, dict) else {"result": artifact}


def data_type(tool: BaseTool) -> Any | None:
    """The type of the data a program calling `tool` is handed beside its pieces, or
    `None` for a tool a program is handed as it returns.

    `T` for a tool annotated `-> ToolResult[T]`, `dict` for a bare `ToolResult` and for
    a tool whose artifact is data, every MCP tool among them. Decided per tool, never per
    call, so the type the program is shown is the shape every call hands it.
    """
    returned = _return_annotation(tool)
    if returned is ToolResult:
        return dict
    if get_origin(returned) is ToolResult and (named := get_args(returned)):
        return named[0]
    return dict if artifact_is_data(tool) else None


def content_type(tool: BaseTool) -> Any:
    """What a program calling `tool`, a pair whose artifact is not data, is shown it
    returns: `str` where its annotation says its content is text, else `Any`.

    The program is handed the content alone, and LangChain makes any content but text or
    a list of blocks one JSON string, so the annotation's first type is not always what
    arrives; left as written, `tuple[str, dict]` is drawn as a list.
    """
    returned = _return_annotation(tool)
    first = get_args(returned)[:1] if get_origin(returned) is tuple else ()
    return str if first == (str,) else Any


def _return_annotation(tool: BaseTool) -> Any:
    target = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    if target is None:
        return None
    try:
        return get_type_hints(target).get("return")
    except Exception:  # noqa: BLE001 -- an annotation nothing resolves names no ToolResult
        return None


#: One MCP content piece as a program is shown it: every field any kind carries, beside
#: the kind, since the runner draws a union of objects without the brackets it needs.
_PIECE = {
    "type": "object",
    "properties": {
        "type": {"enum": ["text", "image", "audio", "resource_link", "resource"]},
        "text": {"type": "string"},
        "data": {"type": "string"},
        "mimeType": {"type": "string"},
        "uri": {"type": "string"},
        "resource": {"type": "object"},
    },
    "required": ["type"],
}


def shown_type(data: Any) -> type:
    """A return annotation drawing, for `eval`'s list of tools, MCP's result shape with
    `structuredContent` of type `data`.

    pydantic asks the class for its JSON Schema; written here rather than as a
    `TypedDict`, whose `structuredContent` the runner would draw as `unknown`, since it
    reads no schema it is referred to. `data`'s own fields are drawn; theirs, nested a
    level further, are still `unknown`.
    """

    class Shown:
        @classmethod
        def __get_pydantic_core_schema__(cls, _source: Any, handler: Any) -> Any:
            try:
                return handler(data)
            except Exception:  # noqa: BLE001 -- a type pydantic cannot draw is still data
                return handler(dict)

        @classmethod
        def __get_pydantic_json_schema__(cls, core: Any, handler: Any) -> Any:
            return {
                "type": "object",
                "properties": {
                    "content": {"type": "array", "items": _PIECE},
                    "structuredContent": handler.resolve_ref_schema(handler(core)),
                },
                "required": ["content"],
            }

    return Shown


def for_program(answer: Any, content: Any, data: dict[str, Any] | None) -> dict[str, Any]:
    """What a program is handed for one call: MCP's `CallToolResult`, its pieces under
    `content` and its data, where there is any, under `structuredContent`.

    `answer` is what the tool returned and `content` what the model would be handed. A
    `ToolResult`'s pieces go as written; anything else's LangChain blocks are made MCP's
    pieces again. Absent data leaves `structuredContent` out, as MCP's own SDK writes it.
    """
    if isinstance(answer, ToolResult):
        written = answer.content
        listed = [_text(written)] if isinstance(written, str) else written
    else:
        listed = mcp_pieces(content)
    return {"content": listed} if data is None else {"content": listed, "structuredContent": data}


def mcp_pieces(content: Any) -> list[dict[str, Any]]:
    """LangChain content as MCP's pieces: LangChain's own mapping from its MCP adapter,
    read backwards."""
    if isinstance(content, str):
        return [_text(content)]
    if not isinstance(content, list):
        return [_text(json.dumps(content, ensure_ascii=False, default=str))]
    return [_piece(block) for block in content]


def _piece(block: Any) -> dict[str, Any]:  # noqa: PLR0911 -- a return per row of the mapping
    if isinstance(block, str):
        return _text(block)
    if not isinstance(block, Mapping):
        return _text(str(block))
    kind = block.get("type")
    if kind == "text" and isinstance(block.get("text"), str):
        return _text(block["text"])
    if kind in ("image", "file"):
        mime = block.get("mime_type")
        if isinstance(block.get("url"), str):
            return {"type": "resource_link", "uri": block["url"], **_mime(mime)}
        if isinstance(block.get("base64"), str):
            if kind == "image" and mime:
                return {"type": "image", "data": block["base64"], "mimeType": mime}
            # MCP's `uri` is lost on the way in: LangChain's block has nowhere to keep it.
            return {"type": "resource", "resource": {"blob": block["base64"], **_mime(mime)}}
    # A block no MCP piece maps to is kept as its JSON, so nothing it said is lost.
    return _text(json.dumps(block, ensure_ascii=False, default=str))


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _mime(mime: Any) -> dict[str, Any]:
    return {"mimeType": mime} if isinstance(mime, str) and mime else {}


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
