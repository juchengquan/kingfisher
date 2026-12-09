"""The code interpreter, describing `eval` only to a model call that offers it.

Imported only where a deployment switched the interpreter on, so a run that never does
loads no langchain-quickjs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

# At run time, not under `TYPE_CHECKING`: langchain reads the annotation to inject it.
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool
from langchain_quickjs import CodeInterpreterMiddleware

from kingfisher.core.definitions.subagents import INTERPRETER_TOOL

from .narrowing import requested_tool_name

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping

#: langchain-quickjs's `to_camel_case`, which is in a private module. A copy that drifted
#: would leave a name unaliased, never alias a wrong one: the prelude looks the name up.
_CAMEL = re.compile(r"[-_]([a-z])")


def _offers_eval(request: Any) -> bool:
    return any(requested_tool_name(one) == INTERPRETER_TOOL for one in request.tools)


def _aliases(names: Iterable[str]) -> dict[str, str]:
    """Each name the runner shows a program only in camelCase, to the name it shows."""
    pairs = {name: _CAMEL.sub(lambda m: m.group(1).upper(), name) for name in names}
    # A camelCase name another tool has too, as its own or as its camelCase (`get_item`,
    # `get-item`), holds whichever the runner kept last: an alias there could run the
    # other tool, where none gives a plain `not a function`.
    held = Counter(pairs.values())
    return {name: camel for name, camel in pairs.items() if camel != name and held[camel] == 1}


def _alias_prelude(pairs: Mapping[str, str]) -> str:
    """A program that makes `tools.<name>` the function `tools.<camelCase>` already is.

    Only where `tools.<camelCase>` is a function at run time, so a tool left out of
    `tools.*` is out under its own name too; never over a key already there; and not
    enumerable, so `Object.keys(tools)` still lists the names the prompt shows.
    """
    return (
        "(() => { const t = globalThis.tools;"
        " if (t === null || typeof t !== 'object') return;"
        f" for (const [own, camel] of {json.dumps(sorted(pairs.items()))})"
        " if (!Object.prototype.hasOwnProperty.call(t, own) && typeof t[camel] === 'function')"
        " Object.defineProperty(t, own, {value: t[camel], writable: true, configurable: true});"
        " })()"
    )


def _prelude_first(tool: BaseTool, prelude: str) -> BaseTool:
    """`eval`, running `prelude` as its own program before the model's.

    Not prepended: the runner reprints a program one statement to a line, so any text in
    front of it moves every line an error names. Run inside the tool, the call, its
    arguments and every record of it are the model's.
    """
    if not isinstance(tool, StructuredTool) or tool.func is None or tool.coroutine is None:
        msg = f"expected langchain-quickjs's `{tool.name}` as a StructuredTool"
        raise TypeError(msg)
    run, arun = tool.func, tool.coroutine

    def func(runtime: ToolRuntime[None, Any], code: str) -> Any:
        run(runtime, prelude)
        return run(runtime, code)

    async def coroutine(runtime: ToolRuntime[None, Any], code: str) -> Any:
        await arun(runtime, prelude)
        return await arun(runtime, code)

    return StructuredTool.from_function(
        func=func,
        coroutine=coroutine,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        infer_schema=False,
        metadata=tool.metadata,
    )


class InterpreterMiddleware(CodeInterpreterMiddleware):
    """langchain-quickjs's, with its block left out of a call that does not offer `eval`,
    and each `tools.*` function reachable by its tool's own name as well."""

    def __init__(self, *, ptc: list[Any] | None = None, **keywords: Any) -> None:
        super().__init__(ptc=ptc, **keywords)
        # A workaround: the runner names every `tools.*` function in camelCase only, and
        # models call the name the tool is offered under. *A program reaches a tool by its
        # own name* in `decisions.md`. Needs a sandbox kept from one program to the next,
        # which `mode="call"` is not.
        pairs = _aliases(one if isinstance(one, str) else one.name for one in ptc or ())
        if pairs:
            self.tools = [_prelude_first(one, _alias_prelude(pairs)) for one in self.tools]

    # Its own appends the block to every call. A grant without `eval` keeps the tool
    # registered, for `GrantedOnlyMiddleware` to refuse by name, and takes it out of the
    # call before this sees it -- so unchecked, the block, 16k characters, describes a
    # tool the model cannot call.
    def wrap_model_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        if _offers_eval(request):
            return super().wrap_model_call(request, handler)
        return handler(request)

    async def awrap_model_call(
        self, request: Any, handler: Callable[[Any], Awaitable[Any]]
    ) -> Any:
        if _offers_eval(request):
            return await super().awrap_model_call(request, handler)
        return await handler(request)
