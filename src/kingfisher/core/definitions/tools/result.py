"""What a tool returns when it has data to keep beside what the model reads."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

PAIR = "content_and_artifact"

#: The `metadata` key a pair's tool sets to `True` to have its artifact kept as data for
#: the model. One flat key beside LangChain's own `mcp`, so a tool written against
#: LangChain alone needs no import of kingfisher to set it.
DATA_MARK = "kingfisher_data"


def artifact_is_data(tool: object) -> bool:
    """Whether the artifact `tool` answers beside its content is data for the model: an MCP
    tool's, which LangChain marks `metadata["mcp"]`, or a pair's that sets `DATA_MARK`.

    Any other artifact is for the deployment's own code, as LangChain defines it: an exit
    code, a pydantic model, a retriever's `Document`s.
    """
    metadata = getattr(tool, "metadata", None) or {}
    if "mcp" in metadata:
        return True
    return getattr(tool, "response_format", None) == PAIR and metadata.get(DATA_MARK) is True


#: The fields each MCP content piece must carry, by its `type`, all of them strings.
_REQUIRED: Mapping[str, tuple[str, ...]] = {
    "text": ("text",),
    "image": ("data", "mimeType"),
    "audio": ("data", "mimeType"),
    "resource_link": ("uri",),
    "resource": (),
}


class ToolResult[T]:
    """A tool's answer: `content` for the model, `structured_content` for whoever reads data.

    `content` is a string, short for one text piece, or a list of MCP content pieces as
    plain dicts under MCP's own field names. `structured_content` is a dict JSON can write,
    or `None`.

    `T` names the shape the data has, as `ToolResult[Sales]`, and nothing checks the data
    against it yet. A plain class rather than a dataclass, so pydantic renders it as no
    shape at all to `eval`'s programs, which are handed `content`, never these two fields.
    """

    __slots__ = ("content", "structured_content")

    content: str | list[dict[str, Any]]
    structured_content: dict[str, Any] | None

    def __init__(
        self,
        content: str | Sequence[Mapping[str, Any]],
        structured_content: dict[str, Any] | None = None,
    ) -> None:
        self.content = content if isinstance(content, str) else _pieces(content)
        self.structured_content = _writable(structured_content)

    def __repr__(self) -> str:
        return (
            f"ToolResult(content={self.content!r}, "
            f"structured_content={self.structured_content!r})"
        )


def _writable(data: object) -> dict[str, Any] | None:
    """`data` if JSON can write it as an object, refused on the tool's first run if not."""
    if data is None:
        return None
    if not isinstance(data, dict):
        msg = (
            f"ToolResult structured_content must be a dict or None, not "
            f"{type(data).__name__} -- wrap a list or a value as {{'result': ...}}"
        )
        raise TypeError(msg)
    try:
        # `allow_nan=False`: Python writes `NaN`, which no JSON reader takes back.
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError) as exc:
        msg = f"ToolResult structured_content cannot be written as JSON -- {exc}"
        raise ValueError(msg) from exc
    return data


def _pieces(content: object) -> list[dict[str, Any]]:
    """`content` as a list of MCP pieces, each checked for what converting it reads."""
    if not isinstance(content, (list, tuple)):
        msg = (
            f"ToolResult content must be a string or a list of MCP content pieces, not "
            f"{type(content).__name__}"
        )
        raise TypeError(msg)
    return [_piece(one, at) for at, one in enumerate(content)]


def _piece(piece: object, at: int) -> dict[str, Any]:
    where = f"ToolResult content[{at}]"
    if not isinstance(piece, Mapping):
        msg = f"{where} is {type(piece).__name__}, not an MCP content piece (a dict)"
        raise TypeError(msg)
    kind = piece.get("type")
    if not isinstance(kind, str) or kind not in _REQUIRED:
        msg = (
            f"{where} has type {kind!r}, which is not an MCP content piece -- write one "
            f"of {', '.join(map(repr, _REQUIRED))}"
        )
        raise ValueError(msg)
    _strings(piece, _REQUIRED[kind], where=where)
    if kind == "resource":
        _resource(piece.get("resource"), where=f"{where}['resource']")
    return dict(piece)


def _resource(resource: object, *, where: str) -> None:
    if not isinstance(resource, Mapping):
        msg = f"{where} must be a dict holding uri and text or blob"
        raise TypeError(msg)
    _strings(resource, ("uri",), where=where)
    if ("text" in resource) == ("blob" in resource):
        msg = f"{where} must hold exactly one of text and blob"
        raise ValueError(msg)
    if "text" in resource:
        _strings(resource, ("text",), where=where)
        return
    # LangChain cannot build a block of base64 with no type to say what it holds.
    _strings(resource, ("blob", "mimeType"), where=where)


def _strings(piece: Mapping[str, Any], fields: Sequence[str], *, where: str) -> None:
    for field in fields:
        if not isinstance(piece.get(field), str):
            msg = f"{where} needs {field!r} as a string, and has {piece.get(field)!r}"
            raise TypeError(msg)


def blocks(content: str | list[dict[str, Any]]) -> str | list[Any]:
    """MCP pieces as the LangChain content blocks the model is handed.

    LangChain's own mapping, from `langchain.mcp`, over dicts. A string stays a string, so
    a `ToolResult` of text reaches the model exactly as returning that text does.
    """
    if isinstance(content, str):
        return content
    return [_block(piece) for piece in content]


def _block(piece: Mapping[str, Any]) -> Any:  # noqa: PLR0911 -- a return per row of the mapping
    # Deferred: a tool file imports this module, and the command loads those before it
    # knows whether it runs an agent at all.
    from langchain_core.messages.content import (  # noqa: PLC0415
        create_file_block,
        create_image_block,
        create_text_block,
    )

    kind = piece["type"]
    if kind == "text":
        return create_text_block(text=piece["text"])
    if kind == "image":
        return create_image_block(base64=piece["data"], mime_type=piece["mimeType"])
    if kind == "audio":
        # A file block, not LangChain's audio block: a tool result holding an `audio` block
        # is made one JSON string, base64 and all, before any model or middleware sees it.
        return create_file_block(base64=piece["data"], mime_type=piece["mimeType"])
    if kind == "resource_link":
        mime = piece.get("mimeType") or None
        if mime and mime.startswith("image/"):
            return create_image_block(url=piece["uri"], mime_type=mime)
        return create_file_block(url=piece["uri"], mime_type=mime)
    resource = piece["resource"]
    if "text" in resource:
        return create_text_block(text=resource["text"])
    mime = resource["mimeType"]
    if mime.startswith("image/"):
        return create_image_block(base64=resource["blob"], mime_type=mime)
    return create_file_block(base64=resource["blob"], mime_type=mime)
