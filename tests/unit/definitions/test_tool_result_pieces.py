"""What MCP content pieces a `ToolResult` takes, and the LangChain blocks each becomes."""

from __future__ import annotations

from typing import Any

import pytest

from kingfisher import ToolResult
from kingfisher.core.definitions.tools.result import blocks

PNG = "iVBORw0KGgo="

#: Each MCP piece and the block LangChain's own `langchain.mcp` mapping makes of it, but
#: for audio, which LangChain refuses.
MAPPING: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "text": (
        {"type": "text", "text": "hi", "annotations": {"audience": ["user"]}},
        {"type": "text", "text": "hi"},
    ),
    "image": (
        {"type": "image", "data": PNG, "mimeType": "image/png"},
        {"type": "image", "base64": PNG, "mime_type": "image/png"},
    ),
    "audio": (
        {"type": "audio", "data": "UklGRg==", "mimeType": "audio/wav"},
        {"type": "file", "base64": "UklGRg==", "mime_type": "audio/wav"},
    ),
    "a link to an image": (
        {"type": "resource_link", "uri": "https://x/a.png", "mimeType": "image/png", "name": "a"},
        {"type": "image", "url": "https://x/a.png", "mime_type": "image/png"},
    ),
    "a link to anything else": (
        {"type": "resource_link", "uri": "https://x/a.csv", "mimeType": "text/csv"},
        {"type": "file", "url": "https://x/a.csv", "mime_type": "text/csv"},
    ),
    "a link of no type": (
        {"type": "resource_link", "uri": "https://x/a"},
        {"type": "file", "url": "https://x/a"},
    ),
    "an embedded text": (
        {"type": "resource", "resource": {"uri": "file:///a.md", "text": "# a"}},
        {"type": "text", "text": "# a"},
    ),
    "an embedded image": (
        {
            "type": "resource",
            "resource": {"uri": "file:///a", "blob": PNG, "mimeType": "image/png"},
        },
        {"type": "image", "base64": PNG, "mime_type": "image/png"},
    ),
    "an embedded file": (
        {
            "type": "resource",
            "resource": {"uri": "file:///a", "blob": "JVBE", "mimeType": "application/pdf"},
        },
        {"type": "file", "base64": "JVBE", "mime_type": "application/pdf"},
    ),
}


@pytest.mark.parametrize("piece", sorted(MAPPING))
def test_each_piece_becomes_langchains_block(piece):
    """A piece handed to the model as something other than what LangChain's own MCP
    adapter hands it, an image link sent as a file. Audio is a file block, since a result
    holding LangChain's `audio` block is made one JSON string, its base64 with it."""
    given, made = MAPPING[piece]

    converted = blocks(ToolResult(content=[given]).content)

    assert [{k: v for k, v in block.items() if k != "id"} for block in converted] == [made]


def test_a_string_is_handed_over_as_the_string():
    """A `ToolResult` of text reaching the model in another shape than returning the text
    itself does."""
    assert blocks(ToolResult(content="three columns").content) == "three columns"


@pytest.mark.parametrize(
    ("content", "said"),
    [
        ([{"type": "video", "data": "x"}], "'video', which is not an MCP content piece"),
        ([{"type": "image", "data": PNG}], "needs 'mimeType'"),
        (
            [{"type": "resource", "resource": {"uri": "file:///a", "blob": "JVBE"}}],
            "needs 'mimeType'",
        ),
        ([{"type": "text", "text": "a"}, "b"], r"content\[1\] is str"),
        ({"type": "text", "text": "a"}, "a string or a list"),
    ],
    ids=["an unknown type", "an image of no type", "a blob of no type", "a string", "one piece"],
)
def test_content_conversion_cannot_read_is_refused_when_built(content, said):
    """A piece the converter cannot read failing as a `KeyError` from inside langchain,
    after the tool ran, rather than naming the piece when the result is built."""
    with pytest.raises((TypeError, ValueError), match=said):
        ToolResult(content=content)
