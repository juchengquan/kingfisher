"""How a recorded result is written down: a row's arguments, summary and size, and the
id the result ends with in what the model is handed."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, get_args

from deepagents.backends.protocol import FileOperationError

from kingfisher.core.logged import raised
from kingfisher.core.session.store import ENTRY_ID

if TYPE_CHECKING:
    from kingfisher.core.result import LedgerEntry

#: How much of one argument, and of a result's first line, a row keeps.
ARG_LIMIT = 60
LINE_LIMIT = 100

_KB = 1024

#: An attachment's kind, as one and as several.
_KINDS = {"image": ("an image", "images"), "PDF": ("a PDF", "PDFs"), "file": ("a file", "files")}


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def arguments(args: Mapping[str, Any]) -> str:
    """Each argument as `name=value`. `repr` keeps a value on one line and a string
    in its quotes, so `path='/inputs/a b.csv'` reads as one argument.
    """
    return " ".join(f"{name}={_cut(repr(value), ARG_LIMIT)}" for name, value in args.items())


def text_of(content: str | Sequence[Any]) -> str:
    """A result's text, its text blocks a line each: LangChain's `.text` runs them
    together, so a heading and the line under it would be saved as one."""
    if isinstance(content, str):
        return content
    return "\n".join(
        one if isinstance(one, str) else one["text"]
        for one in content
        if isinstance(one, str) or (one.get("type") == "text" and isinstance(one.get("text"), str))
    )


def summary(tool: str, args: str, text: str, blocks: Sequence[Mapping[str, Any]] = ()) -> str:
    """The tool, its arguments and the first line of what it returned, then any of the
    result's `blocks` its saved copy, which is `text` alone, left out.
    """
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    called = f"{tool} {args}" if args else tool
    said = f"{called} -- {_cut(first, LINE_LIMIT)}" if first else called
    left = _not_kept([one for one in blocks if one.get("type") != "text"])
    return f"{said} ({left})" if left else said


def _not_kept(attached: Sequence[Mapping[str, Any]]) -> str:
    """The attachments a saved copy left out, by kind and size, or `""` for none."""
    if not attached:
        return ""
    kinds = {_kind(one) for one in attached}
    known = [size for one in attached if (size := _inline_bytes(one)) is not None]
    # A total of some of them would understate the rest.
    of = ""
    if len(known) == len(attached):
        of = f" of {readable_size(sum(known))}{' in all' if len(attached) > 1 else ''}"
    if len(attached) == 1:
        return f"text only; {_KINDS[kinds.pop()][0]}{of} was not kept"
    many = _KINDS[kinds.pop()][1] if len(kinds) == 1 else "attachments"
    return f"text only; {len(attached)} {many}{of} were not kept"


def _kind(block: Mapping[str, Any]) -> str:
    mime = str(block.get("mime_type") or "")
    if block.get("type") == "image" or mime.startswith("image/"):
        return "image"
    return "PDF" if mime == "application/pdf" else "file"


def _inline_bytes(block: Mapping[str, Any]) -> int | None:
    """What a block carries in base64, or `None` for one held elsewhere, by URL or id."""
    data = block.get("base64")
    return None if data is None else len(data) * 3 // 4


def readable_size(size: int) -> str:
    """Bytes under a KB, the nearest KB under an MB, and MB to a tenth.

    The unit is chosen after rounding, so a size just short of an MB never reads as
    1024 KB.
    """
    if size < _KB:
        return f"{size} B"
    if (kb := (size + _KB // 2) // _KB) < _KB:
        return f"{kb} KB"
    return f"{size / (_KB * _KB):.1f} MB"


def stamp(number: str) -> str:
    """A result's id as the last line of what the model is handed."""
    return f"\n[{number}]"


#: What `stamp` writes, as a pattern a longer one may end in.
STAMP_PATTERN = rf"\n\[{ENTRY_ID.pattern}\]"

#: Not `STAMP_PATTERN`: a `FilesystemMiddleware` a deployment puts in place may offload a
#: result to deepagents' stub, which numbers its lines, so the id ends the text, not a line.
_ENDING = re.compile(rf"\[(?P<id>{ENTRY_ID.pattern})\]\s*\Z")


def stamped_id(text: str) -> str | None:
    """The id `text` ends in, or `None` where it ends in none."""
    found = _ENDING.search(text)
    return None if found is None else found.group("id")


def row_handle(row: LedgerEntry, where: str, *, cleared: str = "cleared;") -> str:
    """A recorded result as a handle in place of its text: its row's summary and size,
    then `where` its whole text is now."""
    return f"{row.summary}\n({row.size:,} bytes, {cleared} {where}){stamp(row.id)}"


def expired_handle(row: LedgerEntry) -> str:
    """What an expired result reads as once its text is gone from the conversation."""
    return row_handle(row, f"expired, call {row.tool} again to see it")


#: What the line naming a result's structured data opens with.
DATA = "structured data:"

#: How the name of a result's file of structured data ends.
_STRUCTURED = ".structured.json"

#: What `data_line` writes, as a pattern the text before an id may end in.
_NAMED = re.compile(rf"\n{re.escape(DATA)} [^\n]*{re.escape(_STRUCTURED)}(?: and \d+ more)?\Z")


#: How many of its run's data files a `task` or `eval` result names, counting the rest:
#: a subagent looping over a tool would otherwise add a path a call to the answer.
RUN_DATA_SHOWN = 10


def data_line(own: str | None, run: Sequence[str] = ()) -> str:
    """The line above a result's id naming the files structured data is in: its own, then
    those of the calls the run it answers for recorded, which the agent is told of
    nowhere else this turn; or `""` for none."""
    named = [*([own] if own else []), *run[:RUN_DATA_SHOWN]]
    if not named:
        return ""
    more = f" and {len(run) - RUN_DATA_SHOWN} more" if len(run) > RUN_DATA_SHOWN else ""
    return f"\n{DATA} {', '.join(named)}{more}"


def kept_text(text: str, number: str, size: int) -> bytes | None:
    """What a result's file holds, read back off `text`, the result as the conversation
    has it; `None` where that is not the whole result.

    Checked against the row's `size`, so a preview, or a stub a deployment's
    `FilesystemMiddleware` left, is never filed as the result it stands for.
    """
    mark = stamp(number)
    if not text.endswith(mark):
        return None
    body = text.removesuffix(mark)
    # Not read off the row: an expired row no longer names its data file, and a `task`
    # result's line names its run's. The size decides, and a tool's own text ending in
    # such a line matches it unstripped first.
    for held in (body, _NAMED.sub("", body)):
        if len(content := held.encode("utf-8")) == size:
            return content
    return None


#: deepagents' codes for a refused upload. A backend may answer its own words instead,
#: which can quote what it was handed, so a log never carries them.
_UPLOAD_ERRORS = frozenset(get_args(FileOperationError))


def unfiled(answer: Any) -> str:
    """Why an upload kept nothing, from what it raised or the answer that refused it."""
    if isinstance(answer, BaseException):
        return "raised {} at {}".format(*raised(answer))
    return answer.error if answer.error in _UPLOAD_ERRORS else "the backend refused it"


#: A tool's name may come from an MCP server or a module author, and the file name
#: has to be one path segment however it was spelled.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")


def _named(route: str, number: str, tool: str) -> str:
    segment = _UNSAFE.sub("_", tool).strip("_")[:64] or "tool"
    return f"{route}{number}-{segment}"


def filed_at(route: str, number: str, tool: str, content: bytes) -> str:
    """Where a result is filed: `route`, the tool results folder, and a name led by its
    id, which is what the sweep and a `glob` for the id find it by."""
    try:
        json.loads(content)
    except ValueError:
        return f"{_named(route, number, tool)}.txt"
    return f"{_named(route, number, tool)}.json"


def structured_at(route: str, number: str, tool: str) -> str:
    """Where a result's structured data is saved: beside its text, under the same name,
    so the sweep, a rewind and a `glob` for the id take the two together."""
    return f"{_named(route, number, tool)}{_STRUCTURED}"
