"""Every way a catalogue is refused, and whether `doctor` says so.

Five refusals escaped `doctor` at once, and each escaped differently: an agent file
it never looked at, a middleware directory nothing read, a clash that made the command
itself crash, and two definitions naming a tool by a path it had moved from. They were
found by hand. This is what makes the next one fail the build instead.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from kingfisher.cli.health import examine
from kingfisher.core import versions
from kingfisher.core.access.capabilities import CapabilityError
from kingfisher.core.config import ConfigError
from kingfisher.core.definitions.catalogue import Definitions
from tests.conftest import repository_root

SRC = repository_root() / "src" / "kingfisher"

#: The areas a definition is read in. A refusal outside these is something else --
#: a request being narrowed, a port being wired -- and is not what `doctor` promises.
AREAS = ("core/definitions",)

#: `fields.Reader` raises the error class its caller hands it, so what it refuses is
#: the caller's refusal: an agent's or a subagent's is that kind's, and the model
#: catalogue's is not a definition being read at all.
NOT_WALKED = frozenset({"core/definitions/fields.py"})

#: The errors a kind raises. `load` and `require_literal_prompt` raise neither: they
#: take the error class from the caller, which is how two refusals hid from the first
#: version of this rule -- it looked for `raise <Kind>Error` and they raise a parameter.
KIND_ERRORS = frozenset({
    "AgentError", "CapabilityError", "MiddlewareError",
    "SubagentError", "ToolError",
})

AGENT = "name: {name}\ndescription: An agent.\nsystem_prompt: |\n  Do the thing.\n"
SUBAGENT = "name: {name}\ndescription: A subagent.\nsystem_prompt: |\n  Do the thing.\n"
TOOL = (
    "from langchain_core.tools import tool\n\n\n@tool\ndef {n}(x: str) -> str:\n"
    '    """Do {n}."""\n    return x\n\n\nTOOLS = [{n}]\n'
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _root(cfg, kind: str) -> Path:
    return cfg.catalogue_roots[kind]


# -- one catalogue per refusal ----------------------------------------------
#
# Each writes the smallest thing that reaches the refusal it is filed under, and
# `test_a_defect_reaches_the_refusal_it_is_filed_under` is what holds it there: the
# filing is checked against the frame that actually raised, not taken on trust.

def two_agents_of_a_name(cfg):
    _write(_root(cfg, "agents") / "a.yaml", AGENT.format(name="dup"))
    _write(_root(cfg, "agents") / "b.yaml", AGENT.format(name="dup"))


def an_agent_that_will_not_parse(cfg):
    _write(_root(cfg, "agents") / "bad.yaml", "name: [unclosed\n")


def an_agent_that_cannot_call_its_subagents(cfg):
    _write(_root(cfg, "agents") / "a.yaml", AGENT.format(name="a") + "subagents: [s]\n")


def an_agent_gating_tools_as_a_mapping(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt: |\n  Go.\ninterrupt_on: {execute: true}\n",
    )


def an_agent_writing_a_task_description_naming_nobody(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt: |\n  Go.\ndelegation:\n  task_tool: Hand it on.\n",
    )


def a_prompt_written_so_it_reflows(cfg):
    _write(
        _root(cfg, "subagents") / "s.yaml",
        'name: s\ndescription: d\nsystem_prompt: "one line"\n',
    )


def a_prompt_written_long_without_its_text(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt:\n  slots:\n    x:\n      - text: |\n"
        "          Y.\n",
    )


def a_slot_with_two_defaults(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt:\n  text: |\n    {{x}}\n  slots:\n"
        "    x:\n      - text: |\n          Y.\n      - text: |\n          Z.\n",
    )


def a_slot_inside_a_slot(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt:\n  text: |\n    {{x}}\n  slots:\n"
        "    x:\n      - text: |\n          See {{x}}.\n",
    )


def a_prompt_naming_a_slot_nothing_fills(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsystem_prompt: |\n  Use {{figures}}.\n",
    )


def a_slot_keyed_on_a_name_no_lock_uses(cfg):
    _write(
        _root(cfg, "agents") / "a.yaml",
        "name: a\ndescription: d\nsource_ids: [sales_db]\nsystem_prompt:\n  text: |\n"
        "    {{x}}\n  slots:\n    x:\n      - source_ids: [sales_bd]\n        text: |\n"
        "          Y.\n",
    )


def a_tool_module_that_will_not_import(cfg):
    _write(_root(cfg, "tools") / "broken.py", "def (:\n")


MIDDLEWARE = (
    "from langchain.agents.middleware import AgentMiddleware\n\n\n"
    "class {c}(AgentMiddleware):\n    name = {n!r}\n\n\nMIDDLEWARES = [{c}]\n"
)


def two_files_defining_a_middleware_of_a_name(cfg):
    _write(_root(cfg, "middlewares") / "a.py", MIDDLEWARE.format(c="A", n="dup"))
    _write(_root(cfg, "middlewares") / "b.py", MIDDLEWARE.format(c="B", n="dup"))


def a_middleware_that_is_not_one(cfg):
    _write(_root(cfg, "middlewares") / "m.py", "class M:\n    name = 'm'\n\n\nMIDDLEWARES = [M]\n")


def a_bundle_holding_two_definitions(cfg):
    _write(_root(cfg, "subagents") / "s" / "s.yaml", SUBAGENT.format(name="s"))
    _write(_root(cfg, "subagents") / "s" / "t.yaml", SUBAGENT.format(name="t"))


def a_subagent_taking_the_helpers_name(cfg):
    _write(_root(cfg, "subagents") / "ours.yaml", SUBAGENT.format(name="general-purpose"))


def a_subagent_filed_as_yml(cfg):
    _write(_root(cfg, "subagents") / "near.yml", SUBAGENT.format(name="near"))


def a_subagent_that_cannot_open_its_skills(cfg):
    _write(_root(cfg, "subagents") / "s.yaml", SUBAGENT.format(name="s") + "skills: [k]\n")


def a_subagent_listing_the_code_sandbox(cfg):
    _write(
        _root(cfg, "subagents") / "s.yaml",
        SUBAGENT.format(name="s") + "builtin_tools: [read_file, eval]\n",
    )


#: A portable declaration -- no `build`, so kingfisher assembles it -- with one key
#: spliced in. One template rather than a literal per defect: every defect below
#: differs by exactly that key, and separate copies would let all but one drift out
#: of the format while still refusing something.
PORTABLE = (
    "SUBAGENTS = [{{'name': 'p', 'description': 'd', "
    "'system_prompt': 'Go.'{extra}}}]\n"
)

#: The same, with a real tool defined above it to carry.
CARRYING = (
    "from langchain_core.tools import tool\n\n\n"
    "@tool\ndef one(x: str) -> str:\n"
    '    """Do one."""\n    return x\n\n\n'
    "SUBAGENTS = [{{'name': 'p', 'description': 'd', 'system_prompt': 'Go.', "
    "'tools': {tools}}}]\n"
)


def a_compiled_subagent_whose_build_is_not_callable(cfg):
    _write(
        _root(cfg, "subagents") / "c.py",
        "SUBAGENTS = [{'name': 'c', 'description': 'd', 'build': 'nope'}]\n",
    )


def a_portable_subagent_that_cannot_open_its_skills(cfg):
    carried = cfg.workspace / "carried"
    carried.mkdir(parents=True)
    _write(_root(cfg, "subagents") / "p.py", PORTABLE.format(extra=f", 'skills': {str(carried)!r}"))


def a_portable_subagent_carrying_tools_that_are_not_a_list(cfg):
    _write(
        _root(cfg, "subagents") / "p.py",
        PORTABLE.format(extra=", 'tools': 'nope'"),
    )


def a_portable_subagent_whose_skills_are_a_relative_path(cfg):
    _write(
        _root(cfg, "subagents") / "p.py",
        PORTABLE.format(extra=", 'skills': 'skills'"),
    )


def a_portable_subagent_whose_skills_hold_one_another(cfg):
    outer = cfg.workspace / "carried"
    (outer / "inner").mkdir(parents=True)
    _write(
        _root(cfg, "subagents") / "p.py",
        PORTABLE.format(extra=f", 'skills': [{str(outer)!r}, {str(outer / 'inner')!r}]"),
    )


def a_portable_subagent_carrying_one_skill_name_twice(cfg):
    one, two = cfg.workspace / "one", cfg.workspace / "two"
    for directory in (one, two):
        _write(directory / "lookup" / "SKILL.md", "---\nname: lookup\ndescription: d\n---\n")
    _write(
        _root(cfg, "subagents") / "p.py",
        PORTABLE.format(
            extra=f", 'builtin_tools': ['read_file'], 'skills': [{str(one)!r}, {str(two)!r}]"
        ),
    )


def an_agent_naming_one_skill_bare_and_qualified(cfg):
    _write(_root(cfg, "skills") / "audit" / "SKILL.md", "---\nname: audit\ndescription: d\n---\n")
    _write(
        _root(cfg, "agents") / "a.yaml",
        AGENT.format(name="a")
        + "builtin_tools: [read_file]\nskills: [audit, catalogue::audit]\n",
    )


def a_portable_subagent_carrying_a_class(cfg):
    _write(_root(cfg, "subagents") / "p.py", CARRYING.format(tools="[str]"))


def a_portable_subagent_carrying_two_tools_of_a_name(cfg):
    _write(_root(cfg, "subagents") / "p.py", CARRYING.format(tools="[one, one]"))


def a_tool_module_declaring_nothing(cfg):
    _write(_root(cfg, "tools") / "x.py", "X = 1\n")


def a_subagent_module_declaring_a_name_twice(cfg):
    entry = "{'name': 'x', 'description': 'd', 'system_prompt': 'Go.'}"
    _write(_root(cfg, "subagents") / "twice.py", f"SUBAGENTS = [{entry}, {entry}]\n")


def a_tool_module_defining_a_name_twice(cfg):
    _write(
        _root(cfg, "tools") / "twice.py",
        "from langchain_core.tools import tool\n\n\n"
        '@tool("probe")\ndef first(x: str) -> str:\n    """Probe."""\n    return x\n\n\n'
        '@tool("probe")\ndef second(x: str) -> str:\n    """Probe."""\n    return x\n\n\n'
        "TOOLS = [first, second]\n",
    )


def a_tool_spec_giving_a_description_its_tool_ignores(cfg):
    _write(
        _root(cfg, "tools") / "fixed.py",
        "from langchain_core.tools import BaseTool\n\nfrom kingfisher import ToolSpec\n\n\n"
        "class Described:\n    @property\n    def description(self) -> str:\n"
        '        return "Always this."\n\n\n'
        "class Fixed(Described, BaseTool):\n    name: str = 'fixed'\n\n"
        "    def _run(self, x: str) -> str:\n        return x\n\n\n"
        "TOOLS = [ToolSpec(Fixed(), description='Something else.')]\n",
    )


def a_subagent_naming_a_tool_that_moved(cfg):
    _write(_root(cfg, "tools") / "here.py", TOOL.format(n="probe"))
    _write(
        _root(cfg, "subagents") / "s.yaml",
        SUBAGENT.format(name="s") + "tools: [gone.py::probe]\n",
    )


def a_subagent_miscounting_its_own_folder(cfg):
    _write(_root(cfg, "subagents") / "s" / "s.yaml", SUBAGENT.format(name="s"))
    _write(_root(cfg, "subagents") / "s" / "tools" / "t.py", TOOL.format(n="unlisted"))


@dataclass(frozen=True)
class Refusal:
    """One function that refuses a catalogue, and how a person finds out.

    `raises` is checked against the code rather than kept as a note: a refusal added
    to a function already in this table would otherwise inherit an entry written
    about a different one.
    """

    raises: int
    #: A catalogue that reaches it. `None` when no file on disk can.
    defect: Callable[..., None] | None = None
    #: Why nothing on disk reaches it, which is a claim about *when* it fires rather
    #: than about whether it matters.
    unreachable: str = ""


#: Every refusal in the catalogue-reading code. Deny by default: a function that
#: refuses and is not named here fails `test_every_refusal_in_the_catalogue_is_named`,
#: and an entry naming a function that no longer refuses fails it too.
REFUSALS: dict[str, Refusal] = {
    "core/definitions/agents/catalogue.py::LocalAgentRepository._defined": Refusal(
        1, defect=two_agents_of_a_name),
    "core/definitions/agents/spec.py::parse": Refusal(
        1, defect=an_agent_that_cannot_call_its_subagents),
    "core/definitions/agents/spec.py::_gated_tools": Refusal(
        2, defect=an_agent_gating_tools_as_a_mapping),
    "core/definitions/agents/spec.py::_delegation": Refusal(
        2, defect=an_agent_writing_a_task_description_naming_nobody),
    # Raises the error class it was handed, which is how it stayed out of the first
    # version of the rule below.
    # The walk both kinds' definition roots are read by. A subagent catalogue reaches
    # it here because that call passes `skipping` and the agent one does not, so the
    # defect filed covers the shape with the extra branch in it.
    "core/definitions/documents.py::documents_in": Refusal(1, defect=a_subagent_filed_as_yml),
    # Both kinds' readers reach this one: it is everything they do to a document
    # before their own format looks at it. An agent's defect is filed here and a
    # subagent's below, so each kind still drives one refusal in this module.
    "core/definitions/documents.py::fields_of": Refusal(1, defect=an_agent_that_will_not_parse),
    "core/definitions/documents.py::require_literal_prompt": Refusal(
        1, defect=a_prompt_written_so_it_reflows),
    "core/definitions/importing.py::load": Refusal(2, defect=a_tool_module_that_will_not_import),
    "core/definitions/prompts.py::read_prompt": Refusal(
        1, defect=a_prompt_written_long_without_its_text),
    "core/definitions/prompts.py::_slots": Refusal(4, defect=a_slot_with_two_defaults),
    "core/definitions/prompts.py::_entry": Refusal(5, defect=a_slot_inside_a_slot),
    "core/definitions/prompts.py::_refuse_blanks": Refusal(
        2, defect=a_prompt_naming_a_slot_nothing_fills),
    # A function of its own rather than inline in `warm`, whose loop picks the error class:
    # a raise of a loop variable is one this table cannot see, and `doctor` missed it.
    "core/definitions/prompts.py::refuse_unused_names": Refusal(
        1, defect=a_slot_keyed_on_a_name_no_lock_uses),
    # The envelope all three kinds' modules arrive in. A tool catalogue reaches it
    # here because one of them has to; what the other two get from the same two
    # refusals is now the same sentence rather than a near copy of it.
    "core/definitions/importing.py::exported_from": Refusal(
        2, defect=a_tool_module_declaring_nothing
    ),
    "core/definitions/middlewares/catalogue.py::LocalMiddlewareRepository.found": Refusal(
        2, defect=two_files_defining_a_middleware_of_a_name),
    "core/definitions/middlewares/catalogue.py::_refuse_unless_buildable": Refusal(
        2, defect=a_middleware_that_is_not_one),
    "core/definitions/subagents/catalogue.py::LocalSubagentRepository._defined": Refusal(
        1, defect=a_subagent_taking_the_helpers_name),
    "core/definitions/subagents/catalogue.py::LocalSubagentRepository.bundles": Refusal(
        1, defect=a_bundle_holding_two_definitions),
    "core/definitions/subagents/catalogue.py::_declared_in": Refusal(
        1, defect=a_subagent_module_declaring_a_name_twice),
    "core/definitions/subagents/spec.py::_carried": Refusal(
        2, defect=a_portable_subagent_carrying_tools_that_are_not_a_list),
    "core/definitions/subagents/spec.py::_portable": Refusal(
        1, defect=a_portable_subagent_that_cannot_open_its_skills),
    "core/definitions/subagents/spec.py::_skills_directory": Refusal(
        3, defect=a_portable_subagent_whose_skills_are_a_relative_path),
    "core/definitions/subagents/spec.py::_skills_directories": Refusal(
        2, defect=a_portable_subagent_whose_skills_hold_one_another),
    "core/definitions/catalogue.py::_one_registry": Refusal(
        2, defect=a_portable_subagent_carrying_one_skill_name_twice),
    # Raises the error class it was handed, agent's or subagent's: an agent's is filed.
    "core/definitions/catalogue.py::refuse_doubled_skill": Refusal(
        1, defect=an_agent_naming_one_skill_bare_and_qualified),
    # Filed on the build rather than on a missing name, which is what it used to be:
    # an entry with no `build` is now a portable declaration rather than a compiled
    # one missing a key, so the old defect reaches `_portable` and never gets here.
    "core/definitions/subagents/spec.py::declared": Refusal(
        2, defect=a_compiled_subagent_whose_build_is_not_callable),
    "core/definitions/subagents/spec.py::parse": Refusal(
        1, defect=a_subagent_that_cannot_open_its_skills),
    "core/definitions/subagents/spec.py::_refuse_the_sandbox": Refusal(
        1, defect=a_subagent_listing_the_code_sandbox),
    "core/definitions/tools/catalogue.py::CarriedTools.found": Refusal(
        1, defect=a_portable_subagent_carrying_two_tools_of_a_name),
    "core/definitions/tools/catalogue.py::LocalToolRepository.found": Refusal(
        1, defect=a_tool_module_defining_a_name_twice),
    "core/definitions/tools/catalogue.py::_refuse_untoollike": Refusal(
        2, defect=a_portable_subagent_carrying_a_class),
    "core/definitions/tools/catalogue.py::_as_named": Refusal(
        3, defect=a_tool_spec_giving_a_description_its_tool_ignores),
    "core/definitions/tools/spec.py::Offering.refuse_moved": Refusal(
        1, defect=a_subagent_naming_a_tool_that_moved),
    "core/definitions/subagents/rules.py::refuse_miscounted": Refusal(
        1, defect=a_subagent_miscounting_its_own_folder),
    # The four a file on disk cannot reach. Each was measured the same way the others
    # were -- by writing the defect and watching a catalogue accept it -- rather than
    # reasoned about, because "nothing can reach this" is the claim in this table
    # most likely to be wrong and least likely to be noticed.
    "core/definitions/skills/registry.py::SkillRegistry.resolve": Refusal(
        3, unreachable="a grant naming a skill two sources both offer, which is a request"),
    "core/definitions/subagents/rules.py::refuse_cycles": Refusal(
        1, unreachable="asked in `activated_subagents`, over the set a request "
                       "activates rather than over a file on disk"),
    "core/definitions/subagents/rules.py::refuse_two_of_a_name": Refusal(
        1, unreachable="two of a name coexist in a catalogue on purpose; it is an agent "
                       "holding both that is refused, which is a request"),
    "core/definitions/tools/spec.py::Offering.refuse_unknown": Refusal(
        1, unreachable="a request naming a tool the definitions do not offer"),
}


def _refusals_in(path: Path, found: dict[str, int]) -> None:
    """Every function in one file that raises a kind's error, and how often.

    Counts a `raise` of a name the function was *given* -- whether handed as the class
    itself or as a field of something handed -- as well as one it names, so a refusal
    that takes its error class from the caller cannot slip past. Three of them did,
    each in one of those two ways, until this was written to look for both.
    """

    def walk(node: ast.AST, stack: list[str], params: dict[str, set[str]]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                inner = [*stack, child.name]
                taken = {a.arg for a in child.args.args + child.args.kwonlyargs}
                walk(child, inner, {**params, ".".join(inner): taken})
            elif isinstance(child, ast.ClassDef):
                walk(child, [*stack, child.name], params)
            elif isinstance(child, ast.Raise):
                raised = getattr(child.exc, "func", None)
                # `raise declares.error(msg)` as well as `raise error(msg)`: an
                # envelope carrying the kind's error class is still a class the
                # function was handed, and reading only `.id` counted it as no
                # refusal at all -- which is how the first two hid.
                callee = getattr(raised, "id", None) or getattr(
                    getattr(raised, "value", None), "id", None
                )
                handed = callee is not None and any(
                    callee in params.get(".".join(stack[: index + 1]), set())
                    for index in range(len(stack))
                )
                if callee in KIND_ERRORS or handed:
                    key = f"{path.relative_to(SRC).as_posix()}::{'.'.join(stack)}"
                    found[key] = found.get(key, 0) + 1
            else:
                walk(child, stack, params)

    walk(ast.parse(path.read_text(encoding="utf-8")), [], {})


def _refusals_in_the_code() -> dict[str, int]:
    """The whole of it, over the areas a definition is read in."""
    found: dict[str, int] = {}
    for area in AREAS:
        root = SRC / area
        # `rglob` under a path that moved finds nothing, so the refusals there drop
        # out of the count and "delete them" is what the failure then advises.
        assert root.exists(), f"{area} is not in the tree, so nothing in it is read"
        for path in [root] if root.is_file() else sorted(root.rglob("*.py")):
            if path.relative_to(SRC).as_posix() not in NOT_WALKED:
                _refusals_in(path, found)
    return found


def _raised_by(exc: BaseException) -> str:
    """The last frame inside the package, as this table keys them."""
    frame, deepest = exc.__traceback__, None
    while frame is not None:
        code = frame.tb_frame.f_code
        if f"{SRC}/" in code.co_filename:
            deepest = (code.co_filename.split(f"{SRC}/")[1], code.co_qualname)
        frame = frame.tb_next
    assert deepest is not None, "nothing in the package raised it"
    return f"{deepest[0]}::{deepest[1]}"


def _errors_that_can_occur(paths: list[Path] | None = None) -> set[str]:
    """Every error class something in the package actually produces.

    A `raise` of it, or it handed to somebody who raises what they are given --
    `load`, `fields_of`, `documents_in` and `require_literal_prompt` all take the
    class from their caller, so looking only for `raise` would miss four kinds.
    """
    import ast

    trees = [ast.parse(p.read_text(encoding="utf-8")) for p in paths or sorted(SRC.rglob("*.py"))]
    # Where each function that takes the class it raises takes it positionally. Any
    # other call is not one: `suppress(ToolError)` names an error and produces none.
    raises_its = {
        node.name: [a.arg for a in [*node.args.posonlyargs, *node.args.args]].index("error")
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and "error" in [a.arg for a in [*node.args.posonlyargs, *node.args.args]]
    }

    found: set[str] = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise):
                name = getattr(getattr(node.exc, "func", None), "id", None)
                if name:
                    found.add(name)
            elif isinstance(node, ast.Call):
                for word in node.keywords:
                    if word.arg == "error" and isinstance(word.value, ast.Name):
                        found.add(word.value.id)
                callee = getattr(node.func, "id", getattr(node.func, "attr", None))
                at = raises_its.get(callee)
                if at is not None and at < len(node.args) and isinstance(node.args[at], ast.Name):
                    found.add(node.args[at].id)
    return found


def test_every_error_this_table_names_can_actually_happen():
    """An error class nothing produces is a promise the package cannot keep.

    `SkillError` was one for eight days: exported as an error a caller must tell
    apart, listed among the command's refusals, and raised nowhere after the reader
    that raised it went with the upload path. The export rules hold the table
    against `__all__` and neither asks whether a published error can occur, which is
    how it survived being consistently exported.
    """
    produced = _errors_that_can_occur()

    assert produced, "nothing was parsed, so this asserts nothing"
    impossible = sorted(KIND_ERRORS - produced)
    assert not impossible, (
        f"{impossible} are named here and raised by nothing -- delete the class, or "
        "the table is describing a refusal that cannot happen"
    )


def test_an_error_only_suppressed_is_not_one_that_happens(tmp_path):
    """`suppress(ToolError, ...)` counted as producing `ToolError`, so it outlived its raises.

    Both directions: the package raises every error the table names, so the rule above
    passes whether or not it can tell.
    """
    module = tmp_path / "reading.py"
    module.write_text(
        "def fields_of(definition, error):\n    raise error(definition)\n\n"
        "def read(definition):\n"
        "    with suppress(SuppressedError, OSError):\n"
        "        return fields_of(definition, HandedError)\n"
        "    raise RaisedError()\n",
        encoding="utf-8",
    )

    named = {"SuppressedError", "HandedError", "RaisedError"}
    assert _errors_that_can_occur([module]) & named == {"HandedError", "RaisedError"}


def test_every_refusal_in_the_catalogue_is_named():
    """A refusal added without an entry, or an entry outliving its refusal."""
    in_code = _refusals_in_the_code()
    assert in_code, "no refusals found at all, so this rule is about nothing"

    missing = sorted(set(in_code) - set(REFUSALS))
    assert not missing, (
        f"{missing} refuse a catalogue and are not in REFUSALS — add an entry saying "
        "which broken catalogue reaches it, or why none can"
    )
    gone = sorted(set(REFUSALS) - set(in_code))
    assert not gone, f"{gone} are in REFUSALS and refuse nothing any more; delete them"


def test_each_entry_counts_the_refusals_it_covers():
    """So a refusal added to a function already here inherits an entry written about
    a different one, and nothing says so.
    """
    in_code = _refusals_in_the_code()
    wrong = {
        key: (entry.raises, in_code[key])
        for key, entry in REFUSALS.items()
        if entry.raises != in_code.get(key)
    }
    assert not wrong, (
        f"{wrong} say (named, actual) — check `doctor` still reports the new one, "
        "then update the count"
    )


@pytest.mark.parametrize(
    "key", sorted(k for k, v in REFUSALS.items() if v.defect is not None)
)
def test_a_defect_reaches_the_refusal_it_is_filed_under(key, cfg):
    """The filing, checked rather than trusted.

    A defect that quietly stopped reaching its refusal would leave the rule below
    passing on a different failure entirely -- which is most of what these entries
    claim, and none of it is visible from the message.
    """
    defect = REFUSALS[key].defect
    assert defect is not None, "the parametrize above selects on this"
    defect(cfg)

    with pytest.raises(Exception) as caught:
        Definitions.from_config(cfg).warm()

    assert _raised_by(caught.value) == key


@pytest.mark.parametrize(
    "key", sorted(k for k, v in REFUSALS.items() if v.defect is not None)
)
def test_doctor_fails_on_every_refusal_a_file_can_reach(key, cfg):
    """The promise: `doctor` exiting zero means nothing in the catalogue will break.

    Driven against each broken catalogue rather than asserted about the checks,
    because what matters is the exit code somebody gates on and not which check
    happens to carry the message. Failed by a row of its own, though: the `startup`
    row below fails every one of these, and says only what startup says.
    """
    defect = REFUSALS[key].defect
    assert defect is not None, "the parametrize above selects on this"
    defect(cfg)

    failed = [check.name for check in examine(cfg) if check.verdict == "fail"]

    assert failed, "doctor exits 0 on a catalogue startup refuses"
    assert "startup" not in failed, "only the backstop caught it: write a row that names it"


PLANTED = "a refusal no row knows"


def _planted_in_warm(cfg, monkeypatch) -> None:
    warm = Definitions.warm

    def refusing(definitions: Definitions) -> Definitions:
        warm(definitions)
        raise ConfigError(PLANTED)

    monkeypatch.setattr(Definitions, "warm", refusing)


def _planted_after_warm(cfg, monkeypatch) -> None:
    # Asked only where a tool is offered.
    _write(_root(cfg, "tools") / "echo.py", TOOL.format(n="echo"))

    def refusing(*_: object) -> None:
        # Not `ConfigError`, which startup suppresses here.
        raise CapabilityError(PLANTED)

    monkeypatch.setattr(versions, "builtin_tool_names", refusing)


@pytest.mark.parametrize("plant", [_planted_in_warm, _planted_after_warm])
def test_doctor_fails_on_a_refusal_no_row_names(plant, cfg, monkeypatch):
    """A check written into startup's with no row beside it: startup refuses the folder,
    and `doctor`, asking only its own rows, exited 0 over it.

    Planted, because every refusal a file reaches today has its row, which the table
    above sees to; this is for the one written next. Both halves of startup's check, so
    `doctor` asking `warm` alone fails here, and startup is asked first, so each plant is
    known to reach it.
    """
    plant(cfg, monkeypatch)
    with pytest.raises((ConfigError, CapabilityError), match=PLANTED):
        versions.checked(cfg, Definitions.from_config(cfg))

    failed = [check for check in examine(cfg) if check.verdict == "fail"]

    assert [check.name for check in failed] == ["startup"]
    assert failed[0].detail.endswith(PLANTED)


def test_a_refusal_no_file_can_reach_says_why():
    """The other half of the table, which a green tree cannot show.

    An entry with neither a defect nor a reason is a refusal nobody checked, and it
    would sit here looking like one that had been.
    """
    silent = sorted(
        key
        for key, entry in REFUSALS.items()
        if entry.defect is None and not entry.unreachable.strip()
    )
    assert not silent, f"{silent} have no defect and no reason; one or the other"
