"""The agent and subagent formats, held to each other.

Each format keeps its own reader, and a field both define has to mean the same thing
in either file. These tests hold the two readers to that.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from kingfisher.core.definitions import documents
from kingfisher.core.definitions.agents import reading as agents
from kingfisher.core.definitions.agents import spec as agent_spec
from kingfisher.core.definitions.agents.spec import KNOWN as AGENT_KNOWN
from kingfisher.core.definitions.agents.spec import AgentError, AgentSpec
from kingfisher.core.definitions.documents import DefinitionText
from kingfisher.core.definitions.fields import SOURCES
from kingfisher.core.definitions.subagents import spec as subagent_spec
from kingfisher.core.definitions.subagents.spec import KNOWN as SUBAGENT_KNOWN
from kingfisher.core.definitions.subagents.spec import SubagentError, SubagentSpec
from tests.conftest import a_subagent

#: Each format as a check needs it: its reader, the keys it defines, the spec it builds.
FORMATS = {
    "agent": (
        lambda text, name: agents.read(DefinitionText(text, Path(name))), AGENT_KNOWN, AgentSpec
    ),
    "subagent": (a_subagent, SUBAGENT_KNOWN, SubagentSpec),
}

#: The module each format's vocabulary and parsing live in, which is the thing
#: `test_every_kind_keeps_its_vocabulary_beside_its_spec` is about.
SPEC_MODULES = {"agent": agent_spec, "subagent": subagent_spec}

SHARED_KEYS = AGENT_KNOWN & SUBAGENT_KNOWN
SHARED_FIELDS = sorted(
    set(AgentSpec.__dataclass_fields__) & set(SubagentSpec.__dataclass_fields__)
)

HEAD = "name: n\ndescription: d\nsystem_prompt: |\n  Go.\n"
REQUIRED = frozenset(yaml.safe_load(HEAD))


def opening(key: str) -> str:
    """Every built-in beside `key`, so a field is read on its own terms: without
    `read_file`, any `skills:` is refused by both formats in one sentence, and agrees."""
    return "" if key == "builtin_tools" else 'builtin_tools: ["*"]\n'

#: Keys a definition writes that reach the spec through a *derived* field
#: instead of one named after them. `model:` is read into `wanted`, which is the
#: derived field the resolution works on, so it has no field of its own.
#:
#: Here rather than in either format because only this test needs it, and a
#: constant defined for a test is what `test_nothing_is_defined_for_tests_alone`
#: exists to refuse.
FOLDED_INTO = {"model": "wanted"}


#: The fields every definition must carry, and the value each is given where a rule is
#: not blanking or dropping it.
FULL = {"name": "n", "description": "d", "system_prompt": "Go."}


def _as_document(written: Mapping[str, str]) -> str:
    """Only the keys given, with the prompt as a literal block.

    Built key by key rather than dumped from a dict so a rule can leave one out, and
    the prompt written `|` because a plain scalar is refused on its own -- that refusal
    would stand in for the one being measured.
    """
    lines = [
        f"system_prompt: |\n  {value}" if key == "system_prompt" else f"{key}: {value}"
        for key, value in written.items()
    ]
    return "\n".join(lines) + "\n"


def _a_build(model, tools):
    """Never called: `declared` only checks that `build` can be."""
    return object()


def _agent_document(written: Mapping[str, str]) -> AgentSpec:
    return agents.read(DefinitionText(_as_document(written), Path("a.yaml")))


def _subagent_document(written: Mapping[str, str]) -> SubagentSpec:
    return a_subagent(_as_document(written), "s.yaml")


def _portable_declaration(written: Mapping[str, str]) -> SubagentSpec:
    return subagent_spec.declared(dict(written), "p.py")


def _compiled_declaration(written: Mapping[str, str]) -> SubagentSpec:
    return subagent_spec.declared({**written, "build": _a_build}, "c.py")


#: Every reader a definition enters through, with the fields it must carry and the error
#: it raises. Four, where `FORMATS` above has the two documents: a subagent may also be
#: declared in Python, with a `build` or without. The compiled one takes no
#: `system_prompt` -- its instruction is inside the graph it brings, so the key is
#: refused rather than required -- and it is where the check went missing: it refused a
#: *missing* `name` and accepted a blank one, which the three beside it refused.
READERS = {
    "agent document": (_agent_document, ("name", "description", "system_prompt"), AgentError),
    "subagent document": (
        _subagent_document,
        ("name", "description", "system_prompt"),
        SubagentError,
    ),
    "portable declaration": (
        _portable_declaration,
        ("name", "description", "system_prompt"),
        SubagentError,
    ),
    "compiled declaration": (_compiled_declaration, ("name", "description"), SubagentError),
}


def _cases() -> list[tuple[str, str]]:
    """Every reader paired with each field it requires."""
    return [(name, field) for name, (_r, required, _e) in READERS.items() for field in required]


@pytest.mark.parametrize(("reader", "field_name"), _cases())
def test_a_required_field_present_but_blank_is_refused(reader, field_name):
    """Written and left empty is a different mistake from never written, and every reader
    has to say so -- otherwise a definition is built around a field nothing filled.

    Driven over all four because of the compiled declaration: it checked presence alone,
    so `{"name": "", "description": "", "build": f}` was accepted where the portable
    reader in the same file refused exactly that. deepagents was handed a subagent with
    no name to dispatch on and no description for the parent model to choose on, and
    `kingfisher list` exited zero over a line reading `(surveyor.py)  [compiled] — `.
    """
    read, required, error = READERS[reader]
    written = {key: FULL[key] for key in required} | {field_name: ""}

    with pytest.raises(error, match="empty"):
        read(written)


@pytest.mark.parametrize(("reader", "field_name"), _cases())
def test_a_required_field_never_written_is_refused_as_missing(reader, field_name):
    """The other half, worded differently on purpose: "missing" sends somebody looking
    for a line they can see they wrote, which is the wrong hunt.
    """
    read, required, error = READERS[reader]
    written = {key: FULL[key] for key in required if key != field_name}

    with pytest.raises(error, match="missing"):
        read(written)


@pytest.mark.parametrize("reader", sorted(READERS))
def test_every_reader_accepts_a_definition_with_nothing_wrong(reader):
    """The control the two rules above need: a reader that refused everything passes both."""
    read, required, _error = READERS[reader]

    assert read({key: FULL[key] for key in required}).name == "n"


@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_neither_kind_can_be_built_without_saying_what_it_instructs_with(kind):
    """A default on `SpecBase.system_prompt` and the whole suite stays green.

    Measured, on the commit that put the field there: adding `= ""` back to the base
    makes a promptless agent constructible -- the second way in that field's comment
    exists to refuse, "a spec built in code saying what no file may say" -- and 1959
    tests pass anyway. `parse` refuses a *document* that omits it and always did; this
    is the other door, and nothing was watching it.

    A subagent is held to the same thing for a different reason: a compiled one says
    `system_prompt=""` out loud, so `__post_init__` can tell "brought a graph" from
    "said nothing", which it cannot do if the field defaults.
    """
    _, _, spec = FORMATS[kind]

    with pytest.raises(TypeError, match="system_prompt"):
        # The omission is the subject, so `ty` reporting it is the check agreeing
        # rather than a fault -- and it reports it once per format, which is why the
        # suppression sits on the call rather than on the file.
        spec(name="x", description="d")  # ty: ignore[missing-argument]


@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_every_kind_keeps_its_vocabulary_beside_its_spec(kind):
    """One concept reachable by two paths, which is what this file exists to stop --
    and it was true of this file. `AGENT_KNOWN` came from `core.definitions.agents.spec` while the
    subagent's came from `core.definitions.subagents.reading`, so the two formats were held to each
    other through modules that did not correspond.

    Asserted rather than merely achieved: a move with no behaviour change is held by
    nothing, so without this the arrangement drifts back and the suite stays green.
    """
    module = SPEC_MODULES[kind]

    assert hasattr(module, "KNOWN"), f"{kind}: the vocabulary belongs beside the spec"
    assert hasattr(module, "parse"), f"{kind}: mapping-to-spec belongs beside the spec"


@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_the_known_set_matches_the_spec_it_builds(kind):
    """Two lists that must agree, in both directions.

    Asked of both formats. Only the subagent's used to be, so `AgentSpec` never marked
    which of its fields no file writes, and nothing would have noticed a key it
    accepted and never read.
    """
    _, known, spec = FORMATS[kind]
    fields_by_name = spec.__dataclass_fields__
    written = {
        name for name, f in fields_by_name.items() if not f.metadata.get("derived")
    }

    assert written | set(FOLDED_INTO) == known

    for key, target in FOLDED_INTO.items():
        assert key not in fields_by_name, f"{key!r} has a field, so it is not folded"
        assert fields_by_name[target].metadata.get("derived"), (
            f"{key!r} claims to fold into {target!r}, which is not a derived field"
        )


#: One document per way of writing the fields both formats define, some read and
#: some refused. `model: [gpt-5, claude-4]` is the one with a history: the fix
#: refusing a list there reached the subagent reader alone, and the agent's went on
#: turning the list into a string.
DOCUMENTS = {
    "nothing optional": HEAD,
    "every shared field, as a list": HEAD + (
        "builtin_tools: [read_file, grep, task]\n"
        "tools: [csv_profile::csv_profile, fetch]\n"
        "skills: [tabular-qa]\n"
        "subagents: [reviewer]\n"
        "middlewares: [audit]\n"
        "model: gpt-5\n"
        "metadata: {owner: data-eng}\n"
        "source_ids: [A, B]\n"
    ),
    "entries with an audience and settings": HEAD + (
        "builtin_tools: [read_file]\n"
        "tools:\n  - name: fetch\n  - csv_profile\n"
        "skills:\n  - name: tabular-qa\n    source_ids: [B]\n"
        "subagents: [reviewer]\n"
        "middlewares:\n  - name: audit\n    settings: {limit: 3}\n"
    ),
    "a tools entry with an audience": HEAD + "tools:\n  - name: fetch\n    source_ids: [A]\n",
    "a subagents entry with an audience": HEAD + (
        "subagents:\n  - name: reviewer\n    source_ids: [A]\n"
    ),
    "the star, where both take it": HEAD + (
        'builtin_tools: ["*"]\ntools: ["*"]\nmiddlewares: ["*"]\nsource_ids: ["*"]\n'
    ),
    "an audience needing two names": HEAD + "source_ids: [{finance, senior}, A]\n",
    "several models": HEAD + "model: [gpt-5, claude-4]\n",
    "a number where names go": HEAD + "tools: 3\n",
    "one name twice": HEAD + "tools: [fetch, fetch]\n",
    "an entry key misspelled": HEAD + "tools:\n  - name: fetch\n    sourceids: [A]\n",
    "entries saying they are shared": HEAD + (
        "builtin_tools: [read_file]\n"
        "tools:\n  - name: fetch\n    source: shared\n"
        "skills:\n  - name: tabular-qa\n    source: shared\n    source_ids: [A]\n"
    ),
    "a source that is neither": HEAD + "tools:\n  - name: fetch\n    source: private\n",
    "settings that are not a mapping": HEAD + (
        "middlewares:\n  - name: audit\n    settings: 3\n"
    ),
    "metadata that is not a mapping": HEAD + "metadata: [owner]\n",
    "subagents named and no task to call them with": HEAD + (
        "builtin_tools: [read_file]\nsubagents: [reviewer]\n"
    ),
    "skills named and no read_file to open them with": HEAD + (
        "builtin_tools: [grep]\nskills: [tabular-qa]\n"
    ),
    "a blank description": "name: n\ndescription: ''\nsystem_prompt: |\n  Go.\n",
    "no description": "name: n\nsystem_prompt: |\n  Go.\n",
    "a prompt that reflows": "name: n\ndescription: d\nsystem_prompt: Go.\n",
}


def _outcome(kind: str, text: str) -> tuple[str, object]:
    """What one format made of a document: the shared fields it read, or its refusal."""
    read, _, _ = FORMATS[kind]
    try:
        built = read(text, "n.yaml")
    except (AgentError, SubagentError) as refused:
        return "refused", str(refused)
    return "read", {name: getattr(built, name) for name in SHARED_FIELDS}


def test_a_shared_field_reads_the_same_in_either_file():
    """A fix, a default or a refusal that reaches one reader and not the other."""
    # Every document is compared before anything is asserted, so one run names all of
    # them that disagree rather than stopping at the first.
    parted = {}
    for label, text in sorted(DOCUMENTS.items()):
        agent, subagent = _outcome("agent", text), _outcome("subagent", text)
        if agent != subagent:
            parted[label] = (agent, subagent)

    assert not parted, f"the two readers disagree on {parted}"


def test_the_documents_read_every_field_both_formats_define():
    """A shared field no document writes is absent from both specs, and two readers that
    each ignore it agree perfectly. Counted over the documents that are *read*, because
    one refused before reaching a key never compares it.
    """
    read = [
        yaml.safe_load(text)
        for text in DOCUMENTS.values()
        if _outcome("agent", text)[0] == "read"
    ]
    written = set().union(*read)

    unwritten = sorted(SHARED_KEYS - written)
    assert not unwritten, f"no document that is read writes {unwritten}"
    assert len(read) < len(DOCUMENTS), "no document is refused, so no refusal is compared"


#: Where the two formats part on purpose: a subagent refuses `*` for these, and
#: each reason is written beside the field in `core.definitions.subagents.reading`.
PART_ON_THE_STAR = frozenset({"skills", "subagents"})


def test_the_star_is_the_only_place_the_formats_part():
    """Every shared key is tried rather than these two, so a third field that starts
    answering `["*"]` differently -- or one of these that stops -- fails here instead of
    passing as the rule.
    """
    parted = {
        key
        for key in SHARED_KEYS - REQUIRED
        if _outcome("agent", HEAD + opening(key) + f'{key}: ["*"]\n')
        != _outcome("subagent", HEAD + opening(key) + f'{key}: ["*"]\n')
    }

    assert parted == PART_ON_THE_STAR


#: Where the two formats part on an entry's `source`: a subagent has a folder of its
#: own to take a `bundled` entry from, and an agent has none.
PART_ON_THE_SOURCE = frozenset({("tools", "bundled"), ("skills", "bundled")})


def test_bundled_is_the_only_source_the_formats_part_on():
    """Every shared key and every source is tried rather than the two pairs above, so
    a reader that starts taking `bundled` on another field, or an agent that starts
    taking it at all, fails here instead of passing as the rule.
    """
    assert SOURCES, "no sources to try -- this checks nothing"

    def written(key: str, source: str) -> str:
        return HEAD + opening(key) + f"{key}:\n  - name: x\n    source: {source}\n"

    outcomes = {
        (key, source): (
            _outcome("agent", written(key, source)),
            _outcome("subagent", written(key, source)),
        )
        for key in SHARED_KEYS - REQUIRED
        for source in SOURCES
    }
    parted = {pair for pair, (agent, subagent) in outcomes.items() if agent != subagent}

    assert parted == PART_ON_THE_SOURCE
    # Which way, too: two refusals worded differently also part, so a subagent that
    # stopped taking `bundled` would pass the line above on the wording alone.
    for pair in PART_ON_THE_SOURCE:
        agent, subagent = outcomes[pair]
        assert (agent[0], subagent[0]) == ("refused", "read"), pair


# -- what both readers do before either format looks -------------------------


@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_a_document_that_will_not_parse_names_the_file_it_is(kind):
    """"YAML says why; we say which file" is what the refusal is for, and it was the
    one thing both readers agreed on word for word -- asserted by neither. Dropping
    the file name from it left every test that matches on the reason still passing.

    Both kinds here because they are one function now: the reader no longer writes
    this sentence, `documents.fields_of` does.
    """
    read, _known, _spec = FORMATS[kind]
    errors = {"agent": AgentError, "subagent": SubagentError}

    with pytest.raises(errors[kind]) as refused:
        read("name x\ndescription: d\n", "unreadable.yaml")

    assert "unreadable.yaml" in str(refused.value)
    assert "cannot read definition" in str(refused.value)


@pytest.mark.parametrize(
    "written",
    [
        "source_ids: [hr_admin]\nsource_ids: ['*']\n",
        "skills:\n  - name: audit\n    source_ids: [hr_admin]\n    source_ids: ['*']\n",
    ],
    ids=["at the top", "inside an entry"],
)
@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_a_key_written_twice_is_refused_rather_than_the_last_kept(kind, written):
    """`safe_load` kept the last of two, so a second `source_ids: ["*"]` opened a
    definition restricted to hr_admin to everyone without a word."""
    read, _known, _spec = FORMATS[kind]
    errors = {"agent": AgentError, "subagent": SubagentError}

    with pytest.raises(errors[kind]) as refused:
        read(f"name: x\ndescription: d\n{written}system_prompt: |\n  Go.\n", "twice.yaml")

    assert "twice.yaml" in str(refused.value)
    assert "'source_ids' is written twice" in str(refused.value)


def test_a_merge_key_overriding_what_it_merges_is_not_a_repeat():
    """The control: `<<` has no constructor, so a check that built every key refused
    any document using a merge at all."""
    assert documents.load("base: &b {a: 1, c: 3}\nx:\n  <<: *b\n  a: 2\n")["x"] == {
        "a": 2,
        "c": 3,
    }


@pytest.mark.skipif(not yaml.__with_libyaml__, reason="PyYAML built without libyaml")
def test_definitions_are_parsed_by_libyaml_where_pyyaml_has_it(monkeypatch):
    """A loader back on the pure-Python parser, which made every build about twice as slow
    for a downstream that reads its definitions at each worker's start. The prompt check
    parses each file a second time, and stayed on it after #1337 moved the first."""
    assert issubclass(documents._Unrepeated, yaml.CSafeLoader)
    composed, compose = [], yaml.compose

    def spied(text, Loader=yaml.Loader):  # noqa: N803 -- PyYAML's own keyword
        composed.append(Loader)
        return compose(text, Loader=Loader)

    monkeypatch.setattr(yaml, "compose", spied)
    written = DefinitionText("name: x\nsystem_prompt: |\n  Go.\n", Path("x.yaml"))
    documents.fields_of(written, ValueError)

    assert composed == [yaml.CSafeLoader]


@pytest.mark.parametrize("field", ["name", "description", "system_prompt"])
@pytest.mark.parametrize("kind", sorted(FORMATS))
def test_a_required_field_written_as_a_list_or_mapping_is_refused(kind, field):
    """Each was stringified, so a list `system_prompt` reached the model as a Python
    repr of the list. A mapping `system_prompt` is its long form, refused for its key."""
    read, _known, _spec = FORMATS[kind]
    errors = {"agent": AgentError, "subagent": SubagentError}
    fields = {"name": "x", "description": "d", "system_prompt": "|\n  Go."}
    long_form = r"unknown field 'system_prompt\.a'"
    for shape, value in (("list", "\n  - one\n  - two"), ("mapping", "\n  a: 1")):
        written = "".join(
            f"{key}: {value if key == field else text}\n" for key, text in fields.items()
        )
        refused = f"'{field}' is one piece of text, not a {shape}"
        if (field, shape) == ("system_prompt", "mapping"):
            refused = long_form
        with pytest.raises(errors[kind], match=refused):
            read(written, "shaped.yaml")
