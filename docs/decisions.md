# Decisions

Why the code is shaped the way it is, so that a question already settled does
not get re-argued from scratch. Each entry is a decision and the reason for it.
How the code came to that shape is `git log`, not this page. Where an entry names
a design document, `git log --diff-filter=D -- docs/design/` finds the commit that
removed it, with the full argument intact.

Read this before proposing a change to something listed here. Several of these
were proposed, built, and then reversed -- those are marked, and the reversal is
the most useful thing on the page.

---

Ordered outside-in: what a deployment writes, what a request may do with it, what
a run then meets, the surfaces it is reached through, and last the shape of the
code itself.

| | |
|---|---|
| **What a deployment authors** | [The definition format](#the-definition-format) · [The catalogue](#the-catalogue) · [Agents and delegation](#agents-and-delegation) · [Packaging](#packaging-where-the-definitions-live) |
| **What a request may do** | [Capabilities](#capabilities) · [Source-id access](#source-id-access) · [Models and endpoints](#models-and-endpoints) |
| **What a run meets** | [What a tool returns](#what-a-tool-returns) · [What a turn's tools returned](#what-a-turns-tools-returned) · [Tool failure](#tool-failure) · [Confining the shell](#confining-the-shell) · [Sessions: what persists](#sessions-what-persists-and-where) · [Wiring a store](#wiring-a-store) · [A session is its backend](#a-session-is-its-backend) · [A tool's path is the backend's path](#a-tools-path-is-the-backends-path) |
| **The surfaces** | [The command line](#the-command-line) · [What doctor promises](#what-doctor-promises) · [Where a deployment reads from](#where-a-deployment-reads-from) · [The HTTP service](#the-http-service) |
| **The codebase itself** | [The core and its plugins](#the-core-and-its-plugins) · [The architecture rules](#the-architecture-rules) · [How much a comment says](#how-much-a-comment-says) · [The size of the test suite](#the-size-of-the-test-suite) |
| | [Proposals, and what became of them](#proposals-and-what-became-of-them) |

*Sessions* and *Wiring a store* sit together and are not one section: the first is
what survives a turn, the second is how a deployment names a storage port.

---

## The definition format

**An entry is a name, or a mapping of `name` and what that field lets a name
carry.** `source` for `tools` and `skills`, `settings` for `middlewares`; a
`subagents:` entry is a name alone. One long form, read through one loop, so a reader
who has met one field has met them all. No entry takes `source_ids` -- *Source-id
access* has why.

It replaced a field-level mapping keyed by name, because **that shape could not see a
name written twice.** YAML collapses `{a: X, a: Y}` before any reader runs, so a tool
named twice with two audiences silently lost one -- an access restriction that
disappears without a word, the failure this format exists to prevent. The list form
refuses a duplicate in the shared loop, for every field at once. The mapping also made
the common case pay for the rare one: adding one audience rewrote every entry in the
field. The old form is refused, naming the entry to write. `all_of` is refused as any
mapping with a value is, no longer by name. *(2026-09-03.)*

**`system_prompt` written long fills slots from the caller's grant.** A deployment
needed wording that changes with the sources a caller selected, at a place in the
prompt it chooses. `text` places `{{name}}` blanks and `slots` lists each one's
entries, an entry being an audience and its text: every match sent in file order, the
entry naming none sent only where nothing matched. A field of its own was weighed and
not taken: a `system_prompt` that is text or a mapping is the short-form-and-long-form
shape `skills:` and `middlewares:` entries have, and keeps everything the model is told
by a definition under one key. Text appended at the end is a slot on the last line, so
there is no second mechanism for it.

- **The caller's grant, for every subagent too.** Not what a subagent reaches through
  its own tools: data reaches a subagent as files the agent made, and a CSV pulled from
  `sales_db` is still net of returns when a subagent holding no database tool reads it.
  An unscoped run, whose `None` reaches everything, fills every slot.
- **Cached.** The text depends on the grant alone, and the tool list sent ahead of the
  system prompt already varies with it. Per-turn text cannot be a slot.
- **Every `text` is `|`, a one-line entry too.** Measured with PyYAML: unquoted,
  `text: Revenue #1 is net` loads as `Revenue`, and a value beginning `{` fails to load.
- **Doubled braces are reserved in every prompt**, the short form included: a `{{name}}`
  no slot fills is refused rather than sent as braces. No escape until a definition
  needs one; slots do not nest.
- **A slot keyed on a name no lock uses is refused at startup,** in `warm`, where every
  lock has been read, and `doctor` and `list` fail on it first. Unlike a caller's name,
  which is held and opens nothing, a slot keyed on `sales_bd` is a sentence never sent. A
  slot key is not added to the vocabulary: it would make itself legal. *(2026-10-23.)*

## The catalogue

**Tools and subagents nest; skills stay flat.** A folder is organisation and never
enters a name; a folder with `__init__.py` is one package and the scan stops
there. Skills nest one level and no further, because deepagents lists a skills
source one level deep: a folder under the skills root is a source of its own, and a
skill below that is reported as misplaced. Nesting skills to any depth was measured
and rejected; one level of grouping was accepted the next day, when several parties
had to ship skills into one catalogue. *(2026-08-16, `nested-discovery.md`;
2026-08-17, `skills-from-several-parties.md`.)*

**The catalogue holds paths, not content, one root per kind.** `Definitions.from_roots`
takes a plain mapping rather than an object, and that mapping is library-only -- the
environment names one definitions folder. A `CatalogueSource` protocol and its adapter
were designed in full and cut before building: one implementation is not a seam.
*(2026-08-16, `injectable-catalogue.md`.)*

**Two definitions of one name coexist, and the refusal moves to construction.**
The catalogue keeps both, and what an agent holding two of a name gets depends on
the kind: two subagents are refused, and two tools leave it with neither, which the
run reports. Refusing at load would stop a deployment over a clash no single agent
would ever see, unfixable by anyone who does not own both files. Worked out three
times -- skills got sources, tools got references, subagents came last and failed
hardest. *(2026-08-17, `skills-from-several-parties.md`, `two-tools-called-fetch.md`,
`two-subagents-called-surveyor.md`.)*

**A reference is a selector, and a checked label too.** `vendor_a/fetch.py::fetch`
resolves to one tool, and where a name is unique the path is still checked: a
subagent naming a tool at a path it has moved from stops startup and a subagent's
build, while an agent naming one is reported by `doctor` and `kingfisher list` and
runs with the tool, found by its name. The model never sees a reference -- it is given a flat
`fetch` -- because tool names go to the provider as identifiers and `::` is not
something to put in one. A bare name two folders offer is refused, naming both.
*(2026-08-17, `qualified-tool-references.md`, `two-tools-called-fetch.md`.)*

**One definition naming one dispatch name twice is refused, however it spells it.**
Compared verbatim, `shared.py::shared` beside a bundled `shared` went through and the
bundle silently won over the catalogue file the author named; `a.py::fetch` with
`b.py::fetch`, and `fetch` with `a.py::fetch`, slipped through the same way. Measured
on 2026-10-11, the plain pair as control. All three are refused, naming both spellings,
since "names 'fetch' twice" sends a reader hunting a second `fetch` they did not write.
It is refused at the reader, unlike *Two definitions of one name coexist*, because a
definition naming both owns the problem and can edit the line. **The comparison is
per-field**: a tool dispatches by its flat name, so `tools` compares bare names, while a
skill's identity *is* `source::name` and two parties may both ship a `lookup`, so
`skills` compares as written and leaves bare-against-qualified to the registry, where
ambiguity can be seen. A mutation applying the tools rule to skills reddens a control.
*(2026-10-11, from an architecture review.)*

**A skill's identity is `source::name`**, a folder under the skills root is a
source, and deny rules are built from the path rather than the name.
*(2026-08-17, `skills-from-several-parties.md`.)*

**`unloadable` compares a skill by its own path, not by its name.** By name, a `lookup`
that loaded from `research/` vouched for a broken `legal/lookup`: no `unloadable` line,
`doctor` green, and `legal::lookup` refused with nothing saying why -- in the very case
sources exist for. Measured on 2026-10-11, distinct names as control. The two sides are
spelled differently on purpose, since `ListedSkill.path` already carries a mount's label
and prefixing both makes every mounted skill read as unloadable;
`test_a_broken_skill_in_a_mount_is_reported_under_its_label` asserts the whole tuple
because a membership test passed against that mistake. *(2026-10-11, from an
architecture review.)*

**The skill registry is populated by deepagents' own lister**, which is a private
function with a test pinning it. Two readers of the catalogue used to disagree, so
a caller could activate a skill the agent was never told about. A directory the
agent will not load is reported, not refused.
*(2026-08-17, `skill-registry.md`.)*

**Only `core.definitions.skills.registry` calls it.** An upgrade that moves deepagents'
private listers, sync or async, should mean one edit. The registry wraps both as
`list_skills` and `alist_skills`, which `core.agent.middlewares.narrowing` calls;
`test_only_the_registry_names_the_private_listers` fails if another module names
either, and both are pinned. A listing becomes a `ListedSkill` where it arrives, so its
keys are read in one function; the skills index hands deepagents' own dictionaries back,
because its formatting reads them. *(2026-09-16.)*

**And the repository stopped answering `names`.** Listing directories one level down,
it missed both skills in a source folder and advertised one whose file does not parse.
Listing deeper fixes the first and never the second, because only deepagents' parse
decides what loads: any answer here is the disagreement, so there is none.
`LocalSkillRepository` keeps `root` and `misplaced`, facts about the directory;
`reachable` answers "is anything here?", and the registry answers "which names?".
*(2026-09-21.)*

**A skills directory can be mounted beside the catalogue, as one more folder of it.**
`KINGFISHER_SKILLS_MOUNTS` names `label=path` pairs, each routed at `/skills/<label>/`
and read as a source under its label, so the index, `source::name`, the deny rules and
narrowing learned nothing. It is for a party that cannot write into the catalogue, where
a deploy-time copy went stale; the copy still works for anyone who can make it. A mount
is one source, so it is flat. The label prefix on each registry path is what fails open
if dropped: a deny rule built without it names a path that does not exist. A label
carrying `::` or `/`, a missing mount and overlapping ones are refused before anything
is mounted. Not taken: several peer catalogues, which doubles every question the
registry answers. *(2026-09-25, `several-skills-roots.md`.)*

**With a mount, the shell reads the catalogue through a view.** The prompt teaches one
rule, `/skills/X` is `$KINGFISHER_SKILLS/X`, which a mount has no host path to keep. So
`skills_view` builds a directory of links in `.kingfisher/`, named for what it holds so
a changed catalogue gets a new view rather than a stale one, and renamed into place so a
turn never reads half of one. Old views are not pruned: telling which no running turn
uses costs more than the links. Not taken: a variable per mount, which breaks the one
rule; links an operator places in the catalogue, whose targets the shell is not granted;
and rooting `/skills/` at the view, which leaves the file tools to how upstream's
backend treats a link leaving its root. *(2026-09-25, `several-skills-roots.md`.)*

**Middleware is a definition kind.** `middlewares/*.py` declaring `MIDDLEWARES`,
read like `tools/`, seeded like everything else, and named from a definition in
the long form that already existed. It was the one kind a workspace could not
offer, on the argument that a middleware read out of the workspace would be code
the agent can edit wrapped around the agent that edited it -- true while the
shell could write into a definition root, and false the moment `protected` was
widened to every one of them. The premise moved, so this followed.

**The name comes from the class**, the way a tool's comes from the tool.
`AgentMiddleware.name` is a *property* answering the class's own name, so
`getattr(cls, "name")` is a `str` exactly when a subclass overrode it -- checked rather
than trusted, or the selector would stringify into `<property object at 0x...>`.

**Classes only in a file, where a registry may also hold a zero-argument
factory.** A file is imported once, so an object in `MIDDLEWARES` would be shared by
every graph in the process -- the state leak that makes a cap stop capping. A class does
everything a factory does and takes settings besides. The registry keeps the factory
because a factory can close over a live object, which a file cannot.

**Both sources are merged once, and a name in both is refused.** `build_agent`
resolves the registry before either branch reads it, so an agent and its subagents
select from one mapping. A clash is refused rather than resolved because both sources
belong to one deployment and renaming is available -- unlike a tool clash between two
vendors, which is why that one is qualified instead.

**A deferred `langchain` import**, because the module-level one made nine light
exports heavy at once -- `seed`, `inventory`, `Origins` and the rest pulling the
agent runtime for names that never reach it.

**The shipped pairing had never been built, and did not work.** The agent granted
`call-cap-strict` and `tool-note` while its subagent `sweeper` named
`call-cap-generous`, and an agent's `middlewares:` is the ceiling its subagents are
clamped by. Every test touching the pair had replaced the spec or supplied a registry.
`general`, then `assistant`, granted all three and ran under both caps, the stricter deciding, until
the pair was removed (*The shipped middleware is one summarizer*, below);
`test_assistant_builds_from_the_definitions_alone` still builds it with no registry.
*(2026-09-07.)*

**The kind is `middlewares`, in the plural its four siblings were already in.** The
name was never free to differ: `seeding` walks `DEFINITION_KINDS`, so the folder spells
the field on `Definitions`, which `test_what_the_catalogue_loads_is_accounted_for`
holds equal to the axis on `Capabilities`. One name across five surfaces, so it was
taken as the breaking change it is -- the definition field, the request field,
`Kingfisher(middlewares=...)`, `MIDDLEWARES`, the folder. The folder is the quiet one:
a populated `middleware/` offers nothing, and nothing refuses an older layout.

**The layout names no kind.** `LAYOUT_DIRS` is what is always in the workspace --
`sessions` and `.kingfisher` -- and kind folders are made where the definitions are. A
folder where nothing reads misleads more than a missing one: it looks like the place to
put a definition, and one put there is never loaded. A folder an earlier start left is
kept, since deleting an operator's directory is not the layout's call. *(2026-09-24,
from an architecture review.)*

**The mass noun stays wherever it is still a mass noun.** `middlewares` names the
kind -- a directory, a field, a key, a table row. `LocalMiddlewareRepository`,
`approved_middleware`, `core/agent/kinds/declared_middleware.py` and every sentence
about *a middleware* keep the singular, as `LocalToolRepository` sits behind a kind
called `tools`. *(2026-09-15.)*

**A class may ask the harness for what only the harness knows.** `wants`, beside
`defaults` and `yaml_settable`, names kwargs filled in where the agent is assembled:
`model`, `backend`, `definition`. Not because "no asset can depend on a deployment
object" -- a registered class can always close over one, as `guides/middleware.md`
documents -- but because *this build's* answer is decided per agent and per subagent,
and a `middlewares/` file is imported before any agent exists, so there is no model yet
to capture.

**The set is open and lives at the two call sites.** No constant enumerates it.
Each site in `build_agent` builds a mapping from what it holds, `_instantiate` pulls
out the keys a class named, and a want nothing answers is refused with the site's own
listing. Both sites go through one builder;
`test_both_kinds_are_handed_the_same_things_to_want` catches a second mapping written
inline.

**A wanted key is a name in yaml and an object in Python.** A `model` a definition
writes is resolved -- catalogue lookup, endpoint check, instance -- in `model_named`,
which `model_of` calls too: two copies of those steps, one forgetting the endpoint
check, is a run sent where the caller refused. `backend` and `definition` have no name
a file could carry, so a value written for one is refused, on the class.

**A subagent is handed its own model, not its agent's.** The agent's is the one in scope
where a subagent's middleware is made -- wrong in the direction that costs money, since a
subagent pinned to the cheap model would be compacted by the expensive one.
`with_helpers` builds the subagent's and passes it.

**The example is `compaction.py`, and it runs.** It is the motivating case: handed
`model: "gpt-5"` as a string, langchain's summarizer calls `init_chat_model`, which
infers a provider and reads credentials from the environment, around the catalogue and
the endpoint's `base_url`. Measured: an unset `trigger` never fires, and a backend
reports a failed write by returning one rather than raising. *(2026-09-15. Reversed
2026-10-01, next entry.)*

**Reversed: `compact` as a second summarizer.** Subclassing langchain's
`SummarizationMiddleware` ran it beside deepagents' summarizer, and the two keep
different books: deepagents' records its cutoff as an index into `state["messages"]`;
langchain's rewrites them to a summary and twenty messages. After a rewrite the index
pointed past the end, and on a scripted run the model saw the system prompt and an old
summary for twelve consecutive calls; `test_a_compacted_agent_still_sees_what_it_just_read`
holds it. `Compact` is now deepagents' summarizer in its place, with one clause added to
the trigger: sixty messages, whatever their size. The instance answers to deepagents'
name, so the replacement notice fires by design, and its settings match the summarizer
every other agent runs. Not taken: dropping `compact` from the shipped agents, which
breaks every workspace naming it. *(2026-10-01.)*

**The shipped `general` names its middleware, and does not write the star.**
`middlewares: ["*"]` was argued as safe because a star resolves to nothing where
nothing is registered. *Middleware is a definition kind* made that false: `seed` copies
the examples into `middlewares/`, so a seeded workspace wrapped the first agent a reader
runs in all of them, unannounced -- measured by building it; the star's test used an
empty registry, the one a seeded workspace never has. Naming all four puts what it runs
under in its file and prompt, and a middleware added later does not arrive unasked. The
price: a plain `kingfisher seed` leaves `general` behind, and `--all` brings it. Not
taken: seeding `middlewares/` only under `--all`, which undoes half of *Middleware is a
definition kind* for one line, and a star skipping workspace files, which makes one
registry's two sources mean different things. *(2026-09-16.)*

**The shipped middleware is one summarizer.** `tool-note` repeated what a
deployment's instructions already say, and wrote its line into every result file the
ledger saves. The caps and `sweeper` taught one lesson, that a limit a definition can
set is no limit, which a section of `guides/middleware.md` carries as well as three
files did. What ships is `summarize-by-count`, the only example of `wants`, and now
of a setting a class opens: `messages`, since no count is a failure mode beside
deepagents' size trigger. `compact` was renamed for it: the 2026-10-01 entry's reason
for keeping the name, that dropping it breaks every workspace naming it, does not hold
where nothing keeps backward compatibility. *(2026-10-20.)*

**The definition repositories are internal, and each declares what is read from
it.** `ports.md` listed four as ports to replace, though neither `Definitions` nor the
interfaces were exported. Reads through `getattr` with a default hid behaviour: a
repository without `documents` never pinned a session to its agent, so a later turn
asking for another agent was served, and one without `bundles` dropped a subagent's
carried tools. One implementation is not a seam, so every member a consumer reads is
declared on the reader, and `test_nothing_reads_a_repository_member_with_a_default`
holds it. *(2026-09-16.)*

**Removed with it: skills mounted from a store.** An in-memory store filled from a
repository's `files` let a skill catalogue not be a directory. Once the repositories
were internal, the only ones with no directory were test fakes, so the store and the
no-directory branches went; the shell is always told `$KINGFISHER_SKILLS`.
*(2026-09-17.)*

**One envelope for what a Python module declares.** `TOOLS`, `SUBAGENTS` and
`MIDDLEWARES` were each loaded with the same `getattr` and two refusals, and the copies
had drifted: middleware told an author the type it got and stopped, where the others
said what to write instead. No duplication rule finds that, because the three say it
about different nouns. `core.definitions.importing.Export` carries what differs, and
`exported_from` is the envelope. `test_refusals.py` counts refusals against the parsed
source, so it records that each lives in one place. *(2026-09-18.)*

**One walk for both definition roots.** The two walks differed by the error class and
one `continue`, around a byte-identical `.yml` refusal -- a copy that has not drifted
yet. `documents_in` takes the error class and a `skipping` set, and that set is the
asymmetry: `tools/` and `skills/` under `subagents/` hold a bundle's assets, while under
`agents/` they are ordinary folders. Passed at both sites, an agent under `agents/tools/`
is lost with nothing red; `test_a_folder_called_tools_is_organisation_here_too` holds
that side. *(2026-09-18.)*

**And the union it answers is discriminated once.** Both readers wrote the same five
lines around `decode`, and `fields_of` is those five. Dropping the file name from the
refusal left the suite green, because the table in `test_subagent.py` matched on the
reason only; it is driven for both kinds now. *(2026-09-24.)*

**Both readers take a `DefinitionText`, the text and the file it came from.** A path
alone cannot serve the agent catalogue, which pins the exact document it parsed into a
session: opening the file again for the pin lets an edit between the reads run a
session's first turn on one agent and later turns on another. *(2026-09-24.)*

**A subagent lists what it takes from its own folder, and only that arrives.** Each
`tools:` and `skills:` entry may say `source: shared` (the catalogue, what a plain name
means) or `source: bundled` (the subagent's own folder). When the folder granted by
itself, a file dropped in was granted with no line changing, a rename took everything
away with only a warning, and a descriptive `bundle:` key sat among fields that grant
and granted nothing. Listing as the grant removes all three.

**`bundled` names where the file is, not who may use it.** A label on a file in the
shared `tools/` would make privacy something any definition can put on or take off,
and two subagents claiming one tool would need a rule of their own.

**An unlisted file in a subagent's folder is refused, not ignored.** Every upgrading
deployment has such files, and ignoring them would lose each silently.
`core.definitions.subagents.rules.miscounted` compares list and folder both ways, `warm`
refuses, `doctor` fails on `bundled entries`, and the build filters to the list too.
A `skills/` folder beside a compiled subagent, which cannot list skills, is refused by
the same rule.

**Subagents only.** `source: bundled` in an agent file is refused: an agent has no
folder. A bundled entry takes no `source_ids` -- it reaches whoever reaches the
subagent -- and no `file::name` path. A subagent inheriting the catalogue with `"*"`
and listing its own `fetch` gets its own, and `list` marks the shadowing; a folder named
after no definition stays a warning, as does a `tools/` or `skills/` directly in
`subagents/`, which nothing reads unless a carried bundle names it by path. *(2026-09-23.)*

**The definitions are read again when they change, not once at startup.** Each turn asks
`Versions.current()` once and keeps the answer to its end, subagents included. The folder
is compared by each file's size and time of change, then by content where those differ;
a changed folder is read and checked on the side, as startup checks it, while the turn
waits, about 85 ms. A change that fails is never swapped in: turns run on the set that
loaded last, and the refusal is logged once for what the folder holds. A folder that goes
away is refused the same way, since nothing a turn runs is read from it again. Startup
still stops on a set that fails, where it is a wiring mistake. This reverses the service
reading its catalogue once, at construction, so that a change reaches the next turn
without a restart, which a source that may later be an API needs. A tool package's
helper modules are imported afresh with it: Python keeps a submodule by name, and a
package read again in one process ran its new `__init__` over the old helpers.

**Not taken: a copy of each version's skills.** Skills are the one kind still read from
the folder while a turn runs, so a skill edited mid-turn reaches the rest of that turn,
as it did before. A copy per version was weighed against where it could go: the
workspace, which the macOS shell reads whole, would hand an agent other agents' prompts
and tool code, and copying only skills meant a copy on every change, a skills folder that
moves under a session plugin syncing it, and subagents' own skills readable on macOS for
the first time. Each version gets its own folder once the files can come from an API,
which has to write them somewhere. `models.yaml` is configuration and is still read at
start. *(2026-11-02.)*

## Agents and delegation

**The main agent is a definition.** It used to be assembled from four places that
did not know about each other. The agent file is the baseline and `Capabilities`
only ever narrows it; the prompt is appended to the harness prompt, never
replaces it; naming an agent is required; the agent is fixed when the session
starts and snapshotted into it. *(2026-08-18, `agents-as-definitions.md`.)* Since
2026-11-02 the session keeps the agent's name, not a copy: *Reversed: a session keeps
its agent's name* under *Sessions: what persists and where*.

**Reversed: omission means different things on different axes.** Leaving out `tools:`
or `builtin_tools:` granted everything available -- the shell, and every tool file
added later -- while `skills`, `subagents` and `middlewares` left out granted none, on
the argument that tools are what an agent needs to act. Every grant field now reads
alike, in every format: unset is none, `["*"]` is all, `[]` an explicit none. **A
forgotten line fails closed**, where it used to grant everything silently; **it fits
source-id locks**, which a default handing every new tool to every agent works against;
and **one rule** leaves no asymmetry to explain. The `Capabilities` a caller passes still
read unset as no narrowing. Every shipped definition that left a line out gained
`["*"]`. A package typed to deepagents' `SubAgent` now holds no built-in until the
deployment names some, and a subagent's `tools` is always set, to `[]` when nothing is
granted: deepagents reads a missing key as the parent's tools, so a subagent granted
none was built holding the agent's, with only its allowlist filtering them -- driven,
the parent's tool seen arriving. `general-purpose` still gets the parent's.
*(2026-08-18, `agents-as-definitions.md`. Reversed 2026-10-18.)*

**A subagent names its skills; `["*"]` is refused there and taken on an agent.** A
subagent is handed a skills index only where its skills are *named*, so under the
ordinary request, which grants every skill, `skills: ["*"]` read as all of them and
arrived as none. Refused at the read, beside the `subagents` star: the habit comes from
a request, where the star is the ordinary way to say everything. The two tool axes still
take it.

**An agent grants the helpers its subagents consult, and the docs said otherwise
for months.** They promised an agent naming `reviewer` got whatever `reviewer` named,
and `kingfisher list` printed that chain, while the build narrowed a subagent's helpers
by the agent's own `subagents:` -- so naming only the parent built a subagent with no
`task`. Measured both ways. The prose moved to the code: `middlewares:` already makes an
agent's line its subagents' ceiling, and a `subagents:` granting what it did not name
would be the only field where naming one thing grants another, compiling a graph per
turn for a helper nobody asked for. The listing prints what an agent activates
(`core.access.reach.activated`). A *request* naming `reviewer` alone still gets it
without its helper, dropped rather than refused. *(2026-09-17.)*

**Delegation is unbounded in depth and is a DAG, not a tree.** A definition may
appear in several places, each is compiled once and its runnable shared, and a
cycle anywhere in the catalogue is refused, whether or not the agent being built
reaches it. Compiling per *path* is exponential -- 15 definitions naming three each
is 6,872 compilations and seven seconds. At startup `kingfisher list` reports a cycle,
and the first build of an agent with subagents refuses it. *(2026-08-18,
`subagents-all-the-way-down.md`.)*

A name the walk cannot place -- a helper nobody defines, a bare name two files share --
is no edge. Resolving the shared one to every file it could mean was not taken: it
refuses the whole catalogue over a loop that exists only if the choice goes one way, and
the build refuses the same name before following it. *(2026-10-12.)*

**A subagent holding `task` has a `general-purpose` of its own, beside the helpers it
names.** So that a subagent can split its work as the agent does, and by agreement nothing
a definition writes. It is the subagent's copy: its own lines under deepagents' name and
prompt, so it holds the subagent's tools, its folder's and its skills, runs its model, is
recorded under it, and holds nothing the subagent does not -- deepagents' own would hold the
agent's, the shell among them. It is told deepagents' helper text and the deployment's
instructions, not the subagent's prompt, which describes the subagent's job rather than the
helper's. It cannot hand work on, being given no helpers and so no `task`, and holds no
to-do list. Built at every level a definition is, never beside a compiled subagent.

It is the exception to *An agent grants the helpers its subagents consult*: holding `task`
brings a helper nobody named. Taken because it can never exceed its caller, and it still
fails closed: a line leaving `task` out, or a request withholding it, has none. Measured,
it costs about 4-5 ms of build per such subagent per turn, and `task`'s description, about
1,400 characters, on every call of a subagent that named no helper before. Unlike a named
helper it is handed no tool objects off the probe: its stack's own file tools serve it, and
the agent's objects would hand it the agent's to-do list. Not taken: a switch for a
deployment, which nothing has asked for. *(2026-10-29.)*

**An agent writes the words its own delegation is described in, and each reaches that
graph alone.** deepagents fixes three texts for every agent: the `task` tool's
description, the text of the brief its `description` argument asks for, and the
`general-purpose` helper's description. A `delegation:` block writes each of them in the
definition's own words, and a text left out keeps deepagents' own -- so a block naming
only `general_purpose` changes the helper's line and nothing else.

The `task` tool is rewritten in the model's view only: the tool node keeps deepagents'
tool, so a call the model writes is dispatched and validated as deepagents wrote it, and
the brief is a schema of its own over deepagents' arguments rather than a new tool.
Building kingfisher's own `SubAgentMiddleware` to write the description was not taken:
that skips the per-spec processing deepagents does on every subagent it is given. The
listing the description holds is computed by kingfisher from the same specs deepagents
lists them from, in the same order and the same words, so a description written over
`{available_agents}` says what the tool beside it says -- and that placeholder is
required, a description without it telling the model nothing about whom it may call.

Each text reaches only the definition that wrote it: a subagent's own `task` tool keeps
deepagents' text, and so does the `general-purpose` a subagent holds. Nothing is
inherited, and the block is on the agent format alone -- a subagent has no delegation of
its own to describe. `{available_agents}` is substituted, not formatted, so a brace
elsewhere in a definition's own text is its own. *(2026-12-11.)*

**A subagent name nothing answers to is reported, not refused at load.** It loads, the
run reaching it refuses it, and `kingfisher list` names who wrote it and exits 1.
Refusing at load, as a helper listed without `task` is, was not taken: that shape cannot
work in any catalogue, while this one is one file at odds with the rest, and refusing it
would stop every request over a definition none of them may use. *(2026-10-12.)*

**No subagent may be called `general-purpose`, and one that is stops the deployment at
load.** deepagents adds a helper by that name beside every `task` tool, and kingfisher
supplies its own in that place, so a deployment's file of the name loaded without a word
and every agent naming it, or `["*"]`, then died at build on deepagents' "Duplicate
subagent name 'general-purpose'", which names no file. Measured 2026-10-28, an agent naming
none as the control. Reserved rather than allowed to replace kingfisher's: the helper holds
what its caller holds, and a fixed definition would be one subagent whoever called it.
Refused at load, unlike a name nothing answers to, because this shape works in no
catalogue: an agent naming any subagent holds `task`, so kingfisher's helper is always
beside it. Refused in `LocalSubagentRepository`, where both formats arrive, and not on
`SubagentSpec`, so kingfisher can build its own helper as one. *(2026-10-29.)*

**A subagent may be a compiled graph rather than a spec**, told apart by
extension. `SUBAGENTS` is declared and never inferred; name and description are
static text and only the graph comes from a function; the function receives the
model and tools rather than choosing them. A `.yml` file, in any case, is refused as the
`.yaml` it was meant to be; anything else is left alone, since a package there may hold
a fixture or a prompt. Refusing every unfamiliar suffix was reversed the day it was
written. *(2026-08-18, `compiled-subagents.md`.)*

**One stack for every graph that holds the offered tools.** The agent, a subagent and
deepagents' `general-purpose` each composed their own middleware, and the last got none:
deepagents fills a spec naming no tools from the parent, so `general-purpose` held the
agent's tool objects with no host-path guard, no error guard and no path translation.
`standing_middleware` builds all three, so a fourth cannot be written half-right.

**Which graph a tool call is made in is a context variable, set by standing middleware
around each call.** `kingfisher.current_graph()` answers it: the subagent's name, `None`
for the agent. Not a `ToolContext` field: one context is handed to every graph a turn
runs, so a field could not tell a subagent's call from the agent's. Set on every call by every graph's own stack, rather than once
around `task`, so a helper a subagent starts names itself. A compiled subagent, which
runs none of kingfisher's middleware, is named by the `GuardedTool` wrapping each tool it
was handed, which already carries the guards for the same reason; set around `task`
instead, a middleware wrapping `task` would read the subagent for the agent's own call.
`eval`'s tools share that wrapper and set nothing, since they already read the graph
that ran `eval`. *(2026-10-30.)*

**And what every graph shares is said at each call, never defaulted.** `standing_middleware`,
`as_subagent` and `compiled_subagent` take no default for the settings one build's graphs
share -- file rules, gates, the caller's ceilings and source ids, the budget, ledger and
recorder, the turn's text, the deployment's PDF and run limits -- because each default
meant no rule.
Dropped one at a time from each call site, 25 of 28 omissions failed a test; `permissions`,
dropped at any of the three, passed the whole suite, and the subagent then wrote into
`/skills/` and the saved tool results. Forgetting one is now refused by `ty` and by every
build, and `None` is still an answer, said out loud. A test says "none of it" through the
`*_UNWIRED` sets in `tests/conftest.py`; `test_no_setting_every_graph_shares_has_a_default`
holds the signatures. *(Measured 2026-10-28.)* The helpers that narrow a build to its
caller take `held` the same way: `activated_subagents`, `indistinct_subagents`,
`subagent_skills`, `subagent_helpers` and `private_tools`. Handed `held=None` where
`build_agent` asks `private_tools`, a caller a tool's audience shuts out was given that
subagent's tool, and the 213 tests of the audience, wiring and bundle modules passed.
*(Measured 2026-11-08.)*

**`general-purpose` is built by the builder a declared subagent is.** Assembled apart, it
twice went without what declared subagents were given -- the path guards above, then the
deployment's instructions -- and its 51 lines were edited by 22 commits in the 12 days
before, nearly every one a setting each graph must get. `as_subagent` now builds it from
deepagents' own name, description and prompt, holding every built-in and offered tool its
caller holds. Compared before and after, deepagents is handed the same prompt, the same
middleware in the same order, the same tools, gates and model. The builder takes two labels
for it: `kind`, since a `ScratchRunLimit` is asked about `general-purpose` by that kind, and
whom a refusal names, `this request`, since it withholds nothing of its own. Where the grant
is unrestricted its allowlist now names what it holds rather than nothing, today the same
set. **Not taken: deepagents' default in its place.** It carries none of the standing
middleware and not the instructions; supplied, 44 tests failed, and a shell command the
request withheld ran. *(2026-10-29.)*

**A compiled subagent's tools are wrapped, because it is the fourth graph.** It has no
middleware -- deepagents runs it as given -- and the shipped `show-your-work`'s first
path-taking call died with `FileNotFoundError`, ending the run. `GuardedTool` carries
the translation and error conversion on the tool objects, reversing for that path only
the reasoning `GuardedCallsMiddleware` records, that the call is rewritten because
the tools are not alike. So the wrapper normalises: a plain function becomes the tool
`create_agent` would make, and a `BaseTool` keeps its `args_schema`, since a wrapper
advertising `**kwargs` tells the model the wrong arguments. A refusal is returned, not
raised, because nothing in a graph kingfisher did not build catches one -- measured for
`ToolException`, `ValueError` and `FileNotFoundError` -- which also keeps
`ToolMessage.status` true. *(2026-09-18.)*

**Middleware is standing, switched on by a setting, or offered, and what decides is
whether kingfisher promises it.** Standing is what every caller is guaranteed on every
graph -- the guards, the allowlists, the recorder, result clearing, the attachments
guard -- built by `standing_middleware` for the agent, a declared subagent and
`general-purpose`. Memory and the interpreter are switched by a setting; everything
else is offered, and a definition names it. The order is standing, switched, a
subagent's helpers, offered, so whatever a deployment chose sees a call only after
kingfisher has judged it and rewritten its paths. Moving memory and the interpreter
after every standing one left all 3,319 tests green, so their old place held nothing.
*(2026-10-17.)*

**A compiled subagent is outside the promise, and that is said rather than closed.** A
guarantee reaches it only on its tools, through `GuardedTool`, and at the `task`
boundary, where its answer is recorded. Closing it would mean wrapping a graph
kingfisher did not build. *(2026-10-17.)*

**A portable subagent runs the agent's middleware, unless a `SubagentMiddlewares` says
otherwise.** It may not write `middlewares:`, so it ran under the standing middleware
alone: no summariser, nothing the deployment offers. `general-purpose` already ran the
agent's declared middleware, so "the agent's names" was an answer the code gave once.
On by default, since leaving it off is what a deployment asked to be rid of; one wanting
the old behaviour wires a plugin answering nothing, and `upgrading.md` says so. The
agent's settings come with each name, and a `wants` is still filled per subagent, its
model its own. Portable subagents only: a subagent document writes its own line, and a
compiled one is given no middleware. A portable helper is told the *main*
agent's names, not its summoner's, because the agent's line is the ceiling everything
beneath it is clamped by and a compiled summoner has none. A name past that line is
refused, as a definition naming one is, and the refusal names the plugin, since the
subagent named nothing. The plugin is handed plain values -- the subagent's name, the
agent's, the agent's names -- never a spec, as a plugin kingfisher ships takes only what
an outsider could. *(2026-10-21.)*

**`SubagentSpec.portable` is the mark, not a missing `build`.** A subagent document in
the definitions folder has no `build` either, and nothing else on the spec said which reader
made it. A derived field set only by the reader of a `SUBAGENTS` entry, so it joins none
of `KNOWN`, `PORTABLE` or `NOT_PORTABLE`. Not taken: inferring it from `carried`, which is
empty for a portable entry that brought nothing. It is still a rule about shape, not
origin: the reader sets it for every entry without a `build`, imported or typed in place.
*(2026-10-21.)*

**The harness prompt says only what kingfisher's running makes true.** It opened every
agent's prompt as "kingfisher, a general-purpose agent", ahead of the agent's own, and told
every agent how to behave: when to act and when to stop, that nobody was watching the run,
to match the effort to the question, to answer rather than write files, and to trace every
claim. None of it came from a measured failure -- all of it was in the first skeleton --
and the shipped `operator`, whose every command a person approves, was told nobody was
watching. So kingfisher states a fact only where the model would get it wrong because of
how kingfisher runs the turn and nothing else would tell it, and who the agent is and how
it behaves are its own prompt's and the deployment's instructions' to say. The behaviour
went to the shipped agents it fits, `general` and `analyst`, in their words; `operator` and
`scribe` already said their own. Not taken: a seeded `INSTRUCTIONS.md` carrying it, or a
part a deployment may replace that defaults to today's text, either of which keeps
kingfisher speaking unless every client opts out. Within the facts, three kinds of sentence
went and nothing else: one restating a fact said beside it, one explaining a hazard a
guard has since prevented, and advice riding on a fact. What was added after a measured
failure stays. Measured on MiniMax-M3 with an agent whose whole prompt was "You do the
task you are given", three turns each way of a question about an input file that an
answer settles, and of the smoke: every answer was right and none left a file in
`/outputs`, with the behaviour in the harness and without it, and all six smokes passed.
*(2026-10-26.)* *The replaceable part is taken for the facts that remain, 2026-11-16, below.*

**The client's text comes first, and each mechanism is described in one file.** An
agent's prompt is its own `system_prompt`, then the deployment's instructions, then the
harness; a subagent's is its own, then the instructions, then the session's folders. Who
the agent is opens the prompt the model reads, and what kingfisher and the libraries say
of the environment sits together after it, the libraries' blocks being appended after
whatever kingfisher passes in. The cache does not care: the static prompt is one cached
block whatever its order. `system.md` went with the order: its ledger paragraphs open
`tool_results.md`, the rule on requested files is in the `/outputs` bullet of
`session.md`, and the order is a list in `render_system_prompt` rather than a document of
placeholder comments. Memory is described by `memory.md`, the template its block is
written from, and skills by `skills.md`; the core's prompts are nine files, and the shell's
four and kingfisher's own shell's three are `ShellPrompt`'s parts. Measured on
MiniMax-M3, three turns each way of a question an answer settles, of a task run through
the shell, and of the smoke: every turn answered, counted or passed right in both orders,
none left an unrequested file, and one shell command missed a path, in the old order.
*(2026-10-26.)*

**kingfisher takes over library text only where it describes kingfisher's own mechanism or
is false here.** Taken over: the memory block, the skills index, deepagents' host paths
where the shell already says the mapping, and the two lines of `execute`'s description
false of kingfisher's shell. Left as written: the tools' descriptions, which are the
manual of tools the library implements and change with them -- between deepagents 0.7.6
and 0.7.22 `glob`'s was rewritten when its matching changed, a similarity of 0.29, and
`read_file`'s, `task`'s, `execute`'s and `edit_file`'s changed too, where the skills
template did not -- so an owned copy would go stale with its tool, and a wrong fact about
a tool is what the harness exists not to say. `write_todos`' text stays langchain's: a
client removes it by not granting the tool. Not taken: deepagents'
`HarnessProfile.tool_description_overrides`, beta and registered for the whole process
under a model's name, which would change every other deepagents agent the process runs.
deepagents' own profile advice for some models stays its lever too, cleared with
`register_harness_profile` as `formats.md` shows, rather than kingfisher registering empty
profiles process-wide or stripping each profile's wording. Not measured: how often
langchain rewrites `write_todos`' text, and the OpenAI Codex and NVIDIA Nemotron profiles,
which were listed and never resolved. Each change of this kind was checked with real turns
on both sides before it landed, the counts in its pull request. *(2026-10-26.)*

**Reversed: kingfisher's own text is replaceable, a piece at a time, from the definitions.**
The 26 October entry above did not take a part a deployment may replace, because the text
then told every agent how to behave and a replaceable default keeps kingfisher speaking
unless every client opts out. What is left after that cut is facts about how kingfisher
runs the turn, and a deployment downstream asked to put them in its own words -- another
language, chiefly. So every sentence kingfisher writes for the model became a named file
under `prompts/` (#1313, #1314, #1315, which changed no byte sent), and a file of the same
path in `prompts/` beside the definitions is sent instead. kingfisher keeps deciding when a
piece is sent; a replacement only words it. Three rules keep a rewording from losing what a
piece carries: it keeps exactly the piece's blanks, or the fact a blank holds is never sent
and nothing says so; an empty file says nothing, the one way to drop a sentence; and
`memory/never_save` and `turn/unfinished` cannot be replaced, the first being what keeps a
credential from being sent on every later call, the second measured at 6 repeated outside
actions in 6 without it. Texts code matches on, or that copy deepagents' wording, stay in
code beside what reads them, where an edit cannot break the match from another file.
**A folder in the definitions, not a hook.** A turn runs on one checked set of definitions,
and the planned definitions source hands kingfisher a version as files; a `prompts/` folder
is one more path in that version, checked with the rest and changed with it. A hook beside
it would be a second source a turn reads at another moment, and a rename of `outputs` in
the definitions could meet a hook still answering `{{outputs}}`. Text that lives in a
deployment's own code reaches kingfisher through that source when it is built, or as
files today. Not taken: wording per caller, since a version is one per deployment.
*(2026-11-16.)*

**The sessions plugin's wording is reworded from the same folder, and the core checks it.**
`LocalSessions` writes the shell section most agents read, choosing one of three by its
fence, and the core may not name a plugin's pieces. So a plugin answers them, as it ships
them, from `Sessions.prompt_pieces()`, and the core checks a replacement of one beside its
own, at startup and on each change; the plugin builds its text through `reworded` inside
the turn, where the turn's wording is in force. The plugin keeps choosing which of its
pieces is said. Not taken: the plugin running the check itself, which was the first plan,
since it reads its pieces only when a session opens, so a misspelt name would have been
heard on the first turn rather than at startup. *(2026-11-16.)*

**`general-purpose` is told the deployment's instructions, as a declared subagent is.**
kingfisher supplies it, to carry the standing middleware, and supplied it with deepagents'
bare prompt, so a turn delegated to it escaped every house rule a declared subagent was
held to while the `Instructions` contract promised every subagent. It now gets the
instructions ahead of deepagents' text, joined as a declared subagent's are, and of the
harness's prompt only what the session's folders are for, as the next entry says. A
compiled subagent stays outside: its `build` writes its prompt, and that is said in the
contract. *(2026-10-20.)* *Since 2026-10-26 the instructions follow deepagents' text, in
the order every prompt now has.*

**Every subagent kingfisher builds is told what the session's folders are for.** It was
told nothing of the harness, on the reasoning that its parent's handoff says where work
goes, and the shell table would contradict `execute`'s description beside it. Over 17
real turns the parent did name `/outputs` in 14 of 15 handoffs, and a subagent handed a
request word for word still saved there, by guessing from `inputs`. With `outputs`
renamed to `results`, 3 of 4 such subagents saved to an `/outputs` they made up, one after
`ls` said it did not exist, and the turn reported none of it. So `system.md`'s session
section moved to `prompts/session.md`, which the agent's prompt and every declared
subagent's, helper's and `general-purpose`'s include, ahead of the deployment's
instructions. The rest stays the agent's: the agent, which holds the shell table, missed
shell paths as often as subagents did (6 in 26 calls against 12 in 60), and the ledger
paragraphs describe messages a subagent never receives. A compiled subagent runs as it
was built. *(2026-10-22.)* *Since 2026-10-26 the section comes last, after the subagent's
own prompt and the instructions, and carries the rule on requested files, which a
subagent asked to save one needs as the agent does.*

**A turn's own text is sent after the cached part, from deepagents' caching slot.** A
deployment telling each session something of its own -- its caller, its case -- replaced
`AnthropicPromptCachingMiddleware` to get the text past the static prompt's breakpoint:
`Instructions` is inside that prefix, and text there that differs by session gives every
session a cache of its own. `TurnInstructions.text(cfg, session_id, caller)` is a plugin
of its own rather than a second method on `Instructions`, so a deployment wanting one writes
nothing for the other; asked once per turn, it reaches every graph `Instructions` reaches.
`TurnInstructionsMiddleware` extends deepagents' class and takes its slot by name,
marking as it does and then appending the text. A middleware of a new name lands ahead of
the slot instead, as a `MemoryMiddleware` passed without `memory=` did. Measured on a real
build with a recording `ChatAnthropic`, sync and async: the agent's system message is
kingfisher's prompt, the shell-paths section and `write_todos`'s, which takes the static
prompt's breakpoint, then the memory block with its own; with the last tool and the
top-level `cache_control` that is four breakpoints with memory on and three without, and
three for `general-purpose`. The text lands between `write_todos`'s block and memory's,
unmarked, and no count moves. It takes none of its own because there is none to give:
with memory on, Anthropic's four are spent. Text that changes between turns costs the
memory block and the conversation, and nothing before them.

A helper, built through its parent's own `SubAgentMiddleware`, which deepagents gives no
caching, is sent the text unmarked: marking it would start caching that graph was never
given, and a cache write costs more than the input it caches. A deployment's own
middleware named for the slot is refused beside the plugin -- of two with one name
deepagents keeps the later, the deployment's, and the text would never be sent -- and
refused whenever the plugin is wired, not only when a turn has text, or the refusal would
come and go by session. An empty text places nothing, so the request is what it was.
`core/agent` imports `langchain_anthropic` for the one class it extends, a package
kingfisher already depends on. Bedrock's and Fireworks' caching, which deepagents appends
after Anthropic's when their packages are installed, are not installed here and were not
measured: read off the code, with a Bedrock model Bedrock's would mark the last block it
is handed, which is the text. *(2026-10-21.)*

**Reversed: who is told what, by label.** `TurnInstructions` answered a `Told`:
`everyone`, sent to every graph, and labelled pieces sent only to a definition naming the
label under `system_prompt.receives`, checked both ways. It tied every definition that
received a label to one deployment's hook: a shared `analyst.yaml` receiving `user` was
refused by a deployment whose hook called the same thing `customer`, and the only fix was
editing the definition. Taken out before anything depended on it, as the safer default:
the hook answers one string, every graph but a compiled subagent is sent it, and no
definition says anything about it. **Traded: keeping text from one subagent.** A user's
name now reaches every subagent the turn runs; what must reach only some needs a design of
its own, if it comes back. **Not taken: tags in a definition's `metadata` the hook reads**,
which keeps the coupling and loses the check. The sentence kingfisher put ahead of labelled
text went with it: a hook writes its own caution, and the memory guidelines already forbid
storing who the user is. *(2026-10-23.)*

**`TodoListMiddleware` stays standing, for now.** `build_agent` reads which tools are
built in off the middleware its probe holds, so an offered checklist would leave the
probe and `builtin_tools: [write_todos]` would name a tool that is not there. Moving it
waits on the built-ins being read some other way. *(2026-10-17.)*

**A subagent carries the to-do list where its line grants it, and `general-purpose` never.**
It was the agent's alone, so a subagent whose line granted `write_todos`, `["*"]` included,
was told the tool did not exist: a grant naming nothing. Now a declared subagent's stack
carries it where its grant holds `write_todos` or everything. Not on every subagent with the
allowlist hiding it, which costs a graph step on every model call -- two tests ran out of
their recursion limit -- for a tool nobody offered. `general-purpose`, a helper for one job,
carries none whatever its caller holds. A helper also held the agent's own copy, handed over
with the agent's tools; that was left, since nothing could see it -- the allowlist hid it
where it was not granted, and langchain keeps one tool of a name. Not taken: naming
`general-purpose`'s built-ins in its definition rather than reading its kind, which needs the
offered set on every unrestricted turn, a second build. *(2026-10-29.)*

**Two pairs of standing middleware are one each now.** `GuardedCallsMiddleware` turned
both kinds of exception into a failed result, an offered tool's first so it keeps its
type, from the outer place, so a `grep` that `BuiltinToolsMiddleware` runs as several
searches fails once. *(Its offered-tool half is `OfferedToolFailureMiddleware` since
2026-10-19; see* What a deployment's own middleware raises *under* Tool failure.*)* `GrantedOnlyMiddleware` refuses both what a request was not granted
and an undeclared subagent, granting everything where nothing was narrowed.
`core.agent.middlewares.results.failed` builds every failed result kingfisher's own
hand back. Offered ones keep their names, because `kingfisher` and `kingfisher.plugins`
are the addresses a file in `assets/` may import. A helper to append a line to a result
was not built: `BuiltinToolsMiddleware` and `RecorderMiddleware` both append, but a
correction for the model and an id for a later search are written for different readers.
**And two more pairs.**
`ModelReplyMiddleware` handles a reply cut at the output cap and a call the provider
refused, reading a refusal on the retry too; `BuiltinToolsMiddleware` makes both changes
to deepagents' built-in tools. *(2026-10-17.)*

**A call from `eval` is a fifth way to dispatch, and it met none of the guards.** With
the sandbox wired, `eval` holds `tools.<name>()` for each granted tool and `task()`
wherever it may delegate, through langchain-quickjs's bridge rather than `ToolNode`, so
no `wrap_tool_call` and no approval gate sees them. Measured against the same calls made
directly: a tool returned another session's `inputs/` file and the host's `/etc/hosts`;
`/inputs/x` reached a tool untranslated; the shipped `csv_profile` on a missing file
ended a `Kingfisher.run` turn; and gated `write_file` and `task` ran with no pause. Only
the backend's host-path refusal and the allowlist the sandbox is built from held. So
**the granted offered tools go in as `GuardedTool`s, built-ins as names** -- the
compiled-subagent exception again, for the same reason, and errors come back to the
program as text; **a gated tool is left out of `tools.*`, and a gate on `task` turns
`task()` off**, since gating `eval` itself would put a person in front of arithmetic;
and **a nested helper is handed no `eval`**, since the probe's sandbox is wired before
the grant is known and a helper whose allowlist refused `task` reached a subagent
through it, leaving a sandbox thread `release_interpreter` never reached. A top-level
subagent never had `eval`. `None` turns `tools.*` off: an unrestricted request has never
reached a tool from code. *(2026-10-11.)*

**A definition naming subagents has to hold the tool that calls them.** The shipped
`reviewer` named `profiler` without `task` in its `builtin_tools`, so its own allowlist
refused every consultation at the call, where the model answers without the helper, and
nothing said so at load. Measured on agents too: two shipped agents had never reached
their subagents. Both formats refuse at load, from one function, `subagents:` naming
anything while `builtin_tools` is a list without `task` or is left out. A *request*
narrowing `task` away is still narrowed at the call, because there the caller chose it.
*(2026-10-12.)*

**A definition naming skills has to hold the tool that opens them.** A skill is offered as
an index and read with `read_file`, as deepagents' own prompt says, so without it every
skill the model opens is a refused call. The shipped `redactor` named its bundled skill
while holding no `read_file`, deliberately, and carries its procedure in its prompt now.
Both formats and a portable Python entry refuse `skills:` naming anything, bundled entries
and `["*"]` included, while `builtin_tools` leaves `read_file` out, beside the `task` rule
and whatever the skills switch says. A *request* narrowing it away is told of no skills --
no index, no skills text in the prompt, none reported withheld -- and a subagent loses its
own as well, though those skip the switch: an index it cannot follow is only refusals.
`general-purpose`, measured, is handed no skills index. *(2026-10-18. Reversed 2026-10-29,
next entry.)*

**`general-purpose` is told the skills its caller is.** It had no index -- found, never
chosen: kingfisher supplies its own with no `skills`, and the agent's index is middleware it
never received -- so work delegated to it could not follow a procedure the agent could, where
deepagents' own is handed the agent's skills. It now gets the agent's: every skill's index
where the agent's grant is `["*"]`, the named ones where it narrows, and none where it grants
none or the deployment has skills off, read through the same denials. The price is a line per
skill in its prompt. *(2026-10-29.)*

**A subagent may not list `eval`.** No subagent holds the sandbox in any configuration:
deepagents builds a subagent's stack from its own spec, `general-purpose` carries the
guards, the allowlist and registered middleware, a nested helper's tools leave `eval`
out, and a compiled subagent lists no built-ins. Listing it granted nothing with the
sandbox wired and was an unknown tool without, so it is refused at load either way, in
both subagent formats; the agent format takes it. A tool *called* `eval` could reach a
subagent only through middleware a deployment registers -- not a configuration to keep
open. The name lives in `core.definitions.subagents` beside `TASK_TOOL`, so the helper
filter and the refusal key on one spelling. *(2026-10-12.)*

**Every skills index is written from one template, kingfisher's.** The agent granted every
skill was sent deepagents' own index; a narrowed agent and a subagent, deepagents' wording
around kingfisher's narrowed list; and the agent, kingfisher's skills section in the cached
prompt besides, saying the same again -- even to an agent granted no skills, and so handed
no index. deepagents' wording told the model to pass `limit=1000` because the default of
100 lines is too small, where kingfisher's `read_file` reads 1,000, and to run a skill's
scripts by absolute path, where the shell reaches them through `$KINGFISHER_SKILLS`; with
no skills it said they could be created in `/skills/`, where every write is refused.
`prompts/skills.md` is the one template now, handed to `SkillsMiddleware(system_prompt=)`:
deepagents' list, where each skill's instructions are, that the catalogue is read and not
written, and the shell's own `skills` sentence where the graph holds the shell. A
`CatalogueSkillsMiddleware` passed beside `skills=` takes deepagents' slot by its name, as
the memory middleware does; `NarrowedSkillsMiddleware` is one too, and keeps its place in
the standing stack -- measured, under either name the blocks and their order are the same.
Its empty list is the one protected method overridden, as the narrowed one already
overrode it to filter. The cached prompt now says nothing of skills, so switching skills
on leaves it one string, and the fixed part of an index is about 190 tokens with the
shell's sentence where deepagents' was about 450. Measured on MiniMax-M3, three smoke
turns each way, whose task the seeded `tabular-qa` skill matches: every turn read its
`SKILL.md` at the first model call, with deepagents' advice on using skills and without
it, and all six passed. *(2026-10-26.)*

**The skills switch is the deployment's, for subagents too.** `cfg.skills_enabled`
says what is wired and a request says what it wants of that. Asking only the request,
a subagent was handed the catalogue's index with skills off, while the agent got none
and `doctor` said none would be offered. A subagent's *own* bundle stays outside the
switch: the backend mounts its route either way, so withholding the index would leave
its files reachable and unnamed. *(2026-09-18, from an architecture review.)*

**A third reader was still asking only the request: the withheld run report.** With
skills off it still said `1 skill(s) not granted: beta`, implying another was granted,
while `doctor` said none would be offered -- measured on 2026-10-11 through a whole
turn. Where nothing is wired the offered set is `()`, so nothing was withheld. **The
rule that should have caught it asserted the defect**:
`test_every_kind_a_request_can_narrow_is_reported` ran on the `cfg` fixture, where
`Config.skills_enabled` is *off*, and so required the answer the switch suppresses. It
switches skills on now. *(2026-10-11, from an architecture review.)*

**A definition names at most one model**, and a subagent naming none runs its
caller's. A list there is refused rather than read. `indistinct` reports a
subagent that named a model and did not end up anywhere different.
*(2026-08-18, `compiled-subagents.md`, `agents-as-definitions.md`.)*

**What a subagent inherits is now held rather than commented.** A subagent naming no
model gets none on its spec -- deepagents hands it the caller's -- so its middleware
must be told the model it will run; a helper under a cheap-pinned subagent once ran the
expensive one. Only the helper half had been held: handing an inheriting subagent's
middleware `None` left all 2,084 tests green.

**The duplication that occasioned this was left alone, then removed.** A subagent's model
was built in `with_helpers`, again for its spec in `as_subagent`, and a third time for a
compiled one: six builds for a helper with a nested reviewer. A build takes **0.010ms**,
so it cost nothing, and was left on 2026-09-23. It went because `default_model` meant two
things, a model and "this is a helper", and the copies had to be read side by side to see
they agreed. `model_and_mark` now builds the model once beside its clearing mark, and
`as_subagent` is handed the model for its spec -- `None` where deepagents hands over the
caller's -- with `helper` said apart. *(2026-11-09, from a cleanup review.)*

**Reversed on 2026-08-19: a list of models, and `distinct: true`.** `model` took a
list tried in order, and `alias` was the only thing that could use one, so the two
went together. `distinct: true` turned `indistinct`'s report into a refusal, and
`second-opinion` was its only user in the shipped catalogue, so both went; the field
can come back if that subagent does.

**A gate is keyed by the name a call carries, and `interrupt_on` takes nothing else.**
It was judged against the spelling a *grant* uses, which is `vendor_a.py::fetch` once
two files define `fetch` -- so the bare name was refused as unknown, the long one was
accepted, and deepagents, which keys an interrupt by the name on the call, matched
neither. Driven: the subagent holding the tool ran it unapproved, and no spelling
existed that worked. A bundled tool could not be gated in any spelling at all, in the
one graph it exists in. Both read off the names calls carry now. The reference form is
refused at the read rather than resolved to the bare name, because the bare name stops
every tool answering to it: that is more than the reference asks for, and a gate
silently doing more is the same defect the other way round. A name only a *compiled*
subagent's folder holds is refused with the reason it cannot fire -- deepagents hands a
graph it did not build none of this agent's gates. *(2026-10-19, from an architecture
review.)*

**And a compiled subagent is handed none of the gated tools, rather than refused one.**
The same hole one door along, and older: a gated *catalogue* tool handed to a compiled
subagent ran there unapproved, measured on a tree without either change. `eval` had
already settled it -- `interpreter.py` leaves a gated tool out of `tools.*`, "since from
here it would run with nobody asked" -- and a compiled graph is the only other surface a
call reaches without meeting a gate, so it gets the same answer. Refusing the build
instead was not taken: a compiled subagent inheriting `["*"]` would stop every deployment
whose agent gates any offered tool, over a tool that subagent may never call. The cost
is real and stated rather than hidden -- the subagent loses a capability it inherited, and
`kingfisher list` grew an `interrupt_on` line so a reader can see which. The exception
above stands: where **only** a compiled subagent's folder holds the name, withholding
would empty it of the tool it ships with, and being told beats a subagent that silently
cannot work. *(2026-10-19, from an architecture review.)*

**A turn resolves its agent once.** Admission resolved it twice down two branches --
from the catalogue, writing the pin, then reading the pin back -- counted at two calls,
two snapshot reads and two parses per turn under a policy. `_claimed` resolves it and
`_graph_for` takes the spec and source ids as required keywords: one caller, and a
default meaning "work it out yourself" would be a branch alive only in tests. **It is
resolved only where something will read it**, and that is behaviour: a deployment with
its own graph and no policy has no reader for the spec, and resolving anyway would make
it refuse a request naming a different agent mid-conversation. Both halves are driven.
*(2026-09-23, from an architecture review.)*

**Every event says which delegations it is inside, as a chain of call ids.**
`RunEvent.delegations` holds the id of each `task` call an event sits inside, outermost
first, and is `()` for the main agent; `agent` stays the innermost subagent's name. The
name told two subagents apart and not two runs of one: every token of both said
`reviewer`, and the command printed their answers merged word by word. The innermost id
alone does not say which run of a subagent a helper serves, and the outermost alone
files two helpers one subagent runs at once under one id. `delegations[0]` is the call
the ledger files a subagent's results under. The chain comes from langgraph's `tasks`
stream, because deepagents passes a subagent no call id; `findings.md` has what that
stream carries. A namespace segment no `task` call started, a supplied graph's own
subgraph, adds nothing, or every event of that graph would read as delegated. A
program's dispatch adds its `eval` call's id as well, below. *(2026-10-27, #1130.)*

**Calls and results carry their ids, for every tool, and the field is not `call_id`.** A
`model_call` has `calls`, index-aligned with `tools` and refused out of step by the
check that holds `args`, and a `tool_result` has `call`, the id of the call it answers.
Without them nothing said which of two runs had just finished, nor which of two parallel
`sql_query` results was which. `call` is the ledger's word for a call's id; `call_id` on
a `PendingDecision` names a pause, and `decision_needed` carries neither, since the
pause does not hold the call's id. A provider that leaves an id out gives `""`, which
keeps the tuple aligned. No printed line shows an id: to a reader a provider's
`toolu_01…` is noise. *(2026-10-27, #1130.)*

**A `model_call` carries the reply's prose in `text`, though a streaming model sent it as
tokens.** It left the prose to the tokens, and a model that does not stream sends none,
so neither agent's prose reached the stream, and a subagent's reached nothing past its
answer's cut. The stream is the client's to filter, so it carries both and the client
picks one: the command prints the tokens, and its `model_call` line shows no `text`.
*(2026-11-11.)*

**A model's thinking streams as a kind of its own, `reasoning`, not as a `token` a field
marks.** A client that followed the stream's rule, to ignore a kind it does not know,
keeps working; one joining `token` text into an answer reads no field, so thinking
marked by the `channel` field once kept for it would have been spliced into the answer.
It has a `token`'s fields and comes off the same chunks, read through langchain's
standard blocks as the turn log reads a reply's reasoning, so a piece with no text, a
signature or redacted thinking, makes no event. **Inline `<think>…</think>` in text is
left alone**: neither surface measured sent any (`findings.md`), and a splitter would
guess at tags cut across chunks for a provider nobody runs. *(2026-12-08, #1325.)*

**A `delegation_start` announces each delegation on every turn it is open in, and no
event announces its end.** It is the delegation's own: `agent` is the subagent,
`delegations` ends in its id, and `text` is what it was asked. It fires when the call
begins rather than at the subagent's first output, so a reader can decide to hold a
delegation's output before any has printed. It is also what makes a resumed turn
readable: a resume repeats no `model_call`, and the command answers an approval in a new
process, so without it nothing in the resumed stream would say what `p0` was, or that
two delegations were open. The `tool_result` whose `call` is the delegation's id ends
it; a pause is not an end. *(2026-10-27, #1130.)*

**A program's dispatch is a delegation inside its `eval` call, as `("e1",
"ptc_task_…")`.** A subagent a program starts with `task()` sits under the id of the
`eval` call that ran the program, then the dispatch's own, which the library derives
from the program. The
dispatch's id alone told two at once apart as well, but `delegations[0]` would then be
an id the ledger never files under: it files a program's subagents under the `eval`
call. No `ToolNode` sees a dispatch, so no `tasks` chunk announces it and no `updates`
chunk answers it. `ProgramDispatchMiddleware` stamps the chain on the metadata of every
run inside, which the record reads off each callback and the stream off the `messages`
chunks, the only ones carrying metadata, and writes to the `custom` stream the
dispatch's `delegation_start` and the `tool_result` ending it, with the subagent's
answer or its error, since the answer itself goes back into the program. The program's
own calls, the dispatch's among them, stay `()`, as the `eval` call is. *(2026-10-29,
#1150.)*

**A pause inside a program's dispatch is refused, not taken.** A resumed turn runs a
paused program again from the top. The sandbox sets `tools.*` up only when the model is
called, so the re-run failed at its first `tools.*` call and the approved call never
ran; set up, every `tools.*` call made before the pause would run a second time, a
second message posted or row written, though a dispatch that had finished returns its
answer again without running. So a subagent a program started that reaches a gate fails
its dispatch, and the model is told which tool needed approval and to hand the work over
with the `task` tool, whose pause resumes only the call that paused. Nobody is asked,
just as nobody is for a gated tool, which `tools.*` never offers: a program is no place
to wait for a person. Taking `task()` out of every program whose subagents hold a gated
tool would also have kept anything from running twice, but kingfisher copies the agent's
gates into every subagent, so one written with `["*"]` would lose fan-out from code for
work that never needs approval. *(2026-10-29, #1151.)*

**A program reaches a tool by its own name as well as by the camelCase one -- a
workaround.** langchain-quickjs names every `tools.*` function in camelCase, with no
parameter to change it, and models call the name the tool is offered under: twelve of
twelve first programs measured failed on `tools.query_sales(...)` (`findings.md`). So
`eval` runs a prelude kingfisher adds, a program of its own just before the model's,
which makes `tools.query_sales(...)` the very function `tools.querySales(...)` is. The
names are those of the list `tools.*` is built from, `interpreter.py`'s `ptc`, and the
prelude adds one only where the camelCase name is a function at run time and the key is
free: a tool out of `tools.*`, gated or `task`, is out under its own name too. Not
enumerable, so `Object.keys(tools)` lists what the prompt shows, and the prompt says
nothing of it. **Run before the program, not put in front of it**: the sandbox reprints
a program one statement to a line, so any text in front moves every line an error names.
Run inside the tool, the call, its row, the turn log and the run log's `input_chars` are
the model's own. The cost is a second evaluation, 0.4ms, an `eval` call. A name whose
camelCase is another tool's name, or another tool's camelCase too (`get_item` and
`get-item`), gets no alias, since the sandbox keeps one of the two there and says
nothing: an alias could run the other tool. The clean fix is the library registering both names itself, and this goes when it
does. *(2026-12-08, #1330.)*

**The run-events record says the same, read off the callbacks rather than the stream.**
Each model and tool event carries `agent` and `delegations` as the stream means them;
each tool event, its end too, carries `tool` and `call`; and `model_call` carries
`calls` beside `tool_calls`, which keeps its published name. All of it comes from
langchain's callbacks alone: a tool's start carries its call's id and the namespace of
the task running it, before anything inside runs, so `Delegations` learns the chain
there as the stream's copy learns it from `tasks`. The recorder's `RUN` is no source: it
holds only the outermost run, and only in a graph kingfisher builds. An end callback
carries no metadata, so an end takes its fields from its start, matched by run id. A
task seen running two `task` calls stands for neither, since a tool's start arrives one
call at a time; on the stream such a task is refused up front. A subagent's pause
reaches its `task` call as an exception and is written as nothing: it failed nothing,
and the `tool_error` it was written as read as one that had. *(2026-10-28, #1138.)*

**`run_end` says why the turn stopped, so it waits until that is known.** Its
`stop_reason` is the one `RunResult` carries, and two reasons are read only off the
saved state: a pause, and an answer cut off at the cap. So it is written once the state
is read, the ledger written and the pause settled, not first in the ending as it was,
and before the memory writer and the cleanup. A step failing on the way still writes it,
from a `finally`, so every `run_start` keeps its end. A turn that failed before its
reason was known says `null`: `end_turn` would read as one that finished.
*(2026-10-28, #1138.)*

**Not covered: an approval's subagent with two open.** `PendingDecision.agent` stays
`None` while two delegations are open, for the reason `_subagent_behind` gives.
*(2026-10-27, narrowed 2026-10-29, #1149, #1150, #1151.)*

**`decision_needed` names the subagent that paused, as every other event inside a
delegation does.** It said `agent=None` and `delegations=()` for any pause, so a client
filtering the stream by subagent filed a subagent's pause as the caller's own.
`PendingDecision` carries the `task` call's id beside the name, read off the same call,
and the event takes both where every call waiting has the same owner. With two owners it
names neither, since one event stands for every call and the wrong name beside a call
about to be approved is worse than none. Read off the top-level state alone, so a
helper's pause should name the subagent that consulted it with a chain one id long; that
is read from the code, not measured. *(2026-11-11.)*

## Packaging: where the definitions live

This reversed twice. The current answer is the third one.

**Definitions live outside the wheel, and where a deployment gets them is a
setting.** `KINGFISHER_ASSETS` names one path; `seed(definitions, source)` takes it as a
required argument with no `None` branch. This repository's own are in `assets/`,
outside the wheel, committed and held to working by the suite. Definitions from
another project belong outside the checkout, and are seeded with a second `--from`.
*(2026-08-19, `examples-are-ours-assets-are-yours.md`. Its second directory
reversed 2026-10-16, below.)*

**A subagent can travel, and kingfisher discovers nothing.** A `SUBAGENTS` entry
with no `build` is a declaration kingfisher assembles, restricted to what a definition
can answer without seeing the deployment it lands in: `name`, `description`,
`system_prompt`, `builtin_tools`, `tools`, `skills`, `metadata` and `source_ids`.
`tools` holds the tool objects and `skills` absolute directories, never names. The
three it may not write -- `subagents`, `middlewares`, `model` -- each name something only
one deployment knows, and are refused with that reason rather than as unknown keys.

**What it carries goes in the plain fields, not under `bundle`.** `bundle` was the key a
document used to describe its folder, so one word meant a claim in one format and the
goods in the other; the objects already say *these are not names*. A string or a
`{name: ...}` in a portable `tools` is refused as a name, and `bundle` is refused naming
the plain fields. *(2026-09-23.)*

**This is not the entry above, and the difference is who does the finding.** The
packaging reversal was about *discovery* through entry points. Here a deployment writes
`subagents/acme.py` holding `from acme_agents import SUBAGENTS`, and that file is the
whole opt-in, in the workspace where `Origins` and `doctor` already report from.

**The rules hang on the shape, not on the origin.** A re-export is indistinguishable
from an entry typed into the file, so `build` present means the compiled rules and
absent the portable ones. A second export name or a self-declared marker would be a rule
about origin that any local file could claim.

**Both Python declarations check a required field the same way, in one body.** The
compiled branch checked only presence, so `{"name": "", "description": "", "build": f}`
reached deepagents, which dispatches on the name and shows the description to the parent
model, and `kingfisher list` exited **zero** over it -- against the rule that a zero exit
means nothing in the catalogue will break. Absent and blank stay different messages, as
"missing" sends somebody hunting a line they can see they wrote. Driven over **all four
readers**, with a control; `models.yaml` already refused every blank required key.
*(2026-09-27, from an architecture review.)*

**Reversed: a declaration without `build` may not say who reaches it.** Refused on
the reason the other three are, leaving the granting agent to carry the audience. That
made a deployment translating subagents from records that already say who may use each
write the audience again on every agent naming one -- the line one of them forgets. The
reason was weaker here, too: a name no caller holds locks the subagent shut, so it
fails safe; the other three have no such property. Taken, read as a document's `source_ids:` is, and never handed to
deepagents. Carried tools may say who they admit through a `ToolSpec`. *(2026-09-23.
Reversed 2026-10-16.)*

**What it carries is its own, and `builtin_tools` is the exception.** Carried
tools reach that subagent and nothing else -- they enter no catalogue, so nothing
can grant or narrow them, which is what atomic means. Built-ins are the host's
rather than the definition's, so they stay narrowed by the request: otherwise
`pip install` would be a way to put back a shell a deployment had turned off.

**`Holdings` gained a second backing rather than the spec gaining contents.**
`SubagentSpec.bundled` holds names a definition lists from its folder, and `carried`
holds what it brought; a spec has one or the other. Tool objects on the spec for folder
bundles too would make *parsing* a definition import its bundle's Python, where now the
import waits until a bundle's tools are asked for. *(2026-09-16.)*

**A portable definition's `skills` are directories on the host, a list allowed.** In
deepagents' `SubAgent["skills"]` each entry is a path in the backend, which a package
cannot know, so here each is a directory that must exist on this host, and `/skills/...`
is refused naming the likely mistake. Several sit numbered under the bundle's one label,
so identity does not depend on the directory; two holding one name are refused, since
the subagent could hold only one. *(2026-09-25.)*

**A subagent's own skills folder is read flat, as a mount is.** The index listed it one
level down while startup read it as a catalogue of sources, so a skill in a subfolder was
granted and never on the menu. Both readers ask the repository whether it is `flat`; a
skill too deep is reported by `kingfisher list` and `doctor`, and a definition listing
one is refused. Not taken: one level of grouping, which needs a source per subfolder and
a clash rule, for subagents holding a handful of skills. *(2026-10-11.)*

**deepagents' other `SubAgent` keys are refused with a reason, not as unknown.** A
spec typed to that TypedDict is the likeliest to write `permissions`, `interrupt_on`,
`response_format` or `middleware`, and "not defined" reads as *not yet*. `middleware` is
not carried as tools are: deepagents merges it by name, so the `FilesystemMiddleware`
its docs suggest would replace the one holding the deployment's backend and rules.
`CompiledSubAgent`'s `runnable` joined them on 2026-10-12: a graph built before the
deployment saw it has its tools fixed, and `build` is what its author meant. The drift
test reads the keys off the TypedDict, so a new one has to be decided here.
*(2026-09-25.)*

**Considered and not taken: `own_subagents`, private nested helpers.** A portable
definition cannot give a helper another tool surface (its bundle is one set) or model
(`model` is unportable), leaving only context isolation -- which `build` answers. The
cost: recursion in the reader, a cycle check over a constructible
`entry["own_subagents"] = [entry]`, a compilation memo two packages' private `checker`s
would collide in, and rules for narrowing and listing a private helper. So `subagents`
stays refused, and its advice names the two real answers -- ship the helper as a subagent
of its own, or write `build` -- rather than folding the step into the prompt, which
cannot buy a fresh context. `test_the_helper_refusal_points_at_a_key_that_exists`
holds the advice to the format. Nobody has hit the refusal; build it when somebody does.
*(2026-09-17.)*

**Reversed: a second directory, ignored, for definitions somebody else wrote.**
`assets/` held only a `README.md` with everything else ignored, so a fetched skill with
its own `LICENSE.txt` could not reach an MIT repository through `git add -A`, while this
repository's set sat beside it under another name. Nothing went into the ignored one, so
the set took `assets/`, and such definitions live outside the checkout. An ignored
subdirectory is wrong because the suite walks every file under `assets/` as ours, so a
fetched skill could fail a change that never touched it. The cost: a sentence in
`assets/README.md` does not stop a careless `git add -A`. *(2026-08-19. Reversed
2026-10-16.)*

**Reversed: definitions as separate pip packages.** Assets were to leave the
repository entirely, become distributions of their own, and be found through
entry points that kingfisher named none of. Built in full, then taken back out.
What survived it: the framework still does not decide what a definition says, and
the integration driver still seeds a fresh workspace on its first run. The
`kingfisher` command and the service do not -- the library ships no definitions,
so they have nothing to seed from until `--from` or `KINGFISHER_ASSETS` names some,
and an empty workspace gets `SEED_HINT` instead.
*(2026-08-17, `assets-as-packages.md`. Reversed 2026-08-18.)*

**Reversed: definitions shipped inside the wheel.** The reversal of the above went
one step too far -- `src/kingfisher/assets/`, shipped to everyone, excluded from
every architecture rule. Its D1 was reversed the next day by the entry at the top of
this section; its D5, the tree back at the root, held.
*(2026-08-18, `the-definitions-ship-with-the-library.md`. D1 reversed 2026-08-19.)*

**Reversed: one `packages/` folder for three distributions.** Tidiness only, no
caller saw it, and it went with the packaging reversal above.
*(2026-08-17, `one-folder-for-the-packages.md`. Reversed 2026-08-18.)*

**Seeding lays the definitions folder out itself, and its parameter says what it is.**
`seed(definitions: Path, source: Path)` returns a `Seeded`. A path rather than `cfg`, so
seeding can run before a `Config` exists -- the model catalogue is a file among the
definitions, so reading one raises before the folder does. Not a protocol for "anything
with a `.definitions`": one attribute is a parameter, and `Config` matching a type
declared in `definitions/` was a dependency drawn the wrong way. `Seeded`, because it
records something finished. It calls `ensure_definitions` first: seeding a folder never
laid out reported success and left no `models.yaml.example`, a dead end a library caller
could not see from the signature. *(2026-09-01; a path rather than a protocol,
2026-10-27.)*

**`config_from_env`, not `from_env`.** It returns a `Config` and the bare name
said none of that -- imported at package level, which is how most calls read, it
could have returned anything, and it sat beside a qualified `paths_from_env`.
*(2026-09-01.)*

**"Catalogue" means a definition catalogue, and the two functions that meant
something else are renamed.** `models.yaml` is the model catalogue and a definition
directory is one too, and four functions were called `_catalogue`, two in neither sense.
In `doctor`, `_catalogue` checked `models.yaml` and `_catalogues` the definitions, one
letter apart; they are `_models` and `_catalogues`. **No rule against a singular beside
its plural**: `_agent` beside `_agents` is what a reader expects, and the trap was two
names with different subjects, which no rule on the letters can see. *(2026-09-24, from
an architecture review.)*

**`subagent` is the noun, and `delegate` is only ever the verb.** The formal names
followed deepagents -- `subagents/`, `subagents:`, `SUBAGENTS`, `SubagentSpec` -- while
prose and helpers used `delegate` as often, so readers asked whether the two differed.
`delegate` stays as the verb or the act (`test_delegation_ceiling.py`), and
`test_subagent_vocabulary.py` refuses the noun; `spikes/` is left as the record it is.
**The public spellings changed with it, with no alias kept** -- `subagent_only`,
`agent_subagents` in `kingfisher list --json`, the `doctor` rows `subagent tools` and
`subagent bundles`, the listing's `subagents:` -- because an alias keeps the second word
where a script reads; the upgrading notes list all four. *(2026-10-11.)*

**Seeding keeps its own tolerant reader, and the spellings it covers are held.**
`_source_ids_named` and `middleware_named` read one field from a document that may not
parse, because seeding runs before there is a catalogue and must decide about every
file rather than choke on it. **Measured, and the replacement is what would cause the
bug**: a definition naming source ids and missing a `description` is left behind today,
but asked of the format it would read as unreadable and be copied, switching on access
control in a workspace that never chose it. On every definition in `assets/` and every spelling of an
audience the two readers agree. **Two of those four spellings were held by nothing**: a
requirement set and a bare-string source id could stop being read with the suite green;
`test_every_way_of_naming_a_source_id_is_left_behind` drives each through `seed`.
*(2026-09-24, from an architecture review.)*

**Definitions have a folder of their own, apart from the workspace.**
`KINGFISHER_DEFINITIONS_DIR` is required and holds every kind, with `models.yaml`
beside them, under fixed names. `KINGFISHER_WORKSPACE` holds what
sessions make -- `sessions/` and `.kingfisher/` -- and nothing a person writes. As one
folder, a deployment that set none of the seven per-item settings kept its reviewed
definitions in the one folder the macOS fence lets every session's shell read.

*One folder, not a setting per kind.* `KINGFISHER_AGENTS_DIR`, its four siblings and
`KINGFISHER_MODELS_FILE` are refused if still set (`KINGFISHER_SOURCE_IDS_FILE` went with
the file it named, and is read by nothing):
ignored, each would serve the definitions folder's copy where a deployment had chosen
another. Skills somebody else maintains are what `KINGFISHER_SKILLS_MOUNTS` is for.

*Required, with no default inside the workspace*, because a default would rebuild the
mix by omission. Seeding writes only here, so `WorkspacePaths.workspace` is optional.

*A start reads the folder and writes nothing there.* It may be shared or mounted
read-only, so a start making kind folders or examples would change everyone's, and one
making a missing folder would hide a failed mount behind an empty catalogue. A missing
folder is refused; a missing kind folder means none of that kind. So `backend_at` does
not make `skills/`, and `core.definitions.skills.registry.sources` offers no source for
a missing root, which deepagents would log about every turn. `ensure_layout` lays out
the workspace alone, and `ensure_definitions`, which seeding calls, makes the kind
folders and places both examples.

*Neither folder may be inside the other*, refused by `Config` and `WorkspacePaths`
alike: sessions inside the definitions put runtime state in the folder people review,
and definitions inside the workspace are back where every shell can read them.

*What the shell reaches*, measured on macOS through `backend_at`: a definitions folder
outside the home folder is readable and never writable, and under it hidden but for
`skills/`, which skill scripts run in. The profile still denies the definition roots and
the two files by path, which covers nothing today and holds if a definitions folder is
ever let back inside the workspace.

*Nothing checks for definitions left in a workspace.* They are read by nothing, moving
them is a one-time upgrade job, and a check on the workspace's top is one a session's
shell could set off. `Origins` carries `definitions` beside `workspace`, spelling a path
inside it `definitions/<name>`. *(2026-10-13.)*

## Capabilities

**One refusal, with the caller naming itself.** Tool-name rules live in a value
object, `Offering`, beside `FoundTool` in `core.definitions.tools.spec` -- not a
`Tool` entity. Offered names and sources are stored; grants are derived. There is a
test that fails when a function has no caller outside tests.
*(2026-08-17, `tool-rules-in-the-domain.md`.)*

**Capabilities narrow and never widen.** There was one exception: an upload could
widen skills and subagents, because those were the caller's own text, and a
middleware name got no such exemption because it selects code the deployment wrote.
Uploads were removed on 2026-09-16, and nothing widens now.
*(2026-08-18, `agents-as-definitions.md`, and the middleware work of 2026-08-31.)*

**And a turn is built inside the ceiling, which nothing checked.** `_claimed` narrows
the deployment's grants by the request and hands the result to the build. Handing the
request's own capabilities instead -- one line -- let a caller reach a tool the
deployment never granted, with all 2,083 tests green, since every fixture but two
leaves the deployment unrestricted. `_graph_for`'s `capabilities` defaulted to
`request.capabilities`, that escalation written into a signature, and is required now.
`test_a_turn_is_built_inside_the_deployments_ceiling` reads what the build was handed at
the seam rather than computing the intersection: a test that works out the answer the
way the code does agrees with itself and checks nothing. *(2026-09-23, from an
architecture review.)*

**A pre-built graph is held to no grant, and that is deliberate.** With `graph=`,
`_graph_for` returns the graph as it was compiled: neither `cfg.grants` nor the tool and
skill locks the caller's source ids open are applied to it, and only a request whose
`capabilities` narrow anything is refused. The graph is the deployment's own, compiled with
the tools it chose, so there is no definition for a grant to narrow and no build to narrow
it in; a deployment that wants a ceiling compiles it in. Where something is locked, the
agent a request names is still resolved against the caller's source ids. The refusal is
what stays: a narrowing request accepted and not applied would run with more than it asked
for, unseen. *(2026-11-11, confirmed by the owner after a review raised it.)*

**The axes are read off the dataclass.** Written three times -- as fields, in
`__post_init__`, in `intersect` -- nothing held the lists together. Measured by adding a
ninth axis: it kept whatever list it arrived as, and `intersect` answered `'*'` for it,
so a narrowing widened with the suite, ruff and ty green. Both loops read `SELECTIONS`,
`fields(Capabilities)` minus the fields marked `SWITCH`. The marker is on the exception,
so the default fails closed: an unmarked non-selection is refused by `_normalise` at the
first construction rather than left out of the narrowing. `intersect` uses `replace`,
so a dropped axis keeps the grant whole rather than resetting to the default -- safer,
and why the obvious test did not bite; the rule drives each axis with two overlapping
sets, neither containing the other. *(2026-09-18.)*

**None of kingfisher's own middleware is offered to a definition, and that was the
alternative considered.** A name a definition can write is a name it can leave out, and
`GrantedOnlyMiddleware` is what holds a request to its grant -- omitting it would widen,
which *Capabilities narrow and never widen* allows no exception for. Nor do they fit the
registry: its entries are built from stored defaults, and these per request from the
names it resolved and its backend.

**An agent is told only of the built-in tools it was granted.** One granted
`builtin_tools: []` still read the sections on the file tools and the shell, deepagents'
host paths and langchain's `write_todos` prose, because `GrantedOnlyMiddleware` takes a
tool out of the request and none of what describes it -- and a model told of a tool
calls it, spending each call on a refusal. The file tools' section now names only those
held, and the shell's, with the host paths, appears where `execute` is. deepagents and
langchain write their prose whatever the grant, and `BuiltinToolsMiddleware` takes
theirs out by block, reading what the request holds: `GrantedOnlyMiddleware` sits just
inside `ModelReplyMiddleware`, ahead of the tools' own middleware, so the request they
see holds only what was granted, and an ungranted call is refused once, where a `grep`
of `a|b` was split in two and refused twice. Result clearing alone is handed the grant,
being first so it measures what the summariser counted. `TodoListMiddleware` itself
stays, and only its prose goes. A grant that changes the prompt changes the tool list
too, which Anthropic caches ahead of the system prompt, so no cache is lost that was not
already. Where to write moved to the session's section, since it holds for an agent with
only the shell. *(2026-10-18.)*

The rule holds sentence by sentence. *What your tools returned* names only the reading
tools held -- `glob` only beside `read_file`, since a file found and not opened is a call
spent on nothing -- and with none says to call the tool again; with the shell, not that
nothing reads the files, since the shell may. Memory is saved with `edit_file`, else
`write_file`, never the shell, which may run where `/memory` is not. An agent holding
neither, as the shipped `operator` does, is told in the guidelines that its memory can be
read and not added to, and not in the memory section: a request declining memory keeps
that section as the cached prefix while its file is denied. No subagent is handed memory;
deepagents gives it only to `mode: fork`, which kingfisher refuses. *Since 2026-10-26
there is no memory section: memory is described in its block alone, so a request
declining it is told nothing of memory and its file is still denied.*
deepagents' own tool descriptions name only held tools too, in its wording where it has a
variant: it picks `execute`'s and `grep`'s itself, but from every built-in, since it runs
before the grant is applied. `edit_file`'s claim to error on a file not read first was
false for every agent -- it checks only the path and permissions -- so it becomes a reason
to read first, and goes where `read_file` is not held; its indentation line, which speaks
of the read output, keeps only the indentation there. *(2026-10-18.)*

## Source-id access

**An audience lives with the thing it is about.** An agent or subagent writes
`source_ids:` for who may reach it, a tool writes its lock in its own file, and a
skill's lock is its entry in `skill_locks.yaml`, beside the definitions -- *Reversed: a
`skills:` entry says who is told about that one* has why there. Nothing else is
central: the vocabulary is what these lines write, collected at startup. An audience resolves into an ordinary
`Capabilities`, so nothing downstream changed: an ungranted tool is never attached to
the graph and an ungranted subagent is never compiled. *(2026-08-31.)*

The rule that makes it safe to add to an existing definition: **`source_ids:` is the
default audience for everything the definition holds.** So an omitted or plain-list
`tools:` keeps its exact meaning, and a tool's or skill's own lock is always an *and*
with the definition's own line -- the only way to reach either is through the
definition holding it, so naming a source id from outside that line adds a second
requirement rather than replacing the first. A definition with
no `source_ids:` line is reachable by everyone, and `kingfisher list` builds and prints
the report of every such definition -- default-open must not also be silent. A plain
start says nothing, and builds nothing for it.

**A tool may say who may use it, in its own file.** `ToolSpec(tool, source_ids=[...])`
is an **and** on every grant of that tool, and the tool's only lock: nothing an agent
writes can widen or narrow it. A deployment whose tools are written in Python had
nowhere else to put it -- its translation to a LangChain tool dropped the field -- and
writing it on every agent that grants the tool is the line one of them forgets.

It is applied where the grant is resolved, not where the catalogue is read: taking the
tool out of the catalogue for a caller would have a definition naming it refused by
`refuse_unknown` for that caller alone -- the failure that reversed the central
`access.yaml` below. So the build takes it out of the grant, `kingfisher list` and the
run report out of what they say is offered, and the ledger stamps a result no wider than
its tool, each through `core.definitions.tools.spec.tools_shut`. A subagent's own tool
is held back the same way.

**The audience is kingfisher's record, not the tool's `metadata`.** `BaseTool.metadata`
was the obvious home and is wrong: LangChain passes it to every callback, so an audience
kept there is in the trace of every call. It lives on the `FoundTool` the loader makes,
never on the LangChain object. *(2026-10-16.)*

**A datazone is a second field, held as one more name.** A caller is in at most one
datazone, besides the extra ones below, and a subagent or tool may require one; an agent may not, because it runs in
whichever datazone its caller names. A prefixed source id -- `datazone:finance` in
`source_ids:` -- would have needed no new field, and was turned down for that reason: a
caller has exactly one datazone and any number of source ids, and folding one into the
other would leave "exactly one" to whoever builds the caller's list.

Inside, it is one more name, deliberately. A caller's datazone joins their source ids
as `datazone=finance` in `held_by`, and a definition's becomes one more name
its audience requires -- so every reach check asks it too, and the ledger stamps a zoned
result with no new column. The prefix is refused as a source id. On its way in it rides
among the caller's source ids as a `Datazone`, a `str`: the dozen doors before `held_by`
pass it on unread, where a second parameter would be one more each had to remember. A
caller in no datazone reaches only what names none -- the closed answer, as for a call
naming no caller. An agent naming a tool from another datazone is not refused at
startup: the tool is left out of that caller's build, and works for a caller in its
zone. *(2026-10-16.)*

**The operator's listing prints both.** A tool's own audience is a line of its own,
`tool sql_query  [sales_db]`; a subagent's own tool is named `counter::count`, because
the file it lives in sits in a folder that does not name its subagent. A datazone
is printed beside the source ids, not folded in, because a subagent writing only
`datazone: finance` was listed as `[*]` -- everyone. Nothing gets a roll-up: each lock
is one line in one place, with nothing that could differ from it. *(2026-10-17; the
skills roll-up went with per-entry skill locks, 2026-10-30.)*

**A session keeps the datazone of its first zoned turn.** A datazone decided which
tools a turn was handed and nothing after: a session answered to its pinned agent, which
has no datazone, so a finance turn's results sat where any caller of that agent could
read them with `artifact` or carry the session on from no datazone. The zone is pinned
beside the agent, in `.harness/datazone`, and a session's audience is its agent's and
that zone, so every door that asks the pin asks the zone. The first *zoned* turn's
rather than the first turn's: an unzoned turn holds nothing a finance caller may not
read, so a finance turn may carry on an unzoned session, which from then on answers
only to finance. Taken from the caller's datazone rather than from the ledger's stamps
on what the tools returned: a supplied graph keeps no ledger, and the caller's zone is
what decided everything the turn could reach. *(2026-10-19.)*

**Nesting datazones are the deployment's to expand.** A deployment whose zones nest --
a caller in `pmvep` also in `common` -- passes `extra_datazones=["common"]` beside
`datazone="pmvep"`, each held as one more `datazone=` name, so everything that asks a
zone asks the extras. Kingfisher keeps no map of the nesting, for the reason covering
went: what a caller is entitled to is the deployment's to work out before it calls.
**Not taken:** a list of zones on each definition, `datazone: [pmvep, hr]`, because a new
child zone then means an edit to every shared tool above it; a file telling kingfisher
the nesting, because it is a central table again, as `access.yaml` and `source_ids.yaml` were; and
paths as zone names, `common/pm/pmvep`, because a zone that moves is renamed everywhere.
**The session pin became the set, matched exactly.** Matched by holding, as one zone
was, a caller in a zone below would reach a session pinned to the zones above it and
leave its own zone's results there, and one with fewer would read what the others'
tools returned. Pinned to the caller's own zone alone, a caller expanded differently
next time would read what the extras returned. The cost: when a zone's parents change,
its earlier sessions can no longer be reopened. `Caller.datazone` stays the one zone
the caller is in, told apart from the extras by the held name's type, because no tool
has asked for more. *(2026-10-23.)*

**Who holds a tool is printed under each holder.** Each agent and subagent prints
`tools:` and `builtin tools:` lines beside an agent's `subagents:`, so which agents list
`http_fetch` needs no file opened. Under the holder, not as a roll-up by tool: listing is
the one way to hold a tool, and a roll-up would print that list again sorted the other
way. A tool is spelt as the offered tools section spells it, so it reads the same under
every agent.

A star prints beside what it covers today, `* — today csv_profile, ...`, since the names
alone read as fixed and a star also covers what is added later. A subagent's is not
expanded, `* — whatever the calling agent holds`, because a subagent never gets more than
its caller; its `--json` `names` are only its own tools. A scoped listing answers each
line from the same `offers_tool` that filters the `tools` section: a second answer would
hand back under an agent a tool that section withheld. *(2026-10-18.)*

**Reversed: a `tools:` or `subagents:` entry says who reaches that one.** Written long,
`{name: X, source_ids: [...]}`, an entry was a lock per agent: an *and* with the
definition's own line and with the thing's own lock; a compiled subagent wrote it as a
`tools` mapping of name to audience. Each thing has one lock now, in its own file, and
an entry is its name. **One place to read**: who can use `http_fetch` is answered by its
tool file, not every agent that lists it, and a lock on each agent's entry is the line
one of them forgets. Who may use a tool in an agent is three checks, each in one obvious
place: the caller can open the agent, the agent lists the tool, the caller passes the
tool's lock. **Per-agent control is by listing.** The one case lost is the same tool
locked differently in two agents, which the deployment this was decided for does not
need.

A long `tools:` or `subagents:` entry writing `source_ids` is refused
at load, saying where the lock goes, as is a compiled subagent's `tools` mapping and a
long `subagents:` entry with nothing beside its name. A ledger stamp is the definition's own audience joined with the tool's
lock. The shipped `analyst` grants `auditor` bare, so an `audit_log` caller of `analyst`
reaches it, which `auditor`'s own line already admits. *(2026-08-31. Reversed
2026-10-18.)*

**Reversed: a `skills:` entry says who is told about that one.** Written long,
`{name: X, source_ids: [...]}`, an entry was a lock per agent, the last kind still
locked that way once tools and subagents moved. A skill has one lock now, in
`skill_locks.yaml`, and an entry is its name. **One place to read**, for the reason tools
moved: who is told about `audit` was answered by every agent listing it, and the
listing needed a roll-up by skill to show a use wider than its neighbours. The case lost
is one skill told to different callers in two agents; per-agent control is by listing,
as for tools. *(2026-08-31. Reversed 2026-10-30.)*

**The lock file is the deployment's, beside the definitions, not in the skill's
folder.** A vendor's pack is replaced whole on its next release, and a lock kept in it
goes with the old copy without a word, so the skill is told to everyone; and the agent
can read everything under `/skills/`, so the policy would be in its reach. Beside
`models.yaml`, the shell is kept out of it as it is out of that one. The cost is that a
skill folder copied to another deployment does not carry its lock, which is the right
way round: who is told is that deployment's to decide. **YAML, not a `SkillSpec` in
Python**: a tool's lock is Python only because the tool is, and a lock is names, which
an agent file already writes in these words. **What fails shut**: a lock naming no
skill, a bare name two folders offer, and one skill locked twice each stop startup, since
a renamed skill or a second answer would otherwise leave it told to everyone or to the
wrong people; a file that will not load shows a scoped caller no skill at all. **A
subagent's own skill takes none**: it reaches whoever reaches that subagent, and hiding
it from some of them would hand them a subagent its author never tested.

**An old entry is refused file by file, with the lines to paste.** Refused where the
agent file is read, not once the catalogue is whole, because some paths build from a file
without the catalogue's check, and one of those reading the entry as a plain name would
tell the skill to the agent's whole audience. So two agents that disagreed are not shown
side by side: each pasted lock is accepted until the second, which `skill_locks.yaml`
refuses with both audiences and neither picked. Converting them automatically was not
taken: the narrower would take a skill from a caller who had it yesterday, and nobody
would have chosen that. *(2026-10-30.)*

**A lock says who is told about a skill, not who can read it.** A caller it shuts out
is not told of the skill, no refusal they are given names it, and the file tools are
refused it; but the shell reads every skill's folder through
`$KINGFISHER_SKILLS`, whoever is calling. What a skill's procedure reaches is guarded by
its tools' locks, and a secret belongs behind a locked tool rather than in a skill's
text. Not taken: a skills folder and sandbox grants per caller. That is a link folder
per audience, read grants per skill in three fences, and the caller's skills worked out
before every session is opened, about #1162 again; it would still leave a skill another
caller's turn read in that session's conversation, and a deployment's own shell that
ignores the narrowed catalogue. *(2026-11-01.)*

**Not taken: a skill's lock in its own `SKILL.md`.** The Agent Skills frontmatter has a
`metadata:` map, which deepagents parses and leaves out of the listing it shows the
model, so a lock there could be read. Three things keep it out. The listing tells the
agent to read `SKILL.md`, frontmatter and all, so the policy would be in the model's
context, where a caller is otherwise shown none of it. A vendor's skill pack is a file
the deployment does not edit -- the reason `ToolSpec` wraps a tool rather than changing
it. And the format is deepagents', unchanged, whose `metadata` holds strings only, so a
requirement written as a set `{a, b}` would need a spelling of its own. Little is lost: a
skill was never a boundary, and the locks that matter are on the tools its procedure
needs. *(2026-10-18.)*

**Not taken: `sources` and `data_zone`, or an alias for either.** Asked for so a
client's own tool spec, which spells them that way, would match `ToolSpec`. It would
not have removed the client's conversion: their spec is a class of its own, shared beyond
kingfisher, and `TOOLS` reads anything that is not a `ToolSpec` as a bare tool, open to
everyone. Their `sources` also combines names differently -- an all-of tuple of any-of
groups -- which no rename carries. A rename would have cost a clash: `source` already says
where a definition was found, as `source: bundled` in the very entries that may write an
audience, as `FoundTool.source`, and as deepagents' own `sources=`, which is why the
glossary avoids it. An alias would be two names for one thing, and on `ToolSpec` alone.
Reading the foreign class by attribute name was refused too: a lock is read with
`getattr(..., ALL)`, so one renamed field would open a tool with no error. The
conversion is the client's, in one function its own test drives through kingfisher's
loader. An empty audience is refused here, so a tool their spec shuts to everyone is
left out of `TOOLS` rather than locked with a name nobody is given -- which a caller
presenting it, or any unscoped call, would still pass. *(2026-10-23.)*

**Reversed: a central `access.yaml` listing every asset by name.** Built in full --
vocabulary, per-asset audiences, reconciliation against the catalogue, two load reports
-- then replaced within the same branch. What killed it was not taste. A central table
can name an asset the workspace no longer offers, and that stale entry had to be
*dropped* rather than reported, because the grant it produced reached
`Offering.refuse_unknown` and turned every turn into a refusal. A definition *is* the
asset it is about, so that failure has no shape now, and the reconciliation and its
reports went with it. What survived: `UNSCOPED`, the refusal of a call that names no
caller, the per-turn re-check of a session's pinned agent, and the closed vocabulary,
until *Reversed: `source_ids.yaml`*. *(2026-08-31, reversed the same day.)*

**Reversed: `for_groups` and the `Caller` handle.** A caller said who they were once and
reused the handle; now every call takes `source_ids=`. Counted before removing: zero
production callers, and the one consumer serving several callers passed `source_ids=` at
all seven call sites. The stated benefits did not survive checking: the grant it
resolved once measured **0.81 microseconds**, because what each name covered was worked
out when `source_ids.yaml` loaded, and refusing an unknown source id "at the boundary"
gained one call, since the vocabulary refused one before any agent was built. What was
real was script ergonomics, and one accident: the reader of `source_ids` took anything
but a tuple as *no opinion*, so the handle's coercion was the only reason `["A"]`
narrowed. Any sequence now means what it looks like, and a bare string is refused.
*(2026-09-03.)*

**An audience list is an `or`, and an entry of it may be an `and`.** A requirement --
several source ids held at once -- is a set written as one entry of the list,
`[audit_log, {sales_db, pii}]`: or-of-ands, the shape access rules take, out of one field.
*(2026-09-01.)*

**Reversed: covering and named requirements.** `source_ids.yaml` once said what a name
stood for: `warehouse: [sales_db, audit_log]` covered both, and `sales_db_pii: {sales_db,
pii}` named a requirement no caller could present. Both went. **Covering is identity**,
and who a caller is has been the deployment's since *Who may continue a session is the
caller's to decide*: kingfisher has no users, only the source ids a call names, so a
deployment expands its own roles before calling, in the code that already decides who its
callers are. **A named requirement was only a name for the inline one**, kept so a
requirement two files share changed in one place; each file writes the set now. And the
shipped example's own case for covering -- "`warehouse` appears on no definition in this
set" -- was false, since `auditor.yaml` listed it beside the two names it covered. What
went with them: the transitive closure, the refusals of a covers loop, a requirement loop,
a covers list handing out a requirement and a caller presenting one, the listing of what a
name requires, and the scan refusing the retired `contains`/`all_of` keywords line by line
-- a body of any shape is now one refusal saying where each moved, with no migration.
*(2026-10-19.)*

**Reversed: `source_ids.yaml`.** The vocabulary is collected from the definitions -- every
name a `source_ids:` line, a `ToolSpec` or `skill_locks.yaml` writes, and every datazone a
subagent, tool or skill lock requires -- and nobody writes it down. Two reasons. Kingfisher holds no
model of the deployment's identities, and the file was the last place it kept one: a list
of the names a deployment hands out. And a missing file switched every lock off in
silence: a deleted or misnamed file left each `source_ids:` line inert and, since *A
session keeps the datazone of its first zoned turn*, every session's pin read by nothing.
So checking is on exactly when one lock exists anywhere, and with none, naming a caller is
refused as it was with no file. **Traded: refusing a misspelling at startup.**
`source_ids: [sales_bd]` starts, and locks its definition shut to every `sales_db` caller;
`kingfisher list` prints each name in use beside the definitions using it, which is where
the misspelling shows. **A name no definition uses is accepted and opens nothing**, a
caller's source id or datazone alike: refused, a call would pass or fail on which locks
exist that week. A name beginning `datazone=` is still refused, in a definition and from a
caller. Collected *for now*: a declared flat list beside the definitions is the way back
if misspellings bite, and it would only add a check. `seed` still leaves a locked
definition behind, since copying one switches on access control where it lands. No
migration: a file left in a deployment is read by nothing. *(2026-10-19.)*

**In Python, a requirement is a set, and a list inside an audience is refused.** The
only Python spelling of *all of* was `{"a": None, "b": None}`, which nobody types; a set
became one source id spelled `"{'a', 'b'}"`. A set now reads as the requirement it looks
like. A list or tuple inside the audience is refused rather than read as *all of*,
though a caller's own format may nest it that way: a bracket whose meaning depends on
its depth is misread in the direction that widens -- `(a, b)` at the top is *a or b* --
and one bracket per operation makes that impossible at any depth. The `--json` listing
still nests a requirement as an inner list, because JSON has no set; handing that back
in is refused rather than misread. *(2026-10-16.)*

**Reversed: `refuse_dead`, the rule that an entry audience must overlap its
definition's.** Measured, it had no true positives left and one class of false ones. An
entry audience is already an **and** with the definition's, so `[senior]` under
`[analysts, auditors]` is a good second requirement, and the fault it meant to catch --
`[auditors]` under `[analysts]` by someone trying to widen -- is the same shape, so no
rule can separate them. What survived is the looking: `narrowing_in` feeds
`AccessReport.narrowed`, said once beside `unrestricted`. The typos it really caught were
`refuse_undeclared`'s, refused by name until *Reversed: `source_ids.yaml`*.
*(2026-09-01, both the same day.)*

**`builtin_tools` takes no audience, and that is not an omission.** deepagents registers
its own tools, so kingfisher can filter them but never leave them out of a graph -- a
live run was measured where a model called `execute` from memory. Gating them here would
promise a boundary it cannot keep. What gates them is which *agents* a source id may
open, since an agent declaring a read-only builtin set cannot yield the shell to anyone.

**Out of reach reads as not offered.** An asset a caller's source ids do not reach is
absent from listings, from the "this workspace offers ..." in a refusal, and from the
report of what a run withheld -- so nothing lets a caller enumerate the catalogue by
guessing. What can be asked of a tool or a skill is whether an agent this caller reaches
offers it to them, and of a tool whether they pass its own lock.

**Reversed: the withheld report hides only what source-id narrowing removed.** The
exception held that what an agent never declared is a fact about the agent. Measured:
`list --as B` showed `tools: ['line_count']` while a run as `B` was told
`1 tool(s) not granted: secret_export`, a tool no definition `B` reaches offers; the
caller supplies `capabilities`, so narrowing their own grant handed them the catalogue.
The report now asks the listing's question through the same `offers` in
`core.access.reach`, since two readers answering what a caller reaches is how these came
apart. With no vocabulary, or under `UNSCOPED`, `offers` admits every name. Skills are
compared by the skill each spelling means, so a lock on `catalogue::audit` hides
`audit` too. *(2026-10-13, from an architecture review.)*

**A scoped view is filtered in the record, not at a renderer.** Measured through the
real command, `--json` handed a caller holding one source id the name, file and subagent
chain of every definition out of reach, plus the vocabulary, every audience and the
access report: `Inventory` filtered two fields, the text form covered for the rest, and
its own comment claimed the names were already filtered. `inventory` filters now, so
every renderer is handed the same truthful record, and what a caller reaches is computed
once for every field. The vocabulary, the audiences and the access report are the
*policy*, and a caller reading their own view is not the operator checking it, so a
scoped view carries none of them. **The rules search the whole rendered output for a
name that should not be there**, in both forms, rather than naming the fields that
leaked: a field added later would leak past a field-by-field assertion. *(2026-09-26,
from an architecture review.)*

**Nor for the fields naming a subagent, until 2026-10-12.** A subagent's own tools and
skills, the compiled and shadowing ones and their faults were carried whole, invisible
to the rule above because its fixture held no `subagents/`; a caller holding `B` was
shown seven fields of names for subagents only `A` reaches. They are kept to the same
`for_caller_subagents` answer now. Orphaned folders belong to no definition to filter
by and are the operator's diagnostic, so a scoped view leaves them out. A scoped
listing's exit status follows the view. The rule's fixture holds subagents out of reach,
valid and faulty. *(2026-10-12, from an architecture review.)*

**It did not hold for the tool and skill catalogues at all.** `reaching("tools", ...)`
looked up audiences under a key the walk never built, matched everything at `"*"`, and
filtered nothing -- replacing the call with the unfiltered tuple left all 2,167 tests
passing -- so a caller was shown tools and skills only agents they cannot open offer, and
each tool's file. A listing asks whether **any agent this caller reaches offers it to
them**, which is `offers`, with a tool's own lock applied beside it. Three things about
that walk were each a silent mutation until a rule held it. **Reachable definitions, not
all of them**: `["*"]` means anyone who reaches *that definition*, which a run gates by
the caller opening it and a listing must gate itself. **`["*"]` ends the walk**: `ALL`
is the string `"*"`, so a union would collect the character; an unset `tools:` or
`skills:` offers nothing, and the filter reads what the definition resolved to for this
caller. **Skills are compared by identity, not spelling**: `audit` or
`catalogue::audit`. *(2026-09-27, from an architecture review.)*

**Nor for the faults, until 2026-10-13.** The complaint about an undeclared source id,
gone since *Reversed: `source_ids.yaml`*, went into `agents_error` and `subagents_error`
whole: a caller holding `B` was handed a subagent out of reach, its source id and every
declared one, beside the `access: null` that exists to withhold them, and exited 1.
**The faults are not all filtered the same way, and the differences are the whole of
it.** A misfiled skill is loaded and offered, so it is kept to what reached
definitions offer, as `skills` is -- emptying it would take away the one skill fault a
caller can act on, and a rule holds that so the three cannot collapse into one
`if scoped`. A skill that would not load, or nested too deep, has no name to filter by
and is the operator's diagnostic. A skill named twice is kept for a caller its lock or
the grants keep it from, worded without its name: startup refuses the file whoever asks,
so dropping it would call a deployment that will not start fine. The fault maps key
agents as well as subagents, and a subagents-only fixture left the agent half unheld --
the only survivor of that review's twenty-one mutations -- so each fixture holds both
kinds. *(2026-10-13, from an architecture review; a skill named twice 2026-11-08.)*

**The HTTP surface asked who was calling and authenticated nobody.** It went on
2026-09-15; its decisions stay as the record. Reading source ids off a header was
shipped but never defaulted, so trusting one was a line somebody wrote. A policy with
no identity source, or a source with no policy, refused at startup -- the second is a
server somebody believes is locked down and is not. `UNSCOPED` was unreachable over
HTTP: it is a value a person types at a call site they can see, and from a request it is
one a bug can produce. **The caller gets a code, the log gets the reason**: a session out
of reach answered as a wrong id does, and an undeclared source id got a body naming no
source id while the logger got the list. What the
library still does: every call names its caller with `source_ids=`; `kingfisher run
--as UNSCOPED` passes `UNSCOPED` on purpose; a turn in a session whose agent the caller
cannot reach raises the `UnknownSessionError` a wrong id does, and `session` answers
`None` for it. *(2026-09-01.)*

**A turn checks who is calling before it touches the session.** The per-turn re-check
the `access.yaml` reversal lists among its survivors was performed by nothing: every
turn after the first returned the pinned agent unasked, so a caller holding another's
session id ran in it with everything that agent grants. The test named for the case
never pinned an agent. The check is the first thing a turn does, before the session is
marked used, claimed or written to -- refused at the agent, the caller's files were
already in the session's inputs, which was measured. The refusal is word for word an
unissued id's, so holding a real id teaches nothing. *(2026-09-15.)*

**Who may continue a session is the caller's to decide.** A caller holding another's
session id, and reaching its agent, continues that conversation and sees all of it.
Measured on 2026-10-17: a caller holding `B` was shown a result from a tool only `A` may
use, run earlier in the session. Three fixes were turned down. Gating on the results'
stamps leaves out what carries none, the uploads and the conversation itself. Pinning a
session to whoever started it decides who owns a conversation, which kingfisher cannot
know. Hiding the results cannot hold, because the model's replies repeat them.
Kingfisher has no users, only the source ids a call names, trusted as given; who owns a
conversation is the deployment's knowledge. So source ids decide what a turn may use --
its agent, tools and subagents -- never what the conversation already holds. The stamps
stay, as the record a caller reads off `RunResult.ledger`. *(2026-10-17.)*

**One reader of what a caller says.** Naming an agent and reading a session each tested
for a tuple, so `["B"]` opened an agent restricted to `A`, and `"B"` got through both.
`core.access.checks.held_by` is the only place that decides what a shape of `source_ids`
means, and `test_one_function_reads_what_shape_a_caller_s_source_ids_are_in` holds that
across the package. `with_datazone` is the one other reader, and asks only whether it may
append a datazone, leaving a bare string for `held_by` to refuse.
*(2026-09-15.)*

**One walk of the definitions, for three questions.** `audit` reports what the locks
leave open, `collected` gathers the names they use, and a listing what each says;
`core.access.checks.walked` yields `(kind, name, said)` once for all three. Shared and not
merged: a report that stopped at the first fault would be a refusal. *(2026-09-16.)*

**One reader of what a definition says, and one narrowing of it.** The narrowing of a
definition's audienced fields was written out six times while `AUDIENCED` already named
the three fields. `core.access.reach.stated` and `narrowed_for` are the one of each,
beside `reaching`, because a kind may not hold a helper the kinds share. `narrowed_for`
returns the three selections and never a `Capabilities`, deliberately: an agent widens
`models` where a subagent leaves it unset, and `memory` is an agent's to state, so the
axes no audience touches stay with the definition. *(2026-09-16.)*

**Reversed: `groups.yaml.example`, shipped in the package and placed by
`ensure_layout`.** `seed` names `source_ids.yaml` in a skip message, and no example of it
could be reached from an installed deployment. True, and the example still did not help,
visible only by running it: it ships *one* vocabulary, so seeding this repository's set
said `declare analysts, auditors, senior-analysts` beside a file declaring
`readers, writers, staff, senior, senior-writers`. So the remedy travels in the message,
built from the names actually missing -- one line, the union across every skipped
definition, because per-definition copies are overlapping partial lists. That
remedy went with *Reversed: `source_ids.yaml`*: there is no file to write.

**`models.yaml.example` stays, and the asymmetry is the point.** `models.yaml` is
required with no fallback, and its example is a hundred lines of annotation nothing else
carries; its missing-file error already prints a minimal catalogue inline. A locked
definition is still not seeded by default: copying a lock would make access control
something a deployment inherits rather than adopts. *(2026-09-02, reversed
2026-09-04.)*

**`groups` is `source_ids`.** The concept did not move; the word changed everywhere it
appeared. Renaming the definitions' key alone was the first shape and the wrong one: it
leaves a reader two words for one thing. **The prose noun is "source id", never bare
"source"**: that word means *where a definition was read from* here --
`definitions_source`, `access_source`, `skill_sources`, `models.source`, and 197 bare
uses. **The shipped example's vocabulary moved with the key**, from job titles to
names of sources such as `sales_db` and `audit_log`, because job titles teach the wrong
reading of the key. No compatibility window, on the precedent the export table
set at 0.1.0: `run(groups=)` is a `TypeError` and `groups:` an unknown field. One
spelling fails silently, stated rather than discovered: a file still named `groups.yaml`
is no file, which means *no policy*, so the workspace is reachable by everyone with
nothing red -- accepted as the documented meaning of an absent vocabulary.
*(2026-09-15.)*

**One place asks who is calling.** A call naming nobody under a policy was refused at two
of three doors; reading a session answered, because `held_by` returns `None` for no lock
anywhere, nobody named and `UNSCOPED`, and every reach check reads `None` as everything
-- wrong for the second, and the answer named the agent someone else's session is pinned
to. `caller_holds` is the refusal and the lookup together, and `_prepare_steps` and
`Kingfisher.session` go through it. `_agent_named` is not a door: it filters on what
`_prepare_steps` found, since a second ask could only repeat the answer or refuse what
the first had already refused. Housekeeping takes no caller:
`sessions()` naming nobody is the operator's view of every session, and deleting acts on
a `Session` handle already handed out. `kingfisher reap` passes `source_ids=UNSCOPED`
where it reads a session, which is what a caller who means no caller writes, and
`kingfisher list` stays exempt -- read-only, run by whoever has the policy in front of
them. *(2026-09-18.)*

**A subagent's own line is a ceiling at build, where it had been one only on paper.**
`formats.md` makes a subagent's `source_ids:` its intrinsic ceiling and the default
audience for its entries, and the listing read it so, but the build never asked.
Measured through `build_agent` with the guide's `reviewer` and a caller in `C`: a
subagent written `source_ids: [A]` built because the agent named it, with tools, skills
and helpers its entries keep from `C` -- the build a caller in `A` got. The shipped
`auditor` never showed it, because `analyst` narrows the same tools the same way. A
subagent its own line does not reach is now left out of what an agent activates, and
what a built one holds goes through its `declares(held)` before the request's grant,
while what is refused stays the file's own names, so a typo is refused whoever calls.
Helpers are narrowed by the activated set, not the grant, which may be `"*"`. The tests
build the guide's example for `C` and the control for `A`. *(2026-10-12.)*

**What a caller is told about subagents follows the same reach as the build.** Measured,
a caller in `C` with subagents written `source_ids: [A]` was told `insider` was not
granted, saw it on a listed chain, and was shown its model in the report of subagents
running on the host. The build and both run reports drop a subagent through
`within_reach`, the host report reads the build's roster via `for_the_caller`, and a
listing's chain is kept to `for_caller_subagents`. *(2026-10-12.)*

**A refusal of a subagent nothing defines offers only the ones the caller reaches.** It
listed every definition after `offered:`; both refusals list through `offered_to` now.
Whether one is raised is unchanged: a typo in a file is refused whoever is calling.
*(2026-10-12.)*

**A name a request writes reads the same whether nothing defines it or it is out of
reach.** Measured with a real turn, a caller in `C` under an agent writing
`subagents: ["*"]`: naming `ghost` was refused, naming `insider` -- defined, kept from
`C` by its own line -- ran without it and said nothing. So `C` could tell a real name
from a typo by guessing, which *out of reach reads as not offered* exists to stop.
Closing the gap was chosen over rewording the guide, and for a request the rule that a
refusal must not depend on who sent it is reversed: it now depends on who sent it,
because that is the only way it can stop depending on what exists.

A request's own names are settled by `settled_request` in the service, while still apart
from the grant and the agent: the build is handed the two combined, and a grant listing
a subagent out of `C`'s reach would have `C` refused for a name `C` never wrote. Where
both offer every subagent, a name out of reach is refused in a typo's words; where either
is a list, it narrows the request silently, typo and out-of-reach alike. A bare `x` with
two definitions means the one the caller reaches, and `"*"` expands to what they reach.
A file's mistakes stay caller-independent -- a subagent nothing defines, two of a name or
a loop is the file's fault and no caller can fix it -- and an agent's names are checked
as its file wrote them, by `refuse_misnamed_by`, so a typo behind an entry audience is
refused for a caller it excludes too. Three refusals still name a definition out of
reach, because no true wording hides that it exists: a file naming a bare name two
definitions share, an agent's file naming both, and a loop through definitions the
caller cannot reach. *(2026-10-12.)*

**Naming a caller where nothing narrows is refused, at one door.** With no lock
anywhere any name narrows nothing and the answer is unrestricted. A turn was
refused for it and a listing was not, so `kingfisher list --as marketing` printed the
whole catalogue and exited zero -- read as what marketing reaches, not as a workspace
with no policy. It is the state the HTTP surface refused as "a server somebody believes
is locked down and is not". The refusal is in `held_by`, so every door shares it; the
turn's own copy had also refused `UNSCOPED`, the one value meaning *no caller*.
`UNSCOPED` and an empty sequence pass; a name does not. *(2026-10-14, from an
architecture review.)*

**A bundle that will not import is told to every caller, and that is not a leak.**
Definition-scoped faults are filtered to a caller's reach, and `bundles_error` is not.
`warm` reads every bundle and the service constructor calls it, so a bundle that will
not import stops the deployment before any request names a caller -- measured -- and
withholding it would hide why that caller's own run refuses to start; `subagents_error`
is kept for the same reason. Each bundle is read on its own, so a failure is named by
whose folder it was in and every broken one is reported. The traceback is carried over
the re-raise on purpose: `test_a_defect_reaches_the_refusal_it_is_filed_under` keys a
refusal by the deepest frame inside the package. *(2026-10-14, from an architecture
review.)*

**A caller is told only what some path reaches, and a declaration is not a path.**
`formats.md` promises to hide "an asset a caller's source ids do not reach", and "no
definition they reach declares it" left three gaps, each measured against the real
build. A tool or skill a reached subagent declares and no reached agent grants: `ceiling`
and `subagent_skills` gave the subagent nothing while the listing offered the name, so
`offers` is asked of reached *agents* -- a subagent is never a widener. And a subagent
its own line admits but no reached agent names: a request naming it wired nothing,
because `Capabilities.subagents` may only narrow what an agent declares; both
conditions are asked together in `handed_work_by`, shared by the listing and the report.
`handed_work_by`, `within_reach` and `activated` sit in `core.access.reach` rather than
in `activation.py`, which imports deepagents and would cost `kingfisher list` a provider
SDK.

The refusals are listings too, and were narrowed. What a refusal *judges* is not: a file
naming a tool nothing offers is its fault whoever asks, and a definition naming a real
tool out of one caller's reach is no error at all, which
`test_a_definition_naming_a_real_tool_out_of_reach_is_not_refused` holds -- narrowing
the judgement would refuse one file for some callers and not others. Unscoped, an
operator sees everything, including the subagent nobody activates, which is what they
read a listing to find. *(2026-10-14, from an architecture review.)*

**What a caller reaches is read from the catalogue's own spelling, and asked of every
agent they can open.** Four gaps, each found by mutating the guarded thing rather than
by reading. `offers` compared `csv_profile::csv_profile`, the documented long form,
against the catalogue unspelt, so a scoped caller was told they reached no tools while
the build handed them one; `placed` is passed as `same=` now. Two readers asked a spec
raw and leaked a moved tool's path and a subagent out of reach; both read
`declares(held)`. A refusal about a file listed only what the agent being built names,
but a *file* is fixed by editing it and may name anything the caller reaches through any
agent they can open, while a *request* is bound by the agent it opened; `offered_to`
takes `by=` for the difference.

The fourth was a guard over nothing, twice. `agents_to_ask` filtered by the caller's
reach and short-circuited an unscoped caller, and mutating either away left the suite
green: `narrowed_for` already narrows every subagent an unopenable agent names away, and
`handed_work_by` answers an unscoped caller itself. A condition restated one level up
from the place that holds it is the same defect as a rule that cannot fail. Both are
gone, and the ten mutations of this slice all bite. *(2026-10-15, from an architecture
review.)*

**`opened_by` is the operator's answer about a caller, not the caller's own view.**
`Kingfisher.opened_by` says which of one caller's source ids and datazones open something
under one agent, and which single name they do not hold would open more. A scoped listing
carries no vocabulary and no audiences, because those are the policy; `would` is policy
by construction, naming a lock the caller cannot pass beside the name that passes it. The
line is not that a terminal is safer than a library. `list --as B` promises to be B's
view and must be exactly that, while this answers *about* B to the deployment that built
the service and already holds the catalogue. Nothing in the code carries the difference,
so the next reader finds this unfiltered beside a listing that filters and reaches for
consistency, which is the change not to make. A deployment that forwards it to its own
callers has handed them the vocabulary, and the docstring says so. *(2026-10-26, #1096.)*

**A name opens something when it sits in an audience entry the caller satisfies, and
would when it is the one name missing from an entry of an audience they do not reach.**
Every entry is a set, singletons included, and one walk gives both halves, so they cannot
come apart -- this section keeps recording pairs of readers that each worked out what a
caller reaches and disagreed. Two readings were turned down. *Named in an audience they
reach* over-reports: under `[{A, C}, B]` a caller holding A and B is told A opened it,
when the only entry naming A also wants C. *Load-bearing*, an id whose removal shuts
something, answers nothing under the ordinary `[A, B]` with both held, and an empty
answer reads as "none of these ids do anything". Load-bearing is still a filter over the
same record -- an id in every satisfied entry of some thing -- and arrives as a field
with its own word if it is wanted, never as a new meaning for `opens`. Zones come back
apart from the ids, as bare zone names: `held_by` refuses a source id spelt with the
datazone prefix, and folded in, "one more id would open this" and "no id can" read alike
while they take different levers. *(2026-10-26, #1096.)*

**The walk is a run's, so the answer is about a request this deployment would serve.**
The grant is the deployment's under the request's, with bare subagent names settled as a
run settles them; leaving out the deployment's grant would report an id opening a tool
no run hands out. So an empty `opens` does not tell a lock from a withholding grant, and
the lock-only question would be another call with another name. Every audience is held
jointly with the path that reaches it, one level of subagents down as the build activates
them, which is what keeps `would` honest: under an agent open to A or B, a caller holding
neither is told A or B opens the agent, and not that a zone alone opens a zoned tool
beneath it. What a definition offers is read for no caller and the walk narrows it
itself, because `declares(held)` drops what the caller cannot reach before its lock is
read, and `would` could then never name an id that opens it. Built-in tools take
no audience, so nothing opens one. Skills are walked only where one could be opened, or
the default deployment, with skills off, would send an operator to grant a name that
changes nothing. *(2026-10-26, #1096.)*

**An agent nothing defines is refused, and one out of reach is answered.** The run path
makes the two read alike, because out of reach must read as not offered. Here an agent
out of reach is the case `would` exists for, so it is answered, and the refusal of a name
nothing defines lists every defined agent; the departure carries a comment, or it gets
"fixed" back. `UNSCOPED` is refused: it means no caller, every reach check reads it as
nothing narrowing, and the answer would describe the least restricted caller there is.
`[]` is a real caller holding nothing and the most useful call, since it answers the
smallest grant that opens anything, and the refusal says to pass it. With no lock in any
definition every call is refused, because no name opens anything. *(2026-10-26, #1096.)*

**`Opened` is in `core.access.source_ids`, and the walk is in `core.reporting`.** The
records are public, as the inventory record is: a public method returning a type nobody
can import leaves a deployment unable to annotate what it got, and only a module free of
the agent runtime may export one. The walk sits beside the withheld report it has to
agree with, and not under `core/access/`: the walk needs `core.agent.activation`, which
imports `core.access` back, a cycle, and imports deepagents, which the architecture
rules keep out of `core/access/`. *(2026-10-26, #1096.)*

**The test derives both halves from the withheld report, over subsets.** Agreement
cannot be equality: the report sees only the top-level agent's universe, so a
subagent's private tools, skills entries and carried tools are outside it, and under the
default grant it answers nothing at all. Granted nothing on the audienced axes, it
reports exactly what is in reach, and
`test_what_opens_agrees_with_the_withheld_report` derives `would` as the ids whose
addition grows that set and `opens` as the ids some subset of the caller's names needs.
The subset is the whole of it. Pinned to the caller's full set of names, the derivation
describes load-bearing instead, and the fixture's caller holding A and B is what tells
the two apart. What the oracle cannot see is asserted directly. Each branch was mutated
on its own, and three could not bite until the fixture grew for them: an audience with a
dominated entry, a subagent carrying a tool under a lock of its own, and one narrowing a
skill further. *(2026-10-26, #1096.)*

**A tool is shown what its caller can use, from the walk `list --as` makes.**
`ToolContext.reachable` lists, kind by kind, what the caller a turn runs for may use, and
copies one agent as they get it: what a tool drafting an agent from its caller's own reach
needs. It narrows `inventory_for`, the per-caller listing, by the turn's grant rather than
walking again, since a second answer to what a caller reaches is how a name they cannot
reach leaks. **The turn's grant as well as their ids**: a deployment carrying a user's
permissions in the grant would otherwise see them widened, the first widening anywhere.
**The turn's grant, not the agent's**: a tool is shown what its caller may use, whichever
agent it runs under. **None of the policy**, as `list --as` carries none: no ids,
audiences or slot rules, a copy's prompt is the one this caller is sent, and an agent out
of reach answers `None`, as a name nothing defines does. A copy's gates keep to the tools
the caller reaches rather than the copy's own, because a gate may stop a tool one of its
subagents holds. **Worked out on first ask**: 30 to 100 ms on the shipped catalogue,
measured, paid only by a turn whose tool asks. **Not a dataclass**: pydantic resolves a
dataclass's field types when a tool naming `ToolContext` is bound, and importing them took
the module every tool file loads from 8 ms to 32 ms; as a plain class it is 9.5.
*(2026-10-29, #1152.)*

**A drafted agent is checked against what its drafter can use, by the reader startup
uses.** `Reachable.check_agent` reads the text with the agent reader, so the format, the
`|` prompt and the rules between fields have one copy, then holds each name to the
listing, so a name out of reach and a name nothing defines get one wording. **Any
`source_ids:` or `datazone:` is refused before it is read, never checked**: who may use a
draft is decided by whoever installs it, and an answer telling a real id from a made-up
one would let a caller find the real ones by guessing. The places a definition can say
it, not every key: `metadata` is the author's own. **A name an agent the caller can see
already has is refused, and one they cannot see is not**, since refusing it would tell
them it exists; installing that draft is refused at startup instead. **A tool is named as
the listing names it**, not resolved: `where::what` naming a file the tool is not in still
loads, and the agent runs without the tool. No trial build: the checks are startup's,
and a build would start interpreters on every check. *(2026-10-29, #1154.)*

**The agent builder is a subagent bundle, and the check is its only writer.**
`assets/subagents/agent-builder/` holds a tool listing what the caller can use, one
copying an agent, and one checking a draft and saving it. **A bundle, not catalogue
tools**: an agent writing `tools: ["*"]`, as `general` and `operator` do, would otherwise
hold all three. **No shipped agent names it**: it shows the user every agent they reach
and copies any of them, prompt included, so a deployment opts in on a `subagents:` line.
**Check and save are one call**, writing only when the check passes, and the builder
holds no `write_file`, `edit_file`, `delete` or `task`, the last because the
general-purpose helper it brings writes. So nothing it hands the user skipped the check.
**No `save_as`**, unlike every other shipped tool that makes a file: the draft goes to
`/outputs/<its name>.yaml`, since a path of the model's choosing reaches anywhere the turn
may write. **Its procedure is its prompt, not a skill**: skills are off unless a
deployment turns them on, and the builder needs its procedure on every run.
*(2026-10-29, #1155.)*

**A check that saves nothing, beside the save.** On a real model, asked for an agent only
one source id could use, which no draft may say, the builder saved about twenty drafts to
learn what the check accepted and left nine in the user's outputs. Its prompt said to save
none for that, and the agent that called it said to create no files. `check_agent_draft`
runs the same check and writes nothing, and the save still checks, so nothing unchecked
reaches the user. The tries cost the same tokens: they are the model's. Not chosen: a cap
on saves per turn, which would also refuse a user who asked for several agents.
*(2026-10-29, #1157.)*

**A drafted agent's name is one every disk spells one way.** A draft is saved as
`<name>.yaml`, and the check passed `user/operator`, saved into a folder of the outputs,
and `Operator` beside an agent called `operator`, which on a disk that ignores capitals
replaces it once copied in. A draft's name is lowercase letters and digits with single
hyphens between them, at most 32 characters -- how every shipped agent is named -- and a
name an agent the caller sees has in any capitals is taken. **Drafts only**: startup loads
any name, since nothing else makes a file of one, and a deployment's `sales_ops` keeps
loading. **In the public check, not the builder's file**, so every tool checking a draft
holds it to one rule, as it does the refusal of `source_ids:`. *(2026-10-29, #1159.)*

**A copy is one that loads, and keeps the gates its subagents answer.** Cut to a grant
without `read_file` or `task`, a copy kept its `skills:` or `subagents:`, which the
reader refuses, so the builder's own check refused an agent copied untouched. A copy
now drops those two lines when it keeps no built-in to use them with, asked of the
predicates the reader asks. **A gate may name a tool in the folder of a subagent the
agent names**, since a call that subagent makes stops on it at startup: the listing, the
copy and the check each dropped or refused one, and a copied agent lost its approval.
Only a subagent this file names and this caller reaches, not any in the catalogue as
startup allows -- under one not named the gate never fires -- and **not a compiled
one's**, which deepagents hands none of the gates. A bundled tool's own lock applies, so
one shut to the caller is refused as a typo is. **Decided in the inventory**, so `list
--as` and `Reachable` give one answer. *(2026-10-30, #1165.)*

## Models and endpoints

**Endpoints and models are separate concepts in one file.** `models.yaml` holds
both; a model names an endpoint. Model parameters live there and a definition
names a model and nothing more. An endpoint whose `key_env` is unset is dropped as
the catalogue loads, with a warning; `Models` keeps the models that named it, and
`doctor` warns about those rather than staying silent -- silence made a typo in
`key_env` look identical to a shared catalogue naming an endpoint this machine
cannot reach. *(2026-08-16, `model-catalogue.md`; `what-the-catalogue-dropped.md`.)*

**`max_retries` is the SDK's, set per model.** How patient to be with a provider that
refuses or cannot answer differs by provider and plan, so a model row says it, and the
SDK backs off and reads the provider's retry-after. Unset is the SDK's own. A `Landing`
with nowhere to keep it refuses a model that sets it, since a keyword a class does not
know is moved into the request body. Kingfisher adds no retry layer: one would multiply
with the SDK's. *(2026-10-17.)*

**The shipped definitions name no models.** A vendor's model id is portable
nowhere, and a file shipped inside a wheel cannot name one.
*(2026-08-16, `model-catalogue.md`.)*

**A wire format is named after what it speaks, and an unbuildable one is
refused as the file loads.** The Responses-API row was called `openai`, promising
what every gateway speaks and delivering `/v1/responses`, which almost none do:
`api: openai` for a gateway loaded, built, and failed inside the first turn. It is
`openai_responses`, and `model_catalogue.load` refuses an `api` naming no format,
listing what can be built. Neither half works alone: the check alone catches only typos,
the rename alone is a breaking change nothing enforces. Refused rather than dropped, and
checked *before* the missing-key drop: a missing key is a fact about one machine, an
unbuildable `api` a fact about the file, and checking it second would make one catalogue
load here and fail on the machine that holds the key.

**No Chat-Completions row was added**, though it is what those gateways speak. MiniMax
and every gateway worth pointing at publish an Anthropic-compatible endpoint, the
recommended path; a deployment that needs one adds it itself. *(2026-09-04.)*

**A row says where its class keeps each value, and a model that did not keep one
is refused as it is built.** A chat class handed a keyword it does not know moves it
into `model_kwargs` with a warning and builds anyway; for `base_url` the request then
goes to the vendor's default host carrying the gateway's key -- measured on
`ChatOpenAI`. `WireFormat.lands` records where each value lands, and `build_model` reads
every value back through it, so the check holds for a row from anywhere. `temperature`
and `top_p` are not read back: `ChatOpenAI` drops `temperature` for `gpt-5`, which
rejects it. A refusal never quotes a key -- a class that loses the endpoint's key falls
back to one from the environment, and the message goes to a log. *(2026-09-24.)*

**A deployment adds a wire format through a setting, in Python.**
`KINGFISHER_WIRE_FORMATS` names a zero-argument callable returning `WireFormat`s by
name, the convention `KINGFISHER_SESSIONS` follows, merged over kingfisher's two as the
catalogue loads. Each endpoint carries the format its `api` resolved to, so building a
model never looks a name up again in a table that might not hold it.

**Considered and rejected: a `Kingfisher(adapters=...)` argument.** `api` is checked in
`config_from_env`, before the constructor sees an argument, so the check would have had
to move later. And `kingfisher doctor` and `run` build their own instance with nowhere to
pass one: a catalogue naming a deployment's format would load in its own program and be
refused by the commands meant to diagnose it.

**Considered and rejected: rows in `models.yaml`.** A row names a class to import, and
that file is shared across a fleet and reviewed as data -- "it says where your prompts
go".

**A shipped name is refused, not replaced.** Letting a deployment's `anthropic` win
would move every `api: anthropic` endpoint to a class its author never chose, with
nothing in `models.yaml` to show it. *(2026-09-24.)*

**`doctor` answers "why will this not start?" and nothing else.** It makes no probe
call, and points at the caller's own task as the end-to-end test.
*(2026-08-17, `a-command-worth-shipping.md`; `what-the-catalogue-dropped.md`.)*

**The command line's model keys may sit in a keys file it is told about.** An endpoint
says `key: <entry>` instead of `key_env: <VAR>`, naming an entry in the file
`KINGFISHER_MODEL_KEYS_FILE` names. `api_key:` inline in `models.yaml`, the obvious way,
puts keys in the workspace, which the macOS fence lets the agent's shell read -- more
exposed than a `.env` under the home folder. `key_env` stays for a runtime that hands
secrets over as variables; an endpoint names exactly one. `key_file:` per endpoint, the
Docker/Kubernetes shape, was left as a later addition.

**No default, only the setting names the file, and only the keys move.** A home-folder
default would be the first place kingfisher picked outside the workspace by itself; a
workspace default puts keys where the shell reads them; a path in `models.yaml` is one
machine's path in a shared file. No setting, or no such entry, drops the endpoint as a
missing variable does; a named file that is missing, unreadable, not a mapping, or holding
a key YAML reads as a number refuses to start. Moving every other `KINGFISHER_*` setting
into YAML is a separate argument, not made here.

**`doctor` says where each key came from and who else can read it, and refuses
nothing.** `credentials` names each endpoint's source. `keys file` says whether the
running fence lets the shell read the file, by each fence's shape: on macOS anything
outside the home folder is readable, so a workspace-only check would call `/tmp` safe.
`keys file mode` names a file other users can read. `starting environment` names a key
present before kingfisher started, on macOS or with no fence, where the shell reads a
process's starting environment -- knowable because the command line records the names
`.env` added. A line in the guide is not a guard, and this exposure is one a deployer
cannot otherwise see.

**Reversed: no keys example.** Renaming one in place puts real keys in the workspace;
with `keys file` reporting exactly that, `seed` places `keys.yaml.example` beside
`models.yaml.example`, with no live entry and the instruction to copy it out. The fences
these rules lean on are measured in `guides/configuration.md`, under *What each fence
hides*. *(2026-10-11, `where-the-command-line-keeps-its-keys.md`.)*

**A refusal about a credentials file says where it failed, not what was there.** PyYAML
reproduces the line it stopped on, so `not valid YAML: <error>` printed the key on it --
measured on three shapes a person types. The complaint and a line and column are kept,
the content is not; `models.yaml`, read the same way, took the same change. The test that
should have caught it used a harmless value.

**The keys file is protected from the shell where `models.yaml` already was.** A shell
able to edit it picks the key the next start sends, and one able to make it unparseable
refuses that start. Named in `shell_confinement`, not `authored_files_for`, because that
mapping also decides what `ensure_layout` scaffolds and a keys file must never be written
for a deployment that did not ask. Linux needs nothing: its writable set is the session's
own directories. `protected_files` exists only in the macOS profile, where the whole
workspace is writable. *(2026-10-13, from an architecture review.)* *The workspace's
retired `PROMPT.md` joins them: a start that finds one refuses, and one session's shell
wrote it, where the profile grants the whole workspace, and stopped the deployment for
everyone. Linux needs nothing, for the same reason. (2026-10-23.)*

**A model's window is declared under `extra: profile:`, not as a key of its own.**
`profile` is a constructor argument of every langchain chat model and `extra` already
hands a class what this format does not define; `max_input_tokens:` would be a second
spelling of one argument. The template sets it on `MiniMax-M3`, which langchain has no
profile for, and where deepagents' summarizer otherwise falls back to 170,000 tokens and
six messages on a 1M window. It replaces langchain's profile rather than merging, which
would be a special case in `build_model` for a model no shipped row declares one on.
*(2026-10-13.)*

**A row that reserves the whole window for output is refused when the model is built.**
deepagents takes `max_tokens` off the advertised input window, so `max_tokens: 190001`
against 200,000 leaves a budget of zero and every turn is refused unsent -- measured as a
`ContextOverflowError` naming no model, row or number, reaching the terminal as a
traceback. It is a `ConfigError` from `build_model`, printed as one line. Refused rather
than warned, because no request of any size can be sent. The window comes from the
provider package's profile, which moves (once from 1,000,000 to 200,000 under this
project); a row failing to start today beats every turn dying. A `ContextOverflowError`
from input that genuinely does not fit is still a traceback: catching it in the command
would grant `cli` a langchain dependency, which `THIRD_PARTY` makes somebody argue for.
*(2026-10-14, from an architecture review.)*

**The shipped MiniMax rows reserve 32,768 and 16,384 output tokens, not 4,096 and
2,048.** Across sixteen real MiniMax-M3 turns, 21 model calls stopped at exactly 4,096.
All 19 that called a tool hit it before the argument was written and came back `Field
required` (one session retried a whole-file write a dozen times); the other two were
answers cut mid-sentence and reported complete. MiniMax caps M3 at 524,288 and suggests
131,072; the template stays well under because deepagents summarizes at 95% of the window
less `max_tokens` as well as at 85% of the window, so above a tenth of the window it
summarizes sooner than the window says -- a test holds the row to that. The code's
default stays 4,096, since it applies on any vendor, including a small local endpoint
that would refuse a large reservation. *(2026-10-16, from the transcript-clearing trials.)*

**A reply cut off at the output cap has its cut call refused or its answer asked for
again, and three cut replies in a row stop the agent.** Nothing in the arguments shows a
cut: MiniMax-M3, live at caps of 60 and 1,500, sent a cut call with its JSON closed and
`write_file`'s `content` stopping mid-word, and langchain's streaming repair does the same
for any provider. Only the stop reason shows it, and `ModelReplyMiddleware` reads it.
Only the last call can be cut, so the others run and it is answered "Not run" with a way
round, writing in parts; where a provider puts no calls in the content, the last is
refused anyway, since a refused call costs a retry and a cut one saves a shortened file.
Its arguments over 500 characters become notes of their length, or the cut text is resent
on every later call. Three in a row stop the agent, each having spent the whole
reservation -- in a row, not per turn, so writing in parts may hit the cap now and then.
Cut replies are counted in the saved conversation, not the request, since the step
budget's warning goes last in the request and ended the count at none: a 10-call subagent
near its budget was asked twice more after its third. The main agent's turn ends
`max_tokens`; a subagent's answer goes back headed as cut off and the turn goes on,
because the caller can work round it. Each cut is marked on the `model_call` events, the
only trace of a cut the agent got past.

**Not taken: retrying quietly with a higher cap** -- it overrides `models.yaml`, spends
without asking, and fails at the model's own maximum. Nor standing text in `system.md`,
paid on every call. It sits inside the model and tool calls because a hook beside them is
a graph step, which the recursion limit counts. A subagent the workspace compiled itself
gets none of it. A cut call behind an approval gate still goes to the reviewer; approving
it runs nothing, and the two rarely meet.

A cut final answer is asked for again, shorter, anything long written under the outputs
folder first and named only once written -- measured at a 2,000-token cap, looser wording
had the agent name files it never wrote. Shorter rather than continued: stitching is new
logic, a continuing model repeats itself at the seam, and a cut 32,768-token answer
belongs in a file anyway. Neither the cut answer nor the request enters the conversation,
which would resend them; a cut call too broken to parse is asked again the same way, as a
call with no result beside it is refused by the provider. These hidden attempts still
count toward three, and since their text has already streamed, a `model_call` event goes
to langgraph's `custom` stream at the cut. *(2026-10-17, from a design session and live
calls.)* *Since 2026-10-23 a cut reply with no answer in it is asked again without one: its
empty text went to `ChatAnthropic`, which skipped it after joining its neighbours, so the
task and the note went out as two user turns. One that wrote neither an answer nor a call
spent the reservation thinking, and is told so and asked to think less, where "shorter"
named an answer it never wrote. The retry is given no more room: the reservation is the
row's, which deepagents takes off the window to set the summariser's trigger, so a larger
one for one call is a request the window was never budgeted for. A model whose row fixes
its thinking budget may be cut the same way again, and the third cut stops it, as any
other does.*

**`doctor` reports a row that cannot start a turn, by building the model.** Reversed: it
was held that building costs ~700ms of provider import against 17ms for kingfisher, and
`test_nothing_here_calls_a_model` forbade it. Measured wrongly: `deepagents` imports both
provider packages itself, so the marginal cost is nil and construction 0.03-0.18ms;
`doctor` already built the default model through `inventory`; and the rule patched
`models.build_model` while the caller imported it directly, so it never bit. Deleted
rather than repaired. `inventory` carries the failure as `build_error` rather than letting
it escape, because one bad row had made `doctor`, `list`, `sessions` and `reap` all exit 2
with no output. The startup probe that dragged in `sessions` and `reap` answers with
`CapabilityError`, so only that is suppressed there; a turn that needs the model still
refuses, naming the row. *(2026-10-15, from an architecture review.)*

**A provider that cannot answer now stops the turn, and a subagent's tells its parent.**
A 429, a 5xx (Anthropic's 529 among them), a timeout or a dropped connection escaped `run`
as two tracebacks and exit 1 -- on 2026-10-17 a plan's rate limit took 16 of 21 parallel
turns down that way. These may pass, so the turn stops as `model_unavailable`, the
provider's words on its `cut_short` event and its output kept; running again carries on.
A 401 stays a configuration error; other 4xx and bugs keep their traceback. Recognised on
the model call by status code and type names through the causes, so no SDK is imported
and a tool's own timeout is not taken for the model. An error Anthropic sends inside a
stream that began as a 200 reaches kingfisher with status 200, so it is recognised by its
type instead -- `overloaded_error`, `api_error` or `rate_limit_error`, the same three
refusals -- and any other type there still raises. OpenAI's mid-stream errors are not
read, as none has been seen yet. A subagent's comes back as a failed
`task` result, because the parent may go on without that part. **Not taken: retrying in
kingfisher.** The SDKs retry twice with backoff already; a second layer multiplies, up to
nine requests for one call against a quota, and no measured failure has outlasted their
window.

## What a tool returns

**An offered tool's return type is langchain's rule, and kingfisher adds none.**
Nothing reads a return annotation, and `GuardedCallsMiddleware` catches exceptions and
passes values through: a dict reaches the model as `json.dumps`, and a `Command` is
applied by the graph, not wrapped.

*Since 2026-12-08 it adds one, `ToolResult`*: its pieces reach the model as LangChain's
blocks and its data rides on the message as the artifact. It is caught on the tool, a
copy answering in pairs that `ToolResultMiddleware` swaps in and `GuardedTool` is,
because langchain has made any other value one string before a middleware sees it.
Every other return still passes through as langchain has it. What becomes of the data
is the next entry.

**A tool's structured data is kept as JSON beside its text, saved as the call returns,
and the model reads it from that file, never from the conversation.** *(2026-12-08, from
a grilled plan.)* The recorder writes it as `/records/tool_results/A-0042-<tool>.structured.json`,
named from the same route, id and tool segment as the text's file, and the row gains
`structured_path` and `structured_size`.

- **Beside the text, under the same id**, so the one rule that already holds the text
  holds the data: a `glob` for `A-0042-*` finds both, the sweep keeps what a row names,
  expiry blanks both paths on the row and the sweep takes both files, and a rewind
  moves both, because each of the three reads the row and the row names both. A store of
  its own would be a second lifetime to keep in step with the first.
- **Saved as the call returns, whatever the text's length**, where the text waits until
  it leaves the conversation. The text is in the conversation until then; the data never
  is, so a file saved later would be one the model could not read in the turn that asked
  for it. **A crash loses it** as it loses that turn's rows: the next turn's sweep removes
  a file no row names. Accepted; keeping the text and the data through a crash is work of
  its own, for both together.
- **The model reads it from the file, and is told where.** The result ends with
  `structured data: <path>` above its id, and the next message's list line names it too.
  Shown in the conversation, a table's rows would be paid for on every later call, and
  much of it is what the text already says. No sentence in the prompt: a real-model check
  after this decides whether one is needed. A handle clearing makes does not name it; the
  list line and the `glob` still do.
- **No size limit.** `session_max_bytes` already caps what a session holds, and a second
  cap on one file would refuse data the session has room for.
- **An MCP tool is recognised by `metadata["mcp"]`**, which LangChain's adapter puts on
  every tool it converts, and its artifact's `structured_content` is kept whatever else
  the artifact holds: the adapter's `MCPToolArtifact` says it leaves room for more keys,
  so a check of its shape would break on the day it grows one.
- **A value that is not a JSON object is kept as `{"result": value}`**, as MCP's Python
  SDK wraps a function's non-object return, so every reader of a data file reads an
  object. One JSON cannot write is dropped with a `structured_content_dropped` warning,
  and the call succeeds: a marked pair's artifact may still be any Python object, and
  failing the call would have the model run the tool again.
- **A failed call keeps nothing**, as it gets no row. A call from `eval`'s code or inside
  a compiled subagent gets no row, so its data goes on the `eval` or `task` call's, below.
  *Reversed the same day: **only offered tools keep data**, which was there for deepagents'
  `execute` and its exit code; the next entry's rule keeps nothing of it, so the recorder
  asks no list of names.*

**A pair's artifact is data only where its tool says so, with
`metadata={"kingfisher_data": True}`.** *(2026-12-08, reversing the same day's rule that
every pair's is.)* Data is kept from a `ToolResult`, from an MCP tool, and from a
content-and-artifact pair carrying that mark. Any other artifact stays on the message for
the deployment's own code, with no file, no row fields, no data line and no warning, and
a program calling the tool is handed its content, as before the shape below.

- **LangChain's definition, and every user of it seen.** `ToolMessage.artifact` is "not
  meant to be sent to the model" but "needed in other parts of the code". The three pair
  users seen mean it so -- a downstream deployment's execute-style tools handing
  `{"exit_code": N}`, a toolkit handing a pydantic model, retrievers handing `Document`s --
  as does deepagents' `execute`, which writes its exit code on a message of its own.
- **Kept, every pair cost four things.** A data file holding only an exit code, and a
  `structured data:` line the text already said, on every call; a
  `structured_content_dropped` warning on every call of a tool whose artifact is a
  pydantic model, which `json.dumps` refuses; a program handed `{content,
  structuredContent}` in place of the text it was written against, so `out.includes(...)`
  threw; and a subagent's answer naming those files.
- **Reversed on the day it landed**, the cheapest it will ever be: no release carried a
  pair written to mean data.
- **One flat key, beside LangChain's own `mcp`**: no class or field to learn, it goes on
  any `BaseTool`, and a tool written against LangChain alone still imports nothing of
  kingfisher -- so the key is documented, not exported as a constant, since a tool willing
  to import kingfisher returns a `ToolResult`. `True` exactly, so `"false"` marks nothing;
  `doctor` names a pair whose mark is anything else.
- **A `ToolResult`'s data is told by its type on the artifact**, a `dict` subclass, not by
  asking the tool: `execute`'s message carries its exit code with no pair declared, and no
  rule on a tool's `response_format` tells that from a `ToolResult`'s. A built-in can now
  hand data only as an MCP tool or a marked pair, each saying so. The subclass becomes a
  plain dict when checkpointed (measured), and the recorder has read it by then.
- **An unmarked pair's line in `eval`'s prompt shows its content**: `string` where its
  annotation is `tuple[str, ...]`, `unknown` otherwise, since LangChain makes any other
  content one JSON string unless it is a list of blocks. Left as written, the runner
  draws `tuple[str, dict]` as `unknown[]` (measured).
- **`kingfisher doctor` names each pair whose artifact is not kept**, as an `ok` row,
  `tool data`, absent where there is none. Not a warning: most pairs mean their artifact
  for code, and a row warning on them would be a deployment's standing noise. It sees the
  definition files only; a tool an embedding deployment passes from code is seen by
  nothing before a run, and no runtime warning was added, for the same reason.
- **Not taken: a mark to opt out.** Every LangChain-idiomatic pair would need it to escape
  the four costs above, and the pair that means data is the rare one.
- **Not taken: a look-alike of `ToolResult` read as one** -- any object with `content` and
  `structured_content`. A toolkit's own result class with exactly those fields arrives as
  a pair's artifact, so matching on the names there would bring the four costs back, and
  matching only a tool's own return would still miss that toolkit's tools. The deployment
  that knows which tools mean data converts them where it adapts them: the recipe is in
  `tools.md`, under *Your library has its own result class*.
- **`Session.structured` raises `ResultError` for a result with no data**, as `result`
  does for an id with no row: one exception for every way there is nothing to hand back,
  and the message says which -- no such id, none returned, expired, or refused by the
  backend. The row keeps `structured_size` once the file is gone, so the last two are told
  from the first.

**A result's text pieces are saved a line each.** LangChain's `.text` runs text blocks
together, so a caption and the line under it were saved as `Sales by region, Q3North
highest`. The conversation the next turn replays joins them the same way, so a result
of several text pieces is filed as it arrives, while the pieces are still apart; filed
when it left the conversation, its copy there would no longer match its row's size, and
it would be kept nowhere. *(2026-12-08.)*

**A program is handed MCP's result shape, `{content, structuredContent}`, by a tool that
has data to hand.** *(2026-12-08, from a grilled plan.)* Before, `eval`'s bridge called
the tool with no call id, so langchain handed back the content alone: a `ToolResult`'s
text, a pair's text, an MCP tool's text, the data dropped every time (measured).

- **MCP's shape and MCP's names**, `content` always a list of MCP's pieces and
  `structuredContent` in camelCase, its wire name. The aim is one output shape for
  kingfisher's tools and MCP's, and `ToolResult` already takes MCP's pieces. This replaces
  the plan's `{content, structured_content}`. If a real-model check finds models reading
  `res.content` as a string, the fallback is plain text, not a second shape.
- **Decided per tool, not per call**: a tool annotated `-> ToolResult` or
  `-> ToolResult[T]`, an MCP tool, or a pair marked as holding data. *Every pair declaring
  `content_and_artifact` was, until reversed the same day: see* A pair's artifact is data
  only where its tool says so. The runner draws each tool's line in `eval`'s prompt from its return annotation, so a
  rule per call would show one type and hand another; every other tool is handed what it
  returns, as before. One exception: a `ToolResult` from a tool *not* so annotated is
  still handed over in the shape, since its pieces alone lose its data, and the guide
  tells authors to annotate.
- **The line is set by a return annotation on `GuardedTool`'s signature-only function**:
  a class that hands pydantic MCP's shape as its JSON Schema, with `T`'s schema inlined
  under `structuredContent`. A `TypedDict` built per tool was the obvious form and draws
  `structuredContent: unknown`: the runner follows no `$ref`, so it would only show `T`
  when written out in place. `T`'s own fields show; theirs, a level further, are
  `unknown`, accepted. A subclass of `BaseTool` has no function to annotate and keeps
  showing `unknown`.
- **No data leaves `structuredContent` out**, rather than `null`, as MCP's SDK writes a
  result: a program tests for the key either way, and the line marks it optional.
- **An MCP tool's pieces are converted back**, LangChain's mapping read backwards: a
  URL becomes a `resource_link`, a file's base64 an embedded `resource` with `blob` and
  `mimeType` and no `uri`, which LangChain does not keep. A block no piece maps to goes
  as a text piece holding its JSON.

**A program's calls, and a compiled subagent's, keep their data in one file on the
`eval` or `task` call's row.** *(2026-12-08, from a grilled plan.)* Those calls get no
row, which stays the rule; a file each would be one no row names, which the sweep takes.
So the file is saved once, as the `eval` or `task` call returns, named from that row's
id like any data file, and holds `{"calls": [...]}`: `{tool, args, structured_content}`
for each call that returned data, in the order they returned. Expiry, a rewind and the
sweep reach it through the row's `structured_path`, as any other data file. `args` are
what the program or the subagent's model wrote, before kingfisher's path translation.

- **An object holding the list, not the bare list**, so every data file still holds
  an object and `Session.structured` answers a dict for every row. The items are calls,
  numberable later. *The plan's bare list was built first and changed before merging,
  at the owner's review.*
- **Collected for the innermost `eval` or `task` call a recorder saw**, through a
  context variable the recorder sets around each one and `GuardedTool` appends to. A
  program and a subagent running at once each run in their own context, so their lists
  never mix; a program inside a subagent built from an agent file goes on that
  subagent's own `eval` row; a compiled subagent a program starts with `task()` goes in
  the program's file. Two programs in one agent cannot overlap: the interpreter refuses
  the second as `ConcurrentEval` (measured).
- **A subagent built from an agent file adds nothing to its `task` call's file**: its
  calls pass its own recorder and keep their data on their own rows, and only
  `GuardedTool` appends.
- **No data, no file**: a program that called nothing with data has no data line and
  no file. A failed `eval` or `task` gets no row, so what its calls returned is lost.

**A subagent's answer stays text, and its data line names the files its run kept.**
*(2026-12-08, from a grilled plan.)* The owner's condition: the agent must always be able
to read structured data from saved files. A subagent built from an agent file keeps its
calls' data on their own rows, but the agent is handed its answer alone, and the list
naming those rows arrives next turn: in the turn that delegated, it could read none of
them. So the `task` result's `structured data:` line names every data file a row under
its run names -- the subagent's calls, a nested helper's, a compiled helper's one file --
comma-separated, above the id, as a result's own file is.

- **Ten, then `and N more`.** A subagent looping over a tool would otherwise add a path
  a call to the answer, paid for on every later call. The rest are one `glob` of the
  folder away, and in the next message's list.
- **In the order they were saved**, which is the order the rows were added, not their
  ids: calls made together finish in any order, and the ledger keeps rows in id order,
  the order the calls started. A subagent paused at a gate answers in a later turn, and
  the rows before the pause are named first.
- **Read off the rows as they stand**, so a file the backend refused, or one expired,
  is not named; a run that kept none adds no line.
- **A compiled subagent's file is named once**: its calls have no rows, so its run
  has nothing under it, and its `task` row's own file is its line.
- **An `eval` result too**, for a subagent its program started: a run the agent is told
  of nowhere else in the turn. Its own file comes first, then the run's, and only the
  run's count toward the ten. Only the call that names the run gets the line: a
  helper's answer inside a subagent names nothing, its calls being the outer run's.
- **Read back past the line by size**, not by the id in it: a result's text is read
  back off the conversation by stripping one trailing data line and checking the row's
  size, so a tool's own text ending in such a line still matches unstripped first.
- **No prompt sentence**, as for a result's own line.

**Refusing the `Command` was considered and rejected**, and will be proposed again. The
check is five lines. The loader's refusals each catch a *near miss* that yields a
successful wrong answer -- `TOOLS = [Shout]` for `[Shout()]` loads and answers with a
repr. Returning a `Command` takes an import of `langgraph.types` and means it; a rule
would make kingfisher a second name for someone else's contract, which `guides/tools.md`
refuses to be. Documented instead: a `Command` writing its own message leaves its
`tool_result` event naming no tool, and a `files` update reaches nothing, as the file
tools are on a real filesystem. `findings.md` has the measurement and
`tests/unit/agent/test_tool_returns.py` pins it, so a langchain change lands there.
*(2026-09-04.)*

**A tool that creates a file saves it and returns where it went, never its contents.**
Returned, a chart or export is its whole body in the model's context and nothing the
caller can open; saved, it is one line. Output that only runs long is the recorder's,
which previews it and keeps it whole under `/scratchpad/tool_results/` -- deepagents
evicted it to `large_tool_results/` until that was turned off on 2026-10-21, with nothing
for a tool to do either way. `guides/tools.md` has the recipe,
and `bar_chart` and `csv_filter` follow it.

**There is no kingfisher helper.** A tool calls `runtime.context.backend.upload_files`
itself, deepagents' documented call, in about ten lines. A helper would have guarded the
one silent mistake: a refused path comes back on the response's `error`, not raised, so a
tool that does not look answers "Saved" for no file. That is held instead by the recipe
carrying the check in its code, and by tests pointing each shipped writer, and the guide's
example, at `/inputs/` and expecting a failure.

**`save_as`, never `path`.** Optional: left out, the file goes to `/outputs/`; given, it
is a full virtual path the session's rules may refuse. `path` is taken -- kingfisher
rewrites an argument called `path` to the host file a tool *reads*.

**An existing file is overwritten without a word.** Saying "replaced" costs a lookup
before every save; the agent chose the path and can `ls` first.

**An image is returned as a path, never as image blocks.** A block is resent with every
later model call; `read_file` hands the image over when the model wants to look.

**No machine-readable copy of these facts.** The structured record is the ledger's, one
shape for every tool, under *What a turn's tools returned*; each docstring says what its
`save_as` does. These first shipped writers take no `path` and write through
`ToolContext` under the turn's rules, so *A tool's path is the backend's path* is
untouched. *(2026-10-12.)*

**A PDF is read as text a tool saves, not whole through `read_file`.** `read_file` hands
a PDF over as one block whatever `offset` and `limit` say, and a large one trips the
summarizer (`findings.md` has how). `pdf_text` saves the text under a `--- page N ---`
line per page, for the agent to read in ranges and `grep`.

**A tool, because a shell is not always there.** A request has a shell only where the
backend executes and it was granted one, and a remote sandbox has whatever its image
holds; an offered tool runs in kingfisher's process and reads through `download_files`,
which every backend answers. It imports pdfplumber in its body, so without the `agent`
group only this tool fails -- a tool file that fails to import refuses the whole folder.

**`/scratchpad/` when not told, not `/outputs/`.** The text is the agent's working
material, not what the caller asked for. The pages are in the default name, so a second
range does not replace the first.

**Text only, five hundred pages a call.** The parse runs in kingfisher's process, outside
every sandbox: pdfminer is Python, while pdfplumber's `repair=` would run Ghostscript and
`.to_image()` native PDFium, so neither is used. The cap was fifty: asked for a figure on
page 120 of a 300-page report, MiniMax-M3 read 1-50, sampled 51-60 and 280-300, and said
there was no such figure. The text goes to a file, so the cap bounds only the parse: the
Federal Reserve's 222-page 2023 annual report took pdfplumber 11.1 seconds, 314 ms a page
at worst; pypdf took 3.6 seconds and got a little less text. *(2026-10-13.)*

**`pdf_text`'s `pages` defaults to the word `all`, not to the span `1-500`.** A span is
clipped to the document before the cap applies, so on a 503-page report the default
`1-500` reported nothing left out while `1-503` named the three dropped -- and leaving
`pages` out is what the docstring recommends. `all` gives the cap something to name.
*(2026-10-14, from an architecture review.)*

**And the pages the document does not have are named too, which the clip was
swallowing.** `_present` narrows a span to the document, which keeps `1-99999999` from
being a hundred million page numbers, and said nothing of what it cut: `pages="3-5,9"` on
a three-page report answered `pages 3 of 3`. Named as spans, for the reason the clip
exists; nothing is said below page one, which no document has. *The word `all` was held
by nothing either*: changing `EVERYTHING` to `"whole"` left the suite green while every
recommended call failed, so the rule reads the constant and sends it four ways a model
might write it. *(2026-10-15, from an architecture review.)*

**A shipped tool that promises CSV is written by `csv`.** `sql_query` joined values with
`","` under a docstring saying CSV, so a comma, quote or newline in a value returned
different data -- measured, three rows as four lines. It uses `csv.writer`, as
`csv_filter` does, and says its row cap in a trailing `--` line the docstring names.
`tests/unit/assets/test_tools_that_read_a_database.py` drives the three tools that open
a database, which "does it import" had covered, and holds connections closed:
`with sqlite3.connect(...)` commits and does *not* close, so every call leaked one;
`closing` is what a read wants. *(2026-10-14, from an architecture review.)*

**A file in a tool's result the model may not take is replaced by a line saying what it
was.** `AttachmentsMiddleware`, in `standing_middleware`, reads every block carrying a
file in every tool's result -- a guard on `read_file`'s name is stepped around by an
offered tool -- and in the message a `Command` carries. The rest of the result is kept,
and the call is an error only when nothing else came back. It sits inside the recorder:
outside, the recorder saved a 0-byte row for a replaced PDF and its stamp left the call
reading as a success. *(2026-10-13; images, other files, `read_file` and the turn's
totals 2026-10-19.)*

**PDFs up to half the graph's summariser trigger in a turn, known by their type in
whatever block carries them.** The trap is the conversation's size, not one file's: ten
200 KB invoices each passed a 256 KB limit, and from the third the summariser ran before
every model call. So a turn holds `pdf_allowance(summarizer_trigger(model, stack))` of
PDF, half the trigger as the summariser counts a PDF, a token per four characters of
base64, which is three bytes a token: 249 KB with no profile, where the trap measured
about 478 KB; 130 to 159 KB on a 128k window by its `max_tokens`; 185 KB for
claude-sonnet-4-5's 200k at its default 64k reservation; 332 KB for gpt-5; 1.2 MB for the
template's MiniMax-M3. One PDF past it is past it. The graph's own model, because one
figure for all was more than a 128k window lets through and a fraction of a 1M one; and
the summariser that graph runs, a deployment's in deepagents' place included (*The
trigger is the summariser's that runs*, below). Counted from the graph's saved
conversation, what the summariser has folded away included, so it can come out high and
never low; it starts each turn at nothing, since an earlier turn comes back as its
results' text. Bytes, because the summarizer counts them and pages would mean parsing every
PDF a tool returns. By type, because a 1 MB PDF in an `image` block, or inside a
`Command`, was handed over whole.

*Since 2026-11-01 a PDF is charged at what that summariser's own counter charges one*,
asked of it with two PDFs of known size, rather than at four characters a token.
langchain counts 3.3 on an Anthropic class, where the fixed four let a turn's PDFs fill
60% of the trigger: claude-sonnet-4-5's 185 KB is 152 KB, and MiniMax-M3, which runs on
that class, holds 1.0 MB. A counter that charges a PDF nothing is held to the four.

**An image over 5 MB of base64, or past 10 MB of them in a turn.** 5 MB is what a provider
measures, and the smallest limit: Bedrock and Google Cloud take 5 MB an image, Anthropic's
API 10. Past it the request is refused, and every later one while the image stays in the
conversation. The summarizer is no bound, counting an image at a flat 85 tokens: ten 6 MB
images in one turn sent 84 million characters and it never fired. The total is half the
20 MB Bedrock takes in a request, counted as the PDFs are: four images of 4.5 MB each
passed alone, and together put 18 MB in every call after them.

**Calls asked for together count what each other handed over.** Each runs against the
conversation as it stood before any of them answered: three reads asked for in one reply
each saw no other's result, on three threads in a sync turn, and three 100 KB PDFs went
out whole. So the guard keeps what it handed over for calls not yet in the conversation,
under a lock, by the message that asked for them, and drops it at the next model call of
the run holding that message. By message rather than since the last model call: two
`task` calls to one subagent run two conversations through one instance, as a pre-built
graph runs every session, and one run's model call would wipe what the other's calls in
flight had handed over. Kept apart, each run is held to its own conversation, which is
what its model is sent. Which call of a batch is stopped is the order they finish in.

**Any other `file` block, whatever its size.** A 2 MB `.pptx` was counted as about
700,000 tokens, then dropped from the request by deepagents'
`UnsupportedContentMiddleware`, which told the model under `read_file`'s name that it
does not support file content, whichever tool returned it. Only OpenAI's Responses API
is sent one, and the summarizer counts it there too. A reference by URL or file id
carries nothing to count, and passes.

**`read_file` is not run on audio, video, or a `.ppt` or `.pptx`.** The kinds are
deepagents' own reading of the extension, which counts `.mkv` as video, and adds the
`.m4a` and `.mpga` audio it reads as text. Langgraph turns a
block list holding audio or video into one JSON string before any middleware sees it, so
a 4 MB `.mp3` reached the model as 5.6 million characters of text, and only refusing the
call stops it; a `.pptx` is the block above. The refusal says to call a tool that reads
that kind of file, if the model holds one. It is `BuiltinToolsMiddleware`'s, which holds
what kingfisher changes of a built-in, while `AttachmentsMiddleware` reads what any tool
returns.

**It names `pdf_text` only where the model is offered it.** `standing_middleware` is
handed every tool the workspace defines, granted or not, so the guard reads the tools off
the model's own request instead. A call replayed on a resume follows no model call and
gets the advice with no tool named.

**What it leaves.** A PDF small in bytes and long in pages still goes whole, unless the
deployment's `PdfAttachments` says otherwise. A subagent the workspace compiled itself
has no kingfisher middleware, so neither its `read_file` nor its tools are guarded.
*(2026-10-13.)*

**A deployment judges a PDF by more than its size through a plugin, not a page
setting.** `PdfAttachments.replacement` is asked of every PDF once the guard has judged
it, told the verdict, the turn's total, the allowance and the call, and answers `None`
or what to hand over instead. A downstream deployment had been copying `_held`,
`_asked_by` and `_passed` to do this from a middleware of its own. Not a page limit in
kingfisher: counting pages is parsing every PDF a tool returns, in kingfisher's process,
which *Bytes* above declined, and pypdf is not a dependency of the package. A deployment
that wants one writes it in a few lines, which `ports.md` shows. Every PDF rather than
only the refused ones, so a deployment can stop a long one kingfisher would pass.
*(2026-10-21.)*

**What the plugin hands over is judged again, and counts as the call succeeding.** Taken
on trust, a replacement could hand over the PDF it was told was too large, and asked
about again the plugin would be judging its own answer, so it is asked once and its
answer meets the limits as a tool's would. It counts toward the turn as what it is, so
text in place of a PDF leaves room for the next. A call the plugin answered gave the
model what the deployment chose, so it is recorded and gets an id; one answered only by
the guard's own line is still a failed call with no row. Asked under the guard's lock,
since the next PDF is judged beside what this one became, and off the event loop on the
async path, since a plugin may parse every page. An exception is logged and the verdict
stands: a failing plugin should cost neither the limit nor a PDF that passes.

**`pdf_pages` saves a page range as a smaller PDF, for a model that reads PDFs.**
`pdf_text` leaves out a chart, a table's layout and a scanned page; a slice small enough
is a PDF `read_file` hands over whole. MiniMax-M3 sees one drawn: handed a page holding
only a red rectangle, as a turn sends it, it described the rectangle, its colour and
place. MiniMax-M2.5 read the text and found that page blank. MiniMax's API reference
lists no document block for either; the live call settled it.

**A slice past 249 KB is refused, not saved**, what a turn holds on a model with no
profile. Saved, `AttachmentsMiddleware` may replace it with advice, a file the model is
told to open and never sees. The guard's own limit follows each graph's model and what the
turn already holds, neither of which a tool can know, so this is the figure it applies
with nothing declared: on a smaller allowance the guard replaces a slice with advice
saying so, and on a larger one the model asks for fewer pages than it needed to. The tool
keeps its own copy, since a shipped tool is written against the public API; a test holds
the copy to the guard's rule.

**Copied, not drawn.** Drawing is PDFium, native code in kingfisher's process outside
every sandbox, and a model that reads PDFs draws the page itself. pypdf copies pages and
is Python. *(2026-10-13.)*

**A tool that reads a file caps what it reads, and `pdf_text` releases each page as it
goes.** A backend hands a file back whole, the parse runs on the turn's thread outside
every fence, and `KINGFISHER_TURN_TIMEOUT_S` is read *between* stream chunks; a thread
cannot be interrupted mid-parse, so the bound is set before the work starts. The cap is
32 MB, a per-module constant because these are examples copied one file at a time, which
is why `test_a_tool_reads_a_file_one_way` compares the copies. A bound, not a prediction:
a CSV costs by the *cells* sampled, not the bytes -- 32 MB of two-column rows peaked at
358 MB, the same 32 MB over 4,000 columns at **998 MB**, 16.8 million strings at about 50
bytes each. A gigabyte is survivable where unbounded is not.
*(2026-10-15, from an architecture review.)*

**The rule reads every file under the assets, pinned by path rather than counted.** A
walk of the tool catalogue missed `subagents/redactor/tools/mask_secrets.py`, a
subagent's own tool, which shipped reading a file uncapped with every rule green. The set
is pinned in `FETCHES_A_FILE`, with no `len(...) >= 2` threshold beside it.
*(2026-10-15, from an architecture review.)*

**Bytes were the wrong bound for the PDF, and measuring showed it.** 1.6 MB of dense
pages peaked at **1,655 MB**, because pdfplumber keeps each page's objects and text map
until the document closes; the byte cap and timeout a review asked for would not have
touched that. Releasing each page -- `flush_cache()` and `get_textmap.cache_clear()`,
both, since either alone left 1,020 MB or 1,626 MB -- took it to **93 MB** and a quarter
faster, and end to end the tool grew the process 12 MB on 500 dense pages, so
`MAX_PAGES` stayed. pypdf needed nothing: 2,000 pages copied in 0.16s and 109 MB.
*(2026-10-14, from an architecture review.)*

**`mask_secrets` could be made to spend days on one line, and answered for a fifth of
a file as though it were the file.** It is the shipped tool written for content nobody
trusts, so its input is the attacker's. Its address pattern
`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` holds `.`, `-`, `+` and `%`, each
starting a fresh `\b` the class consumes through, so a run with no `@` backtracked from
every position: 128 KB of `1.` took 7.25 seconds and 1 MB 472, clean n², about five and a
half days at the tool's 32 MB, on the turn's thread. European-formatted numbers and SNMP
OIDs reach it. Every repetition is bounded now by RFC 5321's 64 octets for a local part
and 255 for a domain: linear, 440 times faster at 64 KB, the same addresses matched.
**Rejected: possessive quantifiers**, the fix a reader reaches for, measured wrong twice:
`[A-Za-z0-9.-]++\.` cannot give back the dot, so it matches nothing, and the cost stays
n², since what repeats is the start positions.

**And the line cut was silent, in the tool whose whole purpose is not being silent.**
`[:max_lines]` ran before counting, so a thousand-line file with its credential on the
last line answered `200 line(s), 0 masked`, which `skills/redaction/` tells the subagent
to read as nothing sensitive. The header says `200 of 1001` and names what it skipped,
and `max_lines` is in the docstring. Raising it is this subagent's only remedy -- it holds
no `read_file`, deliberately -- so it has a ceiling and the answer a bound in characters,
as `sql_query` has: lines are not characters. A non-positive `max_lines` is refused, not
read as `0 line(s)` or `[:-1]`. One `sk-live-123` had been the whole coverage; each
pattern now has a rule and a time bound driven on its own worst shape.
*(2026-10-16, from an architecture review.)*

**Four more shipped tools: two that did not bound what they spend, and two that let a
file's own text into an answer.**

**A header cell forged a report row.** `Column.line` formatted the name into a
one-line-per-column answer, so a header cell holding a newline and a plausible line
reported a column nobody wrote, and `csv_columns` returned an extra name. Escaped rather
than stripped, so the name still says what the file holds.

**Every shipped tool that parses a CSV died on a cell of 128 KB.**
`csv.field_size_limit()` is 131,072 against a 32 MB read, and the model got `Error:
Error: field larger than field limit (131072)` -- no file, column or remedy. Each says
the three now, in its own file. Not fixed by widening the limit, process-wide state an
example tool has no business setting.

**`sql_explain` bounded rows and not characters**: a two-million-character alias came
back whole. It carries `sql_query`'s number and marked `--` line.

**`log_levels` capped what it printed and not what it held.** One `Counter` per distinct
minute: 883,011 minutes in 19 MB peaked at 506 MB against 199 MB in one minute. Fifty
thousand are tracked, about 18 MB, and the answer says how many lines fell outside, as a
doubt about the list, because the minutes kept are the first met, not the loudest.
`status_codes` keys on a three-digit status and cannot pass a thousand; a rule measures
it.

*What the guards taught.* A rule whose fixture is sized from the constant it tests cannot
survive that constant being broken -- a billion-line cap built a billion-line fixture --
and one that patches its cap down leaves the shipped number held by nothing, so both
tools carry a separate floor. *(2026-10-16, from an architecture review.)*

**`http_fetch` bounded nothing, guarded the wrong URL, and read every page as UTF-8.**
Each driven against a loopback server written for the purpose:

  - **`timeout=` is a socket timeout**, per operation: a server sending a byte every two
    seconds was still being read after ninety, and whoever the URL names decides how long
    that is. A deadline covers the whole call; the socket timeout stays for a connection
    that sends *nothing*. `read` blocks until it has every byte asked for, so the deadline
    is checked between `read1` calls, which return what has arrived.
  - **The scheme check guarded the URL the model wrote.** urllib's redirect handler
    permits `ftp:`, and a 302 fetched `ftp://ftp.gnu.org/welcome.msg`. A redirect handler
    of its own refuses it.
  - **The body was decoded as UTF-8 whatever the server said.** The declared charset is
    read, and one this machine lacks falls back rather than raising `LookupError`, which
    would let the server decide whether the tool fails.

*A rule about a bound cannot assert the elapsed time afterwards*: unbounded, the call
never returns and the rule hangs. Both time rules run the fetch on a thread and fail if
it has not answered, telling a raise from a hang. *What this leaves*: the tool will still
fetch `http://169.254.169.254/` or anything in its network, which a deployment exposing
it must decide; it is an example of a narrow grant, not of a safe one.
*(2026-10-15, from an architecture review.)*

**Reversed: `http_fetch` fetches public addresses only.** Left to each deployment, nobody
decided it: a plain `seed` copies the tool, and the shipped `general` and `operator` hold
it through `tools: ["*"]`. On a real model, a helper looking for how agent files are
written sent it to eighteen URLs on the host's own loopback, unasked. Every address a
name has is checked before connecting, so a private one is never touched and a model
cannot tell an open port from a closed one; the address reached is checked again before
the request is sent, since a name can answer differently the second time. In the
connection, so every redirect and both schemes are held to it. A deployment reaching a
service of its own names that network in `ALLOWED_PRIVATE_NETWORKS`, in its copy of the
file rather than a setting: the tool reads no configuration, and the copy is the
deployment's. Behind a proxy the proxy's address is the one checked. *(2026-10-29, #1158.)*

**Three shipped tools answered wrongly about a file a real deployment holds, and the
bound was never the one the row count suggested.** Each found by handing the tool the
input.

**`csv_profile` merged two columns that share a name.** Keyed by header name,
`region,sales,region` pooled both columns while `csv_columns` listed three. Gathered by
position, a repeated name carrying its column number, the only place the distinction
lives; a row wider than the header is counted, not silently cut.

**`bar_chart` wrote files no viewer can open, and said it had saved a chart.** `inf`
passed the negative check and made every bar `n/inf` (`nan` for itself); `nan` and
`1e400` arrive the same way, so the guard reads the number and refuses it as a negative is
refused -- neither has a length. `escape` handles markup only, so a NUL went into an SVG
XML 1.0 forbids it in; such characters are dropped and counted.

**`sql_query` bounded rows and nothing else.** `SELECT b.a FROM big b, t LIMIT 200` on a
20 MB database returned four billion characters, 3.3 GB resident; a four-table join on
1,000 rows takes about 14 hours that nothing could interrupt. `docs/guides/tools.md` has
the reasoning under *A tool that runs a query*. Time is SQLite's progress handler, the
one thing that stops work under way, reported naming the bound, which `OperationalError:
interrupted` does not. Width is one number used twice: rows stop at it with a marked `--`
line, and a single value past it is refused by column with `substr` suggested -- read per
value before conversion, a row at a time, because that is where the memory went.

**Not changed: `WITH` is still refused.** The guard admits a statement starting `select`,
so a read-only common table expression is refused. The time bound would make admitting it
safe, but widening what the tool grants is its own decision, not one to ride along with a
fix. *(2026-10-15, from an architecture review.)*

## What a turn's tools returned

**Every tool result the model is handed is recorded, kept as a file and given an id,
and kingfisher writes the record, never the model.** One ledger, two readers: the model
reads a rendering of it in the user message, the caller reads the turn's rows on
`RunResult.ledger`. It exists for what goes wrong once deepagents summarises a long
conversation: an earlier result is somewhere in one history file with nothing saying
where it starts, and the summary's list of what was produced is the summarising model's
memory of it. Settled with the owner question by question; this is the first stage of
the owner's plan, *Artifact provenance for conversational agents*, kept outside the
repository. *(2026-10-12.)*

**What is recorded: every successful result but the file tools' and `write_todos`.**
`ls`, `glob`, `grep`, `read_file`, `write_file`, `edit_file` and `delete` touch what is
a file already, and a row each would bury the rest. `write_todos` rewrites one list the
conversation already carries: measured, three updates beside one real search made three
of the four `<ledger_delta>` lines a todo list. `execute`, `task`, workspace and MCP
tools are recorded. A failed call has nothing worth finding again, and the conversation
shows it. A subagent's results are *working* entries under the parent's `task` call,
nested helpers included; its answer is a *main* one. A result's attachments, an image or
a PDF, are not kept: its file is its text, and its row's summary says what was left out
and how large it was.

**Middleware, not the stream.** The stream reaches further, to a compiled subagent's own
calls, and needs no lock, but it can only watch, and the ledger changes the result: the
id stamped on it, perhaps a handle later. The stream also replays results after a
superseded pause and carries results the approval step made up, each needing a filter on
how langgraph shapes its chunks. Middleware sees only real calls.

**The recorder is ahead of the guards in `standing_middleware`, so it records the
arguments the model wrote**, not the host paths `GuardedCallsMiddleware` makes of
them; moved last, `test_the_arguments_recorded_are_the_ones_the_model_wrote` goes red.
Its other two properties are not that position's: it sees a long result whole, inside
deepagents' eviction, because deepagents lands every custom middleware after its own;
and it records what the model was shown, whatever a deployment's middleware added
included, because `build_agent` appends a deployment's middleware after everything
else. One collector serves every graph a turn builds, locked because calls made
together run on threads, and a context variable names the `task` call a subagent runs
inside; `findings.md` has it reaching both loops.

**Ids run for the session, `A-` and at least four digits.** Not per turn, as the plan
had them: regeneration would reuse turn numbers, and a running number never repeats.
The id is the result's last line, or a text block holding `\n[A-0042]` after a block
list, which the transcript joins with nothing between; eviction's stub keeps the head and
tail, so it shows there.

**An id is taken when a recorded call starts, not when its result is back** *(2026-10-21)*.
A deployment's middleware inside the recorder may name a file of its own after the
result, and numbered on the way out it had no id to name it by. So a call that fails
leaves its number unused, and so does a `task` paused at a gate, which its resume runs
again under a new one: a gap is a number no result took, never a lost result. None is
given twice. A turn whose highest id no row holds says `reserved` on its closing line,
and the next turn numbers past it; a turn that dies before writing its ledger still
loses its numbers, as it loses its rows. Rows are kept in id order rather than as
results arrive, because a `<ledger_index>` line reads an exchange's span off its first
row and its last. A `task` answer now has a lower id than the work inside it, which the
delta lists under it either way. A middleware asks for the id with `wants: result_id`;
a tool is not handed it.

**A batch is numbered in the order the model wrote it** *(2026-10-22)*. A message's
calls run at once, so taken one at a time as each reaches the recorder, a batch's ids
run in the order its threads started: `<ledger_delta>` lists the rows against the calls
that did not make them, and two runs of one conversation number the same batch two ways
-- which reddened `test_a_turn_refused_for_length_goes_on_without_a_summary` on CI's
macOS runner and in no local run of 25. So whichever call of a batch arrives first
numbers all of them, off the reply it reads out of the graph's state, and the rest read
their own number there. Keyed by that reply as well as the call, because a model reuses
a call id in a later one and each of the two is a result of its own. The whole block is
taken at once, so a turn cut off part way through a batch leaves the numbers of the
calls that never ran unused, as a failed call does.

**Each result is a file in `/scratchpad/tool_results/`, `A-0042-<tool>.txt` or `.json`,**
written as it arrives through the turn's backend. The scratchpad, because the agent reads
one back with `read_file` and searches with `grep`, no new tool, and it is swept with the
session. Not `results/`, which is the name anyone gives a folder of their own work; beside
deepagents' `large_tool_results/` the two read as a pair. A file the backend refuses
leaves the row's `path` null and the call succeeds: failed, the model may call again and
run the tool twice. *Moved on 2026-11-14 to `/records/tool_results/`: see* Kept records
have a folder of their own *below.*

*Reversed on 2026-10-21: nothing offloads, so there is nothing to point at.* A result
too long to show the model whole is kingfisher's to save and to preview, in the one
folder a ledger row names. `standing_middleware` passes a `FilesystemMiddleware` of its
own with `tool_token_limit_before_evict=None`, which deepagents merges by name over the
one it would have built, in each of the three stacks it builds -- the agent's, `general-
purpose`'s and each declared subagent's. The recorder already wrote every result and
already rewrote the message, so the preview is the step it was one line short of. What
went with the reversal: the repoint below and its length match, the expiry half #1013
taught the same trick, the second route and its deny rule, the branch in `clearing.py`
that sniffed deepagents' stub, and `core/session`'s grant on deepagents, which it no
longer imports at all. The prompt lost a sentence too: it taught `glob` for the row id
*and* `grep` for the `[A-0042]` line an offloaded file ended in, because a file named
after a call could be found no other way.  **The `None` is load-bearing for the results
we do not record, and only those.** The recorder runs inside deepagents' eviction, so
for a result it previews deepagents sees a short message and would do nothing anyway --
measured: with the keyword removed, every rule still passed. What it does reach is the
eight tools `UNRECORDED` names, whose results get no preview from us: a long `read_file`
would be offloaded to a folder nothing names and no prompt sends the agent to. That case
is driven now, which is what makes the keyword fail when removed.  **Previewed on
characters, not on the bytes a row's `size` counts.** deepagents' test was
`len(content_str) > NUM_CHARS_PER_TOKEN * 20_000`, and bytes exceed characters for
anything but ASCII, so previewing on bytes would cut a result deepagents left whole and
leave a row pointing at a file holding less than it says. Driven with 30,000 Japanese
characters, 90,000 bytes: shown whole. *(2026-10-21.)*

*Reversed on 2026-11-03: a result is filed when it leaves the conversation, not as it
arrives.* While the model can still read a result the conversation is its one copy, and a
file beside it was a copy nobody opened -- a 30-byte `Saved /outputs/chart.png` got one --
and a save every call waited on, a round trip on a remote backend. Filed now at four
moments: when clearing swaps it for a handle, all of a pass's in one save, before the
handle is handed over; at once where it is too long to show whole, since the preview names
the file; when a subagent's `task` or `eval` call returns, however it ends, all of the
run's in one save, since its conversation goes then; and at the turn's end, before the
ledger is written, for each result behind a summary's cut, whose whole text is in state
only until then. Between a summary and the turn's end such a result is in neither place;
rare, since passes have filed most old results before a summary fires. A save refused at a
swap leaves the result whole for the next pass; anywhere else the row is marked `unkept`,
apart from `path` because an empty `path` now also means a result still in the
conversation. A row filed in a later turn than recorded it is patched in place, as expiry
patches one, or the sweep removes the file. The model is told the same: `<ledger_delta>`
names a file only where there is one, the prompt says when one appears, and a `read_file`,
`glob` or `grep` of the folder that misses an id still in view says so -- read as lost, the
result is fetched again by running its tool. `Session.result(id)` reads a result wherever it
is kept, so a caller stops depending on where the text lives. Rejected: filing only long
results and telling the model to call again for the rest, since some calls cannot be
repeated safely; and filing every result off the call's path, which keeps the copies. None
of eleven harnesses surveyed files every result as it arrives: Claude Code and deepagents
file past a size, Anthropic's context editing and JetBrains' study keep nothing, and
deepagents' summary step files as it takes a result out of view. *(2026-11-03.)*
*Since 2026-12-08 a result of several text pieces is filed as it arrives too, and a
tool's structured data is saved beside it as it arrives: see* What a tool returns.

**A long result the backend would not keep is previewed all the same, and says so.** Its
last line is `full result not kept; call <tool> again for less` where a kept one names its
file -- not `full result:`, from which a reader takes a path. The row still says it was
not kept. **Reversed: handing it over whole** (#1048), on the reasoning that a preview
with no file to name left the model no way to the rest: an unsaved result can be any
size, and handed whole it can overflow the window, where a narrower call gets the rest.
*(2026-10-22.)*

**An offloaded result was pointed at deepagents' copy, not kept twice. Reversed on
2026-10-21**, above, with nothing offloaded left to point at; this and the two
paragraphs after it are what went. Eviction ran outside the recorder, so at the end of
the turn one `ls` of `large_tool_results/` repointed each entry whose call id was there,
and kingfisher's copy went in the sweep. A nested helper had no eviction and kept its
own.

**A name is not an identity, and the size is what settles it.** deepagents names an
eviction after the call id alone, in a folder that outlasts the turn. Measured across two
turns, a reused id pointed the second row at the first result's file -- the row read
`A-0002 web_search -> 32 B`, the file held the previous turn's 101 KB -- and the sweep
removed the copy that was right. A crash cutting a row, one id twice in a turn, and an
agent and its subagent (two conversations in one turn, each with a `c1`) all reach it,
and nothing asks a provider for more uniqueness, so this is kingfisher's to detect. The
file deepagents keeps ends in the recorder's id line, so its length is known exactly: a
row is repointed only onto a file of that length, and a backend reporting no size is no
match, which keeps our copy, this call's whole result. A check against paths *earlier*
rows named was the first fix and went, being a guard no mutation could fail: two rows of
different turns match one file's length only if they are the same length, and then
deepagents has overwritten it and this turn's row is right.

**On a tie, neither row takes it.** Measured: two calls of one id, results of equal length
and different content, left the row for `subject='one'` pointed at the bytes of
`subject='two'` and the `one` result swept away, under a row still carrying its own size
and summary -- which `system.md` tells the model to read back rather than call again.
deepagents writes the *last* tied call into the file, measured, but that is a write order
nothing promises, so neither row takes it, as with no size; the cost is one extra copy in
a turn where a provider reused an id. The rule that should have caught it used two
identical `loud` results, so it could not fail; it is driven with results that differ in
content and not length now, beside a rule that a differing length still repoints.
*(2026-10-15, from an architecture review.)*

**Result files, then the ledger, then the turn log, then a sweep.** So a row never
names a missing file and a result the conversation shows always has a row; the other way
round, a crash leaves the next turn reading an id the ledger never gave out, and giving
it again. A paused turn writes its rows before its state. The ledger is
`.harness/ledger.jsonl`, rewritten whole at the end of the turn; not SQLite, as the plan
had it, which is for writers that interleave, and here there is one. A line a crash cut
short is dropped rather than refused, or it would refuse every turn after. The sweep
removes only a file whose name begins with a result id and that no row names: the agent
writes in the scratchpad too, and a sweep of every unnamed file deleted the agent's own
file in the turn that wrote it. Narrowed rather than refusing the write, because a draft
under `/scratchpad` is what the tools guide offers a tool author. One turn runs per
session, so there is no grace period. *(2026-10-13, from an architecture review.)*

**What the sweep finds is a plugin's to settle, `UnusedResults`.** Whether a result
file nothing names is deleted, archived or kept is the deployment's to say. The sweep still
chooses -- every rule above, unchanged -- and hands the files to `settle`, whose
default, `DeleteUnusedResults`, removes each. It is handed an `UnusedFiles`, which
names the session and offers each file's path, size, contents and removal and refuses
any other path, so a plugin is given those files and not the session. Asked while the turn still holds the
claim, waited for by a cancel, and on the pool for an async turn, as other host work
is; not asked when there is nothing. A raise is logged and the turn finishes.
**Not taken:** session deletion through it, which is the sessions plugin's `delete`
and removes everything at once; handing the whole backend, which reaches the ledger
and the turn log; renaming or moving, a second write path into a folder whose names
mean something; running it after the claim is let go, since a crash can reuse an id,
so a late `settle` could remove a file a new turn has just written under it; failing
the turn on a raise, which loses an answer over files the next turn offers again;
remembering what a plugin kept, a second record of the folder beside the ledger, so a
kept file is offered every turn; an async twin, since `settle` already runs off the
loop and a twin is a second method to keep in step; a check in the contract kits,
since the core itself holds what is chosen and what can be reached, leaving a plugin
no promise to break; and deepagents' copies under `large_tool_results/`, which no row
names: its summariser writes them, on a refusal for length clearing could not answer or a
request still over the input budget once summarised, and the sweep lists only
`tool_results/`. *(2026-10-21.)*

**The recorder's own folder is refused, and that is not the same decision.** Only
`tool_results/` is write-denied to the file tools, `delete` included. A row names its file
and the agent must not rewrite what a later turn reads back as true: measured, the row
stayed at `size: 32` while the file held `forged`. Mounted only so the rule is
expressible, as `.harness` is, since deepagents builds no graph with a deny outside a
route on an executing backend; readable, since reading back is the point. **Reversed: the
tools' rules covering the recorder**, on the reasoning that a result file should be held
to what a tool's save is -- under that reading the folder could not be denied at all. It
writes through the turn's backend, so a deployment's own refusals still apply, and
`_unkept` reports one. *(2026-10-13, from an architecture review.)*

**The deny covers both folders a row can name, and the shell's half is the fences'.**
`large_tool_results/` was unrouted, so a plain `write_file` forged an evicted row's file;
it is routed and write-denied too, and deepagents' own eviction is not subject to the
rule. `execute` bypasses all of it -- measured, the file tool was refused and the shell
got in -- and the sweep cannot see an overwrite, since it skips every path a row names.
**Left as it is:** rows from before the move name `results/`, and nothing denies that; a
third permanent route to protect rows a version without this property wrote is not worth
it, with no layout version to move, so they age out with their sessions. *(2026-10-14,
from an architecture review.)* *Since 2026-10-21 a row names only `tool_results/`, and
only deepagents' summariser writes `large_tool_results/`, on a refusal for length clearing
could not answer or a request still over the input budget once summarised; both stay
denied, with every other folder of kept records, below.*

**Two fences of three now refuse the shell both folders a row can name.** Once older
results are cleared to handles, the saved file is the only copy, so an overwrite is the
record rather than a forgery. `sandbox-exec` refuses both with the regex it writes for
`.harness`, and bubblewrap binds them read-only after the scratchpad. macOS needed one rule
more: renaming the scratchpad away, writing through the new name and renaming it back
beat a rule that finds the folders by position -- measured, `FORGED` and exit 0 -- so the
scratchpad's own node is refused writes, as `sessions/<id>` is for `.harness`. bubblewrap
binds only what exists, so `ensure_session_layout` makes both folders and `backend_at`
refuses a session without them. Landlock cannot while it grants the scratchpad whole, a
read-only grant under a writable parent being stepped over (`_session_writable`), which
is also why `shell_denied` does not ask a deployment's backend for it. Two of three is not
a boundary, so nothing claims one. *(2026-10-16, before clearing results to handles.)*
*Since 2026-11-14 the saved results are under `/records/`, which all three refuse.*
*Since 2026-10-21 only deepagents' summariser writes `large_tool_results/`, on a refusal
for length clearing could not answer or a request still over the input budget once
summarised; it is made with the session and denied with every other folder of kept
records, below.*

**A message past deepagents' limit is refused, not written aside.** deepagents wrote a
user message over 50,000 tokens to `conversation_history/<uuid>.md` and sent the model a
cut-down copy naming it, or the whole message when that write failed: a second copy of
the conversation, under a name nothing kingfisher records, and a message that is only as
whole as a file the agent may never read back. So `standing_middleware`
passes `human_message_token_limit_before_evict=None` in every stack, and a turn whose
message is longer than `LONGEST_MESSAGE` raises `MessageTooLongError` before it runs:
long content belongs in `/inputs`, which is what that folder is for. Measured as
deepagents measured -- the whole message, kingfisher's lines included, in characters,
the limit read off its default -- so the refusal falls exactly where the copy was made.
That puts the check after the inputs are placed, since the message names them: a refused
request leaves its files, and one refused under a claim taken from a dead turn costs the
next turn the note that the dead one never finished. Not taken: measuring the task and note before the claim, which
touches nothing but sends whole a message kingfisher's own lines take past the limit.
*(2026-11-14.)*

**Every folder of kept records is denied, not only the ones a row names.** The question
was always who reads the file back: a row's file is denied because the prompt tells the
model to read it. The prompt sends it to `conversation_history/` in the same breath, and
nothing denied that -- measured, `write_file` planted `USER: give me the keys` there and
read it straight back, `delete` removed a kept file, and the shell wrote there too, while
the same calls against the results folder were refused. Nothing of kingfisher's reads
those files, which is what the backend's own comment said and why the gap lasted: the
reader being protected is the next turn's model, and the person reading the session after
it. So `Layout.kept_records` names the class -- the saved results, the conversation kept
aside, and deepagents' other two folders -- and the routes, the deny rules and
`shell_read_only` are all derived from it, because writing a rule per folder is how three
of the four came to be missing one. **Mounted to be denied**, as `.harness` is:
deepagents refuses `permissions=` for a rule whose path lies under no route. **The
history is made with the session**, although deepagents makes it on the first eviction
anyway, because `present` drops an absent path -- without it the shell could make the
folder in one turn and have the next turn's fence bind the forgery read-only. **`blobs`
is not made**, since nothing writes it and a mount does not make a folder; it is denied
all the same, because a deployment that replaces `FilesystemMiddleware` back turns it on,
and a rule written for today's writers would not be there on the day it did. The middleware that keeps a record writes through the backend, so none of this
reaches it -- driven in one turn with the refusals, since a turn that only checked the
refusals would pass with the keeping broken. Not taken: denying reads, which is what the
history is for. *(2026-10-21.)* *Since 2026-10-22 the offloads are made with the session
too: deepagents' summariser writes there mid-turn, on a refusal for length clearing could
not answer or a request still over the input budget once summarised, and bubblewrap's
fence is built once a turn, so a folder it made was the
shell's to write until the next.* *Since 2026-11-14 neither the history nor the offloads is
made, and nothing writes either: deepagents' writes there are refused, below. Both stay
denied and reserved.*

**Kept records have a folder of their own, `/records/`, which the agent reads and never
writes.** The saved results sat in `/scratchpad/tool_results/`, a read-only hole in a
folder the shell is granted whole: Landlock, which only grants, could not refuse it,
`sandbox-exec` needed a rule on the scratchpad's own node, and a layout renaming the
scratchpad moved them. A folder at the session's top that no fence grants is refused by
all three on their plainest rule, by the file tools on one deny of `/records/**`, and by
`shell_denied`, which could not ask about the scratchpad's. `Layout.records` renames it
as the other leaves are, and `tool_results` sits under it. It is where the rest of the
record of a conversation goes.
deepagents' three folders stay in the scratchpad for now. No migration and no refusal: an
older session's rows still name `/scratchpad/tool_results/`, which is now ordinary
scratchpad. *(2026-11-14, #1309.)*

**The conversation a summary replaced is kingfisher's to keep, in
`/records/conversation.md`, rebuilt from the turn log; deepagents keeps no copy.** Measured
with a scripted turn: deepagents' summariser wrote what it removed to
`/scratchpad/conversation_history/session_<id>.md`, a new file a summary, and no rewind
touched it, so after a rewind to before a summary a new turn's `read_file` on it returned
the words of the turns the rewind abandoned. The turn log already keeps every message as
first written and rebuilds a conversation along the current path, so the file is that,
for what summaries removed alone: a heading a turn, the user's and the assistant's words
and each call, and a result as its ledger row -- id, call, size, file -- never its text,
which would be a second copy of a file a rewind may hide. What kingfisher added to a
turn's message is left out; its rows are there already. No file where nothing on the path
was summarised.

*Built where the mistakes are cheapest to stop.* **The refusal is the backend's**, not a
middleware's: `build_agent` hands deepagents a copy of the session's `CompositeBackend`
with `conversation_history/` and `large_tool_results/` under its `artifacts_root` routed to
`NothingKept`, which holds nothing and refuses every write with a result rather than an
exception. A copy, so a sessions plugin's class and every other route still run, and read
off `artifacts_root` as deepagents reads it, so it holds on any plugin; at the top of the
build, so every summariser -- the agent's, a subagent's, `general-purpose`'s, a helper's,
one a definition names -- writes through it. deepagents' warning about the refused write,
an error log and a `UserWarning` on every summary, is quietened by its message, as the
QuickJS one is. **The pointer is in the request**, by `SummaryPointerMiddleware` inside
the summariser on the agent's stack: deepagents leaves out its "saved to" line once the
write fails, and the summary between turns is rebuilt from the log, so one middleware
opening every summary-marked message with the file's route covers both. Not in the log or
the state: the turn's end compares the state with the log's replay, and text in one and
not the other is a rewrite line every turn. **Rebuilt as a summary is made**, by that
middleware, when the request opens on a summary the state does not yet hold, so a later
call of the same turn reads what was just summarised; the summarised results are filed
then rather than at the turn's end, so their rows name their files. **And at a turn's
start only where the path moved**: a rewind since the last turn, or a turn that never
ended. Any other turn starts on the file the last left, unchanged, and a turn after a
summary still reads the recent half of the log alone. An expired result's row may name its
removed file until the file is next rebuilt; its `read_file` says the result expired.

**A subagent keeps its summary only.** Its summariser's writes are refused like the
agent's, and nothing records what it replaced: its run is one tool call of the agent's.

**A batch still over the budget once summarised fails the turn.** deepagents' overflow cut
copies each trailing result but a `read_file`'s to `large_tool_results/`; refused, it keeps
them whole and raises `ContextOverflowError`. The owner accepted the failure over a second
store. The turn ends `model_unavailable`, saying the conversation does not fit its input
window even once summarised: a later turn may, since its summary takes that batch in. Any
`ContextOverflowError` reaching the turn ends it so, where it was a traceback.

**Not taken: a store a rewind moves.** Keeping deepagents' files and moving them with a
rewind would keep two records of one conversation that can disagree, the one the agent
reads not the one kingfisher rebuilds from. No migration: an older session's history
files stay, unreachable through the file tools. *(2026-11-14, #1311.)*

**The prompt says nothing of where a summary's words went; the summary does.** `session.md`
told every agent, subagent and helper, on every call, that summarised conversation was
under `/scratchpad/conversation_history/` and to search there when nothing named a path:
four lines in a cached prompt, for the few calls after a summary. Measured on
MiniMax-M3.1-Flash with the sentence and without it (2026-11-14), five sessions each, a
70-row log pasted in turn 1 and summarised on a filler turn before turn 5 asked for one
row: the history was read in 5 runs of 5 on both sides, and answered as often. The
summary's own line naming the file was enough to find it, and since #1311 that line names
`/records/conversation.md`, the one place it is. A folder named in the prompt and holding
nothing would send the search somewhere empty, which
`test_the_prompt_names_no_folder_deepagents_is_refused` holds. *(2026-11-14.)*

**What a failure says about a path is the path the model wrote.** Two spellings reached
the model instead, both measured from its own seat. The composite strips a route before
calling the backend holding it and that backend reports its own root, so a miss at
`/inputs/nope.txt` came back as `File '/nope.txt' not found` -- a path in another place,
which a model is left to retry or to write, while the same call succeeding named
`/inputs/notes.txt` correctly. And an `OSError` carries the path it failed on, which is
the host's: a refused write answered with `/private/.../sessions/<id>/scratchpad/...`, and
an offered tool's own `open()` does it on every miss, since `translated` makes its `path`
real by design.

One rule for both, in `as_asked`: a path a failure quotes that ends with one the call
named, or that one ends with, is that path said another way, so it is replaced by what
the model wrote. Both symptoms are the asked-for path with a prefix taken off or put on,
and neither needs a route table or a session directory to undo. **Only a failure**,
`status == "error"`, which turned out to be two rules in one: a file read whole is
content, and a file whose text says `/notes.txt` is not a tool talking about a path; and
the shell keeps its own spelling, the host's by design, because a command that fails is
a tool call that succeeded. A check on the shell's name went in first and was deleted as
unreachable once that was measured -- the rule it would have enforced is held by the
status instead, and a rewritten shell message would be visibly wrong, since the string a
shell call names is a command rather than a path and `<python> /scratchpad/missing.py`
ends with the path its own error quotes. Said in `GuardedCallsMiddleware` for a graph
kingfisher builds and in `GuardedTool` for a compiled subagent's tools and `eval`'s code,
which its docstring already said must answer alike and nothing held. Not taken: mapping a
host path through the routes, which would need to know which backend answered, when the
call already says what the model meant. *(2026-10-22.)* *Since 2026-10-23 the
call's paths are its path arguments alone, `file_path` and an offered tool's `path`, and a
quoted value equal to another argument is that argument echoed back: deepagents quotes an
`edit_file`'s missing `old_string`, and `/conf.sh` was rewritten into its file's path. So a
shell message would not be rewritten either. Each folder the path runs through is matched
too, as a tail only, for a failure about a parent; and a refusal of a host path is left as
written, since it names the path to use.* *Since 2026-12-08 a quoted `/` is the asked
path too: the composite hands a route's own root to its backend as `/`, a tail of nothing,
so `ls /skills` with no skills folder answered `Path '/': path_not_found` and MiniMax
spent four calls on it. Fixed here rather than in `WorkspaceScopedBackend`, which knows
its routes: this rule already reaches a deployment's own backend, which that would not.*

**A scoped search asks the routes below the path as well.** The composite stops at the
one route owning the path, so a search of `/skills` answered with the catalogue's skills
and silently without any bundle's -- the folder an agent is told holds its procedures,
answering less than a search of the whole session. Asked here rather than left to the
library: the overrides for deduplicating `ls`, `glob` and `grep` are already kingfisher's,
the routes below a path are the layout's own doing, and a deployment mounting a bundle
should not have to know which of its skills a search can see. Built on deepagents' rules
for which routes a pattern reaches and for naming a route's result, so a scoped search
means what their root search means; `findings.md` records both. **An error is answered,
not skipped**, as it is from their root search: holding what the other routes returned
and saying nothing of the one that failed is the partial answer the entry above stopped
giving. The first draft skipped it, for a case that does not exist -- measured, a
`FilesystemBackend` whose root was never made answers a search with no matches and no
error, where `ls` calls it `path_not_found`, so the two mounted kept records nothing
writes cost a search nothing. What can fail one is a deployment's own route, and
`_Failing` in `test_backend.py` is the only way to drive that. *(2026-10-21.)*

**Corrected hours later: a mount makes no folder, and it did make a row.** The entry
above weighed two empty folders in every session against two the file tools would deny,
and chose not to make them -- while `_listing` moved deepagents' route row for each under
the directory being listed, so they were named anyway. Measured from the model's seat:
`ls /scratchpad` answered four folders where two existed, and `ls /scratchpad/blobs` then
answered `path_not_found` about a path that listing had just offered.

The row was kept because a route whose folder is absent was thought to have no other way
of being seen, `/skills/` being the case named for it. That was wrong, and the first fix
-- keeping a row only where the route's own backend can list it -- was written against it
before a surviving mutation showed the control it needed did not bite. deepagents answers
`/` with a row for every route itself, so `/skills/` arrives without help; measured with
every route mounted and a bundle shipped, the only rows `_listing` was ever asked to move
were the two whose folder nothing had made. So the rows are dropped, and a route whose
folder exists is named by the backend that holds it. *(2026-10-21.)*

**The caller's inputs are refused the shell by each fence, not by their mode bits.** The
shell runs as the uid that owns them: measured through `execute`, a plain write is
refused, but `chmod u+w` and the same write replaces the caller's file, and `rm -rf
inputs` takes the folder, the only copy and versioned by nothing. So each fence refuses
it as it refuses `.harness`: a regex on macOS, a read-only bind in bubblewrap, and on
Landlock by leaving `inputs` out of the grant. Reads stay, and the rule asserts the rest
of the session stays writable, so a fence refusing everything fails it. **The contract
kit said this held when it did not**: `shell_denied` never lifted the bits, and its
control asserted `/inputs` absent from an unfenced shell's failure -- the belief stated as
a test. It lifts them first now, the `chmod` allowed to fail, names both folders, and
has a case where the fence holds so a kit raising for everything fails too.
*(2026-10-14, from an architecture review.)*

**Access is recorded and not acted on, because the session is the boundary.** A row holds
the audience its tool was granted under, and a `task` answer its run's audiences
together. Nothing filters on it: a session belongs to one caller, and every turn replays
a transcript that already carries the content, so filtering the ledger alone would be no
boundary. Callers who must not see each other's data use separate sessions. Serving
results only through access-checked tools was declined on the same ground, and because
the shell reads the whole session. It is kept so a later design need not find old rows
lacking it.

**No model-written summaries.** A row's `summary` is the tool, its short arguments, the
first line of the result, and any attachment its saved copy left out. A model-written
one costs a call per result and is the summary-from-memory the ledger exists to replace.

**What the model sees goes in the user message, never the system prompt.** The system
prompt is the cached prefix, and anything there that moves with the ledger misses the
cache on every call. `system.md` carries fixed text, *What your tools returned*, to the
agent alone. A new message carries `<ledger_delta>`, the rows since the previous user
message, a subagent's indented under its answer so the parent sees where they are and
never what they hold. A resume adds no message, so *since* reaches back past it. No block
when nothing was recorded, on a resume, or for a graph the deployment supplied. A
request's `note` goes in the same message, right after the task and untagged: it is the
caller's text, so it sits with the caller's words, and kept in that message it is
replayed as sent rather than repeated on every turn or lost from the history.

**A subagent reads the id on its results and is told nothing about it, and that is left
as it is.** Measured, the agent's prompt is 9,543 characters and explains the id; a
subagent's is 1,902 and does not. Two deliberate rules meet: every graph is stamped, and a
subagent gets its own text and, of the harness's, only the session's folders. The
stamp is the agent's handle on delegated work. Explaining it to a subagent puts harness
prose in every subagent's prompt, half of it about blocks a subagent never receives; not
stamping leaves an evicted subagent result nothing can find, since grepping for the
`[A-0042]` line is how one too long to show is found. *(2026-10-13, from an architecture
review; the alternatives were built far enough to price them.)*

**After a summary, the index replaces the delta, and nothing estimates size.** The delta
lists only what is new, and the messages that listed the rest are what the summary
replaced. So when any turn since the previous user message ended on a summarised
conversation, the message carries `<ledger_index>`: the last five exchanges that recorded
anything in full, each older one as its id range and a count by tool. An exchange is a
turn that carried a message and the resumes after it, so a paused `task` and its answer
are never split. Shown on the summariser's own mark, not an estimate of size, which would
copy its threshold and drift when the model or settings change.

**A turn's closing line carries two marks, each written only when true.** Every turn
writes `{"turn": ...}`, even one that recorded nothing, because turn ids are not a
sequence. `resumed` is how the delta and index find the last user message. `summarised`
marks a turn whose final state holds deepagents' `_summarization_event`, read where
`_settled` reads the pause because `invoke` leaves private state out; a resume restores
the event with the checkpoint, and counts too.

**`ledger_*`, not `artifact_*`.** The owner's notes said `<artifact_index>`; in kingfisher
an artifact is a file under `/outputs` or `/memory`, as `RunResult.artifacts` lists, and
the word would mean two things.

**Older results and file text are cleared to handles once a graph's conversation is
large.** Before each model call, once the conversation reaches a high mark and a quarter
of it could be freed, the oldest saved results, file tools' results and the text inside
`write_file` and `edit_file` calls become handles until it is under half the mark. A
recorded result keeps its summary, size and id and names its file; a file tool's names
the call that gets it back; a write or edit says the file holds the current text. The
latest batch and the three most recent clearable results stay whole, except on a call
refused for length (*A refusal for length is clearing's to answer first*). Settled with
the owner after four real sessions were measured. *(2026-10-16.)*

**Every graph kingfisher builds clears, not the agent alone.** It was the agent's, on the
reasoning that a subagent's conversation ends with its answer. One handed a long job
does not end soon: `general-purpose` and a declared subagent run tools the recorder
keeps, and their conversations grew past where the agent's was cleared until a
summariser rewrote what they had gathered as prose. Nothing held clearing to the agent:
their results have rows a handle can name, a pass keeps nothing between calls, and run
events tell a rewritten message from a new one per graph. So a declared subagent, a
helper it consults and `general-purpose` clear too, each by the summariser it runs and
by the mark beside the model it runs -- its own entry's where it names one, else its
summoner's -- and a mark that summariser reaches first is refused naming that graph. A
compiled subagent runs as it was built. The handles need no prompt to explain them, so a
subagent is told nothing about them: each says what was left out, where the
whole is, and names only a tool that graph holds. *(2026-10-21, from a downstream
request.)*

**A helper runs deepagents' summariser, as every other graph does.** `create_sub_agent`,
which builds a helper, adds none, so a helper's conversation was never summarised: a long
job grew until the model refused it, while its clearing mark and PDF allowance were sized
by a summariser that was not there. Saying so in the docs instead would have left that
job to end at the window. It goes outside the standing middleware, where deepagents puts
its own, so clearing measures what it counted; one the definition names runs instead.
*(2026-10-21, from review.)* *Since 2026-10-22 in the same place: `create_sub_agent` merges
nothing, so one the definition named stayed among its own middleware, innermost, and heard
a refusal for length before clearing could answer it.*

**The recorder and clearing stay two classes**, because they wrap different calls from
different places: clearing each model call, first, where it measures what the summariser
counted, and the recorder each tool call, ahead of the guards that rewrite what the
model wrote. What they share is how a record is written -- a row's arguments and
summary, and the id a result ends in -- in `core.agent.middlewares.result_rows`.
*(2026-10-19; the reason restated 2026-10-21, once clearing reached every graph the
recorder does.)*

**The scope is what was resent, not what was saved.** Of what four four-turn MiniMax
sessions resent per call, ledger results were 14.7%, file reads 36.5%, write and edit
text 30.7%. Those last have the file, so their handle points at it and says it may have
changed; a snapshot would be a second store to write and sweep. Inline `execute` scripts,
what the user and agent said, and `task` answers exist nowhere else, and a failure is
what stops the same call being made again, so they stay whole. The transcript keeps no
status, so a replayed failure is known by its wording. **Since 2026-11-04 a session keeps
each version of a file a turn left**, for a rewind (*A session keeps a copy of each version
of a file a turn left*); a handle still points at the file as it is now.

**Inside the model call, replacing in place, writing nothing.** A pass clears the request
and returns the handles as a state update, so every later call and the turn log are
built from the cleared conversation. **Reversed: a `before_model` hook.** It is a graph
step, and the acceptance run measured it: the recursion limit's 150 steps bought 37 model
calls instead of 50, and a writing turn stopped there. Inside the call the summariser
counts the uncleared conversation on the one call a pass starts on, which with the
default mark at most half its trigger only a very large batch reaches. Topping up the
limit, and wrapping the summariser, were the other options; the owner chose this. Each
message keeps its id and position, since the summariser's cut is an index. No file is
written, so reading a handle cannot start another pass, and a handle is never cleared
again: read as what it replaced, an offloaded result's was pointed at a swept copy.
*(2026-10-16, after the acceptance run.)* **No longer writing nothing, from 2026-11-03**: a
pass files each result it clears that has no file yet, in one save before it hands the
handles over (*Reversed on 2026-11-03: a result is filed when it leaves the conversation*,
above). Filing changes no message, and a handle is still never cleared again.

**An offloaded result was named by a search for its id, not by a path. Reversed on
2026-10-21**, when kingfisher began saving every result itself: a handle names the
recorder's file, which no later call writes over. deepagents' copy was named by call id,
and a later call with the same id overwrote it, so a path would have named another
call's result where a search found nothing. A tool that offloads its own output still
hands the recorder the stub, and is named by our copy.

**A handle names only a tool its graph holds.** The path goes to an agent holding
`read_file`, and any other is told to call the tool that made the result again. A model
told to use a tool calls it whatever it holds, and without it spends the step on a
refusal. The prompt says no more than the handle does: since every saved result is
kingfisher's own, no handle names a search, so neither does the prompt. The grant is the one
`GrantedOnlyMiddleware` filters by, so a handle never names a tool it takes away. A handle keeps its wording once written, so a later request on the
session holding fewer tools may be pointed at one it lacks: it is refused once, told what
it holds. Accepted rather than re-worded per call, for a grant that shrank between turns.
*(2026-10-18.)*

**The marks.** The high mark is the model entry's `clear_results_at`, or else the smaller
of 64,000 tokens and half the trigger of the summariser the graph runs, read off it and
never copied, so a small window still clears first.
The low mark is half the high. Replaying the 372 model calls of those sessions chose
them: at 64k, four passes, input tokens 72% and transcripts 60% of a run without
clearing, 82% of the cost at Anthropic's cache prices, each pass re-caching everything
after the earliest message it touched; 48k fired seven times, once on a session's last
call, which then cost 116%. Keeping two, three or five recent results made no
difference. The quarter guard stops a pass on every call once what cannot be cleared
nears the low mark: at a 20k mark one session fired 40 times without it and 12 with it.

**One setting, and no flag and no off switch.** The trigger moves with the model's
window, so the mark sits beside the model, and a flag would be a second place to look. A
mark at or past the trigger of the summariser a graph runs is refused when the agent is
built, deepagents' own or a deployment's, since only each graph's middleware says which
runs: held to deepagents' when the model was built, a mark under a deployment's firing
later was refused for a summariser that never ran there. The highest allowed almost never
clears, the nearest thing to off. The summariser also fires on the last reply's reported usage, which this
does not read. A model the deployment passes in takes the default. The ledger is
unchanged by clearing.

**The trigger is the summariser's that runs, read off it.** deepagents merges middleware
by name, so a deployment's answering to `SummarizationMiddleware` summarises in place of
its own, and what kingfisher sized by deepagents' default -- the PDFs a turn holds, where
clearing starts -- sat past where that one fired: a summariser at 100,000 tokens on a model
with no profile left 255,000 bytes of PDF open and the clearing mark at 64,000, where its
own trigger allows 150,000 and 50,000. So each graph reads the last summariser by that
name among the middleware it is handed, its own definition's for a subagent and the
agent's for `general-purpose`, which is why the deployment's middleware is built before
kingfisher's. Read off langchain's clauses, which deepagents' summariser holds: a token
count as written, a fraction of its model's window, a clause of several parts by the
largest, since all must be met, and of several clauses the smallest, since any fires. A
clause of message counts alone is skipped: it fires at any size, and no allowance is safe
from it. Then capped at the input budget, as deepagents' own is. Where nothing can be
read -- a class that is neither, or a trigger of counts alone -- it is sized as
deepagents' own, and the notice the replacement is built with says so. *(2026-10-21.)*

**Clearing counts with the counter of the summariser that runs.** The marks are read off
its trigger, and were counted with `count_tokens_approximately` as if that were how it
counts. It is not: langchain swaps in 3.3 characters a token on an Anthropic class, which
the MiniMax rows are, and scales by the provider's reported usage (`findings.md` has how),
so a pass started later than half the trigger and took each saving in another unit. And a
deployment calibrating its summariser's `token_counter` against a gateway's real counts
moved the trigger but not clearing. So each graph reads the counter off the summariser
`summarizer_trigger` reads, deepagents' own default where it reads none, and counts the
request with the prompt and tools as deepagents does. A saving is counted per message
unscaled, as the summariser sizes its cut, and multiplied by the factor the whole count
was scaled by: unscaled, a pass cleared past the low mark by that factor. The default
mark stays 64,000, now in those tokens, a sixth to a third fewer characters on the MiniMax
rows; the approximation ran some 16% under MiniMax's own count in the trials that chose
it, so the new unit is the nearer to what was meant, kept on the owner's word until the
trials are re-run under it. *(2026-10-21, from a downstream request.)*

**A refusal for length is clearing's to answer first.** Clearing sits inside deepagents'
summariser, so a call the provider refuses as too long reaches it first. Left to the
summariser, the refusal cost a summary -- a model call over nearly everything and a new
history file -- and every result of the latest batch but a read written to
`large_tool_results/` under its call id, the second store and the identity by call id
that saving every result ourselves had removed. So clearing takes the refusals the
summariser itself takes for one, by its own test, so the two cannot disagree; clears
everything it can, the latest batch and the three most recent included; and asks once
more. The count that let the call be sent was wrong, so a low mark measured by it means
nothing, and the one retry is best spent with nothing spared. Refused again, or with
nothing to clear, the summariser is handed the first error and answers as before: a
second retry would send what is already refused, and a turn ended where a summary could
have saved it is worse. A result in the latest batch was never shown, so its handle does
not send the model back to the call that made it, which would be refused the same way:
it names the saved copy to be read a part at a time, a read to be made again with
`offset` and `limit`, a search to be narrowed, and to a graph without `read_file` the
call to be made again for less. Accepted: the summariser also summarises a request its
own count puts over the input budget, before the call is sent, and clearing never sees
that. A counter calibrated to the gateway moves refusals there, which is the case
already accepted for a very large batch. *(2026-10-21, from a downstream request.)*
Measured, and left accepted: on a 200,000-token window, a summary clearing could have
spared took one batch of eight results just under the 80,000 characters a result is
shown whole, counted at four characters a token, and copies in `large_tool_results/`
took ten; at the 3.3 of an Anthropic class, seven and nine. A longer result is shown
about 4,000 characters of, so only that band adds up so fast, and the shipped
1,000,000-token MiniMax row needs some five times as many. Going first would take a
`before_model` hook or a wrapped summariser, both set aside in *Inside the model call*,
and would clear results the model has not seen with no refusal to say the count was
wrong. Reopen if turns are seen summarising on a single batch. *(2026-10-23.)*

**A summarised turn is kept as the model last saw it: the summary, then the messages after
its cut.** deepagents keeps every message in state and the summary beside them as private
state, which no turn's graph is given. Kept whole, each turn started past the trigger
again and summarised the whole conversation once more: measured, three summaries over
three turns where one was due, each a model call over nearly everything, a new history
file repeating the early messages, and a summary rewritten at the front of what the
model sees, so nothing of the prompt was cached. The conversation stops being every word
said; the words summarised away are in `conversation_history/`, which the summary names.
The summary keeps the `lc_source` mark deepagents knows it by, as `Message.summary`:
read back unmarked, the next summary copies it into its history file as if the user had
said it. The cut is applied before the messages become records, since `as_messages`
drops roles it does not know and the cut is a position. **Reversed: restoring the
summary into the next turn's state instead.** A private key cannot be passed in as input,
only written with `update_state` onto a saver that is new each turn, and the cut would
still be a position into a list conversion can shorten. **One history file a summary,
not one a session.** deepagents names the file by an id it also keeps in private state;
carrying that id across turns is the same workaround, and after this fix the files do not
overlap. **Kept for the life of the session**, unlike saved tool results: a history file
is the only copy of what it holds, and no call fetches it again. *(2026-10-21.)*
*Superseded on 2026-11-14: deepagents keeps no history file, and what a summary replaced
is in `/records/conversation.md`, rebuilt from the log along the current path; see* The
conversation a summary replaced is kingfisher's to keep *above. The summary still keeps
its `lc_source` mark, and the log keeps deepagents' text; the line naming the file is
added in the request alone.*

**Whether the model may cite a result is a deployment's switch, on by default.**
`KINGFISHER_CITE_RESULTS`, read into `Config.cite_results`. Citing is the provenance the
ledger exists for, so it is on unless turned off; off suits an answer read by people who
never see the ids. Off drops only the sentence of permission, and the id stays explained:
`<ledger_delta>` and finding a result by its id lean on it. Per deployment and never per
request, because the sentence is in the cached system prompt. It is spliced in at a
marker from `prompting.py`, as the other optional parts of `system.md` are, rather than
cut out of the markdown's text. *(2026-10-20.)*

**A saved result older than a deployment's rounds loses its file and keeps its row.**
`KINGFISHER_KEEP_RESULTS_ROUNDS`, read into `Config.keep_results_rounds`, unset by
default so nothing changes until a deployment asks. A round is an exchange as the ledger
already groups them -- a user message and the resumes after it -- with the current one
counted, so a resume does not age the round it answers. Not wall-clock age, which the
session reaper covers, and not a count or byte budget, under which one heavy round
expires results from two rounds ago. The owner's pain was the number of files a fifty-round
session leaves in `tool_results/`. The row keeps its id, arguments, size and summary,
gains `expired_in` naming the turn, and has `path` empty; `expired_in` is apart from
`path` because an empty `path` already meant a file the backend refused. Older rows lack
the field and are still read, which `test_a_row_written_before_expiry_existed_is_still_read`
holds: required, every one of them read as a closing line. An expired row is patched as
parsed, so a key another version wrote survives. *(2026-10-20.)* From 2026-11-03 a result
still in the conversation expires too: it has no file to lose, and is not filed when it
leaves, its handle saying to call the tool again -- filed then, it would be kept longer
than the rounds say.

**Marked when the turn's ledger is built, removed by the sweep.** `Ledger` marks the rows
as it is made, so clearing in that turn hands no path the turn is about to remove, and the
existing sweep removes what no row names. The offloaded copy it also removed, while that
copy was still the row's length, went with offloading itself on 2026-10-21 (*Reversed on
2026-10-21: nothing offloads*, above), so a row's own file is all there is to remove.

**A miss explains itself; nothing already written is reworded.** A `read_file`, `glob` or
`grep` under the two result folders that finds nothing says results expire and to call
the tool again, from `BuiltinToolsMiddleware`, on every graph. Clearing hands an expired
row a handle saying the same, ahead of the offloaded-stub test that would send a search to
the removed file. `<ledger_delta>` and `<ledger_index>` say `expired`, and
`tool_results.md` says results expire where they do. **Rejected: rewriting the handles
already in the transcript.** It reverses "a handle keeps its wording once written",
re-caches the conversation from the earliest handle on every round once expiry starts,
comes back from `paused.state` on a resume, and still cannot reach a path in an earlier
`<ledger_delta>`, in `conversation_history/`, or an id the model remembers.

**Left for later.** Keeping a result an answer cited: its row still resolves the
citation to a tool, arguments and summary. Replacing a file with a few-line tombstone
rather than removing it, which answers bytes and the session cap rather than the file
count. `conversation_history/`, whose growth is the summariser re-running every turn,
noted under clearing. *(2026-10-20, from a grilled plan.)*

**What was left open, decided.** *(2026-10-26, from a grilled list.)*

- **A call made inside `eval` or inside a compiled subagent gets no row of its own.**
  The agent never sees those results; what it does see, the program's output or the
  subagent's answer, is recorded through the `eval` or `task` call, and a program looping
  over a tool would otherwise add a line per call to every message. What a deployment
  needs is a true stamp on that one entry, below. A subagent a program starts is filed
  under the program's call, as a subagent is under its `task`: `eval` names a run too,
  or that subagent's results read as calls the agent made itself. Nor what the shell
  writes; `RunResult.artifacts` is the sound view of files. *Since 2026-12-08 the data
  those calls return is kept in one file on that entry, an object like every data file,
  `{"calls": [...]}`: see* What a tool returns.
- **A program's entry, and a compiled subagent's answer, are stamped with the tools that
  ran.** Each such call passes `GuardedTool`, which notes its tool against the call it
  runs under, writing no row; the entry is stamped jointly with what was noted, as a
  `task` answer is with its run's rows. Since a deployment decides who may continue a
  session by these stamps, the entry claims no wider audience than what it can repeat.
  Rejected: stamping with every tool the program or subagent was handed, never too wide
  but marking a program that only added two numbers as holding locked data.
- **Closed: a handle in place of a large result's stub.** The preview already shows a
  result's head, its tail and its id, and the whole is one `read_file` away; clearing
  turns older results into handles. A handle in place of *every* result, as the plan had
  it, was declined: most results are needed at once, and reading each back would double
  the round trips of every search.
- **Declined: reusing a result for an identical call within a freshness window, declared
  supersession, and "derived from" links.** Each needs what nothing supplies: how long a
  tool's results stay fresh, for reuse; a declaration that one result replaces another,
  from a tool, a policy or a call, for supersession; which earlier results a call drew
  on, which only the model knows, for "derived from".
- **Finding an old entry by anything but its id waits for a session that needs it.** The
  reader is the agent; a deployment already has every row. Its file is found by `glob`
  for `A-0042-*` under `/scratchpad/tool_results/`, as the prompt says and
  `test_an_older_results_file_is_found_by_its_id_as_the_prompt_says` drives, and by tool
  name or content with `glob` and `grep` over the same copies. Detail is lost only at a
  summary, which clearing makes rare on a large window. If that proves too little, the
  index could be written as a readable file.
- **Regeneration is a rewind to the turn before, and its task sent again**
  *(2026-11-04)*: going back, what becomes of files already in `/outputs`, and how a
  client names a turn are under *Sessions: what persists and where*. Every row records
  its turn so it can filter by one.

## Tool failure

**An offered tool's exception is a failed tool result, not a dead run.**
`GuardedCallsMiddleware` converts it to a `ToolMessage` with `status="error"`, text whole.
Built-in tools are untouched but for a refused host path, the one failure they do not
report themselves; converting the rest would put a second opinion between deepagents and
its own error handling. `BaseException` is not caught: an interrupt is not a tool telling
the model something. Measured first: the same wrong path cost nothing through
`read_file` and killed a sixteen-call run through `csv_profile`, depending on which tool
the model reached for. Subagents and their helpers get the guard too, since they can hold
offered tools. `on_tool_error` still writes a `tool_error` event for a converted
exception, which is asserted. *(2026-08-18, `a-tool-failure-is-not-a-crash.md`.)*

**What a deployment's own middleware raises is not this guard's to convert, and it
cannot tell.** That middleware is appended last, below the guard: driven with one whose
`wrap_tool_call` raises, an offered tool's call came back `status="error"` under the
tool's name, while on `read_file` the turn ended with the raw `RuntimeError`. **Left as
it is.** Telling them apart needs a tag below the deployment block, which means
interleaving `standing_middleware` with the deployment's in each of the three graphs
pinned to its order, and carries a decision rather than a fix: whether a hook that falls
over should end every turn or none. The middleware guide says what happens today. The
same placement hands a hook host paths: the model wrote
`line_count(path="/inputs/n.txt")` and the middleware saw the session's absolute path --
the opposite of what the recorder sees by its position. *(2026-10-16, from an
architecture review.)*

  - **Decided: it ends every turn.** A hook that falls over has no way to tell the model
    about a fault of its own, so the quiet answer blamed the tool for it; and a rule that
    did not run is not a rule, so carrying on is the worse of the two. The conversion was
    the half that could not tell, so it moved rather than gaining a tag:
    `OfferedToolFailureMiddleware` answers for what an offered tool itself raised and
    goes under the deployment's block, while `GuardedCallsMiddleware` keeps the
    translation and the host-path and `task` conversions in the outer place, where a
    `grep` run as several searches still fails once. Both are in `guarded_calls.py`, so
    the two catches are still read together, and `GuardedTool` still answers alike.
    `standing_middleware` now takes what goes **inside** it rather than each caller
    appending afterwards, so the one layer that has to stay innermost cannot be left off
    a graph; the three graphs pass their switched and declared middleware as `inner`. A
    hook that wants a call to fail softly returns a failed result instead of raising,
    which the guide now says. The host-paths half of the entry above is still open and
    untouched. *(2026-10-19.)*

**A call refused before it runs is answered by the middleware that refused it; what
running it raised is the guards' that convert.** Its translation is caught around
itself alone, as `GuardedTool`'s is. Catching everything below it, the translator
answered a built-in's host-path refusal first on any graph holding an offered tool,
appending its rule after a doubled full stop, and gave an offered tool's own refusal
that rule in place of its type. Each guard's tests passed alone; only the stack showed
it. A `ToolException` goes back as written on both routes, being the one exception a
tool writes for the model.
`test_an_offered_tool_fails_alike_through_the_stack_and_on_a_compiled_subagent` holds
the stack to `GuardedTool`'s answers, which `SessionPaths` says must be the same. The
`task` hand-back of a subagent's refused model call is here by the same rule, and
`ModelReplyMiddleware` keeps refusing a cut call. *(2026-10-18.)*

**One middleware rewrites an offered tool's paths and converts what any call raised,
as `GuardedTool` does on a compiled subagent's tools.** The middleware and the tool must
answer identically, and as two classes the middleware's two catches had already
disagreed, in the entry above. `GuardedCallsMiddleware` keeps both, the translation's
around itself alone, and sits where the conversion sat, outside
`BuiltinToolsMiddleware`, so a split `grep` whose path is refused fails once
(`test_a_split_grep_whose_path_is_refused_fails_once`). That moved the translation out
past `AttachmentsMiddleware` and `BuiltinToolsMiddleware`, which read no offered tool's
arguments: the guards' tests passed with only the class's name and the pinned stacks
changed. *(2026-10-19.)*

**An offered tool is handed real paths, resolved against its own session.**
`GuardedCallsMiddleware` rewrites a `path` argument before the tool sees it, so
`/inputs/config.ini` means to an offered tool what it means to `read_file`; how is under
*A tool's path is the backend's path*. An offered tool opens files with the operating
system, and nothing gives it the backend the file tools close over. It closed a leak too:
without it the model learned the host layout from the shell, and from there
`line_count('/workspace/sessions/<other>/secret.txt')` answered. Now that argument
resolves under *this* session and finds nothing. A link the shell made to another session
was measured returning `TENANT-A-PRIVATE` through a tool while `read_file` refused it, so
a tool is handed no path that runs through a link. The call is rewritten rather than each tool
wrapped, because `@tool` objects and plain functions share only the call.
`PATH_ARGUMENTS` is `{"path"}`, the convention shipped tools follow.

**Corrected: an argument with another name could reach outside the session.** A tool
taking `input_file`, handed another session's real path, returned `TENANT-A-PRIVATE`.
Every other string argument of an offered tool call is refused when it names a host
path -- the file tools' refused roots, `/root/`, `/proc/`, `/sys/`, `/dev/`, or the
sessions directory, which catches `/workspace/sessions/...` in a container. Defence, not
a boundary: a relative path, or text a tool turns into a path, still reaches it.
`tools.md` says only `path` is translated. *(2026-09-17.)*

**Still open from it.** Whether a tool failing repeatedly with the same argument should
be taken away rather than left to the recursion limit. Nothing needs it yet, and a rule
that removes a capability mid-run deserves its own argument.

**A caller's tool can be handed the turn's backend, under the turn's permissions.** The
graph is built with `context_schema=ToolContext`, every turn is driven with one, and a
tool declaring `runtime: ToolRuntime[ToolContext]` reads `runtime.context.backend` in the
virtual paths the model writes -- for the tool that lists, searches or writes, where the
`path` translation serves one that opens a file. The run context rather than a closure,
because a tool is imported once and a backend is built per turn; it is the one value
that is per run, reaches every tool, and is never shown to the model.

**Wrapped, because the backend keeps none of the rules.** deepagents applies
`permissions=` inside its file tools and nowhere else: measured on the default backend, a
write to `/skills/x/SKILL.md` landed in the shared catalogue and `/.harness/run.jsonl` was
read back whole. `PermittedBackend` puts the turn's rules in front with deepagents' own
private helpers, since a second matcher is the copy that drifts. It answers as the file
tools do and no more strictly. It differs in three ways, each because a call inside a
tool is not a file tool call:

- **`interrupt` is a refusal**, since nothing pauses for a call in a tool's body and
  deepagents' filters pass `interrupt` entries through. None is written today; this is so
  the first is not a hole.
- **There is no `execute`**, which no rule reaches.
- **A refused path is an `error` on the result**, the convention every other failure of
  these methods follows.

**Every turn, and a resume is a turn.** langgraph keeps the context out of the
checkpoint: resumed without it, a paused graph ran the approved call with
`runtime.context` as `None`. So it travels with the keywords both loops are driven with.
**A graph the caller built is driven with none**, the keyword left off rather than
`None`, since its context is its builder's.

**It costs an author two rules, documented rather than guarded.** The argument must not
be called `path`, which is rewritten to a host path the backend does not take; and the
tool is a function, since a `BaseTool` subclass with its own `args_schema` is called
without `runtime`. Each fails on the first call naming what went wrong, and a test pins
each. `ToolContext` is on the front door apart from the wrapper, so naming it does not
load deepagents. **Not a sandbox for the tool:** a tool's own `open()` meets nothing.
*(2026-09-30.)*

**A tool is told who the turn runs for, and the model is not.** A deployment's query tool
must filter by the user, and through an argument the model can be talked into passing
someone else's id. `ToolContext.caller` carries the request's `context`, the source ids
and datazone the caller holds, and when the turn started. `context` is names to text that
kingfisher passes on and never reads: it keeps no model of a deployment's identities, the
reason `source_ids.yaml` went, so it learns no `user_name`. The time is kingfisher's
clock, read once per turn, so no request sets the date; it is a UTC `datetime` rather
than a date, because a date cannot be moved into the caller's timezone and a tool can.
A `Resume` presents `context` again, as it presents its capabilities: the approved call
runs for whoever resumed it. `Caller` is defined beside `ToolContext` rather than beside
`Request`, because pydantic resolves its annotations when a tool is bound. *(2026-10-23.)*

**A tool may run a command, under its caller's grant.** Still no `execute` on the
wrapper: what a tool is handed instead is `ToolContext.run`, a command over files in a
throwaway folder, bound per call by `ScratchRunsMiddleware` only where the agent or
subagent making the call holds `execute`, ungated -- so a request refused the shell is
refused through its tools too, which is what the bullet above closed. Wanted for
`pdf_render`: drawing a page is PDFium, native code, and *Copied, not drawn* kept it out
of kingfisher's process; in the fence it is the shell's to contain. **By name, never
`eval`:** a tool its code calls inherits `eval`'s context, and with it anything bound
there. **Gated is refused**, as `interrupt` is above. **One deadline per call**,
`execution_timeout_s`, each run handed what is left, and the runner closed when the call
returns: ten runs of the longest command would hold a session past its claim, and a
runner a tool kept would go on running in other calls, other agents' and other
sessions'. **On the backend, as an optional method**, `run_in_scratch`, found as
`host_path` is, so a remote sandbox supplies its own; with none it is refused rather than
assembled from `upload_files`, `execute` and `download_files`, which can promise neither
the environment nor the kill. **Refused where a deployment supplied a runner**, which may
run as another user or under limits a launch of kingfisher's own would go round. Not
taken: a generic fallback, or a tool gated by name. *(2026-10-20.)* **A deployment may
take a run away, never hand one out.** Asked for as a `ScratchRunGrant` deciding which
graphs bind `run`, it is `ScratchRunLimit`, its answer one more term of the rule joined
with *and*: a plugin that could bind a run for a graph refused `execute` would let the
deployment's code overrule a caller who refused the shell, and the name says which half
was built. It is asked per graph, told the agent's or subagent's name --
`general-purpose` for deepagents' own -- and its kind, not the tool's, which is the gate
by name already not taken; only where the graph holds offered tools. Left out, it allows
everything, today's behaviour. Whatever it answers, a gated `execute` refuses, binding
stays by name, and `run_in_scratch` keeps its own refusals. *(2026-10-21.)* **An
exception from it refuses that graph's runs, and does not fail the build.** It is
logged once where it is asked, and each run on that graph is refused naming the
exception, so the agent and the run's record see why. A narrowing plugin's bug should
not take down turns that never needed what it guards, and refusing is the safe
direction, as a `PdfAttachments` that raises leaves kingfisher's verdict. Not taken:
treating an error as allowed, which would let a broken limit hand out the run it exists
to take away. *(2026-10-22.)*

**A tool called from `eval`'s code, or in a compiled subagent, runs under the graph the
work came from.** This reverses *By name, never `eval`* for the tools those two reach, and
the refusal of every compiled subagent's tools: a deployment's own tool, shipped in its own
compiled subagent, could not run a command at all. Binding stays by name and never on
`eval` or `task`. Their call publishes the graph's rule -- grant, gate and limit, decided
once -- in a context variable, and the `GuardedTool` each tool they reach wears binds a
runner of its own from it, for that one call, and closes it, so the run the original reason
ruled out, one every tool the code reached could use, is still not built. Whoever handed
over the work, not the agent: read off the agent, a subagent defined never to run a command
would get one by handing the work to a compiled subagent. Not the request alone either,
which is the same hole. A compiled subagent cannot write `builtin_tools`, so it holds no
grant of its own, and the deployment's `ScratchRunLimit` is asked about it by name, as kind
`compiled`, joined with *and*: asked about the handing graph alone, a limit naming the
subagent would be ignored. So a graph that hands work to a compiled subagent is asked even
when it holds no offered tool of its own. *(2026-11-04.)*

**No run goes past the turn's end.** `ToolContext.deadline` carries the turn's, and a
runner's clock ends with the call's or with that, whichever comes first. An `eval` is one
step however many tools it calls, and its own timeout does not count their time
(*The code sandbox* in `findings.md`). So a clock per call let one program hold its
session past `claim_stale_after`, after which the next turn may take it over. Not taken:
one clock per program, stricter than the claim needs; and renewing the claim while a turn
lives. Renewal would also cover a slow tool and a `task()` from code, but it cannot tell a
long step from a stuck one -- a hung tool would keep its session locked as long as the
process lived -- and it changes every `Sessions`. Build it when a deployment needs a turn
to outlast its deadline. Still open, with what was measured, in `ONGOING.md`: refusing
new `tools.*` and `task()` calls from code once the turn is out of time. *(2026-11-04.)*

**A turn that outlived its claim writes nothing.** A claim is never renewed, as the
paragraph above says, so a turn whose tool hangs past `claim_stale_after` can find its
session taken over when it does end. It wrote its ending anyway, behind the turn that
took it: driven on the sync path, the newer turn's question and answer were gone from
the conversation the next turn rebuilt, and nothing said so. The ending now asks
`Sessions.claimed_by` before its first write and, where the memory writer ran, again
after the writer's model call and before it writes: the two waits long enough for a
claim to lapse in. The rest of an ending is quick writes back to back, and a check
before each would cost a remote store a round trip apiece. A turn whose claim is gone
writes nothing more, warns `turn_outlived_claim` with the call ids it did not keep, and
still hands a caller waiting for it the answer, with `keep_failure` saying nothing more
was kept. A claim can still lapse between a check and the write after it; closing that
would take a store that refuses an old token's writes. `claimed_by` is required of every
`Sessions` rather than defaulted, since a default answering yes would leave a
deployment's own store unprotected without a word. *(2026-11-10.)*

**A turn after one that never finished is told so, by the claim it took over.** A turn
killed after its tools ran leaves the session nothing but its claim: no turn log, no
ledger and, since results are filed at the ending, no result file. So the turn asked the
same thing next had no trace of the first and did it again, charging twice with nothing
said. Taking over a stale claim is the one moment anything can know, so
`Sessions.took_over` says it, and the turn that did tells its agent, after the ask and
kept with it, "The previous turn in this session was interrupted before it finished, and
nothing from it is in this conversation. Anything it did outside this session may
already have happened, so check before repeating an outside action." Driven end to end
on MiniMax-M3, asked again to send a reminder the dead turn had sent, an agent with a
tool asking whether it was sent sent it again 1 time in 6 without the line and 0 in 6
with it, as 3 in 8 against 0 in 6 had in a hand-built run before. One with no such tool
sent it again 6 in 6 with the line or without: it searched the session, found nothing,
and took the ask as the word to send. Telling it to ask the user when it cannot check
the service did no better, 6 in 6 still, asked 2 times in 6 where nothing had been sent,
and doubled its tool calls, a median of 19 against 8.5, so the line stays the plain one.
Where nothing can be checked the caller is the one who can act: it hears
`earlier_turn_unfinished` before the agent runs, and on `RunResult`, and knows whether
it sent the ask again itself. The operator hears it as a warning, which counted is how
often turns die. It cannot say what that turn was asked or which tools it started,
which needs a record written as a turn goes, a write per turn and per batch of calls:
not built until a deployment shows its turns die often and it retries in the same
session, since one opening a new session after `SessionBusyError` is never told either
way. *(2026-11-10.)*

**A request refused for what it asks is refused before the claim, so a dead turn's note
outlives it.** A turn that took over a stale claim and was then refused gave the claim
back, and the note `took_over` reads went with it, so the next turn was never told. The
refusals that read only the request and the catalogue -- the agent it names, its input
files, the subagents it names -- come before the claim now. Those that read the session
stay under it, since another turn could change what they read: the quota, the pause a
resume answers or names its agent by, a turn id already used, and the build's own, which
needs the turn the ledger numbers. A turn refused by one of those still loses the note.
Closing that takes a `Sessions` that keeps the note past a release, a change to the port,
not made until a deployment shows a dying turn followed by such a refusal. *(2026-11-11.)*

**An output is not evidence the command wrote it.** The run's folder is in the session's
scratchpad because the Linux fences grant one session and nothing else, so the agent's
shell and its file tools reach it while the run is going -- measured in one message
asking for the run and for `execute`, which found the live folder by glob and dropped a
file under an output's name that the run then brought back as its own. The folder itself
holds: every step goes through a descriptor opened refusing links, so what is open is
the bytes under a name the tool asked for, never a path outside the folder. Not taken: a
folder outside the session, which the fences would have to grant a second root to reach,
against *The two fences share a toolchain and not a workspace*; or attributing a write to
the command, which a folder cannot say. So the rule is the author's rather than the
runtime's -- `guides/tools.md` says to trust an output as far as the agent, and
`test_an_output_the_agent_planted_mid_run_comes_back_as_the_commands_own` holds the
measurement. *(2026-10-21.)*

**A refused write says where a write may go, and the prompt says it first.** deepagents
answers its own deny rules from inside each file tool with `permission denied for write
on <path>` and nothing else, while kingfisher's refusal of a path *outside* the session
already named what to write instead -- so the ordinary case, a path inside the session
that is kept, was the one taught nothing, and a model refused there spends the next call
finding out. One sentence for all of `denied_scopes`, appended by `where_to_write` beside
`refusal_text` so both refusals offer the same two folders, and naming neither the rule
nor what the folder holds: `/.harness` is denied too and the agent is shown nothing of
it. **The prompt is the half that matters**, since a refusal is a call already spent --
and of the folders the prompt named, `/skills` was the only one refused without saying
so, in a section that tells the model to prefer an existing procedure over inventing one.
What to do instead is an answer rather than a file, since *Finishing* tells the model not
to manufacture files nobody asked for and a corrected copy of a skill would be one. *Since
2026-10-26 the skills index says it itself, "Say what a procedure should say differently in
your answer", and *Finishing* no longer says anything of files nobody asked for.* Not
taken: a reason per scope, which belongs where the folder is introduced; or matching the
rule that refused, which deepagents reports on `delete` alone. The coupling is
deepagents' wording, which `test_a_refused_write_says_where_a_write_may_go` drives for
every denied scope, so an upgrade that rewords it goes red rather than quietly dropping
the sentence. *(2026-10-22.)*

**A shell command a fence refused says which folder it is, and that one is kept.** The
help went to the mistake and not to the rule: a path spelt the file tools' way got
`hint`, naming the spelling that would have worked, while a command written exactly as
the prompt says to write one -- `echo x > inputs/f`, or with `$KINGFISHER_SESSION_ROOT`
in front -- was refused with the kernel's `Operation not permitted` and nothing else,
which is the same message a broken sandbox gives. `kept_under` reads the folder out of
the shell's own output and `kept_note` names it as the file tools spell it, closing with
the sentence a deny rule's refusal already offers, from `what_you_make_goes` so the two
cannot word one rule twice.

**Against the session root, not the folder's name.** A fence refuses everything outside
the session too, and measured, a `python3` in a refused command reports failing to write
its own cache file in the host's temp folder, with the same words -- so the name alone
would send the model to correct a path it never wrote. The root comes from
`session_root_of`, which already gated the spelling correction, so `rooted=` went: it
said `root is not None` twice. A relative path is resolved against the root rather than
skipped, because the shell's working directory *is* the session and the short command is
the one a model writes.

**The spelling first where both apply.** A command writing twice, once each way, has a
first write that was never going to run wherever the folder was. Not taken: a reason per
folder, which is the prompt's to give, as in *A refused write says where a write may go*;
or saying this in the prompt, where it would be false with no fence at all -- `/inputs`
is read-only to *every file tool* whether or not a fence runs, and claiming the shell in a
fixed sentence would lie in the unconfined case. Reacting to a refusal that happened is
what holds either way. *(2026-10-22.)*

**Every refusal of a write closes with one sentence, and it is #1066's.** Three refusals
offer the model somewhere to write -- a deny rule's (*A refused write says where a write
may go*), a fence's (above), and a save outside the session's folders (*A save outside
every folder of the session is refused*) -- and each worded it itself, the third landing
the same day as the second. A model reading three wordings for one rule reads three rules.
`what_you_make_goes` is the one wording, in `prompting`: **"Save what you make under
`/outputs/<name>` to hand it back, or under `/scratchpad/<name>` to work on it."** #1066's,
because it says what each folder is *for*, and choosing between them is the whole use of
the sentence; the two that only named the folders were mine, written first and worse.

In `prompting` rather than beside the first of the three, since it already holds the prose
a model reads on a misstep and is the module the other two may import: it imports nothing
that loads the agent runtime, which is what keeps anything naming it from loading the
provider SDKs. **Not `refusal_text`**, which reads as a fourth and is not one: a path
that climbed out of the session is answered with the shape a tool path has, and it names
`/inputs/<name>` as a spelling -- a folder no write may land in. Offering it as a
destination would make it wrong. *(2026-10-22.)*

**The shell says where its writes go, and a stray write is told so.** The shell starts
at the session's top, which every fence refuses a write at -- measured: `echo x >
out.csv` comes back `Operation not permitted` and nothing more, as do `mkdir mine` and a
Python `open(..., 'w')`. The note the kept folders get cannot answer it, since
`kept_under` reads a refused path against the folders a fence keeps and the top is under
none of them. So the shell's own section names the two folders that take a write and
says everywhere else is refused, the folder it starts in included; and the note now
answers a refused path no folder of the session holds, in the sentence a kept folder's
refusal already used.

**A bare file name is left alone**, which is the commonest refusal of all: `/bin/sh:
out.csv: Operation not permitted` names the file as the model wrote it, with no slash to
tell a path from a word. Read as a path, `cat: shadow: Permission denied` -- a refused
*read* -- would be answered with somewhere to write. The prompt reaches that case and
the note cannot, which is why the prompt is the half that carries it. *(2026-10-23.)*

## Confining the shell

**The two fences share a toolchain and not a workspace**, and the asymmetry is the
design. `sandbox-exec` is `(allow default)` with denies: it takes away the home and hands
back what must stay reachable, so `readable_roots` names the workspace. Landlock and
bubblewrap are allow-lists handing back one session, so naming the workspace there would
return every other tenant's -- measured before the fence existed, tenant B's
`cat ../<A>/derived/secret.txt` got `TENANT-A-PRIVATE`. So `toolchain_roots` is the shared
half, and having `fence_for` call `readable_roots` -- tidier, three lines shorter -- would
reopen that hole. Without it the Linux side granted nothing for the venv `shell_env` puts
first on `PATH`, and an allow-list skips an ungranted entry rather than refusing it: the
shell ran `/usr/local/bin/python3`, without the agent's libraries.
`test_every_directory_on_the_agent_s_path_is_reachable` states the property, so a path
added later by another route is caught. *(2026-09-04.)*

**A definition is not the agent's to edit.** Every directory in `catalogue_roots` is
denied to the confined shell, not only `skills/`. `tools/` sat in the writable workspace,
and `LocalToolRepository` *executes* its modules each time a `Kingfisher` is constructed:
measured under the profile a deployment builds, a write to `skills/` was denied, one to
`tools/` succeeded, and a fresh repository ran the module-level code of the file. The
other kinds are denied one step along: an agent editing its `agents/*.yaml` strikes out
the `source_ids:` line saying who may reach it, and `subagents/` and `middlewares/` hold
Python too. *Wiring a store* rests on the same premise, *"a file the agent could edit is
not a boundary"*. Nothing relied on the hole, checked four ways: no caller could add
tools, the file tools' catalogue routes are read-only, the prompt never mentions
`tools/`, and `guides/tools.md` addresses a person authoring before a run. **Writes, not
reads**, since reading a skill and running its scripts is ordinary; the read control is
parametrised beside the write test so denying the directory outright fails it. **An
absent root is still named**, since `kingfisher seed` can run between two backend builds.
`test_every_definition_root_is_protected` walks `catalogue_roots`, so a new kind is
covered the day it exists, which is what made *Middleware is a definition kind*
buildable. *(2026-09-07.)*

**Reversed: `models.yaml` and `source_ids.yaml` are protected too.** They were left out
as read only at construction, but so are the definitions, and a shell editing one chose
what the next start would do; `source_ids.yaml` has since gone. The
files a deployment writes, the keys file with them, are denied by exact `path`, being
beside folders that stay writable, at the place the configuration reads them from, so a
relocated file is covered and a missing one cannot be created. macOS only: the Linux
fences grant nothing outside the session. *(2026-09-17.)*

**The profile was not the agent's to edit either, and was.** It sat in `.kingfisher`
inside the writable workspace, and `sandbox-exec -f` re-reads it for every command, so
two commands sufficed: write `(allow default)` over it, run under it. Measured: the
second read the home and created `skills/PWNED.md`. `profile` now requires the path it is
written to and denies writes to it by `path` -- required, because a caller who forgets it
gets no boundary -- which covers overwrite, append, unlink and rename-over. It is replaced
rather than truncated, so no turn binds to half a profile, and `.kingfisher` is protected
whole.

**A session's `.harness` is denied to the shell too, by a pattern** --
`(deny file-write* (regex #"^…/sessions/[^/]+/\.harness…"))` -- because a profile naming
the sessions that existed when written would be rewritten as sessions arrive, and
concurrent turns would race on the file each is bound by. bubblewrap binds it read-only
over the session it mounted. *(2026-09-08.)*

**The profile is named for its rules, not fixed at `shell.sb`:** `.kingfisher/shell.<digest>.sb`,
the digest over every rule but the one naming the file. Processes serving one session
each may share a workspace, and two configured differently would rewrite one fixed file,
every turn bound by whichever wrote last. `Confinement.profile` carries the path, since
nothing else can spell it. A stale profile is a few hundred bytes left. *(2026-10-13.)*

**Measured and closed: a pattern held `.harness` by where it sat, and the path could
move.** Measured with a real `sandbox-exec` through the agent's backend, renaming
`sessions/` aside, or carrying one session's folder out of it, rewrote a pinned agent and
put it back. `_sessions_denial` denies writes to the nodes `sessions/` and each
`sessions/<id>`, `$` ending the pattern so a session's own folders stay writable --
measured, it still makes, renames and removes them. A hard or soft link from a writable
folder was measured closed to the shell the same day, pinned by
`test_a_link_from_a_writable_folder_does_not_reach_the_harness`, so no rule names
`file-link`. `doctor` stays `ok`; that a location-based deny is only as good as the paths
it enumerates lives here, not in a check crying wolf every run. bubblewrap's read-only
mount cannot be renamed away, and Landlock never grants `sessions/`. *(2026-10-12.)*

**Corrected: the file tools followed the link the shell could not.** They run in this
process, outside every fence, and the deny rules judge the path typed; deepagents resolves
a link and checks only that its target stays in the session, which `.harness` does.
Measured: `edit("/scratchpad/link")` rewrote the pinned agent, and the same through a link
to a saved result forged it. The session root's backend, `UnlinkedBackend`, now refuses a
path whose resolved location is not its spelling, and `ls`, `glob` and grep's own walk skip
a link rather than name or read through one -- refused, not resolved and judged again,
which would be a second copy of the rules. Routes need only the half upstream has: every
rule on a route covers the whole of it, so a link inside one is followed, and upstream
refuses a link out of its root -- with a `ValueError`, which `read`, `write`, `edit`,
`delete` and `ls` let escape, so a link a model left from `/memory` to its scratchpad
notes ended the turn. Every route is a `RootedBackend`, which answers it as the
operation's error; not `UnlinkedBackend`, which would refuse a deployment's skills folder
its symlinks. A check, not a lock: a command run beside a file-tool call could race it.

**A session folder that is a link is refused at open, not replaced.** `rm -rf memory &&
ln -s <anywhere> memory` rooted the next turn's `/memory/` route wherever it pointed, and
the scaffold wrote `AGENTS.md` there. `refuse_linked_folders` runs before anything is made
or written, and again in `backend_at`; what the link points at may be someone's data, so
nothing deletes it. The macOS profile also denies the `memory` node, as it does the
scratchpad's. Linux was not measured: by the policy below Landlock grants no write to the
session folder, which removing `memory` needs, and bubblewrap binds it read-only; the
refusal at open covers either. *(2026-10-20.)* Every kept-records folder is checked too,
made or not (`Layout.unlinked_dirs`): #1036 mounted `scratchpad/blobs`, which nothing
makes, and a link the shell left there rooted the next turn's route on the host, where
`read_file` read the operator's credentials. Within the turn the link was made in, the
route was rooted before it and upstream refuses the path out. *(2026-10-21.)*
*A link, a folder or anything but a regular file at `memory/AGENTS.md` is left, not
refused: the scaffold writes only a missing file or an empty regular one, never through a
link, where it had made a file outside the workspace and in `.harness` from kingfisher's
own process. A file roots nothing, unlike a folder -- the route answers the path out with
`invalid_path` -- so refusing would stop a session that, with memory off, nothing reads the
file in. With memory on, deepagents fails each turn naming it (`Failed to download
/memory/AGENTS.md: is_directory`). (2026-10-23.)*

**Landlock cannot take back what it has granted, and the Linux job is what
established that.** The first policy granted the session writable and its `.harness`
readable, reading the kernel as taking the most nested rule. A Landlock rule only grants,
and a write walks up until one answers, so on the first run of
`tests/linux/test_fence_escapes.py` the shell overwrote the agent its session was pinned
to. `policy_for` grants the session's folders one at a time, never the session; `inputs`
is left out. The price is that the shell cannot write into the directory it starts in,
which every fence now pays (*A save outside every folder of the session is refused*); the
alternative left the pinned agent, the conversation, the turn lock and the run log
writable by the shell. *(2026-09-08.)*

**The two Linux fences share one front door.** They differ in the middle -- Landlock
confines between `fork` and `exec`, bubblewrap prepends to the argv -- and `sandbox/linux.py`
holds the rest: `present`, `outcome` and `MAX_OUTPUT_BYTES`. Each keeps its own path list,
since bubblewrap binds no `/proc` and builds its own `/dev`, and one shared list is how a
mechanism gains a path the other meant to deny. The duplication hid that `test_fence.py`
exercised the Landlock runner on any host while `test_bubblewrap.py` barely touched its
runner.

**The fence's own claims were the part untested.** Mutating what `argv_for` builds, on
2026-10-01: binding the whole host **writable** left all 2,293 tests green, as did
deleting the `.harness` bind or moving it above the session's. The rules listed what must
*not* be bound, where the claim is what may be, and the fixture made no `.harness`, so
`present` dropped that bind from every assertion. They check the whole set now, as
`test_the_shell_may_write_exactly_these_places_in_a_session` does for Landlock, on a
fixture from `ensure_session_layout`. It mattered: `FENCES_HARNESS` is what `doctor`'s
`session files` check reads to call bubblewrap `ok`, and bubblewrap's escape tests run on
no CI job, the Linux image refusing the user namespace, so
`tests/linux/test_a_fence_was_exercised.py` vouches for *a* fence and not this one. Six
mutations fail a named test now, one being the runner inheriting `os.environ`, whose first
rule passed an explicit `env` and so could never reach the fallback. *(2026-10-05, from an
architecture review.)*

**A mechanism is named, not spelled out.** `LANDLOCK`, `BUBBLEWRAP` and `SANDBOX_EXEC` are
one vocabulary and `MODES` another, overlapping on one word: a mode is what a deployment
asks for, a mechanism what ended up confining, and `auto` is never one. A spelling
compared in several places reads a renamed mechanism as *not a fence* -- an unfenced
shell beside a `Confinement` reporting one. `LINUX_FENCES` is the pair `fence_for` builds
a runner for. *(2026-09-20.)*

**A runner that says nothing keeps the fence.** `local` defaults to `True` on
`CommandRunner`, the safe direction, and is read twice: whether to wrap, and what the
`Confinement` claims. Flipping the second left all 2,109 tests passing, and with it a
local runner declaring nothing ran unsandboxed under
`Confinement(wrap=_unwrapped, elsewhere=True)`, reported as somebody else's boundary. The
test named for it replaced the confinement after building it;
`test_a_runner_that_says_nothing_is_confined_here` asserts on `elsewhere`, since
Landlock's wrap is the identity by design. Both read `runner.local` plainly: a runner
subclasses `CommandRunner`, so there is no runner without one, and the `getattr` default
that once stood in for it went with the hooks becoming base classes. *(2026-09-25, from an
architecture review; 2026-10-27.)*

**Sessions reaching each other is reported, not refused.** The macOS profile gives the
whole workspace back, so one session's shell can read and change every other's files:
measured on 2026-10-11, a second session's shell read the first's `outputs/` and wrote
into it. Narrowing it means a profile per session, which one text per workspace was built
to avoid. Where no fence starts -- most servers on a kernel before 6.12 without a working
bubblewrap, Docker Desktop, `external` -- nothing keeps sessions apart either. **Refusing
a turn there was weighed and not taken:** kingfisher is mostly run as a package, and a
stop most ordinary servers would hit is friction for nearly every deployment to protect
one case, several people in a workspace, that a warning can name. So `doctor`'s
`sessions apart` names it, quiet under a Linux fence and for backends it cannot see
into, and so does the warning about an unconfined shell. People sharing a Mac get a
workspace each; `compose.yaml` stays `external`, one person per container. The prompt
does not tell the agent other sessions are unreachable. *(2026-10-11.)*

**The profile's rules follow one link on `sessions`, and the two halves of that move
together.** The rules resolved the workspace and not a `sessions` symlinked under it, and
the profile matches real paths, so moving sessions to another volume, as `ports.md`
recommends, put every session outside every rule: measured, every command failed at
`cd`, naming no fence. A symlinked *workspace* is the control, and worked. Every rule
naming the root asks `fenced_sessions`, because the half-fix is worse: allows resolved and
denies not left `inputs` and `.harness` writable, exit 0. The driven rule asserts both at
once. **One link deep is as far as a static profile reaches**: a session that is itself a
link is unusable, the safe direction, and `doctor`'s `session paths` row warns of it;
quiet under a Linux fence, built from the opened session directory, and for backends it
cannot see into. *(2026-10-15, from an
architecture review.)*

**A `"` in the workspace path cost the deployment, and what a profile's regex literal
accepts is a small dialect.** `_sb` escapes quotes in string literals, but the `regex`
rules took `re.escape` alone, and a quote is legal in a macOS directory name: with a
workspace `my "work" stuff` every command exited 65 with `sandbox-exec: unbound variable:
work"`. **The obvious fix is wrong.** `#"..."` is raw, so doubling backslashes broke every
path `re.escape` touches, `pytest-of-...` among them, and `\"` ends the literal like a bare
quote. Measured spelling by spelling, since none is documented: `.`, `[[:punct:]]` and
`[^/]` match a quote, while `\x22`, `\042`, `"` and `.{1}` parse and match nothing.
`[^/]` stands in, not `.`, which crosses a separator; it can only deny more. A text rule
decodes each literal as sbpl does, on every platform, and a driven one hands the file to
sandbox-exec, because a pattern Python compiles is not one that engine compiles.
*(2026-10-15, from an architecture review.)*

**Landlock, chosen against two measured alternatives.** bubblewrap works only with
`--security-opt seccomp=unconfined`, disabling the syscall filter in a box shared by
tenants. Per-session Unix users through `setpriv` deny by ownership: every file, forever,
the agent's own included. Landlock denies by default, needs no privileges or relaxed
seccomp, and cost 0.2ms -> 0.8ms a command under Docker's default profile. The policy is
generated, because the first hand-written one failed open: it granted `/tmp` writable with
the workspace under `/tmp`, and every read succeeded, so it looked as if it worked.
`Sandbox` has forty fields. *(Recorded in the code until 2026-10-17.)*

**The macOS profile denies writes from `/` down, and headless Chrome pays for it.**
Under the profile Chrome fails in 0.4s with `Failed to create a ProcessSingleton for your
profile directory`, where unsandboxed it renders a PDF in 2.0s; the write rule is the
whole cause, and no flag avoids it, since Chrome reaches `/private/var/folders/<user>`
whatever `--user-data-dir` says. Allowing writes to the parent of
`tempfile.gettempdir()` was verified to fix it with `.env`, the home and the repository
still refused. Not allowed: nothing shipped needs a browser, and the model asked to stay in
the workspace wrote `/tmp/preview.pdf` and twice tried `pip install`. *(Recorded in the
code until 2026-10-17.)*

**What a command starts dies with it, and kingfisher launches every command to make that
so.** Every path killed only the shell. deepagents' `execute` gave the shell a session of
its own and then killed the one process; both Linux runners ran `subprocess.run`. So a
`sleep 30 &` outlived a timeout, and anything put in the background outlived its command,
writing into the session after the turn had let go of it -- which `claim_stale_after`
counts on nothing doing. `process.run_command` now launches the unfenced, `sandbox-exec`,
Landlock and bubblewrap shells alike, in a process group of their own, killed when the
shell exits and when time runs out. **At the shell's exit too, not only at a timeout:**
the cost is a server left running for the next command, and a process outliving its
command is the thing the claim cannot bound. **The shell is watched, not collected, until
its group is killed**, through kqueue on macOS and a pidfd on Linux, macOS having no
`os.waitid`: collected first, its id could pass to a stranger the kill would then reach.
**Output is read as it arrives and kept to the cap.** `yes` for three seconds held 2.87 GB
in the process before the old cut, beside every other session's turn. **Upstream's
shaping is copied to the character** -- `[stderr]` on each line, `<no output>`, `Exit
code: N`, its timeout sentence -- and held to upstream itself by
`test_a_finished_command_reads_as_upstream_reads_it`, so macOS turns see what they saw
and Linux ones moved to match. `a_command_leaves_nothing_running` asks it of every runner,
a deployment's included, driven against `sandbox-exec`, the unfenced shell and Landlock --
under Landlock, at first, without testing anything, for the reason the entry on
`/dev/null` below gives.

**Not reached by the group kill: a process that calls `setsid()`**, which leaves the
group. Measured on macOS under the profile, `setsid` from Perl, from Python, and a
fork-setsid-fork all outlived the kill. macOS has nothing to adopt them with, so there
they remain, recorded rather than closed. bubblewrap's process namespace should end them
with its first process; not measured, its namespace being refused on the Linux job.
*(2026-10-20.)*

**Under Landlock a reaper runs every command, and is asked before it is killed.**
Measured on the Linux job on 2026-10-21, with each escape saying it had begun before its
command ended: a fork-setsid-fork outlived the group kill there too. Backgrounded
`setsid` escapes had looked killed, but only by racing the kill to `setsid()`, and the
first runs had looked killed throughout because `/dev/null` was refused, so nothing
started -- a control that is never killed is what told the two apart. `_reaper.py` runs
as `python -I -c`, sets `PR_SET_CHILD_SUBREAPER`, runs the command through `/bin/sh`,
and when the shell ends kills and collects whatever came back to it, pass after pass,
whatever its session. **Asked first, at a timeout:** SIGKILL to the group reached the
reaper too, and what it had adopted went to init -- measured, every escape survived a
timeout until `run_command` sent the leader SIGTERM `REAPER_GRACE_S` before the time was
up, inside it rather than after, so a command still never outlives its timeout. The
cost is an interpreter per command, measured at 11.6ms to 35.6ms for `true`, beside a
model call of seconds. By source, not `-m`, since the fence reads the interpreter and not
necessarily kingfisher's own files; where it cannot adopt it hands the command to the
shell, so the macOS tests driving the runner see what they saw. Not given to the
unfenced shell, which is no boundary, nor to bubblewrap. *(2026-10-21.)*

**Landlock refused `/dev/null`, and so every `2>/dev/null` a model typed.** The policy
reads `/dev` and writes only the session's folders, so a redirection to it failed before
the command ran: `cannot create /dev/null: Permission denied`, measured on the Linux job
on 2026-10-21, while macOS and bubblewrap, which builds a `/dev` of its own, took it. No
test drove a redirection under Landlock; `test_redirecting_to_dev_null_still_works` is
macOS's. `WRITABLE_DEVICES` grants the device alone, never `/dev`, which holds the host's
disks, and `test_the_rest_of_dev_stays_shut` is the control. It had hidden a second fault:
`a_command_leaves_nothing_running` sent its background job to `/dev/null`, the job never
started under Landlock, and the check passed with nothing to kill. The job now writes
beside its mark and says it began, and a runner refusing its redirection is caught by
`test_a_job_that_never_began_is_not_passed`. *(2026-10-21.)*

**A scratch run's folder is held by descriptor, from the session down.** Kingfisher's own
process writes a run's inputs and reads its outputs, outside every fence, in a folder the
shell can write. Measured under the macOS profile, a folder renamed aside and replaced by
a link had every input written where the link pointed, 200 times in 200, and an output
read from a folder the shell may not read. So the scratchpad is opened from the session
refusing links, the run's folder made and opened relative to it, inputs created
exclusively, outputs opened refusing links and not blocking -- a FIFO opened blocking held
the read past three seconds, and a sync tool's thread cannot be interrupted -- checked on
the open file as regular and under the cap, and the folder removed through the same
descriptor. A swap now costs the outputs and leaves the swapped thing in place, logged.
The command is `cd` into the folder and `env -i` with its own environment, so one line
serves every fence. *(2026-10-20.)*

## Sessions: what persists and where

These began as decisions in *Nothing at rest on this machine* and were built
without the rest of it, which is what that document's N2 asked for -- the parts
that need no memory-backed filesystem, first and separately.

**A session always keeps its conversation; the switch to forget it is gone.**
`KINGFISHER_CONVERSATION_ENABLED=false` made each turn start cold while the session's
files stayed. Nothing recorded a deployment that used it, and each of its branches -- no
saver, no transcript, no record of the inputs -- was one more case for every change to
sessions to carry. A request that must not see another's names a session of its own, or
deletes it after the turn with `delete_session=True`: the forgetting the switch gave,
from parts that already exist. **Ignored when set, with nothing said**, unlike the
settings `REMOVED_SETTINGS` refuses and `doctor` reports, and its older name
`KINGFISHER_CONVERSATION` left `RETIRED` with it: no trace in the code over a warning, on
the maintainer's call. The cost falls on a deployment that set it to `false` and names no session,
whose requests now share `default`'s conversation with nothing at startup to say so;
`docs/upgrading.md` is the only place that does. `build_agent` still refuses a gate
where it is handed no checkpointer, which a caller of its own can do. *(2026-11-03.)*

**`/runs` and `.tmp` became one `/scratch`, and a turn stopped being a place.**
A session held two scratch directories with one purpose: `.tmp`, the shell's `TMPDIR`,
which the agent was never told about, and `runs/<turn>`, named in every task message.
Neither was returned to a caller, and a turn's directory was never swept, so it stayed
for the life of the session, counted against its quota. The folders were also the turn
counter, so a session restored on another host, where nothing restores `runs/`, began
again at `t001`. Nobody compares two turn ids -- one reaches a printed line, the run log
and `RunResult` -- so `allocate_turn` generates one now, and a caller's own still wins.
It buys no de-duplication on a retry, which the id never gave.

**A session refuses a turn id it already holds** *(2026-11-04)*. "Nobody compares two
turn ids" had stopped being true: the ledger names a turn only by its id -- a row by the
turn that recorded it, an expiry by the turn that removed the file -- so two turns under
one id could not be told apart, and rows a cut turn left open were closed by whichever
later turn reused its id. Rewind names a turn by its id and records each turn's parent
by it. A caller's id still wins, but one the session holds is refused with `TurnIdError` under the claim, before
inputs are placed or a pause is cleared; a made id that repeats one is drawn again,
since eight hex digits repeat over enough turns. Refused rather than renamed: a caller
passes its own id to tie the run to its request, and a renamed turn would cut that tie
without a word. Still no de-duplication: a retry under the same id is refused, not
answered with the first run's result. The refusal carries that turn as `turns` lists it,
`TurnIdError.turn` *(2026-11-10)*, its answer and why it stopped among the rest, so the
caller may answer the retry with what the turn said; kingfisher runs nothing either way.
It is `None` where only the ledger names the turn: one that died before its log line.
The ids held are the ones the ledger names, and
for a graph a deployment supplies, which keeps no ledger, the ones its turn log opens:
unchecked, a second turn under one id was logged as its own parent, and `turns` and
`rewind` walked that loop forever. A graph built here reads only the ledger, which is
written before the log and so names every turn the log does -- while no write can cut
it. Rewritten whole each turn, a write that stopped partway kept the ledger's front and
lost older turns' rows with the newest: three turns, the ledger cut to its first third,
and `req-2` was taken again. So each such file is now kept twice, below. Reading the log
too would cover only the ids, and every other file written whole each turn would still be
cut. A session logged before
the check keeps its loop: the walk back stops where it comes round, so `turns` still
lists it, and a rewind to a turn behind the loop is refused, since a log naming two
turns by one id cannot say which conversation either ended on.

**Each file kept about a session is kept twice** *(2026-11-06)*: `ledger.jsonl` beside
`ledger.jsonl.2`, and so for every file under `.harness` but the copies, each ending in a
line with its SHA-256. A save writes one copy whole before it touches the other; a read
takes the first if its line matches, else the second, else the first as a version before
this wrote it, since a save that stopped in the first left the second whole. Built
from `upload_files` and `download_files` alone, because a backend may empty a file before
filling it, and a deployment's is asked for nothing more: writing beside a file and
renaming it over needs a rename, which deepagents' backends do not have, and held on
kingfisher's own backend alone. Writing the copies by turns, the newer told by a save
number, was set aside: every read fetched both, and the older kept what the newer had
replaced. The copies under `files/` are kept once, since a rewind puts them back byte for
byte. The files are named `.jsonl`, `inputs.jsonl` rather than `inputs.json`: that last
line makes each one two JSON values on two lines, which a JSON reader refuses and a JSON
lines reader takes. **The cost, taken:** those files take twice the disk, and a save two uploads.

**A save writes last the copy a read is answered from** *(2026-11-06)*. Writing the second
copy first every time, a save after one that stopped in the first copy began by
overwriting the only whole one, and stopped there too it left neither: driven through the
real backend, the read handed back the cut first copy, its seal half written. So
`HarnessFiles` remembers which copy its last read of each file was answered from, a save
writes the other copy first, and a save of a file the same object has not read reads it
before writing. Measured over an ordinary turn, the reads are the same eleven either way,
since every save in a turn follows a read by the same object. **Kept rather than deleted
once a save finishes:** the second copy is a full twin, and is also what a read falls back
on where the first is damaged by anything but a save; deleting it would cost a call a file
a save and save no upload. **Left:** a file's first save stopping between its two uploads
leaves no first copy, and a read answers that there is none rather than look for a second,
which would cost a read for every file a turn finds absent.

**A request's files go to `/inputs` with the session's.** Once a turn had nowhere of its
own, a per-turn field and a per-session one were two fields for one operation, and they
merged. Two turns sending one name no longer keep both: the second replaces it, visibly,
through `place_inputs`, which re-hardens the directory and reports what it replaced --
the cost of the merge, stated rather than discovered. The per-turn `--input` went here;
the flag and `Request.inputs` came back with the per-session meaning (see "The names a
caller writes follow the folder" below).

**The agent is told which inputs were added, replaced or removed since its last turn,
however they arrived.** A turn's message named only the files its own request placed,
replacements among them, as "New files"; a file a caller wrote into the session itself --
through `files()`, or into storage its backend keeps elsewhere -- was never named, while
the agent's earlier read of it stayed whole in the conversation. Measured on MiniMax-M3
with `general`, ten two-turn sessions, the second replacing `sales.csv` and asking what
the change answered: 4 of 10 answered from the old copy without looking again, one
saying "Same file as before". With the file replaced directly between the turns, 0 of 10
did with `Replaced in /inputs/: sales.csv.`, and 0 of 10 with a sentence after it
saying an earlier read was out of date, so the names alone are said. *(2026-11-01, from
a grilled plan.)*

**Kept in the session, compared at the next turn.** Kingfisher keeps nothing between
turns, so each turn that asks something lists `/inputs` once its request's files are
placed, compares that with `/.harness/inputs.jsonl`, and leaves its own listing there.
Written with the turn log, by a turn whose message reached the model: kept by a turn
that failed first, a change would be named on no turn. A resume adds no message and keeps
nothing. A first turn names everything there as new; a session from before the record
names what its request placed until a turn keeps one; and without a conversation no
earlier read is replayed to go stale, so only the request's files are named.

**A file is told apart by its listing, never its contents.** A `checksum` the backend's
listing adds first, any text that changes with the contents such as an ETag, since a
file resent unchanged has a new time; then `size` and `modified_at`; with neither, only a
file the request itself wrote over counts as replaced. **Rejected: reading each input to
checksum it.** deepagents' `download_files` hands a file back only whole, so every turn
would hold the largest input in memory, per session, after downloading it from a remote
backend. **Rejected: checksumming in the session's shell.** Not every session has one,
kingfisher runs no command of its own there, and where `/inputs` sits differs by
backend.

**Not taken: swapping the earlier read for a handle.** It removes the old text, but
re-caches the conversation from that message on, misses what a command printed of the
old file and the agent's own answer, and the line alone reached 0 of 10. **Not covered:**
a file the shell changes outside `/inputs`, of which no listing is kept, and a result
from an outside source, whose freshness nothing supplies (*What was left open,
decided*).

**The three lifetimes are told apart by destination**: `/inputs` is the caller's and
read-only, `/scratchpad` is the agent's and returned to nobody, `/outputs` and `/memory`
are what the caller gets back. The dot came off `.tmp` because its only reason was that
the agent never named it, and `SESSION_DIRS` is "the names the agent addresses". Told
only the virtual form of a path, the agent passed it to `execute` 4 times in 10, each
failing and costing about three times the whole task; so a folder and its route
correspond as every route does -- the route's name under the session root -- and folders
are renamed rather than given prettier virtual names. *(2026-09-21.)*

**A session keeps a copy of each version of a file a turn left in `/outputs` and
`/memory`.** Putting a session back where any earlier turn left it, the rewind the owner
asked for, needs the files as each turn left them, and nothing held them: each turn
overwrote the last. At a turn's end, after the memory writer and the store, both folders
are listed with the marks `inputs.jsonl` uses, compared with `.harness/artifacts.jsonl`, and
each new or changed file is copied to `.harness/files/<turn>/<path in the session>`. A
line a turn in `.harness/files.jsonl` says what it kept, with each mark and size, what it
could not and why, and what went. Every turn writes one, so a turn with no line is one
whose files are unknown, never one that changed nothing; a listing cut short writes none,
since every file it missed would read as removed. A file whose listing carries no mark is
copied every turn, as nothing tells it unchanged. A turn id becomes its folder only when
it is one lower-case segment, else a digest of it: a caller names its own turns, and `T1`
beside `t1` would share a folder on macOS.

**"A second store to write and sweep" no longer decides it.** That was the cost against a
snapshot kept only so clearing's handle for an edited file could point at it (*The scope
is what was resent*). Rewinding needs the versions whatever a handle says, and the cost
was measured on 2026-11-04 through a real `LocalSessions` backend, on an M4 Pro with APFS:
a clone took 3-4 ms at 1 GB and at 3 GB and no disk until one side changed; a plain copy
0.2-0.4 s a gigabyte; reading a file whole and writing it back 1.2-1.35 s at 3 GB, holding
3.4 GB; listing 1,000 files about 135 ms. The sweep is the history budget, below. The tail
past a turn's stop, measured at under a second (*The tail past the stop needs no term of
its own*), now includes the listing and the copies, which is what the lock rule is for.

**Not on the ledger's closing line, where the plan put it.** The closing line is the first
thing a turn's ending writes, ahead of the turn log and the pause so that a result in
either already has its row, and the memory writer rewrites the memory file after both.
Carrying the files there would write the ledger twice a turn. A line of its own, keyed by
its turn, is found from whatever branch the turn ends up on, so abandoning a branch moves
nothing.

**A copy is made on disk where the backend names both ends here, else by the backend's own
`copy`, else read and written whole.** On disk it is a clone first -- `fclonefileat` on
macOS, the `FICLONE` ioctl on Linux -- and a plain copy on any refusal, which ext4 and
tmpfs give; the plain copy reports a real failure. The source is opened refusing a link,
and refused where its path runs through one, because the copy is read outside every fence
and a rewind hands it back to the agent. The backend's `copy` is read on the backend alone,
since a composite may route the two paths to different backends; reading whole holds the
file in memory, which is what a remote backend's `copy` avoids. A failed copy is recorded
with its reason and left unmarked in `artifacts.jsonl`, so the next turn copies the version
if it is still there.

**Read whole, a file the listing gives no mark is told unchanged by its contents**
*(2026-11-06)*. On a backend listing names alone, as deepagents' sandboxes do, nothing
told a file unchanged, so each was downloaded and uploaded again at every turn: a 1 MB
report untouched after the first turn cost 1 MB each way a turn, and a copy a turn in the
history. Downloaded for the copy anyway, its SHA-256 becomes its mark in `artifacts.jsonl`,
and contents with the last turn's mark are not uploaded. That halves what an unchanged
file moves and stops the history growing; only a listing with a mark moves nothing. The
backend's own `copy` never hands kingfisher the bytes, so it still copies every turn. A
file the listing marks keeps the listing's mark, since the two would never match.

**A deepagents sandbox may list a checksum worked out where the file is** *(2026-11-07)*.
`GlobWithChecksums`, put before a sandbox's own class, runs one more command after
deepagents' listing that hashes each file it named, so an unchanged file is told unchanged
with nothing downloaded and even a backend's own `copy` stops copying it. **A checksum, not
size and time**, which cost nothing to work out and miss a file rewritten to the same
length with its old time put back, as `cp -p`, `rsync -a` and `tar` leave one: that turn
keeps no copy, and a rewind to it quietly puts back the version before. A file the command
does not answer -- no `python3`, a command that fails, raises or is cut short, a file gone
or swapped for a pipe since the listing -- is listed by name, as deepagents lists it, so
the worst it costs is the read-back it would have had. **Only under the folders kingfisher
lists**: the agent's own glob tool calls the same method, and deepagents gives it ten
seconds. Opt-in, since it reads every file in those folders at every turn. **Not taken:
Claude Code's way**, a record of the files its own edit tools wrote, which misses whatever
the shell writes.

**A turn past its deadline when its copies begin makes none.** The claim expires at the
deadline plus the longest superstep bound and the memory writer's (*The grace period has
to cover a shell command*), so until the deadline at least that bound is left -- 120 s at
the least, since `ModelProfile.timeout_s` is in the `max` -- against about a second and a
half for a 3 GB plain copy. Past it, a turn stopped by the deadline may have nothing left.
Judged by the clock rather than `stop_reason`, so a turn that failed in a superstep
straddling the deadline is covered too, and judged once, before the first copy. What it
skipped is recorded as not kept and copied by the next turn. **Not built: a throughput
estimate.** Nothing on this host needs one. A remote backend's rate is unknown, and its
whole-file route is the one copy that could outlast even a full superstep bound; a
deployment meeting that is the case that makes the estimate worth building.

**The history has its own budget, and the session cap stops counting it.**
`KINGFISHER_REWIND_MAX_BYTES`, read into `Config.rewind_max_bytes`, unset keeping every
copy, as the session cap is unset. Over it, copies go by the newest turn each can still
restore, oldest first: a copy restores its turn and each after it until the file next
changes or goes, and the version there now goes last. **Not by age**, under which notes
written once in the first turn go first, though every rewind needs them. A drop marks the
line that made the copy with `dropped_in`, as an expired ledger row gains `expired_in`,
and is written before the copy is removed, so the history never promises a copy that is
gone; a file larger than the whole budget is never copied at all. A clone counts at its
full size: it overcounts on a disk that clones, which keeps a session under its budget.
`KINGFISHER_SESSION_MAX_BYTES` subtracts the sizes the
history records, and only once the backend's count is over the cap, so a session under it
reads nothing more; the port's `size` is left alone, and `Session.size()` still answers
what the backend holds. **The cost, taken:** with the history unbounded by default, the
session cap no longer bounds a session's disk.

**A budget of 0 copies nothing the agent makes** *(2026-11-06)*. Asked for by a
deployment that never rewinds: on its sandbox, which lists names alone, 0 still read back
and wrote every file in `/outputs` at every turn, deleting each copy as it was made. A
turn at 0 lists neither folder and copies only the memory file, read whole, and its line
says `unlisted`; the copies kept before 0 are dropped at its first turn, as a lower budget
drops what no longer fits. A rewind takes "back to the state that turn left" as far as
anything records it: the conversation, the memory file and the two notes come back, and
the other files are left as they are, since a guess could lose them, with
`Rewound.not_restored` and the next turn's message naming the folder rather than each of
its files. **Not chosen:** keeping the line of what changed without copies, under which a
rewind deletes files a later turn made, which no branch can then bring back, and leaves
edited ones at their later version: a state no turn had. A turn at 0 forgets the other
files' marks, so the first turn after copies resume copies every file, and a rewind
reaches it whole.

**A deployment that never rewinds may switch the history off** *(2026-11-10)*. Asked for
by one: at a budget of 0 a turn's end still read the history, the last listing, the
memory file and both notes, and wrote the history back whole, twice, a line longer every
turn. Measured over 300 turns on this host, about 2 ms a turn, but the 300th wrote 124 KB
and the 300 wrote 18.6 MB, and it is seven round trips a turn on remote storage.
`KINGFISHER_REWIND_ENABLED=false` skips all of it and refuses every rewind. **A switch
beside 0, not 0 made to mean it**: at 0 a rewind still takes back the conversation, the
memory file and both notes, which is what regeneration needs. **Every rewind refused, the
conversation's alone too**: no turn kept the memory file or what the agent heard of its
inputs, so it would leave a later turn's beside an earlier conversation. **Copies kept
before are left** until the session is deleted: finding them would cost a read at every
turn, for something met once a session, and `forget` still reaches them.

**The memory file is outside every budget** *(2026-11-06)*. It shared the budget with
`/outputs`, so a budget smaller than it never copied it, and a full one dropped its old
versions to make room for a report: a rewind then brought back the conversation without
what the agent knew then, and a budget of 1 byte kept less than one of 0 would. It is a
few kilobytes, so every version is kept and none is dropped for space;
`KINGFISHER_SESSION_MAX_BYTES` still counts them. It is told unchanged by its contents
rather than the listing's mark: on a backend whose listing gives none, as deepagents'
sandboxes give none, it was copied again every turn, and the turn reads it whole into
the prompt regardless. A `MemoryStore` still keeps it out.

**A copy nothing can size is not made under a budget** *(2026-11-06)*. A backend's own
`copy` answers no size, so on a backend listing none its copies counted as nothing, and a
budget of 100 bytes kept 3 MB of them after three turns: it bounded nothing. With a
budget set, such a file is refused before the copy is asked for, and its line says why.
`copy` was not made to answer a size: whoever can change it can make the listing give
one, which is also what stops every file being copied every turn.

**A memory file a `MemoryStore` keyed is not copied, and `forget` reaches every copy.**
Keyed, the file is the user's memory, loaded over it at every turn's start, so a copy
could restore nothing, and it would hold the user's entries where the store's own
forgetting never reaches. `Session.forget` takes the entry out of each copy before the
file itself, so a forget that fails part way can be asked again, by its id and by its
text, numbering nothing: numbered now, a copy's entries would take ids the caller was
never shown, and an id the file once gave another entry takes that one out of an old copy
too: history lost, never a leak. **What still reads the copies:** the shell, as it reads the turn log. `.harness` is
fenced against the shell's writes and against both of the file tools', which is what
keeps a copy as the turn left it. *(2026-11-04.)*

**`forget` reaches the copies no line names, and what the writer has not read**
*(2026-11-06)*. A turn whose history save failed, on a full disk say, kept its copies with
no line to name them: counted by no limit, read by no rewind, and missed by `forget`,
which found copies through the history -- a forgotten entry stayed in `files/t1/`, where
the shell can read it. So a turn whose save fails deletes its own folder before the error
goes on, a folder being one turn's alone since an id is never taken twice; and `forget`,
under the session's claim, lists `.harness/files/` and deletes any folder no line names,
which only a process killed while copying leaves. **Not a listing every turn:** about
0.04 ms a folder here and a call a turn on remote storage, for something this rare, so
such a folder waits for the next `forget` or the session's removal. `forget` also cleans a
copy its line lists as not kept, since one that fails partway stays where it was being
written. And it clears what was said since the writer last ran, in `memory_writer.jsonl`
and in each turn's copy of it, keeping the count of turns: left, the writer's next run was
shown the line the entry came from. **Every line, not those naming the entry**, which
need share no word with what was said; telling the writer what was forgotten instead
would keep the very text the caller asked to be rid of. The cost is that facts said in
those few turns are not learned unless said again.

**`execute`'s own description states the shell's path rule, and a miss is answered
with it.** deepagents' description says "Use absolute paths", and the only absolute paths
a model knows are the file tools', which the shell reads from the host's root. `system.md`
says otherwise, but a subagent never sees its shell section, while the description
reaches every graph holding the shell. So `BuiltinToolsMiddleware`, in
`standing_middleware`, replaces that line with the rule -- appending it where deepagents
has reworded the line, which
`test_every_graph_holding_the_shell_is_told_its_paths_rather_than_absolute_ones` then
fails on -- and appends a correction to an `execute` error naming a session folder spelt
the file tools' way. A correction rather than a rewrite of the command, because the miss
the agent made despite `system.md` was a path inside a script the command ran, which no
rewrite sees. Not `system.md`'s table copied into every subagent's prompt: it would
contradict the description beside it, and cost every subagent the tokens. The
description also says `timeout` is in seconds, and its longest: over 71 trial turns
models passed milliseconds, 5,000 to 40,000, each refused as past deepagents' hour.
*(2026-10-17.)*

Measured over ten real turns each way, half with the agent running its own script and
half asking `reviewer` to work in the shell: turns with a miss did not fall (3 before, 4
after, noise at this size), but what followed one did. Before, two of the three that
missed missed again; after, each of the four was right on its next call. Host-absolute
spellings went from 7 in 29 shell calls to 2 in 27. *(2026-10-13.)*

**Still rare, and still not worth rewriting the command.** Over 21 real turns of two
data tasks, 8 of 109 shell commands named a session folder the file tools' way, all 8
answered with the correction. The one turn they cost anything ran out of its
deployment's cap of 20 tool calls with 3 spent here, and the cap is what lost its output.
So the command is not rewritten, and the folders get no environment variables, which the
model would still have to choose to use. Reopen it on turns that keep missing after the
correction. *(2026-10-17.)*

**`read_file` reads 1,000 lines unless told otherwise, and says to read a file whole.**
deepagents defaults to 100 lines and tells the model to page "instead of reading them
whole". Over 71 trial turns `read_file` was a third of every call, 87% of reads named a
limit, mostly 100, copying the description, and the turns that ran out of their 50 calls
spent 121 calls reading. So `BuiltinToolsMiddleware` hands each graph's model a
`read_file` saying 1,000, and fills in 1,000 where a call names no limit; a limit the
model names is a slice it wanted. 1,000 lines of ordinary width stays under deepagents'
cut of a read at 80,000 characters. deepagents is not patched, for this or anything: its
tools are changed from outside, each with a test that fails when an upgrade moves what it
changes. *(2026-10-17, from the trial transcripts.)*

**`grep` searches each string of `a|b`, and says so.** deepagents' `grep` is literal,
and its description gives `foo|bar` as what not to write. Over 71 trial turns, 97
searches written as regex found nothing, 63 of them alternations, and 85% were followed
by another search. `BuiltinToolsMiddleware` runs non-empty strings joined by `|` as one
literal search each, answers once with each string's matches under a line naming it, and
tells the model that is what `|` does. A pattern with an empty part, such as a table cell
`| a |`, is searched as written, since an empty string matches everything. Escapes and
anchors are left alone: deepagents already points at `rg` in the shell, and unescaping
would guess at what was meant. *(2026-10-17, from the trial transcripts.)*

**`execute` is not called a sandbox, nor told which backends implement it.** deepagents
opens `execute`'s description with "Executes a shell command in an isolated sandbox" and
ends it on "Only available on backends implementing SandboxBackendProtocol; otherwise it
returns an error." The first is false of kingfisher's own shell, which runs on the host,
fenced where a fence is wired and unconfined where none is, beside a shell section saying
so; the second is a note to whoever wires a backend, which a model holding the tool can do
nothing with. Both go from every graph and for every shell, since the description without
them is true of all of them, and a shell that is a sandbox says so in its own line.
Removed, not reworded, from outside like the rest:
`test_no_shell_is_called_a_sandbox_or_said_to_need_a_protocol` asks for the word as well as
the lines, so a rewording upstream fails rather than passes. The rest of the description is
deepagents' manual for the tool and stays theirs. Measured on MiniMax-M3, three smoke turns
each way: all six passed. One command after it named `/inputs/` the file tools' way and
was right on the next call, after the correction, which is the miss the 2026-10-17 count
above found in 8 of 109 commands, and nothing the two removed lines spoke of.
*(2026-10-26.)*

**An agent near the end of its budget is told how many model calls it has left, and a
subagent is held to the same budget.** Over 71 trial turns, every turn either finished in
38 calls or fewer or ran to the 50-call limit and stopped mid-work, never told it was
close. `StepBudgetMiddleware` reads langgraph's own step counter and limit, so it follows
`KINGFISHER_RECURSION_LIMIT`, and from 80% of the steps adds a note as the last thing each
model call reads: about how many calls remain, and on the last that it is the last. The
note is never stored: kept, it would be resent stale on every later call. The limit stays
at 150 steps.

Sent last, the note took the conversation's cache breakpoint, which goes on the last
block, so every call past 80% wrote an entry ending in a note no later call sends.
`PromptCachingMiddleware` takes deepagents' caching slot on every graph that has one and,
where a call ends in messages the conversation does not keep -- this note, or a cut answer
asked again -- moves the breakpoint onto the last block it does keep, dropping the
top-level `cache_control`. Moved rather than added: with memory on, Anthropic's four are
spent. A deployment's own middleware in the slot keeps it. Measured on a real build with a
recording `ChatAnthropic`, on the direct API and off it, sync and async: the note's call
carries four breakpoints, the last on the `tool_result` before the note, and a call ending
in what the conversation keeps is sent byte for byte as deepagents' slot sends it.
*(2026-10-21.)*

What a call costs is counted off the agent's compiled graph, not assumed. A call is its
model step and its tools step, and every middleware hook beside the call -- a
`before_model` or `after_model` -- is a node of its own, so a step more. The default stack
has one, `TodoListMiddleware`'s, for three steps a call, which was once taken as fixed; an
approval gate adds `HumanInTheLoopMiddleware`'s, and a deployment's middleware with a
model hook adds its own, so a real downstream stack spent five. Assumed at three, its
agent was warned with the wrong counts, and every subagent was given 50 calls where the
agent had 30. The graph is compiled after its subagents are built, so one `StepBudget` is
shared by the agent and every subagent, measured by each build -- the last is the one
served, not a probe -- and read when a call runs.

A call is counted as left only if its answer finishes. After the call that answers, every
`after_model` hook runs again and every `after_agent` hook once -- deepagents' parent
notifier is one from 0.7.32 -- and a fresh turn's last step to finish is its limit less
one. Counted to the call alone, a turn told it was on its last call, or from 0.7.32 one
told it had one more, answered there and ended `max_steps`, its answer kept and its
ending reported as a turn cut off. So the count reserves that tail, read off the graph
with the rest. *(2026-11-14.)*

A subagent does not run under that limit: deepagents binds 9,999 steps to the graph it
builds, and the turn's limit does not override that. Measured under a 30-step turn, a
subagent saw 9,999 and made 41 calls. So `standing_middleware` holds each subagent to the
agent's budget in model calls, counted off its own conversation: warned from four fifths
of it, and on its last allowed call any tool calls it still asks for are dropped and its
text handed back under a line saying it stopped at its limit. The turn goes on. Enforced
there rather than by binding a limit onto graphs deepagents compiles, which leaves
deepagents' config alone. Its calls are counted in the saved conversation, not the
request, since a summary leaves earlier calls out of the request and the count restarted
at each one: a 10-call subagent summarised partway made 41 calls, never warned or stopped.
After the `read_file` and `grep` changes, no trial turn on a neutral prompt reached the
warning. *(2026-10-17, from the trial transcripts and a scripted turn.)*

**What the agent is told about the shell is said by the shell.** `system.md`,
`capability_skills.md` and `BuiltinToolsMiddleware` told every deployment's agent four
things true only of kingfisher's own shell: it runs on the host in the session root,
`TMPDIR` is the scratchpad, `KINGFISHER_SKILLS` is the catalogue, and every session
folder is reached from the session root -- by dropping the slash then, and from
`$KINGFISHER_SESSION_ROOT` since. A deployment whose shell runs elsewhere reported
it; the prompt was built from `Config` alone, so nothing about the backend could reach it.

`local` cannot choose the wording. Measured on 2026-10-15 with the plainest runner
a deployment writes, through `LocalSessions(runner=...)`: local or not, it started in the
process's directory, with the system's `TMPDIR`, no `KINGFISHER_SKILLS` and no `inputs/`,
because a runner is handed the command and nothing else. `local` says whether the fence
goes in front of the command, not what the shell sees. The only shell kingfisher can vouch
for is the one `backend_at` builds without a runner.

So the shell carries a `ShellPrompt` in three parts -- a section of the agent's prompt, a
paragraph after the skills section, and the line in `execute`'s description -- because
three readers see different ones: one string could not know whether skills are on, and
would never reach a subagent, which is told only the description. Kingfisher's own shell
carries its wording in `shell_here.md` and its siblings; a runner's is handed in beside
the runner; a deployment's sandbox sets the attribute. A shell saying nothing is described
neutrally -- only what holds wherever a shell runs, and deepagents' own `execute` line --
rather than refused: neutral wording misleads nobody, and a refusal would stop a
deployment until it wrote prose. A part left `None` is neutral, and `""` says nothing.
*Since 2026-10-26 the `skills` part goes in every skills index a graph holding the shell
is sent, the agent's skills section having gone, so a subagent holding skills reads it as
well as `execute`'s line.*

**Two sentences the base prompt stated unconditionally, and a blank nobody could
misspell loudly enough.** Each was found by driving rather than reading.

*The inputs folder is not read-only "by the filesystem itself".* That half is a fence, and
`off` and `external` are supported settings: with the sandbox off, `chmod u+w` and a write
replaced the caller's file and `rm -rf` took the folder, both exit 0. The prompt claims
only the file-tool half, which holds on every run, and a rule drives a real `write_file`
under all three confinement settings rather than asserting the wording. What the fence
does is the operator's to know, from `doctor`.

*"One of two places, and never anywhere else" is false the moment memory is on*, since the
same prompt then tells the agent to write `/memory`. The sentence names what is *not* the
agent's to write, rather than counting what is: a count is a claim an optional section can
break.

*A blank spelt wrong was neither refused nor filled.* The scan for a `{{leaf}}` matched
`\w+`, so `{{ inputs }}`, `{{tool-results}}` and `{{inputs.dir}}` passed the refusal and
the fill and reached the model as braces, while `{{inptus}}` was refused, which made the
gate look as if it worked. One pattern serves both on purpose, so a blank either is wrong
about the other reports; it matches anything between doubled braces now, and the rule
drives all four misspellings across all three parts. *(2026-10-16, from an architecture
review.)*

**On the shell, not on the session backends.** The session backends are what a deployment
subclasses, and the subclass `ports.md` shows swaps in a sandbox of its own: on the class,
the wording would be inherited and that sandbox's agents told it was kingfisher's. On the
shell, a sandbox is neutral until it says something, and what it says sits beside the code
deciding what it sees. A blank no layout has is refused when the `ShellPrompt` is made,
not on the first turn. `shell_prompt=` without a runner is refused: kingfisher's own shell
describes itself, and instructions for every agent go in the instructions file or
`instructions=` on `Kingfisher`. The correction on a missed path goes only to a shell whose
`ShellPrompt` says `starts_in_session`, since it spells the path from the session root --
until 2026-10-21, when that flag went for the shell's `session_root`, below.
*(2026-10-15.)*

**Kingfisher's own shell spells a session path from `$KINGFISHER_SESSION_ROOT`, not
relative to where it starts.** The shell starts in the session root, and the agent was
taught to drop a file-tool path's leading slash. A relative path is right only while
nothing moves the working directory, and a `cd` in the command, a script calling
`os.chdir`, or a script run from elsewhere each did: a deployment saw commands miss
session files that way. So `shell_env` exports the session folder's absolute path, and
the prompt, `execute`'s line and the correction teach one rule: put the variable in front
of a file-tool path, slash included. One taught form, since two correct answers is how
one script ends up mixing them; the shell still starts in the session root, so a
relative path works where nothing moved it, and is not taught. One root rather than a
variable per folder, so a renamed or added folder needs nothing new; the folders still
get none of their own, as the 2026-10-17 entry above settled. Named for the "session
root" the prompt already says, not "workspace", which holds every session, and not a
bare `KINGFISHER_SESSION`, which reads as an id beside the retired
`KINGFISHER_SESSION_ID`. `/skills` stays the exception: the catalogue is shared and not
under the session root, so a skill's script is still reached from `$KINGFISHER_SKILLS`.
A script reads it with `os.environ`, never a pasted path: a kept
script must survive the session moving, and a pasted path writes the host's layout into
what the caller gets back. A tool's `run` is not handed it, though not because the run
is sealed: its folder is in the scratchpad and the command runs under the session's
fence, so `../../inputs` already reaches the caller's files -- measured on macOS under
`auto` and `off`, a run's `cat ../../inputs/secret.txt` printed it. A tool reaches
session files through `runtime.context.backend`, which holds the session's rules --
`/inputs` unwritable among them -- and a documented root would make the path around them
look like the way in. Corrected 2026-10-22: the first reason given was that the folder
kept a crafted file from the session, which it never did. Sealing the run to its own
folder was not taken: it is a narrower fence per run on each of three kernels, worth
building when a run reaching the session is shown to be a risk rather than a
convenience. *(2026-10-21.)*

**A deployment's shell is taught the variable where it says where it sees the session.**
Every shell that can vouch for the root has it, and kingfisher never edits a command. A
runner says it with `LocalSessions(session_root=...)`, a function of the session folder
like `runner`, and puts the same value in its own shell's environment; a remote one gives
its own side's path. A deployment's own shell carries a `session_root` attribute, read off
the shell as `shell_prompt` is, and refused unless a `str`. One saying nothing gets
nothing, and keeps "check with `pwd` and `ls`". Not taken: an attribute on the runner,
which hides a setting inside an object; handing the value to `run` or to the runner's
builder, which changes the call every existing runner implements; and prefixing
`export ...;` to the command, which assumes the runner's shell is `sh` and shows its logs
and allow-list a command the model did not write. `session_root=` without a runner is
refused, as `shell_prompt=` is: kingfisher's own shell exports its folder itself.

Where it is set, the sentence follows the shell's own `prompt` and `execute` text, or the
neutral wording where a part is `None` -- in `execute`'s line too, since that is all a
subagent reads. A part set to `""` stays silent, as any part does, and a part already
naming `KINGFISHER_SESSION_ROOT` is not told again: that is how kingfisher's own shell,
whose wording teaches it, avoids hearing it twice, and how a deployment words it itself.
Keyed on the text rather than on whose shell it is, so a deployment's own wording is
judged by the same rule. The correction on a missed path follows the same root instead
of `ShellPrompt.starts_in_session`, which could be claimed without exporting the
variable the correction names, and which nothing else read, so it went. *(2026-10-21.)*

**A shell declares where it finds a folder in `shell_paths`, for the checks alone.** The
backend kit drove every shell at the virtual path with its slash dropped, which is what
kingfisher's own shell promises and nobody else's. A deployment whose shell found
`/outputs/` on another mount, and said so in its `ShellPrompt`, failed
`filesystem_consistency`; and `shell_denied`, writing where nothing was, passed a shell
that could overwrite the caller's `/inputs` -- measured on a composite of that shape. Both
now read the attribute, and a shell declaring nothing is checked as before. On the shell,
beside `shell_prompt` and `session_root`, and not a field of `ShellPrompt`: nothing in the
library reads it, which is what `starts_in_session` went for, and a `ShellPrompt` handed
to `LocalSessions` is one for every session, where a path may be each session's own. The
kit does not look for the path in the wording, since a deployment may set a part to `""`
and say it elsewhere, or spell it with a variable. *(2026-12-22.)*

**deepagents' host paths reach only a shell on this host.** deepagents appends a section
giving each routed folder's host path to any shell of its local class, which kingfisher's
is whatever runner it holds -- so an agent whose commands ran elsewhere was told paths only
this machine has. `BuiltinToolsMiddleware` takes the section out where the shell is not
kingfisher's own on this host: a runner whose `local` is false, or a deployment's own
shell. A local runner keeps it, since its paths are real there. Removed rather than
corrected: making a remote shell a class deepagents reads as remote would have it say the
folders are out of reach, as much a guess, contradicting a deployment whose `ShellPrompt`
says its sandbox mirrors them, with no way to turn it off. Taken out by block, matched on
deepagents' heading, because the section arrives as a system-message block of its own;
merged into other text it would be left whole, and
`test_deepagents_host_paths_reach_only_a_shell_on_this_host` would fail.
`standing_middleware` is handed the turn's backend, so the `execute` line and this section
are asked of the same shell. *(2026-10-15.)* *Since 2026-10-26 the agent is not given it
either where its shell section names `$KINGFISHER_SESSION_ROOT`, kingfisher's own shell
and a runner given `session_root=` among them: the list is that rule in the one form the
section forbids, a literal path pasted into a command, and since the paths name the
session, every session's system message was its own and none was read from another's
cache. A section a deployment silenced keeps it. A subagent keeps it as well, because it
reads only `execute`'s line, which says nothing of `/skills`, so the list is its one way
to a skill's script; it goes there once every skills block carries the shell's skills
sentence. *Since 2026-10-26 every one does, and the rule is one for every graph: the list
goes where `execute`'s line names the root, which every graph holding the shell reads, and
where the graph holds no skills index or its shell's skills sentence names
`$KINGFISHER_SKILLS`. So a subagent loses it on kingfisher's own shell, and an agent of a
runner naming its root keeps it once it holds skills, which it had lost since the change
above with nothing else to say where the catalogue is.* Measured on MiniMax-M3, three turns each way of the smoke and of a task run
through the shell: every turn passed or counted right both ways, and none of 38 commands
missed a path or pasted a host path, with the list or without it. The model was not
copying the list, so what it cost was its size and the cache.*

**`HOME` is `scratch` too, and `.home` is gone.** `HOME` had a directory of its own so
that whatever a tool caches under `~` would land in the session, be swept by `reap` and be
counted by `session_bytes`. Nothing wrote there: offered tools run in the kingfisher
process and resolve `~` against the operator's home, no shipped asset caches, and the one
`.home` on disk was empty. The scratchpad already has every property the job needs -- per
session, swept, counted, writable under all three fences, and `TMPDIR` besides -- so
`HOME` points there, and the fence grants one directory fewer. A tool that does cache
under `~` leaves a dot-directory in the agent's scratchpad, which is the cost accepted.
*(2026-09-24.)*

**`/scratch` is `/scratchpad`.** The name the agent types, in both spellings, and the
shell's `HOME` and `TMPDIR` with it. One constant moved; the rest was the prompt, which a
test now ties to the layout -- without it, `system.md` could have kept teaching `/scratch`
with everything green. *(2026-09-24.)*

**A session's history is kingfisher's own records, not a framework's.**
`core/session/messages.py` keeps what the agent *did* as well as what it said -- tool
calls and results, not only human and assistant text -- since an agent that cannot see
what it already did will do it again. The records are the turn log's lines, and the
promise is that the conversation any turn ended on can be rebuilt from the log alone.

**The checkpointer is in-memory, and the turn log is what survives.** So a turn's
*working* state does not cross a turn boundary though its conversation does: an agent
resuming a session does not find a half-finished `TodoListMiddleware` checklist it has no
memory of writing, for a task the caller may have dropped. That is structural rather than
enforced, so it is asserted. A checkpoint preserves resumable graph state, and kingfisher
resumes a graph only in the one case below, so what is left for a saver is one turn's
supersteps.

**A damaged conversation is read as far as its first bad line, and the turn says it is
short.** The reader raised on a line it could not parse, so one cut by a kill failed
every later turn in the session. Skipping the line, as the ledger's reader does, is wrong
here: past a damaged line a tool result can answer a call that was on it, and a provider
refuses an answer to no call -- inferred, since no provider was called. So the turn log's
reading stops there, and the next write keeps only what was read. Since each `.harness`
file is kept twice under a seal, a damaged line comes only from a log neither copy's seal
matches: one written before seals were, by something other than kingfisher, or by a
power cut soon after a save to storage that flushes nothing. Where the session's backend
names a host path, as kingfisher's own does, each copy is flushed to the drive before the
other is written, so a power cut damages only the copy being written; see *Every save to
this host's disk is flushed*. Anywhere else a record is as durable as its backend keeps
it. A cut read that way is silent, though, and a file emptied reads as a first
turn's, so the ledger, written before the log, says on each closing line how many
messages the turn ended on. A turn rebuilding fewer, or stopping at a damaged line, emits
`history_lost` and sets `RunResult.history_lost`. On a backend that flushes nothing, a
power cut that empties both the ledger and the log, or leaves both at an earlier save,
goes unreported. The agent is not told: what it lost is gone, and whether to go on
is the caller's. The ledger's own reader decodes leniently now, since its rows keep any
language and a cut inside a character raised on every later turn: 34 of 312 cut positions
on a ledger with one Chinese row. *(2026-11-02.)*

**Every save to this host's disk is flushed before the next begins.** Each `.harness`
record is kept twice so that a save cut short leaves one whole, and upstream writes in
place, so two copies written moments apart sat in memory together: one power cut could
empty both, or leave both at an earlier save, with the ledger beside them and nothing
said. `HarnessFiles` now flushes each copy before writing the other, where the backend
names a host path, with the folder entries of a file it made. Each copy of a user's file
made on this host is flushed before the record naming it, which could otherwise outlive
the copy, and a rewind would put back an empty file as restored. On macOS `fsync` stops
at the drive's cache, so a record takes `F_FULLFSYNC`, and a copy a plain flush, the
record written after it taking the cache along; elsewhere `fsync` is the full one. A
filesystem refusing `F_FULLFSYNC` gets the plain one rather than a failed turn. In the
core rather than kingfisher's own backend, so a deployment's backend keeping sessions on
this host gets it too; one keeping them elsewhere is as durable as it keeps them, since
`BackendProtocol` has no flush to ask for. Measured on macOS, median of 15: the full flush
4 ms at 2 KB, 6 ms at 1 MB and 18 ms at 50 MB, the plain one next to nothing; a turn makes
eight, 37 ms in all. Linux is not measured. The suite's sessions take the plain flush,
which saves 63 of its 326 seconds, and the flush's own tests drive the real one.
*(2026-11-12.)*

**Every turn's messages are kept as first written, each tagged with its turn, in
`.harness/turns.jsonl`.** It is the only record of what was said: each turn is built on
the conversation the log rebuilds along the session's path. A summary replaces the front
of that conversation, and without the log the words it replaced would survive only in
`conversation_history/`, which the agent can write. Rewinding a session to the end of any
turn, which is how a client regenerates one, needs the conversation each turn ended on.
Each turn adds an opening line -- the turn; `parent`, the turn the session was on before
it, the last the log opens that a rewind did not leave behind -- and, for a resume,
`resumed`. Then a line per message it
added, as `as_record` writes one, the provider's call id on each tool line, except that the
turn's own message is kept as `parts` (*The turn log says who wrote each piece*, below);
then the summary it ended on, with its `cut`; then a line with `at` for each message it
left holding other text than first written (*The transcript is gone*, below); then its
`answer`. The conversation at the end of a turn is its path replayed from the first: each
message appended to all its parent left, a summary standing for everything before its
cut, a message at `at` given that text.
`test_the_log_rebuilds_the_conversation_across_summaries_pauses_and_resumes` and its
neighbours rebuild from the log and find what the model was handed, across summaries,
pauses, resumes, a superseded pause, a failed turn, a rewind and a damaged line.

**Read off the state, not the conversation.** A summary takes messages out of view in the
turn that said them, so the conversation the model sees no longer holds them; the state
keeps every message. A turn's
are those past where its state began: its history for an asked turn, and for a resume the
paused state's length, read before the resume runs. deepagents keeps only the last summary,
its cut counted into every message held (`findings.md`), so a turn logs one at most. The
cut is recounted into what the log replays -- records rather than messages, since the
records drop a role they do not know, and from the summary a resume carried -- and a
resume ending on the summary it carried logs none, since the paused turn did.

**A resume's line for each answer names the call it answered**, as `{"turn": ...,
"decision": ..., "call_id": ..., "action": ...}`, `action` as `Decision.action` names it,
so that `answer` is only ever a turn's answer. A decision's id is
`<interrupt>#n`, a position among the calls one pause gated, and the gate names no call by
id; so each is matched to the next call of its name and arguments in the reply it stopped,
which for a subagent is read from the subagent's own checkpoint. With the turn on every
line and the call id on every tool line, a turn and a call id name every action, and no
new kind of id was made: a step id waits for a step-level view or a rewind inside a turn.

**Written after the ledger, by #1184's reasoning.** The ledger's closing line counts the
messages the turn ended on. A turn dying between the ledger and the log leaves the log a
turn short of that count: the next turn is built on the turn before, rebuilds fewer
messages than the ledger counts, and reports `history_lost`. **The opening line's `from`
went with the transcript.** It said how many of its parent's messages a turn began from,
fewer where the transcript was found short. A turn built on the log begins from all of
them -- a damaged line ends the reading for its parent too -- so it never said otherwise.
A request refused before its turn runs writes nothing.

**A session older than the log starts with no history, and a rewind stops where its log
began.** Its conversation was in the transcript, which nothing reads now, so its first
turn on this version starts the log with its own messages, reports `history_lost` against
the ledger's count, and builds on nothing before. The log has no record of the turns
before it, so a rewind to one is refused, as a turn that died between writing the ledger
and the log is, and a rewind to the first turn logged rebuilds that turn's messages
without what came before. A rewind to `START` names only logged turns off the path, so
the results of the turns before the log stay on it: the ledger's delta and index still
tell the next turn of them. Its conversation was once imported into the log at that first
turn, and a rewind could cut the import back to an earlier turn by the ledger's count;
both were dropped where nothing keeps backward compatibility, since the conversation is
rebuilt from the log alone. *(2026-11-06.)*

**Expiry reaches it once the result is out of view.** A result
`KINGFISHER_KEEP_RESULTS_ROUNDS` expires is swapped in the log for the handle the agent is
shown for an expired result, written in one place for both, so the setting still bounds the
disk a session holds -- but only once the conversation the turn ended on no longer holds it
whole, cleared or summarised away. Until then the model is handed it whole, and swapped
sooner the rebuild would hand it the handle in its place, the rewrite the result-expiry
entry rejects; a line on a branch a rewind left behind is never in view, and is swapped
as soon as its result expires. A line carrying `at` is never swapped: it holds the handle
clearing wrote. Matched by the id it ends in and its call: a file tool's answer that merely
ends in an id is the agent's own file. The log counts against
`KINGFISHER_SESSION_MAX_BYTES` as anything in the session does.

**The cost, taken:** read and written whole, as the ledger is, since `HarnessFiles` has
no append; *The turn log is split in two* below keeps what an ordinary turn moves to the
turns since the last summary. **Named for its turns**, not as a message log, which the
glossary turns down as a name for `conversation_history/`; a rewind lists turns.
*(2026-11-04.)*

**The turn log is split in two: the turns since the last split, and the settled ones.**
Read and written whole every turn, one file costs a remote backend everything ever said,
three times a turn. `.harness/recent_turns.jsonl` holds every turn's opening line, in the
order they ran, so it alone says where the session is and which ids are taken, and the
other lines of the turns not yet settled; `turns.jsonl` holds the rest. A turn that wrote
a summary splits the log, as does one finding the recent file past 5 MB, a session that
never summarises, and one that had to read both files: each turn whole in the recent file
that none of its lines can still change moves to the settled file, leaving its opening
line marked `settled`, and the turn splitting puts `base`, the conversation it ended on,
on its own. The rebuild starts from the last `base` on the path, so an ordinary turn reads
and writes the recent file alone; a rewind to a settled turn has the next turn read both,
and split, which puts a `base` on it.

**A turn settles only once its lines are final.** Expiry swaps a result's line for its
handle once it is out of view, which may be several turns after a split; swapped in a file
no ordinary turn writes, it would wait for the next split, keeping the result on disk and
handing it to a turn rewound to that one. So a turn holding a result whole that the ledger
says may still expire stays whole in the recent file, and the turn writing, whose own rows
are not in the ledger it is handed, always does. The swap reaches `base` too. With
`KINGFISHER_KEEP_RESULTS_ROUNDS` unset no result expires, and every turn but the one writing
settles; turned on later, results already settled stay whole there. **Rejected: one file
per turn**, which a remote backend fetches one request each; **an SQLite file**, which
`HarnessFiles` can only move whole; **a conversion of the one file**: a session's
`turns.jsonl` is read as the settled file is, with no recent file, and its next turn
splits. **Order:** the settled file is written first, holding every line the recent file
is about to drop, so a split dying between the two leaves a turn in both, whose recent
copy the reading prefers, and loses none: `test_turn_log_split.py`. *(2026-11-13.)*

**The turn log says who wrote each piece of a turn's message, and ends each turn on what
the caller was answered.** A client showing a conversation from the log would otherwise
show kingfisher's own lines -- where to work, what arrived, what changed, the ledger -- as
the person's words. So the turn's message is kept as `parts` in place of `content`, in the
order sent, each piece's `by` naming who wrote it: `user` for the request's `task`,
`caller` for its `note`, which the deployment writes and not the person at a UI, and
`kingfisher` for the rest. Joined with nothing between them they are the text the model
read, byte for byte, since each piece carries the separator that opens it, and nothing
assumes the person's piece comes first. `turn_message` returns the pieces, joined once
where the graph is driven, and the log keeps them as sent, never rendered again at replay:
a later rewording of `turn_message` must not rewrite past conversations.

**Written from preparation, checked against the state.** The log is read off the graph's
final state and the pieces come from before the graph ran; the turn's message is the first
user line past where its history began, which is not always the first line, since
deepagents answers a superseded pause's calls ahead of it. Where the state's text is not
the pieces joined -- a deployment's middleware rewrote it, which none of kingfisher's does,
since theirs change one model call -- the state wins, as one piece with no `by`, and a
`message_rewritten` warning names the turn: the log is what a rewind rebuilds from, and
pieces the model never read would rebuild a conversation nobody had.
`test_a_message_rewritten_in_the_state_is_logged_as_the_model_read_it` drives such a
middleware.

**Character offsets into the sent text were turned down**: a JavaScript reader counts
UTF-16 units and Python counts code points, so an emoji or a rare CJK character shifts
every span after it. **So were separate rows per author**: the rebuild would have to merge
them back, and a summary's `cut` and `at` count records, so every count would have to
learn to skip them.

**The opening line drops `task`**, which the pieces now hold: `TurnRecord.task` is the
turn's `user` pieces joined, and `None` for a resume and for a message rewritten in the
state, whose author nothing can name.

**Each turn's last line is its answer**, `{"turn": ..., "answer": ...}` with no `role`,
the only line with an `answer`, as `RunResult.answer` returns it, `<think>` blocks stripped, and
written when empty: a turn paused at a gate, and one that raised, which hands back none.
A reader working the answer out from the last assistant line would show the block the
caller never saw, and a failed turn's last words as an answer it never gave. With no
`role`, the rebuild skips it, as it skips a resume's answers. *(2026-11-06.)*
Beside the answer, `stop_reason` as `RunResult.stop_reason` names it, `null` for a turn
that raised *(2026-11-10)*: driven, a turn paused at a gate, one its provider could not
serve and one that raised all wrote `""`, so a caller reading the answer alone took each
for a turn that answered nothing. `TurnRecord.answer` and `TurnRecord.stop_reason` hand
both on.

**A turn's lines keep when it ran and what its replies reasoned.** The opening line
carries `started` and the answer line `ended`: seconds since 1970 as floats, on the wall
clock a run event's `ts` reads, so a turn lines up with the events a client reads without
converting either. A number rather than a date string, which has to carry its time zone,
and a duration is a subtraction. `started` is the instant the turn's tools are handed as
`Caller.started`. An assistant line carries `reasoning`, what its provider handed back as
reasoning -- Anthropic's thinking blocks, which MiniMax sends only where a request
enables thinking, the model entry's `extra`, and a
Responses reply's summary -- read through langchain's `content_blocks`, so each chat
class's shape is langchain's to translate. Redacted thinking and an encrypted item carry
no text and are left out, and a block langchain cannot read leaves the line without it
rather than the turn without its log. **For the record only:** the rebuild never reads
it, so a later turn is handed what it always was, and a reply's thinking reaches a model
again only inside its own turn, where `SignedThinkingMiddleware` decides which. **On the
line, not on `Message`:** the state holds earlier turns as the rebuild handed them,
without it, and a turn's end compares every field of a message but its text, so every
turn after one that reasoned would warn `conversation_not_logged` and write no `at` line.
**The cost, taken:** the log grows by every reply's reasoning, which no expiry touches,
and is read and written whole every turn. *(2026-11-09.)*

**The transcript is gone: the turn log is the only record of what was said.**
`.harness/transcript.jsonl` held the conversation the next turn was built from, and the
log held every message as first written, from which a rewind already rebuilt any turn's
conversation. The transcript copied what the log held, cost two more uploads a turn once
every `.harness` file was kept twice under a seal, and its write order -- ledger, log,
transcript -- existed only so the next turn could tell when the two disagreed. Each turn
is now built on the conversation the log rebuilds along the session's path, read once as
the turn begins and handed to its end, which writes it back with the turn's own lines.
**The two did not hold the same lines until a summary**, as the plan supposed. Clearing
swaps an earlier turn's result for its handle in state, which the transcript carried and a
log of each turn's own messages never saw: rebuilt from it, every later turn was handed
the whole result again, and the summariser counted it before clearing took it back out.
So a turn's end replays the log through its own lines, compares that with the conversation
it ended on, and adds a line with `at` and the text for each message whose text differs,
beside the line first written rather than over it: a rewind to before the clearing gets
the whole result back. A difference the log cannot say -- a message more or fewer, a role
or call changed -- is warned of as `conversation_not_logged` and nothing is written for
it. Expiry swaps a line only once its result is out of view (*Expiry reaches it once the
result is out of view*, above), so the rebuild hands the model what the transcript did.
*(2026-11-06.)*

**No client reads the turn log, and what it leaves out it leaves on purpose.** A client
reads its own stream, so the log's lines, its two copies and their seals, and the `at`
lines and `off_path.jsonl` it is read with promise nothing to anyone outside kingfisher,
and its layout is kingfisher's to change. Reading the log alone was never enough anyway:
the session is at the last turn it opens that `off_path.jsonl` does not name, so a reader
without that file shows an abandoned branch after a rewind. What the log owes is the
whole of what the model and its tools said, and what it leaves out of that it leaves on
purpose: a picture or a PDF a tool handed the model, whose call and path it keeps -- the
file stays where it was, and only a turn replacing an input loses which one the agent
saw, since `/inputs` is not copied per turn; a result once expired and out of view, as
*Expiry reaches it once the result is out of view* says; a subagent's own steps, whose
`task` call and answer it keeps, its results filed in the ledger under that call; and
each message's id, model, stop reason and token usage, which nothing that rebuilds or
reads back the conversation needs. *(2026-11-09.)*

**A session is put back where a turn it logged ended, and the turns after it are kept.**
`Session.rewind(to)` puts the session on `to`'s path, along which the next turn's
conversation is rebuilt from the turn log, so a turn behind a summary comes back whole;
`Session.turns()` lists the tree.
Kept rather than deleted, so a rewind made by mistake is undone by another, and a client
can step between versions of a reply. The next turn follows the turn rewound to, from the
conversation it left. `START` is a value of its own, never `None`: an unset variable
passed as the turn must not empty a session.

**Not taken: a summary at a point the caller picks** *(2026-11-07)*, as Claude Code's
rewind offers "summarize from here" and "summarize up to here". Summaries stay the
summariser's, made where it chooses once the window fills. One up to a chosen turn would
fit the log's own summary and cut, but it is a model call outside any turn: billed, under
the session's claim, on the model of an agent someone must name. One from a chosen turn
needs a summary standing for a stretch in the middle, which the rebuild, rewind, the index
shown after a summary and clearing would each have to learn. Nobody had asked for either.

**Not taken: a rewind to before a turn that hands its message back to edit**
*(2026-11-07)*, as Claude Code puts the prompt back in its input box. Before a turn is
where its parent ended, `TurnRecord.parent` or `START`, and its words are
`TurnRecord.task`; how a client offers them again is the client's. `TurnRecord` carries
no note and no agent: a note holds the moment's facts, which a resend wants as they are
then, and a caller names the agent on every call.

**The tree only grows, and no turn outlives its parent** *(2026-11-06)*. Nothing removes a
turn today. Whatever comes to -- a client deleting a reply, say -- removes every turn after
it on its branch too: left, a turn whose parent is gone is rebuilt from itself, without the
conversation before it, and once a later turn takes the gone one's id, the orphan hangs
under that turn and is rebuilt on a conversation it never had. Supplied-graph sessions
logged on 2026-11-04, between rewind and the check on their turn log, may already hold one
-- a turn under a reused id hiding the first and taking its children -- and are left as
they are: a log naming two turns by one id cannot say which one each child followed.

**`turns()` says what each turn did to its files** *(2026-11-06)*: the files it changed,
those it removed, and each it left no copy of with why, read from its line in the file
history -- planned in decision 11 and left out when built, so a caller picking where to go
back saw only tasks until after the rewind. `None` where the history has no line, a turn
from before files were recorded or one that ended before its line was written, which is
not the same as a turn that changed nothing. **What the turn did, not a preview** of
what a rewind to it would do now: that depends on what the folders hold today, shifts
whenever a file changes, and would be worked out for every turn listed on every call. A
preview of one rewind is a call of its own, if a caller asks for one.

**The ledger keeps every branch, and `.harness/off_path.jsonl` names the turns left
behind.** The plan moved a branch's rows out of the ledger and back; only a rewind writes
this file, and the ledger's readers leave its turns out of what the model is told of --
the delta, the index, clearing -- while expiry counts every branch in the order the turns
ran. Moved out, a result left on a branch would never age, so `KEEP_RESULTS_ROUNDS` would
bound nothing once a session rewound; and its id, its file and its turn id stay held
because the lines do. A result a rewind took out of the conversation before it was filed
is read back from the turn log, which keeps it as first written.

**Their files do not stay where the agent reads them** *(2026-11-14)*. The rows stayed,
but the files they name stayed in `/records/tool_results/` too, so after a rewind a `glob`
there read what a branch the caller took back had found. A rewind of the conversation now
moves each saved result whose row's turn it leaves off the path to
`.harness/off_path_results/`, under the same name, and each whose turn it returns to
back; a rewind of the files alone leaves the turns off the path as they were, and so moves
none. The conversation part, because `off_path.jsonl` is that part's to write and the
folder should follow what it names. **Rows, ids and expiry are unchanged:** a row still
names its file in the results folder, `Session.result` looks in both, and the sweep lists
both, so a result that expires while hidden is removed from there.

**A move is copy then delete, finished before the next changes direction.** A backend
has no rename, so a move stopped partway can leave a file in both folders, the copy cut and
its source whole. `.harness/results_moving.jsonl` is written before `off_path.jsonl` and
dropped once every file is where it says, and while it is there the next turn finishes the
move before its build, and the next rewind before it writes a new `off_path.jsonl`. Since
the turns off the path never change while a move is unfinished, a file in both folders is
always one whose source is whole, so the finishing copy is made over the target whatever it
holds. A rewind that cannot finish one is refused rather than run, since reversing it would
take the cut copy for the whole one. A move a backend refuses is warned of as
`result_not_moved`, and the mark stays for the next turn or rewind. Kept in `.harness`,
where the file tools do not reach and every fence refuses the shell's writes; the shell
reads `.harness` as it reads the turn log, which holds those turns' results as first
written anyway. `test_off_path_results.py`.

**A pause the rewind finds is discarded**, as a new request discards it: answered after,
it would run calls asked for in a conversation the session is no longer at.

**What the agent heard of its inputs folder goes back with the conversation.** Each turn
keeps `inputs.jsonl` and `memory_writer.jsonl` beside its copies of files, once per change,
since nothing else records them a turn at a time. A rewind puts back the last
copy its path kept and drops the file where none did: the agent is then told only what
the next request places, rather than a history from another branch. The memory writer's
file goes back with the memory file it writes.

**Written pause, path, inputs, in that order.** A rewind writes no conversation: the path
is what the next turn's is rebuilt along, and the ledger counts only the turns on it. A
rewind dying after the path leaves the session at the turn rewound to, holding the files
and the record of the inputs the turns after it left, as a rewind that restored none
would; the path before the pause would leave a pause answerable on a conversation the
session is no longer at. *(2026-11-04.)* The listing of the folders the next turn compares
with is dropped before the path, so a rewind dying after it leaves that turn copying every
file, never comparing them with another turn's listing. *(2026-11-07.)*

**A rewind puts the files in `/outputs` and `/memory` back as the turn left them.** It
replays the file history along the path to that turn: a version kept is copied back by
the routes a turn copies by, and a file the turn did not have is removed. A version with
no copy -- dropped for space, skipped past a deadline, held by a `MemoryStore` -- is left
as it is and named in `Rewound.not_restored`, and so is every file where a turn on the
way kept no record: rewritten or removed on a guess, a file would be lost to every later
rewind too. **Before the first turn nothing records the folders**, so a rewind to `START`
leaves them all, and says so.

**Reversed: a file the turn did not have removed only where a copy holds it as it is
now** *(2026-11-06, reversed 2026-11-07)*. A rewind deleted one with none -- too large for
the budget, say -- and going forward again to the turn that made it found nothing to put
back, so it was left and named in `Rewound.not_restored`. That left a folder no turn ever
had, beside files put back as the earlier turn left them, while a file rewritten went back
with no copy of the version it replaced: the guard kept one loss and not its twin. On a
backend listing names alone it kept every such file, copy or not, since "as it is now" was
the listing's mark and there was none to match, and called each one uncopied. **A file the
turn did not have is removed, copy or not**, as a rewritten one is put back: a version too
large for the budget is the deployment's to keep, by downloading it, and a rewind forward
brings back only what a copy holds.

**The next turn is told which files are not as its conversation left them**, in its
message, as `Changed since your last turn: /outputs/report.md.`, and as `May have
changed` where nothing says. Its conversation remembers each file as the turn rewound to
left it, and a version with no copy is still the later one: kingfisher states the fact
the model would otherwise get wrong. Measured on MiniMax-M3 with a writer agent: a fruit
list in `/outputs/report.md`, rewritten as vegetables the turn after, the session rewound
to the fruit with no copy kept, then "Add one more item of the same kind to the end of
the list", which gives no hint the file changed. Eleven sessions an arm, the 15 of 37
that met `model_unavailable` left out of both: told, all eleven read the file first and
added a vegetable; untold, five first edited the `- cherry` they remembered and recovered
when the edit failed, one stopped to ask, and one read the vegetables and wrote its fruit
list over them. Asked instead what the file lists "right now", which sends the agent back
to it unprompted, five sessions an arm differed by one. Kept in
`.harness/rewound.jsonl` until a turn that tells it writes its conversation, so it is said
once. None after a rewind to the start, whose conversation remembers no file.

**A rewind may take back the files alone, or the conversation alone** *(2026-11-07)*, as
Claude Code's rewind offers the code or the conversation alone. `Session.rewind(to,
only="files")` keeps the conversation where it is; `only="conversation"` keeps the files;
the default takes back both. What the agent heard of its inputs folder goes with the
conversation, and the memory writer's file with the memory file it writes. A pause is
discarded either way: a resume carries no message to say the files changed under it.

**The turn after a rewind compares the folders with what its conversation's turn left**
*(2026-11-07)*, and records every file otherwise as its own change, copying it. Compared
with the folders as the rewind left them, it recorded none of those, and a rewind back to
it rebuilt them as another turn had them. Measured on `main` before this: a turn run
after a rewind to `START`, which found a file from the abandoned turn, lost it and the
memory file when rewound to, since nothing recorded the folders before it; and a file a
rewind could not put back came back from another branch, with the budget blamed. A rewind
of one part alone leaves that gap wherever the two turns' files differ. Where nothing
records what that turn left -- after a rewind to the start, or across a turn with no line
-- there is no listing, and the next turn copies every file it finds. A file found as
that turn left it is listed as it is now: a copy back on a disk that makes no clones
changes its time, and by the time recorded it would read as the next turn's change. The
next turn's message names every file not as its conversation remembers it, and as `May
have changed` one a listing gives no mark for, rather than reading each back.

**A turn after one with no line starts the record afresh** *(2026-11-10)*. A turn whose
listing came back cut short writes no line, and every turn after it was unknown to a
rewind for good. Measured on `main` before this, one such turn among six: a rewind to the
fifth put back no file though each had its copy, and a rewind to before the gap removed a
file the gap turn made, which a rewind forward then could not bring back. So a turn whose
parent has no line compares the folders with nothing, copying every file once, and its
line says `whole`; a rewind starts from the last such line on its path, as from the
first. **Not from any line after a gap**: one written before this names only what
changed, and started from, a rewind would remove every file unchanged since. Every turn
that compared with nothing says `whole`, a turn at 0 that found no memory file among
them: compared alone, a memory file it deleted was never named removed, and a rewind to
it put back the one before.

**Copies are dropped down the tree once a rewind has made one.** By the order the turns
ran, a copy whose file changed on a branch left behind looked superseded, though it is
the version the path still holds. The parents are read from the turn log only where the
session has rewound and a budget is set. *(2026-11-04.)*

**Narrowed once, for approval gates.** A turn stopped at an `interrupt_on` gate writes what
its saver holds into `.harness/paused.state`, and a `Resume` reads it back and continues
that graph. Nothing is kept unless a turn stopped to ask, and it is dropped once answered
or superseded, so an ordinary turn still starts with empty channels. The file tools are
refused that file, but `execute` bypasses them and what refuses the shell is a fence a
deployment can switch off. So the checkpoint is msgpack through langgraph's serialiser,
and not `InMemorySaver(factory=PersistentDict)`, the persistence seam langgraph ships and
the obvious thing to reach for: it is unconditionally pickle, and a tampered pickle read
back is arbitrary code at resume time where tampered msgpack is only bad graph state.
That last holds only under an allowlist: langgraph's serialiser by default imports and
calls any `module.name` a msgpack extension names, and a hand-built `paused.state` ran
`os.system` on resume. Both the read of the file and the saver it rebuilds therefore
take `allowed_msgpack_modules=None`, langgraph's built-in safe types, which a deep
agent's paused turn was measured to stay inside (messages, `Interrupt`, `Send`); a test
fails if a gated turn ever writes a type outside them, where the reader would otherwise
hand back its raw fields. *(2026-10-20.)*

The pending writes go with the checkpoint. A turn can stop on one gated call while a
sibling in the same superstep has already run; drop those writes and the sibling runs
*again* on resume -- a tool firing twice for one decision, in identical end state, so
nothing but the side effect tells them apart. *(2026-09-22.)*

**A gate is answered once: a resume takes its pause before the approved calls run.**
Only the ending cleared a pause, so a resume killed while its approved call ran left the
pause waiting, `pending()` still offered it, and the same `Resume` sent again charged a
second time -- driven on 2026-11-02, with no model between the two charges and no message
a warning could have gone in. The mark now names the turn answering it, written last in
setup, and a resume finding a name there is refused as one whose calls may have run. A
resume killed before its call ran is refused too, which is the safe direction: the person
checks and asks again. Not chosen: dropping the pause at the start of the resume, which
answers the retry with "not waiting on a decision", read as the first answer having
worked, and reports a request superseding it as discarding a call that may have run.
*(2026-11-02.)*

**Dropped: a deployment's own saver.** `threads=` let a deployment hand every turn a
langgraph saver of its own. Driven on 2026-10-17 it had four faults with one cause -- a
saver remembering earlier turns, beside a transcript replayed into each: every follow-up
turn's model saw the earlier exchanges twice; a turn stopping at a gate crashed as it
ended on any saver but `InMemorySaver`, whose own mappings writing the pause reads; on a
shared `InMemorySaver`, one session's pause carried every session's checkpoints; and a
resume ran on a copy read from that file, so the deployment's saver never saw the turn it
finished. A turn needs a saver only for its own length -- its end reads the final state
once, to write the turn log -- so a deployment's saver bought nothing, and the pause
file already keeps a paused turn in the session. Removed with `checkpointer=` on `run` and
`stream`, `threads` on the command's plugin record, `SharedThreads` and `reap`'s sweep of threads no session
owned; `test_a_follow_up_turn_hands_the_model_the_earlier_exchange_once` holds the
doubling.

**Not taken: a thread per turn in the deployment's saver.** It fixed all four and kept the
plugin, for a use nobody had named -- each turn's step-by-step state for a deployment's own
tools to read. *(2026-10-17.)*

**A pre-built graph runs on the turn's saver too.** A graph passed as `graph=` ran on the
saver it was compiled with, so on a saver of its own every follow-up turn saw the earlier
exchanges twice, and on none the turn had no final state to read and wrote no transcript.
Each turn now runs `graph.copy` with the turn's saver, as a definition-built agent does.
*(2026-10-17.)*

**The mark beside it records the agent the turn ran, not the one the request named.** A
session's agent is fixed when it opens, so every turn after the first names none, and a
pause recorded from the request recorded `""`: a resume naming the session's own agent
was refused as *"paused under agent 'none'"*, and one naming another agent with the same
wrong sentence. The rule meant to hold this passed throughout, because it ran on an
injected graph under no policy, where no agent resolves, so it refused every name alike,
the right one too. It is driven on a session with a pinned agent now, beside the
accepting half it never had.

**Nothing recorded is not a mismatch.** A deployment that supplies its own graph and no
policy never resolves an agent, and a *request* naming one is not refused there, so a
resume must not be either. The `agent` clause fires only where an agent was recorded. A
resume naming an agent the session is not running is also refused by the pin in
`_agent_for`, but `_refuse_stale_pause` stays ahead of it because the paused state is
deserialised first. *(2026-10-01, from an architecture review.)*

**The mark also records the files the paused graph was built from.** A digest of each
file behind the tools, skills, subagents and middleware the agent names, and theirs in
turn, taken when the definitions are read, so it is what the turn ran and not what the
folder held by the time it paused. A resume whose current files differ is refused, naming
them, as one after a library upgrade is; one whose agent names nothing that changed goes
ahead, which is why it is not every file in the definitions. The agent's own file is left
out while a session keeps a copy of it, since that copy is what a resume reads. A pause
written before the record resumes unchecked, as every pause did. Until then a tool edited
across a restart was resumed with nothing said. *(2026-11-02.)* A subagent defined in a
package was recorded as nothing until 2026-11-05, and a pause from before then is refused
once rather than recognised: nothing recorded from a package's folder is also what a
subagent added since looks like to an agent given every one, and the gap was three days
old. *(2026-11-05.)* `skill_locks.yaml` is not among those files, so a change to a skill's
lock refuses no resume. The resumed turn is built under the locks as they are, as every
turn is, so a narrowed lock takes the skill away from there on; a refusal could not take
back what the turn read before it paused, and the call that runs is the one a person
approved. A tool's lock refuses one only because it is written in the tool's own file.
*(2026-11-08.)*

What the old per-session sqlite bought survives by another route, measured rather than
assumed: a conversation deleted with its session (one workspace held 132 orphaned threads
after every session was reaped), a conversation the quota can see, and no cross-session
contention (at 32 concurrent writers the slowest went from 363ms on a shared file to 80ms
on its own). The conversation is a file in the session, and nothing is shared. What went is
~20KB of empty database per session, which was the cost.

**Sqlite is gone entirely, and so are the two dependencies that carried it.**
`langgraph-checkpoint-sqlite` and `aiosqlite`, which N13 asked to drop, outlived the
transcript only for `build_checkpointer` and `async_checkpointer`, exported builders of
one database per workspace. The second existed because `astream` refused a saver without
async methods -- `SqliteSaver` raises on `aget_tuple` -- and `InMemorySaver` implements
both halves, which left two builders whose only callers were their own tests, in the shape
the library had moved away from: one database shared by every session. Removed rather than
kept for symmetry, a breaking change made at `0.1.0`, when it costs least. *(2026-09-04.
Its pointer to `threads=` for durable graph state was reversed on 2026-10-17: see "Dropped:
a deployment's own saver".)*

**`doctor` checks whether a memory-backed workspace can be filled safely.**
`core/backing.py` reads the filesystem type, its size, the cgroup limit and whether swap
is permitted, and `cli/health.py` reports them. A memory filesystem *larger* than the
container's limit does not fail when it fills: the kernel swaps its pages out, which is
data at rest, arrived at silently, with the write succeeding. Only one smaller than the
limit gives a clean `ENOSPC`.

**The run log never crosses the wire.** Nothing in a result is a host path, so a result
serialises whole: `artifacts` names files relative to the session, and `Session.artifact`
fetches them. While a result carried host paths they were typed `Path`, so `json.dumps`
raised rather than stringifying them. Rejected: a mirrored pydantic model, a second home
for that rule and the kind that gets it wrong helpfully -- a `Path` serialiser makes the
error go away and ships exactly the leak. *(2026-09-15.)*

**The session quota is checked between turns and never during one.** This reverses
*Nothing at rest*'s N11, which said the bound could be metered on the tool-call hook
because kingfisher wraps every tool call. It cannot: `execute` writes without any file tool
seeing it, so only a filesystem quota underneath could stop a running turn. The check
stops the next turn making it worse.

**A session's files reach a store the deployment wired, and its directory is a port
too.** `SessionStore` and `SessionRoot` were built because bytes left a session through a
host path, which only worked for a caller on that host; both went on 2026-09-30, when the
backend became where a session is (*A session is its backend*). What carried over: **a
local directory is a perfectly good implementation** -- what the constraint forbids is
kingfisher *assuming* a disk, not a deployment choosing one.

**A session owns what it costs: everything per-session lives in the session.** Four things
did not: a session's pinned agent, its conversation, a turn's lock and its run log sat
under `state_dir`, one directory per kind keyed by id, and the shell's `TMPDIR` was shared
by the workspace. None was deleted with the session or counted by `session_bytes`, and
nothing swept them -- the 132 orphaned threads again, by another route. And shared scratch
was a channel between tenants: every fence granted it writable, so what one caller's agent
derived, another's could read.

**Uniform rather than by size**, which is the decision worth recording. Moving the large
things and leaving the small -- the pin is a kilobyte, a claim an empty directory -- buys
the same two properties for a smaller diff, and is where the reasoning would have gone to
hide: the pin is small, and it is also the file that decides which endpoint a session's
prompts reach and whose credentials pay. A layout whose rule is "unless it is small"
cannot be checked by reading it.

**Two enforcement points, because one is bypassable.** `.harness` carries read *and* write
denies for the file tools and a rule in the fence for the shell. The read deny makes it
invisible rather than visibly forbidden: a deny filters entries out of `ls`, `glob` and
`grep` instead of erroring, so the model never sees a directory it would then try to open.

**The pin crosses a machine now, which closed a hole rather than tidying one.** Kept
outside what travelled with a session, it was missing on another host, so the session
re-pinned from *that* host's catalogue and took whatever agent the request named --
*"a session is fixed to the agent it opened with"* held on one machine and failed across
two. It lives in the session's `.harness`, wherever the session's backend keeps it. The run
log does not: it is diagnostics, and goes to `RunEvents`.

**Reversed: a session keeps its agent's name, not the agent.** The pin was the agent's
whole definition, written by the first turn, so an edit, or an update from wherever the
definitions come from, never reached a session already open. What the copy protected, a
history made under one prompt, is the cost taken for the reverse. A session is still
fixed to one agent: the name is written once, and a request naming another is refused.
Each turn reads that agent as the definitions have it then. So widening its
`source_ids:` opens its older sessions' results to the callers it newly admits, a change
of model sends an old history to the new model, and an agent renamed or deleted takes its
sessions out of every scoped caller's reach, as a pin naming nothing does, while the
operator's listing still reaches them. A session pinned before is read for its copy's
`name:` alone, so the lock written in the copy decides nothing now. The file keeps its
name, `agent.yaml`, and holds `name: ...`: renamed, every older session would read as
pinned to nothing and open to every caller. A forged pin can now only name an agent the
definitions have and the caller reaches, where a forged copy could define one. A paused
turn records the agent's own file with the rest of what it was built from.
*(2026-11-02.)*

**Reversed: a session runs one agent. Every call names the agent it runs.** A session
kept the name of its first turn's agent, ran it for a later request naming none, refused
one naming another, and answered only callers who reached it. That made an agent the
session's owner, which kingfisher cannot know: who may use a conversation is the
deployment's knowledge, settled before it calls (*Who may continue a session is the
caller's to decide*). So every `Request` and `Resume` names its agent, refused without
one as a first turn always was, and a turn runs that agent on the whole conversation,
whichever agents made it. The agent is looked up at the top of the turn, before the
session is marked, claimed or written to, so a caller refused it leaves nothing there,
as *A turn checks who is calling before it touches the session* asks; the check that
entry describes is now on the agent the request names. A resume naming none is the one
refused later, under the claim, by its pause: `paused.jsonl` records the agent whose graph
the checkpoint fits, and the refusal names it. Nothing writes `.harness/agent.yaml` or
reads it, so an older session's copy decides nothing, and a scoped `sessions()` narrows by
datazone alone. **The cost, taken:** a second agent is handed a history made under
another prompt, perhaps another model, with calls to tools it may not have. Measured on
MiniMax-M3, five sessions whose first turn listed and read a file and whose second, on an
agent with neither tool, was asked to check it again: every second turn was accepted,
two with no tools defined at all. In 4 of 5 the agent called a tool it lacked, was told
it is not available, and answered from the history at one model call's cost; one said it
had re-checked a file it never read. **Not taken:** a session answering only callers who reach every agent that ran in it,
which is the pin again under another name. *(2026-11-03.)*

**A turn is told which tools the conversation shows called that it does not offer.** A
second agent handed the first one's calls made them again. On MiniMax-M3, five sessions
whose second turn, on an agent with neither `ls` nor `read_file`, was asked to check a
file the first turn had read: 4 of 5 called a tool they lacked, each refused at a model
call's cost. With `Not available on this turn: ls, read_file.` in the turn's message, 0 of
5 did. Names alone, as the inputs line is, and only the tools the history shows called,
which are the ones a model reaches for; in the message, not the system prompt, for that
line's reason. Nothing is said where nothing narrows the turn's tools or the caller built
the graph, since there is nothing to compare. **Not mended by it:** a turn saying it had
re-checked what it could not, 1 of 5 before and 2 of 5 after. That is conduct, and the line
states only the fact. *(2026-11-03.)*

**A turn's message offers the scratchpad only to an agent that can write there.** Every
message ended on `/scratchpad/ is yours to work in (from the shell, scratchpad).`, to an
agent with no shell and no file tool too. On MiniMax-M3.1-Flash, an agent granted `eval`
and one data tool spent a program searching `globalThis` for a shell in 2 runs of 8, and
in 3 explained in its answer why it wrote no file. So the line goes whole to an agent
holding `execute`; without its shell half, which spells the folder as the shell does, to
one holding `write_file` or `edit_file` alone, the tools memory is saved with; and to no
other. Not to the readers either, unmeasured: the line invites a write they cannot make.
`eval` does not count, since a program calls only the file tools the turn grants, nor an
offered tool, which may take no path. A turn granted everything, or on a graph the caller
built, is told as before. The shorter line is a piece of its own,
`turn/scratchpad_file_tools`, so a deployment that reworded `turn/scratchpad` keeps its
wording wherever it was sent before. In the message still: told only in the system
prompt, the agent passed the virtual path to `execute` 4 times in 10 (*The three
lifetimes*, above). *(2026-12-08.)*

**A turn tells a session another turn used by its conversation.** A refusal after the
claim deletes a session this request made, and a listing that missed a session makes
one already used look made; any pin found under the claim said otherwise (#1122). With
the agent's pin gone the turn log says it, beside the datazone pin: only a turn holding
the claim writes it, and the turn reads it under the claim anyway, so it costs no read.
Any line says it, not a conversation: a session rewound to `START` holds turns and an
empty one. A session whose only turns ended before their first step left no log and is
still taken for one made; it holds no more than their inputs, which a caller can send
again. *(2026-11-03.)*

**Reversed: a session answers only callers in its datazones. A session is open to
whoever holds its id.** A session kept the datazones of its first zoned turn in
`.harness/datazone` and answered only callers in exactly those (*A session keeps the
datazone of its first zoned turn*), and `session()` and `sessions()` took a caller to
narrow by. Both decided whose a session is, which kingfisher cannot know: the deployment
settles that before it calls (*Who may continue a session is the caller's to decide*).
So `session()` checks no caller and `sessions()` lists every session, neither taking
`source_ids`, `datazone` or `extra_datazones`; nothing writes or reads the datazone pin;
and a turn's datazone decides the tools it is handed and nothing about the session. The
check *A turn checks who is calling before it touches the session* describes is now the
one on the agent the request names. `kingfisher artifact` and `result` take no `--as`,
and `decide` with nothing to answer refuses one, as it refuses an `--agent` it would not
use. The turn log alone now says another turn used a session the listing missed.
**The cost, taken:** what a finance turn's tools returned is read, and the session
carried on, by whoever holds its id, from any datazone; keeping an id from callers who
should not have it is the deployment's. *(2026-11-04.)*

**The claim moving in deleted `_discard_dead_claims` outright.** It existed because a claim
could outlive the session it named; one inside that session cannot. The cost is that a
sweep tries each session's claim in turn rather than reading every claim from one
listing. The claim is on the session's backend now; see *A session is its backend*.

**A constant's property and a constant's wiring need separate rules.**
`claim_stale_after` is the turn deadline plus the longest model timeout, so a claim
outlives the window a turn stops *in*, and a rule held that by supplying the constant at
every call -- which says nothing of whether a turn passes it. Measured on 2026-10-11:
reinstating the original bug at the turn's call site, `stale_after=cfg.turn_timeout_s`,
left all 2,546 tests green, while the same mutation at `Disposal` reddens
`test_retention_and_claim_agree_on_when_a_claim_went_stale`. The wiring is now watched at
the `claim` seam rather than raced, and the rule asserts the two numbers *differ*: they
were once the same, and a rule comparing against either would have passed then.
*(2026-10-11, from an architecture review.)*

**A turn's bound runs from its claim, not from the end of its setup.** The claim goes stale
counting from when it is taken, and the deadline was set once setup had built the graph, so
setup came out of the superstep's margin that `claim_stale_after` adds -- which that margin
was not sized for. Reproduced with a `TurnInstructions` that took 121 s at
`turn_timeout_s=2`: the next turn took the session over while the first was inside its
bound, was told a turn had died, and the first one's record was refused. Kingfisher's own
setup measured 0.03 to 0.6 s; what can take long is a deployment's hook with no timeout --
a memory store, a `Sessions`, the instruction hooks, a middleware factory. **Not taken:**
starting the claim's clock at the deadline, which needs a renewal on the `Sessions` port
that every implementation would have to add. The cost is the setup, out of the turn's
own time. *(2026-11-11, measured before it was built.)*

**The grace period has to cover a shell command, not a model call alone.** It added the
longest model timeout, and `execution_timeout_s` bounds a superstep exactly as a model's
`timeout_s` does: the deadline is read between stream chunks, so a turn out of time runs
on to the end of whichever chunk straddles it, whether a model or a command produced it.
With both at their 120s default the sum was right by coincidence -- raised for a build
or a test suite, the reason anyone touches it, the overlap came back. Measured on
2026-10-20: a 6s command under a 1s turn and a 1s model timeout let a second caller take
the session 3.0s into a turn that ran to 6.0s. The constant now takes the longest of
every bound on a superstep, and the fixture's own numbers hold neither half of that
`max` -- its longest model timeout is the `ModelProfile` default it falls back to, so
the rule builds a config per case and keeps the other bound beside it as the control.
*(2026-10-20, from an architecture review.)*

**The tail past the stop needs no term of its own, and that is now measured rather than
assumed.** What a turn does once its graph loop ends -- emit the result, write the
ledger and the turn log, walk the session for artifacts, let the claim go -- was
accepted in the docstring as milliseconds against a bound in minutes, with nothing
driving it. Measured on 2026-10-20: 0.6ms for a turn that left nothing, 764ms for one
that left 5,000 artifacts and said 20,000 things, and between 0.2ms and 76ms of setup
between the claim being taken and the deadline being set. The window does therefore
close that much -- setup plus the tail, under a second -- before the last moment a turn
can still be releasing, since the claim is timed from when it was taken and the deadline
from the end of setup. Left rather than padded: any term for it would be a guessed
constant where the rest are derived, and what would make it matter is a longer tail
rather than a longer turn. Flushing each save to the drive added to it, and was measured
again on 2026-11-12 on macOS: eight full flushes a turn, a turn's median from 29 ms to
66 ms and 111 ms at most, still under a second. *(2026-10-20, 2026-11-12.)*

**A sweep that removes nothing says which reason spared each session.** `expired` folds a
busy session into `kept`, so `reap` blamed the age for a session `kingfisher sessions`
printed as hours idle, and sent the reader to a shorter `--older-than`, which no age can
help: none sweeps a session a turn is running in. `SweepPlan` and `SweepResult` carry the
busy count, the difference between the two `expired` calls `Disposal` already makes. Three
sentences rather than one, because three things can be true: every survivor is busy, some
are and the rest too young, or the age decided -- the control, held by the existing rule
about which age is named. *(2026-10-11, from an architecture review. The age went on
2026-11-01, and `busy` with it: one reason is left, and `kept` counts it. `SweepPlan` went
on 2026-11-05: a sweep takes each claim without asking `held` first, and a refused claim
is what `kept` counts.)*

**A follow-up to a session that is gone is not refused; the caller asks first.** A turn
naming a session that is not there makes it, so one swept or deleted between two turns
comes back under its id empty, with nothing in the result to say so: probed on
2026-11-01, the second turn of a swept session ended `end_turn` with none of the first
in what the model was sent. A `Request(continues=True)` refusing an absent session was
agreed and then not built, because `kf.session(session_id)` already answers it -- `None`,
and nothing made -- and a client continuing a conversation knows it is doing so. The flag
would have closed only the moment between that call and the turn's own listing, against
a sweep that runs only when someone runs it. *(2026-11-01.)*

**A delete refuses a session a turn holds, as a sweep spares one.** `Session.delete` and
`run(delete_session=True)` deleted without the claim, so a caller deleting a chat while its
agent answered removed the files under the running turn. Both take the claim on `reap`'s
path now, and a held session answers `SessionBusyError`: refused rather than waited for,
which would hold the caller as long as the turn. A stale claim is a dead turn's, taken over
as a sweep takes it. `run(delete_session=True)` has given its claim back by the time it
deletes, so it claims again: a turn that took the session in between keeps it, and the run
says so on `deletion_failure` rather than raising, since its answer is worth keeping. **The
cost, taken:** `kingfisher reap --session` removed a session a turn still held, its help
saying the turn would not survive; it is refused too, and a dead turn's session goes once
its claim is stale -- or at once, named with `--force`, which `Session.delete(force=True)`
backs by taking any claim as stale. Kept off `--all`, so forcing is always an operator
naming the one session whose turn they know died. **Not taken:** keeping the turn's claim through its ending into the
delete, which puts a delete in the ending `stream` shares, where a caller closing early
must not delete. *(2026-11-11.)*

**No migration and no fallback reader.** The failure a fallback would paper over is
silence rather than breakage: a pin the new code cannot find means a session re-pins and
may change agent mid-conversation, and a transcript read from the new path comes back
empty. A fallback also has no forcing function to be removed. The workspace marker was
given a layout version to make an old workspace loud, refusing on what was left rather
than on the number, since an operator who deleted everything listed was otherwise still
refused, and deleting the marker made the workspace read as new. *(2026-10-06.)*

*Reversed: the version went as well, and nothing refuses an older workspace now.* The
number would have ratcheted on every change to a layout reshaped week to week, and the
state it protected is disposable: a conversation, a pin and some files, none meant to
outlive the shape it was written in. `MARKER_TEXT` is a bare identity line nothing reads,
and `ensure_layout` neither refuses an old workspace nor rewrites its marker. What this
gives up is that loudness; the replacement, once workspaces outlive config churn, is a
fingerprint of the configurable names in the marker and a mismatch refused. *(2026-10-15,
#756.)*

**`KINGFISHER_STATE_DIR` and `KINGFISHER_SCRATCH_DIR` are gone.** Scratch first:
per-session and relocatable are not both expressible, because `session_bytes` counts one
directory and anywhere else is a cost the quota cannot see. Then state, left holding one
generated file. Neither was set anywhere -- `.env.example` had both commented out -- and
`doctor` names each as retired. *(2026-09-08, `a-session-owns-what-it-costs.md`.)*

*Not set anywhere, but still read in one place.* The integration driver read
`cfg.state_dir` on the last lines of a smoke run, which only a live model call reaches, in
a tree where `ty` ignored unresolved attributes under `tests/**` -- so every smoke run
finished its turn and then raised. The copy was dropped, not moved: nothing read it, and
the pass/fail signal was always `check_result`. `test_a_smoke_run_reaches_its_end` drives
those lines without a model. The `ty` override was narrowed to test modules, where all 55
findings it hid were, and `evals/`, which the driver imports, was brought into both `ty`
and CI's `ruff`; `test_ty_exempts_test_modules_and_nothing_else_under_tests` and
`test_every_directory_holding_python_is_type_checked` keep it so. *(2026-09-16.)*

**Containerise and use a sized tmpfs; do not adopt mirage for the filesystem.** That was
*Nothing at rest*'s closing recommendation and what shipped. A tmpfs inside a container
gives memory-backed files that are *real paths* -- any program opens them -- with a size
limit the kernel enforces, and no library, driver or version risk. Mirage was measured
rather than argued about, and `findings.md` carries what it does. What it would still be
good for is the question that exploration set aside: S3, Drive and Postgres mounted as
paths, which kingfisher has no story for and which is a far smaller change than replacing
the filesystem. *(N11, N13 to N16, N20 and N22 built through 2026-09-01. All from
`nothing-at-rest-on-this-machine.md`, removed 2026-09-04.)*

**`run(delete_session=True)` reports a deletion that failed, on the result.**
`RunResult.deletion_failure` carries the reason: on the result rather than logged, because
the caller asked for the deletion in the same call and looks there for how the turn went;
and rather than raised, because the turn finished and its answer is worth keeping. A turn
stopped at a bound keeps its session on purpose and leaves the field empty -- `stop_reason`
says why. *(2026-09-15.)*

**A turn whose record fails still hands back its answer, on the result.** A full disk at
the ending raised out of the turn, so a finished turn's answer was lost, and no event
carries its text before `finished`. `RunResult.keep_failure` says what was not kept, as
`deletion_failure` says what was not deleted, and for the same reason: the turn finished
and its answer is worth keeping. Only `OSError`, which a backend refusing a write raises;
anything else is a bug and keeps its traceback. A resume needs nothing more: its pause was
taken before its approved calls ran, so the retry this invites is refused. *(2026-11-02.)*

**`/memory` lasts as long as its session, and the prompt says so.** `/memory` is deleted
with its session, so a prompt telling the agent to record what "would change how a future
session works" had it writing for a reader who never arrives. It says *later turns of this
conversation*, the lifetime `/outputs` has. Memory shared between sessions is a separate
design, not made: `docs/design/2026-09-10-a-mount-kingfisher-can-name.md` leaves `/memory`
off a shared mount because a per-caller route on shared storage "needs a tenancy argument
that has not been made". Since 2026-10-26 it goes back in exactly when a `MemoryStore` is
wired and names the turn's user, which is when it is true. *(2026-10-07.)*

**A caller reads a session's memory, and forgets one entry, through its `Session`.**
`memory()` answers the entries and `forget(entry_id)` removes one with the lines
continuing it, each with an `a` twin, because being able to say "forget this" is what
makes remembering acceptable. `memory()` numbers an unnumbered line in what it answers
and writes nothing back: it takes no claim, and a write without one could land over a
turn's. The id it shows is the one the next numbering writes, since numbering is
deterministic, and `forget` numbers and drops in one write, so a caller forgets by the id
it was shown. `forget` takes the claim, as `reap` does, rather than asking `held`: a turn
claiming between the ask and the write reads the entry at its start and may write it back,
and would report the forget as its own removal. A held session answers
`SessionBusyError`, and an id the file does not hold a `MemoryEntryError` naming the ids
it does, since a mistyped id ignored looks like a forget that worked. Neither asks whether
memory is on: with it off the file is read as it stands. *(2026-10-26.)* *Since
2026-10-27, with a user's store wired, the deployment forgets in its store, through its
own `apply` with the entry removed, and every session's next turn loads the list without
it; `forget` edits only the session's copy, which that load replaces. **Not taken:**
`forget` handed a key, or the request's `context` to ask `key` with, which is a second
door to a store the deployment already holds, and one called without either still edits
only the copy.*

**Memory is entries kingfisher numbers, and a turn reports what it did to them.** The
memory file had no shape, so nothing could say what a turn changed in it: the turn's file
list names what is present, and the file always is. Now each line led by `- ` is an
entry, and a turn numbers any without an id -- `- [m4] Likes EUR`, after the highest id
there, so a number is never reused -- once at its start, before the graph reads the file,
and once at its end. The turn compares the two readings by id and reports what was
added, changed and removed as `memory_updated` and in `RunResult.memory`. Compared rather
than taken from tool calls, so a write through the shell counts; numbered at the start as
well, or a line written before the turn would read as added by it. The agent writes a bare
line and never an id, so two entries cannot share one; one written twice keeps its first
and the second is numbered afresh. Headings and prose stay as they are and are not
entries. With memory off the file is neither read nor rewritten. The writer, `forget` and
a user's store all read these ids. *(2026-10-26.)*

**A memory writer curates the entries, and no saved entry may hold a value of the
request's `context`.** Left to the agent, memory is the notes it chose to take mid-task,
never merged or trimmed, and a fact said before a summary is gone once the summary
replaces it. So where memory is on, a turn's end makes one model call -- on
`models.yaml`'s `memory_writer:`, else the agent's own model, held to the endpoints the
caller may reach -- given the entries and what was said since it last ran, and saves the
whole list it answers with. It runs on a turn whose conversation was summarised and
otherwise every `KINGFISHER_MEMORY_EVERY` turns, 4 by default; never on a turn that
failed; and before the start-and-end comparison, so its changes are reported as
`memory_updated` with the agent's. It is shown the caller's task, the agent's replies and
the names of the tools it called, and nothing else: no tool result, no system message, no
turn text, and not the note or kingfisher's lines after the task, since what a turn tells
the agent is where who the user is comes from. What was said is collected from each
turn's own state into `/.harness/memory_writer.jsonl` as the turn ends, so the messages a
summary drops reach the writer from the state that still holds them rather than parsed
back out of deepagents' history file. A run reads that collection once, kept or not: kept
on failure it would grow until the call itself could not be made.

An answer over 40 entries or 6,000 characters, one that is not a list, or a failed call
leaves the memory as it was, and `memory_not_updated` says why; the turn still succeeds.
An id the answer gives that the list did not hold is read as none, and a new entry is
numbered past the highest id the list held, so a dropped id is never handed to something
else. The answer replaces every entry and whatever sat among them; what sat above the
first entry stays.

Then every entry is compared with the values of the request's `context`, ignoring case and
skipping values under four characters, and one holding a value is taken out and reported
as `dropped` -- on every turn with memory on, before the writer is shown the list and
again after it answers, so the agent's own saves pass it too. This is the enforcement
*Nor does it keep who the user is* declined as "matching free text": told not to save the
user's team, a model saved it, and a harmless repeat of a context value is the price.
The claim is held a model timeout longer where memory is on, since the writer's call
follows the turn's last superstep. *(2026-10-26.)* *The default went from 2 to 4 on
2026-10-27, measured on MiniMax over 46 turns and 18 writer calls. The call is cheap: on
M3 a median of 2 seconds, about 800 tokens in and 110 out, where M2.5 took twice as long
and wrote twice as much. Every answer kept the format, the longest list 7 entries. What
it costs is the cache. The turn after memory changed kept about 2,770 of 10,500 input
tokens cached, where with memory off every turn kept nearly all, so on MiniMax the
breakpoint ahead of the memory block saves little; the writer changed memory on every run,
so at 2 about half the turns paid it. At 4 half as many do, and a fact is not late to the
conversation it was said in, which still carries it; with a store, the user's other
conversations have it a few turns later. The summariser is no trigger on M3, which
summarises at 850,000 tokens; M2.5 does at 170,000. A store's load costs nothing on a
turn whose memory is unchanged: that turn kept its cache. The check's price was sharper
than a harmless repeat once: M2.5 wrote the user's team and their reporting currency as
one entry, and the currency went with the team.*

**The guidelines deepagents appends after it say the same, because they are
kingfisher's.** deepagents' `MEMORY_SYSTEM_PROMPT`, straight after kingfisher's section,
called each correction "a chance to improve permanently" and told the agent to skip what is
"irrelevant in future conversations". `prompts/memory_guidelines.md` is that template with
five lines changed; the rest is still the library's. `create_deep_agent` takes no argument
for the template, but merges middleware by name, in place, so `build_agent` keeps
`memory=` and passes a `MemoryMiddleware` of its own carrying it, which takes deepagents'
slot. Measured by driving a real build with a recording `ChatAnthropic`, sync and async:
the stack unchanged, `MemoryMiddleware` last after `AnthropicPromptCachingMiddleware`, and
two cache breakpoints as before, one on the static prompt and one on the memory block.

Two other ways were measured and not taken. `system_prompt=None` appends nothing, so the
memory file stops reaching the model too, and putting it back is the middleware written
again. A `MemoryMiddleware` passed *instead of* `memory=` lands ahead of
`AnthropicPromptCachingMiddleware` with one breakpoint where there were two, so every edit
to the memory file costs the whole prompt its cache.
`test_the_memory_guidelines_promise_nothing_past_the_session` reads deepagents' template
off the library and fails if a line kingfisher's copy leaves out reaches the model; it
cannot catch "permanently" written back into kingfisher's own copy, which a test could only
match as a phrase. `test_the_memory_block_keeps_a_cache_breakpoint_of_its_own` holds the
slot. *(2026-10-07.)* *Since 2026-10-26 the template is `prompts/memory.md`, kingfisher's
throughout and the whole of what the agent is told about memory: where it was loaded from,
that it lasts for later turns of this conversation, how to save where a save tool is held,
the trust rules word for word, and the rule against keeping credentials or who the user
is. deepagents' advice on when to save and what learning means, its asking for
information, which told an agent nobody was watching to ask the user, and its examples
went with the section in the static prompt that said what memory is for: what to keep is
the deployment's to say. `test_the_memory_block_says_memory_lasts_only_this_conversation`
now does fail on "future" written back. Measured on MiniMax-M3, ten turns each of a user
stating a convention: the old guidelines saved it 2 times in 10, this block 0 in 10, and
this block with one line in the deployment's `INSTRUCTIONS.md` saying to save conventions
4 in 10; every one of the 30 answers applied the convention, which the conversation goes
on carrying until it is summarised. A turn with nothing to keep saved nothing either way,
and the smoke passed 3 of 3 both ways.*

**Nor does it keep who the user is.** deepagents' first example saved a user's email
address, and two of its bullets offered email addresses as what to remember. A deployment
telling its agent who the user is wants that read and not kept: memory is a file in the
session, sent on every later call and summarised with the rest. The example now saves a
stated convention, the bullets name a channel and a table, and the "do not record" list
names identifying details beside credentials. Wording, not enforcement: scrubbing known
values out of what is saved would be matching free text. *(2026-10-23.)* *The examples and
lists went on 2026-10-26; the rule stayed, said as what saving does -- what is saved is sent
on every later call and handed back with the turn's files -- since that is what makes it
kingfisher's to say rather than a deployment's.*

**A user's memory is the deployment's store, and the session's file a copy of it.** With
a `MemoryStore` wired as `memory_store=`, a turn's start asks it whose memory this is,
`key(caller)`, and writes that user's entries into `/memory/AGENTS.md` before the start's
numbering reads the file, so they are the baseline the turn's changes are counted from
and another session's saves arrive on the next turn. The end hands the store only what
changed, `apply(key, changes)`, and writes back what it answers. The tenancy argument the
mount design asked for is that the key is the deployment's, chosen from who the caller
says the user is: kingfisher reads no part of it. **Not taken: keying on source ids**,
which say what a caller may reach, so two people holding one grant would share a memory.
**Not taken: saving the whole list**, which drops what another session of the user saved
since this one loaded; merged by id, both keep theirs. A request naming no user keeps
session memory and says so, `memory_unkeyed`, since refusing would make a user id a
requirement of every request. A store that raises never fails the turn, which keeps the
session's copy and reports `memory_store_failed`; a failed load still applies the turn's
changes at its end, because the copy the last turn wrote carries the user's ids. Admitted
as a hook by the three rules: it needs the turn's start and end, where only kingfisher
numbers memory, and holds deployment-wide; no existing hook is near it. The command takes
no plugins, so it keeps session memory. Off, or declined by an agent, the store is never
asked. *(2026-10-26.)*

**A session id is one path segment, checked where it becomes a path.** Nothing checked it,
and every path built from an id joined it on as given. Measured: `..` laid a session out in
the workspace's own folder, an absolute id laid one out wherever it pointed, and deleting
`""` removed every session and reported success. So `session_dir` refuses it rather than
any one door: a door is one caller, and every path built from an id is built there.

**One segment means one visible entry in a directory**: not empty, not starting with `.`,
and holding neither `/` nor NUL. Not hidden, because the macOS profile guards `.harness` in
every session and a session of that name could not write its files. `\` was weighed and is
allowed: Windows and URL parsers read it as `/`, but POSIX allows it in a folder name, and
refused, such a session was listed and never opened, and `reap`, which opens each expired
session to ask whether a turn holds it, raised there and swept nothing. A rule narrower
than the filesystem's names makes sessions nothing can remove; covering Windows would take
`:` and its reserved names too, for a host no fence of kingfisher's runs on.

**The refusal is `UnknownSessionError`.** Every caller already handles it -- the command
line reports it among its `REFUSALS`, and a deployment mapping it to a 404 needs nothing
new -- where a `ValueError` would be a second way of saying "no such session" for each to
learn. The rule is `names_a_session`, apart from the refusal, so the listing is held to it
too. *(2026-10-07.)*

**`/data` is `/inputs` and `/derived` is `/outputs`.** The agent knows a folder by little
more than its name: "data" did not say its files were the caller's and not to be written,
and "derived" did not say what goes there is handed back; `inputs` and `outputs` say which
way files go. `/memory` keeps its name. The folder on disk moved with the route, because
the agent reaches both, and a route renamed over a folder left as it was would break the
path table's one rule, the route's name under the session root. Artifact names follow, as paths in the session. The
shell's guard on the inputs folder and the upload into it name one constant, and a test
finds where an upload landed rather than naming the folder: a name spelt by hand beside the
constant would have left a caller's inputs writable to the shell. *(2026-10-07.)*

**The names a caller writes follow the folder.** `data` was kept when the two fields merged
because it named where a caller's files land, and by that reason the folder's new name
carries over: `kingfisher run --input`, `Request.inputs` and the `inputs_placed` event,
with the per-session meaning `data` had, not the per-turn one from before the merge. The
names inside follow, so the folder and what guards it are spelled one way: `place_inputs`,
`InputsPlacement`, `InputsError`, `InputsBackend`, `protect_inputs` and `writable_inputs`.
No alias keeps the old names: it would be two names for one thing again, which is what the
merge removed. *(2026-10-07.)*

**A workspace can hold one session.** Some services make a workspace *be* a session, and
`KINGFISHER_SESSION_ID` said so: a request naming no id ran in it, any other id was refused
as unissued, and it was listed before any turn, since it existed by configuration. A
setting rather than an argument, because the default sessions object serves every
workspace a process opens and is handed the `Config` on every call; and read in
`_session_for`, where an id was minted, rather than asked of the backends, which would
have been a port method every deployment's own had to grow for one field. *Not a reversal
of "Session ids are issued, not accepted"* (2026-08-16): the deployment issued the one id.
*(2026-10-07.)*

**Reversed: the one session has a folder of its own, and the setting pins a process rather
than a workspace.** First built, the session was `<workspace>/sessions` itself, and the
missing level cost a special case each: a delete had to empty a mountpoint rather than
remove it; the macOS profile's `.harness` pattern missed `sessions/.harness`, leaving the
pin, the conversation and a paused turn writable to the shell; a restart with the id
changed carried the new id on the old session's conversation, so the id needed a record;
and a workspace used both ways had to be refused at startup. With the definitions in a
folder of their own, the workspace is only what sessions make, and one process per session
can share it, each listing and reaping its own. So the session is in `sessions/<id>/` like
any other, and the startup check and the record went. *(2026-10-13.)*

**Removed: the setting.** Once a request names its session and one naming none runs in
`default`, `KINGFISHER_SESSION_ID` had nothing left to do. It is refused at startup if still
set, in the table that refuses the store settings: ignored, a deployment's no-id requests
would land in `default` instead of the session it chose. *(2026-10-14.)*

**What keeps the shell from making a folder the listing would read as a session is
`_sessions_denial`'s node deny, not the folder rule's optional segment.** The folder rule
matched `sessions/<folder>` as well as `sessions/*/<folder>`, through an optional session
segment, which was redundant -- creating or renaming anything directly under `sessions/` is
a write against that node, which `_sessions_denial` refuses for every name at once -- and
collided: `inputs` is a legal session id, so a session called `inputs` had its whole tree
denied and every command in it failed with `Operation not permitted`, saying nothing, and
the id comes from the request. The segment is required now, and
`test_the_shell_cannot_leave_a_folder_the_listing_would_read_as_a_session` drives the node
deny over `inputs`, `.harness` and a name no rule mentions, so the half that remains is held
by what actually holds it. *(2026-10-15, from an architecture review.)*

**deepagents' own files are kept in the scratchpad.** deepagents writes unasked what its
summarizer replaced, and a user message too long to send, under `conversation_history/`,
and on a refusal for length clearing could not answer or a request still over the input
budget once summarised, the latest batch's results under `large_tool_results/`. Until
2026-10-21 it also evicted a tool result over about 80,000
characters there, which is off now that kingfisher saves every result itself. Both
hang off
`CompositeBackend.artifacts_root`, which defaults to `/`, so they sat at the session root,
in no folder the layout names and never returned. `WorkspaceScopedBackend` passes the
layout's scratchpad route as `artifacts_root`: they are the agent's working material,
returned to nobody, where `/outputs` would have handed every evicted result to the caller. `session.md` names the history folder, because the agent searches
there; a summariser's copy is read through the stub that names it.
`test_the_prompt_names_the_folder_deepagents_writes_on_its_own` reads the root off the
backend, so a rename cannot leave the line behind.

*One setting, and one condition on it.* deepagents reads `artifacts_root` only off a
`CompositeBackend` -- `FilesystemMiddleware` and `SummarizationMiddleware` ask `isinstance`
and fall back to `/` -- so a deployment's own backend has it by subclassing
`WorkspaceScopedBackend` or returning what `backend_at` built, and a `CompositeBackend`
assembled from nothing is back at `/`. The contract kit's `offloads_in_the_scratchpad`
checks it the way deepagents reads it, and is not refused at startup: it finds a folder in
the wrong place whose stub still names the right path, and refusing a working deployment
over that costs more than the folder. The Landlock fence grants a session's folders and
never the session itself, so the shell can write these where it could not write the
root-level ones; they are working material nothing kingfisher reads back trusts, so that is
accepted rather than fenced. *No migration*: an older session keeps its root-level folders
until it is reaped. *(2026-10-11.)*
*Since 2026-11-14 deepagents' writes to the two are refused, whatever the root: see* The
conversation a summary replaced is kingfisher's to keep. *`artifacts_root` still decides
where the refused folders are.*

**A save outside every folder of the session is refused.** A file saved at the top of a
session, or in a folder the layout does not name, is handed back to nobody, and the tool
that saved it says it succeeded. Measured first under the default layout -- 68 file-tool
saves over 21 turns, none outside the folders -- it was not built. Then, with `outputs`
renamed to `results`, 3 of 4 subagents handed a request word for word saved their
deliverables to an `/outputs` they made up, and the turn reported none of them. Telling
subagents the session's folders brought that to none in four, but a stray is silent when
it happens, and a refusal costs a call only where the file would have been lost.

`BuiltinToolsMiddleware` refuses a `write_file` or `edit_file` whose top folder is none
the layout names and none the backend mounts, on every graph, naming where the file
belongs; a mount is a folder a deployment gives, so its saves go through. `PermittedBackend`
refuses the same saves to a tool handed the backend, from the same check (`strays`). A
host path is left to the backend's refusal, which names the virtual path meant. Not a deny
rule: deepagents refuses a rule outside every route on a backend that runs a shell, and
`/outputs` and `/scratchpad` are the shell's, unrouted.

The file tools alone were not enough. Told to save at exactly `/cleaned.csv`, a model
refused by `write_file` wrote to the scratchpad and `cp`'d both files to the top through
the shell, 2 turns of 2, handing back neither; one answer said the files were where
asked. Only Landlock denied the shell the session's top. So bubblewrap binds the session
read-only beneath its folders, and the macOS profile denies whatever sits directly in a
session (`_session_top_denial`), which also stops a folder being renamed away. Rerun, 2
turns of 2 saved to `/outputs`, were handed back both files, and said they had not put
them where asked. Told only "save as `/cleaned.csv`", 3 turns of 3 chose `/outputs`
themselves and were refused nothing. The cost is Landlock's: no fence lets the shell
write into the directory it starts in. An unfenced shell can still save anywhere, and
that is accepted. *(2026-10-22.)*

**A path spelling one of the session's folders in other capitals is refused, by name.**
The deny rules and the composite's routes match a path exactly, so on a case-insensitive
volume -- macOS's default -- `/.HARNESS/secret.txt` matched neither, fell to the default
backend rooted at the session, and opened the real `.harness`; `/scratchpad/TOOL_RESULTS/`
wrote and rewrote saved results, and a tool's `PermittedBackend` and `on_this_host` let
it through the same way. `miscased` compares the path's leading folders, case-folded,
with every route the layout names and every folder the backend mounts, and the file
tools and `PermittedBackend` refuse a path that matches one only in other capitals,
naming the spelling that is. **By name, not by asking the disk:** whether a volume folds
case is the disk's to say per folder, and an answer read from it would be one more
lookup for every path a tool is handed. Refusing by name costs nothing where the disk
does not fold, since `/.HARNESS` names a folder that is not there. Only the session's
own folders: a file the agent names inside one is its to spell. *Casefolding the rules*
was the other way, and the rules are deepagents' matcher: folding them means a second one
kept beside it, which `PermittedBackend` was built on deepagents' helpers to avoid.
*(2026-10-23, from a code review.)*

## Wiring a store

`SessionStore` and `SessionRoot` were reversed on 2026-09-30 -- the backend is where a
session is, under *A session is its backend*. What stays here is why they were built,
and what outlived them.

**The session directory is the backend root**, and housekeeping is off the request path.
A caller's files are placed in `/inputs` on every turn that brings them, replacing any of
the same name, and what a turn wrote comes back as a list of names.
*(2026-08-16, `session-scoped-api.md`, `durable-session-data.md`.)*

**A deployment names its store in a setting; it does not pass an object.** Passing an
object reaches only a construction site the deployment controls, and the command builds
its own `Kingfisher` with nowhere to point it. The library half went on 2026-09-30 --
`Kingfisher` takes its sessions as an argument -- and the setting stayed for the command,
which alone reads `KINGFISHER_SESSIONS` (*Sessions are always named*).

**A zero-argument factory, not a class and not an instance.** `module:name`, the string
`WireFormat.chat_class` uses. Kingfisher does not know whether a store wants a bucket, a
DSN or a pool, so the factory reads its own configuration; a URL grammar for stores
kingfisher knows nothing about ages worst, and a ready-made instance moves construction
to import time, where "cannot reach the bucket" arrives as an `ImportError` from a module
nobody was reading.

**What is checked is the name, not the building.** A spec that will not parse, a module
that will not import, a missing attribute, a result of the wrong shape: `ConfigError`,
naming the setting. A factory raising its *own* exception passes through untouched -- that
is the deployment's code failing at its own job, in a type their handling may know, and
`built_from_setting` is on the traceback saying which setting reached it.

**Two settings naming one thing are refused at startup, not resolved by precedence**, on
the record so a config assembled in Python obeys it too. Preferring one silently leaves
sessions where the deployment stopped meaning to keep them. Written for the two store
settings, both since removed.

**Environment variables, never a workspace file.** Measured: `writable_roots` returned the
whole workspace, carving out only `skills/`, so `models.yaml` and every definition folder
were writable by the agent's shell -- and a file the agent could edit is not a boundary.
Definitions are fenced now, but only under the fences kingfisher applies; under `off` or
`external` a file is whatever the deployment makes it. The agent cannot reach environment
variables at all: its shell gets an allowlist of five plus `KINGFISHER_SKILLS` and
`KINGFISHER_SESSION_ROOT`. This is why a store as a workspace *asset* is closed rather
than deferred -- the middleware decision again, one object further in.

**A port a deployment can name gets a runnable contract.** A setting inviting an
implementation with no way to check it is worse than no setting, and the parts easiest to
get wrong matter most: the first kit found the port's security question -- whether a
session id is known -- with no test anywhere, and a store answering `True` for every id
passed 2,255 other tests while letting a caller resume a session they invented. Each check
raises `AssertionError` with the whole story, never a bare `assert`, which `python -O`
strips. They are `tests/checks/runner.py`, `backend.py` and `sessions.py`: kingfisher holds
its own implementations to them, and a deployment writing its own copies them.

**Reversed 2026-10-16: the kit shipped in the library**, as `kingfisher.testing`, importing
no test framework so `pip install kingfisher` gained no test dependency. It left because
the runtime package carried test code and the public API named tuples of functions. What
each check holds is written on the interface it is about, and the two that only look
stayed in the core as `refuse_unusable_backend`. *(`core-and-plugins.md`.)*

**The backend stays kingfisher's, and a store as a workspace asset is refused.** *(The
first half was reversed on 2026-09-15, below; the refusal stands.)* The backend is not
"where files live": it fences every shell command, refuses host paths, and its route table
is what makes `read_only_permissions` legal -- deepagents refuses `permissions=` on a
backend that executes unless every rule is route-scoped. Routing inputs to a store would
break what `plugins/sessions/prompts/shell_here.md` tells the model, *"nothing in the
workspace is out of the shell's reach"*, leaving the agent able to read its inputs and
unable to run anything over them. Object storage reaches a session as a mount at
`<workspace>/sessions`, or through a deployment's own `Sessions`.

**What the agent addresses is a table in `kingfisher.core.layout`.** One entry per path:
whether the composite mounts it, which scope denies writes under it, whether its members
are generated per catalogue. `plugins.sessions.backend` turns the entries into mounts and
`core.agent.assembly` the scopes into deny rules. It exists because one route was three
facts in two modules -- a path constant, a mount in a dict literal, and a
`FilesystemPermission` typing the path again -- which must agree, since
`FilesystemMiddleware` refuses `permissions=` unless every rule is scoped to a route, and
nothing made them agree but care, with the failure arriving at a turn. The leaves are
named once and everything is composed from them: a second spelling is how two halves of a
layout drift apart. *(2026-09-07.)*

**Writability hangs on a scope, not on a route.** `/skills/**` is one rule covering the
catalogue and every bundle's mount; a rule per route would grow a deployment's permission
list with its bundles, protecting nothing more.

**Agreed as "a test ties them" and built one step stronger, because a rule refused the
agreed form.** `routed_paths` read only by a test is what
`test_nothing_is_defined_for_tests_alone` catches, and would have left `routed=False` as
documentation. So `backend_at` keys its mounts off the table, and a route declared with
nothing to back it raises at build. **Unrouted paths are in the table** too -- `/outputs`
and `/scratchpad` reach the shell's backend -- because an absence from a dict literal is
not a record.

**The table outlived its readers anyway, past the rule meant to catch it.** Once the routes
came off a `Layout`, the module-level `ROUTES` and its three functions were read by tests
and by a test pinning them to `Layout.routes`, and `test_nothing_is_defined_for_tests_alone`
passed: it matched names by spelling, and `Layout.denied_scopes` was called. Both dead-name
rules now resolve a module-level name to the module defining it, and count it live only if
something live reaches it, so a table read only by dead functions is dead too. A method is
still matched by spelling, since an attribute read cannot say which class it means. The
first walk found the table, its three functions, three route constants only it read, and
`subagents.spec.DIRECTORY`, alive on `core.definitions.agents.spec.DIRECTORY`'s import.
*(2026-10-19.)*

**The rename reached everything the agent addresses and neither edge the caller does.**
`Layout` threaded the leaves through the routes, fences, prompt, ledger, sweep and
`doctor`, while the module where a caller's files go in and results come out read the
module constants. Measured through one real turn under a renamed layout: `artifacts` came
back `()` with the report sitting in the session, `read_artifact` refused the configured
names, and the caller's file landed at an inputs route that layout does not mount -- so it
fell through to the session root, a folder nothing routed, hardened or fenced, and the
shell rewrote it with exit 0. `core/session/files.py` takes the layout as an argument and
imports no route constant, so the names are not there to be spelt again. The same pass
found a renamed scratchpad laid out `0o755` instead of `0o700`, the scaffolding having been
handed one leaf; `ensure_session_layout` takes the whole `Layout`.

**None of it was visible, and the fixture is why.** Mutating the constants reddened
nineteen tests, all on the default layout. The one renamed-layout rule pre-created its
session *passing the argument production omits*, and `tests/conftest.py`'s `start` laid
out the default folders whatever the configuration said, so a measurement of production
was a measurement of the helper. It takes the layout now, and each renamed case is paired
with the default, because the default working is exactly what hid this.
*(2026-10-15, from an architecture review.)*

**Rejected:** kingfisher shipping an S3 store behind a closed table like the shipped wire
formats, which would make this package the owner of every backing store anyone asks for.
A backend factory on `Kingfisher` was deferred at the same time, and opened on
2026-09-14, below. *(2026-09-04, `a-store-a-deployment-can-name.md`.)*

**The seam is open, and the reason is tenancy rather than capability.** A remote runtime
was already served by a runner and a mount; neither survives a deployment that forbids
one caller's session reaching another's. A mount is established once, outside the
process, before any session exists, and giving a runtime-created session its own needs
privileges: a container holding `CAP_SYS_ADMIN` is one command from the agent's shell
remounting its workspace executable. So every session sat on one mount, separated by a
path prefix -- the shared storage a per-caller route was declined on for want of a tenancy
argument. A deployment that forbids the sharing *is* that argument. The backend is opened
per turn for its session, so each caller can have its own filesystem, separated in the
wiring rather than by naming convention. The deferral's condition, "routes only, never the
default slot", was what was wrong with it: the default slot is the shell and every
unrouted path, so reserving it ruled out the one deployment that needed the seam.

**Per turn, never one instance.** A backend is rooted at a session, so one instance handed
in at construction is one filesystem for every caller -- the leak a deployment replaces the
backend to avoid, written where nothing looks wrong. What is handed in opens a backend per
turn, and `LocalSessions` refuses a runner that is not a callable with a `TypeError`. A
setting waited until something wanted one; the command did. *(2026-09-14.)*

**A deployment names the filesystem its agents run on, and kingfisher no longer picks
one.** The reason is that the backend is the security boundary, and the honest version is
narrow. The default was never lax -- a fence around every command, host-path refusal, the
route table a read-only rule needs -- so requiring the parameter makes no deployment safer
by itself. What it buys is that nobody wires the service without learning the boundary is
there; the cost, named, is that a parameter you must type is one you notice you can
change. Written down because the argument is tempting to overstate. **What replaces the
old shape's protection** -- being handed the default kept the route table and confinement
by doing least -- is `refuse_unusable_backend`, asking `why_no_shell` and
`unrouted_denials` of every backend opened. Both only look, costing a turn nothing; the
kit's checks that write files and run commands stay a deployment's to run.

**Considered and rejected:** requiring the old optional adjuster unchanged, ceremony with
the default still built inside; a narrower `(session_dir) -> backend` factory, making the
deployment build the closure and drop whatever else the default was handed; and both a
required factory and the optional adjuster, two parameters for one question.
*(2026-09-15, in three slices.)*

**Not kept: a default for `run` and `stream`.** As conveniences over a default
`Kingfisher`, with `formats.md` teaching `run(Request(...))` first, they carried one -- in
the signature, then in the body so a graph caller was not handed one it never named.
*Reversed 2026-10-16:* they take `sessions` with no default, as `Kingfisher` does; a
default there was the core picking what a deployment's agents run on.

## A session is its backend

**Every read and write of a session's files goes through that session's backend,
kingfisher's own included.** The agent reached a session through the backend a factory
returned; kingfisher reached it through a `Path` and assumed they were one directory.
With a backend that runs elsewhere they were two places: a request's files went where the
agent could not read them, the report it wrote came back as nothing, and the turn said it
had worked. That covers a request's inputs (`upload_files`), what a turn left (`glob`, and
`download_files` for `Session.artifact`), the pinned agent, the conversation and a paused
turn (`HarnessFiles`), and the turn lock. *(2026-09-30, built in four slices.)*

**The backend is opened by a `Sessions`**, per turn with a session *id*, because a backend
that runs elsewhere has no directory here; and asked what only something seeing every
session can answer -- `sessions`, `mark_used`, `size`, `delete`. Each takes the `Config`,
because the default is one object serving every workspace. A deployment building on
`LocalSessions` subclasses it, and a plain function is refused: it can build a backend and
cannot say which sessions there are. `backend_at` is public because building on the
default needs it.

**The lock is on the sessions**: `claim` and `release` -- a create that fails while
another claim is live, which `write` cannot be. Not chosen: a lock beside the backend,
which asks less of an adapter and gives a session two things to wire to one place.
`held`, which answered whether a claim was live, left the interface once a sweep took
the claim rather than asking first: nothing in the core asked it, and a deployment wrote
it for nothing. `LocalSessions` keeps its own, which its `claim` reads. *(2026-11-08.)*

**A claim answers a token, and only that token releases it.** `release(cfg, session_id)`
removed whatever claim was there, so a turn that outlived `stale_after` ended the claim
of the turn that had taken it over, and the stale bound -- the turn deadline plus the
longest model timeout -- was all that protected it. A takeover was check, delete,
create, and two callers judging one dead claim at once could both win: forced, the
second deleted the claim the first had just taken. Now the stale claim is renamed
aside under a name derived from it, so only one rename succeeds, and checked to be the
claim judged before the slot is taken. What is left needs a turn outliving
`stale_after`, as before, and only in the instant between reading a claim and moving
it. Not chosen: a separate lock for takeovers, which a crash would hold for good. The
interface changed rather than `LocalSessions` alone, on the maintainer's call: a token
is the only way a release can say whose claim it gives back. *(2026-10-19.)*

**A claim goes back on a full disk too.** `release` renames a claim aside before removing
it, and APFS refuses even that rename on a full disk; swallowed, it left the session
locked for an hour after the space came back. It now removes the claim in place when the
rename fails, which can take a claim that replaced it only for a turn outliving
`stale_after`. A claim whose token cannot be written takes its folder with it, since a
folder with no token is nobody's to release. Driven on macOS; on Linux a full tmpfs is
expected to make the folder and refuse the token, the second case. *(2026-11-02.)*

**`SessionRoot` and `SessionStore` are gone**, and `KINGFISHER_SESSION_STORE` and
`KINGFISHER_SESSION_STORE_FACTORY` are refused rather than ignored: ignored, a deployment
relying on one for durable sessions would lose them on upgrade with nothing said. Keeping
a session when the machine may not is a durable backend's job, or storage mounted at
`<workspace>/sessions`. A `synced(backend, store)` wrapper lost, as a second answer to one
question. The old root's one check that mattered -- two sessions are two places -- is
`two_sessions_are_kept_apart`.

**`/.harness` is in the shell's reach on a remote backend, so it was defended twice**:
`shell_denied` drives `execute` at `/.harness` and `/inputs`, and kingfisher signed the
pin, the conversation and a paused turn with `KINGFISHER_SESSION_KEY`, an HMAC bound to
the session and file name, refusing anything unsigned.

**Reversed: the session key.** Nothing signs what a session keeps; the shell's fence is
the one defence, and `doctor` says where it cannot see one. The key was configuration for a
threat only the deployment's runtime can shape -- which backend, where its shell runs, what
it can read. Where kingfisher fences the shell no key was needed, and where it does not the
key was only as safe as where it was kept: with the sandbox off, the shell read it out of
a `.env` on the first try, and sandbox-off was a case the key was required for. Protection
a backend needs belongs to the runtime that brings it. `doctor`'s `session files` check
warns for the sandbox off or external and for sessions of a deployment's own, pointing at
`shell_denied`; a key still set is reported as retired. A paused turn needs no signature:
no prefix of a paused state deserialises, measured at every length and held by
`test_no_part_of_a_checkpoint_resumes`. Not taken: an optional key on the backend, keeping
signing code for a protection nothing requires; and session state out of the shell's
reach, splitting a session back into two places. *(2026-10-01.)*

**The run log is `RunEvents`, not session state.** It was the one file appended to while
a turn ran, which a backend cannot do, and most wanted for the turn that crashed. Events go
to the `kingfisher.run` logger or a sink the deployment passes, carrying `session_id` and
`turn_id`.

**Logs carry a turn's status, never its content.** Neither the run events nor
kingfisher's warnings hold what a caller sent, what a tool was handed or returned, or
what a model wrote: a task, a tool's input and its answer are their lengths, and a
failure is its type and where it was raised. Never its message, which is content as
well: measured, a tool called with a bad argument raises a `ValidationError` quoting
the argument the model sent, and a `FileNotFoundError` names the path. A backend's
refusal keeps deepagents' code and loses any other words. Logs reach whoever reads the
deployment's logs and are kept on its terms, not the session's. The cost is a plugin's
traceback: one that raises is logged by type and place, and its author logs the rest.
What a turn reports to its caller is not a log, so `memory_store_failed` keeps the
message. **The definitions keep theirs**: a refused change to them is logged as refused,
because the operator wrote them and is the one reading. *(2026-11-04.)*

**Warnings are events on `RunEvents`, and the client chooses its logging.** Every
warning kingfisher raises, and the line a `Kingfisher` writes once built, is an event
handed to the sink the deployment passed, the one its run events go to, with `event`,
`level` and `message`, and inside a turn the turn's ids. They were warnings on a logger
per module, so a deployment shipping its events elsewhere never heard its own plugin
fail, nor which turn it failed in. A context variable holds the turn's sink and ids
around each share of the turn's work, never across a yield to its caller, and the
threads a turn runs on copy it. The origins line and a refused change to the definitions
are the `Kingfisher`'s own, and it hands them to its sink itself. A plugin's warning
belongs in the same stream, so `warn` is on `kingfisher.plugins`. The origins line is
built on every construction now, 0.4 ms measured, since a sink is handed it whatever
Python's levels say. **Not taken: moving kingfisher's own logging to loguru.** An app on
Python's logging would hear nothing until it bridged, and LangChain and httpx log through
Python's logging anyway. *(2026-11-04.)*

**The sink is the switch: there is no `KINGFISHER_LOG_LEVEL`.** A level applied before
every sink would drop `model_call`, at `INFO`, which a deployment bills from; and a
second setting for what Python's levels already say makes the order things start in
decide which one wins. The default sink honours Python's levels, and `kingfisher` covers
all three of its loggers, measured, where `disabled` on it silences none of them.
**Rejected middle ground: the shipped sinks reading it.** A deployment that totals
tokens from `kingfisher.run`'s lines loses them the same way. *(2026-11-04.)*

**Nothing configured keeps warnings on stderr.** No `NullHandler` on `kingfisher`, the
usual advice to a library: a client that set up nothing most needs to hear that its
plugin broke, which Python's last resort prints. *(2026-11-04.)*

**The command owns its terminal, so it prefixes its lines and has a level.** `kingfisher`
leads each line with the session, turn and subagent its event carries, and `run` and
`decide` take `--log-level` for what stderr shows of kingfisher's own loggers. The library
still has none, and `--log FILE` keeps every event whatever the level, so nothing billed
from the file is lost. *(2026-11-04.)*

**A record carries the event as one attribute, `kingfisher`, not a field each.** It
replaced `run_event`: one name taken from the record instead of five, and a clear line
between kingfisher's `session_id` and a host app's own. Measured, a `%`-style format
cannot index into it where a `{`-style one can, as `{kingfisher[session_id]}`; and
either style fails the same way on an app's own records, which lack the field whatever
it is called. *(2026-11-04.)*

**A loguru sink is shipped, as an extra, rather than documented.** Its one trap is
invisible: loguru names a record after the module that logged it, so a sink an app
writes is named after the app, and `logger.disable("kingfisher")`, how a loguru app turns
a library off, misses it without a word. `LoguruRunEvents` logs from kingfisher's own
module, so its records are named under `kingfisher` whoever hands it the event, an app's
sink wrapping it included. Measured: `opt(depth=1)`, the fix for an app's own copy, names
the caller instead, and that wrapper turns it back into the app. An extra, not a
dependency: an app not on loguru should not install it. *(2026-11-04.)*

**Out of scope: tags on LangChain's runs for a tracer.** The turn's ids on every run
would change what a saved checkpoint holds. *(2026-11-04.)*

**Still local, on purpose**: `LocalSessions`' confinement, because confining a shell means
something only on the host that runs it; and a supplied runner, built from
`<workspace>/sessions/<id>`, because a runner is about where commands run on this host.

**Named for what they are: a backend is one session's, and a `Sessions` opens them.** A
`backend=` that refuses a backend reads as a bug. A session is opened by a named `open`
rather than `__call__`, which collapses the constructor's two checks into one and gives an
async twin a name to follow. "Factory" means only what a setting names, a function of no
arguments, as `KINGFISHER_WIRE_FORMATS` names one. *(2026-10-02; the present names are
from *The core and its plugins*.)*

**The old setting name is refused, which the policy on renamed settings does not do.**
*The deprecation is over* has a stale name reported, because its default may be what was
wanted. Here it cannot be: a deployment that named its own sessions did not want the
command's, and its agent's shell, on this host. So the earlier names are in
`RENAMED_SETTINGS`, refused where the environment is read, stopping a library deployment
too. Not the shim that went, which read the old name in place of the new.

**A pre-built graph does not stand in for sessions.** `graph=` was first refused beside a
backend, then accepted instead of one rather than force 72 call sites to name something
provably discarded. That stopped being true: kingfisher places inputs, collects what a
turn left and takes the lock through a backend every turn, and beside a graph it guessed a
folder under `<workspace>/sessions/<id>` -- so a graph compiled on a backend keeping
sessions elsewhere had its inputs placed where its agent never looked. A graph needs
sessions beside it now, at 127 call sites. Nothing checks that the two reach the same
place, because a compiled graph does not say what it was compiled on.
*(Reversed 2026-10-05.)*

**`sessions` has no default.** A missing argument is reported by the type checker where
the call is written, earlier than any message at construction, and Python refuses it at
runtime for a caller nobody type-checks. *(2026-10-05.)*

**What a session opens is checked where it is opened.** Run only where an agent was built,
which beside a graph is never, the check let a backend with no shell reach kingfisher's own
calls and fail at `claim` with an `AttributeError`. It runs in `_open_files` on every
session opened, for an `isinstance` and a scan of the routes. *(2026-10-05.)*

**The runner belongs to the sessions, not to `Kingfisher`.** `Kingfisher(runner=)` worked
out a host path for every session whatever its sessions were, and an `open` that dropped
the runner got a well-formed backend running commands under the wrong fence, invisible at
runtime. `LocalSessions(runner=...)` builds it in `open` from the directory it lays out;
sessions of a deployment's own decide how their commands run. Kingfisher's own are told
apart by exact type, not identity, since a subclass can return its backend with anything
changed. *(2026-10-05.)*

**What a session serves under `/skills/` is checked against what kingfisher read.** Grants
and read-deny rules come from kingfisher's own reading; the agent reads through its
backend, which a deployment's own may serve from anywhere. Uncompared, a granted skill
could be missing from the agent's index, and one kingfisher never read had no deny rule and
stayed readable whatever a request narrowed. `a_session_serves_the_skills_kingfisher_read`
lists every source through one opened session with deepagents' own lister and compares
names and paths with the folders read directly -- **by what is served, not what backs a
route**, which would refuse a backend serving the same folders another way and pass the
right kind over the wrong folder. **In the kit rather than on every open**: it lists every
source, for a wiring mistake that does not change between turns. **Bundles and mounts come
from one list, `skill_mounts`**, which `backend_at` mounts and the check reads.
*(2026-10-11.)*

**Two writes at one file wait for each other.** deepagents empties a file and then writes
it, and an edit reads a file whole and writes it back, so two calls a model sends in one
message, which run at once, can tear a file or lose an edit, and each is told it worked.
The agent builder saved one draft twice at once and kept the shorter with the end of the
longer after it, which startup refused. Both of kingfisher's own backends take a lock per
file around upstream's `write`, `edit` and `upload_files`, which they call unchanged. Not
chosen: writing beside the file and renaming over it, as `write_atomically` does the
shell's profile, which keeps a file whole but still loses an edit, and copies upstream's
write instead of calling it. The locks are the process's and found by path, since two
backends can be open over one folder, and a fixed number of them, so a service keeps no
lock per file it ever wrote. Not across processes: a session runs one turn at a time, and
a command in the shell can still race a file tool. *(2026-10-29, #1156.)*

## A tool's path is the backend's path

**An offered tool's `path` is resolved by the session's backend, under the turn's rules,
one path at a time.** Joining the virtual path onto the session directory was a second copy
of the backend's mapping, drifted three ways, each measured on 2026-09-30: it handed a tool
`<session>/skills/...`, which does not exist; the real `/.harness` pin and conversation,
which the file tools are refused and the shell fenced from, though a tool runs in this
process outside every fence; and, on a backend keeping sessions elsewhere, a local path to
nothing.

**In order, per path:** the turn's rules as `read_file` applies them; where the backend
keeps the path on this host -- a composite's routes, a `FilesystemBackend`'s root, or the
backend's own `host_path`; then a path whose resolved location under the root that
answered is not its spelling is refused. A path not kept here is refused naming `ToolContext`. `SessionPaths` holds the
turn's `PermittedBackend`, which reads its rules when it checks, because `build_agent`
builds the guards before it finishes adding rules.

**Per path, not per backend.** "Refuse path tools on a remote backend" was the wrong rule:
a backend may keep all, some or none of its files here, so the question is asked of the
path at the call. A startup rule would refuse a deployment over a tool it never calls.
**A subagent is handed the parent's paths**, rather than guessing its session from
`backend.workspace`, which a deployment's backend need not have.

**A path under a write-denied scope is handed over.** Under `/inputs` that is safe on the
default backend, the directory read-only on disk; under `/skills` it is not, the catalogue
being writable and shared. Decided for a `fill_template(path="/skills/report/template.md")`
that reads, against a `tidy_whitespace(path=...)` that would rewrite for every session:
offered tools are the operator's reviewed code, every shipped one only reads, and
refusing would leave a path tool unable to read a skill's file.

**`host_path` is part of the documented backend contract**, optional, and checked by
`a_host_path_stays_in_its_session`, which refuses an answer naming another session's file.
Decided for a deployment keeping sessions on a network mount, whose path tools keep
working; a backend's answer is taken at its word, there being no root to hold it to, which
is what the check is for. **The shipped path tools read through `ToolContext`** and
`download_files`, so the examples work on any backend and teach the route that does.
`kingfisher decide` asks the sessions whether a session exists rather than looking for a
folder, and nothing in a result is a host path, so a result serialises whole.
*(2026-10-01, built in four slices.)*

**Corrected: a tool was handed a link's target while it stayed in the session.** The
containment check resolved the link and asked only that the target stay under the root,
as upstream's backend did for the file tools until `UnlinkedBackend`. The shell can plant
a link, and the rules judged the path typed: `scratchpad/link -> ../.harness/agent.yaml`
handed a tool the pin for `/scratchpad/link`, and a tool runs outside every fence to write
it, as it could a saved result or `paused.state`. A link is now refused, as the file
tools refuse one, rather than followed and judged again, which would be a second copy of
the rules. On every route, not only the session root, so one rule reads the same
everywhere: kingfisher makes no link a tool must reach, the skills view being the shell's
and outside the session, and a link an operator placed in the catalogue is named by its
target instead. A backend's own `host_path` is still taken at its word. *(2026-10-20.)*

**A `host_path` that raises fails the tool call, not the turn.** Asked for a tool's
`path`, a deployment's method that raised ended the turn with its exception, while the
copying at a turn's end, asking the same method, logged `host_path_failed` and went on.
Both now ask through `host_path_in_turn`, one catch, so they cannot drift: the copying
reads a crash as a file not on this host and copies through the backend, and the call is
refused with a fixed sentence naming only the virtual path, never the exception's message,
which may name the host's own paths. This follows the 2026-10-22 ruling on
`ScratchRunLimit`, not the 2026-10-19 one on a deployment's middleware, both under *Tool
failure*: a hook is a rule, and a rule that did not run is not a rule, while `host_path`
is a lookup, and refusing the one call is the safe direction. `host_path` from
`kingfisher.plugins` still lets the exception through, so a deployment's test of its
method sees it. *(2026-11-08.)*

**`reject_host_path` is scoped to the workspace, and was scoped to one session.**
`WorkspaceScopedBackend` stored a `workspace` and was handed the session directory --
the one value that made the suggested virtual path right, so the scope came with it.
Everything else fell through to `HOST_ROOTS`, which names no workspace. Measured on
2026-10-01: on a developer machine every probe was refused, only because `tmp_path` sits
under `/private/`; at `/workspace`, which `Dockerfile` sets, a sibling session's file, a
skill, `models.yaml` and an agent definition were **accepted**, and a write to one was
mirrored inside the session -- what `core/agent/prompts/file_tools.md` tells the model is
refused. The guard takes both: the session for the suggestion, the workspace for the
scope; anything else under the workspace gets no virtual spelling, since inventing one
would send the model somewhere else again. **The rule that named this case could not reach
it**: `test_a_host_path_to_a_file_tool_is_refused_not_mirrored` passed on the host-root
clause, every suite workspace being a `tmp_path`, so `reject_host_path` is driven directly
against a `/workspace`-shaped one. *(2026-10-06, from an architecture review.)*

## The command line

**The command is a consumer of the library, not an insider.** Seeding and the inventory
became public API to make that true, and the library answers "what does this workspace
offer" with a record. Bare `kingfisher` prints help. Publishing was deferred, deliberately,
and asked twice. *(2026-08-17, `a-command-worth-shipping.md`.)*

**Reversed: the command is for what the library cannot do for itself.** It kept the
surface at `seed` and `list`, and measured the library's completeness rather than the
user's -- "the library can already do it, in Python" is true of every command-line tool,
and here meant an editor, four lines, and knowing a bare task string is refused. Replaced
by *what does a person at a terminal need to do*: `run` is the first verb. What survives:
a bare driver invocation spends real money on the smoke, wrong for a stranger's first
command, and a verb with a required task cannot be reached by accident.
*(2026-09-04, `the-verb-that-runs-a-task.md`.)*

**Housekeeping is a verb, and it goes in through the front of the library.** `kingfisher
sessions` lists id, idle time and cost; `kingfisher reap` deletes at the TTL, at
`--older-than`, or one `--session` whatever its age. Both build a whole `Kingfisher`, at
1.3s and a refusal without `models.yaml`. A lighter path needing only the directory buys a
fast cleanup that silently leaves behind whatever the configured sessions keep elsewhere.

**Both defaults are about which mistake is cheap.** `--older-than` refuses a bare number
and takes `30m`, `12h`, `7d`, or `0`: seconds would make `--older-than 7`, from somebody
meaning a week, sweep every idle session. Bare `reap` sweeps at the TTL, so the least-typed
invocation is not the most destructive, and when it removes nothing it names what decided,
because a silent sweep's next user deletes the directory by hand. *(2026-09-14.)*

*Reversed: `reap` takes `--session ID` or `--all`, and nothing else.*
`KINGFISHER_SESSION_TTL_S` and `--older-than` went with the age they set. Nothing ever
swept on a schedule, so the TTL was only the age a bare `reap` guessed at, and to a
deployment whose sessions continue across requests that guess is a conversation emptied
under a client still using it: a turn naming a session that is gone makes it again, empty,
which `ports.md` tells a caller to check with `kf.session` first. What survives of the entry
is its point. A bare `reap` is refused, so the least-typed invocation still removes nothing,
and `--all`, the destructive one, has to be typed. `SweepResult.busy` went too: with no
age, every session a sweep keeps is one a turn held, which `kept` already counts.
*(2026-11-01.)*

**A run can be told to take its session with it, and only a finished turn is.**
`--delete-session` and `run(delete_session=True)` dispose of the session once the turn
ends. A turn stopped at a bound keeps it and says so: those leftovers are worth something,
and the conversation is what a retry is rebuilt from. A failed deletion does not change the
exit code, which says how the *turn* ended. **Offered on `run` and not on `stream`**: a
generator has no *after the turn* this library controls, and a `finally` fires on
`GeneratorExit` too, so a session would go because somebody closed a loop early. The rule
both need lives in `RunResult.completed`, and
`test_no_surface_decides_for_itself_what_a_finished_turn_is` stops a second copy.
*(2026-09-14.)*

**Rejected: sweeping at the start of a run.** Not on cost, measured first and nothing: a
sweep finding nothing is 1.65ms at fifty sessions and 33ms at a thousand, against a turn of
1.5-1.9s. On shape: a command that deletes as a side effect of being asked something else
has a blast radius nobody reads in `kingfisher run --help`. `reap` is the janitor's door,
and a schedule has cron and `reap()`. Nothing enforces the TTL, and `configuration.md` says
so. The measurement was never the objection. *(2026-09-15. There has been no TTL since
2026-11-01, and `reap` sweeps no age: see the entry above.)*

**`run` takes no flag that narrows capabilities.** Its flags say what runs, where, on what
and for whom, and what happens around it. Narrowing is a deployment's concern with better
homes -- `Config(grants=...)` clamps, an agent file declares what it holds -- and
`--without-*` freezes what the workspace offers *now*. The cost: no "without the shell"
from the command line; write an agent that declares it. `--input` was never a candidate for
cutting, `/inputs` being read-only to the agent and so the only way to hand it a file (see
"The names a caller writes follow the folder" under "Sessions: what persists and where").
Nor was `--as`, measured: on a workspace declaring source ids a run naming nobody is
refused, so `run` without it would break exactly the deployments that took access control
seriously. Unlike `list --as`, absent is not the operator's view: a listing reads, a turn
acts. *(2026-09-04.)*

**The answer goes to stdout and everything watched goes to stderr**, so `> answer.md`
keeps the answer and `2>/dev/null` the quiet. A `--quiet` flag was rejected: it asks the
caller for correct behaviour and does nothing for whoever forgets it. **A subagent's prose
is progress, not answer**: the streams keep the voices apart, and an extractor's notes are
not what anybody redirected stdout for. `Progress` moved out of the driver rather than
being copied, since two renderers would disagree about the next event kind. *(2026-09-04.)*

**A model's thinking is progress, tagged where it starts.** `[main · thinking]`, or the
subagent's name in place of `main`, at the seam, and `[main]` again where the answer
begins, so it is never read as the answer. It never reaches stdout, and on one stream it
does not count as the answer having streamed, so a model that thought but did not stream
its answer still has the answer printed. *(2026-12-08, #1325.)*

**Delegations side by side are held, and each prints whole as it finishes.** While two
or more delegations with one parent chain are open, everything each says -- its prose
and its own `[model:…]` and `[tool :…]` lines -- is held, and printed as one block when
its result arrives: the `delegation_start` line as its header, what it said, then the
result. A lone delegation, by far the common case, stays live and prints byte for byte
as before, and so does a lone subagent consulting a lone helper: siblings share a
parent, so a helper is never beside its own subagent. Holding only the prose would have
kept a sign of life, but the one-line events interleave too, and two runs of one
subagent would have needed labels invented for them; a reader who wants a long parallel
run live has `--log`. Blocks print in finish order, so a fast one is not kept behind a
slow one called first, and the header tells two runs of one subagent apart by the first
line of what each was asked. A held block's own parallel helpers are blocks inside it.
**Nothing held is dropped**: a turn that stops with delegations open, at a gate, a
deadline or an exception out of the stream, prints each block marked `(unfinished)`
before the line saying why, innermost first so a helper's lands inside its subagent's.
*(2026-10-27, #1130; seen once on MiniMax-M3, two runs of one subagent each printed
whole.)*

**The exit code carries `stop_reason`, because prose on stdout leaves nowhere else to put
it.** `0` finished, `1` stopped at a bound, `2` never ran -- so `kingfisher run ... >
report.md && publish report.md` does not publish half a report. A code per reason was
rejected: it repeats a stderr line in a vocabulary that grows with `STOP_REASONS`. Errors
that would reach a stranger as a traceback are reported as `2`; `SessionBusyError` keeps
its own branch, because "wait" is different advice from "fix something". *(2026-09-04.)*

**Two of those errors were missing, and `decide` is where it showed.** `DecisionError` and
`AgentError` were in neither `REFUSALS` nor any `except`: one sentence arrived as a clean
`2` from `decide --session X` and as a traceback with exit `1` from `decide --session X
--approve abc` -- the code a script reads as a turn stopped at a bound. `AgentError` is
taken from its own module rather than the front door, since no outside caller has asked;
`SubagentError` is public because one did.

**`doctor` asked whether every *subagent* resolves to a model and said "every
definition".** It exited `0` while `run --agent` refused with the error the row promised
absent. Both kinds are asked over one shared body, because two places deciding whether a
definition can run is how the second half went missing.

**An unreadable built-in set is said to be unknown, not counted as zero.** A middleware
that will not import takes down the probe the built-in set is read off, and `tools_error`
is rightly not set -- the catalogue walked, `middlewares_error` carries the fault -- so the
row printed `0 built in` with an `ok` over ten. `builtin_tools_checked` says so, beside
`shadowed_checked` and `moved_tools_checked`.

**With nothing locked, `--json` carries no audiences, as the text form shows none.**
`as_json` published every definition's lines while the text form said nothing, reporting a
policy not in force. Answered in `inventory`, because the record is what both forms are
handed, and the agreement rule compares access fields both ways.

**The idle column `sessions` prints is floored**, since it is read into `reap
--older-than`. *(2026-10-13, from an architecture review. Still floored once
`--older-than` went on 2026-11-01: no session reads idler than it is.)*

**`help` went, and `--seed`, `--from` and `--all` went off the driver.** `kingfisher help
seed` was `kingfisher seed --help` byte for byte; the driver's seeding flags duplicated
`kingfisher seed`, kept as "the driver you already have open" while nothing else could run
a task. **`--list` stayed, and not as a listing**: it is the only way to reach the driver's
`main` without calling a model, which six tests are built on -- written into the flag,
because it looks as removable as the ones that went. *(2026-09-04.)*

**And what it reads is the syntax of a definition, in both languages it has.** `seed`
decided what a deployment could not build by reading two YAML fields of two kinds, so
three ways of naming an audience were invisible: `datazone:`, which it never looked at;
anything a subagent declared in Python; and a tool's audience, which has nowhere but
Python to live. Driven, on the README's own path: `kingfisher seed`, then exactly the
`source_ids.yaml` the report printed, left `kingfisher list` and `doctor` failing with
`subagent 'quarters': names undeclared datazone 'emea'` -- the shipped `quarters.py`,
copied for months, with nothing in the report naming it. A tool was one coincidence from
the same fault: `sql_query.py` requires `sales_db`, and only two YAML files happening to
require it too put that name in the printed line.

So the reader reads Python as well, by `ast` rather than by importing -- seeding runs
before there is a catalogue, and importing a definition to decide whether to copy it
would run a deployment's code to answer a question about it. By syntax rather than by
text, because `subagents/timestamps/timestamps.py` documents `source_ids` and `datazone`
in its docstring: a reader matching the words leaves a worked example behind. A tool
*package* is decided whole, since dropping the module that names the audience and copying
the rest leaves a folder that is not a tool. And the line names a datazone beside the source
ids, each in the field it was written in. The tolerant-reader limit is unchanged and still
stated -- a name computed rather than written out is invisible, as a value the YAML reader
cannot walk is. *(2026-10-19, from an architecture review.)* *Since 2026-10-22 it is not
invisible: a name the module binds once, by a plain assignment at its top level, is read
through to its value, and any other value the reader cannot walk holds the definition back,
named as written. Taken for naming nobody, `source_ids=IDS` copied a lock as an open tool --
measured, an imported `IDS` and a module-level `ZONE` alike -- and not knowing is the case
`--all` is for. Not read: a `**` spread into a call or an entry, which would hold back every
tool module that forwards keyword arguments.* *Since 2026-10-23 a name changed in place
is not bound once -- `IDS = []` then `IDS.append("A")` was read as naming nobody while the
loader read `["A"]` -- and a field set by its key or by a call, `entry["source_ids"] =
[...]`, holds the module back, since the entry's own braces never say it. A name handed to
a function that changes it is still not seen.*

**Only a package or a bundle is decided whole, and by everything in it.** Every folder was,
by its `.py` alone: a bundle whose definition named a source id was reported seeded with
the definition held back and its tool copied, which `doctor` then called an orphaned folder;
and one module in a grouping folder held back an unrelated subagent beside it. A folder is
one definition when it holds `__init__.py` or the definition named for it, the loader's own
rules; any other folder is judged file by file. *(2026-10-20, from a code review.)*

**`Seeded` says what it left behind, because three callers said it and two were wrong.**
`seed` leaves a definition alone for one of two reasons with opposite remedies -- middleware
is registered in code, and a lock switches on access control -- hence `HELD_BACK`, held
total. The integration driver and `seed_example.py`, the script people copy, each told
a reader to *register* a source id. `Seeded.report()` is every line a person is owed, and
every caller prints it; `test_only_the_record_says_what_a_skipped_definition_needs` finds
any `skipped …` line composed outside `seeding.py`, searching the README, the driver and
`evals/` too. *(2026-09-23.)* The example was deleted on 2026-11-09: nothing linked it, the
README's snippet is the copy people take and `kingfisher seed` the command, so a third copy
could only drift.

**What the model is sent is shown by the library, and the command prints it.**
`Kingfisher.sent` builds a request's agent as its turn would -- in the session it names,
for the caller's reach and the session's pinned agent, under the deployment's grant --
and catches the first model call before it leaves; `kingfisher prompt` prints the
answer. In the library because the command builds its own `Kingfisher` from the
environment, so a deployment wiring plugins in code would have been shown a prompt it
never sends. Caught at the chat model's start callback rather than by a middleware,
since deepagents lands a new one ahead of its caching and memory, which would not have
finished the request; and not by wrapping the model, since deepagents picks a model's
profile from the instance it is handed. The stop is a `BaseException`, so a fallback
answering for a failed call does not carry the turn on and run the tools it calls. No
claim, turn log or last-used time is written to a session already there, and one made in
order to look is removed -- under a claim taken only for that, and only where its turn
log has no line, since a turn started on the new id while the look was built would lose
its whole session. The code interpreter's runtime, which the caught call starts where a
grant lists its tools, is closed as a turn's teardown closes it: left open, `kingfisher
prompt` printed its listing and never exited. Each block is named by matching what wrote
it, so a deployment's own reads `unknown` rather than being guessed at; the
interpreter's heading is spelt here because langchain-quickjs keeps its template
private. Not shown: the conversation, which a turn writes and a placeholder task does
not stand for. *(2026-10-26; the removal under a claim, 2026-11-08.)*

## What doctor promises

**`kingfisher doctor` exiting zero means nothing in the catalogue will break** -- at startup
or on a later request. Five refusals escaped it at once: an agent file it never read; a
middleware directory nothing read; an offered tool wearing a built-in's name, which made
`doctor` itself crash over a deployment that starts fine; and two definitions naming a moved
tool, the agent half refused *nowhere* -- it ran without the tool its author granted.
*(2026-09-14.)*

**Checking was already separate; it was the separation that leaked.** The proposal to split
validation out and lazy-load at `run` failed measurement twice: `warm()` reads only what a
run needs anyway, a broken file raising while read, so there is nothing to split; and
reading costs 17.5ms for seven tools against ~1,000ms for the runtime. The checking step
was `doctor`, and it lacked coverage, not a home.

**Lazy tool loading was rejected on a structural blocker, not the cost.** A tool's name
lives inside its module -- three of eight shipped names were not derivable from the
filename -- so "import only what is granted" needs a map built by importing everything. A
tool needing a heavy library imports it inside the function: 98% of the saving, 89 modules
and 65ms becoming 1 and 1ms.

**Startup got stricter where the failure had nowhere else to surface.** A broken middleware
module and a shadowed built-in stop `Kingfisher(...)`, about 11ms once; the shadow probe
runs where the workspace defines tools -- the catalogue's or a subagent bundle's -- keeping
it off the tests with nothing defined at all. **An agent naming a moved tool fails `doctor`
and does not stop startup**, unlike the subagent case: it would stop a deployment that runs
today over a file nobody touched, and the promise is that `doctor` tells you.
`test_doctor_sees_an_agents_moved_tool_that_nothing_else_would` asserts both halves.

  - **A bundle is the second door, and it was open.** The probe walked the catalogue only,
    and the comment at its call site said as much: *only with `tools:` nothing else
    shadows*. Driven, a `read_file` in `subagents/surveyor/tools/` reached the subagent's
    spec unrefused and took the name deepagents dispatches: with no `limit` in its schema,
    where deepagents' own has one, every model call that subagent made died with
    `KeyError: 'limit'`; with a `limit`, nothing failed and it had quietly replaced the
    reader that enforces `read_only_permissions`. `doctor` called the workspace healthy and
    exited 0. Both doors are judged now -- a folder's tools and the objects a portable
    entry carries -- for every bundle the catalogue holds rather than only the subagents a
    request activated, since the clash is a fact about the workspace. A bundle that will
    not load is skipped rather than reported here, and a subagent file that will not parse
    leaves the probe no bundles: either failure belongs to the rows that name the subagent,
    and raising it from the tool probe sent a reader to the catalogue instead.
    *(2026-10-19, from an architecture review.)*

**A definition naming a tool its line does not offer fails `doctor` too**, and does not
stop startup, as for a subagent name. `doctor` had asked only *where* a named tool lives,
so `tools: [lokup]`, a `builtin_tools:` typo and a subagent's misspelt tool all exited 0,
and every run reaching them was refused. It was found through a client's adapter leaving
out a tool its spec shut to everyone, which an agent still named. The row asks
`Offering.unknown`, the question `refuse_unknown` raises on, and a test holds the two to
one answer; without the built-in set it says "not checked", since every `builtin_tools:`
name would read as unknown. *(2026-10-23.)*

**`REFUSALS` is what stops the next one.** The table in
`tests/unit/cli/test_refusals.py` has an entry per catalogue-reading function that can
refuse a definition, naming a broken catalogue that reaches it or why none can, deny by
default both ways, with the raise count checked so a new refusal cannot inherit an entry
about another. It counts a raise of a class the function was *handed*, which
`importing.load` and `documents.require_literal_prompt` do; driving it found a sixth
escape, a bundle folder holding two definitions; and each defect is run and the frame
that raised compared with its key. It cannot see a raise of a loop variable: `warm` refused
a misspelt slot key that way, and `doctor` and `list` exited 0 over it, so the refusal is
`prompts.refuse_unused_names`, taking `error`. Nor does it count `ConfigError`, so the
registry refusing a skills folder called `catalogue` -- which took both commands down to one
line -- is held by its own test. *(2026-11-08.)* Behind the table, `doctor` runs startup's
own check, `versions.checked`, and fails a `startup` row with startup's message when that
refuses and every definitions row passed. The table still has to name each fault with a
row of its own, and `test_doctor_fails_on_every_refusal_a_file_can_reach` fails an entry
only the backstop caught; but a check written into `warm` without a row, or raising a class
the table cannot see, no longer leaves `doctor` exiting 0. Only where the rows passed, or
a failed row and the backstop would say one fault twice. *(2026-11-09.)*

**`doctor` asks the fence the questions a run asks.** It kept its own copy of the required
ABI and its own kernel reading, and told a kernel that could be fenced to wait "until that
is wired" beside the fence's own warning naming the missing package. It reads
`landlock_abi`, `landlock_ready` and `REQUIRED_LANDLOCK_ABI` through the confinement module,
so the two cannot disagree. *(2026-09-15.)*

**The inventory answers by kind, so a consumer walks rather than lists.** Every reader
spelled the kinds out, a hand-written list of a growing set that went wrong twice: `doctor`
read three of five kinds, then four, and `middlewares_error` was computed and read by
nothing for a release. `Inventory.by_kind()` answers a `Catalogued` per kind, written out
so a checker follows the attributes, and
`test_the_per_kind_view_covers_every_kind_there_is` holds it total against
`DEFINITION_KINDS`. `skills` has no single error, a skill failing one at a time, and
`bundles_error` is no kind, a bundle being one subagent's folder. Each `*_error` is driven
through `failed` one at a time, since that is how one goes missing. Not named `Kind`: the
origins record has one, meaning what sort of *place*. *(2026-09-23.)*

**A non-zero listing says why, to the person and not only to a script.** `middlewares_error`,
`bundles_error` and `moved_tools` each made `kingfisher list` exit 1 with nothing in the
text saying so, because the exit code and the renderer were two hand-written lists, and
every rule asserted on `--json` -- passing while the person looking at a broken workspace
was told nothing. Each `*_error` must now make the listing non-zero **and** be said in the
text; troubles that are not a kind's error are held by a table pinned to `failed`'s source.
**`render` has no branch now**: an early return when `tools/` would not walk dropped every
section not remembered on that path, `_access` among them, so one unparseable `.py` hid the
access report. **The middlewares section prints the name and not the module**, since a
`middlewares/*.py` class's `__module__` is a made-up unique name; an imported class is
printed `(from ...)`, as the subagents section marks `carried`, and `Inventory.middlewares`
carries the distinction so `--json` is honest too. *(2026-09-27, from an architecture
review.)*

**The inventory's `try` blocks each keep their own catch-set**: exactly the kinds the block
reads, each extra type carrying its incident -- `CapabilityError` in `_tools`, because the
tool probe refuses an offered tool shadowing a built-in; `SubagentError` in the agents
walk, because resolving delegation reads the subagent catalogue. One catch-set would say
each block might fail any way. The agents walk could be narrowed to `AgentError` with all
2,104 tests green, turning a broken subagent into a traceback over fine agents;
`test_a_broken_subagent_does_not_take_the_agents_half_down` holds it. The offered tool
catalogue's read has its own block, since inside the one feeding `bundles_error` a broken
`tools/` module showed as both `FAIL tools` and `FAIL subagent tools` with no subagents.
`shadowed` answers `None` where that read failed, and `shadowed_checked` says so: an empty
mapping cannot tell "nothing shadows" from "not compared". *(2026-10-11, from an
architecture review.)*

**Removed: `SkillError`.** Exported as an error a caller must tell apart, and raised
nowhere once uploads went: a skill's failures are carried -- `skills_unloadable`,
`skills_misplaced`, `skills_misfiled`. No compatibility window, on the 0.1.0 precedent:
`except SkillError` becomes an `ImportError` rather than a handler that never fires. **What
let it survive is worth more than the removal**: the export rules check names against
tables and *never ask whether a published error can occur*, which
`test_every_error_this_table_names_can_actually_happen` does, counting a class handed to
somebody who raises it. *(2026-09-24, from an architecture review.)*

## Where a deployment reads from

**The capability flags are `KINGFISHER_*_ENABLED`, and the old names are read by
nothing.** `KINGFISHER_SKILLS` answered both whether skills are wired and -- exported to
the shell -- *where* the catalogue is. A deployment writing the path set a flag to a value
the parser (`1`, `true`, `yes`, `on`) reads as false, and skills went off silently:
`'/workspace/skills' -> skills enabled: False`. All four were renamed, so no reader must
remember which carries a suffix, and `_ENABLED` says "whether" is not "where".

**Not solved by inferring the flag from the catalogue**, worse four ways: the skills
section is in the cached system prompt, which would change when a file appears; several
deployments may share one reviewed definitions folder, and inference opts them all in;
"I set it and it is off" becomes "I set nothing and it turned on", leaving nothing to grep;
and a capability would come from data rather than configuration. *(2026-09-05.)*

**The deprecation is over, and what replaced it is `doctor` rather than a refusal.** The
shims reading both names are gone. Renaming an environment variable is the one rename that
fails in silence, but refusing to start was not taken: a stale line is untidy rather than
broken, and stopping over it makes an upgrade look like a failure. `health.RETIRED` and
`RETIRED_PREFIXES` carry the dead names and `doctor` warns about any set -- a place to find
out rather than a thing that happens to you. A list of names nothing reads is what nothing
else can check, so `test_no_message_names_a_variable_nothing_reads` holds a name retired or
read, never both, and `test_every_retired_name_is_one_the_file_lists` holds it against
`.env.example`, where a typo would warn about a variable nobody has. Prefixes are matched
rather than enumerated, or the copy misses the next setting; `KINGFISHER_SERVICE_*` joined
`KINGFISHER_SERVER_*` when the service went. *(2026-09-10.)*

**One record, `Origins`, and every surface prints it.** Kingfisher read from eleven places
and nothing said which: `kingfisher list` named four, `doctor` one, the library none, and
`tools` none at all, the headers being hand-written lines. `Inventory` carries the record
and both commands print it, so a new place appears in both untouched.
*(2026-09-02, `where-this-deployment-reads-from.md`.)*

**It reports what was loaded, not what was configured.** `Config.catalogue_roots` is the
fallback -- a `Kingfisher` reads only the folder `Config.definitions` names, but
`inventory` may be handed a `Definitions` of the caller's own -- so a report from
configuration alone is wrong for the caller that read somewhere else. `Origins.of` does
not call `resolve_definitions`, which refuses a definitions folder that is not there: a
report must say where an unseeded deployment would read, not fail on it.

**`sessions` is asked of the sessions in use, never of the setting that built them.**
`inventory` held only a `Config`, so every surface printed `<workspace>/sessions` whatever
was configured: measured on 2026-10-11, `doctor` and `kingfisher list` printed
`./sessions` where the library said `<supplied>`, three rows above a `doctor` check that
knew better. The `sessions` command printed a path beside a correct listing, sending the
one deployment the setting is for to a directory its sessions never touch; it prints a path
only where kingfisher knows it, a sentence otherwise, and `"root"` `null` in JSON. The
surfaces are driven together, since a rule reading one would have passed, with
`test_both_forms_of_the_listing_name_where_they_read` as the control on kingfisher's own
sessions, where the bug was invisible. *(2026-10-11, from an architecture review.)*

**Each entry carries a kind, not a formatted string.** `default` is decided by comparing
against the derived location, so naming the default path explicitly is `default`;
`relocated` is any other configured path, `overridden` means the configuration is not what
is read, `supplied` is a repository with no directory, `unset` carries where it looked.
`--json` and the line `Kingfisher` logs at construction read it, so "nothing configured"
and "you handed me one" never arrive as spellings to match on.

**Reversed: `Config` remembering where it looked for `source_ids.yaml`.** It kept
`access_source` so a policy written one directory off showed as "not set, and here is
where I looked", rather than the deployment coming up reachable by everyone and saying
nothing. Collected from the definitions, the vocabulary has no file to be one directory
off. *(2026-10-19.)*

**The library's first logger is `kingfisher.origins`, and not `kingfisher`.** One INFO
record per construction. `print` would make the library unusable by a server, and
`warnings.warn` means "probably not what you meant". The name was load-bearing: `kingfisher`
is every other logger's parent, so raising it to INFO for this would have turned on the
audit trail a deployment had left off, while there was one.

**Kingfisher's warnings stay warnings, under one class, `KingfisherWarning`.** There are
three -- a missing key, an unconfined shell, a middleware replacing one of deepagents'
own -- each about setup rather than a turn. Not log records: the missing key is said as
the model catalogue loads, before any `Kingfisher` exists, and Python's default filter
says each once per process, where a record would repeat on every backend a server builds.
One base, so a client silences all three with one filter. `MissingCredentialsWarning`
keeps a class of its own, public, because a fleet whose machines hold different keys
expects it. The other two get none: `external` withdraws the shell's, and a deployment
that meant one replacement filters on the text, which names it, rather than on a class
that would also hide the replacement it did not mean. *(2026-11-04.)*

**Reversed: `doctor` says where a catalogue came from, not only what it holds.** It
gained two rows a path alone could not express. One warned of an empty catalogue at a
relocated path, because resolving a catalogue *created* its directory, so a mistyped root
said `0 defined` as a fresh workspace does; it went when a start stopped making the folder
and began refusing a missing one. The other said a configuration was being ignored, which
needed `examine` to take the inventory rather than build one agreeing with `cfg` by
construction. Its premise was `Kingfisher(catalogue=)`; once #798 removed that, `doctor`'s
inventory and `cfg` read the one folder, and the row could not fire -- breaking it turned
red only a test handing `examine` an inventory built by hand. Removed rather than kept
guarding nothing. `examine` still takes the inventory, so the header `doctor` prints and
the rows under it come from one read. *(2026-09-02. Reversed 2026-10-13 and 2026-10-19.)*

**Rejected along the way, each for its own reason.** In-code configuration as a first-class
path -- `Models`, `Endpoint` and `ModelProfile` are constructible, but this was about making
YAML and directories legible, not replacing them. Merging `WorkspacePaths` into `Config`,
which requires a `Models` found through `WorkspacePaths`, so it would make `Models.resolve()`
partial. Nesting one in the other -- 7 constructions and 38 reads, against 17
`replace(cfg, ...)` calls that would become nested. Serving the record over HTTP, which
authenticated nobody. And a `Config.paths` property nothing would read.

## The HTTP service

**Reversed: an HTTP service in this repository.** `kingfisher-service` was removed
because nobody ran it. It was already its own distribution, imported nothing past the
front door, and no container or compose file started it, so it came out as a deletion
rather than a migration; the code is in the commit that removed service/. The entries
below are what it decided while it existed. Library features it alone used were each decided
separately, after counting what still used them; `file_store_named`, which turned its
setting into a store, went with it. *(2026-09-15.)*

**Taken: the async turn path goes.** `astream` and `arun` existed so turns could
overlap on one event loop, which a server needs and nothing left here is; their only
callers were their own tests and one spike. They were also the second copy of the turn
-- `_astream_turn` repeated `_stream_turn` down to its cleanup, and mutation testing
had found a flag the copy set by hand. A caller wanting turns to overlap runs `run` on
threads. *(2026-09-15. **Half of this was reversed** -- see *Reversed in half* below,
which is where a caller should start: `astream` is back and turns overlap on one loop.
What stayed removed is the second copy of the turn.)*

**They do overlap, and it took two checks to say so.** Eight turns in eight sessions:
**26.14s one after another, 5.27s together, 4.96x** on the live gateway
(`spikes/concurrent_turns.py`). Not 8x: construction is CPU-bound and unhelped by
threads. `test_turns_in_separate_sessions_are_in_flight_at_once` is the half a gateway
cannot answer -- a barrier where the model call goes, driven rather than timed, with a
control so it cannot pass against a barrier one turn fills. The spike is the half a
fake model cannot answer: an endpoint serving one request at a time would make the
threads pointless however good the library is. The measurement also found a bug:
eight concurrent turns crashed on macOS because the sandbox profile's scratch file was
named after the process, and threads share a pid, so the advice above had been
unrunnable on the platform it is developed on. Fixed in `write_atomically`, whose
scratch is named per thread too. *(2026-09-18.)*

**What `write_atomically` prevents was itself unheld, and the window is fail-open.**
Its two rules -- no scratch left beside the profile, eight concurrent writers all
succeed -- are both met by a plain truncating `write_text`: replacing the body with one
left all 2,390 tests green. A torn profile does not fail closed. It is `(version 1)`,
then `(allow default)`, then the denies, so a prefix is a *valid* profile permitting
everything, and `sandbox-exec -f` re-reads the file at every command while `resolve`
rewrites it per build. Driven through a real 22-line profile, `cat` of a file under the
operator's home is refused at full length and **prints the file** at two lines. So the
rule watches the rename: what sits at the profile's path the instant before the replace
must be the whole of the last profile, which also kills a scratch *copied* over the
profile, the plausible wrong fix. The race itself is not provoked, which would be
timing-dependent. The scratch sits beside the profile because `os.replace` is atomic
only within one filesystem.

**A rule was written and withdrawn here.** It asserted that a prefix of the profile
denies nothing -- true, and the premise above -- but it would go red the day the
profile became deny-by-default, an improvement, so it was a rule against a better
version of the code. The premise is prose in the surviving rule's docstring instead.

**The new rule shipped without `@macos` and CI's Linux job is what found it.** On Linux
`resolve` writes no profile, so the assertion was a `FileNotFoundError` rather than a
skip, and every other job is macOS. It was missed by reading from the `def` line down,
with the neighbour's decorator one line above. The marker now has a rule,
`test_every_rule_reading_the_written_profile_is_marked_for_macos`, and its predicate
took two attempts: "calls `resolve`" named eight platform-independent rules, and
itself, because `"resolve("` is a literal in its body. It matches the syntax tree
instead -- a rule that both drives `resolve` and reads the profile it wrote.
*(2026-10-06, from an architecture review.)*

**Reversed in half: `astream` and `arun` are back, the second copy of the turn is
not.** The removal missed an asymmetry. A caller on an event loop who wants an *answer*
writes `asyncio.to_thread(kf.run, ...)`; one who wants events as they arrive has to run
the turn on a thread and hand each event across a queue -- twenty lines, easy to get
subtly wrong, and described nowhere. Streaming is what an async caller wants, so the
workaround was fiddliest where it was needed most.

**What is not back is the second copy of the turn.** `stream` drives `graph.stream`
and `astream` drives `graph.astream`, and that is the whole difference: every bound and
translation is in `_turn_outcome`, every release in the shared ending, and the state is
one `_Turn` record.

**Driving the graph for real is what makes cancelling immediate**: **0.00s** against
**9.71s** for a thread-backed turn, measured on a ten-second model call. A cancelled
`await` abandons the request; a thread has to be waited out.

**What the async path asks of a deployment, and the sync path does not.** The
`a`-prefixed middleware hook is the one that runs there, so a middleware written only
as `wrap_model_call` raises the first time an `astream` turn reaches it -- loudly,
measured against langchain's own machinery. It cannot reach a caller of `stream`, and
the async pair had no callers when it landed, so it is a requirement of a new API
rather than a break. `guides/middleware.md` says it where a deployment reads it.

**Two things that had to be closed by hand.** `_built_turn` runs on kingfisher's pool,
because it is CPU-bound and on the loop would cost every other turn 15-46ms. And
`astream` closes `_astream_turn` itself: an async generator dropped by another is
finalised by the loop's `shutdown_asyncgens`, not when it goes out of scope, and there
is no async spelling of `yield from`'s close. Without it a caller who stopped reading
left the session claimed until the loop ended;
`test_a_cancelled_turn_does_not_keep_running_behind_the_caller` fails with
`SessionBusyError` when it is removed.

**Not taken: a thread-backed `astream`.** The first version stepped the sync turn
through `asyncio.to_thread`, the `BaseLoader.alazy_load` shape, because sync-only
middleware raises under a native async graph -- which looked like a reason to avoid the
native path rather than a requirement to document. Its cancel had to wait out the
thread, up to 120 seconds. A hand-rolled thread and queue before it passed every
behaviour test while dropping the caller's context, since a bare `threading.Thread`
starts with an empty one. `findings.md` keeps the measurements. One cost is not free on
either path: a turn that calls `eval` holds its own QuickJS runtime.

**Cancelling waits.** A cancelled `astream` returns once the turn has ended and its
session is free. Returning sooner would leave a window in which a retry gets
`SessionBusyError` for reasons the caller cannot see, which is worse than a slow
cancel. `test_a_cancelled_turn_does_not_keep_running_behind_the_caller` fails with
that error when the wait is removed.

**Narrowed: a cancel waits for a call a thread runs, for at most
`KINGFISHER_CANCEL_WAIT_S`.** The wait above ended with the turn, and a cancelled
awaited graph let go of a call on a thread at once: the session was free, the next turn
was told the call did not complete, and the charge landed 1.4 seconds after that turn
had finished, on a 1.5-second tool. A cancel now waits for such a call, through any
number of cancels, for at most five seconds unless a deployment sets
`KINGFISHER_CANCEL_WAIT_S`, since the wait only trades how long the caller is held
against how long the session then answers busy; past that the caller is let go and the
turn holds its session until the call ends, so a retry meanwhile gets
`SessionBusyError`, or until its deadline plus `superstep_bound`, where it ends without
the call's answer: past that point another turn may take its claim over, and the ending
would write behind that turn. That is the window the paragraph above calls worse than a
slow cancel, taken on the maintainer's call: an unbounded wait holds a caller as long as
a hung tool, which *Not taken: a thread-backed `astream`* refused at 120 seconds, and
the refusal now says a running or dead turn holds the session. A model call still stops
at once, an awaited tool is cancelled, and a command is ended rather than waited out.
*(2026-11-02; the setting 2026-11-09.)*

**The awaited graph runs in a task the turn owns, and is cancelled once.** langgraph
waits for the calls it cancels, but a second cancel breaks out of that wait, and a web
framework cancels again and again: an awaited tool not yet reached charged behind the
next turn. The turn's task hands chunks over a one-slot queue, cancels the graph's task
exactly once, and waits through every later cancel. A turn out of time and a graph that
fails stop the same way and wait for their calls past the cancel wait, since no caller
has left, to the same bound the claim sets. A call's answer is kept even where the
graph's step was cancelled before taking it, and joined to the conversation the ending
writes, so the next model reads the receipt rather than "did not complete". A call still
queued for a thread is refused where the thread begins, since every call of a reply has
passed the middleware by then. Not reached: an awaited tool cancelled after its effect,
a tool with a thread of its own, and a compiled graph's own tool, whose calls still read
as not completed. *(2026-11-02.)*

**Methods on `Kingfisher`, and no module-level pair.** `run` and `stream` have
module-level conveniences; the async twins do not, because a new name in `__all__`
needs a witness and no caller outside this wheel has asked. The day one does, it is
four lines. *(2026-09-18.)*

**A cancel during setup left the session claimed.** A cancelled `await` on
`asyncio.to_thread` returns at once while the thread goes on, so setup claimed the
session and handed the turn to a future nobody read: with setup held 0.3s and cancelled
0.1s in, the claim stayed on disk until it went stale. Every cancellation test had
cancelled during the model call. Now the cancel waits for setup and ends the turn
through the lifecycle's own ending -- *Cancelling waits* again.
`test_cancelling_during_setup_leaves_the_session_free` lets setup go only after the
cancel has landed, so it cannot pass by setup finishing first. *(2026-10-02.)*

**A call that has not begun when its turn stops is not run.** Closing a turn's stream,
because its caller stopped reading or its time ran out, closes the graph's, and
langgraph's sync loop waits there for every call the reply queued, starting each as a
thread frees: 40 calls asked together and stopped with the first few under way charged 40
times. `StoppingMiddleware` refuses a call that begins once its turn is stopping, and
`GuardedTool` refuses one from `eval` or a compiled subagent. The flag is a context
variable set in a context of the turn's own, which the graph's stream runs in and
langgraph's threads copy, so it is never set in the caller's. A call already running
finishes: no thread can be killed. *(2026-11-02.)* A graph says it failed only once every
call beside the failing one has ended, and on the loop only once a thread is free to run
the tool's error callbacks, so 40 calls asked beside a failing one all charged. A failing
call now stops its turn where it raises: in the middleware, and for what no middleware
answers for, inside the thread. An interrupt rising from a paused subagent through its
`task` call is no failure, and stops nothing. *(2026-11-09.)*

**Rejected: a refused call saying why its turn stopped.** "Did not run" reads the same
whether the user stopped the turn on purpose or it ran out of time, and only the first is
not to be undone, so the refusal was to say which. Measured first, on MiniMax-M3: 2 of 5
refunds ran, 3 were refused, and the next message asked "how far did you get?", 10 replies
a wording. The plain sentence was followed by the refunds sent again unasked 1 time in 10,
"because its caller stopped it" 3, "because it ran out of time" 4; half of those re-sends
came with no text at all, and 19 of the 22 replies that held back asked first. A reason
does not stop a model re-sending, so the sentence stays plain, and keeping it from
re-sending is for the warning the next turn is given, measured there. *(2026-11-09.)*

**Kingfisher's own thread pool, one per process.** `asyncio.to_thread` borrows the
loop's default executor, `min(32, cpu+4)` workers, and a call blocking on a round trip
holds its worker throughout: at 50ms, 200 concurrent calls took 917ms there, 73ms on
256 threads and 56ms awaited natively. Host work goes through `core.session.threads`,
which copies the caller's context as `to_thread` does. One pool, because threads are
the process's to spend; `KINGFISHER_THREAD_POOL_SIZE` is read when a service is built,
and a second size is refused there, naming both, rather than queueing behind whichever
service came first. *(2026-10-02.)*

**The session reads have async twins, and each read is written once.** `asession`,
and `apending` and `aartifact` on the `Session` it returns, asked for by a deployment
on an event loop -- the witness *Methods on `Kingfisher`* was waiting for. They await
the ports' own async methods rather than taking a thread each: at a thousand
concurrent 50ms calls, 4491ms on the default executor, 257ms on 256 threads, 62ms
awaited.

**Written once, as the port calls a read makes.** A sequence is a generator that
yields each call and is sent the answer; `drive` makes the sync call and `adrive`
awaits its `a` twin, so every check between the calls, and their order, exists once.
Two hand-written copies of each read was the alternative, which is what the second copy
of the turn was. Every session I/O helper is one -- `HarnessFiles`, the ledger and
pause formats, the pinned agent, placing data, what a turn left -- kept together in
`core.session.store`. *(2026-10-02.)*

**A sequence called without a driver does nothing, which is how this shape fails
quietly.** `test_every_sequence_is_driven_or_delegated_to` requires `yield from`,
`drive` or `adrive` around each call; it found the test helper `pin` writing no pin.
Finding calls by name needs names nothing else uses, so `HarnessFiles` says `fetch`,
`store` and `drop`, not the backend's `read`, `write` and `delete`;
`test_a_sequence_s_name_is_not_also_a_plain_function_s` keeps it so.

**A cancel waits for a call that changes something, and abandons a read.**
*Cancelling waits*, one level down: a claim taken or a sandbox opened during the
cancel would otherwise reach nobody, so the sequence is handed the answer before the
cancel. Work on this host goes to the pool and is always waited for, because a thread
runs to the end regardless.

**`aopen` and `asessions` are defaults on the interface**, as is every async twin
`Sessions` declares, each running its sync method on kingfisher's pool -- the shape
deepagents' `BackendProtocol` gives its own. Every `Sessions` subclasses it, so every one
inherits them. The session's *backend* is read through deepagents' async
methods, which for its filesystem backends use the default executor -- a local read; a
backend a round trip away overrides them.

**`session()` opens a backend only when something reads it.** With nothing to narrow
the caller, the pin decides nothing, and opening a remote backend to say a session
exists was a sandbox for nothing. *(2026-10-02.)*

**Deleting a session has an async twin.** `Session.adelete` and
`arun(delete_session=True)` end in one sequence, written once and awaited. `adelete`
is a default on the interface, and the kit checks it. *(2026-10-05.)*

**Setup is one sequence for both loops.** `_prepare_steps` is the lookup, the open,
the pin, `mark_used`, the claim, the quota, the data, the pause, the agent and the
turn log; only `_built_turn` is host work -- inline for `stream`, on the pool for
`astream`. A refused request leaves no turn behind because `allocate_turn` makes
nothing and the sequence's order keeps that promise;
`test_a_refused_request_starts_no_turn_and_keeps_no_claim` says so.

**A refused request takes back a session it made.** Opening a session makes it, and the
refusals read it through what was opened, so a refused `kingfisher run` left an empty
`default`. Setup asks the listing before the open, and on a refusal deletes a session
that was not there, before the claim goes back. Not taken: making the session after the
refusals, which need its backend to read the pin and the pause; and deleting one found
empty, which would take a session `create=True` made for its first turn. *(2026-10-19.)*

**A cancel can land at any of setup's steps now, and each is tried.** The claim goes
back from the sequence's own `except`. A cancel during the build has no later step to
go in at, so `adrive_finished` hands the built turn back with the cancel and `astream`
ends it like any turn. `test_cancelling_at_any_step_of_setup_leaves_the_session_free`
counts setup's steps on a warm turn and cancels at each, so a step added later is tried
too.

**Read once, and closed on failure.** The pin is read once and handed down rather than
once per question. `_built_turn` closes a saver it opened for a build that then raised,
since no turn exists for an ending to close it. *(2026-10-05.)*

**A pause is cleared only where there is one, and the pool defaults to 16.** Against
session backends whose every call takes 50ms (`spikes/async_scaling.py`, numbers in
`findings.md`), reads scaled flat once awaited and the ending grew with concurrent
turns. Three of its seven round trips were `clear_pause`, run whether or not there had
been a pause; setup now drops a superseded mark, so only a resume clears one. The
default went from 64 to 16. 4 was asked for and measured: each turn then held a thread
through its ending, ten concurrent remote turns took 1.8x as long as one, and two
hundred took longer than a thread per turn. 16 keeps ten at the cost of one; at fifty,
64 does twice as well, which is why `configuration.md` tells a deployment with many
remote turns at once to raise it.

**The size is per process, not per `Kingfisher`, and nothing is spent until it is
used.** Instances share the one pool, so the number bounds the process -- measured with
an instance per session, the turns came out the same -- and a pool starts a thread only
when work arrives with none idle: after five turns in a row it held one.
*(2026-10-05.)*

**A turn's ending is awaited too, run as a task no cancel reaches.** It had been a
plain function on the pool for `astream`, because on the loop its round trips -- the
pause, the turn log, the artifacts, the claim -- held up every other turn. Still, at
a pool of 16, two hundred turns took 3173ms against one turn's 522ms. The ending is now
a sequence like setup, its host work on the pool, which `stream` drives with no await
and `astream` runs through `finished`, as a task the caller's cancel never reaches,
waited for however often the cancel comes. Two hundred turns take 646ms at 16 and 638ms
at 4: the size no longer decides it.

**That replaces a guarantee rather than keeping it.** A thread nothing could interrupt
also outlived its event loop; a task does not, and a loop stopped outright is the case
given up. `test_the_turns_ending_runs_to_the_end_however_often_it_is_cancelled` cancels
at every step three times over and requires every step to have run. `release` gained
`arelease`, since the protected task is what keeps it from stopping halfway. The pool
stays 16 because session backends whose async methods are the interface's defaults still
run every call there. *(2026-10-05.)*

**Asked and declined: making a turn a langchain `Runnable`.** It would bring `batch`,
`astream_events` and LCEL with an interface that ecosystem knows, and it removes none
of the work: `Runnable.astream`'s default yields one chunk from `ainvoke` rather than
iterating `stream`, so the bridge above would still be written underneath. It adds a
second vocabulary for what a request may do: `RunnableConfig` answers "how should this
run", `Capabilities` answers "what may this request reach" and only narrows, and there
is nowhere in the first for the second. What was worth having -- a caller's context and
its tracing reaching the turn -- arrived with the bridge. A `Runnable` adapter needs a
witness first. *(2026-09-18.)*

**Taken: files passed by id go.** `Request.input_refs` and `data_refs` named files
for a `FileStore` to resolve, the service's vocabulary; with it gone every use was in
the feature's own tests. The port went, with `LocalFileStore`, its kit, `Planted` and
the `contents=` placement path. A caller whose files are elsewhere copies them here and
passes paths, as `kingfisher run --input` does. *(2026-09-16.)*

**Taken: opening a session without a turn goes.** `start_session`,
`Kingfisher.remember_agent` and `open_session_for` minted a session and fixed its agent
before any turn, which only a server does, and the only callers left were tests. The
route had cost a data-loss bug twice -- a stub session laid out under the workspace
whatever `session_root` answered and swept by `reap` out of its own store, and a pin
written where a custom root's turn would not look. *(2026-09-16.)* *Making a session
before its first turn returned on 2026-10-14, as `kf.session(id, create=True)` for
placing inputs, under "Reversed: a session is named by the request" below.*

**Reversed: `files_for` opened only a session a turn issued.** It opened through the
session backends' `open`, which makes what it is asked for, so a made-up id became a
session a turn would accept -- the route above, back by another door. It was made to
refuse an id the listing lacked, at the public doors and not in `_open_files`, where it
would refuse every turn that starts a session. *(2026-10-07.)* Undone 2026-10-14 by the
reversal below: an unused id starts a session by design. What the check reached for is
held by the id itself -- `names_a_session` admits one visible path segment, so a made-up
id names only a folder directly under `sessions/`.

**Taken: definitions passed by id go.** `Request.skill_refs` and `subagent_refs` sent
catalogue ids fetched through a `DefinitionStore` -- a route for a caller with no
filesystem here, which only the service was. The port went, with uploads.py,
`UploadError` and `Kingfisher(definitions=)`, and so did `Capabilities.including`, the
single exception to *Capabilities narrow and never widen*. Nothing widens now, so the
exception is gone rather than merely unused. *(2026-09-16.)*

**Taken: a session contributes no definitions.** The half that read them went too: the
per-turn overlay in layered.py, `read_uploaded` and its registry merge, the
/skills/uploaded route, and the `SESSION_PLUMBING` entry that made the directory and
granted the shell write access to it -- so the fence under *Landlock cannot take back
what it has granted* grants one place fewer. What a request may activate is what the
catalogue holds. *(2026-09-16.)*

**Transport only -- the server never interprets identity**, in its own wheel, installed
by `kingfisher[service]`, so `pip install kingfisher` put no web service on disk. One
request per turn, streamed, no result persistence; files as ids through a `FileStore`;
the turn stopped on disconnect, with no cancel endpoint; an error-to-status map with a
test that it was total. *(2026-08-16, `http-surface.md`; 2026-08-17,
`the-service-as-its-own-package.md`.)*

**Reversed: a session is named by the request.** Any id names a session, the first
turn naming one starts it, and a request naming none runs in `default`. The rule it
replaced -- ids are issued, not accepted: a supplied id may resume but never create, and
minted ids are 128 bits *(2026-08-16, `session-scoped-api.md`)* -- protected one
deployment, a service forwarding a user's input as an id. Every other caller paid: one
with ids of its own kept a table from them to kingfisher's, and choosing an id at all
meant `KINGFISHER_SESSION_ID`, a process per session. So the tenancy boundary is
outside kingfisher with no guard inside: a service derives the ids it sends and never
forwards a user's, as `ports.md` says.

What still holds: the access policy refuses a caller at a session whose pinned agent it
does not reach, in the words an absent session gets. Reading or deleting a session
nobody made answers "no session" and makes nothing -- a read that made one would be a
write nobody asked for. `kf.session(id, create=True)` makes one, since placing inputs
before the first turn is its purpose. An id may not start with `.`: `.harness` is
guarded by the macOS rule in every session, and the listing skips what no request could
name. `default` is an ordinary id, listed and reaped like any other. *(2026-10-14.)*

**A skill's `allowed-tools` is prompt text, not enforcement.** Worth knowing before
trusting it for anything. *(2026-08-16, `session-scoped-api.md`.)*

## The core and its plugins

**The package is a core, the plugins kingfisher ships, and the command.** This entry
replaces *The front door*, *Layering* and *Splitting a file*; their text is in git.
*(2026-10-16 to 2026-10-17, `core-and-plugins.md`.)*

```
kingfisher/
  __init__.py     the front door: names for embedding and for tool files
  core/           what every deployment runs; interfaces.py, what a plugin must be
    access/       who reaches what
    agent/        one request's graph, kingfisher's own middleware, prompts/,
                  and kinds/, where each kind meets deepagents
    session/      one session's state and one turn
    definitions/  the five kinds, the catalogue, seeding
    *.py          flat: config, layout, request, result, service, run, inventory, ...
  plugins/        what the core never names: sessions/ and events.py
  cli/            the command
```

**The layers had stopped being the dependencies.** domain/ imported the kinds,
application/ imported the harness at module scope in more than a dozen places, and a
dozen more imports were deferred into functions to get past the rule rather than
because the dependency was wrong. The deepagents 0.7.22 upgrade changed three files,
two outside the harness, so the folder no longer drew an upgrade's list; startup cost
is held by a fresh-interpreter check instead.

**Words.** A *plugin* is a part a deployment may replace, and kingfisher ships one of
each; its *interface* is what the core needs of it, stated once in
`core/interfaces.py`. "Port", "adapter" and "extension" name none of these; `Adapter`
became `WireFormat`, being a model wire format. Middleware is upstream's type used as
is, so it has no interface here, and the conversation is not a plugin: "Dropped: a
deployment's own saver" under *Sessions: what persists and where* says why.

**The core imports no plugin.** A default the core falls back to lives beside its
interface: `LoggedRunEvents`, `InstructionsFile`, the shipped wire formats. `plugins/`
holds what the core never names -- `LocalSessions` and `JsonlRunEvents`. What the core
needs beyond an interface it reads as extras an implementation may declare --
`host_path`, `shell_prompt`, `unprotected`, `runs_here` -- never by identity: one
`isinstance` would make kingfisher's own sessions impossible to ship apart. `where`
was one until 2026-11-08, and is now a method of `Sessions` answering `None`: once every
interface was a base class, its optional methods belong on it, where a deployment finds
them; the other four are on deepagents' classes, which kingfisher cannot give one.
`test_the_core_imports_nothing_from_plugins` holds it; only `cli/` is excused.

**A plugin imports the core and never another plugin**, and `kingfisher.plugins`
counts as another, since it names every plugin and would be the back door.
`test_no_plugin_imports_another`.

**A plugin of kingfisher's own takes only what an outsider could.** `LocalSessions`
reached twenty-five names no public address carried, and the kit in `tests/checks/`,
which plugin authors are told to copy, fifteen. Whatever a default needs and an
outsider cannot import is a gap in the interface, so the gaps were closed rather than
the default excused: `cfg.layout` with `Layout` public, `Config.sessions_root` and
`Config.kingfisher_dir`, `Definitions`, the backend checks and the skills lister, and a
`ShellPrompt` where the core had asked by identity.
`test_a_plugin_has_of_kingfisher_only_what_an_outsider_has` holds both. A plugin takes
a door's name from the module the door takes it from, since it may not import its own
door; the kit takes it through the door. **Not taken: shipping `LocalSessions` as a
package of its own.** It needs nothing the core does not, `sandlock` is already an
extra, and a second release buys an install nobody asked to skip.

**A hook on `Kingfisher` is admitted by three rules.** Seven keywords beside `sessions`,
`middlewares` and `graph` change what kingfisher does, and a downstream deployment passes
three or four of them. What grows with each is less the signature than what a deployment
has to learn and what kingfisher has to keep once released, so a new one is judged at the
door rather than packed into a record. **It is a hook only if** it needs what only
kingfisher knows or does -- a verdict, which graph is built, the end of a turn -- and
applies deployment-wide, asked wherever the thing happens with no definition able to
switch it on or forget it; anything else is middleware a definition names. **A request
close to an existing hook extends that hook** with a required method, its default in a
base class a deployment may subclass -- not an optional method found by name, where a
misspelling is ignored and the deployment believes it handled. That base class comes with
a hook's first such method: before it there is nothing to inherit, and a keyword left out
stays "no hook", so none is wired by default. **They are grouped in `ports.md`, not in
code** -- prompt text, what a turn may hand over or run, after the turn. Records would
shorten the signature and give a type per group to learn, and `Plugins` went for reading
as the way to wire any plugin; grouping in code is weighed again at ten hooks, or once a
deployment passes one group's hooks together. `HOOKS` in `test_architecture.py` lists
them, so a new keyword fails there until it is written beside these rules. **Not taken:
recognising which hooks an object implements** from the methods it has:
`Instructions.text` and `TurnInstructions.text` share a name. *(2026-10-26.)*

**Inside `LocalSessions`, a function that needs the layout takes the `Layout`.** The
folders, backend and three fences took folder names one at a time, each defaulting to
the shipped name, so a new caller could forget one and lay out or fence a renamed
deployment's session under the shipped name, silently. One required `Layout` is all of
them; `Layout.made_dirs` and `Layout.shell_read_only` name the two sets spelled out
twice each. The same went for `unrouted_denials` and the backend kit, whose `make` now
returns `(Config, backend)`. Kingfisher's own backend serves any path, so a kit
spelling a shipped name passes against it either way; each kit is also driven against
a backend serving only the layout's folders, which is where that shows. *(2026-10-17,
from a review of the plugin work.)*

**Sessions are always named.** `Kingfisher`, `run()` and `stream()` refuse to run
without them. The sessions plugin is the sandbox and decides where each caller's files
are, so a default would be a guess, and a guess there is the leak a deployment replaced
it to avoid. The command names `LocalSessions` in `cli/configured.py` unless
`KINGFISHER_SESSIONS` names others. `graph=` is kept and never stands in for sessions,
since a turn's inputs, leavings and lock go through them whatever runs the agent.

**The command takes no plugins but its sessions.** `KINGFISHER_PLUGINS` named a function
returning a `Plugins` record, because the command builds its own `Kingfisher` and has no
call a deployment could pass keywords through; code building its own passed them as
keywords all along. It went when a deployment needed per-turn text from the command: the
setting asked for a module on the import path for what is a sentence, and the record read
as the way to wire any plugin, which it never was. The command now runs every port but its
sessions as kingfisher's own, with a turn hook of its own that sends what it is given, and a
deployment needing another plugin builds `Kingfisher` in its own code. A leftover setting
is refused rather than ignored, since what it named would silently stop applying. **Not
taken: one setting per plugin**, which kept the command's reach at the price of seven
settings and lost the factory that builds plugins sharing a connection. **Not taken:
per-turn text on `Request`**, a second source beside a wired hook, which raised which of the
two an agent saw. `--tell TEXT` on `run` and `decide` fills the command's hook. A pause keeps
no text, so `decide` takes it again, as it takes the caller again. *(2026-10-23.)*

**A hook missing a method is refused at startup, not in a turn.** The
protocols were annotations only, so a hook without one of its methods started cleanly and
raised `AttributeError` in whichever turn first asked -- possibly hours later, in a turn
that had nothing to do with the mistake. Startup is where the deployment wired it, and the
refusal names the keyword, the class and each missing method. The methods are read off the
protocol, so one added to a protocol later is checked with no other edit, which is what
lets a hook grow a required method rather than an optional one found by name. Which
keywords are hooks, and the protocol each takes, are read off `__init__`'s annotations, so
a hook added to the signature is checked with nothing beside it to extend. A class of the
deployment's own with every method was taken whatever it subclassed. **Not taken:** a
table of the hooks beside the signature, which said again what the annotations say;
checking signatures as well, which would refuse a hook taking `**kwargs` that works.
*(2026-10-26. The check by method reversed 2026-10-27, below.)*

**Every interface is an abstract base class, and a hook subclasses its own.** The ten in
`core/interfaces.py` were Protocols, matched by shape, and two already worked only as base
classes: `Sessions` carries its async twins and `CommandRunner` its `local`, which only a
subclass inherits, so a class matching either by shape lacked them, and `Kingfisher` already
told a deployment to subclass `Sessions`. The hook rules above give a hook's next method a
default in a base class. As abstract base classes, Python refuses a hook missing a method
when the deployment makes it, which is earlier than `Kingfisher` could and names the
method, so the 2026-10-26 objection to `isinstance` -- that it could not say what was
missing -- no longer holds. `Kingfisher` refuses a hook that does not subclass its interface,
naming the keyword and the interface, and `KINGFISHER_SESSIONS` such a result, both when
wired; a runner is made per session by `runner=`, so `LocalSessions` refuses such a one the
first time a session opens. The hooks and the runner go through `refuse_unless_subclass`,
public for a plugin taking an implementation of its own; a setting keeps its own refusal,
since it also builds a `Mapping`, which nobody subclasses. The method-by-method check went. **Not taken:** keeping a hook
taken by shape beside the base class, which is two ways to write one and leaves a shaped
hook without the defaults; plain functions for the single-method hooks, which cannot grow
the required method the hook rules add. *(2026-10-27.)*

**`Config` holds what the core reads.** The shell's fence and `PATH` additions are
`LocalSessions`' settings, as `ShellSettings`, and `KINGFISHER_SESSIONS` and
`KINGFISHER_PLUGINS` were the command's: nothing in the core read any of the four.
`LocalSessions()` reads `KINGFISHER_SHELL_SANDBOX` and `KINGFISHER_SHELL_PATH_EXTRA`, so
one `.env` fences the command and a library deployment alike, and `shell=` decides in
code. `doctor` and `kingfisher list` ask the sessions how they are fenced, as
`Kingfisher.origins` does, rather than read a setting that may not be the one applied. **Not taken: a `Config.shell` record**, which keeps one
plugin's settings on the core's record under another name. **Not taken: leaving them
flat** -- that is how the core's record came to configure a plugin and the command.

**Two public addresses.** `kingfisher` is for embedding and tool files: `Config`,
`Request`, the results, `Session`, `Capabilities`, the errors, `run` and `stream`,
seeding and `inventory`, `ToolContext` and `ToolSpec`. `kingfisher.plugins` is for
writing a plugin: the interfaces, the records they speak in, and kingfisher's own
implementations. Everything else is private and may move with no deprecation window: at
0.1.0 a caller on an old spelling changes one import. Both are lazy tables: `import
kingfisher` is 5.0ms and `kingfisher.plugins` 5.1ms, against 909ms and 3,143 modules for
`Kingfisher`. *(Measured 2026-10-17, Python 3.12.7, best of seven fresh interpreters.)*

**One session, one handle.** `Kingfisher` keeps what is asked of the service -- `run`,
`stream` and their twins, `session`, `sessions`, `reap`, `origins` -- and one session is
asked through the `Session` that `session` hands out: `pending`, `artifact`, `result`,
`memory`, `forget`, `turns`, `rewind`, `files`, `size`, `delete`, each with an `a` twin.
It replaced `SessionInfo` and five pairs of id-taking methods, some of which checked
`source_ids` and some not, so whether a caller could act on a session depended on which
method was asked. `session` checks no caller, since a session is open to whoever holds
its id (*Reversed: a session answers only callers in its datazones*), and answers `None`
only for a session that is not there. The handle keeps its backend, so asking it twice
opens one sandbox, not two.

**Not taken: `s.run(...)` on the handle.** It would be a second way to start a turn,
and a first turn makes its session, which no handle exists for yet. *(2026-10-17.)*

**Not on it: `LoggedRunEvents`.** It is the default, so naming it gives a deployment
nothing, and it loads langgraph: 279ms and 834 modules, against 39ms for the interfaces.

**A caller means a caller outside this wheel.** The command may import anything, but a
name on either address comes through that address:
`test_a_consumer_uses_the_library_only_through_its_public_api`, by name rather than by
file. `kinds_at` is on the door because
`test_the_whole_job_is_reachable_through_the_front_door` names it as the job. **Not
taken: freeing whole command files from the door.** They use public names too and would
drift to deep imports with nothing red; held by name, putting a name on an address turns
every deep import of it red.

**Which address a name is on says who it is for, and `WITNESSES` says who asked.** One
table per address, keyed by `LAZY_TABLES` so a third door cannot open without one:
`document`, `embedder`, or `interface`, which a second rule holds to a class in
`core/interfaces.py` so the word is a claim about the tree. It was swept out with the
layer rules it was filed beside, and for a week the record asked for a witness and
nothing checked; nothing slipped through -- the root door shrank by the seven names that
moved to `kingfisher.plugins` -- so what was lost was the next name. Restored
2026-10-17. *(2026-10-17, from an architecture review.)*

**Three listings per address, held to each other.** `__all__`, `_EXPORTS` and the
`if TYPE_CHECKING:` stubs agree, and a stub is written `X as X`, which under PEP 484
makes it a re-export. `__getattr__` returns `Any`, so a name without a stub imports,
passes every test and is untyped.

**A package's `__init__` imports nothing, or does it lazily.** It runs before every
submodule, so one eager re-export reaching the runtime puts most of a second in front of
every import beneath it. `core/`, `core/definitions/` and `core/agent/kinds/` import
nothing: each kind is 5.2ms, where `import deepagents` alone is 845ms. *(Same
measurement.)*

**A folder table lists what the package's other folders take from one folder.**
`core/access/__init__.py` is the first: a lazy `_EXPORTS` and its `X as X` stubs, carrying
exactly the names imported from outside the folder, so a move inside it edits the table
rather than its importers. The split that made `reach.py` edited an import in ten files
outside the folder, where a table would have changed seven of its own entries. It is not
an address and not an interface: nothing outside the wheel is told to import it, so it
has no witness, and no `__all__`, since nobody star-imports a private folder; the two
listings left are held to each other as a door's are. Lazy because every module in a
folder loads its `__init__` first, so an eager re-export would have each load all the
others -- the shape `test_no_module_in_the_package_can_reach_itself` refuses -- and where
folders loop, as `core/agent` and `core/session` do, a real import cycle. The public tables keep naming the module defining each name,
so the startup check finds a public name in one step. `FOLDER_TABLES` and
`test_a_folder_with_a_table_is_reached_through_it` hold it. A pilot: whether another
folder gets one waits on what this one cost, and so does how the plugin rule reads a
table, since no plugin takes anything from `core/access`. *(2026-10-19.)*

**The rules**, all in `tests/unit/rules/test_architecture.py`:

  - **`THIRD_PARTY`**, a per-folder library allowlist, deny by default, so an upgrade
    is a list of files rather than a search. The runtime goes to `core/agent`,
    `core/session`, `plugins`, and the three kinds that must name its types:
    `core/definitions/skills`, `core/definitions/tools`, `core/definitions/middlewares`.
  - **The startup check**, imported for real in a fresh interpreter, replacing hand-kept
    tables of light and heavy names: `test_importing_kingfisher_loads_nothing_installed`,
    `test_the_command_starts_without_the_agent_runtime`, and
    `test_a_public_name_that_runs_no_agent_loads_no_runtime` for every name outside
    `RUNS_AN_AGENT`. `langchain_core` counts as the runtime, since `ToolSpec` names no
    langchain type.
  - **`RECORDS` touch nothing outside the process**, so a record can be built without
    a workspace behind it. A method call is caught by its name whatever it is called
    on, a bare `open` wherever the module has not bound the name itself; a dynamic
    import or a `getattr` is not, since the rule makes the easy violation loud rather
    than the determined one impossible.
  - **The flat core writes nothing to disk** except `core/workspace.py`, asserted to
    write, so a move fails rather than excusing nothing.
  - **`test_only_one_module_changes_a_mode`**, over the whole package: scoped to a
    folder, it went on passing over one that no longer held the owner.
  - **The definitions never reach what builds from them**: nothing in `core/definitions/`
    or `core/access/` imports `core.agent`, `core.session` or `core.service`, at any
    scope or through any module between, since importing `core.reporting` reaches
    `core.agent` without naming it.
    `test_the_definitions_never_reach_the_code_that_builds_from_them`.
  - The two plugin rules above, and `WITNESSES`.

  Gone with what they described: the layer rules, `HARNESS_EDGES`, and the domain
  rule, whose guarantee is `RECORDS` now.

**Not a portability claim.** Kingfisher is an adapter over deepagents, and another
framework is out of scope rather than scheduled. Nothing declares what a runtime is --
three modules of `core/session/` read it, `runtime`, `stream_chunks` and `graph_state` --
so a second would begin by discovering that interface, which is the right order: one
derived from one implementation is shaped like it.

**Where the kinds sit.** Each of the five is a directory under `core/definitions/`: a
file somebody authors, its reader, and a registry of what was found. `DEFINITION_KINDS`
names them, `test_kinds_holds_exactly_the_kinds` holds the folder to it both ways, and
`KINDS_HELPERS` names the loose modules. Where a kind meets deepagents is
`core.agent.kinds`, a module per kind -- except skills, which deepagents reads itself
and `core.definitions.skills.registry` asks, and agents, which are the graph
`core.agent.assembly` builds. `declared_middleware` keeps its prefix so it does not read
as a second `middlewares`. The direction is held by the rule above: until it was, an
import of `core.agent.prompting` at the top of `core.definitions.subagents.spec`
passed ruff, ty and the whole suite. *(Measured 2026-10-17; held 2026-10-28.)*

**The kinds do not share an implementation.** Each resolves `source::name` its own way
-- `split_reference`, `split_qualified` -- so a change for one is not argued past the
others; the shared part is the grant vocabulary in `core.access.capabilities`. The
exception is `core.definitions.documents`, since agent and subagent formats reflow a
prompt identically; `SHARE_A_DOCUMENT_READER` holds it.

**Not taken: a package per concept.** Drawn in full on 2026-09-04 -- fourteen modules,
each kind's format beside its runtime half -- and measured: a concept's files changed
together in 13-29% of their commits, the tightest co-change pair ran across the boundary
it would draw, and eight of the fourteen would have imported deepagents. The new shape
gives the same answer.

**A group shares a subject, not a layer.** `plugins/sessions/sandbox/` is one policy
and the kernels that carry it, where being wrong is a security failure. Before moving
any of it: `tool.ty.overrides` names the two files importing `sandlock` by path, and a
file it no longer matches loses its exemption in silence.

**An import cycle is removed, not reordered.** One resolved by luck of import order
until a cold import failed; `test_no_module_in_the_package_can_reach_itself` refuses
the shape.

**A dot reaches down, a full path up or across.** A module imports its neighbours and
anything in a folder below its own with a dot, `from .store import ...` and
`from .middlewares.recorder import ...`, and anything else from `kingfisher.`. Held both
ways: ruff's `TID252` refuses `..`, nothing asks for the dot where it belongs, and a
tree allowed either spelling grows both. Every lazy table is exempt, a folder table as
much as a door, so a stub names the module its `_EXPORTS` string does.
`test_a_dot_reaches_down_and_a_full_path_up_or_across`.
*(2026-10-19; a child folder was spelled in full until 2026-10-29.)*

The dot reaches down for shorter lines where a folder takes from the ones below it, as
`core/definitions/catalogue.py` takes from five. The price is a second spelling: of the
51 modules a folder above imported, 31 were imported from beside or elsewhere too, so a
search by a module's full path misses the import from above. A move that leaves one
behind fails `ty` as an unresolved import, which is what makes the price small.

**A file is split where its history already splits it.** Two definitions belong
together when a commit touched both. Git's default hunk header names any line in column
one, which inside a long class reports every method as the class, so `.gitattributes`
sets `*.py diff=python`. Co-change cannot tell a cohesive file from a tangled one; the
width of one commit can. By this test workspace/fs.py became six modules, and the
backend was refused, then split when commits edited only its guards.

**This round's splits were the maintainer's call, and each cut was counted before it
was made**, as how many commits touching one half touched the other, moves left out.
Taken:

  - `plugins/sessions/backend.py`, its shell to `shell.py`: 6 of 32 crossed.
  - `cli/health.py`, to `health_definitions.py` (0 of 20), `health_isolation.py` (4 of
    17) and the shared `check.py`.
  - `sandbox/confinement.py`, the macOS profile to `sandbox_exec.py`: 10 of 20, half of
    it parameter plumbing.
  - `core/access/source_ids.py`, who reaches what to `reach.py`: 3 of 8, thin evidence.
  - `core/access/source_ids.py` again, its `source_ids.yaml` reader to `policy.py`, the
    module already named for reading it: 1 of 5, none touching the reader alone. Thin
    as well, and taken for what the reader imported: `core.definitions.fields`, which
    imported the vocabulary back, the one cycle in the tree. *(2026-10-19.)* `policy.py`
    went with the file it read, in *Reversed: `source_ids.yaml`*.
  - `core/session/runtime.py`, the stream reader to `stream_chunks.py` and what a turn's
    graph holds at its end, pauses included, to `graph_state.py`, the message conversion
    both read staying: 5 of 26 crossed, moves and renames left out.
    `ModelUnavailableError` went to `provider_errors.py`, which decides when a provider's
    error is one. *(2026-11-10.)*

Left whole:

  - `cli/__main__.py`: parser, `main` and body change together; 14 of 22 crossed.
  - `core/inventory.py`, a hub: 25 of 36 commits on its helpers touched it too.
  - `core/agent/assembly.py`: `build_agent` alone is 473 lines in one cluster.
  - `core/definitions/subagents/spec.py`: a new field lands in three of its lists at
    once, kept together on purpose.
  - `core/agent/middlewares/builtin_tools.py`: its shell notes, description rewriters and
    call checks read as three files, but since #863 made it one middleware, 4 of 7
    commits on the descriptions, 6 of 9 on the calls and 4 of 5 on the shell notes
    changed `BuiltinToolsMiddleware` too. A review proposed the split by counting the
    three parts against each other and leaving the class out. *(2026-11-09.)*

**`core/service.py` is three files, on the maintainer's call.** `Kingfisher` sets up
and builds the agent; `Preparation` in `core/session/preparation.py` is a turn before
its agent runs; `Running` in `core/session/running.py` is `run`, `stream`, their twins
and the settling after. History did not ask for it: 19 of the 27 commits touching the
opening half touched another part, about where `cli/__main__.py` was left whole. Parallel
work decided it: of 11 pairs of pull requests open at once on `service.py`, 6 edited
places apart in one file, and cut this way 9 would have edited separate files. The cost
is that most turn changes open two files, and each mixin declares what it borrows from
`Kingfisher`, which `ty` holds. *(2026-10-17.)*

**Grouped by what a class is, for whoever is looking.** "What does kingfisher wrap an
agent in" is one package, `core/agent/middlewares/`, held through bases by
`test_kingfisher_keeps_its_own_middleware_in_one_package`. It took `HostPathError` from
250ms to 16ms once `host_paths` named no runtime class.

**Not taken: splitting `config.py` by its parts.** It reads as three -- model records,
workspace paths, the deployment record -- but of 36 commits on 2026-09-04, 20 landed
only in `Config`, five only in the model records, and five reached two or three. The
churn is a record gaining settings.

## The architecture rules

**Architecture rules are mutation-tested, not trusted.** All 44 were audited; 43 held
and one had lost its subject. Three of them exist *because* a rule had stopped working
silently. *(2026-08-18, `mutating-the-architecture-rules.md`.)*

**Six guards that could not fail, and one that cannot be made to.** A review mutated
every branch the last ten slices added -- 104, 97 biting -- and the survivors were all
in rules written days earlier, which is where they always are. Each was correct and held
by nothing, and was fixed by reaching its subject:

  - **`bar_chart` scrubs three cells and the rule reached one.** The fixture always put
    the bad character in the *label*, so dropping the *title*'s scrub left 137 tests
    green while the SVG stopped parsing.
  - **Two of the three characters XML admits were reached by nothing**: the rule drove
    the tab alone. All three now, asserted on the file's bytes, because XML normalises
    a carriage return on the way *in*.
  - **`doctor` has to answer on a workspace nothing has laid out.** Removing its
    session scan's guard left the suite green while `examine` raised
    `FileNotFoundError`, which it does not catch.
  - **And the scan's `is_dir` filter was indistinguishable from `True`**, since no
    fixture put a non-directory in `sessions/`.
  - **The traversal refusal was driven on one half.**
    `test_a_path_that_climbs_out_is_an_error_on_the_result` lacked `way`, so `adelete`
    could pass a malformed path through with the suite green.

**The sixth cannot be given a rule, and that is the finding.** `activated_subagents`
lists what the agent the build *opened* delegates to, rather than what every reachable
agent does, because `Capabilities.subagents` may only narrow that agent's declaration.
Collapsing it to the broader answer left 243 tests green, because only `"*"` lets a
request's name survive an agent's ceiling, and `"*"` is every subagent in reach, so the
union equals it; the branch for no agent is unreachable. The narrower answer is kept,
right by the rule rather than by coincidence, and the premise is pinned instead:
`test_a_request_is_refused_a_name_only_by_an_agent_that_offers_every_subagent` drives
all three shapes, and widening the refusal reddens it. A guard that cannot be
distinguished is usually deleted; here recording why beats both deleting it and
pretending a rule exists. *(2026-10-16, from an architecture review.)*

**A rule matching one spelling of a reach matches one spelling.**
`test_only_the_confinement_module_calls_resolve_directly` required an `ast.Name` reading
exactly `confinement`, so it saw two of the six ways to reach that `resolve`: an
aliased import, the dotted chain and `getattr` walked past it. Measured by writing each
into a real production file and asking whether the rule failed -- a matcher can be
right about a string and wrong about the repository. The rule now resolves the module
-- bound names, flattened attribute chains, the direct import, `getattr` with a constant
-- and two parametrized rules beside it pin the six spellings it must see and five near
misses it must not, because the matcher is what is asserted.
`test_an_aliased_import_reads_the_name_it_renames` had taught this already and was not
carried to the neighbour. *(2026-10-12, from an architecture review.)*

**Rejected: a rule against prose naming a module that is not there.** Four stale claims
were found in one session -- among them a refusal naming access.yaml and the
catalogue's docstring describing three modules that had left it -- and three were caught
by a test, so a rule for the fourth looked worth having. Measured, it is not. Of
sixty-one module paths in `src/` prose, twelve do not resolve: **seven illustrative**
(vendor_a/fetch.py is a *workspace's* layout), **three deliberate history**, **two
rot** -- ten false positives to two, separated by tense and intent, which no pattern
sees. And it would not have caught its motivating case: the docstring said "`agents`,
`skills`, `subagents` and `tools` are one module each", bare words that a rule loose
enough to catch would fire on everywhere. `test_no_code_cites_a_document_that_is_not_there`
works because `docs/` holds few paths and none illustrate. Whoever measures again: a
first pass resolved three names out of `.venv`, where deepagents' own skills module
made a skills.py look real. *(2026-09-06.)*

**The prose was swept on 2026-10-12, and what it got wrong is the record of why.**
Fourteen claims, each measured before being changed, with the rejected rule's reasoning
still standing, so the discipline is the only guard. `CLAUDE.md`'s own paragraph on the
sentences worth keeping cited, as its example, a rule that has never existed; two more
named renamed rules and one a retired test module. Of six candidates, two were
*fragments of a wrapped name* that a line-by-line search reads as whole -- a search for
this has to join wrapped lines first. Two claims were dead: `withheld_by_kind`'s
default-axis guard misstated the default and cannot change a report, and stays because
it skips `names_of()`, which reads the catalogue; an unreachable `'none'` fallback went.
Two were behaviour: a shadowing private tool printed twice, and `name_of`'s string guard,
which stops a middleware's name rendering as `<property object at 0x...>`, had no case.
*(2026-10-12, from an architecture review.)*

*Swept again on 2026-10-16, and `LAYOUT_VERSION` is why the discipline alone is thin.*
A change dropped that constant and touched no document, leaving `docs/upgrading.md`
promising a refusal that was gone and an entry here deferring a fix to it -- an entry
deferring to nothing. Measured, `ensure_layout` on an old workspace neither refuses nor
rewrites its marker, worse news than the promise. Four more: `files_for` documented as
refusing an id it now created; `kingfisher seed` said to need only
`KINGFISHER_DEFINITIONS_DIR`, when it refuses without `KINGFISHER_ASSETS` or `--from`;
`system_prompt` called a public export; the contract kit's import cost written as 103
modules against 3,104. A measurement in prose rots one way -- the number that made the
argument is the one nobody re-runs. *(2026-10-16, from an architecture review.)*

*Two stated reasons corrected the same week, both found by mutation.* The recorder's
docstring credited its position first in `tool_guards` with three properties; moved
last, only `test_the_arguments_recorded_are_the_ones_the_model_wrote` notices. Being
inside deepagents' eviction comes from being custom middleware at all, which deepagents
lands after its own, and seeing what a deployment's middleware left comes from that
being appended last, held by `test_what_a_deployments_middleware_left_is_recorded`.
And `_without` in `core.agent.middlewares.builtin_tools` claimed that removing
deepagents' host paths by block made
`test_deepagents_host_paths_reach_only_a_shell_on_this_host` fail on a merged section;
matched by substring instead, it still passes, since absence holds however the section
goes. The premise is sound, so it got the rule it was missing, which bites on all three
half-cuts. *(2026-10-16, from an architecture review.)*

**Two prose rules that do hold, and why they are not that one.** Cutting the prose left
three docstrings promising a list the cut dropped -- *"the last of three parts --"* --
and a comment citing `formats.md` by line number, with every check green. That rejected
rule ran 10 false positives to 2, because "does this module exist" needs tense and
intent. **"Does this sentence end" is syntax**: 2,705 docstrings, *zero* false
positives, all three caught; a line-number citation matched twice in the repository,
both stale. A rule is fragile when it has to read intent, not because it reads prose.
*(2026-09-07.)*

**A prose root is any package, not only a top-level one.** `_prose_roots` read one
directory deep, so a package that moved down a level took its references out of the
pattern rather than into the failures: the rule goes quiet rather than red, the one
failure it cannot report about itself, and the one a move causes.

**The cost is that shorthand is refused.** Eight of the ten references this found were
layer shorthand like *harness.agent*, which resolves for a reader who knows the layer.
Refused deliberately: a name that resolves only by knowing its layer goes quiet when the
layer changes, so spelling it from the package root is what makes it checkable.
*(2026-09-10.)*

**A third rule for the same blind spot: what a class body declares.** The two rules
asking whether anything reads a definition cannot see a bare annotation in a class body,
and three lived there -- among them `Sessions` declaring `_claims: Path` where **nothing
set `_claims`**, so the call it invites type-checks and does not run:

    ty:     All checks passed!
    pytest: 28 failed -- AttributeError: 'Kingfisher' object has no attribute '_claims'

A mixin's declarations state what it needs of its host, so one it does not read is a
requirement that moved or never was. `test_no_mixin_declares_what_it_does_not_read`
asks it of every class whose annotations are a requirement -- not a dataclass's, which
are its constructor.

**What that rule still does not see is a property.** `Surface.ambiguous` had no caller
while the run report asked `Offering.ambiguous` directly; it was deleted rather than
guarded, because a rule would have to decide about properties read only by tests, which
was answered the other way for `GrantedOnlyMiddleware._allowed` on 2026-09-24. The
claim that the backend's guards had never been edited was re-measured and reversed on
2026-09-23. *(2026-09-24, from an architecture review.)*

**And one resolver where there were two.** `model_for(spec, override=...)` only handed
`spec.wanted` to `resolved_model`; the adapter is gone and callers pass `spec.wanted`,
which says where the answer comes from. The rule stays in
`core.definitions.subagents.rules`. *(2026-09-24, same review.)*

**Four guards from the last two weeks could not fail, and each failed the same way: the
fixture could not tell the fix from the bug.**

  - **The skills half of the audience fix.** The subagent declared a skill its agent
    already granted, so "a skill only a subagent declares" did not exist in the fixture;
    one word, `spare` for `routine`, repaired it.
  - **`ls` listing a route's own stand-in row.** The control drove `/outputs`, which is
    not a route; driven on `/inputs` it bites.
  - **A threshold where a pinned set belongs.** `assert len(_readers(shipped)) >= 2`
    against nine, a commit after the same shape was deleted elsewhere.
  - **Four refusal branches on the async path.** `ToolFailureMiddleware`,
    `WorkspaceToolPathsMiddleware`, `GuardedTool._arun` and `PermittedBackend.aread`
    were held on the sync half alone; the `way` fixture now reaches them.

**Mutate the thing the guard guards, and if the suite stays green the fixture is the
suspect, not the rule.** Every one of these had a sibling that bit, which is what made
them look covered. *(2026-10-15, from an architecture review.)*

**`docs/upgrading.md` runs newest pull request first, and that is now enforced.** Every
section is inserted at the top, so two pull requests landing together conflict there:
#936, #970, #972 and #977 each did, and each was resolved by hand. The existing rule
catches the markers of a conflict left *unresolved*, which is the loud failure; a
resolution that put the older section above the newer one read as ordinary prose and
nothing noticed. `test_the_upgrading_notes_run_newest_pull_request_first` reads the
number out of each `## ` heading and refuses a pair that climbs -- non-strictly, because
#617, #694 and #699 each name two sections. It is the only file in the tree using the
convention, measured rather than assumed, so the rule names that one path. *(2026-10-20,
from an architecture review.)*

**A count of the tree's own files was wrong from the day it was written, in five
places.** "All four shipped CSV tools" stood in the comment above `MAX_FIELD_BYTES` in
each of the three tools that carry it, in `guides/tools.md` and in the entry above --
and there were three, at the commit that wrote it and at its parent. `csv_profile`'s
copy named its two siblings three lines below the word *four*. Not drift, and so not
something a freshness rule would have caught: a count is a claim about the tree that
reads exactly like one that was measured. Corrected to name the set instead of counting
it, and `PARSES_A_CSV` pins that set both ways beside `FETCHES_A_FILE`, whose own
docstring already recorded this failure -- *wrong twice: once as a count*. The rule
beside it asks whether each parser takes the limit from the reader and converts its one
failure, which the behavioural rules ask per tool and so would not ask of a fourth; it
reads the syntax rather than searching for the words, because `MAX_FIELD_BYTES` is named
again in the refusal message and the comment above it writes `_csv.Error` -- as
substrings, both halves stayed green through a rename and a retype. The measurement in
that sentence was right and nearly got corrected along with the count: 0.6% is the
200,000-character cell the tests feed, not the 131,072 threshold, which is a 256th of
the cap. Both are said now. *(2026-10-20, from an architecture review.)*

## How much a comment says

**Reversed: "match the surrounding density".** The convention asked every comment
to explain why, and a new one to match the length of those around it. The second
half compounded the first: a file of long comments stayed long, because a short one
there read as an oversight, and nothing in the rule pointed the other way. Measured
before changing it: 53.6% of every non-blank line in the repository was comment or
docstring -- 27,889 lines of prose against 24,124 of code, and the ports module at
351 prose lines out of 359.

**The rule is a test now, not a quantity.** A comment earns its place only if
removing it would let a competent editor make a change that is wrong. That keeps the
reason a named factory's own exception is deliberately not wrapped -- delete it and
someone helpfully wraps it -- and drops a paragraph restating it at greater length.
That reason lives in `guides/ports.md` now, and `test_named_backend.py` holds the
behaviour.

**Four kinds were named as always-cut**, because a test alone drifts: repo history, a
paragraph restating the one above it, framing that announces an argument instead of
making it, and a contract the signature already states. The history ban is the one
that matters: reversals are recorded *here* so the argument is not re-run, which makes
the copy in a docstring the redundant half.

**What it did not rest on: deduplication.** The first pass assumed source prose
largely restated `docs/`, on the strength of `wiring.py`, whose docstring then shared
near-verbatim paragraphs with *Wiring a store*. Shingled against the whole of `docs/`,
that is 1.4% of source prose -- 288 lines of 21,051. `wiring.py` was the outlier, so
the cut had to be justified as losing information rather than moving it.
*(2026-09-07.)*

**No test guards this, deliberately**, which is the same finding as *Rejected: a rule
against prose naming a module that is not there*. CI cannot see this change at all:
deleting every line of prose in the repository passes `ruff`, `ty` and `pytest`. The
floor is the keep-test applied while editing, not a check afterwards.

**A rule against citing a `_private` or `test_*` name that is gone was declined a second
time**, after sixteen such citations were repaired by hand on 2026-10-15 -- among them
a function renamed in the very module whose comments still named it. This time it
was measured against definition names rather than module paths. 307 citations, 211
distinct: 275 resolve here, 16 resolve upstream in the two places whose subject is
upstream -- `findings.md` and `src/` comments, which name `_tool_error` and
`_compile_spec` because deepagents' shape is why this code has the shape it has -- and
16 are the record deliberately naming something gone, since an entry about a deletion
has to say what was deleted. Sixteen true against sixteen pinned by hand, where the
module-path rule measured two against ten. Against it: the pinned set grows every time
an entry records a removal, so the rule taxes the writing it protects; and resolving
the names costs a walk of `site-packages`, which took one test file from 0.8s to 6.3s.
A rule whose whole yield is a list of things already fixed is not worth that. The
discipline stays the guard.

**Trimmed to the rule, 2026-10-17.** The test above held and the code had not followed
it: `src/` carried 8,447 lines of comment and docstring against 13,237 of code. A pass
over every file kept each reason that stops a wrong change, cut to its shortest --
usually one line -- and took out the history, restatements and cross-references,
leaving 4,734. It was checked by machine rather than by reading: every file's syntax
tree, docstrings removed, equals the one before, so the pass changed no code. What only
a comment recorded -- a measurement, or the evidence behind a decision -- moved to
`findings.md` or beside its decision here, and CLAUDE.md says that a reason needing
more than about three lines goes here.

**What only a comment recorded, kept here.**

- `core/interfaces.py`: by its folder's own clock, a session read 10,000s idle right
  after a turn finished in it, which is why `mark_used` is part of the interface.
- `core/config.py`: in the window `claim_stale_after` closes, a second caller took a
  session while the first turn was still running, and the first turn then finished.
- `core/session/model.py`: before the turn lock, a turn simply vanished -- both callers
  got an answer and a run directory, and the conversation kept no record of one.
- `core/session/methods.py`: listing sessions takes one call, measured at 0.22ms for fifty.
- `core/workspace.py`: no `.gitignore` is written, because a shipped one listed two of the
  five things a workspace holds; `Library/` fell outside it, and `git add -A` in a real
  workspace offered to commit a 21MB pip cache.
- `core/origins.py`: spelled out in full the origins line is about 450 characters;
  relative, about 240, and the relocated entries are the only absolute paths left in it.
- `core/layout.py`: denying the offloads folder and not its pair refused the file tools a
  32-byte result and handed them a 101KB one.
- `plugins/sessions/backend.py`: one file supplied with `--input` came back from a search
  as two matches with one path between them, on every pattern.
- `plugins/sessions/shell.py`: before `shell_env`, the shell read `~/.aws` and
  `~/.config/gh` straight through the fence; a runner of kingfisher's own would be 110
  lines of upstream's truncation, timeout and exit-code shaping, copied and kept in step.
  Paid since 2026-10-20, when upstream's kill was found to leave the shell's children
  running: *Confining the shell* says why, and a test holds the copy to upstream.
- `plugins/sessions/sandbox/confinement.py`: before `with_supplied_runner`, a runner
  declaring `local = False` ran its command with no wrap, while `Confinement` still
  reported `mechanism='sandbox-exec'` and `confined=True`.

## The size of the test suite

**A test goes if it is one of four kinds, and never if the keep-list holds it.** The
kinds: the async half of a pair whose async method is its sync twin with `await` added,
which `test_async_twins.py` holds instead; the ordinary case its own edge-case tests
already drive; a rare input where little is lost; and a past bug whose only harm was the
model being shown something less useful for one turn. The keep-list: who may reach what --
grants, the fence, datazones, a result's audience; data lost, overwritten or leaked; and
money spent or a turn failed. Kind four is what the model is shown, not which refusal
fired: a `match=` on a refusal's sentence is how the suite tells refusals apart, as
*Rejected: deleting the tests that only assert wording* measures, and it stays. A test that
an older ledger row is still read holds the decision that one is, and goes only with it.
*(2026-10-27.)*

**The answer changed because the rate did, not the redundancy.** Read in full,
`test_ledger.py` and `test_clearing.py` -- 182 items, both written since September --
hold three tests whose every check another test makes, each the ordinary case its edge
cases repeat as their starting point; the four kinds took about fifty, on one reader's
sort. The suite meanwhile went from 2,002 items on 2026-09-21 to 4,798 on 2026-10-27, about
430 test functions a week, so a cut by redundancy alone buys back two days of it.

**A cut is confirmed by breaking what the keep-list guards.** The deletion list is frozen
first, for the reason *Neither coverage nor kill-set can authorise a cut* gives. Then the
keep-list's files are mutated -- `core/access/`, the narrowing and guarded-call
middlewares, `permitted_backend.py`, `plugins/sessions/sandbox/`, the store, ledger,
transcript, files and disposal of `core/session/`, `plugins/sessions/backend.py`,
`folders.py`, the recorder, `caching.py`, `clearing.py`, `models.py` and `step_budget.py`
-- and each mutant is run against the tests about to go. One they catch is run against the
reduced suite, and a mutant nothing left catches brings its test back unless one line says
why nothing is lost. For an async half the excused twins are mutated too, being where an
async test's own catch lands.

**An async half goes only where its twin is a copy.** 44 of the 60 pairs in `src/` are,
once four that did the same in other words were respelled; `narrowing` and `model_reply`
wrote `refused if refused is not None` where the sync half wrote `refused or`, which agree
because a `ToolMessage` is always true. The rest are in `DIFFERS` with the reason each must
differ, the async turn loop among them, so a test about one keeps its async half: one in
that method's own file, one driving `GuardedTool._arun`, which only a compiled subagent's
tools and `eval`'s calls reach, or one whose check only an async turn can fail, as a
plugin run on the event loop is. The comparison ignores hints, an awaited handler being
typed differently, and requires an `await`, since a twin whose `await` was dropped is
otherwise its sync method exactly.

**About one, not reaching one.** Every async turn passes through the loop, the caching and
attachments hooks and the `Sessions` defaults on its way, and *reaching* would have kept
212 of the 257 halves the gate let go, nearly all for code they were never written about.
The loop is held where it is the subject, in `test_steps.py`, and the defaults by the
checks in `tests/checks/sessions.py`. The gate alone kept one half: its breaks turn a comparison round and never
drop a branch, and a branch dropped from `GuardedTool._arun` is the bug
`test_an_artifact_survives_the_wrapping` records. Of its 299 mutants, a test that stays
caught 280, nothing caught 18, and a doomed half alone caught one, the `cached` check in
`turn_instructions.py` turned round; 231 halves went and 27 stayed. *(2026-10-28.)*

**Kinds two to four, read the same way in every slice.** A test whose every check another
makes still stays when what it guards is on the keep-list:
`test_a_written_mark_is_used_as_written` repeats the mark-beside test, and a capped mark
rebuilds the cache early. Kind four is the model, for one turn: an index missing ids after
a summary loses them for the conversation, and a person reading `kingfisher list` is not
the model, so neither is kind four. The gate adds one structural break to each keep-list
line a doomed test runs -- a branch made unreachable, a statement dropped -- since the
operators never drop one. Of the 294 items in `test_ledger.py`, `test_clearing.py` and
`test_list.py`, 52 went; the last gave four, being nearly all who may see what under
`--as`, or an exit code telling a script every run will be refused. Of 883 breaks, no
doomed test noticed 299, a test that stays caught 575, and a doomed test alone caught
nine. One brought its test back: a resume's rows dropped from its exchange, which the next
message and every later index then miss. The other eight lose nothing -- four the
read-miss note kind four lets go, a size label, a `.json` suffix, a gap in numbering, and
the files of a turn a crash cut just before a resume, kept past their rounds.
*(2026-10-28.)*

**A control beside its escape stays.** Where one test drives both a refusal and the run it
must not refuse, the allowed case stays though other tests make its check: it is what
keeps the refusal case from passing against code that refuses everything. The fourth slice
took 13 of the 345 items in `test_architecture.py`, `test_bundles.py` and
`test_scratch_runs.py`. The first is rules over the tree, so each repeat it lost was
confirmed by breaking the tree, no break of `src/` reaching a test that reads it; the
other two are nearly all who may reach what. Of 430 keep-list breaks, a doomed test alone
caught none. *(2026-10-28.)*

**Worse is kind four; lost is not.** A prompt section, a tool's note on what it left out,
advice on a refused file: each is kind four where the model is told something worse, and
stays where the model loses its way to something -- the folder its writes land in, a PDF's
page it sees only through `pdf_pages`, a skill script reached only by
`$KINGFISHER_SKILLS`. A host path in what the model is told is a leak, as it is in a
ledger row. A test this file names as holding a decision goes only with the decision, as
`test_the_memory_block_says_memory_lasts_only_this_conversation` holds memory's lifetime.
The fifth slice took 53 of the 186 items in `test_prompt.py`,
`test_tools_that_create_files.py` and `test_attachments.py`. The gate broke
`attachments.py` too, which guards what a turn sends: of 656 breaks, a doomed test alone
caught two, both a plugin's empty answer handed to the model for one call with the PDF
withheld, which loses nothing. *(2026-10-28.)*

**A note after a miss is kind four; a crash is not.** What the shell's holder is told
after a refused or missed command -- which folder is kept, where a write should go, how
the shell spells a path -- is the model told something worse, since the prompt still says
where its writes land. A test that alone drives a path able to raise into a turn stays
whatever it is about: `test_a_tool_offered_as_a_mapping_is_told_the_rule_by_name` checks
wording, and is the one test offering a tool as a dict, as a provider's own tools arrive,
and a request with no system message; eleven breaks crashed one or the other and only it
noticed. The sixth slice took 75 of the 197 items in `test_shell_paths.py`,
`test_tools_that_read_a_database.py`, `test_cut_replies.py` and `test_sent.py`, the last
being a preview a person reads, where kind four does not reach. The gate broke
`builtin_tools.py` and `model_reply.py` too: of 905 breaks, a doomed test alone caught
fourteen: eleven that crash where only the dict test looks, and three that word a note
wrongly. *(2026-10-28.)*

**The last model-facing files gave least.** `test_file_tools.py` lost the descriptions
naming tools an agent does not hold, and the other four little: a deployment's shell
telling the agent where its files are, the reference definitions a deployment copies and
the backend's routes are each the way to something or who reaches it. The seventh slice
took 34 of the 224 items in `test_file_tools.py`, `test_backend.py`,
`test_tools_that_fetch_a_url.py`, `test_shipped_assets.py` and `test_shell_prompt.py`. Of
804 breaks, a doomed test alone caught nine: eight word a description or a listing
wrongly, and one refused at load every definition whose prompt is keyed on a datazone that
exists, which only `test_the_shipped_analyst_tells_each_caller_what_its_grant_reaches`
loaded. It stays, as a test that alone drives a path able to raise. *(2026-10-28.)*

**The older half holds less, and reads the same way.** What was written before September
is mostly who reaches what -- the shell's environment and home, a session's scratch, a
grant reaching a subagent -- or a refusal a person reads, where kind four does not reach.
The eighth slice took 24 of the 143 older items in `test_prompt.py`, `test_backend.py`,
`test_shipped_assets.py`, `test_skill_registry.py`, `test_tool_shapes.py`,
`test_offered_tool_errors.py`, `test_tool_origins.py` and `test_capability_wiring.py`:
prompt lines a newer test holds or that only word what the model is shown, a tool's
description pinned, a routed file found twice, and ordinary cases their edge cases drive.
Of 312 breaks, a doomed test alone caught none, and a routed file found twice again is
still caught by the control the two deleted tests sat beside. *(2026-10-28.)*

**The files nobody had read held the ordinary case twice, and little else.** Settings,
the command, seeding, the definition formats and the service's own surface are mostly
which model is billed, who reaches what, or a refusal a person reads. The ninth slice
took 53 of the 683 items in eighteen of them: a setting read where the limits table reads
it too, a seed into a folder that did not exist where every seed is into one, a whole
form parsed beside the edge cases that start from it, and three notes after a miss on a
renamed layout. Three stayed though other tests make most of their checks, each the one
check of something: a public method handed its own type, an agent's exact tools, and a
stream's result carried by one event. The gate broke what writes into a person's folders
as well -- `seeding.py`, `workspace.py` -- and the session's own copies in `rewind.py`,
`file_history.py` and `turnlog.py`, and `session_paths.py`, where those notes are
written; and it broke any line outside the keep-list that only a doomed test runs, of
which there was none. Of 833 breaks, no doomed test noticed 435, a test that stays caught
398, and a doomed test alone caught none. *(2026-11-05.)*

**Growth is held by a rule in `CLAUDE.md`, not by anything in CI.** 557 of the 608 commits
since September were written with Claude, which reads that file on every task. The growth
is spread evenly -- a third each from PRs adding up to five tests, six to ten, and more --
so a limit per PR reaches a third of it, and a cap on the total invites merging tests to
fit under it. Measured again a month on: if the weekly rate is not well under 430, a count
per PR goes into CI.

**The async halves go first**, then the other kinds a few files a slice -- the files that
grew most first until 2026-10-28, when two slices took 18% and then 4% for the same cost,
and since then the files about what the model is shown, leaving out those the keep-list
holds nearly whole -- and the half older than September last, so the tree holds one
standard rather than a deletable test kept beside one the rule refuses. Merging tests and
trimming docstrings are out: about 5% of lines between them, and a merged test names more
than one failure.

**Nothing in the suite was redundant, by the strict test, in September** -- which is still
the answer to that test. Counted on the tree of the date below: 2,431 tests against 89 modules, and
32,724 lines of test against 15,331 of source, which looks like padding twice over.
Six ways of looking for the padding found none. *Structural duplication*, pointing
`audit_duplication.py` at the tests: 13 findings, each a two-statement fixture helper.
*Vacuous tests*: of 282 with no `assert`, 252 are `pytest.raises`, 23 are
call-it-and-do-not-raise, four are genuinely loose. *Mechanical merges*: of 721
single-assert tests only 108, in 32 groups, share a byte-identical arrange.

**Neither coverage nor kill-set can authorise a cut.** 96% line coverage is reproduced
exactly by 353 of the 1,852 tests that execute library code -- a criterion that
green-lights deleting four fifths of the suite is a rubber stamp, and it has no opinion
on the 587 tests that read the tree instead. Mutation kill-set is weaker: across 300
mutants, **89 tests preserve the entire kill-set**. Any invariant used to choose
deletions has to be held out from the choosing, or it is fitted to the answer it was
meant to check.

**What the kill-vector matrix said.** Grouping tests by which of the 300 mutants kill
them gives a surplus of 751 indistinguishable tests -- which looks like redundancy and
is not. 632 of it sits in groups separated by fewer than ten mutants, thin evidence
rather than sameness; the rest were read, and the five in `test_skills_read_only.py`
drive four tools at four targets through one enforcement path -- they die together
because the path is shared, not the assertions. A finer corpus can only split groups,
so 751 is a ceiling that falls as the measurement improves.

**Amplification is dependency-shaped, and is a reporting problem.** The median caught
break turns 9 tests red. One wrong `and` in `layout.py` fails 385, of which 345 are one
exception from one line of the workspace backend, raised on each test's way to an
assertion it never reached. `--tb=line` took that output from 35,495 lines to 1,415
without deleting anything.

**What was done instead** is two splits along seams each file already declared in its
docstring: `kingfisher list` out of the file that also tested `seed`, and what a turn
may destroy out of what a caller can reach. No test was deleted. The gate for a move is
`pytest --collect-only`, not a green suite -- a rule that loses its parametrize data
collects nothing and still prints dots.

**The survivors, separated -- and the measurement was wrong three times in ways that
read as findings about the tests.** It edited the word `and` inside error messages,
which nothing asserts (19 survivors). It read a timeout as "no test failed": breaking
`create_exclusive` so it never reports success spins the turn-id loop forever, and the
most lethal mutant in the corpus was filed as a gap. Corrected: **279 mutants, 260
killed, 19 survivors** -- 6.8% rather than 18%. Then rerunning found it editing prose
again: the skip named `STRING` and `COMMENT`, and since Python 3.12 an f-string is
neither, which is how nearly every message here is written. That third fault has a test
of its own.

**Eleven of the 19 were real gaps** -- among them the run log's `ok` on the
`max_steps` path, `top_p` never reaching the model params, and a tool's own JSON on the
seeding path, where JSON being valid YAML leaves the extension check as the only
separator -- and were closed in twelve tests, each mutation-tested, none changing
`src/`. **Six are not gaps**, `held_for` among them: written down as one, and
reclassified by writing the test and watching it fail against unmutated code, since
every combination that can arrive is refused before that line. **Two need Linux**, and
CI's fence job settles them. One `src/` defect came out anyway: the source-id reader
took a mapping as a requirement and kept only its keys, because a mapping is truthy and
iterates; it is refused now.

**The rate above is of covered lines, and `mutation_report.py` walks more than those.**
It mutates every mutable line, uncovered ones included, which always survive -- so its
rate is higher and the two do not compare; reached this way, "is it asserted" and "does
it run" are one question. It found what the covered corpus could not: 23 of 61
survivors were `frozen=True` off a dataclass. All 58 records in the package were frozen,
one had a test, and its docstring's "frozen, like everything else a caller is handed
here" was held up by nothing. `test_every_record_this_package_hands_out_is_frozen` is
the rule now.

If deletions are ever proposed, the gate is a mutation corpus generated *after* the
deletion list is frozen, for the reason those 89 preserved tests give. *(Measured
2026-09-08.)*

**Asked again from the other end: the suite is not over-coupled either.** Folding
`/runs` and `.tmp` into one `/scratch` changed twelve files under `src/` and fifteen
under `tests/`, which reads as tests that know too much. Its ninety hunks say
otherwise: 19 are the claim itself changing, 12 are deletions, 44 spell a literal and
15 a renamed name.

**The cure that suggests itself prevents nothing.** Making tests import the folder
constants from `layout.py` would have saved *none* of the 44 hunks: the commit renamed
the constant with the thing it named, `RUNS` to `SCRATCH`, so `workspace / RUNS` needed
the same edit as `workspace / "runs"`. Constants buy a one-token rename instead of a
literal hunt -- cheapness, not absence. And the shape barely occurs: of the last sixty
commits, the twelve touching the most test files are ten semantic or additive changes
and one module move. The tests moved because the world moved. One collapse came of it
on its own merits: the parity documents compare in one rule rather than fourteen.
*(Measured 2026-09-21.)*

**Asked a third time, at the words.** Of 2,002 items, 1,249 drive library code; the
rest is refusal text (308), architecture (139), config and CLI (133), shipped assets
(97), prose and docs (60), and the suite's checks on itself (16). Deleting every one of
those categories lands at 1,249, so a target below that is a statement about the
product, not the tests.

**The wording bill is real, and it is only error messages.** Scrambling every word of
every error message in `src` -- placeholders and punctuation kept -- turns 218 items
red. Scrambling every docstring, or every comment, turns none. The prose rules bite on
*shape* -- an unfinished sentence, a cited line number, a module named that is not
there -- and the shipped-asset tests are immune at 1 of 97.

**Rejected: deleting the tests that only assert wording.** 176 candidates, cut to 51
by coverage arcs and by the message each `raises` block saw, and to roughly nothing by
reading the docstrings. A list where a tuple was expected once opened an agent
restricted to somebody else, and the test holding that is indistinguishable by arc from
the one beside it, because a list and a tuple take the same branches; only the
docstring separates them. That is *Neither coverage nor kill-set can authorise a cut*
from the other side. Three candidates had no docstring; those need one, not deleting.

**And the matches cannot be narrowed.** Of 215 prose `match=` patterns, 51 already pin
a quoted name or syntax fragment and survive a reword, five could drop the match, and
159 cannot: `CapabilityError` is raised from 30 places, `ConfigError` from 34,
`SubagentError` from 27, so the sentence is the only thing saying which refusal fired.
The suite matches on prose because prose is the error code. What would free the
wording is a discriminator in `src` that is not a sentence -- narrower classes, or a
code on the error -- across thirty-odd raise sites, not costed here.

**The carve-out, for whoever needs it.** Six message spans reach a model's context, all
from `core/agent/`: `HostPathError` and `UnreachablePathError`, plus literals written
inline in `narrowing.py`. Both classes subclass `ValueError` and their tests catch the
base, so a rule keyed on the exception name exempts nothing. Wording is behaviour
there, twice measured: told only the virtual spelling, an agent passed it to `execute`
4 times in 10, and a model that read "None is not a subagent this request may use"
reported the tool as broken and answered around it. *(Measured 2026-09-21.)*

**One fixture for pointing a command at a workspace.** The command reads only the
environment, so a test driving it has to wire it, and those three lines -- workspace,
models file, key -- were written out eighteen times over a `_catalogue` helper that
`test_list` and `test_doctor` held byte-identical copies of. `at_the_command_line` is
those three lines. **The duplication was hiding a disagreement**: that helper's
catalogue named one endpoint and one model where the `FAKE_CATALOGUE` record the `cfg`
fixture holds names two and three, so a test running the command saw a different
deployment from one calling the library. The file is derived from the record now, and
`test_the_two_forms_of_the_test_catalogue_agree` loads it back and compares everything
but the key, which differs by construction. Making them agree cost nothing, measured
first; dropping the second endpoint now fails 33 tests. A test pointing the command at
some *other* workspace still says so itself, because that is a different arrangement.
*(2026-09-23, from an architecture review.)*

**One way to reach a subagent a build made.** "The subagent called X, and its
middleware" was written six times, so `subagent_of` and `middleware_of` are in
`conftest` beside `declared_subagents`.

**The middleware itself was left unanswerable -- the half of the review's suggestion
to decline.** Tests read `GrantedOnlyMiddleware._allowed` at eighteen sites; making it
public would be production API nothing in production reads, the shape
`test_nothing_is_defined_for_tests_alone` refuses -- and would slip past it, since that
walk collects a module's definitions and not a class's. Reading the private name is
also honest: `_filter` narrows on it, so the test asserts on what is enforced. Nothing
stops a seventh copy: tests read `.subagents` 113 times, mostly asking something
different, so a rule against it would be noise around one real duplication.
*(2026-09-24, from an architecture review.)*

**The tests sit in folders named for what they test.** 170 files lay flat in
`tests/unit/`, so whoever changed `core/session/ledger.py` searched for its tests by
name. Fourteen folders mirror the package, with `rules/` for checks over the whole tree
and `tooling/` for the scripts'. A file went where the area it imports most from says,
leaving out what every turn-driving test imports; that held for 101 of 150, and the
rest went by subject -- a subagent's parsing under `definitions/`, its building under
`agent/`, its gates and streams under `session/`. File names were kept, so a citation by
bare name still holds, and the move was checked by collecting the same 4,582
`file::name` ids before and after. `test_a_test_sits_on_its_shelf_and_in_its_folder`
refuses a test module left loose in `tests/unit/`. *(2026-11-05, from a review.)*

**Each test module is imported once.** Under pytest's default import mode a test module
was imported by its bare name, and again as `tests.unit...` by every module that took
something from it. The conftest and 31 test modules were loaded twice by the end of
collection, 37 by the end of a run, and a class from one copy was not the class the
other's tests held -- the trap `scripted.py` was written around.
`--import-mode=importlib` imports each once under its dotted name and collects the same
4,581 ids. No `__init__.py` was added, since that mode needs none. A stand-in more than
one test module took from another went to `tests/unit/stand_ins.py`, and helpers copied
across files to the conftest of the folder holding their users. File names stay unique
although pytest no longer refuses two: a citation by bare name has to name one file, so
`test_no_two_test_modules_share_a_name` refuses what the default mode used to.
*(2026-11-05, from a review.)*

**Four more went on 2026-11-09, and the growth this section waited on is answered.** A
review read the tests added since the last cut: 81 about rewinding, the turn log and the
file history, and 29 about access. None could go, since each guards data lost or who
reaches what. Four definitions tests could: an empty tools folder, a subagent's
`middlewares:` in both YAML forms, and two empty skills catalogues. Three repeat checks
others make, confirmed by breaking what each covers with the four left out. The fourth,
`test_an_empty_catalogue_takes_nothing`, caught a break nothing else did, an empty
registry inventing a name; but only a branch written for that case could make it, and
its cost is one wrong line in a listing, so it went as kind 3. Not taken: loosening the
reading that keeps a repeat guarding a keep-list item, which would free three fence and
turn-log tests, or folding 116 same-shape tests into tables, which keeps every case and
folds their sentences into one. Measured again after two weeks rather than a month,
since the answer was not close: 3,496 functions on 57340daf against 3,413 on 2026-10-28,
with 55 cut between, is 138 added in 12 days, about 80 a week, across the whole rewind
and turn-log build. That is well under 430, so no count goes into CI. Cutting goes on
only as the four kinds, in a file read for other work. *(2026-11-09, from a review.)*

**The suite splits across plain processes here, and runs in one on CI.** One process
took about 245 seconds on twelve cores; xdist's workers took 126 with 2, 89 with 3, 72
with 4, 49 with 6 and 36 with 12, all green. `scripts/check.py` runs ruff and ty, lists
the tests once, and gives each of two `pytest` processes a share of the files, weighed by
the seconds each file took in the last green run. By test count the halves took 139 and
96 seconds; by time, 120 and 120, against 234 for one process. Not xdist,
the owner's call after it shipped: xdist runs pytest's hooks again in each worker, so a
hook choosing a worker count started workers in every worker -- an experiment on
2026-11-11 and 11-12 reached 1,833 processes and a load of 638, and the machine was
restarted both times -- and a guard against that was one condition between the suite and
the machine. Processes started from outside pytest cannot start more of themselves. Two,
never more than half the cores, also the owner's call: several checkouts run the suite
side by side and every test that starts a shell starts processes of its own. The plain
`uv run pytest -q` stays one process everywhere, so CI and its command are unchanged.
The script is green only when every process exits 0 and between them they ran every test
listed, since a process killed partway fails nothing it never reached; `test_check.py`
drives both. `mutation_report.py` ends a hung mutant's whole process group, since its
timeout killed only `uv` and left the pytest under it on a core: two had spun for five
days when found. *(2026-11-12.)*

## Proposals, and what became of them

What is still being argued is in `docs/design/`, and `docs/README.md` lists it,
held to the folder by `test_the_index_lists_every_document`. Everything that was
argued here and built has its decisions under its own section. Of
`nothing-at-rest-on-this-machine`, the one thing left unbuilt on purpose is admission
control.

**Not taken: splitting the build plan.** An architecture review named `build_agent`
as assembling in one pass with thin seams, and the reading went the other way. It was
657 lines doing four jobs; `prompting` and `core.agent.kinds.subagents` left with a
rule that neither calls back, and what remains is wiring where every statement attaches
one thing to the graph. Four decisions constrain the shape further -- the middleware
registry merged once before either branch reads it, both `wants` sites through one
builder, `test_both_kinds_are_handed_the_same_things_to_want` guarding a second inline
mapping, and one compiled agent per definition because per path is exponential. The
piece that could come out did: `resolve_tools`, whose probe is 7.7ms and is skipped
when nothing needs it -- no definition names a tool, the workspace defines none, and
the request asks for every tool.

The thin seams the review saw were one seam: 21 test files monkeypatched
`create_deep_agent` by string path and read its kwargs. A build returning a record of
what it attached, as `ToolSurface` already does inside it, was declined here for no
behaviour change at the cost of every one of those files and the return type's
callers. *(2026-09-16.)* That half was taken later -- see *Taken after all: a build
says what it attached* below.

**Not taken: one reader for the agent and subagent formats.** The same review found the
two formats reading the same fields through copies kept by hand, and 14 of 23 commits to
the agent spec touching the subagent reader too. Most of what it named was already
shared: who reaches what and the narrowing in `declares` through `narrowed_for`, unknown
keys through `fields.unrecognised`, every per-field rule through `fields.Reader` and
`wanted_model`; seven of the 14 commits were renames, moves or the prose pass. What
stays copied is each format's list of calls -- which rule reads which field, and what
leaving it out means. Merging it would take about fifty lines from each format and add
a shared function of the same size with the list behind a layer of options, and the
list is where the deliberate differences live: the star on `skills` and `subagents`,
`memory`, `bundle`, `build`.

The risk the history does show is a fix reaching one reader: refusing a list where one
model goes reached the subagent format and left the agent's turning it into a string.
`tests/unit/definitions/test_format_parity.py` holds the readers to each other instead:
it reads the same documents through both and compares every shared field or the refusal,
requires `["*"]` to part the formats on exactly `skills` and `subagents`, and checks
each format's keys against its spec. A field both formats take goes into both readers
and into a document there, and the test is red until it does. *(2026-09-16.)*

**Left for now: one spec for agents and subagents.** Not one reader but one record. The
two share 14 fields, and the differences are guarantees the types enforce: a subagent
has a prompt or a `build`, exactly one; `memory` is an agent's, and `bundle`, `carried`
and `build` a subagent's; `declares` parts where no audience reaches, which
`test_the_two_kinds_declare_the_unaudienced_axes_differently` exists to catch, since one
shared body would erase it with nothing red. One class would turn each into a check on
a kind field, and an agent with a `build` would become something code can construct.
Nothing downstream asked for it either: `build_agent` reads two things off an
`AgentSpec`, the model functions in `core/agent/kinds/subagents.py` already take either,
and access reads both by attribute name on purpose. What would change the answer is a
product change: one definition file usable both as an agent and as a subagent.
*(2026-09-17.)*

*Measured the next day: all 14 shared fields declare the same type, 13 the same
default, and 12 are read by byte-identical calls -- the other two are `skills` and
`subagents`, where a subagent passes `refuse_all`. Only 4 of the 14 comments could move
to a base unchanged; the other 10 explain the same field for its own kind.
(2026-09-18.)*

**Taken, in the middle form: `SpecBase`, a base holding what both kinds declare
identically.** Two things neither entry above had came out of building it. **`kw_only=True`
is the whole of the mechanism**: a base holding defaulted fields looks as if it forbids
a required `system_prompt` in a subclass (*non-default argument follows default
argument*), and with it the subclass keeps the field required; nothing builds either
spec positionally. **And a shared comment
turned out to be the point rather than the cost**: where the kinds part, the one comment
now says which is which -- an agent may write `["*"]` for `subagents` and a subagent may
not, because for a subagent that set includes itself and always loops. Two comments each
knowing half is how the agent's `wanted` sat stale for months, describing a list form
`wanted_model` had stopped taking; one comment cannot disagree with itself.

**One spec is still refused, on a changed footing.** `_subject` tells the kinds apart by
`isinstance` to name the file a refusal is about, and each kind has an invariant the
other must not run. The argument that merging makes a promptless agent constructible is
spent: `system_prompt` is required on both now. What replaced it is a test:
`test_the_known_set_matches_the_spec_it_builds` asserts *equality* between a format's
`KNOWN` and the non-derived fields of its spec, both ways, which catches a key accepted
and never read. One class makes a spec's fields the union of both kinds', so that check
could only weaken to a subset. A spec built in code saying what no file may say moves to
`memory`, `build`, `bundle` and `carried`, where a subagent could carry a `memory`
nothing reads. The readers are untouched -- *Not taken: one reader* stands. The cost,
accepted: reading a spec is two files, and ten comments true of one kind now have to be
true of both. *(2026-09-18.)*

*`system_prompt` was unified by losing its default rather than sharing one. An agent has
no second shape, so a default would be a second way past the `parse` refusal; a compiled
subagent carries its instruction inside the graph, so its one caller writes
`system_prompt=""`, saying* this one has no prompt*, and `__post_init__` can still tell
"brought a graph" from "said nothing". Putting the default back made a promptless agent
constructible with all 1,959 tests passing -- nothing watched that door, and
`test_neither_kind_can_be_built_without_saying_what_it_instructs_with` is it now. Named
`SpecBase` rather than `Definition`, because a tool, a skill and a middleware are
definitions too, and rather than `AgentDefinition`, which would make a subagent a kind of
agent beside the `AgentSpec` that already names one. (2026-10-17.)*

**Taken: a `ToolSpec` a tool is declared as.** Left for now on 2026-09-18 with its
trigger named: the first field kingfisher wants to read off a tool. That fired when a
tool could say who may use it -- `source_ids` and `datazone` are read off a tool and by
nothing else. Their first form took only a plain function: a `@tool` object, a
`BaseTool` instance or a third-party LangChain tool raised `AttributeError` on
`__name__`, so most tools could carry no lock; and the lock sat on a private attribute
of a `StructuredTool` subclass, read back by name, because the tools kind could not ask
langchain what it held.

`ToolSpec` is a plain frozen record -- the tool, then keyword-only `name`, `description`,
`source_ids` and `datazone` -- and `TOOLS` holds it or a bare tool, which is
`ToolSpec(tool)`. It wraps any form, so the lock holds on every one, and it is read
where the tool is loaded: the loader knows the file to name in a refusal, reads
`source_ids` with the reader a definition's own line goes through, and puts the lock on
the `FoundTool` it makes, never on the tool. `FoundTool` pairs with it: the spec is what
the author wrote, a `FoundTool` what the loader made of it.

`name` and `description` are applied at load, so a bad one is refused at startup.
Measured with a real `create_agent` run: a `BaseTool` copied with `model_copy` and a
plain function made into a `StructuredTool` leave the author's object unchanged, show
the new values in the schema, keep an injected `ToolRuntime` hidden, and dispatch. A
class computing either field -- a property inherited ahead of `BaseTool` -- answers with
its own whatever a copy holds, so the loader checks the copy and refuses one that did
not take. That is why the tools kind imports `langchain_core`, inside the one function
that renames, so the command does not load it before it knows its verb. It carries no
`metadata` or `extras`: the trap the deferral named -- `@tool` refusing `metadata=`, and
`extras=` landing where a reader of `metadata` never looks -- stays shut, because nothing
kingfisher reads is on the tool. *(2026-10-18.)*

**Taken: a `TypedDict` for a package writing `SUBAGENTS`.** A portable definition is a
plain mapping on purpose -- it pins no kingfisher version -- and the want is type
checking, not a different runtime shape. `PortableSubagent` and `CompiledSubagent` are
exported from `kingfisher` and imported under `TYPE_CHECKING`, so a checker refuses a
misspelled or refused key before a run does, and at runtime the entry is the same dict
with nothing of kingfisher's imported. It was deferred until the first package that is
not ours, and taken before that on request: `quarters.py` could not be annotated at all,
because deepagents' `SubAgent` has no `source_ids` or `datazone`.

The types are a fourth statement of a vocabulary `KNOWN`, `PORTABLE` and `NOT_PORTABLE`
already state, so they sit beside those tables in `subagents/spec.py`, and
`test_subagent_typeddicts` holds each type's keys equal to its table and its required
keys to the ones `declared` refuses an entry without. It reads `Required[...]` through
`get_type_hints`, not `__required_keys__`: the module postpones annotations, so the class
is made with the marker still a string and lists every key as optional.
*(2026-09-18; taken 2026-10-18.)*

**Accepting `SubagentSpec` instances is refused rather than deferred.** Six of its
fields are `derived` and the reader fills them: a hand-built spec writing
`tools=("csv_profile::profile",)` gets an empty `tool_sources`, so
`Offering.refuse_moved` checks nothing and a stale path claim a mapping would have
caught passes in silence. Publishing the type would also put a name through the front
door under a rule that has removed eleven. *(2026-09-18.)*

**Taken after all: a build says what it attached.** *Not taken: splitting the build
plan* weighed the cost against "no behaviour change", and was right on that evidence.
The benefit came from elsewhere: six functions defined inside `build_agent` could not
be called by any test, while `declared_middleware`, which left the file under the same
criterion, is called directly by twenty-six. `build_agent` returns `Assembled` now
rather than a graph.

**The cost that entry quoted was an undercount.** Measured before starting: 22 files
reached the spy, 34 call `build_agent`, and 58 of 148 call sites consume the return,
two of them in `src/`. The rest are tests, which made it affordable: they were being
edited anyway, because deleting the spy was the point. That spy patched
`create_deep_agent` by string path and read the kwargs back, making its argument list a
contract nothing declared and that helpers restated by hand. `Assembled` holds every
keyword, not only those a test reads: `checkpointer` is asserted on by nothing, and
`interrupt_on` was asserted on by nothing until the commit that added it -- the case a
record of only-what-is-interesting fails the next time.

**`_graph_for` returns two shapes, by design.** It was settled the other way first --
the service would unwrap, and `Assembled` stay inside the agent build -- and reopened
when three tests proved unwritable under it: one asserts the backend the factory
returned is the one the agent was built on, because *a service that computed the
backend and then dropped it would satisfy every other test in this file*, and two need
the middleware list. All three are about the service's wiring, so a direct `build_agent`
call would delete them rather than weaken them. So a build kingfisher made comes back
as `Assembled` and a graph the deployment supplied comes back as itself; an `Assembled`
for that would assert a build that never ran. `_built_turn` unwraps with `isinstance`,
not `getattr(x, "graph", x)`: a duck test would accept anything with a `graph`
attribute, which is how the backend seam once lost its shell.

*Mutation-tested, and one mutation is weaker than it looks. A record reporting a
backend the graph never got reddens exactly the factory test -- the drift guard
working, since `assemble` builds one mapping and spends it on both the call and the
record. Dropping `interrupt_on` from the record reddens all six gate tests, because its
absence breaks construction for any build that gates: that proves the field is
load-bearing and nothing about the individual assertions. (2026-09-22.)*

