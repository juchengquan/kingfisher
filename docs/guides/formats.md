# Writing definitions

The formats a definitions folder can hold — an agent, a skill, a subagent, a tool —
with every field, what it means, and worked examples you can paste. This page is
the reference for the formats themselves, and it starts with the agent because
that is what a request names; everything else here is something an agent selects
from.

A tool is code rather than a document, so writing one has a page of its own:
[`tools.md`](tools.md), as middleware, the other kind written in Python, has
[`middleware.md`](middleware.md). This page says what a
definition may say *about* a tool — which it grants, and which file's when two
files offer one name.

Kingfisher ships none of these files. Its job is to find, validate and compose
definitions, and it does all three against files it did not write. It ships no
skills of its own for the same reason its base prompt carries no domain
instructions: a general agent should read the same whatever the project is.

Seed from a directory holding `agents/`, `middlewares/`, `tools/`, `skills/` and
`subagents/` — any of them, none required:

    kingfisher seed --from ./my-definitions   # or $KINGFISHER_ASSETS
    kingfisher list                           # what the definitions offer now

Nothing is loaded automatically. A definition does nothing until it is in the
definitions folder, and what it says there is yours.


A request then names what it wants:

```python
from kingfisher import Capabilities, Request, run
from kingfisher.plugins import LocalSessions

run(Request(
    task="Review the diff in /inputs/change.patch",
    agent="assistant",
    capabilities=Capabilities(
        builtin_tools=("read_file", "ls", "glob", "grep", "execute", "task"),
        skills=("code-review",),
        subagents=("reviewer",),
    ),
), sessions=LocalSessions())
```

`agent` is required; there is no default. Leaving a *capability* unset means
*no opinion* — everything that agent declares, which is not the same as
everything the definitions offer: an agent that names three tools cannot be asked
for a fourth. Passing an empty tuple means *none*. A definition file reads the
other way round: a field it leaves out grants none. Naming something that does
not exist raises `CapabilityError` at build time rather than running with
quietly less than you asked for.

### A note for one turn

`note` is text for this turn alone, for what your own code adds beside the
caller's words -- today's date, the page they were on -- without rewriting the
task:

```python
run(Request(
    task="Summarise this week's tickets",
    agent="assistant",
    note="The user is viewing the billing queue.",
), sessions=LocalSessions())
```

It is sent right after the task, as written, in the turn's own message, ahead of
what kingfisher says there about where to work. So it is kept with that message:
a later turn replays it as it was sent and is not sent it again. It never goes in
the system prompt, whose text is the cached part of every call. A `Resume` has
none, because a resume adds no message.

### How long a message may be

A turn's message -- the task, the note, and kingfisher's own lines after them -- may
be up to 200,000 characters: deepagents' limit for a user message, 50,000 tokens at
the four characters it counts each, read from the deepagents installed. One longer
is refused with `MessageTooLongError` before the turn runs, and `kingfisher run`
exits 2. Put long content in a file and send it in `inputs`; the agent reads it from
`/inputs/`. Files sent with a refused request are placed before the message is
measured, since the message names them, and stay in the session.

`context` is the other half: facts about the caller a tool needs and the model
does not -- a user id to filter by, a timezone. Names to text, read by nothing in
kingfisher, and handed to tools as `runtime.context.caller.context`, never to the
model. A `Resume` presents it again. [Who the turn is for](tools.md#who-the-turn-is-for)
says what a tool reads.

```python
run(Request(
    task="Which of my tickets are overdue?",
    agent="assistant",
    context={"user_id": "u-17", "tz": "Europe/London"},
), sessions=LocalSessions())
```

### Putting one subagent on a different model

A definition says where its subagent runs. A request can override that for a
subagent it names — useful when the file is not yours to edit, or when the
model it pins is not one your credentials reach:

```python
from kingfisher import Request, RunOn

run(Request(
    task="Check these figures",
    agent="assistant",
    capabilities=Capabilities(subagents=("reviewer", "second-opinion"), models=("MiniMax-M2.5",)),
    run_on={"second-opinion": RunOn("MiniMax-M2.5")},
), sessions=LocalSessions())
```

**It is off until a deployment grants it, and granted per model name.** Every
other field here only ever takes something away, which is what makes an
untrusted caller safe to accept. Naming a model is the one thing that *chooses*,
and models differ in price by more than an order of magnitude, so `models` is
`None` by default.

Name a model, and its entry in `models.yaml` says where it runs. The endpoint it
resolves to keeps its own permission: choosing a model is not an exemption from
where a request's prompts may go.

---

## Agents — `/agents/<name>.yaml`, at any depth

The agent is what a request runs, and everything else on this page is something
an agent selects from: the tools it holds, the skills it may read, the subagents
it may consult, the model it runs on.

```yaml
name: surveyor
description: Reads and profiles data without changing anything.
builtin_tools: [read_file, ls, glob, grep]
tools: [csv_profile::csv_profile]
memory: false
system_prompt: |
  You survey files before anyone trusts them.

  Report what would change how somebody analyses this file, and say what you
  did not check. A survey that implies it was exhaustive is worse than one that
  names its own edges.
```

That is a whole definition: three required fields and whatever else you have an
opinion about.

Folders work here for the reason they work everywhere else on this page —
kingfisher reads these files, so nothing outside it has an opinion about the
layout. `agents/support/triage.yaml` is still `triage`, because `name:` is the
identity and the path is not.

**Every request must name one, every turn.** There is no default agent, and a session
does not remember one: a request without `agent` is refused, on a session's later turns
and in a `Resume` too, and the message lists what your definitions offer. The agent
decides where every prompt in the turn goes and what it costs.

**A session may run a different agent on each turn.** A turn reads the agent it names as
that agent's file says then, and is handed the whole conversation so far, whichever
agents made it: another prompt, perhaps another model, and calls to tools it may not
have, which its message names. Who may run an agent is its `source_ids:`; which agents
ran in a session before decides nothing, so who may use a session is for your
application to decide before it calls. A `Resume` is the exception: it names the agent
the turn paused under, the only one whose graph can continue it, and naming another is
refused.

### The prompt is added to, not replaced

`system_prompt` is the same word a subagent file uses, doing a different job. A
subagent's comes first of three parts: its own, the deployment's instructions, and what
the session's folders are for, from `prompts/session.md`. Nothing else of the harness
reaches it. An agent's is the first of three parts too:

    system_prompt        what this agent is and how it behaves. Yours, and
                         required
    INSTRUCTIONS.md      what this deployment asks of every agent. Yours, optional,
                         beside the definitions, and it reaches every subagent,
                         general-purpose too, but one you compile with `build`
    the harness          what kingfisher's running makes true — the session's
                         folders, the file tools, the shell, what your tools
                         returned. Ships with kingfisher, in `prompts/`

The middle part can come from code instead: `instructions=` on `Kingfisher` takes any
object with `text(cfg) -> str`, asked once per agent built, so a change reaches the
next turn. Text for one turn rather than every one goes after all three, from
`turn_instructions=` — [`ports.md`](ports.md) says where, and why there.

The last can be reworded, piece by piece, and not taken over. Every sentence
kingfisher writes for the model — the harness, the notes on each task, the nudges in a
turn, what a refused tool call is told — is a file under `kingfisher/core/agent/prompts/`
in the installed package, and a file of the same path in `prompts/` beside your
definitions is sent in its place. `kingfisher prompt --pieces` lists the names, with no
deployment needed, and `kingfisher prompt --piece session > prompts/session.md` starts
a replacement from kingfisher's own words:

    my-definitions/
      agents/ ...
      INSTRUCTIONS.md
      prompts/
        session.md                    the session's folders, in your words
        tool_results/reading_grep.md  empty: this sentence is not sent

kingfisher still decides when each piece is sent, so a reworded sentence about `grep`
reaches only an agent holding `grep`. A replacement keeps every blank its piece has —
`{{files}}`, `{{outputs}}`, and in `memory.md` and `skills.md` the single-brace ones
deepagents fills — and adds none, or the deployment does not start; an empty file says
nothing there. The folder is read again when it changes and checked as the definitions
are, so a broken edit leaves turns on the last wording that passed. Two pieces cannot be
replaced: `memory/never_save` and `turn/unfinished`, each a rule a rewording could lose.
Kingfisher's own sessions add the shell's wording under `sessions/`, the pieces of
`plugins/sessions/prompts/` in the package: `prompts/sessions/shell_here.md` rewords the
shell section an agent holding `execute` is sent.
An empty piece is not leaner: an agent not told what a folder or a tool is for finds out
by being refused. `kingfisher prompt` shows what an agent is sent, which is where to
check; [*Seeing what the model is sent*](#seeing-what-the-model-is-sent) says how.

The first part is required: the two after it are written once for the whole
deployment and neither has heard of this agent. Say what this agent is and how it
should behave — the harness says nothing of either — and leave out anything already
true of every agent in the deployment.

### Seeing what the model is sent

    kingfisher prompt --agent analyst --session s1 --tell "Today is the 26th."

prints what that agent's first model call would be sent, without making it: the system
message block by block, each headed by what wrote it, then every tool with its
description. It is built as `run` builds it — in that session, for the caller `--as`
names, under the deployment's grant — and nothing is written to the session; one not
there yet is made to look in and removed. `--json` gives a script the same, every
tool's parameters included.

The command builds its `Kingfisher` from the environment, so it holds none of the
plugins a deployment wires in code. Ask your own instead, with the request a turn
would be handed:

```python
from kingfisher import Request

sent = kingfisher.sent(Request("go", agent="analyst", session_id="s1"))
for block in sent.system:
    print(block.source, len(block.text))
```

`asent` is the same on an event loop. Each block's `source` is a key of
`SENT_SOURCES`:

| `source` | Written by |
| --- | --- |
| `kingfisher` | kingfisher: the harness, `INSTRUCTIONS.md` and the agent's `system_prompt` |
| `profile` | deepagents, for the model the agent runs — see below |
| `host_paths` | deepagents, where the shell runs on this host: each folder's path there |
| `write_todos` | langchain, where `write_todos` is held |
| `skills` | deepagents, the skills index |
| `interpreter` | langchain-quickjs, where the code interpreter is on: how `eval` works |
| `turn` | the deployment's `TurnInstructions`, which `run --tell` is for the command |
| `memory` | the session's memory file, in kingfisher's guidelines |
| `unknown` | a middleware of your own, or one kingfisher does not recognise |

**A `profile` block is advice deepagents keeps for some models**, appended to the
agent's prompt and to each subagent whose model has one: for `claude-sonnet-4-6`, among
others, about parallel tool calls and reading before answering. kingfisher leaves it
alone. To take it away, register an empty one before the first turn, under the provider
and the model's id as your `models.yaml` sends it:

```python
from deepagents import HarnessProfile, register_harness_profile

register_harness_profile("anthropic:claude-sonnet-4-6", HarnessProfile(system_prompt_suffix=""))
```

It is registered for the whole process, so any other deepagents agent there loses the
advice too.

### The fields

| Field | | |
| --- | --- | --- |
| `name` | required | What a request names it by. Authoritative — the filename is not |
| `description` | required | Single line. Nothing reads it at run time; it is how somebody chooses between your agents in `kingfisher list` |
| `system_prompt` | required | This agent's own instruction, added after the two documents above. Write it as a literal block — `system_prompt: \|` — so your line breaks survive, or [long](#text-that-depends-on-the-caller--system_prompt-written-long) to say something to some callers only |
| `builtin_tools` | optional | deepagents' own set, listed in the tools table below. `["*"]` is all of them. Unset grants **none**, as `[]` does |
| `tools` | optional | The tools *your* definitions offer. `["*"]` is all of them. Unset grants **none**, as `[]` does |
| `skills` | optional | Which procedures it is told about. Unset grants **none**; write `["*"]` for every skill the definitions offer. `builtin_tools` has to hold `read_file`, the tool a skill is opened with |
| `subagents` | optional | Subagents it may consult. Unset grants **none**; `["*"]` is every subagent the definitions offer. `builtin_tools` has to hold `task`, the tool one is called through |
| `middlewares` | optional | Names entries from a registry the deployment supplies — [`middleware.md`](middleware.md) is who supplies it. The one field that selects *code*, so it is granted, never inherited, with one exception: a [portable subagent](#a-subagent-that-travels--a-subagents-entry-with-no-build), which may not write it, runs this line unless the deployment's `SubagentMiddlewares` says otherwise |
| `model` | optional | One entry in your `models.yaml`. Unset runs the `default:` there. A list is refused |
| `memory` | optional | `false` to run without the memory file on a deployment that wired one |
| `interrupt_on` | optional | Tools whose every call stops for a person before it runs — see [Approval gates](#approval-gates) |
| `delegation` | optional | The words this agent's own delegation is described in — the `task` tool, the brief it carries, and the `general-purpose` helper. See [Delegation](#delegation--the-words-your-agent-delegates-in) |
| `metadata` | optional | A mapping of your own keys. Nothing in a run reads it — it is for whatever loads the catalogue |
| `source_ids` | optional | Who may run this agent. Unset means everyone. Also the default audience for everything it lists — see [Access](#access--source_ids-in-the-definitions) |

One rule covers every field that grants, and a subagent file follows it too:
**leave a field out and you get none of it; write `["*"]` for everything
available to you.** A forgotten line fails closed: the agent visibly cannot act
on its first turn, rather than quietly holding the shell and every tool somebody
adds to the definitions folder later. So an agent meant to hold every tool says so on
both lines:

```yaml
builtin_tools: ["*"]
tools: ["*"]
```

`kingfisher list` prints what each agent holds under its name, so finding who can use
`http_fetch` means reading one listing rather than every agent file:

```
analyst — Answers questions from the data, with the database behind a source id.
    tools: csv_profile, line_count, sql_query
    builtin tools: glob, grep, ls, read_file, task
    subagents: auditor, quarters
```

A tool is spelt the way the offered tools section spells it, however the file
wrote it, so `csv_profile::csv_profile` reads `csv_profile`. A field written `["*"]`
shows the star and what it covers today, `tools: * — today csv_profile, http_fetch,
line_count, sql_query`, because tomorrow it also covers whatever is added. A field
left out prints no line.

Each subagent gets the same two tool lines under its own name, with its own tools
spelt `counter::count`. A subagent's star reads `* — whatever the calling agent
holds` and is not expanded: a subagent is never handed more than the agent calling it,
and that differs from one agent to the next. A compiled subagent prints no `builtin
tools` line, because it is handed none. With `--as`, every line holds only what that
caller gets: a tool whose own lock shuts them out is dropped, and so is a subagent's
tool no agent they reach holds.

`--json` carries each line as `{"every": true|false, "names": [...]}`, under
`agent_tools`, `agent_builtin_tools`, `agent_subagents`, `subagent_tools` and
`subagent_builtin_tools`. For an agent's star, `names` is what it covers today. For a
subagent's, it is only the subagent's own tools, which it holds whoever calls it, and
it is empty when the subagent has none.

### An agent grants the helpers its subagents may consult

An agent activates the subagents it names and no others. A subagent may name
helpers of its own — [below](#a-subagent-that-consults-another) — and one of
those reaches a run only where the agent names it as well: `reviewer` consulting
`profiler` needs both on the agent's `subagents:` line, and an agent naming only
`reviewer` gets a reviewer that cannot delegate.

That is the rule `middlewares:` already follows, and for the reason given there:
an agent's line is the ceiling everything beneath it is clamped by, so a file
that grants one thing never quietly grants another. `kingfisher list` prints what
each agent activates, which is that list rather than the chain below it.

**The agent itself has to work.** A model your catalogue does not define
refuses. **Anything below it that cannot run is left out and reported** — which
is what lets a freshly seeded deployment run at all when one subagent names a
model you have not set up.

### Delegation — the words your agent delegates in

deepagents writes three texts for every agent and fixes them the same way for all of
them: the description of the `task` tool, the text of the brief the tool's
`description` argument asks for, and the description of the `general-purpose`
helper. A `delegation:` block writes them in the agent's own words:

```yaml
name: orchestrator
description: Hires out one piece of work at a time.
system_prompt: |
  Hand each piece of work to a subagent and relay what it says.
builtin_tools: ["*"]
delegation:
  task_tool: |
    Hand one piece of the work to a subagent.

    {available_agents}

    Give it the whole of that piece, not a slice of it, and say what it should
    hand back.
  task_brief: |
    What the subagent is to do, in enough detail to do it without asking, and
    what it should return.
  general_purpose: |
    A general-purpose helper with your own tools. Give it the full detail of
    one question, and say what it should return.
```

Each of the three is optional, and a text left out keeps deepagents' own — so a
block naming only `general_purpose` changes the helper's line and nothing else.

`task_tool` must hold `{available_agents}`, where kingfisher lists the agents this
one may call, in the order and the words deepagents would list them in. A
description without it tells the model nothing about whom it may call, so the
definition is refused rather than built. Only that one placeholder is filled in;
a brace anywhere else in the text is the text's own.

The texts reach this definition's graph alone. A subagent's own `task` tool keeps
deepagents' text, and so does the `general-purpose` helper a subagent holds —
only the agent's own helper takes the agent's words.

Only the model's view of the tool changes: the tool is deepagents', so a call the
model writes is dispatched and validated as deepagents wrote it.
`kingfisher prompt --agent <name> --tell ...` prints the tool as the model is
shown it, description and all.

### Approval gates

`assets/agents/operator.yaml` is this section as a working file, and is
worth reading beside `analyst.yaml`: one is safe because it was never granted
the shell, the other because a person says yes before each command.

`interrupt_on` names tools whose every call stops and waits for whoever is
calling:

```yaml
interrupt_on: [execute, deploy]
```

A turn that reaches one of them ends with `stop_reason: awaiting_decision` and
hands back the calls on `RunResult.pending`. Answer it with a `Resume` naming the
agent it paused under and carrying one `Decision` per pending call — `approve` runs
it, `reject` does not, and `respond` replaces its result with text of your own. The
session waits until you do; a plain request sent to it instead runs, and says so
with a `decision_discarded` event.

A gate is answered once. If the turn running your answer dies before it ends, a
process killed or a pod lost, the same `Resume` sent again is refused with a
`DecisionError` saying the approved calls may have run, and `Session.pending()`
offers nothing: whether they ran is something only the world outside can tell you.
Check, then send a new request.

**A resume is refused once something the agent uses has changed.** The pause records
the files behind the agent's tools, skills, subagents and middleware, and a `Resume`
after any of them changed is refused with the files named, as one after a deepagents,
langchain or langgraph upgrade is: the turn was planned against code that is gone, so
send it again as a plain request. A change to a file the agent does not name, another
agent's say, leaves the pause to be answered.

`awaiting_decision` and `decision_discarded` come from lists you can import:
`from kingfisher import KINDS, STOP_REASONS` is every kind of event `stream()`
yields and every reason a turn stops for. Each grows, so treat a value you do not
know as one to ignore, and ask `RunResult.completed` whether the agent finished
rather than comparing reasons. `reasoning` is one that grew: a model's thinking as it
streams, never part of the answer the `token`s spell out, which an app that ignores
it goes on showing as before.

From a terminal that is `kingfisher decide`:

    kingfisher run --agent operator "clean up the build"
    # stopped: awaiting_decision -- waiting for a decision on 1 call(s):
    #   4f2a91c0#0  execute  {'command': 'rm -rf build'}
    #       takes: approve, reject, respond
    # answer with: kingfisher decide --session <id> --agent operator --approve 4f2a91c0#0
    kingfisher decide --session <id> --agent operator --approve 4f2a91c0#0

`--reject` and `--respond CALL_ID=TEXT` are the other two. Every pending call has
to be answered in one go: the turn resumes mid-superstep, and a half-answered
gate would run the approved call and leave the other hanging. So the line a run
prints answers every call, each by the first decision it takes. `kingfisher decide
--session ID` with no decision prints what is waiting and changes nothing, which
is how to get the ids back if you have lost the output of the run that paused.

**Whole tools, and there is no narrower rule.** Gating `execute` gates every
shell command the agent writes, `ls` included. That is what an approval gate on
an unrestricted shell costs: a pattern matched against the command cannot be
made to hold — `rm -rf` and `x=rm; $x -rf` are the same command — and a gate you
can phrase around is worse than none, because it reads as protection. If that is
too coarse for an agent, what you want is an agent that was never granted
`execute`.

A name no tool answers to is refused rather than discovered later: it is a typo,
and honouring it would leave you believing a call is gated while it runs.

A gate on a tool *this* caller was not granted is not a typo, and is
allowed: the grant already narrows per request, so there is simply nothing for
the gate to fire on.

**A gate names the tool a call carries**, which is the flat name the model sees,
and never a `where::what` reference — that spelling is refused, with the name to
write instead. So where two files each define a `fetch`, the gate is `fetch`, and
it stops a call on either of them: a call carries the name alone, so nothing
downstream can tell the two apart. It is the one place a gate is wider than the
line that wrote it.

Subagents inherit the agent's gates, down to a helper another subagent consults,
and cannot declare their own — the field is refused in a subagent file. A pause
that deep is answered like any other. The caller answering a pause is the agent's
caller, and a subagent that could widen or narrow what stops for them would be
deciding that on their behalf. A subagent's own bundled tool is gated like any
other, by its name, which is how a tool that exists in no other graph can be
stopped at all.

**A compiled subagent is handed none of the gated tools.** deepagents runs a graph
it was handed as it is and gives it none of this agent's gates, and kingfisher adds
no middleware to one either, so a call there would meet nothing. A gated tool is
therefore kept out of what `build` receives — the same answer `eval` gives, for the
same reason — and the subagent calling it anyway is told it is not one of its tools,
which ends that call and not the turn.

So a gate costs a compiled subagent the catalogue tools it names, and that is the
trade: the promise that nothing runs unasked is kept, and a capability it inherited
goes. `kingfisher list` prints each agent's `interrupt_on` line, which is where to
read what a gate takes away.

A gate on a name **only** one of those folders holds is refused instead, with that
reason rather than as a name nothing answers to. Withholding there would empty the
subagent of the tool it was shipped with and say nothing, and a gate on a name
nothing else in the definitions offers is more likely a mistake than a decision.

### Three fields are refused

Each with its own message rather than a generic "unknown field", because the
generic one reads as *not supported yet* and sends you looking for a workaround:

- **`permissions`** — deepagents' permissions *replace* the parent's rather than
  narrowing them, so writing this here would drop `/inputs` being read-only.
- **`datazone`** — an agent runs in whichever datazone its caller names; a
  datazone belongs on the subagents and tools it holds.
- **`response_format`** — it changes what a run *returns*, so the result and
  streaming both have a stake in it.

---

### Two agents with the same name

Refused, as two middlewares of one name are. Two files claiming `assistant`
means a request for `assistant` gets whichever the walk reached last, with
nothing anywhere saying which:

```
two agents are called 'assistant' -- assistant.yaml and team/assistant.yaml. A
request names one agent and there is nothing to tell them apart, so rename one
of them
```

Tools, subagents and skills keep both and qualify them, because a *selection*
can be spelled `where::what` and a caller who meant one can say so. An agent is
not selected from a set — a request names one, before there is anything to
narrow — so there is nowhere to put the qualifier and nothing to fall back on.

**`.yml` is refused too**, for agents and subagents alike. It is valid YAML
everywhere else, so a file named that way is a definition someone wrote and
kingfisher silently would not read:

```
reviewer.yml: kingfisher reads '.yaml' here, so this file is not loaded --
rename it to reviewer.yaml
```

---

## Tools — `/tools/<module>.py`, at any depth

Two kinds. The **built-in set** comes with the agent and you select from it by
name. **Offered tools** are Python you write, imported from the `tools/`
directory in `KINGFISHER_DEFINITIONS_DIR` and added to that set.

### The built-in set

As of deepagents 0.7.6:

| Tool | What it does |
| --- | --- |
| `read_file` | Read a file, optionally a line range |
| `write_file` | Create or overwrite a file |
| `edit_file` | Replace an exact string in an existing file |
| `delete` | Delete a file |
| `ls` | List a directory |
| `glob` | Find files by pattern |
| `grep` | Search file contents |
| `execute` | Run a shell command |
| `task` | Delegate to a subagent |
| `write_todos` | Track a multi-step plan. A subagent holds it where its own line grants it, `["*"]` included; `general-purpose` never does |

Four things worth knowing before you restrict this list:

- **`read_file` is close to mandatory.** The filesystem tooling assumes it. An
  allowlist without it produces an agent that cannot see its own workspace.
  It is also how a skill is opened: the model sees an index and reads the
  skill it picks. A definition whose `skills:` names any while its
  `builtin_tools` does not hold `read_file` — a list without it, or no line at
  all — is refused when the catalogue loads, and a request narrowing it away is
  told of no skills, neither the index nor the prompt's paragraphs on them.
- **Omitting `task` disables subagents** however many you activate — `task` is
  how delegation happens. A definition whose `subagents:` names any while its
  `builtin_tools` does not hold `task` — a list without it, or no line at all —
  is refused when the catalogue loads.
- **Holding `task` also gives a subagent a `general-purpose`** of its own, beside any
  helpers it names, as the agent has one: a copy of the subagent — its tools, its
  folder's, its skills and its model — told deepagents' helper text and the deployment's
  instructions, not the subagent's prompt. It cannot hand work on and holds no to-do
  list. A subagent that should not split its work leaves `task` out.
- **`execute` is the one that matters for isolation.** It bypasses the
  filesystem permission layer entirely, so a request that activates the shell
  can reach anything the process can, including skills it did not activate. Deny
  rules are a real boundary only for requests without it.
- **The prompt follows the list.** An agent is not told about a tool it does not
  hold: without `execute` it hears nothing of the shell, without `write_todos`
  nothing of the checklist, and the file tools' section names only the file tools
  granted, or is left out when there are none. Single sentences follow it too: how
  to see a recorded result again names only `read_file`, `grep` and `glob` where held,
  `glob` only beside `read_file`, and an agent holding none is told to call the tool
  again. With memory on, it is told to save with `edit_file`, or `write_file` where
  it lacks that; holding neither, as `operator.yaml` does, it is told its memory can
  be read but not added to. The shell does not count as a way to save. The tools'
  own descriptions follow it as well: `execute`'s advice to search with `grep` and
  `glob` and read with `read_file`, `grep`'s pointer to the shell, and `ls`'s and
  `write_file`'s to `read_file` and `edit_file` name only the tools held.

### Offered tools

Python you write, imported from the `tools/` directory in the definitions folder
and added to the built-in set. A module declares `TOOLS`, the list it contributes, and a tool
is a LangChain tool — from `@tool`, from a `BaseTool` subclass you instantiate,
or a plain function. A `ToolSpec` holding any of them may also say who may use it,
or give it another name.

Writing one is [`guides/tools.md`](tools.md): the three shapes and `ToolSpec`, what a
tool may return, folders and packages, and every refusal the loader has. What a
*definition* says about one is here.

### Two tools with the same name

Two files may each define a `fetch` and both load, which
[`guides/tools.md`](tools.md#two-files-may-define-one-name) covers from the
loader's side. What a definition does about it is here.

A **bare name is refused** once two files offer it, because an agent dispatches
by name and would otherwise run whichever the writer did not mean:

```
this request names tool 'fetch', which more than one source offers -- naming it
alone would silently pick one: write vendor_a/fetch.py::fetch,
vendor_b/fetch.py::fetch
```

The reference is the same `file::name` a subagent's `tools:` uses.

**A request's grant says what the run may draw on, not what the agent carries.**
The agent takes everything granted except names more than one file defines, and
each such pair goes to whichever subagent names one:

```yaml
# subagents/agent_a.yaml
tools: [vendor_a/fetch.py::fetch]
```

Both subagents then have a `fetch`, and each calls its own vendor's. The model
sees a flat `fetch` in every agent and never sees a reference — a tool name goes
to the provider as an identifier, so the qualifier resolves before any schema is
built. An `interrupt_on` gate is on that flat name for the same reason, and stops
a call on either tool; see [Approval gates](#approval-gates).

The agent holding the grant is told what it could not take:

```
[subagent_only] 1 tool name(s) more than one file defines, so this agent holds
none of them -- a subagent that names one gets it: fetch
```

**A subagent still cannot exceed what the request was granted.** That ceiling is
unchanged: a request that withheld `execute` cannot have it handed back by a
definition that asks.

None of this appears in a definitions folder whose tool names are unique, which is most
of them. Renaming one of the two files is still the better answer for anyone who
controls both — this is for when nobody does.

---

## Subagents — `/subagents/<name>.yaml`, at any depth

A YAML document. Everything the subagent is, in one file.

Folders work here too: `subagents/analysis/profiler.yaml` is activated as
`profiler`, because `name:` is the identity and the path is not. There are no
packages — a definition is a document, not code, so a folder is only ever
organisation.

#### Saying where a tool lives

A `tools:` entry may carry the file it comes from, written `where::what`:

```yaml
tools:
  - csv_profile::csv_columns       # from the package tools/csv_profile/
  - sql_query.py::sql_tables       # a tool whose name is not its file's
  - http_fetch                     # the short form, still fine
```

Both spellings mean the same tool. The long one buys a **check**: if
`csv_columns` moves out of `csv_profile/`, the definition says so at startup
rather than being quietly wrong about a file nobody can find. The short one asks
for nothing and is never wrong.

Write the left-hand side exactly as `--list` prints it — `csv_profile`, not
`csv_profile/`. The `.py` is what tells you a file from a folder, so a package
needs no trailing slash and a pasted one is ignored.

Where one file defines the name, it is a claim about *location* and nothing
more. Where two do, it is also the choice between them, and the short form is
refused — see [Two tools with the same name](#two-tools-with-the-same-name).

**Built-ins take no path.** They have no file, and they live on the separate
`builtin_tools:` axis.

**Requests do not take one either.** `capabilities.tools` names tools
plainly: a request arrives from a caller who has no idea what your folders
look like, so asking them for a path would make your layout part of your API.

```yaml
name: reviewer
description: Re-checks numeric claims against the files they came from. Use before reporting figures you computed once.
builtin_tools: [read_file, glob, grep]
tools: ["*"]
system_prompt: |
  You verify claims. You do not improve prose or add analysis — another
  agent has already done that work and you are the check on it.

  Recompute each figure yourself, from the file. Report the number you got,
  the caller's number, and whether they match.
```

That is a whole definition: three required fields, two optional, nothing else
needed.

### Two tool lists, not one

`builtin_tools` is the set that comes with deepagents — the table further down
lists them. `tools` is whatever *your* definitions folder holds in `tools/`.

They are separate because they are granted separately: on one list, a subagent
could not ask for an offered tool without giving up every built-in.

```yaml
builtin_tools: [read_file, glob]   # named, so only these two
tools: [http_fetch]                # and this one, costing no built-in
```

**`["*"]` means all of it. Leaving a list out means none, and so does an empty
one.** The two say the same thing to kingfisher and different things to a
reader: the shipped `extractor` writes `tools: []`, so "read-only" is visibly
meant rather than a line somebody forgot.

```yaml
builtin_tools: ["*"]   # every built-in; leave the line out for none
```

A list, because every selection here is a list. Bare `"*"` is refused by name —
a *request* spells it that way, and one spelling in one place beats two
spellings everywhere. Mixing is refused too: `["*", read_file]` cannot mean
both things at once.

Sending a subagent somewhere cheaper — or somewhere else entirely — is one
more line:

```yaml
model: gpt-5            # an entry in your models.yaml
```

Omit it and the subagent runs whatever *summoned* it — the main agent, or the
subagent that called this one. That is the usual case, and `reviewer` is the
shipped example of it: re-checking a figure is work for the same model that
produced it, whichever one that turned out to be.

A subagent that names a model and ends up on the caller's anyway is reported in
the run — `indistinct` names it, and the two crude cases it can see are the same
model as the deployment's default and a different id on the same host. Reported,
never refused: kingfisher cannot know that a subagent *needs* to differ, and
`reviewer` deliberately runs on the same model and is right to.

An endpoint is a property of the model — `models.yaml` says which one serves
`gpt-5` — so there is no second line to keep in step.

This is the only place it is said. There is no environment variable for it: one
could only say "every subagent", which is the wrong size for the decision.

**The name has to be one your catalogue defines.** The table in `models.yaml` is
closed, and a definition naming a model outside it is refused when the agent is
built, rather than reaching an endpoint that has never heard of it:

```
subagent 'second-opinion': no model 'gpt-5'; this deployment can run ('MiniMax-M3',)
```

It fails only for the subagent you *activated* — a subagent is wired only when a
request names it, so seeding one you cannot run costs nothing until you ask for
it. And `run_on` can rescue it without editing the file, which is why this is
not checked across the whole catalogue up front: the refusal would fire before
the override could apply.

Which is why **a definition somebody else wrote should not carry a `model:` line
at all.** A file you install cannot portably name a vendor's model id, and one
that does refuses to start for anyone without that entry. Every shipped
definition names nothing and says in a comment what to pin it to.

`model:` takes one name, never a list: a model this deployment cannot run refuses
on the spot, so every entry after the first would be unreachable.

| Field | | |
| --- | --- | --- |
| `name` | required | What a request activates it by. Authoritative — the filename is not. `general-purpose` is refused: it is kingfisher's own helper, given to every agent holding `task` |
| `description` | required | Single line. This is what the parent agent sees when deciding whether to delegate, so write it as a trigger, not a title |
| `system_prompt` | required | The subagent's own instruction, written after `\|`, or [long](#text-that-depends-on-the-caller--system_prompt-written-long). It is sent behind the session's folders and the deployment's instructions |
| `builtin_tools` | optional | deepagents' own set, listed in the tools table above. `["*"]` is all of them. Unset grants **none**, as `[]` does. `eval` is refused here: the code sandbox is the agent's alone, and no subagent is handed it |
| `tools` | optional | The tools *your* definitions offer. `["*"]` is all of them. Unset grants **none**, as `[]` does. An entry written `{name: x, source: bundled}` comes from this subagent's own folder instead — see [its own folder](#tools-and-skills-of-its-own--subagentsname) |
| `skills` | optional | Which procedures it is told about. Unset grants **none**, because its body is already its procedure. Name them: `["*"]` is refused here, where an agent takes it. `source: bundled` works here too. `builtin_tools` has to hold `read_file`, the tool a skill is opened with |
| `middlewares` | optional | Names entries from a registry the deployment supplies — [`middleware.md`](middleware.md) is who supplies it. The one field that selects *code*, so it is granted, never inherited. A [portable subagent](#a-subagent-that-travels--a-subagents-entry-with-no-build) is the one exception: it runs the main agent's line |
| `subagents` | optional | Subagents this one may consult mid-job. Unset grants **none**. Any depth, no loops — see below |
| `model` | optional | One entry in your `models.yaml`. The endpoint follows from it; this is where cost routing goes. Omitted, the subagent runs whatever summoned it |
| `metadata` | optional | A mapping of your own keys. Nothing in a run reads it — it is for whatever loads the catalogue |
| `source_ids` | optional | Who may reach this subagent, wherever it is used, and the only place that is said: a `subagents:` entry naming it takes no audience. Unset means everyone. Also the default audience for everything it lists — see [Access](#access--source_ids-in-the-definitions) |
| `datazone` | optional | The one datazone a caller must be in to reach this subagent. Unset means any — see [Datazones](#datazones--a-second-field-beside-source-ids) |

### A subagent that consults another

A subagent can hit a question of a different kind mid-job — `reviewer` doubting
one figure, when checking figures is not what it is for. It can ask for help:

One more line in `reviewer.yaml`, and `task` on its `builtin_tools`:

```yaml
builtin_tools: [read_file, glob, grep, task]
subagents: [second-opinion]
```

`task` is the tool a helper is called through, and naming a helper does not grant
it, so a definition naming one without `task` is refused when the catalogue loads —
whether its list leaves `task` out or it has no `builtin_tools` line at all, which
grants no built-in.

And the subagent it names, which is an ordinary definition — the only thing
that makes it a helper is being named above:

```yaml
name: second-opinion
description: Re-answers a question on a different model, to catch what one model's habits hide.
builtin_tools: [read_file, ls, glob, grep]
tools: []
model: a-different-one
system_prompt: |
  You answer the question you are given, from the files, on your own.

  You are here because a different model already answered it, and the point of
  you is to be a different model. So do not ask what the earlier answer was,
  and do not look for it — knowing it is the one thing that would make you
  agree with it.

  Give your answer and the two or three facts it rests on. Nothing else.
```

**The caller has to name both.** Asking for `reviewer` does not quietly bring
`second-opinion` along. That is deliberate: `second-opinion` runs on another
company's servers, so a caller who declined it usually declined *that*, and a
helper arriving anyway would make the list they wrote untrue.

**A caller who names only `reviewer` still gets a reviewer.** It runs without
the helper and the run reports `subagent: second-opinion` as withheld. Refusing
instead would mean nobody can use `reviewer` without also accepting OpenAI,
which is how a shared catalogue turns into three private forks.

So write the prompt to work both ways — *"if you can get a second opinion on a
contested figure, do; if not, flag it"* — because the caller decides, not the
file.

**Any depth, no loops.** A helper may name helpers of its own, and so may
those. What a catalogue may not do is come back to where it started — and that
is checked over the whole catalogue, not only the subagents one agent reaches,
because a set of files is either coherent or it is not. `kingfisher list` reports
it, and building any agent with subagents refuses it:

```
subagents reach themselves: reviewer -> second-opinion -> reviewer. Delegation
nests to any depth, so a loop would build without end -- one of these has to
stop naming the next
```

The message names the whole loop rather than one edge of it, because one edge
does not say which link to cut and whoever reads it may own none of the files.

A definition may appear in several places — two subagents may both consult the
same `checker` — and reaching one twice is not a loop.

**What it costs.** Every level is a real conversation with a real model. A
helper's tokens are on your bill and in the run events, where each of its model calls
names it in `agent`, and its work streams into the terminal under `[second-opinion]`.

Three reasons to reach for one, one example each:

- **Independence.** A second agent that recomputes a claim without seeing how
  the first one got there catches errors that re-reading your own work does
  not. The `reviewer` above is this one.
- **Context isolation.** One that reads a large pile of files and returns a
  short answer, so the bulk stays in its context rather than yours. Give it a
  narrow `builtin_tools` and a cheap `model:`.
- **A different model.** Two models from one family share failure modes, so a
  second opinion is worth nothing until you give it a `model:` that is genuinely
  different. Where that model runs follows from the entry in `models.yaml`.

### Writing the prompt

`|` means *keep my line breaks*. That is the whole rule.

```yaml
system_prompt: |            # ✅ the ordinary case
  You verify claims.
  Be terse.

system_prompt: |            # ✅ indentation inside the prompt is kept
  1. Recompute.
     Do not reuse their script.
```

The two spaces holding the block in place are not part of your text; anything
indented past them is.

`>` is refused, because it joins consecutive lines. These two numbered steps
would reach the subagent as one run-on line, in a file that loads without
complaint and looks correct on screen:

```yaml
system_prompt: >            # ❌ refused
  1. Recompute.
  2. Say which definition you applied.
```

So is a prompt with no marker at all, or one in quotes — the same damage with
nothing to notice. `|-` and `|+` are fine: they differ from `|` only in the
blank line at the very end.

`>` stays welcome everywhere else. A `description` *is* one paragraph, and `>-`
is how anyone writes one longer than a line.

Two shapes that do not load, both loudly:

```yaml
system_prompt: |            # ❌ nothing indented under it, so nothing is in the block
You verify claims.

system_prompt: |            # ❌ present but empty
```

There is one case for the rarely-needed `|2`, where the number fixes the left
edge instead of letting YAML infer it from the first line:

```yaml
system_prompt: |2           # ✅ first line indented deeper than the rest
      ls -la /inputs        #    plain `|` cannot read this, and says so
  Then report.
```

### Text that depends on the caller — `system_prompt` written long

An agent or subagent can say something only to callers holding a source id or in a
datazone. Write `system_prompt` as a mapping, put a `{{name}}` where the text goes,
and list under `slots:` what fills it:

```yaml
system_prompt:
  text: |
    You answer questions from the data.

    {{figures}}

    Always cite the quarter.
  slots:
    figures:
      - source_ids: [sales_db, sales_archive]   # a caller holding either
        text: |
          Revenue is booked net of returns.
      - source_ids: [hr_db]
        datazone: finance                       # and in finance as well
        text: |
          Headcount is in FTE.
      - text: |                                 # no condition: the default
          Give figures as the source states them.
```

- **The caller's grant decides**, for an agent and for every subagent it consults,
  whatever tools the subagent holds: what the agent handed it came from the same data.
- **Every matching entry is sent**, in file order, a blank line apart. The default is
  sent only where none matched. A slot with nothing to send takes its line, and the
  blank line it sat between, with it.
- `source_ids` and `datazone` mean what they mean in a [lock](#access--source_ids-in-the-definitions):
  any listed name, `{a, b}` for both, and a datazone beside source ids for both.
- Every `text` is written `|`, a one-line entry too: unquoted, `text: Revenue #1 is net`
  loads as `Revenue`.
- The short form is unchanged and still the ordinary case.

What changes every turn — today's date, who the user is — is not written here. The
deployment's [`TurnInstructions`](ports.md#turninstructions--text-for-one-turn), or the
command's `--tell`, sends it to every graph after the cached part of the prompt, so it
cannot fill a slot.

Refused when the definition loads: a `{{name}}` no slot fills — in either form, so
doubled braces are reserved in a prompt — a slot placed nowhere, a slot inside a
slot's text, two defaults in one slot, and `source_ids: ["*"]`, which is what the
default is for. Refused at startup, and failed by `doctor` and `kingfisher list` first: a
slot keyed on a source id or datazone no lock names, since no caller could hold it —
`kingfisher list` prints the names in use.

### Your own keys

Everything above is a field this format defines. `metadata:` is the one place a
definition can say something kingfisher has no opinion about:

```yaml
metadata:
  tier: gold
  owner: platform-team
```

It must be a mapping — a bag with no shape cannot be looked up by key, and
looking up a key is the only thing anyone does with it. Kingfisher carries it
and reads nothing.

**Nothing in a run reads it.** It is for whatever loads the catalogue — a
deployment script choosing which definitions to install, an ownership report, a
check that every subagent names a team:

```python
from kingfisher.plugins import Definitions

for spec in Definitions.from_config(cfg).subagents.specs.values():
    print(spec.name, spec.metadata.get("owner", "unowned"))
```

Handing it to the agent would mean picking a consumer, and the field is easy to
add one to later; a changed constructor is not easy to take back.

### Lists, and fields that are not here

`tools`, `skills` and `middlewares` take either form:

```yaml
tools: [sql_query, http_fetch]
```

or

```yaml
tools:
  - sql_query
  - http_fetch
```

**A field not in the table above is an error, not a field that gets ignored.**
Ignoring one is indistinguishable from honouring it: `tolls: [sql_query]` leaves
`tools` unset, and the subagent would hold no tool with nothing saying why. A near
miss is named — *did you mean 'tools'?* — and the fields deepagents knows but this
format declines each say why, since "unknown field" reads as an omission worth
working around.

Skills take the opposite rule, deliberately: kingfisher does not own that
format, so an unrecognised key there is left alone.

---

### Two subagents with the same name

Kept, both of them, and qualified — the opposite of the agent rule above and for
the reason given there: a subagent *is* selected from a set, so a caller who
means one can say which.

```
subagents/surveyor.yaml            name: surveyor
subagents/team/surveyor.yaml       name: surveyor
```

`kingfisher list` then shows them as `surveyor.yaml::surveyor` and
`team/surveyor.yaml::surveyor`, and that is what a grant writes. Where a name is
its own — which is every catalogue with no clash — the bare name is the key and
nothing changes.

A definition naming a subagent by a name that is no key — one nobody defines,
or the bare name two files share — still loads. A run reaching that name refuses
it, and `kingfisher list` and `doctor` name who wrote it and fail.

The refusal sits where the constraint lives: an agent's roster is keyed by name,
so an *agent* granted two of a name is refused. Two definitions in one catalogue
that no single agent holds together are not a conflict.

The filename is not authoritative for any of this. A subagent is named by its
`name:` field, so `analysis/profiler.yaml` is activated as `profiler`; the path
only appears when two files need telling apart.

### A subagent that builds itself — `/subagents/<module>.py`

A subagent can be a Python module instead of a document. It exports `SUBAGENTS`,
a list of mappings, and each one hands over a graph it built:

```python
def _build(model, tools):
    from langchain.agents import create_agent   # deferred — see below
    from langgraph.graph import START, MessagesState, StateGraph

    builder = StateGraph(MessagesState)
    builder.add_node("answer", create_agent(model, tools))
    builder.add_node("record", record)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", "record")
    return builder.compile()


SUBAGENTS = [
    {
        "name": "show-your-work",
        "description": "Answers, then reports exactly which tools it ran.",
        "tools": ["*"],                  # left out, the graph is handed none
        "build": _build,
    }
]
```

`build` is called with the model this subagent resolved to and the tool objects
the request actually granted, and must return something runnable. `kingfisher
seed` ships `show_your_work.py` as a worked example: it answers, then appends a
record of the tool calls that actually happened — computed from the transcript,
not asked of the model.

**Whatever your last node emits is what the caller gets, and only that.**
deepagents returns a subagent's result by walking back to the last `AIMessage`
with non-empty text. So a node that appends a footer as its own message does not
add to the answer — it *replaces* it, and the reply is lost. Emit one message
carrying both.

**Reach for this when a definition cannot say what you mean.** The example above
guarantees an ordering: no edge from the start to the model bypasses the survey
node. A prompt can *ask* for that and a model may skip it, most often on the
input where skipping costs most. "The same subagent, in Python" is not a reason —
a document is reviewable by people who do not read Python, and it gets the fields
this format has to refuse below.

**Five fields are refused, each because it would do nothing.**

| field | why not |
|---|---|
| `system_prompt` | the graph brings its own; write the prompt where the graph is built |
| `builtin_tools` | deepagents' own tools do not exist as objects when a subagent is assembled |
| `skills` | deepagents mounts skills for a subagent *it* builds, never for a compiled one |
| `middlewares` | middleware wraps a graph deepagents builds; this one is already built |
| `subagents` | delegation arrives through middleware, which a compiled graph is not given |

`name`, `description`, `build`, `tools`, `model`, `metadata`, `source_ids` and
`datazone` are what remain.

**A compiled subagent can own a bundle, and gets half of one.** Put
`surveyor.py` in `subagents/surveyor/`, list its tools in `"tools"` with
`"source": "bundled"`, and they reach the graph like any other bundle's —
`build` is handed one list, its own tools first. A `skills/` folder beside it is
refused: it cannot be listed, for the reason the table above gives — an index
arrives through middleware and a compiled graph is given none — and an unlisted
file in a subagent's folder stops the catalogue loading. Keep a compiled
subagent's procedure inside the graph.

A *package* named after the definition — `subagents/surveyor/__init__.py` — is
not a bundle. That folder is the package, and what is under it is importable as
`surveyor.tools`; the `__init__.py` decides what it exports.

**A tool grant is not a limit here.** deepagents runs the graph as given and
never applies kingfisher's allowlist to it, so `tools:` narrows what `build`
*receives* and nothing stops the graph calling something it closed over.
`kingfisher list` marks these `[compiled]` and says so underneath.

**What `build` receives is wrapped, and that is the only guard a compiled graph
gets.** Those tools take the same virtual paths as everywhere else —
`/inputs/<name>` — resolved before the tool runs; a host path in any other
argument is refused, and a tool that raises comes back as a failed result rather
than ending the run. It rides on the tool objects because there is no middleware
in front of a graph kingfisher did not build. A tool the graph closed over
instead of taking from that list gets none of it, and is handed the path the
model wrote.

**Defer the heavy imports into `build`.** Every `.py` file under `subagents/` is
imported whenever the catalogue is read — `kingfisher list` included — and
`from langchain.agents import create_agent` costs about 370 ms. At module scope
that is paid on every listing, for a subagent the request may never activate.

**A module with no `SUBAGENTS` is an error**, not a skipped file, for the reason
a tool module without `TOOLS` is: quietly offering fewer subagents than the
folder defines is worse than saying so.

---

### A subagent that travels — a `SUBAGENTS` entry with no `build`

The third shape. A module's `SUBAGENTS` entry that writes no `build` is a
*declaration*: kingfisher assembles the subagent from what it says, exactly as it
does from a document. What makes it worth having is what it cannot say.

```python
from pathlib import Path

from langchain_core.tools import tool

HERE = Path(__file__).parent


@tool
def iso_timestamp(written: str) -> str:
    """Normalise one date to ISO 8601."""
    ...


SUBAGENTS = [
    {
        "name": "timestamps",
        "description": "Normalises the dates in a file, and flags the ambiguous ones.",
        "system_prompt": "You normalise dates. ...",
        "builtin_tools": ["read_file", "ls", "glob", "grep"],
        "tools": [iso_timestamp],        # the tools themselves, not their names
        "skills": HERE / "skills",       # resolved by this definition
        "metadata": {"ships_with": "acme-agents"},
    }
]
```

**It may write `name`, `description`, `system_prompt`, `builtin_tools`, `tools`,
`skills`, `metadata`, `source_ids` and `datazone`, and nothing else.** `tools` and
`skills` mean something different here: they hold what the definition brought,
never names, because a name is a lookup in *your* catalogue and a string or
`{name: ...}` entry in `tools` is refused. The fields it may not write name
something only one deployment knows — `subagents` names *your* subagents,
`middlewares` selects code *you* registered, `model` a profile in *your*
`models.yaml`. A definition written somewhere else cannot mean anything by them, so
each is refused with that reason rather than a generic "unknown key".

**It runs the agent's middleware**, since it can name none: the names the main agent's
file wrote, in its order and with its settings, whether it is consulted by the agent or
by another subagent. This is the one place middleware is inherited rather than granted.
A deployment that wants otherwise wires a `SubagentMiddlewares`, which
[`ports.md`](ports.md#subagentmiddlewares--what-a-portable-subagent-runs) describes.

`source_ids` names ids only *your* deployment hands out too, and is taken anyway,
because it fails the safe way: a name your callers never hold locks the subagent
shut, never open. It is who may reach this subagent, an **and** with the audience of the agent granting it,
and it is read by kingfisher and never handed to deepagents. A request pins any
subagent's model by name with `run_on`, so `model` stays with the deployment too.

**This is what makes a subagent importable from an installed package.** Export
`SUBAGENTS` from the package, and a deployment takes it by writing one file of
its own:

```python
# subagents/acme.py — the whole of the opt-in
from acme_agents import SUBAGENTS
```

Kingfisher discovers no packages and names none. Installing one changes nothing
until somebody writes that line, and the line lives in the definitions folder
beside every other definition, where `kingfisher list` and `doctor` already report from.

**The shape decides the rules, not where the entry came from.** A re-export hands
over mappings indistinguishable from ones typed into the same file, so there is
nothing for a rule about imports to fire on. Write `build` and you get the
compiled rules; leave it out and you get these. A definition that genuinely needs
your `sql_query` is not portable and belongs in a document, which is the better
format for it anyway.

#### What it carries is its own

`tools` and `skills` here hold the things rather than naming them — a folder's
contents, for a definition that has no folder. An entry of `tools` may be a
`ToolSpec`, as one of a tool file's `TOOLS` may, and what it says holds here too. They
reach that subagent and nothing else: its tools are in no catalogue, so no agent can be
granted them and no request can narrow them away. That is what an imported subagent
being **atomic** means. You use it, or you do not; there is no third option where you
take it apart.

`skills` is a directory, or a list of them — the list being deepagents' own
`SubAgent["skills"]`, so a spec written to that TypedDict loads as it is. Each is a
directory **on this host**, not a path inside the agent's backend: deepagents'
examples write `/skills/...`, which names a route in one deployment, and a
package cannot know another's routes. Kingfisher mounts each directory under
`/skills/subagents/` — one directory at the bundle's own route, several numbered
beneath it in the order listed — and tells the subagent where. Two directories
holding a skill of one name, or one directory inside another, are refused.

Each must be **absolute** — a relative path would resolve against whatever
directory kingfisher was started in, so the definition would find its skills from
one working directory and silently offer none from the next. The definition
resolves it, typically `Path(__file__).parent / "skills"`; kingfisher never
guesses.

`builtin_tools` is the exception, and deliberately. Those are deepagents' tools
rather than the definition's, so a request or agent that withheld `execute` still
withholds it. A package cannot grant itself a shell. A definition carrying `skills`
has to list `read_file` there, the tool a skill is opened with, or it is refused.

`kingfisher seed` ships `timestamps/` as a worked example.

#### Written to deepagents' `SubAgent`

A package written for deepagents, by somebody who has never heard of kingfisher,
types its subagent as deepagents' `SubAgent` TypedDict. Most of one loads as it is:

| `SubAgent` key | Here |
|---|---|
| `name`, `description`, `system_prompt` | as written |
| `tools` | a tool or a plain function; a `dict` is refused, since it names a tool rather than carrying one |
| `skills` | directories on this host, as above — not deepagents' `/skills/...` routes |
| `model` | refused: it names a profile only this deployment defines; a request pins one with `run_on` |
| `middleware` | refused: deepagents merges it by name, so the `FilesystemMiddleware` its docs suggest would replace the one carrying this deployment's rules |
| `permissions` | refused: deepagents' rules replace the parent's rather than narrowing them |
| `interrupt_on` | refused: a subagent inherits its caller's gates |
| `response_format` | refused: the parent reads a subagent's result as text either way |
| `mode` | refused: `fork` would hand a subagent its parent's whole conversation and state, where each is built from its own grant |

A refused key stops the spec loading, with the reason in the message. So does
`runnable`, deepagents' `CompiledSubAgent`: a graph built before this deployment
saw it is out of reach of what a request grants. Write `build` instead — see
*Compiled subagents* below.

The type also cannot say two things this format can. With no `builtin_tools`, the
subagent holds none of deepagents' tools — it cannot so much as read a file, and one
carrying `skills` is refused, since a skill is opened with `read_file`. Your
deployment's file adds the key where it takes the spec, and the package's dict stays
a `SubAgent`:

```python
# subagents/acme.py
from acme_agents import versions_subagent

SUBAGENTS = [{**versions_subagent, "builtin_tools": ["read_file", "ls", "glob", "grep"]}]
```

What it names is still narrowed by the request. With no `metadata`, it cannot record
where it came from. Needing that, or wanting the package to choose its own built-ins,
is the point to add the key and annotate the dict as kingfisher's `PortableSubagent`
instead — see below.

`kingfisher seed` ships `versions/` as a worked example, annotated as a `SubAgent`
so that `ty` refuses any key the TypedDict does not define, with its own module
adding `builtin_tools` the way a deployment's file would.

#### Checked before it loads — `PortableSubagent` and `CompiledSubagent`

Kingfisher publishes a `TypedDict` for each Python shape, so a type checker refuses a
misspelt or refused key in the file, where otherwise startup would:

```python
from __future__ import annotations   # or the annotation is evaluated, and needs kingfisher

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kingfisher import PortableSubagent

SUBAGENTS: list[PortableSubagent] = [
    {"name": "timestamps", "description": "...", "system_prompt": "..."},
]
```

`CompiledSubagent` is the same for an entry with `build`. Each takes exactly the keys
its shape takes, `source_ids` and `datazone` included, which `SubAgent` has no word
for. Imported under `TYPE_CHECKING`, the package still pins no kingfisher version and
runs without it installed: the entry is a plain dict either way.

A type cannot say everything the reader checks. A name in a portable entry's `tools`
and a relative `skills` path both pass a checker and are refused at load. The shipped `timestamps/`, `quarters.py` and
`show_your_work.py` are annotated this way.

#### When it wants a helper of its own

`subagents:` is refused here, so a portable definition cannot delegate to another.
There are two ways to get what a helper would have given you, and they cost
different things.

**Ship the helper as a subagent of its own**, in the same `SUBAGENTS` list, and let
an agent grant the two side by side. Each keeps the harness it would have had —
skills, the tool narrowing, the path translation. What it costs is the package's
encapsulation: the deployment has to know to grant both, and the order they work in
lives in somebody else's agent prompt rather than with the definitions.

**Or write `build`** and compose the graph yourself, delegating inside it. That keeps
the whole procedure in the package and is the right shape for one, because internal
delegation is a graph-shaped thing. What it costs is everything in *A subagent that
builds itself* above: a compiled graph is run as given, so it is mounted no skills
index and wrapped in none of kingfisher's middleware, and it reads what it needs
itself.

Folding the step into the prompt is **not** a third option, whatever it looks like.
The reason to delegate is that the subagent burns its own context and hands back an
answer; a prompt cannot buy you a fresh context, which is the one thing you were
after.


---

### Tools and skills of its own — `/subagents/<name>/`

A subagent can keep tools and skills that belong to it alone. Put them in a
folder named after it:

```
subagents/
  redactor/
    redactor.yaml          name: redactor  — the folder is named after this
    tools/
      mask_secrets.py
```

That is the rule for which folder is whose: **a folder is a bundle when it holds a
definition whose `name` matches the folder.** A folder that names no definition is ordinary
grouping — `subagents/analysis/profiler.yaml` is unchanged by any of this.

**Why you would.** An agent writing `tools: ["*"]` gets *every* tool the catalogue
holds, so anything in `tools/` is something the top-level agent can call. A
bundle is the only place a capability can sit that it cannot. It is how a
subagent comes to be trusted with something its caller is not.

**List what it takes from the folder, and only that arrives.** Each entry says
where it comes from:

```yaml
name: redactor
description: Quotes from files that may hold credentials, with secrets masked first. Use before quoting an untrusted file.
builtin_tools: [ls, glob, grep]   # no read_file: raw text never enters the transcript
tools:
  - name: mask_secrets
    source: bundled       # subagents/redactor/tools/
system_prompt: |
  You quote from files that may contain credentials. `mask_secrets` first,
  always; never read a file you are about to quote from any other way.
```

A skill of its own sits in `skills/` beside `tools/` and is listed the same way,
`{name: sampling, source: bundled}` under `skills:`. Like any skill it is opened
with `read_file`, so the definition has to hold that. `redactor` holds no
`read_file`, on purpose, so its procedure is its prompt; `kingfisher seed` ships
`timestamps/` as the subagent with a skill of its own.

`source` takes `shared`, the catalogue's own `tools/` or `skills/`, and
`bundled`, this subagent's folder. A plain name means `shared`, so every other
line you have written keeps its meaning. `redactor` lists nothing shared, so it
gets no catalogue tool; to keep every catalogue tool as well, write
`tools: ["*", {name: mask_secrets, source: bundled}]`.

**The list and the folder must match, in both directions.** A file in
`redactor/tools/` that the definition does not list stops the catalogue loading,
and so does a listed name the folder does not hold:

```
subagent 'redactor': redactor/tools/ holds later, which tools: does not list --
add each as {name: <it>, source: bundled}, or move it out of the folder. Only what
is listed reaches the subagent, so the list and the folder have to match
```

That is what makes the folder safe to change. Dropping a file into it cannot
hand the subagent a capability with no line in any file altered, and renaming
`redactor` cannot take every one away without a word: the definition still lists
entries from a folder it no longer owns, and that is refused too. `kingfisher
list` prints the mismatch under the subagent and `doctor` fails on
`bundled entries`, so both say it before startup does.

**A bundled name cannot be a built-in's.** A `read_file` in `redactor/tools/` would
take the name the agent runtime dispatches, and `redactor` would call your tool
where every other graph calls the file reader -- with none of the rules that one
applies. Refused where a catalogue tool of that name is refused, and for the same
reason:

```
offered tool(s) read_file would replace a built-in of the same name; rename
them in subagents/redactor/tools
```

Checked for every bundle the catalogue holds, whether or not a request activates
that subagent, so `Kingfisher(...)` refuses it at startup and `doctor` fails on
`tools` with the folder to go and open. Tools a portable definition carries in
Python are held to the same rule.

**The subagent holds them whatever the request granted.** Activating `redactor`
is what grants its parts — a caller never names them, which is the point, since
naming them would mean knowing they exist. Leaving `redactor` out of a request's
`capabilities.subagents` declines the whole subagent; there is no finer lever, deliberately. For the same
reason a bundled skill takes no lock, on its entry or in `skill_locks.yaml`: it reaches
whoever reaches the subagent.

**Only a subagent has a folder.** `source: bundled` in an agent file is refused,
and so is the path form `file::name` on a bundled entry — the folder already says
where it is. `source: shared` is accepted in either file.

**A compiled subagent gets the tools half only.** Its `tools/` reach the graph;
a `skills/` folder beside it is refused. [A subagent that builds
itself](#a-subagent-that-builds-itself--subagentsmodulepy) has the detail.

**A bundled tool answers for its name.** A definition inheriting the catalogue
with `"*"` and listing its own `fetch` gets its own, whatever the catalogue grows
later. Listing `fetch` both as shared and as bundled is refused, since a subagent
dispatches by name. `kingfisher list` prints the inherited case as
`fetch  [private tool, shadowing the catalogue's]`, because shadowing is only
acceptable while it is visible.

**One definition per bundle folder.** `redactor/helper.yaml` beside
`redactor/redactor.yaml` is refused: whether `helper` is inside the bundle has
no honest answer, and the two answers differ in what `helper` may call.

**A folder nobody is named for is reported, not refused.** A grouping folder may
have directories in it, so a `tools/` or `skills/` under a folder that names no
definition is legal. It is usually a renamed bundle, and the definition that
walked away is refused from its own side if it listed anything — so
`kingfisher list` prints

```
  ! redactor/ holds tools/ or skills/ that reach no subagent — nothing in it is named redactor
```

and `doctor` warns on `subagent bundles`, neither of them failing.

**`tools` and `skills` are reserved directory names** anywhere under
`subagents/`, so a skill's own `config.yaml` is never read as a subagent
definition. A grouping folder cannot be called either of them, and one directly in
`subagents/` is no subagent's own either: `doctor` warns on `subagent folders` that
nothing reads it.

**What a listing shows.** Private assets appear indented under their owner:

```
subagents
  redactor  (redactor/redactor.yaml) — Quotes from files that may contain credentials…
      tools: redactor::mask_secrets
      builtin tools: glob, grep, ls
      mask_secrets  [private tool]
  timestamps  (timestamps/timestamps.py) — Finds dates in a file, normalises them…
      tools: timestamps::iso_timestamp
      builtin tools: glob, grep, ls, read_file
      iso_timestamp  [private tool, carried]
      iso-8601  [private skill, carried]
```

**Two limits, stated rather than discovered.**

*A private skill is unadvertised, not unreadable.* Skills are mounted read-only
under `/skills/`, and anything holding `read_file` can open a bundle's skills
there — no read of one is ever denied. The shared catalogue differs: a grant
naming some skills denies reads of the rest, a grant of none denies every one,
and a grant of every skill leaves all of it open. What a bundle buys for a
skill is that no other subagent is *told* about it. A private tool is
stronger: an ungranted tool is never bound into an agent, so it cannot be
called at all. Do not put in a bundled skill anything you would mind another
subagent reading.

*A bundled skill's scripts are not runnable.* A skill's scripts are executed by
the shell against `$KINGFISHER_SKILLS`, and the sandbox grants the shell the
skills catalogue only. A bundle sits under `subagents/`, so its skills can be
read and listed but not run. Keep executable skills in the shared catalogue.

*A subagent's skills sit directly in its folder.* `skills/<name>/SKILL.md`, as in a
mount, and not the one folder of grouping the shared catalogue allows: the subagent
is given its folder as one source, and a source is read one level down. A skill in a
subfolder is not loaded or granted, and `kingfisher list` and `doctor` say where it
is. A definition listing one as `source: bundled` is refused, saying it sits in a
subfolder.

---

## Skills — `/skills/<name>/SKILL.md`, or one folder deep

deepagents' format, unchanged. A directory per skill, `SKILL.md` with `name` and
`description` in frontmatter and the procedure in the body.

**One folder of grouping, and no more** — where tools and subagents nest as deep
as you like. The difference is who reads them: those are walked by kingfisher,
while a skill is read by the *agent*, and deepagents looks for `SKILL.md`
directly inside each entry of a source and no further. Each folder is registered
as its own source, which buys exactly one level:

```
skills/code-review/SKILL.md            -> code-review
skills/research/lookup/SKILL.md        -> research::lookup
skills/research/deep/lookup/SKILL.md   -> unreachable
```

`--list` reports anything hiding below that, because the alternative is a
catalogue that simply looks empty.

### Two skills with the same name

A folder is a *source*, and a skill's full identity is `source::name` — the same
spelling a subagent's `tools:` uses. That lets a vendor pack and a team's own
folder both ship a `lookup` without one replacing the other.

**A bare name stays legal wherever it is unique.** The qualifier is required once
two sources offer the same name, and then it is *required* rather than guessed:

```
capability error: 'lookup' is offered by more than one source, so naming it
alone would silently pick one: write legal::lookup, research::lookup
```

That refusal is the point. Adding a colliding skill turns a working grant into a
loud error instead of silently changing which skill the caller gets.

**One skill is one entry, however it is spelt.** `audit` and `catalogue::audit` in
one `skills:` list are the same skill, and are refused when the definitions load:
each entry may say who is told of it, and only one of the two could apply.

**Within one source a name is one skill.** Two directories in one folder whose
headers give the same `name` stop startup, naming both: deepagents would offer one
and drop the other, and the one dropped would be readable by path to a caller no
grant or lock lets near the name.

Renaming is still the better answer for anyone who controls both files — the
model chooses between two entries on description alone, and two distinct names
tell it more than one name and a qualifier. This exists for when nobody controls
both.

The mechanism is progressive disclosure: **only the name and description are in
context by default.** The body is read when the agent decides the skill applies.
So the description does the work — it is a trigger condition, not a summary. Say
when to reach for this, in the words a task would use.

```markdown
---
name: code-review
description: Reviewing a diff or a set of source files for defects — correctness,
  error handling, and tests — and reporting findings with enough evidence to act on.
---

# Code review

Read the diff first, then the files it touches. Report each finding with the
file, the line, and what goes wrong — a finding nobody can locate is a comment.
```

Three shapes:

- **Single file.** `skills/<name>/SKILL.md` and nothing else. The common one.
- **A `reference/` file the body points to,** read on demand. Use this when the
  detail is long and most tasks will not need it: `SKILL.md` stays short enough
  that reading it is cheap, and the reference is fetched only when it applies.
  Name it from the skill's own folder — "`reference/format.md` in this skill's
  folder" — and never by a path under `/skills/`: a mount or a regrouped catalogue
  moves the skill, and the agent finds its folder in the skill list, which says
  where each `SKILL.md` is.
- **A script the body tells the agent to run.** Put it under the skill —
  `skills/<name>/scripts/` — and give the command in the procedure, reaching it
  through `$KINGFISHER_SKILLS`, which the shell exports as the catalogue's path,
  and the skill's folder under it, which is the agent's to fill in:

      cd "$KINGFISHER_SESSION_ROOT" && python3 "$KINGFISHER_SKILLS/<folder>/scripts/timeline.py" inputs/api.log

  with the body saying what `<folder>` is: this skill's path under `/skills/`, as
  the skill list gives it, without `/SKILL.md`.

  Reach for this where a step is mechanical and a model doing it by eye would
  miss things — `skills/incident/timeline/` walks every line of a log so a
  write-up is not built from whatever the model happened to read. The command
  takes shell paths, not the file tools' virtual ones, and the script runs
  under whatever interpreter the shell finds, so keep it to the standard
  library: nothing installs a skill's dependencies. Only a skill in the shared
  catalogue can do this — [a bundle's are readable and not
  runnable](#tools-and-skills-of-its-own--subagentsname).

A skill the agent declines to read is not a failure. If the task did not warrant
it, not loading it is the mechanism working.

---

## Access — `source_ids:` in the definitions

Which source ids may reach which agents, subagents, tools and skills. Optional:
with no `source_ids:` line anywhere, kingfisher controls nothing by source id, and
with one, every call says who is calling. A tool says who it admits in its own file,
through a `ToolSpec` — see
[`tools.md`](tools.md#or-a-toolspec-when-the-tool-says-who-may-use-it).

A source id is a name a lock writes and a caller holds, and nothing else — not a
path a definition was read from, and not a data file a run is handed. Nothing
resolves it to either. Quote one YAML would type, `source_ids: ["1001"]`: an unquoted
number, or `yes`, is refused rather than read as the text it happens to print as.

Two files to read alongside this section: `assets/agents/analyst.yaml` and
`assets/subagents/auditor.yaml`. `seed` leaves them behind by default, because a lock
switches on access control in the definitions folder it is copied into — `kingfisher seed
--all` copies them when that is what you want. `subagents/quarters.py` and
`tools/sql_query.py` are left behind for the same reason: a lock written in Python
counts as one, and a tool's only place to write it is there.

**Audiences live with the thing they lock.** An agent or a subagent says who may
reach it on its `source_ids:` line, a tool in its `ToolSpec`, and a skill in
`skill_locks.yaml` beside these folders. Nothing else is central: the vocabulary —
which names exist — is every name these lines write, collected at startup, so there
is no second list to keep in step with them.

```yaml
# agents/assistant.yaml
name: assistant
description: Answers questions about the data in this workspace.
source_ids: [A, B]                 # who may run this agent
builtin_tools: ["*"]               # `task` reaches reviewer, `read_file` a skill
tools: [sql_query, http_fetch]     # names: a tool's lock is in its own file
subagents: [reviewer]              # names: a subagent's audience is its own line
skills: [audit, code-review]       # names: a skill's lock is in skill_locks.yaml
system_prompt: |
  ...
```

```python
# tools/sql_query.py  — this tool is for A, in every agent that grants it
TOOLS = [ToolSpec(sql_query, source_ids=["A"])]
```

```yaml
# skill_locks.yaml  — only A is told about this procedure, in every agent listing it
- name: audit
  source_ids: [A]
```

Read again whenever the definitions change, so a revocation reaches the next turn, in
every session.

### Who is calling

Once one definition carries a lock, every call has to say:

```python
kf = Kingfisher(config_from_env(), sessions=LocalSessions())
kf.run(Request(task="...", agent="assistant"), source_ids=["B", "C"])
```

`kf.run(...)` with nobody named is **refused**. That refusal is the point: the
dangerous failure is a handler that forgot the boundary, and without it that
handler would serve every caller everything with nothing to show for it. To run
with no caller deliberately, say so:

```python
kf.run(..., source_ids=UNSCOPED)           # a value someone typed, and greppable
```

It takes source id *names*, never a `Capabilities`. A name is resolved against the
definitions this deployment wrote, so the only thing anyone can hand in is an
input — there is no spelling of "give me everything" except `UNSCOPED`.

### The spellings, and one rule

`source_ids:` on a definition is the **default audience** for everything it holds,
since what it holds is reached only through it. That one rule covers every form the
selection fields already had, so a definition written before audiences existed keeps
its exact meaning once a `source_ids:` line is added above it:

```yaml
source_ids: [A, B]
tools: ["*"]               # every tool, for A and B
```
```yaml
source_ids: [A, B]
tools: [sql_query]         # a list — that tool, for A and B
```

A tool its own file locks is held to that as well, so `sql_query` above is for
whoever opens this agent *and* passes the tool's `ToolSpec`. A skill that
`skill_locks.yaml` locks is held the same way.

**Any overlap grants.** A longer list means *more* callers, which is what
everyone reads an access list as meaning. `["*"]` is everyone.

### A skill's lock — `skill_locks.yaml`

One entry per locked skill, in the words an agent's own line uses:

```yaml
- name: tabular-qa
  source_ids: [sales_db]
- name: legal::contract-review   # qualified where two folders offer the name
  source_ids: [legal_team]
  datazone: emea                 # and only callers in this datazone
```

**Beside the definitions, not in the skill's folder.** A vendor's pack is replaced
whole on its next release, which would drop a lock kept in it without a word, and
the agent can read everything under `/skills/`. The file sits next to `models.yaml`,
and the shell is kept out of it as it is out of that one.

**A skill this file does not name is told to everyone who opens an agent listing
it**, as a tool with no lock is usable by them. **A lock holds wherever the skill is
listed**, so a `skills:` entry is a name and nothing else. One writing `source_ids`
is refused at load, with the lines to paste here:

```
analyst.yaml: skills entry 'tabular-qa' writes source_ids, which a skills entry
does not take: [...] Write the entry as - tabular-qa, and add to skill_locks.yaml:
  - name: tabular-qa
    source_ids: [sales_db]
```

What that gives up is one skill told to different callers in two agents. Leave it
off the agent that should not offer it.

A lock is an **and** with the agent's own line, since a skill is reached only
through an agent: `[pii]` on a skill listed by an agent locked to
`[sales_db, audit_log]` reaches whoever opens that agent *and* holds `pii`.

Refused when the definitions load, each because the alternative is a skill told to
somebody its lock was written to keep it from:

- a lock naming no skill here, which is what a renamed skill leaves behind;
- a bare name two folders offer — write `research::lookup`;
- one skill locked twice, under one spelling or two — the refusal shows both
  audiences and keeps neither, since only the author knows which was meant;
- an entry that locks nothing: no `source_ids:` and no `datazone:`, or `["*"]`;
- a skill from a subagent's own folder, which reaches whoever reaches that subagent —
  lock the subagent, or move the skill into `skills/` and lock it here.

`seed` leaves the file behind unless run with `--all`, as it does every definition
carrying a lock.

**No file, or an empty one, locks no skill**, so ship it with your definitions: a deploy
that leaves it behind opens every skill it locked and starts as before. `kingfisher
doctor` says how many skills are locked and in which file, `none` where there is no file,
and fails where the file will not load.

Note what a lock is and is not, because a skill was never a boundary: a skill out of
reach is not advertised, and reading it is refused for that run, but the file is
still on disk and an agent holding `execute` can read anything. The boundary is the
tools a skill's procedure would need, which have locks of their own.

### Which fields take an audience

On an entry, none. A tool, a subagent and a skill each say who may use them in one
place, and an entry under `tools:`, `subagents:` or `skills:` that writes
`source_ids` is refused at load, saying where the line goes instead:

```yaml
source_ids: [A, B]
builtin_tools: ["*"]         # `task` and `read_file`, for the lines below
tools: [sql_query]           # the lock is ToolSpec(sql_query, source_ids=[...])
subagents: [reviewer]        # the audience is reviewer.yaml's own source_ids:
skills: [audit]              # the lock is audit's entry in skill_locks.yaml
```

So who may use a tool in an agent is three checks, each in one place: whether the
caller can open the agent, its own `source_ids:`; whether the agent lists the tool,
its `tools:`; and whether the caller passes the tool's own lock. To answer "who can
use `http_fetch`?" you read its tool file, not every agent that lists it. An agent
still decides what it holds by listing it — leave a tool off and it is not this
agent's. A skill is the same three checks, its lock read from `skill_locks.yaml`.

A skill reaches the model by a different road from a tool — it is advertised
through a middleware rather than registered as a callable — and a skill out of
reach is not advertised at all.

**`builtin_tools` deliberately takes none.** deepagents registers its own tools
itself, so kingfisher can filter them but never leave them out of a graph, and a
model has been measured calling `execute` from memory when it was never offered.
Writing a mapping there is refused rather than parsed as a
single tool named `{'execute': ['A']}`.

What gates the built-ins is which *agents* a source id may open: an agent declaring
`builtin_tools: [read_file, ls, glob, grep]` cannot yield the shell to anyone,
whatever they ask for.

### Who reaches what, in one listing

Each lock is one line in one place, so `kingfisher list` prints each once, by what
it locks:

```
access — by definition
  agent analyst  [sales_db, audit_log]
  subagent ledger  [*]  datazone: finance
  subagent reviewer  [A, B]
  tool counter::count  [A]
  tool sql_query  [sales_db]
  skill tabular-qa  [sales_db]
```

A datazone follows the source ids it is required beside, and a subagent's own tool
is named for its subagent, `counter::count`. `--json` carries the same, under
`audiences`. Run with `--as`, the listing shows none of this: what a caller reaches
is theirs to see, and the policy is not.

### Which of one caller's names open anything

`Kingfisher.opened_by` answers the other question an operator has about a caller:
which of the names they hold open anything under one agent, and which single name
they do not hold would open something more.

```python
opened = kf.opened_by("analyst", source_ids=["sales_db"], datazone="finance")
opened.opens.source_ids   # of theirs, the ids that are why they reach something
opened.opens.datazones    # of theirs, the zones that are, as bare zone names
opened.would.source_ids   # ids they lack, each of which alone would open something
opened.would.datazones    # zones they lack, likewise
```

A name opens something when it sits in an audience entry this caller satisfies,
so where two names each open the same agent both are reported -- it answers what
is a reason, not what is required. `would` names the one name missing from an
entry otherwise satisfied, so it says nothing where two are missing: under an
agent a caller cannot open, no tool of that agent's reports its own lock, because
every audience is held jointly with the path that reaches it.

It reads the definitions only, and it answers for an agent this caller cannot
reach, which is the case `would` exists for. A name nothing defines, and
`UNSCOPED`, are the two it will not take: the first opens nothing anywhere, and
the second is the absence of a caller, where `[]` is a caller holding nothing.

It is the operator's answer *about* a caller, and deliberately not that caller's
own view: it names a lock they do not pass beside the name that would pass it,
which the listing above withholds as policy. Hand it on to your own callers and
you have handed them the vocabulary.

### No `source_ids:` line means everyone

An absent optional field means no restriction, which is what it means everywhere
else in these formats — and reading it as "nobody" would stop every unannotated
definition working the moment the first lock was written. So adoption is
incremental: annotate the sensitive definitions first.

That must not also be silent, so `kingfisher list` names what carries no line:

```
access:
  no source_ids: line, so reachable by everyone:
    agent assistant
    subagent extractor
```

### One grant, everywhere

The caller's source ids bound the agent, its subagents, and their subagents alike. A
subagent's own `source_ids:` is its audience — "this one is sensitive wherever it is
used" — and the only one: a parent names it and says nothing about who reaches it.

So a subagent whose tools are partly out of reach **runs with the rest**, and
nothing tells the caller what it lacks — [out of reach reads as not
offered](#what-a-caller-can-see):

```yaml
# subagents/reviewer.yaml
name: reviewer
source_ids: [A, B, C]
tools: [sql_query, http_fetch]
```

```python
# tools/sql_query.py
TOOLS = [ToolSpec(sql_query, source_ids=["A", "B"])]
```

A caller in `C` gets a `reviewer` holding `http_fetch` and not `sql_query`.
Write subagent prompts to cope — *"if you can check the figure against the
database, do; if not, say so"* — because the caller decides, not the file.

**An ungranted tool never reaches the graph.** It is not attached and then
refused: `create_deep_agent` is handed only what the caller reaches, so the model
is never told it exists and never spends context on its schema. An ungranted
subagent is never compiled, so its graph is never paid for either.

### Compiled subagents

A Python-declared subagent may carry `source_ids`, and lists its tools by name:

```python
SUBAGENTS = [
    {
        "name": "profiler",
        "description": "...",
        "source_ids": ["A", "B"],
        "tools": ["sql_query"],
        "build": _build,
    }
]
```

`source_ids` is a real boundary: whether a compiled subagent is built at all is
kingfisher's decision, so there is nothing there for a graph to ignore.

`tools` is a list of names, as in a file. A tool's own lock narrows what is
**handed to** `build`, with the caveat the plain list already carries: deepagents
applies no allowlist to a graph it did not build, so a `build` that ignored what
it was given could call anything it holds. A mapping saying who may use each tool,
`{"sql_query": {"source_ids": ["A"]}}`, is refused: the lock goes in the tool's
file. `skills` and `subagents` are refused for a compiled subagent regardless —
see `NOT_COMPILED`.

### What a caller can see

**Out of reach reads as not offered.** An asset a caller's source ids do not reach is
absent from listings, from the "the definitions offer …" in a refusal, and from
the report of what a run withheld. Naming one gives the same answer naming a typo
does, so nothing lets a caller enumerate the catalogue by guessing.

A mistake in a definition's own file is the file's, so it is refused whoever is
calling: a subagent nothing defines, two of a name, a loop. What such a refusal offers
instead is still only what the caller reaches, but three of them name what they are
about, out of reach or not, because no true wording hides that it exists: a file naming
a bare name two subagents share, an agent's file naming both, and a loop. A caller
meets these only through a file the operator has to fix anyway.

The operator's view is the whole of it:

```
$ kingfisher list                 # every definition, its audience, and a roll-up
$ kingfisher list --as B,C        # exactly what that caller sees
```

`list` is exempt from the refusal above, and only `list`: it is read-only, and
whoever runs it is on the host with the definitions already in front of them.
Running a *turn* still has to say who is calling.

### Agents, and what a session does not let you keep

`agents` is checked where the *name* is resolved: when a session is opened, and
again on **every turn afterwards**.

A session keeps its agent for life, and a session id is a bearer credential.
Checked only at the open, holding one would be a durable grant to an agent you
may not open, and a caller who lost a source id would keep running what they had. So:

- A leaked session id runs no agent its holder could not open themselves. It does
  hand over the conversation: its holder is shown everything earlier in it, results
  from tools their own source ids do not reach included. Kingfisher has no users to
  tell apart, so keeping each session id to the people allowed to read it is the
  caller's job, as deciding their source ids is.
- A demotion takes effect on the caller's next turn, and an in-flight
  conversation on an agent they can no longer reach stops being usable. That is
  intended, not a bug — it is the same answer as "you may not run this agent",
  arriving at the first moment it became true.

### A name nothing locks opens nothing

A source id a caller names that no definition uses is held all the same, and opens
nothing a lock shuts: refused, a call would pass or fail on which locks exist that
week. A misspelt lock is not refused either. `source_ids: [sales_bd]` locks its
definition to a name nobody holds, so it fails shut rather than open, and
`kingfisher list` is where it shows — every name in use beside the definitions
using it, so `sales_bd` written once sits beside `sales_db` written five times:

```
access — names in use
  sales_bd  agent reporter
  sales_db  agent analyst, subagent auditor, subagent quarters, tool sql_query
```

`--json` carries the same under `vocabulary`, and a scoped listing none of it. A name
beginning `datazone=` is refused, in a definition and from a caller: that is how a
datazone is held, and it is passed as one.

**A name stands only for itself.** A role that should reach what `A`, `B` and `C`
reach is the caller's to spell out: the deployment sends `["A", "B", "C"]` for it,
in the same code that decides who its callers are. Kingfisher has no users, only the
source ids a call names, so what a role holds is the deployment's to know.

### Requiring several source ids at once

An audience list is an **or**: any one of the names is enough. An entry of that
list may be an **and**, written as a **set**, which is satisfied only in full:

```yaml
source_ids: [audit_log, {finance_db, pii}]
```

Either an `audit_log` holder, or a caller holding *both* `finance_db` *and* `pii`.
That is or-of-ands, which is the shape access rules actually take, and it stays one
field with no rule about how two fields combine. A requirement two definitions share
is written in each, since a name means only itself.

- **A set is a set of names, not a mapping.** `{finance_db: pii}` is refused:
  read as a set it would take `finance_db` and throw away what was written
  beside it.
- **In Python, a requirement is a Python set:**
  `source_ids=["audit_log", {"finance_db", "pii"}]`. A list or tuple inside the
  audience is refused rather than read as *all of*, because the same brackets
  already mean *any of* one level up.

`kingfisher list` writes a requirement the way the file does, `{finance_db, pii}`.
The `--json` form nests it instead — `[["finance_db", "pii"]]` — so a script never
has to parse a set out of a string.


### Datazones — a second field beside source ids

A caller may also be **in a datazone**: one name, and the [extra
ones](#extra-datazones--zones-that-nest) a deployment whose zones nest names beside it.
A subagent or a tool may say which datazone it is for, and a caller reaches it only from
that one.
`assets/subagents/quarters.py` is this section as a working file, and `analyst.yaml`
grants it.

```yaml
# subagents/ledger.yaml
name: ledger
description: Reads the ledger.
datazone: finance
system_prompt: |
  ...
```

```python
kf.run(Request(task="...", agent="analyst"), source_ids=["sales_db"], datazone="finance")
```

`kingfisher run`, `decide`, `list` and `artifact` take `--datazone NAME` beside
`--as`. In Python, a subagent declared without `build` writes `"datazone": "finance"`,
and a tool file writes `ToolSpec(tool, datazone="finance")`.

- **It is an *and* with everything else.** A caller has to pass the subagent's or
  tool's `source_ids` *and* be in its datazone.
- **A caller in no datazone reaches only what names none.** Forgetting to pass one
  must not hand a caller every datazone's tools. `UNSCOPED` switches both checks off.
- **Left out is any, and `"*"` is not.** In `source_ids` it is everyone, but a
  datazone has no such word: `datazone: "*"` is refused when the definition loads, and
  `seed` leaves it behind as it does any datazone.
- **An agent has no datazone**, and writing one is refused: an agent runs in
  whichever datazone its caller names. Nor does an entry —
  `{name: payroll, datazone: hr}` is refused, since on an entry it could only repeat
  the tool's own or contradict it.
- **A datazone decides a turn's tools, not who may read the session.** What a finance
  turn's tools returned stays in the session, and whoever holds its id reads it and may
  carry it on from any datazone. Keep a session's id from callers who should not have it:
  which session is whose is your application's to settle before it calls.
- **A datazone nothing requires opens nothing**, as an unused source id does, and a
  misspelt one locks its subagent or tool shut; the listing shows each datazone in
  use beside what requires it, as `datazone finance  subagent ledger`. With no lock
  anywhere, a caller naming a datazone is refused. `seed` leaves a definition naming
  one behind, as it does one naming a source id.
- **Nothing is refused for being unreachable.** An agent that names a finance tool is
  not wrong for an hr caller — the tool is left out of that caller's build.

### Extra datazones — zones that nest

Where a deployment's datazones nest, a caller in one is also in the zones above it, and
the call names those beside its own:

```python
kf.run(request, source_ids=["sales_db"], datazone="pmvep", extra_datazones=["common"])
```

`--extra-datazones common,pm` on the command line, beside `--datazone`. Kingfisher keeps
no map of which zone sits inside which: the deployment expands it on every call, as it
expands a role into the source ids it stands for.

- **What any of them requires is offered.** A subagent, tool, skill or prompt slot
  written `datazone: common` is offered as one written `datazone: pmvep` is, and a slot
  keyed on each fills with both.
- **A tool is told the one the caller is in.** `Caller.datazone` is `pmvep`; the extras
  are not on `Caller`.
- **A session answers to exactly the zones its first zoned turn ran in**, `{pmvep,
  common}`. Not to fewer: a `pmvep` caller without `common` would read what `common`'s
  tools returned. Nor to more: a caller in a zone below `pmvep` is in `pmvep` and `common`
  as well as its own, and would leave its own zone's results there. When the zones above
  one change, sessions made before can no longer be reopened.
- **Extras need a datazone.** `extra_datazones` with no `datazone` is refused: forgetting
  the zone must not open what the extras lock. The datazone repeated among them is
  accepted, so one list can be sent for every caller.
- **Each is named as a datazone is** -- not blank, not `"*"` -- and the extras are a
  list: a bare string is refused.
