# Writing your own

Kingfisher reaches the world through the interfaces in
[`core/interfaces.py`](../../src/kingfisher/core/interfaces.py) — what runs a shell
command, and where kingfisher's logs go — and through the `sessions` every
deployment names. The interfaces have defaults; the sessions have none to fall back
on, and kingfisher's own, `LocalSessions`, works on one host with its own disk. This
page is for a deployment that needs one of them to be something else — a sandbox, a
bucket, another machine.

A different question from *what can I set?* — [`configuration.md`](configuration.md)
lists the variables, and `.env.example` argues each one where it is set. This
page is about writing the thing a setting names.

Yours subclasses the interface it stands in for. Each is an abstract base class,
importable from `kingfisher.plugins`, so a method you left out is refused when yours is
made. A class that subclasses nothing is refused however many of the methods it has:
when it is wired, as a keyword on `Kingfisher` or by `KINGFISHER_SESSIONS`, and for a
runner, which `runner=` makes per session, the first time a session opens. A plugin of
yours that takes one of its own refuses it the same way, with `refuse_unless_subclass`.
Subclassing is also how yours inherits what an interface writes for you: `local` on a
`CommandRunner`, and every async twin on `Sessions`.

## The two ways to supply one

**As a constructor argument**, which every port accepts:

```python
kingfisher = Kingfisher(cfg, sessions=LocalSessions(runner=my_runner), run_events=my_sink)
```

**As a setting**, for the command line only. A constructor argument reaches the
construction site you control, and the `kingfisher` command builds its own with
nowhere to point it. `KINGFISHER_SESSIONS` is where every verb but `seed` is told
the sessions, and the only port the command takes: it runs every other one as
kingfisher's own, and code that needs another builds its own `Kingfisher`.

```
KINGFISHER_SESSIONS=mycompany.sessions:build_sessions
```

It names `module:name` — something **callable with no arguments** that returns
yours. Zero arguments is the whole convention: kingfisher does not know
whether yours wants a bucket, a region, a DSN or a pool, so it asks for none of
them and your factory reads its own configuration. A class with a no-argument
`__init__` satisfies it as readily as a function.

Kingfisher checks the **name**, not the building. A spec that will not parse, a
module that will not import, an attribute that is not there, a result of the
wrong type — each is a `ConfigError` naming the setting. A factory that raises
its own exception is left alone: that is your code failing at your job, its type
may be one your own error handling knows, and the traceback already says which
setting reached it.

## Which there are

Beside `sessions`, `Kingfisher` takes these, each optional and left to kingfisher's own
when left out:

| What it changes | Keyword | Where |
|---|---|---|
| **Prompt text** | `instructions` | [`formats.md`](formats.md#the-prompt-is-added-to-not-replaced) |
| | `turn_instructions` | [below](#turninstructions--text-for-one-turn) |
| **What a turn may hand over or run** | `pdf_attachments` | [below](#pdfattachments--what-the-model-is-handed-in-place-of-a-pdf) |
| | `scratch_run_limit` | [below](#scratchrunlimit--which-graphs-tools-may-run-commands) |
| | `subagent_middlewares` | [below](#subagentmiddlewares--what-a-portable-subagent-runs) |
| **After the turn** | `run_events` | [below](#runevents--where-kingfishers-logs-go) |
| | `unused_results` | [below](#unusedresults--what-becomes-of-a-recorded-result-nothing-names) |
| **What outlives the session** | `memory_store` | [below](#memorystore--a-users-memory-across-their-sessions) |

Something kingfisher does that you want done differently is usually middleware, which a
definition names. One of these exists where only kingfisher knows what the change needs
-- a verdict, which graph is built, the end of a turn -- and it has to hold for every
agent with no definition able to forget it. `docs/decisions.md` has the rules a new one
is admitted by.

## What yours has to promise

Each interface says what an implementation has to keep, in its own docstring, and
this page says why each promise matters where it describes the interface. Two of them
kingfisher checks itself, on every backend a session opens; see *Checking what you
returned* below. The rest are yours to test.

Kingfisher holds its own implementations to every promise with plain functions that
raise `AssertionError`, in this repository's `tests/checks/`: `runner.py` for a
`CommandRunner`, `sessions.py` for a `Sessions`, and `backend.py` for what its `open`
returns. They ship with no wheel, and copying them is the shortest way to hold yours to
the same. A sessions check and a backend check each take a `make` returning a fresh
`(Config, thing)` pair, because what they hold you to is that deployment's layout. Most
do more than read: a backend is checked by writing files through it, and a runner by
running commands, one of which waits a second for a timeout. Run those where you would
run an integration test.

They are worth running even if yours looks obviously correct. Sessions that hand
every session the same storage pass every functional test you are likely to write,
while each caller reads every other caller's files as their own.

## `CommandRunner` — what runs a shell command

A subclass of `CommandRunner` writing `run(command, timeout=None)`, returning a
`CommandResult`. For a deployment that
runs commands somewhere else, or as another user, or with resource limits. Kingfisher's
own shell always hands it a `timeout`, `KINGFISHER_EXECUTION_TIMEOUT_S` at most.

Supplied to kingfisher's own sessions as a **callable taking the session
directory**, not an instance: `LocalSessions(runner=lambda session_dir:
MyRunner(session_dir))`, passed as `sessions=`. A runner is built for one session —
kingfisher's own Landlock fence is, because its policy is generated from the session
— and a shared instance could not know which session it was running for. It goes on
the sessions rather than on `Kingfisher` because only they know where a
session is on this host; sessions of your own run their commands however
their `open` builds the backend.

Held by `tests/checks/runner.py`, whose checks run commands, two of them through a
timeout. Things to know:

- **`local` decides whether the fence is applied.** The command arrives already
  confined when `local` is True, which is the default and what you get by not
  saying. A runner that ships the command elsewhere must set `local = False`,
  because the confinement names paths on *this* host — a `sandbox-exec -f
  /Users/.../shell.<digest>.sb` sent to another machine fails looking like a broken remote
  shell rather than a wrong prefix.
- **Setting `local = False` when you are local loses the fence**, silently. The
  default is True so that forgetting the flag yields more confinement than
  needed, never less.
- **What a command starts goes with it**, when it exits and when its time runs out.
  Start it in a process group of its own and kill the group, not only the shell: a
  process left behind writes into the session after the turn has let go of it.
  `a_command_leaves_nothing_running` looks for the mark such a process would leave in
  `$TMPDIR`, and refuses to pass a shell that cannot write there.
- **A runner is handed the command and nothing else** — no working directory and no
  environment, local or not. Its shell starts wherever the runner starts it, and
  `$TMPDIR` and `$KINGFISHER_SKILLS` are whatever they are there. So the agent is not
  told what kingfisher tells it about its own shell, which says all three; it is
  told, neutrally, that the shell may not see the session's files. Say what yours
  sees with `shell_prompt=` beside the runner: see
  [`ShellPrompt`](#shellprompt--what-the-agent-is-told-about-your-shell).
- **Say where your shell sees the session with `session_root=`**, a function of the
  session folder like `runner`, and have the runner put the same value in its shell's
  environment as `KINGFISHER_SESSION_ROOT`. One function can feed both:

  ```python
  where = lambda session_dir: f"/home/runner/job-{session_dir.name}"
  LocalSessions(runner=lambda session_dir: SshRunner(root=where(session_dir)), session_root=where)
  ```

  The agent is then taught to spell a session path from the variable,
  `"$KINGFISHER_SESSION_ROOT/inputs/data.csv"`, in its prompt and in `execute`'s
  description, and a command that misses a file-tool path is answered with that
  spelling. A remote runner gives its own side's path. The command still reaches `run`
  exactly as the model wrote it: kingfisher puts nothing in front of it, so exporting
  the variable is the runner's job. `session_root=` without a runner is refused, since
  kingfisher's own shell exports its session folder itself; without `session_root=`,
  the agent is told nothing of the variable.
- **A subclass of `LocalSessions` keeps the runner.** `super().open(...)` builds
  the backend with the runner the instance was given, so an `open` that adjusts what
  it built still runs its commands where you chose. See
  [`sessions`](#sessions--the-filesystem-the-agent-runs-against).
- **A timeout is a result, not an exception**: `exit_code` 124, the shell's own,
  with output saying so. Raising would make your failure the model's problem
  rather than a tool result it can read and retry. This is the one the checks
  exist for: every timeout API in Python raises, `subprocess.run(timeout=...)`
  included, so the obvious implementation gets it wrong and nothing else would
  say so.

`CommandResult` is exported from `kingfisher.plugins` — you return one of these, so
you need it. It carries `output`, `exit_code` and `truncated`; `exit_code` is not
optional, because a caller deciding whether a command worked has nothing to do
with `None` but guess.

Only *running* the command is delegated. File access is not, and deliberately:
the shell backend is also the filesystem for every unrouted path, so handing over
"the shell" would hand over `/outputs` with it.

## `ShellPrompt` — what the agent is told about your shell

Kingfisher can say how a shell sees the session's files only of the shell it runs
itself: started in the session root and exporting it as `$KINGFISHER_SESSION_ROOT`,
so `/inputs/data.csv` is `"$KINGFISHER_SESSION_ROOT/inputs/data.csv"` there, with
`$TMPDIR` the scratchpad and `$KINGFISHER_SKILLS` the catalogue. Any
other shell is described neutrally — it may not see a file-tool path under that name
or any other, so check before relying on one — until it says what is true of it:

```python
from kingfisher.plugins import LocalSessions, ShellPrompt

SANDBOX = ShellPrompt(
    prompt="""## The shell

The shell (`execute`) runs in a sandbox holding this session at `/workspace`, so
`/{{inputs}}/<name>` is `/workspace/{{inputs}}/<name>` there.""",
    execute=(
        "- The shell holds this session at `/workspace`: `/{{inputs}}/data.csv` is "
        "`/workspace/{{inputs}}/data.csv`. Use the optional timeout to override the default."
    ),
)

backends = LocalSessions(runner=lambda session_dir: MyRunner(session_dir), shell_prompt=SANDBOX)
```

A shell of your own carries it instead — the object your backend runs `execute` on,
which is the composite's `default` where you return a `CompositeBackend` — and carries
`session_root` beside it where it exports `KINGFISHER_SESSION_ROOT`, as a `str`:

```python
class MySandbox(BaseSandbox):
    shell_prompt = SANDBOX
    session_root = "/workspace"
```

Things to know:

- **Three parts, because three readers see different ones.** `prompt` is the agent's
  section on the shell, in place of kingfisher's. `skills` goes in the skills index, so
  it is shown only to a graph holding skills, subagents included. `execute` replaces
  deepagents' "Use absolute paths…" line in the tool's description, which every graph
  holding the shell reads: a subagent is handed the system prompt's session section and
  none of its shell section. A graph not granted `execute` is told none of the three. Kingfisher's own are
  `src/kingfisher/plugins/sessions/prompts/shell_here.md`, `shell_here_skills.md` and
  `shell_here_execute.md`.
- **A part left `None` is said the neutral way**, claiming only what holds wherever a
  shell runs — for `execute`, deepagents' own line stays — and `""` says nothing there.
- **`{{inputs}}`, `{{outputs}}`, `{{memory}}`, `{{scratchpad}}`, `{{records}}` and
  `{{tool_results}}` are filled from `Config.layout`**, as kingfisher's own wording is, so renaming a
  folder cannot leave your sentence naming the old one. Any other `{{name}}` is refused
  when the `ShellPrompt` is made.
- **It is read off the shell, not off your `LocalSessions` subclass.** A subclass
  inherits everything the class has, so one that swapped in a sandbox would have
  inherited kingfisher's wording and its agents been told of a shell they do not have.
  A sandbox that says nothing is described neutrally.
- **Kingfisher's own shell describes itself**, so `shell_prompt=` without a runner is
  refused. Standing instructions for every agent go in `INSTRUCTIONS.md` beside the
  definitions, or `instructions=` on `Kingfisher`. Its wording can still be reworded from
  the definitions, in `prompts/sessions/` ([`formats.md`](formats.md) says how).
- **A sessions plugin's own wording can be reworded the way kingfisher's is.** Name each
  piece in `prompt_pieces()` on your `Sessions` subclass, as it ships, under a folder of
  your own (`{"mysandbox/shell": SHELL_TEXT}`), and build the text a turn is sent with
  `reworded(name, SHELL_TEXT)` from `kingfisher.plugins`, inside the turn: `open` is.
  kingfisher checks a replacement in `prompts/mysandbox/shell.md` against your text with
  the rest of the definitions, so a misspelt name or a dropped blank stops the deployment.
  A name kingfisher already uses is refused.
- **Where the shell has a session root, the agent is told the variable after your
  wording.** A sentence teaching `$KINGFISHER_SESSION_ROOT` follows your `prompt` and
  `execute` text, or the neutral wording where a part is `None`; for `execute` it takes
  the place of deepagents' line. A part set to `""` stays silent, and a part already
  naming `KINGFISHER_SESSION_ROOT` is left as you wrote it, so you can word it yourself.
  A command that fails on a file-tool path is answered with the path spelt from the
  variable, on such a shell only. A `session_root` that is not a `str` is refused,
  naming your shell's class.
- **Where your shell finds a session folder outside the folder it starts in, declare it
  for the checks too**, with `shell_paths` on the shell, from the folder's route to where
  the shell finds it:

  ```python
  class MySandbox(BaseSandbox):
      shell_prompt = SANDBOX
      shell_paths = {"/outputs/": "/mnt/my/outputs/app/"}
  ```

  `filesystem_consistency` and `shell_denied`, in `tests/checks/backend.py`, drive the
  shell at that path, and at the route without its leading slash for a folder you leave
  out. List every folder that is somewhere else, `/inputs/`, `/records/` and `/.harness/`
  included: `shell_denied` passes for one you leave out, having written where nothing is.
  The path goes to the shell inside double quotes, so it may start with a variable the
  shell sets. Only the checks read this: the agent is told by your `ShellPrompt`, and
  nothing compares the two, so build both from one value.
- **deepagents' list of this host's paths is kept only for a shell on this host.**
  deepagents adds a "Shell paths vs. virtual paths" section giving each routed folder's
  path here. It stays for kingfisher's own shell and for a runner whose `local` is
  true, and is removed for a runner that runs elsewhere and for a shell of your own,
  so your `ShellPrompt` is the only thing the agent is told about where files are. An
  agent or subagent not granted `execute` is never sent it.

## `RunEvents` — where kingfisher's logs go

Everything kingfisher logs, as one event at a time, while it happens: what a turn did —
its start and end, every model call with its token counts, every tool call — every
warning, and the line a `Kingfisher` writes once it is built, saying where it reads
from:

```python
from kingfisher.plugins import RunEvents

class ShipToCollector(RunEvents):
    def record(self, event):
        collector.send(dict(event))

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), run_events=ShipToCollector())
```

One sink hears all of it, and yours decides where it goes: Python's logging, loguru, a
collector, or nowhere.

Each event is a flat mapping, and four keys ride on every one: `event`, a stable name
for what happened; `level`, `"INFO"` or `"WARNING"`, the names Python's logging and
loguru share; `message`, what it says to a person; and `ts`. A name is stable: renaming
one is a change [`upgrading.md`](../upgrading.md) records.

**Run events** are at `INFO`, and their `message` is their name. `event` is `run_start`,
`run_end`, `model_call`, `tool_start`, `tool_end`, `tool_error` or `model_error`, and
`session_id`, `turn_id`, `turn_agent`, `model` and `endpoint` ride on every one — on
`model_call` and `model_error` the last two are the model that made the call, a
subagent's own where it runs one, and elsewhere the main agent's. `turn_agent` is the
agent the turn's request named, which in one session may differ from turn to turn. It is
`null` only on a graph you supplied with `graph=` where nothing is locked, which runs no
agent from the definitions. `model_call` carries `input_tokens`,
`output_tokens` and `cache_read`, which is what a bill is totalled from, and `cut_off`,
true for a reply that stopped at the model's output cap.

`run_end` carries `ok`, `answer_chars` and `stop_reason`, the reason
`RunResult.stop_reason` gives, or `null` for a turn that failed before it was known. It
is written once that reason is final, after the turn's saved state is read and any pause
settled, and before the memory writer and the cleanup. A failure on the way still
writes it, so every `run_start` has one.

Every model and tool event says where it came from, in the stream's words: `agent` is
the subagent that made it, `null` for the agent the caller asked, and `delegations` the
`task` calls it came from inside, outermost first, each by its call's id. So a call a
subagent `reviewer` makes in a turn of `planner` carries `agent: "reviewer"` and
`turn_agent: "planner"`, and `planner`'s own carry `agent: null` and the same
`turn_agent`. A subagent a
program starts with `task()` came from inside the `eval` call and the dispatch, as
`["e1", "ptc_task_…"]`. Two runs of one subagent at once share an `agent` and differ
in `delegations`. `tool_start`,
`tool_end` and `tool_error` carry `tool` and `call`, the call's id, so an end is matched
to its start by `call`; `model_call` carries `calls`, the id of each call its reply
makes, lined up with `tool_calls` and `""` where the provider gave none.

A `task` call whose subagent stopped for a decision has a `tool_start` and no end in
the turn that paused. The turn that resumes it writes a `tool_start` for it again, with
the same `call`, and then its end.

**Warnings** are at `WARNING`, and their `message` is a sentence for whoever reads the
log. One raised in a turn carries the turn's `session_id`, `turn_id` and `turn_agent`,
`agent` as a run event does — the subagent whose tool call raised it, `null` otherwise —
and `call`, the tool call's id, where the warning knows it. One raised outside any turn
carries none of them: they are left out, not `null`. Each warning's own fields follow,
and its sentence says them again:

| `event` | When | Its fields |
|---|---|---|
| `artifacts_incomplete` | listing a folder of artifacts at a turn's end failed or was cut short | `folder`, `reason` |
| `conversation_not_logged` | a turn ended on a conversation its turn log cannot rebuild, beyond the text of a message; the next turn is built on what the log rebuilds | `ended`, `rebuilt` |
| `earlier_turn_unfinished` | a turn took the session over from one that never finished, killed or past its claim; its agent was told to check before repeating what that turn did outside, and `RunResult.earlier_turn_unfinished` says so | none |
| `definitions_refused` | the definitions changed and the change failed its checks; the sentence keeps the error's message, since you wrote them | `error_type` |
| `host_path_failed` | a backend's `host_path` raised | `plugin`, `method`, `error_type`, `error_at` |
| `memory_store_failed` | a `MemoryStore` call raised | `plugin`, `method`, `error_type`, `error_at` |
| `pdf_attachments_empty` | your `PdfAttachments` handed over nothing | `tool`, `call` |
| `pdf_attachments_failed` | your `PdfAttachments` raised | `tool`, `call`, `error_type`, `error_at` |
| `result_not_filed` | a result leaving the conversation could not be saved | `result`, `path`, `reason` |
| `result_not_kept` | a result saved as it arrived -- too long to show whole, or of several text pieces -- could not be saved | `tool`, `call`, `result`, `path`, `reason` |
| `result_not_moved` | a rewind could not move a saved result into or out of `/.harness/off_path_results/`; the next turn or rewind tries again | `path`, `reason` |
| `run_events_failed` | a sink raised, below | `dropped`, `error_type`, `error_at` |
| `scratch_folder_left` | a scratch run's folder could not be removed | `path`, `reason` |
| `scratch_run_limit_failed` | your `ScratchRunLimit` raised | `kind`, `graph`, `error_type`, `error_at` |
| `scratch_run_limit_not_a_bool` | your `ScratchRunLimit` answered neither `True` nor `False` | `kind`, `graph`, `answered` |
| `structured_content_dropped` | structured data a tool returned could not be written as JSON, so none was kept; the call succeeded. Only an MCP tool's or a pair's marked `metadata={"kingfisher_data": True}` can be dropped: a `ToolResult` refuses such data on the tool's first run, and an unmarked pair's artifact is never read as data. `call` is `None` for a call inside a program or a compiled subagent | `tool`, `call` |
| `structured_content_not_kept` | structured data a tool returned could not be saved beside its result: a `ToolResult`'s, an MCP tool's or a marked pair's, never an unmarked pair's artifact | `tool`, `call`, `result`, `path`, `reason` |
| `turn_file_not_copied` | a file a turn left could not be copied; `files.jsonl` says which and why | `folder` |
| `turn_files_not_kept` | no file a turn left was copied, a listing having come back cut short | none |
| `turn_files_unmarked` | the listing gave no checksum, size or time for files a turn left, so none could be told unchanged; once a turn | `folders` |
| `turn_not_ended` | a turn whose caller had left raised as it ended, once its calls on threads had | `error_type`, `error_at` |
| `turn_outlived_claim` | a turn ended after a newer turn had taken its session over, and kept nothing from there; its caller's `RunResult.keep_failure` says so | `calls` |
| `unused_results_failed` | your `UnusedResults` raised | `error_type`, `error_at`, `left`, `files` |

`plugin` is the class that raised and `method` what it was asked; `reason` is a fixed
phrase or deepagents' code for a refusal, such as `permission_denied`.

**The origins line** is `origins`, at `INFO`, written once as a `Kingfisher` is built,
with no ids. Its `message` is `reading from: workspace=… definitions=…` and every place
it reads from beside them.

**Events carry sizes and error types, never content** — not what the caller asked,
what a tool was handed or answered, or what a model wrote. `run_start` carries
`task_chars`, the task's length, and `decisions`, how many a resume answers, `null` for
a request. `tool_start` carries `input_chars`, the length of the call's arguments, and
`tool_end` `output_chars`, the length of the answer's text as the model reads it,
attachments left out, or `null` for an answer holding no message for the call.
`tool_error` and `model_error` carry `error_type`, the exception's class, and
`error_at`, where it was raised, as `folder/file.py:LINE in function`, or `null`; on
`model_error`, `status_code` is the provider's HTTP status where the error carries one.
An error's message is left out because it quotes what it was handed: a tool given a
bad argument raises a `ValidationError` holding the argument the model sent.
Kingfisher's own warnings keep the same rule, so a plugin of yours that raises is
logged by its type and where; log its message in the plugin if you want it.

**Wire nothing and they go to Python's logging**, through three loggers: run events to
`kingfisher.run` at `INFO`, one JSON line each; warnings to `kingfisher.warnings` at
`WARNING`, as their sentence; and the origins line to `kingfisher.origins` at `INFO`.
Every record carries the whole event as one attribute, `record.kingfisher`, for a
handler that ships structured logs — `record.kingfisher["session_id"]`, so nothing
kingfisher adds lands on a name your own records use. With logging configured by
nobody, Python's last resort prints warnings to stderr and drops the rest, so a
deployment that set up nothing still hears that a plugin of its failed.

**The command prints them itself.** While it runs, the `kingfisher` command has a handler
of its own on the `kingfisher` logger, and each line it prints on stderr is led by the ids
its event carries: the session, the turn, and the subagent where there is one.

```
[s1 t3 researcher] the PDF attachments plugin raised ValueError at mine/pdf.py:40 in replacement on read_file's result; kingfisher's verdict stands
```

A line with none, such as the origins line, has no prefix. `run` and `decide` take
`--log-level`: `warning`, the default, shows the warnings; `info` adds each run event, as
its name and then its fields as `key=value`, such as `[s1 t3] run_end model=m1
endpoint=gateway ok=true answer_chars=412 stop_reason=end_turn`; `off` shows none. It sets
kingfisher's loggers alone, never LangChain's or httpx's. It does not reach a warning
Python's `warnings` raises while the command sets up, such as a `KingfisherWarning`, which
is one `warning:` line whatever the level. Nor does it reach the record: `run` and
`decide` keep no run events unless given `--log FILE`, which appends one JSON line per
event, warnings and the origins line included, whatever `--log-level` shows.

**Switching them off is the sink's call.** The library has no level setting of its own:
one applied before every sink would drop `model_call`, which a bill is totalled from.
`--log-level` is the command's, for the terminal it owns.
On the default sink Python's levels decide —
`logging.getLogger("kingfisher").setLevel(logging.ERROR)` silences all three loggers,
and setting `kingfisher.run` or `kingfisher.warnings` alone touches only that one. Not
`logging.getLogger("kingfisher").disabled = True`: that stops records logged on
`kingfisher` itself and none of its children's, and every record kingfisher writes is
a child's.

**On loguru**, pass `LoguruRunEvents`, which `pip install 'kingfisher[loguru]'` brings:

```python
from kingfisher.plugins import LoguruRunEvents

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), run_events=LoguruRunEvents())
```

Each event is a loguru record at its `level`, saying its `message`, with the whole event
as one field, `record["extra"]["kingfisher"]`. `logger.disable("kingfisher")` silences
them, as it would any library's. That is the reason to pass this rather than write your
own: loguru names a record after the module that logged it, so a sink of yours calling
loguru is named after your app, and `disable("kingfisher")` misses it without a word.
`LoguruRunEvents` logs from kingfisher's module, so a sink of yours that wraps it, to
send each event somewhere else as well, keeps the switch working.

LangChain and httpx still log through Python's logging, so keep loguru's standard
bridge, the `InterceptHandler` its documentation gives, for their records.

**A warning of your own goes to the same sink.** A plugin of yours that has something
to say about a turn says it with `warn`, and the deployment hears it beside
kingfisher's own, carrying the turn's ids:

```python
from kingfisher.plugins import MemoryStore, warn

class RedisMemory(MemoryStore):
    def load(self, key):
        try:
            return self._primary.load(key)
        except redis.TimeoutError:
            warn(
                "redis_memory_on_replica",
                f"the memory store timed out after {self.timeout}s; read from the replica",
                timeout_s=self.timeout,
            )
            return self._replica.load(key)
```

`warn(event, message, **fields)` hands the turn's sink a warning, at `WARNING`, with the
ids a turn stamps on its own; outside a turn it goes to `kingfisher.warnings`. Lead its
name with your plugin's, so no warning kingfisher adds can take it, and hold it to the
same rule: nothing in the sentence or a field that a caller, a tool or a model said. A
field cannot replace `event`, `level`, `message`, `ts` or the turn's ids, and a sink
that fails on it is reported as on any event, below.

**Not session state.** They used to be a file in the session's `.harness`, deleted
with it. They outlive the session now, because a log is most wanted for the turn
that went wrong, and keeping them is your retention policy rather than
kingfisher's. `session_id` and `turn_id` are how one session's are found again.

**A sink that raises does not fail the turn.** Its failure goes to Python's logging,
never back to the sink, where it would fail again: `run_events_failed` on
`kingfisher.warnings`, naming the event it `dropped`, and the turn goes on. So a sink
that is failing is heard from only there — on stderr, where nothing is configured.
It is called once per event, and not always from the thread running the turn: tool
calls a model makes together run at once, on an executor's threads, and on the
async path langchain hands each event to a worker thread. So the events of tool
calls made together can interleave, though each call's start comes before its end,
and a sink that keeps state between events wants a lock.

## `UnusedResults` — what becomes of a recorded result nothing names

A result kingfisher records — not a file tool's, nor the checklist's — is filed under
`/records/tool_results/` once it leaves the conversation, or as it arrives where it is
too long to show whole, and the session's ledger names its file. Structured data a tool
returned beside it is saved there as it arrives, as `<id>-<tool>.structured.json`, and
the same row names it; on an `eval` or `task` row it holds `{"calls": [...]}`, the data
of the calls its program or compiled subagent made, an object like every data file. Two things leave a
file there that no row names: a turn that died before it wrote its ledger, and a result
older than `KINGFISHER_KEEP_RESULTS_ROUNDS` keeps, once its row is expired. Kingfisher's
own plugin removes them; yours decides instead — keep them in an archive, count them,
hold them for an audit:

```python
from kingfisher.plugins import UnusedFiles, UnusedResults

class ArchiveUnusedResults(UnusedResults):
    def __init__(self, archive):
        self.archive = archive

    def settle(self, found: UnusedFiles) -> None:
        for one in found:
            self.archive.put(found.session_id, one.path, one.read())
            one.remove()

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), unused_results=ArchiveUnusedResults(archive))
```

The command does not take it. Left out, it is
`DeleteUnusedResults`, which removes every file it is handed.

`settle` is asked at the end of a turn, once the ledger and the conversation are
written, and only when there is something to hand over: a turn that leaves no unused
file does not call it. What it is handed is an `UnusedFiles`, which has the
`session_id` they are in and iterates as one `UnusedFile` per file, each with `path`
(where it is in the session, as the backend names it), `size` (in bytes as the backend listed it, or
`None` where the listing did not say), `read()` and `remove()`. That is all of it.
There is no way through it to any other file in the session: a path not among those
handed over is refused, and the session's backend is not on offer.

Every file handed over has already been judged safe to drop: no row names it, and its
name starts with a result's id, as the recorder names it, so a file the agent's shell
wrote into the folder under a name of its own is never among them. Nothing outside that
folder is ever handed over but `/.harness/off_path_results/`, where a rewind keeps the
results of the turns it left behind, and a result there expires as one on the path does.

Things to know:

- **A file you keep is handed over again every turn**, since nothing names it and
  nothing remembers that you kept it. It counts toward `KINGFISHER_SESSION_MAX_BYTES`
  for as long as it is there.
- **The same file can come twice.** A `settle` that failed part way is handed what it
  left next turn, so archiving one again has to be harmless.
- **A file may already be gone.** `remove()` of one is not an error; `read()` of one
  raises `FileNotFoundError`. `remove()` asks the backend and does not check its
  answer: a file it would not remove is handed over by the next turn.
- **It runs while the session is claimed**, so no other turn in it starts until
  `settle` returns. Be quick: put slow work, such as an upload, on a queue of your
  own, having read what it needs, and return. It is a plain method: on the async path
  it is called on kingfisher's thread pool, off the event loop.
- **An exception is logged and the turn still finishes**, with its answer. The warning
  names the session and how many files were left, and they are handed over again next
  turn.
- **A path is unique within a session, not across them.** Key what you keep by
  `found.session_id` as well, as the example does.
- **Deleting a whole session does not go through it.** `Session.delete`, `reap` and
  `delete_session=True` remove everything through the sessions plugin's `delete`, so a
  deployment that archives results archives a session it is about to delete there.

## `TurnInstructions` — text for one turn

`INSTRUCTIONS.md`, or `instructions=`, is said to every session alike, inside the part
of the system prompt Anthropic caches. Text that differs from one turn or session to the
next — today's date, who the user is, which case this conversation is about — goes here
instead, and is sent after that part, so every session still shares its cache:

```python
from zoneinfo import ZoneInfo

from kingfisher.plugins import TurnInstructions


class DeskInstructions(TurnInstructions):
    def text(self, cfg, session_id: str, caller) -> str:
        here = caller.started.astimezone(ZoneInfo(caller.context.get("tz", "UTC")))
        return f"Today is {here:%A %-d %B %Y}. You are working with {caller.context['name']}."

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), turn_instructions=DeskInstructions())
```

The command does not take it: `kingfisher run --tell TEXT`, and `decide --tell TEXT`
for a resumed turn, send TEXT the same way. Left out, no turn is told anything of
its own.

Things to know:

- **`caller` is the turn's `Caller`**, the one tools read on `runtime.context.caller`:
  the request's `context`, the caller's source ids and datazone, and `started`, when the
  turn started in UTC ([`tools.md`](tools.md#who-the-turn-is-for)).
- **Every graph the turn builds is sent the same text**: the agent, each subagent it
  declares and their helpers, and every `general-purpose`. A compiled subagent is not sent it,
  as it is not sent `INSTRUCTIONS.md`: its `build` writes its prompt. No definition says
  anything about it, so a definition works the same whatever the deployment's hook says.
- **Write any caution into the text yourself.** Kingfisher adds nothing to it. The
  memory guidelines already tell the model never to store details identifying the user.
- **It is asked once per turn**, as a plain method: on the async path it is called on
  kingfisher's thread pool, off the event loop. Nothing it says is stored.
- **Where it goes**: after the agent's own prompt and every section kingfisher and
  deepagents add to it, and before the memory block. It takes no cache breakpoint of
  its own: with memory on, Anthropic's four are already spent on the tools, the static
  prompt, the memory block and the conversation. So text that changes between one turn
  and the next costs the memory block and the conversation their cache, and nothing
  before them.
- **An empty string sends what a deployment without the plugin sends.**
- **Every model is sent it.** It goes where Anthropic's prompt caching does, and is
  sent to a model that caching does nothing for all the same. A helper, which deepagents
  gives no prompt caching, is sent it with no breakpoint, as it had none.
- **It is sent from deepagents' `AnthropicPromptCachingMiddleware` slot**, so a
  deployment that replaces that middleware and also wires this plugin is refused when
  the agent is built — the replacement would take the slot, and the text would never
  be sent. A replacement written to add text after the cached part is what this plugin
  is for: drop it. The command wires the plugin with `--tell` or without, so `run`,
  `decide` and `prompt` refuse the replacement even where a `Kingfisher` built without
  `turn_instructions=` takes it.

## `PdfAttachments` — what the model is handed in place of a PDF

Kingfisher judges a PDF a tool returns by its size: past what the turn holds, the model
is handed a line saying so instead ([`tools.md`](tools.md#what-a-tool-returns) has the
limits). Yours is asked about every PDF once kingfisher has judged it, and may hand over
something else in its place: a page limit, a summary, a refusal for a kind of document.
A page limit, counted with pypdf:

```python
import io

from pypdf import PdfReader

from kingfisher.plugins import PdfAttachments, ReturnedPdf

class AtMostTwentyPages(PdfAttachments):
    def replacement(self, pdf: ReturnedPdf) -> str | None:
        data = pdf.read()
        # Kingfisher's own line for one it refused, and nothing to count for a reference.
        if pdf.verdict != "passes" or data is None:
            return None
        pages = len(PdfReader(io.BytesIO(data)).pages)
        if pages <= 20:
            return None
        where = pdf.path or f"{pdf.tool}'s result"
        return f"{where} is a {pages}-page PDF. Work from its text, a range of pages at a time."

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), pdf_attachments=AtMostTwentyPages())
```

The command does not take it. Left out, every PDF is judged by its size
alone. pypdf is yours to install: this repository's `agent` group has it for the shipped
PDF tools, and the package does not depend on it.

`replacement` is handed a `ReturnedPdf`: kingfisher's `verdict` — `"passes"`,
`"too_large"` for one larger than a turn holds on its own, `"turn_full"` for one that
fits alone but not beside the PDFs already open — with the PDF's `size` in bytes, the
bytes the turn already `held`, the `allowance` one turn of that graph holds, the `tool`
and `call_id` whose result carries it, the `path` `read_file` read it from (`None` from
any other tool), and `read()` for the PDF itself (`None` for one the provider fetches by
reference). It returns `None` to leave the verdict as it is, or what to hand over
instead: a string, or content blocks, as a tool may return.

Things to know:

- **It is asked of every PDF**, from `read_file` and offered tools alike, inside a
  `Command` too, on the agent, every subagent a definition declares, and every
  `general-purpose`. Not on a compiled subagent, which deepagents runs as it was built.
- **What it returns is judged again**, by the same limits, and it is never asked about
  its own answer: a PDF handed back past what the turn holds is still refused. What it
  hands over counts toward the turn as what it is, so text in place of a PDF leaves room
  for the next one.
- **Anything it hands over counts as the call succeeding.** The result is recorded, and
  gets an id, as any other; a call whose only answer is kingfisher's own line is a failed
  call, with no row.
- **Nothing is not a replacement.** `""`, no blocks, or blank text alone is logged and
  read as `None`, so kingfisher's verdict stands: handed over, it reached the model as an
  empty failed result with no word why. To withhold a PDF, hand over text saying so.
- **The calls of one graph are asked one at a time**, since each PDF is judged beside
  what the one before became. Be quick. It is a plain method: on the async path it is
  called on kingfisher's thread pool, off the event loop.
- **An exception is logged and the verdict stands**, so a failing plugin costs neither
  the limit nor a PDF that passes.
- **It runs in the kingfisher process**, on whatever a tool returned. Parse with a
  library you would trust with a file a stranger sent.

## `SubagentMiddlewares` — what a portable subagent runs

A [portable subagent](formats.md#a-subagent-that-travels--a-subagents-entry-with-no-build)
may not name middleware: the names are this deployment's, and a definition written to
travel has never seen them. Left out, each one runs the agent's own, the names the
agent's file wrote, in its order, with the settings it wrote for each. Yours decides
otherwise, for one subagent or every one. Turning it off:

```python
from collections.abc import Sequence

from kingfisher.plugins import SubagentMiddlewares

class NoneOfTheAgents(SubagentMiddlewares):
    def names(self, subagent: str, agent: str, middlewares: tuple[str, ...]) -> Sequence[str]:
        return ()

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), subagent_middlewares=NoneOfTheAgents())
```

The command does not take it. `names` is told the subagent's name,
the agent's, and the agent's middleware, and returns which of them the subagent runs.
Kingfisher's own, `AgentsMiddlewares`, returns `middlewares`.

Things to know:

- **Only a portable subagent is asked about.** A subagent document, a YAML file,
  writes its own `middlewares:` line, and a compiled one is given no middleware at all;
  neither changes. A `SUBAGENTS` entry with no `build` is portable wherever it is
  written, your definitions folder included.
- **It is told the agent's names at any depth.** A portable helper another subagent
  consults is told the main agent's, not its summoner's: the agent's line is the ceiling
  everything beneath it is held to, and a compiled summoner has no line.
- **A name outside `middlewares` is refused** when the agent is built, as one a
  definition names past its ceiling is, and the error says your `SubagentMiddlewares`
  chose it. It is not dropped: a subagent running without the audit hook you meant it
  to have is the failure the refusal exists for.
- **The settings are the agent's, the model is the subagent's.** Each name is built
  with what the agent's file wrote for it; a middleware that `wants` a model is handed
  the one the subagent runs.
- **It is asked once for each portable subagent built**, a helper included, when the
  agent is built: once a turn. With no agent resolved there is nothing to inherit, and
  it is not asked.

## `ScratchRunLimit` — which graphs' tools may run commands

An offered tool is handed
[`runtime.context.run`](tools.md#a-tool-that-runs-a-command) where the agent or subagent
calling it holds `execute`, ungated -- for a compiled subagent, where whoever handed it
the work does. Yours may refuse it to some of those graphs: a subagent whose tools should
never start a process, say, though it may use the shell itself.

```python
from typing import Literal

from kingfisher.plugins import ScratchRunLimit

class NoRunsForResearch(ScratchRunLimit):
    def allows(
        self, name: str, kind: Literal["agent", "subagent", "general-purpose", "compiled"]
    ) -> bool:
        return name != "researcher"

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), scratch_run_limit=NoRunsForResearch())
```

The command does not take it. Left out, it is `NoScratchRunLimit`,
which allows every graph kingfisher would hand a run.

`allows` is told the graph's `name` and its `kind`: `"agent"` with the agent's name,
empty for a request naming none; `"subagent"` with the name a definition gives it;
`"general-purpose"`, by that name, for each `general-purpose`: the agent's, handed the
agent's tools, and the one beside every subagent holding `task`, handed that subagent's;
or `"compiled"` with the name of a subagent whose definition built its graph, which runs
none of kingfisher's middleware. One answer for the name answers for all of them.

Things to know:

- **It can only take away.** A run is bound where kingfisher allows it *and* yours does.
  Answering `True` for a graph refused `execute` hands it nothing: a request refused the
  shell stays refused through its tools.
- **Kingfisher's own refusals stand whatever it answers.** A gated `execute` refuses,
  and `run_in_scratch` refuses what it refuses.
- **A call from `eval`'s code is the agent's**, so your answer about the agent is the
  one it runs under. A compiled subagent's tools run under your answer about it *and*
  your answer about the graph that handed it the work.
- **It is asked once per graph built**, when the agent is built for a turn, and only of
  a graph holding offered tools or handing work to a compiled subagent.
- **An exception it raises refuses that graph's runs, not the turn.** It is logged as a
  warning, once per graph built, and each run a tool on that graph asks for comes back
  with an `error` naming it -- `refused: this deployment's ScratchRunLimit raised
  KeyError: 'researcher'`. The other graphs keep what they would have had. An error is
  never taken as allowing a run.
- **Only `True` allows, and `allows` is not `async`.** It is called as the graph is built,
  not awaited, so an `async def allows` answers a coroutine. That, or any other answer but
  `True` or `False` -- `1`, `None` -- refuses the graph's runs the way a raise does, logged
  and named: `refused: this deployment's ScratchRunLimit answered coroutine, not True or
  False`. Look a policy up before the service is built, not inside `allows`.

## `MemoryStore` — a user's memory across their sessions

With memory on, each session keeps its own `/memory/AGENTS.md`, and it goes when the
session does. A store makes it the user's: the session's file becomes a working copy of
their memory, reloaded at each turn's start, so what one conversation learnt reaches the
next on its next turn.

```python
from kingfisher import MemoryChanges, MemoryEntry
from kingfisher.plugins import MemoryStore


class MemoryTable(MemoryStore):
    def __init__(self, db):
        self.db = db

    def key(self, caller) -> str | None:
        return caller.context.get("user_id")

    def load(self, key: str) -> tuple[MemoryEntry, ...]:
        return tuple(MemoryEntry(one, text) for one, text in self.db.rows(key))

    def apply(self, key: str, changes: MemoryChanges) -> tuple[MemoryEntry, ...]:
        with self.db.transaction():
            for one in changes.removed:
                self.db.delete(key, one.id)
            for one in changes.changed:
                self.db.update(key, one.id, one.text)
            for one in changes.added:
                self.db.insert(key, one.id, one.text)  # a new id where this one is or was taken
        return self.load(key)

kingfisher = Kingfisher(cfg, sessions=LocalSessions(), memory_store=MemoryTable(db))
```

The command does not take it, and keeps session memory. Left out, memory lasts as long
as its session. `assets/plugins/memory_store.py` is a store on files, keyed on
`context["user_id"]`.

`key` is asked with the turn's `Caller`, the one `TurnInstructions` is handed, and
answers whose memory this is. kingfisher reads no part of it and hands it back to
`load` and `apply` as it was given. Key on who the user is, never on their source ids:
those say what a caller may reach, and two people holding one grant would share a memory.

Things to know:

- **Each turn writes the user's entries into the session's file** before the agent reads
  it, as `- [m3] text` lines under a heading. Anything else in the file goes: the file is a
  copy, and the store is the memory.
- **A turn's end hands over only what changed** -- `added`, `changed` and `removed`, by
  id, against what the turn started from -- and only when something did. Another session
  of the same user may have saved since, so merge by id: two sessions adding different
  entries both keep theirs, and two editing one entry end with the later edit. An added
  entry whose id is taken, or was once, needs a new one, `m` and a number, or the next
  turn renumbers it: an id handed out again takes an edit another session's older copy
  makes to the entry it used to name. Whatever `apply` answers is written back into the
  session's file. The turn's own report names the id the session gave an entry, so one
  the store renumbered shows under its new id from the next turn on.
- **Asked only where memory is on** for the turn: `KINGFISHER_MEMORY_ENABLED` set and the
  agent not declining with `memory: false`. Otherwise no method is called. A graph the
  deployment built itself is never numbered, and never asked about either.
- **`None` from `key` keeps the session's memory** for that turn, and the turn says so
  with a `memory_unkeyed` event. A request without a user still runs.
- **An exception never fails the turn.** It is logged by its type and where it was
  raised, and reported to the caller as `memory_store_failed`, naming the method and the
  error with its message. From `key`, the turn keeps the session's memory. From `load`,
  it reads the session's copy, which is what the last turn left, and still hands its
  changes over at the end. From `apply`, the changes stay in the session's copy only
  until its next turn reloads the user's memory.
- **The agent is told whose memory it is.** With a key, the memory block says the memory
  carries into this user's later conversations; without one, that it lasts for later
  turns of this one. `sent` builds without asking the store, so it shows the second.
- **Plain methods, asked while the session is claimed**: on the async path each is called
  on kingfisher's thread pool, off the event loop. Two sessions of one user run their
  turns at once, so `apply` must be safe beside another `apply` for the same key.
- **Forget in the store.** `Session.forget` edits the session's copy, which the next
  keyed turn replaces with what `load` answers, so the entry comes back. Remove it with
  `apply(key, MemoryChanges(removed=(entry,)))` on the store you wired, and every session
  of that user goes without it from its next turn. `Session.memory()` reads the copy too;
  the user's list is `load(key)`.
- **Deleting a session leaves the user's memory alone.**

## The rest

**The conversation is not for replacing either.** Kingfisher keeps it in the session,
as the turn log each turn's conversation is rebuilt from, and runs every turn on a store
of its own that holds nothing once the turn ends; a turn that stops for approval is
written into the session and read back by the answer. There is no `threads=` to pass a langgraph saver
of your own: one that remembered earlier turns showed the model each of them twice.

Definitions are not covered here, because how they are read is not for replacing:
kingfisher reads each kind from a directory. Definitions kept somewhere else are staged
into one first, and `KINGFISHER_DEFINITIONS_DIR` in [configuration](configuration.md)
says which.

## `sessions` — the filesystem the agent runs against

Not optional. Every `Kingfisher` names them:

```python
from kingfisher import Kingfisher
from kingfisher.plugins import LocalSessions

kingfisher = Kingfisher(cfg, sessions=LocalSessions())
```

Most deployments write exactly that and read no further. `LocalSessions` opens the
backend kingfisher used to build for you without asking, unchanged — naming it
costs you nothing and buys the rest of this section a reader.

**Why it is the one thing on this page you cannot leave out.** The backend is the
sandbox. It wraps every shell command in `sandbox-exec` or Landlock. It refuses a
host path handed to a file tool. Its route table is what makes `/inputs` read-only
legal at all — deepagents refuses read-only rules outright on a backend that
executes unless every rule sits under a route. And it is the filesystem for every
unrouted path, which is why the model can be told, in a table it reads every turn,
that *nothing in the workspace is out of the shell's reach*.

None of which makes the old silence unsafe: the default was always the strict
option and still is, and requiring the parameter makes no deployment safer on its
own. What it does is make sure nobody wires kingfisher without finding out there
is a boundary here at all.

**What it is: a `Sessions`.** One object whose `open` is called per turn
with the id of the session it is for, and returns that session's backend — and which
answers the questions
only something that sees every session can: `sessions(cfg)` lists them with when
each was last used, `mark_used`, `size` and `delete` do what they say. `reap`,
`kingfisher sessions` and the session quota are answered by it. `where(cfg)` names the
folder they are kept in on this host, which the origins line reports; `Sessions`
answers `None`, read as `<supplied>`, so override it only where they are on this host. `LocalSessions`
keeps each session as a directory under `<workspace>/sessions`, named for its id, and
refuses with `UnknownSessionError` an id that cannot name one there — empty, starting
with `.`, or holding `/` or NUL. Which session a turn runs in is the request's to say:
any id names a session, the first turn naming one starts it, and a request naming
none runs in `default`. So `open` is handed ids nobody has used before, and makes
them; your own sessions are too. That is why a service must derive the ids
it sends itself and never forward a user's: an id is no longer something kingfisher
handed out, and naming one is reaching it. The access policy decides which agent a
caller may run there, never whose session it is.

**Try a mount before replacing it.** Sessions that must outlive the machine, or
never touch its disk, get durable or memory-backed storage mounted at
`<workspace>/sessions`, and cost you none of the four jobs above.

A symlink on `<workspace>/sessions` is the same move, lighter, and the macOS profile
follows it: its rules are built from the real path that link resolves to, so a session
on another volume is writable and its `/inputs` and `/.harness` are still refused. One
link deep is as far as that reaches. A *single* session that is itself a link lands
where the profile names nothing -- it is one static text per workspace, written before
any session exists -- and that session is then unusable, every command in it failing at
`cd` with a message about the shell. `kingfisher doctor` names one when it sees it, and
the Linux fences are unaffected either way, being built from the session directory
itself.

**Replace it when your callers may not share storage.** That is the case a mount
does not cover, and the reason this seam is open. A mount is established once,
outside the process, before any session exists — so a session created at runtime
cannot be given one of its own, and every session ends up on one mount separated
by a path prefix and nothing else. A deployment that forbids one caller's session
from reaching another's needs the separation in the wiring instead.

**Build on the default rather than from nothing.** Subclass `LocalSessions`,
override `open`, and change the one thing you came to change. Host-path
refusal, the route table, the confinement and the housekeeping all survive without
your thinking about them:

```python
from kingfisher.plugins import LocalSessions

class MySessions(LocalSessions):
    def open(self, cfg, session_id, /, *, catalogue=None):
        mine = super().open(cfg, session_id, catalogue=catalogue)
        return MyScoped(default=MySandbox(session=session_id), routes=mine.routes)

kingfisher = Kingfisher(cfg, sessions=MySessions())
```

Where `MyScoped` is a `CompositeBackend` of your own, hand it
`artifacts_root=mine.artifacts_root` beside the routes, or deepagents writes its
own files at the session root — see *deepagents' own files* below.

`backend_at(cfg, directory)` is the same thing for a directory of your choosing.
A plain function is refused with a `TypeError` that says to do this: it can build a
backend, and cannot say which sessions there are.

**The async path asks for each method's `a`-prefixed twin.** `Kingfisher.asession`
and `asessions` list sessions with `asessions`, and open one with `aopen` where a
caller is named; a `Session`'s `apending`, `aartifact` and `afiles` open it with
`aopen`, `asize` asks `asize`, and `adelete` deletes it with `adelete`; and a turn on
`astream` also records the session used with `amark_used` and checks its quota with
`asize`.
`Sessions` carries all five, running the sync method on kingfisher's thread
pool, so yours has them already, as `LocalSessions` does.
Override one where it is a round trip you can await: the async path then holds no
thread while it waits. The backend `open` returns is read through its own async methods,
`adownload_files` and the rest, which deepagents' `BackendProtocol` already has.

Starting from nothing instead is allowed and is yours to get right — which is a
thing to do deliberately, not to discover. Two of the six contract checks below
run on every backend kingfisher resolves and will tell you about the two failures
that otherwise report nothing.

**Take `catalogue` even if you ignore it.** It is what lets a session see the skills
your bundles ship, and an `open` that quietly drops it gets a backend that is
perfectly well-formed and sees none of them. It is a `Definitions`, from
`kingfisher.plugins`, and `catalogue.skill_mounts()` lists where your backend has to
serve its skills: each a `route` under `/skills/` and the `directory` behind it, one for
each subagent's bundle and each mount. `catalogue.skill_sources()` adds the catalogue's
own folders, as every place the agent is given a skills index, each a `route`, a
`folder` and the `source` in it deepagents lists, and `list_skills(backend,
path)` lists one the way deepagents will: listing each through your backend and through
the folder itself shows whether you serve what kingfisher read. Nothing at runtime can see that mistake,
which is why `Sessions` is a typed interface rather than a line of prose —
write the signature out and your type checker catches it.

**What `open` returns is one session's, and only one.** A backend shared between
sessions is one filesystem for every caller — usually the thing you are replacing
the backend to avoid. Passing a backend itself is a `TypeError`, and
`two_sessions_are_kept_apart` in `tests/checks/sessions.py` catches the subtler version: every
id handed the same storage.

**The turn lock is on the sessions.** They have `claim(cfg, session_id, /, *,
stale_after, now=None)` and `release(cfg, session_id, token, /)`: a claim that fails
while another is live, which a `write` cannot be, because a `write` overwrites and two
turns would both take it. One lock per session, not one for the object: a turn in one
session must not refuse a turn in another. `claim` answers a token naming its taker, or
`None` when a live turn holds the session, and `release` gives back only the claim that
token took: a turn that outlived `stale_after` has had its claim taken over, and its
release must leave the new one. A claim older than `stale_after` is taken over by one
caller however many judged it stale at once. `claimed_by(cfg, session_id, token, /)`
answers whether that token's claim still holds the session, false once it was taken over
or given back: a turn asks it before its ending writes, and one that outlived its claim
writes nothing, where it would land behind the turn that took the session and erase its
conversation. `took_over(cfg, session_id, token, /)` answers whether that token's claim
replaced a stale one: a turn asks it once it has claimed the session, since a killed
turn leaves nothing else behind, and tells its agent to check before repeating what that
turn may have done outside. `LocalSessions` does it with `mkdir` under the session's
`.harness`, the token in a file inside, and a takeover that renames the stale claim
aside under a name only it has, so a second taker's rename fails, and a note in the
claim that took over. Subclass `Sessions` and `aclaim`, `arelease`, `aclaimed_by` and
`atook_over` run them on kingfisher's pool; override them where your lock is a round
trip you can await. A delete is under the claim too: `Session.delete`,
`delete_session=True` and `reap` claim the session, `delete` it and then `release`, so a
`release` naming a session `delete` has just removed must return quietly. A forced delete
claims with `stale_after=0`, so a claim of any age must then be taken over. Two turns in
one session share a conversation and the last write wins, so this is what refuses the
second. The backend `open` returns carries none of
this.

**A pre-built graph names its sessions too.** `Kingfisher(cfg, graph=...)`
runs its agent on the backend the graph was compiled with, but kingfisher still
places a request's inputs, collects what a turn left and takes the turn lock through
the sessions you pass — so a graph is refused without them, and one built on
kingfisher's own passes `sessions=LocalSessions()`. Pass the ones that reach the
sessions your graph's backend keeps: nothing can check that from outside a compiled
graph. Whatever saver it was compiled with, each turn runs a copy of it on kingfisher's
own, empty one: the conversation comes from the turn log, as it does for every agent. `run()` and `stream()` take `sessions=` too, and refuse to run without it,
with a graph or without.

**What you return is also what an offered tool is handed.** A tool that asks for
it reaches this backend's file methods directly — behind the turn's permissions,
and without `execute`; [`tools.md`](tools.md#or-the-tool-is-handed-the-sessions-filesystem)
is the tool's side of it. So every file method of `BackendProtocol` may be called
on yours, `delete` and the two batch ones included, whichever of them the
built-in tools happen to use. A pre-built graph is the exception: kingfisher
drives it with no context, and such a tool finds `runtime.context` is `None`.

**Kingfisher reaches the session through it too.** A request's `inputs` are placed
with `upload_files` under `/inputs/`, which each turn that asks something then lists
with `glob`, what a turn left is listed with `glob` under
`/outputs/` and `/memory/`, and `Session.artifact` fetches one with
`download_files`. `Session.memory` reads the memory file with `download_files`, and
`Session.forget` writes it back with `upload_files`, holding the session's claim, and lists `/.harness/files/` with `ls`, removing with `delete` the folder of any turn no line of the session's file history names. Each tool result a turn records is saved with `upload_files` under
`/records/tool_results/`, outside the file tools' permissions, which deny `/records/`
to them, though your backend's own refusals still apply; at
the end of the turn that folder is listed with `ls`, and a result file no row of the
ledger names is handed to
[`UnusedResults`](#unusedresults--what-becomes-of-a-recorded-result-nothing-names), whose
default removes it with `delete`. So all of those
work on a backend that keeps the session somewhere other than the directory it was
handed. `/inputs` has to take that upload
while refusing the agent's own writes: `LocalSessions` routes it to
`InputsBackend`, which lifts the permission bits for kingfisher's upload alone, and
a backend of yours meets the same promise its own way.

**What your listing says of a file is how a replaced input is noticed.** The agent is
told which files in `/inputs` were added, replaced or removed since its last turn,
however they got there -- a request, `files()`, or your own code writing the storage
directly -- because each turn keeps what that listing found under `/.harness`. A file
is told apart from its last version by a `checksum` your `glob` adds to its entry, any
text that changes whenever the contents do, such as an object store's ETag; failing
that, by `size` and `modified_at`, which deepagents' own backends give. With neither, a
replaced file goes unnoticed, though an added or removed one does not; a deepagents
sandbox gets a checksum from `GlobWithChecksums`, described after `copy` below. Nothing
is downloaded to compare: a backend hands a file back only whole, every turn.

**Those are the default names.** A `Config` may rename a session's folders, and what
yours has to serve is what the `Config` it is handed says: `cfg.layout`, a `Layout`
from `kingfisher.plugins`, with each folder's name and a route for each --
`inputs_route`, `outputs_route`, `scratch_route`, `records_route`, `skills_route`,
`harness_route` and the rest. `records`, the folder kingfisher keeps what happened in
and the agent may only read, holds the saved results as `tool_results`, so
`/records/tool_results/` by default; renaming the scratchpad no longer moves them. `DEFAULT_LAYOUT` is the one a `Config` has unless told. Two folders of the
workspace are on the `Config` too: `cfg.sessions_root`, where kingfisher's own sessions
are kept and against which the origins line tells them from yours, and
`cfg.kingfisher_dir`, kingfisher's own folder, where `LocalSessions` keeps what its
shell must not be able to change.

**Open it once if you use it around a turn.** `kf.session(session_id).files()`
builds a session's backend the way a turn does, through your sessions, and `run`,
`stream`, `arun` and `astream` take it back as `files=` and run the turn on it rather
than opening another. Where each `open` is a sandbox, that is one sandbox rather than
two -- and the `Session` keeps the one it opened, so asking it again opens nothing.
`afiles` is the same for a caller on an event loop, opening it with `aopen`. The
request has to run in the session they were opened for -- a request naming none runs
in `default` -- and one naming another is refused with `UnknownSessionError` before
the turn claims or writes anything. A backend kingfisher did not open is taken at
your word. `kf.session(session_id, create=True)` makes a session no turn has made
yet, so a caller can place its inputs before the first turn. `kf.session` asks who
is calling no more than a session's id does: hand what it returns only to code entitled
to that session, and the turn still checks the agent its caller names. A turn naming a
session that is not there makes it, empty and without a word, so a caller continuing
one that may have been swept asks `kf.session(session_id)` first: it answers `None`,
and makes nothing, for a session that is gone.

**And what it keeps about the session, under `/.harness`.** Its conversation, every
turn's messages as first written, its inputs folder as the last turn found it, a copy
of each file a turn left changed in `/outputs` and `/memory`, the turns a rewind left
behind, and a turn paused at an approval gate are all written
and read through your backend — which means your agent's shell can reach them too,
unless your backend keeps it out. Nothing signs them, so what stands between the
agent and rewriting its own conversation is that fence, and it is yours to get
right: **`shell_denied`**, in `tests/checks/backend.py`, drives `execute` at `/.harness`,
`/inputs` and `/records` and fails if the shell can write any of them. `kingfisher doctor` warns when
`KINGFISHER_SESSIONS` names sessions of yours, because it
cannot look inside them.

**Each of those files is kept twice, so yours may write a file in place.** The ledger,
the turn log's recent half and the history of files are read, added to and written back
whole every turn
with `upload_files`, and an upload cut partway, the process killed or the disk full, keeps
a file's front and loses the rest: older turns' lines with the newest. So each sits beside
a second copy, `ledger.jsonl.2` beside `ledger.jsonl`, which kingfisher writes whole before
it touches the first, and each ends in a line with its SHA-256 that tells a whole copy from
a cut one. Nothing more than `upload_files` and `download_files` is asked of your backend,
and the second copies count towards a session's size.

Nothing else is read from a directory on this host. A backend that keeps its
sessions somewhere else keeps all of them there.

**Saying a file is on this host: `host_path`.** An offered tool that takes a `path`
is handed a real file to open — see [`tools.md`](tools.md). Kingfisher asks the
backend where that file lives here: it follows your routes, and a
`FilesystemBackend` answers from its own root, so a backend built from those needs
nothing more. A backend whose files are on this host by some other means — a
network mount, a cache — says so with an optional method on what your `open`
returns:

```python
class MountedFiles(MySandbox):
    def host_path(self, virtual):
        return Path("/mnt/sessions") / self.session_id / virtual.lstrip("/")
```

Return `None` for a path that is not on this host; the tool is refused with a
message saying to read through `runtime.context.backend`, which works anywhere.
What you return is taken at your word: it is handed to a tool running in
kingfisher's own process, outside every sandbox. So it must never name another
session's file — `a_host_path_stays_in_its_session` in `tests/checks/sessions.py` writes a file
into two sessions and reads back what your answer names. The turn's rules still
apply first: a path the file tools may not read, `/.harness` among them, is
refused before your method is asked. `host_path(backend, virtual)`, from
`kingfisher.plugins`, answers as kingfisher will: `(the root it must stay in, the
path)`, or `None`. If your method raises, kingfisher fails that tool call and logs
`host_path_failed`, while `host_path` lets the error through, so a test of your
method sees it.

**Running a command for an offered tool: `run_in_scratch`.** An offered tool whose
agent may use the shell can run a program over files it hands in —
`runtime.context.run`, in [`tools.md`](tools.md) — and kingfisher asks your backend to
do it. Kingfisher's own backend makes a throwaway folder in the session's scratchpad and
runs the program through the session's fence. A backend whose shell is elsewhere supplies
its own, as an optional method on what your `open` returns:

```python
from kingfisher.plugins import ScratchRun


class MySandbox(...):
    def run_in_scratch(self, argv, files, *, outputs, timeout=None, stop=None):
        # Make a new empty folder, write `files` into it, run `argv` there, and read
        # back the names in `outputs`.
        return ScratchRun(output=..., exit_code=..., files={...}, missing={...})
```

Without it a tool's run is refused, saying so; kingfisher builds no stand-in from
`upload_files`, `execute` and `download_files`, which could promise none of this:

- `argv` is a program and its arguments, run with no shell, in a folder of its own that
  is gone afterwards.
- The command sees an environment of its own, not the shell's and not this process's.
- `files` and `missing`: each output that came back, and why each other one did not. An
  output that is a link is not followed; the bytes are read wherever no fence stands.
- What comes back comes to at most 32 MB, since it is read into kingfisher's own process:
  an output past that is named in `missing`, not read.
- `timeout` and `stop` end the command and everything it started: `timeout` in seconds,
  `stop` a `threading.Event` that `arun` sets when its caller is cancelled.
- A refusal is `ScratchRun(error=...)`, never an exception.

Kingfisher has already checked the names (plain, no folder), what the files come to, and
the call's deadline, before your method is asked. `scratch_runs_of(backend)`, from
`kingfisher.plugins`, finds the method as kingfisher will: yours, else your composite's
default's. **`scratch_runs`**, in `tests/checks/backend.py`, holds a backend that has one
to the list above, and asks nothing of one without.

**Copying a file for a turn's history: `copy`.** At the end of every turn, kingfisher
keeps a copy of each file in `/outputs` and `/memory` that changed, under `/.harness/files/`,
so a session can later be put back where any turn left it. Where `host_path` names both
the file and its copy on this host, kingfisher copies it on disk, as a clone where the
filesystem makes one. Otherwise it asks an optional method on what your `open` returns:

```python
class MySandbox(...):
    def copy(self, source, destination):
        # Both are paths as the file tools name them: `/outputs/report.xlsx` and
        # `/.harness/files/t2/outputs/report.xlsx`. Make any folder the second needs.
        ...
        return None  # or why it could not, as text
```

Without it, kingfisher downloads the file and uploads it again, which holds the whole file
in kingfisher's memory, so a backend with large files elsewhere wants one. It is read on
the object your `open` returns, never on a composite's routes, because the two paths may
be routed to different backends, and an async turn calls it on kingfisher's thread pool.
**At `KINGFISHER_REWIND_MAX_BYTES=0` none of this happens:** the folders are not even
listed, nothing in them is copied but the memory file, which kingfisher reads whole, and
your `copy` is never asked. **With `KINGFISHER_REWIND_ENABLED` off**, nothing at all is
read or written for the history at a turn's end.

**`own_copies`**, in `tests/checks/backend.py`, holds one you declare to three promises:
the copy lands whole, it is a copy and not the same file, so rewriting the original in
place leaves it as it was, and a file that is not there is answered with why, never `None`.

**Your listing decides what gets copied.** A file is told unchanged since the last turn by
what your `glob` says of it, as an input is: a `checksum`, else `size` and `modified_at`.
With neither -- deepagents' sandboxes list a path and nothing else -- the listing cannot
tell it unchanged. Downloaded to be copied, its contents are compared with the version
the last turn kept, and it is not uploaded again when they match, so an unchanged file
costs its download at every turn; your `copy` never hands kingfisher the bytes, so with
one every such file is copied again at every turn. A turn says so once, as
`turn_files_unmarked`. With `KINGFISHER_REWIND_MAX_BYTES` set, a
file your listing gives no `size` for is not copied by your `copy` at all, since `copy`
answers no size and the budget could not count it: its line says why, and a rewind cannot
put it back. A listing that gives a `checksum` or a `size` and `modified_at` costs neither.

**A deepagents sandbox can say what each file holds: `GlobWithChecksums`.** Put it before
your sandbox's own class:

```python
from kingfisher.plugins import GlobWithChecksums


class MySandbox(GlobWithChecksums, TheirSandbox):
    ...
```

Its `glob` lists as `BaseSandbox` does, then runs one more command through your `execute`
that hashes each file it named, inside the sandbox, and adds a `checksum` to each entry.
Nothing crosses the network, and a replaced input is noticed as well. A file that command
does not answer -- no `python3` in the sandbox, a command that fails, raises or is cut
short, a file gone since the listing -- is listed by name, as it was without the class,
and costs what it cost. Only a `glob` under `/inputs`, `/outputs` and `/memory` is hashed,
since the agent's own glob tool calls the same method and deepagents gives it ten seconds;
under a renamed `Layout`, set `checksummed` to those three of `cfg.layout`'s routes. It
hashes the paths your `glob` hands back, so they must be paths your `execute` can open:
where your class translates them, every file falls back to its name, and
`turn_files_unmarked` says so. The price is a read of every file in those folders, inside
the sandbox, at every turn.

**Two more extras are read where you declare them.** `unprotected` on the backend,
a tuple of what it could not make read-only, which a turn reports to its caller as
`protect_failed`. And `runs_here` on the shell, `True` when its commands run on this
host, which keeps deepagents' own note of each folder's path here; a shell that does
not say is taken to run elsewhere.

**The fence comes from the environment unless you say.** `LocalSessions()` reads
`KINGFISHER_SHELL_SANDBOX` and `KINGFISHER_SHELL_PATH_EXTRA` as it is built, so the
command and your code fence the same way from one `.env`. To decide in code, hand it the
settings, and neither variable is read:

```python
from kingfisher.plugins import LocalSessions, ShellSettings

sessions = LocalSessions(shell=ShellSettings(sandbox="external", path_extra=("/opt/tools/bin",)))
```

`kingfisher doctor` builds its sessions from the environment, so it reports a fence chosen
this way only where the two agree.

For the command line, name it with `KINGFISHER_SESSIONS`; without it, every verb
but `seed` runs on `LocalSessions`.

### Checking what you returned

**Two of the six run on their own**, against every backend kingfisher resolves,
and raise `ConfigError` rather than letting a turn find out. Both of them only
look — an `isinstance` and a scan of your routes, no I/O — so they cost nothing
and there is nothing to switch on:

**deepagents decides what a backend is with `isinstance` against its own abstract
base class**, not by the methods present. Implement every method of
`SandboxBackendProtocol` correctly while inheriting nothing and the shell tool is
dropped from the agent's roster — the model is told execution is unavailable if
it reaches for it, and nothing would have told you. Inherit `BaseSandbox`, which
implements the file operations in terms of `execute`, or register with the ABC.

**The paths kingfisher denies writes under must sit under something you route**,
or the graph will not build: deepagents refuses `permissions=` outright on a
backend that executes unless every rule is scoped to a route.

Both are yours to ask before kingfisher does: `why_no_shell(backend)` and
`unrouted_denials(backend, cfg.layout)`, from `kingfisher.plugins`, each say why a backend
would be refused, or answer `None`.

**The other four stay yours**, in `tests/checks/backend.py`: that the backend reads
back what it was given, keeps deepagents' own files in the scratchpad, keeps the shell
out of `/.harness` and `/inputs`, and refuses a host path. Three write files and run
shell commands, and a library should not do either at a build. The fourth only looks,
and finds a folder in the wrong place rather than an agent that cannot work, which is
not worth refusing a turn over.

Run all six. The automatic pair costs nothing twice, and your own suite is a better
place to read a failure than a turn is. And hold the object that makes them to
`tests/checks/sessions.py`: that two
sessions are kept apart, that a session is there on the next turn, that the claim
is exclusive and released only by its token, a late one included, that a claim taken
over or given back is no longer its taker's, that one which took over a stale claim
says so and a fresh one does not, that what is listed
and deleted is what exists, that where you say
a file is on this host it is that session's file, that a session serves under
`/skills/` the skills kingfisher read, and that every async twin —
`aopen`, `asessions`, `adelete`, `aclaim`, `arelease`, `aclaimed_by`, `atook_over`,
`asize` and `amark_used` —
answers as its sync one does.

**A session has to serve under `/skills/` what kingfisher read.** Grants and the
read-deny rules come from kingfisher's own reading of the catalogue, each mount and
each subagent's skills, and the agent reads skills through your backend. Serve one
from anywhere else and it is either granted and missing, or readable however a request
narrowed, and nothing at runtime says which. `a_session_serves_the_skills_kingfisher_read`
lists each through one session and compares names and paths.

**What the agent is told about your shell has to be true of it**, and this is the
one left that reports nothing on its own. Your shell is described neutrally unless it
carries a [`ShellPrompt`](#shellprompt--what-the-agent-is-told-about-your-shell), and
whatever that says is taken at its word. Say a virtual path becomes a shell path by
dropping its leading slash, and route one somewhere the shell cannot follow, and the
agent can read its inputs and run nothing over them, with a confused model as the
only symptom. A shell that reaches a folder at some other path declares it in
`shell_paths`, and the checks are run there.

**deepagents' own folders have to sit under `/scratchpad/`.** Its summarizer would save
the conversation it replaces under the composite's `artifacts_root`, as
`conversation_history/`, and a batch too long to send as `large_tool_results/`.
kingfisher hands deepagents a copy of your backend with both routed to a folder that
holds nothing and refuses every write, read off `artifacts_root` as deepagents reads it,
so nothing lands there on any backend; the conversation a summary replaced is
kingfisher's to keep, in `/records/conversation.md`. A tool result too long to show whole
is kingfisher's to save too, under `/records/tool_results/`, whatever `artifacts_root`
says. The backend `backend_at` builds has it set, and so does a subclass of its class
that calls its `__init__`. A `CompositeBackend` of your own defaults to `/`, which puts
the refused folders at the session root: pass `artifacts_root="/scratchpad/"`.
deepagents reads it only off a `CompositeBackend`, so on anything else it is `/`
whatever you set. `offloads_in_the_scratchpad` reads it the same way.

**The shell may not write under `/.harness`, `/inputs` or `/records`.** `shell_denied`
writes a file there through the backend, then has the shell try to overwrite it and to create
another beside it. `LocalSessions` passes on the strength of its sandbox; with the
sandbox off it fails on `/.harness`, which is exactly the deployment it is there
to catch.

**It may read them, under kingfisher's own fences too, and no kit asks.** The file tools
cannot see `/.harness`; the shell can list and read it: the turn log with each result as
first written, the earlier versions of `/outputs` and `/memory` files a rewind restores,
and the results of turns a rewind left behind. Landlock grants and cannot hide a folder
inside a session it grants whole, and a shell that cannot list its own session is swapped
for no fence at all, so a read check is one kingfisher's own backend would fail. If the
agent must not see those, mount only `Layout.session_dirs` into the shell's sandbox and
keep `/.harness` where only your backend's file operations reach it.

**A backend built on `BaseSandbox` runs its file operations as the agent's shell.**
deepagents' `BaseSandbox` lists, reads, edits, searches and deletes by running commands
through your `execute`, and kingfisher lists and deletes under `/.harness` with those. So
the agent's commands and kingfisher's own work in the same filesystem as the same user,
and nothing in the sandbox can refuse one and allow the other: such a backend fails
`shell_denied` unless you override those methods to go through your provider's file API
and run the agent's commands as a user that cannot write `/.harness`, `/inputs` or
`/records`.

**And the kept records in the scratchpad, which the kit does not ask about.**
`/scratchpad/conversation_history/` and the two folders beside it are reserved for what
happened rather than what the agent made, as `/records/` is, and the prompt sends the model to
read the history back — so a shell that can write it lets the agent forge a conversation
for a later turn to find. The file tools are refused by the rules kingfisher builds from
`Layout.kept_records`, whatever backend is underneath; the shell is yours to keep out,
and `Layout.shell_read_only` lists the folders. These three are not in `shell_denied`
because kingfisher's own Landlock fence cannot satisfy it — Landlock grants, so a
read-only hole inside a scratchpad it grants whole cannot be expressed, and a kit
kingfisher's own backend fails would be a wrong kit. `/records/` is outside the
scratchpad, which is why the kit asks about it. *Every folder of kept records is denied, not only
the ones a row names* in `decisions.md` has the measurements.

The last is ordinary: if you refuse host paths, refuse them with `HostPathError`
(`from kingfisher.plugins import HostPathError`),
because that is the type `GuardedCallsMiddleware` turns into a correction the model can act
on. `reject_host_path`, beside it, is the refusal kingfisher's own backend makes:
call it from your file operations to refuse the same paths with the same message. Refusing them at all is optional — inside a sandbox of your own, `/etc/passwd`
is a file, and refusing it would be refusing your own filesystem.
