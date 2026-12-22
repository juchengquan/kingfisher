# Upgrading: a session is its backend

This note is for a deployment built on kingfisher `main` before #608. Between #608
and #617 a session stopped being a folder on the host and became whatever the
session's backend keeps. Most of what follows exists so that a backend which keeps
sessions somewhere else, such as a remote sandbox, works end to end. Some of it
changes what every deployment writes.

It also covers the earlier change to subagent bundles (#566, #568), because a
deployment from before #608 may well be from before that too. See *Subagent bundles*.

**If you run the default backend on one machine** and don't use `SessionStore`,
`SessionRoot`, `RunResult.log_path` or `RunResult.session_dir`, you probably need
only the first two items of the checklist, and the sections titled *after #667* and
*after #668*, whose renames reach every deployment.

**If you are already on #617 or later**, only the sections whose titles say *after
#617* or later apply to you, and *after #784* names every change since the work that
replaced the four layers began.

## The backend checks follow the path your shell declares, after #1339

- **A shell that finds a session folder somewhere other than its route without the slash
  says so in `shell_paths`**, such as `{"/outputs/": "/mnt/my/outputs/app/"}`, beside
  `shell_prompt` on the shell. `filesystem_consistency` failed such a backend whatever its
  prompt said, so a suite leaving that check out can run it again. A shell declaring
  nothing is checked as before.
- **Declare `/inputs/`, `/records/` and `/.harness/` too, where they are somewhere else.**
  `shell_denied` wrote at the route without its slash, so it passed such a shell without
  trying the folder, and may now find one the shell can write.
- **A copy of `tests/checks/backend.py` needs copying again**; the package is unchanged.

## A pair's artifact is data only where its tool says so, after #1332

- **A tool declaring `response_format="content_and_artifact"` no longer keeps its
  artifact as data** unless its `metadata` holds `"kingfisher_data": True`. Since #1326
  every pair's artifact was saved beside its text, named on its row and in a `structured
  data:` line. A pair written since then for the model to read its artifact needs the
  mark, `my_tool.metadata = {"kingfisher_data": True}`, or to return a `ToolResult`.
  `kingfisher doctor` names each pair it will not keep, in an `ok` row, `tool data`. A
  `ToolResult` and an MCP tool are unchanged.
- **A program calling an unmarked pair is handed its content again**, as before #1328,
  not `{content, structuredContent}`. Its line in `eval`'s prompt shows `string` where the
  tool is annotated `tuple[str, ...]`, and `unknown` otherwise. A marked pair is handed
  the shape, as every pair was.
- **An unmarked pair's artifact raises no warning**: a pydantic model, which JSON cannot
  write, raised `structured_content_dropped` on every call.
- **Data is no longer kept from offered tools only.** A built-in that hands data -- an
  MCP tool, or a marked pair -- keeps it too. deepagents' `execute` keeps nothing, as
  before.

## A turn names the scratchpad only to an agent that can write there, after #1331

- **A turn granted none of `execute`, `write_file` and `edit_file` no longer ends on the
  scratchpad line.** Where it has nothing else to say, its message is the task and the
  caller's note alone, with no piece credited to kingfisher in the turn log. That
  includes every agent whose file has no `builtin_tools` line, which grants none. A turn
  granted every tool, or on a graph you built, is unchanged.
- **An agent holding `write_file` or `edit_file` but not `execute` is sent
  `/scratchpad/ is yours to work in.`**, without the shell half, from a new piece,
  `turn/scratchpad_file_tools`. A deployment that reworded `turn/scratchpad` keeps its
  wording for an agent holding `execute`; `prompts/turn/scratchpad_file_tools.md` rewords
  the shorter line, with the same `{{scratchpad}}` blank.

## A program may call a tool by the tool's own name, after #1330

- **`tools.query_sales(...)` in a program `eval` runs now calls
  `tools.querySales(...)`**, where it failed with `TypeError: not a function`. The
  camelCase name is still the one `eval`'s prompt shows and `Object.keys(tools)` lists,
  but `"query_sales" in tools` is now `true` for a tool the program holds. A gated tool,
  and `task`, stay out of `tools` under either name.
- **The `eval` tool `InterpreterMiddleware` registers is kingfisher's**, running
  langchain-quickjs's own twice a call: the prelude adding those names, then the program.

## A subagent's answer names its run's data files, after #1329

- **A `task` result's `structured data:` line may name several files**, comma-separated,
  and end in ` and N more`: those the subagent's run kept, up to ten, where the line
  named at most the result's own file. An `eval` result's line names its own file first,
  then those of any subagent its program started. A deployment parsing the line, or
  reading a result's text back off it, should split on `, ` and allow for the count.

## Programs are handed MCP's result shape, and keep their tools' data, after #1328

- **A program `eval` runs is handed a different value from some tools.** A tool annotated
  `-> ToolResult` or `-> ToolResult[T]`, one declaring `content_and_artifact`, and every
  MCP tool now hand a program `{content: [...MCP pieces], structuredContent: {...}}`,
  where they handed it their text alone, or LangChain's blocks. Code your agents' prompts
  or skills tell a model to write against such a tool, `res.split(...)` say, now reads
  `res.content[0].text`. Every other tool hands over what it returns, as before, and
  each tool's line in `eval`'s prompt shows the new shape.
- **An `eval` or `task` row may name a data file**: `structured_path` on the row of a
  program, or of a compiled subagent's run, whose calls returned data, and a `structured
  data:` line in its result. The file holds an object like every data file,
  `{"calls": [...]}`, one `{tool, args, structured_content}` per call that returned
  data, and `Session.structured` answers it as it answers any row's: a dict.
- **`structured_content_dropped` may come with no `call`**, for a call inside a program
  or a compiled subagent, which has no call id of its own.

## A failure at a route's own folder names it, after #1327

- **A failed call naming a route's folder now answers with that folder.** `ls /skills`,
  with no skills folder, answered `Path '/': path_not_found`, and `read_file /records`
  `File '/' not found`; each now names `/skills` or `/records`, as #1053 already did for
  a path inside a route. A deployment matching on the text of a failure sees the path the
  model wrote. The backend's own errors are unchanged.

## A tool's structured data is kept beside its text, after #1326

- **`LedgerEntry` has `structured_path` and `structured_size`**, both `None` where the
  tool returned no structured data. A ledger written before this has neither, and reads
  as `None`. `structured_path` names `/records/tool_results/<id>-<tool>.structured.json`,
  which holds a `ToolResult`'s `structured_content`, a pair's artifact or an MCP tool's
  `structuredContent`, as JSON; it is `None` again once the file expires or where the
  backend refused it, and `structured_size` stays.
- **`Session.structured(id)`** is new, `astructured` on an event loop, and
  `kingfisher result --structured`: the data as a dict, or `ResultError` for a result with
  none. `Session.result` is unchanged.
- **A result's last line may be preceded by `structured data: <path>`**, and its line in
  `<ledger_delta>` ends in the same. A deployment parsing either should allow for it.
- **A result of several text pieces is saved with a newline between them**, where it was
  saved run together, and is filed as it arrives.
- **Two warnings are new**, `structured_content_dropped` and `structured_content_not_kept`;
  `ports.md` has their fields. A sink filtering on event names may want them.

## A model's thinking streams as `reasoning`, after #1325

- **A new kind, `reasoning`**, carries a model's thinking as it streams, with a `token`'s
  fields: `text`, `agent` and `delegations`. Every agent's thinking arrives, a subagent's
  included; the summariser's does not, and nor does a redacted or signature-only piece,
  which has no text. Code that ignores a kind it does not know needs nothing, and code
  joining `token` text into an answer still gets the answer alone. Code that prints every
  event prints the thinking too, bare, as it prints a `token`.
- **`RunEvent.channel` is gone.** Nothing set it to anything but `"answer"`, and nothing
  read it. Code that passed `channel=` fails with a `TypeError`; code that built a
  `RunEvent` positionally past `usage` now lands one field earlier.
- **`kingfisher run` and `decide` show thinking on stderr as it comes**, under
  `[main · thinking]`, or the subagent's name in place of `main`, and `[main]` again where
  the answer starts. Inside a delegation held beside another it is held with the rest.
  stdout still carries only the answer.

## `ports.md` says what the shell can read, and what `BaseSandbox` cannot fence, after #1322

- **Nothing a deployment does changes**; the guide now says what already held. The
  agent's shell may read `/.harness` under every fence kingfisher runs, and `shell_denied`
  asks about writes alone. A backend built on deepagents' `BaseSandbox` runs its file
  operations through `execute`, so it fails `shell_denied` unless those go through the
  provider's own file API and the agent's commands run as a user that cannot write the
  three folders.

## A failed call stays failed when a later turn replays it, after #1319

- **`Message` has a `failed` field**, true only on a tool message whose call failed, and
  written as `"failed": true` in the turn log. A replayed result carries it as its status,
  so clearing no longer has to guess a failure from the result's opening word -- which
  read "This call did not run: the turn stopped before it began." as a success, and
  replaced a refused write's text with a line saying the file held it. A turn log written
  before this has no such field and is read as before: those failures are still guessed.

## The sessions plugin's shell wording is reworded from `prompts/sessions/`, after #1318

- **`Sessions.prompt_pieces()`** is new, answering `{}` by default: the wording a
  sessions plugin gives the agent, by the name `prompts/` rewords it under. `LocalSessions`
  answers its seven shell pieces under `sessions/`. A plugin of your own wording a shell
  may answer its own and build its text with `kingfisher.plugins.reworded`; one that
  answers nothing is unchanged.
- **`resolve_definitions(cfg, pieces)` and `Versions(cfg, sink, pieces)`** take the
  plugin's pieces; without them, a replacement under `prompts/sessions/` is refused as
  naming no piece. `kingfishers_shell` is no longer cached, being read in each turn's
  wording.

## `prompts/` beside the definitions rewords kingfisher's own text, after #1316

- **A `prompts/` folder beside your definitions is now read.** Each `.md` file in it
  replaces the piece of kingfisher's prompt at the same path under
  `kingfisher/core/agent/prompts/`. A file naming no piece, a file that is not `.md`, one
  replacing `memory/never_save` or `turn/unfinished`, or one that drops or adds a blank
  stops the deployment at startup, and a later edit like that is refused while turns keep
  the last wording that passed. A deployment that already kept a folder of that name
  there, for anything else, should move it.

## The prompt no longer names `conversation_history/`, after #1312

- **`session.md` loses its sentence about `/scratchpad/conversation_history/`.** That folder
  holds nothing since #1311; the summary itself names `/records/conversation.md`. A
  deployment's own instructions or `ShellPrompt` text that send the agent to
  `conversation_history/` should say nothing, or name `/records/conversation.md`.

## What a summary replaced is in `/records/conversation.md`, after #1311

- **deepagents' summariser keeps no copy.** Its writes under `conversation_history/` and
  `large_tool_results/`, beneath your backend's `artifacts_root`, are refused: kingfisher
  hands deepagents a copy of your `CompositeBackend` with both routed to a folder that
  holds nothing. Every graph's summariser writes through it, a subagent's, a helper's and
  one your definitions name included. Its warning about the refused write is quietened.
- **`/records/conversation.md` holds what summaries replaced** along the session's current
  path, rebuilt from the turn log: a heading a turn, the user's and assistant's words, each
  call, and each result as its ledger row. It is rebuilt right after a summary and at the
  start of a turn after a rewind, follows the rewind, and is absent where nothing was
  summarised. The agent may read it and not write it.
- **The summary the model is sent names it**, in the request only: the turn log keeps the
  summary as deepagents wrote it, `lc_source` mark and all.
- **A batch of results still too long once summarised now ends the turn
  `model_unavailable`**, saying the conversation does not fit the input window. deepagents
  could copy that batch aside before; any `ContextOverflowError` that reaches a turn now
  ends it so, where it was raised.
- **A user message over deepagents' human-message limit is no longer kept aside** under
  `conversation_history/`: #1308 turns that eviction off and refuses such a request
  before the turn.
- **A session is no longer made with `scratchpad/conversation_history/` or
  `scratchpad/large_tool_results/`**, and `Layout.made_dirs` names neither. The names stay
  reserved and denied. `Layout.conversation_route` names the new file.
- **Nothing is migrated.** An older session's history files stay on disk, and the file
  tools no longer reach them.

## A rewind moves the results of the turns it leaves behind, after #1310

- **A rewind that takes back the conversation moves the saved results of every turn it
  leaves off the path** from `/records/tool_results/` to `/.harness/off_path_results/`,
  where the agent's file tools cannot read them, and a rewind returning to those turns
  moves them back. A rewind of the files alone moves none. Ledger rows, ids and expiry are
  unchanged: a row still names its file under `/records/tool_results/`, and
  `Session.result` reads a hidden one by its id as before.
- **An `UnusedResults` plugin may be handed a file under `/.harness/off_path_results/`**:
  a result that expired while its turn was off the path. `UnusedFile.path` is where the
  file is in the session, not always a path the agent's file tools reach.
- **A move that stopped is finished by the next turn or rewind**, which
  `.harness/results_moving.jsonl` marks. A rewind that cannot finish one is refused with
  `RewindError`, and the warning `result_not_moved` names each file a move could not take.
- **Nothing is migrated.** A session from before #1309 keeps its results in the scratchpad,
  where nothing moves them.

## Saved results are kept under `/records/`, after #1309

- **A session has a new top-level folder, `/records/`**, which the agent may read and
  never write: the file tools refuse every write under it, and so does each fence's
  shell. Only kingfisher writes it. A new session is made with it.
- **Saved tool results move from `/scratchpad/tool_results/` to
  `/records/tool_results/`.** A ledger row's `path`, a cleared result's handle and the
  prompt name the new folder. `Layout.saved_results` is `("records/tool_results",)`,
  `Layout.kept_records` names `records` whole where it named the saved results, and
  `read_only_permissions` denies `/records/**` where it denied
  `/scratchpad/tool_results/**`. `conversation_history/`, `large_tool_results/` and
  `blobs` stay in the scratchpad.
- **`Layout` gains `records`**, default `"records"`, renamed as the other leaves are and
  refused where it collides with one of them; `records_route` is its route, and a
  `ShellPrompt` may name it as `{{records}}`. `tool_results` now names a folder under it,
  so renaming `scratchpad` no longer moves the saved results.
- **`shell_denied` also drives the shell at `/records`.** A backend of your own must keep
  its shell from writing there, as it does `/.harness` and `/inputs`.
- **Nothing is migrated.** An older session's `/scratchpad/tool_results/` stays where it
  is, now ordinary scratchpad: its rows still name it, nothing sweeps it, and the agent
  may write there.

## A turn's message past 200,000 characters is refused, after #1308

- **A request whose message is over deepagents' 50,000-token limit raises
  `MessageTooLongError`** before the turn runs, and `kingfisher run` exits 2. The
  message is the task, the note and kingfisher's own lines, counted in characters at
  four a token. deepagents wrote one that long to `conversation_history/<uuid>.md` and
  sent the model a cut-down copy; it is off in every stack kingfisher builds. Send the
  content as a file in `inputs`. A deployment's own `FilesystemMiddleware` keeps
  whatever limit it sets.
- **Files sent with a refused request stay in the session's `/inputs`**, placed before
  the message that names them is measured, and the next turn is told of them as new.

## The last call a turn is told of is one its answer finishes on, after #1306

- **The step budget's note comes one call sooner**, near the limit: a call is counted as
  left only if its answer, and the hooks that run after an answer, fit in the turn's steps.
  A turn that answers on the call it was told is its last now ends `end_turn`, not
  `max_steps`. A deployment raising `KINGFISHER_RECURSION_LIMIT` by one for #1305 need not.

## deepagents 0.7.32, after #1305

- **deepagents moves from 0.7.22 to 0.7.32**, and the lock to langchain 1.5 and
  langchain-core 1.8, which it brings.
- **A file tool called on a link out of a route's folder answers `Error: cannot resolve
  <path>`**, deepagents' words rather than kingfisher's. It is refused, names the path the
  model wrote and no host path, and the turn goes on, as before.
- **Every run takes one graph step more**, at its end. A turn that answers on the call
  it was told left it one more now ends `max_steps`, with its answer kept. A deployment
  with `KINGFISHER_RECURSION_LIMIT` sized to the step may raise it by one.
- **A deployment's own `FilesystemMiddleware` holding rules must hold kingfisher's**:
  deepagents raises `ValueError` where they differ. One holding none runs under
  kingfisher's. It is passed `permissions=` now; `_permissions=` warns and goes in 0.9.
- **A deployment's middleware named `AnthropicPromptCachingMiddleware` is warned about
  again**, and refused beside turn text, as it was before 0.7.32 hid the name.

## Only an agent granted `eval` is told of it, after #1304

- **With `KINGFISHER_INTERPRETER_ENABLED` on, an agent whose grant leaves out `eval` is
  no longer sent the interpreter's block.** It was sent on every call whatever the grant:
  16k characters on the shipped `analyst`, describing a tool every call to which is
  refused. An agent granted `eval`, or granted every built-in, is sent it as before.
- **The middleware is kingfisher's `InterpreterMiddleware` now**, a subclass of
  langchain-quickjs's `CodeInterpreterMiddleware`. Code finding it with `isinstance`
  finds it still; code matching its `name` reads `InterpreterMiddleware`.

## The turn log is split into recent and settled turns, after #1303

- **`.harness/recent_turns.jsonl` is new**, kept twice and sealed as every `.harness`
  file is, and holds every turn's opening line and the lines of the turns since the last
  split; `turns.jsonl` keeps the lines of the turns settled. An ordinary turn reads and
  writes only the recent file. A session's existing `turns.jsonl` is read as it is, with
  no step to convert it first: its next turn splits it, as a summary would.
- **A backend storing `.harness` sees one more file**, through the same `upload_files`
  and `download_files`. A script reading `turns.jsonl` for a session's turns reads both
  now: a turn marked `settled` in the recent file has its other lines in `turns.jsonl`.
  `scripts/session_survey.py` does.

## `kingfisher turns` shows when each turn started and how long it ran, after #1302

- **Each turn's line gains two columns after `after PARENT`**: its start in this
  machine's time, `YYYY-MM-DD HH:MM:SS`, and how long it ran (`4.3s`, `2m05s`, `2h01m`).
  A turn logged before the log kept times shows `-`, and one whose ending never reached
  the log shows `no end`. A script reading the old columns by position needs updating;
  `Session.turns()` already gave both times as `started` and `ended`.

## Each save to this host's disk waits for the drive, after #1301

- **A backend that keeps a session on this host, by naming a host path as
  `LocalSessions` does, now has each `.harness` record and each copy of a file flushed to
  the drive as it is saved.** A power cut just after a save no longer empties both
  copies of a record. On macOS a turn spends about 37 ms more on it; nothing needs
  changing. A backend that keeps sessions elsewhere is unaffected.

## A request is refused for what it asks before its session is claimed, after #1295

- **An input file that is not there, or a subagent the request names that it is not
  offered, is refused before the session is opened or claimed.** Sent to a session a
  turn holds, such a request now raises `InputsError` or `CapabilityError` rather than
  `SessionBusyError`, and a missing file is refused ahead of the session's quota.

## A delete refuses a session a turn is running in, after #1295

- **`Session.delete`, `adelete` and `kingfisher reap --session` raise `SessionBusyError`**
  while a turn holds the session, as `reap --all` already spared it; the command exits 2
  and says to wait. A claim gone stale is a dead turn's, and the delete goes ahead.
  `kingfisher reap --session ID --force`, or `Session.delete(force=True)`, removes a
  session whose turn you know died without waiting for its claim to go stale.
- **`run(delete_session=True)` keeps a session another turn took once this one ended**,
  with `deletion_failure` saying so, and `kingfisher run --delete-session` prints it.

## A turn after one that kept no record starts the record afresh, after #1291

- **A turn whose parent has no line in `.harness/files.jsonl`** -- its listing of the
  folders came back cut short, or it ran with `KINGFISHER_REWIND_ENABLED` off -- copies
  every file in `/outputs` and `/memory` once, and `Session.turns()` lists each of them
  under it as changed. A rewind to it or to any later turn puts the files back; before,
  every turn after such a gap was rewound with its files left as they were and named in
  `Rewound.not_restored`.
- **A rewind to a turn at `KINGFISHER_REWIND_MAX_BYTES=0` that deleted the memory file no
  longer brings the file back.**
- **A gap in a session's history from before this stays**: a rewind past it still leaves
  the files as they are, until a turn after this change follows one with no line.

## A deployment can switch the file history off, after #1290

- **Nothing changes unless you set `KINGFISHER_REWIND_ENABLED=false`.** Then a turn's end
  reads and writes no file history -- no copies under `.harness/files/`, no line in
  `.harness/files.jsonl`, no `.harness/artifacts.jsonl` -- `KINGFISHER_REWIND_MAX_BYTES` is
  ignored, and `Session.rewind` and `kingfisher rewind` raise `RewindError`, whatever part
  they ask for. `Session.turns()` gives `files=None` for a turn run with it off.
- **A session's copies from before stay** until the session is deleted, and `forget`
  still takes an entry out of them. Turned back on, a rewind cannot put back the files of
  a turn run while it was off.
- **Like every flag, a value other than `1`, `true`, `yes` or `on` is false**, so
  `KINGFISHER_REWIND_ENABLED=y` switches the history off.

## A refused turn id says what that turn answered, after #1289

- **`TurnRecord.answer` and `TurnRecord.stop_reason`** hand on what the turn's caller was
  handed as `RunResult.answer` and `RunResult.stop_reason`. A turn that raised has an
  empty answer and no stop reason; a turn logged before this has no stop reason, and one
  logged before #1236 no answer either.
- **`TurnIdError.turn`** is the `TurnRecord` of the turn holding the id. A caller retrying
  a request under its own id can hand back `turn.answer` where `turn.stop_reason` is
  `end_turn`, rather than fail a request the session already answered; the turn is still
  not run again. It is `None` where the turn log holds no such turn.
- **A turn's answer line in `.harness/turns.jsonl` carries `stop_reason`**, `null` for a
  turn that raised.

## A turn after one that never finished is told so, after #1288

- **A `Sessions` of your own must answer `took_over(cfg, session_id, token, /)`**: true
  when the claim `token` took replaced a stale one, false for a claim taken fresh and for
  a token that no longer holds the session. Until it does, it fails to instantiate,
  naming the method. Note the takeover beside the token, in the branch of `claim` that
  replaces a stale claim:

  ```python
  def took_over(self, cfg, session_id, token, /):
      held = self._claim(session_id)  # what `claim` wrote, or None
      return held is not None and held.token == token and held.took_over
  ```

  `atook_over` runs it on kingfisher's pool; override it where the answer is a round
  trip you can await. `tests/checks/sessions.py` checks both.
- **A turn that took the session over from one that never finished says so**, as an
  `earlier_turn_unfinished` `RunEvent` before its agent runs, as
  `RunResult.earlier_turn_unfinished`, and as an `earlier_turn_unfinished` warning on
  your `RunEvents`. Its agent is told, after the ask, to check before repeating an
  outside action, but one with no tool to check repeats it anyway. Where a repeat costs,
  act on the event: you know whether you sent that ask again yourself.

## A turn that outlived its claim writes nothing, after #1281

- **A `Sessions` of your own must answer `claimed_by(cfg, session_id, token, /)`**: true
  while the claim `token` took still holds the session, false once a later turn has taken
  it over or it was given back. Until it does, it fails to instantiate, naming the
  method. Compare the token you already keep for `release`:

  ```python
  def claimed_by(self, cfg, session_id, token, /):
      return self._token_held(session_id) == token  # what `release` compares
  ```

  `aclaimed_by` runs it on kingfisher's pool; override it where the answer is a round
  trip you can await. `tests/checks/sessions.py` checks both.
- **A turn that ends after its claim was taken over keeps nothing more**, where it used
  to write behind the turn that took the session and erase that turn's conversation. Its
  caller still gets the answer, with `RunResult.keep_failure` saying nothing more was
  kept, and `turn_outlived_claim` reaches your `RunEvents` with the call ids whose
  results were not kept.

## `doctor` fails on whatever startup refuses, after #1280

- **`doctor` can exit 1 on a new `startup` row.** It now runs the check a turn runs
  before it starts, and where that refuses the definitions while every definitions row
  passed, it fails this row with startup's own message. Nothing that starts today fails
  it: the row says only what startup already refuses, where no other row named the fault.

## `UnsafeReferenceError` is now `UnreachablePathError`, after #1271

- **Importing `UnsafeReferenceError` from `kingfisher.core.agent.host_paths` fails**,
  where *`UnsafeReferenceError` leaves `kingfisher`* sent you. The class is
  `UnreachablePathError` now, named for what it refuses: a path a tool cannot be handed
  as a file. Nothing raises it at a caller -- the model gets the refusal as a failed tool
  result -- so an `except` naming it never fired, and can go.

## The turn log keeps when each turn ran and what each reply reasoned, after #1269

- **A turn's opening line in `.harness/turns.jsonl` carries `started`, and its answer
  line `ended`**: seconds since 1970 as floats, on the clock a run event's `ts` reads.
  `TurnRecord.started` and `TurnRecord.ended` hand them on, and are `None` for a turn
  logged before this.
- **An assistant line carries `reasoning`** where its provider handed back reasoning with
  text in it: Anthropic's thinking, which MiniMax's replies carry too, and a Responses
  reply's summary. It is never sent back to the model, so later turns are handed what
  they were before; the log grows by it, and `KINGFISHER_SESSION_MAX_BYTES` counts it as
  it counts the rest of the log.

## A `Sessions` of your own writes no `held`, and may answer `where`, after #1262

- **`held` is no longer part of `Sessions`.** Kingfisher has not asked it since a sweep
  began taking each session's claim rather than asking whether it was held, so a
  `Sessions` of your own need not write it. One you already wrote is left unused, and
  `LocalSessions` keeps its own, which its `claim` reads.
- **`where(cfg)` is a method of `Sessions`, answering `None`.** It names the folder your
  sessions are kept in on this host, which `doctor` and the origins line report; `None`
  reads as `<supplied>`, as a `Sessions` without it did before. One you already wrote
  overrides it, and nothing else changes.

## A `host_path` that raises fails the tool call, after #1260

- **If your backend's `host_path` raises while an offered tool's `path` is looked up, that
  tool call now fails and the turn goes on**, with a `host_path_failed` warning. Before, the
  turn ended with your exception. The model is told the session's storage could not say
  where the path is kept, never your exception's message.

## A command from `eval`'s code keeps the execution timeout, after #1257

- **`execute` called from `eval`'s code is refused a `timeout` past
  `KINGFISHER_EXECUTION_TIMEOUT_S`**, as a direct call already was, in the same words.
  Before, your backend was handed what the code asked for, up to deepagents' hour, so a
  sandbox that honours it could run one command past the session's claim. Kingfisher's own
  shell cut such a command to the setting and ran it; the program is now refused instead.
- **A `FilesystemMiddleware` of your own in kingfisher's place keeps its own ceiling**,
  deepagents' hour unless you pass `max_execute_timeout=`. A call from code meets no other
  check, so keep it at most your `KINGFISHER_EXECUTION_TIMEOUT_S`.

## `doctor` and `list` say what startup refuses or never reads, after #1256

- **A prompt slot keyed on a name no lock uses now exits 1.** A `system_prompt.slots`
  entry keyed on `sales_bd` where the locks say `sales_db` was refused by startup and
  passed both commands. `doctor` fails on its new *prompt slots* row, `kingfisher list`
  prints *prompt slots keyed on names no lock uses*, and `--json` carries
  `unused_slot_keys`. A listing scoped with `--as` leaves it out, as it leaves out the
  locks. Nothing that started before stops: startup already refused it.
- **A skills folder called `catalogue` is one failed row, not the whole answer.** Both
  commands printed the registry's refusal alone and exited 2; they now list everything
  else, fail the *skills* row (`list` prints it as `cannot load:` under skills), and exit
  1. `Inventory.skills_error` carries it, and `by_kind()` answers it as the skills kind's
  error, whose `written_as` is now `folder`.
- **A `tools/` or `skills/` folder directly in `subagents/` is warned about.** A folder
  of either name is walked for no definitions, and `subagents/` itself is no subagent's
  own, so a subagent filed there did not exist and nothing said so. `doctor` warns on
  *subagent folders*, `list` prints a `!` line under subagents, and `--json` carries
  `unread_folders`; neither fails. A `skills/` that a definition beside it carries by
  path is read, and not reported.
- **`doctor` no longer calls `KINGFISHER_SKILLS` retired when it holds a path**, as
  kingfisher's own shell exports it. Only a yes/no there is the old flag.

## A scoped listing's faults name no tool or skill kept from the caller, after #1255

- **`kingfisher list --as` no longer says a subagent's own tool shadows a catalogue tool
  the caller is not offered**, whether its lock or the grants keep it from them.
  `Inventory.shadowed` and `shadowed` in `--json` leave it out, and the subagent's own
  tool is listed as a plain private tool.
- **An agent or subagent naming a skill twice reads `skills names one skill twice, bare
  and qualified`** in a scoped `Inventory.doubled_skills`, and in the listing, where the
  caller is not told of that skill. The fault is still there and the listing still exits
  1, since startup refuses the file whoever asks. The operator's view is unchanged.

## A rewind can take back the files or the conversation alone, after #1252

- **`Session.rewind(to, only="files")` takes back the files in `/outputs` and `/memory`
  alone, and `only="conversation"` the rest**, as `kingfisher rewind --only` does. Without
  it a rewind takes back what it did. For the files alone, `Rewound.to` is the turn whose
  files the session now holds, its conversation staying where it was.
- **The turn after any rewind records as its own change every file not as its
  conversation's turn left it**, and copies it: after a rewind to `START`, every file in
  `/outputs` and `/memory`, and otherwise each one the rewind could not put back.
  `turns()` lists them under that turn. Before, a rewind back to a turn run after a rewind
  to `START` removed every file that turn found and did not change, the memory file among
  them, and one a rewind could not put back came back as another branch left it.

## A deepagents sandbox can list checksums, after #1251

- **Nothing changes unless your sandbox's class inherits `GlobWithChecksums`** from
  `kingfisher.plugins`, as `ports.md` shows. Then each file under `/inputs`, `/outputs`
  and `/memory` is listed with a `checksum` hashed inside the sandbox, an unchanged one is
  no longer read back at every turn's end, and the `turn_files_unmarked` warning stops.
- **The first turn after you add it may copy each file once more**, since a file's mark in
  `.harness/artifacts.jsonl` changes from `sha256 <hex>` to `checksum sha256:<hex>`. The
  agent is not told its inputs changed.

## A rewind removes every file its turn did not have, after #1249

- **A file the turn rewound to did not have is removed whether or not a copy holds it**,
  reversing #1243, and listed in `Rewound.restored`. One with no copy -- larger than
  `KINGFISHER_REWIND_MAX_BYTES`, or dropped for space -- is then gone from every branch: a
  rewind forward to the turn that made it names it in `Rewound.not_restored`. Download what
  you mean to keep before rewinding past it.
- **On a backend whose listing gives no checksum, size or time, such a file is removed
  too.** Before, every one stayed, with a copy or without, and was named in
  `not_restored` as having none.

## A rewind budget of 0 copies nothing the agent makes, after #1247

- **At `KINGFISHER_REWIND_MAX_BYTES=0` a turn neither lists nor copies `/outputs` or the
  rest of `/memory`**; only the memory file is still kept. Before, 0 still listed every
  file, and on a backend whose listing gives no size read each back at every turn. A
  session's copies kept before 0 are dropped at its first turn at 0.
- **A rewind across a turn at 0 leaves those files as they are.** `Rewound.not_restored`
  names the folder, `{"outputs": "..."}`, not each file, and the next turn is told
  `May have changed since your last turn: /outputs.` `TurnFiles.unrecorded` names the
  folders such a turn did not record, and `kingfisher turns` prints `outputs not recorded`.

## An unchanged file read back whole is not copied again, after #1246

- **On a backend with no `host_path` and no `copy`, a file your listing gives no
  `checksum`, `size` or `modified_at` for is downloaded at every turn's end and uploaded
  only when its contents changed.** Its mark in `.harness/artifacts.jsonl` is
  `sha256 <hex>`. Before, it was uploaded again at every turn, and `.harness/files/` held a
  copy of it a turn. A listing that gives a mark is not affected.

## A listing without marks is warned of, after #1245

- **A turn warns `turn_files_unmarked`, once, where your backend's `glob` gave no
  `checksum`, `size` or `modified_at` for files in `/outputs` or `/memory`.** Nothing told
  such a file unchanged, so each was copied again at every turn. Give your listing a
  `checksum` or a `size` and `modified_at` and the copies stop, along with the warning.
- **With `KINGFISHER_REWIND_MAX_BYTES` set, a file your listing gives no `size` for is not
  copied by your backend's `copy`.** Its line in `.harness/files.jsonl` says the budget
  could not count it, and a rewind leaves it as it is. Without a budget nothing changes.

## The memory file is kept outside the rewind budget, after #1244

- **`KINGFISHER_REWIND_MAX_BYTES` no longer counts or drops the copies of the memory
  file**, `/memory/AGENTS.md` under the default layout, and no longer turns one away for
  being larger than the budget. Its entry in `.harness/files.jsonl` carries
  `"outside_budget": true`. The session cap, `KINGFISHER_SESSION_MAX_BYTES`, counts these
  copies, where before it subtracted them with the rest.
- **It is told unchanged by its contents.** Its mark in `.harness/artifacts.jsonl` is
  `sha256 <hex>` rather than the listing's, so a session from before copies it once more
  at its next turn.

## A rewind removes no file it cannot put back, after #1243

- **A file the turn rewound to did not have is removed only where a copy holds it as it
  is now.** One with no copy -- larger than `KINGFISHER_REWIND_MAX_BYTES`, skipped past a
  deadline, or on a backend whose listing gives no checksum, size or time -- stays, and is
  named in `Rewound.not_restored` rather than `Rewound.restored`. A caller that took
  `restored` to list every file a rewind removed reads `not_restored` as well.

## A save never begins on the only whole copy, after #1240

- **The `.2` beside each `.harness` file is a full twin, and stays.** After a finished save
  both copies hold the same bytes; a read takes the first whose last line, its SHA-256,
  matches. Nothing to clean up, and nothing to migrate.
- **A save writes last the copy a read is answered from**, where it always wrote `.2`
  first. Only a session whose previous save stopped partway sees a difference: its next
  save no longer risks the one copy left whole.

## Six files under `.harness` are named `.jsonl`, after #1239

- **`off_path.json`, `rewound.json`, `paused.json`, `memory_writer.json`, `inputs.json`
  and `artifacts.json` are `off_path.jsonl`, `rewound.jsonl`, `paused.jsonl`,
  `memory_writer.jsonl`, `inputs.jsonl` and `artifacts.jsonl`**, with their second
  copies beside them as `inputs.jsonl.2`, and so for each turn's copies under
  `.harness/files/<turn>/.state/`. Since #1232 each ends in a `{"sha256": "..."}` line
  after the value it holds, which `json.load` and `jq` refuse; a reader of yours takes
  every line but the last. `paused.state` keeps its name.
- **A session from before is not read under the old names, and nothing renames them.**
  Its next turn finds no listing of `/inputs` or of the artifact folders, so it names
  every input as new and copies every artifact again; its memory writer has nothing
  unread; a turn paused at an approval is not waiting, so it cannot be resumed; and a
  rewind's leftovers are forgotten, so the abandoned branch's results are listed beside
  the path's, and a session rewound with no turn since continues from the last turn it
  ran rather than the one it was put back to. A rewind to a turn from before puts back
  neither listing nor the writer's state, since `files.jsonl` names those copies by the
  old names. The old files are never read again, and you may delete them.

## A turn's opening line in the turn log has no `from`, after #1238

- **`{"turn": ..., "parent": ...}` is the whole opening line of an asked turn.** `from`,
  how many of its parent's messages a turn began from, always said all of them once each
  turn was built on the log. A log written before keeps its `from`, which is no longer
  read.

## The turn log is the only record of what was said, after #1237

- **No turn writes or reads `.harness/transcript.jsonl`.** Each turn is built on the
  conversation `.harness/turns.jsonl` rebuilds along the session's path. Anything reading
  the transcript finds none in a new session and a stale one in an old session, which
  nothing reads and you may delete. The first item of *A summarised conversation is kept
  summarised, after #1017*, below, says the transcript is the conversation as the model
  last saw it: that no longer holds.
- **A session from before the turn log starts with no history.** Its conversation was in
  the transcript alone, so its next turn is handed none of it and reports `history_lost`,
  with `RunResult.history_lost` set. The second item of the section after #1235, below,
  says such a session keeps its conversation: that no longer holds either. Its results
  are still in the ledger, and a rewind still reaches only the turns logged since.
- **A damaged line in the turn log ends the reading**, where it was skipped, and the turn
  reports `history_lost`; its write keeps only the lines before it. Only a log neither
  copy's seal matches can hold one, so a session from before #1232 or a file something
  else wrote.
- **A new warning, `conversation_not_logged`**, says a turn ended on a conversation its log
  cannot rebuild; `docs/guides/ports.md` lists it with the others.
- **`turns.jsonl` is not a documented format yet.** A client reading it directly, as a
  frontend reading remote storage might, depends on lines that may change.
- **`scripts/session_survey.py` reads the turn log**: its `transcript_share` is
  `conversation_share`, and the disk part `transcript` is `turn log`.

## The turn log says who wrote each piece of the message, after #1236

- **A turn's message is kept in `.harness/turns.jsonl` as `parts`, not `content`**:
  `{"turn": "t1", "role": "user", "parts": [{"by": "user", "text": "..."}, ...]}`, in the
  order sent. `by` is `user` for the request's `task`, `caller` for its `note` and
  `kingfisher` for the lines kingfisher adds. Joined with nothing between them, the texts
  are what the model was sent: each carries the separator that opens it. A piece with no
  `by` is a message something rewrote in the graph's state after kingfisher wrote it,
  which also raises a `message_rewritten` warning. Every other line keeps `content`.
- **Each turn's last line is `{"turn": "t1", "answer": "..."}`**, with no `role`: the
  `RunResult.answer` the caller was handed, empty for a turn paused at a gate or one that
  raised. It is the only line with an `answer`.
- **A resume's line for each decision names what was answered `action`, not `answer`**:
  `{"turn": "t2", "decision": "...", "call_id": "...", "action": "approve"}`, as
  `Decision.action` names it.
- **The opening line no longer has `task`.** `TurnRecord.task` is now the turn's `user`
  pieces joined, so it never includes the note, and is `None` for a resume and for a
  rewritten message.
- **Logs written before keep their lines as they are** and rebuild as before, but
  `TurnRecord.task` is `None` for their turns, whose opening `task` is no longer read.

## `TurnRecord.imported` is gone, and a rewind stops where the turn log began, after #1235

- **`TurnRecord` has no `imported`**, and `kingfisher turns` labels no turn `imported`.
  Code reading `turn.imported` fails with `AttributeError`.
- **A session from before the turn log keeps its conversation**, and its next turn starts
  the log, but no longer copies that conversation into it first. A rewind reaches only the
  turns logged since: one to a turn from before raises `RewindError`, and one to the first
  turn logged rebuilds that turn's messages without the conversation before it.
- **A log that already holds the copied conversation keeps it**: the turn it was filed
  under is listed by `turns()` as a turn with no task, and a rewind returns to it as before.
  One filed under no turn, as for a graph you supplied, is skipped: a rewind rebuilds the
  turns after it without it.

## `TurnRecord` says what each turn did to its files, after #1234

- **`TurnRecord.files`**, a `TurnFiles` from `kingfisher`, lists the files in `/outputs`
  and `/memory` the turn changed and removed, and in `without_copy` each one a rewind to it
  cannot put back, with why. It is `None` where nothing recorded the turn's files, which
  is not the same as an empty `TurnFiles`. A caller building a `TurnRecord` itself keeps
  working, the field defaulting to `None`.
- **`kingfisher turns` prints them** under each turn, `files not recorded` where they are
  `None`.

## `forget` also drops what the memory writer has not read, after #1233

- **`Session.forget` clears what was said since the memory writer last ran**, in
  `.harness/memory_writer.json` and in each turn's copy of it. A fact said in those turns
  is not learned unless it is said again; left, the writer could save the forgotten entry
  back from the line it came from.
- **`forget` lists `.harness/files/` with `ls` and removes with `delete` the folder of any
  turn no line of `files.jsonl` names**, which a process killed while copying leaves. A
  backend of yours answers both under `/.harness`.
- **A turn whose file history fails to save deletes its own copies** before the error is
  reported, rather than leaving them with no line to name them.

## Each file under `.harness` is kept twice, after #1232

- **Beside each file kingfisher keeps about a session is a second copy**, `ledger.jsonl.2`
  beside `ledger.jsonl`, and each copy's last line is `{"sha256": "..."}`, the SHA-256 of
  everything before the newline ahead of it. A reader of those files outside kingfisher
  drops that line, and reads the second copy where the first's line does not match.
- **A session from before reads as it is.** Its files have no such line and no second
  copy, and the next save writes both.
- **The second copies count towards `KINGFISHER_SESSION_MAX_BYTES`**, so those files take
  twice the disk they did.
- **The copies under `.harness/files/` are unchanged**: kept once, with no line added.

## A resume is refused once a file in a subagent's package changed, after #1229

- **A paused turn records every file of the package a subagent is defined in**, whatever
  its folder is called, and a `Resume` after one of them changed raises `DecisionError`,
  as it already did for the agent's other files. It recorded none of them, so a turn
  approved after an edit to one ran on the edited code with nothing said.
- **A pause written before this, by an agent with a subagent defined in a package, is
  refused on its first resume**, naming the package's files as changed though nothing
  touched them.
  Send the session a plain request instead, which supersedes the pause.

## `LoguruEvents` is `LoguruRunEvents`, after #1215

- **Renamed, with no alias**: `from kingfisher.plugins import LoguruEvents` now raises
  `ImportError`. Import `LoguruRunEvents`, the same class under the name `JsonlRunEvents`
  already follows.
- **Unchanged**: the extra is still `kingfisher[loguru]`, and each record is as the
  section after #1207 says.

## `pydantic-settings` no longer comes with kingfisher, after #1215

- **kingfisher no longer depends on `pydantic-settings`**, which nothing in it imported.
  An app or tool file that imports `pydantic_settings` and had it only through
  kingfisher names it among its own dependencies, or a fresh install no longer has it.
- **Unchanged**: `pydantic` and `anthropic` are still dependencies, at the same ranges.

## A record `Inventory.by_kind()` answers has no `origin`, after #1212

Each record named, beside its kind's name, error and count, the `Origin` the kind was
read from. Nothing read it, and `Inventory.origins` holds the same value. Code reading
`kind.origin` now fails with `AttributeError`: read `getattr(found.origins, kind.name)`,
or the kind by name, as `found.origins.tools`.

## A graph you supply refuses a turn id its session holds, after #1208

#1194 refused a reused `Request.turn_id` or `Resume.turn_id` only where kingfisher built
the graph. A deployment passing `graph=` now gets the same `TurnIdError` when the id is
one the session's turn log already holds, before anything in the session changes.

Only a deployment that reuses its own ids is affected, as a retry of the same request
does. Until now such a turn ran, and left the session's `turns()` and `rewind` looping
forever on a turn logged as its own parent.

## An app on loguru passes `LoguruEvents`, after #1207

- **`LoguruEvents`, on `kingfisher.plugins`, hands every event to loguru**: install
  `kingfisher[loguru]` and pass `run_events=LoguruEvents()`. Each record is at the
  event's `level`, says its `message`, and carries the whole event as
  `record["extra"]["kingfisher"]`; `logger.disable("kingfisher")` silences them. A sink
  of yours that called loguru itself can go: its records were named after your app, so
  that switch missed them.
- **Unchanged**: nothing is installed for an app that does not ask for the extra, and
  LangChain and httpx still log through Python's logging.

## The command's log lines name their turn, and take a level, after #1206

- **Each of kingfisher's log lines the command prints on stderr is led by its ids**: the
  session, the turn, and the subagent where there is one, as `[s1 t3 researcher] the PDF
  attachments plugin raised …`. A line with none, such as `reading from:`, is as it was.
  A script matching a warning's sentence at the start of a line no longer finds it there.
- **`run` and `decide` take `--log-level`**: `warning`, the default and what was shown
  before, `info` to add each run event as its name and `key=value` fields, or `off`. It
  sets kingfisher's own loggers alone, and only while the command runs. `--log FILE` keeps
  every event whatever it says, and a setup warning from Python's `warnings`, such as a
  `KingfisherWarning`, is still one `warning:` line whatever it says.
- **Unchanged**: the library has no level of its own; only the command, which owns its
  terminal, has one.

## A rewind reaches turns from before the turn log, after #1204

- **`Session.rewind` accepts a turn a session ran before it kept a turn log**, back to
  turns run on a version with #1184. The conversation is the one the session imported
  when its log began, cut at that turn's length in the ledger, and the turn is then
  logged and listed by `turns()` with `imported` set.
- **Refused with `RewindError`** for a turn from before #1184, which recorded no length,
  and for a turn a summary has followed.
- **Its files are left as they are**, and the next turn is told they may have changed.

## Warnings are events on your `RunEvents`, after #1203

- **The structured record's attribute is `kingfisher`, not `run_event`.** Every record the
  default sink writes carries the whole event as `record.kingfisher`, on all three of its
  loggers; `record.run_event` is gone. A handler or formatter reading `run_event` finds
  nothing.
- **Warnings moved to one logger, `kingfisher.warnings`.** Each was written on its own
  module's logger, such as `kingfisher.core.session.memory`, or `kingfisher.core.versions`
  for a refused change to the definitions, which a note below says to watch; a logging
  configuration naming one of those — a level, a handler, a filter — now names a logger
  nothing writes to. Name `kingfisher.warnings`, or `kingfisher` for every logger
  kingfisher has, and tell warnings apart by `record.kingfisher["event"]`;
  [`ports.md`](guides/ports.md#runevents--where-kingfishers-logs-go) lists each one's
  name and fields. Their sentences are as they were.
- **A sink of yours now hears warnings and the origins line too.** Every warning a turn
  raises is handed to the `run_events=` sink, with the turn's `session_id`, `turn_id`,
  `turn_agent` and `agent`, rather than to Python's logging, as is the `reading from:`
  line, as `origins`, once per `Kingfisher`. Every event carries `level`, `INFO` or
  `WARNING`, and `message`, a run event's being its name. A sink that took every event
  for one of the seven run events — totalling `model_call`s by `event` is unaffected,
  but one reading `turn_id` or `model` off every event raises on `origins` — should look
  at `event` or `level` first. A sink that raises is still reported to Python's logging,
  now as `run_events_failed` on `kingfisher.warnings`, and never to itself.
- **`kingfisher run --log FILE` and `decide --log FILE` also keep the warnings in FILE**,
  beside the run events, and still say them on stderr.
- **The `reading from:` line is built on every construction**, whatever Python's levels
  say, since a sink is handed it; it takes under a millisecond. On the default sink it is
  still written only where `kingfisher.origins` is at `INFO`.
- **`LoggedRunEvents()` takes no logger.** It writes to the three loggers by name.
- **Unchanged**: with nothing configured, warnings reach stderr through Python's last
  resort, and the default sink honours Python's levels. There is no level setting of
  kingfisher's own.

## A rewind puts back the files a turn left, after #1202

- **`Session.rewind` restores `/outputs` and `/memory`** as the turn rewound to left
  them, from the copies each turn keeps, and the memory writer's unread lines with them.
  `Rewound.restored` names the files put back, a file that turn did not have removed
  among them; `Rewound.not_restored` names each file left as it is, with why.
- **The next turn's message names the files left otherwise than its conversation
  remembers them**, once: `Changed since your last turn: ...`. Kept in
  `.harness/rewound.json` until then.
- **A rewind to `START` leaves every file as it is**: nothing records the folders before
  the first turn.

## An offered tool may run commands from `eval` and in a compiled subagent, after #1201

- **A tool called from `eval`'s code is handed `runtime.context.run`** where the agent
  holds `execute`, ungated, as a direct call is. **So is a compiled subagent's tool**,
  where the graph that handed that subagent its work holds it: the agent, or a subagent
  naming it under `subagents:`. Both were refused before. If you relied on that to keep a
  tool from starting a process, withhold `execute`, or refuse the graph in a
  `ScratchRunLimit`.
- **`ScratchRunLimit.allows` may be told `kind="compiled"`**, with the compiled subagent's
  name, and a run there needs your answer about it *and* about the graph that handed it
  the work. A limit that switches on three kinds, or annotates `kind` with the three, needs
  the fourth. It is also asked about a graph that hands work to a compiled subagent and
  holds no offered tool of its own, which it was not before.
- **No run goes past the turn's end.** A run started near the end of
  `KINGFISHER_TURN_TIMEOUT_S` is handed what is left of the turn, not a whole
  `KINGFISHER_EXECUTION_TIMEOUT_S`. `ToolContext.deadline` says when that is, on
  `time.monotonic()`'s clock, and is `None` for a build no turn drives.

## A session can be rewound to an earlier turn, after #1200

- **`Session.turns()` and `Session.rewind(to)`**, with `aturns` and `arewind`. `turns()`
  lists every turn the session logged, as `TurnRecord`, with `current` marking the path
  to where it is now. `rewind(to)` takes a turn id, or `kingfisher.START` for before the
  first turn, and answers `Rewound`. A turn it cannot rebuild raises `RewindError`, and a
  session a turn holds raises `SessionBusyError`, as `forget` does.
- **On the command line**, `kingfisher turns --session ID` and
  `kingfisher rewind --session ID --to TURN` (or `--to-start`).
- **Files in `/outputs` and `/memory` are not put back yet.** A rewind restores the
  conversation, which results the next turn is told of, and what the agent heard of its
  inputs folder.
- **A pause a rewind finds is discarded**, and listed in `Rewound.discarded`.
- **`.harness` holds `off_path.json`** once a session has rewound, and each turn keeps
  `inputs.json` and `memory_writer.json` under `.harness/files/<turn>/.state/` when they
  change. The ledger keeps the lines of turns a rewind left behind.

## Logs say how a turn went, never what was said in it, after #1199

- **Four run-event fields are gone.** `run_start`'s `task` is now `task_chars`, the task's
  length, beside `decisions`, how many a resume answers, `null` for a request.
  `tool_start`'s `input_preview` is `input_chars`, and `tool_end`'s `output_preview` is
  `output_chars`, the length of the answer's text as the model reads it, or `null`.
  `tool_error`'s and `model_error`'s `error` is `error_type`, the exception's class, and
  `error_at`, where it was raised, as `folder/file.py:LINE in function`; `model_error`
  adds `status_code`, the provider's HTTP status, or `null`. A sink, dashboard or alert
  reading the old names finds nothing, in `--log` files too.
- **Kingfisher's warnings name an exception's type and where it was raised**, with no
  message and no traceback. That includes your own plugins failing -- a `MemoryStore`,
  `UnusedResults`, `PdfAttachments` or `ScratchRunLimit`, and a `RunEvents` sink -- so
  log a plugin's message inside it if you want it. A backend that would not keep a saved
  result is logged by deepagents' code, such as `permission_denied`, and any other text
  as `the backend refused it`; a failed artifacts listing as `the listing failed`; a
  scratch run's folder left behind by its error code, such as `ENOTEMPTY`; and a file a
  turn left that could not be copied by its folder alone, the file and the reason being
  in the session's `files.jsonl`.
- **Why**: a task, a tool's arguments and its answer are what the caller and the tools
  said, and an exception's message quotes them -- a tool called with a bad argument
  raises a `ValidationError` holding the argument, and a `FileNotFoundError` names the
  path. Logs reach whoever reads the deployment's logs, for as long as they are kept.
- **Unchanged**: a refused change to the definitions is logged with its message, and what
  a turn reports to its caller, such as `memory_store_failed`, still names the error.

## Kingfisher's warnings are all `KingfisherWarning`, after #1198

- **Every warning kingfisher raises is a `KingfisherWarning`**, a `UserWarning` exported
  from `kingfisher`, so `warnings.simplefilter("ignore", KingfisherWarning)` silences
  them all: a missing key, an unconfined shell, and a middleware replacing one of
  deepagents' own. A filter on `UserWarning` or on a warning's text works as before.
- **`MissingCredentialsWarning` is a `KingfisherWarning`, and exported from `kingfisher`.**
  A filter naming it works as before; import it from `kingfisher` rather than
  `kingfisher.core.config`, which may move.

## Every run event names the agent its turn ran, after #1197

- **Every event a `RunEvents` sink is handed carries `turn_agent`**, `run_start` and
  `run_end` included: the agent the turn's request named, which since #1191 may differ
  from one turn of a session to the next. `agent` keeps its meaning, the subagent that
  made a model or tool call and `null` for the turn's own agent, so a subagent's call
  carries both. It is a new key, so a sink reading the keys it knows is unchanged.
- **It is `null` on a graph you supplied with `graph=` where nothing is locked**, which
  runs no agent from the definitions, whatever the request named.
- **Code that builds a `RunLogger` itself passes `turn_agent=`.**

## A session keeps a copy of each file a turn left, after #1196

- **Every turn copies each file in `/outputs` and `/memory` that changed since the last
  turn ended** to `.harness/files/<turn>/`, and records which in `.harness/files.jsonl`, so
  a session can be put back where any turn left it. No call does that yet. On a disk that
  clones -- APFS, and btrfs or XFS on Linux -- a copy takes no space until one of the two
  files changes; on ext4 and most others, every changed version takes its full size. The
  first turn of a session from before copies everything in both folders, having nothing to
  compare with.
- **`KINGFISHER_SESSION_MAX_BYTES` no longer counts those copies**, so it no longer bounds
  a session's disk. Set `KINGFISHER_REWIND_MAX_BYTES` (`Config.rewind_max_bytes`) to bound
  the copies as well; unset keeps every one. `Session.size()` still reports all a backend
  holds, copies included.
- **A backend of your own may declare `copy(source, destination)`.** Where `host_path`
  does not name both the file and its copy on this host, kingfisher asks it, and without it
  downloads and uploads each copy whole through its own memory. **`own_copies`**, in
  `tests/checks/backend.py`, holds one you declare; [`ports.md`](guides/ports.md) says what
  it is asked.
- **`Session.forget()` also takes the entry out of every copy of the memory file.** A
  memory file a `MemoryStore` keyed is never copied.

## A session keeps every turn's messages in `.harness/turns.jsonl`, after #1195

- **Each turn that writes the conversation adds its messages to `.harness/turns.jsonl`**,
  as first written and tagged with the turn, which a summary no longer takes away. Nothing
  uses it yet: it is what rewinding a session will rebuild from. What the model is sent,
  `RunResult` and the transcript are unchanged.
- **A session holds more**, since the file keeps every word said, tool results included,
  and it counts against `KINGFISHER_SESSION_MAX_BYTES`. A session near its cap reaches it
  sooner. `KINGFISHER_KEEP_RESULTS_ROUNDS` swaps an expired result there for the handle
  the agent is shown for it.
- **A `Sessions` plugin's backend is asked for one more file a turn**: a download and an
  upload of the whole file, which grows with the session. Keep the agent's shell out of
  it as out of the rest of `/.harness`; `shell_denied` already checks the folder.
- **Sessions from before need nothing.** The first turn on this version copies in the
  conversation they hold.

## A turn id a session already holds is refused, after #1194

`Request.turn_id` and `Resume.turn_id` must be unique within their session. A request
naming an id its session already holds raises `TurnIdError`, a `ValueError` exported
from `kingfisher`, before anything in the session changes: no input is placed and no
pause is cleared.

A deployment passing its own request ids is affected only if it reuses one, as a retry
of the same request does. That retry used to run as a second turn and is refused now.
Give each turn an id of its own, or leave `turn_id` unset and kingfisher makes one that
the session does not already hold. A graph you supply with `graph=` keeps no ledger, so
its turns are not checked.

## A session is open to whoever holds its id, after #1193

- **`session()`, `asession()`, `sessions()` and `asessions()` take no caller.**
  `source_ids`, `datazone` and `extra_datazones` are gone from all four, so passing one is
  a `TypeError`. `session(id)` returns the session to whoever asks, and `sessions()` lists
  every session. Decide who may see a session before you call: keep which user owns which
  session id yourself, and never pass on an id a user sent you without checking it.
- **Everything a `Session` does is open to whoever holds the id**: `pending()`,
  `artifact()`, `result()`, `memory()`, `forget()`, `files()`, `size()` and `delete()`.
- **A session's datazones no longer decide who may read or continue it.**
  `.harness/datazone` is not written or read; older sessions keep theirs, and it decides
  nothing. The datazone on each call still decides which tools that turn is handed.
- **`kingfisher artifact` and `kingfisher result` take no `--as`, `--datazone` or
  `--extra-datazones`**: drop them. `kingfisher decide --session ID` with nothing to answer
  refuses them, as it refuses `--agent`.

## Every call names its agent, after #1191

- **A request naming no agent is refused on every turn**, where a session's later turns
  ran the agent its first named. Send `agent=` with every `Request`, as `kingfisher run
  --agent` already required.
- **A `Resume` names the agent the turn paused under.** One naming none is refused with
  that agent's name in the message, and one naming another is refused as before.
  `kingfisher decide --agent NAME` is needed to answer, and the line `run` prints when a
  turn pauses now includes it.
- **A later turn may name a different agent.** It runs on the whole conversation so far,
  whichever agents made it, and is refused only where the caller's `source_ids` and
  datazone do not reach the agent it names. Who may use a session at all is yours to
  settle before you call: kingfisher no longer refuses a caller for the agent a session
  ran, and `session()` and `sessions(source_ids=...)` now narrow by datazone alone.
- **`.harness/agent.yaml` is no longer written or read.** Older sessions keep theirs, and
  it decides nothing. `scripts/session_survey.py` still reads an older session's agent
  from it, and reports none for a newer one.

## A tool result is filed when it leaves the conversation, after #1190

- **`LedgerEntry.path` is `None` while the result is still in the conversation.** A result
  is filed under `/scratchpad/tool_results/` when clearing swaps it for a handle, when a
  summary takes it out, when the subagent that made it answers, or as it arrives if it is
  too long to show whole -- no longer every result as it arrives. Code that opened the
  file a row names reads `Session.result(id)` instead (`aresult` on an event loop, or
  `kingfisher result --session ID A-0002`), which answers from the file or the
  conversation, wherever the text is, and raises `ResultError`, newly public, for an id
  no row has or a result kept nowhere.
- **A file the backend refused is `unkept: true` on the row**, where it was a `null`
  `path` alone, which now also means a result still in the conversation. Rows written
  before this have no `unkept`, and read as `false`.
- **Sessions from before need nothing.** Their rows name files that are still there.

## A session always keeps its conversation, after #1189

- **`KINGFISHER_CONVERSATION_ENABLED` is gone, and nothing reads it.** A deployment still
  setting it starts as before, with no error and no `doctor` warning, and every session
  keeps its conversation whatever the value. Delete the line. `doctor` no longer reports
  `KINGFISHER_CONVERSATION`, its older name, either. `Config.conversation_enabled` went
  with it, so code that builds a `Config` itself drops the keyword.
- **Where you set it to `false` so requests never saw each other**, give each such
  request a session id of its own, or delete the session after the turn with
  `delete_session=True` (`kingfisher run --delete-session`). A request naming no session
  runs in `default`, so without one of the two every request now shares one
  conversation, and nothing at startup will tell you.
- **An agent with `interrupt_on` builds on every deployment**, since every turn now has
  somewhere to pause into.

## A stopped turn starts no more calls, and waits for those on threads, after #1188

- **A call that has not begun when its turn stops is not run.** Its result says "This
  call did not run: the turn stopped before it began." A turn stops when its caller stops
  reading, it runs out of time, or one of its calls fails the graph, from the moment that
  call raises. Every call the model had asked for used to run.
- **Cancelling `astream` or `arun` waits for a call a thread is running**, for at most
  `KINGFISHER_CANCEL_WAIT_S` (`Config.cancel_wait_s`, 5 seconds unless set; 0 lets the
  caller go at once), and the next turn reads what the call returned. It used to return
  at once, telling the next turn the call did not complete while it went on running.
- **A request sent while that call still runs raises `SessionBusyError`**, including after
  that wait, when the caller is let go and the session stays held until the call ends.
  Wait for the cancelled task before sending again. A call still running at the turn's
  deadline plus `Config.superstep_bound`, the most the session's claim allows a step past
  it, is left running: the turn ends there without its answer, as `astream` does when out
  of time.
- **A turn that then fails as it ends warns `turn_not_ended`** on your `RunEvents`, with
  the error's type and place; nobody is left to raise it to.
- **The shell's command is ended when its turn is cancelled.** A `CommandRunner` of your
  own is waited for, not stopped.
- **A middleware of your own named `StoppingMiddleware` fails the agent's build**, since
  kingfisher's now has that name. Rename yours.

## A session keeps its agent's name and follows the agent, after #1187

- **A session's `.harness/agent.yaml` holds `name: <agent>`**, written by its first turn,
  where it held the agent's whole definition. Sessions opened before keep their copy, and
  it is read for its `name:` alone.
- **Every turn runs the agent as its file is now**, in old sessions too. Widening an
  agent's `source_ids:` opens its older sessions to the callers it newly admits; a change
  of model sends an old session's history to the new model. Narrow with that in mind.
- **A session whose agent was renamed or deleted** is out of every scoped caller's
  reach, and the operator's listing still has it: delete it, or put the agent back.
- **A `Resume` is refused once the agent's own file changed**, as it is for its tools,
  skills, subagents and middleware.

## An edit to the definitions reaches the next turn, after #1186

- **A change to the definitions folder no longer waits for a restart.** Each turn
  starts on the folder as it is, read and checked again whenever anything in it
  changed; a turn already running keeps what it started on. `models.yaml` is still read
  once, at start.
- **A change that fails its checks is logged, not raised**, by the
  `kingfisher.core.versions` logger, once for what the folder holds, and turns run on the
  set that loaded last. At startup a set that fails still stops `Kingfisher`. Watch that
  logger where you used to rely on a restart failing.
- **A session's backend is opened with the set the turn runs on.** A `Sessions` plugin
  handed `catalogue=` should use it rather than one it kept from an earlier call.

## A resume is refused once a file its agent uses changed, after #1185

- **A paused turn records the files behind its agent's tools, skills, subagents and
  middleware**, in `.harness/paused.json` under `built_from`, and a `Resume` after any of
  them changed raises `DecisionError` naming them, as one after a deepagents, langchain or
  langgraph upgrade does. Send the session a plain request instead, which supersedes the
  pause. A pause written before this resumes as it did.

## A turn that ends badly says so, and a gate is answered once, after #1184

- **A `Resume` sent again after the turn running it died raises `DecisionError`**,
  saying the approved calls may have run, and `Session.pending()` offers nothing for
  that pause. It used to run the approved calls a second time. Check what they did,
  then send a new request; that request no longer reports the calls as discarded.
- **A turn whose ending could not write returns its answer**, with
  `RunResult.keep_failure` saying what was not kept. It used to raise `OSError` out of
  `run` and `arun`. If you caught that error to detect a failed save, read the field
  instead.
- **A damaged conversation no longer fails every later turn.** The turn reads up to
  the first bad line, and when it reads fewer messages than the last turn wrote, it
  emits a `history_lost` event and sets `RunResult.history_lost`. The turn still runs.
- **`SessionBusyError` says the session is held by a turn that is running, or that
  died**, and when a dead turn's hold lapses. Code matching "already has a turn
  running" needs the new text. `kingfisher reap` says the same, and names `--session`.
- **The ledger's closing lines carry `messages`**, and a taken pause's
  `.harness/paused.json` carries `taken_by`. A reader of those files should ignore
  keys it does not know.

## `http_fetch` fetches HTTPS on a Python with no certificate store, after #1176

- **The shipped `http_fetch` verifies against certifi's certificates where this Python
  has none of its own**, as python.org's macOS build has none until its Install
  Certificates.command is run; every HTTPS fetch failed there. A store of its own is
  still used alone. A seeded copy takes the fix with `kingfisher seed --all`.
- **`kingfisher doctor` has a `certificates` line**, a warning where this Python has no
  certificates, since a tool of yours fetching HTTPS with Python's defaults fails there.

## A turn holds less PDF on an Anthropic-class model, after #1173

- **A turn's PDFs are charged as its summariser counts them.** On an Anthropic-class
  model, MiniMax's Anthropic-compatible endpoint included, langchain counts 3.3
  characters of base64 a token rather than 4, so a turn holds about 18% less PDF: 185 KB
  is 152 KB on claude-sonnet-4-5, 1.2 MB is 1.0 MB on MiniMax-M3. A model counted at four
  keeps its figure. A `PdfAttachments` plugin sees the new figure as `allowance`.

## `reap` takes a session or `--all`, after #1171

- **`kingfisher reap` needs `--session ID` or `--all`.** Bare, it swept every session
  idle longer than `KINGFISHER_SESSION_TTL_S`; it is now refused, exits 2 and removes
  nothing. `--all` removes every session no turn is running in, as `--older-than 0` did,
  so a session a client continues between turns goes too.
- **`--older-than` and `KINGFISHER_SESSION_TTL_S` are gone.** Nothing reads the setting,
  and nothing warns where it is still set, so delete it. A scheduled `kingfisher reap`
  now exits 2 until it says which of the two it means.
- **`Kingfisher.reap` takes no age**: `reap(now=...)` removes every session no turn is
  running in, and one session goes with `kf.session(id).delete()`. `Config.session_ttl_s`
  is gone, and so is `SweepResult.busy`: a running turn is now the only thing that spares
  a session, and `kept` counts those.

## The agent hears which inputs changed, after #1169

- **A turn's message names every change to `/inputs` since the last turn**, not only the
  files its request placed: `New files in /inputs/: …`, then `Replaced: …` and
  `Removed: …`. A file the request sends under a name already there was listed among
  the new files and is now named as replaced; a first turn names everything in
  `/inputs`, files placed with `files()` before it included.
- **Each turn that asks something lists `/inputs` with `glob`** once its request's files
  are placed, and keeps what it found in `/.harness/inputs.json`. A session backend of
  yours should give each entry a `checksum` that changes with the contents, or `size`
  and `modified_at`; with neither, a replaced file goes unnamed
  ([`ports.md`](guides/ports.md)).

## A copied agent loads and keeps its gates, after #1165

- **`Reachable.agent` drops `skills:` and `subagents:`** from a copy whose built-ins
  no longer hold `read_file` or `task`, which the reader refused.
- **A gate on a tool in a subagent's own folder is kept**: by `Reachable.agent`, by
  `kingfisher list --as`, which now prints it on the agent's `interrupt_on` line, and
  by `Reachable.check_agent`, which accepts it where the draft names that subagent and
  the subagent is not compiled.

## A skill's lock is in `skill_locks.yaml`, after #1162

- **A `skills:` entry writing `source_ids` stops startup.** Who is told about a skill
  is said once, in `skill_locks.yaml` beside `models.yaml`, and holds wherever the skill
  is listed. The refusal prints the lines to paste there and the bare name to leave in
  the agent file. The shipped `analyst.yaml` moved its `tabular-qa` lock this way.
- **Two agents that told one skill to different callers** paste two locks for it, which
  is refused with both audiences shown. Keep the one you mean, and take the skill off
  the agent that should not offer it.
- **`kingfisher list` prints each skill's lock once**, as `skill tabular-qa  [sales_db]`
  under *by definition*. The *by skill* section and the *narrows past this definition's
  own audience* note are gone. In `--json`, `audiences` has a `skills` kind keyed by the
  names the lock file writes, a definition's own entry has no `skills` map, and
  `access_report` has no `narrowed`. `skill_locks_error` is new, and a lock file that
  will not load makes `list` exit 1.
- **`seed` leaves `skill_locks.yaml` behind** unless run with `--all`.
- **`kingfisher doctor` has a `skill locks` line**: how many skills are locked and in
  which file, `none` where there is no file, and a failure where it will not load.
- **For code reading definitions**: `skill_audiences` is gone from agent and subagent
  specs, `Stated.skills` and `AccessReport.narrowed` from the access records, and
  `Inventory.skill_locks_error` is new.

## A drafted agent's name is lowercase, after #1159

- **`Reachable.check_agent` refuses a draft's name** unless it is lowercase letters and
  digits with single hyphens between them, at most 32 characters, and refuses one an
  agent the caller can see already has in other capitals. A tool of yours drafting
  agents gets these refusals too. Startup is unchanged: an agent file of any name still
  loads.

## `http_fetch` refuses this machine and private networks, after #1158

- **A deployment that fetches from a service of its own**, or through a proxy on a
  private address, names that network in `ALLOWED_PRIVATE_NETWORKS` in its copy of
  `tools/http_fetch.py`, as `ipaddress.ip_network("10.1.0.0/16")`.
- **A copy seeded before still fetches anything** until it seeds again, which replaces
  the file, an edited copy included.

## The agent builder can check a draft without saving it, after #1157

- **`agent-builder` has a fourth tool, `check_agent_draft`**, which runs the save's check
  and writes nothing, and its prompt tries drafts against that rather than saving them.
  A deployment seeded before keeps its three-tool copy until it seeds again, which
  replaces the bundle's files, an edited prompt included, and names each one it
  overwrote.

## Two writes at one file wait for each other, after #1156

- **Nothing to change for kingfisher's own sessions.** Two writes, edits or uploads at
  one file now run one after the other, where two a model sent in one message could
  break the file or lose an edit.
- **A `Sessions` that builds its own backend gets no lock.** deepagents'
  `FilesystemBackend` has the same problem; see `OneWriterPerFile` in
  `kingfisher.plugins.sessions.writes` for what kingfisher's own does.

## `kingfisher seed` ships an agent builder, after #1155

- **`seed` copies a new subagent, `agent-builder`**, with three tools in its own folder.
  No shipped agent names it, so a deployment seeded again holds it unused, unless one of
  its agents writes `subagents: ["*"]`, which then activates it. Name that agent's
  subagents instead to keep it from drafting agents.

## A tool can check an agent file its caller drafted, after #1154

- **`Reachable` has a new method, `check_agent(text)`**: everything wrong with `text` as
  an agent file the caller drafted, or `()`. New, so nothing that exists calls it.
  `tools.md` says what it refuses.

## A tool can ask what its caller can use, after #1152

- **`ToolContext` has a new field, `reachable`**, which a tool reads as
  `runtime.context.reachable`: `.listing()` is what the caller a turn runs for can use,
  and `.agent(name)` one agent's file as they get it. It has a default, so code that
  builds a `ToolContext` itself is unchanged. `Reachable` and `Listing` are importable
  from `kingfisher`; `tools.md` has the rest.
- **A tool reading `reachable.agent(...)` shows a caller what a definition writes under a
  middleware's `settings:`**, as it shows the rest of that agent's file. Nothing shipped
  reads it yet. Move any secret written there into the class's `defaults` or the
  environment it reads.

## A program's subagents do not stop for approval, after #1151

- **A subagent a program starts with `task()` that reaches a gated call now fails its
  dispatch instead of pausing the turn.** The model is told which tool needed approval
  and to hand the work over with the `task` tool, whose pause resumes as before; nobody
  is asked about the refused call. Before, the turn paused, and on approval the program
  ran again from the top: one that called `tools.*` failed with `ReferenceError: tools
  is not defined` and the approved call never ran.

## A program's subagents are told apart, after #1150

- **A subagent a program starts with `task()` now carries `delegations`**: the `eval`
  call's id, then the dispatch's own, such as `("e1", "ptc_task_5fea…")`, on the stream
  and in `RunEvents` alike, with its helpers' calls further down the chain. Before, the
  stream gave `()`, and the record the dispatch's id alone, or nothing once the program
  had started a second. `delegations[0]` is still what the ledger's `run` records: it
  files a program's subagents under the `eval` call.
- **Each dispatch is announced and ended on the stream as a `task` call is**: a
  `delegation_start` with the subagent and what it was asked, and a `tool_result` whose
  `call` is the dispatch's id, carrying its answer or its error. No `model_call` makes
  that call, since the program does; the `delegation_start` is all that announces it. A
  pause sends no result, and the resumed turn announces the dispatch again.
- **`kingfisher run` and `decide` hold a program's dispatches side by side as blocks**,
  as they have held `task` calls since #1130. Only stderr changes.

## A program's subagents are in the run-events record, after #1149

- **A subagent a program starts with `task()` inside `eval` is now in `RunEvents`**: the
  `task` call that started it, and its model and tool calls under its own `agent`. Before,
  none of it was, so a sink totalling a turn's tokens missed every one such a subagent
  spent, and a tracer in the run's config never saw it. Only a deployment that turns the
  sandbox on, with `KINGFISHER_INTERPRETER_ENABLED`, is affected.
- **On the stream, its events now name it, and its tokens stream.** Before, its tool
  calls and results came with `agent` `None`, as the caller's own, and it sent no tokens.
  Its `delegations` are still empty.

## Every subagent holding `task` has a `general-purpose` of its own, after #1148

- **A subagent whose `builtin_tools` holds `task`, or is `["*"]`, can now hand work to a
  `general-purpose` of its own**, beside any helpers it names. It is a copy of that
  subagent -- its tools, its folder's, its skills and its model -- told deepagents' helper
  text and the deployment's instructions, and it cannot hand work on. Nothing in a
  definition asks for it. To keep a subagent without one, leave `task` out of its line; a
  request withholding `task` has none anywhere.
- **What it costs:** `task`'s description, about 1,400 characters, on every model call of
  a subagent that named no helper before, and a few milliseconds of build per such
  subagent per turn.
- **A `ScratchRunLimit` is asked about each one** as `"general-purpose"`, the name and the
  kind its answer for the agent's already used, so one answer covers all of them.

## `general-purpose` is told the agent's skills, after #1147

- **`general-purpose` is now handed the agent's skills index**: every skill where the
  agent's grant is `["*"]`, the named ones where it narrows, none where it grants none or
  skills are off. It can open them with `read_file`, as the agent can. Before, it was told
  of none. Its prompt grows by a line per skill; nothing else changes.

## A subagent may hold the to-do list, after #1146

- **A subagent whose `builtin_tools` grants `write_todos`, or is `["*"]`, now holds the
  to-do list** and is told how to use it, as the agent is. Before, the grant named a tool
  that was not there, and every call was refused as not a valid tool. A subagent written
  with `["*"]` gains it; to keep one without it, list its built-ins instead of the star.
  `general-purpose` still holds none.

## A subagent may not be called `general-purpose`, after #1144

- **A subagent named `general-purpose` is refused when the deployment loads**, from a yaml
  file or a `SUBAGENTS` entry alike, with a `SubagentError` naming the file:
  `general-purpose.yaml: 'general-purpose' is kingfisher's own helper, ...`. It stops
  `Kingfisher(...)` at startup, and `doctor` and `kingfisher list` report the subagent
  catalogue as not loading. Before, it loaded, and every agent naming it, or `["*"]`,
  failed on its first build with deepagents' `Duplicate subagent name 'general-purpose'`;
  one no agent named was never used. Rename it: its `name:`, and every `subagents:` line
  and request naming it.

## The run-events record says which agent and delegation, after #1138

- **Every model and tool event in `RunEvents` carries `agent` and `delegations`**, as
  the stream's events have since #1130: the subagent that made it, `null` for the
  caller's agent, and the ids of the `task` calls it came from inside, outermost first.
  Tool events carry `call`, the call's id, and `tool_end` and `tool_error` now carry
  `tool` as well; `model_call` carries `calls` beside `tool_calls`. Each is a new key, so
  a sink reading the keys it knows is unchanged. One that paired an end with the latest
  start can pair them by `call`, which holds when calls run at once.
- **A subagent's pause is no longer a `tool_error`.** Its `task` call was logged as
  failing with `GraphInterrupt: ...`. Now it has a `tool_start` and no end in the turn
  that paused, and the turn that resumes it writes a `tool_start` again, with the same
  `call`, and then its end. A sink that counts `tool_error` as failures stops counting
  pauses; one that holds open calls finds one still open when a paused turn ends.
- **`run_end` carries `stop_reason`, and is written later.** The reason is the one
  `RunResult.stop_reason` gives, or `null` for a turn that failed before it was known.
  To know it, `run_end` now waits for the turn's saved state to be read and any pause
  settled, so it arrives after the ledger is written rather than first in the ending.
  Every `run_start` still has one, a failure on the way included. Code that called
  `RunLogger.run_end` itself passes `stop_reason=`.

## Events say which call and which delegation they belong to, after #1130

- **`model_call` carries `calls`, and `tool_result` carries `call`.** The first is the
  id of each call a reply makes, lined up with `tools` as `args` is, `""` where the
  provider gave none; the second is the id of the call a result answers. Both are new
  fields with defaults, after the others, so code that builds or reads a `RunEvent`
  is unchanged. Code that matched a result to its call by the tool's name can match by
  id, which tells two calls to one tool apart.
- **Every event carries `delegations`**: the delegations it came from inside, outermost
  first, each by the id of the `task` call that made it, and `()` for the agent the
  caller asked. A subagent's events said only its name, which two runs of one subagent
  share. `delegations[0]` is what the ledger's `run` records for the same subagent.
- **A new kind, `delegation_start`**, arrives when a subagent begins answering a `task`
  call, before anything it says, and again for each delegation a resumed turn re-enters.
  Its `agent` is the subagent, its `text` what it was asked, and its `delegations` end
  in its own call's id; the `tool_result` whose `call` is that id ends it. Code that
  ignores a kind it does not know needs nothing. Code that prints every event prints
  one more line per delegation, such as `[reviewer] check the tests`.
- **`kingfisher run` and `decide` print delegations side by side as blocks.** While two
  delegations with one caller are open, neither prints live: each is printed whole when
  its result arrives, in the order they finish, headed by the subagent and the first line
  of what it was asked. A lone delegation streams live as before. A turn that stops with
  one open prints what it held, marked `(unfinished)`. Only stderr changes; stdout still
  carries only the answer.

## A shipped skill names its own files from its folder, after #1123

- **Only if you mount or regroup skills you seeded.** `release-notes` and
  `incident/timeline` named their own files by where the shipped catalogue puts them,
  `/skills/release-notes/...` and `$KINGFISHER_SKILLS/incident/timeline/...`, which is
  wrong once a mount or a regrouping moves them. They now name them from the skill's
  folder. Copies seeded before this keep the old text: re-seed them, or make the same
  edit, if they live anywhere else. A skill you write follows the same rule; see
  *Three shapes* in `guides/formats.md`.

## The shell is told it is refused only where a fence refuses it, after #1120

- **The shell's write wording follows the fence.** Under sandbox-exec, bubblewrap or
  Landlock the shell section and `execute`'s description still say a write to `/inputs`
  or the session's top is refused. Under `off` or `external`, where nothing refuses it,
  both now ask the agent to write only in `/outputs` and `/scratchpad` instead.
- **Neither counts the folders any more.** "Write in two of those folders … everywhere
  else is refused" was false wherever `/memory` is on, so the sentence names what is
  refused and not what is left. If you assert on either text, re-read it.

## A turn runs on the pins read under its claim, after #1118

- **A turn can be refused after its claim.** The session's pinned agent and datazones are
  read again once the claim is taken, and a caller they no longer admit gets the same
  `UnknownSessionError` an out-of-reach caller always got. This happens only when another
  turn pinned the session between the two reads, typically two first turns racing on a
  new id from different datazones; before, the second ran in a session it could not
  reach. A session refused this way is kept, since the other turn ran in it.

## The memory writer runs every fourth turn, after #1114

- **`KINGFISHER_MEMORY_EVERY` defaults to 4**, where it was 2. Each change the writer makes
  costs the next turn most of its cache on MiniMax, so it now runs half as often. Set it
  to 2 to keep the old cadence.

## A memory writer keeps the entries, after #1108

- **Only where memory is on.** Every `KINGFISHER_MEMORY_EVERY` turns (2 by default), and on
  any turn whose conversation was summarised, a turn's end makes one more model call, which
  rewrites `/memory/AGENTS.md`'s entries; the turn ends a few seconds later. Its changes are
  reported in `memory_updated` and `RunResult.memory` as the agent's are.
- **`memory_writer:` in `models.yaml`** names the model for that call. Without it the call
  runs on the agent's own model. A name the catalogue cannot run is refused at startup.
- **A new event kind, `memory_not_updated`,** says why the writer's answer was not kept; the
  memory stays as it was and the turn succeeds.
- **An entry holding a value of the request's `context` is taken out,** on every turn with
  memory on, and listed in a new `dropped` field on `MemoryChanges`. A value under four
  characters is not checked for.
- **A session's claim lasts a model timeout longer** where memory is on.

## Your agent's prompt now comes first, ahead of the harness, after #1105

- **The order of the system prompt is reversed.** An agent's is now its `system_prompt`,
  then your `INSTRUCTIONS.md`, then kingfisher's account of the session, its folders, its
  tools and its shell; a subagent's is its own, the instructions, then the session's
  folders. Text you wrote saying it is "added to the harness prompt that already told you"
  now describes what follows it, as the shipped `general`'s now says.
- **`prompts/system.md` is gone.** Its ledger paragraphs open `prompts/tool_results.md`,
  and the rule on requested files is in the `/outputs` bullet of `prompts/session.md` --
  which every subagent is handed too, so a subagent is now told it.
- **`render_system_prompt`'s `extra` is `ahead`**, since it leads.
- If you cache, diff or test the text of any agent's or subagent's prompt, none is the
  same.

## Memory is a list of numbered entries, after #1102

- **Only where memory is on.** A line of `/memory/AGENTS.md` led by `- ` is an entry, and
  each turn numbers the ones without an id, `- [m1] …`, writing the file back. Headings
  and other text are kept as they are. A file from before keeps its prose; its `- ` lines
  are numbered on the next turn.
- **The starter file is a heading alone.** The "Conventions" section and "(none recorded
  yet)" are gone.
- **A new event kind, `memory_updated`,** and a `memory` field on `RunResult`, say which
  entries a turn added, changed and removed. A consumer switching on `kind` should already
  ignore one it does not know.

## A hook missing a method is refused at startup, after #1101

- **`Kingfisher(...)` raises `TypeError` for a hook without every method its protocol
  lists**: `run_events`, `instructions`, `turn_instructions`, `unused_results`,
  `pdf_attachments`, `subagent_middlewares` and `scratch_run_limit`. Such a hook used to start
  and fail with `AttributeError` in the first turn that asked it. The message names the
  keyword, your class and each missing method; add them. A class of your own that has every
  method needs no change.

## The harness prompt no longer says who the agent is or how it behaves, after #1098

- **The system prompt no longer opens "You are kingfisher".** It now opens on the session's
  folders. Who the agent is is its own `system_prompt`'s to say, and every agent has one.
- **What it said of behaviour has gone**, to be said by your agent's `system_prompt` or your
  `INSTRUCTIONS.md` if you want it. The shipped `general` and `analyst` say what fits them;
  `operator`, whose commands a person approves, is no longer told nobody is watching. Word
  for word, what went from `prompts/system.md`:

  ```text
  You are kingfisher, a general-purpose agent working inside one session.

  ## Deciding when to act

  Act when the action is inside the workspace and cheap to redo. Record the assumption
  you made in your report and continue.

  Stop and report instead when an action would be irreversible or reaches outside the
  workspace — writing outside it, deleting source data, installing something
  system-wide, or anything with an external side effect. Nobody is watching this run to
  answer a question, so a clear stop is more useful than a plausible guess.

  Match the effort to the question. A task that one command answers deserves one
  command, not a verification pass; save the cross-checking for results that would be
  costly to get wrong.

  ## Finishing

  Answer the question. That is the deliverable. For many requests it is the whole of it —
  a greeting, a question about what you can do, a clarification, a piece of reasoning
  someone wanted talked through. Reply and stop, and do not manufacture files nobody
  asked for.

  Every claim you make should trace to something you actually ran or read. If a step
  failed, or you skipped it, or a number came from an assumption rather than a
  computation, say so plainly — an answer that quietly overstates what was checked is
  worse than one that admits a gap. That holds for a one-line reply as much as for a
  long report.
  ```

- **The rule on requested files stays**, under *Files a request names*.
- **Five passages of the facts went too**: in the session's folders, "written findings"
  among what `/outputs` holds, "There is no separate place for reports; whatever should be
  kept goes here, whatever it is called.", and the list beginning "What you write while
  working goes in one of two places"; in the file tools, "Left unguarded the leading `/`
  reads as the workspace root, so the whole path is recreated *inside* the workspace: the
  write reports success and the file is not where you think it is."; and in kingfisher's
  own shell, "so do not go searching for them — `find` will not locate one any faster than
  the variable will."
- If you cache, diff or test the system prompt's text, it is not the same.

## Skills are described by their index alone, after #1097

- **The skills section of the system prompt has gone, with `capability_skills.md`.** What
  the catalogue is and that it is read-only is said in the skills index, which every graph
  holding skills is sent, subagents included -- and which an agent granted no skills is no
  longer told of. `render_system_prompt` takes no `skills_enabled`, and `system_prompt` no
  `skills`.
- **Every index is written from kingfisher's `prompts/skills.md`.** deepagents' "Skills
  System" text has gone: its advice on when and how to use a skill, its example, and two
  lines false here -- pass `limit=1000`, and run a skill's scripts by absolute path. An index
  with no skills no longer says skills can be created.
- **A `ShellPrompt`'s `skills` part now reaches subagents**, in their index, where the graph
  holds the shell. A brace in it is kept as written.
- **deepagents' host paths no longer reach a subagent** where `execute`'s line names the
  session root and the shell's skills sentence names `$KINGFISHER_SKILLS` -- kingfisher's own
  shell. They come back to an agent of a runner naming its root once it holds skills, since
  nothing else tells it where the catalogue is.
- If you cache, diff or test the system prompt's text, the skills index's, or a subagent's,
  none is the same.

## Memory is described in its block alone, and in a fifth of the words, after #1094

- **The memory section of the system prompt has gone.** What memory is and how long it
  lasts is said in the block around the memory file, which is sent only where memory is
  on and the request has not declined it. A request declining memory is now told nothing
  of it, where the cached prompt used to describe it anyway.
- **The block is cut to its facts**: where it was loaded from, that it lasts for later
  turns of this conversation, how to save where a save tool is held, the trust rules, and
  never to save credentials or details that identify the user. deepagents' advice on when
  to save, its examples, and its telling the agent to ask the user for what it lacks have
  gone. If your deployment wants memory used for something, say so in `INSTRUCTIONS.md`
  or the agent's `system_prompt`: measured on MiniMax-M3, a stated convention was saved
  2 times in 10 under the old wording, 0 in 10 under the new, and 4 in 10 with the one
  line "Save any convention the user states to `/memory/AGENTS.md`." in `INSTRUCTIONS.md`.
  The old wording is in git, at `src/kingfisher/core/agent/prompts/memory_guidelines.md`
  before this change.
- **`render_system_prompt` takes no `memory_enabled`.** It only ever changed the section
  that went.
- If you cache, diff or test the system prompt's text or the memory block's, neither is
  the same.

## `execute` is no longer called a sandbox, after #1093

- **Two lines of `execute`'s description have gone, for every shell.** "in an isolated
  sandbox" from its first sentence, false of kingfisher's own shell, which runs on the
  host; and the closing "Only available on backends implementing SandboxBackendProtocol;
  otherwise it returns an error." If you cache, diff or test the tools' descriptions,
  `execute`'s is not the same.
- **A shell of yours that is a sandbox can say so** in its own line,
  `ShellPrompt(execute=...)`, which every graph holding it reads.

## The agent is not sent deepagents' host paths where its shell names the session root, after #1092

- **One block of the agent's system message has gone.** deepagents' *Shell paths vs.
  virtual paths*, listing each folder's path on this host, is no longer sent to an agent
  whose shell section names `$KINGFISHER_SESSION_ROOT`: kingfisher's own shell, and a
  runner given `session_root=`. That section already says how a file-tool path is reached
  from the shell. If you cache, diff or test the system prompt's text, it is not the same.
- **Two sessions now send the agent one system message**, where the paths named each
  session's folder; across sessions the prompt can now be read from one cache.
- **Subagents are unchanged**, and so is an agent whose shell names no root or whose
  `ShellPrompt(prompt="")` says nothing.

## An answer names the files it made, not their paths, after #1089

- **One sentence of the system prompt has changed again.** Since #1073 it told the model
  to say in its answer where each file went; it now says to name each file it made, not
  its path. Where a requested name is saved, and that a save in no folder of the session
  is refused, are as before. If you cache, diff or test the system prompt's text, it is
  not the same.

## `doctor` and `list` fail on a tool name nothing offers, after #1085

- **A definition naming a tool its line does not offer now exits 1.** An agent's or
  subagent's `tools:` naming a tool no file defines, or a `builtin_tools:` entry that is
  not a built-in, passed both commands and was refused by every run reaching it. `doctor`
  fails on its new *tool names* row and `kingfisher list` prints *tool names matching
  nothing on offer*; `--json` carries `unresolved_tools`. Fix the name as `kingfisher list`
  spells it, move it to the line it belongs on, or remove it. Nothing that ran before
  stops running: startup still accepts it.

## `TurnInstructions` answers one string, after #1083

- **`text(cfg, session_id, caller)` returns a `str`**, sent to every graph the turn builds
  but a compiled subagent. `Told`, `labels` and `system_prompt.receives` are gone: a
  definition still writing `receives:` is refused as an unknown key, so delete the line,
  and put what it received into the hook's one text. There is no alias.

## `KINGFISHER_PLUGINS` is removed, after #1081

- **The `kingfisher` command takes no plugins but its sessions.** `KINGFISHER_PLUGINS` is
  refused if still set, and `Plugins` is gone from `kingfisher.plugins`. The command runs
  kingfisher's own run events (or `--log`'s), unused results, PDF handling, subagent
  middleware and scratch-run limit, and only the middleware in the definitions folder. A
  deployment that wired any of these through the command builds `Kingfisher` in its own
  code and passes each as a keyword, as embedding code always has.
- **The command runs a turn hook of its own**, which sends what `--tell` gives it since
  #1084.

## `SessionInstructions` is `TurnInstructions`, after #1077

- **The plugin is renamed and asked with the turn's caller.** `session_instructions=` on
  `Kingfisher` and `Plugins` is `turn_instructions=`, and the class is
  `TurnInstructions`, from `kingfisher.plugins`. Its `text(cfg, session_id)` is
  `text(cfg, session_id, caller)` and answers a `Told` rather than a string: what you
  returned before is `Told(everyone=...)`. It declares `labels`, `()` if it offers none.
  There is no alias for the old name.
- **What it says to some definitions only goes under a label**, in `Told.labelled`, and
  reaches a definition naming that label under `system_prompt.receives`.
  [`ports.md`](guides/ports.md#turninstructions--text-for-one-turn) has the rules.

## A file a request names is saved in `/outputs`, after #1073

- **One sentence of the system prompt has changed.** It told the model to follow a
  request's file names exactly, with nothing in the prompt overriding them. Since #1066 a
  save in no folder of the session is refused, and a model asked for `/cleaned.csv` read
  the sentence as an order to put it at the session's top, copying it there through the
  shell. The prompt now says a requested name is used in `/outputs`, your layout's name
  for it, and that the answer says where each file went. If you cache, diff or test the
  system prompt's text, it is not the same.
- **A request that names its files under `/outputs` already is unaffected.**

## Landlock runs a command unadopted on a kernel without `children` files, after #1073

- **Every command no longer fails on such a kernel.** The reaper that collects what a
  command leaves behind (#1040) checked only that `/proc/self/task` existed, so on a
  kernel built without `CONFIG_PROC_CHILDREN` it read a file that is not there after
  every command: each one exited 1 with a traceback in its `[stderr]`, and nothing it
  adopted was killed. It now runs the command as it would without a reaper there, which
  is what it already did where it cannot adopt. A kernel with the files is unchanged.

## A refusal GNU quotes in curly quotes gets its kept folder's note, after #1073

- **`cp: cannot create regular file ‘inputs/a.csv’: Permission denied` is told `/inputs/`
  is kept.** GNU tools quote a name in curly quotes under the UTF-8 locale kingfisher's
  shell is given, and the quote was read as part of the path: since #1070 the model was
  told `/‘inputs/a.csv’` was outside every folder, and before it, nothing. Straight quotes,
  and a deployment's own shell under another locale, read as before.

## A failure quotes back the string the model sent, not a path made of it, after #1073

- **Only an argument naming a path is spelled back as the call wrote it.** That is the
  file tools' `file_path` and an offered tool's `path`. An `edit_file` of
  `/outputs/conf.sh` whose `old_string` `/conf.sh` was not found answered `String not found
  in file: '/outputs/conf.sh'`; it now quotes `'/conf.sh'`. A quoted value equal to any
  other argument is left as it is, and so is a host-path refusal, whose suggestion was
  spelled back as the host path the call wrote.

## A failure about a folder above the asked path names that folder as the model would, after #1073

- **The host path no longer reaches the model when a parent is what failed.** `write_file
  /outputs/a.txt/b.txt` beside a file `a.txt` answered `File exists:
  '/…/sessions/<id>/outputs/a.txt'`; it now quotes `'/outputs/a.txt'`. A failure quoting a
  folder the asked path runs through is rewritten as a quoted tail of the path already
  was. A deployment that parses these messages sees the session's own spelling there now.

## `ls`, `glob` and `grep` refuse a host path as `read_file` does, after #1073

- **A search given a host path is told the path to use.** `ls`, `glob` and `grep` handed
  `/…/sessions/<id>/outputs` answered `path_not_found` or "No files found", the path
  re-rooted inside the session, where `read_file` on the same kind of path was told to use
  `/outputs/…`. All three, sync and async, now give that refusal. A `path` of `None` or `/`
  is unchanged.
- **A deployment whose backend subclasses `WorkspaceScopedBackend`** and overrides one of
  the three should call `_refuse_host_path(path)` first, as the overrides here do.

## `kingfisher list` fails on a skill written twice, after #1071

- **`list` exits 1 where a definition names one skill twice**, bare and qualified, as
  `doctor` and startup already refuse it, and prints it under *skills named twice*. It
  exited 0 and printed the entry's audience as if it were the only one. `--json` is
  unchanged: `doubled_skills` was already there.

## A session whose pin no longer reads is out of every scoped caller's reach, after #1071

- **A scoped `sessions()` or `session()` no longer raises over one such session.** An
  older kingfisher pinned the agent a session ran, and a lock today's reader refuses --
  `source_ids: datazone=finance`, before #1048 -- made `kf.sessions(source_ids=...)`
  raise for every caller, and `kf.session(id, source_ids=...)` quote the lock. Now such
  a session is reached by no scoped caller, a turn naming it is told there is no such
  session, and a warning on `kingfisher.core.session.methods` names its id.
- **The operator's listing and `UNSCOPED` still reach it**, so it can be read or deleted.

## Seed holds back a lock set after its value is bound, after #1071

- **`IDS = []` then `IDS.append("A")` is held back.** Seed read the assignment, took `[]`
  for naming nobody, and copied the tool as open, where the loader reads `["A"]`. A name
  the module changes in place -- through an item, an attribute or a method call -- is no
  longer read through, and the skip line names it as written.
- **An entry whose lock is set by its key or by a call is held back**:
  `entry["source_ids"] = [...]`, `entry.setdefault("datazone", ...)`. The skip line names
  that expression. `seed --all` still copies either.

## A source id written as a number or `yes` is refused, after #1071

- **`source_ids: [1001]`, `[yes]` and `ToolSpec(source_ids=[1001])` no longer load.** The
  loader spelled such an entry out with `str()`, so `1001` was a lock on `"1001"` and an
  unquoted `yes` one on `"True"`, while seed counted only names and copied the file as if
  it locked nothing. A source id is now a name or nothing: quote it, `source_ids:
  ["1001"]`. The same goes for an entry of a requirement, `{1001, A}`, and for a
  `skills:` entry's audience. The message names the entry.
- **Seed copies such a file**, as it does any other the loader refuses, and the loader
  reports it.

## A reply cut off with no answer in it is asked again without one, after #1071

- **The request that asks again after a cut reply leaves out an answer that says nothing.**
  A reply cut off while still thinking, or while writing a call too broken to parse, used
  to go back as an empty message, which `ChatAnthropic` skipped, so the task and the note
  went out as two user turns. Now the note follows the task directly.
- **A reply that wrote neither an answer nor a call is told its thinking took the output
  limit**: `Your reply reached <limit> before you wrote any answer: your thinking took all
  of it. Think less, and answer directly.`, followed by the same sentences about writing a
  long part to a file. A reply cut off in its answer, or in a call too broken to parse, is
  still told `Your answer reached <limit> and was cut off. Answer again, shorter.`
- **The retry is given the same output reservation.** Three cut replies in a row still stop
  the agent.

## A reply stripped down to blank text is left out too, after #1071

- **A reply whose thinking is taken out and that said nothing else but blank text is left
  out of the request**, as one that was only thinking already was (#1064). It used to be
  kept for an empty or whitespace-only text block, which `ChatAnthropic` drops before
  skipping the reply, so two user turns went out in a row. A reply with tool calls is
  still sent, and the conversation keeps every reply.

## Redacted thinking kept as `v1` goes back only to its signer too, after #1071

- **A reply kept under `output_version: v1` loses another signer's redacted thinking from
  the request.** `v1` wraps Anthropic's `redacted_thinking` as a `non_standard` block, which
  #1048's strip did not look inside, so a session that moved from MiniMax to Claude with
  `v1` set sent MiniMax's redacted thinking on. Nothing to change; the conversation keeps
  the block.

## A `ScratchRunLimit` grants a run only by answering `True`, after #1071

- **An answer that is neither `True` nor `False` refuses that graph's runs.** It was read by
  its truth, so an `async def allows` -- a coroutine, which is truthy -- handed every graph
  a run, with only a "never awaited" warning to show for it, and `1` or `"yes"` did the
  same. Now such an answer is treated as a raise is: logged once per graph, and each run
  a tool asks for answers `refused: this deployment's ScratchRunLimit answered coroutine,
  not True or False`, the type named. A coroutine is closed. `None` from a limit that
  forgot to return is refused as before, now with that line instead of the generic one.
- **If yours is `async`, make it synchronous**: look the policy up before the service is
  built.

## The shell may not write the workspace's retired `PROMPT.md`, after #1071

- **On macOS the profile denies `<workspace>/PROMPT.md`**, beside `models.yaml` and the keys
  file. A start that finds that file refuses, so one session's shell writing it --
  `echo x > "$KINGFISHER_SESSION_ROOT/../../PROMPT.md"`, which the profile allowed --
  refused every later start of the deployment. Such a command now gets `Operation not
  permitted`. The Linux fences grant nothing above the session and needed no change.
- **`Config.retired_prompt` is new**: that path, which the start's own check reads too.

## The memory scaffold writes through no link, after #1071

- **`memory/AGENTS.md` is filled only when it is missing or an empty regular file.** It was
  written through whatever stood there, so a link the shell left made or filled a file
  outside the session, or in `.harness`, from kingfisher's own process. A link, a folder or
  anything else there is left as it is, and the session opens.
- **A folder there no longer stops a session opening.** `read_text` on it raised
  `IsADirectoryError` at every open, and the file tools alone can make one. With memory on,
  each turn still fails, in deepagents' memory load, naming the file: move the folder aside
  to use memory again.

## A link out of a route is the operation's error, after #1071

- **`read_file`, `write_file`, `edit_file`, `delete` and `ls` on a link out of a route's
  folder now answer an error** -- `… it is or runs through a link out of its folder, and
  the file tools follow none` -- where the turn used to end with a `ValueError` naming
  the host's paths. That covers `/memory`, the kept records, `/inputs`, `/skills` and each
  bundle's skills. A link that stays inside its route is followed, as before.
- **Every route `backend_at` builds is a `RootedBackend`**
  (`kingfisher.plugins.sessions.links`), a `FilesystemBackend` with only that change. A
  deployment that reads a route's class sees the new one.

## A session's folder spelled in other capitals is refused, after #1071

- **A file tool's path that spells one of the session's folders in other capitals is
  refused**, naming the spelling that is: `/.HARNESS/x`, `/Inputs/x` or
  `/scratchpad/TOOL_RESULTS/x` is answered `… spells a folder of this session in other
  capitals, and a path here is matched exactly as written: it is /.harness/x.` On macOS's
  default disk such a path used to reach the real folder past every deny rule. A tool
  handed `runtime.context.backend` is refused the same paths, `invalid_path` in a batch,
  and `on_this_host` raises `UnsafeReferenceError`.
- **`/Inputs/x` is no longer the save outside every folder.** It names a folder in other
  capitals, so it gets the new refusal; a top folder the layout does not name at all
  still gets #1066's.
- **A file or folder the agent names inside its own folders is unchanged**, whatever its
  capitals: `/outputs/Report.csv` is its own spelling.

## The shell says where its writes go, and a stray one is told so, after #1070

- **The shell's section of the prompt names the two folders it may write**, `/outputs`
  and `/scratchpad`, and says everywhere else is refused -- `/inputs`, what kingfisher
  keeps, and the folder the shell starts in, which is the session's top. It said how to
  spell a path and nothing about which folders would take one, so a bare `> out.csv`
  wrote where every fence refuses. This is what kingfisher's own shell says of itself; a
  deployment supplying its own `ShellPrompt` says its own.
- **A refused command whose path no folder of the session holds gains a note**, in the
  words a kept folder's refusal has had since #1065:

  ```
  `/out.csv` is not yours to write: the shell is refused there, as the file tools are.
  Save what you make under `/outputs/<name>` to hand it back, or under
  `/scratchpad/<name>` to work on it.
  ```

  A path under a folder your layout does name is left alone, since a fence allows those
  and a refusal there is something else; so is a path outside the session; and so is a
  bare file name, `/bin/sh: out.csv: ...`, which has no slash to tell it from a word. If
  you assert on `execute` results' text, one more refusal carries a note.
- **`kept_note` is joined by `stray_note`, and `kept_under` by `strayed_under`**, both
  in `builtin_tools`. The notes share their sentence. `strayed_under` reads a refused path
  against the folders a file tool may save in -- your layout's, plus what your backend
  mounts -- rather than the folders a fence keeps read-only.

## A batch's results are numbered as the model wrote them, after #1069

- **Which id a call's result takes has changed**, where one message asked for more than
  one call. A message's calls run at once, and each took its number as it reached the
  recorder, so `A-0001` could name the second call's result; it now follows the call's
  place in the message. Nothing else about a row moved. If you assert on the ids a batch
  leaves, or on the file names they make -- `/scratchpad/tool_results/A-0001-<tool>.txt`
  -- they read in the message's order now, as `<ledger_delta>` lists them.
- **A batch's numbers are all taken when its first call starts.** A turn cut off part
  way through a batch leaves the rest unused, as a call that fails already did, and the
  next turn numbers past them.
- **`Ledger.reserve` takes the call, its batch and the reply it was written in.** An
  internal address, so this is for a deployment driving a recorder of its own:
  `reserve(call_id, batch, message=message_id)`, where `batch` is the recorded calls of
  that reply in the order the model wrote them. `made_together` in `recorder` reads both
  off the graph's state.

## Every refusal of a write offers somewhere to write in one wording, after #1068

- **The three refusals that offer somewhere to write now say it one way.** A deny rule's
  refusal (#1063), the note on a shell command the fence refused (#1065), and a save
  outside the session's folders (#1066) each worded the offer themselves, the last two
  on the same day. All three now close with `what_you_make_goes`, in `prompting`, which
  is #1066's wording:

  ```
  Save what you make under `/outputs/<name>` to hand it back, or under
  `/scratchpad/<name>` to work on it.
  ```

  in your layout's names -- it says what each folder is *for*, which is what choosing
  between them needs. The three sections below quote what each refusal said before, so
  if you assert on a refused write's text, re-read it.
- **A path that climbed out of the session reads as it did.** That refusal answers with
  the shape a tool path has, and names an inputs path as a spelling rather than a
  destination, so it is not a fourth: offering it as somewhere to write would make it
  wrong.

## A save outside every folder of the session is refused, after #1066

- **`write_file` and `edit_file` refuse a path whose top folder your layout does not
  name**, such as `/report.md`, or `/outputs/x` where you renamed `outputs`. The error
  names your outputs and scratchpad folders. A folder your backend mounts as a route of
  its own is still saved in. If your instructions send the agent to save anywhere else,
  point them at the outputs folder or mount the folder.
- **A tool handed `runtime.context.backend` is refused the same saves.** `write` and
  `edit` return the message as `error`, and `upload_files` returns
  `error="permission_denied"` for that path.
- **The shell cannot write at a session's top** on macOS or under bubblewrap, as it
  already could not under Landlock. A command that writes into its working directory,
  such as `python script.py > out.csv` run from the session, now fails. Write under the
  outputs folder or `$TMPDIR` instead. An unfenced shell is unchanged.

## A refused shell command says which folder is kept, after #1065

- **A shell result the fence refused gains a note.** Where a command was refused for
  writing under a folder kingfisher keeps -- the caller's inputs, `.harness`, or any of
  the kept records -- the result now ends with:

  ```
  `/inputs/` is not yours to write: the shell is refused there, as the file tools are.
  What you make goes under `/outputs/<name>` or `/scratchpad/<name>`.
  ```

  in your layout's names. Nothing is appended to a command that ran, to one refused for a
  path outside the session, or to one whose path was spelt the file tools' way, which
  keeps the correction it already got. If you assert on `execute` results' text, they are
  not the same.
- **`BuiltinToolsMiddleware` takes `root=` instead of `rooted=`.** The session root as the
  shell sees it, which is what `rooted=True` was standing in for; `standing_middleware`
  passes `session_root_of(backend)`, as it already did to compute the flag. A deployment
  building the middleware itself passes the root, and `None` keeps both corrections off.
- **Nothing a fence allows or refuses has moved.** The profiles are the same and the
  folders are the same; only what the model is told afterwards changed.

## A long result your backend would not keep is previewed, after #1064

- **The model is shown a preview, not the whole result**, when your backend refuses or
  raises on a save under `/scratchpad/tool_results/`. #1048 handed such a result over
  whole, and one can be any size, so it could overflow the window. The preview is cut as
  a kept one is, and its last line is `full result not kept; call <tool> again for less`
  where a kept one's is `full result: <path>`; a deployment that parses previews reads
  both. The row still says it was not kept.

## A summarizer a helper's definition names runs where deepagents' would, after #1064

- **It now runs outside the standing middleware**, where a helper's default summarizer
  runs and where deepagents puts one a declared subagent names. It ran innermost, inside
  clearing: it counted each call after clearing had, and a call refused for length
  reached it before clearing could answer it (#1056), so it answered the refusal itself,
  copying the latest batch under `/scratchpad/large_tool_results/` and summarizing where
  there was something to summarize. A helper naming none, and every other graph, is
  unchanged.

## A switch sends no reasoning kept aside, and no reply left empty, after #1064

- **A Responses reply kept as `v0` loses its reasoning on a switch too.** A model built
  with `output_version="v0"`, through `extra` or `LC_OUTPUT_VERSION`, keeps its reasoning
  in `additional_kwargs["reasoning"]`, and `ChatOpenAI` sent it to whichever endpoint came
  next. It now goes back only to the endpoint and model that produced it, as thinking in
  the content has since #1048. The conversation keeps it.
- **A reply that was only another signer's thinking is left out of the request.**
  Stripped, it went to `ChatAnthropic` empty, which sent the user turns either side of it
  as two in a row, or, last, sent it as an empty prefill the current Claude models refuse.
  A reply with tool calls still goes, as its calls. The conversation keeps it.

## `seed` reads an audience held in a name, and holds back one it cannot read, after #1064

- **A Python definition whose `source_ids=` or `datazone=` is a name is held back now.**
  Seed read only what was written out, so `ToolSpec(t, source_ids=IDS)` was copied as a
  tool naming nobody, and switched on access control where it landed. A name the module
  binds once at its top level is read through, and the line names what it holds.
- **Anything else seed cannot read is held back too**, named as the file writes it:
  `skipped tools/x.py — names an audience seed cannot read without running it (t:
  source_ids=IDS), ...`. That is an imported name, one bound more than once or inside a
  function, and a computed value such as `['A'] + MORE` or `zone()`. `--all` copies it.
- **A tool module that passes `source_ids=` to a call of its own** with a value from a
  parameter is held back the same way, since seed cannot tell it from a `ToolSpec`.
- **`Skipped.unread`** is new: what a held-back file computes, one entry per value.

## A refused write says where a write may go, after #1063

- **A refused write's message is longer.** A write, edit or delete a deny rule refuses
  now reads:

  ```
  Error: permission denied for write on /inputs/x.txt -- that path is not yours to
  write. What you make goes under `/outputs/<name>` or `/scratchpad/<name>`.
  ```

  in your layout's names, where before it was deepagents' code and the path alone. If you
  assert on a refused tool result's text, or diff tool messages between runs, they are not
  the same.
- **The skills section of the prompt gained a sentence**, saying the catalogue is shared
  and read-only and that what a procedure should say differently belongs in the answer.
  It appears only where skills are wired. If you cache the system prompt or diff it, the
  text has changed.
- **Nothing a rule allows or refuses has moved.** The scopes are the same, the deny rules
  are the same, and a refusal is still a failed result the turn goes on past.
## A session is made with `scratchpad/large_tool_results/`, after #1062

- **Every session has the folder, empty, from the next time it is opened.** deepagents'
  summariser writes there part-way through a turn, on a call refused for length that
  clearing could not answer (#1056), and bubblewrap binds a folder read-only only if it
  is there when the turn's fence is built, so the shell could rewrite what it wrote until
  the turn ended. `ls /scratchpad` names the folder now.
- **A deployment that calls `backend_at` on a session directory itself** calls
  `ensure_session_layout` on one made before this first, or is refused with a message
  saying so. `LocalSessions.open` does that on every open.
- **`Layout.offloads` is new**: the folder as a path inside the session, beside
  `Layout.history`.

## A caller's datazone of `"*"` is refused, after #1060

- **`datazone="*"` is a `CallerError`**, on every door that takes one, `--datazone`
  included. It was held as a datazone named `*`, which no definition may require since
  a definition's `"*"` is refused (#1048), so it reached nothing zoned and pinned the
  session a turn ran in to `*` for good. A caller names the one zone it is in, or passes
  none, which still means none. A session already pinned to `*` keeps the pin, which no
  caller can name now; `UNSCOPED` still reaches it.

## Every subagent is told what the session's folders are for, after #1058

- **A subagent's prompt now opens with the session section.** Every declared subagent,
  helper and `general-purpose` is sent what `/inputs`, `/outputs` and `/scratchpad` are
  for, in your layout's names, then your instructions, then its own `system_prompt`.
  Before, its prompt began with your instructions. If you cache a subagent's prompt, diff
  it, or tell subagents apart by how their prompt opens, the text is not the same.
- **The agent's prompt is unchanged.** The section moved to `prompts/session.md`, and
  `system.md` includes it where it was.
- **A compiled subagent is untouched.** Its `build` still writes its whole prompt.

## The prompt says whose the kept records are, after #1057

- **Two sentences of the system prompt have changed.** The clause #1036 added to the
  `/scratchpad` bullet had no subject, so it read as a rule against writing the
  scratchpad itself; it now names the folder it is about, and the results folder is said
  to be read-only where the prompt sends the model to read a result back. If you cache
  the prompt yourself, or diff it, the text is not the same.
- **Nothing a deployment does changes.** The rules were already in force since #1036;
  only what the model is told about them is new.
- **`ports.md` now says the shell must stay out of the kept records.** `shell_denied`
  still does not ask for it, for the reason the guide gives, so a backend of your own
  that lets its shell write `/scratchpad/tool_results/` or
  `/scratchpad/conversation_history/` passes the kit and lets the agent forge a result.

## A call refused for length is answered by clearing, after #1056

- **A refusal for length is asked once more, with everything clearable cleared.** It
  used to reach deepagents' summariser, which summarised the conversation and wrote the
  latest batch to `scratchpad/large_tool_results/` under each call's id. Now clearing
  answers it first, by the summariser's own test for one, the latest batch and the three
  most recent results included, and the summariser sees the refusal only if the retry is
  refused too or there was nothing to clear. No setting turns it on or off.
- **A handle can read two new ways**, for a result in the batch the refused call was to
  show: `(N bytes, cleared before it was shown, the conversation being too long for it:
  full result: <path>, read it a part at a time)`, and for a file tool's `... cleared
  before it was shown, ...; call read_file again with offset and limit`, or `again
  narrowed` for a search. A deployment that parses handles should read these too.
- **A turn that ran into the refusal before** may still find
  `scratchpad/large_tool_results/` in its session; it is read only through the stub
  that names it.
- **The summariser still summarises a request its own count puts over the input
  budget**, before the call is sent, and clearing never sees that. A counter tuned to
  your gateway's counts makes that the usual path for a very large batch.

## A `ScratchRunLimit` that raises refuses runs instead of failing the turn, after #1054

- **An exception from `allows` no longer fails the build.** It is logged as a warning by
  `kingfisher.core.agent.middlewares.standing`, and that graph's tools are refused every
  run with an `error` naming it: `refused: this deployment's ScratchRunLimit raised
  KeyError: 'auditor'`. Every other graph in the turn keeps what it would have had. A
  deployment that relied on a raise to stop a turn should refuse the request itself.

## A failure names the path the call named, after #1053

- **A failed file-tool call now answers with the path the model wrote.** Under a route it
  used to answer with that route stripped off -- `/inputs/nope.txt` came back as
  `File '/nope.txt' not found` -- and a refused write answered with the host path the
  `OSError` carried. A deployment matching on the text of a failure, or testing against
  it, sees the virtual path now.
- **An offered tool's failure says it too.** Its `path` argument is still made real
  before the tool runs; only what a failure *says* changes, so a tool whose own
  `open()` fails no longer hands the model the host spelling.
- **Nothing else is rewritten.** Only a result marked `status="error"`, so file contents
  are untouched, and a command's output is untouched with them -- a command that fails
  is a tool call that succeeded.
- **`as_asked` is new in `kingfisher.core.agent.session_paths`**, beside `refusal_text`.
  Neither is exported; a deployment calling `GuardedTool._failed` directly passes the
  call's own arguments as its second argument.
## A clearing mark is held to the summarizer the graph runs, after #1051

- **A `clear_results_at` past deepagents' own trigger is accepted under a summarizer of
  yours that fires later.** It was refused when the model was built, against deepagents'
  170,000 on a model with no window, though a summarizer a definition names runs in its
  place. A graph left with deepagents' own still refuses it, in the same words, now
  when the agent is built rather than the model, which is the same moment for a turn.
- **`build_model` no longer refuses one.** It is not exported, so this matters only to a
  deployment that called it anyway.

## A caller's datazone is read as a definition's is, after #1051

- **A blank datazone is refused, and a padded one is the name inside it.**
  `datazone=""` or `"  "`, on any door that takes one (`run`, `stream`, `session`,
  `sessions`, `inventory` and `--datazone`), was held as a datazone no definition could
  require, and a session a turn ran in was pinned to it for good. It is now a
  `CallerError`, as a definition's blank datazone is refused at load. `" finance"` is
  `finance`: it reached nothing zoned finance before, and pinned its session to
  `' finance'`, which no finance caller could reach again. A session already pinned that
  way keeps the pin, which no caller can name now; `UNSCOPED` still reaches it.

## `seed` sees a requirement written `frozenset(...)`, after #1051

- **A Python definition whose requirement is `frozenset({...})` or `set(...)` is left
  behind by `seed`, as a set literal is.** The loader read either as the requirement it
  is, but seed saw only the braces, so it copied the tool as an open one, and the copy
  switched on access control in the workspace it landed in. Seed again with `--all` to
  copy one anyway.

## A PDF plugin that hands over nothing leaves kingfisher's verdict, after #1051

- **`""`, no blocks, or blank text alone from `PdfAttachments.replacement` is read as
  `None`**, and logged. It was taken as a replacement that became nothing, so the model
  was handed an empty result marked failed, with no line saying why. Now a PDF that
  passes is handed over and one past the limit is refused with kingfisher's reason. A
  plugin that meant to withhold a PDF should hand over text saying so.

## The prompt no longer sends the model to `grep` for a cleared result, after #1051

- **The sentence on a cleared result names only what its handle offers.** An agent
  holding `grep` was told to "`grep` for the id where the handle says to", which no handle
  has said since #1018. One holding `read_file` is told to read the file or call the tool
  again; any other, to call the tool again. Anything comparing the prompt against the old
  wording sees it change; the paragraph on searching saved results with `grep` stands.

## `doctor` names `KINGFISHER_SOURCE_IDS_FILE` as retired, after #1051

- **A deployment still setting it is told so.** #983 stopped reading it and stopped
  refusing it, and nothing said either: `doctor`'s *retired settings* row now names it,
  as a warning, and `.env.example` lists it there instead of among the settings a start
  refuses. A `source_ids.yaml` left in the definitions folder is still read by nothing
  and still not reported; delete it, as #983's section says.

## Doctor's `shell` row warns for sessions it cannot see into, after #1051

- **With sessions of your own, the `shell` row is a warning naming them.** It reported
  the fence kingfisher's own sessions would have run -- "confined by sandbox-exec" --
  and with `KINGFISHER_SHELL_SANDBOX` set to a value it does not take, it failed and
  dropped every row that asks the fence. Your sessions fence their shell themselves and
  read the variable only if built on `backend_at`, so a bad value is now said in the
  warning, and `doctor` no longer exits 1 on it. Kingfisher's own sessions refuse it as
  before.

## A `ScratchRunLimit` is asked about the agent once, after #1051

- **The agent's question comes once a build, as the interface always said.** A stack
  built only to learn the agent's tools, and thrown away, asked your limit about the
  agent too, so a limit that counts or logs saw the agent twice and its first answer
  was never used. Subagents and `general-purpose` were already asked once each.

## A `run_on` is refused where no subagent is granted, after #1051

- **A request naming a subagent in `run_on` is refused when it was granted none.** The
  check that refuses a name the request did not activate ran only where some subagent
  was granted, so with an agent whose file has no `subagents:` line, or a request
  passing `subagents=None`, the override was accepted and ignored -- a model the caller
  may not use included. It is now the `CapabilityError` the same name gets beside a
  granted subagent: drop the `run_on`, or grant the subagent.

## A deployment's shell can say where it sees the session, after #1049

- **`LocalSessions(session_root=...)` teaches your runner's agent
  `$KINGFISHER_SESSION_ROOT`.** A function of the session folder, as `runner` is; your
  runner must export the same value in its shell's environment. Leaving it out changes
  nothing: the agent is described neutrally and a missed path is not corrected. It is
  refused without a runner. `backend_at` takes `session_root=` too, as the value.
- **A shell of your own opts in with a `session_root` attribute**, a `str`, beside
  `shell_prompt`. Anything else is refused when the agent is built.
- **`ShellPrompt.starts_in_session` is gone.** It turned on the correction after a
  missed path, which named a variable the flag did not make anyone export; the
  correction now follows `session_root`. A `ShellPrompt(..., starts_in_session=True)`
  fails with a `TypeError`: drop the argument and set `session_root` instead.
  `BuiltinToolsMiddleware` takes `rooted=` for the same thing, which matters only to
  code that builds it itself.
- **Wording of your own that does not name `KINGFISHER_SESSION_ROOT` is followed by
  kingfisher's sentence on it** wherever `session_root` is set; `""` still says
  nothing.

## A preview shows a result's ends, and names only a file that is there, after #1048

- **A long result on one line is previewed by its start and its end.** The preview kept
  whole lines only, so minified JSON, or a result whose every line was wider than half
  the preview, showed the model `... [1 lines truncated] ...` and the path and nothing
  else. A line too long to show at all is now cut and marked `... [N characters
  truncated] ...`; results whose lines fit read as before.
- **A long result your backend would not keep is handed to the model whole.** It was
  previewed with a `full result:` line naming the file the save had just failed to
  write. A backend that refuses or raises on a save under `/scratchpad/tool_results/`
  now sends the model the whole result, and its row still says it was not kept.

## A lone `datazone=` name is refused like a listed one, after #1048

- **`source_ids: datazone=finance`, written without brackets, no longer loads.** The list
  form was refused and the lone name was not, so an agent written that way required a
  datazone through the one line that cannot say one, and only callers in `finance`
  reached it. `ToolSpec(tool, source_ids="datazone=finance")` took the same path. Write
  `datazone: finance` on a subagent, or `ToolSpec(tool, datazone="finance")`; an agent
  takes none.

## A datazone written `"*"` is refused, after #1048

- **`datazone: "*"` no longer loads.** It was read as a datazone named `*`, which no
  caller is in, so the subagent or tool was shut to everyone and access control was
  switched on; `seed` meanwhile took it for "any" and copied the file. Leave
  `datazone` out for any datazone, which is what `"*"` was meant to say. The same goes
  for `"datazone": "*"` in Python and `ToolSpec(..., datazone="*")`.

## A skill written bare and qualified is refused, after #1048

- **`skills: [audit, catalogue::audit]` no longer loads.** Both entries loaded and
  meant one skill, so the one saying no `source_ids` reached every caller the other
  kept out, with nothing in the access report. Startup now refuses the definition,
  naming both spellings, and `doctor` fails on its `skill entries` row; keep one entry,
  the one carrying the audience you mean.

## A helper may run your own `FilesystemMiddleware`, after #1048

- **A helper whose stack holds a middleware answering to `FilesystemMiddleware` now
  builds.** It failed on "Please remove duplicate middleware instances", because
  kingfisher put its own beside yours and a helper's stack, unlike every other, is never
  merged by name. Since #1033 a portable helper runs the agent's middleware line, so an
  agent naming one failed every turn that reached such a helper. Yours now takes the
  helper's first place, where deepagents puts it in every other stack, and kingfisher
  adds none beside it. It must still enforce `permissions` itself, as
  `docs/guides/middleware.md` says.

## A switch of model or endpoint sends no earlier thinking, after #1048

- **A reply's thinking goes back only to the endpoint and model that produced it.** A
  session moved to another model, or to another endpoint -- one renamed, or one whose
  `base_url` changed under the same name -- sends its earlier replies' text and tool
  calls as before, without their thinking. A MiniMax reply's thinking reached Claude
  signed by MiniMax, which Claude cannot check; between two models of one vendor the
  cost is the earlier reasoning, on that switch alone. A model you pass in rather than
  name in `models.yaml` is judged by its model name.
- **Each reply records who served it**, in `response_metadata["kingfisher_served_by"]`:
  the endpoint's name, its `base_url` and the model. Neither chat class sends it on, and
  the transcript does not keep it; the conversation kingfisher keeps between turns does.
- **`standing_middleware` takes `models=`**, the catalogue. It is not exported, so this
  matters only to a deployment that called it anyway.

## Kingfisher's shell exports `KINGFISHER_SESSION_ROOT`, after #1047

- **The agent is taught a different spelling for a session path in the shell.** It was
  told to drop a file-tool path's leading slash, `inputs/data.csv`; it is now told to
  put the session root in front of it, `"$KINGFISHER_SESSION_ROOT/inputs/data.csv"`,
  and to read it in a script as `os.environ["KINGFISHER_SESSION_ROOT"]`. That reaches
  the file after a `cd` or from a script run elsewhere, where the relative path missed.
  The shell still starts in the session root, so a relative path still works where
  nothing moved it. Anything comparing the prompt or `execute`'s description, or a
  recorded shell result's correction, against the old wording sees it change.
- **Kingfisher's own shell exports the variable**, the session folder's absolute path,
  under every `KINGFISHER_SHELL_SANDBOX` setting. A tool's `run` does not get it.
- **A shell of your own whose `ShellPrompt` says `starts_in_session=True`** now has a
  missed path answered with `$KINGFISHER_SESSION_ROOT`, so it must export that variable
  as its session folder too, or set `starts_in_session` false. A runner handed to
  `LocalSessions(runner=...)` is unchanged: it is described neutrally and not corrected.

## The step note leaves the cache breakpoint where it is read, after #1045

- **A call past 80% of a turn's steps now reads the cache the call before it wrote.**
  The step budget's note, sent last, took the conversation's breakpoint, so each such
  call paid to cache an entry no later call read. The breakpoint now goes on the last
  block the conversation keeps, and the same for a cut answer asked again; the count is
  still four with memory on.
- **deepagents' caching slot is kingfisher's on every graph that has one**, not only
  where `session_instructions=` is wired: a stack listing shows
  `PromptCachingMiddleware` there. A middleware of your own in that slot keeps it, as
  before, and is still refused beside `session_instructions=`.

## A helper summarizes, after #1044

- **A helper another subagent consults now runs deepagents' summarizer**, as the agent,
  each declared subagent and `general-purpose` already did. Its conversation was never
  summarized: a long job grew until the model refused the request, while its clearing
  mark and PDF allowance were sized as if a summarizer ran. It is now summarized where
  deepagents' own fires on the model it runs, and what it evicts goes to a history file
  of its own under `/scratchpad/conversation_history/`.
- **A summarizer the helper's definition names runs instead**, as in every other graph;
  a portable helper's comes from the agent's line. A middleware of yours on a helper that
  reads earlier messages may now find a summary where they were, as on any other graph.

## A refused request fixes nothing in its session, after #1043

- **A request refused at the build no longer pins its agent or its datazone.** Both
  were written before the build's refusals had run, so a session opened with
  `create=True` whose first request was refused there -- a stray `run_on`, say -- was
  fixed to that agent, and a refused finance request narrowed a session no zoned turn
  had run in, taking it from every caller in no datazone. Both are now written beside
  the inputs, once the build has passed and before any tool runs.
- **A backend refusing the upload leaves no `run_start` in your `RunEvents`.** The
  upload moved after the build in #913, which logged `run_start`, so that refusal left
  a turn start with no `run_end`. `run_start` is now the last thing setup does.

## A link where a kept record would be refuses the session, after #1042

- **A session with a link at `scratchpad/blobs` or `scratchpad/large_tool_results` no
  longer opens.** #1036 mounted both, and nothing makes either folder, so a link the
  shell left there rooted the next turn's route wherever it pointed: `read_file` read the
  host. `LocalSessions` and `backend_at` now refuse it, as they refuse a linked `memory`;
  remove the link to use the session. Nothing is deleted, since the link's target may be
  someone's data.
- **`Layout.unlinked_dirs` names the folders checked.** A backend of your own that mounts
  a route inside a session can hold its folder to the same rule by checking these.

## A stopped turn answers only with what the model said, after #1041

- **`RunResult.answer` of a turn that stopped is the model's words, or `""`.** A turn
  whose first model call failed (`model_unavailable`) answered with the caller's own
  message, kingfisher's lines after it included, and one stopped just after a tool ran,
  at `max_steps` or `model_unavailable`, answered with that tool's output. Each now
  answers with what the model last said, and `""` where it said nothing. A caller that
  showed a stopped turn's answer shows nothing where it showed the task back.
- **`kingfisher run` says so on stderr.** Over an empty answer the ending reads "it
  stopped before the model answered" in place of "the answer above is what was reached".

## A listing names only the folders that are there, after #1038

- **`ls` no longer names a route whose folder nothing has made.** #1036 mounted
  `/scratchpad/blobs/` and `/scratchpad/large_tool_results/`, and the listing named both
  although neither existed, so the model opening one was told `path_not_found`. If your
  own backend mounts a route whose folder is made later, the model will not see it until
  something writes there; `/skills/` and the rest are unaffected, since deepagents names
  every route at `/` itself.
- **`_listing` takes no routes.** It is private to `plugins.sessions.backend`, so this
  matters only to a deployment that called it anyway.
## Clearing counts as the summarizer does, after #1037

- **Clearing starts sooner on an Anthropic-format model.** It counted four characters a
  token; it now counts as the graph's summarizer does, which on `ChatAnthropic` --
  MiniMax-M3 and -M2.5 included -- is 3.3, scaled by up to a quarter more by the usage
  the provider last reported. The default mark is still 64,000, so a pass starts at
  between a sixth and a third fewer characters. A `clear_results_at` you set is read in
  the same tokens: raise it by that much to keep where it cleared.
- **A `token_counter` on your summarizer now moves clearing too.** Calibrated against
  your gateway, the trigger and the marks follow it together. `docs/guides/middleware.md`
  says what a counter costs.
- **`result_clearing` and `ResultClearingMiddleware` take `count=`**, a
  `SummarizerCount` from `summarizer_count(model, middleware)`. Neither is exported;
  code building either by hand passes the count of the summarizer that graph runs.

## The agent may not write a kept record, after #1036

- **`/scratchpad/conversation_history/`, `/scratchpad/blobs/` and
  `/scratchpad/large_tool_results/` are read-only to the agent**, as
  `/scratchpad/tool_results/` already was: the file tools refuse a write, an edit and a
  delete there, and so does an offered tool handed `runtime.context.backend`, which keeps
  the same rules. Reads are untouched, and the rest of the scratchpad stays the agent's.
  Nothing shipped wrote to those folders; a tool of your own that saved there needs
  another path, `/outputs/` or the scratchpad itself.
- **The middleware that keeps a record still writes.** The rules bind the tools, not a
  backend call, so deepagents' summarizer and its long-message eviction are unaffected,
  and so is your own middleware.
- **A session is made with `scratchpad/conversation_history/` in it**, and `backend_at`
  refuses a session directory without it, as it does for the folders it already required.
  A session made by an older kingfisher gets the folder from `ensure_session_layout`; one
  opened without it raises, naming it. The other two folders are not made, since nothing
  writes them.
- **`Layout` gains `kept_records`, `kept_record_routes` and `history`**, and
  `shell_read_only` now lists the kept records rather than only `saved_results`.
  `saved_results` is unchanged -- it is still the folder a ledger row names, which the
  unused results walk. A deployment that renamed its scratchpad or results leaf gets the
  new paths derived from its own names; the three deepagents leaves are fixed, as before.
- **Both fences refuse the shell the history too**, on macOS by the regex it writes for
  `.harness` and under bubblewrap by a read-only bind. Landlock still cannot, inside a
  scratchpad it grants whole, so no boundary is claimed there -- unchanged from the saved
  results.
- **The system prompt gains a clause**: the history is the model's to read and not to
  write. If you cache the prompt yourself, its text has changed.

## A deployment may refuse a graph's tools their runs, with a plugin, after #1034

- **`ScratchRunLimit` and `NoScratchRunLimit` are new on `kingfisher.plugins`**, and
  `Kingfisher` takes `scratch_run_limit=`, as `Plugins` does for the command: an object
  with `allows(name, kind) -> bool`, asked once per graph holding offered tools whether
  their `runtime.context.run` is bound. Left out, nothing changes. It can refuse a run
  kingfisher would bind, never bind one kingfisher refuses. `docs/guides/ports.md` has
  the section.
- **`standing_middleware` takes `name=`, and `ScratchRunsMiddleware` `limit_allows=`**,
  each with no default: the graph's name, as the limit is asked about it, and its
  answer. Pass the agent's name, empty for none; the subagent's; or `"general-purpose"`.
  Neither is exported; code importing them from `kingfisher.core` needs the keyword.

## A portable subagent runs the agent's middleware, after #1033

- **This changes what an existing deployment runs, with nothing written.** A portable
  subagent, a `SUBAGENTS` entry with no `build`, ran under kingfisher's standing
  middleware alone. It now runs the middleware the main agent's file names, in its order
  and with the settings written there for each, a summarizer included; a helper another
  subagent consults gets the agent's, not its summoner's. A subagent document, a YAML
  file, and a compiled one are unchanged; a `SUBAGENTS` entry with no `build` typed
  into your definitions folder is portable, and changes too.
- **To keep the old behaviour, wire a `SubagentMiddlewares` answering nothing**:
  `names(subagent, agent, middlewares)` returning `()`, passed as
  `Kingfisher(subagent_middlewares=...)` or `Plugins(subagent_middlewares=...)`.
  `SubagentMiddlewares` and the default, `AgentsMiddlewares`, are new on
  `kingfisher.plugins`; `docs/guides/ports.md` has the section.
- **A name it answers outside the agent's line is refused** with a `CapabilityError`
  when the agent is built, naming `SubagentMiddlewares`, as a definition naming one is.

## `AccessError` and `Kingfisher.access_report` are gone, after #1030

- **`from kingfisher import AccessError` fails.** Since the vocabulary is collected from
  the definitions, every refusal it made was of a caller named wrong, raised as
  `CallerError`, so the two names caught the same thing. Catch `CallerError`.
  `kingfisher run` prints such a refusal as `CallerError: ...`, where it said `access
  error: ...`; the exit code is still `2`.
- **`Kingfisher.access_report` is gone.** It was built at every start and read by
  nothing. What it said is `inventory(cfg).access_report`, the report `kingfisher list`
  prints.

## A subagent's results are cleared too, after #1029

- **A subagent's and `general-purpose`'s older results are cleared to handles, as the
  agent's are.** Once a subagent's own conversation passes its mark, its oldest recorded
  results, file reads and written text become handles saying where each still is: the
  file under its row to one holding `read_file`, the call to make again to any other. A
  middleware of yours on a subagent that reads earlier `ToolMessage`s may now find a
  handle where a result was. A helper a subagent consults clears too; a compiled
  subagent is untouched.
- **Each subagent clears by the mark beside the model it runs.** A subagent naming a
  model of its own takes that entry's `clear_results_at`, one naming none its
  summoner's, and `general-purpose` the agent's. A mark at or past where a subagent's
  own summarizer fires is now refused when the agent is built, naming the subagent;
  before, nothing cleared there for it to be wrong about.

## Text for one session is a plugin, after #1028

- **`SessionInstructions` is new on `kingfisher.plugins`**, and `Kingfisher` takes
  `session_instructions=`, as `Plugins` does for the command: an object with
  `text(cfg, session_id) -> str`, asked once per turn. Left out, nothing changes.
  `docs/guides/ports.md` has the section.
- **If you replace `AnthropicPromptCachingMiddleware` to send each session text after
  the cached part, drop the replacement and return that text from the plugin.** It is
  sent from the same slot, after the static prompt's breakpoint and before the memory
  block, with no breakpoint of its own, to every graph kingfisher builds. Keeping the
  replacement beside the plugin is refused with a `ConfigError` when the agent is
  built; without the plugin it is only warned about, as before.

## Sized by the summarizer each graph runs, after #1027

- **A summarizer of yours that fires sooner now shrinks what kingfisher keeps below
  it.** Where a definition names middleware answering to `SummarizationMiddleware`, the
  PDFs a turn may hold open and the default clearing mark are half of where *that*
  summarizer fires, not deepagents' own. On a model with no profile, one firing at
  100,000 tokens holds a turn to about 146 KB of PDF where 249 KB went before, and
  starts clearing at 50,000 tokens rather than 64,000. Each graph reads its own: a
  subagent the summarizer its definition names, `general-purpose` the agent's.
  `summarize-by-count` fires at deepagents' own size, so an agent naming only it sees
  no change.
- **A `clear_results_at` at or past that point is refused when the agent is built.** It
  was refused only past deepagents' own trigger, when the model was built, and one
  between the two never cleared anything. The error names the agent and the trigger.
- **A summarizer kingfisher cannot read is sized as deepagents' own**, as everything
  was before: a class that is neither deepagents' summarizer nor langchain's, or a
  trigger of message counts alone. The notice a replacement of deepagents' summarizer
  is built with now says so.
- **`high_mark` takes the trigger, not the model, and `summarizer_trigger` the graph's
  middleware too.** Neither is exported. Code importing them from `kingfisher.core`
  calls `high_mark(trigger, written, subject=...)`; `summarizer_trigger(model)` still
  reads deepagents' own, and `summarizer_trigger(model, middleware)` the one that runs.

## A deployment's say over a PDF is a plugin, after #1026

- **`PdfAttachments` and `ReturnedPdf` are new on `kingfisher.plugins`**, and
  `Kingfisher` takes `pdf_attachments=`, as `Plugins` does for the command. Left out,
  nothing changes: every PDF is judged by its size, as before. `docs/guides/ports.md`
  has the section.
- **If you copied `AttachmentsMiddleware`'s tally** — `_held`, `_asked_by`, `_passed`
  — to judge PDFs from a middleware of your own, move the judgement into the plugin. It
  is told the verdict, the bytes the turn already holds and its allowance, which is what
  those three computed. They stay private, and may change without a note here.
- **There is no page-limit setting.** A page limit is a few lines of your own in the
  plugin; the section's example counts pages with pypdf.
- **A PDF the plugin replaces is a call that succeeded**, recorded with an id. One
  kingfisher replaces with its own line is still a failed call with no row.

## A result's id is taken as its call starts, after #1025

- **Ids have gaps now.** A recorded call takes its id before it runs, so one that fails
  leaves a number no result has, and so does a `task` paused at a gate and run again on
  its resume. Nothing that reads ids should expect them to follow on one from the next,
  or read a missing one as a lost result. None is ever given to a second result.
- **A `task` answer is numbered before the work inside it**, not after, and a turn's
  rows in `.harness/ledger.jsonl` are in id order rather than the order results came
  back. A closing line may carry `"reserved"`, the turn's highest id where no row holds
  it.
- **A middleware may want `result_id`**, a function returning the id the call running
  now will be recorded under, or `None`. A deployment that numbered its own files to
  match kingfisher's can ask for this instead. `docs/guides/middleware.md` has where such
  a file may go.

## A request may carry a note for its turn, after #1024

- **`Request` has a `note` field**, text for that turn alone. It is sent right after
  the task in the turn's message and kept there, so later turns replay it as sent.
  Left empty, the message is exactly what it was. `docs/guides/formats.md` has the
  section.
- **If you add per-turn text yourself**, appended to the task or placed by a
  middleware of your own, `note` is the place for it. Moved out of the task, it leaves
  the `run_start` event, which logs the task alone.

## A subagent's calls name its model, and `extra` refuses a class's own names, after #1022

- **A `model_call` or `model_error` made by a subagent carries that subagent's
  `model` and `endpoint`**, where it runs a model of its own or one a request routed
  with `run_on`. Both were the main agent's, so a bill totalled by model priced a
  subagent's tokens on the main agent's. The other events keep the main agent's.
- **A `models.yaml` that loaded may now be refused at startup**, in `doctor` too: an
  `extra:` naming the chat class's own field or alias for a setting kingfisher fills
  in -- `openai_api_key`, `openai_api_base`, `model_name` or `request_timeout` on
  `openai_responses`, `anthropic_api_key`, `anthropic_api_url`, `model_name` or
  `default_request_timeout` on `anthropic`, and the like on a wire format of your own.
  Most were ignored without a word, so the model ran on the endpoint's key, URL and
  timeout regardless; the rest were refused only once a model was built. Delete the
  line, or write the value where the refusal says: the endpoint's `base_url` and `key`
  or `key_env`, or the entry's own `timeout_s` and `max_tokens`.

## Every tool result is saved in one folder, after #1018

- **`scratchpad/large_tool_results/` is gone.** A result too long to show the model
  whole is saved beside every other one, under `scratchpad/<tool_results>/`, and it is
  shown its head and tail with the last line naming the file. deepagents offloaded it
  before, to a folder kingfisher did not name. That offloading is off, but deepagents'
  summariser still writes there when it answers a call refused for length, which it
  does now only where clearing could not (*after #1056*). A leftover one is read only
  through the stub that names it.
- **The `offloads_route` and `offloads` properties left `Layout`**, and its
  `saved_results` holds one path rather than two. A deployment that read either to find
  a result should read `tool_results_route` instead, which has not moved.
- **`large_tool_results` is still a name a layout may not take.** deepagents'
  summariser writes it on a refusal for length, and a deployment that replaces
  `FilesystemMiddleware` can turn offloading back on; a layout holding the name would
  overwrite the folder either way.
- **If you replace `FilesystemMiddleware`**, leave `tool_token_limit_before_evict` unset
  or `None`. kingfisher saves every result itself, and a replacement that offloads
  writes a folder nothing names and no prompt sends the agent to. The warning such a
  replacement already prints now says so.
- **The prompt no longer teaches a second way to find a result.** It said to `glob` for
  the row's id and, for an offloaded one, to `grep` for the `[A-0042]` line the file
  ended in. Every file is named after its id now, so the `glob` is the only route; an
  agent holding `grep` but not `glob` is told to call the tool again, as before.


## A summarised conversation is kept summarised, after #1017

- **`.harness/transcript.jsonl` is the conversation as the model last saw it.** Once a
  turn ends summarised, it opens on the summary and holds only the messages after the
  summary's cut; the rest is in `scratchpad/conversation_history/`, which the summary
  names. Anything reading the transcript as every word said reads less after a summary.
- **`Message` has a `summary` field**, true only on that summary, and written as
  `"summary": true` in the transcript line.

## What becomes of an unused result is a plugin, after #1012

- **`UnusedResults`, `DeleteUnusedResults`, `UnusedFiles` and `UnusedFile` are new
  on `kingfisher.plugins`**, and `Kingfisher` takes `unused_results=`, as `Plugins`
  does for the command. Left out, nothing changes: every result file no row names is
  removed, as before. `docs/guides/ports.md` has the section.
- **A backend that raises while one is removed no longer fails the end of the turn.**
  It is logged as a warning naming the session, and the file is offered again next
  turn.
- **`sweep_results` takes `unused_results=` and `session_id=` as well.** The id is
  handed on as `UnusedFiles.session_id`, since a result's path repeats across sessions.

## Result files are swept after the transcript, after #1011

- **`keep_ledger` no longer sweeps and no longer takes `tool_results_route=`.** The sweep
  is `sweep_results(files, ledger, entries, tool_results_route=...)`, beside it in
  `kingfisher.core.session.ledger`, and runs once the turn's transcript is written.

## The shipped middleware is one summarizer, after #1009

- **`call-cap-strict`, `call-cap-generous` and `tool-note` are gone**, with the
  subagent `sweeper` that named two of them. `docs/guides/middleware.md` keeps the
  argument the caps made, under *A limit a definition can set is no limit*.
- **`compact` is `summarize-by-count`**: the class `SummarizeByCount`, in
  `assets/middlewares/summarize_by_count.py`. It now takes `messages`, the count it
  summarizes at, which defaults to sixty and which a definition may set under
  `settings:`.
- **A workspace that seeded them keeps its copies, and they still load.** Seeding
  again brings the new file and removes nothing, so delete `middlewares/call_cap.py`,
  `middlewares/tool_note.py`, `middlewares/compaction.py` and `subagents/sweeper.yaml`
  yourself, and change any definition naming `compact` to name `summarize-by-count`.
  A registry in your own program importing `CallCap`, `CallCapGenerous`, `ToolNote` or
  `Compact` from `assets.middlewares` needs the same change.

## A workspace tool is an offered tool, after #1006

A tool a deployment supplies itself is now called an *offered tool*, beside the offered
middleware a deployment makes available. Nothing behaves differently; these names moved.

- **`WorkspaceToolFailureMiddleware` is `OfferedToolFailureMiddleware`**, in
  `kingfisher.core.agent.middlewares.guarded_calls`.
- **`build_agent` and `builtin_tool_names` take `offered_tools=`** in place of
  `workspace_tools=`, both in `kingfisher.core.agent.assembly`.
- **`workspace_tool_names` is `offered_tool_names`**, in `kingfisher.core.agent.kinds.tools`,
  and `ToolSurface.granted_workspace` there is `ToolSurface.offered_grant`.
- **`Offering.workspace` is `Offering.offered`**, as a field and as a keyword, in
  `kingfisher.core.definitions.tools.spec`.
- **`interpreter` takes `offered=`** in place of `workspace=`, in
  `kingfisher.core.agent.interpreter`.
- **`kingfisher list` heads the section `offered tools — grant with tools: in an agent
  file`**, where it said `workspace tools`. A script reading the listing's text for that
  heading must look for the new one; `--json` is unchanged.
- **The refusal of a tool wearing a built-in's name reads `offered tool(s) … would replace
  a built-in`**, and `kingfisher doctor`'s warning reads `the offered tool catalogue did
  not load`.
- **The glossary's term is *Offered tool***, and the guides use it throughout.

## A workspace tool is handed no link, after #1003

- **A workspace tool's `path` that is or runs through a link is refused**, as a failed
  tool result reading "… is or runs through a link, and a tool is handed none", where
  it was handed the link's target whenever that stayed in the session. The shell can
  make a link, so `/scratchpad/link` pointing at `.harness/agent.yaml` handed a tool the
  pinned agent. The same holds on every route, `/skills/` included: name the file the
  link points to. A backend with its own `host_path` is not affected.

## A model call's cost in steps is counted off the agent's graph, after #1000

- **A subagent may make `KINGFISHER_RECURSION_LIMIT` ÷ the steps one of the agent's model
  calls costs**, where it was ÷ 3 whatever the stack. A call costs two steps and one more
  for each `before_model` or `after_model` hook on the agent's graph: three on the default
  stack, so 50 calls at the default limit as before; four with an approval gate; five
  with a gate and a middleware of yours holding a model hook, so 30. The agent's own
  note on what is left counts the same way.
- **`standing_middleware` takes `budget=`** in place of `step_limit=`: pass
  `StepBudget(cfg.recursion_limit)`, from `kingfisher.core.agent.middlewares.step_budget`,
  and call its `measure(graph)` once the agent's graph is compiled. Unmeasured, it
  assumes three steps a call.

## An overload inside a stream stops the turn, after #999

- **A turn can end with `stop_reason: model_unavailable` on an error Anthropic sends
  after a response has begun**: an `overloaded_error`, `api_error` or
  `rate_limit_error` that escaped `run` and `stream` as the SDK's `APIStatusError`
  with status 200. The `cut_short` event names the type and the provider's message.
  Any other type sent that way still raises.

## A provider's 4xx raises `ConfigError`, after #995

- **`Kingfisher.run` and `stream` raise `ConfigError` for a provider's 4xx**, as they
  already did for a 401: a 404 for a model name the endpoint does not serve, a 400 for a
  request it will not take. The message names the endpoint, its URL and the model, and
  the provider's error is its `__cause__`. These escaped as the SDK's own error, so an
  `except anthropic.NotFoundError` around a turn no longer fires; catch `ConfigError`,
  or read `__cause__`. A 429 and the 5xx range still end the turn as a stop, and
  anything else still raises as itself. `kingfisher run` reports it with exit 2.
- **`kingfisher run` prints only `RunResult.answer` on stdout**, once, at the end. Every
  token the agent streams goes to stderr with the rest of what you watch: with a
  streaming model, stdout had all of its prose, the narration before each tool call
  included, where the answer is only its last reply.

## Definitions refuse what would have loaded wrong, after #994

- **A key written twice in one YAML mapping is refused**, at any depth, in an agent or
  subagent file and in `source_ids.yaml`. YAML kept the last, so a second
  `source_ids:` replaced the first without a word. Delete the line you did not mean.
- **A module listing one subagent or middleware twice is refused** with "defined twice
  in this file", as a tool already was; the subagent's second entry used to replace
  the first.
- **A skills folder called `catalogue` is refused**: it is the label of the skills
  directly in the root, so its skills were described while the root's ran. Rename it.
- **`name`, `description` and `system_prompt` are refused as a list or a mapping**,
  which were stringified -- a list prompt reached the model as a Python repr.
- **`with_datazone(None, zone)` raises `CallerError`**, and so does a run, session or
  listing given a datazone and no source ids: the zone alone was read as a caller,
  slipping past the refusal of nobody named under a policy. A source id that is not a
  string, `[1]` or `[None]`, raises `CallerError` too, where it raised `TypeError`.

## A `Config`'s parts are on `kingfisher`, and wrong settings are refused as read, after #990

- **`from kingfisher import Endpoint, ModelProfile, Models`** names what a `Config`
  built in code is made of. `configuration.md` tells you to write
  `Endpoint(api_key=...)` for a key no file holds, but the three were only in
  `kingfisher.core.config`, which is private and may move. Import them from
  `kingfisher` instead.
- **An `extra:` in `models.yaml` naming a keyword kingfisher passes itself is refused at
  startup**: `model`, `base_url`, `api_key`, `timeout`, `max_tokens`, `max_retries`,
  `temperature`, `top_p`, and any the endpoint's wire format sets, such as
  `use_responses_api` on `openai_responses`. Such a file loaded, and then every build
  raised `TypeError: got multiple values for keyword argument`, in `doctor`, `list` and
  every turn. Write `timeout_s` and the others as the entry's own keys, and a key in the
  keys file or under `key_env`.
- **The limit settings refuse a value below their floor**, naming the setting, and
  `doctor` reports it as a configuration error: `KINGFISHER_EXECUTION_TIMEOUT_S`,
  `KINGFISHER_TURN_TIMEOUT_S`, `KINGFISHER_RECURSION_LIMIT` and
  `KINGFISHER_THREAD_POOL_SIZE` take 1 or more, `KINGFISHER_SESSION_TTL_S` and
  `KINGFISHER_SESSION_MAX_BYTES` 0 or more. An execution timeout of 0 passed `doctor`
  and then failed every session open.
- **A skills mount labelled `.` or `..` is refused**, as one containing `/` already was.
- **`Layout` refuses two names differing only in case**, such as `inputs="data"` and
  `outputs="DATA"`, which on macOS are one folder; a name that differs from a reserved
  one only in case, such as `Skills`; and a name ending in a newline.

## A request's endpoints hold the default model too, after #988

- **`Capabilities(endpoints=(...))` now refuses an agent that names no model** when the
  deployment's default resolves to an endpoint outside the list, and so does a built
  subagent naming none. Only a named model was checked, so naming none ran the default
  wherever it lives while naming the same model was refused. The refusal is the same
  `CapabilityError`, naming "the default model". If you restrict endpoints, include the
  default's, or have the agent name a model on one you list.
- **The `indistinct` event compares a subagent with the main agent's own model**, not
  the deployment's default, and says "the same host as the main agent's" where it said
  "the same host as the default". Only an agent naming a model of its own reports
  differently.

## The vocabulary is collected from the definitions, after #983

- **`source_ids.yaml` is read by nothing.** Delete it. The names a deployment uses are
  the ones its `source_ids:` lines, `ToolSpec`s and `skills:` entries write, and its
  datazones the ones its subagents and tools require. `KINGFISHER_SOURCE_IDS_FILE` is
  read by nothing either.
- **`from kingfisher import SourceIds` is gone**, with `Config(access=...)` and
  `Config.access_source`. The vocabulary is read off the definitions, so there is
  nothing for a deployment to build or hand in; `Kingfisher.vocabulary` holds what the
  walk found. #990 put the name on the front door for the field this removes.
- **One lock anywhere switches checking on.** A deployment that wrote `source_ids:`
  lines and no file ran them inert; now every call must pass `source_ids=` -- or
  `UNSCOPED`, to mean no caller -- and `--as` on the command line. With no lock anywhere
  nothing changes, and naming a caller is refused as before.
- **A misspelling is not refused.** `source_ids: [sales_bd]` starts, and locks its
  definition shut to `sales_db` callers. `kingfisher list` prints every name in use beside
  the definitions using it: read it after editing a lock.
- **A caller name or datazone no definition uses is accepted**, and opens nothing a lock
  shuts, where it used to be refused as unknown.
- **`AccessError` is raised only as `CallerError`.** With no file to break and no
  undeclared name to refuse, nothing of the deployment's own raises it; an
  `except AccessError` still catches every refusal of a caller named wrong.
- **`Config.access` and `Config.access_source` are gone**, and `Kingfisher.access` is
  `Kingfisher.vocabulary`, collected at construction.
- **`kingfisher list --json`** carries `"vocabulary": {"source_ids": {name: [who]},
  "datazones": {name: [who]}}` in place of `"access"`, and the origins no longer have a
  `source_ids` entry.

## A caller named wrong raises `CallerError`, after #980

- **`from kingfisher import CallerError`** names what a call raises when it says who
  is calling in a way the deployment cannot take: a source id or datazone
  `source_ids.yaml` does not define, a bare string, or nobody where a policy is in
  force. These raised `AccessError`, which is also what a broken
  `source_ids.yaml`, or a definition naming an undeclared source id, raises at
  startup, so a caller could not catch its own mistake alone.
- **`CallerError` is an `AccessError`**, so an `except AccessError` still catches
  both. To answer a caller's mistake differently from the deployment's, catch
  `CallerError` first. `kingfisher run --as` still reports either with exit 2.

## `ShellSettings` refuses a `path_extra` entry that is not absolute, after #978

- **`ShellSettings(path_extra=(...))` raises `ConfigError`** for an entry that is not
  an absolute path, `""` and `"."` among them, and so does `LocalSessions()` reading
  one from `KINGFISHER_SHELL_PATH_EXTRA`. Such an entry resolved against the server's
  working directory, which the shell's fence then let it read. Empty parts of the
  variable, as `a::b` leaves, are still dropped. If you passed a relative directory,
  pass it absolute.

## A session stays claimed for a shell command's bound too, after #977

- **`Config.claim_stale_after` grew, and nothing you wrote has to change.** It was the
  turn deadline plus the longest model timeout, and it is now the turn deadline plus the
  longest bound on one superstep — whichever of `execution_timeout_s` and the models'
  `timeout_s` is larger. At the defaults, where both are 120s, the number is the same
  3,720s it was.
- **If you raised `KINGFISHER_EXECUTION_TIMEOUT_S`** — for a build, a test suite,
  anything a shell command may take minutes over — a session now stays claimed longer
  after a turn dies, by however much that bound exceeds your longest model timeout. That
  is the fix: a turn out of time finishes the step it is inside before it stops, so the
  old window let a second caller take a session whose turn was still running. Measured,
  a 6s command under a 1s turn and a 1s model timeout let one in 3.0s into a turn that
  ran to 6.0s.
- **A backend that implements `claim` reads the number it is handed**, as before. If
  yours derives its own staleness instead of using `stale_after`, derive it the same
  way or it keeps the old overlap.

## A source id stands only for itself, after #972

- **`source_ids.yaml` lists names and nothing else**: `source_ids: [sales_db, audit_log,
  pii]`, with `datazones:` as before. A name written with a body -- `warehouse:
  [sales_db, audit_log]`, `sales_db_pii: {sales_db, pii}`, or the mapping form
  `sales_db:` -- is refused at startup, saying where each went. So is a name listed
  twice, as a datazone listed twice already was.
- **A role that covered others is the caller's to spell out.** A caller you sent as
  `warehouse` now sends `["sales_db", "audit_log"]`, or `--as sales_db,audit_log`, from
  the code that decides who your callers are.
- **A named requirement is written where it is needed**, as the set it named:
  `source_ids: [{sales_db, pii}]` in each definition that named `sales_db_pii`, or
  `ToolSpec(tool, source_ids=[{"sales_db", "pii"}])` in a tool's file.
- **`kingfisher list --json`** carries `"access": {"names": [...]}`: a sorted list, with
  no `requires` and no mapping of each name to what it covered.
- **A hand-built `Config(access=SourceIds(...))`** passes `names` as a set of names;
  `compounds=` is gone.

## `InputsError` is on `kingfisher`, after #970

- **`from kingfisher import InputsError`** names what `Kingfisher.run`, `stream`,
  `arun` and `astream` raise when `Request.inputs` names a file that is not there, one
  with no filename, or two files under one filename. It was only in
  `kingfisher.core.session.files`, which is private and may move, so a caller could
  catch it only as `ValueError`, beside any bug. It is still a `ValueError`; if you
  imported it from there, import it from `kingfisher` instead.

## `KINDS` and `STOP_REASONS` are on `kingfisher`, after #962

- **`from kingfisher import KINDS, STOP_REASONS`** gives every value `RunEvent.kind`
  and `RunResult.stop_reason` can hold. They were only in `kingfisher.core.result`,
  which is private and may move; if you imported them from there, import them from
  `kingfisher` instead.
- **Both lists grow.** A value you do not know is one to ignore rather than fail on,
  and `RunResult.completed` is the question to ask about a turn finishing.

## `UnsafeReferenceError` leaves `kingfisher`, after #955

- **`from kingfisher import UnsafeReferenceError` fails.** Nothing raised it at a
  caller: a tool handed a path its turn may not reach gets the refusal as a failed
  tool result the model corrects from, as with `HostPathError`, so an `except` naming
  it never fired. Delete the `except`. The class is now
  `kingfisher.core.agent.host_paths.UnsafeReferenceError`, which may move.
- **`kingfisher run` with two `--input`s of one filename exits `2`**, saying
  `InputsError: <name>: supplied twice`. It printed a traceback and exited `1`, the
  code for a turn that ran and stopped at a bound.

## `http_fetch` refuses a body that does not read as text, after #942

- **A body more than a quarter unreadable comes back as a refusal** naming the share
  and the declared type: `refused: image/png: 12642 of the 20488 characters at <url>
  do not read as text -- ask for a URL that answers text, which is what this tool
  answers with`. Measured, a PNG had been answered as 20,000 characters of which
  12,283 were the replacement character and most of the rest control codes, and a PDF
  the same. If you call this tool on anything but a text URL, you now get a refusal
  where you got mojibake.
- **The declared type does not decide it.** Text served as `application/octet-stream`
  is answered exactly as before, measuring 0.0% unreadable; a body declaring
  `text/plain; charset=utf-8` whose bytes are really UTF-16 is refused, at 55.2%.
- **A page the wrong encoding only dents is still answered.** French prose written in
  Latin-1 and declared UTF-8 measures 10.3% and comes back as it did, accents replaced.
- **A content type the server invented is not printed back**: only one shaped like
  `name/name`, at most 40 characters either side, reaches the refusal.

## A session keeps the datazone of its first zoned turn, after #936

- **A session a turn in a datazone ran in is reached only from that datazone.** Reading
  it -- `session`, `sessions`, `pending`, `artifact` -- and carrying it on both answer
  as for a session that is not there, to a caller in no datazone or another one.
  `UNSCOPED` still reaches it. A session no zoned turn ran in is reached from every
  datazone, as before.
- **`Kingfisher.session`, `asession`, `sessions` and `asessions` take `datazone=`**,
  beside `source_ids=`, as `run` and `stream` already did. A finance caller reading a
  session a finance turn made has to pass it.
- **`kingfisher artifact` takes `--datazone`**, and `decide` with no answer now passes
  its `--datazone` to the pending calls it lists.
- **A session from before this keeps no datazone**, whatever turns ran in it, and stays
  reached from every datazone until its next zoned turn pins one.

## `http_fetch` says where it cut a page, after #935

- **A cut answer ends in a line naming the bound that cut it**, where it used to end
  mid-page with nothing said: `-- cut at 20000 characters, which is as much as one
  answer carries`. Measured, 200,000 bytes and 20,000 bytes came back as the same
  20,000 characters, so a caller could not tell a page it had all of from a tenth of
  one. If you parse this answer, the last line may now be that note.
- **The note is inside the 20,000 characters, not added past them**, because that
  number is what the docstring promises and what a caller plans around. A cut answer
  therefore holds slightly less of the page than it did.
- **A page whose encoding spends more than four bytes a character says so differently**
  -- `-- cut at 80000 bytes, which is as much as one fetch reads` -- and comes back
  under 20,000 characters. `iso-2022-jp` shifts in and out of each run, nine bytes for
  two characters, so 180,000 bytes of it answered 17,779.
- **The replacement character a cut mid-character invented is no longer in the answer.**
  `errors="replace"` wrote one the page never sent, and a caller read it as the page's
  own corruption.

## Both CSV tools stop at the columns an answer carries, after #927

- **`csv_profile` profiles the first 200 columns, and says so**, where it wrote a line
  for every column the file had. Measured: a 10 MB header of 5,242,880 columns answered
  334,433,239 characters and peaked at 1,833 MB resident, out of a tool whose docstring
  says the answer does not grow with the file; a 4,000-column file answered 218,913. The
  first line already carries the file's own column count, and the note beside it now
  says how many were read -- `250 columns, 2 rows (first 200 columns profiled)`.
- **`csv_columns` stops at the same 200 names**, with a last line reading `-- first 200
  of 5242880 columns`. An answer of one name a line cannot say it was cut any other
  way, and the same header had been answered back whole: 10,485,759 characters.
- **A column name longer than 100 characters is cut**, with what was cut said in its
  place: `xxx...(+50 characters)`. The CSV reader parses a cell up to 131,072
  characters and every one of them reached the answer, so 76 columns were 9,959,656 of
  it. If you parse these answers, a name you match on may now be a prefix of the file's.
- **Only the columns profiled are gathered**, so a file wider than the cap no longer
  costs a list per column. Nothing about a file inside the caps changed: the same
  5-column file answers the same 281 characters it did.

## `sql_query` refuses a row it cannot carry, after #918

- **A `SELECT` whose single row passes the answer cap is refused**, with the width in
  the message, where it used to be answered in full under a note claiming it had
  stopped at the cap. Measured: 20 columns of 100,000 characters answered 2,000,225
  characters, and 2,000 columns answered 400,011,025 — on the turn's own thread, in
  kingfisher's process. The remedy is in the message: select fewer columns, or shorten
  them with `substr`.
- **The cut note counts the rows the answer actually holds.** It counted the row that
  passed the cap among them, so a reader parsing the CSV found one row fewer than the
  note claimed.
- **Column names past the cap are refused too**, since the header is written before any
  row: `AS "<150,000 characters>"` is a column name.

If you copied `sql_query.py` into your own catalogue, these are three edits to the copy;
`kingfisher seed --all` takes the shipped one again.

## `seed` reads an audience written in Python, after #917

- **`kingfisher seed` no longer copies `subagents/quarters.py` or `tools/sql_query.py`
  by default.** Both say who reaches them, in Python, which seeding could not see: a
  `datazone:` was invisible in either format, and a definition declared in a module was
  never read at all. A deployment that has adopted source ids and seeded one of these
  had `kingfisher list` and `doctor` failing on a name it had never been told to declare.

  They are reported like every other skipped definition, and `kingfisher seed --all`
  still takes them. Nothing you have already seeded changes.
- **The declaration `seed` prints now has both lines of `source_ids.yaml`**, a
  `datazones:` beside the `source_ids:`, each only where something needs it.
- **The remedy sentence follows what the file asked for**: `Declare the datazone in
  source_ids.yaml` where that is what it named, and `Declare them` where it named both.
  A tool package naming an audience is left behind whole, folder and all, rather than
  copied with the module that names it removed.

## A claim answers a token, and a release names it, after #916

- **`Sessions.claim` returns a token, or `None`, instead of `True` or `False`.** A
  `Sessions` of your own returns a string naming this taker where it returned `True`,
  and `None` where it returned `False`. `aclaim` changes the same way.
- **`Sessions.release(cfg, session_id, token, /)` takes that token**, and gives back the
  claim only if it is the one the token took; anything else is a no-op. `arelease`
  changes the same way. A release that ignores the token fails
  `a_claim_is_released_only_by_its_token` and
  `a_late_release_leaves_the_claim_that_took_over` in `tests/checks/sessions.py`.
- **A takeover must have one winner.** Two callers that judge one claim stale at once
  must not both take it, which delete-then-create allows. `LocalSessions` renames the
  stale claim aside under a name only that claim has; a lock with compare-and-set does
  it directly.
- **A claim an older kingfisher took** carries no token. A new one never releases it,
  and takes it over once it is older than `claim_stale_after`, as any dead turn's.

## A compiled subagent is handed none of the gated tools, after #907

- **A tool the agent gates with `interrupt_on` is kept out of what a compiled
  subagent's `build` receives.** deepagents hands a graph it did not build none of the
  parent's gates, so a call there met nothing and ran unapproved. The subagent calling
  it now gets `Error: <name> is not a valid tool, try one of [...]`, which ends that
  call and not the turn — the same answer `eval` gives a program that asks for a gated
  tool.

  A compiled subagent that needs a tool the agent gates needs its own copy of it, in
  its folder and under another name; otherwise the gate has to go. What you cannot have
  is the gate and the call, because nothing in that graph can pause.
- **`kingfisher list` prints what each agent stops on**, as an `interrupt_on` line under
  the agent, and `--json` carries it as `agent_gates`. A scoped listing filters it the
  way it filters the tools line, so a gated tool a caller's own locks shut out is not
  named under an agent they can open.

## A gate names the tool a call carries, after #903

- **`interrupt_on` no longer takes a `where::what` reference.** An agent file gating
  `vendor_a.py::fetch` is refused at the read, and the message names what to write:

  ```
  operator.yaml: interrupt_on names vendor_a.py::fetch by file, and a gate is keyed by
  the name a call carries -- write fetch. A call carries the name alone, so the gate
  stops every tool answering to it, wherever each one is defined.
  ```

  Nothing is lost by the refusal: that spelling built and then gated nothing, because
  deepagents keys an interrupt by the name on the call. The bare name is what to write,
  where it used to be refused as a name nothing answered to, and it stops a call on
  every tool of that name.
- **A subagent's own bundled tool can be gated**, by its name. No spelling of one was
  accepted before, in the one graph it exists in.
- **A gate on a name only a compiled subagent's folder holds is refused**: deepagents
  hands a graph it did not build no gates at all, so that call would run unapproved.

## A definition naming skills holds `read_file`, after #877

- **A file whose `skills:` names anything is refused at startup unless its
  `builtin_tools` holds `read_file`**, the tool a skill is opened with. That covers an
  agent, a subagent and a Python subagent's portable entry, and names, `["*"]` and
  `source: bundled` entries alike, whether or not `KINGFISHER_SKILLS_ENABLED` is on:

  ```
  redactor.yaml: skills names redaction, and builtin_tools leaves out 'read_file', the
  tool a skill is opened with. Naming one does not grant it, so every time the model
  opened a skill it would be refused. Add read_file to builtin_tools, or write
  builtin_tools: ['*'] for every built-in
  ```

  Add `read_file` to `builtin_tools`, write `builtin_tools: ["*"]`, or drop the skills
  and put what they say in the prompt. A `SubAgent` taken bare from a package has no
  `builtin_tools`, so wrap it: `{**spec, "builtin_tools": ["read_file", "ls"]}`.
- **A request whose `Capabilities.builtin_tools` leaves out `read_file` is told of no
  skills**: no skills index, no skills section in the prompt and no shell paragraph on
  skills, for the agent and for each subagent, its own skills included. The run no
  longer reports skills as withheld from such a request.
- **The shipped `redactor` has no skill.** Its procedure is in its `system_prompt` and
  `subagents/redactor/skills/` is gone, since it holds no `read_file` on purpose. A
  workspace seeded from `assets/` keeps the old `redactor.yaml`, now refused, and the old
  skill folder, which the new file does not list and which is refused too. Seeding copies
  and never deletes, so delete `subagents/redactor/skills/` from the definitions folder,
  then run `kingfisher seed --all`. Carry across any edits to the seeded copies first,
  since seeding overwrites them.

## `kingfisher list` shows what each definition holds, and `--json` writes a grant as an object, after #873

- **`agent_subagents` maps each agent to `{"every": ..., "names": [...]}`**, not to a
  list. `names` is the list it used to hold, and `every` is `true` where the file wrote
  `subagents: ["*"]`, which a bare list could not say. Read
  `document["agent_subagents"]["analyst"]["names"]` where a script read
  `document["agent_subagents"]["analyst"]`. The old shape is not kept beside it.
- **Four keys are new, in the same shape:** `agent_tools`, `agent_builtin_tools`,
  `subagent_tools` and `subagent_builtin_tools`. Every agent and every subagent the
  listing shows has an entry in each, `{"every": false, "names": []}` for a field left out.
  A subagent's star has `every: true` and `names` holding only the subagent's own tools,
  because the rest is whatever the calling agent holds.
- **The text form prints `tools:` and `builtin tools:` lines** under each agent and each
  subagent. An agent's `subagents:` line written `["*"]` reads `* — today auditor,
  quarters` instead of the names alone.
- **`Inventory.agent_subagents` holds a `Grant` per agent**, `every` and `names`, where it
  held a tuple of names, and the four new fields hold the same.

## A tool's lock is in its file, a subagent's on its own line, and only a skill's on an entry, after #868

- **A `tools:` entry may no longer say who may use the tool.** `{name: sql_query,
  source_ids: [A]}`, in an agent, a subagent or a Python subagent's `tools`, is refused
  at load. Write the lock in the tool's file, `TOOLS = [ToolSpec(sql_query,
  source_ids=["A"])]`, and the entry as `- sql_query`. The lock then holds in every agent
  granting the tool. `{name: probe, source: bundled}` still lists a subagent's own tool.
- **A `subagents:` entry may no longer say who reaches the subagent.** `{name: auditor,
  source_ids: [A]}` is refused, and so is a long entry with nothing beside its name.
  Write `- auditor`, and narrow the subagent's own `source_ids:` line if it needs it.
- **A Python-declared subagent's `tools` is a list of names.** The mapping
  `{"sql_query": {"source_ids": ["A"]}}` is refused: write `["sql_query"]` and lock the
  tool in its file.
- **What this gives up is one tool, or one subagent, locked differently in two
  agents.** An agent still decides what it holds by listing it, so leave a tool or a
  subagent off the agents that should not hold it.
- **A `skills:` entry keeps its long form**, `{name: tabular-qa, source_ids: [A]}`, since
  a skill's own file is `SKILL.md`, which the model reads whole and a deployment may not
  own.
- **`kingfisher list` rolls up skills only.** The roll-ups by tool and by subagent are
  gone, a tool's lock stays a line of its own, `tool sql_query  [sales_db]`, and a
  definition in `--json`'s `audiences` carries a `skills` key and never `tools` or
  `subagents`. The startup report of an entry narrowing past its definition names
  skills entries only.
- **A result's ledger stamp is the definition's own audience joined with the tool's
  lock.** An entry's audience used to stand in for the definition's.
- **The shipped `analyst` and `auditor` no longer list `http_fetch`, and `analyst`
  names `auditor` bare**, so a caller holding only `audit_log` now reaches `auditor`
  through `analyst`. `sales_db_pii` stays in `source_ids.yaml` as the example of a
  requirement, named by no shipped definition.

## A tool field left out grants nothing, after #867

- **Leaving out `tools:` or `builtin_tools:` grants none**, as leaving out `skills:`,
  `subagents:` or `middlewares:` already did; `["*"]` is all. In every agent and subagent
  file that leaves either line out, write `tools: ["*"]` or `builtin_tools: ["*"]` to keep
  what it held, or name the tools it should hold.
- **A file naming `subagents:` with `builtin_tools` left out is refused at startup**, since
  it holds no `task`. Those show up loudly; the rest run with fewer tools, quietly.
- **In Python `SUBAGENTS`**, a portable entry gets `"builtin_tools": ["*"]` and a `build`
  entry `"tools": ["*"]` to keep what it held. A spec typed to deepagents' `SubAgent` has
  no word for built-ins, so wrap it: `{**spec, "builtin_tools": ["*"]}`.
- **A caller's `Capabilities` are unchanged**: unset still means no narrowing.

## `kingfisher.tool` is gone: a tool file writes `ToolSpec`, after #866

- **`kingfisher.tool(fn, source_ids=..., datazone=...)` is removed.** Write
  `ToolSpec(fn, source_ids=..., datazone=...)` in `TOOLS` instead, with
  `from kingfisher import ToolSpec`. It holds any tool, a `@tool` object or a `BaseTool`
  instance as well as a plain function, and a Python subagent's carried `tools` take it
  too. Left out, `source_ids` is `["*"]`, which admits whoever the granting agent admits,
  as before.
- **A plain function in a `ToolSpec` stays a plain function** unless it is renamed.
  `kingfisher.tool` returned a `StructuredTool`, so code of yours that called `.invoke`
  or read `.name` on what it returned calls the function instead.
- **`name=` and `description=` are applied when the definitions are read**, to a copy.
  A tool whose class computes either one is refused at startup. `args_schema=` has no
  counterpart: give a `@tool` or a `BaseTool` subclass its schema, and wrap that.

## A turn's budget is said near its end, and a subagent is held to it, after #861

- **From 80% of a turn's steps, each model call ends with a note** saying about how many
  calls are left, or that this one is the last. It is never stored, so no transcript or
  event carries it; a deployment's middleware reading the model's request sees it.
- **A subagent may make `KINGFISHER_RECURSION_LIMIT` ÷ 3 model calls in a turn**, 50 at
  the default, the agent's own budget. It was bounded only by the turn's time limit. It
  is warned the same way, and a subagent still asking for tools on its last allowed call
  hands back its text headed "[Stopped: this subagent reached its limit of N model
  calls…]". The turn goes on.
- **`standing_middleware` takes `step_limit=`**, with no default: pass
  `cfg.recursion_limit`.

## `grep` searches each string of `a|b`, after #858

- **A `grep` pattern of non-empty strings joined by `|` is searched for each string**,
  literally, and answered once with each string's matches under its own line. Every
  graph's model is told so. A pattern with an empty part is searched as written.

## `read_file` reads 1,000 lines unless told otherwise, after #856

- **A `read_file` call naming no `limit` reads up to 1,000 lines**, where deepagents
  reads 100, and every graph's model is told so and shown 1,000 as the default. A limit
  the model names is unchanged. A deployment's middleware reading `read_file`'s
  arguments sees `limit` filled in.

## A model that cannot answer now, after #853

- **A turn can end with `stop_reason: model_unavailable`.** The provider could not serve
  a model call -- a 429, a 5xx, a timeout, a dropped connection -- which escaped `run`
  and `stream` as the SDK's own exception before. `completed` is false, the `cut_short`
  event carries the status and the provider's message, and `kingfisher run` exits 1. A
  caller switching on `stop_reason` meets a value it has not seen.
- **A subagent whose model cannot answer no longer ends the turn.** Its `task` call comes
  back to the parent as a failed tool result, and the parent carries on.

## The backend kit and its check take the layout, after #852

- **`unrouted_denials(backend, layout)`** takes the `Layout` it checks against, with no
  default: left out, it checked the shipped layout's paths, the wrong ones for a renamed
  deployment. Pass `cfg.layout`.
- **Each check in `tests/checks/backend.py` takes a `make` returning `(cfg, backend)`**,
  as the sessions kit's do, and reads the folders from `cfg.layout`. `route_coverage`
  no longer takes `scopes`. A copy of the kit wants the same change.

## The plugin checks are named for what they answer, after #850

- **`not_executing` is `why_no_shell`, and `uncovered` is `unrouted_denials`**, from
  `kingfisher.plugins`. They answer the same questions; the old names are gone.
- **`Definitions.skill_mounts()` and `skill_sources()` return named tuples**,
  `SkillMount(route, directory)` and `SkillSource(route, folder, source)`. Unpacking them
  as pairs and triples still works.
- **The sessions kit in `tests/checks/sessions.py` reads `cfg.layout`**, so a copy of it
  holds a deployment that renamed its folders to its own names.

## A cut answer is asked for again, after #832

- **A turn's graph is streamed with `custom` among its modes** as well as `updates`,
  `values` and `messages`. A graph of your own, passed as `graph=`, is driven that way
  too; a langgraph graph streams whatever its nodes write there, and kingfisher ignores
  what it does not recognise.
- **A `model_call` event can describe a reply the conversation never holds**: a final
  answer cut off at the output cap, which kingfisher asked for again. It carries
  `cut_off` and the call's usage, and no tools.

## A reply cut off at the output cap, after #830

- **A turn can end with `stop_reason: max_tokens`.** The agent's last reply stopped at
  its model's `max_tokens`, so the answer is cut off. `completed` is false, so
  `run(delete_session=True)` keeps the session, and `kingfisher run` exits 1 as it does
  for `max_steps`. A caller switching on `stop_reason` meets a value it has not seen.
- **`RunEvent` has `cut_off`**, true on a `model_call` whose reply was cut, and the
  `model_call` run event carries it as well.
- **`tool_guards` takes `subagent=`**, with no default: what it does with an agent it
  stops is the one way the agent's guards and a subagent's differ.

## Sessions, plugins and instructions, after #784

The core-and-plugins work renamed what a deployment names and moved what the core does
not read out of `Config`. Every change refuses the old spelling rather than reading it.

| Before | Now |
|---|---|
| `SessionBackends`, `DefaultBackends`, `default_backends` | `Sessions`, `LocalSessions`, `LocalSessions()` |
| `backends=` on `Kingfisher`, `run()` and `stream()` | `sessions=`, required on all three, with a graph or without |
| `claim(name, ...)`, `release(name)`, `held(name, ...)` on the backend `open` returns | `claim(cfg, session_id, ...)`, `release(cfg, session_id)`, `held(cfg, session_id, ...)` on your `Sessions`, one lock per session |
| `KINGFISHER_SESSION_BACKENDS_FACTORY` | `KINGFISHER_SESSIONS` |
| No way to hand the command its run events, conversation store or middleware | `KINGFISHER_PLUGINS`, since removed: build `Kingfisher` in your own code instead |
| `Adapter`, `ADAPTERS`, `Endpoint.adapter`, `KINGFISHER_ADAPTERS_FACTORY` | `WireFormat`, `WIRE_FORMATS`, `Endpoint.wire_format`, `KINGFISHER_WIRE_FORMATS` |
| `Config.deployment_prompt`, and `PROMPT.md` in the workspace | `INSTRUCTIONS.md` beside the definitions, or `instructions=` on `Kingfisher`: an object with `text(cfg) -> str` |
| The repository Protocols in `core/interfaces.py` | Gone. Definitions are read from a directory; stage yours into one |
| `Config.shell_sandbox`, `Config.shell_path_extra` | `LocalSessions(shell=ShellSettings(sandbox=..., path_extra=(...)))`, with `ShellSettings` from `kingfisher.plugins`. `LocalSessions()` reads `KINGFISHER_SHELL_SANDBOX` and `KINGFISHER_SHELL_PATH_EXTRA` itself, so a deployment that sets them changes nothing |
| `Config.sessions_factory`, `Config.plugins_factory` | Gone: only the command read them, and it reads `KINGFISHER_SESSIONS` and `KINGFISHER_PLUGINS` itself |
| `inventory(cfg)` answering `<supplied>` where `KINGFISHER_SESSIONS` was set | `inventory(cfg, sessions=...)`: the origins line asks the sessions it is handed, and with none answers the workspace's own |
| `catalogue=` and `grants=` on `Kingfisher` | `Config.definitions`, pointed at the folder you staged, and `Config.grants` |
| `COMMAND_RUNNER_CONTRACT`, `BACKEND_CONTRACT`, `SESSION_BACKENDS_CONTRACT` from `kingfisher` | Gone from the package. The same checks are in this repository's `tests/checks/`, to copy; the promises they hold are on each interface's docstring |
| `kf.pending(id)`, `kf.artifact(id, name)`, `kf.files_for(id)`, `kf.session_size(id)`, `kf.delete_session(id)` and their `a` twins; `SessionInfo` | On the `Session` that `kf.session(id, source_ids=...)` hands out: `.pending()`, `.artifact(name)`, `.files()`, `.size()` and `.delete()`, each with an `a` twin. `kf.session` answers `None` for a session that is not there or not this caller's, and `create=True` makes one, which is what `files_for` did. `kf.sessions(source_ids=...)` lists only what a caller reaches. `Session` replaces `SessionInfo`, with the same `id` and `last_used` |
| `Kingfisher.held_for`, `Kingfisher.agent_named` | Private: they were the service's own helpers |
| `threads=` on `Kingfisher`, `checkpointer=` on `run()` and `stream()`, `threads` on the command's plugin record, `SweepResult.orphans` | Gone, with nothing in their place: drop the argument. The conversation is the session's transcript, and every turn runs on a store of kingfisher's own that holds nothing after it. A store of your own showed the model every earlier exchange twice, crashed a turn that stopped for approval unless it was an `InMemorySaver`, and on a shared one copied every session into the paused one's folder |
| `LocalSessions`, `backend_at`, `Plugins`, `ShellPrompt`, `CommandResult`, `HostPathError` and `WireFormat` from `kingfisher` | From `kingfisher.plugins`, the address for writing a plugin. `Sessions`, `RunEvents`, `Instructions`, `CommandRunner`, `JsonlRunEvents`, `InstructionsFile` and `WIRE_FORMATS` are public there too, where they were not public anywhere |

## deepagents' host paths only where they are this host's, after #760

- **deepagents' "Shell paths vs. virtual paths" section is removed where the shell does
  not run on this host**: for a runner whose `local` is false, and for a sandbox of your
  own running `execute`. It listed each routed folder's path on this machine. Say what
  your shell sees in its `ShellPrompt`; nothing else now speaks for it.
- **`tool_guards` takes the turn's backend** in place of `shell=`, and reads what it
  needs off it.

## The shell describes itself, after #759

- **A shell kingfisher does not run is described neutrally.** The prompt and
  `execute`'s description told every agent that the shell runs on the host in the
  session root, with `$TMPDIR` the scratchpad and `$KINGFISHER_SKILLS` the catalogue.
  That is told now only of kingfisher's own shell, which `LocalSessions` builds. A
  deployment with `LocalSessions(runner=...)`, or with a sandbox of its own running
  `execute`, gets wording that claims none of it, and no correction when a command
  misses a file-tool path.
- **Say what yours sees with a `ShellPrompt`**, from `kingfisher`: beside the runner as
  `LocalSessions(runner=..., shell_prompt=...)`, or as a `shell_prompt` attribute on
  your sandbox. `ports.md` has its three parts and who reads each. Passing one without
  a runner is refused.
- **`render_system_prompt` and `system_prompt` take `shell=`**, and without it describe a
  shell that said nothing. `shell_paths.RULE` is gone; `execute_line(kingfishers_shell())`
  in `kingfisher.core.agent.prompting` is the same line.

## The session is named in the request, after #739

- **`KINGFISHER_SESSION_ID` is gone, and refused at startup if still set.** A request
  names its session -- `kingfisher run --session ID`, `Request(session_id=...)` -- and
  one naming none runs in `default`, at `sessions/default/`. Delete the line from
  `.env`; a deployment that set it to keep one conversation gets the same from
  `default`, or names its id on every request.
- **A request naming an id nobody has used starts that session**, where it was refused
  as one nobody issued. Kingfisher no longer issues ids, so a service must derive the
  ids it sends and never forward a user's. The access policy still stops a caller at a
  session whose pinned agent it does not reach.
- **A request naming no session no longer starts a new one each time.** Every such
  request carries on `default`. A caller that wanted a fresh session per call names a
  fresh id.
- **`files_for` makes a session no turn has made yet**, so inputs can be placed before
  the first turn, and `files=` on a request naming none is accepted as `default`'s.
- **Reading a session nobody has made still answers "no session" and makes nothing**:
  `pending`, `artifact` and `decide`, and `delete_session` does nothing. The message is
  `no session '<id>'`.
- **An id may not start with `.`**. It is refused with `UnknownSessionError` ("cannot
  name a session"), and a dot-named folder under `sessions/` is not listed.
- **In Python**, `Config.session_id` is gone, `REMOVED_STORE_SETTINGS` is
  `REMOVED_SETTINGS` (a mapping from each name to what replaces it),
  `is_one_path_segment` is `names_a_session`, `session_dir` takes no `only=`, and
  `LocalSessionDirs.used_at` is gone. `DEFAULT_SESSION` names the default.

## Every session in a folder of its own, after #738

*The setting this section describes went after #739: see The session is named in the
request.*

- **`KINGFISHER_SESSION_ID` keeps its session in `sessions/<id>/`**, like any other,
  where it was `sessions/` itself. It pins a process to one session rather than a
  workspace: other processes, each serving its own, may keep theirs in the same
  workspace, and each lists and reaps its own alone.
- **A workspace laid out the old way is neither converted nor refused.** Its session's
  folders sit directly in `sessions/` and nothing reads them. Clear `sessions/`, with
  nothing running, before starting.
- **Nothing is refused for having been run the other way.** A workspace that ran with
  the setting starts without it, and its session is listed and reaped with the rest. A
  changed id starts a session of its own beside the old one. `.harness/session-id` is
  neither written nor read.
- **Deleting the one session removes its folder**, where it emptied `sessions/`.
- **`doctor`'s `sessions apart` warns with the setting on too**, on macOS and wherever
  nothing confines the shell, and so does the warning an unconfined run prints: other
  processes may share the workspace.
- **The macOS profile is `.kingfisher/shell.<digest>.sb`**, named for its rules, where
  it was `.kingfisher/shell.sb`, so processes configured differently that share a
  workspace each have their own. `Confinement.profile` names the one a confinement
  writes, and `profile_path(workspace, rules)` takes the rules. A `shell.sb` left from
  before is read by nothing; delete it.
- **In Python**, `check_sessions`, `record_session_id`, `SESSION_ID_RECORD` and
  `LocalSessionDirs.empty` are gone. None was exported from `kingfisher`.

## Definitions in a folder of their own, after #734

- **`KINGFISHER_DEFINITIONS_DIR` is required**, beside `KINGFISHER_WORKSPACE`. It holds
  `agents/`, `middlewares/`, `skills/`, `subagents/`, `tools/`, `models.yaml` and
  `source_ids.yaml`, under those names. Move them out of the workspace into a folder of
  their own, with neither folder inside the other, and set it. The workspace keeps
  `sessions/` and `.kingfisher/`.
- **Seven settings are refused if still set:** `KINGFISHER_AGENTS_DIR`,
  `KINGFISHER_MIDDLEWARES_DIR`, `KINGFISHER_SKILLS_DIR`, `KINGFISHER_SUBAGENTS_DIR`,
  `KINGFISHER_TOOLS_DIR`, `KINGFISHER_MODELS_FILE` and `KINGFISHER_SOURCE_IDS_FILE`.
  What each one named goes under its own name in the definitions folder.
- **A start reads the definitions folder and writes nothing there.** One that does not
  exist is refused rather than made, and a kind folder missing inside it means none of
  that kind. `kingfisher seed` makes and fills one, and needs somewhere to fill it
  from as well: `KINGFISHER_ASSETS`, or `--from DIR`. Given neither, it lays the empty
  folder out and then refuses.
- **Definitions left in a workspace are read by nothing**, and nothing checks for them.
  Delete them once they are moved.
- **In Python**, `Config` takes `definitions=` (keyword, required) and has lost
  `skills_root`, `subagents_root`, `tools_root`, `agents_root` and `middlewares_root`.
  `WorkspacePaths` takes `definitions` first, its `workspace` is optional, and it has
  lost the same five and `models_file` and `source_ids_file`. `ensure_layout(workspace)`
  takes the workspace alone and lays out only that; `ensure_definitions(definitions)`
  lays out a definitions folder, and is on the package root where `ensure_layout` was.
  A seeding destination needs only `.definitions`. `Kingfisher(catalogue=...)` takes a
  folder laid out like the definitions folder, or a `Definitions`, where it took one
  folder per kind.
- **`kingfisher list` and `doctor`** print a `definitions` line under `workspace` and
  spell a path inside it `definitions/<name>`; `--json` carries `"definitions"`.

## The shell's path rule is in `execute`'s description, after #731

- **`execute`'s description is no longer deepagents' word for word.** Its "Use absolute
  paths and avoid `cd`" line is replaced by kingfisher's rule: the shell starts in the
  session root, and a file-tool path without its leading slash is the shell's. Every
  graph kingfisher builds that holds the shell gets it, subagents included. Anything
  comparing the tools a model is offered against deepagents' sees it change.
- **A shell result that misses a session folder spelt the file tools' way** ends in a
  line saying so and giving the shell's spelling, for example after
  `cat /inputs/data.csv`. That line is part of what the model is handed, so a recorded
  result keeps it too.

## Recorded results are kept under `/scratchpad/tool_results/`, after #724

- **The folder is `/scratchpad/tool_results/`**, where it was `/scratchpad/results/`.
  An entry's `path`, the rows of `.harness/ledger.jsonl` and the lists the model is
  shown all name the new one. In `kingfisher.core.layout`, `RESULTS` and `RESULTS_ROUTE`
  are now `TOOL_RESULTS` and `TOOL_RESULTS_ROUTE`.
- **A backend of your own** is asked for the same `upload_files`, `ls` and `delete`,
  under the new folder. Built on `backend_at`, there is nothing to do.
- **Older sessions** go on working. Their rows still name files in `results/`, which
  stay where they are, and the next turn saves into `tool_results/`. The end-of-turn
  sweep now lists only the new folder. There is nothing to migrate, and reaping a
  session removes both.

## A request naming a subagent out of a caller's reach is refused as a typo is, after #712

For a deployment with a `source_ids.yaml`, where the agent writes `subagents: ["*"]`
and the deployment grants every subagent, so a request's names reach the build as
written:

- **A request naming a subagent whose own `source_ids:` misses the caller is refused**,
  with the message a name nothing defines gets:
  `this request names unknown subagent(s): insider; offered: (...)`. It used to run
  without it and say nothing. A request naming one of each lists both.
- **Two subagents of one name, of which the caller reaches one**, read as one. `"*"`
  is no longer refused for activating two, a bare `x` activates the one the caller
  reaches instead of being refused as offered by more than one source, and the other's
  qualified spelling is refused as unknown. A caller reaching both is refused as before.

An agent listing its subagents by name, or a deployment granting a list of them, still
narrows a request's names silently, out of reach or not.

For every deployment:

- **An agent's own mistake is refused in its name.** A subagent nothing defines reads
  `agent 'boss' names unknown subagent(s): ghost; offered: (...)`, where it read
  `this request names ...`, and two of a name reads `agent 'boss' activates 2
  subagents called 'x'`.
- **An agent's names are checked as its file wrote them.** A typo in an entry whose
  `source_ids:` misses the caller is refused for that caller too, where the turn ran
  without it.

A caller who reaches every subagent, and a deployment with no `source_ids.yaml`, are
refused for the same requests as before, and read the same `offered:` lists.

## A refusal of an unknown subagent lists only those a caller reaches, after #711

For a deployment with a `source_ids.yaml`. When an agent's file, a request or a
subagent's file names a subagent nothing defines, the refusal's `offered:` list leaves
out each subagent whose own `source_ids:` misses the caller. The refusal is still raised
for every caller. A caller who reaches every subagent, and a deployment with no
`source_ids.yaml`, read the same message as before.

## The model is shown an index once a conversation is summarised, after #710

Once deepagents has summarised a conversation, the user message lists everything the
ledger holds rather than only what is new.

- **A closing line in `.harness/ledger.jsonl` can say `"summarised": true`**, for a turn
  whose final state holds deepagents' summary, and a resume of such a turn says it too.
  Other turns' lines are unchanged. A backend of your own has nothing new to do.
- **The user message carries `<ledger_index>` in place of `<ledger_delta>`** when a
  turn since the previous user message summarised. The last five exchanges that
  recorded anything are listed as the delta lists them, and each older one is a line
  such as `A-0001..A-0012: 5 web_search, 5 http_fetch, 2 task`: its range of ids, then
  how many results each tool returned, most first. An exchange is a turn that carried a
  message and the resumes after it. A session that never recorded anything gets no
  block, as before.
- **`system.md`'s *What your tools returned* changed.** The id is now something the
  model *can* cite rather than is told to, a paragraph explains the index, and a
  sentence says how to find an older result's file by its id. Its text is still the
  same every turn. Anything that compares the rendered system prompt against a copy
  sees it change.
- **Signatures.** `turn_message` takes the `KeptLedger` a turn read, or `None`, in place
  of the entries to list. `KeptLedger` holds `exchanges` and `summarised`, and `since`
  is now a property of `exchanges`. `keep_ledger` takes `summarised=`, which it requires,
  and `write_ledger` takes it too. `ledger_index` and `ledger_shown` are new beside
  `ledger_delta`.

## The model sees what its tools returned, after #709

What the ledger records is now shown to the model, as well as to the caller.

- **A recorded result ends in its id.** The model is handed it with a last line such
  as `[A-0001]`, and a result made of content blocks gains a text block holding
  `\n[A-0001]`. So do the `tool_result` events a caller streams and the transcript,
  which hold what the model was handed, and so does `RunResult.answer` for a turn a
  bound cut short just after a tool ran, which was that tool's result before too. A
  file tool's result, a failed call's and anything from a graph you supplied carry
  none. The result file and `LedgerEntry.size` are the result without it. deepagents'
  copy of an offloaded result, where such an entry's `path` points, ends in it.
- **The user message can end in a `<ledger_delta>` block**, after the scratchpad line
  and the new-files line: a line for each entry recorded since the previous user
  message, with what a subagent's tools returned indented under its answer. A message
  after a turn that recorded nothing has none, and a resume adds no message to carry
  one.
- **A resume's closing line in `.harness/ledger.jsonl` is
  `{"turn": ..., "resumed": true}`.** An asked turn's is unchanged. A backend of your
  own has nothing new to do.
- **`turn_message` takes a third argument**, the entries to list, and lists none
  without it. `KeptLedger.since` holds them for a turn, and `Ledger` and
  `write_ledger` take `resumed=`.
- **`system.md` has a section more, *What your tools returned***, explaining the id,
  the delta and where each result's file is. Its text is the same every turn, so the
  cached prefix holds. Anything that compares the rendered system prompt against a
  copy sees it change.

## A turn records what its tools returned, after #708

Every turn kingfisher builds the graph for now records each tool result the model was
handed. A deployment that supplies its own graph records nothing.

- **`RunResult.ledger` is new**: this turn's entries, a `LedgerEntry` each, in the order
  they were numbered. Each holds an id such as `A-0001`, the turn and the call, the
  tool and its arguments as the model wrote them, the audience it was offered under,
  its size, where it is kept, and a one-line summary. A subagent's own calls are
  `working` entries under the `task` call that started them, and its answer is a
  `main` one. The built-in file tools and failed calls are not recorded. It serialises
  to JSON with the rest of the result.
- **Each result is kept in the session, under `/scratchpad/results/`**, as
  `A-0001-<tool>.txt`, or `.json` where the text parses as JSON. A result deepagents
  offloaded points at its copy in `/scratchpad/large_tool_results/` instead. A file
  the backend refuses leaves its entry with no `path` and a warning in the log, and
  the call is not failed for it.
- **`.harness/ledger.jsonl` is new**: every entry the session has recorded, one JSON
  row each, and a closing line `{"turn": ...}` for each turn, a turn that recorded
  nothing included. It is written at the end of every turn, one that paused for a
  decision included, before the transcript and the paused state.
- **A backend of your own is asked for three more things**: `upload_files` under
  `/scratchpad/results/` as each result arrives, `ls` of that folder and of the offload
  folder at the end of a turn, and `delete` of a result file no row names. Built on
  `backend_at`, there is nothing to do.
- **Older sessions** number from `A-0001` on their next turn. There is nothing to
  migrate.

## A run and a listing name only the subagents a caller reaches, after #707

What a caller is told about subagents now matches what is built for them.

- **The withheld report leaves out a subagent whose own `source_ids:` misses the
  caller.** A request narrowing `subagents:` was told such a subagent was not granted.
- **`kingfisher list --as` prints an agent's `subagents:` chain for that caller**, in
  the text form and as `agent_subagents` in `--json`. A subagent whose own line misses
  them, or that the agent's entry keeps from them, is left out of the chain.
- **The `indistinct` event names only subagents this run activated.** It used to read
  the request's grant, so a request leaving `subagents` at `"*"` heard about every
  subagent in the catalogue, including ones the agent never names. This applies to
  every deployment, with or without a `source_ids.yaml`.

## A subagent's own `source_ids` narrow what it is built with, after #705

For a deployment with a `source_ids.yaml`. A subagent's own `source_ids:` line, and the
audiences on its `tools:`, `skills:` and `subagents:` entries, now narrow it for each
caller, as `formats.md` always said. Until now only `kingfisher list` read them.

- **A subagent whose own `source_ids:` does not reach the caller is no longer built**,
  where an agent names it or as another subagent's helper. It was built for every caller
  the agent admitted.
- **A subagent holds only the tools, skills and helpers its own entries give this
  caller.** A compiled subagent's `build` is handed only the tools its per-tool audiences
  admit.
- Nothing changes where the agent's own audiences already narrow the same names, as the
  shipped `analyst` does for `auditor`, nor in a deployment with no `source_ids.yaml`.
- Prompts should cope with the shorter list, as `auditor`'s does: the caller is not told
  what a subagent lacks.

## A definition naming subagents holds `task`, after #699

An agent or subagent whose `subagents:` names anything, and whose `builtin_tools` is a
list without `task`, is now refused at startup, and `doctor` fails on it. It could
never call them: its own allowlist refused `task` at every call.

- Add `task` to that `builtin_tools`, or leave the line out for every built-in.
- **A `researcher.yaml` or `analyst.yaml` seeded from the shipped set** has this shape
  and stops the workspace starting until it holds `task`. Neither had ever reached
  `sweeper` or `auditor`.

## A subagent listing `eval` is refused, after #699

A subagent whose `builtin_tools` lists `eval` is now refused at startup, in a YAML file
or a Python declaration alike. With `KINGFISHER_INTERPRETER_ENABLED` on it loaded and
the subagent never held `eval`; with it off, the build refused it as an unknown tool.
Take `eval` off the list. An agent listing it is unaffected.

## Calls from `eval` keep the guards, after #694

For a deployment with `KINGFISHER_INTERPRETER_ENABLED` on. A program `eval` runs now
meets what a direct call meets.

- **`tools.<name>()` for a workspace tool reaches the guarded one.** A `path` argument
  is translated into the session, and a host path or another session's path under any
  other argument is refused, as a direct call's is.
- **A tool that refuses or raises hands the program its error text**, `Error: <type>:
  <message>`, as an ordinary value. A program that caught the failure with `try` now
  has to look at the value instead, and one that did not no longer ends the turn.
- **A tool the agent gates with `interrupt_on` is absent from `tools.*`**, and a gate on
  `task` takes `task()` out of the program, an unrestricted request's too. Both are
  still callable directly, where they pause.
- **A helper a subagent consults has no `eval`**, as a top-level subagent never had.
  Calling it answers that `eval` is not a valid tool.

## The shipped `reviewer` holds `task`, after #694

`task` is how `reviewer` consults `profiler`, and its `builtin_tools` left it out, so
every consultation was refused. A `reviewer.yaml` seeded before this still refuses them:
add `task` to its `builtin_tools`.

## A subagent's skills read flat, after #690

A subagent's own skills sit directly in its folder: `skills/<name>/SKILL.md`. A
skill in a subfolder of that folder was never shown to the subagent, and is no longer
granted to it either.

- `kingfisher list` prints `! <path>/ sits too deep to load` under the subagent, and
  `doctor` warns on a `subagent skills` row. `list --json` carries them as
  `bundled_misplaced`.
- **A definition listing such a skill as `source: bundled` is refused at startup**,
  with a message saying it sits in a subfolder. Move the skill up to sit directly in
  the folder.

## deepagents' own files kept in the scratchpad, after #689

The files deepagents writes on its own have moved under `/scratchpad/` (#690). A tool
result too long for a message is now saved to `/scratchpad/large_tool_results/`, and the
summarizer's history, with any user message too long to send, to
`/scratchpad/conversation_history/`. Both used to sit at the session root, as
`/large_tool_results/` and `/conversation_history/`. The system prompt names the new
folders.

- **Built on `backend_at`**, or on `LocalSessions` returning what it opened, there is
  nothing to do.
- **A `CompositeBackend` of your own** still has deepagents write both folders at `/`
  until you pass `artifacts_root="/scratchpad/"`. `BACKEND_CONTRACT` has a sixth check,
  `offloads_in_the_scratchpad`, that says so. Nothing refuses it at runtime.
- **A prompt, skill or middleware of yours that names `/conversation_history/` or
  `/large_tool_results/`** should say `/scratchpad/conversation_history/` or
  `/scratchpad/large_tool_results/`. A stub still names its own path, so following one
  is unaffected.
- **Older sessions** keep any of these folders at their root until they are reaped.
  There is no migration.
- **Under Landlock** the agent's shell can now edit or delete these files, as it can
  anything else in `/scratchpad/`.

## The noun is `subagent`, after #686

`delegate` as a noun is gone from kingfisher, in favour of deepagents' `subagent`.
Four things a caller or a script can read changed with it, and no old spelling is kept:

- The warning kind `delegate_only` is `subagent_only`.
- `kingfisher list --json` keys an agent's subagents as `agent_subagents`, not
  `agent_delegates`.
- The `doctor` rows `delegate tools` and `delegate bundles` are `subagent tools` and
  `subagent bundles`.
- `kingfisher list` prints `subagents:` under each agent where it printed `delegates:`.

Messages that said `delegate` say `subagent`. Nothing a deployment writes or sets
changes.

## A session's skills checked against what kingfisher read, after #680

`SESSION_BACKENDS_CONTRACT` has one more check,
`a_session_serves_the_skills_kingfisher_read` (#681). Kingfisher builds grants and the
read-deny rules from the skills it reads itself. The check opens a session through
your backends and compares what it serves under `/skills/` -- the catalogue, each
mount and each subagent's own skills -- with the folders kingfisher read.

- **Built on `backend_at` and keeping its routes**, there is nothing to do: kingfisher's
  own routes pass.
- **Routing `/skills/` yourself**, serve the folders kingfisher reads: the catalogue at
  `/skills/`, each mount at `/skills/<label>/`, and each subagent's skills under
  `/skills/subagents/`. A skill served from anywhere else is either granted and
  missing, or readable however a request narrowed.
- Nothing changes at runtime. The check runs where you run the kit.

## A lone session's id recorded, after #674

*Undone after #738: see Every session in a folder of its own.*

A workspace holding one session records the id it was laid out for, in
`sessions/.harness/session-id`, and refuses to start under any other (#675). Changing
`KINGFISHER_SESSION_ID` used to carry the old session's conversation, agent and memory
on under the new id. Set it back, or clear `sessions/` to start the new one afresh. A
workspace laid out before the record is let through once and given one on its next
open. Unsetting the setting is refused as before, and the refusal now names the id to
set it back to.

## One session per workspace, after #671

*Its layout and its refusals undone after #738: see Every session in a folder of its own.*

A workspace can hold exactly one session (#672). Nothing changes unless you set
`KINGFISHER_SESSION_ID`; set it, and the workspace holds that one session, laid out
in `sessions/` itself rather than in `sessions/<id>/`.

- **A request naming no session runs in that one**, and its result carries the
  configured id. A request naming any other id is refused as an unissued one is.
  `delete_session` and `reap` empty `sessions/` rather than removing it, and the next
  turn starts a fresh conversation under the same id.
- **A workspace is used one way or the other.** Turning the setting on for a
  workspace whose `sessions/` holds sessions of their own is refused at startup, and
  so is turning it off for one laid out by it. Clear `sessions/`, or use another
  workspace.
- **Sessions of your own** are handed the same `cfg`, and a request naming
  no id runs under `cfg.session_id`. List that id from `sessions(cfg)` if a first turn
  may name it, or the turn is refused. `SESSION_BACKENDS_CONTRACT` opens several ids,
  so it cannot pass against backends serving this mode.
- **On macOS, a shell in a shared workspace can no longer make `sessions/.harness`.**
  Its presence is how a workspace holding one session is told apart, so a shell able
  to make it could lock the workspace. Nothing legitimate wrote there.

## A caller's files named for `inputs/`, after #668

The names for the files a caller hands a turn follow the folder they land in. The
old names are gone rather than kept beside the new ones, so each of these fails
until it is changed.

| Before | Now |
|---|---|
| `kingfisher run --data PATH`, repeatable | `kingfisher run --input PATH`, repeatable. `--data` is refused as an unrecognised argument. |
| `Request(..., data=(path, ...))`, and reading `request.data` | `Request(..., inputs=(path, ...))` and `request.inputs`. `data=` raises `TypeError`. |
| A `RunEvent` of kind `data_placed`, which `kingfisher run` prints as `[data_placed] ...` | `inputs_placed`, with the same text. A consumer switching on `data_placed` never sees one again. |
| `place_data`, `DataPlacement` and `DataError` in `kingfisher.core.session.files`; `DataBackend` in `kingfisher.core.agent.backend`; `protect_data` and `writable_data` in `kingfisher.infrastructure.workspace` | `place_inputs`, `InputsPlacement`, `InputsError`, `InputsBackend`, `protect_inputs` and `writable_inputs`, in the same modules. None was ever exported from `kingfisher`. |

- **If you catch `DataError`** around a turn, for a file that is missing, named twice
  or refused by the backend, catch `InputsError`. It is still a `ValueError`.

## Session folders named for which way files go, after #667

A session's `data/` is `inputs/` and its `derived/` is `outputs/`, on disk and in
the paths the agent is given. `memory/` keeps its name.

| Before | Now |
|---|---|
| `sessions/<id>/data/`, which the agent reads as `/data/<name>` | `sessions/<id>/inputs/`, read as `/inputs/<name>` |
| `sessions/<id>/derived/`, which the agent writes as `/derived/<name>` | `sessions/<id>/outputs/`, written as `/outputs/<name>` |
| Artifact names such as `derived/report.md`, in `RunResult.artifacts` and for `Kingfisher.artifact` and `kingfisher artifact` | `outputs/report.md`. A name under `derived/` is refused as not an artifact. |
| Agent and subagent prompts, skills and tool descriptions that say `/data/...` or `/derived/...` | Say `/inputs/...` and `/outputs/...`. Nothing translates the old paths: a read under `/data/` finds nothing, and a file written under `/derived/` is not returned to the caller. |

- **Delete what an older workspace holds before starting on it. Nothing checks.**
  The workspace marker carried a layout number and a start refused a workspace laid out
  by an older one, naming what to delete; #756 dropped both, so a workspace still
  holding sessions from before this rename now starts without complaint and keeps
  whatever line its marker already has. Delete everything in `sessions/`, and whichever
  of `.kingfisher/agents`, `runs`, `claims` and `tmp` an older workspace still has --
  nothing reads any of it. Or point `KINGFISHER_WORKSPACE` at a new workspace. There is
  no migration, so copy anything you want to keep out of a session's `derived/` first.
- **If you wrote your own backend**, route `/inputs/` where you routed `/data/`.
  `route_coverage` in `BACKEND_CONTRACT` names a route your backend leaves out, and
  `shell_denied` now checks that the shell cannot write under `/inputs`.
- **What stayed for this change:** `kingfisher run --data`, `Request.data`, the
  `data_placed` event, and `protect_data`, `writable_data`, `place_data`,
  `DataBackend`, `DataError` and `DataPlacement`. They are renamed in the section
  above, *A caller's files named for `inputs/`*.

## Memory guidelines that say memory lasts its session, after #666

With memory on, the model is given guidelines for using it after kingfisher's own
memory section. They are kingfisher's now (#667), `prompts/memory_guidelines.md`,
where they were deepagents' `MEMORY_SYSTEM_PROMPT`: the same template, except that
five lines which promised memory to future conversations say later turns of this
conversation, because `/memory` is deleted with its session. Kingfisher's own memory
section has said the same since #663. Nothing has to change, and two things follow:

- **A deepagents upgrade no longer changes what the model is told about memory.**
  Kingfisher's copy is not re-synced from the library's.
- **A middleware of yours whose class is named `MemoryMiddleware`** still takes the
  memory slot, as it took deepagents' before, so the model gets what yours sends and
  not kingfisher's guidelines.

## Definition folders made only where they are read, after #665

Each kind of definition gets its folder where it is read from, and nowhere else
(#666). A kind moved with `KINGFISHER_SKILLS_DIR` or one of its siblings used to get
an empty folder in the workspace too, which looked like the place to put a definition
and was never read.

| Before | Now |
|---|---|
| `ensure_layout(workspace, authored=...)` made `agents`, `middlewares`, `skills`, `subagents` and `tools` in the workspace | It still does without `catalogue_roots=`. Pass `catalogue_roots=paths.catalogue_roots`, as the README now does, and each is made where it is read from. A `Config` has the same property, and `seed` passes it already. |
| `Kingfisher(cfg, ...)` made all five in the workspace | Makes each where `cfg` reads it from, and none when given `catalogue=`: whoever staged that catalogue made its folders. |
| `LAYOUT_DIRS` in `kingfisher.core.layout` named the five kinds beside `sessions` and `.kingfisher` | Names only `sessions` and `.kingfisher`, which are always in the workspace. |
| `STARTER_AGENT` in `kingfisher.infrastructure.workspace` | `starter_agent(agents_dir)`, which names the directory it is given. Neither was exported from `kingfisher`. |

- **A folder an earlier start made in the workspace stays**, empty or not. If a
  setting moves that kind elsewhere, nothing reads it, so delete it.
- **Messages name where a kind is read from.** A workspace with no agents says to
  write one in the directory agents are read from, not in `agents/`. The help for
  `run --agent` and the refusal of an unknown `source:` no longer call a kind's
  folder the workspace's.

## Session ids refused unless they are one path segment, after #664

`LocalSessions` refuses a session id that is not one path segment (empty, `.`,
`..`, or holding `/` or NUL) wherever it builds a path from one: `open`,
`mark_used`, `size` and `delete` (#665). The refusal is the `UnknownSessionError` an
id nobody issued gets. Such an id used to act on whatever path it formed:
`files_for("..")` laid a session out in the workspace's own folder, an absolute id
laid one out wherever it pointed, and `LocalSessions.delete(cfg, "")` removed every
session in the workspace and reported success.

- **Every id kingfisher issued passes**, as does every folder under `sessions/`.
- **Sessions of your own are not checked for you**, unless they subclass
  `LocalSessions` and call through to it. Kingfisher hands them only ids it issued
  or they listed, except `Kingfisher.session_size`, which passes on the id it is given.

## `files_for` opens only a session a turn issued, after #663

*Undone after #739: see The session is named in the request.*

`Kingfisher.files_for(id)` and `afiles_for` refuse an id your sessions don't
list, with the `UnknownSessionError` a turn naming it gets, and open nothing (#664).
They used to open it through `open`, which makes a session it is asked for, so an id
the caller made up became a session a later turn accepted.

- **If you called `files_for` to start a session under an id of your choosing**, run
  the session's first turn with no `session_id` and no `files=`, then call
  `files_for` with the `session_id` its result carries. A session's id is only ever
  one kingfisher issued.

## Host paths refused anywhere under the workspace, after #658

A file tool handed a host path is refused with `HostPathError` wherever under the
workspace it points (#659). It used to be refused only inside the turn's own session.
Another session's file, a skill, `models.yaml` or an agent definition named by its
host path was accepted wherever the workspace sits outside the host roots kingfisher
lists -- at `/workspace`, which the `Dockerfile` sets, for one -- and a write to it
was mirrored inside the session rather than reaching the path named.

- **A path inside the session** is refused as before, with the virtual path to use.
- **Any other path under the workspace** gets the general refusal, because it has no
  virtual path to offer. An agent or tool of yours that handed the file tools
  absolute paths into the workspace should use virtual paths, or the shell for host
  paths.

## Sessions always given, after #639

Sessions are always passed now, so what kingfisher used to work out from a
session's directory on this host comes from them instead.

| Before | Now |
|---|---|
| `Kingfisher(cfg, graph=my_graph)` | `Kingfisher(cfg, graph=my_graph, sessions=LocalSessions())`, or the sessions that reach where your graph's backend keeps a session. A graph without `sessions=` is **refused**. |
| `run(...)`, `stream(...)`, with or without `graph=` | Name `sessions=` here too. Neither fills it in. |
| `Kingfisher(cfg, backends=default_backends, runner=my_runner)` | `Kingfisher(cfg, sessions=LocalSessions(runner=my_runner))`. `runner=` is gone from `Kingfisher`; `my_runner` is still a callable given the session's directory. |
| `open(cfg, session_id, /, *, catalogue=None, runner=None)` and `aopen` on your `SessionBackends` | Drop `runner`. A subclass of `LocalSessions` gets the runner it was built with from `super().open(...)`; sessions of your own decide how their commands run themselves. |
| A factory passed as `threads=`, called with the session's directory, `<workspace>/sessions/<id>` | Called with the session's id. A factory that kept a file per session on this host builds that path itself, from its own configuration. A checkpointer passed as `threads=` rather than a factory is unaffected. |
| `Kingfisher(cfg)` with no `backends=` | **Refused** by Python: `sessions` has no default on the constructor (#657), nor on `run()` and `stream()`. Pass `sessions=LocalSessions()`. |

Every session's backend is now checked when it is opened, beside a pre-built graph
too: it has to run commands as deepagents recognises them, and route every path the
agent is given. A backend that fails used to get as far as `claim` and stop there
with an `AttributeError` naming neither it nor your sessions; now opening the
session raises a `ConfigError` that says which check it failed.

## Renamed after #617

The object that opens each session's backend was called a backend, and its setting
a backend factory. It is a `Sessions`, so the names say so now, and the
method that opens a session is named rather than being the object's `__call__`.

| Before | Now |
|---|---|
| `Kingfisher(cfg, backend=...)`, and `backend=` on `run()` and `stream()` | `sessions=` |
| `default_backend`, `DefaultBackend` | `LocalSessions()`, `LocalSessions` |
| `__call__(cfg, session_id, /, *, catalogue=None, runner=None)` on your `SessionBackends`, called as `backends(cfg, session_id)` | `open(...)`, with the same arguments, called as `backends.open(cfg, session_id)` |
| `KINGFISHER_BACKEND_FACTORY` | `KINGFISHER_SESSIONS`. The old name is **refused**: startup fails with `KINGFISHER_BACKEND_FACTORY was renamed KINGFISHER_SESSIONS; set that instead`, and so is `KINGFISHER_SESSION_BACKENDS_FACTORY`, the name in between. |
| `Config.backend_factory`, `configured_backend()` | `Config.session_backends_factory`, `configured_sessions()` |

## Async reads after #617

`Kingfisher` has `asession`, `apending`, `aartifact`, `adelete_session` and
`afiles_for`, the async twins of `session`, `pending`, `artifact`, `delete_session` and
`files_for`, for a caller already on an event loop. They reach a session through new methods on `Sessions` --
`aopen`, `asessions`, `adelete`, and for a turn on `astream`, `amark_used` and `asize`
and for a turn, `aclaim` and `arelease`:

- **If your sessions subclass `LocalSessions` or `Sessions`**, there
  is nothing to do. All seven are inherited, each running its sync method on
  kingfisher's thread pool. Override one where it is a round trip you can await.
- **If yours subclass neither**, they are refused at construction until they have all
  seven. Subclassing `Sessions` is the shortest fix.
- `SESSION_BACKENDS_CONTRACT` has seven more checks, one for each async twin:
  `aopen_reaches_the_session_open_does`, `asessions_lists_what_sessions_does`,
  `adelete_removes_the_session`, `aclaim_and_claim_exclude_each_other`,
  `arelease_gives_back_what_claim_took`, `asize_counts_what_size_does` and `amark_used_moves_the_session_on`, which waits a
  second so a coarse filesystem clock still sees the session move on.
- **A checkpointer passed as `threads=`** is deleted from with its own `adelete_thread`
  on the async path, or on kingfisher's thread pool where it has none or raises
  `NotImplementedError` as langgraph's base saver does. `arun(delete_session=True)`
  deletes this way too. `kingfisher.core.interfaces.ThreadStore` is gone; `threads=` is
  typed `Any`, and is still a langgraph checkpointer.

## Checklist

1. **Remove `KINGFISHER_SESSION_STORE` and `KINGFISHER_SESSION_STORE_FACTORY`** if
   you set them. Kingfisher now refuses to start while either is set.
2. **Run `kingfisher doctor` and read its `session files` row.** Nothing signs what
   a session keeps under `/.harness`, so the row says whether anything it can see
   keeps the agent's shell from rewriting it. With your own backend, that is the
   backend's `shell_denied` check (see *For backend authors*).
3. **If you call `Kingfisher(...)` yourself**, pass `sessions=` — it is required now —
   and check the constructor changes in *Sessions always given* and below.
4. **If you read `RunResult.session_dir` or `RunResult.log_path`**, switch to
   `artifacts` with `Kingfisher.artifact`, and to `RunEvents`.
5. **If you wrote your own backend**, it now has to be a `Sessions`. See
   *For backend authors*.
6. **If you copied the shipped tools**, decide whether to re-seed them (see
   *Workspace tools*).
7. **If a subagent has its own `tools/` or `skills/` folder, or writes `bundle`**,
   list what it takes from the folder (see *Subagent bundles*). Kingfisher refuses to
   start until you do.

## Settings

| Setting | What changed | What to do |
|---|---|---|
| `KINGFISHER_SESSION_STORE`, `KINGFISHER_SESSION_STORE_FACTORY` | **Removed and refused.** Startup fails with `KINGFISHER_SESSION_STORE was removed: a session's backend keeps it now…` | Unset them. For sessions that outlive the machine, mount durable storage at `<workspace>/sessions`, or use a backend that keeps sessions itself. |
| `KINGFISHER_SESSION_KEY` | **Gone.** It was on `main` for a day after #610, signing the pin, the conversation and a paused turn; nothing signs them now. | Unset it if you set it; `kingfisher doctor` reports it as read by nothing. |
| `KINGFISHER_SESSIONS` | **New, for the command line only.** `module:name` of something callable with no arguments that returns your `Sessions`. | Set it (the name since *Renamed after #617*) if yours keep sessions anywhere but `<workspace>/sessions`, so `kingfisher sessions`, `reap`, `artifact` and `decide` see them. |

## Existing sessions

- **Sessions that a `SessionStore` kept** are not read any more. Copy any you need into
  `<workspace>/sessions/<id>/` before upgrading, or move them into whatever your
  backend now keeps.
- **A session written while a key was set** keeps `.sig` files beside its `.harness`
  files. Nothing reads them, and they go when the session is reaped.
- **The old run log**, `.harness/runlog.jsonl`, is no longer written or read. It's
  safe to delete.

## `Kingfisher(...)` and the one-liners

| Before | Now |
|---|---|
| `Kingfisher(cfg, backend=my_factory)` where `my_factory(cfg, session_dir, ...)` is a function | `sessions=` takes a **`Sessions`**. To build on the default, subclass `LocalSessions` and override `open(cfg, session_id, /, *, catalogue=None)`. A plain function is refused with a `TypeError` saying so. |
| `default_backend(cfg, session_dir)` called directly | `LocalSessions().open(cfg, session_id)` takes a session id now. For a folder of your choosing, call `backend_at(cfg, directory)`. |
| `dirs=`, `sessions=`, `session_root=` | **Removed.** A session's backend answers all three: where it is, what it holds, and the housekeeping. |
| `run_events=` | **New.** A sink with `record(event)`. With none given, events go to the `kingfisher.run` logger at INFO. |
| `delete_session(id, forget=...)`, `reap(..., forget=...)` | `forget=` is **removed**: there is no store to keep a copy in. |
| `run(...)` / `stream(...)` with `dirs=` | `dirs=` is **removed**; `run_events=` is added. |

## `RunResult`

- **`log_path` is removed.** What a turn did now goes to a `RunEvents` sink: one
  `record(event)` call per model call, tool call, start and end, each carrying
  `session_id` and `turn_id`. `kingfisher run` and `decide` keep no log file unless
  given `--log FILE`, which appends one JSON line per event.
- **`session_dir` is removed.** `artifacts` lists what a turn left, as names
  relative to the session (`outputs/report.md`). Fetch one with
  `Kingfisher.artifact(session_id, name)` or `kingfisher artifact --session ID NAME`.
- **A whole `RunResult` now serialises to JSON**, because nothing in it is a host
  path.

## Public names

- **Removed from `kingfisher`:** `LocalSessionStore`, `SESSION_STORE_CONTRACT`,
  `SESSION_ROOT_CONTRACT`. The `SessionRoot`, `SessionStore` and `SessionDirs` ports
  are gone from `kingfisher.core.interfaces`.
- **Added:** `LocalSessions`, `backend_at`, `SESSION_BACKENDS_CONTRACT`,
  `ArtifactError`, and `Kingfisher.artifact` and
  `Kingfisher.pending` on the service.

## Workspace tools

- **A tool argument named `path` now resolves where the session's backend keeps the
  file.** Three behaviour changes follow:
  - `/skills/...` now reaches the real catalogue file. Before, it pointed at a file
    that didn't exist.
  - `/.harness/...`, and `/memory/...` when a request declined memory, are refused.
    A tool could previously be handed those files.
  - On a backend that doesn't keep the file on this host, the tool gets a readable
    refusal instead of `FileNotFoundError`. To work on any backend, a tool takes
    `runtime: ToolRuntime[ToolContext]` and reads through `runtime.context.backend`
    (see `docs/guides/tools.md`).
- **The six shipped file tools changed signature:** `line_count`, `csv_profile`,
  `csv_columns`, `log_levels`, `status_codes` and the redactor's `mask_secrets` take
  `file_path` and a runtime, and read through the backend. Copies already seeded into
  a workspace keep their old `path` form and keep working on the default backend.
  Re-seed them (`kingfisher seed`) if you move to a backend that keeps sessions
  elsewhere. Seeding overwrites a copy you edited, so carry any edits across first.
  If you call them directly, pass `file_path=` and a `ToolRuntime`.
- **A compiled subagent with a blank `name` or `description` is now refused** (#601).
  The other three readers already refused one.

## Subagent bundles

A subagent's own folder, `subagents/<name>/tools/` and `skills/`, used to grant
everything in it automatically, and an optional `bundle:` key could describe it.
Now the definition lists what it takes from the folder, and only that arrives:

```yaml
tools:
  - "*"                     # keep every catalogue tool, if it had them before
  - name: mask_secrets
    source: bundled         # subagents/<name>/tools/
skills:
  - name: redaction
    source: bundled         # subagents/<name>/skills/
```

- **List every file in the folder.** An unlisted file stops the catalogue loading
  rather than being silently dropped, so you find out on the first start.
- **Add `"*"` if the definition had no `tools:` line.** That used to mean every
  catalogue tool *plus* the folder. A list that names only bundled entries now means
  the folder alone.
- **Remove `bundle:`.** It's refused in YAML and in compiled (`build`) definitions.
- **A compiled subagent can't keep a `skills/` folder.** A compiled graph is never told
  about skills, so the folder is refused. Move the skill to the shared catalogue, or
  read it inside the graph.
- **A portable `SUBAGENTS` entry** (no `build`, often from an installed package) moves
  what it carried out of `bundle` and into the plain fields: `"tools": [the tool
  objects]` and `"skills": an absolute path`. Names aren't accepted there.
- **Agents** may write `source: shared` but not `source: bundled`, since an agent has
  no folder of its own.

`kingfisher doctor` reports any mismatch on its `bundled entries` row before startup
does. `docs/guides/formats.md`, under *Tools and skills of its own*, has the details.

## Command line

- **New:** `kingfisher artifact --session ID NAME [--out PATH]` fetches a file a turn
  produced.
- **Changed:** `sessions`, `reap`, `artifact` and `decide` run on
  `KINGFISHER_SESSIONS` when it's set. `decide --session ID` with no decisions
  now finds a session a backend keeps elsewhere, and asks as the caller `--as` names:
  in a workspace with source ids it needs `--as`, and a caller who can't reach the
  session is told it doesn't exist. `artifact` takes `--as` the same way, and
  `Kingfisher.pending` and `Kingfisher.artifact` take `source_ids=` for the same check.
  `doctor` gains a `session files` row, saying whether anything keeps the agent's
  shell out of `.harness`, and reports `KINGFISHER_SESSION_KEY` as read by nothing. Its
  advice for a memory-backed workspace points at a durable mount or
  `KINGFISHER_SESSIONS`.

## For backend authors

A custom backend is now a **`Sessions`**: one object that opens a session's
backend per turn, and also answers for every session.

- `open(cfg, session_id, /, *, catalogue=None)` returns that
  session's backend, creating the session if it's new.
- `sessions(cfg)` returns `(session_id, last_used)` pairs. `mark_used(cfg, id)`,
  `size(cfg, id)` and `delete(cfg, id)` do what they say.
- **The sessions hold the turn lock, one per session:** `claim(cfg, session_id, /, *,
  stale_after)` (which must fail while a live claim holds that session),
  `release(cfg, session_id)` and `held(cfg, session_id, *, stale_after)`.
  `LocalSessions` implements these over a folder under the session's `.harness`.
- **Kingfisher reads and writes the session through it:** it places `/inputs` with
  `upload_files`, lists `/outputs` and `/memory` with `glob`, fetches artifacts with
  `download_files`, and reads and writes `/.harness` for the pin, conversation and
  pauses. `/inputs` has to accept that upload while staying read-only to the agent.
- **Optional:** `host_path(virtual) -> Path | None`, if your files are on this host
  by some means Kingfisher can't see, such as a network mount. It must never name
  another session's file.
- **Check it** with `BACKEND_CONTRACT` (now five checks, including `shell_denied`:
  the shell may not write `/.harness` or `/inputs`) and the new
  `SESSION_BACKENDS_CONTRACT` (sessions kept apart, persistence across turns, an
  exclusive claim, listing and deleting, and `host_path` staying in its session).

`docs/guides/ports.md` has the details. `docs/decisions.md`, under *A session is its
backend* and *A tool's path is the backend's path*, explains why.

## Errors you may see after upgrading

| Message | Cause | Fix |
|---|---|---|
| `UnknownSessionError: '…' cannot name a session: a session id is one name, …` | An id that is not one visible path segment: `..`, the empty string, one holding `/`, or one starting with `.` | Name the session in one segment; see *Session ids refused unless they are one path segment*. An id nobody has used is no longer refused — it starts that session |
| `HostPathError: '…' is a host path, and file tools take virtual paths rooted at the workspace — …` | A file tool given an absolute path under the workspace but outside this session, such as another session's file or `models.yaml` | Use a virtual path, or the shell for host paths; see *Host paths refused anywhere under the workspace* |
| `KINGFISHER_SESSION_STORE was removed: …` | The old store setting is still set | Unset it; see *Settings* |
| `KINGFISHER_SESSION_ID was removed: name the session in each request instead; …` | The setting is still set | Delete it; see *The session is named in the request* |
| `KINGFISHER_DEFINITIONS_DIR is required but not set` | A deployment from before the definitions had a folder of their own | Move them into one and set it; see *Definitions in a folder of their own* |
| `KINGFISHER_SKILLS_DIR was removed: skills is read from KINGFISHER_DEFINITIONS_DIR now, …` (or any of its six siblings) | A setting that moved one kind is still set | Move what it named into the definitions folder and unset it; see *Definitions in a folder of their own* |
| `KINGFISHER_DEFINITIONS_DIR is …, which is not a directory` | The folder is not there, or its mount failed | Run `kingfisher seed`, or fix the mount; a start never makes it |
| `… neither may be inside the other …` | The definitions folder and the workspace are one folder, or one holds the other | Give each a folder of its own; see *Definitions in a folder of their own* |
| `TypeError: sessions= takes a Sessions …` | A plain factory function, or one backend, passed as `sessions=` | Subclass `LocalSessions` |
| `TypeError: … missing 1 required keyword-only argument: 'sessions'` | `Kingfisher(...)`, `run()` or `stream()` called without `sessions=`, with or without a graph | Pass `sessions=LocalSessions()`, or sessions of your own; see *Sessions always given* |
| `ConfigError: … is not recognised by deepagents as running commands …` or `… routes nothing covering …` | A session backend your `open` returned has no shell, or leaves a path unrouted | Subclass `SandboxBackendProtocol`, or route the path; see *For backend authors* |
| `KINGFISHER_BACKEND_FACTORY was renamed …` | The setting's old name is still set | Rename it; see *Renamed after #617* |
| `… is not kept on this host by this session's backend …` | A `path` tool on a backend without local files | Read through `ToolContext`, or give the backend a `host_path` |
| `subagent '…': …/tools/ holds …, which tools: does not list` | A file in a subagent's folder the definition doesn't list | Add it as `{name: …, source: bundled}`, or move it out; see *Subagent bundles* |
| `… lists entries as source: bundled and owns no folder to take them from` | The definition or its folder was renamed, so they no longer pair | Make the folder name and the `name:` match |
| `'bundle' is not a field of this format -- a subagent's own tools and skills are listed where the rest are, …` | A YAML or compiled definition still writes `bundle:` | List the entries with `source: bundled` instead |
| `'bundle' is not a field of this format -- a portable entry carries its own under the plain fields` | A portable `SUBAGENTS` entry still writes `bundle` | Move its contents to `tools` and `skills` |
