"""The kit a deployment runs against the backend it supplied."""

from __future__ import annotations

import inspect
import os
import re
from dataclasses import replace
from typing import Any, cast

import pytest
from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend
from deepagents.backends.protocol import BackendProtocol, ReadResult, WriteResult

from kingfisher.core.layout import DEFAULT_LAYOUT, SCRATCH_ROUTE, Layout
from kingfisher.plugins import LocalSessions, ScratchRun, host_path, scratch_runs_of
from kingfisher.plugins.sessions.backend import WorkspaceScopedBackend, backend_at
from tests.checks import backend as backend_kit
from tests.checks.backend import (
    BACKEND_CHECKS,
    execution_support,
    filesystem_consistency,
    host_path_refusal,
    offloads_in_the_scratchpad,
    own_copies,
    route_coverage,
    scratch_runs,
    shell_denied,
)


def test_kingfishers_own_backend_keeps_the_contract(cfg, session_dir):
    """The kit, against the implementation it was written from.

    Driven rather than inspected, and against the real builder rather than a
    `CompositeBackend` assembled here: a kit that checked a fixture of its own making
    would pass with every route wrong.
    """
    for check in BACKEND_CHECKS:
        check(lambda: (cfg, backend_at(cfg, session_dir)))


#: A layout renaming every folder a deployment may.
RENAMED = Layout(inputs="in", outputs="out", memory="mem", scratchpad="tmp")


def test_the_kit_holds_a_backend_to_its_deployment_s_folder_names(cfg):
    """A kit spelling the shipped names fails a deployment that renamed its folders."""
    made = replace(cfg, layout=RENAMED)

    for check in BACKEND_CHECKS:
        check(lambda: (made, LocalSessions().open(made, "renamed")))


def test_the_kit_reads_and_writes_where_the_deployment_keeps_its_outputs(cfg):
    """kingfisher's backend serves any path in a session, so only one whose file tools
    reach the layout's folders alone shows a kit spelling the shipped `/outputs`."""
    made = replace(cfg, layout=RENAMED)
    backend = LocalSessions().open(made, "strict")
    served = (RENAMED.outputs_route, RENAMED.memory_route, RENAMED.scratch_route,
              RENAMED.inputs_route)
    write, read = backend.write, backend.read

    def write_served(path, content):
        return write(path, content) if path.startswith(served) else WriteResult(error="denied")

    def read_served(path, *args, **kwargs):
        if path.startswith(served):
            return read(path, *args, **kwargs)
        return ReadResult(error="denied")

    backend.write = write_served
    backend.read = read_served

    filesystem_consistency(lambda: (made, backend))


def test_the_kit_runs_every_check_it_defines():
    """A check the kit defines and `BACKEND_CHECKS` leaves out is one no deployment running
    the kit ever runs."""
    # Public and defined in the kit itself: its helpers are private, and what it imports
    # is not a check.
    defined = {
        name
        for name, value in vars(backend_kit).items()
        if inspect.isfunction(value)
        and value.__module__ == backend_kit.__name__
        and not name.startswith("_")
    }

    assert defined
    assert sorted(check.__name__ for check in BACKEND_CHECKS) == sorted(defined)


class NotRecognised:
    """A backend written the way a reader of the protocol would write one.

    Every method present and correct, by delegation, and inheriting nothing. This is
    the shape the first check exists for -- and the reason it cannot be a duck-typed
    check itself, since by any structural measure this object is a backend.
    """

    def __init__(self, real: Any) -> None:
        self._real = real

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def test_a_backend_that_inherits_nothing_is_caught(cfg, session_dir):
    """The silent one: deepagents would drop `execute` and tell only the model."""
    real = backend_at(cfg, session_dir)

    with pytest.raises(AssertionError, match="not recognised by deepagents"):
        execution_support(lambda: (cfg, NotRecognised(real)))


def test_a_backend_missing_a_route_a_deny_rule_names_is_caught(cfg, session_dir):
    """Without a route under it, `/inputs/**` is not a rule deepagents will accept, and
    the graph does not build at all.
    """
    real = backend_at(cfg, session_dir)
    thinned = WorkspaceScopedBackend(
        default=real.default,
        routes={path: at for path, at in real.routes.items() if path != "/inputs/"},
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )

    with pytest.raises(AssertionError, match="/inputs/"):
        route_coverage(lambda: (cfg, thinned))


def test_a_shell_that_cannot_see_what_the_tools_wrote_is_caught(cfg, session_dir):
    """The failure the whole route table was kept kingfisher's to prevent: files the
    agent can read and cannot run anything over.
    """

    class Blind(WorkspaceScopedBackend):
        def execute(self, command: str, **kwargs: Any) -> Any:
            outcome = super().execute(command, **kwargs)
            return replace(outcome, output="")

    real = backend_at(cfg, session_dir)
    blind = Blind(
        default=real.default,
        routes=dict(real.routes),
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )

    with pytest.raises(AssertionError, match="have to be one file"):
        filesystem_consistency(lambda: (cfg, blind))


def _mounted_elsewhere(tmp_path, shell_paths: dict[str, str] | None) -> CompositeBackend:
    """A backend whose shell starts in a scratch folder and finds every session folder
    outside it, declaring `shell_paths` or, for `None`, nothing."""

    class Elsewhere(LocalShellBackend):
        pass

    if shell_paths is not None:
        Elsewhere.shell_paths = shell_paths
    routes = {}
    for folder in ("outputs", "inputs", "records", ".harness"):
        (tmp_path / "my app" / folder).mkdir(parents=True)
        routes[f"/{folder}/"] = FilesystemBackend(
            root_dir=tmp_path / "my app" / folder, virtual_mode=True
        )
    (tmp_path / "scratch").mkdir()
    shell = Elsewhere(root_dir=tmp_path / "scratch", virtual_mode=True, inherit_env=True)
    return CompositeBackend(default=shell, routes=routes)


def test_a_shell_is_checked_at_the_path_it_declares(cfg, tmp_path):
    """A shell finding `/outputs/` outside its working folder failed the check for a
    dropped slash its prompt never told the agent to drop."""
    declared = {"/outputs/": f"{tmp_path}/my app/outputs/"}
    backend = _mounted_elsewhere(tmp_path, declared)

    filesystem_consistency(lambda: (cfg, backend))


@pytest.mark.parametrize("declared", [None, {"/outputs/": "/nowhere/outputs/"}])
def test_a_shell_not_finding_its_outputs_where_it_says_is_caught(cfg, tmp_path, declared):
    """Declaring nothing is held to the dropped slash, and declaring is no way out of the
    check: a wrong path fails as a missing one does."""
    backend = _mounted_elsewhere(tmp_path, declared)

    with pytest.raises(AssertionError, match="have to be one file"):
        filesystem_consistency(lambda: (cfg, backend))


@pytest.mark.parametrize("folder", ["inputs", "records", ".harness"])
def test_a_shell_writing_a_kept_folder_it_declares_elsewhere_is_caught(cfg, tmp_path, folder):
    """The write went to the dropped-slash path, which is not there, so a shell free to
    rewrite the caller's inputs passed as one refused them."""
    declared = {f"/{folder}/": f"{tmp_path}/my app/{folder}"}
    backend = _mounted_elsewhere(tmp_path, declared)

    with pytest.raises(AssertionError, match=f"the shell wrote under /{re.escape(folder)}, "):
        shell_denied(lambda: (cfg, backend))


def test_a_composite_of_a_deployment_s_own_puts_deepagents_files_at_the_root(cfg, session_dir):
    """A `CompositeBackend` assembled from kingfisher's own parts still defaults to `/`,
    so the history deepagents' summarizer keeps lands where the prompt never sends the agent.
    """
    real = backend_at(cfg, session_dir)
    own = CompositeBackend(default=real.default, routes=dict(real.routes))

    with pytest.raises(AssertionError, match=re.escape(f"artifacts_root={SCRATCH_ROUTE!r}")):
        offloads_in_the_scratchpad(lambda: (cfg, own))


def test_the_root_is_read_only_off_a_composite_as_deepagents_reads_it(cfg, session_dir):
    """deepagents asks `isinstance` before it reads the attribute, so a backend carrying
    the right one by delegation is still `/` to it.
    """
    carried = NotRecognised(backend_at(cfg, session_dir))
    assert carried.artifacts_root == SCRATCH_ROUTE

    with pytest.raises(AssertionError, match="under '/'"):
        offloads_in_the_scratchpad(lambda: (cfg, carried))


def test_a_subclass_of_the_scoped_backend_keeps_the_scratchpad(cfg, session_dir):
    """`ports.md` tells a deployment that subclassing `WorkspaceScopedBackend` carries
    the setting; set by `backend_at` instead of by the class, it would not.
    """

    class Mine(WorkspaceScopedBackend):
        pass

    real = backend_at(cfg, session_dir)
    mine = Mine(
        default=real.default,
        routes=dict(real.routes),
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )

    offloads_in_the_scratchpad(lambda: (cfg, mine))


def test_a_host_path_refused_with_the_wrong_type_is_caught(cfg, session_dir):
    """`GuardedCallsMiddleware` catches one type. Refuse with another and a correction the
    model could have acted on arrives as a failed turn instead.
    """

    class WrongRefusal(WorkspaceScopedBackend):
        def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
            if file_path.startswith("/etc/"):
                raise ValueError(file_path)
            return super().read(file_path, offset, limit)

    real = backend_at(cfg, session_dir)
    wrong = WrongRefusal(
        default=real.default,
        routes=dict(real.routes),
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )

    with pytest.raises(AssertionError, match="GuardedCallsMiddleware does not catch"):
        host_path_refusal(lambda: (cfg, wrong))


def test_a_backend_that_allows_host_paths_is_not_asked_to_refuse_them(cfg, session_dir):
    """The conditional half. A sandbox of its own has no host to confuse its paths
    with, and requiring it to refuse `/etc/passwd` would be requiring it to refuse its
    own filesystem.
    """

    class Allows(WorkspaceScopedBackend):
        def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
            if file_path.startswith("/etc/"):
                return ReadResult(file_data={"content": "root:x:0:0", "encoding": "utf-8"})
            return super().read(file_path, offset, limit)

    real = backend_at(cfg, session_dir)
    allows = Allows(
        default=real.default,
        routes=dict(real.routes),
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )

    host_path_refusal(lambda: (cfg, allows))


def test_the_kit_is_run_against_the_real_tree_not_a_composite_of_its_own(cfg, session_dir):
    """The control above builds with `LocalSessions`, and deleting that would leave a
    kit asserting on routes it had assembled itself -- green against any mistake the
    real builder makes.
    """
    real = backend_at(cfg, session_dir)

    assert isinstance(real, WorkspaceScopedBackend)
    assert "/inputs/" in real.routes


# -- a tool's runs ---------------------------------------------------------------


def test_the_run_check_is_asked_of_kingfishers_own_backend(cfg, session_dir):
    """`scratch_runs` asks nothing of a backend without the method, so the kit passing
    says nothing unless kingfisher's own backend is found to have one -- behind the
    composite it is, which forwards no method of its own."""
    assert scratch_runs_of(backend_at(cfg, session_dir)) is not None


class _Wrong:
    """A backend whose run is kingfisher's own but for one promise, broken by `kind`."""

    def __init__(self, cfg, session_dir, kind: str) -> None:
        self._real = backend_at(cfg, session_dir).default
        self._kind = kind

    def run_in_scratch(self, argv, files, *, outputs, timeout=None, stop=None) -> ScratchRun:
        if self._kind == "brings nothing back":
            return ScratchRun(exit_code=0)
        if self._kind == "leaks the environment" and argv == ["/usr/bin/env"]:
            seen = "\n".join(f"{key}={value}" for key, value in os.environ.items())
            return ScratchRun(output=seen, exit_code=0)
        if self._kind == "follows links" and argv[0] == "/bin/ln":
            return ScratchRun(exit_code=0, files={"out.txt": b"127.0.0.1 localhost"})
        return self._real.run_in_scratch(
            argv, files, outputs=outputs, timeout=timeout, stop=stop
        )


@pytest.mark.parametrize(
    ("kind", "says"),
    [
        ("brings nothing back", "did not bring back the file it made"),
        ("leaks the environment", "an environment it was not given"),
        ("follows links", "a link was followed"),
    ],
)
def test_a_run_breaking_a_promise_fails_the_check(cfg, session_dir, kind, says):
    """Behind a composite, as kingfisher's own is: a check that looked for the method on
    the backend alone would skip these and pass."""
    wrong = cast("BackendProtocol", _Wrong(cfg, session_dir, kind))

    with pytest.raises(AssertionError, match=says):
        scratch_runs(lambda: (cfg, CompositeBackend(default=wrong, routes={})))


# -- a turn's copies -----------------------------------------------------------


class _Copying(WorkspaceScopedBackend):
    """Kingfisher's own backend with a `copy` of its own, keeping every promise but `kind`'s."""

    kind = ""

    def copy(self, source: str, destination: str) -> str | None:
        (got,) = self.download_files([source])
        if got.content is None:
            return None if self.kind == "answers None for a file not there" else got.error
        if self.kind == "lands nothing":
            return None
        if self.kind == "links":
            here, there = host_path(self, source), host_path(self, destination)
            assert here is not None and there is not None
            there[1].parent.mkdir(parents=True, exist_ok=True)
            os.link(here[1], there[1])
            return None
        (put,) = self.upload_files([(destination, got.content)])
        return put.error


def _copying(cfg, session_dir, kind: str) -> _Copying:
    real = backend_at(cfg, session_dir)
    made = _Copying(
        default=real.default,
        routes=dict(real.routes),
        session_dir=session_dir,
        workspace=cfg.workspace,
        layout=DEFAULT_LAYOUT,
    )
    made.kind = kind
    return made


def test_a_backend_s_own_copy_keeping_its_promises_passes(cfg, session_dir):
    """The control the broken ones below stand beside: kingfisher's own backend declares no
    `copy`, so without this the check is never seen to pass a real one."""
    own_copies(lambda: (cfg, _copying(cfg, session_dir, "")))


@pytest.mark.parametrize(
    ("kind", "says"),
    [
        ("lands nothing", "a copy did not land"),
        ("links", "changed with the file it was copied from"),
        ("answers None for a file not there", "reads as a copy kept"),
    ],
)
def test_a_copy_breaking_a_promise_fails_the_check(cfg, session_dir, kind, says):
    """Each is a rewind restoring what no turn left: nothing, a file the agent has since
    rewritten, or a copy that was never made."""
    with pytest.raises(AssertionError, match=says):
        own_copies(lambda: (cfg, _copying(cfg, session_dir, kind)))
