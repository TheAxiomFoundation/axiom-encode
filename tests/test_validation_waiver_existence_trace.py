"""An added path selects a waiver only by what that waiver's validation looked for.

The incremental scope used to select every waiver of an added module's search
roots, because validation tests whether paths exist that a waived module's
text names (cross-reference placeholders, same-section subsection imports),
and those tests open nothing. On a train that adds a federal module that
selected every waiver. A full audit with a per-waiver trace now records, for
each waiver, the absent paths whose existence its validation tested
(``probed``), the files it opened and the directories it listed. An added path
selects a waiver when it is one of them, creates a probed directory, or
changes a listed directory; the place and rule-name rules still select too.

Known-bad cases, each of which must select or force the full audit:

- the #3899 shape: ``us/statutes/7/2024/e.yaml`` is added, and a waived
  module tests ``statutes/7/2024`` through the validator's own
  ``_rulespec_import_target_exists``;
- a nested addition that creates a probed directory two levels up;
- an existence test that the hooks do not cover (``os.access``, a listing
  of a file descriptor, ``os.fwalk``, a ``Path.glob`` literal name);
- a trace from another verifier commit, or a claimed verifier commit that is
  not the commit of the running code;
- an untracked file in the audited tree where the base has no directory;
- a listing by a helper of a modeled scan, or by a function of the same name
  in another file.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode import validation_waiver_read_trace as read_trace
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.rule_names_above_and_below import (
    find_rule_names_taken_above_or_below,
)
from axiom_encode.validation_waiver_existence_trace import (
    EXISTENCE_TRACE_SCHEMA,
    build_existence_trace,
)
from axiom_encode.validation_waiver_scope import (
    protected_base_tree_reader,
    select_validation_waiver_scope,
)
from axiom_encode.validation_waivers import DEFAULT_WAIVER_PATH
from tests import test_validation_waiver_read_set_live_trace as live
from tests.test_validation_waiver_incremental_cli import _run_audit
from tests.test_validation_waiver_incremental_cli import (
    audit_repo as _incremental_audit_repo,
)
from tests.test_validation_waiver_scope_rule_lookup import _rules, _write

audit_repo = _incremental_audit_repo

COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
TREE = "c" * 40

# The waived module whose validation tests statute paths that its text names.
PROBING = "us/statutes/7/2015/a.yaml"
# A waived module in another title that tests nothing.
QUIET = "us/statutes/26/32/a.yaml"
# A waived module beside which a module is added (the place rules select it).
NEIGHBOUR = "us/statutes/7/2020/b.yaml"
WAIVERS = [PROBING, QUIET, NEIGHBOUR]
# The #3899 shape: the first module of a statute section that did not exist.
NEW_3899 = "us/statutes/7/2024/e.yaml"


def _repository(root: Path) -> None:
    _write(root, PROBING, _rules(("snap_probe_rule", "0.1")))
    _write(root, QUIET, _rules(("earned_income_rate", "0.34")))
    _write(root, NEIGHBOUR, _rules(("neighbour_rule", "0.2")))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    return root


def _base(root: Path, *added: str):
    """The base revision: the head tree without ``added``."""

    def content(path: str) -> bytes | None:
        return None if path in added else b"format: rulespec/v1\nrules: []\n"

    def is_directory(directory: str) -> bool:
        base = root / directory
        return base.is_dir() and any(
            candidate.is_file() and candidate.relative_to(root).as_posix() not in added
            for candidate in base.rglob("*")
        )

    content.is_directory = is_directory  # type: ignore[attr-defined]
    return content


@pytest.fixture(autouse=True)
def running_commit(monkeypatch):
    """The running encoder is at COMMIT unless a test says otherwise."""

    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT)


def _traced(root: Path, steps: dict[str, object]) -> dict[str, dict]:
    """Run each waiver's steps under the real trace; return its segments."""

    segments: dict[str, dict] = {}
    read_trace.start(root, probes=True)
    try:
        read_trace.drain_segment()
        for path, step in steps.items():
            step()  # type: ignore[operator]
            segments[path] = read_trace.drain_segment(read_trace.drain())
    finally:
        read_trace.stop()
    return segments


def _import_target_probe(root: Path, import_base: str):
    """The validator's own cross-reference placeholder existence test."""

    pipeline = object.__new__(validator_pipeline.ValidatorPipeline)
    pipeline.policy_repo_path = root / "us"

    def step() -> None:
        assert not pipeline._rulespec_import_target_exists(import_base)

    return step


def _nothing() -> None:
    return None


def _trace(segments: dict[str, dict], *, shared=None, commit=COMMIT, tree=TREE):
    return build_existence_trace(
        verifier_commit=commit,
        tree_id=tree,
        checkout="rulespec-us",
        shared=shared or {},
        waivers=segments,
    )


def _select(root: Path, added: tuple[str, ...], trace, **kwargs):
    return select_validation_waiver_scope(
        WAIVERS,
        root=root,
        changed_paths=set(added),
        base_content=kwargs.pop("base_content", None) or _base(root, *added),
        existence_trace=trace,
        verifier_commit=kwargs.pop("verifier_commit", COMMIT),
        base_tree_id=kwargs.pop("base_tree_id", TREE),
        **kwargs,
    )


def _probing_trace(root: Path, import_base: str) -> dict:
    return _trace(
        _traced(
            root,
            {
                PROBING: _import_target_probe(root, import_base),
                QUIET: _nothing,
                NEIGHBOUR: _nothing,
            },
        )
    )


# The trace itself.


def test_the_real_placeholder_check_records_the_paths_it_tests(root: Path):
    segments = _traced(root, {PROBING: _import_target_probe(root, "7/2024")})

    # Both answers of the validator's test: the module file and the directory.
    assert segments[PROBING]["probed"] == [
        "us/statutes/7/2024",
        "us/statutes/7/2024.yaml",
    ]
    assert segments[PROBING]["unhooked"] == {}


def test_present_paths_and_paths_outside_the_root_are_not_probes(
    root: Path, tmp_path: Path
):
    def step() -> None:
        assert (root / PROBING).is_file()
        assert os.path.isdir(root / "us")
        assert not os.path.exists(tmp_path / "outside")
        assert not (root / PROBING).is_dir()  # present, as a file
        with pytest.raises(FileNotFoundError):
            os.stat(root / "us" / "absent.yaml")
        assert not os.path.isfile(root / "us-az" / "x.yaml")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["probed"] == ["us-az/x.yaml", "us/absent.yaml"]


# Known-bad: an existence test the hooks do not record.
def test_an_unhooked_existence_test_is_counted(root: Path):
    def step() -> None:
        assert not os.access(root / "us" / "statutes" / "7" / "2024", os.F_OK)
        with pytest.raises(FileNotFoundError):
            os.listdir(root / "us" / "statutes" / "7" / "2024")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["unhooked"] == {
        "os.access": 1,
        "os.listdir of an absent path": 1,
    }
    assert segments[PROBING]["probed"] == []


def _list_in_helper(directory: Path) -> list[str]:
    return sorted(os.listdir(directory))


def find_sibling_rule_name_collision_issues(directory: Path) -> list[str]:
    """Stands in for the validator scan of the same name (a modeled listing)."""

    sorted(directory.glob("*.yaml"))
    _list_in_helper(directory.parent)
    return sorted(os.listdir(directory))


_THIS_TEST = "tests/test_validation_waiver_existence_trace.py"


def test_a_listing_inside_a_modeled_scan_is_kept_apart(root: Path, monkeypatch):
    monkeypatch.setitem(
        read_trace.MODELED_LISTINGS,
        (_THIS_TEST, "find_sibling_rule_name_collision_issues"),
        "sibling",
    )

    def step() -> None:
        find_sibling_rule_name_collision_issues(root / "us" / "statutes" / "7")
        os.listdir(root / "us" / "statutes" / "26")

    segments = _traced(root, {PROBING: step})

    # The scan's own listings, through the standard library's glob too, are
    # modeled; its helper's listing is not.
    assert segments[PROBING]["listed"] == ["us/statutes", "us/statutes/26"]
    assert segments[PROBING]["listed_modeled"] == {"sibling": ["us/statutes/7"]}


def test_the_rule_name_check_makes_no_read_the_trace_cannot_place(root: Path):
    # QUIET has no folder of its own; an absent folder must not be listed.
    _write(root, "us/statutes/7/2015/a/1.yaml", _rules(("below", "1")))

    def names(path: str):
        return lambda: find_rule_names_taken_above_or_below(
            (root / path).read_text(), root / path
        )

    segments = _traced(root, {PROBING: names(PROBING), QUIET: names(QUIET)})

    for segment in segments.values():
        assert (segment["listed"], segment["unhooked"]) == ([], {})
    assert segments[PROBING]["listed_modeled"] == {"child": ["us/statutes/7/2015/a"]}
    assert segments[QUIET]["listed_modeled"] == {}
    assert {
        "us/statutes/26.yaml",
        "us/statutes/26/32.yaml",
        "us/statutes/26/32/a",
    } <= set(segments[QUIET]["probed"])


# Known-bad: a function of the same name in another file is not the scan.
def test_a_same_named_function_in_another_file_is_not_a_modeled_scan(root: Path):
    def step() -> None:
        find_sibling_rule_name_collision_issues(root / "us" / "statutes" / "7")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["listed_modeled"] == {}
    assert "us/statutes/7" in segments[PROBING]["listed"]


def test_every_modeled_listing_names_a_validator_function():
    # A rename or a move in the validator would silently turn a modeled scan
    # into an unmodeled listing (more selection, never less); keep it exact.
    import inspect

    for module, name in read_trace.MODELED_LISTINGS:
        function = getattr(validator_pipeline, name, None) or getattr(
            validator_pipeline.ValidatorPipeline, name, None
        )
        assert callable(function), name
        source = Path(inspect.getsourcefile(inspect.unwrap(function))).as_posix()
        assert source.endswith("/" + module), (name, source)


# Known-bad: existence tests that leave no probe are counted.
@pytest.mark.parametrize(
    ("pattern", "rglob", "counted"),
    [
        ("*.yaml", False, False),
        ("*.yaml", True, False),
        ("**/*.yaml", False, False),
        ("7/*/a.yaml", False, True),
        ("a.yaml", False, True),
        ("a.yaml", True, True),
    ],
)
def test_a_glob_pattern_with_a_literal_name_is_counted(
    root: Path, pattern: str, rglob: bool, counted: bool
):
    statutes = root / "us" / "statutes"

    def step() -> None:
        list(statutes.rglob(pattern) if rglob else statutes.glob(pattern))

    segment = _traced(root, {PROBING: step})[PROBING]

    method = "rglob" if rglob else "glob"
    globs = {key for key in segment["unhooked"] if "glob" in key}
    if counted:
        assert f"Path.{method} with a literal name" in globs
    else:
        assert globs == set()


def test_listing_or_walking_by_file_descriptor_is_traced(root: Path):
    directory = root / "us" / "statutes" / "7"

    def step() -> None:
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.listdir(descriptor)
            with os.scandir(descriptor):
                pass
            if hasattr(os, "fwalk"):
                for _ in os.fwalk(directory):
                    break
            with pytest.raises(FileNotFoundError):
                os.stat("absent.yaml", dir_fd=descriptor)
        finally:
            os.close(descriptor)

    segment = _traced(root, {PROBING: step})[PROBING]

    # A descriptor of a checkout directory is a listing of that directory.
    assert "us/statutes/7" in segment["listed"]
    assert segment["unhooked"]["os.stat with dir_fd"] == 1
    if hasattr(os, "fwalk"):
        assert segment["unhooked"]["os.fwalk"] == 1


# Known-bad: a listing by a descriptor that the system cannot name.
def test_listing_by_an_unnamed_descriptor_is_counted(root: Path, monkeypatch):
    monkeypatch.setattr(read_trace, "_descriptor_path", lambda descriptor: None)
    directory = root / "us" / "statutes" / "7"

    def step() -> None:
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.listdir(descriptor)
            with os.scandir(descriptor):
                pass
        finally:
            os.close(descriptor)

    segment = _traced(root, {PROBING: step})[PROBING]

    assert segment["unhooked"]["os.listdir of a file descriptor"] == 1
    assert segment["unhooked"]["os.scandir of a file descriptor"] == 1


# Known-bad: os.walk is a frozen module, so its frames name no file path.
def test_the_real_admission_walk_is_a_modeled_listing(root: Path):
    def step() -> None:
        validator_pipeline._reject_rulespec_checkout_symlinks(
            root, label="waiver audit checkout"
        )

    segment = _traced(root, {PROBING: step})[PROBING]

    assert segment["listed"] == []
    assert "" in segment["listed_modeled"]["admission"]
    assert "us/statutes/7" in segment["listed_modeled"]["admission"]


# Known-bad: code imported during a trace tests os capabilities by identity
# (`os.stat in os.supports_dir_fd`); the hooks must keep those answers.
def test_the_probe_hooks_keep_the_os_capability_answers(root: Path):
    names = (
        "supports_dir_fd",
        "supports_fd",
        "supports_follow_symlinks",
        "supports_effective_ids",
    )
    functions = ("stat", "lstat", "access")
    read_trace.start(root, probes=True)
    try:
        during = {
            (name, function): getattr(os, function) in getattr(os, name)
            for name in names
            for function in functions
        }
    finally:
        read_trace.stop()
    for (name, function), answer in during.items():
        original = getattr(os, function)
        while hasattr(original, "__wrapped__"):
            original = original.__wrapped__
        assert answer == (original in getattr(os, name)), (name, function)
    assert during[("supports_dir_fd", "stat")] == (os.stat in os.supports_dir_fd)


def test_a_frozen_standard_library_frame_is_skipped():
    assert read_trace._standard_library("<frozen os>")
    assert not read_trace._standard_library(validator_pipeline.__file__)


def test_a_file_read_by_directory_descriptor_is_traced(root: Path, monkeypatch):
    from axiom_encode.corpus_resolver import (
        UnsafeCorpusPathError,
        read_bounded_regular_file,
    )

    (root / ".axiom").mkdir()
    (root / ".axiom" / "toolchain.toml").write_text("engine = 'x'\n")
    # As in CI: the working directory is the checkout, so a component name
    # alone would read as a root-level path.
    monkeypatch.chdir(root)

    read_trace.start(root, probes=True)
    try:
        read_trace.drain()
        read_bounded_regular_file(
            root, root / ".axiom" / "toolchain.toml", label="pin", max_bytes=64
        )
        with pytest.raises((OSError, UnsafeCorpusPathError)):
            read_bounded_regular_file(
                root, root / ".axiom" / "absent.toml", label="pin", max_bytes=64
            )
        opened = read_trace.drain()
    finally:
        read_trace.stop()

    assert opened == {".axiom/toolchain.toml", ".axiom/absent.toml"}


def test_a_descriptor_listing_under_a_root_in_another_case_is_traced(root: Path):
    spelled = root.parent / root.name.upper()
    if not spelled.is_dir() or os.path.realpath(spelled) != str(spelled):
        pytest.skip("needs a case-insensitive filesystem that keeps the spelling")
    directory = root / "us" / "statutes" / "7"
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        named = read_trace._descriptor_path(descriptor)
    finally:
        os.close(descriptor)
    if named is None:
        pytest.skip("the system cannot name a descriptor's directory")

    read_trace.start(spelled, probes=True)
    try:
        read_trace.drain_segment()
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.listdir(descriptor)
        finally:
            os.close(descriptor)
        segment = read_trace.drain_segment(read_trace.drain())
    finally:
        read_trace.stop()

    assert "us/statutes/7" in segment["listed"]


def test_a_descriptor_path_in_the_disk_case_is_placed_in_the_root(monkeypatch):
    monkeypatch.setattr(read_trace, "_root", os.sep + os.path.join("Work", "Rules"))

    disk = os.sep + os.path.join("work", "rules", "us", "statutes")
    assert read_trace._relative_in_any_case(disk) == "us/statutes"
    assert (
        read_trace._relative_in_any_case(os.sep + os.path.join("work", "rules")) == ""
    )
    outside = os.sep + os.path.join("work", "rulesx", "us")
    assert read_trace._relative_in_any_case(outside) is None


# Known-bad: case folding that changes the length would cut the path wrongly.
@pytest.mark.parametrize(
    ("root_name", "disk_name"), [("STRASSE", "straße"), ("Straße", "STRASSE")]
)
def test_case_folding_that_changes_the_length_places_nothing(
    monkeypatch, root_name, disk_name
):
    monkeypatch.setattr(read_trace, "_root", os.sep + os.path.join("w", root_name))

    disk = os.sep + os.path.join("w", disk_name, "us", "statutes")
    assert read_trace._relative_in_any_case(disk) is None


def test_a_temporary_directory_outside_the_checkout_is_not_counted(root: Path):
    import tempfile

    def step() -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "sub").mkdir()
            (Path(directory) / "sub" / "file").write_text("x")

    segment = _traced(root, {PROBING: step})[PROBING]

    assert segment["unhooked"] == {}


def test_lexists_records_a_probe(root: Path):
    def step() -> None:
        assert not os.path.lexists(root / "us" / "statutes" / "7" / "2024")

    segment = _traced(root, {PROBING: step})[PROBING]

    assert segment["probed"] == ["us/statutes/7/2024"]


# Validator modules must not test existence in ways the trace cannot see.
_BANNED_CALLS = {
    ("os", "fwalk"),
    ("glob", "glob"),
    ("glob", "iglob"),
}
# Existing descriptor-relative uses, by file and function. Each names the
# whole path to the trace or works outside the audited checkout.
_ALLOWED_DIR_FD = {
    # Records its candidate path with the read trace before the opens.
    ("axiom_encode/corpus_resolver.py", "read_bounded_regular_file"),
    # Eval output files live under the eval output directory; the validator
    # imports `evals` for one source-deferral helper only.
    ("axiom_encode/harness/evals.py", "_open_secure_eval_parent"),
    ("axiom_encode/harness/evals.py", "_secure_atomic_eval_write"),
    ("axiom_encode/harness/evals.py", "_ensure_secure_eval_root"),
    ("axiom_encode/harness/evals.py", "_secure_eval_read"),
    ("axiom_encode/harness/evals.py", "_clear_eval_target_artifacts"),
}


def _calls_by_function(node: ast.AST, function: str | None = None):
    """Each call, in source order, with the name of the function that holds it."""

    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Call):
            yield child, function
        name = (
            child.name
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            else function
        )
        yield from _calls_by_function(child, name)


def _validator_modules() -> list[Path]:
    """The validator and the axiom_encode modules it imports directly."""

    source = Path(validator_pipeline.__file__)
    package = source.parents[1]
    modules = {source}
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        if node.level == 1:
            name = f"harness/{node.module.replace('.', '/')}"
        elif node.module.startswith("axiom_encode."):
            name = node.module.removeprefix("axiom_encode.").replace(".", "/")
        else:
            continue
        for candidate in (package / f"{name}.py", package / name / "__init__.py"):
            if candidate.is_file():
                modules.add(candidate)
    return sorted(modules)


def _banned_uses(path: Path, package: Path) -> list[str]:
    label = f"axiom_encode/{path.relative_to(package).as_posix()}"
    found = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node, holder in _calls_by_function(tree):
        function = node.func
        for keyword in node.keywords:
            if keyword.arg and keyword.arg.endswith("dir_fd"):
                if (label, holder) not in _ALLOWED_DIR_FD:
                    found.append(f"{label}:{node.lineno} dir_fd")
        if not isinstance(function, ast.Attribute):
            continue
        owner = function.value
        if isinstance(owner, ast.Name) and (owner.id, function.attr) in _BANNED_CALLS:
            found.append(f"{label}:{node.lineno} {owner.id}.{function.attr}")
        if function.attr in {"glob", "rglob"} and not (
            isinstance(owner, ast.Name) and owner.id == "glob"
        ):
            pattern = node.args[0] if node.args else None
            if not (
                isinstance(pattern, ast.Constant)
                and isinstance(pattern.value, str)
                and not read_trace.glob_tests_literal(
                    pattern.value, recursive=function.attr == "rglob"
                )
            ):
                found.append(f"{label}:{node.lineno} .{function.attr}(...)")
        if function.attr in {"scandir", "listdir"} and node.args:
            argument = node.args[0]
            if isinstance(argument, ast.Name) and argument.id.endswith("fd"):
                found.append(f"{label}:{node.lineno} {function.attr}(descriptor)")
    return found


def test_validator_modules_make_no_existence_test_the_trace_cannot_see():
    modules = _validator_modules()
    package = Path(validator_pipeline.__file__).parents[1]

    assert len(modules) > 10
    assert [use for path in modules for use in _banned_uses(path, package)] == []


# Known-bad: an allowed file is allowed only in its named functions.
def test_a_descriptor_use_in_another_function_of_an_allowed_file_is_found(
    tmp_path: Path,
):
    package = tmp_path / "axiom_encode"
    package.mkdir()
    module = package / "corpus_resolver.py"
    module.write_text(
        "import os\n"
        "def read_bounded_regular_file():\n"
        "    os.open('x', 0, dir_fd=3)\n"
        "def other():\n"
        "    os.open('x', 0, dir_fd=3)\n"
    )

    assert _banned_uses(module, package) == ["axiom_encode/corpus_resolver.py:5 dir_fd"]


def test_the_static_check_finds_each_banned_form(tmp_path: Path):
    package = tmp_path / "axiom_encode"
    package.mkdir()
    module = package / "sample.py"
    module.write_text(
        "import glob, os\n"
        "glob.glob('x')\n"
        "os.fwalk('x')\n"
        "os.stat('x', dir_fd=3)\n"
        "path.glob('7/*/a.yaml')\n"
        "path.rglob(pattern)\n"
        "os.scandir(parent_fd)\n"
        "path.rglob('*.yaml')\n"
    )

    assert [use.split(" ", 1)[1] for use in _banned_uses(module, package)] == [
        "glob.glob",
        "os.fwalk",
        "dir_fd",
        ".glob(...)",
        ".rglob(...)",
        "scandir(descriptor)",
    ]


def test_a_probing_trace_audits_each_waiver_in_a_fresh_spawned_process(root: Path):
    read_trace.start(root, probes=True)
    try:
        arguments = read_trace.pool_arguments()
    finally:
        read_trace.stop()

    assert arguments["max_tasks_per_child"] == 1
    assert arguments["mp_context"].get_start_method() == "spawn"
    assert arguments["initargs"] == (os.path.realpath(root), True)


# The selection.


# Known-bad: the #3899 shape.
def test_an_added_module_creating_a_probed_directory_selects_the_waiver(root: Path):
    trace = _probing_trace(root, "7/2024")
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), trace)

    assert selection.scope == "incremental"
    assert selection.paths == (PROBING,)
    assert selection.reasons[PROBING] == [
        "validation tested whether directory us/statutes/7/2024 exists, which "
        f"added path creates: {NEW_3899}"
    ]


# Known-bad: an untracked file in the audited tree must not stand in for a
# directory that the protected base tree does not have.
def test_the_base_tree_decides_which_directories_an_added_path_creates(
    root: Path, tmp_path: Path
):
    trace = _probing_trace(root, "7/2024")
    ledger = b"validate_failures: {}\n"
    _write(root, DEFAULT_WAIVER_PATH, ledger.decode())
    base = tmp_path / "base" / "rulespec-us"
    shutil.copytree(root, base)
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))
    # Untracked, not a changed path: the head tree now has `7/2024`.
    _write(root, "us/statutes/7/2024/stray.yaml", _rules(("stray_rule", "0.6")))
    reader = protected_base_tree_reader(base, ledger=ledger, root=root)

    selection = _select(root, (NEW_3899,), trace, base_content=reader)

    assert selection.scope == "incremental"
    assert PROBING in selection.paths
    assert "which added path creates" in selection.reasons[PROBING][0]


def test_the_base_tree_reader_answers_directories_by_exact_name(tmp_path: Path):
    base = tmp_path / "base"
    _write(base, "us/statutes/7/2015/a.yaml", "rules: []\n")
    _write(base, DEFAULT_WAIVER_PATH, "validate_failures: {}\n")
    (base / "us" / "link").symlink_to(base / "us" / "statutes")
    reader = protected_base_tree_reader(base, ledger=b"validate_failures: {}\n")

    assert reader.is_directory("us/statutes/7")
    assert not reader.is_directory("us/statutes/7/2024")
    assert not reader.is_directory("us/statutes/7/2015/a.yaml")
    assert not reader.is_directory("US/statutes")
    with pytest.raises(ValueError, match="symbolic link"):
        reader.is_directory("us/link")


def test_a_base_reader_that_cannot_answer_directories_forces_the_full_audit(
    root: Path,
):
    trace = _probing_trace(root, "7/2024")
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    def content(path: str) -> bytes | None:
        return None

    selection = _select(root, (NEW_3899,), trace, base_content=content)

    assert selection.scope == "full"
    assert "which directories the base has" in selection.fallback_reason


# The trace's case folding: a probe recorded in another spelling still counts.
def test_a_probe_in_another_spelling_still_selects_the_waiver(root: Path):
    segments = {
        PROBING: {"opened": [], "probed": ["US/Statutes/7/2024"], "listed": []},
        QUIET: {},
        NEIGHBOUR: {},
    }
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments))

    assert selection.paths == (PROBING,)


def test_without_a_trace_an_added_module_still_selects_its_search_roots(root: Path):
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = select_validation_waiver_scope(
        WAIVERS, root=root, changed_paths={NEW_3899}, base_content=_base(root, NEW_3899)
    )

    assert selection.paths == tuple(sorted(WAIVERS))


# Known-bad: a nested addition creates the probed directory two levels up.
def test_a_nested_addition_creating_a_probed_directory_selects_the_waiver(
    root: Path,
):
    trace = _probing_trace(root, "7/2024")
    nested = "us/statutes/7/2024/e/1.yaml"
    _write(root, nested, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (nested,), trace)

    assert selection.paths == (PROBING,)
    assert "directory us/statutes/7/2024 exists" in selection.reasons[PROBING][0]


def test_an_added_module_at_a_probed_path_selects_the_waiver(root: Path):
    trace = _probing_trace(root, "7/2015/z")
    added = "us/statutes/7/2015/z.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)

    assert PROBING in selection.paths
    assert (
        f"validation tested whether added path exists: {added}"
        in selection.reasons[PROBING]
    )


def test_an_added_module_in_a_listed_directory_selects_the_waiver(root: Path):
    segments = _traced(
        root,
        {
            PROBING: lambda: os.listdir(root / "us" / "statutes" / "26"),
            QUIET: _nothing,
            NEIGHBOUR: _nothing,
        },
    )
    added = "us/statutes/26/99/a.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), _trace(segments))

    assert selection.paths == (PROBING,)
    assert selection.reasons[PROBING] == [
        "validation listed directory us/statutes/26, whose entries added path "
        f"changes: {added}"
    ]


# Positive: no waiver looked for the added module; only the place rules select.
def test_an_added_module_that_no_waiver_probed_selects_only_by_place(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"  # a sibling of NEIGHBOUR
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)
    empty = _trace({path: {} for path in WAIVERS})
    place_only = _select(root, (added,), empty)

    assert selection.scope == place_only.scope == "incremental"
    assert selection.paths == place_only.paths == (NEIGHBOUR,)
    assert selection.reasons == place_only.reasons


def test_a_waiver_without_a_record_is_selected(root: Path):
    segments = _traced(root, {QUIET: _nothing, NEIGHBOUR: _nothing})
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments))

    assert selection.paths == (PROBING,)
    assert "no record of this waiver" in selection.reasons[PROBING][0]


# Known-bad: an unhooked existence test forces the full audit.
def test_an_unhooked_existence_test_forces_the_full_audit(root: Path):
    segments = _traced(
        root,
        {
            PROBING: lambda: os.access(root / "us" / "statutes" / "7", os.F_OK),
            QUIET: _nothing,
            NEIGHBOUR: _nothing,
        },
    )
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments))

    assert selection.scope == "full"
    assert "did not hook" in selection.fallback_reason


# Known-bad: a trace of another verifier commit forces the full audit.
def test_a_trace_from_another_verifier_commit_forces_the_full_audit(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace, verifier_commit=OTHER_COMMIT)

    assert selection.scope == "full"
    assert "verifier commit" in selection.fallback_reason


# Known-bad: the caller claims the trace's commit, but other code runs.
@pytest.mark.parametrize("running", [OTHER_COMMIT, None], ids=["other", "unknown"])
def test_a_claimed_commit_that_is_not_the_running_code_forces_the_full_audit(
    monkeypatch, tmp_path: Path, running
):
    trace_file = tmp_path / "existence.json"
    trace_file.write_text(json.dumps(_trace({})))
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: running)
    args = type(
        "Args",
        (),
        {
            "existence_trace": trace_file,
            "verifier_commit": COMMIT,
            "protected_base_tree_id": TREE,
        },
    )()

    arguments = cli._existence_trace_selection_arguments(args)

    assert arguments["verifier_commit"] is None


def test_the_claimed_commit_passes_when_it_is_the_running_code(tmp_path: Path):
    trace_file = tmp_path / "existence.json"
    trace_file.write_text(json.dumps(_trace({})))
    args = type(
        "Args",
        (),
        {
            "existence_trace": trace_file,
            "verifier_commit": COMMIT,
            "protected_base_tree_id": TREE,
        },
    )()

    assert cli._existence_trace_selection_arguments(args)["verifier_commit"] == COMMIT


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"verifier_commit": None}, "verifier commit was not given"),
        ({"verifier_commit": "main"}, "verifier commit was not given"),
        ({"base_tree_id": "d" * 40}, "not of the protected base tree"),
        ({"base_tree_id": None}, "base tree id was not given"),
    ],
)
def test_a_trace_that_is_not_bound_to_this_run_forces_the_full_audit(
    root: Path, change, expected
):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace, **change)

    assert selection.scope == "full"
    assert expected in selection.fallback_reason


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda trace: trace.update(schema="other"),
        lambda trace: trace.update(checkout="rulespec-us-tn"),
        lambda trace: (
            trace.update(unhooked=0)
            or trace["waivers"][PROBING].update(unhooked={"os.access": 1})
        ),
        lambda trace: trace["waivers"][PROBING].update(probed=["../outside"]),
        lambda trace: trace["shared"].pop("listed"),
    ],
)
def test_a_malformed_trace_forces_the_full_audit(root: Path, corrupt):
    trace = _probing_trace(root, "7/2024")
    corrupt(trace)
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)

    assert selection.scope == "full"
    assert selection.fallback_reason.startswith("existence trace cannot decide")


def test_a_trace_without_the_base_tree_forces_the_full_audit(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = select_validation_waiver_scope(
        WAIVERS,
        root=root,
        changed_paths={added},
        existence_trace=trace,
        verifier_commit=COMMIT,
        base_tree_id=TREE,
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        "an existence trace needs the protected base tree"
    )


def test_an_added_path_in_the_shared_record_forces_the_full_audit(root: Path):
    shared = _traced(root, {"shared": _import_target_probe(root, "7/2024")})["shared"]
    segments = {path: {} for path in WAIVERS}
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments, shared=shared))

    assert selection.scope == "full"
    assert selection.fallback_reason.startswith("shared by every waiver")


# The audit command writes the trace only on request, with a resolved commit.


def _write_trace_args(path: Path, commit: str | None = COMMIT) -> dict:
    return {"write_existence_trace": path, "verifier_commit": commit}


def test_the_full_audit_writes_one_record_per_waiver(audit_repo, capsys, tmp_path):
    output = tmp_path / "trace" / "existence.json"
    output.parent.mkdir()

    code, _report, executed = _run_audit(
        audit_repo, capsys, execution_inputs=_write_trace_args(output)
    )

    assert code == 0
    record = json.loads(output.read_text())
    assert record["schema"] == EXISTENCE_TRACE_SCHEMA
    assert record["verifier_commit"] == COMMIT
    assert record["checkout"] == "rulespec-us"
    assert len(record["tree_id"]) == 40
    assert record["unhooked"] == 0
    # The test double audits no waiver in a worker, so none has a record and
    # each would be selected for any added path.
    assert record["waivers"] == {}
    assert set(executed) == set(audit_repo.paths)


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"verifier_commit": None}, "requires --verifier-commit"),
        ({"verifier_commit": "main"}, "requires --verifier-commit"),
        ({"scope": "incremental"}, "requires --scope full"),
        ({"verifier_commit": OTHER_COMMIT}, "not the commit of the running encoder"),
    ],
)
def test_the_trace_needs_a_resolved_commit_and_a_full_audit(
    audit_repo, capsys, tmp_path, inputs, message
):
    arguments = _write_trace_args(tmp_path / "existence.json")
    arguments.update(inputs)

    with pytest.raises(ValueError, match=message):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


def test_the_trace_is_never_written_inside_the_checkout(audit_repo, capsys):
    arguments = _write_trace_args(audit_repo.root / "existence.json")

    with pytest.raises(ValueError, match="inside the checked repository"):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


class _RecordingExecutor:
    """Runs each task in-process and keeps the pool arguments it was given."""

    created: list[dict] = []

    def __init__(self, **kwargs):
        type(self).created.append(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        future = cli.concurrent.futures.Future()
        # A fresh process records only its own task.
        read_trace.drain()
        read_trace.drain_segment()
        future.set_result(fn(*args))
        return future


def test_a_probing_audit_keeps_one_record_per_waiver_even_on_one_worker(
    root: Path, monkeypatch
):
    def chunk(paths, root_text, *rest):
        (path,) = paths
        # The task's validation tests whether a path exists.
        os.path.exists(Path(root_text) / f"{path}.probe")
        return [{"path": path, "passed": True, "fingerprint": "f", "outcome": {}}]

    class Release:
        name = "release"
        content_sha256 = "0" * 64
        public_key = None

    Release.root = root
    monkeypatch.setenv(cli._WAIVER_AUDIT_WORKERS_ENV, "1")
    monkeypatch.setattr(cli, "_fingerprint_waiver_chunk", chunk)
    monkeypatch.setattr(
        cli, "load_rulespec_local_corpus_release", lambda *args: Release()
    )
    monkeypatch.setattr(
        cli.concurrent.futures, "ProcessPoolExecutor", _RecordingExecutor
    )
    _RecordingExecutor.created = []
    read_trace.start(root, probes=True)
    try:
        rows = cli._fingerprint_validation_waiver_modules_parallel(
            [Path(QUIET), Path(PROBING)],
            root=root,
            corpus_path=root,
            axiom_rules_path=root,
        )
        _shared, waivers = read_trace.waiver_segments()
    finally:
        read_trace.stop()

    assert [row["path"] for row in rows] == sorted([QUIET, PROBING])
    # One worker, yet not the serial path: each waiver in a fresh process.
    (arguments,) = _RecordingExecutor.created
    assert arguments["max_tasks_per_child"] == 1
    assert arguments["mp_context"].get_start_method() == "spawn"
    assert {path: record["probed"] for path, record in waivers.items()} == {
        PROBING: [f"{PROBING}.probe"],
        QUIET: [f"{QUIET}.probe"],
    }


# The real validator, with the real engine, on the live-trace repository.

traced_repository = live.traced_repository


@pytest.mark.parametrize("index", range(len(live._CASE.values)))
def test_real_validation_makes_no_unhooked_existence_test(
    traced_repository, index: int
):
    root, corpus, release, engine = traced_repository
    module = live._CASE.module_path(index)
    validator_pipeline._rulespec_executable_index_for_roots.cache_clear()
    read_trace.start(root, probes=True)
    try:
        read_trace.drain_segment()
        results = cli._fingerprint_validation_waiver_modules(
            [Path(module)],
            root=root,
            corpus_path=corpus,
            axiom_rules_path=engine,
            corpus_release=release,
        )
        segment = read_trace.drain_segment(read_trace.drain())
    finally:
        read_trace.stop()

    assert results[0]["path"] == module
    assert segment["unhooked"] == {}
    assert module in segment["opened"]
    # The placement index walk is a modeled listing, not a listed directory.
    assert "index" in segment["listed_modeled"]
    record = _trace({module: segment})
    assert record["unhooked"] == 0


def test_the_running_commit_of_a_source_checkout_is_its_clean_head(
    monkeypatch, tmp_path: Path
):
    from axiom_encode import validation_waiver_existence_trace as existence

    def run(arguments, capture_output, text, check, timeout):
        command = arguments[3]
        if command == "ls-files" and not tracked:
            raise existence.subprocess.CalledProcessError(1, arguments)
        if command == "status":
            if "--untracked-files=all" in arguments:
                # Ignored files are listed too, so stray bytecode is seen.
                output = untracked if "--ignored" in arguments else ""
            else:
                output = changes
        else:
            output = {"rev-parse": COMMIT + "\n", "ls-files": "__init__.py\n"}[command]
        return type("Done", (), {"stdout": output})()

    monkeypatch.setattr(
        existence.importlib.metadata,
        "distribution",
        lambda name: (_ for _ in ()).throw(
            existence.importlib.metadata.PackageNotFoundError(name)
        ),
    )
    monkeypatch.setattr(existence.subprocess, "run", run)
    changes, untracked, tracked = "", "", True
    assert existence.running_verifier_commit() == COMMIT
    changes = " M src/axiom_encode/cli.py\n"
    assert existence.running_verifier_commit() is None
    # Known-bad: an untracked module in the package runs but is not HEAD.
    changes, untracked = "", "?? src/axiom_encode/extra.py\n"
    assert existence.running_verifier_commit() is None
    # Bytecode that the interpreter caches as it imports is expected.
    untracked = "!! src/axiom_encode/__pycache__/cli.cpython-313.pyc\n"
    assert existence.running_verifier_commit() == COMMIT
    # Known-bad: untracked (not ignored) bytecode, which no ignore rule covers.
    untracked = "?? src/axiom_encode/__pycache__/x.pyc\n"
    assert existence.running_verifier_commit() is None
    # Known-bad: bytecode in a cache directory nested in a cache directory.
    untracked = "!! src/axiom_encode/__pycache__/__pycache__/x.pyc\n"
    assert existence.running_verifier_commit() is None
    # Known-bad: an ignored file that can run (a legacy .pyc beside no source).
    untracked = "!! src/axiom_encode/stale.pyc\n"
    assert existence.running_verifier_commit() is None
    # Known-bad: a package copy inside another repository.
    untracked, tracked = "", False
    assert existence.running_verifier_commit() is None


def test_the_running_commit_of_a_vcs_install_is_its_recorded_commit(monkeypatch):
    from axiom_encode import validation_waiver_existence_trace as existence

    package = Path(existence.__file__).resolve().parent
    located = {"path": package / "__init__.py"}

    class Distribution:
        def locate_file(self, name):
            return located["path"]

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps(
                {"url": "https://example.invalid", "vcs_info": {"commit_id": COMMIT}}
            )

    def no_git(arguments, capture_output, text, check, timeout):
        raise existence.subprocess.CalledProcessError(128, arguments)

    monkeypatch.setattr(
        existence.importlib.metadata, "distribution", lambda name: Distribution()
    )
    monkeypatch.setattr(existence.subprocess, "run", no_git)
    assert existence.running_verifier_commit() == COMMIT
    # Known-bad: the record belongs to files that are not the imported ones.
    located["path"] = Path("/elsewhere/site-packages/axiom_encode/__init__.py")
    assert existence.running_verifier_commit() is None
