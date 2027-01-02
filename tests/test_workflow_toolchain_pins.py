"""Every workflow's toolchain comes from a pin, and the test suite runs on the lock.

``ci.yml`` and ``signing-supervisor.yml`` used to build the test environment
with ``uv venv`` plus ``uv pip install -e ".[dev]"``, which ignores ``uv.lock``
and floats every ``>=`` dependency to the index's latest release. CI run
36166075448 (2026-09-25) ran the suite on sqlite-utils 4.2.1, cryptography
50.0.1 and supabase 2.31.0 while the lock, and so every production
``uv sync --locked``, pinned 3.39, 46.0.3 and 2.27.3. The lint job installed
the latest ruff rather than the locked one. ``ci.yml`` also tag-pinned its
actions, and five ``setup-uv`` steps in four workflows had no ``version`` or
pinned another release. These tests fail if any of that comes back.

Commands are found with ``tests/workflow_shell.py``, which reads each ``run:``
script as bash does and parses uv calls against the pinned uv's option table.
Its threat model is an accidental regression in a reviewed workflow written in
ordinary shell, not deliberately obfuscated bash. It fails closed on the
constructs its docstring lists, but a command assembled in a variable or a
script run by path is out of its reach.

These static checks are defense in depth. What this PR promises, that the
suite runs on the lock, is checked directly at run time:
test_the_test_environment_is_exactly_the_locked_set compares every installed
distribution with ``uv export --locked --extra dev`` in CI, whatever shell
built the environment.

Out of scope:
- what ``uv pip install --target`` stages for the verification and
  axiom-compose runtimes, which ``test_verification_site_packages_lock.py``
  holds to their locks;
- ``uv version --bump``, which re-locks without ``--frozen`` (#1730);
- programs named by a variable, such as ``"$PYBIN" -m pip``.
"""

from __future__ import annotations

import copy
import functools
import importlib.metadata
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from collections import defaultdict
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tests import workflow_shell
from tests.environment_assertions import Names, environment_variable
from tests.workflow_shell import Command, UnanalyzableScript

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
UV_OPTIONS = workflow_shell.load_uv_options()

# workflow -> jobs whose environment runs the repository's tests or linters.
TEST_ENVIRONMENTS = {
    "ci.yml": {"test", "real-engine", "quick-tests", "lint", "replay-benchmark"},
    "signing-supervisor.yml": {"build-and-test"},
}
# The only `if:` a test job may have, exactly: one that skips the whole job, so
# no test in it runs without the runtime check. ci.yml skips its test shards
# and real-engine on a draft pull request, where its test (3.13) check fails
# (tests/test_ci_shards.py), and runs quick-tests only there.
FULL_RUN_CONDITION = (
    "github.event_name != 'pull_request' || !github.event.pull_request.draft"
)
# They also skip on a pull request that the bump-proof job proved to be exactly
# a version bump; the merge queue runs them on the tree that lands.
SUITE_RUN_CONDITION = (
    f"${{{{ !cancelled() && ({FULL_RUN_CONDITION}) && "
    "!(needs.bump-proof.result == 'success' && "
    "needs.bump-proof.outputs.short == 'true') }}"
)
TEST_JOB_CONDITIONS = {
    ("ci.yml", "test"): SUITE_RUN_CONDITION,
    ("ci.yml", "real-engine"): SUITE_RUN_CONDITION,
    ("ci.yml", "quick-tests"): (
        "github.event_name == 'pull_request' && github.event.pull_request.draft"
    ),
}
LOCKED_DEV_SYNCS = {
    ("uv", "sync", "--locked", "--python", python, "--extra", "dev")
    for python in ("3.13", "${{matrix.python-version}}")
}
ACTION_PIN = re.compile(r"[^@\s]+@[0-9a-f]{40}|docker://[^@\s]+@sha256:[0-9a-f]{64}")
# Options (long names; the reader maps short ones) that add packages, upgrade
# them, or change how they resolve, whether or not the lock is also enforced.
LOCK_OVERRIDES = frozenset(
    {
        "--build-constraints",
        "--constraints",
        "--exclude-newer",
        "--exclude-newer-package",
        "--no-sources",
        "--no-sources-package",
        "--overrides",
        "--prerelease",
        "--resolution",
        "--upgrade",
        "--upgrade-group",
        "--upgrade-package",
        "--with",
        "--with-editable",
        "--with-executables-from",
        "--with-requirements",
    }
)
# The one --build-constraints a workflow may pass: the hash-pinned export of
# uv.lock's `build` group, which the same step writes first (the staging steps
# that tests/test_verification_site_packages_lock.py pins). It holds builds to
# the locked backends rather than overriding the lock.
LOCKED_BUILD_CONSTRAINTS_ASSIGNMENT = (
    "build_constraints=$RUNNER_TEMP/axiom-verification-build-constraints.txt"
)
LOCKED_BUILD_CONSTRAINTS_EXPORT = (
    *("uv", "export", "--no-config", "--locked", "--only-group", "build"),
    *("--no-emit-project", "--format", "requirements-txt"),
    *("--output-file", "$build_constraints"),
)
# The exact run: of the step every test job dedicates to the runtime check.
RUNTIME_CHECK_RUN = (
    ".venv/bin/pytest -q -o addopts='' "
    "tests/test_workflow_toolchain_pins.py"
    "::test_the_test_environment_is_exactly_the_locked_set"
)
# UV_* names a run script may mention, for a reviewed read; none today.
UV_NAMES_ALLOWED: frozenset[str] = frozenset()
TOOLS = re.compile(r"pytest|py\.test|ruff|towncrier|pre-commit|python[0-9.]*")
PIP = re.compile(r"pip[0-9.]*")
VENV_TOOL = re.compile(r"(?:\./)?\.venv/bin/\S+")
HARDENED_SIGNER_SHELL = "/usr/bin/bash --noprofile --norc -p -e -o pipefail {0}"
SIGNED_ENCODE_ADVANCE_HEADER = "cat > \"$signing_queue/advance.sh\" <<'ADVANCE'\n"
SIGNED_ENCODE_ADVANCE_LAUNCHES = frozenset(
    {
        'bash "$signing_queue/advance.sh"',
        'bash "$RUNNER_TEMP/signed-encode/advance.sh"',
        'bash "$RUNNER_TEMP/signed-encode/advance.sh" --require-complete',
    }
)
SIGNED_ENCODE_ADVANCE_CONSUMERS = frozenset(
    {
        'set -euo pipefail\nbash "$RUNNER_TEMP/signed-encode/advance.sh"',
        'set -euo pipefail\ntest "$PRIOR_STATUS" = success\n'
        'bash "$RUNNER_TEMP/signed-encode/advance.sh" --require-complete',
    }
)
SIGNED_ENCODE_STATE_VARIABLES = tuple(
    """REPAIR_MODE PRESERVE_REPAIR_COMPANION PYTHONUNBUFFERED ATOMIC_SOURCE_JSON
    CITATION CORPUS_REF COUNTRY REVIEW_FINDING
    REPAIR_CANDIDATE_PATH REPAIR_CANDIDATE_ROOT
    REPAIR_CANDIDATE_RULESPEC_SHA256 REPAIR_CANDIDATE_TESTS_SHA256
    REPAIR_TESTS_ONLY REPAIR_RUN_ID REPAIR_RUN_LANE REPAIR_RULESPEC_PATH
    REPLACE_RULESPEC_PATH REPLACE_LEGACY_RULESPEC_PATH
    LEGACY_EXACT_DEPENDENT_RULESPEC_PATH
    SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH
    LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON QUEUE_ID
    DEPENDENT_CITATION DEPENDENT_REVIEW_FINDING
    SECOND_DEPENDENT_CITATION SECOND_DEPENDENT_REVIEW_FINDING
    EXISTING_SIGNED_IMPORTS_JSON RULESPEC_CHECKOUT RULESPEC_REF
    RULES_ENGINE_REF retained_successor_paths dependent_rulespec_path
    second_dependent_rulespec_path source_repair_candidates_json
    backfill_helper workflow_python DEPENDENT_CASCADE_MODE""".split()
)


@functools.cache
def _workflows() -> tuple[tuple[str, dict], ...]:
    return tuple(
        (path.name, yaml.safe_load(path.read_text(encoding="utf-8")))
        for path in sorted(WORKFLOWS.glob("*.y*ml"))
    )


def _signed_encode_initializer() -> str:
    workflow = dict(_workflows())["targeted-signed-reencode.yml"]
    steps = workflow["jobs"]["encode"]["steps"]
    initializer = next(
        step for step in steps if step.get("id") == "prepare_encode_apply"
    )
    artifacts = ("advance.sh", "state.sh", "functions.sh")
    for step in steps:
        if step is initializer:
            continue
        for key, value in step.items():
            if any(name in text for text in _strings(value) for name in artifacts):
                if key != "run" or value.strip() not in SIGNED_ENCODE_ADVANCE_CONSUMERS:
                    raise UnanalyzableScript(
                        "signed encode artifacts are referenced outside reviewed producers/consumers"
                    )
    return initializer["run"]


def _resolve_signed_encode_advance(script: str, initializer: str) -> str:
    """Inline only the queue scripts whose literal producers we can audit.

    The general shell reader continues refusing file-backed Bash and source.
    This reviewed exception follows the quoted ADVANCE heredoc and verifies
    that its two sources contain only named ``declare -p`` data and the two
    functions already visible in the initializer. Consumer steps conservatively
    re-audit that producer too, so sourced function commands remain visible.
    """
    if initializer.count(SIGNED_ENCODE_ADVANCE_HEADER) != 1:
        raise UnanalyzableScript(
            "signed encode needs its exact quoted ADVANCE producer"
        )
    prefix, heredoc = initializer.split(SIGNED_ENCODE_ADVANCE_HEADER, 1)
    if heredoc.count("\nADVANCE\n") != 1:
        raise UnanalyzableScript("signed encode ADVANCE terminator changed")
    advance, suffix = heredoc.split("\nADVANCE\n", 1)
    if (
        "advance.sh" in prefix
        or "advance.sh" in advance
        or suffix.strip() != 'bash "$signing_queue/advance.sh"'
    ):
        raise UnanalyzableScript("signed encode has another advance script reference")
    for body in (prefix, advance):
        queue_assignments = [
            line for line in body.splitlines() if line.startswith("signing_queue=")
        ]
        if queue_assignments != ['signing_queue="$RUNNER_TEMP/signed-encode"']:
            raise UnanalyzableScript("signed encode queue root changed")
    logical_prefix = prefix.replace("\\\n", " ")
    for filename, expected in (
        (
            "state.sh",
            ["declare", "-p", *SIGNED_ENCODE_STATE_VARIABLES],
        ),
        (
            "functions.sh",
            ["declare", "-f", "run_signed_encode", "checkpoint_signed_changes"],
        ),
    ):
        writers = [line for line in logical_prefix.splitlines() if filename in line]
        expected += [">", f"$signing_queue/{filename}"]
        if (
            len(writers) != 1
            or shlex.split(writers[0]) != expected
            or filename in suffix
        ):
            raise UnanalyzableScript(f"signed encode {filename} producer changed")
        source = f'source "$signing_queue/{filename}"'
        if advance.count(filename) != 1 or advance.splitlines().count(source) != 1:
            raise UnanalyzableScript(f"signed encode {filename} source changed")
        advance = advance.replace(source + "\n", "", 1)
    if SIGNED_ENCODE_ADVANCE_HEADER in script:
        if script != initializer:
            raise UnanalyzableScript(
                "signed encode initializer differs from its producer"
            )
        script = prefix + suffix
    else:
        if script.strip() not in SIGNED_ENCODE_ADVANCE_CONSUMERS:
            raise UnanalyzableScript(
                "signed encode consumer differs from its reviewed form"
            )
        # The saved function definitions are part of what this consumer runs.
        script = prefix + "\n" + script
    launches = 0
    resolved = []
    for line in script.splitlines():
        if line.strip() in SIGNED_ENCODE_ADVANCE_LAUNCHES:
            launches += 1
            resolved.append(advance)
        else:
            resolved.append(line)
    if launches != 1:
        raise UnanalyzableScript("signed encode advance launcher changed")
    return "\n".join(resolved)


@functools.cache
def _parsed_script_commands(script: str, initializer: str) -> tuple[Command, ...]:
    if initializer:
        script = _resolve_signed_encode_advance(script, initializer)
    return tuple(workflow_shell.expand(workflow_shell.commands(script), UV_OPTIONS))


def _script_commands(
    script: str, workflow_name: str = "", job_name: str = ""
) -> tuple[Command, ...]:
    """What ``script`` runs, including reviewed generated scripts and uv calls."""
    initializer = ""
    if "advance.sh" in script and (workflow_name, job_name) == (
        "targeted-signed-reencode.yml",
        "encode",
    ):
        initializer = _signed_encode_initializer()
    return _parsed_script_commands(script, initializer)


def _steps():
    for name, workflow in _workflows():
        for job_name, job in workflow["jobs"].items():
            for index, step in enumerate(job.get("steps", [])):
                yield name, job_name, index, step


def _action_steps():
    for name, job_name, index, step in _steps():
        if "uses" in step and not step["uses"].startswith("./"):
            yield name, job_name, index, step


def _commands(steps) -> list[tuple[str, Command]]:
    return [
        (f"{name}:{job}[{index}]", command)
        for name, job, index, step in steps
        for command in _script_commands(step.get("run", ""), name, job)
    ]


def _uv_invocations(steps=None):
    for where, command in _commands(_steps() if steps is None else steps):
        invocation = workflow_shell.uv_invocation(command, UV_OPTIONS)
        if invocation is not None:
            yield where, invocation


def _job_steps(workflow_name: str, job_name: str):
    workflow = dict(_workflows())[workflow_name]
    for index, step in enumerate(workflow["jobs"][job_name]["steps"]):
        yield workflow_name, job_name, index, step


def _uv(script: str) -> list[tuple[str, tuple[str, ...]]]:
    return [
        (invocation.subcommand, invocation.options)
        for command in workflow_shell.expand(
            workflow_shell.commands(script), UV_OPTIONS
        )
        if (invocation := workflow_shell.uv_invocation(command, UV_OPTIONS))
    ]


def _programs(script: str) -> list[str]:
    return [
        command.program
        for command in workflow_shell.expand(
            workflow_shell.commands(script), UV_OPTIONS
        )
        if command.words
    ]


def _runs_pip(command: Command) -> bool:
    """Whether ``command`` runs pip, directly or as ``python -m pip``."""
    if PIP.fullmatch(command.program):
        return True
    return bool(
        re.fullmatch(r"python[0-9.]*", command.program)
        and PIP.fullmatch(workflow_shell.python_module(command.words) or "")
    )


def _pip_installs(command: Command) -> bool:
    return _runs_pip(command) and "install" in command.words


def _stages_target(words: tuple[str, ...]) -> bool:
    return any(
        word in {"-t", "--target"} or word.startswith(("--target=", "-t"))
        for word in words
        if not word.startswith("--") or word.startswith("--target")
    )


def test_every_run_script_is_analyzable():
    unanalyzable = []
    for name, job, index, step in _steps():
        try:
            for command in _script_commands(step.get("run", ""), name, job):
                workflow_shell.uv_invocation(command, UV_OPTIONS)
        except UnanalyzableScript as error:
            unanalyzable.append(f"{name}:{job}[{index}] {error}")
    assert unanalyzable == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            'bash "$signing_queue/advance.sh"',
            'bash "$signing_queue/advance.sh" --unexpected',
        ),
        ("<<'ADVANCE'", "<<ADVANCE"),
        ("\nADVANCE\n", "\nOTHER\n"),
        (
            'cat > "$signing_queue/advance.sh"',
            'cat > "$signing_queue/other.sh"',
        ),
        (
            'source "$signing_queue/state.sh"',
            'source "$signing_queue/other.sh"',
        ),
        (
            'source "$signing_queue/functions.sh"',
            '. "$signing_queue/functions.sh"',
        ),
        (
            'source "$signing_queue/state.sh"',
            'source "$signing_queue/extra.sh"\nsource "$signing_queue/state.sh"',
        ),
        (
            'source "$signing_queue/functions.sh"',
            'printf "uv sync\\n" > "$signing_queue/functions.sh"\n'
            'source "$signing_queue/functions.sh"',
        ),
        (
            'source "$signing_queue/state.sh"',
            'printf "uv sync\\n" > "$signing_queue/state.sh"\n'
            'source "$signing_queue/state.sh"',
        ),
        (
            SIGNED_ENCODE_ADVANCE_HEADER,
            'printf x > "$signing_queue/advance.sh"\n' + SIGNED_ENCODE_ADVANCE_HEADER,
        ),
        (
            'signing_queue="$RUNNER_TEMP/signed-encode"',
            'signing_queue="$RUNNER_TEMP/other"',
        ),
        (
            'set -euo pipefail\nsigning_queue="$RUNNER_TEMP/signed-encode"',
            'set -euo pipefail\nsigning_queue="$RUNNER_TEMP/other"',
        ),
        ("declare -p \\\n", "declare -p AXIOM_ENCODE_APPLY_SIGNING_KEY \\\n"),
        (
            '> "$signing_queue/state.sh"',
            '>> "$signing_queue/state.sh"',
        ),
        (
            "declare -f run_signed_encode checkpoint_signed_changes",
            "declare -f run_signed_encode checkpoint_signed_changes another_function",
        ),
        (
            '> "$signing_queue/functions.sh"',
            '> "$signing_queue/functions.sh"\nprintf x > "$signing_queue/functions.sh"',
        ),
        (
            '> "$signing_queue/state.sh"',
            '> "$signing_queue/state.sh"\nprintf x > "$signing_queue/state.sh"',
        ),
    ],
)
def test_signed_encode_generated_script_resolution_refuses_producer_drift(
    before: str, after: str
) -> None:
    initializer = _signed_encode_initializer()
    assert before in initializer
    changed = initializer.replace(before, after, 1)
    with pytest.raises(UnanalyzableScript):
        _parsed_script_commands(changed, changed)


@pytest.mark.parametrize(
    "script",
    [
        'bash "$RUNNER_TEMP/other.sh"',
        'source "$RUNNER_TEMP/other.sh"',
        '. "$RUNNER_TEMP/other.sh"',
        'bash "$RUNNER_TEMP/signed-encode/advance.sh" --unexpected',
        'source "$RUNNER_TEMP/signed-encode/advance.sh"',
        'set -euo pipefail\nprintf "uv sync\\n" > '
        '"$RUNNER_TEMP/signed-encode/advance.sh"\n'
        'bash "$RUNNER_TEMP/signed-encode/advance.sh"',
        'set -euo pipefail\nprintf "uv sync\\n" > '
        '"$RUNNER_TEMP/signed-encode/functions.sh"\n'
        'bash "$RUNNER_TEMP/signed-encode/advance.sh"',
    ],
)
def test_signed_encode_resolution_preserves_unknown_script_refusals(
    script: str,
) -> None:
    with pytest.raises(UnanalyzableScript):
        _script_commands(script, "targeted-signed-reencode.yml", "encode")


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    [("ci.yml", "test"), ("targeted-signed-reencode.yml", "other"), ("", "")],
)
def test_signed_encode_script_resolution_requires_its_producer_job(
    workflow_name: str, job_name: str
) -> None:
    for consumer in SIGNED_ENCODE_ADVANCE_CONSUMERS:
        with pytest.raises(UnanalyzableScript):
            _script_commands(consumer, workflow_name, job_name)


@pytest.mark.parametrize("artifact", ["advance.sh", "state.sh", "functions.sh"])
def test_signed_encode_resolution_rejects_another_step_rewriting_sources(
    monkeypatch, artifact: str
) -> None:
    workflow = copy.deepcopy(dict(_workflows())["targeted-signed-reencode.yml"])
    workflow["jobs"]["encode"]["steps"].append(
        {
            "name": "Unexpected generated script writer",
            "run": f'printf "uv sync\\n" > "$RUNNER_TEMP/signed-encode/{artifact}"',
        }
    )
    monkeypatch.setattr(
        f"{__name__}._workflows", lambda: (("targeted-signed-reencode.yml", workflow),)
    )
    consumer = 'set -euo pipefail\nbash "$RUNNER_TEMP/signed-encode/advance.sh"'
    with pytest.raises(UnanalyzableScript):
        _script_commands(consumer, "targeted-signed-reencode.yml", "encode")


@pytest.mark.parametrize("location", ["advance", "function"])
def test_signed_encode_generated_script_commands_are_audited(location: str) -> None:
    initializer = _signed_encode_initializer()
    if location == "advance":
        changed = initializer.replace(
            SIGNED_ENCODE_ADVANCE_HEADER,
            SIGNED_ENCODE_ADVANCE_HEADER + "uv sync\n",
            1,
        )
    else:
        changed = initializer.replace(
            "run_signed_encode() {\n", "run_signed_encode() {\n  uv sync\n", 1
        )
    # Identical consumer text must see each current producer, even after the
    # clean version has populated the parser cache.
    consumer = 'set -euo pipefail\nbash "$RUNNER_TEMP/signed-encode/advance.sh"'
    _parsed_script_commands(consumer, initializer)
    invocations = [
        invocation
        for command in _parsed_script_commands(consumer, changed)
        if (invocation := workflow_shell.uv_invocation(command, UV_OPTIONS))
    ]
    assert any(
        invocation.subcommand == "sync" and not invocation.options
        for invocation in invocations
    ), "an unpinned uv command in either generated code source must remain visible"


def test_discovery_is_not_vacuous():
    names = {name for name, _ in _workflows()}
    assert set(TEST_ENVIRONMENTS) <= names
    assert len(names) >= 10
    assert sum(1 for _ in _action_steps()) >= 50
    setup_uv = [
        step
        for _, _, _, step in _action_steps()
        if step["uses"].startswith("astral-sh/setup-uv@")
    ]
    assert len(setup_uv) >= 8
    assert len(_commands(_steps())) >= 1000
    found = {
        (where.split("[")[0], invocation.subcommand)
        for where, invocation in _uv_invocations()
    }
    assert {
        ("ci.yml:test", "sync"),
        ("ci.yml:real-engine", "sync"),
        ("ci.yml:quick-tests", "sync"),
        ("ci.yml:lint", "sync"),
        ("signing-supervisor.yml:build-and-test", "sync"),
        ("prepare-all-state-snap-queue.yml:prepare", "run"),
        ("finalize-signed-snap-queue.yml:finalize", "lock"),
        ("targeted-signed-reencode.yml:encode", "export"),
        ("bulk-encode.yml:preclassify", "pip install"),
    } <= found


# script -> the uv calls it makes, as (subcommand, long option names).
READER_CASES = {
    "uv sync --locked --python 3.13 --extra dev": [
        ("sync", ("--locked", "--python", "--extra"))
    ],
    # A global option before the subcommand.
    "uv --no-cache sync --python 3.13": [("sync", ("--no-cache", "--python"))],
    # Options after `uv run`'s command belong to that command.
    "uv run --frozen --python 3.13 python s.py -P --upgrade": [
        ("run", ("--frozen", "--python"))
    ],
    # A valued option is not mistaken for uv run's command, even a quoted `>`.
    "uv run --frozen --link-mode copy --with requests python s.py": [
        ("run", ("--frozen", "--link-mode", "--with"))
    ],
    'uv run --frozen --env-file "my settings.env" --with requests python s.py': [
        ("run", ("--frozen", "--env-file", "--with"))
    ],
    "uv run --frozen --env-file '>' --with requests python s.py": [
        ("run", ("--frozen", "--env-file", "--with"))
    ],
    # Short options: attached values and clusters, reported by long name.
    "uv run --frozen -wrequests python s.py": [("run", ("--frozen", "--with"))],
    "uv sync --frozen -Pcryptography": [("sync", ("--frozen", "--upgrade-package"))],
    "uv sync --frozen -qU": [("sync", ("--frozen", "--quiet", "--upgrade"))],
    "uv sync --frozen --upgrade-group=dev": [("sync", ("--frozen", "--upgrade-group"))],
    # A hidden alias resolves to its option.
    "uv pip install --target t --requirement r.txt": [
        ("pip install", ("--target", "--requirements"))
    ],
    # Comments and quoted operators are data.
    "uv sync --python 3.13  # --frozen": [("sync", ("--python",))],
    'echo "step #1"; uv sync --python 3.13': [("sync", ("--python",))],
    'echo "documentation # text"; uv tool run ruff': [("tool run", ())],
    "echo ';' uv sync": [],
    'echo "example; uv tool run ruff"': [],
    # Substitutions, including inside arithmetic, run.
    'x="$(uv export --no-dev | grep y)"': [("export", ("--no-dev",))],
    "cat <(uv export --locked)": [("export", ("--locked",))],
    "echo `uv lock`": [("lock", ())],
    "echo $(( $(uv sync) + 1 ))": [("sync", ())],
    # Wrappers.
    "timeout -k 5 600 uv sync": [("sync", ())],
    "sudo -E -u runner env -i PATH=/bin A=1 uv lock --offline": [
        ("lock", ("--offline",))
    ],
    "nice -n 5 nohup uv sync": [("sync", ())],
    "command -- uv sync": [("sync", ())],
    "printf '%s\\n' r.txt | xargs -n 1 uv pip sync": [("pip sync", ())],
    "env -S'uv sync'": [("sync", ())],
    "env --split-string='uv sync --frozen'": [("sync", ("--frozen",))],
    # Nested scripts: shells with -c, su -c, eval, trap, find -exec.
    "bash -c 'uv pip sync requirements.txt'": [("pip sync", ())],
    'sh -ec "uv sync --frozen"': [("sync", ("--frozen",))],
    "bash -o pipefail -c 'uv pip install x'": [("pip install", ())],
    'bash -euo pipefail -c "uv sync"': [("sync", ())],
    "bash -c -e 'uv lock'": [("lock", ())],
    "su -c 'uv sync' runner": [("sync", ())],
    "eval 'uv sync'": [("sync", ())],
    "trap 'uv lock' EXIT": [("lock", ())],
    "trap - EXIT": [],
    "find . -name x -exec uv sync \\;": [("sync", ())],
    # Grouping, functions and control flow.
    "{ uv sync; }": [("sync", ())],
    "f() { uv sync; }": [("sync", ())],
    "function setup { uv sync; }; setup": [("sync", ())],
    "if ! uv export --locked --no-dev; then exit 1; fi": [
        ("export", ("--locked", "--no-dev"))
    ],
    # A case pattern is data; its arm runs.
    "case x in a|uv) uv lock ;; *) echo ;; esac": [("lock", ())],
    'case "$(uv version --short)" in\n  1.*) echo one ;;\nesac': [
        ("version", ("--short",))
    ],
    # What `uv run` and `uvx` launch is read too.
    "uv run --frozen uv pip install requests": [
        ("run", ("--frozen",)),
        ("pip install", ()),
    ],
    "uv run --frozen bash -c 'uv pip sync r.txt'": [
        ("run", ("--frozen",)),
        ("pip sync", ()),
    ],
    "uvx --from ruff ruff check": [("uvx", ("--from",))],
    # Text that mentions uv runs nothing.
    "echo uv sync": [],
    "printf '%s\\n' 'uv sync'": [],
    "command -v uv": [],
    "echo $(( 1 + 2 ))": [],
    "cat <<'DOC'\nuv sync\nDOC\necho done": [],
    # Heredoc terminators match whole lines, as in bash.
    "cat <<'DOC'\nuv sync\nDOC \nDOC\necho done": [],
    "cat <<'DOC'\n  DOC\nDOC\nuv lock": [("lock", ())],
    "cat <<-'DOC'\nuv sync\n\tDOC\nuv lock": [("lock", ())],
    # An unquoted heredoc body is data, but its substitutions run.
    "cat <<DOC\nuv sync\n$(uv lock)\nDOC": [("lock", ())],
    "a=1 \\\n  uv sync --frozen": [("sync", ("--frozen",))],
    # Round 4: substitutions in nested scripts and what uv run launches.
    'bash -c "echo $(date)"': [],
    'trap "rm -f $(mktemp)" EXIT': [],
    'uv run --frozen python s.py "$(ls q)"': [("run", ("--frozen",))],
    'uv run --frozen echo "$(uv lock)"': [("lock", ()), ("run", ("--frozen",))],
    "bash -c 'echo $(uv lock)'": [("lock", ())],
    # Wrapper option syntax: long spellings, clusters, attached values.
    "sudo -Eu runner uv sync --frozen": [("sync", ("--frozen",))],
    "sudo --user runner uv pip install x": [("pip install", ())],
    "sudo --preserve-env=PATH uv sync": [("sync", ())],
    "xargs -rn 1 uv pip sync": [("pip sync", ())],
    "xargs --max-args=1 uv pip sync": [("pip sync", ())],
    "env -iu FOO uv sync": [("sync", ())],
    "stdbuf --output=L uv sync": [("sync", ())],
    "time -p uv sync": [("sync", ())],
    "nice -10 uv sync": [("sync", ())],
    # env -S splits its value; later arguments stay whole.
    "env -S 'bash -c' 'eval uv sync'": [("sync", ())],
    # Quoting: $'...' strings, and backslashes inside backticks.
    "$'uv' sync": [("sync", ())],
    'echo `echo "\\$(uv sync)"`': [("sync", ())],
    "IFS=$'\\t' read -r a b": [],
    # coproc runs its command.
    "coproc uv sync": [("sync", ())],
    "coproc worker { uv sync; }": [("sync", ())],
    # A descriptor prefix only goes with `<` and `>`, not `&>`.
    "uv run --frozen --python 3&>/dev/null --with requests python s.py": [
        ("run", ("--frozen", "--python", "--with"))
    ],
    # case after a control keyword, and substitutions in patterns.
    "if true; then case x in a|uv) uv lock ;; esac; fi": [("lock", ())],
    "for f in a; do case $f in a) uv lock ;; esac; done": [("lock", ())],
    'case $x in "$(uv sync)") echo ;; esac': [("sync", ())],
    'echo "$(case "$RUNNER_OS" in Linux) uv sync ;; esac)"': [("sync", ())],
    "echo \"$(printf 'use case')\"; uv lock": [("lock", ())],
    # Arrays, [[ ]] tests and (( )) are data, apart from their substitutions.
    "tools=(uv git jq)": [],
    "declare -a pkgs=(pytest ruff)": [],
    "arr=( $(uv lock) )": [("lock", ())],
    "[[ $c =~ ^(uv|pip)$ ]] && echo ok": [],
    "(( x <<= 1 ))": [],
    "if (( ${#a[@]} == 0 )); then uv lock; fi": [("lock", ())],
    "(( $(uv lock) > 0 ))": [("lock", ())],
    # Placeholder text cannot collide with script text.
    'echo "__SUBST0__"': [],
    # Round 5: env option order, bare `-`, and -S after other options.
    'env - PATH="$PATH" uv pip install pandas': [("pip install", ())],
    "env -i -S 'uv sync --frozen'": [("sync", ("--frozen",))],
    "env -iS'uv sync' A=1": [("sync", ())],
    # Bash's $'...' escapes, including a one-digit \x and malformed ones.
    "IFS=$'\\x9' read -r a b": [],
    "printf $'\\N\\xZZ\\e[1m'": [],
    "$'\\x75v' sync": [("sync", ())],
    # `builtin`, and heredoc delimiters that are any word.
    "builtin eval 'uv sync'": [("sync", ())],
    "eval -- 'uv pip install -e .'": [("pip install", ("--editable",))],
    "builtin -- eval 'uv pip install -e .'": [("pip install", ("--editable",))],
    # xargs options whose argument is optional and attached only.
    "printf '%s\\n' . | xargs --replace uv sync --directory {}": [
        ("sync", ("--directory",))
    ],
    "xargs -i uv sync --directory {}": [("sync", ("--directory",))],
    "xargs --max-lines=1 uv sync": [("sync", ())],
    # env and sudo read any NAME=VALUE word as an assignment, also after --.
    'env "FOO-BAR=1" uv sync': [("sync", ())],
    "env -i -- A=1 B-C=2 uv sync": [("sync", ())],
    "sudo FOO-BAR=1 uv sync": [("sync", ())],
    "cat <<END-OF\nuv sync\nEND-OF\nuv lock": [("lock", ())],
    "uv --version": [("", ("--version",))],
    # A shell asked only for its version or help runs no script.
    "bash --version; sh --help": [],
    "echo \"$(echo 'if case x in')\"": [],
}


@pytest.mark.parametrize(("script", "expected"), READER_CASES.items())
def test_reader_finds_the_uv_calls_a_script_makes(script, expected):
    assert _uv(script) == expected


@pytest.mark.parametrize(
    "script",
    [
        "uv sync --frozen --no-such-option",
        "uv run --frozen --no-such-option value python s.py",
        "uv sync -Z",
        "uv --preview sync --frozen",
        "uv cache clean",
        "echo 'unterminated",
        "x=$(uv sync",
        "cat <<EOF\nno terminator",
        # A shell that reads its script from stdin or a file.
        "bash -c",
        "bash <<'EOF'\nuv sync\nEOF",
        "bash <<< 'uv sync'",
        'sh <<< "uv tool run ruff"',
        "echo uv sync | bash",
        "bash script.sh",
        "su root",
        # A program produced by a substitution.
        "$(command -v uv) sync",
        "`uv lock`",
        "python${{ matrix.python-version }} -m pip install requests",
        "${{ matrix.tool_dir }}/env uv sync --locked",
        '$(printf /bin)/bash -c "uv sync --locked"',
        "/usr/bin/${{ matrix.python }} -m pip install requests",
        # Unknown options to a wrapper, and runners this reader cannot follow.
        "sudo --bogus uv sync",
        "xargs -Z uv pip sync",
        "setsid uv sync",
        "flock /tmp/lock uv sync",
        "runuser -u x -- uv sync",
        # A case left open inside a substitution.
        "echo $(case x in a) echo",
        # A script file, a program from a workflow expression, bad env -S text.
        "source scripts/env.sh",
        ". ./env.sh",
        "${{ inputs.cmd }} sync",
        'env -S "uv \'sync"',
        # env -S's own escapes, and mapfile callbacks.
        "env -S 'bash -c \"uv\\_pip install -e .\"'",
        "env -S 'uv ${ARGS}'",
        "mapfile -t -C 'uv sync' -c 1 lines < f",
        "env -S 'uv sync # --frozen'",
        'env "${p}_X=1" uv sync',
        'sudo "${p}_X=1" uv sync',
        'env -- "${p}_X=1" uv sync',
        'sudo -E "${p}-X=1" uv sync',
        # A uv option missing its value.
        "uv --directory",
        "uv sync --frozen --python",
        "uv run --frozen -p",
    ],
)
def test_reader_fails_closed_on_what_it_cannot_follow(script):
    with pytest.raises(UnanalyzableScript):
        _uv(script)


def test_reader_resolves_the_program_behind_quotes_and_wrappers():
    assert _programs("'pytest' tests/") == ["pytest"]
    assert _programs("bash -c 'pytest tests/'") == ["pytest"]
    assert _programs("cd tests && sudo -E /usr/bin/python3 -m pytest") == [
        "cd",
        "python3",
    ]
    assert _programs("cmd 2>&1 | tee log >/dev/null") == ["cmd", "tee"]
    assert _programs("uv run --frozen --module pip install x") == [
        "uv",
        "python",
    ]
    # A substitution runs just before the command that contains it.
    assert _programs('uv sync; echo "$(.venv/bin/python --version)"') == [
        "uv",
        "python",
        "echo",
    ]
    assert _programs("case x in a|pytest) echo ok;; esac") == ["echo"]
    assert _programs("if true; then case x in a|pytest) echo ok;; esac; fi") == [
        "true",
        "echo",
    ]
    assert _programs("pkgs=(pytest ruff)") == []
    assert _programs("[[ $c =~ ^(uv|pip)$ ]]") == ["[["]


def test_nested_scripts_inherit_assignments():
    [command] = workflow_shell.commands("UV_UPGRADE=1 bash -c 'uv sync --frozen'")
    assert command.words == ("uv", "sync", "--frozen")
    assert command.assignments == ("UV_UPGRADE=1",)
    [command] = workflow_shell.commands("sudo -E A=1 env B=2 uv sync")
    assert command.assignments == ("A=1", "B=2")


@pytest.mark.parametrize(
    ("script", "flagged"),
    [
        # Every way of setting a UV_* variable has to spell its name.
        ("UV_UPGRADE=1 uv sync --frozen", True),
        ("export UV_UPGRADE=1", True),
        ("UV_UPGRADE=1 bash -c 'uv sync --frozen'", True),
        ('{ echo "UV_UPGRADE=1"; } >> "$GITHUB_ENV"', True),
        ('{ echo "UV_NO_SYNC<<EOF"; echo 1; echo EOF; } >> "$GITHUB_ENV"', True),
        ('echo "UV_UPGRADE=1" | tee -a "$GITHUB_ENV"', True),
        ("tee -a \"$GITHUB_ENV\" <<'EOF'\nUV_NO_SYNC=1\nEOF", True),
        ('tee -a "$GITHUB_ENV" <<< "UV_X=1"', True),
        ('echo UV_X=1 | cat | tee -a "$GITHUB_ENV"', True),
        ('echo UV_NO_SYNC=1 | tee /dev/stderr | tee "$GITHUB_ENV" >/dev/null', True),
        ('printf "VENV=.venv\\nUV_NO_SYNC=1\\n" >> "$GITHUB_ENV"', True),
        ('echo "VENV=.venv\nUV_NO_SYNC=1" >> "$GITHUB_ENV"', True),
        ("uv run --frozen bash -c 'echo UV_NO_SYNC=1' >> \"$GITHUB_ENV\"", True),
        ('exec >> "$GITHUB_ENV"\necho UV_UPGRADE=1', True),
        # By design, even a read or a log line fails, loudly; the fix is to
        # drop it or add the name to UV_NAMES_ALLOWED with a reviewer.
        ('echo "UV_CACHE_DIR=$UV_CACHE_DIR"', True),
        ('grep -q "UV_NO_SYNC=1" < "$GITHUB_ENV"', True),
        # Other names that merely contain UV_ are not UV_* variables...
        ('echo "LOCKED_UV_VERSION=0.11.7"', False),
        # ...but any unreviewed step writing $GITHUB_ENV fails.
        ('echo "LOCKED_UV_VERSION=0.11.7" >> "$GITHUB_ENV"', True),
        ('echo "VENV=.venv" >> "$GITHUB_ENV"', True),
        # Round 12: $GITHUB_ENV under its context name, and $GITHUB_PATH.
        ("printf 'A=1\\n' >> \"${{ github.env }}\"", True),
        ('echo "$HOME/bin" >> "$GITHUB_PATH"', True),
        ("echo {PIP,POETRY}_INDEX_URL", False),
        # Round 10: computed names, quote splitting, continuations, printf
        # precision, and escaped letters.
        (
            'for prefix in UV PIP; do\n  export "${prefix}_INDEX_URL=x"\ndone',
            True,
        ),
        ('for prefix in PIP POETRY; do export "${prefix}_INDEX_URL=x"; done', True),
        ('export U"V_X"=1', True),
        ("echo UV'_'X=1 >> \"$GITHUB_ENV\"", True),
        ('echo "U\\\nV_X=1" >> "$GITHUB_ENV"', True),
        ("printf '%.0sUV_X=1\\n' x >> \"$GITHUB_ENV\"", True),
        ("echo $'\\x55V_X=1' >> \"$GITHUB_ENV\"", True),
        ("export PIP_INDEX_URL=x", False),
        # Round 11: names built by case conversion, and unreviewed
        # $GITHUB_ENV writers.
        (
            'for tool in pip uv; do\n  echo "${tool^^}_INDEX_URL=x" >> "$GITHUB_ENV"\ndone',
            True,
        ),
        ('echo "${tool@U}_X=1"', True),
        ("declare -u n=uv; export n", True),
        (
            "for tool in uv pip; do\n  prefix=$(printf '%s' \"$tool\" | tr '[:lower:]' '[:upper:]')\n  printf '%s_X=1\\n' \"$prefix\"\ndone",
            True,
        ),
        ('echo "PIP_INDEX_URL=x" >> "$GITHUB_ENV"', True),
        ("tr a-z A-Z < names", True),
        # Only the indirection rule can catch this: no literal GITHUB_ENV.
        ('n=$(printf github_env | dd conv=ucase); echo "A=1" >> "${!n}"', True),
        ('declare -n ref="$name"; echo "A=1" >> "$ref"', True),
        ('for i in "${!arr[@]}"; do echo "$i"; done', False),
        # Sanitizing with tr converts no case.
        ("slug=$(printf '%s' \"$REF\" | tr -cs 'a-z0-9' '-')", False),
        ("tr -d 'A-Z' < names", False),
        ("printf 'a\\tUV_X=1'", True),
        # Brace expansions and escapes spell a name too.
        ("export {UV,PIP}_INDEX_URL=https://example.com/simple", True),
        ('printf "%s\\n" UV_{NO_SYNC,FROZEN}=true >> "$GITHUB_ENV"', True),
        ('export "UV_${NAME}=1"', True),
        ("printf 'A=1\\012UV_X=1\\n' >> \"$GITHUB_ENV\"", True),
        ("printf 'A=1\\x0aUV_X=1\\n' >> \"$GITHUB_ENV\"", True),
        ("echo -e 'A=1\\0012UV_NO_SYNC=1' >> \"$GITHUB_ENV\"", True),
        ("printf $'A=1\\u0aUV_X=1\\n' >> \"$GITHUB_ENV\"", True),
        ("printf $'A=1\\U0000000aUV_X=1' >> \"$GITHUB_ENV\"", True),
        ("printf $'A=1\\cJUV_X=1' >> \"$GITHUB_ENV\"", True),
        ("printf '%sUV_X=1\\n' '' >> \"$GITHUB_ENV\"", True),
    ],
)
def test_run_scripts_never_name_a_uv_variable(monkeypatch, script, flagged):
    workflows = copy.deepcopy(_workflows())
    dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"].append({"run": script})
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    if flagged:
        with pytest.raises(AssertionError):
            test_no_workflow_sets_uv_environment_variables()
    else:
        test_no_workflow_sets_uv_environment_variables()


def test_uv_names_in_any_workflow_string_are_caught(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    step = {"env": {"EXTRA": "UV_NO_SYNC=1"}, "run": 'echo "$EXTRA" >> "$GITHUB_ENV"'}
    dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"].append(step)
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_no_workflow_sets_uv_environment_variables()


def test_setup_uv_inputs_other_than_version_are_caught(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    for step in dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"]:
        if step.get("uses", "").startswith("astral-sh/setup-uv@"):
            step["with"]["python-version"] = "3.12"
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_setup_uv_takes_only_a_version()


@pytest.mark.parametrize("scope", ["workflow", "job"])
@pytest.mark.parametrize(
    "variable", ["BASH_ENV", "PYTHONPATH", "PYTEST_ADDOPTS", "CI", "UV_NO_SYNC"]
)
def test_test_jobs_reject_startup_overrides(monkeypatch, scope, variable):
    workflows = copy.deepcopy(_workflows())
    ci = dict(workflows)["ci.yml"]
    target = ci if scope == "workflow" else ci["jobs"]["test"]
    target["env"] = {variable: "x"}
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_test_environment_is_the_locked_dev_set("ci.yml", "test")


def test_test_jobs_reject_a_container(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    dict(workflows)["ci.yml"]["jobs"]["test"]["container"] = {
        "image": "ubuntu@sha256:" + "a" * 64,
        "env": {"PYTEST_ADDOPTS": "--collect-only"},
    }
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_test_environment_is_the_locked_dev_set("ci.yml", "test")


def test_a_uv_version_step_is_allowed_in_a_test_job(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    dict(workflows)["ci.yml"]["jobs"]["test"]["steps"].append({"run": "uv --version"})
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    test_test_environment_is_the_locked_dev_set("ci.yml", "test")


def test_python_module_follows_python_option_syntax():
    module = workflow_shell.python_module
    assert module(("python", "-m", "pip", "install")) == "pip"
    assert module(("python", "-Impip", "install")) == "pip"
    assert module(("python", "-X", "dev", "-m", "pip")) == "pip"
    assert module(("python", "-c", 'print("python -m pip install")')) is None
    assert module(("python", "script.py", "-m", "pip")) is None


@pytest.mark.parametrize(
    "options",
    [
        pytest.param([], id="no-options"),
        pytest.param(["-I", "-S"], id="flags"),
        pytest.param(["-IS"], id="flag-cluster"),
        pytest.param(["-X", "utf8"], id="dash-x-separate"),
        pytest.param(["-Xutf8"], id="dash-x-attached"),
        pytest.param(["-W", "ignore"], id="dash-w-separate"),
        pytest.param(["-Wignore"], id="dash-w-attached"),
        pytest.param(["--check-hash-based-pycs", "default"], id="long-valued"),
        pytest.param(["--"], id="double-dash"),
    ],
)
def test_python_program_finds_the_script_the_interpreter_runs(tmp_path, options):
    script = tmp_path / "show.py"
    script.write_text("import json, sys; print(json.dumps(sys.argv[1:]))\n")
    words = ("python", *options, str(script), "--flag", "value")

    name, arguments, module = workflow_shell.python_program(words)
    result = subprocess.run(
        [sys.executable, *options, str(script), "--flag", "value"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert (name, module) == (str(script), False)
    assert list(words[arguments:]) == json.loads(result.stdout)


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(["-m", "show"], id="separate"),
        pytest.param(["-mshow"], id="attached"),
        pytest.param(["-B", "-m", "show"], id="after-a-flag"),
        pytest.param(["-Bm", "show"], id="ending-a-cluster"),
        pytest.param(["-Bmshow"], id="attached-to-a-cluster"),
    ],
)
def test_python_program_finds_the_module_the_interpreter_runs(tmp_path, options):
    (tmp_path / "show.py").write_text(
        "import json, sys; print(json.dumps(sys.argv[1:]))\n"
    )
    words = ("python", *options, "--flag", "value")

    name, arguments, module = workflow_shell.python_program(words)
    result = subprocess.run(
        [sys.executable, *options, "--flag", "value"],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )

    assert (name, module) == ("show", True)
    assert list(words[arguments:]) == json.loads(result.stdout)


@pytest.mark.parametrize(
    "words",
    [
        ("python",),
        ("python", "-"),
        ("python", "-c", "print(1)"),
        ("python", "-Ic", "print(1)"),
        ("python", "-m"),
        ("python", "--"),
        ("python", "--", "-", "a"),
        ("python", "-X", "utf8"),
    ],
)
def test_python_program_is_none_without_a_script_or_module(words):
    assert workflow_shell.python_program(words) is None


def test_uv_option_table_matches_the_pinned_uv():
    # CI installs the pinned uv (setup-uv), so there the comparison must run;
    # locally it runs only when the installed uv is the pinned release.
    installed = None
    if shutil.which("uv") is not None:
        installed = subprocess.run(
            ["uv", "--version"], capture_output=True, text=True, check=True
        ).stdout.split()[1]
    if installed != UV_OPTIONS["uv_version"]:
        message = f"uv {installed} is installed; the table is for the pinned uv"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    assert workflow_shell.uv_option_table() == UV_OPTIONS


def test_uv_option_table_is_for_the_uv_every_workflow_pins():
    versions = {
        (step.get("with") or {}).get("version")
        for _, _, _, step in _action_steps()
        if step["uses"].startswith("astral-sh/setup-uv@")
    }
    assert versions == {UV_OPTIONS["uv_version"]}


def test_every_action_is_pinned_to_a_full_commit_sha():
    unpinned = [
        f"{name}:{job}[{index}] {step['uses']}"
        for name, job, index, step in _action_steps()
        if not ACTION_PIN.fullmatch(step["uses"])
    ]
    assert unpinned == []


def test_reusable_workflow_calls_are_pinned_to_a_full_commit_sha():
    unpinned = [
        f"{name}:{job_name} {job['uses']}"
        for name, workflow in _workflows()
        for job_name, job in workflow["jobs"].items()
        if "uses" in job
        and not job["uses"].startswith("./")
        and not ACTION_PIN.fullmatch(job["uses"])
    ]
    assert unpinned == []


def test_each_action_resolves_to_one_commit_across_workflows():
    commits: dict[str, set[str]] = defaultdict(set)
    for _, _, _, step in _action_steps():
        action, _, ref = step["uses"].partition("@")
        commits[action].add(ref)
    assert {action: refs for action, refs in commits.items() if len(refs) > 1} == {}


def test_every_setup_uv_step_pins_the_same_exact_uv_release():
    versions: dict[str, str | None] = {}
    for name, job, index, step in _action_steps():
        if step["uses"].startswith("astral-sh/setup-uv@"):
            version = (step.get("with") or {}).get("version")
            versions[f"{name}:{job}[{index}]"] = version
    assert {
        where: version
        for where, version in versions.items()
        if not (isinstance(version, str) and re.fullmatch(r"\d+\.\d+\.\d+", version))
    } == {}
    assert len(set(versions.values())) == 1, versions


def _takes_the_locked_build_constraints(
    invocation: workflow_shell.UvInvocation, step: tuple[Command, ...]
) -> bool:
    """Whether ``invocation``'s one lock override is the locked build export.

    That is: a `uv pip install` whose only --build-constraints is spelled out
    as `--build-constraints "$build_constraints"`, in a step that assigns
    `build_constraints` once, to the staging path, and writes it with the
    `build` group export before the install. Nothing else in the step may
    mention it, by variable or by literal path, and neither the export nor an
    install that reads it may redirect, so no redirect, copy or second
    assignment can swap or truncate the file. This reads commands, so it cannot
    see a loop header that rebinds the variable; the staging steps' text count
    in ``test_verification_site_packages_lock.py`` does.
    """
    words = invocation.command.words
    if invocation.subcommand != "pip install":
        return False
    if invocation.options.count("--build-constraints") != 1:
        return False
    if words.count("--build-constraints") != 1:
        return False  # spelled -b or --build-constraints=FILE
    index = words.index("--build-constraints")
    if words[index + 1 : index + 2] != ("$build_constraints",):
        return False
    positions = {id(command): position for position, command in enumerate(step)}
    install = positions[id(invocation.command)]
    assignments = [
        position
        for position, command in enumerate(step)
        if any(
            assignment.partition("=")[0] == "build_constraints"
            for assignment in command.assignments
        )
    ]
    exports = [
        position
        for position, command in enumerate(step)
        if command.words == LOCKED_BUILD_CONSTRAINTS_EXPORT
    ]
    if len(assignments) != 1 or len(exports) != 1:
        return False
    [assigned] = assignments
    if step[assigned].words or step[assigned].assignments != (
        LOCKED_BUILD_CONSTRAINTS_ASSIGNMENT,
    ):
        return False
    if not assigned < exports[0] < install:
        return False
    literal = LOCKED_BUILD_CONSTRAINTS_ASSIGNMENT.rpartition("/")[2]
    for command in step:
        if "build_constraints" not in command.line and literal not in command.line:
            continue
        if command is step[assigned]:
            continue
        # `> "$RUNNER_TEMP/axiom-verification-build-constraints.txt"` on any
        # command, this one included, would empty the file before uv reads it.
        if re.search(r"[<>]", command.line) or literal in command.line:
            return False
        if command.words == LOCKED_BUILD_CONSTRAINTS_EXPORT:
            continue
        uv = workflow_shell.uv_invocation(command, UV_OPTIONS)
        if uv is None or uv.subcommand != "pip install":
            return False
        if command.line.count("build_constraints") != 1:
            return False
        if command.words.count("--build-constraints") != 1:
            return False
        at = command.words.index("--build-constraints")
        if command.words[at + 1 : at + 2] != ("$build_constraints",):
            return False
    return True


def test_every_uv_sync_run_export_and_lock_stays_on_the_lock():
    step_commands: dict[str, tuple[Command, ...]] = {}
    for name, job, index, step in _steps():
        # The same cached commands _uv_invocations reads, so the install's
        # position in its step can be found by identity.
        step_commands[f"{name}:{job}[{index}]"] = _script_commands(
            step.get("run", ""), name, job
        )
    offenders = []
    for where, invocation in _uv_invocations():
        options = set(invocation.options)
        text = f"{where} {invocation.command.line}"
        overrides = options & LOCK_OVERRIDES
        if overrides == {"--build-constraints"} and (
            _takes_the_locked_build_constraints(invocation, step_commands[where])
        ):
            overrides = set()
        if overrides:
            offenders.append(text)
        elif invocation.subcommand in {"sync", "run", "export"}:
            if not options & {"--locked", "--frozen"}:
                offenders.append(text)
        elif invocation.subcommand == "lock":
            # `uv lock` without these may rewrite uv.lock from the network.
            if not options & {"--check", "--dry-run", "--offline"}:
                offenders.append(text)
    assert offenders == []


LOCKED_BUILD_STEP = """\
build_constraints="$RUNNER_TEMP/axiom-verification-build-constraints.txt"
uv export --no-config --locked --only-group build --no-emit-project \\
  --format requirements-txt --output-file "$build_constraints"
uv pip install --no-config --python .venv/bin/python --target "$site_packages" \\
  --no-cache --build-constraints "$build_constraints" --no-deps .
"""
_INSTALL = (
    'uv pip install --no-config --python .venv/bin/python --target "$site_packages"'
)
_EXPORT = (
    "uv export --no-config --locked --only-group build --no-emit-project"
    ' --format requirements-txt --output-file "$build_constraints"'
)


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                '"$build_constraints" --no-deps', '"$o" --no-deps'
            ),
            id="another-file",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace("--only-group build", "--only-group dev"),
            id="another-group",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace("--no-config --locked", "--no-config --frozen"),
            id="unchecked-export",
        ),
        pytest.param(
            'build_constraints="$RUNNER_TEMP/axiom-verification-build-constraints.txt"\n'
            f'{_INSTALL} --build-constraints "$build_constraints" --no-deps .\n'
            f"{_EXPORT}\n",
            id="export-after-install",
        ),
        pytest.param(
            'build_constraints="$RUNNER_TEMP/axiom-verification-build-constraints.txt"\n'
            f'{_INSTALL} --build-constraints "$build_constraints" --no-deps .\n',
            id="no-export",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace("--build-constraints", "-b"),
            id="short-option",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                '--build-constraints "$build_constraints"',
                '--build-constraints="$build_constraints"',
            ),
            id="attached-value",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                f"{_INSTALL}",
                'echo "hatchling" > "$build_constraints"\n' + _INSTALL,
            ),
            id="overwritten",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                f"{_INSTALL}",
                'build_constraints="$RUNNER_TEMP/other.txt"\n' + _INSTALL,
            ),
            id="reassigned",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                '"$RUNNER_TEMP/axiom-verification-build-constraints.txt"',
                '"$GITHUB_WORKSPACE/build-constraints.txt"',
            ),
            id="checked-in-path",
        ),
        pytest.param(
            LOCKED_BUILD_STEP
            + 'uv pip compile --build-constraints "$build_constraints" r.in\n',
            id="not-an-install",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                "--no-deps .",
                '--no-deps . > "$RUNNER_TEMP/axiom-verification-build-constraints.txt"',
            ),
            id="install-truncates-the-literal-path",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                _INSTALL,
                ': > "$RUNNER_TEMP/axiom-verification-build-constraints.txt"\n'
                + _INSTALL,
            ),
            id="truncated-by-literal-path",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                _INSTALL,
                "cp /tmp/hatchling.txt "
                "$RUNNER_TEMP/axiom-verification-build-constraints.txt\n" + _INSTALL,
            ),
            id="copied-over-by-literal-path",
        ),
        pytest.param(
            LOCKED_BUILD_STEP.replace(
                '--output-file "$build_constraints"',
                '--output-file "$build_constraints" > "$build_constraints"',
            ),
            id="export-redirects",
        ),
        # A line that only redirects truncates the file too; the reader keeps
        # it as a command with no words.
        *(
            pytest.param(
                LOCKED_BUILD_STEP.replace(_INSTALL, f"{line}\n{_INSTALL}"),
                id=form,
            )
            for form, line in {
                "exec-redirect-variable": 'exec 3> "$build_constraints"',
                "exec-redirect-literal": (
                    'exec 3> "$RUNNER_TEMP/axiom-verification-build-constraints.txt"'
                ),
                "bare-redirect-variable": '> "$build_constraints"',
                "bare-redirect-literal": (
                    '> "$RUNNER_TEMP/axiom-verification-build-constraints.txt"'
                ),
                "aliased": 'other="$build_constraints"',
                "guarded-expansion": ': > "${build_constraints:?}"',
                "guarded-expansion-copy": 'cp -f /etc/hosts "${build_constraints:?}"',
                "guarded-expansion-alias": 'other="${build_constraints:?}"',
                "export": "export build_constraints=/etc/hosts",
                "declare": "declare build_constraints=/etc/hosts",
                "readonly": "readonly build_constraints=/etc/hosts",
                "append-assignment": "build_constraints+=.bak",
                "read": "read -r build_constraints < /etc/hosts",
                "printf-v": "printf -v build_constraints %s /etc/hosts",
            }.items()
        ),
    ],
)
def test_only_the_locked_build_export_may_constrain_builds(monkeypatch, script):
    workflows = copy.deepcopy(_workflows())
    dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"].append({"run": script})
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_every_uv_sync_run_export_and_lock_stays_on_the_lock()


def test_the_locked_build_export_constrains_builds(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"].append(
        {"run": LOCKED_BUILD_STEP}
    )
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    test_every_uv_sync_run_export_and_lock_stays_on_the_lock()


def test_no_workflow_runs_an_unpinned_uv_tool_or_edits_the_dependencies():
    offenders = [
        f"{where} {invocation.command.line}"
        for where, invocation in _uv_invocations()
        if invocation.subcommand in {"add", "remove", "uvx", "tool install", "tool run"}
    ]
    assert offenders == []


def test_every_package_install_stages_a_target_directory():
    # Only a staged runtime tree may be installed outside the lock; an install
    # into an environment (`uv venv && uv pip install -e .`) may not.
    offenders = []
    for where, command in _commands(_steps()):
        invocation = workflow_shell.uv_invocation(command, UV_OPTIONS)
        if invocation is not None and invocation.subcommand in {
            "pip install",
            "pip sync",
        }:
            staged = "--target" in invocation.options
        elif _pip_installs(command):
            staged = _stages_target(command.words)
        else:
            continue
        if not staged:
            offenders.append(f"{where} {command.line}")
    assert offenders == []


# A UV_* name, however it is spelled:
# - a `UV_` prefix at a name boundary, so `UV_${X}` and `UV_{A,B}` count but
#   LOCKED_UV_VERSION does not;
# - a `UV_` after a backslash or `%` and up to twelve escape or directive
#   characters, which covers every escape bash, echo -e or printf reads
#   (`\\n`, `\\012`, `\\0012`, `\\x0a`, `\\u0a`, `\\U0000000a`, `\\cJ`) and printf
#   directives such as `%s` or `%.0s`;
# - `UV` standing alone as a word, the building block of a computed name
#   (`for p in UV PIP; do export "${p}_INDEX_URL=..."`) or a brace
#   alternative (`{UV,PIP}_INDEX_URL`).
UV_NAME = re.compile(
    r"(?<![A-Za-z0-9_])UV_[A-Z0-9_]*"
    r"|(?<=[\\%])[A-Za-z0-9.*#+-]{0,12}UV_[A-Z0-9_]*"
    r"|(?<![A-Za-z0-9_])UV(?![A-Za-z0-9_])"
)
ENV_BUILTINS = frozenset({"declare", "export", "local", "readonly", "typeset"})
# Ways to build an upper-case name from lower-case text (`uv` -> `UV`), which
# the name rule cannot see through, so they fail closed.
CASE_CONVERSION = re.compile(
    r"\$\{[#!]?[A-Za-z_][A-Za-z0-9_]*(?:\[[^]]*\])?(?:\^|,|@[uUL])"
    r"|\b(?:toupper|tolower)\b|\\[UL]"
)
LOWER_SET = re.compile(r"\[:lower:\]|a-z")
UPPER_SET = re.compile(r"\[:upper:\]|A-Z")


def _tr_converts_case(words: tuple[str, ...]) -> bool:
    """Whether `tr SET1 SET2` translates between lower and upper case.

    Deleting or squeezing (`tr -cs 'a-z0-9' '-'`) converts nothing.
    """
    if not words or words[0].rsplit("/", 1)[-1] != "tr":
        return False
    sets = [word for word in words[1:] if not word.startswith("-")]
    return len(sets) >= 2 and any(
        (LOWER_SET.search(a) and UPPER_SET.search(b))
        or (UPPER_SET.search(a) and LOWER_SET.search(b))
        for a, b in [(sets[0], sets[1])]
    )


# Steps that may write $GITHUB_ENV, which sets variables for every later step,
# and the only names each writes. A new writer needs a reviewed entry here.
GITHUB_ENV_WRITERS = {
    ("targeted-signed-reencode.yml", "encode", "Select the versioned encoder commit"): {
        "AXIOM_ENCODER_COMMIT",
    },
    ("targeted-signed-reencode.yml", "encode", "Validate dependent cascade"): {
        "DEPENDENT_CASCADE_MODE",
        "DEPENDENT_RULESPEC_PATHS_JSON",
    },
}


def _strings(node):
    """Every key and string value in a parsed workflow."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)
    elif isinstance(node, str):
        yield node


def test_no_workflow_sets_uv_environment_variables():
    """No workflow text names a UV_* variable.

    UV_UPGRADE, UV_OFFLINE, UV_FROZEN, UV_INDEX_URL and the rest change how
    uv resolves, invisibly to the option checks above. A workflow can set
    them inline, with export, in an env: block, or through $GITHUB_ENV (by
    redirect, group, tee, heredoc or multiline string). Rather than trace
    where each script's output goes, the rule is textual and conservative:
    no key or string anywhere in a workflow may contain a UV_* name,
    including one spelled with a brace expansion or after an escape, nor the
    word UV on its own; each command's words and assignments, after quote
    removal, are checked the same way; and export/declare may not compute a
    variable's name.

    This is a lint with enumerated coverage, not a proof that no UV_*
    variable can be set; what it misses in the test jobs, the runtime
    locked-set check catches, and every test job runs that check. On top of the name rule: case conversion
    (`${x^^}`, `declare -u`, `tr a-z A-Z`, `toupper`, `\\U`) fails closed,
    computed names in export/declare/env/sudo fail closed, and only the
    reviewed steps in GITHUB_ENV_WRITERS may write $GITHUB_ENV, whatever
    names they build. A harmless mention (a log line, a read) fails loudly
    instead; add a name to UV_NAMES_ALLOWED only for a reviewed read.
    Workflows configure uv through flags. setup-uv itself exports
    UV_PYTHON_INSTALL_DIR and UV_CACHE_DIR, which set where uv installs
    Python and caches, not what it resolves; the test below keeps its other
    inputs, such as python-version (UV_PYTHON), out.
    """
    offenders = [
        f"{name}: {found}"
        for name, workflow in _workflows()
        for text in _strings(workflow)
        for found in sorted(
            {match.group() for match in UV_NAME.finditer(text)} - UV_NAMES_ALLOWED
        )
    ]
    for name, job, index, step in _steps():
        for command in _script_commands(step.get("run", ""), name, job):
            # The same rule on each command's words and assignments after
            # quote removal and $'...' decoding, so `U"V_X"=1` and
            # `$'\\x55V_X'` count too.
            offenders += [
                f"{name}:{job}[{index}] {found}"
                for text in (*command.words, *command.assignments)
                for found in sorted(
                    {m.group() for m in UV_NAME.finditer(text)} - UV_NAMES_ALLOWED
                )
            ]
            # Case conversion builds an upper-case name the rule cannot see.
            # A nameref (`declare -n ref="$name"`) is indirection too.
            if command.program in {"declare", "local", "typeset"} and any(
                re.fullmatch(r"-[A-Za-z]*n[A-Za-z]*", word)
                for word in command.words[1:]
            ):
                offenders.append(f"{name}:{job}[{index}] declares a nameref")
            if _tr_converts_case(command.words) or (
                command.program in {"declare", "local", "typeset"}
                and any(
                    re.fullmatch(r"[-+][A-Za-z]*[luc][A-Za-z]*", word)
                    for word in command.words[1:]
                )
            ):
                offenders.append(f"{name}:{job}[{index}] converts case: {command.line}")
            # A computed name (`export "${prefix}_X=1"`) cannot be checked, so
            # it fails closed.
            if command.program in ENV_BUILTINS:
                offenders += [
                    f"{name}:{job}[{index}] computes a variable name: {word}"
                    for word in command.words[1:]
                    if not word.startswith("-")
                    and re.search(r"[$`\ue000]", word.partition("=")[0])
                ]
        if CASE_CONVERSION.search(step.get("run", "")):
            offenders.append(f"{name}:{job}[{index}] converts case")
        # `${!name}` reads a variable whose name is itself computed; the
        # array-key form `${!arr[@]}` is not indirection.
        if re.search(r"\$\{!(?![A-Za-z_][A-Za-z0-9_]*\[[@*]\]\})", step.get("run", "")):
            offenders.append(f"{name}:{job}[{index}] uses indirect expansion")
        # $GITHUB_ENV is also `${{ github.env }}`, and a step can pass either
        # through env:, so every string in the step is searched.
        step_text = "\n".join(_strings(step))
        if (
            re.search(r"GITHUB_ENV|github\.env\b", step_text)
            and (
                name,
                job,
                step.get("name"),
            )
            not in GITHUB_ENV_WRITERS
        ):
            offenders.append(f"{name}:{job}[{index}] writes $GITHUB_ENV unreviewed")
        # A $GITHUB_PATH write could put another `uv` or `python` first on PATH.
        if re.search(r"GITHUB_PATH|github\.path\b", step_text):
            offenders.append(f"{name}:{job}[{index}] writes $GITHUB_PATH")
    assert offenders == []


def test_reviewed_github_env_writers_set_only_their_names():
    for (name, job, step_name), allowed in GITHUB_ENV_WRITERS.items():
        workflow = dict(_workflows())[name]
        [step] = [
            s for s in workflow["jobs"][job]["steps"] if s.get("name") == step_name
        ]
        written = {
            match.group(1)
            for match in re.finditer(
                r"^\s*(?:printf|echo)\s+['\"]?([A-Z][A-Z0-9_]*)=.*GITHUB_ENV",
                step["run"],
                re.M,
            )
        }
        assert written == allowed, (name, job, step_name, written)
        assert step["run"].count("GITHUB_ENV") == len(allowed)


def _site_distributions() -> dict[str, str]:
    """Distributions in this interpreter's own site-packages, by version.

    A distribution installed from git is given as `git:<commit>`, from its
    PEP 610 direct_url.json.
    """
    paths = sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})
    found = {}
    for dist in importlib.metadata.distributions(path=paths):
        version = dist.version
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        if "vcs_info" in direct_url:
            version = "git:" + direct_url["vcs_info"]["commit_id"]
        found[canonicalize_name(dist.metadata["Name"])] = version
    return found


def test_the_test_environment_is_exactly_the_locked_set():
    """What the suite runs on is what uv.lock pins for the dev extra.

    This is the runtime guarantee behind the static checks: however the
    environment was built, it must hold exactly the locked distributions at
    their locked versions (a git dependency by name). CI builds it with
    `uv sync --locked --extra dev`; locally, set AXIOM_CHECK_LOCKED_ENV=1 in
    an environment synced the same way.
    """
    if not (
        os.environ.get("CI")
        or os.environ.get("GITHUB_ACTIONS") == "true"
        or os.environ.get("AXIOM_CHECK_LOCKED_ENV")
    ):
        pytest.skip("runs in CI, or with AXIOM_CHECK_LOCKED_ENV=1")
    # The reference comes from this repository's lock, whatever UV_* the step
    # inherited (UV_PROJECT, UV_PROJECT_ENVIRONMENT, ...).
    exported = subprocess.run(
        ["uv", "export", "--project", str(ROOT), "--locked", "--extra", "dev"]
        + ["--no-hashes", "--no-header", "--no-annotate", "--no-emit-project"],
        cwd=ROOT,
        env=Names({k: v for k, v in os.environ.items() if not k.startswith("UV_")}),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    locked: dict[str, str] = {}
    for line in exported.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        specifier = str(requirement.specifier)
        # A registry package by version; a git dependency by its commit.
        locked[canonicalize_name(requirement.name)] = (
            specifier[2:]
            if specifier.startswith("==")
            else "git:" + requirement.url.rpartition("@")[2]
        )
    installed = _site_distributions()
    installed.pop("axiom-encode", None)
    assert len(locked) >= 50
    assert sorted(installed) == sorted(locked)
    assert {
        name: (version, locked[name])
        for name, version in installed.items()
        if version != locked[name]
    } == {}


def test_setup_uv_takes_only_a_version():
    # Its other inputs export UV_* variables (python-version sets UV_PYTHON,
    # tool-dir sets UV_TOOL_DIR, ...) that later uv calls would honour. The one
    # exception is enable-cache, and only to turn the cache off.
    inputs = [
        f"{name}:{job}[{index}] {(step.get('with') or {})}"
        for name, job, index, step in _action_steps()
        if step["uses"].startswith("astral-sh/setup-uv@")
        and not (
            set(step.get("with") or {}) == {"version"}
            or (
                set(step.get("with") or {}) == {"version", "enable-cache"}
                and step["with"]["enable-cache"] == "false"
            )
        )
    ]
    assert inputs == []


def _uv_try_problems(steps) -> list[str]:
    """What differs from the one form that installs uv in three tries.

    The action reads its version list from raw.githubusercontent.com, and one
    503 there failed a whole merge group. Two tries may fail, each followed by a
    wait. The third has no ``continue-on-error``, so a job never goes on without
    the pinned uv.
    """

    at = [
        index
        for index, step in enumerate(steps)
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    if not at:
        return []
    first = at[0]
    if at != [first, first + 2, first + 4]:
        return [f"setup-uv steps at {at}"]
    one, wait_one, two, wait_two, three = steps[first : first + 5]
    failed = "steps.uv-try-{}.outcome == 'failure'"
    action = {key: one.get(key) for key in ("uses", "with")}
    name = three.get("name")
    expected = [
        {
            "name": f"{name}, first try",
            "id": "uv-try-1",
            **({"if": one["if"]} if "if" in one else {}),
            "continue-on-error": True,
            **action,
        },
        {
            "name": "Wait for the uv download host",
            "if": failed.format(1),
            "run": "sleep 15",
        },
        {
            "name": f"{name}, second try",
            "id": "uv-try-2",
            "if": failed.format(1),
            "continue-on-error": True,
            **action,
        },
        {
            "name": "Wait longer for the uv download host",
            "if": failed.format(2),
            "run": "sleep 45",
        },
        {"name": name, "if": failed.format(2), **action},
    ]
    found = [one, wait_one, two, wait_two, three]
    return [
        f"step {first + index} is {step}"
        for index, (step, wanted) in enumerate(zip(found, expected, strict=True))
        if step != wanted
    ]


def test_uv_is_installed_in_three_tries():
    jobs = {
        f"{name}:{job_name}": job.get("steps", [])
        for name, workflow in _workflows()
        for job_name, job in workflow["jobs"].items()
    }
    assert {
        where: problems
        for where, steps in jobs.items()
        if (problems := _uv_try_problems(steps))
    } == {}
    # The condition of the first try, for each job that installs uv.
    conditions = {
        where: step.get("if")
        for where, steps in jobs.items()
        for step in steps
        if step.get("id") == "uv-try-1"
    }
    assert len(conditions) == 22
    assert {where: value for where, value in conditions.items() if value} == {
        "snap-dispatch-queue.yml:queue": "env.ACTION == 'build'",
        "validate-snap-queue-activation.yml:validate": (
            "${{ steps.transition.outputs.initial == 'true' }}"
        ),
        "verifier-drift.yml:report": "steps.select.outputs.run == 'true'",
    }


@pytest.mark.parametrize(
    "mutation",
    [
        lambda steps, at: steps.__delitem__(slice(at + 1, at + 5)),
        lambda steps, at: steps.__delitem__(slice(at, at + 5)),
        lambda steps, at: steps[at].update({"if": "false"}),
        lambda steps, at: steps[at + 4].update({"continue-on-error": True}),
        lambda steps, at: steps[at + 4].update({"if": "always()"}),
        lambda steps, at: steps[at + 4].pop("if"),
        lambda steps, at: steps[at + 2].pop("if"),
        lambda steps, at: steps[at + 2].update({"with": {"version": "0.11.8"}}),
        lambda steps, at: steps[at + 1].update({"run": "sleep 15; true"}),
        lambda steps, at: steps[at + 3].update({"continue-on-error": True}),
        lambda steps, at: steps[at].update({"env": {"UV_OFFLINE": "1"}}),
    ],
    ids=[
        "one-try",
        "no-install",
        "first-never",
        "third-may-fail",
        "third-always",
        "third-unconditional",
        "second-unconditional",
        "another-version",
        "wait-runs-more",
        "wait-may-fail",
        "try-with-env",
    ],
)
def test_another_way_to_install_uv_is_caught(monkeypatch, mutation):
    workflows = copy.deepcopy(_workflows())
    steps = dict(workflows)["ci.yml"]["jobs"]["test"]["steps"]
    at = next(i for i, step in enumerate(steps) if step.get("id") == "uv-try-1")
    mutation(steps, at)
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_uv_is_installed_in_three_tries()


LOCKED_INSTALL = """\
for limit in 5m 5m 30m; do
  if timeout --kill-after=10s "$limit" uv sync --locked --python {python} --extra dev; then
    exit 0
  fi
  echo "::warning::The install failed or took longer than $limit."
  rm -rf .venv
done
exit 1
"""


def _locked_installs() -> dict[str, list[dict]]:
    return {
        job_name: steps
        for job_name, job in dict(_workflows())["ci.yml"]["jobs"].items()
        if (
            steps := [
                step
                for step in job.get("steps", [])
                if "uv sync" in step.get("run", "")
            ]
        )
    }


def test_ci_installs_the_locked_set_in_three_tries_with_a_limit():
    # A clone of axiom-oracles that hangs held one shard for 57 minutes. Exact,
    # with no other key, so that no step can pass without a finished install.
    matrix = "${{ matrix.python-version }}"
    assert _locked_installs() == {
        job_name: [
            {
                "name": "Install locked dependencies",
                "run": LOCKED_INSTALL.format(python=python),
            }
        ]
        for job_name, python in {
            "test": matrix,
            "real-engine": "3.13",
            "locked-builds": matrix,
            "quick-tests": "3.13",
            "lint": "3.13",
            "replay-benchmark": "3.13",
        }.items()
    }


def test_each_ci_job_installs_the_locked_set_once():
    # Read by the command reader, so that an option before `sync` hides nothing.
    jobs = [
        where.partition("[")[0]
        for where, invocation in _uv_invocations()
        if where.startswith("ci.yml:") and invocation.subcommand == "sync"
    ]
    assert sorted(jobs) == sorted(f"ci.yml:{job}" for job in _locked_installs())


def test_a_job_that_installs_leaves_time_for_the_third_try():
    # Two tries of five minutes, then a third that works, and the job's own work.
    jobs = dict(_workflows())["ci.yml"]["jobs"]
    for job_name in _locked_installs():
        assert jobs[job_name].get("timeout-minutes", 360) >= 30, job_name


HANGS = "sleep 900"
# Ends only with the KILL that follows an ignored TERM.
IGNORES_TERM = "trap '' TERM; touch ignores-term; while true; do sleep 1; done"


@pytest.mark.skipif(shutil.which("timeout") is None, reason="needs GNU timeout")
@pytest.mark.parametrize(
    ("tries", "status"),
    [
        (["exit 0"], 0),
        (["exit 1", "exit 0"], 0),
        ([HANGS, "exit 0"], 0),
        ([IGNORES_TERM, "exit 0"], 0),
        (["exit 2", HANGS, "exit 0"], 0),
        (["exit 1", "exit 1", "exit 1"], 1),
        ([HANGS, HANGS, HANGS], 1),
    ],
    ids=[
        "works",
        "fails-once",
        "hangs-once",
        "hangs-and-ignores-term",
        "third-try-works",
        "fails-three-times",
        "hangs-three-times",
    ],
)
def test_a_locked_install_that_fails_or_hangs_is_tried_again(tmp_path, tries, status):
    # Each try knows itself by its limit, and only one that hangs has a short
    # one. So a busy machine can't change what a try does. The one that ignores
    # TERM gets longer, to set its trap.
    limits = [
        f"{ {HANGS: 3, IGNORES_TERM: 15}.get(command, 300) }.{number}s"
        for number, command in enumerate((tries + ["exit 9"] * 2)[:3], 1)
    ]
    for limit, command in zip(limits, tries):
        # A try that finds an earlier one's .venv ends the test as red.
        (tmp_path / f"try-{limit}").write_text(
            f"[ ! -e .venv ] || {{ echo LEFTOVER; exit 9; }}\nmkdir .venv\n{command}\n"
        )
    (tmp_path / "uv").write_text(f'#!/bin/bash\nexec bash "{tmp_path}/try-$limit"\n')
    (tmp_path / "uv").chmod(0o755)
    script = LOCKED_INSTALL.format(python="3.13")
    script = script.replace("5m 5m 30m", " ".join(limits)).replace("=10s", "=1s")
    result = subprocess.run(
        ["bash", "-e", "-c", f"export limit\n{script}"],
        cwd=tmp_path,
        env=Names({"PATH": f"{tmp_path}{os.pathsep}{environment_variable('PATH')}"}),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == status, result.stderr
    assert result.stdout.count("::warning::") == len(tries) - (status == 0)
    assert "LEFTOVER" not in result.stdout
    assert (tmp_path / "ignores-term").exists() == (IGNORES_TERM in tries)
    # A failed install leaves nothing, a finished one its .venv.
    assert (tmp_path / ".venv").exists() == (status == 0)


def _environment_jobs():
    for name, workflow in _workflows():
        for job_name, job in workflow["jobs"].items():
            if job.get("environment") is not None:
                yield name, job_name, job


def _needed(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def _feeding_jobs():
    """Jobs without an environment that a job with one needs, also through others.

    Such a job hands its outputs or artifacts to the job that holds the key.
    """

    for name, workflow in _workflows():
        jobs = workflow["jobs"]
        waiting = [
            needed
            for job in jobs.values()
            if job.get("environment") is not None
            for needed in _needed(job)
        ]
        seen: set[str] = set()
        while waiting:
            job_name = waiting.pop()
            if job_name in seen:
                continue
            seen.add(job_name)
            waiting += _needed(jobs[job_name])
            if jobs[job_name].get("environment") is None:
                yield name, job_name, jobs[job_name]


def test_key_bearing_jobs_never_use_the_uv_cache():
    # A job that selects an environment can read that environment's secrets
    # (the apply key, the repository token). setup-uv's default enable-cache,
    # "auto", restores and saves the uv cache on hosted runners, and an entry
    # under the same key can be written by any run on main, including test
    # code an ordinary PR merged. Such a job must not restore one: its setup-uv
    # turns the cache off, setup-go (whose cache defaults to true) does too, and
    # no other step uses an Actions cache: no cache action (actions/cache,
    # Swatinem/rust-cache, anything named for caching) and no action told to
    # cache through a ``cache`` input (setup-python, setup-node, ...).
    # The same holds for a job that such a job needs: what it computes from a
    # poisoned cache reaches the job with the key.
    # Jobs that hold secrets without an environment are out of this check.
    offenders = []
    for name, job_name, job in [*_environment_jobs(), *_feeding_jobs()]:
        for index, step in enumerate(job.get("steps", [])):
            uses = step.get("uses", "")
            action = uses.split("@")[0]
            inputs = step.get("with") or {}
            where = f"{name}:{job_name}[{index}]"
            if not uses:
                continue
            if action == "astral-sh/setup-uv":
                if inputs.get("enable-cache") != "false":
                    offenders.append(f"{where} setup-uv without enable-cache false")
            elif action == "actions/setup-go":
                if inputs.get("cache") not in (False, "false"):
                    offenders.append(f"{where} setup-go without cache false")
            elif "cache" in action.lower():
                offenders.append(f"{where} {action}")
            elif inputs.get("cache") not in (None, "", False, "false"):
                offenders.append(f"{where} {action} cache {inputs['cache']!r}")
    assert offenders == []


def test_key_bearing_jobs_are_found():
    # The cache check is not vacuous: both signing-side workflows are seen.
    jobs = {(name, job_name) for name, job_name, _ in _environment_jobs()}
    assert ("targeted-signed-reencode.yml", "encode") in jobs
    assert any(name == "finalize-signed-snap-queue.yml" for name, _ in jobs)
    # And so is the job whose plan the review status App writes.
    feeding = {(name, job_name) for name, job_name, _ in _feeding_jobs()}
    assert ("candidate-review-publish.yml", "plan") in feeding
    assert ("candidate-review-publish.yml", "settings") in feeding


@pytest.mark.parametrize("attempt", [0, 1, 2])
@pytest.mark.parametrize("value", [None, "true", "auto"])
def test_a_job_that_feeds_a_key_bearing_job_and_uses_a_cache_is_caught(
    monkeypatch, value, attempt
):
    workflows = copy.deepcopy(_workflows())
    jobs = dict(workflows)["candidate-review-publish.yml"]["jobs"]
    assert jobs["plan"].get("environment") is None
    tries = [
        step
        for step in jobs["plan"]["steps"]
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    assert len(tries) == 3
    setup_uv = tries[attempt]
    if value is None:
        del setup_uv["with"]["enable-cache"]
    else:
        setup_uv["with"]["enable-cache"] = value
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_key_bearing_jobs_never_use_the_uv_cache()


@pytest.mark.parametrize(
    "mutation",
    [
        "drop",
        "true",
        "auto",
        "cache-action",
        "setup-go-cache",
        "setup-go-default",
        "setup-python-cache",
        "setup-node-cache",
        "rust-cache",
        "cache-restore",
    ],
)
def test_a_key_bearing_job_using_a_cache_is_caught(monkeypatch, mutation):
    workflows = copy.deepcopy(_workflows())
    steps = dict(workflows)["targeted-signed-reencode.yml"]["jobs"]["encode"]["steps"]
    setup_uv = next(
        step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv@")
    )
    if mutation == "drop":
        del setup_uv["with"]["enable-cache"]
    elif mutation in ("true", "auto"):
        setup_uv["with"]["enable-cache"] = mutation
    elif mutation == "cache-action":
        steps.insert(
            0, {"uses": "actions/cache@" + "0" * 40, "with": {"path": "~/.cache/uv"}}
        )
    elif mutation == "setup-go-default":
        step = next(
            s for s in steps if s.get("uses", "").startswith("actions/setup-go@")
        )
        del step["with"]["cache"]
    elif mutation == "setup-go-cache":
        step = next(
            s for s in steps if s.get("uses", "").startswith("actions/setup-go@")
        )
        step["with"]["cache"] = True
    else:
        # The job installs Python with uv and Rust without caching; these steps are new.
        steps.insert(
            0,
            {
                "setup-python-cache": {
                    "uses": "actions/setup-python@" + "0" * 40,
                    "with": {"python-version": "3.13", "cache": "pip"},
                },
                "setup-node-cache": {
                    "uses": "actions/setup-node@" + "0" * 40,
                    "with": {"node-version": "22", "cache": "npm"},
                },
                "rust-cache": {"uses": "Swatinem/rust-cache@" + "0" * 40},
                "cache-restore": {
                    "uses": "actions/cache/restore@" + "0" * 40,
                    "with": {"path": "~/.cache/uv", "key": "uv"},
                },
            }[mutation],
        )
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_key_bearing_jobs_never_use_the_uv_cache()


def test_setup_uv_enable_cache_other_than_false_is_caught(monkeypatch):
    workflows = copy.deepcopy(_workflows())
    for step in dict(workflows)["ci.yml"]["jobs"]["lint"]["steps"]:
        if step.get("uses", "").startswith("astral-sh/setup-uv@"):
            step["with"]["enable-cache"] = "true"
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    with pytest.raises(AssertionError):
        test_setup_uv_takes_only_a_version()


def test_setup_python_takes_only_a_python_version():
    # Its pip-install input installs packages with pip, outside the lock and
    # outside every run-script check.
    inputs = [
        f"{name}:{job}[{index}] {sorted(step.get('with') or {})}"
        for name, job, index, step in _action_steps()
        if step["uses"].startswith("actions/setup-python@")
        and not set(step.get("with") or {}) <= {"python-version"}
    ]
    assert inputs == []


def _supported_bash_shell(shell: str) -> bool:
    return (
        shell == HARDENED_SIGNER_SHELL
        or re.fullmatch(r"bash(?:\s.*)?", shell) is not None
    )


@pytest.mark.parametrize(
    ("shell", "allowed"),
    [
        ("bash", True),
        ("bash -e {0}", True),
        (HARDENED_SIGNER_SHELL, True),
        ("/bin/bash -e {0}", False),
        (HARDENED_SIGNER_SHELL.replace(" -p ", " "), False),
        (HARDENED_SIGNER_SHELL + " extra", False),
        ("/usr/bin/python {0}", False),
    ],
)
def test_bash_shell_exception_accepts_only_the_exact_hardened_launcher(
    shell: str, allowed: bool
) -> None:
    assert _supported_bash_shell(shell) is allowed


def test_every_step_runs_under_bash():
    # The reader follows bash; a pwsh or python step would go unread.
    shells = [
        f"{name}:{where} {shell}"
        for name, workflow in _workflows()
        for where, shell in [
            (
                "defaults",
                ((workflow.get("defaults") or {}).get("run") or {}).get("shell"),
            ),
            *(
                (job_name, ((job.get("defaults") or {}).get("run") or {}).get("shell"))
                for job_name, job in workflow["jobs"].items()
            ),
            *(
                (f"{job_name}[{index}]", step.get("shell"))
                for job_name, job in workflow["jobs"].items()
                for index, step in enumerate(job.get("steps", []))
                if "run" in step
            ),
        ]
        if shell is not None and not _supported_bash_shell(shell)
    ]
    assert shells == []


def _runner_labels(job: dict) -> list[str]:
    """The runner labels a job can run on, with `matrix.*` references resolved.

    Anything that cannot be resolved statically comes back as written, so the
    caller rejects it: an expression-valued matrix or `include`, an include
    entry that is not a mapping, or a value that is not a plain label.
    """
    runs_on = job.get("runs-on")
    labels = runs_on if isinstance(runs_on, list) else [runs_on]
    strategy = job.get("strategy") or {}
    matrix = (strategy.get("matrix") if isinstance(strategy, dict) else strategy) or {}
    resolved: list[str] = []
    for label in labels:
        if not isinstance(label, str):
            resolved.append(repr(label))  # a group or label mapping
            continue
        reference = re.fullmatch(r"\$\{\{\s*matrix\.([A-Za-z0-9_-]+)\s*\}\}", label)
        if reference is None:
            resolved.append(label)
            continue
        if not isinstance(matrix, dict):
            resolved.append(f"{label} from {matrix!r}")
            continue
        key = reference.group(1)
        values = matrix.get(key, [])
        # A copy: the parsed workflows are cached and shared between tests.
        values = list(values) if isinstance(values, list) else [values]
        include = matrix.get("include", [])
        if not isinstance(include, list):
            resolved.append(f"{label} with include {include!r}")
            include = []
        for entry in include:
            if not isinstance(entry, dict):
                resolved.append(f"{label} with include entry {entry!r}")
            elif key in entry:
                values.append(entry[key])
        resolved += [
            value if isinstance(value, str) else repr(value) for value in values
        ] or [label]
    return resolved


def test_every_job_runs_on_a_hosted_linux_or_macos_runner():
    # Windows runs `run:` steps under pwsh by default, which the reader does
    # not follow. An expression it cannot resolve fails too.
    runners = [
        f"{name}:{job_name} {label}"
        for name, workflow in _workflows()
        for job_name, job in workflow["jobs"].items()
        if "uses" not in job
        for label in _runner_labels(job)
        if not re.fullmatch(r"(?:ubuntu|macos)-[0-9a-z.-]+", label)
    ]
    assert runners == []


@pytest.mark.parametrize(
    ("runs_on", "matrix", "allowed"),
    [
        ("ubuntu-latest", {}, True),
        ("${{ matrix.os }}", {"os": ["ubuntu-latest", "macos-latest"]}, True),
        (
            "${{ matrix.runner }}",
            {"runner": ["ubuntu-latest", "windows-latest"]},
            False,
        ),
        (
            "${{ matrix.os }}",
            {"os": ["ubuntu-latest"], "include": [{"os": "windows-2022"}]},
            False,
        ),
        ("${{ inputs.runner }}", {}, False),
        (["self-hosted", "linux"], {}, False),
        ("${{ matrix.os }}", "${{ fromJSON(needs.x.outputs.matrix) }}", False),
        (
            "${{ matrix.os }}",
            {"os": ["ubuntu-latest"], "include": "${{ fromJSON(vars.EXTRA) }}"},
            False,
        ),
        ("${{ matrix.os }}", {"os": ["${{ inputs.os }}"]}, False),
    ],
)
def test_runner_labels_resolve_matrix_references(monkeypatch, runs_on, matrix, allowed):
    workflows = copy.deepcopy(_workflows())
    job = dict(workflows)["ci.yml"]["jobs"]["lint"]
    job["runs-on"] = runs_on
    job["strategy"] = {"matrix": matrix}
    monkeypatch.setattr(
        "tests.test_workflow_toolchain_pins._workflows", lambda: workflows
    )
    if allowed:
        test_every_job_runs_on_a_hosted_linux_or_macos_runner()
    else:
        with pytest.raises(AssertionError):
            test_every_job_runs_on_a_hosted_linux_or_macos_runner()


def test_no_python_file_declares_inline_script_dependencies():
    # `uv run script.py` resolves a PEP 723 `# /// script` block outside
    # uv.lock.
    tracked = subprocess.run(
        ["git", "ls-files", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tracked
    inline = [
        path
        for path in tracked
        if re.search(
            r"(?m)^# /// script$",
            (ROOT / path).read_text(encoding="utf-8", errors="ignore"),
        )
    ]
    assert inline == []


def test_job_containers_are_pinned_by_digest():
    images = [
        f"{name}:{job_name} {image}"
        for name, workflow in _workflows()
        for job_name, job in workflow["jobs"].items()
        for image in [
            (
                job["container"]["image"]
                if isinstance(job.get("container"), dict)
                else job.get("container")
            ),
            *(
                service.get("image") if isinstance(service, dict) else service
                for service in (job.get("services") or {}).values()
            ),
        ]
        if image and not re.fullmatch(r"\S+@sha256:[0-9a-f]{64}", image)
    ]
    assert images == []


@pytest.mark.parametrize(
    ("workflow_name", "job_name"),
    sorted(
        (workflow_name, job_name)
        for workflow_name, jobs in TEST_ENVIRONMENTS.items()
        for job_name in jobs
    ),
)
def test_test_environment_is_the_locked_dev_set(workflow_name, job_name):
    commands = [
        command
        for _, command in _commands(_job_steps(workflow_name, job_name))
        if command.words
    ]
    invocations = [
        (position, invocation)
        for position, command in enumerate(commands)
        if (invocation := workflow_shell.uv_invocation(command, UV_OPTIONS))
    ]

    syncs = [
        (position, invocation.command.words)
        for position, invocation in invocations
        if invocation.subcommand == "sync"
    ]
    assert len(syncs) == 1, syncs
    sync_position, sync_words = syncs[0]
    assert sync_words in LOCKED_DEV_SYNCS, sync_words
    if "${{matrix.python-version}}" in sync_words:
        job = dict(_workflows())[workflow_name]["jobs"][job_name]
        strategy = job.get("strategy")
        matrix = strategy.get("matrix") if isinstance(strategy, dict) else strategy
        assert isinstance(matrix, dict), matrix
        assert matrix.get("python-version") == ["3.13"], matrix

    # Nothing else builds or changes a Python environment in these jobs,
    # including through the command a `uv run` launches.
    # `uv run` syncs the environment first, so it could add an extra.
    assert [
        invocation.command.line
        for _, invocation in invocations
        if invocation.subcommand.partition(" ")[0]
        in {"add", "pip", "remove", "run", "tool", "uvx", "venv"}
    ] == []
    assert [
        command.line
        for command in commands
        if _runs_pip(command) or command.program in {"pipx", "pip-sync"}
    ] == []

    # The runtime locked-set check runs in a dedicated step after the sync,
    # pinned exactly: a single command (so no pipe, `|| true`, wrapper,
    # export or unset around it), no option that could deselect it, and no
    # `if:`, `env:`, `shell:` or `continue-on-error:` on the step. The job has
    # no `continue-on-error:` and no `if:` but its reviewed condition in
    # TEST_JOB_CONDITIONS, which skips the whole job, and nothing in scope overrides CI,
    # GITHUB_ACTIONS, pytest's options, or how the step's shell or Python
    # starts (BASH_ENV is sourced before every step), and no container.
    # Runner-provided CI can then only be changed through $GITHUB_ENV, which
    # only reviewed run: steps and pinned actions write.
    workflow = dict(_workflows())[workflow_name]
    job = workflow["jobs"][job_name]
    assert job.get("if") == TEST_JOB_CONDITIONS.get((workflow_name, job_name)), job_name
    assert "continue-on-error" not in job, job_name
    # A container's env:, --env options or image environment would reach the
    # pinned step unseen.
    assert "container" not in job, job_name
    overrides = re.compile(
        r"CI|GITHUB_ACTIONS|BASH_ENV|ENV|SHELLOPTS|BASHOPTS|PYTEST_\w+|PYTHON\w*|UV_\w+"
    )
    for scope in (workflow, job):
        env = scope.get("env") or {}
        assert isinstance(env, dict), env
        assert [key for key in env if overrides.fullmatch(key)] == [], env
        shell = ((scope.get("defaults") or {}).get("run") or {}).get("shell")
        assert shell in {None, "bash"}, shell
    steps = job["steps"]
    sync_step = next(
        index
        for index, step in enumerate(steps)
        for command in _script_commands(step.get("run", ""), workflow_name, job_name)
        if command.words == sync_words
    )
    dedicated = [
        index
        for index, step in enumerate(steps)
        if set(step) <= {"name", "run"}
        and " ".join(str(step.get("run", "")).split()) == RUNTIME_CHECK_RUN
    ]
    assert any(index > sync_step for index in dedicated), (
        f"{workflow_name}:{job_name} has no dedicated runtime-check step"
    )

    # Every tool the job runs comes from the synced .venv, after the sync.
    venv_uses = [
        position
        for position, command in enumerate(commands)
        if VENV_TOOL.fullmatch(command.words[0])
    ]
    assert venv_uses
    assert all(position > sync_position for position in venv_uses), venv_uses
    assert [
        command.line
        for command in commands
        if TOOLS.fullmatch(command.program)
        and not VENV_TOOL.fullmatch(command.words[0])
    ] == []
