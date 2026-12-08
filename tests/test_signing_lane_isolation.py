"""Signing-lane subcommands do not depend on ``axiom_encode.cli``.

``entrypoint.main`` dispatches ``guard-generated``,
``promote-reviewed-candidate``, ``signed-import-inventory``,
``apply-reviewed-repair``, ``migrate-retired-source-metadata`` (and #2442's
``engine-bind``, ``stage-signed-backfill``, ``admission-registry``) through
``signing_cli`` into ``signing_lane`` / ``reviewed_repair_patch``. This file
proves that a change to ``cli.py`` cannot change what those commands do:

1. Each command runs, through the real console entrypoint, in a package whose
   ``cli.py`` is replaced by a stub that raises on import, and produces the
   same exit code and output as with the real ``cli.py``.
2. No protected signing-lane module imports ``axiom_encode.cli`` (at module
   level or inside a function), names it in a string (``importlib``,
   ``sys.modules``), and every ``axiom_encode`` import they make lazily
   resolves in the stub package.
3. ``cli.main`` registers the same parsers the standalone path parses, and
   the entrypoint's dispatch set equals ``signing_cli.SIGNING_CLI_COMMANDS``.

Limits: the static check reads the protected modules only. Unprotected modules
that they import (for example ``harness.evals``) are outside this layer, as the
``CODEOWNERS`` header says; part 1 runs each command to a refusal that is
reached deep inside ``signing_lane``, not to a signature.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from axiom_encode import entrypoint, signing_cli

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "axiom_encode"

# Protected modules on the dispatch path of the commands above. Each is in
# .github/CODEOWNERS (tests/test_codeowners.py pins the entries).
# ``entrypoint.py`` imports ``cli`` for every other command, after the
# signing dispatch; test_entrypoint_imports_cli_only_after_signing_dispatch
# pins that order.
PROTECTED_SIGNING_MODULES = (
    "signing_cli.py",
    "signing_lane.py",
    "signing_maintenance.py",
    "eval_lane.py",
    "gate_lane.py",
    "runtime_attestation.py",
    "engine_binding.py",
    "prepare_signed_backfill.py",
    "reviewed_repair_patch.py",
)
MOVED_COMMANDS = (
    "guard-generated",
    "promote-reviewed-candidate",
    "signed-import-inventory",
    "apply-reviewed-repair",
    "migrate-retired-source-metadata",
    "normalize-proof-atom-kinds",
    "migration-inventory",
    "migration-cascade-proof-hashes",
    "verifier-identity",
    "refresh-applied-manifest",
    "bind-source-verification",
    "review-record",
    "manifest-census",
    "retire",
    "migrate-rulespec-paths",
    "validate",
    "validation-waivers",
    "proof-validate",
    "oracle-coverage",
    "checks",
    "test",
    "eval",
    "eval-source",
    "eval-suite",
    "eval-suite-revalidate",
    "eval-suite-report",
    "eval-suite-archive",
)
ALL_SIGNING_CLI_COMMANDS = (
    *MOVED_COMMANDS,
    "engine-bind",
    "stage-signed-backfill",
    "admission-registry",
)
CLI_STUB = 'raise ImportError("axiom_encode.cli is a stub in this test")\n'


def cli_references(source: str) -> list[str]:
    """Return every way ``source`` can reach ``axiom_encode.cli``."""

    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "axiom_encode.cli":
                    found.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if (node.level == 0 and module == "axiom_encode.cli") or (
                node.level == 1 and module == "cli"
            ):
                found.append(f"line {node.lineno}: from {module} import")
            if (node.level == 1 and module == "") or (
                node.level == 0 and module == "axiom_encode"
            ):
                if any(alias.name == "cli" for alias in node.names):
                    found.append(f"line {node.lineno}: import of the cli module")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # A module name in a string (importlib, sys.modules); prose such
            # as a docstring that mentions the module is not a reference.
            if re.fullmatch(r"\s*axiom_encode\.cli(\.\w+)*\s*", node.value):
                found.append(f"line {node.lineno}: string {node.value!r}")
    return found


def _lazy_package_imports(source: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return ``(module, names)`` for every package-relative import."""

    imports = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            names = tuple(alias.name for alias in node.names)
            imports.append(
                (
                    f"axiom_encode.{node.module}" if node.module else "axiom_encode",
                    names,
                )
            )
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "axiom_encode"
        ):
            imports.append((node.module, tuple(alias.name for alias in node.names)))
    return imports


@pytest.fixture(scope="module")
def stub_package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of the package (by symlink) whose ``cli.py`` raises on import."""

    root = tmp_path_factory.mktemp("stub-cli")
    package = root / "axiom_encode"
    package.mkdir()
    for entry in PACKAGE.iterdir():
        if entry.name in {"cli.py", "__pycache__"}:
            continue
        (package / entry.name).symlink_to(entry)
    (package / "cli.py").write_text(CLI_STUB, encoding="utf-8")
    return root


def _env(pythonpath: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AXIOM_")}
    env["PYTHONPATH"] = str(pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["COLUMNS"] = "100"
    return env


def _run_entrypoint(pythonpath: Path, argv: list[str], cwd: Path):
    script = (
        "import sys\n"
        "import axiom_encode\n"
        f"assert axiom_encode.__file__.startswith({str(pythonpath)!r}), axiom_encode.__file__\n"
        "from axiom_encode import entrypoint\n"
        f"sys.argv = ['axiom-encode', *{argv!r}]\n"
        "try:\n"
        "    code = entrypoint.main()\n"
        "finally:\n"
        "    assert 'axiom_encode.cli' not in sys.modules, 'axiom_encode.cli was imported'\n"
        "raise SystemExit(code)\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=cwd,
        env=_env(pythonpath),
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )


def _git_checkout(path: Path) -> str:
    path.mkdir(parents=True)
    git = ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t"]
    subprocess.run([*git, "init", "-q"], cwd=path, check=True)
    (path / "README.md").write_text("x\n", encoding="utf-8")
    subprocess.run([*git, "add", "README.md"], cwd=path, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _cases(tmp_path: Path) -> dict[str, list[str]]:
    repo = tmp_path / "rulespec-us"
    head = _git_checkout(repo)
    corpus = tmp_path / "axiom-corpus"
    corpus.mkdir()
    plan = tmp_path / "plan.json"
    plan.write_text("{}\n", encoding="utf-8")
    missing = tmp_path / "missing"
    cases: dict[str, list[str]] = {
        f"{command} --help": [command, "--help"] for command in ALL_SIGNING_CLI_COMMANDS
    }
    cases.update(
        {
            # Reaches the guard's toolchain binding check in signing_lane.
            "guard-generated runs the guard": [
                "guard-generated",
                "--repo",
                str(repo),
                "--base-ref",
                "HEAD",
                "--corpus-path",
                str(corpus),
            ],
            "guard-generated after a leading --": [
                "--",
                "guard-generated",
                "--repo",
                str(missing),
                "--corpus-path",
                str(corpus),
            ],
            # Reaches the reviewed-ref allowlist check.
            "promote-reviewed-candidate refuses an unlisted ref": [
                "promote-reviewed-candidate",
                "--repo",
                str(repo),
                "--rulespec-path",
                "us/x.yaml",
                "--citation",
                "26 USC 1",
                "--reviewed-rulespec-ref",
                head,
                "--axiom-rules-engine-path",
                str(tmp_path),
                "--corpus-path",
                str(corpus),
            ],
            "signed-import-inventory refuses a symbolic base": [
                "signed-import-inventory",
                "--repo",
                str(repo),
                "--base-ref",
                "HEAD",
                "--rulespec-path",
                "us/x.yaml",
                "--corpus-path",
                str(corpus),
            ],
            "apply-reviewed-repair refuses an unregistered patch": [
                "apply-reviewed-repair",
                "--repo",
                str(repo),
                "--patch-checkout",
                str(missing),
                "--corpus-path",
                str(corpus),
                "--seed-rulespec",
                str(missing),
                "--seed-tests",
                str(missing),
                "--seed-archive",
                str(missing),
                "--axiom-rules-engine-path",
                str(missing),
                "--patch-id",
                "p",
                "--source-bundle-json",
                "{}",
                "--run-id",
                "1",
            ],
            "migrate-retired-source-metadata refuses a malformed plan": [
                "migrate-retired-source-metadata",
                "--plan",
                str(plan),
                "--policy-repo-path",
                str(repo),
                "--corpus-path",
                str(corpus),
                "--dry-run",
            ],
            "guard-generated refuses a bad producer floor": [
                "guard-generated",
                "--repo",
                str(repo),
                "--corpus-path",
                str(corpus),
                "--encoder-producer-floor",
                "zz",
            ],
        }
    )
    return cases


def _last_line(text: str) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def test_signing_commands_run_with_cli_replaced_by_a_raising_stub(
    stub_package: Path, tmp_path: Path
) -> None:
    real = ROOT / "src"
    for name, argv in _cases(tmp_path).items():
        expected = _run_entrypoint(real, argv, tmp_path)
        stubbed = _run_entrypoint(stub_package, argv, tmp_path)
        assert "axiom_encode.cli is a stub" not in stubbed.stderr, name
        assert "axiom_encode.cli was imported" not in expected.stderr, name
        assert stubbed.returncode == expected.returncode, (name, stubbed.stderr)
        assert stubbed.stdout == expected.stdout, name
        assert _last_line(stubbed.stderr) == _last_line(expected.stderr), name
        if name.endswith("--help"):
            assert stubbed.returncode == 0, name
            assert stubbed.stdout.startswith(f"usage: axiom-encode {argv[0]}"), name
        else:
            # Every non-help case is a refusal from inside the signing lane.
            assert stubbed.returncode != 0, (name, stubbed.stdout, stubbed.stderr)


def test_the_stub_package_really_refuses_cli(
    stub_package: Path, tmp_path: Path
) -> None:
    proc = _run_entrypoint(stub_package, ["stats"], tmp_path)
    assert proc.returncode != 0
    assert "axiom_encode.cli is a stub in this test" in proc.stderr


@pytest.mark.parametrize("module", PROTECTED_SIGNING_MODULES)
def test_protected_signing_modules_never_reference_cli(module: str) -> None:
    source = (PACKAGE / module).read_text(encoding="utf-8")
    assert cli_references(source) == [], module


def test_protected_lazy_imports_resolve_without_cli(stub_package: Path) -> None:
    imports = set()
    for module in PROTECTED_SIGNING_MODULES:
        for target, names in _lazy_package_imports(
            (PACKAGE / module).read_text(encoding="utf-8")
        ):
            imports.add((target, names))
    lines = ["import importlib, sys"]
    for target, names in sorted(imports):
        lines.append(f"m = importlib.import_module({target!r})")
        for name in names:
            lines.append(
                f"assert hasattr(m, {name!r}) or importlib.util.find_spec("
                f"{target + '.' + name!r}) is not None, {target + ':' + name!r}"
            )
    lines.append("assert 'axiom_encode.cli' not in sys.modules")
    lines.insert(0, "import importlib.util")
    proc = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        env=_env(stub_package),
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "snippet",
    [
        "from axiom_encode import cli\n",
        "def f():\n    from . import cli as c\n",
        "from .cli import main\n",
        "from axiom_encode.cli import _x\n",
        "import axiom_encode.cli\n",
        "import importlib\nimportlib.import_module('axiom_encode.cli')\n",
        "import sys\nsys.modules['axiom_encode.cli']\n",
    ],
)
def test_cli_reference_scanner_finds_each_form(snippet: str) -> None:
    assert cli_references(snippet)


def test_cli_reference_scanner_ignores_other_modules() -> None:
    assert (
        cli_references(
            "from . import signing_cli\nfrom .signing_cli import x\n"
            "from axiom_encode.encode_queue import cli as queue_cli\n"
        )
        == []
    )


def test_entrypoint_dispatch_set_is_signing_cli_registry() -> None:
    tree = ast.parse(Path(entrypoint.__file__).read_text(encoding="utf-8"))
    literal_sets = [
        {element.value for element in node.elts}
        for node in ast.walk(tree)
        if isinstance(node, ast.Set)
    ]
    assert set(signing_cli.SIGNING_CLI_COMMANDS) in literal_sets
    assert set(signing_cli.SIGNING_CLI_COMMANDS) == set(ALL_SIGNING_CLI_COMMANDS)


def test_signing_cli_registry_is_read_only() -> None:
    with pytest.raises(TypeError):
        signing_cli.SIGNING_CLI_COMMANDS["guard-generated"] = print  # type: ignore[index]


@pytest.mark.parametrize("command", MOVED_COMMANDS)
def test_cli_main_registers_the_parser_the_entrypoint_parses(command: str) -> None:
    from axiom_encode import cli

    function = command.replace("-", "_")
    standalone = argparse.ArgumentParser(prog=f"axiom-encode {command}")
    getattr(signing_cli, f"configure_{function}_parser")(standalone)

    parent = argparse.ArgumentParser(prog="axiom-encode")
    subparsers = parent.add_subparsers(dest="command")
    getattr(signing_cli, f"register_{function}_parser")(subparsers)
    registered = subparsers.choices[command]
    assert registered.format_help() == standalone.format_help()

    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    assert any(
        ast.unparse(call.func) == f"register_{function}_parser" for call in calls
    ), f"cli.main does not register {command} through signing_cli"
    assert not any(
        ast.unparse(call.func).endswith("add_parser")
        and call.args
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == command
        for call in calls
    ), f"cli.main builds its own {command} parser"


def test_entrypoint_imports_cli_only_after_signing_dispatch() -> None:
    tree = ast.parse(Path(entrypoint.__file__).read_text(encoding="utf-8"))
    main = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    statements = main.body
    signing = [
        index
        for index, node in enumerate(statements)
        if isinstance(node, ast.If) and "dispatch_signing_command" in ast.unparse(node)
    ]
    cli_imports = [
        index
        for index, node in enumerate(statements)
        if cli_references(ast.unparse(node))
    ]
    assert len(signing) == 1
    assert cli_imports and min(cli_imports) > signing[0]
    branch = statements[signing[0]]
    assert isinstance(branch.body[-1], ast.If)
    assert isinstance(branch.body[-1].body[-1], ast.Return)
    assert cli_references(ast.unparse(branch)) == []
