import itertools
import json
import math
import os
import shutil
import stat
import string
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

import scripts.provision_verification_supervisor as provisioner
from scripts.provision_verification_supervisor import (
    _argument_parser,
    _load_retired_apply_inventory,
    _signing_trust_roots_payload,
    _stage_runtime_tree,
)


def test_argument_parser_preserves_reviewed_pr_selector() -> None:
    arguments = [
        "--destination",
        "/tmp/runtime",
        "--supervisor",
        "/tmp/supervisor",
        "--site-packages",
        "/tmp/packages",
        "--apply-root",
        "apply-root",
        "--eval-root",
        "eval-root",
        "--corpus-release-root",
        "corpus-root",
        "--git",
        "/tmp/git",
    ]
    assert _argument_parser().parse_args(arguments).reviewed_pr_selector is None
    parsed = _argument_parser().parse_args(
        [*arguments, "--reviewed-pr-selector", "/tmp/selector.json"]
    )
    assert parsed.reviewed_pr_selector == Path("/tmp/selector.json")


def test_provision_replaces_base_runtime_site_packages(tmp_path: Path) -> None:
    git = shutil.which("git")
    if git is None:
        raise AssertionError("Git is required for the provisioner test")
    source_site_packages = (
        Path(sys.base_prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    assert (source_site_packages / "pip").is_dir()
    assert (source_site_packages / "README.txt").is_file()

    trusted_packages = tmp_path / "trusted-packages"
    intended_package = trusted_packages / "intended_package"
    intended_package.mkdir(parents=True)
    (intended_package / "__init__.py").write_text("TRUSTED = True\n")
    supervisor = tmp_path / "supervisor"
    supervisor.write_text("supervisor\n")
    destination = tmp_path / "provisioned"

    subprocess.run(
        [
            sys.executable,
            "scripts/provision_verification_supervisor.py",
            "--destination",
            str(destination),
            "--supervisor",
            str(supervisor),
            "--site-packages",
            str(trusted_packages),
            "--apply-root",
            "apply-root",
            "--eval-root",
            "eval-root",
            "--corpus-release-root",
            "corpus-release-root",
            "--git",
            str(Path(git).resolve()),
        ],
        check=True,
    )

    runtime = destination / "python"
    interpreter = runtime / Path(sys.executable).resolve().relative_to(
        Path(sys.base_prefix).resolve()
    )
    assert (destination / "axiom-encode").read_text().splitlines()[0] == (
        f"#!{interpreter} -I"
    )
    git_wrapper = interpreter.parent / "git"
    assert git_wrapper.read_text().splitlines()[0] == f"#!{interpreter} -I"
    assert not (destination / "git").exists()
    repository = tmp_path / "rulespec-us"
    subprocess.run(
        [str(Path(git).resolve()), "init", "--quiet", str(repository)], check=True
    )
    top_level = subprocess.run(
        [str(git_wrapper), "-C", str(repository), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "HOME": str(runtime),
            "PATH": str(interpreter.parent),
        },
    )
    assert Path(top_level.stdout.strip()) == repository
    assert json.loads((destination / "signing-trust-roots.json").read_text()) == {
        "schema": "axiom-encode/signing-trust-roots/v2",
        "apply_ed25519_public_key": "apply-root",
        "eval_ed25519_public_key": "eval-root",
        "corpus_release_ed25519_public_key": "corpus-release-root",
    }

    provisioned_site_packages = (
        runtime
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    assert sorted(
        path.relative_to(provisioned_site_packages)
        for path in provisioned_site_packages.rglob("*")
    ) == [
        Path("intended_package"),
        Path("intended_package/__init__.py"),
    ]
    assert not any(path.is_symlink() for path in destination.rglob("*"))
    forbidden_patterns = (
        "*.pth",
        "*.egg-link",
        "sitecustomize.py",
        "usercustomize.py",
        "pyvenv.cfg",
        "__editable__*",
    )
    assert not any(
        path.is_file()
        for pattern in forbidden_patterns
        for path in destination.rglob(pattern)
    )


def test_provision_writes_v3_corpus_release_keyring() -> None:
    assert _signing_trust_roots_payload(
        "apply",
        "eval",
        "current",
        ("retired-one", "retired-two"),
    ) == {
        "schema": "axiom-encode/signing-trust-roots/v3",
        "apply_ed25519_public_key": "apply",
        "eval_ed25519_public_key": "eval",
        "corpus_release_ed25519_public_keys": [
            "current",
            "retired-one",
            "retired-two",
        ],
    }


def _owner_frozen_inventory() -> dict[str, object]:
    return {
        "schema": "axiom-encode/retired-apply-inventory/v1",
        "repositories": [
            {
                "repository": "TheAxiomFoundation/rulespec-us",
                "cutoff_commit": "a" * 40,
                "artifacts": [
                    {
                        "path": ".axiom/encoding-manifests/frozen.json",
                        "sha256": "b" * 64,
                        "covered_files": [
                            {"path": "statute/frozen.yaml", "sha256": "c" * 64}
                        ],
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize("corpus_retired", [(), ("old-corpus",)])
def test_provision_writes_v4_only_with_paired_retired_apply_trust(
    corpus_retired: tuple[str, ...],
) -> None:
    inventory = _owner_frozen_inventory()
    payload = _signing_trust_roots_payload(
        "apply",
        "eval",
        "corpus",
        corpus_retired,
        ("synthetic-retired",),
        inventory,
    )
    assert payload["schema"] == "axiom-encode/signing-trust-roots/v4"
    assert payload["apply_ed25519_public_key"] == "apply"
    assert payload["retired_apply_ed25519_public_keys"] == ["synthetic-retired"]
    assert payload["retired_apply_inventory"] == inventory
    if corpus_retired:
        assert payload["corpus_release_ed25519_public_keys"] == ["corpus", "old-corpus"]
    else:
        assert payload["corpus_release_ed25519_public_key"] == "corpus"


@pytest.mark.parametrize(
    "roots,inventory", [((), _owner_frozen_inventory()), (("old",), None)]
)
def test_provision_rejects_unpaired_retired_apply_trust(roots, inventory) -> None:
    with pytest.raises(SystemExit, match="supplied together"):
        _signing_trust_roots_payload("apply", "eval", "corpus", (), roots, inventory)


@given(
    st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=1),
    st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=1),
    st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=1),
    st.lists(
        st.text(
            alphabet=st.characters(min_codepoint=32, max_codepoint=126), min_size=1
        ),
        max_size=3,
    ),
)
def test_provision_without_retired_apply_preserves_exact_legacy_json(
    apply, evaluation, corpus, retired_corpus
) -> None:
    baseline = {
        "schema": "axiom-encode/signing-trust-roots/v2",
        "apply_ed25519_public_key": apply,
        "eval_ed25519_public_key": evaluation,
        "corpus_release_ed25519_public_key": corpus,
    }
    if retired_corpus:
        baseline["schema"] = "axiom-encode/signing-trust-roots/v3"
        baseline.pop("corpus_release_ed25519_public_key")
        baseline["corpus_release_ed25519_public_keys"] = [corpus, *retired_corpus]
    actual = _signing_trust_roots_payload(
        apply, evaluation, corpus, tuple(retired_corpus)
    )
    assert (
        json.dumps(actual, sort_keys=True) + "\n"
        == json.dumps(baseline, sort_keys=True) + "\n"
    )


@pytest.mark.parametrize("mutation", ["unowned", "writable", "symlink"])
def test_inventory_loader_refuses_unprotected_owner_source(
    tmp_path: Path, monkeypatch, mutation: str
) -> None:
    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps(_owner_frozen_inventory()))
    original_lstat = Path.lstat

    def lstat(path):
        metadata = original_lstat(path)
        mode = stat.S_IFREG | 0o644 if path == inventory else stat.S_IFDIR | 0o755
        uid = 0
        if path == inventory:
            if mutation == "unowned":
                uid = os.getuid() or 12345
            elif mutation == "writable":
                mode |= 0o020
            else:
                mode = stat.S_IFLNK | 0o777
        return SimpleNamespace(st_mode=mode, st_uid=uid, st_size=metadata.st_size)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(SystemExit, match="root-owned"):
        _load_retired_apply_inventory(inventory)


def test_inventory_loader_reads_only_valid_owner_frozen_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    inventory = tmp_path / "inventory.json"
    expected = _owner_frozen_inventory()
    inventory.write_text(json.dumps(expected))
    monkeypatch.setattr(
        Path,
        "lstat",
        lambda path: SimpleNamespace(
            st_uid=0,
            st_mode=(stat.S_IFREG | 0o644)
            if path == inventory
            else (stat.S_IFDIR | 0o755),
        ),
    )
    assert _load_retired_apply_inventory(inventory) == expected
    inventory.write_text(
        '{"schema":"axiom-encode/retired-apply-inventory/v1","schema":"duplicate","repositories":[]}'
    )
    with pytest.raises(SystemExit, match="duplicate JSON key"):
        _load_retired_apply_inventory(inventory)


def _fake_source_prefix(root: Path, interpreter: str = "bin/python3") -> Path:
    """A synthetic CPython prefix whose interpreter bytes are never executed."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    source = root / "source"
    (source / "lib" / version / "site-packages").mkdir(parents=True)
    (source / "lib" / version / "os.py").write_text("\n")
    (source / interpreter).parent.mkdir(parents=True, exist_ok=True)
    (source / interpreter).write_text("fake interpreter\n")
    return source


def _plant(root: Path, relative: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n")


def _listed(path: Path) -> bool:
    """Whether ``path`` exists under exactly its own spelling.

    A case-insensitive file system answers ``exists()`` for any spelling, so
    read the parent's listing instead.
    """
    return path.parent.is_dir() and path.name in os.listdir(path.parent)


def test_stage_runtime_tree_purges_startup_carriers_in_any_case(
    tmp_path: Path,
) -> None:
    """A wildcard glob is case-sensitive by default on POSIX, while the default
    macOS file system is not: path configuration opens bin/python3.13._pth
    and finds bin/PYTHON3.13._PTH. Every carrier goes whatever its case."""
    source = _fake_source_prefix(tmp_path)
    for relative in ("bin/PYTHON3.13._PTH", "bin/PyBuildDir.TXT", "PyVenv.CFG"):
        _plant(source, relative)
    staged = tmp_path / "staged"
    for relative in (
        "EVIL.PTH",
        "X.EGG-LINK",
        "__EDITABLE___x_finder.py",
        "SITECUSTOMIZE/__init__.py",
        "SiteCustomize.cpython-313-darwin.so",
        "UserCustomize.PYC",
        "sitecustomize_helper.py",
        "pkg/data.pth.txt",
    ):
        _plant(staged, relative)
    runtime = tmp_path / "dest" / "python"
    runtime.parent.mkdir()

    _stage_runtime_tree(source, runtime, staged)

    site = (
        runtime
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    survivors = [
        str(path.relative_to(runtime))
        for path in (
            runtime / "bin/PYTHON3.13._PTH",
            runtime / "bin/PyBuildDir.TXT",
            runtime / "PyVenv.CFG",
            site / "EVIL.PTH",
            site / "X.EGG-LINK",
            site / "__EDITABLE___x_finder.py",
            site / "SITECUSTOMIZE",
            site / "SiteCustomize.cpython-313-darwin.so",
            site / "UserCustomize.PYC",
        )
        if _listed(path)
    ]
    assert survivors == []
    assert (site / "sitecustomize_helper.py").is_file()
    assert (site / "pkg" / "data.pth.txt").is_file()


def test_stage_runtime_tree_purges_stdlib_zip_slot_in_any_form(
    tmp_path: Path,
) -> None:
    """sys.path lists <prefix>/lib/python3XY[t].zip first even when absent, and
    the path finder imports from a directory of that name as readily as
    zipimport does from a file. Only the library directories hold that slot;
    the same name elsewhere is a dependency's data file and stays."""
    source = _fake_source_prefix(tmp_path)
    _plant(source, "lib/python313.zip/encodings/__init__.py")
    _plant(source, "lib64/PYTHON313T.ZIP")
    staged = tmp_path / "staged"
    _plant(staged, "pkg/python313.zip")
    runtime = tmp_path / "dest" / "python"
    runtime.parent.mkdir()

    _stage_runtime_tree(source, runtime, staged)

    assert not _listed(runtime / "lib" / "python313.zip")
    assert not _listed(runtime / "lib64" / "PYTHON313T.ZIP")
    site = (
        runtime
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    assert (site / "pkg" / "python313.zip").is_file()


@pytest.mark.parametrize(
    ("root_marker", "library_marker"),
    [
        ("MODULES/SETUP.LOCAL", "lib/Modules/Setup.local"),
        # U+017F LATIN SMALL LETTER LONG S folds with s; the default macOS
        # file system resolves Modules/Setup.local to this entry.
        ("Module\u017f/Setup.local", "lib/Module\u017f/Setup.local"),
    ],
    ids=["upper-case", "long-s"],
)
def test_stage_runtime_tree_purges_path_configuration_markers(
    tmp_path: Path, root_marker: str, library_marker: str
) -> None:
    """macOS builds such as the uv / python-build-standalone 3.13.13 build
    take the prefix root as the interpreter's directory and read
    Modules/Setup.local there as a build tree; that project's 3.14.0 build
    starts its prefix search in lib/, where lib/lib moves sys.prefix. The
    real Setup.local under config-*/ stays."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    source = _fake_source_prefix(tmp_path)
    for relative in (
        root_marker,
        library_marker,
        "lib/LIB/python313.zip",
        f"lib64/lib/{version}/os.py",
        f"lib/{version}/config-{version[6:]}-darwin/Setup.local",
    ):
        _plant(source, relative)
    staged = tmp_path / "staged"
    staged.mkdir()
    runtime = tmp_path / "dest" / "python"
    runtime.parent.mkdir()

    _stage_runtime_tree(source, runtime, staged)

    survivors = [
        str(path.relative_to(runtime))
        for path in (
            runtime / Path(root_marker).parts[0],
            runtime / "lib" / Path(library_marker).parts[1],
            runtime / "lib" / "LIB",
            runtime / "lib64" / "lib",
        )
        if _listed(path)
    ]
    assert survivors == []
    assert (
        runtime / "lib" / version / f"config-{version[6:]}-darwin" / "Setup.local"
    ).is_file()
    assert (runtime / "lib" / version / "os.py").is_file()


# Each ASCII letter's orbit under Unicode simple case folding, as Go's
# unicode.SimpleFold gives it to the supervisor: both cases, plus U+017F LATIN
# SMALL LETTER LONG S for s and U+212A KELVIN SIGN for k.
_SIMPLE_FOLD_ORBITS = {
    letter: letter + letter.upper() for letter in string.ascii_lowercase
}
_SIMPLE_FOLD_ORBITS["k"] += "\u212a"
_SIMPLE_FOLD_ORBITS["s"] += "\u017f"


def _simple_fold_spellings(name: str) -> list[str]:
    """Spellings of ``name`` whose letters take any member of their orbit.

    The whole product when that holds at most 5000 spellings, otherwise every
    spelling that changes one letter, as in the supervisor's Go test.
    """
    orbits = [_SIMPLE_FOLD_ORBITS.get(char, char) for char in name]
    if math.prod(len(orbit) for orbit in orbits) > 5000:
        return [
            name[:index] + member + name[index + 1 :]
            for index, orbit in enumerate(orbits)
            for member in orbit
        ]
    return ["".join(chars) for chars in itertools.product(*orbits)]


def test_simple_fold_orbits_hold_every_character_that_folds_to_a_letter() -> None:
    """str.casefold() maps the characters in each orbit, and no others, to its
    letter, so the table and the provisioner's casefold() comparisons agree.
    The supervisor's Go test TestSimpleFoldOrbitsOfASCIILetters checks the
    same table against unicode.SimpleFold."""
    folded: dict[str, set[str]] = {}
    for code_point in range(sys.maxunicode + 1):
        character = chr(code_point)
        letter = character.casefold()
        if letter in _SIMPLE_FOLD_ORBITS:
            folded.setdefault(letter, set()).add(character)
    assert folded == {
        letter: set(orbit) for letter, orbit in _SIMPLE_FOLD_ORBITS.items()
    }
    assert len(_simple_fold_spellings("modules")) == 192


def _purge_each_spelling(
    parent: Path, names: list[str], purge, *, as_file: bool
) -> tuple[list[str], int]:
    """Plant each simple-fold spelling of ``names`` alone in ``parent``, run
    ``purge``, and return the spellings it left and the number tried.

    A case-insensitive file system keeps one spelling per directory, so each
    goes in alone, and the check reads the listing for new entries, since a
    lookup there succeeds for any spelling.
    """
    parent.mkdir(parents=True, exist_ok=True)
    baseline = set(os.listdir(parent))
    survivors: list[str] = []
    total = 0
    for name in names:
        for spelling in _simple_fold_spellings(name):
            planted = parent / spelling
            if as_file:
                planted.write_text("\n")
            else:
                planted.mkdir()
            total += 1
            purge()
            for left in sorted(set(os.listdir(parent)) - baseline):
                survivors.append(ascii(f"{parent.name}/{left}"))
                _remove_entry_for_test(parent / left)
    return survivors, total


def _remove_entry_for_test(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def test_purges_cover_every_simple_fold_spelling(tmp_path: Path) -> None:
    """The supervisor refuses these names in every spelling that simple
    folding groups with them, and the default macOS file system resolves
    such a spelling when path configuration opens the name. Each purge
    removes every such spelling: Modules in the prefix root, a library
    directory or beside the interpreter; lib and lib64 inside a library
    directory; the stdlib zip slot; and every startup carrier."""
    runtime = tmp_path / "runtime"
    _plant(runtime, "bin/python3")
    interpreter = runtime / "bin" / "python3"
    library_names = ["modules", "lib", "lib64"]

    def markers() -> None:
        provisioner._purge_path_configuration_markers(runtime)

    results = [
        _purge_each_spelling(runtime, ["modules"], markers, as_file=False),
        _purge_each_spelling(runtime / "lib", library_names, markers, as_file=False),
        _purge_each_spelling(runtime / "lib64", library_names, markers, as_file=False),
        _purge_each_spelling(
            runtime / "bin",
            ["modules"],
            lambda: provisioner._purge_interpreter_directory(runtime, interpreter),
            as_file=True,
        ),
    ]
    for library in ("lib", "lib64"):
        results.append(
            _purge_each_spelling(
                runtime / library,
                ["python313.zip"],
                lambda: provisioner._purge_stdlib_zip_slots(runtime),
                as_file=True,
            )
        )
    carriers = tmp_path / "carriers" / "site-packages"
    for stem, literal, tail in (
        ("", "pyvenv.cfg", ""),
        ("", "pybuilddir.txt", ""),
        ("", "sitecustomize", ""),
        ("", "usercustomize", ""),
        ("x", ".pth", ""),
        ("x", "._pth", ""),
        ("x", ".egg-link", ""),
        ("", "__editable__", "x"),
        ("", "sitecustomize.", "py"),
        ("", "usercustomize.", "so"),
    ):
        names = [stem + spelling + tail for spelling in _simple_fold_spellings(literal)]
        survivors, total = [], 0
        carriers.mkdir(parents=True, exist_ok=True)
        for name in names:
            (carriers / name).write_text("\n")
            total += 1
            provisioner._purge_startup_carriers(carriers.parent)
            for left in sorted(os.listdir(carriers)):
                survivors.append(ascii(left))
                (carriers / left).unlink()
        results.append((survivors, total))

    survivors = [left for found, _ in results for left in found]
    total = sum(count for _, count in results)
    assert survivors == [], f"{len(survivors)} of {total} spellings survived"
    assert sorted(os.listdir(runtime / "bin")) == ["python3"]


def _provision_from_fake_source(
    tmp_path: Path, monkeypatch, source: Path, interpreter: Path
) -> Path:
    staged = tmp_path / "staged"
    staged.mkdir()
    supervisor = tmp_path / "supervisor"
    supervisor.write_text("synthetic supervisor; never executed\n")
    monkeypatch.setattr(sys, "base_prefix", str(source))
    monkeypatch.setattr(sys, "executable", str(interpreter))
    # The fake interpreter is never executed.
    monkeypatch.setattr(provisioner, "_assert_self_contained", lambda *args: None)
    destination = tmp_path / "provisioned"
    provisioner.provision(
        destination,
        supervisor,
        staged,
        "test-apply",
        "test-eval",
        "test-corpus",
        Path("/usr/bin/git"),
        patchelf="unused-for-non-ELF-test-files",
    )
    return destination / "python"


def test_provision_keeps_only_regular_files_beside_interpreter(
    tmp_path: Path, monkeypatch
) -> None:
    """Path configuration searches for the stdlib from the interpreter's own
    directory, so bin/lib moves sys.prefix to bin/ and bin/Modules/Setup.local
    marks a build tree, under -I -S as well."""
    source = _fake_source_prefix(tmp_path)
    for relative in (
        "bin/Modules/Setup.local",
        f"bin/lib/python{sys.version_info.major}.{sys.version_info.minor}/os.py",
        "bin/keep-tool",
    ):
        _plant(source, relative)

    runtime = _provision_from_fake_source(
        tmp_path, monkeypatch, source, source / "bin" / "python3"
    )

    entries = sorted((runtime / "bin").iterdir())
    assert [entry.name for entry in entries] == ["git", "keep-tool", "python3"]
    assert all(entry.is_file() and not entry.is_symlink() for entry in entries)


def test_provision_removes_modules_file_beside_interpreter(
    tmp_path: Path, monkeypatch
) -> None:
    """A regular file named Modules beside the interpreter holds no
    Setup.local, but the supervisor refuses the name in any form, so the
    provisioner removes it in any case."""
    source = _fake_source_prefix(tmp_path)
    _plant(source, "bin/MODULES")

    runtime = _provision_from_fake_source(
        tmp_path, monkeypatch, source, source / "bin" / "python3"
    )

    assert sorted(entry.name for entry in (runtime / "bin").iterdir()) == [
        "git",
        "python3",
    ]


def test_provision_refuses_interpreter_at_prefix_root(
    tmp_path: Path, monkeypatch
) -> None:
    """An interpreter at the prefix root has lib/ beside it: refuse the layout
    rather than purge the runtime's own directories."""
    source = _fake_source_prefix(tmp_path, interpreter="python3")
    with pytest.raises(SystemExit, match="prefix root"):
        _provision_from_fake_source(tmp_path, monkeypatch, source, source / "python3")
