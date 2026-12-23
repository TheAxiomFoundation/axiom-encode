"""Conservative incremental waiver selection and validation read dependencies."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from axiom_encode.harness.validator_pipeline import _resolve_rulespec_import_file_static
from axiom_encode.validation_waiver_scope import (
    select_validation_waiver_scope,
    validation_waiver_read_set,
)
from tests.process_limits import HANG_TIMEOUT_SECONDS


def _module(root: Path, relative: str, *, imports: tuple[str, ...] = ()) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "format: rulespec/v1\n"
    if imports:
        content += "imports:\n" + "".join(f"  - {target}\n" for target in imports)
    path.write_text(content + "rules: []\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("candidate_index", [0, 1], ids=["direct", "relative"])
def test_unprefixed_import_resolver_preserves_unsafe_candidate_behavior(
    tmp_path: Path, candidate_index: int
):
    root = tmp_path / "rulespec-us"
    module = _module(root, "us-ca/statutes/section/main.yaml")
    content_root = root / "us-ca"
    candidate_root = content_root if candidate_index == 0 else module.parent
    invalid = candidate_root / "statutes/target.yaml"
    invalid.mkdir(parents=True)

    def resolve():
        return _resolve_rulespec_import_file_static(
            "statutes/target#value",
            rules_file=module,
            policy_repo_path=content_root,
        )

    if candidate_index == 0:
        with pytest.raises(ValueError, match="regular file"):
            resolve()
    else:
        assert resolve() is None


@pytest.mark.parametrize(
    "changed",
    [
        "known-validation-gaps.yaml",
        ".axiom/toolchain.toml",
        ".axiom/corpus.lock",
        ".axiom/dependencies/rulespec-us/README.md",
        ".axiom/README.md",
        ".github/workflows/validate.yml",
        ".github/workflows/README.md",
        "corpus.lock",
        "corpus-lock.json",
        "programs/us/snap/program.yaml",
        "programs/us/snap/README.md",
        "us/programs/snap/program.yaml",
        "unknown.yaml",
        "us/statutes/module.yml",
        "us/statutes/module.source.json",
        "us-ca/README.md",
        "us/README.md",
        "us-ca/policies/notes.md",
        "us-ca/statutes/section/guide.md",
        "tools/README.md",
        "uk/statutes/new.yaml",
        "uk/statutes/new.test.yaml",
        "uk/README.md",
        "scripts/validate.py",
    ],
)
@pytest.mark.parametrize("present", [True, False], ids=["present", "absent"])
def test_unclassified_or_shared_change_falls_back_to_all_waivers(
    tmp_path: Path, changed: str, present: bool
):
    root = tmp_path / "rulespec-us"
    paths = ("us-ca/statutes/one.yaml", "us-ny/statutes/two.yaml")
    for path in paths:
        _module(root, path)
    if present:
        # An absent path falls back for a second reason (no identity). The
        # classification must refuse the path when the file is really there.
        (root / changed).parent.mkdir(parents=True, exist_ok=True)
        (root / changed).write_text("# Changed\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        paths,
        root=root,
        changed_paths={changed},
    )

    assert selection.scope == "full"
    assert selection.paths == paths
    assert selection.fallback_reason
    assert changed in selection.fallback_reason
    assert set(selection.reasons) == set(paths)
    assert all(selection.reasons.values())


def test_empty_change_set_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    paths = ("us-ca/statutes/one.yaml", "us-ny/statutes/two.yaml")
    for path in paths:
        _module(root, path)

    selection = select_validation_waiver_scope(paths, root=root, changed_paths=set())

    # No changed path is not evidence that nothing changed.
    assert selection.scope == "full"
    assert selection.paths == paths
    assert selection.fallback_reason == "no changed path was given"
    assert set(selection.reasons) == set(paths)


@pytest.mark.parametrize("changed", [{"README.md"}, {"docs/guide.md"}])
def test_inert_docs_changes_select_nothing(tmp_path: Path, changed: set[str]):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/one.yaml"
    _module(root, path)
    for relative in changed:
        document = root / relative
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text("# Documentation\n", encoding="utf-8")

    selection = select_validation_waiver_scope([path], root=root, changed_paths=changed)

    assert selection.scope == "incremental"
    assert selection.paths == ()
    assert selection.reasons == {}
    assert selection.fallback_reason is None


@pytest.mark.parametrize("input_name", ["corpus", "engine"])
@pytest.mark.parametrize("input_present", [True, False])
def test_documentation_under_configured_execution_directory_falls_back(
    tmp_path: Path, input_name: str, input_present: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    shared_directory = root / "docs" / input_name
    changed = f"docs/{input_name}/guide.md"
    if input_present:
        shared_directory.mkdir(parents=True)
        (root / changed).write_text("# Execution input\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(shared_directory,),
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert selection.fallback_reason == f"configured execution input changed: {changed}"


@pytest.mark.parametrize("composer_present", [True, False])
def test_markdown_composer_change_falls_back_even_after_deletion(
    tmp_path: Path, composer_present: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "docs/compose.md"
    composer = root / changed
    if composer_present:
        composer.parent.mkdir()
        composer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        composer.chmod(0o700)

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(composer,),
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert selection.fallback_reason == f"configured execution input changed: {changed}"


def test_external_execution_input_alias_resolving_inside_checkout_falls_back(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "docs/compose.md"
    composer = root / changed
    composer.parent.mkdir()
    composer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    composer.chmod(0o700)
    alias = tmp_path / "external-composer"
    alias.symlink_to(composer)

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(alias,),
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == f"configured execution input changed: {changed}"


def test_disjoint_and_absent_execution_inputs_preserve_inert_document_selection(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    document = root / "docs/guide.md"
    document.parent.mkdir()
    document.write_text("# Documentation\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={"docs/guide.md"},
        shared_execution_inputs=(
            tmp_path / "corpus",
            tmp_path / "engine",
            tmp_path / "compose.md",
            None,
            Mock(),
        ),
    )

    assert selection.scope == "incremental"
    assert selection.paths == ()
    assert selection.fallback_reason is None


def test_literal_tilde_composer_path_retains_composer_resolution_semantics(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "docs/~/compose.md"
    composer = root / changed
    composer.parent.mkdir(parents=True)
    composer.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    composer.chmod(0o700)
    monkeypatch.chdir(root / "docs")

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(Path("~/compose.md"),),
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == f"configured execution input changed: {changed}"


def test_markdown_hardlink_to_external_execution_input_falls_back(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    external = tmp_path / "compose"
    external.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    external.chmod(0o700)
    changed = "docs/guide.md"
    documentation = root / changed
    documentation.parent.mkdir()
    os.link(external, documentation)

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(external,),
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert (
        selection.fallback_reason == f"changed path has multiple hard links: {changed}"
    )


def test_changed_module_selects_its_jurisdiction_but_not_sibling(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    changed = "us-ca/statutes/changed.yaml"
    peer = "us-ca/regulations/peer.yaml"
    sibling = "us-ny/statutes/sibling.yaml"
    for path in (changed, peer, sibling):
        _module(root, path)

    selection = select_validation_waiver_scope(
        [sibling, peer, changed], root=root, changed_paths={changed}
    )

    assert selection.scope == "incremental"
    assert set(selection.paths) == {changed, peer}
    assert changed in "; ".join(selection.reasons[changed])
    assert changed in "; ".join(selection.reasons[peer])
    assert set(selection.reasons) == set(selection.paths)


@pytest.mark.parametrize("present", [True, False])
def test_companion_presence_selects_its_module_and_deletion_falls_back(
    tmp_path: Path, present: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/one.yaml"
    peer = "us-ca/statutes/two.yaml"
    _module(root, path)
    _module(root, peer)
    companion = "us-ca/statutes/one.test.yaml"
    (root / companion).write_text("cases: []\n", encoding="utf-8")
    if not present:
        (root / companion).unlink()

    assert companion in validation_waiver_read_set(path, root=root)
    selection = select_validation_waiver_scope(
        [path, peer], root=root, changed_paths={companion}
    )

    if present:
        assert selection.scope == "incremental"
        assert selection.paths == (path,)
        assert companion in "; ".join(selection.reasons[path])
    else:
        assert selection.scope == "full"
        assert selection.paths == (path, peer)
        assert companion in selection.fallback_reason
        assert set(selection.reasons) == {path, peer}


@pytest.mark.parametrize(
    "reference_location",
    ["output", "input", "relation", "nested_table"],
)
@pytest.mark.parametrize("target_present", [True, False])
def test_companion_references_include_unimported_module_candidates(
    tmp_path: Path, reference_location: str, target_present: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    peer = "us-ca/statutes/peer.yaml"
    referenced = "us-ny/statutes/referenced.yaml"
    for candidate in (path, peer, referenced):
        _module(root, candidate)
    if not target_present:
        (root / referenced).unlink()
    target = "us-ny:statutes/referenced"
    references = {
        "output": f"  output:\n    {target}#amount: 1\n",
        "input": f"  input:\n    {target}#input.amount: 1\n",
        "relation": f"  input:\n    {target}#relation.members: []\n",
        "nested_table": (
            f"  tables:\n    Household:\n      - {target}#input.amount: 1\n"
        ),
    }
    companion = root / path.removesuffix(".yaml")
    companion.with_suffix(".test.yaml").write_text(
        "- name: reference\n  period: 2026-01\n" + references[reference_location],
        encoding="utf-8",
    )

    read_set = validation_waiver_read_set(path, root=root)
    assert referenced in read_set
    selection = select_validation_waiver_scope(
        [path, peer], root=root, changed_paths={referenced}
    )

    if target_present:
        assert selection.scope == "incremental"
        assert selection.paths == (path,)
        assert selection.reasons[path] == [
            f"validation reads changed path: {referenced}"
        ]
    else:
        assert selection.scope == "full"
        assert selection.paths == tuple(sorted((path, peer)))
        assert referenced in selection.fallback_reason
        assert set(selection.reasons) == {path, peer}


@pytest.mark.parametrize("companion_present", [True, False])
def test_orphan_companion_change_falls_back(tmp_path: Path, companion_present: bool):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "us-ny/statutes/orphan.test.yaml"
    if companion_present:
        companion = root / changed
        companion.parent.mkdir(parents=True)
        companion.write_text("cases: []\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


def test_companion_next_to_non_rulespec_sidecar_falls_back(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    _module(root, "us-ny/statutes/sidecar.yaml").write_text(
        "source: us/statute/example\n", encoding="utf-8"
    )
    changed = "us-ny/statutes/sidecar.test.yaml"
    (root / changed).write_text("cases: []\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


def test_deleted_waived_module_falls_back_to_all_waivers(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/deleted.yaml"
    sibling = "us-ny/statutes/sibling.yaml"
    _module(root, path).unlink()
    _module(root, sibling)

    selection = select_validation_waiver_scope(
        [path, sibling], root=root, changed_paths={path}
    )

    assert selection.scope == "full"
    assert selection.paths == (path, sibling)
    assert path in selection.fallback_reason
    assert set(selection.reasons) == {path, sibling}


def test_transitive_imports_are_resolved_across_jurisdictions(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    importer = "us-ca/statutes/importer.yaml"
    outer = "us-ny/statutes/outer.yaml"
    terminal = "us-nj/statutes/terminal.yaml"
    unrelated = "us-tx/statutes/unrelated.yaml"
    _module(root, importer, imports=("us-ny:statutes/outer#outer",))
    _module(root, outer, imports=("us-nj:statutes/terminal#terminal",))
    _module(root, terminal)
    _module(root, unrelated)

    read_set = validation_waiver_read_set(importer, root=root)
    assert {importer, outer, terminal} <= read_set
    selection = select_validation_waiver_scope(
        [importer, unrelated], root=root, changed_paths={terminal}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (importer,)
    assert terminal in "; ".join(selection.reasons[importer])


def test_an_imported_modules_companion_is_not_read_by_the_importer(tmp_path: Path):
    # Validating a module runs its own companion only. Measured on a real
    # checkout with the real engine: the audit opens no other module's
    # `.test.yaml`, and seven kinds of change to an imported module's
    # companion (comment, expected output, input value, new reference,
    # invalid YAML, deletion, empty file) left the importer's fingerprint
    # unchanged while breaking the imported module changed it.
    root = tmp_path / "rulespec-us"
    importer = "us-ca/statutes/importer.yaml"
    imported = "us-ny/statutes/imported.yaml"
    _module(root, importer, imports=("us-ny:statutes/imported#value",))
    _module(root, imported)
    imported_companion = "us-ny/statutes/imported.test.yaml"
    (root / imported_companion).write_text(
        "- name: own\n  period: 2026-01\n  output:\n"
        "    us-ny:statutes/imported#value: 1\n",
        encoding="utf-8",
    )
    (root / "us-ca/statutes/importer.test.yaml").write_text(
        "cases: []\n", encoding="utf-8"
    )

    read_set = validation_waiver_read_set(importer, root=root)
    assert imported in read_set
    assert imported_companion not in read_set
    selection = select_validation_waiver_scope(
        [importer, imported], root=root, changed_paths={imported_companion}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (imported,)
    assert selection.reasons[imported] == [f"companion changed: {imported_companion}"]


@pytest.mark.parametrize("terminal_present", [True, False])
def test_transitive_unprefixed_import_uses_imported_module_jurisdiction(
    tmp_path: Path, terminal_present: bool
):
    root = tmp_path / "rulespec-us"
    importer = "us-ca/statutes/importer.yaml"
    outer = "us-ny/statutes/outer.yaml"
    terminal = "us-ny/statutes/terminal.yaml"
    caller_shadow = "us-ca/statutes/terminal.yaml"
    _module(root, importer, imports=("us-ny:statutes/outer#outer",))
    _module(root, outer, imports=("statutes/terminal#terminal",))
    # Some static checks retain the caller context, while engine recursion
    # uses the imported module's own jurisdiction. Cover both candidates.
    _module(root, caller_shadow)
    if terminal_present:
        _module(root, terminal)

    read_set = validation_waiver_read_set(importer, root=root)
    assert {outer, terminal, caller_shadow} <= read_set
    selection = select_validation_waiver_scope(
        [importer], root=root, changed_paths={terminal}
    )

    if terminal_present:
        assert selection.scope == "incremental"
        assert selection.paths == (importer,)
        assert terminal in "; ".join(selection.reasons[importer])
    else:
        assert selection.scope == "full"
        assert selection.paths == (importer,)
        assert terminal in selection.fallback_reason
        assert set(selection.reasons) == {importer}


@pytest.mark.parametrize("reference_kind", ["proof", "source_relation"])
def test_non_import_validation_targets_are_in_read_set(
    tmp_path: Path, reference_kind: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    target = "us-ny/statutes/target.yaml"
    module = _module(root, path)
    _module(root, target)
    reference = "us-ny:statutes/target#value"
    if reference_kind == "proof":
        content = (
            "format: rulespec/v1\n"
            "rules:\n"
            "  - name: amount\n"
            "    kind: parameter\n"
            "    dtype: Money\n"
            "    metadata:\n"
            "      proof:\n"
            "        atoms:\n"
            "          - path: versions[0].formula\n"
            "            kind: import\n"
            "            import:\n"
            f"              target: {reference}\n"
            "              output: value\n"
            "              hash: sha256:abc\n"
            "    versions:\n"
            "      - effective_from: '2026-01-01'\n"
            "        formula: value\n"
        )
    else:
        content = (
            "format: rulespec/v1\n"
            "rules:\n"
            "  - name: restated_value\n"
            "    kind: source_relation\n"
            "    source_relation:\n"
            "      type: restates\n"
            f"      target: {reference}\n"
        )
    module.write_text(content, encoding="utf-8")

    assert target in validation_waiver_read_set(path, root=root)
    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={target}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (path,)


@pytest.mark.parametrize("rename", [False, True])
def test_missing_import_target_remains_in_head_read_set(tmp_path: Path, rename: bool):
    root = tmp_path / "rulespec-us"
    importer = "us-ca/statutes/importer.yaml"
    deleted = "us-ny/statutes/deleted.yaml"
    _module(root, importer, imports=("us-ny:statutes/deleted#value",))
    changed = {deleted}
    if rename:
        renamed = "us-ny/statutes/renamed.yaml"
        _module(root, renamed)
        changed.add(renamed)

    assert deleted in validation_waiver_read_set(importer, root=root)
    selection = select_validation_waiver_scope(
        [importer], root=root, changed_paths=changed
    )

    assert selection.scope == "full"
    assert selection.paths == (importer,)
    assert deleted in selection.fallback_reason
    assert set(selection.reasons) == {importer}


def test_upstream_placement_reads_include_unimported_ancestor_and_local_module(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    federal = "us/policies/federal.yaml"
    local = "us-ca/regulations/local.yaml"
    sibling = "us-ny/statutes/sibling.yaml"
    for relative in (path, federal, local, sibling):
        _module(root, relative)

    read_set = validation_waiver_read_set(path, root=root)

    assert {path, federal, local} <= read_set
    assert sibling not in read_set
    for changed in (federal, local):
        selection = select_validation_waiver_scope(
            [path], root=root, changed_paths={changed}
        )
        assert selection.scope == "incremental"
        assert selection.paths == (path,)


def test_deleted_unimported_ancestor_falls_back_to_all_waivers(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "us/policies/deleted.yaml"
    _module(root, changed).unlink()

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason
    assert set(selection.reasons) == {path}


@pytest.mark.parametrize("changed", ["docs/guide.md", "us-ca/statutes/alias.yaml"])
def test_symlinked_changed_path_is_not_proven_inert_or_a_module(
    tmp_path: Path, changed: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    target = _module(root, path)
    alias = root / changed
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to(target)

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert selection.fallback_reason


def test_directory_with_module_suffix_falls_back(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "us-ca/statutes/directory.yaml"
    (root / changed).mkdir()

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert selection.fallback_reason


@pytest.mark.parametrize(
    "content",
    [
        "source: us/statute/example\n",
        "format: rulespec/v1\nrules: [\n",
        "format: rulespec/v1\nformat: rulespec/v1\nrules: []\n",
    ],
)
def test_changed_atomic_path_with_unclassifiable_content_falls_back(
    tmp_path: Path, content: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "us-ny/statutes/sidecar.yaml"
    _module(root, changed).write_text(content, encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


@pytest.mark.parametrize(
    "import_block",
    [
        "imports:\n  - statutes/terminal.yaml#value\n",
        "imports:\n  - data/terminal#value\n",
        "imports:\n  - target: us-ny:statutes/terminal#value\n    symbols: [value]\n",
    ],
)
def test_unclassifiable_imports_select_the_waiver_instead_of_omitting_dependencies(
    tmp_path: Path, import_block: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path).write_text(
        f"format: rulespec/v1\n{import_block}rules: []\n", encoding="utf-8"
    )
    established = "us-tx/statutes/established.yaml"
    _module(root, established)
    changed = "us-ny/statutes/terminal.yaml"
    _module(root, changed)

    selection = select_validation_waiver_scope(
        [path, established], root=root, changed_paths={changed}
    )

    # The waiver whose read set cannot be established is audited. A waiver
    # with an established read set that the change cannot reach is not.
    assert selection.scope == "incremental"
    assert selection.paths == (path,)
    assert selection.fallback_reason is None
    assert selection.reasons[path][0].startswith(
        "validation read set could not be established: "
    )


@pytest.mark.parametrize("changed", ["README.md", "docs/guide.md"])
def test_docs_edit_selects_a_waiver_whose_imports_cannot_be_classified(
    tmp_path: Path, changed: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path, imports=("data/terminal#value",))
    established = "us-ca/statutes/established.yaml"
    _module(root, established)
    document = root / changed
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text("# Documentation\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path, established], root=root, changed_paths={changed}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (path,)
    assert "unclassifiable import 'data/terminal#value'" in selection.reasons[path][0]


@pytest.mark.parametrize("companion", [False, True])
def test_present_foreign_country_module_change_falls_back_for_checkout_admission(
    tmp_path: Path, companion: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    foreign = "uk/statutes/new.yaml"
    _module(root, foreign)
    changed = foreign
    if companion:
        changed = "uk/statutes/new.test.yaml"
        (root / changed).write_text("cases: []\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert selection.fallback_reason


@pytest.mark.parametrize(
    ("include_present", "conditional"), [(True, False), (False, False), (True, True)]
)
def test_markdown_git_config_include_is_a_shared_validation_input(
    tmp_path: Path, include_present: bool, conditional: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    subprocess.run(
        ["git", "init", "--quiet", str(root)],
        check=True,
        capture_output=True,
        timeout=HANG_TIMEOUT_SECONDS,
    )
    changed = "docs/route.md"
    include_file = root / changed
    include_file.parent.mkdir()
    if include_present:
        include_file.write_text(
            '[remote "origin"]\n'
            "  url = https://github.com/TheAxiomFoundation/rulespec-us.git\n",
            encoding="utf-8",
        )
    config = root / ".git/config"
    section = '[includeIf "gitdir:/never-matches/"]' if conditional else "[include]"
    config.write_text(
        config.read_text(encoding="utf-8") + f"\n{section}\n  path = ../{changed}\n",
        encoding="utf-8",
    )

    assert changed in validation_waiver_read_set(path, root=root)
    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


@pytest.mark.parametrize("configured_directory", [False, True])
@pytest.mark.parametrize("input_present", [False, True])
def test_execution_input_case_alias_falls_back(
    tmp_path: Path, configured_directory: bool, input_present: bool
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "docs/execution/compose.md"
    actual = root / changed
    actual.parent.mkdir(parents=True)
    if input_present:
        actual.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    configured = root / "docs/EXECUTION"
    if not configured_directory:
        configured /= "COMPOSE.md"

    selection = select_validation_waiver_scope(
        [path],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(configured,),
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


def test_import_case_alias_is_selected_outside_search_jurisdiction(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    changed = "us-ny/statutes/case1.yaml"
    _module(root, path, imports=("us-ny:statutes/Case1#value",))
    _module(root, changed)

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (path,)
    assert selection.reasons[path] == [f"validation reads changed path: {changed}"]


@pytest.mark.parametrize("kind", ["module", "companion"])
def test_existing_module_and_companion_case_alias_reasons(tmp_path: Path, kind: str):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/Case1.yaml"
    module = _module(root, path)
    if not module.with_name("case1.yaml").exists():
        pytest.skip("filesystem does not resolve case aliases")
    changed = "us-ca/statutes/case1.yaml"
    if kind == "companion":
        changed = "us-ca/statutes/case1.test.yaml"
        (root / changed).write_text("cases: []\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (path,)
    assert selection.reasons[path] == [f"{kind} changed: {changed}"]


@pytest.mark.parametrize(
    "changed",
    [
        "docs/deleted.md",
        "us-ny/statutes/deleted.yaml",
        "us-ca/statutes/deleted.test.yaml",
    ],
)
def test_changed_path_without_filesystem_identity_falls_back(
    tmp_path: Path, changed: str
):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    _module(root, "us-ca/statutes/deleted.yaml")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert changed in selection.fallback_reason


def test_changed_path_stat_failure_falls_back(tmp_path: Path, monkeypatch):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path)
    changed = "docs/guide.md"
    document = root / changed
    document.parent.mkdir()
    document.write_text("# Documentation\n", encoding="utf-8")
    original_stat = Path.stat

    def inaccessible(candidate, *args, **kwargs):
        if candidate == document:
            raise PermissionError("identity unavailable")
        return original_stat(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", inaccessible)
    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={changed}
    )

    assert selection.scope == "full"
    assert selection.paths == (path,)
    assert "identity unavailable" in selection.fallback_reason


def test_inline_import_list_is_read_like_a_block_list(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    inline = "us-ca/statutes/inline.yaml"
    block = "us-ca/statutes/block.yaml"
    plain = "us-ny/statutes/plain.yaml"
    # The static line extractor reads block sequences only. An unprefixed
    # inline item is found only through the parsed imports list.
    _module(root, inline).write_text(
        "format: rulespec/v1\nimports: [statutes/other.test#value]\nrules: []\n",
        encoding="utf-8",
    )
    _module(root, block, imports=("statutes/other.test#value",))
    _module(root, plain)
    _module(root, "us-ca/statutes/other.yaml")
    companion = "us-ca/statutes/other.test.yaml"
    (root / companion).write_text("[]\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [inline, block, plain], root=root, changed_paths={companion}
    )

    assert selection.scope == "incremental"
    assert selection.paths == (block, inline)
    assert selection.reasons[inline] == [f"validation reads changed path: {companion}"]
    assert companion in validation_waiver_read_set(inline, root=root)


def test_unclassifiable_inline_import_selects_the_waiver(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    path = "us-ca/statutes/waived.yaml"
    _module(root, path).write_text(
        "format: rulespec/v1\nimports: [data/terminal#value]\nrules: []\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Notes\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [path], root=root, changed_paths={"README.md"}
    )

    assert selection.paths == (path,)
    assert "unclassifiable import 'data/terminal#value'" in selection.reasons[path][0]
