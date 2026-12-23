"""One-edit landings, one for each dependency class of a waived module.

Each case changes one path of a fixed repository and asserts that the scope
selects the waived module, for the reason of that class. A selector that
drops the class fails its case (references are tested to depth 3; deeper
walks are covered in `test_validation_waiver_scope_signed_pr.py`). The miss
detector of the incremental audit reported a miss for most of these classes
only on a synthetic landing of this shape, never on the real landings of
`rulespec-us` main, so these cases are the evidence that each class is
guarded. Cases s9 and s10 are misses that reviews found: s9 on `rulespec-us`
data, s10 with a real fingerprint on a fixture added to a real checkout.

The last case is the control: a change to the companion of an imported
module. Validation runs the waived module's own companion only, so that
change cannot change the waived module's result, and the scope does not
select it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from axiom_encode.validation_waiver_scope import select_validation_waiver_scope

# Not under `statutes`: a statute section would also hold the sibling.
WAIVED = "us-co/policies/dhs/manual/2.yaml"
COMPANION = "us-co/policies/dhs/manual/2.test.yaml"
MANIFEST = ".axiom/encoding-manifests/us-co/policies/dhs/manual/2.json"
# Another state: outside every search root of the waived module, so only the
# reference walk can reach these.
IMPORTED = "us-ny/statutes/40/1/a.yaml"
IMPORTED_COMPANION = "us-ny/statutes/40/1/a.test.yaml"
IMPORTED_TWICE = "us-ny/statutes/41/1/b.yaml"
IMPORTED_THRICE = "us-ny/statutes/44/1/e.yaml"
COMPANION_TARGET = "us-ny/statutes/42/1/c.yaml"
# The validator's directory scans around the waived module.
SIBLING = "us-co/policies/dhs/manual/3.yaml"
CHILD = "us-co/policies/dhs/manual/2/a.yaml"
# A module that only a child of the waived module imports: the child-fragment
# check reads the exported rule names of a child's imports.
CHILD_IMPORT = "us-ny/statutes/43/1/d.yaml"
# The same import with its prefix dropped: the child-fragment check resolves
# it as an unprefixed import, in the waived module's own jurisdiction.
CHILD_IMPORT_UNPREFIXED = "us-co/statutes/43/1/d.yaml"
# A second waived module, in a statute section, for the section scan.
SECTION_WAIVED = "us-co/statutes/39/22/104/2.yaml"
SECTION_MEMBER = "us-co/statutes/39/22/105/a.yaml"
EMPTY_MODULE = "format: rulespec/v1\nrules: []\n"


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _module(*imports: str) -> str:
    if not imports:
        return EMPTY_MODULE
    return (
        "format: rulespec/v1\nimports:\n"
        + "".join(f"  - {target}\n" for target in imports)
        + "rules: []\n"
    )


def _repository(root: Path) -> None:
    _write(root, WAIVED, _module("us-ny:statutes/40/1/a#first"))
    _write(
        root,
        COMPANION,
        "- name: case\n  period: 2026-01\n  output:\n"
        "    us-ny:statutes/42/1/c#third: 1\n",
    )
    _write(root, MANIFEST, '{"schema": "axiom-encode/applied-manifest"}\n')
    _write(root, IMPORTED, _module("us-ny:statutes/41/1/b#second"))
    _write(
        root,
        IMPORTED_COMPANION,
        "- name: case\n  period: 2026-01\n  output:\n"
        "    us-ny:statutes/40/1/a#first: 1\n",
    )
    _write(root, IMPORTED_TWICE, _module("us-ny:statutes/44/1/e#fifth"))
    _write(root, IMPORTED_THRICE, EMPTY_MODULE)
    _write(root, COMPANION_TARGET, EMPTY_MODULE)
    _write(root, SIBLING, EMPTY_MODULE)
    _write(root, CHILD, _module("us-ny:statutes/43/1/d#fourth"))
    _write(root, CHILD_IMPORT, EMPTY_MODULE)
    _write(root, CHILD_IMPORT_UNPREFIXED, EMPTY_MODULE)
    _write(root, SECTION_WAIVED, EMPTY_MODULE)
    _write(root, SECTION_MEMBER, EMPTY_MODULE)


READS = "validation reads changed path"
SEARCHES = "validation searches changed module"


@pytest.mark.parametrize(
    ("changed", "reason", "waived"),
    [
        pytest.param(WAIVED, "module changed", WAIVED, id="s1-own-module"),
        pytest.param(COMPANION, "companion changed", WAIVED, id="s2-own-companion"),
        pytest.param(IMPORTED, READS, WAIVED, id="s3-import"),
        pytest.param(IMPORTED_TWICE, READS, WAIVED, id="s4-import-of-import"),
        pytest.param(IMPORTED_THRICE, READS, WAIVED, id="s4b-import-depth-3"),
        pytest.param(SIBLING, SEARCHES, WAIVED, id="s5-sibling"),
        pytest.param(SECTION_MEMBER, SEARCHES, SECTION_WAIVED, id="s6-section"),
        # The child-fragment check lists and parses the modules below.
        pytest.param(CHILD, SEARCHES, WAIVED, id="s6b-child"),
        pytest.param(MANIFEST, "module changed", WAIVED, id="s7-applied-manifest"),
        pytest.param(COMPANION_TARGET, READS, WAIVED, id="s8-companion-reference"),
        pytest.param(CHILD_IMPORT, READS, WAIVED, id="s9-import-of-a-child"),
        pytest.param(
            CHILD_IMPORT_UNPREFIXED,
            READS,
            WAIVED,
            id="s10-import-of-a-child-without-its-prefix",
        ),
    ],
)
def test_each_dependency_class_selects_the_waived_module(
    tmp_path: Path, changed: str, reason: str, waived: str
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    earlier = (root / changed).read_bytes()
    # The edit: the path existed at the base with other bytes.
    (root / changed).write_bytes(earlier + b"# edited\n")

    selection = select_validation_waiver_scope(
        [waived],
        root=root,
        changed_paths={changed},
        base_content=lambda path: earlier if path == changed else None,
    )

    assert selection.scope == "incremental", selection.fallback_reason
    assert selection.paths == (waived,)
    assert selection.reasons[waived][0].startswith(f"{reason}: "), selection.reasons


def test_an_imported_modules_companion_does_not_select_the_importer(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    earlier = (root / IMPORTED_COMPANION).read_bytes()
    (root / IMPORTED_COMPANION).write_bytes(earlier + b"# edited\n")

    selection = select_validation_waiver_scope(
        [WAIVED],
        root=root,
        changed_paths={IMPORTED_COMPANION},
        base_content=lambda path: earlier if path == IMPORTED_COMPANION else None,
    )

    assert selection.scope == "incremental", selection.fallback_reason
    assert selection.paths == ()
