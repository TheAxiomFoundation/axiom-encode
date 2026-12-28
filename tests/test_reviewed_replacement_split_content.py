"""Content of a reviewed replacement split: pins, move map, re-point, record.

The module is inactive. Tests turn both switches on only through the ``on``
fixture; everything else runs with the shipped values.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import datetime
import hashlib
import inspect
import types

import pytest

from axiom_encode import reviewed_replacement_admission as rra
from axiom_encode import reviewed_replacement_split as split
from axiom_encode import reviewed_replacement_split_content as content
from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.reviewed_pr_admission import INDEX_PATH
from axiom_encode.reviewed_replacement_admission import ReplacementSelector
from axiom_encode.reviewed_replacement_split_content import (
    CHECK_SPLIT_ADMISSION,
    CHECK_SPLIT_MOVE_MAP,
    CHECK_SPLIT_RECORD,
    CHECK_SPLIT_REPOINT,
    CHECK_SPLIT_SOURCE_PIN,
    SplitContentError,
)

HEAD = "a" * 40
BASE = "b" * 40
ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR = ROOT + "/pulls/7"
OLD = "us/regulations/7-cfr/273/4.yaml"
OLD_TEST = "us/regulations/7-cfr/273/4.test.yaml"
CITATION = "us/regulation/7/273/4"
A = "us/regulations/7-cfr/273/4/a.yaml"
C6 = "us/regulations/7-cfr/273/4/c/6.yaml"
IMPORTER = "us-ny/regulations/18-nycrr/387/9/a/2.yaml"
IMPORTER_TEST = "us/policies/usda/snap/composition.test.yaml"
IMPORTER_TEST_MODULE = "us/policies/usda/snap/composition.yaml"
PROGRAM = "programs/us-az/snap/fy-2026.yaml"
OWNER = ".axiom/encoding-manifests/us/regulations/7-cfr/273/4.json"
SELECTOR = ReplacementSelector("us", 7, HEAD, CITATION, OLD, "codex/split")
T = "us:regulations/7-cfr/273/4"


def companion(path: str) -> str:
    return path.removesuffix(".yaml") + ".test.yaml"


def module(citation: str, rules=(), inputs=(), imports=(), pin="d" * 64) -> bytes:
    lines = [
        "format: rulespec/v1",
        "module:",
        "  source_verification:",
        f"    corpus_citation_path: {citation}",
        f"    source_sha256: {pin}",
    ]
    if imports:
        lines += ["imports:"] + [f"  - {item}" for item in imports]
    lines += ["rules:"] if rules else ["rules: []"]
    for name in rules:
        # Each rule has its own definition, so no rule is another's rename.
        lines += [f"  - name: {name}", "    kind: derived", f"    formula: is_{name}"]
    if inputs:
        lines += ["inputs:"]
        for name in inputs:
            lines += [f"  - name: {name}", "    dtype: Boolean"]
    return ("\n".join(lines) + "\n").encode()


OLD_MODULE = module(
    CITATION, rules=("citizen", "deeming"), inputs=("is_citizen", "age")
)
NEW_A = module(CITATION + "/a", rules=("citizen",), inputs=("is_citizen",))
NEW_C6 = module(CITATION + "/c/6", rules=("deeming", "extra"), inputs=("age",))

IMPORTER_BASE = (
    "format: rulespec/v1\n"
    "imports:\n"
    "  - us:regulations/7-cfr/273/3\n"
    f"  - {T}\n"
    "  - us:regulations/7-cfr/273/40\n"
    "rules:\n"
    "  - name: restates\n"
    "    source_relation:\n"
    f"      target: {T}#citizen\n"
).encode()
IMPORTER_HEAD = (
    "format: rulespec/v1\n"
    "imports:\n"
    "  - us:regulations/7-cfr/273/3\n"
    f"  - {T}/a\n"
    f"  - {T}/c/6\n"
    "  - us:regulations/7-cfr/273/40\n"
    "rules:\n"
    "  - name: restates\n"
    "    source_relation:\n"
    f"      target: {T}/a#citizen\n"
).encode()
TEST_BASE = (
    "- name: case\n"
    "  input:\n"
    f"    {T}#input.is_citizen: true\n"
    f"    {T}#input.age: 60\n"
    "  output:\n"
    f"    {T}#deeming: true\n"
).encode()
TEST_HEAD = (
    "- name: case\n"
    "  input:\n"
    f"    {T}/a#input.is_citizen: true\n"
    f"    {T}/c/6#input.age: 60\n"
    "  output:\n"
    f"    {T}/c/6#deeming: true\n"
).encode()
PROGRAM_BASE = (
    b"program: us-az/snap\n"
    b"scope:\n"
    b"  federal:\n"
    b"    - regulations/7-cfr/273/3\n"
    b"    - regulations/7-cfr/273/4\n"
    b"  state:\n"
    b"    - policies/des/snap\n"
)
PROGRAM_HEAD = (
    b"program: us-az/snap\n"
    b"scope:\n"
    b"  federal:\n"
    b"    - regulations/7-cfr/273/3\n"
    b"    - regulations/7-cfr/273/4/a\n"
    b"    - regulations/7-cfr/273/4/c/6\n"
    b"  state:\n"
    b"    - policies/des/snap\n"
)
DEPENDENTS = (
    (PROGRAM, split.DEPENDENT_PROGRAM),
    (IMPORTER_TEST, split.DEPENDENT_COMPANION),
    (IMPORTER, split.DEPENDENT_MODULE),
)


def base_files() -> dict[str, bytes]:
    return {
        OLD: OLD_MODULE,
        OLD_TEST: b"- name: old case\n",
        IMPORTER: IMPORTER_BASE,
        IMPORTER_TEST: TEST_BASE,
        IMPORTER_TEST_MODULE: b"format: rulespec/v1\nrules: []\n",
        PROGRAM: PROGRAM_BASE,
        "README.md": b"readme\n",
    }


def head_files() -> dict[str, bytes]:
    files = base_files()
    del files[OLD], files[OLD_TEST]
    files.update(
        {
            A: NEW_A,
            companion(A): b"- name: a case\n",
            C6: NEW_C6,
            companion(C6): b"- name: c6 case\n",
            IMPORTER: IMPORTER_HEAD,
            IMPORTER_TEST: TEST_HEAD,
            PROGRAM: PROGRAM_HEAD,
        }
    )
    return files


def blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def tree(files: dict[str, bytes]) -> dict:
    directories = set()
    for path in files:
        parts = path.split("/")[:-1]
        directories.update("/".join(parts[: end + 1]) for end in range(len(parts)))
    entries = [
        {"path": path, "type": "tree", "mode": "040000", "sha": "f" * 40}
        for path in sorted(directories)
    ]
    entries += [
        {"path": path, "type": "blob", "mode": "100644", "sha": blob_id(raw)}
        for path, raw in sorted(files.items())
    ]
    return {"truncated": False, "tree": entries}


def delta(base: dict[str, bytes], head: dict[str, bytes]) -> list[dict]:
    changed = []
    for path in sorted(base.keys() | head.keys()):
        if base.get(path) == head.get(path):
            continue
        status = (
            "added"
            if path not in base
            else "removed"
            if path not in head
            else "modified"
        )
        changed.append({"filename": path, "status": status})
    return changed


def make_api(base: dict | None = None, head: dict | None = None) -> dict:
    """One split of OLD on BASE by HEAD, as GitHub serves it."""
    base = base_files() if base is None else base
    head = head_files() if head is None else head
    changed = delta(base, head)
    side = {"sha": None, "repo": {"full_name": SELECTOR.repository}}
    api = {
        PR: {
            "number": 7,
            "state": "open",
            "merged": False,
            "changed_files": len(changed),
            "head": side | {"sha": HEAD, "ref": SELECTOR.branch},
            "base": side | {"sha": BASE, "ref": "main"},
            "user": {"id": 110687043},
        },
        ROOT + "/git/ref/heads/main": {"object": {"sha": BASE}},
        ROOT + f"/compare/{BASE}...{HEAD}": {
            "status": "ahead",
            "merge_base_commit": {"sha": BASE},
            "files": copy.deepcopy(changed),
        },
        ROOT + "/git/ref/heads/codex%2Fsplit": {"object": {"sha": HEAD}},
        PR + "/files?per_page=100&page=1": changed,
        ROOT + f"/git/trees/{BASE}?recursive=1": tree(base),
        ROOT + f"/git/trees/{HEAD}?recursive=1": tree(head),
    }
    for files in (base, head):
        for raw in files.values():
            api[f"{ROOT}/git/blobs/{blob_id(raw)}"] = {
                "sha": blob_id(raw),
                "size": len(raw),
                "encoding": "base64",
                "content": base64.b64encode(raw).decode(),
            }
    return api


class Reads(dict):
    def __init__(self, api):
        super().__init__(api)
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return copy.deepcopy(self[path])


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", True)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", True)


def admit(api=None, selector=SELECTOR):
    return content.verify_split_candidate(selector, fetch=Reads(api or make_api()))


def typed(error: SplitContentError, check) -> SplitContentError:
    assert error.issues
    for issue in error.issues:
        assert isinstance(issue, ValidationIssue)
        assert issue.check == check.id, str(issue)
    return error


def refused(api, match: str, check) -> SplitContentError:
    with pytest.raises(SplitContentError, match=match) as caught:
        admit(api)
    return typed(caught.value, check)


def move_map(new=None):
    return content.derive_move_map(OLD, OLD_MODULE, new or {A: NEW_A, C6: NEW_C6})


# --- The switch ----------------------------------------------------------------


class _Unreadable:
    """Any read of an argument fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"argument read with the switch off: {name}")

    def __iter__(self):
        raise AssertionError("argument iterated with the switch off")


def _entry_points():
    x = _Unreadable()
    return {
        "source_pins": lambda: content.source_pins(x, x, x, x),
        "derive_move_map": lambda: content.derive_move_map(x, x, x),
        "repoint": lambda: content.repoint(x, path=x, kind=x, move_map=x),
        "dependent_issues": lambda: content.dependent_issues(x, x, x, x),
        "leftover_reference_issues": lambda: content.leftover_reference_issues(x, x),
        "split_admission_record": lambda: content.split_admission_record(
            repository=x,
            pr=x,
            base_commit=x,
            candidate_commit=x,
            citation=x,
            scope=x,
            move_map=x,
            pins=x,
            digests=x,
            base_digests=x,
            owners=x,
            ignored_at_position=x,
        ),
        "record_issues": lambda: content.record_issues(x),
        "deleted_file_waiver_operations": lambda: (
            content.deleted_file_waiver_operations(x, x)
        ),
        "waiver_postimage_issues": lambda: content.waiver_postimage_issues(x, x, x),
        "record_change_set_issues": lambda: content.record_change_set_issues(x, x),
        "verify_split_candidate": lambda: content.verify_split_candidate(x, fetch=x),
    }


def test_every_public_function_is_an_entry_point_under_test():
    public = {
        name
        for name, value in vars(content).items()
        if inspect.isfunction(value)
        and value.__module__ == content.__name__
        and not name.startswith("_")
    }
    # Pure text helpers that read no candidate and decide nothing.
    assert public - set(_entry_points()) == {
        "target_of",
        "child_citation",
        "move_map_sha256",
    }


@pytest.mark.parametrize("name", sorted(_entry_points()))
@pytest.mark.parametrize(
    "own,lane",
    [(False, False), (True, False), (False, True), (1, True), (True, "True")],
)
def test_switch_not_exactly_true_refuses_without_reading(monkeypatch, name, own, lane):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", own)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", lane)
    with pytest.raises(SplitContentError, match="switched off") as caught:
        _entry_points()[name]()
    typed(caught.value, CHECK_SPLIT_ADMISSION)


def test_shipped_switches_refuse_a_valid_split():
    assert split.REPLACEMENT_SPLIT_ENABLED is False
    assert rra.REVIEWED_REPLACEMENT_ENABLED is False
    with pytest.raises(SplitContentError, match="switched off"):
        admit()


def test_nothing_imports_the_module():
    from pathlib import Path

    name = "reviewed_replacement_split_content"
    root = Path(content.__file__).resolve().parents[2]
    for path in [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        if path.name == name + ".py":
            continue
        if path.name == "reviewed_replacement_split_value.py":
            # The inactive value proof. Each of its public entry points
            # refuses first unless both switches are on
            # (tests/test_reviewed_replacement_split_value.py).
            continue
        text = path.read_text()
        if path == root / "src" / "axiom_encode" / "checks.py":
            # The check registry loads every module that declares a check.
            assert text.count(name) == 1
            assert f'    "axiom_encode.{name}",\n' in text
            continue
        assert name not in text, path
    for path in (root / ".github" / "workflows").glob("*.y*ml"):
        assert name not in path.read_text(), path


def test_every_entry_point_checks_the_switch_before_anything_else():
    for name in _entry_points():
        source = inspect.getsource(getattr(content, name))
        body = source.split('"""', 2)[2] if '"""' in source else source
        first = body.lstrip().splitlines()[0]
        assert first in ("_require_enabled()", "admission = _lane()"), name
    lane = inspect.getsource(content._lane)
    assert lane.index("_require_enabled()") < lane.index("import")


def test_importing_the_module_does_not_import_the_lane():
    import subprocess
    import sys

    code = (
        "import sys, axiom_encode.reviewed_replacement_split_content\n"
        "assert 'axiom_encode.reviewed_replacement_admission' not in sys.modules\n"
        "assert 'axiom_encode.reviewed_pr_admission' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_document_states_the_contract():
    from pathlib import Path

    text = (
        Path(content.__file__).resolve().parents[2]
        / "docs"
        / "local-reviewed-replacements.md"
    ).read_text()
    section = text.split("## Split content (inactive)", 1)[1]
    for check in load_checks().values():
        if check.site.startswith(content._SITE):
            assert f"`{check.id}`" in section
    assert f"`{content.RECORD_SCHEMA}`" in section
    assert "`authorizes_signing: false`" in section
    assert "`REPLACEMENT_SPLIT_ENABLED`" in section


def test_checks_are_declared_and_staged():
    for check in (
        CHECK_SPLIT_ADMISSION,
        CHECK_SPLIT_SOURCE_PIN,
        CHECK_SPLIT_MOVE_MAP,
        CHECK_SPLIT_REPOINT,
        CHECK_SPLIT_RECORD,
    ):
        assert load_checks()[check.id] == check
        assert stage_for_check(check.id) == "out_of_encoder"
        name = check.site.split(":")[1]
        assert inspect.isfunction(getattr(content, name))


# --- A valid split -------------------------------------------------------------


def test_valid_split_is_admitted_and_bound(on):
    api = make_api()
    record = admit(api)
    sha = lambda raw: hashlib.sha256(raw).hexdigest()  # noqa: E731
    assert record["schema"] == content.RECORD_SCHEMA
    assert record["authorizes_signing"] is False
    assert record["waiver_transition"] is None
    assert record["removed"] == [OLD_TEST, OLD]
    assert record["replaced"] == {
        "companion_path": OLD_TEST,
        "companion_sha256": sha(b"- name: old case\n"),
        "path": OLD,
        "sha256": sha(OLD_MODULE),
    }
    assert record["added"] == [
        {
            "citation": CITATION + "/a",
            "companion_path": companion(A),
            "companion_sha256": sha(b"- name: a case\n"),
            "path": A,
            "sha256": sha(NEW_A),
            "source_sha256": "d" * 64,
        },
        {
            "citation": CITATION + "/c/6",
            "companion_path": companion(C6),
            "companion_sha256": sha(b"- name: c6 case\n"),
            "path": C6,
            "sha256": sha(NEW_C6),
            "source_sha256": "d" * 64,
        },
    ]
    assert record["move_map"] == {
        "inputs": {"age": [C6], "is_citizen": [A]},
        "modules": [A, C6],
        "replaced": OLD,
        "rules": {
            "citizen": {"module": A, "name": "citizen"},
            "deeming": {"module": C6, "name": "deeming"},
        },
        "schema": content.MOVE_MAP_SCHEMA,
    }
    assert record["move_map_sha256"] == content.move_map_sha256(record["move_map"])
    assert record["dependents"] == [
        {
            "base_sha256": sha(base),
            "head_sha256": sha(head),
            "kind": kind,
            "path": path,
        }
        for path, kind, base, head in (
            (PROGRAM, "program", PROGRAM_BASE, PROGRAM_HEAD),
            (IMPORTER, "module", IMPORTER_BASE, IMPORTER_HEAD),
            (IMPORTER_TEST, "companion", TEST_BASE, TEST_HEAD),
        )
    ]
    assert record["changed_paths"] == sorted(
        [OLD, OLD_TEST, PROGRAM, IMPORTER_TEST, IMPORTER]
    )
    assert record["owners"] == [] and record["ignored_at_position"] == []
    assert (record["base_commit"], record["candidate_commit"]) == (BASE, HEAD)
    assert content.record_issues(record) == []
    assert (
        content.record_change_set_issues(record, api[PR + "/files?per_page=100&page=1"])
        == []
    )


def test_derived_repoint_is_exactly_the_candidate_bytes(on):
    mm = move_map()
    for path, kind, base, head in (
        (PROGRAM, "program", PROGRAM_BASE, PROGRAM_HEAD),
        (IMPORTER_TEST, "companion", TEST_BASE, TEST_HEAD),
        (IMPORTER, "module", IMPORTER_BASE, IMPORTER_HEAD),
    ):
        assert content.repoint(base, path=path, kind=kind, move_map=mm) == head


def test_repoint_keeps_indent_quotes_and_line_ends(on):
    raw = f"imports:\r\n    -  '{T}'\r\nx: \"{T}#citizen\"\r\n".encode()
    assert (
        content.repoint(raw, path=IMPORTER, kind="module", move_map=move_map())
        == (
            f"imports:\r\n    -  '{T}/a'\r\n    -  '{T}/c/6'\r\nx: \"{T}/a#citizen\"\r\n"
        ).encode()
    )


# --- Known-bad: each must refuse -----------------------------------------------


def test_importer_left_pointing_at_the_deleted_module_is_refused(on):
    head = head_files()
    head[IMPORTER] = IMPORTER_HEAD.replace(
        f"target: {T}/a#citizen".encode(), f"target: {T}#citizen".encode()
    )
    error = refused(
        make_api(head=head), "still names the replaced module", CHECK_SPLIT_REPOINT
    )
    assert [issue.subject.module for issue in error.issues] == [IMPORTER]


def test_importer_outside_the_pull_request_is_found_by_the_tree_rule(on):
    """The signing run's rule: the complete candidate tree, not the change set."""
    files = head_files() | {
        "us-ca/policies/x.yaml": f"imports:\n  - {T}\n".encode(),
        "us-ca/policies/y.test.yaml": f"- input:\n    {T}#input.age: 1\n".encode(),
        "us-ca/policies/path.yaml": f"note: see {OLD}\n".encode(),
        "programs/us-ca/snap/fy-2026.yaml": (
            b"program: us-ca/snap\nscope:\n  federal: [regulations/7-cfr/273/4]\n"
        ),
        "programs/us-ca/snap/broken.yaml": b"scope: [\n",
        # Not references to the replaced module:
        "us-ca/policies/child.yaml": f"imports:\n  - {T}/a\n  - {T}0\n".encode(),
        "programs/us-tn/snap/fy-2026.yaml": (
            b"program: us-tn/snap\nscope:\n  state: [regulations/7-cfr/273/4]\n"
        ),
    }
    issues = content.leftover_reference_issues(files, OLD)
    assert [issue.subject.module for issue in issues] == [
        "programs/us-ca/snap/broken.yaml",
        "programs/us-ca/snap/fy-2026.yaml",
        "us-ca/policies/path.yaml",
        "us-ca/policies/x.yaml",
        "us-ca/policies/y.test.yaml",
    ]
    assert {issue.check for issue in issues} == {CHECK_SPLIT_REPOINT.id}
    assert content.leftover_reference_issues(head_files(), OLD) == []


def test_lost_rule_is_refused(on):
    head = head_files()
    head[C6] = module(CITATION + "/c/6", rules=("extra",), inputs=("age",))
    head[IMPORTER_TEST] = TEST_HEAD
    error = refused(
        make_api(head=head), "stated by no new module", CHECK_SPLIT_MOVE_MAP
    )
    assert [(i.subject.module, i.subject.rule) for i in error.issues] == [
        (OLD, "deeming")
    ]


def test_rule_stated_twice_across_the_new_modules_is_refused(on):
    head = head_files()
    head[C6] = module(CITATION + "/c/6", rules=("deeming", "citizen"), inputs=("age",))
    error = refused(make_api(head=head), "is stated by", CHECK_SPLIT_MOVE_MAP)
    assert [(i.subject.module, i.subject.rule) for i in error.issues] == [
        (A, "citizen")
    ]


def test_new_rule_stated_twice_is_refused_also_when_the_old_module_lacks_it(on):
    head = head_files()
    head[A] = module(
        CITATION + "/a", rules=("citizen", "extra"), inputs=("is_citizen",)
    )
    refused(make_api(head=head), "rule extra is stated by", CHECK_SPLIT_MOVE_MAP)


def test_every_lost_and_doubled_rule_is_reported_together(on):
    new = {
        A: module(CITATION + "/a", rules=("extra",)),
        C6: module(CITATION + "/c/6", rules=("extra",)),
    }
    with pytest.raises(SplitContentError) as caught:
        move_map(new)
    assert sorted(issue.subject.rule for issue in caught.value.issues) == [
        "citizen",
        "deeming",
        "extra",
    ]


@pytest.mark.parametrize(
    "citation,match",
    [
        (
            "us/regulation/7/273/5/a",
            "its place in the split is us/regulation/7/273/4/a",
        ),
        (CITATION, "its place in the split is us/regulation/7/273/4/a"),
        (CITATION + "/a/1", "its place in the split"),
        (CITATION + "/c/6", "its place in the split"),
    ],
)
def test_source_pin_that_is_not_the_paragraph_of_the_path_is_refused(
    on, citation, match
):
    head = head_files()
    head[A] = module(citation, rules=("citizen",), inputs=("is_citizen",))
    error = refused(make_api(head=head), match, CHECK_SPLIT_SOURCE_PIN)
    assert [issue.subject.module for issue in error.issues] == [A]


@pytest.mark.parametrize("pin", ["", "d" * 63, "D" * 64, "g" * 64])
def test_source_pin_that_is_not_64_lowercase_hex_is_refused(on, pin):
    head = head_files()
    head[A] = module(
        CITATION + "/a", rules=("citizen",), inputs=("is_citizen",), pin=pin
    )
    refused(
        make_api(head=head), "us/regulations/7-cfr/273/4/a.yaml", CHECK_SPLIT_SOURCE_PIN
    )


def test_replaced_module_of_another_citation_is_refused(on):
    selector = ReplacementSelector(
        "us", 7, HEAD, "us/regulation/7/273/5", OLD, "codex/split"
    )
    with pytest.raises(SplitContentError, match="its place in the split") as caught:
        admit(selector=selector)
    typed(caught.value, CHECK_SPLIT_SOURCE_PIN)
    # The replaced module and both new modules: every finding in one pass.
    assert [issue.subject.module for issue in caught.value.issues] == [OLD, A, C6]


def _tampered(on_record):
    record = admit()
    on_record(record)
    return record


def test_move_map_entry_outside_the_section_is_refused(on):
    def tamper(record):
        record["move_map"]["rules"]["citizen"]["module"] = (
            "us/regulations/7-cfr/273/5.yaml"
        )
        record["move_map_sha256"] = content.move_map_sha256(record["move_map"])

    issues = content.record_issues(_tampered(tamper))
    assert [str(issue) for issue in issues] == [
        "move map sends citizen to 'us/regulations/7-cfr/273/5.yaml', which is not "
        "a new module under us/regulations/7-cfr/273/4/"
    ]
    assert issues[0].check == CHECK_SPLIT_RECORD.id


@pytest.mark.parametrize(
    "target",
    [OLD, "us/regulations/7-cfr/273/4/b.yaml", "us/regulations/7-cfr/273/40/a.yaml"],
)
def test_move_map_entry_that_is_not_a_listed_new_module_is_refused(on, target):
    def tamper(record):
        record["move_map"]["inputs"]["age"] = [target]
        record["move_map_sha256"] = content.move_map_sha256(record["move_map"])

    issues = content.record_issues(_tampered(tamper))
    assert len(issues) == 1 and "sends input age outside" in str(issues[0])


def test_new_module_outside_the_section_in_a_record_is_refused(on):
    def tamper(record):
        for item in record["added"]:
            item["path"] = item["path"].replace("273/4/", "273/5/")
            item["companion_path"] = companion(item["path"])
        record["move_map"]["modules"] = [item["path"] for item in record["added"]]
        for successor in record["move_map"]["rules"].values():
            successor["module"] = successor["module"].replace("273/4/", "273/5/")
        record["move_map"]["inputs"] = {}
        record["move_map_sha256"] = content.move_map_sha256(record["move_map"])

    issues = content.record_issues(_tampered(tamper))
    assert len(issues) == 2
    assert all("is not under us/regulations/7-cfr/273/4/" in str(i) for i in issues)


def test_deletion_not_named_in_the_record_is_refused(on):
    api = make_api()
    record = admit(api)
    files = api[PR + "/files?per_page=100&page=1"] + [
        {"filename": "us/regulations/7-cfr/273/5.yaml", "status": "removed"}
    ]
    issues = content.record_change_set_issues(record, files)
    assert [str(issue) for issue in issues] == [
        "change set shows us/regulations/7-cfr/273/5.yaml as removed, which the "
        "split admission record does not name"
    ]
    assert issues[0].check == CHECK_SPLIT_RECORD.id


@pytest.mark.parametrize("dropped", [OLD, OLD_TEST])
def test_record_that_does_not_name_a_deletion_of_the_split_is_refused(on, dropped):
    def tamper(record):
        record["removed"].remove(dropped)

    issues = content.record_issues(_tampered(tamper))
    assert len(issues) == 1 and "does not name exactly the deletions" in str(issues[0])


@pytest.mark.parametrize(
    "change,match",
    [
        ({"filename": "us/x/y.yaml", "status": "added"}, "as added, which"),
        ({"filename": "us/x/y.yaml", "status": "modified"}, "as modified, which"),
        ({"filename": "us/x/y.yaml", "status": "renamed"}, "as renamed, which"),
        ({"filename": INDEX_PATH, "status": "modified"}, "differ on the index"),
    ],
)
def test_change_that_the_record_does_not_name_is_refused(on, change, match):
    api = make_api()
    record = admit(api)
    issues = content.record_change_set_issues(
        record, api[PR + "/files?per_page=100&page=1"] + [change]
    )
    assert len(issues) == 1 and match in str(issues[0])


@pytest.mark.parametrize(
    "path,status",
    [
        (OLD, "modified"),
        (OLD_TEST, "added"),
        (A, "modified"),
        (companion(C6), "removed"),
        (IMPORTER, "added"),
        (PROGRAM, "removed"),
    ],
)
def test_change_set_with_another_status_than_the_record_names_is_refused(
    on, path, status
):
    api = make_api()
    record = admit(api)
    files = copy.deepcopy(api[PR + "/files?per_page=100&page=1"])
    for item in files:
        if item["filename"] == path:
            item["status"] = status
    issues = content.record_change_set_issues(record, files)
    assert [issue.subject.module for issue in issues] == [path]


def test_change_set_that_lacks_a_named_path_is_refused(on):
    api = make_api()
    record = admit(api)
    files = [
        item
        for item in api[PR + "/files?per_page=100&page=1"]
        if item["filename"] != OLD_TEST
    ]
    issues = content.record_change_set_issues(record, files)
    assert [issue.subject.module for issue in issues] == [OLD_TEST]
    whole = api[PR + "/files?per_page=100&page=1"]
    for bad in (whole + whole[:1], whole + [{"status": "added"}], whole + ["x"]):
        issues = content.record_change_set_issues(record, bad)
        assert [str(issue) for issue in issues] == [
            "change set lists an invalid or repeated file"
        ]
        assert issues[0].check == CHECK_SPLIT_RECORD.id


# --- Record shape --------------------------------------------------------------


def _set(key, value):
    def tamper(record):
        record[key] = value

    return tamper


def _extra(record):
    record["declared_moves"] = {}


def _drop_citation(record):
    del record["citation"]


def _dependent_twice(record):
    record["dependents"].append(dict(record["dependents"][0]))


def _dependent_unchanged(record):
    record["dependents"][0]["head_sha256"] = record["dependents"][0]["base_sha256"]


def _dependent_is_new_module(record):
    record["dependents"][0]["path"] = A


def _digest(record):
    record["added"][0]["sha256"] = "x" * 64


def _unsorted(record):
    record["added"].reverse()


def _companion_elsewhere(record):
    record["replaced"]["companion_path"] = "us/regulations/7-cfr/273/5.test.yaml"


RECORD_BAD = {
    "extra-field": (_extra, "unexpected or missing fields"),
    "missing-field": (_drop_citation, "unexpected or missing fields"),
    "claims-authority": (_set("authorizes_signing", True), "claims authority"),
    "truthy-authority": (_set("authorizes_signing", 0), "claims authority"),
    "other-schema": (_set("schema", rra.RECORD_SCHEMA), "another schema"),
    "carries-transition": (
        _set("waiver_transition", {"schema": "x", "operations": []}),
        "carries a waiver transition",
    ),
    "no-new-module": (_set("added", []), "does not list its new modules"),
    "stale-digest": (_set("move_map_sha256", "0" * 64), "another move map digest"),
    "changed-paths-short": (_set("changed_paths", [OLD]), "every changed path"),
    "index-flag": (_set("index_changed", 1), "no index flag"),
    "dependent-twice": (_dependent_twice, "lists a dependent twice"),
    "dependent-unchanged": (_dependent_unchanged, "does not list its dependents"),
    "dependent-is-new-module": (_dependent_is_new_module, "lists a dependent twice"),
    "digest-not-hex": (_digest, "digest that is not 64 hex"),
    "added-unsorted": (_unsorted, "out of order"),
    "companion-elsewhere": (_companion_elsewhere, "bind the replaced companion"),
    "not-a-mapping": (None, "unexpected or missing fields"),
}


@pytest.mark.parametrize("name", sorted(RECORD_BAD))
def test_malformed_record_is_refused(on, name):
    tamper, match = RECORD_BAD[name]
    record = [] if tamper is None else _tampered(tamper)
    issues = content.record_issues(record)
    assert issues and any(match in str(issue) for issue in issues), [
        str(issue) for issue in issues
    ]
    assert {issue.check for issue in issues} == {CHECK_SPLIT_RECORD.id}
    if tamper is not None:
        files = make_api()[PR + "/files?per_page=100&page=1"]
        assert content.record_change_set_issues(record, files) == issues


# --- Re-point: what cannot be derived refuses ---------------------------------


def _repoint_refused(raw: bytes, match: str, *, path=IMPORTER, kind="module", mm=None):
    with pytest.raises(SplitContentError, match=match) as caught:
        content.repoint(raw, path=path, kind=kind, move_map=mm or move_map())
    typed(caught.value, CHECK_SPLIT_REPOINT)


REPOINT_BAD = {
    "no-reference": (b"imports:\n  - us:regulations/7-cfr/273/3\n", "not a dependent"),
    "child-reference-only": (f"imports:\n  - {T}/a\n".encode(), "not a dependent"),
    "longer-name-only": (f"imports:\n  - {T}0\n".encode(), "not a dependent"),
    "unknown-rule": (f"x: {T}#gone\n".encode(), "gone is not a rule"),
    "unknown-input": (f"x: {T}#input.gone\n".encode(), "declared by 0 new modules"),
    "relation": (f"x: {T}#relation.member\n".encode(), "of a kind with no rule"),
    "item-with-comment": (
        f"imports:\n  - {T} # why\n".encode(),
        "does not decode to the re-pointed document",
    ),
    "flow-list": (
        f"imports: [{T}]\n".encode(),
        "does not decode to the re-pointed document",
    ),
    "scalar-value": (f"imports: {T}\n".encode(), "the result still names"),
    "path-form": (f"note: {OLD}\n".encode(), "the result still names"),
    "inside-block-scalar": (
        f"summary: |-\n  - {T}\nimports:\n  - {T}\n".encode(),
        "does not decode to the re-pointed document",
    ),
    "keys-collide": (
        f"{T}#citizen: 1\n{T}/a#citizen: 2\n".encode(),
        "cannot be read as YAML|two keys become one",
    ),
    "not-yaml": (f"- {T}\n  x: [\n".encode(), "cannot be read as YAML"),
    "not-utf8": (b"\xff\xfe", "not UTF-8"),
}


@pytest.mark.parametrize("name", sorted(REPOINT_BAD))
def test_repoint_that_cannot_be_derived_is_refused(on, name):
    raw, match = REPOINT_BAD[name]
    _repoint_refused(raw, match)


def test_input_declared_by_two_new_modules_has_no_single_home(on):
    mm = move_map(
        {
            A: module(CITATION + "/a", rules=("citizen",), inputs=("age",)),
            C6: module(CITATION + "/c/6", rules=("deeming",), inputs=("age",)),
        }
    )
    assert dict(mm.inputs) == {"age": (A, C6), "is_citizen": ()}
    _repoint_refused(f"x: {T}#input.age\n".encode(), "declared by 2 new modules", mm=mm)


def test_program_entry_of_another_jurisdiction_is_not_rewritten(on):
    raw = b"program: us-az/snap\nscope:\n  state:\n    - regulations/7-cfr/273/4\n"
    _repoint_refused(
        raw, "does not decode to the re-pointed document", path=PROGRAM, kind="program"
    )


def test_bare_entry_is_a_reference_only_in_a_program_file(on):
    _repoint_refused(PROGRAM_BASE, "not a dependent", path=IMPORTER, kind="module")


@pytest.mark.parametrize(
    "raw,match",
    [
        (b"program: us-az/snap\nscope: [regulations/7-cfr/273/4]\n", "not a mapping"),
        (
            b"program: us-az/snap\nscope:\n  local:\n    - regulations/7-cfr/273/4\n",
            "scope key 'local' is not known",
        ),
        (
            b"program: us-az/snap\nscope:\n  federal: x\nlist:\n"
            b"    - regulations/7-cfr/273/4\n",
            "scope 'federal' is not a list",
        ),
    ],
)
def test_program_scope_that_cannot_be_read_is_refused(on, raw, match):
    _repoint_refused(raw, match, path=PROGRAM, kind="program")


def test_dependent_with_another_edit_is_refused(on):
    head = head_files()
    head[IMPORTER] = IMPORTER_HEAD.replace(b"name: restates", b"name: restated")
    error = refused(
        make_api(head=head), "is not the derived re-point", CHECK_SPLIT_REPOINT
    )
    assert [issue.subject.module for issue in error.issues] == [IMPORTER]


def test_dependent_that_imports_only_one_new_module_is_refused(on):
    head = head_files()
    head[IMPORTER] = IMPORTER_HEAD.replace(f"  - {T}/c/6\n".encode(), b"")
    refused(make_api(head=head), "is not the derived re-point", CHECK_SPLIT_REPOINT)


def test_modified_file_that_is_not_a_dependent_is_refused(on):
    base, head = base_files(), head_files()
    base["us/regulations/7-cfr/273/5.yaml"] = b"rules: []\n"
    head["us/regulations/7-cfr/273/5.yaml"] = b"rules: []\n# edited\n"
    refused(
        make_api(base, head), "it is not a dependent of the split", CHECK_SPLIT_REPOINT
    )


def test_new_module_that_names_the_replaced_module_is_refused(on):
    head = head_files()
    head[C6] = module(
        CITATION + "/c/6", rules=("deeming", "extra"), inputs=("age",), imports=(T,)
    )
    error = refused(
        make_api(head=head), "still names the replaced module", CHECK_SPLIT_REPOINT
    )
    assert [issue.subject.module for issue in error.issues] == [C6]


def test_findings_of_pins_map_and_repoint_are_not_hidden_by_each_other(on):
    head = head_files()
    head[A] = module(
        "us/regulation/7/273/9", rules=("citizen",), inputs=("is_citizen",)
    )
    head[IMPORTER] = IMPORTER_HEAD + b"# edited\n"
    with pytest.raises(SplitContentError) as caught:
        admit(make_api(head=head))
    assert sorted(issue.check for issue in caught.value.issues) == [
        CHECK_SPLIT_REPOINT.id,
        CHECK_SPLIT_SOURCE_PIN.id,
    ]


# --- Reading the modules --------------------------------------------------------


@pytest.mark.parametrize(
    "raw,match",
    [
        (b"rules: [\n", "cannot be read as YAML"),
        (b"\xff", "cannot be read as YAML"),
        (b"format: rulespec/v1\n", "has no rules list"),
        (b"rules:\n  - name: a\n  - name: a\n", "defines a more than once"),
        (b"rules: []\ninputs:\n  - name: a\n  - name: a\n", "more than once"),
        (b"rules: []\nrules: []\n", "cannot be read as YAML"),
    ],
)
def test_module_that_cannot_be_read_for_names_is_refused(on, raw, match):
    for old, new in ((raw, {A: NEW_A}), (OLD_MODULE, {A: raw})):
        with pytest.raises(SplitContentError, match=match) as caught:
            content.derive_move_map(OLD, old, new)
        typed(caught.value, CHECK_SPLIT_MOVE_MAP)


# --- Live reads ------------------------------------------------------------------


def test_scope_refusal_is_reported_with_its_own_check(on):
    head = head_files()
    head["us/regulations/7-cfr/273/5.yaml"] = b"rules: []\n"
    with pytest.raises(
        SplitContentError, match="not a module or a companion under"
    ) as caught:
        admit(make_api(head=head))
    typed(caught.value, split.CHECK_SPLIT_SCOPE)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda api: api[PR].update(state="closed"), "identity, head, or main base"),
        (
            lambda api: api[ROOT + "/git/ref/heads/main"].update(
                object={"sha": "c" * 40}
            ),
            "PR base is not the current main head",
        ),
        (
            lambda api: api[ROOT + f"/compare/{BASE}...{HEAD}"].update(
                status="diverged"
            ),
            "must descend from the current main head",
        ),
        (
            lambda api: api[ROOT + "/git/ref/heads/codex%2Fsplit"].update(
                object={"sha": "c" * 40}
            ),
            "candidate branch moved",
        ),
        (lambda api: api[PR].update(changed_files=1), "file count differs"),
    ],
)
def test_live_state_that_is_not_the_candidate_is_refused(on, mutate, match):
    api = make_api()
    mutate(api)
    refused(api, match, CHECK_SPLIT_ADMISSION)


def test_blob_that_does_not_hash_to_its_tree_id_is_refused(on):
    api = make_api()
    key = f"{ROOT}/git/blobs/{blob_id(NEW_A)}"
    api[key]["content"] = base64.b64encode(NEW_C6).decode()
    api[key]["size"] = len(NEW_C6)
    refused(api, "does not hash to its Git blob", CHECK_SPLIT_ADMISSION)


def test_pull_request_that_moves_during_the_reads_is_refused(on):
    api = make_api()

    class Moving(Reads):
        def __call__(self, path):
            value = super().__call__(path)
            if path == PR and self.paths.count(PR) == 2:
                value["head"]["sha"] = "c" * 40
            return value

    with pytest.raises(
        SplitContentError, match="candidate PR identity, head, or main base differs"
    ) as caught:
        content.verify_split_candidate(SELECTOR, fetch=Moving(api))
    typed(caught.value, CHECK_SPLIT_ADMISSION)


def test_owner_that_also_covers_another_module_is_refused(on):
    import json

    manifest = json.dumps(
        {
            "schema": "axiom-encode/encoding-manifest/v1",
            "files": [
                {"path": OLD, "sha256": hashlib.sha256(OLD_MODULE).hexdigest()},
                {"path": "us/regulations/7-cfr/273/5.yaml", "sha256": "0" * 64},
            ],
        }
    ).encode()
    base, head = base_files(), head_files()
    base[OWNER] = head[OWNER] = manifest
    refused(
        make_api(base, head), "a split cannot retire it whole", CHECK_SPLIT_ADMISSION
    )


def test_malformed_selector_is_a_typed_refusal(on):
    with pytest.raises(SplitContentError, match="selector is malformed") as caught:
        content.verify_split_candidate(OLD, fetch=Reads(make_api()))
    typed(caught.value, CHECK_SPLIT_ADMISSION)


def test_only_the_blobs_of_the_split_are_read(on):
    api = Reads(make_api())
    content.verify_split_candidate(SELECTOR, fetch=api)
    blobs = [path for path in api.paths if "/git/blobs/" in path]
    expected = {
        blob_id(raw)
        for raw in (
            OLD_MODULE,
            b"- name: old case\n",
            NEW_A,
            b"- name: a case\n",
            NEW_C6,
            b"- name: c6 case\n",
            IMPORTER_BASE,
            IMPORTER_HEAD,
            TEST_BASE,
            TEST_HEAD,
            PROGRAM_BASE,
            PROGRAM_HEAD,
        )
    }
    assert {path.rsplit("/", 1)[1] for path in blobs} == expected
    assert len(blobs) == len(expected)


# --- Owners -----------------------------------------------------------------------


def _owner(files: list[dict]) -> bytes:
    from tests.test_reviewed_replacement_admission import encode, manual_v1

    return encode(manual_v1() | {"applied_files": files})


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def test_split_of_an_owned_module_binds_its_owner(on):
    manifest = _owner(
        [
            {"path": OLD, "sha256": _sha(OLD_MODULE)},
            {"path": OLD_TEST, "sha256": _sha(b"- name: old case\n")},
        ]
    )
    other = ".axiom/encoding-manifests/regulations/7-cfr/273/4.json"
    unrelated = _owner([{"path": "us-az/policies/x.yaml", "sha256": "0" * 64}])
    base, head = base_files(), head_files()
    base[OWNER] = head[OWNER] = manifest
    base[other] = head[other] = unrelated
    record = admit(make_api(base, head))
    assert [
        (item["path"], item["coverage"], item["signature_verified"])
        for item in record["owners"]
    ] == [(OWNER, "exact", False)]
    assert record["owners"][0]["sha256"] == _sha(manifest)
    assert [
        (item["path"], item["coverage"]) for item in record["ignored_at_position"]
    ] == [(other, "unrelated")]
    assert content.record_issues(record) == []


# --- Spellings that still resolve (review round 1) ---------------------------------

ESCAPED = {
    "escaped-slash": '"us:regulations/7-cfr/273\\/4"',
    "escaped-digit": '"us:regulations/7-cfr/273/\\x34"',
    "yaml-suffix": '"us:regulations/7-cfr/273\\/4.yaml"',
    "symbol": '"us:regulations/7-cfr/273\\/4#citizen"',
}


@pytest.mark.parametrize("name", sorted(ESCAPED))
def test_new_module_that_names_the_replaced_module_with_escapes_is_refused(on, name):
    head = head_files()
    head[C6] = NEW_C6 + f"note: {ESCAPED[name]}\n".encode()
    error = refused(
        make_api(head=head), "still names the replaced module", CHECK_SPLIT_REPOINT
    )
    assert [issue.subject.module for issue in error.issues] == [C6]


@pytest.mark.parametrize("name", sorted(ESCAPED))
def test_dependent_that_keeps_an_escaped_reference_has_no_derived_repoint(on, name):
    raw = f"imports:\n  - {ESCAPED[name]}\n  - {T}\n".encode()
    # Refused by the decoded comparison, or by the scan of the result.
    _repoint_refused(raw, "the re-point cannot be derived")


@pytest.mark.parametrize(
    "path,raw,reason",
    [
        ("us-ca/x.yaml", "imports:\n  - 'us:regulations/7-cfr/273/4.yaml'\n", "names"),
        ("us-ca/x.yaml", 'k: "us:regulations/7-cfr/273\\\n  /4"\n', "names"),
        (
            "us-ca/x.test.yaml",
            '"us:regulations/7-cfr/273\\/4#citizen": true\n',
            "names",
        ),
        ("us-ca/x.yaml", "x: &a [*a]\n", "cannot be read"),
        ("us-ca/x.yaml", "x: [\n", "cannot be read"),
        ("us-ca/x.yaml", "x: 1\nx: 2\n", "cannot be read"),
        (
            "programs/us-ca/snap/p.yaml",
            "program: us-ca/snap\nscope:\n  federal:\n    - 'regulations/7-cfr/273/4 '\n",
            "cannot be read",
        ),
        (
            "programs/us-ca/snap/p.yaml",
            "program: us-ca/snap\nscope:\n  federal:\n    - ./regulations/7-cfr/273/4\n",
            "cannot be read",
        ),
        (
            "programs/us-ca/snap/p.yaml",
            "program: us-ca/snap\nscope:\n  federal:\n    - regulations/7-cfr/273/4.yml\n",
            "cannot be read",
        ),
        (
            "programs/p.yaml",
            "scope:\n  federal:\n    - regulations/x\n",
            "cannot be read",
        ),
    ],
)
def test_tree_rule_reads_decoded_strings_and_refuses_what_it_cannot_read(
    on, path, raw, reason
):
    issues = content.leftover_reference_issues({path: raw.encode()}, OLD)
    assert len(issues) == 1 and reason in str(issues[0]), [str(i) for i in issues]
    assert issues[0].check == CHECK_SPLIT_REPOINT.id


def test_tree_rule_refuses_text_that_is_not_utf8(on):
    raw = f"imports:\n  - {T}\n".encode("utf-16")
    issues = content.leftover_reference_issues({"us-ca/x.yaml": raw}, OLD)
    assert len(issues) == 1 and "is not UTF-8 text" in str(issues[0])


@pytest.mark.parametrize(
    "raw",
    [
        f"imports:\n  - {T}.305\n  - {T}/a\n  - {T}0\n  - {T}-b\n  - {T}_c\n",
        f"x: {T}/a#citizen\ny: us-ny:regulations/7-cfr/273/4\n",
        "note: us/regulations/7-cfr/273/4.testing\nmore: us/regulations/7-cfr/273/4/a.yaml\n",
    ],
)
def test_longer_names_are_not_references_to_the_replaced_module(on, raw):
    assert content.leftover_reference_issues({"us-ca/x.yaml": raw.encode()}, OLD) == []


def test_program_scope_key_jurisdictions_is_not_a_module_list(on):
    raw = b"program: us-ca/snap\nscope:\n  jurisdictions: [us, us-ca]\n  federal: []\n"
    assert (
        content.leftover_reference_issues({"programs/us-ca/snap/p.yaml": raw}, OLD)
        == []
    )


@pytest.mark.parametrize("tail", ["-x", "/x", ".x"])
def test_symbol_with_a_longer_name_is_not_rewritten_as_the_rule(on, tail):
    _repoint_refused(f"x: {T}#citizen{tail}\n".encode(), "cannot be derived")


def test_reference_in_a_formula_and_in_a_comment_is_rewritten(on):
    raw = f"formula: |-\n  x = {T}#citizen + 1\ny: 1 # {T}#deeming\n".encode()
    assert content.repoint(raw, path=IMPORTER, kind="module", move_map=move_map()) == (
        f"formula: |-\n  x = {T}/a#citizen + 1\ny: 1 # {T}/c/6#deeming\n".encode()
    )


# --- Documents that are recursive or too deep ---------------------------------------


@pytest.mark.parametrize(
    "tail",
    [
        b"extra: &a [*a]\n",
        b"extra: &a {k: *a}\n",
        b"extra: " + b"[" * 80 + b"]" * 80 + b"\n",
    ],
)
def test_recursive_or_deep_document_is_a_typed_refusal(on, tail):
    with pytest.raises(SplitContentError, match="cannot be read as YAML") as caught:
        content.derive_move_map(OLD, OLD_MODULE, {A: NEW_A + tail, C6: NEW_C6})
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    _repoint_refused(IMPORTER_BASE + tail, "cannot be read as YAML")
    head = head_files()
    head[C6] = NEW_C6 + tail
    with pytest.raises(SplitContentError):
        admit(make_api(head=head))


# --- Malformed arguments -------------------------------------------------------------


def test_malformed_arguments_are_typed_refusals(on):
    mm = move_map()
    calls = [
        lambda: content.derive_move_map(OLD, OLD_MODULE, None),
        lambda: content.derive_move_map(OLD, "text", {A: NEW_A}),
        lambda: content.derive_move_map(5, OLD_MODULE, {A: NEW_A}),
        lambda: content.source_pins(OLD, CITATION, "text", {A: NEW_A}),
        lambda: content.source_pins(OLD, CITATION, OLD_MODULE, {A: "text"}),
        lambda: content.source_pins(OLD, CITATION + "/", OLD_MODULE, {A: NEW_A}),
        lambda: content.source_pins(OLD, CITATION + "/../4", OLD_MODULE, {A: NEW_A}),
        lambda: content.source_pins(OLD, None, OLD_MODULE, {A: NEW_A}),
        lambda: content.source_pins(
            OLD, CITATION, OLD_MODULE, {"us/regulations/7-cfr/273/5/a.yaml": NEW_A}
        ),
        lambda: content.repoint("text", path=IMPORTER, kind="module", move_map=mm),
        lambda: content.repoint(IMPORTER_BASE, path=IMPORTER, kind=5, move_map=mm),
        lambda: content.repoint(
            IMPORTER_BASE, path=IMPORTER, kind="module", move_map={}
        ),
        lambda: content.dependent_issues(mm, [(IMPORTER, "module")], {}, {}),
        lambda: content.dependent_issues(mm, None, {}, {}),
        lambda: content.dependent_issues({}, [], {}, {}),
        lambda: content.leftover_reference_issues({"a": "text"}, OLD),
        lambda: content.leftover_reference_issues(None, OLD),
        lambda: content.leftover_reference_issues({}, None),
    ]
    for number, call in enumerate(calls):
        with pytest.raises(SplitContentError, match="input is malformed") as caught:
            call()
        typed(caught.value, CHECK_SPLIT_ADMISSION), number


def test_program_file_without_a_jurisdiction_is_a_typed_refusal(on):
    _repoint_refused(
        b"scope:\n  federal:\n    - regulations/7-cfr/273/4\n",
        "names no jurisdiction",
        path="p.yaml",
        kind="program",
    )


def test_change_set_that_is_not_a_list_is_a_typed_refusal(on):
    record = admit()
    for files in (None, 7, "text"):
        issues = content.record_change_set_issues(record, files)
        assert [str(issue) for issue in issues] == [
            "change set lists an invalid or repeated file"
        ]


@pytest.mark.parametrize("status", [None, "removed", "renamed"])
def test_index_with_a_status_that_is_not_added_or_modified_is_refused(on, status):
    base, head = base_files(), head_files()
    base[INDEX_PATH], head[INDEX_PATH] = b"{}\n", b'{"a": 1}\n'
    api = make_api(base, head)
    record = admit(api)
    assert record["index_changed"] is True
    files = copy.deepcopy(api[PR + "/files?per_page=100&page=1"])
    assert content.record_change_set_issues(record, files) == []
    for item in files:
        if item["filename"] == INDEX_PATH:
            item["status"] = status
    issues = content.record_change_set_issues(record, files)
    assert len(issues) == 1 and "differ on the index" in str(issues[0])


# --- Record: what review round 1 found accepted --------------------------------------


def _at(keys, value):
    def tamper(record):
        target = record
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value

    return tamper


def _dependent_path(path, kind=None):
    def tamper(record):
        record["dependents"][0]["path"] = path
        if kind:
            record["dependents"][0]["kind"] = kind
        record["dependents"].sort(key=lambda item: item["path"])
        record["changed_paths"] = sorted(
            {*record["removed"], *(item["path"] for item in record["dependents"])}
        )

    return tamper


RECORD_BAD_2 = {
    "citation-of-another-unit": (
        _at(["added", 0, "citation"], "us/statute/26/1"),
        "which is not its paragraph of",
    ),
    "citation-of-a-sibling": (
        _at(["added", 0, "citation"], CITATION + "/c/6"),
        "which is not its paragraph of",
    ),
    "owners-not-a-list": (_at(["owners"], "x"), "has an owner that does not cover"),
    "owner-partial": (
        _at(["owners"], [{"coverage": "partial", "signature_verified": True}]),
        "has an owner that does not cover",
    ),
    "ignored-not-a-list": (_at(["ignored_at_position"], 7), "has an owner"),
    "ignored-exact": (
        _at(["ignored_at_position"], [{"coverage": "exact", "path": "x"}]),
        "has an owner",
    ),
    "pr-none": (_at(["pr"], None), "does not identify its candidate"),
    "pr-true": (_at(["pr"], True), "does not identify its candidate"),
    "repository-number": (_at(["repository"], 5), "does not identify its candidate"),
    "base-not-a-commit": (_at(["base_commit"], []), "does not identify its candidate"),
    "head-short": (_at(["candidate_commit"], "a" * 39), "does not identify"),
    "citation-none": (_at(["citation"], None), "does not identify its candidate"),
    "dependent-is-added-companion": (
        _dependent_path(companion(A), "companion"),
        "lists a path of the split as a dependent",
    ),
    "dependent-is-signing-owned": (
        _dependent_path(".axiom/waivers.yaml", "program"),
        "is not a program that a split may re-point",
    ),
    "dependent-is-the-ledger": (
        _dependent_path("known-validation-gaps.yaml", "module"),
        "is not a module that a split may re-point",
    ),
    "dependent-kind-differs": (
        _at(["dependents", 0, "kind"], "module"),
        "is not a module that a split may re-point",
    ),
    "companion-not-text": (
        _at(["replaced", "companion_path"], 5),
        "bind the replaced companion",
    ),
    "rule-key-not-text": (
        _at(["move_map", "rules"], {1: A, "a": A}),
        "has no move map of its split",
    ),
    "rule-target-not-text": (
        _at(["move_map", "rules"], {"a": A}),
        "has no move map of its split",
    ),
    "input-targets-a-set": (
        _at(["move_map", "inputs"], {"b": {A}}),
        "has no move map of its split",
    ),
}


@pytest.mark.parametrize("name", sorted(RECORD_BAD_2))
def test_inconsistent_record_is_refused(on, name):
    tamper, match = RECORD_BAD_2[name]
    record = admit()
    tamper(record)
    issues = content.record_issues(record)
    assert issues and any(match in str(issue) for issue in issues), [
        str(issue) for issue in issues
    ]
    assert {issue.check for issue in issues} == {CHECK_SPLIT_RECORD.id}


# --- Renames: a successor under another name -----------------------------------------


def table(name: str, values: dict, extra: str = "") -> str:
    rows = "".join(f"          {size}: {amount}\n" for size, amount in values.items())
    return (
        f"  - name: {name}\n"
        "    kind: parameter\n"
        "    dtype: Money\n"
        "    indexed_by: household_size\n"
        f"    source: {name} prose\n"
        f"{extra}"
        "    versions:\n"
        "      - effective_from: '2025-10-01'\n"
        "        values:\n"
        f"{rows}"
    )


def derived(name: str, formula: str) -> str:
    return (
        f"  - name: {name}\n"
        "    kind: derived\n"
        "    dtype: Money\n"
        "    versions:\n"
        "      - effective_from: '2025-10-01'\n"
        f"        formula: {formula}\n"
    )


def renamed_module(citation: str, body: str) -> bytes:
    return module(citation).replace(b"rules: []\n", b"rules:\n" + body.encode())


LIMITS = {1: 2152, 2: 2909, 3: 3665}
OLD_LIMITS = renamed_module(
    CITATION,
    table("limit_165_table", LIMITS)
    + derived("limit_165", "limit_165_table[household_size]")
    + derived("citizen", "true"),
)
NEW_LIMITS = renamed_module(
    CITATION + "/c/6",
    table("contiguous_table", LIMITS, "    metadata:\n      proof: {atoms: []}\n")
    + derived("contiguous_limit", "contiguous_table[household_size]"),
)
NEW_CITIZEN = renamed_module(CITATION + "/a", derived("citizen", "true"))


RENAMES = {
    "limit_165": (C6, "contiguous_limit"),
    "limit_165_table": (C6, "contiguous_table"),
}


def renamed_map(c6: bytes = NEW_LIMITS, old: bytes = OLD_LIMITS, pairs=None):
    """The map with DECLARED renames. No rename is derived; the value proof
    of a later slice is the one caller that declares a pair."""
    return content._derive_move_map(
        OLD, old, {A: NEW_CITIZEN, C6: c6}, RENAMES if pairs is None else pairs
    )


def not_derived(
    old: bytes, new: dict, lost: list[str], first: tuple[str, str] | None = None
) -> None:
    """``first``: a finding that comes before the lost rules."""
    with pytest.raises(SplitContentError) as caught:
        content.derive_move_map(OLD, old, new)
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    lost_message = (
        "is stated by no new module; a split loses no rule"
        if first
        else "is stated by no new module, and no rename is derived; a split "
        "loses no rule"
    )
    assert [(issue.subject.rule, str(issue)) for issue in caught.value.issues] == [
        *([first] if first else []),
        *((name, f"rule {name} of {OLD} {lost_message}") for name in lost),
    ]


def test_declared_rename_is_the_successor(on):
    mm = renamed_map()
    assert mm.rules == (
        ("citizen", A, "citizen"),
        ("limit_165", C6, "contiguous_limit"),
        ("limit_165_table", C6, "contiguous_table"),
    )
    assert mm.renames() == {
        "limit_165": "contiguous_limit",
        "limit_165_table": "contiguous_table",
    }
    assert mm.record()["rules"]["limit_165"] == {
        "module": C6,
        "name": "contiguous_limit",
    }


def test_rule_with_an_equal_definition_under_another_name_is_not_its_successor(on):
    # The table is the old table under another name, byte for byte. Equal
    # text is no successor: it can be another thing in another module.
    not_derived(
        OLD_LIMITS, {A: NEW_CITIZEN, C6: NEW_LIMITS}, ["limit_165", "limit_165_table"]
    )


@pytest.mark.parametrize(
    "old,new",
    [
        (b"          3: 3665\n", b"          3: 3666\n"),
        (b"dtype: Money\n    indexed_by", b"dtype: Decimal\n    indexed_by"),
        (b"indexed_by: household_size", b"indexed_by: unit_size"),
        (
            b"effective_from: '2025-10-01'\n        values",
            b"effective_from: '2026-10-01'\n        values",
        ),
        (b"          1: 2152\n", b""),
        (b"contiguous_table[household_size]", b"contiguous_table[household_size] + 1"),
    ],
)
def test_rule_with_another_definition_under_another_name_is_not_derived(on, old, new):
    assert old in NEW_LIMITS
    not_derived(
        OLD_LIMITS,
        {A: NEW_CITIZEN, C6: NEW_LIMITS.replace(old, new)},
        ["limit_165", "limit_165_table"],
    )


def test_two_new_rules_with_the_definition_give_no_successor(on):
    twice = NEW_LIMITS + table("second_table", LIMITS).encode()
    not_derived(
        OLD_LIMITS, {A: NEW_CITIZEN, C6: twice}, ["limit_165", "limit_165_table"]
    )


def test_one_new_rule_is_not_the_successor_of_two_old_rules(on):
    old = OLD_LIMITS + table("limit_130_table", LIMITS).encode()
    not_derived(
        old,
        {A: NEW_CITIZEN, C6: NEW_LIMITS},
        ["limit_130_table", "limit_165", "limit_165_table"],
    )
    # Declared twice, it is malformed: one new rule for one old rule.
    with pytest.raises(SplitContentError, match="is malformed") as caught:
        renamed_map(
            old=old, pairs={**RENAMES, "limit_130_table": (C6, "contiguous_table")}
        )
    typed(caught.value, CHECK_SPLIT_ADMISSION)


@pytest.mark.parametrize(
    "pairs",
    [
        # Not a rule of the replaced module.
        {"limit_165": RENAMES["limit_165"], "nothing": (C6, "contiguous_table")},
        # The old rule has a successor of its own name.
        {"limit_165": RENAMES["limit_165"], "citizen": (C6, "contiguous_table")},
        # The new rule is the same-name successor of an old rule.
        {"limit_165": (A, "citizen"), "limit_165_table": (C6, "contiguous_table")},
        # Not a rule of that new module.
        {
            "limit_165": (A, "contiguous_limit"),
            "limit_165_table": RENAMES["limit_165_table"],
        },
        {"limit_165": (C6, "nothing"), "limit_165_table": RENAMES["limit_165_table"]},
    ],
)
def test_declared_rename_that_the_caller_did_not_check_is_malformed(on, pairs):
    with pytest.raises(SplitContentError, match="is malformed") as caught:
        renamed_map(pairs=pairs)
    typed(caught.value, CHECK_SPLIT_ADMISSION)


def test_declared_renames_do_not_cover_a_rule_that_has_none(on):
    with pytest.raises(SplitContentError, match="no rename is derived") as caught:
        renamed_map(pairs={"limit_165": RENAMES["limit_165"]})
    assert [issue.subject.rule for issue in caught.value.issues] == ["limit_165_table"]


# Review rounds 4 to 7: each of these was derived as a rename from equal
# text while the new rule could be another thing. None is derived now.
def _limit(name: str, formula: str, keys: str = "") -> str:
    return (
        f"  - name: {name}\n    kind: derived\n{keys}    versions:\n"
        "      - effective_from: '2025-10-01'\n"
        f"        formula: {formula}\n"
    )


def _step(value: str) -> str:
    return _limit("step", value)


def _with(raw: bytes, head: str = "", inputs: str = "") -> bytes:
    raw = raw.replace(b"rules:\n", head.encode() + b"rules:\n")
    return raw + inputs.encode()


SIZE = "inputs:\n  - name: size\n    dtype: Count\n"
EQUAL_TEXT = {
    "control": (
        renamed_module(CITATION, _step("459") + _limit("gross", "2152 + step")),
        renamed_module(CITATION + "/a", _step("459")),
        renamed_module(CITATION + "/c/6", _limit("separate", "2152 + step")),
    ),
    "other-imports-and-a-free-name": (
        _with(
            renamed_module(CITATION, _step("459") + _limit("gross", "2152 + ext")),
            "imports:\n  - us:statutes/7/2014\n",
        ),
        renamed_module(CITATION + "/a", _step("459")),
        _with(
            renamed_module(CITATION + "/c/6", _limit("separate", "2152 + ext")),
            "imports:\n  - us:statutes/9/9999\n",
        ),
    ),
    "old-input-that-the-new-module-does-not-declare": (
        _with(
            renamed_module(CITATION, _step("459") + _limit("gross", "2152 + ext")),
            inputs="inputs:\n  - name: ext\n    dtype: Count\n",
        ),
        renamed_module(CITATION + "/a", _step("459")),
        renamed_module(CITATION + "/c/6", _limit("separate", "2152 + ext")),
    ),
    "input-with-another-declaration": (
        _with(
            renamed_module(CITATION, _step("459") + _limit("gross", "2152 + size")),
            inputs=SIZE,
        ),
        renamed_module(CITATION + "/a", _step("459")),
        _with(
            renamed_module(CITATION + "/c/6", _limit("separate", "2152 + size")),
            inputs=SIZE.replace("Count", "Money\n    entity: Person"),
        ),
    ),
    "read-rule-is-an-input-of-the-new-module": (
        renamed_module(CITATION, _step("459") + _limit("gross", "2152 + step")),
        renamed_module(CITATION + "/a", _step("459")),
        _with(
            renamed_module(CITATION + "/c/6", _limit("separate", "2152 + step")),
            inputs="inputs:\n  - name: step\n    dtype: Count\n",
        ),
    ),
    "old-input-is-a-new-rule": (
        _with(
            renamed_module(CITATION, _step("459") + _limit("gross", "2152 + size")),
            inputs=SIZE,
        ),
        renamed_module(CITATION + "/a", _step("459")),
        renamed_module(
            CITATION + "/c/6", _limit("separate", "2152 + size") + _limit("size", "7")
        ),
    ),
    "read-rule-of-the-same-name-has-another-definition": (
        renamed_module(CITATION, _step("459") + _limit("gross", "2152 + step")),
        renamed_module(CITATION + "/a", _step("999")),
        renamed_module(CITATION + "/c/6", _limit("separate", "2152 + step")),
    ),
    "module-block-differs": (
        renamed_module(CITATION, _step("459") + _limit("gross", "2152 + step")),
        renamed_module(CITATION + "/a", _step("459")),
        renamed_module(CITATION + "/c/6", _limit("separate", "2152 + step")).replace(
            b"module:\n", b"module:\n  default_entity: Person\n"
        ),
    ),
    "comment-in-the-formula": (
        renamed_module(
            CITATION, _step("459") + _limit("gross", "'2152 + step # step'")
        ),
        renamed_module(CITATION + "/a", _step("459")),
        renamed_module(CITATION + "/c/6", _limit("separate", "'2152 + step # step'")),
    ),
    "indexed-by-a-rule-that-is-an-input-now": (
        renamed_module(
            CITATION, _step("459") + _limit("gross", "5", "    indexed_by: step\n")
        ),
        renamed_module(CITATION + "/a", _step("459")),
        _with(
            renamed_module(
                CITATION + "/c/6", _limit("separate", "5", "    indexed_by: step\n")
            ),
            inputs="inputs:\n  - name: step\n    dtype: Count\n",
        ),
    ),
}


RULE_AND_INPUT = (
    "step",
    f"rule step of {A} is declared as an input by {C6}; a split states a name "
    "as a rule or as an input",
)
# In these cases the read rule is an input of another new module, which is a
# finding of its own before the lost rule.
INPUT_OF_ANOTHER_MODULE = {
    "indexed-by-a-rule-that-is-an-input-now",
    "read-rule-is-an-input-of-the-new-module",
}


@pytest.mark.parametrize("name", sorted(EQUAL_TEXT))
def test_equal_text_under_another_name_is_never_a_derived_rename(on, name):
    old, new_a, new_c6 = EQUAL_TEXT[name]
    assert old.count(b"module:\n") == 1 and new_c6.count(b"- name: separate\n") == 1
    first = RULE_AND_INPUT if name in INPUT_OF_ANOTHER_MODULE else None
    not_derived(old, {A: new_a, C6: new_c6}, ["gross"], first)


def test_rule_that_another_new_module_declares_as_an_input_is_refused(on):
    """The map would send the rule to one module and the input to another."""
    new_c6 = module(
        CITATION + "/c/6", rules=("deeming", "extra"), inputs=("age", "citizen")
    )
    with pytest.raises(SplitContentError) as caught:
        content.derive_move_map(OLD, OLD_MODULE, {A: NEW_A, C6: new_c6})
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    assert [(issue.subject.module, str(issue)) for issue in caught.value.issues] == [
        (
            C6,
            f"rule citizen of {A} is declared as an input by {C6}; a split "
            "states a name as a rule or as an input",
        )
    ]


def test_rule_that_its_own_module_declares_as_an_input_is_refused(on):
    with pytest.raises(SplitContentError) as caught:
        content.derive_move_map(
            OLD,
            OLD_MODULE,
            {
                A: module(CITATION + "/a", rules=("citizen",), inputs=("citizen",)),
                C6: NEW_C6,
            },
        )
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    assert [str(issue) for issue in caught.value.issues] == [
        f"rule citizen of {A} is declared as an input by {A}; a split states a "
        "name as a rule or as an input"
    ]


def test_input_that_only_a_new_module_declares_has_its_home_in_the_map(on):
    declares = NEW_LIMITS.replace(
        b"rules:\n", b"inputs:\n  - name: household_size\nrules:\n"
    )
    mm = renamed_map(declares)
    assert mm.inputs == (("household_size", (C6,)),)
    test = f"- input:\n    {T}#input.household_size: 3\n".encode()
    assert content.repoint(test, path=IMPORTER_TEST, kind="companion", move_map=mm) == (
        f"- input:\n    {T}/c/6#input.household_size: 3\n".encode()
    )


def test_renamed_name_spelled_with_an_escape_in_a_test_file_is_refused(on):
    raw = f'- output:\n    {T}#citizen: true\n    "limit_\\x3165": 1\n'.encode()
    _repoint_refused(
        raw, "cannot be derived", path=IMPORTER_TEST, kind="companion", mm=renamed_map()
    )


def test_rename_is_repointed_in_references_and_in_bare_reads(on):
    mm = renamed_map()
    raw = (
        f"imports:\n  - {T}\nrules:\n  - name: uses\n"
        "    formula: limit_165 + limit_165_table[1] + other_limit_165\n"
        f"    target: {T}#limit_165\n"
    ).encode()
    assert (
        content.repoint(raw, path=IMPORTER, kind="module", move_map=mm)
        == (
            f"imports:\n  - {T}/a\n  - {T}/c/6\nrules:\n  - name: uses\n"
            "    formula: contiguous_limit + contiguous_table[1] + other_limit_165\n"
            f"    target: {T}/c/6#contiguous_limit\n"
        ).encode()
    )
    test = f"- output:\n    {T}#limit_165: 2152\n".encode()
    assert content.repoint(test, path=IMPORTER_TEST, kind="companion", move_map=mm) == (
        f"- output:\n    {T}/c/6#contiguous_limit: 2152\n".encode()
    )


@pytest.mark.parametrize(
    "raw,kind,match",
    [
        (
            f"imports:\n  - {T}\nrules:\n  - name: limit_165\n",
            "module",
            "defines limit_165, a name that the split renames",
        ),
        (
            f"imports:\n  - {T}\ninputs:\n  - name: contiguous_table\n",
            "module",
            "defines contiguous_table, a name that the split renames",
        ),
        (
            f"imports:\n  - {T}\nx: contiguous_limit\n",
            "module",
            "already uses contiguous_limit",
        ),
        (
            f"- output:\n    {T}#citizen: true\n    limit_165: 1\n",
            "companion",
            "limit_165 is renamed by the split and is used here by its bare name",
        ),
        (
            "program: us-az/snap\noutputs: [limit_165_table]\nscope:\n  federal:\n"
            "    - regulations/7-cfr/273/4\n",
            "program",
            "limit_165_table is renamed by the split",
        ),
    ],
)
def test_rename_that_is_not_the_same_read_has_no_derived_repoint(on, raw, kind, match):
    path = {"module": IMPORTER, "companion": IMPORTER_TEST, "program": PROGRAM}[kind]
    _repoint_refused(raw.encode(), match, path=path, kind=kind, mm=renamed_map())


def test_split_with_a_rename_is_not_admitted(on):
    # No rename is derived, and the admission declares no pair in this slice.
    base, head = base_files(), head_files()
    base[OLD] = OLD_LIMITS
    head[A], head[C6] = NEW_CITIZEN, NEW_LIMITS
    base[IMPORTER_TEST] = f"- output:\n    {T}#limit_165: 2152\n".encode()
    head[IMPORTER_TEST] = f"- output:\n    {T}/c/6#contiguous_limit: 2152\n".encode()
    with pytest.raises(SplitContentError, match="no rename is derived") as caught:
        admit(make_api(base, head))
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    assert sorted(issue.subject.rule for issue in caught.value.issues) == [
        "limit_165",
        "limit_165_table",
    ]


def test_record_names_the_successor_of_each_rule(on):
    record = admit()
    assert all(
        successor["name"] == old
        for old, successor in record["move_map"]["rules"].items()
    )
    record["move_map"]["rules"]["citizen"]["name"] = "not a name"
    assert "has no move map of its split" in str(content.record_issues(record)[0])


def _record_of(mm):
    scope = split.SplitScope(
        replaced=OLD,
        replaced_companion=None,
        added=(A, C6),
        dependents=(),
        index_changed=False,
    )
    return content.split_admission_record(
        repository=SELECTOR.repository,
        pr=7,
        base_commit=BASE,
        candidate_commit=HEAD,
        citation=CITATION,
        scope=scope,
        move_map=mm,
        pins={
            path: {"citation": CITATION + suffix, "source_sha256": "d" * 64}
            for path, suffix in ((A, "/a"), (C6, "/c/6"))
        },
        digests={path: "e" * 64 for path in (A, C6, companion(A), companion(C6))},
        base_digests={OLD: "f" * 64},
        owners=[],
        ignored_at_position=[],
    )


def test_admission_record_with_a_declared_rename_is_refused(on):
    """A rename needs the value proof; the admission record admits none."""
    assert _record_of(move_map())["move_map"] == move_map().record()
    with pytest.raises(SplitContentError, match="admits no rename") as caught:
        _record_of(renamed_map())
    typed(caught.value, CHECK_SPLIT_RECORD)
    assert sorted(issue.subject.rule for issue in caught.value.issues) == [
        "limit_165",
        "limit_165_table",
    ]


def test_record_whose_move_map_renames_a_rule_is_refused(on):
    record = admit()
    record["move_map"]["rules"]["citizen"]["name"] = "citizen_2"
    record["move_map_sha256"] = content.move_map_sha256(record["move_map"])
    issues = content.record_issues(record)
    assert [str(issue) for issue in issues] == [
        "move map renames citizen to citizen_2; a split admission record admits "
        "no rename"
    ]


def test_move_map_is_built_only_by_its_derivation(on):
    """A hand-built map, a replaced field or a foreign seal is refused."""
    derived = move_map()
    forged = {
        "by-hand": lambda: content.MoveMap(
            OLD,
            (A, C6),
            (("citizen", A, "citizen"), ("deeming", C6, "deeming2")),
            (),
        ),
        "replace": lambda: dataclasses.replace(
            derived, rules=(("citizen", A, "citizen"), ("deeming", C6, "deeming2"))
        ),
        "foreign-seal": lambda: content.MoveMap(
            OLD, derived.modules, derived.rules, derived.inputs, _seal=object()
        ),
    }
    for name, build in forged.items():
        with pytest.raises(SplitContentError, match="not built") as caught:
            build()
        typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    assert derived.renames() == {}


def test_move_map_has_no_subclass_and_entry_points_take_only_a_move_map(on):
    """A subclass could drop the seal; an object of another type is refused."""
    with pytest.raises(TypeError, match="sealed"):

        class Unsealed(content.MoveMap):  # noqa: F841
            pass

    derived = move_map()
    forged = object.__new__(content.MoveMap)
    for name in ("replaced", "modules", "rules", "inputs"):
        object.__setattr__(forged, name, getattr(derived, name))
    assert type(forged) is content.MoveMap  # in-process tampering only
    stand_in = types.SimpleNamespace(
        **{
            name: getattr(derived, name)
            for name in ("replaced", "modules", "rules", "inputs")
        }
    )
    stand_in.renames = derived.renames
    stand_in.record = derived.record
    for build in (
        lambda: content.repoint(
            PROGRAM_BASE, path=PROGRAM, kind="program", move_map=stand_in
        ),
        lambda: content.dependent_issues(stand_in, [(IMPORTER, "module")], {}, {}),
        lambda: _record_of(stand_in),
    ):
        with pytest.raises(SplitContentError, match="input is malformed"):
            build()


# --- A replaced module in the retired plural citation form -----------------------------


def plural(paths: list[str]) -> bytes:
    listed = "".join(f"      - {item}\n" for item in paths)
    return (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_paths:\n{listed}"
        "    values:\n      citizen: 1\nrules: []\n"
    ).encode()


C = "us/regulations/7-cfr/273/4/c.yaml"
NEW_C = module(CITATION + "/c", rules=("deeming", "extra"), inputs=("age",))


def test_replaced_module_in_the_plural_form_binds_its_parts(on):
    old = plural([CITATION + "/a", CITATION + "/c"])
    pins = content.source_pins(OLD, CITATION, old, {A: NEW_A, C: NEW_C})
    assert {path: pin["citation"] for path, pin in pins.items()} == {
        A: CITATION + "/a",
        C: CITATION + "/c",
    }


def test_plural_form_of_the_real_case_binds_its_pages(on):
    """The one plural module on main lists pages one segment below it."""
    old_path = "us/policies/usda/snap/snap-fy2026-income-eligibility-standards.yaml"
    citation = "us/policies/usda/snap/snap-fy2026-income-eligibility-standards"
    prefix = split.child_prefix(old_path)
    new = {
        prefix + page + ".yaml": module(citation + "/" + page)
        for page in ("page-1", "page-2")
    }
    old = plural([citation + "/page-1", citation + "/page-2"])
    pins = content.source_pins(old_path, citation, old, new)
    assert sorted(pin["citation"] for pin in pins.values()) == [
        citation + "/page-1",
        citation + "/page-2",
    ]


@pytest.mark.parametrize(
    "citation,listed,new_paths",
    [
        # A part two segments below the citation.
        (
            CITATION,
            [CITATION + "/a", CITATION + "/c/6"],
            ["us/regulations/7-cfr/273/4/c/6.yaml"],
        ),
        # The selector names an ancestor of the parts.
        (
            "us/regulation/7/273",
            ["us/regulation/7/273/4/a", "us/regulation/7/273/4/b"],
            ["us/regulations/7-cfr/273/4/4/a.yaml"],
        ),
        # The selector names the country only.
        (
            "us",
            ["us/regulation/7/273/4/a", "us/regulation/7/273/4/b"],
            ["us/regulations/7-cfr/273/4/regulation/7/273/4/a.yaml"],
        ),
        # One segment, but not below the citation.
        (CITATION, [CITATION + "/a", "c"], [A]),
        # A part that is the citation with an empty or a dot segment.
        (CITATION, [CITATION + "/a", CITATION + "/"], [A]),
        (CITATION, [CITATION + "/a", CITATION + "/.."], [A]),
    ],
)
def test_plural_part_that_is_not_one_segment_below_the_citation_is_refused(
    on, citation, listed, new_paths
):
    new = {
        path: module(content.child_citation(citation, OLD, path)) for path in new_paths
    }
    with pytest.raises(SplitContentError, match="one segment below it") as caught:
        content.source_pins(OLD, citation, plural(listed), new)
    typed(caught.value, CHECK_SPLIT_SOURCE_PIN)
    assert caught.value.issues[0].subject.module == OLD


@pytest.mark.parametrize(
    "paths,match,modules",
    [
        ([CITATION + "/a"], "not one of the citations that", [C6]),
        ([CITATION + "/a", "us/regulation/7/273/5/c/6"], "not parts of", [OLD, C6]),
        ([CITATION + "/a", CITATION + "0/c/6"], "not parts of", [OLD, C6]),
        # An empty list decodes to no list: the strict reader refuses the module.
        ([], "not bound to its source", [OLD]),
        ([CITATION + "/a", 5], "not parts of", [OLD, A, C6]),
    ],
)
def test_plural_form_that_does_not_cover_the_split_is_refused(
    on, paths, match, modules
):
    with pytest.raises(SplitContentError, match=match) as caught:
        content.source_pins(OLD, CITATION, plural(paths), {A: NEW_A, C6: NEW_C6})
    typed(caught.value, CHECK_SPLIT_SOURCE_PIN)
    assert [issue.subject.module for issue in caught.value.issues] == modules


def test_module_with_both_citation_forms_is_read_by_the_strict_reader(on):
    old = plural([CITATION + "/a"]).replace(
        b"    values:", f"    corpus_citation_path: {CITATION}/z\n    values:".encode()
    )
    with pytest.raises(SplitContentError) as caught:
        content.source_pins(OLD, CITATION, old, {A: NEW_A})
    typed(caught.value, CHECK_SPLIT_SOURCE_PIN)
    assert [issue.subject.module for issue in caught.value.issues] == [OLD]


# --- Round 2 of the mutation run ---------------------------------------------------------


def test_file_that_names_the_replaced_module_only_in_a_comment_is_refused(on):
    raw = f"x: 1  # was {T}#citizen\n".encode()
    issues = content.leftover_reference_issues({"us-ca/x.yaml": raw}, OLD)
    assert len(issues) == 1 and "names the replaced module" in str(issues[0])


@pytest.mark.parametrize(
    "document",
    [
        # A collection that names itself several times.
        "x: &a [*a, *a, *a, *a]\n",
        # Aliases that double at each of 40 levels: no cycle, 2**40 paths.
        "l0: &l0 [x, y]\n"
        + "".join(f"l{n}: &l{n} [*l{n - 1}, *l{n - 1}]\n" for n in range(1, 41)),
        # The same at 8 levels is a small document, and is read.
        "l0: &l0 [x, y]\n"
        + "".join(f"l{n}: &l{n} [*l{n - 1}, *l{n - 1}]\n" for n in range(1, 9)),
    ],
)
def test_document_that_aliases_multiply_is_read_in_bounded_time(on, document):
    import time

    start = time.monotonic()
    issues = content.leftover_reference_issues({"us-ca/x.yaml": document.encode()}, OLD)
    refused_document = "*a" in document or "l40" in document
    assert len(issues) == (1 if refused_document else 0)
    raw = f"imports:\n  - {T}\n{document}".encode()
    if refused_document:
        _repoint_refused(raw, "cannot be read as YAML")
        with pytest.raises(SplitContentError, match="cannot be read as YAML"):
            content.derive_move_map(
                OLD, OLD_MODULE, {A: NEW_A + document.encode(), C6: NEW_C6}
            )
    else:
        derived = content.repoint(
            raw, path=IMPORTER, kind="module", move_map=move_map()
        )
        assert derived == f"imports:\n  - {T}/a\n  - {T}/c/6\n{document}".encode()
    assert time.monotonic() - start < 20


@pytest.mark.parametrize(
    "left,right,same",
    [
        ({"a": [1, "x"]}, {"a": [1, "x"]}, True),
        ({"a": 1}, {"a": True}, False),
        ({"a": 1}, {"a": 1.0}, False),
        ({"a": [1]}, {"a": [1, 2]}, False),
        ({"a": 1}, {"b": 1}, False),
        ({"a": 1}, {"a": 1, "b": 2}, False),
        ([1], {"a": 1}, False),
        ({"a": float("nan")}, {"a": float("nan")}, True),
        ({"a": "x"}, {"a": "y"}, False),
    ],
)
def test_decoded_documents_are_compared_with_the_type_of_each_scalar(left, right, same):
    assert content._same(left, right) is same


def test_shared_collection_is_repointed_once_and_compares_equal(on):
    raw = (
        f"imports:\n  - {T}\nshared: &s\n  ref: {T}#citizen\nfirst: *s\nsecond: *s\n"
    ).encode()
    assert (
        content.repoint(raw, path=IMPORTER, kind="module", move_map=move_map())
        == (
            f"imports:\n  - {T}/a\n  - {T}/c/6\nshared: &s\n  ref: {T}/a#citizen\n"
            "first: *s\nsecond: *s\n"
        ).encode()
    )


def _owned_record():
    manifest = _owner(
        [
            {"path": OLD, "sha256": _sha(OLD_MODULE)},
            {"path": OLD_TEST, "sha256": _sha(b"- name: old case\n")},
        ]
    )
    base, head = base_files(), head_files()
    base[OWNER] = head[OWNER] = manifest
    record = admit(make_api(base, head))
    assert content.record_issues(record) == []
    return record


@pytest.mark.parametrize(
    "key,value",
    [("coverage", "partial"), ("coverage", "unrelated"), ("signature_verified", True)],
)
def test_record_whose_owner_is_not_exact_and_unverified_is_refused(on, key, value):
    record = _owned_record()
    record["owners"][0][key] = value
    issues = content.record_issues(record)
    assert [str(issue) for issue in issues] == [
        "split admission record has an owner that does not cover exactly the "
        "replaced module, or claims a verified signature"
    ]


def test_old_input_under_the_name_of_a_new_rule_is_not_that_rule(on):
    """``reads`` is the same text on both sides, with two meanings: the old
    rule reads an input named ``contiguous_table``; the new rule reads the
    new table of that name. They are not successors."""
    old = OLD_LIMITS + derived("reads", "contiguous_table[household_size] + 0").encode()
    new = (
        NEW_LIMITS
        + derived("reads_new", "contiguous_table[household_size] + 0").encode()
    )
    not_derived(
        old, {A: NEW_CITIZEN, C6: new}, ["limit_165", "limit_165_table", "reads"]
    )


def test_declared_renames_of_three_levels_are_the_map(on):
    """Three levels: the table, the limit over the table, a rule over the limit."""
    old = OLD_LIMITS + derived("twice", "limit_165 * 2").encode()
    new = NEW_LIMITS + derived("double", "contiguous_limit * 2").encode()
    not_derived(
        old, {A: NEW_CITIZEN, C6: new}, ["limit_165", "limit_165_table", "twice"]
    )
    mm = renamed_map(new, old, {**RENAMES, "twice": (C6, "double")})
    assert mm.renames() == {
        "limit_165": "contiguous_limit",
        "limit_165_table": "contiguous_table",
        "twice": "double",
    }


def test_record_that_maps_two_rules_to_one_successor_is_refused(on):
    record = admit()
    record["move_map"]["rules"]["deeming"] = dict(
        record["move_map"]["rules"]["citizen"]
    )
    record["move_map_sha256"] = content.move_map_sha256(record["move_map"])
    assert "maps two rules to one successor" in " ".join(
        str(issue) for issue in content.record_issues(record)
    )


def test_new_input_under_the_name_of_a_lost_old_rule_is_not_that_rule(on):
    """The table has no successor (one value differs), so a rule that reads
    it has none either, also when a new rule has the same text."""
    wrong = NEW_LIMITS.replace(b"          3: 3665\n", b"          3: 3666\n")
    old = OLD_LIMITS + derived("reads", "limit_165_table[1] + 0").encode()
    new = wrong + derived("reads_new", "limit_165_table[1] + 0").encode()
    with pytest.raises(SplitContentError) as caught:
        content.derive_move_map(OLD, old, {A: NEW_CITIZEN, C6: new})
    assert sorted(issue.subject.rule for issue in caught.value.issues) == [
        "limit_165",
        "limit_165_table",
        "reads",
    ]


# --- Review round 2 ------------------------------------------------------------------


@pytest.mark.parametrize(
    "entry",
    [
        "regulations/7-cfr/273/4",
        "regulations/7-cfr/273/4#citizen",
        '"us: regulations/7-cfr/273/4"',
        '"us :regulations/7-cfr/273/4#citizen"',
        "./us/regulations/7-cfr/273/4.yaml",
        "us/regulations/7-cfr/273/4.test.yaml",
        "regulations/7-cfr/273/4.yaml",
    ],
)
def test_import_without_the_country_still_names_the_replaced_module(on, entry):
    raw = f"imports:\n  - {entry}\n".encode()
    issues = content.leftover_reference_issues({"us/statutes/7/2014.yaml": raw}, OLD)
    assert len(issues) == 1 and "names the replaced module" in str(issues[0])
    kept = f"imports:\n  - {entry}\ntarget: {T}#citizen\n".encode()
    _repoint_refused(kept, "cannot be derived", path="us/statutes/7/2014.yaml")


@pytest.mark.parametrize(
    "path,raw",
    [
        # Another country: the name with no country is that country's module.
        ("us-ny/x.yaml", "imports:\n  - regulations/7-cfr/273/4\n"),
        ("us/x.yaml", "imports:\n  - us-ny:regulations/7-cfr/273/4\n"),
        (
            "us/x.yaml",
            "imports:\n  - regulations/7-cfr/273/4/a\n  - regulations/7-cfr/273/40\n",
        ),
        # A program scope entry has no country; the scope reader resolves it.
        (
            "programs/us-az/snap/p.yaml",
            "program: us-az/snap\nscope:\n  state:\n    - regulations/7-cfr/273/4\n",
        ),
    ],
)
def test_name_that_resolves_to_another_module_is_not_a_reference(on, path, raw):
    assert content.leftover_reference_issues({path: raw.encode()}, OLD) == []


def test_program_scopes_that_share_one_list_have_no_derived_repoint(on):
    raw = (
        b"program: us-az/snap\nscope:\n  federal: &a\n"
        b"    - regulations/7-cfr/273/4\n  state: *a\n"
    )
    _repoint_refused(
        raw, "two program scopes share one list", path=PROGRAM, kind="program"
    )
    issues = content.leftover_reference_issues({PROGRAM: raw}, OLD)
    assert len(issues) == 1 and "cannot be read" in str(issues[0])


RENAME_BAD = {
    "rule-of-another-import": (
        f"imports:\n  - {T}\n  - us:other/mod#limit_165\nrules:\n  - name: uses\n"
        "    formula: limit_165 * 2\n"
    ),
    "no-whole-import": (
        f"imports:\n  - us:other/mod\nnote: {T}#citizen\nrules:\n  - name: uses\n"
        "    formula: limit_165 * 2\n"
    ),
    "symbol-import-only": (
        f"imports:\n  - {T}#limit_165\nrules:\n  - name: uses\n"
        "    formula: limit_165 * 2\n"
    ),
    "string-literal": (
        f"imports:\n  - {T}\nrules:\n  - name: uses\n"
        "    formula: 'if kind == \"limit_165\": 1 else: 0'\n"
    ),
    "table-key": f"imports:\n  - {T}\nvalues:\n  limit_165: 3\n",
    "plain-value": f"imports:\n  - {T}\nindexed_by: limit_165\n",
    "division": f"imports:\n  - {T}\nrules:\n  - name: uses\n    formula: 1/limit_165\n",
    "path-like": f"imports:\n  - {T}\nrules:\n  - name: uses\n    formula: x/limit_165#y\n",
}


@pytest.mark.parametrize("name", sorted(RENAME_BAD))
def test_bare_name_that_is_not_a_known_read_has_no_derived_repoint(on, name):
    _repoint_refused(RENAME_BAD[name].encode(), "cannot be derived", mm=renamed_map())


def test_bare_reads_in_a_formula_are_all_rewritten(on):
    raw = (
        f"imports:\n  - {T}\nrules:\n  - name: uses\n"
        "    formula: income-limit_165 + (-limit_165) + limit_165*2 + 'text'\n"
    ).encode()
    assert (
        content.repoint(raw, path=IMPORTER, kind="module", move_map=renamed_map())
        == (
            f"imports:\n  - {T}/a\n  - {T}/c/6\nrules:\n  - name: uses\n"
            "    formula: income-contiguous_limit + (-contiguous_limit) + "
            "contiguous_limit*2 + 'text'\n"
        ).encode()
    )


@pytest.mark.parametrize(
    "old_rows,new_rows",
    [
        # ``1`` and ``"1"`` are two keys; a value differs under the number.
        (
            '          1: 2152\n          "1": 7\n',
            '          1: 9999\n          "1": 7\n',
        ),
        # A number is not the text of a number.
        ("          1: 3665\n", '          1: "3665"\n'),
        ("          1: 3665\n", "          1: 3665.0\n"),
        ("          1: true\n", "          1: 1\n"),
    ],
)
def test_table_under_another_name_is_not_derived_equal_or_not(on, old_rows, new_rows):
    def body(name, rows):
        return (
            f"  - name: {name}\n    kind: parameter\n    versions:\n"
            f"      - effective_from: '2025-10-01'\n        values:\n{rows}"
        )

    old = renamed_module(CITATION, body("old_table", old_rows))
    new = renamed_module(CITATION + "/a", body("new_table", new_rows))
    not_derived(old, {A: new}, ["old_table"])
    same = renamed_module(CITATION + "/a", body("new_table", old_rows))
    not_derived(old, {A: same}, ["old_table"])


def test_name_in_a_string_literal_or_a_table_key_is_not_derived(on):
    old = OLD_LIMITS + derived("label", "\"kind == 'limit_165_table'\"").encode()
    new = NEW_LIMITS + derived("label_new", "\"kind == 'contiguous_table'\"").encode()
    not_derived(
        old, {A: NEW_CITIZEN, C6: new}, ["label", "limit_165", "limit_165_table"]
    )
    old = OLD_LIMITS + table("keyed", {"limit_165_table": 1}).encode()
    new = NEW_LIMITS + table("keyed_new", {"contiguous_table": 1}).encode()
    not_derived(
        old, {A: NEW_CITIZEN, C6: new}, ["keyed", "limit_165", "limit_165_table"]
    )


def _moved_outside(record):
    for item in record["added"]:
        for key in ("path", "companion_path"):
            item[key] = item[key].replace("273/4/", "273/4/../5/")
        item["citation"] = item["citation"].replace("273/4/", "273/4/../5/")
    mm = record["move_map"]
    mm["modules"] = [path.replace("273/4/", "273/4/../5/") for path in mm["modules"]]
    for successor in mm["rules"].values():
        successor["module"] = successor["module"].replace("273/4/", "273/4/../5/")
    mm["inputs"] = {
        name: [path.replace("273/4/", "273/4/../5/") for path in paths]
        for name, paths in mm["inputs"].items()
    }
    record["move_map_sha256"] = content.move_map_sha256(mm)


RECORD_BAD_3 = {
    "added-path-with-dot-segments": (_moved_outside, "is not under"),
    "citation-with-dot-segments": (
        _at(["citation"], "us/regulation/7/273/../273/4"),
        "does not identify its candidate",
    ),
    "replaced-path-not-canonical": (
        _at(["replaced", "path"], "us/regulations/7-cfr/273/./4.yaml"),
        "does not name the replaced module",
    ),
    "dependent-path-not-canonical": (
        _dependent_path("us-ca/../us-ca/regulations/x.yaml"),
        "does not list its dependents",
    ),
    "rule-key-not-an-identifier": (
        _at(["move_map", "rules"], {"a b": {"module": A, "name": "a"}}),
        "has no move map of its split",
    ),
    "input-key-not-an-identifier": (
        _at(["move_map", "inputs"], {"a b": [A]}),
        "has no move map of its split",
    ),
    "ignored-with-other-keys": (
        _at(["ignored_at_position"], [{"coverage": "unrelated", "path": "x"}]),
        "has an owner",
    ),
}


@pytest.mark.parametrize("name", sorted(RECORD_BAD_3))
def test_record_with_a_path_or_name_of_two_spellings_is_refused(on, name):
    tamper, match = RECORD_BAD_3[name]
    record = admit()
    tamper(record)
    issues = content.record_issues(record)
    assert issues and any(match in str(issue) for issue in issues), [
        str(issue) for issue in issues
    ]


def test_hostile_arguments_are_typed_refusals_round_2(on):
    mm = move_map()
    record = admit()
    for call in [
        lambda: content.dependent_issues(mm, [([], "module")], {}, {}),
        lambda: content.repoint(b"x", path="p", kind=[], move_map=mm),
        lambda: content.split_admission_record(
            None, None, scope=None, pins={}, digests={}, move_map=mm
        ),
        lambda: content.derive_move_map(
            OLD, OLD_MODULE, {"us/regulations/7-cfr/273/5.yaml": NEW_A}
        ),
        lambda: content.derive_move_map(OLD, OLD_MODULE, {"zz/q.yaml": NEW_A}),
    ]:
        with pytest.raises(SplitContentError, match="input is malformed"):
            call()
    files = [{"filename": OLD, "status": []}, {"filename": [], "status": "added"}]
    for change_set in (files, [{"filename": OLD, "status": {}}], [[]], [None]):
        issues = content.record_change_set_issues(record, change_set)
        assert issues and {issue.check for issue in issues} == {CHECK_SPLIT_RECORD.id}
    for odd in (object(), {"schema": []}, [record], {**record, "added": [{1: 2}]}):
        issues = content.record_issues(odd)
        assert issues and {issue.check for issue in issues} == {CHECK_SPLIT_RECORD.id}


def test_rule_name_that_is_not_an_identifier_is_refused(on):
    odd = renamed_module(CITATION + "/a", "  - name: 'a b'\n    kind: derived\n")
    with pytest.raises(SplitContentError, match="not an identifier") as caught:
        content.derive_move_map(OLD, OLD_MODULE, {A: odd, C6: NEW_C6})
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)


# --- Review round 3 ------------------------------------------------------------------


def test_new_module_that_still_uses_the_old_name_of_a_renamed_rule_is_refused(on):
    old = (
        OLD_LIMITS
        + derived("twice", "limit_165_table[1] + limit_165_table[2]").encode()
    )
    new = (
        NEW_LIMITS.replace(b"rules:\n", b"inputs:\n  - name: limit_165_table\nrules:\n")
        + derived("double", "contiguous_table[1] + limit_165_table[2]").encode()
    )
    with pytest.raises(SplitContentError, match="still uses limit_165_table") as caught:
        renamed_map(new, old, {**RENAMES, "twice": (C6, "double")})
    typed(caught.value, CHECK_SPLIT_MOVE_MAP)
    assert [issue.subject.module for issue in caught.value.issues] == [C6]


def test_read_of_a_renamed_rule_outside_a_formula_is_refused(on):
    gate = (
        "  - name: {name}\n    kind: derived\n    versions:\n"
        "      - effective_from: '2025-10-01'\n        formula: 1\n"
        "        when: limit_165_table[1] > 0\n"
    )
    old = OLD_LIMITS + gate.format(name="gate").encode()
    new = NEW_LIMITS + gate.format(name="gate2").encode()
    with pytest.raises(SplitContentError, match="still uses limit_165_table"):
        renamed_map(new, old, {**RENAMES, "gate": (C6, "gate2")})


def test_program_scope_that_shares_its_list_with_the_jurisdictions_is_refused(on):
    raw = (
        b"program: us-az/snap\nscope:\n  jurisdictions: &a\n"
        b"    - regulations/7-cfr/273/4\n  federal: *a\n"
    )
    _repoint_refused(
        raw, "two program scopes share one list", path=PROGRAM, kind="program"
    )


@pytest.mark.parametrize(
    "path", ["us/x.yaml", "us-ny/x.yaml", "programs/us-az/snap/p.yaml"]
)
def test_repository_path_with_no_suffix_names_the_replaced_module(on, path):
    raw = b"program: us-az/snap\nnote: us/regulations/7-cfr/273/4\n"
    issues = content.leftover_reference_issues({path: raw}, OLD)
    assert len(issues) == 1 and "names the replaced module" in str(issues[0])
    child = b"program: us-az/snap\nnote: us/regulations/7-cfr/273/4/a us/regulations/7-cfr/273/40\n"
    assert content.leftover_reference_issues({path: child}, OLD) == []


def test_name_after_a_key_in_a_file_that_is_not_yaml_is_a_reference(on):
    raw = b"see: regulations/7-cfr/273/4\n"
    issues = content.leftover_reference_issues({"us/notes.txt": raw}, OLD)
    assert len(issues) == 1 and "names the replaced module" in str(issues[0])
    assert content.leftover_reference_issues({"us-ny/notes.txt": raw}, OLD) == []
    tight = b"see:regulations/7-cfr/273/4\n"
    assert content.leftover_reference_issues({"us/notes.txt": tight}, OLD) == []


def test_record_whose_ignored_manifest_is_not_unrelated_is_refused(on):
    other = ".axiom/encoding-manifests/regulations/7-cfr/273/4.json"
    base, head = base_files(), head_files()
    base[other] = head[other] = _owner(
        [{"path": "us-az/policies/x.yaml", "sha256": "0" * 64}]
    )
    record = admit(make_api(base, head))
    assert content.record_issues(record) == []
    record["ignored_at_position"][0]["coverage"] = "exact"
    assert "has an owner" in str(content.record_issues(record)[0])


def test_jurisdictions_list_that_aliases_a_scope_list_is_refused(on):
    raw = (
        b"program: us-az/snap\nscope:\n  federal: &a\n"
        b"    - regulations/7-cfr/273/4\n  jurisdictions: *a\n"
    )
    _repoint_refused(
        raw, "two program scopes share one list", path=PROGRAM, kind="program"
    )


# --- Waivers of deleted files -----------------------------------------------------------

CHECK_SPLIT_WAIVER = content.CHECK_SPLIT_WAIVER
FP_OLD = "sha256:" + "b7" * 32
FP_OTHER = "sha256:" + "c1" * 32
OTHER = "us/regulations/7-cfr/273/7.yaml"
# The ledger refuses an expiry more than 90 days ahead.
EXPIRES = (datetime.date.today() + datetime.timedelta(days=30)).isoformat()
LATER = (datetime.date.today() + datetime.timedelta(days=60)).isoformat()


def ledger(entries: dict) -> bytes:
    """``{path: {"active": fingerprint, "pending": fingerprint}}`` as ledger bytes."""
    if not entries:
        return b"validate_failures: {}\n"
    lines = ["validate_failures:"]
    for path in sorted(entries):
        lines.append(f'  "{path}":')
        for state in ("active", "pending"):
            if state in entries[path]:
                lines += [
                    f"    {state}:",
                    f'      fingerprint: "{entries[path][state]}"',
                    '      owner: "@owner"',
                    '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"',
                    f'      expires: "{EXPIRES}"',
                ]
    return ("\n".join(lines) + "\n").encode()


BASE_LEDGER = ledger({OLD: {"active": FP_OLD}, OTHER: {"active": FP_OTHER}})
POST_LEDGER = ledger({OTHER: {"active": FP_OTHER}})


def test_deleted_module_with_a_waiver_gets_one_retire_operation(on):
    record = admit()
    assert content.deleted_file_waiver_operations(record, BASE_LEDGER) == [
        {
            "base_fingerprint": FP_OLD,
            "base_outcome": None,
            "operation": "retire",
            "path": OLD,
            "post_fingerprint": None,
            "post_outcome": None,
            "removed_findings": [],
        }
    ]
    assert content.waiver_postimage_issues(record, BASE_LEDGER, POST_LEDGER) == []


def test_deleted_module_with_no_waiver_needs_no_operation(on):
    record = admit()
    assert content.deleted_file_waiver_operations(record, POST_LEDGER) == []
    assert content.waiver_postimage_issues(record, POST_LEDGER, POST_LEDGER) == []


def test_expired_waiver_of_a_deleted_module_is_still_retired(on):
    expired = BASE_LEDGER.replace(EXPIRES.encode(), b"2001-01-01")
    assert expired != BASE_LEDGER
    operations = content.deleted_file_waiver_operations(admit(), expired)
    assert [item["path"] for item in operations] == [OLD]


WAIVER_BAD = {
    "entry-stays": (BASE_LEDGER, BASE_LEDGER, OLD, "its waiver entry stays"),
    "entry-stays-with-another-fingerprint": (
        BASE_LEDGER,
        ledger({OLD: {"active": FP_OTHER}, OTHER: {"active": FP_OTHER}}),
        OLD,
        "its waiver entry stays",
    ),
    "new-module-waived": (
        BASE_LEDGER,
        ledger({A: {"active": FP_OLD}, OTHER: {"active": FP_OTHER}}),
        A,
        "a new module must pass",
    ),
    "waiver-added": (
        BASE_LEDGER,
        ledger(
            {OTHER: {"active": FP_OTHER}, "us/statutes/7/2014.yaml": {"active": FP_OLD}}
        ),
        "us/statutes/7/2014.yaml",
        "a split adds no waiver",
    ),
    "staying-entry-new-fingerprint": (
        BASE_LEDGER,
        ledger({OTHER: {"active": FP_OLD}}),
        OTHER,
        "changes no waiver that stays",
    ),
    "staying-entry-gets-a-pending-record": (
        BASE_LEDGER,
        ledger({OTHER: {"active": FP_OTHER, "pending": FP_OLD}}),
        OTHER,
        "changes no waiver that stays",
    ),
    "staying-entry-new-owner": (
        BASE_LEDGER,
        POST_LEDGER.replace(b"@owner", b"@other"),
        OTHER,
        "changes no waiver that stays",
    ),
    "staying-entry-new-issue": (
        BASE_LEDGER,
        POST_LEDGER.replace(b"issues/1", b"issues/2"),
        OTHER,
        "changes no waiver that stays",
    ),
    "staying-entry-new-expiry": (
        BASE_LEDGER,
        POST_LEDGER.replace(EXPIRES.encode(), LATER.encode()),
        OTHER,
        "changes no waiver that stays",
    ),
    "staying-entry-gone": (
        BASE_LEDGER,
        ledger({}),
        OTHER,
        "retires only the waiver of a file that it deletes",
    ),
    "pending-record": (
        ledger({OLD: {"active": FP_OLD, "pending": FP_OTHER}}),
        ledger({}),
        OLD,
        "has a pending record",
    ),
    "pending-only": (
        ledger({OLD: {"pending": FP_OTHER}}),
        ledger({}),
        OLD,
        "has no active record",
    ),
}


@pytest.mark.parametrize("name", sorted(WAIVER_BAD))
def test_ledger_that_does_not_retire_the_deleted_module_is_refused(on, name):
    base, post, module_path, match = WAIVER_BAD[name]
    issues = content.waiver_postimage_issues(admit(), base, post)
    assert [issue.check for issue in issues] == [CHECK_SPLIT_WAIVER.id]
    assert match in str(issues[0]) and issues[0].subject.module == module_path


@pytest.mark.parametrize("name", ["pending-record", "pending-only"])
def test_retire_is_not_built_for_an_entry_with_a_pending_record(on, name):
    with pytest.raises(SplitContentError, match="retire removes only") as caught:
        content.deleted_file_waiver_operations(admit(), WAIVER_BAD[name][0])
    typed(caught.value, CHECK_SPLIT_WAIVER)


def test_ledger_that_cannot_be_read_is_a_typed_refusal(on):
    record = admit()
    companion_waived = ledger({companion(C6): {"active": FP_OLD}})
    for raw in (
        b"validate_failures: [\n",
        b"other: {}\n",
        b"\xff",
        companion_waived,
        "text",
        None,
    ):
        with pytest.raises(SplitContentError):
            content.deleted_file_waiver_operations(record, raw)
        issues = content.waiver_postimage_issues(record, BASE_LEDGER, raw)
        assert len(issues) == 1 and issues[0].check in {
            CHECK_SPLIT_WAIVER.id,
            CHECK_SPLIT_ADMISSION.id,
        }


def test_waiver_rules_refuse_a_record_that_is_not_valid(on):
    record = admit()
    record["removed"] = [OLD]
    with pytest.raises(SplitContentError) as caught:
        content.deleted_file_waiver_operations(record, BASE_LEDGER)
    typed(caught.value, CHECK_SPLIT_RECORD)
    with pytest.raises(SplitContentError):
        content.waiver_postimage_issues(record, BASE_LEDGER, POST_LEDGER)


# --- A pre-monorepo owner at the historical-root position (gap D1) ------------

HISTORICAL_OWNER = ".axiom/encoding-manifests/regulations/7-cfr/273/4.json"


def _pre_monorepo(citation: str = CITATION) -> bytes:
    """Paths without the jurisdiction, the unit as citation."""
    from tests.test_reviewed_replacement_admission import encode, generated_v1

    return encode(
        generated_v1(citation)
        | {
            "applied_files": [
                {"path": OLD.split("/", 1)[1], "sha256": _sha(OLD_MODULE)},
                {"path": OLD_TEST.split("/", 1)[1], "sha256": "0" * 64},
            ]
        }
    )


def test_split_supersedes_an_exact_pre_monorepo_owner(on):
    manifest = _pre_monorepo()
    base, head = base_files(), head_files()
    base[HISTORICAL_OWNER] = head[HISTORICAL_OWNER] = manifest
    record = admit(make_api(base, head))
    assert [(item["path"], item["coverage"]) for item in record["owners"]] == [
        (HISTORICAL_OWNER, "exact")
    ]
    assert record["ignored_at_position"] == []
    assert content.record_issues(record) == []


@pytest.mark.parametrize("change", ["citation", "rival"])
def test_split_refuses_an_ambiguous_pre_monorepo_owner(on, change):
    base, head = base_files(), head_files()
    manifest = _pre_monorepo(
        "us/regulation/7/273/5" if change == "citation" else CITATION
    )
    base[HISTORICAL_OWNER] = head[HISTORICAL_OWNER] = manifest
    if change == "rival":
        rival = "us-tn/regulations/7-cfr/273/4.yaml"
        base[rival] = head[rival] = b"x\n"
    refused(
        make_api(base, head),
        "names this module only through paths without the jurisdiction",
        CHECK_SPLIT_ADMISSION,
    )
