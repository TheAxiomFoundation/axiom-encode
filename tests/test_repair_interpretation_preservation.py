"""All modules and legal texts here are fictional test data."""

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.proof_validator import (
    _validate_module_interpretations,
    find_interpretation_yaml_issues,
)


def document(entries):
    return f"rules: []\nmodule: {{interpretations: {entries}}}\n"


BASE = document("[{id: a}]")


def overlay(tmp_path, old, new):
    path = tmp_path / "draft.yaml"
    path.write_text(new)
    repairs = evals._recorded_retry_candidate_overlay(
        path, artifact_root=tmp_path, candidate=evals.ValidationRetryCandidate(old)
    )
    return path.read_text(), repairs


@pytest.mark.parametrize("new", ["rules: []", "rules: []\nmodule: {}", document("[]")])
def test_omission(tmp_path, new):
    content, repairs = overlay(tmp_path, BASE, new)
    assert yaml.safe_load(content) == yaml.safe_load(BASE)
    assert repairs == ("interpretation:a",)


@pytest.mark.parametrize(
    "old",
    ["rules: []", "rules: []\nmodule: x", "rules: []\nmodule: {}", document("[]")],
)
def test_no_entries(tmp_path, old):
    assert overlay(tmp_path, old, "{}") == ("rules: []\n", ())


def test_merge_by_id(tmp_path):
    old = """rules: []
module:
  interpretations:
    - id: z
      question: '1e5'
      status: ruled
      ruling: {by: Clerk, date: '2025-01-02', record: docket}
    - {id: a, reading: obsolete}
    - id: b
      status: confirmed
      ruling: {by: Clerk, date: '2025-01-02', record: docket}
      confirmation: {by: Board, date: '2025-02-03', excerpt: Agreed, record: reply}
    - {id: c}
"""
    new = document("[{id: d}, {id: c, repair_remove: true}, {id: a}]")
    assert not find_interpretation_yaml_issues(new)
    content, repairs = overlay(tmp_path, old, new)
    assert not find_interpretation_yaml_issues(content)
    entries = yaml.safe_load(old)["module"]["interpretations"]
    assert yaml.safe_load(content)["module"]["interpretations"] == [
        {"id": "d"},
        {"id": "a"},
        entries[0],
        entries[2],
    ]
    assert repairs == (
        "changed_interpretation:a:None->None",
        "interpretation:z",
        "interpretation:b",
        "removed_interpretation:c",
    )


def test_pipeline_record(tmp_path):
    records = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        overlay(tmp_path, BASE, "{}")
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert records[0]["interpretation_repairs"] == ["interpretation:a"]


def test_record_names_a_changed_status(tmp_path):
    path = tmp_path / "draft.yaml"
    path.write_text(
        document("[{id: a, status: ruled}, {id: b, status: open, reading: y}, {id: c}]")
    )
    old = "inputs: [{name: n}]\n" + document(
        "[{id: a, status: open}, {id: b, status: open, reading: x}, {id: c}, {id: d}]"
    )
    first = {"file": "draft.yaml"}
    records = [first]
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._recorded_retry_candidate_overlay(
            path,
            artifact_root=tmp_path,
            candidate=evals.ValidationRetryCandidate(old, "- {name: x}"),
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert first == {"file": "draft.yaml"}
    by_file = {record["file"]: record for record in records[1:]}
    assert by_file["draft.yaml"]["interpretation_repairs"] == [
        "changed_interpretation:a:open->ruled",
        "changed_interpretation:b:open->open",
        "interpretation:d",
    ]
    assert by_file["draft.yaml"]["count"] == 3  # input n, reading d, test x
    assert "interpretation_repairs" not in by_file["draft.test.yaml"]


def test_record_without_interpretations(tmp_path):
    records = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        overlay(tmp_path, "rules: [{name: r}]", "{}")
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert records and "interpretation_repairs" not in records[0]


def test_remove_last(tmp_path):
    content, repairs = overlay(
        tmp_path, BASE, document("[{id: a, repair_remove: true}]")
    )
    assert yaml.safe_load(content) == {"module": {}, "rules": []}
    assert repairs == ("removed_interpretation:a",)


@pytest.mark.parametrize("marker", ["true, extra: x", "false", "1", "'true'"])
def test_exact_marker(tmp_path, marker):
    with pytest.raises(ValueError, match="only id and repair_remove: true"):
        overlay(tmp_path, BASE, document(f"[{{id: a, repair_remove: {marker}}}]"))


# (earlier list, new list, ids kept, repairs)
UNUSABLE = [
    ("[{}]", "[{id: b}]", ["b"], ("replaced_interpretation:0",)),
    ("[x, {id: a}]", "[{id: b}]", ["b", "a"], None),
    ("[{id: 12}]", "[{id: b}]", ["b"], None),
    ("[{id: 2025-01-02}]", "[{id: b}]", ["b"], None),
    (
        "[{id: a, reading: x}, {id: a, reading: y}, {id: c}]",
        "[{id: a}, {id: b}]",
        ["a", "b", "c"],
        None,
    ),
]


@pytest.mark.parametrize(("old", "new", "kept", "repairs"), UNUSABLE)
def test_corrected_entries_replace_unusable_ones(tmp_path, old, new, kept, repairs):
    candidate = evals.ValidationRetryCandidate(document(old))
    assert evals._repair_overlay_candidate_base_issue(candidate) is None
    content, found = overlay(tmp_path, document(old), document(new))
    entries = yaml.safe_load(content)["module"]["interpretations"]
    assert [entry["id"] for entry in entries] == kept
    assert repairs is None or found == repairs


@pytest.mark.parametrize("old", [case[0] for case in UNUSABLE])
@pytest.mark.parametrize(
    "new",
    [
        "{}",
        document("[]"),
        document("[{id: c}]"),
        document("[{id: z, repair_remove: true}]"),
    ],
)
def test_unusable_entries_are_never_lost_in_silence(tmp_path, old, new):
    old = old.replace("]", ", {id: c}]") if "{id: c}" not in old else old
    with pytest.raises(ValueError, match="send each of them again") as error:
        overlay(tmp_path, document(old), new)
    assert type(error.value) is ValueError


TWICE = "[{id: a, reading: x}, {id: a, reading: y}, {id: c}]"


# (earlier list, new list, ids kept, repairs)
@pytest.mark.parametrize(
    ("old", "new", "kept", "repairs"),
    [
        (
            "[{id: 12}, {id: c}]",
            "[{id: b}, {id: 12, repair_remove: true}]",
            ["b", "c"],
            ("removed_interpretation:12", "interpretation:c"),
        ),
        (
            "[{id: 2025-01-02}]",
            "[{id: '2025-01-02', repair_remove: true}]",
            None,
            ("removed_interpretation:2025-01-02",),
        ),
        (
            TWICE,
            "[{id: a-1}, {id: a-2}, {id: a, repair_remove: true}]",
            ["a-1", "a-2", "c"],
            ("removed_interpretation:a", "interpretation:c"),
        ),
        (
            "[{id: 12}, {}]",
            "[{id: b}, {id: 12, repair_remove: true}]",
            ["b"],
            ("replaced_interpretation:1", "removed_interpretation:12"),
        ),
        ("[{id: [q]}]", "[{id: b}]", ["b"], ("replaced_interpretation:0",)),
        # An equal copy holds no second reading.
        ("[{id: a}, {id: a}]", "[{id: a}]", ["a"], ()),
        ("[{id: a}, {id: a}]", "[]", ["a"], ("interpretation:a",)),
        ("{id: a}", "[]", ["a"], ("interpretation:a",)),
    ],
)
def test_unusable_id_is_removed_with_a_marker(tmp_path, old, new, kept, repairs):
    content, found = overlay(tmp_path, document(old), document(new))
    entries = yaml.safe_load(content)["module"].get("interpretations")
    assert (entries and [entry["id"] for entry in entries]) == kept
    assert found == repairs
    assert "repair_remove" not in content


def test_marker_does_not_stand_for_another_unusable_entry(tmp_path):
    marker = document("[{id: 12, repair_remove: true}]")
    with pytest.raises(ValueError, match="^1 earlier .* send each of them again"):
        overlay(tmp_path, document("[{}, {id: 12}]"), marker)
    named_none = "[{}, {id: None}, {id: None, reading: x}]"
    with pytest.raises(ValueError, match="^1 earlier .* send each of them again"):
        overlay(tmp_path, document(named_none), marker.replace("12", "None"))
    # A single earlier mapping without an id counts as one entry.
    with pytest.raises(ValueError, match="^1 earlier .* send each of them again"):
        overlay(tmp_path, document("{reading: x}"), "{}")
    # A marker with another key or value removes nothing.
    for wrong in ("true, reading: x", "false"):
        new = document(f"[{{id: b}}, {{id: d}}, {{id: a, repair_remove: {wrong}}}]")
        with pytest.raises(ValueError, match="only id and repair_remove: true"):
            overlay(tmp_path, document(TWICE), new)


@pytest.mark.parametrize("empty", ["null", "{}", "[{id: z, repair_remove: true}]"])
def test_earlier_value_without_entries(tmp_path, empty):
    assert overlay(tmp_path, document(empty), BASE)[1] == ()
    assert "z" not in overlay(tmp_path, document(empty), "{}")[0]


def test_refused_id_is_renamed_with_a_marker(tmp_path):
    old = document("[{id: Foo_Bar}, {id: b}]")
    # Without a marker the refused id comes back, and validation names it.
    renamed = overlay(tmp_path, old, document("[{id: foo-bar}]"))
    assert renamed[1] == ("interpretation:Foo_Bar", "interpretation:b")
    marker = document("[{id: foo-bar}, {id: Foo_Bar, repair_remove: true}]")
    content, repairs = overlay(tmp_path, old, marker)
    assert yaml.safe_load(content) == yaml.safe_load(
        document("[{id: foo-bar}, {id: b}]")
    )
    assert repairs == ("interpretation:b", "removed_interpretation:Foo_Bar")


def test_unknown_marker(tmp_path):
    with pytest.raises(ValueError, match="no preserved item"):
        overlay(tmp_path, "rules: []", document("[{id: a, repair_remove: true}]"))


@pytest.mark.parametrize(
    "entries",
    [
        "null",
        "{}",
        "[x]",
        "[{}]",
        "[{id: 12}]",
        "[{id: 2025-01-02}]",
        "[{id: 1e5}]",
        "[{id: a}, {id: a}]",
    ],
)
def test_invalid_list(tmp_path, entries):
    with pytest.raises(ValueError, match="interpretation") as error:
        overlay(tmp_path, BASE, document(entries))
    assert type(error.value) is ValueError
    if "1e5" in entries:
        assert "invalid interpretation syntax" in str(error.value)


def test_invalid_syntax_in_the_earlier_draft(tmp_path):
    with pytest.raises(evals._PreservedRepairOverlayError, match="syntax"):
        overlay(tmp_path, document("[{id: 1e5}]"), BASE)


@pytest.mark.parametrize("deferred", [True, False])
def test_removed_target(tmp_path, deferred):
    old = yaml.safe_load(document("[{id: a, affects: [rate]}]"))
    new = {"module": {}}
    target = {"output": "draft#rate"} if deferred else {"name": "rate"}
    for draft, item in [(old, target), (new, {**target, "repair_remove": True})]:
        if deferred:
            draft["module"]["deferred_outputs"] = [item]
        else:
            draft["rules"] = [item]
    content, _ = overlay(tmp_path, yaml.safe_dump(old), yaml.safe_dump(new))
    issues = _validate_module_interpretations(
        yaml.safe_load(content), source_texts=None
    )
    assert (
        "Interpretation `a` (module.interpretations[0]).affects[0] must name a rule defined in this module."
        in issues
    )


def test_a_reading_may_name_a_removed_input(tmp_path):
    old = """rules: [{name: r, versions: [{formula: net}]}]
inputs: [{name: gross}, {name: net}]
module: {interpretations: [{id: a, reading: Use net and not gross income.}]}
"""
    marker = "inputs: [{name: gross, repair_remove: true}]\n"
    content, repairs = overlay(tmp_path, old, marker)
    assert "interpretation:a" in repairs and "removed_input:gross" in repairs
    assert yaml.safe_load(content)["inputs"] == [{"name": "net"}]
    # The same word in a formula still refuses the removal.
    formula = "rules: [{name: r, versions: [{formula: gross}]}]\n"
    with pytest.raises(ValueError, match="remain referenced: `gross`"):
        overlay(tmp_path, old, marker + formula)
    summary = "module: {summary: Uses gross income.}\n"
    with pytest.raises(ValueError, match="remain referenced: `gross`"):
        overlay(tmp_path, old, marker + summary)
    # A draft without a module mapping is checked too.
    bare = "rules: []\ninputs: [{name: module}]\n"
    marker = marker.replace("gross", "module")
    assert overlay(tmp_path, bare, marker)[1] == ("removed_input:module",)


@pytest.mark.parametrize("module", ["null", "broken"])
def test_nonmapping_cannot_discard_entries(tmp_path, module):
    with pytest.raises(ValueError, match="nonmapping"):
        overlay(tmp_path, BASE, f"module: {module}")


@pytest.mark.parametrize("role", ["replacement_baseline", "rejected"])
def test_prompt(role):
    prompt = evals._format_validation_retry_candidate(
        evals.ValidationRetryCandidate(BASE, context_role=role),
        target_file_name="draft.yaml",
    )
    assert "module.interpretations" in prompt
    assert "`id: <existing id>` and `repair_remove: true`" in prompt
    text = " ".join(prompt.split())
    assert "under the new id and remove the old id" in text
    assert "re-emit or remove an entry that the rule no longer follows" in text
    assert "entry whose `id` is missing, not text or shared by different" in text


def test_tests_only(tmp_path):
    path = tmp_path / "draft.yaml"
    tests = evals._rulespec_test_path(path)
    assert evals._materialize_tests_only_repair_artifact(
        "",
        expected_path=path,
        expected_test_path=tests,
        workspace_root=None,
        artifact_root=tmp_path,
        materialized_paths=None,
        repair_candidate=evals.ValidationRetryCandidate(
            BASE, "- {name: x, output: {}}"
        ),
        required_test_case_contracts=[{"name": "x", "required_output": {"rate": 1}}],
        workspace_artifacts={tests.name: "- {name: x, output: {rate: 1}}"},
    )
    assert path.read_text() == BASE
