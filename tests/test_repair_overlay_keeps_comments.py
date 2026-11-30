"""Repair overlays keep the model's YAML text where they change nothing (#2376).

A replacement re-encode overlays the model's module and companion tests onto
the replacement baseline. The overlay used to write both files back with
``safe_dump_yaml``, which dropped every comment the model wrote and turned
multi-line formulas into escaped one-line strings.
"""

import hashlib
import importlib
import inspect
import itertools
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from axiom_encode import cli
from axiom_encode.generalist_review_record import (
    applied_pair,
    review_evidence_digests,
)
from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness import repair_overlay_text as overlay_text
from axiom_encode.yaml_serialization import safe_dump_yaml

FIXTURES = Path(__file__).parent / "fixtures" / "repair_overlay_comments"
REF = "us-az:policies/section"


def _typed(value: object) -> object:
    """``value`` with every scalar's type, for comparisons the renderer can't skew.

    The renderer's own equality decides what it keeps, so the tests compare
    with this instead: ``1``, ``1.0`` and ``True`` differ, a float compares by
    its exact bits (``0.0`` and ``-0.0`` differ), and mappings ignore order.
    """

    if isinstance(value, dict):
        return (
            "mapping",
            sorted(
                ((repr(_typed(key)), _typed(item)) for key, item in value.items()),
                key=lambda pair: pair[0],
            ),
        )
    if isinstance(value, list):
        return ("sequence", [_typed(item) for item in value])
    if isinstance(value, float):
        return ("float", value.hex())
    return (type(value).__name__, value)


def _same_typed(left: object, right: object) -> bool:
    return _typed(left) == _typed(right)


def _write_pair(root: Path, module_text: str, tests_text: str | None):
    artifact_root = root / "generated"
    rulespec_file = artifact_root / "policies" / "section.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(module_text, encoding="utf-8")
    if tests_text is not None:
        rulespec_file.with_suffix(".test.yaml").write_text(tests_text, encoding="utf-8")
    return artifact_root, rulespec_file


def _run_overlay(root, module_text, tests_text, candidate, *, keep_generated_text):
    artifact_root, rulespec_file = _write_pair(root, module_text, tests_text)
    repairs = evals._overlay_validation_retry_candidate(
        rulespec_file,
        artifact_root=artifact_root,
        candidate=candidate,
        keep_generated_text=keep_generated_text,
    )
    test_file = rulespec_file.with_suffix(".test.yaml")
    return (
        repairs,
        rulespec_file.read_text(encoding="utf-8"),
        test_file.read_text(encoding="utf-8") if test_file.exists() else None,
    )


def _overlay_both(tmp_path, module_text, tests_text, candidate):
    """Run the overlay as it writes now and as it wrote before (full dump)."""

    new = _run_overlay(
        tmp_path / "new", module_text, tests_text, candidate, keep_generated_text=True
    )
    old = _run_overlay(
        tmp_path / "old", module_text, tests_text, candidate, keep_generated_text=False
    )
    # The old writer is exactly today's full dump of the merged value.
    assert old[1] == safe_dump_yaml(
        yaml.safe_load(old[1]), sort_keys=False, allow_unicode=True
    )
    assert new[0] == old[0]
    assert _same_typed(yaml.safe_load(new[1]), yaml.safe_load(old[1]))
    if old[2] is not None:
        assert _same_typed(yaml.safe_load(new[2]), yaml.safe_load(old[2]))
    return new, old


def _comments(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.lstrip().startswith("#")]


def _without(text: str, *blocks: str) -> str:
    for block in blocks:
        assert text.count(block) == 1, block
        text = text.replace(block, "")
    return text


GENERATED_MODULE = """\
format: rulespec/v1
# Every input describes the same coal of the budgetary unit.
module:
  summary: |-
    The cost of coal used as a utility is allowable.

    When coal is used to produce heat, the unit is eligible for SUA.
# Evidence coverage begins with the first full month after the snapshot.
# This date is not a claimed legal commencement.
inputs:
  # Coal used as a utility.
  - name: coal_used_as_utility
    entity: Household
    dtype: Boolean
    period: Month
  # Heat use of that same coal.
  - name: coal_use_is_for_producing_heat  # the heat-use fact
    entity: Household
    dtype: Boolean
    period: Month
rules:
  # Only this source's SUA condition.
  - name: coal_heating_sua_condition
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          coal_used_as_utility
          and coal_use_is_for_producing_heat
"""

# The baseline writes its list without indentation: a restored item moves to
# the model's indentation.
BASELINE_MODULE = """\
format: rulespec/v1
module:
  summary: |-
    The cost of coal used as a utility is allowable.

    When coal is used to produce heat, the unit is eligible for SUA.
inputs:
- name: coal_used_as_utility
  entity: Household
  dtype: Boolean
  period: Month
# The billing fact the baseline carried.
- name: coal_cost_billed_separately_from_rent_or_mortgage
  entity: Household
  dtype: Boolean
  period: Month
- name: coal_use_is_for_producing_heat
  entity: Household
  dtype: Boolean
  period: Month
rules:
- name: coal_heating_sua_condition
  kind: derived
  entity: Household
  dtype: Judgment
  period: Month
  versions:
  - effective_from: '2026-08-01'
    formula: coal_used_as_utility and coal_use_is_for_producing_heat
"""

GENERATED_TESTS = f"""\
# Cases for the SUA condition.
- name: coal_produces_heat
  period: 2026-08
  input:
    {REF}#input.coal_used_as_utility: true
    {REF}#input.coal_use_is_for_producing_heat: true
  output:
    {REF}#coal_heating_sua_condition: holds
"""

BASELINE_TESTS = f"""\
- name: coal_produces_heat
  period: 2026-08
  input:
    {REF}#input.coal_used_as_utility: true
    {REF}#input.coal_use_is_for_producing_heat: true
  output:
    {REF}#coal_heating_sua_condition: holds
# The coal is not used for heat.
- name: coal_not_used_for_heat
  period: 2026-08
  input:
    {REF}#input.coal_used_as_utility: true
    {REF}#input.coal_use_is_for_producing_heat: false
  output:
    {REF}#coal_heating_sua_condition: not_holds
"""


def _baseline(module_text=BASELINE_MODULE, tests_text=BASELINE_TESTS):
    return evals.ValidationRetryCandidate(
        module_text, tests_text, context_role="replacement_baseline"
    )


def test_replacement_overlay_keeps_comments_and_block_scalars_when_restoring(
    tmp_path,
):
    new, old = _overlay_both(tmp_path, GENERATED_MODULE, GENERATED_TESTS, _baseline())
    repairs, module, tests = new

    assert repairs == (
        "input:coal_cost_billed_separately_from_rent_or_mortgage",
        "test:coal_not_used_for_heat",
    )
    # The model's text stays as written. The restored input arrives with its
    # own baseline text and comment, at the model's indentation.
    assert module == GENERATED_MODULE.replace(
        "rules:\n",
        "  # The billing fact the baseline carried.\n"
        "  - name: coal_cost_billed_separately_from_rent_or_mortgage\n"
        "    entity: Household\n"
        "    dtype: Boolean\n"
        "    period: Month\n"
        "rules:\n",
    )
    assert tests == GENERATED_TESTS + (
        "# The coal is not used for heat.\n"
        "- name: coal_not_used_for_heat\n"
        "  period: 2026-08\n"
        "  input:\n"
        f"    {REF}#input.coal_used_as_utility: true\n"
        f"    {REF}#input.coal_use_is_for_producing_heat: false\n"
        "  output:\n"
        f"    {REF}#coal_heating_sua_condition: not_holds\n"
    )
    assert _comments(GENERATED_MODULE) == [
        comment
        for comment in _comments(module)
        if comment != "# The billing fact the baseline carried."
    ]
    assert (
        "        formula: |-\n"
        "          coal_used_as_utility\n"
        "          and coal_use_is_for_producing_heat\n"
    ) in module
    # Before the fix the same overlay wrote no comment and folded the formula
    # into a quoted scalar.
    assert _comments(old[1]) == []
    assert "formula: |-" not in old[1]
    assert "formula: 'coal_used_as_utility\n\n      and" in old[1]


REMOVAL_MODULE = """\
format: rulespec/v1
# Module comment.
inputs:
  - name: coal_used_as_utility
    entity: Household
    dtype: Boolean
    period: Month
  # Repeats coal_used_as_utility; the findings drop it.
  - name: coal_used
    repair_remove: true
  # Heat use of that same coal.
  - name: coal_use_is_for_producing_heat
    entity: Household
    dtype: Boolean
    period: Month
rules:
  - name: coal_heating_sua_condition
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          coal_used_as_utility
          and coal_use_is_for_producing_heat
"""

REMOVAL_BASELINE_MODULE = """\
format: rulespec/v1
inputs:
  - name: coal_used_as_utility
    entity: Household
    dtype: Boolean
    period: Month
  - name: coal_used
    entity: Household
    dtype: Boolean
    period: Month
  - name: coal_use_is_for_producing_heat
    entity: Household
    dtype: Boolean
    period: Month
rules:
  - name: coal_heating_sua_condition
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-08-01'
        formula: coal_used and coal_use_is_for_producing_heat
"""

REMOVAL_TESTS = f"""\
# Heat cases.
- name: coal_produces_heat
  period: 2026-08
  input:
    {REF}#input.coal_used_as_utility: true
    {REF}#input.coal_use_is_for_producing_heat: true
  output:
    {REF}#coal_heating_sua_condition: holds

# Goes with the coal_used input.
- name: coal_not_used
  repair_remove: true
"""

REMOVAL_BASELINE_TESTS = f"""\
- name: coal_produces_heat
  period: 2026-08
  input:
    {REF}#input.coal_used: true
    {REF}#input.coal_use_is_for_producing_heat: true
  output:
    {REF}#coal_heating_sua_condition: holds
- name: coal_not_used
  period: 2026-08
  input:
    {REF}#input.coal_used: false
    {REF}#input.coal_use_is_for_producing_heat: true
  output:
    {REF}#coal_heating_sua_condition: not_holds
"""


def test_replacement_overlay_drops_removal_markers_with_their_comments(tmp_path):
    new, _ = _overlay_both(
        tmp_path,
        REMOVAL_MODULE,
        REMOVAL_TESTS,
        _baseline(REMOVAL_BASELINE_MODULE, REMOVAL_BASELINE_TESTS),
    )
    repairs, module, tests = new

    assert repairs == ("removed_input:coal_used", "removed_test:coal_not_used")
    assert module == _without(
        REMOVAL_MODULE,
        "  # Repeats coal_used_as_utility; the findings drop it.\n"
        "  - name: coal_used\n"
        "    repair_remove: true\n",
    )
    # The blank line above the marker's comment belongs to the kept case.
    assert tests == _without(
        REMOVAL_TESTS,
        "# Goes with the coal_used input.\n- name: coal_not_used\n  repair_remove: true\n",
    )
    assert "repair_remove" not in module + tests


NO_CHANGE_MODULE = """\
format: rulespec/v1
# A module comment.
module:
  summary: >-
    Folded summary text
    on two lines.


inputs:
    # facts
  -   name: coal_used_as_utility   # odd indentation
      entity: Household
      dtype: Boolean
      period: Month
rules:
  - name: coal_utility
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
    - effective_from: '2026-08-01'
      formula: coal_used_as_utility  # one fact
# Trailing comment."""

NO_CHANGE_TESTS = f"""\
-   name: coal_case   # odd indentation
    period: 2026-08
    input:
          {REF}#input.coal_used_as_utility: true   # deeper indentation
    output:
      {REF}#coal_utility: holds
"""


def _no_change_candidate(module_text: str, tests_text: str):
    return _baseline(
        yaml.safe_dump(yaml.safe_load(module_text)),
        yaml.safe_dump(yaml.safe_load(tests_text)),
    )


def test_no_change_overlay_keeps_both_files_byte_for_byte(tmp_path):
    candidate = _no_change_candidate(NO_CHANGE_MODULE, NO_CHANGE_TESTS)
    new, old = _overlay_both(tmp_path, NO_CHANGE_MODULE, NO_CHANGE_TESTS, candidate)

    assert new == ((), NO_CHANGE_MODULE, NO_CHANGE_TESTS)
    assert old[1] != NO_CHANGE_MODULE
    assert old[2] != NO_CHANGE_TESTS


# The same files written with flow collections. Flow text is never reused
# (see test_flow_style_text_is_never_reused), so both get the old dump.
FLOW_NO_CHANGE_MODULE = """\
format: rulespec/v1
# A module comment.
module:
  summary: >-
    Folded summary text
    on two lines.


inputs:   # facts
  - {name: coal_used_as_utility, entity: Household, dtype: Boolean, period: Month}
rules:
  - name: coal_utility
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions: [{effective_from: '2026-08-01', formula: coal_used_as_utility}]
# Trailing comment."""

FLOW_NO_CHANGE_TESTS = f"""\
-   name: coal_case   # odd indentation
    period: 2026-08
    input: {{{REF}#input.coal_used_as_utility: true}}
    output:
      {REF}#coal_utility: holds
"""


@pytest.mark.parametrize(
    "text", [FLOW_NO_CHANGE_MODULE, FLOW_NO_CHANGE_TESTS], ids=["module", "tests"]
)
def test_reuse_check_refuses_flow_text_with_content(text):
    assert overlay_text.yaml12_text_reuse_issue(text) == "non-empty flow collection"


def test_no_change_overlay_writes_flow_text_as_the_old_dump(tmp_path):
    candidate = _no_change_candidate(FLOW_NO_CHANGE_MODULE, FLOW_NO_CHANGE_TESTS)
    new, old = _overlay_both(
        tmp_path, FLOW_NO_CHANGE_MODULE, FLOW_NO_CHANGE_TESTS, candidate
    )

    assert new == old
    assert new[0] == ()
    for text in new[1:]:
        assert text == safe_dump_yaml(
            yaml.safe_load(text), sort_keys=False, allow_unicode=True
        )


FAIL_CLOSED_MODULE = """\
format: rulespec/v1
# A comment only text reuse could keep.
inputs:
  - name: kept_fact
    entity: Household
    dtype: Boolean
    period: Month{extra}
rules:
  - name: result
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          kept_fact
          and restored_fact
"""

FAIL_CLOSED_RESTORED_INPUT = """\
  - name: restored_fact
    entity: Household
    dtype: Boolean
    period: Month
"""

FAIL_CLOSED_FEATURES = {
    "anchor": {"extra": "\n    unit: &household_unit person"},
    "alias": {
        "extra": "\n    unit: &household_unit person\n    label: *household_unit"
    },
    "explicit-tag": {"extra": "\n    label: !!str coal"},
    "merge-key": {"extra": "\n    <<: {label: coal}"},
    "duplicate-key": {"extra": "\n    period: Year"},
    "complex-key": {"extra": "\n    ? label\n    :\n      note: coal"},
    "flow-sequence": {"extra": "\n    labels: [coal, gas]"},
    "flow-plain-colon": {"extra": "\n    labels: {coal:}"},
    "overflow-float": {"extra": "\n    label: 1.0e+400"},
    "directive": {"prefix": "%YAML 1.1\n---\n"},
    "document-end": {"suffix": "...\n"},
    "yaml12-float-string": {"extra": "\n    label: 1e5"},
    "yaml12-octal-string": {"extra": "\n    label: 0o17"},
    "yaml11-bool": {"extra": "\n    label: yes"},
    "yaml11-underscore-int": {"extra": "\n    label: 1_000"},
    "yaml11-leading-zero-int": {"extra": "\n    label: 012"},
    "yaml11-datetime": {"extra": "\n    label: 2026-08-01 10:00:00"},
    "tab-character": {"extra": '\n    label: "coal\tgas"'},
    "nel-character": {"extra": '\n    label: "coal\x85gas"'},
}


def _fail_closed_text(feature: dict, *, with_restored_input: bool) -> str:
    text = FAIL_CLOSED_MODULE.format(extra=feature.get("extra", ""))
    if with_restored_input:
        text = text.replace("rules:\n", FAIL_CLOSED_RESTORED_INPUT + "rules:\n")
    return feature.get("prefix", "") + text + feature.get("suffix", "")


@pytest.mark.parametrize("overlay_changes", [True, False], ids=["restores", "no-op"])
@pytest.mark.parametrize("feature", FAIL_CLOSED_FEATURES, ids=str)
def test_unsafe_generated_text_falls_back_to_the_full_dump(
    tmp_path, feature, overlay_changes
):
    spec = FAIL_CLOSED_FEATURES[feature]
    generated = _fail_closed_text(spec, with_restored_input=not overlay_changes)
    baseline = FAIL_CLOSED_MODULE.format(extra="").replace(
        "rules:\n", FAIL_CLOSED_RESTORED_INPUT + "rules:\n"
    )
    new, old = _overlay_both(tmp_path, generated, None, _baseline(baseline, None))

    assert new[0] == (("input:restored_fact",) if overlay_changes else ())
    assert new[1] == old[1]
    assert new[1] == safe_dump_yaml(
        yaml.safe_load(new[1]), sort_keys=False, allow_unicode=True
    )
    assert overlay_text.yaml12_text_reuse_issue(generated) is not None


def test_flow_style_text_is_never_reused(tmp_path):
    """Non-empty flow collections fall back to the full dump, changed or not.

    libyaml (the rules engine's parser) and YAML 1.2 readers read some flow
    text differently from PyYAML (``{a:}``, ``{b:{c}}``), so no flow collection
    with content is reused.
    """

    baseline = FAIL_CLOSED_MODULE.format(extra="").replace(
        "rules:\n", FAIL_CLOSED_RESTORED_INPUT + "rules:\n"
    )
    for label, source in (
        ("restores", FAIL_CLOSED_MODULE.format(extra="")),
        ("no-op", baseline),
    ):
        generated = yaml.safe_dump(yaml.safe_load(source), default_flow_style=True)
        assert generated.startswith("{")
        new, old = _overlay_both(
            tmp_path / label, generated, None, _baseline(baseline, None)
        )
        assert new[1] == old[1]
        assert overlay_text.yaml12_text_reuse_issue(generated) is not None


REUSE_ISSUE_TEXTS = {
    "anchor": "a: &x 1\n",
    "alias": "a: &x 1\nb: *x\n",
    "explicit-tag": "a: !!str 1\n",
    "non-specific-tag": "a: ! 1\n",
    "merge-key": "a: {b: 1}\nc:\n  <<: {b: 2}\n",
    "duplicate-top-level-key": "a: 1\na: 2\n",
    "duplicate-nested-key": "a:\n  - b: 1\n    b: 2\n",
    "duplicate-key-bool-int": "a:\n  1: x\n  true: y\n",
    "complex-key": "? a\n:\n  b: 1\n",
    "explicit-key-sequence-value": "? a\n: - 1\n",
    "explicit-key-multiline": "? a\n  b\n: 1\n",
    "explicit-key-empty": "?\n: 1\n",
    "explicit-key-no-value": "? a\nb: 1\n",
    "explicit-key-block-scalar": "? |\n  a\n: 1\n",
    "flow-mapping-key": "{a: 1}: 2\n",
    "two-documents": "a: 1\n---\nb: 2\n",
    "directive": "%YAML 1.1\n---\na: 1\n",
    "tag-directive": "%TAG !e! tag:example.com,2000:\n---\na: 1\n",
    "document-end": "a: 1\n...\n",
    "float-string": "a: 1e5\n",
    "octal-string": "a: 0o17\n",
    "hex-int": "a: 0x1F\n",
    "yes-bool": "a: yes\n",
    "underscore-int": "a: 1_000\n",
    "leading-zero-int": "a: 012\n",
    "sexagesimal-int": "a: 1:20\n",
    "underscore-float": "a: 1_0.5\n",
    "nan": "a: .nan\n",
    "overflow-float": "a: 1.0e+400\n",
    "overflow-negative-float": "a: -1.8e+308\n",
    "flow-sequence": "a: [b, c]\n",
    "flow-mapping": "a: {b: 1}\n",
    "flow-plain-key-colon": "k: {a:}\n",
    "flow-plain-key-colon-collection": "k: {b:{c}}\n",
    "flow-sequence-pair": "k: [a:[b]]\n",
    "flow-root": "{a: 1}\n",
    "datetime": "a: 2026-08-01 10:00:00\n",
    "plain-key-float-string": "1e5: a\n",
    "tab": 'a: "x\ty"\n',
    "carriage-return": "a: 1\r\n",
    "next-line": "a: x\x85y\n",
    "line-separator": "a: x\u2028y\n",
    "byte-order-mark": "\ufeffa: 1\n",
    "unparseable": "a: [1\n",
}


@pytest.mark.parametrize("text", REUSE_ISSUE_TEXTS.values(), ids=REUSE_ISSUE_TEXTS)
def test_reuse_check_refuses_each_reader_disagreement(text):
    assert overlay_text.yaml12_text_reuse_issue(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only a comment\n",
        GENERATED_MODULE,
        BASELINE_MODULE,
        GENERATED_TESTS,
        NO_CHANGE_MODULE,
        NO_CHANGE_TESTS,
        "---\na: 1\n",
        "a: 2026-08-01\nb: -3\nc: 1.5\nd: .inf\ne: null\nf: ~\ng:\nh: true\n",
        "a: '1e5'\nb: \"yes\"\nc: |\n  # content, not a comment\n",
        "a: 1.0e+300\nb: -.Inf\nc: 1.0e-400\nd: 1.7976931348623157e+308\n",
        "a: []\nb: {}\n",
        "? a\n: 1\n",
        "? 'a b'\n: |-\n  x\n  y\n",
        "- name: x\n  input:\n    ? " + "k" * 200 + "\n    : false\n",
    ],
)
def test_reuse_check_accepts_text_both_readers_agree_on(text):
    assert overlay_text.yaml12_text_reuse_issue(text) is None


def test_unsafe_baseline_text_is_not_reused_and_the_model_text_is_kept(tmp_path):
    baseline = BASELINE_MODULE.replace(
        "rules:\n- name: coal_heating_sua_condition\n",
        "rules:\n- name: restored_rule\n"
        "  kind: derived\n"
        "  entity: Household\n"
        "  dtype: Judgment\n"
        "  period: Month\n"
        "  label: yes\n"
        "  versions:\n"
        "  - effective_from: '2026-08-01'\n"
        '    formula: "coal_used_as_utility\\nor coal_use_is_for_producing_heat"\n'
        "- name: coal_heating_sua_condition\n",
    )
    assert overlay_text.yaml12_text_reuse_issue(baseline) is not None
    new, old = _overlay_both(
        tmp_path, GENERATED_MODULE, GENERATED_TESTS, _baseline(baseline)
    )
    module = new[1]

    # The model's comments survive; the restored rule and input are written
    # from their values, with a literal block for the multi-line formula, and
    # the YAML 1.1 boolean is written as `true`, as the full dump writes it.
    assert _comments(module) == _comments(GENERATED_MODULE)
    assert (
        "    versions:\n"
        "    - effective_from: '2026-08-01'\n"
        "      formula: |-\n"
        "        coal_used_as_utility\n"
        "        or coal_use_is_for_producing_heat\n"
    ) in module
    assert "\n    label: true\n" in module
    assert "label: yes" not in module
    assert overlay_text.yaml12_text_reuse_issue(module) is None


def test_changed_module_mapping_keeps_unchanged_keys_and_comments(tmp_path):
    generated = """\
format: rulespec/v1
module:
  # Why the summary reads this way.
  summary: |-
    First line.
    Second line.
rules: []
"""
    baseline = """\
format: rulespec/v1
module:
  summary: old
  proof_validation:
    required: true
rules: []
"""
    new, _ = _overlay_both(tmp_path, generated, None, _baseline(baseline, None))

    assert new[0] == ("module:proof_validation.required",)
    assert new[1] == generated.replace(
        "rules: []\n", "  proof_validation:\n    required: true\nrules: []\n"
    )


def _render(value, generated, preserved=None):
    text, reason = overlay_text.render_repair_overlay_yaml_with_reason(
        value, generated_text=generated, preserved_text=preserved
    )
    assert reason is None, reason
    assert _same_typed(yaml.safe_load(text), value)
    assert overlay_text.yaml12_text_reuse_issue(text) is None
    assert overlay_text.line_reader_text_issue(text) is None
    return text


def test_changed_list_item_keeps_its_comments_and_unchanged_keys():
    # Companion cases whose named household members change inside a case:
    # every level is rebuilt key by key.
    generated = f"""\
# Cases for the SUA condition.
-   name: coal_produces_heat   # the first case
    period: 2026-08
    members:
      # The applicant.
      - name: applicant  # head of household
        # Both facts must hold.
        note: |-
          coal used
          and heat
      # A second member.
      - name: spouse
        age: 40
    output:
      {REF}#coal_heating_sua_condition: holds
# Another case.
- name: coal_not_used
  period: 2026-08
"""
    value = yaml.safe_load(generated)
    value[0]["members"][0]["note"] = "coal used\nor heat"
    value[0]["members"][1]["age"] = 41

    text = _render(value, generated)

    # Only the two changed values are written anew; each keeps its comments.
    assert text == generated.replace(
        "          and heat\n", "          or heat\n"
    ).replace("age: 40", "age: 41")


def test_list_items_without_a_name_are_written_whole():
    # Items with no name (rule versions) cannot be matched to the model's, so
    # a changed list of them is dumped; the comments outside it stay.
    generated = """\
format: rulespec/v1
rules:
  # Paragraph two.
  - name: coal_rule   # the rule
    versions:
      # The first version.
      - effective_from: '2026-08-01'
        formula: coal_used
"""
    value = yaml.safe_load(generated)
    value["rules"][0]["versions"][0]["formula"] = "coal_heat"

    text = _render(value, generated)

    assert text == (
        "format: rulespec/v1\n"
        "rules:\n"
        "  # Paragraph two.\n"
        "  - name: coal_rule   # the rule\n"
        "    versions:\n"
        "    - effective_from: '2026-08-01'\n"
        "      formula: coal_heat\n"
    )


def test_changed_list_item_takes_a_restored_key_from_the_preserved_item():
    generated = """\
format: rulespec/v1
inputs:
  # The billing fact.
  - name: coal_billed   # billed
    entity: Household
rules: []
"""
    preserved = """\
format: rulespec/v1
inputs:
- name: coal_billed
  entity: Household
  description: |-
    First line.
    Second line.
rules: []
"""
    value = yaml.safe_load(preserved)

    text = _render(value, generated, preserved)

    assert text == generated.replace(
        "    entity: Household\n",
        "    entity: Household\n"
        "    description: |-\n"
        "      First line.\n"
        "      Second line.\n",
    )


def test_changed_list_item_dumped_whole_keeps_the_comments_around_it():
    # The dropped first key leaves a comment line where the dash would go, so
    # the item is dumped whole; the header above it and the next case stay.
    generated = """\
# Header.
- period: 2026
  # note
  output: x

# Second.
- name: second
  output: y
"""
    value = [{"output": "x"}, {"name": "second", "output": "y"}]

    text = _render(value, generated)

    assert text == generated.replace(
        "- period: 2026\n  # note\n  output: x\n", "- output: x\n"
    )


def test_emptied_mapping_or_list_is_written_in_flow_form():
    # Dropping every key of a block mapping (or every item of a block list)
    # would leave `key:` with no value, which reads as null.
    generated = """\
format: rulespec/v1
# Module note.
module:
  # Summary note.
  summary: x
inputs:
  # The only case input.
  - name: coal_case
    input:
      # The fact.
      coal_used: true
    tags:
      - coal
rules: []
"""
    value = yaml.safe_load(generated)
    value["module"] = {}
    value["inputs"][0]["input"] = {}
    value["inputs"][0]["tags"] = []

    text = _render(value, generated)

    assert text == (
        "format: rulespec/v1\n"
        "# Module note.\n"
        "module: {}\n"
        "inputs:\n"
        "  # The only case input.\n"
        "  - name: coal_case\n"
        "    input: {}\n"
        "    tags: []\n"
        "rules: []\n"
    )


BLOCK_6 = FIXTURES / "az-faa5-utility-block-6"
BLOCK_6_REF = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-6"


def _block_6_generated() -> tuple[str, str]:
    """The baseline edited as the rulespec-us#2669 findings asked."""

    module = (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8")
    tests = (BLOCK_6 / "baseline.test.yaml").read_text(encoding="utf-8")
    edits = [
        (
            "# Both unnumbered paragraphs are encoded; there are no structural branch markers.\n",
            "# Both unnumbered paragraphs are encoded; there are no structural branch markers.\n"
            "# Every input describes the same coal: its use as a utility, how its\n"
            "# cost is billed, and whether it produces heat.\n",
        ),
        (
            "  - name: coal_used\n"
            "    entity: Household\n"
            "    dtype: Boolean\n"
            "    period: Month\n",
            "  - name: coal_used\n    repair_remove: true\n",
        ),
        (
            "  - name: coal_heating_sua_condition\n",
            "  # The SUA output identifies only this source's SUA condition; not_holds\n"
            "  # does not deny SUA through another utility source or SUA condition.\n"
            "  - name: coal_heating_sua_condition\n",
        ),
        (
            "        formula: |-\n          coal_used\n",
            "        formula: |-\n          coal_utility_cost_allowable\n",
        ),
    ]
    for old, new in edits:
        assert module.count(old) == 1, old
        module = module.replace(old, new)
    marker_case = (
        "- name: coal_not_used\n"
        "  period: 2026-08\n"
        "  input:\n"
        f"    {BLOCK_6_REF}#input.coal_used: false\n"
        f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: true\n"
        "  output:\n"
        f"    {BLOCK_6_REF}#coal_heating_sua_condition: not_holds\n"
    )
    assert tests.count(marker_case) == 1
    tests = tests.replace(marker_case, "- name: coal_not_used\n  repair_remove: true\n")
    coal_used = f"    {BLOCK_6_REF}#input.coal_used: true\n"
    assert tests.count(coal_used) == 2
    tests = tests.replace(
        coal_used,
        f"    {BLOCK_6_REF}#input.coal_used_as_utility: true\n"
        f"    {BLOCK_6_REF}#input.coal_cost_billed_separately_from_rent_or_mortgage: true\n"
        f"    {BLOCK_6_REF}#input.coal_cost_itemized_with_rent_or_mortgage: false\n",
    )
    return module, tests


def test_rulespec_us_2669_block_6_replacement_keeps_its_comments(tmp_path):
    baseline = (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (BLOCK_6 / "baseline.test.yaml").read_text(encoding="utf-8")
    generated, generated_tests = _block_6_generated()
    candidate = _baseline(baseline, baseline_tests)
    results = {}
    for label, keep in (("new", True), ("old", False)):
        artifact_root = tmp_path / label
        rulespec_file = (
            artifact_root
            / "policies/des/faa5/na-utility-expenses-and-allowances/block-6.yaml"
        )
        rulespec_file.parent.mkdir(parents=True)
        rulespec_file.write_text(generated, encoding="utf-8")
        test_file = rulespec_file.with_suffix(".test.yaml")
        test_file.write_text(generated_tests, encoding="utf-8")
        repairs = evals._overlay_validation_retry_candidate(
            rulespec_file,
            artifact_root=artifact_root,
            candidate=candidate,
            keep_generated_text=keep,
        )
        results[label] = (
            repairs,
            rulespec_file.read_text(encoding="utf-8"),
            test_file.read_text(encoding="utf-8"),
        )
    repairs, module, tests = results["new"]

    assert repairs == results["old"][0]
    assert repairs == ("removed_input:coal_used", "removed_test:coal_not_used")
    assert module == generated.replace(
        "  - name: coal_used\n    repair_remove: true\n", ""
    )
    assert tests == generated_tests.replace(
        "- name: coal_not_used\n  repair_remove: true\n", ""
    )
    assert _comments(module) == _comments(generated)
    assert len(_comments(module)) == 7
    assert set(_comments(baseline)) <= set(_comments(module))
    assert (
        "        formula: |-\n"
        "          coal_utility_cost_allowable\n"
        "          and coal_use_is_for_producing_heat\n"
    ) in module
    for label in ("module", "tests"):
        index = {"module": 1, "tests": 2}[label]
        assert _same_typed(
            yaml.safe_load(results["new"][index]),
            yaml.safe_load(results["old"][index]),
        ), label
    # The run's applied module: no comment survived the full dump.
    assert _comments(results["old"][1]) == []


BLOCK_11 = FIXTURES / "az-faa5-utility-block-11"


def _block_11_parts() -> tuple[str, str, str, str]:
    """The block-11 baseline as head, notes, ``inputs:`` key and ``rules:`` key."""

    baseline = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    first_note = "# Coverage inventory: no numbered structural markers.\n"
    for marker in (first_note, "\ninputs:\n", "\nrules:\n"):
        assert baseline.count(marker) == 1, marker
    head, rest = baseline.split(first_note)
    notes, rest = rest.split("inputs:\n")
    inputs, rules = rest.split("rules:\n")
    parts = (head, first_note + notes, "inputs:\n" + inputs, "rules:\n" + rules)
    assert "".join(parts) == baseline
    # The nine notes sit directly above `inputs:`.
    assert len(_comments(parts[1])) == 9 == len(parts[1].splitlines())
    return parts


def _edit_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


# The notes the rulespec-us#2668 finding asked the module to carry: it keeps
# the coverage-floor reading (reworded), the one-expense note and the two
# SUA-scope notes, and adds a note on the evaluated expense. It drops the
# coverage inventory and "Earlier coverage is unproven."
BLOCK_11_MODEL_NOTES = """\
# 2026-08-01 is the first full Month evidence coverage floor after the
# authenticated snapshot, not a legal commencement date.
# Each UtilityExpenseComponent represents one expense; its category and
# billing treatment must describe that same expense.
# The heating output identifies this source's SUA condition only.
# not_holds does not deny SUA through another utility source.
# The two fuel-use inputs describe one evaluated gas or propane expense.
"""
BLOCK_11_SUA_RULE = "  - name: gas_or_propane_heating_sua_condition\n"
BLOCK_11_SUA_FORMULA = (
    "        formula: |-\n          budgetary_unit_uses_gas_as_fuel_to_produce_heat\n"
)


def _block_11_model(variant: str) -> str:
    """The model's block-11 replacement: module and rules, no ``inputs:``."""

    head, _, _, rules = _block_11_parts()
    if variant == "finding notes":
        rules = _edit_once(
            rules,
            BLOCK_11_SUA_RULE,
            "  # Paragraph two: the SUA condition for heating fuel.\n"
            + BLOCK_11_SUA_RULE,
        )
        return head + BLOCK_11_MODEL_NOTES + rules
    if variant == "inline comment only":
        rules = _edit_once(
            rules,
            BLOCK_11_SUA_RULE,
            BLOCK_11_SUA_RULE.rstrip("\n") + "  # paragraph two\n",
        )
    elif variant == "block scalar header comment only":
        rules = _edit_once(
            rules,
            BLOCK_11_SUA_FORMULA,
            BLOCK_11_SUA_FORMULA.replace("|-\n", "|-  # paragraph two\n", 1),
        )
    else:
        assert variant == "no comment"
    return head + rules


@pytest.mark.parametrize(
    "variant",
    [
        "finding notes",
        "inline comment only",
        "block scalar header comment only",
        "no comment",
    ],
)
def test_restored_inputs_key_brings_baseline_notes_only_to_a_model_without_comments(
    tmp_path, variant
):
    baseline = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    _, notes, inputs, _ = _block_11_parts()
    generated = _block_11_model(variant)
    new, old = _overlay_both(tmp_path, generated, None, _baseline(baseline, None))
    repairs, module, _ = new

    assert repairs == old[0]
    assert repairs == (
        "input:component_utility_category",
        "input:component_billing_treatment",
        "input:budgetary_unit_uses_gas_as_fuel_to_produce_heat",
        "input:budgetary_unit_uses_propane_as_fuel_to_produce_heat",
    )
    model_wrote_comments = variant != "no comment"
    # The restored `inputs:` key follows the model's last key with its own
    # baseline lines. The notes above it in the baseline come along only when
    # the model wrote no comment of its own.
    assert module == generated + ("" if model_wrote_comments else notes) + inputs
    comment_lines = [
        line for line in module.splitlines() if line.lstrip().startswith("#")
    ]
    assert len(comment_lines) == len(set(comment_lines))
    if model_wrote_comments:
        assert _comments(module) == _comments(generated)
        assert "Coverage inventory" not in module
        assert "is unproven." not in module
    else:
        assert _comments(module) == _comments(notes)
    assert module.count("        formula: |-") == 2
    assert (
        "          budgetary_unit_uses_gas_as_fuel_to_produce_heat\n"
        "          or budgetary_unit_uses_propane_as_fuel_to_produce_heat\n"
    ) in module
    assert _comments(old[1]) == []


@pytest.mark.parametrize(
    ("text", "has_comment"),
    [
        ("a: b\n", False),
        ("# note\na: b\n", True),
        ("a: b  # note\n", True),
        ("a:  # note\n  b: c\n", True),
        ("- a  # note\n", True),
        ("a: [b, c]  # note\n", True),
        ("a:\n  - b\n\n  # trailing note\n", True),
        ("a: |-  # header note\n  text\n", True),
        ("a: >-  # header note\n  text\n", True),
        ("a: |-\n  # block text, not a comment\n  x\n", False),
        ("a: '# quoted, not a comment'\n", False),
        ('a: "x # y"\n', False),
        ("a: b#c\n", False),
        ("a: b\n  c\n", False),
        ("", False),
    ],
)
def test_comment_detection_reads_comments_and_not_scalar_text(text, has_comment):
    assert overlay_text._text_has_comment(text) is has_comment


# --- Differential check over the existing overlay tests ---------------------

_HARVESTED_MODULES = (
    "tests.test_evals",
    "tests.test_canonical_replacement_baseline",
    "tests.test_evals_deferred_repair",
    "tests.test_interpretation_materialization",
    "tests.test_repair_proof_requirement",
    "tests.test_repair_unit_preservation",
)


def _harvested_overlay_tests():
    """Every plain or parametrized test there that reaches the overlay.

    A test qualifies when it calls the overlay or a module helper that does.
    """

    cases = []
    for module_name in _HARVESTED_MODULES:
        module = importlib.import_module(module_name)
        functions = {
            name: function
            for name, function in vars(module).items()
            if inspect.isfunction(function) and function.__module__ == module_name
        }
        callers = ["_overlay_validation_retry_candidate("] + [
            f"{name}("
            for name, function in functions.items()
            if not name.startswith("test_")
            and "_overlay_validation_retry_candidate(" in inspect.getsource(function)
        ]
        for name, function in sorted(functions.items()):
            if not name.startswith("test_") or not any(
                caller in inspect.getsource(function) for caller in callers
            ):
                continue
            marks = getattr(function, "pytestmark", [])
            if any(mark.name != "parametrize" for mark in marks):
                continue
            grids = []
            for mark in marks:
                argnames, argvalues = mark.args[0], mark.args[1]
                names = (
                    [part.strip() for part in argnames.split(",")]
                    if isinstance(argnames, str)
                    else list(argnames)
                )
                values = []
                for value in argvalues:
                    if hasattr(value, "marks") and hasattr(value, "values"):
                        value = value.values
                    elif len(names) == 1:
                        value = (value,)
                    values.append(tuple(value))
                grids.append((names, values))
            parameters = set(inspect.signature(function).parameters)
            if parameters - {"tmp_path"} - {n for names, _ in grids for n in names}:
                continue
            for index, combination in enumerate(
                itertools.product(*(values for _, values in grids))
            ):
                kwargs = {}
                for (names, _), value in zip(grids, combination):
                    kwargs.update(zip(names, value))
                cases.append(
                    pytest.param(
                        function,
                        kwargs,
                        id=f"{module_name.rsplit('.', 1)[-1]}::{name}[{index}]",
                    )
                )
    return cases


HARVESTED_OVERLAY_TESTS = _harvested_overlay_tests()


def test_differential_harvest_reaches_the_existing_overlay_tests():
    assert len(HARVESTED_OVERLAY_TESTS) >= 25


def _outcome(function, rulespec_file, artifact_root, candidate, prefix, keep):
    test_file = evals._rulespec_test_path(rulespec_file)
    try:
        result = function(
            rulespec_file,
            artifact_root=artifact_root,
            candidate=candidate,
            target_ref_prefix=prefix,
            keep_generated_text=keep,
        )
        error = None
    except Exception as exc:  # compared, then re-raised below
        result, error = None, exc
    texts = tuple(
        path.read_text(encoding="utf-8") if path.exists() else None
        for path in (rulespec_file, test_file)
    )
    return result, error, texts


@pytest.mark.parametrize(("function", "kwargs"), HARVESTED_OVERLAY_TESTS)
def test_existing_overlay_tests_load_the_same_as_the_full_dump(
    tmp_path, monkeypatch, function, kwargs
):
    original = evals._overlay_validation_retry_candidate
    calls = []

    def differential(
        rulespec_file,
        *,
        artifact_root,
        candidate,
        target_ref_prefix=None,
        keep_generated_text=True,
    ):
        rulespec_file, artifact_root = Path(rulespec_file), Path(artifact_root)
        scratch = tmp_path / f"full-dump-{len(calls)}"
        old_file = scratch / rulespec_file.relative_to(artifact_root)
        old_file.parent.mkdir(parents=True)
        for source, target in (
            (rulespec_file, old_file),
            (
                evals._rulespec_test_path(rulespec_file),
                evals._rulespec_test_path(old_file),
            ),
        ):
            if source.exists():
                shutil.copyfile(source, target)
        old = _outcome(original, old_file, scratch, candidate, target_ref_prefix, False)
        new = _outcome(
            original,
            rulespec_file,
            artifact_root,
            candidate,
            target_ref_prefix,
            keep_generated_text,
        )
        calls.append((old, new))
        if old[1] is not None or new[1] is not None:
            assert type(old[1]) is type(new[1]) and str(old[1]) == str(new[1])
            raise new[1]
        assert new[0] == old[0]
        for old_text, new_text in zip(old[2], new[2]):
            assert (old_text is None) == (new_text is None)
            if old_text is not None:
                assert _same_typed(yaml.safe_load(new_text), yaml.safe_load(old_text))
        return new[0]

    monkeypatch.setattr(evals, "_overlay_validation_retry_candidate", differential)
    for module_name in _HARVESTED_MODULES:
        module = importlib.import_module(module_name)
        if getattr(module, "_overlay_validation_retry_candidate", None) is original:
            monkeypatch.setattr(
                module, "_overlay_validation_retry_candidate", differential
            )

    case_root = tmp_path / "case"
    case_root.mkdir()
    if "tmp_path" in inspect.signature(function).parameters:
        kwargs = {**kwargs, "tmp_path": case_root}
    function(**kwargs)
    assert calls


# --- Property: random named lists keep their items' comments ---------------

_NAMES = [f"fact_{index}" for index in range(7)]
KEY_NOTE = "# preserved note above the inputs key"


@st.composite
def _overlay_documents(draw):
    preserved_names = draw(st.lists(st.sampled_from(_NAMES), unique=True, max_size=5))
    removed = draw(
        st.lists(st.sampled_from(preserved_names), unique=True)
        if preserved_names
        else st.just([])
    )
    kept = [
        name
        for name in draw(st.lists(st.sampled_from(_NAMES), unique=True, max_size=5))
        if name not in removed
    ]
    order = draw(st.permutations(kept + removed))

    def item_lines(name, column, origin, *, marker=False):
        pad = " " * column
        lines = []
        if draw(st.booleans()):
            lines.append(f"{pad}# {origin} note on {name}")
        if marker:
            return lines + [f"{pad}- name: {name}", f"{pad}  repair_remove: true"]
        lines += [f"{pad}- name: {name}", f"{pad}  entity: Household"]
        if draw(st.booleans()):
            lines += [
                f"{pad}  description: |-",
                f"{pad}    # {origin} text, not a comment",
                f"{pad}    second line for {origin}",
            ]
        if draw(st.booleans()):
            lines.append("")
        return lines

    # A model that keeps no input may leave out the whole `inputs:` key.
    omit_inputs = not order and draw(st.booleans())
    module_comment = draw(st.booleans())
    generated_lines = ["format: rulespec/v1"]
    if module_comment:
        generated_lines.append("# generated module comment")
    if not omit_inputs:
        generated_lines.append("inputs:")
        for name in order:
            generated_lines += item_lines(name, 2, "generated", marker=name in removed)
        if not order:
            generated_lines[-1] = "inputs: []"
    generated_lines += ["rules: []"]
    preserved_column = draw(st.sampled_from([0, 2, 4]))
    preserved_lines = ["format: rulespec/v1"]
    if draw(st.booleans()):
        preserved_lines.append(KEY_NOTE)
    preserved_lines.append("inputs:")
    for name in preserved_names:
        preserved_lines += item_lines(name, preserved_column, "preserved")
    if not preserved_names:
        preserved_lines[-1] = "inputs: []"
    preserved_lines += ["rules: []"]
    return (
        "\n".join(generated_lines) + "\n",
        "\n".join(preserved_lines) + "\n",
        set(kept),
        set(removed),
        set(preserved_names) - set(kept) - set(removed),
        omit_inputs,
        preserved_names[0] if preserved_names else None,
    )


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(documents=_overlay_documents())
# The whole `inputs:` key restored to a model that wrote a comment: the note
# heading the list stays out, the next item's note returns.
@example(
    documents=(
        "format: rulespec/v1\n# generated module comment\nrules: []\n",
        "format: rulespec/v1\ninputs:\n"
        "  # preserved note on fact_0\n  - name: fact_0\n    entity: Household\n"
        "  # preserved note on fact_1\n  - name: fact_1\n    entity: Household\n"
        "rules: []\n",
        set(),
        set(),
        {"fact_0", "fact_1"},
        True,
        "fact_0",
    )
)
# The merge drops the model's empty `inputs:`, and the comment directly above
# it goes with it.
@example(
    documents=(
        "format: rulespec/v1\n# generated module comment\ninputs: []\nrules: []\n",
        "format: rulespec/v1\ninputs: []\nrules: []\n",
        set(),
        set(),
        set(),
        False,
        None,
    )
)
def test_random_named_lists_keep_every_kept_and_restored_comment(tmp_path, documents):
    generated, preserved, kept, removed, restored, omit_inputs, first = documents
    root = Path(tempfile.mkdtemp(dir=tmp_path, prefix="example-"))
    new, old = _overlay_both(root, generated, None, _baseline(preserved, None))
    module = new[1]
    for name in kept:
        note = f"# generated note on {name}"
        assert (note in generated) == (note in module)
    for name in removed:
        assert f"# generated note on {name}" not in module
    assert "repair_remove" not in module
    # A restored `inputs:` key brings the note above it only to a model that
    # wrote no comment; the description text is block content, not a comment.
    model_wrote_comments = (
        "# generated module comment" in generated or "# generated note on" in generated
    )
    for name in restored:
        note = f"# preserved note on {name}"
        # The note above the first preserved item heads the list: it returns
        # (at the top of the list) only to a model that wrote no comment, also
        # when the whole `inputs:` key comes back.
        heads_the_list = name == first
        assert (note in module) == (
            note in preserved and not (heads_the_list and model_wrote_comments)
        )
    assert (KEY_NOTE in module) == (
        KEY_NOTE in preserved
        and omit_inputs
        and bool(restored)
        and not model_wrote_comments
    )
    assert len([line for line in module.splitlines() if line == KEY_NOTE]) <= 1
    # No fallback: the full dump would have dropped this comment. It sits
    # directly above `inputs:` when the model writes that key, so it leaves
    # with the key when the merged value has no `inputs` (see
    # test_a_removed_key_takes_the_comment_lines_directly_above_it).
    key_below_kept = omit_inputs or "inputs" in yaml.safe_load(old[1])
    assert ("# generated module comment" in module) == (
        "# generated module comment" in generated and key_below_kept
    )


# --- A restored first item does not bring its list's header ----------------

CA_321 = FIXTURES / "ca-mpp-63-410-321"
CA_321_MODULE = "format: rulespec/v1\nrules: []\n"


def _ca_321_parts() -> tuple[str, str, str, str]:
    """The CA 63-410.321 tests as baseline, header, first case and the rest."""

    baseline = (CA_321 / "baseline.test.yaml").read_text(encoding="utf-8")
    first_start = "- name: person_under_18\n"
    second_start = "- name: person_50_or_over\n"
    header, rest = baseline.split(first_start)
    first_body, others = rest.split(second_start)
    first_case, others = first_start + first_body, second_start + others
    assert header + first_case + others == baseline
    # The 11 header lines sit directly above the first case: its lead.
    assert len(_comments(header)) == 11 == len(header.splitlines())
    return baseline, header, first_case, others


CA_321_REWRITTEN_HEADER = (
    "# MPP 63-410.321 is superseded from September 2023; these cases run in\n"
    "# May 2023, before the FRA's enactment.\n"
)


@pytest.mark.parametrize("header_variant", ["kept", "rewritten", "absent"])
def test_restored_first_case_does_not_bring_the_file_header(tmp_path, header_variant):
    baseline, header, first_case, others = _ca_321_parts()
    model_header = {
        "kept": header,
        "rewritten": CA_321_REWRITTEN_HEADER,
        "absent": "",
    }[header_variant]
    generated = model_header + others
    new, old = _overlay_both(
        tmp_path, CA_321_MODULE, generated, _baseline(CA_321_MODULE, baseline)
    )
    repairs, _, tests = new

    assert repairs == old[0] == ("test:person_under_18",)
    if header_variant == "absent":
        # A model that wrote no comment gets the header back where it was: at
        # the top of the list, not above the restored case at its end.
        assert tests == header + others + first_case
    else:
        # The model chose its header; the old one is not appended again.
        assert tests == generated + first_case
    for line in header.splitlines():
        assert tests.count(line + "\n") == (
            1 if header_variant in ("kept", "absent") else 0
        ), line
    assert _comments(old[2]) == []


SECTION_NOTE = "  # Each input describes the same coal of the budgetary unit.\n"


def test_restored_first_input_does_not_duplicate_a_section_note(tmp_path):
    # Block 6's layout with a note directly under `inputs:`: the model keeps
    # the note and leaves out the first input, which the overlay restores.
    baseline = (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8")
    first_input = (
        "  - name: coal_used_as_utility\n"
        "    entity: Household\n"
        "    dtype: Boolean\n"
        "    period: Month\n"
    )
    noted = _edit_once(
        baseline, "inputs:\n" + first_input, "inputs:\n" + SECTION_NOTE + first_input
    )
    generated = _edit_once(noted, first_input, "")
    new, old = _overlay_both(tmp_path, generated, None, _baseline(noted, None))
    repairs, module, _ = new

    assert repairs == old[0] == ("input:coal_used_as_utility",)
    assert module.count(SECTION_NOTE) == 1
    assert module == _edit_once(generated, "rules:\n", first_input + "rules:\n")


def test_restored_item_does_not_repeat_a_comment_block_the_model_holds(tmp_path):
    note = "# The coal is not used for heat.\n"
    generated = GENERATED_TESTS.replace(
        "- name: coal_produces_heat\n", note + "- name: coal_produces_heat\n"
    )
    new, old = _overlay_both(
        tmp_path,
        GENERATED_MODULE,
        generated,
        _baseline(GENERATED_MODULE, BASELINE_TESTS),
    )
    repairs, _, tests = new

    assert repairs == old[0] == ("test:coal_not_used_for_heat",)
    assert tests.count(note) == 1
    assert tests.startswith(generated)


# --- Long keys, explicit keys and keep-chomped strings ---------------------


def test_dumped_parts_keep_long_keys_on_one_line():
    key = (
        "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-11#input."
        + ("budgetary_unit_uses_propane_as_fuel_to_produce_heat")
    )
    # PyYAML counts the key's implicit `!!str` tag toward its 128 limit.
    assert len(key) + len("!!str") >= 128
    lines = overlay_text._dump_lines([{"name": "case", "input": {key: False}}], 0)

    assert lines == ["- name: case", "  input:", f"    {key}: false"]
    # The plain dumper writes the same key as an explicit `?` key.
    assert "? " + key in safe_dump_yaml({key: False})


def test_keep_chomped_string_does_not_end_the_document():
    lines = overlay_text._dump_lines(
        [{"name": "b_in", "description": "first line\n\n"}], 2
    )

    assert "..." not in [line.strip() for line in lines]
    assert lines == ["  - name: b_in", "    description: |+", "      first line", ""]


def test_restored_keep_chomped_input_keeps_the_model_comments(tmp_path):
    # The preserved text holds a plain `1e5`, so the restored input is dumped;
    # its last string ends in a blank line, which PyYAML closes with `...`.
    generated = FAIL_CLOSED_MODULE.format(extra="")
    baseline = FAIL_CLOSED_MODULE.format(extra="").replace(
        "rules:\n",
        "  - name: restored_fact\n"
        "    entity: Household\n"
        "    label: 1e5\n"
        '    description: "first line\\n\\n"\n'
        "rules:\n",
    )
    new, old = _overlay_both(tmp_path, generated, None, _baseline(baseline, None))
    repairs, module, _ = new

    assert repairs == old[0] == ("input:restored_fact",)
    assert _comments(module) == _comments(generated)
    assert "description: |+\n" in module
    assert yaml.safe_load(module)["inputs"][1]["description"] == "first line\n\n"


BLOCK_11_REF = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-11"


def _block_11_tests(layout: str) -> str:
    """Block 11's tests with a header comment, in the baseline's layout or not."""

    tests = (BLOCK_11 / "baseline.test.yaml").read_text(encoding="utf-8")
    assert tests.count("? ") == 3
    if layout == "plain keys":
        tests = tests.replace("    ? ", "    ").replace("\n    : ", ": ")
        assert "? " not in tests
    return "# Cases for block 11: each one evaluates a single expense.\n" + tests


@pytest.mark.parametrize("layout", ["explicit keys", "plain keys"])
def test_block_11_tests_with_long_keys_keep_their_comments(tmp_path, layout):
    module = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (BLOCK_11 / "baseline.test.yaml").read_text(encoding="utf-8")
    full = _block_11_tests(layout)
    omitted = "- name: propane_used_to_produce_heat\n  period: 2026-08\n  input:\n"
    start = full.index(omitted)
    end = full.index("- name: ", start + 1)
    generated = full[:start] + full[end:]
    new, old = _overlay_both(
        tmp_path, module, generated, _baseline(module, baseline_tests)
    )
    repairs, _, tests = new

    assert repairs == old[0] == ("test:propane_used_to_produce_heat",)
    assert tests.startswith(generated)
    assert _comments(tests) == _comments(generated)
    assert _comments(old[2]) == []


# --- Test materialization keeps the model's text ----------------------------


def test_test_period_normalizer_returns_unchanged_text_as_written():
    assert evals._normalize_test_periods_to_effective_dates(GENERATED_TESTS) == (
        GENERATED_TESTS
    )


def test_test_period_normalizer_changes_only_the_values_it_normalizes():
    generated = GENERATED_TESTS.replace(
        "  output:\n", f"  output:\n    {REF}#coal_cost: 1,234  # thousands\n"
    )
    old = (
        safe_dump_yaml(
            yaml.safe_load(generated.replace("1,234", "1234")), sort_keys=False
        ).strip()
        + "\n"
    )

    normalized = evals._normalize_test_periods_to_effective_dates(generated)

    # The changed case is the first: it keeps the file header above it and
    # the comment after the value written anew.
    assert normalized == generated.replace("1,234  # thousands", "1234  # thousands")
    assert _same_typed(yaml.safe_load(normalized), yaml.safe_load(old))
    assert _comments(normalized) == _comments(GENERATED_TESTS)


# A monthly module; its effective date turns an annual test period into the
# effective month.
MONTHLY_MODULE = GENERATED_MODULE
ANNUAL_PERIOD_TESTS = f"""\
# Cases for the SUA condition.
# Written with an annual period; the module is monthly.
-   name: coal_produces_heat   # first case
    period: 2026  # annual
    input:
      # The coal is a utility and produces heat.
      {REF}#input.coal_used_as_utility: true
      {REF}#input.coal_use_is_for_producing_heat: true  # heat
    output:
      {REF}#coal_heating_sua_condition: holds

# The coal is not used for heat.
- name: coal_not_used_for_heat
  period: 2026  # annual too
  input:
    {REF}#input.coal_used_as_utility: true
    {REF}#input.coal_use_is_for_producing_heat: false
  output:
    {REF}#coal_heating_sua_condition: not_holds
# A case already monthly.
- name: coal_not_used
  period: 2026-08
  input:
    {REF}#input.coal_used_as_utility: false
  output:
    {REF}#coal_heating_sua_condition: not_holds
"""


def test_test_period_normalizer_keeps_every_comment_of_a_changed_case():
    normalized = evals._normalize_test_periods_to_effective_dates(
        ANNUAL_PERIOD_TESTS, rulespec_content=MONTHLY_MODULE
    )

    # Only the two period values change; every comment stays where it was.
    assert normalized == ANNUAL_PERIOD_TESTS.replace(
        "period: 2026  #", "period: 2026-08  #"
    )
    assert [case["period"] for case in yaml.safe_load(normalized)] == ["2026-08"] * 3
    assert overlay_text.yaml12_text_reuse_issue(normalized) is None


# A source text with one money amount on one line: the companion tests go
# through the single-amount normalizer, which drops alternate-branch cases.
SINGLE_AMOUNT_SOURCE = "The coal allowance is $350 per month.\n"
SINGLE_AMOUNT_MODULE = """\
format: rulespec/v1
rules:
  - name: coal_allowance
    kind: parameter
    entity: Household
    dtype: Money
    period: Year
    versions:
      - effective_from: '2026-08-01'
        formula: 350
"""
SINGLE_AMOUNT_TESTS = f"""\
# Cases for the coal allowance.
- name: coal_allowance_amount
  # The allowance is one amount.
  period: 2026  # the year of the effective date
  output:
    {REF}#coal_allowance: 350  # dollars a month
    {REF}#coal_allowance_label: coal
# Not in the source: an alternate amount.
- name: alternate_branch_amount
  period: 2027
  output:
    {REF}#coal_allowance: 0
"""


def test_single_amount_test_normalizer_keeps_the_model_comments():
    assert evals._is_single_amount_table_slice(SINGLE_AMOUNT_SOURCE)
    normalized = evals._normalize_single_amount_row_test_content(
        SINGLE_AMOUNT_TESTS,
        rulespec_content=SINGLE_AMOUNT_MODULE,
        source_text=SINGLE_AMOUNT_SOURCE,
    )

    # The alternate case goes with its comment, the annual period becomes
    # the effective date, and the non-numeric output goes; the rest is the
    # model's text.
    assert normalized == (
        "# Cases for the coal allowance.\n"
        "- name: coal_allowance_amount\n"
        "  # The allowance is one amount.\n"
        "  period: '2026-08-01'  # the year of the effective date\n"
        "  output:\n"
        f"    {REF}#coal_allowance: 350  # dollars a month\n"
    )
    expected = [
        {
            "name": "coal_allowance_amount",
            "period": "2026-08-01",
            "output": {f"{REF}#coal_allowance": 350},
        }
    ]
    assert _same_typed(yaml.safe_load(normalized), expected)
    # Text the overlay's checks refuse (a plain `1e5`) still gets the old dump.
    refused = SINGLE_AMOUNT_TESTS.replace("period: 2027", "period: 2027\n  label: 1e5")
    assert evals._normalize_single_amount_row_test_content(
        refused,
        rulespec_content=SINGLE_AMOUNT_MODULE,
        source_text=SINGLE_AMOUNT_SOURCE,
    ) == (safe_dump_yaml(expected, sort_keys=False).strip() + "\n")


@pytest.mark.parametrize(
    "generated",
    [
        "tests:\n"
        + "".join("  " + line + "\n" for line in GENERATED_TESTS.splitlines()),
        GENERATED_TESTS.replace("period: 2026-08", "period: 2026-08\n  label: 1e5"),
    ],
    ids=["tests-wrapper", "yaml12-float-string"],
)
def test_test_period_normalizer_writes_the_old_dump_when_text_cannot_be_kept(
    generated,
):
    cases = evals._coerce_test_payload_to_case_list(yaml.safe_load(generated))
    old = safe_dump_yaml(cases, sort_keys=False).strip() + "\n"

    assert evals._normalize_test_periods_to_effective_dates(generated) == old


# --- End to end: what encode --apply writes keeps the model's text ----------

AZ_FAA5 = "us-az/policies/des/faa5/na-utility-expenses-and-allowances"


def _e2e_block_6() -> tuple[str, str, str, str]:
    module, tests = _block_6_generated()
    tests = (
        "# Cases for block 6: each case is one budgetary unit's coal.\n"
        + _edit_once(
            tests,
            f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: false\n",
            f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: false  # not for heat\n",
        )
    )
    return "block-6", module, tests, BLOCK_6


BLOCK_6_FIRST_CASE = "- name: separately_billed_coal_utility_cost\n  period: 2026-08\n"


def _e2e_block_6_annual_period() -> tuple[str, str, str, str]:
    """Block 6 with the first case written with an annual period.

    Materialization turns ``2026`` into the module's effective month, so that
    case changes; its comments, the file header above it and the rest stay.
    """

    block, module, tests, fixtures = _e2e_block_6()
    tests = _edit_once(
        tests,
        BLOCK_6_FIRST_CASE + "  input:\n",
        "- name: separately_billed_coal_utility_cost\n"
        "  period: 2026  # annual\n"
        "  input:\n"
        "    # Coal is a utility billed apart from the housing payment.\n",
    )
    return block, module, tests, fixtures


def _e2e_block_11(layout: str) -> tuple[str, str, str, str]:
    tests = _block_11_tests(layout)
    if layout == "plain keys":
        # The model leaves out an unchanged case; the overlay restores it.
        start = tests.index("- name: gas_itemized_with_rent_or_mortgage\n")
        end = tests.index("- name: ", start + 1)
        tests = tests[:start] + tests[end:]
    return "block-11", _block_11_model("finding notes"), tests, BLOCK_11


def _encode_apply_writes(
    root: Path,
    block: str,
    module: str,
    tests: str,
    fixtures: Path,
    *,
    keep: bool,
    source_text: str | None = None,
):
    """Model workspace files through materialization, overlay and both stamps.

    The steps ``encode --apply`` takes: the eval materializes the model's
    workspace files (normalizing the companion test periods), overlays them on
    the replacement baseline and reviews the result; overlay validation stamps
    the module and undoes non-ASCII escapes, recording the bytes; apply
    stamps again and refuses unless the bytes are unchanged.
    """

    baseline = (fixtures / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (fixtures / "baseline.test.yaml").read_text(encoding="utf-8")
    attestation = json.loads((fixtures / "source_attestation.json").read_text())
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    (workspace / f"{block}.yaml").write_text(module, encoding="utf-8")
    (workspace / f"{block}.test.yaml").write_text(tests, encoding="utf-8")
    artifact_root = root / "artifacts"
    output = artifact_root / AZ_FAA5 / f"{block}.yaml"
    output.parent.mkdir(parents=True)
    companion = output.with_suffix(".test.yaml")
    if source_text is None:
        source_text = yaml.safe_load(baseline)["module"]["summary"] + "\n"
    assert evals._materialize_eval_artifact(
        "",
        output,
        source_text=source_text,
        workspace_root=workspace,
        artifact_root=artifact_root,
        materialized_paths=set(),
    )
    materialized = (output.read_bytes(), companion.read_bytes())
    repairs = evals._overlay_validation_retry_candidate(
        output,
        artifact_root=artifact_root,
        candidate=evals.ValidationRetryCandidate(
            baseline, baseline_tests, context_role="replacement_baseline"
        ),
        keep_generated_text=keep,
    )
    reviewed = (output.read_bytes(), companion.read_bytes())
    result = SimpleNamespace(backend="codex")
    with patch.object(
        cli, "_generated_result_source_attestation", return_value=attestation
    ):
        cli._stamp_generated_source_attestation_for_apply(result, output)
        for path in (output, companion):
            cli._rewrite_generated_yaml_without_non_ascii_escapes(
                path, contained_in=artifact_root
            )
        validated = (output.read_bytes(), companion.read_bytes())
        cli._stamp_generated_source_attestation_for_apply(result, output)
        applied = (output.read_bytes(), companion.read_bytes())
        # A tests-only repair later holds the applied module to its digest and
        # stamps it again.
        setattr(
            result,
            cli._IMMUTABLE_RULESPEC_SHA256_ATTR,
            hashlib.sha256(applied[0]).hexdigest(),
        )
        cli._stamp_generated_source_attestation_for_apply(result, output)
        immutable_issue = cli._immutable_rulespec_digest_issue(result, output)
    return {
        "attestation": attestation,
        "materialized": materialized,
        "repairs": repairs,
        "reviewed": reviewed,
        "validated": validated,
        "applied": applied,
        "immutable_issue": immutable_issue,
    }


@pytest.mark.parametrize(
    "case",
    [
        "block-6",
        "block-6 annual period",
        "block-6 single-amount source",
        "block-11 explicit keys",
        "block-11 plain keys",
    ],
)
def test_encode_apply_keeps_the_model_comments_and_block_formulas(tmp_path, case):
    source_text = None
    if case == "block-6 annual period":
        block, module, tests, fixtures = _e2e_block_6_annual_period()
    elif case.startswith("block-6"):
        block, module, tests, fixtures = _e2e_block_6()
        if case == "block-6 single-amount source":
            # One money amount on one line: the companion tests go through
            # the single-amount normalizer instead of the period normalizer.
            source_text = SINGLE_AMOUNT_SOURCE
            assert evals._is_single_amount_table_slice(source_text)
    else:
        block, module, tests, fixtures = _e2e_block_11(case.split(" ", 1)[1])
    new = _encode_apply_writes(
        tmp_path / "new",
        block,
        module,
        tests,
        fixtures,
        keep=True,
        source_text=source_text,
    )
    old = _encode_apply_writes(
        tmp_path / "old",
        block,
        module,
        tests,
        fixtures,
        keep=False,
        source_text=source_text,
    )
    applied_module, applied_tests = (raw.decode() for raw in new["applied"])

    # The applied files keep the model's comments and block-scalar formulas.
    assert _comments(applied_module) == _comments(module)
    assert len(_comments(applied_module)) >= 5
    assert applied_module.count("        formula: |-\n") == 2
    assert _comments(applied_tests) == _comments(tests)
    if block == "block-6":
        # A comment after a value survives the test materialization too.
        assert ": false  # not for heat\n" in applied_tests
    if case == "block-6 annual period":
        # Materialization wrote the first case's period anew and kept the
        # rest of its text, the file header above it included.
        assert applied_tests.startswith(
            "# Cases for block 6: each case is one budgetary unit's coal.\n"
            "- name: separately_billed_coal_utility_cost\n"
            "  period: 2026-08  # annual\n"
            "  input:\n"
            "    # Coal is a utility billed apart from the housing payment.\n"
        )
    assert "repair_remove" not in applied_module + applied_tests

    # The same repairs and values as the full-dump route.
    assert new["repairs"] == old["repairs"]
    for index in (0, 1):
        assert _same_typed(
            yaml.safe_load(new["applied"][index]), yaml.safe_load(old["applied"][index])
        )
        text = new["applied"][index].decode()
        assert overlay_text.yaml12_text_reuse_issue(text) is None
        if getattr(yaml, "CSafeLoader", None) is not None:
            assert _same_typed(
                yaml.load(text, Loader=yaml.CSafeLoader), yaml.safe_load(text)
            )
    verification = yaml.safe_load(applied_module)["module"]["source_verification"]
    assert verification == {
        "corpus_citation_path": new["attestation"]["requested_corpus_citation_path"],
        "source_sha256": new["attestation"]["source_sha256"],
    }

    # Apply snapshot: the apply-time stamp leaves the validated bytes alone,
    # and so does a later tests-only repair's stamp.
    assert new["applied"] == new["validated"]
    assert new["immutable_issue"] is None
    # The stamp writes only the module; the tests keep the overlay's bytes.
    assert new["applied"][1] == new["reviewed"][1]

    # Review binding: the content the reviewer read is the content applied,
    # so the verdict binds to the applied pair at its path.
    evidence = review_evidence_digests(*new["reviewed"])
    pair = applied_pair(*new["applied"], rulespec_path=f"{AZ_FAA5}/{block}.yaml")
    assert pair.rulespec_content_sha256 == evidence["reviewed_rulespec_content_sha256"]
    assert pair.test_content_sha256 == evidence["reviewed_test_content_sha256"]
    assert evidence["reviewed_rulespec_dumped_content_sha256"] in (
        None,
        evidence["reviewed_rulespec_content_sha256"],
    )
    assert pair.rulespec_sha256 == hashlib.sha256(new["applied"][0]).hexdigest()

    # The full-dump route lost every comment, as in rulespec-us#2668/#2669.
    assert _comments(old["applied"][0].decode()) == []
    assert "formula: |-" not in old["applied"][0].decode()


# Equality --------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, generated",
    [({"a": 1}, "a: true\n"), ({"a": 1.0}, "a: 1\n"), ({"a": True}, "a: 1.0\n")],
)
def test_a_value_of_another_type_is_written_anew(value, generated):
    assert _render(value, generated) == safe_dump_yaml(
        value, sort_keys=False, allow_unicode=True
    )


@pytest.mark.parametrize(
    "value, generated",
    [
        ({"x": -0.0}, "x: 0.0\n"),
        ({"x": 0.0}, "x: -0.0\n"),
        ({-0.0: "a"}, "0.0: a\n"),
        ({0.0: "a"}, "-0.0: a\n"),
    ],
)
def test_the_sign_of_zero_is_part_of_the_value(value, generated):
    text = _render(value, generated)

    assert text != generated
    assert _same_typed(yaml.safe_load(text), value)
    assert not overlay_text._same_yaml_value(yaml.safe_load(generated), value)


def test_removing_the_item_after_a_keep_chomped_scalar_keeps_its_value():
    # The blank line after the removed item would join the kept `|+` scalar,
    # so the text no longer loads to the merged value and the dump is written.
    generated = "- name: a\n  value: |+\n    line\n- name: b\n\n"
    value = yaml.safe_load(generated)[:1]

    text, reason = overlay_text.render_repair_overlay_yaml_with_reason(
        value, generated_text=generated, preserved_text=None
    )

    assert reason == "overlay text does not load to the merged value"
    assert _same_typed(yaml.safe_load(text), value)
    assert yaml.safe_load(text)[0]["value"] == "line\n"


# Removed and restored keys ------------------------------------------------


def test_a_removed_key_takes_the_comment_lines_directly_above_it():
    generated = """\
format: rulespec/v1
# These inputs have a billing linkage.
inputs:
  - name: x
rules:
  - name: y
"""
    value = yaml.safe_load(generated)
    del value["inputs"]

    assert _render(value, generated) == "format: rulespec/v1\nrules:\n  - name: y\n"


def test_a_removed_key_leaves_a_comment_set_apart_above_it():
    generated = """\
format: rulespec/v1

# Notes for the rest of the module.

inputs:
  - name: x
rules:
  - name: y
"""
    value = yaml.safe_load(generated)
    del value["inputs"]

    assert _render(value, generated) == generated.replace("inputs:\n  - name: x\n", "")


def test_a_restored_key_brings_no_preserved_comment_to_a_model_with_comments():
    # Neither the comment after the key nor the header above its first item.
    preserved = """\
format: rulespec/v1
inputs: # stale coverage note
  # Every input.
  - name: x
    dtype: Money
rules:
  - name: y
"""
    generated = "format: rulespec/v1\n# The model's note.\nrules:\n  - name: y\n"

    text = _render(yaml.safe_load(preserved), generated, preserved)

    assert text == generated + "inputs:\n  - name: x\n    dtype: Money\n"


# Text a line reader could misread -------------------------------------------
#
# Several validator and repair steps read a module line by line: they look for
# `imports:` alone on its line, then one `- target` per line. The dump never
# writes a comment there, so text that would put one there is written as the
# dump.

IMPORTED = "us:statutes/26/3101/b/2#additional_medicare_tax_rate"


@pytest.mark.parametrize(
    "text",
    [
        f"format: rulespec/v1\nimports: # dependency\n  - {IMPORTED}\nrules: []\n",
        "format: rulespec/v1\nrules: # every rule\n  - name: a\n",
        "format: rulespec/v1\ninputs:   # facts\n  - name: a\nrules: []\n",
        "rules:\n  - name: a\n    metadata: # notes\n      x: 1\n",
        "- # the first case\n  name: a\n",
        f"format: rulespec/v1\nimports:\n- a/b#c\n# the second import\n- {IMPORTED}\n"
        "rules: []\n",
        f"format: rulespec/v1\nimports:\n  # the first import\n  - {IMPORTED}\n"
        "rules: []\n",
        f"format: rulespec/v1\nimports:\n  - {IMPORTED}  # why\nrules: []\n",
        f"format: rulespec/v1\nimports:\n  - '{IMPORTED}' # why\nrules: []\n",
        'format: rulespec/v1\nimports:\n  - "us:statutes/26/3101/b/2#\n'
        '    additional_medicare_tax_rate"\nrules: []\n',
    ],
)
def test_text_a_line_reader_could_misread_is_written_as_the_dump(text):
    value = yaml.safe_load(text)

    rendered, reason = overlay_text.render_repair_overlay_yaml_with_reason(
        value, generated_text=text, preserved_text=None
    )

    assert overlay_text.line_reader_text_issue(text) is not None
    assert reason is not None
    assert rendered == safe_dump_yaml(value, sort_keys=False, allow_unicode=True)


@pytest.mark.parametrize(
    "text",
    [
        f"format: rulespec/v1\nimports:\n  - {IMPORTED}\n# Rules follow.\nrules: []\n",
        f"format: rulespec/v1\nimports:\n  - {IMPORTED}\n  # end of the imports\n"
        "rules: []\n",
        """\
format: rulespec/v1
# A header.
rules:
  # The first rule.
  - name: a  # after a value
    formula: |-
      # a line of the formula
      x
""",
    ],
)
def test_comments_no_line_reader_misreads_are_kept(text):
    assert overlay_text.line_reader_text_issue(text) is None
    assert _render(yaml.safe_load(text), text) == text


def test_a_comment_on_imports_hides_the_import_from_the_validator_line_reader():
    # Why the check above exists.
    commented = f"format: rulespec/v1\nimports: # dependency\n  - {IMPORTED}\n"
    read = validator_pipeline._extract_import_items_from_content

    assert read(commented) == []
    assert read(commented.replace(" # dependency", "")) == [IMPORTED]


_THRESHOLDED_IMPORT = """\
format: rulespec/v1
rules:
  - name: additional_medicare_tax_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2013-01-01'
        formula: 0.009
  - name: additional_medicare_wage_tax_threshold
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2013-01-01'
        formula: 200000
  - name: additional_medicare_excess_wages
    kind: derived
    dtype: Money
    versions:
      - effective_from: '2013-01-01'
        formula: max(0, wages - additional_medicare_wage_tax_threshold)
"""

_FLATTENED_RATE_MODULE = f"""\
format: rulespec/v1
imports: # the rate this module flattens
  - {IMPORTED}
rules:
  - name: tier_1_applicable_percentage
    kind: derived
    dtype: Rate
    versions:
      - effective_from: '2013-01-01'
        formula: base_rate + additional_medicare_tax_rate
"""


def test_apply_stamp_keeps_the_flattened_rate_finding_under_a_commented_import(
    tmp_path,
):
    repo = tmp_path / "rulespec-us" / "us"
    imported_file = repo / "statutes" / "26" / "3101" / "b" / "2.yaml"
    rules_file = repo / "statutes" / "26" / "3201.yaml"
    imported_file.parent.mkdir(parents=True)
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    imported_file.write_text(_THRESHOLDED_IMPORT, encoding="utf-8")
    rules_file.write_text(_FLATTENED_RATE_MODULE, encoding="utf-8")
    payload = yaml.safe_load(_FLATTENED_RATE_MODULE)

    cli._write_apply_stamp_text(rules_file, payload)

    assert rules_file.read_text(encoding="utf-8") == cli.apply_stamp_dump(payload)
    pipeline = validator_pipeline.ValidatorPipeline(
        policy_repo_path=repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )
    issues = pipeline._check_flattened_thresholded_imported_rates(rules_file)
    assert len(issues) == 1
    assert "additional_medicare_tax_rate" in issues[0]


def test_oracle_case_reader_keeps_a_block_scalar_line_that_starts_with_a_hash(
    tmp_path,
):
    # The kept companion text can hold this block scalar; the dump quoted it.
    pipeline = validator_pipeline.ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )
    kept = """\
- name: demo
  period: 2026-01
  input:
    household_size: 1
  output:
    code: |-
      # literal text
"""
    dumped = safe_dump_yaml(yaml.safe_load(kept), sort_keys=False, allow_unicode=True)

    assert pipeline._extract_rulespec_tests(kept) == pipeline._extract_rulespec_tests(
        dumped
    )
    assert [case["expect"] for case in pipeline._extract_rulespec_tests(kept)] == [
        "# literal text"
    ]
