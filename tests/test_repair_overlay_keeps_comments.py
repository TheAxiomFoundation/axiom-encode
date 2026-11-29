"""Repair overlays keep the model's YAML text where they change nothing (#2376).

A replacement re-encode overlays the model's module and companion tests onto
the replacement baseline. The overlay used to write both files back with
``safe_dump_yaml``, which dropped every comment the model wrote and turned
multi-line formulas into escaped one-line strings.
"""

import importlib
import inspect
import itertools
import shutil
import tempfile
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import evals
from axiom_encode.harness import repair_overlay_text as overlay_text
from axiom_encode.yaml_serialization import safe_dump_yaml

FIXTURES = Path(__file__).parent / "fixtures" / "repair_overlay_comments"
REF = "us-az:policies/section"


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
    assert overlay_text._same_yaml_value(yaml.safe_load(new[1]), yaml.safe_load(old[1]))
    if old[2] is not None:
        assert overlay_text._same_yaml_value(
            yaml.safe_load(new[2]), yaml.safe_load(old[2])
        )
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

NO_CHANGE_TESTS = f"""\
-   name: coal_case   # odd indentation
    period: 2026-08
    input: {{{REF}#input.coal_used_as_utility: true}}
    output:
      {REF}#coal_utility: holds
"""


def test_no_change_overlay_keeps_both_files_byte_for_byte(tmp_path):
    candidate = _baseline(
        yaml.safe_dump(yaml.safe_load(NO_CHANGE_MODULE)),
        yaml.safe_dump(yaml.safe_load(NO_CHANGE_TESTS)),
    )
    new, old = _overlay_both(tmp_path, NO_CHANGE_MODULE, NO_CHANGE_TESTS, candidate)

    assert new == ((), NO_CHANGE_MODULE, NO_CHANGE_TESTS)
    assert old[1] != NO_CHANGE_MODULE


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
    "complex-key": {"extra": "\n    ? label\n    : coal"},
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


def test_unmappable_layout_falls_back_only_when_the_overlay_changes_it(tmp_path):
    """A flow-style root cannot be rebuilt line by line; unchanged, it is kept."""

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
        assert new[1] == (old[1] if label == "restores" else generated)


REUSE_ISSUE_TEXTS = {
    "anchor": "a: &x 1\n",
    "alias": "a: &x 1\nb: *x\n",
    "explicit-tag": "a: !!str 1\n",
    "non-specific-tag": "a: ! 1\n",
    "merge-key": "a: {b: 1}\nc:\n  <<: {b: 2}\n",
    "duplicate-top-level-key": "a: 1\na: 2\n",
    "duplicate-nested-key": "a:\n  - b: 1\n    b: 2\n",
    "duplicate-key-bool-int": "a:\n  1: x\n  true: y\n",
    "complex-key": "? a\n: 1\n",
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
        assert overlay_text._same_yaml_value(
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
                assert overlay_text._same_yaml_value(
                    yaml.safe_load(new_text), yaml.safe_load(old_text)
                )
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
    )


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(documents=_overlay_documents())
def test_random_named_lists_keep_every_kept_and_restored_comment(tmp_path, documents):
    generated, preserved, kept, removed, restored, omit_inputs = documents
    root = Path(tempfile.mkdtemp(dir=tmp_path, prefix="example-"))
    new, _ = _overlay_both(root, generated, None, _baseline(preserved, None))
    module = new[1]
    for name in kept:
        note = f"# generated note on {name}"
        assert (note in generated) == (note in module)
    for name in removed:
        assert f"# generated note on {name}" not in module
    for name in restored:
        note = f"# preserved note on {name}"
        assert (note in preserved) == (note in module)
    assert "repair_remove" not in module
    # A restored `inputs:` key brings the note above it only to a model that
    # wrote no comment; the description text is block content, not a comment.
    model_wrote_comments = (
        "# generated module comment" in generated or "# generated note on" in generated
    )
    assert (KEY_NOTE in module) == (
        KEY_NOTE in preserved
        and omit_inputs
        and bool(restored)
        and not model_wrote_comments
    )
    assert len([line for line in module.splitlines() if line == KEY_NOTE]) <= 1
    # No fallback: the full dump would have dropped this comment.
    assert ("# generated module comment" in generated) == (
        "# generated module comment" in module
    )
