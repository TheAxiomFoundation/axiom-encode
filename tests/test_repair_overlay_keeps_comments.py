"""Repair overlays and test normalizers keep the model's top-level comments (#2376).

The repair overlay and the companion-test normalizers load the model's YAML
and write the value back with ``safe_dump_yaml``, which dropped every comment
the model wrote. They still write that dump, line for line, and now add the
model's top-level comments back on lines of their own
(``repair_overlay_text.keep_yaml_comments``). Every other line is the dump's,
so a reader that skips comment lines, or ends a block at the next unindented
line, reads what it read before.
"""

import hashlib
import importlib
import inspect
import itertools
import json
import shutil
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode import cli
from axiom_encode.generalist_review_record import (
    applied_pair,
    review_content_sha256,
    review_evidence_digests,
)
from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness.repair_overlay_text import (
    keep_yaml_comments,
    keep_yaml_comments_with_reason,
)
from axiom_encode.reviewed_pr_admission import read_candidate_source_pin
from axiom_encode.yaml_serialization import safe_dump_yaml

FIXTURES = Path(__file__).parent / "fixtures" / "repair_overlay_comments"
REF = "us-az:policies/section"


def _typed(value: object) -> object:
    """``value`` with every scalar's type, for comparisons the code can't skew.

    ``1``, ``1.0`` and ``True`` differ, a float compares by its exact bits
    (``0.0`` and ``-0.0`` differ), and mappings ignore order.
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


def _dump(value: object) -> str:
    return safe_dump_yaml(value, sort_keys=False, allow_unicode=True)


def _without_added_comments(text: str) -> str:
    """``text`` without its comment lines at column 0, the ones that are added."""

    return "\n".join(line for line in text.split("\n") if not line.startswith("#"))


def _comments(text: str) -> list[str]:
    return [line.strip() for line in text.split("\n") if line.lstrip().startswith("#")]


def _above(dump: str, notes: dict[str, list[str]], footer: tuple = ()) -> str:
    """``dump`` with each list of ``notes`` above the one line equal to its key."""

    lines = dump.split("\n")
    assert lines[-1] == ""
    for line, comments in notes.items():
        assert lines.count(line) == 1, line
        index = lines.index(line)
        lines[index:index] = comments
    lines[-1:-1] = list(footer)
    return "\n".join(lines)


def _top_level_notes(text: str) -> list[str]:
    """The comments of ``text`` that belong to its top-level entries, by lines.

    A full-line comment belongs to the entry on the next content line, and a
    comment after content to the entry on its line; the comments after the
    last content line are a footer. A top-level entry starts at column 0: a
    ``- `` line in a list document, any other line in a mapping. Inline
    comments are found only after a space and outside quotes, which is enough
    for the texts here.
    """

    lines = text.split("\n")
    content = [
        line for line in lines if line.strip() and not line.lstrip().startswith("#")
    ]
    list_document = content[0].startswith("- ")
    notes: list[str] = []
    pending: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            pending.append(stripped)
            continue
        if line[0] != " " and line.startswith("- ") == list_document:
            notes.extend(pending)
            if " #" in line and "'" not in line and '"' not in line:
                notes.append(line[line.index(" #") + 1 :].strip())
        pending = []
    return notes + pending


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
    """Run the overlay as it writes now and as main wrote (the dump alone)."""

    new = _run_overlay(
        tmp_path / "new", module_text, tests_text, candidate, keep_generated_text=True
    )
    old = _run_overlay(
        tmp_path / "old", module_text, tests_text, candidate, keep_generated_text=False
    )
    assert old[1] == _dump(yaml.safe_load(old[1]))
    assert new[0] == old[0]
    # Every line but the added comments is main's.
    for new_text, old_text in zip(new[1:], old[1:]):
        assert (new_text is None) == (old_text is None)
        if old_text is not None:
            assert _without_added_comments(new_text) == old_text
            assert _comments(old_text) == []
    return new, old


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
GENERATED_MODULE_NESTED_NOTES = (
    "# Coal used as a utility.",
    "# Heat use of that same coal.",
    "# the heat-use fact",
    "# Only this source's SUA condition.",
)

# The baseline writes its list without indentation.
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


# --- Where the comments go ---------------------------------------------------


def test_top_level_comments_go_above_the_dumped_entries():
    dump = _dump(yaml.safe_load(GENERATED_MODULE))

    text, reason = keep_yaml_comments_with_reason(dump, GENERATED_MODULE)

    assert text == _above(
        dump,
        {
            "module:": ["# Every input describes the same coal of the budgetary unit."],
            "inputs:": [
                "# Evidence coverage begins with the first full month after the snapshot.",
                "# This date is not a claimed legal commencement.",
            ],
        },
    )
    # The notes inside an entry are left out, and said so.
    assert reason == "left out 4 comments"
    for note in GENERATED_MODULE_NESTED_NOTES:
        assert note in GENERATED_MODULE and note not in text
    assert _comments(text) == _top_level_notes(GENERATED_MODULE)


def test_header_inline_and_footer_comments():
    model = "# header\nformat: rulespec/v1  # the format\nrules: []\n# footer\n"
    dump = "format: rulespec/v1\nrules: []\n"

    text, reason = keep_yaml_comments_with_reason(dump, model)

    assert text == "# header\n# the format\nformat: rulespec/v1\nrules: []\n# footer\n"
    assert reason is None


def test_a_comment_follows_its_key_and_a_removed_key_loses_it():
    model = "# about b\nb: 1\n# about a\na: 2\n# about gone\ngone: 3\n"
    dump = "a: 2\nb: 1\nadded: 4\n"

    text, reason = keep_yaml_comments_with_reason(dump, model)

    assert text == "# about a\na: 2\n# about b\nb: 1\nadded: 4\n"
    assert reason == "left out 1 comments"


def test_list_items_are_found_by_name_and_otherwise_by_position():
    model = (
        "# about x\n- name: x\n  v: 1\n# about y\n- name: y\n  v: 2\n"
        "# about the third\n- v: 3\n"
    )
    dump = "- name: y\n  v: 2\n- name: x\n  v: 1\n- v: 4\n"

    assert keep_yaml_comments(dump, model) == (
        "# about y\n- name: y\n  v: 2\n# about x\n- name: x\n  v: 1\n"
        "# about the third\n- v: 4\n"
    )
    # A list of another length gives an unnamed item no place.
    shorter = "- name: y\n  v: 2\n- v: 4\n"
    assert (
        keep_yaml_comments(shorter, model) == "# about y\n- name: y\n  v: 2\n- v: 4\n"
    )
    # A name two items share is no identity either.
    twice = "# first\n- name: x\n# second\n- name: x\n"
    assert keep_yaml_comments("- name: x\n- name: x\n", twice) == twice


@pytest.mark.parametrize(
    ("model", "dump"),
    [
        ("# about one\n1: a\n", "true: a\n"),
        ("# about true\ntrue: a\n", "1: a\n"),
        ("# about one\n1: a\n", "1.0: a\n"),
        ("# about one\n1: a\n", "'1': a\n"),
        ("# about zero\n0.0: a\n", "-0.0: a\n"),
    ],
    ids=["1-true", "true-1", "1-1.0", "1-str", "0.0--0.0"],
)
def test_keys_of_another_type_are_other_entries(model, dump):
    # Python finds 1, 1.0 and True equal; the dump's key is another key.
    assert keep_yaml_comments_with_reason(dump, model) == (dump, "left out 1 comments")


_LS, _PS, _BOM = chr(0x2028), chr(0x2029), chr(0xFEFF)
REFUSED = {
    "carriage return": ("# note\r\na: 1\r\n", "a: 1\n"),
    "next line": ('# note\na: "x\x85y"\n', 'a: "x y"\n'),
    "line separator": (f'# note\na: "x{_LS}y"\n', "a: 1\n"),
    "paragraph separator": (f'# note\na: "x{_PS}y"\n', "a: 1\n"),
    "carriage return in the dump": ("# note\na: 1\n", "a: 1\r\n"),
    "byte order mark in a comment": (f"# no{_BOM}te\na: 1\n", "a: 1\n"),
    "two documents": ("# note\na: 1\n---\nb: 2\n", "a: 1\n"),
    "not YAML": ("# note\na: [1\n", "a: 1\n"),
}


@pytest.mark.parametrize(("model", "dump"), REFUSED.values(), ids=REFUSED)
def test_the_dump_comes_back_unchanged_when_the_text_cannot_be_read(model, dump):
    text, reason = keep_yaml_comments_with_reason(dump, model)

    assert text == dump
    assert reason is not None and not reason.startswith("left out")


@pytest.mark.parametrize(
    "model", [None, "", "a: 1\n"], ids=["none", "empty", "none-in"]
)
def test_text_without_comments_gives_the_dump(model):
    assert keep_yaml_comments_with_reason("a: 1\n", model) == ("a: 1\n", None)


def test_adding_the_comments_twice_changes_nothing():
    dump = _dump(yaml.safe_load(GENERATED_MODULE))
    once = keep_yaml_comments(dump, GENERATED_MODULE)

    assert keep_yaml_comments(dump, once) == once


# --- Property: every other line is the dump's --------------------------------

_KEYS = [f"key_{letter}" for letter in "abcdef"]
_NAMES = [f"case_{letter}" for letter in "abcdef"]
_WORDS = st.text(alphabet="abcdefgh ", min_size=1, max_size=8).map(str.strip)
_LEAF = st.one_of(st.integers(-3, 3), _WORDS.filter(bool), st.booleans())
_CHILD = st.one_of(
    _LEAF,
    st.lists(_LEAF, max_size=3),
    st.dictionaries(st.sampled_from(["x", "y", "z"]), _LEAF, max_size=2),
)


@st.composite
def _documents(draw):
    """The model's text with comments anywhere, and a dump of an edited value.

    The edit drops, adds, reorders and changes top-level entries. Returns the
    text, the dump and each top-level entry's first-line prefix.
    """

    list_document = draw(st.booleans())
    labels = draw(
        st.lists(
            st.sampled_from(_NAMES if list_document else _KEYS),
            unique=True,
            min_size=1,
            max_size=5,
        )
    )
    model = {label: draw(_CHILD) for label in labels}
    kept = [label for label in labels if draw(st.booleans())]
    added = [
        label
        for label in (_NAMES if list_document else _KEYS)
        if label not in model and draw(st.booleans())
    ]
    order = draw(st.permutations(kept + added))
    edited = {
        label: (
            model[label] if label in model and draw(st.booleans()) else draw(_CHILD)
        )
        for label in order
    }

    def as_value(entries):
        if list_document:
            return [{"name": label, "value": child} for label, child in entries.items()]
        return dict(entries)

    lines = safe_dump_yaml(as_value(model), sort_keys=False, width=1000).split("\n")[
        :-1
    ]
    text_lines = []
    count = 0
    for index in range(len(lines) + 1):
        for _ in range(draw(st.integers(0, 2))):
            text_lines.append(" " * draw(st.integers(0, 4)) + f"# note {count}")
            count += 1
        if index < len(lines):
            text_lines.append(lines[index])
    text = "\n".join(text_lines) + "\n"
    dump = safe_dump_yaml(as_value(edited), sort_keys=False, width=1000)
    if list_document:
        prefixes = {label: f"- name: {label}" for label in _NAMES}
    else:
        prefixes = {label: f"{label}:" for label in _KEYS}
    return text, dump, prefixes


def _run_above(lines: list[str], prefix: str) -> list[str] | None:
    """The comment lines directly above the one line that starts with ``prefix``."""

    found = [index for index, line in enumerate(lines) if line.startswith(prefix)]
    if not found:
        return None
    assert len(found) == 1
    run = []
    index = found[0] - 1
    while index >= 0 and lines[index].lstrip().startswith("#"):
        run.insert(0, lines[index].strip())
        index -= 1
    return run


def _trailing_comments(lines: list[str]) -> list[str]:
    run = []
    for line in reversed([line for line in lines if line]):
        if not line.lstrip().startswith("#"):
            break
        run.insert(0, line.strip())
    return run


@settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(document=_documents())
def test_every_other_line_is_the_dump_and_each_note_keeps_its_entry(document):
    text, dump, prefixes = document

    result, reason = keep_yaml_comments_with_reason(dump, text)

    assert _without_added_comments(result) == dump
    assert _same_typed(yaml.safe_load(result), yaml.safe_load(dump))
    assert keep_yaml_comments(dump, result) == result
    assert all(line.startswith("#") for line in result.split("\n") if "# note" in line)
    text_lines, result_lines = text.split("\n"), result.split("\n")
    kept = 0
    for prefix in prefixes.values():
        in_result = _run_above(result_lines, prefix)
        if in_result is None:
            continue
        in_text = _run_above(text_lines, prefix)
        assert in_result == (in_text or [])
        kept += len(in_result)
    footer = _trailing_comments(text_lines)
    assert _trailing_comments(result_lines) == footer
    kept += len(footer)
    total = len(_comments(text))
    assert reason == (f"left out {total - kept} comments" if total > kept else None)


# --- The repair overlay ------------------------------------------------------


def test_replacement_overlay_adds_the_top_level_comments_to_the_dump(tmp_path):
    new, old = _overlay_both(tmp_path, GENERATED_MODULE, GENERATED_TESTS, _baseline())
    repairs, module, tests = new

    assert repairs == (
        "input:coal_cost_billed_separately_from_rent_or_mortgage",
        "test:coal_not_used_for_heat",
    )
    assert module == _above(
        old[1],
        {
            "module:": ["# Every input describes the same coal of the budgetary unit."],
            "inputs:": [
                "# Evidence coverage begins with the first full month after the snapshot.",
                "# This date is not a claimed legal commencement.",
            ],
        },
    )
    assert tests == _above(
        old[2], {"- name: coal_produces_heat": ["# Cases for the SUA condition."]}
    )
    # A restored entry comes back as the dump writes it, without the
    # baseline's note.
    assert "# The billing fact the baseline carried." not in module
    assert "# The coal is not used for heat." not in tests


BLOCK_6 = FIXTURES / "az-faa5-utility-block-6"
BLOCK_6_REF = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-6"
BLOCK_6_NOTES = [
    "# Evidence coverage begins with the first full month after the snapshot.",
    "# This date is not a claimed legal commencement.",
    "# Both unnumbered paragraphs are encoded; there are no structural branch markers.",
    "# Every input describes the same coal: its use as a utility, how its",
    "# cost is billed, and whether it produces heat.",
]


def _edit_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def _block_6_generated() -> tuple[str, str]:
    """The baseline edited as the rulespec-us#2669 findings asked."""

    module = (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8")
    tests = (BLOCK_6 / "baseline.test.yaml").read_text(encoding="utf-8")
    for old, new in [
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
    ]:
        module = _edit_once(module, old, new)
    tests = _edit_once(
        tests,
        "- name: coal_not_used\n"
        "  period: 2026-08\n"
        "  input:\n"
        f"    {BLOCK_6_REF}#input.coal_used: false\n"
        f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: true\n"
        "  output:\n"
        f"    {BLOCK_6_REF}#coal_heating_sua_condition: not_holds\n",
        "- name: coal_not_used\n  repair_remove: true\n",
    )
    coal_used = f"    {BLOCK_6_REF}#input.coal_used: true\n"
    assert tests.count(coal_used) == 2
    tests = tests.replace(
        coal_used,
        f"    {BLOCK_6_REF}#input.coal_used_as_utility: true\n"
        f"    {BLOCK_6_REF}#input.coal_cost_billed_separately_from_rent_or_mortgage: true\n"
        f"    {BLOCK_6_REF}#input.coal_cost_itemized_with_rent_or_mortgage: false\n",
    )
    return module, tests


def test_rulespec_us_2669_block_6_replacement_keeps_its_notes(tmp_path):
    baseline = (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (BLOCK_6 / "baseline.test.yaml").read_text(encoding="utf-8")
    generated, generated_tests = _block_6_generated()

    new, old = _overlay_both(
        tmp_path, generated, generated_tests, _baseline(baseline, baseline_tests)
    )
    repairs, module, tests = new

    assert repairs == ("removed_input:coal_used", "removed_test:coal_not_used")
    # The five notes above `inputs:` (the three the run lost and two the
    # finding added) are back; the note above the rule is left out.
    assert module == _above(old[1], {"inputs:": BLOCK_6_NOTES})
    assert _top_level_notes(generated) == BLOCK_6_NOTES
    assert set(_comments(baseline)) <= set(_comments(module))
    assert tests == old[2]
    assert "repair_remove" not in module + tests


BLOCK_11 = FIXTURES / "az-faa5-utility-block-11"
BLOCK_11_REF = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-11"

# The notes the rulespec-us#2668 finding asked the module to carry.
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


def _block_11_model(with_notes: bool) -> str:
    """The model's block-11 replacement: module and rules, no ``inputs:``."""

    baseline = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    first_note = "# Coverage inventory: no numbered structural markers.\n"
    head, rest = baseline.split(first_note)
    rules = "rules:\n" + rest.split("\nrules:\n")[1]
    if not with_notes:
        return head + rules
    rules = _edit_once(
        rules,
        BLOCK_11_SUA_RULE,
        "  # Paragraph two: the SUA condition for heating fuel.\n" + BLOCK_11_SUA_RULE,
    )
    return head + BLOCK_11_MODEL_NOTES + rules


@pytest.mark.parametrize("with_notes", [True, False], ids=["finding notes", "none"])
def test_rulespec_us_2668_block_11_keeps_the_notes_above_rules(tmp_path, with_notes):
    baseline = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (BLOCK_11 / "baseline.test.yaml").read_text(encoding="utf-8")
    model = _block_11_model(with_notes)

    new, old = _overlay_both(
        tmp_path, model, baseline_tests, _baseline(baseline, baseline_tests)
    )
    repairs, module, _ = new

    assert "inputs:" not in model and "\ninputs:\n" in module
    assert any(repair.startswith("input:") for repair in repairs)
    if with_notes:
        assert module == _above(
            old[1], {"rules:": BLOCK_11_MODEL_NOTES.rstrip("\n").split("\n")}
        )
        assert "# Paragraph two" not in module
    else:
        # The restored `inputs:` key comes back as the dump writes it.
        assert module == old[1]


CA_321 = FIXTURES / "ca-mpp-63-410-321"
CA_321_MODULE = "format: rulespec/v1\nrules: []\n"


@pytest.mark.parametrize("header_variant", ["kept", "rewritten", "absent"])
def test_a_restored_first_case_does_not_take_the_model_header(tmp_path, header_variant):
    baseline = (CA_321 / "baseline.test.yaml").read_text(encoding="utf-8")
    first_start = "- name: person_under_18\n"
    second_start = "- name: person_50_or_over\n"
    header, rest = baseline.split(first_start)
    others = second_start + rest.split(second_start)[1]
    assert len(_comments(header)) == 11 == len(header.splitlines())
    model_header = {
        "kept": header,
        "rewritten": "# MPP 63-410.321 is superseded from September 2023.\n",
        "absent": "",
    }[header_variant]

    new, old = _overlay_both(
        tmp_path,
        CA_321_MODULE,
        model_header + others,
        _baseline(CA_321_MODULE, baseline),
    )

    assert new[0] == ("test:person_under_18",)
    # The model's header stays above the model's first case; the restored
    # case comes back at the end without it.
    assert old[2].startswith(second_start)
    assert new[2] == model_header + old[2]


BLOCK_11_TESTS_HEADER = "# Cases for block 11: each one evaluates a single expense.\n"


def test_block_11_tests_with_long_keys_keep_their_header(tmp_path):
    module = (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8")
    baseline_tests = (BLOCK_11 / "baseline.test.yaml").read_text(encoding="utf-8")
    assert baseline_tests.count("? ") == 3
    full = BLOCK_11_TESTS_HEADER + baseline_tests
    omitted = "- name: propane_used_to_produce_heat\n"
    start = full.index(omitted)
    end = full.index("- name: ", start + 1)

    new, old = _overlay_both(
        tmp_path, module, full[:start] + full[end:], _baseline(module, baseline_tests)
    )

    assert new[0] == ("test:propane_used_to_produce_heat",)
    assert new[2] == BLOCK_11_TESTS_HEADER + old[2]


# --- The companion-test normalizers ------------------------------------------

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


def test_test_period_normalizer_keeps_the_top_level_comments():
    normalized = evals._normalize_test_periods_to_effective_dates(
        ANNUAL_PERIOD_TESTS, rulespec_content=GENERATED_MODULE
    )

    cases = yaml.safe_load(ANNUAL_PERIOD_TESTS)
    for case in cases:
        case["period"] = "2026-08"
    dump = safe_dump_yaml(cases, sort_keys=False).strip() + "\n"
    assert normalized == _above(
        dump,
        {
            "- name: coal_produces_heat": [
                "# Cases for the SUA condition.",
                "# Written with an annual period; the module is monthly.",
                "# first case",
            ],
            "- name: coal_not_used_for_heat": ["# The coal is not used for heat."],
            "- name: coal_not_used": ["# A case already monthly."],
        },
    )
    assert _comments(normalized) == _top_level_notes(ANNUAL_PERIOD_TESTS)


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


def test_single_amount_normalizer_keeps_the_top_level_comments():
    assert evals._is_single_amount_table_slice(SINGLE_AMOUNT_SOURCE)

    normalized = evals._normalize_single_amount_row_test_content(
        SINGLE_AMOUNT_TESTS,
        rulespec_content=SINGLE_AMOUNT_MODULE,
        source_text=SINGLE_AMOUNT_SOURCE,
    )

    expected = [
        {
            "name": "coal_allowance_amount",
            "period": "2026-08-01",
            "output": {f"{REF}#coal_allowance": 350},
        }
    ]
    # The dropped case's note goes with it.
    assert normalized == "# Cases for the coal allowance.\n" + (
        safe_dump_yaml(expected, sort_keys=False).strip() + "\n"
    )


def test_a_commented_effective_date_is_not_the_module_date():
    commented = "# effective_from: 2020-01-01\n" + GENERATED_MODULE

    assert evals._extract_effective_date_for_tests(commented, None) == date(2026, 8, 1)
    assert (
        evals._extract_effective_date_for_tests(
            "# effective_from: 2020-01-01\nformat: rulespec/v1\n", None
        )
        is None
    )


# --- Readers see the dump ----------------------------------------------------

IMPORT_TARGET = "us:statute/26/999"
SOURCE_SHA256 = "f" + "5" * 63
IMPORTS_MODULE = f"""\
format: rulespec/v1
module:
  summary: Coal used as a utility is allowable.
  source_verification:
    corpus_citation_path: us-az/manual/des/faa5/example/block-1
    source_sha256: {SOURCE_SHA256}
imports:
  - us:statute/26/1
  - us:statute/26/2#rate
inputs:
  - name: coal_used_as_utility
    entity: Household
    dtype: Boolean
    period: Year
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


def _readers(text: str) -> dict[str, object]:
    """What each line-based reader of a module or tests file reads in ``text``."""

    def run(function):
        try:
            return ("read", function())
        except Exception as exc:  # a refusal is a reading too
            return ("refused", type(exc).__name__, str(exc))

    pipeline = validator_pipeline.ValidatorPipeline
    return {
        "imports": run(
            lambda: validator_pipeline._extract_import_items_from_content(text)
        ),
        "pipeline imports": run(lambda: pipeline._extract_import_items(None, text)),
        "effective date": run(
            lambda: evals._extract_effective_date_for_tests(text, None)
        ),
        "period": run(lambda: evals._extract_rulespec_period_granularity(text)),
        "import added": run(
            lambda: _without_added_comments(
                cli._ensure_yaml_import_text(text, IMPORT_TARGET)
            )
        ),
        "source pin": run(lambda: read_candidate_source_pin(text.encode())),
        "oracle cases": run(lambda: pipeline._extract_rulespec_tests(None, text)),
        "module digest": run(
            lambda: review_content_sha256(text.encode(), rulespec=True)
        ),
        "tests digest": run(
            lambda: review_content_sha256(text.encode(), rulespec=False)
        ),
    }


def _echo(dump: str) -> str:
    """``dump`` with every one of its lines repeated as a comment above an entry.

    The comments sit above top-level entries, so all of them are kept, and
    they hold the text the readers look for: ``rules:``, ``imports:`` and its
    items, ``effective_from:``, ``period:``, ``source_verification:``. A
    comment keeps no trailing space, as the comments added back keep none.
    """

    lines = dump.split("\n")[:-1]
    list_document = lines[0].startswith("- ")
    starts = [
        index
        for index, line in enumerate(lines)
        if line[:1] not in ("", " ") and line.startswith("- ") == list_document
    ]
    above: dict[int, list[str]] = {index: [] for index in starts}
    for number, line in enumerate(lines):
        above[starts[number % len(starts)]].append(f"# {line}".rstrip(" \t"))
    out = []
    for index, line in enumerate(lines):
        out.extend(above.get(index, ()))
        out.append(line)
    return "\n".join(out) + "\n"


def _fixture_dumps() -> dict[str, str]:
    texts = {
        "imports module": IMPORTS_MODULE,
        "generated module": GENERATED_MODULE,
        "block 6 module": (BLOCK_6 / "baseline.yaml").read_text(encoding="utf-8"),
        "block 11 module": (BLOCK_11 / "baseline.yaml").read_text(encoding="utf-8"),
        "tests": BASELINE_TESTS,
        "block 6 tests": (BLOCK_6 / "baseline.test.yaml").read_text(encoding="utf-8"),
        "block 11 tests": (BLOCK_11 / "baseline.test.yaml").read_text(encoding="utf-8"),
    }
    return {label: _dump(yaml.safe_load(text)) for label, text in texts.items()}


FIXTURE_DUMPS = _fixture_dumps()


@pytest.mark.parametrize("dump", FIXTURE_DUMPS.values(), ids=FIXTURE_DUMPS)
def test_comments_that_echo_the_dump_leave_every_reader_where_it_was(dump):
    echo = _echo(dump)
    assert len(_comments(echo)) == len(dump.split("\n")) - 1

    result, reason = keep_yaml_comments_with_reason(dump, echo)

    assert (result, reason) == (echo, None)
    assert _readers(result) == _readers(dump)


def test_the_readers_check_reads_something_in_each_fixture():
    readings = {label: _readers(dump) for label, dump in FIXTURE_DUMPS.items()}

    assert readings["imports module"]["imports"] == (
        "read",
        ["us:statute/26/1", "us:statute/26/2#rate"],
    )
    assert readings["imports module"]["effective date"] == ("read", date(2026, 8, 1))
    assert readings["imports module"]["period"] == ("read", "Year")
    assert readings["imports module"]["source pin"] == (
        "read",
        ("us-az/manual/des/faa5/example/block-1", SOURCE_SHA256),
    )
    assert readings["imports module"]["import added"][0] == "read"
    assert readings["tests"]["oracle cases"][0] == "read"
    assert readings["tests"]["oracle cases"][1]


# Texts from the second review round: model spellings a line reader could
# read differently from the loaded value. The output is the dump's lines.
ROUND_2_TEXTS = {
    "quoted imports key": IMPORTS_MODULE.replace(
        "\nimports:\n", "\n# imports\n'imports':\n"
    ),
    "spaced imports key": IMPORTS_MODULE.replace(
        "\nimports:\n", "\n# imports\nimports :\n"
    ),
    "import-shaped scalar": IMPORTS_MODULE.replace(
        "  summary: Coal used as a utility is allowable.\n",
        "  summary: |-\n    imports:\n      - us:statute/26/7\n",
    ).replace("\nimports:\n", "\n# imports\nimports:\n"),
    "commented effective date": "# effective_from: 2020-01-01\n" + IMPORTS_MODULE,
    "inline period comment": IMPORTS_MODULE.replace(
        "format: rulespec/v1\n", "format: rulespec/v1  # period: Month\n"
    ),
    "comment holding rules": IMPORTS_MODULE.replace(
        "\nimports:\n", "\n# rules:\nimports:\n"
    ),
    "quoted module key": IMPORTS_MODULE.replace(
        "\nmodule:\n", "\n# module\n'module':\n"
    ),
    "document start": "---\n# start\n" + IMPORTS_MODULE,
    "plus sign": IMPORTS_MODULE.replace(
        "        formula: 350\n", "        formula: 350\n    rank: +1\n"
    ).replace("\nrules:\n", "\n# rules\nrules:\n"),
}


@pytest.mark.parametrize("model", ROUND_2_TEXTS.values(), ids=ROUND_2_TEXTS)
def test_a_line_reader_reads_the_dump_whatever_the_model_wrote(model):
    dump = _dump(yaml.safe_load(model))

    result = keep_yaml_comments(dump, model)

    assert _comments(result)
    assert _without_added_comments(result) == dump
    assert _readers(result) == _readers(dump)


def test_an_import_goes_above_the_notes_on_rules():
    dump = _dump(yaml.safe_load(IMPORTS_MODULE))
    text = _above(dump, {"rules:": ["# rules: the allowance"]})

    added = cli._ensure_yaml_import_text(text, IMPORT_TARGET)

    assert f"- {IMPORT_TARGET}\n# rules: the allowance\nrules:\n" in added
    # Every other line is where main's splice puts it: above `rules:`, which
    # here follows `inputs`, as on main.
    assert added.replace("# rules: the allowance\n", "", 1) == dump.replace(
        "rules:\n", f"- {IMPORT_TARGET}\nrules:\n", 1
    )
    # Without an imports block, the new block goes there too, its item
    # indented by two spaces as on main.
    bare = _above(
        _dump({"format": "rulespec/v1", "rules": [{"name": "a"}]}),
        {"rules:": ["# note"]},
    )
    assert cli._ensure_yaml_import_text(bare, IMPORT_TARGET) == (
        f"format: rulespec/v1\nimports:\n  - {IMPORT_TARGET}\n# note\nrules:\n"
        "- name: a\n"
    )


# --- The existing overlay tests, through both writers -------------------------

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
def test_existing_overlay_tests_write_the_dump_lines(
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
        scratch = tmp_path / f"dump-{len(calls)}"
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
                assert _without_added_comments(new_text) == old_text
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


# --- End to end: what encode --apply writes ----------------------------------

AZ_FAA5 = "us-az/policies/des/faa5/na-utility-expenses-and-allowances"
BLOCK_6_FIRST_CASE = "- name: separately_billed_coal_utility_cost\n  period: 2026-08\n"


def _e2e_case(case: str) -> tuple[str, str, str, Path, str | None]:
    if case.startswith("block-6"):
        module, tests = _block_6_generated()
        tests = "# Cases for block 6: each case is one budgetary unit's coal.\n" + (
            _edit_once(
                tests,
                f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: false\n",
                f"    {BLOCK_6_REF}#input.coal_use_is_for_producing_heat: false"
                "  # not for heat\n",
            )
        )
        source_text = None
        if case == "block-6 annual period":
            tests = _edit_once(
                tests,
                BLOCK_6_FIRST_CASE + "  input:\n",
                "- name: separately_billed_coal_utility_cost\n"
                "  period: 2026  # annual\n"
                "  input:\n"
                "    # Coal is a utility billed apart from the housing payment.\n",
            )
        if case == "block-6 single-amount source":
            # The companion tests go through the single-amount normalizer.
            source_text = SINGLE_AMOUNT_SOURCE
        return "block-6", module, tests, BLOCK_6, source_text
    tests = BLOCK_11_TESTS_HEADER + (BLOCK_11 / "baseline.test.yaml").read_text(
        encoding="utf-8"
    )
    if case == "block-11 plain keys":
        tests = tests.replace("    ? ", "    ").replace("\n    : ", ": ")
        # The model leaves out an unchanged case; the overlay restores it.
        start = tests.index("- name: gas_itemized_with_rent_or_mortgage\n")
        end = tests.index("- name: ", start + 1)
        tests = tests[:start] + tests[end:]
    return "block-11", _block_11_model(True), tests, BLOCK_11, None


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
def test_encode_apply_writes_main_lines_and_the_model_notes(tmp_path, case):
    block, module, tests, fixtures, source_text = _e2e_case(case)
    runs = {
        label: _encode_apply_writes(
            tmp_path / label,
            block,
            module,
            tests,
            fixtures,
            keep=keep,
            source_text=source_text,
        )
        for label, keep in (("new", True), ("old", False))
    }
    new, old = runs["new"], runs["old"]
    applied_module, applied_tests = (raw.decode() for raw in new["applied"])
    old_module, old_tests = (raw.decode() for raw in old["applied"])

    # Every other line is what main wrote, and main wrote no comment.
    assert new["repairs"] == old["repairs"]
    assert _without_added_comments(applied_module) == old_module
    assert _without_added_comments(applied_tests) == old_tests
    assert _comments(old_module) == _comments(old_tests) == []
    # The model's top-level notes are back above the entries they describe.
    assert _comments(applied_module) == _top_level_notes(module)
    assert len(_comments(applied_module)) >= 5
    assert _comments(applied_tests)[0] == _comments(tests)[0]
    assert set(_comments(applied_tests)) <= set(_top_level_notes(tests))
    assert "# not for heat" not in applied_tests
    assert "repair_remove" not in applied_module + applied_tests
    verification = yaml.safe_load(applied_module)["module"]["source_verification"]
    assert verification == {
        "corpus_citation_path": new["attestation"]["requested_corpus_citation_path"],
        "source_sha256": new["attestation"]["source_sha256"],
    }

    # Apply snapshot: the apply-time stamp leaves the validated bytes alone,
    # and so does a later tests-only repair's stamp.
    assert new["applied"] == new["validated"]
    assert new["immutable_issue"] is None
    assert new["applied"][1] == new["reviewed"][1]

    # Review binding: the content the reviewer read is the content applied.
    evidence = review_evidence_digests(*new["reviewed"])
    pair = applied_pair(*new["applied"], rulespec_path=f"{AZ_FAA5}/{block}.yaml")
    assert pair.rulespec_content_sha256 == evidence["reviewed_rulespec_content_sha256"]
    assert pair.test_content_sha256 == evidence["reviewed_test_content_sha256"]
    assert pair.rulespec_sha256 == hashlib.sha256(new["applied"][0]).hexdigest()
    old_pair = applied_pair(*old["applied"], rulespec_path=f"{AZ_FAA5}/{block}.yaml")
    assert pair.rulespec_content_sha256 == old_pair.rulespec_content_sha256
    assert pair.test_content_sha256 == old_pair.test_content_sha256
