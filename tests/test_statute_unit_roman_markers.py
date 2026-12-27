"""Roman lists directly under a U.S. Code unit's address (issue #2978).

``us/statute/20/9999/z/1/E`` holds subparagraph (E) only, so its list can only
be clauses, and the list of ``.../E/i`` only subclauses. The flat marker reads
single letters and missed (ii) and every longer label. All text is made up.
"""

from __future__ import annotations

import functools
import json

import pytest

from axiom_encode.harness.leaf_paragraph_roman import (
    leaf_paragraph_roman_items,
    rule_source_us_code_chains,
)
from axiom_encode.harness.proof_validator import (
    _leaf_run_of_excerpt,
    _us_code_unit_excerpt_is_in_scope,
    validate_rulespec_proofs,
)
from axiom_encode.harness.source_completeness import (
    _branch_reason_citation_form,
    analyze_complete_source_unit,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT_E = "us/statute/20/9999/z/1/E"
UNIT_E_I = f"{UNIT_E}/i"
CHAPEAU = "The Secretary shall cancel the balance due on a loan of a borrower—"
CONDITIONS = (
    "who participated in the plan;",
    "whose latest payment was made under the plan; and",
    "who is not in default.",
)
FACTS = ("participated_in_plan", "latest_payment_under_plan", "not_in_default")
LABEL_ROWS = [
    (("a", "b", "c"), UNIT_E),
    (("A", "B", "C"), UNIT_E),
    (("1", "2", "3"), UNIT_E),
    (("i", "ii", "iii"), UNIT_E),
    (("I", "II", "III"), UNIT_E_I),
    # Paragraphs directly under the section.
    (("i", "ii", "iii"), "us/statute/38/9999/4/B"),
    (("I", "II", "III"), "us/statute/38/9999/4/B/i"),
    # The House and the stored rows write such a section number with an en dash.
    (("i", "ii", "iii"), "us/statute/42/9999w\u20134/b/3/A"),
]


def _body(labels) -> str:
    return "\n\n".join(
        [
            CHAPEAU,
            *(f"({a}) {b}" for a, b in zip(labels, CONDITIONS, strict=True)),
        ]
    )


def _list(*labels: str) -> str:
    return "\n\n".join(
        ["A person qualifies if—", *(f"({x}) condition {x} holds;" for x in labels)]
    )


def _paths(text: str, unit: str) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(text, corpus_citation_path=unit)
    ]


def _module(unit: str, *, source: str, excerpts, facts, extra: str = "") -> str:
    atoms = "".join(
        f"""\
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {unit}
              excerpt: {json.dumps(excerpt)}
"""
        for excerpt in excerpts
    )
    return f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {unit}
{extra}rules:
  - name: balance_cancelled
    kind: derived
    dtype: Judgment
    source: {source}
    metadata:
      proof:
        atoms:
{atoms}    versions:
      - effective_from: '2026-01-01'
        formula: {" and ".join(facts)}
"""


def _structure_issues(content: str, text: str, unit: str, facts) -> list[str]:
    target = unit.replace("us/statute/", "us:statutes/")
    cases = [
        {
            "name": name,
            "period": "2026-01",
            "input": {f"{target}#input.{fact}": value for fact in facts},
            "output": {f"{target}#balance_cancelled": outcome},
        }
        for name, value, outcome in (
            ("yes", True, "holds"),
            ("no", False, "not_holds"),
        )
    ]
    result = analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=unit,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [str(issue) for issue in result.issues]


def _missed(issues: list[str]) -> list[str]:
    return [x for x in issues if "neither encoded nor precisely deferred" in x]


# -- the table in the issue ---------------------------------------------------


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_every_item_of_the_list_is_a_part(labels, unit):
    text = _body(labels)
    branches = recognize_source_structure(text, corpus_citation_path=unit)
    assert [branch.label for branch in branches] == [f"({x})" for x in labels]
    assert [branch.path for branch in branches] == [(x.lower(),) for x in labels]
    assert [branch.text for branch in branches] == [
        f"({a}) {b}" for a, b in zip(labels, CONDITIONS, strict=True)
    ]


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_a_module_that_quotes_no_item_gets_one_finding_per_item(labels, unit):
    content = _module(unit, source=unit, excerpts=[CHAPEAU], facts=FACTS[:1])
    issues = _structure_issues(content, _body(labels), unit, FACTS[:1])
    assert len(_missed(issues)) == 3, issues


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_a_module_that_quotes_the_first_item_only_misses_the_others(labels, unit):
    excerpt = f"({labels[0]}) {CONDITIONS[0]}"
    content = _module(unit, source=unit, excerpts=[excerpt], facts=FACTS[:1])
    missed = _missed(_structure_issues(content, _body(labels), unit, FACTS[:1]))
    assert len(missed) == 2, missed
    for label in labels[1:]:
        assert any(f"Source branch ({label}) at" in issue for issue in missed)


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_a_module_that_encodes_and_quotes_every_item_passes(labels, unit):
    excerpts = [f"({a}) {b}" for a, b in zip(labels, CONDITIONS, strict=True)]
    content = _module(unit, source=unit, excerpts=excerpts, facts=FACTS)
    assert _structure_issues(content, _body(labels), unit, FACTS) == []


# -- citations, hints and deferrals -------------------------------------------


def _citation(unit: str, *coordinates: str) -> str:
    title, section, *levels = unit.split("/")[2:]
    return f"{title} U.S.C. {section}" + "".join(
        f"({x})" for x in (*levels, *coordinates)
    )


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_a_citation_of_one_item_covers_that_item(labels, unit):
    for form in (_citation(unit, labels[1]), f"{unit}({labels[1]})"):
        content = _module(unit, source=form, excerpts=[CHAPEAU], facts=FACTS[1:2])
        missed = _missed(_structure_issues(content, _body(labels), unit, FACTS[1:2]))
        assert len(missed) == 2, missed
        assert not any(f"Source branch ({labels[1]}) at" in x for x in missed)


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_a_finding_names_a_citation_that_covers_the_item(labels, unit):
    text = _body(labels)
    for branch in recognize_source_structure(text, corpus_citation_path=unit):
        form = _branch_reason_citation_form(unit, branch)
        content = _module(unit, source=form, excerpts=[CHAPEAU], facts=FACTS[:1])
        missed = _missed(_structure_issues(content, text, unit, FACTS[:1]))
        assert not any(f"Source branch {branch.label} at" in x for x in missed)


def test_a_deferral_of_one_item_leaves_the_others_open():
    text = (
        f"{CHAPEAU}\n\n(i) {CONDITIONS[0]}\n\n(ii) Repealed.\n\n(iii) {CONDITIONS[2]}"
    )

    def missed(cited: str) -> list[str]:
        reason = (
            f"{_citation(UNIT_E, cited)} is repealed and supplies no operative rule."
        )
        content = _module(
            UNIT_E,
            source=UNIT_E,
            excerpts=[f"(i) {CONDITIONS[0]}"],
            facts=FACTS[:1],
            extra=(
                "  deferred_outputs:\n"
                f"    - output: us:statutes/20/9999/z/1/E/ii#repealed_condition\n"
                f"      reason: {reason}\n"
            ),
        )
        return _missed(_structure_issues(content, text, UNIT_E, FACTS[:1]))

    assert len(missed("ii")) == 1
    assert "Source branch (iii) at" in missed("ii")[0]
    # A reason that cites another item defers nothing.
    assert len(missed("iii")) == 2


def _scope_refused(unit: str, text: str, source: str, excerpt: str) -> bool:
    content = _module(unit, source=source, excerpts=[excerpt], facts=FACTS[:1])
    result = validate_rulespec_proofs(content, source_texts={unit: text})
    assert not [x for x in result.issues if "does not appear in" in x], result.issues
    return any("declared subsection scope" in issue for issue in result.issues)


@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS[3:])
@pytest.mark.parametrize(
    "source",
    [
        "{unit}",
        "{unit}({label})",
        "{section}({top})",
        "{cited}",
        "{cited}({label})",
        "{cited}({lower})",  # as the repair hint writes it
        "{cited}({first}), ({second}), and ({third})",
        "{cited}({first})-({third})",
        "{cited}({first}) through ({third})",
    ],
)
def test_the_proof_check_admits_a_quote_of_each_item(labels, unit, source):
    first, second, third = labels
    for label, condition in zip(labels, CONDITIONS, strict=True):
        rule_source = source.format(
            unit=unit,
            section=_citation(unit).partition("(")[0],
            top=unit.split("/")[4],
            cited=_citation(unit),
            label=label,
            lower=label.lower(),
            first=first,
            second=second,
            third=third,
        )
        excerpt = f"({label}) {condition}"
        assert not _scope_refused(unit, _body(labels), rule_source, excerpt), label


SUBCLAUSE = "20 U.S.C. 9999(z)(1)(E)(i)"


@pytest.mark.parametrize(
    ("source", "label"),
    [
        (f"{SUBCLAUSE}(I)", "II"),
        (f"{SUBCLAUSE}(II)", "I"),
        (f"{SUBCLAUSE}(I)-(II)", "III"),
        (f"{SUBCLAUSE}(I) and (III)", "II"),
        ("20 U.S.C. 9999(z)(1)(D)", "I"),
        ("20 U.S.C. 9999(b)(1)(E)(i)(I)", "I"),
        ("20 U.S.C. 9998(z)(1)(E)(i)(I)", "I"),
        ("42 U.S.C. 9999(z)(1)(E)(i)(I)", "I"),
        (f"{SUBCLAUSE}(I) and 42 U.S.C. 7(a)", "I"),
    ],
)
def test_the_proof_check_still_refuses_a_quote_of_another_part(source, label):
    labels = ("I", "II", "III")
    condition = CONDITIONS[labels.index(label)]
    assert _scope_refused(UNIT_E_I, _body(labels), source, f"({label}) {condition}")


@pytest.mark.parametrize("cited", ["(i)(I)", "(i)(II)"])
@pytest.mark.parametrize(
    "item",
    ["(i) a student who— (I) is under 24; or (II) is a veteran; or", "(i) a student;"],
)
def test_a_citation_of_a_child_the_list_does_not_hold_admits_nothing(cited, item):
    text = f"A borrower qualifies if—\n\n{item}\n\n(ii) a parent."
    for excerpt in (item, item.partition(" or (II)")[0]):
        assert _scope_refused(UNIT_E, text, f"20 U.S.C. 9999(z)(1)(E){cited}", excerpt)


@pytest.mark.parametrize(
    ("unit", "text"),
    [
        (UNIT_E, "If—\n(i) a one;\n(ii) b two."),
        ("us/regulation/7/273/4/c/3", "(3) If—\n(i) a one;\n(ii) b two."),
    ],
)
def test_a_quote_that_runs_into_another_record_has_no_item(unit, text):
    located = functools.partial(
        _leaf_run_of_excerpt,
        source_text=f"{text}\n\x1e\nUnrelated text.",
        corpus_citation_path=unit,
    )
    assert located(evidence_text="(ii) b two.") is not None
    assert located(evidence_text="(ii) b two. Unrelated text.") is None


@pytest.mark.parametrize("cited", ["(I)", "(ii) and (I)", "(ii), (I)", "(I)-(II)"])
def test_a_capital_citation_is_not_the_clause_without_a_subsection_either(cited):
    # Main's other checks give a citation that starts with a number no scope, so
    # only this check's own answer shows.
    unit = "us/statute/38/9999/4/B"
    admits = functools.partial(
        _us_code_unit_excerpt_is_in_scope,
        source_text=_body(("i", "ii", "iii")),
        evidence_text=f"(i) {CONDITIONS[0]}",
        corpus_citation_path=unit,
    )
    assert admits(rule_source="38 U.S.C. 9999(4)(B)(i)")
    assert not admits(rule_source=f"38 U.S.C. 9999(4)(B){cited}")


@pytest.mark.parametrize("cited", ["(I)", "(ii) and (I)", "(ii), (I)", "(I)-(II)"])
def test_a_capital_citation_is_not_the_clause(cited):
    text = _body(("i", "ii", "iii"))
    source = f"20 U.S.C. 9999(z)(1)(E){cited}"
    assert _scope_refused(UNIT_E, text, source, f"(i) {CONDITIONS[0]}")


def test_the_proof_check_bounds_a_quote_to_the_cited_item():
    text = _list("I", "aa", "bb", "II")
    lead = "(I) condition I holds;"
    child = f"{lead}\n\n(aa) condition aa holds;"
    sibling = f"{child}\n\n(bb) condition bb holds;\n\n(II) condition II holds;"
    for source, admitted in (
        (SUBCLAUSE, (lead, child, sibling)),
        (f"{SUBCLAUSE}(I)", (lead, child)),
        (f"{SUBCLAUSE}(I)(bb)", (lead,)),
    ):
        for excerpt in (lead, child, sibling):
            refused = _scope_refused(UNIT_E_I, text, source, excerpt)
            assert refused is (excerpt not in admitted), (source, excerpt)


# -- deeper levels ------------------------------------------------------------


def test_labels_one_level_deeper_belong_to_the_item_before_them():
    text = _list("i", "I", "II", "ii", "iii", "I", "II", "III", "iv", "v")
    assert _paths(text, UNIT_E) == [
        "i",
        "i/i",
        "i/ii",
        "ii",
        "iii",
        "iii/i",
        "iii/ii",
        "iii/iii",
        "iv",
        "v",
    ]
    branches = recognize_source_structure(text, corpus_citation_path=UNIT_E)
    assert branches[2].display_path == ("i", "II")
    # An item's own text ends at its first child, as in a regulation unit.
    assert branches[0].text == "(i) condition i holds;"


def test_items_and_subitems_nest_by_the_same_rule():
    assert _paths(_list("I", "aa", "bb", "AA", "BB", "cc", "II"), UNIT_E_I) == [
        "i",
        "i/aa",
        "i/bb",
        "i/bb/aa",
        "i/bb/bb",
        "i/cc",
        "ii",
    ]


def test_a_long_list_reads_every_numeral():
    numerals = "I II III IV V VI VII VIII IX X XI".split()
    assert _paths(_list(*numerals), UNIT_E_I) == [x.lower() for x in numerals]


def test_the_units_own_label_may_open_the_body():
    assert _paths(f"(E) {_list('i', 'ii')}", UNIT_E) == ["e", "i", "ii"]


# -- the address must prove the level -----------------------------------------


@pytest.mark.parametrize(
    "unit",
    [
        "us/statute/42/1396a/xx/9/A",
        "us/statute/42/1396r-8/k/1/A",
        "us/statute/42/1395x/kkk/2/A",
        "us/statute/42/1395w\u20134/b/1/A",  # as the stored rows write it
        "us/statute/26/1400Z\u20132/d/2/D",
        "us/statute/42/1395x/s/2/AA",
        "us/statute/20/1087e/q/1/D",
        "us/statute/26/1/z/1/I",
    ],
)
def test_real_address_shapes_open_the_rule(unit):
    assert _paths(_list("i", "ii", "iii"), unit) == ["i", "ii", "iii"]


@pytest.mark.parametrize(
    "unit",
    [
        "us/statute/20/9999",
        "us/statute/20/9999/z",
        "us/statute/20/9999/z/1",
        "us/statute/20/9999/z/E",  # no paragraph
        "us/statute/20/9999/1/i",  # no subsection and no subparagraph
        "us/statute/20/9999/1/e/i",
        "us/statute/20/9999/E",
        "us/statute/20/9999/E/i",
        "us/statute/20/9999/1/2/E",
        "us/statute/20/9999/4/B/i/I",
        "us/statute/20/9999/z/1/i",  # no subparagraph
        "us/statute/20/9999/z/1/e",  # not a subparagraph's capital
        "us/statute/20/9999/z/1/E/I",  # no clause
        "us/statute/20/9999/z/1/E/i/I",  # its list is items, not numerals
        "us/statute/20/9999/z/1/E/iiii",
        "us/statute/20/9999/z/1/E/",
        "us/statute/20/9999/z/0/E",
        "us/statute/20/9999/za/1/E",
        "us/statute/20/9999/z/1/EF",
        "us/statute/20/\u20139999/z/1/E",
        "us-co/statute/20/9999/z/1/E",
        "us/regulation/20/9999/1/z/1/E",
        "",
    ],
)
def test_any_other_address_keeps_the_flat_reading(unit):
    for labels in (("i", "ii", "iii"), ("I", "II", "III")):
        text = _list(*labels)
        assert leaf_paragraph_roman_items(text, unit) == ()
        if unit.startswith("us/"):
            assert _paths(text, unit) == ["i"]


def test_no_address_opens_nothing():
    assert leaf_paragraph_roman_items(_list("i", "ii", "iii"), None) == ()


def test_a_clause_numeral_may_hold_an_l():
    text = _list("I", "II", "III")
    assert _paths(text, f"{UNIT_E}/xl") == ["i", "ii", "iii"]


@pytest.mark.parametrize(
    ("text", "unit"),
    [
        (_list("I", "II", "III"), UNIT_E),
        (_list("i", "ii", "iii"), UNIT_E_I),
        # (I) after (H), and (i) after (h), stay letters.
        (_list(*"ABCDEFGHIJ"), UNIT_E),
        (_list("H", "I", "II"), UNIT_E_I),
        (_list("h", "i", "j"), UNIT_E),
        (_list("h", "i", "ii"), UNIT_E),
        # Lone, skipped, repeated or missing first labels.
        (_list("i"), UNIT_E),
        (_list("i", "iii"), UNIT_E),
        (_list("ii", "iii"), UNIT_E),
        (_list("i", "ii", "iv"), UNIT_E),
        (_list("i", "ii", "i", "ii"), UNIT_E),
        # A label of another level, before, inside or after the run.
        (_list("1", "i", "ii"), UNIT_E),
        (_list("i", "A", "B", "ii"), UNIT_E),
        (_list("i", "aa", "bb", "ii"), UNIT_E),
        (_list("i", "ii", "1", "2"), UNIT_E),
        # Children that do not start with the first, or stand alone.
        (_list("i", "II", "III", "ii"), UNIT_E),
        (_list("i", "I", "ii"), UNIT_E),
        # A second list after flush text is not the last clause's.
        (
            _list("i", "ii")
            + "\n\nThe fee is waived if the person—\n\n(I) one; or\n\n(II) two.",
            UNIT_E,
        ),
        # A cross-reference that wrapped onto a new line.
        ("If—\n(i) one;\n(ii) two under clause\n(iii) of subparagraph (D).", UNIT_E),
        ("If—\n(i) one;\n(ii) two.\n(iii) and (iv) of paragraph (2) apply.", UNIT_E),
        ("If—\n(i) one;\n(ii) not excluded by clause\n(iii) alone.", UNIT_E),
        *(
            (f"If—\n(i) one;\n(ii) two, as in item\n(iii) {after}.", UNIT_E)
            for after in (
                "of subparagraph (D)",
                "of this section",
                "of such clause",
                "of the paragraph",
                "of title 42",
                "of section 5",
                "and (iv)",
                "or (iv)",
                "to (v)",
                "through (v)",
            )
        ),
        *(
            (f"If—\n(i) one;\n(ii) two, {before}\n(iii) alone.", UNIT_E)
            for before in (
                "see clause",
                "see clauses",
                "see Clause",
                "see subclause",
                "see paragraph",
                "see section",
                "see subparagraphs",
                "under",
            )
        ),
        # A list of references that wrapped before its last label.
        (
            "If—\n(i) one;\n(ii) a person described in clause (i), (ii), or\n"
            "(iii) who is not a parent.",
            UNIT_E,
        ),
        (
            "If—\n(i) a person described in clause (i) or\n(ii) who is not a parent.",
            UNIT_E,
        ),
        (
            "If—\n(I) one;\n(II) the sum of the amounts in subclauses (I), (II),\n"
            "(III) for the year.",
            UNIT_E_I,
        ),
        (
            "If—\n(I) one:\n(aa) a parent;\n(bb) a person described in item (aa), (bb), "
            "or\n(cc) who is not a student;\n(II) two.",
            UNIT_E_I,
        ),
        # The unit's own label below other words.
        ("A person—\n(E) qualifies if—\n(i) one;\n(ii) two.", UNIT_E),
        # Another indent.
        ("If—\n(i) one:\n  (I) a;\n    (II) b;\n(ii) two.", UNIT_E),
        ("If—\n(i) one;\n  (ii) two;\n(iii) three.", UNIT_E),
        ("If—\n(i) one;\n(ii) two;\n\u00a0(iii) three.", UNIT_E),
        ("If—\n  (i) one:\n(I) a;\n(II) b;\n  (ii) two.", UNIT_E),
        # Labels the run cannot place: attached, listed, bracketed.
        ("If—\n(i) one;\n(ii) two;\n(iii)(I) three;", UNIT_E),
        ("If—\n(i) one;\n(ii) two;\n(iii), (iv) Repealed.", UNIT_E),
        ("If—\n(i) one;\n(ii) two;\n[(iii) Repealed.]", UNIT_E),
        # Inside a sentence.
        ("If (i) one, (ii) two, or (iii) three.", UNIT_E),
        ("If—\n(i) one; (ii) two; or\n(iii) three.", UNIT_E),
        # Ninth item (ii) or second clause (ii)?
        (
            _list("i", "I", "II", *(x * 2 for x in "abcdefgh"), "ii"),
            UNIT_E,
        ),
        (
            _list(
                *("i", "I", "aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"),
                *("ii", "II"),
            ),
            UNIT_E,
        ),
    ],
)
def test_a_list_that_is_not_exactly_the_level_keeps_the_flat_reading(text, unit):
    assert leaf_paragraph_roman_items(text, unit) == ()
    # A section address never opens the rule, so it shows the flat reading.
    assert _paths(text, unit) == _paths(text, "us/statute/20/9999")


@pytest.mark.parametrize(
    "words",
    [
        "not described in clause (i), or",
        "described in paragraph (3)(A)(i) or (ii), or",
        "described in subsection (b)(1)(A)(ii), or",
        "described in this clause (ii); or",
        "not described in clause (i) or this clause (ii), or",
        "as set by",
    ],
)
def test_an_item_may_end_in_a_reference(words):
    text = f"If—\n(i) one;\n(ii) a person {words}\n(iii) a parent."
    assert _paths(text, UNIT_E) == ["i", "ii", "iii"]


def test_the_words_of_another_record_do_not_refuse_a_list():
    other = "A person not excluded by clause\n\x1e\n"
    text = f"{other}(i) one;\n(ii) two."
    items = leaf_paragraph_roman_items(text, UNIT_E, start=len(other))
    assert [item.path for item in items] == [("i",), ("ii",)]


def test_an_own_label_that_reads_like_an_item_keeps_the_flat_reading():
    # The flat path of the unit's own (i) would be that of its item (I).
    text = f"(i) {_list('I', 'II')}"
    assert leaf_paragraph_roman_items(text, UNIT_E_I) == ()


def test_numbered_parts_before_the_list_keep_the_earlier_reading():
    text = (
        "The allotment follows. (1) Income counts. (2) Assets do not. (3) Fees do "
        "not. A household qualifies if it is—\n\n(i) a student; or\n\n(ii) a parent."
    )
    assert _paths(text, UNIT_E) == ["1", "2", "3", "3/i", "3/ii"]
    assert _paths(text, UNIT_E) == _paths(text, "us/statute/20/9999")


def test_an_outline_inside_the_items_keeps_the_earlier_reading():
    text = (
        "See 42 U.S.C. 7.\n\n(I) (a) fees. (1) two; and (2) Income counts. (b) fees."
        "\n\n(II) (b) under subsection"
    )
    earlier = _paths(text, "us/statute/20/9999")
    assert "a/1" in "\n".join(earlier)
    assert _paths(text, UNIT_E_I) == earlier


@pytest.mark.parametrize(
    ("body", "labels"),
    [
        ("(I) the lesser of (a) one or (b) two;\n\n(II) three.", ["i", "ii"]),
        ("(I) (a) one; or (b) two;\n\n(II) three.", ["i", "ii"]),
    ],
)
def test_labels_inside_a_sentence_leave_the_list_as_it_is(body, labels):
    assert _paths(f"If—\n\n{body}", UNIT_E_I) == labels


@pytest.mark.parametrize("omitted", ["Omitted.", "Omitted", "(omitted)"])
@pytest.mark.parametrize(("labels", "unit"), LABEL_ROWS)
def test_an_omitted_item_asks_for_nothing(labels, unit, omitted):
    text = (
        f"{CHAPEAU}\n\n({labels[0]}) {CONDITIONS[0]}\n\n({labels[1]}) {omitted}"
        f"\n\n({labels[2]}) {CONDITIONS[2]}"
    )
    content = _module(
        unit,
        source=unit,
        excerpts=[f"({labels[0]}) {CONDITIONS[0]}", f"({labels[2]}) {CONDITIONS[2]}"],
        facts=(FACTS[0], FACTS[2]),
    )
    assert _structure_issues(content, text, unit, (FACTS[0], FACTS[2])) == []


@pytest.mark.parametrize(
    "words",
    [
        "Omitted amounts are added back.",
        "omitted wages count; and",
        "Omitted. The Secretary shall add back such amounts.",
        "(omitted) amounts are added back.",
    ],
)
@pytest.mark.parametrize(
    ("labels", "unit"), [(("i", "ii", "iii"), UNIT_E), (("I", "II", "III"), UNIT_E_I)]
)
def test_an_item_that_only_begins_with_the_word_stays_a_duty(labels, unit, words):
    text = _body(labels).replace(CONDITIONS[1], words)
    excerpts = [f"({labels[index]}) {CONDITIONS[index]}" for index in (0, 2)]
    facts = [FACTS[0], FACTS[2]]
    content = _module(unit, source=unit, excerpts=excerpts, facts=facts)
    missed = _missed(_structure_issues(content, text, unit, facts))
    assert len(missed) == 1, missed
    assert f"Source branch ({labels[1]}) at" in missed[0]


@pytest.mark.parametrize("dash", ["-", "\u2013"])
@pytest.mark.parametrize("cited_dash", ["-", "\u2013"])
def test_a_citation_with_either_dash_covers_its_item_only(dash, cited_dash):
    unit = f"us/statute/42/9999w{dash}4/b/3/A"
    text = _body(("i", "ii", "iii"))
    source = f"42 U.S.C. 9999w{cited_dash}4(b)(3)(A)(ii)"
    assert rule_source_us_code_chains(source, unit) == (("b", "3", "a", "ii"),)
    content = _module(unit, source=source, excerpts=[CHAPEAU], facts=FACTS[1:2])
    missed = _missed(_structure_issues(content, text, unit, FACTS[1:2]))
    assert len(missed) == 2, missed
    assert not any("Source branch (ii) at" in x for x in missed)
    for other in ("9999w4", "9999w", f"9999w{cited_dash}5", f"9999{cited_dash}w4"):
        assert rule_source_us_code_chains(f"42 U.S.C. {other}(b)(3)(A)", unit) == ()


@pytest.mark.parametrize("dash", ["-", "\u2013"])
def test_a_dashed_section_reads_and_cites_with_either_dash(dash):
    unit = "us/statute/42/9999w\u20134/b/3/A"
    labels = ("i", "ii", "iii")
    text = _body(labels)
    quotes = [f"({a}) {b}" for a, b in zip(labels, CONDITIONS, strict=True)]
    source = f"42 U.S.C. 9999w{dash}4(b)(3)(A)"
    short = _module(unit, source=source, excerpts=quotes[:1], facts=FACTS[:1])
    assert len(_missed(_structure_issues(short, text, unit, FACTS[:1]))) == 2
    full = _module(unit, source=source, excerpts=quotes, facts=FACTS)
    assert _structure_issues(full, text, unit, FACTS) == []
    for quote in quotes:
        assert not _scope_refused(unit, text, source, quote)


@pytest.mark.parametrize(
    ("cited", "items"),
    [
        ("(z)(1)(E)(i), (iii)", ["i", "iii"]),
        ("(z)(1)(E)(i)-(iii)", ["i", "ii", "iii"]),
        ("(z)(1)(E)(i)\u2013(iii)", ["i", "ii", "iii"]),
        ("(z)(1)(E)(i) through (iii)", ["i", "ii", "iii"]),
        # Not one list or range of the unit's own items.
        ("(z)(1)(E), (i)", []),
        ("(z)(1)(E)(i)(i), (ii)", []),
        ("(z)(1)(E)(i), (ii)(i)", []),
        ("(z)(1)(E)(i), (b)", []),
        ("(z)(1)(E)(i)-(b)", []),
        ("(z)(1)(E)(b), (i)", []),
        ("(z)(1)(E)(b)-(ii)", []),
        ("(z)(1)(E)(iii)-(i)", []),
        ("(z)(1)(E)(ii)-(ii)", []),
    ],
)
def test_a_cited_list_names_only_items_of_the_units_own_list(cited, items):
    chains = rule_source_us_code_chains(f"20 U.S.C. 9999{cited}", UNIT_E)
    assert chains == tuple(("z", "1", "e", item) for item in items)


@pytest.mark.parametrize("omitted", ["Omitted.", "Omitted", "(omitted)", "(omitted)."])
def test_an_omitted_item_with_any_label_is_no_part(omitted):
    labels = "i I aa AA BB bb II ii iii iv v vi vii viii".split()
    text = _list(*labels)
    paths = _paths(text, UNIT_E)
    assert len(paths) == len(labels)
    for index, label in enumerate(labels):
        gone = text.replace(f"condition {label} holds;", omitted)
        assert gone != text
        assert _paths(gone, UNIT_E) == paths[:index] + paths[index + 1 :], label


def test_windows_line_ends_read_alike():
    text = _list("i", "ii", "iii").replace("\n", "\r\n")
    assert _paths(text, UNIT_E) == ["i", "ii", "iii"]
