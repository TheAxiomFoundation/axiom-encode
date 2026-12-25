"""A deferral accounts only for the sentences that need the provision it names."""

import functools

import pytest
import yaml

from axiom_encode.harness import deferral_scope as scope
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT = "us/statute/26/9999"
BASE = "us:statutes/26/9999"
CREDIT = "The credit is 10 percent of qualified wages."
INCREASE = "If the worker is a veteran, the credit is increased by $500."
SUPPLEMENT = (
    "The training supplement is the amount determined under section 8888(c) "
    "of this title."
)
SOURCE = f"(a) Credit {CREDIT}\n\n(b) Veterans {INCREASE} {SUPPLEMENT}"
REASON = "Cannot be computed until 26 U.S.C. 8888(c) is encoded."


def _rule(name, formula, excerpt, path, **fields):
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Money",
        "period": "Year",
        "unit": "USD",
        "source": f"26 U.S.C. 9999{path}",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": UNIT, "excerpt": excerpt},
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        **fields,
    }


RATE = _rule("credit_rate", "0.10", CREDIT, "(a)", kind="parameter", dtype="Rate")
AMOUNT = _rule("veteran_increase", "500", INCREASE, "(b)", kind="parameter")
BASE_CREDIT = _rule("base_credit", "credit_rate * qualified_wages", CREDIT, "(a)")
FULL_CREDIT = _rule(
    "credit",
    "if worker_is_veteran: base_credit + veteran_increase else: base_credit",
    INCREASE,
    "(b)",
)
RULES = [RATE, AMOUNT, BASE_CREDIT, FULL_CREDIT]


def _cases(outputs):
    def case(name, veteran, wages, base, credit):
        values = {"base_credit": base, "credit": credit}
        return {
            "name": name,
            "period": {
                "period_kind": "tax_year",
                "start": "2026-01-01",
                "end": "2026-12-31",
            },
            "input": {
                f"{BASE}#input.worker_is_veteran": veteran,
                f"{BASE}#input.qualified_wages": wages,
            },
            "output": {f"{BASE}#{name}": values[name] for name in outputs},
        }

    return [
        case("veteran", True, 20000, 2000, 2500),
        case("not_a_veteran", False, 20000, 2000, 2000),
        case("other_wages", False, 30000, 3000, 3000),
    ]


def _analyze(rules, deferred, *, source=SOURCE, unit=UNIT, reason=REASON, cases=None):
    module = {"source_verification": {"corpus_citation_path": unit}}
    if deferred:
        module["deferred_outputs"] = [
            {"output": output, "reason": reason} for output in deferred
        ]
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": module,
            "rules": rules,
            "inputs": [
                {
                    "name": name,
                    "entity": "Person",
                    "dtype": dtype,
                    "period": "Year",
                }
                for name, dtype in (
                    ("worker_is_veteran", "Boolean"),
                    ("qualified_wages", "Money"),
                )
            ],
        },
        sort_keys=False,
    )
    if cases is None:
        cases = _cases([rule["name"] for rule in rules if rule["kind"] == "derived"])
    return sc.analyze_complete_source_unit(
        content,
        source,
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
    ).issues


DEFER_B = [f"{BASE}/b#training_supplement"]


def _checks(issues):
    return {getattr(issue, "check", None) for issue in issues}


OUTPUT = "complete-source-unit:formula-output/branch-without-output"
CONTROL = "complete-source-unit:formula-output/control-without-output"
STRUCTURE = "complete-source-unit:structure/branch-unencoded"
WITNESS = "complete-source-unit:tests/formula-branch-unwitnessed"
PAIR = "complete-source-unit:tests/exception-pair-missing"


def test_module_that_encodes_the_owed_sentence_passes():
    assert _analyze(RULES, DEFER_B) == ()


def test_module_that_leaves_out_the_owed_sentence_is_refused():
    # The amount alone is on file, so numeric recall has nothing to say.
    issues = _analyze([RATE, AMOUNT, BASE_CREDIT], DEFER_B)

    assert _checks(issues) == {OUTPUT, CONTROL, PAIR}
    missing = next(issue for issue in issues if issue.check == OUTPUT)
    assert "This sentence does not need it" in missing
    assert INCREASE in missing


def test_owed_sentence_needs_its_own_cases():
    without_veteran = _cases(["base_credit", "credit"])[1:]

    assert _checks(_analyze(RULES, DEFER_B, cases=without_veteran)) == {WITNESS, PAIR}


def test_unit_without_branches_keeps_the_owed_sentence():
    unit = "us/regulation/7/999/4/c/2"
    source = (
        "If the sponsor is a veteran, the exclusion is 20 percent of income. "
        "The sponsor income is determined under § 999.9(b)."
    )
    deferred = ["us:regulations/7-cfr/999/4/c/2#sponsor_income"]
    issues = _analyze(
        [],
        deferred,
        source=source,
        unit=unit,
        reason="Cannot be computed until § 999.9(b) is encoded.",
        cases=[],
    )

    assert {OUTPUT, CONTROL} <= _checks(issues)


def test_child_branch_of_owed_sentences_is_not_covered_by_the_parent_deferral():
    source = (
        f"(a) Credit {CREDIT}\n\n(b) Veterans {SUPPLEMENT}\n"
        "(1) Color The certificate shall be blue.\n"
        "(2) Shape The certificate of the training supplement shall be round."
    )
    issues = _analyze([RATE, BASE_CREDIT], DEFER_B, source=source)

    assert [issue.subject.branch for issue in issues if issue.check == STRUCTURE] == [
        "b/1"
    ]


BONUS = "The bonus is the amount determined under section 7777 of this title."
BONUS_REASON = "Cannot be computed until 26 U.S.C. 7777 is encoded."
UNDER_151 = "If the worker is a veteran under section 151(d), the credit is $500."
GENERAL = "Except as provided in paragraph (2), the credit is increased by 20 percent."
ITEM = "(1) Income under $500 is excluded."
CITED = "amount determined under section 8888(c) of this title"


@pytest.mark.parametrize(
    ("body", "deferred", "owed"),
    [
        (f"{INCREASE} {SUPPLEMENT}", {"b": REASON}, [INCREASE]),
        (f"{SUPPLEMENT} {INCREASE}", {"b": REASON}, [INCREASE]),
        # The reader finds no branch behind a glued label.
        (f"(1) In general {INCREASE} (2) More {SUPPLEMENT}", {"b": REASON}, [INCREASE]),
        # A second awaited section, not named, then named.
        (f"{SUPPLEMENT} {INCREASE} {BONUS}", {"b": REASON}, [f"{INCREASE} {BONUS}"]),
        (
            f"{SUPPLEMENT} {INCREASE} {BONUS}",
            {"b": REASON, "B": BONUS_REASON},
            [INCREASE],
        ),
        # The deferral of a paragraph releases it inside an owed sentence.
        (
            f"{BONUS} It is paid for:\n(1) wages over $500; and\n(2) the {CITED}.",
            {"b": BONUS_REASON, "b/2": REASON},
            [],
        ),
        (
            f"{BONUS} Pay covers:\n(1) wages over $500; and\n(2) the {CITED}.",
            {"b": BONUS_REASON, "b/2": REASON},
            ["Pay covers:\n(1) wages over $500; and"],
        ),
        # Another section in the reason releases nothing by itself.
        (
            f"{UNDER_151} {SUPPLEMENT}",
            {"b": f"Section 151(d) is encoded. {REASON}"},
            [UNDER_151],
        ),
        (f"(1) Rule {GENERAL} (2) More {SUPPLEMENT}", {"b": REASON}, [GENERAL]),
        # A section that the reason calls missing counts in any words.
        (
            f"{SUPPLEMENT} Fuel, as section 7777 has it, is taxed at 5 percent.",
            {
                "b": "Cannot be computed until 26 U.S.C. 8888(c) and 26 U.S.C. 7777 are encoded."
            },
            [],
        ),
        (
            f"These are excluded: {ITEM} (2) The {CITED} is excluded.",
            {"b": REASON},
            [ITEM],
        ),
        # Sentences that lean on the one with the citation stay released.
        (f"{SUPPLEMENT} The training supplement may not exceed $5.", {"b": REASON}, []),
        (f"{SUPPLEMENT} Such supplement is rounded to $10.", {"b": REASON}, []),
        (f"{SUPPLEMENT} The amount so determined is halved.", {"b": REASON}, []),
        (
            f"The credit is half the training supplement. {SUPPLEMENT}",
            {"b": REASON},
            [],
        ),
        (
            f"(1) Half the amount under paragraph (2). (2) {SUPPLEMENT}",
            {"b": REASON},
            [],
        ),
        # The operands of one computation, and one sentence.
        (f"The sum of: (1) 20 percent of wages. (2) The {CITED}.", {"b": REASON}, []),
        (f"{INCREASE[:-1]}, and the supplement is the {CITED}.", {"b": REASON}, []),
    ],
)
def test_owed_sentences(body, deferred, owed):
    source = f"(a) Credit {CREDIT}\n\n(b) Veterans {body}"
    records = [
        {"output": f"{BASE}/{path}#output", "reason": reason}
        for path, reason in deferred.items()
    ]
    covered, issues = sc._deferred_coverage(
        {"module": {"deferred_outputs": records}},
        corpus_citation_path=UNIT,
        source_text=source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=UNIT),
    )

    assert issues == []
    found = [source[start:end].strip() for start, end in scope.owed_spans(covered)]
    assert len(found) == len(owed), found
    assert all(text.endswith(end) for text, end in zip(found, owed, strict=True))


def _coverage(body, reason, **fields):
    source = f"(a) Credit {CREDIT}\n\n(b) Veterans {body}"
    record = {"output": DEFER_B[0], "reason": reason, **fields}
    covered, issues = sc._deferred_coverage(
        {"module": {"deferred_outputs": [record]}},
        corpus_citation_path=UNIT,
        source_text=source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=UNIT),
    )
    return source, covered, issues


def _owed(body, reason=REASON, **fields):
    source, covered, issues = _coverage(body, reason, **fields)
    assert not issues
    return [source[a:b].strip() for a, b in scope.owed_spans(covered)]


@pytest.mark.parametrize("lead", ["", "\n", "The amount is determined as follows: "])
def test_paragraph_after_heading_or_list_lead(lead):
    body = f"{lead}(1) In general {SUPPLEMENT} (2) Reduction The amount determined under paragraph (1) shall be reduced by $90."
    assert _owed(body) == []


@pytest.mark.parametrize("label", ["2", "c"])
def test_reference_does_not_label_the_sentence(label):
    body = f"(1) Under paragraph (2), {SUPPLEMENT} The bonus under paragraph ({label}) is $500."
    assert _owed(body) == [f"The bonus under paragraph ({label}) is $500."]


@pytest.mark.parametrize(
    "ending",
    [
        "Such supplement is rounded to the nearest $10.",
        "Such supplement shall not be paid if the worker is a minor.",
        "The supplement is rounded to the nearest $10.",
    ],
)
def test_later_use_leaves_intervening_rule_owed(ending):
    assert _owed(f"{SUPPLEMENT} {INCREASE} {ending}") == [INCREASE]


@pytest.mark.parametrize("independent", [INCREASE, UNDER_151])
def test_separate_blockers_leave_only_independent_rule_owed(independent):
    assert _owed(
        f"{SUPPLEMENT} {BONUS} {independent}",
        "Cannot be computed until section 8888(c) and section 7777 are encoded.",
        blocked_by=["us:statutes/26/8888#supplement", "us:statutes/26/7777#bonus"],
    ) == [independent]


@pytest.mark.parametrize("detail", ["in 2026", "at age 65"])
def test_incidental_number_is_not_a_section(detail):
    increase = INCREASE.replace("veteran", f"veteran {detail}")
    assert _owed(
        f"{SUPPLEMENT} {increase}",
        f"The supplement {detail} cannot be computed until 26 U.S.C. 8888(c) is encoded.",
    ) == [increase]


@pytest.mark.parametrize("unit", ["section", "subsection"])
@pytest.mark.parametrize(
    "rule",
    [
        "If the worker is a veteran, the credit under this {} is increased by $500.",
        "The bonus under this {} is $500.",
        "This {} provides a $500 bonus.",
        "(2) This {} provides a $500 bonus.",
        "The bonus under this {} applies if the worker served.",
    ],
)
def test_self_reference_does_not_excuse_independent_rule(unit, rule):
    sentence = rule.format(unit)
    assert _owed(f"{SUPPLEMENT} {sentence}") == [sentence]


@pytest.mark.parametrize(
    "item",
    [
        "(2) Each veteran receives an increase of $500 if the worker served.",
        "(2) A minor receives $50.",
    ],
)
def test_receives_starts_independent_list_sentence(item):
    assert _owed(f"The following apply: (1) The {CITED}. {item}") == [item]


@pytest.mark.parametrize(
    "body",
    [
        f"{SUPPLEMENT} Payments under this subsection are final.",
        f"{SUPPLEMENT} Payments under this section are final.",
        f"{SUPPLEMENT} The training supplement under this section is capped at $500.",
    ],
)
def test_local_references(body):
    assert _owed(body) == []


def test_only_external_citations_are_awaited():
    assert scope.awaited_sections(
        "26 U.S.C. 9999 depends on § 999.9 and section 151 in 2026 at age 65.",
        corpus_citation_path=UNIT,
    ) == {"999.9", "151"}


def test_unbound_reason_releases_entire_scope():
    assert scope.released_sentences(
        [(0, 4), (5, 9)],
        source_text="One. Two.",
        awaited=set(),
        path=("b",),
        needs_dependency=lambda _: False,
    ) == ((0, 4), (5, 9))


def test_note_only_for_owed_text():
    branch = sc.SourceStructureBranch(
        ("b",), "subsection", "b", INCREASE, 0, len(INCREASE)
    )
    assert sc._owed_sentence_note(branch, scope.DeferredPaths()) == ""


def test_new_label_family_ends_a_list():
    pieces = ["Items: ", "(1) The fee. ", "(b) Veterans"]
    source = "".join(pieces)
    end = source.index("(b)")
    assert scope.sentence_spans(
        [(0, 7, pieces[0]), (7, end, pieces[1]), (end, len(source), pieces[2])],
        source_text=source,
    ) == ((0, end), (end, len(source)))


# Abridged from the review, retaining the operative labels and references.
@pytest.mark.parametrize(
    ("source", "section", "unit"),
    [
        (
            "(b) Resources of sponsor (1)(A) The resources of a sponsor … section 1382b of this title. "
            "(B) The amount determined under subparagraph (A) shall be reduced by …",
            "1382b",
            "us/statute/42/1382j",
        ),
        (
            "(f) Definitions (1)(A) The term “qualified tuition and related expenses” means … section 151. "
            "(B) Exception for education involving sports, etc. Such term does not include expenses …",
            "151",
            "us/statute/26/25A",
        ),
        (
            "(f) Dependents (1) The term “dependent” means an individual described in section 152 of this title. "
            "(2) The credit is increased by $500 for each dependent.",
            "152",
            "us/statute/26/32",
        ),
    ],
)
def test_statutory_dependencies(source, section, unit):
    clauses = sc._source_clause_spans(
        source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=unit),
        corpus_citation_path=unit,
    )
    spans = scope.sentence_spans(clauses, source_text=source)
    assert (
        scope.released_sentences(
            spans,
            source_text=source,
            awaited={section},
            path=(source[1],),
            needs_dependency=lambda text: section in text,
        )
        == spans
    )
    assert len(spans) == 2


@pytest.mark.parametrize(
    "ending",
    [
        "Such supplement is rounded to the nearest $10.",
        "Such supplement shall not be paid if the worker is a minor.",
    ],
)
def test_encoded_increase_and_deferred_supplement(ending):
    source = f"(a) Credit {CREDIT}\n\n(b) Veterans {SUPPLEMENT} {INCREASE} {ending}"
    rules = RULES + (
        [_rule("rounding", "10", ending, "(b)", kind="parameter")]
        if "$10" in ending
        else []
    )
    assert _analyze(rules, DEFER_B, source=source) == ()


@pytest.mark.parametrize("noun", ["credit", "bonus"])
def test_unrelated_such_does_not_link_to_supplement(noun):
    sentence = f"Such {noun} is capped at $20."
    assert _owed(f"{SUPPLEMENT} {INCREASE} {sentence}") == [f"{INCREASE} {sentence}"]


def test_unlabelled_sentence_inherits_paragraph():
    body = f"Rules follow. (1) General rules apply. {SUPPLEMENT} (2) A payment under paragraph (1) is exempt."
    assert _owed(body) == ["(b) Veterans Rules follow. (1) General rules apply."]


def test_branch_label_applies_to_a_later_paragraph():
    body = (
        f"Rules follow. (1) {SUPPLEMENT} (2) A payment under subsection (b) is exempt."
    )
    assert _owed(body) == ["(b) Veterans Rules follow."]


def test_receives_with_a_dependency_still_defers():
    assert (
        _owed(
            f"The following apply: (1) The {CITED}. (2) Each veteran receives the amount under paragraph (1)."
        )
        == []
    )


@pytest.mark.parametrize("missing", ["source", "reason"])
def test_every_blocker_still_needs_branch_evidence(missing):
    _, covered, issues = _coverage(
        SUPPLEMENT if missing == "source" else f"{SUPPLEMENT} {BONUS}",
        "Cannot be computed until section 8888(c) is encoded."
        if missing == "reason"
        else "Cannot be computed until section 8888(c) and section 7777 are encoded.",
        blocked_by=["us:statutes/26/8888#supplement", "us:statutes/26/7777#bonus"],
    )
    assert issues and not covered


UNDER_THIS = "amount determined under this subsection shall be"
FOR_ANY_MONTH = "amount determined for any month under this subsection shall be"
BY_THE_SECRETARY = "amount determined by the Secretary under this subsection shall be"
FOR_THE_YEAR = "amount determined for the taxable year under this section shall be"
NEAREST = "rounded to the nearest one-hundredth of one percent"
NUMBERS = {"90": "$90", "10": "$10", "500": "$500", "0.20": "20 percent"}


def _module_issues(body):
    """The findings for a module that defers (b) and has only its numbers."""

    numbers = [
        _rule(f"number_{index}", number, body, "(b)", kind="parameter")
        for index, (number, words) in enumerate({**NUMBERS, "0.0001": NEAREST}.items())
        if words in body
    ]
    source = f"(a) Credit {CREDIT}\n\n(b) Veterans {body}"
    return _analyze([RATE, BASE_CREDIT, *numbers], DEFER_B, source=source)


@pytest.mark.parametrize(
    "body",
    [
        f"{SUPPLEMENT} The {UNDER_THIS} reduced by $90.",
        f"{SUPPLEMENT} Any {UNDER_THIS} rounded to the nearest $10.",
        f"(1) In general {SUPPLEMENT} (2) Reduction The {UNDER_THIS} reduced by $90.",
        f"{SUPPLEMENT} However, the rate determined under this subsection shall be {NEAREST}.",
        f"{SUPPLEMENT} Any amount computed under this section is halved if it exceeds $90.",
        f"{SUPPLEMENT} Any amount calculated under this section is halved if it exceeds $90.",
        f"{SUPPLEMENT} The {FOR_ANY_MONTH} reduced by $90.",
        f"(1) In general {SUPPLEMENT} (2) Reduction The {FOR_ANY_MONTH} reduced by $90.",
        f"{SUPPLEMENT} The {BY_THE_SECRETARY} reduced by $90.",
        f"{SUPPLEMENT} The {FOR_THE_YEAR} rounded to the nearest $10.",
    ],
)
def test_an_amount_determined_here_waits_with_the_deferral(body):
    assert _owed(body) == []
    assert _module_issues(body) == ()


@pytest.mark.parametrize(
    "rule",
    [
        "Once the income is determined by March, the bonus under this subsection is $500.",
        # "Determined" is too far away to say anything about the bonus.
        "A worker who is determined to be a veteran of the armed forces shall be paid "
        "a bonus of $500 under this subsection.",
    ],
)
def test_another_thing_determined_does_not_link_the_rule(rule):
    assert _owed(f"{SUPPLEMENT} {rule}") == [rule]


@pytest.mark.parametrize(
    "tips",
    [
        "the tips that the worker receives",
        "the tips which the worker receives",
        "the tips that are paid to the worker",
        "the tips of a worker who is a veteran",
        "the tips of the worker",
    ],
)
def test_a_relative_clause_does_not_make_an_item_a_sentence(tips):
    body = f"The supplement is the sum of: (1) The {CITED}. (2) 20 percent of {tips}."
    assert _owed(body) == []


SUM = f"The training supplement is the sum of: (1) The {CITED}."


@pytest.mark.parametrize(
    "operand",
    [
        "20 percent of wages if the worker is a veteran.",
        "$90 if the worker is a veteran.",
        "$90 unless the worker is a minor.",
        "$90 for a veteran.",
    ],
)
def test_a_condition_does_not_make_an_item_a_sentence(operand):
    body = f"{SUM} (2) {operand}"
    assert _owed(body) == []
    assert _module_issues(body) == ()


def test_a_sentence_that_opens_with_its_condition_stays_a_sentence():
    item = "(2) If the worker is a veteran, the bonus is $90."
    assert _owed(f"{SUM} {item}") == [item]


@pytest.mark.parametrize("such", ["such worker", "said worker", "that worker"])
def test_such_worker_of_its_own_sentence_does_not_reach_back(such):
    trained = SUPPLEMENT.replace("The", "If a worker trains, the", 1)
    credit = f"If a worker is a veteran, the credit of {such} is increased by $500."
    assert _owed(f"{trained} {credit}") == [credit]


@pytest.mark.parametrize("name", ["taxable year", "individual"])
def test_other_such_words_of_their_own_sentence_stay_owed(name):
    trained = SUPPLEMENT.replace("The", f"For any {name}, the", 1)
    credit = f"If the {name} is exempt, the credit for such {name} is $500."
    assert _owed(f"{trained} {credit}") == [credit]


@pytest.mark.parametrize(
    ("old", "new", "label"),
    # Neither the (4) of "8888(c)(4)" nor the (s) of "worker(s)" is a paragraph here.
    [("8888(c)", "8888(c)(4)", "4"), ("The", "For the worker(s), the", "s")],
)
def test_labels_inside_the_words_do_not_label_the_sentence(old, new, label):
    bonus = f"The bonus under paragraph ({label}) is $500."
    body = f"{SUPPLEMENT.replace(old, new, 1)} {bonus}"
    assert _owed(body, REASON.replace(old, new)) == [bonus]


def test_a_percentage_under_this_subsection_is_a_rule_of_its_own():
    rule = "The bonus under this subsection is 20 percent of wages."
    assert _owed(f"{SUPPLEMENT} {rule}") == [rule]


def test_a_rule_under_this_paragraph_waits_with_it():
    assert _owed(f"{SUPPLEMENT} The bonus under this paragraph is $500.") == []


def test_section_numbers_in_other_forms():
    def awaited(reason):
        return scope.awaited_sections(reason, corpus_citation_path=UNIT)

    assert awaited("us:statutes/26/7777#bonus isn't encoded.") == {"7777"}
    # These follow the word "section" and are no section.
    assert awaited("The section 7777 percent rule isn't encoded.") == set()
    assert awaited("Section 7777 U.S.C. isn't encoded.") == set()


ALLOWED = f"There shall be allowed as a tax credit the {CITED}."


@pytest.mark.parametrize(
    "body",
    [
        f"{ALLOWED} No credit shall be allowed under this subsection if the worker is a minor.",
        f"{SUPPLEMENT} A supplement under this subsection shall not be paid if the worker is a minor.",
        f"{ALLOWED} No credit may be paid under this section if the worker is a minor.",
        f"{ALLOWED} No credit is allowable under this section if the worker is a minor.",
        f"{ALLOWED} A credit is not payable under this subsection if the worker is a minor.",
        f"{ALLOWED} Any credit provided under this subsection ends if the worker is a minor.",
        f"{ALLOWED} Any credit made under this subsection ends if the worker is a minor.",
    ],
)
def test_a_denial_of_the_awaited_quantity_waits_with_it(body):
    assert _owed(body) == []
    assert _module_issues(body) == ()


TRAINED = SUPPLEMENT.replace("The", "If a worker trains, the", 1)


@pytest.mark.parametrize(
    ("before", "rule"),
    [
        (
            SUPPLEMENT,
            "If the worker is a veteran, the credit under this subsection is increased by $500.",
        ),
        (
            SUPPLEMENT,
            "If the worker is a veteran, the bonus paid under this subsection is increased by $90.",
        ),
        (
            f"The following apply: (1) The {CITED}.",
            "(2) Each veteran receives an increase of $500 if the worker served.",
        ),
        (
            TRAINED,
            "If a worker is a veteran, the credit of such worker is increased by $500.",
        ),
        # The word before "under this subsection" isn't always the quantity.
        (
            TRAINED,
            "If the worker is a veteran, the credit allowed to a worker under this "
            "subsection is increased by $500.",
        ),
        (
            ALLOWED,
            "A bonus of $90 shall not be paid under this subsection if the worker is a minor.",
        ),
    ],
)
def test_a_rule_beside_the_awaited_quantity_stays_owed(before, rule):
    body = f"{before} {rule}"
    assert _owed(body) == [rule]
    assert {OUTPUT, CONTROL} & _checks(_module_issues(body))
