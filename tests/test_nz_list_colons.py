"""A formula in one paragraph isn't asked for the numbers of the next one (#3005).

Paragraphs (a) and (b) are the words that the issue quotes from regulation 17 of the
Social Security Regulations 2018. Every paragraph (c), the other laws and all modules
are made up.
"""

import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.nz_list_colons import nz_list_colons
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/regulation/regulation/public/2018/0202/regulation/17"
LEAD = "The base rate is as follows:"
A = (
    "for a single beneficiary under the age of 25 years, the maximum weekly rate of a "
    "benefit that the beneficiary would have been entitled to receive:"
)
B = "for a single beneficiary with 1 or more dependent children,—"
FIRST = (
    "the maximum weekly rate of a benefit that the beneficiary is entitled to receive, "
    "before any abatement or deduction; plus"
)
SECOND = (
    "the maximum annual rate of family tax credit (divided by 52) that is payable in "
    "respect of an eldest dependent child:"
)
ISSUE = f"2\n{LEAD}\na\n{A}\nb\n{B}\ni\n{FIRST}\nii\n{SECOND}\nc\n"
PLAIN = ISSUE + "for any other beneficiary, the maximum weekly rate of a benefit."
SAME = ISSUE + "for a couple, $52."
AGE = ISSUE + "for a beneficiary with a partner under the age of 18 years, $44."
COUNT = ISSUE + "for a couple with 2 or more dependent children, $44."

RATE, CREDIT = "weekly_benefit_rate", "annual_family_tax_credit_for_eldest_child"
SINGLE, CHILDREN = "beneficiary_is_single", "dependent_children_count"
EXACT = f"{RATE} + {CREDIT} / weeks"
IN_B = f"{SINGLE} and {CHILDREN} >= least_children"
CONSTANTS = {"least_children": (1, B), "age_limit": (25, A), "weeks": (52, SECOND)}
FACTS = [
    {SINGLE: single, CHILDREN: children, "age": age, RATE: 300, CREDIT: credit}
    for single, children, age, credit in [
        (True, 1, 30, 5200),
        (True, 2, 30, 2600),
        (True, 0, 24, 5200),
        (True, 0, 25, 5200),
        (True, 0, 26, 5200),
        (False, 0, 30, 5200),
        (False, 1, 30, 5200),
    ]
]


AFTER_1 = "1\nThis regulation sets the base rate.\n" + AGE
NO_NUMBER = AGE.removeprefix("2\n")
# The review's text: a list with capital letters inside paragraph (b).
CAPITALS = AGE.replace("child:\nc\n", "child:\nA\nif enrolled:\nB\nif employed:\nc\n")
TIMES = ISSUE + "for a couple, $44 multiplied by 2."
YEARLY = ISSUE + "for a couple, the annual allowance divided by 12."
UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"


def findings(law, formulas, *, citation=NZ, facts=FACTS, marked=False):
    """The findings on a module whose cases assert what the module gives."""

    def rule(name, kind, dtype, formula, quotes):
        return {
            "name": name,
            "kind": kind,
            "entity": "Person",
            "dtype": dtype,
            "period": "Week",
            "source": citation,
            "versions": [{"effective_from": "2020-01-01", "formula": formula}],
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "formula",
                            "source": {
                                "corpus_citation_path": citation,
                                "excerpt": quote,
                            },
                        }
                        for quote in quotes
                    ]
                }
            },
        }

    rules = [
        rule(name, "parameter", "Integer", str(value), [quote])
        for name, (value, quote) in CONSTANTS.items()
    ]
    quotes = [LEAD, A, B, FIRST, SECOND]
    rules += [
        rule(name, "derived", "Money", text, quotes) for name, text in formulas.items()
    ]
    constants = {name: value for name, (value, _quote) in CONSTANTS.items()}
    cases = []
    for number, given in enumerate(facts):
        known = {**constants, **given}
        for name, text in formulas.items():
            run = sc._execute_formula_text(
                text, environment=known, constant_environment=constants
            )
            known[name] = float(sc._formula_execution_runtime_value(run))
        output = {name: known[name] for name in formulas}
        case = {"name": f"case {number}", "period": "2021-01-01"}
        cases.append({**case, "input": given, "output": output})
    labels = [
        [match.start(), match.end(), "label"]
        for match in re.finditer(r"^(?:[0-9]|[A-Z]|[a-z]{1,2})$", law, re.MULTILINE)
    ]
    marks = parse_publisher_spans(labels, body=law, citation_path=citation)
    return sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        law,
        corpus_citation_path=citation,
        publisher_spans=marks if marked else None,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def base_rate(in_b=EXACT, condition=IN_B, last="0"):
    other = f"if {SINGLE} and age < age_limit: {RATE} else: {last}"
    return {"base_rate": f"if {condition}: {in_b} else: {other}"}


def passes(law, formulas, **options):
    """Whether the formula check accepts a module."""

    found = [
        getattr(issue, "check", None) for issue in findings(law, formulas, **options)
    ]
    return UNWITNESSED not in found


@pytest.fixture
def as_on_main(monkeypatch):
    """What a call gives without any such colon, after checking that it's the same."""

    def compare(read):
        now = read()
        with monkeypatch.context() as patch:
            patch.setattr(sc, "nz_list_colons", lambda *_: frozenset())
            assert now == read()
        return now

    return compare


# --- the list of the issue ----------------------------------------------------


@pytest.mark.parametrize("law", [PLAIN, SAME, AGE, COUNT, AFTER_1, NO_NUMBER, CAPITALS])
def test_the_right_rule_passes_whatever_the_next_paragraph_prints(law):
    assert passes(law, base_rate())
    assert passes(law, base_rate(f"{CREDIT} / 52 + {RATE}"))
    assert passes(law, {"rate_b": EXACT, **base_rate("rate_b")})
    assert passes(law, base_rate(), marked=True)


@pytest.mark.parametrize("law", [AGE, COUNT, CAPITALS])
@pytest.mark.parametrize(
    "formula",
    [
        RATE,
        f"{CREDIT} / weeks",
        f"{RATE} + {CREDIT}",
        f"{RATE} + {CREDIT} * weeks",
        f"{RATE} + {CREDIT} / 12",
    ],
)
def test_a_wrong_formula_is_refused(law, formula):
    assert not passes(law, base_rate(formula))
    assert not passes(law, base_rate(formula), marked=True)


@pytest.mark.parametrize(
    "module",
    [
        base_rate(f"({RATE} + {CREDIT}) / weeks"),
        base_rate(f"{RATE} + annual_parking_fee / weeks"),
        base_rate(condition=f"{SINGLE} and {CHILDREN} == least_children"),
        base_rate(condition=f"{SINGLE} and {CHILDREN} > least_children"),
        base_rate(condition=SINGLE),
        base_rate(last=f"{RATE} + {CREDIT} / weeks + 0"),
    ],
)
def test_a_limit_of_the_formula_check_stays(module, as_on_main):
    # Main accepts these if (c) prints no number, and refuses them if it does only
    # because of that number.
    facts = [{**given, "annual_parking_fee": 1040} for given in FACTS]
    assert as_on_main(lambda: passes(PLAIN, module, facts=facts))
    assert passes(AGE, module, facts=facts)


def test_a_complete_module_has_no_findings(monkeypatch):
    partner = "for a beneficiary with a partner under the age of 18 years, $44."
    monkeypatch.setitem(CONSTANTS, "partner_age_limit", (18, partner))
    monkeypatch.setitem(CONSTANTS, "partner_rate", (44, partner))
    facts = [{**given, "has_partner": False, "partner_age": 0} for given in FACTS]
    couple = {**facts[-2], "has_partner": True}
    facts += [{**couple, "partner_age": age} for age in (17, 18, 19)]
    in_c = "if has_partner and partner_age < partner_age_limit: partner_rate else: 0"

    def read(module):
        return [
            getattr(issue, "check", None)
            for issue in findings(AGE, module, facts=facts, marked=True)
        ]

    assert read(base_rate(last=f"({in_c})")) == []
    undivided = base_rate(f"{RATE} + {CREDIT}", last=f"({in_c})")
    assert read(undivided) == [UNWITNESSED]
    # A limit: the module names the $44 and gives nothing for (c). Main refuses it, as
    # it refuses the right one. With a semicolon after (b), it passes there.
    assert read(base_rate()) == []


@pytest.mark.parametrize("law", [TIMES, YEARLY])
def test_a_computation_in_the_next_paragraph_keeps_the_clause_whole(law, as_on_main):
    assert not as_on_main(lambda: passes(law, base_rate()))
    assert not as_on_main(lambda: passes(law, base_rate(RATE)))


def test_other_countries_keep_the_whole_clause():
    us = "us/regulation/7/1"
    assert UNWITNESSED in [i.check for i in findings(AGE, base_rate(), citation=us)]


# --- amounts that one formula adds up -----------------------------------------

ALL = "The weekly payment includes all these amounts:"
FOLLOWS = "The weekly payment is as follows:"
BASIC = "a\nthe basic allowance of $2;\nb"
RENT = "the annual rent divided by 52"
LEVY = "the annual levy divided by 52"
BOTH = f"both of these amounts,\u2014\ni\n{RENT}:\nii\n{LEVY}"
COUPLE = "(if person_is_in_a_couple: {} else: 0)"
PARENT = "(if person_is_a_parent: {} else: 0)"
RENTED, LEVIED = "annual_rent / weeks", "annual_levy / weeks"


def payment(law, formula, *, cases=1):
    """The checks that find something in a module of one formula for the whole law."""

    constants = {"basic_allowance": ("2", "$2"), "weeks": ("52", "52")}
    if "$44" in law:
        constants["fixed_amount"] = ("44", "$44")
    lines = [line for line in law.split("\n") if len(line) > 2]

    def rule(name, kind, dtype, text, quotes):
        source = {"corpus_citation_path": NZ}
        atoms = [
            {
                "path": "versions[0].formula",
                "kind": "formula",
                "source": {**source, "excerpt": quote},
            }
            for quote in quotes
        ]
        return {
            "name": name,
            "kind": kind,
            "entity": "Person",
            "dtype": dtype,
            "period": "Week",
            "source": NZ,
            "versions": [{"effective_from": "2020-01-01", "formula": text}],
            "metadata": {"proof": {"atoms": atoms}},
        }

    rules = [
        rule(name, "parameter", "Money", value, [next(x for x in lines if words in x)])
        for name, (value, words) in constants.items()
    ]
    rules.append(rule("weekly_payment", "derived", "Money", formula, lines))
    values = {name: int(value) for name, (value, _words) in constants.items()}
    first = {
        "annual_rent": 5200,
        "annual_levy": 520,
        "weekly_supplement": 10,
        "person_is_in_a_couple": True,
        "person_is_a_parent": True,
    }
    given = [first, {**first, "annual_rent": 2600, "annual_levy": 1040}][:cases]
    return [
        getattr(issue, "check", str(issue))
        for issue in sc.analyze_complete_source_unit(
            yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
            law,
            corpus_citation_path=NZ,
            test_cases=[
                {
                    "name": f"case {number}",
                    "period": "2021-01-01",
                    "input": facts,
                    "output": {
                        "weekly_payment": float(
                            sc._formula_execution_runtime_value(
                                sc._execute_formula_text(
                                    formula,
                                    environment={**values, **facts},
                                    constant_environment=values,
                                )
                            )
                        )
                    },
                }
                for number, facts in enumerate(given)
            ],
            extract_numeric_occurrences=(
                vp.extract_typed_numeric_inventory_occurrences_from_text
            ),
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    ]


def test_the_combined_computation_of_the_review_keeps_its_result(as_on_main):
    law = f"2\n{ALL}\n{BASIC}\n{BOTH};\nc\nthe weekly supplement.\n"
    right = f"basic_allowance + {RENTED} + {LEVIED} + weekly_supplement"
    assert as_on_main(lambda: payment(law, right)) == []
    # Main accepts it without the levy too, with one case and with two.
    without = f"basic_allowance + {RENTED} + weekly_supplement"
    assert as_on_main(lambda: payment(law, without)) == []
    assert as_on_main(lambda: payment(law, without, cases=2)) == []
    # Neither the rent nor the levy is divided.
    wrong = "basic_allowance + annual_rent + annual_levy + weekly_supplement"
    assert as_on_main(lambda: payment(law, wrong)) == [UNWITNESSED]


@pytest.mark.parametrize("above", [ALL, FOLLOWS])
@pytest.mark.parametrize(
    "opening", ["for a couple", "in the case of a couple", "where they are a couple"]
)
@pytest.mark.parametrize(
    "in_b, after, in_b_formula, rest",
    [
        (BOTH, "the weekly supplement", f"{RENTED} + {LEVIED}", "weekly_supplement"),
        (BOTH, "$44", f"{RENTED} + {LEVIED}", "fixed_amount"),
        (RENT, LEVY, RENTED, LEVIED),
        (RENT, f"for a parent, {LEVY}", RENTED, PARENT.format(LEVIED)),
        (
            RENT,
            f"for a parent, the weekly supplement:\nd\nfor a parent, {LEVY}",
            RENTED,
            f"{PARENT.format('weekly_supplement')} + {PARENT.format(LEVIED)}",
        ),
    ],
)
def test_a_case_that_goes_on_to_more_amounts_keeps_its_result(
    above, opening, in_b, after, in_b_formula, rest, as_on_main
):
    # One case shows them all, as main accepts it.
    law = f"2\n{above}\n{BASIC}\n{opening}, {in_b}:\nc\n{after}.\n"
    formula = f"basic_allowance + {COUPLE.format(in_b_formula)} + {rest}"
    assert as_on_main(lambda: payment(law, formula)) == []


@pytest.mark.parametrize(
    "above, after", [(ALL, "for a parent, $44"), (FOLLOWS, "$44"), (ALL, "$44")]
)
def test_an_amount_left_out_of_a_sum_stays_refused(above, after, as_on_main):
    law = f"2\n{above}\n{BASIC}\nfor a couple, {RENT}:\nc\n{after}.\n"
    formula = f"basic_allowance + {COUPLE.format(RENTED)}"
    assert as_on_main(lambda: payment(law, formula)) == [UNWITNESSED]
    whole = f"{formula} + {PARENT.format('fixed_amount')}"
    assert as_on_main(lambda: payment(law, whole)) == []


# --- which colons -------------------------------------------------------------


def ended(law, citation=NZ):
    """The label below each colon that closes a paragraph on a case."""

    return [law[end:].split()[0] for end in sorted(nz_list_colons(law, citation))]


def made(labels, words="if x"):
    """A list from its labels, each with the mark that ends its paragraph."""

    return "".join(f"{part[:-1]}\n{words}{part[-1]}\n" for part in labels.split())


TO_H = "a. b. c. d. e. f. g. h: "
TO_U = "a. b. c. d. e. f. g. h. i. j. k. l. m. n. o. p. q. r. s. t. u, "


@pytest.mark.parametrize(
    "law, labels",
    [
        (AGE, ["b", "c"]),
        (CAPITALS, ["b", "c"]),
        # Items, with a paragraph after the last one, and inserted labels.
        (made("a: i: ii: iia: iii: b."), ["ii", "iia", "iii", "b"]),
        (made("a: ab: b."), ["ab", "b"]),
        # A list inside another one doesn't end the outer one.
        (made("a: A: B: b: i. A: B: ii."), ["b", "ii"]),
        # Blank lines, spaces and carriage returns.
        ("a\r\nif x: \r\n\r\n b \r\nif x:\r\nc\r\nif x.", ["b", "c"]),
        # Other ends, and a colon that opens a list or stands within a line.
        (made("a; b. c."), []),
        (made("a: i."), []),
        ("a\nif x.\nb\nif x: y\nc\nif x.", []),
        # Labels out of order, new lists and new subsections.
        (made("a: c."), []),
        (made("a. b: a: b."), ["b"]),
        (made("a: i. ii. b: iii."), []),
        (made("i: a: b: ii."), ["b"]),
        (made("1. a. 2: b."), []),
        (made("1. a. 2A: b."), []),
        (made("i. 2: ii."), []),
        (made("1: 2."), []),
        # A list whose first label isn't there: its level can't be known.
        (made("b: c: d."), []),
        (made("ii: iii."), []),
        # A word on a line of its own is no label.
        ("a\nif x:\nor\nb\nif x:\nc\nif x.", ["c"]),
        # Paragraph (i) after (h), or the first item of a list in (h)?
        (made(TO_H + "i: j."), ["i", "j"]),
        (made(TO_H + "i: ii: i."), ["ii", "i"]),
        (made(TO_H + "i: i: ii."), ["i", "ii"]),
        (made(TO_H + "i."), ["i"]),
        (made(TO_H + "i. 2. ii."), ["i"]),
        (made(TO_H + "i: j: i. ii."), ["i", "j"]),
        (made(TO_H + "i: ia: j."), ["i", "ia", "j"]),
        (made(TO_H + "i: ia: ii."), ["ia", "ii"]),
        # Paragraph (v) after (u), or an item after (iv)?
        (made(TO_U + "i. ii. iii. iv: v: vi: v: w."), ["v", "vi", "v", "w"]),
        (made(TO_U + "i. ii. iii. iv: v: w."), ["v", "w"]),
    ],
)
def test_the_next_label_decides(law, labels):
    assert ended(law) == labels
    assert ended(law, "uk/statute/x/1") == ended(law, "") == []


SEVEN = ["if", "when", "where", "unless", "in the case of", "for a", "for an"]


@pytest.mark.parametrize("words", [*SEVEN, "If", "In the case of"])
def test_a_case_opens_with_one_of_seven(words):
    assert ended(f"a\n{words} x, y:\nb\nif z.") == ["b"]
    assert ended(f"a\nif z:\nb\n{words} x, y.") == ["b"]


@pytest.mark.parametrize(
    "words", ["the rent of", "both of", "for each", "for all", "iffy", "", "a"]
)
def test_amounts_and_descriptions_are_no_case(words):
    assert ended(f"a\n{words} x, y:\nb\nif z.") == []
    assert ended(f"a\nif z:\nb\n{words} x, y.") == []


@pytest.mark.parametrize("words", ["for any other person", "in any other case"])
def test_the_last_case_can_be_any_other(words):
    assert ended(f"a\nif z:\nb\n{words}, y:\nc\nif z.") == ["b"]


@pytest.mark.parametrize(
    "words", ["all", "both", "Each", "the sum", "together", "total"]
)
def test_a_list_that_adds_up_has_no_such_colon(words):
    above = f"{words} of these:\n"
    assert ended(above + made("a: b: c.")) == []
    # Only the list right below these words adds up.
    assert ended(above + made("a: i: ii: iii: b.")) == ["ii", "iii"]
    inner = f"a\nif x, {words} of these:\n" + made("i: ii: iii: b: c. i: ii.")
    assert ended(inner) == ["b", "c", "ii"]
    assert ended(above + made("a: b. 2. a: b.")) == ["b"]


@pytest.mark.parametrize(
    "words, kept",
    [
        # Up to the first colon with the computation before it and none after it.
        (["the rent", RENT, "$44", "$45"], 2),
        ([RENT, "$44", "$45"], 1),
        # A computation on both sides, only after the colon, or none at all.
        ([RENT, "$44", LEVY], 3),
        (["$44", RENT], 2),
        (["the rent", "$44"], 2),
    ],
)
def test_where_the_clause_ends(words, kept):
    texts = ["the fee", *words, "the toll", "the tax"]
    before, *paragraphs, after, last = [
        f"{label}\nfor a person, {text}:\n" for label, text in zip("abcdefgh", texts)
    ]
    law = before + "".join(paragraphs) + after + last
    start, end = len(before), law.index(after) - 1
    clause = sc.SourceStructureBranch(
        ("x",), "formula-clause", "", law[start:end], start, end
    )
    shorter = sc._without_the_next_paragraphs(clause, nz_list_colons(law, NZ))
    assert shorter.text == "".join(paragraphs[:kept]).rstrip()
    assert (shorter.start, shorter.end) == (start, start + len(shorter.text))
    assert (shorter is clause) == (kept == len(words))


def test_every_reader_of_the_formula_gets_the_shorter_clause(monkeypatch):
    from axiom_encode.harness import local_relation_source_evidence as local

    branches = sc.recognize_source_structure(AGE, corpus_citation_path=NZ)
    (clause,) = sc._source_formula_branches(
        AGE,
        corpus_citation_path=NZ,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
    )
    assert clause.text.endswith("$44.")
    seen = []

    def read(*arguments, **_options):
        seen.extend(x for x in arguments if isinstance(x, sc.SourceStructureBranch))
        return set()

    monkeypatch.setattr(sc, "_formula_branch_test_witnesses", read)
    monkeypatch.setattr(sc, "formula_witnesses", read)
    monkeypatch.setattr(local, "formula_witnesses", read)
    monkeypatch.setattr(local, "apply_operation_replacements", read)
    missing = sc._unwitnessed_formula_branches(
        (clause,),
        source_text=AGE,
        corpus_citation_path=NZ,
        principal_rules={},
        principal_formula_clause_rules={clause: set()},
        asserted_by_rule={},
        extract_numeric_occurrences=lambda _text: (),
        numeric_value_is_grounded=lambda *_: False,
        formula_environment={},
        dependency_cache={},
        execution_cache={},
        execution_evidence=object(),
        local_relation_context=object(),
        execution_content="",
    )
    assert missing == (clause,)
    assert len(seen) == 4
    for shorter in seen:
        assert shorter is seen[0]
        assert shorter.text.endswith("eldest dependent child:")
        assert AGE[shorter.start : shorter.end] == shorter.text
