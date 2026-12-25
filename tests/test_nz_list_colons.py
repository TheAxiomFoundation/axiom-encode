"""A colon before the next paragraph's label ends a clause in New Zealand law (#3005).

Paragraphs (a) and (b) are the words that the issue quotes from regulation 17 of the
Social Security Regulations 2018. Every paragraph (c), the other laws and all modules
are made up.
"""

import random
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.nz_list_colons import nz_list_colons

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


TIMES = ISSUE + "for a couple, $44 multiplied by 2."
YEARLY = ISSUE + "for a couple, the annual allowance divided by 12."
UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"


def with_semicolons(law):
    """The same list with a semicolon behind each paragraph but the last."""

    paragraphs = (A, SECOND)
    for paragraph in paragraphs:
        assert law.count(paragraph) == 1
        law = law.replace(paragraph, paragraph[:-1] + ";")
    return law


def findings(law, formulas, *, citation=NZ, versions=(), weeks=(), facts=FACTS):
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
                                # A quote ends as the law does.
                                "excerpt": quote if quote in law else f"{quote[:-1]};",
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
    rules[-1]["versions"] += versions
    rules[2]["versions"] += weeks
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
    return sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        law,
        corpus_citation_path=citation,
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
    """Whether the formula check accepts a module, the same with semicolons."""

    def read(law):
        return [
            (getattr(issue, "check", None), re.sub("[:;]", "", str(issue)))
            for issue in findings(law, formulas, **options)
        ]

    found = read(law)
    assert found == read(with_semicolons(law))
    return UNWITNESSED not in [check for check, _message in found]


# --- the same findings as with semicolons -------------------------------------


@pytest.mark.parametrize("law", [PLAIN, SAME, AGE, COUNT])
def test_the_right_rule_passes_whatever_the_next_paragraph_prints(law):
    assert passes(law, base_rate())
    assert passes(law, base_rate(f"{CREDIT} / 52 + {RATE}"))
    assert passes(law, {"rate_b": EXACT, **base_rate("rate_b")})


@pytest.mark.parametrize("law", [AGE, COUNT])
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
def test_what_passes_with_semicolons_passes_with_colons_too(module):
    # A limit of the formula check that has nothing to do with colons.
    facts = [{**given, "annual_parking_fee": 1040} for given in FACTS]
    assert passes(AGE, module, facts=facts)


@pytest.mark.parametrize("law", [TIMES, YEARLY])
def test_a_computation_in_the_next_paragraph_keeps_its_own_demand(law):
    # No output computes (c), whether or not the rule for (b) is right.
    without_output = "complete-source-unit:formula-output/branch-without-output"
    for rule in (base_rate(), base_rate(RATE)):
        passes(law, rule)
        found = [getattr(issue, "check", "") for issue in findings(law, rule)]
        assert without_output in found
    found = [getattr(issue, "check", "") for issue in findings(AGE, base_rate())]
    assert without_output not in found


def test_a_later_version_reads_as_with_semicolons():
    # The other limit: no case runs in 2030, and this check doesn't ask for one.
    later = [{"effective_from": "2030-01-01", "formula": RATE}]
    assert passes(AGE, base_rate(), versions=later)
    twelve = [{"effective_from": "2030-01-01", "formula": "12"}]
    assert passes(AGE, base_rate(), weeks=twelve)


def test_other_countries_keep_the_joined_clause():
    us = "us/regulation/7/1"
    assert UNWITNESSED in [i.check for i in findings(AGE, base_rate(), citation=us)]


# --- where a clause ends ------------------------------------------------------


def ended(law, citation=NZ):
    """The label below each colon that ends a clause."""

    return [law[end:].split()[0] for end in sorted(nz_list_colons(law, citation))]


@pytest.mark.parametrize(
    "law, labels",
    [
        (AGE, ["b", "c"]),
        # Items, with a paragraph after the last one, and inserted labels.
        ("a\nx:\ni\nx:\nii\nx:\niia\nx:\niii\nx:\nb\nx.", ["ii", "iia", "iii", "b"]),
        ("a\nx:\nab\nx:\nb\nx.", ["ab", "b"]),
        # Blank lines, spaces and carriage returns.
        ("a\r\nx: \r\n\r\n b \r\nx:\r\nc\r\nx.", ["b", "c"]),
        # A colon that opens a list.
        ("x:\na\nx:\ni\nx.\nii\nx.", []),
        ("i\nx:\na\nx.\nb\nx.", []),
        # Paragraph (i) after (h), or the first item of a list in (h).
        ("a b c d e f g h", None),
        # A label out of order, a new list and a new subsection.
        ("a\nx:\nc\nx.", []),
        ("a\nx.\nb\nx:\na\nx:\nb\nx.", ["b"]),
        ("1\na\nx.\n2\nx:\nb\nx.", []),
        ("1\nx:\n2\nx.", []),
        # A word on a line of its own is no label.
        ("a\nx:\nor\nb\nx:\nc\nx.", ["c"]),
        # Other ends, and a colon within a line.
        ("a\nx;\nb\nx.\nc\nx: y\nd\nx.", []),
    ],
)
def test_the_next_label_decides(law, labels):
    if labels is None:
        above = "".join(f"{label}\nx.\n" for label in law.split())[:-2]
        assert ended(f"{above}:\ni\nx:\nj\nx.") == ["i", "j"]
        assert ended(f"{above}:\ni\nx:\nii\nx:\ni\nx.") == ["ii", "i"]
        assert ended(f"{above}:\ni\nx:\ni\nx:\nii\nx.") == ["i", "ii"]
        assert ended(f"{above}:\ni\nx.") == ["i"]
        return
    assert ended(law) == labels
    assert ended(law, "uk/statute/x/1") == ended(law, "") == []


def test_letter_v_after_u_and_numeral_v_after_iv():
    above = "".join(f"{letter}\nx,\n" for letter in "abcdefghijklmnopqrstu")
    items = above + "".join(f"{item}\nx:\n" for item in ("i", "ii", "iii", "iv"))
    both = ended(f"{items}v\nx:\nvi\nx:\nv\nx:\nw\nx.")
    assert both == ["ii", "iii", "iv", "v", "vi", "v", "w"]
    assert ended(f"{items}v\nx:\nw\nx.") == ["ii", "iii", "iv", "v", "w"]


def test_a_clause_keeps_its_colon():
    clauses = sc._source_clause_spans(AGE, branches=(), corpus_citation_path=NZ)
    assert [text[-1] for _s, _e, text in clauses] == [":", ";", ":", "."]
    for start, end, text in sc._source_clause_spans(
        AGE, branches=(), corpus_citation_path=NZ
    ):
        assert AGE[start:end] == text


WORDS = (
    "for a single pilot, the rate",
    "the yearly credit (divided by 52) that is payable",
    "the sum of the following amounts",
    "the total of the following amounts is the levy",
    "if the kite is red, the levy is $40",
    "unless section 12B applies, the levy multiplied by 2",
    "the levy, rounded up to the nearest dollar",
    "when the pilot is at least 18 years old",
    "the levy is calculated as follows",
)
LEADS = (
    LEAD,
    "The levy is the sum of the following amounts:",
    "The levy is the lesser of the following rates:",
    "A pilot is a person:",
    "The rate is\u2014",
)


def made_up_law(seed, end):
    pick = random.Random(seed)
    lines = []
    for number in range(1, pick.randint(1, 3) + 1):
        lines += [str(number), pick.choice(LEADS)]
        letters = "abcd"[: pick.randint(2, 4)]
        for letter in letters:
            last = letter == letters[-1]
            lines.append(letter)
            if pick.random() < 0.4:
                lines.append(pick.choice(WORDS) + pick.choice((",\u2014", ":")))
                for item in ("i", "ii", "iii"):
                    stop = "." if last and item == "iii" else end
                    lines += [item, pick.choice(WORDS) + stop]
            else:
                lines.append(pick.choice(WORDS) + ("." if last else end))
    return "\n".join(lines)


def test_made_up_lists_read_the_same_with_colons_and_with_semicolons():
    def read(law):
        branches = sc.recognize_source_structure(law, corpus_citation_path=NZ)
        given = {"branches": branches, "corpus_citation_path": NZ}
        active = {**given, "active_branches": branches, "deferred_paths": set()}
        formulas = sc._source_formula_branches(law, **active)
        controls = sc._source_exception_branches(
            law, **active, formula_branches=formulas
        )
        rounding = sc._source_rounding_obligations(law, **active)
        return (
            [clause[:2] for clause in sc._source_clause_spans(law, **given)],
            [(branch.path, branch.start, branch.end) for branch in formulas],
            [(branch.path, branch.start, branch.end) for branch in controls],
            [(branch.start, branch.end) for branch, _kind in rounding],
        )

    formulas = 0
    for seed in range(300):
        read_colons = read(made_up_law(seed, ":"))
        assert read_colons == read(made_up_law(seed, ";")), seed
        formulas += len(read_colons[1])
    assert formulas > 300
