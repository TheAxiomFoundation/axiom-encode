"""Exception pair direction for a household resource limit (#3255)."""

from itertools import product

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

FACT = "household_includes_disabled_member"
MODULE = "us:regulations/99/9999/7"
CITATION = "us/regulation/99/9999/7"
MAX = "will not exceed"
MIN = "must be at least"


def _sentence(main, special, phrase=MAX):
    return (
        f"Household resources {phrase} {main}, except that, for households "
        f"including a disabled member, resources {phrase} {special}."
    )


def _issues(source, main, special, *, minimum=False, separate=False):
    comparison = ">=" if minimum else "<="
    limit = f"if {FACT}: limit_{special} else: limit_{main}"
    predicate = f"resources {comparison}"
    formula = f"if {FACT}: {predicate} limit_{special} else: {predicate} limit_{main}"
    if main == special:
        formula = f"{predicate} limit_{main}"
    if separate:
        formula = f"{predicate} resource_limit"
    rules = [("eligible", "Judgment", formula)]
    if separate:
        rules.append(("resource_limit", "Money", limit))
    common = {"entity": "Household", "period": "Month"}
    candidate = {
        "format": "rulespec/v1",
        "inputs": [
            dict(common, name="resources", dtype="Money"),
            dict(common, name=FACT, dtype="Boolean"),
        ],
        "rules": [
            {
                **common,
                "name": name,
                "kind": "derived",
                "dtype": dtype,
                "source": CITATION,
                "versions": [{"effective_from": "0001-01-01", "formula": expression}],
            }
            for name, dtype, expression in rules
        ],
    }
    for value in (3000, 4500):
        candidate["rules"].append(
            {
                "name": f"limit_{value}",
                "kind": "parameter",
                "dtype": "Money",
                "source": CITATION,
                "versions": [{"effective_from": "0001-01-01", "formula": value}],
            }
        )
    cases = []
    for value, disabled in product((2999, 3000, 3001, 4499, 4500, 4501), (False, True)):
        bound = special if disabled else main
        holds = value >= bound if minimum else value <= bound
        outputs = {f"{MODULE}#eligible": "holds" if holds else "not_holds"}
        if separate:
            outputs[f"{MODULE}#resource_limit"] = bound
        cases.append(
            {
                "name": f"resources_{value}_{disabled}",
                "period": "2025-01",
                "input": {
                    f"{MODULE}#input.resources": value,
                    f"{MODULE}#input.{FACT}": disabled,
                },
                "output": outputs,
            }
        )
    report = replay_case(
        ReplayCase(
            case_id="limit",
            run_id="probe",
            citation=CITATION,
            module_path=MODULE.split(":")[1] + ".yaml",
            candidate=yaml.safe_dump(candidate),
            tests=yaml.safe_dump(cases),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert report["error"] is None
    return report["issues"]


@pytest.mark.parametrize("main,special", [(3000, 4500), (4500, 3000)])
@pytest.mark.parametrize("phrase", [MAX, "may not exceed", "must be no more than", MIN])
def test_judgment(main, special, phrase):
    source = _sentence(f"${main}", f"${special}", phrase)
    minimum = phrase == MIN
    direction = "enable" if (special > main) != minimum else "exclude"
    assert _issues(source, main, special, minimum=minimum) == []
    swapped = _issues(source, special, main, minimum=minimum)
    assert swapped == [_finding(source, direction, 3)]
    for fixed in (main, special):
        assert any(
            "paired positive/blocking" in issue
            for issue in _issues(source, fixed, fixed, minimum=minimum)
        )


@pytest.mark.parametrize("main,special", [(3000, 4500), (4500, 3000)])
def test_separate_money_rule_swapped_limits_still_open(main, special):
    source = _sentence(f"${main}", f"${special}")
    assert _issues(source, main, special, separate=True) == []
    assert _issues(source, special, main, separate=True) == []


def _finding(source, direction, pairs):
    return (
        "[complete-source-unit:tests] Source-stated exceptions or applicability "
        "conditions require paired positive/blocking cases that assert the affected "
        "principal output and toggle its controlling formula selector. Each listed "
        "condition needs its own same-period case pair differing in exactly that one "
        f"input; missing: {CITATION} [source unit] [{direction}]: `{source}`. "
        f"The evaluator recognized {2 * pairs} directional formula-toggle witnesses "
        f"from {pairs} distinct case pairs, but these do not cover every listed "
        "source condition. Check affected rule/path, source-selector relevance, "
        "active orientation, required effect, and distinct-condition witness "
        "allocation before adding cases. Recognized test pairs alone do not "
        "establish source coverage."
    )


BASE = _sentence("$3000", "$4500")
STOPS = {
    "extra_tail": _sentence("$3000", "$4500 plus $500"),
    "extra_limit": BASE.replace(
        "for households", "where income is at least zero for households"
    ),
    "bracketed_except": BASE.replace(", except", " (except")[:-1] + ").",
    "two_exceptions": BASE.replace("for households", "except for households"),
    "inner_period": BASE.replace("for households", "for households. For households"),
    "extra_main": "With $100, " + BASE,
    "extra_special": BASE.replace("for households", "with $100 for households"),
    "percent_main": "At 5%, " + BASE,
    "percent_special": BASE.replace("for households", "at 5% for households"),
    "fraction_main": "For 1/2 of households, " + BASE,
    "fraction_special": BASE.replace("for households", "for ½ of households"),
    "words": "For half of households, " + BASE,
    "greater": "For the greater of the benefits, " + BASE,
    "lesser": "For the lesser of the benefits, " + BASE,
    "whichever": "Whichever applies, " + BASE,
    "unless": "Unless exempt, " + BASE,
    "or": BASE.replace("for households", "or for households"),
    "and": BASE.replace("for households", "and for households"),
    "mixed": BASE.replace(
        "resources will not exceed $4500", "resources must be at least $4500"
    ),
    "brackets": "(" + BASE + ")",
    "second_except": "Except in June, " + BASE,
    "missing_limit": BASE.replace("will not exceed $4500", "$4500"),
    "second_limit": "Income is at least zero, " + BASE,
    "language": "Los recursos no superarán $3000, excepto cuando no superarán $4500.",
    "period": _sentence("$3000 a year", "$4500 a month"),
    "unit": _sentence("$3000 per person", "$4500 per household"),
    "currency": _sentence("$3000", "£4500"),
    "subject": BASE.replace(", resources", ", income"),
    "prefix_period": "Monthly " + BASE,
    "one_unit": _sentence("$3000", "$4500 per person"),
    "same": _sentence("$3,000.00", "$3000"),
    "no_comma": BASE.replace(", except", " except"),
    "sentences": BASE.replace(", except", ". Except"),
    "outside_phrase": BASE.replace(MAX, "cannot exceed"),
    "bare": _sentence("3000", "4500"),
}


@pytest.mark.parametrize("stop", STOPS)
def test_preserve_finding(stop):
    source = STOPS[stop]
    assert sc._exception_limit_effect(source) is None
    direction = {
        "second_limit": "zero",
        "extra_limit": "zero",
        "language": "change",
    }.get(stop, "exclude")
    assert sc._clause_effect_requirement(source) == direction
    excerpt = source.split(". ")[-1]
    if stop == "inner_period":
        excerpt = source.split(". ")[0] + "."
    findings = [
        issue for issue in _issues(source, 3000, 3000) if "paired positive" in issue
    ]
    assert findings == ([] if stop == "mixed" else [_finding(excerpt, direction, 16)])


@pytest.mark.parametrize(
    "phrase",
    [
        *(f"{verb} not exceed" for verb in ("will", "shall", "may", "must", "can")),
        *(
            f"{verb} {word} more than"
            for verb, word in product(("is", "are", "must be", "may be"), ("no", "not"))
        ),
        *(
            f"{verb} {bound}"
            for verb, bound in product(
                ("is", "are", "must be"), ("at least", "no less than", "not less than")
            )
        ),
    ],
)
def test_limit_phrases(phrase):
    expected = "exclude" if "least" in phrase or "less" in phrase else "enable"
    source = _sentence("GBP 3,000", "3000.00000000000001 GBP", phrase)
    assert sc._exception_limit_effect(source) == expected


@pytest.mark.parametrize(
    "main,special",
    [
        ("€3000 per person", "EUR 4500 per person"),
        ("£3000 a month", "£4500 a month"),
        ("3000 USD", "$4,500.00"),
    ],
)
def test_matching_basis(main, special):
    source = f"Resources shall not exceed {main}, except resources are no more than {special}."
    assert sc._exception_limit_effect(source) == "enable"
