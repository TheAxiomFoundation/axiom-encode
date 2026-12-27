"""The numbers that the formula check asks for, on made-up rules (#3217)."""

import contextlib

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_occurrences_from_text,
)
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CHECK = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us/regulation/7/273/99"
PREFIX = "us:regulations/7-cfr/273/99"
START = (
    "If the household reports liquid resources that exceed 75% of the applicable "
    "resource limit, "
)


def replay(source, *, constants, rules, inputs, cases):
    """The formula findings for rules that all quote the whole source."""

    def rule(name, kind, dtype, formula):
        return {
            "name": name,
            "kind": kind,
            "dtype": dtype,
            "source": "synthetic",
            "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        }

    def owned(dtype):
        unit = {"unit": "USD"} if dtype == "Money" else {}
        return {"entity": "Household", "period": "Month", **unit}

    quote = {"corpus_citation_path": CITATION, "excerpt": source}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": quote}
    module = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {"name": name, "dtype": dtype, **owned(dtype)}
            for name, dtype in inputs.items()
        ],
        "rules": [
            rule(
                name,
                "parameter",
                "Rate" if isinstance(value, float) else "Integer",
                str(value),
            )
            for name, value in constants.items()
        ]
        + [
            {
                **rule(name, "derived", dtype, formula),
                **owned(dtype),
                "metadata": {"proof": {"atoms": [atom]}},
            }
            for name, (dtype, formula) in rules.items()
        ],
    }
    tests = [
        {
            "name": f"case-{number}",
            "period": "2026-05",
            "input": {f"{PREFIX}#input.{name}": value for name, value in given.items()},
            "output": {f"{PREFIX}#{name}": value for name, value in result.items()},
        }
        for number, (given, result) in enumerate(cases)
    ]
    result = replay_case(
        ReplayCase(
            case_id="formula-numbers",
            run_id="synthetic",
            citation=CITATION,
            module_path="regulations/7-cfr/273/99.yaml",
            candidate=yaml.safe_dump(module, sort_keys=False),
            tests=yaml.safe_dump(tests, sort_keys=False),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return [issue for issue in result["issues"] if issue.check == CHECK]


def verification(source):
    return replay(
        source,
        constants={"verification_share": 0.75},
        rules={
            "verification_required": (
                "Judgment",
                "reported_liquid_resources"
                " > applicable_resource_limit * verification_share",
            )
        },
        inputs={
            "reported_liquid_resources": "Money",
            "applicable_resource_limit": "Money",
        },
        cases=[
            (
                {
                    "reported_liquid_resources": resources,
                    "applicable_resource_limit": 1000,
                },
                {"verification_required": required},
            )
            for resources, required in ((749.99, False), (750, False), (750.01, True))
        ],
    )


@pytest.mark.parametrize(
    "ending",
    [
        "verification of a third of the resource limit is required.",
        "verification of one third of the income is required.",
        "verification of a third of the income is required.",
        "verification of one third-party payment and a third of the rest is required.",
        "verification in the third month is required.",
        "verification for the third child is required.",
        "verification for the third applicant is required.",
        "verification for the third and each further person is required.",
        "verification for the third person in the household is required.",
        "verification for each third person is required.",
        "verification for the second and third persons is required.",
        "verification for the third person and each additional person is required.",
        "verification for the third person or household member is required.",
        "verification by a third person is required.",
        "verification by third persons is required.",
        "second-party verification is required.",
        # Where the unit speaks of a first or a second party, too, the 3 may count.
        "third party verification is required. A second party reads the file.",
        "third party verification is required. The\nfirst-\nparty may object.",
        "verification by a third party is required. All 2nd parties get a copy.",
        "third party verification is required. The 1st and the third party sign.",
        "third party verification is required by the second contracting party.",
    ],
)
def test_missing_quantity_stays_refused(ending):
    assert verification(START + ending)


@pytest.mark.parametrize(
    "ending",
    [
        "third party verification is required.",
        "third-party verification is required.",
        "third-\nparty verification is required.",
        "verification by a third party is required.",
        "verification by third parties is required.",
        "a second opinion is required.",
        "second opinions are required.",
        "a second opinion or third party verification is required.",
        "third party verification is required. The first page names the party.",
        "written verification is required.",
    ],
)
def test_verification(ending):
    assert not verification(START + ending)


def test_georgia_verification():
    assert not verification(
        "If the AU reports liquid resources that exceed 75% of the applicable resource "
        "limit, third party verification of liquid resources is required."
    )


@pytest.mark.parametrize(
    ("source", "noun"),
    [
        (
            "First person: 100 percent of the base amount; second person: 75 percent of "
            "the base amount; third person: 50 percent of the base amount.",
            "person",
        ),
        (
            "The benefit for the first person is 100 percent of the base amount. The "
            "benefit for the second person is 75 percent of the base amount. The benefit "
            "for the third person is 50 percent of the base amount.",
            "person",
        ),
        (
            "First party: 100 percent of the base amount; second party: 75 percent of "
            "the base amount; third party: 50 percent of the base amount.",
            "party",
        ),
        (
            "Third party: 50 percent of the base amount.\nSecond party: 75 percent of "
            "the base amount.\nFirst party: 100 percent of the base amount.",
            "party",
        ),
        # Why "second party" stays asked for.
        (
            "First party: 100 percent of the base amount; second party: 75 percent of "
            "the base amount.",
            "party",
        ),
    ],
)
def test_places_in_a_row_still_count(source, noun):
    shares = [1.0, 0.75, 0.5][: source.count("percent")]
    place = f"{noun}_number"
    steps = [
        f"if {place} == {number}: base_amount * share_{number} else: "
        for number in range(1, len(shares) + 1)
    ]

    def findings(formula, beyond):
        return replay(
            source,
            constants={
                f"share_{number}": share for number, share in enumerate(shares, 1)
            },
            rules={"benefit": ("Money", formula)},
            inputs={"base_amount": "Money", place: "Integer"},
            cases=[
                ({"base_amount": 200, place: number}, {"benefit": 200 * share})
                for number, share in enumerate([*shares, beyond], 1)
            ],
        )

    last_share_for_everybody_after = (
        "".join(steps[:-1]) + f"base_amount * share_{len(shares)}"
    )
    assert findings(last_share_for_everybody_after, beyond=shares[-1])
    nothing_for_anybody_after = "".join(steps) + "0"
    assert not findings(nothing_for_anybody_after, beyond=0)


def numbers(text, *, unit=None, **fields):
    """The numbers that a clause asks for, in a unit or by itself."""

    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", text, 200, 200 + len(text), **fields
    )
    with sc._counted_party_scope(unit) if unit else contextlib.nullcontext():
        occurrences = sc._formula_branch_computation_occurrences(
            branch,
            interval=None,
            extract_numeric_occurrences=extract_typed_numeric_occurrences_from_text,
        )
    return sorted({item.value for item in occurrences})


def test_household_position():
    text = "for the third person in the household, add $50"
    assert numbers(text, unit=text) == [3, 50]


def test_third_party_in_the_opening_words_of_a_list():
    opening = "After third party verification the amount is multiplied by 2:"
    fields = {"computation_chapeaux": ((0, len(opening), opening),)}
    assert numbers("add $50", unit=opening, **fields) == [2, 50]
    counted = opening + " the first party pays."
    assert numbers("add $50", unit=counted, **fields) == [2, 3, 50]
    # A clause whose unit nobody looked at asks for the 3. So does one after a unit.
    assert numbers("add $50", **fields) == [2, 3, 50]


@pytest.mark.parametrize(
    ("ending", "named"),
    [
        ("verification above $100 is required.", "`100` (100)"),
        ("verification above $1,234,567 is required.", "`1,234,567` (1234567)"),
        ("verification above $12,345.67 is required.", "`12,345.67` (12345.67)"),
        ("verification in the third month is required.", "`third` (3)"),
    ],
)
def test_the_finding_names_the_missing_number(ending, named):
    (issue,) = verification(START + ending)
    hint = issue.split("No matching formula value for ")[1]
    assert hint.startswith(named)
    assert ending in hint


def test_the_finding_quotes_the_words_around_the_number():
    # The number was read without the "(a) ", so its place no longer fits.
    opening = (
        "10 percent of the rent for a year, less the deductible of the household, and "
    )
    text = f"(a) {opening}1 dollar"
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", text, 0, len(text)
    )
    missing = sc._MissingFormulaNumbers()
    missing.record({(len(opening), "1", 1.0)})
    assert "and 1 dollar`" in missing.feedback(branch, ())


def test_no_number_is_named_beside_a_formula_that_fits(monkeypatch):
    """The engine's record can show a formula whose numbers the first reading lacks."""

    find = sc._unwitnessed_formula_branches

    def with_a_record(*args, **kwargs):
        return find(
            *args, **{**kwargs, "execution_evidence": object(), "execution_content": ""}
        )

    source = (
        "The benefit of a tenant is 75 percent of the base amount. "
        "The benefit of an owner is 75 percent of the base amount."
    )

    def findings():
        return replay(
            source,
            constants={},
            rules={"benefit": ("Money", "base_amount * share")},
            inputs={"base_amount": "Money", "share": "Rate"},
            cases=[({"base_amount": 200, "share": 0.75}, {"benefit": 150})],
        )

    issues = findings()
    assert len(issues) == 2
    assert all("No matching formula value for `75` (0.75)" in i for i in issues)

    monkeypatch.setattr(sc, "_unwitnessed_formula_branches", with_a_record)
    monkeypatch.setattr(sc, "formula_witnesses", lambda *_, **__: {("benefit", "case")})
    (issue,) = findings()
    assert "A formula of `benefit` fits this clause" in issue
    assert "No matching formula value" not in issue


def divided_by_12(formula, *, constants=(), helper=None, value=None):
    """`The benefit is the base amount divided by 12.` beside a rule on other income."""

    rules = {
        "benefit": ("Money", formula),
        "income_seen": ("Money", "other_income / seven"),
    }
    if helper:
        rules["monthly_part"] = ("Money", helper)
    (issue,) = replay(
        "The benefit is the base amount divided by 12.",
        constants={"seven": 7, **dict(constants)},
        rules=rules,
        inputs={
            "base_amount": "Money",
            "other_income": "Money",
            "months": "Integer",
            "special": "Judgment",
        },
        cases=[
            (
                {
                    "base_amount": base,
                    "other_income": 7,
                    "months": 12,
                    "special": False,
                },
                {"income_seen": 1, **({"benefit": value(base)} if value else {})},
            )
            for base in (840, 1680)
        ],
    )
    return "No matching formula value" in issue


def test_a_number_that_no_formula_has_is_named():
    assert divided_by_12("base_amount / seven", value=lambda base: base / 7)


@pytest.mark.parametrize(
    "module",
    [
        pytest.param(
            {
                "formula": "base_amount * twelve",
                "constants": {"twelve": 12},
                "value": lambda base: base * 12,
            },
            id="wrong operation",
        ),
        pytest.param(
            {"formula": "base_amount / twelve", "constants": {"twelve": 12}},
            id="no test asserts the rule",
        ),
        pytest.param(
            {
                "formula": "if special: base_amount / twelve else: base_amount / seven",
                "constants": {"twelve": 12},
                "value": lambda base: base / 7,
            },
            id="no test reaches the number",
        ),
        pytest.param(
            {"formula": "base_amount * months", "value": lambda base: base * 12},
            id="wrong operation on an input",
        ),
        pytest.param(
            {
                "formula": "monthly_part",
                "helper": "base_amount / months",
                "value": lambda base: base / 12,
            },
            id="the formula reads a rule that no test asserts",
        ),
    ],
)
def test_a_number_that_a_formula_may_have_is_not_named(module):
    assert not divided_by_12(**module)
