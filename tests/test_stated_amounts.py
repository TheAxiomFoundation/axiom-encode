"""The stated amount of an import stays while a printed limit is tested.

The sentence on $10 is the one of 7 CFR 273.10(a)(1)(iii)(C). The files and the other
sentence are made up.
"""

import hashlib
import subprocess

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import stated_amounts as stated
from axiom_encode.harness import validator_pipeline as vp
from scripts.replay_us_failure_bundles import ReplayCase, replay_case
from tests.test_cli import _bind_test_corpus_release

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "us:policies/fns/synthetic-handbook/page-9"
PROVIDER = "us:policies/fns/synthetic-handbook/page-8"
BEHIND = "us:policies/fns/synthetic-handbook/page-7"
THIRD = "us:policies/fns/synthetic-handbook/page-6"
FOURTH = "us:policies/fns/synthetic-handbook/page-5"
SHARE = (
    "The household's allotment for the initial month is its monthly allotment "
    "multiplied by the days left in the month and divided by 30."
)
TEN = (
    "If the computation results in an allotment of less than $10, then no issuance "
    "shall be made for the initial month."
)
SOURCE = f"(a) {SHARE}\n\n(b) {TEN}"
LIMIT = "complete-source-unit:tests/boundary-unexercised"
MONTHLY_ALLOTMENT = f"{PROVIDER}#monthly_allotment"
DAYS = f"{MODULE}#input.days_left_in_month"
MONTHLY = {"entity": "Household", "period": "Month"}
USD = {"dtype": "Money", "unit": "USD"}
YES_OR_NO = {"dtype": "Judgment", "unit": None}


def rule(name, formula, sentence="", *, kind="derived", **fields):
    atoms = [
        {
            "path": "versions[0].formula",
            "kind": "amount" if kind == "parameter" else "formula",
            "source": {"corpus_citation_path": CITATION, "excerpt": sentence},
        }
    ]
    found = {
        "name": name,
        "kind": kind,
        **(MONTHLY if kind == "derived" else {}),
        **USD,
        "source": "synthetic",
        "metadata": {"proof": {"atoms": atoms if sentence else []}},
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        **fields,
    }
    return {key: value for key, value in found.items() if value is not None}


def fact(name, **fields):
    return {"name": name, **MONTHLY, **USD, **fields}


def file(rules, inputs=(), imports=(), **fields):
    return {
        "format": "rulespec/v1",
        "module": {"summary": "Synthetic test."},
        "imports": list(imports),
        "inputs": list(inputs),
        "rules": list(rules),
        **fields,
    }


def text(payload):
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def provider(formula="income_of_household + extra_amount", **fields):
    """The file with the monthly allotment; it imports one from another file."""
    return file(
        [rule("monthly_allotment", formula)],
        [fact("income_of_household")],
        [f"{BEHIND}#extra_amount"],
        **fields,
    )


def behind(formula="supplement", facts=("supplement",), **fields):
    return file([rule("extra_amount", formula)], map(fact, facts), **fields)


def files(first=None, second=None):
    return {
        PROVIDER: text(first or provider()),
        BEHIND: text(second or behind()),
    }


def import_atom(content, target):
    """The part of a proof that names an import, with the file's hash."""
    digest = f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"
    found = {"target": target, "output": target.split("#")[1], "hash": digest}
    return {"path": "versions[0].formula", "kind": "import", "import": found}


def hands_on(
    content, name="monthly_allotment_here", target=MONTHLY_ALLOTMENT, **fields
):
    """A rule that is exactly the import, with the import's hash in its proof."""
    found = rule(name, target.split("#")[1], SHARE, **fields)
    found["metadata"]["proof"]["atoms"].append(import_atom(content, target))
    return found


def unit(context, *, less="<", limit="10"):
    return file(
        [
            rule("least_allotment", limit, TEN, kind="parameter"),
            hands_on(context[PROVIDER]),
            rule(
                "allotment_by_days",
                "monthly_allotment_here * days_left_in_month / 30",
                SHARE,
            ),
            rule(
                "allotment_is_too_small",
                f"allotment_by_days {less} least_allotment",
                TEN,
                **YES_OR_NO,
            ),
            rule(
                "allotment_issued",
                "if allotment_is_too_small: 0 else: allotment_by_days",
                TEN,
            ),
        ],
        [
            {
                "name": "days_left_in_month",
                **MONTHLY,
                "dtype": "Count",
            }
        ],
        [MONTHLY_ALLOTMENT],
        module={
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
    )


def case(monthly, days=1):
    """A month with this allotment: its income, and what the file gives for it."""
    share = round(monthly * days / 30, 6)
    return {
        "name": f"{monthly} for {days} days",
        "period": "2026-05",
        "input": {
            f"{PROVIDER}#input.income_of_household": monthly - 1,
            f"{BEHIND}#input.supplement": 1,
            DAYS: days,
        },
        "output": {
            f"{MODULE}#monthly_allotment_here": monthly,
            f"{MODULE}#allotment_by_days": share,
            f"{MODULE}#allotment_is_too_small": "holds" if share < 10 else "not_holds",
            f"{MODULE}#allotment_issued": 0 if share < 10 else share,
        },
    }


BELOW, NEARLY, TEN_DOLLARS, ABOVE = case(150), case(299.7), case(300), case(330, 10)
CASES = [BELOW, NEARLY, TEN_DOLLARS, ABOVE]
#: $10 for three days; for two it's $6.67.
AT_TEN = case(100, 3)


def checks(context=None, cases=CASES, payload=None, source=SOURCE):
    context = context or files()
    result = replay_case(
        ReplayCase(
            case_id="stated-amounts",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE.replace(':', '/')}.yaml",
            candidate=text(payload or unit(context)),
            tests=text(list(cases)),
            source=source,
            source_metadata=None,
            policy_prefix="us",
            context=context,
        )
    )
    assert result["error"] is None, result
    return {
        str(issue.check)
        for issue in result["issues"]
        if "complete-source-unit:tests/" in str(issue.check)
    }


def test_ten_dollars_with_a_stated_import_shows_the_limit():
    assert checks() == set()
    assert LIMIT not in checks(cases=[TEN_DOLLARS, ABOVE])


@pytest.mark.parametrize("cases", [[NEARLY, ABOVE], [BELOW, ABOVE], [BELOW, NEARLY]])
def test_a_case_at_ten_dollars_is_still_needed(cases):
    assert LIMIT in checks(cases=cases)


@pytest.mark.parametrize("changed", [{"less": "<="}, {"limit": "9"}, {"limit": "11"}])
def test_a_file_with_another_limit_stays_refused(changed):
    context = files()
    assert LIMIT in checks(context, payload=unit(context, **changed))


READS_DAYS = {
    "a formula": provider("income_of_household + days_left_in_month"),
    "one branch": provider("if days_left_in_month > 40: 0 else: income_of_household"),
    "an older version": file(
        [
            rule(
                "monthly_allotment",
                "",
                versions=[
                    {"effective_from": "2020-01-01", "formula": "days_left_in_month"},
                    {"effective_from": "2026-01-01", "formula": "income_of_household"},
                ],
            )
        ],
        [fact("income_of_household")],
    ),
    "another rule": file(
        [
            rule("monthly_allotment", "income_of_household"),
            rule("unused_amount", "days_left_in_month"),
        ],
        [fact("income_of_household")],
    ),
    "a listed fact": file(
        [rule("monthly_allotment", "income_of_household")],
        [fact("income_of_household"), fact("days_left_in_month")],
    ),
    "a description": provider(module={"summary": "See days_left_in_month."}),
    "a field": provider(module={"summary": "x", "days_left_in_month": 1}),
}


@pytest.mark.parametrize("first", READS_DAYS.values(), ids=READS_DAYS)
def test_a_fact_that_the_imported_file_names_changes_nothing(first):
    assert LIMIT in checks(files(first))


@pytest.mark.parametrize(
    "second",
    [
        behind("supplement + days_left_in_month"),
        behind(facts=["supplement", "days_left_in_month"]),
    ],
)
def test_a_fact_that_a_file_two_away_names_changes_nothing(second):
    assert LIMIT in checks(files(second=second))


def without_the_value(found):
    del found["output"][f"{MODULE}#monthly_allotment_here"]


def with_a_list(found):
    found["output"][f"{MODULE}#monthly_allotment_here"] = [150]


@pytest.mark.parametrize("spoil", [without_the_value, with_a_list])
@pytest.mark.parametrize("place", [0, 2])
def test_every_case_has_to_state_the_amount(spoil, place):
    cases = yaml.safe_load(text(CASES))
    spoil(cases[place])
    assert LIMIT in checks(cases=cases)


def changed_rule(payload, **fields):
    next(r for r in payload["rules"] if r["name"] == "monthly_allotment_here").update(
        fields
    )


def version(formula, **fields):
    return {"effective_from": "2026-01-01", "formula": formula, **fields}


@pytest.mark.parametrize(
    "fields",
    [
        {"versions": [version("monthly_allotment + 0")]},
        {"versions": [version("max(0, monthly_allotment)")]},
        {
            "versions": [
                version("0", effective_from="2020-01-01", effective_to="2025-12-31"),
                version("monthly_allotment"),
            ]
        },
        {"versions": [version("monthly_allotment", default=0)]},
        {"rounding": {"mode": "down", "increment": 1}},
        {"default": 0},
        {"dtype": "Text", "unit": None},
    ],
)
def test_the_rule_has_to_be_exactly_the_import(fields):
    context = files()
    payload = unit(context)
    changed_rule(payload, **fields)
    assert LIMIT in checks(context, payload=payload)


def test_each_version_may_be_the_import():
    context = files()
    payload = unit(context)
    earlier = {"effective_from": "2020-01-01", "effective_to": "2025-12-31"}
    versions = [version("monthly_allotment", **earlier), version("monthly_allotment")]
    changed_rule(payload, versions=versions)
    assert checks(context, payload=payload) == set()


def test_one_rule_hands_the_import_on():
    context = files()
    payload = unit(context)
    payload["rules"].append(hands_on(context[PROVIDER], "the_same_again"))
    cases = yaml.safe_load(text(CASES))
    for found in cases:
        found["output"][f"{MODULE}#the_same_again"] = found["output"][
            f"{MODULE}#monthly_allotment_here"
        ]
    assert LIMIT in checks(context, cases, payload)


def test_the_proof_names_the_imported_file_as_it_is():
    context = files()
    payload = unit(files(provider(module={"summary": "An older text."})))
    assert LIMIT in checks(context, payload=payload)


def import_in_the_proof(payload):
    atoms = payload["rules"][1]["metadata"]["proof"]["atoms"]
    return next(atom["import"] for atom in atoms if "import" in atom)


@pytest.mark.parametrize("name", ["monthly_allotment", "extra_amount"])
def test_the_proof_names_the_file_that_is_imported(name):
    """The allotment reads the days; the file that the proof names doesn't."""
    context = files(READS_DAYS["a formula"])
    payload = unit(context)
    payload["imports"].append(f"{BEHIND}#extra_amount")
    digest = hashlib.sha256(context[BEHIND].encode()).hexdigest()
    import_in_the_proof(payload).update(
        target=f"{BEHIND}#{name}", hash=f"sha256:{digest}"
    )
    assert LIMIT in checks(context, payload=payload)


def test_the_proof_names_one_import():
    context = files()
    payload = unit(context)
    other = {**import_in_the_proof(payload), "output": "extra_amount"}
    payload["rules"][1]["metadata"]["proof"]["atoms"].append(
        {"path": "versions[0].formula", "kind": "import", "import": other}
    )
    assert LIMIT in checks(context, payload=payload)


def test_every_file_behind_the_import_has_to_be_there():
    context = files()
    payload = unit(context)
    del context[BEHIND]
    assert LIMIT in checks(context, payload=payload)


@pytest.mark.parametrize(
    "second",
    [
        text(behind()) + "rules: []\n",
        text(behind(module={"summary": "x", "kind": "composition"})),
        text(behind()) + "imports: one\n",
        text(behind()).replace("rules:\n- name:", "rules:\n- <<: {a: 1}\n  name:"),
        "- a list\n",
        "rules: [",
    ],
)
def test_a_file_that_is_not_read_plainly_changes_nothing(second):
    assert LIMIT in checks(files() | {BEHIND: second})


@pytest.mark.parametrize("name", ["allotment_by_days", "allotment_is_too_small"])
def test_the_import_names_no_rule_of_the_file(name):
    """The engine reads all files with one list of names."""
    assert LIMIT in checks(files(provider(f"income_of_household + {name}")))


def with_a_third_file(rules, context=None):
    """The checks of the file if it also imports one rule of a third file."""
    context = context or files()
    payload = unit(context)
    payload["imports"].append(f"{THIRD}#other")
    context[THIRD] = text(file([rule("other", "1"), *rules]))
    return checks(context, payload=payload)


def record(target, **fields):
    relation = {"type": "sets", "target": target, "value": f"{THIRD}#other", **fields}
    return {
        "name": "record",
        "kind": "source_relation",
        "source": "synthetic",
        "source_relation": relation,
    }


def second_name(name):
    return {
        "name": "present_member",
        "kind": "derived_relation",
        "source": "synthetic",
        "derived_relation": {
            "arity": 2,
            "source_relation": "members",
            "entity": "Household",
            "member_relation": name,
        },
        "versions": [version("days_left_in_month > 1")],
    }


def test_no_third_file_gives_a_name_that_the_import_reads():
    context = files(second=behind("supplement + bonus"))
    days = rule("bonus", "days_left_in_month")
    assert LIMIT in with_a_third_file([days], dict(context))
    # A rule with a name that the import doesn't read has no part in it.
    prize = {**days, "name": "prize"}
    assert LIMIT not in with_a_third_file([prize], dict(context))


@pytest.mark.parametrize(
    "target", [f"{BEHIND}#input.supplement", f"{BEHIND}#extra_amount"]
)
def test_no_third_file_has_a_record_on_a_name_that_the_import_reads(target):
    assert LIMIT in with_a_third_file([record(target)])


@pytest.mark.parametrize(
    "name", ["monthly_allotment_here", "allotment_by_days", "allotment_issued"]
)
def test_no_record_names_a_rule_of_the_file(name):
    assert LIMIT in with_a_third_file([record(f"{MODULE}#{name}")])
    assert LIMIT not in with_a_third_file([record(f"{THIRD}#other_rule")])


def test_the_file_of_the_amount_may_have_a_record_on_its_own_rule():
    first = provider()
    own = record(f"{PROVIDER}#monthly_allotment", value=f"{BEHIND}#extra_amount")
    first["rules"].append(own)
    assert LIMIT not in checks(files(first))


def test_the_imported_file_has_the_rule_that_the_import_names():
    """The engine takes the rule from any file, so a third one can have it."""
    other = file([rule("another_amount", "1")])
    given = rule("monthly_allotment", "days_left_in_month")
    assert LIMIT in with_a_third_file([given], files(other))
    assert LIMIT in with_a_third_file([], files(other))


@pytest.mark.parametrize("name", ["members", f"{PROVIDER}#relation.members"])
def test_no_relation_takes_a_name_that_the_import_reads(name):
    context = files(provider("150 * len(members)"))
    assert LIMIT in with_a_third_file([second_name(name)], dict(context))
    assert LIMIT not in with_a_third_file([second_name("others")], dict(context))


@pytest.mark.parametrize(
    "more",
    [
        record(f"{BEHIND}#input.supplement"),
        record(f"{MODULE}#monthly_allotment_here"),
        record(f"{MODULE}#allotment_by_days"),
        second_name("extra_amount"),
    ],
    ids=[
        "a name behind the import",
        "the rule that hands it on",
        "another rule",
        "a second name",
    ],
)
def test_the_file_itself_has_no_such_record_or_relation(more):
    context = files()
    payload = unit(context)
    payload["rules"].append(more)
    assert LIMIT in checks(context, payload=payload)


def beside_an_exemption(
    rule_name,
    condition,
    how,
    *,
    exempt=False,
    exemption="has_exemption",
    facts=(),
    imports=(),
    more=(),
):
    """A rule that reads an exemption, and a household that gets $10."""
    flag = {"name": "has_exemption", **MONTHLY, "dtype": "Boolean"}
    exempts = rule("household_is_exempt", exemption, **YES_OR_NO)
    third = file([exempts, *more], [flag, *map(fact, facts)], imports)
    context = files() | {THIRD: text(third)}
    payload = unit(context)
    cases = yaml.safe_load(text([BELOW, NEARLY, AT_TEN, ABOVE]))
    if rule_name == "allotment_issued":
        if "allotment_is_too_small" not in condition:
            without_the_yes_or_no_rule(payload, cases)
        condition = f"if {condition}: 0 else: allotment_by_days"
    decides = next(r for r in payload["rules"] if r["name"] == rule_name)
    stated_fact = f"{THIRD}#input.has_exemption"
    target = f"{THIRD}#household_is_exempt"
    if how == "a fact of the file":
        stated_fact = f"{MODULE}#input.household_is_exempt"
        payload["inputs"].append({**flag, "name": "household_is_exempt"})
    else:
        payload["imports"].append(target)
    if how == "an import":
        atoms = decides["metadata"]["proof"]["atoms"]
        atoms.append(import_atom(context[THIRD], target))
    if how == HANDED_ON:
        own = hands_on(context[THIRD], "exempt_here", target, **YES_OR_NO)
        payload["rules"].append(own)
        condition = condition.replace("household_is_exempt", "exempt_here")
    decides["versions"][0]["formula"] = condition
    for found in cases:
        known = exempt and found["name"] == AT_TEN["name"]
        found["input"][stated_fact] = known
        if how == HANDED_ON:
            answer = "holds" if known else "not_holds"
            found["output"][f"{MODULE}#exempt_here"] = answer
    return context, cases, payload


def without_the_yes_or_no_rule(payload, cases):
    payload["rules"].pop(3)
    for found in cases:
        del found["output"][f"{MODULE}#allotment_is_too_small"]


HANDED_ON = "a rule that hands it on"
EXEMPTIONS = ["a fact of the file", "an import", HANDED_ON]
LESS_THAN_TEN = "allotment_by_days < least_allotment"
WITHOUT_EXEMPTION = f"{LESS_THAN_TEN} and not household_is_exempt"
with_an_exemption = pytest.mark.parametrize(
    ("rule_name", "condition"),
    [
        (rule_name, condition)
        for rule_name in ("allotment_is_too_small", "allotment_issued")
        for condition in (
            WITHOUT_EXEMPTION,
            f"not household_is_exempt and {LESS_THAN_TEN}",
        )
    ],
)


@pytest.mark.parametrize("how", EXEMPTIONS)
@with_an_exemption
def test_the_limit_decides_nothing_for_an_exempt_household(rule_name, condition, how):
    """An exempt household gets its allotment below $10 too."""
    assert LIMIT in checks(*beside_an_exemption(rule_name, condition, how, exempt=True))


@pytest.mark.parametrize("how", EXEMPTIONS)
@with_an_exemption
def test_the_limit_decides_if_the_exemption_is_known(rule_name, condition, how):
    found = checks(*beside_an_exemption(rule_name, condition, how))
    assert (LIMIT in found) is (how == "an import")


@pytest.mark.parametrize("how", EXEMPTIONS)
def test_the_exemption_may_stand_in_another_rule_than_the_comparison(how):
    condition = "allotment_is_too_small and not household_is_exempt"
    found = beside_an_exemption("allotment_issued", condition, how, exempt=True)
    assert LIMIT not in checks(*found)


@pytest.mark.parametrize(
    ("condition", "more", "known"),
    [
        ("amount_issued > 50", {"facts": ["amount_issued"]}, True),
        ("amount_issued > 50", {}, False),
        (
            "amount_issued > 50",
            {"facts": ["amount_issued"], "imports": [f"{BEHIND}#extra_amount"]},
            False,
        ),
        ("max(amount_issued, 0) > 50", {"facts": ["amount_issued"]}, False),
        ("days_left_in_month > 40", {"facts": ["days_left_in_month"]}, False),
    ],
    ids=[
        "a listed fact",
        "a fact that isn't listed",
        "a file with imports",
        "a function",
        "the changed fact",
    ],
)
def test_what_an_imported_yes_or_no_reads_has_to_be_known(condition, more, known):
    exemption = f"has_exemption and {condition}"
    found = beside_an_exemption(
        "allotment_issued", WITHOUT_EXEMPTION, HANDED_ON, exemption=exemption, **more
    )
    assert (LIMIT not in checks(*found)) is known


def test_the_case_has_to_state_the_yes_or_no_that_is_handed_on():
    found = beside_an_exemption("allotment_issued", WITHOUT_EXEMPTION, HANDED_ON)
    _context, cases, _payload = found
    del cases[2]["output"][f"{MODULE}#exempt_here"]
    assert LIMIT in checks(*found)


def reads_a_fact(name, more=(), address=FOURTH):
    """The checks if the exemption reads this fact, and a file also has these rules."""
    context, cases, payload = beside_an_exemption(
        "allotment_is_too_small",
        WITHOUT_EXEMPTION,
        HANDED_ON,
        exemption=f"has_exemption and {name} <= 9",
        facts=[name],
    )
    if address == MODULE:
        payload["rules"].extend(more)
    else:
        payload["imports"].append(f"{FOURTH}#other")
        context[FOURTH] = text(file([rule("other", "1"), *more]))
    return checks(context, cases, payload)


def test_an_imported_yes_or_no_reads_no_rule_of_the_file():
    """The engine reads all files with one list of names."""
    assert LIMIT in reads_a_fact("allotment_by_days")
    assert LIMIT not in reads_a_fact("amount_issued")


@pytest.mark.parametrize("address", [MODULE, FOURTH], ids=["the file", "another file"])
@pytest.mark.parametrize(
    ("given", "unused"),
    [
        (rule("amount_issued", "days_left_in_month"), rule("prize", "1")),
        (record(f"{THIRD}#input.amount_issued"), record(f"{FOURTH}#other_rule")),
        (record(f"{THIRD}#household_is_exempt"), record(f"{FOURTH}#input.other")),
        (record(f"{MODULE}#exempt_here"), record(f"{MODULE}#exempt_there")),
        (second_name("amount_issued"), second_name("others")),
    ],
    ids=[
        "a rule",
        "a record on a fact",
        "a record on the import",
        "a record on the rule that hands it on",
        "a second name",
    ],
)
def test_only_its_file_gives_the_names_of_an_imported_yes_or_no(given, unused, address):
    assert LIMIT in reads_a_fact("amount_issued", [given], address)
    assert LIMIT not in reads_a_fact("amount_issued", [unused], address)


@pytest.mark.parametrize("exemption", ["has_exemption", "is_exempt_by_status"])
@pytest.mark.parametrize(
    ("target", "kept"),
    [
        ("household_is_exempt", False),
        ("is_exempt_by_status", False),
        ("another_rule", True),
        (None, True),
    ],
)
def test_no_record_in_its_file_names_a_rule_beside_a_yes_or_no(exemption, target, kept):
    """Another rule of that file may read the changed fact."""
    more = [
        rule("is_exempt_by_status", "has_exemption", **YES_OR_NO),
        rule("much_is_left", "days_left_in_month > 2", **YES_OR_NO),
    ]
    if target:
        more.append(record(f"{THIRD}#{target}", value=f"{THIRD}#much_is_left"))
    found = beside_an_exemption(
        "allotment_is_too_small",
        WITHOUT_EXEMPTION,
        HANDED_ON,
        exemption=exemption,
        facts=["days_left_in_month"],
        more=more,
    )
    assert (LIMIT not in checks(*found)) is kept


def test_no_record_names_one_of_two_rules_that_hand_a_yes_or_no_on():
    found = beside_an_exemption("allotment_issued", WITHOUT_EXEMPTION, HANDED_ON)
    context, _cases, payload = found
    target = f"{THIRD}#household_is_exempt"
    second = hands_on(context[THIRD], "exempt_there", target, **YES_OR_NO)
    payload["rules"].append(second)
    assert LIMIT not in checks(*found)
    payload["rules"].append(record(f"{MODULE}#exempt_here"))
    assert LIMIT in checks(*found)


@pytest.mark.parametrize(
    ("at_ten", "formula", "shown"),
    [
        (AT_TEN, f"if {LESS_THAN_TEN}: 0 else: allotment_by_days", True),
        (TEN_DOLLARS, f"if {LESS_THAN_TEN}: 0 else: allotment_by_days", False),
        (
            AT_TEN,
            f"if {LESS_THAN_TEN} or {LESS_THAN_TEN}: 0 else: allotment_by_days",
            False,
        ),
    ],
    ids=["three days", "one day", "the same comparison twice"],
)
def test_a_changed_fact_has_to_turn_the_comparison_round(at_ten, formula, shown):
    """After $10 for one day, no days give $0 with the limit and without it."""
    context = files()
    payload = unit(context)
    cases = yaml.safe_load(text([BELOW, NEARLY, at_ten, ABOVE]))
    without_the_yes_or_no_rule(payload, cases)
    payload["rules"][3]["versions"][0]["formula"] = formula
    assert (LIMIT not in checks(context, cases, payload)) is shown


@pytest.mark.parametrize("imported", [False, True])
def test_no_fact_of_the_file_changes_an_amount_of_imports_alone(imported):
    """The same file with the amount as a fact of its own shows the limit."""
    payload = unit(files())
    limit, handed_on, _by_days, small, issued = payload["rules"]
    small["versions"][0]["formula"] = "monthly_allotment_here < least_allotment"
    issued["versions"][0]["formula"] = (
        "if allotment_is_too_small: 0 else: monthly_allotment_here"
    )
    cases = [case(monthly, 30) for monthly in (5, 9, 10, 330)]
    for found in cases:
        del found["output"][f"{MODULE}#allotment_by_days"]
    payload["rules"] = [limit, handed_on, small, issued]
    if not imported:
        payload["rules"].remove(handed_on)
        payload["imports"] = []
        payload["inputs"] = [fact("monthly_allotment_here")]
        for found in cases:
            amount = found["output"].pop(f"{MODULE}#monthly_allotment_here")
            found["input"] = {f"{MODULE}#input.monthly_allotment_here": amount}
    assert (LIMIT in checks(cases=cases, payload=payload)) is imported


@pytest.mark.parametrize(
    "formula",
    [
        "min(allotment_by_days, most_allotment)",
        "if allotment_by_days > most_allotment: most_allotment else: allotment_by_days",
    ],
)
def test_a_cap_gives_the_same_amount_on_both_sides(formula):
    sentence = "The allotment for the initial month is not more than $10."
    context = files()
    payload = unit(context)
    payload["rules"][0] = rule("most_allotment", "10", sentence, kind="parameter")
    payload["rules"][3:] = [rule("allotment_issued", formula, sentence)]
    cases = yaml.safe_load(text([BELOW, AT_TEN, ABOVE]))
    for found in cases:
        outputs = found["output"]
        del outputs[f"{MODULE}#allotment_is_too_small"]
        share = outputs[f"{MODULE}#allotment_by_days"]
        outputs[f"{MODULE}#allotment_issued"] = min(10, share)
    source = f"(a) {SHARE}\n\n(b) {sentence}"
    assert LIMIT in checks(context, cases, payload, source)


@pytest.mark.parametrize("decides", [True, False])
def test_the_comparison_decides_the_rule_with_the_sentence(decides):
    """The comparison itself stands in a rule that quotes another sentence."""
    context = files()
    payload = unit(context)
    small, issued = payload["rules"][3:]
    small["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = SHARE
    cases = yaml.safe_load(text([BELOW, NEARLY, AT_TEN, ABOVE]))
    if not decides:
        issued["versions"][0]["formula"] = (
            "if allotment_is_too_small: allotment_by_days else: allotment_by_days"
        )
        for found in cases:
            outputs = found["output"]
            share = outputs[f"{MODULE}#allotment_by_days"]
            outputs[f"{MODULE}#allotment_issued"] = share
    assert (LIMIT not in checks(context, cases, payload)) is decides


def test_only_the_limit_changes(monkeypatch):
    """Without a case below $10 the sentence still lacks its own evidence."""
    few = [TEN_DOLLARS, ABOVE]
    formula = "complete-source-unit:tests/formula-branch-unwitnessed"
    assert checks(cases=few) == {formula}
    monkeypatch.setattr(stated, "_stated", lambda *_: None)
    assert checks(cases=few) == {formula, LIMIT}
    assert checks() == {LIMIT}


def test_a_value_that_is_known_already_stays():
    rules = {"here": rule("here", "imported")}
    values = {"held_amounts": {"here": 300}, "require_asserted_value": False}
    known = sc._case_dependency_environment
    assert known(rules, BELOW, formula_environment={}, **values) == {"here": 300}
    assert known(rules, BELOW, formula_environment={"here": 5}, **values) == {}


def test_the_names_of_a_fact():
    amounts = stated.StatedAmounts({"here": frozenset({"income", "input"})})
    values = {"here": 300, "other": 1}
    assert amounts.kept({"us:a#input.days", "input.days", "days"}, values) == {
        "here": 300
    }
    assert amounts.kept({"us:a#input.income", "input.income", "income"}, values) == {}
    assert amounts.kept({"us:a#input.odd-name", "odd-name"}, values) == {}
    assert amounts.kept({"days"}, {}) == {}
    assert amounts.kept(set(), values) == {"here": 300}


# Files on disk, as the validator finds them.


def on_disk(tmp_path, context, payload, cases, *, engine=None):
    root = tmp_path.resolve()
    checkout = root / "rulespec-us"
    paths = {**context, MODULE: text(payload)}
    for address, content in paths.items():
        path = checkout / f"{address.replace(':', '/')}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    path = checkout / f"{MODULE.replace(':', '/')}.yaml"
    path.with_suffix(".test.yaml").write_text(text(cases))
    release = _bind_test_corpus_release(
        checkout, root / "axiom-corpus", citation_path=CITATION, body=SOURCE
    )
    user = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for arguments in (["init", "-q"], ["add", "."], [*user, "commit", "-qm", "x"]):
        subprocess.run(["git", *arguments], cwd=checkout, check=True)
    return path, vp.ValidatorPipeline(
        checkout / "us",
        engine or root / "axiom-rules-engine",
        local_corpus_release=release,
        enable_oracles=False,
        max_workers=1,
        require_complete_source_unit=True,
        source_citation_path=CITATION,
    )


@pytest.mark.parametrize("missing", [False, True])
def test_the_validator_follows_the_imports_on_disk(tmp_path, missing):
    context = files()
    payload = unit(context)
    if missing:
        del context[BEHIND]
    path, pipeline = on_disk(tmp_path, context, payload, CASES)
    issues = pipeline._complete_source_unit_issues(
        path.read_text(),
        validation_source_texts={CITATION: SOURCE},
        test_cases=CASES,
        rules_file=path,
    )
    assert (LIMIT in {getattr(issue, "check", None) for issue in issues}) is missing


@pytest.mark.parametrize("wrong", [False, True])
def test_the_engine_refuses_a_wrong_stated_amount(tmp_path, real_engine, wrong):
    context = files()
    cases = yaml.safe_load(text(CASES))
    if wrong:
        # The household gets $150, and the case says $300.
        cases[2]["input"][f"{PROVIDER}#input.income_of_household"] = 149
    path, pipeline = on_disk(
        tmp_path, context, unit(context), cases, engine=real_engine.root
    )
    with (
        vp._authoritative_corpus_scope(pipeline.local_corpus_release),
        vp._authoritative_rulespec_dependency_scope(()),
    ):
        issues = pipeline._run_rulespec_ci(path).issues
    failed = [str(issue) for issue in issues if str(issue).startswith("Test case")]
    assert any("monthly_allotment_here" in issue for issue in failed) is wrong
    assert bool(failed) is wrong
    assert LIMIT not in {getattr(issue, "check", None) for issue in issues}
