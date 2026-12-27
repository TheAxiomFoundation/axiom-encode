"""A reviewed entry names the outputs of other modules that decide one condition.

Made-up law, rules and entries, after 26 USC 32(c)(1)(E).
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json

import pytest

from axiom_encode.harness import capital_gift_evidence, decided_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from tests.pair_cases import CITATION, MODULE, pair_finding

BAR = (
    "(1) A credit is allowed unless the taxpayer has no number, the spouse has no number"
    " or the taxpayer is married."
)
LAW = f"{BAR}\n(2) A fee is due only if the return is late."
OTHER = "us:statutes/7/9998"
OUTPUTS = {"own_number": "has_number", "spouse_number": "of_spouse", "married": "wed"}
OWN, SPOUSE, MARRIED = ADDRESSES = [f"{OTHER}#{name}" for name in OUTPUTS]
NO_OWN, NO_SPOUSE, WED = "own_missing", "spouse_missing", "married_here"
BARRED, CREDIT = "credit_is_barred", "credit_is_allowed"
LATE, FEE = "return_is_late", "fee_is_due"
FORMULA = f"{NO_OWN} or {NO_SPOUSE} or {WED}"
LISTED = [f"not {OWN}", f"not {SPOUSE}", MARRIED]
RULES = {
    NO_OWN: "not own_number",
    NO_SPOUSE: "not spouse_number",
    WED: "married",
    BARRED: FORMULA,
    CREDIT: f"not {BARRED}",
    FEE: LATE,
}
# Own number missing, spouse's number missing, married.
FOUR = [
    (False, False, False),
    (True, False, False),
    (False, True, False),
    (False, False, True),
]


def decided(listed=LISTED, join="any", way="lowers", result=CREDIT, module=MODULE):
    return {join: listed, way: f"{module}#{result}"}


def asked(result=f"{MODULE}#{CREDIT}"):
    """The questions that the made-up entry holds for its reviewers."""
    return [
        *(f"Is {a} the right output for this condition?" for a in ADDRESSES),
        'Does "not" stand before each output that the page turns round?',
        'Does the page join them by "or"? Name one case for each of them alone.',
        "Do these words hold another condition? Which rule holds it, and which two cases"
        " show it?",
        f"If the condition is met and nothing else changes, does that lower {result}?",
        f"Do the rules that read {result} use it the right way round?",
        f"Which other results have to follow this list, and does each read {result}?",
    ]


def entry(text=BAR, decided_by=None, law=LAW, **change):
    row = {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "decided_elsewhere",
        "decided_by": decided_by or decided(),
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    } | change
    return {"reviewer_must_verify": decided_elsewhere.questions(row)} | row


def quoting(words, formula):
    return [("2020-01-01", formula, words)]


def case(answers, late=False, day="2021-01", bar=None, **results):
    own, spouse, wed = answers
    barred = (own or spouse or wed) if bar is None else bar
    return (
        day,
        {
            f"{OTHER}#input.has_number": not own,
            f"{OTHER}#input.of_spouse": not spouse,
            f"{OTHER}#input.wed": wed,
            LATE: late,
        },
        dict(zip((NO_OWN, NO_SPOUSE, WED), answers))
        | {BARRED: barred, CREDIT: not barred, FEE: late}
        | results,
    )


CASES = [*map(case, FOUR), case(FOUR[1], late=True)]


@pytest.fixture
def finding(monkeypatch):
    """The pair finding of a file with some entries."""

    def run(rules=RULES, cases=CASES, entries=(entry(),), law=LAW, whole=BAR):
        lines = "\n".join(e if isinstance(e, str) else json.dumps(e) for e in entries)
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        provider = json.dumps(
            {
                "format": "rulespec/v1",
                "inputs": [{"name": name} for name in OUTPUTS.values()],
                "rules": [
                    {
                        "name": name,
                        "kind": "derived",
                        "entity": "Person",
                        "dtype": "Judgment",
                        "period": "Year",
                        "versions": [{"effective_from": "2020-01-01", "formula": fact}],
                    }
                    for name, fact in OUTPUTS.items()
                ],
            }
        )
        digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
        words = {name: "credit is allowed" for name in rules}
        words |= {BARRED: whole, FEE: "the return is late"}
        return pair_finding(
            law,
            {
                n: quoting(words[n], f) if isinstance(f, str) else f
                for n, f in rules.items()
            },
            cases,
            where="7 USC 9999(a)(1), 7 USC 9999(a)(2)",
            imports={
                rule: [
                    {"target": f"{OTHER}#{name}", "output": name, "hash": digest}
                    for name in OUTPUTS
                    if name in str(text).replace("(", " ").replace("'", " ").split()
                ]
                for rule, text in rules.items()
            },
            context={OTHER: provider},
        )

    return run


def test_the_entry_settles_its_condition_and_no_other(finding):
    assert finding() is None
    unread = finding(entries=[])
    assert BAR in unread
    # The other condition keeps its own demand.
    other = finding(cases=CASES[:4])
    assert BAR not in other and "only if the return is late" in other


def test_the_finding_names_what_would_meet_the_entry(finding):
    issue = finding(cases=CASES[1:])
    for words in (
        "a reviewed entry names what decides it: any of `" + "`, `".join(LISTED) + "`.",
        "One rule for each of them hands the output on",
        f"`{MODULE}#{CREDIT}` falls where the condition is met",
        "Not met here: two cases of one period in which only `",
        "docs/reviewed-readings.md lists everything that the file needs.",
    ):
        assert words in issue
    assert "hands the output on" not in finding(entries=[])


@pytest.mark.parametrize("missing", range(4))
def test_each_output_needs_its_pair(finding, missing):
    assert BAR in finding(cases=[c for n, c in enumerate(CASES[:4]) if n != missing])


def test_other_facts_may_differ_in_a_pair_but_not_the_period(finding):
    facts = [
        case(answers, late=n in (1, 3), fee_is_due=n in (1, 3))
        for n, answers in enumerate(FOUR)
    ]
    assert BAR not in (finding(cases=facts) or "")
    days = ["2021-01", "2021-02", "2021-03", "2021-04"]
    cases = [case(answers, day=day) for answers, day in zip(FOUR, days)]
    assert BAR in finding(cases=[*cases, CASES[4]])


def test_an_entry_for_a_part_or_for_more_changes_nothing(finding):
    for text in ("unless the taxpayer has no number", LAW):
        issue = finding(entries=[entry(text)])
        assert BAR in issue and "hands the output on" not in issue


def test_the_text_is_the_one_that_the_finding_prints(finding):
    # It can start after the label and end inside the sentence.
    cut = (
        "unless the taxpayer or the spouse has no number or the taxpayer is married or "
    )
    law = f"(1) A credit is allowed {cut}unless the return is late."

    def asks(*texts):
        rows = [entry(text, law=law) for text in texts]
        return cut.strip() in (finding(entries=rows, law=law, whole=cut.strip()) or "")

    assert asks() and not asks(cut)
    assert asks(cut.strip()) and asks(f"(1) A credit is allowed {cut}") and asks(law)


def test_one_broken_line_makes_the_list_unreadable(finding):
    assert BAR in finding(
        entries=[entry(), entry("(2)") | {"decided_by": decided([OWN])}]
    )


@pytest.mark.parametrize(
    "listed",
    [
        [],
        [OWN],
        [OWN, OWN],
        [OWN, f"not {OWN}"],
        [OWN, OWN.replace("own", "OWN")],
        {OWN: [], SPOUSE: []},
        f"{OWN} {SPOUSE}",
        [OWN, None],
        [OWN, ""],
        [f"{OTHER}#output_{n}" for n in range(13)],
        # Words of the page beside an address.
        [OWN, "the taxpayer is married"],
        *(
            [OWN, address]
            for address in (
                f"not not {SPOUSE}",
                f"Not {SPOUSE}",
                f"not  {SPOUSE}",
                f"{MODULE}#barred",
                f"{MODULE.replace('/a', '/A')}#barred",
                f"{MODULE}.yaml#barred",
                f"{MODULE}.YAML#barred",
                f"{MODULE}.yml#barred",
                f"{OTHER}/...#wed",
                f"{OTHER}/.#wed",
                f"{OTHER}/..#wed",
                f"{OTHER}/a.#wed",
                f"{OTHER}//a#wed",
                f"{OTHER}/#wed",
                f"{OTHER}#",
                f"{OTHER}#wed ",
                f" {OTHER}#wed",
                f"{OTHER}#wed\n",
                OTHER,
                "us:/#wed",
                "us:wed#wed",
                "us:manual/7#wed",
                "uk:statutes/7/9998#wed",
                "us-nyc:statutes/7#wed",
            )
        ),
        # The items of a list on the page.
        ["the taxpayer is married"],
        ["the taxpayer is married", ""],
        ["the taxpayer is married", " the spouse is not"],
        ["the taxpayer is married", "the spouse\nis not"],
        [f"item {n}" for n in range(13)],
    ],
)
def test_a_broken_list_is_refused(listed):
    row = entry() | {"decided_by": decided(listed)}
    assert not decided_elsewhere.valid(row)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


@pytest.mark.parametrize(
    "decided_by",
    [
        None,
        LISTED,
        {},
        {"any": LISTED},
        {"lowers": f"{MODULE}#{CREDIT}"},
        {"any": LISTED, "all": LISTED},
        decided() | {"all": LISTED},
        decided() | {"raises": f"{MODULE}#{BARRED}"},
        decided() | {"note": "x"},
        {"one": LISTED, "lowers": f"{MODULE}#{CREDIT}"},
        {"any": LISTED, "changes": f"{MODULE}#{CREDIT}"},
        *(
            {"any": LISTED, "lowers": result}
            for result in (
                None,
                CREDIT,
                [f"{MODULE}#{CREDIT}"],
                f"{OTHER}#{CREDIT}",
                f"{MODULE}/b#{CREDIT}",
                f"{MODULE}.yaml#{CREDIT}",
                f"{MODULE.replace('/a', '/A')}#{CREDIT}",
                f"{MODULE}#",
                f"not {MODULE}#{CREDIT}",
            )
        ),
    ],
)
def test_an_entry_has_one_list_and_one_result_of_its_own_module(decided_by):
    row = entry() | {"decided_by": decided_by}
    assert not decided_elsewhere.valid(row)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


def test_other_addresses_and_words_are_read():
    good = [
        "us-co:regulations/99-ccr-1--edition-2026-10/4.207.3#wed",
        "not us:regulations/99-cfr/1/b/iii#wed",
        "us-sd:policies/dss/snap-policy-procedure-manual--edition-2026-12/10620#wed",
        *(f"{OTHER}/a/38#output_{n}" for n in range(9)),
    ]
    assert len(good) == 12
    for listed in (good, [f"item {n}" for n in range(12)]):
        for join in ("any", "all"):
            for way in ("raises", "lowers"):
                row = entry(decided_by=decided(listed, join, way))
                assert rr.parse(json.dumps(row))


def test_the_questions_are_these():
    assert decided_elsewhere.questions(entry()) == asked()
    result = f"{MODULE}#{CREDIT}"
    words = ["the taxpayer is married", "the spouse has no number"]
    row = entry(decided_by=decided(words, "all", "raises"))
    assert decided_elsewhere.questions(row) == [
        "Is each item of the page's list named once, and nothing that is no item?",
        "The words between the items and behind the last one: is there an item among"
        " them, and which rule holds the rest?",
        "Does each item's rule say yes exactly when the item, as printed, is met?",
        'Does the page join them by "and"? Name one case for each of them alone.',
        asked()[5],
        f"If the condition is met and nothing else changes, does that raise {result}?",
        *asked()[7:],
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"citation_path": None},
        {"citation_path": 7},
        {"citation_path": "us"},
        {"operand_words": [["number"]]},
        {"decided_by": decided(LISTED[:2]), "reviewer_must_verify": asked()[1:]},
        {"decided_by": decided(join="all")},
        {"decided_by": decided(way="raises")},
        {"decided_by": decided(result=BARRED)},
        *({"reviewer_must_verify": [q for q in asked() if q != o]} for o in asked()),
    ],
)
def test_a_broken_entry_is_refused(change):
    rr.parse(json.dumps(entry()))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry() | change))


def made(name, formula, quote="credit is allowed", **change):
    atom = {"path": "versions[0].formula", "kind": "formula"}
    source = {"corpus_citation_path": CITATION, "excerpt": quote}
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "metadata": {"proof": {"atoms": [atom | {"source": source}]}},
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    } | change


def shown(
    change=None,
    rules=(),
    cases=FOUR,
    state=lambda _number, output: output,
    more=dict,
    row=None,
    law=LAW,
    module=MODULE,
    **payload,
):
    """The check itself. ``change`` alters a rule, ``more`` and ``state`` a case."""

    file = {
        "imports": ADDRESSES,
        "inputs": [{"name": LATE}],
        "rules": [
            made(name, formula, BAR if name == BARRED else "credit is allowed")
            | (change or {}).get(name, {})
            for name, formula in RULES.items()
        ]
        + list(rules),
    } | payload
    tests = []
    for number, answers in enumerate(cases):
        output = {
            f"{module}#{name}": value
            if isinstance(value, str)
            else ("not_holds", "holds")[value]
            for name, value in case(answers)[2].items()
        }
        facts = {
            f"{OTHER}#input.has_number": not answers[0],
            f"{module}#input.{LATE}": False,
        }
        one = {"name": str(number), "period": "2021-01", "input": facts}
        tests.append(one | {"output": state(number, output)} | more())
    return not decided_elsewhere.missing(row or entry(law=law), law, file, tests)


def formula(text, name=BARRED):
    return {name: {"versions": [{"effective_from": "2020-01-01", "formula": text}]}}


@pytest.mark.parametrize(
    "text",
    [
        FORMULA,
        f"({NO_OWN}) or ({WED} or {NO_SPOUSE})",
        f"not (not {NO_OWN} and not {NO_SPOUSE} and not {WED})",
    ],
)
def test_the_condition_may_be_written_in_other_ways(text):
    assert shown(formula(text))
    described = {"label": "x", "source": "x", "source_url": "x", "description": "x"}
    assert shown({name: described for name in RULES})


@pytest.mark.parametrize(
    "text",
    [
        # One of the outputs is missing, or stands only in a comment or a string.
        f"{NO_OWN} or {NO_SPOUSE}",
        f"{NO_OWN} or {NO_SPOUSE}  # {WED}",
        f'{NO_OWN} or {NO_SPOUSE} or "{WED}" == "x"',
        # One of them never turns the answer.
        f"{NO_OWN} or {NO_SPOUSE} or ({WED} and not {WED})",
        # They are joined in another way.
        f"{NO_OWN} and {NO_SPOUSE} and {WED}",
        f"{NO_OWN} or ({NO_SPOUSE} and {WED})",
        f"not ({FORMULA})",
        f"{NO_OWN} or {NO_SPOUSE} or not {WED}",
        # Something else than yes or no.
        f"({FORMULA}) and {LATE}",
        f"({FORMULA}) and own_number",
        f"({FORMULA}) == true",
        f"{NO_OWN} == {NO_SPOUSE} or {NO_SPOUSE} or {WED}",
        f"if {NO_OWN}: true else: {WED} or {NO_SPOUSE}",
        f"count_where(members, {NO_OWN}) > 0 or {WED} or {NO_SPOUSE}",
        f"len(members) > 0 and ({FORMULA})",
        f"({FORMULA}) or price > 100",
        f"{FORMULA} or {CREDIT}",
        f"holds({NO_OWN}) or {WED} or {NO_SPOUSE}",
        f'"""x""" {FORMULA}',
        f"{NO_OWN} or ({WED} or",
        # Plain words that join these rules in another way.
        f"{NO_OWN} if {WED} else {NO_SPOUSE}",
        f"{NO_OWN} or {WED} is {NO_SPOUSE}",
        f"{FORMULA} or 1",
        # RuleSpec could read each of these otherwise than Python does.
        f"{FORMULA}  # in both",
        f"{NO_OWN} # one\r or {WED} or {NO_SPOUSE}",
        f"{NO_OWN}\nor {WED} or {NO_SPOUSE}",
        f"{FORMULA} or false",
        f"{FORMULA}\n",
        # Python reads this wide letter as another way to write the name.
        FORMULA.replace("own", chr(0xFF4F) + "wn"),
        "",
        True,
        None,
    ],
)
def test_the_condition_holds_only_the_listed_outputs(text):
    assert not shown(formula(text))


@pytest.mark.parametrize("name", [BARRED, NO_OWN, WED])
@pytest.mark.parametrize(
    "change",
    [
        {"dtype": "Boolean"},
        {"dtype": "Money"},
        {"kind": "parameter"},
        {"entity": "Family"},
        {"period": "Year"},
        {"source_relation": {"type": "sets", "target": "us:statutes/7/9997#x"}},
        {"derived_relation": {"member_relation": "members"}},
        {"indexed_by": "size"},
        {"default": True},
        {"versions": []},
        {"versions": None},
    ],
)
def test_these_rules_are_plain_judgments_of_one_kind(name, change):
    assert shown()
    assert not shown({name: change})


@pytest.mark.parametrize("name", [BARRED, NO_OWN])
def test_each_of_these_rules_has_one_version(name):
    version = {"effective_from": "2020-01-01", "formula": RULES[name]}
    assert shown({name: {"versions": [version | {"effective_to": "2030-01-01"}]}})
    later = version | {"effective_from": "2023-01-01"}
    assert not shown({name: {"versions": [version, later]}})
    assert not shown({name: {"versions": [version | {"values": {"1": 2}}]}})
    # The cases lie outside the one version.
    assert not shown({name: {"versions": [later]}})
    assert not shown({name: {"versions": [version | {"effective_to": "2020-12-31"}]}})


def test_one_rule_hands_on_each_output():
    for copied in (
        "not own_number",
        "own_number",
        "(own_number)",
    ):
        copy = made("copy", copied)
        assert not shown(formula(f"copy or {FORMULA}"), [copy])
        assert not shown(formula(f"not copy or {FORMULA}"), [copy])
        # A second one is too many, also if nothing reads it.
        assert not shown(rules=[copy])
    # A copy of a rule here isn't the output itself.
    again = made("copy", NO_OWN)
    assert not shown(formula(f"copy or {WED} or {NO_SPOUSE}"), [again])


def test_a_rule_for_another_output_doesnt_matter():
    imports = [*ADDRESSES, f"{OTHER}#extra"]
    for text in ("extra", "not not extra", "extra # one\n or extra", "-own_number"):
        assert shown(rules=[made("more", text)], imports=imports)


@pytest.mark.parametrize("text", ["w or k", "w or k()", "not w or k", "not (w or k)"])
def test_a_rule_that_reads_other_names_hands_no_output_on(text):
    outputs = [f"{OTHER}#work", f"{OTHER}#pension"]
    rules = [
        made("works", text),
        made("retired", "pension"),
        made(BARRED, "works or retired", BAR),
    ]
    file = {"imports": outputs, "inputs": [{"name": "w"}, {"name": "k"}]}
    states = [(False, False), (True, False), (False, True)]
    cases = [
        {
            "period": "2021-01",
            "input": {},
            "output": {
                f"{MODULE}#{name}": ("not_holds", "holds")[value]
                for name, value in zip(("works", "retired", BARRED), (*two, any(two)))
            },
        }
        for two in states
    ]
    listed = [f"not {outputs[0]}" if "not" in text else outputs[0], outputs[1]]
    row = entry(decided_by=decided(listed, way="raises", result=BARRED))
    lack = decided_elsewhere.missing(row, LAW, file | {"rules": rules}, cases)
    assert lack.startswith(f"for `{listed[0]}`: one rule that hands it on")
    rules[0] = made("works", "not work" if "not" in text else "work")
    assert not decided_elsewhere.missing(row, LAW, file | {"rules": rules}, cases)


@pytest.mark.parametrize("later", ["pension", "retirement", "retirement # later", "w"])
@pytest.mark.parametrize("first", ["work", "not work"])
def test_a_rule_with_several_versions_hands_no_output_on(first, later):
    outputs = [f"{OTHER}#{name}" for name in ("work", "pension", "retirement")]
    now = {"effective_from": "2020-01-01", "effective_to": "2029-12-31"}
    then = {"effective_from": "2030-01-01", "formula": later}
    several = {"versions": [now | {"formula": first}, then]}
    joining = made(BARRED, "works or retired", BAR)
    right = [made("works", "work"), made("retired", "pension"), joining]
    states = [(False, False), (True, False), (False, True)]
    row = entry(decided_by=decided(outputs[:2], way="raises", result=BARRED))

    def lack(rules):
        file = {"imports": outputs, "inputs": [{"name": "w"}], "rules": rules}
        cases = [
            {
                "period": "2026-06",
                "input": {},
                "output": {
                    f"{MODULE}#{name}": ("not_holds", "holds")[value]
                    for name, value in zip(
                        ("works", "retired", BARRED), (*two, any(two))
                    )
                },
            }
            for two in states
        ]
        return decided_elsewhere.missing(row, LAW, file, cases)

    assert not lack(right)
    # As a second rule, in either order, also if nothing reads it.
    second = made("second", first) | several
    for rules in ([*right, second], [second, *right]):
        assert lack(rules).startswith(f"for `{outputs[0]}`: one rule that hands it on")
    turned = several | {"versions": several["versions"][::-1]}
    assert lack([*right, second | turned]).startswith(f"for `{outputs[0]}`")
    # As the one rule, and as the one that joins them.
    assert "`works` is a derived Judgment with one" in lack(
        [second | {"name": "works"}, *right[1:]]
    )
    twice = [
        now | {"formula": "works or retired"},
        then | {"formula": "works or retired"},
    ]
    found = lack([*right[:2], joining | {"versions": twice}])
    assert found.startswith(f"`{BARRED}` is a derived Judgment with one")


def test_two_rules_for_one_output_dont_count_with_their_own_pairs():
    names = (NO_OWN, "copy", NO_SPOUSE)
    file = {
        "imports": [OWN, SPOUSE],
        "rules": [
            made(NO_OWN, "not own_number"),
            made("copy", "not own_number"),
            made(NO_SPOUSE, "not spouse_number"),
            made(BARRED, " or ".join(names), BAR),
        ],
    }
    cases = []
    for true in (None, *names):
        stated = {n: n == true for n in names} | {BARRED: true is not None}
        output = {f"{MODULE}#{n}": ("not_holds", "holds")[v] for n, v in stated.items()}
        cases.append({"period": "2021-01", "input": {}, "output": output})
    row = entry(decided_by=decided(LISTED[:2], way="raises", result=BARRED))
    assert f"`{LISTED[0]}`: one rule" in decided_elsewhere.missing(
        row, LAW, file, cases
    )
    # Without the second rule, the other cases are enough.
    del file["rules"][1], cases[2]
    file["rules"][-1]["versions"][0]["formula"] = f"{NO_OWN} or {NO_SPOUSE}"
    for one in cases:
        del one["output"][f"{MODULE}#copy"]
    assert not decided_elsewhere.missing(row, LAW, file, cases)


@pytest.mark.parametrize("name", [NO_OWN, WED])
def test_a_rule_hands_an_output_on_as_the_entry_turns_it(name):
    word = RULES[name].split()[-1]
    other = [m.removeprefix("not ") if word in m else m for m in LISTED]
    if name == WED:
        other = [*LISTED[:2], f"not {MARRIED}"]
    turned, plain = f"not ({word})", f"({word})"
    right, wrong = (turned, plain) if name == NO_OWN else (plain, turned)
    assert shown(formula(right, name)) and not shown(formula(wrong, name))
    row = entry(decided_by=decided(other))
    assert shown(formula(wrong, name), row=row)
    assert not shown(formula(right, name), row=row)
    for text in (
        f"not not {word}",
        f"not (not {word})",
        f"not not not {word}",
        f"{word} # x",
        f"{word} and {word}",
        f"{word}\n",
        f"({word}",
        f"not\n{word}",
        f"not  {word}",
        f"{word} not",
    ):
        assert not shown(formula(text, name)) and not shown(
            formula(text, name), row=row
        )


def test_the_addresses_are_the_ones_of_the_entry():
    assert not shown(row=entry(decided_by=decided(LISTED[:2])))
    assert not shown(row=entry(decided_by=decided([*LISTED, f"{OTHER}#fourth"])))
    elsewhere = [OWN.replace("9998", "9997"), SPOUSE, MARRIED]
    listed = [LISTED[0].replace("9998", "9997"), *LISTED[1:]]
    assert not shown(imports=elsewhere)
    assert shown(imports=elsewhere, row=entry(decided_by=decided(listed)))
    # In another order it is the same list.
    assert shown(row=entry(decided_by=decided(LISTED[::-1])))


def test_a_name_that_could_come_from_elsewhere_counts_for_nothing():
    assert not shown(imports=[*ADDRESSES, "us:statutes/7/9997"])
    assert not shown(imports=[*ADDRESSES, "us:statutes/7/9997#own_number"])
    assert not shown(imports=[*ADDRESSES, f"us:statutes/7/9997#{WED}"])
    assert not shown(inputs=[{"name": "own_number"}])
    assert not shown(rules=[made(WED, "married")])


def test_exactly_one_rule_quotes_the_whole_condition():
    part = "unless the taxpayer has no number"
    assert shown(rules=[made("other", f"not {CREDIT}", part)])
    assert shown(rules=[made("limit", "50", BAR, kind="parameter")])
    # A rule that only hands an output on doesn't count.
    assert shown({WED: {"metadata": made(WED, "married", BAR)["metadata"]}})
    nobody = {BARRED: {"metadata": made(BARRED, "", part)["metadata"]}}
    assert not shown(nobody)
    for quote in (BAR, LAW, BAR.replace(" ", "\n")):
        assert not shown(rules=[made("other", f"not {CREDIT}", quote)])
        # A quote counts under each of its two names.
        other = made("other", f"not {CREDIT}")
        source = other["metadata"]["proof"]["atoms"][0]["source"]
        source["quote"] = quote
        assert not shown(rules=[other])
        del source["corpus_citation_path"]
        assert not shown(rules=[other])
    # A quote of the text above the unit can begin before the unit's own words.
    above = made("other", f"not {CREDIT}", f"(a) Credit. {LAW}")
    source = above["metadata"]["proof"]["atoms"][0]["source"]
    for path in ("us/statute/7/9999", "us/statute/7/9999/a"):
        source["corpus_citation_path"] = path
        assert not shown(rules=[above])
    source["corpus_citation_path"] = "us/statute/9/1"
    assert shown(rules=[above])
    source |= {"corpus_citation_path": "us/statute/7/9999", "excerpt": f"(a) {part}"}
    assert shown(rules=[above])
    # The rule for the condition quotes the unit itself.
    assert not shown({BARRED: {"metadata": made(BARRED, "", f"(a) {LAW}")["metadata"]}})
    # A rule that hands on what the entry doesn't list is one of the others.
    late = made("late_there", "late", BAR)
    assert not shown(rules=[late], imports=[*ADDRESSES, f"{OTHER}#late"])
    # The same words of another text are no quote of this one.
    elsewhere = made("other", f"not {CREDIT}", BAR)
    source = elsewhere["metadata"]["proof"]["atoms"][0]["source"]
    source["corpus_citation_path"] = "us/statute/9/1"
    assert shown(rules=[elsewhere])
    assert not shown({BARRED: {"metadata": elsewhere["metadata"]}})
    # The one that quotes it has to be the one that holds it.
    assert not shown(nobody, [made("other", f"not {CREDIT}", BAR)])
    assert not shown(nobody, [made("other", "100", BAR, dtype="Money")])


def test_the_quote_belongs_to_the_place_of_the_entry():
    twice = f"(1) For a parent:\n{BAR}\n(2) For a child:\n{BAR}"
    second = entry(law=twice, physical_start=twice.rindex(BAR))

    def quoted(quote):
        return {BARRED: {"metadata": made(BARRED, "", quote)["metadata"]}}

    # These words alone can stand for either place.
    assert not shown(quoted(BAR), law=twice, row=second)
    assert not shown(quoted(f"(1) For a parent: {BAR}"), law=twice, row=second)
    assert shown(quoted(f"(2) For a child: {BAR}"), law=twice, row=second)


def test_no_relation_sets_a_value_or_names_these_rules():
    def relation(kind, target):
        return [
            made("setter", "true", source_relation={"type": kind, "target": target})
        ]

    for target in (f"{MODULE}#{BARRED}", OWN, f"{MODULE}#another", "us:statutes/7/1#x"):
        assert not shown(rules=relation("sets", target))
    assert shown(rules=relation("cites", f"{MODULE}#another"))
    for name in (BARRED, WED, CREDIT):
        for module in (MODULE, OTHER):
            assert not shown(rules=relation("cites", f"{module}#{name}"))


@pytest.mark.parametrize(
    "more",
    [
        {"expected_refusal": "x"},
        {"tables": {}},
        {"tables": "x"},
        {"entity": "Family"},
        {"period": "2021"},
        {"period": None},
        {"period": "2019-01"},
        {"input": None},
        {"input": []},
        {"output": None},
        {"input": {f"{MODULE}#input.{BARRED}": True}},
        {"input": {f"{MODULE}#{BARRED}": "holds"}},
        {"input": {BARRED: True}},
        {"input": {f"{OTHER}#input.own_number": True}},
        {"input": {f"{OTHER}#own_number": "holds"}},
        {"input": {f"{OTHER}#active.input.{BARRED}": True}},
        {"input": {f"{OTHER}#insured.input.own_number": True}},
        {"input": {f"{OTHER}#active/{WED}": True}},
        {"input": {f"{OTHER}#relation.members": [{f"{OTHER}#a.input.{WED}": True}]}},
        {
            "period": {
                "period_kind": "month",
                "start": "2021-03-05",
                "end": "2021-03-01",
            }
        },
        {"period": {"period_kind": "week", "start": "2021-03-01", "end": "2021-03-05"}},
        {"input": {f"{OTHER}#relation.members": [{f"{MODULE}#input.{WED}": True}]}},
    ],
)
def test_a_case_that_the_runner_reads_otherwise_doesnt_count(more):
    assert not shown(more=lambda: more)
    # It spoils nothing beside the others.
    count = itertools.count()
    assert shown(cases=[*FOUR, FOUR[0]], more=lambda: more if next(count) == 4 else {})


@pytest.mark.parametrize("word", ["holds", "not_holds"])
@pytest.mark.parametrize("name", [BARRED, NO_OWN, WED, NO_SPOUSE])
@pytest.mark.parametrize(
    "value", [None, True, False, 1, 0, "HOLDS", "true", ["holds"], "not holds"]
)
def test_only_the_two_words_state_a_judgment(word, name, value):
    key = f"{MODULE}#{name}"

    def written(_number, output):
        return output | ({key: value} if output[key] == word else {})

    assert not shown(state=written)


def test_the_outputs_have_their_complete_address():
    def renamed(prefix):
        return lambda _number, output: {
            key.replace(f"{MODULE}#", prefix): value for key, value in output.items()
        }

    for prefix in ("#", "", "us:statutes/7/9997#", f"{MODULE}.yaml#"):
        assert not shown(state=renamed(prefix))
    assert not shown(state=lambda _n, output: output | {f"{OTHER}#married": "holds"})
    for name in (BARRED, NO_OWN, NO_SPOUSE, WED, CREDIT):
        left_out = {f"{MODULE}#{name}"}
        assert not shown(
            state=lambda _n, output, left_out=left_out: {
                key: value for key, value in output.items() if key not in left_out
            }
        )


def test_a_case_asserts_results_of_one_entity():
    household = [made("household_result", "true", entity="Household")]
    result = {f"{MODULE}#household_result": "holds"}
    assert shown(rules=household)
    assert not shown(rules=household, state=lambda _n, output: output | result)


def test_each_output_can_turn_the_answer():
    every = list(itertools.product((False, True), repeat=3))

    def stated(number, output):
        own, spouse, _married = every[number]
        words = ["not_holds", "holds"][:: -1 if own or spouse else 1]
        return output | dict(zip((f"{MODULE}#{BARRED}", f"{MODULE}#{CREDIT}"), words))

    # Being married is read here, but no case can show that it counts.
    text = f"{NO_OWN} or {NO_SPOUSE} or ({WED} and not {WED})"
    assert not shown(formula(text), cases=every, state=stated)
    assert shown(cases=every)


def test_a_pair_agrees_with_the_formula():
    def turned(number, output):
        key = f"{MODULE}#{BARRED}"
        other = {"holds": "not_holds", "not_holds": "holds"}[output[key]]
        return output | ({key: other} if number in (0, 1) else {})

    assert not shown(state=turned)


def test_a_state_regulation_has_its_own_module_path():
    path = "us:regulations/7-cfr/273/1/b"
    row = entry(
        citation_path="us/regulation/7/273/1/b", decided_by=decided(module=path)
    )
    changes = {}
    for name in RULES:
        rule = made(name, "", BAR if name == BARRED else "credit is allowed")
        rule["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] = row[
            "citation_path"
        ]
        changes[name] = {"metadata": rule["metadata"]}
    assert shown(changes, row=row, module=path)
    assert not shown(changes, row=row, module="us:regulations/7/273/1/b")


DEFINED = """qualifying applicant means a resident sponsor unless the applicant is suspended.
sponsor means a person who has—
a
a permit; and
b
insurance."""


def test_a_text_of_definitions_keeps_every_demand():
    # The second one stands in an item of its own, without the word "means".
    last = "The sponsor counts unless the insurance has lapsed."
    law = f"{DEFINED} {last}"
    for words in (DEFINED.split("\n")[0], last):
        held = {BARRED: {"metadata": made(BARRED, "", words)["metadata"]}}
        assert not shown(held, law=law, row=entry(words, law=law))
    # The same item in a text that defines nothing.
    law = f"a\nA permit is needed.\nb\nInsurance is needed. {last}"
    assert shown(held, law=law, row=entry(last, law=law))


@pytest.mark.parametrize(
    "before",
    [
        "",
        "Eligible worker means a person,",
        "(a) Eligible worker MEANS a person with a permit.",
        "(1) Worker means a person\n(A) who works, or\n(B) who is paid,",
        "(1) Worker means a person.\n(2) A credit is allowed,",
    ],
)
def test_a_term_in_the_sentence_changes_nothing_as_the_entry_names_the_result(before):
    words = "unless one of the two has no number or the taxpayer is married."
    law = f"{before} {words}".strip()
    held = {BARRED: {"metadata": made(BARRED, "", words)["metadata"]}}
    assert shown(held, law=law, row=entry(words, law=law))


def test_the_rows_of_a_list_are_no_result():
    def given(key, rows=({"name": "one", f"{OTHER}#input.wed": True},), name="members"):
        lists = [{"name": name, "kind": "data_relation"}] if name else []
        return shown(rules=lists, more=lambda: {"input": {key: [*rows]}})

    for address in (MODULE, OTHER):
        assert given(f"{address}#relation.members")
    # The file declares the list, and only this one key gives its rows.
    assert not given(f"{MODULE}#relation.members", name=None)
    assert not given(f"{MODULE}#relation.members", name="others")
    for key in (
        *(
            f"{MODULE}#input.members",
            f"{MODULE}#members",
            "members",
            "relation.members",
        ),
        *(f"{MODULE}#x.relation.members", f"{OTHER}#x#relation.members"),
        *(f"{MODULE}#relation.{BARRED}", f"{MODULE}#relation.own_number"),
    ):
        assert not given(key)
    # Every key in the rows is compared.
    for key in (f"{MODULE}#input.{BARRED}", f"{MODULE}#input.members", "own_number"):
        assert not given(f"{MODULE}#relation.members", [{key: True}])
    # The list of another file is no matter of this one.
    assert given(f"{OTHER}#relation.persons")
    # A list has no name of a rule or of an output that decides the condition.
    for taken in (BARRED, WED, "own_number", "married"):
        assert not given(f"{MODULE}#relation.{taken}", name=taken)


def test_twelve_outputs_are_joined():
    names = [f"output_{n}" for n in range(12)]
    addresses = [f"{OTHER}#{name}" for name in names]
    here = [made(f"{name}_here", name) for name in names]
    joined = made("any_of_them", " or ".join(f"{name}_here" for name in names), BAR)
    file = {"imports": addresses, "rules": [*here, joined]}

    def one(*true):
        stated = {f"{MODULE}#{name}_here": "not_holds" for name in names} | {
            f"{MODULE}#{names[n]}_here": "holds" for n in true
        }
        answer = {f"{MODULE}#any_of_them": "holds" if true else "not_holds"}
        return {"period": "2021-01", "input": {}, "output": stated | answer}

    cases = [one(), *(one(n) for n in range(12))]
    row = entry(decided_by=decided(addresses, way="raises", result="any_of_them"))
    assert not decided_elsewhere.missing(row, LAW, file, cases)
    assert "two cases" in decided_elsewhere.missing(row, LAW, file, cases[:-1])


def test_the_formula_is_worked_out_as_main_does():
    names = ("a", "b", "c")
    for text in (
        "a or b and c",
        "not a and b or c",
        "not (a or b) and c",
        "a and not b or not c",
    ):
        tree = ast.parse(text, mode="eval").body
        for values in itertools.product((False, True), repeat=3):
            given = dict(zip(names, values))
            assert decided_elsewhere._value(
                tree, given
            ) == sc._evaluate_rulespec_formula(text, environment=given)


def test_the_reviewer_of_a_module_reads_the_list_and_the_questions(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(entry())))
    shown_to_the_reviewer = rr.for_the_reviewer(CITATION, LAW)
    for words in (*LISTED, *asked(), decided()):
        assert json.dumps(words) in shown_to_the_reviewer


def test_the_entry_is_none_of_the_kinds_for_signs_and_numbers(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(entry())))
    readings = [row["reading"] for row in rr.matching(CITATION, LAW)]
    assert readings == ["decided_elsewhere"]
    assert rr.matching(CITATION, LAW, joined=True) == ()
    assert rr.matching(CITATION, LAW, numbers=True) == ()
    assert rr.number_discharges(CITATION, LAW) == ()


def test_the_numbers_of_the_text_are_read_as_without_the_entry(monkeypatch):
    law = "(4) the sum of—\n(i) collectibles gain, and\n(ii) 28-percent rate gain, plus"
    cite, start = "us/statute/26/1/h/4", law.index("28-percent")
    before = rr.numeric(rr.lookup(cite, law))
    assert before == ((start, start + len("28-percent rate gain")),)
    for text in (law, "28-percent rate gain"):
        own = decided(module="us:statutes/26/1/h/4")
        row = entry(text, own, law=law, citation_path=cite)
        monkeypatch.setattr(rr, "load", lambda row=row: rr.parse(json.dumps(row)))
        rows = rr.lookup(cite, law)
        assert rr.numeric(rows) == before and len(rows) == 2


def test_an_entry_leaves_the_formula_clauses_as_they_are(finding, monkeypatch):
    law = (
        f"{BAR}\n(2) The credit is 10 percent of the income unless the return is late."
    )
    seen, companion = [], sc._companion_test_issues

    def record(*args, **options):
        seen.append(options["formula_branches"])
        return companion(*args, **options)

    monkeypatch.setattr(sc, "_companion_test_issues", record)

    def clauses(*entries):
        issue = finding(entries=entries, law=law)
        assert (BAR in (issue or "")) == (not entries)
        return seen.pop()

    held = entry(law=law)
    assert clauses() and clauses(held) == clauses()
    # Another check answers for the formula clauses.
    monkeypatch.setattr(
        capital_gift_evidence.CapitalGiftEvidence,
        "partition",
        lambda _self, branches, kind: (() if kind == "formula" else branches, ()),
    )
    assert clauses() == clauses(held) == ()
