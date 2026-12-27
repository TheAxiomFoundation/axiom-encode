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
    "(1) A credit is allowed unless the taxpayer has no number or, if the taxpayer is"
    " married, the spouse has no number."
)
LAW = f"{BAR}\n(2) A fee is due only if the return is late."
OTHER = "us:statutes/7/9998"
OUTPUTS = {"own_number": "has_number", "spouse_number": "of_spouse", "married": "wed"}
OWN, SPOUSE, MARRIED = ADDRESSES = [f"{OTHER}#{name}" for name in OUTPUTS]
NO_OWN, NO_SPOUSE, WED = "own_missing", "spouse_missing", "married_here"
BARRED, CREDIT = "credit_is_barred", "credit_is_allowed"
LATE, FEE = "return_is_late", "fee_is_due"
FORMULA = f"{NO_OWN} or ({WED} and {NO_SPOUSE})"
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
    (True, True, False),
    (False, True, False),
    (False, True, True),
    (False,) * 2 + (True,),
]


def asked(addresses):
    """The questions that an entry holds for its reviewer."""
    return [
        *(
            f"Is {address} the right output for this condition?"
            for address in addresses
        ),
        "How are the addresses joined by the page's words (and, or, not): does each one"
        " alone decide where the text says so? Name one case for each address alone.",
        "Does anything else in these words decide the condition: an amount, a count, a day"
        " or another fact?",
        "Does the unit's own result depend on the result in which the pairs are shown?",
    ]


def entry(text=BAR, decided_by=ADDRESSES, law=LAW, **change):
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "decided_elsewhere",
        "decided_by": decided_by,
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "reviewer_must_verify": asked(decided_by),
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    } | change


def quoting(words, formula):
    return [("2020-01-01", formula, words)]


def case(answers, late=False, day="2021-01", bar=None, **results):
    own, spouse, wed = answers
    barred = (own or wed and spouse) if bar is None else bar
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
        f"exactly one rule for each of {'; '.join(ADDRESSES)} hands the output on",
        "One other derived rule quotes all of these words, in a passage that stands only once",
        "with one version and only the fields description, dtype, entity, kind, label,",
        "on one line, in lower case, with single blanks and without a comment",
        "no `source_relation` of the type `sets`",
        "as holds or not_holds",
        "doesn't end before it starts",
        "This entry changes nothing in a list of definitions, or if `means` stands in",
    ):
        assert words in issue
    assert "hands the output on" not in finding(entries=[])


@pytest.mark.parametrize("missing", range(4))
def test_each_output_needs_its_pair(finding, missing):
    assert BAR in finding(cases=[c for n, c in enumerate(CASES[:4]) if n != missing])


def test_facts_and_period_may_differ_in_a_pair(finding):
    days = ["2021-01", "2021-02", "2022-03", "2023-01"]
    cases = [case(answers, day=day) for answers, day in zip(FOUR, days)]
    assert BAR not in (finding(cases=[*cases, CASES[4]]) or "")


def test_an_entry_for_a_part_or_for_more_changes_nothing(finding):
    for text in ("unless the taxpayer has no number", LAW):
        issue = finding(entries=[entry(text)])
        assert BAR in issue and "hands the output on" not in issue


def test_the_text_is_the_one_that_the_finding_prints(finding):
    # It can start after the label and end inside the sentence.
    cut = (
        "unless the taxpayer has no number or, if married, the spouse has no number or "
    )
    law = f"(1) A credit is allowed {cut}unless the return is late."

    def asks(*texts):
        rows = [entry(text, law=law) for text in texts]
        return cut.strip() in (finding(entries=rows, law=law, whole=cut.strip()) or "")

    assert asks() and not asks(cut)
    assert asks(cut.strip()) and asks(f"(1) A credit is allowed {cut}") and asks(law)


def test_one_broken_line_makes_the_list_unreadable(finding):
    assert BAR in finding(entries=[entry(), entry("(2)", decided_by=[OWN])])


@pytest.mark.parametrize(
    "decided_by",
    [
        [],
        [OWN],
        [OWN, OWN],
        [OWN, OWN.replace("own", "OWN")],
        {OWN: [], SPOUSE: []},
        f"{OWN} {SPOUSE}",
        [OWN, None],
        [f"{OTHER}#output_{n}" for n in range(13)],
        *(
            [OWN, address]
            for address in (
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
    ],
)
def test_a_broken_list_of_addresses_is_refused(decided_by):
    questions = asked([decided_by] if isinstance(decided_by, str) else list(decided_by))
    with pytest.raises(ValueError):
        rr.parse(
            json.dumps(entry(decided_by=decided_by, reviewer_must_verify=questions))
        )


def test_other_addresses_are_read():
    good = [
        "us-co:regulations/99-ccr-1--edition-2026-10/4.207.3#wed",
        "us:regulations/99-cfr/1/b/iii#wed",
        "us-sd:policies/dss/snap-policy-procedure-manual--edition-2026-12/10620#wed",
        *(f"{OTHER}/a/38#output_{n}" for n in range(9)),
    ]
    assert len(good) == 12 and rr.parse(json.dumps(entry(decided_by=good)))


@pytest.mark.parametrize(
    "change",
    [
        {"citation_path": None},
        {"citation_path": 7},
        {"citation_path": "us"},
        {"operand_words": [["number"]]},
        {"decided_by": [OWN, SPOUSE], "reviewer_must_verify": asked([OWN, SPOUSE])[1:]},
        *(
            {"reviewer_must_verify": [q for q in asked(ADDRESSES) if q != one]}
            for one in asked(ADDRESSES)
        ),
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
    return decided_elsewhere.shown(row or entry(law=law), law, file, tests)


def formula(text, name=BARRED):
    return {name: {"versions": [{"effective_from": "2020-01-01", "formula": text}]}}


@pytest.mark.parametrize(
    "text",
    [
        FORMULA,
        f"({NO_OWN}) or {WED} and {NO_SPOUSE}",
        f"not (not {NO_OWN} and not ({NO_SPOUSE} and {WED}))",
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
        f"{NO_OWN} or ({NO_SPOUSE} and ({WED} or not {WED}))",
        # Something else than yes or no.
        f"({FORMULA}) and {LATE}",
        f"({FORMULA}) and own_number",
        f"({FORMULA}) == true",
        f"{NO_OWN} == {NO_SPOUSE} or {WED}",
        f"if {NO_OWN}: true else: {WED} and {NO_SPOUSE}",
        f"count_where(members, {NO_OWN}) > 0 or ({WED} and {NO_SPOUSE})",
        f"len(members) > 0 and ({FORMULA})",
        f"({FORMULA}) or price > 100",
        f"{NO_OWN} or ({WED} and {NO_SPOUSE}) or {CREDIT}",
        f"holds({NO_OWN}) or ({WED} and {NO_SPOUSE})",
        f'"""x""" {FORMULA}',
        f"{NO_OWN} or ({WED} and",
        # Plain words that join these rules in another way.
        f"{NO_OWN} if {WED} else {NO_SPOUSE}",
        f"{NO_OWN} or {WED} is {NO_SPOUSE}",
        f"{FORMULA} or 1",
        # RuleSpec could read each of these otherwise than Python does.
        f"{FORMULA}  # in both",
        f"{NO_OWN} # one\r or ({WED} and {NO_SPOUSE})",
        f"{NO_OWN}\nor ({WED} and {NO_SPOUSE})",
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
    row = entry(decided_by=[OWN, SPOUSE])
    # "not (barred or copy_barred)" only turns one output round.
    for copied in (
        "not own_number",
        "own_number",
        "not not own_number",
        "(own_number)",
    ):
        copy = made("copy", copied)
        assert not shown(formula(f"not ({NO_OWN} or copy)"), [copy], row=row)
        assert not shown(
            formula(f"{NO_OWN} or copy or ({WED} and {NO_SPOUSE})"), [copy]
        )
        # A second one is too many, also if nothing reads it.
        assert not shown(rules=[copy])
    # A copy of a rule here isn't the output itself.
    again = made("copy", NO_OWN)
    assert not shown(formula(f"copy or ({WED} and {NO_SPOUSE})"), [again])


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
    row = entry(decided_by=[OWN, SPOUSE])
    assert not decided_elsewhere.shown(row, LAW, file, cases)
    # Without the second rule, the other cases are enough.
    del file["rules"][1], cases[2]
    file["rules"][-1]["versions"][0]["formula"] = f"{NO_OWN} or {NO_SPOUSE}"
    for one in cases:
        del one["output"][f"{MODULE}#copy"]
    assert decided_elsewhere.shown(row, LAW, file, cases)


@pytest.mark.parametrize("name", [NO_OWN, WED])
def test_a_rule_hands_an_output_on_with_one_not_at_most(name):
    word = RULES[name].split()[-1]
    assert shown(formula(f"not ({word})", name)) and shown(formula(f"({word})", name))
    for text in (
        f"not not {word}",
        f"not (not {word})",
        f"{word} # x",
        f"{word} and {word}",
    ):
        assert not shown(formula(text, name))


def test_the_addresses_are_the_ones_of_the_entry():
    assert not shown(row=entry(decided_by=[OWN, SPOUSE]))
    assert not shown(row=entry(decided_by=[*ADDRESSES, f"{OTHER}#fourth"]))
    elsewhere = [OWN.replace("9998", "9997"), SPOUSE, MARRIED]
    assert not shown(imports=elsewhere) and shown(
        imports=elsewhere, row=entry(decided_by=elsewhere)
    )


def test_a_name_that_could_come_from_elsewhere_counts_for_nothing():
    assert not shown(imports=[*ADDRESSES, "us:statutes/7/9997"])
    assert not shown(imports=[*ADDRESSES, "us:statutes/7/9997#own_number"])
    assert not shown(imports=[*ADDRESSES, f"us:statutes/7/9997#{WED}"])
    assert not shown(inputs=[{"name": "own_number"}])
    assert not shown(rules=[made(WED, "married")])


def test_exactly_one_rule_quotes_the_whole_condition():
    part = "unless the taxpayer has no number"
    assert shown(rules=[made("other", f"not {BARRED}", part)])
    assert shown(rules=[made("limit", "50", BAR, kind="parameter")])
    # A rule that only hands an output on doesn't count.
    assert shown({WED: {"metadata": made(WED, "married", BAR)["metadata"]}})
    nobody = {BARRED: {"metadata": made(BARRED, "", part)["metadata"]}}
    assert not shown(nobody)
    for quote in (BAR, LAW, BAR.replace(" ", "\n")):
        assert not shown(rules=[made("other", f"not {BARRED}", quote)])
        # A quote counts under each of its two names.
        other = made("other", f"not {BARRED}")
        source = other["metadata"]["proof"]["atoms"][0]["source"]
        source["quote"] = quote
        assert not shown(rules=[other])
        del source["corpus_citation_path"]
        assert not shown(rules=[other])
    # A quote of the text above the unit can begin before the unit's own words.
    above = made("other", f"not {BARRED}", f"(a) Credit. {LAW}")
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
    elsewhere = made("other", f"not {BARRED}", BAR)
    source = elsewhere["metadata"]["proof"]["atoms"][0]["source"]
    source["corpus_citation_path"] = "us/statute/9/1"
    assert shown(rules=[elsewhere])
    assert not shown({BARRED: {"metadata": elsewhere["metadata"]}})
    # The one that quotes it has to be the one that holds it.
    assert not shown(nobody, [made("other", f"not {BARRED}", BAR)])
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
    for name in (BARRED, WED):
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
    for name in (BARRED, NO_OWN, NO_SPOUSE, WED):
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
        return output | {
            f"{MODULE}#{BARRED}": "holds" if own or spouse else "not_holds"
        }

    # Being married is read here, but no case can show that it counts.
    text = f"{NO_OWN} or ({NO_SPOUSE} and ({WED} or not {WED}))"
    assert not shown(formula(text), cases=every, state=stated)
    assert shown(cases=every)


def test_a_pair_agrees_with_the_formula():
    def turned(number, output):
        key = f"{MODULE}#{BARRED}"
        other = {"holds": "not_holds", "not_holds": "holds"}[output[key]]
        return output | ({key: other} if number in (0, 1) else {})

    assert not shown(state=turned)


def test_a_state_regulation_has_its_own_module_path():
    row = entry(citation_path="us/regulation/7/273/1/b")
    changes = {}
    for name in RULES:
        rule = made(name, "", BAR if name == BARRED else "credit is allowed")
        rule["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] = row[
            "citation_path"
        ]
        changes[name] = {"metadata": rule["metadata"]}
    assert shown(changes, row=row, module="us:regulations/7-cfr/273/1/b")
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
    ("before", "after", "kept"),
    [
        # In the words, or before them in their sentence or item.
        ("", "", False),
        ("Eligible worker means a person,", "", True),
        ("Eligible worker\nmeans a person,", "", True),
        ("The terms here mean this:", "", True),
        ("(a) Eligible worker MEANS a person with a permit.", "", True),
        ("(a) Eligible worker means a person. A permit is needed", "", True),
        ("Eligible worker means a member of a U.S. Force", "", True),
        ("(1) Worker means a person\n(A) who works, or\n(B) who is paid,", "", True),
        (
            "(1) Worker means one of a U.S. Force\n(A) who works, or\n(B) paid,",
            "",
            True,
        ),
        ("(1) Worker means one under No. 5\n(A) who works, or\n(B) paid,", "", True),
        ("a\nWorker means a person.\nb\nEmployer means a firm,", "", True),
        # In another item, or after them.
        ("(1) Worker means a person.\n(2) A credit is allowed,", "", False),
        ("(1) A credit is allowed,", "\n(2) Worker means a person.", False),
        ("(1) Worker means a person.\n(A) A credit is allowed,", "", False),
    ],
)
def test_words_that_define_a_term_keep_their_demand(before, after, kept):
    words = (
        "unless the taxpayer has no number or, if married, the spouse has no number."
    )
    law = f"{before} {words}{after}".strip()
    held = {BARRED: {"metadata": made(BARRED, "", words)["metadata"]}}
    assert shown(held, law=law, row=entry(words, law=law)) == (not kept)


def test_a_word_for_a_definition_in_the_condition_itself():
    words = "Eligible worker means a person only if the person is active and insured."
    held = {BARRED: {"metadata": made(BARRED, "", words)["metadata"]}}
    law = f"{words}\nqualified employer means a firm unless its license has expired."
    for text in (law, f"a\n{words}\nb\n{law}", words):
        assert not shown(held, law=text, row=entry(words, law=text))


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
    row = entry(decided_by=addresses)
    assert decided_elsewhere.shown(row, LAW, file, cases)
    assert not decided_elsewhere.shown(row, LAW, file, cases[:-1])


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


def test_the_reviewer_of_a_module_reads_the_addresses_and_the_questions(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(entry())))
    shown_to_the_reviewer = rr.for_the_reviewer(CITATION, LAW)
    for words in (*ADDRESSES, *asked(ADDRESSES)):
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
        row = entry(text, law=law, citation_path=cite)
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
