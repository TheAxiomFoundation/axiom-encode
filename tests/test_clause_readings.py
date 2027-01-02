"""Reviewed readings of whole source clauses."""

import hashlib
import itertools
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import clause_readings as cr
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

STUDENT = "nz/statute/act/public/2011/0062/section/"
SOCIAL = "nz/statute/act/public/2018/0032/"
TAX = "nz/statute/act/public/2007/0097/section/"
RELATIONSHIPS = "nz/statute/act/public/1976/0166/section/"
S191 = STUDENT + "191"
BARE = {
    "s71": SOCIAL + "section/71",
    "s72": SOCIAL + "section/72",
    "s74": SOCIAL + "section/74",
    "s220": SOCIAL + "section/220",
    "schedule1_part8_clause93": SOCIAL + "schedule/1/part/8/clause/93",
    "schedule4-part8-lms118454": SOCIAL + "schedule/4/part/8/clause/lms118454",
    "amendment_2026_0054_s15_clause6a": "nz/statute/act/public/2026/0054/section/15",
    "gst_s8": "nz/statute/act/public/1985/0141/section/8",
    "income_tax_sdg18": TAX + "dg-18",
    "income_tax_seb19": TAX + "eb-19",
    **{
        "property_relationships_s" + s: RELATIONSHIPS + s
        for s in ("16", "1g", "20b", "21d", "45")
    },
}


def analyze(cite, text, content, cases=(), marks=None):
    return sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=cite,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(marks, body=text, citation_path=cite)
        if marks
        else None,
    )


def branches(cite, text):
    structure = sc.recognize_source_structure(text, corpus_citation_path=cite)
    return sc._source_formula_branches(
        text,
        corpus_citation_path=cite,
        branches=structure,
        active_branches=structure,
        deferred_paths=set(),
    )


def module_191(target):
    if not target:
        return MODULE_191
    return MODULE_191.replace(
        "  interpretations:",
        f"""  deferred_outputs:
    - output: nz:statutes/act/public/2011/0062/section/191/3#section_191_overseas_based_borrower_repayment_obligation
      reason: {S191}(3) cannot be encoded until {target} is encoded.
  interpretations:""",
    )


def snapshot(cite, text, marks, content, cases):
    formulas = branches(cite, text.strip())
    findings = analyze(cite, text, content, cases, marks).issues
    return (
        hashlib.sha256(repr(formulas).encode()).hexdigest(),
        hashlib.sha256(
            json.dumps(
                [(getattr(issue, "check", None), str(issue)) for issue in findings]
            ).encode()
        ).hexdigest(),
    )


def sample(name):
    if name in BARE:
        cite = BARE[name]
        text = (
            Path(__file__).parent / "fixtures" / "nz_bare_labels" / (name + ".txt")
        ).read_text()
        marks = None
    else:
        cite = name
        text, marks = LAWS[name]
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=cite)),
            rules=[
                dict(
                    name="amount",
                    kind="parameter",
                    dtype="Count",
                    versions=[dict(effective_from="2020-01-01", formula="42")],
                )
            ],
        )
    )
    return snapshot(cite, text, marks, content, [])


SNAPSHOTS = {
    "nz/statute/act/public/2011/0062/section/191": (
        "5a9cce89d7608cc7f4dad70c081dbcc093d51da335516d7a036507c44ece4180",
        "100c05701a11b2f3a4d1e2188dea7cf1a4db755ed1abc649edbf421cea9f1812",
    ),
    "nz/statute/act/public/2007/0097/section/mb-11": (
        "59275e67ca66fba786e17ea8efeb2139a77281994d7e8eb79e8675863385f6f5",
        "ce94fde1a507e2e8903ec56bac6af839eb7f2cf9d51cd25a7cd1b96601970057",
    ),
    "nz/statute/act/public/2007/0097/section/mc-1": (
        "9b2daa8ec057e22291c44dd4b9ecf867bf1e5c58ea5e736b1d9044ff50151cca",
        "c4a03f16f2780a428f6cfa9c726c16212247cfd8dcc4f45ec17a6ce3d61eea0f",
    ),
    "nz/statute/act/public/2007/0097/section/mk-4": (
        "b32bedffd5753801f6c85c01d48718261f709331fc8e08fddfe414f689d35bac",
        "0ea86599b2475d317f8461c78c332f1a09067fd5e5fc4794451c93406a001adf",
    ),
    "nz/statute/act/public/2007/0097/section/md-2": (
        "4682424c3e53ea49fec8f0c1935fb7f5988d40333432c1ef1dfe68583f80e48e",
        "2517907fc5c1095d10935f6278fa53d39a53877942093428c2ebacf749125d47",
    ),
    "nz/statute/act/public/2011/0062/section/77": (
        "7a9c7938078f1e2efaa4049f72c5ce0f7c02c1930342e2dcfb469c19e0484b7c",
        "2d28723b242e3e2895fee0557ce90f9dcac1f9e30e8877938469b36fd10a3282",
    ),
    "nz/statute/act/public/2011/0062/section/78": (
        "fa5dbc4571313e1d7942f2e2027b0967cdb49be20e6125c729ad8dc43ca82fec",
        "b99303ee49241eda019dba9d1b3fc1a5f6e2f5c2a33875a71a5fc6c8f75cc49a",
    ),
    "nz/statute/act/public/2018/0032/section/310u": (
        "f781f9f31c6fce5429f904678ce200a81ddc74a1a2f8a6cb9f106b3e13791e1e",
        "35c7eafdaba91201e75b40cb8f5d9f706bb41f7afe08348edc36556a186b75ac",
    ),
    "nz/statute/act/public/2018/0032/section/350": (
        "6eb9b54fca9bdbd30c23fd4b2b4797fe60eb38c7ff98256ec70f8c9dc7a2643e",
        "130c78bab0238f7041728b578c44267418c8142e618eaf86a5229129d54efafa",
    ),
    "s71": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "eb5037d2551960b82134fcd133bd86bb898fb7514c6f6f4716f770ad17ec49c7",
    ),
    "s72": (
        "2849e2e1b175f1a2bce65a193fd51e62102a54c218db2aa6ee355099866b3f1d",
        "b0f38fd74d5195546c126a9fcca1cc9da290cf884fcad2d725277dea7980325e",
    ),
    "s74": (
        "c058d7fc8008f4ec137f34ba699821e759073def350531374dd549caf0ef81cc",
        "c51958c2ce2c41efba38db1de53905e949d444e4d61c667e4e81bdf1774653be",
    ),
    "s220": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "4074b1a257d7f3bea0f14d8118bc88f3ee67f52b3ee00f4572455944047baf35",
    ),
    "schedule1_part8_clause93": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "24408221a99802ce60ea25257344b75c3cab575940b9499a5d23895ee73b12af",
    ),
    "schedule4-part8-lms118454": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "6242994ee72a027e4de37f19c152829bc4293a1be2f1d92f713e2dbe725ec1c9",
    ),
    "amendment_2026_0054_s15_clause6a": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "4ea5b35ef19acbad70dea14cc2b730fe9541af34750f928c99284808220a7c92",
    ),
    "gst_s8": (
        "b548466825e9d08468295555e0f666ebc5065aa07c53baadcd825012d3f80ad8",
        "c5ee8aba2fa9c4c17915a5d5197debc300e48d02bd9fa21db090e97bf8b487db",
    ),
    "income_tax_sdg18": (
        "8335a045d9beb2f0f1eaa71c2b99401ba117efcbfb3f93db4d3b7430418d0d28",
        "6dec490deee468e57b5af18fc06494f9578fe59e351e267444c46f4c80fdbe31",
    ),
    "income_tax_seb19": (
        "b0e7bb20ce795c6bcaf57ff943e4b1ea2e0de5118e70df5e46cad4784961b006",
        "f2123647289324f5596b2fe64a9169b2b2d2f9339e250017358782f8ac23ef0c",
    ),
    "property_relationships_s16": (
        "55368f51480e7b59fe325e7891d8eafb0ebbb9fa64953ab656aae77fb9be0968",
        "0d14b34d5b040b58c718ffa04ad3fc8b796536c5d0e57ee57ff7fd4f8aaf0c86",
    ),
    "property_relationships_s1g": (
        "c69ae5a4d9d9a669c1dca2f860aebb25847d15b1723b7222f26efc24f06d48bb",
        "ab2a9b9e589fbc011843cf80609ebc2238995aa3b89ef135f6f8c0a3a2b45d52",
    ),
    "property_relationships_s20b": (
        "e8e98acae49d43e0064c30d228b97a609908bc5ce2a6bdaa3a3480a31121c0dd",
        "ee30bec2f2a58bcfc4810fab88864ac0e9bdab627c69f3f9d1c29981de618576",
    ),
    "property_relationships_s21d": (
        "c8ec6bde8dcdc8599b65cb32c89f33fc79d8112b83a61c169e256f19779c6781",
        "60c2565ace539be8f58e0b1a4e513087b5cec90848291b96e4d55e69ad725f11",
    ),
    "property_relationships_s45": (
        "2e38e77b22c314a449e91fafed92a43826ac6aa403ae6a8acb6cf58239fbaf5d",
        "ba55e69d6ece0c7fa9990d53abee1a97fe9c60e2faae7bb90e56ac17dde81f60",
    ),
    "a": (
        "5a9cce89d7608cc7f4dad70c081dbcc093d51da335516d7a036507c44ece4180",
        "5265270cbd11588fb54cbc2ba65043c7c7a54474b6f0e8795239f94887324d63",
    ),
    "b": (
        "5a9cce89d7608cc7f4dad70c081dbcc093d51da335516d7a036507c44ece4180",
        "d4806c1d4fe6297d3f2c4b7a390721fdf78b6bac8d5bb37d35ba1dec60394b4a",
    ),
    "c": (
        "5a9cce89d7608cc7f4dad70c081dbcc093d51da335516d7a036507c44ece4180",
        "d4806c1d4fe6297d3f2c4b7a390721fdf78b6bac8d5bb37d35ba1dec60394b4a",
    ),
}
TARGETS = {"a": None, "b": "section 111(2) of this Act", "c": "section 52 of this Act"}


@pytest.mark.parametrize("key", SNAPSHOTS)
def test_formula_branches_and_findings_without_entry(monkeypatch, key):
    install(monkeypatch)
    if key in TARGETS:
        text, marks = LAWS[S191]
        got = snapshot(
            S191, text, marks, module_191(TARGETS[key]), yaml.safe_load(CASES_191)
        )
    else:
        got = sample(key)
    assert got == SNAPSHOTS[key]


CITE = "us/statute/99/777"
S77 = STUDENT + "77"
S310 = SOCIAL + "section/310u"
POINTER = "3\nSection 111(2) applies to overseas-based borrowers."
REFERRAL = "The amount is calculated using the formula in section MD 3."


def part(at=0, *, targets=(), operations=(), numbers=(), signs=()):
    return dict(
        at=at,
        states="a_computation" if operations else "no_computation",
        not_operands=[{"at": a, "print": s, "because": b} for a, s, b in numbers],
        not_operations=[{"at": a, "print": s} for a, s in signs],
        operations=[{"at": a, "print": s, "kind": k} for a, s, k in operations],
        points_to=list(targets),
    )


def entry(text, *parts, clause=None, cite=CITE, extra=()):
    phrase = clause or text
    row = dict(
        citation_path=cite,
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        reading="clause_reading",
        parts=list(parts) or [part()],
        reason="Read the words of this clause.",
        not_examined=["Application"],
        author="A",
        reviewer="B",
        reviewed_at="2026-01-01",
        review_evidence="docs/reviewed-readings.md",
    )
    return dict(row, reviewer_must_verify=[*cr.questions(row), *extra])


def install(monkeypatch, *rows):
    parsed = rr.parse("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(rr, "load", lambda: parsed)


def rule(name, formula, *excerpts, cite=CITE):
    atoms = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=e.strip()),
        )
        for e in excerpts
    ]
    return dict(
        name=name,
        kind="derived",
        entity="Person",
        dtype="Money",
        unit="USD",
        period="Year",
        source=cite,
        metadata=dict(proof=dict(atoms=atoms)),
        versions=[dict(effective_from="2020-01-01", formula=formula)],
    )


def findings(text, rules, inputs, outputs, cite=CITE, marks=None):
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=cite)),
            rules=rules,
        ),
        allow_unicode=True,
    )
    prefix = sc._rulespec_target_base(cite) + "#"
    case = dict(
        name="example",
        period="2026",
        input={prefix + "input." + key: value for key, value in inputs.items()},
        output={prefix + key: value for key, value in outputs.items()},
    )
    return sc.partition_by_enforcement(
        analyze(cite, text, content, [case], marks).issues
    )[0]


def check(text, formula, expected, *, cite=CITE, excerpt=None, helpers=(), inputs=None):
    return findings(
        text,
        [*helpers, rule("amount", formula, excerpt or text, cite=cite)],
        inputs or dict(b=4, c=10, d=6),
        dict(amount=expected),
        cite,
    )


def formula_issues(issues):
    return [issue for issue in issues if "formula" in issue.check]


@pytest.mark.parametrize(
    "key,target",
    [
        *TARGETS.items(),
        ("path", STUDENT + "111"),
        ("section", "section 111 of this Act"),
    ],
)
def test_section_191_deferral(monkeypatch, key, target):
    text, marks = LAWS[S191]
    install(
        monkeypatch,
        entry(text, part(targets=[STUDENT + "111"]), clause=POINTER, cite=S191),
    )
    result = analyze(S191, text, module_191(target), yaml.safe_load(CASES_191), marks)
    blocking, _ = sc.partition_by_enforcement(result.issues)
    if key == "a":
        assert [i.check for i in blocking] == [sc.CHECK_STRUCTURE_BRANCH_UNENCODED.id]
    elif key == "c":
        assert [i.check for i in blocking] == [
            "complete-source-unit:deferral/reason-imprecise"
        ]
    else:
        assert blocking == []


def repayment():
    text = LAWS[S77][0]
    clause = text[210:596]
    return entry(
        text,
        part(
            numbers=[(0, "2", "label")],
            signs=[(i, "-") for i, c in enumerate(clause) if c == "-"],
            operations=[
                (clause.index("×"), "×", "multiply"),
                (clause.index("−"), "−", "subtract"),
            ],
        ),
        clause=clause,
        cite=S77,
    )


def test_end_of_year_shape(monkeypatch):
    row = repayment()
    text = LAWS[S77][0]
    install(monkeypatch, row)
    assert not formula_issues(
        check(text, "b * (c - d)", 16, cite=S77, excerpt=row["text"])
    )
    assert formula_issues(check(text, "b * c - d", 34, cite=S77, excerpt=row["text"]))


def test_reduction(monkeypatch):
    text = LAWS[S310][0]
    clause = text[329:650]
    install(
        monkeypatch,
        entry(
            text,
            part(
                numbers=[(clause.index("2"), "2", "label")],
                operations=[
                    (m.start(), "reduced", "subtract")
                    for m in re.finditer("reduced", clause)
                ],
            ),
            clause=clause,
            cite=S310,
        ),
    )
    assert not formula_issues(check(text, "c - d", 4, cite=S310, excerpt=clause))
    assert formula_issues(check(text, "c + d", 16, cite=S310, excerpt=clause))


def test_referral(monkeypatch):
    text = REFERRAL + " The fee is calculated by multiplying the rate by 7."
    first, second = branches(CITE, text)
    install(monkeypatch, entry(text, clause=REFERRAL))
    assert branches(CITE, text) == (second,)
    assert first.text == REFERRAL


def test_calculation_on_referral(monkeypatch):
    install(monkeypatch, entry(REFERRAL))
    issues = check(REFERRAL, "b + c", 14)
    assert any("quote confined" in issue for issue in issues), issues


def reduced(text, word="reduced", *, numbers=(), signs=(), at=0, kind="subtract"):
    return part(
        at,
        operations=[(text.index(word, at), word, kind)],
        numbers=numbers,
        signs=signs,
    )


def test_referral_masks_unit_computation(monkeypatch):
    install(monkeypatch, entry(REFERRAL))
    assert not branches(CITE, REFERRAL)
    assert not formula_issues(check(REFERRAL, "b", 4))
    assert not formula_issues(findings(REFERRAL, [], {}, {}))


def test_referral_is_for_one_cut_and_one_text(monkeypatch):
    text = REFERRAL + " This section applies."
    row = entry(text, clause=REFERRAL)
    install(monkeypatch, row)
    assert not branches(CITE, text)
    assert branches(CITE, text[:-1] + "!")
    assert branches(CITE + "b", text)
    assert branches(CITE, text.replace("amount", "credit"))
    install(monkeypatch, entry(text, clause=REFERRAL[4:]))
    assert branches(CITE, text)


def test_a_rule_that_totals_items_can_quote_the_referral_too(monkeypatch):
    other = "The other item is the weekly rate."
    text = REFERRAL + " " + other
    install(monkeypatch, entry(text, clause=REFERRAL))
    assert not formula_issues(
        findings(
            text,
            [rule("amount", "b + c", REFERRAL, other)],
            {"b": 4, "c": 10},
            {"amount": 14},
        )
    )


def test_no_obligation_for_prose(monkeypatch):
    text = "A statement about the period."
    install(monkeypatch, entry(text, reduced(text, "period")))
    assert branches(CITE, text) == ()


def test_mixed_parts(monkeypatch):
    first = "The amount is calculated using the formula in section MD 3\n"
    second = "The fee is calculated by multiplying the base by 7."
    text = first + second
    row = entry(
        text, part(), reduced(text, "multiplying", at=len(first), kind="multiply")
    )
    install(monkeypatch, row)
    [found] = branches(CITE, text)
    assert (found.start, found.end, found.text) == (len(first), len(text), second)
    assert found.clause_part == row["parts"][1]
    assert found == replace(found, clause_part=None)
    assert not formula_issues(check(text, "c * 7", 70, excerpt=second))
    assert formula_issues(check(text, "c + 7", 17, excerpt=second))


def test_two_rules_for_two_parts(monkeypatch):
    prefix = "The request is in writing. "
    first = "The amount is calculated by multiplying the base by 7\n"
    second = "The fee is calculated by dividing the base by 5."
    clause = first + second
    text = prefix + clause
    row = entry(
        text,
        reduced(clause, "multiplying", kind="multiply"),
        reduced(clause, "dividing", at=len(first), kind="divide"),
        clause=clause,
    )
    install(monkeypatch, row)
    left, right = branches(CITE, text)
    assert left.start == len(prefix) and left.end == right.start == text.index(second)
    assert right.end == len(text) and right.text == second
    result = findings(
        text,
        [rule("amount", "c * 7", first), rule("fee", "c / 5", second)],
        {"c": 10},
        {"amount": 70, "fee": 2},
    )
    assert not formula_issues(result), result
    assert formula_issues(check(text, "c * 7", 70, excerpt=first))


def test_inherited_calculations(monkeypatch):
    cue = "The payment must be calculated as:—"
    first = "the income multiplied by 2;"
    second = "the income multiplied by 3."
    text = f"1\n{cue}\na\n{first} or\nb\n{second}\n2\nThe notice is given."
    cite = SOCIAL + "section/71"
    expected = branches(cite, text)
    assert any(b.computation_chapeaux for b in expected)
    install(
        monkeypatch, *(entry(text, clause=q, cite=cite) for q in (cue, first, second))
    )
    assert branches(cite, text) == expected
    assert all(b.clause_part is None for b in branches(cite, text))


def test_by_review_question(monkeypatch):
    text = "The fee is calculated as the lesser of the credit and the benefit."
    question = 'Does the rule take the "lesser of" the two amounts?'
    row = entry(text, reduced(text, "lesser of", kind="by_review"), extra=[question])
    install(monkeypatch, row)
    prompt = rr.for_the_reviewer(CITE, text)
    assert json.dumps(question) in prompt
    assert '"parts"' in prompt
    assert not rr.lookup(CITE, text) and not rr.numeric([row])
    assert not rr.matching(CITE, text, joined=True)
    assert not rr.matching(CITE, text, numbers=True)
    assert rr.needs_pair(
        sc.SourceStructureBranch((), "test", "", text, 0, len(text)), text, [row]
    )


AMOUNT = "Category 27.0 benefit is calculated as the payment reduced by costs."
LABEL = [(9, "27.0", "name")]


def test_masked_label(monkeypatch):
    text = AMOUNT.replace("benefit", "benefit on plan 39")
    numbers = [*LABEL, (text.index("39"), "39", "reference")]
    install(monkeypatch, entry(text, reduced(text, numbers=numbers)))
    assert not formula_issues(check(text, "c - d", 4))
    assert formula_issues(check(text, "c - d - 27", -23))
    assert formula_issues(check(text, "c - d - 39", -35))


@pytest.mark.parametrize("how", ["condition", "period", "precision"])
def test_condition_number_in_file(monkeypatch, how):
    install(monkeypatch, entry(AMOUNT, reduced(AMOUNT, numbers=[(9, "27.0", how)])))
    assert formula_issues(check(AMOUNT, "c - d", 4))
    assert not formula_issues(check(AMOUNT, "c - d", 4, helpers=[rule("limit", "27")]))


def test_condition_needs_a_formula_or_table_value(monkeypatch):
    install(
        monkeypatch, entry(AMOUNT, reduced(AMOUNT, numbers=[(9, "27.0", "condition")]))
    )
    version = dict(effective_from="2020-01-01", values={27: 40})
    table = dict(
        name="limits",
        kind="parameter",
        dtype="Count",
        indexed_by="band",
        versions=[version],
    )
    assert formula_issues(check(AMOUNT, "c - d", 4, helpers=[table]))
    version["values"] = {40: 27}
    assert not formula_issues(check(AMOUNT, "c - d", 4, helpers=[table]))


def test_unlisted_number(monkeypatch):
    text = AMOUNT.replace("costs", "$44")
    install(monkeypatch, entry(text, reduced(text, numbers=LABEL)))
    assert not formula_issues(check(text, "c - 44", -34))
    assert formula_issues(check(text, "c - d", 4))


@pytest.mark.parametrize("word", ["increased by", "plus", "adding"])
def test_unlisted_operation(monkeypatch, word):
    text = AMOUNT[:-1] + " " + word + " the rate."
    install(monkeypatch, entry(text, reduced(text, numbers=LABEL)))
    assert formula_issues(check(text, "c - d", 4))


def test_printed_reading_first(monkeypatch):
    install(monkeypatch, entry(AMOUNT, reduced(AMOUNT, numbers=LABEL)))
    [branch] = branches(CITE, AMOUNT)
    branch = replace(branch, clause_rules={"amount"})
    readings = list(
        sc._formula_clause_readings(
            branch, rule_name="amount", formula="c - d", environment={}
        )
    )
    assert readings[0] == (branch, None)
    assert readings[-1][0].text == AMOUNT.replace("27.0", "    ")
    assert readings[-1][1] == {"subtract"}


def test_reviewed_divisor(monkeypatch):
    text = "Category 27.0 benefit is calculated by dividing the amount by 12."
    install(
        monkeypatch,
        entry(text, reduced(text, "dividing", kind="divide", numbers=LABEL)),
    )
    assert not formula_issues(check(text, "d / 12", 0.5))
    assert formula_issues(check(text, "12 / d", 2))


def valid_form():
    text = "(27) The end-of-year amount is the lesser of the payment reduced by costs and the limit."
    return entry(
        text,
        part(
            numbers=[(1, "27", "label")],
            signs=[(text.index("-"), "-")],
            operations=[
                (text.index("lesser"), "lesser of", "by_review"),
                (text.index("reduced"), "reduced", "subtract"),
            ],
        ),
        extra=['Does "lesser of" select the lower amount?'],
    )


@pytest.mark.parametrize(
    "change",
    [
        {"operand_words": [["some", "name"]]},
        {"parts": []},
        {"parts": None},
        {"parts": [None]},
        {"physical_start": True},
        {"physical_start": -1},
        {"reviewer_must_verify": []},
        {"reviewer_must_verify": ["Wrong question?"]},
        {"text": " Words."},
        {"text": "Two clauses. Another one.", "parts": [part()]},
    ],
)
def test_invalid_entry(change):
    row = entry("Words.") | change
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


@pytest.mark.parametrize(
    "change",
    [
        {"at": 1},
        {"at": False},
        {"at": -1},
        {"states": "maybe"},
        {"extra": True},
        {"states": "no_computation"},
        {"operations": []},
        {"operations": None},
        {"points_to": [STUDENT + "111"]},
        {"not_operations": {}},
        {"not_operands": None},
        {"not_operands": [{"at": 1, "print": "2", "because": "label"}]},
        {"not_operands": [{"at": 2, "print": "7", "because": "label"}]},
        {"not_operands": [{"at": 1, "print": "27", "because": "amount"}]},
        {"not_operands": [{"at": 5, "print": "The", "because": "period"}]},
        {"not_operands": [{"at": 1, "print": "27"}]},
        {"not_operations": [{"at": 1, "print": "27"}]},
        {"not_operations": [{"at": 0, "print": "?"}]},
        {"not_operations": [{"at": 0, "print": ""}]},
        {"not_operations": [{"at": 4, "print": " "}]},
        {"operations": [{"at": 0, "print": "(", "kind": "other"}]},
        {"operations": [{"at": 1, "print": "27", "kind": "multiply"}]},
        {"operations": [{"at": True, "print": "27", "kind": "divide"}]},
        {"operations": [{"at": 99, "print": "reduced", "kind": "subtract"}]},
        {"operations": [{"at": 0, "print": "(", "kind": "by_review"}]},
    ],
)
def test_invalid_computation(change):
    row = valid_form()
    row["parts"][0].update(change)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


@pytest.mark.parametrize(
    "change",
    [
        {"not_operands": [{"at": 0, "print": "7", "because": "label"}]},
        {"not_operations": [{"at": 1, "print": "-"}]},
        {"operations": [{"at": 1, "print": "-", "kind": "subtract"}]},
        {"points_to": [CITE]},
        {"points_to": [CITE + "/1"]},
        {"points_to": [""]},
        {"points_to": ["this Act"]},
        {"points_to": [True]},
        {"points_to": CITE},
    ],
)
def test_invalid_referral(change):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry("7-day period.", part() | change)))


@pytest.mark.parametrize(
    "cuts", [[0, 0], [0, 11], [0, 7, 3], [0, 5, 6], [0, False], [0, 12]]
)
def test_invalid_part_boundaries(cuts):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry("First text.", *(part(i) for i in cuts))))


def test_operation_must_fit_its_part():
    text = "The amount is reduced by costs."
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, reduced(text), part(text.index("duced")))))


def test_distinct_questions_for_reviewed_operations():
    row = valid_form()
    assert rr.parse(json.dumps(row))
    row["parts"][0]["operations"][1]["kind"] = "by_review"
    row["reviewer_must_verify"][-1] = 'Do "lesser of" and "reduced" both hold?'
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))
    row["reviewer_must_verify"].append('Does "reduced" take off costs?')
    assert rr.parse(json.dumps(row))


def test_question_must_quote_the_operation():
    row = valid_form()
    row["reviewer_must_verify"][-1] = 'Does "lesser" select the lower amount?'
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


def test_questions_for_each_kind_of_part_and_the_split():
    text = "First amount is reduced by costs\nSecond item."
    first = reduced(text, numbers=[(0, "First", "name")])
    row = entry(text, first, part(text.index("Second")))
    assert rr.parse(json.dumps(row))
    for question in cr.questions(row):
        changed = [q for q in cr.questions(row) if q != question]
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row | dict(reviewer_must_verify=changed)))


def test_digest_lists_clauses(monkeypatch, capsys):
    import runpy
    import sys

    text = LAWS[S191][0]
    source = Path("source.txt")
    monkeypatch.setattr(Path, "read_bytes", lambda self: ("  " + text + "  ").encode())
    monkeypatch.setattr(
        sys,
        "argv",
        ["reviewed_reading_digest", str(source), "--clauses", "--citation-path", S191],
    )
    runpy.run_path("scripts/reviewed_reading_digest.py", run_name="__main__")
    rows = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert rows[3] == {
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": 682,
        "text": POINTER,
    }


def test_no_calculation_cannot_support_a_numeric_call(monkeypatch):
    install(monkeypatch, entry(REFERRAL))
    issues = check(
        REFERRAL, "max(b, c)", 10, excerpt="using the formula in section MD 3"
    )
    assert any("quote confined" in issue for issue in issues), issues


def test_a_calculation_sets_aside_the_whole_split(monkeypatch):
    first = "The amount is calculated using the formula in section MD 3\n"
    second = "The fee is calculated by multiplying the base by 7."
    text = first + second
    install(
        monkeypatch,
        entry(
            text, part(), reduced(text, "multiplying", at=len(first), kind="multiply")
        ),
    )
    issues = findings(
        text,
        [rule("amount", "c + d", first), rule("fee", "c * 7", second)],
        dict(c=10, d=6),
        dict(amount=16, fee=70),
    )
    assert any("quote confined" in issue for issue in issues), issues


def test_label_constants_in_the_dependency_chain(monkeypatch):
    text = AMOUNT.replace("benefit", "benefit on plan 39")
    numbers = [*LABEL, (text.index("39"), "39", "reference")]
    install(monkeypatch, entry(text, reduced(text, numbers=numbers)))
    downstream = rule("total", "amount - 27")
    assert formula_issues(check(text, "c - d", 4, helpers=[downstream]))
    assert not formula_issues(
        check(text, "c - d", 4, helpers=[rule("other", "c - 27")])
    )
    helper = dict(
        name="limit",
        kind="parameter",
        dtype="Count",
        versions=[dict(effective_from="2020-01-01", formula="27")],
    )
    assert formula_issues(check(text, "c - limit", -17, helpers=[helper]))


def test_printed_formula_can_satisfy_the_clause(monkeypatch):
    install(monkeypatch, entry(AMOUNT, reduced(AMOUNT, numbers=LABEL)))
    assert not formula_issues(check(AMOUNT, "c - d - 27", -23))


@pytest.mark.parametrize(
    "cite,formula,expected", [(S77, "b * (c - d)", 16), (S310, "c - d", 4)]
)
def test_complete_calculation_clause(monkeypatch, cite, formula, expected):
    source, _ = LAWS[cite]
    if cite == S77:
        row = repayment()
        clause = row["text"]
        computation = row["parts"][0]
    else:
        clause = source[329:650]
        computation = part(
            numbers=[(clause.index("2"), "2", "label")],
            operations=[
                (m.start(), "reduced", "subtract")
                for m in re.finditer("reduced", clause)
            ],
        )
    offset = clause.index("2")
    install(monkeypatch, entry(clause, computation, cite=cite))
    issues = findings(
        clause,
        [rule("amount", formula, clause, cite=cite)],
        dict(b=4, c=10, d=6),
        {"amount": expected},
        cite,
        [[offset, offset + 1, "label"]],
    )
    assert not issues, issues


@pytest.mark.parametrize(
    "reason",
    [
        "cannot be encoded until section 111 of this Act is encoded.",
        S191 + "(30) cannot be encoded until section 111 of this Act is encoded.",
        S191 + "(3) mentions section 111 of this Act.",
        S191 + "(3) cannot be encoded until section 1112 of this Act is encoded.",
        S191 + "(3) cannot be encoded until section 111 of another Act is encoded.",
        S191 + "(3) cannot be encoded until " + STUDENT + "111/2 is encoded.",
        S191
        + "(3) cannot be encoded until section 52 of this Act is encoded. See section 111 of this Act.",
    ],
)
def test_dependency_must_be_the_one_named_in_the_entry(reason):
    assert not cr.precise(reason, S191, ("3",), {STUDENT + "111"}, None)


def test_deferral_needs_the_entire_branch(monkeypatch):
    text = "(1) " + REFERRAL + " More words. (2) A statement."
    clause = "(1) " + REFERRAL
    install(
        monkeypatch,
        entry(text, part(targets=[STUDENT + "111"]), clause=clause, cite=S191),
    )
    structure = sc.recognize_source_structure(text, corpus_citation_path=S191)
    assert not cr.referrals(S191, text, structure, (), [])


def test_one_rule_can_show_the_whole_printed_calculation(monkeypatch):
    first = "The amount is calculated by multiplying the base by the rate\n"
    second = "The fee is calculated by dividing the result by the number of days."
    text = first + second
    row = entry(
        text,
        reduced(text, "multiplying", kind="multiply"),
        reduced(text, "dividing", at=len(first), kind="divide"),
    )
    install(monkeypatch, row)
    assert not check(text, "b * d / c", 2.4)


def test_exact_occurrence_and_character_offsets(monkeypatch):
    text = "Été. " + REFERRAL + " " + REFERRAL
    row = entry(text, clause=REFERRAL)
    install(monkeypatch, row)
    [branch] = branches(CITE, text)
    assert branch.start == text.rindex(REFERRAL)
    install(monkeypatch, row | {"physical_start": row["physical_start"] + 1})
    assert len(branches(CITE, text)) == 2


def test_numeric_call_with_a_second_quote(monkeypatch):
    other = "The other item is the weekly rate."
    text = REFERRAL + " " + other
    install(monkeypatch, entry(text, clause=REFERRAL))
    assert not formula_issues(
        findings(
            text, [rule("amount", "max(b,c)", text)], {"b": 4, "c": 10}, {"amount": 10}
        )
    )


def test_not_operations_cannot_mask_a_number(monkeypatch):
    with pytest.raises(ValueError):
        install(monkeypatch, entry(AMOUNT, reduced(AMOUNT, signs=[(9, "27.0")])))


def test_whole_number_as_printed():
    text = "Twenty-first category 12,345.67 is reduced by costs."
    for printed in ("Twenty", "first", "12", "345", "67"):
        row = entry(
            text, reduced(text, numbers=[(text.index(printed), printed, "name")])
        )
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row))
    row = entry(
        text,
        reduced(
            text,
            numbers=[
                (0, "Twenty-first", "name"),
                (text.index("12"), "12,345.67", "condition"),
            ],
        ),
    )
    assert rr.parse(json.dumps(row))


# Student Loan Scheme Act, Income Tax Act and Social Security Act.
LAWS = {
    "nz/statute/act/public/2011/0062/section/191": (
        """1
If a borrower derives salary or wages for a tax year, the borrower's repayment obligation for a pay period in that tax year must not exceed the amount of the borrower's consolidated loan balance on the last day of the pay period .
2
If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
a
if the borrower files their return of income or provides a statement of adjusted net income before the end of that tax year, on the day on which the borrower files the return or provides the statement; and
b
in any other case, on the last day of that tax year.
3
Section 111(2) applies to overseas-based borrowers.
3A
For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance on the day referred to in each of those provisions must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
4
This section applies despite anything to the contrary in this Act.""",
        [
            [0, 1, "label"],
            [233, 234, "label"],
            [419, 420, "label"],
            [627, 628, "label"],
            [682, 683, "label"],
            [684, 698, "citation"],
            [684, 698, "intref"],
            [736, 738, "label"],
            [1100, 1101, "label"],
        ],
    ),
    "nz/statute/act/public/2007/0097/section/mb-11": (
        """When this section applies
1
This section applies for the purpose of determining the amount that represents the family scheme income of a person for an income year when the person is a principal caregiver of a dependent child and the dependent child derives in the income year an amount that is—
a
resident passive income:
b
a royalty:
c
rent:
d
beneficiary income that is not an amount referred to in section HC 35(4)﻿(b)﻿(i), (ii), or (v) (Beneficiary income of minors):
e
attributed income from a portfolio investment entity that is not a superannuation fund or retirement savings scheme:
f
a distribution from a listed PIE.
Amount included in family scheme income
2
If the total of amounts derived by the dependent child in the income year and referred to in subsection (1) is more than $500, the family scheme income of the person for the income year includes an amount calculated using the formula—
(child's amounts − $500) ÷ principal caregivers. Definitions of items in formula 3
In the formula,—
a
child's amounts is the total of amounts—
i
derived by the dependent child in the income year; and
ii
referred to in subsection (1):
b
principal caregivers is the number of people who are each a principal caregiver of the child.""",
        [
            [26, 27, "label"],
            [295, 296, "label"],
            [322, 323, "label"],
            [335, 336, "label"],
            [343, 344, "label"],
            [401, 439, "citation"],
            [401, 439, "intref"],
            [472, 473, "label"],
            [591, 592, "label"],
            [667, 668, "label"],
            [985, 986, "label"],
            [1004, 1005, "label"],
            [1047, 1048, "label"],
            [1104, 1106, "label"],
            [1138, 1139, "label"],
        ],
    ),
    "nz/statute/act/public/2007/0097/section/mc-1": (
        """Rules about entitlements under family scheme
1
This subpart provides the rules for determining whether a person and their spouse, civil union partner, or de facto partner are entitled to WFF tax credits as entitlements and tax credits under the family scheme.
WFF tax credits
2
The WFF tax credit is the amount of a person's entitlement and tax credit made up of—
a
the family tax credit calculated under section MD 3 (Calculation of family tax credit):
b
the in-work tax credit, see sections MD 4 to MD 10 (which relate to the entitlement to and calculation of the in-work tax credit), or the child tax credit continued under section MZ 1 (Entitlement to child tax credit):
c
the parental tax credit, see sections MD 11 and MD 12 (which relate to the entitlement to and calculation of the parental tax credit):
d
the minimum family tax credit, see section ME 1 (Minimum family tax credit):
e
the Best Start tax credit, see section MG 1 (Best Start tax credit entitlement).
Classification of credits
3
For the purposes of the calculation of an amount of a WFF tax credit, entitlements and tax credits under the family scheme are divided into—
a
abating WFF tax credits, made up of the family tax credit, in-work tax credit or child tax credit, and the parental tax credit:
b
the minimum family tax credit:
c
the Best Start tax credit.""",
        [
            [45, 46, "label"],
            [276, 277, "label"],
            [364, 365, "label"],
            [405, 417, "citation"],
            [405, 417, "intref"],
            [454, 455, "label"],
            [484, 506, "citation"],
            [484, 506, "intref"],
            [627, 639, "citation"],
            [627, 639, "intref"],
            [675, 676, "label"],
            [706, 720, "intref"],
            [706, 730, "citation"],
            [725, 730, "intref"],
            [812, 813, "label"],
            [849, 861, "citation"],
            [849, 861, "intref"],
            [891, 892, "label"],
            [924, 936, "citation"],
            [924, 936, "intref"],
            [1000, 1001, "label"],
            [1143, 1144, "label"],
            [1273, 1274, "label"],
            [1306, 1307, "label"],
        ],
    ),
    "nz/statute/act/public/2007/0097/section/mk-4": (
        """What this section does
1
This section sets out how to calculate the amount of a tax credit paid to a fund provider under section MK 3(2) for a tax credit year .
Amount of credit for year
2
The amount of the tax credit is an amount equal to quarter of a person's total member credit contributions for the tax credit year for all of their complying superannuation funds and KiwiSaver schemes up to a maximum amount of $260.72 .
Part-year equivalents: amount of tax credit
3
Despite subsection (2), if the person meets the requirements of section MK 2 for only part of the tax credit year , the amount of the tax credit is,—
a
equal to quarter of their total member credit contributions for the tax credit year , if that amount is equal to or less than the part-year maximum amount calculated under subsection (4); or
b
equal to the part-year maximum amount calculated under subsection (4), if quarter of their total member credit contributions for the tax credit year is greater than the part-year maximum amount calculated under subsection (4).
Part-year equivalents: maximum amount
4
The part-year maximum amount referred to in subsection (3) is calculated using the formula—
$260.72 × days ÷ 365.
Definition of item in formula
5
In the formula, days is the number of days in the tax credit year in which the person meets the requirements of section MK 2 .
Parts of years
6
In subsection (3), a part of the tax credit year may include 1 or more periods of the tax credit year in which the person meets the relevant requirements and, if there are several periods, for the purposes of the item days in the formula, the days in those periods are added together.""",
        [
            [23, 24, "label"],
            [121, 136, "citation"],
            [121, 136, "intref"],
            [187, 188, "label"],
            [470, 471, "label"],
            [536, 548, "citation"],
            [536, 548, "intref"],
            [622, 623, "label"],
            [815, 816, "label"],
            [1082, 1083, "label"],
            [1228, 1229, "label"],
            [1342, 1354, "citation"],
            [1342, 1354, "intref"],
            [1372, 1373, "label"],
        ],
    ),
    "nz/statute/act/public/2007/0097/section/md-2": (
        """When this section applies
1
This section applies when the Commissioner calculates the amounts making up the family tax credit, the in-work tax credit , the child tax credit, and the parental tax credit that relate to a period under this subpart.
Calculating net contributions
2
The Commissioner must—
a
treat the family tax credit, the in-work tax credit , the child tax credit, and the parental tax credit as tax credits corresponding to the period; and
b
treat as a debit the amount of family credit abatement corresponding to the period; and
c
apply the amount of the family credit abatement corresponding to the period,—
i
first, to reduce the amount of the family tax credit corresponding to the period; and
ii
second, to reduce the amount of the in-work tax credit or, as applicable, the child tax credit corresponding to the period; and
iii
third, to reduce the amount of the parental tax credit corresponding to the period.
Calculation for parental tax credit
3
For the purposes of subsection (2)﻿(c)﻿(iii) and sections MD 1(3)﻿(d)﻿(i) and MD 16(3)﻿(a) , the amount of family credit abatement for an entitlement period applied to reduce the amount of parental tax credit for that entitlement period is calculated using the formula—
(entitlement period abatement amount − amount used) × 365 ÷ 70. Definition of items in formula 4
In the formula,—
a
entitlement period abatement amount is the family credit abatement for the entitlement period within the parental entitlement period calculated using the formula in section MD 13(2) :
b
amount used is the amount of the entitlement period abatement amount that the Commissioner must apply under subsection (2)﻿(c)﻿(i) and (ii) in calculating a net contribution for the entitlement period.""",
        [
            [26, 27, "label"],
            [276, 277, "label"],
            [301, 302, "label"],
            [455, 456, "label"],
            [545, 546, "label"],
            [625, 626, "label"],
            [713, 715, "label"],
            [844, 847, "label"],
            [968, 969, "label"],
            [1019, 1043, "intref"],
            [1019, 1060, "citation"],
            [1048, 1060, "intref"],
            [1335, 1336, "label"],
            [1354, 1355, "label"],
            [1521, 1537, "citation"],
            [1521, 1537, "intref"],
            [1540, 1541, "label"],
        ],
    ),
    "nz/statute/act/public/2011/0062/section/77": (
        """1
Subsection (2) applies if, in relation to a tax year,—
a
this subpart applies to a borrower; and
b
the gross income that the borrower derived from salary or wages is less than the annual repayment threshold.
2
The borrower's end-of-year repayment obligation for the tax year must be calculated in accordance with the formula—
a = b × (c − d)
where—
a
is the borrower's end-of-year repayment obligation for the tax year
b
is the repayment percentage
c
is the income that the borrower derives from adjusted net income and from salary or wages for the tax year
d
is the annual repayment threshold.
3
If the borrower's end-of-year repayment obligation for the tax year is zero or less, the borrower has no end-of-year repayment obligation for the tax year.""",
        [
            [0, 1, "label"],
            [2, 16, "citation"],
            [57, 58, "label"],
            [99, 100, "label"],
            [210, 211, "label"],
            [597, 598, "label"],
        ],
    ),
    "nz/statute/act/public/2011/0062/section/78": (
        """1
Subsection (2) applies if, in relation to a tax year,—
a
this subpart applies to a borrower; and
b
the gross income that the borrower derived from salary or wages is equal to or more than the annual repayment threshold.
2
The borrower’s end-of-year repayment obligation for the tax year must be calculated in accordance with the formula—
a = b × c
where—
a
is the borrower’s end-of-year repayment obligation for the tax year
b
is the repayment percentage
c
is the income that the borrower derives from adjusted net income for the tax year.""",
        [
            [0, 1, "label"],
            [2, 16, "citation"],
            [57, 58, "label"],
            [99, 100, "label"],
            [222, 223, "label"],
        ],
    ),
    "nz/statute/act/public/2018/0032/section/310u": (
        """When this section applies
1
This section applies if MSD is satisfied because of the review under section 310A that the beneficiary has been granted a specified benefit, or has been granted a specified benefit at a rate, that does not take into account certain insurance payments specified in regulations made under section 439 .
Insurance payment reduced by amount of costs incurred in obtaining it
2
For the purposes of this section, the amount of an insurance payment must, to the extent MSD so determines, be reduced by the amount of any costs incurred by an applicant for a specified benefit or a beneficiary in obtaining receipt of that payment.
What MSD may do
3
MSD may, in accordance with those regulations, suspend, cancel, or vary the rate of, the specified benefit, from a date MSD determines.""",
        [
            [26, 27, "label"],
            [97, 109, "citation"],
            [97, 109, "intref"],
            [315, 326, "citation"],
            [315, 326, "intref"],
            [399, 400, "label"],
            [667, 668, "label"],
        ],
    ),
    "nz/statute/act/public/2018/0032/section/350": (
        """1
This section applies to a source deduction payment that is an instalment or a payment of a main benefit .
2
MSD may, instead of making a tax deduction from the source deduction payment, pay to the Commissioner of Inland Revenue, at a time the Commissioner determines in consultation with MSD, an amount for income tax payable on that payment, that is calculated under subsection (3).
3
The amount for income tax payable on a source deduction payment is the amount of the tax deduction that would be made, at the rate determined under the appropriate specified provision, if the payment were increased by an amount that, after the tax deduction were made, would result in an amount equal to the source deduction payment.""",
        [[0, 1, "label"], [108, 109, "label"], [386, 387, "label"]],
    ),
}

MODULE_191 = r"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: nz/statute/act/public/2011/0062/section/191
    source_sha256: 237262bcf341806b8d6d89e9f579b2823544ebac6727b03a49f78700c9bee256
  summary: |-
    If a borrower derives salary or wages for a tax year, the borrower's repayment obligation for a pay period in that tax year must not exceed the amount of the borrower's consolidated loan balance on the last day of the pay period .
    2
    If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
    a
    if the borrower files their return of income or provides a statement of adjusted net income before the end of that tax year, on the day on which the borrower files the return or provides the statement; and
    b
    in any other case, on the last day of that tax year.
  interpretations:
    - id: shortfall-allocation
      status: open
      question: How is a section 52 amount covering several pay periods allocated?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: the borrower's repayment obligation for a pay period in that tax year
      reading: Allocate the notified amount in proportion to each pay period's shortfall.
      alternatives:
        - id: equal-allocation
          reading: Divide the notified amount equally among the pay periods.
          effect: For NZD 100 covering shortfalls of NZD 80 and NZD 20, the first period receives NZD 50 instead of NZD 80 before the limit.
      basis: The obligation belongs to the particular pay period in which the shortfall arose.
      affects:
        - section_191_pay_period_capped_amount
        - section_191_pay_period_repayment_obligation
    - id: current-period-credits
      status: open
      question: Does a deduction for the same pay period reduce its own limit?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: the borrower's consolidated loan balance on the last day of the pay period
      reading: Take the balance after other credits through the last day and before any deduction for this pay period, including a deduction credited at an earlier month end.
      alternatives:
        - id: include-current-period-credit
          reading: Reduce the balance by this period's own deductions once credited.
          effect: With NZD 100 outstanding before a current-period credit of NZD 40, the limit would be NZD 60 instead of NZD 100 where there are no other adjustments.
      basis: Crediting the same obligation before limiting it can reduce the obligation merely because it has been paid.
      affects:
        - section_191_pay_period_adjusted_balance
        - section_191_pay_period_limit
        - section_191_pay_period_repayment_obligation
    - id: overlapping-pay-periods
      status: open
      question: How are overlapping pay periods limited?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: for a pay period in that tax year
      reading: Evaluate each pay period separately using its own last day, with all payments and employers for that period included.
      alternatives:
        - id: shared-limit
          reading: Apply a single limit to obligations for overlapping periods together.
          effect: With two NZD 80 obligations and an available balance of NZD 100 on each last day, a shared cap allows NZD 100 in total instead of two separate NZD 80 obligations totalling NZD 160.
      basis: Subsection (1) identifies a pay period and the last day of that period as the unit of calculation.
      affects:
        - section_191_pay_period_limit
        - section_191_pay_period_repayment_obligation
    - id: early-statement-day
      status: open
      question: Which early day determines the balance if the return and a section 73(2)(c) statement are both submitted before year end?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: on the day on which the borrower files the return or provides the statement
      reading: Use the later day when both events occur before year end. Use the return day when only the return is early, even if notice of adjustments follows after year end. A qualifying statement alone uses its own day.
      alternatives:
        - id: return-day
          reading: Use the return day whenever the return is filed before year end.
          effect: With NZD 500 on the return day and NZD 420 on the later statement day, the unadjusted limit would be NZD 500 instead of NZD 420.
      basis: The later qualifying statement completes the information supplied before year end. A later event outside the specified window cannot replace an early return.
      affects:
        - section_191_end_of_year_reference_balance
        - section_191_end_of_year_adjusted_balance
        - section_191_end_of_year_limit
        - section_191_end_of_year_repayment_obligation
    - id: annual-loan-balance
      status: open
      question: Which balance does subsection (3A) adjust for the end-of-year obligation?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: must not exceed the amount of the borrower’s loan balance
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance
      reading: Subtract the subsection (3A) amounts from the loan balance specified in subsection (2).
      alternatives:
        - id: consolidated-annual-balance
          reading: Substitute the consolidated loan balance for the loan balance in subsection (2).
          effect: With a loan balance of NZD 500 and NZD 70 of additional unpaid amounts and accrued interest, the limit before other adjustments would be NZD 570 instead of NZD 500.
      basis: Subsection (2) expressly identifies the annual balance. Subsection (3A) supplies the adjustment to the balance used by each obligation.
      affects:
        - section_191_end_of_year_reference_balance
        - section_191_end_of_year_adjusted_balance
        - section_191_end_of_year_limit
        - section_191_end_of_year_repayment_obligation
    - id: amounts-already-accounted-for
      status: open
      question: Which amounts required by the Commissioner remain to be subtracted?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
      reading: Leave out the obligation being limited and amounts already taken off the balance. Include qualifying interim payments for a pay-period limit. Leave out interim payments towards the same year's end-of-year obligation for the annual limit.
      alternatives:
        - id: subtract-same-year-interim-payments
          reading: Subtract qualifying interim payments towards the same year's obligation from the annual balance as well.
          effect: With NZD 600 outstanding and NZD 150 of unpaid interim payments towards that year's obligation, the annual limit would be NZD 450 instead of NZD 600.
        - id: subtract-credited-amounts-again
          reading: Subtract qualifying amounts even if already credited to the balance.
          effect: A balance of NZD 400 already reflecting a NZD 50 payment would yield NZD 350 instead of NZD 400.
        - id: subtract-current-obligation
          reading: Include the obligation currently being limited in the subtraction.
          effect: A NZD 300 obligation against NZD 400 would be limited to NZD 100 instead of NZD 300.
      basis: The adjustment reserves the balance for distinct outstanding amounts. Counting the same obligation or payment twice would reduce the available balance twice.
      affects:
        - section_191_pay_period_adjusted_balance
        - section_191_end_of_year_adjusted_balance
        - section_191_pay_period_limit
        - section_191_end_of_year_limit
    - id: exhausted-balance
      status: open
      question: What limit remains when the required subtraction exceeds the balance?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
      reading: Preserve the signed subtraction as an intermediate amount and use nil as the lowest repayment limit.
      alternatives:
        - id: signed-limit
          reading: Use the signed subtraction directly as the limit.
          effect: A NZD 40 balance less NZD 60 would give a limit of NZD -20 instead of NZD 0.
      basis: A repayment obligation cannot require a negative payment. The subtraction can exhaust the balance available for repayment.
      affects:
        - section_191_pay_period_limit
        - section_191_end_of_year_limit
        - section_191_pay_period_repayment_obligation
        - section_191_end_of_year_repayment_obligation
    - id: final-priority
      status: open
      question: At what stage do the two limits operate?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: This section applies despite anything to the contrary in this Act.
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: the borrower's repayment obligation for a pay period
      reading: Apply each limit last, after hardship relief, to the borrower's own obligation. Leave employer withholding unchanged and carry no excess into another period. Hardship relief leaves the loan balance intact.
      alternatives:
        - id: limit-before-relief
          reading: Apply the limit before reducing the obligation for hardship relief.
          effect: With NZD 120 before relief, NZD 30 relief and a NZD 100 limit, the result would be NZD 70 instead of NZD 90.
        - id: reduce-withholding
          reading: Apply the borrower's limit to employer withholding.
          effect: With NZD 120 required withholding and a NZD 100 borrower limit, withholding would be NZD 100 instead of NZD 120.
        - id: carry-forward-excess
          reading: Carry the excess obligation to the next period.
          effect: A NZD 120 obligation limited to NZD 100 would carry NZD 20 instead of NZD 0.
      basis: Subsection (4) gives the limits priority and subsections (1) and (2) identify separate borrower obligations for their respective periods.
      affects:
        - section_191_pay_period_repayment_obligation
        - section_191_end_of_year_repayment_obligation
    - id: overseas-cross-reference
      status: open
      question: Does subsection (3) supply a separate overseas calculation here?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: Section 111(2) applies to overseas-based borrowers.
      reading: Leave the overseas-based borrower calculation in subsection (3) to section 111(2). No separate overseas computation is encoded here.
      alternatives:
        - id: extend-local-limits
          reading: Treat these local limits as a complete determination of the overseas obligation.
          effect: A local NZD 100 limit on a NZD 150 amount would produce NZD 100, while the section 111(2) result cannot be established from this text.
      basis: Subsection (3) only points to section 111(2), whose operative text and executable export are absent. It supplies no independent amount or formula.
      affects:
        - section_191_pay_period_repayment_obligation
        - section_191_end_of_year_repayment_obligation
    - id: unrounded-obligations
      status: open
      question: Does section 191 round the adjusted balances or obligations?
      texts:
        - corpus_citation_path: nz/statute/act/public/2011/0062/section/191
          excerpt: must be determined by subtracting the amount of any repayment obligation or other amount
      reading: Retain the full precision of the subtraction and the limited obligations.
      alternatives:
        - id: round-to-cents
          reading: Round the resulting amounts to the nearest cent.
          effect: NZD 99.995 would become NZD 100.00 instead of NZD 99.995.
      basis: Section 191 gives no rounding direction.
      affects:
        - section_191_pay_period_adjusted_balance
        - section_191_pay_period_limit
        - section_191_pay_period_repayment_obligation
        - section_191_end_of_year_adjusted_balance
        - section_191_end_of_year_limit
        - section_191_end_of_year_repayment_obligation
units:
  - name: NZD
    kind: currency
    minor_units: 2
inputs:
  - name: borrower_derives_salary_or_wages_for_the_tax_year
    entity: Person
    dtype: Boolean
    period: Day
    description: Whether the borrower derives salary or wages for the tax year containing this pay period. Supply the annual fact at the pay period's last day, covering every employer.
  - name: borrower_derives_adjusted_net_income_for_the_tax_year
    entity: Person
    dtype: Boolean
    period: Year
    description: Whether the borrower derives adjusted net income for this tax year. Supply the fact for this borrower independently of salary or wages.
  - name: pay_period_obligation_under_section_4
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    description: |-
      The borrower's NZD obligation for the pay period ending on this day, before section 191 and never below nil. Add three components across every payment and employer for the period.
      First include standard deductions required by section 36 and any amount a private domestic worker must pay instead. For an insignificant error covered by section 64(2), include the amount actually deducted, nil included, as the amount required.
      Second include Commissioner deductions for the purposes of section 49(1)(a). Third include amounts notified under section 52 only to the extent outside the first two components. Allocate a notice covering several periods in proportion to each period's shortfall. Leave out Commissioner deductions for unpaid amounts and borrower deductions.
      The amount already reflects hardship relief under section 147 after any section 153 review. The decrease is nil until the Commissioner decides it. Leave out relief already given through a lower standard deduction under a section 148 certificate. Section 151 keeps the relief in the loan balance.
  - name: end_of_year_obligation_under_sections_77_and_78
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    description: |-
      The borrower's NZD end-of-year obligation for this tax year under sections 77 and 78 after section 76A and before section 191. At most one of the two amounts is above nil. The obligation is never below nil.
      The amount already reflects the decrease for hardship under section 147 after any section 153 review. The decrease is nil until the Commissioner decides it. Leave out relief already reflected in a lower standard deduction under a section 148 certificate. Section 151 keeps the relief in the loan balance.
  - name: pay_period_consolidated_loan_balance
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    description: |-
      The borrower's consolidated loan balance in NZD on the last day of this pay period, before subsection (3A). Include all section 195 credits through that day except deductions for this same pay period, even those credited at an earlier month end. Keep overlapping pay periods separate. Retain hardship relief in the balance under section 151.
      Under section 195(4), credit a salary or wage deduction on the last day of the month in which the deduction is made. Credit any other payment by a New Zealand-based borrower for a tax year when the Commissioner assesses that year's end-of-year obligation, whatever the month of payment. Credit other overseas-based borrower payments on receipt. Credit a final-year fees-free entitlement on the qualification award date under section 195B.
  - name: pay_period_required_amounts
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    description: |-
      The borrower's total NZD repayment obligations and other amounts the Commissioner required on or before the last day of this pay period that are payable on or after that day. Both boundaries include that day. Include qualifying interim payments. Leave out this period's obligation and anything already deducted from the consolidated balance.
  - name: return_filed_before_tax_year_end_under_section_33
    entity: Person
    dtype: Boolean
    period: Year
    description: Whether this borrower filed the return of income for this tax year before its end. Count only a return required under section 33 of the Tax Administration Act 1994 as defined by section 4(1). Leave out a statement alone and a return filed at or after year end.
  - name: statement_provided_before_tax_year_end_under_section_73
    entity: Person
    dtype: Boolean
    period: Year
    description: Whether this borrower provided a section 73(2) statement of adjusted net income before the end of this tax year. A notification alone can supply the statement under section 73(2)(b). Leave out a statement supplied at or after year end.
  - name: early_loan_balance
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    description: |-
      The borrower's NZD loan balance for this tax year before subsection (3A), after credits through the early return or statement day. Use the return day if only the return is early, even if adjustments are notified later. Use the statement day if only the statement is early. For a section 73(2)(c) statement and return both supplied before year end, use the later day. Leave out consolidated additions and keep section 151 hardship relief in the balance.
      Under section 195(4), credit a salary or wage deduction on the last day of the month in which the deduction is made. Credit any other payment by a New Zealand-based borrower for a tax year when the Commissioner assesses that year's end-of-year obligation, whatever the month of payment. Credit other overseas-based borrower payments on receipt. Credit a final-year fees-free entitlement on the qualification award date under section 195B.
  - name: year_end_loan_balance
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    description: |-
      The borrower's NZD loan balance on the last day of this tax year after credits through that day and before subsection (3A). Leave out consolidated additions and keep section 151 hardship relief in the balance.
      Under section 195(4), credit a salary or wage deduction on the last day of the month in which the deduction is made. Credit any other payment by a New Zealand-based borrower for a tax year when the Commissioner assesses that year's end-of-year obligation, whatever the month of payment. Credit other overseas-based borrower payments on receipt. Credit a final-year fees-free entitlement on the qualification award date under section 195B.
  - name: end_of_year_required_amounts
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    description: |-
      The borrower's total NZD obligations and other amounts the Commissioner required on or before the reference day selected under subsection (2)(a) or (b) that are payable on or after that same day. Include both day boundaries. Leave out the obligation being limited, interim payments towards this year's end-of-year obligation and amounts already deducted from the selected loan balance.
rules:
  - name: section_191_pay_period_adjusted_balance
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    source: nz/statute/act/public/2011/0062/section/191(3A)
    description: The borrower's consolidated balance in NZD for the pay period ending on this day after the subsection (3A) subtraction, before the nil floor and without rounding. It can fall below nil. Use it only to determine the pay-period limit. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance on the day referred to in each of those provisions must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
          - path: versions[0].formula
            kind: definition
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: the borrower's consolidated loan balance on the last day of the pay period
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          pay_period_consolidated_loan_balance - pay_period_required_amounts
  - name: section_191_pay_period_limit
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    source: nz/statute/act/public/2011/0062/section/191(1)
    description: The borrower's unrounded NZD pay-period limit after subsection (3A), with an exhausted balance giving nil. Apply it only for a borrower deriving salary or wages for the tax year. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives salary or wages for a tax year, the borrower's repayment obligation for a pay period in that tax year must not exceed the amount of the borrower's consolidated loan balance on the last day of the pay period .
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance on the day referred to in each of those provisions must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          max(0, section_191_pay_period_adjusted_balance)
  - name: section_191_pay_period_capped_amount
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    source: nz/statute/act/public/2011/0062/section/191(1)
    description: The smaller NZD amount of the borrower's pay-period obligation after relief and the adjusted pay-period limit, before testing the salary or wages condition. Keep full precision. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives salary or wages for a tax year, the borrower's repayment obligation for a pay period in that tax year must not exceed the amount of the borrower's consolidated loan balance on the last day of the pay period .
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          min(pay_period_obligation_under_section_4, section_191_pay_period_limit)
  - name: section_191_pay_period_repayment_obligation
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Day
    source: nz/statute/act/public/2011/0062/section/191(1), nz/statute/act/public/2011/0062/section/191(4)
    description: The borrower's final NZD obligation for the pay period ending on this day after relief and the applicable limit, without rounding. Preserve the original obligation when the salary or wages condition is false. Apply this result last, leave employer withholding unchanged and carry no excess forward. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives salary or wages for a tax year, the borrower's repayment obligation for a pay period in that tax year must not exceed the amount of the borrower's consolidated loan balance on the last day of the pay period .
          - path: versions[0].formula
            kind: ordering
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: This section applies despite anything to the contrary in this Act.
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          if borrower_derives_salary_or_wages_for_the_tax_year: section_191_pay_period_capped_amount else: pay_period_obligation_under_section_4
  - name: section_191_early_balance_day_applies
    kind: derived
    entity: Person
    dtype: Judgment
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(2)(a)
    description: The early balance day applies when the borrower files a qualifying return or provides a qualifying statement before the end of this tax year. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: if the borrower files their return of income or provides a statement of adjusted net income before the end of that tax year, on the day on which the borrower files the return or provides the statement; and
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          return_filed_before_tax_year_end_under_section_33 or statement_provided_before_tax_year_end_under_section_73
  - name: section_191_end_of_year_reference_balance
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(2)(a), nz/statute/act/public/2011/0062/section/191(2)(b)
    description: The borrower's NZD loan balance on the qualifying early day or, in every other case, on the last day of this tax year. This amount precedes the subsection (3A) subtraction and any floor. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: if the borrower files their return of income or provides a statement of adjusted net income before the end of that tax year, on the day on which the borrower files the return or provides the statement; and
          - path: versions[0].formula
            kind: default
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: in any other case, on the last day of that tax year.
          - path: versions[0].formula
            kind: definition
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          if section_191_early_balance_day_applies: early_loan_balance else: year_end_loan_balance
  - name: section_191_end_of_year_adjusted_balance
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(3A)
    description: The borrower's selected NZD loan balance for this tax year after the subsection (3A) subtraction, before the nil floor and without rounding. It can fall below nil. Use it only to determine the annual limit. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance on the day referred to in each of those provisions must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
          - path: versions[0].formula
            kind: definition
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          section_191_end_of_year_reference_balance - end_of_year_required_amounts
  - name: section_191_end_of_year_limit
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(2)
    description: The borrower's unrounded NZD end-of-year limit after the required subtraction, with an exhausted balance giving nil. Apply it only for a borrower deriving adjusted net income for this tax year. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: For the purposes of subsections (1) and (2), the amount of the borrower's consolidated loan balance on the day referred to in each of those provisions must be determined by subtracting the amount of any repayment obligation or other amount that the Commissioner has, on or before that day, required the borrower to pay and that is payable on or after that day.
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          max(0, section_191_end_of_year_adjusted_balance)
  - name: section_191_end_of_year_capped_amount
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(2)
    description: The smaller NZD amount of the borrower's annual obligation after relief and the adjusted annual limit, before testing the adjusted net income condition. Keep full precision. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          min(end_of_year_obligation_under_sections_77_and_78, section_191_end_of_year_limit)
  - name: section_191_end_of_year_repayment_obligation
    kind: derived
    entity: Person
    dtype: Money
    unit: NZD
    period: Year
    source: nz/statute/act/public/2011/0062/section/191(2), nz/statute/act/public/2011/0062/section/191(4)
    description: The borrower's final NZD end-of-year obligation for this tax year after relief and the applicable limit, without rounding. Preserve the original obligation when the adjusted net income condition is false. Apply this result last and carry no excess forward. Keep it separate from pay-period obligations. This version gives no answer before 1 April 2020.
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: If a borrower derives adjusted net income for a tax year, the borrower’s end-of-year repayment obligation for that tax year must not exceed the amount of the borrower’s loan balance,—
          - path: versions[0].formula
            kind: ordering
            source:
              corpus_citation_path: nz/statute/act/public/2011/0062/section/191
              excerpt: This section applies despite anything to the contrary in this Act.
    versions:
      - effective_from: '2020-04-01'
        formula: |-
          if borrower_derives_adjusted_net_income_for_the_tax_year: section_191_end_of_year_capped_amount else: end_of_year_obligation_under_sections_77_and_78
"""

CASES_191 = r"""- name: Pay-period obligation one cent above the adjusted limit
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 100
- name: No salary or wages preserves the above-limit pay-period obligation
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: false
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 100.01
- name: Pay-period obligation exactly at the adjusted limit
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 100
- name: Pay-period obligation one cent below the adjusted limit
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 99.99
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 99.99
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 99.99
- name: Nil consolidated balance leaves no pay-period obligation
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 0
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 0
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 0
- name: Required amounts exceed the consolidated balance
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 140
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: -20
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 0
- name: Pay-period limit retains a fraction of a cent
  period:
    period_kind: custom
    name: day
    start: '2025-03-31'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_salary_or_wages_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_obligation_under_section_4: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_consolidated_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.pay_period_required_amounts: 20.005
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_adjusted_balance: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_limit: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_capped_amount: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_pay_period_repayment_obligation: 99.995
- name: Neither early event selects the last day and caps the annual obligation one
    cent above the limit
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 120
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 100
- name: No adjusted net income preserves the above-limit annual obligation
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: false
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 120
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 100.01
- name: Early return alone selects the return-day balance
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: true
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 90
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 70
- name: Early statement alone selects the statement-day balance
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: true
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 90
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 70
- name: Both early events use the balance supplied for the later qualifying day
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: true
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: true
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 90
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 70
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 70
- name: Annual obligation exactly at the adjusted limit
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 120
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 100
- name: Annual obligation one cent below the adjusted limit
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 99.99
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 120
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 100
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 99.99
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 99.99
- name: Nil year-end loan balance leaves no annual obligation
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 0
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 0
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 0
- name: Required amounts exceed the selected early loan balance
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: true
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 110
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 90
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: -20
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 0
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 0
- name: Annual limit retains a fraction of a cent
  period:
    period_kind: tax_year
    start: '2024-04-01'
    end: '2025-03-31'
  input:
    nz:statutes/act/public/2011/0062/section/191#input.borrower_derives_adjusted_net_income_for_the_tax_year: true
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_obligation_under_sections_77_and_78: 100.01
    nz:statutes/act/public/2011/0062/section/191#input.return_filed_before_tax_year_end_under_section_33: false
    nz:statutes/act/public/2011/0062/section/191#input.statement_provided_before_tax_year_end_under_section_73: false
    nz:statutes/act/public/2011/0062/section/191#input.early_loan_balance: 90
    nz:statutes/act/public/2011/0062/section/191#input.year_end_loan_balance: 120
    nz:statutes/act/public/2011/0062/section/191#input.end_of_year_required_amounts: 20.005
  output:
    nz:statutes/act/public/2011/0062/section/191#section_191_early_balance_day_applies: not_holds
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_reference_balance: 120
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_adjusted_balance: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_limit: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_capped_amount: 99.995
    nz:statutes/act/public/2011/0062/section/191#section_191_end_of_year_repayment_obligation: 99.995
"""

CREDIT = TAX + "zz-1"
POINTING = (
    "The fee is calculated using the formula in section MD 3"
    " (Calculation of the credit)\n"
)


def divided(second, *operations, numbers=(), extra=()):
    """An entry that divides a clause: a pointer, then a calculation."""
    text = POINTING + second
    start = len(POINTING)
    return entry(
        text,
        part(),
        part(
            start,
            operations=[(text.index(w, start), w, k) for w, k in operations],
            numbers=[(text.index(n, start), n, why) for n, why in numbers],
        ),
        cite=CREDIT,
        extra=extra,
    )


def levy(row, rules, outputs, **inputs):
    """The findings for the calculation that the second part states."""
    second = row["text"][len(POINTING) :]
    return findings(
        row["text"],
        [rule(name, formula, second, cite=CREDIT) for name, formula in rules.items()],
        dict(b=4, c=10, d=6) | inputs,
        outputs,
        CREDIT,
    )


@pytest.mark.parametrize(
    "how,word,kind,right,wrong",
    [
        (
            "by dividing the income by the count",
            "dividing",
            "divide",
            "c / d",
            "c + d",
        ),
        (
            "by subtracting the rent from the income",
            "subtracting",
            "subtract",
            "c - d",
            "c + d",
        ),
        ("as the income reduced by the rent", "reduced", "subtract", "c - d", "c"),
        ("as the income increased by the grant", "increased", "add", "c + d", "c * d"),
        ("by adding the grant to the income", "adding", "add", "c + d", "d"),
    ],
)
def test_a_part_asks_for_its_listed_operation(
    monkeypatch, how, word, kind, right, wrong
):
    row = divided(f"The levy is calculated {how}.", (word, kind))
    install(monkeypatch, row)
    values = dict(c=10, d=6)
    for formula, passes in ((right, True), (wrong, False)):
        issues = levy(row, {"levy": formula}, {"levy": eval(formula, {}, values)})
        assert (not formula_issues(issues)) == passes, (formula, issues)


def test_a_part_needs_each_operation_on_the_list(monkeypatch):
    second = "The levy is calculated as the income reduced by the rent and then halved."
    row = divided(second, ("reduced", "subtract"))
    install(monkeypatch, row)
    assert formula_issues(levy(row, {"levy": "c - d"}, {"levy": 4}))
    row = divided(second, ("reduced", "subtract"), ("halved", "divide"))
    install(monkeypatch, row)
    assert formula_issues(levy(row, {"levy": "c - d"}, {"levy": 4}))
    assert not formula_issues(levy(row, {"levy": "(c - d) / 2"}, {"levy": 2}))


def test_an_undivided_clause_keeps_its_printed_reading(monkeypatch):
    text = "The levy is calculated by dividing the income by the count."
    row = entry(text, reduced(text, "dividing", kind="divide"))
    install(monkeypatch, row)
    [branch] = branches(CITE, text)
    assert branch.clause_part == row["parts"][0] and branch.divided_clause is None
    assert list(cr.listed(branch, [(branch, None)])) == [(branch, None)]


@pytest.mark.parametrize("how,call", [("down", "floor"), ("up", "ceil")])
def test_rounding_belongs_to_the_part_that_states_it(monkeypatch, how, call):
    row = divided(
        "The levy is calculated by multiplying the income by the rate,"
        f" rounded {how} to the nearest dollar.",
        ("multiplying", "multiply"),
    )
    install(monkeypatch, row)
    inputs = dict(c=10.5, d=6.1, e=3.7)
    near, half, other = (64, 61, 3) if how == "down" else (65, 67.1, 4)

    def rounding(rules, outputs):
        issues = levy(row, rules, outputs, **inputs)
        return [issue for issue in issues if "rounding" in issue.check]

    assert not rounding({"levy": f"{call}(c * d)"}, {"levy": near})
    assert rounding(
        {"levy": "c * d", "other": f"{call}(e)"}, {"levy": 64.05, "other": other}
    )
    assert rounding({"levy": f"{call}(c) * d"}, {"levy": half})


def test_rounding_names_its_part():
    first = "The fee is the income multiplied by the rate\n"
    second = "The levy is the income multiplied by the share, rounded down."
    text = first + second
    cuts = (0, len(first), len(text))
    parts = [
        sc.SourceStructureBranch((), "formula-clause", "", t, a, b, divided_clause=cuts)
        for t, a, b in ((first, *cuts[:2]), (second, *cuts[1:]))
    ]

    def bound(formulas):
        [(rounding, direction)] = sc._source_rounding_obligations(
            text,
            branches=(),
            active_branches=(),
            deferred_paths=set(),
            formula_branches=formulas,
        )
        assert direction == "downward"
        return rounding.text, sc._rounding_source_formula_branches(
            rounding, formula_branches=formulas
        )

    assert bound(parts) == (second, (parts[1],))
    assert bound(parts[:1]) == (second, ())
    assert bound(()) == (text, ())


def whole_file(text, formulas, cases, cite=CITE, quotes=None):
    """The findings on a file with one rule for each formula, each with its quote."""
    quotes = quotes or {}
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=cite)),
            rules=[
                rule(name, formula, *filter(None, [quotes.get(name, quote)]), cite=cite)
                for name, (formula, quote) in formulas.items()
            ],
        )
    )
    prefix = sc._rulespec_target_base(cite) + "#"
    cases = [
        dict(
            name=f"case {n}",
            period="2026",
            input={prefix + "input." + k: v for k, v in inputs.items()},
            output={prefix + k: v for k, v in outputs.items()},
        )
        for n, (inputs, outputs) in enumerate(cases)
    ]
    return sc.partition_by_enforcement(analyze(cite, text, content, cases).issues)[0]


@pytest.mark.parametrize("cite", [CITE, CREDIT])
@pytest.mark.parametrize("way,call", [("up", math.ceil), ("down", math.floor)])
def test_each_part_needs_its_own_rounding(monkeypatch, cite, way, call):
    grant = f"The grant is calculated as the pay minus the cost, rounded {way} to the nearest dollar"
    bonus = f"The bonus is calculated by multiplying the pay by the weeks, rounded {way} to the nearest dollar."
    text = grant + "\n" + bonus
    row = entry(
        text,
        part(operations=[(text.index("minus"), "minus", "subtract")]),
        part(
            len(grant) + 1,
            operations=[(text.index("multiplying"), "multiplying", "multiply")],
        ),
        cite=cite,
    )
    install(monkeypatch, row)
    name = call.__name__

    def roundings(rounds_grant, rounds_bonus):
        formulas = {
            "grant": (f"{name}(c - d)" if rounds_grant else "c - d", grant),
            "bonus": (f"{name}(c * e)" if rounds_bonus else "c * e", bonus),
        }
        cases = [
            (
                dict(c=c, d=d, e=e),
                dict(
                    grant=call(c - d) if rounds_grant else c - d,
                    bonus=call(c * e) if rounds_bonus else c * e,
                ),
            )
            for c, d, e in ((10.5, 6.25, 1.5), (21.5, 2.25, 2.5))
        ]
        issues = whole_file(text, formulas, cases, cite)
        assert not formula_issues([i for i in issues if "rounding" not in i.check]), (
            issues
        )
        return [i for i in issues if "rounding" in i.check]

    assert not roundings(True, True)
    for some in ((True, False), (False, True), (False, False)):
        assert roundings(*some), some


def test_each_direction_in_a_part_needs_its_own_rounding(monkeypatch):
    second = (
        "The bonus is calculated by adding the cost to the pay, rounded up to the"
        " nearest dollar in the first week and rounded down to the nearest dollar in"
        " each later week."
    )
    row = divided(second, ("adding", "add"))
    install(monkeypatch, row)

    def roundings(formula, *bonus):
        cases = [
            (dict(c=10.5, d=6.25, first=first), dict(bonus=value))
            for first, value in zip((True, False), bonus)
        ]
        issues = whole_file(row["text"], {"bonus": (formula, second)}, cases, CREDIT)
        return [i for i in issues if "rounding" in i.check]

    assert not roundings("if first: ceil(c + d) else: floor(c + d)", 17, 16)
    assert roundings("ceil(c + d)", 17, 17)
    assert roundings("floor(c + d)", 16, 16)


def test_a_rule_that_quotes_a_part_shows_its_rounding(monkeypatch):
    grant = "The grant is calculated using the formula in section MD 3, rounded up to the nearest dollar"
    bonus = "The bonus is calculated as the pay minus the cost, rounded up to the nearest dollar."
    text = grant + "\n" + bonus
    row = entry(
        text,
        part(
            operations=[(text.index("rounded up"), "rounded up", "by_review")],
            numbers=[(text.index("3"), "3", "reference")],
        ),
        part(len(grant) + 1, operations=[(text.index("minus"), "minus", "subtract")]),
        extra=['Is the grant "rounded up" to whole dollars?'],
    )
    install(monkeypatch, row)
    inputs = dict(c=10.5, d=6.25, formula_amount=3.5)

    def roundings(formula, value, **quotes):
        formulas = {
            "grant": (formula, grant),
            "bonus": ("ceil(c - d)", bonus),
            "tally": ("ceil(c * 0.25)", bonus),
        }
        outputs = dict(grant=value, bonus=5, tally=3)
        issues = whole_file(text, formulas, [(inputs, outputs)], quotes=quotes)
        return [i for i in issues if "rounding" in i.check]

    assert not roundings("ceil(formula_amount)", 4)
    for quote in ("rounded up to the nearest dollar", None):
        assert not roundings("ceil(formula_amount)", 4, grant=quote)
    assert roundings("formula_amount", 3.5)


def test_a_rounding_is_a_calculation(monkeypatch):
    first = POINTING.rstrip() + ", rounded down to the nearest dollar"
    second = "The levy is calculated by multiplying the income by the rate."
    text = first + "\n" + second
    levy_part = part(
        len(first) + 1,
        operations=[(text.index("multiplying"), "multiplying", "multiply")],
    )
    with pytest.raises(ValueError):
        install(monkeypatch, entry(text, part(), levy_part, cite=CREDIT))
    rounded = part(
        operations=[(text.index("rounded down"), "rounded down", "by_review")],
        numbers=[(text.index("3"), "3", "reference")],
    )
    question = 'Is the fee "rounded down" to whole dollars?'
    row = entry(text, rounded, levy_part, cite=CREDIT, extra=[question])
    install(monkeypatch, row)

    def issues(fee, levy, outputs):
        return findings(
            text,
            [
                rule("fee", fee, first, cite=CREDIT),
                rule("levy", levy, second, cite=CREDIT),
            ],
            dict(c=10.5, d=6.1, unrounded_fee=3.7),
            outputs,
            CREDIT,
        )

    good = issues("floor(unrounded_fee)", "c * d", dict(fee=3, levy=64.05))
    assert not [i for i in good if "rounding" in i.check or "formula" in i.check], good
    other = issues("unrounded_fee", "floor(c * d)", dict(fee=3.7, levy=64))
    assert any("rounding" in i.check for i in other)


def test_a_condition_in_a_part_is_asked_as_in_the_whole_clause(monkeypatch):
    row = divided(
        "If the income is more than $500, the levy is calculated by multiplying the"
        " income by the rate.",
        ("multiplying", "multiply"),
        numbers=[("500", "condition")],
    )
    rules, outputs = {"levy": "if c > 500: c * d else: 0"}, {"levy": 3600}
    install(monkeypatch)
    before = {i.check for i in levy(row, rules, outputs, c=600)}
    install(monkeypatch, row)
    after = {i.check for i in levy(row, rules, outputs, c=600)}
    assert after <= before
    assert not any("formula" in check for check in after)


CHARGED = (
    "When the balance exceeds the limit, the charge is determined using the formula in"
    " section MD 3"
)
WAIVED = (
    "When the debt exceeds the cap, the waiver is determined using the formula in"
    " section MD 4"
)
BONUS = "The bonus is calculated as the pay increased by the grant"
CONDITIONAL = "When the pay exceeds the grant, the bonus is calculated as the pay increased by the grant"
OVER_LIMIT = "if balance_exceeds_limit: base else: 0"
OVER_CAP = "if debt_exceeds_cap: base else: 0"


@pytest.mark.parametrize(
    "parts,bonus",
    [
        ((CHARGED, BONUS), "c + d"),
        ((CONDITIONAL, CHARGED), "if c > d: c + d else: 0"),
        ((CHARGED, WAIVED, BONUS), "c + d"),
        ((BONUS, WAIVED, CHARGED), "c + d"),
    ],
)
def test_a_condition_outside_a_calculation_needs_its_own_cases(
    monkeypatch, parts, bonus
):
    text = "\n".join(parts) + "."
    at, readings = 0, []
    for words in parts:
        listed = [(text.find("increased", at), "increased", "add")]
        readings.append(part(at, operations=() if "section" in words else listed))
        at += len(words) + 1
    install(monkeypatch, entry(text, *readings))

    def pairs(charge, waiver):
        formulas = dict(
            bonus=(bonus, next(words for words in parts if "bonus" in words))
        )
        if CHARGED in parts and charge:
            formulas["charge"] = (charge, CHARGED)
        if WAIVED in parts and waiver:
            formulas["waiver"] = (waiver, WAIVED)
        cases = []
        for limit, cap, c in itertools.product((True, False), (True, False), (90, 40)):
            inputs = dict(
                balance_exceeds_limit=limit, debt_exceeds_cap=cap, base=30, c=c, d=50
            )
            outputs = dict(
                bonus=0 if "if" in bonus and c <= 50 else c + 50,
                charge=30 if limit or charge == "base" else 0,
                waiver=30 if cap or waiver == "base" else 0,
            )
            cases.append((inputs, {k: outputs[k] for k in formulas}))
        issues = whole_file(text, formulas, cases)
        assert not formula_issues(issues), issues
        return [i for i in issues if i.check.endswith("exception-pair-missing")]

    assert not pairs(OVER_LIMIT, OVER_CAP)
    for charge in ("base", None):
        [issue] = pairs(charge, OVER_CAP)
        assert "the charge is determined" in issue and "the bonus" not in issue
    if WAIVED in parts:
        assert pairs(OVER_LIMIT, "base")


@pytest.mark.parametrize("field", ["effective_from", "effective_to", "unit"])
def test_only_the_quote_for_the_formula_shows_what_is_calculated(monkeypatch, field):
    start = "The grant starts on July 1."
    text = REFERRAL + " " + start
    install(monkeypatch, entry(text, clause=REFERRAL))
    made_up = rule("amount", "c + d", REFERRAL, start)
    made_up["metadata"]["proof"]["atoms"][1]["path"] = f"versions[0].{field}"
    issues = findings(text, [made_up], dict(c=10, d=6), dict(amount=16))
    assert any("quote confined" in issue for issue in issues), issues
    for atom in made_up["metadata"]["proof"]["atoms"]:
        atom["path"] = "versions"
    made_up["metadata"]["proof"]["atoms"].pop()
    issues = findings(text, [made_up], dict(c=10, d=6), dict(amount=16))
    assert any("quote confined" in issue for issue in issues), issues


def test_questions_about_the_words_of_the_law(monkeypatch):
    pointing = entry(REFERRAL, part(targets=["us/statute/26/63"]))
    described = entry(REFERRAL)
    calculated = entry(AMOUNT, reduced(AMOUNT))
    asked = (cr._STATES_NONE, cr._NO_CALCULATION, cr._POINTS_TO)
    assert [q in cr.questions(pointing) for q in asked] == [True, True, True]
    assert [q in cr.questions(described) for q in asked] == [True, True, False]
    assert not any(q in cr.questions(calculated) for q in asked)
    install(monkeypatch, pointing)
    for question in asked:
        left = [q for q in pointing["reviewer_must_verify"] if q != question]
        with pytest.raises(ValueError):
            install(monkeypatch, pointing | dict(reviewer_must_verify=left))


STATUS = "us/statute/26/63"
STATUS_TEXT = (
    "(a) The notice is given.\n"
    "(g) For purposes of this section, marital status shall be determined under"
    " section 7703.\n"
    "(h) The notice is kept."
)
STATUS_SENTENCE = STATUS + "(g) cannot be encoded until us/statute/26/7703 is encoded."


def deferral(text, cite, label, reason, blocked_by=None, marks=None):
    """The findings on one deferred provision."""
    record = dict(
        output=f"{sc._rulespec_target_base(cite)}/{label}#left_out", reason=reason
    )
    if blocked_by is not None:
        record["blocked_by"] = blocked_by
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(
                source_verification=dict(corpus_citation_path=cite),
                deferred_outputs=[record],
            ),
            rules=[rule("notice", "c", "The notice is given.", cite=cite)],
        )
    )
    return [
        i
        for i in analyze(cite, text, content, (), marks).issues
        if "deferral" in i.check
    ]


def status_entry():
    clause = STATUS_TEXT.split("\n")[1]
    return entry(
        STATUS_TEXT,
        part(targets=["us/statute/26/7703"]),
        clause=clause,
        cite=STATUS,
    )


@pytest.mark.parametrize(
    "reason", ["Cannot be computed until 26 U.S.C. 7703 is encoded.", STATUS_SENTENCE]
)
def test_a_deferral_takes_either_sentence(monkeypatch, reason):
    install(monkeypatch, status_entry())
    assert not deferral(STATUS_TEXT, STATUS, "g", reason)


def test_the_message_gives_the_sentence_of_the_entry(monkeypatch):
    install(monkeypatch, status_entry())
    [issue] = deferral(STATUS_TEXT, STATUS, "g", "Later.")
    assert f"`{STATUS_SENTENCE}`" in issue
    [issue] = deferral(STATUS_TEXT, STATUS, "h", "Later.")
    assert "reviewed entry" not in issue


def test_a_deferral_lists_outputs_of_the_named_provision(monkeypatch):
    install(monkeypatch, status_entry())
    named, other = "us:statutes/26/7703#status", "us:statutes/26/7704#status"
    assert not deferral(STATUS_TEXT, STATUS, "g", STATUS_SENTENCE, [named])
    for blockers in ([other], [named, other], []):
        assert deferral(STATUS_TEXT, STATUS, "g", STATUS_SENTENCE, blockers)


def test_a_provision_that_also_calculates_is_not_deferred_as_a_pointer(monkeypatch):
    clause = (
        "2\nThe fee is calculated using the formula in section 111\n"
        "the base multiplied by the rate."
    )
    text = f"1\nThe notice is given.\n{clause}\n3\nThe notice is kept."
    marks = [[m.start(), m.end(), "label"] for m in re.finditer(r"(?m)^\d$", text)]
    target = STUDENT + "111"
    at = clause.index("the base")
    reason = S191 + f"(2) cannot be encoded until {target} is encoded."
    pointer = part(targets=[target])
    computation = part(
        at, operations=[(clause.index("multiplied"), "multiplied", "multiply")]
    )
    install(monkeypatch, entry(text, pointer, computation, clause=clause, cite=S191))
    assert deferral(text, S191, "2", reason, marks=marks)
    install(monkeypatch, entry(text, pointer, clause=clause, cite=S191))
    assert not deferral(text, S191, "2", reason, marks=marks)


def test_an_operation_left_to_review(monkeypatch):
    text = (
        "Category 27.0 benefit is calculated as the lesser of the credit reduced by the"
        " cost and the grant."
    )
    row = entry(
        text,
        part(
            numbers=LABEL,
            operations=[
                (text.index("lesser of"), "lesser of", "by_review"),
                (text.index("reduced"), "reduced", "subtract"),
            ],
        ),
        extra=['Does the rule take the "lesser of" the two amounts?'],
    )
    install(monkeypatch, row)
    assert not formula_issues(check(text, "min(c - d, b)", 4))
    assert formula_issues(check(text, "min(c + d, b)", 4))


def test_question_for_what_the_entry_sets_aside(monkeypatch):
    plain = entry(AMOUNT, reduced(AMOUNT))
    assert cr._SET_ASIDE not in cr.questions(plain)
    for lists in (dict(numbers=LABEL), dict(signs=[(14, "benefit")])):
        row = entry(AMOUNT, reduced(AMOUNT, **lists))
        install(monkeypatch, row)
        assert cr._SET_ASIDE in row["reviewer_must_verify"]
        row["reviewer_must_verify"].remove(cr._SET_ASIDE)
        with pytest.raises(ValueError):
            install(monkeypatch, row)


@pytest.mark.parametrize("because", ["label", "reference", "name"])
@pytest.mark.parametrize(
    "value,printed",
    [
        ("$12", "12"),
        ("NZ$12", "12"),
        ("12%", "12"),
        ("12 percent", "12"),
        ("12 days", "12"),
        ("twelve dollars", "twelve"),
        ("12-14", "12"),
        ("1/2", "1"),
    ],
)
def test_a_number_with_a_unit_states_a_value(monkeypatch, value, printed, because):
    text = f"The fee is calculated as the credit reduced by {value} of the cost."
    at = text.index(value) + value.index(printed)
    with pytest.raises(ValueError):
        install(
            monkeypatch, entry(text, reduced(text, numbers=[(at, printed, because)]))
        )
    if value != "1/2":
        install(
            monkeypatch,
            entry(text, reduced(text, numbers=[(at, printed, "condition")])),
        )


def test_a_number_alone_on_its_line_is_a_label(monkeypatch):
    text = "3\nMembers pay a fee calculated as the credit reduced by the cost."
    install(monkeypatch, entry(text, reduced(text, numbers=[(0, "3", "label")])))
    with pytest.raises(ValueError):
        text = text.replace("\n", " ")
        install(monkeypatch, entry(text, reduced(text, numbers=[(0, "3", "label")])))


@pytest.mark.parametrize(
    "print_",
    ["reduced by the cost and then halved", "reduced by the cost plus the fee"],
)
def test_one_print_gives_one_operation(monkeypatch, print_):
    text = f"The levy is calculated as the income {print_}."
    with pytest.raises(ValueError):
        install(monkeypatch, entry(text, reduced(text, print_)))
    install(
        monkeypatch,
        entry(
            text,
            reduced(text, print_, kind="by_review"),
            extra=[f'Is the income "{print_}"?'],
        ),
    )


def law_entry(cite, start, end, operations=(), masks=(), numbers=(), extra=()):
    """An entry for a clause of a stored law. A number is given with what precedes it."""
    clause = LAWS[cite][0][start:end]
    spots = {
        (found.end() - len(number), number, because)
        for before, number, because in numbers
        for found in re.finditer(re.escape(before + number) + r"(?!\d)", clause)
    }
    return entry(
        LAWS[cite][0],
        part(
            numbers=sorted(spots),
            signs=sorted(
                (m.start(), w) for w in masks for m in re.finditer(re.escape(w), clause)
            ),
            operations=sorted((clause.index(w), w, kind) for w, kind in operations),
        ),
        clause=clause,
        cite=cite,
        extra=extra,
    )


MK_NUMBERS = [
    ("year\n", "2", "label"),
    ("credit\n", "3", "label"),
    ("amount\n", "4", "label"),
    ("MK ", "2", "reference"),
    ("(", "2", "reference"),
    ("(", "3", "reference"),
    ("(", "4", "reference"),
]
QUARTER = ("quarter of", "multiply")
COMPARED = 'Is "quarter of" the contributions only the amount compared?'
CAPPED = 'Is the "up to a maximum" a cap on the amount?'
SHARE = "contributions * 0.25"
GROSSED_UP = (
    "increased by an amount that, after the tax deduction were made, would result in an"
    " amount equal to"
)
LAW_FILES = {
    TAX + "mb-11": (
        [
            law_entry(
                TAX + "mb-11",
                627,
                952,
                [("total of", "by_review"), ("−", "subtract"), ("÷", "divide")],
                numbers=[("income\n", "2", "label"), ("(", "1", "reference")],
                extra=['Does "total of" take in each amount of subsection (1)?'],
            ),
            law_entry(
                TAX + "mb-11",
                953,
                1099,
                [("total of", "by_review")],
                numbers=[("formula ", "3", "label")],
                extra=['Does "total of" take in each amount of subsection (1)?'],
            ),
        ],
        {
            "amounts": (
                "passive + royalty + rent + beneficiary + attributed + listed",
                [(953, 1099)],
            ),
            "included": (
                "if amounts > 500: (amounts - 500) / caregivers else: 0",
                [(627, 952)],
            ),
        },
        [
            (
                dict(
                    passive=300,
                    royalty=100,
                    rent=200,
                    beneficiary=50,
                    attributed=150,
                    listed=100,
                    caregivers=2,
                ),
                dict(amounts=900, included=200),
            )
        ],
    ),
    TAX + "mc-1": (
        [
            law_entry(
                TAX + "mc-1",
                260,
                973,
                [("made up of", "add")],
                numbers=[("credits\n", "2", "label")]
                + [
                    (act + " ", number, "reference")
                    for act, number in (
                        ("MD", "3"),
                        ("MD", "4"),
                        ("MD", "10"),
                        ("MZ", "1"),
                        ("MD", "11"),
                        ("MD", "12"),
                        ("ME", "1"),
                        ("MG", "1"),
                    )
                ],
                extra=["Does the total take in all five credits, (a) to (e)?"],
            ),
            law_entry(TAX + "mc-1", 974, 1334),
        ],
        {"credit": ("family + work + parental + minimum + start", [(260, 973)])},
        [
            (
                dict(family=10, work=20, parental=30, minimum=40, start=50),
                dict(credit=150),
            )
        ],
    ),
    TAX + "mk-4": (
        [
            law_entry(
                TAX + "mk-4",
                161,
                425,
                [QUARTER, ("up to a maximum", "by_review")],
                numbers=MK_NUMBERS,
                extra=[CAPPED],
            ),
            law_entry(TAX + "mk-4", 426, 811, [QUARTER], numbers=MK_NUMBERS),
            law_entry(
                TAX + "mk-4",
                812,
                1043,
                [("quarter of", "by_review")],
                numbers=MK_NUMBERS,
                extra=[COMPARED],
            ),
            law_entry(
                TAX + "mk-4",
                1044,
                1197,
                [("×", "multiply"), ("÷", "divide")],
                numbers=MK_NUMBERS,
            ),
        ],
        {
            "full": (f"min({SHARE}, 260.72)", [(161, 425)]),
            "limit": ("260.72 * days / 365", [(1044, 1197)]),
            "credit": (
                f"if {SHARE} <= limit: {SHARE} else: limit",
                [(426, 811), (812, 1043)],
            ),
        },
        [
            (
                dict(contributions=paid, days=days),
                dict(
                    full=min(paid / 4, 260.72),
                    limit=260.72 * days / 365,
                    credit=min(paid / 4, 260.72 * days / 365),
                ),
            )
            for paid, days in (
                (400, 300),
                (2000, 300),
                (4 * 260.72 * 300 / 365, 300),
                (1042.88, 365),
                (5000, 365),
            )
        ],
    ),
    TAX + "md-2": (
        [
            law_entry(
                TAX + "md-2",
                932,
                1303,
                [("−", "subtract"), ("×", "multiply"), ("÷", "divide")],
                masks=["reduce"],
                numbers=[
                    ("credit\n", "3", "label"),
                    ("(", "2", "reference"),
                    ("(", "3", "reference"),
                    ("MD ", "1", "reference"),
                    ("MD ", "16", "reference"),
                ],
            ),
            law_entry(TAX + "md-2", 1304, 1743),
        ],
        {"applied": ("(amount - used) * 365 / 70", [(932, 1303)])},
        [(dict(amount=100, used=30), dict(applied=365))],
    ),
    STUDENT + "78": (
        [
            law_entry(
                STUDENT + "78",
                222,
                541,
                [("×", "multiply")],
                masks=["-"],
                numbers=[("", "2", "label")],
            )
        ],
        {"owed": ("rate * income", [(222, 541)])},
        [(dict(rate=0.12, income=50000), dict(owed=6000))],
    ),
    SOCIAL + "section/350": (
        [
            law_entry(SOCIAL + "section/350", 108, 385),
            law_entry(
                SOCIAL + "section/350",
                386,
                721,
                [(GROSSED_UP, "by_review")],
                numbers=[("", "3", "label")],
                extra=[f'Is the payment "{GROSSED_UP}"?'],
            ),
        ],
        {"tax": ("payment * rate / (1 - rate)", [(386, 721)])},
        [(dict(payment=80, rate=0.2), dict(tax=20))],
    ),
}


@pytest.mark.parametrize("cite", LAW_FILES)
def test_a_file_for_a_stored_law(monkeypatch, cite):
    rows, formulas, cases = LAW_FILES[cite]
    text, marks = LAWS[cite]
    rules = [
        rule(name, formula, *(text[a:b] for a, b in spans), cite=cite)
        for name, (formula, spans) in formulas.items()
    ]
    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=cite)),
            rules=rules,
        ),
        allow_unicode=True,
    )
    prefix = sc._rulespec_target_base(cite) + "#"
    cases = [
        dict(
            name=f"case {n}",
            period="2026",
            input={prefix + "input." + k: v for k, v in inputs.items()},
            output={prefix + k: v for k, v in outputs.items()},
        )
        for n, (inputs, outputs) in enumerate(cases)
    ]
    install(monkeypatch)
    assert formula_issues(analyze(cite, text, content, cases, marks).issues)
    install(monkeypatch, *rows)
    assert not formula_issues(analyze(cite, text, content, cases, marks).issues)
