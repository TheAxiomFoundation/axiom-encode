"""Marked New Zealand lists.

The law text of section 65 is real. The fixture holds the encoder's own draft for it,
which the check refused. Every other module is made up.
"""

import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import marked_list_witness as ml
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import PublisherSpans

ROW = "nz/statute/act/public/2018/0032/section/65"
MODULE = "nz:statutes/act/public/2018/0032/section/65"
BODY = """1
A person ( P ) is entitled to an accommodation supplement if—
a
P has accommodation costs; and
b
P meets the assets requirement (as set out in regulations made under section 423 ); and
c
P is not excluded on either of the following grounds:
i
the social housing exclusion:
ii
the other funding exclusion."""
COSTS, ASSETS, HOUSING, FUNDING = NAMES = (
    "has_accommodation_costs",
    "meets_assets_requirement_under_section_423",
    "social_housing_exclusion_applies",
    "other_funding_exclusion_applies",
)
MET = dict(zip(NAMES, (True, True, False, False)))
FORMULA = f"{COSTS}\nand {ASSETS}\nand not {HOUSING}\nand not {FUNDING}"
OR_BODY = """1
A person is entitled to an accommodation supplement if—
a
P has accommodation costs; or
b
P meets the assets requirement."""
RULE = "accommodation_supplement_entitlement"
QUOTE = BODY.splitlines()[1]


def labels(body):
    return tuple(m.span() for m in re.finditer(r"(?m)^\w+$", body))


def rule(formula=FORMULA, *, name=RULE, quote=None, citation=ROW, dtype="Judgment"):
    versions = formula if isinstance(formula, dict) else {"2020-01-01": formula}
    atoms = [
        {
            "path": f"versions[{index}].formula",
            "kind": "formula",
            "source": {"corpus_citation_path": citation, "excerpt": quote},
        }
        for index in range(len(versions))
        if quote
    ]
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": dtype,
        "period": "Day",
        "source": f"{ROW}(1)",
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [
            {"effective_from": start, "formula": text}
            for start, text in versions.items()
        ],
    }


def case(facts, result, *, day="2026-04-01", name=RULE):
    return {
        "name": f"case_{day}_{'_'.join(str(int(v)) for v in facts.values())}",
        "period": {"period_kind": "custom", "name": "day", "start": day, "end": day},
        "input": {f"{MODULE}#input.{key}": value for key, value in facts.items()},
        "output": {f"{MODULE}#{name}": "holds" if result else "not_holds"},
    }


def pairs(met=MET, *, skip=(), join=all, day="2026-04-01", name=RULE):
    """The base case, then one case for each fact with only that fact changed."""
    base = {k: v is (join is all) for k, v in met.items()}
    cases = [case(base, join is all, day=day, name=name)]
    for fact in met:
        if fact not in skip:
            changed = {k: v ^ (k == fact) for k, v in base.items()}
            cases.append(case(changed, join is any, day=day, name=name))
    return cases


def check(
    body=BODY, rules=None, cases=None, *, spans="right", citation=ROW, inputs=MET
):
    opening = body.splitlines()[1]
    marked = labels(body)
    marks = {
        "right": PublisherSpans(citation, body, marked, marked),
        "foreign": PublisherSpans(
            citation, body.replace("P has", "Q has"), marked, marked
        ),
        "partial": PublisherSpans(citation, body, marked, marked[:-1]),
        "absent": None,
    }[spans]
    module = {
        "format": "rulespec/v1",
        "inputs": [
            {"name": n, "entity": "Person", "dtype": "Boolean", "period": "Day"}
            for n in inputs
        ],
        "rules": rules or [rule(quote=opening)],
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        body,
        corpus_citation_path=citation,
        publisher_spans=marks,
        test_cases=cases or pairs(),
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return [
        str(issue)
        for issue in issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


DRAFT = Path(__file__).parent / "fixtures/nz-social-security-act-2018-section-65"


def _refusals(marks):
    """The draft's findings that refuse it, so without the advisory one."""
    issues = sc.analyze_complete_source_unit(
        (DRAFT / "candidate.yaml").read_text(),
        (DRAFT / "source.txt").read_text(),
        corpus_citation_path=ROW,
        publisher_spans=marks,
        test_cases=yaml.safe_load((DRAFT / "candidate.test.yaml").read_text()),
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    advisory = sc.CHECK_SOURCE_EXPLICIT_CONDITIONS_COLLAPSED
    assert advisory.enforcement == "advisory"
    return [str(i) for i in issues if i.check != advisory.id]


def test_the_refused_draft_of_section_65_passes_with_the_marks():
    assert (DRAFT / "source.txt").read_text().strip() == BODY
    marks = PublisherSpans(ROW, BODY, labels(BODY), labels(BODY))
    assert _refusals(marks) == []
    (finding,) = _refusals(None)
    assert "paired positive/blocking cases" in finding


def test_section_65_passes():
    assert check() == []


def test_a_boolean_rule_with_plain_values_passes():
    plain = [
        {
            **c,
            "input": {k.rsplit(".", 1)[-1]: v for k, v in c["input"].items()},
            "output": {RULE: v == "holds" for v in c["output"].values()},
        }
        for c in pairs()
    ]
    assert check(rules=[rule(quote=QUOTE, dtype="Boolean")], cases=plain) == []


@pytest.mark.parametrize("spans", ["absent", "foreign", "partial"])
def test_marks_must_belong_to_the_whole_row(spans):
    (finding,) = check(spans=spans)
    assert "only introduces a list" not in finding


@pytest.mark.parametrize("fact", NAMES)
def test_every_item_needs_its_pair(fact):
    (finding,) = check(cases=pairs(skip=[fact]))
    item = {
        COSTS: "p has accommodation costs",
        ASSETS: "p meets the assets requirement (as set out",
        HOUSING: "the social housing exclusion",
        FUNDING: "the other funding exclusion",
    }[fact]
    assert f"`{item}" in finding.split("Still without a pair of cases:")[1]


@pytest.mark.parametrize(
    "formula",
    [
        FORMULA.replace("and", "or"),
        FORMULA.replace(f"not {HOUSING}", HOUSING),
        FORMULA.replace(f"\nand not {FUNDING}", ""),
        f"{FORMULA}\nand is_resident",
        f"({FORMULA}) or override",
        f"({FORMULA}) or (not {COSTS} and not {ASSETS})",
        f"{COSTS} and {ASSETS} and (not {HOUSING} or not {FUNDING})",
        FORMULA.replace(COSTS, "holds(has_accommodation_costs)"),
        f"{FORMULA}\nand 1 > 2",
    ],
    ids="or turned dropped extra override corner nested call constant".split(),
)
def test_the_formula_is_the_list(formula):
    # The cases follow the right rule, so only the formula is wrong.
    assert check(rules=[rule(formula, quote=QUOTE)])


@pytest.mark.parametrize(
    "name",
    [
        "accommodation",
        "lacks_accommodation_costs",
        "no_accommodation_costs",
        "has_not_accommodation_costs",
        "has_accommodation_costs_and_income",
        "condition_a_met",
        "accommodation_costs_met",
        "applicant_has_accommodation_costs",
        "accommodation_costs_excluded",
        "has_accommodation_costs_excluded",
    ],
)
def test_an_input_is_named_after_its_whole_item(name):
    met = {name if k == COSTS else k: v for k, v in MET.items()}
    cases = pairs(met)
    assert check(
        rules=[rule(FORMULA.replace(COSTS, name), quote=QUOTE)], cases=cases, inputs=met
    )


@pytest.mark.parametrize(
    ("line", "name", "met"),
    [
        ("p is employed", "is_employed", True),
        ("p is not employed", "employed", None),
        ("p is not employed", "is_employed", None),
        ("p is not working because of illness", "is_working_because_of_illness", None),
        ("p is paid rent", "paid_rent", None),
        ("p is paid rent", "is_paid_rent", True),
        ("p acts as a parent", "acts_parent", None),
        ("p is not employed", "is_not_employed", True),
        ("p is employed", "is_not_employed", None),
        ("p is not employed without pay", "employed_without_pay", None),
        ("p lacks income", "income", None),
        ("p lacks income", "lacks_income", True),
        ("p has been married", "is_married", None),
        ("p has a dependent child", "is_dependent_child", None),
        ("p has a dependent child", "has_dependent_child", True),
        ("p has a dependent child", "dependent_child", None),
        ("p is to be married", "is_married", None),
        ("p is the parent of a person on leave", "is_parent_on_leave", None),
        ("p is the parent of a person on leave", "is_parent_of_person_on_leave", True),
        ("p is dependent on a person", "person_is_dependent_on_p", None),
        ("p is dependent on a person", "p_is_dependent_on_person", True),
        ("p has a person not living with p", "has_person_living_with_p", None),
        ("p has been married", "has_been_married", True),
        ("the parent supports the child", "child_supports_parent", None),
        ("p is a parent not living alone", "parent_living_alone", None),
        ("p is a parent not living alone", "is_not_a_parent_living_alone", None),
        ("p is a parent not living alone", "is_parent_not_living_alone", True),
        ("p's income is within the limit", "income_is_within_limit", True),
    ],
)
def test_direction(line, name, met):
    assert ml._met_value(name, line, line, False) is met
    if met is not None:
        assert ml._met_value(name, line, line, True) is not met


@pytest.mark.parametrize(
    ("line", "name", "fits"),
    [
        ("the housing exclusion", "housing_exclusion", True),
        ("the housing exclusion", "housing_exclusion_applies", True),
        ("the housing exclusion", "excluded_by_housing_exclusion", True),
        ("the housing exclusion applies", "housing_exclusion_applies", True),
        ("the housing exclusion", "housing_exclusion_excluded", False),
        ("the housing exclusion", "excluded_housing_exclusion", False),
        ("the housing exclusion", "housing_exclusion_applies_by", False),
        ("p is a member of a family", "is_member_of_excluded_family", False),
    ],
)
def test_a_ground_may_only_be_said_to_apply(line, name, fits):
    assert ml._met_value(name, line, line, True) is (False if fits else None)
    if not line.endswith("applies") and name.endswith("applies"):
        assert ml._met_value(name, line, line, False) is None


@pytest.mark.parametrize(
    "word", "of to in on for has have be person p is are not".split()
)
def test_a_name_leaves_out_no_small_word_but_an_article(word):
    line = f"p acts {word} the income"
    assert ml._met_value(f"acts_{word}_income", line, line, False)
    assert ml._met_value("acts_income", line, line, False) is None


@pytest.mark.parametrize(
    "other",
    [
        rule(COSTS, name="entitled", quote=QUOTE),
        {**rule(COSTS, name="entitled"), "source": "nz/x"},
        rule("not amount_owed", name="entitled", quote=BODY.splitlines()[3]),
    ],
    ids=["same line", "same fact", "same row"],
)
def test_a_right_rule_beside_another_one_proves_nothing(other):
    assert check(rules=[rule(quote=QUOTE), other])


def _other(source, atom_source):
    """A rule that says something else, whatever the list says."""
    other = rule("was_asked", name="entitled", quote="Some words", citation="nz/x")
    other["source"] = source
    other["metadata"]["proof"]["atoms"][0]["source"] = atom_source
    return other


@pytest.mark.parametrize(
    "other",
    [
        _other("nz/x", {"corpus_citation_path": ROW, "quote": QUOTE}),
        _other("nz/x", {"corpus_citation_path": ROW}),
        _other(f"{ROW}(1)", {"corpus_citation_path": "nz/x", "excerpt": "Some words"}),
        _other(
            "Social Security Act 2018, section 65(1)",
            {"corpus_citation_path": "nz/x", "excerpt": "Some words"},
        ),
        _other("SSA 2018, s65(1)", {"corpus_citation_path": "nz/x"}),
        _other("SSA 2018, sections 64 to 66", {"corpus_citation_path": "nz/x"}),
        _other("SSA 2018, ss 65-66", {"corpus_citation_path": "nz/x"}),
    ],
    ids="quote_field no_text source_field source_in_words short range hyphen".split(),
)
def test_every_way_to_cite_the_row_counts(other):
    assert check(rules=[rule(quote=QUOTE), other])


def test_a_proof_of_one_version_counts_as_a_citation():
    other = _other("nz/x", {"corpus_citation_path": "nz/x", "excerpt": "Some words"})
    assert check(rules=[rule(quote=QUOTE), other]) == []
    other["versions"][0]["proof"] = rule(quote=QUOTE)["metadata"]["proof"]
    assert check(rules=[rule(quote=QUOTE), other])


def test_the_number_of_another_section_is_no_citation():
    elsewhere = {"corpus_citation_path": "nz/x", "excerpt": "Some words"}
    for source in (
        "Social Security Act 2018, section 66(65)",
        "nz/x/65a",
        "s 165",
        "sections 66 to 68",
        "sections 60 to 64",
    ):
        other = _other(source, elsewhere)
        assert check(rules=[rule(quote=QUOTE), other]) == []


def test_the_number_of_a_section_with_letters_in_words():
    row = "nz/statute/act/public/2007/0097/section/mg-3"
    assert ml._cites({"source": "Income Tax Act 2007, MG 3(1)"}, row)
    assert not ml._cites({"source": "Income Tax Act 2007, MG 31"}, row)


def test_a_rule_that_uses_the_proven_rule_is_fine():
    other = rule(
        f"{RULE} and claim_was_made", name="payable", quote="A claim", citation="nz/x"
    )
    other["source"] = "nz/x"
    assert check(rules=[rule(quote=QUOTE), other]) == []


@pytest.mark.parametrize(
    "name",
    [
        "accommodation_supplement_refused",
        "ineligible_for_accommodation_supplement",
        "not_entitled_to_accommodation_supplement",
        "accommodation_supplement_entitlement_refused",
        "accommodation_entitlement",
        "supplement_accommodation_entitlement",
        "accommodation_supplement",
    ],
)
def test_the_output_says_what_the_line_gives(name):
    assert check(rules=[rule(quote=QUOTE, name=name)], cases=pairs(name=name))


def test_the_output_leaves_out_no_word_of_what_the_line_gives():
    for given, name in (
        ("a child disability allowance", "disability_allowance_entitlement"),
        ("a non-taxable grant", "taxable_grant_entitlement"),
        ("refuse the payment", "payment_entitlement"),
    ):
        line = f"A person is entitled to {given} if—"
        assert ml._is_bare_opening(line)
        assert not ml._names_the_outcome(name, line)
    line = "A person is eligible for an orphan’s benefit if—"
    assert ml._names_the_outcome("eligible_for_orphans_benefit", line)


def test_the_finding_says_when_no_rule_is_the_list():
    met = {"accommodation_costs_exist" if k == COSTS else k: v for k, v in MET.items()}
    formula = FORMULA.replace(COSTS, "accommodation_costs_exist")
    (finding,) = check(rules=[rule(formula, quote=QUOTE)], cases=pairs(met), inputs=met)
    assert "No rule here does that yet" in finding
    assert "Still without a pair" not in finding


def test_the_rule_quotes_the_opening_line():
    assert check(rules=[rule(quote=BODY.splitlines()[3])])


@pytest.mark.parametrize(
    "change",
    [
        {"path": "versions[0].effective_from"},
        {"source": {"corpus_citation_path": "nz/x", "excerpt": QUOTE}},
        {"source": {"corpus_citation_path": ROW, "excerpt": f"{QUOTE} or P asks"}},
    ],
    ids=["other field", "other row", "other text"],
)
def test_the_quote_is_from_this_row_and_for_the_formula(change):
    right = rule(quote=QUOTE)
    items = rule(quote=BODY.splitlines()[3])["metadata"]["proof"]["atoms"]
    right["metadata"]["proof"]["atoms"] += items
    assert check(rules=[right]) == []
    right["metadata"]["proof"]["atoms"][0].update(change)
    assert check(rules=[right])


@pytest.mark.parametrize(
    "change",
    [{"kind": "derived_relation"}, {"dtype": "Money"}, {"entity": "Household"}],
)
def test_only_a_yes_or_no_derived_rule_about_a_person_counts(change):
    assert check(rules=[{**rule(quote=QUOTE), **change}])


def test_an_odd_file_gets_the_same_finding():
    other = _other("nz/x", {"corpus_citation_path": "nz/x"})
    assert check(rules=[rule(quote=QUOTE), {**other, "versions": 5}])
    assert check(rules=[{**rule(quote=QUOTE), "versions": ["x"]}])
    assert check(cases=[{k: v for k, v in c.items() if k != "period"} for c in pairs()])


def test_pairs_of_two_rules_do_not_add_up():
    name = "entitled_to_accommodation_supplement"
    first, second = pairs(skip=NAMES[:2]), pairs(skip=NAMES[2:], name=name)
    assert check(
        rules=[rule(quote=QUOTE), rule(name=name, quote=QUOTE)],
        cases=first + second,
    )


@pytest.mark.parametrize("first", [FORMULA, COSTS], ids=["same", "other"])
def test_a_rule_with_two_versions_is_not_read(first):
    versions = {"2020-01-01": first, "2026-01-01": FORMULA}
    (finding,) = check(rules=[rule(versions, quote=QUOTE)])
    assert "one yes-or-no rule with one version" in finding


def test_a_case_before_the_rule_starts_shows_nothing():
    assert check(cases=pairs(day="2019-04-01"))


def test_an_or_list():
    met = {COSTS: True, "meets_assets_requirement": True}
    good = f"{COSTS} or meets_assets_requirement"
    quote = OR_BODY.splitlines()[1]

    def run(formula, cases):
        return check(OR_BODY, [rule(formula, quote=quote)], cases, inputs=met)

    assert run(good, pairs(met, join=any)) == []
    assert run(good.replace("or", "and"), pairs(met, join=all))
    assert run(good, pairs(met, join=any, skip=["meets_assets_requirement"]))


def test_the_same_words_in_a_united_states_row():
    row = "us/statute/26/65"
    assert check(rules=[rule(quote=QUOTE, citation=row)], citation=row)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("A person ( P )", "A resident"),
        ("A person ( P )", "If resident, a person"),
        ("A person ( P )", "A person aged 65"),
        ("A person ( P )", "A person who is resident"),
        ("is entitled", "is not entitled"),
        ("is entitled", "in New Zealand is entitled"),
        ("supplement if", "supplement, on application, if"),
        ("supplement if", "supplement for two weeks if"),
        ("supplement if", "supplement for each week if"),
        ("supplement if", "supplement for a dependent child if"),
        ("supplement if", "supplement once if"),
        ("supplement if", "supplement or other benefit if"),
        ("an accommodation", "one accommodation"),
        ("is entitled", "is ineligible"),
        ("is entitled", "ceases to be entitled"),
        ("is entitled to", "cannot be granted"),
        ("is entitled to", "is liable to repay"),
        ("is entitled", "is otherwise entitled"),
        ("is entitled", "receiving a benefit is entitled"),
        ("is entitled", "outside New Zealand is entitled"),
        ("P has accommodation costs", "P has costs but is not a tenant"),
        (
            "as set out in regulations made under section 423",
            "as defined in section 4 excluding costs",
        ),
        ("supplement if", "supplement subject to section 9 if"),
        ("exclusion.", "exclusion.\nThe applicant must be resident."),
        ("P has", "P is a resident and has"),
        ("P has", "P (if resident) has"),
        ("P has", "P (being a resident) has"),
        ("section 423 )", "section 423 or an exemption )"),
        ("P has", "P is aged 18 and has"),
        ("P has accommodation", "P has no accommodation"),
        ("P has accommodation costs", "P is of Māori descent"),
        ("P has accommodation costs", "P is in the charge of a carer"),
        ("P has accommodation costs", "P has a few dependants"),
        ("P has accommodation costs", "P has a little income"),
        ("P has accommodation costs", "P is without support"),
        ("P has accommodation costs", "P is a non-resident"),
        ("P has accommodation costs", "P is married & employed"),
        ("P has accommodation costs", "P’s income < P’s costs"),
        ("P has accommodation costs", "P is in category A"),
        ("P has accommodation costs", "P has never worked"),
        ("P has accommodation costs", "P has a partner (P)"),
        ("P has accommodation costs", "the person has accommodation costs"),
        ("A person ( P )", "An applicant"),
        ("\nb\n", "\nd\n"),
        ("costs; and", "costs; or"),
        ("; and", ";"),
        ("on either", "on both"),
        ("not excluded on either", "excluded on any"),
        ("on either of the following grounds", "on neither of the following grounds"),
        ("P is not excluded", "the applicant is not excluded"),
        ("P is not excluded", "a person is not excluded"),
        ("an accommodation supplement", "a class A payment"),
        ("an accommodation supplement", "an exception payment"),
        ("P has accommodation costs", "P is a person"),
        ("exclusion.", "exclusion"),
        ("the social housing exclusion:\nii\n", ""),
        (
            "the other funding exclusion.",
            "P is not excluded on either of the following grounds:\n"
            "i\nthe third exclusion:\nii\nthe fourth exclusion.",
        ),
    ],
)
def test_other_texts_are_not_read_as_a_list(old, new):
    body = BODY.replace(old, new)
    assert body != BODY
    assert ml._read(BODY, labels(BODY))
    assert ml._read(body, labels(body)) is None


@pytest.mark.parametrize(
    "what", ["an orphan’s benefit", "jobseeker support", "the supplement"]
)
def test_other_payments_are_read(what):
    body = BODY.replace("an accommodation supplement", what)
    assert body != BODY and ml._read(body, labels(body))


def test_the_person_is_the_one_of_the_line():
    body = OR_BODY.replace("A person", "P")
    assert ml._read(body, labels(body))
    body = OR_BODY.replace("P ", "the person ")
    assert ml._read(body, labels(body))
    body = body.replace("A person", "An applicant")
    assert ml._read(body, labels(body)) is None
    body = body.replace("the person", "the applicant")
    assert ml._read(body, labels(body))


def test_other_joins_are_not_read_as_a_list():
    first, second = "costs; or\nb", "exclusion:\nii"
    assert ml._read(OR_BODY, labels(OR_BODY))
    plain = OR_BODY.replace(first, "costs;\nb")
    grounds = BODY.replace(second, "exclusion; and\nii")
    either = BODY.replace("; and", "; or")
    for body in (plain, grounds, either):
        assert body not in (BODY, OR_BODY)
        assert ml._read(body, labels(body)) is None


def test_a_ninth_letter_could_open_a_new_level():
    facts = "employed married insured registered enrolled licensed present certified trained".split()
    body = f"1\n{QUOTE}\n" + "; and\n".join(
        f"{letter}\nP is {fact}" for letter, fact in zip("abcdefghi", facts)
    )
    eight = body[: body.index("; and\ni\n")] + "."
    assert ml._read(eight, labels(eight))
    assert ml._read(body + ".", labels(body + ".")) is None
    grounds = BODY[BODY.index("P is not excluded") :]
    seventh, eighth = (
        body[: body.index(f"\n{letter}\n")] + f"\n{letter}\n{grounds}"
        for letter in "gh"
    )
    assert ml._read(seventh, labels(seventh))
    assert ml._read(eighth, labels(eighth)) is None


def test_a_list_holds_at_most_ten_facts():
    words = "social travel student health carer visitor foster respite rural".split()
    grounds = ":\n".join(
        f"{number}\nthe {word} exclusion" for number, word in zip(ml._ROMAN, words)
    )
    eleven = BODY[: BODY.index("i\nthe social")] + grounds + "."
    ten = eleven[: eleven.index(":\nix\n")] + "."
    assert ml._read(ten, labels(ten))
    assert ml._read(eleven, labels(eleven)) is None


@pytest.mark.parametrize("change", ["relaxed", "bounds", "path", "none", "reserved"])
def test_the_check_must_agree_with_the_marks(monkeypatch, change):
    prove = ml.proven_openings

    def altered(marks, missing, branches, rules, asserted, witnesses, candidates, out):
        last = branches[-1]
        if change == "relaxed":
            witnesses = {replace(w, relaxed_pair=True) for w in witnesses}
        elif change == "bounds":
            branches = (*branches[:-1], replace(last, end=last.end - 1))
        elif change == "path":
            branches = (*branches[:-1], replace(last, path=("z",)))
        elif change == "none":
            branches = ()
        else:
            taken = {w for w in witnesses if w.selector_name == ASSETS}
            candidates = {**candidates, last: taken}
        return prove(
            marks, missing, branches, rules, asserted, witnesses, candidates, out
        )

    monkeypatch.setattr(ml, "proven_openings", altered)
    assert check()
