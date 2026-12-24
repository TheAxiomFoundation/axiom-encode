"""All law texts and module fixtures here are made up for these tests."""

import json

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITE = "us/statute/99/777/a"
WORDS = [["blue", "gain"]]
CLASS = "25 percent gain"
REPLACE = "below 25 percent"
AS_IF = "as if the levy had not been enacted"
JOINT = "If there is blue gain"
KINDS = {
    CLASS: "names_a_class",
    REPLACE: "replaced_wording",
    AS_IF: "hypothetical",
    JOINT: "joint_condition",
}
LAW = {
    "citation_path": "us/statute/99/888",
    "excerpt": "use blue gain",
    "from": "2020-01-01",
    "to": "2025-12-31",
}


def entry(text, phrase=CLASS):
    row = dict(
        citation_path=CITE,
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        reading=KINDS[phrase],
        operand_words=WORDS,
        reason="Synthetic",
        not_examined=["meaning"],
        reviewer_must_verify=["meaning"],
        author="A",
        reviewer="Model B",
        reviewed_at="2026-01-01",
        review_evidence="docs/validator-checks.md",
    )
    if phrase == REPLACE:
        row["replaced_by"] = LAW
    if phrase == JOINT:
        row["pair"] = dict(facts=WORDS, consequences=[["net", "cost"]], effect="raises")
    return row


def test_registry():
    """The committed list loads strictly: a pending or broken entry fails here."""
    path = rr.Path(rr.__file__).with_name("data") / "reviewed_readings.jsonl"
    assert rr.load() == rr.parse(path.read_text("utf8"))


def test_unavailable(monkeypatch):
    def missing():
        raise OSError

    monkeypatch.setattr(rr, "load", missing)
    assert not rr.lookup(CITE, CLASS)


@pytest.mark.parametrize(
    "change",
    [
        dict(extra=1),
        dict(reading="other"),
        dict(operand_words=[["gain"]]),
        dict(reviewer="A"),
        dict(review_evidence="missing.md"),
        dict(review_evidence="docs/../docs/validator-checks.md"),
        dict(reviewed_at="2999-01-01"),
        dict(operand_words=[]),
    ],
)
def test_invalid(change):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(CLASS) | change))


@pytest.mark.parametrize(
    "phrase,field,change",
    [
        (JOINT, "pair", dict(facts=[["net", "cost"]])),
        (JOINT, "pair", dict(effect="moves")),
        (REPLACE, "replaced_by", {"from": "2020"}),
        (REPLACE, "replaced_by", {"to": "2019-12-31"}),
    ],
)
def test_invalid_extra(phrase, field, change):
    row = entry(phrase, phrase)
    rr.parse(json.dumps(row))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row | {field: row[field] | change}))


def test_operand_name_holds_every_word(monkeypatch):
    text, payload, cases = candidate(CLASS)
    assert findings(monkeypatch, text, payload, cases, entry(text)) == ()
    row = entry(text) | dict(operand_words=[["blue", "gain", "class"]])
    assert "matching blue gain class" in str(
        findings(monkeypatch, text, payload, cases, row)
    )


def test_version_after_the_replacement(monkeypatch):
    text, payload, cases = candidate(REPLACE)
    payload["rules"][0]["versions"][0]["effective_to"] = "2026-12-31"
    assert LAW["citation_path"] in str(
        findings(monkeypatch, text, payload, cases, entry(text, REPLACE))
    )


def test_an_installed_package_refuses_blank_evidence(monkeypatch):
    # It holds no review file, so it can only check the name.
    monkeypatch.setattr(rr, "in_checkout", lambda: False)
    assert rr.parse(json.dumps(entry(CLASS) | dict(review_evidence="docs/x.md")))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(CLASS) | dict(review_evidence=" ")))


def test_duplicate():
    with pytest.raises(ValueError):
        rr.parse("\n".join([json.dumps(entry(CLASS))] * 2))


@pytest.mark.parametrize(
    "cite,text,start",
    [
        (CITE, CLASS + ".", 0),
        (CITE + "b", CLASS, 0),
        (CITE[:-2], CLASS, 0),
        (CITE + "/i", CLASS, 0),
        ("", CLASS, 0),
        (CITE, CLASS, 1),
    ],
)
def test_binding(monkeypatch, cite, text, start):
    monkeypatch.setattr(rr, "load", lambda: [entry(CLASS) | dict(physical_start=start)])
    assert not rr.lookup(cite, text)


def candidate(phrase, tail=""):
    text = (
        f"{phrase}, the award equals blue gain."
        if phrase == JOINT
        else f"The award equals blue gain plus net cost for {phrase}{tail}."
    )

    def atom(cite, excerpt):
        return dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=excerpt),
        )

    atoms = [atom(CITE, text), atom(LAW["citation_path"], LAW["excerpt"])]
    rule = dict(
        name="award",
        kind="derived",
        source="99 USC 777(a)",
        dtype="Money",
        entity="Person",
        period="Year",
        versions=[
            dict(
                formula="blue_gain + net_cost",
                effective_from="2020-01-01",
                effective_to="2025-12-31",
            )
        ],
        metadata=dict(proof=dict(atoms=atoms)),
    )
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            dict(name=n, dtype="Money", entity="Person", period="Year")
            for n in ("blue_gain", "net_cost", "other")
        ],
        "rules": [rule],
    }
    cases = [
        dict(
            period="2021",
            input=dict(blue_gain=i, net_cost=i if phrase == JOINT else 0, other=0),
            output=dict(award=i * 2 if phrase == JOINT else i),
        )
        for i in (0, 10)
    ]
    return text, payload, cases


def analyze(monkeypatch, phrase, change="", tail=""):
    text, payload, cases = candidate(phrase, tail)
    rule = payload["rules"][0]
    first, last = cases
    if change == "ignore":
        payload["inputs"].pop(0)
        for case in cases:
            del case["input"]["blue_gain"]
    if change in ("unused", "ignore", "wrong_rule", "parameter", "unchanged"):
        rule["versions"][0]["formula"] = "net_cost"
        last["input"]["net_cost"] = last["output"]["award"] = 10
        if change in ("unused", "wrong_rule", "parameter"):
            rule["versions"][0]["formula"] = "0"
            last["input"]["net_cost"] = last["output"]["award"] = 0
        if change == "wrong_rule":
            for case in cases:
                case["output"]["elsewhere"] = case["input"]["blue_gain"]
            payload["rules"].append(
                dict(
                    rule,
                    name="elsewhere",
                    source="Unrelated",
                    metadata={},
                    versions=[dict(formula="blue_gain")],
                )
            )
        if change == "parameter":
            payload["rules"].append(
                dict(
                    name="blue_gain_rate", kind="parameter", versions=[dict(value=0.25)]
                )
            )
        if change == "unchanged":
            rule["versions"][0]["formula"] = "blue_gain + net_cost"
            last["input"]["blue_gain"] = 0
    if change == "unread":
        rule["versions"][0]["formula"] = "net_cost"
        last["output"]["award"] = 10
    if change == "positive":
        first["input"]["blue_gain"] = first["output"]["award"] = 1
    if change == "other":
        last["input"]["other"] = 1
    if change == "equal":
        rule["versions"][0]["formula"] = "blue_gain - net_cost"
        last["output"]["award"] = 0
    if change in ("2019", "2026"):
        cases.append(dict(last, period=change))
    if change == "2022":
        last["period"] = change
    if change == "version":
        rule["versions"][0]["effective_from"] = "2019-01-01"
    if change == "cite":
        rule["metadata"]["proof"]["atoms"][1]["source"]["corpus_citation_path"] = CITE
    if change == "proof":
        rule["metadata"]["proof"]["atoms"].pop()
    if change == "quote":
        rule["metadata"]["proof"]["atoms"][1]["source"]["excerpt"] = "other"
    if change != "empty":
        monkeypatch.setattr(
            rr, "load", lambda: rr.parse(json.dumps(entry(text, phrase)))
        )
    return sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


@pytest.mark.parametrize("phrase", KINDS)
def test_pass(monkeypatch, phrase):
    assert analyze(monkeypatch, phrase) == ()


@pytest.mark.parametrize(
    "change", ["ignore", "unused", "wrong_rule", "unchanged", "parameter"]
)
def test_operand(monkeypatch, change):
    assert "matching blue gain" in str(analyze(monkeypatch, CLASS, change))


@pytest.mark.parametrize(
    "formula,awards,passes",
    [
        ("blue_gain + net_cost", [3, 17], True),
        ("max(blue_gain, net_cost)", [3, 10], True),
        ("net_cost + 0 * blue_gain", [3, 7], False),
        ("if blue_gain > 0: net_cost else: net_cost", [3, 7], False),
        # The other input hides the operand in both cases.
        ("max(blue_gain, 20 * net_cost)", [60, 140], False),
        # A limit that binds in neither case binds when the cases are mixed.
        ("min(net_cost, blue_gain + 5)", [3, 7], False),
        ("max(20 * net_cost, 10 * blue_gain)", [60, 140], False),
    ],
)
def test_other_inputs_may_move_with_an_input(monkeypatch, formula, awards, passes):
    text, payload, _cases = candidate(CLASS)
    payload["rules"][0]["versions"][0]["formula"] = formula
    cases = pair_of(
        (dict(blue_gain=0, net_cost=3, other=0), awards[:1]),
        (dict(blue_gain=10, net_cost=7, other=0), awards[1:]),
        "award",
    )
    found = str(findings(monkeypatch, text, payload, cases, entry(text)))
    assert ("matching blue gain" not in found) is passes


@pytest.mark.parametrize(
    "change", ["2019", "2026", "version", "proof", "quote", "cite"]
)
def test_replacement(monkeypatch, change):
    assert LAW["citation_path"] in str(analyze(monkeypatch, REPLACE, change))


@pytest.mark.parametrize("change", ["positive", "other", "equal", "2022", "unread"])
def test_joint(monkeypatch, change):
    assert "matching blue gain" in str(analyze(monkeypatch, JOINT, change))


def test_second_condition(monkeypatch):
    assert any(
        i.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        for i in analyze(monkeypatch, AS_IF, tail=" if eligible")
    )


def test_empty(monkeypatch):
    assert [i.check for i in analyze(monkeypatch, CLASS, "empty")] == [
        sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id,
        sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id,
    ]


@pytest.mark.parametrize(
    "tail,check",
    [
        (". The award is below 25 percent", "boundary-unexercised"),
        (" and 25 percent of net cost", "formula-branch-unwitnessed"),
        (". The award includes " + CLASS, "value-unnamed"),
    ],
)
def test_other_number(monkeypatch, tail, check):
    assert any(
        i.check.endswith("/" + check) for i in analyze(monkeypatch, CLASS, tail=tail)
    )


def test_inventory(monkeypatch):
    text = CLASS + " and " + CLASS
    monkeypatch.setattr(rr, "load", lambda: [entry(text)])
    items = sc.complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=CITE,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
    )
    assert [i.start for i in items] == [text.rindex("25")]


def test_pending(monkeypatch):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(ValueError):
        rr.parse(
            json.dumps(
                entry(CLASS)
                | dict(reviewer=rr.registry.PENDING_REVIEWER, reviewed_at=None)
            )
        )


@pytest.mark.parametrize("imported", [False, True])
def test_computed_operand(imported):
    from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport

    text, payload, cases = candidate(CLASS)
    rule = payload["rules"][0]
    gain = dict(rule, name="blue_gain", versions=[dict(formula="other")])
    rules = {"award": rule}
    for c in cases:
        c["input"]["other"] = c["input"].pop("blue_gain")
    inputs = {"other", "net_cost"}
    if imported:
        content = json.dumps(
            {"format": "rulespec/v1", "rules": [gain], "inputs": [{"name": "other"}]}
        )
        uri = "test#blue_gain"
        binding = ResolvedImportedExport(
            uri, None, "blue_gain", "", None, rr.text_sha256(content), content, (uri,)
        )
        rules = rr.with_exports(sc, rules, [binding], inputs)
    else:
        rules["blue_gain"] = gain
    assert rr.witness(entry(text), {"award": rule}, rules, cases, inputs, {})
    assert (
        rr.witness(
            entry(text) | dict(operand_words=[["net", "cost"]]),
            {"award": rule},
            rules,
            cases,
            inputs,
            {},
        )
        is False
    )


def pair_of(first, last, *outputs):
    return [
        dict(period="2021", input=dict(i), output=dict(zip(outputs, o)))
        for i, o in (first, last)
    ]


def findings(monkeypatch, text, payload, cases, row):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row) if row else ""))
    return sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def joint_unit(formula, text="If there is blue gain, the award equals the net cost."):
    _text, payload, _cases = candidate(JOINT)
    rule = payload["rules"][0]
    rule["versions"][0]["formula"] = formula
    rule["metadata"]["proof"]["atoms"] = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=CITE, excerpt=text),
        )
    ]
    return text, payload


@pytest.mark.parametrize(
    "formula,off,on",
    [
        ("if blue_gain > 0: net_cost else: net_cost", 3, 10),
        ("net_cost + blue_gain * 0", 3, 10),
        ("if blue_gain > 0: 0 else: net_cost", 3, 0),
    ],
)
def test_joint_fact_must_move_the_result(monkeypatch, formula, off, on):
    text, payload = joint_unit(formula)
    cases = pair_of(
        (dict(blue_gain=0, net_cost=3, other=0), [off]),
        (dict(blue_gain=10, net_cost=10, other=0), [on]),
        "award",
    )
    assert "matching blue gain" in str(
        findings(monkeypatch, text, payload, cases, entry(text, JOINT))
    )


def test_joint_fact_that_is_read_must_be_present(monkeypatch):
    text, payload = joint_unit("if blue_gain < 0: net_cost else: 0")
    payload["inputs"].append(dict(payload["inputs"][0], name="old_blue_gain"))
    cases = pair_of(
        (dict(blue_gain=0, old_blue_gain=0, net_cost=3, other=0), [0]),
        (dict(blue_gain=-5, old_blue_gain=5, net_cost=10, other=0), [10]),
        "award",
    )
    assert "matching blue gain" in str(
        findings(monkeypatch, text, payload, cases, entry(text, JOINT))
    )


@pytest.mark.parametrize(
    "effect,old,off,passes",
    [
        ("lowers", 0, 3, True),
        ("raises", 0, 3, False),
        # A fact stays present on the side without the facts.
        ("lowers", 5, 3, False),
        # The assertion disagrees with the module.
        ("lowers", 0, 4, False),
    ],
)
def test_joint_facts_that_lower_the_result(monkeypatch, effect, old, off, passes):
    text, payload = joint_unit(
        "if blue_gain > 0: net_cost - other else: net_cost",
        "If there is blue gain, the award equals the net cost less the other cost.",
    )
    payload["inputs"].append(dict(payload["inputs"][0], name="old_blue_gain"))
    cases = pair_of(
        (dict(blue_gain=0, old_blue_gain=old, net_cost=3, other=2), [off]),
        (dict(blue_gain=10, old_blue_gain=old, net_cost=10, other=2), [8]),
        "award",
    )
    row = entry(text, JOINT)
    row["pair"]["effect"] = effect
    found = str(findings(monkeypatch, text, payload, cases, row))
    assert ("matching blue gain" not in found) is passes


def test_joint_right_module(monkeypatch):
    text, payload = joint_unit("if blue_gain > 0: net_cost else: 0")
    cases = pair_of(
        (dict(blue_gain=0, net_cost=3, other=0), [0]),
        (dict(blue_gain=10, net_cost=10, other=0), [10]),
        "award",
    )
    assert findings(monkeypatch, text, payload, cases, entry(text, JOINT)) == ()


@pytest.mark.parametrize(
    "formula,passes",
    [
        ("blue_gain + net_cost", True),
        ("total + net_cost + 0 * blue_gain", False),
        ("total + net_cost + blue_gain - blue_gain", False),
        (
            "if blue_gain > 0: total + net_cost else: total + net_cost",
            False,
        ),
    ],
)
def test_computed_operand_must_move_the_result(monkeypatch, formula, passes):
    text, payload, _cases = candidate(CLASS)
    rule = payload["rules"][0]
    rule["versions"][0]["formula"] = formula
    payload["inputs"] = [
        dict(name=n, dtype="Money", entity="Person", period="Year")
        for n in ("total", "red_gain", "net_cost")
    ]
    payload["rules"].append(
        dict(
            rule,
            name="blue_gain",
            source="Unrelated",
            metadata={},
            versions=[dict(rule["versions"][0], formula="total - red_gain")],
        )
    )
    cases = pair_of(
        (dict(total=100, red_gain=0, net_cost=0), [100, 100]),
        (dict(total=200, red_gain=0, net_cost=0), [200, 200]),
        "award",
        "blue_gain",
    )
    found = str(findings(monkeypatch, text, payload, cases, entry(text)))
    assert ("matching blue gain" not in found) is passes


def test_the_last_digit_of_a_division_moves_nothing(monkeypatch):
    """The operand cancels. A replay with the other divisor rounds differently."""
    text, payload, _cases = candidate(CLASS)
    formula = "net_cost / blue_gain * blue_gain"
    payload["rules"][0]["versions"][0]["formula"] = formula
    cases = pair_of(
        (dict(blue_gain=3, net_cost=7, other=0), [7]),
        (dict(blue_gain=1, net_cost=5, other=0), [5]),
        "award",
    )
    assert "matching blue gain" in str(
        findings(monkeypatch, text, payload, cases, entry(text))
    )


def test_the_operand_must_work_in_the_item_that_names_it(monkeypatch):
    """Item (A) names the bracket. Only item (B) uses it in the wrong module."""
    low = "10 percent of the income taxed at a rate below 25 percent"
    high = "5 percent of the gain above the low bracket"
    lead = "The levy equals the sum of\u2014"
    text = f"(1) {lead}\n\n(A) {low}; and\n\n(B) {high}."
    phrase = "taxed at a rate below 25 percent"
    row = entry(text + CLASS) | dict(
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        operand_words=[["low", "bracket"]],
    )

    def rule(name, formula, quotes, item, dtype="Money", kind="derived"):
        atoms = [
            dict(
                path="versions[0].formula",
                kind="formula",
                source=dict(corpus_citation_path=CITE, excerpt=quote),
            )
            for quote in quotes
        ]
        return dict(
            name=name,
            kind=kind,
            source="99 USC 777(a)(1)" + item,
            dtype=dtype,
            entity="Person",
            period="Year",
            versions=[dict(formula=formula, effective_from="2020-01-01")],
            metadata=dict(proof=dict(atoms=atoms)),
        )

    def missing(low_part):
        payload = {
            "format": "rulespec/v1",
            "inputs": [
                dict(name=n, dtype="Money", entity="Person", period="Year")
                for n in ("income", "gain", "low_bracket")
            ],
            "rules": [
                rule("low_rate", "0.10", [low], "(A)", "Rate", "parameter"),
                rule("gain_rate", "0.05", [high], "(B)", "Rate", "parameter"),
                rule("low_part", f"low_rate * {low_part}", [low], "(A)"),
                rule(
                    "gain_part", "gain_rate * max(0, gain - low_bracket)", [high], "(B)"
                ),
                rule("levy", "low_part + gain_part", [lead, low, high], ""),
            ],
        }
        cases = []
        for income, gain, bracket in (
            (1000, 500, 100),
            (1000, 500, 200),
            (1000, 0, 100),
            (0, 500, 100),
        ):
            used = income if low_part == "income" else min(income, bracket)
            parts = used / 10, max(0, gain - bracket) / 20
            cases.append(
                dict(
                    period="2021",
                    input=dict(income=income, gain=gain, low_bracket=bracket),
                    output=dict(low_part=parts[0], gain_part=parts[1], levy=sum(parts)),
                )
            )
        found = str(findings(monkeypatch, text, payload, cases, row))
        return "matching low bracket" in found

    assert not missing("min(income, low_bracket)")
    assert missing("income")


def test_words_before_the_first_paragraph_belong_to_the_unit(monkeypatch):
    lead = "If there is blue gain, the award equals the sum of\u2014"
    text = lead + "\n\n(1) the net cost; and\n\n(2) the red cost."
    _text, payload = joint_unit("if blue_gain > 0: net_cost + red_cost else: 0", lead)
    payload["inputs"].append(dict(payload["inputs"][0], name="red_cost"))
    cases = pair_of(
        (dict(blue_gain=0, net_cost=3, other=0, red_cost=1), [0]),
        (dict(blue_gain=10, net_cost=10, other=0, red_cost=1), [11]),
        "award",
    )
    with_entry = findings(monkeypatch, text, payload, cases, entry(text, JOINT))
    without = findings(monkeypatch, text, payload, cases, None)
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    assert pair in [getattr(i, "check", None) for i in without]
    assert pair not in [getattr(i, "check", None) for i in with_entry]


@pytest.mark.parametrize("both", [False, True])
def test_the_law_before_the_replacement_still_passes(monkeypatch, both):
    text = "The levy is 25 percent of the net cost."
    _text, payload = joint_unit("levy_rate * net_cost", text)
    rule = payload["rules"][0]
    old = dict(
        formula="levy_rate * net_cost",
        effective_from="2013-01-01",
        effective_to="2019-12-31",
    )
    new = dict(
        formula="blue_gain", effective_from="2020-01-01", effective_to="2025-12-31"
    )
    rule["versions"] = [old, new] if both else [old]
    payload["rules"].append(
        dict(
            name="levy_rate",
            kind="parameter",
            dtype="Rate",
            source="99 USC 777(a)",
            versions=[dict(formula="0.25", effective_from="2013-01-01")],
        )
    )
    cases = [
        dict(
            period="2016",
            input=dict(blue_gain=0, net_cost=c, other=0),
            output=dict(award=c / 4),
        )
        for c in (0, 100)
    ]
    row = entry(text + REPLACE, REPLACE) | dict(
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index("25 percent"),
        text="25 percent",
    )
    assert findings(monkeypatch, text, payload, cases, None) == ()
    assert findings(monkeypatch, text, payload, cases, row) == ()


def test_an_installed_package_keeps_the_list(monkeypatch, tmp_path):
    raw = json.dumps(entry(CLASS))
    monkeypatch.setattr(rr, "ROOT", tmp_path)
    assert len(rr.parse(raw)) == 1


def test_inventory_leaves_replaced_numbers_to_the_check(monkeypatch):
    text = "The levy is " + REPLACE + " of 40 percent."
    monkeypatch.setattr(rr, "load", lambda: [entry(text, REPLACE)])
    items = sc.complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=CITE,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
    )
    assert [i.start for i in items] == [text.index("40")]


LEAD = "The award equals the sum of\u2014"


def two_items(item):
    """A unit with items (A) and (B), and a maker of rules for its places."""
    text = f"(1) {LEAD}\n\n(A) {item}; and\n\n(B) the blue gain."
    _text, payload, _cases = candidate(CLASS)
    first = payload["rules"][0]

    def rule(name, formula, place, *quotes):
        cite = LAW["citation_path"] if place is None else CITE
        atoms = [
            dict(
                path="versions[0].formula",
                kind="formula",
                source=dict(corpus_citation_path=cite, excerpt=quote),
            )
            for quote in quotes
            if quote
        ]
        return dict(
            first,
            name=name,
            source="99 USC 888" if place is None else "99 USC 777(a)" + place,
            versions=[dict(formula=formula, effective_from="2020-01-01")],
            metadata=dict(proof=dict(atoms=atoms)),
        )

    return text, rule, payload


@pytest.mark.parametrize(
    "phrase,item,right",
    [
        (CLASS, "the net cost up to the 25 percent gain", "min(net_cost, blue_gain)"),
        (AS_IF, f"the net cost computed {AS_IF}", "blue_gain"),
        (JOINT, f"{JOINT}, the net cost", "if blue_gain > 0: net_cost else: 0"),
    ],
)
@pytest.mark.parametrize(
    "place,quote",
    [
        ("(1)(B)", "the blue gain."),
        # The whole unit, with and without a quote of item (B).
        ("", "the blue gain."),
        ("", None),
        # Another law only.
        (None, "the blue gain"),
    ],
)
@pytest.mark.parametrize("ignored", [False, True])
def test_another_item_cannot_do_the_operand_s_work(
    monkeypatch, phrase, item, right, place, quote, ignored
):
    """Item (B) is the operand itself, so the total moves with it in any module."""
    text, rule, payload = two_items(item)
    payload["rules"] = [
        rule("part", "net_cost" if ignored else right, "(1)(A)", item),
        rule("rest", "blue_gain", place, quote),
        rule("award", "part + rest", "(1)", LEAD, item, "the blue gain."),
    ]
    cases = []
    for gain in (0, 10):
        part = 100 if ignored or (phrase == JOINT and gain) else gain
        cases.append(
            dict(
                period="2021",
                input=dict(blue_gain=gain, net_cost=100, other=0),
                output=dict(part=part, rest=gain, award=part + gain),
            )
        )
    found = str(findings(monkeypatch, text, payload, cases, entry(text, phrase)))
    assert ("matching blue gain" in found) is ignored


OWN = "part + rest"
DIRECT = "(if gain > 0: net_cost else: 0) + rest"


@pytest.mark.parametrize(
    "place,quotes,total,asserted,passes",
    [
        (None, ["the blue gain"], OWN, ["award"], True),
        ("", [], OWN, ["award"], True),
        # A helper for item (B) only. A quote of item (A) says whom it serves.
        ("(1)(B)", ["the blue gain."], OWN, ["part", "award"], False),
        ("(1)(B)", ["the blue gain.", JOINT], OWN, ["award"], True),
        ("(A)(i)", ["the blue gain."], OWN, ["award"], True),
        # The total uses the helper as item (B). The rule for (A) still counts.
        (None, ["the blue gain"], "part + gain", ["part", "award"], True),
        # Nothing says which item a helper serves that the total itself reads.
        (None, ["the blue gain"], DIRECT, ["award"], False),
        ("(A)(i)", [], DIRECT, ["award"], True),
    ],
)
def test_a_helper_must_serve_the_item(
    monkeypatch, place, quotes, total, asserted, passes
):
    item = f"{JOINT}, the net cost"
    text, rule, payload = two_items(item)
    payload["rules"] = [
        rule("award", total, "(1)", LEAD, item, "the blue gain."),
        rule("gain", "blue_gain", place, *quotes),
        rule("part", "if gain > 0: net_cost else: 0", "(1)(A)", item),
        rule("rest", "blue_gain", "(1)(B)", "the blue gain."),
    ]
    cases = pair_of(
        (dict(blue_gain=0, net_cost=100, other=0), [0] * len(asserted)),
        (dict(blue_gain=10, net_cost=100, other=0), [100, 110][-len(asserted) :]),
        *asserted,
    )
    found = str(findings(monkeypatch, text, payload, cases, entry(text, JOINT)))
    assert ("matching blue gain" not in found) is passes
