"""All law texts and module fixtures here are made up for these tests."""

import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone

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
FIXED = "If the base amount is zero, the award is $4,150."
KINDS = {
    CLASS: "names_a_class",
    REPLACE: "replaced_wording",
    AS_IF: "hypothetical",
    JOINT: "joint_condition",
    FIXED: "fixed_by_law",
}
LAW = {
    "citation_path": "us/statute/99/888",
    "excerpt": "use blue gain",
    "from": "2020-01-01",
    "to": "2025-12-31",
}
FIX = LAW | {"excerpt": "the base amount is zero", "result": "$4,150"}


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
    if phrase == FIXED:
        # The whole clause, with the label in front of it.
        label = re.search(r"(?:\(\w\) )?$", text[: text.index(phrase)])
        row |= dict(physical_start=label.start(), text=label[0] + phrase)
        row |= dict(fixed_by=FIX, operand_words=[["base", "amount"]])
    return row


def test_registry():
    """The committed list loads strictly: a pending or broken entry fails here."""
    path = rr.Path(rr.__file__).with_name("data") / "reviewed_readings.jsonl"
    assert rr.load() == rr.parse(path.read_text("utf8"))


def test_missing_evidence_names_the_file():
    path = "docs/missing-evidence.md"
    with pytest.raises(ValueError) as error:
        rr.parse(json.dumps(entry(CLASS) | dict(review_evidence=path)))
    assert str(error.value) == f"invalid reviewed reading: no evidence file at {path}"


@pytest.mark.parametrize("path", ["/missing.md", "docs/../missing.md", "docs/out.md"])
def test_unsafe_evidence_keeps_the_generic_error(monkeypatch, path):
    if path == "docs/out.md":
        resolve = rr.Path.resolve
        target = rr.ROOT / path

        def outside(self):
            return rr.ROOT.parent / "out.md" if self == target else resolve(self)

        monkeypatch.setattr(rr.Path, "resolve", outside)
    with pytest.raises(ValueError, match="^invalid reviewed reading$"):
        rr.parse(json.dumps(entry(CLASS) | dict(review_evidence=path)))


def test_invalid_list_is_read_twice_but_warns_once(monkeypatch, caplog):
    from unittest.mock import Mock

    raw = json.dumps(entry(CLASS) | dict(review_evidence="docs/missing-evidence.md"))
    read = Mock(return_value=raw)
    monkeypatch.setattr(rr.Path, "read_text", read)
    monkeypatch.setattr(rr, "load", rr.cache(rr.load.__wrapped__))
    monkeypatch.setattr(rr, "_warned", False)
    assert rr.on_path(CITE) == ()
    assert rr.on_path(CITE) == ()
    assert read.call_count == 2
    assert caplog.record_tuples == [
        (
            rr.__name__,
            logging.WARNING,
            "Refused reviewed readings: invalid reviewed reading: "
            "no evidence file at docs/missing-evidence.md",
        )
    ]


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
    "moment,readable",
    [("2026-12-26T23:59:59+00:00", False), ("2026-12-27T00:00:00+00:00", True)],
)
def test_the_review_day_is_a_utc_day(monkeypatch, moment, readable):
    """A machine in New York, where December 27 begins five hours later."""

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            here = timezone(timedelta(hours=-5))
            return cls.fromisoformat(moment).astimezone(tz or here)

    monkeypatch.setattr(rr.registry, "datetime", Clock)
    raw = json.dumps(entry(CLASS) | dict(reviewed_at="2026-12-27"))
    if readable:
        assert len(rr.parse(raw)) == 1
    else:
        with pytest.raises(ValueError):
            rr.parse(raw)


@pytest.mark.parametrize(
    "phrase,field,change",
    [
        (JOINT, "pair", dict(facts=[["net", "cost"]])),
        (JOINT, "pair", dict(effect="moves")),
        (REPLACE, "replaced_by", {"from": "2020"}),
        (REPLACE, "replaced_by", {"to": "2019-12-31"}),
        (REPLACE, "replaced_by", {"result": "25 percent"}),
        (FIXED, "fixed_by", {"from": "2020"}),
        (FIXED, "fixed_by", {"to": "2019-12-31"}),
        (FIXED, "fixed_by", {"excerpt": " "}),
        (FIXED, "fixed_by", {"other": "$4,150"}),
        # The source has to print the result, whole and once.
        (FIXED, "fixed_by", {"result": 4150}),
        (FIXED, "fixed_by", {"result": "$4,1"}),
        (FIXED, "fixed_by", {"result": "4,150"}),
        (FIXED, "fixed_by", {"result": "the award"}),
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
    if phrase == FIXED:
        return fixed_unit()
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


ONE = "one of the classes"


def named(text, phrase):
    """A reviewed entry that says: these words of the text name a class."""
    place = dict(text=phrase, physical_start=text.index(phrase))
    return entry(CLASS) | dict(source_text_sha256=rr.text_sha256(text)) | place


def words_left(monkeypatch, tail, phrase=ONE):
    """What is asked of a clause with number words, which the clause check reads."""
    _text, payload, cases = candidate(CLASS)
    text = f"The award equals blue gain plus net cost for {tail}."
    payload["rules"][0]["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = text
    row = named(text, phrase) if phrase else None
    reader = vp.extract_typed_numeric_occurrences_from_text
    more = dict(extract_numeric_grounding_occurrences=reader)
    found = findings(monkeypatch, text, payload, cases, row, **more)
    return [issue.check.rpartition("/")[2] for issue in found]


def test_an_entry_settles_the_number_word_in_its_phrase(monkeypatch):
    assert words_left(monkeypatch, ONE, None) == ["formula-branch-unwitnessed"]
    assert words_left(monkeypatch, ONE) == []
    assert words_left(monkeypatch, "twenty-one classes", "twenty-one classes") == []


@pytest.mark.parametrize(
    "tail,phrase",
    [
        # The same word at another place, before the phrase and behind it.
        (f"{ONE} and one of the groups", ONE),
        (f"one of the groups and {ONE}", ONE),
        (f"{ONE} and {ONE}", ONE),
        # Other words, also right beside the number word.
        (ONE, "the classes"),
        (ONE, "of the classes"),
        (ONE, "net cost for"),
        # A number of which the phrase holds only a part.
        (f"twenty-{ONE}", ONE),
        ("one hundred classes", "one"),
        ("one percent of the classes", "one"),
        ("one-half of the classes", "one"),
    ],
)
def test_a_number_word_outside_the_phrase_stays(monkeypatch, tail, phrase):
    assert "formula-branch-unwitnessed" in words_left(monkeypatch, tail, phrase)


def test_a_number_word_goes_only_with_a_reviewed_class():
    words = f"{ONE} of calendar year 2016"
    text = f"The award for {words} is 25."
    branch = sc.SourceStructureBranch((), "formula-clause", "", text, 0, len(text))
    row = named(text, words)
    proven = {key: value for key, value in row.items() if key != "reviewer"}

    def taken(row):
        found = rr.annotate(
            branch,
            text,
            [row],
            vp.extract_typed_numeric_inventory_occurrences_from_text,
            vp.extract_typed_numeric_occurrences_from_text,
        )
        return [text[a:b] for a, b in found.structural_numeric_spans]

    assert taken(row) == ["one"]
    assert taken(proven) == []
    assert taken(row | dict(reading="replaced_wording")) == []
    assert taken(row | dict(reading="hypothetical")) == []


def test_a_number_word_goes_only_in_the_phrase_of_its_own_entry():
    other = "two of the groups"
    text = f"The award is paid for {ONE} and for {other}."
    branch = sc.SourceStructureBranch((), "formula-clause", "", text, 0, len(text))

    def taken(*rows):
        found = rr.annotate(
            branch,
            text,
            rows,
            vp.extract_typed_numeric_inventory_occurrences_from_text,
            vp.extract_typed_numeric_occurrences_from_text,
        )
        return [text[a:b] for a, b in found.structural_numeric_spans]

    replaced = named(text, other) | dict(reading="replaced_wording")
    assert taken(named(text, ONE), replaced) == ["one"]
    assert taken(named(text, ONE), named(text, other)) == ["one", "two"]


def test_a_number_word_in_a_class_says_nothing_of_the_rounding(monkeypatch):
    text = f"The award equals blue gain plus net cost for {ONE}, rounded up to the nearest dollar."
    _text, payload, _cases = candidate(CLASS)
    (rule,) = payload["rules"]
    rule["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = text
    rule["versions"][0]["formula"] = "ceil(blue_gain + net_cost)"
    cases = [
        dict(
            period="2021",
            input=dict(blue_gain=gain, net_cost=0, other=0),
            output=dict(award=award),
        )
        for gain, award in ((0, 0), (10, 10), (10.4, 11))
    ]
    reader = vp.extract_typed_numeric_occurrences_from_text

    def asked(row):
        more = dict(extract_numeric_grounding_occurrences=reader)
        found = findings(monkeypatch, text, payload, cases, row, **more)
        return {issue.check.rpartition("/")[2] for issue in found}

    assert "rounding-unwitnessed" in asked(None)
    assert asked(named(text, ONE)) == set()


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


def findings(monkeypatch, text, payload, cases, row, **more):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row) if row else ""))
    return sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        **more,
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


def fixed_unit(formula="stated_award", awards=(4150, 4150)):
    """A right module: the award holds the stated amount in a parameter."""
    text = FIXED + " The net cost is added."
    _text, payload, cases = candidate(CLASS)
    award = payload["rules"][0]
    award["metadata"]["proof"]["atoms"] = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=excerpt),
        )
        for cite, excerpt in ((CITE, text), (FIX["citation_path"], FIX["excerpt"]))
    ]
    stated = json.loads(json.dumps(award)) | dict(name="stated_award", kind="parameter")
    stated["versions"][0]["formula"] = "4150"
    award["versions"][0]["formula"] = formula
    payload["inputs"].append(dict(payload["inputs"][0], name="base_amount"))
    payload["rules"].append(stated)
    for case, cost, result in zip(cases, (0, 10), awards):
        case["input"] = dict(blue_gain=0, net_cost=cost, other=0, base_amount=0)
        case["output"]["award"] = result
    return text, payload, cases


def asks_for_a_pair(found):
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return pair in [getattr(issue, "check", None) for issue in found]


def test_a_fixed_fact_needs_its_entry(monkeypatch):
    text, payload, cases = fixed_unit()
    assert asks_for_a_pair(findings(monkeypatch, text, payload, cases, None))
    # A module can't make the reading its own.
    row = entry(text, FIXED)
    payload["reviewed_readings"] = payload["module"] = {"reviewed_readings": [row]}
    payload["rules"][0]["metadata"]["reviewed_readings"] = [row]
    assert asks_for_a_pair(findings(monkeypatch, text, payload, cases, None))


@pytest.mark.parametrize(
    "change",
    [dict(reviewer="pending-owner-review", reviewed_at=None), dict(reviewer="a"), None],
)
def test_a_fixed_fact_needs_a_review_of_this_text(monkeypatch, change):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    text, payload, cases = fixed_unit()
    row = entry(text, FIXED)
    if change is None:
        text = text.replace("is added", "is then added")
        payload = json.loads(json.dumps(payload).replace("is added", "is then added"))
    found = findings(monkeypatch, text, payload, cases, row | (change or {}))
    assert asks_for_a_pair(found)
    # A stale or unreviewed entry adds no hint of its own.
    assert "a law fixes the fact" not in str(found)


LIST = "The following rules apply to a foreign trust:\n\n"


@pytest.mark.parametrize(
    "above,rest,passes",
    [
        ("", " The net cost is added.", True),
        ("", "", True),
        ("The net cost is added. ", "", True),
        ("(a) The net cost is added.\n\n(b) ", "", True),
        # The amount goes on after the phrase.
        ("", "75.", False),
        # The phrase is the end of a clause, and its start is another condition.
        ("Where a trust is foreign, ", "", False),
        # Words above the clause add a condition to it.
        (LIST + "(1) The net cost is added.\n\n(2) ", "", False),
        (LIST + "The net cost is added.\n\n", "", False),
        ("In the case of a foreign trust— (1) The net cost is added. (2) ", "", False),
    ],
)
def test_a_fixed_fact_settles_a_whole_clause_only(monkeypatch, above, rest, passes):
    """The module meets the three demands. Its award ignores any other condition."""
    text, payload, cases = fixed_unit()
    old, new = (json.dumps(t)[1:-1] for t in (text, above + FIXED + rest))
    payload = json.loads(json.dumps(payload).replace(old, new))
    text = above + FIXED + rest
    found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    assert asks_for_a_pair(found) is not passes
    # No steps that can't help.
    assert "a law fixes the fact" not in str(found)


AWARD, STATED = 0, 1


def first_version(rule, **change):
    return lambda p, c: p["rules"][rule]["versions"][0].update(change)


def atom_path(rule, atom, path):
    return lambda p, c: p["rules"][rule]["metadata"]["proof"]["atoms"][atom].update(
        path=path
    )


def quote(rule, atom, **change):
    def edit(payload, cases):
        atoms = payload["rules"][rule]["metadata"]["proof"]["atoms"]
        atoms[atom]["source"].update(change)

    return edit


def add_rule(formula, **change):
    def edit(payload, cases):
        rule = json.loads(json.dumps(payload["rules"][0])) | change
        rule["versions"][0]["formula"] = formula
        payload["rules"].append(rule)

    return edit


def second_rule(formula, results):
    def edit(payload, cases):
        add_rule(formula, name="second_award")(payload, cases)
        for case, result in zip(cases, results):
            case["output"]["second_award"] = result

    return edit


def relation_of_the_clause(payload, cases):
    add_rule("other > 0", name="members", kind="derived_relation")(payload, cases)
    del payload["rules"][-1]["dtype"]


def other_parameter(value="9999", **version):
    def edit(payload, cases):
        add_rule(value, name="other_award", kind="parameter")(payload, cases)
        payload["rules"][-1]["versions"][0].update(version)

    return edit


def second_version(rule):
    def edit(payload, cases):
        made = payload["rules"][rule]
        made["versions"].append(dict(made["versions"][0], effective_from="2022-01-01"))
        made["versions"][0]["effective_to"] = "2021-12-31"
        atoms = made["metadata"]["proof"]["atoms"]
        atoms += [dict(atom, path="versions[1].formula") for atom in atoms]

    return edit


def later_case(payload, cases):
    second_version(AWARD)(payload, cases)
    cases.append(dict(cases[1], period="2023"))


def second_version_of_the_parameter(payload, cases):
    second_version(STATED)(payload, cases)
    cases.append(dict(cases[1], period="2023"))


def asserts_the_parameter(year):
    return lambda p, c: c.append(
        dict(c[0], period=year, output=dict(stated_award=4150))
    )


def another_amount(payload, cases):
    """Parameter, award and cases agree, on an amount that the clause doesn't print."""
    first_version(STATED, formula="4200")(payload, cases)
    for case in cases:
        case["output"] = dict(award=4200)


def only_a_relation(*parameters):
    """A relation quotes the clause. No rule gives the amount."""

    def edit(payload, cases):
        payload["rules"][AWARD].update(kind="derived_relation")
        first_version(AWARD, formula="other > 0")(payload, cases)
        payload["rules"][STATED:] = payload["rules"][STATED:] if parameters else []

    return edit


def two_rules_of_one_name(formula):
    """Only the last rule of a name would be looked at."""

    def edit(payload, cases):
        first = json.loads(json.dumps(payload["rules"][AWARD]))
        first["versions"][0]["formula"] = formula
        payload["rules"].insert(0, first)

    return edit


def shorter(name, day):
    """Both versions lie inside the dates of the law, but one isn't in force in 2021."""
    return lambda p, c: [
        r["versions"][0].update(day) for r in p["rules"] if r["name"] == name
    ]


def every_output(key, value=4150):
    return lambda p, c: [case.update(output={key: value}) for case in c]


def another_formula_is_set(payload, cases):
    """The engine runs `max(net_cost, stated_award)` for the award, not its own formula.

    The cases have a low cost, so they still show the stated amount.
    """
    add_rule("max(net_cost, stated_award)", name="award_by_cost")(payload, cases)
    payload["rules"][-1]["source"] = "99 USC 888"
    del payload["rules"][-1]["metadata"]["proof"]["atoms"][0]
    payload["rules"].append(
        dict(
            name="award_is_by_cost",
            kind="source_relation",
            source_relation=dict(
                type="sets",
                target="us:statutes/99/777/a#award",
                value="us:statutes/99/777/a#award_by_cost",
            ),
        )
    )


def added_rule_without_the_relation(payload, cases):
    another_formula_is_set(payload, cases)
    payload["rules"].pop()


def sets(key, award):
    """The second case sets this input. The first case still shows the amount."""

    def edit(payload, cases):
        cases[1]["input"][key] = award
        cases[1]["output"]["award"] = award

    return edit


@pytest.mark.parametrize(
    "change,passes",
    [
        (first_version(AWARD, effective_from="2019-12-31"), False),
        (first_version(AWARD, effective_to="2026-01-01"), False),
        (first_version(AWARD, effective_to=None), False),
        (first_version(STATED, effective_from="2019-12-31"), False),
        (first_version(STATED, effective_to=None), False),
        (lambda p, c: c.append(dict(c[1], period="2026")), False),
        (asserts_the_parameter("2019"), False),
        (asserts_the_parameter("2021"), True),
        (asserts_the_parameter("2026"), False),
        # Each of the two has to be in force on the day of a case.
        (shorter("stated_award", dict(effective_from="2024-01-01")), False),
        (shorter("stated_award", dict(effective_to="2020-12-31")), False),
        (
            shorter(
                "stated_award",
                dict(effective_from="2024-01-01", effective_to="2022-01-01"),
            ),
            False,
        ),
        (shorter("award", dict(effective_from="2024-01-01")), False),
        # No case sets the parameter or the rule, whatever the others show.
        (sets("stated_award", 99), False),
        (sets("us:statutes/99/777/a#stated_award", 4150), False),
        (sets("award", 4150), False),
        # Another module's output isn't the award, and two values are none.
        (every_output("us:statutes/99/777/a#award"), True),
        (every_output("ca/statute/8#award"), False),
        (every_output("us:statutes/99/778#award"), False),
        (
            lambda p, c: c[1]["output"].update({"us:statutes/99/777/a#award": 4150}),
            False,
        ),
        (every_output("total"), False),
        # Both rules quote the law that fixes the fact.
        (quote(AWARD, 1, excerpt="the base amount"), False),
        (quote(AWARD, 1, corpus_citation_path=CITE), False),
        (quote(STATED, 1, excerpt="the base amount"), False),
        # Words around the excerpt can turn it round. Spaces can't.
        (quote(AWARD, 1, excerpt=f"It is false that {FIX['excerpt']}."), False),
        (quote(STATED, 1, excerpt=f"It is false that {FIX['excerpt']}."), False),
        (quote(AWARD, 1, excerpt="the base  amount\nis zero"), True),
        # Another spelling of the same place in the proof, and another place.
        (atom_path(AWARD, 1, "versions.formula"), True),
        (atom_path(AWARD, 1, "versions[1].formula"), False),
        (atom_path(STATED, 0, "versions[0].effective_from"), False),
        # Both quote the place that prints the amount.
        (quote(AWARD, 0, excerpt="."), False),
        (quote(AWARD, 0, excerpt="war"), False),
        (quote(AWARD, 0, excerpt="If the base amount is zero"), False),
        (quote(AWARD, 0, excerpt="$4,150"), True),
        (quote(STATED, 0, excerpt="If the base amount is zero"), False),
        (quote(STATED, 0, excerpt="The net cost is added."), False),
        (quote(STATED, 0, excerpt="the award is  $4,150"), True),
        (quote(STATED, 0, corpus_citation_path="us/statute/99/777"), False),
        (lambda p, c: p["rules"][STATED].update(kind="derived"), False),
        (lambda p, c: p["rules"][STATED].update(versions=[]), False),
        (lambda p, c: p["rules"][STATED].update(name="base_amount_award"), False),
        # Only one parameter and one rule, each with one version.
        (other_parameter(), False),
        (other_parameter("0.01", effective_from="2010-01-01"), False),
        (later_case, False),
        (second_version_of_the_parameter, False),
        (another_amount, False),
        (first_version(STATED, formula="4200"), False),
        (first_version(STATED, formula="an amount"), False),
        (second_rule("net_cost", (0, 10)), False),
        (second_rule("stated_award", (4150, 4150)), False),
        (add_rule("net_cost > 5", name="is_costly", dtype="Judgment"), False),
        (relation_of_the_clause, False),
        (only_a_relation(), False),
        (only_a_relation(STATED), False),
        (two_rules_of_one_name("net_cost"), False),
        # A relation between rules can give the award another formula.
        (another_formula_is_set, False),
        (added_rule_without_the_relation, True),
        (lambda p, c: p["rules"][AWARD].update(dtype="Decimal"), False),
        # The assertion disagrees with the module.
        (lambda p, c: [case["output"].update(award=1) for case in c], False),
        (lambda p, c: c[1]["output"].update(award=1), False),
        # A row is not the amount.
        (lambda p, c: c[1]["output"].update(award=[4150]), False),
    ],
)
def test_a_fixed_fact_needs_its_law_and_its_amount(monkeypatch, change, passes):
    text, payload, cases = fixed_unit()
    change(payload, cases)
    found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    assert asks_for_a_pair(found) is not passes
    assert ("a law fixes the fact" in str(found)) is not passes


@pytest.mark.parametrize(
    "formula,awards,passes",
    [
        ("stated_award", (4150, 4150), True),
        ("# The base_amount is zero.\nstated_award", (4150, 4150), True),
        # Twice the amount, more than it, or none of it.
        ("stated_award + stated_award", (8300, 8300), False),
        ("stated_award * 2", (8300, 8300), False),
        ("stated_award + other", (4150, 4150), False),
        ("stated_award + net_cost", (4150, 4160), False),
        ("stated_award - stated_award + net_cost", (0, 10), False),
        ("net_cost", (0, 10), False),
        ("4150", (4150, 4150), False),
        # A condition under a name that the entry doesn't list.
        ("if net_cost > 0: stated_award else: 0", (0, 4150), False),
        ("base_amount", (0, 0), False),
        ("max(base_amount, stated_award)", (4150, 4150), False),
        # Right in these years, but the check reads no formula for that.
        ("min(stated_award, 4150)", (4150, 4150), False),
        ("if stated_award == 4150: 500 else: 100", (500, 500), False),
    ],
)
def test_a_fixed_fact_gives_the_stated_amount(monkeypatch, formula, awards, passes):
    text, payload, cases = fixed_unit(formula, awards)
    found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    assert asks_for_a_pair(found) is not passes


def test_a_fixed_fact_needs_a_version_of_its_rule(monkeypatch):
    text, payload, cases = fixed_unit()
    payload["rules"][AWARD]["versions"] = []
    assert asks_for_a_pair(
        findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    )


def under_the_law(rule):
    """Give a rule the dates of the fixing law, and a quote of that law."""
    rule["versions"][0]["effective_to"] = LAW["to"]
    rule["metadata"]["proof"]["atoms"].append(
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(
                corpus_citation_path=FIX["citation_path"], excerpt=FIX["excerpt"]
            ),
        )
    )
    return rule


def one_case(**output):
    values = dict(blue_gain=0, net_cost=7, other=0)
    return [dict(period="2021", input=values, output=output)]


ITEMS = "\n\n(1) The award counts no fee.\n\n(2) The award is paid before tax."
FEE = "The award counts no fee."
NESTED = f"(a) The blue gain is paid.\n\n(b) {FIXED}{ITEMS}"


def nested(*rules):
    """A module for NESTED: the amount, cited to (b), and these other rules."""
    _text, rule, payload = two_items("")
    amount = rule("stated_award", "4150", "(b)", FIXED) | {"kind": "parameter"}
    payload["rules"] = [under_the_law(amount)] + [
        rule(*made)
        if made[2] == "(a)" and len(made) == 3
        else under_the_law(rule(*made))
        for made in rules
    ]
    return payload


@pytest.mark.parametrize("formula", ["award", "net_cost"])
@pytest.mark.parametrize(
    "text,place,quote",
    [
        # Item (1), a quote of it under the whole unit, and a label the text lacks.
        (NESTED, "(b)(1)", FEE),
        (NESTED, "", FEE),
        (NESTED, "(b)(3)", None),
        # The clause, or some of its words, with other text around them.
        (NESTED, "", NESTED),
        (NESTED, "(a)", "The blue gain is paid.\n\n(b) If the base amount"),
        # Here the clause is the unit's own first words.
        (FIXED + ITEMS, "(1)", FEE),
        (FIXED + ITEMS, "(3)", None),
    ],
)
def test_a_fixed_fact_binds_each_rule_of_the_clause(
    monkeypatch, text, place, quote, formula
):
    """A second rule cites a part of the clause, or more. It may ignore the amount."""
    _text, rule, payload = two_items("")
    paths = [
        b.path for b in sc.recognize_source_structure(text, corpus_citation_path=CITE)
    ]
    assert (("b", "1") if text == NESTED else ("1",)) in paths
    home = "(b)" if text == NESTED else ""
    payload["rules"] = [
        under_the_law(
            rule("stated_award", "4150", home, FIXED) | {"kind": "parameter"}
        ),
        under_the_law(rule("award", "stated_award", home, FIXED)),
        under_the_law(rule("final_award", formula, place, quote)),
    ]
    cases = one_case(award=4150, final_award=4150 if formula == "award" else 7)
    found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    assert asks_for_a_pair(found)
    # Without that rule, or with it for paragraph (a), the module passes.
    final = payload["rules"].pop()
    del cases[0]["output"]["final_award"]
    found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
    assert not asks_for_a_pair(found)
    if text == NESTED:
        final.update(source="99 USC 777(a)(a)")
        final["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = (
            "The blue gain is paid."
        )
        payload["rules"].append(final)
        cases[0]["output"]["final_award"] = 4150 if formula == "award" else 7
        found = findings(monkeypatch, text, payload, cases, entry(text, FIXED))
        assert not asks_for_a_pair(found)


@pytest.mark.parametrize("formula", ["award", "net_cost"])
@pytest.mark.parametrize("dtype", ["Money", "money", "Decimal", "Integer", None])
@pytest.mark.parametrize("cite", [CITE, CITE + "/b", "us/statute/99/777"])
def test_a_quote_under_a_nearby_path_binds_its_rule(monkeypatch, cite, dtype, formula):
    """The rule quotes the clause, but its proof cites a part of the text, or more."""
    payload = nested(
        ("award", "stated_award", "(b)", FIXED), ("final_award", formula, "", FIXED)
    )
    final = payload["rules"][-1]
    final["dtype"] = dtype
    final["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] = cite
    cases = one_case(award=4150, final_award=4150 if formula == "award" else 7)
    found = findings(monkeypatch, NESTED, payload, cases, entry(NESTED, FIXED))
    assert asks_for_a_pair(found)


@pytest.mark.parametrize("quote,passes", [(FIXED, True), (FEE, False)])
def test_a_fixed_fact_needs_a_rule_that_quotes_it(monkeypatch, quote, passes):
    """A rule for item (1) uses the amount. No rule says what the clause itself gives."""
    payload = nested(("award", "stated_award", "(b)(1)", quote))
    found = findings(
        monkeypatch, NESTED, payload, one_case(award=4150), entry(NESTED, FIXED)
    )
    assert asks_for_a_pair(found) is not passes


@pytest.mark.parametrize("kind,passes", [("parameter", True), ("derived", False)])
def test_a_fixed_fact_needs_a_parameter_for_its_amount(monkeypatch, kind, passes):
    """A derived rule isn't the parameter, whatever its dtype."""
    payload = nested(("award", "stated_award", "(b)", FIXED))
    payload["rules"][0] |= {"kind": kind, "dtype": "Decimal"}
    cases = one_case(award=4150, stated_award=4150)
    found = findings(monkeypatch, NESTED, payload, cases, entry(NESTED, FIXED))
    assert asks_for_a_pair(found) is not passes


@pytest.mark.parametrize("passes", [True, False])
def test_a_fixed_fact_needs_its_amount_in_its_own_clause(monkeypatch, passes):
    """The rule for clause (b) may not get the amount from the rule for clause (a)."""
    payload = nested(
        ("part", "stated_award" if passes else "rest", "(b)", FIXED),
        ("rest", "stated_award", "(a)", "The blue gain is paid."),
    )
    cases = one_case(part=4150, rest=4150)
    found = findings(monkeypatch, NESTED, payload, cases, entry(NESTED, FIXED))
    assert asks_for_a_pair(found) is not passes


def test_a_fixed_fact_with_no_last_date(monkeypatch):
    text, payload, cases = fixed_unit()
    for rule in payload["rules"]:
        del rule["versions"][0]["effective_to"]
    cases[1]["period"] = "2035"
    row = entry(text, FIXED)
    assert asks_for_a_pair(findings(monkeypatch, text, payload, cases, row))
    row["fixed_by"] = FIX | {"to": None}
    assert not asks_for_a_pair(findings(monkeypatch, text, payload, cases, row))
    payload["rules"][0]["versions"][0]["effective_from"] = "2019-01-01"
    found = str(findings(monkeypatch, text, payload, cases, row))
    assert "within 2020-01-01 to any later date" in found
    assert f"and exactly `{FIX['excerpt']}` of {FIX['citation_path']}" in found


def test_a_fixed_fact_settles_only_the_clause_of_its_entry(monkeypatch):
    """Paragraph (b) repeats the clause of (a). It needs an entry of its own."""
    text = f"(a) The blue gain is paid. {FIXED}\n\n(b) The net cost is paid. {FIXED}"
    payload = nested(("award", "stated_award", "(a)", FIXED))
    cases = one_case(award=4150)
    row = entry(text, FIXED)
    rows = [json.dumps(row), json.dumps(row | dict(physical_start=text.rindex(FIXED)))]
    for count, asks in ((1, True), (2, False)):
        monkeypatch.setattr(
            rr, "load", lambda count=count: rr.parse("\n".join(rows[:count]))
        )
        found = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text,
            corpus_citation_path=CITE,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
        assert asks_for_a_pair(found) is asks


def test_only_an_entry_for_a_fixed_fact_settles_the_pair():
    span = 0, len(FIXED)
    branch = sc.SourceStructureBranch((), "exception-clause", "unit", FIXED, *span)
    row = entry(FIXED, FIXED)
    assert not rr.needs_pair(branch, FIXED, [row])
    assert rr.needs_pair(branch, FIXED, [row | dict(reading="names_a_class")])


HEADED = (
    "(b) Years when base amount is zero In the case of any year in which the base amount"
    " is zero, the award is $4,150."
)
SUBSTITUTED = (
    "(b) If the base amount is zero, paragraph (1) shall be applied by substituting"
    " “$4,150” for “the base amount”."
)


@pytest.mark.parametrize(
    "clause,phrase,passes",
    [
        (HEADED, HEADED, True),
        (SUBSTITUTED, SUBSTITUTED, True),
        # The phrase leaves out the label, or the heading too.
        (HEADED, HEADED[4:], False),
        (HEADED, HEADED[35:], False),
    ],
)
def test_a_fixed_fact_in_the_other_forms(monkeypatch, clause, phrase, passes):
    text = f"(a) The blue gain is paid.\n\n{clause}"
    payload = json.dumps(nested(("award", "stated_award", "(b)", FIXED)))
    payload = json.loads(payload.replace(FIXED, clause))
    cases = one_case(award=4150)
    assert asks_for_a_pair(findings(monkeypatch, text, payload, cases, None))
    row = json.loads(fixed_row(phrase)) | dict(
        source_text_sha256=rr.text_sha256(text), physical_start=text.index(phrase)
    )
    found = findings(monkeypatch, text, payload, cases, row)
    assert asks_for_a_pair(found) is not passes


def fixed_row(text, **change):
    row = entry(FIXED, FIXED) | dict(text=text, source_text_sha256=rr.text_sha256(text))
    law = {k: change.pop(k) for k in tuple(change) if k in FIX}
    return json.dumps(row | change | dict(fixed_by=FIX | law))


SAME_SECTION = SUBSTITUTED.replace("amount is", "amount under section 5(a) is")


@pytest.mark.parametrize(
    "text",
    [FIXED, "(b) " + FIXED, "(2A) " + FIXED, HEADED, SUBSTITUTED, SAME_SECTION]
    + [SAME_SECTION.replace("amount”", "amount under section 5(a)”")],
)
def test_a_fixed_phrase_has_the_one_form(text):
    assert rr.parse(fixed_row(text))


@pytest.mark.parametrize(
    "text",
    [
        # Another condition, with a condition word or without.
        "If the base amount is zero and the trust is foreign, the award is $4,150.",
        "If the base amount is zero, and if the trust is foreign, the award is $4,150.",
        "If the base amount is zero, a trust gets, unless it is foreign, $4,150.",
        "In the case of a foreign trust for any year in which the base amount is zero,"
        " the award is $4,150.",
        "If the base amount is zero, the award is $4,150, but only for a foreign trust.",
        # The fact takes the amount away.
        "The award is $4,150 unless the base amount is zero.",
        "If the base amount is not zero, the award is $4,150.",
        "If the base amount is more than zero, the award is $4,150.",
        # Another condition or another result in the words that are replaced.
        SUBSTITUTED.replace("the base amount”", "the award for a foreign trust only”"),
        SUBSTITUTED.replace("the base amount”", "$5 only if it is foreign. No fee”"),
        SUBSTITUTED.replace("the base amount”", "the net income”"),
        SUBSTITUTED.replace("amount is", "amount under section 5(a) is").replace(
            "amount”", "amount under section 6(b)”"
        ),
        "If the trust paid base amount is zero, the award is $4,150.",
        # A second condition that no word like "if" or "and" shows.
        "If a nonresident’s base amount is zero, the award is $4,150.",
        "In the case of any foreign trust in which the base amount is zero, the award is"
        " $4,150.",
        "In the case of any short year in which the base amount is zero, the award is"
        " $4,150.",
        "If the base amount under section 5(d)(foreign) is zero, the award is $4,150.",
        "If the base amount is zero, a widow’s award is $4,150.",
        "If the base amount is zero, the foreign award is $4,150.",
        "If the nonresident base amount is zero, the award is $4,150.",
        "If the base amount never is zero, the award is $4,150.",
        "If the base amount abroad is zero, the award is $4,150.",
        HEADED.replace("when base", "when foreign base"),
        "If the base amount under section 5(alien) is zero, the award is $4,150.",
        # A limit or a loss gives no one the amount.
        "If the base amount is zero, the most is $4,150.",
        "If the base amount is zero, the forfeiture is $4,150.",
        "If the base amount is zero, the minimum is $4,150.",
        "If the base amount is zero, the maximum award is $4,150.",
        # Another fact, and another result.
        "If the net income is zero, the award is $4,150.",
        "If the base amount is zero, the award is $4,150, and the credit is zero.",
        "If the base amount is zero, the award is $4,150 or $5.",
        # The clause goes on, before the phrase or after it.
        "(2) if the base amount is zero, the award is $4,150.",
        FIXED[:-1],
        FIXED[:-1] + ";",
        FIXED[:-1] + " million.",
    ],
)
def test_a_fixed_phrase_states_the_fact_and_the_amount_alone(text):
    with pytest.raises(ValueError):
        rr.parse(fixed_row(text))


@pytest.mark.parametrize("printed", ["$0.50", "$41.50", "$500", "$1,234,567.89"])
def test_a_fixed_result_is_whole_dollars_or_has_cents(monkeypatch, printed):
    assert rr.parse(fixed_row(FIXED.replace("$4,150", printed), result=printed))
    text, payload, cases = fixed_unit()
    text = text.replace("$4,150", printed)
    payload = json.loads(json.dumps(payload).replace("$4,150", printed))
    value = printed.strip("$").replace(",", "")
    payload["rules"][STATED]["versions"][0]["formula"] = value
    for case in cases:
        case["output"] = dict(award=float(value))
    row = json.loads(fixed_row(FIXED.replace("$4,150", printed), result=printed))
    row["source_text_sha256"] = rr.text_sha256(text)
    assert not asks_for_a_pair(findings(monkeypatch, text, payload, cases, row))


@pytest.mark.parametrize(
    "printed,result",
    [
        ("$1.5 million", "$1.5"),
        ("$4,150,000", "$4,150"),
        ("25 percent", "25"),
        ("$0", "$0"),
        ("$0.00", "$0.00"),
        # An amount that can be read two ways.
        ("$0,01", "$0,01"),
        ("$4,,150", "$4,,150"),
        ("$4,150,", "$4,150,"),
        ("$41.5", "$41.5"),
    ],
)
def test_a_fixed_result_is_a_whole_dollar_amount(printed, result):
    with pytest.raises(ValueError):
        rr.parse(fixed_row(FIXED.replace("$4,150", printed), result=result))


@pytest.mark.parametrize(
    "path,excerpt,passes",
    [
        (CITE, "the base  amount is zero", False),
        # A path above the text, or below it, still leads to these words.
        ("us/statute/99/777", "the base amount is zero", False),
        (CITE.upper() + "/2/", "the base amount is zero", False),
        # The clause and more, and other words of the same text.
        (CITE, FIXED + " The net cost is added.", False),
        (CITE, "the base amount shall be zero", False),
        # Another text.
        ("us/statute/99/777/b", "the base amount is zero", True),
    ],
)
def test_a_clause_can_t_fix_its_own_fact(path, excerpt, passes):
    raw = fixed_row(FIXED, citation_path=path, excerpt=excerpt)
    raw = json.dumps(json.loads(raw) | {"citation_path": CITE})
    if passes:
        assert rr.parse(raw)
    else:
        with pytest.raises(ValueError):
            rr.parse(raw)


@pytest.mark.parametrize(
    "words", [["Base", "amount"], ["base", "amounts"], ["base", "amount", "year"]]
)
def test_the_words_of_a_fixed_fact_stand_in_the_phrase(words):
    """The check compares names with these words as they are, capitals included."""
    assert rr.parse(fixed_row(FIXED, operand_words=[words, ["base", "amount"]]))
    with pytest.raises(ValueError):
        rr.parse(fixed_row(FIXED, operand_words=[words]))


@pytest.mark.parametrize(
    "listed,hint",
    [
        (f"[zero]: `{FIXED}`", True),
        # Another clause, and a longer one.
        (f"[change]: `{JOINT}`", False),
        (f"[zero]: `{FIXED} In that case no fee is due.`", False),
    ],
)
def test_a_finding_on_another_clause_gets_no_hint_on_a_fixed_fact(listed, hint):
    issues = [
        sc.ValidationIssue(
            f"missing: (b) {listed}",
            check=sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING,
            subject=sc.IssueSubject(citation=CITE),
            expected="",
            found="",
        )
    ]
    rr.explain(issues, [(CITE, entry(FIXED, FIXED))])
    assert ("a law fixes the fact" in issues[0]) is hint


@pytest.mark.parametrize("push", [False, True])
def test_a_pending_entry_works_in_a_local_run_only(monkeypatch, push):
    """An author can try an entry before its review. A push refuses it."""
    for name in ("GITHUB_ACTIONS", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    if push:
        monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    text, payload, cases = fixed_unit()
    row = entry(text, FIXED) | dict(reviewer="pending-owner-review", reviewed_at=None)
    found = findings(monkeypatch, text, payload, cases, row)
    assert asks_for_a_pair(found) is push


@pytest.mark.parametrize(
    "author,reviewer",
    [("Jane Doe", "Jane  Doe"), ("Jane Doe", " jane doe")]
    + [("A", "pending-owner-review "), ("A", "Pending-Owner-Review")],
)
def test_spaces_and_capitals_make_no_other_reviewer(monkeypatch, author, reviewer):
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(ValueError):
        rr.parse(
            json.dumps(entry(FIXED, FIXED) | dict(author=author, reviewer=reviewer))
        )


def test_a_long_text_is_read_in_a_short_time():
    """Each of these took seconds, or had no end, when a failed match was retried."""
    start = time.perf_counter()
    for label in ("(I) ", "(i) ", "(ii) ", "(XX) ", "(1) "):
        assert rr.zero_form(label * 25_000) is None
        assert (
            rr.zero_form("(b) Years when base amount is zero " + label * 25_000) is None
        )
    assert not rr.places("a " * 50_000, "a " * 2_000 + "b")
    assert time.perf_counter() - start < 5


def test_a_stray_atom_after_the_quote_changes_nothing(monkeypatch):
    """As before, the search for a quote ends with the first that fits."""
    text, payload, cases = candidate(REPLACE)
    row = entry(text, REPLACE)
    before = str(findings(monkeypatch, text, payload, cases, row))
    for rule in payload["rules"]:
        rule["metadata"]["proof"]["atoms"].append("stray")
    assert str(findings(monkeypatch, text, payload, cases, row)) == before


@pytest.mark.parametrize(
    "quote,spans",
    [
        ("b c", [(3, 7), (8, 11)]),
        (" b \n c ", [(3, 7), (8, 11)]),
        ("a", [(1, 2)]),
        ("c d", []),
        (" ", []),
        ("", []),
    ],
)
def test_places_count_in_the_text_as_it_is(quote, spans):
    assert rr.places(" a b\n c b c ", quote) == spans
