"""The engine check: blind packets, answers, the engine step and the outcomes."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_content_read as reads
from axiom_encode.harness import encodebench_engine_check as check
from axiom_encode.harness.encodebench_content_packets import ContentReadError, sha256

MODULE = """format: rulespec/v1
rules:
  - name: allotment_is_paid
    entity: Household
    dtype: Judgment
    versions:
      - effective_from: '2026-10-01'
        formula: net_income {sign} 100
"""
CASE = """us-xx/manual/m/{unit}
heading: Allotments
--- UNIT TEXT
Pay an allotment if the net income is at most 100 dollars.
--- MODULE
{module}--- UNITS NEAR IT (not part of the unit)
[us-xx/manual/m/page-0] Scope
"""
STORED_TEST = """
- name: over_a_table
  period: 2026-11
  tables: {Household: [{}]}
  output: {'us-xx:policies/m/page-1#allotment_is_paid': [holds]}
- name: one_case
  period: 2026-12
  input: {'us-xx:policies/m/page-1#input.net_income': 41}
  output: {'us-xx:policies/m/page-1#allotment_is_paid': holds}
"""


def _author(case=1, **over):
    return {
        "case": case,
        "decided": True,
        "facts": ["The net income is 100 dollars."],
        "month": "2026-12",
        "expected": True,
        "quote": "at most 100 dollars",
        "why": "",
        **over,
    }


def _mapped(case=1, **over):
    return {
        "case": case,
        "period": "2026-12",
        "input": {"net_income": 100},
        "facts_without_input": [],
        "assumed": [],
        "note": None,
        **over,
    }


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    for name in [k for k in os.environ if reads._KEY_VARIABLE.fullmatch(k)]:
        monkeypatch.delenv(name)


@pytest.fixture
def claims(tmp_path):
    """Units page-1 (planted), page-2: a wrong and page-3: a right module."""
    made = []
    for unit, sign, group in (
        ("page-1", "<", check.PLANTED),
        ("page-2", "<", "weekly"),
        ("page-3", "<=", "weekly"),
    ):
        module = tmp_path / f"{unit}.yaml"
        module.write_text(MODULE.format(sign=sign))
        case = tmp_path / f"{unit}.txt"
        case.write_text(CASE.format(unit=unit, module=module.read_text()))
        for reader in "AB":
            made.append(
                {
                    "id": f"{unit}-{reader}",
                    "group": group,
                    "fault": unit,
                    "reader": reader,
                    "citation": f"us-xx/manual/m/{unit}",
                    "module": str(module),
                    "module_sha256": sha256(module.read_bytes()),
                    "policy_commit": None,
                    "case_file": str(case),
                    "output": "allotment_is_paid",
                    "persons": "Household with a net income of 100 dollars",
                }
            )
    parent = tmp_path / "parent.yaml"
    parent.write_text(MODULE.format(sign="<="))
    (tmp_path / "parent.test.yaml").write_text(STORED_TEST)
    for claim in made[:2]:
        claim["parent"] = str(parent)
    return made


def _build(tmp_path, claims, expected=2, limit=2):
    path = tmp_path / "claims.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in claims))
    folder = tmp_path / "check"
    return folder, check.build(
        folder,
        check.load_claims(path),
        expected_planted=expected,
        limit_planted=limit,
    )


# -- what each party sees ------------------------------------------------------------


def test_the_author_sees_the_text_and_the_claim_only(tmp_path, claims):
    folder, key = _build(tmp_path, claims)
    prompts = [(folder / p["folder"] / "prompt.txt").read_text() for p in key["author"]]
    # Two claims of one unit never stand in one packet.
    assert [p["claims"] for p in key["author"]] == [
        ["page-1-A", "page-2-A", "page-3-A"],
        ["page-1-B", "page-2-B", "page-3-B"],
    ]
    for prompt in prompts:
        packet = prompt.split("# Packet: ")[1]
        assert "at most 100 dollars" in packet and "Scope" in packet
        assert "`allotment_is_paid` (Household)? Answer with true or false." in packet
        for hidden in ("formula", "rulespec", "effective_from", "planted", "page-1-A"):
            assert hidden not in packet


def test_the_mapper_sees_the_module_and_the_facts_only(claims):
    answer = _author(quote="QUOTED", why="REASON", expected="SECRET")
    text = check.mapper_case(claims[0], answer)
    assert "module id: us-xx:policies/m/page-1\n" in text
    assert "net_income < 100" in text and "The net income is 100 dollars." in text
    for hidden in ("QUOTED", "REASON", "SECRET", "Household with a net income"):
        assert hidden not in text
    # The example shows a form that this check can use, without the result.
    assert "net_income: 41" in text and "holds" not in text
    assert "tables" not in text
    assert "(no example)" in check.mapper_case(claims[2], answer)


def test_a_module_in_the_text_of_the_author_stops_the_build(tmp_path, claims):
    case = tmp_path / "page-2.txt"
    case.write_text(case.read_text() + "format: rulespec/v1\n")
    with pytest.raises(ContentReadError, match="shows a module"):
        _build(tmp_path, claims)
    case.write_text("--- UNIT TEXT\nonly text\n")
    with pytest.raises(ContentReadError, match="no module part"):
        _build(tmp_path, claims)


def test_the_limits_are_stated_before_the_first_call(tmp_path, claims):
    for expected, limit in ((3, 2), (1, 2), (2, 0)):
        with pytest.raises(ContentReadError, match="limit <= expected <= 2"):
            _build(tmp_path, claims, expected, limit)
    folder, key = _build(tmp_path, claims)
    assert key["planted"] == {"claims": 2, "expected": 2, "limit": 2}
    with pytest.raises(ContentReadError, match="is not empty"):
        _build(tmp_path, claims)


def test_a_claim_that_does_not_fit_is_refused(tmp_path, claims):
    for change, message in (
        ({"module_sha256": "0" * 64}, "another digest"),
        ({"by_text": "false"}, "has the keys"),
        ({"id": "page-1-B"}, "is there twice"),
    ):
        with pytest.raises(ContentReadError, match=message):
            _build(tmp_path, [{**claims[0], **change}, *claims[1:]])
    del claims[0]["parent"]
    with pytest.raises(ContentReadError, match="names its parent"):
        _build(tmp_path, claims)


# -- answers -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "party, line, message",
    [
        ("author", _author(quote="up to 100 dollars"), "not in the packet"),
        ("author", _author(quote=""), "not in the packet"),
        ("author", _author(expected=None), "one expected value"),
        ("author", _author(facts=[]), "has facts"),
        ("author", _author(month="December"), "month is"),
        ("author", _author(decided=False), "without an expected value"),
        ("author", {**_author(), "note": ""}, "the keys are"),
        ("author", _author(2), "another case"),
        ("mapper", _mapped(input=None), "go together"),
        ("mapper", _mapped(input=None, period=None), "says why"),
        ("mapper", _mapped(assumed=[{"key": "a"}]), "a key and a reason"),
    ],
)
def test_an_answer_that_does_not_fit_is_refused(party, line, message):
    with pytest.raises(ContentReadError, match=message):
        check.parse_answers(party, json.dumps(line), 1, CASE)


def test_a_quote_may_leave_words_out_and_bend_its_marks():
    text = "The household\u2019s income \u2014 if any \u2014 is at most\n 100 dollars."
    assert check.quote_in("household's income ... at most 100 dollars", text)
    assert not check.quote_in("household's income ... at least 100", text)
    assert not check.quote_in(" ... ", text)


@pytest.mark.parametrize(
    "expected, actual, same",
    [
        (True, True, True),
        (True, False, False),
        (True, "1", None),
        (1, True, None),
        (739.26, "739.256", True),
        (739.26, "739.25", False),
        (0.23, "0.24", False),
        (0, "-50", False),
        (100, "100.00", True),
        ("C", "c", True),
        ("C", "M", False),
        (5, "C", None),
    ],
)
def test_two_values_agree_as_the_author_wrote_them(expected, actual, same):
    assert check.same_value(expected, actual) is same


def test_the_values_of_the_engine_are_read():
    assert check.plain_value({"kind": "judgment", "outcome": "not_holds"}) is False
    assert check.plain_value({"kind": "judgment", "outcome": "x"}) == "undetermined"
    scalar = {"kind": "scalar", "value": {"kind": "decimal", "value": "1.5"}}
    assert check.plain_value(scalar) == "1.5"
    scalar["value"] = {"kind": "bool", "value": True}
    assert check.plain_value(scalar) is True


# -- outcomes ------------------------------------------------------------------------


def _limit_100(inputs):
    if "net_income" not in inputs:
        return None, "does not run: missing input"
    return inputs["net_income"] < 100 or inputs.get("elderly", False), None


@pytest.mark.parametrize(
    "author, mapped, outcome, why",
    [
        ({}, {}, check.CONFIRMS, None),
        ({"expected": False}, {}, check.REFUTES, None),
        ({"decided": False, "why": "two readings"}, {}, None, "two readings"),
        ({}, {"input": None, "note": "no such rule"}, None, "no such rule"),
        ({}, {"input": {}}, None, "missing input"),
        ({"expected": 5}, {}, None, "not of one kind"),
    ],
)
def test_the_outcome_of_a_claim(claims, author, mapped, outcome, why):
    line = check.judge(claims[0], _author(**author), _mapped(**mapped), _limit_100)
    assert line["outcome"] == (outcome or check.NOT_TESTABLE)
    assert why is None or why in line["why"]


def test_an_outcome_that_rests_on_an_assumed_value_says_so(claims):
    mapped = _mapped(
        input={"net_income": 100, "elderly": False, "student": False},
        assumed=[{"key": k, "why": ""} for k in ("elderly", "student", "net_income")],
        facts_without_input=["A fact."],
    )
    line = check.judge(claims[0], _author(), mapped, _limit_100)
    assert line["rests_on_assumed"] == ["elderly"]
    assert line["facts_without_input"] == ["A fact."]


def test_a_text_value_counts_only_when_the_module_knows_it(tmp_path, claims):
    module = tmp_path / "code.yaml"
    module.write_text('"carry-over": "C"')
    claim = {**claims[2], "module": str(module)}
    for expected, outcome in (("C", check.CONFIRMS), ("carry", check.NOT_TESTABLE)):
        line = check.judge(
            claim, _author(expected=expected), _mapped(), lambda _: ("M", None)
        )
        assert line["outcome"] == outcome


def test_the_outcome_of_a_fault():
    yes, no, open_ = check.CONFIRMS, check.REFUTES, check.NOT_TESTABLE
    assert check.fault_outcome([yes, open_]) == yes
    assert check.fault_outcome([no, no]) == no
    assert check.fault_outcome([yes, no]) == check.SPLIT
    assert check.fault_outcome([open_, open_]) == open_


# -- the whole way -------------------------------------------------------------------

PARTY = """
import json, re, sys
prompt = sys.stdin.read()
cases = len(re.findall("######## Case ", prompt))
if "Test cases from the text" in prompt:
    line = {line_author}
else:
    line = {line_mapper}
result = "\\n".join(json.dumps({{**line, "case": n + 1}}) for n in range(cases))
print(json.dumps({{"is_error": False, "num_turns": 1, "result": result,
      "modelUsage": {{sys.argv[-1]: {{"outputTokens": 9}}}}, "usage": {{}}}}))
"""


def _fake_engine(_engine):
    def run(_tree, path, output, period, inputs):
        assert (output, period) == ("allotment_is_paid", "2026-12")
        income = inputs["net_income"]
        return income <= 100 if "<=" in path.read_text() else income < 100, None

    return run


def test_from_the_claims_to_the_result(tmp_path, claims, monkeypatch):
    folder, _ = _build(tmp_path, claims)
    code = PARTY.format(line_author=repr(_author()), line_mapper=repr(_mapped()))
    command = (sys.executable, "-c", code)
    with pytest.raises(ContentReadError, match="has no answer yet"):
        check.run_party(folder, check.MAPPER, model="claude-x", command=command)
    for party in (check.AUTHOR, check.MAPPER):
        counts = check.run_party(folder, party, model="claude-x", command=command)
        assert counts == {"answered": 2, "rejected": 0}
    monkeypatch.setattr(check.PolicyTree, "_git", staticmethod(lambda *words: None))
    lines = check.run_engine(
        folder, tmp_path, "0" * 40, tmp_path, tmp_path, runner=_fake_engine
    )
    assert lines[0]["before_the_edit"] == check.REFUTES
    assert lines[0]["artifact_engine"]["outcome"] == check.CONFIRMS
    result = check.summary(folder)
    assert result["planted"] == {
        "claims": 2,
        "expected": 2,
        "limit": 2,
        "confirmed": 2,
        "refuted_before_the_edit": 2,
    }
    assert result["usable"]
    assert result["faults"]["weekly"] == {check.CONFIRMS: 1, check.REFUTES: 1}
    assert encodebench_cli.main(["engine-check", "report", str(folder)]) == 0

    # Planted faults that the check does not find: it is not usable.
    path = folder / "engine-results.jsonl"
    lines[0]["outcome"] = check.REFUTES
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert not check.summary(folder)["usable"]
    assert encodebench_cli.main(["engine-check", "report", str(folder)]) == 1


def test_no_party_starts_while_a_key_is_set(tmp_path, claims, monkeypatch):
    folder, _ = _build(tmp_path, claims)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    with pytest.raises(ContentReadError, match="unset ANTHROPIC_API_KEY"):
        check.run_party(folder, check.AUTHOR, model="claude-x", command=("false",))


def test_the_parties_run_as_isolated_as_a_reader():
    for party in (check.AUTHOR, check.MAPPER):
        command = check.launch(party)
        assert command[:-1] == reads.READER_COMMAND[:-1]
        assert command[-1] != reads.SYSTEM_PROMPT
    assert check.protocol_sha256("author") != check.protocol_sha256("mapper")
    # The protocol of the content read does not change with this check.
    assert reads.READER_COMMAND[-1] == reads.SYSTEM_PROMPT


def test_a_module_stands_alone_in_a_clean_tree(tmp_path, claims):
    source = tmp_path / "rulespec-us"
    source.mkdir()

    def git(*words):
        who = ("-c", "user.name=x", "-c", "user.email=x@example.org")
        run = ["git", "-C", str(source), *who, *words]
        return subprocess.run(run, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    (source / "us-xx/policies/m").mkdir(parents=True)
    (source / "us-xx/policies/m/page-1.yaml").write_text("landed\n")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    commit = git("rev-parse", "HEAD").strip()
    folder = tmp_path / "check"
    folder.mkdir()
    tree = check.PolicyTree(folder, source, commit)
    module = tmp_path / "page-1.yaml"
    path = tree.place(claims[0], module)
    assert path.read_text() == module.read_text()
    beside = {"us-xx/policies/m/page-9.yaml": str(tmp_path / "parent.yaml")}
    tree.place({**claims[2], "beside": beside}, tmp_path / "page-2.yaml")
    # The module of the claim before is gone, and the landed one is back.
    assert path.read_text() == "landed\n"
    assert path.with_name("page-9.yaml").is_file()
    tree.place(claims[4], tmp_path / "page-3.yaml")
    assert not path.with_name("page-9.yaml").exists()
    module.write_text("imports: ['us-xx:policies/m/page-9#a']\n")
    with pytest.raises(ContentReadError, match="no policy commit"):
        tree.place(claims[0], module)
