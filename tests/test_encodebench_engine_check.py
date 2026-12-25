"""The engine check: blind packets, answers, the engine step and the outcomes."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_content_cli as cli
from axiom_encode.harness import encodebench_content_read as reads
from axiom_encode.harness import encodebench_engine_check as check
from axiom_encode.harness.encodebench_content_packets import ContentReadError, sha256

MODULE = """format: rulespec/v1
rules:
  - name: income_limit
    dtype: Money
    period: Month
    versions:
      - effective_from: '2026-10-01'
        formula: 100
  - name: allotment_is_paid
    entity: Household
    dtype: Judgment
    period: Month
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
- name: over_a_year
  period: {period_kind: tax_year, start: 2026-01-01, end: 2026-12-31}
  input: {'us-xx:policies/m/page-1#input.net_income': 77}
  output: {'us-xx:policies/m/page-1#allotment_is_paid': holds}
- name: a_constant
  period: 2026-12
  input: {'us-xx:policies/m/page-1#input.net_income': 55}
  output: {'us-xx:policies/m/page-1#income_limit': 100}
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
        monkeypatch.delenv(name, raising=False)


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
    packs = [p["cases"] for p in key["author"]]
    assert [len({c[:6] for c in pack}) for pack in packs] == [3, 3]
    assert sorted(c for pack in packs for c in pack) == sorted(key["cases"])
    assert list(key["cases"]) == [c["id"] for c in check.in_packet_order(claims)]
    assert list(key["cases"]) != [c["id"] for c in claims]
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
    assert "tables" not in text and "tax_year" not in text
    # A claim that was made from this test does not show it again.
    made_from = {**claims[0], "persons": 'net_income=41; period "2026-12"'}
    text = check.mapper_case(made_from, answer)
    assert "net_income: 41" not in text and "net_income: 55" in text
    assert "(no example)" in check.mapper_case(claims[2], answer)


def test_a_module_in_the_text_of_the_author_stops_the_build(tmp_path, claims):
    case = tmp_path / "page-2.txt"
    whole = case.read_text()
    case.write_text(whole.replace("net_income < 100", "net_income < 101"))
    with pytest.raises(ContentReadError, match="shows another module"):
        _build(tmp_path, claims)
    case.write_text(whole + "format: rulespec/v1\n")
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
    assert key["planted"] == {"cases": 2, "expected": 2, "limit": 2}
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


MONTH = ("2026-12", "Month")
OF_A_YEAR = ("2026-12", "Year")
YEAR = {"period_kind": "custom", "name": "y", "start": "2026-01-01"}
YEAR["end"] = "2026-12-31"


@pytest.mark.parametrize(
    "party, line, message",
    [
        ("author", _author(quote="up to 100 dollars"), "not in the text"),
        ("author", _author(quote=""), "not in the text"),
        ("author", _author(quote="Pay ... 100"), "not in the text"),
        ("author", _author(expected=None), "one expected value"),
        ("author", _author(facts=[]), "has facts"),
        ("author", _author(month="December"), "month is"),
        ("author", _author(decided=False), "without an expected value"),
        ("author", {**_author(), "note": ""}, "the keys are"),
        ("author", _author(2), "another case"),
        ("mapper", _mapped(input=None), "go together"),
        ("mapper", _mapped(input=None, period=None), "says why"),
        ("mapper", _mapped(assumed=[{"key": "a"}]), "a key and a reason"),
        ("mapper", _mapped(assumed=None), "assumed is a list"),
        ("mapper", _mapped(facts_without_input="none"), "is a list"),
        ("mapper", _mapped(period="2021-01"), "does not fit 2026-12"),
        ("mapper", _mapped(period="2026"), "does not fit 2026-12"),
        ("mapper", _mapped(period=YEAR), "does not fit 2026-12"),
        ("mapper", _mapped(period={"start": "2026-01-01"}), "does not fit"),
    ],
)
def test_an_answer_that_does_not_fit_is_refused(party, line, message):
    against = CASE if party == "author" else MONTH
    with pytest.raises(ContentReadError, match=message):
        check.parse_answers(party, json.dumps(line), [against])


def test_an_answer_that_fits_is_taken():
    day = {**YEAR, "start": "2026-12-01", "end": "2026-12-01"}
    assert check.parse_answers("mapper", json.dumps(_mapped(period=day)), [MONTH])
    for change in ({"end": "2026-11-30"}, {"start": "1990-01-01"}):
        line = json.dumps(_mapped(period={**YEAR, **change}))
        with pytest.raises(ContentReadError, match="does not fit 2026-12"):
            check.parse_answers("mapper", line, [OF_A_YEAR])
    lines = "\n".join(json.dumps(_mapped(n, period=YEAR)) for n in (1, 2))
    assert len(check.parse_answers("mapper", lines, [OF_A_YEAR] * 2)) == 2
    for months in ([OF_A_YEAR], [OF_A_YEAR] * 3):
        with pytest.raises(ContentReadError, match="answers"):
            check.parse_answers("mapper", lines, months)
    undecided = _author(decided=False, expected=None, quote=None)
    assert check.parse_answers("author", json.dumps(undecided), [CASE])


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
        (739.256, "739.26", True),
        (739.26, "739.25", False),
        (66.66666666666667, "66.67", True),
        (50, "50.4", False),
        (0.23, "0.24", False),
        (0.23, "0.234", False),
        (0.33333333, "0.3333", True),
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
    assert line["assumed_not_tried"] == ["net_income"]
    assert line["facts_without_input"] == ["A fact."]


def test_a_text_value_counts_only_when_the_module_knows_it(tmp_path, claims):
    module = tmp_path / "code.yaml"
    module.write_text("\"carry-over\": 'C'")
    amount = check.judge(
        claims[2], _author(expected="50"), _mapped(), lambda _: ("100", None)
    )
    assert amount["outcome"] == check.CONFIRMS
    claim = {**claims[2], "module": str(module)}
    for expected, outcome in (
        ("c", check.CONFIRMS),
        ("carry", check.NOT_TESTABLE),
        ("2026-12-01", check.CONFIRMS),
    ):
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
cases = re.split("######## Case ", sys.stdin.read())[1:]
def answer(n, case):
    if "--- FACTS" in case:
        return {{**{mapper}, "case": n}}
    line = {{**{author}, "case": n}}
    if "page-4" in case:
        line.update(decided=False, expected=None, quote=None, why="two readings")
    return line
result = "\\n".join(json.dumps(answer(n, c)) for n, c in enumerate(cases, 1))
print(json.dumps({{"is_error": False, "num_turns": 1, "result": result,
      "modelUsage": {{sys.argv[-1]: {{"outputTokens": 9}}}}, "usage": {{}}}}))
"""
COMMAND = (
    sys.executable,
    "-c",
    PARTY.format(author=repr(_author()), mapper=repr(_mapped())),
)


def _fake_engine(_engine):
    def run(_tree, path, output, period, inputs):
        assert (output, period) == ("allotment_is_paid", "2026-12")
        income = inputs["net_income"]
        return income <= 100 if "<=" in path.read_text() else income < 100, None

    return run


@pytest.fixture
def ran(tmp_path, claims, monkeypatch):
    """A check with a fourth module whose text does not decide."""
    module, case = tmp_path / "page-4.yaml", tmp_path / "page-4.txt"
    module.write_text(MODULE.format(sign="<"))
    case.write_text(CASE.format(unit="page-4", module=module.read_text()))
    fourth = {
        "id": "page-4-T",
        "fault": "page-4",
        "group": check.RIGHT_MODULES,
        "citation": "us-xx/manual/m/page-4",
        "module": str(module),
        "case_file": str(case),
        "module_sha256": sha256(module.read_bytes()),
    }
    folder, _ = _build(tmp_path, [*claims, {**claims[2], **fourth}])
    with pytest.raises(ContentReadError, match="has no answer yet"):
        check.run_party(folder, check.MAPPER, model="claude-x", command=COMMAND)
    for party in (check.AUTHOR, check.MAPPER):
        counts = check.run_party(folder, party, model="claude-x", command=COMMAND)
        assert counts == {"answered": 2, "rejected": 0}
    monkeypatch.setattr(check.PolicyTree, "_git", staticmethod(lambda *words: None))
    return folder


def _run(folder, **over):
    options = {"artifact_engine": folder, "runner": _fake_engine, **over}
    return check.run_engine(folder, folder, "0" * 40, folder, **options)


def _write(folder, lines):
    text = "".join(json.dumps(line) + "\n" for line in lines)
    (folder / "engine-results.jsonl").write_text(text)


def test_from_the_claims_to_the_result(ran):
    key = check.load_key(ran)
    mapped = [c for p in key["mapper"] for c in p["cases"]]
    assert "page-4-T" not in mapped and len(mapped) == 6
    lines = _run(ran)
    planted = [line for line in lines if line["group"] == check.PLANTED]
    assert {line["before_the_edit"] for line in planted} == {check.REFUTES}
    assert planted[0]["artifact_engine"]["outcome"] == check.CONFIRMS
    result = check.summary(ran)
    assert result["planted"] == {
        "cases": 2,
        "expected": 2,
        "limit": 2,
        "confirmed": 2,
        "refuted_before_the_edit": 2,
    }
    assert result["usable"] and result["engines_differ"] == []
    weekly = result["groups"]["weekly"]
    assert weekly["faults"] == {check.CONFIRMS: 1, check.REFUTES: 1}
    assert weekly["confirmed_without_a_mark"] == 2
    right = result["groups"][check.RIGHT_MODULES]
    assert right["faults"] == {check.NOT_TESTABLE: 1}
    assert "two readings" in right["not_testable"]["page-4-T"]
    assert result["right_modules"] == {"cases": 1, "expected_alarms": 0, "alarms": 0}
    assert encodebench_cli.main(["engine-check", "report", str(ran)]) == 0


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": check.REFUTES},
        {"before_the_edit": check.CONFIRMS},
        {"before_the_edit": check.NOT_TESTABLE},
    ],
)
def test_below_the_limit_the_check_is_not_usable(ran, change):
    lines = _run(ran)
    next(x for x in lines if x["group"] == check.PLANTED).update(change)
    _write(ran, lines)
    assert not check.summary(ran)["usable"]
    assert encodebench_cli.main(["engine-check", "report", str(ran)]) == 1


def test_the_report_shows_marks_alarms_and_engines_that_differ(ran):
    lines = _run(ran)
    for line in lines:
        if line["claim"] == "page-2-A":
            line["facts_without_input"] = ["A fact."]
            line["artifact_engine"] = {"outcome": check.NOT_TESTABLE}
        if line["group"] == check.RIGHT_MODULES:
            line["outcome"] = line["artifact_engine"]["outcome"] = check.CONFIRMS
        if line["claim"] == "page-3-A":
            line |= {"actual": "-50"}
            line["artifact_engine"] = {"outcome": line["outcome"], "actual": "-100"}
        if line["claim"] == "page-3-B":
            line |= {"actual": "50"}
            line["artifact_engine"] = {"outcome": line["outcome"], "actual": "50.00"}
    _write(ran, lines)
    result = check.summary(ran)
    assert result["groups"]["weekly"]["confirmed_without_a_mark"] == 1
    assert result["groups"]["weekly"]["marks"] == {"facts_without_input": 1}
    assert result["right_modules"]["alarms"] == 1
    assert sorted(result["engines_differ"]) == ["page-2-A", "page-3-A"]


def test_nothing_may_change_after_the_build(ran, tmp_path, monkeypatch):
    parent = tmp_path / "parent.yaml"
    text = parent.read_text()
    parent.write_text(text + "# edited\n")
    with pytest.raises(ContentReadError, match="parent.yaml changed"):
        _run(ran)
    parent.write_text(text)
    prompt = ran / "mapper-01/prompt.txt"
    whole = prompt.read_text()
    prompt.write_text(whole + " ")
    with pytest.raises(ContentReadError, match="the prompt was changed"):
        _run(ran)
    prompt.write_text(whole)
    monkeypatch.setattr(check, "protocol_sha256", lambda party: "0" * 64)
    with pytest.raises(ContentReadError, match="under another brief"):
        _run(ran)


def test_the_claims_come_from_the_votes_of_a_read(tmp_path, monkeypatch, capsys):
    vote = {"output": "o", "inputs": "income 1500", "by_text": "0", "by_module": "1500"}
    vote |= {"verdict": "FAULT", "close": True}
    right = {**vote, "verdict": "RIGHT", "close": False}
    close = {**right, "close": True}
    (tmp_path / "page-1.yaml").write_text(MODULE)
    (tmp_path / "page-1.test.yaml").write_text(STORED_TEST)

    def case(name, stream, result, votes, by, more=()):
        entry = {"stream": stream, "citation": f"us-xx/manual/m/{name}"}
        entry |= {
            **dict(more),
            "module": str(tmp_path / "page-1.yaml"),
            "module_sha256": "0",
        }
        return reads.CaseState(name, entry, votes, result, fault_by=by)

    two = {"A": vote, "B": vote}
    planted = {"type": "miss_estimate", "id": "miss-01"}
    cases = [
        case("c1", "production", reads.FAULT, two, ("A", "B")),
        case("c2", "production", reads.RIGHT, {"A": right, "B": right}, ()),
        case("c3", "production", reads.RIGHT, {"A": right, "B": vote, "C": right}, ()),
        case("c4", "production", reads.RIGHT, {"A": close, "B": right}, ()),
        case("k1", "control", reads.OPEN, two, ("B",), planted),
        case("k2", "control", reads.OPEN, two, ("A",), {"type": "attention"}),
    ]
    state = reads.ReadState({}, {c.case_id: c for c in cases}, [], [])
    monkeypatch.setattr(check, "read_state", lambda folder: state)
    claims = check.claims_from_read(tmp_path, "w", tmp_path / "parents")
    assert [c["id"] for c in claims] == ["w-c1-A", "w-c1-B", "w-k1-B"]
    assert [c["group"] for c in claims] == ["w production"] * 2 + [check.PLANTED]
    assert claims[2]["parent"].endswith("parents/miss-01.yaml")
    assert claims[0]["persons"] == "income 1500"
    assert all("by_module" not in c and "error" not in c for c in claims)
    assert "look at w-c1-A: ['1500']" in capsys.readouterr().out
    for seed in range(8):
        (drawn,) = check.claims_on_right_modules(tmp_path, "w", 1, seed=seed)
        assert (drawn["id"], drawn["group"]) == ("w-c2-T", check.RIGHT_MODULES)
        # Not the constant, which has no entity.
        assert drawn["output"] == "allotment_is_paid"
        assert drawn["persons"].startswith(("net_income=41;", "net_income=77;"))
    with pytest.raises(ContentReadError, match="only 1 right modules"):
        check.claims_on_right_modules(tmp_path, "w", 2, seed=3)


ENGINE = """#!{python}
import json, sys
args = sys.argv[1:]
if args[0] == "compile":
    if "--rulespec-root" in args and {alone}:
        sys.exit("unknown compile argument `--rulespec-root`")
    rule = {{"name": "allotment_is_paid", "entity": "Household", "dtype": "Judgment",
            "id": "us-xx:policies/m/page-1#allotment_is_paid", "semantics": "judgment"}}
    program = {{"derived": [rule], "parameters": [], "relations": []}}
    open(args[args.index("--output") + 1], "w").write(json.dumps({{"program": program}}))
else:
    query = json.load(sys.stdin)
    if not query["dataset"]["inputs"]:
        sys.exit("missing input `net_income`")
    asked = query["queries"][0]
    name = asked.pop("outputs")[0]
    out = {{name: {{"kind": "judgment", "outcome": "not_holds"}}}}
    print(json.dumps({{"results": [{{**asked, "outputs": out}}]}}))
"""


@pytest.mark.parametrize("alone", [False, True])
def test_the_runner_reads_the_value_of_the_engine(tmp_path, alone):
    engine = tmp_path / "engine"
    engine.write_text(ENGINE.format(python=sys.executable, alone=alone))
    engine.chmod(0o755)
    tree = tmp_path / "rulespec-us"
    path = tree / "us-xx/policies/m/page-1.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(MODULE.format(sign="<"))
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    run = check.engine_runner(engine)
    inputs = {"us-xx:policies/m/page-1#input.net_income": 100}
    value = run(tree, path, "allotment_is_paid", "2026-12", inputs)
    assert value == (False, None)
    value, problem = run(tree, path, "allotment_is_paid", "2026-12", {})
    assert value is None and "missing input" in problem
    value, problem = run(tree, path, "no_such_rule", "2026-12", inputs)
    assert value is None and "does not run" in problem


# What each party answers is checked against its own case. The party here is a fake, so
# a wrong check would let its packet through or stop it.


def _answers(folder, party, **over):
    answer = _author(**over) if party == check.AUTHOR else _mapped(**over)
    words = PARTY.format(author=repr(answer), mapper=repr(answer))
    command = (sys.executable, "-c", words)
    return check.run_party(folder, party, model="claude-x", command=command)


def test_the_words_of_the_reader_are_no_quote(tmp_path, claims):
    folder, key = _build(tmp_path, claims)
    assert "net income of 100 dollars" in claims[0]["persons"]
    packets = len(key["author"])
    said = _answers(folder, check.AUTHOR, quote="net income of 100 dollars")
    assert said == {"answered": 0, "rejected": packets}


@pytest.mark.parametrize("month", ["2026-11", "2026-12"])
def test_the_month_comes_from_the_author(tmp_path, claims, month):
    folder, key = _build(tmp_path, claims)
    packets = len(key["author"])
    assert _answers(folder, check.AUTHOR, month=month)["answered"] == packets
    other = {"2026-11": "2026-12", "2026-12": "2026-11"}[month]
    assert _answers(folder, check.MAPPER, period=other)["rejected"] == packets
    # A year holds the month, but the output is monthly.
    assert _answers(folder, check.MAPPER, period=YEAR)["rejected"] == packets
    assert _answers(folder, check.MAPPER, period=month)["answered"] == packets


def test_a_changed_prompt_starts_nobody(tmp_path, claims):
    folder, _ = _build(tmp_path, claims)
    prompt = folder / "author-01/prompt.txt"
    prompt.write_text(prompt.read_text() + " ")
    with pytest.raises(ContentReadError, match="author-01: the prompt was changed"):
        _answers(folder, check.AUTHOR)
    assert not (folder / "author-01/reader.json").exists()


def test_another_schema_is_no_engine_check(tmp_path, claims):
    folder, key = _build(tmp_path, claims)
    (folder / "key.json").write_text(json.dumps({**key, "schema": "x"}))
    with pytest.raises(ContentReadError, match="not an engine check"):
        check.load_key(folder)


def test_the_packets_have_a_limit_and_mix_the_groups():
    groups = [check.PLANTED] * 10 + ["weekly"] * 30
    made = [{"citation": f"u{n}", "id": f"c{n}"} for n in range(40)]
    assert [len(p) for p in check._packets(made, [1] * 40, 100)] == [8] * 5
    assert max(len(p) for p in check._packets(made, [30] * 40, 100)) == 3
    order = check.in_packet_order(made)
    assert [c["id"] for c in order] != [c["id"] for c in made]
    packs = check._packets(order, [1] * 40, 100)
    of = {c["id"]: g for c, g in zip(made, groups)}
    with_known = [any(of[order[i]["id"]] == check.PLANTED for i in p) for p in packs]
    assert sum(with_known) >= 4


def test_the_place_of_a_module_can_be_named(claims):
    assert check.target_of(claims[0]) == "us-xx/policies/m/page-1.yaml"
    assert check.target_of({**claims[0], "target": "us-xx/a.yaml"}) == "us-xx/a.yaml"
    named = check.mapper_case({**claims[0], "target": "us-xx/a.yaml"}, _author())
    assert "module id: us-xx:a\n" in named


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


def test_the_commands_collect_claims_and_build_the_packets(
    tmp_path, claims, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "claims_from_read", lambda *_args: claims)
    out, folder = tmp_path / "claims.jsonl", tmp_path / "check"
    collect = ["engine-check", "collect", str(tmp_path), "--name", "w"]
    assert encodebench_cli.main([*collect, "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"cases": 6}
    numbers = ["--expected-planted", "2", "--limit-planted", "2"]
    build = ["engine-check", "build", str(folder), "--claims", str(out), *numbers]
    assert encodebench_cli.main(build) == 0
    assert json.loads(capsys.readouterr().out) == {"cases": 6, "authors": 2}
    assert len(json.loads((folder / "key.json").read_text())["cases"]) == 6
