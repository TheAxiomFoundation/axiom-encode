"""``given`` in the encoder's draft: which case lends the facts, and what is refused.

The rules are made up. Where a case runs, it runs on the real engine, as main runs it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from axiom_encode.rules_engine_compat import run_rulespec_compile

from axiom_encode import borrowed_facts, cli, yaml_anchor_limit
from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_claude_api_context import _prompt_workspace
from tests.test_long_companion_retry import encode  # noqa: F401
from tests.test_try_records import ci_metrics

PLACE = "policies/made-up"
WORK, STAY, PAY, WHO, HELP, HOME = (
    f"us:{PLACE}/{name}" for name in ("work", "stay", "pay", "who", "help", "home")
)
WORKS, MAY_STAY, PAID = f"{WORK}#works", f"{STAY}#may_stay", f"{PAY}#counted_pay"
TAKES_PART, CARD = f"{WHO}#may_take_part", f"{WHO}#has_a_card"
EXEMPT, SMALL, CROWD = f"{WORK}#exempt", f"{HOME}#small", f"{HOME}#crowd"
AGE, HOURS, UNFIT = (f"{WORK}#input.{name}" for name in ("age", "hours", "unfit"))
CITIZEN, YEARS = f"{STAY}#input.citizen", f"{STAY}#input.years"
WAGES, IN_HOSPITAL = f"{PAY}#input.wages", f"{WHO}#input.in_hospital"
MEMBERS = f"{WHO}#relation.member_of_household"
LIVING, PRESENT = f"{HOME}#relation.member_of_home", f"{HOME}#input.present"
ASKED, ASKS = f"{HELP}#input.asked", f"{WHO}#input.asks"
FACTS = {UNFIT: False, AGE: 40, HOURS: 30, CITIZEN: False, YEARS: 5}
YES, NO = "holds", "not_holds"
MONEY = {"dtype": "Money", "unit": "USD"}


def _input(name: str, **changes: Any) -> dict[str, Any]:
    fact = {"name": name, "entity": "Person", "dtype": "Boolean", "period": "Month"}
    return {**fact, "description": "Made up.", **changes}


def _rule(name: str, *formulas: str, **changes: Any) -> dict[str, Any]:
    days = ("2026-01-01", "2026-10-01")
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "source": "made up",
        "versions": [
            {"effective_from": day, "formula": formula}
            for day, formula in zip(days, formulas)
        ],
        **changes,
    }


def _file(rules: list[dict], inputs: list[dict], imports: tuple[str, ...] = ()) -> dict:
    return {
        "format": "rulespec/v1",
        "imports": list(imports),
        "module": {"summary": "Made up."},
        "inputs": inputs,
        "rules": rules,
    }


def _list(name: str) -> dict[str, Any]:
    arguments = {"predicate": name, "arity": 2, "arguments": ["Person", "Household"]}
    kind = {"kind": "data_relation", "source": "made up"}
    return {"name": name, **kind, "data_relation": arguments}


def _files() -> dict[str, dict]:
    home = {"entity": "Household"}
    count, number = {"dtype": "Count"}, {"dtype": "Count", "entity": "Household"}
    return {
        "work": _file(
            [
                _rule("exempt", "unfit or age >= 60"),
                _rule("works", "exempt or hours >= 20", "exempt or hours >= 30"),
            ],
            [_input("unfit"), _input("age", **count), _input("hours", **count)],
        ),
        "stay": _file(
            [_rule("may_stay", "citizen or years >= 5")],
            [_input("citizen"), _input("years", **count)],
        ),
        "pay": _file(
            [_rule("counted_pay", "wages * 0.8", **MONEY)], [_input("wages", **MONEY)]
        ),
        "who": _file(
            [
                _list("member_of_household"),
                _rule("may_take_part", "works and may_stay and not in_hospital"),
                _rule(
                    "size", "count_where(member_of_household, may_take_part)", **number
                ),
                _rule("income", "sum(member_of_household.counted_pay)", **MONEY | home),
                _rule("has_a_card", "works and exempt"),
                _rule("gets_aid", "small and asks", **home),
                _rule("gets_more", "small and crowd > 1", **home),
            ],
            [_input("in_hospital"), _input("asks", **home)],
            (WORKS, EXEMPT, MAY_STAY, PAID, SMALL, CROWD),
        ),
        "home": _file(
            [
                _list("member_of_home"),
                _rule("crowd", "count_where(member_of_home, present)", **number),
                _rule("small", "crowd <= 2", **home),
            ],
            [_input("present")],
        ),
        "help": _file(
            [_rule("gets_help", "may_take_part and asked")],
            [_input("asked")],
            (TAKES_PART,),
        ),
    }


def _case(
    name: str, facts: dict, output: dict, given: Any = None, **changes: Any
) -> dict:
    stated = {} if given is None else {"given": given}
    case = {"name": name, "period": "2026-10", "input": facts, **stated}
    return {**case, "output": output, **changes}


def _present(*here: bool) -> list[dict[str, bool]]:
    return [{PRESENT: one} for one in here]


def _companions() -> dict[str, list[dict]]:
    def work(name: str, age: int, hours: int, answer: str) -> dict:
        facts = {UNFIT: False, AGE: age, HOURS: hours}
        return _case(name, facts, {WORKS: answer})

    def stay(name: str, answer: str, years: int) -> dict:
        return _case(name, {CITIZEN: False, YEARS: years}, {MAY_STAY: answer})

    return {
        "work": [
            work("thirty hours", 40, 30, "holds"),
            work("no hours", 40, 0, "not_holds"),
            work("sixty years old", 60, 0, "holds"),
        ],
        "stay": [stay("five years", "holds", 5), stay("one year", "not_holds", 1)],
        "pay": [
            _case("a hundred", {WAGES: 100}, {PAID: 80}),
            _case("some cents", {WAGES: 10.05}, {PAID: 8.04}),
        ],
        "home": [
            _case(
                "two of three", {LIVING: _present(True, False, True)}, {SMALL: "holds"}
            )
        ],
        "who": [
            _case(
                "nothing in the way", {**FACTS, IN_HOSPITAL: False}, {TAKES_PART: YES}
            )
        ],
    }


BOTH = {WORKS: YES, MAY_STAY: YES}
NEITHER = {WORKS: NO, MAY_STAY: YES}
MAY = _case("may", {IN_HOSPITAL: False}, {TAKES_PART: YES}, BOTH)
NO_WORK = _case("no work", {IN_HOSPITAL: False}, {TAKES_PART: NO}, NEITHER)


class Checkout:
    """A checkout with made-up files, and a draft of one of them."""

    def __init__(self, folder: Path, engine: Any):
        self.root, self.engine = folder.resolve() / "rulespec-us", engine
        self.files, self.companions = _files(), _companions()

    def path(self, name: str) -> Path:
        return self.root / "us" / PLACE / f"{name}.yaml"

    def write(self) -> None:
        for file, content in self.files.items():
            self.path(file).parent.mkdir(parents=True, exist_ok=True)
            self.path(file).write_text(yaml.safe_dump(content, sort_keys=False))
            cases = yaml.safe_dump(self.companions.get(file, []), sort_keys=False)
            self.path(file).with_name(f"{file}.test.yaml").write_text(cases)

    def compiled(self, name: str) -> tuple[Path, dict]:
        self.write()
        artifact = self.root.parent / f"{name}.json"
        result = run_rulespec_compile(
            binary=self.engine.binary,
            program=self.path(name),
            rulespec_roots=[self.root],
            output=artifact,
            cwd=self.engine.root,
            env={"PATH": "/usr/bin:/bin"},
        )
        assert result.returncode == 0, result.stderr
        return artifact, json.loads(artifact.read_text())

    def pipeline(self, release: Any = None) -> vp.ValidatorPipeline:
        return vp.ValidatorPipeline(
            policy_repo_path=self.root / "us",
            axiom_rules_path=self.engine.root if self.engine else self.root,
            local_corpus_release=release,
            enable_oracles=False,
            enforce_repository_layout=False,
        )

    def written(self, *cases: Any, file: str = "who", roots: tuple = ()) -> list[dict]:
        """The cases of a draft, as they stand in the file that is checked."""

        self.companions[file] = list(cases)
        self.write()
        test_file = self.path(file).with_name(f"{file}.test.yaml")
        before = test_file.read_bytes()
        count, self.why = borrowed_facts.write_facts(
            f"us:{PLACE}/{file}",
            self.path(file),
            test_file,
            policy_repo_path=self.root / "us",
            axiom_rules_path=self.root,
            rulespec_dependency_roots=roots,
        )
        assert count or test_file.read_bytes() == before
        return yaml.safe_load(test_file.read_text())

    def program(self, file: str) -> borrowed_facts._Program:
        address = f"us:{PLACE}/{file}"
        return borrowed_facts._Program(self.pipeline(), address, self.path(file))

    def run(self, *cases: Any, file: str = "who") -> list[str]:
        """What the validator says about the written cases. The command agrees."""

        self.companions[file] = self.written(*cases, file=file)
        artifact, compiled = self.compiled(file)
        keys = vp.given_key_issues(self.companions[file])
        issues = self.pipeline()._run_rulespec_test_cases(
            rules_file=self.path(file),
            compiled_path=artifact,
            compiled_payload=compiled,
            cases=self.companions[file],
        )
        command = cli._execute_rulespec_test_file(
            self.path(file).with_name(f"{file}.test.yaml"),
            binary=self.engine.binary,
            axiom_rules_path=self.engine.root,
            env={"PATH": "/usr/bin:/bin"},
            rulespec_roots=[self.root],
            tmp_path=artifact.parent,
            compiled_cache={self.path(file): (artifact, compiled)},
            policy_repo_path=self.root / "us",
        )
        said = [failure["message"] for failure in command["failures"]]
        assert said[: len(keys)] == keys and len(said) == len(keys) + len(issues)
        return list(map(str, issues))

    def refused(self, *cases: Any, file: str = "who", roots: tuple = ()) -> str:
        """Why the last case stays as it is."""

        assert self.written(*cases, file=file, roots=roots)[-1] == cases[-1]
        return self.why[-1]


@pytest.fixture
def checkout(tmp_path, real_engine) -> Checkout:
    return Checkout(tmp_path, real_engine)


@pytest.fixture
def files(tmp_path) -> Checkout:
    return Checkout(tmp_path, None)


# --- what the encoder writes ---------------------------------------------------------


def test_the_facts_and_the_named_results_stand_in_the_finished_case(files):
    """Of the facts that the lender has, only those behind the results."""

    files.companions["work"][1]["input"] |= {WAGES: 5, f"{WORK}#input.tall": True}
    typed = _case("typed", {**FACTS, IN_HOSPITAL: True}, {TAKES_PART: NO})
    facts = {**FACTS, IN_HOSPITAL: False, HOURS: 0}
    assert files.written(NO_WORK, typed) == [
        _case("no work", facts, {TAKES_PART: NO, **NEITHER}),
        typed,
    ]
    assert files.why == []


def test_the_program_works_out_the_named_result_too(checkout):
    assert checkout.run(MAY, NO_WORK) == []
    [message] = checkout.run({**MAY, "output": {TAKES_PART: NO}})
    assert "expected not_holds, got holds" in message


def test_the_named_result_has_to_hold_on_the_day_of_the_case(checkout):
    """Twenty hours were enough until September, and the lender's case is from then."""

    facts = {UNFIT: False, AGE: 40, HOURS: 20}
    checkout.companions["work"] = [
        _case("twenty hours", facts, {WORKS: YES}, period="2026-09")
    ]
    assert checkout.run({**MAY, "period": "2026-09"}) == []
    assert any(f"`{WORKS}` expected holds" in text for text in checkout.run(MAY))


@pytest.mark.parametrize(
    "changes",
    [
        {"output": [{TAKES_PART: NO}]},
        {"output": {}},
        {"output": None},
        {"input": [IN_HOSPITAL]},
        {"tables": {"Person": []}},
        {"given": [WORKS]},
        {"given": {}},
        {"given": None},
        {"given": WORKS},
    ],
)
def test_another_shape_is_left_to_the_checks(files, changes):
    """The encoder changes nothing, so no assertion of the case gets lost."""

    case = {**MAY, "input": FACTS | {IN_HOSPITAL: True}, **changes}
    assert files.written(case) == [case] and files.why == []
    [message] = vp.given_key_issues([case, {"name": "typed"}, "no case"])
    assert "`may` has `given`" in message
    assert message.check == "tests:borrowed-facts/refused"


def test_the_runner_refuses_an_output_that_is_no_mapping(checkout):
    message = "Test case `may` output must be a mapping."
    assert message in checkout.run({**MAY, "output": [{TAKES_PART: NO}]})


def test_an_assertion_of_the_draft_stays_as_it_was_written(files):
    output = {f"{WHO}#income": 80, PAID: "80"}
    [case] = files.written(_case("pay", {}, output, {PAID: 80}))
    assert case["output"] == output and case["input"] == {WAGES: 100}


def test_a_row_of_a_list_can_not_name_a_result(files):
    rows = [{IN_HOSPITAL: False, "given": BOTH}]
    size = _case("size", {MEMBERS: rows}, {f"{WHO}#size": 1})
    assert files.written(size) == [size] and files.why == []


# --- which case lends ----------------------------------------------------------------


def test_the_first_case_that_agrees_lends(files):
    assert files.written(MAY)[0]["input"][HOURS] == 30
    older = {**MAY, "input": {IN_HOSPITAL: False, AGE: 60}}
    assert files.written(older)[0]["input"][HOURS] == 0
    message = files.refused({**MAY, "input": {AGE: 41}})
    assert "`age` is 40 in the case `thirty hours` and 41 here" in message


def test_one_case_lends_for_all_results_of_a_file(files):
    both = {**MAY, "given": {**BOTH, EXEMPT: YES}}
    message = files.refused(both)
    assert f"no case asserts `{WORKS}` as holds and `{EXEMPT}` as holds" in message
    files.companions["work"][2]["output"][EXEMPT] = YES
    assert files.written(both)[0]["input"][AGE] == 60


def test_a_case_of_the_draft_lends_first(checkout):
    """Any one that gives its facts itself, also beside its own results."""

    facts = {**FACTS, AGE: 50, HOURS: 0, IN_HOSPITAL: False}
    whole = _case("whole", facts, {TAKES_PART: NO, WORKS: NO, MAY_STAY: YES})
    assert checkout.written(whole, NO_WORK)[1]["input"] == facts
    checkout.companions |= {"work": [], "stay": []}
    assert checkout.run(whole, NO_WORK) == []
    assert "no case asserts" in checkout.refused(
        {**whole, "given": {EXEMPT: NO}}, NO_WORK
    )


def _ages(checkout: Checkout, *lent: int) -> dict[str, Any]:
    """Two files that each ask for the age, as real files do, and a case for both."""

    adult, child = (f"us:{PLACE}/{name}" for name in ("adult", "child"))
    for name, formula in (("adult", "age >= 18"), ("child", "age < 12")):
        rules, ages = [_rule(f"{name}_rate", formula)], [_input("age", dtype="Count")]
        checkout.files[name] = _file(rules, ages)
    no_adult, is_child = {f"{adult}#adult_rate": NO}, {f"{child}#child_rate": YES}
    checkout.companions["adult"] = [
        _case(f"aged {age}", {f"{adult}#input.age": age}, no_adult) for age in lent
    ]
    checkout.companions["child"] = [
        _case("aged 5", {f"{child}#input.age": 5}, is_child)
    ]
    rate = _rule("child_only", "child_rate and not adult_rate")
    checkout.files["rate"] = _file([rate], [], (*no_adult, *is_child))
    output = {f"us:{PLACE}/rate#child_only": YES}
    return _case("child", {}, output, no_adult | is_child)


def test_the_lenders_of_two_files_agree_by_the_name_that_the_engine_reads(
    checkout, monkeypatch
):
    assert checkout.run(_ages(checkout, 16, 5), file="rate") == []
    message = checkout.refused(_ages(checkout, 16, 17), file="rate")
    assert "`age` is 5 in the case `aged 5` and 16 here" in message
    monkeypatch.setattr(borrowed_facts, "MOST_TRIES", 1)
    assert "`age` is 5" in checkout.refused(_ages(checkout, 16, 5), file="rate")


def test_a_fact_that_is_not_behind_the_result_may_differ(checkout):
    checkout.companions["work"][1]["input"][WAGES] = 5
    facts = {IN_HOSPITAL: False, WAGES: 100}
    assert checkout.run({**NO_WORK, "input": facts}) == []


@pytest.mark.parametrize(
    ("address", "hours", "same"),
    [
        (f"{WORK}#works.input.hours", 30, True),
        (f"{WHO}#input.hours", "30.0", True),
        (f"{WORK}#works.input.hours", 10, False),
        (HOURS, True, False),
    ],
)
def test_facts_agree_as_the_runner_reads_them(files, address, hours, same):
    """By the last part of the address, and a number by its value."""

    case = {**MAY, "input": {IN_HOSPITAL: False, address: hours}}
    [found] = files.written(case)
    assert ("given" not in found) is same
    if same:
        rest = {key: value for key, value in FACTS.items() if key != HOURS}
        assert found["input"] == {**case["input"], **rest}


def test_a_lender_with_two_values_for_a_fact_does_not_lend(files):
    files.companions["work"][0]["input"][f"{WORK}#works.input.hours"] = 10
    assert files.written(MAY)[0]["input"][AGE] == 60
    del files.companions["work"][2]
    assert "`hours` has two values in one case" in files.refused(MAY)


def test_a_list_is_taken_whole_and_a_list_that_is_there_is_the_same(checkout):
    aid = _case("aid", {ASKS: True}, {f"{WHO}#gets_aid": YES}, {SMALL: YES})
    assert checkout.run(aid) == []
    three = _present(True, False, True)
    assert checkout.written(aid)[0]["input"][LIVING] == three
    assert checkout.run({**aid, "input": {ASKS: True, LIVING: three}}) == []


@pytest.mark.parametrize("change", ["none", "name", "other fact", "order", "row"])
def test_two_lists_are_the_same_in_every_row_and_field(files, change):
    age = f"{HOME}#input.age"
    rows = [
        {"id": "Mary", PRESENT: True, age: 40},
        {"id": "Lou", PRESENT: True, age: 4},
    ]
    files.companions["home"] = [_case("two", {LIVING: rows}, {SMALL: YES})]
    here = [dict(row) for row in rows]
    if change == "name":
        here[0]["id"] = "Ann"
    elif change == "other fact":
        here[0][age] = 41
    elif change == "order":
        here.reverse()
    elif change == "row":
        here.pop()
    case = _case("aid", {ASKS: True, LIVING: here}, {f"{WHO}#gets_aid": YES})
    case["given"] = {SMALL: YES}
    if change == "none":
        assert files.written(case)[0]["input"] == case["input"]
    else:
        assert "`member_of_home` is [{" in files.refused(case)


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"given": {WORKS: NO, MAY_STAY: True}}, f"asserts `{MAY_STAY}` as True"),
        ({"given": {PAID: 79.99}}, f"asserts `{PAID}` as 79.99"),
        ({"given": {PAID: [80, 8.04]}}, f"no case asserts `{PAID}` as [80, 8.04]"),
        ({"given": {WORKS: None}}, "needs one value"),
        ({"given": {f"{WORK}#nothing": YES}}, "isn't a rule of an imported file"),
        ({"given": {f"us:{PLACE}/gone#rule": YES}}, "isn't a rule of an imported"),
        ({"given": {f"us:../us/{PLACE}/work#works": YES}}, "isn't a rule of an"),
        ({"given": {CARD: YES}}, "isn't a rule of an imported file"),
        ({"given": {f"{WORK}#size": 0}}, "this file has a rule `size` itself"),
        ({"output": {TAKES_PART: YES, WORKS: NO}}, "the same as under `output`"),
    ],
)
def test_a_result_that_can_not_be_written_out(files, changes, why):
    files.files["work"]["rules"].append(_rule("size", "1"))
    assert why in files.refused({**MAY, "given": BOTH, **changes})


# --- the program behind a result -------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"imports": [{"target": WORK, "symbols": ["works"]}]}, "can't be followed"),
        ({"imports": {WORK: ["works"]}}, "can't be followed"),
        ({"module": {"kind": "composition"}}, "can't be followed"),
        ({"rules": None}, "can't be followed"),
        ({"rules": ["works"]}, "can't be followed"),
        ({"module": 5}, "can't be followed"),
        ({"imports": [f"us:{PLACE}/gone#rule"]}, "isn't there"),
    ],
)
def test_a_program_that_can_not_be_followed(files, change, why):
    files.files["who"] |= change
    assert why in files.refused(MAY)


def test_an_import_is_found_where_the_validator_finds_it(files, tmp_path):
    """Here in a second checkout, which the validator is told of."""

    files.write()
    checkout = tmp_path / "rulespec-uk"
    rules = checkout / "uk" / PLACE / "ok.yaml"
    rules.parent.mkdir(parents=True)
    rules.write_text(yaml.safe_dump(_file([_rule("ok", "works")], [], (WORKS,))))
    companion = rules.with_name("ok.test.yaml")
    ok = f"uk:{PLACE}/ok"
    companion.write_text(
        yaml.safe_dump([_case("ok", {}, {f"{ok}#ok": YES}, {WORKS: YES})])
    )
    paths = {"policy_repo_path": checkout / "uk", "axiom_rules_path": tmp_path}
    found = [
        borrowed_facts.write_facts(
            ok, rules, companion, rulespec_dependency_roots=roots, **paths
        )
        for roots in ((), (files.root,))
    ]
    assert found[0][0] == 0 and "isn't there" in found[0][1][0]
    assert found[1] == (1, [])


def _read_by(program: dict, name: str) -> set[str]:
    """The facts and lists that a rule of a compiled program reads, by bare name."""

    rules = {rule["name"]: rule for rule in program["derived"]}
    lists = {relation["name"]: relation for relation in program["relations"]}
    found, done, nodes = set(), {name}, [rules[name]]
    while nodes:
        node = nodes.pop()
        if isinstance(node, list):
            nodes += node
        elif isinstance(node, dict):
            if node.get("kind") == "derived" and node["name"] not in done:
                done.add(node["name"])
                nodes.append(rules[node["name"]])
            elif node.get("kind") in ("input", "input_or_else"):
                found.add(node["name"])
            for key in ("relation", "source_relation", "member_relation"):
                if isinstance(node.get(key), str) and node[key] not in found:
                    found.add(node[key])
                    nodes.append(lists[node[key]])
            nodes += node.values()
    return {item.rpartition("#relation.")[2] for item in found}


def test_the_rule_files_name_every_fact_that_the_program_reads(checkout):
    for file in ("who", "help"):
        compiled = checkout.compiled(file)[1]["program"]
        program = checkout.program(file)
        for rule in compiled["derived"]:
            read = _read_by(compiled, rule["name"])
            assert read and read <= program.behind([rule["id"]])
    behind = checkout.program("who").behind([WORKS])
    assert {"unfit", "age", "hours"} <= behind and not {"years", "wages"} & behind


# --- the size of the companion ---------------------------------------------------------


def test_the_cases_are_measured_before_they_are_written(files, monkeypatch):
    """Each case gets the whole list. Written once and repeated, it would be short."""

    rows = [{PRESENT: False, f"{HOME}#input.note": "x" * 1000} for _ in range(40)]
    files.companions["home"] = [_case("many", {LIVING: rows}, {SMALL: YES})]
    aid = _case("aid", {ASKS: True}, {f"{WHO}#gets_aid": YES}, {SMALL: YES})
    cases = [{**aid, "name": f"aid {number}"} for number in range(5)]
    found = files.written(*cases)
    text = files.path("who").with_name("who.test.yaml").read_text()
    assert [case["input"][LIVING] for case in found] == [rows] * 5
    assert len(text) > 200_000 and "*id" not in text
    for limit in (len(text) - 1, 100_000):
        for module in (borrowed_facts, yaml_anchor_limit):
            monkeypatch.setattr(module, "MAX_WRITTEN_OUT_BYTES", limit)
        assert files.written(*cases) == cases
        assert "the cases have more than" in files.why[-1]


# --- a finished file never has the key -------------------------------------------------


def _release(checkout: Checkout) -> Any:
    corpus = checkout.root.parent / "axiom-corpus"
    rows = corpus / "data/corpus/provisions/us/policy"
    rows.mkdir(parents=True)
    row = {
        "id": "test",
        "citation_path": "us/policy/made-up",
        "body": "Made up.",
        "jurisdiction": "us",
        "document_class": "policy",
        "version": "test-version",
        "source_path": "sources/us/policy/test",
        "source_as_of": "2026-01-01",
        "expression_date": "2026-01-01",
    }
    (rows / "test-version.jsonl").write_text(json.dumps(row) + "\n")
    return bind_test_corpus_release(
        corpus, "test-release", [("us", "policy", "test-version")]
    )


def test_a_finished_companion_can_not_have_the_key(checkout, monkeypatch):
    """Not even in a case that the encoder could write out. Nobody looks for facts."""

    monkeypatch.setattr(borrowed_facts, "_Draft", None)
    checkout.companions["who"] = [MAY, NO_WORK]
    checkout.compiled("who")
    result = checkout.pipeline(_release(checkout))._run_rulespec_ci(
        checkout.path("who")
    )
    found = [issue for issue in result.issues if "has `given`" in issue]
    assert [issue.check for issue in found] == ["tests:borrowed-facts/refused"] * 2


def test_a_companion_without_the_key_keeps_its_bytes(files, monkeypatch):
    monkeypatch.setattr(borrowed_facts, "_Draft", None)
    typed = _case("given by hand", {IN_HOSPITAL: True}, {TAKES_PART: NO})
    assert files.written(typed, "no case") == [typed, "no case"] and files.why == []
    assert vp.given_key_issues([typed, "no case"]) == []


# --- the encoder's run -----------------------------------------------------------------

LAW, OTHER = "us:statutes/26/1/j/2", "us:statutes/26/1/b"


def _pair(note: str, *cases: dict) -> str:
    """An answer of the model: a file that imports a result, and its cases."""

    module = _file([_rule("ok", "works and asked")], [], (f"{OTHER}#works",))
    module["module"]["summary"] = note
    tests = yaml.safe_dump(list(cases), sort_keys=False)
    return (
        f"=== FILE: 2.yaml ===\n{yaml.safe_dump(module, sort_keys=False)}"
        f"=== FILE: 2.test.yaml ===\n{tests}"
    )


def _other(content_root: Path) -> None:
    path = content_root / "statutes" / "26" / "1" / "b.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    rule = _file([_rule("works", "hours >= 30")], [_input("hours", dtype="Count")])
    path.write_text(yaml.safe_dump(rule))
    lends = _case("thirty", {f"{OTHER}#input.hours": 30}, {f"{OTHER}#works": YES})
    path.with_name("b.test.yaml").write_text(yaml.safe_dump([lends]))


ASKED_HERE, OK = {f"{LAW}#input.asked": True}, {f"{LAW}#ok": YES}
SHORT = _case("first", ASKED_HERE, OK, {f"{OTHER}#works": YES})
WHOLE = _case(
    "first",
    {**ASKED_HERE, f"{OTHER}#input.hours": 30},
    {**OK, f"{OTHER}#works": YES},
)


def _last_hash(repairs: list[dict]) -> str:
    return [one for one in repairs if one["file"] == "2.test.yaml"][-1]["after_sha256"]


def test_every_check_and_the_next_prompt_have_the_whole_case(
    encode,  # noqa: F811
    tmp_path,
):
    _other(tmp_path / "rulespec-us" / "us")
    unknown = {**SHORT, "name": "second", "given": {f"{OTHER}#works": NO}}
    findings = [("the first finding",), ("the second finding",), ()]
    second = {**SHORT, "name": "second"}
    answers = [
        _pair("one", SHORT, unknown),
        _pair("two", second),
        _pair("three", second),
    ]
    run = encode(answers, findings)

    assert run.exit_code == 0
    assert run.cases(1) == {"first": WHOLE, "second": unknown}
    assert "keeps `given`: no case asserts" in run.prompts[1]
    assert yaml.safe_load(run.shown(2)) == [WHOLE, unknown]
    assert run.cases(2) == {"first": WHOLE, "second": {**WHOLE, "name": "second"}}
    assert run.cases(3) == run.cases(2)
    assert "borrowed_facts" in str(run.outcome["pipeline_repairs"])
    last = hashlib.sha256(run.checked[-1]).hexdigest()
    assert _last_hash(run.outcome["pipeline_repairs"]) == last


@pytest.mark.parametrize("draft", [SHORT, WHOLE])
def test_the_record_of_a_source_run_ends_with_the_checked_file(
    tmp_path, monkeypatch, draft
):
    """With `given` and without it. Staging writes out the row that stands twice."""

    content = tmp_path / "rulespec-us" / "us"
    _other(content)
    row = {f"{LAW}#input.note": 1}
    rows = {f"{LAW}#relation.rows": [row, row]}
    text = _pair("one", {**draft, "input": rows | draft["input"]})
    assert "*id001" in text
    monkeypatch.setattr(evals, "_context_import_probe", lambda *a, **k: None)
    monkeypatch.setattr(
        evals._surrounding_context, "surrounding_context", lambda *a: None
    )
    monkeypatch.setattr(
        evals,
        "_run_prompt_eval",
        lambda *a, **k: evals.EvalPromptResponse(text=text, duration_ms=1),
    )
    monkeypatch.setattr(evals, "evaluate_artifact", lambda **k: ci_metrics([]))
    result = evals._run_single_source_eval(
        source_identifier="us/statute/26/1/j/2",
        source_text="Made up.",
        runner=evals.parse_runner_spec("codex:gpt-6.2-sol"),
        output_root=tmp_path / "out",
        policy_path=content,
        source_metadata_payload=None,
        provision_metadata={},
        amendment_documents=(),
        runtime_axiom_rules_path=content,
        mode="repo-augmented",
        extra_context_paths=[],
        oracle="none",
        policyengine_runtime=None,
        policyengine_rule_hint=None,
        local_corpus_release=None,
    )
    checked = Path(result.output_file).with_name("2.test.yaml").read_bytes()
    [case] = yaml.safe_load(checked)
    assert case == {**WHOLE, "input": rows | WHOLE["input"]}
    assert _last_hash(result.pipeline_repairs) == hashlib.sha256(checked).hexdigest()


def test_only_a_prompt_for_free_cases_says_how_to_name_a_result(tmp_path):
    workspace, items = _prompt_workspace(tmp_path, ["Made up.\n"])
    candidate = evals.ValidationRetryCandidate("rules: []\n", "[]\n")
    contract = {"name": "wanted", "period": "2026-10", "input": {}}
    contract["required_output"] = OK

    def prompt(**route: Any) -> str:
        return evals._build_eval_prompt(
            "uk/statute/2020/1/section/1",
            "cold",
            workspace,
            items,
            "statutes/2020/1/1.yaml",
            include_tests=True,
            runner_backend="codex",
            **route,
        )

    exact = {"required_test_case_contracts": (contract,)}
    only = {
        "validation_retry_candidate": candidate,
        "repair_candidate_tests_only": True,
    }
    assert borrowed_facts.INSTRUCTION in prompt()
    assert borrowed_facts.INSTRUCTION in prompt(validation_retry_candidate=candidate)
    assert "`given`" not in prompt(**exact)
    assert "`given`" not in prompt(**only) + prompt(**only, **exact)
