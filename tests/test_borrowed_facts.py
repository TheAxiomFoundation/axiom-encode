"""``given`` in the encoder's draft: which case lends the facts, and what is refused.

The rules are made up. Where a case runs, it runs on the real engine, as main runs it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from axiom_encode import borrowed_facts, cli
from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.prompts import encoder
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_long_companion_retry import answer, encode  # noqa: F401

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
            axiom_rules_path=self.engine.root,
            local_corpus_release=release,
            enable_oracles=False,
            enforce_repository_layout=False,
        )

    def written(self, *cases: Any, file: str = "who") -> list[dict]:
        """The cases of a draft, as they stand in the file that is checked."""

        self.companions[file] = list(cases)
        self.write()
        test_file = self.path(file).with_name(f"{file}.test.yaml")
        self.drafts = borrowed_facts.write_facts(
            self.path(file),
            test_file,
            content_root=self.root / "us",
            relative=Path(PLACE, f"{file}.yaml"),
        )
        return yaml.safe_load(test_file.read_text())

    def run(self, *cases: Any, file: str = "who") -> list[str]:
        """What the validator says about the written cases. The command agrees."""

        self.companions[file] = self.written(*cases, file=file)
        artifact, compiled = self.compiled(file)
        finished, refused = borrowed_facts.finished(
            self.companions[file],
            rules_file=self.path(file),
            content_root=self.root / "us",
        )
        issues = refused + self.pipeline()._run_rulespec_test_cases(
            rules_file=self.path(file),
            compiled_path=artifact,
            compiled_payload=compiled,
            cases=finished,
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
        assert said[: len(refused)] == refused and len(said) == len(issues)
        return list(map(str, issues))

    def refused(self, *cases: Any, file: str = "who") -> str:
        """Why the one case that keeps the key does."""

        finished, [message] = borrowed_facts.finished(
            self.written(*cases, file=file),
            rules_file=self.path(file),
            content_root=self.root / "us",
        )
        assert len(finished) == len(cases) - 1 and not borrowed_facts.used(finished)
        assert message.startswith("[tests:borrowed-facts] Test case `")
        return str(message)


@pytest.fixture
def checkout(tmp_path, real_engine) -> Checkout:
    return Checkout(tmp_path, real_engine)


# --- what the encoder writes ---------------------------------------------------------


def test_the_facts_and_the_named_results_stand_in_the_finished_case(checkout):
    """Of the facts that the lender has, only those behind the results."""

    checkout.companions["work"][1]["input"] |= {WAGES: 5, f"{WORK}#input.tall": True}
    typed = _case("typed", {**FACTS, IN_HOSPITAL: True}, {TAKES_PART: NO})
    assert checkout.written(NO_WORK, typed) == [
        _case(
            "no work",
            {**FACTS, IN_HOSPITAL: False, HOURS: 0},
            {TAKES_PART: NO, **NEITHER},
        ),
        typed,
    ]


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


def test_a_person_of_a_list_takes_the_facts_of_a_case_beside_it(checkout):
    """A household's case can't assert a person's result. The person's own case does."""

    person = {**FACTS, IN_HOSPITAL: False}
    works = _case("works", person, {TAKES_PART: YES, **BOTH})
    idle = _case("idle", {**person, HOURS: 0}, {TAKES_PART: NO, **NEITHER})
    rows = [{IN_HOSPITAL: False, "given": given} for given in (BOTH, NEITHER)]
    size = _case("size", {MEMBERS: rows}, {f"{WHO}#size": 1})
    assert checkout.run(works, idle, size) == []
    found = checkout.written(works, idle, size)[2]
    assert found["input"][MEMBERS] == [person, {**person, HOURS: 0}]
    assert found["output"] == size["output"]
    for cases in ([size], [works, idle, {**size, "period": "2026-11"}]):
        message = checkout.refused(*cases)
        assert "no case of this file and its period shows" in message
    del idle["input"][AGE]
    rows[1][AGE] = 40
    assert "it doesn't give `age`" in checkout.refused(works, idle, size)


def test_a_result_about_another_kind_belongs_in_a_row(checkout):
    size = _case("size", {MEMBERS: []}, {f"{WHO}#size": 0}, {WORKS: YES})
    message = checkout.refused(size)
    assert "is about a Person" in message and "results about a Household" in message


# --- which case lends ----------------------------------------------------------------


def test_the_first_case_that_agrees_lends(checkout):
    assert checkout.written(MAY)[0]["input"][HOURS] == 30
    older = {**MAY, "input": {IN_HOSPITAL: False, AGE: 60}}
    assert checkout.written(older)[0]["input"][HOURS] == 0
    assert checkout.run(older) == []


def test_one_case_lends_for_all_results_of_a_file(checkout):
    both = {**MAY, "given": {**BOTH, EXEMPT: YES}}
    assert f"no case shows `{WORKS}` as holds and `{EXEMPT}`" in checkout.refused(both)
    checkout.companions["work"][2]["output"][EXEMPT] = YES
    assert checkout.written(both)[0]["input"][AGE] == 60


def test_a_case_of_the_draft_lends_first(checkout):
    """Any one that gives its facts itself, also beside its own results."""

    facts = {**FACTS, AGE: 50, HOURS: 0, IN_HOSPITAL: False}
    whole = _case("whole", facts, {TAKES_PART: NO, WORKS: NO, MAY_STAY: YES})
    names = _case("names", {}, {WORKS: NO}, {EXEMPT: NO})
    found = checkout.written(names, whole, NO_WORK)
    assert found[2]["input"] == {**facts} and "given" in found[0]
    checkout.companions |= {"work": [], "stay": []}
    assert checkout.run(whole, NO_WORK) == []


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


def test_the_lenders_of_two_files_agree_by_the_name_that_the_engine_reads(checkout):
    assert checkout.run(_ages(checkout, 16, 5), file="rate") == []
    message = checkout.refused(_ages(checkout, 16, 17), file="rate")
    assert "`age` is 5 there and 16 here" in message


def test_a_fact_that_is_not_behind_the_result_may_differ(checkout):
    checkout.companions["work"][1]["input"][WAGES] = 5
    facts = {IN_HOSPITAL: False, WAGES: 100}
    assert checkout.run({**NO_WORK, "input": facts}) == []


def test_not_every_set_of_cases_is_tried(checkout, monkeypatch):
    monkeypatch.setattr(borrowed_facts, "MOST_TRIES", 1)
    assert "no case after 1 tries" in checkout.refused(MAY)


# --- what the case has to give itself --------------------------------------------------


def test_a_fact_that_the_case_itself_reads_has_to_stand_in_it(checkout):
    """Otherwise its answer would hang on the case that lends."""

    card = _case("card", {}, {f"{WHO}#has_a_card": NO}, {WORKS: YES})
    assert "own results also read" in checkout.refused(card)
    facts = {UNFIT: False, AGE: 60}
    assert f"also read `{AGE}`" in checkout.refused({**card, "input": {UNFIT: False}})
    assert (
        checkout.run({**card, "input": facts, "output": {f"{WHO}#has_a_card": YES}})
        == []
    )


def test_the_index_of_a_table_is_such_a_fact(checkout):
    band = {"name": "band", "kind": "parameter", "dtype": "Money", "unit": "USD"}
    values = [{"effective_from": "2026-01-01", "values": {40: 8, 50: 12}}]
    band |= {"indexed_by": "age", "source": "made up", "versions": values}
    checkout.files["who"]["rules"].append(band)
    case = _case("band", {}, {f"{WHO}#band": 8}, {WORKS: YES})
    assert f"also read `{AGE}`" in checkout.refused(case)


@pytest.mark.parametrize("here", [True, False])
def test_a_fact_with_the_name_of_the_result_is_not_forgotten(tmp_path, here):
    """In the file itself, or two files down. The engine allows both."""

    checkout = Checkout(tmp_path, None)
    a, b = f"us:{PLACE}/a", f"us:{PLACE}/b"
    checkout.files["a"] = _file([_rule("income", "wages")], [_input("wages")])
    checkout.files["b"] = _file([_rule("tax", "income * 2")], [_input("income")])
    checkout.files["c"] = _file(
        [_rule("payment", "income + 1" if here else "income + tax")],
        [_input("income")] if here else [],
        (f"{a}#income", *(() if here else (f"{b}#tax",))),
    )
    checkout.write()
    payment, income = [f"us:{PLACE}/c#payment"], [f"{a}#income"]
    program = borrowed_facts._Program(
        checkout.root, f"us:{PLACE}/c", checkout.files["c"]
    )
    assert {"income", "wages"} <= program.reads(payment, past=income)


def test_a_list_is_taken_whole(checkout):
    aid = _case("aid", {ASKS: True}, {f"{WHO}#gets_aid": YES}, {SMALL: YES})
    more = _case("more", {}, {f"{WHO}#gets_more": YES}, {SMALL: YES})
    assert checkout.run(aid) == []
    assert checkout.written(aid)[0]["input"][LIVING] == _present(True, False, True)
    assert f"also read `{LIVING}`" in checkout.refused(more)
    assert checkout.run({**more, "input": {LIVING: _present(True, False, True)}}) == []
    for other in (_present(True, True), _present(True, True, False)):
        message = checkout.refused({**more, "input": {LIVING: other}})
        assert "is [{" in message and "`two of three`" in message
    rows = {MEMBERS: [{IN_HOSPITAL: False, "given": {SMALL: YES}}]}
    message = checkout.refused(_case("row", rows, {f"{WHO}#size": 0}))
    assert "a row can't hold the list" in message


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"given": {WORKS: NO, MAY_STAY: True}}, f"shows `{MAY_STAY}` as True"),
        ({"given": {PAID: 79.99}}, f"shows `{PAID}` as 79.99"),
        ({"given": {PAID: -80}}, f"shows `{PAID}` as -80"),
        ({"given": {PAID: [80, 8.04]}}, "needs one value"),
        ({"given": {f"{WORK}#nothing": None}}, "needs one value"),
        ({"given": {f"{WORK}#nothing": YES}}, "no case shows"),
        ({"given": {f"us:{PLACE}/gone#rule": YES}}, "no case shows"),
        ({"given": {f"us:../us/{PLACE}/work#works": YES}}, "no case shows"),
        ({"given": {CARD: YES}}, "this file has a rule `has_a_card` itself"),
        ({"given": {f"{WORK}#size": 0}}, "this file has a rule `size` itself"),
        ({"output": {TAKES_PART: YES, WORKS: NO}}, "has another value for"),
        ({"given": [WORKS]}, "names no result"),
        ({"given": None}, "names no result"),
        ({"input": [IN_HOSPITAL]}, "isn't a mapping"),
        ({"input": {AGE: 41, IN_HOSPITAL: False}}, "`age` is 40 there and 41 here"),
        ({"tables": {"Person": []}}, "can't have `tables`"),
    ],
)
def test_what_cannot_be_replaced_stays_and_is_refused(tmp_path, changes, why):
    checkout = Checkout(tmp_path, None)
    case = {**MAY, "given": BOTH, **changes}
    assert why in checkout.refused(case)
    assert checkout.written(case) == [case] and checkout.drafts == {}


@pytest.mark.parametrize("change", ["composition", "missing", "two keys"])
def test_a_program_that_the_rule_files_do_not_show_whole_is_refused(tmp_path, change):
    checkout = Checkout(tmp_path, None)
    if change == "composition":
        checkout.files["stay"]["module"]["kind"] = "composition"
    elif change == "missing":
        checkout.files["who"]["imports"].append(f"us:{PLACE}/gone#rule")
    if change != "two keys":
        assert "can't be followed from here" in checkout.refused(MAY)
        return
    checkout.written(MAY)
    lender = checkout.path("work").with_name("work.test.yaml")
    lender.write_text(
        lender.read_text().replace(f"{HOURS}: 30", f"{HOURS}: 30\n    {HOURS}: 7")
    )
    _, [message] = borrowed_facts.finished(
        [MAY], rules_file=checkout.path("who"), content_root=checkout.root / "us"
    )
    assert "no case shows" in message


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
        program = borrowed_facts._Program(
            checkout.root, f"us:{PLACE}/{file}", checkout.files[file]
        )
        for rule in compiled["derived"]:
            read = _read_by(compiled, rule["name"])
            assert read and read <= program.reads([rule["id"]])
    who = [f"{WHO}#may_take_part"]
    facts = {"unfit", "age", "hours", "citizen", "years", "in_hospital"}
    assert facts <= program.reads(who) and "wages" not in program.reads(who)
    assert program.reads(who, past=BOTH) & facts == {"in_hospital"}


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


def test_a_finished_companion_can_not_have_the_key(checkout):
    """Not even a case that the encoder could still replace."""

    place = {"rules_file": checkout.path("who"), "content_root": checkout.root / "us"}
    checkout.companions["who"] = [MAY, NO_WORK]
    artifact, compiled = checkout.compiled("who")
    cases, [refusal] = borrowed_facts.finished([MAY, {"name": "typed"}], **place)
    assert cases == [{"name": "typed"}]
    assert "Only the encoder's draft can have it" in refusal
    assert refusal.check == "tests:borrowed-facts/refused"
    result = checkout.pipeline(_release(checkout))._run_rulespec_ci(
        checkout.path("who")
    )
    assert sum("Only the encoder's draft" in issue for issue in result.issues) == 2


def test_a_companion_without_the_key_is_left_alone(tmp_path, monkeypatch):
    checkout = Checkout(tmp_path, None)
    monkeypatch.setattr(borrowed_facts, "_Draft", None)
    cases = [_case("typed", {"input": [{"a": 1}]}, {TAKES_PART: YES}), "no case"]
    checkout.companions["who"] = cases
    checkout.write()
    test_file = checkout.path("who").with_name("who.test.yaml")
    before = test_file.read_bytes()
    place = {"content_root": checkout.root / "us"}
    relative = Path(PLACE, "who.yaml")
    assert (
        borrowed_facts.write_facts(
            checkout.path("who"), test_file, relative=relative, **place
        )
        == {}
    )
    assert test_file.read_bytes() == before
    found = borrowed_facts.finished(cases, rules_file=checkout.path("who"), **place)
    assert found[0] is cases and found[1] == []


# --- the encoder's run -----------------------------------------------------------------


def test_both_ways_to_run_the_encoder_replace_the_key():
    for run in (evals._run_single_eval_once, evals._run_single_source_eval):
        assert "_write_borrowed_facts" in run.__code__.co_names


def test_an_answer_without_a_companion_changes_nothing(tmp_path):
    place = (tmp_path / "who.yaml", Path("who.yaml"), tmp_path / "us")
    assert evals._write_borrowed_facts(*place, {tmp_path / "who.yaml"}) == {}


def test_staging_keeps_the_key_in_a_row():
    rows = {"input": {MEMBERS: [{"given": {WORKS: YES}, IN_HOSPITAL: False}]}}
    text = yaml.safe_dump([_case("row", rows["input"], {f"{WHO}#size": 0})])
    staged = yaml.safe_load(evals._normalize_test_periods_to_effective_dates(text))
    assert staged[0]["input"] == rows["input"]


def test_the_model_sees_its_short_case_and_every_check_the_whole_one(
    encode,  # noqa: F811
    tmp_path,
):
    other, this = "us:statutes/26/1/b", "us:statutes/26/1/j/2"
    works, answers_yes = f"{other}#works", {f"{this}#cancelled": YES}
    path = tmp_path / "rulespec-us" / "us" / "statutes" / "26" / "1" / "b.yaml"
    path.parent.mkdir(parents=True)
    rule = _file([_rule("works", "hours >= 30")], [_input("hours", dtype="Count")])
    path.write_text(yaml.safe_dump(rule))
    lends = _case("thirty", {f"{other}#input.hours": 30}, {works: YES})
    path.with_name("b.test.yaml").write_text(yaml.safe_dump([lends]))
    asked = {f"{this}#input.asked": True}
    first = _case("first", asked, answers_yes, {works: YES})
    second = {**first, "name": "second", "period": "2026-11"}
    whole = {
        "input": {**asked, f"{other}#input.hours": 30},
        "output": {**answers_yes, works: YES},
    }

    def draft(note: str, *cases: dict) -> str:
        rule = _file(
            [_rule("cancelled", "works and asked")], [_input("asked")], (works,)
        )
        return answer(note, yaml.safe_dump(list(cases), sort_keys=False)).replace(
            answer(note, "").partition("\n")[2].partition("===")[0],
            yaml.safe_dump({**rule, "module": {"summary": note}}, sort_keys=False),
        )

    def repair(number: int, output_file: Path) -> None:
        """A step of the encoder changes the second case after the second try."""

        if number == 2:
            tests = output_file.with_suffix(".test.yaml")
            tests.write_text(tests.read_text().replace("2026-11", "2026-12"))

    answers = [draft("one", first, second), draft("two", {**first, "input": asked})]
    findings = [("the first finding",), ("the second finding",), ()]
    run = encode([*answers, draft("three")], findings, after_try=repair)

    assert run.exit_code == 0
    for number in (1, 2, 3):
        assert b"given" not in run.checked[number - 1]
        assert {**run.cases(number)["first"], **whole} == run.cases(number)["first"]
    assert yaml.safe_load(run.shown(2)) == [first, second]
    assert borrowed_facts.PROMPT_NOTE in run.prompts[1]
    assert yaml.safe_load(run.shown(3)) == [first, run.cases(3)["second"]]
    assert run.cases(3)["second"]["period"] == "2026-12"
    assert run.cases(3)["second"]["output"] == whole["output"]


def test_a_shorter_text_is_shown_only_for_the_same_case():
    long = _case("a", {AGE: 40}, {TAKES_PART: YES, WORKS: YES})
    draft = _case("a", {}, {TAKES_PART: YES}, {WORKS: YES})
    drafts = {borrowed_facts._mark(long): draft}
    tests = yaml.safe_dump([long], sort_keys=False)
    short = borrowed_facts.shown(tests, drafts)
    assert yaml.safe_load(short) == [draft]
    candidate = evals.ValidationRetryCandidate(
        "rules: []", tests, prompt_tests=short, companion_drafts=drafts
    )
    assert "prompt_tests" not in repr(candidate)
    with pytest.raises(ValueError, match="short form is not the one of its tests"):
        evals.ValidationRetryCandidate("rules: []", tests, prompt_tests=short)
    other = yaml.safe_dump([{**long, "input": {AGE: 40.0}}])
    assert borrowed_facts.shown(other, drafts) is None
    assert borrowed_facts.shown(None, drafts) is None


def test_both_prompts_say_how_to_name_a_result():
    assert borrowed_facts.INSTRUCTION in encoder._TESTS_PROTOCOL
    assert evals.BORROWED_FACTS_INSTRUCTION is borrowed_facts.INSTRUCTION
    assert "or name the output under `given`" in encoder.ENCODER_PROMPT
