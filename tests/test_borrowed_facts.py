"""``given`` in a companion test: which case lends the facts, and what is refused.

The rules are made up. Most cases run on the real engine, through both runners.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from axiom_encode import borrowed_facts, cli
from axiom_encode.harness import evals, same_case_execution
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.prompts import encoder
from axiom_encode.rules_engine_compat import run_rulespec_compile
from scripts import replay_us_failure_bundles as replay
from tests.release_object_fixtures import bind_test_corpus_release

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
                "nothing in the way",
                {IN_HOSPITAL: False},
                {TAKES_PART: "holds"},
                {WORKS: "holds", MAY_STAY: "holds"},
            )
        ],
    }


BOTH = {WORKS: "holds", MAY_STAY: "holds"}
NEITHER = {WORKS: "not_holds", MAY_STAY: "holds"}
MAY = _case("may", {IN_HOSPITAL: False}, {TAKES_PART: "holds"}, BOTH)
NO_WORK = _case("no work", {IN_HOSPITAL: False}, {TAKES_PART: "not_holds"}, NEITHER)


class Checkout:
    """A checkout with made-up files, and one companion run by both runners."""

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

    def run(self, *cases: dict, file: str = "who") -> list[str]:
        """What the validator's runner says. The command's has to say the same."""

        self.companions[file] = list(cases)
        artifact, compiled = self.compiled(file)
        issues = self.pipeline()._run_rulespec_test_cases(
            rules_file=self.path(file),
            compiled_path=artifact,
            compiled_payload=compiled,
            cases=copy.deepcopy(list(cases)),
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
        assert command["cases"] == len(cases)
        assert [text for text in map(str, issues) if "can't borrow" in text] == [
            text for text in said if "can't borrow" in text
        ]
        assert bool(issues) == bool(said)
        return list(map(str, issues))

    def refused(self, *cases: dict, file: str = "who") -> str:
        [message] = self.run(*cases, file=file)
        assert message.startswith("[tests:borrowed-facts] Test case ")
        return message

    def whole(self, *cases: dict) -> list[dict]:
        """The cases as the program gets them, and those that check the loans."""

        self.companions["who"] = list(cases)
        found, refused = borrowed_facts.whole(
            list(cases),
            rules_file=self.path("who"),
            content_root=self.root / "us",
            compiled=self.compiled("who")[1],
        )
        assert refused == []
        return found


@pytest.fixture
def checkout(tmp_path, real_engine) -> Checkout:
    return Checkout(tmp_path, real_engine)


# --- borrowing ---------------------------------------------------------------------


def test_the_program_works_out_borrowed_facts(checkout):
    """And of the facts that a case has, it lends those behind the result."""

    checkout.companions["work"][1]["input"] |= {WAGES: 5, f"{WORK}#input.tall": True}
    [case, work, stay] = checkout.whole(NO_WORK)
    assert case["input"] == {
        **{UNFIT: False, AGE: 40, HOURS: 0, CITIZEN: False, YEARS: 5},
        IN_HOSPITAL: False,
    }
    assert case["output"] == NO_WORK["output"] and "given" not in case
    assert work["input"] == stay["input"] == case["input"]
    assert work["output"] | stay["output"] == NEITHER


def test_answers_are_compared(checkout):
    assert checkout.run(MAY, NO_WORK) == []
    [message] = checkout.run({**MAY, "output": NO_WORK["output"]})
    assert "expected not_holds, got holds" in message


def test_each_person_of_a_list_borrows_alone(checkout):
    def rows(*given: dict) -> dict:
        return {MEMBERS: [{IN_HOSPITAL: False, "given": one} for one in given]}

    size = _case("size", rows(BOTH, NEITHER), {f"{WHO}#size": 1})
    income = _case("income", rows({PAID: 80}, {PAID: 8.04}), {f"{WHO}#income": 88.04})
    assert checkout.run(size, income) == []
    [message] = checkout.run({**income, "output": {f"{WHO}#income": 88}})
    assert "expected integer 88, got decimal 88.04" in message


def test_a_lender_may_borrow_in_turn(checkout):
    checkout.companions["who"] = [MAY]
    help_ = _case(
        "help", {ASKED: True}, {f"{HELP}#gets_help": "holds"}, {TAKES_PART: "holds"}
    )
    assert checkout.run(help_, file="help") == []
    checkout.companions["work"] = []
    message = checkout.refused(help_, file="help")
    assert f"no case shows `{TAKES_PART}` as holds" in message
    assert f"no case shows `{WORKS}` as holds" in message


# --- which case lends --------------------------------------------------------------


def test_the_first_case_that_agrees_lends(checkout):
    assert checkout.whole(MAY)[0]["input"][HOURS] == 30
    older = {**MAY, "input": {IN_HOSPITAL: False, AGE: 60}}
    assert checkout.whole(older)[0]["input"][HOURS] == 0
    assert checkout.run(older) == []


def test_one_case_lends_for_all_results_of_a_file(checkout):
    both = {**MAY, "given": {**BOTH, EXEMPT: "holds"}}
    assert f"no case shows `{WORKS}` as holds and `{EXEMPT}`" in checkout.refused(both)
    checkout.companions["work"][2]["output"][EXEMPT] = "holds"
    assert checkout.whole(both)[0]["input"][AGE] == 60
    assert checkout.run(both) == []


def test_a_case_of_this_companion_lends_first(checkout):
    """If it has only facts, and asserts only results of the imported file."""

    facts = {UNFIT: False, AGE: 50, HOURS: 0}
    own = _case("own", facts, {WORKS: "not_holds"})
    borrows = _case("borrows", {}, {WORKS: "not_holds"}, {EXEMPT: "not_holds"})
    mixed = {**own, "output": {**own["output"], TAKES_PART: "not_holds"}}
    cases = [borrows, mixed, own, NO_WORK]
    assert checkout.whole(own, NO_WORK)[1]["input"][AGE] == 50
    checkout.companions["who"] = cases
    companions = borrowed_facts.Companions(checkout.root, WHO, cases)
    [loan, _] = companions.facts(NO_WORK, (WHO,))[1]
    assert loan.lender == "`own` in this companion"
    checkout.companions["work"] = []
    assert checkout.run(own, NO_WORK) == []


def test_a_fact_that_the_case_itself_reads_has_to_stand_in_it(checkout):
    """Otherwise its answer would hang on the case that lends."""

    given = {WORKS: "holds"}
    card = _case("card", {}, {f"{WHO}#has_a_card": "not_holds"}, given)
    assert "own results also read" in checkout.refused(card)
    facts = {UNFIT: False, AGE: 60}
    assert f"also read `{AGE}`" in checkout.refused({**card, "input": {UNFIT: False}})
    holds = {**card, "input": facts, "output": {f"{WHO}#has_a_card": "holds"}}
    assert checkout.run(holds) == []


def test_a_list_is_lent_whole(checkout):
    aid = _case("aid", {ASKS: True}, {f"{WHO}#gets_aid": "holds"}, {SMALL: "holds"})
    more = _case("more", {}, {f"{WHO}#gets_more": "holds"}, {SMALL: "holds"})
    assert checkout.run(aid) == []
    assert checkout.whole(aid)[0]["input"][LIVING] == _present(True, False, True)
    assert f"also read `{LIVING}`" in checkout.refused(more)
    assert checkout.run({**more, "input": {LIVING: _present(True, False, True)}}) == []
    for other in (_present(True, True), _present(True, True, False)):
        message = checkout.refused({**more, "input": {LIVING: other}})
        assert "is [{" in message and "`two of three`" in message
    rows = {MEMBERS: [{IN_HOSPITAL: False, "given": {SMALL: "holds"}}]}
    message = checkout.refused(_case("row", rows, {f"{WHO}#size": 0}))
    assert "a row can't hold the list" in message


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        (
            {"given": {WORKS: "not_holds", MAY_STAY: True}},
            f"shows `{MAY_STAY}` as True",
        ),
        ({"given": {PAID: 79.99}}, f"shows `{PAID}` as 79.99"),
        ({"given": {PAID: -80}}, f"shows `{PAID}` as -80"),
        ({"given": {PAID: [80, 8.04]}}, "needs one value"),
        ({"given": {f"{WORK}#nothing": None}}, "needs one value"),
        ({"given": {f"{WORK}#nothing": "holds"}}, "no case shows"),
        ({"given": {f"us:{PLACE}/gone#rule": "holds"}}, "no case shows"),
        ({"given": {f"us:../us/{PLACE}/work#works": "holds"}}, "no case shows"),
        ({"given": {TAKES_PART: "holds"}}, f"in a circle: {WHO} -> {WHO}"),
        ({"given": [WORKS]}, "names no result"),
        ({"given": None}, "names no result"),
        ({"input": [IN_HOSPITAL]}, "isn't a mapping"),
        ({"input": {AGE: 41, IN_HOSPITAL: False}}, f"`{AGE}` is 40 there and 41 here"),
        ({"tables": {"Person": []}}, "can't have `tables`"),
    ],
)
def test_without_a_lender_the_case_is_refused(checkout, changes, why):
    assert why in checkout.refused({**MAY, "given": BOTH, **changes})


def test_a_circle_and_a_long_chain_are_refused(checkout, monkeypatch):
    checkout.companions["work"] = [
        _case("round", {}, {WORKS: "holds"}, {MAY_STAY: "holds"})
    ]
    monkeypatch.setattr(borrowed_facts, "DEEPEST", 1)
    assert "more than 1 companions borrow in a row" in checkout.refused(MAY)
    monkeypatch.undo()
    checkout.companions["stay"] = [
        _case("round", {}, {MAY_STAY: "holds"}, {WORKS: "holds"})
    ]
    circle = f"in a circle: {WHO} -> {WORK} -> {STAY} -> {WORK}"
    assert circle in checkout.refused(MAY)


# --- nothing is taken on trust -----------------------------------------------------


def test_the_borrowed_value_is_worked_out_on_the_day_of_the_case(checkout):
    """Twenty hours were enough until September, and the lender's case is from then."""

    facts = {UNFIT: False, AGE: 40, HOURS: 20}
    spring = _case("twenty hours", facts, {WORKS: "holds"}, period="2026-05")
    checkout.companions["work"] = [spring]
    messages = checkout.run(MAY)
    assert any(f"{WORKS}` expected holds, got not_holds" in text for text in messages)
    assert checkout.run({**MAY, "period": "2026-05"}) == []


def test_a_wrong_answer_in_the_other_companion_is_found(checkout):
    checkout.companions["work"] = checkout.companions["work"][1:2]
    checkout.companions["work"][0]["output"] = {WORKS: "holds"}
    rows = {MEMBERS: [{IN_HOSPITAL: False, "id": "ann", "given": BOTH}]}
    for case in (MAY, _case("size", rows, {f"{WHO}#size": 1})):
        messages = checkout.run(case)
        assert any(f"{WORKS}` expected holds, got not" in text for text in messages)


def test_a_rule_file_can_not_have_the_key():
    [issue] = borrowed_facts.outside_a_test({**_files()["who"], "given": BOTH})
    assert issue.check == "tests:borrowed-facts/refused"
    assert borrowed_facts.outside_a_test(_files()["who"]) == []


def test_a_companion_without_the_key_takes_no_new_way(checkout, monkeypatch):
    monkeypatch.setattr(borrowed_facts, "Companions", None)
    monkeypatch.setattr(borrowed_facts, "_Program", None)
    facts = {UNFIT: False, AGE: 60, HOURS: 0, CITIZEN: True, YEARS: 0}
    case = _case("typed", {**facts, IN_HOSPITAL: False}, {TAKES_PART: "holds"})
    assert checkout.run(case) == []


# --- the other readers -------------------------------------------------------------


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


def test_the_source_checks_read_the_whole_case(checkout, monkeypatch):
    seen = []
    monkeypatch.setattr(
        vp.ValidatorPipeline,
        "_complete_source_unit_issues",
        lambda _self, _content, **given: seen.append(given) or [],
    )
    release = _release(checkout)
    checkout.companions["who"] = [MAY, {**NO_WORK, "given": {PAID: 1}}]
    checkout.files["who"]["given"] = BOTH
    checkout.write()
    with vp._authoritative_corpus_scope(release):
        result = checkout.pipeline(release)._run_rulespec_ci_impl(checkout.path("who"))
    said = [str(issue) for issue in result.issues if "borrowed-facts" in str(issue)]
    assert len(said) == 2 and "Only a companion test" in said[0] and "as 1 " in said[1]
    [cases] = [given["test_cases"] for given in seen]
    assert cases[0]["input"][HOURS] == 30 and not borrowed_facts.used(cases)


def test_no_engine_record_is_kept(tmp_path):
    companion = tmp_path / "who.test.yaml"
    companion.write_text(yaml.safe_dump([MAY]))
    (tmp_path / "who.yaml").write_text(yaml.safe_dump(_files()["who"]))

    class Pipeline:
        require_complete_source_unit = True
        rulespec_dependency_roots = ()
        _declared_engine_pin = staticmethod(lambda: "a pin")
        _rulespec_compile_roots = staticmethod(lambda: [tmp_path])
        _rulespec_test_path = staticmethod(lambda _file: companion)

    why: list[str] = []
    plan = same_case_execution._snapshot_plan(Pipeline(), tmp_path / "who.yaml", why)
    assert plan is None and why == ["the test file borrows facts from another one"]


def test_oracles_and_replays_have_no_borrowed_facts(tmp_path):
    typed = _case("typed", {IN_HOSPITAL: True}, {TAKES_PART: "not_holds"})
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path,
        local_corpus_release=None,
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    tests = yaml.safe_dump([MAY, typed])
    [kept] = pipeline._extract_rulespec_tests(tests)
    assert kept["name"] == "typed"
    with pytest.raises(ValueError, match="doesn't hold that companion"):
        replay._companion_cases(tests)


@pytest.mark.parametrize("file", ["who", "help"])
@pytest.mark.parametrize("changes", [{}, {"input": {}}, {"given": {WORKS: "holds"}}])
def test_no_automatic_repair_changes_a_case_that_borrows(
    tmp_path, monkeypatch, file, changes
):
    """Neither in the new file nor in one that imports it."""

    checkout = Checkout(tmp_path / "repo", None)
    checkout.write()
    (checkout.root / "known-validation-gaps.yaml").write_text("")
    output = tmp_path / "out"
    written = output / "codex-test" / PLACE / "who.yaml"
    written.parent.mkdir(parents=True)
    written.write_text(checkout.path("who").read_text())
    written.with_name("who.test.yaml").write_text(yaml.safe_dump([MAY]))
    helps = _case("help", {ASKED: True}, {f"{HELP}#gets_help": "holds"}, BOTH)
    for path in (checkout.path("help").with_name("help.test.yaml"),):
        path.write_text(yaml.safe_dump([helps]))
    case = {"who": MAY, "help": helps}[file]
    repaired = []

    def repair(*, overlay_repo: Path, **_: Any) -> list[Path]:
        companion = Path(overlay_repo) / PLACE / f"{file}.test.yaml"
        companion.write_text(yaml.safe_dump([{**case, **changes}], sort_keys=False))
        repaired.append(companion)
        return repaired if len(repaired) == 1 else []

    class Pipeline:
        def __init__(self, **_: Any):
            pass

        def validate(self, *_: Any, **__: Any) -> SimpleNamespace:
            return SimpleNamespace(all_passed=bool(repaired), results={})

    monkeypatch.setattr(cli, "ValidatorPipeline", Pipeline)
    for step in (
        "_stamp_generated_source_attestation_for_apply",
        "_record_successful_apply_validation",
    ):
        monkeypatch.setattr(cli, step, lambda *_, **__: None)
    monkeypatch.setattr(cli, "_complete_missing_dependent_test_inputs", repair)
    applies, issues, _ = cli._validate_generated_encoding_in_policy_overlay(
        SimpleNamespace(output_file=str(written), runner="codex-test", backend="codex"),
        output_root=output,
        policy_repo_path=checkout.root / "us",
        axiom_rules_path=tmp_path,
        local_corpus_release=_release(checkout),
    )
    assert repaired and applies is not bool(changes)
    assert [issue.check for issue in issues] == (
        ["tests:borrowed-facts/refused"] if changes else []
    )


# --- words for the encoder and the reviewer ----------------------------------------


def test_both_prompts_say_how_to_borrow():
    assert borrowed_facts.INSTRUCTION in encoder._TESTS_PROTOCOL
    assert evals.BORROWED_FACTS_INSTRUCTION is borrowed_facts.INSTRUCTION
    assert "or borrow them under `given`" in encoder.ENCODER_PROMPT


def test_the_reviewer_sees_both_cases_and_what_the_rule_says(tmp_path):
    checkout = Checkout(tmp_path, None)
    checkout.files["stay"]["rules"][0]["description"] = "May stay for good."
    checkout.files["work"]["rules"][1]["metadata"] = {
        "proof": {"atoms": [{"source": {"excerpt": "at least 30 hours"}}]}
    }
    checkout.write()
    rows = {MEMBERS: [{IN_HOSPITAL: True, "given": {MAY_STAY: "holds"}}]}
    size = _case("size", rows, {f"{WHO}#size": 0})
    note = borrowed_facts.reviewer_note(yaml.safe_dump([MAY, size]), checkout.root)
    lender = f"`thirty hours` in the companion of `{WORK}`"
    borrows = f"- `may` takes `{WORKS}` as holds from {lender}. It gives in_hospital: F"
    assert borrows in note and "It gives in_hospital: True\n" in note
    assert f"- {lender}: unfit: False; age: 40; hours: 30\n" in note
    assert note.count(f"- `{MAY_STAY}`: May stay for good. (Person, Month, Judg") == 1
    assert "'exempt or hours >= 30'] (made up) ['at least 30 hours']" in note
    assert "describe the same person, family and month?" in note
    assert borrowed_facts.reviewer_note("- name: typed", checkout.root) == ""
    assert borrowed_facts.reviewer_note(None, checkout.root) == ""
