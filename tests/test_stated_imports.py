"""``given`` in a companion test: what a case may state, and where it stays.

The rules are made up. Most cases run on the real engine, through both runners.
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from axiom_encode import cli, stated_imports
from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.prompts import encoder
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.release_object_fixtures import bind_test_corpus_release

PLACE = "policies/made-up"
WORK, PAY, SMALL, WHO, DEEP = (
    f"us:{PLACE}/{name}" for name in ("work", "pay", "small", "who", "deep")
)
MEETS, EXEMPT = f"{WORK}#meets_work_rule", f"{WORK}#exempt"
PAID, HAS_PAY = f"{PAY}#counted_pay", f"{PAY}#has_pay"
OTHER_BAR, MEMBERS = f"{WHO}#input.other_bar", f"{WHO}#relation.member_of_household"
JOBS = {f"{PAY}#input.job_{number}": 0 for number in range(24)}
RAW = {f"{DEEP}#input.raw_{number}": False for number in range(30)}
MONEY = {"dtype": "Money", "unit": "USD"}


def _input(name: str, **changes: Any) -> dict[str, Any]:
    fact = {"name": name, "entity": "Person", "dtype": "Boolean", "period": "Month"}
    return {**fact, "description": "Made up.", **changes}


def _rule(name: str, formula: str, start: str = "2026-01-01", **changes: Any) -> dict:
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "source": "made up",
        "description": f"What {name} says.",
        "versions": [{"effective_from": start, "formula": formula}],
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


def _files() -> dict[str, dict]:
    raws = [f"raw_{number}" for number in range(30)]
    jobs = [f"job_{number}" for number in range(24)]
    members = {
        "name": "member_of_household",
        "kind": "data_relation",
        "source": "made up",
        "data_relation": {
            "predicate": "member_of_household",
            "arity": 2,
            "arguments": ["Person", "Household"],
        },
    }
    household = {"entity": "Household"}
    return {
        "deep": _file(
            [_rule("deep_result", " and ".join(raws))], [_input(raw) for raw in raws]
        ),
        "work": _file(
            [
                _rule("exempt", "deep_result"),
                _rule("meets_work_rule", "not failed or exempt or months_done >= 3"),
            ],
            [_input("failed"), _input("months_done", dtype="Count")],
            (f"{DEEP}#deep_result",),
        ),
        "pay": _file(
            [
                _rule("counted_pay", " + ".join(jobs), **MONEY),
                _rule("has_pay", "counted_pay > 0"),
                _rule("no_pay", "counted_pay <= 0"),
            ],
            [_input(job, **MONEY) for job in jobs],
        ),
        "small": _file([_rule("small_result", "hungry")], [_input("hungry")]),
        "who": _file(
            [
                members,
                _rule("barred", "other_bar or not meets_work_rule"),
                _rule("may_take_part", "not barred"),
                _rule("fed", "may_take_part and small_result"),
                _rule("exempt_too", "exempt and meets_work_rule"),
                _rule("paid_well", "has_pay and counted_pay > 50"),
                _rule(
                    "size",
                    "count_where(member_of_household, may_take_part)",
                    dtype="Count",
                    **household,
                ),
                _rule(
                    "income",
                    "sum(member_of_household.counted_pay)",
                    **MONEY,
                    **household,
                ),
            ],
            [_input("other_bar")],
            (MEETS, EXEMPT, PAID, HAS_PAY, f"{SMALL}#small_result"),
        ),
    }


def _case(name: str, facts: dict, given: dict | None, **outputs: Any) -> dict:
    stated = {} if given is None else {"given": given}
    return {
        "name": name,
        "period": "2026-10",
        "input": facts,
        **stated,
        "output": {f"{WHO}#{rule}": value for rule, value in outputs.items()},
    }


def _people(*stated: dict) -> dict:
    return {MEMBERS: [{OTHER_BAR: False, "given": given} for given in stated]}


PASSES = _case("passes", {OTHER_BAR: False}, {MEETS: "holds"}, may_take_part="holds")
FAILS = _case(
    "fails", {OTHER_BAR: False}, {MEETS: "not_holds"}, may_take_part="not_holds"
)


class Checkout:
    """A checkout with made-up files, and one companion run by both runners."""

    def __init__(self, folder: Path, engine: Any):
        self.root, self.engine = folder.resolve() / "rulespec-us", engine
        self.artifact = folder.resolve() / "who.json"
        self.files = _files()
        self.companions: dict[str, list[dict]] = {}

    def path(self, name: str) -> Path:
        return self.root / "us" / PLACE / f"{name}.yaml"

    def write(self) -> dict:
        for name, content in self.files.items():
            self.path(name).parent.mkdir(parents=True, exist_ok=True)
            self.path(name).write_text(yaml.safe_dump(content, sort_keys=False))
        for name, cases in self.companions.items():
            text = yaml.safe_dump(cases, sort_keys=False)
            self.path(name).with_name(f"{name}.test.yaml").write_text(text)
        result = run_rulespec_compile(
            binary=self.engine.binary,
            program=self.path("who"),
            rulespec_roots=[self.root],
            output=self.artifact,
            cwd=self.engine.root,
            env={"PATH": "/usr/bin:/bin"},
        )
        assert result.returncode == 0, result.stderr
        return json.loads(self.artifact.read_text())

    def run(self, *cases: dict) -> list[str]:
        """The messages of the validator's runner; the command's say the same things."""

        self.companions["who"] = list(cases)
        compiled = self.write()
        before = {path: path.read_bytes() for path in self.root.rglob("*.yaml")}
        pipeline = vp.ValidatorPipeline(
            policy_repo_path=self.root / "us",
            axiom_rules_path=self.engine.root,
            local_corpus_release=None,
            enable_oracles=False,
            enforce_repository_layout=False,
        )
        issues = pipeline._run_rulespec_test_cases(
            rules_file=self.path("who"),
            compiled_path=self.artifact,
            compiled_payload=compiled,
            cases=copy.deepcopy(list(cases)),
        )
        command = cli._execute_rulespec_test_file(
            self.path("who").with_name("who.test.yaml"),
            binary=self.engine.binary,
            axiom_rules_path=self.engine.root,
            env={"PATH": "/usr/bin:/bin"},
            rulespec_roots=[self.root],
            tmp_path=self.artifact.parent,
            compiled_cache={self.path("who"): (self.artifact, compiled)},
            policy_repo_path=self.root / "us",
        )
        said = [failure["message"] for failure in command["failures"]]
        stated = [text for text in map(str, issues) if "[tests:stated-import]" in text]
        assert command["cases"] == len(cases)
        assert sorted(stated) == sorted(t for t in said if "[tests:stated-import]" in t)
        assert bool(issues) == bool(said)
        # The copy leaves nothing behind in the checkout.
        assert before == {path: path.read_bytes() for path in self.root.rglob("*.yaml")}
        return list(map(str, issues))

    def refused(self, *cases: dict) -> str:
        [message] = self.run(*cases)
        assert message.startswith("[tests:stated-import] ")
        return message


@pytest.fixture
def checkout(tmp_path, real_engine) -> Checkout:
    return Checkout(tmp_path, real_engine)


# --- what a case may state ---------------------------------------------------------


def test_a_case_may_state_the_result_of_a_long_import(checkout):
    assert checkout.run(PASSES, FAILS) == []


def test_each_person_of_a_list_has_a_stated_result(checkout):
    size = _case("size", _people({MEETS: "holds"}, {MEETS: "not_holds"}), None, size=1)
    income = _case("income", _people({PAID: 100}, {PAID: 23.5}), None, income=123.5)
    assert checkout.run(size, income) == []


def test_cases_with_every_fact_run_beside_the_others(checkout):
    facts = {OTHER_BAR: False, f"{WORK}#input.failed": True, **RAW}
    facts[f"{WORK}#input.months_done"] = 1
    whole = _case("whole", facts, None, may_take_part="not_holds")
    assert checkout.run(whole, PASSES) == []
    [message] = checkout.run({**whole, "output": PASSES["output"]}, PASSES)
    assert "expected holds, got not_holds" in message


def test_a_wrong_answer_is_reported_as_always(checkout):
    [message] = checkout.run({**PASSES, "output": FAILS["output"]}, FAILS)
    assert "expected not_holds, got holds" in message


def test_a_person_without_a_stated_result_stops_the_case(checkout):
    case = _case("size", _people({MEETS: "holds"}, {MEETS: "holds"}), None, size=2)
    assert checkout.run(case) == []
    del case["input"][MEMBERS][1]["given"]
    issues = checkout.run(case)
    assert any("missing input `stated_import__meets_work_rule`" in i for i in issues)


def test_the_rule_keeps_its_first_day(checkout):
    checkout.files["work"]["rules"][1] = _rule(
        "meets_work_rule", "not failed or exempt or months_done >= 3", "2026-11-01"
    )
    assert any("no formula version" in issue for issue in checkout.run(PASSES))


def test_a_result_behind_another_one_isnt_stated_beside_it(checkout):
    given = {PAID: 100, HAS_PAY: "holds"}
    checkout.companions["pay"] = [
        {"name": "one job", "period": "2026-10", "input": JOBS, "output": given}
    ]
    case = _case("paid", {OTHER_BAR: False}, given, paid_well="holds")
    assert "stands behind" in checkout.refused(case)


def _two_of_one_file(checkout: Checkout) -> dict:
    """``who`` reads two results of ``pay``, and none stands behind the other."""

    pay = checkout.files["pay"]
    pay["rules"][1] = _rule(
        "has_pay", " + ".join(f"job_{n}" for n in range(24)) + " > 0"
    )
    return _case(
        "paid", {OTHER_BAR: False}, {PAID: 100, HAS_PAY: "holds"}, paid_well="holds"
    )


@pytest.mark.parametrize(
    ("changes", "right"),
    [
        ({}, True),
        ({"output": {PAID: 100}}, False),
        ({"output": {PAID: 100, HAS_PAY: "not_holds"}}, False),
        ({"output": {PAID: 99, HAS_PAY: "holds"}}, False),
        ({"given": {f"{DEEP}#deep_result": "holds"}}, False),
    ],
)
def test_the_companion_has_to_compute_that_combination(checkout, changes, right):
    case = _two_of_one_file(checkout)
    own = {
        "name": "one job",
        "period": "2026-10",
        "input": JOBS,
        "output": case["given"],
    }
    checkout.companions["pay"] = [{**own, **changes}]
    if right:
        assert checkout.run(case) == []
    else:
        assert "asserts these values together" in checkout.refused(case)


# --- what is refused ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "why"),
    [
        (
            _case(
                "x", {f"{WORK}#input.failed": True}, {MEETS: "holds"}, barred="holds"
            ),
            "never both",
        ),
        (
            {**PASSES, "output": {**PASSES["output"], MEETS: "holds"}},
            "asserts derived rules of this file only",
        ),
        (
            _case("x", {}, {f"{WHO}#barred": "holds"}, fed="holds"),
            "a rule of this file",
        ),
        (
            _case("x", {}, {f"{DEEP}#deep_result": "holds"}, barred="holds"),
            "doesn't import",
        ),
        (
            _case("x", {}, {f"{SMALL}#small_result": "holds"}, fed="holds"),
            "1 facts stand behind",
        ),
        (_case("x", {}, {PAID: 3}, may_take_part="holds"), "no rule of this file"),
        (
            _case("x", {}, {MEETS: "holds", EXEMPT: "holds"}, exempt_too="holds"),
            "stands behind",
        ),
        (_case("x", {}, {MEETS: True}, barred="not_holds"), "of the type judgment"),
        (_case("x", _people({PAID: "100"}), None, income=100), "of the type decimal"),
        (
            _case("x", {}, {f"{WORK}#nothing": "holds"}, barred="holds"),
            "no derived rule",
        ),
        (
            _case("x", {}, {f"{WORK}#input.failed": True}, barred="holds"),
            "no derived rule",
        ),
        (
            _case("x", {}, {"meets_work_rule": "holds"}, barred="holds"),
            "no derived rule",
        ),
        (_case("x", {}, {}, barred="holds"), "is a mapping"),
        (_case("x", {"given": {MEETS: "holds"}}, None, barred="holds"), "nowhere else"),
        ({**PASSES, "tables": {}}, "doesn't go together"),
        (
            {**PASSES, "output": {**PASSES["output"], "given": {MEETS: "holds"}}},
            "nowhere else",
        ),
        ({**PASSES, "output": {}}, "asserts nothing"),
    ],
)
def test_what_isnt_clearly_allowed_is_refused(checkout, case, why):
    assert why in checkout.refused(case)


def test_a_file_under_the_limit_gives_its_facts(checkout, monkeypatch):
    monkeypatch.setattr(stated_imports, "FACTS_MORE_THAN", 200)
    assert "A file may state imported results if" in checkout.refused(PASSES, FAILS)
    # The second line: the length with every fact written out.
    monkeypatch.setattr(stated_imports, "CHARACTERS_MORE_THAN", 2_000)
    assert len(yaml.safe_dump([PASSES, FAILS], sort_keys=False)) < 2_000
    assert checkout.run(PASSES, FAILS) == []
    monkeypatch.setattr(stated_imports, "IMPORTED_FACTS_AT_LEAST", 200)
    assert "A file may state imported results if" in checkout.refused(PASSES)


def test_the_limits_stand_in_one_place_and_in_the_instructions():
    limits = (50, 134_000, 15, 10)
    assert limits == (
        stated_imports.FACTS_MORE_THAN,
        stated_imports.CHARACTERS_MORE_THAN,
        stated_imports.IMPORTED_FACTS_AT_LEAST,
        stated_imports.FACTS_BEHIND_MORE_THAN,
    )
    for limit in limits:
        assert f" {limit:,} " in stated_imports.INSTRUCTION
    assert stated_imports.INSTRUCTION in encoder._TESTS_PROTOCOL
    assert evals.STATED_IMPORT_INSTRUCTION is stated_imports.INSTRUCTION


# --- a stated result stays in the test ---------------------------------------------


def test_the_program_takes_no_stated_result(checkout):
    """Neither a request nor a case can give the input that only the copy has."""

    checkout.write()
    key = stated_imports._input_key(MEETS)
    interval = {"start": "2026-10-01", "end": "2026-10-31"}
    fact = {"entity": "Person", "entity_id": "p", "interval": interval}
    for name in (key, MEETS):
        value = {"name": name, "value": {"kind": "bool", "value": True}, **fact}
        bar = {"name": OTHER_BAR, "value": {"kind": "bool", "value": False}, **fact}
        request = {
            "mode": "explain",
            "dataset": {"inputs": [bar, value], "relations": []},
            "queries": [
                {
                    "entity_id": "p",
                    "period": {"period_kind": "month", **interval},
                    "outputs": [f"{WHO}#may_take_part"],
                }
            ],
        }
        command = [str(checkout.engine.binary), "run-compiled", "--artifact"]
        result = subprocess.run(
            [*command, str(checkout.artifact)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=HANG_TIMEOUT_SECONDS,
        )
        assert result.returncode != 0 and name in result.stderr
    issues = checkout.run(
        _case("x", {OTHER_BAR: False, key: True}, None, may_take_part="holds")
    )
    assert any("does not resolve to an input" in issue for issue in issues)


def test_a_rule_file_can_state_nothing(checkout, monkeypatch):
    """The engine passes over the key, so it changes no answer, and the file is refused."""

    checkout.files["who"]["given"] = {MEETS: "holds"}
    facts = {OTHER_BAR: False, f"{WORK}#input.failed": True, **RAW}
    facts[f"{WORK}#input.months_done"] = 0
    whole = _case("whole", facts, None, may_take_part="not_holds")
    assert checkout.run(whole) == []
    issues, _ = _ci_step(checkout, monkeypatch)
    refusal = "[tests:stated-import] A rule file can't use `given`, only its test can."
    assert refusal in issues
    del checkout.files["who"]["given"]
    assert stated_imports.outside_a_test(yaml.safe_dump(checkout.files["who"])) == []


def test_a_composition_states_nothing(checkout):
    compiled = checkout.write()
    checkout.files["who"]["module"]["kind"] = "composition"
    checkout.path("who").write_text(yaml.safe_dump(checkout.files["who"]))
    companion = stated_imports.read(
        [PASSES],
        rules_file=checkout.path("who"),
        checkout=checkout.root,
        compiled=compiled,
        resolve=lambda item, _: checkout.path(item.split("#")[0].split("/")[-1]),
    )
    assert companion.runs == [] and "part of a program" in companion.refused[0]


def test_a_copy_that_differs_elsewhere_is_refused(checkout, monkeypatch):
    replace = stated_imports._replace_formula

    def and_another(payload, name):
        replace(payload, name)
        payload["rules"][0]["versions"][0]["formula"] = "not deep_result"

    monkeypatch.setattr(stated_imports, "_replace_formula", and_another)
    assert "changed the rule `exempt`" in checkout.refused(PASSES)


# --- what a stated result counts for -----------------------------------------------


def test_a_stated_result_is_a_fact_of_the_reading_file_only():
    size = _case("size", _people({MEETS: "holds"}, {MEETS: "not_holds"}), None, size=1)
    paid = _case("paid", {OTHER_BAR: False}, {PAID: 100}, paid_well="holds")
    whole = _case("whole", {OTHER_BAR: True}, None, barred="holds")
    [size_, paid_, whole_] = stated_imports.as_facts_of(WHO, [size, paid, whole])
    meets = f"{WHO}#input.meets_work_rule"
    assert [row[meets] for row in size_["input"][MEMBERS]] == [True, False]
    assert paid_["input"] == {OTHER_BAR: False, f"{WHO}#input.counted_pay": 100}
    assert whole_ is whole
    text = json.dumps([size_, paid_])
    assert (
        not stated_imports.used([size_, paid_]) and WORK not in text and PAY not in text
    )
    bare = stated_imports.without_given([size, paid])
    assert "meets_work_rule" not in json.dumps(
        bare
    ) and "counted_pay" not in json.dumps(bare)
    assert stated_imports.used([size, paid])  # The cases themselves stay as they were.


def _ci_step(checkout: Checkout, monkeypatch) -> tuple[list[str], dict]:
    """The findings of the whole CI step, and what its source checks were given."""

    seen = []
    monkeypatch.setattr(
        vp.ValidatorPipeline,
        "_complete_source_unit_issues",
        lambda _self, _content, **given: seen.append(given) or [],
    )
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
    release = bind_test_corpus_release(
        corpus, "test-release", [("us", "policy", "test-version")]
    )
    checkout.write()
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=checkout.root / "us",
        axiom_rules_path=checkout.engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    with vp._authoritative_corpus_scope(release):
        result = pipeline._run_rulespec_ci_impl(checkout.path("who"))
    [one] = seen
    return list(map(str, result.issues)), one


@pytest.mark.parametrize("right", [True, False])
def test_the_source_checks_see_a_stated_result_only_after_its_case_ran(
    checkout, monkeypatch, right
):
    wrong = {**FAILS, "output": PASSES["output"]}
    checkout.companions["who"] = [PASSES, FAILS if right else wrong]
    issues, given = _ci_step(checkout, monkeypatch)
    assert any("got not_holds" in issue for issue in issues) is not right
    assert given["execution_evidence"] is None
    cases = [PASSES, FAILS] if right else []
    assert given["test_cases"] == stated_imports.as_facts_of(WHO, cases)


# --- repairs and contracts ---------------------------------------------------------


@pytest.mark.parametrize(
    "repaired",
    [
        # A stated result becomes facts, and facts become a stated result.
        {**{key: PASSES[key] for key in ("name", "period", "output")}, "input": RAW},
        {**PASSES, "given": {MEETS: "not_holds"}},
        {**PASSES, "given": {**PASSES["given"], PAID: 0}},
        {**PASSES, "name": "another"},
    ],
)
def test_an_automatic_repair_changes_no_stated_result(tmp_path, repaired):
    file = tmp_path / "who.yaml"
    companion = tmp_path / "who.test.yaml"
    first, second = SimpleNamespace(), SimpleNamespace()
    companion.write_text(yaml.safe_dump([PASSES, FAILS]))
    assert cli._stated_imports_issue(first, file) is None
    changed_facts = {**FAILS, "input": {OTHER_BAR: True}}
    companion.write_text(yaml.safe_dump([PASSES, changed_facts]))
    assert cli._stated_imports_issue(first, file) is None
    companion.write_text(yaml.safe_dump([repaired, FAILS]))
    issue = cli._stated_imports_issue(first, file)
    assert issue.check == "tests:stated-import/refused"
    # The other way round: the companion had none at first.
    companion.write_text(yaml.safe_dump([_case("x", RAW, None, barred="holds")]))
    assert cli._stated_imports_issue(second, file) is None
    companion.write_text(yaml.safe_dump([PASSES]))
    assert cli._stated_imports_issue(second, file) is not None


# --- the reviewer ------------------------------------------------------------------


def test_the_reviewer_compares_both_descriptions(tmp_path):
    files = _files()
    folder = tmp_path / "us" / PLACE
    folder.mkdir(parents=True)
    (folder / "work.yaml").write_text(yaml.safe_dump(files["work"]))
    rulespec = yaml.safe_dump(files["who"])
    note = stated_imports.reviewer_note(rulespec, yaml.safe_dump([PASSES]), tmp_path)
    assert f"`{MEETS}`" in note
    assert "Person, Month, Judgment. What meets_work_rule says." in note
    assert "`barred` reads it in: `other_bar or not meets_work_rule`" in note
    assert "nothing about the imported file" in note
    unknown = stated_imports.reviewer_note(rulespec, yaml.safe_dump([PASSES]), None)
    assert "not at hand" in unknown
    assert MEETS in stated_imports.reviewer_note("a: [", yaml.safe_dump([PASSES]), None)
    whole = yaml.safe_dump([_case("x", {OTHER_BAR: True}, None, barred="holds")])
    assert stated_imports.reviewer_note(rulespec, whole, tmp_path) == ""
    assert stated_imports.reviewer_note(rulespec, None, tmp_path) == ""
