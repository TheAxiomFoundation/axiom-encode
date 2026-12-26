"""What ties two rules together in an assembled program, and what does not.

Made-up files with made-up names. Each test takes one way in which a value of
the wrong kind, of the wrong month, about somebody else, from an unsigned file
or from nowhere could get into a program, and expects the refusal that names it.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_facts import (
    FACTS_FILE,
    FACTS_SCHEMA,
    Fact,
    FactsError,
    load_facts,
)
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.test_program_assemble import STATE, _assemble, _module, _rule, write_facts
from tests.test_program_assemble_check import COMMIT, _pin, _sign

PROGRAM_FILE = "programs/us-xx/relief/fy-2026.yaml"
MANUAL = "us-xx:policies/agency/manual"
RELATION = {
    "name": "member_of_home",
    "kind": "data_relation",
    "data_relation": {"arity": 2, "arguments": ["Person", "Household"]},
}


#: What a household may be asked in these tests.
FACTS = {
    "asked": ("Household", "amount"),
    "counted_pay": ("Person", "amount"),
    "adult": ("Person", "yes or no"),
    "lives_here": ("Household", "yes or no"),
}


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


def _yes(name, formula, entity="Household", **extra):
    return _rule(name, entity, "Judgment", formula, **extra)


def _usd(name, formula, entity="Household", **extra):
    return _rule(name, entity, "Money", formula, unit="USD", **extra)


def _since(rule: dict, start: str | None, end: str | None = None) -> dict:
    [version] = rule["versions"]
    if start is None:
        del version["effective_from"]
    else:
        version["effective_from"] = start
    if end is not None:
        version["effective_to"] = end
    return rule


class Program:
    """A made-up program: the files under one folder, their slot map and facts."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "rulespec-us"
        self.slots = tmp_path / "slots.yaml"
        write_facts(self.root, FACTS)

    def file(
        self, name: str, *rules: dict, page: str | None = None, imports=(), kind=None
    ):
        """Write ``<manual>/<name>.yaml``, on a page of its own unless one is given."""

        path = self.root / STATE / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _module(
            page or f"us-xx/manual/{name}",
            list(rules),
            kind=kind,
            imports=[f"{MANUAL}/{item}" for item in imports],
        )
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        return path

    def map(self, *fills: dict, roots=("root",), outputs=("out",), **extra) -> None:
        self.slots.write_text(
            yaml.safe_dump(
                {
                    "schema": pa.SLOT_MAP_SCHEMA,
                    "program": "us-xx/relief",
                    "period": "2026-01",
                    "program_file": PROGRAM_FILE,
                    "outputs": list(outputs),
                    "roots": [f"{MANUAL}/{root}" for root in roots],
                    "pool": ["us-xx:policies/agency"],
                    "fills": list(fills),
                    **extra,
                },
                sort_keys=False,
            )
        )

    def assemble(self) -> pa.Assembly:
        return _assemble(self.root, self.slots)

    def reasons(self) -> list[str]:
        return [f"{r.op} {r.slot}: {r.reason}" for r in self.assemble().refusals]

    def slot(self, name: str) -> dict:
        [entry] = [
            item
            for item in self.assemble().report["unfilled_slots"]
            if item["slot"] == name
        ]
        return entry

    def check(self, *, unsigned=()) -> list[str]:
        """Sign the files, commit what the tool writes, and run the check."""

        _sign(self.root, skip=tuple(f"{STATE}/{name}.yaml" for name in unsigned))
        path = self.root / PROGRAM_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.assemble().text)
        return self.checked()

    def checked(self) -> list[str]:
        verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
        return pa.check_one(self.root, self.slots, verifier)[0]


@pytest.fixture
def program(tmp_path: Path) -> Program:
    return Program(tmp_path)


def _alias(slot: str, ref: str, **extra) -> dict:
    page = ref.partition("#")[0]
    return {
        "slot": slot,
        "op": "alias",
        "from": f"{MANUAL}/{ref}",
        "stated_by": f"us-xx/manual/{page}",
        **extra,
    }


def _select(ref: str, **extra) -> dict:
    return {**_alias(ref.partition("#")[2], ref), "op": "select", **extra}


# --- a program of two files that import each other's values, and no joins --------


def test_a_program_of_two_files_without_joins_passes(program: Program) -> None:
    program.file(
        "levy",
        _rule("levy_rate", None, "Rate", "0.05", kind="parameter"),
        _usd("levy", "levy_rate * counted_pay", entity="Person", period="Year"),
    )
    program.file("pay", _usd("pay_over_cap", "max(0, pay - cap)", entity="Payment"))
    program.map(roots=("levy", "pay"), outputs=("levy",))

    assert program.check() == []
    text = (program.root / PROGRAM_FILE).read_text()
    assert "transformations" not in yaml.safe_load(text)


def test_the_files_of_a_federal_program_are_federal() -> None:
    targets = ["us:statutes/26/1", "us-xx:statutes/1"]
    assert pa._scope_mapping("us/payroll/levy", targets[:1]) == {
        "federal": ["statutes/26/1"]
    }
    assert pa._scope_mapping("us-xx/relief", targets) == {
        "federal": ["statutes/26/1"],
        "state": ["statutes/1"],
    }


# --- filling: person or household, month, unit, and never the name alone ----------


def _reader(**extra) -> dict:
    return _usd("out", "part + 1", **extra)


def test_a_rule_on_the_readers_page_fills_the_name(program: Program) -> None:
    program.file("root", _reader(), page="us-xx/manual/one-page")
    program.file("part", _usd("part", "asked"), page="us-xx/manual/one-page")
    program.map()

    result = program.assemble()
    assert result.refusals == []
    assert result.report["fills"]["by_name"] == {"part": f"{MANUAL}/part"}


def test_the_page_that_a_composition_names_ties_nothing(program: Program) -> None:
    # Compositions name a page by convention: many of them name the same one.
    page = "us-xx/manual/one-page"
    program.file("root", _reader(), page=page, kind="composition")
    program.file("part", _usd("part", "asked"), page=page)
    program.map()
    assert program.slot("part")["same_name_alone"] == [f"{MANUAL}/part"]


def test_the_name_alone_fills_nothing(program: Program) -> None:
    program.file("root", _reader())
    program.file("part", _usd("part", "asked"))
    program.map()

    assert program.assemble().report["fills"]["by_name"] == {}
    assert program.slot("part")["same_name_alone"] == [f"{MANUAL}/part"]
    [failure] = program.check()
    assert "part, read by us-xx:policies/agency/manual/root#out" in failure
    assert f"{MANUAL}/part has the name alone" in failure

    program.map(_select("part#part"))
    assert program.check() == []


@pytest.mark.parametrize(
    ("rule", "key", "why"),
    [
        (_usd("part", "asked", period="Year"), "same_name_other_value", "period Year"),
        (
            _rule("part", "Household", "Money", "asked", unit="EUR"),
            "same_name_other_value",
            "needs Money in USD, and the rule gives Money in EUR",
        ),
        (
            _rule("part", "Household", "Money", "asked"),
            "same_name_other_value",
            "Money without a unit",
        ),
        (_yes("part", "asked"), "same_name_other_value", "gives yes or no"),
        (_usd("part", "asked", entity="Person"), "same_name_other_entity", "(Person)"),
    ],
)
def test_a_rule_that_is_something_else_fills_nothing(
    program: Program, rule: dict, key: str, why: str
) -> None:
    # One page, so only the kind of value can stop it.
    program.file("root", _reader(), page="us-xx/manual/one-page")
    program.file("part", rule, page="us-xx/manual/one-page")
    program.map()

    assert program.assemble().report["fills"]["by_name"] == {}
    assert why in program.slot("part")[key][0]
    # Naming the rule does not help: it still is something else.
    program.map(_select("part#part", stated_by="us-xx/manual/one-page"))
    [reason] = program.reasons()
    assert reason.startswith("select part: source")


@pytest.mark.parametrize(
    "other",
    [
        _usd("part", "asked", period="Day"),
        _rule("part", "Household", "Money", "asked", unit="EUR"),
    ],
)
def test_of_two_rules_of_one_name_the_one_that_fits_is_taken(
    program: Program, other: dict
) -> None:
    program.file("root", _reader(), page="us-xx/manual/one-page")
    program.file("part", _usd("part", "asked"), page="us-xx/manual/one-page")
    program.file("part-other", other, page="us-xx/manual/one-page")
    program.map()

    assert program.assemble().report["fills"]["by_name"] == {"part": f"{MANUAL}/part"}


def test_two_rules_that_both_fit_fill_nothing(program: Program) -> None:
    program.file("root", _reader(), page="us-xx/manual/one-page")
    program.file("part", _usd("part", "asked"), page="us-xx/manual/one-page")
    program.file("part-elsewhere", _usd("part", "asked"))
    program.map()

    assert program.slot("part")["ambiguous_producers"] == [
        f"{MANUAL}/part",
        f"{MANUAL}/part-elsewhere",
    ]


def test_a_name_that_the_engine_would_bind_by_itself_is_refused(
    program: Program,
) -> None:
    # Both files are loaded for a reason of their own. The engine puts them into
    # one program and would give the reader the other file's rule.
    program.file("root", _reader())
    program.file("part", _usd("part", "asked"), _usd("other", "asked"))
    program.map(roots=("root", "part"), outputs=("out", "other"))
    [reason] = program.reasons()
    assert reason.startswith(f"name part: {MANUAL}/root#out would get {MANUAL}/part")
    assert "only because the names are equal" in reason

    program.map(_select("part#part"), roots=("root", "part"), outputs=("out", "other"))
    assert program.check() == []


def test_names_are_checked_in_rules_that_no_output_reads_too(
    program: Program,
) -> None:
    program.file("root", _usd("out", "12"), _usd("aside", "part + 1"))
    program.file("part", _usd("part", "asked"), _usd("other", "asked"))
    program.map(roots=("root", "part"), outputs=("out", "other"))
    [reason] = program.reasons()
    assert reason.startswith(f"name part: {MANUAL}/root#aside would get {MANUAL}/part")


@pytest.mark.parametrize("imports", [("part",), ("middle",)])
def test_an_import_ties_the_rule_to_its_reader(program: Program, imports) -> None:
    program.file("root", _reader(), imports=imports)
    program.file("middle", _usd("middle", "part"), imports=("part",))
    program.file("part", _usd("part", "asked"))
    program.map()
    assert program.reasons() == []


def test_a_parameter_is_bound_by_name_alone_no_more_than_a_rule(
    program: Program,
) -> None:
    amount = _rule("part", None, "Money", "12", kind="parameter", unit="USD")
    program.file("root", _reader())
    program.file("part", amount, _usd("other", "asked"))
    program.map(roots=("root", "part"), outputs=("out", "other"))
    [reason] = program.reasons()
    assert "only because the names are equal" in reason

    # Naming its file is enough, also when nothing else of the file is read.
    program.map(_select("part#part"))
    result = program.assemble()
    assert result.refusals == []
    assert result.report["scope"] == [f"{MANUAL}/part", f"{MANUAL}/root"]


def test_an_imported_rule_about_somebody_else_is_refused(program: Program) -> None:
    program.file("root", _reader(), imports=("part",))
    program.file("part", _usd("part", "asked", entity="Person"))
    program.map()
    [reason] = program.reasons()
    assert "which is not what it needs" in reason
    assert "a read across entities needs an encoded aggregation" in reason


@pytest.mark.parametrize(
    ("relation", "filled"),
    [
        (RELATION, True),
        # The file does not say who the members are.
        ({**RELATION, "data_relation": {"arity": 2}}, False),
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Asset", "Household"]},
            },
            False,
        ),
    ],
)
def test_a_rule_read_about_the_members_is_about_them(
    program: Program, relation: dict, filled: bool
) -> None:
    page = "us-xx/manual/one-page"
    program.file(
        "root",
        relation,
        _yes("out", "count_where(member_of_home, passes) > 0"),
        page=page,
    )
    program.file("passes", _yes("passes", "asked", entity="Person"), page=page)
    program.map()
    assert ("passes" in program.assemble().report["fills"]["by_name"]) is filled


def test_the_members_of_a_relation_are_not_taken_by_the_name_alone(
    program: Program,
) -> None:
    program.file(
        "root", _yes("out", "count_where(member_of_home, passes) > 0"), imports=("who",)
    )
    program.file("who", _yes("passes", "asked", entity="Person"))
    program.file("home", RELATION, _usd("other", "asked"))
    program.map(roots=("root", "home"), outputs=("out", "other"))
    [reason] = program.reasons()
    assert reason.startswith(
        f"name member_of_home: {MANUAL}/root#out would get {MANUAL}/home#member_of_home "
        "only because the names are equal"
    )

    program.file("who", RELATION, _yes("passes", "asked", entity="Person"))
    assert program.reasons() == []


# --- the closed set ---------------------------------------------------------------


@pytest.mark.parametrize("op", ["sum", "bar", "somebody", "any_of", "formula"])
def test_every_other_operation_is_refused(program: Program, op: str) -> None:
    program.file("root", _reader())
    program.file("part", _usd("piece", "asked"))
    program.map({**_alias("part", "part#piece"), "op": op})
    [reason] = program.reasons()
    assert f"operation {op!r} is not in the closed set ['alias', 'select']" in reason


def test_an_alias_answers_an_output(program: Program) -> None:
    program.file("part", _usd("piece", "asked"))
    program.map(_alias("out", "part#piece"), roots=("part",))
    result = program.assemble()
    assert result.refusals == []
    assert [item["name"] for item in result.spec["transformations"]] == ["out"]


def test_a_join_that_reads_its_own_answer_is_refused(program: Program) -> None:
    program.file("root", _reader())
    program.file("part", _usd("piece", "step"), _usd("step", "part"))
    program.map(_alias("part", "part#piece"))
    [reason] = program.reasons()
    assert reason == (
        "scope part: reads its own answer: part reads piece reads step reads part"
    )


# --- the first day ------------------------------------------------------------------


def _started(program: Program) -> str:
    [item] = program.assemble().spec["transformations"]
    return item["effective_from"]


@pytest.mark.parametrize("start", ["1990-01-01", "2026-04-29"])
def test_a_join_starts_when_the_rule_it_reads_starts(
    program: Program, start: str
) -> None:
    # The second one starts after the program: earlier months get no answer.
    program.file("root", _reader())
    program.file("part", _since(_usd("piece", "asked"), start))
    program.map(_alias("part", "part#piece"))
    assert _started(program) == start
    assert program.assemble().report["wiring_nodes"][0]["starts"] == start


def test_a_join_starts_with_the_first_version(program: Program) -> None:
    rule = _since(_usd("piece", "asked"), "2027-01-01")
    rule["versions"].append({"effective_from": "2026-02-01", "formula": "asked_before"})
    program.file("root", _reader())
    program.file("part", rule)
    program.map(_alias("part", "part#piece"))
    assert _started(program) == "2026-02-01"


def test_a_rule_without_a_first_day_joins_nothing(program: Program) -> None:
    program.file("root", _reader())
    program.file("part", _since(_usd("piece", "asked"), None))
    program.map(_alias("part", "part#piece"))
    [reason] = program.reasons()
    assert "us-xx:policies/agency/manual/part#piece states no first day" in reason


def _dated(name: str, *days: tuple[str, str | None]) -> pa.Rule:
    return pa.Rule(
        name, "derived", "Household", "Money", "Month", "USD", (), "f", (), days
    )


def test_the_latest_first_day_counts() -> None:
    early = _dated("early", ("2020-01-01", None))
    late = _dated("late", ("2026-04-29", None))
    ended = _dated("ended", ("2020-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31"))
    assert pa._join_start([early, late]) == ("2026-04-29", None)
    assert pa._join_start([early, ended]) == ("2020-01-01", None)
    start, why = pa._join_start([ended, late])
    assert start == ""
    assert why == (
        "f#ended ends on 2025-12-31, before f#late begins on 2026-04-29: "
        "there is no day on which the join applies"
    )


def test_the_slot_map_states_no_first_day(program: Program) -> None:
    program.file("root", _reader())
    program.map(effective_from="2026-01-01")
    with pytest.raises(pa.AssembleError, match="unknown keys: effective_from"):
        program.assemble()


def test_two_years_of_one_rule_are_refused_with_the_reason(program: Program) -> None:
    program.file("root", _reader(), imports=("cola-2026", "cola-2027"))
    program.file("cola-2026", _since(_usd("part", "12"), "2025-10-01", "2026-09-30"))
    program.file("cola-2027", _since(_usd("part", "13"), "2026-10-01"))
    program.map()
    assert any(
        f"than one scoped module: {MANUAL}/cola-2026, {MANUAL}/cola-2027. A program "
        "holds one of them: the assembler does not join the files that publish one "
        "rule for different years" in reason
        for reason in program.reasons()
    ), program.reasons()


# --- what stands below the program ------------------------------------------------


def _three_files(program: Program, **deep) -> None:
    """The program's own file, the source of its alias, and a file below that."""

    program.file("root", _reader())
    program.file("part", _usd("piece", "deep"), imports=("deep",))
    program.file("deep", _usd("deep", "asked"), **deep)
    program.map(_alias("part", "part#piece"))


@pytest.mark.parametrize("name", ["root", "part", "deep"])
def test_every_file_below_the_program_is_signed(program: Program, name: str) -> None:
    _three_files(program)
    assert program.check() == []
    [failure] = program.check(unsigned=[name])
    assert failure == (
        f"input module {MANUAL}/{name} ({STATE}/{name}.yaml) is not signed: no root "
        "encoding manifest lists its current sha256"
    )


def test_a_file_that_is_only_imported_is_signed_too(program: Program) -> None:
    program.file("root", _usd("out", "12"), imports=("aside",))
    program.file("aside", _usd("aside", "asked"))
    program.map()
    assert program.check() == []
    [failure] = program.check(unsigned=["aside"])
    assert f"{MANUAL}/aside" in failure


def test_no_composition_stands_below_the_program(program: Program) -> None:
    _three_files(program, kind="composition")
    [failure] = program.check()
    assert failure == (
        f"refused scope {MANUAL}/deep: is a composition written by hand: a program "
        "rests on encoded pages only"
    )


RENEWS = "axiom-encode migrate-retired-source-metadata"
RUN = {"tool": "axiom-encode encode --apply", "backend": "openai"}


def _renew(program: Program, prior: dict) -> None:
    """Sign the files again with a manifest that carries an older record on."""

    _sign(program.root, tool=RENEWS, prior_manifest=prior)


@pytest.mark.parametrize(
    "prior",
    [
        {"kind": "legacy", "manifest": {"backend": "manual"}},
        {"kind": "legacy", "manifest": {"backend": "deterministic"}},
        # An old record is not verified, whatever it says of itself.
        {"kind": "legacy", "manifest": RUN},
        {"kind": "old-layout", "path": "somewhere"},
        {"kind": "absent"},
    ],
)
def test_a_signature_without_an_encoder_run_is_none(
    program: Program, prior: dict
) -> None:
    _three_files(program)
    assert program.check() == []
    _renew(program, prior)
    failures = program.checked()
    assert len(failures) == 3
    for failure in failures:
        assert "it signs the file again without an encoder run" in failure

    # A renewed record that is an encoder run counts.
    _renew(program, {"manifest": RUN})
    assert program.checked() == []


def test_the_slot_map_has_no_automatic_gate(program: Program) -> None:
    program.file("root", _usd("out", "12"))
    program.map(auto_gate_outputs=["out"])
    with pytest.raises(pa.AssembleError, match="unknown keys: auto_gate_outputs"):
        program.assemble()


# --- open names -------------------------------------------------------------------


def test_an_open_name_is_a_listed_fact(program: Program) -> None:
    program.file("root", _yes("out", "lives_here and not away"))
    program.map()
    assert program.check() == [
        f"away, read by {MANUAL}/root#out, has no answer: it is not on the list of facts"
    ]
    write_facts(program.root, {**FACTS, "away": ("Household", "yes or no")})
    assert program.checked() == []


@pytest.mark.parametrize(
    ("fact", "why"),
    [
        (("Person", "yes or no"), "the listed fact is about a Person"),
        (("Household", "amount"), "the listed fact is of the kind amount"),
    ],
)
def test_a_fact_about_somebody_or_something_else_is_no_answer(
    program: Program, fact: tuple[str, str], why: str
) -> None:
    program.file("root", _yes("out", "lives_here"))
    program.map()
    write_facts(program.root, {"lives_here": fact})
    [failure] = program.check()
    assert why in failure


# --- an open answer never becomes a yes --------------------------------------------


def _anybody(program: Program, reader: str, *more: dict) -> None:
    """``anybody`` asks whether one member passes; ``reader`` reads that."""

    program.file("root", _yes("out", reader), *more)
    program.file(
        "anybody",
        RELATION,
        _yes("anybody_passes", "count_where(member_of_home, adult) > 0"),
    )
    program.map(_alias("somebody_there", "anybody#anybody_passes"))


def test_a_no_about_a_home_without_stated_members_is_never_turned(
    program: Program,
) -> None:
    _anybody(program, "somebody_there and lives_here")
    assert program.reasons() == []

    _anybody(program, "lives_here and not somebody_there")
    [reason] = program.reasons()
    assert reason == (
        f"alias somebody_there: {MANUAL}/anybody#anybody_passes says no about a "
        f"household whose members nobody stated, and {MANUAL}/root#out says yes when "
        "somebody_there is no"
    )


def test_it_is_not_turned_further_up_either(program: Program) -> None:
    _anybody(program, "not step", _yes("step", "somebody_there and lives_here"))
    [reason] = program.reasons()
    assert reason.endswith(f"{MANUAL}/root#out says yes when step is no")


def _ask(engine: Path, artifact: Path, facts: dict, members=()) -> dict:
    """One household's question to the compiled program."""

    month = {"start": "2026-01-01", "end": "2026-01-31"}

    def fact(name: str, about: str, who: str, value: bool) -> dict:
        return {
            "name": name,
            "entity": about,
            "entity_id": who,
            "interval": month,
            "value": {"kind": "bool", "value": value},
        }

    inputs = [
        fact(f"{MANUAL}/root#input.lives_here", "Household", "home", value)
        for value in facts.values()
    ]
    relations = []
    for who, adult in members:
        inputs.append(fact(f"{MANUAL}/anybody#input.adult", "Person", who, adult))
        relations.append(
            {
                "name": f"{MANUAL}/anybody#relation.member_of_home",
                "tuple": [who, "home"],
                "interval": month,
            }
        )
    request = {
        "mode": "explain",
        "dataset": {"inputs": inputs, "relations": relations},
        "queries": [
            {
                "entity_id": "home",
                "period": {"period_kind": "month", **month},
                "outputs": [f"{MANUAL}/root#out"],
            }
        ],
    }
    ran = subprocess.run(
        [str(engine), "run-compiled", "--artifact", str(artifact)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=False,
        timeout=HANG_TIMEOUT_SECONDS,
    )
    if ran.returncode:
        return {"stopped": ran.stderr}
    [answer] = json.loads(ran.stdout)["results"]
    return answer["outputs"][f"{MANUAL}/root#out"]


def test_what_the_engine_answers_from_an_alias(
    program: Program, tmp_path: Path, real_engine, real_composer
) -> None:
    """The three answers that the refusals above rest on."""

    _anybody(program, "lives_here and somebody_there")
    assert program.check() == []
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    for command in (
        [
            *(real_composer, program.root / PROGRAM_FILE, "-o", composed),
            *("--rulespec-root", program.root),
        ],
        [
            *(real_engine.binary, "compile-composed", "--program", composed),
            *("--rulespec-root", program.root, "--output", artifact),
        ],
    ):
        made = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )
        assert made.returncode == 0, made.stderr

    def ask(facts: dict, members=()) -> dict:
        return _ask(real_engine.binary, artifact, facts, members)

    here = {"lives_here": True}
    assert ask(here, [("one", True)])["outcome"] == "holds"
    # Nobody stated is nobody: a no, which is why it is never turned round.
    assert ask(here)["outcome"] == "not_holds"
    # A fact that nobody stated is no answer at all.
    assert "missing input" in ask({}, [("one", True)])["stopped"]


# --- the pin ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ('axiom_encode_version = "0.2.1"', "has no composer_ref"),
        ('composer_ref = "main"', "has no composer_ref"),
        (f'composer_ref = "{"d" * 40}"', f"pins the composer {'d' * 40}; this is"),
        (f'composer_ref = "{COMMIT}"', None),
    ],
)
def test_the_composer_has_a_pin_of_its_own(tmp_path: Path, line: str, why) -> None:
    path = tmp_path / ".axiom" / "workflow-toolchain.toml"
    path.parent.mkdir()
    path.write_text(f"[workflow_toolchain]\n{line}\n")
    issue = pa.tool_pin_issue(tmp_path)
    assert issue is None if why is None else why in issue


def test_code_that_is_no_commit_is_not_the_pinned_composer(
    tmp_path: Path, monkeypatch
) -> None:
    _pin(tmp_path)
    monkeypatch.setattr(pa, "running_commit", lambda: None)
    assert "no unchanged checkout or install" in pa.tool_pin_issue(tmp_path)


# --- the list of facts --------------------------------------------------------------


def test_the_list_of_facts_is_read_whole_or_not_at_all(tmp_path: Path) -> None:
    assert load_facts(tmp_path) == {}
    path = tmp_path.joinpath(*FACTS_FILE)
    path.parent.mkdir(parents=True)
    entry = {"name": "lives_here", "about": "Household", "kind": "yes or no"}
    for facts, why in (
        ([entry], None),
        ([entry, entry], "listed twice"),
        ([{**entry, "kind": "legal question"}], "which is none of"),
        ([{"name": "lives_here"}], "whom it is about"),
        ([{**entry, "note": "more"}], "and nothing else"),
        ("lives_here", "no list of facts"),
    ):
        path.write_text(json.dumps({"schema": FACTS_SCHEMA, "facts": facts}))
        if why is None:
            assert load_facts(tmp_path) == {
                "lives_here": Fact("lives_here", "Household", "yes or no")
            }
            continue
        with pytest.raises(FactsError, match=why):
            load_facts(tmp_path)
    for text, why in (("facts: []", "is not a"), ("{", "cannot be read")):
        path.write_text(text)
        with pytest.raises(FactsError, match=why):
            load_facts(tmp_path)
    path.unlink()
    path.symlink_to(tmp_path / "elsewhere.yaml")
    with pytest.raises(FactsError, match="symlink"):
        load_facts(tmp_path)
