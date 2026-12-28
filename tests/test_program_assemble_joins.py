"""What ties two rules together in an assembled program, and what does not.

Made-up files with made-up names. Each test takes one way in which a value of
the wrong kind, of the wrong month, about somebody else, from an unsigned file
or from nowhere could get into a program, and expects the refusal that names it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_build import assemble_and_build
from axiom_encode.program_facts import (
    FACTS_FILE,
    FACTS_SCHEMA,
    Fact,
    FactsError,
    load_facts,
)
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_stand_in import (
    MEANS,
    with_filters,  # noqa: F401
    without_the_tools,  # noqa: F401
)
from tests.test_program_assemble import STATE, _module, _rule, write_facts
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


def stated_list(name: str, *fills: str, about: str = "Household", nobody=None) -> dict:
    entry = {"name": name, "of": "Person", "about": about, "holds": "everybody"}
    if nobody is not None:
        entry |= {"holds": "some", "nobody": nobody}
    return {**entry, "fills": list(fills)}


class Program:
    """A made-up program: the files under one folder, their slot map and facts."""

    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "rulespec-us"
        self.slots = tmp_path / "slots.yaml"
        #: Each relation of people, with the two that it relates.
        self.people: dict[str, tuple[str, str]] = {}
        write_facts(self.root, FACTS)

    def file(
        self, name: str, *rules: dict, page: str | None = None, imports=(), kind=None
    ):
        """Write ``<manual>/<name>.yaml``, on a page of its own unless one is given.

        Its relations of people go into the lists: those of one name into one.
        """

        path = self.root / STATE / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = _module(
            page or f"us-xx/manual/{name}",
            list(rules),
            kind=kind,
            imports=[f"{MANUAL}/{item}" for item in imports],
        )
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        here = f"{MANUAL}/{name}#relation."
        self.people = {
            ref: pair for ref, pair in self.people.items() if not ref.startswith(here)
        } | {
            here + rule["name"]: tuple(rule["data_relation"]["arguments"])
            for rule in rules
            if (rule.get("data_relation") or {}).get("arguments", [""])[0] == "Person"
        }
        facts = json.loads(self.root.joinpath(*FACTS_FILE).read_text())["facts"]
        write_facts(
            self.root,
            {item["name"]: (item["about"], item["kind"]) for item in facts},
            self.lists(),
        )
        return path

    def lists(self) -> list[dict]:
        """``member_of_...`` holds everybody, any other relation some people."""

        lists: dict[tuple[str, str], list[str]] = {}
        for ref, (_, holder) in sorted(self.people.items()):
            lists.setdefault((ref.rpartition(".")[2], holder), []).append(ref)
        return [
            stated_list(relation, *refs, about=holder)
            if relation.startswith("member_of_")
            else stated_list(relation, *refs, about=holder, nobody=f"no_{relation}")
            for (relation, holder), refs in lists.items()
        ]

    def map(self, roots=("root",), outputs=("out",), **extra) -> None:
        self.slots.write_text(
            yaml.safe_dump(
                {
                    "schema": pa.SLOT_MAP_SCHEMA,
                    "program": "us-xx/relief",
                    "period": "2026-01",
                    "until": "2026-12-31",
                    "program_file": PROGRAM_FILE,
                    "outputs": list(outputs),
                    "roots": [f"{MANUAL}/{root}" for root in roots],
                    "pool": ["us-xx:policies/agency"],
                    **extra,
                },
                sort_keys=False,
            )
        )

    def assemble(self) -> pa.Assembly:
        slot_map = pa.load_slot_map(self.slots)
        inputs = pa._load_inputs(self.root, slot_map)
        return assemble_and_build(self.root, slot_map, inputs, MEANS)

    def reasons(self) -> list[str]:
        """Each refusal. That it can't be built counts only if nothing else is refused:
        what is refused may be the reason."""

        refused = self.assemble().refusals
        refused = [one for one in refused if one.op != pa.NOT_BUILT] or refused
        return [f"{one.op} {one.slot}: {one.reason}" for one in refused]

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
        return pa.check_one(self.root, self.slots, verifier, MEANS)[0]


@pytest.fixture
def program(tmp_path: Path) -> Program:
    return Program(tmp_path)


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
    written = yaml.safe_load((program.root / PROGRAM_FILE).read_text())
    assert [entry["name"] for entry in written["transformations"]] == ["answer_levy"]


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
    assert "open part: read by us-xx:policies/agency/manual/root#out" in failure
    assert f"{MANUAL}/part has the name alone" in failure

    program.file("root", _reader(), imports=("part",))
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

    program.file("root", _reader(), imports=("part",))
    assert program.check() == []


def test_net_gains_dont_get_the_gross_gains_by_the_name_alone(program: Program) -> None:
    # The first page means gains less losses, and the other one gains alone. They use
    # one name, as 26 USC 1(h) and 1222 do.
    program.file("net", _usd("out", "asked + long_term_gains"))
    gross = _usd("long_term_gains", "asked")
    program.file("gross", gross, _usd("other", "asked"))
    program.map(roots=("net",))
    # Without the other page, it's a question to the household.
    assert [r.slot for r in program.assemble().refusals] == ["long_term_gains"]
    assert program.slot("long_term_gains")["read_by"] == ["out"]
    program.map(roots=("net", "gross"), outputs=("out", "other"))
    [reason] = program.reasons()
    assert reason.startswith(
        f"name long_term_gains: {MANUAL}/net#out would get {MANUAL}/gross"
    )


def test_a_person_never_gets_the_status_of_the_return(program: Program) -> None:
    def reasons(own: str) -> list[str]:
        child = _yes("child_files_alone", f"{own} != 1", entity="Person")
        program.file("child", child)
        program.file("rate", _yes("joint", "filing_status == 1", entity="TaxUnit"))
        program.map(roots=("child", "rate"), outputs=("child_files_alone", "joint"))
        whose = {"filing_status": "TaxUnit", "individual_filing_status": "Person"}
        facts = [
            {"name": name, "about": about, "kind": "number"}
            for name, about in whose.items()
        ]
        facts[0]["fills"] = [
            f"{MANUAL}/{file}#input.filing_status" for file in ("child", "rate")
        ]
        path = program.root.joinpath(*FACTS_FILE)
        path.write_text(json.dumps({"schema": FACTS_SCHEMA, "facts": facts}))
        return program.reasons()

    [reason] = reasons("filing_status")
    assert reason.startswith("open filing_status: ")
    assert "Person" in reason and "TaxUnit" in reason
    facts = reasons("individual_filing_status")
    assert [why for why in facts if "individual" in why] == []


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

    program.file("root", _reader(), imports=("part",))
    assert program.reasons() == []


def test_an_imported_rule_about_somebody_else_is_refused(program: Program) -> None:
    program.file("root", _reader(), imports=("part",))
    program.file("part", _usd("part", "counted_pay", entity="Person"))
    program.map()
    [reason] = program.reasons()
    assert "which is not what it needs" in reason
    assert "a read across entities needs an encoded aggregation" in reason


@pytest.mark.parametrize(
    ("relation", "filled"),
    [
        (RELATION, True),
        # A tax return is named before its members, a home after them.
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Household", "Person"]},
            },
            True,
        ),
        # The file does not say who the members are.
        ({**RELATION, "data_relation": {"arity": 2}}, False),
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Asset", "Household"]},
            },
            False,
        ),
        # A relation that the reader has no part in.
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["Person", "TaxUnit"]},
            },
            False,
        ),
        (
            {
                **RELATION,
                "data_relation": {"arity": 2, "arguments": ["TaxUnit", "Person"]},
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
    program.file("who", _yes("passes", "adult", entity="Person"))
    program.file("home", RELATION, _usd("other", "asked"))
    program.map(roots=("root", "home"), outputs=("out", "other"))
    assert any(
        reason.startswith(f"people member_of_home: {MANUAL}/root#out (line ")
        for reason in program.reasons()
    )

    program.file(
        "root",
        RELATION,
        _yes("out", "count_where(member_of_home, passes) > 0"),
        imports=("who",),
    )
    assert program.reasons() == []


# --- no link is kept by hand --------------------------------------------------------


@pytest.mark.parametrize("op", ["alias", "select", "sum", "bar", "somebody"])
def test_a_link_kept_by_hand_is_refused(program: Program, op: str) -> None:
    program.file("root", _reader())
    program.file("part", _usd("part", "asked"))
    link = {"slot": "part", "op": op, "from": f"{MANUAL}/part#part"}
    program.map(fills=[link])
    [failure] = program.checked()
    assert failure.endswith(
        "slot map has fills: only an encoded page connects one name with another"
    )


def test_the_slot_map_states_no_first_day(program: Program) -> None:
    program.file("root", _reader())
    program.map(effective_from="2026-01-01")
    with pytest.raises(pa.AssembleError, match="unknown keys: effective_from"):
        program.assemble()


# --- what stands below the program ------------------------------------------------


def _three_files(program: Program, **deep) -> None:
    """The program's own file, one that it imports, and a file below that."""

    program.file("root", _reader(), imports=("part",))
    program.file("part", _usd("part", "deep"), imports=("deep",))
    program.file("deep", _usd("deep", "asked"), **deep)
    program.map()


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
        assert "it names no encoder run" in failure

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
        f"refused open away: read by {MANUAL}/root#out, and nothing answers it: it is "
        "not on the list of facts"
    ]
    write_facts(program.root, {**FACTS, "away": ("Household", "yes or no")})
    # The preview of the refused program isn't the program.
    [why] = program.checked()
    assert "committed bytes differ" in why and "-# REFUSED" in why
    assert program.check() == []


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


def _of(relation: str, *pair: str, **more) -> dict:
    return {
        "name": relation,
        "kind": "data_relation",
        "data_relation": {"arity": 2, "arguments": list(pair)},
        **more,
    }


def test_the_relation_of_the_readers_own_file_counts(program: Program) -> None:
    # Another file has a relation of that name, about tax units. Its name sorts first.
    page = "us-xx/manual/one-page"
    counted = _usd("out", "count_where(member_of_home, passes) * 10")
    program.file(
        "units", _of("member_of_home", "TaxUnit", "Household"), _usd("units", "asked")
    )
    program.file("passes", _yes("passes", "adult", entity="Person"), page=page)
    program.map(roots=("root", "units"), outputs=("out", "units"))

    program.file("root", RELATION, counted, page=page)
    result = program.assemble()
    assert result.refusals == []
    assert result.report["fills"]["by_name"] == {"passes": f"{MANUAL}/passes"}

    program.file(
        "root", _of("member_of_home", "TaxUnit", "Household"), counted, page=page
    )
    program.file("units", RELATION, _usd("units", "asked"))
    result = program.assemble()
    assert result.report["fills"]["by_name"] == {}
    assert "(Person)" in program.slot("passes")["same_name_other_entity"][0]


@pytest.mark.parametrize("page", [None, "us-xx/manual/one-page"])
def test_a_relation_of_another_file_is_nobodys(
    program: Program, page: str | None
) -> None:
    # The pinned engine looks in the reader's own file only, imported or not, and
    # counts nobody although somebody is stated. Newer ones take an imported one.
    imports = () if page else ("home",)
    program.file("home", RELATION, _usd("home", "asked"), page=page)
    program.file("root", _usd("out", "len(member_of_home)"), page=page, imports=imports)
    program.map(roots=("root", "home"), outputs=("out", "home"))
    text = (program.root / STATE / "root.yaml").read_text().splitlines()
    line = next(at for at, row in enumerate(text, 1) if row.strip() == "- name: out")
    reason = (
        f"people member_of_home: {MANUAL}/root#out (line {line}) counts it, it stands "
        f"in {MANUAL}/home, and its own file doesn't declare it. An engine may find "
        f"nobody then: declare it in {MANUAL}/root, or count there and import the "
        "result"
    )
    assert reason in program.reasons()

    # Both ways out.
    program.file(
        "root", RELATION, _usd("out", "len(member_of_home)"), page=page, imports=imports
    )
    assert program.reasons() == []
    program.file("home", RELATION, _usd("home", "len(member_of_home)"), page=page)
    program.file("root", _usd("out", "home"), page=page, imports=imports)
    assert program.reasons() == []


def test_a_relation_that_no_file_has_is_no_fact(program: Program) -> None:
    program.file("root", _usd("out", "len(member_of_home) * 10"))
    program.map()
    write_facts(program.root, {"member_of_home": ("Household", "amount")})
    why = "root#out counts its members, and no loaded file says who they are"
    assert [one for one in program.reasons() if one.endswith(why)]


# --- what a listed fact is ----------------------------------------------------------


@pytest.mark.parametrize(
    ("rules", "outputs", "why"),
    [
        (
            [_usd("out", "asked + 1"), _usd("year", "asked + 1", period="Year")],
            ("out", "year"),
            "a listed fact has one period, and the name is read for Month and for Year",
        ),
        (
            [
                _usd("out", "asked + 1"),
                _rule("euros", "Household", "Money", "asked + 1", unit="EUR"),
            ],
            ("out", "euros"),
            "a listed fact has one unit, and the name is read as Money in EUR and as "
            "Money in USD",
        ),
    ],
)
def test_a_listed_fact_has_one_period_and_one_unit(
    program: Program, rules: list, outputs: tuple, why: str
) -> None:
    # Two files, as the engine gives both the one value that somebody states.
    program.file("root", rules[0])
    program.file("other", rules[1])
    program.map(roots=("root", "other"), outputs=outputs)
    [reason] = program.reasons()
    assert reason.startswith("open asked: ")
    assert reason.endswith(why)


def test_a_fact_is_no_answer_where_nobody_can_tell_whose_it_is() -> None:
    need = pa.Need(unclear=("no file says who they are",))
    why = pa._fact_misfit(Fact("adult", "Person", "yes or no"), need)
    assert why == (
        "nobody can tell whether the listed fact is meant: no file says who they are"
    )


def test_a_listed_fact_that_a_page_works_out_is_refused(program: Program) -> None:
    program.file("root", _reader())
    program.file("part", _usd("part", "asked"))
    program.map()
    write_facts(program.root, {**FACTS, "part": ("Household", "amount")})
    [reason] = program.reasons()
    assert f"it is on the list of facts, and {MANUAL}/part works it out" in reason

    # Something else of that name is said, and no reason to refuse.
    program.file("part", _usd("part", "asked", period="Year"))
    result = program.assemble()
    assert result.refusals == []
    [note] = result.report["notes"]
    assert note.startswith("part is asked as a fact; the pool has the name too (")
    assert "period Year" in note


# --- names that a formula hides ---------------------------------------------------------


def test_a_comment_hides_no_name(program: Program) -> None:
    program.file("root", _usd("out", "part + 1  # part (see page 3)"))
    program.map()
    assert "open part: " in program.reasons()[0]

    program.file("part", _usd("part", "asked"), _usd("other", "asked"))
    program.map(roots=("root", "part"), outputs=("out", "other"))
    assert "only because the names are equal" in program.reasons()[0]


def test_what_a_parameter_reads_is_read_too(program: Program) -> None:
    amount = _rule("amount", None, "Money", "base * 2", kind="parameter")
    base = _rule("base", None, "Money", "12", kind="parameter")
    program.file("root", _usd("out", "amount"), amount)
    program.map()
    [reason] = program.reasons()
    assert reason.startswith(f"open base: read by {MANUAL}/root#amount")

    program.file("root", _usd("out", "amount"), amount, base)
    assert program.reasons() == []

    program.file("root", _usd("out", "amount"), amount, _usd("base", "asked"))
    [reason] = program.reasons()
    assert reason.endswith("is a parameter, which belongs to nobody, and reads base")


PEOPLE = "len(counted_people) * 10"


def test_what_the_readers_own_derived_relation_reads_is_read_too(
    program: Program,
    with_filters,  # noqa: F811
) -> None:
    def filtered(name: str, test: str) -> dict:
        return {
            "name": name,
            "kind": "derived_relation",
            "derived_relation": {
                "arity": 2,
                "source_relation": f"{MANUAL}/home#relation.member_of_home",
                "slot_entities": ["Person", "Household"],
            },
            "versions": [{"effective_from": "2026-01-01", "formula": test}],
        }

    program.file("home", RELATION)
    adults = filtered("adults", "adult")
    program.file("aside", adults, _usd("aside", "asked"), imports=("home",))
    program.file(
        "root",
        filtered("counted_people", "hidden"),
        _usd("out", PEOPLE),
        imports=("home",),
    )
    program.map(roots=("root", "aside"), outputs=("out", "aside"))
    [reason] = program.reasons()
    assert reason.startswith(f"open hidden: read by {MANUAL}/root#counted_people")
    write_facts(program.root, {**FACTS, "hidden": ("Person", "yes or no")})
    # The engine for published programs takes no answer that only a filter reads.
    [reason] = program.reasons()
    assert f"only the filter {MANUAL}/root#counted_people reads it" in reason
    seen = _yes("seen", "hidden", entity="Person")
    counted, out = filtered("counted_people", "seen"), _usd("out", PEOPLE)
    program.file("root", counted, seen, out, imports=("home",))
    write_facts(program.root, {**FACTS, "hidden": ("Person", "yes or no")})
    assert program.reasons() == []
    # It may be a rule of another loaded file that reads the fact.
    program.file("home", RELATION, seen)
    program.file("root", filtered("counted_people", "hidden"), out, imports=("home",))
    write_facts(program.root, {**FACTS, "hidden": ("Person", "yes or no")})
    assert program.reasons() == []


@pytest.mark.usefixtures("with_filters")
@pytest.mark.parametrize(
    ("index", "body", "known"),
    [
        ("age", {"values": {1: 5, 2: 7}}, True),
        ("size", {"values": {1: 5, 2: 7}}, False),
        ("age", {"formula": "5"}, False),
    ],
)
def test_what_a_table_is_indexed_by_can_be_answered(
    program: Program, index: str, body: dict, known: bool
) -> None:
    """The engine takes an answer for it, also if only a filter reads the fact."""

    grown = {"arity": 2, "slot_entities": ["Person", "Household"]}
    grown["source_relation"] = f"{MANUAL}/root#relation.member_of_home"
    over = {"effective_from": "2026-01-01", "formula": "age >= 18"}
    filters = {"name": "grown", "kind": "derived_relation", "derived_relation": grown}
    limits = {"name": "limits", "kind": "parameter", "indexed_by": index}
    limits["versions"] = [{"effective_from": "2026-01-01", **body}]
    lists = RELATION, filters | {"versions": [over]}
    program.file("root", *lists, limits, _usd("out", "len(grown) * 10"))
    program.map()
    write_facts(program.root, {**FACTS, "age": ("Person", "number")})
    why = f"only the filter {MANUAL}/root#grown reads it"
    # The 18 has no first day in a filter, and that has a refusal of its own.
    said = [one for one in program.reasons() if not one.startswith("amount ")]
    assert [why in one for one in said] == [True] * (not known)


@pytest.mark.usefixtures("with_filters")
def test_a_filter_asks_about_the_members(program: Program) -> None:
    """The engine would ask the home for its own rule. No file does that, and the
    assembler refuses it."""

    here = {
        "name": "people_here",
        "kind": "derived_relation",
        "derived_relation": {
            "arity": 2,
            "source_relation": f"{MANUAL}/root#relation.member_of_home",
            "slot_entities": ["Person", "Household"],
        },
        "versions": [{"effective_from": "2026-01-01", "formula": "ok"}],
    }
    out = _usd("out", "len(people_here) * 10")
    adult, lives_here = _yes("ok", "adult", entity="Person"), _yes("ok", "lives_here")
    program.file("root", RELATION, here, adult, out)
    program.map()
    assert program.reasons() == []
    program.file("root", RELATION, here, lives_here, out)
    assert (
        f"name ok: {MANUAL}/root#people_here reads {MANUAL}/root#ok on Person, and it's "
        "about Household: a read across entities needs an encoded aggregation"
    ) in program.reasons()


@pytest.mark.parametrize("entity", [None, "Scalar", "Household", "Person"])
@pytest.mark.parametrize("home", ["root", "part"])
def test_a_parameter_that_names_an_entity_is_about_it(
    program: Program, entity: str | None, home: str
) -> None:
    """The engine takes it for a rule about a person, and reads it on the household."""

    pay = _rule("pay", None, "Money", "5", kind="parameter", unit="USD")
    pay |= {} if entity is None else {"entity": entity}
    out = _usd("out", "pay")
    if home == "root":
        program.file("root", out, pay)
    else:
        program.file("part", pay)
        program.file("root", out, imports=("part",))
    program.map()
    names = [one for one in program.reasons() if one.startswith("name")]
    assert ["a read across entities" in one for one in names] == [True] * (
        entity == "Person"
    )


def test_a_rule_of_the_same_file_is_about_its_readers_entity(program: Program) -> None:
    pay = _usd("pay", "counted_pay", entity="Person")
    program.file("root", _usd("out", "pay"), pay)
    program.map()
    assert (
        f"name pay: {MANUAL}/root#out reads {MANUAL}/root#pay on Household, and it's "
        "about Person: a read across entities needs an encoded aggregation"
    ) in program.reasons()
    program.file("root", RELATION, _usd("out", "sum(member_of_home.pay)"), pay)
    assert program.reasons() == []


# --- outputs and the rules on the way to them ---------------------------------------------


@pytest.mark.parametrize(
    ("output", "why"),
    [
        ("asked", "is worked out by none of the program's pages"),
        ("rate", "is a parameter"),
        ("member_of_home", "is a relation"),
    ],
)
def test_an_output_is_a_rule_of_a_page(program: Program, output: str, why: str) -> None:
    rate = _rule("rate", None, "Rate", "0.5", kind="parameter")
    program.file("root", _usd("out", "asked"), rate, RELATION)
    program.map(outputs=("out", output))
    assert program.reasons() == [f"output {output}: {why}, so nothing can answer it"]


@pytest.mark.parametrize("key", ["entity", "dtype", "period", "unit"])
def test_a_rule_on_the_way_states_what_it_is(program: Program, key: str) -> None:
    part = _usd("part", "12")
    del part[key]
    program.file("root", _reader(), part)
    program.map()
    assert f"rule part: {MANUAL}/root#part states no {key}" in program.reasons()


@pytest.mark.parametrize(
    ("days", "why"),
    [
        ([("2020-01-01", "2024-12-31")], "ended on 2024-12-31"),
        ([("2027-01-01", None)], "begins on 2027-01-01"),
        (
            [("2020-01-01", "2024-12-31"), ("2027-01-01", None)],
            "has a gap between its versions on that day",
        ),
        ([], "states no version"),
        ([("2020-01-01", "2026-01-01")], None),
        ([("2020-01-01", "2024-12-31"), ("2025-01-01", None)], None),
    ],
)
@pytest.mark.parametrize("kind", ["derived", "parameter"])
def test_a_rule_on_the_way_is_in_force_when_the_program_begins(
    program: Program, kind: str, days: list, why: str | None
) -> None:
    part = _usd("part", "12", kind=kind)
    part["versions"] = [
        {"effective_from": start, "formula": "12"}
        | ({"effective_to": end} if end else {})
        for start, end in days
    ]
    program.file("root", _reader(), part)
    program.map()
    # Whether an older amount may go on is another question.
    reasons = [why for why in program.reasons() if not why.startswith("amount ")]
    if why is None:
        assert reasons == []
        return
    [reason] = reasons
    assert reason == (
        f"rule part: {MANUAL}/root#part {why}, and the program begins on 2026-01-01"
    )


def test_a_formula_that_cannot_be_read_is_refused(program: Program) -> None:
    program.file("root", _usd("out", "asked + ("))
    program.map()
    assert any("has a formula that cannot be read" in r for r in program.reasons())


def test_the_period_of_a_program_is_a_date() -> None:
    for period, day in (
        ("2026", "2026-01-01"),
        ("2026-04", "2026-04-01"),
        ("2026-04-15", "2026-04-15"),
    ):
        assert pa._program_day(period) == day
    with pytest.raises(pa.AssembleError, match="is no year, month or day"):
        pa._program_day("spring")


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
