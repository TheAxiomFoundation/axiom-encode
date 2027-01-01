"""Which pages a program loads, and what it says about the ones that it leaves out."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_build
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_stand_in import MEANS, without_the_tools  # noqa: F401
from tests.test_program_assemble import _module, _rule
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import (
    MANUAL,
    PROGRAM_FILE,
    Program,
    _since,
    _usd,
)
from tests.test_program_forms import GIVES, LAW, _omitted, _says, _sets, _state, _too
from tests.test_program_years import FIRST, SECOND, _declare

#: A rule of the country, and two pages of a State and of another one.
COUNTRY = "us:regulations/7-cfr/999"
NEIGHBOR = "us-yy:policies/agency/page"
#: A page in a folder of the State that no program loads from.
BESIDE = "us-xx:manual/agency/page"


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Program:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Program(tmp_path)
    made.map()
    return made


def _put(program: Program, target: str, *rules: dict, imports=()) -> Path:
    """Write the file with this address, wherever it stands."""

    path = program.root / f"{target.replace(':', '/', 1)}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _module(target.replace(":", "/"), list(rules), imports=list(imports))
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    return path


def _page(target: str, place: str = LAW, amount: str = "5", record: str = "law#gives"):
    """The rules of a page that sets ``place`` to an amount of its own."""

    return _sets(f"{target}#amount", place, record=record), _usd("amount", amount)


#: What a refusal adds if the request has a reason and the program no page.
NO_REASON = ". A reason isn't enough while no other page is loaded for this rule"


def _left_out(place: str, page: str, note: str = "It is about another group.") -> dict:
    return {"slot": place, "unit": page, "note": note}


def _law(program: Program) -> None:
    law = _usd("allowance", "0"), _usd("out", "allowance + 1")
    program.file("law", GIVES, *law)


# --- pages that a program leaves out ---------------------------------------------


def test_another_page_for_a_loaded_one_is_named_by_the_request(
    program: Program,
) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.file("other", *_page(f"{MANUAL}/other", amount="6"), imports=("law",))
    assert program.reasons() == [_too(page="other")]

    entry = _left_out(LAW, f"{MANUAL}/other")
    program.map(roots=("law", "page"), unfilled=[entry])
    assert program.check() == []
    report = program.assemble().report
    assert report["request"]["unfilled"] == [entry]
    said = f"request: unfilled {LAW}, {MANUAL}/other: It is about another group."
    assert said in pa._said(report)

    # One entry is for one page.
    program.file("third", *_page(f"{MANUAL}/third", amount="7"), imports=("law",))
    assert program.reasons() == [_too(page="third")]


def test_a_loaded_page_that_is_refused_is_a_loaded_page(program: Program) -> None:
    _state(program, *_page(f"{MANUAL}/page", amount="6"))
    amount = _usd("amount", "5", entity="Person")
    program.file("page", _sets(f"{MANUAL}/page#amount"), amount, imports=("law",))
    program.file("other", *_page(f"{MANUAL}/other"), imports=("law",))
    refused, other = (one for one in program.reasons() if one.startswith("set "))
    assert refused.endswith("which is another kind of value")
    assert other == _too(page="other")


def test_no_reason_leaves_a_rule_without_a_page(program: Program) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.map(roots=("law",), unfilled=[_left_out(LAW, f"{MANUAL}/page")])
    assert program.reasons() == [_omitted() + NO_REASON]
    # Nor does one for each of two pages.
    program.file("other", *_page(f"{MANUAL}/other"), imports=("law",))
    entries = [_left_out(LAW, f"{MANUAL}/{name}") for name in ("page", "other")]
    program.map(roots=("law",), unfilled=entries)
    [refused] = program.reasons()
    assert "the program loads none of them: load one, and" in refused
    assert refused.endswith(NO_REASON)
    program.map(roots=("law",), unfilled=entries[:1])
    assert program.reasons()[0].endswith(NO_REASON)
    # A reason about another rule is none about this one.
    program.map(roots=("law",), unfilled=[{"slot": "more", "unit": f"{MANUAL}/page"}])
    assert not program.reasons()[0].endswith(NO_REASON)


def test_an_entry_is_not_about_a_loaded_page(program: Program) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.file("other", *_page(f"{MANUAL}/other"), imports=("law",))
    loaded = f"set {LAW}: unfilled names {MANUAL}/page for it, and the program loads "
    loaded += "that page"
    entry = _left_out(LAW, f"{MANUAL}/page")
    program.map(roots=("law", "page"), unfilled=[entry])
    assert program.reasons() == [loaded, _too(page="other")]
    # Two loaded pages stay two, whatever the request says.
    program.map(roots=("law", "page", "other"), unfilled=[entry])
    both = f"{MANUAL}/other#says and {MANUAL}/page#says set it, and only one can: load "
    refused = [one for one in program.reasons() if one.startswith("set ")]
    assert loaded in refused and len(refused) == 2
    assert any(both in one and "no request can do it" in one for one in refused)


def test_a_page_has_one_record_for_a_rule(program: Program) -> None:
    again = _sets(f"{MANUAL}/page#amount", name="says_again")
    _state(program, *_page(f"{MANUAL}/page"), again)
    page = f"{MANUAL}/page"
    assert program.reasons() == [
        f"set {LAW}: {page}#says and {page}#says_again set it, and only one can: have "
        "that page encoded again with one record for this rule"
    ]


@pytest.mark.parametrize(
    ("place", "page", "days"),
    [
        (LAW, "nowhere", ("2026-01-01", None)),
        (LAW, "other.yaml", ("2026-01-01", None)),
        (f"{MANUAL}/law#out", "other", ("2026-01-01", None)),
        (LAW, "other", ("2025-01-01", "2025-12-31")),
        (LAW, "other", ("2027-01-01", None)),
    ],
)
def test_an_entry_is_about_a_page_that_sets_the_rule_and_is_left_out(
    program: Program, place: str, page: str, days: tuple[str, str | None]
) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    said, amount = _page(f"{MANUAL}/other", amount="6")
    program.file("other", said, _since(amount, *days), imports=("law",))
    entry = _left_out(place, f"{MANUAL}/{page}")
    program.map(roots=("law", "page"), unfilled=[entry])
    why = f"set {place}: unfilled names {MANUAL}/{page} for it, and that is no page of "
    why += "us-xx or us that sets this rule on a day on which an output depends on it, "
    why += "and that the program leaves out"
    assert why in program.reasons()


@pytest.mark.parametrize("change", [{"note": None}, {"replaces": ["more"]}])
def test_an_entry_for_a_page_needs_a_reason_and_nothing_else(
    program: Program, change: dict
) -> None:
    entry = {**_left_out(LAW, f"{MANUAL}/page"), **change}
    entry = {key: value for key, value in entry.items() if value is not None}
    program.map(unfilled=[entry])
    with pytest.raises(pa.AssembleError, match=r"unfilled\[0\] names a page that"):
        pa.load_slot_map(program.slots)


def test_every_file_of_the_state_and_of_its_country_is_asked(program: Program) -> None:
    _law(program)
    program.map(roots=("law",), pool=[f"{MANUAL}/law"])
    assert program.reasons() == []
    for target in ("us-xx:statutes/1/2", "us:policies/agency/page", BESIDE):
        path = _put(program, target, *_page(target))
        why = f"set {LAW}: {target} sets it, and the program doesn't load that page: "
        assert [one.startswith(f"{why}load it") for one in program.reasons()] == [True]
        path.unlink()
    # A program loads no page of another State, so that one doesn't count.
    _put(program, NEIGHBOR, *_page(NEIGHBOR))
    assert program.reasons() == []
    program.map(roots=("law",), pool=[f"{MANUAL}/law", NEIGHBOR])
    assert program.reasons() == []


def test_a_page_in_a_folder_without_programs_is_named_so(program: Program) -> None:
    _law(program)
    _put(program, BESIDE, *_page(BESIDE))
    program.map(roots=("law",))
    [refused] = program.reasons()
    assert refused.endswith(
        "load it. A program loads files of the folders legislation, policies, "
        f"regulations, statutes only, and so not {BESIDE}"
    )


@pytest.mark.parametrize(
    "rules",
    [
        [_sets(f"{MANUAL}/other#amount")],  # The amount stands in another file,
        [_sets(f"{MANUAL}/page#amount")],  # or nowhere,
        [_sets(f"{MANUAL}/page#amount"), _usd("amount", "5") | {"versions": []}],
    ],
)
def test_a_page_counts_by_its_record_whatever_its_amount(
    program: Program, rules: list[dict]
) -> None:
    _law(program)
    program.file("other", _usd("amount", "5"))
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law",))
    assert program.reasons() == [_omitted()]


@pytest.mark.parametrize(
    "versions",
    [
        [("2025-01-01", "2025-12-31")],
        # For the time after an amount that has ended, no older one comes back.
        [("2020-01-01", None), ("2024-01-01", "2025-12-31")],
    ],
)
def test_a_page_whose_amount_has_ended_is_no_reason(
    program: Program, versions: list[tuple[str, str | None]]
) -> None:
    _law(program)
    said, amount = _page(f"{MANUAL}/page")
    amount["versions"] = [
        _since(_usd("amount", "5"), *days)["versions"][0] for days in versions
    ]
    # Another rule of the page is in force.
    program.file("page", said, amount, _usd("more", "5"), imports=("law",))
    program.map(roots=("law",))
    assert program.reasons() == []


def test_a_page_counts_without_a_signature_too(program: Program) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.map(roots=("law",))
    for unsigned in ((), ("page",)):
        refused = program.check(unsigned=unsigned)
        assert any(_omitted() in one for one in refused)


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("rules: [sets\n", "not YAML"),
        ('note: "\\x73ets"\nrules: [\n', "not YAML"),
        ("note: !other sets\n", "the tag !other in line 1"),
        ("rules: 5\nnote: sets\n", "rules must be a list"),
        (b"note: \xff\n", "invalid start byte"),
        ('note: "se\\\n  ts"\nrules: [\n', "not YAML"),
    ],
)
def test_a_file_that_cannot_be_read_is_named(
    program: Program, text: str | bytes, why: str
) -> None:
    _law(program)
    program.map(roots=("law",), pool=[f"{MANUAL}/law"])
    path = _put(program, "us:statutes/9")
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    [refused] = program.reasons()
    said = "set us:statutes/9: it can't be read, so it may set a rule that the program "
    assert refused.startswith(f"{said}reads: ") and why in refused
    assert str(program.root) not in refused
    # Another State's file says nothing about this program.
    path.rename(_put(program, "us-yy:statutes/9"))
    assert program.reasons() == []


def test_a_word_with_an_escaped_letter_is_the_same_word(program: Program) -> None:
    _law(program)
    path = program.file("page", *_page(f"{MANUAL}/page"), imports=("law",))
    path.write_text(path.read_text().replace("type: sets", r'type: "\x73ets"'))
    assert "sets" not in path.read_text().replace("says", "")
    program.map(roots=("law",), pool=[f"{MANUAL}/law"])
    assert program.reasons() == [_omitted()]


# --- a rule of several years -----------------------------------------------------

PART = f"{MANUAL}/table-one#part"


def _years(program: Program, *records: dict, second: tuple[dict, ...] | None = None):
    """Two declared years of a table. ``second`` are the records of the later one."""

    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    later = records if second is None else second
    program.file("table-one", *records, _since(_usd("part", "12"), *FIRST))
    program.file("table-two", *later, _since(_usd("part", "13"), *SECOND))
    program.file("root", _usd("out", "part + 1"), imports=("table-one",))


@pytest.mark.parametrize("year", ["one", "two"])
def test_a_page_about_either_year_of_a_rule_counts(program: Program, year: str) -> None:
    gives = _says("delegates", PART) | {"name": "gives"}
    _years(program, gives)
    place = f"{MANUAL}/table-{year}#part"
    rules = _page(f"{MANUAL}/page", place, record="table-one#gives")
    program.file("page", *rules, imports=("root",))
    assert program.reasons() == [_omitted(PART)]

    # Loaded, it's the join that refuses it.
    program.map(roots=("root", "page"))
    assert "the declared years are not one rule" in program.reasons()[0]

    # A program of the second year alone has the rule under that year's address.
    program.file("root", _usd("out", "part + 1"), imports=("table-two",))
    days = {"period": "2026-10", "until": "2027-09-30"}
    days["program_file"] = PROGRAM_FILE.replace("2026", "2027")
    program.map(**days)
    assert program.reasons() == [_omitted(f"{MANUAL}/table-two#part")]
    # Another module of the same year isn't this rule, whatever its names are.
    _declare(program.root, (FIRST, ["table-one"]), (SECOND, ["table-two", "more-two"]))
    program.file("more-two", _since(_usd("part", "14"), *SECOND))
    rules = _page(f"{MANUAL}/page", f"{MANUAL}/more-two#part")
    program.file("page", *rules, imports=("root",))
    assert program.reasons() == []


@pytest.mark.parametrize(
    "second",
    [[], [_says("delegates", f"{MANUAL}/root#out") | {"name": "gives_out"}]],
)
def test_each_year_of_the_program_has_the_record(
    program: Program, second: list[dict]
) -> None:
    _law(program)
    _years(program, GIVES, second=tuple(second))
    law = _usd("allowance", "0"), _usd("out", "allowance + part")
    program.file("law", *law, imports=("table-one",))
    rules = _page(f"{MANUAL}/page", record="table-one#gives")
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law", "page"))
    why = (
        f"set {LAW}: {MANUAL}/page#says sets it and rests on {MANUAL}/table-one#gives, "
    )
    why += f"and the law's files for {' to '.join(SECOND)} have no delegates record"
    assert [why in one for one in program.reasons()].count(True) == 1

    # A program of the first year's days asks that year only.
    program.map(roots=("law", "page"), until=FIRST[1])
    assert not any(why in one for one in program.reasons())
    _years(program, GIVES)
    program.map(roots=("law", "page"))
    assert program.reasons() == []


@pytest.mark.parametrize("without", ["one", "two"])
@pytest.mark.parametrize("about_another", [False, True])
def test_each_year_of_a_page_sets_the_rule_itself(
    program: Program, without: str, about_another: bool
) -> None:
    days = {"one": FIRST, "two": SECOND}
    years = [(days[n], [f"table-{n}", f"page-{n}"]) for n in days]

    def write(*names: str) -> None:
        for n, span in days.items():
            sets, _ = _page(f"{MANUAL}/page-{n}", record="table-one#gives")
            amount = _since(_usd("amount", "5"), *span)
            other = _sets(f"{MANUAL}/page-{n}#amount", f"{MANUAL}/law#more")
            rules = (
                (sets, amount) if n in names else ((other,) * about_another + (amount,))
            )
            program.file(f"page-{n}", *rules, imports=("law",))

    _years(program, GIVES)
    _declare(program.root, *years)
    law = _usd("allowance", "0"), _usd("out", "allowance + part")
    program.file("law", *law, imports=("table-one",))
    write(*days)
    program.map(roots=("law", "page-one"))
    assert program.reasons() == []

    [other] = days.keys() - {without}
    write(other)
    why = f"and the page's files for {' to '.join(days[without])} have no sets record"
    program.map(roots=("law", "page-one"))
    assert any(why in one for one in program.reasons())
    # It counts on that year's days only.
    if without == "one":
        later = {"period": "2026-10", "until": "2027-09-30"}
    else:
        later = {"until": FIRST[1]}
    program.map(roots=("law", "page-one"), **later)
    assert not any(why in one for one in program.reasons())


def test_a_record_of_this_name_about_another_rule_is_none(program: Program) -> None:
    other = _says("delegates", f"{MANUAL}/law#out") | {"name": "gives"}
    _years(program, other, second=(GIVES,))
    law = _usd("allowance", "0"), _usd("out", "allowance + 1")
    program.file("law", *law, imports=("table-two",))
    rules = _page(f"{MANUAL}/page", record="table-two#gives")
    program.file("page", *rules, imports=("law",))
    program.map(roots=("law", "page"))
    [refused] = program.reasons()
    assert f"the law's files for {' to '.join(FIRST)} have no delegates" in refused
    # That year is over when this program begins.
    program.map(roots=("law", "page"), period="2026-10", until="2027-09-30")
    assert program.reasons() == []


# --- whose files -----------------------------------------------------------------


def test_a_program_loads_files_of_its_state_and_country_only(program: Program) -> None:
    _law(program)
    _put(program, NEIGHBOR, *_page(NEIGHBOR), imports=(f"{MANUAL}/law",))
    refused = (
        f"scope {NEIGHBOR}: is a file of us-yy, and a program of us-xx loads only "
    )
    refused += "files of us-xx and us"
    # As a root, and through the import of a file of the State.
    pool = ["us-xx:policies/agency", "us-yy:policies/agency"]
    program.map(roots=("law",), pool=pool)
    slots = yaml.safe_load(program.slots.read_text())
    program.slots.write_text(
        yaml.safe_dump(slots | {"roots": [*slots["roots"], NEIGHBOR]})
    )
    assert program.reasons() == [refused]
    page = program.file("page", _usd("more", "5"))
    page.write_text(f"{page.read_text()}imports: ['{NEIGHBOR}']\n")
    program.map(roots=("law", "page"), pool=pool)
    assert program.reasons() == [refused]


def test_a_later_year_of_another_state_is_no_year_of_the_program(
    program: Program,
) -> None:
    _years(program)
    path = program.root / ".axiom/dated-rule-series.json"
    path.write_text(path.read_text().replace(f"{MANUAL}/table-two", NEIGHBOR))
    _put(program, NEIGHBOR, _since(_usd("part", "13"), *SECOND))
    refused = f"scope {NEIGHBOR}: is a file of us-yy, and a program of us-xx"
    assert any(one.startswith(refused) for one in program.reasons())


def test_the_folders_of_a_program() -> None:
    assert pa._own_folders("us-xx/relief") == ("us-xx", "us")
    assert pa._own_folders("us/relief") == ("us",)
    assert pa._own_folders("us-xx-city/relief") == ("us-xx-city", "us-xx", "us")


# --- the record that leaves a rule to a page -------------------------------------


def test_only_the_law_of_a_rule_leaves_it_to_a_page(program: Program) -> None:
    place = f"{COUNTRY}#allowance"
    gives = _says("delegates", place) | {"name": "gives"}
    law = _usd("allowance", "0"), _usd("out", "allowance + 1")
    _put(program, COUNTRY, *law)
    program.file("more", gives)
    said = _sets(f"{MANUAL}/page#amount", place, record="more#gives")
    page = program.file("page", said, _usd("amount", "5"), imports=("more",))
    pool = ["us-xx:policies/agency", COUNTRY]
    program.map(roots=("page", "more"), pool=pool)
    slots = yaml.safe_load(program.slots.read_text())
    slots["roots"].append(COUNTRY)
    program.slots.write_text(yaml.safe_dump(slots))
    start = (
        f"set {place}: {MANUAL}/page#says sets it, and rests on {MANUAL}/more#gives, "
    )
    start += "and only a file of us can leave this rule to a page"
    assert program.reasons() == [
        f"{start}. {COUNTRY} has no delegates record for {place}: have that file encoded "
        "with one first, and then the page so that its "
        "source_relation.basis.delegation is this record"
    ]
    _put(program, COUNTRY, gives, *law)
    assert program.reasons()[0] == (
        f"{start}: have the page encoded so that its source_relation.basis.delegation is "
        f"{COUNTRY}#gives, the delegates record of the law for {place}"
    )
    program.file("more", _usd("more", "1"))
    page.write_text(
        page.read_text().replace(f"{MANUAL}/more#gives", f"{COUNTRY}#gives")
    )
    assert program.reasons() == []


def test_a_law_without_a_record_has_to_be_encoded_with_one_first(
    program: Program,
) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    about = _says("delegates", f"{MANUAL}/law#out") | {"name": "gives"}
    law = _usd("allowance", "0"), _usd("out", "allowance + 1")
    program.file("law", about, *law)
    [refused] = program.reasons()
    assert f"which is about {MANUAL}/law#out. {MANUAL}/law has no delegates" in refused
    assert "have that file encoded with one first" in refused
    # A record of the page's own is no better.
    rules = _page(f"{MANUAL}/page", record="page#own")
    own = _says("delegates", LAW) | {"name": "own"}
    program.file("page", own, *rules, imports=("law",))
    [refused] = program.reasons()
    assert f"stands on that page itself. {MANUAL}/law has no delegates" in refused


@pytest.mark.parametrize("key", ["target", "value"])
@pytest.mark.parametrize("empty", [True, False])
def test_a_set_without_its_rule_or_amount_is_named_so(
    program: Program, key: str, empty: bool
) -> None:
    said, amount = _page(f"{MANUAL}/page")
    said["source_relation"] |= {key: " "} if empty else {}
    if not empty:
        del said["source_relation"][key]
    _state(program, said, amount)
    form = (
        f"form {MANUAL}/page#says: a source_relation of the type sets without a {key}"
    )
    forms = [one for one in program.reasons() if one.startswith("form ")]
    assert len(forms) == 1 and forms[0].startswith(f"{form}: ")


def test_another_key_of_a_basis_is_refused(program: Program) -> None:
    said, amount = _page(f"{MANUAL}/page")
    said["source_relation"]["basis"]["until"] = "2026-06-30"
    _state(program, said, amount)
    form = f"form {MANUAL}/page#says: the key source_relation.basis.until: "
    assert [one.startswith(form) for one in program.reasons()] == [True]


def test_two_records_of_one_name_need_names_of_their_own(program: Program) -> None:
    other = f"{MANUAL}/law#other"
    gives = [GIVES, _says("delegates", other) | {"name": "gives_other"}]
    amounts = _usd("allowance", "0"), _usd("other", "0")
    program.file("law", *gives, *amounts, _usd("out", "allowance + other"))
    program.file("one", *_page(f"{MANUAL}/one"), imports=("law",))
    said = _sets(f"{MANUAL}/two#more", other, record="law#gives_other")
    program.file("two", said, _usd("more", "5"), imports=("law",))
    program.map(roots=("law", "one", "two"))
    [refused] = program.reasons()
    assert f"{MANUAL}/one, {MANUAL}/two. Each record needs a name of its own" in refused


# --- a rule that a page says again -----------------------------------------------


def _cap(name: str, *amounts: tuple[str, str]) -> dict:
    rule = _rule(name, None, "Money", "0", kind="parameter", unit="USD")
    rule["versions"] = [
        {"effective_from": start, "formula": amount} for start, amount in amounts
    ]
    return rule


def _again(program: Program, *amounts: tuple[str, str], target: str = "law#cap"):
    said = _says("restates", f"{MANUAL}/{target}", value=f"{MANUAL}/page#own")
    out = _usd("out", "own + 1")
    program.file("page", said, _cap("own", *amounts), out)
    program.file("law", _cap("cap", ("2020-01-01", "100"), ("2027-03-01", "300")))
    program.map(roots=("page", "law"))


@pytest.mark.parametrize(
    ("amounts", "day", "one"),
    [
        ([("2026-01-01", "120")], "2026-01-01", "120"),
        ([("2026-01-01", "100.0"), ("2026-07-01", "90")], "2026-07-01", "90"),
        ([("2026-01-01", "100.00")], None, None),
        ([("2026-01-01", "100"), ("2027-01-01", "120")], None, None),
        ([("2020-01-01", "80"), ("2025-06-01", "100")], None, None),
        ([("2026-01-01", "60 + 60")], None, None),
    ],
)
def test_two_numbers_that_differ_get_a_note(
    program: Program, amounts: list[tuple[str, str]], day: str | None, one: str | None
) -> None:
    _again(program, *amounts)
    assert program.reasons() == []
    note = (
        f"{MANUAL}/page#own is {one} on {day} and restates {MANUAL}/law#cap, which is "
    )
    notes = [f"{note}100"] if day else []
    report = program.assemble().report
    assert report["notes"] == notes
    assert pa._said(report) == [f"note: {note}" for note in notes]
    # Without the law's file, there is nothing to compare.
    program.map(roots=("page",))
    assert program.assemble().report["notes"] == []


def test_a_table_is_no_plain_number(program: Program) -> None:
    _again(program, ("2026-01-01", "120"))
    table = _cap("cap", ("2026-01-01", "100"))
    table["versions"][0] = {"effective_from": "2026-01-01", "values": {1: 5}}
    program.file("law", table | {"indexed_by": "size"})
    assert program.assemble().report["notes"] == []


@pytest.mark.parametrize("target", ["law#gone", "gone#cap", "../manual/law#cap"])
def test_a_rule_that_stands_nowhere_gets_a_note(program: Program, target: str) -> None:
    _again(program, ("2026-01-01", "120"), target=target)
    note = f"{MANUAL}/page#says restates {MANUAL}/{target}, which stands nowhere"
    assert program.reasons() == []
    assert program.assemble().report["notes"] == [note]


def test_a_restated_rule_may_stand_anywhere(program: Program) -> None:
    _again(program, ("2026-01-01", "120"))
    page = program.root / "us-xx/policies/agency/manual/page.yaml"
    text = page.read_text()
    for target in (BESIDE, NEIGHBOR):
        _put(program, target, _cap("cap", ("2026-01-01", "100")))
        page.write_text(text.replace(f"{MANUAL}/law#cap", f"{target}#cap"))
        assert program.assemble().report["notes"] == []


# --- the request -----------------------------------------------------------------


@pytest.mark.parametrize("key", ["pool", "report_unread"])
@pytest.mark.parametrize("place", ["us-xx:policies/agencies", BESIDE, "us-zz:policies"])
def test_each_entry_of_the_request_matches_a_file(
    program: Program, key: str, place: str
) -> None:
    program.file("root", _usd("out", "asked"))
    _put(program, BESIDE, _usd("more", "5"))
    places = ["us-xx:policies/agency", place] if key == "pool" else [place]
    program.map(**{key: places})
    assert program.reasons() == [
        f"request {place}: {key} names it, and no file that the assembler reads is there"
    ]


@pytest.mark.parametrize("key", ["pool", "report_unread"])
@pytest.mark.parametrize(
    "written", ["{}.yaml", "{}/", "{}#out", "us-xx:/policies/agency/manual/root"]
)
def test_an_entry_has_one_form(program: Program, key: str, written: str) -> None:
    program.file("root", _usd("out", "asked"))
    program.map(**{key: [written.format(f"{MANUAL}/root")]})
    with pytest.raises(pa.AssembleError, match=f"{key} has .*: write '{MANUAL}/root'"):
        pa.load_slot_map(program.slots)


def test_what_the_request_leaves_open_is_said(program: Program) -> None:
    program.file("root", _usd("out", "asked"))
    entry = {"slot": "asked", "unit": "us-xx:statutes/1", "note": "Not encoded yet."}
    program.map(unfilled=[entry], acknowledged_incomplete=["out"])
    report = program.assemble().report
    assert report["request"] == {
        "unfilled": [entry],
        "acknowledged_incomplete": ["out"],
    }
    assert pa._said(report) == [
        "request: unfilled asked, us-xx:statutes/1: Not encoded yet.",
        "request: acknowledged as incomplete: out",
    ]


def test_a_reason_is_said_on_one_line(program: Program) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.file("other", *_page(f"{MANUAL}/other"), imports=("law",))
    entry = _left_out(LAW, f"{MANUAL}/other", "First.\nSecond.\r\n  Third.")
    program.map(roots=("law", "page"), unfilled=[entry])
    [said] = (one for one in pa._said(program.assemble().report) if "unfilled" in one)
    assert said == f"request: unfilled {LAW}, {MANUAL}/other: First. Second. Third."


def test_no_key_of_the_request_stands_twice(program: Program) -> None:
    text = program.slots.read_text()
    program.slots.write_text(f"{text}period: 2026-02\n")
    with pytest.raises(pa.AssembleError, match="a key that is there twice"):
        pa.load_slot_map(program.slots)


def test_an_unread_file_keeps_its_note_about_a_fact(program: Program) -> None:
    program.file("root", _usd("out", "asked"))
    program.file("beside", _usd("asked", "9"))
    note = "asked is asked as a fact, and outside the slot map's pool "
    note += f"{MANUAL}/beside works it out"
    for more in ({}, {"report_unread": [f"{MANUAL}/beside"]}):
        program.map(pool=[f"{MANUAL}/root"], **more)
        assert program.assemble().report["notes"] == [note]


# --- a file that changes while the program is built ------------------------------


@pytest.mark.parametrize("name", ["law", "page"])
@pytest.mark.parametrize("gone", [False, True])
def test_a_file_that_changes_during_the_build_is_refused(
    program: Program, monkeypatch, name: str, gone: bool
) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    program.file("aside", _usd("more", "5"))
    made = program_build.compile_program

    def changes(name: str):
        path = program.root / f"us-xx/policies/agency/manual/{name}.yaml"

        def build(*means):
            built = made(*means)
            path.unlink() if gone else path.write_text(f"{path.read_text()}# x\n")
            return built

        monkeypatch.setattr(program_build, "compile_program", build)

    assert program.check() == []
    changes("aside")  # The program doesn't load this one.
    assert program.reasons() == []
    changes(name)
    why = (
        f"scope {MANUAL}/{name}: its file has changed since the assembler read it: run "
    )
    assert program.reasons() == [f"{why}it again"]


def test_the_check_says_it_too(program: Program, monkeypatch) -> None:
    _state(program, *_page(f"{MANUAL}/page"))
    path = program.root / "us-xx/policies/agency/manual/page.yaml"
    assert program.check() == []
    made, text = program_build.compile_program, path.read_text()

    def build(*means):
        built = made(*means)
        path.write_text(text.replace("formula: '5'", "formula: '6'"))
        return built

    monkeypatch.setattr(program_build, "compile_program", build)
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    failures, _ = pa.check_one(program.root, program.slots, verifier, MEANS)
    assert any("its file has changed since" in failure for failure in failures)
