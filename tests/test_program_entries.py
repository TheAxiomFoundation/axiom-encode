"""Which older numbers go on, because two readers say so.

Made-up rules, laws and models' answers. Each test takes one way in which a number that
is no longer this year's could go on, or one in which a good entry would be lost. The
compiled programs are written down by hand, as in ``test_program_amounts``.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_entries as entries
from axiom_encode.corpus_materialize import remote_fetch_is_disabled
from axiom_encode.corpus_resolver import CorpusSourceNotFoundError
from axiom_encode.program_amounts import numbers_reached
from axiom_encode.program_compiled import Number
from axiom_encode.program_stops import AN_ANSWER, Answer, People, program_entries
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_corpus_resolver import _release, _scope, _write_rows, _write_selector
from tests.test_program_amounts import (
    PAGES,
    SLOTS,
    YEAR,
    _all,
    _asked,
    _derived,
    _file,
    _if,
    _is,
    _is_it,
    _made,
    _parameter,
    _program,
    _row,
    _rule,
    _two,
)
from tests.test_program_assemble_joins import MANUAL
from tests.test_program_years import FIRST, SECOND, _declare

LIMIT = "(a) A child is a person who has not attained the age of 19."
RISES = "(c) The amount rises with a cost-of-living adjustment."
PLAIN = f"{LIMIT}\n(b) A person is anybody.\n"
ROOT = "us/statute/26/9"
LIMITS = "/page#limit"
ONE, OTHER = "claude-opus-5-6", "gpt-6.3-astra"
QUESTION = entries.QUESTIONS[0]
SAID = (
    "Subsection (a) prints 19, in years.",
    "It prints the number itself.",
    "No yearly paper states this limit.",
    "The law names no last day.",
)
ANSWERS = dict(zip(entries.QUESTIONS, SAID, strict=True))
#: An answer that would add a line to what the person reads.
FALSE = f"{SAID[0]}\n  both say: until 2099-09-30"


class Laws(dict):
    """Stored texts by citation path."""

    def __call__(self, path: str) -> str:
        if path not in self:
            raise CorpusSourceNotFoundError(f"no text for {path}")
        return self[path]


#: The rules of a made-up file.
RULES = (_made("limit", 19, "1990-01-01"), _made("half", "limit / 2"))


class Case:
    """A program whose answer reads one age limit, and what two readers do with it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.root = folder / "rulespec-us"
        self.laws = Laws({ROOT: PLAIN})
        self.options: list = ["--root", self.root, "--corpus", folder]
        self.options += ["--composer", "/bin/sh", "--engine", "/bin/sh"]
        self.file, self.name = folder / "program.yaml", "us-xx/relief"
        self.outputs = ["out"]
        self.limit = _parameter("limit", (19, "1990-01-01"))
        self.out = _derived("out", (_all("max", _row("limit"), _asked("a")), YEAR[0]))
        self.more: list[dict] = []
        self.relations: list[dict] = []
        self.units: list[dict] = []
        self.page("page", ROOT)

    @property
    def list(self) -> Path:
        return self.root.joinpath(*entries.ENTRIES_FILE)

    def page(self, name: str, *laws: str, rules=RULES, **module) -> None:
        """A rule file with an amount and a formula. Its head names the stored law."""

        head = {"corpus_citation_path": laws[0]} if laws else {}
        folder = MANUAL if name.startswith("table-") else PAGES
        path = self.root / folder.replace(":", "/") / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        module = {"source_verification": head} | module
        path.write_text(yaml.safe_dump({"module": module, "rules": list(rules)}))

    def compiled(self, *_) -> entries.Program:
        rules = [self.out, self.limit, *self.more]
        return _program(*rules, relations=self.relations, units=self.units)

    def run(self, command: str, days=YEAR, *options) -> int:
        """One of the commands, for a program from ``days[0]`` to ``days[1]``."""

        spec = {"program": self.name, "period": days[0], "outputs": self.outputs}
        if self.laws is not None:
            self.file.write_text(yaml.safe_dump(spec))
        options = [*self.options, "--program", self.file, days[1], *options]
        return entries.run_entries([command, *map(str, options)], self.laws)

    def given(self, days=YEAR) -> tuple[int, list[dict]]:
        folder = self.folder / f"proposal-{len(list(self.folder.iterdir()))}"
        code = self.run("propose", days, "--out", folder)
        self.proposal = folder / "proposal.jsonl"
        return code, _read(self.proposal)

    def propose(self, days=YEAR) -> list[dict]:
        code, lines = self.given(days)
        assert code == 0
        return lines

    def readings(self, *changes: dict, models=(ONE, OTHER)) -> list[Path]:
        """Two filled copies of the proposal; ``changes`` is for the second reader."""

        paths = []
        for place, model in enumerate(models):
            lines = _read(self.proposal)
            for line in lines:
                line["reading"] = "fixed"
                read = {"model": model, "read_at": "2027-01-04", "words": LIMIT}
                line["reader"] = {**read, "adjusts": "none", "answers": ANSWERS}
                for change in changes if place else ():
                    _merge(line, change)
            path = self.folder / f"reading-{place}.jsonl"
            _write(path, lines)
            paths.append(path)
        return paths

    def agree(self, change: dict) -> list[Path]:
        """Two filled copies, both with ``change``."""

        paths = self.readings()
        for path in paths:
            lines = _read(path)
            for line in lines:
                _merge(line, change)
            _write(path, lines)
        return paths

    def join(self, paths: list[Path], days=YEAR) -> int:
        self.joined = self.folder / "joined.jsonl"
        self.joined.unlink(missing_ok=True)
        return self.run("join", days, "--readings", *paths, "--out", self.joined)

    def keep(self, lines: list[dict]) -> None:
        """Put these lines into the list."""

        self.list.parent.mkdir(parents=True, exist_ok=True)
        _write(self.list, lines)

    def enter(self, days=YEAR, change: dict | None = None) -> dict:
        """Propose, read, join and list the entry, both readers with ``change``."""

        self.propose(days)
        assert self.join(self.agree(change or {}), days) == 0
        [entry] = _read(self.joined)
        self.keep([entry])
        return entry

    def check(self, days=YEAR) -> int:
        return self.run("check", days)

    def open(self, days=YEAR, output="out") -> dict[str, str]:
        """The older numbers without an entry that holds, and why."""

        program = self.compiled()
        found = numbers_reached(program, [output], *days)
        listed = entries.load_entries(self.root)
        asked = entries.Asked(program, *days)
        sources = entries.Sources(self.root, self.laws)
        missing = entries.without_an_entry(asked, found, listed, sources)
        return {one.item[1]: why for one, why in missing}


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write(path: Path, lines: list[dict]) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _merge(line: dict, change: dict) -> dict:
    for key, value in change.items():
        if isinstance(value, dict) and isinstance(line.get(key), dict):
            line[key] |= value
        elif value is None:
            del line[key]
        else:
            line[key] = value
    return line


@pytest.fixture
def case(tmp_path: Path, monkeypatch) -> Case:
    made = Case(tmp_path)
    monkeypatch.setattr(entries, "compile_program", made.compiled)
    return made


# --- from the proposal to an amount that goes on -----------------------------------


def test_two_readers_agree_and_the_amount_goes_on(case: Case, capsys) -> None:
    assert case.open() == {"limit": "no entry"}
    assert case.propose()[0]["about"]["unit"] == "no unit"
    case.limit["unit"] = "age"
    assert case.propose()[0]["about"]["unit"] == "age"
    case.units = [{"kind": "custom", "name": "age", "label": "years"}]
    [line] = case.propose()
    assert line["about"]["numbers"] == ["19 (the whole value)"]
    assert line["reader"]["answers"] == dict.fromkeys(entries.QUESTIONS, "")
    read = case.proposal.with_name(line["about"]["text"])
    assert read.read_text() == PLAIN
    # Whoever approves the entry sees the number and what both readers say.
    case.laws[ROOT] = PLAIN + RISES
    case.propose()
    paths = case.agree({"reader": {"adjusts": RISES}})
    [other] = _read(paths[1])
    _write(paths[1], [_merge(other, {"reader": {"read_at": "2027-01-05"}})])
    capsys.readouterr()
    assert case.join(paths) == 0
    said = capsys.readouterr().out
    for part in (
        f"'{PAGES}/page#limit', since 1990-01-01",
        *("for programs from 2027-01-01 to 2027-12-31", "both say: fixed"),
        "numbers: ['19 (the whole value)'], unit: 'age (years)'",
        *(f"model: '{ONE}'", f"model: '{OTHER}'"),
        *("read_at: '2027-01-04'", "read_at: '2027-01-05'"),
    ):
        assert said.count(part) == 1, part
    asked = [f"{question} {answer!r}" for question, answer in ANSWERS.items()]
    for part in (f"words: '{LIMIT}'", f"adjusts: '{RISES}'", *asked):
        assert said.count(part) == 2, part
    [entry] = _read(case.joined)
    bound = ["asked_from", "asked_until", "rule", "sha256"]
    assert list(entry) == [*bound, "reading", "last_day", "readers"]
    case.keep([entry])
    assert (case.open(), case.check(), case.propose()) == ({}, 0, [])


def test_a_later_year_is_asked_for_again(case: Case, capsys) -> None:
    entry = case.enter()
    later = ("2028-01-01", "2028-12-31")
    assert case.open(later) == {"limit": "no entry"}
    # A reading can't be carried over to the next year, or to other days.
    for change in (
        {"asked_until": later[1]},
        {"asked_until": later[1], "asked_from": later[0]},
        {"asked_from": "2027"},
    ):
        case.keep([entry, entry | change])
        assert (case.open(), case.open(later)) == ({}, {"limit": "no entry"})
        both = ["--program", case.folder / "next.yaml", later[1]]
        spec = {"program": "us-xx/relief", "period": later[0], "outputs": ["out"]}
        both[1].write_text(yaml.safe_dump(spec))
        assert case.run("check", YEAR, *both) == 1
        assert "void, line 2: " in capsys.readouterr().err
    case.keep([entry])
    again = case.propose(later)
    assert case.join(case.readings(), later) == 0
    case.keep([entry, *_read(case.joined)])
    assert (case.open(), case.open(later), len(again)) == ({}, {}, 1)
    assert case.run("check", YEAR, *both) == 0


def test_a_checkout_without_the_list_has_no_entries(case: Case) -> None:
    assert entries.load_entries(case.root) == {}
    assert case.check() == 0


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"reading": "until", "last_day": "2028-12-31"}, "the readers differ"),
        ({"reading": "code"}, "the readers differ"),
        ({"reading": ""}, "the readers differ"),
        ({"last_day": "2028-12-31"}, "the readers differ"),
        ({"reader": {"adjusts": LIMIT}}, "only one reader found lines that adjust"),
        ({"reader": {"model": "claude-sonnet-5"}}, "models of one company, anthropic"),
        ({"reader": {"model": "somebody"}}, "whose model is 'somebody'"),
        ({"reader": {"model": 5}}, "a reader says texts only"),
        ({"reader": {"read_at": "yesterday"}}, "read_at is no day"),
        ({"reader": {"read_at": "2027-02-30"}}, "read_at is no day"),
        ({"reader": {"words": " "}}, "words and adjusts are needed"),
        ({"reader": {"adjusts": ""}}, "words and adjusts are needed"),
        ({"reader": {"words": "none"}}, f"the words of {OTHER} are no whole lines"),
        ({"reader": {"model": f"{OTHER}\n"}}, "has a sign that isn't printed"),
        ({"reader": {"model": f"{OTHER}\u202e"}}, "has a sign that isn't printed"),
        ({"reader": {"answers": ANSWERS | {QUESTION: FALSE}}}, "on one line"),
        (
            {"reader": {"answers": ANSWERS | {QUESTION: f"{SAID[0]}\u2028"}}},
            "on one line",
        ),
        ({"reader": {"answers": list(SAID)}}, "has to answer each question"),
        ({"reader": {"answers": {QUESTION: SAID[0]}}}, "has to answer each question"),
        ({"reader": {"answers": ANSWERS | {"Why?": "It says so."}}}, "word for word"),
        ({"reader": {"answers": ANSWERS | {QUESTION: 19}}}, "sentence of its own"),
        (
            {"reader": {"answers": ANSWERS | {QUESTION: "In (a)."}}},
            "sentence of its own",
        ),
        ({"reader": {"answers": ANSWERS | {QUESTION: SAID[1]}}}, "sentence of its own"),
        ({"reader": {"why": "It says so."}}, "a reader has exactly"),
        ({"reader": "me"}, "a reader has exactly"),
        ({"rule": f"{PAGES}/page#out"}, "a reader has left it out"),
        ({"sha256": "0" * 64}, "a reader has left it out"),
        ({"asked_until": "2028-12-31"}, "isn't what the program and the law say now"),
        ({"program": "us-xx/other"}, "isn't what the program and the law say now"),
        ({"about": {"numbers": ["20"]}}, "isn't what the program and the law say now"),
        ({"about": None}, "isn't what the program and the law say now"),
        ({"note": "x"}, "isn't what the program and the law say now"),
    ],
)
def test_no_entry_without_two_equal_readings(case: Case, capsys, change, why) -> None:
    case.propose()
    assert case.join(case.readings(change)) == 1
    assert _read(case.joined) == []
    assert why in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"asked_until": "2028-12-31"},
        {"about": {"numbers": ["73 (the whole value)"]}},
        {"about": {"unit": "months"}},
        {"about": {"began_on": True}},
        {"about": []},
    ],
)
def test_two_copies_with_the_same_change_make_no_entry(case, capsys, change) -> None:
    case.propose()
    assert case.join(case.agree(change)) == 1
    said = capsys.readouterr().out
    assert "isn't what the program and the law say now" in said and "73" not in said


def test_a_copy_with_true_for_1_is_another_one(case: Case, capsys) -> None:
    case.limit = _derived("limit", (_two("mul", _is(1), _asked("a")), "1990-01-01"))
    case.out = _derived("out", (_rule("limit"), YEAR[0]))
    [line] = case.propose()
    version = line["about"]["version"]
    assert version["expr"]["left"]["value"]["value"] == 1
    version["expr"]["left"]["value"]["value"] = True
    assert case.join(case.readings({"about": {"version": version}})) == 1
    assert "isn't what the program and the law say now" in capsys.readouterr().out


def test_the_readers_words_belong_to_what_stands_there_now(case: Case, capsys) -> None:
    case.propose()
    paths = case.readings()
    case.laws[ROOT] = PLAIN + RISES
    assert case.join(paths) == 1
    case.laws[ROOT] = PLAIN
    case.limit = _parameter("limit", (20, "1990-01-01"))
    assert case.join(paths) == 1
    said = capsys.readouterr().out
    assert said.count("a reader has left it out") == 2
    assert said.count("nobody proposed it") == 4


def test_the_readers_are_asked_for_one_year(case: Case, capsys) -> None:
    for first, last in (
        *(("2027-01-01", "2028-01-01"), ("2027-10-01", "2028-10-01")),
        *(("2027-10-01", "2027-09-30"), ("2027-01-01", "2027-02-29")),
    ):
        assert case.run("propose", (first, last), "--out", case.folder / "new") == 2
        assert f"{last} is no last day" in capsys.readouterr().err
    for first, why in (
        *(("2027-13", "begins on no day"), ("2027-02-30", "begins on no day")),
        ("winter", "is no year, month or day"),
    ):
        assert case.run("propose", (first, YEAR[1]), "--out", case.folder / "new") == 2
        assert why in capsys.readouterr().err
    case.name = ""
    assert case.run("propose", YEAR, "--out", case.folder / "new") == 2
    assert "names no program" in capsys.readouterr().err
    more = ["--program", case.file, YEAR[1], "--out", case.folder / "new"]
    assert case.run("propose", YEAR, *more) == 2
    assert "propose takes one program" in capsys.readouterr().err


def test_a_file_of_a_reader_has_one_json_object_a_line(case: Case, capsys) -> None:
    case.propose()
    paths = case.readings()
    good = paths[1].read_text()
    for text, why in (
        *((good * 2, "is there twice"), ("[1]\n", "it is no JSON object")),
        *(("[" * 200_000, "line 1: "), (good + "\n\n", "line 2: ")),
    ):
        paths[1].write_text(text)
        assert case.join(paths) == 2
        assert why in capsys.readouterr().err


def test_nothing_is_overwritten(case: Case, capsys) -> None:
    case.propose()
    mine = case.folder / "mine"
    mine.write_text("mine")
    for command, options in (
        ("join", ["--readings", *case.readings()]),
        ("propose", []),
    ):
        assert case.run(command, YEAR, *options, "--out", mine) == 2
        assert "is there already" in capsys.readouterr().err
    assert mine.read_text() == "mine"


# --- when an entry falls away ------------------------------------------------------


def _limit(*versions, **fields):
    def change(case: Case) -> None:
        case.limit = _parameter("limit", *versions, **{"unit": "age", **fields})

    return change


def _definition_of_the_unit(case: Case) -> None:
    case.units = [{"kind": "custom", "name": "age", "label": "months"}]


def _another_section_with_the_same_text(case: Case) -> None:
    case.laws["us/statute/26/10"] = PLAIN
    case.page("page", "us/statute/26/10")


def _text(case: Case) -> None:
    case.laws[ROOT] = PLAIN + "(d) More."


def _text_gone(case: Case) -> None:
    del case.laws[ROOT]


def _a_word_in_the_file(case: Case) -> None:
    file = case.root / "us-xx" / "policies" / "manual" / "page.yaml"
    file.write_text(f"{file.read_text()}# more\n")


def _file_gone(case: Case) -> None:
    (case.root / "us-xx" / "policies" / "manual" / "page.yaml").unlink()


def _address(case: Case) -> None:
    case.limit["id"] = f"{PAGES}/page-2#limit"
    case.page("page-2", ROOT)


@pytest.mark.parametrize(
    "change",
    [
        *(_limit((20, "1990-01-01")), _limit((19, "1991-01-01"))),
        *(_limit((19, "1990-01-01"), unit="EUR"), _definition_of_the_unit),
        # Another year of the same rule, or what the engine took from its file.
        _limit((19, "1990-01-01", "2039-12-31"), (18, "2040-01-01")),
        _limit((19, "1990-01-01"), source="page 7"),
        *(_another_section_with_the_same_text, _text, _text_gone),
        *(_a_word_in_the_file, _file_gone, _address),
    ],
)
def test_any_change_ends_the_entry(case: Case, capsys, change) -> None:
    case.limit["unit"] = "age"
    case.units = [{"kind": "custom", "name": "age", "label": "years"}]
    case.enter()
    assert (case.open(), case.check()) == ({}, 0)
    change(case)
    assert case.open() == {"limit": "no entry"}
    # The check fails until the entry is gone.
    assert case.check() == 1
    said = capsys.readouterr()
    assert said.out.endswith("entries 1\n") and said.err.count("void") == 1
    assert (
        f"void, line 1: '{PAGES}/page#limit' from 2027-01-01 to 2027-12-31: "
        "no named program needs it, as program, file and law are now"
    ) in said.err
    case.list.unlink()
    assert case.check() == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        *(("entity", "Person"), ("dtype", "integer"), ("source", "page 7")),
        *(("period", "Month"), ("rounding", "ceil"), ("unit", "EUR")),
    ],
)
def test_every_field_of_a_rule_belongs_to_the_version(case, field, value) -> None:
    kind = {"entity": "Household", "dtype": "decimal", "period": "Year"}
    kind |= {"rounding": "floor", "unit": "USD"}
    case.limit = _derived("limit", (_is(19), "1990-01-01"), **kind)
    case.out = _derived("out", (_all("max", _rule("limit"), _asked("a")), YEAR[0]))
    case.enter()
    assert (case.open(), case.check()) == ({}, 0)
    case.limit[field] = value
    assert (case.open(), case.check()) == ({"limit": "no entry"}, 1)


def test_another_formula_of_the_same_law_needs_another_reading(case: Case) -> None:
    case.out = _derived("out", (_two("mul", _asked("a"), _is(19)), "1990-01-01"))
    case.enter()
    assert case.open() == {}
    # An engine that writes the same rule in another way makes the entry void.
    case.out = _derived("out", (_two("mul", _is(19), _asked("a")), "1990-01-01"))
    assert case.open() == {"out": "no entry"}
    assert case.check() == 1


def test_the_hash_has_each_part_of_the_stored_law(case: Case) -> None:
    program = case.compiled()
    [one] = [one for one in numbers_reached(program, ["out"], *YEAR) if one.older]
    asked = entries.Asked(program, *YEAR)
    stored = entries.Sources(case.root, case.laws).stored(one)
    changes = {"file": b"x"}, {"section": "us/statute/26/10"}, {"text": f"{PLAIN} "}
    made = [stored, *(stored._replace(**change) for change in changes)]
    hashes = {entries.bound(asked, one, each)["sha256"] for each in made}
    assert len(hashes) == 4
    # And each part of the program that asks.
    for change in {"first": "2026-12-01"}, {"until": "2027-11-30"}:
        other = entries.bound(replace(asked, **change), one, stored)
        assert other["sha256"] not in hashes


def test_an_entry_serves_another_program_with_the_same_days(case: Case) -> None:
    case.enter()
    case.name = "us-yy/other"
    case.out = _derived("out", (_all("min", _row("limit"), _asked("b")), YEAR[0]))
    assert (case.open(), case.check(), case.propose()) == ({}, 0, [])


@pytest.mark.parametrize(
    "days",
    [("2027-02-01", YEAR[1]), (YEAR[0], "2027-11-30"), ("2026-10-01", "2027-09-30")],
)
def test_an_entry_serves_no_program_with_other_days(
    case: Case, days: tuple[str, str]
) -> None:
    # Also if they lie within the days of the entry.
    case.enter()
    assert case.open(days) == {"limit": "no entry"}
    assert case.check(days) == 1


def test_an_entry_stays_when_only_other_things_change(case: Case) -> None:
    case.enter()
    case.more = [_parameter("size", (3, "2027-02-01"))]
    case.out = _derived("out", (_all("min", _row("limit"), _row("size")), YEAR[0]))
    case.units = [{"kind": "custom", "name": "size", "label": "people"}]
    case.page("page-2", ROOT)
    assert (case.open(), case.check()) == ({}, 0)


def test_a_number_that_no_output_needs_keeps_no_entry(case: Case) -> None:
    entry = case.enter()
    # Of two versions with one first day the engine takes the later one.
    case.limit = _parameter("limit", (19, "1990-01-01"), (29, "1990-01-01"))
    assert case.check() == 1
    case.limit = _parameter("limit", (19, "1990-01-01"))
    case.out = _derived("out", (_asked("a"), YEAR[0]))
    assert case.check() == 1
    # A 0 that is no result needs none, and neither does a number of this year.
    for tree, begins in (
        (_all("max", _is(0), _asked("a")), "1990-01-01"),
        (_is(5), YEAR[0]),
    ):
        case.out = _derived("out", (tree, begins))
        program = case.compiled()
        [one] = numbers_reached(program, ["out"], *YEAR)
        asked = entries.Asked(program, *YEAR)
        stored = entries.Sources(case.root, case.laws).stored(one)
        case.keep([entry | entries.bound(asked, one, stored)])
        assert (case.open(), case.check()) == ({}, 1)


# --- the three readings ------------------------------------------------------------


UNTIL = {"reading": "until", "last_day": "2027-06-30"}


def test_an_amount_until_a_day(case: Case, capsys) -> None:
    # The rule itself ends that day, so nothing reads the number afterwards.
    whole, ends = case.limit, (19, "1990-01-01", UNTIL["last_day"])
    case.limit = _parameter("limit", ends, (20, "2027-07-01"))
    # Another rule changes in the meantime.
    case.more = [_parameter("size", (2, "1990-01-01"), (3, "2027-02-01"))]
    case.enter(change=UNTIL)
    assert (case.open(), case.check()) == ({}, 0)
    # Or the answer has another formula from then on.
    case.limit = whole
    case.list.unlink()
    case.out = _derived("out", (_row("limit"), YEAR[0]), (_asked("a"), "2027-07-01"))
    case.enter(change=UNTIL)
    assert (case.open(), case.check()) == ({}, 0)
    # One day more, and the entry isn't enough.
    case.out["versions"][1]["effective_from"] = "2027-07-02"
    why = "its entry ends on 2027-06-30, and it's read until 2027-07-01"
    assert case.open() == {"limit": why}
    assert case.check() == 1
    assert why in capsys.readouterr().err
    case.list.unlink()
    case.propose()
    assert case.join(case.agree(UNTIL)) == 1
    assert why in capsys.readouterr().out


def test_an_entry_has_to_hold_until_the_answered_year_ends(case: Case) -> None:
    case.out = _derived("out", (_row("limit"), YEAR[0]), (_asked("a"), "2027-07-01"))
    case.enter(change=UNTIL)
    # The assembler's yearly answer has only January 1, and its year goes on.
    case.out = _derived("out", (_row("limit"), YEAR[0]))
    answer = _derived("answer_out", (_rule("out"), YEAR[0], YEAR[0]), id=None)
    source = f"{AN_ANSWER}{PAGES}/page#out"
    case.more = [answer | {"source": source, "period": "Year"}]
    why = f"its entry ends on 2027-06-30, and it's read until {YEAR[1]}"
    assert case.open(output="answer_out") == {"limit": why}


def test_an_assembled_program_is_named_with_its_own_days(case: Case, capsys) -> None:
    answer = _derived("answer_out", (_rule("out"), YEAR[0], "2027-12-01"), id=None)
    case.more = [answer | {"source": f"{AN_ANSWER}{PAGES}/page#out", "period": "Month"}]
    case.outputs = ["answer_out"]
    assert len(case.propose()) == 1
    for days in ((YEAR[0], "2027-11-30"), ("2027-02-01", YEAR[1])):
        assert case.run("propose", days, "--out", case.folder / "none") == 2
        said = f"has answers for other days than {days[0]} to {days[1]}"
        assert said in capsys.readouterr().err


def test_an_entry_has_to_hold_for_each_named_program(
    case: Case, capsys, monkeypatch
) -> None:
    # Two files give their program one name.
    case.out = _derived("out", (_row("limit"), YEAR[0]), (_asked("a"), "2027-07-01"))
    case.enter(change=UNTIL)
    half = case.compiled()
    case.out = _derived("out", (_row("limit"), YEAR[0]))
    whole = case.compiled()
    for programs, code in (
        *(([half, half], 0), ([half, whole], 1)),
        *(([whole, half], 1), ([whole, whole], 1)),
    ):
        named = iter(programs)
        monkeypatch.setattr(entries, "compile_program", lambda *_, n=named: next(n))
        assert case.run("check", YEAR, "--program", case.file, YEAR[1]) == code
        said = capsys.readouterr()
        assert said.out.endswith("entries 1\n") and said.err.count("void") == code


def test_a_filter_is_read_at_any_time(case: Case) -> None:
    # The engine reads a filter at any time, whatever days its file states.
    case.laws[ROOT] = "(a) A person of 62 or more is one until the end of June 2027."
    people, seniors = f"{PAGES}/page#relation.people", f"{PAGES}/page#relation.seniors"
    over = _is_it(_asked("age"), "gte", _is(62))
    filters = {"source_relation": people, **SLOTS, "predicate": over}
    case.relations = [
        {"name": seniors, "arity": 2, "derivation": filters},
        {"name": people, "arity": 2},
    ]
    count = {"kind": "count_related", "relation": seniors, **SLOTS, "where": None}
    case.out = _derived("out", (count, YEAR[0]))
    [line] = case.propose()
    assert (line["rule"], line["about"]["began_on"]) == (seniors, None)
    words = {"reader": {"words": case.laws[ROOT]}}
    assert case.join(case.agree(UNTIL | words)) == 1
    case.enter(change=words)
    assert (case.open(), case.check()) == ({}, 0)
    # Whom it relates belongs to it, and so does its comparison.
    for change in (
        lambda: case.relations[0].update(slot_entities=["Person", "TaxUnit"]),
        lambda: case.relations[0].update(arity=3),
        lambda: filters.update(predicate=_is_it(_asked("age"), "gt", _is(62))),
    ):
        case.list.unlink()
        case.enter(change=words)
        assert case.open() == {}
        change()
        assert (case.open(), case.check()) == ({seniors: "no entry"}, 1)


def test_the_same_version_twice_is_read_once(case: Case) -> None:
    halves = [(19, "2021-04-01"), (19, "2021-04-01", "2027-08-31")]
    case.limit = _parameter("limit", *halves)
    [line] = case.propose()
    assert line["about"]["read_until"] == "2027-12-31"
    case.enter()
    assert (case.open(), case.check()) == ({}, 0)
    # Another number with the same first day is another version.
    case.limit = _parameter("limit", halves[0], (18, *halves[1][1:]))
    assert len(case.propose()) == 2
    case.limit = _parameter("limit", *halves)
    # Each output that reads one of the two counts.
    first = _derived("one", (_row("limit"), YEAR[0], "2027-08-31"))
    case.out = _derived("out", (_asked("a"), YEAR[0]), (_row("limit"), "2027-09-01"))
    program = _program(case.out, first, case.limit)
    found = [
        one for one in numbers_reached(program, ["one", "out"], *YEAR) if one.older
    ]
    asked = entries.Asked(program, *YEAR)
    sources = entries.Sources(case.root, case.laws)
    [(both, _)] = entries.to_cover(asked, found, sources)[0].values()
    assert (len(found), both.read_by, both.until) == (2, ("one", "out"), YEAR[1])


def _coded(case: Case, formula: dict, **reader) -> int:
    """Two readers say that every number of ``formula`` is a code."""

    case.limit = _derived("joint", (formula, "2018-01-01"))
    case.out = _derived("out", (_if(_rule("joint"), _asked("a"), _asked("b")), YEAR[0]))
    case.propose()
    read = {"words": "", "adjusts": ""} | reader
    return case.join(case.agree({"reading": "code", "reader": read}))


def _status(code: int) -> dict:
    return _is_it(_asked("status"), "eq", _is(code))


OF_AGE = _is_it(_asked("age"), "gte", _is(65))


def test_the_keys_that_a_match_repeats_are_codes_too(case: Case) -> None:
    none_fits = {"kind": "no_match", "subject": _asked("status"), "patterns": [_is(1)]}
    assert _coded(case, _if(_status(1), _asked("c"), none_fits)) == 0


def test_a_code_is_no_amount_and_quotes_nothing(case: Case) -> None:
    case.more = [_parameter("rows", ({3: 5}, YEAR[0]), indexed_by="size")]
    assert _coded(case, _all("or", _status(1), _status(4), _row("rows", 3))) == 0
    case.keep(_read(case.joined))
    assert (case.open(), case.check()) == ({}, 0)


@pytest.mark.parametrize("formula", [OF_AGE, _all("and", _status(1), OF_AGE)])
def test_a_number_that_is_not_compared_as_equal_is_no_code(
    case: Case, capsys, formula: dict
) -> None:
    assert _coded(case, formula) == 1
    said = capsys.readouterr().out
    assert "no entry: us-xx:policies/manual/page#joint: 65 (" in said
    assert "is no code" in said


def test_an_entry_written_by_hand_can_not_say_code_either(case: Case, capsys) -> None:
    entry = case.enter()
    readers = [reader | {"words": "", "adjusts": ""} for reader in entry["readers"]]
    case.keep([entry | {"reading": "code", "readers": readers}])
    why = "19 (the whole value) is no code"
    assert case.open() == {"limit": why}
    assert case.check() == 1
    assert why in capsys.readouterr().err


@pytest.mark.parametrize("reader", [{"words": LIMIT}, {"adjusts": "none"}])
def test_nobody_quotes_words_for_a_code(case: Case, capsys, reader) -> None:
    assert _coded(case, _status(1), **reader) == 1
    assert "nobody quotes words for a code" in capsys.readouterr().out


NO_PAY = _is_it(_asked("a"), "gt", _is(0))


@pytest.mark.parametrize(
    ("tree", "needs"),
    [
        (_is(0), True),
        (_if(NO_PAY, _asked("a"), _is(0)), True),
        (_if(NO_PAY, _is(0.0), _asked("a")), True),
        (_two("mul", _is(0), _asked("a")), True),
        (_two("mul", _asked("a"), _is(0)), True),
        (_two("div", _is(0), _asked("a")), True),
        (_two("div", _asked("a"), _is(0)), True),
        ({"kind": "input_or_else", "name": "a", "default": _is(0)["value"]}, True),
        (_if(NO_PAY, _asked("a"), _asked("b")), False),
        (_all("max", _is(0), _asked("a")), False),
        (_all("add", _is(0), _asked("a")), False),
        (_all("max", _is(5), _asked("a")), True),
        # A sign is a 0 less a number.
        (_two("sub", _is(0), _asked("a")), False),
        (_two("sub", _is(0), _is(5)), True),
    ],
)
def test_a_zero_needs_an_entry_where_it_is_a_result(case: Case, tree, needs) -> None:
    case.out = _derived("out", (tree, "2018-01-01"))
    assert case.open() == ({"out": "no entry"} if needs else {})


def test_a_zero_in_a_table_needs_an_entry(case: Case) -> None:
    case.limit = _parameter("limit", ({0: 0}, "2018-01-01"), indexed_by="size")
    assert case.open() == {"limit": "no entry"}


@pytest.mark.parametrize("zero", ["0", "0.00", "-0", "0e1000000"])
def test_a_zero_in_any_form_is_one(zero: str) -> None:
    assert not entries.needs_an_entry(Number(zero, ("max item",)))
    assert entries.needs_an_entry(Number(zero, ("else",)))


@pytest.mark.parametrize("says", ["1e1000000", "1e99999999999999999999", "2027-01-01"])
def test_a_number_of_any_size_needs_an_entry(says: str) -> None:
    assert entries.needs_an_entry(Number(says, ("max item",)))


def test_the_keys_of_a_table_need_an_entry_and_can_be_codes(case: Case) -> None:
    cells = {1: "single", 2: "joint"}
    case.limit = _parameter("limit", (cells, "2018-01-01"), indexed_by="status")
    [line] = case.propose()
    assert line["about"]["numbers"] == ["1 (row 1, key)", "2 (row 2, key)"]
    assert line["about"]["code_is_possible"]
    assert line["about"]["version"] == {"values": case.limit["versions"][0]["values"]}


def test_the_readers_see_no_number_that_needs_no_entry(case: Case) -> None:
    case.limit = _derived("limit", (_two("sub", _is(0), _is(5)), "2018-01-01"))
    case.out = _derived("out", (_rule("limit"), YEAR[0]))
    assert case.propose()[0]["about"]["numbers"] == ["5 (sub right)"]


# --- the stored text ---------------------------------------------------------------


LAW = "The cap is $.37 a mile.\n\n(b) A share of 3/8, or 1,200 dollars,\nby 2028-12-31."


@pytest.mark.parametrize(
    ("quote", "there"),
    [
        ("The cap is $.37 a mile.", True),
        ("(b) A share of 3/8, or 1,200 dollars,\nby 2028-12-31.", True),
        ("The cap is $.37 a mile.\n\n(b) A share of 3/8, or 1,200 dollars,", True),
        ("by 2028-12-31.", True),
        ("The cap is $.37", False),
        ("37 a mile.", False),
        ("(b) A share of 3/8, or 1,200 dollars, by 2028-12-31.", False),
        ("(b) A share of 3/8, or 1,200 dollars,\nby 2028", False),
        ("The cap  is $.37 a mile.", False),
        ("the cap is $.37 a mile.", False),
        ("The cap is $.37 a mile.\n(b) A share of 3/8, or 1,200 dollars,", False),
    ],
)
def test_a_quotation_is_one_or_more_whole_lines(quote: str, there: bool) -> None:
    assert entries._has(LAW, quote) is there


@pytest.mark.parametrize("key", ["words", "adjusts"])
def test_words_that_the_law_does_not_have(case: Case, capsys, key: str) -> None:
    entry = case.enter()
    for reader in entry["readers"]:
        reader["adjusts"] = LIMIT
    entry["readers"][0][key] = LIMIT.replace("19", "18")
    case.keep([entry])
    why = f"the {key} of {ONE} are no whole lines of {ROOT}"
    assert case.open() == {"limit": why}
    assert case.check() == 1
    assert why in capsys.readouterr().err


@pytest.mark.parametrize(
    ("path", "section"),
    [
        ("us/statute/26/55/d/4", "us/statute/26/55"),
        ("us/statute/26/55", "us/statute/26/55"),
        ("us/statute/42/1396a/a/10", "us/statute/42/1396a"),
        ("us/regulation/7/999/10/e/1", "us/regulation/7/999/10"),
        ("us/regulation/26/1/32-2", "us/regulation/26/1/32-2"),
    ],
)
def test_the_whole_section_is_read(case: Case, path: str, section: str) -> None:
    case.page("page", path)
    case.laws = Laws({section: PLAIN})
    assert case.propose()[0]["about"]["citation_path"] == section


@pytest.mark.parametrize(
    "path",
    [
        *("us/statute/26", "us/regulation/7/999", "us/guidance/agency/memo/page-7"),
        *("us/regulation/7/999.2", "us/regulation/7/999.2/a", "us/regulation/7/9/9.2"),
        *("us/statute/public-law/119-21/3", "us/statute/26/9.1"),
        *("us-ca/statute/10/5/a", "us-xx/manual/agency/page-7"),
    ],
)
def test_no_entry_where_nobody_can_tell_the_section(case: Case, capsys, path) -> None:
    case.page("page", path)
    case.laws = Laws({path: PLAIN, path.rpartition("/")[0]: PLAIN})
    assert case.given() == (1, [])
    assert f"nobody can tell the whole section of {path}" in capsys.readouterr().out


USED = "its file can't be used: "


@pytest.mark.parametrize(
    ("head", "why"),
    [
        ({}, "its file names no stored law"),
        (ROOT, f"{USED}module.source_verification must be a mapping"),
        ({"corpus_citation_path": 5}, USED),
        ({"corpus_citation_path": f"{ROOT}/../80"}, USED),
        ({"corpus_citation_path": f" {ROOT}"}, USED),
        ({"corpus_citation_path": "us:statutes/26/9"}, USED),
        ({"corpus_citation_path": "us/statute/26/404"}, "its text can't be read"),
        ({"corpus_citation_paths": [ROOT]}, f"{USED}retired corpus_citation_paths"),
        (
            {"corpus_citation_path": ROOT, "corpus_citation_paths": [ROOT]},
            f"{USED}retired corpus_citation_paths",
        ),
    ],
)
def test_an_address_without_one_law_has_no_entry(case: Case, capsys, head, why) -> None:
    case.page("page", source_verification=head)
    assert case.given() == (1, [])
    said = f"no entry possible: {PAGES}/page#limit: {why}"
    assert said in capsys.readouterr().out
    # A program's head doesn't name the reason: it can have a path of this computer.
    assert case.open() == {"limit": "no entry"}


def test_a_head_that_says_two_things_names_no_law(case: Case, capsys) -> None:
    case.page("page", ROOT, corpus_citation_paths=[ROOT])
    assert case.given() == (1, [])
    assert "retired corpus_citation_paths" in capsys.readouterr().out
    case.page("page", ROOT)
    file = case.root / "us-xx" / "policies" / "manual" / "page.yaml"
    line = f"    corpus_citation_path: {ROOT}\n"
    assert file.read_text().count(line) == 1
    twice = file.read_text().replace(line, line.replace("/9", "/10") + line)
    file.write_text(twice)
    assert case.given() == (1, [])
    assert "corpus_citation_path" in capsys.readouterr().out


def test_the_texts_are_those_of_the_pinned_release(
    case: Case, capsys, monkeypatch
) -> None:
    # Nothing is fetched: each text is read while remote sources are switched off.
    resolve, local = entries.resolve_local_corpus_source, []

    def resolved(*args):
        local.append(remote_fetch_is_disabled())
        return resolve(*args)

    monkeypatch.setattr(entries, "resolve_local_corpus_source", resolved)
    corpus, version = case.folder / "corpus", "2026-01-02-title-26"
    _write_selector(corpus, [_scope(version)])
    _write_rows(corpus, version, [{"citation_path": ROOT, "body": PLAIN}])
    release = _release(corpus)
    gaps = case.root / "known-validation-gaps.yaml"
    gaps.write_text("{}\n")
    (case.root / ".axiom").mkdir()
    (case.root / ".axiom" / "toolchain.toml").write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{release.name}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        "validation_waiver_set_sha256 = "
        f'"{hashlib.sha256(gaps.read_bytes()).hexdigest()}"\n'
    )
    case.page("page", f"{ROOT}/a")
    case.propose()
    case.laws = None
    case.options[3] = corpus
    case.options += ["--corpus-release-public-key", TEST_RELEASE_PUBLIC_KEY]
    entry = case.enter()
    [text] = case.proposal.parent.glob("*.txt")
    assert (case.check(), text.read_text(), entry["rule"]) == (0, PLAIN, PAGES + LIMITS)
    assert local and all(local)

    case.options[-1] = base64.b64encode(b"o" * 32).decode()
    capsys.readouterr()
    assert case.check() == 2
    assert "programs entries: " in capsys.readouterr().err


# --- what a program lacks ----------------------------------------------------------


def test_a_missing_version_is_named(case: Case, capsys) -> None:
    said = "no version: out reads {}, which has none on {}"
    case.limit = _parameter("limit", (19, "1990-01-01", "2026-12-31"))
    assert case.given() == (1, [])
    assert said.format(f"{PAGES}/page#limit", "2027-01-01") in capsys.readouterr().out
    # The number is proposed all the same if it holds for a part of the time.
    case.limit = _parameter("limit", (19, "1990-01-01", "2027-06-30"))
    code, [line] = case.given()
    assert (code, line["about"]["read_until"]) == (1, "2027-06-30")
    assert said.format(f"{PAGES}/page#limit", "2027-07-01") in capsys.readouterr().out
    # The same for a rule of the program file itself.
    case.limit = _parameter("limit", (19, "1990-01-01"))
    case.more = [_derived("inside", (_row("limit"), YEAR[0], "2027-06-01"), id=None)]
    case.out = _derived("out", (_rule("inside"), YEAR[0]), id=None)
    assert case.given()[0] == 1
    assert said.format("inside", "2027-06-02") in capsys.readouterr().out


STOP = "state_who_is_in_children_or_that_nobody_is"


def _stops() -> list[dict]:
    lists = [
        People("children", "TaxUnit", ("one", "two"), "nobody_is"),
        People("members", "Household", ("three",)),
    ]
    about = ("out", "a#out", "TaxUnit", "Money", "Year", "USD", "number")
    made = program_entries([Answer(*about, tuple(lists), *YEAR, YEAR[1])])
    return [one for one in made if one["effective_from"] > "9999"]


def _stop(case: Case, stop: dict, **change) -> None:
    """The program reads a rule like ``stop``, as the engine writes it."""

    said = {"source": stop["source"], "id": None, "dtype": "integer"} | change
    days = said.pop("days", (stop["effective_from"], stop["effective_to"]))
    formula = said.pop("formula", _is(int(stop["formula"])))
    case.limit = _derived(said.pop("name", stop["name"]), (formula, *days), **said)
    reads = _all("max", _rule(case.limit["name"]), _asked("a"))
    case.out = _derived("out", (reads, YEAR[0]))


@pytest.mark.parametrize("place", range(4))
def test_a_stop_of_the_assembler_may_have_no_value(case: Case, place: int) -> None:
    assert len(_stops()) == 4
    _stop(case, _stops()[place])
    assert case.given() == (0, [])


@pytest.mark.parametrize(
    "change",
    [
        *({"name": "state_the_income"}, {"days": ("2028-12-31", "9999-12-31")}),
        {"days": ("9999-12-31",)},
        *({"source": "a manual"}, {"source": None}),
        *({"formula": _is(41)}, {"formula": _is("no")}, {"formula": _is(0.0)}),
        {"id": f"{PAGES}/page#{STOP}"},
    ],
)
def test_nothing_else_may_have_no_value(case: Case, capsys, change) -> None:
    [stop] = [one for one in _stops() if one["name"] == STOP]
    _stop(case, stop, **change)
    assert case.given() == (1, [])
    assert "no version: out reads " in capsys.readouterr().out


def test_a_rule_of_the_program_itself_has_no_entry(case: Case, capsys) -> None:
    case.out = _derived("out", (_is(221), "2018-01-01"), id=None)
    assert case.given() == (1, [])
    said = "no entry possible: out: it's a rule of the program file, without an address"
    assert said in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["parameter", "derived"])
def test_a_later_paper_has_no_entry_under_the_first_address(
    case: Case, capsys, kind: str
) -> None:
    # The joined rule has the address of the first year's file for both years.
    for page, number, days in (("table-one", "19", FIRST), ("table-two", "21", SECOND)):
        formula = number if kind == "parameter" else f"{number} + 0"
        case.page(page, ROOT, rules=[_made("limit", formula, *days)])
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    both = _parameter("limit", (19, *FIRST), (21, SECOND[0]))
    case.out["versions"][0]["effective_from"] = FIRST[0]
    if kind == "derived":
        both = _derived("limit", (_is(19), *FIRST), (_is(21), SECOND[0]))
        case.out = _derived("out", (_rule("limit"), FIRST[0]))
    case.limit = both | {"id": f"{MANUAL}/table-one#limit"}
    [line] = case.propose(("2026-01-01", "2026-09-30"))
    assert line["about"]["began_on"] == FIRST[0]
    assert case.given(("2027-01-01", "2027-09-30")) == (1, [])
    assert "its file is a paper of relief-table" in capsys.readouterr().out
    # The same if nobody can tell the year.
    case.out = _derived("out", (_is(19), "")) | {"id": f"{MANUAL}/table-one#out"}
    case.out |= case.out["versions"].pop()
    del case.out["effective_from"], case.out["effective_to"]
    assert case.given() == (1, [])


# --- the form of the list ----------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"reading": "stays"}, "the reading is none of"),
        ({"reading": ["fixed"]}, "the reading is none of"),
        ({"note": "x"}, "an entry has exactly"),
        ({"asked_until": None}, "an entry has exactly"),
        *(({key: 5}, "are texts") for key in entries._BOUND),
        ({"last_day": "2028-12-31"}, "only until has a last day"),
        ({"reading": "until"}, "last_day is no day"),
        ({"reading": "until", "last_day": "soon"}, "last_day is no day"),
        ({"readers": []}, "it needs two readers"),
        ({"readers": [{}, {}]}, "a reader has exactly"),
    ],
)
def test_an_entry_of_another_form_is_refused(case: Case, capsys, change, why) -> None:
    entry = case.enter()
    _merge(entry, change)
    case.keep([entry])
    with pytest.raises(entries.EntriesError, match="line 1: ") as raised:
        entries.load_entries(case.root)
    assert why in str(raised.value)
    assert case.check() == 2


def test_the_list_holds_one_json_object_a_line(case: Case) -> None:
    entry = json.dumps(case.enter())
    for text, why in (
        (f"{entry}\n{entry}\n", "line 2: .* has this entry already"),
        (f"{entry}\n\n", "line 2: "),
        ("[]\n", "line 1: an entry has exactly"),
        ('{"rule": 1, "rule": 2}\n', "line 1: it names a field twice"),
    ):
        case.list.write_text(text)
        with pytest.raises(entries.EntriesError, match=why):
            entries.load_entries(case.root)
    case.list.write_bytes(b"\xff\n")
    with pytest.raises(entries.EntriesError, match="line 1: "):
        entries.load_entries(case.root)
    case.list.unlink()
    case.list.symlink_to(case.folder / "elsewhere")
    with pytest.raises(entries.EntriesError, match="is no file"):
        entries.load_entries(case.root)


# --- with the composer and the engine ----------------------------------------------


def test_the_engine_an_entry_for_a_built_program(
    tmp_path: Path, monkeypatch, real_program_tools
) -> None:
    case = Case(tmp_path)
    tools = real_program_tools.composer, real_program_tools.program_engine
    case.options[5], case.options[7] = tools
    _file(case.root, "root", _made("out", "part + asked", YEAR[0]), imports=["page"])
    limit = _made("part", 19, "1990-01-01")
    _file(case.root, "page", limit)
    page = case.root / "us-xx" / "policies" / "manual" / "page.yaml"
    head = {"source_verification": {"corpus_citation_path": ROOT}}
    page.write_text(yaml.safe_dump(yaml.safe_load(page.read_text()) | {"module": head}))
    spec = {"program": "us-xx/relief", "period": "2027-01", "outputs": ["out"]}
    spec["scope"] = {"state": ["policies/manual/root"]}
    # The file is written once, and not by each command.
    case.file.write_text(yaml.safe_dump(spec))
    laws, case.laws = case.laws, None
    monkeypatch.setattr(entries, "stored_law", lambda _: laws)
    entry = case.enter()
    assert entry["rule"] == f"{PAGES}/page#part"
    assert case.check() == 0
    assert case.propose() == []
    page.write_text(page.read_text().replace("19", "20", 1))
    assert case.check() == 1
