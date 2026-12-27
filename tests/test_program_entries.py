"""Which older numbers go on, because two readers say so.

Made-up rules, laws and models' answers. Each test takes one way in which a number that
is no longer this year's could go on, or one in which a good entry would be lost. The
compiled programs are written down by hand, as in ``test_program_amounts``.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_entries as entries
from axiom_encode.corpus_materialize import remote_fetch_is_disabled
from axiom_encode.corpus_resolver import CorpusSourceNotFoundError
from axiom_encode.program_amounts import numbers_reached
from axiom_encode.program_compiled import Number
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

LIMIT = "has not attained the age of 19"
RISES = "increased by a cost-of-living adjustment"
PAGE = f"(a) A child is a person who {LIMIT}. (b) The amount is $2,200, {RISES}."
PLAIN = f"(a) A child is a person who {LIMIT}."
ROOT = "us/statute/26/9"
ONE, OTHER = "claude-opus-5-6", "gpt-6.3-astra"
QUESTION = entries.QUESTIONS[0]
SAID = (
    "Subsection (a) prints 19, in years.",
    "It prints the number itself.",
    "No yearly paper states this limit.",
    "The law names no last day.",
)
ANSWERS = dict(zip(entries.QUESTIONS, SAID, strict=True))


def _quoted(quote: str, path: str = ROOT) -> dict[str, str]:
    return {"citation_path": path, "quote": quote}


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
        self.corpus: list = ["--corpus", folder]
        self.tools = ["--composer", "/bin/sh", "--engine", "/bin/sh"]
        self.file = folder / "program.yaml"
        self.file.write_text("{program: us-xx/relief, outputs: [out]}")
        self.limit = _parameter("limit", (19, "1990-01-01"))
        self.out = _derived("out", (_all("max", _row("limit"), _asked("a")), YEAR[0]))
        self.more: list[dict] = []
        self.relations: list[dict] = []
        self.page("page", ROOT)

    @property
    def list(self) -> Path:
        return self.root.joinpath(*entries.ENTRIES_FILE)

    def page(self, name: str, *laws: str, rules=RULES, **module) -> None:
        """A rule file with an amount and a formula. Its head names the stored law."""

        head = {"corpus_citation_path": laws[0]} if laws else {}
        if len(laws) > 1:
            head = {"corpus_citation_paths": list(laws)}
        folder = MANUAL if name.startswith("table-") else PAGES
        path = self.root / folder.replace(":", "/") / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        module = {"source_verification": head} | module
        path.write_text(yaml.safe_dump({"module": module, "rules": list(rules)}))

    def compiled(self, *_) -> entries.Program:
        rules = [self.out, self.limit, *self.more]
        return _program(*rules, relations=self.relations)

    def run(self, command: str, *options) -> int:
        return entries.run_entries(
            [command, *map(str, options)], self.laws if command != "join" else None
        )

    def given(self, days=YEAR) -> tuple[int, list[dict]]:
        folder = self.folder / f"proposal-{len(list(self.folder.iterdir()))}"
        options = ["--root", self.root, *self.corpus, *self.tools, "--out", folder]
        options += ["--program-file", self.file, "--from", days[0], "--to", days[1]]
        code = self.run("propose", *options)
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
                line["reader"] |= {
                    "model": model,
                    "read_at": "2027-01-04",
                    "words": _quoted(LIMIT, line["texts"][0]["citation_path"]),
                    "adjusts": "none",
                    "answers": ANSWERS,
                }
                for change in changes if place else ():
                    _merge(line, change)
            path = self.folder / f"reading-{place}.jsonl"
            _write(path, lines)
            paths.append(path)
        return paths

    def join(self, paths: list[Path]) -> int:
        self.joined = self.folder / "joined.jsonl"
        self.joined.unlink(missing_ok=True)
        both = [item for path in paths for item in ("--reading", path)]
        options = ["--proposal", self.proposal, *both, "--out", self.joined]
        return self.run("join", *options)

    def enter(self, days=YEAR, **change) -> dict:
        """Propose, read, join and list the entry, after an optional change to it."""

        self.propose(days)
        assert self.join(self.readings()) == 0
        lines = _read(self.joined)
        _merge(lines[0], change)
        self.list.parent.mkdir(parents=True, exist_ok=True)
        _write(self.list, lines)
        return lines[0]

    def check(self) -> int:
        options = ["--root", self.root, *self.corpus, *self.tools]
        return self.run("check", *options, "--program-file", self.file)

    def agree(self, change: dict) -> list[Path]:
        """Two filled copies, both with ``change``."""

        paths = self.readings()
        for path in paths:
            lines = _read(path)
            for line in lines:
                _merge(line, change)
            _write(path, lines)
        return paths

    def open(self, days=YEAR) -> dict[str, str]:
        """The older numbers without an entry that holds, and why."""

        program = self.compiled()
        found = numbers_reached(program, ["out"], *days)
        listed = entries.load_entries(self.root)
        sources = entries.Sources(self.root, self.laws)
        missing = entries.without_an_entry(program, found, listed, sources)
        return {one.item[1]: why for one, why in missing}


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _write(path: Path, lines: list[dict]) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _merge(line: dict, change: dict) -> None:
    for key, value in change.items():
        if isinstance(value, dict) and isinstance(line.get(key), dict):
            line[key] |= value
        elif value is None:
            del line[key]
        else:
            line[key] = value


@pytest.fixture
def case(tmp_path: Path, monkeypatch) -> Case:
    made = Case(tmp_path)
    monkeypatch.setattr(entries, "compile_program", made.compiled)
    return made


# --- from the proposal to an amount that goes on -----------------------------------


def test_two_readers_agree_and_the_amount_goes_on(case: Case, capsys) -> None:
    assert case.open() == {"limit": "no entry"}
    [line] = case.propose()
    assert line["rule"] == f"{PAGES}/page#limit"
    assert line["about"]["numbers"] == ["19 (the whole value)"]
    assert line["about"]["program"] == "2027-01-01 to 2027-12-31"
    assert line["reader"]["answers"] == dict.fromkeys(entries.QUESTIONS, "")
    [text] = line["texts"]
    assert text["citation_path"] == ROOT
    read = case.proposal.with_name(f"{text['text_sha256']}.txt")
    assert read.read_text() == PLAIN

    assert case.join(case.readings()) == 0
    [entry] = _read(case.joined)
    assert set(entry) == {*entries._GIVEN, "reading", "readers"}
    assert [reader["model"] for reader in entry["readers"]] == [ONE, OTHER]
    # Whoever approves the entry sees the number and what both answered.
    said = capsys.readouterr().out
    assert f"{PAGES}/page#limit, since 1990-01-01: fixed, ['19 (the whole" in said
    for part in (ONE, OTHER, *(f"{asked} {ANSWERS[asked]}" for asked in ANSWERS)):
        assert part in said
    case.list.parent.mkdir(parents=True)
    case.list.write_text(case.joined.read_text())
    assert case.open() == {}
    assert case.check() == 0
    assert case.propose() == []
    # Another program uses the same entry. A later year has to be asked for again.
    case.out["versions"][0]["effective_from"] = "2026-01-01"
    assert case.open(("2026-01-01", "2026-12-31")) == {}
    why = "its readers were asked for a time up to 2027-12-31"
    assert case.open(("2027-02-01", "2028-01-31")) == {"limit": why}
    [again] = case.propose(("2028-01-01", "2028-12-31"))
    assert again["asked_until"] == "2028-12-31"


def test_a_checkout_without_the_list_has_no_entries(case: Case) -> None:
    assert entries.load_entries(case.root) == {}
    assert case.check() == 0


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"reading": "until", "last_day": "2028-12-31"}, "the readers differ"),
        ({"reading": "code"}, "the readers differ: code and fixed"),
        ({"reading": "base"}, "the readers differ: base and fixed"),
        ({"reading": ""}, "the readers differ"),
        ({"last_day": "2028-12-31"}, "the readers differ"),
        (
            {"reader": {"adjusts": _quoted(RISES)}},
            "only one reader found words that adjust",
        ),
        ({"reader": {"model": "claude-sonnet-5"}}, "models of one company, anthropic"),
        ({"reader": {"model": "somebody"}}, "whose model is 'somebody'"),
        ({"reader": {"model": ""}}, "model is no text"),
        ({"reader": {"read_at": "yesterday"}}, "read_at is no day"),
        ({"reader": {"read_at": "2027-02-30"}}, "read_at is no day"),
        ({"reader": {"words": _quoted("age 19")}}, "at least three words"),
        ({"reader": {"words": LIMIT}}, "words needs citation_path, quote"),
        ({"reader": {"words": _quoted(LIMIT, "us/a")}}, "is none of the entry's texts"),
        ({"reader": {"adjusts": "no"}}, "adjusts needs citation_path, quote"),
        ({"reader": {"answers": list(SAID)}}, "has to answer each question"),
        ({"reader": {"answers": {QUESTION: SAID[0]}}}, "has to answer each question"),
        ({"reader": {"answers": ANSWERS | {"Why?": "It says so."}}}, "word for word"),
        ({"reader": {"answers": ANSWERS | {QUESTION: " "}}}, "is no text"),
        ({"reader": {"answers": ANSWERS | {QUESTION: 19}}}, "is no text"),
        ({"reader": {"answers": ANSWERS | {QUESTION: "In (a)."}}}, "needs a sentence"),
        ({"reader": {"answers": ANSWERS | {QUESTION: SAID[1]}}}, "sentence of its own"),
        ({"reader": {"why": "It says so."}}, "a reader has other fields"),
        ({"rule": f"{PAGES}/page#out"}, "a reader has left it out"),
        ({"asked_until": "2028-12-31"}, "changed what the script gives"),
        ({"texts": []}, "changed what the script gives"),
        ({"about": {"numbers": ["20"]}}, "changed what the script gives"),
    ],
)
def test_no_entry_without_two_equal_readings(case: Case, capsys, change, why) -> None:
    case.propose()
    assert case.join(case.readings(change)) == 1
    assert _read(case.joined) == []
    assert why in capsys.readouterr().out


@pytest.mark.parametrize(
    ("days", "why"),
    [
        (("2027-01-01", "2028-01-01"), "one year at most"),
        (("2027-10-01", "2028-10-01"), "one year at most"),
        (("2027-10-01", "2027-09-30"), "--to is too early"),
        (("2027-01-01", "2027-02-29"), "--to is no day"),
    ],
)
def test_the_readers_are_asked_for_one_year(case: Case, capsys, days, why) -> None:
    options = ["--root", case.root, *case.corpus, *case.tools]
    options += ["--program-file", case.file, "--out", case.folder / "proposal"]
    assert case.run("propose", *options, "--from", days[0], "--to", days[1]) == 2
    assert why in capsys.readouterr().err


def test_a_file_of_a_reader_has_the_form_of_the_proposal(case: Case, capsys) -> None:
    case.propose()
    paths = case.readings()
    assert case.join(paths[:1]) == 2
    good = paths[1].read_text()
    [line] = _read(paths[1])
    for change in (
        *({"last_day": None}, {"reading": ["fixed"]}, {"reader": "me"}),
        *({"about": None}, {"about": []}),
    ):
        _write(paths[1], [line | change])
        assert case.join(paths) == 2
        assert "line 1: " in capsys.readouterr().err
    paths[1].write_text("[" * 200_000)
    assert case.join(paths) == 2
    paths[1].write_text(good * 2)
    assert case.join(paths) == 2
    assert "is there twice" in capsys.readouterr().err
    _write(paths[1], [{"rule": "x"}])
    assert case.join(paths) == 2


def test_nothing_is_overwritten(case: Case, capsys) -> None:
    case.propose()
    paths = case.readings()
    case.joined = case.folder / "joined.jsonl"
    case.joined.write_text("mine")
    options = ["--proposal", case.proposal, "--out", case.joined]
    options += ["--reading", paths[0], "--reading", paths[1]]
    assert case.run("join", *options) == 2
    assert case.joined.read_text() == "mine"
    assert "is there already" in capsys.readouterr().err


# --- when an entry falls away ------------------------------------------------------


def _changed_amount(case: Case) -> None:
    case.limit = _parameter("limit", (20, "1990-01-01"))


def _changed_first_day(case: Case) -> None:
    case.limit = _parameter("limit", (19, "1991-01-01"))


def _changed_unit(case: Case) -> None:
    case.limit["unit"] = "EUR"


def _changed_table(case: Case) -> None:
    case.limit["indexed_by"] = "size"


def _changed_citation(case: Case) -> None:
    case.laws["us/statute/26/10"] = PLAIN
    case.page("page", "us/statute/26/10")


def _changed_text(case: Case) -> None:
    case.laws[ROOT] = PLAIN.replace("(a)", "(1)")


def _text_gone(case: Case) -> None:
    del case.laws[ROOT]


def _file_gone(case: Case) -> None:
    (case.root / "us-xx" / "policies" / "manual" / "page.yaml").unlink()


def _other_address(case: Case) -> None:
    case.limit["id"] = f"{PAGES}/page-2#limit"
    case.page("page-2", ROOT)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_changed_amount, "no output of a named program reads this version"),
        (_changed_first_day, "no output of a named program reads this version"),
        (_changed_unit, "no output of a named program reads this version"),
        (_changed_table, "no output of a named program reads this version"),
        (_other_address, "no output of a named program reads this rule"),
        (_changed_citation, "a stored text is another one"),
        (_changed_text, "a stored text is another one"),
        (_text_gone, "its text can't be read"),
        (_file_gone, "its file can't be read"),
    ],
)
def test_a_changed_rule_or_text_ends_the_entry(case: Case, capsys, change, why) -> None:
    case.enter()
    assert case.open() == {}
    change(case)
    assert len(case.open()) == 1
    # The check fails until the entry is gone.
    assert case.check() == 1
    assert why in capsys.readouterr().err
    case.list.unlink()
    assert case.check() == 0


def test_another_formula_of_the_same_law_needs_another_reading(case: Case) -> None:
    case.out = _derived("out", (_two("mul", _asked("a"), _is(19)), "1990-01-01"))
    case.enter()
    assert case.open() == {}
    # An engine that writes the same rule in another way makes the entry void.
    case.out = _derived("out", (_two("mul", _is(19), _asked("a")), "1990-01-01"))
    assert case.open() == {"out": "no entry"}
    assert case.check() == 1


def test_an_entry_stays_when_only_other_things_change(case: Case) -> None:
    case.enter()
    later = _parameter("limit", (19, "1990-01-01", "2039-12-31"), (18, "2040-01-01"))
    case.limit = later | {"source": "the same page", "source_url": "https://a.test"}
    case.page("page", ROOT, rules=[_made("limit", 20)], summary="More.")
    assert case.open() == {}
    assert case.check() == 0


def test_a_number_that_no_output_reads_keeps_no_entry(case: Case, capsys) -> None:
    case.enter()
    # Of two versions with one first day the engine takes the later one.
    case.limit = _parameter("limit", (19, "1990-01-01"), (29, "1990-01-01"))
    assert case.check() == 1
    assert "no output of a named program reads this version" in capsys.readouterr().err
    case.limit = _parameter("limit", (19, "1990-01-01"))
    case.out = _derived("out", (_asked("a"), YEAR[0]))
    assert case.check() == 1
    assert "no output of a named program reads this rule" in capsys.readouterr().err


def test_a_version_without_an_open_number_keeps_no_entry(case: Case, capsys) -> None:
    entry = case.enter()
    more = _all("max", _is(0), _asked("a"))
    case.limit = _derived("limit", (more, "1990-01-01"))
    case.out = _derived("out", (_rule("limit"), YEAR[0]))
    program = case.compiled()
    [one] = numbers_reached(program, ["out"], *YEAR)
    entry["version_sha256"] = entries.version_sha256(program, one.item, one.version)
    _write(case.list, [entry])
    assert (case.open(), case.check()) == ({}, 1)
    assert "no output of a named program reads this rule" in capsys.readouterr().err


# --- the three readings ------------------------------------------------------------


def test_an_amount_until_a_day(case: Case) -> None:
    ends = "for a year that begins before January 1, 2029"
    case.laws[ROOT] = f"(a) The limit of 19 is in force {ends}."
    # Another rule changes in the meantime.
    case.more = [_parameter("size", (2, "1990-01-01"), (3, "2028-11-01"))]
    case.propose(("2028-10-01", "2029-09-30"))
    read = {"words": _quoted(ends)}
    change = {"reading": "until", "last_day": "2028-12-31", "reader": read}
    assert case.join(case.agree(change)) == 0
    case.list.parent.mkdir(parents=True)
    case.list.write_text(case.joined.read_text())
    assert case.open(("2028-01-01", "2028-12-31")) == {}
    later = {"limit": "its entry ends on 2028-12-31"}
    assert case.open(("2029-01-01", "2029-12-31")) == later
    # A year of which a part comes after the last day isn't covered.
    assert case.open(("2028-10-01", "2029-09-30")) == later
    # The rule itself ends that day, so nothing reads the number afterwards.
    case.limit["versions"][0]["effective_to"] = "2028-12-31"
    assert case.open(("2028-10-01", "2029-09-30")) == {}
    # Or the answer has another formula from then on.
    case.limit["versions"][0]["effective_to"] = None
    case.out = _derived("out", (_row("limit"), YEAR[0]), (_asked("a"), "2029-01-01"))
    assert case.open(("2028-10-01", "2029-09-30")) == {}
    assert case.open(("2028-10-01", "2028-12-31")) == {}
    case.out["versions"][1]["effective_from"] = "2029-01-02"
    assert case.open(("2028-10-01", "2029-09-30")) == later


@pytest.mark.parametrize(
    ("words", "last_day", "agreed"),
    [
        ("in force through 2028-12-31", "2028-12-31", True),
        ("ends before January 1, 2029", "2028-12-31", True),
        ("ends in fiscal 2028", "2028-12-31", True),
        ("ends after 12028 or 20289 days", "2028-12-31", False),
        ("ended in the year 1989", "1989-12-31", False),
        ("began in the year 1990", "1990-01-01", True),
    ],
)
def test_the_last_day_is_one_that_the_words_print(
    case: Case, words: str, last_day: str, agreed: bool
) -> None:
    case.laws[ROOT] = f"(a) The limit of 19 {words}."
    case.propose()
    change = {"reading": "until", "last_day": last_day}
    change["reader"] = {"words": _quoted(words)}
    assert case.join(case.agree(change)) == (0 if agreed else 1)


def test_until_covers_a_filter_only_up_to_its_day(case: Case) -> None:
    # The engine reads a filter at any time, whatever days its file states.
    ends = "for a year that begins before January 1, 2029"
    case.laws[ROOT] = f"(a) A person of 62 or more is one {ends}."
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
    assert (line["rule"], line["began_on"]) == (seniors, None)
    read = {"words": _quoted(ends)}
    change = {"reading": "until", "last_day": "2028-12-31", "reader": read}
    assert case.join(case.agree(change)) == 0
    case.list.parent.mkdir(parents=True)
    case.list.write_text(case.joined.read_text())
    assert (case.open(), case.check()) == ({}, 0)
    later = {seniors: "its entry ends on 2028-12-31"}
    assert case.open(("2029-01-01", "2029-12-31")) == later
    # The same number in another comparison is another version.
    filters["predicate"] = _is_it(_asked("age"), "gt", _is(62))
    assert case.open() == {seniors: "no entry"}


def test_an_amount_that_another_rule_raises_has_no_entry(case: Case, capsys) -> None:
    case.propose()
    assert case.join(case.agree({"reading": "base"})) == 1
    assert "the reading is none of fixed, until, code" in capsys.readouterr().out


def _coded(case: Case, formula: dict, **reader) -> int:
    """Two readers say that every number of ``formula`` is a code."""

    case.limit = _derived("joint", (formula, "2018-01-01"))
    case.out = _derived("out", (_if(_rule("joint"), _asked("a"), _asked("b")), YEAR[0]))
    case.propose()
    read = {"words": _quoted(""), "adjusts": ""} | reader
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
    [entry] = _read(case.joined)
    assert set(entry["readers"][0]) == {"model", "read_at", "answers"}
    case.list.parent.mkdir(parents=True)
    case.list.write_text(case.joined.read_text())
    assert case.open() == {}
    assert case.check() == 0


@pytest.mark.parametrize("formula", [OF_AGE, _all("and", _status(1), OF_AGE)])
def test_a_number_that_is_not_compared_as_equal_is_no_code(
    case: Case, capsys, formula: dict
) -> None:
    assert _coded(case, formula) == 1
    assert "where no code can stand" in capsys.readouterr().out


def test_an_entry_written_by_hand_can_not_say_code_either(case: Case, capsys) -> None:
    entry = case.enter()
    readers = [
        {key: reader[key] for key in ("model", "read_at", "answers")}
        for reader in entry["readers"]
    ]
    _write(case.list, [entry | {"reading": "code", "readers": readers}])
    why = "it says code, but 19 (the whole value) is none"
    assert case.open() == {"limit": why}
    assert case.check() == 1
    assert why in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reader", "why"),
    [
        ({"answers": {}}, "has to answer each question"),
        ({"adjusts": "none"}, "adjusts doesn't belong to code"),
        ({"words": _quoted(LIMIT)}, "words doesn't belong to code"),
    ],
)
def test_a_code_has_answers_and_no_quotation(case: Case, capsys, reader, why) -> None:
    assert _coded(case, _status(1), **reader) == 1
    assert why in capsys.readouterr().out


NO_PAY = _is_it(_asked("a"), "gt", _is(0))


@pytest.mark.parametrize(
    ("tree", "needs"),
    [
        (_is(0), True),
        (_if(NO_PAY, _asked("a"), _is(0)), True),
        (_if(NO_PAY, _is(0.0), _asked("a")), True),
        (_two("mul", _is(0), _asked("a")), True),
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
    case.limit = _parameter("limit", ({1: 0}, "2018-01-01"), indexed_by="size")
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


@pytest.mark.parametrize(
    ("text", "quote", "there"),
    [
        ("The cap is 19 dollars.", "The cap is 19", True),
        ("The cap is $2,200.", "cap is $2,200", True),
        ("The cap\n is 19.", "The  cap is 19", True),
        ("(a) The cap is 19", "(a) The cap", True),
        ("The cap is 190 dollars", "The cap is 19", False),
        ("The cap is 19,500 dollars", "The cap is 19", False),
        ("The cap is 19.5 dollars", "The cap is 19", False),
        ("The cap is 19% of pay", "The cap is 19", False),
        ("a cap of 1,200 dollars", "200 dollars", False),
        ("The capital is 19", "The cap", False),
        ("Recap is 19", "cap is 19", False),
        ("The cap is 23. Section 5 applies.", "The cap is 23.", True),
        ("The cap is 19, or less.", "The cap is 19", True),
        ("The cap is $23.75. Section 23 applies.", "The cap is $23.", False),
        ("The cap is $23.75 today.", "The cap is $", False),
        ("a cap of 1,200 dollars", ",200 dollars", False),
        ("a cap of 23.75 dollars", "75 dollars", False),
        ("a cap of 23.75 dollars", ".75 dollars", False),
        ("a share of 1/2 of it", "a share of 1", False),
        ("in force to 2028-12-31", "in force to 2028", False),
        # One place that fits is enough.
        ("The cap is 190. The cap is 19.", "The cap is 19", True),
    ],
)
def test_a_quotation_has_whole_words_and_numbers(text, quote, there) -> None:
    assert entries._has(text, quote) is there


@pytest.mark.parametrize(
    ("path", "section"),
    [
        ("us/statute/26/55/d/4", "us/statute/26/55"),
        ("us/statute/26/55", "us/statute/26/55"),
        ("us/regulation/7/999/10/e/1", "us/regulation/7/999/10"),
    ],
)
def test_the_whole_section_is_read(case: Case, path: str, section: str) -> None:
    case.page("page", path)
    case.laws = Laws({section: PLAIN})
    assert case.propose()[0]["texts"][0]["citation_path"] == section


@pytest.mark.parametrize(
    "path",
    [
        *("us/statute/26", "us/regulation/7/999", "us/guidance/agency/memo/page-7"),
        *("us-ca/statute/10/5/a", "us-xx/manual/agency/page-7", "us"),
    ],
)
def test_no_entry_where_nobody_can_tell_the_section(case: Case, capsys, path) -> None:
    case.page("page", path)
    case.laws = Laws({path: PLAIN})
    assert case.given() == (1, [])
    assert f"nobody can tell the whole section of {path}" in capsys.readouterr().out


def test_a_file_with_several_laws_has_the_texts_of_all(case: Case) -> None:
    other = "us/statute/26/10"
    case.laws |= {ROOT: "A child is a person of 21.", other: PLAIN}
    case.page("page", ROOT, other)
    entry = case.enter()
    assert [text["citation_path"] for text in entry["texts"]] == [other, ROOT]
    assert case.check() == 0
    # A quotation counts for its own section only.
    entry["readers"][0]["words"] = _quoted(LIMIT)
    _write(case.list, [entry])
    assert case.check() == 1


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
    _write_rows(corpus, version, [{"citation_path": "us/statute/26/9", "body": PLAIN}])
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
    case.page("page", "us/statute/26/9/a")
    case.laws = None
    case.corpus = ["--corpus", corpus]
    case.corpus += ["--corpus-release-public-key", TEST_RELEASE_PUBLIC_KEY]
    entry = case.enter()
    text = {"citation_path": "us/statute/26/9"}
    text["text_sha256"] = hashlib.sha256(PLAIN.encode()).hexdigest()
    assert entry["texts"] == [text]
    assert case.check() == 0
    assert local and all(local)

    case.corpus[-1] = base64.b64encode(b"o" * 32).decode()
    capsys.readouterr()
    assert case.check() == 2
    assert "programs entries: " in capsys.readouterr().err


@pytest.mark.parametrize(
    ("laws", "why"),
    [
        ([], "its file names no stored law"),
        ([""], "its file names no stored law"),
        (["us/statute/26/404"], "its text can't be read"),
    ],
)
def test_an_address_without_a_law_has_no_entry(case: Case, capsys, laws, why) -> None:
    case.page("page", *laws)
    assert case.given() == (1, [])
    said = f"no entry possible: {PAGES}/page#limit: {why}"
    assert said in capsys.readouterr().out


def test_a_head_of_another_form_names_no_law(case: Case, capsys) -> None:
    case.page("page", source_verification={"corpus_citation_paths": 5})
    assert case.given() == (1, [])
    assert "its file names no stored law" in capsys.readouterr().out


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


def test_an_answer_of_the_program_may_end_and_not_begin_late(case, capsys) -> None:
    case.out = _derived("out", (_asked("a"), YEAR[0], YEAR[0]), id=None)
    assert case.given() == (0, [])
    case.out = _derived("out", (_asked("a"), "2027-02-01"), id=None)
    assert case.given() == (1, [])
    assert "out reads out, which has none on 2027-01-01" in capsys.readouterr().out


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
    for page, law, number, days in (
        ("table-one", ROOT, "19", FIRST),
        ("table-two", "us/statute/26/10", "21", SECOND),
    ):
        formula = number if kind == "parameter" else f"{number} + 0"
        case.page(page, law, rules=[_made("limit", formula, *days)])
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    both = _parameter("limit", (19, *FIRST), (21, SECOND[0]))
    case.out["versions"][0]["effective_from"] = FIRST[0]
    if kind == "derived":
        both = _derived("limit", (_is(19), *FIRST), (_is(21), SECOND[0]))
        case.out = _derived("out", (_rule("limit"), FIRST[0]))
    case.limit = both | {"id": f"{MANUAL}/table-one#limit"}
    [line] = case.propose(("2026-01-01", "2026-09-30"))
    assert line["began_on"] == FIRST[0]
    assert case.given(("2027-01-01", "2027-09-30")) == (1, [])
    assert "its file is a paper of relief-table" in capsys.readouterr().out
    # The same if nobody can tell the year.
    case.out = _derived("out", (_is(19), "")) | {"id": f"{MANUAL}/table-one#out"}
    case.out |= case.out["versions"].pop()
    del case.out["effective_from"], case.out["effective_to"]
    assert case.given() == (1, [])


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"words": _quoted("has not attained the age of 18")}, f"the words of {ONE}"),
        ({"words": _quoted("has not attained the age of 1")}, f"the words of {ONE}"),
        ({"adjusts": _quoted("raised by the price index")}, f"the adjusts of {ONE}"),
    ],
)
def test_words_that_the_law_does_not_have(case: Case, capsys, change, why) -> None:
    entry = case.enter()
    entry["readers"][0] |= change
    if "adjusts" in change:
        entry["readers"][1] |= {"adjusts": _quoted(LIMIT)}
    _write(case.list, [entry])
    assert case.check() == 1
    assert why in capsys.readouterr().err
    assert why in case.open()["limit"]


def test_line_breaks_of_a_quote_do_not_matter(case: Case) -> None:
    case.laws[ROOT] = PLAIN.replace(" the age", "\n  the age")
    case.enter()
    assert case.check() == 0


# --- the form of the list ----------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"reading": "stays"}, "the reading is none of"),
        ({"note": "x"}, "a fixed entry has exactly"),
        ({"hints": []}, "a fixed entry has exactly"),
        ({"asked_until": None}, "a fixed entry has exactly"),
        ({"asked_until": "2027"}, "asked_until is no day"),
        ({"last_day": "2028-12-31"}, "a fixed entry has exactly"),
        ({"reading": "until", "last_day": "soon"}, "last_day is no day"),
        ({"reading": "until", "last_day": "9999-12-31"}, "a real last day"),
        ({"reading": "until", "last_day": "1989-12-31"}, "ends before the version"),
        ({"reading": "until", "last_day": "2028-12-31"}, "don't print the year"),
        ({"reading": "base"}, "the reading is none of"),
        ({"rule": "limit"}, "is no rule's address"),
        ({"rule": f"{PAGES}/./page#limit"}, "is no rule's address"),
        ({"rule": f"{PAGES}/other/../page#limit"}, "is no rule's address"),
        ({"rule": f"{PAGES}/page.yaml#limit"}, "is no rule's address"),
        ({"rule": f"{PAGES}/page#other.limit"}, "is no rule's address"),
        ({"began_on": "1990"}, "began_on is no day"),
        ({"version_sha256": "abc"}, "version_sha256 is no sha256"),
        ({"texts": []}, "it names no text"),
        ({"texts": [{"citation_path": ROOT}]}, "a text needs"),
        (
            {"texts": [{"citation_path": "26 USC 9", "text_sha256": "0" * 64}]},
            "26 USC 9",
        ),
        ({"readers": []}, "it needs two readers"),
        ({"readers": [{}, {}]}, "reader 1 needs"),
    ],
)
def test_an_entry_of_another_form_is_refused(case: Case, capsys, change, why) -> None:
    case.enter(**change)
    with pytest.raises(entries.EntriesError, match="line 1: ") as raised:
        entries.load_entries(case.root)
    assert why in str(raised.value)
    assert case.check() == 2


def test_the_list_holds_one_json_object_a_line(case: Case) -> None:
    entry = json.dumps(case.enter())
    for text, why in (
        (f"{entry}\n{entry}\n", "line 2: .* has an entry for this already"),
        (f"{entry}\n\n", "line 2: not JSON"),
        ("[]\n", "line 1: it is no JSON object"),
        ('{"rule": 1, "rule": 2}\n', "line 1: it names a field twice"),
    ):
        case.list.write_text(text)
        with pytest.raises(entries.EntriesError, match=why):
            entries.load_entries(case.root)
    case.list.write_bytes(b"\xff\n")
    with pytest.raises(entries.EntriesError, match="no UTF-8"):
        entries.load_entries(case.root)
    case.list.unlink()
    case.list.symlink_to(case.folder / "elsewhere")
    with pytest.raises(entries.EntriesError, match="is no file"):
        entries.load_entries(case.root)


# --- with the composer and the engine ----------------------------------------------


def test_the_engine_an_entry_for_a_built_program(
    tmp_path: Path, real_program_tools
) -> None:
    case = Case(tmp_path)
    tools = real_program_tools.composer, real_program_tools.program_engine
    case.tools = ["--composer", tools[0], "--engine", tools[1]]
    _file(case.root, "root", _made("out", "part + asked", YEAR[0]), imports=["page"])
    limit = _made("part", 19, "1990-01-01")
    _file(case.root, "page", limit)
    page = case.root / "us-xx" / "policies" / "manual" / "page.yaml"
    head = {"source_verification": {"corpus_citation_path": ROOT}}
    page.write_text(yaml.safe_dump(yaml.safe_load(page.read_text()) | {"module": head}))
    spec = {"program": "us-xx/relief", "period": "2027-01", "outputs": ["out"]}
    spec["scope"] = {"state": ["policies/manual/root"]}
    case.file.write_text(yaml.safe_dump(spec))
    entry = case.enter()
    assert (entry["rule"], entry["began_on"]) == (f"{PAGES}/page#part", "1990-01-01")
    assert case.check() == 0
    assert case.propose() == []
    page.write_text(page.read_text().replace("19", "20", 1))
    assert case.check() == 1
