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
ROOT = "us-xx/manual/root"
ONE, OTHER = "claude-opus-5-6", "gpt-6.3-astra"


def _quoted(quote: str, path: str = ROOT) -> dict[str, str]:
    return {"citation_path": path, "quote": quote}


class Laws(dict):
    """Stored texts by citation path."""

    def __call__(self, path: str) -> str:
        if path not in self:
            raise CorpusSourceNotFoundError(f"no text for {path}")
        return self[path]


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

    def page(self, name: str, *laws: str, rules=(), **module) -> None:
        """A rule file. Its head names the stored law, and only that is read of it."""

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
                    "answers": ["not this limit" for _ in line["hints"]],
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
        missing = entries.without_an_entry(program, found, listed, sources, days[1])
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
    [text] = line["texts"]
    assert text["citation_path"] == ROOT
    read = case.proposal.with_name(f"{text['text_sha256']}.txt")
    assert read.read_text() == PLAIN

    assert case.join(case.readings()) == 0
    [entry] = _read(case.joined)
    assert set(entry) == {*entries._GIVEN, "reading", "readers"}
    assert [reader["model"] for reader in entry["readers"]] == [ONE, OTHER]
    case.list.parent.mkdir(parents=True)
    case.list.write_text(case.joined.read_text())
    assert case.open() == {}
    assert case.check() == 0
    assert case.propose() == []
    # Another program, and a later year, use the same entry.
    assert case.open(("2031-01-01", "2031-12-31")) == {}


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
        ({"reader": {"answers": ["a", "b"]}}, "one answer to each hint"),
        ({"rule": f"{PAGES}/page#out"}, "a reader has left it out"),
        ({"hints": ["nothing"]}, "changed what the script gives"),
        ({"texts": []}, "changed what the script gives"),
        ({"about": {"numbers": ["20"]}}, "changed what the script gives"),
    ],
)
def test_no_entry_without_two_equal_readings(case: Case, capsys, change, why) -> None:
    case.propose()
    assert case.join(case.readings(change)) == 1
    assert _read(case.joined) == []
    assert why in capsys.readouterr().out


def test_every_hint_needs_an_answer_of_each_reader(case: Case, capsys) -> None:
    case.laws[ROOT] = PAGE
    [line] = case.propose()
    assert line["hints"] == ["the text says 'cost of living'", "the text says 'adjust'"]
    assert case.join(case.readings({"reader": {"answers": ["not this one", " "]}})) == 1
    assert "an answer is no text" in capsys.readouterr().out
    assert case.join(case.readings()) == 0


def test_a_file_of_a_reader_has_the_form_of_the_proposal(case: Case, capsys) -> None:
    case.propose()
    paths = case.readings()
    assert case.join(paths[:1]) == 2
    good = paths[1].read_text()
    [line] = _read(paths[1])
    for change in ({"last_day": None}, {"reading": ["fixed"]}, {"reader": "me"}):
        _write(paths[1], [line | change])
        assert case.join(paths) == 2
        assert "line 1: " in capsys.readouterr().err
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
    case.laws["us-xx/manual/other"] = PLAIN
    case.page("page", "us-xx/manual/other")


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
        (_changed_amount, "no program has a version with this hash"),
        (_changed_first_day, "no program has a version with this hash"),
        (_changed_unit, "no program has a version with this hash"),
        (_changed_table, "no program has a version with this hash"),
        (_other_address, "no program has it"),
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
    case.page("page", ROOT, rules=[{"name": "limit", "note": 5}], summary="More.")
    assert case.open() == {}
    assert case.check() == 0


def test_a_new_yearly_paper_asks_the_readers_again(case: Case, capsys) -> None:
    case.enter()
    _paper(case, "limit", "19", "20")
    assert case.check() == 1
    said = capsys.readouterr().err
    assert "there are other hints now: the yearly paper relief-table has a rule" in said


# --- the three readings ------------------------------------------------------------


def test_an_amount_until_a_day(case: Case) -> None:
    ends = "for a year that begins before January 1, 2029"
    case.laws[ROOT] = f"(a) The limit of 19 is in force {ends}."
    case.propose()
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
    read = {"words": _quoted(""), "adjusts": "", "answers": []}
    read |= {"why": "1 stands for a joint return"} | reader
    return case.join(case.agree({"reading": "code", "reader": read}))


def _status(code: int) -> dict:
    return _is_it(_asked("status"), "eq", _is(code))


OF_AGE = _is_it(_asked("age"), "gte", _is(65))


def test_the_keys_that_a_match_repeats_are_codes_too(case: Case) -> None:
    none_fits = {"kind": "no_match", "subject": _asked("status"), "patterns": [_is(1)]}
    assert _coded(case, _if(_status(1), _asked("c"), none_fits)) == 0


def test_a_code_is_no_amount_and_says_why(case: Case) -> None:
    case.more = [_parameter("rows", ({3: 5}, YEAR[0]), indexed_by="size")]
    assert _coded(case, _all("or", _status(1), _status(4), _row("rows", 3))) == 0
    [entry] = _read(case.joined)
    assert set(entry["readers"][0]) == {"model", "read_at", "why"}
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
        {"model": reader["model"], "read_at": reader["read_at"], "why": "only a code"}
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
        ({"why": "a code"}, "why needs three words"),
        ({"words": _quoted(LIMIT)}, "words doesn't belong to code"),
    ],
)
def test_a_code_has_a_reason_and_no_quotation(case: Case, capsys, reader, why) -> None:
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
    assert case.propose()[0]["hints"] == []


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


# --- the hints ---------------------------------------------------------------------


def _hints(case: Case) -> list[str]:
    return case.propose()[0]["hints"]


@pytest.mark.parametrize(
    ("words", "hint"),
    [
        ("adjusted for inflation", "the text says 'inflation'"),
        ("a cost of living increase", "the text says 'cost of living'"),
        ("the Consumer Price Index", "the text says 'price index'"),
        ("shall be indexed", "the text says 'indexed'"),
        ("is adjusted annually", "the text says 'adjust'"),
        ("applied by substituting", "the text says 'substituting'"),
        ("in 2021 only", "the text names the years 2021"),
        ("before January 1, 2029. After 2025", "the text names the years 2025, 2029"),
    ],
)
def test_words_that_may_change_an_amount(case: Case, words: str, hint: str) -> None:
    case.laws[ROOT] = f"{PLAIN} {words}."
    assert hint in _hints(case)


@pytest.mark.parametrize(
    "words",
    [
        "adjusted gross income",
        "$2,021 or 2,021 or 1.2021",
        "Act of 1975",
        "section 12021",
    ],
)
def test_words_that_say_nothing_about_the_amount(case: Case, words: str) -> None:
    case.laws[ROOT] = f"{PLAIN} {words}"
    assert _hints(case) == []


@pytest.mark.parametrize(
    ("number", "text", "hints"),
    [
        (2200, "The amount is $2,200.", []),
        (2200, "The amount is $22,000 or $2,2.", ["the text doesn't print 2200"]),
        (0.075, "The share is 7.5 percent.", []),
        (-3, "Take away 3 of them.", []),
        (0.5, "The share is one half.", ["the text doesn't print 0.5"]),
    ],
)
def test_a_number_that_the_text_does_not_print(case, number, text, hints) -> None:
    case.limit = _parameter("limit", (number, "1990-01-01"))
    case.laws[ROOT] = text
    assert _hints(case) == hints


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
    ],
)
def test_a_quotation_has_whole_words_and_numbers(text, quote, there) -> None:
    assert entries._has(text, quote) is there


def _paper(case: Case, name: str, first, second, unit=None) -> None:
    """A document of two years, with one rule of a name in both."""

    for page, says, days in (("one", first, FIRST), ("two", second, SECOND)):
        said = {"values": says} if isinstance(says, dict) else {"formula": says}
        rule = {"name": name, "unit": unit, "versions": [said]}
        case.page(f"table-{page}", ROOT, rules=[rule])
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))


@pytest.mark.parametrize(
    ("name", "first", "second", "hints"),
    [
        ("limit", "7", "8", ["has a rule of this name and changes it"]),
        ("limit", "7", "7", ["has a rule of this name and states it"]),
        ("part", "19", "20", ["also states 19 and changes it"]),
        ("part", "1_9.0", "20", ["also states 19 and changes it"]),
        # The amount was last year's, and now it's nothing.
        ("part", "19", "0", ["also states 19 and changes it"]),
        ("part", "19", "19", []),
        ("part", "7", "8", []),
        ("part", "min(1,19)", "min(1,20)", ["also states 19 and changes it"]),
    ],
)
def test_a_yearly_paper_is_a_hint(case: Case, name, first, second, hints) -> None:
    _paper(case, name, first, second)
    assert _hints(case) == [f"the yearly paper relief-table {hint}" for hint in hints]


def test_a_code_is_compared_with_no_amount(case: Case) -> None:
    case.out = _derived(
        "out", (_if(_status(19), _asked("a"), _asked("b")), "2018-01-01")
    )
    case.laws[ROOT] = "A joint return."
    _paper(case, "part", "19", "20")
    assert _hints(case) == []


def test_a_number_of_another_unit_is_no_hint(case: Case) -> None:
    _paper(case, "part", "19", "20", unit="USD")
    assert _hints(case) == []


@pytest.mark.parametrize("later", [{1: 20, 2: 7}, {1: 7, 2: 19}])
def test_a_table_of_a_paper_is_compared_row_by_row(case: Case, later: dict) -> None:
    _paper(case, "part", {1: 19, 2: 7}, later)
    assert _hints(case) == [
        "the yearly paper relief-table also states 19 and changes it"
    ]


# --- the stored text ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "section"),
    [
        ("us/statute/26/55/d/4", "us/statute/26/55"),
        ("us/statute/26/55", "us/statute/26/55"),
        ("us/regulation/7/999/10/e/1", "us/regulation/7/999/10"),
        ("us-xx/manual/agency/page-7", "us-xx/manual/agency/page-7"),
        ("us/guidance/agency/memo/page-7", "us/guidance/agency/memo/page-7"),
    ],
)
def test_the_whole_section_is_read(case: Case, path: str, section: str) -> None:
    case.page("page", path)
    case.laws = Laws({section: PLAIN})
    assert case.propose()[0]["texts"][0]["citation_path"] == section


def test_a_file_with_several_laws_has_the_texts_of_all(case: Case) -> None:
    other = "us-xx/manual/other"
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
        (["us-xx/manual/gone"], "its text can't be read"),
    ],
)
def test_an_address_without_a_law_has_no_entry(case: Case, capsys, laws, why) -> None:
    case.page("page", *laws)
    assert case.given() == (1, [])
    said = f"no entry possible: {PAGES}/page#limit: {why}"
    assert said in capsys.readouterr().out


def test_a_rule_of_the_program_itself_has_no_entry(case: Case, capsys) -> None:
    case.out = _derived("out", (_is(221), "2018-01-01"), id=None)
    assert case.given() == (1, [])
    said = "no entry possible: out: it's a rule of the program file, without an address"
    assert said in capsys.readouterr().out


def test_a_later_paper_has_no_entry_under_the_first_address(case: Case, capsys) -> None:
    # The joined rule has the address of the first year's file for both years.
    case.page("table-one", ROOT)
    case.page("table-two", "us-xx/manual/next")
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    both = _parameter("limit", (19, *FIRST), (21, SECOND[0]))
    case.limit = both | {"id": f"{MANUAL}/table-one#limit"}
    case.out["versions"][0]["effective_from"] = FIRST[0]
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
        ({"hints": None}, "a fixed entry has exactly"),
        ({"last_day": "2028-12-31"}, "a fixed entry has exactly"),
        ({"reading": "until", "last_day": "soon"}, "last_day is no day"),
        ({"reading": "until", "last_day": "9999-12-31"}, "a real last day"),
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
        ({"hints": "none"}, "hints is no list"),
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
