"""Which older amounts go on, because two readers say so.

Made-up files, laws and models' answers. Each test takes one way in which an amount
that is no longer this year's could go on, or one in which a good entry would be lost.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest

from axiom_encode import program_amounts as amounts
from axiom_encode import program_entries as entries
from axiom_encode.corpus_resolver import CorpusSourceNotFoundError
from axiom_encode.program_facts import load_facts
from axiom_encode.program_slots import load_closure
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_corpus_resolver import _release, _scope, _write_rows, _write_selector
from tests.test_program_amounts import _levy
from tests.test_program_assemble_joins import MANUAL, Program, _since, _usd
from tests.test_program_years import FIRST, SECOND, _declare

YEAR = ("2027-01-01", "2027-12-31")
LIMIT = "has not attained the age of 19"
RISES = "increased by a cost-of-living adjustment"
PAGE = f"(a) A child is a person who {LIMIT}. (b) The amount is $2,200, {RISES}."
PLAIN = f"(a) A child is a person who {LIMIT}."
ROOT = "us-xx/manual/root"
ONE, OTHER = "claude-opus-5-6", "gpt-6.3-astra"


class Laws(dict):
    """Stored texts by citation path."""

    def __call__(self, path: str) -> str:
        if path not in self:
            raise CorpusSourceNotFoundError(f"no text for {path}")
        return self[path]


def _proven(rule: dict, *quotes: str, path: str = ROOT) -> dict:
    """The rule with a proof of its first version."""

    atoms = [
        {
            "path": "versions[0].formula",
            "kind": "amount",
            "source": {"corpus_citation_path": path, "excerpt": quote},
        }
        for quote in quotes
    ]
    return {**rule, "metadata": {"proof": {"atoms": atoms}}}


class Case:
    """A program whose answer reads one age limit, and what two readers do with it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.program = Program(folder)
        self.laws = Laws({ROOT: PLAIN})
        self.corpus: list = ["--corpus", folder]
        self.limit = _proven(_levy("limit", ("19", "1990-01-01")), LIMIT)
        self.out = _usd("out", "limit * asked")
        self.write()

    @property
    def root(self) -> Path:
        return self.program.root

    @property
    def list(self) -> Path:
        return self.root.joinpath(*entries.ENTRIES_FILE)

    def write(self, *more: dict, **file) -> None:
        self.program.file("root", self.out, self.limit, *more, **file)
        self.program.map()

    def run(self, command: str, *options) -> int:
        return entries.run_entries(
            [command, *map(str, options)], self.laws if command != "join" else None
        )

    def propose(self, days=YEAR) -> list[dict]:
        folder = self.folder / f"proposal-{len(list(self.folder.iterdir()))}"
        options = ["--root", self.root, *self.corpus, "--out", folder]
        options += [
            "--slot-map",
            self.program.slots,
            "--from",
            days[0],
            "--to",
            days[1],
        ]
        assert self.run("propose", *options) == 0
        self.proposal = folder / "proposal.jsonl"
        return _read(self.proposal)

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
                    "words": LIMIT,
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
        return self.run("check", "--root", self.root, *self.corpus)

    def open(self, days=YEAR) -> dict[str, str]:
        """The older amounts without an entry that holds, and why."""

        _, outputs, result, years = amounts._read_slot_map(
            self.root, self.program.slots
        )
        facts = load_facts(self.root)
        found = amounts.older_amounts(outputs, result, years, facts, *days)
        listed = entries.load_entries(self.root)
        sources = entries.read_sources(self.root, listed.values(), found, self.laws)
        missing = entries.without_an_entry(found, listed, sources, days[1])
        return {item.rule.name: why for item, why in missing}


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
def case(tmp_path: Path) -> Case:
    return Case(tmp_path)


# --- from the proposal to an amount that goes on -----------------------------------


def test_two_readers_agree_and_the_amount_goes_on(case: Case, capsys) -> None:
    assert case.open() == {"limit": "no entry"}
    [line] = case.propose()
    assert line["rule"] == f"{MANUAL}/root#limit"
    assert line["about"]["numbers"] == ["19"]
    [text] = line["texts"]
    assert text["citation_path"] == ROOT
    read = case.proposal.with_name(f"{text['text_sha256']}.txt")
    assert read.read_text() == PLAIN

    assert case.join(case.readings()) == 0
    [entry] = _read(case.joined)
    assert set(entry) == {*entries._GIVEN, "reading", "readers"}
    assert [reader["model"] for reader in entry["readers"]] == [ONE, OTHER]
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
        ({"reading": "base"}, "the readers differ: base and fixed"),
        ({"reading": ""}, "the readers differ"),
        ({"last_day": "2028-12-31"}, "the readers differ"),
        ({"reader": {"adjusts": RISES}}, "only one reader found words that adjust"),
        ({"reader": {"model": "claude-sonnet-5"}}, "models of one company, anthropic"),
        ({"reader": {"model": "somebody"}}, "whose model is 'somebody'"),
        ({"reader": {"model": ""}}, "model is no text"),
        ({"reader": {"read_at": "yesterday"}}, "read_at is no day"),
        ({"reader": {"read_at": "2027-02-30"}}, "read_at is no day"),
        ({"reader": {"words": "age 19"}}, "at least three words"),
        ({"reader": {"adjusts": "no"}}, "at least three words"),
        ({"reader": {"answers": ["a", "b"]}}, "one answer to each hint"),
        ({"rule": f"{MANUAL}/root#out"}, "a reader has left it out"),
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
    paths[1].write_text(paths[1].read_text() * 2)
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
    case.limit["versions"][0]["formula"] = "20"


def _changed_first_day(case: Case) -> None:
    case.limit["versions"][0]["effective_from"] = "1991-01-01"


def _changed_unit(case: Case) -> None:
    case.limit["unit"] = "EUR"


def _changed_proof(case: Case) -> None:
    case.limit = _proven(case.limit, "A child is a person")


def _changed_text(case: Case) -> None:
    case.laws[ROOT] = PLAIN.replace("19", "21")


def _text_gone(case: Case) -> None:
    del case.laws[ROOT]


def _rule_gone(case: Case) -> None:
    case.limit["name"] = "other"
    case.out = _usd("out", "other * asked")


@pytest.mark.parametrize(
    ("change", "why"),
    [
        (_changed_amount, "no version with this hash"),
        (_changed_first_day, "no version with this hash"),
        (_changed_unit, "no version with this hash"),
        (_changed_proof, "no version with this hash"),
        (_changed_text, "a stored text is another one"),
        (_text_gone, "its text can't be read"),
        (_rule_gone, "there is no such rule"),
    ],
)
def test_a_changed_rule_or_text_ends_the_entry(case: Case, capsys, change, why) -> None:
    case.enter()
    assert case.open() == {}
    change(case)
    case.write()
    assert len(case.open()) == 1
    # A void entry is said, and is no error.
    assert case.check() == 0
    assert why in capsys.readouterr().out


def test_an_entry_stays_when_only_other_things_change(case: Case) -> None:
    case.program.file("home", _usd("rent", "7"))
    atom = {"import": {"target": f"{MANUAL}/home", "hash": "sha256:1"}}
    atom |= {"path": "versions[0].formula", "kind": "import"}
    case.limit["metadata"]["proof"]["atoms"].append(atom)
    case.write(imports=("home",))
    case.enter()
    atom["import"]["hash"] = "sha256:2"
    case.limit |= {"source": "the same page", "description": "how old a child may be"}
    case.limit["versions"].append({"effective_from": "2040-01-01", "formula": "18"})
    case.write(_usd("more", "7"), imports=("home",))
    assert case.open() == {}


def test_a_new_yearly_paper_asks_the_readers_again(case: Case, capsys) -> None:
    case.enter()
    case.program.file("table-one", _since(_usd("limit", "19"), *FIRST))
    case.program.file("table-two", _since(_usd("limit", "20"), *SECOND))
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    assert case.check() == 0
    said = capsys.readouterr().out
    assert "there are other hints now: the yearly paper relief-table has a rule" in said


# --- the three readings ------------------------------------------------------------


def test_an_amount_until_a_day(case: Case) -> None:
    ends = "for a year that begins before January 1, 2029"
    case.laws[ROOT] = f"(a) The limit of 19 is in force {ends}."
    case.limit = _proven(case.limit, ends)
    case.write()
    case.propose()
    read = {"words": ends}
    change = {"reading": "until", "last_day": "2028-12-31", "reader": read}
    paths = case.readings(change)
    _write(paths[0], [line | {"reading": "until"} for line in _read(paths[0])])
    lines = _read(paths[0])
    _merge(lines[0], change)
    _write(paths[0], lines)
    assert case.join(paths) == 0
    case.list.write_text(case.joined.read_text())
    assert case.open(("2028-01-01", "2028-12-31")) == {}
    later = {"limit": "its entry ends on 2028-12-31"}
    assert case.open(("2029-01-01", "2029-12-31")) == later
    # A year of which a part comes after the last day isn't covered.
    assert case.open(("2028-10-01", "2029-09-30")) == later


def _base(case: Case) -> int:
    """An amount from which another rule works out this year's amount."""

    case.laws[ROOT] = PAGE
    case.limit = _proven(_levy("start", ("2200", "2018-01-01")), "The amount is $2,200")
    case.out = _usd("out", "raised * asked")
    case.write(_usd("raised", "start * asked"))
    case.propose()
    read = {"words": "The amount is $2,200", "adjusts": RISES}
    change = {"reading": "base", "reader": read}
    paths = case.readings(change)
    lines = _read(paths[0])
    for line in lines:
        _merge(line, change)
    _write(paths[0], lines)
    return case.join(paths)


def test_a_base_is_for_the_rule_that_works_out_the_increase(case: Case) -> None:
    assert _base(case) == 0
    [entry] = _read(case.joined)
    assert entry["read_by"]["rule"] == f"{MANUAL}/root#raised"
    case.list.write_text(case.joined.read_text())
    assert case.open() == {}
    assert case.check() == 0

    # Somebody else reads the amount without the increase.
    case.out = _usd("out", "raised * asked + start")
    case.write(_usd("raised", "start * asked"))
    [why] = case.open().values()
    assert why.endswith(f"but {MANUAL}/root#out reads it")
    # The rule reads it still, but no longer increases it.
    case.out = _usd("out", "raised * asked")
    case.write(_usd("raised", "start"))
    [why] = case.open().values()
    assert why == f"{MANUAL}/root#raised is another rule now"


def test_the_rule_that_reads_a_base_may_stand_in_another_file(case: Case) -> None:
    case.laws[ROOT] = PAGE
    case.program.file("start", _proven(_levy("start", ("2200", "2018-01-01")), RISES))
    case.program.file("raise", _usd("raised", "start * asked"), imports=("start",))
    case.out = _usd("out", "raised * asked")
    case.write(imports=("raise",))
    [line] = case.propose()
    by, answers = line["about"]["read_by"], line["about"]["read_by_an_answer"]
    assert ([item["rule"] for item in by], answers) == ([f"{MANUAL}/raise#raised"], [])


@pytest.mark.parametrize("again", ["another rule", "an answer"])
def test_no_base_if_something_else_reads_the_amount(case: Case, capsys, again) -> None:
    case.laws[ROOT] = PAGE
    start = _since(_usd("start", "2200"), "2018-01-01")
    case.limit = _proven(start, "The amount is $2,200")
    case.out = _usd("out", "raised * asked" + " + start" * (again == "another rule"))
    case.write(_usd("raised", "start * asked"))
    if again == "an answer":
        case.program.map(outputs=("out", "start"))
    [line] = case.propose()
    by, answers = line["about"]["read_by"], line["about"]["read_by_an_answer"]
    assert [len(by), answers] == (
        [2, []] if again == "another rule" else [1, ["the answer start"]]
    )
    change = {"reading": "base", "reader": {"adjusts": RISES}}
    paths = case.readings(change)
    lines = _read(paths[0])
    _merge(lines[0], change)
    _write(paths[0], lines)
    assert case.join(paths) == 1
    assert "a base is for one rule only" in capsys.readouterr().out


def test_a_base_needs_the_words_that_increase_it(case: Case, capsys) -> None:
    case.propose()
    change = {"reading": "base"}
    paths = case.readings(change)
    lines = _read(paths[0])
    _merge(lines[0], change)
    _write(paths[0], lines)
    assert case.join(paths) == 1
    assert "a base needs the words that increase it" in capsys.readouterr().out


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


def test_words_of_the_proof_that_the_text_lacks(case: Case) -> None:
    case.limit = _proven(case.limit, "the age limit\ntable", "A child  is a person", "")
    case.write()
    assert _hints(case) == [
        "the text doesn't have the proof's words 'the age limit table'"
    ]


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
    ],
)
def test_a_yearly_paper_is_a_hint(case: Case, name, first, second, hints) -> None:
    case.program.file("table-one", _since(_usd(name, first), *FIRST))
    case.program.file("table-two", _since(_usd(name, second), *SECOND))
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    assert _hints(case) == [f"the yearly paper relief-table {hint}" for hint in hints]


def test_a_number_of_another_kind_is_no_hint(case: Case) -> None:
    for name, days, share in (("one", FIRST, "19"), ("two", SECOND, "20")):
        rate = _since(_usd("part", share), *days)
        case.program.file(f"table-{name}", {**rate, "dtype": "Rate", "unit": None})
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    assert _hints(case) == []


def test_a_table_of_a_paper_is_compared_by_cell(case: Case) -> None:
    tables = []
    for days, cells in ((FIRST, {1: 19, 2: 7}), (SECOND, {1: 20, 2: 7})):
        table = _since(_usd("part", "0"), *days)
        del table["versions"][0]["formula"]
        table["versions"][0]["values"] = cells
        tables.append(table)
    case.program.file("table-one", tables[0])
    case.program.file("table-two", tables[1])
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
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
    case.limit = _proven(_levy("limit", ("19", "1990-01-01")), LIMIT, path=path)
    case.write()
    case.laws = Laws({section: PLAIN})
    assert case.propose()[0]["texts"][0]["citation_path"] == section


def test_the_texts_are_those_of_the_pinned_release(case: Case, capsys) -> None:
    corpus, version = case.folder / "corpus", "2026-01-02-title-26"
    _write_selector(corpus, [_scope(version)])
    _write_rows(corpus, version, [{"citation_path": "us/statute/26/9", "body": PLAIN}])
    release = _release(corpus)
    gaps = case.root / "known-validation-gaps.yaml"
    gaps.write_text("{}\n")
    (case.root / ".axiom" / "toolchain.toml").write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{release.name}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        "validation_waiver_set_sha256 = "
        f'"{hashlib.sha256(gaps.read_bytes()).hexdigest()}"\n'
    )
    path = "us/statute/26/9/a"
    case.limit = _proven(_levy("limit", ("19", "1990-01-01")), LIMIT, path=path)
    case.write()
    case.laws = None
    case.corpus = ["--corpus", corpus]
    case.corpus += ["--corpus-release-public-key", TEST_RELEASE_PUBLIC_KEY]
    entry = case.enter()
    text = {"citation_path": "us/statute/26/9"}
    text["text_sha256"] = hashlib.sha256(PLAIN.encode()).hexdigest()
    assert entry["texts"] == [text]
    assert case.check() == 0

    case.corpus[-1] = base64.b64encode(b"o" * 32).decode()
    capsys.readouterr()
    assert case.check() == 2
    assert "programs entries: " in capsys.readouterr().err


def test_a_version_without_a_proof_has_the_text_of_its_file(case: Case) -> None:
    del case.limit["metadata"]
    case.write()
    assert case.propose()[0]["texts"][0]["citation_path"] == ROOT


def test_what_can_have_no_entry_is_said(case: Case, capsys) -> None:
    case.laws.clear()
    assert case.propose() == []
    said = capsys.readouterr().out
    assert "no entry possible" in said and "its text can't be read" in said
    del case.limit["versions"]
    case.write()
    assert case.propose() == []
    assert "a rule without versions can't have an entry" in capsys.readouterr().out


def test_joined_years_have_no_entry_for_their_one_rule(case: Case, capsys) -> None:
    case.limit = _levy("unused", ("7", "2018-01-01"))
    case.out = _usd("out", "part")
    case.write(imports=("table-one",))
    case.program.file("table-one", _since(_usd("part", "12"), *FIRST))
    case.program.file("table-two", _since(_usd("part", "13"), SECOND[0]))
    _declare(case.root, (FIRST, ["table-one"]), (SECOND, ["table-two"]))
    days = ("2028-10-01", "2029-09-30")
    if case.open(days):
        assert set(case.open(days)) == {"part"}


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"words": "has not attained the age of 18"}, f"the words of {ONE}"),
        ({"adjusts": "raised by the price index"}, f"the adjusts of {ONE}"),
    ],
)
def test_words_that_the_law_does_not_have(case: Case, capsys, change, why) -> None:
    entry = case.enter()
    entry["readers"][0] |= change
    if "adjusts" in change:
        entry["readers"][1] |= {"adjusts": LIMIT}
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
        ({"reading": "base", "read_by": "x"}, "read_by needs rule and rule_sha256"),
        ({"rule": "limit"}, "is no rule's address"),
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


def test_the_hash_of_a_rule_covers_each_version(case: Case) -> None:
    def sha256(*versions, **extra) -> str:
        rule = {**_levy("limit", *versions), **extra}
        case.program.file("other", rule)
        [found] = load_closure(case.root, [f"{MANUAL}/other"])[f"{MANUAL}/other"].rules
        return entries.rule_sha256(found)

    one, two = ("19", "1990-01-01"), ("20", "2020-01-01")
    assert (
        len({sha256(one), sha256(two), sha256(one, two), sha256(one, unit="EUR")}) == 4
    )
    assert sha256(one) == sha256(one, description="how old")
