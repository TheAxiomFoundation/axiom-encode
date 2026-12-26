"""Until when an assembled program answers: no amount of this year in the next one.

Made-up law, made-up papers. ``statutes/9`` is a title of law, and the levy office
prints the yearly amounts. Each test takes one way in which an old amount could go
on, and expects the last day and its reason.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode import program_last_days as ld
from axiom_encode.dated_rule_join import SERIES_PATH, DatedRuleJoinError
from axiom_encode.program_year_join import stage_joined_checkout
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.test_program_assemble import _module, write_facts
from tests.test_program_assemble_check import COMMIT, _check_all_tree
from tests.test_program_assemble_joins import (
    FACTS,
    PROGRAM_FILE,
    Program,
    _since,
    _usd,
)
from tests.test_program_years import _declare as declare

LAW = "us-xx:statutes/9/24"
OFFICE = "us-xx:policies/levy-office"
THIS, NEXT = f"{OFFICE}/tables-2026", f"{OFFICE}/tables-2027"
Y2020, Y2025, Y2026, Y2027 = (
    (f"{year}-01-01", f"{year}-12-31") for year in (2020, 2025, 2026, 2027)
)
COPIED = (
    f"Has 2200 in its own text. {THIS}#credit is 2200 until December 31, 2026, and it "
    "is 2300 after that. Nothing gives this rule the new amount."
)


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


class Levy(Program):
    """A program whose answer rests on the law page 9/24."""

    def put(self, target: str, *rules: dict, imports=()) -> Path:
        path = self.root / f"{target.replace(':', '/', 1)}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        page = target.replace(":", "/", 1)
        payload = _module(page, list(rules), imports=list(imports))
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        write_facts(self.root, FACTS, self.lists())
        return path

    def ask(self, period: str = "2026-01", **extra) -> None:
        self.map(period=period, **{"roots": (), "pool": ["us-xx:statutes/9"], **extra})
        slots = yaml.safe_load(self.slots.read_text())
        self.slots.write_text(yaml.safe_dump({**slots, "roots": [LAW]}))

    def record(self) -> dict:
        result = self.assemble()
        assert result.refusals == []
        return json.loads(result.record)

    def stops(self) -> dict[str, tuple[str, str]]:
        """Rule name -> last day and reason, for the file of the law or a paper."""

        return {
            stop["rule"].rpartition("#")[2]: (stop["last_day"], stop["reason"])
            for stop in self.assemble().report["stops"]
        }


def _amount(name: str, amount: str, *days: str) -> dict:
    return _since(_usd(name, amount, kind="parameter"), *(days or Y2026[:1]))


def _table(name: str, cells: dict, *days: str) -> dict:
    rule = _amount(name, "0", *days)
    del rule["versions"][0]["formula"]
    rule["versions"][0]["values"] = cells
    return rule | {"indexed_by": "size"}


@pytest.fixture
def levy(tmp_path: Path) -> Levy:
    """The law has 2,200 since 2018. The office prints 2,200 for 2026, then 2,300."""

    made = Levy(tmp_path)
    made.put(
        LAW,
        _amount("child_amount", "2200", "2018-01-01"),
        _since(_usd("out", "child_amount + asked"), "2018-01-01"),
    )
    made.put(THIS, _amount("credit", "2200", Y2026[0]))
    made.put(NEXT, _amount("credit", "2300", *Y2027))
    # Another section of the title reads the office's papers. The law page doesn't.
    made.put("us-xx:statutes/9/1", _usd("rate", "credit"), imports=[f"{THIS}#credit"])
    made.ask()
    return made


# --- a copy in a page of law --------------------------------------------------------


def test_a_program_of_this_year_ends_with_the_year(levy: Levy) -> None:
    # Nobody declared the two papers, and the slot map doesn't name them.
    assert levy.record() == {
        "format": "axiom-encode/program-last-days/v1",
        "program": PROGRAM_FILE,
        "answers": {
            "answer_out": {
                "from": "2018-01-01",
                "until": "2026-12-31",
                "because": {f"{LAW}#child_amount": COPIED},
            }
        },
        "stops": [
            {
                "rule": f"{LAW}#child_amount",
                "last_day": "2026-12-31",
                "amounts": ["2200"],
                "reason": COPIED,
            }
        ],
    }
    report = levy.assemble().report
    assert report["compared_with"] == [OFFICE]


def test_a_program_of_next_year_is_refused(levy: Levy) -> None:
    levy.ask("2027-01")
    assert levy.reasons() == [
        f"rule child_amount: {LAW}#child_amount ended on 2026-12-31 ({COPIED}), and the "
        "program begins on 2027-01-01"
    ]


@pytest.mark.parametrize(
    "formula",
    ["min(asked, 2200)", "match size:\n  1 => 2_200\n  2 => asked", "asked - 2200.00"],
)
def test_an_amount_inside_a_formula_counts(levy: Levy, formula: str) -> None:
    levy.put(LAW, _since(_usd("out", formula), "2018-01-01"))
    assert levy.stops()["out"][0] == "2026-12-31"


@pytest.mark.parametrize(
    ("amounts", "last"),
    [
        # An amount that no paper changes goes on.
        ({Y2026: "2200", Y2027: "2200"}, "2027-12-31"),
        ({Y2026: "2200"}, None),
        # One that is known to change needs a later paper.
        ({Y2025: "2000", Y2026: "2200"}, "2026-12-31"),
        # It ended long ago, and nothing says what it was after that.
        ({Y2020: "2200", Y2027: "2300"}, "2020-12-31"),
    ],
)
def test_how_long_a_copy_holds(levy: Levy, amounts: dict, last: str | None) -> None:
    for path in (levy.root / "us-xx/policies/levy-office").iterdir():
        path.unlink()
    for days, amount in amounts.items():
        levy.put(f"{OFFICE}/tables-{days[0][:4]}", _amount("credit", amount, *days))
    if last == "2027-12-31":
        # The same amount twice isn't known to change either.
        assert levy.stops() == {}
        levy.put(f"{OFFICE}/tables-2025", _amount("credit", "2000", *Y2025))
    found = {name: day for name, (day, _) in levy.stops().items()}
    assert found == ({"child_amount": last} if last else {})


def test_a_table_is_a_copy_when_half_of_it_is_equal(levy: Levy) -> None:
    old, new = {1: 100, 2: 210, 3: 320, 4: 430}, {1: 110, 2: 220, 3: 330, 4: 440}
    levy.put(THIS, _table("grant", old, Y2026[0]))
    levy.put(NEXT, _table("grant", new, *Y2027))
    for cells, stops in (
        (old, True),
        ({1: 100, 2: 210, 3: 7, 4: 8}, True),
        # One equal cell, or two of six, is chance.
        ({1: 100, 2: 6, 3: 7, 4: 8}, False),
        ({1: 100, 2: 210, 3: 7, 4: 8, 5: 9, 6: 10}, False),
    ):
        levy.put(LAW, _table("mine", cells, "2018-01-01"), _usd("out", "mine[1]"))
        assert ("mine" in levy.stops()) is stops, cells
    # Nor is one cell a copy of a single amount, or a single amount one of a cell.
    levy.put(LAW, _table("mine", {1: 2200, 2: 6}, "2018-01-01"), _usd("out", "mine[1]"))
    levy.put(f"{OFFICE}/one-2026", _amount("credit", "2200", Y2026[0]))
    levy.put(f"{OFFICE}/one-2027", _amount("credit", "2300", Y2027[0]))
    assert levy.stops() == {}
    levy.put(LAW, _amount("child_amount", "210"), _usd("out", "child_amount"))
    assert levy.stops() == {}


def test_only_a_publisher_that_the_title_knows_is_compared(levy: Levy) -> None:
    levy.put("us-xx:statutes/9/1", _usd("rate", "asked"))
    assert levy.stops() == {}
    assert levy.assemble().report["compared_with"] == []
    # The program itself loads a paper of the office, through another title.
    levy.put(f"{OFFICE}/forms", _amount("form_fee", "5", "2018-01-01"))
    title = "us-xx:statutes/8/1"
    levy.put(title, _usd("fee", "form_fee"), imports=[f"{OFFICE}/forms#form_fee"])
    levy.put(
        LAW,
        _amount("child_amount", "2200", "2018-01-01"),
        _usd("out", "child_amount + fee"),
        imports=[f"{title}#fee"],
    )
    levy.ask(pool=["us-xx:statutes", "us-xx:policies"])
    assert set(levy.stops()) == {"child_amount"}


def test_an_older_version_does_not_come_back(levy: Levy) -> None:
    rule = _amount("child_amount", "2000", "2015-01-01")
    rule["versions"].append({"effective_from": "2018-01-01", "formula": "2200"})
    levy.put(LAW, rule, _since(_usd("out", "child_amount"), "2015-01-01"))
    assert levy.record()["answers"]["answer_out"]["until"] == "2026-12-31"
    levy.ask("2027-01")
    assert "ended on 2026-12-31" in levy.reasons()[0]
    stop = {"rule": f"{LAW}#child_amount", "last_day": "2026-12-31"}
    [ended] = ld.end_versions({"rules": [rule]}, [stop])["rules"]
    assert [v["effective_to"] for v in ended["versions"]] == ["2026-12-31"] * 2


# --- the paper itself ---------------------------------------------------------------


def _reads_the_paper(levy: Levy, *more: dict) -> None:
    levy.put(LAW, _usd("out", "credit + asked"), *more, imports=[f"{THIS}#credit"])
    levy.ask(pool=["us-xx:statutes/9", "us-xx:policies"])


def test_a_paper_ends_where_the_next_one_begins(levy: Levy) -> None:
    _reads_the_paper(levy)
    assert levy.stops() == {
        "credit": (
            "2026-12-31",
            f"{NEXT} gives this amount anew from January 1, 2027 on, and no series in "
            ".axiom/dated-rule-series.json declares the two as years of one document.",
        )
    }


def test_two_papers_with_one_name_are_not_always_two_years(levy: Levy) -> None:
    # Another manual of the office calls something else a credit.
    (levy.root / f"{NEXT.replace(':', '/', 1)}.yaml").unlink()
    levy.put(f"{OFFICE}/other/manual", _amount("credit", "90", "2026-07-01"))
    levy.put(
        f"{OFFICE}/share", _since(_usd("credit", "0.5"), Y2027[0]) | {"dtype": "Rate"}
    )
    _reads_the_paper(levy)
    assert levy.stops() == {}


def test_a_paper_that_changes_during_the_year_ends_there_for_a_copy(levy: Levy) -> None:
    rule = _amount("credit", "2200", Y2026[0])
    rule["versions"].append({"effective_from": "2026-07-01", "formula": "2250"})
    levy.put(THIS, rule)
    assert levy.stops()["child_amount"][0] == "2026-06-30"


def test_a_paper_ends_with_the_year_of_what_was_printed_with_it(levy: Levy) -> None:
    (levy.root / f"{NEXT.replace(':', '/', 1)}.yaml").unlink()
    _reads_the_paper(levy)
    assert levy.stops() == {}
    levy.put(f"{OFFICE}/other-2026", _amount("limit", "7", *Y2026))
    assert levy.stops() == {
        "credit": (
            "2026-12-31",
            "A yearly paper gives this amount from January 1, 2026 on and names no last "
            "day. Its publisher's limit from the same day holds until December 31, 2026, "
            "and nothing gives this rule a later amount.",
        )
    }


def _declare(levy: Levy, *years: tuple[tuple[str, str], str], **carried) -> None:
    declare(levy.root, *((days, ["x"]) for days, _ in years), **carried)
    path = levy.root / SERIES_PATH
    series = json.loads(path.read_text())
    for period, (_, module) in zip(series["series"][0]["periods"], years, strict=True):
        period["modules"] = [module]
    path.write_text(json.dumps(series))


def test_declared_years_end_with_the_last_declared_day(levy: Levy) -> None:
    levy.put(NEXT, _amount("credit", "2300", Y2027[0]))
    _declare(levy, (Y2026, THIS), (Y2027, NEXT))
    _reads_the_paper(levy)
    day = ("2027-12-31", "The declared years of relief-table end on December 31, 2027.")
    assert levy.stops() == {"credit": day}
    # So does the last declared year alone.
    levy.put(LAW, _usd("out", "credit + asked"), imports=[f"{NEXT}#credit"])
    levy.ask("2027-01", pool=["us-xx:statutes/9", "us-xx:policies"])
    assert levy.stops() == {"credit": day}


def test_an_amount_that_the_next_year_does_not_print_ends(levy: Levy) -> None:
    # The two rules without a later version stay: one has an amount of its own.
    levy.put(
        THIS,
        _amount("credit", "2200", Y2026[0]),
        _amount("cost", "290", Y2026[0]),
        _usd("twice", "credit + credit"),
    )
    said = "The later table doesn't print it."
    _declare(levy, (Y2026, THIS), (Y2027, NEXT), cost=said, twice="It reads credit.")
    _reads_the_paper(levy)
    assert levy.stops() == {
        "cost": (
            "2026-12-31",
            "The next declared year has no amount for this rule. "
            f".axiom/dated-rule-series.json says about it: {said}",
        )
    }


def test_a_file_that_ends_by_itself_needs_no_stop(levy: Levy) -> None:
    levy.put(LAW, _since(_usd("out", "asked"), *Y2026))
    assert levy.record()["stops"] == []
    assert levy.record()["answers"]["answer_out"] == {
        "from": "2026-01-01",
        "until": "2026-12-31",
        "because": {f"{LAW}#out": "Its file has no version after December 31, 2026."},
    }
    levy.put(LAW, _since(_usd("out", "asked"), Y2026[0]))
    assert levy.record()["answers"]["answer_out"]["until"] is None


# --- the record ---------------------------------------------------------------------


def _committed(levy: Levy) -> Path:
    levy.put("us-xx:statutes/9/1", _usd("rate", "credit"), imports=[f"{THIS}#credit"])
    assert levy.check() == []
    return levy.root / ld.record_name(PROGRAM_FILE)


def test_a_program_file_names_its_record(levy: Levy) -> None:
    path = _committed(levy)
    assert path.relative_to(levy.root).as_posix() == (
        ".axiom/composer/last-days/us-xx/relief/fy-2026.json"
    )
    text = (levy.root / PROGRAM_FILE).read_text()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f"# Last days: {ld.record_name(PROGRAM_FILE)}\n" in text
    assert f"# Last days sha256: {digest}\n" in text


def test_the_check_needs_the_very_record(levy: Levy) -> None:
    path = _committed(levy)
    whole = path.read_bytes()
    path.write_bytes(whole.replace(b"2026-12-31", b"2036-12-31"))
    [failure] = levy.checked()
    assert "isn't the one that this program needs" in failure
    assert '-      "until": "2036-12-31",' in failure
    path.unlink()
    [failure] = levy.checked()
    assert failure.startswith("the program has no record of last days")
    elsewhere = levy.root.parent / "record.json"
    elsewhere.write_bytes(whole)
    path.symlink_to(elsewhere)
    assert "is a symlink" in levy.checked()[0]


def test_no_record_stays_without_its_program(tmp_path: Path) -> None:
    root = _check_all_tree(tmp_path)
    assert not any(pa.check_all(root, None).get(f"{ld.RECORDS}/x", []))
    left = root / ld.RECORDS / "us-xx/gone/fy-2026.json"
    left.parent.mkdir(parents=True)
    left.write_text("{}")
    assert pa.check_all(root, None)[left.relative_to(root).as_posix()] == [
        "a record of last days without its slot map "
        "programs/us-xx/gone/fy-2026.slot-map.yaml"
    ]


def test_a_new_paper_makes_the_record_old(levy: Levy) -> None:
    path = levy.root / f"{NEXT.replace(':', '/', 1)}.yaml"
    later = path.read_bytes()
    path.unlink()
    _committed(levy)
    path.write_bytes(later)
    assert any("isn't the one" in failure for failure in levy.checked())


def test_a_program_is_not_written_without_its_record(
    levy: Levy, tmp_path: Path, capsys
) -> None:
    out, record = tmp_path / "out.yaml", tmp_path / "record.json"
    argv = ["assemble", "--root", str(levy.root), "--slot-map", str(levy.slots)]
    argv.append("--dry-run")
    for one in (["--emit", str(out)], ["--emit-record", str(record)]):
        assert pa.run_programs([*argv, *one]) == 2
        assert "is written with its record" in capsys.readouterr().err
    assert not out.exists() and not record.exists()
    inside = ["--emit", str(out), "--emit-record", str(levy.root / "record.json")]
    assert pa.run_programs([*argv, *inside]) == 2
    capsys.readouterr()
    both = ["--emit", str(out), "--emit-record", str(record)]
    assert pa.run_programs([*argv, *both]) == 0
    said = capsys.readouterr().out
    assert "answer_out ends on 2026-12-31" in said
    assert COPIED in said
    assert ld.header_lines(PROGRAM_FILE, record.read_bytes()) in out.read_text()
    # Only a program below programs/ has a place for its record.
    data = yaml.safe_load(levy.slots.read_text())
    levy.slots.write_text(yaml.safe_dump({**data, "program_file": "../decoy.yaml"}))
    assert pa.run_programs([*argv, *both]) == 2
    assert "program_file '../decoy.yaml' isn't below" in capsys.readouterr().err


# --- who builds the program ---------------------------------------------------------


def test_the_staged_files_end_with_the_record(levy: Levy, tmp_path: Path) -> None:
    path = _committed(levy)
    spec = levy.root / PROGRAM_FILE
    staged = stage_joined_checkout(levy.root, spec, tmp_path)
    law = yaml.safe_load((staged.root / "us-xx/statutes/9/24.yaml").read_text())
    [version] = law["rules"][0]["versions"]
    assert version["effective_to"] == "2026-12-31"
    assert "effective_to" not in law["rules"][1]["versions"][0]

    path.unlink()
    with pytest.raises(DatedRuleJoinError, match="without its record of last days"):
        stage_joined_checkout(levy.root, spec, tmp_path)
    # A program that a person wrote has no such record.
    spec.write_text(yaml.safe_dump(yaml.safe_load(spec.read_text())))
    assert stage_joined_checkout(levy.root, spec, tmp_path) is None


def test_joined_years_and_a_stop_come_together(levy: Levy, tmp_path: Path) -> None:
    levy.put(
        LAW,
        _amount("child_amount", "2200", "2018-01-01"),
        _usd("out", "child_amount + credit"),
        imports=[f"{THIS}#credit"],
    )
    levy.ask(pool=["us-xx:statutes/9", "us-xx:policies"])
    # The later paper names no last day. The declaration does.
    levy.put(NEXT, _amount("credit", "2300", Y2027[0]))
    _declare(levy, (Y2026, THIS), (Y2027, NEXT))
    assert levy.check() == []
    assert levy.record()["answers"]["answer_out"]["until"] == "2026-12-31"
    staged = stage_joined_checkout(levy.root, levy.root / PROGRAM_FILE, tmp_path)

    def days(target: str) -> list[tuple[str, str | None]]:
        path = staged.root / f"{target.replace(':', '/', 1)}.yaml"
        versions = yaml.safe_load(path.read_text())["rules"][0]["versions"]
        return [(v["effective_from"], v.get("effective_to")) for v in versions]

    assert days(LAW) == [("2018-01-01", "2026-12-31")]
    assert days(THIS) == [Y2026, Y2027]
    # Only the joined years define a name twice.
    assert staged.year_names == {"credit"}


def test_the_engine_gives_no_old_amount(
    levy: Levy, tmp_path: Path, real_engine, real_composer
) -> None:
    levy.put(
        LAW,
        _amount("child_amount", "2200", "2018-01-01"),
        _usd("out", "child_amount"),
    )
    _committed(levy)
    staged = stage_joined_checkout(levy.root, levy.root / PROGRAM_FILE, tmp_path)
    composed, artifact = tmp_path / "composed.yaml", tmp_path / "program.json"
    root = ("--rulespec-root", staged.root)
    compose = (real_composer, staged.spec, "-o", composed, *root)
    build = (real_engine.binary, "compile-composed", "--program", composed, *root)
    for command in (compose, (*build, "--output", artifact)):
        made = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )
        assert made.returncode == 0, made.stderr

    def ask(month: str) -> subprocess.CompletedProcess:
        period = {"start": f"{month}-01", "end": f"{month}-31", "period_kind": "month"}
        query = {"entity_id": "home", "period": period, "outputs": ["answer_out"]}
        data = {"inputs": [], "relations": []}
        request = {"mode": "explain", "dataset": data, "queries": [query]}
        return subprocess.run(
            [str(real_engine.binary), "run-compiled", "--artifact", str(artifact)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=False,
            timeout=HANG_TIMEOUT_SECONDS,
        )

    december, january = ask("2026-12"), ask("2027-01")
    [value] = json.loads(december.stdout)["results"][0]["outputs"].values()
    assert str(value["value"]["value"]) == "2200"
    assert january.returncode != 0
    assert "child_amount" in january.stderr


# --- amounts ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "version", "found"),
    [
        ("Money", {"formula": 2200}, [2200]),
        ("Money", {"formula": "-15.50"}, ["15.50"]),
        ("Money", {"formula": "0"}, []),
        ("Judgment", {"formula": "1"}, []),
        ("Judgment", {"formula": "pay <= 2_200 # 3"}, [2200]),
        ("Integer", {"formula": "12"}, []),
        ("Integer", {"formula": "120"}, [120]),
        ("Money", {"formula": "if status == 3: 'x 5' else: 700"}, [700]),
        ("Money", {"values": {1: 10, 2: "20", 3: 0}}, [10, 20]),
        ("Money", {"formula": "size_12 * 1.5"}, ["1.5"]),
    ],
)
def test_the_amounts_of_a_version(dtype: str, version: dict, found: list) -> None:
    amounts = ld.version_amounts({"dtype": dtype}, version)
    assert list(amounts.values()) == [Decimal(str(item)) for item in found]


def test_a_year_from_a_leap_day_ends_on_a_leap_day() -> None:
    assert ld._year_end("2024-02-29") == "2025-02-28"
    assert ld._year_end("2025-10-01") == "2026-09-30"
