"""The blind content read: draw, packets, readers, votes, fold and report."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_content_packets as packets
from axiom_encode.harness import encodebench_content_read as reads
from axiom_encode.harness.encodebench_content_packets import (
    ContentReadError,
    brief,
    build_packets,
    draw,
    number_group,
    run_cases,
    sha256,
)
from axiom_encode.harness.encodebench_content_read import (
    append_row,
    fold_read,
    next_packets,
    parse_verdicts,
    read_state,
    report,
    run_readers,
    to_do,
    weighted_rate,
)

VERSION = "0.2.9999"
RUN = "q001-example-run"
WINDOW = {"first_day": date(2026, 12, 17), "end_day": date(2026, 12, 24)}
WINDOW["reviewer_model"] = "gpt-6"


def _attempt(citation, *, outcome="clean_candidate", review="yes", day=20, **over):
    return {
        "schema": "axiom-encode-bulk/attempt/v1",
        "citation": citation,
        "outcome": outcome,
        "generalist_review": review,
        "ended_utc": f"2026-12-{day:02}T12:00:00+00:00",
        "run_name": RUN,
        "encoder_version": VERSION,
        "model": "gpt-6",
        "candidate_path": f"/gone/{citation}.yaml",
        "candidate_sha256": sha256(citation),
        **over,
    }


# -- the draw ----------------------------------------------------------------------


def test_every_candidate_has_the_same_chance_and_strata_get_their_share():
    units = [f"us-xx/manual/m/page-{n}" for n in range(90)]
    units += [f"us/statute/7/{n}" for n in range(9)] + ["us-xx/regulation/1"]
    records = [_attempt(u) for u in units]
    taken: Counter[str] = Counter()
    for seed in range(400):
        stream = draw(records, **WINDOW, cases=20, seed=seed)
        chosen = [c["citation"] for c in stream["cases"]]
        assert len(set(chosen)) == 20
        kinds = Counter(c["source_kind"] for c in stream["cases"])
        assert kinds["state manual-policy"] in (17, 18, 19)
        taken.update(chosen)
    assert set(taken) == set(units)
    # 400 draws at one in five: 80 expected, standard deviation 8.
    assert all(45 <= n <= 115 for n in taken.values())
    assert {c["weight"] for c in stream["cases"]} == {5.0}
    assert stream == draw(records, **WINDOW, cases=20, seed=399)


def test_each_group_of_demanded_numbers_gets_its_share():
    """The queue ran 60 units without a number and 20 with some; two unknown."""
    units = [f"us/statute/7/{n}" for n in range(82)]
    numbers = {u: [] for u in units[:60]} | {u: [1.0] for u in units[60:65]}
    numbers |= {u: [1.0, 2.0, 3.0] for u in units[65:80]}
    numbers |= dict.fromkeys([*units[80:], "us/statute/8/1"])
    records = [_attempt(u) for u in units]
    records.append(_attempt("us/statute/8/1", outcome="refused", review="absent"))
    for seed in range(20):
        stream = draw(records, **WINDOW, cases=41, seed=seed, numbers=numbers)
        shares = Counter(c["number_group"] for c in stream["cases"])
        assert shares["no demanded number"] in (29, 30, 31)
        assert shares["3 or more"] in (7, 8)
        assert {c["weight"] for c in stream["cases"]} == {2.0}
    groups = stream["number_groups"]
    assert {name: g["population"] for name, g in groups.items()} == {
        "no demanded number": 60,
        "1 or 2": 5,
        "3 or more": 15,
        "not counted": 2,
    }
    # A unit that did not pass is in the queue counts of its group too.
    assert groups["not counted"]["queue"]["not_passed"] == [
        sha256("us/statute/8/1")[:12]
    ]
    assert len(groups["3 or more"]["queue"]["passed"]) == 15


def test_two_demanded_numbers_are_the_middle_group():
    numbers = {"a": [], "b": [1], "c": [1, 2], "d": [1, 2, 3], "e": None}
    names = [number_group(unit, numbers) for unit in "abcde"]
    assert names == [
        "no demanded number",
        "1 or 2",
        "1 or 2",
        "3 or more",
        "not counted",
    ]


def test_the_sample_command_reads_the_number_files(tmp_path, capsys):
    results = tmp_path / "results.jsonl"
    units = ["us/statute/7/1", "us/statute/7/2", "us/statute/7/3"]
    refused = _attempt("us/statute/7/4", outcome="refused", review="absent")
    records = [*map(_attempt, units), refused]
    results.write_text("".join(json.dumps(r) + "\n" for r in records))
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    # The first list counts; a null does not hide the list of a later file.
    first.write_text(json.dumps({units[0]: [], units[1]: None, units[2]: None}))
    counted = {units[0]: [1], units[1]: [1], refused["citation"]: [1]}
    second.write_text(json.dumps(counted))
    out = tmp_path / "sample.json"
    command = ["content-read", "sample", "--queue-results", str(results)]
    command += ["--first-day", "2026-12-17", "--end-day", "2026-12-24", "--seed", "1"]
    command += ["--reviewer-model", "gpt-6"]
    command += ["--out", str(out), "--demanded-numbers", str(first), str(second)]
    assert encodebench_cli.main(command) == 0
    cases = json.loads(out.read_text())["cases"]
    assert {c["citation"]: c["number_group"] for c in cases} == dict(
        zip(units, ("no demanded number", "1 or 2", "not counted"), strict=True)
    )
    stream = json.loads(out.read_text())
    assert stream["number_files"] == [sha256(p.read_bytes()) for p in (first, second)]
    for table in ({units[1]: 1}, [units[1]]):
        second.write_text(json.dumps(table))
        assert encodebench_cli.main(command) == 2
        assert "expected a list or null" in capsys.readouterr().err
    # A file of some units only: the others would look like a group.
    # Here it is the refused unit, which can never be drawn.
    second.write_text(json.dumps({units[0]: [1]}))
    assert encodebench_cli.main(command) == 2
    assert "1 of 4 units that ran have no entry" in capsys.readouterr().err


def test_the_population_is_the_newest_reviewed_pass_of_the_window():
    unit = "us/statute/7/1"
    records = [
        _attempt(unit, day=18, candidate_sha256="a" * 64),
        _attempt(unit, day=20, candidate_sha256="b" * 64),
        _attempt(unit, day=21, review="no", candidate_sha256="c" * 64),
        _attempt("us/statute/7/2", day=16),
        _attempt("us/statute/7/3", day=24),
        _attempt("us/statute/7/4", outcome="refused", review="absent"),
        _attempt("us/statute/7/5", outcome="rate_limited", review="absent"),
        _attempt("us/statute/7/6", outcome="deferred_module"),
        _attempt("us/statute/7/7", outcome="deferred_module"),
        _attempt("us/statute/7/7", outcome="refused", review="absent"),
    ]
    stream = draw(records, **WINDOW, cases=80, seed=1, programs={unit: "snap"})
    assert [c["module_sha256"] for c in stream["cases"]] == ["b" * 64]
    assert stream["cases"][0]["weight"] == 1
    one, four, six, seven = (sha256(f"us/statute/7/{n}")[:12] for n in (1, 4, 6, 7))
    assert stream["queue"] == {
        "not named|federal statute": {
            "passed": [],
            "not_passed": [four, seven],
            "no_rules": [six],
        },
        "snap|federal statute": {"passed": [one], "not_passed": [], "no_rules": []},
    }
    with pytest.raises(ContentReadError, match="no gate pass"):
        draw(records[3:4], **WINDOW, cases=80, seed=1)


# -- a read ------------------------------------------------------------------------


def _module(citation: str, note: str = "") -> str:
    return (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {citation}\n"
        f"rules:\n  - name: limit{note}\n    versions:\n"
        "      - {effective_from: '2024-07-01', formula: '500'}\n"
    )


@pytest.fixture
def release(tmp_path):
    from tests.test_evals import _write_test_corpus_release

    rows = [
        {
            "citation_path": f"us-xx/statute/1-{n}",
            "body": f"Rule {n}: a household may keep $500.",
            "source_as_of": "2026-07-17",
            "expression_date": "2026-07-17",
            "metadata": {"edition": {"rule_effective_date": "2024-07-01"}},
        }
        for n in range(1, 61)
    ]
    return _write_test_corpus_release(tmp_path / "corpus", rows)


@pytest.fixture
def build(tmp_path, release):
    """Build a read of ``cases`` units with controls; returns (folder, key)."""

    def write(name: str, text: str) -> Path:
        path = tmp_path / "modules" / f"{name}.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        return path

    def make(
        cases=4,
        *,
        folder="read",
        controls=6,
        read_id="r1",
        days=(17, 24),
        note="",
        numbers=None,
    ):
        records = []
        for n in range(1, cases + 1):
            citation = f"us-xx/statute/1-{n}"
            path = write(f"u{n}", _module(citation))
            records.append(
                _attempt(
                    citation,
                    candidate_path=str(path),
                    candidate_sha256=sha256(path.read_bytes()),
                )
            )
        stream = draw(records, **WINDOW, cases=80, seed=1, numbers=numbers)
        stream["window"] = {
            "first_day": f"2026-12-{days[0]}",
            "end_day": f"2026-12-{days[1]}",
        }
        known = []
        for n in range(controls):
            citation = f"us-xx/statute/1-{60 - n}"
            path = write(f"k{n}", _module(citation, "_wrong") + note)
            known.append(
                {
                    "id": f"control-{n}",
                    "type": packets.CONTROL_TYPES[n % 2],
                    "citation": citation,
                    "module": str(path),
                    "module_sha256": sha256(path.read_bytes()),
                    "policy_commit": None,
                    "fault": "the limit is 600",
                    "found_by": "planted",
                }
            )
        target = tmp_path / folder
        return target, build_packets(
            target, [stream], known, release, read_id=read_id, seed=7
        )

    return make


def _verdict(number, verdict="RIGHT", **over):
    proof = dict.fromkeys(("output", "error", "inputs", "by_text", "by_module"))
    if verdict == "FAULT":
        proof = {k: f"some {k}" for k in proof}
    return {
        "case": number,
        "verdict": verdict,
        **proof,
        "quote": "may keep" if verdict == "FAULT" else None,
        "fault_class": "missing_condition" if verdict == "FAULT" else None,
        "close": False,
        "start": "right",
        "start_words": ["effective July 1, 2024"],
        "start_basis": "quoted",
        "program": "snap",
        "reason": "",
        **over,
    }


def _answer(folder: Path, votes) -> None:
    """Answer every open packet; ``votes(case_id, reader)`` gives a verdict."""
    key = json.loads((folder / "key.json").read_text())
    for reader in key["readers"]:
        target = folder / "readers" / reader["folder"]
        if (target / "reader.json").exists():
            continue
        lines = []
        for number, case_id in enumerate(reader["cases"], 1):
            vote = votes(case_id, reader["reader"]) or "RIGHT"
            over = vote if isinstance(vote, dict) else {"verdict": vote}
            lines.append(_verdict(number, **over))
        (target / "verdicts.jsonl").write_text(
            "".join(json.dumps(v) + "\n" for v in lines)
        )
        tokens = dict.fromkeys(("input", "cache_write", "cache_read", "output"), 1)
        (target / "reader.json").write_text(
            json.dumps(
                {
                    "model": "claude-x",
                    "protocol_sha256": reads.protocol_sha256(),
                    "seconds": 1,
                    "tokens": tokens,
                }
            )
        )


def _add(folder: Path, name: str, *lines) -> None:
    with (folder / name).open("a") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")


def _same(case, readers, same=True):
    return {
        "case": case,
        "readers": list(readers),
        "same": same,
        "why": "both name the limit",
        "by": "folder",
    }


def _engine(case, stage, result):
    mapping = None if result == "not_mapped" else "map.json"
    return {
        "case": case,
        "stage": stage,
        "result": result,
        "mapping": mapping,
        "by": "f",
    }


def test_both_readers_get_the_same_bytes_and_nothing_that_tells(build):
    folder, key = build(40)
    pairs = {}
    for reader in key["readers"]:
        target = folder / "readers" / reader["folder"]
        assert [p.name for p in target.iterdir()] == ["prompt.txt"]
        text = (target / "prompt.txt").read_text()
        pairs.setdefault(reader["folder"][:-2], []).append(text)
        assert text.startswith(brief())
        assert len(reader["cases"]) <= 20
        assert text.count("######## Case ") == len(reader["cases"])
        kinds = Counter(key["cases"][c]["stream"] for c in reader["cases"])
        assert kinds["control"] == 2
        for case_id in reader["cases"]:
            entry = key["cases"][case_id]
            assert entry["citation"] in text
            for secret in (entry["module_sha256"], case_id, "the limit is 600"):
                assert secret not in text
        for secret in (RUN, VERSION, "control-", "planted", str(folder)):
            assert secret not in text
    assert all(len(p) == 2 and p[0] == p[1] for p in pairs.values())
    read = [c for r in key["readers"] if r["reader"] == "A" for c in r["cases"]]
    assert sorted(read) == sorted(key["cases"])


def test_a_case_shows_its_text_dates_and_the_units_near_it(build):
    folder, key = build(4)
    case_id = next(
        i for i, c in key["cases"].items() if c["citation"] == "us-xx/statute/1-4"
    )
    text = (folder / "cases" / f"{case_id}.txt").read_text()
    head, near = text.split("--- UNITS NEAR IT")
    assert "Rule 4: a household" in head and "name: limit" in head
    assert "edition.rule_effective_date=2024-07-01" in head
    for n in (1, 2, 3, 5, 6, 7):
        assert f"[us-xx/statute/1-{n}]" in near
    assert "[us-xx/statute/1-8]" not in near and "[us-xx/statute/1-4]" not in near


def test_a_long_case_is_cut_and_says_so(build, monkeypatch):
    monkeypatch.setattr(packets, "CASE_CHARACTERS", 10)
    monkeypatch.setattr(packets, "CASE_LIMITS", ((1, 9, 1, 9, 9, 9, 0),))
    folder, _ = build(1)
    text = (folder / "cases" / "c001.txt").read_text()
    assert "Rule 1: a\n[cut here: 25 more characters]" in text


def _case(tmp_path, citation, text="", **over):
    path = tmp_path / "m.yaml"
    path.write_text(_module(citation) + text)
    return {
        "citation": citation,
        "module": str(path),
        "module_sha256": sha256(path.read_bytes()),
        **over,
    }


def test_the_units_that_the_module_names_come_before_its_neighbours(tmp_path, release):
    names = "".join(f"# us-xx/statute/1-{n}\n" for n in range(40, 54))
    case = _case(tmp_path, "us-xx/statute/1-5", names)
    text, _ = packets.render_case(case, packets.CorpusView(release))
    near = text.split("--- UNITS NEAR IT")[1]
    assert near.count("[us-xx/statute/1-4") == 10 and "[us-xx/statute/1-51]" in near
    # 14 named and 6 neighbours, 12 shown.
    assert "[us-xx/statute/1-6]" not in near and "[cut here: 8 more units]" in near


BLOCKS = "--- THE OTHER BLOCKS OF ITS PAGE"
BESIDE = "--- THE UNITS BEFORE AND AFTER IT"
SECTION = "--- THE SECTION IT STANDS IN"
PARTS = "--- THE OTHER PARTS OF ITS SECTION"
DAY = {"source_as_of": "2026-07-17", "expression_date": "2026-07-17"}


def _view(tmp_path, bodies):
    from tests.test_evals import _write_test_corpus_release

    rows = [
        {"citation_path": c, "body": body, "heading": f"Head of {c[-9:]}", **DAY}
        for c, body in bodies
    ]
    return packets.CorpusView(_write_test_corpus_release(tmp_path / "view", rows))


def _long(citations, size=3_000):
    """Units whose last words are their name."""
    return [(c, f"{'x' * size} end of {c.rpartition('/m/')[2]}.") for c in citations]


def _shown(tmp_path, view, citation, title):
    text, why = packets.render_case(_case(tmp_path, citation), view)
    assert why is None
    assert sum(t in text for t in (BLOCKS, BESIDE, SECTION, PARTS)) == 1
    own, rest = text.split(title)
    return own, *rest.split("--- UNITS NEAR IT")


def _room(monkeypatch, room):
    limits = (None, None, 12, 2_500, 5_000, None, room)
    monkeypatch.setattr(packets, "CASE_LIMITS", (limits,))


def test_a_block_is_read_with_its_whole_page(tmp_path):
    # The file holds block 1 of every page, then block 2 of every page.
    view = _view(
        tmp_path,
        _long(
            f"us-xx/manual/m/{p}/block-{b}" for b in range(1, 12) for p in range(1, 4)
        ),
    )
    _, page, near = _shown(tmp_path, view, "us-xx/manual/m/2/block-3", BLOCKS)
    ends = re.findall(r"end of 2/block-(\d+)\.", page)
    assert ends == ["1", "2", *map(str, range(4, 12))]
    assert "[us-xx/manual/m/2/block-4] Head of 2/block-4\n" in page
    assert "m/1/" not in page and "cut here" not in page
    assert "[us-xx/manual/m/2/block-" not in near


def test_a_page_over_the_limit_shows_the_nearest_blocks_and_names_the_rest(
    tmp_path, monkeypatch
):
    bodies = _long(f"us-xx/manual/m/1/block-{b}" for b in range(1, 9))
    # A short block behind the limit is not shown out of its place.
    bodies[7] = (bodies[7][0], "Short.")
    view = _view(tmp_path, bodies)
    _room(monkeypatch, 10_000)
    _, page, _ = _shown(tmp_path, view, "us-xx/manual/m/1/block-4", BLOCKS)
    assert re.findall(r"end of 1/block-(\d+)\.", page) == ["2", "3", "5"]
    missing = page.split("[not shown, too long: ")[1].split("]")[0]
    assert re.findall(r"block-(\d) \((\d+) char", missing) == [
        ("1", "3018"),
        ("6", "3018"),
        ("7", "3018"),
        ("8", "6"),
    ]


@pytest.mark.parametrize(
    "kind", ["manual/m/page-", "guidance/m/", "regulation/m/page-"]
)
def test_a_page_shows_the_units_beside_it_whole(tmp_path, kind):
    view = _view(tmp_path, _long(f"us-xx/{kind}{n}" for n in range(1, 8)))
    _, page, near = _shown(tmp_path, view, f"us-xx/{kind}4", BESIDE)
    assert re.findall(r"end of (?:page-)?(\d+)\.", page) == ["3", "5"]
    assert f"[us-xx/{kind}2]" in near and "end of" not in near
    _, page, _ = _shown(tmp_path, view, f"us-xx/{kind}1", BESIDE)
    assert re.findall(r"end of (?:page-)?(\d+)\.", page) == ["2"]


def test_a_long_unit_beside_a_page_shows_its_near_end(tmp_path, monkeypatch):
    names = [f"us-xx/manual/m/page-{n}" for n in (1, 2, 3)]
    view = _view(
        tmp_path,
        [
            (names[0], "FAR " + "x" * 9_000 + " NEAR"),
            (names[1], "A page."),
            (names[2], "The next page."),
        ],
    )
    _room(monkeypatch, 5_000)
    _, page, _ = _shown(tmp_path, view, names[1], BESIDE)
    assert "The next page." in page
    assert "NEAR" in page and "FAR" not in page
    assert f"[cut here: {9_009 - (5_000 - 14)} more characters]\nxxx" in page
    # The long unit after a page: its beginning.
    monkeypatch.undo()
    view = _view(
        tmp_path / "after",
        [(names[0], "A."), (names[1], "NEAR " + "x" * 9_000 + " FAR")],
    )
    _room(monkeypatch, 5_000)
    _, page, _ = _shown(tmp_path, view, names[0], BESIDE)
    assert "NEAR" in page and "FAR" not in page


def test_a_unit_beside_it_without_a_text_shows_the_rows_below_it(tmp_path):
    view = _view(
        tmp_path,
        [
            ("us-xx/manual/m/1", "One."),
            ("us-xx/manual/m/2", ""),
            ("us-xx/manual/m/2/a", "The rule of two."),
            ("us-xx/manual/m/3", ""),
        ],
    )
    _, page, _ = _shown(tmp_path, view, "us-xx/manual/m/1", BESIDE)
    assert "rows below it)\n[us-xx/manual/m/2/a]" in page and "rule of two" in page


PART = "(c)(1) A household with an elderly member has no limit."
SECTION_TEXT = f"{'a' * 6_000} {PART} {'b' * 6_000} (z) This section ends."


def _law(tmp_path):
    return _view(
        tmp_path,
        [
            ("us-xx/regulation/7/273/9", SECTION_TEXT),
            ("us-xx/regulation/7/273/9/c", f"(c) Limits. {PART}"),
            ("us-xx/regulation/7/273/9/c/1", PART.replace(" elderly", "\nelderly")),
        ],
    )


def test_a_part_of_a_section_shows_the_widest_text_that_fits(tmp_path, monkeypatch):
    unit = "us-xx/regulation/7/273/9/c/1"
    view = _law(tmp_path)
    _, page, near = _shown(tmp_path, view, unit, SECTION)
    assert SECTION_TEXT in page and "cut here" not in page
    assert "[us-xx/regulation/7/273/9]" not in near
    assert "[us-xx/regulation/7/273/9/c]" in near
    _room(monkeypatch, 4_000)
    _, page, _ = _shown(tmp_path, view, unit, SECTION)
    assert "[us-xx/regulation/7/273/9/c]" in page and "cut here" not in page


@pytest.mark.parametrize("found", [True, False])
def test_a_section_over_the_limit_shows_the_stretch_around_the_unit(
    tmp_path, monkeypatch, found
):
    unit = "us-xx/regulation/7/273/9/c"
    own = PART.replace(" elderly", "\nelderly") if found else "Other words."
    view = _view(tmp_path, [(unit[:-2], SECTION_TEXT), (unit, own)])
    _room(monkeypatch, 4_000)
    _, page, _ = _shown(tmp_path, view, unit, SECTION)
    assert (PART in page) is found
    assert ("was not found" in page) is not found
    cut = sum(int(n) for n in re.findall(r"\[cut here: (\d+) ", page))
    assert cut + 4_000 == len(SECTION_TEXT)


def test_a_long_section_is_cut_from_its_nearest_text(tmp_path, monkeypatch):
    unit = "us-xx/regulation/7/273/9/c/1"
    near = f"NEAREST {'n' * 6_000}"
    view = _view(
        tmp_path,
        # The unit has no text: the first row below it gives its place.
        [
            (unit[:-4], SECTION_TEXT),
            (unit[:-2], f"{near} {PART}"),
            (unit, ""),
            (f"{unit}/i", PART),
        ],
    )
    _room(monkeypatch, 4_000)
    _, page, _ = _shown(tmp_path, view, unit, SECTION)
    assert "[us-xx/regulation/7/273/9/c]" in page and PART in page
    _room(monkeypatch, 0)
    _, page, _ = _shown(tmp_path, view, unit, SECTION)
    size = len(f"{near} {PART}")
    assert f"[not shown, too long: {unit[:-2]} ({size} characters)]" in page


def test_the_packet_shows_the_day_since_which_a_text_is_unchanged():
    proof = {"date": "2019-02-01", "through": "2026-07-17", "method": "ecfr"}
    shown = list(packets._date_fields({"text_unchanged_since": proof}))
    field = "text_unchanged_since.date"
    assert f"{field}=2019-02-01" in shown and f"`{field}`" in packets.brief()


def _dotted(place="us-ne/regulation", section=True):
    names = ["001", "001.01", "004", "004.01", "004.01.a", "004.02", "0041", "005"]
    return _long(
        f"{place}/t/c-1/{n}" for n in names if section or n not in ("004", "005")
    )


def _parts(page):
    return re.findall(r"^\[us-\w+/regulation/t/c-1/([\w.]+)\]", page, re.MULTILINE)


def test_a_part_that_is_numbered_by_dots_is_read_with_the_other_parts(
    tmp_path, monkeypatch
):
    unit = "us-ne/regulation/t/c-1/004.01"
    view = _view(tmp_path, _dotted())
    _, page, near = _shown(tmp_path, view, unit, PARTS)
    assert _parts(page) == ["004", "004.01.a", "004.02"]
    assert "[us-ne/regulation/t/c-1/0041]" in near and "004.02]" not in near
    # The section itself is read with its parts.
    _, page, _ = _shown(tmp_path, view, unit[:-3], PARTS)
    assert _parts(page) == ["004.01", "004.01.a", "004.02"]
    # Over the limit the nearest parts stand whole, and the others are named.
    _room(monkeypatch, 7_000)
    _, page, _ = _shown(tmp_path, view, unit, PARTS)
    assert _parts(page) == ["004", "004.01.a"] and "cut here" not in page
    assert "[not shown, too long: us-ne/regulation/t/c-1/004.02 (" in page


@pytest.mark.parametrize(
    "state, names, shown",
    [
        (
            "us-ne",
            ["002", "002.01", "002.09", "002.09.a", "002.09.b", "002.09.c"],
            ["002", "002.09", "002.09.b"],
        ),
        # The digits go down a level too.
        *(
            (
                state,
                ["3.5", "3.5.7", "3.5.71", "3.5.72", "3.5.73"],
                ["3.5", "3.5.7", "3.5.72"],
            )
            for state in ("us-co", "us-ca")
        ),
        # They do not: 9.10 comes after 9.9.
        ("us-de", ["9", "9.1", "9.7", "9.8", "9.9", "9.10"], ["9", "9.8", "9.9"]),
    ],
)
def test_the_texts_that_a_dotted_part_stands_under_come_first(
    tmp_path, monkeypatch, state, names, shown
):
    place = f"{state}/regulation/t/c-1"
    view = _view(tmp_path, _long(f"{place}/{n}" for n in names))
    _room(monkeypatch, 10_000)
    _, page, _ = _shown(tmp_path, view, f"{place}/{names[-1]}", PARTS)
    assert _parts(page) == shown


def test_a_block_does_not_stand_under_a_block_with_a_shorter_number(
    tmp_path, monkeypatch
):
    page = "us-ca/regulation/m/page-1"
    view = _view(tmp_path, _long(f"{page}/block-{n}" for n in range(1, 13)))
    _room(monkeypatch, 7_000)
    _, shown, _ = _shown(tmp_path, view, f"{page}/block-12", BLOCKS)
    assert re.findall(r"^\[us-ca/\S+/block-(\d+)\]", shown, re.MULTILINE) == [
        "10",
        "11",
    ]


def test_a_long_text_above_a_dotted_part_hides_no_near_part(tmp_path, monkeypatch):
    place = "us-ne/regulation/t/c-1"
    rows = _long([f"{place}/002"], 9_000) + _long(
        [f"{place}/002.01", f"{place}/002.02"]
    )
    _room(monkeypatch, 5_000)
    _, page, _ = _shown(tmp_path, _view(tmp_path, rows), f"{place}/002.02", PARTS)
    assert _parts(page) == ["002.01"]
    assert f"[not shown, too long: {place}/002 (" in page


@pytest.mark.parametrize(
    "place, section",
    [
        # Section 65.12 without a unit 65.
        ("us-ne/regulation", False),
        # Section 1.1 that was put in after section 1.
        ("us-ne/statute", True),
        ("us-ok/regulation", True),
    ],
)
def test_dots_prove_a_part_in_the_known_regulations_only(tmp_path, place, section):
    view = _view(tmp_path, _dotted(place, section))
    text, _ = packets.render_case(_case(tmp_path, f"{place}/t/c-1/004.02"), view)
    assert not any(title in text for title in (BLOCKS, BESIDE, SECTION, PARTS))


def test_the_text_of_a_section_goes_before_its_dotted_parts(tmp_path):
    names = ["9", "9/1", "9/1.1"]
    view = _view(tmp_path, _long(f"us-ne/regulation/7/273/{n}" for n in names))
    _shown(tmp_path, view, "us-ne/regulation/7/273/9/1.1", SECTION)


def test_a_reader_can_name_each_start_basis_of_the_brief():
    named = re.findall(r"^- `([a-z-]+)`: ", packets.brief(), re.MULTILINE)
    assert set(reads.START_BASES) <= set(named)
    lines = [_verdict(n, start_basis=b) for n, b in enumerate(reads.START_BASES, 1)]
    answer = "\n".join(map(json.dumps, lines))
    parsed = parse_verdicts(answer, len(lines))
    assert [v["start_basis"] for v in parsed] == list(reads.START_BASES)
    assert "unchanged-since" in reads.START_BASES
    assert "revision-date" in reads.START_BASES
    assert reads._SHOWS_NO_START == (
        "edition-line",
        "unknown-date",
        "person-or-deadline-date",
        "none",
    )


def test_the_brief_names_each_start_answer():
    text = packets.brief().split("Then answer in `start`.", 1)[1]
    text = text.split("`0001-01-01` is a placeholder", 1)[0]
    named = re.findall(r"^- `([a-z_]+)`: ", text, re.MULTILINE)
    assert tuple(named) == reads.START_ANSWERS


def test_a_change_of_the_brief_needs_a_new_version():
    """Update the number in the brief and the digest here together."""
    assert packets.brief().split("\n")[2] == "Brief version 5."
    assert packets.sha256(packets.brief()) == (
        "8b4f49cd0087630171d82cc812a9ba1c0ea9f7a5a50a4d2414d37e43cc3752f3"
    )


def test_the_brief_names_each_fault_class():
    text = packets.brief().split("`fault_class`:", 1)[1].split("Set `close`", 1)[0]
    assert set(reads.FAULT_CLASSES) == set(re.findall(r"`([a-z_]+)`", text))


def test_the_brief_asks_for_two_items_and_a_reader_can_answer():
    question = next(p for p in packets.brief().split("\n\n") if "`per_item`" in p)
    assert "for each input" in question and "two items in one month" in question
    assert "It is no fault when the text asks only if any item meets" in question
    line = _verdict(1, "FAULT", fault_class="per_item")
    assert parse_verdicts(json.dumps(line), 1)[0]["fault_class"] == "per_item"


def test_a_section_of_a_statute_has_nothing_beside_it(tmp_path, release):
    text, _ = packets.render_case(
        _case(tmp_path, "us-xx/statute/1-5"), packets.CorpusView(release)
    )
    assert not any(title in text for title in (BLOCKS, BESIDE, SECTION))


def test_the_page_goes_before_the_unit_is_cut(tmp_path):
    names = [f"us-xx/manual/m/page-{n}" for n in (1, 2, 3)]
    view = _view(tmp_path, _long(names[:1], 30_000) + _long(names[1:2], 80_000))
    own, page, _ = _shown(tmp_path, view, names[1], BESIDE)
    assert "end of page-2." in own and "cut here" not in own
    assert "[not shown, too long: us-xx/manual/m/page-1 (30015 characters)]" in page


def test_the_page_goes_before_the_rows_below_the_unit_are_cut(tmp_path):
    names = [f"us-xx/manual/m/page-{n}" for n in (1, 2)]
    rows = [(f"{names[1]}/{n}", f"{'y' * 1_600} row {n}.") for n in range(50)]
    view = _view(tmp_path, [*_long(names[:1], 30_000), (names[1], "Head."), *rows])
    own, page, _ = _shown(tmp_path, view, names[1], BESIDE)
    assert "more rows]" not in own and all(f"row {n}." in own for n in range(50))
    assert "not shown, too long" in page


def test_packets_of_another_form_are_not_read(build, monkeypatch):
    folder, key = build(4)
    assert key["packet_form"] == packets.PACKET_FORM
    reads.load_key(folder)
    monkeypatch.setattr(reads, "PACKET_FORM", "three neighbours")
    with pytest.raises(ContentReadError, match="form of a packet changed"):
        reads.load_key(folder)


def test_another_form_of_a_packet_is_another_protocol(monkeypatch):
    before = reads.protocol_sha256()
    monkeypatch.setattr(reads, "PACKET_FORM", "three neighbours")
    assert reads.protocol_sha256() != before


def test_named_units_stay_when_only_a_few_fit(tmp_path, release, monkeypatch):
    monkeypatch.setattr(packets, "CASE_LIMITS", ((None, None, 1, 900, 900, None, 0),))
    case = _case(tmp_path, "us-xx/statute/1-5", "# us-xx/statute/1-44\n")
    text, _ = packets.render_case(case, packets.CorpusView(release))
    assert "[us-xx/statute/1-44]" in text.split("--- UNITS NEAR IT")[1]


def test_imports_come_from_the_policy_tree_of_the_encode(tmp_path, release):
    repo = tmp_path / "policy"

    def git(*words):
        done = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                *words,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    (repo / "us-xx").mkdir(parents=True)
    (repo / "us-xx" / "limit.yaml").write_text("shared: yes\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    view = packets.CorpusView(release)
    unit = "us-xx/statute/1-1"
    text = "imports:\n  - us-xx:limit#a\n  - us-xx:gone\n"
    case = _case(tmp_path, unit, text, policy_commit=git("rev-parse", "HEAD"))
    shown, _ = packets.render_case(case, view, repo)
    assert "--- IMPORTED MODULE us-xx:limit\nshared: yes" in shown
    assert "--- IMPORTED MODULE us-xx:gone\n(not shown)" in shown
    with pytest.raises(ContentReadError, match="has no commit"):
        packets.render_case({**case, "policy_commit": "a" * 40}, view, repo)
    # A control without its commit would show "(not shown)" and stand out.
    with pytest.raises(ContentReadError, match="no policy commit"):
        packets.render_case({**case, "policy_commit": None}, view, repo)


def test_a_packet_stays_below_its_limit_with_its_controls(build, monkeypatch):
    # Room for the brief, two controls and about four cases.
    folder, _ = build(1, folder="probe", controls=2)
    size = max(p.stat().st_size for p in (folder / "cases").iterdir())
    limit = len(brief()) + 1_000 + 6 * size + size // 2
    monkeypatch.setattr(packets, "PACKET_CHARACTERS", limit)
    folder, key = build(9, controls=20)
    sizes = [
        len((folder / "readers" / r["folder"] / "prompt.txt").read_text())
        for r in key["readers"]
    ]
    assert len(sizes) >= 4 and max(sizes) <= limit
    monkeypatch.setattr(packets, "CONTROL_CHARACTERS", 10)
    with pytest.raises(ContentReadError, match="more than 10 characters"):
        build(9, folder="other")


def test_a_packet_that_shows_a_run_is_refused(tmp_path, release):
    path = tmp_path / "m.yaml"
    path.write_text(_module("us-xx/statute/1-1") + f"# {RUN}\n")
    case = {
        "citation": "us-xx/statute/1-1",
        "module": str(path),
        "module_sha256": sha256(path.read_bytes()),
        "hidden": [RUN],
    }
    with pytest.raises(ContentReadError, match="must not see"):
        packets.render_case(case, packets.CorpusView(release))


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"module": None}, "the module is gone"),
        ({"module_sha256": "0" * 64}, "another digest"),
        ({"citation": "us-xx/statute/9"}, "not in the corpus"),
        ({"text": f"source_sha256: {'0' * 64}\n"}, "changed after the encode"),
    ],
)
def test_a_case_that_cannot_be_read_has_a_reason(tmp_path, release, change, reason):
    path = tmp_path / "m.yaml"
    extra = change.get("text", "")
    path.write_text(_module("us-xx/statute/1-1") + extra)
    case = {
        "citation": "us-xx/statute/1-1",
        "module": str(path),
        "module_sha256": sha256(path.read_bytes()),
        **change,
    }
    text, why = packets.render_case(case, packets.CorpusView(release))
    assert text is None and reason in why


def test_a_case_with_the_right_source_digest_is_read(tmp_path, release):
    unit = "us-xx/statute/1-1"
    now = resolve_local_corpus_source(unit, release).stored_body_sha256
    case = _case(tmp_path, unit, f"source_sha256: {now}\n")
    text, why = packets.render_case(case, packets.CorpusView(release))
    assert why is None and "Rule 1:" in text


def test_a_read_needs_its_controls_and_a_folder_outside_git(
    build, tmp_path, monkeypatch
):
    with pytest.raises(ContentReadError, match="has no miss_estimate control"):
        build(4, controls=1)
    assert not (tmp_path / "read").exists()
    (tmp_path / ".git").mkdir()
    with pytest.raises(ContentReadError, match="inside a Git checkout"):
        build(4)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert build(4)[0].is_dir()


# -- readers -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "lines, message",
    [
        ([_verdict(1)], "1 verdicts for 2 cases"),
        ([_verdict(2), _verdict(1)], "is for case 2"),
        ([_verdict(1), _verdict(2, verdict="OK")], "verdict is 'OK'"),
        ([_verdict(1), _verdict(2, start="unknown")], "start is"),
        ([_verdict(1), _verdict(2, program="food")], "program is"),
        ([_verdict(1), _verdict(2, close="no")], "close is"),
        ([_verdict(1), _verdict(2, start_basis="text")], "start_basis is"),
        ([_verdict(1), _verdict(2, "FAULT", fault_class="bad")], "fault_class is"),
        ([_verdict(1), {"case": 2}], "has the keys"),
    ],
)
def test_an_answer_that_does_not_fit_is_refused(lines, message):
    with pytest.raises(ContentReadError, match=message):
        parse_verdicts("\n".join(map(json.dumps, lines)), 2)


def test_a_fault_without_proof_is_unsure():
    text = json.dumps(_verdict(1, "FAULT", quote=None))
    (verdict,) = parse_verdicts(f"```json\n{text}\n```", 1)
    assert verdict["verdict"] == "UNSURE" and verdict["fault_without_proof"]
    assert verdict["fault_class"] is None
    (verdict,) = parse_verdicts(json.dumps(_verdict(1, "FAULT", fault_class=None)), 1)
    assert (verdict["verdict"], verdict["fault_class"]) == ("FAULT", "other")
    (verdict,) = parse_verdicts(json.dumps(_verdict(1, start_words="effective")), 1)
    assert verdict["start_words"] == ["effective"]


READER = """
import json, os, re, sys
prompt = sys.stdin.read()
cases = len(re.findall("######## Case ", prompt))
mode = os.environ.get("MODE", "")
assert os.listdir(".") == [], "the folder of a reader is empty"
assert os.getcwd().endswith(".noindex")
assert "SECRET" not in os.environ and "CLAUDE_CODE_MAX_OUTPUT_TOKENS" in os.environ
if mode == "writes":
    open("notes.txt", "w").close()
used = {sys.argv[-1] + "[1m]": {"outputTokens": 9}, "small": {"outputTokens": 1}}
if mode == "version":
    used = {sys.argv[-1] + "-6": {"outputTokens": 9}}
if mode == "other":
    used["small"]["outputTokens"] = 90
line = {"case": 0, "verdict": "RIGHT", "close": False, "start": "right",
        "fault_class": None, "start_words": None, "start_basis": "snapshot",
        "program": "snap", "reason": "", **dict.fromkeys(
        ("output", "error", "inputs", "by_text", "by_module", "quote"))}
result = "\\n".join(json.dumps({**line, "case": n + 1}) for n in range(cases))
print(json.dumps({"is_error": False, "num_turns": 2 if mode == "turns" else 1,
      "result": result, "modelUsage": used, "usage": {"input_tokens": 5}}))
"""


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    for name in [k for k in os.environ if reads._KEY_VARIABLE.fullmatch(k)]:
        monkeypatch.delenv(name, raising=False)


def test_a_reader_runs_once_in_an_empty_folder(build, monkeypatch):
    folder, _ = build(4)
    command = (sys.executable, "-c", READER)
    monkeypatch.setattr(reads, "_ENVIRONMENT", (*reads._ENVIRONMENT, "MODE"))
    monkeypatch.setenv("SECRET", "of the session")
    refused = [("turns", "one turn"), ("writes", "notes.txt")]
    refused += [("other", "small answered"), ("version", "claude-x-6 answered")]
    for number, (mode, why) in enumerate(refused, 1):
        monkeypatch.setenv("MODE", mode)
        counts = run_readers(folder, model="claude-x", only=["p01-A"], command=command)
        assert counts == {"answered": 0, "rejected": 1}
        rejected = folder / f"readers/p01-A/rejected-{number}.json"
        assert why in json.loads(rejected.read_text())["why"]
    monkeypatch.setenv("MODE", "")
    counts = run_readers(folder, model="claude-x", command=command)
    assert counts == {"answered": 2, "rejected": 0}
    assert run_readers(folder, model="claude-x", command=command)["answered"] == 0
    state = read_state(folder)
    assert not state.open
    assert {v["model"] for c in state.cases.values() for v in c.votes.values()} == {
        "claude-x[1m]"
    }
    # The key is gone, the answers are not: they must not count for new packets.
    (folder / "key.json").unlink()
    with pytest.raises(ContentReadError, match="answer to another packet"):
        build(4)


@pytest.mark.parametrize(
    "maker",
    ["opus", "opus[1m]", "opusplan", "us.anthropic.claude-opus-5", "Sonnet-5", ""],
)
def test_a_reader_is_not_of_the_family_of_a_maker(build, maker):
    folder, key = build(4)
    key["streams"][0]["reviewer_model"] = maker
    (folder / "key.json").write_text(json.dumps(key))
    with pytest.raises(ContentReadError, match="or its reviewer"):
        run_readers(folder, model="claude-x", command=("false",))


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "CLAUDE_CODE_USE_BEDROCK",
    ],
)
def test_no_reader_starts_while_a_key_is_set(build, monkeypatch, name):
    folder, _ = build(4)
    command = (sys.executable, "-c", READER)
    monkeypatch.setenv(name, "x")
    with pytest.raises(ContentReadError, match=f"unset {name}"):
        run_readers(folder, model="claude-x", command=command)
    assert not list(folder.glob("readers/*/re*.json"))
    monkeypatch.setenv(name, "")
    assert run_readers(folder, model="claude-x", command=command)["answered"] == 2


def test_a_reader_has_a_full_model_name_and_three_others_at_most(build):
    folder, _ = build(4)
    with pytest.raises(ContentReadError, match="full name"):
        run_readers(folder, model="opus")
    with pytest.raises(ContentReadError, match="at a time"):
        run_readers(folder, model="claude-x", parallel=5)


def test_a_reader_that_does_not_end_is_rejected(build):
    folder, _ = build(4)
    command = (sys.executable, "-c", "import time; time.sleep(60)")
    counts = run_readers(folder, model="claude-x", command=command, timeout=0.5)
    assert counts == {"answered": 0, "rejected": 2}
    assert "timed out" in (folder / "readers/p01-B/rejected-1.json").read_text()


def test_the_real_reader_has_no_tool_and_no_setting():
    command = list(reads.READER_COMMAND)
    assert command[:4] == ["nice", "-n", "10", "claude"]
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--effort") + 1] == "high"
    assert {"--safe-mode", "--strict-mcp-config", "--print"} <= set(command)


def test_a_changed_prompt_or_protocol_stops_the_read(build, monkeypatch):
    folder, _ = build(4)
    _answer(folder, lambda c, r: None)
    prompt = folder / "readers/p01-A/prompt.txt"
    text = prompt.read_text()
    prompt.write_text(text + "x")
    with pytest.raises(ContentReadError, match="prompt was changed"):
        read_state(folder)
    prompt.write_text(text)
    monkeypatch.setattr(reads, "PROTOCOL_VERSION", 2)
    with pytest.raises(ContentReadError, match="another protocol"):
        read_state(folder)


# -- votes -------------------------------------------------------------------------

F, R, U = "FAULT", "RIGHT", "UNSURE"


@pytest.mark.parametrize(
    "votes, same, engine, result, waits",
    [
        ({"A": R}, {}, {}, "open", "reader B"),
        ({"A": R, "B": R}, {}, {}, "right", None),
        ({"A": U, "B": U}, {}, {}, "unsettled", None),
        ({"A": F, "B": F}, {}, {}, "open", "decision A B"),
        ({"A": F, "B": F}, {"AB": True}, {}, "fault", None),
        ({"A": F, "B": F}, {"AB": False}, {}, "open", "reader C"),
        ({"A": F, "B": R}, {}, {}, "open", "reader C"),
        ({"A": F, "B": U}, {}, {}, "open", "reader C"),
        ({"A": F, "B": R, "C": R}, {}, {}, "right", None),
        ({"A": F, "B": U, "C": U}, {}, {}, "unsettled", None),
        ({"A": F, "B": R, "C": U}, {}, {}, "unsettled", None),
        ({"A": F, "B": R, "C": F}, {}, {}, "open", "decision A C"),
        ({"A": F, "B": R, "C": F}, {"AC": True}, {}, "fault", None),
        ({"A": F, "B": R, "C": F}, {"AC": False}, {}, "unsettled", None),
        ({"A": F, "B": F, "C": R}, {"AB": False}, {}, "unsettled", None),
        ({"A": F, "B": F, "C": F}, {"AB": False, "AC": False}, {}, "open", "B C"),
        ({"A": F, "B": F, "C": F}, {"AB": False, "BC": True}, {}, "fault", None),
        ({"A": F, "B": F}, {"AB": True}, {1: "shown"}, "fault", None),
        ({"A": F, "B": F}, {"AB": True}, {1: "not_mapped"}, "fault", None),
        ({"A": F, "B": F}, {"AB": True}, {1: "not_shown"}, "open", "reader D"),
    ],
)
def test_settling(votes, same, engine, result, waits):
    case = reads.CaseState("c", {}, {r: {"verdict": v} for r, v in votes.items()})
    decided = {("c", tuple(pair)): value for pair, value in same.items()}
    reads._settle(case, decided, {("c", s): v for s, v in engine.items()})
    assert case.result == result
    assert (case.waits_for or "").endswith(waits or "")
    assert bool(case.waits_for) == bool(waits)


@pytest.mark.parametrize(
    "fourth, stage_two, result, waits",
    [
        (R, None, "unsettled", None),
        (F, None, "open", "engine 2"),
        (F, "shown", "fault", None),
        (F, "not_shown", "unsettled", None),
        (F, "not_mapped", "unsettled", None),
    ],
)
def test_a_fault_that_the_engine_does_not_show_needs_a_new_one(
    fourth, stage_two, result, waits
):
    votes = {r: {"verdict": v} for r, v in {"A": F, "B": F, "D": fourth}.items()}
    case = reads.CaseState("c", {}, votes)
    engine = {("c", 1): "not_shown"}
    if stage_two:
        engine[("c", 2)] = stage_two
    reads._settle(case, {("c", ("A", "B")): True}, engine)
    assert (case.result, case.waits_for) == (result, waits)


def test_only_the_votes_that_decide_make_a_close_case():
    votes = {
        r: {"verdict": F, "start": "right", "close": c}
        for r, c in {"A": True, "B": False, "D": False}.items()
    }
    case = reads.CaseState("c", {}, votes)
    engine = {("c", 1): "not_shown", ("c", 2): "shown"}
    reads._settle(case, {("c", ("A", "B")): True}, engine)
    assert (case.fault_by, case.close) == (("D",), False)


def test_a_step_that_was_stopped_can_run_again(build):
    folder, key = build(4)
    case_id = next(i for i in key["cases"] if i.startswith("c"))
    _answer(folder, lambda c, r: F if (c, r) == (case_id, "A") else None)
    (folder / "readers" / "q01-C").mkdir()
    assert next_packets(folder) == ["q01-C"]


def test_two_equal_votes_settle_a_start_and_mixed_ones_do_not():
    def shown(*starts):
        case = reads.CaseState("c", {}, {r: {"start": s} for r, s in zip("AB", starts)})
        return case.start_no_basis, case.start_basis_not_known, case.start_not_shown

    assert shown("basis_not_known", "basis_not_known") == (False, True, True)
    assert shown("no_basis", "no_basis") == (True, False, True)
    assert shown("basis_not_known", "no_basis") == (False, False, True)
    assert shown("basis_not_known", "right") == (False, False, False)


def test_a_whole_read(build, tmp_path):
    folder, key = build(5, controls=2)
    ids = {c["citation"]: i for i, c in key["cases"].items()}
    one, two, three, four, five = (ids[f"us-xx/statute/1-{n}"] for n in range(1, 6))
    controls = sorted(i for i in key["cases"] if i.startswith("k"))
    votes = {
        (one, "B"): F,
        (two, "A"): F,
        (two, "B"): {"close": True, "start_basis": "unchanged-since"},
        (two, "C"): {"verdict": F, "fault_class": "outside_rule"},
        (three, "A"): F,
        (three, "B"): {"verdict": F, "start": "unsure"},
        (three, "D"): R,
        (four, "A"): {"start": "wrong", "close": True},
        (four, "B"): {"start": "wrong", "program": "ssi"},
        (five, "A"): {"start": "no_basis", "start_basis": "snapshot"},
        (five, "B"): {"start": "no_basis", "start_basis": "edition-line"},
        (one, "A"): {"verdict": F, "start_basis": "none"},
        (controls[0], "A"): F,
        (controls[0], "B"): F,
        (controls[1], "A"): F,
    }
    _answer(folder, lambda case, reader: votes.get((case, reader)))
    with pytest.raises(ContentReadError, match="not finished"):
        fold_read(folder, read_on=date(2026, 12, 25))
    lines = {line["case"]: line for line in to_do(read_state(folder))}
    # The controls are scored first: nothing else is shown, no packet is made.
    assert set(lines) == set(controls) and next_packets(folder) == []
    assert lines[controls[0]]["known_fault"] == "the limit is 600"
    _add(folder, "decisions.jsonl", _same(controls[0], "A"))
    _add(folder, "decisions.jsonl", _same(controls[0], "B", False))
    _add(folder, "decisions.jsonl", _same(controls[1], "A"))
    lines = {line["case"]: line for line in to_do(read_state(folder))}
    assert lines[one]["faults"]["A"]["error"] == "some error"
    assert "reason" in lines[one]["faults"]["A"]
    _add(folder, "decisions.jsonl", _same(one, "AB"), _same(three, "AB"))
    _add(folder, "engine.jsonl", _engine(one, 1, "shown"))
    _add(folder, "engine.jsonl", _engine(three, 1, "not_shown"))
    assert next_packets(folder) == ["q01-C", "q01-D"]
    assert next_packets(folder) == []
    prompt = (folder / "readers/q01-C/prompt.txt").read_text()
    assert prompt.count("######## Case ") == 1
    assert "Rule 2:" in prompt.split("--- UNITS NEAR IT")[0]
    _answer(folder, lambda case, reader: votes.get((case, reader)))
    _add(folder, "decisions.jsonl", _same(two, "AC"))
    row = fold_read(folder, read_on=date(2026, 12, 25))
    block = row["streams"]["production"]
    wanted = {
        "cases": 5,
        "read": 4,
        "fault": 2,
        "fault_run": 1,
        "unsettled": 1,
        # Case 2 is a fault; the close vote stood on the losing side.
        "close": 1,
        "start_wrong": 1,
        "start_no_basis": 1,
        "start_basis_not_known": 0,
        "start_not_shown": 2,
        "start_contradicts": 1,
    }
    assert {k: block[k] for k in wanted} == wanted
    assert block["weighted_rate"]["rate"] == 0.5
    assert block["fault_classes"] == {
        "missing_condition": 1,
        "missing_condition/outside_rule": 1,
    }
    # Verdicts: 4 of 5 the same; A has 3 faults, B has 2: chance 12 of 25.
    # Starts: 4 of 5 the same; each has 1 wrong and 1 without a basis, B also
    # has 1 unsure: chance 8 of 25.
    assert block["agreement"] == {
        "cases": 5,
        "verdict": {"same": 0.8, "kappa": 0.6154},
        "start": {"same": 0.8, "kappa": 0.7059},
    }
    assert row["controls"] == {
        "attention": {"shown": 2, "found": 1},
        "miss_estimate": {"shown": 2, "found": 1},
    }
    assert row["cost"]["readers"] == 4 and row["cost"]["rejected"] == 0
    assert str(tmp_path) not in json.dumps(row)
    assert "a household" not in json.dumps(row)


@pytest.mark.parametrize(
    "name, lines, message",
    [
        ("decisions.jsonl", [_same("c001", "AB")] * 2, "decided twice"),
        ("decisions.jsonl", [_same("c999", "AB")], "does not fit"),
        ("decisions.jsonl", [_same("c001", "A")], "does not fit"),
        ("decisions.jsonl", [{**_same("c001", "AB"), "why": ""}], "does not fit"),
        ("engine.jsonl", [_engine("c001", 3, "shown")], "does not fit"),
        ("engine.jsonl", [_engine("c001", 1, "maybe")], "does not fit"),
        ("engine.jsonl", [_engine("c001", 1, "shown")] * 2, "there twice"),
        ("decisions.jsonl", [_same("c001", "AB")], "no FAULT of each"),
        ("decisions.jsonl", [_same("k001", "A")], "no FAULT of each"),
        ("engine.jsonl", [_engine("c001", 1, "shown")], "no settled fault"),
    ],
)
def test_a_wrong_answer_file_is_refused(build, name, lines, message):
    folder, _ = build(4)
    _answer(folder, lambda case, reader: None)
    _add(folder, name, *lines)
    with pytest.raises(ContentReadError, match=message):
        read_state(folder)


# -- the numbers -------------------------------------------------------------------


def test_the_weighted_rate_uses_the_effective_sample():
    assert weighted_rate([(1.0, 0, 0)]) is None
    plain = weighted_rate([(3.0, 80, 8)])
    assert (plain["rate"], plain["effective_cases"]) == (0.1, 80.0)
    assert (plain["low"], plain["high"]) == pytest.approx((0.0515, 0.1851), abs=1e-3)
    mixed = weighted_rate([(1.0, 40, 0), (3.0, 40, 8)])
    assert mixed["rate"] == 0.15 and mixed["effective_cases"] == 64.0


def _finished(build, name, days, faults, cases=22):
    folder, key = build(cases, folder=name, read_id=name, days=days)
    bad = {
        i
        for i, c in key["cases"].items()
        if c["citation"] in {f"us-xx/statute/1-{n}" for n in range(1, faults + 1)}
    }
    _answer(folder, lambda case, reader: F if case in bad else None)
    _add(folder, "decisions.jsonl", *(_same(i, "AB") for i in sorted(bad)))
    return fold_read(folder, read_on=date(2026, 12, days[1]))


def test_the_ledger_and_the_report(build, tmp_path, capsys):
    ledger = tmp_path / "ledger.jsonl"
    first = _finished(build, "w1", (10, 17), 4)
    second = _finished(build, "w2", (17, 24), 2)
    append_row(ledger, first)
    append_row(ledger, second)
    with pytest.raises(ContentReadError, match="already has"):
        append_row(ledger, first)
    with pytest.raises(ContentReadError, match="overlaps"):
        append_row(ledger, {**first, "read_id": "w3"})
    assert (
        encodebench_cli.main(["content-read", "report", "--ledger", str(ledger)]) == 0
    )
    text = capsys.readouterr().out
    assert "2 reads up to 2026-12-24" in text
    # The same 22 units ran in both weeks: they count once in the pass rate, and
    # their 44 modules count in the fault rate.
    assert "| **All** | 100% (85% to 100%) of 22 | 14% (6% to 27%) | 6 of 44 |" in text
    assert "| not named, state statute | " in text
    assert "| attention | 0 of 8 |" in text
    assert "| missing condition | 6 |" in text
    assert "| verdict | 100% of 44 | 1.00, 1.00 |" in text
    assert "| start | 100% of 44 | none, none |" in text
    # Another reader model starts a new line: the older reads do not count.
    third = {**second, "read_id": "w4", "reader_models": ["claude-y"]}
    third["read_on"] = "2026-12-31"
    append_row(ledger, third)  # so it may read the same days again
    assert "1 reads up to 2026-12-31" in report([first, second, third])


def test_a_unit_counts_once_with_its_best_result():
    weeks = [
        {"passed": ["a"], "not_passed": ["b", "c"], "no_rules": ["d", "e"]},
        {"passed": ["b"], "not_passed": ["a", "d"], "no_rules": []},
    ]
    # a and b passed, c and d did not, e has no rule.
    assert reads._queue_rate(weeks) == "50% (15% to 85%) of 4"
    assert reads._queue_rate([]) == "no unit"


def _grouped(row, *groups):
    """The row as if its units were of these groups: (name, read, fault, passed)."""
    row = json.loads(json.dumps(row))
    block = row["streams"]["production"]
    zero = dict.fromkeys(
        ("read", "fault", "fault_run", "unsettled", "close", "start_wrong"), 0
    )
    block["number_groups"] = {
        name: {
            **zero,
            "start_not_shown": 0,
            "read": read,
            "fault": fault,
            "population": passed,
            "queue": {
                "passed": [f"{name}-{n}" for n in range(passed)],
                "not_passed": [],
                "no_rules": [],
            },
        }
        for name, read, fault, passed in groups
    }
    return row


def test_the_report_shows_each_start_answer_in_its_own_column(build):
    starts = ("start_wrong", "start_no_basis", "start_basis_not_known")
    starts += ("start_not_shown",)
    row = _finished(build, "w1", (10, 17), 4)
    for cell in row["streams"]["production"]["cells"].values():
        cell.update(dict.fromkeys(starts, 0))
    cell.update({name: n for n, name in enumerate(starts, 1)})
    lines = report([row]).splitlines()
    at = next(n for n, line in enumerate(lines) if line.startswith("| Program"))
    head, rule, first = lines[at : at + 3]
    assert head.count("|") == rule.count("|") == first.count("|")
    assert head.endswith(
        "| Start wrong | Start without basis | Start basis not known | Start not shown |"
    )
    assert next(line for line in lines if "**All" in line).endswith("| 1 | 2 | 3 | 4 |")
    # A read that asked for one of the two new answers only.
    del cell["start_basis_not_known"]
    lines = report([row]).splitlines()
    assert next(line for line in lines if "**All" in line).endswith("| 1 | 2 | - | 4 |")


def test_the_report_keeps_the_groups_apart(build):
    old = _finished(build, "w1", (10, 17), 4)
    new = _finished(build, "w2", (17, 24), 2)
    assert new["streams"]["production"]["number_groups"] == {}
    assert "Demanded numbers" not in report([old, new])

    del old["streams"]["production"]["number_groups"]  # a row from before
    new = _grouped(new, ("no demanded number", 20, 1, 40), ("3 or more", 2, 1, 4))
    text = report([old, new])
    lines = [line for line in text.splitlines() if line.startswith("| ")]
    named = [line.split(" | ")[0] for line in lines[1:5]]
    assert named == [
        "| **All, as run**",
        "| Demanded numbers: no demanded number",
        "| Demanded numbers: 3 or more",
        "| Demanded numbers: read without groups",
    ]
    assert "of 40 | 5% (1% to 24%) | 1 of 20 |" in lines[2]
    # The groups of `_grouped` stand for an older brief: it did not ask.
    assert lines[2].endswith("| 0 | - | - | 0 |")
    assert "of 4 | fewer than 20 cases | 1 of 2 |" in lines[3]
    assert "| 4 of 22 |" in lines[4]
    assert "only inside one of the three counted groups" in text
    # Another weight of a case changes the rate over two reads.
    twice = _grouped(new, ("no demanded number", 20, 10, 40))
    twice = {**twice, "read_id": "w3", "read_on": "2026-12-31"}
    twice["streams"]["production"]["case_weight"] = 99
    alone = report([new]).split("no demanded number | ")[1].split("\n")[0]
    both = report([new, twice]).split("no demanded number | ")[1].split("\n")[0]
    assert "5% (" in alone and "11 of 40" in both and "28% (" not in both
    # The weights also hold for the reads without groups: 40 of 40 and 0 of 40.
    light, heavy = (json.loads(json.dumps(old)) for _ in range(2))
    for row, read, fault, weight in ((light, 40, 40, 1), (heavy, 40, 0, 99)):
        row["read_id"] = f"weight-{weight}"
        block = row["streams"]["production"]
        block["case_weight"] = weight
        (cell,) = block["cells"].values()
        cell.update(read=read, fault=fault)
    text = report([light, heavy, new]).split("read without groups | ")[1]
    assert "40 of 80" in text.split("\n")[0] and "| 1% (" in text.split("\n")[0]
    # A unit without a count stays in the report.
    uncounted = _grouped(new, ("1 or 2", 20, 1, 40), ("not counted", 20, 1, 40))
    assert "| Demanded numbers: not counted |" in report([uncounted])


def test_a_read_counts_the_faults_of_each_group(build, capsys):
    listed = {f"us-xx/statute/1-{n}": [1, 2, 3] * (n % 2) for n in range(1, 25)}
    folder, key = build(24, folder="groups", numbers=listed)
    names = ["no demanded number", "3 or more"]
    cases = [i for i, c in key["cases"].items() if c.get("number_group") == names[0]]
    assert len(cases) == 12
    (about,) = key["streams"]
    about["number_files"] = ["f" * 64]
    (folder / "key.json").write_text(json.dumps(key))
    _answer(folder, lambda case, reader: F if case == cases[0] else None)
    _add(folder, "decisions.jsonl", _same(cases[0], "AB"))
    block = fold_read(folder, read_on=date(2026, 12, 24))["streams"]["production"]
    assert {
        n: (g["read"], g["fault"], g["population"])
        for n, g in block["number_groups"].items()
    } == {names[0]: (12, 1, 12), names[1]: (12, 0, 12)}
    assert block["number_files"] == ["f" * 64]
    prompts = "".join(p.read_text() for p in folder.glob("readers/*/prompt.txt"))
    assert prompts and not any(name in prompts for name in names)
    capsys.readouterr()
    fold = ["content-read", "fold", str(folder), "--read-on", "2026-12-24"]
    assert encodebench_cli.main(fold) == 0
    printed = json.loads(capsys.readouterr().out)["streams"]["production"]
    assert "number_groups" not in printed and printed["number_files"] == ["f" * 64]


def test_a_stream_from_before_the_groups_is_folded(build):
    folder, key = build(4, folder="before")
    (about,) = key["streams"]
    del about["number_groups"]
    for case in key["cases"].values():
        case.pop("number_group", None)
    (folder / "key.json").write_text(json.dumps(key))
    _answer(folder, lambda case, reader: None)
    row = fold_read(folder, read_on=date(2026, 12, 24))
    assert row["streams"]["production"]["number_groups"] == {}
    assert "| **All** |" in report([row])


def test_a_small_cell_shows_no_rate(build):
    row = _finished(build, "w1", (10, 17), 1, cases=5)
    text = report([row])
    assert "| **All** | 100% (57% to 100%) of 5 | 20% (4% to 62%) | 1 of 5 |" in text
    assert "of 5 | fewer than 20 cases | 1 of 5 |" in text


# -- a run of a panel --------------------------------------------------------------


def _run_files(tmp_path, run_id="reference-1", units=("1-1", "1-2")):
    row = {"run_id": run_id, "encoder": {"version": VERSION}, "per_unit": []}
    records = []
    for name in (*units, "1-9"):
        citation = f"us-xx/statute/{name}"
        path = tmp_path / run_id / "attempts" / name / "unit.yaml"
        path.parent.mkdir(parents=True)
        path.write_text(_module(citation))
        row["per_unit"].append(
            {
                "citation": citation,
                "reviewer_yes": True,
                "gate_pass": True,
                "kind": "duty_control" if name == "1-9" else "computed_rule",
            }
        )
        records.append(
            {
                "run_id": run_id,
                "kind": "attempt",
                "artifact": {"rulespec_sha256": sha256(path.read_bytes())},
                "unit": {"citation": citation},
                "context": {"policy_repo_commit": "a" * 40},
                "runner": {"model": "gpt-6"},
            }
        )
    return row, records, tmp_path / run_id


def test_a_run_gives_its_reviewed_passes_without_controls(tmp_path):
    row, records, run_dir = _run_files(tmp_path, "r", ("1-1", "1-2", "1-3"))
    row["per_unit"][1]["reviewer_yes"] = False
    row["per_unit"][2]["gate_pass"] = False
    stream = run_cases("core", row, records, run_dir, reviewer_model="gpt-6")
    assert [c["citation"] for c in stream["cases"]] == ["us-xx/statute/1-1"]
    assert Path(stream["cases"][0]["module"]).is_file()
    assert stream["reference_run_id"] == "r"
    with pytest.raises(ContentReadError, match="not of the run"):
        run_cases(
            "core",
            {**row, "run_id": "other"},
            records,
            run_dir,
            reviewer_model="gpt-6",
        )


def test_core_reads_are_paired_on_the_units_of_both(tmp_path, release):
    rows = []
    for number, units in enumerate((("1-1", "1-2", "1-3"), ("1-1", "1-2")), 1):
        files = _run_files(tmp_path, f"reference-{number}", units)
        stream = run_cases("core", *files, reviewer_model="gpt-6")
        folder = tmp_path / f"core-{number}"
        key = build_packets(
            folder,
            [stream],
            [],
            release,
            read_id=f"core-{number}",
            seed=1,
            allow_missing_controls=True,
        )
        bad = {
            i
            for i, c in key["cases"].items()
            if number == 1 and c["citation"] == "us-xx/statute/1-1"
        }
        _answer(folder, lambda c, r, bad=bad: F if c in bad else None)
        _add(folder, "decisions.jsonl", *(_same(i, "AB") for i in bad))
        rows.append(fold_read(folder, read_on=date(2026, 12, 24 + number)))
    text = report(rows)
    assert "Core: 0 faults of 2 cases read." in text
    assert "2 pairs, 1 better, 0 worse. 1 units have no pair" in text
    ledger = tmp_path / "ledger.jsonl"
    append_row(ledger, rows[0])
    with pytest.raises(ContentReadError, match="already holds run"):
        append_row(ledger, {**rows[0], "read_id": "again"})


def test_the_commands_from_sample_to_fold(tmp_path, release, monkeypatch, capsys):
    from axiom_encode.harness import encodebench_content_cli as cli

    path = tmp_path / "u.yaml"
    path.write_text(_module("us-xx/statute/1-1"))
    record = _attempt(
        "us-xx/statute/1-1",
        candidate_path=str(path),
        candidate_sha256=sha256(path.read_bytes()),
        attempt=1,
    )
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(record) + "\n")
    folder = tmp_path / "read"
    sample = folder / "sample.json"
    asked = []

    def bind(corpus, pins, roots):
        asked.append((corpus, pins, roots))
        return release

    monkeypatch.setattr(cli, "bind_release", bind)

    def run(*words) -> int:
        return encodebench_cli.main(["content-read", *map(str, words)])

    drawing = ("sample", "--queue-results", results, "--first-day", "2026-12-17")
    drawing += ("--end-day", "2026-12-24", "--seed", 3, "--out", sample)
    drawing += ("--reviewer-model", "gpt-6")
    assert run(*drawing) == 0
    assert run(*drawing) == 2  # a sample is drawn once
    building = ("packets", folder, "--stream", sample, "--read-id", "w1", "--seed", 1)
    building += ("--corpus", "c", "--release", "n", "--release-content-sha256", "d")
    building += ("--trust-roots", "t")
    assert run(*building) == 2  # no controls
    assert run(*building, "--allow-missing-controls") == 0
    pins = {"release": "n", "release_content_sha256": "d"}
    assert asked[-1] == (Path("c"), pins, Path("t"))
    _answer(folder, lambda case, reader: None)
    assert run("next", folder) == 0
    ledger = tmp_path / "ledger.jsonl"
    folding = ("fold", folder, "--read-on", "2026-12-25", "--ledger", ledger)
    assert run(*folding) == 0
    assert run(*folding) == 2  # one row per read
    assert len(ledger.read_text().splitlines()) == 1
    assert "0 of 1" in report(reads.read_rows(ledger))
    capsys.readouterr()
