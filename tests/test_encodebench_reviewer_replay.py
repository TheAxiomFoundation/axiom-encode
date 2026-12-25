"""Reviewer replays: the case index, the kit reader, the record and the rates.

Kits, modules and citations are invented.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_reviewer_replay as rr
from axiom_encode.yaml_serialization import safe_dump_yaml

INDEX = (
    Path(__file__).resolve().parents[1] / "benchmarks/encodebench_reviewer_cases.yaml"
)
LABELS = {"from": "readers", "readers": 2, "agree": 2, "read_on": "2026-12-24"}
FILES = ("module.yaml", "module.test.yaml", "source.txt", "surrounding.json")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


CODE = _sha("code")


def _digests(unit: str) -> dict[str, str]:
    return {name: _sha(f"{unit} {name}") for name in FILES}


def _case(unit: str, label: str, **over) -> dict:
    files = _digests(unit)
    return {
        "id": f"case-{unit}",
        "citation": f"us-xx/statute/{unit}",
        "label": label,
        "found_by": rr.REVIEWER_ANSWER,
        "inputs": {
            "module_sha256": files["module.yaml"],
            "tests_sha256": files["module.test.yaml"],
            "source_sha256": files["source.txt"],
        },
        "labels": LABELS,
        **over,
    }


def _index(folder: Path, *cases, **over) -> Path:
    path = folder / "cases.yaml"
    data = {"schema": rr.CASES_SCHEMA, "cases": copy.deepcopy(list(cases)), **over}
    path.write_text(safe_dump_yaml(data))
    return path


def _call(unit, arm, verdict, rep=1, attempt=1, **over) -> dict:
    return {
        "unit": unit,
        "group": "any",
        "arm": arm,
        "rep": rep,
        "attempt": attempt,
        "score": None if verdict == "error" else 8.0,
        "verdict": verdict,
        "error": None,
        "issues": [],
        "raw_output": "{}",
        "prompt_sha256": _sha("prompt"),
        "backend": "claude",
        "model": "opus",
        "seconds": 9.5,
        "ended": "2026-12-25T01:47:30+0100",
        **over,
    }


def _kit(folder: Path, calls, *, scores=None, units=None, plan=None) -> Path:
    """A kit with the results of one backend; ``plan`` adds keys to its unit lines."""
    kit = folder / "2026-01-01-kit"
    (kit / "results").mkdir(parents=True)
    names = units or sorted({call["unit"] for call in calls})
    lines = [
        {
            "unit": name,
            "citation": f"us-xx/statute/{name}",
            "sha256": _digests(name),
            "incomplete": False,
            "reps": 1,
            **(plan or {}).get(name, {}),
        }
        for name in names
    ]
    _write_lines(kit / "units.jsonl", lines)
    (kit / "src.sha256").write_text(CODE + "\n")
    _write_lines(kit / "results" / "claude.jsonl", calls)
    if scores is not None:
        reader = kit / "reader" / "claude"
        reader.mkdir(parents=True)
        key = {f"c{n}": list(cell) for n, cell in enumerate(scores)}
        (kit / "reader" / "KEY-claude.json").write_text(json.dumps(key))
        rows = [f"c{n}\t{value}\twhy" for n, value in enumerate(scores.values())]
        (reader / "SCORES.tsv").write_text("\n".join(["id\tnames_it\treason", *rows]))
    return kit


def _write_lines(path: Path, lines) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


BAD = _case("bad", rr.KNOWN_BAD)
GOOD = _case("good", rr.KNOWN_GOOD)


def _read(tmp_path, calls, cases=(BAD, GOOD), **kit) -> rr.KitRun:
    scored = kit.get("scores") is not None
    return rr.read_kit(
        _kit(tmp_path, calls, **kit),
        "claude",
        rr.load_cases(_index(tmp_path, *cases)),
        reason_column="names_it" if scored else None,
    )


# --- The index -------------------------------------------------------------


def test_the_committed_index_loads_and_names_no_local_path():
    cases = rr.load_cases(INDEX)
    assert {case.label for case in cases} == {rr.KNOWN_BAD, rr.KNOWN_GOOD}
    text = INDEX.read_text(encoding="utf-8")
    assert "/Users/" not in text and "~" not in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"label": "bad"}, "label"),
        ({"found_by": "chance"}, "found_by"),
        ({"citation": ""}, "id and citation"),
        ({"labels": {**LABELS, "readers": 1}}, "two readers"),
        ({"labels": {**LABELS, "agree": 1}}, "agree"),
        ({"labels": {**LABELS, "agree": 3}}, "agree"),
        ({"labels": {**LABELS, "from": "author"}}, "from: readers"),
        ({"labels": {**LABELS, "read_on": "today"}}, "read_on"),
        ({"inputs": {**BAD["inputs"], "module_sha256": "abc"}}, "three sha256"),
        ({"inputs": {}}, "exactly the keys"),
        ({"note": 1}, "exactly the keys"),
    ],
)
def test_a_malformed_case_is_refused(tmp_path, change, message):
    with pytest.raises(rr.ReplayError, match=message):
        rr.load_cases(_index(tmp_path, {**BAD, **change}))


def test_an_index_holds_each_case_once(tmp_path):
    with pytest.raises(rr.ReplayError, match="repeated id"):
        rr.load_cases(_index(tmp_path, BAD, {**GOOD, "id": BAD["id"]}))
    twin = {**BAD, "id": "twin", "label": rr.KNOWN_GOOD}
    with pytest.raises(rr.ReplayError, match="same files"):
        rr.load_cases(_index(tmp_path, BAD, twin))
    with pytest.raises(rr.ReplayError, match="no cases"):
        rr.load_cases(_index(tmp_path))
    with pytest.raises(rr.ReplayError, match="schema"):
        rr.load_cases(_index(tmp_path, BAD, schema="other/v1"))


# --- The kit reader --------------------------------------------------------


def test_a_record_states_the_case_the_view_and_the_reviewer(tmp_path):
    guidance = {"A": _sha("no heading"), "B": _sha("heading")}
    run = _read(
        tmp_path,
        [_call(*call) for call in (("bad", "A", "no"), ("bad", "B", "yes"))],
        scores={("bad", "A", 1): "true"},
        plan={"bad": {"guidance_sha256": guidance}},
    )
    record, other = run.records
    assert other["inputs"]["guidance_sha256"] == guidance["B"]
    assert record["case"]["id"] == "case-bad"
    assert record["inputs"] == {
        **BAD["inputs"],
        "surrounding_sha256": _digests("bad")["surrounding.json"],
        "guidance_sha256": guidance["A"],
        "context_incomplete": False,
    }
    assert record["reviewer"]["code_sha256"] == CODE
    assert record["reviewer"]["prompt_sha256"] == _sha("prompt")
    assert record["run_id"] == "2026-01-01-kit/claude"
    assert (record["verdict"], record["reason_match"]) == ("no", True)
    assert record["timing"] == {
        "ended_at": "2026-12-25T01:47:30+01:00",
        "wall_seconds": 9.5,
    }


def test_a_list_of_source_digests_gets_its_own_digest(tmp_path):
    kit = _kit(tmp_path, [_call("bad", "A", "yes")])
    (kit / "src.sha256").write_text("a  one.py\nb  two.py\n")
    run = rr.read_kit(kit, "claude", rr.load_cases(_index(tmp_path, BAD)))
    assert run.records[0]["reviewer"]["code_sha256"] == _sha("a  one.py\nb  two.py\n")


def test_a_unit_with_another_file_is_no_case_and_its_verdicts_are_shown(tmp_path):
    case = copy.deepcopy(BAD)
    case["inputs"]["tests_sha256"] = _sha("newer tests")
    calls = [_call("bad", "A", "no"), _call("bad", "A", "no", 2)]
    run = _read(tmp_path, [*calls, _call("good", "A", "yes")], (case, GOOD))
    assert [r["case"]["id"] for r in run.records] == ["case-good"]
    assert rr.summarize(run)["units_without_a_case"] == {"bad": {"A": {"no": 2}}}


def test_a_unit_must_have_the_citation_of_its_case(tmp_path):
    with pytest.raises(rr.ReplayError, match="another citation"):
        _read(
            tmp_path,
            [_call("bad", "A", "yes")],
            plan={"bad": {"citation": "us-xx/statute/9"}},
        )


def test_two_units_of_one_case_are_refused(tmp_path):
    calls = [_call("bad", "A", "no"), _call("twin", "A", "yes")]
    same = {"citation": BAD["citation"], "sha256": _digests("bad")}
    with pytest.raises(rr.ReplayError, match="two units"):
        _read(tmp_path, calls, plan={"twin": same})


def test_a_cut_off_view_is_void_and_an_error_stays_an_error(tmp_path):
    run = _read(
        tmp_path,
        [_call("bad", "A", "no"), _call("bad", "B", "error")],
        plan={"bad": {"incomplete": True}},
    )
    assert [r["verdict"] for r in run.records] == ["void", "error"]
    arms = rr.summarize(run)["arms"]
    assert arms["A"]["unanswered"] == arms["B"]["unanswered"] == ["case-bad"]
    assert arms["A"]["known_bad_refused"]["of"] == 0


@pytest.mark.parametrize(
    ("view", "verdict"),
    [({"incomplete": None}, "no"), ({"incomplete": {"pieces": 1}}, "void")],
)
def test_the_stored_view_says_whether_it_was_cut_off(tmp_path, view, verdict):
    kit = _kit(tmp_path, [_call("bad", "A", "no")])
    unit = json.loads((kit / "units.jsonl").read_text())
    unit.pop("incomplete")
    stored = json.dumps(view)
    unit["sha256"]["surrounding.json"] = _sha(stored)
    _write_lines(kit / "units.jsonl", [unit])
    cases = rr.load_cases(_index(tmp_path, BAD))
    with pytest.raises(rr.ReplayError, match="nothing says"):
        rr.read_kit(kit, "claude", cases)
    folder = kit / "units" / "bad"
    folder.mkdir(parents=True)
    (folder / "surrounding.json").write_text(stored)
    assert rr.read_kit(kit, "claude", cases).records[0]["verdict"] == verdict
    (folder / "surrounding.json").write_text(stored + " ")
    with pytest.raises(rr.ReplayError, match="another file"):
        rr.read_kit(kit, "claude", cases)


def _without(name: str) -> dict:
    call = _call("bad", "A", "yes")
    call.pop(name)
    return call


@pytest.mark.parametrize(
    ("calls", "message"),
    [
        ([_call("bad", "A", "yes")] * 2, "stands twice"),
        (
            [_call("bad", "A", "no"), _call("bad", "A", "yes", attempt=2)],
            "repeated after an answer",
        ),
        ([_without("prompt_sha256")], "lacks"),
        ([_call("bad", "A", "maybe")], "verdict 'maybe'"),
        ([_call("bad", "A", "yes", score=None)], "needs its score"),
        ([_call("bad", "A", "yes", model=None)], "backend and the model"),
        ([_call("bad", "A", "yes", ended="2026-12-25T01:47:30")], "with its zone"),
        ([_call("bad", "A", "yes", ended=None)], "with its zone"),
        ([_call("bad", "A", "yes", seconds=-1)], "wall_seconds"),
        ([_call("other", "A", "yes")], "no call of the kit"),
    ],
)
def test_a_kit_with_a_wrong_line_is_refused(tmp_path, calls, message):
    with pytest.raises(rr.ReplayError, match=message):
        _read(tmp_path, calls)


def test_a_result_of_an_unlisted_unit_is_refused(tmp_path):
    with pytest.raises(rr.ReplayError, match="unknown unit"):
        _read(tmp_path, [_call("bad", "A", "yes")], units=["good"])


def test_a_reader_sheet_must_fit_the_key(tmp_path):
    kit = _kit(tmp_path, [_call("bad", "A", "no")], scores={("bad", "A", 1): "maybe"})
    cases = rr.load_cases(_index(tmp_path, BAD))
    sheet = kit / "reader" / "claude" / "SCORES.tsv"
    for text, column, message in (
        (sheet.read_text(), "names_it", "true, false or unclear"),
        (sheet.read_text(), "other", "no column other"),
        ("line\tnames_it\nc0\ttrue\n", "names_it", "no column id"),
        ("id\tnames_it\nc9\ttrue\n", "names_it", "no line c9"),
        ("id\tnames_it\nc0\ttrue\nc0\ttrue\n", "names_it", "stands twice"),
    ):
        sheet.write_text(text)
        with pytest.raises(rr.ReplayError, match=message):
            rr.read_kit(kit, "claude", cases, reason_column=column)


# --- The record ------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("reason_match",), True, "only for a no on a known-bad"),
        (("reason_match",), "perhaps", "true, false, unclear"),
        (("inputs", "context_incomplete"), True, "cut-off view"),
        (("inputs", "surrounding_sha256"), "abc", "surrounding"),
        (("inputs", "guidance_sha256"), "abc", "guidance"),
        (("reviewer", "cli_sha256"), "abc", "cli_sha256"),
        (("reviewer", "cli_version"), "", "cli_version"),
        (("tokens",), {"input": 1}, "exactly the keys"),
        (("tokens",), {"input": 1, "output": -1}, "tokens: numbers"),
        (("timing", "wall_seconds"), float("inf"), "wall_seconds"),
        (("inputs", "module_sha256"), "abc", "three sha256"),
        (("inputs", "context_incomplete"), None, "context_incomplete"),
        (("reviewer", "code_sha256"), "abc", "code_sha256"),
        (("score",), None, "needs its score"),
        (("run_id",), "", "run_id and arm"),
        (("attempt",), 0, "rep, attempt"),
        (("rep",), 0, "rep, attempt"),
        (("schema",), "other/v1", "schema"),
    ],
)
def test_a_wrong_record_is_refused(tmp_path, path, value, message):
    record = _read(tmp_path, [_call("good", "A", "no")]).records[0]
    rr.validate_record(record)
    target = record
    for name in path[:-1]:
        target = target[name]
    target[path[-1]] = value
    with pytest.raises(rr.ReplayError, match=message):
        rr.validate_record(record)


# --- The rates -------------------------------------------------------------


def _calls(unit, arm, *verdicts) -> list[dict]:
    return [_call(unit, arm, v, rep) for rep, v in enumerate(verdicts, start=1)]


def _arm(tmp_path, calls, **kit):
    return rr.summarize(_read(tmp_path, calls, **kit))["arms"]["A"]


def test_a_case_is_refused_by_more_than_half_of_its_answers(tmp_path):
    calls = _calls("bad", "A", "no", "yes") + _calls("good", "A", "no", "no", "yes")
    arm = _arm(tmp_path, calls)
    assert (arm["known_bad_refused"]["n"], arm["known_bad_refused"]["of"]) == (0, 1)
    assert arm["known_good_refused"] == {
        "n": 1,
        "of": 1,
        "rate": 1.0,
        "interval": [0.2065, 1.0],
    }


def test_a_repeated_error_counts_with_its_last_attempt(tmp_path):
    calls = [
        _call("bad", "A", "no", 1, 2),
        _call("bad", "A", "error", 1, 1),
        _call("bad", "A", "error", 2, 1),
        _call("bad", "A", "error", 2, 2),
    ]
    arm = _arm(tmp_path, calls, plan={"bad": {"reps": 2}})
    assert arm["calls"] == {"no": 1, "error": 1}
    assert (arm["calls_planned"], arm["calls_answered"]) == (2, 1)
    assert arm["repeated_errors"] == 2
    assert arm["known_bad_refused"]["n"] == 1


def test_the_right_reason_needs_more_than_half_of_the_answers(tmp_path):
    calls = _calls("bad", "A", "no", "no", "yes")
    cells = {("bad", "A", 1): "true", ("bad", "A", 2): "Unclear "}
    arm = _arm(tmp_path, calls, scores=cells)
    assert arm["known_bad_refused"]["n"] == 1
    assert arm["known_bad_refused_for_the_right_reason"]["n"] == 0
    assert arm["noes_with_an_unclear_reason"] == 1


def test_one_right_no_of_two_answers_refuses_nothing(tmp_path):
    calls = _calls("bad", "A", "no", "yes")
    arm = _arm(tmp_path, calls, scores={("bad", "A", 1): "true"})
    assert arm["known_bad_refused"]["n"] == 0
    assert arm["known_bad_refused_for_the_right_reason"]["n"] == 0


def test_no_rate_of_right_reasons_while_a_no_is_unread(tmp_path):
    calls = _calls("bad", "A", "no", "no")
    arm = _arm(tmp_path, calls, scores={("bad", "A", 1): "true"})
    assert arm["known_bad_refused_for_the_right_reason"] is None
    assert arm["noes_without_a_read_reason"] == 1


def test_a_case_without_a_call_is_unanswered_unless_it_was_not_planned(tmp_path):
    calls = [_call("bad", "A", "no"), _call("bad", "B", "no")]
    bad = {"reps": {"A": 1, "B": 1, "C": 1}}
    run = _read(
        tmp_path,
        calls,
        units=["bad", "good"],
        plan={"bad": bad, "good": {"reps": {"A": 0, "B": 3}}},
    )
    arms = rr.summarize(run)["arms"]
    assert arms["A"]["unanswered"] == []
    assert arms["B"]["unanswered"] == ["case-good"]
    assert (arms["B"]["calls_planned"], arms["B"]["calls_answered"]) == (4, 1)
    # An arm that the kit planned and did not reach.
    assert (arms["C"]["calls_planned"], arms["C"]["unanswered"]) == (1, ["case-bad"])


@pytest.mark.parametrize("reps", ["3", None, {"A": -1}, True])
def test_the_plan_of_a_unit_is_a_number(tmp_path, reps):
    with pytest.raises(rr.ReplayError, match="number of calls"):
        _read(tmp_path, [_call("bad", "A", "no")], plan={"bad": {"reps": reps}})


def test_a_unit_line_without_a_needed_key_is_refused(tmp_path):
    kit = _kit(tmp_path, [_call("bad", "A", "no")])
    cases = rr.load_cases(_index(tmp_path, BAD))
    path = kit / "units.jsonl"
    line = json.loads(path.read_text())
    for name in ("unit", "citation", "sha256"):
        _write_lines(path, [{k: v for k, v in line.items() if k != name}])
        with pytest.raises(rr.ReplayError, match=f"line 1 lacks .'{name}'"):
            rr.read_kit(kit, "claude", cases)
    path.unlink()
    with pytest.raises(rr.ReplayError, match="not in the kit"):
        rr.read_kit(kit, "claude", cases)


def test_a_unit_stands_once_in_the_kit(tmp_path):
    with pytest.raises(rr.ReplayError, match="bad stands twice"):
        _read(tmp_path, [_call("bad", "A", "no")], units=["bad", "bad"])


NAMES = ("one", "two", "three", "four", "five", "six", "seven")
BOTH = _case("both", rr.KNOWN_BAD)


def test_two_arms_are_compared_case_by_case(tmp_path):
    """Arm B alone refuses six cases, arm A alone one, both one; one has no pair."""
    cases = [_case(name, rr.KNOWN_BAD) for name in NAMES]
    calls = [_call("one", "A", "no"), _call("one", "B", "yes")]
    for name in NAMES[1:]:
        calls += [_call(name, "A", "yes"), _call(name, "B", "no")]
    calls += [_call("both", "A", "no"), _call("both", "B", "no")]
    calls += [_call("good", "A", "yes"), _call("good", "B", "error")]
    paired = rr.summarize(_read(tmp_path, calls, (*cases, BOTH, GOOD)))["paired"]
    assert paired[rr.KNOWN_BAD] == {
        "cases": 8,
        "refused_only_by_A": ["case-one"],
        "refused_only_by_B": sorted(f"case-{name}" for name in NAMES[1:]),
        "exact_p": 0.125,
    }
    assert paired[rr.KNOWN_GOOD]["cases"] == 0


def test_three_arms_have_no_pair(tmp_path):
    run = _read(tmp_path, [_call("bad", arm, "no") for arm in "ABC"])
    assert "paired" not in rr.summarize(run)


@pytest.mark.parametrize(
    ("found_by", "describes"),
    [
        ((rr.INDEPENDENT, rr.INDEPENDENT), True),
        ((rr.INDEPENDENT, rr.REVIEWER_ANSWER), False),
    ],
)
def test_only_independent_cases_describe_the_reviewer(tmp_path, found_by, describes):
    cases = [
        {**case, "found_by": f} for case, f in zip((BAD, GOOD), found_by, strict=True)
    ]
    calls = [_call("bad", "A", "no"), _call("good", "A", "yes")]
    summary = rr.summarize(_read(tmp_path, calls, cases))
    assert summary["rates_describe_the_reviewer"] is describes


# --- The command -----------------------------------------------------------


def _command(tmp_path, kit, *more) -> int:
    index = _index(tmp_path, BAD, GOOD)
    options = ["--kit", str(kit), "--reviewer-cases", str(index), *more]
    return encodebench_cli.main(["kit-records", *options])


def test_the_command_writes_the_records_of_each_backend(tmp_path, capsys):
    calls = [_call("bad", "A", "no"), _call("good", "A", "yes")]
    kit = _kit(tmp_path, [*calls, _call("other", "A", "yes")])
    other = {"backend": "codex", "model": "sol"}
    _write_lines(kit / "results" / "codex.jsonl", [_call("bad", "A", "yes", **other)])
    out = tmp_path / "out"

    assert _command(tmp_path, kit, "--check") == 0
    lines = list(map(json.loads, capsys.readouterr().out.splitlines()))
    assert [line["written"] for line in lines] == [False, False]
    assert not out.exists()

    options = ("--cli-version", "2.1.0", "--out-dir", str(out))
    assert _command(tmp_path, kit, *options) == 0
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert first["units_without_a_case"] == {"other": {"A": {"yes": 1}}}
    assert (first["backend"], second["backend"]) == ("claude", "codex")
    assert second["arms"]["A"]["unanswered"] == ["case-good"]
    records = [
        json.loads(line)
        for name in ("claude", "codex")
        for line in (out / f"reviewer-{name}.jsonl").read_text().splitlines()
    ]
    assert [r["reviewer"]["backend"] for r in records] == ["claude", "claude", "codex"]
    for record in records:
        rr.validate_record(record)
        assert record["reviewer"]["cli_version"] == "2.1.0"
    assert not (kit / "records").exists()


def test_the_command_reads_the_reasons(tmp_path, capsys):
    kit = _kit(tmp_path, [_call("bad", "A", "no")], scores={("bad", "A", 1): "true"})
    assert _command(tmp_path, kit, "--check", "--reason-column", "names_it") == 0
    arm = json.loads(capsys.readouterr().out)["arms"]["A"]
    assert arm["known_bad_refused_for_the_right_reason"]["n"] == 1


def test_the_command_writes_nothing_when_one_backend_fails(tmp_path, capsys):
    kit = _kit(tmp_path, [_call("bad", "A", "no")])
    _write_lines(kit / "results" / "codex.jsonl", [_call("bad", "A", "maybe")])
    assert _command(tmp_path, kit, "--out-dir", str(tmp_path / "out")) == 2
    assert not (tmp_path / "out").exists()
    assert "verdict 'maybe'" in capsys.readouterr().err


def test_the_command_refuses_options_that_it_would_ignore(tmp_path, capsys):
    kit = _kit(tmp_path, [_call("bad", "A", "no")])
    assert _command(tmp_path, kit) == 2
    assert "needs --out-dir" in capsys.readouterr().err
    assert _command(tmp_path, kit, "--check", "--arm", "A") == 2
    assert "kit of the encoder" in capsys.readouterr().err
