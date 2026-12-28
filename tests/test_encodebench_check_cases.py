"""Check cases: the index, the bundle and the three families of runners.

Sources, modules and cases are invented.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode.harness import encodebench_check_cases as cc
from axiom_encode.harness import encodebench_cli
from axiom_encode.harness.encodebench_starts import NO_RELEASE
from axiom_encode.yaml_serialization import safe_dump_yaml
from tests.test_encodebench_starts import PRINTED, SILENT, STATUTE
from tests.test_exception_pair_clause_comparison import (
    NET_CASES,
    NET_CITATION,
    NET_SOURCE,
    _net_module,
)

INDEX = Path(__file__).resolve().parents[1] / "benchmarks/encodebench_check_cases.yaml"
WITHOUT_BASIS = cc.START_CHECKS[0]
CORPUS = {"release": "test-release", "release_content_sha256": "0" * 64}
READERS = {"from": "readers", "readers": 2, "read_on": "2026-12-24"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _add(bundle: Path, case_id: str, check: str, citation: str, texts, **over) -> dict:
    """Write the files of one case; returns its entry for the index."""
    folder = bundle / case_id
    folder.mkdir(parents=True)
    names = {"module": "module.yaml", "tests": "tests.yaml", "source": "source.txt"}
    for name, text in texts.items():
        (folder / names[name]).write_bytes(text.encode())
    return {
        "id": case_id,
        "citation": citation,
        "check": check,
        "expect": "accept",
        "status": "active",
        "inputs": {f"{name}_sha256": _sha(text) for name, text in texts.items()},
        "labels": READERS,
        **over,
    }


def _index(folder: Path, *cases, **over) -> Path:
    path = folder / "index.yaml"
    data = {"schema": cc.INDEX_SCHEMA, "corpus": CORPUS, "cases": list(cases), **over}
    path.write_text(safe_dump_yaml({k: v for k, v in data.items() if v is not None}))
    return path


def _pair(bundle, case_id="pair-right", cases=NET_CASES, module=None, **over) -> dict:
    texts = {
        "module": module or _net_module(),
        "tests": safe_dump_yaml(copy.deepcopy(cases)),
        "source": NET_SOURCE,
    }
    return _add(bundle, case_id, cc.PAIRED_CASES, NET_CITATION, texts, **over)


ONE_SIDED = [case for case in NET_CASES if case["name"] != "below_minimum"]


@pytest.fixture
def start(tmp_path):
    """One start case on a unit of an invented release; returns (entry, release)."""
    from tests.test_evals import _write_test_corpus_release

    def write(
        case_start,
        *,
        body=PRINTED,
        starts=("2024-07-01",),
        metadata=None,
        form="rulespec/v1",
        **over,
    ):
        row = {
            "citation_path": STATUTE,
            "body": body,
            "source_as_of": "2026-07-17",
            "expression_date": "2026-07-17",
            "metadata": metadata or {},
        }
        release = _write_test_corpus_release(tmp_path / "corpus", [row])
        rules = [
            {
                "name": f"limit_{n}",
                "kind": "parameter",
                "versions": [{"effective_from": s, "formula": "500"}],
            }
            for n, s in enumerate(starts)
        ]
        texts = {
            "module": safe_dump_yaml({"format": form, "rules": rules}),
            "source": body,
        }
        over = {"start": case_start, **over}
        check = over.pop("check", WITHOUT_BASIS)
        entry = _add(tmp_path, "start-one", check, STATUTE, texts, **over)
        return entry, release

    return write


def _run(tmp_path, entry, release=NO_RELEASE) -> dict:
    index = cc.load_index(_index(tmp_path, entry))
    return cc.run_case(index.cases[0], tmp_path, release)


# --- The committed index ---------------------------------------------------


def test_the_committed_index_loads_and_names_no_local_path():
    index = cc.load_index(INDEX)
    assert {case.expect for case in index.cases} == {"accept", "refuse"}
    assert all(
        case.issue is not None for case in index.cases if case.status == cc.KNOWN_OPEN
    )
    text = INDEX.read_text(encoding="utf-8")
    assert "/Users/" not in text and "~" not in text


# --- The index -------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": "Pair Right"}, "small letters"),
        ({"check": "compile"}, "no runner"),
        ({"expect": "maybe"}, "accept or refuse"),
        ({"status": "open"}, "active, known_open"),
        ({"status": "known_open"}, "needs tracking.issue"),
        ({"status": "known_open", "tracking": {"fix": 7}}, "needs tracking.issue"),
        ({"tracking": {"issue": True}}, "a number"),
        ({"tracking": {"pr": 7}}, "unknown keys"),
        ({"start": "2024-07-01"}, "only for a start check"),
        ({"check": WITHOUT_BASIS}, "needs one date"),
        ({"check": WITHOUT_BASIS, "start": "2024-02-30"}, "needs one date"),
        ({"labels": {"from": "readers", "readers": 1, "read_on": "2026-12-24"}}, "two"),
        ({"labels": {"from": "readers", "readers": 2}}, "read_on"),
        ({"labels": {"from": "code_case", "readers": 2}}, "code_case alone"),
        ({"labels": {"from": "author"}}, "code_case alone"),
        ({"note": "text"}, "unknown keys"),
        ({"citation": " "}, "expected a text"),
        ({"tracking": False}, "expected a mapping"),
    ],
)
def test_a_malformed_case_is_refused(tmp_path, change, message):
    entry = {**_pair(tmp_path), **change}
    with pytest.raises(cc.CheckCaseError, match=message):
        cc.load_index(_index(tmp_path, entry))


@pytest.mark.parametrize("name", ["module_sha256", "tests_sha256", "source_sha256"])
def test_each_input_needs_its_digest(tmp_path, name):
    entry = _pair(tmp_path)
    entry["inputs"].pop(name)
    with pytest.raises(cc.CheckCaseError, match="missing"):
        cc.load_index(_index(tmp_path, entry))
    entry["inputs"][name] = "abc"
    with pytest.raises(cc.CheckCaseError, match="a sha256"):
        cc.load_index(_index(tmp_path, entry))


def test_an_index_needs_its_schema_cases_and_single_ids(tmp_path):
    entry = _pair(tmp_path)
    with pytest.raises(cc.CheckCaseError, match="schema"):
        cc.load_index(_index(tmp_path, entry, schema="other/v1"))
    with pytest.raises(cc.CheckCaseError, match="no cases"):
        cc.load_index(_index(tmp_path))
    with pytest.raises(cc.CheckCaseError, match="repeated ids"):
        cc.load_index(_index(tmp_path, entry, entry))


def test_one_judgment_stands_once(tmp_path):
    entry = _pair(tmp_path)
    twin = {**entry, "id": "pair-twin", "expect": "refuse"}
    with pytest.raises(cc.CheckCaseError, match="stands twice"):
        cc.load_index(_index(tmp_path, entry, twin))


@pytest.mark.parametrize("tail", ["cases: []\n", "x: {\n"])
def test_a_repeated_key_or_broken_yaml_is_no_failed_case(tmp_path, tail, capsys):
    path = _index(tmp_path, _pair(tmp_path))
    path.write_text(path.read_text() + tail)
    assert _command(path, tmp_path) == 2
    assert "not readable as YAML" in capsys.readouterr().err


def test_a_start_check_needs_the_release_in_the_index(tmp_path, start):
    entry, _release = start("2024-07-01")
    with pytest.raises(cc.CheckCaseError, match="needs the corpus release"):
        cc.load_index(_index(tmp_path, entry, corpus=None))


# --- The bundle ------------------------------------------------------------


@pytest.mark.parametrize("name", ["module.yaml", "tests.yaml", "source.txt"])
def test_a_file_with_another_digest_is_refused(tmp_path, name):
    entry = _pair(tmp_path)
    path = tmp_path / entry["id"] / name
    path.write_text(path.read_text() + "\n")
    with pytest.raises(cc.CheckCaseError, match="another file than the index"):
        _run(tmp_path, entry)
    path.unlink()
    with pytest.raises(cc.CheckCaseError, match=f"no {name}"):
        _run(tmp_path, entry)


# --- Results ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expect", "answer", "result"),
    [
        ("active", "refuse", "refuse", cc.PASS),
        ("active", "refuse", "accept", cc.FAIL),
        ("active", "accept", "refuse", cc.FAIL),
        ("known_open", "refuse", "accept", cc.OPEN),
        ("known_open", "accept", "refuse", cc.OPEN),
        ("known_open", "refuse", "refuse", cc.FIXED),
    ],
)
def test_result_of_a_case(tmp_path, status, expect, answer, result):
    entry = _pair(tmp_path, status=status, expect=expect, tracking={"issue": 1})
    case = cc.load_index(_index(tmp_path, entry)).cases[0]
    assert cc.result_of(case, answer) == result


# --- The paired-case check -------------------------------------------------


def test_the_paired_case_check_accepts_the_pair_and_refuses_one_side(tmp_path):
    right = _run(tmp_path, _pair(tmp_path))
    assert (right["answer"], right["result"]) == ("accept", cc.PASS)
    one = _run(tmp_path, _pair(tmp_path, "pair-one", ONE_SIDED, expect="refuse"))
    assert (one["answer"], one["result"]) == ("refuse", cc.PASS)


def test_a_module_with_imports_is_refused(tmp_path):
    module = _net_module() + "imports:\n  - us:statutes/1\n"
    with pytest.raises(cc.CheckCaseError, match="has imports"):
        _run(tmp_path, _pair(tmp_path, module=module))


def test_the_paired_case_check_reads_both_forms_of_the_tests(tmp_path):
    entry = _pair(tmp_path, "pair-one", {"cases": ONE_SIDED}, expect="refuse")
    assert _run(tmp_path, entry)["answer"] == "refuse"


@pytest.mark.parametrize("cases", [[], "text", {"other": []}])
def test_tests_that_are_no_list_of_cases_are_refused(tmp_path, cases):
    with pytest.raises(cc.CheckCaseError, match="no list of cases"):
        _run(tmp_path, _pair(tmp_path, cases=cases))


@pytest.mark.parametrize(
    "change", [("rulespec/v1", "other/v1"), ("rules:\n", "rules: text\nother:\n")]
)
def test_an_analysis_that_did_not_run_is_no_accept(tmp_path, change):
    module = _net_module().replace(*change, 1)
    with pytest.raises(cc.CheckCaseError, match="did not run"):
        _run(tmp_path, _pair(tmp_path, cases=ONE_SIDED, module=module))


def test_a_finding_of_another_check_does_not_count(tmp_path, monkeypatch):
    other = SimpleNamespace(check="complete-source-unit:tests/boundary-missing")
    monkeypatch.setattr(
        cc.source_completeness,
        "analyze_complete_source_unit",
        lambda *args, **kwargs: SimpleNamespace(issues=(other,)),
    )
    assert _run(tmp_path, _pair(tmp_path))["answer"] == "accept"


# --- The start checks ------------------------------------------------------


def test_a_printed_start_is_accepted(tmp_path, start):
    entry, release = start("2024-07-01")
    assert _run(tmp_path, entry, release)["answer"] == "accept"


def test_only_the_start_of_the_case_counts(tmp_path, start):
    entry, release = start("2024-07-01", starts=("2024-07-01", "2019-03-01"))
    assert _run(tmp_path, entry, release)["answer"] == "accept"
    entry["start"] = "2019-03-01"
    assert _run(tmp_path, entry, release)["answer"] == "refuse"


def test_the_two_start_checks_answer_for_themselves(tmp_path, start):
    entry, release = start("2026-07-17", starts=("2026-07-17",))
    without_basis = _run(tmp_path, entry, release)["answer"]
    entry["check"] = cc.START_CHECKS[1]
    assert {without_basis, _run(tmp_path, entry, release)["answer"]} == {
        "accept",
        "refuse",
    }


def test_a_start_case_needs_the_release_its_text_and_its_start(tmp_path, start):
    entry, release = start("2024-07-01")
    with pytest.raises(cc.CheckCaseError, match="needs the corpus: "):
        _run(tmp_path, entry)
    entry["start"] = "2020-01-01"
    with pytest.raises(cc.CheckCaseError, match="no start 2020-01-01"):
        _run(tmp_path, entry, release)
    (tmp_path / entry["id"] / "source.txt").write_text(SILENT)
    entry["inputs"]["source_sha256"] = _sha(SILENT)
    with pytest.raises(cc.CheckCaseError, match="another source text"):
        _run(tmp_path, entry, release)


def test_a_module_of_another_format_is_no_accept(tmp_path, start):
    entry, release = start("2024-07-01", form="rulespec/v2")
    with pytest.raises(cc.CheckCaseError, match="no rulespec/v1"):
        _run(tmp_path, entry, release)


def test_publisher_notes_are_exempt_as_in_the_validator(tmp_path, start, monkeypatch):
    entry, release = start("2019-03-01", starts=("2019-03-01",))
    assert _run(tmp_path, entry, release)["answer"] == "refuse"
    monkeypatch.setattr(cc, "corpus_publisher_history_notes", lambda *a: object())
    assert _run(tmp_path, entry, release)["answer"] == "accept"


# --- The empty-module check ------------------------------------------------

MANUAL = "us-xx/manual/agency/chapter/block-1"
RULE_TEXT = "A household must apply in the county where it lives."


@pytest.fixture
def empty(tmp_path):
    """One empty module on a unit of an invented release; (entry, release)."""
    from tests.test_evals import _write_test_corpus_release

    def write(body=RULE_TEXT, heading=None, siblings=(), **module):
        row = {
            "citation_path": MANUAL,
            "body": body,
            "source_as_of": "2026-07-17",
            "expression_date": "2026-07-17",
            "heading": heading,
        }
        rows = [row]
        for number, title in enumerate(siblings):
            path = f"{MANUAL.rpartition('/')[0]}/sibling-{number}"
            rows.append({**row, "citation_path": path, "heading": title})
        release = _write_test_corpus_release(tmp_path / "corpus", rows)
        module = {"format": "rulespec/v1", "rules": [], **module}
        texts = {"module": safe_dump_yaml(module), "source": body}
        return (
            _add(tmp_path, "empty-one", cc.EMPTY_MODULE, MANUAL, texts),
            release,
        )

    return write


def test_an_empty_module_for_a_rule_is_refused(tmp_path, empty):
    entry, release = empty()
    assert _run(tmp_path, entry, release)["answer"] == "refuse"


@pytest.mark.parametrize(
    ("heading", "answer"), [("D. References", "accept"), (None, "refuse")]
)
def test_the_check_reads_the_heading_of_the_row(tmp_path, empty, heading, answer):
    entry, release = empty("SI 00810.410 Infrequent Income", heading=heading)
    assert _run(tmp_path, entry, release)["answer"] == answer


@pytest.mark.parametrize(
    ("siblings", "answer"), [(("Rent", "Repairs"), "accept"), (("Rent",), "refuse")]
)
def test_the_check_reads_the_siblings_of_the_row(tmp_path, empty, siblings, answer):
    entry, release = empty(
        "See the following for more information:\n\u2022 Rent\n\u2022 Repairs",
        siblings=siblings,
    )
    assert _run(tmp_path, entry, release)["answer"] == answer


@pytest.mark.parametrize(
    "module",
    [
        {"rules": [{"name": "limit", "kind": "parameter"}]},
        {"module": {"deferred_outputs": [{"output": "limit"}]}},
    ],
)
def test_a_module_that_makes_no_such_claim_is_no_accept(tmp_path, empty, module):
    entry, release = empty(**module)
    with pytest.raises(cc.CheckCaseError, match="no such claim"):
        _run(tmp_path, entry, release)


def test_a_record_of_who_sets_a_value_is_no_rule(tmp_path, empty):
    record = {"kind": "source_relation", "source_relation": {"type": "delegates"}}
    entry, release = empty(rules=[{"name": "authority", **record}])
    assert _run(tmp_path, entry, release)["answer"] == "refuse"


def test_a_module_that_the_analysis_cannot_read_is_no_accept(tmp_path, empty):
    entry, release = empty("This page intentionally left blank", rules=None)
    with pytest.raises(cc.CheckCaseError, match="did not run"):
        _run(tmp_path, entry, release)


def test_an_empty_module_case_needs_the_release_and_no_start(tmp_path, empty):
    entry, _release = empty()
    with pytest.raises(cc.CheckCaseError, match="needs the corpus: "):
        _run(tmp_path, entry)
    with pytest.raises(cc.CheckCaseError, match="needs the corpus release"):
        cc.load_index(_index(tmp_path, entry, corpus=None))
    with pytest.raises(cc.CheckCaseError, match="only for a start check"):
        cc.load_index(_index(tmp_path, {**entry, "start": "2024-07-01"}))


# --- The command -----------------------------------------------------------


def _command(index, bundle, *more):
    return encodebench_cli.main(
        ["check-cases", "--index", str(index), "--bundle", str(bundle), *more]
    )


def test_the_command_counts_open_cases_and_fails_on_a_wrong_answer(tmp_path, capsys):
    good = _pair(tmp_path)
    no_fix = _pair(
        tmp_path, "pair-open", ONE_SIDED, status="known_open", tracking={"issue": 5}
    )
    with_fix = _pair(
        tmp_path,
        "pair-tracked",
        ONE_SIDED,
        module=_net_module() + "# another module\n",
        status="known_open",
        tracking={"issue": 5, "fix": 6},
    )
    assert _command(_index(tmp_path, good, no_fix, with_fix), tmp_path) == 0
    *lines, last = map(json.loads, capsys.readouterr().out.splitlines())
    assert [line["result"] for line in lines] == [cc.PASS, cc.OPEN, cc.OPEN]
    assert last["results"] == {cc.PASS: 1, cc.OPEN: 2}
    assert last["must"] == {cc.PAIRED_CASES: {"accept": {cc.PASS: 1, cc.OPEN: 2}}}
    assert (last["failed"], last["open_without_a_fix"]) == ([], ["pair-open"])

    wrong = {**good, "expect": "refuse"}
    assert _command(_index(tmp_path, wrong, no_fix), tmp_path) == 1
    assert _command(_index(tmp_path, wrong, no_fix), tmp_path, "--only", "open") == 0


def test_the_command_fails_when_a_known_open_case_is_fixed(tmp_path, capsys):
    fixed = _pair(tmp_path, status="known_open", tracking={"issue": 5})
    assert _command(_index(tmp_path, fixed), tmp_path) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["results"] == {
        cc.FIXED: 1
    }


def test_the_command_runs_a_start_case_on_the_release_it_binds(
    tmp_path, start, monkeypatch, capsys
):
    entry, release = start("2019-03-01", starts=("2019-03-01",), expect="refuse")
    asked = []

    def bind(corpus, pins, trust_roots):
        asked.append((str(corpus), pins, str(trust_roots)))
        return release

    monkeypatch.setattr(encodebench_cli, "bind_release", bind)
    options = ("--corpus", "clone", "--trust-roots", "keys")
    assert _command(_index(tmp_path, entry), tmp_path, *options) == 0
    assert asked == [("clone", CORPUS, "keys")]
    assert json.loads(capsys.readouterr().out.splitlines()[0])["result"] == cc.PASS


def test_the_command_needs_a_case_and_the_release_of_a_start_case(
    tmp_path, start, capsys
):
    entry, _release = start("2024-07-01")
    index = _index(tmp_path, entry)
    assert _command(index, tmp_path, "--only", "nothing") == 2
    assert "no case has that text" in capsys.readouterr().err
    assert _command(index, tmp_path) == 2
    assert "needs the corpus: " in capsys.readouterr().err
