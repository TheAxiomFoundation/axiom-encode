"""The report-only shadow measures result store reuse against the full audit.

Under ``--scope full --incremental-shadow-report``, ``--read-result-store``
(with ``--trusted-run-id`` and ``--trusted-head-sha``) adds a ``store`` block
to the shadow record: for the waivers that the incremental selection leaves
out, the decision that ``--scope incremental --read-result-store`` would make
(reuse, or audit live with a reason). The full audit of the same leg still
ran every waiver, so each would-reuse result is checked against it.

Known-bad cases:

- a would-reuse waiver whose full-audit result differs from the stored result
  (flagged, or another kind, pass state or fingerprint) makes the record
  ``incremental_missed``: the miss detector;
- a stored record with a stale key is not reused;
- a store of a refused writer, and a store read without the verified run id
  and head commit, give ``store_refusal`` and no miss;
- the full audit's report and exit code are byte-identical with and without
  the store flags, where everything agrees and where it does not.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode.validation_waiver_result_store import _record_name
from axiom_encode.validation_waiver_scope import WaiverAuditScope
from axiom_encode.validation_waiver_shadow import (
    VERDICT_AGREE,
    VERDICT_EXTRA,
    VERDICT_INCONCLUSIVE,
    VERDICT_MISSED,
    apply_store_check,
    shadow_summary_line,
)
from tests.test_validation_waiver_incremental_cli import _run_audit
from tests.test_validation_waiver_result_store import (
    COMMIT_A,
    HEAD_SHA,
    PERMITTED,
    REFUSED_WRITERS,
    REPOSITORY,
    RUN_ID,
    TRUSTED,
    _audit,
    _key_inputs,
    _select_nothing,
    _write_store,
)
from tests.test_validation_waiver_result_store import audit_repo as _audit_repo
from tests.test_validation_waiver_result_store import keyed_repo as _keyed_repo

audit_repo = _audit_repo
keyed_repo = _keyed_repo

# The pure decision of a store block.

PATHS = ("a.yaml", "b.yaml", "c.yaml")
FINGERPRINT = "sha256:" + "5" * 64


def _stored(**changes):
    result = {
        "success": True,
        "kind": "active",
        "passed": False,
        "fingerprint": FINGERPRINT,
    }
    result.update(changes)
    return result


def _live(path, **changes):
    result = {
        "path": path,
        "kind": "active",
        "passed": False,
        "fingerprint": FINGERPRINT,
        "success": True,
    }
    result.update(changes)
    return result


def _full(*results):
    return {"scope": "full", "results": list(results)}


def _agree_record():
    return {"verdict": VERDICT_AGREE, "unsafe": False, "errors": []}


def _check(reuse=(), live=None, refusal=None):
    return {
        "would_reuse": {path: _stored() for path in reuse},
        "audited_live": dict(live or {}),
        "store_refusal": refusal,
    }


def test_would_reuse_is_counted_when_the_full_audit_agrees():
    record = apply_store_check(
        _agree_record(),
        full_report=_full(*(_live(path) for path in PATHS)),
        unselected=PATHS,
        check=_check(reuse=PATHS[:2], live={PATHS[2]: "key differs"}),
    )

    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert record["store"] == {
        "unselected": 3,
        "would_reuse": 2,
        "audited_live": {"count": 1, "reasons": {"key differs": 1}},
        "store_refusal": None,
        "reused_but_live_differs": [],
    }


@pytest.mark.parametrize(
    ("live", "why"),
    [
        (None, "the full audit has no result for it"),
        (_live("a.yaml", success=False), "the full audit flagged it"),
        (_live("a.yaml", success=None), "the full audit flagged it"),
        (_live("a.yaml", kind="pending"), "kind differs"),
        (_live("a.yaml", passed=True), "passed differs"),
        (_live("a.yaml", fingerprint="sha256:other"), "fingerprint differs"),
    ],
)
def test_a_reused_waiver_whose_live_result_differs_is_missed(live, why):
    results = [_live(path) for path in PATHS[1:]] + ([live] if live else [])

    record = apply_store_check(
        _agree_record(),
        full_report=_full(*results),
        unselected=PATHS,
        check=_check(reuse=PATHS),
    )

    assert record["verdict"] == VERDICT_MISSED
    assert record["unsafe"] is True
    (entry,) = record["store"]["reused_but_live_differs"]
    assert entry["path"] == "a.yaml"
    assert entry["why"].startswith(why)


@pytest.mark.parametrize(
    "stored",
    [
        "not an object",
        {"success": True, "passed": False, "fingerprint": FINGERPRINT},
        {"success": True, "kind": "active", "fingerprint": FINGERPRINT},
        {"success": True, "kind": "active", "passed": False},
        {"kind": "active", "passed": False, "fingerprint": FINGERPRINT},
        _stored(success=False),
    ],
)
def test_a_stored_result_without_its_fields_is_a_difference(stored):
    check = _check(reuse=PATHS)
    check["would_reuse"]["a.yaml"] = stored

    record = apply_store_check(
        _agree_record(),
        full_report=_full(*(_live(path) for path in PATHS)),
        unselected=PATHS,
        check=check,
    )

    assert record["verdict"] == VERDICT_MISSED
    assert [entry["path"] for entry in record["store"]["reused_but_live_differs"]] == [
        "a.yaml"
    ]


def test_a_stored_result_without_fields_differs_from_a_deleted_module():
    # A removed waiver whose module is deleted has no pass state or
    # fingerprint in the full audit; a stored result without them is no match.
    check = _check(reuse=PATHS)
    check["would_reuse"]["a.yaml"] = {"success": True, "kind": "removed"}
    deleted = {
        "path": "a.yaml",
        "kind": "removed",
        "success": True,
        "module_deleted": True,
    }

    record = apply_store_check(
        _agree_record(),
        full_report=_full(deleted, *(_live(path) for path in PATHS[1:])),
        unselected=PATHS,
        check=check,
    )

    assert record["verdict"] == VERDICT_MISSED
    (entry,) = record["store"]["reused_but_live_differs"]
    assert entry["why"].startswith("passed differs")


def test_a_difference_overrides_an_extra_verdict_but_not_an_inconclusive_one():
    full = _full(*(_live(path) for path in PATHS[1:]))
    extra = apply_store_check(
        {"verdict": VERDICT_EXTRA, "unsafe": False, "errors": []},
        full_report=full,
        unselected=PATHS,
        check=_check(reuse=PATHS),
    )
    inconclusive = apply_store_check(
        {"verdict": VERDICT_INCONCLUSIVE, "unsafe": True, "errors": ["x"]},
        full_report=full,
        unselected=PATHS,
        check=_check(reuse=PATHS),
    )

    assert extra["verdict"] == VERDICT_MISSED and extra["unsafe"] is True
    assert inconclusive["verdict"] == VERDICT_INCONCLUSIVE
    assert inconclusive["store"]["reused_but_live_differs"][0]["path"] == "a.yaml"


def test_a_refused_store_reuses_nothing_and_is_not_unsafe():
    refusal = "result store was not written by a permitted writer: event"
    record = apply_store_check(
        _agree_record(),
        full_report=_full(*(_live(path, success=False) for path in PATHS)),
        unselected=PATHS,
        check=_check(live=dict.fromkeys(PATHS, refusal), refusal=refusal),
    )

    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert record["store"]["store_refusal"] == refusal
    assert record["store"]["would_reuse"] == 0
    assert record["store"]["audited_live"] == {"count": 3, "reasons": {refusal: 3}}
    assert record["store"]["reused_but_live_differs"] == []


@pytest.mark.parametrize(
    ("check", "message"),
    [
        (None, "was not made"),
        ("text", "not an object"),
        ({**_check(reuse=PATHS), "audited_live": []}, "audited_live"),
        ({**_check(reuse=PATHS[1:]), "audited_live": {"a.yaml": 1}}, "audited_live"),
        ({**_check(reuse=PATHS), "would_reuse": []}, "would_reuse"),
        ({**_check(reuse=PATHS), "store_refusal": 3}, "store_refusal"),
        (_check(reuse=PATHS, live={"a.yaml": "x"}), "both reused and audited"),
        (_check(reuse=PATHS[1:]), "exactly the unselected"),
        (_check(reuse=(*PATHS, "d.yaml")), "exactly the unselected"),
        (_check(reuse=PATHS, refusal="refused"), "refused store reused"),
    ],
)
def test_a_malformed_store_decision_is_recorded_and_changes_nothing(check, message):
    record = apply_store_check(
        _agree_record(),
        full_report=_full(*(_live(path, success=False) for path in PATHS)),
        unselected=PATHS,
        check=check,
    )

    assert message in record["store"]["error"]
    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert record["store"]["would_reuse"] == 0
    assert record["store"]["reused_but_live_differs"] == []


def test_a_long_refusal_is_cut():
    refusal = "r" * 500
    record = apply_store_check(
        _agree_record(),
        full_report=_full(),
        unselected=PATHS,
        check=_check(live=dict.fromkeys(PATHS, refusal), refusal=refusal),
    )

    assert record["store"]["store_refusal"] == "r" * 200


def test_a_store_decision_error_is_recorded_and_changes_nothing():
    record = apply_store_check(
        _agree_record(),
        full_report=_full(*(_live(path, success=False) for path in PATHS)),
        unselected=PATHS,
        check=_check(reuse=PATHS),
        error="result store decision exceeded the deadline",
    )

    assert record["store"]["error"] == "result store decision exceeded the deadline"
    assert record["verdict"] == VERDICT_AGREE
    assert record["store"]["unselected"] == 3
    assert record["store"]["reused_but_live_differs"] == []


def test_a_full_report_without_results_is_a_store_error():
    record = apply_store_check(
        _agree_record(),
        full_report={"scope": "full"},
        unselected=PATHS,
        check=_check(reuse=PATHS),
    )

    assert record["store"]["error"] == "full report has no results"
    assert record["verdict"] == VERDICT_AGREE


def test_the_reasons_summary_is_bounded():
    paths = [f"m{index:02}.yaml" for index in range(30)]
    live = {path: f"reason {index:02}" for index, path in enumerate(paths)}
    # The most frequent reason is named first, cut to 200 characters.
    live[paths[0]] = live[paths[1]] = "x" * 500

    record = apply_store_check(
        _agree_record(),
        full_report=_full(),
        unselected=paths,
        check=_check(live=live),
    )

    reasons = record["store"]["audited_live"]["reasons"]
    assert record["store"]["audited_live"]["count"] == 30
    assert len(reasons) == 21 and reasons["other"] == 9
    assert sum(reasons.values()) == 30
    assert reasons["x" * 200] == 2 and "x" * 201 not in reasons


def test_the_summary_line_names_the_store_decision():
    base = {"verdict": VERDICT_MISSED, "missed": [], "extra": [], "errors": []}
    differs = [{"path": "a.yaml", "why": "fingerprint differs"}]
    reused = dict(
        base,
        store={"unselected": 3, "would_reuse": 2, "reused_but_live_differs": differs},
    )
    refused = dict(base, store={"store_refusal": "no run id"})
    failed = dict(base, store={"error": "deadline"})

    assert "result store would reuse 2 of 3 unselected" in shadow_summary_line(reused)
    assert "reused but live differs 1, first a.yaml" in shadow_summary_line(reused)
    assert "result store refused: no run id" in shadow_summary_line(refused)
    assert "result store: not decided (deadline)" in shadow_summary_line(failed)


# The audit command.


class _Tee:
    """A capsys stand-in that keeps the raw standard output."""

    def __init__(self, capsys):
        self.capsys = capsys
        self.out = None

    def readouterr(self):
        captured = self.capsys.readouterr()
        self.out = captured.out
        return captured


def _reader_environment(monkeypatch):
    for name in PERMITTED:
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)


def _shadow(
    repo,
    capsys,
    tmp_path,
    *,
    store=None,
    trusted=TRUSTED,
    select=_select_nothing,
    shadow=True,
    passed=True,
    **inputs,
):
    """Run the full audit with the shadow, and the store flags when given."""

    record_path = tmp_path / "shadow" / "record.json"
    record_path.parent.mkdir(exist_ok=True)
    record_path.unlink(missing_ok=True)
    arguments = dict(_key_inputs(tmp_path), **inputs)
    if shadow:
        arguments["incremental_shadow_report"] = record_path
    if store is not None:
        arguments["read_result_store"] = store
        arguments.update(trusted)
    tee = _Tee(capsys)
    with patch.object(cli, "select_validation_waiver_scope", select):
        code, report, executed = _audit(repo, tee, arguments, passed=passed)
    record = json.loads(record_path.read_text()) if record_path.exists() else None
    return code, tee.out, report, record


def _green_store(repo, capsys, tmp_path, monkeypatch):
    directory, code, report, _executed = _write_store(
        repo, capsys, tmp_path, monkeypatch
    )
    assert code == 0 and report["success"]
    _reader_environment(monkeypatch)
    return directory


def _records(directory: Path):
    return [
        (path, json.loads(path.read_text()))
        for path in sorted((directory / "waivers").iterdir())
    ]


def test_the_shadow_counts_would_reuse(keyed_repo, capsys, tmp_path, monkeypatch):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    code, _out, report, record = _shadow(keyed_repo, capsys, tmp_path, store=directory)

    assert code == 0 and report["success"]
    assert "result_store" not in report
    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert record["store"] == {
        "unselected": len(keyed_repo.paths),
        "would_reuse": len(keyed_repo.paths),
        "audited_live": {"count": 0, "reasons": {}},
        "store_refusal": None,
        "reused_but_live_differs": [],
    }


def test_only_the_unselected_waivers_are_decided(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    selected = keyed_repo.paths[0]

    def select_one(paths, **kwargs):
        return WaiverAuditScope("incremental", (selected,), {selected: ["test"]})

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, select=select_one
    )

    assert record["incremental"]["selected"] == 1
    assert record["store"]["unselected"] == len(keyed_repo.paths) - 1
    assert record["store"]["would_reuse"] == len(keyed_repo.paths) - 1


def test_a_full_fallback_selection_decides_nothing(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    def select_all(paths, **kwargs):
        return WaiverAuditScope("full", tuple(paths), {}, "fallback")

    with patch.object(
        cli, "_result_store_decisions", side_effect=AssertionError("not called")
    ):
        _code, _out, _report, record = _shadow(
            keyed_repo, capsys, tmp_path, store=directory, select=select_all
        )

    assert record["store"]["unselected"] == 0
    assert record["store"]["would_reuse"] == 0
    assert "error" not in record["store"]


# Known-bad: the miss detector. A stored result that a trusted writer stored
# under the right key, but that the full audit of the same tree contradicts.
def test_a_reused_result_that_the_full_audit_contradicts_is_missed(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    path, stored = _records(directory)[0]
    stored["result"]["fingerprint"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(stored))

    code, _out, report, record = _shadow(keyed_repo, capsys, tmp_path, store=directory)

    assert code == 0 and report["success"]
    # The plain comparison agrees: the full audit flags nothing.
    assert record["missed"] == []
    assert record["verdict"] == VERDICT_MISSED and record["unsafe"] is True
    (entry,) = record["store"]["reused_but_live_differs"]
    assert entry["path"] == stored["path"]
    assert entry["why"].startswith("fingerprint differs")


def test_a_reused_waiver_that_the_full_audit_flags_is_missed(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    code, _out, report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, passed=False
    )

    assert code == 1 and not report["success"]
    assert record["verdict"] == VERDICT_MISSED and record["unsafe"] is True
    differs = record["store"]["reused_but_live_differs"]
    assert sorted(entry["path"] for entry in differs) == sorted(keyed_repo.paths)
    assert {entry["why"] for entry in differs} == {"the full audit flagged it"}


# Known-bad: a stale key is never reused.
def test_a_stored_record_with_a_stale_key_is_not_reused(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    path, stored = _records(directory)[0]
    stored["key"] = "sha256:" + "f" * 64
    path.write_text(json.dumps(stored))

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory
    )

    assert record["verdict"] == VERDICT_AGREE
    assert record["store"]["would_reuse"] == len(keyed_repo.paths) - 1
    assert record["store"]["audited_live"] == {
        "count": 1,
        "reasons": {"key differs from the stored key": 1},
    }


def test_the_shadow_decides_as_the_incremental_audit_does(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    path, stored = _records(directory)[0]
    stored["key"] = "sha256:" + "f" * 64
    path.write_text(json.dumps(stored))
    changed = keyed_repo.root / keyed_repo.paths[-1]
    changed.write_text(changed.read_text() + "\n# edited\n")

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory
    )
    _code, _out, report, _record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, scope="incremental"
    )

    reused = report["result_store"]["reused"]
    live = report["result_store"]["audited_live"]
    assert len(reused) == len(keyed_repo.paths) - 2 and len(live) == 2
    assert record["store"]["would_reuse"] == len(reused)
    assert record["store"]["audited_live"] == {
        "count": len(live),
        "reasons": {"key differs from the stored key": 2},
    }


def test_a_module_changed_since_the_store_is_not_reused(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    changed = keyed_repo.root / keyed_repo.paths[1]
    changed.write_text(changed.read_text() + "\n# edited\n")

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory
    )

    assert record["store"]["would_reuse"] == len(keyed_repo.paths) - 1
    assert record["store"]["audited_live"]["reasons"] == {
        "key differs from the stored key": 1
    }


def test_a_drifted_verifier_commit_reuses_nothing(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: "b" * 40)

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, verifier_commit="b" * 40
    )

    assert record["store"]["would_reuse"] == 0
    assert record["store"]["audited_live"]["reasons"] == {
        "key differs from the stored key": len(keyed_repo.paths)
    }


def _writer_fields(environ):
    return {
        "event": environ.get("GITHUB_EVENT_NAME"),
        "ref": environ.get("GITHUB_REF"),
        "ref_protected": environ.get("GITHUB_REF_PROTECTED"),
        "repository": environ.get("GITHUB_REPOSITORY"),
        "repository_owner": environ.get("GITHUB_REPOSITORY_OWNER"),
        "run_id": environ.get("GITHUB_RUN_ID"),
        "sha": environ.get("GITHUB_SHA"),
    }


# Known-bad: a store of a refused writer gives a store refusal, never a miss.
@pytest.mark.parametrize("writer", sorted(REFUSED_WRITERS))
def test_a_store_of_a_refused_writer_gives_a_store_refusal(
    keyed_repo, capsys, tmp_path, monkeypatch, writer
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["writer"].update(_writer_fields(REFUSED_WRITERS[writer]))
    (directory / "metadata.json").write_text(json.dumps(metadata))

    # The full audit flags every waiver: a reused result would be a miss.
    code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, passed=False
    )

    assert code == 1
    refusal = record["store"]["store_refusal"]
    assert refusal.startswith("result store was not written by a permitted writer")
    assert record["store"]["would_reuse"] == 0
    assert record["store"]["audited_live"]["count"] == len(keyed_repo.paths)
    assert record["store"]["reused_but_live_differs"] == []


# Known-bad: a store read without the verified run gives a store refusal.
@pytest.mark.parametrize(
    ("trusted", "message"),
    [
        ({}, "--trusted-run-id"),
        ({"trusted_run_id": RUN_ID}, "--trusted-head-sha"),
        ({"trusted_head_sha": HEAD_SHA}, "--trusted-run-id"),
        (dict(TRUSTED, trusted_run_id="4243"), "not the verified run"),
        (dict(TRUSTED, trusted_head_sha="d" * 40), "not the verified head"),
    ],
)
def test_a_store_without_the_trusted_ids_gives_a_store_refusal(
    keyed_repo, capsys, tmp_path, monkeypatch, trusted, message
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, trusted=trusted
    )

    assert code == 0
    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert message in record["store"]["store_refusal"]
    assert record["store"]["would_reuse"] == 0
    assert record["store"]["audited_live"]["count"] == len(keyed_repo.paths)


def test_a_missing_store_gives_a_store_refusal(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    _reader_environment(monkeypatch)

    _code, _out, _report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=tmp_path / "absent"
    )

    assert "metadata cannot be read" in record["store"]["store_refusal"]
    assert record["verdict"] == VERDICT_AGREE


# Known-bad: the store flags never change the full audit.
@pytest.mark.parametrize("passed", [True, False], ids=["agree", "disagree"])
@pytest.mark.parametrize("trusted", [TRUSTED, {}], ids=["trusted", "untrusted"])
def test_the_full_audit_is_byte_identical_with_and_without_the_store(
    keyed_repo, capsys, tmp_path, monkeypatch, passed, trusted
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    plain = _shadow(keyed_repo, capsys, tmp_path, shadow=False, passed=passed)
    shadow = _shadow(keyed_repo, capsys, tmp_path, passed=passed)
    stored = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, trusted=trusted, passed=passed
    )

    assert plain[0] == shadow[0] == stored[0] == (0 if passed else 1)
    assert plain[1] == shadow[1] == stored[1]
    assert "store" not in shadow[3] and "store" in stored[3]
    if passed:
        assert stored[3]["verdict"] == VERDICT_AGREE
    else:
        assert stored[3]["verdict"] == VERDICT_MISSED


def test_a_failing_store_decision_keeps_the_comparison(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    def fail(*args, **kwargs):
        raise RuntimeError("store exploded")

    with patch.object(cli, "_result_store_decisions", side_effect=fail):
        code, _out, _report, record = _shadow(
            keyed_repo, capsys, tmp_path, store=directory
        )

    assert code == 0
    assert record["verdict"] == VERDICT_AGREE and record["unsafe"] is False
    assert record["incremental"]["selected"] == 0
    assert record["store"]["error"] == "RuntimeError: store exploded"


def test_a_slow_store_decision_is_stopped_at_its_own_deadline(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    def slow(*args, **kwargs):
        time.sleep(30)

    started = time.monotonic()
    with patch.object(cli, "_result_store_decisions", side_effect=slow):
        code, _out, _report, record = _shadow(
            keyed_repo,
            capsys,
            tmp_path,
            store=directory,
            incremental_shadow_deadline_seconds=1,
        )

    assert time.monotonic() - started < 20
    assert code == 0
    assert record["verdict"] == VERDICT_AGREE
    assert record["store"]["error"] == (
        "result store decision exceeded the deadline of 1 s and was stopped"
    )


def test_a_store_decision_failure_in_this_process_keeps_the_comparison(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    original = cli._waiver_shadow_child

    def child(run, deadline, *, what):
        if what == "result store decision":
            raise RuntimeError("no child")
        return original(run, deadline, what=what)

    with patch.object(cli, "_waiver_shadow_child", child):
        _code, _out, _report, record = _shadow(
            keyed_repo, capsys, tmp_path, store=directory
        )

    assert record["verdict"] == VERDICT_AGREE
    assert record["store"]["error"] == (
        "result store decision failed: RuntimeError: no child"
    )


def test_without_a_comparison_the_store_is_not_decided(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    def fail(paths, **kwargs):
        raise RuntimeError("selector exploded")

    with patch.object(
        cli, "_result_store_decisions", side_effect=AssertionError("not called")
    ):
        _code, _out, _report, record = _shadow(
            keyed_repo, capsys, tmp_path, store=directory, select=fail
        )

    assert record["verdict"] == VERDICT_INCONCLUSIVE
    assert record["store"]["error"] == (
        "no complete comparison to check the store against"
    )


def test_an_incremental_audit_still_reads_the_store_for_real(
    keyed_repo, capsys, tmp_path, monkeypatch
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)

    code, _out, report, record = _shadow(
        keyed_repo, capsys, tmp_path, store=directory, scope="incremental"
    )

    assert code == 0
    assert report["result_store"]["reused"] == sorted(keyed_repo.paths)
    assert record["verdict"] == VERDICT_INCONCLUSIVE
    assert "error" in record["store"]


@pytest.mark.parametrize(
    ("inputs", "allowed"),
    [
        ({"read_result_store": "store"}, False),
        ({"read_result_store": "store", "incremental_shadow_report": "r.json"}, True),
        ({"read_result_store": "store", "scope": "incremental"}, True),
        (
            {
                "read_result_store": "store",
                "incremental_shadow_report": "r.json",
                "scope": "incremental",
            },
            True,
        ),
    ],
)
def test_a_full_audit_reads_a_store_only_with_the_shadow(
    audit_repo,
    capsys,
    tmp_path,
    monkeypatch,
    inputs,
    allowed,
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
    arguments = dict(_key_inputs(tmp_path))
    arguments.update({name: tmp_path / value for name, value in inputs.items()})
    if "scope" in inputs:
        arguments["scope"] = inputs["scope"]
    args = type("Args", (), {"root": audit_repo.root, **arguments})()

    if allowed:
        cli._check_result_store_arguments(args, audit_repo.root)
    else:
        with pytest.raises(
            ValueError, match="or --scope full with --incremental-shadow-report"
        ):
            cli._check_result_store_arguments(args, audit_repo.root)


def test_a_full_audit_with_a_store_and_no_shadow_is_refused(
    audit_repo,
    capsys,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(cli, "running_verifier_commit", lambda: COMMIT_A)
    arguments = dict(
        _key_inputs(tmp_path), read_result_store=tmp_path / "store", **TRUSTED
    )

    with pytest.raises(ValueError, match="--incremental-shadow-report"):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


@pytest.mark.parametrize(
    "changed",
    [None, {"key": "sha256:" + "f" * 64}, {"result": {"success": False}}],
    ids=["removed", "other key", "not green"],
)
def test_a_record_that_changes_after_the_reuse_check_is_audited_live(
    keyed_repo, capsys, tmp_path, monkeypatch, changed
):
    directory = _green_store(keyed_repo, capsys, tmp_path, monkeypatch)
    original = cli.reuse_issue

    def issue_then_change(store, path, **kwargs):
        answer = original(store, path, **kwargs)
        record_path = store.directory / "waivers" / _record_name(path)
        if changed is None:
            record_path.unlink()
        else:
            record = json.loads(record_path.read_text())
            record.update(changed)
            record_path.write_text(json.dumps(record))
        return answer

    with patch.object(cli, "reuse_issue", issue_then_change):
        code, _out, report, _record = _shadow(
            keyed_repo, capsys, tmp_path, store=directory, scope="incremental"
        )

    assert code == 0
    assert report["result_store"]["reused"] == []
    assert report["selection_reasons"][keyed_repo.paths[0]] == [
        "result store cannot vouch: result store record changed while it was read"
    ]
