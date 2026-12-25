"""EncodeBench kit records: a finished A/B kit folder to records and ledger rows."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import encodebench_cli, encodebench_kit
from axiom_encode.harness.encodebench_kit import (
    KitError,
    build_kit_run,
    kit_runs,
    load_kit,
    read_units,
    reference_deviations,
    write_kit_run,
)
from axiom_encode.harness.encodebench_local_ab import read_local_run
from axiom_encode.harness.encodebench_reference import (
    generation_context_sha256,
    load_reference,
    read_ledger,
)

REPO = Path(__file__).resolve().parent.parent
REFERENCE = REPO / "benchmarks" / "encodebench_reference_v1.expect.yaml"
MANIFEST = REPO / "benchmarks" / "encodebench_reference_v1.yaml"
PASSING = "us/statute/42/1382b/a/12"
EXTRA = "us/statute/7/9999/z"
COMMITS = {"A": "a" * 40, "B": "b" * 40}


@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text(citation: str) -> str:
    return f"text of {citation}"


class KitFolder:
    """A small kit: the reference units and one unit with its own policy tree."""

    def __init__(self, root: Path, reference, *, repeats: bool = True):
        self.root = root / "2026-12-22-test-kit"
        self.repeats = repeats
        self.run_root = self.root / "run"
        self.run_root.mkdir(parents=True)
        pins = reference.pins
        lines = ["# citation\trole\tarms\truns   (order = run order)"]
        lines += [f"{c}\treference\tAB\t2" for c in reference.citations]
        lines += [f"{EXTRA}\tknown_bad\tA\t1"]
        self.units = self.root / "units.tsv"
        self.units.write_text("\n".join(lines) + "\n")
        self.config = {
            "run_root": str(self.run_root),
            "units_file": str(self.units),
            "corpus": str(root / "corpus"),
            "corpus_release": pins["corpus"]["release"],
            "corpus_release_sha256": pins["corpus"]["release_content_sha256"],
            "mode": pins["mode"],
            "model": pins["runner"]["model"],
            "unit_timeouts": {EXTRA: 1200},
            "arms": {
                "A": {"extra_args": [], "env": {}, "timeout_s": 900},
                "B": {"extra_args": ["--x", "y"], "env": {"K": "1"}, "timeout_s": 1800},
            },
        }
        main = {k: pins["policy"][k] for k in ("commit", "tree")}
        self.state = {
            "arms": {a: {"encoder": f"0.2.2490 {c}"} for a, c in COMMITS.items()},
            "codex_bin_sha256": pins["runner"]["cli_sha256"],
            "runtime_codex": {
                "sha256": pins["runner"]["cli_sha256"],
                "version": pins["runner"]["cli_version"],
            },
            "corpus_commit": pins["corpus"]["commit"],
            "engine_commit": pins["rules_engine"]["commit"],
            "policy": {"main": main, EXTRA: {"commit": "d" * 40, "tree": "e" * 40}},
        }
        self.freeze()

    def freeze(self) -> None:
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        self.state["config_sha256"] = _sha(config)
        self.state["units_sha256"] = _sha(self.units)
        (self.run_root / "freeze.json").write_text(json.dumps({"state": self.state}))

    def attempt(
        self, arm="A", run=1, citation=PASSING, *, infra=None, crash=False, timing=None
    ) -> Path:
        slug = citation.replace("/", "-")
        label = [f"r{run}"] if self.repeats else []
        if infra is None:
            folder = self.run_root.joinpath("arms", arm, *label, "attempts", slug)
        else:
            folder = self.run_root.joinpath(
                "attempts-infra", arm, *label, f"{slug}.{infra}"
            )
        (folder / "generated").mkdir(parents=True)
        limit = 1200 if citation == EXTRA else self.config["arms"][arm]["timeout_s"]
        (folder / "timing.json").write_text(
            json.dumps(
                {
                    "arm": arm,
                    **({"run": run} if self.repeats else {}),
                    "citation": citation,
                    "encoder": f"0.2.2490 {COMMITS[arm]}",
                    "freeze_sha256": _sha(self.run_root / "freeze.json"),
                    "command": ["encode", citation, "--require-complete-source-unit"],
                    "limit_s": float(limit),
                    "replay": False,
                    "start_local": "2026-12-22T02:00:00-0500",
                    "wall_s": 0.7 if crash else 100.0,
                    "exit_code": 1 if crash else 0,
                    "timed_out_outer": False,
                    "rate_auth_signals": ["status 429"] if infra is not None else [],
                    **(timing or {}),
                }
            )
        )
        if crash:
            return folder
        module = folder / "generated" / "unit.yaml"
        version = {"effective_from": "2026-01-01", "formula": "account and a"}
        rule = {"name": "account_excluded", "kind": "derived", "dtype": "Judgment"}
        module.write_text(yaml.safe_dump({"rules": [{**rule, "versions": [version]}]}))
        module.with_name("unit.test.yaml").write_text("- name: case\n")
        source = hashlib.sha256(_text(citation).encode()).hexdigest()
        result = {
            "metrics": {
                "compile_pass": True,
                "compile_issues": [],
                "ci_pass": True,
                "ci_issues": [],
                "ungrounded_numeric_count": 0,
                "generalist_review_pass": True,
                "generalist_review_score": 8.0,
            },
            "output_file": str(module),
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 0,
            "source_attestation": {"source_sha256": source},
        }
        (folder / "eval-results.json").write_text(json.dumps([result]))
        return folder

    def texts(self) -> dict[str, str]:
        return {u.citation: _text(u.citation) for u in read_units(self.units)}

    def files(self) -> dict[str, str]:
        return {
            str(p.relative_to(self.root)): _sha(p)
            for p in sorted(self.root.rglob("*"))
            if p.is_file() and "records" not in p.relative_to(self.root).parts
        }


@pytest.fixture
def kit(tmp_path, reference):
    return KitFolder(tmp_path, reference)


@pytest.fixture
def cli(monkeypatch):
    """The commands without a corpus clone."""

    def texts(kit, _load):
        return {u.citation: _text(u.citation) for u in kit.units}

    monkeypatch.setattr(encodebench_cli, "corpus_texts", texts)
    return encodebench_cli.main


def test_records_hold_the_full_unit_identity(kit, reference, tmp_path):
    kit.attempt()
    kit.attempt(citation=EXTRA, crash=True)
    before = kit.files()
    loaded = load_kit(kit.root)
    assert kit_runs(loaded) == [("A", "r1")]
    run = build_kit_run(loaded, "A", "r1", kit.texts())
    path = write_kit_run(loaded, run, tmp_path / "out")
    assert path.name == "A-r1.jsonl"
    records = {r["unit"]["citation"]: r for r in read_local_run(path).records}
    assert len(records) == len(reference.units) + 1
    unit = records[PASSING]["unit"]
    source = hashlib.sha256(_text(PASSING).encode()).hexdigest()
    assert unit["source_sha256"] == source
    assert unit["case_index"] == reference.citations.index(PASSING) + 1
    # The same unit at the same pins has one identity in a kit and in a
    # reference run.
    assert unit["generation_context_sha256"] == generation_context_sha256(
        PASSING, source, reference
    )
    assert records[PASSING]["exit"]["status"] == "ok"
    assert records[PASSING]["encoder"]["commit"] == COMMITS["A"]
    # A crash is an error, never a refusal.
    assert records[EXTRA]["exit"]["status"] == "error"
    assert records[EXTRA]["context"]["policy_repo_commit"] == "d" * 40
    assert records[EXTRA]["context"]["case_timeout_seconds"] == 1200.0
    assert run.by_status() == {
        "error": 1,
        "note": len(reference.units) - 1,
        "ok": 1,
    }
    index = json.loads((tmp_path / "out" / "index.json").read_text())
    entry = index["files"]["A-r1.jsonl"]
    assert entry["sha256"] == _sha(path)
    assert entry["run_id"] == "2026-12-22-test-kit.A.r1"
    assert str(tmp_path) not in json.dumps(index)
    assert kit.files() == before


def test_notes_tell_not_run_from_not_planned(kit):
    kit.attempt(run=2)
    run = build_kit_run(load_kit(kit.root), "A", "r2", kit.texts())
    notes = {r["unit"]["citation"]: r["note"] for r in run.records}
    assert notes[EXTRA] == encodebench_kit.NOTE_NOT_PLANNED
    assert notes[PASSING] is None
    assert set(notes.values()) == {
        None,
        encodebench_kit.NOTE_NOT_PLANNED,
        encodebench_kit.NOTE_NOT_RUN,
    }


def test_a_kit_without_repeats_has_run_r1(tmp_path, reference):
    kit = KitFolder(tmp_path, reference, repeats=False)
    kit.attempt()
    loaded = load_kit(kit.root)
    assert kit_runs(loaded) == [("A", "r1")]
    assert build_kit_run(loaded, "A", "r1", kit.texts()).by_status()["ok"] == 1
    # The same attempts must not get a second run id.
    with pytest.raises(KitError, match="one run, r1"):
        build_kit_run(loaded, "A", "r2", kit.texts())


def test_infra_and_stopped_attempts(kit):
    kit.attempt(infra=1)
    kit.attempt(infra=2)
    kit.attempt()
    (kit.run_root / "attempts-aborted" / "A" / "r1" / "x.1").mkdir(parents=True)
    unfinished = kit.attempt(citation=EXTRA)
    (unfinished / "timing.json").unlink()
    (unfinished.parent / ".DS_Store").write_text("")
    run = build_kit_run(load_kit(kit.root), "A", "r1", kit.texts())
    assert run.by_status()["infra"] == 2 and run.by_status()["ok"] == 1
    assert run.left_out == {"attempts-aborted": 1, "attempts-unfinished": 1}


@pytest.mark.parametrize(
    "timing, message",
    [
        ({"freeze_sha256": "0" * 64}, "timing.json has freeze_sha256 "),
        ({"encoder": "0.2.2490 " + "f" * 40}, "timing.json has encoder "),
        ({"arm": "B"}, "timing.json has arm "),
        ({"run": 2}, "timing.json has run "),
        ({"citation": EXTRA}, "timing.json has citation "),
        ({"limit_s": 60.0}, "timing.json has limit_s "),
        ({"replay": True}, "replayed"),
        ({"command": ["encode"]}, "options"),
        ({"rate_auth_signals": ["status 429"]}, "status infra"),
    ],
)
def test_an_attempt_of_another_run_is_refused(kit, timing, message):
    kit.attempt(timing=timing)
    with pytest.raises(KitError, match=message):
        build_kit_run(load_kit(kit.root), "A", "r1", kit.texts())


def test_another_source_text_is_refused(kit):
    kit.attempt()
    texts = {**kit.texts(), PASSING: "another text"}
    with pytest.raises(KitError, match="another source text"):
        build_kit_run(load_kit(kit.root), "A", "r1", texts)


def test_a_folder_outside_the_unit_list_is_refused(kit):
    folder = kit.attempt()
    folder.rename(folder.with_name("us-other"))
    with pytest.raises(KitError, match="outside the list"):
        build_kit_run(load_kit(kit.root), "A", "r1", kit.texts())


def test_a_changed_kit_is_refused(kit):
    kit.units.write_text(kit.units.read_text() + "us/extra\tx\tAB\t1\n")
    with pytest.raises(KitError, match="units_sha256"):
        load_kit(kit.root)
    kit.freeze()
    load_kit(kit.root)
    (kit.run_root / "freeze.json").unlink()
    with pytest.raises(KitError, match="freeze"):
        load_kit(kit.root)


def test_corpus_clone_must_be_at_the_frozen_commit(kit, tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    subprocess.run(["git", "init", "-q", str(corpus)], check=True)
    with pytest.raises(KitError, match="frozen commit"):
        encodebench_kit.corpus_texts(load_kit(kit.root), lambda _p, _c: {})


def test_a_stop_before_a_model_call_is_no_attempt(kit, reference, tmp_path):
    kit.attempt(infra=1)
    folder = kit.attempt(crash=True)
    finding = {"check": "context_incomplete", "enforce": True, "reason": "too long"}
    gate = {"status": "pre_encode_blocked", "pre_encode_gate": {"findings": [finding]}}
    with sqlite3.connect(folder / "encodings.db") as connection:
        connection.execute(
            "create table encoding_runs "
            "(citation text, generation_attempt_count integer, outcome_json text)"
        )
        connection.execute(
            "insert into encoding_runs values (?, 0, ?)", (PASSING, json.dumps(gate))
        )
    loaded = load_kit(kit.root)
    run = build_kit_run(loaded, "A", "r1", kit.texts())
    assert run.by_status()["context_incomplete"] == run.by_status()["infra"] == 1
    assert "error" not in run.by_status()
    outcomes = encodebench_kit.reference_outcomes(run, reference, kit.texts())
    (outcome,) = [o for o in outcomes if o.citation == PASSING]
    assert (outcome.status, outcome.attempts) == ("context_incomplete", 0)
    assert outcome.infra_attempts == 1 and not outcome.measured
    write_kit_run(loaded, run, tmp_path)
    folder.rename(tmp_path / "gone")
    with pytest.raises(KitError, match="the file is kept"):
        write_kit_run(loaded, build_kit_run(loaded, "A", "r1", kit.texts()), tmp_path)


def test_a_repeat_never_loses_attempts(kit, tmp_path):
    folder = kit.attempt()
    loaded = load_kit(kit.root)
    path = write_kit_run(
        loaded, build_kit_run(loaded, "A", "r1", kit.texts()), tmp_path
    )
    first = path.read_bytes()
    write_kit_run(loaded, build_kit_run(loaded, "A", "r1", kit.texts()), tmp_path)
    assert path.read_bytes() == first
    folder.rename(tmp_path / "gone")
    with pytest.raises(KitError, match="the file is kept"):
        write_kit_run(loaded, build_kit_run(loaded, "A", "r1", kit.texts()), tmp_path)
    assert path.read_bytes() == first


def test_records_of_another_kit_are_not_overwritten(tmp_path, reference):
    out = tmp_path / "out"
    kits = [KitFolder(tmp_path / name, reference) for name in ("one", "two")]
    kits[1].root = kits[1].root.rename(kits[1].root.with_name("another-kit"))
    kits[1].run_root = kits[1].root / "run"
    kits[1].units = kits[1].root / "units.tsv"
    kits[1].config.update(run_root=str(kits[1].run_root), units_file=str(kits[1].units))
    kits[1].freeze()
    built = []
    for kit in kits:
        kit.attempt()
        loaded = load_kit(kit.root)
        built.append((loaded, build_kit_run(loaded, "A", "r1", kit.texts())))
    path = write_kit_run(*built[0], out)
    first = path.read_bytes()
    with pytest.raises(KitError, match="another kit"):
        write_kit_run(*built[1], out)
    (out / "index.json").unlink()
    with pytest.raises(KitError, match="holds run"):
        write_kit_run(*built[1], out)
    assert path.read_bytes() == first


def test_check_applies_the_rules_of_the_whole_file(kit):
    texts = {**kit.texts(), EXTRA: _text(PASSING)}
    run = build_kit_run(load_kit(kit.root), "A", "r1", texts)
    with pytest.raises(ValueError, match="names two units"):
        run.check()


def test_unit_list_headings(tmp_path):
    path = tmp_path / "units.tsv"
    path.write_text("# citation\trole\tblock   (order = x)\nus/a\tr\tb\n")
    (unit,) = read_units(path)
    assert unit.planned("Z", "r9")
    path.write_text("us/a\nus/a\n")
    with pytest.raises(KitError, match="repeats"):
        read_units(path)


def test_reference_deviations(kit, reference):
    loaded = load_kit(kit.root)
    assert reference_deviations(loaded, "A", reference) == []
    assert len(reference_deviations(loaded, "B", reference)) == 3
    kit.state["policy"][PASSING] = {"commit": "d" * 40, "tree": "e" * 40}
    kit.freeze()
    with pytest.raises(KitError, match="another policy tree"):
        reference_deviations(load_kit(kit.root), "A", reference)
    del kit.state["policy"][PASSING]
    kit.state["engine_commit"] = "0" * 40
    kit.freeze()
    with pytest.raises(KitError, match="rules engine"):
        reference_deviations(load_kit(kit.root), "A", reference)


def test_cli_check_works_before_the_run_and_writes_nothing(kit, cli, capsys):
    before = kit.files()
    assert cli(["kit-records", "--kit", str(kit.root)]) != 0
    assert cli(["kit-records", "--kit", str(kit.root), "--check"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert [x["file"] for x in lines] == ["A-r1.jsonl", "B-r1.jsonl"]
    assert not (kit.root / "records").exists() and kit.files() == before
    kit.attempt()
    assert cli(["kit-records", "--kit", str(kit.root)]) == 0
    assert (kit.root / "records" / "A-r1.jsonl").exists()


def test_cli_folds_each_kit_run_into_its_own_row(kit, cli, reference, tmp_path):
    for run in (1, 2):
        kit.attempt(run=run)
    kit.attempt(arm="B")
    ledger = tmp_path / "ledger.jsonl"

    def fold(arm, run, *more):
        return cli(
            ["reference", "--reference", str(REFERENCE)]
            + ["--suite-manifest", str(MANIFEST), "--ledger", str(ledger)]
            + ["--kit", str(kit.root), "--arm", arm, "--run", run, *more]
        )

    assert fold("A", "r1") != 0  # units are missing
    assert not ledger.exists()
    first = "2026-12-22-test-kit.A.r1"
    assert fold("A", "r1", "--allow-partial", "--backfilled", "--caveat", "c") == 0
    assert fold("A", "r2", "--allow-partial", "--compare-to", first) == 0
    assert fold("B", "r1", "--allow-partial", "--compare-to", first) == 0
    assert fold("A", "r1", "--allow-partial") != 0  # the same run again
    assert fold("A", "r7", "--allow-partial") != 0
    assert fold("Z", "r1", "--allow-partial") != 0
    assert fold("A", "r2", "--caveat", "c") != 0
    rows = read_ledger(ledger)
    assert [r["run_id"][-4:] for r in rows] == ["A.r1", "A.r2", "B.r1"]
    assert {r["origin"] for r in rows} == {"kit"}
    assert rows[0]["backfill"]["source_kit"] == kit.root.name
    assert rows[0]["backfill"]["caveats"] == ["c"]
    assert "backfill" not in rows[1]
    assert rows[1]["comparison"]["previous"]["run_id"] == first
    assert rows[2]["kit"]["settings"]["extra_args"] == ["--x", "y"]
    assert len(rows[2]["kit"]["pin_deviations"]) == 3
