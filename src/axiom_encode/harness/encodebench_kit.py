"""Local attempt records from a finished A/B kit folder, read-only.

A local A/B kit runs two or more arms of the encoder over a unit list and
keeps every attempt in its own folder. This module turns such a folder into
``axiom-encode/encodebench-local-attempt/v1`` records, one file per run of one
arm (``records/<arm>-<run>.jsonl``), with the full identity of every unit. It
runs after the kit's own ``post.sh`` and changes no file of the kit: it reads
the config, the unit list, ``freeze.json`` and the attempt folders, and writes
only below the output folder.

Kit layout::

    config.json                                  arms, pins, unit list path
    <run_root>/freeze.json                       state recorded before the run
    <run_root>/arms/<arm>/attempts/<unit>/       a kit with one run per arm
    <run_root>/arms/<arm>/r<k>/attempts/<unit>/  a kit with repeats
    <run_root>/attempts-infra/<arm>[/r<k>]/<unit>.<n>/

Nothing is guessed. A config or unit list that differs from the freeze, an
attempt of another freeze, arm or encoder, a replayed (rehearsal) attempt, or
a source text other than the one the encoder attested stops the step.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from axiom_encode import __version__
from axiom_encode.harness.encodebench_local_ab import (
    LOCAL_ATTEMPT_SCHEMA,
    read_local_run,
    validate_local_attempt,
)
from axiom_encode.harness.encodebench_reference import (
    Reference,
    UnitOutcome,
    _numbered,
    _reasoning_effort,
    _unit_slug,
    attempt_record,
    generation_context_digest,
    outcome_from_local_records,
    record_status,
    start_check,
    write_records,
)
from axiom_encode.harness.encodebench_starts import NO_RELEASE, BoundRelease

KIT_RECORDS_SCHEMA = "axiom-encode/encodebench-kit-records/v1"
RUN_LABEL = re.compile(r"^r([1-9]\d*)$")
NOTE_NOT_RUN = "not run in this run"
NOTE_NOT_PLANNED = "not planned for this arm and run"


class KitError(ValueError):
    """A kit folder that cannot be turned into records."""


@dataclass(frozen=True)
class KitUnit:
    """One line of the unit list; ``None`` means every arm or every run."""

    citation: str
    arms: str | None = None
    runs: int | None = None

    def planned(self, arm: str, run: str) -> bool:
        return (self.arms is None or arm in self.arms) and (
            self.runs is None or _run_number(run) <= self.runs
        )


@dataclass(frozen=True)
class Kit:
    """A kit folder whose config and unit list match its freeze."""

    root: Path
    config: Mapping[str, Any]
    run_root: Path
    state: Mapping[str, Any]
    freeze_sha256: str
    units: tuple[KitUnit, ...]

    @property
    def name(self) -> str:
        return self.root.name

    def settings(self, arm: str) -> dict[str, Any]:
        """What the arm changes beside its encoder commit."""
        spec = self.config["arms"][arm]
        return {
            "extra_args": list(spec.get("extra_args") or []),
            "env": dict(spec.get("env") or {}),
            "case_timeout_seconds": float(spec["timeout_s"]),
        }

    def timeout(self, arm: str, citation: str) -> float:
        limits = self.config.get("unit_timeouts") or {}
        return float(limits.get(citation, self.config["arms"][arm]["timeout_s"]))

    def policy(self, citation: str) -> Mapping[str, str]:
        """Commit and tree of the policy checkout that this unit saw."""
        pins = self.state["policy"]
        return pins.get(citation, pins["main"])

    def encoder(self, arm: str) -> tuple[str, str]:
        """(version, commit) of the arm, as the freeze recorded it."""
        arms = self.state.get("arms")
        text = arms[arm]["encoder"] if arms else self.state["encoder"]
        version, _, commit = str(text).partition(" ")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise KitError(f"freeze.json names no encoder commit for arm {arm}")
        return version, commit


@dataclass
class KitRun:
    """One run of one arm: records, module paths and what was left out."""

    arm: str
    run: str
    run_id: str
    records: list[dict[str, Any]]
    module_paths: dict[str, Path | None] = field(default_factory=dict)
    left_out: dict[str, int] = field(default_factory=dict)

    def check(self) -> None:
        """The rules of a whole file, before it is written."""
        with tempfile.TemporaryDirectory() as folder:
            write_records(Path(folder) / self.file_name, self.records)

    @property
    def file_name(self) -> str:
        return f"{self.arm}-{self.run}.jsonl"

    def by_status(self) -> dict[str, int]:
        counts = Counter(record_status(r) for r in self.records)
        return dict(sorted(counts.items()))


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _run_number(run: str) -> int:
    match = RUN_LABEL.match(run)
    if match is None:
        raise KitError(f"a run label is r1, r2, ...; got {run!r}")
    return int(match.group(1))


def read_units(path: Path) -> tuple[KitUnit, ...]:
    """The unit list: tab-separated, columns named by a ``# citation`` line.

    Only ``citation``, ``arms`` and ``runs`` are read. A list without an
    ``arms`` or ``runs`` column plans every unit in every arm and run.
    """
    columns = ["citation"]
    units: list[KitUnit] = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        cells = line.split("\t")
        if line.startswith("#"):
            # The last heading may carry a remark after its name.
            names = [(c.strip("# ").split() or [""])[0] for c in cells]
            if names[0] == "citation":
                columns = names
            continue
        row = dict(zip(columns, (c.strip() for c in cells)))
        runs = row.get("runs")
        if runs is not None and not runs.isdigit():
            raise KitError(f"unit list line {number}: runs must be a number")
        units.append(
            KitUnit(
                citation=row["citation"],
                arms=row.get("arms"),
                runs=int(runs) if runs is not None else None,
            )
        )
    repeated = [c for c, n in Counter(u.citation for u in units).items() if n > 1]
    if repeated:
        raise KitError(f"the unit list repeats {repeated}")
    if not units:
        raise KitError("the unit list is empty")
    return tuple(units)


def load_kit(root: Path) -> Kit:
    """Read a kit and check its config and unit list against its freeze."""
    root = Path(root).resolve()
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    missing = sorted(
        {
            "arms",
            "corpus",
            "corpus_release",
            "corpus_release_sha256",
            "mode",
            "model",
            "run_root",
            "units_file",
        }
        - set(config)
    )
    if missing:
        raise KitError(f"config.json has no {', '.join(missing)}")
    run_root = Path(config["run_root"]).expanduser()
    freeze_path = run_root / "freeze.json"
    if not freeze_path.exists():
        raise KitError("the kit has no freeze.json; freeze it before the run")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    state = freeze["state"]
    units_path = Path(config["units_file"]).expanduser()
    for key, path in (("config_sha256", config_path), ("units_sha256", units_path)):
        if state.get(key) != _sha_file(path):
            raise KitError(f"{path.name} differs from the freeze ({key})")
    if "main" not in (state.get("policy") or {}):
        raise KitError("freeze.json names no main policy checkout")
    return Kit(
        root=root,
        config=config,
        run_root=run_root,
        state=state,
        freeze_sha256=_sha_file(freeze_path),
        units=read_units(units_path),
    )


def kit_runs(kit: Kit) -> list[tuple[str, str]]:
    """(arm, run) of every attempt folder; a kit without repeats has run r1."""
    found: list[tuple[str, str]] = []
    for arm in kit.config["arms"]:
        arm_dir = kit.run_root / "arms" / arm
        if (arm_dir / "attempts").is_dir():
            found.append((arm, "r1"))
        if arm_dir.is_dir():
            labels = [
                d.name
                for d in arm_dir.iterdir()
                if RUN_LABEL.match(d.name) and (d / "attempts").is_dir()
            ]
            if labels and (arm, "r1") in found:
                raise KitError(f"arm {arm} has attempts with and without a run folder")
            found.extend((arm, r) for r in sorted(labels, key=_run_number))
    return found


def _run_dirs(kit: Kit, arm: str, run: str) -> tuple[Path, Path]:
    """(run folder, folder of its infrastructure attempts)."""
    flat = kit.run_root / "arms" / arm
    if (flat / "attempts").is_dir():
        if run != "r1":
            # Its attempts carry no run number, so another label would give
            # the same attempts a second run id.
            raise KitError(f"arm {arm} has one run, r1; got {run!r}")
        return flat, kit.run_root / "attempts-infra" / arm
    return flat / run, kit.run_root / "attempts-infra" / arm / run


def _codex_version(kit: Kit) -> str:
    """Version of the frozen Codex binary, from the config or its own card."""
    digest = kit.state["codex_bin_sha256"]
    card = kit.state.get("runtime_codex")
    if card is None and kit.config.get("codex_bin"):
        path = Path(kit.config["codex_bin"]).expanduser().parent.parent
        path = path / "codex-cli.json"
        card = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if card is not None and card.get("sha256") == digest and card.get("version"):
        return str(card["version"])
    raise KitError("no codex-cli.json names the version of the frozen Codex binary")


def corpus_texts(
    kit: Kit, load: Callable[[Path, Sequence[str]], Mapping[str, str]]
) -> dict[str, str]:
    """Source text per unit, from the corpus clone at its frozen commit."""
    corpus = Path(kit.config["corpus"]).expanduser()
    head = subprocess.run(
        ["git", "-C", str(corpus), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    if head.returncode != 0 or head.stdout.strip() != kit.state["corpus_commit"]:
        raise KitError("the corpus clone is not at the frozen commit")
    citations = [u.citation for u in kit.units]
    texts = dict(load(corpus / "data" / "corpus" / "provisions", citations))
    missing = sorted(set(citations) - set(texts))
    if missing:
        raise KitError(f"no corpus text for {missing}")
    return texts


def _check_attempt(kit: Kit, arm: str, run: str, citation: str, folder: Path) -> None:
    """The folder holds an attempt of this freeze, arm, run, unit and encoder."""
    timing = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
    version, commit = kit.encoder(arm)
    expected = {
        "citation": citation,
        "arm": arm,
        "encoder": f"{version} {commit}",
        "freeze_sha256": kit.freeze_sha256,
    }
    if "run" in timing:
        expected["run"] = _run_number(run)
    if timing.get("limit_s") is not None:
        expected["limit_s"] = kit.timeout(arm, citation)
    for key, value in expected.items():
        if timing.get(key) != value:
            raise KitError(
                f"{arm}/{run} {citation}: timing.json has {key} "
                f"{timing.get(key)!r}, not {value!r}"
            )
    if timing.get("replay"):
        raise KitError(f"{arm}/{run} {citation}: a replayed attempt is no measurement")
    command = timing.get("command") or []
    if "--require-complete-source-unit" not in command or "--skip-reviewers" in command:
        raise KitError(f"{arm}/{run} {citation}: the encode options differ")


def _check_source(folder: Path, citation: str, source_sha256: str) -> None:
    """The text of the record is the text that the encoder attested."""
    path = folder / "eval-results.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    for result in results:
        attested = (result.get("source_attestation") or {}).get("source_sha256")
        if attested is not None and attested != source_sha256:
            raise KitError(f"{citation}: the encoder attested another source text")


def build_kit_run(
    kit: Kit,
    arm: str,
    run: str,
    texts: Mapping[str, str],
    *,
    runner_name: str = "sol",
) -> KitRun:
    """Records of one run of one arm: every unit has an attempt or a note."""
    if arm not in kit.config["arms"]:
        raise KitError(f"the kit has no arm {arm!r}")
    _run_number(run)
    run_dir, infra_dir = _run_dirs(kit, arm, run)
    version, commit = kit.encoder(arm)
    run_id = f"{kit.name}.{arm}.{run}"
    release_sha = kit.config["corpus_release_sha256"]
    common = {
        "schema": LOCAL_ATTEMPT_SCHEMA,
        "evidence": "local-unsigned",
        "suite": {"name": kit.name, "manifest_sha256": kit.state["units_sha256"]},
        "arm": arm,
        "run_id": run_id,
        # The kit runner freezes only a clean encoder checkout.
        "encoder": {"commit": commit, "version": version, "worktree_clean": True},
        "runner": {
            "name": runner_name,
            "backend": "codex",
            "model": kit.config["model"],
            "cli_version": _codex_version(kit),
            "cli_sha256": kit.state["codex_bin_sha256"],
        },
    }
    effort = _reasoning_effort(run_dir)
    out = KitRun(arm=arm, run=run, run_id=run_id, records=[])
    slugs: dict[str, str] = {}
    for index, unit in enumerate(kit.units, start=1):
        citation = unit.citation
        slug = _unit_slug(citation)
        if slugs.setdefault(slug, citation) != citation:
            raise KitError(f"{citation} and {slugs[slug]} share one attempt folder")
        source_sha = hashlib.sha256(texts[citation].encode("utf-8")).hexdigest()
        policy = kit.policy(citation)
        unit_obj = {
            "citation": citation,
            "case_index": index,
            "case_name": slug,
            "source_sha256": source_sha,
            "generation_context_sha256": generation_context_digest(
                citation,
                source_sha,
                mode=kit.config["mode"],
                policy_tree=policy["tree"],
                corpus_release_sha256=release_sha,
            ),
        }
        unit_common = {
            **common,
            "context": {
                "corpus_release": kit.config["corpus_release"],
                "corpus_sha256": release_sha,
                "rules_engine_commit": kit.state["engine_commit"],
                "policy_repo_commit": policy["commit"],
                "mode": kit.config["mode"],
                "oracle": "none",
                "require_complete_source_unit": True,
                "skip_reviewers": False,
                "reasoning_effort": effort,
                "attempt_budget": 1,
                "case_timeout_seconds": kit.timeout(arm, citation),
            },
        }
        folders = (
            [d for d in infra_dir.iterdir() if _numbered(d.name, slug)]
            if infra_dir.is_dir()
            else []
        )
        folders.sort(key=lambda d: int(d.name.rpartition(".")[2]))
        infra_count = len(folders)
        measured = run_dir / "attempts" / slug
        if (measured / "timing.json").exists():
            folders.append(measured)
        records: list[dict[str, Any]] = []
        for position, folder in enumerate(folders):
            _check_attempt(kit, arm, run, citation, folder)
            _check_source(folder, citation, source_sha)
            record, module = attempt_record(
                folder, unit_obj=unit_obj, common=unit_common, attempt=1
            )
            status = record_status(record)
            if (status == "infra") != (position < infra_count):
                raise KitError(
                    f"{arm}/{run} {citation}: {folder.parent.name} holds an attempt "
                    f"with status {status}"
                )
            records.append(record)
            if folder is measured:
                out.module_paths[citation] = module
        if not records:
            records.append(
                {
                    **unit_common,
                    "kind": "note",
                    "unit": unit_obj,
                    "attempt": None,
                    "note": NOTE_NOT_RUN
                    if unit.planned(arm, run)
                    else NOTE_NOT_PLANNED,
                }
            )
        for record in records:
            validate_local_attempt(record)
        out.records.extend(records)
    attempts = run_dir / "attempts"
    if attempts.is_dir():
        folders = [d for d in attempts.iterdir() if d.is_dir()]
        unknown = sorted(d.name for d in folders if d.name not in slugs)
        if unknown:
            raise KitError(f"{arm}/{run}: attempts of units outside the list {unknown}")
        # A folder without timing.json: the attempt still runs, or was killed.
        unfinished = sum(not (d / "timing.json").exists() for d in folders)
        if unfinished:
            out.left_out["attempts-unfinished"] = unfinished
    # Attempts that the runner stopped or voided are no measurement. They are
    # counted here, so a reader sees that they exist.
    for kind in sorted(kit.run_root.glob("attempts-*")):
        if kind.name == "attempts-infra":
            continue
        folder = kind / infra_dir.relative_to(kit.run_root / "attempts-infra")
        count = sum(d.is_dir() for d in folder.iterdir()) if folder.is_dir() else 0
        if count:
            out.left_out[kind.name] = count
    return out


def write_kit_run(kit: Kit, run: KitRun, out_dir: Path) -> Path:
    """Write one record file and its line in ``index.json``; safe to repeat.

    A repeat that would hold fewer attempts than the file on disk is refused:
    attempt folders are then gone, and the file is the only copy.
    """
    out_dir = Path(out_dir)
    path = out_dir / run.file_name
    index_path = out_dir / "index.json"
    index = (
        json.loads(index_path.read_text(encoding="utf-8"))
        if index_path.exists()
        else {"schema": KIT_RECORDS_SCHEMA, "kit": kit.name, "files": {}}
    )
    if index.get("schema") != KIT_RECORDS_SCHEMA or index.get("kit") != kit.name:
        raise KitError("index.json belongs to another kit")
    if path.exists():
        on_disk = read_local_run(path)
        if on_disk.run_id != run.run_id:
            raise KitError(f"{path.name} holds run {on_disk.run_id!r}")
        # A context_incomplete note came from an attempt folder too.
        before = sum(record_status(r) != "note" for r in on_disk.records)
        attempts = sum(record_status(r) != "note" for r in run.records)
        if attempts < before:
            raise KitError(
                f"{path.name} holds {before} attempts and the kit now has "
                f"{attempts}; the file is kept"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_records(path, run.records)
    index["files"][run.file_name] = {
        "sha256": _sha_file(path),
        "run_id": run.run_id,
        "arm": run.arm,
        "run": run.run,
        "settings": kit.settings(run.arm),
        "freeze_sha256": kit.freeze_sha256,
        "written_with": __version__,
        "records": run.by_status(),
        "left_out": run.left_out,
    }
    temporary = index_path.with_name(index_path.name + ".tmp")
    temporary.write_text(
        json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, index_path)
    return path


# -- reference row of a kit run ------------------------------------------------------


def reference_deviations(kit: Kit, arm: str, reference: Reference) -> list[str]:
    """How the arm departs from the reference pins; refuse another input.

    The corpus, the policy tree, the rules engine, the model, the Codex binary
    and the mode must be the pinned ones. A time limit or an encoder option of
    the arm does not change the inputs: it is returned, and the row states it.
    """
    pins = reference.pins
    for label, actual, pinned in (
        ("corpus commit", kit.state["corpus_commit"], pins["corpus"]["commit"]),
        (
            "corpus release",
            kit.config["corpus_release_sha256"],
            pins["corpus"]["release_content_sha256"],
        ),
        ("rules engine", kit.state["engine_commit"], pins["rules_engine"]["commit"]),
        ("model", kit.config["model"], pins["runner"]["model"]),
        (
            "Codex binary",
            kit.state["codex_bin_sha256"],
            pins["runner"]["cli_sha256"],
        ),
        ("mode", kit.config["mode"], pins["mode"]),
    ):
        if actual != pinned:
            raise KitError(f"the kit has another {label} than the reference pins")
    for citation in reference.citations:
        if kit.policy(citation)["tree"] != pins["policy"]["tree"]:
            raise KitError(f"{citation} saw another policy tree than the pinned one")
    settings = kit.settings(arm)
    out = []
    if settings["extra_args"]:
        out.append("extra arguments: " + " ".join(settings["extra_args"]))
    if settings["env"]:
        out.append(
            "environment: "
            + " ".join(f"{k}={v}" for k, v in sorted(settings["env"].items()))
        )
    pinned_limit = float(pins["case_timeout_seconds"])
    limits = {kit.timeout(arm, c) for c in reference.citations} - {pinned_limit}
    if limits:
        out.append(f"time limit {sorted(limits)} s, pinned {pinned_limit} s")
    return out


def reference_outcomes(
    run: KitRun,
    reference: Reference,
    texts: Mapping[str, str],
    release: BoundRelease = NO_RELEASE,
) -> list[UnitOutcome]:
    """Outcomes of the reference units in a kit run, in reference order.

    ``release`` is the bound corpus release for the start audit.
    """
    starts = start_check(reference, release)
    by_unit: dict[str, list[dict[str, Any]]] = {}
    for record in run.records:
        by_unit.setdefault(record["unit"]["citation"], []).append(record)
    absent = [c for c in reference.citations if c not in by_unit]
    if absent:
        raise KitError(
            f"the kit does not list {len(absent)} of {len(reference.units)} "
            "reference units"
        )
    return [
        outcome_from_local_records(
            unit,
            by_unit[unit["citation"]],
            run.module_paths.get(unit["citation"]),
            texts[unit["citation"]],
            starts,
        )
        for unit in reference.units
    ]
