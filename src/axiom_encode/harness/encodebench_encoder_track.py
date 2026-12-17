"""EncodeBench ``encoder-version`` track: one suite, one model, two encoder commits.

Each arm is one or more ``eval-suite`` outputs (repetitions). Every input is
first folded alone by ``eval_board.fold_eval_board``, so all of the board's
payload checks apply (schemas, evidence and row digests, runner declarations,
case bindings, coverage claim). Then the arms must be comparable:

* the same suite name, ordered case identities and corpus release identity;
* the same runner names with the same backend and model;
* no input or eval-suite run given twice (a copy is not a rep);
* the same normalized execution identity once only ``axiom_encode`` (the
  encoder checkout) is removed: rules engine, RuleSpec roots, PolicyEngine
  runtime, budgets, timeouts and retry policy must match;
* a different ``axiom_encode`` identity (otherwise it is not an encoder
  comparison), and one ``axiom_encode`` identity within each arm.

* one runner per comparison: a payload with several runners needs
  ``runner=`` (one comparison per runner, never pooled across runners);
* no two cases with the same canonical unit (corpus citation path).

Statistics are per canonical unit. Rep ``i`` of the baseline pairs with rep
``i`` of the treatment. The headline counts every paired cell: a timeout or
an encode error (which includes "no artifact produced") is a failure, never
dropped, because the eval output does not separate infrastructure failures
from encoder failures. A second, labelled analysis is conditional on both
arms producing an artifact.

Each unit is collapsed to one paired outcome per arm: pass when the unit
passes in more than half of its paired reps (with one rep, its only
outcome). Rates, the difference, exact McNemar and the Newcombe paired 95%
interval are computed on those unit outcomes, so every unit weighs the same
and reps can never narrow the interval. Below ``MIN_UNITS_FOR_INTERVAL``
units the interval is "not supported". The primary test is the unit sign
test on per-unit pass fractions. Cell-level counts are descriptive only.
Admission bindings (source, context, engine, corpus, RuleSpec, options) must
agree across every input of both arms; only their encoder part may differ.
The suite manifest bytes must be identical (they carry suite-level context,
mode, dependency roots and per-case options, which case identities do not),
and a runner must have run one recorded CLI binary in every input. A local
CLI binary that is not recorded is a refusal unless
``allow_unrecorded_runner_binary`` is set; it is then listed as unverified.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from axiom_encode.harness.encodebench_facts import result_has_artifact
from axiom_encode.harness.encodebench_stats import (
    PairedCounts,
    mcnemar_exact_p,
    newcombe_paired_interval,
    sign_test_p,
)
from axiom_encode.harness.eval_board import (
    EvalBoard,
    EvalBoardError,
    _AdmissionIdentity,
    _merge_admission_identities,
    _payload_admission_scoring,
    _payload_case_identities,
    _payload_execution_identity,
    _payload_runner_identities,
    fold_eval_board,
    load_eval_suite_results,
    normalized_execution_identity,
    resolve_board_input_path,
)

ENCODER_TRACK_SCHEMA = "axiom-encode/encodebench-encoder-track/v1"
ENCODER_IDENTITY_KEY = "axiom_encode"
#: Cells in which the encoder produced no scored artifact. They count as
#: failures in the headline; the conditional analysis leaves their pairs out.
ADMISSION_ENCODER_KEY = "encoder"
#: Backends that run a local CLI binary. Codex rows record the binary's
#: version and digest; a row of these backends without them cannot prove
#: that both arms ran the same binary.
LOCAL_BINARY_BACKENDS = frozenset({"codex", "claude"})
#: Below this many units no interval is printed: "interval not supported".
MIN_UNITS_FOR_INTERVAL = 5
#: Trust level of a fold's inputs. ``eval-suite`` outputs carry signed
#: evidence; local A/B attempt records are unsigned local measurements.
SIGNED_EVIDENCE = "signed-eval-suite"
LOCAL_UNSIGNED_EVIDENCE = "local-unsigned"
#: Cell states left out of the pairing (listed as unpaired).
#: ``non_computational`` (a unit with nothing to compute, proven from its
#: source) is a measured result but neither a pass nor a failure, so a pair
#: with one is listed, never scored.
EXCLUDED_STATES = frozenset(
    {"missing", "infra", "incomplete", "non_computational", "deferred_only"}
)


class EncoderTrackError(EvalBoardError):
    """The two arms cannot be compared as an encoder-version pair."""


@dataclass
class _ArmInput:
    source: str
    board: EvalBoard
    encoder_identity: Any
    rest_identity: Any
    runners: tuple[tuple[str, str, str], ...]
    run_key: str
    #: The complete persisted case identities, as eval-board compares them.
    case_identities: list[dict]
    #: Digest of the suite manifest bytes: every manifest-level generation
    #: input (allow_context, mode, dependency roots, per-case options).
    manifest_sha256: str
    #: runner -> recorded runner-binary identities of rows that generated.
    runner_binaries: dict[str, set[tuple[str | None, str | None]]]
    #: runners with a generating row whose binary identity is not recorded.
    unrecorded_binaries: set[str]
    admission_scored: bool
    #: Admission identities per case with the encoder part removed: they must
    #: agree across every input of both arms.
    admission_identities: dict[int, _AdmissionIdentity]
    #: (case index, runner) -> whether the result carries a bound artifact.
    artifact: dict[tuple[int, str], bool]


@dataclass
class EncoderTrackResult:
    suite_name: str
    baseline_sources: list[str]
    treatment_sources: list[str]
    baseline_encoder: Any
    treatment_encoder: Any
    runner: tuple[str, str, str]
    reps: int
    #: Per unit: majority outcome per arm (pass in more than half of the
    #: unit's paired reps). With one rep this is the unit's only outcome.
    unit_counts: PairedCounts
    interval: tuple[float, float] | None
    mcnemar_p: float
    unit_wins: int
    unit_losses: int
    unit_ties: int
    unit_sign_p: float
    baseline_mean_pass: float
    treatment_mean_pass: float
    cell_counts: PairedCounts
    conditional_counts: PairedCounts
    no_artifact_cells: dict[str, int] = field(default_factory=dict)
    unpaired: list[str] = field(default_factory=list)
    unverified_inputs: list[str] = field(default_factory=list)
    evidence: str = SIGNED_EVIDENCE
    #: Whether the units were checked against the suite manifest (always
    #: for eval-suite inputs, whose signed coverage claim binds the cases).
    suite_manifest_checked: bool = True
    #: Set when ``incomplete`` cells were excluded: the same statistics with
    #: every incomplete cell counted as a failure. Excluding them is
    #: outcome-dependent (an incomplete unit has not passed yet), so it
    #: favours the arm that has them; the worst case bounds that.
    worst_case: dict[str, Any] | None = None
    per_unit: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        def counts_json(counts: PairedCounts) -> dict[str, Any]:
            return {
                "n": counts.n,
                "both_pass": counts.both_pass,
                "fixed": counts.fixed,
                "broken": counts.broken,
                "both_fail": counts.both_fail,
            }

        name, backend, model = self.runner
        units = self.unit_counts
        return {
            "schema": ENCODER_TRACK_SCHEMA,
            "evidence": self.evidence,
            "suite_manifest_checked": self.suite_manifest_checked,
            "worst_case_incomplete_as_fail": self.worst_case,
            "suite": self.suite_name,
            "baseline": {
                "sources": self.baseline_sources,
                "encoder": self.baseline_encoder,
            },
            "treatment": {
                "sources": self.treatment_sources,
                "encoder": self.treatment_encoder,
            },
            "runner": {"name": name, "backend": backend, "model": model},
            "reps": self.reps,
            "units": units.n,
            "estimand": (
                "share of units that pass in a majority (more than half) of "
                "their paired reps; every unit weighs the same"
            ),
            **{k: v for k, v in counts_json(units).items() if k != "n"},
            "baseline_pass_rate": round(units.baseline_pass / units.n, 6),
            "treatment_pass_rate": round(units.treatment_pass / units.n, 6),
            "difference": round(units.difference, 6),
            "difference_ci95": (
                [round(self.interval[0], 6), round(self.interval[1], 6)]
                if self.interval is not None
                else None
            ),
            "interval_method": (
                "Newcombe paired 95% interval on per-unit majority outcomes"
                if self.interval is not None
                else f"interval not supported (fewer than {MIN_UNITS_FOR_INTERVAL} units)"
            ),
            "mcnemar_exact_p": round(self.mcnemar_p, 6),
            # The Newcombe interval is approximate, not an inversion of the
            # exact test; when they disagree the exact test decides.
            "interval_excludes_zero_but_exact_test_not_significant": bool(
                self.interval is not None
                and (self.interval[0] > 0 or self.interval[1] < 0)
                and self.mcnemar_p > 0.05
            ),
            "unit_sign_test": {
                "wins": self.unit_wins,
                "losses": self.unit_losses,
                "ties": self.unit_ties,
                "p": round(self.unit_sign_p, 6),
                "basis": "per-unit pass fraction over paired reps",
            },
            "mean_unit_pass_fraction": {
                "baseline": round(self.baseline_mean_pass, 6),
                "treatment": round(self.treatment_mean_pass, 6),
                "label": "descriptive; every unit weighs the same",
            },
            "cells": {
                "label": "every paired cell (reps not collapsed); descriptive only",
                **counts_json(self.cell_counts),
            },
            "no_artifact_cells": self.no_artifact_cells,
            "conditional_on_artifact": {
                "label": "cells where both arms carry an artifact; not the headline",
                **counts_json(self.conditional_counts),
            },
            "unpaired": self.unpaired,
            "unverified_inputs": self.unverified_inputs,
            "per_unit": self.per_unit,
        }


def _arm_input(path: Path, *, allow_partial: bool) -> _ArmInput:
    resolved = resolve_board_input_path(Path(path))
    board = fold_eval_board([resolved], allow_partial=allow_partial)
    payload = load_eval_suite_results(resolved)
    identity, _digest = _payload_execution_identity(payload, str(resolved))
    normalized = normalized_execution_identity(identity)
    if not isinstance(normalized, dict) or ENCODER_IDENTITY_KEY not in normalized:
        raise EncoderTrackError(
            f"Execution identity of {resolved} names no {ENCODER_IDENTITY_KEY!r}"
        )
    rest = copy.deepcopy(normalized)
    encoder = rest.pop(ENCODER_IDENTITY_KEY)
    runners = tuple(
        (identity["name"], identity["backend"], identity["model"])
        for identity in _payload_runner_identities(payload, str(resolved))
    )
    run_key = json.dumps(payload["evidence"].get("run"), sort_keys=True)
    manifest_sha256 = payload["evidence"]["manifest"].get("content_sha256")
    if not (
        isinstance(manifest_sha256, str)
        and len(manifest_sha256) == 64
        and all(ch in "0123456789abcdef" for ch in manifest_sha256)
    ):
        raise EncoderTrackError(
            f"{resolved} records no suite manifest digest; the manifest-level "
            "generation inputs cannot be compared"
        )
    scored, identities = _payload_admission_scoring(payload, str(resolved))
    stripped = {
        index: _AdmissionIdentity(
            {k: v for k, v in identity.value.items() if k != ADMISSION_ENCODER_KEY},
            identity.missing_context_allowed,
        )
        for index, identity in identities.items()
    }
    artifact: dict[tuple[int, str], bool] = {}
    binaries: dict[str, set[tuple[str | None, str | None]]] = {}
    unrecorded: set[str] = set()
    for result in payload.get("results") or []:
        # A row without a trace does not prove the runner never ran (an
        # artifact write can fail after the call), so every row of a local
        # CLI backend must record its binary, or the binary is unverified.
        runner_name = str(result.get("runner"))
        if result.get("backend") == "codex" and result.get("codex_cli_sha256"):
            binaries.setdefault(runner_name, set()).add(
                (result.get("codex_cli_version"), result.get("codex_cli_sha256"))
            )
        elif result.get("backend") in LOCAL_BINARY_BACKENDS:
            unrecorded.add(runner_name)
        case = result.get("eval_case") or {}
        artifact[(case.get("index"), result.get("runner"))] = result_has_artifact(
            result
        )
    return _ArmInput(
        str(resolved),
        board,
        encoder,
        rest,
        runners,
        run_key,
        _payload_case_identities(payload, str(resolved)),
        manifest_sha256,
        binaries,
        unrecorded,
        scored,
        stripped,
        artifact,
    )


def _check_arm(arm: list[_ArmInput], label: str) -> None:
    if not arm:
        raise EncoderTrackError(f"The {label} arm has no input")
    first = arm[0]
    for other in arm[1:]:
        if other.encoder_identity != first.encoder_identity:
            raise EncoderTrackError(
                f"The {label} arm mixes encoder identities: {other.source} "
                f"differs from {first.source}; one arm is one encoder commit"
            )


def _check_comparable(reference: _ArmInput, other: _ArmInput) -> None:
    ref, oth = reference.board, other.board
    if ref.suite_name != oth.suite_name:
        raise EncoderTrackError(
            f"Not comparable: suite {oth.suite_name!r} in {other.source} does "
            f"not match {ref.suite_name!r} in {reference.source}"
        )
    if reference.case_identities != other.case_identities:
        raise EncoderTrackError(
            f"Not comparable: case identities (index, name, kind, canonical "
            f"citation, oracle, digest) in {other.source} do not match "
            f"{reference.source}"
        )
    if ref.corpus_identity != oth.corpus_identity:
        raise EncoderTrackError(
            f"Not comparable: corpus release in {other.source} does not match "
            f"{reference.source}"
        )
    if reference.runners != other.runners:
        raise EncoderTrackError(
            f"Not comparable: runners (name, backend, model) in {other.source} "
            f"do not match {reference.source}; an encoder comparison holds the "
            "model fixed"
        )
    if reference.manifest_sha256 != other.manifest_sha256:
        raise EncoderTrackError(
            f"Not comparable: the suite manifest bytes of {other.source} differ "
            f"from {reference.source}. Suite-level context, mode, dependency "
            "roots and per-case options reach generation, and case identities "
            "do not cover them; both arms must run the same manifest file"
        )
    if reference.admission_scored != other.admission_scored:
        raise EncoderTrackError(
            f"Not comparable: admission scoring presence in {other.source} "
            f"does not match {reference.source}"
        )
    if reference.rest_identity != other.rest_identity:
        raise EncoderTrackError(
            f"Not comparable: execution identity apart from the encoder differs "
            f"between {other.source} and {reference.source} (rules engine, "
            "RuleSpec roots, PolicyEngine runtime, budgets, timeouts or retry "
            "policy); only the encoder may differ"
        )


def _classify(a_pass: bool, b_pass: bool) -> str:
    if a_pass and b_pass:
        return "both_pass"
    if b_pass:
        return "fixed"
    if a_pass:
        return "broken"
    return "both_fail"


def fold_encoder_track(
    baseline: Sequence[Path],
    treatment: Sequence[Path],
    *,
    allow_partial: bool = False,
    runner: str | None = None,
    allow_unrecorded_runner_binary: bool = False,
) -> EncoderTrackResult:
    """Pair two encoder arms of one suite run with one model."""
    base = [_arm_input(p, allow_partial=allow_partial) for p in baseline]
    treat = [_arm_input(p, allow_partial=allow_partial) for p in treatment]
    _check_arm(base, "baseline")
    _check_arm(treat, "treatment")
    seen_sources: set[str] = set()
    seen_runs: set[str] = set()
    for arm_input in [*base, *treat]:
        if arm_input.source in seen_sources or arm_input.run_key in seen_runs:
            raise EncoderTrackError(
                f"{arm_input.source} repeats an input or an eval-suite run "
                "already given; each rep must be a separate run"
            )
        seen_sources.add(arm_input.source)
        seen_runs.add(arm_input.run_key)
    reference = base[0]
    for arm_input in [*base[1:], *treat]:
        _check_comparable(reference, arm_input)
    binaries: dict[str, set[tuple[str | None, str | None]]] = {}
    unrecorded: set[str] = set()
    for arm_input in [*base, *treat]:
        for name, values in arm_input.runner_binaries.items():
            binaries.setdefault(name, set()).update(values)
        unrecorded |= arm_input.unrecorded_binaries
    for name, values in sorted(binaries.items()):
        if len(values) > 1:
            raise EncoderTrackError(
                f"Not comparable: runner {name!r} ran different CLI binaries "
                f"across the inputs ({sorted(values, key=str)})"
            )
    if unrecorded and not allow_unrecorded_runner_binary:
        raise EncoderTrackError(
            f"Not comparable: the CLI binary of runner(s) {sorted(unrecorded)} is "
            "not recorded on a row that generated, so the arms cannot be shown "
            "to share it. Pass allow_unrecorded_runner_binary to fold anyway; "
            "the result then lists it as an unverified input"
        )
    if base[0].encoder_identity == treat[0].encoder_identity:
        raise EncoderTrackError(
            "Both arms carry the same encoder identity; an encoder-version "
            "comparison needs two encoder commits (or working trees)"
        )
    if len(base) != len(treat):
        raise EncoderTrackError(
            f"Arms have different repetition counts ({len(base)} vs "
            f"{len(treat)}); pair rep i with rep i"
        )
    declared = {r[0]: r for r in reference.runners}
    if runner is None:
        if len(declared) != 1:
            raise EncoderTrackError(
                f"The suite runs {len(declared)} runners; name one with "
                "runner= (one comparison per runner, never pooled)"
            )
        runner = next(iter(declared))
    if runner not in declared:
        raise EncoderTrackError(f"Runner {runner!r} is not declared by the suite")
    unit_of: dict[int, str] = {}
    seen_units: dict[str, int] = {}
    for case in reference.board.cases:
        unit = case.corpus_citation_path or case.name
        if unit in seen_units:
            raise EncoderTrackError(
                f"Cases #{seen_units[unit]} and #{case.index} are the same unit "
                f"{unit!r}; a suite must list each canonical unit once"
            )
        seen_units[unit] = case.index
        unit_of[case.index] = unit

    merged: dict[int, _AdmissionIdentity] = {}
    unbound_cases: set[int] = set()
    for arm_input in [*base, *treat]:
        if arm_input.admission_scored:
            # A scored row without an identity (not applicable to its
            # backend) binds nothing: listed, never read as a match.
            unbound_cases |= {case.index for case in reference.board.cases} - set(
                arm_input.admission_identities
            )
        for index, identity in arm_input.admission_identities.items():
            if index in merged:
                combined = _merge_admission_identities(merged[index], identity)
                if combined is None:
                    raise EncoderTrackError(
                        f"Not comparable: the admission binding of case #{index} "
                        f"in {arm_input.source} differs (source, context, engine, "
                        "corpus, RuleSpec or options); only the encoder may differ"
                    )
                identity = combined
            merged[index] = identity

    rep_cells: list[tuple[dict[str, Cell], dict[str, Cell]]] = []
    for left, right in zip(base, treat):
        sides = []
        for arm_input in (left, right):
            side: dict[str, Cell] = {}
            for case in reference.board.cases:
                key = (case.index, runner)
                cell = arm_input.board.cells.get(key)
                state = (
                    "missing"
                    if cell is None or cell.state == "missing"
                    else cell.state
                    if cell.state in {"pass", "non_computational", "deferred_only"}
                    else "fail"
                )
                side[unit_of[case.index]] = Cell(
                    state, arm_input.artifact.get(key, False)
                )
            sides.append(side)
        rep_cells.append((sides[0], sides[1]))
    return score_encoder_track(
        evidence=SIGNED_EVIDENCE,
        suite_name=reference.board.suite_name,
        units=[unit_of[case.index] for case in reference.board.cases],
        rep_cells=rep_cells,
        baseline_sources=[arm.source for arm in base],
        treatment_sources=[arm.source for arm in treat],
        baseline_encoder=base[0].encoder_identity,
        treatment_encoder=treat[0].encoder_identity,
        runner=declared[runner],
        unverified_inputs=[
            *(
                f"CLI binary of runner {name!r} (not recorded)"
                for name in sorted(unrecorded)
            ),
            *(
                [
                    "admission binding of case(s) "
                    f"{sorted(unbound_cases)} (absent in an admission-scored input)"
                ]
                if unbound_cases
                else []
            ),
            "runner configuration and login outside the recorded identity "
            "(held fixed by the local A/B procedure, not by evidence)",
        ],
    )


@dataclass(frozen=True)
class Cell:
    """One paired-fold cell: a unit in one rep of one arm.

    ``state`` is ``pass``, ``fail`` (timeouts and encode errors included),
    ``missing`` (not run), ``infra`` (no measured attempt: only
    infrastructure failures), ``incomplete`` (no pass and fewer measured
    attempts than the budget) or ``non_computational`` (the unit states
    nothing to compute). The last four are excluded and listed, never a
    pass or a failure.
    """

    state: str
    artifact: bool = False


def score_encoder_track(
    *,
    evidence: str,
    suite_name: str,
    units: Sequence[str],
    rep_cells: Sequence[tuple[dict[str, Cell], dict[str, Cell]]],
    baseline_sources: list[str],
    treatment_sources: list[str],
    baseline_encoder: Any,
    treatment_encoder: Any,
    runner: tuple[str, str, str],
    unverified_inputs: list[str],
) -> EncoderTrackResult:
    """The paired statistics of both input paths (one implementation).

    ``rep_cells[i]`` holds rep ``i`` of the baseline and of the treatment,
    keyed by canonical unit. A pair with a ``missing`` or ``infra`` cell is
    listed as unpaired and left out; every other non-pass cell is a failure.
    """
    cells: Counter[str] = Counter()
    conditional: Counter[str] = Counter()
    per_unit: dict[str, list[int]] = {}
    unpaired: list[str] = []
    no_artifact: Counter[str] = Counter()
    for rep, (left, right) in enumerate(rep_cells, start=1):
        for unit in units:
            a = left.get(unit, Cell("missing"))
            b = right.get(unit, Cell("missing"))
            if {a.state, b.state} & EXCLUDED_STATES:
                reasons = [
                    f"{label} {cell.state}"
                    for label, cell in (("baseline", a), ("treatment", b))
                    if cell.state in EXCLUDED_STATES
                ]
                unpaired.append(f"rep {rep} unit {unit} ({', '.join(reasons)})")
                continue
            no_artifact["baseline"] += int(not a.artifact)
            no_artifact["treatment"] += int(not b.artifact)
            # Headline: any non-pass cell (timeout and encode error included)
            # is a failure.
            a_pass = a.state == "pass"
            b_pass = b.state == "pass"
            outcome = _classify(a_pass, b_pass)
            cells[outcome] += 1
            if a.artifact and b.artifact:
                conditional[outcome] += 1
            score = per_unit.setdefault(unit, [0, 0, 0])
            score[0] += int(a_pass)
            score[1] += int(b_pass)
            score[2] += 1

    def as_counts(counter: Counter[str]) -> PairedCounts:
        return PairedCounts(
            both_pass=counter["both_pass"],
            fixed=counter["fixed"],
            broken=counter["broken"],
            both_fail=counter["both_fail"],
        )

    worst_case: dict[str, Any] | None = None
    incomplete = sum(
        1
        for left, right in rep_cells
        for side in (left, right)
        for cell in side.values()
        if cell.state == "incomplete"
    )
    if incomplete:
        as_fail = [
            tuple(
                {
                    unit: Cell("fail", cell.artifact)
                    if cell.state == "incomplete"
                    else cell
                    for unit, cell in side.items()
                }
                for side in pair
            )
            for pair in rep_cells
        ]
        worst = score_encoder_track(
            evidence=evidence,
            suite_name=suite_name,
            units=units,
            rep_cells=as_fail,  # type: ignore[arg-type]
            baseline_sources=baseline_sources,
            treatment_sources=treatment_sources,
            baseline_encoder=baseline_encoder,
            treatment_encoder=treatment_encoder,
            runner=runner,
            unverified_inputs=[],
        ).to_json()
        worst_case = {
            "label": (
                "every incomplete cell (no pass, budget not used up) counted as "
                "a failure; the headline excludes them, which favours the arm "
                "that has them"
            ),
            "incomplete_cells": incomplete,
            **{
                key: worst[key]
                for key in (
                    "units",
                    "both_pass",
                    "fixed",
                    "broken",
                    "both_fail",
                    "baseline_pass_rate",
                    "treatment_pass_rate",
                    "difference",
                    "difference_ci95",
                    "mcnemar_exact_p",
                    "unit_sign_test",
                )
            },
        }
    if not per_unit:
        if worst_case is not None:
            raise EncoderTrackError(
                "The arms share no measured unit to pair; counting the "
                f"{incomplete} incomplete cell(s) as failures would give "
                f"difference {worst_case['difference']:+.1%}"
            )
        raise EncoderTrackError("The arms share no unit result to pair")
    # One paired outcome per unit: the majority outcome over its paired reps
    # (a half is not a majority). Reps can then never narrow the interval:
    # identical reps give the one-rep outcome exactly.
    unit_outcomes: Counter[str] = Counter()
    for a, b, n in per_unit.values():
        unit_outcomes[_classify(2 * a > n, 2 * b > n)] += 1
    unit_counts = as_counts(unit_outcomes)
    interval = (
        newcombe_paired_interval(unit_counts)
        if unit_counts.n >= MIN_UNITS_FOR_INTERVAL
        else None
    )
    wins = sum(1 for a, b, n in per_unit.values() if b > a)
    losses = sum(1 for a, b, n in per_unit.values() if a > b)
    return EncoderTrackResult(
        suite_name=suite_name,
        baseline_sources=baseline_sources,
        treatment_sources=treatment_sources,
        baseline_encoder=baseline_encoder,
        treatment_encoder=treatment_encoder,
        runner=runner,
        reps=len(rep_cells),
        unit_counts=unit_counts,
        interval=interval,
        mcnemar_p=mcnemar_exact_p(unit_counts.fixed, unit_counts.broken),
        unit_wins=wins,
        unit_losses=losses,
        unit_ties=len(per_unit) - wins - losses,
        unit_sign_p=sign_test_p(wins, losses),
        baseline_mean_pass=sum(a / n for a, _b, n in per_unit.values()) / len(per_unit),
        treatment_mean_pass=sum(b / n for _a, b, n in per_unit.values())
        / len(per_unit),
        cell_counts=as_counts(cells),
        conditional_counts=as_counts(conditional),
        no_artifact_cells=dict(no_artifact),
        unpaired=unpaired,
        unverified_inputs=unverified_inputs,
        evidence=evidence,
        worst_case=worst_case,
        per_unit=[
            {
                "unit": unit,
                "paired_reps": n,
                "baseline_passes": a,
                "treatment_passes": b,
            }
            for unit, (a, b, n) in sorted(per_unit.items())
        ],
    )


def render_encoder_track_markdown(result: EncoderTrackResult) -> str:
    data = result.to_json()
    cond = data["conditional_on_artifact"]
    ci = data["difference_ci95"]
    interval = (
        f"95% CI {ci[0]:+.1%} to {ci[1]:+.1%}; {data['interval_method']}"
        if ci is not None
        else data["interval_method"]
    )
    worst = data["worst_case_incomplete_as_fail"]
    lines = [
        f"# EncodeBench encoder-version track: {result.suite_name}",
        "",
        f"- Evidence: {data['evidence']}"
        + (
            " (unsigned local measurement: not verified by signed evidence)"
            if data["evidence"] == LOCAL_UNSIGNED_EVIDENCE
            else ""
        ),
        f"- Runner: {data['runner']['name']}={data['runner']['backend']}:"
        f"{data['runner']['model']}",
        f"- Units: {data['units']}; reps per arm: {data['reps']}; "
        f"unpaired (excluded): {len(data['unpaired'])}"
        + (" (PARTIAL RUN)" if data["unpaired"] else "")
        + (
            ""
            if data["suite_manifest_checked"]
            else "; units NOT checked against a suite manifest"
        )
        + (
            f"; {worst['incomplete_cells']} incomplete cell(s) excluded: this "
            "favours the arm that has them (worst case below)"
            if worst is not None
            else ""
        ),
        f"- Estimand: {data['estimand']}. Timeouts and encode errors count as "
        "failures.",
        f"- Baseline: {data['baseline_pass_rate']:.1%}; treatment: "
        f"{data['treatment_pass_rate']:.1%}; difference "
        f"{data['difference']:+.1%} ({interval})",
        *(
            [
                f"- Worst case, incomplete counted as failures: units "
                f"{worst['units']}; baseline {worst['baseline_pass_rate']:.1%}; "
                f"treatment {worst['treatment_pass_rate']:.1%}; difference "
                f"{worst['difference']:+.1%}; fixed {worst['fixed']}, broken "
                f"{worst['broken']}; sign test p = "
                f"{worst['unit_sign_test']['p']:.4f}"
            ]
            if worst is not None
            else []
        ),
        "",
        "| units: both pass | fixed | broken | both fail |",
        "|---:|---:|---:|---:|",
        f"| {data['both_pass']} | {data['fixed']} | {data['broken']} | "
        f"{data['both_fail']} |",
        "",
    ]
    sign = data["unit_sign_test"]
    lines.append(
        f"Primary test, unit sign test (per-unit pass fraction): {sign['wins']} "
        f"better, {sign['losses']} worse, {sign['ties']} tied; p = {sign['p']:.4f}"
    )
    lines.append(
        f"Exact McNemar on per-unit majority outcomes: p = {data['mcnemar_exact_p']:.4f}"
    )
    if data["interval_excludes_zero_but_exact_test_not_significant"]:
        lines.append(
            "Caution: the approximate interval excludes 0 but the exact test is "
            "not significant at 0.05; read the exact test."
        )
    mean = data["mean_unit_pass_fraction"]
    lines.append(
        f"Mean per-unit pass fraction (descriptive): baseline {mean['baseline']:.1%}, "
        f"treatment {mean['treatment']:.1%}"
    )
    lines.append(
        f"No artifact: baseline {data['no_artifact_cells'].get('baseline', 0)}, "
        f"treatment {data['no_artifact_cells'].get('treatment', 0)} cells. "
        f"Conditional on both arms carrying an artifact (not the headline): "
        f"{cond['n']} cells, fixed {cond['fixed']}, broken {cond['broken']}"
    )
    if result.unpaired:
        lines.append(f"Unpaired (not run in one arm): {len(result.unpaired)}")
    for item in result.unverified_inputs:
        lines.append(f"Unverified input: {item}")
    lines.append(
        "Truth source: validator acceptance (deterministic gate pass); it is "
        "evidence of correctness only on truth units."
    )
    return "\n".join(lines) + "\n"
