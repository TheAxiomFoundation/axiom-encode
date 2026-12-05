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

The result pairs rep ``i`` of the baseline with rep ``i`` of the treatment for
every (case, runner) that both ran, and counts fixed / broken / both pass /
both fail on the deterministic gate pass. It reports an exact McNemar p and a
Newcombe paired 95% interval on the pass-rate difference. With more than one
rep, pairs of one case are clustered, so the report adds a per-case sign test
(the cluster-valid check) and says that McNemar is anti-conservative there.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from axiom_encode.harness.encodebench_stats import (
    PairedCounts,
    mcnemar_exact_p,
    newcombe_paired_interval,
    sign_test_p,
)
from axiom_encode.harness.eval_board import (
    EvalBoard,
    EvalBoardError,
    _payload_execution_identity,
    _payload_runner_identities,
    fold_eval_board,
    load_eval_suite_results,
    normalized_execution_identity,
    resolve_board_input_path,
)

ENCODER_TRACK_SCHEMA = "axiom-encode/encodebench-encoder-track/v1"
ENCODER_IDENTITY_KEY = "axiom_encode"
#: Only a timeout is left out as infra. An "error" cell also covers an
#: encoder that ran and wrote no artifact, which is an encoder failure.
INFRA_CELL_STATES = frozenset({"timeout"})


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


@dataclass
class EncoderTrackResult:
    suite_name: str
    baseline_sources: list[str]
    treatment_sources: list[str]
    baseline_encoder: Any
    treatment_encoder: Any
    runners: list[tuple[str, str, str]]
    reps: int
    counts: PairedCounts
    interval: tuple[float, float]
    mcnemar_p: float
    case_wins: int
    case_losses: int
    case_ties: int
    case_sign_p: float | None
    unpaired: list[str] = field(default_factory=list)
    excluded_infra: list[str] = field(default_factory=list)
    error_cells: dict[str, int] = field(default_factory=dict)
    per_case: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": ENCODER_TRACK_SCHEMA,
            "suite": self.suite_name,
            "baseline": {
                "sources": self.baseline_sources,
                "encoder": self.baseline_encoder,
            },
            "treatment": {
                "sources": self.treatment_sources,
                "encoder": self.treatment_encoder,
            },
            "runners": [
                {"name": n, "backend": b, "model": m} for n, b, m in self.runners
            ],
            "reps": self.reps,
            "pairs": self.counts.n,
            "both_pass": self.counts.both_pass,
            "fixed": self.counts.fixed,
            "broken": self.counts.broken,
            "both_fail": self.counts.both_fail,
            "baseline_pass_rate": round(self.counts.baseline_pass / self.counts.n, 6),
            "treatment_pass_rate": round(self.counts.treatment_pass / self.counts.n, 6),
            "difference": round(self.counts.difference, 6),
            "difference_ci95": [round(self.interval[0], 6), round(self.interval[1], 6)],
            "mcnemar_exact_p": round(self.mcnemar_p, 6),
            # Pairs are independent only with one rep and one runner; else
            # they cluster by case and McNemar is anti-conservative.
            "mcnemar_valid": self.reps == 1 and len(self.runners) == 1,
            "case_sign_test": {
                "wins": self.case_wins,
                "losses": self.case_losses,
                "ties": self.case_ties,
                "p": round(self.case_sign_p, 6)
                if self.case_sign_p is not None
                else None,
            },
            "unpaired": self.unpaired,
            "excluded_infra": self.excluded_infra,
            "error_cells": self.error_cells,
            "per_case": self.per_case,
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
    return _ArmInput(str(resolved), board, encoder, rest, runners, run_key)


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
    if [(c.index, c.name, c.sha256) for c in ref.cases] != [
        (c.index, c.name, c.sha256) for c in oth.cases
    ]:
        raise EncoderTrackError(
            f"Not comparable: case identities in {other.source} do not match "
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
    if reference.rest_identity != other.rest_identity:
        raise EncoderTrackError(
            f"Not comparable: execution identity apart from the encoder differs "
            f"between {other.source} and {reference.source} (rules engine, "
            "RuleSpec roots, PolicyEngine runtime, budgets, timeouts or retry "
            "policy); only the encoder may differ"
        )


def fold_encoder_track(
    baseline: Sequence[Path],
    treatment: Sequence[Path],
    *,
    allow_partial: bool = False,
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

    tally: Counter[str] = Counter()
    per_case: dict[tuple[int, str], list[int]] = {}
    unpaired: list[str] = []
    excluded_infra: list[str] = []
    error_cells: Counter[str] = Counter()
    for rep, (left, right) in enumerate(zip(base, treat), start=1):
        for case in reference.board.cases:
            for runner, _backend, _model in reference.runners:
                a = left.board.cells.get((case.index, runner))
                b = right.board.cells.get((case.index, runner))
                label = f"rep {rep} case #{case.index} runner {runner}"
                if a is None or b is None or "missing" in (a.state, b.state):
                    unpaired.append(label)
                    continue
                # A timeout is infra, not an encoder verdict: the pair is left
                # out and listed so a one-sided timeout pattern stays visible.
                # An error cell scores as a failure and is counted per arm.
                error_cells["baseline"] += int(a.state == "error")
                error_cells["treatment"] += int(b.state == "error")
                if {a.state, b.state} & INFRA_CELL_STATES:
                    excluded_infra.append(f"{label}: {a.state} vs {b.state}")
                    continue
                a_pass = a.state == "pass"
                b_pass = b.state == "pass"
                outcome = (
                    "both_pass"
                    if a_pass and b_pass
                    else "fixed"
                    if b_pass
                    else "broken"
                    if a_pass
                    else "both_fail"
                )
                tally[outcome] += 1
                # Clustered per case: all runners and reps of one case.
                score = per_case.setdefault((case.index, "*"), [0, 0])
                score[0] += int(a_pass)
                score[1] += int(b_pass)
    counts = PairedCounts(
        both_pass=tally["both_pass"],
        fixed=tally["fixed"],
        broken=tally["broken"],
        both_fail=tally["both_fail"],
    )
    if counts.n == 0:
        raise EncoderTrackError("The arms share no (case, runner) result to pair")
    wins = sum(1 for a, b in per_case.values() if b > a)
    losses = sum(1 for a, b in per_case.values() if a > b)
    ties = len(per_case) - wins - losses
    names = {case.index: case.name for case in reference.board.cases}
    return EncoderTrackResult(
        suite_name=reference.board.suite_name,
        baseline_sources=[arm.source for arm in base],
        treatment_sources=[arm.source for arm in treat],
        baseline_encoder=base[0].encoder_identity,
        treatment_encoder=treat[0].encoder_identity,
        runners=list(reference.runners),
        reps=len(base),
        counts=counts,
        interval=newcombe_paired_interval(counts),
        mcnemar_p=mcnemar_exact_p(counts.fixed, counts.broken),
        case_wins=wins,
        case_losses=losses,
        case_ties=ties,
        case_sign_p=(
            sign_test_p(wins, losses)
            if len(base) > 1 or len(reference.runners) > 1
            else None
        ),
        error_cells=dict(error_cells),
        unpaired=unpaired,
        excluded_infra=excluded_infra,
        per_case=[
            {
                "case": index,
                "name": names.get(index),
                "runner": runner,
                "baseline_passes": a,
                "treatment_passes": b,
            }
            for (index, runner), (a, b) in sorted(per_case.items())
        ],
    )


def render_encoder_track_markdown(result: EncoderTrackResult) -> str:
    data = result.to_json()
    lines = [
        f"# EncodeBench encoder-version track: {result.suite_name}",
        "",
        f"- Runners: {', '.join(f'{n}={b}:{m}' for n, b, m in result.runners)}",
        f"- Reps per arm: {result.reps}; pairs: {data['pairs']}",
        f"- Baseline pass: {data['baseline_pass_rate']:.1%}; "
        f"treatment pass: {data['treatment_pass_rate']:.1%}",
        f"- Difference (treatment - baseline): {data['difference']:+.1%} "
        f"(95% CI {data['difference_ci95'][0]:+.1%} to "
        f"{data['difference_ci95'][1]:+.1%}, Newcombe paired)",
        "",
        "| both pass | fixed | broken | both fail |",
        "|---:|---:|---:|---:|",
        f"| {data['both_pass']} | {data['fixed']} | {data['broken']} | "
        f"{data['both_fail']} |",
        "",
        f"Exact McNemar p = {data['mcnemar_exact_p']:.4f}"
        + (
            ""
            if data["mcnemar_valid"]
            else " (pairs are clustered by case across reps: anti-conservative; "
            "use the per-case sign test)"
        ),
    ]
    sign = data["case_sign_test"]
    if sign["p"] is not None:
        lines.append(
            f"Per-case sign test: {sign['wins']} better, {sign['losses']} worse, "
            f"{sign['ties']} tied; p = {sign['p']:.4f}"
        )
    if result.unpaired:
        lines.append(f"Unpaired (not run in one arm): {len(result.unpaired)}")
    if result.excluded_infra:
        lines.append(
            f"Left out as infra (timeout in an arm): "
            f"{len(result.excluded_infra)}; see excluded_infra"
        )
    lines.append(
        "Truth source: validator acceptance (deterministic gate pass); it is "
        "evidence of correctness only on truth units."
    )
    return "\n".join(lines) + "\n"
