"""Experiment only: a two-call encode in which the tests are written second.

Call 1 is today's encode call: it writes the module and its tests. Call 2
gets the module of call 1 as a fixed, hash-bound input and writes the
companion test file again, from the rules of the module and the test
obligation checklist of the prompt. The tests of call 1 are dropped.

The harness already holds the second call: `run_model_eval` with a
`ValidationRetryCandidate` and `repair_candidate_tests_only=True` keeps the
module read-only and accepts only a test file. This module calls
`run_model_eval` two times, keeps a copy of what call 1 wrote, and joins the
two results into one. No production path uses it. The run wrapper of a
benchmark arm puts `wrap` around the `run_model_eval` that its encode entry
point calls.

One attempt, two calls. Call 2 never sees a validator finding: it gets the
module, an empty test list and no feedback, so the pair is one generation
attempt and not a repair loop. A call that already is a retry or a repair,
or that carries a review contract, is passed through unchanged; this arm
does not combine with retries. Run it with escalation off and without
apply (see `docs/tests-second-experiment.md`).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .evals import EvalResult, ValidationRetryCandidate, _rulespec_test_path

# The companion tests that call 2 starts from: none. Nothing of call 1 is
# kept, so nothing has to be preserved.
_NO_TESTS = "[]\n"
_CALL_1_COPY_DIR = "tests-second-call-1"
# Copies are not `.yaml` files: a validator that scans a tree for modules
# must not read the call 1 copy as a second module.
_CALL_1_COPY_SUFFIX = ".call-1"
_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "reasoning_output_tokens",
)
_COST_FIELDS = ("estimated_cost_usd", "actual_cost_usd")
# Arguments that make a call a retry, a repair or a contract-bound call.
_PASS_THROUGH_VALUES = (
    ("validation_retry_candidate", "the call carries a candidate"),
    ("validation_retry_feedback", "the call carries validation feedback"),
    ("required_test_case_contracts", "the call carries a test case contract"),
    (
        "required_deferred_output_contracts",
        "the call carries a deferred output contract",
    ),
    ("review_findings_paths", "the call carries review findings"),
    ("repair_candidate_tests_only", "the call sets repair_candidate_tests_only"),
    ("accept_valid_retry_candidate", "the call sets accept_valid_retry_candidate"),
    ("producer_review_guidance", "the call sets producer_review_guidance"),
    ("legacy_replacement", "the call sets legacy_replacement"),
)


@dataclass(frozen=True)
class TestsSecondRecord:
    """What the two calls of one unit cost, and why call 2 did or did not run."""

    __test__ = False  # not a pytest class

    citation: str
    runner: str
    second_call: str  # "ran", or the reason it did not
    calls: tuple[dict[str, object], ...]


@dataclass
class TestsSecond:
    """Wraps a `run_model_eval` so that each first attempt gets a second call."""

    __test__ = False  # not a pytest class

    records: list[TestsSecondRecord] = field(default_factory=list)

    def wrap(self, run_model_eval: Callable[..., list[EvalResult]]):
        def run(*args: Any, **kwargs: Any) -> list[EvalResult]:
            return self._run(run_model_eval, args, kwargs)

        return run

    def _record(self, result: EvalResult, second_call: str, *later: EvalResult) -> None:
        self.records.append(
            TestsSecondRecord(
                result.citation,
                result.runner,
                second_call,
                tuple(_call_cost(item) for item in (result, *later)),
            )
        )

    def _run(
        self,
        run_model_eval: Callable[..., list[EvalResult]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> list[EvalResult]:
        first = run_model_eval(*args, **kwargs)
        reason = _pass_through_reason(args, kwargs)
        if reason is None and len(first) != 1:
            reason = "not one citation and one runner"
        if reason is not None:
            for result in first:
                self._record(result, reason)
            return first
        (result,) = first
        module_file = Path(result.output_file)
        if not result.output_file or not module_file.is_file():
            self._record(result, "call 1 wrote no module")
            return first
        try:
            # `newline=""`: the module is hash-bound, so no line ending is
            # translated on the way in.
            module_text = module_file.read_text(encoding="utf-8", newline="")
            candidate = ValidationRetryCandidate(
                rulespec=module_text,
                tests=_NO_TESTS,
                context_role="tests_second",
            )
            _keep_call_1_files(result, kwargs.get("output_root"))
        except (OSError, ValueError) as error:
            # Call 1 stands as the result of the unit.
            self._record(result, f"call 2 could not start: {type(error).__name__}")
            return first
        try:
            second = run_model_eval(
                **{
                    **kwargs,
                    "validation_retry_candidate": candidate,
                    "repair_candidate_tests_only": True,
                    # Never a finding: call 2 is not a repair.
                    "validation_retry_feedback": (),
                },
            )
        except BaseException as error:
            # Keep the cost of call 1 on record; the failure stays a failure.
            self._record(result, f"call 2 raised: {type(error).__name__}")
            raise
        if len(second) != 1:
            raise ValueError("the tests-second call returned no single result")
        (final,) = second
        self._record(result, "ran", final)
        return [_joined_result(result, final)]


def _joined_result(first: EvalResult, final: EvalResult) -> EvalResult:
    """One result for the final artifact, with the cost of both calls.

    The module is the one call 1 wrote, so the record of what the encoder
    did to the module in call 1 (quote repairs) is carried forward. The
    trace, manifest and prompt hash are those of call 2; `TestsSecondRecord`
    keeps those of call 1.
    """

    return replace(
        final,
        duration_ms=first.duration_ms + final.duration_ms,
        retry_count=first.retry_count + final.retry_count,
        unexpected_accesses=[
            *first.unexpected_accesses,
            *(
                access
                for access in final.unexpected_accesses
                if access not in first.unexpected_accesses
            ),
        ],
        auto_repaired_unquoted_source_scalars=list(
            first.auto_repaired_unquoted_source_scalars
        ),
        generated_output_repaired_by_encoder=(
            first.generated_output_repaired_by_encoder
        ),
        **{name: getattr(first, name) + getattr(final, name) for name in _TOKEN_FIELDS},
        **{
            name: _sum_cost(getattr(first, name), getattr(final, name))
            for name in _COST_FIELDS
        },
    )


def _sum_cost(first: float | None, second: float | None) -> float | None:
    """The sum of two costs; unknown only when both are unknown."""

    if first is None and second is None:
        return None
    return (first or 0.0) + (second or 0.0)


def _pass_through_reason(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """Why this call gets no second call, or ``None`` for a first attempt."""

    if args:
        # The encode entry point calls with keywords only. A positional call
        # could hide a candidate or a flag, so it gets no second call.
        return "the call has positional arguments"
    for name, reason in _PASS_THROUGH_VALUES:
        if kwargs.get(name):
            return reason
    citations = kwargs.get("citations")
    if not isinstance(citations, (list, tuple)) or len(citations) != 1:
        return "not one citation and one runner"
    return None


def _keep_call_1_files(result: EvalResult, output_root: object) -> None:
    """Copy what call 1 wrote, before call 2 writes over it.

    The copies go to `<output root>/tests-second-call-1/<runner>/<module
    path without suffix>/`, outside the tree of the runner that validation
    reads, and their names do not end in `.yaml`. Without an output root they go beside the module, still
    under the other suffix.
    """

    module_file = Path(result.output_file)
    if isinstance(output_root, (str, Path)):
        runner_tree = Path(output_root) / result.runner
        try:
            unit = module_file.relative_to(runner_tree).with_suffix("")
        except ValueError:
            unit = Path(module_file.stem)
        # One directory for each unit: two units can have a module of the
        # same name, and every unit has a `context-manifest.json`.
        keep = Path(output_root) / _CALL_1_COPY_DIR / result.runner / unit
    else:
        keep = module_file.parent / _CALL_1_COPY_DIR / module_file.stem
    keep.mkdir(parents=True, exist_ok=True)
    sources = [module_file, _rulespec_test_path(module_file)]
    sources.extend(
        Path(name) for name in (result.trace_file, result.context_manifest_file) if name
    )
    for path in sources:
        if path.is_file():
            shutil.copy2(path, keep / (path.name + _CALL_1_COPY_SUFFIX))


def _call_cost(result: EvalResult) -> dict[str, object]:
    return {
        "duration_ms": result.duration_ms,
        "success": result.success,
        "error": result.error,
        "retry_count": result.retry_count,
        "generation_prompt_sha256": result.generation_prompt_sha256,
        "generated_output_sha256": result.generated_output_sha256,
        "trace_sha256": result.trace_sha256,
        "context_manifest_sha256": result.context_manifest_sha256,
        **{name: getattr(result, name) for name in (*_TOKEN_FIELDS, *_COST_FIELDS)},
    }
