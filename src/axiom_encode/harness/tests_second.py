"""Experiment only: a two-call encode in which the tests are written second.

Call 1 is today's encode call: it writes the module and its tests. Call 2
gets the module of call 1 as a fixed, hash-bound input and writes the
companion test file again, from the rules of the module and the test
obligation checklist of the prompt. The tests of call 1 are dropped.

The harness already holds the second call: `run_model_eval` with a
`ValidationRetryCandidate` and `repair_candidate_tests_only=True` keeps the
module read-only and accepts only a test file. This module calls
`run_model_eval` two times and adds nothing else. No production path uses
it. The run wrapper of a benchmark arm puts `wrap` around the
`run_model_eval` that its encode entry point calls.

One attempt, two calls. Call 2 never sees a validator finding: it gets the
module, an empty test list and no feedback, so the pair is one generation
attempt and not a repair loop. A call that already is a retry or a repair
(it carries a candidate, feedback, or a repair flag) is passed through
unchanged; this arm does not combine with retries.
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
_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
    "reasoning_output_tokens",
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
            self.records.extend(
                TestsSecondRecord(r.citation, r.runner, reason, (_call_cost(r),))
                for r in first
            )
            return first
        (result,) = first
        module_file = Path(result.output_file)
        if not result.output_file or not module_file.is_file():
            self.records.append(
                TestsSecondRecord(
                    result.citation,
                    result.runner,
                    "call 1 wrote no module",
                    (_call_cost(result),),
                )
            )
            return first
        module_text = module_file.read_text(encoding="utf-8")
        _keep_call_1_files(module_file)
        second = run_model_eval(
            *args,
            **{
                **kwargs,
                "validation_retry_candidate": ValidationRetryCandidate(
                    rulespec=module_text,
                    tests=_NO_TESTS,
                    context_role="tests_second",
                ),
                "repair_candidate_tests_only": True,
                # Never a finding: call 2 is not a repair.
                "validation_retry_feedback": (),
            },
        )
        if len(second) != 1:
            raise ValueError("the tests-second call returned no single result")
        (final,) = second
        self.records.append(
            TestsSecondRecord(
                result.citation,
                result.runner,
                "ran",
                (_call_cost(result), _call_cost(final)),
            )
        )
        # One result for the final artifact; its cost is the cost of both calls.
        return [
            replace(
                final,
                duration_ms=result.duration_ms + final.duration_ms,
                **{
                    name: getattr(result, name) + getattr(final, name)
                    for name in _TOKEN_FIELDS
                },
            )
        ]


def _pass_through_reason(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """Why this call gets no second call, or ``None`` for a first attempt."""

    if args:
        # The encode entry point calls with keywords only. A positional call
        # could hide a candidate or a flag, so it gets no second call.
        return "the call has positional arguments"
    citations = kwargs.get("citations")
    if kwargs.get("validation_retry_candidate") is not None:
        return "the call carries a candidate"
    if kwargs.get("validation_retry_feedback"):
        return "the call carries validation feedback"
    for flag in ("repair_candidate_tests_only", "accept_valid_retry_candidate"):
        if kwargs.get(flag):
            return f"the call sets {flag}"
    for option in ("producer_review_guidance", "legacy_replacement"):
        if kwargs.get(option) is not None:
            return f"the call sets {option}"
    if kwargs.get("review_findings_paths"):
        return "the call carries review findings"
    if not isinstance(citations, (list, tuple)) or len(citations) != 1:
        return "not one citation and one runner"
    return None


def _keep_call_1_files(module_file: Path) -> None:
    """Copy the module and tests of call 1 beside them, before call 2 writes."""

    keep = module_file.parent / _CALL_1_COPY_DIR
    keep.mkdir(exist_ok=True)
    for path in (module_file, _rulespec_test_path(module_file)):
        if path.is_file():
            shutil.copy2(path, keep / path.name)


def _call_cost(result: EvalResult) -> dict[str, object]:
    return {
        "duration_ms": result.duration_ms,
        "success": result.success,
        "generation_prompt_sha256": result.generation_prompt_sha256,
        **{name: getattr(result, name) for name in _TOKEN_FIELDS},
    }
