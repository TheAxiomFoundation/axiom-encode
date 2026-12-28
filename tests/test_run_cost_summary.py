"""Tests for the per-run cost summary (axiom-encode#1495).

Includes the parity pin: the standalone script's pricing math must equal
``axiom_encode.harness.pricing.estimate_usage_cost_breakdown``, and every
model the harness dispatches by default must have rates on file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from axiom_encode.constants import (
    DEFAULT_MODEL,
    DEFAULT_OPENAI_ESCALATION_MODEL,
    DEFAULT_OPENAI_MODEL,
)
from axiom_encode.harness import evals
from axiom_encode.harness.encoding_db import TokenUsage
from axiom_encode.harness.pricing import (
    estimate_usage_cost_breakdown,
    estimate_usage_cost_usd,
    get_model_pricing,
    get_pricing_rates,
)
from scripts.summarize_run_cost import (
    DEFAULT_PRICING_PATH,
    Attempt,
    attempt_cost_usd,
    collect_attempts,
    load_rates,
    main,
    parse_trace,
    rates_for_model,
    render_markdown,
)


def _write_trace(
    root: Path,
    runner: str,
    slug: str,
    *,
    model: str,
    input_tokens: int,
    cached_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> Path:
    trace_dir = root / "lane" / "traces" / runner
    trace_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "json_result": {
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
                "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            }
        },
    }
    path = trace_dir / f"{slug}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestDefaultModelsArePriced:
    """Model bumps in constants.py must ship pricing rates alongside."""

    @pytest.mark.parametrize(
        "model",
        [DEFAULT_OPENAI_MODEL, DEFAULT_OPENAI_ESCALATION_MODEL, DEFAULT_MODEL],
    )
    def test_harness_pricing_covers_default_model(self, model: str) -> None:
        assert get_model_pricing(model) is not None, (
            f"{model} has no rates in pricing_rates.toml; cost telemetry "
            "would silently report it as unpriced"
        )

    @pytest.mark.parametrize(
        "model",
        [DEFAULT_OPENAI_MODEL, DEFAULT_OPENAI_ESCALATION_MODEL, DEFAULT_MODEL],
    )
    def test_script_rates_cover_default_model(self, model: str) -> None:
        models, _ = load_rates(DEFAULT_PRICING_PATH)
        assert rates_for_model(models, model) is not None


class TestPricingParity:
    """Standalone math must match the harness breakdown exactly."""

    @pytest.mark.parametrize(
        ("model", "usage"),
        [
            (
                "gpt-5.6-terra",
                TokenUsage(input_tokens=60_793, output_tokens=1_431),
            ),
            (
                "gpt-5.6-sol",
                TokenUsage(
                    input_tokens=78_035,
                    output_tokens=6_126,
                    cache_read_tokens=12_000,
                ),
            ),
            (
                "claude-opus-4-6",
                TokenUsage(
                    input_tokens=50_000,
                    output_tokens=2_000,
                    cache_read_tokens=30_000,
                    cache_creation_tokens=10_000,
                ),
            ),
        ],
    )
    def test_total_matches_harness(self, model: str, usage: TokenUsage) -> None:
        attempt = Attempt(
            trace_path="t.json",
            model=model,
            input_tokens=usage.input_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=0,
        )
        models, _ = load_rates(DEFAULT_PRICING_PATH)
        script_total = attempt_cost_usd(attempt, rates_for_model(models, model))
        harness = estimate_usage_cost_breakdown(model, usage)
        assert harness is not None
        assert script_total == pytest.approx(harness.total_cost_usd, abs=1e-12)

    def test_observed_1491_attempts_price_as_expected(self) -> None:
        """Regression pin against the #1491 measured attempt (zero cache)."""
        models, _ = load_rates(DEFAULT_PRICING_PATH)
        terra = Attempt(
            trace_path="t.json",
            model="gpt-5.6-terra",
            input_tokens=60_793,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            output_tokens=1_431,
            reasoning_tokens=0,
        )
        sol = Attempt(
            trace_path="s.json",
            model="gpt-5.6-sol",
            input_tokens=78_035,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            output_tokens=6_126,
            reasoning_tokens=0,
        )
        terra_rates = rates_for_model(models, terra.model)
        sol_rates = rates_for_model(models, sol.model)
        terra_cost = attempt_cost_usd(terra, terra_rates)
        sol_cost = attempt_cost_usd(sol, sol_rates)
        # The pin is the formula, not the rate: uncached input and output only,
        # priced at whatever the current table says. Rates move; this must not.
        assert terra_cost == pytest.approx(
            (
                60_793 * terra_rates.input_per_million
                + 1_431 * terra_rates.output_per_million
            )
            / 1e6
        )
        assert sol_cost == pytest.approx(
            (
                78_035 * sol_rates.input_per_million
                + 6_126 * sol_rates.output_per_million
            )
            / 1e6
        )


@pytest.mark.parametrize("source_eval", [False, True])
def test_prices_every_try_by_one_runner(tmp_path, monkeypatch, source_eval):
    from axiom_encode.harness import evals
    from tests.test_evals import (
        _canonical_rulespec_content_root,
        _write_test_source_unit,
    )

    release, unit = _write_test_source_unit(tmp_path, "Synthetic source.")
    options = dict(
        runner_specs=[f"openai:{DEFAULT_OPENAI_MODEL}"],
        output_root=tmp_path / "out",
        policy_path=_canonical_rulespec_content_root(tmp_path, "us"),
        runtime_axiom_rules_path=tmp_path / "engine",
        mode="cold",
    )
    counts = iter([100, 200])

    def generate(**kwargs):
        trace = {"model": DEFAULT_OPENAI_MODEL, "usage": {"input_tokens": next(counts)}}
        response = evals.EvalPromptResponse(text="", duration_ms=1, trace=trace)
        return response, False, 0, frozenset()

    monkeypatch.setattr(evals, "_run_prompt_eval_with_empty_artifact_retry", generate)
    paths = []
    for _ in range(2):
        if source_eval:
            [result] = evals.run_source_eval(
                source_unit=unit, local_corpus_release=release, **options
            )
        else:
            [result] = evals.run_model_eval(
                citations=[unit.requested], corpus_release=release, **options
            )
        paths.append(Path(result.trace_file))

    attempts = collect_attempts([tmp_path])
    assert [parse_trace(path).input_tokens for path in paths] == [100, 200]
    assert len(attempts) == 2
    models, meta = load_rates(DEFAULT_PRICING_PATH)
    _, total = render_markdown(attempts, models, meta)
    rate = rates_for_model(models, DEFAULT_OPENAI_MODEL)
    assert total == pytest.approx(300 * rate.input_per_million / 1e6)


class TestTraceParsing:
    def test_parse_openai_responses_trace(self, tmp_path: Path) -> None:
        path = _write_trace(
            tmp_path,
            "openai",
            "us-ky-141-020",
            model="gpt-5.6-terra",
            input_tokens=60_793,
            cached_tokens=100,
            output_tokens=1_431,
            reasoning_tokens=900,
        )
        attempt = parse_trace(path)
        assert attempt is not None
        assert attempt.model == "gpt-5.6-terra"
        assert attempt.input_tokens == 60_793
        assert attempt.cache_read_tokens == 100
        assert attempt.output_tokens == 1_431
        assert attempt.reasoning_tokens == 900

    def test_parse_error_trace_without_usage(self, tmp_path: Path) -> None:
        trace_dir = tmp_path / "lane" / "traces" / "openai"
        trace_dir.mkdir(parents=True)
        path = trace_dir / "boom.json"
        path.write_text(
            json.dumps(
                {
                    "model": "gpt-5.6-terra",
                    "json_result": {"error": {"message": "quota"}},
                }
            ),
            encoding="utf-8",
        )
        attempt = parse_trace(path)
        assert attempt is not None
        assert attempt.error == "quota"
        assert not attempt.has_usage

    def test_parse_cache_write_tokens_spelling(self, tmp_path: Path) -> None:
        """PR #1492's explicit-cache traces record writes as cache_write_tokens."""
        trace_dir = tmp_path / "lane" / "traces" / "openai"
        trace_dir.mkdir(parents=True)
        path = trace_dir / "cw.json"
        path.write_text(
            json.dumps(
                {
                    "model": "gpt-5.6-terra",
                    "json_result": {
                        "usage": {
                            "input_tokens": 1000,
                            "output_tokens": 10,
                            "cache_write_tokens": 900,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        attempt = parse_trace(path)
        assert attempt is not None
        assert attempt.cache_creation_tokens == 900

    def test_variant_boundary_matching(self) -> None:
        models, _ = load_rates(DEFAULT_PRICING_PATH)
        assert rates_for_model(models, "gpt-5.6-sol") is not None
        assert rates_for_model(models, "gpt-5.6-sol-fast") is not None
        assert rates_for_model(models, "gpt-5.6-solstice") is None
        # The unsuffixed API alias folds onto Sol, mirroring PR #1492.
        assert rates_for_model(models, "gpt-5.6") == rates_for_model(
            models, "gpt-5.6-sol"
        )

    def test_parse_rejects_malformed_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        assert parse_trace(path) is None

    def test_collect_walks_trace_layout(self, tmp_path: Path) -> None:
        _write_trace(tmp_path, "openai", "a", model="gpt-5.6-terra", input_tokens=10)
        _write_trace(tmp_path, "openai", "b", model="gpt-5.6-sol", input_tokens=20)
        attempts = collect_attempts([tmp_path])
        assert [attempt.model for attempt in attempts] == [
            "gpt-5.6-terra",
            "gpt-5.6-sol",
        ]

    def test_collect_missing_root(self, tmp_path: Path) -> None:
        assert collect_attempts([tmp_path / "absent"]) == []


class TestRendering:
    def test_render_totals_and_footer(self, tmp_path: Path) -> None:
        _write_trace(
            tmp_path,
            "openai",
            "a",
            model="gpt-5.6-terra",
            input_tokens=100_000,
            output_tokens=0,
        )
        models, meta = load_rates(DEFAULT_PRICING_PATH)
        markdown, total = render_markdown(collect_attempts([tmp_path]), models, meta)
        assert total == pytest.approx(0.2)
        assert "Priced total: $0.2000" in markdown
        assert f"Rates v{meta['version']}" in markdown

    def test_render_flags_unpriced_model(self, tmp_path: Path) -> None:
        _write_trace(
            tmp_path,
            "openai",
            "a",
            model="model-without-rates",
            input_tokens=5,
        )
        models, meta = load_rates(DEFAULT_PRICING_PATH)
        markdown, total = render_markdown(collect_attempts([tmp_path]), models, meta)
        assert total == 0.0
        assert "Unpriced model(s): model-without-rates" in markdown

    @pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.1-sol-fast"])
    def test_unverified_proxy_remains_unpriced(
        self, tmp_path: Path, model: str
    ) -> None:
        _write_trace(
            tmp_path,
            "openai",
            "unverified",
            model=model,
            input_tokens=1000,
            output_tokens=100,
        )
        pricing = get_model_pricing(model)
        assert pricing is not None
        assert pricing.source_url.startswith("UNVERIFIED:")
        models, meta = load_rates(DEFAULT_PRICING_PATH)
        assert rates_for_model(models, model) is None
        attempts = collect_attempts([tmp_path])
        assert attempt_cost_usd(attempts[0], rates_for_model(models, model)) is None
        assert (
            estimate_usage_cost_breakdown(
                model, TokenUsage(input_tokens=1000, output_tokens=100)
            )
            is None
        )
        markdown, total = render_markdown(attempts, models, meta)
        assert "| unpriced |" in markdown
        assert f"Unpriced model(s): {model}" in markdown
        assert total == 0.0

    def test_render_no_traces(self) -> None:
        models, meta = load_rates(DEFAULT_PRICING_PATH)
        markdown, total = render_markdown([], models, meta)
        assert "No model traces found" in markdown
        assert total == 0.0


_MODEL = "gpt-5.6-sol"
_MISSING = "Rows without readable usage: {}. Their cost, if any, isn't in the total."


def _response(count):
    tokens = TokenUsage(input_tokens=count)
    return evals.EvalPromptResponse(
        text="",
        duration_ms=1,
        tokens=tokens,
        estimated_cost_usd=estimate_usage_cost_usd(_MODEL, tokens),
        trace={
            "provider": "openai",
            "backend": "responses",
            "model": _MODEL,
            "json_result": {"usage": {"input_tokens": count}},
        },
    )


def _joined():
    return evals._combine_retry_response(_response(100), _response(200), "retry")


def _summary(root):
    return render_markdown(collect_attempts([root]), *load_rates(DEFAULT_PRICING_PATH))


@pytest.mark.parametrize("case_timeout", [False, True])
def test_prices_both_calls(tmp_path, monkeypatch, case_timeout):
    joined = _joined()
    if case_timeout:
        monkeypatch.setattr(evals, "_remaining_eval_case_budget_seconds", lambda: 0)
        with evals._active_eval_case_budget(1):
            assert evals._discard_artifacts_after_case_budget(
                joined,
                output_file=tmp_path / "answer.yaml",
                artifact_root=None,
                workspace_root=tmp_path / "workspace",
                materialized_paths=set(),
            )
        assert joined.trace["timeout_stage"] == "case_budget"
    path = evals._write_eval_trace(tmp_path, "runner", "joined", joined.trace)
    rows = collect_attempts([tmp_path])
    assert [r.trace_path for r in rows] == [str(path)] * 2
    assert [r.call_number for r in rows] == [1, 2]
    assert [r.input_tokens for r in rows] == [100, 200]
    text, total = _summary(tmp_path)
    assert "| joined.json (call 1) | gpt-5.6-sol | 100 | 0 | 0 | 0 | 0.0004 |" in text
    assert "| joined.json (call 2) | gpt-5.6-sol | 200 | 0 | 0 | 0 | 0.0008 |" in text
    assert total == pytest.approx(_response(300).estimated_cost_usd)
    assert total == pytest.approx(joined.estimated_cost_usd)


def test_nested_calls(tmp_path):
    joined = evals._combine_retry_response(_joined(), _response(400), "again")
    evals._write_eval_trace(tmp_path, "runner", "nested", joined.trace)
    rows = collect_attempts([tmp_path])
    assert [(r.call_number, r.input_tokens) for r in rows] == [
        (1, 100),
        (2, 200),
        (3, 400),
    ]
    assert _summary(tmp_path)[1] == pytest.approx(_response(700).estimated_cost_usd)


_TIMEOUT = {"model": _MODEL, "timed_out": True}


def test_timeout_then_usage(tmp_path):
    first = evals.EvalPromptResponse(
        text="", duration_ms=1, timed_out=True, trace=_TIMEOUT
    )
    joined = evals._combine_retry_response(first, _response(200), "retry")
    evals._write_eval_trace(tmp_path, "runner", "retry", joined.trace)
    text, total = _summary(tmp_path)
    assert (
        "| retry.json (call 1) | gpt-5.6-sol | 0 | 0 | 0 | 0 | no usage read |" in text
    )
    assert total == pytest.approx(_response(200).estimated_cost_usd)
    assert _MISSING.format(1) in text


@pytest.mark.parametrize(
    ("trace", "suffix"),
    [
        (_TIMEOUT, ""),
        (
            {"model": _MODEL, "json_result": {"error": {"message": "failed"}}},
            " (error)",
        ),
        ({"model": _MODEL, "events": [{"usage": {"input_tokens": 10}}]}, ""),
        ({"model": "unknown"}, ""),
    ],
)
def test_missing_usage(tmp_path, trace, suffix):
    evals._write_eval_trace(tmp_path, "runner", "missing", trace)
    text, total = _summary(tmp_path)
    row = next(line for line in text.splitlines() if line.startswith("| missing.json"))
    assert row.startswith(f"| missing.json{suffix} |")
    assert row.endswith("| no usage read |")
    assert "0.0000" not in row
    assert total == 0
    assert "**Priced total: $0.0000**\n" + _MISSING.format(1) in text
    assert "Unpriced model" not in text


def test_mixed_usage(tmp_path):
    retained = {"schema": "axiom-encode/retained-candidate-preflight/v1"}
    unknown = {"model": "unknown", "usage": {"input_tokens": 100}}
    for name, trace in [
        ("priced", _response(100).trace),
        ("unknown", unknown),
        ("timeout", _TIMEOUT),
        ("retained", retained),
    ]:
        evals._write_eval_trace(tmp_path, "runner", name, trace)
    text, total = _summary(tmp_path)
    assert total == pytest.approx(_response(100).estimated_cost_usd)
    assert "| retained.json | ? | 0 | 0 | 0 | 0 | unpriced |" in text
    assert "| unknown.json | unknown | 100 | 0 | 0 | 0 | unpriced |" in text
    assert "Unpriced model(s): unknown —" in text
    assert _MISSING.format(1) in text


def test_usage_without_model(tmp_path):
    evals._write_eval_trace(
        tmp_path, "runner", "unknown", {"usage": {"input_tokens": 2}}
    )
    text, total = _summary(tmp_path)
    assert total == 0
    assert "Unpriced model(s): ? —" in text
    assert "Rows without" not in text


@pytest.mark.parametrize("entries", [[], 3])
def test_single_call_rounds_to_zero(tmp_path, entries):
    trace = {
        "model": _MODEL,
        "attempts": entries,
        "json_result": {"status": "incomplete", "usage": {"input_tokens": 1}},
    }
    evals._write_eval_trace(tmp_path, "runner", "one", trace)
    text, total = _summary(tmp_path)
    assert "| one.json | gpt-5.6-sol | 1 | 0 | 0 | 0 | 0.0000 |" in text
    assert total == pytest.approx(_response(1).estimated_cost_usd)
    assert "Rows without" not in text


def test_malformed_entries(tmp_path):
    entries = ["word", None, {}, {"trace": []}, {"trace": _response(100).trace}]
    trace = {**_response(400).trace, "attempts": entries}
    evals._write_eval_trace(tmp_path, "runner", "mixed", trace)
    text, total = _summary(tmp_path)
    assert text.count("| mixed.json") == 5
    assert text.count("| ? | 0 | 0 | 0 | 0 | no usage read |") == 4
    assert "| mixed.json (call 5) | gpt-5.6-sol | 100 |" in text
    assert total == pytest.approx(_response(100).estimated_cost_usd)
    assert _MISSING.format(4) in text


def test_empty_inner_list(tmp_path):
    trace = {**_response(100).trace, "attempts": []}
    evals._write_eval_trace(tmp_path, "runner", "one", {"attempts": [{"trace": trace}]})
    text, total = _summary(tmp_path)
    assert text.count("| one.json") == 1
    assert "| one.json (call 1) | gpt-5.6-sol | 100 |" in text
    assert total == pytest.approx(_response(100).estimated_cost_usd)


def test_summary_outputs(tmp_path, monkeypatch):
    evals._write_eval_trace(tmp_path, "runner", "joined", _joined().trace)
    evals._write_eval_trace(tmp_path, "runner", "timeout", _TIMEOUT)
    output = tmp_path / "output"
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert main(["--traces-root", str(tmp_path)]) == 0
    text = summary.read_text()
    assert output.read_text() == "run_cost_usd=0.0012\n"
    assert "**Priced total: $0.0012**\n" + _MISSING.format(1) in text


@pytest.mark.parametrize(
    ("provider", "model", "usage", "tokens", "expected"),
    [
        (
            "anthropic",
            "claude-opus-5-6",
            {"input_tokens": 100_000, "cache_read_input_tokens": 900_000},
            TokenUsage(input_tokens=1_000_000, cache_read_tokens=900_000),
            0.5800,
        ),
        (
            "anthropic",
            "claude-opus-5-6",
            {
                "input_tokens": 10_000,
                "cache_creation_input_tokens": 50_000,
                "output_tokens": 1_000,
            },
            TokenUsage(
                input_tokens=60_000, cache_creation_tokens=50_000, output_tokens=1_000
            ),
            0.3100,
        ),
        (
            "openai",
            "gpt-6-sol",
            {
                "input_tokens": 100_000,
                "input_tokens_details": {"cached_tokens": 90_000},
            },
            TokenUsage(input_tokens=100_000, cache_read_tokens=90_000),
            0.0380,
        ),
        (
            "openai",
            "gpt-6-sol",
            {"input_tokens": 272_000},
            TokenUsage(input_tokens=272_000),
            0.5440,
        ),
        (
            "openai",
            "gpt-6-sol",
            {"input_tokens": 300_000},
            TokenUsage(input_tokens=300_000),
            None,
        ),
    ],
    ids=["claude-read", "claude-write", "openai-read", "at-limit", "over-limit"],
)
def test_trace_cost(tmp_path, provider, model, usage, tokens, expected):
    trace = {"provider": provider, "model": model, "json_result": {"usage": usage}}
    evals._write_eval_trace(tmp_path, "runner", "call", trace)
    [attempt] = collect_attempts([tmp_path])
    assert attempt.input_tokens == tokens.input_tokens
    models, meta = load_rates(DEFAULT_PRICING_PATH)
    cost = attempt_cost_usd(attempt, rates_for_model(models, model))
    harness = estimate_usage_cost_usd(model, tokens)
    text, total = render_markdown([attempt], models, meta)
    if expected is None:
        assert cost is harness is None
        assert "| over priced range |" in text
        assert total == 0
    else:
        assert cost == pytest.approx(harness)
        assert total == pytest.approx(expected)
        assert f"| {expected:.4f} |" in text
        assert "over priced range" not in text
    assert "Unpriced model(s)" not in text


def test_provider_per_call(tmp_path):
    usage = {"input_tokens": 100, "cache_read_input_tokens": 20}
    claude = {"provider": "anthropic", "model": "claude-opus-5-6"}
    calls = [
        {**claude, "usage": usage},
        {"provider": "openai", "model": "gpt-6-sol", "usage": usage},
        {**claude, "usage": {"input_tokens": 100}},
        {"model": "claude-opus-5-6", "usage": usage},
    ]
    trace = {**claude, "attempts": [{"trace": call} for call in calls]}
    evals._write_eval_trace(tmp_path, "runner", "mixed", trace)
    attempts = collect_attempts([tmp_path])
    assert [a.input_tokens for a in attempts] == [120, 100, 100, 100]
    assert [a.cache_read_tokens for a in attempts] == [20, 20, 0, 20]


def test_total_excludes_long_call(tmp_path):
    for count in (100_000, 300_000):
        _write_trace(
            tmp_path, "openai", str(count), model="gpt-6-sol", input_tokens=count
        )
    text, total = _summary(tmp_path)
    assert total == pytest.approx(0.2)
    assert (
        "**Priced total: $0.2000**\n"
        "Calls over priced range: 1. Their cost isn't in the total."
    ) in text
    assert "Unpriced model(s)" not in text


@pytest.mark.parametrize(
    ("model", "limit"),
    [
        (model, rates.max_input_tokens)
        for model, rates in get_pricing_rates().models.items()
        if rates.max_input_tokens is not None
    ],
)
@pytest.mark.parametrize("extra", [0, 1])
def test_model_input_limit(tmp_path, model, limit, extra):
    count = limit + extra
    _write_trace(tmp_path, "openai", "call", model=model, input_tokens=count)
    [attempt] = collect_attempts([tmp_path])
    models, meta = load_rates(DEFAULT_PRICING_PATH)
    cost = attempt_cost_usd(attempt, rates_for_model(models, model))
    harness = estimate_usage_cost_usd(model, TokenUsage(input_tokens=count))
    if harness is None:
        assert cost is None
    else:
        assert cost == pytest.approx(harness)
    if get_model_pricing(model).source_url.startswith("UNVERIFIED:"):
        text, _ = render_markdown([attempt], models, meta)
        assert f"Unpriced model(s): {model}" in text
        assert "over priced range" not in text
