"""Formula token and case-environment reuse must not change an analysis.

The tokenizer and string masking are pure functions of their text, so a bounded
cache returns what a fresh call would. The memo reuses a case's dependency
environment only inside one analysis, only for the same input objects, and only
when their contents, Decimal settings and observed native float behavior match.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import contextvars
import copy
import ctypes
import decimal
import functools
import sys
import warnings
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as v

_FORMULA_ALPHABET = st.sampled_from(
    list("abxy_019 .:,=+-*/<>()[]#\"'\\\n\t") + ["if ", "else", "match ", '"""']
)
_FORMULA_TEXTS = st.lists(_FORMULA_ALPHABET, max_size=40).map("".join)


@pytest.fixture(autouse=True)
def stable_exception_mask_reader(monkeypatch, request):
    """Ordinary memo tests can run even without a verified native fenv layout."""

    original = sc._floating_point_exception_mask_reader
    if "hardware_rounding" not in request.fixturenames:
        monkeypatch.setattr(
            sc, "_floating_point_exception_mask_reader", lambda: lambda: True
        )
    return original


@pytest.fixture(autouse=True)
def empty_formula_caches():
    sc._cached_rulespec_formula_tokens.cache_clear()
    sc._cached_mask_formula_strings_and_comments.cache_clear()
    yield
    sc._cached_rulespec_formula_tokens.cache_clear()
    sc._cached_mask_formula_strings_and_comments.cache_clear()


@settings(max_examples=300, deadline=None)
@given(_FORMULA_TEXTS)
def test_cached_tokens_and_masks_match_a_fresh_scan(text):
    fresh_tokens = sc._tokenize_rulespec_formula(text)
    fresh_mask = sc._blank_formula_strings_and_comments(text)

    assert sc._rulespec_formula_tokens(text) == fresh_tokens
    assert sc._rulespec_formula_tokens(text) == fresh_tokens
    assert sc._mask_formula_strings_and_comments(text) == fresh_mask
    assert sc._mask_formula_strings_and_comments(text) == fresh_mask
    assert len(fresh_mask) == len(text)


def test_token_and_mask_caches_are_reused_bounded_and_skip_large_texts():
    tokens = sc._cached_rulespec_formula_tokens
    masks = sc._cached_mask_formula_strings_and_comments
    formula = 'if label == "a # b": income else: 0  # note'

    first = sc._rulespec_formula_tokens(formula)
    assert sc._rulespec_formula_tokens(formula) is first
    assert tokens.cache_info().hits == 1
    assert first[0] == ("IF", "if", 0, 2)
    assert first[-1] == ("EOF", "", len(formula), len(formula))
    masked = sc._mask_formula_strings_and_comments(formula)
    assert sc._mask_formula_strings_and_comments(formula) is masked
    assert masks.cache_info().hits == 1
    assert "#" not in masked and "a" not in masked[12:19]

    assert sc._rulespec_formula_tokens('"open') is None
    assert sc._rulespec_formula_tokens('"open') is None

    for number in range(1_025):
        sc._rulespec_formula_tokens(f"input_{number}")
        sc._mask_formula_strings_and_comments(f"input_{number}")
    assert tokens.cache_info().currsize == 1_024
    assert masks.cache_info().currsize == 1_024

    tokens.cache_clear()
    masks.cache_clear()
    largest = "x" * sc._FORMULA_TEXT_CACHE_CHARACTERS
    sc._rulespec_formula_tokens(largest)
    sc._mask_formula_strings_and_comments(largest)
    assert tokens.cache_info().currsize == 1
    assert masks.cache_info().currsize == 1
    tokens.cache_clear()
    masks.cache_clear()
    large = "income + " * 500 + "1"
    assert len(large) > sc._FORMULA_TEXT_CACHE_CHARACTERS
    assert sc._rulespec_formula_tokens(large) == sc._tokenize_rulespec_formula(large)
    assert sc._mask_formula_strings_and_comments(large) == large
    assert tokens.cache_info().currsize == 0
    assert masks.cache_info().currsize == 0


@settings(max_examples=15, deadline=None)
@example(count=256)
@example(count=257)
@example(count=4096)
@given(count=st.integers(240, 400))
def test_token_budget_includes_eof_and_skips_dense_formulas(count):
    cache = sc._cached_rulespec_formula_tokens
    cache.cache_clear()
    text = ("1+" * ((count - 1) // 2) + ("1" if count % 2 == 0 else "")).ljust(4096)
    tokens = sc._rulespec_formula_tokens(text)
    assert tokens == sc._tokenize_rulespec_formula(text)
    assert len(tokens) == count
    assert cache.cache_info().currsize == int(count <= 256)


def _rule(name, formula, dtype="Decimal"):
    return {
        "name": name,
        "kind": "derived",
        "dtype": dtype,
        "versions": [{"formula": formula}],
    }


def _rules():
    return {
        "helper": _rule("helper", "if applies: amount * 2 else: 0"),
        "result": _rule("result", "if applies: helper else: baseline"),
    }


def _case(applies=True, amount=50):
    return {
        "name": "case",
        "period": "2025",
        "input": {"applies": applies, "amount": amount, "baseline": 200},
        "output": {"helper": amount * 2 if applies else 0, "result": 100},
    }


def _count_evaluations(monkeypatch):
    calls = []
    original = sc._evaluate_case_dependency_environment

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(sc, "_evaluate_case_dependency_environment", counted)
    return calls


def _environment(rules, case, environment, **kwargs):
    return sc._case_dependency_environment(
        rules,
        case,
        formula_environment=environment,
        require_asserted_value=kwargs.pop("require_asserted_value", False),
        **kwargs,
    )


def test_memo_reuses_a_fresh_copy_only_inside_one_analysis_scope(monkeypatch):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}

    _environment(rules, case, environment)
    _environment(rules, case, environment)
    assert len(calls) == 2  # no memo outside an analysis

    with sc._case_dependency_environment_memo_scope():
        first = _environment(rules, case, environment)
        first["helper"] = "changed by a caller"
        second = _environment(rules, case, environment)
        assert len(calls) == 3
        assert second == {"helper": 100, "result": 100}
        assert second is not first
        second["result"] = "changed by a caller"
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
        assert len(calls) == 3
        _environment(rules, case, environment, allowed_names={"helper"})
        _environment(rules, case, environment, require_asserted_value=True)
        _environment(rules, case, environment, allow_bound_row_assertions=True)
        assert len(calls) == 6
        _environment(rules, copy.deepcopy(case), environment)
        assert len(calls) == 7  # an equal but different case object is not reused
        with sc._case_dependency_environment_memo_scope():
            _environment(rules, case, environment)
            assert len(calls) == 8  # a nested analysis starts its own memo
        _environment(rules, case, environment)
        assert len(calls) == 8

    _environment(rules, case, environment)
    assert len(calls) == 9


@pytest.mark.parametrize("exceptional", (False, True))
@pytest.mark.parametrize("consumer", ("copy", "thread", "task"))
@settings(deadline=None)
@given(repeats=st.integers(2, 4))
def test_copied_context_cannot_reuse_or_refill_a_closed_memo(
    exceptional, consumer, repeats
):
    rules, case, environment = _rules(), _case(), {}

    def read():
        for _ in range(repeats):
            assert _environment(rules, case, environment) == {
                "helper": 100,
                "result": 100,
            }

    async def deferred():
        await asyncio.sleep(0)
        read()

    async def exercise():
        with pytest.MonkeyPatch.context() as patch:
            calls = _count_evaluations(patch)
            with pytest.raises(ValueError) if exceptional else contextlib.nullcontext():
                with sc._case_dependency_environment_memo_scope():
                    read()
                    assert len(calls) == 1
                    saved = contextvars.copy_context()
                    if consumer == "task":
                        task = asyncio.create_task(deferred())
                    if exceptional:
                        raise ValueError("analysis failed")
            assert sc._CASE_DEPENDENCY_ENVIRONMENT_MEMO.get() is None
            if consumer == "task":
                await task
            elif consumer == "thread":
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(saved.run, read).result()
            else:
                saved.run(read)
            assert len(calls) == 1 + repeats
            assert not saved.get(sc._CASE_DEPENDENCY_ENVIRONMENT_MEMO).entries

    asyncio.run(exercise())


def test_evaluation_finishing_after_scope_exit_cannot_repopulate_the_memo(monkeypatch):
    evaluate = sc._evaluate_case_dependency_environment
    with contextlib.ExitStack() as stack:
        stack.enter_context(sc._case_dependency_environment_memo_scope())
        saved = contextvars.copy_context()

        def finish_after_exit(*args, **kwargs):
            stack.close()
            return evaluate(*args, **kwargs)

        monkeypatch.setattr(
            sc, "_evaluate_case_dependency_environment", finish_after_exit
        )
        assert _environment(_rules(), _case(), {}) == {"helper": 100, "result": 100}
        memo = saved.get(sc._CASE_DEPENDENCY_ENVIRONMENT_MEMO)
        assert not getattr(memo, "entries", memo)


def _typed(environment):
    return [(name, type(value), value) for name, value in environment.items()]


@settings(deadline=None)
@example(actions=["ignore", "error"])
@given(actions=st.lists(st.sampled_from(("ignore", "error", "always")), max_size=5))
def test_imported_dependency_is_independent_of_warning_filters(actions):
    rule = _rule("out", r"remote == '\q'", "Boolean")
    rule["proof"] = {
        "atoms": [{"import": {"hash": "sha256:library", "output": "remote"}}]
    }
    rules, case, environment = {"out": rule}, {"input": {}, "output": {"out": True}}, {}
    with (
        sc._case_dependency_environment_memo_scope(),
        warnings.catch_warnings(record=True),
    ):
        for action in actions:
            warnings.simplefilter(action, SyntaxWarning)
            memoized = _environment(
                rules, case, environment, require_asserted_value=True
            )
            fresh = sc._evaluate_case_dependency_environment(
                rules,
                case,
                formula_environment=environment,
                require_asserted_value=True,
            )
            assert memoized == fresh == {"out": True}


def test_memo_never_shares_a_value_a_caller_can_change(monkeypatch):
    calls = _count_evaluations(monkeypatch)
    rules = {"out": _rule("out", "items")}
    case = {"name": "case", "input": {"items": [1, 2]}, "output": {}}
    environment = {}
    with sc._case_dependency_environment_memo_scope():
        first = _environment(rules, case, environment)
        assert first == {"out": [1, 2]}
        first["out"].append(99)
        second = _environment(rules, case, environment)
    assert len(calls) == 2
    assert second == {"out": [1, 2]}
    assert second["out"] is not first["out"]


@pytest.mark.parametrize(
    "mutation,formula,before,after",
    [
        ("string", 'x == "abc"', {"out": True}, {}),
        ("integer", "x + 1", {"out": 2}, {"out": 3}),
        ("mapping", "x", {"out": 1}, {}),
        ("cycle", "x[0][0][1]", {"out": 11}, {"out": 22}),
        ("nan", "tab[idx]", {"out": 42}, {}),
    ],
)
def test_matching_repr_does_not_justify_reuse(mutation, formula, before, after):
    class Label(str):
        pass

    class Number(int):
        def __repr__(self):
            return "1"

    rules, environment = {"out": _rule("out", formula)}, {}
    outer, inner = [None, 11], [None, 22]
    outer[0] = inner
    inner[0] = outer
    index = float("nan")
    inputs = {
        "string": {"x": "abc"},
        "integer": {"x": 1},
        "mapping": {"x": 1},
        "cycle": {"x": outer},
        "nan": {"tab": {index: 42}, "idx": index},
    }[mutation]
    case = {"input": inputs, "output": {}}
    original = repr(case)
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == before
        if mutation == "string":
            inputs["x"] = Label("abc")
        elif mutation == "integer":
            inputs["x"] = Number(2)
        elif mutation == "mapping":
            case["input"] = UserDict(inputs)
        elif mutation == "cycle":
            inner[0] = inner
        else:
            inputs["idx"] = float("nan")
        assert repr(case) == original
        direct = sc._evaluate_case_dependency_environment(
            rules, case, formula_environment=environment, require_asserted_value=False
        )
        assert direct == after
        assert _environment(rules, case, environment) == direct


@settings(deadline=None)
@given(value=st.one_of(st.integers(), st.text(), st.just(float("inf"))))
def test_memo_declines_unsupported_values_even_inside_tuples(value):
    class Label(str):
        pass

    class Number(int):
        pass

    if isinstance(value, str):
        value = Label(value)
    elif isinstance(value, int):
        value = Number(value)
    case = {"input": {}, "output": {"ignored": (value,)}}
    assert sc._case_dependency_environment_inputs_digest(_rules(), case, {}) is None


@pytest.mark.parametrize("shape", ("shared", "deep", "large"))
@settings(max_examples=4, deadline=None)
@example(extra=0)
@given(extra=st.integers(0, 2))
def test_fingerprint_budget_skips_large_inputs_without_truncation(shape, extra):
    value = []
    if shape == "shared":
        for _ in range(16 + extra):
            value = [value, value]
    elif shape == "deep":
        for _ in range(64 + extra):
            value = [value]
    else:
        value = "a" * (256 * 1024 + extra)
    case = {"input": {}, "output": {"ignored": value}}
    rules, environment = {"out": _rule("out", "1")}, {}
    with (
        pytest.MonkeyPatch.context() as patch,
        sc._case_dependency_environment_memo_scope(),
    ):
        calls = _count_evaluations(patch)
        for _ in range(2):
            assert _environment(rules, case, environment) == {"out": 1}
        assert len(calls) == 2


def test_temporal_constants_are_resolved_before_reusing_the_environment(monkeypatch):
    rules = {"out": _rule("out", "rate + 1")}
    case = {"period": "2025", "input": {}, "output": {}}
    environment = {}
    calls = _count_evaluations(monkeypatch)
    with sc._case_dependency_environment_memo_scope():
        for rate in (2, 3):
            environment["rate"] = sc._TemporalFormulaValue((("2025-01-01", "", rate),))
            assert (
                sc._case_dependency_environment_inputs_digest(rules, case, environment)
                is None
            )
            for _ in range(2):
                assert _environment(rules, case, environment) == {"out": rate + 1}
        assert len(calls) == 2

        class Rate(int):
            def __repr__(self):
                return "3"

        environment["rate"] = sc._TemporalFormulaValue((("2025-01-01", "", Rate(7)),))
        for _ in range(2):
            assert _environment(rules, case, environment) == {"out": 8}
        assert len(calls) == 4


def test_period_start_matches_the_date_resolved_before_temporal_selection():
    rules = {"out": _rule("out", "period_start")}
    case = {"period": "2025-01", "input": {}, "output": {}}

    class Versions(tuple):
        def __len__(self):
            case["period"] = "2025-02"
            return super().__len__()

    versions = Versions((("2025-01-01", "", 2),))
    environment = {"rate": sc._TemporalFormulaValue(versions)}
    with sc._case_dependency_environment_memo_scope():
        first = _environment(rules, case, environment)
        second = _environment(rules, case, environment)
        assert first["out"].isoformat() == "2025-01-01"
        assert second["out"].isoformat() == "2025-02-01"


def test_memo_evaluates_inputs_too_deep_to_fingerprint(monkeypatch):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    nested: list = []
    for _ in range(100_000):
        nested = [nested]
    case["output"]["deep"] = nested
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
    assert len(calls) == 2


@contextlib.contextmanager
def _integer_string_limit():
    original = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(4_300)
        yield
    finally:
        sys.set_int_max_str_digits(original)


@settings(max_examples=20, deadline=None)
@example(exponent=5_000)
@given(exponent=st.integers(min_value=4_301, max_value=5_500))
def test_memo_matches_fresh_with_an_ignored_integer_too_large_to_fingerprint(exponent):
    rules = {"out": _rule("out", "1")}
    case = {"input": {}, "output": {"deep": 10**exponent}}
    environment = {}
    with _integer_string_limit():
        direct = sc._evaluate_case_dependency_environment(
            rules, case, formula_environment=environment, require_asserted_value=False
        )
        assert direct == {"out": 1}
        with sc._case_dependency_environment_memo_scope():
            assert _environment(rules, case, environment) == direct
            assert _environment(rules, case, environment) == direct


@pytest.mark.parametrize(
    "error", (ValueError, TypeError, RuntimeError, OSError, MemoryError, RecursionError)
)
def test_memo_evaluates_fresh_when_an_ignored_value_cannot_be_fingerprinted(
    monkeypatch, error
):
    class Unprintable:
        def __repr__(self):
            raise error("unused value cannot be fingerprinted")

    rules = {"out": _rule("out", "1")}
    case = {"input": {}, "output": {"ignored": Unprintable()}}
    environment = {}
    direct = sc._evaluate_case_dependency_environment(
        rules, case, formula_environment=environment, require_asserted_value=False
    )
    assert direct == {"out": 1}
    calls = _count_evaluations(monkeypatch)
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == direct
        assert _environment(rules, case, environment) == direct
    assert len(calls) == 2


def _plain(rules):
    return rules


def _declared(rules):
    rules["helper"]["rounding"] = "declared"
    return rules


def _rounded(rules):
    rules["helper"]["rounding"] = "declared"
    rules["helper"] = sc._CurrencyRoundingRule(
        rules["helper"], sc._CurrencyRounding("half_up", 0)
    )
    return rules


@pytest.mark.parametrize(
    "prepare, mutate",
    [
        (_plain, lambda rules, case, environment: case["input"].update(amount=7)),
        (
            _plain,
            lambda rules, case, environment: rules["helper"]["versions"][0].update(
                formula="if applies: amount * 3 else: 0"
            ),
        ),
        # A constant that disagrees with a case input empties the environment.
        (_plain, lambda rules, case, environment: environment.update(baseline=1)),
        # The same mapping contents, but only the rule type resolves rounding.
        (
            _declared,
            lambda rules, case, environment: rules.update(
                helper=sc._CurrencyRoundingRule(
                    rules["helper"], sc._CurrencyRounding("half_up", 0)
                )
            ),
        ),
        # The same mapping contents, but its resolved rounding changes in place.
        (
            _rounded,
            lambda rules, case, environment: setattr(
                rules["helper"],
                "resolved_currency_rounding",
                sc._CurrencyRounding("half_up", 2),
            ),
        ),
    ],
    ids=("case_input", "rule_formula", "constants", "rule_type", "rounding"),
)
def test_memo_evaluates_again_after_any_input_changes_in_place(
    monkeypatch, prepare, mutate
):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = prepare(_rules()), _case(amount=50.25), {}
    with sc._case_dependency_environment_memo_scope():
        before = _environment(rules, case, environment)
        mutate(rules, case, environment)
        after = _environment(rules, case, environment)
    assert len(calls) == 2
    direct = sc._evaluate_case_dependency_environment(
        rules, case, formula_environment=environment, require_asserted_value=False
    )
    assert _typed(after) == _typed(direct)
    assert _typed(after) != _typed(before)


@pytest.mark.parametrize("require_asserted_value", (False, True))
def test_memo_evaluates_again_when_the_decimal_precision_changes(
    monkeypatch, require_asserted_value
):
    calls = _count_evaluations(monkeypatch)
    rules = {"out": _rule("out", "-x")}
    case = {"name": "case", "input": {"x": 12345}, "output": {"out": -12345}}
    environment = {}
    with sc._case_dependency_environment_memo_scope():
        with decimal.localcontext(prec=5):
            before = _environment(
                rules,
                case,
                environment,
                require_asserted_value=require_asserted_value,
            )
        with decimal.localcontext(prec=3):
            after = _environment(
                rules,
                case,
                environment,
                require_asserted_value=require_asserted_value,
            )
            direct = sc._evaluate_case_dependency_environment(
                rules,
                case,
                formula_environment=environment,
                require_asserted_value=require_asserted_value,
            )
    assert len(calls) == 3  # both memoized calls evaluated, plus the direct one
    assert before == {"out": decimal.Decimal("-12345")}
    assert _typed(after) == _typed(direct)
    assert after == (
        {} if require_asserted_value else {"out": decimal.Decimal("-1.23E+4")}
    )


@pytest.mark.parametrize(
    "change",
    (
        lambda context: setattr(context, "prec", 7),
        lambda context: setattr(context, "rounding", decimal.ROUND_DOWN),
        lambda context: setattr(context, "Emin", -99),
        lambda context: setattr(context, "Emax", 99),
        lambda context: setattr(context, "capitals", 0),
        lambda context: setattr(context, "clamp", 1),
        lambda context: context.traps.__setitem__(decimal.Inexact, True),
    ),
    ids=("prec", "rounding", "Emin", "Emax", "capitals", "clamp", "traps"),
)
def test_memo_keeps_a_separate_entry_for_each_decimal_setting(monkeypatch, change):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        _environment(rules, case, environment)
        with decimal.localcontext() as context:
            change(context)
            _environment(rules, case, environment)
            assert len(calls) == 2  # the changed setting misses
            _environment(rules, case, environment)
            assert len(calls) == 2  # and the same setting hits
        _environment(rules, case, environment)
        assert len(calls) == 2  # the original setting still hits


def test_memo_still_hits_after_a_decimal_flag_changes(monkeypatch):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        with decimal.localcontext() as context:
            context.clear_flags()
            _environment(rules, case, environment)
            context.flags[decimal.Inexact] = True
            _environment(rules, case, environment)
    assert len(calls) == 1


@pytest.fixture(scope="module")
def hardware_rounding():
    """Probe C rounding modes without assuming an architecture's FE_* values."""

    try:
        library = ctypes.CDLL(None)
        get_rounding = library.fegetround
        set_rounding = library.fesetround
    except (AttributeError, OSError, TypeError, RuntimeError):
        pytest.skip("C floating-point rounding API unavailable")
    if sc._floating_point_behavior() is None:
        pytest.skip(
            "The memo evaluates every call fresh on this host, since it can't "
            "confirm that native floating-point traps are masked"
        )
    get_rounding.argtypes = ()
    get_rounding.restype = ctypes.c_int
    set_rounding.argtypes = (ctypes.c_int,)
    set_rounding.restype = ctypes.c_int
    original = get_rounding()
    if original < 0:
        pytest.skip("C floating-point rounding mode unavailable")
    modes = []
    try:
        # x86 and ARM encodings; only use modes the host accepts and reports.
        for mode in (0, 0x400, 0x800, 0xC00, 0x400000, 0x800000, 0xC00000):
            if set_rounding(mode) == 0 and get_rounding() == mode:
                modes.append(mode)
    finally:
        assert set_rounding(original) == 0
    if len(modes) < 2:
        pytest.skip("Host does not expose multiple floating-point rounding modes")
    return library, modes


@pytest.mark.parametrize("error", (AttributeError, OSError, TypeError, RuntimeError))
def test_hardware_rounding_fixture_skips_when_the_host_api_is_unavailable(
    monkeypatch, error
):
    def unavailable(_name):
        raise error("rounding query unavailable")

    monkeypatch.setattr(ctypes, "CDLL", unavailable)
    with pytest.raises(pytest.skip.Exception, match="rounding API unavailable"):
        hardware_rounding.__wrapped__()


@contextlib.contextmanager
def _hardware_rounding_mode(library, mode):
    original = library.fegetround()
    try:
        assert library.fesetround(mode) == 0
        yield
    finally:
        assert library.fesetround(original) == 0


def test_memo_preserves_money_assertion_comparison_at_each_hardware_rounding(
    monkeypatch, hardware_rounding
):
    library, modes = hardware_rounding
    calls = _count_evaluations(monkeypatch)
    rules = {"x": _rule("x", "0.10000000000000002", "Money")}
    case = {"name": "case", "period": "2025", "input": {}, "output": {"x": 0.1}}
    environment = {}
    with sc._case_dependency_environment_memo_scope():
        for index, mode in enumerate(modes):
            with _hardware_rounding_mode(library, mode):
                memoized = _environment(
                    rules, case, environment, require_asserted_value=True
                )
                repeated = _environment(
                    rules, case, environment, require_asserted_value=True
                )
                direct = sc._evaluate_case_dependency_environment(
                    rules,
                    case,
                    formula_environment=environment,
                    require_asserted_value=True,
                )
            assert _typed(memoized) == _typed(direct)
            assert _typed(repeated) == _typed(direct)
            assert len(calls) == 2 * (index + 1)  # each mode misses once, then hits


@settings(max_examples=75, deadline=None, database=None)
@example(mode_indexes=[0, 1], require_asserted_value=True)
@given(
    mode_indexes=st.lists(st.integers(0, 3), min_size=2, max_size=8),
    require_asserted_value=st.booleans(),
)
def test_memo_matches_fresh_evaluation_across_hardware_rounding_sequences(
    hardware_rounding, mode_indexes, require_asserted_value
):
    library, modes = hardware_rounding
    rules = {"x": _rule("x", "0.10000000000000002", "Money")}
    case = {"name": "case", "period": "2025", "input": {}, "output": {"x": 0.1}}
    environment = {}
    with sc._case_dependency_environment_memo_scope():
        for index in mode_indexes:
            with _hardware_rounding_mode(library, modes[index % len(modes)]):
                memoized = _environment(
                    rules,
                    case,
                    environment,
                    require_asserted_value=require_asserted_value,
                )
                direct = sc._evaluate_case_dependency_environment(
                    rules,
                    case,
                    formula_environment=environment,
                    require_asserted_value=require_asserted_value,
                )
            assert _typed(memoized) == _typed(direct)


def _at_extra_depth(extra, function):
    """Call `function` with `extra` more Python frames on the stack."""

    return _at_extra_depth(extra - 1, function) if extra else function()


def _memoized_at(extra, rules, case, environment):
    return _at_extra_depth(
        extra,
        lambda: sc._case_dependency_environment(
            rules, case, formula_environment=environment, require_asserted_value=False
        ),
    )


def _direct_at(extra, rules, case, environment):
    # The extra frame stands in for `_case_dependency_environment`, so both paths
    # start the evaluation with the same frames available.
    return _at_extra_depth(
        extra + 1,
        lambda: sc._evaluate_case_dependency_environment(
            rules, case, formula_environment=environment, require_asserted_value=False
        ),
    )


def _available_stack_frames():
    """Count the Python frames a call can still open from here."""

    depth = 0
    frame = sys._getframe()
    while frame is not None:
        depth += 1
        frame = frame.f_back
    return sys.getrecursionlimit() - depth


_NESTING_LIMIT = sc._FORMULA_EXPRESSION_NESTING_LIMIT


def _nested(levels):
    return "(" * levels + "1" + ")" * levels


def _mixed_nesting(levels):
    openers = ("(", "- ", "f(", "not ", "x[")
    closers = {"(": ")", "f(": ")", "x[": "]"}
    opened = [openers[level % len(openers)] for level in range(levels)]
    closed = (closers.get(opener, "") for opener in reversed(opened))
    return "".join(opened) + "1" + "".join(closed)


_NESTING_SHAPES = {
    "parentheses": _nested,
    "calls": lambda levels: "f(" * levels + "1" + ")" * levels,
    # The innermost `f()` opens no level: an empty argument list parses nothing.
    "calls_around_an_empty_call": lambda levels: "f(" * levels + "f()" + ")" * levels,
    "brackets": lambda levels: "x[" * levels + "1" + "]" * levels,
    "minus": lambda levels: "- " * levels + "1",
    "not": lambda levels: "not " * levels + "x",
    "mixed": _mixed_nesting,
}


@pytest.mark.parametrize("shape", _NESTING_SHAPES.values(), ids=_NESTING_SHAPES)
def test_leaf_parser_accepts_nesting_up_to_the_limit_and_no_further(shape):
    parser = sc._formula_leaf_has_executable_syntax

    assert parser(shape(_NESTING_LIMIT)) is True
    assert parser(shape(_NESTING_LIMIT + 1)) is False


def test_nesting_limit_allows_52_parenthesized_groups():
    assert _NESTING_LIMIT == 64
    assert sc._formula_leaf_has_executable_syntax(_nested(52)) is True


_LEVEL_CLOSERS = {"(": ")", "- ": "", "f(": ")", "not ": "", "x[": "]"}


@settings(max_examples=200, deadline=None)
@given(
    openers=st.integers(min_value=0, max_value=_NESTING_LIMIT + 4).flatmap(
        lambda levels: st.lists(
            st.sampled_from(tuple(_LEVEL_CLOSERS)), min_size=levels, max_size=levels
        )
    ),
    innermost=st.sampled_from(("1", "x", "f()")),
)
@example(openers=[], innermost="f()")
@example(openers=["f("] * _NESTING_LIMIT, innermost="f()")
@example(openers=["f("] * (_NESTING_LIMIT + 1), innermost="f()")
def test_leaf_parser_counts_a_level_per_opener_and_none_for_an_empty_call(
    openers, innermost
):
    # Each parenthesized group, bracket index, call's arguments and unary operator
    # opens one level; an empty call such as `f()` opens none.
    closers = "".join(_LEVEL_CLOSERS[opener] for opener in reversed(openers))
    text = "".join(openers) + innermost + closers

    assert sc._formula_leaf_has_executable_syntax(text) is (
        len(openers) <= _NESTING_LIMIT
    )


_SIBLING_RUNS = {
    "parentheses": lambda count: " + ".join(["(1)"] * count),
    "call_arguments": lambda count: "f(" + ", ".join(["1"] * count) + ")",
    "brackets": lambda count: " + ".join(["x[1]"] * count),
    "minus": lambda count: " + ".join(["- 1"] * count),
    "not": lambda count: " and ".join(["not x"] * count),
}


@pytest.mark.parametrize("run", _SIBLING_RUNS.values(), ids=_SIBLING_RUNS)
def test_leaf_parser_counts_only_the_levels_still_open(run):
    assert sc._formula_leaf_has_executable_syntax(run(3 * _NESTING_LIMIT)) is True


@pytest.mark.parametrize("shape", _NESTING_SHAPES.values(), ids=_NESTING_SHAPES)
def test_leaf_parser_gives_back_every_level_a_closed_group_opened(shape):
    parser = sc._formula_leaf_has_executable_syntax
    at_limit = f"({shape(_NESTING_LIMIT - 1)})"
    over_limit = f"({shape(_NESTING_LIMIT)})"

    assert parser(f"{at_limit} + {at_limit} + {at_limit}") is True
    assert parser(f"{at_limit} + {at_limit} + {over_limit}") is False


@pytest.mark.parametrize(
    "template",
    ("if x: {} else: 0", "if x: 0 else: {}", "if {} > 0: 1 else: 0"),
    ids=("first_branch", "last_branch", "selector"),
)
def test_branch_tree_applies_the_limit_in_every_part_of_a_branch(template):
    check = sc._formula_text_has_executable_branch_tree

    assert check(template.format(_nested(_NESTING_LIMIT))) is True
    assert check(template.format(_nested(_NESTING_LIMIT + 1))) is False


@pytest.mark.parametrize("enabled", (True, False))
@pytest.mark.parametrize("total", (64, 65))
@settings(max_examples=12, deadline=None)
@example(outer=32)
@given(outer=st.integers(1, 64))
def test_conditional_nesting_combines_outer_and_arm_levels(enabled, total, outer):
    arm = _nested(total - outer)
    formula = "(" * outer + f"if enabled: {arm} else: 1" + ")" * outer
    execution = sc._case_formula_execution(
        _rule("out", formula), {"input": {"enabled": enabled}}
    )
    allowed = total == 64
    assert (execution is not None) is allowed
    assert sc._formula_text_has_executable_branch_tree(formula) is allowed
    assert (sc._formula_structural_leaves(formula) is not None) is allowed


@pytest.mark.parametrize(
    "template",
    (
        "- (if enabled: 0 else: {})",
        "not (if {}: 0 else: 1)",
        "max(1, (if enabled: {} else: 0))",
        "x[(match enabled: true => 1 _ => {})]",
        "(if enabled: (if active: {} else: 0) else: 1)",
        "1 - (if enabled: 1 else: (if active: {} else: 1))",
    ),
)
def test_branch_nesting_counts_only_open_levels_at_the_branch(template):
    assert sc._formula_text_has_executable_branch_tree(template.format(_nested(62)))
    assert not sc._formula_text_has_executable_branch_tree(template.format(_nested(63)))


@pytest.mark.parametrize("enabled", (True, False))
@pytest.mark.parametrize("choice", ("max", "(if active: max else: min)"))
def test_branch_nesting_preserves_conditional_function_references(enabled, choice):
    formula = f"(if enabled: {choice} else: min)(1, 2)"
    execution = sc._case_formula_execution(
        _rule("out", formula), {"input": {"enabled": enabled, "active": True}}
    )
    assert execution is not None
    assert sc._formula_execution_runtime_value(execution) == (2 if enabled else 1)
    assert execution.leaf in sc._formula_structural_leaves(formula)


@pytest.mark.parametrize(
    "formula",
    [
        _nested(65),
        "- " * 65 + "1",
        "(" * 32 + f"if open_today: {_nested(33)} else: 1" + ")" * 32,
        f"if open_today:\n  {_nested(65)}\nelse:\n  1",
    ],
    ids=("group", "unary", "conditional", "multiline"),
)
def test_nesting_repair_feedback_names_the_formula_and_limit(formula):
    hall = "The library hall has rows * 2 seats."
    patio = "The library patio has rows * 3 seats."
    source = hall + "\n" + patio
    branches = [
        sc.SourceStructureBranch(("1",), "formula", "hall", hall, 0, len(hall)),
        sc.SourceStructureBranch(
            ("2",), "formula", "patio", patio, len(hall) + 1, len(source)
        ),
    ]
    rule = _rule("seats", formula)
    rule["versions"][0]["effective_from"] = "2025-01-01"
    rule["versions"].append({"formula": "rows * 3", "effective_from": "2026-01-01"})
    rule["proof"] = {
        "atoms": [
            {
                "path": f"versions[{index}].formula",
                "source": {
                    "corpus_citation_path": "town/library/hall",
                    "excerpt": text,
                },
            }
            for index, text in enumerate((hall, patio))
        ]
    }
    issues = sc._companion_test_issues(
        {"seats": rule},
        parameter_rules={},
        principal_rule_paths={"seats": {branch.path for branch in branches}},
        principal_formula_clause_rules={branch: {"seats"} for branch in branches},
        formula_branches=branches,
        branches=branches,
        source_text=source,
        corpus_citation_path="town/library/hall",
        deferred_paths=set(),
        test_cases=[
            {
                "period": "2025",
                "input": {"open_today": False, "rows": 1},
                "output": {"seats": 2},
            }
        ],
        extract_numeric_occurrences=functools.partial(
            v.extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        numeric_value_is_grounded=v.numeric_value_is_grounded,
        formula_environment={},
        source_bound_constant_occurrences={},
        declared_input_names={"open_today", "rows"},
    )
    findings = {
        item.evidence: item
        for item in issues
        if item.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    }
    assert "nesting limit" not in findings[patio]
    issue = findings[hall]
    for detail in (str(issue), issue.found):
        assert "seats" in detail
        assert "nesting limit of 64" in detail
    assert "simplify" in issue.lower()


@settings(max_examples=20, deadline=None)
@given(levels=st.integers(60, 70), unary=st.booleans())
def test_only_excessive_nesting_reports_the_limit(levels, unary):
    leaf = "- " * levels + "1" if unary else _nested(levels)
    formula = f"if open_today: {leaf} else: 0"
    if levels > 64:
        with pytest.raises(sc._FormulaNestingLimitExceeded):
            sc._validate_formula_branch_tree(formula)
    else:
        assert sc._validate_formula_branch_tree(formula)
        assert not sc._validate_formula_branch_tree(formula + " +")


def test_leaf_parser_answer_ignores_a_higher_recursion_limit():
    parser = sc._formula_leaf_has_executable_syntax
    limit = sys.getrecursionlimit()

    sys.setrecursionlimit(limit + 2_000)
    try:
        assert parser(_nested(_NESTING_LIMIT)) is True
        assert parser(_nested(_NESTING_LIMIT + 1)) is False
    finally:
        sys.setrecursionlimit(limit)


@pytest.mark.parametrize(
    "levels", (_NESTING_LIMIT, _NESTING_LIMIT + 1), ids=("at_limit", "over_limit")
)
@pytest.mark.parametrize("shape", _NESTING_SHAPES.values(), ids=_NESTING_SHAPES)
def test_leaf_parser_answers_from_the_text_or_raises_at_every_stack_depth(
    shape, levels
):
    text = shape(levels)
    outcomes = []

    for extra in range(0, _available_stack_frames() + 3, 13):
        try:
            outcomes.append(
                _at_extra_depth(
                    extra, lambda: sc._formula_leaf_has_executable_syntax(text)
                )
            )
        except RecursionError as error:
            outcomes.append(type(error))

    first_raise = outcomes.index(RecursionError)
    assert set(outcomes[:first_raise]) == {levels <= _NESTING_LIMIT}
    assert set(outcomes[first_raise:]) == {RecursionError}


def test_branch_cache_keeps_nothing_when_the_stack_runs_out():
    check = sc._formula_text_has_executable_branch_tree
    formula = f"if x: {_nested(_NESTING_LIMIT)} else: 0"
    check.cache_clear()

    with pytest.raises(RecursionError):
        _at_extra_depth(_available_stack_frames() - 100, lambda: check(formula))

    assert check.cache_info().currsize == 0
    assert check(formula) is True


def _outcome(call, extra, rules, case, environment):
    try:
        return _typed(call(extra, rules, case, environment))
    except Exception as error:
        return type(error)


@pytest.mark.parametrize("memo_on", (True, False), ids=("memo_on", "memo_off"))
def test_evicting_the_branch_cache_cannot_change_a_later_evaluation(memo_on):
    # With the memo on, the repeat below returns a hit and leaves the evicted entry
    # empty, so the low-stack evaluation runs the parser with nothing cached.
    check = sc._formula_text_has_executable_branch_tree
    rules = {"out": _rule("out", f"if x: {_nested(_NESTING_LIMIT)} else: 0")}
    case, environment = {"input": {"x": True}, "output": {}}, {}
    low_stack = _available_stack_frames() - 100
    check.cache_clear()

    with (
        sc._case_dependency_environment_memo_scope()
        if memo_on
        else contextlib.nullcontext()
    ):
        assert _memoized_at(0, rules, case, environment) == {"out": 1}
        check.cache_clear()
        assert _memoized_at(0, rules, case, environment) == {"out": 1}
        assert _outcome(_direct_at, low_stack, rules, case, environment) is (
            RecursionError
        )
        assert _direct_at(0, rules, case, environment) == {"out": 1}
        assert _memoized_at(1, rules, case, environment) == {"out": 1}


def test_memo_reuses_a_result_at_any_stack_depth(monkeypatch):
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}

    with sc._case_dependency_environment_memo_scope():
        first = _memoized_at(0, rules, case, environment)
        for extra in (0, 5, 60, 0):
            assert _memoized_at(extra, rules, case, environment) == first

    assert len(calls) == 1


def test_memo_hit_returns_where_direct_evaluation_runs_out_of_stack():
    # A hit opens no frames for the formula, so it can return where evaluating
    # would raise.
    rules = {"out": _rule("out", _nested(_NESTING_LIMIT))}
    case, environment = {"input": {}, "output": {}}, {}
    low_stack = _available_stack_frames() - 100

    with sc._case_dependency_environment_memo_scope():
        assert _memoized_at(0, rules, case, environment) == {"out": 1}
        assert _memoized_at(low_stack, rules, case, environment) == {"out": 1}

    assert _outcome(_direct_at, low_stack, rules, case, environment) is RecursionError


@settings(max_examples=50, deadline=None)
@given(
    extras=st.lists(st.sampled_from((0, 1, 5, 10, 30, 60)), min_size=2, max_size=8),
    levels=st.integers(min_value=0, max_value=_NESTING_LIMIT + 8),
    branching=st.booleans(),
)
def test_memo_matches_direct_evaluation_at_every_stack_depth(extras, levels, branching):
    leaf = _nested(levels)
    rules = {"out": _rule("out", f"if x: {leaf} else: 0" if branching else leaf)}
    case, environment = {"input": {"x": True}, "output": {}}, {}
    expected = {"out": 1} if levels <= _NESTING_LIMIT else {}

    with sc._case_dependency_environment_memo_scope():
        for extra in extras:
            memoized = _memoized_at(extra, rules, case, environment)
            direct = _direct_at(extra, rules, case, environment)
            assert memoized == expected
            assert _typed(memoized) == _typed(direct)


def test_memo_matches_direct_evaluation_down_to_the_last_stack_frame():
    rules, case, environment = _rules(), _case(), {}
    available = _available_stack_frames()
    outcomes = []

    for extra in range(available - 60, available + 3):
        with sc._case_dependency_environment_memo_scope():
            memoized = _outcome(_memoized_at, extra, rules, case, environment)
        direct = _outcome(_direct_at, extra, rules, case, environment)
        assert memoized == direct
        outcomes.append(memoized)

    assert outcomes[0] is not RecursionError
    assert outcomes[-1] is RecursionError


def _names_recursion_error(kind):
    """Say whether an exception type expression would catch RecursionError."""

    if isinstance(kind, ast.Tuple):
        return any(_names_recursion_error(item) for item in kind.elts)
    # A qualified name such as `builtins.RuntimeError` catches it too.
    if isinstance(kind, ast.Attribute):
        name = kind.attr
    elif isinstance(kind, ast.Name):
        name = kind.id
    else:
        return False
    return name in {
        "BaseException",
        "Exception",
        "RecursionError",
        "RuntimeError",
    }


def test_local_evaluation_definitions_do_not_catch_recursion_error():
    # Follow local names in the AST. Imports and dynamically resolved calls
    # are outside this check.
    tree = ast.parse(Path(sc.__file__).read_text(encoding="utf-8"))
    definitions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.ClassDef)
    }
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    definitions.setdefault(target.id, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            definitions.setdefault(node.target.id, node)

    reached, pending = set(), ["_evaluate_case_dependency_environment"]
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(
                node.id
                for node in ast.walk(definitions[name])
                if isinstance(node, ast.Name) and node.id in definitions
            )

    catching = []
    for name in reached:
        for node in ast.walk(definitions[name]):
            if isinstance(node, ast.ExceptHandler) and (
                node.type is None or _names_recursion_error(node.type)
            ):
                catching.append((name, node.lineno))
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "suppress"
                and any(_names_recursion_error(arg) for arg in node.args)
            ):
                catching.append((name, node.lineno))

    assert {
        "_evaluate_rulespec_formula",
        "_formula_leaf_has_executable_syntax",
        "_formula_text_has_executable_branch_tree",
    } <= reached
    assert sorted(catching) == []


@pytest.mark.parametrize("error", (ValueError, RuntimeError))
def test_memo_evaluates_fresh_when_float_behavior_is_unknown(monkeypatch, error):
    def unavailable(*args):
        raise error("float behavior cannot be packed")

    monkeypatch.setattr(sc, "_FLOAT_BEHAVIOR_PACK", unavailable)
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        first = _environment(rules, case, environment)
        second = _environment(rules, case, environment)
    assert len(calls) == 2
    assert _typed(first) == _typed(second)
    assert first == {"helper": 100, "result": 100}


@pytest.mark.parametrize("error", (AttributeError, OSError, TypeError, RuntimeError))
def test_memo_evaluates_fresh_without_a_host_api(
    monkeypatch, stable_exception_mask_reader, error
):
    def unavailable(_name):
        raise error("rounding query unavailable")

    monkeypatch.setattr(ctypes, "CDLL", unavailable)
    monkeypatch.setattr(
        sc,
        "_floating_point_exception_mask_reader",
        stable_exception_mask_reader.__wrapped__,
    )
    assert sc._floating_point_behavior() is None
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
    assert len(calls) == 2


@pytest.mark.parametrize("reader", (None, lambda: False))
def test_memo_evaluates_fresh_when_native_traps_cannot_be_ruled_out(
    monkeypatch, reader
):
    monkeypatch.setattr(sc, "_floating_point_exception_mask_reader", lambda: reader)

    def unsafe_operands():
        pytest.fail("Unsafe float probe must not execute")
        yield

    monkeypatch.setattr(sc, "_FLOAT_BEHAVIOR_OPERANDS", unsafe_operands())
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
    assert len(calls) == 2


def test_memo_evaluates_fresh_when_reading_native_masks_raises(monkeypatch):
    def unreadable():
        raise RuntimeError("native mask read denied")

    monkeypatch.setattr(sc, "_floating_point_exception_mask_reader", lambda: unreadable)
    calls = _count_evaluations(monkeypatch)
    rules, case, environment = _rules(), _case(), {}
    with sc._case_dependency_environment_memo_scope():
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
        assert _environment(rules, case, environment) == {"helper": 100, "result": 100}
    assert len(calls) == 2


def test_decimal_partitions_can_retain_hits_after_inputs_and_settings_return(
    monkeypatch,
):
    calls = _count_evaluations(monkeypatch)
    rules = {"out": _rule("out", "-x")}
    case = {"name": "case", "input": {"x": 12345}, "output": {}}
    environment = {}
    counts, results = [], []
    with sc._case_dependency_environment_memo_scope():
        for precision, value in ((5, 12345), (3, 23456), (5, 12345)):
            case["input"]["x"] = value
            with decimal.localcontext(prec=precision):
                results.append(_environment(rules, case, environment))
            counts.append(len(calls))
    assert counts == [1, 2, 2]
    assert results == [
        {"out": decimal.Decimal("-12345")},
        {"out": decimal.Decimal("-2.35E+4")},
        {"out": decimal.Decimal("-12345")},
    ]


_NAMES = ("a", "b", "c", "d")
_EXPRESSIONS = st.one_of(
    st.sampled_from(_NAMES),
    st.sampled_from(_NAMES).map(lambda name: f"-{name}"),
    st.integers(min_value=-3, max_value=3).map(str),
    st.tuples(
        st.sampled_from(_NAMES), st.sampled_from("+-*"), st.sampled_from(_NAMES)
    ).map(" ".join),
    st.tuples(
        st.sampled_from(_NAMES), st.sampled_from(_NAMES), st.sampled_from(_NAMES)
    ).map(lambda parts: f"if {parts[0]} > 0: {parts[1]} else: {parts[2]}"),
)
_VALUES = st.one_of(
    st.integers(min_value=-2, max_value=2), st.booleans(), st.just(12345)
)
_STEPS = st.lists(
    st.one_of(
        st.tuples(
            st.just("call"),
            st.booleans(),
            st.one_of(st.none(), st.sets(st.sampled_from(_NAMES))),
            st.integers(min_value=0, max_value=1),
        ),
        st.tuples(st.just("precision"), st.sampled_from((1, 2, 28))),
        st.tuples(st.just("input"), st.sampled_from(_NAMES), _VALUES),
        st.tuples(st.just("output"), st.sampled_from(_NAMES), _VALUES),
        st.tuples(st.just("formula"), st.sampled_from(_NAMES[:3]), _EXPRESSIONS),
        st.tuples(st.just("constant"), st.sampled_from(_NAMES), _VALUES),
    ),
    min_size=1,
    max_size=12,
)


@settings(max_examples=150, deadline=None)
@given(
    formulas=st.fixed_dictionaries({name: _EXPRESSIONS for name in _NAMES[:3]}),
    inputs=st.dictionaries(st.sampled_from(_NAMES), _VALUES),
    steps=_STEPS,
)
def test_memoized_environment_matches_direct_evaluation_at_every_step(
    formulas, inputs, steps
):
    rules = {name: _rule(name, formula) for name, formula in formulas.items()}
    cases = [
        {"name": "first", "period": "2025", "input": dict(inputs), "output": {}},
        {"name": "second", "input": dict(inputs), "output": {}},
    ]
    environment: dict[str, object] = {}
    with (
        sc._case_dependency_environment_memo_scope(),
        decimal.localcontext() as context,
    ):
        for step in steps:
            kind = step[0]
            if kind == "precision":
                context.prec = step[1]
            elif kind == "call":
                _, require_asserted_value, allowed_names, case_index = step
                memoized = _environment(
                    rules,
                    cases[case_index],
                    environment,
                    require_asserted_value=require_asserted_value,
                    allowed_names=allowed_names,
                )
                direct = sc._evaluate_case_dependency_environment(
                    rules,
                    cases[case_index],
                    formula_environment=environment,
                    require_asserted_value=require_asserted_value,
                    allowed_names=allowed_names,
                )
                assert memoized == direct
                assert list(memoized) == list(direct)
                assert [type(value) for value in memoized.values()] == [
                    type(value) for value in direct.values()
                ]
            elif kind == "input":
                cases[0]["input"][step[1]] = step[2]
            elif kind == "output":
                cases[1]["output"][step[1]] = step[2]
            elif kind == "formula":
                rules[step[1]]["versions"][0]["formula"] = step[2]
            else:
                environment[step[1]] = step[2]


@settings(max_examples=150, deadline=None)
@given(
    value=st.integers(min_value=-(10**7), max_value=10**7),
    precisions=st.lists(st.sampled_from((1, 2, 3, 5, 28)), min_size=2, max_size=6),
    require_asserted_value=st.booleans(),
)
def test_memoized_environment_matches_direct_evaluation_at_every_precision(
    value, precisions, require_asserted_value
):
    rules = {"out": _rule("out", "-x")}
    case = {"name": "case", "input": {"x": value}, "output": {"out": -value}}
    environment: dict[str, object] = {}
    with sc._case_dependency_environment_memo_scope():
        for precision in precisions:
            with decimal.localcontext(prec=precision):
                memoized = _environment(
                    rules,
                    case,
                    environment,
                    require_asserted_value=require_asserted_value,
                )
                direct = sc._evaluate_case_dependency_environment(
                    rules,
                    case,
                    formula_environment=environment,
                    require_asserted_value=require_asserted_value,
                )
            assert _typed(memoized) == _typed(direct)


_FIXTURE = Path(__file__).parent / "fixtures/source_path_shadow"
_CITATION = "ca/policy/cra/t1-2025/provincial-territorial-foreign-tax-credit"


def test_analysis_with_memo_matches_analysis_without_it(monkeypatch):
    payload = yaml.safe_load((_FIXTURE / "candidate.yaml").read_text())
    cases = yaml.safe_load((_FIXTURE / "cases.yaml").read_text())
    source = (_FIXTURE / "source.txt").read_text()
    calls = _count_evaluations(monkeypatch)

    def analyze():
        return sc.analyze_complete_source_unit(
            yaml.safe_dump(payload),
            source,
            corpus_citation_path=_CITATION,
            test_cases=copy.deepcopy(cases),
            extract_numeric_occurrences=functools.partial(
                v.extract_typed_numeric_inventory_occurrences_from_text,
                profile="legacy",
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                v.extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=v.extract_named_scalar_occurrences,
            numeric_value_is_grounded=v.numeric_value_is_grounded,
        )

    memoized = analyze()
    memoized_calls = len(calls)
    with monkeypatch.context() as patch:
        patch.setattr(sc, "_CASE_DEPENDENCY_ENVIRONMENT_MEMO", _NoMemo())
        direct = analyze()

    assert memoized == direct
    assert memoized.issues
    assert 0 < memoized_calls < len(calls) - memoized_calls


class _NoMemo:
    """Stand in for the memo context variable with the memo always off."""

    def set(self, _value):
        return None

    def reset(self, _token):
        return None

    def get(self):
        return None
