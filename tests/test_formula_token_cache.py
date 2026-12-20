"""Formula token reuse and stack-dependent syntax failures."""

import sys

from hypothesis import given
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc

_PIECES = (
    "amount_2",
    "_rate",
    "region/code",
    "if",
    "else",
    "not",
    "True",
    "12_345",
    "0.75",
    "2031-08-04",
    "'value'",
    '"quoted"',
    r'"a\"b"',
    "\\",
    "'",
    '"',
    "# ignore + 4\n",
    '"""skip\nthis"""',
    '"""',
    " ",
    "\t",
    "\n",
    "=>",
    "<=",
    "!=",
    "+",
    "-",
    "/",
    "(",
    ")",
    "[",
    "]",
    ":",
    "@",
    "ø",
)


@given(st.lists(st.sampled_from(_PIECES), max_size=30).map("".join))
def test_cached_tokens_match_uncached_and_are_immutable(text):
    tokenize = sc._rulespec_formula_tokens
    expected = tokenize.__wrapped__(text)
    for _ in range(2):
        actual = tokenize(text)
        assert actual == expected
        if actual is not None:
            assert isinstance(actual, tuple)
            for token in actual:
                assert isinstance(token, tuple)
                assert all(isinstance(value, (str, int)) for value in token)


def test_branch_tree_does_not_cache_stack_exhaustion():
    check = sc._formula_text_has_executable_branch_tree

    def deeper(text, frames):
        if frames:
            return deeper(text, frames - 1)
        return check(text)

    # Probe the longest unary chain that fits in this caller's stack.
    low, high = 0, sys.getrecursionlimit()
    try:
        while high - low > 1:
            middle = (low + high) // 2
            check.cache_clear()
            if check("-" * middle + "amount"):
                low = middle
            else:
                high = middle

        text = "-" * low + "amount"
        check.cache_clear()
        assert check(text)
        check.cache_clear()
        assert deeper(text, low // 4) is False
        assert check(text)
    finally:
        check.cache_clear()


def test_leaf_still_returns_false_on_stack_exhaustion():
    text = "-" * sys.getrecursionlimit() + "amount"
    assert sc._formula_leaf_has_executable_syntax(text) is False
