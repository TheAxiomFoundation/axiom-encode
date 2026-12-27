"""How the checks of reviewed entries read a rule's quotes and its formula."""

import pytest

from axiom_encode.harness import entry_evidence as evidence


def test_every_quote_of_a_rule_is_read():
    source = {
        "corpus_citation_path": "us/statute/7/1",
        "excerpt": "one",
        "quote": "two",
    }
    atoms = [
        {"path": "versions[0].formula", "source": source},
        {"path": "versions[0].formula", "import": {"target": "us:statutes/7/2#x"}},
        {"source": {"quote": "three"}},
        {"source": "four"},
    ]
    expected = [
        ("versions[0].formula", "us/statute/7/1", "one"),
        ("versions[0].formula", "us/statute/7/1", "two"),
        ("", "", "three"),
    ]
    assert evidence.quotes({"metadata": {"proof": {"atoms": atoms}}}) == expected
    assert evidence.quotes({"kind": "parameter", "proof": {"atoms": atoms}}) == expected
    assert evidence.quotes({}) == []


def test_a_quote_covers_a_span_at_one_place_or_at_any():
    text = "(1) if he\nworks. (2) if he works."
    assert evidence.occurrences(text, "if  he works") == [(4, 15), (21, 32)]
    assert evidence.occurrences("a a a", "a a") == [(0, 3), (2, 5)]
    assert evidence.occurrences(text, " ") == evidence.occurrences(text, "she") == []
    second = (21, 32)
    assert evidence.covers(text, "if he works", *second)
    assert not evidence.covers(text, "if he works", *second, once=True)
    assert evidence.covers(text, "(2) if he works.", *second, once=True)
    assert not evidence.covers(text, "(1) if he works.", *second)
    assert not evidence.covers(text, "he works.", *second)


def test_a_quote_holds_all_words_or_only_a_part():
    words = "if he\nworks "
    for quote in ("if he works", "(a) Aid. (1) if he\n works. (2)", words):
        assert evidence.holds(quote, words)
    for quote in ("if he", "he works", "if he  is there. She works", ""):
        assert not evidence.holds(quote, words)


@pytest.mark.parametrize("formula", ["a", "not (a_1 or b) and c", "floor(a) 50"])
def test_a_plain_formula(formula):
    assert evidence.is_plain(formula)


@pytest.mark.parametrize(
    "formula",
    [
        *("", " a", "a ", "a  or b", "a\nor b", "a\r or b", "a\tor b", "a\n"),
        *("a # b", "a or 'b'", 'a or "b"', "A or b", "a or True", "a, b", "a - b"),
        *("true", "a or false", "from or a", "to", "match", "entity", "elif", "amend"),
        *("0x1f", "1e5", "1_0", "a.b", chr(0xFF41), None, True, 5, ["a"]),
    ],
)
def test_a_formula_that_can_be_read_otherwise(formula):
    assert not evidence.is_plain(formula)


def test_a_caller_can_allow_more_characters():
    assert evidence.is_plain("max(0, a - b)", more=",-")
    assert not evidence.is_plain("max(0, a - b)", more=",")
    assert not evidence.is_plain("a ^ b", more="a-]")


def test_a_relation_that_sets_a_value():
    def file(relation):
        return {"rules": [{"name": "a"}, {"name": "b", "source_relation": relation}]}

    assert evidence.sets_something(
        file({"type": "sets", "target": "us:statutes/7/2#x"})
    )
    assert evidence.sets_something(file("sets us:statutes/7/2#x"))
    for relation in (
        *(None, {}, {"type": "cites"}, {"target": "us:statutes/7/2#sets"}),
        *({"type": "offsets"}, "offsets us:statutes/7/2#x"),
    ):
        assert not evidence.sets_something(file(relation))
