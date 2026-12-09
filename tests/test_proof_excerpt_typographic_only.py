"""The proof-excerpt repair stores only a typographic alignment.

A proof excerpt links a rule value to the source sentence. The eval and apply
repair (`_try_repair_generated_nonexact_proof_excerpts`) may replace the
model's excerpt by an exact source span only when the two differ by the closed
set of typographic variants of `is_typographic_excerpt_alignment`. A wider,
narrower, re-cased or other span stays unwritten: the excerpt stays as the
model wrote it, `proof:source-evidence/not-found` refuses it, and the message
names the nearest exact span for the model to choose.
"""

import string

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.cli import (
    _nearest_exact_proof_excerpt,
    _try_repair_generated_nonexact_proof_excerpts,
)
from axiom_encode.harness.proof_validator import (
    CHECK_PROOF_EVIDENCE_NOT_FOUND,
    find_rulespec_proof_issues,
    is_typographic_excerpt_alignment,
)

# --- the predicate: both directions -----------------------------------------

TYPOGRAPHIC_PAIRS = [
    # whitespace of any kind and amount
    ("the gross income limit", "the gross  income\nlimit"),
    ("the gross income limit", "the gross income\tlimit"),
    # a hyphen wrapped at a line end keeps the word sequence
    ("self-employment losses", "self- employment losses"),
    ("disability-related Medicaid", "disability- related Medicaid"),
    # invisible format characters
    ("employment", "employ­ment"),
    ("NUMBER OF COPIES – Two.", "NUMBER OF COPIES‬‭– Two.‬"),
    ("zero width", "zero​ width"),
    # dash variants
    ("ages 18-64", "ages 18–64"),
    ("who-(i)", "who—(i)"),
    ("-5 dollars", "−5 dollars"),
    ("non-citizen", "non‑citizen"),
    # quotation-mark variants
    ('the "household" member\'s', "the “household” member’s"),
    ("'earned income'", "‘earned income’"),
    # ligatures
    ("specified member", "speciﬁed member"),
    ("Effective October 1", "Eﬀective October 1"),
]

NOT_TYPOGRAPHIC_PAIRS = [
    # widened to an enclosing span (stored repair outcomes)
    ("$9 a day", "Food - $9 a day or $3 per meal per person."),
    (
        "20 hours per week averaged monthly",
        "less than 80 hours per month (20 hours per week averaged monthly).",
    ),
    ("$166.25", "$150.00 + $166.25 + $185.56"),
    # narrowed
    ("$9 a day or $3 per meal", "$9 a day"),
    # another span with other words
    ("maximum payment of $533 for 2 children", "$533 with 2 children"),
    # case is not typography
    ("Boarder", "boarder"),
    ("the medical expense", "The medical expense"),
    # a glyph substitution that is not a Unicode ligature
    ("continue", "conƟnue"),
    # an end mark or list marker added
    ("multiplying", "multiplying:"),
    ("multiplying:", "multiplying: a."),
    ("Note: If the deduction", "If the deduction"),
    # whitespace that joins or splits a word
    ("for ever", "forever"),
    ("house- holds", "households"),
    # numbers and signs
    ("$1,250", "$1.250"),
    ("$9", "-$9"),
    ("$9", "$9."),
    ("80 hours", "800 hours"),
    # a dash added or dropped is not a variant
    ("self employment", "self-employment"),
]


@pytest.mark.parametrize(("excerpt", "aligned"), TYPOGRAPHIC_PAIRS)
def test_typographic_variants_are_alignments(excerpt, aligned):
    assert is_typographic_excerpt_alignment(excerpt, aligned)
    assert is_typographic_excerpt_alignment(aligned, excerpt)


@pytest.mark.parametrize(("excerpt", "aligned"), NOT_TYPOGRAPHIC_PAIRS)
def test_other_differences_are_not_alignments(excerpt, aligned):
    assert not is_typographic_excerpt_alignment(excerpt, aligned)
    assert not is_typographic_excerpt_alignment(aligned, excerpt)


_WORDS = st.lists(
    st.text(
        alphabet=string.ascii_letters + string.digits + "$%.,;:()'\"",
        min_size=1,
        max_size=8,
    ),
    min_size=1,
    max_size=8,
)
_SPACES = st.sampled_from([" ", "  ", "\n", " ", " ", "\t", " ­"])


def _typographic_variant(text: str, draw) -> str:
    replacements = {
        "-": ["-", "‐", "‑", "–", "—", "−"],
        "'": ["'", "‘", "’"],
        '"': ['"', "“", "”"],
    }
    out = []
    for character in text:
        if character == " ":
            out.append(draw(_SPACES))
        elif character in replacements:
            out.append(draw(st.sampled_from(replacements[character])))
        else:
            out.append(character)
        if draw(st.integers(0, 9)) == 0:
            out.append("​")
    return "".join(out)


@settings(max_examples=300, deadline=None)
@given(words=_WORDS, data=st.data())
def test_property_any_typographic_variant_is_an_alignment(words, data):
    text = " ".join(word.replace(" ", "") for word in words)
    variant = _typographic_variant(text, data.draw)
    assert is_typographic_excerpt_alignment(text, variant)


@settings(max_examples=300, deadline=None)
@given(
    words=_WORDS,
    position=st.integers(min_value=0, max_value=200),
    character=st.sampled_from(list(string.ascii_letters + string.digits + ".,;:$")),
    data=st.data(),
)
def test_property_an_added_letter_digit_or_mark_is_never_an_alignment(
    words, position, character, data
):
    text = " ".join(words)
    index = position % (len(text) + 1)
    changed = text[:index] + character + text[index:]
    variant = _typographic_variant(changed, data.draw)
    assert not is_typographic_excerpt_alignment(text, variant)


# --- the repair --------------------------------------------------------------


def _module(excerpt: str, *, source: str) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"summary": source},
            "rules": [
                {
                    "name": "daily_food_rate",
                    "kind": "parameter",
                    "dtype": "Money",
                    "metadata": {
                        "proof": {
                            "atoms": [
                                {
                                    "path": "versions[0].formula",
                                    "kind": "parameter",
                                    "source": {
                                        "corpus_citation_path": "us-xx/manual/food",
                                        "excerpt": excerpt,
                                    },
                                }
                            ]
                        }
                    },
                    "versions": [{"effective_from": "2026-01-01", "formula": 9}],
                }
            ],
        },
        sort_keys=False,
        allow_unicode=True,
    )


ISSUE = (
    "Proof source evidence not found: rule `daily_food_rate` proof atom 0 "
    "`source.excerpt` does not appear in `us-xx/manual/food`."
)


def _repair(tmp_path, excerpt: str, source: str):
    rules_file = tmp_path / "food.yaml"
    rules_file.write_text(_module(excerpt, source=source))
    before = rules_file.read_bytes()
    repaired = _try_repair_generated_nonexact_proof_excerpts(rules_file, issues=[ISSUE])
    payload = yaml.safe_load(rules_file.read_text())
    stored = payload["rules"][0]["metadata"]["proof"]["atoms"][0]["source"]["excerpt"]
    return repaired, stored, before == rules_file.read_bytes()


def test_a_widening_is_not_stored(tmp_path):
    source = "Food - $9 a day or $3 per meal per person."
    repaired, stored, unchanged = _repair(tmp_path, "$9 a day", source)
    assert repaired == []
    assert stored == "$9 a day"
    assert unchanged


def test_another_span_is_not_stored(tmp_path):
    source = "Food - $9 a day or $3 per meal per person."
    repaired, stored, unchanged = _repair(
        tmp_path, "food costs nine dollars a day", source
    )
    assert repaired == []
    assert unchanged


def test_a_typographic_alignment_is_stored(tmp_path):
    source = (
        "Receives assistance pending SSI, disability- related Medicaid, or state aid."
    )
    excerpt = "disability-related Medicaid"
    repaired, stored, _ = _repair(tmp_path, excerpt, source)
    assert repaired == ["daily_food_rate[0]"]
    assert stored == "disability- related Medicaid"
    assert is_typographic_excerpt_alignment(excerpt, stored)


def test_a_ligature_alignment_is_stored(tmp_path):
    source = "FNS units with a speciﬁed person are subject to the net standard."
    repaired, stored, _ = _repair(tmp_path, "FNS units with a specified person", source)
    assert repaired == ["daily_food_rate[0]"]
    assert stored == "FNS units with a speciﬁed person"


def test_a_recased_first_letter_is_not_stored(tmp_path):
    source = "The boarder pays rent to the household."
    repaired, stored, unchanged = _repair(tmp_path, "Boarder pays rent", source)
    assert repaired == []
    assert stored == "Boarder pays rent"
    assert unchanged


# --- the refusal and its hint ------------------------------------------------


def test_refusal_names_the_nearest_exact_span():
    source = "Food - $9 a day or $3 per meal per person."
    content = _module("$9 a day", source=source)
    issues = find_rulespec_proof_issues(
        content, source_texts={"us-xx/manual/food": source}
    )
    (issue,) = [i for i in issues if "Proof source evidence not found" in str(i)]
    assert issue.check == CHECK_PROOF_EVIDENCE_NOT_FOUND.id
    assert f'"{source}"' in str(issue)
    assert "not re-anchored" in str(issue)
    # The message still starts as the repair's target pattern expects.
    assert str(issue).startswith(ISSUE[:-1])


def test_refusal_without_a_near_span_has_no_hint():
    source = "Food - $9 a day or $3 per meal per person."
    content = _module("vehicle mileage is reimbursed", source=source)
    issues = find_rulespec_proof_issues(
        content, source_texts={"us-xx/manual/food": source}
    )
    (issue,) = [i for i in issues if "Proof source evidence not found" in str(i)]
    assert "nearest exact span" not in str(issue)


def test_nearest_span_is_never_the_excerpt_itself():
    source = "Food - $9 a day or $3 per meal per person."
    assert (
        _nearest_exact_proof_excerpt(
            source_text=source,
            excerpt=source,
            citation_path="us-xx/manual/food",
        )
        is None
    )


def test_hint_fingerprint_is_unchanged():
    """The hint is message text only; the typed fields stay as before."""
    source = "Food - $9 a day or $3 per meal per person."
    content = _module("$9 a day", source=source)
    (issue,) = [
        i
        for i in find_rulespec_proof_issues(
            content, source_texts={"us-xx/manual/food": source}
        )
        if "Proof source evidence not found" in str(i)
    ]
    assert issue.expected == "excerpt present in us-xx/manual/food"
    assert issue.evidence == "$9 a day"
