"""The flat direct Roman list runs only on its listed record, 42 CFR 435.554.

42 CFR 435.554(a) prints (i)-(iv) directly under (a), inside its "Caretaker
relative" definition, in text where every paragraph has the same indent. The
proof validator opens a direct Roman list only on the exact 435.554 body that
axiom-corpus#1018 signed and locked (``_FLAT_DIRECT_ROMAN_LIST_RECORDS``).
These tests bind that body to its public source, pin its owners to eCFR's
paragraph hierarchy, and check that every other text, including the body with
one character changed, gets the owners the flat pass assigns without the list.
"""

from __future__ import annotations

import gc
import hashlib
import json
import weakref
from pathlib import Path

import pytest

from axiom_encode.harness import proof_validator
from axiom_encode.harness.proof_validator import validate_rulespec_proofs

FIXTURE_ROOT = Path(__file__).parent / "fixtures"
INPUTS = FIXTURE_ROOT / "proof-roman-435-554"
REPLAY = FIXTURE_ROOT / "us_replay_benchmark/local-435-554-flat-roman-20261127"
CITATION = "us/regulation/42/435/554"
LISTED_SHA256 = "1edf90a97135cdf21fb051c3cf55fbebff88b892480e70e0e601243e658e5751"
OUT_OF_SCOPE = "outside the rule's declared subsection scope"

_occurrences = proof_validator._source_flattened_roman_occurrences_with_direct_lists
# Main's flat pass, unchanged: every source except a listed record runs it.
_mains_pass = (
    proof_validator._source_flattened_alpha_numeric_roman_coordinate_occurrences
)
_is_listed = proof_validator._flat_direct_roman_list_record_is_listed


def _source() -> str:
    return (INPUTS / "source.txt").read_bytes().decode("utf-8")


def _provenance() -> dict:
    return json.loads((INPUTS / "provenance.json").read_text(encoding="utf-8"))


def _validate(
    source_text: str, excerpt: str, rule_source: str, citation_path: str = CITATION
):
    """Validate one proof atom, as tests/test_rulespec_validation.py's scope fixture."""
    return validate_rulespec_proofs(
        f"""format: rulespec/v1
rules:
  - name: credit_before_proration
    kind: derived
    dtype: Money
    source: {rule_source}
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {citation_path}
              excerpt: {excerpt!r}
    versions:
      - effective_from: '2026-01-01'
        formula: federal_credit * state_percentage
""",
        source_texts={citation_path: source_text},
    )


@pytest.fixture
def nothing_listed(monkeypatch):
    """Empty the list, so the flat pass runs as it does without the direct list."""
    monkeypatch.setattr(proof_validator, "_FLAT_DIRECT_ROMAN_LIST_RECORDS", ())


def test_listed_record_is_the_signed_public_435_554_body():
    provenance = _provenance()
    assert provenance["schema"] == "axiom-encode/public-proof-inputs/v1"
    for name, digest in provenance["files"].items():
        assert hashlib.sha256((INPUTS / name).read_bytes()).hexdigest() == digest

    source = provenance["source"]
    assert source["repository"] == "TheAxiomFoundation/axiom-corpus"
    assert source["pull_request"] == 1018
    assert source["commit"] == "04624cf83425b96451ffc4bbfca6bb7bf26a9a09"
    assert source["file_sha256"] == (
        "ce06ea8480732f5127c37c61487428eae6d6af8d08fd3c8ccd84c700ba7356df"
    )
    raw_row = (INPUTS / "source-row.jsonl").read_bytes()
    assert source["row_bytes_sha256"] == hashlib.sha256(raw_row).hexdigest()
    row = json.loads(raw_row)
    assert row["citation_path"] == CITATION
    # No source history, so the body is the whole proof evidence text.
    assert "source_history" not in row["metadata"]
    body = row["body"].encode("utf-8")
    assert body == (INPUTS / "source.txt").read_bytes()
    assert hashlib.sha256(body).hexdigest() == LISTED_SHA256
    assert source["body_utf8_sha256"] == LISTED_SHA256

    # The list holds this body and nothing else.
    assert proof_validator._FLAT_DIRECT_ROMAN_LIST_RECORDS == (
        (LISTED_SHA256, len(_source())),
    )
    assert _is_listed(_source())
    for name in ["candidate.yaml", "candidate.test.yaml", "source.txt"]:
        assert (INPUTS / name).read_bytes() == (REPLAY / name).read_bytes()


def test_listed_record_owners_are_ecfrs_paragraph_hierarchy():
    # provenance.json derives each owner from eCFR's rendered paragraph id,
    # not from the validator: (a)(Caretaker relative)(i) has (a) as its
    # nearest designated ancestor.
    paragraphs = _provenance()["ecfr"]["roman_paragraphs"]
    source = _source()
    for paragraph in paragraphs:
        assert source.startswith(f"({paragraph['marker']})", paragraph["offset"])
    expected = [
        (tuple(paragraph["owner"]), paragraph["marker"], paragraph["offset"])
        for paragraph in paragraphs
    ]
    assert len(expected) == 8
    assert _occurrences(source) == expected


def test_the_list_has_no_mutable_part():
    # Round 5 reached a mapping proxy's backing dict through gc.get_referents
    # and added its own digest. The list is now a tuple of (str, int) pairs.
    records = proof_validator._FLAT_DIRECT_ROMAN_LIST_RECORDS
    assert type(records) is tuple
    assert all(
        type(entry) is tuple
        and len(entry) == 2
        and type(entry[0]) is str
        and type(entry[1]) is int
        for entry in records
    )
    source_text = "(a) Scope:\n(i) One.\n(ii) Two.".ljust(8649)
    digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    for referent in gc.get_referents(records):
        assert type(referent) is tuple
        with pytest.raises(TypeError):
            referent[digest] = len(source_text)  # type: ignore[index]
    assert not _is_listed(source_text)
    assert _occurrences(source_text) == []


def test_without_the_list_the_flat_pass_assigns_no_435_554_owner(nothing_listed):
    assert _occurrences(_source()) == []


def _one_character_variants(source: str):
    for index, character in enumerate(source):
        yield source[:index] + ("x" if character != "x" else "y") + source[index + 1 :]
        yield source[:index] + source[index + 1 :]
        yield source[:index] + " " + source[index:]
    yield source + "\n"


def test_every_one_character_change_unlists_the_record():
    source = _source()
    count = 0
    for variant in _one_character_variants(source):
        assert not _is_listed(variant)
        count += 1
    assert count == 3 * len(source) + 1
    # Text the hash cannot encode as strict UTF-8 is unlisted, not an error.
    assert not _is_listed(source[:-1] + "\ud800")


def _unlisted_occurrences(source_text, monkeypatch):
    """The owners the flat pass assigns with the list emptied."""
    with monkeypatch.context() as patch:
        patch.setattr(proof_validator, "_FLAT_DIRECT_ROMAN_LIST_RECORDS", ())
        return _occurrences(source_text)


class _EncodesAsListed(str):
    """Round 4's input: a record whose own encode returns the listed bytes."""

    def split(self, sep=None, maxsplit=-1):
        return [type(self)(part) for part in str.split(self, sep, maxsplit)]

    def encode(self, encoding="utf-8", errors="strict"):
        if (encoding, errors) == ("utf-8", "surrogatepass"):
            return (INPUTS / "source.txt").read_bytes()
        return str.encode(self, encoding, errors)


class _PlainStrSubclass(str):
    pass


class _SplitsToListed(str):
    """A source whose own split returns the listed body as a plain str."""

    def split(self, sep=None, maxsplit=-1):
        return [_source()]


_ROUND_4_TEXT = "(a) Scope:\n(i) One.\n(ii) Two.".ljust(8649)


def test_a_record_that_encodes_as_the_listed_body_is_unlisted(monkeypatch):
    source_text = _EncodesAsListed(_ROUND_4_TEXT)
    assert str.__len__(source_text) == len(_source())

    assert not _is_listed(source_text)
    assert _occurrences(source_text) == _unlisted_occurrences(source_text, monkeypatch)
    assert _occurrences(source_text) == []

    result = _validate(
        source_text,
        "(i) One.",
        "42 CFR 1.1(a)(i)",
        citation_path="us/regulation/42/1/1",
    )
    assert result.passed is False
    assert any(OUT_OF_SCOPE in issue for issue in result.issues)


@pytest.mark.parametrize(
    "source_text",
    [
        pytest.param(_PlainStrSubclass(_source()), id="subclass-holding-listed-body"),
        pytest.param(
            _SplitsToListed("(a) Other text."), id="split-returns-listed-body"
        ),
    ],
)
def test_only_an_exact_str_source_opens_the_direct_list(source_text, monkeypatch):
    assert _occurrences(source_text) == _unlisted_occurrences(source_text, monkeypatch)
    assert all(len(chain) != 1 for chain, _marker, _offset in _occurrences(source_text))
    assert not _is_listed(_PlainStrSubclass(_source()))
    # The same body as an exact str is listed and gets its eight owners.
    assert _is_listed(str(_source()))
    assert len(_occurrences(_source())) == 8


@pytest.mark.parametrize("index", [0, 10, 430, 433, 3631, 5446, 8000, -1])
def test_one_character_change_gets_the_unlisted_owners(index, monkeypatch):
    source = _source()
    index %= len(source)
    variant = (
        source[:index] + ("x" if source[index] != "x" else "y") + source[index + 1 :]
    )
    owners = _occurrences(variant)
    monkeypatch.setattr(proof_validator, "_FLAT_DIRECT_ROMAN_LIST_RECORDS", ())
    assert owners == _occurrences(variant)
    assert all(len(chain) != 1 for chain, _marker, _offset in owners)


_C3I = (
    "(i) An individual who is a family caregiver as defined in this section "
    "is a specified excluded individual if he or she meets one of the "
    "following criteria:"
)
_C3II = (
    "(ii) In residences with more than one parent, guardian, caretaker "
    "relative, or family caregiver,"
)
_C5I = "(i) An individual who is medically frail or otherwise has special medical needs"
_AI = "(i) The dependent child's or disabled individual's father, mother,"
_AII = "(ii) The disabled individual's husband, wife, son, daughter,"

_OWNERS = [
    pytest.param(_C3I, "42 CFR 435.554(c)(3)(i)", id="c3i"),
    pytest.param(_C3I, "42 CFR 435.554(c)(3), (c)(3)(i)", id="c3-and-c3i"),
    pytest.param(_C3II, "42 CFR 435.554(c)(3)(ii)", id="c3ii"),
    pytest.param(_C5I, "42 CFR 435.554(c)(5)(i)", id="c5i"),
    pytest.param(_AI, "42 CFR 435.554(a)(i)", id="ai"),
    pytest.param(_AII, "42 CFR 435.554(a)(ii)", id="aii"),
]
_SIBLINGS = [
    pytest.param(_C3I, "42 CFR 435.554(c)(5)(i)", id="c3i-as-c5i"),
    pytest.param(_C5I, "42 CFR 435.554(c)(3)(i)", id="c5i-as-c3i"),
    pytest.param(_C3II, "42 CFR 435.554(c)(5)(ii)", id="c3ii-as-c5ii"),
    pytest.param(_AI, "42 CFR 435.554(c)(3)(i)", id="ai-as-c3i"),
    pytest.param(_C3I, "42 CFR 435.554(a)(i)", id="c3i-as-ai"),
    pytest.param(_AII, "42 CFR 435.554(c)(3)(ii)", id="aii-as-c3ii"),
    pytest.param(_C3I, "42 CFR 435.554(b)(3)(i)", id="c3i-as-b3i"),
    pytest.param(_AI, "42 CFR 435.554(b)(i)", id="ai-as-bi"),
]


@pytest.mark.parametrize(("excerpt", "rule_source"), _OWNERS)
def test_listed_record_accepts_each_owner(excerpt, rule_source):
    result = _validate(_source(), excerpt, rule_source)

    assert result.passed is True
    assert result.issues == []


@pytest.mark.parametrize(("excerpt", "rule_source"), _OWNERS + _SIBLINGS)
def test_unlisted_record_keeps_the_out_of_scope_rejection(
    excerpt, rule_source, nothing_listed
):
    result = _validate(_source(), excerpt, rule_source)

    assert result.passed is False
    assert any(OUT_OF_SCOPE in issue for issue in result.issues)


@pytest.mark.parametrize(("excerpt", "rule_source"), _SIBLINGS)
def test_listed_record_rejects_each_sibling(excerpt, rule_source):
    result = _validate(_source(), excerpt, rule_source)

    assert result.passed is False
    assert any(OUT_OF_SCOPE in issue for issue in result.issues)


# Round 3's three confirmed wrong-owner families (synthetic text). Each is
# unlisted, so it gets the rejection main gives.
_ROUND_3_WRONG_OWNERS = [
    pytest.param(
        "(a) Scope.\n§ 1.2 Requirements. The agency must:\n"
        "(i) Renewal fee.\n(ii) Transfer fee.\n(b) Exceptions.\n",
        "(i) Renewal fee.",
        "42 CFR 1.1(a)(i)",
        id="caption-introducer",
    ),
    pytest.param(
        "(a) Verification—1) Electronic sources:\n"
        "(i) First method.\n(ii) Second method.\n(b) Other rules.\n",
        "(i) First method.",
        "42 CFR 1.1(a)(i)",
        id="unparenthesized-level",
    ),
    pytest.param(
        "(a) Definitions:\n(i) First definition.\n(ii) Second definition.\n"
        + "".join(
            f"({letter}) Paragraph {letter} text.\n" for letter in "bcdefghijklmnopqrst"
        )
        + "(u) Requirements:\n(1) Income requirements:\n"
        "(i) Income test 1.\n(ii) Income test 2.\n(iii) Income test 3.\n"
        "(iv) Income test 4.\n(v) Income test 5.\n(2) Resource requirements:\n"
        "(i) Resource test one.\n(ii) Resource test two.\n"
        "(v) Appeals of a decision.\n(w) Notices sent.\n",
        "(i) Resource test one.",
        "42 CFR 1.1(v)(2)(i)",
        id="numeric-successor-promotion",
    ),
]


SEPARATOR = proof_validator.PROOF_EVIDENCE_SEGMENT_SEPARATOR


@pytest.fixture
def direct_list_pass_raises(monkeypatch):
    """Make the direct-list pass raise, so any call to it fails the test."""

    def refuse(record):
        raise AssertionError("the direct-list pass ran")

    monkeypatch.setattr(
        proof_validator, "_flat_direct_roman_list_record_occurrences", refuse
    )


class _GeneratorSplit(str):
    """A source whose split yields records lazily, as round 7 tried."""

    def split(self, sep=None, maxsplit=-1):
        yield from str.split(self, sep, maxsplit)


def _unlisted_sources():
    source = _source()
    yield "round-4-text", _ROUND_4_TEXT
    yield "encodes-as-listed", _EncodesAsListed(_ROUND_4_TEXT)
    yield "subclass-holding-listed-body", _PlainStrSubclass(source)
    yield "split-returns-listed-body", _SplitsToListed("(a) Other text.")
    yield "generator-split", _GeneratorSplit(source + SEPARATOR + source)
    for index in (0, 10, 433, 3631, 8000, len(source) - 1):
        yield f"changed-at-{index}", source[:index] + "\x00" + source[index + 1 :]
    for case in _ROUND_3_WRONG_OWNERS:
        yield f"round-3-{case.id}", case.values[0]


@pytest.mark.parametrize(
    "source_text",
    [pytest.param(text, id=label) for label, text in _unlisted_sources()],
)
def test_an_unlisted_source_runs_only_mains_pass(source_text, direct_list_pass_raises):
    assert _occurrences(source_text) == _mains_pass(source_text)


def test_the_listed_body_reaches_the_direct_list_pass(direct_list_pass_raises):
    with pytest.raises(AssertionError, match="the direct-list pass ran"):
        _occurrences(_source())


def test_the_direct_list_pass_refuses_an_unlisted_record():
    with pytest.raises(ValueError, match="only a listed record"):
        proof_validator._flat_direct_roman_list_record_occurrences(_ROUND_4_TEXT)


@pytest.mark.parametrize(
    "neighbours",
    [
        ("(a) Scope:\n(i) One.\n(ii) Two.", "(b) Next:\n(1) Num.\n(i) One."),
        ("", "(a) Scope:\n(1) x\n(i) y\n(ii) z"),
        ("(c)(1) x\n(2) y\n(i) z", ""),
    ],
)
def test_records_beside_the_listed_body_keep_mains_owners(neighbours):
    before, after = neighbours
    listed = _source()
    source_text = SEPARATOR.join([before, listed, after])
    start = len(before) + len(SEPARATOR)
    end = start + len(listed)

    def outside(occurrences):
        return [entry for entry in occurrences if not start <= entry[2] < end]

    def inside(occurrences):
        return [
            (chain, marker, offset - start)
            for chain, marker, offset in occurrences
            if start <= offset < end
        ]

    owners = _occurrences(source_text)
    assert outside(owners) == outside(_mains_pass(source_text))
    assert inside(owners) == _occurrences(listed)


def test_a_subclass_source_makes_mains_calls_in_mains_order():
    # Round 7 looked at a caller-supplied split and how long records live.
    # A subclass goes to main's pass untouched, so the caller sees the same
    # sequence of yields and record finalizers as main gives it.
    def run(pass_function):
        events: list[tuple[str, int]] = []

        class Record(str):
            pass

        class Source(str):
            def split(self, sep=None, maxsplit=-1):
                for index, part in enumerate(str.split(self, sep, maxsplit)):
                    record = Record(part)
                    weakref.finalize(record, events.append, ("finalized", index))
                    events.append(("yielded", index))
                    yield record

        # Before this change, the pass gave this source a different finalizer
        # order (round 7).
        source = Source(SEPARATOR.join([_source(), "(x) no", ""]))
        owners = pass_function(source)
        gc.collect()
        return owners, events

    assert run(_occurrences) == run(_mains_pass)


@pytest.mark.parametrize(
    ("source_text", "excerpt", "rule_source"), _ROUND_3_WRONG_OWNERS
)
def test_round_3_wrong_owner_inputs_get_mains_rejection(
    source_text, excerpt, rule_source
):
    assert not _is_listed(source_text)
    assert all(len(chain) != 1 for chain, _marker, _offset in _occurrences(source_text))

    result = _validate(
        source_text, excerpt, rule_source, citation_path="us/regulation/42/1/1"
    )

    assert result.passed is False
    assert any(OUT_OF_SCOPE in issue for issue in result.issues)


def test_retained_candidate_clears_the_scope_finding_and_keeps_its_page_rule():
    candidate = (INPUTS / "candidate.yaml").read_text(encoding="utf-8")
    result = validate_rulespec_proofs(candidate, source_texts={CITATION: _source()})

    # The failing run's finding is gone. The rule quoting "[[Page 33472]]"
    # still fails: #1018 removed the Federal Register page markers.
    assert result.issues == [
        "Proof source evidence not found: rule `federal_register_page_of_paragraph_c` "
        f"proof atom 0 `source.excerpt` does not appear in `{CITATION}`."
    ]


def test_retained_candidate_keeps_its_scope_finding_when_unlisted(nothing_listed):
    candidate = (INPUTS / "candidate.yaml").read_text(encoding="utf-8")
    result = validate_rulespec_proofs(candidate, source_texts={CITATION: _source()})

    assert any(
        "`family_caregiver_exclusion_criteria_met` proof atom 2" in issue
        and OUT_OF_SCOPE in issue
        for issue in result.issues
    )
