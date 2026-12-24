"""42 U.S.C. 1396a(xx) reads with U.S. Code subclause, item and subitem levels.

U.S. Code outlines run subsection (a), paragraph (1), subparagraph (A), clause
(i), subclause (I), item (aa) and subitem (AA). The CFR-style levels read (I)
as the letter after (H), (cc) as roman 200 and (aa) as no label, so the
subclauses of 42 U.S.C. 1396a(xx)(3)(A)(i) became phantom subparagraphs and
its items disappeared into the subclause text.

``recognize_source_structure`` opens the three U.S. Code levels only for a
record listed in ``_US_CODE_OUTLINE_RECORDS``: the signed 1396a(xx) body that
TheAxiomFoundation/axiom-corpus#1017 locked, under its own citation path. These
tests pin that body's reading to the identifiers of the Office of the Law
Revision Counsel (OLRC), and check that every other recognizer call,
including one with one character changed or another citation, reads as it
does with no record listed. With the list empty, the gate falls through to
the line main runs, so that is main's reading. The tests compare against this
module with the list emptied, not against an older commit, so they need no
repository history.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import cli
from axiom_encode.harness import coverage_index, validator_pipeline
from axiom_encode.harness import source_completeness as completeness_module
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

_FIXTURES = Path(__file__).parent / "fixtures/source_completeness"
_CITATION = "us/statute/42/1396a"
_XX_CITATION = "us/statute/42/1396a/xx"
# The signed body: us/statute/42/1396a/xx in axiom-corpus version
# 2026-06-29-pl-119-21-medicaid-community-engagement-r2026-07-15-self-contained-
# r2026-11-26-line-structure, as its lock on axiom-corpus main records it.
_XX_SHA256 = "960a127405906a059cc725ff853780b2a13c385d8c4bc7f0279f2a70afd17dae"
_XX_LENGTH = 18643
# SHA-256 of the JSON list of [path, kind, label, start, end] for every branch
# of the signed body's reading, in order.
_XX_READING_SHA256 = "a51fe91e46b1c28ac32f0dfe9cf4110c6a626267067da988ef7baf3702319e77"
# The fixture this change replaced: the body with the (xx) heading line, spaces
# inside six defined-term quotes and a closing quote at the end.
_OLD_FIXTURE_SHA256 = "04607aaab8daf05695d3d6354b015e51e4fc4be32943f669ea837faaa41828e8"
_OLD_FIXTURE_HEADING = (
    "(xx) Community Engagement Requirement for Applicable Individuals.—\n"
)
_OLD_FIXTURE_SPACED_TERMS = (
    "applicable individual",
    "specified excluded individual",
    "educational program",
    "State",
    "work program",
)

_is_listed = completeness_module._us_code_outline_record_is_listed


def _signed_body() -> str:
    return (_FIXTURES / "usc_42_1396a_xx_body.txt").read_bytes().decode("utf-8")


def _olrc_paths() -> list[str]:
    return (_FIXTURES / "usc_42_1396a_xx_olrc_paths.txt").read_text().split()


def _old_fixture() -> str:
    body = _signed_body()
    for term in _OLD_FIXTURE_SPACED_TERMS:
        body = body.replace(f"‘{term}’", f"‘ {term} ’")
    return f"{_OLD_FIXTURE_HEADING}{body}”\n"


def _record(text: str, citation: str) -> tuple[str, str, int]:
    """The list entry that would open the U.S. Code levels for ``text``."""
    text = text.strip()
    return (
        citation,
        hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest(),
        len(text),
    )


@contextlib.contextmanager
def _listing(*records: tuple[str, str, int]):
    """Replace ``_US_CODE_OUTLINE_RECORDS``; with no argument, list nothing."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(completeness_module, "_US_CODE_OUTLINE_RECORDS", records)
        yield


def _branch_key(branch) -> tuple:
    return (
        branch.path,
        branch.kind,
        branch.label,
        branch.text,
        branch.start,
        branch.end,
        branch.structural_numeric_spans,
        branch.computation_chapeaux,
        branch.required_principal_output,
        branch.display_path,
    )


def _span_key(branch) -> tuple:
    return (branch.path, branch.kind, branch.label, branch.start, branch.end)


def _reading(text: str, citation: str) -> list[tuple]:
    return [
        _branch_key(branch)
        for branch in completeness_module.recognize_source_structure(
            text, corpus_citation_path=citation
        )
    ]


def _markers(text: str) -> list[tuple]:
    return [
        (marker.start, marker.path, marker.kind, marker.label)
        for marker in completeness_module._qualified_parenthesized_legal_outline_markers(
            text
        )
    ]


def _paths(text: str, citation: str = _XX_CITATION) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in completeness_module.recognize_source_structure(
            text, corpus_citation_path=citation
        )
        if branch.kind in {"paragraph", "letter"}
    ]


def _assert_unlisted_reading(text: str, citation: str) -> None:
    """``text`` is not listed and reads as it does with no record listed."""
    assert not _is_listed(text, citation)
    reading = _reading(text, citation)
    with _listing():
        assert _reading(text, citation) == reading


@pytest.fixture(autouse=True)
def _without_the_strict_reader(monkeypatch):
    """Compare the listed reading with the general reader's alone.

    In production ``strict_statute_outline`` also reads some of these texts,
    such as near misses of the signed body, and gives them the U.S. Code levels.
    So "unlisted" here means the general reader's result, not production's.
    tests/test_strict_statute_outline.py covers the strict reader.
    """

    monkeypatch.setattr(
        completeness_module, "strict_statute_outline", lambda *_args: ()
    )


# --- the listed record ------------------------------------------------------


def test_the_list_holds_the_signed_1396a_xx_body_and_nothing_else():
    raw = (_FIXTURES / "usc_42_1396a_xx_body.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _XX_SHA256
    body = raw.decode("utf-8")
    # The resolver hands the row body over as it is, and the complete-source
    # analysis strips it, which leaves this body unchanged.
    assert body.strip() == body
    assert len(body) == _XX_LENGTH
    assert body.count("\n") == 110
    assert "\r" not in body
    assert completeness_module._US_CODE_OUTLINE_RECORDS == (
        (_XX_CITATION, _XX_SHA256, _XX_LENGTH),
    )
    assert _record(body, _XX_CITATION) == (_XX_CITATION, _XX_SHA256, _XX_LENGTH)
    assert _is_listed(body, _XX_CITATION)


def test_the_list_has_no_mutable_part():
    records = completeness_module._US_CODE_OUTLINE_RECORDS
    assert type(records) is tuple
    assert all(
        type(entry) is tuple and tuple(map(type, entry)) == (str, str, int)
        for entry in records
    )
    for referent in gc.get_referents(records):
        assert type(referent) is tuple


# 42 U.S.C. 1396a(xx) as Pub. L. 119-21 inserted it, one line per provision,
# and the lower-cased identifiers that the OLRC gives each provision of the
# codified subsection (release 119-100), in document order.
def test_signed_body_parses_to_the_olrc_outline():
    paths = _paths(_signed_body())

    assert paths == _olrc_paths()
    assert len(paths) == 111
    assert "3/b/ii/ii/bb" in paths
    assert [sum(path.count("/") == depth for path in paths) for depth in range(6)] == [
        11,
        25,
        30,
        24,
        19,
        2,
    ]


def test_signed_body_files_subclauses_items_and_subitems():
    branches = completeness_module.recognize_source_structure(
        _signed_body(), corpus_citation_path=_XX_CITATION
    )

    assert [
        ("/".join(branch.path), branch.label, branch.start, branch.end)
        for branch in branches
        if branch.path[:1] == ("3",)
    ] == [
        ("3", "(3)", 2990, 5878),
        ("3/a", "(A)", 3007, 3795),
        ("3/a/i", "(i)", 3274, 3658),
        ("3/a/i/i", "(I)", 3325, 3406),
        ("3/a/i/ii", "(II)", 3406, 3658),
        ("3/a/i/ii/aa", "(aa)", 3416, 3442),
        ("3/a/i/ii/bb", "(bb)", 3442, 3572),
        ("3/a/i/ii/cc", "(cc)", 3572, 3658),
        ("3/a/ii", "(ii)", 3658, 3795),
        ("3/b", "(B)", 3795, 5878),
        ("3/b/i", "(i)", 3851, 4437),
        ("3/b/ii", "(ii)", 4437, 5878),
        ("3/b/ii/i", "(I)", 4628, 5009),
        ("3/b/ii/ii", "(II)", 5009, 5575),
        ("3/b/ii/ii/aa", "(aa)", 5092, 5286),
        ("3/b/ii/ii/bb", "(bb)", 5286, 5575),
        ("3/b/ii/ii/bb/aa", "(AA)", 5506, 5525),
        ("3/b/ii/ii/bb/bb", "(BB)", 5525, 5575),
        ("3/b/ii/iii", "(III)", 5575, 5878),
    ]


def test_signed_body_spans_nest_and_cover_what_the_unlisted_reading_covers():
    body = _signed_body()
    listed = completeness_module.recognize_source_structure(
        body, corpus_citation_path=_XX_CITATION
    )
    with _listing():
        unlisted = completeness_module.recognize_source_structure(
            body, corpus_citation_path=_XX_CITATION
        )

    reading = [["/".join(branch.path), *_span_key(branch)[1:]] for branch in listed]
    assert hashlib.sha256(json.dumps(reading).encode()).hexdigest() == (
        _XX_READING_SHA256
    )
    by_path = {branch.path: branch for branch in listed}
    # No path has two owners, so the shared-path check never runs on this body.
    assert len(by_path) == len(listed) == 111
    for index, branch in enumerate(listed):
        assert branch.text == body[branch.start : branch.end].strip()
        if len(branch.path) > 1:
            parent = by_path[branch.path[:-1]]
            assert parent.start <= branch.start < branch.end <= parent.end
        # A provision runs to the next provision at its own level or above.
        assert branch.end == next(
            (
                later.start
                for later in listed[index + 1 :]
                if len(later.path) <= len(branch.path)
            ),
            len(body),
        )
    # An owner both readings share, by (path, start, kind, label), covers at
    # least what it covers unlisted: clauses grow over the subclauses they hold.
    unlisted_ends = {_span_key(branch)[:4]: branch.end for branch in unlisted}
    shared = [
        (branch.end, unlisted_ends[_span_key(branch)[:4]])
        for branch in listed
        if _span_key(branch)[:4] in unlisted_ends
    ]
    assert len(shared) == 63
    assert all(end >= unlisted_end for end, unlisted_end in shared)
    assert sum(end > unlisted_end for end, unlisted_end in shared) == 12


def test_signed_body_opens_the_levels_on_the_complete_source_path(monkeypatch):
    # `axiom-encode validate --require-complete-source-unit` hands the resolved
    # row body to analyze_complete_source_unit, which strips it and recognizes
    # its structure. The U.S. Code reading must be the one that runs there.
    seen: list[tuple[str, int, int]] = []
    readings = completeness_module._us_code_outline_readings

    @functools.wraps(readings)
    def recording(source_text):
        legacy, enhanced = readings(source_text)
        seen.append((source_text, len(legacy), len(enhanced)))
        return legacy, enhanced

    monkeypatch.setattr(completeness_module, "_us_code_outline_readings", recording)
    body = _signed_body()
    candidate = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {_XX_CITATION}
rules:
  - name: monthly_activity_hours_requirement
    kind: parameter
    dtype: Decimal
    source: 42 USC 1396a(xx)(2)(A)
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: amount
            source:
              corpus_citation_path: {_XX_CITATION}
              excerpt: not less than 80 hours
    versions:
      - effective_from: '2026-12-31'
        formula: '80'
"""
    profile = _numeric_profile_for_citation_path(_XX_CITATION)
    bindings = completeness_module.collect_artifact_numeric_bindings(
        candidate, extract_named_scalars=extract_named_scalar_occurrences
    )
    completeness_module.analyze_complete_source_unit(
        candidate,
        body,
        corpus_citation_path=_XX_CITATION,
        test_cases=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )

    assert seen
    assert all(text == body for text, _legacy, _enhanced in seen)
    assert {(legacy, enhanced) for _text, legacy, enhanced in seen} == {(93, 111)}


def test_with_no_record_listed_the_signed_body_misses_the_olrc_outline():
    # Unlisted, the subclauses become phantom subparagraphs, so the list
    # matters. If this starts to fail, the unlisted reading has learned these
    # levels and the record can leave the list.
    body = _signed_body()
    with _listing():
        assert not _is_listed(body, _XX_CITATION)
        unlisted_paths = _paths(body)
    assert unlisted_paths != _olrc_paths()
    assert len(unlisted_paths) == 93


# --- near misses read as they do with no record listed ------------------------


def _one_character_changes() -> list:
    body = _signed_body()
    changes = []
    for index in (0, 1, len(body) // 2, body.index("(aa)") + 1, len(body) - 1):
        replacement = "X" if body[index] != "X" else "Y"
        changes.append(
            pytest.param(
                body[:index] + replacement + body[index + 1 :],
                id=f"offset {index}",
            )
        )
    return changes


@pytest.mark.parametrize(
    "text",
    [
        *_one_character_changes(),
        pytest.param(_signed_body()[:-1], id="last character removed"),
        pytest.param(_signed_body().replace("\n", "\n\n", 1), id="blank line inside"),
        pytest.param(_signed_body().replace("\n", " ", 1), id="line break lost"),
        pytest.param(_signed_body().replace("\n", "\u2028"), id="line separators"),
        pytest.param("\ud800" + _signed_body()[1:], id="lone surrogate, same length"),
        pytest.param("\ud800", id="lone surrogate"),
        pytest.param(_old_fixture(), id="old fixture with its heading"),
        pytest.param(
            _old_fixture()[len(_OLD_FIXTURE_HEADING) :],
            id="old fixture without its heading",
        ),
    ],
)
def test_near_misses_read_as_with_no_record_listed(text):
    _assert_unlisted_reading(text, _XX_CITATION)
    assert _paths(text) != _olrc_paths()


@pytest.mark.parametrize("change", [-1, 1])
def test_a_record_needs_its_length_as_well_as_its_digest(change):
    body = _signed_body()
    citation, digest, length = _record(body, _XX_CITATION)
    with _listing((citation, digest, length + change)):
        _assert_unlisted_reading(body, _XX_CITATION)


def test_a_record_needs_its_own_citation_digest_and_length_together():
    body = _signed_body()
    citation, digest, length = _record(body, _XX_CITATION)
    other = _record("(a) Another text.", _CITATION)
    crossed = (
        (citation, digest, other[2]),
        (citation, other[1], length),
        (other[0], digest, length),
    )
    with _listing(*crossed):
        _assert_unlisted_reading(body, _XX_CITATION)
        _assert_unlisted_reading("(a) Another text.", _CITATION)


# --- one citation path ------------------------------------------------------
#
# The levels open for the record's own citation path. A reader that rebuilds
# the record's text from another source names another path, or none.
_IRS_CITATION = "us/guidance/irs/rev-proc-2026-01"
_MANUAL_CITATION = "us/manual/synthetic/foo"


@pytest.mark.parametrize(
    "citation",
    [
        "",
        _CITATION,
        _IRS_CITATION,
        _MANUAL_CITATION,
        "us/regulation/42/435/558",
        "us/statute/42/1396a/xx/3",
        "us/statute/42/1396a/xx/",
        "/us/statute/42/1396a/xx",
        "us/statute/42/1396A/XX",
        "us/statute/42/1396a/xx ",
        "us:statutes/42/1396a/xx",
    ],
)
def test_the_signed_body_under_another_citation_reads_as_unlisted(citation):
    _assert_unlisted_reading(_signed_body(), citation)
    assert len(_reading(_signed_body(), citation)) == 93


def test_a_citation_that_is_not_an_exact_str_opens_nothing():
    class Text(str):
        pass

    assert not _is_listed(_signed_body(), Text(_XX_CITATION))
    assert not _is_listed(_signed_body(), None)  # type: ignore[arg-type]


def test_a_call_without_a_citation_reads_the_signed_body_as_unlisted():
    branches = completeness_module.recognize_source_structure(_signed_body())
    assert len(branches) == 93
    assert len(_markers(_signed_body())) == 93


def _flattened_line_breaks() -> list[str]:
    """The signed body with one line break the IRS reader restores, as a space."""
    body = _signed_body()
    paragraph = completeness_module._IRS_REVENUE_PROCEDURE_PARAGRAPH
    texts = []
    for offset in (index for index, char in enumerate(body) if char == "\n"):
        text = f"{body[:offset]} {body[offset + 1 :]}"
        if any(m.start("marker") - 1 == offset for m in paragraph.finditer(text)):
            texts.append(text)
    return texts


def test_an_irs_text_is_not_rebuilt_into_the_listed_record(monkeypatch):
    texts = _flattened_line_breaks()
    assert len(texts) == 10
    body = _signed_body()
    read = []
    recognize = completeness_module.recognize_source_structure

    def record(text, *, corpus_citation_path=""):
        read.append((text, corpus_citation_path))
        return recognize(text, corpus_citation_path=corpus_citation_path)

    monkeypatch.setattr(completeness_module, "recognize_source_structure", record)
    for text in texts:
        read.clear()
        assert len(_reading(text, _IRS_CITATION)) == 93
        # The reader did rebuild the listed text, so the citation decides.
        assert read == [(text, _IRS_CITATION), (body, "")]
        _assert_unlisted_reading(text, _IRS_CITATION)
        _assert_unlisted_reading(text, _XX_CITATION)


@pytest.mark.parametrize("padding", ["", "\n", "\r\n ", "\n\n"])
def test_manual_advice_does_not_open_the_levels(padding, monkeypatch):
    text = f"{padding}{_signed_body()}{padding}"
    read = []
    recognize = completeness_module.recognize_source_structure

    def record(body, *, corpus_citation_path=""):
        branches = recognize(body, corpus_citation_path=corpus_citation_path)
        read.append((body, len(branches)))
        return branches

    monkeypatch.setattr(completeness_module, "recognize_source_structure", record)

    def advice():
        return completeness_module.manual_outcome_exception_advice(
            text, corpus_citation_path=_MANUAL_CITATION
        )

    advised = advice()
    # The advice did strip the text to the listed one, so the citation decides.
    assert read == [(_signed_body(), 93)]
    assert len(advised) == 9
    with _listing():
        assert advice() == advised


def test_the_editorial_check_reads_no_listed_record(monkeypatch):
    body = _signed_body()
    read = []
    markers_of = validator_pipeline._qualified_parenthesized_legal_outline_markers

    def record(outline):
        markers = markers_of(outline)
        read.append((outline, len(markers)))
        return markers

    monkeypatch.setattr(
        validator_pipeline, "_qualified_parenthesized_legal_outline_markers", record
    )
    # The body prints "(13)" once, so the check reads the outline.
    for text in (body, body.replace("State", "<i>State</i>", 1)):
        validator_pipeline._source_scope_is_editorial_omission(text, ("13",))
    assert read == [(body, 93), (body, 93)]


# --- one stored body, every reader ------------------------------------------
#
# The validator strips the stored body. The generation workspace writes it with
# "\n" newlines, and the prompt's coverage index and the deferred-output repair
# read the workspace file. All of them have to read the same provisions: each
# spelling is read as the signed text, and the branches are placed back on it.
_SPELLINGS = {
    "as signed": lambda body: body,
    "trailing newline": lambda body: f"{body}\n",
    "blank edges": lambda body: f"\n\n  {body} \n\t\n",
    "CRLF": lambda body: body.replace("\n", "\r\n"),
    "CRLF and blank edges": lambda body: "\r\n{}\r\n".format(
        body.replace("\n", "\r\n")
    ),
    "mixed newlines": lambda body: body.replace("\n", "\r\n", 40),
    "one bare CR": lambda body: body.replace("\n", "\r", 1),
    "bare CR": lambda body: body.replace("\n", "\r"),
    "bare CR and CRLF": lambda body: body.replace("\n", "\r", 30).replace(
        "\n", "\r\n", 30
    ),
    "leading no-break space": lambda body: f"\u00a0{body}",
    "Unicode blank edges": lambda body: f"\u2003\n\u00a0{body}\u3000\r\u2029",
}


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _provisions(text: str) -> list[tuple]:
    return [
        (branch.path, branch.kind, branch.label, _lf(branch.text))
        for branch in completeness_module.recognize_source_structure(
            text, corpus_citation_path=_XX_CITATION
        )
    ]


def _workspace_text(stored: str) -> str:
    return _lf(stored)


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_every_reader_of_the_stored_body_reads_the_olrc_provisions(spelling):
    stored = _SPELLINGS[spelling](_signed_body())
    expected = _provisions(_signed_body())
    assert ["/".join(path) for path, *_ in expected] == _olrc_paths()
    for text in (stored, stored.strip(), _workspace_text(stored)):
        assert _is_listed(text, _XX_CITATION)
        assert _provisions(text) == expected
        for branch in completeness_module.recognize_source_structure(
            text, corpus_citation_path=_XX_CITATION
        ):
            assert branch.text == text[branch.start : branch.end].strip()


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_the_repair_reads_the_provisions_the_validator_reads(spelling, tmp_path):
    stored = _SPELLINGS[spelling](_signed_body())
    # The repair reads the file with universal newlines whatever it holds.
    for name, text in (("raw", stored), ("workspace", _workspace_text(stored))):
        source = tmp_path / f"{name}.txt"
        source.write_bytes(text.encode("utf-8"))
        manifest = tmp_path / f"{name}.json"
        manifest.write_text(json.dumps({"source_text_file": str(source)}))
        read = cli._read_eval_source_text(str(manifest))
        assert read == _workspace_text(stored)
        assert _provisions(read) == _provisions(stored.strip())


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_deferred_output_repair_passes_the_citation_to_the_recognizer(
    spelling, tmp_path, monkeypatch
):
    stored = _SPELLINGS[spelling](_signed_body())
    source = tmp_path / "source.txt"
    source.write_bytes(stored.encode("utf-8"))
    manifest = tmp_path / "context.json"
    manifest.write_text(json.dumps({"source_text_file": source.name}))

    # Supply the metadata the repair reads without generating a rules file.
    output = tmp_path / "output"
    output.touch()
    result = SimpleNamespace(output_file=output, context_manifest_file=manifest)
    payload = {
        "rules": [object()],
        "module": {"source_verification": {"corpus_citation_path": _XX_CITATION}},
    }
    monkeypatch.setattr(cli.yaml, "safe_load", lambda _: payload)

    class OutlineRead(Exception):
        """Stop the repair before it proposes or writes any deferrals."""

    def check_outline(source_text, *, corpus_citation_path=""):
        assert corpus_citation_path == _XX_CITATION
        assert source_text == _lf(stored)
        branches = completeness_module.recognize_source_structure(
            source_text, corpus_citation_path=corpus_citation_path
        )
        assert len(branches) == 111
        assert ["/".join(branch.path) for branch in branches] == _olrc_paths()
        raise OutlineRead

    monkeypatch.setattr(cli, "recognize_source_structure", check_outline)
    with pytest.raises(OutlineRead):
        cli._try_repair_generated_mixed_missing_deferred_outputs_for_apply(
            result,
            output_root=tmp_path,
            policy_repo_path=tmp_path,
            issues=[
                "Source sub-paragraph coverage missing: 42 USC 1396a(xx)(1) "
                "('In general') has no rule citing it and no entry in module.deferred_outputs."
            ],
        )


def test_the_coverage_index_reads_the_provisions_the_validator_reads():
    def coordinates(text: str) -> str:
        return coverage_index.format_coverage_index(text, _XX_CITATION)

    listed = coordinates(_signed_body())
    with _listing():
        assert coordinates(_signed_body()) != listed
    crlf = _SPELLINGS["CRLF"](_signed_body())
    assert coordinates(_workspace_text(crlf)) == listed


def _index_previews(text: str) -> list[str]:
    index = coverage_index.format_coverage_index(text, _XX_CITATION)
    return [
        json.loads(line)["preview"]
        for line in index.splitlines()
        if line.startswith('{"span":')
    ]


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_the_coverage_index_lists_the_same_clauses_in_every_spelling(spelling):
    # Offsets move with the blank edges; the clauses do not.
    listed = _index_previews(_signed_body())
    assert listed
    stored = _SPELLINGS[spelling](_signed_body())
    assert _index_previews(_workspace_text(stored)) == listed
    assert _index_previews(stored.strip()) == listed


def test_a_listed_spelling_is_read_from_a_view_with_its_offsets():
    # The recognizer reads no outline after a bare "\r" or at a no-break
    # space, so reading these spellings as given gave other provisions.
    body = _signed_body()
    for spelling in sorted(_SPELLINGS):
        text = _SPELLINGS[spelling](body)
        view = completeness_module._us_code_outline_listed_view(text, _XX_CITATION)
        assert len(view) == len(text)
        assert _lf(view).strip() == _lf(text).strip() == body
        assert "\r" not in view.replace("\r\n", "")
        if spelling in ("one bare CR", "bare CR", "leading no-break space"):
            with _listing():
                unlisted = _reading(text, _XX_CITATION)
            assert _reading(text, _XX_CITATION) != unlisted
    assert completeness_module._us_code_outline_listed_view(body, "") is None


def _lf_offsets(text: str) -> list[int]:
    """The index in ``text`` of each character of ``_lf(text)``, then its length."""
    offsets = []
    index = 0
    while index < len(text):
        offsets.append(index)
        index += 2 if text.startswith("\r\n", index) else 1
    return [*offsets, len(text)]


@pytest.mark.parametrize("spelling", sorted(_SPELLINGS))
def test_each_spelling_reads_the_signed_offsets_moved_to_its_text(spelling):
    # Every branch starts and ends where the signed body's does, moved past the
    # leading edge and across each "\r\n"; a branch that runs to the end of
    # the signed body runs to the end of the spelling, trailing edge included.
    body = _signed_body()
    text = _SPELLINGS[spelling](body)
    lead = len(_lf(text)) - len(_lf(text).lstrip())
    offsets = _lf_offsets(text)
    expected = [
        (
            offsets[lead + branch.start],
            len(text) if branch.end == len(body) else offsets[lead + branch.end],
        )
        for branch in completeness_module.recognize_source_structure(
            body, corpus_citation_path=_XX_CITATION
        )
    ]
    read = completeness_module.recognize_source_structure(
        text, corpus_citation_path=_XX_CITATION
    )
    assert [(branch.start, branch.end) for branch in read] == expected
    assert any(end == len(text) for _start, end in expected)


_BOM = chr(0xFEFF)


def _analyze(
    text,
    citation: str = _XX_CITATION,
    *,
    extract=extract_typed_numeric_occurrences_from_text,
) -> None:
    completeness_module.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule: {}\nrules: []\n",
        text,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=extract,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=(),
        artifact_numeric_bindings=(),
    )


def _recognized_in_analysis(text, citation: str = _XX_CITATION) -> list:
    """Each text the analysis recognizes, with the paths it reads there."""
    read = []
    recognize = completeness_module.recognize_source_structure

    def record(source_text, *, corpus_citation_path=""):
        branches = recognize(source_text, corpus_citation_path=corpus_citation_path)
        read.append((source_text, ["/".join(branch.path) for branch in branches]))
        return branches

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(completeness_module, "recognize_source_structure", record)
        _analyze(text, citation)
    assert read
    return read


def _is_the_signed_body(text, citation) -> bool:
    """Exact strs naming 1396a(xx) and its signed body in some spelling."""
    if type(text) is not str or type(citation) is not str:
        return False
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _record(normalized, citation) == (_XX_CITATION, _XX_SHA256, _XX_LENGTH)


def _recognitions_in_analysis(text, citation=_XX_CITATION) -> list[tuple]:
    """Each recognizer call in the analysis of ``text`` under ``citation``.

    A call gives its text, its citation, whether they are the signed body
    under its citation (worked out here, apart from the record check), whether
    the record check lists them, and whether the recognizer reads them as it
    does with no record listed.
    """
    calls = []
    comparing = []
    recognize = completeness_module.recognize_source_structure

    def record(source_text, *, corpus_citation_path=""):
        branches = recognize(source_text, corpus_citation_path=corpus_citation_path)
        if not comparing:
            comparing.append(True)
            try:
                with _listing():
                    unlisted = recognize(
                        source_text, corpus_citation_path=corpus_citation_path
                    )
            finally:
                comparing.pop()
            calls.append(
                (
                    source_text,
                    corpus_citation_path,
                    _is_the_signed_body(source_text, corpus_citation_path),
                    _is_listed(source_text, corpus_citation_path),
                    [_branch_key(branch) for branch in branches]
                    == [_branch_key(branch) for branch in unlisted],
                )
            )
        return branches

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(completeness_module, "recognize_source_structure", record)
        _analyze(text, citation)
    assert calls
    return calls


class _Text(str):
    """A str subclass that overrides nothing."""


class _StripsToTheSignedBody(str):
    def strip(self, chars=None):
        return _signed_body()


class _StripsToASubclass(str):
    def strip(self, chars=None):
        return _Text(_signed_body())


# Inputs to the analysis, each with its citation.
_ANALYZED = {
    "the signed body": lambda: (_signed_body(), _XX_CITATION),
    "the signed body with blank edges": lambda: (f"\n{_signed_body()}\n", _XX_CITATION),
    "a subclass holding the signed body": lambda: (_Text(_signed_body()), _XX_CITATION),
    "a subclass whose strip returns the signed body": lambda: (
        _StripsToTheSignedBody("  synthetic text\n"),
        _XX_CITATION,
    ),
    "a subclass whose strip returns a subclass": lambda: (
        _StripsToASubclass("  synthetic text\n"),
        _XX_CITATION,
    ),
    "the signed body under a citation subclass": lambda: (
        _signed_body(),
        _Text(_XX_CITATION),
    ),
}


@pytest.mark.parametrize("name", sorted(_ANALYZED))
def test_in_an_analysis_only_a_listed_call_reads_differently(name):
    # The record check is the whole boundary: a recognizer call reads with the
    # U.S. Code levels when the check lists its text and citation, and as with
    # no record listed otherwise, whatever the analysis was given.
    calls = _recognitions_in_analysis(*_ANALYZED[name]())
    assert all(signed == listed for _text, _citation, signed, listed, _ in calls)
    assert all(listed != same for _text, _citation, _signed, listed, same in calls)


@pytest.mark.parametrize(
    "name",
    [
        "a subclass holding the signed body",
        "a subclass whose strip returns the signed body",
    ],
)
def test_an_analysis_reads_the_text_its_strip_returns(name):
    # The analysis strips its text as main does and recognizes what strip()
    # returns. str.strip returns an exact str, and so does this override; the
    # record check reads that text, so both get the listed reading of the
    # signed body, the text main also analyzes for them.
    calls = _recognitions_in_analysis(*_ANALYZED[name]())
    signed = [
        (listed, same)
        for text, citation, _signed, listed, same in calls
        if type(text) is str and text == _signed_body() and citation == _XX_CITATION
    ]
    assert signed
    assert all(listed and not same for listed, same in signed)


@pytest.mark.parametrize(
    "name",
    [
        "a subclass whose strip returns a subclass",
        "the signed body under a citation subclass",
    ],
)
def test_an_analysis_recognizes_a_subclass_it_passes_on_as_unlisted(name):
    # A text or citation that reaches the recognizer as a str subclass opens
    # nothing, as in a direct call (test_only_an_exact_str_opens_the_levels).
    calls = _recognitions_in_analysis(*_ANALYZED[name]())
    passed_on = [
        (listed, same)
        for text, citation, _signed, listed, same in calls
        if type(text) is not str or type(citation) is not str
    ]
    assert passed_on
    assert all(not listed and same for listed, same in passed_on)


def test_an_unlisted_analysis_prepares_a_str_subclass_as_main_does():
    # Main strips the text with the subclass's own strip(). Here it also drops
    # a byte order mark, so paragraph (1) starts a line.
    class Text(str):
        def strip(self, chars=None):
            return str.strip(self, chars).lstrip(_BOM)

    text = (
        f"{_BOM}(1) The State shall provide coverage.\n"
        "(2) The State shall report each year.\n"
    )
    citation = "us/statute/42/1396a/yy"

    read = _recognized_in_analysis(Text(text), citation)

    assert all(_BOM not in source_text for source_text, _paths in read)
    stripped = text.strip().lstrip(_BOM)
    paragraphs = [paths for source_text, paths in read if source_text == stripped]
    assert paragraphs
    assert all({"1", "2"} <= set(paths) for paths in paragraphs)
    # A built-in str keeps the mark, so (1) does not start a line.
    builtin = [
        paths
        for source_text, paths in _recognized_in_analysis(text, citation)
        if source_text == text.strip()
    ]
    assert builtin
    assert all("1" not in paths and "2" in paths for paths in builtin)


def test_old_fixture_is_the_replaced_file():
    old = _old_fixture()
    assert hashlib.sha256(old.encode("utf-8")).hexdigest() == _OLD_FIXTURE_SHA256
    assert old.count("\n") == 112
    assert not _is_listed(old, _XX_CITATION)


def test_only_an_exact_str_opens_the_levels():
    class Text(str):
        pass

    body = _signed_body()
    assert not _is_listed(Text(body), _XX_CITATION)
    assert not _is_listed(body.encode("utf-8"), _XX_CITATION)  # type: ignore[arg-type]
    reading = _reading(Text(body), _XX_CITATION)
    with _listing():
        assert _reading(Text(body), _XX_CITATION) == reading


# --- the shared-path check --------------------------------------------------
#
# Bare lists also claim coverage paths. When a path has two owners and the U.S.
# Code reading changes either one, a listed record keeps the earlier reading.
# Round 4 found that an owner can keep its path, start, kind and label yet
# cover less text: here (aa) and (bb) end both z/1 owners at "both".
_SHARED_PATH_SPAN = (
    "(a) First.\n(b) Second.\n(z) The following apply:\n1. First duty.\n"
    "(1) The agency must check the criteria in both\n(aa) and\n"
    "(bb) of the other section before approving.\n"
)
# Both readings give b/1 the same two owners, and the subclauses under (a)(1)
# are the only difference.
_SHARED_PATH_SAME = (
    "(a) First—\n(1) In general.—\n(A) Rule.\n(i) clause one—\n"
    "(I) subclause one—\n(aa) item a;\n(bb) item b;\n(II) subclause two.\n"
    "(B) Next subparagraph.\n(2) Next paragraph.\n(b) Second duty.\n"
    "1. File a form.\n(1) The agency shall approve.\n(c) Third.\n"
)
# The earlier reading gives z/1 three owners. The U.S. Code reading gives it the
# first two and moves the third under (aa).
_SHARED_PATH_OWNER_MOVED = (
    "(a) First.\n(b) Second.\n(z) The following apply:\n1. First duty.\n"
    "1. Second duty.\n2. Third duty.\n(aa) An item requires:\n"
    "1. Fourth duty.\n(bb) Another item.\n"
)
# Only the earlier reading gives z/1 two owners.
_PATH_SHARED_ONLY_EARLIER = (
    "(a) First.\n(b) Second.\n(z) The following apply:\n"
    "(aa) First duty requires:\n1. File a form.\n"
    "(bb) Second duty.\n(1) The agency shall approve.\n"
)


def test_a_listed_record_whose_shared_path_covers_less_keeps_the_earlier_reading():
    text = _SHARED_PATH_SPAN
    with _listing():
        unlisted = _reading(text, _CITATION)
    with _listing(_record(text, _CITATION)):
        assert _is_listed(text, _CITATION)
        legacy, enhanced = completeness_module._us_code_outline_readings(text)
        branches = {
            name: completeness_module._recognize_source_structure(
                text, sentence_markers=False, qualified_markers=markers
            )
            for name, markers in (("legacy", legacy), ("enhanced", enhanced))
        }
        listed = _reading(text, _CITATION)

    def z_1_owners(name: str) -> dict:
        return {
            _span_key(branch)[:4]: branch.end
            for branch in branches[name]
            if branch.path == ("z", "1")
        }

    # Both readings give z/1 the same two owners, but the U.S. Code reading
    # ends them earlier, so the owners alone do not tell the readings apart.
    assert len(z_1_owners("enhanced")) == 2
    assert z_1_owners("enhanced").keys() == z_1_owners("legacy").keys()
    assert all(
        z_1_owners("enhanced")[owner] < end
        for owner, end in z_1_owners("legacy").items()
    )
    assert [key[:3] + key[4:6] for key in listed] == [
        _span_key(branch) for branch in branches["legacy"]
    ]
    assert listed == unlisted


def test_a_listed_record_whose_shared_path_loses_an_owner_keeps_the_earlier_reading():
    text = _SHARED_PATH_OWNER_MOVED
    with _listing():
        unlisted = _reading(text, _CITATION)
    _legacy, enhanced = completeness_module._us_code_outline_readings(text)
    us_code = completeness_module._recognize_source_structure(
        text, sentence_markers=False, qualified_markers=enhanced
    )

    def z_1_owners(keys) -> list[tuple]:
        return [key for key in keys if key[0] == ("z", "1")]

    earlier = z_1_owners(key[:3] + key[4:6] for key in unlisted)
    # The two owners left are owners of the earlier reading, so checking each
    # one alone would miss the third.
    assert z_1_owners(map(_span_key, us_code)) == earlier[:2]
    assert len(earlier) == 3
    with _listing(_record(text, _CITATION)):
        assert _is_listed(text, _CITATION)
        assert _reading(text, _CITATION) == unlisted


def test_a_shared_path_whose_owners_agree_keeps_the_us_code_reading():
    text = _SHARED_PATH_SAME
    with _listing():
        unlisted = _reading(text, _CITATION)
    with _listing(_record(text, _CITATION)):
        listed = _reading(text, _CITATION)
    b_1 = [key for key in unlisted if key[0] == ("b", "1")]
    assert len(b_1) == 2
    # Both readings give b/1 the same two owners, so the levels still open.
    assert [key for key in listed if key[0] == ("b", "1")] == b_1
    assert listed != unlisted
    item = ("a", "1", "a", "i", "i", "aa")
    assert item in [key[0] for key in listed]
    assert item not in [key[0] for key in unlisted]


def test_a_path_only_the_earlier_reading_shares_is_not_compared():
    # A limit of the check, from round 6. Listed, this text loses both z/1
    # owners to aa/1 and bb/1. The check cannot compare such paths and still
    # open the levels of 1396a(xx), whose earlier reading gives six paths two
    # owners that the U.S. Code levels exist to separate. A text is listed only
    # with a pinned test of every path it reads.
    text = _PATH_SHARED_ONLY_EARLIER
    with _listing():
        unlisted = _reading(text, _CITATION)
    with _listing(_record(text, _CITATION)):
        listed = _reading(text, _CITATION)
    assert [key[0] for key in unlisted].count(("z", "1")) == 2
    assert ("z", "1") not in [key[0] for key in listed]
    assert {("aa", "1"), ("bb", "1")} <= {key[0] for key in listed}

    body = _signed_body()
    with _listing():
        owners = Counter(key[0] for key in _reading(body, _XX_CITATION))
    assert sorted(path for path, count in owners.items() if count > 1) == [
        ("3", "i"),
        ("3", "ii"),
        ("6", "i"),
        ("6", "ii"),
        ("9", "i"),
        ("9", "ii"),
    ]
    listed_owners = Counter(key[0] for key in _reading(body, _XX_CITATION))
    assert max(listed_owners.values()) == 1


# --- inputs from review -----------------------------------------------------
#
# Review rounds of axiom-encode#2366 tested the U.S. Code reading on these
# inputs. None is listed, so each reads as it does with no record listed. The
# tests also list each one, to show on which inputs the list decides the
# reading.


def _items(*letters: str) -> str:
    return "".join(f"({letter * 2}) item {letter};\n" for letter in letters)


def _subclause_body(*lines: str) -> str:
    """Wrap ``lines`` as the children of clause (1)(A)(i), then close (A) and (1)."""

    return (
        "(1) In general.—\n(A) Rule.—\n(i) clause one—\n"
        + "".join(lines)
        + "(B) Next subparagraph.\n(2) Next paragraph.\n"
    )


# 19 U.S.C. 1401a(h)(4) as the axiom-corpus row us/statute/19/1401a/h/4 holds
# it; round 5 found its text matches the GovInfo 2024 edition word for word. A
# flush sentence closes (B), and the OLRC identifies the subclauses that follow
# as h/4/I and h/4/II, directly under paragraph (4). Listed, the U.S. Code
# reading files them under (B)(i).
_USC_19_1401A_H_4_SHA256 = (
    "eea6d351637c13aa2d159b80dfa4aec696f4ef88914c538d6f21fa6f29fdd82c"
)
_USC_19_1401A_H_4 = (
    "The term “similar merchandise” means—\n\n"
    "(A) merchandise that— (i) was produced in the same country and by "
    "the same person as the merchandise being appraised, (ii) is like the "
    "merchandise being appraised in characteristics and component "
    "material, and (iii) is commercially interchangeable with the "
    "merchandise being appraised; or\n\n"
    "(B) if merchandise meeting the requirements under subparagraph (A) "
    "cannot be found (or for purposes of applying subsection "
    "(b)(2)(B)(i), regardless of whether merchandise meeting such "
    "requirements can be found), merchandise that— (i) was produced in "
    "the same country as, but not produced by the same person as, the "
    "merchandise being appraised, and (ii) meets the requirement set "
    "forth in subparagraph (A)(ii) and (iii).\n\n"
    "Such term does not include merchandise that incorporates or reflects "
    "any engineering, development, artwork, design work, or plan or "
    "sketch that—\n\n"
    "(I) was supplied free or at reduced cost by the buyer of the "
    "merchandise for use in connection with the production or the sale "
    "for export to the United States of the merchandise; and\n\n"
    "(II) is not an assist because undertaken within the United States."
)
# Reduced from 12 U.S.C. 1463(e): clause (ii) of (3)(B) opens inline, so the
# OLRC files (I) and (II) under it, as e-3-B-ii-I and e-3-B-ii-II. Neither
# reading does: unlisted they sit under (3), listed under (B)(i).
_USC_12_1463_E = (
    "(1) Participation prohibited No savings association may—\n"
    "  (A) deal in lottery tickets;\n"
    "  (B) deal in bets used as a means or substitute for participation in a "
    "lottery; or\n"
    "  (C) announce the existence of any lottery.\n"
    "(2) Use of facilities prohibited No savings association may permit—\n"
    "  (A) the use of any part of its own offices for a lottery.\n"
    "(3) Definitions For purposes of this subsection—\n"
    "  (A) Deal in The term “deal in” includes making or selling.\n"
    "  (B) Lottery The term “lottery” includes any arrangement under which—\n"
    "    (i) 3 or more persons advance money or credit to another in exchange "
    "for the possibility that 1 or more of them will receive more than they "
    "advanced; and (ii) the identity of the winners is determined by any means "
    "which includes—\n"
    "      (I) a random selection;\n"
    "      (II) a game, race, or contest; or (III) any record or tabulation of "
    "the result of 1 or more events.\n"
    "  (C) Lottery ticket The term “lottery ticket” includes any right to "
    "participate in a lottery.\n"
    "(4) Exception for State lotteries Paragraphs (1) and (2) shall not apply "
    "to a State lottery.\n"
)

# Listed, each of these reads differently. On the first four the U.S. Code
# reading is wrong, as round 4 and the round 5 corpus check found; they are the
# regression inputs for a general U.S. Code reading. On the rest it gives the
# paths the earlier revision's tests expected, which only a listed record gets
# for now.
_READ_DIFFERENTLY_IF_LISTED = {
    # Round 4: the bare letters a) and b) under (aa) disappear.
    "round 4 bare-letter list under (aa)": (
        "(a) First.\n(b) Second.\n(z) Required filing.\n"
        "   1a. All applicants shall register.\n"
        "(aa) An applicant must submit the following:\n"
        "   a) A signed form.\n   b) A statement listing—\n"
        "      1. The applicant's name.\n      2. The applicant's address.\n"
        "(bb) The agency shall retain the materials.\n",
        _CITATION,
    ),
    # Round 4: a citation wrapped after a colon becomes items (aa) and (bb).
    "round 4 wrapped citation after a colon": (
        "(a) First rule.\n(b) Second rule.\n"
        "(z) The claimant must comply with the following cited subparagraphs:\n"
        "  (aa) of section 123 and\n  (bb) of section 124.\n"
        "(1) The agency shall notify the applicant.\n",
        _CITATION,
    ),
    "19 USC 1401a(h)(4)": (_USC_19_1401A_H_4, "us/statute/19/1401a/h/4"),
    "12 USC 1463(e)(3)(B)": (_USC_12_1463_E, "us/statute/12/1463/e"),
    "(aa) after (z)": (
        "".join(
            f"({letter}) Duty {letter}.\n" for letter in "abcdefghijklmnopqrstuvwxyz"
        )
        + "(aa) Duty aa.\n(bb) Duty bb.\n(cc) Duty cc.\n",
        _CITATION,
    ),
    "Colorado (ee)(I)": (
        "(1) Definitions:\n(z) Light-duty truck.\n(aa) Medium-duty electric truck.\n"
        "(bb) Medium-duty truck.\n(cc) Traditional fuel.\n(dd) Trailer.\n"
        "(ee) (I) Truck before 2017 is either:\n(A) Titled and registered; or\n"
        "(B) Registered and base plated.\n(II) Truck from 2017 is either:\n"
        "(A) Titled and registered; or\n(B) Registered and base plated.\n"
        "(2) Tax credit.\n",
        "us-co/statute/39/39-22-516.8",
    ),
    "attached chains": (
        "(1) Rule.\n(A) Lead—\n(i)(I) first—\n(aa) x;\n(bb) y;\n(II) second;\n"
        "(ii) two.\n(B) b.\n(2) Next.\n",
        _CITATION,
    ),
    "items after subclause (II), then clause (ii)": (
        _subclause_body(
            "(I) x;\n(II) y—\n",
            _items(*"abcdefgh"),
            "(ii) Priority—\n(I) p;\n(II) q.\n",
        ),
        _CITATION,
    ),
    "item (ii) after (hh), then clause (ii)": (
        _subclause_body(
            "(I) x;\n(II) y—\n",
            _items(*"abcdefgh"),
            "(ii) item i.\n(ii) Activities—\n(I) p;\n(II) q.\n",
        ),
        _CITATION,
    ),
}

# Listed or not, each of these reads the same: the checks of the U.S. Code
# reading leave them to the earlier reading. They guard those checks for any
# record that joins the list.
_READ_THE_SAME_IF_LISTED = {
    "(H), (I), (J) letters": (
        "(1) Rule.\n"
        + "".join(f"({letter}) Duty {letter}.\n" for letter in "ABCDEFGH")
        + "(I) Duty I.\n(J) Duty J.\n(2) Next.\n",
        _CITATION,
    ),
    # Round 4: a lone (aa) after (z) needs corroboration to be an item.
    "round 4 isolated (aa)": (
        "(a) First.\n(b) Second.\n(z) Last single letter.\n(aa) Lone double.\n",
        _CITATION,
    ),
    "wrapped reference to (aa)": (
        "(a) First rule.\n(b) Second rule.\n(z) Under subparagraph\n"
        "  (aa) or subparagraph\n  (bb) of the other section, the following "
        "apply:\n(1) The agency shall notify the applicant.\n",
        _CITATION,
    ),
    "roman resumption beside a bare letter": (
        "(1) Rule.\n(A) Lead—\nii) First duty.\n(i) Terms—\n"
        "(I) First subclause.\n(II) Second subclause.\n(ii) Separate duty.\n"
        "(B) Other.\n(2) Next.\n",
        _CITATION,
    ),
    "quoted subclauses": (
        "(1) Rule.\n(A) General rule.—\n(i) The notice must state “the terms are—\n"
        "(I) first—\n(aa) item;\n(bb) item;\n(II) second.”\n"
        "(ii) The notice shall identify the signer.\n(B) Exception.\n(2) Other rule.\n",
        _CITATION,
    ),
    "subclause (I) without (II)": (
        "(1) Rule.\n(A) Lead—\n(i) one—\n(I) only;\n(ii) two.\n(B) b.\n(2) Next.\n",
        _CITATION,
    ),
}


def test_the_19_usc_1401a_h_4_input_is_the_corpus_row():
    assert (
        hashlib.sha256(_USC_19_1401A_H_4.encode("utf-8")).hexdigest()
        == _USC_19_1401A_H_4_SHA256
    )
    assert len(_USC_19_1401A_H_4) == 1146


@pytest.mark.parametrize("name", sorted(_READ_DIFFERENTLY_IF_LISTED))
def test_inputs_on_which_the_list_decides_the_reading(name):
    text, citation = _READ_DIFFERENTLY_IF_LISTED[name]
    _assert_unlisted_reading(text, citation)
    unlisted = _reading(text, citation)
    with _listing(_record(text, citation)):
        assert _is_listed(text, citation)
        assert _reading(text, citation) != unlisted


@pytest.mark.parametrize("name", sorted(_READ_THE_SAME_IF_LISTED))
def test_inputs_the_us_code_reading_leaves_alone(name):
    text, citation = _READ_THE_SAME_IF_LISTED[name]
    _assert_unlisted_reading(text, citation)
    unlisted = _reading(text, citation)
    with _listing(_record(text, citation)):
        assert _is_listed(text, citation)
        assert _reading(text, citation) == unlisted


def test_listing_19_usc_1401a_h_4_would_move_its_subclauses_under_b_i():
    text, citation = _READ_DIFFERENTLY_IF_LISTED["19 USC 1401a(h)(4)"]
    unlisted = _paths(text, citation)
    with _listing(_record(text, citation)):
        listed = _paths(text, citation)
    # Unlisted, (I) and (II) sit directly under paragraph (4), as the OLRC's
    # h/4/I and h/4/II do. Listed, they become (B)(i)(I) and (B)(i)(II),
    # provisions the law does not have.
    assert {"i", "ii"} <= set(unlisted)
    assert not {"b/i/i", "b/i/ii"} & set(unlisted)
    assert {"b/i/i", "b/i/ii"} <= set(listed)
    assert not {"i", "ii"} & set(listed)


# U.S. Code outlines with subclauses, items and subitems, three labels a level,
# so no list reaches (H), (h) or (hh), where a label has two readings.
_PARAGRAPH_ROOT_LEVELS = (
    "123",
    "ABC",
    ("i", "ii", "iii"),
    ("I", "II", "III"),
    ("aa", "bb", "cc"),
    ("AA", "BB", "CC"),
)
_SUBSECTION_ROOT_LEVELS = ("abc", *_PARAGRAPH_ROOT_LEVELS)


@st.composite
def _us_code_outlines(draw, *, levels):
    """A U.S. Code outline's text, with every list two or three members long.

    A parent ends its line with a dash, or, below the first level, carries no
    text and fuses with its first child, as in "(II)(aa) Duty."
    """

    budget = draw(st.integers(0, 30))

    def render(level: int, count: int) -> list[str]:
        nonlocal budget
        lines: list[str] = []
        for index in range(count):
            label = levels[level][index]
            children = 0
            if level + 1 < len(levels) and budget >= 2:
                children = draw(st.sampled_from((0, 0, 2, 3)))
                budget -= children
            child_lines = render(level + 1, children)
            if children and level > 0 and draw(st.booleans()):
                lines.append(f"({label}){child_lines[0]}")
                lines.extend(child_lines[1:])
            else:
                lines.append(f"({label}) Duty {'—' if children else '.'}")
                lines.extend(child_lines)
        return lines

    return "\n".join(render(0, draw(st.integers(2, 3)))) + "\n"


@settings(max_examples=150, deadline=None, derandomize=True)
@given(
    st.one_of(
        _us_code_outlines(levels=_PARAGRAPH_ROOT_LEVELS),
        _us_code_outlines(levels=_SUBSECTION_ROOT_LEVELS),
    )
)
def test_generated_us_code_outlines_read_as_with_no_record_listed(text):
    _assert_unlisted_reading(text, _CITATION)
