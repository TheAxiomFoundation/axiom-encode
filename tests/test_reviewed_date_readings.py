"""Reviewed readings of printed dates, for the start that a replacement carries.

Every citation, text and record here is made up for these tests.
"""

import json
import re
from datetime import date

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import reviewed_date_readings as rdr
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.reviewed_alternative_lists import text_sha256
from tests import test_start_date_basis as basis_tests
from tests.test_start_date_basis import (
    FLOOR,
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    _write,
    evidence,
)

CITE = "us/statute/7/9012/j"
PARENT = "us/statute/7/9012"
PATH = "us/statutes/7/9012/j.yaml"
RULE = "household_has_elderly_member"
START = "2008-10-01"
TEXT = (
    "The member gets an annuity under the Example Act of 1974, or a pension that "
    "the 1974 Act continued on July 5, 1994."
)
PRINTED = [(TEXT.index("1974"), "1974"), (TEXT.rindex("1974"), "1974")]
PRINTED += [(TEXT.index("July"), "July 5, 1994")]


def module(start=START, name=RULE):
    return f"""format: rulespec/v1
rules:
  - name: {name}
    kind: derived
    dtype: Boolean
    entity: Household
    period: Month
    versions:
      - effective_from: {start}
        formula: has_elderly_member
"""


def record(text=TEXT, printed=PRINTED, **change):
    return {
        "citation_path": CITE,
        "source_text_sha256": text_sha256(text),
        "rule": RULE,
        "dates": [
            {"physical_start": start, "text": found, "reason": "The name of an Act."}
            for start, found in printed
        ],
        "author": "Model A",
        "reviewer": "@reviewer-b",
        "reviewed_at": "2026-12-24",
        "review_evidence": "docs/validator-checks.md",
        **change,
    }


def use(monkeypatch, *records):
    raw = "\n".join(json.dumps(item) for item in records)
    monkeypatch.setattr(rdr, "load", lambda: rdr.parse(raw))


def refused(*, text=TEXT, start=START, path=PATH, replaced=True, name=RULE, **fields):
    """``(check, message)`` of every refused start of the candidate."""

    content = module(start, name)
    fields = {"unit_citation_paths": (CITE, PARENT), **fields}
    return [
        (issue.check, str(issue))
        for issue in sde.date_silent_start_issues(
            yaml.safe_load(content),
            text,
            corpus_citation_path=CITE,
            evidence=evidence(
                replaced_module=sde.ReplacedModule(path, content) if replaced else None,
                **fields,
            ),
            raw_content=content,
        )
    ]


UNREAD = "no reviewed date reading of this rule covers every printed date"


def assert_unread(**arguments):
    [(check, message)] = refused(**arguments)
    assert check == WITHOUT
    assert UNREAD in message


# --------------------------------------------------------------------------
# Known good
# --------------------------------------------------------------------------


def test_a_full_record_carries_the_start(monkeypatch):
    assert_unread()
    use(monkeypatch, record())
    assert refused() == []
    # Outer whitespace is not part of the text.
    assert refused(text=f"\n  {TEXT}\n") == []


def test_a_record_names_the_requested_unit_only(monkeypatch):
    # The stored section is no name for one of its paragraphs: a sibling with
    # the same words resolves to the same section.
    use(monkeypatch, record(citation_path=PARENT))
    assert_unread()
    use(monkeypatch, record())
    assert_unread(unit_citation_paths=("us/statute/7/9012/k", PARENT))
    assert_unread(unit_citation_paths=(PARENT, CITE))
    [(_check, message)] = refused(unit_citation_paths=())
    assert "requested corpus path" in message


def test_the_writer_signs_the_start_of_a_full_record(tmp_path, monkeypatch):
    release, attestation, body, _ev = _candidate(
        tmp_path, [_row(CITE, body=TEXT)], CITE
    )
    unit = (release, attestation, CITE, yaml.safe_load(module()), body)
    replaced = sde.ReplacedModule(PATH, module())
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit, replaced)
    use(monkeypatch, record())
    [entry] = _write(monkeypatch, *unit, replaced)[sbm.FIELD]
    assert (entry["effective_from"], entry["basis"]) == (START, "carried")
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit)


# --------------------------------------------------------------------------
# Known bad
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"rule": "another_rule"},
        {"citation_path": "us/statute/7/9012/k"},
        {"source_text_sha256": text_sha256(TEXT + ".")},
        # One printed date is not covered: each one, the second 1974 included.
        *({"printed": PRINTED[:i] + PRINTED[i + 1 :]} for i in range(3)),
        # The right words at a wrong place, a part of a date, and one wide span
        # over every date.
        {"printed": [PRINTED[0], (PRINTED[1][0] + 1, "1974"), PRINTED[2]]},
        {"printed": [*PRINTED[:2], (PRINTED[2][0], "July 5")]},
        {"printed": [(0, TEXT)]},
        # A place that prints no date.
        {"printed": [(0, "The"), *PRINTED]},
    ],
)
def test_another_or_a_partial_record_lifts_nothing(monkeypatch, change):
    use(monkeypatch, record(**change))
    assert_unread()


def test_a_changed_text_lifts_nothing(monkeypatch):
    use(monkeypatch, record())
    assert_unread(text=TEXT + " It ended in 1996.")
    assert_unread(text=TEXT.replace("member", "person", 1))


def test_a_pending_review_lifts_nothing(monkeypatch):
    for name in ("GITHUB_ACTIONS", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    use(monkeypatch, record(reviewer="pending-owner-review", reviewed_at=None))
    assert len(rdr.load()) == 1
    assert_unread()
    # A run that requires the review refuses the whole file.
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(ValueError):
        rdr.parse(json.dumps(record(reviewer="pending-owner-review", reviewed_at=None)))


def test_an_unreadable_or_malformed_file_lifts_nothing(monkeypatch):
    good = json.dumps(record())

    def missing():
        raise OSError

    monkeypatch.setattr(rdr, "load", missing)
    assert_unread()
    # One bad line switches off the good one.
    for bad in ("{", "[]", json.dumps(record(rule="other") | {"extra": 1}), good):
        monkeypatch.setattr(rdr, "load", lambda: rdr.parse(good + "\n" + bad))
        assert_unread()


@pytest.mark.parametrize(
    "fields",
    [
        {"publisher_heading": "Effective October 1, 2024"},
        {"row_heading": "Rules (effective March 2024)"},
        {"stated_metadata": sde.metadata_start_dates({"effective_date": "2024-10-01"})},
        {"stated_metadata": None},
        {"expression_date": date(2026, 1, 1)},
    ],
)
def test_no_record_lifts_another_barrier(monkeypatch, fields):
    use(monkeypatch, record())
    [(check, message)] = refused(**fields)
    assert check == WITHOUT
    assert "not silent on dates" in message
    assert UNREAD not in message


def test_no_record_lifts_an_amendment_document_or_a_proof_text(monkeypatch):
    use(monkeypatch, record())

    def refusal(proof_texts=(), **fields):
        return sde.replacement_carry_refusal(
            evidence(
                unit_citation_paths=(CITE,),
                replaced_module=sde.ReplacedModule(PATH, module()),
                **fields,
            ),
            source_text=TEXT,
            raw_content=module(),
            rule_name=RULE,
            field="versions[0].effective_from",
            start=date.fromisoformat(START),
            proof_texts=proof_texts,
        )

    assert refusal() is None
    assert "amendment" in refusal(amendment_context=True)
    assert "proof text" in refusal(proof_texts=("Pub. L. 93-1, July 5, 1994",))


def test_a_doubtful_module_or_a_scaffold_is_not_carried(monkeypatch):
    use(monkeypatch, record())
    [(check, message)] = refused(path=sorted(sde.doubtful_start_modules())[0])
    assert check == WITHOUT
    assert "list of doubtful starts" in message
    [(check, message)] = refused(start="'0001-01-01'")
    assert check == WITHOUT
    assert "scaffold" in message


@pytest.mark.parametrize("path", ["us/statutes/42/1397jj/c/1.yaml", PATH])
@pytest.mark.parametrize("start", ["1974-01-01", "2024-01-01"])
def test_a_default_date_of_earlier_encodes_is_never_carried(monkeypatch, start, path):
    # 42 USC 1397jj(c)(1) is a law of 1997 that landed with 1974-01-01. It is
    # not on the list of modules, so the date itself must be refused.
    assert path not in sde.doubtful_start_modules()

    def assert_default(**arguments):
        [(check, message)] = refused(start=start, path=path, **arguments)
        assert check == WITHOUT
        assert f"earlier encodes wrote `{start}` by default" in message

    assert_default(text="The member gets an annuity.")
    assert_default()
    use(monkeypatch, record())
    assert refused(path=path) == []
    assert_default()


def test_a_manual_unit_carries_nothing(monkeypatch):
    manual = "us-zz/manual/agency/page-9"
    use(monkeypatch, record(citation_path=manual))
    for text in ("The member gets an annuity.", TEXT):
        [(check, message)] = refused(text=text, unit_citation_paths=(manual,))
        assert check == WITHOUT
        assert "manual unit" in message


def test_a_later_validate_refuses_a_carried_start_only_in_a_manual_unit():
    """Why a manual unit carries nothing: `validate` has no replaced module."""

    def later(citation, text="The member gets an annuity."):
        return [
            issue.check
            for issue in sde.date_silent_start_issues(
                yaml.safe_load(module()),
                text,
                corpus_citation_path=citation,
                evidence=evidence(basis_rule=False, stated_metadata=None),
                raw_content=module(),
            )
        ]

    assert later("us-zz/manual/agency/page-9") == [sde.CHECK_START_UNSUPPORTED.id]
    for citation in (CITE, "us/regulation/7/9012", "us-zz/policy/agency/page-9"):
        assert later(citation) == later(citation, TEXT) == []


def _refusal_with_record(monkeypatch, printed, new, old):
    text = f"The pension of the plan ({printed}) ended."
    use(monkeypatch, record(text, [(text.index(printed), printed)]))
    return sde.replacement_carry_refusal(
        evidence(
            unit_citation_paths=(CITE,),
            replaced_module=sde.ReplacedModule(PATH, old),
        ),
        source_text=text,
        raw_content=new,
        rule_name=RULE,
        field="versions[0].effective_from",
        start=date.fromisoformat(START),
    )


@pytest.mark.parametrize(
    ("printed", "start"),
    [
        ("October 1, 2008", START),
        ("October 2008", START),
        ("10/1/2008-9/30/2009", START),
        # The start of the second version.
        ("March 5, 2011", "2011-03-05"),
    ],
)
def test_a_record_that_denies_a_start_of_the_rule_lifts_nothing(
    monkeypatch, printed, start
):
    two = module() + module("2011-03-05").partition("versions:\n")[2]
    for new, old in ((two, two), (two, module()), (module(), two)):
        message = _refusal_with_record(monkeypatch, printed, new, old)
        assert f"the rule has the start `{start}`" in message


def test_a_printed_start_of_another_rule_does_not_matter(monkeypatch):
    other = module() + module("2011-03-05", "other_rule").partition("rules:\n")[2]
    assert _refusal_with_record(monkeypatch, "March 5, 2011", other, other) is None


def test_a_new_module_gets_nothing_from_a_record(monkeypatch):
    use(monkeypatch, record())
    [(check, message)] = refused(replaced=False)
    assert check == WITHOUT
    assert "replaced module" not in message
    # The snapshot stays barred too: the record is no basis for the floor.
    assert [
        check for check, _message in refused(replaced=False, start=FLOOR.isoformat())
    ] == [SNAPSHOT_CHECK]


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------


def test_the_committed_file_loads():
    """Strict: a pending record outside a draft, or a broken one, fails here."""

    path = rdr.Path(rdr.__file__).with_name("data") / "reviewed_date_readings.jsonl"
    assert rdr.load() == rdr.parse(path.read_text("utf8"))


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"rule": ""},
        {"rule": "*"},
        {"citation_path": " "},
        {"source_text_sha256": "0"},
        {"dates": []},
        {"dates": [{"physical_start": 1, "text": "1974"}]},
        {"dates": [{"physical_start": -1, "text": "1974", "reason": "A name."}]},
        {"dates": [{"physical_start": True, "text": "1974", "reason": "A name."}]},
        {"dates": [{"physical_start": 1, "text": "", "reason": "A name."}]},
        {"dates": [{"physical_start": 1, "text": "1974", "reason": " "}]},
        {"printed": PRINTED[::-1]},
        {"printed": [PRINTED[0], PRINTED[0]]},
        {"author": "@Reviewer-B"},
        {"reviewer": "Model B"},
        {"reviewer": "pending review"},
        {"reviewed_at": None},
        {"reviewed_at": "2999-01-01"},
        {"review_evidence": "missing.md"},
        {"review_evidence": " "},
        {"review_evidence": "docs/../docs/validator-checks.md"},
    ],
)
def test_a_malformed_record_is_an_error(change):
    assert rdr.parse(json.dumps(record()))
    with pytest.raises(ValueError):
        rdr.parse(json.dumps(record(**change)))


# --------------------------------------------------------------------------
# The places are those of the detector
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "places"),
    [
        (TEXT, [found for _start, found in PRINTED]),
        (
            "From October 1, 2008 to\nOctober\n1, 2009.",
            ["October 1, 2008", "October\n1, 2009"],
        ),
        ("on October 1, 1998, 1999 and 2000", ["October 1, 1998", "1999", "2000"]),
        ("the 15th day of March, 2026", ["15th day of March, 2026"]),
        ("Rev.  10-24 and\n FFY25", ["10-24", "25"]),
        ("section 2015(d) of the Act of 1977", ["1977"]),
        ("before 3/1/26 (October 1)", ["3/1/26", "October 1"]),
        # The second place is a date only once the first one is blanked.
        ("Form 2008May 2", ["2008", "May 2"]),
        ("no later than 10 days", []),
    ],
)
def test_the_places_of_the_printed_dates(text, places):
    found = [text[start:end] for start, end in sde.printed_date_spans(text)]
    assert found == places
    assert bool(found) == sde.text_prints_any_date(text)


def test_the_known_gaps_of_the_date_reader():
    """docs/reviewed-readings.md tells the reviewer to read these himself."""

    for text, place in (
        ("(October 1, 2008-2010)", "October 1"),
        ("effective October 1, 2008-2010", "October 1, 2008"),
    ):
        assert [text[a:b] for a, b in sde.printed_date_spans(text)] == [place]
    for text in ("in 1994-95", "in 2008/2009"):
        assert sde.printed_date_spans(text) == ()


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def test_the_detector_sees_no_date_outside_the_places():
    """Over every string that the date tests of the start basis use."""

    texts = {
        text
        for test in vars(basis_tests).values()
        for mark in getattr(test, "pytestmark", ())
        if mark.name == "parametrize"
        for text in _strings(mark.args[1])
    }
    dated = {text for text in texts if sde.text_prints_any_date(text)}
    assert len(dated) > 100 and texts - dated
    for text in [*sorted(texts), "\n\n".join(sorted(texts))]:
        places = sde.printed_date_spans(text)
        assert bool(places) == sde.text_prints_any_date(text), text
        assert all(re.search(r"\d", text[start:end]) for start, end in places)
        rest = text
        for start, end in places:
            rest = rest[:start] + "#" * (end - start) + rest[end:]
        assert not sde.text_prints_any_date(rest), text
