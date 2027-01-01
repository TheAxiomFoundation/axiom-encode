"""Reviewed numbers discharge only the printed places a reader checked."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.numeric_recall_document_labels import (
    document_label_discharges,
)
from axiom_encode.harness.numeric_recall_reference_numbers import (
    reference_number_spans,
)

extract = vp.extract_typed_numeric_inventory_occurrences_from_text
CITE = "us/statute/99/777/a"
LAW = (
    "Modified adjusted gross income means adjusted gross income plus the income "
    "excluded from gross income under section 911, 931, or 933."
)


def _module(rules=(), inputs=()):
    return json.dumps(dict(format="rulespec/v1", module={}, rules=rules, inputs=inputs))


def _analysis(source, citation=CITE, *, rules=(), cases=None, inputs=()):
    return sc.analyze_complete_source_unit(
        _module(rules, inputs),
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=extract,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


def count(text, cite=CITE):
    return sorted(
        n.value
        for n in sc.complete_source_numeric_recall_occurrences(
            text, corpus_citation_path=cite, extract_numeric_occurrences=extract
        )
    )


def entry(text, *prints, kind="section_number", cut=False):
    numbers = []
    end = 0
    for printed in prints or ("933",):
        at = text.index(printed, end)
        numbers.append(dict(at=at, print=printed, kind=kind, names="Example"))
        end = at + len(printed)
    start = numbers[0]["at"] if cut else 0
    for number in numbers:
        number["at"] -= start
    return dict(
        reading="no_amount",
        citation_path=CITE,
        source_text_sha256=rr.text_sha256(text),
        physical_start=start,
        text=text[start:end] if cut else text,
        numbers=numbers,
        author="A",
        reviewer="B",
        reviewed_at="2026-01-01",
        reason="Example",
        not_examined=["Other words"],
        reviewer_must_verify=["Meaning"],
        review_evidence="docs/reviewed-readings.md",
    )


def parse_rows(*rows):
    return rr.parse("\n".join(map(json.dumps, rows)))


def install(monkeypatch, *rows):
    parsed = parse_rows(*rows)
    monkeypatch.setattr(rr, "load", lambda: parsed)


def demands(text, cite=CITE):
    return count(text, cite), sorted(
        float(issue.expected.removeprefix("named scalar for "))
        for issue in _analysis(text, cite).issues
        if issue.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id
    )


@pytest.mark.parametrize(
    "text,prints",
    [
        *(
            (s, ("933",))
            for s in (
                "$933",
                "$ 933",
                "€933",
                "£\n933",
                "933%",
                "933 percent",
                "933 per cent",
                "933 €",
                "933€",
                "933-€",
                "933 in €",
                "933¢ a mile",
                "kr 933",
                "kr. 933",
                "933 dollars",
                "933\ndollars",
                "933 cents",
                "933 USD",
                "EUR 933",
                "933 euros",
                "933 per centum",
                "933 percentage points",
                "933 million",
                "933 days",
                "933-day",
                "933 members",
                "933, in dollars",
                "933 in dollars",
                "1933",
                "9330",
                "933.5",
                "1,933",
                "933,000",
            )
        ),
        ("340:50-9-5 minutes", ("340:50-9-5",)),
        ("1/2", ("1",)),
        ("1/2", ("2",)),
        ("2½", ("2",)),
        ("10:30", ("10",)),
        ("Steps 1-10", ("1",)),
        ("Steps 1 – 10", ("1",)),
        ("3 1/2 percent", ("3",)),
        ("3 ½ percent", ("3",)),
        ("2-1-1", ("2", "1")),
        ("340:50-11-20", ("340:50-11",)),
        ("340:50-5-10.1", ("340:50-5-10",)),
        ("933 and $15", ("933", "15")),
        ("1 + 10", ("1",)),
        ("1 . 5 percent", ("1",)),
        ("1 . 5", ("5",)),
        ("1 1 . 1", ("1", "1")),
    ],
)
def test_refusals(monkeypatch, text, prints):
    before = demands(text)
    install(monkeypatch, entry(text, *prints, cut=True))
    assert rr.number_discharges(CITE, text) == ()
    assert demands(text) == before


@pytest.mark.parametrize(
    "text,prints",
    [
        ("933. Members", ("933",)),
        ("933 of this title", ("933",)),
        ("call 911", ("911",)),
        ("Steps 1-10", ("1", "10")),
        ("2-1-1", ("2", "1", "1")),
        ("OAC 340:50-11-20", ("340:50-11-20",)),
        ("OAC 340:50-5-10.1", ("340:50-5-10.1",)),
        ("E-200-FITAP", ("200",)),
        ("2010.0202", ("2010.0202",)),
        ("1 1 . 1", ("1", "1", "1")),
        ("[933]", ("933",)),
    ],
)
def test_accepted(monkeypatch, text, prints):
    install(monkeypatch, entry(text, *prints))
    assert [
        text[a:b] for d in rr.number_discharges(CITE, text) for a, b in [d.span]
    ] == list(prints)
    assert demands(text) == ([], [])


@pytest.mark.parametrize(
    "text,printed", [("1. 5 members", "1"), ("See item 4. 933 is repealed", "933")]
)
def test_a_point_without_a_blank_before_it_ends_a_label(monkeypatch, text, printed):
    install(monkeypatch, entry(text, printed, cut=True))
    assert len(rr.number_discharges(CITE, text)) == 1


@pytest.mark.parametrize(
    "text,prints",
    [
        ("aged 18 to 21 years", ("18",)),
        ("933 Tage", ("933",)),
        ("the only eligible ages 340:50-16-18", ("340:50-16-18",)),
        ("8-22-1996", ("8", "22", "1996")),
    ],
)
def test_only_the_reader_can_refuse(monkeypatch, text, prints):
    install(monkeypatch, entry(text, *prints))
    assert len(rr.number_discharges(CITE, text)) == len(prints)


@pytest.mark.parametrize(
    "change",
    [
        dict(text=None),
        dict(text="   "),
        dict(numbers={}),
        dict(numbers=[]),
        dict(numbers=[{}]),
        dict(numbers=[None]),
        dict(operand_words=[["a", "b"]]),
        dict(reading="unknown"),
    ],
)
def test_bad_row(change):
    with pytest.raises(ValueError):
        parse_rows(entry("933") | change)


@pytest.mark.parametrize(
    "change",
    [
        dict(at=-1),
        dict(at=0.0),
        dict(at=False),
        dict(at=1),
        dict(extra=True),
        dict(print=933),
        dict(print=""),
        dict(kind="age"),
        dict(names=" "),
        dict(names="a\nb"),
    ],
)
def test_bad_item(change):
    row = entry("933")
    row["numbers"][0].update(change)
    with pytest.raises(ValueError):
        parse_rows(row)


@pytest.mark.parametrize(
    "printed",
    [
        "1-10",
        "340::50-1",
        "340:50",
        "8-22-1996",
        "7-1-26",
        "2026-10-01",
        "10:30:00",
        "1:2:3",
        "2-1-1",
        "1..2",
        "９",
        "340:50-11-20",
    ],
)
def test_bad_print(printed):
    kind = "label" if printed == "340:50-11-20" else "section_number"
    with pytest.raises(ValueError):
        parse_rows(entry(printed, printed, kind=kind))


def test_overlap():
    row = entry("heating/cooling (1)", "1")
    joined = dict(row, reading="joined_words", pairs=["heating/cooling"])
    del joined["numbers"]
    assert len(parse_rows(row, joined)) == 2
    with pytest.raises(ValueError):
        parse_rows(row, row)
    with pytest.raises(ValueError):
        parse_rows(row, entry(row["text"], "1", cut=True))
    old = dict(row, reading="hypothetical", text="[1]", operand_words=[["a", "b"]])
    del old["numbers"]
    with pytest.raises(ValueError):
        parse_rows(old)
    row["numbers"] *= 2
    with pytest.raises(ValueError):
        parse_rows(row)


_FIXTURES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures/reviewed_numbers/texts.jsonl")
    .read_text()
    .splitlines()
]


def _read_page(text, cite):
    records = []
    count = sc.complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=cite,
        extract_numeric_occurrences=extract,
        discharge_records=records,
        rulespec_content=_module(),
    )
    analysis = _analysis(text, cite)
    names = sorted(
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None)
        == "complete-source-unit:numeric-recall/value-unnamed"
    )
    assert names == sorted(
        {float(f"{v:g}") for v in analysis.source_numeric_occurrence_values}
    )
    with sc._us_manual_prose_scope(cite, unit_source_text=text):
        branches = sc.recognize_source_structure(text, corpus_citation_path=cite)
        clauses = sc._source_formula_branches(
            text,
            corpus_citation_path=cite,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
        )
        operands = [
            Counter(
                n.value
                for n in sc._formula_branch_computation_occurrences(
                    b, interval=None, extract_numeric_occurrences=extract
                )
            )
            for b in clauses
        ]
    return (
        sorted(n.value for n in count),
        sorted(analysis.source_numeric_occurrence_values),
        (records, analysis.numeric_recall_discharges),
        [
            (b.start, b.end, b.text, sc._formula_operation_kinds(b.text))
            for b in clauses
        ],
        operands,
    )


def _listed_values(text, spans):
    return Counter(
        n.value
        for n in extract(text)
        if any(a <= n.start < n.end <= b for a, b in spans)
    )


def _form_spans(text, cite):
    """The printed places that a closed form of references releases by itself."""
    return [
        discharged
        for _, discharged, _ in reference_number_spans(text, corpus_citation_path=cite)
    ]


def _label_spans(text, cite):
    """The printed labels that a module may leave out: no entry is needed for them."""
    return [
        d.span
        for d in document_label_discharges(text, _module(), corpus_citation_path=cite)
    ]


def _why_uncounted(text, spans, uncounted, released=()):
    from unicodedata import category

    def beside(a, b):
        return a < b and all(
            c.isspace() or category(c) in ("Pd", "Sm") for c in text[a:b]
        )

    reasons = {}
    for a, b in sorted(uncounted):
        if any(beside(d, a) or beside(b, c) for c, d in spans):
            reasons[a, b] = "stands beside another listed number"
        else:
            assert any(c <= a and b <= d for c, d in released)
            reasons[a, b] = "a closed form of references releases it"
    return reasons


def _check_page(monkeypatch, page):
    cite, text = page["citation_path"], page["text"]
    assert rr.text_sha256(text) == page["sha256"]
    with monkeypatch.context() as patch:
        other = tuple(r for r in rr.load() if r["reading"] != "no_amount")
        patch.setattr(rr, "load", lambda: other)
        count, named, _, clauses, before = _read_page(text, cite)
    kept, still, records, current, after = _read_page(text, cite)
    spans = {
        (a + i, a + i + len(p)): (a, b)
        for a, b, items in page["entries"]
        for i, p, _, _ in items
    }
    uncounted = set()
    for a, p in page.get("not_counted", []):
        assert text.startswith(p, a)
        assert (a, a + len(p)) not in uncounted
        uncounted.add((a, a + len(p)))
    assert uncounted <= spans.keys()
    counted = spans.keys() - uncounted
    for applied in records:
        assert {
            tuple(r["span"]): tuple(r["matched"])
            for r in applied
            if r["rule"] == "reviewed-number/no-amount"
        } == {s: spans[s] for s in counted}
    assert kept == still == page["stays"]
    # Without the entries a printed label of a module without that number is not
    # asked for; with them the entry is applied to it, as the records above show.
    asked = counted - set(_label_spans(text, cite))
    assert count == named == sorted(kept + list(_listed_values(text, asked).elements()))
    assert current == clauses
    # An entry leaves every formula clause with its operands and operations.
    assert after == before
    return _why_uncounted(text, spans, uncounted, _form_spans(text, cite))


def test_uncounted_needs_a_neighbor():
    text = "Add 5 for steps 1-2 or 7."
    spans = [(m.start(), m.end()) for m in re.finditer(r"\d", text)]
    five, one, two, seven = spans
    assert _why_uncounted(text, spans, [one]) == {
        one: "stands beside another listed number"
    }
    for alone in (five, seven):
        with pytest.raises(AssertionError):
            _why_uncounted(text, spans, [alone])
        assert _why_uncounted(text, spans, [alone], [alone]) == {
            alone: "a closed form of references releases it"
        }


def _words(page):
    """Each entry's own words: cut out of its page, or alone where a page is not held."""
    if "text" in page:
        return [page["text"][a:b] for a, b, _ in page["entries"]]
    assert [len(w) for w in page["words"]] == [b - a for a, b, _ in page["entries"]]
    return page["words"]


def _passed_by(page):
    """Why a listed number under "not_counted" is not asked for, from the entries' words."""
    text, spans, released = "", [], []
    for words, (a, _, items) in zip(_words(page), page["entries"], strict=True):
        text = text.ljust(a, "x") + words  # The words between are not held.
        released += [
            (a + c, a + d)
            for c, d in _form_spans(words + " Example", page["citation_path"])
        ]
        spans += [(a + i, a + i + len(p)) for i, p, _, _ in items]
    uncounted = {(a, a + len(p)) for a, p in page.get("not_counted", [])}
    assert uncounted <= set(spans)
    return _why_uncounted(text, spans, uncounted, released)


@pytest.mark.parametrize(
    "page,words,start,items",
    [
        (page, words, start, items)
        for page in _FIXTURES
        if "text" not in page
        for words, (start, _, items) in zip(_words(page), page["entries"], strict=True)
    ],
)
def test_an_entry_whose_page_is_not_held(monkeypatch, page, words, start, items):
    path = page["citation_path"]
    (row,) = [
        r
        for r in rr.load()
        if (r["citation_path"], r["source_text_sha256"], r["physical_start"])
        == (path, page["sha256"], start)
    ]
    assert row["text"] == words
    # On its page the line goes on after these words.
    words += " Example"
    monkeypatch.setattr(rr, "load", lambda: ())
    before, named = demands(words, path)
    alone = dict(row, source_text_sha256=rr.text_sha256(words), physical_start=0)
    install(monkeypatch, alone)
    places = [(at, at + len(printed)) for at, printed, _, _ in items]
    assert [d.span for d in rr.number_discharges(path, words)] == places
    after, still = demands(words, path)
    passed_by = {(a - start, b - start) for a, b in _passed_by(page)}
    listed = _listed_values(words, set(places) - passed_by)
    assert Counter(before) - listed == Counter(after)
    assert Counter(before) - Counter(after) == listed
    assert (named, still) == (sorted(set(before)), sorted(set(after)))


def _evidence_lines(rows, reasons, stored=()):
    lines = []
    last_path = last_hash = None
    for row in rows:
        path, digest = row["citation_path"], row["source_text_sha256"]
        if path != last_path:
            lines.append(f"# Numbers that are no amount: `{path}`")
            last_path, last_hash = path, None
        if digest != last_hash:
            lines.append(f"## Text `{digest}`")
            last_hash = digest
        start, end = rr.span(row)
        quote = row["text"]
        for n in reversed(row["numbers"]):
            a = n["at"]
            b = a + len(n["print"])
            quote = quote[:a] + "**" + quote[a:b] + "**" + quote[b:]
        lines.extend(
            [
                f"### Characters {start}–{end}",
                "> " + " ".join(quote.splitlines()),
                "| Number | Place | Kind | What it names |",
                "|---|---|---|---|",
            ]
        )
        notes = []
        for n in row["numbers"]:
            p = n["print"]
            a = start + n["at"]
            b = a + len(p)
            lines.append(f"| {p} | {a}–{b} | {n['kind']} | {n['names']} |")
            why = reasons.get((path, digest), {}).get((a, b))
            if why:
                notes.append(
                    f"Not asked for by the two number checks: {p} ({a}–{b}), {why}."
                )
        lines.extend(notes)
        if (path, digest) in stored:
            prints = ", ".join(
                f"{n['print']} at {start + n['at']}" for n in row["numbers"]
            )
            lines.append(
                f"Compared with the stored row ({stored[path, digest]}): fingerprint "
                f"`{digest[:12]}`, clause {start}–{end}, {prints}: agrees."
            )
        lines.append(
            "Finding: open" if row["reviewer"] == "pending-owner-review" else None
        )
    return lines


def _verify_evidence(rows, reasons, files, stored=()):
    paths = {r["review_evidence"] for r in rows}
    assert paths == {
        p for p, s in files.items() if s.startswith("# Numbers that are no amount")
    }
    for path in paths:
        expected = _evidence_lines(
            [r for r in rows if r["review_evidence"] == path], reasons, stored
        )
        actual = [line for line in files[path].splitlines() if line]
        assert len(actual) == len(expected)
        for line, wanted in zip(actual, expected, strict=True):
            if wanted is None:
                assert line.startswith("Finding: ")
                assert line.removeprefix("Finding: ").strip().lower() not in (
                    "",
                    "open",
                )
            else:
                assert line == wanted


def test_real_numbers_and_evidence(monkeypatch):
    rows = [r for r in rr.load() if r["reading"] == "no_amount"]
    assert [
        (
            r["citation_path"],
            r["source_text_sha256"],
            r["physical_start"],
            r["text"],
            [[n[k] for k in ("at", "print", "kind", "names")] for n in r["numbers"]],
        )
        for r in rows
    ] == [
        (page["citation_path"], page["sha256"], a, words, items)
        for page in _FIXTURES
        for words, (a, _, items) in zip(_words(page), page["entries"], strict=True)
    ]
    pages = {(p["citation_path"], p["sha256"]): p for p in _FIXTURES}
    assert len(pages) == len(_FIXTURES)
    assert all(("text" in p) != ("stored" in p) for p in _FIXTURES)
    reasons = {
        key: _check_page(monkeypatch, p) if "text" in p else _passed_by(p)
        for key, p in pages.items()
    }
    stored = {key: p["stored"] for key, p in pages.items() if "stored" in p}
    files = {
        str(p.relative_to(rr.ROOT)): p.read_text()
        for p in (rr.ROOT / "docs/review-evidence/reviewed-readings").rglob("*.md")
    }
    _verify_evidence(rows, reasons, files, stored)


def test_evidence_refuses_stale_or_missing_blocks():
    row = dict(
        citation_path="made-up",
        source_text_sha256="first",
        physical_start=0,
        text="Add 5.",
        numbers=[dict(at=4, print="5", kind="label", names="step")],
        review_evidence="a.md",
        reviewer="pending-owner-review",
    )
    reasons = {("made-up", "first"): {(4, 5): "stands beside another listed number"}}
    lines = _evidence_lines([row], reasons)
    doc = "\n".join(lines)
    good = {"a.md": doc}
    _verify_evidence([row], reasons, good)
    second = row | {"source_text_sha256": "second"}
    editions = _evidence_lines([row, second], reasons)
    _verify_evidence([row, second], reasons, {"a.md": "\n".join(editions)})
    for files in (
        {},
        good | {"orphan.md": doc},
        {"a.md": doc + "\n" + doc},
        {"a.md": doc.replace("Add", "Old") + "\n" + doc},
        {"a.md": "\n".join(lines[:-2] + lines[-1:])},
    ):
        with pytest.raises(AssertionError):
            _verify_evidence([row], reasons, files)
    with pytest.raises(AssertionError):
        _verify_evidence(
            [row, second],
            reasons,
            {
                "a.md": "\n".join(
                    line for line in editions if line != "## Text `second`"
                )
            },
        )
    with pytest.raises(AssertionError):
        _verify_evidence([row | {"reviewer": "reader"}], reasons, good)
    with pytest.raises(AssertionError):
        _verify_evidence([row], reasons, good, {("made-up", "first"): "row 1"})


def test_control_unlisted_citation():
    assert demands(LAW) == ([933], [933])
    assert demands(LAW + " The first 933 dollars of it count.") == ([933, 933], [933])


def test_binding_and_broken_list(monkeypatch):
    row = entry(LAW, cut=True)
    install(monkeypatch, row)
    assert demands(LAW, CITE + "b") == ([933], [933])
    assert demands(LAW + " Another sentence.", CITE) == ([933], [933])
    assert demands(LAW.replace("income means", "income  means")) == ([933], [933])
    install(monkeypatch, dict(row, physical_start=row["physical_start"] + 1))
    assert demands(LAW) == ([933], [933])
    rooms = "Rooms 933 and 944"
    moved = entry(rooms, "933", cut=True)
    install(monkeypatch, moved)
    assert len(rr.number_discharges(CITE, rooms)) == 1
    install(monkeypatch, dict(moved, physical_start=rooms.index("944")))
    assert rr.number_discharges(CITE, rooms) == ()

    def broken():
        return rr.parse("{")

    monkeypatch.setattr(rr, "load", broken)
    assert demands(LAW) == ([933], [933])


def test_same_value(monkeypatch):
    text = LAW + " The first 933 dollars of it count."
    assert demands(text) == ([933, 933], [933])
    install(monkeypatch, dict(entry(text), text=LAW))
    assert demands(text) == ([933], [933])


def synthetic_module(text, formula, values, inputs):
    atom = dict(
        path="versions[0].formula",
        kind="formula",
        source=dict(corpus_citation_path=CITE, excerpt=text),
    )
    rule = dict(
        name="award",
        kind="derived",
        source="99 USC 777(a)",
        dtype="Money",
        entity="Person",
        period="Year",
        versions=[dict(formula=formula, effective_from="2020-01-01")],
        metadata=dict(proof=dict(atoms=[atom])),
    )
    return _analysis(
        text,
        rules=[rule],
        inputs=[
            dict(name=n, dtype="Money", entity="Person", period="Year")
            for n in inputs[0]
        ],
        cases=[
            dict(period="2021", input=given, output=dict(award=value))
            for given, value in zip(inputs, values, strict=True)
        ],
    ).issues


@pytest.mark.parametrize("words", ["plus the income", "increased by any amount"])
@pytest.mark.parametrize(
    "operator,values", [("+", [20, 30]), ("-", [20, 10]), ("", [20, 20])]
)
def test_the_formula_check_asks_the_same(monkeypatch, words, operator, values):
    """933 is the only number that the clause gives a formula, and it is listed."""

    text = LAW.replace("plus the income", words)
    assert words in text

    def findings():
        formula = "adjusted_gross_income" + (
            f" {operator} excluded_income" if operator else ""
        )
        issues = synthetic_module(
            text,
            formula,
            values,
            [dict(adjusted_gross_income=20, excluded_income=x) for x in (0, 10)],
        )
        unnamed = sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id
        rest = [(issue.check, str(issue)) for issue in issues if issue.check != unnamed]
        return len(issues) - len(rest), rest

    unnamed, before = findings()
    assert unnamed == 1
    assert sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id in [
        check for check, _ in before
    ]
    install(monkeypatch, entry(text))
    assert findings() == (0, before)


def test_threshold(monkeypatch):
    text = "This applies if the household has more than 3 members."

    def boundaries():
        return [
            str(i)
            for i in synthetic_module(text, "members", [5], [dict(members=5)])
            if i.check == sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id
        ]

    before = boundaries()
    assert before
    assert any("3" in message for message in before)
    row = entry(text, "3", kind="label")
    install(monkeypatch, row)
    assert boundaries() == before
    assert not rr.numeric([row])
    assert not rr.lookup(CITE, text)
    assert not rr.inventory_positions(CITE, text)
