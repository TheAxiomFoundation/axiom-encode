"""The Belgian numeric profile may add only locally stated percentage rates."""

import json
import string
from functools import partial

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import validator_pipeline as gate
from axiom_encode.harness.source_completeness import (
    complete_source_numeric_recall_occurrences,
)


def _citation(country):
    return f"{country}/statute/example/1"


def _grounds(text, value, dtype, country="be"):
    content = json.dumps(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "rate",
                    "kind": "parameter",
                    "dtype": dtype,
                    "versions": [
                        {"effective_from": "2026-01-01", "formula": str(value)}
                    ],
                }
            ],
        }
    )
    return not gate.find_ungrounded_numeric_issues(
        content, source_text=text, source_citation_path=_citation(country)
    )


def _issues(text, value, country="be"):
    citation = _citation(country)
    return [
        issue.replace(citation, "<source>")
        for issue in gate._find_source_text_value_issues(
            source_label=citation,
            source_text=text,
            value_name="rate",
            expected_value=value,
        )
    ]


def _tokens(text, profile):
    return gate._tokenize_numeric_occurrences_from_text(text, profile=profile)


def _recall(text, profile):
    return complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=_citation("be"),
        extract_numeric_occurrences=partial(
            gate.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
    )


def _assert_legacy(text, value, marker, country="be"):
    # Replace just the final marker, leaving any earlier definition in place.
    variants = [text]
    if marker:
        prefix, matched, suffix = text.rpartition(marker)
        assert matched
        variants.append(prefix + "%" + suffix)
    for source in variants:
        for dtype in ("Rate", "Number"):
            assert _grounds(source, value, dtype, country) == _grounds(
                source, value, dtype, "us"
            ), source
        assert _issues(source, value, country) == _issues(source, value, "us"), source
        assert _tokens(source, "be-BE") == _tokens(source, "legacy"), source


# Keep the figure separate so the property test inserts tokens outside any
# parentheses, including in "suspendu (pour ...)".
_POSITIVES = (
    ("suspendu (pour ", "28", " pour cent) pour", 0.28, "be"),
    ("suspendu de ", "28", " pourcent", 0.28, "be"),
    ("", "(14,75)", " p.c.du montant", 0.1475, "be"),
    ("tarief ", "9", " procent", 0.09, "be"),
    ("tarief ", "9", " pct.", 0.09, "be"),
    ("augmentées de ", "20", " pour cent pour chaque enfant", 0.20, "be"),
    ("Der Satz beträgt ", "15", " v. H.", 0.15, "be-dg"),
    ("taux de ", "1,250", " pour cent du montant", 0.0125, "be"),
    ("taux de ", "(0,125)", " pour cent du montant", 0.00125, "be"),
)


@pytest.mark.parametrize("lead,figure,tail,value,country", _POSITIVES)
def test_belgian_percent_table(lead, figure, tail, value, country):
    text = lead + figure + tail
    for dtype in ("Rate", "Number"):
        assert not _grounds(text, value, dtype, "us")
        assert _grounds(text, value, dtype, country)
    assert not _issues(text, value, country)


def test_belgian_profile_requires_canonical_country():
    for jurisdiction in ("ben", "bel", "BE", "be_x", "be-x", "fr", "ca", "us", "uk"):
        assert (
            gate._numeric_profile_for_citation_path(_citation(jurisdiction)) == "legacy"
        )
    for jurisdiction in ("be", "be-dg", "be-wal", "be-bru", "be-vlg", "be-wal-fr"):
        assert (
            gate._numeric_profile_for_citation_path(_citation(jurisdiction)) == "be-BE"
        )
        assert _grounds(
            "een tarief van 2,5 procent van het bedrag", 0.025, "Rate", jurisdiction
        )
    assert not gate._has_malformed_profiled_numeric_envelope(
        "1.2345,6", profile="be-BE"
    )


@pytest.mark.parametrize(
    "text,value,marker",
    (
        ("pour (75) p.c. remboursés", 0.75, "p.c."),
        ("taux de (1,250) pour cent du montant", 0.0125, "pour cent"),
        ("tarief 9 euro", 0.09, None),
        ("suspendu de 28 jours", 0.28, None),
        ("2 pour cent kilogrammes", 0.02, "pour cent"),
        ("Le montant est diminué de moins 14,75 pour cent.", 0.1475, "pour cent"),
        (
            "pct. means precinct. The officers of the 28 pct. shall report.",
            0.28,
            "pct.",
        ),
    ),
)
def test_unmarked_or_ambiguous_table_rows(text, value, marker):
    _assert_legacy(text, value, marker)
    assert not _grounds(text, value, "Rate")


def test_legacy_rate_readings_survive():
    for text, value, country in (
        ("La cotisation est de 1 / 2 p.c.", 0.02, "be"),
        ("le taux est de 5 à 10 p.c. du montant", 0.05, "be"),
        ("point,28 Prozent", 0.28, "be-dg"),
        ("Het percentage bedraagt 2,5 % van het bedrag.", 0.25, "be-vlg"),
        ("un droit de 1 (10) à 2 % du montant", 0.01, "be"),
    ):
        for dtype in ("Rate", "Number"):
            assert _grounds(text, value, dtype, "us")
            assert _grounds(text, value, dtype, country)
        assert _issues(text, value, country) == _issues(text, value, "us")
        twin = text.replace("p.c.", "%").replace("Prozent", "%")
        _assert_legacy(twin, value, None, country)
        baseline = _tokens(text, "legacy").grounding
        assert _tokens(text, "be-BE").grounding[: len(baseline)] == baseline


_ROUND_13 = (
    "1 plus",
    "1 fois",
    "1 ×",
    "EUR",
    "négatif",
    "negatief",
    "negativ",
    "1 divisé par",
    "1 sur",
    "1 gedeeld door",
    "1 geteilt durch",
    "m\u200boins",
    "móins",
    "op",
    "durch",
    "minder",
    "weniger",
    "mn",
    "≈",
    "≤",
    ">",
    "=",
)
_ROUND_12 = (
    "moins",
    "min",
    "minus",
    "−",
    "1 +",
    "1 ＋",
    "€",
    "1 ÷",
    "1 /",
    "(1) :",
    "1 :",
    "1 EUR :",
    "base :",
)
_LABELS = ("§", "n°", "1°", "Punkt", "article", "annexe", "1er", "2e")


@pytest.mark.parametrize("token", (*_ROUND_12, *_ROUND_13, *_LABELS))
def test_signed_divided_and_labelled_figures_follow_legacy(token):
    if token in {"min", "negatief", "1 gedeeld door", "op", "minder"}:
        lead, marker, basis, country = (
            "Het tarief is",
            "procent",
            " van het bedrag",
            "be-vlg",
        )
    elif token in {"minus", "negativ", "1 geteilt durch", "durch", "weniger"}:
        lead, marker, basis, country = (
            "Der Satz beträgt",
            "v. H.",
            " des Betrags",
            "be-dg",
        )
    else:
        lead, marker, basis, country = (
            "Le taux est de",
            "pour cent",
            " du montant",
            "be",
        )
    _assert_legacy(f"{lead} {token} 28 {marker}.", 0.28, marker, country)
    for suffix in ("", basis):
        _assert_legacy(
            f"{lead} {token} (14,75) {marker}{suffix}.", 0.1475, marker, country
        )
    if token in ("EUR", "€"):
        _assert_legacy(
            f"Le montant est de {token} (14,75) pour cent du montant.",
            0.1475,
            "pour cent",
        )
    if token == "base :":
        _assert_legacy("Le quotient est base : (14,75) pour cent.", 0.1475, "pour cent")


@pytest.mark.parametrize(
    "text,marker,value",
    (
        (
            "p.c. means per capita. The annual consumption is (14,75) p.c.",
            "p.c.",
            0.1475,
        ),
        ("The annual consumption is (14,75) p.c.", "p.c.", 0.1475),
        ("The officers of the 28 pct shall report.", "pct", 0.28),
        (
            "p.c. means per capita. Le taux est de (14,75) p.c. du montant.",
            "p.c.",
            0.1475,
        ),
        (
            "p.\u00a0c. means per capita. Le taux est de (14,75) p.c. du montant.",
            "p.c.",
            0.1475,
        ),
        (
            "The unit is per capita (p.c.). The amount is (14,75) p.c. du montant.",
            "p.c.",
            0.1475,
        ),
        ("PCT means precinct. The rate is 28 pct. of income.", "pct.", 0.28),
        (
            "The first 5 pct. refers to the Fifth Precinct. The rate is 31 pct. of income.",
            "pct.",
            0.31,
        ),
        (
            "The rate is 28 pct.; this abbreviation means precinct. The rate is 31 pct. of income.",
            "pct.",
            0.31,
        ),
        (
            "The officers of the 28 pct shall report. The rate is 31 pct. of income.",
            "pct.",
            0.31,
        ),
        (
            "p.c. means per capita. Le taux est de 5 pour cent et 3 p.c. du montant.",
            "pour cent",
            0.05,
        ),
        ("tarief 9 PCT.", "PCT.", 0.09),
        ("Der Satz beträgt 15 v.h.", "v.h.", 0.15),
    ),
)
def test_ambiguous_abbreviations_follow_legacy(text, marker, value):
    _assert_legacy(text, value, marker)


_PERMITTED_WORDS = (
    "de",
    "d'",
    "d’",
    "à",
    "pour",
    "van",
    "von",
    "of",
    "tarief",
    "beträgt",
    "bedraagt",
    "is",
    "taux de",
    "Satz von",
    "est de",
)
_INSERTIONS = (
    *_ROUND_12,
    *_ROUND_13,
    *_LABELS,
    *_PERMITTED_WORDS,
    "plus",
    "fois",
    "divisé",
    "par",
    "sur",
    "gedeeld",
    "door",
    "geteilt",
    "−",
    "+",
    "×",
    "＋",
    "÷",
    "/",
    ":",
    "≠",
    "<",
    "≥",
    "£",
    "$",
    "¥",
    "1",
    "⅓",
    "mille et",
    "négative",
    "een",
    "zwei",
    "honderd en",
    "point",
    "virgule",
    "komma",
    "punt",
    "dé",
    "d\u200be",
    "d\u0301e",
    "dè",
    "póur",
    "po\u200bur",
    "vón",
    "v\u200ban",
    "taríef",
    "tari\u200bef",
    "betrag\u200bt",
    "bedráagt",
    "íś",
    "i\u200bs",
    "iſ",
    "x\u200bde",
    "d\u200b'",
    "à\u200b",
    "de\u0301",
)


@pytest.mark.parametrize("lead,figure,tail,value,country", _POSITIVES)
@settings(derandomize=True, deadline=None, max_examples=60)
@given(
    token=st.one_of(
        st.sampled_from(_INSERTIONS),
        st.text(string.ascii_lowercase, min_size=1, max_size=15),
        st.integers(min_value=0, max_value=99999).map(str),
    )
)
def test_inserted_token_limits_percentage_evidence(
    lead, figure, tail, value, country, token
):
    digits = figure.strip("()")
    for shown in (digits, f"({digits})"):
        text = f"{lead}{token} {shown}{tail}"
        baseline = _tokens(text, "legacy")
        for jurisdiction, expected in (
            ("us", "legacy"),
            ("uk", "legacy"),
            ("de", "de-DE"),
        ):
            profile = gate._numeric_profile_for_citation_path(_citation(jurisdiction))
            assert _tokens(text, profile) == _tokens(text, expected)
        actual = _tokens(text, gate._numeric_profile_for_citation_path(_citation("be")))
        assert actual == _tokens(
            text, gate._numeric_profile_for_citation_path(_citation(country))
        )
        assert actual == _tokens(text, "be-BE")
        if token not in _PERMITTED_WORDS:
            assert actual == baseline
            assert _issues(text, value) == _issues(text, value, "us")
        else:
            assert actual.grounding[: len(baseline.grounding)] == baseline.grounding
            for item in actual.grounding[len(baseline.grounding) :]:
                assert item.has_rate_context and item.value == pytest.approx(value)
        if gate.numeric_value_is_grounded(
            value, actual.grounding
        ) and not gate.numeric_value_is_grounded(value, baseline.grounding):
            assert token in _PERMITTED_WORDS


@pytest.mark.parametrize("lead", _PERMITTED_WORDS)
def test_permitted_lead_alone_or_with_opener(lead):
    for figure in ("14,75", "(14,75)"):
        assert _grounds(f"{lead} {figure} pour cent du montant.", 0.1475, "Rate")
        assert _grounds(f"{lead} « {figure} pour cent »", 0.1475, "Number")
        for insertion in ("plus ", "plus « ", "moins [", "1 × (", "&minus; ", " "):
            source = f"{lead} {insertion}{figure} pour cent du montant."
            assert _tokens(source, "be-BE") == _tokens(source, "legacy")


@pytest.mark.parametrize(
    "text,value",
    (
        ("d'(14,75) pour cent", 0.1475),
        ("d’(14,75) pour cent", 0.1475),
        ("ten minste 60 pct. genieten", 0.6),
        ("ten minste 60 pct genieten", 0.6),
        ("tarief van (0,5) pct.", 0.005),
        ("The rate is 5 pct of income", 0.05),
        ("taux de 2,5 pourcents.", 0.025),
        ("taux de 2,5 pour-cent.", 0.025),
        ("taux de 28\u00a0POUR CENT", 0.28),
        ("tarief 9\u202fprocenten", 0.09),
        ("tarief 9 procentpunt", 0.09),
        ("tarief 9 procentpunten", 0.09),
        ("Satz von (2,5) v.H.", 0.025),
        ("Satz von (2,5) Prozent", 0.025),
        ("Satz von (2,5) vom Hundert", 0.025),
        ("Satz von (2,5) Prozentpunkte", 0.025),
        ("Satz von (2,5) Beitragssatzpunkte", 0.025),
        ("taux de (31,500000) pour cent", 0.315),
    ),
)
def test_markers_in_affirmative_context(text, value):
    assert _grounds(text, value, "Rate")
    assert not _issues(text, value)
    assert gate.numeric_value_is_grounded(value, _tokens(text, "be-BE").grounding)


@pytest.mark.parametrize(
    "figure,gap,value",
    (
        ("28", "  ", 0.28),
        ("28", "\t", 0.28),
        ("28", "\n", 0.28),
        ("28", "\u2009", 0.28),
        ("28", " \u00a0", 0.28),
        ("２,５", " ", 0.025),
        ("1 250", " ", 2.5),
        ("1.250", " ", 12.5),
        ("1'250", " ", 2.5),
        ("1/2", " ", 0.02),
        ("1 ÷ 2", " ", 0.02),
        ("(1,250)", " ", 0.0125),
        ("(75)", " ", 0.75),
        ("( 14,75 )", " ", 0.1475),
        ("(14.75)", " ", 0.1475),
        ("31,500000", " ", 0.315),
        ("0009", " ", 0.09),
        ("0", " ", 0.0),
    ),
)
def test_unsupported_figures_retain_both_streams(figure, gap, value):
    _assert_legacy(f"taux de {figure}{gap}pour cent", value, "pour cent")


def test_no_table_or_cross_figure_credit():
    for text in (
        "taux de 28 pour cent | 5",
        "| taux de 28 pour cent",
        "| Taux (pour cent) | Valeur |\n| --- | --- |\n| 28 | 200 |",
        "taux de 28 (2) pour cent",
        "mille et 28 pour cent",
        "taux de 28 pour cent kilogrammes",
    ):
        _assert_legacy(text, 0.28, "pour cent")
    assert _grounds("| autre |\ntaux de 28 pour cent", 0.28, "Rate")


@pytest.mark.parametrize(
    "continuation",
    (
        " kilogrammes",
        " deux cents kilogrammes",
        " mille habitants",
        " millions d'euros",
        " de (10) kilogrammes",
        ", (10) kilogrammes",
        ", 1.000.000 kilogrammes",
        " (100) kilogrammes",
        " et demi kilogrammes",
        " à deux cents kilogrammes",
        " du 2026-01-01",
        " du 15.03.2026.",
        " et 3 pour cent kilogrammes",
        ",\n3 pour cent kilogrammes",
        " et 3 p.c.,\n4 pour cent kilogrammes",
        " en tout",
        "-mille habitants",
        ".000 kilogrammes",
        " de quelques kilogrammes",
    ),
)
def test_pour_cent_needs_a_closing_context(continuation):
    for figure in ("2,5", "(2,5)"):
        _assert_legacy(
            f"un droit de {figure} pour cent{continuation}", 0.025, "pour cent"
        )


def test_shared_list_closing_context(monkeypatch):
    source = "2 pour cent, 3 pour cent et 4 pour cent du montant"
    for value in (0.02, 0.03, 0.04):
        assert _grounds(source, value, "Rate")
    closing = gate._FRENCH_RATE_CLOSING
    positions = set()

    class CountingClosing:
        def match(self, text, position):
            assert position not in positions
            positions.add(position)
            return closing.match(text, position)

    monkeypatch.setattr(gate, "_FRENCH_RATE_CLOSING", CountingClosing())
    text = "2 pour cent" + " et 3 pour cent" * 6399 + " kilogrammes"
    assert not gate._belgian_percent_rates(text)
    assert len(positions) == 6400


def test_verification_checks_legacy_first_and_only_adds_scalars(monkeypatch):
    source = "La cotisation est de 14,75 pour cent. Plafond de 2500 euros."
    assert _issues(source, 0.1475, "us")
    assert not _issues(source, 0.1475)
    values = {"rate": 0.1475, "cap": 2500}
    assert _issues(source, values) == _issues(source, values, "us")

    def unexpected(_text):
        pytest.fail("legacy already verified this scalar")

    monkeypatch.setattr(gate, "_belgian_percent_rates", unexpected)
    assert not _issues("Le taux est de moins 28 pour cent. Plafond de 400 euros.", 0.28)


def test_recall_excludes_zero_and_preserves_division_operand():
    source = "Le taux est de 0 pour cent. Le plafond est de 5 euros."
    assert [item.value for item in _recall(source, "legacy")] == [5.0]
    assert _recall(source, "be-BE") == _recall(source, "legacy")
    assert not _recall("Le taux est de 0 pour cent.", "be-BE")
    _assert_legacy(source, 0.0, "pour cent")
    source = "Le taux est de 1 ÷ 2 pour cent du montant."
    _assert_legacy(source, 0.02, "pour cent")
    main = _recall(source, "legacy")
    assert any(i.raw == "÷ 2" and i.span == (17, 20) for i in main)
    assert _recall(source, "be-BE") == main


def test_recall_preserves_overlap_and_distinct_values():
    for source, old_span, old_value, new_span in (
        ("« 1,250Prozentpunkten sur deux", (2, 4), 1.0, (2, 7)),
        ("taux de 1,250 pour cent", (8, 13), 1250, (8, 13)),
    ):
        main = _recall(source, "legacy")
        assert [(item.span, item.value) for item in main] == [(old_span, old_value)]
        first, second = _recall(source, "be-BE")
        assert (first,) == main
        assert (second.span, second.value, second.has_rate_context) == (
            new_span,
            1.25,
            True,
        )


def test_recall_retypes_exact_plain_entry_in_place():
    source = "tarief 9 procent; 7 personen"
    main = _recall(source, "legacy")
    belgian = _recall(source, "be-BE")
    assert belgian[1:] == main[1:]
    assert [(item.span, item.value, item.has_rate_context) for item in belgian] == [
        ((7, 8), 9.0, True),
        ((18, 19), 7.0, False),
    ]
