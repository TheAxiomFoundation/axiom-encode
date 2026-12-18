"""The Belgian numeric profile may add only locally stated percentage rates."""

import json
import re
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


def _grounds(text, value, dtype, country="be", *, excerpt=None):
    payload = {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": "rate",
                "kind": "parameter",
                "dtype": dtype,
                "versions": [{"effective_from": "2026-01-01", "formula": str(value)}],
            }
        ],
    }
    citation = _citation(country)
    if excerpt is not None:
        source = {"corpus_citation_path": citation, "excerpt": excerpt}
        atom = {"path": "versions[0].formula", "source": source}
        payload["module"] = {"source_verification": {"corpus_citation_path": citation}}
        payload["rules"][0]["metadata"] = {"proof": {"atoms": [atom]}}
        return not gate.find_ungrounded_numeric_issues_scoped(
            json.dumps(payload),
            module_source_text=text,
            module_citation_path=citation,
            proof_source_texts={citation: text},
        )
    return not gate.find_ungrounded_numeric_issues(
        json.dumps(payload), source_text=text, source_citation_path=citation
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


# Keep the figure separate so insertions stay outside its parentheses.
_POSITIVES = (
    ("pour ", "28", " pour cent pour chaque enfant", 0.28, "be"),
    ("La cotisation est de ", "28", " pourcent", 0.28, "be"),
    ("de ", "(14,75)", " p.c.du montant", 0.1475, "be"),
    ("tarief ", "9", " procent", 0.09, "be-vlg"),
    ("tarief ", "9", " pct.", 0.09, "be"),
    ("Le taux est de ", "20", " pour cent pour chaque enfant", 0.20, "be"),
    ("Der Satz beträgt ", "15", " v. H.", 0.15, "be-dg"),
    ("taux de ", "1,250", " pour cent du montant", 0.0125, "be"),
    ("taux de ", "(0,125)", " pour cent du montant", 0.00125, "be"),
)


@pytest.mark.parametrize("lead,figure,tail,value,country", _POSITIVES)
def test_belgian_percent_table(lead, figure, tail, value, country):
    text = "Annexe. " + lead + figure + tail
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
            "Bijlage: het tarief van 2,5 procent van het bedrag",
            0.025,
            "Rate",
            jurisdiction,
        )
    assert not gate._has_malformed_profiled_numeric_envelope(
        "1.2345,6", profile="be-BE"
    )


@pytest.mark.parametrize(
    "text,value,marker",
    (
        ("suspendu (pour 28 pour cent) pour", 0.28, "pour cent"),
        ("suspendu de 28 pourcent", 0.28, "pourcent"),
        ("(14,75) p.c.du montant", 0.1475, "p.c."),
        ("tarief 9 procent", 0.09, "procent"),
        ("tarief 9 pct.", 0.09, "pct."),
        ("augmentées de 20 pour cent pour chaque enfant", 0.20, "pour cent"),
        ("Der Satz beträgt 15 v. H.", 0.15, "v. H."),
        ("taux de 1,250 pour cent du montant", 0.0125, "pour cent"),
        ("taux de (0,125) pour cent du montant", 0.00125, "pour cent"),
        ("ten minste 60 pct. genieten", 0.6, "pct."),
        ("ten minste 60 pct genieten", 0.6, "pct"),
        ("Bijlage: ten minste 60 pct. genieten", 0.6, "pct."),
        ("Bijlage: ten minste 60 pct genieten", 0.6, "pct"),
        ("« 1,250Prozentpunkten sur deux", 0.0125, "Prozentpunkten"),
        ("tarief 9 procent; 7 personen", 0.09, "procent"),
        ("2 pour cent, 3 pour cent et 4 pour cent du montant", 0.04, "pour cent"),
    ),
)
def test_unbounded_percentages_follow_legacy(text, value, marker):
    _assert_legacy(text, value, marker)


# The left and right parts join at the exact start of the proof excerpt.
@pytest.mark.parametrize(
    "left,excerpt,country",
    (
        ("Le montant est diminué de moins ", "14,75 pour cent.", "be"),
        ("Le montant est diminué de moins ", "(14,75) pour cent.", "be"),
        *(
            (f"Le taux est de {op} ", "(14,75) pour cent du montant.", "be")
            for op in ("1 fois", "1 divisé par", "1 plus", "moins ;", "1 ;")
        ),
        ("Le montant est de EUR ", "(14,75) pour cent du montant.", "be"),
        ("Le taux est de négatif ", "28 pour cent.", "be"),
        ("Het tarief is negatief ", "(14,75) procent van het bedrag.", "be-vlg"),
        ("Der Satz beträgt negativ ", "(14,75) v. H. des Betrags.", "be-dg"),
        ("Der Satz beträgt minus ", "28 v. H. des Betrags.", "be-dg"),
        ("Le taux d'intérêt négatif ", "de (14,75) pour cent du montant.", "be"),
        ("Un taux négatif ", "de 28 pour cent du montant.", "be"),
        *(
            (left, f"{lead} {figure} {tail}", country)
            for left, lead, tail, country in (
                ("Een negatief ", "tarief van", "procent van het bedrag.", "be-vlg"),
                ("Ein negativer ", "Satz von", "v. H. des Betrags.", "be-dg"),
            )
            for figure in ("(14,75)", "28")
        ),
        ("A negative ", "rate of (14,75) pct. of income.", "be"),
        *(
            (f"Le taux {op} ", "de (14,75) pour cent du montant.", "be")
            for op in ("est l'inverse", "est le double", "est 1", "n'est pas")
        ),
        *(
            (
                f"Le montant est {comparison} ",
                f"{lead} (14,75) pour cent du revenu.",
                "be",
            )
            for comparison, lead in (
                ("inférieur", "à"),
                ("supérieur", "à"),
                ("de moins", "de"),
                ("de plus", "de"),
            )
        ),
        ("Le taux peut aller jusqu'", "à (14,75) pour cent du montant.", "be"),
    ),
)
def test_whole_and_scoped_percentage_witnesses(left, excerpt, country):
    value = 0.28 if "28" in excerpt else 0.1475
    text = left + excerpt
    assert gate._source_evidence_fragment_is_body_bound(excerpt, text)
    for dtype in ("Rate", "Number"):
        assert _grounds(text, value, dtype, country, excerpt=excerpt) == _grounds(
            text, value, dtype, "us", excerpt=excerpt
        )
    for source in (text, "Annexe. " + text, excerpt):
        _assert_legacy(source, value, None, country)


@pytest.mark.parametrize(
    "clause",
    [
        "moins\nde",
        "moins de",
        "négatif de",
        "moins ;",
        "moins (de",
        "augmentées de",
        "le le taux est de",
    ],
)
def test_percentage_clause_cannot_hide_a_modifier(clause):
    _assert_legacy(
        f"Annexe. {clause} (14,75) pour cent du montant.", 0.1475, "pour cent"
    )


@pytest.mark.parametrize(
    "text,marker,country",
    [
        (
            "Een negatief\ntarief van (14,75) procent van het bedrag.",
            "procent",
            "be-vlg",
        ),
        ("Ein negativer\r\nSatz von (14,75) v. H. des Betrags.", "v. H.", "be-dg"),
    ],
)
def test_wrapped_negative_rate_follows_legacy(text, marker, country):
    _assert_legacy(text, 0.1475, marker, country)


@pytest.mark.parametrize("separator", [", ", " et ", " ou ", " en ", " und "])
def test_percentage_list_requires_an_accepted_predecessor(separator):
    rest = f"9 procent{separator}7 procent{separator}3 procent"
    for lead in (
        "",
        "tarief ",
        "Bijlage: negatief tarief van ",
        "Bijlage: tarief 0 procent" + separator,
        "Bijlage: tarief 31,500000 procent" + separator,
    ):
        _assert_legacy(lead + rest, 0.03, "procent", "be-vlg")
    for rate in (0.09, 0.07, 0.03):
        assert _grounds("Bijlage: tarief " + rest, rate, "Rate", "be-vlg")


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
    _assert_legacy("Annexe. " + text, value, marker)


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
    "negative",
    "negativer",
    "inverse",
    "double",
    "inférieur",
    "supérieur",
    "jusqu",
    "jusqu'à",
    "pas",
    "niet",
    "nicht",
    "not",
    "moins de",
    "plus de",
    "n'est pas de",
    "ten minste",
    "augmentées",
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
    vocabulary = set("le la het der the taux cotisation tarief satz rate est".split())
    vocabulary.update(
        word.lower() for phrase in _PERMITTED_WORDS for word in phrase.split()
    )
    words = lead.split()
    digits = figure.strip("()")
    for position in range(len(words) + 1):
        clause = words[:position] + token.split() + words[position:]
        # A colon starts another clause. The signed/labelled cases also
        # exercise colons immediately before the figure, with no lead.
        prefix = "Annexe. " + " ".join(clause) + " "
        remaining = prefix.rpartition(":")[2].split() if ":" in prefix else clause
        permitted = 1 <= len(remaining) <= 4 and all(
            word.lower() in vocabulary for word in remaining
        )
        for shown in (digits, f"({digits})"):
            text = f"{prefix}{shown}{tail}"
            baseline = _tokens(text, "legacy")
            for jurisdiction, expected in (
                ("us", "legacy"),
                ("uk", "legacy"),
                ("de", "de-DE"),
            ):
                profile = gate._numeric_profile_for_citation_path(
                    _citation(jurisdiction)
                )
                assert profile == expected
                assert _tokens(text, profile) == _tokens(text, expected)
            actual = _tokens(
                text, gate._numeric_profile_for_citation_path(_citation("be"))
            )
            assert actual == _tokens(
                text, gate._numeric_profile_for_citation_path(_citation(country))
            )
            assert actual == _tokens(text, "be-BE")
            if not permitted:
                assert actual == baseline
                assert _issues(text, value) == _issues(text, value, "us")
            else:
                assert actual.grounding[: len(baseline.grounding)] == baseline.grounding
                for item in actual.grounding[len(baseline.grounding) :]:
                    assert item.has_rate_context and item.value == pytest.approx(value)
            if gate.numeric_value_is_grounded(
                value, actual.grounding
            ) and not gate.numeric_value_is_grounded(value, baseline.grounding):
                assert permitted


@pytest.mark.parametrize("lead,figure,tail,value,country", _POSITIVES)
def test_percentage_excerpt_never_gains_evidence(lead, figure, tail, value, country):
    for prefix in ("Annexe. ", "Annexe. moins "):
        source = prefix + lead + figure + tail
        whole = gate._belgian_percent_rates(source)
        for start in re.finditer(r"\b|(?=\()", source):
            excerpt = source[start.start() :]
            for item in gate._belgian_percent_rates(excerpt):
                assert any(
                    other.value == item.value
                    and other.start == start.start() + item.start
                    for other in whole
                )
            if start.start() > source.index("."):
                assert _tokens(excerpt, "be-BE") == _tokens(excerpt, "legacy")


@pytest.mark.parametrize("lead", _PERMITTED_WORDS)
def test_permitted_lead_alone_or_with_opener(lead):
    for figure in ("14,75", "(14,75)"):
        assert _grounds(
            f"Annexe. {lead} {figure} pour cent du montant.", 0.1475, "Rate"
        )
        assert _grounds(f"Annexe. [{lead} {figure} pour cent]", 0.1475, "Number")
        for insertion in ("plus ", "plus « ", "moins [", "1 × (", "&minus; ", " "):
            source = f"Annexe. {lead} {insertion}{figure} pour cent du montant."
            assert _tokens(source, "be-BE") == _tokens(source, "legacy")


@pytest.mark.parametrize(
    "text,value",
    (
        ("d'(14,75) pour cent", 0.1475),
        ("d’(14,75) pour cent", 0.1475),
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
    text = "Annexe: " + text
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
    for prefix in ("", "Annexe. "):
        _assert_legacy(f"{prefix}taux de {figure}{gap}pour cent", value, "pour cent")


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
        _assert_legacy("Annexe. " + text, 0.28, "pour cent")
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
        _assert_legacy(
            f"Annexe. taux de {figure} pour cent{continuation}", 0.025, "pour cent"
        )


def test_shared_list_closing_context(monkeypatch):
    source = "Annexe: taux de 2 pour cent, 3 pour cent et 4 pour cent du montant"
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
    text = "Annexe: taux de 2 pour cent" + " et 3 pour cent" * 6399 + " kilogrammes"
    assert not gate._belgian_percent_rates(text)
    assert len(positions) == 6400


def test_verification_checks_legacy_first_and_only_adds_scalars(monkeypatch):
    source = "Annexe. La cotisation est de 14,75 pour cent. Plafond de 2500 euros."
    assert _issues(source, 0.1475, "us")
    assert not _issues(source, 0.1475)
    values = {"rate": 0.1475, "cap": 2500}
    assert _issues(source, values) == _issues(source, values, "us")

    def unexpected(_text):
        pytest.fail("legacy already verified this scalar")

    monkeypatch.setattr(gate, "_belgian_percent_rates", unexpected)
    assert not _issues("Le taux est de moins 28 pour cent. Plafond de 400 euros.", 0.28)


@pytest.mark.parametrize("prefix", ["", "Annexe. "])
def test_recall_excludes_zero_and_preserves_division_operand(prefix):
    source = prefix + "Le taux est de 0 pour cent. Le plafond est de 5 euros."
    assert [item.value for item in _recall(source, "legacy")] == [5.0]
    assert _recall(source, "be-BE") == _recall(source, "legacy")
    assert not _recall(prefix + "Le taux est de 0 pour cent.", "be-BE")
    _assert_legacy(source, 0.0, "pour cent")
    source = prefix + "Le taux est de 1 ÷ 2 pour cent du montant."
    _assert_legacy(source, 0.02, "pour cent")
    main = _recall(source, "legacy")
    assert any(
        i.raw == "÷ 2" and i.span == (17 + len(prefix), 20 + len(prefix)) for i in main
    )
    assert _recall(source, "be-BE") == main


def test_recall_preserves_overlap_and_distinct_values():
    for source, old_span, old_value, new_span in (
        ("A: de 1,250Prozentpunkten sur deux", (6, 8), 1.0, (6, 11)),
        ("A: taux de 1,250 pour cent", (11, 16), 1250, (11, 16)),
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
    source = "A: tarief 9 procent; 7 personen"
    main = _recall(source, "legacy")
    belgian = _recall(source, "be-BE")
    assert belgian[1:] == main[1:]
    assert [(item.span, item.value, item.has_rate_context) for item in belgian] == [
        ((10, 11), 9.0, True),
        ((21, 22), 7.0, False),
    ]
