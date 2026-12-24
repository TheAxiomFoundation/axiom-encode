"""The exception-pair finding names an imported value that hides the pair (#2835).

The check has no value for another module's output, so it can't run a formula that
reads one, and it takes no pair of cases for it. The finding stays; it says why.
The sources and modules are made up.
"""

from __future__ import annotations

import hashlib

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import local_pair_source_evidence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport

CITATION = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
PROVIDER = "us:statutes/99/9998"
SOURCE = (
    "Each class of income keeps its proportion unless the terms of the trust "
    "allocate classes of income to beneficiaries."
)
GATE = "trust_is_covered"
TERMS = "trust_terms_allocate_classes_of_income_to_beneficiaries"
NOTE = "reads the imported value"


def _judgment(name, formula, dtype="Judgment"):
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": dtype,
        "period": "Year",
        "source": CITATION,
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
    }


def _finding(
    rules,
    cases,
    *,
    imports=(GATE,),
    dtype="Judgment",
    source=SOURCE,
    local=(),
    provider=None,
):
    exports = [_judgment(name, "fact", dtype) for name in imports]
    provider = provider or yaml.safe_dump({"format": "rulespec/v1", "rules": exports})
    uris = [f"{PROVIDER}#{name}" for name in imports]
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "imports": uris,
            "inputs": [
                {"name": n, "entity": "TaxUnit", "dtype": "Boolean", "period": "Year"}
                for n in (TERMS, *local)
            ],
            "rules": rules,
        },
        sort_keys=False,
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        imported_export_bindings=tuple(
            ResolvedImportedExport(
                import_uri=uri,
                canonical_target=uri,
                export_name=name,
                resolved_path="/provider.yaml",
                jurisdiction_root=None,
                content_sha256=hashlib.sha256(provider.encode()).hexdigest(),
                content=provider,
                consumer_imports=tuple(uris),
            )
            for uri, name in zip(uris, imports)
        ),
    )
    found = [
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]
    assert len(found) < 2
    return str(found[0]) if found else None


def _case(inputs, outputs, period="2025"):
    return {
        "period": period,
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {
            f"{MODULE}#{key}": "holds" if value else "not_holds"
            for key, value in outputs.items()
        },
    }


def _pair(name="proportion_applies"):
    return [_case({TERMS: terms}, {name: not terms}) for terms in (False, True)]


def _rule(formula=f"{GATE} and not {TERMS}"):
    return _judgment("proportion_applies", formula)


def test_the_finding_names_the_import_that_hides_the_pair():
    finding = _finding([_rule()], _pair())
    assert finding.count(NOTE) == 1
    assert f"`proportion_applies` {NOTE} `{GATE}`" in finding


def test_an_import_that_must_be_false_is_named_too():
    finding = _finding([_rule(f"not {GATE} and not {TERMS}")], _pair())
    assert f"`proportion_applies` {NOTE} `{GATE}`" in finding


def test_a_local_gate_needs_no_note():
    rules = [_rule(f"local_gate and not {TERMS}")]
    cases = [
        _case({TERMS: terms, "local_gate": True}, {"proportion_applies": not terms})
        for terms in (False, True)
    ]
    assert _finding(rules, cases, local=("local_gate",)) is None


def test_the_named_way_round_meets_the_check():
    rules = [
        _judgment("terms_do_not_allocate_classes_to_beneficiaries", f"not {TERMS}"),
        _rule(f"{GATE} and terms_do_not_allocate_classes_to_beneficiaries"),
    ]
    cases = [
        _case(
            {TERMS: terms},
            {
                "terms_do_not_allocate_classes_to_beneficiaries": not terms,
                "proportion_applies": not terms,
            },
        )
        for terms in (False, True)
    ]
    assert _finding(rules, cases) is None


@pytest.mark.parametrize(
    "cases",
    [
        _pair()[:1],
        # Two days, two changed facts, and a result that doesn't move.
        [_pair()[0], {**_pair()[1], "period": "2026"}],
        [
            _case({TERMS: False, "other": False}, {"proportion_applies": True}),
            _case({TERMS: True, "other": True}, {"proportion_applies": False}),
        ],
        [
            _case({TERMS: terms}, {"proportion_applies": False})
            for terms in (False, True)
        ],
    ],
    ids=["one-case", "two-years", "two-facts", "same-result"],
)
def test_without_a_pair_the_import_is_not_blamed(cases):
    assert NOTE not in _finding([_rule()], cases, local=("other",))


def test_a_reversed_rule_is_not_told_that_its_pair_would_count():
    cases = [
        _case({TERMS: terms}, {"proportion_applies": terms}) for terms in (False, True)
    ]
    assert NOTE not in _finding([_rule(f"{GATE} and {TERMS}")], cases)


def test_a_pair_on_another_fact_does_not_blame_the_import():
    rules = [_rule(f"{GATE} and not weather_is_fine and not {TERMS}")]
    cases = [
        _case({TERMS: False, "weather_is_fine": fine}, {"proportion_applies": not fine})
        for fine in (False, True)
    ]
    assert NOTE not in _finding(rules, cases, local=("weather_is_fine",))


def test_only_the_import_that_hides_the_pair_is_named():
    rule = _rule()
    # An earlier version reads another import.
    rule["versions"].insert(
        0,
        {
            "effective_from": "2020-01-01",
            "effective_to": "2024-12-31",
            "formula": f"trust_is_old and not {TERMS}",
        },
    )
    finding = _finding([rule], _pair(), imports=("trust_is_old", GATE))
    assert f"`proportion_applies` {NOTE} `{GATE}`." in finding


def test_two_imports_that_hide_the_pair_together_are_both_named():
    rules = [_rule(f"{GATE} and trust_is_old and not {TERMS}")]
    finding = _finding(rules, _pair(), imports=(GATE, "trust_is_old"))
    assert f"{NOTE} `trust_is_covered` and `trust_is_old`." in finding


def test_an_imported_amount_is_not_called_a_yes_or_no_value():
    assert NOTE not in _finding([_rule()], _pair(), dtype="Money")


def test_a_rule_that_reads_many_imports_gets_no_note():
    names = (GATE, "trust_is_old", "trust_is_new", "trust_is_big")
    rules = [_rule(" and ".join(names) + f" and not {TERMS}")]
    assert NOTE not in _finding(rules, _pair(), imports=names)


def test_a_condition_whose_pair_went_to_another_condition_blames_no_import():
    source = f"{SOURCE} {SOURCE.replace('Each class', 'Every class')}"
    rules = [_rule(), _judgment("class_keeps_proportion", f"not {TERMS}")]
    cases = [
        _case(
            {TERMS: terms},
            {"proportion_applies": not terms, "class_keeps_proportion": not terms},
        )
        for terms in (False, True)
    ]
    assert NOTE not in _finding(rules, cases, source=source)


def test_a_condition_held_for_its_own_evidence_gets_no_note(monkeypatch):
    monkeypatch.setattr(
        local_pair_source_evidence, "reserves_chart_duty", lambda *_: True
    )
    assert NOTE not in _finding([_rule()], _pair())


def test_a_condition_that_a_named_output_owes_gets_no_note():
    # A rule of its own could not meet this condition, so the advice would be wrong.
    source = (
        "a\nIn this section,—\nsimple trust means a trust that pays its income "
        "unless the terms of the trust allocate classes of income to beneficiaries."
        "\nb\nThis section is about trusts.\n"
    )
    rule = _judgment("simple_trust", f"{GATE} and not {TERMS}")
    rule["source"] = f"{CITATION}/a"
    finding = _finding([rule], _pair("simple_trust"), source=source)
    assert "[output simple_trust]" in finding
    assert NOTE not in finding


@pytest.mark.parametrize(
    "rules",
    [
        "[{name: trust_is_covered, versions: [{effective_from: 2025-02-30}]}]",
        "[{name: trust_is_covered, dtype: [Judgment]}]",
        "[{name: trust_is_covered, dtype: {a: 1}}]",
        "[{name: !!int abc}]",
        "[{name: !!bool maybe}]",
        "[{name: !!int ''}]",
        "[{name: !!timestamp abc}]",
        "[" * 3000,
        "[",
    ],
    ids=[
        "date",
        "list-dtype",
        "map-dtype",
        "tag",
        "bool",
        "int",
        "timestamp",
        "deep",
        "syntax",
    ],
)
def test_an_unreadable_provider_leaves_the_finding_as_it_was(rules):
    provider = f"format: rulespec/v1\nrules: {rules}\n"
    assert NOTE not in _finding([_rule()], _pair(), provider=provider)


def test_a_local_rule_with_the_name_of_an_import_is_not_called_imported():
    rules = [_judgment(GATE, "local_gate"), _rule()]
    cases = [
        _case({TERMS: terms, "local_gate": True}, {"proportion_applies": not terms})
        for terms in (False, True)
    ]
    assert NOTE not in _finding(rules, cases, local=("local_gate",))


def test_cases_that_form_no_pair_are_not_run_again(monkeypatch):
    ran = []
    real = sc._toggled_formula_boolean_selectors
    monkeypatch.setattr(
        sc,
        "_toggled_formula_boolean_selectors",
        lambda rules, **options: ran.append(set(rules)) or real(rules, **options),
    )
    unrelated = _judgment("weather_rule", "weather_is_fine")
    _finding([_rule(), unrelated], _pair()[:1], local=("weather_is_fine",))
    assert len(ran) == 1
    ran.clear()
    _finding([_rule(), unrelated], _pair(), local=("weather_is_fine",))
    assert ran == [{"proportion_applies", "weather_rule"}, {"proportion_applies"}]


def test_the_named_way_round_meets_the_check_for_a_zero_amount():
    source = (
        "The tax is zero if the terms of the trust allocate classes of income to "
        "beneficiaries."
    )

    def amount(name, formula):
        return {**_judgment(name, formula, "Decimal")}

    def cases(*names):
        return [
            {**_case({TERMS: terms}, {}), "output": dict.fromkeys(names, value)}
            for terms, value in ((False, 10), (True, 0))
        ]

    direct = [amount("tax", f"if {GATE} and {TERMS}: 0 else: 10")]
    finding = _finding(direct, cases("tax"), source=source)
    assert "an amount of zero where the source says zero" in finding
    split = [
        amount("tax_by_terms", f"if {TERMS}: 0 else: 10"),
        amount("tax", f"if {GATE}: tax_by_terms else: 10"),
    ]
    assert _finding(split, cases("tax_by_terms", "tax"), source=source) is None


def test_a_large_module_stops_looking_for_the_import(monkeypatch):
    monkeypatch.setattr(sc, "_HIDDEN_PAIR_COMPARISON_LIMIT", 0)
    assert NOTE not in _finding([_rule()], _pair())
