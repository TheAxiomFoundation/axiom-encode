"""An imported "at least one" rule answers a source-stated lower bound of one.

The modules built here are synthetic and test-made, never encoder outputs. Only
``real_page`` reads an encoder candidate, from the replay benchmark.
"""

from pathlib import Path

import pytest
import yaml

from tests.test_witness_through_derived_and_imported import (
    BOUNDARY,
    EXPORT,
    IMPORT_URI,
    PROVIDER_MODULE,
    _binding,
    _checks,
    _consumer,
    _provider,
    _row,
)

FIRST = (
    "Households with at least one member who is age 60 or older or is disabled* $4,750"
)
OTHER = "All other households $3,000"
PAGE = (
    f"Household Type Maximum Amount {FIRST} {OTHER} *The asset limit for elderly "
    "or disabled households also serves as the threshold for substantial lottery or gambling winnings."
)
CITATION = "us/guidance/synthetic/page-7"
COUNT = "count_where(member_of_household, member_receives_cash_aid)"
SELECT = f"if {EXPORT}: high else: low"
ROWS = f"{PROVIDER_MODULE}#relation.member_of_household"


def rule(name, formula, excerpt, kind="parameter"):
    atom = dict(
        path="versions[0].formula",
        kind="parameter" if kind == "parameter" else "condition",
        source=dict(corpus_citation_path=CITATION, excerpt=excerpt),
    )
    return dict(
        name=name,
        kind=kind,
        entity="Household",
        period="Month",
        dtype="Judgment" if formula == EXPORT else "Money",
        metadata=dict(proof=dict(atoms=[atom])),
        versions=[dict(effective_from="2026-01-01", formula=formula)],
    )


def checks(
    *,
    source=PAGE,
    formula=SELECT,
    excerpts=(FIRST, OTHER),
    expression=COUNT + " > 0",
    extra="",
    proof=True,
    wrong=False,
    yes=(True,),
    no=(False,),
    period="2026-10",
    changed=False,
    direct=False,
    same=False,
    reverse=False,
    predicate=None,
    start="2026-01-01",
):
    provider = _provider(expression, extra=extra)
    if predicate:
        payload = yaml.safe_load(provider)
        member = dict(
            payload["rules"][-1],
            name="qualifies",
            entity="Person",
            versions=[dict(effective_from="2026-01-01", formula=predicate)],
        )
        payload["rules"].append(member)
        provider = yaml.safe_dump(payload).replace(
            COUNT, "count_where(member_of_household, qualifies)"
        )
    binding = _binding(provider)
    result = rule("result", formula, source, "derived")
    result["versions"][0]["effective_from"] = start
    if proof:
        identity = dict(
            target=IMPORT_URI,
            output=EXPORT,
            hash="sha256:" + ("0" * 64 if wrong else binding.content_sha256),
        )
        result["metadata"]["proof"]["atoms"].append(
            {"kind": "import", "path": "versions[0].formula", "import": identity}
        )
    module = dict(
        format="rulespec/v1",
        imports=[IMPORT_URI],
        module=dict(source_verification=dict(corpus_citation_path=CITATION)),
        rules=[
            rule("high", "4750", excerpts[0]),
            rule("low", "3000", excerpts[1]),
            result,
        ],
    )
    cases = []
    for holds, rows in [(True, yes), (False, no)]:
        inputs = {EXPORT: holds} if direct else {ROWS: [_row(v) for v in rows]}
        if direct == "also":
            inputs = {EXPORT: True, ROWS: [_row(v) for v in rows]}
        if changed and holds:
            inputs["other"] = 42
        values = ("not_holds", "holds") if formula == EXPORT else (3000, 4750)
        cases.append(
            dict(
                name=str(holds),
                period="2026-10" if holds else period,
                input=inputs,
                output={"result": values[(holds != reverse) or same]},
            )
        )
    return _checks(
        yaml.safe_dump(module),
        cases,
        source=source,
        citation=CITATION,
        bindings=(binding,),
    )


def test_page():
    assert BOUNDARY not in checks()


@pytest.mark.parametrize(
    "expression", [COUNT + " >= 1", "0 < " + COUNT, "1 <= " + COUNT]
)
def test_count_spelling(expression):
    assert BOUNDARY not in checks(expression=expression)


@pytest.mark.parametrize(
    "tail",
    [
        " Guidance has no force of law, unless a statute expressly says so.",
        " No other amount applies. The U.S. rule stands, except as noted.",
    ],
)
def test_exception_language_in_another_sentence(tail):
    assert BOUNDARY not in checks(source=PAGE + tail)


def test_page_number_before_the_table():
    """The boundary is found in a copy of the text without the page number."""

    source = f"Page 7 of 7 {PAGE}"
    assert BOUNDARY not in checks(source=source)
    first = FIRST.replace("with ", "without ", 1)
    assert BOUNDARY in checks(
        source=source.replace(FIRST, first), excerpts=(first, OTHER)
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(formula=f"if {EXPORT}: low else: high", reverse=True),
        dict(excerpts=(OTHER, FIRST)),
        dict(excerpts=(PAGE, OTHER)),
        dict(excerpts=(FIRST, PAGE)),
        dict(proof=False),
        dict(wrong=True),
        dict(extra="imports: [other]\n"),
        dict(expression=COUNT + " > 1"),
        dict(expression=COUNT + " >= 2"),
        dict(expression=COUNT + " == 1"),
        dict(expression="len(member_of_household) > 0"),
        dict(expression=COUNT + " > 0 and true"),
        dict(changed=True),
        dict(period="2026-11"),
        dict(yes=(True, True)),
        dict(no=()),
        dict(direct=True),
        dict(same=True),
        dict(direct="also"),
        dict(start="2027-01-01"),
        dict(predicate="member_receives_cash_aid >= 1", yes=(2,), no=(0,)),
        dict(formula=f"not {EXPORT}"),
        dict(formula=EXPORT),
        dict(formula=f"if {EXPORT}: 4750 else: low"),
        dict(formula=f"if {EXPORT} and true: high else: low"),
    ],
    ids="swap excerpts both-high both-low proof hash imports gt ge eq len joined input period two empty direct same override future predicate negated judgment literal conjunction".split(),
)
def test_refused(change):
    assert BOUNDARY in checks(**change)


@pytest.mark.parametrize(
    "phrase",
    [
        "more than one",
        "at least two",
        "no more than one",
        "unless at least one",
        "without at least one",
        "at least one month and a",
        "at least one vehicle and a",
        "at least one household vehicle and a",
        "at least one vehicle or",
        "at least one household with a",
        "at least one member and one",
    ],
)
def test_source(phrase):
    first = FIRST.replace("at least one", phrase)
    assert first != FIRST
    assert BOUNDARY in checks(
        source=PAGE.replace(FIRST, first), excerpts=(first, OTHER)
    )


@pytest.mark.parametrize(
    "lead", ["Except as noted, ", "This does not apply in the U.S. Virgin Islands; "]
)
def test_exception_language_in_the_same_sentence(lead):
    assert BOUNDARY in checks(source=lead + PAGE)


LABEL = FIRST.removesuffix(" $4,750")
PROSE = f"The limit is $4,750 for {LABEL}, and $3,000 for all others."
AMOUNT_FIRST = (
    f"Maximum Amount Household Type $4,750 {LABEL} $3,000 All other households"
)
OTHER_FIRST = f"Household Type Maximum Amount {OTHER} {FIRST}"


@pytest.mark.parametrize(
    "source, high, low",
    [
        (PROSE, "The limit is $4,750", f"{LABEL}, and $3,000"),
        (AMOUNT_FIRST, "Household Type $4,750", f"{LABEL} $3,000"),
        (OTHER_FIRST, "$4,750", f"$3,000 {LABEL}"),
    ],
    ids=["prose", "amount before label", "other row first"],
)
def test_swapped_amounts(source, high, low):
    """The excerpts look like rows, but the text gives the two the other way."""

    assert high in source and low in source and LABEL != FIRST
    assert BOUNDARY in checks(
        source=source,
        excerpts=(high, low),
        formula=f"if {EXPORT}: low else: high",
        reverse=True,
    )


def test_an_amount_before_the_number():
    """The row printed after the condition is not always the other row."""

    lead = "Household Type Maximum Amount All other households $2,500"
    source = f"{lead} {FIRST} Homes $3,000"
    assert BOUNDARY in checks(source=source, excerpts=(FIRST, "Homes $3,000"))
    assert BOUNDARY not in checks(source=f"A home is worth $20 here. {PAGE}")


@pytest.mark.parametrize(
    "phrase, named",
    [
        ("one member who", True),
        ("1 member who", True),
        ("one elderly member who", True),
        ("one elderly or disabled member who", True),
        ("one elderly, disabled member who", True),
        ("one veteran or disabled member who", False),
        ("one household vehicle", False),
        ("one household with a member", False),
        ("one month and a member", False),
        ("one of whose members", False),
        ("one. Member", False),
        ("one", False),
    ],
)
def test_noun_after_the_number(phrase, named):
    from axiom_encode.harness.imported_existence_witness import _names_the_count

    predicate = "snap_member_is_elderly_or_disabled".split("_")
    assert _names_the_count(phrase, 0, "member_of_household", predicate) is named


def test_a_later_amount_is_not_the_other_row():
    source = f"{PAGE} The reporting threshold is $150."
    assert BOUNDARY not in checks(source=source)
    assert BOUNDARY in checks(
        source=source.replace(OTHER, "All other households $2,500 Homes $3,000"),
        excerpts=(FIRST, "Homes $3,000"),
    )


def test_bare_one_has_no_interval():
    from axiom_encode.harness import source_completeness as sc
    from axiom_encode.harness.imported_existence_witness import eligible
    from axiom_encode.harness.validator_pipeline import (
        extract_typed_numeric_occurrences_from_text as extract,
    )

    text = "one member"
    branch = sc.SourceStructureBranch((), "unit", "unit", text, 0, len(text))
    interval, polarity = sc._source_interval_and_polarity_for_boundary(
        branch, next(iter(extract(text))), extract_numeric_occurrences=extract
    )
    assert not eligible(1, interval, polarity, True, text, 0)


def test_member_predicate():
    assert BOUNDARY not in checks(
        predicate="member_receives_cash_aid >= 60", yes=(60,), no=(59,)
    )


def test_existing_control():
    assert not checks(source=OTHER, formula="low")


@pytest.mark.parametrize(
    "expression, inputs",
    [
        ("len(member_of_household) > 0", {ROWS: [_row(True)]}),
        (COUNT + " > 0", {EXPORT: True}),
    ],
)
def test_no_count_even_before_pairing(expression, inputs):
    from axiom_encode.harness.imported_existence_witness import _count
    from axiom_encode.harness.imported_judgment_resolution import (
        imported_judgment_providers,
    )

    provider = _provider(expression)
    bound = imported_judgment_providers(
        yaml.safe_load(_consumer(provider)), [_binding(provider)]
    )
    assert _count(bound[EXPORT], dict(period="2026-10", input=inputs)) is None


REAL = Path(__file__).parent / "fixtures/us_replay_benchmark"
REAL /= "local-usda-snap-fy2027-cola-asset-limit-existence-20261222"
REAL_EXPORT = "snap_household_has_elderly_or_disabled_member"
REAL_MODULE = "us:statutes/7/2012/j"


def real_page(change=lambda text: text, bound=True):
    """The encoder's page 7 candidate with a named import and an import proof."""
    provider = (REAL / "providers/us/statutes/7/2012/j.yaml").read_text()
    uri = f"{REAL_MODULE}#{REAL_EXPORT}"
    binding = _binding(
        provider,
        import_uri=uri,
        canonical_target=uri,
        export_name=REAL_EXPORT,
        consumer_imports=(uri,),
    )
    return _checks(
        change((REAL / "candidate.yaml").read_text()),
        yaml.safe_load((REAL / "candidate.test.yaml").read_text()),
        source=(REAL / "source.txt").read_text(),
        citation="us/guidance/usda/fns/snap-fy2027-cola/page-7",
        bindings=(binding,) if bound else (),
    )


@pytest.fixture
def messages(monkeypatch):
    from axiom_encode.harness import source_completeness as sc

    analyze = sc.analyze_complete_source_unit
    found = []

    def capture(*args, **kwargs):
        result = analyze(*args, **kwargs)
        found.extend(str(i) for i in result.issues if i.check == BOUNDARY)
        return result

    monkeypatch.setattr(sc, "analyze_complete_source_unit", capture)
    return found


def test_real_page():
    assert not real_page()


def test_real_page_with_a_whole_module_import(messages):
    """A module import binds no export, so the finding stays and says what to write."""

    def whole_module(text):
        named = f"  - {REAL_MODULE}#{REAL_EXPORT}\n"
        assert text.count(named) == 1
        return text.replace(named, f"  - {REAL_MODULE}\n")

    assert BOUNDARY in real_page(whole_module, bound=False)
    assert f"import it by name (`<module>#{REAL_EXPORT}`)" in messages.pop()


def test_missing_proof_hint(messages):
    checks(proof=False)
    assert "put its import proof on `result`" in messages.pop()
    for phrase in ("at least two", "more than one", "no more than one"):
        first = FIRST.replace("at least one", phrase)
        checks(source=PAGE.replace(FIRST, first), excerpts=(first, OTHER))
        assert "import proof" not in messages.pop()
    checks(source=f"Except as noted, {PAGE}", proof=False)
    assert "import proof" not in messages.pop()
