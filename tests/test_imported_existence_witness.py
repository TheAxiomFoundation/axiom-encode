"""An imported "at least one" rule answers a reviewed source text.

The modules and the entry ``ENTRY`` built here are synthetic and test-made, never
encoder outputs or readings of law. Only ``real_page`` reads an encoder
candidate, from the replay benchmark, and the committed entry.
"""

import hashlib
import json
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import imported_existence_witness as witness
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


def entry(source=PAGE, citation=CITATION, first=FIRST, other=OTHER, **changes):
    value = dict(
        citation_path=citation,
        source_text_sha256=hashlib.sha256(source.encode()).hexdigest(),
        first_row=dict(start=source.index(first), text=first, amount="4750"),
        other_row=dict(start=source.index(other), text=other, amount="3000"),
        imported_judgment=IMPORT_URI,
        reason="synthetic",
        not_examined="synthetic",
        reviewer="synthetic",
        reviewed_at="2026-12-22",
    )
    return {**value, **changes}


@pytest.fixture(autouse=True)
def entries(monkeypatch):
    """The committed entries and one for the synthetic page."""

    held = [*witness.load_entries(), parsed(entry())]
    monkeypatch.setattr(witness, "load_entries", lambda: tuple(held))
    return held


def parsed(value):
    (result,) = witness.parse_entries(json.dumps(value))
    return result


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
    second=None,
    second_proof=True,
    amend_provider=None,
    amend=None,
    declared=(),
    more_imports=(),
):
    provider = _provider(expression, extra=extra)
    if amend_provider:
        provider = amend_provider(provider)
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
    result = rule("result", formula, source.strip(), "derived")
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
    rules = [result]
    if second:
        other = rule("second", second, source.strip(), "derived")
        atoms = result["metadata"]["proof"]["atoms"]
        other["metadata"]["proof"]["atoms"] += atoms[1:] if second_proof else []
        rules.append(other)
    module = dict(
        format="rulespec/v1",
        imports=[IMPORT_URI, *more_imports],
        inputs=[
            dict(name=name, entity="Household", dtype="Judgment", period="Month")
            for name in declared
        ],
        module=dict(source_verification=dict(corpus_citation_path=CITATION)),
        rules=[
            rule("high", "4750", excerpts[0]),
            rule("low", "3000", excerpts[1]),
            *rules,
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
                output={
                    "result": values[(holds != reverse) or same],
                    **({"second": second_value(second, holds)} if second else {}),
                },
            )
        )
    if amend:
        amend(module["rules"], cases)
    return _checks(
        yaml.safe_dump(module),
        cases,
        source=source,
        citation=CITATION,
        bindings=(binding,),
    )


def second_value(formula, holds):
    if formula == EXPORT:
        return "holds" if holds else "not_holds"
    upside_down = formula.startswith("if not") or formula.endswith("else: high")
    return 4750 if holds != upside_down else 3000


def test_page():
    assert BOUNDARY not in checks()


@pytest.mark.parametrize(
    "expression", [COUNT + " >= 1", "0 < " + COUNT, "1 <= " + COUNT]
)
def test_count_spelling(expression):
    assert BOUNDARY not in checks(expression=expression)


@pytest.mark.parametrize(
    "change",
    [
        dict(formula=f"if {EXPORT}: low else: high", reverse=True),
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
    ids="swap proof hash imports gt ge eq len joined input period two empty direct same override future predicate negated judgment literal conjunction".split(),
)
def test_refused(change):
    assert BOUNDARY in checks(**change)


def swapped(**changes):
    return dict(formula=f"if {EXPORT}: low else: high", reverse=True) | changes


LABEL = FIRST.removesuffix(" $4,750")
TEXTS = [
    f"Page 7 of 7 {PAGE}",
    PAGE.replace("Maximum Amount", "Maximum  Amount"),
    PAGE.replace("at least one", "more than one"),
    PAGE.replace("with at least one", "without at least one"),
    PAGE.replace("at least one member", "at least one SNAP allotment"),
    f"For {LABEL}, the asset limit rises from $3,000 to $4,750.",
    f"The limit is $4,750 for {LABEL}, and $3,000 for all others.",
    f"Household Type Maximum Amount {OTHER} {FIRST}",
    f"{FIRST} Households with children $3,000 All other households $2,500",
    f"{FIRST} {OTHER} with children Households without children $2,500",
    f"{LABEL} $4,500 $4,750 All other households $3,000 $3,250",
]


@pytest.mark.parametrize("source", TEXTS)
@pytest.mark.parametrize("module", [{}, swapped()], ids=["same way", "swapped"])
def test_no_entry_for_the_text(source, module):
    """No text is read: without its own entry, no module passes."""

    assert BOUNDARY in checks(source=source, excerpts=(source, source), **module)


def test_surrounding_space_is_no_change():
    assert BOUNDARY not in checks(source=f"\n {PAGE}\n")


def test_entry_of_another_unit(entries):
    entries[:] = [parsed(entry(citation=CITATION + "0"))]
    assert BOUNDARY in checks()


def test_entry_says_which_amount_is_whose(entries):
    """The same text with the rows the other way round."""

    source = f"Household Type Maximum Amount {OTHER} {FIRST}"
    entries.append(parsed(entry(source)))
    assert BOUNDARY not in checks(source=source)
    assert BOUNDARY in checks(source=source, **swapped())


@pytest.mark.parametrize(
    "change",
    [
        dict(imported_judgment=f"{PROVIDER_MODULE}0#{EXPORT}"),
        dict(imported_judgment=f"{PROVIDER_MODULE}#{EXPORT}_of_another_kind"),
        dict(first_row=dict(start=PAGE.index(OTHER), text=OTHER, amount="4750"))
        | dict(other_row=dict(start=PAGE.index(FIRST), text=FIRST, amount="3000")),
        dict(first_row=dict(start=PAGE.index(FIRST), text=FIRST, amount="4751")),
        dict(other_row=dict(start=PAGE.index(OTHER) + 1, text=OTHER, amount="3000")),
    ],
    ids=["module", "rule", "one outside the first row", "amount", "offset"],
)
def test_entry_that_does_not_fit(entries, change):
    entries[:] = [parsed(entry(**change))]
    assert BOUNDARY in checks()


def test_a_second_one_in_the_text(entries):
    source = f"{PAGE} Each household files 1 form."
    entries.append(parsed(entry(source)))
    assert BOUNDARY in checks(source=source)


@pytest.mark.parametrize(
    "formula, proof",
    [
        (f"if {EXPORT}: low else: high", True),
        (f"if {EXPORT}: high else: low", False),
        (f"if not {EXPORT}: high else: low", True),
        (EXPORT, True),
    ],
    ids=["swapped", "no import proof", "not", "copy"],
)
def test_every_rule_that_names_the_judgment_must_hold(formula, proof):
    """A right rule does not cover for a second one that reads the import."""

    assert BOUNDARY in checks(second=formula, second_proof=proof)


def test_second_right_rule():
    assert BOUNDARY not in checks(second=SELECT)


def later(formula, start="2027-10-01"):
    return dict(effective_from=start, formula=formula)


def reader(formula, /, **fields):
    """A second rule with a right import proof that no case asserts."""

    def amend(rules, cases):
        copy = yaml.safe_load(yaml.safe_dump(rules[2]))
        copy["name"] = "second"
        copy["versions"][0]["formula"] = formula
        rules.append({**copy, **fields})

    return amend


SWAPPED = f"if {EXPORT}: low else: high"
OWN = "us:policies/synthetic/page-7"


def until(number, last, *more, key="effective_to"):
    """End the first version of a rule, and add versions after it."""

    def amend(rules, cases):
        rules[number]["versions"][0][key] = last
        rules[number]["versions"] += more

    return amend


def open_version_applies_again(rules, cases):
    """The second version of the rule ends with the amounts, and the first doesn't."""

    for held in rules[:2]:
        held["versions"][0]["effective_to"] = "2027-09-30"
    rules[2]["versions"].append(
        dict(later(SELECT, "2027-01-01"), effective_to="2027-09-30")
    )


def start_stands_twice(rules, cases):
    rules[2]["versions"] += [later(SELECT, "2027-10-01") for _ in range(2)]


def output_module(*modules):
    """Assert the result of each case under the path of a module."""

    def amend(rules, cases):
        for case, module in zip(cases, modules, strict=True):
            case["output"] = {f"{module}#result": case["output"]["result"]}

    return amend


def import_atom(**fields):
    return lambda rules, cases: rules[2]["metadata"]["proof"]["atoms"][1].update(fields)


def twice(number, formula):
    """Put a rule of the same name before the rule that the cases exercise."""

    def amend(rules, cases):
        copy = yaml.safe_load(yaml.safe_dump(rules[number]))
        copy["versions"][0]["formula"] = formula
        rules.insert(0, copy)

    return amend


def sets(target, value):
    """A source relation that replaces the formula of a rule after loading."""

    return dict(
        name="replacement",
        kind="source_relation",
        source_relation=dict(type="sets", target=target, value=value),
    )


def two_imports(rules, cases):
    """The rule's own formula with two proofs, one with the wrong bytes."""

    identity = dict(target=IMPORT_URI, output=EXPORT, hash="sha256:" + "0" * 64)
    rules[2]["metadata"]["proof"]["atoms"].append(
        {"kind": "import", "path": "versions[0].formula", "import": identity}
    )


def second_import(rules, cases):
    """A parameter that also claims the import, with the bytes of another module."""

    identity = dict(target=IMPORT_URI, output=EXPORT, hash="sha256:" + "0" * 64)
    rules[0]["metadata"]["proof"]["atoms"].append(
        {"kind": "import", "path": "versions[0].formula", "import": identity}
    )


@pytest.mark.parametrize(
    "amend",
    [
        reader(f"if\t{EXPORT}: low else: high"),
        reader(f"if true and\n{EXPORT}: low\nelse: high"),
        reader("", versions=[], formula=SWAPPED, effective_from="2026-01-01"),
        reader("", versions=None, formula=SWAPPED, effective_from="2026-01-01"),
        reader(SELECT, formula=SWAPPED),
        reader(SELECT, kind="parameter"),
        lambda rules, cases: rules[0]["versions"].append(later("4751")),
        lambda rules, cases: rules[1]["versions"].append(later("4750")),
        lambda rules, cases: rules[0]["versions"].insert(
            0, later("3000", "2025-10-01")
        ),
        lambda rules, cases: rules[0]["versions"].append(later("3000 + 1750")),
        lambda rules, cases: rules[0]["versions"].append(
            dict(effective_from="2030-01-01")
        ),
        lambda rules, cases: rules[0]["versions"][0].pop("effective_from"),
        lambda rules, cases: rules[0].update(kind="derived"),
        lambda rules, cases: rules[2]["versions"].append(later(SWAPPED)),
        lambda rules, cases: rules[2]["versions"][0].pop("effective_from"),
        lambda rules, cases: rules.append(rule(EXPORT, "true", OTHER, "derived")),
        lambda rules, cases: cases[0].update(tables={"persons": []}),
        lambda rules, cases: [
            case["input"].update(other=value)
            for case, value in zip(cases, (1, True), strict=True)
        ],
        until(0, "2026-10-31"),
        until(1, "2026-10-31"),
        until(0, "2026-10-31", key="to"),
        open_version_applies_again,
        start_stands_twice,
        until(0, "2026-12-31", later("4750", "2027-02-01")),
        lambda rules, cases: rules[1]["versions"][0].update(
            effective_from="2026-02-01"
        ),
        output_module("us:policies/other", "us:policies/other"),
        output_module(OWN, "us:policies/other"),
        import_atom(kind="amount"),
        import_atom(path="versions[99].formula"),
        import_atom(path="versions[0].effective_from"),
        twice(2, SWAPPED),
        twice(0, "3000"),
        lambda rules, cases: rules[2].update(formula=SWAPPED),
        lambda rules, cases: rules[2].update(kind="derived_relation"),
        second_import,
        two_imports,
        lambda rules, cases: rules.append(sets("low", "high")),
        lambda rules, cases: rules.append(
            {**rule("other", "1", FIRST), "kind": "derived_relation"}
        ),
        lambda rules, cases: rules.append(
            {**sets("low", "high"), **rule("replacement", "1", FIRST)}
        ),
        lambda rules, cases: rules[2].update(rounding=dict(mode="up")),
        lambda rules, cases: rules[0].update(default=0),
        lambda rules, cases: rules[0]["versions"][0].update(note="up to $9,000"),
    ],
    ids="tab newline rule-level null-versions both-levels parameter-kind amount-later swap-later swap-earlier expression no-formula undated-amount derived-amount rule-later undated-rule local-rule tables boolean-input first-amount-ends other-amount-ends amount-ends-by-alias open-version-again start-twice amount-gap amount-late other-module one-other-module atom-kind atom-version atom-field rule-twice amount-twice formula-beside-versions relation-kind second-import two-imports sets another-kind sets-on-a-parameter rounding default version-field".split(),
)
def test_module_that_is_right_only_in_part(amend):
    """The two cases pass, and something beside them does not hold."""

    assert BOUNDARY in checks(amend=amend)


@pytest.mark.parametrize(
    "amend",
    [
        lambda rules, cases: rules[0]["versions"].append(later("4750.00")),
        lambda rules, cases: rules[2]["versions"].append(later(SELECT)),
        lambda rules, cases: [case.update(tables={}) for case in cases],
        lambda rules, cases: [case["input"].update(other=1) for case in cases],
        until(0, "2026-12-31", later("4750", "2027-01-01")),
        lambda rules, cases: [
            until(number, "2027-09-30")(rules, cases) for number in range(3)
        ],
        output_module(OWN, OWN),
        lambda rules, cases: rules[2]["versions"][0].update(formula=f" {SELECT}\n"),
    ],
    ids="same-amount-later same-rule-later same-tables same-input amount-in-two-parts all-end own-module spaces".split(),
)
def test_module_that_is_right_throughout(amend):
    assert BOUNDARY not in checks(amend=amend)


@pytest.mark.parametrize(
    "expression",
    [f"({COUNT} > 0) == true", f"({COUNT} > 0) == false", COUNT + " > 0.0"],
)
def test_formula_that_is_more_than_a_count_above_zero(expression):
    assert BOUNDARY in checks(expression=expression)


def test_declared_input_of_the_same_name():
    assert BOUNDARY not in checks(declared=["other"])
    assert BOUNDARY in checks(declared=[EXPORT])


def amended_provider(name, *more, **first):
    """Change the first version of a provider rule, and add versions after it."""

    def amend(text):
        payload = yaml.safe_load(text)
        member = yaml.safe_load(yaml.safe_dump(payload["rules"][-1]))
        member.update(name="qualifies", entity="Person")
        member["versions"][0]["formula"] = "member_receives_cash_aid"
        payload["rules"][-1]["versions"][0]["formula"] = QUALIFIES + " > 0"
        payload["rules"].append(member)
        (held,) = (rule for rule in payload["rules"] if rule["name"] == name)
        held["versions"][0].update(first)
        held["versions"] += more
        return yaml.safe_dump(payload)

    return amend


QUALIFIES = "count_where(member_of_household, qualifies)"


@pytest.mark.parametrize(
    "amend_provider",
    [
        amended_provider(EXPORT, later(QUALIFIES + " == 1")),
        amended_provider(EXPORT, later(QUALIFIES + " >= 1")),
        amended_provider("qualifies", later("not member_receives_cash_aid")),
        amended_provider(EXPORT, effective_to="2026-12-31"),
        amended_provider("qualifies", effective_to="2026-12-31"),
    ],
    ids="count spelling member count-ends member-ends".split(),
)
def test_provider_that_changes_while_the_rule_applies(amend_provider):
    """The two cases of October 2026 pass, and a later month doesn't hold."""

    assert BOUNDARY in checks(amend_provider=amend_provider)


@pytest.mark.parametrize(
    "amend_provider",
    [
        amended_provider(EXPORT),
        amended_provider(EXPORT, later(QUALIFIES + " > 0")),
    ],
    ids=["one version", "same count later"],
)
def test_provider_that_stays_the_same(amend_provider):
    assert BOUNDARY not in checks(amend_provider=amend_provider)


def test_provider_whose_count_is_replaced_after_loading():
    """``J`` still reads ``> 0``, and the engine would run ``== 1``."""

    def amend(text):
        payload = yaml.safe_load(text)
        other = yaml.safe_load(yaml.safe_dump(payload["rules"][-1]))
        other["name"] = "exactly_one"
        other["versions"][0]["formula"] = COUNT + " == 1"
        payload["rules"] += [other, sets(EXPORT, "exactly_one")]
        return yaml.safe_dump(payload)

    assert BOUNDARY in checks(amend_provider=amend)


def test_module_with_another_import():
    """Any module of the program can replace a formula, so none may be unread."""

    assert BOUNDARY in checks(more_imports=["us:policies/other#anything"])


def test_undated_provider_rule():
    def undated(text):
        payload = yaml.safe_load(text)
        for held in payload["rules"]:
            for version in held.get("versions", ()):
                version.pop("effective_from")
        return yaml.safe_dump(payload)

    assert BOUNDARY in checks(amend_provider=undated)


def test_number_and_offset_of_the_entry():
    from axiom_encode.harness.validator_pipeline import (
        extract_typed_numeric_occurrences_from_text as extract,
    )

    held = parsed(entry())
    assert witness._entry(1, CITATION, PAGE, extract) == held
    assert witness._entry(60, CITATION, PAGE, extract) is None
    moved = dict(start=PAGE.index(FIRST) + 1, text=FIRST, amount="4750")
    assert not parsed(entry(first_row=moved)).matches(CITATION, PAGE)


def test_unreadable_registry_is_no_fault_of_the_module(monkeypatch, tmp_path):
    """The analyzer reports a ValueError as a payload it can't analyze."""

    monkeypatch.undo()
    monkeypatch.setattr(witness, "files", lambda package: tmp_path)
    (tmp_path / "data").mkdir()
    for text in (None, "", "\n", "{}\n"):
        if text is not None:
            (tmp_path / witness.REGISTRY_PATH).write_text(text)
        with pytest.raises(RuntimeError, match="can't be read"):
            witness.load_entries.__wrapped__()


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
    reader = dict(versions=[dict(effective_from="2026-01-01", formula=SELECT)])
    case = dict(period="2026-10", input=inputs)
    assert _count(bound[EXPORT], case, reader) is None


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
    message = messages.pop()
    assert f"import `{REAL_MODULE}#{REAL_EXPORT}` by name" in message
    assert f"if {REAL_EXPORT}: <parameter 4750> else: <parameter 3000>" in message


def test_real_page_with_the_rows_swapped():
    first, other = (
        "snap_asset_limit_elderly_or_disabled_member",
        "snap_asset_limit_other_households",
    )

    def swap(text):
        old = f"if {REAL_EXPORT}: {first} else: {other}"
        assert text.count(old) == 1
        return text.replace(old, f"if {REAL_EXPORT}: {other} else: {first}")

    assert BOUNDARY in real_page(swap)


def test_hint_only_with_an_entry(messages):
    checks(proof=False)
    assert f"import `{IMPORT_URI}` by name" in messages.pop()
    checks(source=PAGE.replace("Maximum", "Highest"), proof=False)
    assert "by name" not in messages.pop()


# --------------------------------------------------------------------------
# The committed entries


def committed_text():
    return (
        files("axiom_encode.harness")
        .joinpath(witness.REGISTRY_PATH)
        .read_text(encoding="utf-8")
    )


def test_committed_entries_are_canonical_and_packaged():
    lines = committed_text().splitlines()
    committed = witness.parse_entries(committed_text())
    assert committed
    for line, held in zip(lines, committed, strict=True):
        value = json.loads(line)
        assert list(value) == list(held.__dataclass_fields__)
        assert line == json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    project = tomllib.loads(
        (Path(__file__).parent.parent / "pyproject.toml").read_text()
    )
    wheel = project["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "src/axiom_encode/harness/" + witness.REGISTRY_PATH in wheel["artifacts"]


def test_every_committed_entry_matches_a_replay_fixture():
    from axiom_encode.harness.validator_pipeline import (
        extract_typed_numeric_occurrences_from_text as extract,
    )

    sources = {}
    for path in REAL.parent.glob("*/fixture.json"):
        citation = json.loads(path.read_text())["citation"]
        text = (path.parent / "source.txt").read_text().strip()
        sources.setdefault(citation, []).append(text)
    for held in witness.parse_entries(committed_text()):
        text = next(
            t
            for t in sources[held.citation_path]
            if held.matches(held.citation_path, t)
        )
        assert witness._entry(1, held.citation_path, text, extract) == held
        for row, amount in (
            (held.first_row, held.first_row.amount),
            (held.other_row, held.other_row.amount),
        ):
            assert row.text.endswith(f"${int(amount):,}")


BAD = [
    dict(citation_path=""),
    dict(source_text_sha256="0" * 63),
    dict(source_text_sha256="A" * 64),
    dict(source_text_sha256=int("1" * 64)),
    dict(first_row=dict(start=0, text=FIRST)),
    dict(first_row=dict(start=-1, text=FIRST, amount="4750")),
    dict(first_row=dict(start=True, text=FIRST, amount="4750")),
    dict(first_row=dict(start=0, text="two\nlines", amount="4750")),
    dict(first_row=dict(start=0, text=FIRST, amount=4750)),
    dict(first_row=dict(start=0, text=FIRST, amount="4,750")),
    dict(other_row=dict(start=PAGE.index(FIRST) + 5, text=OTHER, amount="3000")),
    dict(imported_judgment="us:statutes/7/2012/j"),
    dict(imported_judgment="*#rule"),
    dict(imported_judgment=None),
    dict(reason=" "),
    dict(not_examined=None),
    dict(reviewer=""),
    dict(reviewer="Pending independent review"),
    dict(reviewed_at="20261222"),
    dict(reviewed_at="2026-13-01"),
    dict(extra="field"),
]


@pytest.mark.parametrize("change", BAD)
def test_malformed_entry_is_an_error(change):
    with pytest.raises(ValueError):
        parsed(entry(**change))


def test_repeated_text_or_key_is_an_error():
    line = json.dumps(entry())
    with pytest.raises(ValueError):
        witness.parse_entries(f"{line}\n{line}\n")
    with pytest.raises(ValueError):
        witness.parse_entries(line[:-1] + ', "reviewer": "twice"}')
