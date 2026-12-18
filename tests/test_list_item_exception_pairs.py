"""Check list conditions against the ordinary inline exception-pair reader."""

from dataclasses import replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/statute/7/2014"
INTRO = "(a) The benefit applies if the vehicle is"
END = "\n(b) Records are retained."
ITEMS = {
    "licensed": "licensed",
    "registered": "registered",
    "inspected": "not inspected",
    "permit": "holding no permit",
    "insurance": "without insurance",
    "clearance": "denied clearance",
    "recalled": "never recalled",
    "certificate": "holding an expired certificate",
}


def _module_and_cases(names, *, inverted=(), paired=None):
    inputs = [
        {"name": name, "dtype": "Boolean", "entity": "Vehicle", "period": "Month"}
        for name in names
    ]
    rule = {
        "name": "eligible",
        "kind": "derived",
        "entity": "Vehicle",
        "dtype": "Boolean",
        "period": "Month",
        "versions": [
            {"formula": " or ".join(f"not {n}" if n in inverted else n for n in names)}
        ],
    }
    baseline = {n: n in inverted for n in names}
    cases = [
        {
            "name": flip or "baseline",
            "period": "2025-01",
            "input": {n: value != (n == flip) for n, value in baseline.items()},
            "output": {"eligible": flip is not None},
        }
        for flip in (None, *(names if paired is None else paired))
    ]
    return {"inputs": inputs, "rules": [rule]}, cases


def _missing(
    source,
    module,
    cases,
    *,
    deferred=(),
    citation=CITATION,
    paths=(("a",),),
    rule_paths=None,
):
    # Enter at the point where the validator has resolved paths and deferrals.
    inputs = {i["name"]: i for i in module["inputs"]}
    issues = sc._companion_test_issues(
        {rule["name"]: rule for rule in module["rules"]},
        parameter_rules={},
        principal_rule_paths=rule_paths or {"eligible": set(paths)},
        principal_formula_clause_rules={},
        formula_branches=(),
        branches=sc.recognize_source_structure(source, corpus_citation_path=citation),
        source_text=source,
        corpus_citation_path=citation,
        deferred_paths=set(deferred),
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        formula_environment={},
        source_bound_constant_occurrences={},
        declared_input_names=set(inputs),
        input_declarations=inputs,
    )
    return [
        issue
        for issue in issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    st.lists(st.sampled_from(tuple(ITEMS)), min_size=2, max_size=4, unique=True),
    st.one_of(st.none(), st.integers(0, 15)),
    st.integers(1, 15),
)
@example(["licensed", "registered"], 0, 3)
@example(["licensed", "registered"], 1, 3)
@example(["inspected", "permit", "insurance"], 5, 7)
@example(["inspected", "permit", "insurance"], 7, 7)
@example(["inspected", "licensed"], 0, 3)
@example(["clearance", "recalled", "certificate", "licensed"], 3, 15)
def test_list_matches_every_inline_sentence(names, inversions, pairs):
    if inversions is None:
        # Sample complete pair sets with each formula chosen by the inline reader.
        inverted = [
            n
            for n in names
            if _missing(f"{INTRO} {ITEMS[n]}.{END}", *_module_and_cases([n]))
        ]
        paired = names
    else:
        inverted = [n for i, n in enumerate(names) if inversions & (1 << i)]
        paired = [n for i, n in enumerate(names) if pairs & (1 << i)]
    module, cases = _module_and_cases(names, inverted=inverted, paired=paired)
    items = ";\n".join(f"({i}) {ITEMS[n]}" for i, n in enumerate(names, 1))
    source = f"{INTRO}—\n{items}.{END}"
    inline = [
        not _missing(
            f"{INTRO} {ITEMS[n]}.{END}",
            module,
            [case for case in cases if case["name"] in ("baseline", n)],
        )
        for n in names
    ]
    assert (not _missing(source, module, cases)) == all(inline)


def test_vehicle_list_requires_every_undeferred_pair():
    source = """(a) Scope.
(b) Records.
(g) Resources.
(2) Vehicles.
(C) The benefit applies if the vehicle is—
(i) used to produce earned income;
(ii) used for lodging; or
(iii) used for transport."""
    names = ("earned_income", "lodging", "transport")
    module, cases = _module_and_cases(names)
    parent = ("g", "2", "c")
    items = [(*parent, n) for n in ("i", "ii", "iii")]

    def missing(cases, deferred=()):
        return _missing(source, module, cases, paths=(parent,), deferred=deferred)

    assert not missing(cases)
    assert missing(cases[:-1])
    assert not missing(cases[:-1], [items[-1]])
    assert missing(cases, items)
    assert missing(cases[:1])


@pytest.mark.parametrize(
    ("cue", "separator"),
    [
        ("if—", ";"),
        ("when:", ","),
        ("when they are –", ", and"),
        ("if it be-", "; and"),
        ("when a vehicle is:", ", or"),
        ("if the vehicle is—", "; or"),
        ("when your vehicle is:", ";"),
    ],
)
def test_introductions_and_separators(cue, separator):
    source = (
        f"(a) The benefit applies {cue}\n(1) licensed{separator}\n(2) registered.{END}"
    )
    assert not _missing(source, *_module_and_cases(["licensed", "registered"]))


def test_one_pair_cannot_cover_two_items():
    source = f"{INTRO}—\n(1) licensed; or\n(2) licensed.{END}"
    assert _missing(source, *_module_and_cases(["licensed"]))


def test_two_lists_compete_for_the_same_pair():
    source = (
        f"{INTRO}—\n(1) licensed; or\n(2) registered.\n"
        "(b) The benefit applies if—\n(1) inspected; or\n(2) registered."
    )
    args = _module_and_cases(["licensed", "registered", "inspected"])
    (finding,) = _missing(source, *args, paths=(("a",), ("b",)))
    assert finding.found == "1 condition(s) unpaired"
    assert finding.evidence.startswith("(b)")

    # An incomplete first list must leave the shared pair for the second.
    (finding,) = _missing(
        source, args[0], args[1][:1] + args[1][2:], paths=(("a",), ("b",))
    )
    assert finding.found == "1 condition(s) unpaired"
    assert finding.evidence.startswith("(a)")


def test_pair_already_assigned_to_an_inline_condition_is_reserved():
    source = f"{INTRO}—\n(1) licensed; or\n(2) registered.\n(b) The benefit applies if licensed."
    args = _module_and_cases(["licensed", "registered"])
    (finding,) = _missing(source, *args, paths=(("a",), ("b",)))
    assert finding.evidence.startswith("(a)")
    # A second candidate for the inline condition remains available to the list.
    module, cases = args
    cases.extend([dict(case, period="2025-02") for case in cases[:2]])
    assert not _missing(source, module, cases, paths=(("a",), ("b",)))


@pytest.mark.parametrize(
    "items",
    [
        "(1) licensed.",
        "(1) licensed\n(2) registered.",
        "(1) licensed.\n(2) registered.",
        "(1) licensed;\n(2) registered;",
        "(1) licensed;\n(2) registered. More text.",
        "(1)\nlicensed; or\n(2) registered.",
        "(1) licensed in (A) the State or (B) inspected abroad; or\n(2) registered.",
        "(1) licensed;\n(2) registered, or (3) inspected.",
        "(1) licensed; or\n(2) registered,\nand the vehicle is inspected.",
        "(1) licensed;\n(2) registered—\n(A) locally.",
        "(1) licensed;\n(a) Other matter.\n(2) registered.",
    ],
)
def test_unclear_or_nested_list_stays_missing(items):
    source = f"{INTRO}—\n{items}{END}"
    assert _missing(source, *_module_and_cases(["licensed", "registered"]))


@settings(deadline=None)
@given(
    st.sampled_from(["(A)", "( 3 )", "(ii)", "(aa)", "(2a)", "\n", "\r", "\u2028"]),
    st.integers(0, 1),
)
def test_list_refuses_embedded_markers_or_lines(marker, index):
    words = ["licensed", "registered"]
    words[index] += f" {marker} locally"
    source = f"{INTRO}—\n(1) {words[0]}; or\n(2) {words[1]}.{END}"
    assert _missing(source, *_module_and_cases(["licensed", "registered"]))


@settings(deadline=None)
@given(st.sampled_from(["a", "b"]))
def test_bare_item_cannot_hide_its_label_in_the_body(label):
    source = (
        "benefit means a payment made if the vehicle is—\n"
        "a\nlicensed; or\nb\nregistered.\nperiod means a month."
    )
    args = _module_and_cases(["licensed", "registered"])
    paths = ((), ("a",), ("b",))
    assert not _missing(source, *args, paths=paths)
    embedded = source.replace(f"\n{label}\n", f"\n{label}\n({label})")
    assert _missing(embedded, *args, paths=paths)


@settings(deadline=None)
@given(st.sampled_from(["eligible", "item_rule"]), st.booleans())
def test_definition_pairs_require_the_scoped_output(output, covers_items):
    definition = "benefit means a payment made if the vehicle is"
    source = f"{definition}—\na\nlicensed; or\nb\nregistered.\nperiod means a month."
    inline = f"{definition} licensed.\nperiod means—\na\na month; or\nb\na week."
    module, cases = _module_and_cases(["licensed", "registered"])
    module["rules"].append(dict(module["rules"][0], name="item_rule"))
    for case in cases:
        case["output"] = {output: case["output"]["eligible"]}
    items = {("a",), ("b",)}
    paths = {"eligible": {()}, "item_rule": items}
    # Only the definition output can satisfy the inline condition.
    inline_paired = not _missing(inline, module, cases[:2], rule_paths=paths)
    assert inline_paired == (output == "eligible")
    # The same output must also cover the paths of the individual items.
    if covers_items:
        paths["eligible"].update(items)
    assert (not _missing(source, module, cases, rule_paths=paths)) == (
        inline_paired and covers_items
    )


@settings(deadline=None)
@given(st.sampled_from(["if", "when"]), st.sampled_from(["if", "when"]))
def test_introduction_must_match_the_whole_condition(first, second):
    intro = f"(a) The benefit applies {first} approved and {second} the vehicle is—"
    source = f"{intro}\n(1) licensed;\n(2) registered.{END}"
    branches = sc.recognize_source_structure(source, corpus_citation_path=CITATION)
    clause = replace(branches[0], text=intro, end=len(intro))
    assert not sc._exception_list_items(clause, source, branches)


def test_item_offsets_and_gap_after_the_introduction():
    intro = f"{INTRO}—"
    source = f"{intro}\n(1) licensed;\n(2) registered.{END}"
    branches = sc.recognize_source_structure(source, corpus_citation_path=CITATION)
    owner, first, second, _ = branches
    clause = replace(owner, text=intro, end=len(intro))
    assert sc._exception_list_items(clause, source, branches) == (
        replace(first, text=f"{INTRO} licensed;"),
        replace(second, text=f"{INTRO} registered."),
    )
    gap = source.replace("—", "— Other text.")
    branches = sc.recognize_source_structure(gap, corpus_citation_path=CITATION)
    assert not sc._exception_list_items(clause, gap, branches)


@pytest.mark.parametrize(
    "cue",
    [
        "if the family vehicle is—",
        "when parked elsewhere:",
        "if a vehicle was—",
        "if it is",
    ],
)
def test_other_conditions_stay_missing(cue):
    source = f"(a) The benefit applies {cue}\n(1) licensed;\n(2) registered.{END}"
    assert _missing(source, *_module_and_cases(["licensed", "registered"]))


def test_already_matched_introduction_keeps_its_pair():
    source = f"{INTRO}—\n(1) licensed;\n(2) registered.{END}"
    assert not _missing(source, *_module_and_cases(["vehicle"]))


def test_unless_keeps_the_existing_excerpt_rule():
    source = f"{INTRO.replace('if', 'unless')}—\n(1) licensed;\n(2) registered.{END}"
    names = ["licensed", "registered"]
    module, cases = _module_and_cases(names, inverted=names)
    assert _missing(source, module, cases)
    module["rules"][0]["proof"] = {
        "atoms": [
            {
                "path": "versions[0].formula",
                "source": {"corpus_citation_path": CITATION, "excerpt": source},
            }
        ]
    }
    assert not _missing(source, module, cases[:2])


def test_nz_keeps_the_original_verdict():
    source = f"{INTRO}—\n(1) licensed; or\n(2) registered.{END}"
    assert _missing(
        source,
        *_module_and_cases(["licensed", "registered"]),
        citation="nz/statute/act/synthetic/section/1",
    )
