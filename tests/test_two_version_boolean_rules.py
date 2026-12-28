"""Case pairs of a yes-or-no rule with several versions. Every module is made up."""

import itertools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
SOURCE = (
    "A resident is entitled to the supplement "
    "unless the resident is confined to a public institution."
)
PLAIN = "is_resident and not is_confined_to_public_institution"
BRANCHED = "if is_confined_to_public_institution: false else: is_resident"
INDIRECT = "if stays_in_public_institution: false else: is_resident"
OLD, NEW = "2021-04-01", "2026-07-01"
STARTS = ("2020-01-01", "2026-01-01")


def _rule(*formulas):
    versions = [
        {"effective_from": start, "formula": formula}
        for start, formula in zip(STARTS, formulas)
    ]
    atoms = [
        {
            "path": f"versions[{index}].formula",
            "kind": "formula",
            "source": {"corpus_citation_path": ROW, "excerpt": SOURCE},
        }
        for index in range(len(versions))
    ]
    return {
        "name": "entitled_to_supplement",
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Day",
        "source": ROW,
        "metadata": {"proof": {"atoms": atoms}},
        "versions": versions,
    }


def _case(resident, confined, *, day=NEW, holds=None):
    holds = (resident and not confined) if holds is None else holds
    return {
        "name": f"case_{day}_{resident}_{confined}",
        "period": {"period_kind": "custom", "name": "day", "start": day, "end": day},
        "input": {
            f"{MODULE}#input.is_resident": resident,
            f"{MODULE}#input.is_confined_to_public_institution": confined,
        },
        "output": {
            f"{MODULE}#entitled_to_supplement": "holds" if holds else "not_holds"
        },
    }


def _switched(rule, cases, *local_rules):
    """The conditions that a pair of cases switches, with the pair's days."""
    witnesses = sc._toggled_formula_boolean_selectors(
        {each["name"]: each for each in (rule, *local_rules)},
        asserted_by_rule={rule["name"]: cases},
        formula_environment={},
    )
    days = {id(case): case["period"]["start"] for case in cases}
    return {
        (w.selector_name, *sorted({days[key] for key in w.case_pair_identity}))
        for w in witnesses
    }


def _missing_pairs(rule, cases):
    facts = ("is_resident", "is_confined_to_public_institution")
    return _pair_findings(rule, cases, facts, SOURCE, ROW)


def _pair_findings(rule, cases, facts, source, row):
    module = {
        "format": "rulespec/v1",
        "inputs": [
            {"name": name, "entity": "Person", "dtype": "Boolean", "period": "Day"}
            for name in facts
        ],
        "rules": [rule],
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        source,
        corpus_citation_path=row,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return [i for i in issues if i.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id]


BOTH = [_case(True, False), _case(True, True), _case(False, False)]
SWITCHED = {("is_resident", NEW), ("is_confined_to_public_institution", NEW)}


@pytest.mark.parametrize(
    "formulas",
    [(PLAIN,), (PLAIN, PLAIN), (BRANCHED, PLAIN), ("is_resident", PLAIN)],
    ids=["one", "equal", "branched first", "different"],
)
def test_the_pairs_of_a_plain_formula_count_with_any_number_of_versions(formulas):
    assert _switched(_rule(*formulas), BOTH) == SWITCHED


def test_a_pair_counts_for_the_version_of_its_day():
    rule = _rule("is_resident", PLAIN)
    old = [
        _case(True, False, day=OLD),
        _case(True, True, day=OLD, holds=True),
        _case(False, False, day=OLD),
    ]
    # The first version doesn't read the second condition.
    assert _switched(rule, old) == {("is_resident", OLD)}


def test_an_old_pair_shows_what_only_the_old_version_reads():
    old = [_case(True, False, day=OLD), _case(True, True, day=OLD)]
    rule = _rule(PLAIN, "is_resident")
    confined = ("is_confined_to_public_institution", OLD)
    assert _switched(rule, old) == {confined}
    # The same facts today switch only what today's version reads.
    today = [_case(True, False), _case(True, True, holds=True), _case(False, False)]
    assert _switched(rule, today) == {("is_resident", NEW)}


STAYS = {
    "name": "stays_in_public_institution",
    "kind": "derived",
    "entity": "Person",
    "dtype": "Judgment",
    "period": "Day",
    "source": "us/statute/99/9998",
    "versions": [
        {
            "effective_from": "2020-01-01",
            "formula": (
                "is_confined_to_public_institution and not is_on_temporary_release"
            ),
        }
    ],
}


@pytest.mark.parametrize("day", [OLD, NEW])
@pytest.mark.parametrize(
    "formulas",
    [
        (INDIRECT, PLAIN),
        (PLAIN, INDIRECT),
        (PLAIN, "is_resident and not stays_in_public_institution"),
        (BRANCHED, INDIRECT),
    ],
    ids=["branched, plain", "plain, branched", "plain, plain", "branched, branched"],
)
def test_one_version_reads_the_fact_and_one_reads_a_rule_over_it(formulas, day):
    """Both names change between the two cases, but each version reads only one."""
    cases = [_case(*facts, day=day) for facts in ((True, False), (True, True))]
    for case in cases:
        confined = case["input"][f"{MODULE}#input.is_confined_to_public_institution"]
        case["input"][f"{MODULE}#input.is_on_temporary_release"] = False
        case["output"][f"{MODULE}#{STAYS['name']}"] = (
            "holds" if confined else "not_holds"
        )
    own = formulas[day == NEW]
    read = (
        STAYS["name"] if STAYS["name"] in own else "is_confined_to_public_institution"
    )
    assert _switched(_rule(*formulas), cases, STAYS) == {(read, day)}
    # The version alone shows the same.
    alone = {
        **_rule(own),
        "versions": [{"effective_from": "2020-01-01", "formula": own}],
    }
    assert _switched(alone, cases, STAYS) == {(read, day)}


def test_a_local_rule_may_be_asserted_where_it_is_reached():
    """The case that the condition blocks never reaches the local rule."""
    rule = _rule(*["if is_confined_to_public_institution: false else: lives_here"] * 2)
    lives_here = {
        **STAYS,
        "name": "lives_here",
        "versions": [{"effective_from": "2020-01-01", "formula": "is_resident"}],
    }
    cases = [_case(True, False), _case(True, True)]
    cases[0]["output"][f"{MODULE}#lives_here"] = "holds"
    confined = {("is_confined_to_public_institution", NEW)}
    assert _switched(rule, cases, lives_here) == confined


def test_cases_of_two_days_are_no_pair():
    rule = _rule(PLAIN, PLAIN)
    assert _switched(rule, [_case(True, False, day=OLD), _case(True, True)]) == set()


def test_a_wrong_answer_shows_nothing():
    wrong = [_case(True, False), _case(True, True, holds=True)]
    assert _switched(_rule(PLAIN, PLAIN), wrong) == set()


def test_the_finding():
    rule = _rule(PLAIN, PLAIN)
    assert _missing_pairs(rule, BOTH) == []
    assert _missing_pairs(rule, BOTH[:1])


NZ_ROW = "nz/statute/act/public/2025/0101/section/17"
NZ_MODULE = "nz:statutes/act/public/2025/0101/section/17"
PERMIT = (
    "The permit is valid unless the permit review or the renewal fee is outstanding.",
    "This section is subject to clause 7 (Permit review) of Schedule 4.",
    "This section is subject to clause 9 (Renewal fee) of Schedule 5.",
)


def _permit_findings(*formulas, as_rows=False):
    """Three conditions, two pairs. The last two conditions need no pair.

    ``as_rows`` moves each case's facts and answer into a table row.
    """
    facts = ("has_permit_review", "has_renewal_fee")
    versions = [
        {"effective_from": start, "formula": formula}
        for start, formula in zip(STARTS, formulas)
    ]
    rule = {
        **_rule(),
        "name": "permit_is_valid",
        "source": NZ_ROW,
        "versions": versions,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": f"versions[{index}].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": NZ_ROW, "excerpt": text},
                    }
                    for index in range(len(versions))
                    for text in PERMIT
                ]
            }
        },
    }
    cases = [
        {
            **_case(True, True),
            "name": f"case_{review}_{fee}",
            "input": {
                f"{NZ_MODULE}#input.{name}": value
                for name, value in zip(facts, (review, fee))
            },
            "output": {
                f"{NZ_MODULE}#permit_is_valid": "not_holds"
                if review or fee
                else "holds"
            },
        }
        for review, fee in ((False, False), (True, False), (False, True))
    ]
    if as_rows:
        for case in cases:
            case["tables"] = {"Person": [case["input"]]}
            case["input"] = {}
            case["output"] = {name: [value] for name, value in case["output"].items()}
    return _pair_findings(rule, cases, facts, " ".join(PERMIT), NZ_ROW)


@pytest.mark.parametrize(
    "old",
    [
        "if has_permit_review: false else: not has_renewal_fee",
        "if has_renewal_fee: false else: not has_permit_review",
    ],
)
@pytest.mark.parametrize("as_rows", [False, True])
def test_a_new_pair_leaves_no_condition_open_that_was_met(old, as_rows):
    """The joined text shows one pair, and it meets the first sentence.

    Rows are matched a second time, so a new pair of theirs isn't counted at all.
    """
    new = "not has_permit_review and not has_renewal_fee"
    assert _permit_findings(old, new, as_rows=as_rows) == []


def _branch(text):
    return sc.SourceStructureBranch((), "exception-clause", "source unit", text, 0, 1)


def _pair(name, *, one_version):
    return sc._ExceptionWitness(
        "rule", name, True, True, True, False, None, one_version=one_version
    )


def test_every_condition_that_the_old_pairs_meet_stays_met():
    """All graphs of three conditions and three pairs, one of them new."""
    branches = [_branch(text) for text in "abc"]
    pairs = [_pair(name, one_version=name == "z") for name in "xyz"]
    for edges in itertools.product((False, True), repeat=9):
        graph = {
            branch: {pair for k, pair in enumerate(pairs) if edges[3 * i + k]}
            for i, branch in enumerate(branches)
        }
        old = {b: {p for p in found if not p.one_version} for b, found in graph.items()}
        left = sc._unmatched_exception_branches(graph)
        before = sc._unmatched_evidence_obligations(old)
        assert left == tuple(branch for branch in before if branch in left)
        assert len(left) == len(sc._unmatched_evidence_obligations(graph))


def test_of_two_equal_pairs_the_old_one_is_kept():
    for first, second in ((True, False), (False, True)):
        pairs = {_pair("x", one_version=first)}
        sc._add_pairs(pairs, {_pair("x", one_version=second)})
        assert [pair.one_version for pair in pairs] == [False]
