"""An address with an edition at its end is read as the same place in the law.

The law texts here are made up for these tests, except the sentences of 7 CFR 273.7
that name its paragraph (b)(1). Each test that the ending is read
has a twin in which something only looks like the ending, or in which an address
counts for itself alone.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import cli, validation_waiver_scope
from axiom_encode.edition_address import (
    file_at_its_place,
    labels_at_their_place,
    own_address_as_place,
    place_in_the_law,
)
from axiom_encode.harness import (
    evals,
    non_computational,
    paragraph_after_reference,
    pre_encode_gate,
    start_date_evidence,
    surrounding_context,
    text_unchanged_since,
    us_code_item_scope,
    us_regulation_item_scope,
)
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.leaf_paragraph_roman import (
    leaf_paragraph_unit_chain,
    rule_source_cites_only_unit_section,
    rule_source_unit_scope,
    rule_source_us_code_chains,
    us_code_unit_chain,
)
from axiom_encode.harness.numeric_recall_structural_labels import (
    structural_label_discharges,
)
from axiom_encode.harness.us_code_source_labels import read_unit_source_label
from axiom_encode.prompts.encoder import requirement_mark_guidance
from axiom_encode.rulespec_citation_paths import citation_rulespec_path
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import _write_rows

ENDING = "--edition-2026-04"
RULE = "us/regulation/7/900/7/b/1"
LAW = "us/statute/7/9915/o/2"
ONLY_LOOKS_LIKE_IT = [
    RULE + "--edition-2026",
    RULE + "--edition-2026-4",
    RULE + "--edition-2026-13",
    RULE + "--edition-2026-00",
    RULE + "--edition-2026-04-01",
    RULE + "--edition-26-04",
    RULE + "--Edition-2026-04",
    RULE + "-edition-2026-04",
    RULE + "--edition-2026-04/i",
    RULE + "--edition-2026-04#output",
    RULE + "--edition-2026-04 ",
    RULE + "--edition-2026-04\n",
    RULE + "--edition-2025-04--edition-2026-04",
    "us/regulation/7/900/7--edition-2025-04/b/1--edition-2026-04",
    "us/regulation/7/900/7/--edition-2026-04",
]
NOT_FEDERAL = [
    "us-zz/regulation/7/900/7--edition-2026-04",
    "us-zz/manual/book--edition-2026-10/page-4",
    "us/guidance/office/memo--edition-2026-04",
    "zz/statute/7/900--edition-2026-04",
]
# (v) and (i) are letters too: only the place tells that they are Roman here.
ITEMS = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii"]
TEXT = "(1) These persons are exempt:\n\n" + "\n\n".join(
    f"({item}) A person of kind {index}." for index, item in enumerate(ITEMS, 1)
)


def paths(address: str, text: str = TEXT) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in sc.recognize_source_structure(text, corpus_citation_path=address)
    ]


@pytest.mark.parametrize(
    "place",
    [
        RULE,
        LAW,
        "us/regulation/7/900/7",
        "us/statute/42/1396a-1",
        "us:regulations/7-cfr/900/7/b/1",
        "us:statutes/7/9915/o/2",
    ],
)
def test_the_ending_is_no_part_of_the_place(place):
    assert place_in_the_law(place + ENDING) == place
    assert place_in_the_law(place) == place


@pytest.mark.parametrize("address", [*ONLY_LOOKS_LIKE_IT, *NOT_FEDERAL, ""])
def test_what_only_looks_like_the_ending_stays(address):
    assert place_in_the_law(address) == address


def test_the_entries_for_states_keep_their_whole_address():
    addresses = {row["citation_path"] for row in rr.load()}
    stated = {a for a in addresses if a.startswith("us-") and "--edition-" in a}
    assert stated
    assert {place_in_the_law(address) for address in stated} == stated


def test_a_text_keeps_every_other_address():
    other = RULE + "--edition-2025-04"
    text = (
        f"{RULE}{ENDING}(i), {other}(i), {RULE}(i), {RULE}{ENDING}-x, a{RULE}{ENDING}"
        f", {RULE}{ENDING}/i"
    )
    assert own_address_as_place(text, RULE + ENDING) == (
        f"{RULE}(i), {other}(i), {RULE}(i), {RULE}{ENDING}-x, a{RULE}{ENDING}"
        f", {RULE}{ENDING}/i"
    )
    assert own_address_as_place(text, RULE) == text


@pytest.mark.parametrize(
    "path,place",
    [
        (f"/r/us/regulations/7-cfr/900/7/b/1{ENDING}.yaml", "7/b/1.yaml"),
        (f"/r/us/regulations/7-cfr/900/7/b/1{ENDING}.test.yaml", "7/b/1.test.yaml"),
        (f"us/regulations/7-cfr/900/7{ENDING}", "7"),
        (f"/r/us/regulations/7-cfr/900/7--edition-2025-04{ENDING}.yaml", None),
        (f"regulations/7-cfr/900/7{ENDING}", None),
        (f"/r/rulespec-us/regulations/7-cfr/900/7{ENDING}.yaml", None),
        (f"/r/us/regulations/7-cfr/900/7/b{ENDING}/1.yaml", None),
        ("/r/us/regulations/7-cfr/900/7/b/1--edition-2026.yaml", None),
        (f"/r/us-zz/regulations/7-cfr/900/7/b/1{ENDING}.yaml", None),
        (f"/r/us/policies/office/memo{ENDING}.yaml", None),
    ],
)
def test_the_place_of_a_file(path, place):
    found = file_at_its_place(Path(path))
    if place is None:
        assert found == Path(path)
    else:
        assert found == Path(path.split("/900/")[0]) / "900" / place


def test_the_labels_below_an_address():
    assert labels_at_their_place("us/regulation/7/900/7", ("b", "1" + ENDING)) == (
        "b",
        "1",
    )
    assert labels_at_their_place(RULE + ENDING, ("b", "1" + ENDING)) == ("b", "1")
    assert labels_at_their_place(RULE, ("b" + ENDING, "1")) == ("b" + ENDING, "1")
    assert labels_at_their_place(RULE, ()) == ()


def test_the_paragraphs_of_a_regulation_are_found():
    assert paths(RULE) == ["1", *ITEMS]
    assert paths(RULE + ENDING) == paths(RULE)


@pytest.mark.parametrize("address", ONLY_LOOKS_LIKE_IT[:4])
def test_the_paragraphs_are_read_by_the_place_alone(address):
    assert paths(address) != paths(RULE)


SECTION = "us/regulation/7/900/7"
ACT = "us/statute/7/9915"
POLICY = Path("/r/rulespec-us/us")
LIST = "(2) Limit. The rule holds for:\n\n(A) one;\n\n(B) two; and\n\n(C) three."
REFERENCES = (
    "Add paragraph (c)(4) of this section to paragraph (b)(1)(viii) of this section."
)


def own_target(address: str) -> str:
    return address.replace("us/regulation/7/", "us:regulations/7-cfr/").replace(
        "us/statute/", "us:statutes/"
    )


def own_file(address: str) -> Path:
    return POLICY / f"{own_target(address).removeprefix('us:')}.yaml"


def defers_on(paragraph: str, address: str) -> bool:
    reason = (
        f"Cannot be computed until paragraph {paragraph} of this section is encoded."
    )
    return sc._reason_defers_on_own_cfr_section(reason, address)


def waits_for(section: str, address: str) -> bool:
    return sc._reason_dependency_is_source_bound(
        f"Cannot be computed until {section} is encoded.",
        f"(a) The amount is the amount determined under {section}.",
        corpus_citation_path=address,
        path=("a",),
    )


def cited_in(source: str, address: str) -> set[tuple[str, ...]]:
    payload = {"rules": [{"name": "amount", "kind": "derived", "source": source}]}
    return paragraph_after_reference._cited_paths(
        payload, corpus_citation_path=address, branches=()
    )


# What is read, the address without an edition, and the reading.
READINGS = {
    "the section of a regulation": (RULE, sc._cfr_unit_identity),
    "the other paragraphs of the section, in a deferral": (
        RULE,
        lambda a: [defers_on("(b)(2)", a), defers_on("(b)(1)(i)", a)],
    ),
    "the citation that a deferral needs": (
        LAW,
        lambda a: sc._imprecise_deferral_retry_shape(
            corpus_citation_path=a, path=("A",)
        ),
    ),
    "the paragraphs behind a section sign": (
        ACT,
        lambda a: sc._paths_from_source_reference(
            "§ 9915(a)(1)", corpus_citation_path=a
        ),
    ),
    "the unit behind a section sign": (
        ACT,
        lambda a: sc._source_reference_targets_authoritative_unit(
            "§ 9915", corpus_citation_path=a
        ),
    ),
    "the citations of a section": (SECTION, sc._authoritative_source_unit_aliases),
    "the citations of a paragraph": (LAW, sc._authoritative_source_unit_aliases),
    "a section with a hyphen": (
        "us/statute/42/9915c-1/b/3",
        sc._authoritative_source_unit_aliases,
    ),
    "the unit's own section, which no deferral waits for": (
        ACT,
        lambda a: [waits_for(own, a) for own in ("§ 9915", "7 U.S.C. 9915")],
    ),
    "another section of the same act": (
        ACT,
        lambda a: sc._reason_names_missing_same_act_dependency(
            "Section 9915(1) cannot be computed until section 2 of this act is encoded.",
            "(1) Subject to section 2 of this act, the rate is 3%.",
            corpus_citation_path=a,
            path=("1",),
        ),
    ),
    "an item of a paragraph, in a reason": (
        LAW,
        lambda a: [
            pattern.pattern
            for pattern in sc._current_statute_branch_patterns(a, ("A",))
        ],
    ),
    "the citation of an item": (
        LAW,
        lambda a: sc._branch_reason_citation_form(
            a,
            sc.recognize_source_structure(LIST, corpus_citation_path=LAW)[1],
        ),
    ),
    "the compared version of a regulation": (
        SECTION,
        lambda a: text_unchanged_since._expected(a, date(2020, 1, 1)),
    ),
    "a section number that looks like a date": (
        "us/statute/7/9-15",
        lambda a: start_date_evidence._is_own_section_number("9-15", a),
    ),
    "the item that opens a quotation": (
        LAW,
        lambda a: us_code_item_scope.item_that_opens(LIST, "(B) two; and", a),
    ),
    "the paragraphs that a source cites": (
        RULE,
        lambda a: us_regulation_item_scope.cited_provisions("7 CFR 900.7(b)(1)(ii)", a),
    ),
    "the unit's own address in a source": (
        RULE,
        lambda a: us_regulation_item_scope.cited_provisions(f"{a}(ii)", a),
    ),
    "the section of another title": (
        ACT,
        lambda a: [cited_in(f"{n} U.S.C. § 9915(b)", a) for n in (7, 8)],
    ),
    "the paragraph of a statute's file": (
        LAW,
        lambda a: vp._statute_path_parts_for_file(own_file(a), POLICY),
    ),
    "the paragraph of a statute's draft": (
        LAW,
        lambda a: vp._statute_path_parts_for_draft(
            Path("/out/runner", own_file(a).relative_to(POLICY)),
            {"source_verification": {"corpus_citation_path": a}},
        ),
    ),
    "the paragraph of a file": (
        RULE,
        lambda a: vp._same_section_path_parts_for_file(own_file(a), POLICY),
    ),
    "the section of a statute's file": (
        ACT,
        lambda a: vp.ValidatorPipeline._infer_section_from_rulespec_path(
            SimpleNamespace(policy_repo_path=POLICY), own_file(a)
        ),
    ),
    "the paragraphs that a citation names": (
        SECTION,
        lambda a: vp._source_citation_subparagraph_paths("7 CFR 900.7(b)(1)", a),
    ),
    "the citation in a message": (
        SECTION,
        lambda a: vp._format_source_subparagraph_citation(a, "b"),
    ),
    "the row of a file": (
        RULE,
        lambda a: vp._corpus_citation_path_covers_rules_file_scope(
            a,
            root="regulations",
            section_parts=("7-cfr", "900", "7"),
            current_fragments=("b", "1"),
        ),
    ),
    "the prompt: the section": (SECTION, evals._us_cfr_unit_section_key),
    "the prompt: other paragraphs": (
        RULE,
        lambda a: evals._own_cfr_section_reference_group(a, REFERENCES),
    ),
    "the prompt: the section of a statute": (ACT, evals._section_for_eval_identifier),
    "the prompt: the paragraph of a statute": (
        LAW,
        evals._citation_parts_for_eval_identifier,
    ),
    "the prompt: the labels of the target": (
        RULE,
        lambda a: evals._legal_fragments_from_rulespec_ref(own_target(a)),
    ),
    "the prompt: the section of a context file": (
        SECTION,
        lambda a: evals._cfr_context_import_section_key(own_target(a)),
    ),
    "the prompt: the numbers that an amending act names": (
        SECTION,
        lambda a: (
            evals._target_document_identifiers(
                target_citation_path=a,
                target_document_citation_path=None,
                row=None,
                parent_document_row=None,
            ).structured_phrases
        ),
    ),
    "the prompt: the law that an import names": (
        RULE,
        lambda a: evals._import_target_to_statute_citation(f"{own_target(a)}#amount"),
    ),
    "the prompt: the name for an import": (
        ACT,
        lambda a: evals._citation_example_suffix(own_target(a)),
    ),
    "the prompt: the names for an import": (
        LAW,
        lambda a: evals._citation_example_suffixes(own_target(a)),
    ),
    "the prompt: the instruction on SNAP pages": (
        "us/statute/7/2014",
        requirement_mark_guidance,
    ),
    "the section that a deferral waits for": (
        ACT,
        lambda a: sc._reason_identifies_blocker(
            "Section 9915 is not encoded.", f"{own_target(a)}#amount"
        ),
    ),
    "the address of a regulation in a reason": (
        RULE,
        lambda a: [
            (citation.identity, citation.fragments)
            for citation in sc._cfr_dependency_citations(
                f"It needs {a}.", unit_title=None
            )
        ],
    ),
    "the gate before the encoder: the unit's own mark": (
        RULE,
        lambda a: sorted(pre_encode_gate._target_markers(a)),
    ),
    "the letter and number of a regulation": (RULE, leaf_paragraph_unit_chain),
    "the levels of a statute": (LAW + "/A", us_code_unit_chain),
    "the levels that a source cites": (
        LAW + "/A",
        lambda a: rule_source_us_code_chains("7 U.S.C. 9915(o)(2)(A)(i)", a),
    ),
}


@pytest.mark.parametrize("name", READINGS)
def test_each_reading_takes_the_place(name):
    """The same answer with the ending, and another one with half of it."""
    place, read = READINGS[name]

    def answer(ending: str) -> str:
        said = repr(read(place + ending))
        for form in (str, own_target, sc._rulespec_target_base):
            said = said.replace(form(place + ending), form(place))
        return said

    assert answer(ENDING) == answer("")
    assert answer("--edition-2026") != answer("")


@pytest.mark.parametrize("ending", ["", ENDING])
def test_a_source_that_leaves_a_section_aside_names_no_blocker(ending):
    def waits(source):
        return sc._source_scope_identifies_blocker(
            source,
            f"us:statutes/7/9915{ending}#amount",
            corpus_citation_path="us/statute/7/9916",
        )

    assert waits("The amount is determined under section 9915.")
    assert not waits("Section 9915 remains unaffected.")


@pytest.mark.parametrize("ending,number", [("", 0), (ENDING, 0), ("--edition-2026", 1)])
@pytest.mark.parametrize("section", ["9915", "9914"])
def test_an_import_from_the_named_section_replaces_no_own_term(
    tmp_path, section, ending, number
):
    root = tmp_path / "rulespec-us"
    unit = root / "statutes/7/9914/b.yaml"
    unit.parent.mkdir(parents=True)
    (unit.parent / "c.yaml").write_text(
        "format: rulespec/v1\nmodule:\n  deferred_outputs:\n"
        "  - output: us:statutes/7/9914/c#qualified_wages\n    reason: Later.\n"
        "rules: []\n"
    )
    unit.write_text(
        f"format: rulespec/v1\nimports:\n- us:statutes/7/{section}{ending}#"
        "qualified_wages_and_costs\nmodule:\n"
        "  summary: The cap holds for qualified wages determined under section 9915.\n"
        "rules:\n- name: capped\n  kind: derived\n  entity: Person\n"
        "  dtype: Money\n  period: Year\n  versions:\n"
        "  - effective_from: '2021-01-01'\n"
        "    formula: min(10000, qualified_wages_and_costs)\n"
    )
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=None,
    )
    issues = pipeline._check_unrelated_same_section_term_imports(unit)
    assert len(issues) == number


@pytest.mark.parametrize("unit", [RULE, RULE + ENDING])
def test_a_rule_names_its_own_unit(unit):
    assert rule_source_unit_scope("7 CFR 900.7(b)(1)(ii)", unit) == "(b)(1)(ii)"
    for source in ("7 CFR 900.7(b)(1)(ii)", unit, f"{unit}(ii)"):
        assert rule_source_cites_only_unit_section(source, unit)
    assert not rule_source_cites_only_unit_section("7 CFR 900.8(b)(1)(ii)", unit)


def test_half_an_ending_names_no_unit():
    unit = RULE + "--edition-2026"
    assert rule_source_unit_scope("7 CFR 900.7(b)(1)(ii)", unit) is None
    assert not rule_source_cites_only_unit_section("7 CFR 900.7(b)(1)(ii)", unit)


def test_a_rule_names_its_own_paragraph_of_a_statute():
    place = "us/statute/7/9915/o/2/A"
    wanted = read_unit_source_label("7 USC 9915(o)(2)(A)(i)", place)
    assert wanted is not None
    assert read_unit_source_label("7 USC 9915(o)(2)(A)(i)", place + ENDING) == wanted
    assert read_unit_source_label("7 USC 9915(o)(3)(A)(i)", place + ENDING) is None
    own = read_unit_source_label(f"{place}{ENDING}(i)", place + ENDING)
    assert own == wanted
    assert read_unit_source_label(f"{place}{ENDING}(i)", place) is None


def test_the_numbers_of_the_labels():
    text = "(2) Limit. The unit counts 3 months under 7 U.S.C. 9915(o)(4)."
    assert structural_label_discharges(text, corpus_citation_path=LAW)
    assert structural_label_discharges(
        text, corpus_citation_path=LAW + ENDING
    ) == structural_label_discharges(text, corpus_citation_path=LAW)


def module(address: str, source: str, output: str | None = None) -> str:
    deferred = (
        f"  deferred_outputs:\n  - output: {output}\n    reason: Not encoded here.\n"
        if output
        else ""
    )
    return (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {address}\n{deferred}"
        "rules:\n- name: person_exempt\n  kind: derived\n  entity: Person\n"
        f"  dtype: Judgment\n  period: Month\n  source: {source}\n"
        "  versions:\n  - effective_from: '2020-01-01'\n    formula: person_kind_1\n"
    )


@pytest.mark.parametrize("ending", ["", ENDING])
def test_a_rule_of_the_requested_paragraph_is_in_scope(ending):
    def issues(source):
        return vp.find_out_of_scope_rule_source_issues(
            module(LAW + ending, source), requested_source=LAW + ending
        )

    assert not issues("7 USC 9915(o)(2)(A)")
    assert not issues("7 USC 9915(o)(2)(A), sentence 2")
    assert not issues(LAW + ending)
    assert not issues(f"{LAW}{ending}, table 1")
    assert len(issues("7 USC 9915(o)(3)(A)")) == 1


@pytest.mark.parametrize("ending", ["", ENDING])
def test_the_coverage_of_a_paragraph_reads_its_label(ending):
    address = "us/regulation/7/900/7/b" + ending
    own = "us:regulations/7-cfr/900/7/b" + ending
    text = '(b) "Caretaker" means a person who cares for a child.\n'

    def issues(source, output=None):
        return vp.find_source_subparagraph_coverage_issues(
            module(address, source, output),
            rules_file=Path(f"/r/rulespec-us/us/{own.removeprefix('us:')}.yaml"),
            source_texts={address: text},
            requested_source=address,
        )

    found = issues("7 CFR 900.8")
    assert len(found) == 1 and "7 CFR 900.7(b)" in found[0]
    assert not issues("7 CFR 900.7(b)")
    assert not issues("7 CFR 900.8", f"{own}#person_exempt_by_care")


@pytest.mark.parametrize("ending", ["", ENDING])
def test_a_deferral_names_a_place_of_the_section(tmp_path, ending):
    root = tmp_path / "rulespec-us" / "us"
    cited = root / "regulations/7-cfr/900/7/b/1.yaml"
    cited.parent.mkdir(parents=True)
    cited.write_text("format: rulespec/v1\nrules: []\n")

    def issues(named):
        content = (
            "format: rulespec/v1\nmodule:\n"
            "  summary: Work is asked of everyone unless paragraph (b)(1) frees them.\n"
            "  deferred_outputs:\n"
            "  - output: us:regulations/7-cfr/900/7#must_work_exception\n"
            f"    reason: Not encoded here.\n    blocked_by: [{named}]\n"
            "rules:\n- name: must_work\n  kind: derived\n  entity: Person\n"
            "  dtype: Judgment\n  period: Month\n"
            "  versions:\n  - effective_from: '2020-01-01'\n    formula: person\n"
        )
        return vp.find_missing_same_section_subsection_import_issues(
            content,
            rules_file=root / f"regulations/7-cfr/900/7{ending}.yaml",
            policy_repo_path=root,
        )

    section = "us:regulations/7-cfr/900/7"
    assert not issues(f"{section}{ending}#exemptions")
    found = issues(f"{section}--edition-2026#exemptions")
    assert len(found) == 1 and "regulations/7-cfr/900/7/b/1" in found[0]


@pytest.mark.parametrize("ending", ["", ENDING])
def test_a_name_that_repeats_the_paragraph(tmp_path, ending):
    policy = tmp_path / "rulespec-us" / "us"
    file = policy / "statutes/7/9915/o" / f"2{ending}.yaml"
    content = module(LAW + ending, "7 USC 9915(o)(2)").replace(
        "person_exempt", "person_exempt_9915_o_2"
    )
    found = vp.find_rule_name_path_suffix_issues(
        content, rules_file=file, policy_repo_path=policy
    )
    assert len(found) == 1


def test_an_import_counts_for_its_own_address_alone():
    own = "statutes/7/9915/o/2"
    covers = vp._imports_cover_path_static
    assert covers({own}, own) and covers({own + ENDING}, own + ENDING)
    assert not covers({own}, own + ENDING)
    assert not covers({own + ENDING}, own)


def test_a_file_keeps_the_address_of_its_unit():
    assert citation_rulespec_path(RULE + ENDING) != citation_rulespec_path(RULE)
    assert citation_rulespec_path(RULE + ENDING).stem == "1" + ENDING


def test_an_entry_counts_for_its_own_address_alone(monkeypatch):
    def row(address):
        return dict(
            citation_path=address,
            source_text_sha256=rr.text_sha256(TEXT),
            physical_start=TEXT.index("A person of kind 1"),
            text="A person of kind 1",
            reading="names_a_class",
            operand_words=[["kind", "1"]],
            reason="Synthetic",
            not_examined=["meaning"],
            reviewer_must_verify=["meaning"],
            author="A",
            reviewer="Model B",
            reviewed_at="2026-01-01",
            review_evidence="docs/validator-checks.md",
        )

    for own, other in ((RULE, RULE + ENDING), (RULE + ENDING, RULE)):
        monkeypatch.setattr(rr, "load", lambda own=own: [row(own)])
        assert rr.lookup(own, TEXT)
        assert not rr.lookup(other, TEXT)


@pytest.mark.parametrize("ending", ["", ENDING])
def test_the_citation_form_in_a_deferral(tmp_path, ending):
    address = "us/regulation/7/900/7" + ending
    file = tmp_path / "us/regulations/7-cfr/900" / f"7{ending}.yaml"
    file.parent.mkdir(parents=True)
    file.write_text(
        module(
            address, "7 CFR 900.7(a)", f"us:regulations/7-cfr/900/7{ending}/b#care"
        ).replace("Not encoded here.", "7 CFR 900.7(b) needs the register of care.")
    )
    repaired = cli._try_repair_generated_deferred_canonical_citations_for_apply(
        SimpleNamespace(output_file=str(file)),
        output_root=tmp_path,
        issues=[
            "[complete-source-unit:deferral] `module.deferred_outputs[0]`: literal "
            f"canonical citation required in `reason` is `{address}(b)`"
        ],
    )
    assert repaired == ["module.deferred_outputs[0].reason"]
    assert re.search(
        re.escape(f"reason: {address}(b) needs the register of care."), file.read_text()
    )


# -- the text around a unit ------------------------------------------------------

SNAP = "us/regulation/7/273/7"
EXEMPT = f"{SNAP}/b/1"
# The six paragraphs outside (b) whose own text names (b)(1), with that text.
NAME_B_1 = {
    f"{SNAP}/a/1": "(1) As a condition of eligibility for SNAP benefits, each household "
    "member not exempt under paragraph (b)(1) of this section must comply with the "
    "following SNAP work requirements.",
    f"{SNAP}/a/4": "(4) Strikers whose households are eligible under the criteria in "
    "§ 273.1(e) are subject to SNAP work requirements unless they are exempt under "
    "paragraph (b)(1) of this section at the time of application.",
    f"{SNAP}/c/1/i": "(i) The State agency must register for work each household member "
    "not exempted by the provisions of paragraph (b)(1) of this section.",
    f"{SNAP}/c/6/x": "(x) If the State agency universally work registers all SNAP "
    "applicants, this method must specify how the State agency excludes those exempt "
    "from work registration under paragraph (b)(1) of this section.",
    f"{SNAP}/f/7/ii": "(ii) However, if the noncomplying individual meets one of the "
    "work registration exemptions provided in paragraph (b)(1) of this section, the "
    "individual will not be disqualified.",
    f"{SNAP}/f/7/iv": "(iv) The individual meets one of the work registration exemptions "
    "provided in paragraph (b)(1) of this section.",
}
EXEMPT_TEXT = "(1) The following persons are exempt from SNAP work requirements."
SECTION_ROWS = {
    **NAME_B_1,
    EXEMPT: EXEMPT_TEXT,
    f"{SNAP}/b/2": "(2) A person who loses an exemption must register for work.",
    f"{SNAP}/b/3": "(3) State agencies must screen individuals for all exemptions "
    "listed in paragraph (b)(1) of this section.",
}


def snap_release(
    root: Path, *endings: str, plain: bool = True, text: str = EXEMPT_TEXT
):
    """Section 273.7 in one file, and (b)(1) once more in a file for each ending."""

    texts = dict(SECTION_ROWS)
    for depth in (7, 6, 5):
        for path in sorted({"/".join(path.split("/")[:depth]) for path in texts}):
            marker = "" if path == SNAP else f"({path.rpartition('/')[2]}) "
            below = [
                texts[item] for item in sorted(texts) if item.rpartition("/")[0] == path
            ]
            words = f"{marker}Words of this level."
            texts.setdefault(path, "\n\n".join([words, *below]))
    texts = {path: texts[path] for path in sorted(texts)}
    if not plain:
        del texts[EXEMPT]
    scopes = [("us", "regulation", "2026-01-01-section")]
    _write_rows(
        root, scopes[0], [{"citation_path": p, "body": t} for p, t in texts.items()]
    )
    for ending in endings:
        scopes.append(("us", "regulation", f"2026-01-01-one{ending}"))
        row = {"citation_path": EXEMPT + ending, "body": text}
        _write_rows(root, scopes[-1], [row])
    return bind_test_corpus_release(root, "edition-test", scopes)


def around(path: str, release) -> surrounding_context.SurroundingContext:
    return surrounding_context.surrounding_context(path, release)


def paths_around(path: str, release) -> list[str]:
    return [item.citation_path for item in around(path, release).limiting]


def test_the_six_paragraphs_of_273_7_that_name_b_1_stand_around_it(tmp_path):
    once = snap_release(tmp_path / "once")
    twice = snap_release(tmp_path / "twice", ENDING)
    found = paths_around(EXEMPT + ENDING, twice)
    assert [path for path in found if path in NAME_B_1] == list(NAME_B_1)
    assert sorted(found) == sorted([*NAME_B_1, f"{SNAP}/b/2", f"{SNAP}/b/3"])
    assert around(EXEMPT + ENDING, twice) == around(EXEMPT, once)


@pytest.mark.parametrize("unit", [EXEMPT, f"{SNAP}/b/2", f"{SNAP}/a/1"])
def test_a_second_row_of_a_place_is_not_shown_beside_the_first(tmp_path, unit):
    once = snap_release(tmp_path / "once")
    twice = snap_release(
        tmp_path / "twice", ENDING, "--edition-2025-10", text="(1) Other words."
    )
    assert around(unit, twice) == around(unit, once)
    assert "Other words." not in around(unit, twice).text


@pytest.mark.parametrize("unit", [f"{SNAP}/b/2", f"{SNAP}/a/1", f"{EXEMPT}/i"])
def test_of_two_editions_without_a_plain_row_none_is_shown(tmp_path, unit):
    release = snap_release(
        tmp_path, ENDING, "--edition-2026-10", plain=False, text="(1) Other words."
    )
    context = around(unit, release)
    assert context.undecided == (EXEMPT,)
    assert "Other words." not in context.text
    assert context.manifest_payload()["more_than_one_edition"] == [EXEMPT]
    for guidance in (
        surrounding_context.encoder_guidance(context),
        surrounding_context.reviewer_guidance(context),
    ):
        assert f"nothing says which one counts:\n{EXEMPT}.\n" in guidance


def test_the_edition_of_the_unit_decides_for_its_own_place(tmp_path):
    release = snap_release(tmp_path, ENDING, "--edition-2026-10", plain=False)
    context = around(EXEMPT + ENDING, release)
    assert context.undecided == ()
    assert set(NAME_B_1) < {item.citation_path for item in context.limiting}
    assert "nothing says which one counts" not in surrounding_context.encoder_guidance(
        context
    )


def test_two_editions_in_another_section_are_no_matter_for_a_unit(tmp_path):
    scope = ("us", "regulation", "2026-01-01-sections")
    rows = [
        {"citation_path": "us/regulation/7/900/8", "body": "(a) One. (b) Two."},
        {"citation_path": "us/regulation/7/900/8/a", "body": "(a) One."},
        {"citation_path": "us/regulation/7/900/8/b", "body": "(b) Two."},
        *(
            {"citation_path": SECTION + ending, "body": "(a) Three."}
            for ending in (ENDING, "--edition-2026-10")
        ),
    ]
    _write_rows(tmp_path, scope, rows)
    release = bind_test_corpus_release(tmp_path, "edition-test", [scope])
    assert around("us/regulation/7/900/8/a", release).undecided == ()
    assert around(f"{SECTION}/a", release).undecided == (SECTION,)


def test_two_editions_below_a_unit_do_not_stand_around_it(tmp_path):
    release = snap_release(tmp_path, ENDING, "--edition-2026-10", plain=False)
    assert around(SNAP, release).undecided == ()
    assert around(f"{SNAP}/b", release).undecided == ()


def test_the_text_above_is_unread_where_no_edition_of_it_counts(tmp_path):
    release = snap_release(tmp_path, ENDING, "--edition-2026-10", plain=False)
    assert start_date_evidence._texts_above(f"{EXEMPT}/i", release) is None
    assert start_date_evidence._texts_above(f"{SNAP}/a/1", release) is not None
    assert not start_date_evidence._text_above_is_dateless(f"{EXEMPT}/i", release)


def test_the_unit_alone_is_enough_to_find_the_paragraphs_that_name_it(tmp_path):
    release = snap_release(tmp_path, ENDING, plain=False)
    assert set(NAME_B_1) < set(paths_around(EXEMPT + ENDING, release))
    # For its neighbor the row stands under the address that is stored, and the
    # label of the paragraph is left out of its text as for any row.
    beside = {i.citation_path: i for i in around(f"{SNAP}/b/2", release).limiting}
    assert beside[EXEMPT + ENDING].pieces == (EXEMPT_TEXT.removeprefix("(1) "),)
    assert EXEMPT not in beside
    # Above a unit only a row at the address of the place is found.
    above = [item.citation_path for item in around(f"{EXEMPT}/i", release).ancestors]
    assert SNAP in above
    assert not [path for path in above if path.startswith(EXEMPT)]


def test_a_row_that_only_looks_like_an_edition_stays_a_row_of_its_own(tmp_path):
    release = snap_release(tmp_path, "--edition-2026")
    assert EXEMPT + "--edition-2026" in paths_around(f"{SNAP}/b/2", release)
    assert not set(NAME_B_1) & set(paths_around(EXEMPT + "--edition-2026", release))


def test_the_text_above_is_read_without_the_second_row(tmp_path):
    once = snap_release(tmp_path / "once")
    twice = snap_release(tmp_path / "twice", ENDING)
    for read in (
        start_date_evidence._text_above_is_dateless,
        start_date_evidence._texts_above,
    ):
        assert read(EXEMPT + ENDING, twice) == read(EXEMPT, once)
        assert read(f"{SNAP}/b/2", twice) == read(f"{SNAP}/b/2", once)
    assert start_date_evidence._text_above_is_dateless(EXEMPT + ENDING, twice)


@pytest.mark.parametrize("ending", [ENDING, "--edition-2026"])
def test_a_unit_is_no_sibling_of_its_own_place(tmp_path, ending):
    scope = ("us", "regulation", "2026-01-01-headings")
    rows = [
        {"citation_path": f"{SNAP}/b/{leaf}", "body": "A text.", "heading": heading}
        for leaf, heading in (("1", "First"), ("2", "Second"), (f"1{ending}", "First"))
    ]
    _write_rows(tmp_path, scope, rows)
    release = bind_test_corpus_release(tmp_path, "edition-test", [scope])
    beside = non_computational.corpus_sibling_headings(EXEMPT + ending, release)
    assert beside == (("Second",) if ending == ENDING else ("First", "Second"))


@pytest.mark.parametrize("ending", ["", ENDING])
def test_a_heading_that_prints_the_number_of_its_paragraph(ending):
    row = SimpleNamespace(citation_path=EXEMPT + ending, metadata={})
    assert start_date_evidence._names_a_position("Paragraph 1", row)
    assert not start_date_evidence._names_a_position("Exempt persons", row)


CHILD_FILE = """format: rulespec/v1
rules:
  - name: treatment_exception_applies
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: exception
    versions:
      - effective_from: '2026-01-01'
        formula: person_takes_part_in_a_treatment_program
"""
PARENT_FILE = """format: rulespec/v1
module:
  summary: |-
    Each person must register for work.
    Such persons shall not include any of the following:
rules:
  - name: must_register
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: not person_takes_part_in_a_treatment_program
"""


@pytest.mark.parametrize(
    ("ending", "found"), [("", True), (ENDING, True), ("--edition-2026", False)]
)
def test_the_rule_files_below_a_unit_stand_below_its_place(tmp_path, ending, found):
    root = tmp_path / "rulespec-us" / "us"
    below = root / "regulations/7-cfr/900/7/b/1/vi.yaml"
    below.parent.mkdir(parents=True)
    below.write_text(CHILD_FILE)
    # A checkout of its own, also when the temporary folder stands in another one.
    subprocess.run(["git", "init", "--quiet", str(root.parent)], check=True)
    unit = root / f"regulations/7-cfr/900/7/b/1{ending}.yaml"
    unit.write_text(PARENT_FILE)
    below = below.resolve()
    context = evals._select_child_fragment_context_files(RULE + ending, root.resolve())
    assert context == ([below] if found else [])
    waivers = validation_waiver_scope._ReadSets(root.parent, ())
    assert waivers.child_modules(unit.resolve()) == context
    for check in (
        vp.find_child_fragment_reencoding_issues,
        vp.find_missing_child_exception_import_issues,
    ):
        issues = check(PARENT_FILE, rules_file=unit, policy_repo_path=root)
        assert len(issues) == found
        assert all("regulations/7-cfr/900/7/b/1/vi" in issue for issue in issues)


@pytest.mark.parametrize(
    ("unit", "taken_out"),
    [
        (f"{ACT}/o", []),
        (f"{ACT}/o{ENDING}", []),
        (f"{ACT}/o--edition-2026", ["statutes/7/9915/o"]),
        (f"us-zz/statute/7/9915/o{ENDING}", ["statutes/7/9915/o"]),
    ],
)
def test_the_summary_of_a_draft_keeps_the_words_of_its_own_paragraph(unit, taken_out):
    content = json.dumps(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "(o) Under subsection (o) of this section, a person waits."
                "\n\n(p) Under subsection (p) of this section, a month counts.",
                "source_verification": {"corpus_citation_path": unit},
            },
        }
    )
    draft = Path("/out/runner/statutes/7/9915", f"{unit.rpartition('/')[2]}.yaml")
    _text, repairs = vp.repair_copied_cross_reference_summary(content, rules_file=draft)
    assert repairs == [*taken_out, "statutes/7/9915/p"]


@pytest.mark.parametrize("ending", ["", ENDING, "--edition-2026"])
def test_the_nearest_files_of_a_section_stand_below_its_place(tmp_path, ending):
    root = (tmp_path / "rulespec-us" / "us").resolve()
    files = [f"9915{ending}.yaml", "9915/a.yaml", f"9915/o/2{ending}.yaml", "9916.yaml"]
    for name in files:
        path = root / "statutes/7" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(CHILD_FILE)

    def nearest(address):
        found = evals.select_context_files(address + ending, root)
        return [path.relative_to(root / "statutes/7").as_posix() for path in found]

    section = ["9915/a.yaml", f"9915/o/2{ending}.yaml"]
    if ending == "--edition-2026":
        assert nearest(ACT) == ["9916.yaml", *section]
    else:
        assert nearest(ACT) == section
    assert nearest(LAW) == ["9915/a.yaml"]


@pytest.mark.parametrize("jurisdiction,found", [("us", True), ("us-zz", False)])
def test_a_state_with_the_same_title_keeps_its_whole_address(
    tmp_path, jurisdiction, found
):
    root = (tmp_path / "rulespec-us" / jurisdiction).resolve()
    below = root / "statutes/7/9915/o/2.yaml"
    below.parent.mkdir(parents=True)
    below.write_text(CHILD_FILE)
    unit = f"{jurisdiction}/statute/7/9915/o{ENDING}"
    context = evals._select_child_fragment_context_files(unit, root)
    assert context == ([below] if found else [])


@pytest.mark.parametrize(
    ("ending", "found"), [("", True), (ENDING, True), ("--edition-2026", False)]
)
def test_the_prompt_names_the_outputs_of_the_files_below_the_place(
    tmp_path, ending, found
):
    below = tmp_path / "vi.yaml"
    below.write_text(CHILD_FILE)
    unit = "us:regulations/7-cfr/900/7/b/1"
    files = [
        evals.EvalContextFile(
            source_path=str(below),
            workspace_path="context/vi.yaml",
            import_path=f"{unit}/vi",
            kind="implementation_precedent",
        )
    ]
    prefix = {"target_ref_prefix": unit + ending}
    for words in (
        evals._format_parent_child_terminal_output_guidance(files, **prefix),
        evals._format_child_exception_import_guidance(
            "This shall not include any of the following:", files, **prefix
        ),
        evals._format_partial_extent_child_schema_limit_guidance(
            "This applies to the extent of the exemption.", files, **prefix
        ),
    ):
        assert (f"{unit}/vi#treatment_exception_applies" in words) is found
