"""A module of pointers alone lands only for a page whose amounts it covers (#3182).

The page is made up around a short piece of California's ACIN I-40-26.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode.harness.non_computational import (
    CHECK_ZERO_RULE_POINTERS_ONLY_ADMISSION,
    zero_rule_admission_refusal,
)
from axiom_encode.harness.restated_amounts import quoted_amounts_gap
from axiom_encode.harness.restated_page import restated_page_gap
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    RELATIVE_OUTPUT,
    run_encode_apply,
)
from tests.test_evals import _write_test_corpus_release
from tests.test_non_computational_outcome import MANUAL, _committed_unit
from tests.test_restated_amounts import (
    DEDUCTION,
    PAGE,
    SHELTER,
    TABLE,
    entry,
    module,
    pointer,
    write_rules,
)

__all__ = ["run_encode_apply"]

BOTH = f"{DEDUCTION}\n\n{SHELTER}"
SHELTER_RECORD = pointer("maximum_shelter_deduction", entry(SHELTER))
CITES = {
    "name": "cites_the_memo",
    "kind": "source_relation",
    "source_relation": {"type": "cites", "target": "us:policies/example/memo"},
}
UNQUOTED = {key: value for key, value in TABLE.items() if key != "verification"}


def _row(body, citation=PAGE, **more):
    return {
        "citation_path": citation,
        "body": body,
        "expression_date": "2026-10-01",
        **more,
    }


def _gap(tmp_path, content, *rows, citation=PAGE):
    checkout = write_rules(tmp_path / "rulespec-us")
    release = _write_test_corpus_release(tmp_path, list(rows))
    return restated_page_gap(
        content,
        citation=citation,
        policy_repo_path=checkout / citation.partition("/")[0],
        release=release,
    )


@pytest.mark.parametrize(
    ("body", "records"),
    [
        (DEDUCTION, [TABLE]),
        (BOTH, [TABLE, SHELTER_RECORD]),
        (BOTH, [CITES, SHELTER_RECORD, TABLE]),
    ],
)
def test_a_page_whose_amounts_are_all_compared_has_no_gap(tmp_path, body, records):
    assert _gap(tmp_path, module(*records), _row(body)) is None


@pytest.mark.parametrize(
    ("body", "content", "gap"),
    [
        # Two amounts, of which one is not compared.
        (BOTH, module(TABLE), r"the page also prints $769"),
        (BOTH, module(TABLE, UNQUOTED), "quotes no amount of the page"),
        (BOTH.replace("769", "796"), module(TABLE), "the page also prints $796"),
        # An equal amount at another place.
        (f"{SHELTER}\n\nA fee of $769", module(SHELTER_RECORD), "prints $769"),
        # A number that is no dollar amount.
        (
            f"{SHELTER}\n\nThe county pays 20 percent of the cost.",
            module(SHELTER_RECORD),
            "the page also prints 20 percent",
        ),
        # A page without an amount.
        ("The deduction is the federal one.", module(UNQUOTED), "quotes no amount"),
        ("The deduction is the federal one.", module(CITES), "quotes no amount"),
        # An amount that is not the rule's.
        (
            SHELTER.replace("769", "770"),
            module(
                pointer(
                    "maximum_shelter_deduction", entry(SHELTER.replace("769", "770"))
                )
            ),
            "prints $770 there, and `maximum_shelter_deduction` has 769",
        ),
        (
            SHELTER,
            module(SHELTER_RECORD, deferred_outputs=[{"output": "x"}]),
            "defers a part of the page",
        ),
        (SHELTER, module(SHELTER_RECORD, citation=f"{PAGE}-2"), "does not name"),
    ],
)
def test_the_gap_names_what_a_page_still_prints(tmp_path, body, content, gap):
    found = _gap(tmp_path, content, _row(body))
    assert found is not None and gap in found, found


LETTER = "us-ca/guidance/example/2026-letter"


def test_a_part_of_a_letter_is_not_a_page_and_the_letter_is(tmp_path):
    parts = [
        _row(None, LETTER, kind="document"),
        _row(DEDUCTION, f"{LETTER}/deduction", parent_citation_path=LETTER),
        _row(SHELTER, f"{LETTER}/shelter", parent_citation_path=LETTER),
    ]
    part = module(TABLE, citation=f"{LETTER}/deduction")
    found = _gap(tmp_path / "part", part, *parts, citation=f"{LETTER}/deduction")
    assert found == f"its text is only a part of `{LETTER}`"
    whole = module(TABLE, SHELTER_RECORD, citation=LETTER)
    assert _gap(tmp_path / "whole", whole, *parts, citation=LETTER) is None
    fragment = module(TABLE, citation=LETTER)
    found = _gap(tmp_path / "fragment", fragment, *parts, citation=LETTER)
    assert found == "the page also prints $769"


def test_a_page_of_a_manual_is_whole_beside_the_pages_of_other_documents(tmp_path):
    manual = "us-ca/manual/example"
    page = f"{manual}/3613"
    rows = [
        _row(None, manual, source_path="sources/manual/index.html"),
        _row(DEDUCTION, page, source_path="sources/manual/3613.html"),
    ]
    assert _gap(tmp_path, module(TABLE, citation=page), *rows, citation=page) is None


def test_a_section_of_a_regulation_is_whole_and_its_subdivision_is_not(tmp_path):
    section = "us-ca/regulation/example-code/12"
    rows = [
        _row(None, "us-ca/regulation/example-code"),
        _row(DEDUCTION, section),
        _row(DEDUCTION, "us-ca/regulation/example-code/13/a"),
    ]
    content = module(TABLE, citation=section)
    assert _gap(tmp_path / "s", content, *rows, citation=section) is None
    below = "us-ca/regulation/example-code/13/a"
    content = module(TABLE, citation=below)
    found = _gap(tmp_path / "a", content, *rows, citation=below)
    assert found == "its text is only a part of `us-ca/regulation/example-code/13`"


# -- the landing ---------------------------------------------------------------


def test_the_admission_follows_the_comparison():
    content = module(TABLE)
    read = []

    def gap(answer):
        return lambda rulespec: read.append(rulespec) or answer

    assert zero_rule_admission_refusal(content, page_gap=gap(None)) is None
    refusal = zero_rule_admission_refusal(content, page_gap=gap("it lacks $1"))
    assert refusal.startswith(f"[{CHECK_ZERO_RULE_POINTERS_ONLY_ADMISSION.id}] ")
    assert "cannot be applied, promoted or signed, because it lacks $1. If" in refusal
    assert read == [content, content]
    # A module with no record at all is not compared.
    empty = module()
    assert zero_rule_admission_refusal(empty, page_gap=gap(None)) is not None
    assert read == [content, content]


def test_a_record_check_without_the_page_asks_for_quoted_amounts():
    assert quoted_amounts_gap(module(TABLE, CITES)) is None
    assert "quotes no amount" in quoted_amounts_gap(module(TABLE, UNQUOTED))
    assert "quotes no amount" in quoted_amounts_gap(module(CITES).encode())


COMPARE = "axiom_encode.harness.restated_page.restated_page_gap"


@pytest.mark.parametrize("gap", [None, "the page also prints $769"])
def test_apply_compares_the_bytes_that_it_would_sign(run_encode_apply, gap):
    planned = module(TABLE)

    with patch(COMPARE, return_value=gap) as compare:
        attempt = run_encode_apply(
            BASE_RULESPEC,
            BASE_CASES,
            finding=False,
            validate=lambda _result, **_kwargs: (True, [], {RELATIVE_OUTPUT: planned}),
        )

    [call] = compare.call_args_list
    assert call.args == (planned.encode(),)
    assert call.kwargs["policy_repo_path"].name == "us"
    assert call.kwargs["citation"].startswith("us/statute/")
    if gap is None:
        assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
        attempt.apply.assert_called_once()
    else:
        assert attempt.run.outcome["status"] == "apply_blocked_pointers_only"
        assert f"because {gap}." in attempt.run.outcome["apply_error"]
        attempt.apply.assert_not_called()


def _promote(tmp_path, content):
    relative = Path("us/manual/ssa/poms/si/00502.120/block-5.yaml")
    return cli._validate_reviewed_candidate_unit(
        repo_path=tmp_path,
        citation=MANUAL,
        rulespec_relative=relative,
        companion_relative=relative.with_name("block-5.test.yaml"),
        before={relative: content.encode()},
        local_corpus_release=None,
        axiom_rules_path=tmp_path,
        axiom_compose_path=None,
        dependency_roots=(),
    )


def test_promotion_compares_the_page(tmp_path):
    with patch(COMPARE, return_value="it lacks $1"):
        with pytest.raises(
            ValueError, match=r"pointers-only\] .* because it lacks \$1"
        ):
            _promote(tmp_path, module(TABLE))
    with (
        patch(COMPARE, return_value=None),
        patch.object(cli, "require_pinned_engine_ref", side_effect=LookupError("next")),
        pytest.raises(LookupError, match="next"),
    ):
        _promote(tmp_path, module(TABLE))


def test_a_page_that_cannot_be_read_is_refused(tmp_path):
    with pytest.raises(ValueError, match="its page can't be compared"):
        _promote(tmp_path, module(TABLE, citation=MANUAL))


def test_a_review_record_compares_the_page_and_its_check_the_form(tmp_path):
    repo = _committed_unit(tmp_path, module(TABLE))
    assert cli._review_record_unit_bytes(repo, MANUAL)[2] == module(TABLE).encode()
    release = object()
    with (
        patch.object(
            cli, "load_rulespec_local_corpus_release", return_value=release
        ) as load,
        patch(COMPARE, return_value="it lacks $1") as compare,
        pytest.raises(ValueError, match=r"because it lacks \$1"),
    ):
        cli._review_record_unit_bytes(repo, MANUAL, corpus_path=tmp_path / "corpus")
    load.assert_called_once_with(repo, tmp_path / "corpus")
    assert compare.call_args.kwargs["release"] is release


def test_a_review_record_refuses_records_that_quote_nothing(tmp_path):
    repo = _committed_unit(tmp_path, module(UNQUOTED))
    with pytest.raises(ValueError, match="quotes no amount of the page"):
        cli._review_record_unit_bytes(repo, MANUAL)
