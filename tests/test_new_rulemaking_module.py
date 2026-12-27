"""``encode --new-rulemaking-module``: a new module for one register page.

The law here is made up. The command itself is tested in ``test_cli.py``
(``test_encode_new_rulemaking_module_*``).
"""

from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from axiom_encode import cli
from axiom_encode.harness.start_date_evidence import INSTRUMENT_DATE_FIELDS
from axiom_encode.new_rulemaking_module import (
    EMERGENCY_AND_PROPOSED_SUBTYPE,
    RULEMAKING_STATUS_FIELDS,
    new_rulemaking_module_path,
    proposed_status_fields,
    states_one_first_day,
)
from axiom_encode.prepare_signed_backfill import citation_rulespec_path

NOTICE = "us-zz/rulemaking/dos/register/2030-01-02/abc-1"
PAGE = f"{NOTICE}/document-1"
MODULE = "us-zz/policies/rulemaking/dos/register/2030-01-02/abc-1/document-1"
IN_FORCE = {"effective_start": "2030-01-01"}


def _row(path, **metadata):
    return SimpleNamespace(row=SimpleNamespace(citation_path=path), metadata=metadata)


def _path(
    *, own=IN_FORCE, others=(), present=(), citing=(), page=PAGE, repo="us-zz", **unit
):
    asked = []
    row = _row(PAGE, **own) if own is not None else None
    result = new_rulemaking_module_path(
        SimpleNamespace(
            requested=page,
            amendment_request=unit.get("amendment_request"),
            resolved_source=SimpleNamespace(selected_record=row),
        ),
        rows=[*([row] if row else []), *others],
        policy_repo_name=repo,
        path_exists=lambda path: path.as_posix() in present,
        citing_modules=lambda above: asked.append(above) or citing,
        companion_path=cli._rulespec_test_path,
        manifest_path=cli._applied_encoding_manifest_path,
    )
    return result, asked


def test_the_new_module_stands_at_the_path_that_promotion_derives():
    result, asked = _path(others=[_row(NOTICE, **IN_FORCE)])
    assert Path("us-zz") / result == Path(citation_rulespec_path(PAGE))
    assert result == Path(MODULE).relative_to("us-zz").with_name("document-1.yaml")
    # Modules that cite the notice above the page count too.
    assert asked == [(NOTICE,)]


@pytest.mark.parametrize("field", INSTRUMENT_DATE_FIELDS)
def test_each_first_day_field_of_the_start_date_check_counts(field):
    assert states_one_first_day({field: "2030-01-01"})


@pytest.mark.parametrize(
    "metadata",
    (
        None,
        {},
        {"publication_date": "2030-01-02"},
        {"effective_on": "2030-01-01"},
        # Stated dates, but not of the rule itself.
        {"rule_effective_date": "2030-01-01"},
        {"manual_revision_date": "2030-01-01"},
        {"effective_start": "January 1, 2030"},
        {"effective_start": "2030-02-30"},
        {"effective_start": ["2030-01-01"]},
        {"effective_start": "2030-01-01", "effective_date": "2030-01-05"},
        {"effective_start": "2030-01-01", "effective_date": "on adoption"},
    ),
)
def test_a_page_without_one_readable_first_day_is_refused(metadata):
    assert not states_one_first_day(metadata)
    with pytest.raises(ValueError, match="exactly one first day in force"):
        _path(own=metadata or {})


def test_the_first_day_of_another_row_does_not_count():
    with pytest.raises(ValueError, match="exactly one first day in force"):
        _path(own={}, others=[_row(NOTICE, **IN_FORCE)])


PROPOSED = (
    {"document_subtype": "proposed_rule"},
    {"document_subtype": "register_rule_proposal"},
    {"document_subtype": "register_proposed_regulation"},
    {"document_subtype": "state_register_proposed_emergency_rule_notice"},
    {"rule_status": "proposed"},
    {"type": "Proposed Rule"},
    {"action": "Notice of proposed rulemaking."},
    {"rule_status": EMERGENCY_AND_PROPOSED_SUBTYPE},
)


@pytest.mark.parametrize("status", PROPOSED)
@pytest.mark.parametrize("place", ("own", "above", "below"))
def test_a_document_that_a_row_calls_proposed_is_refused(status, place):
    (field,) = status
    assert proposed_status_fields(status) == (field,)
    path = {"own": PAGE, "above": NOTICE, "below": f"{PAGE}/block-1"}[place]
    own = {**IN_FORCE, **(status if place == "own" else {})}
    others = [] if place == "own" else [_row(path, **IN_FORCE, **status)]
    with pytest.raises(ValueError, match="only proposed") as refused:
        _path(own=own, others=others)
    assert f"the corpus row {path} says in {field}" in str(refused.value)


@pytest.mark.parametrize(
    "status",
    (
        {},
        {"document_subtype": EMERGENCY_AND_PROPOSED_SUBTYPE},
        {"document_subtype": "final_rule"},
        {"rule_status": "temporary"},
        {"type": "Rule", "action": "Interim final rule with comment period."},
        # Sentences are the judge's: no title and no note is read.
        {"title": "Text of the proposed rule", "caveat": "a proposed rule"},
    ),
)
def test_other_status_values_and_sentences_do_not_stop_a_page(status):
    assert proposed_status_fields(status) == ()
    assert _path(own={**IN_FORCE, **status})[0].name == "document-1.yaml"


def test_a_sibling_page_and_another_notice_do_not_decide():
    others = [
        _row(f"{NOTICE}/document-10", document_subtype="proposed_rule"),
        _row(f"{NOTICE}/document-2", document_subtype="proposed_rule"),
        _row(f"{NOTICE}0", document_subtype="proposed_rule"),
    ]
    assert _path(others=others)[1] == [()]


@pytest.mark.parametrize(
    "present",
    (
        f"{MODULE}.yaml",
        f"{MODULE}.test.yaml",
        f".axiom/encoding-manifests/{MODULE}.json",
    ),
)
def test_nothing_may_stand_at_the_path_yet(present):
    with pytest.raises(ValueError, match="exists already") as refused:
        _path(present={present})
    assert present in str(refused.value)
    assert "--replace-rulespec-path" in str(refused.value)


def test_a_citing_module_is_named_with_the_replacement_option():
    citing = ("us-zz/policies/agency/amounts.yaml",)
    with pytest.raises(ValueError, match="is cited already by") as refused:
        _path(citing=citing)
    assert citing[0] in str(refused.value)
    assert "--replace-rulespec-path" in str(refused.value)


def test_the_page_needs_a_row_of_its_own():
    for changes in ({"own": None}, {"page": f"{PAGE}/a"}):
        with pytest.raises(ValueError, match="no row of its own"):
            _path(**changes)


def test_an_amendment_request_and_a_foreign_content_root_are_refused():
    with pytest.raises(ValueError, match="routes it as an amendment"):
        _path(amendment_request="us-zz/regulation/1/2")
    with pytest.raises(ValueError, match="is not in us/"):
        _path(repo="us")


def test_the_status_fields_are_the_ones_the_corpus_writes():
    assert RULEMAKING_STATUS_FIELDS == (
        "document_subtype",
        "rule_status",
        "type",
        "action",
    )


@pytest.mark.parametrize("link", ("policies", "policies/rulemaking"))
def test_a_linked_folder_on_the_way_is_refused(tmp_path, link):
    from axiom_encode.prepare_signed_backfill import (
        _checkout_path_exists_without_indirection as exists,
    )

    root = (tmp_path / "rulespec-zz").resolve()
    folder = root / "us-zz" / link
    folder.parent.mkdir(parents=True)
    module = PurePosixPath(f"{MODULE}.yaml")
    assert exists(root, module, label="new rulemaking module") is False
    (tmp_path / "elsewhere").mkdir()
    folder.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError):
        exists(root, module, label="new rulemaking module")
