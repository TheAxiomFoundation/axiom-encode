"""``encode --new-rulemaking-module``: a new module for one register page.

The law here is made up. The command itself is tested in ``test_cli.py``
(``test_encode_new_rulemaking_module_*``).
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import cli, new_rulemaking_module
from axiom_encode.harness.start_date_evidence import INSTRUMENT_DATE_FIELDS
from axiom_encode.new_rulemaking_module import (
    EMERGENCY_AND_PROPOSED_SUBTYPE,
    RULEMAKING_STATUS_FIELDS,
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
    result = new_rulemaking_module.new_rulemaking_module(
        SimpleNamespace(
            requested=page,
            amendment_request=unit.get("amendment_request"),
            resolved_source=SimpleNamespace(selected_record=row),
        ),
        rows=[*([row] if row else []), *others],
        policy_repo_name=repo,
        path_exists=lambda path: path.as_posix() in present,
        citing_modules=lambda page: asked.append(page) or citing,
        companion_path=cli._rulespec_test_path,
        manifest_path=cli._applied_encoding_manifest_path,
    )
    return result, asked


def test_the_new_module_stands_at_the_path_that_promotion_derives():
    result, asked = _path(others=[_row(NOTICE, **IN_FORCE)])
    assert result.page == PAGE and asked == [PAGE]
    assert result.module == Path(citation_rulespec_path(PAGE))
    assert [path.as_posix() for path in result.files] == [
        f"{MODULE}.yaml",
        f"{MODULE}.test.yaml",
        f".axiom/encoding-manifests/{MODULE}.json",
    ]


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
    {"status": "proposed"},
    {"status": "PROPOSED_RULE"},
    {"document_type": "Proposed Rule"},
    {"document_type": "ProposedRule"},
    {"document_type": ["Notice", "Proposal"]},
    {"type": "PRORULE"},
    {"action": "ANPRM"},
    {"action": "Reproposed rule"},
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
        # Whole words count, not their beginnings.
        {"action": "Final rule implementing Proposition 65."},
        {"action": "Final rule on proposer fees; counterproposals considered."},
        {"status": "in_force", "document_type": "Rule"},
        # Sentences are the judge's: no title and no note is read.
        {"title": "Text of the proposed rule", "caveat": "a proposed rule"},
    ),
)
def test_other_status_values_and_sentences_do_not_stop_a_page(status):
    assert proposed_status_fields(status) == ()
    assert _path(own={**IN_FORCE, **status})[0].module.name == "document-1.yaml"


def test_a_sibling_page_and_another_notice_do_not_decide():
    others = [
        _row(f"{NOTICE}/document-10", document_subtype="proposed_rule"),
        _row(f"{NOTICE}/document-2", document_subtype="proposed_rule"),
        _row(f"{NOTICE}0", document_subtype="proposed_rule"),
    ]
    assert _path(others=others)[0].page == PAGE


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
        "document_type",
        "rule_status",
        "status",
        "type",
        "action",
    )


def test_only_the_two_date_fields_are_read(monkeypatch):
    seen = []
    read = new_rulemaking_module.metadata_start_dates
    monkeypatch.setattr(
        new_rulemaking_module,
        "metadata_start_dates",
        lambda metadata: seen.append(dict(metadata)) or read(metadata),
    )
    row = {**IN_FORCE, "remarks": "The payment is due June 5, 2030.", "title": "A"}
    assert states_one_first_day(row)
    assert seen == [IN_FORCE]


# The search for rule files that cite the page


def _is_rule_file(path):
    roots = ("legislation", "policies", "regulations", "statutes")
    return cli._is_protected_rulespec_yaml_path(path, roots=roots)


def _write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode())
    return path


def _module(citation, key="corpus_citation_path"):
    return f"module:\n  source_verification:\n    {key}: {citation}\nrules: []\n"


def _search(root):
    return new_rulemaking_module.modules_citing(root, PAGE, is_rule_file=_is_rule_file)


@pytest.mark.parametrize(
    "relative",
    [
        "us-zz/policies/agency/amounts.yaml",
        "us-zz/regulations/7-cfr/1.yaml",
        "us-zz/statutes/7/2014.yaml",
        "us-zz/legislation/2030/act.yaml",
        # Another jurisdiction, and a root at the top of the checkout.
        "us/regulations/7-cfr/1.yaml",
        "regulations/7-cfr/1.yaml",
    ],
)
def test_the_search_looks_wherever_a_rule_file_may_lie(tmp_path, relative):
    _write(tmp_path, relative, _module(PAGE))
    assert _search(tmp_path) == (relative,)


@pytest.mark.parametrize(
    "text",
    [
        _module(PAGE),
        _module(f"{PAGE}/part-a"),
        # The notice above the page, whether or not the corpus has a row for it.
        _module(NOTICE),
        _module(f"[us/statute/7/2014, {NOTICE}]", "corpus_citation_paths"),
        _module(f"us-zz:{MODULE.removeprefix('us-zz/')}"),
        _module('"us-zz/\\x72ulemaking/dos/register/2030-01-02/abc-1"'),
        # A key that stands twice, and one that a merge brings in.
        _module(f"{PAGE}\n    corpus_citation_path: us/statute/7/2014"),
        f"x: &x\n  corpus_citation_path: {PAGE}\n"
        "module:\n  source_verification:\n    <<: *x\n",
    ],
)
def test_each_form_of_a_citation_is_found(tmp_path, text):
    _write(tmp_path, "us-zz/regulations/1.yaml", text)
    assert _search(tmp_path) == ("us-zz/regulations/1.yaml",)


@pytest.mark.parametrize(
    ("relative", "text"),
    [
        ("us-zz/policies/a.yaml", _module(f"{PAGE}0")),
        ("us-zz/policies/a.yaml", _module(f"{NOTICE}/document-2")),
        ("us-zz/policies/a.yaml", _module("us/statute/7/2014")),
        ("us-zz/policies/a.yaml", _module("us-zz/guidance/dos/rulemaking-guide")),
        ("us-zz/policies/a.yaml", "module:\n  summary: On rulemaking.\nrules: []\n"),
        ("us-zz/policies/a.yaml", "# rulemaking\nmodule:\nrules: []\n"),
        # No primary rule files.
        ("us-zz/policies/a.test.yaml", _module(PAGE)),
        ("us-zz/programs/a.yaml", _module(PAGE)),
        ("docs/policies-old/a.yaml", _module(PAGE)),
        ("docs/policies/a.yaml", _module(PAGE)),
        (".axiom/policies/a.yaml", _module(PAGE)),
    ],
)
def test_other_files_do_not_count(tmp_path, relative, text):
    _write(tmp_path, relative, text)
    assert _search(tmp_path) == ()


@pytest.mark.parametrize(
    "text",
    [
        _module(PAGE) + "a: [\n",
        _module(PAGE) + "---\nb: 1\n",
        "- rulemaking\n",
        "module: rulemaking\n",
        "module:\n  source_verification: [rulemaking]\n",
        _module("{a: rulemaking}"),
        _module("rulemaking of 2030"),
        _module(PAGE).encode("utf-16"),
        pytest.param(
            _module("us/statute/7/2014").encode() + b"#" * (10 * 1024 * 1024),
            id="over the limit",
        ),
    ],
)
def test_a_file_that_cannot_be_read_for_sure_stops_the_search(tmp_path, text):
    _write(tmp_path, "us-zz/regulations/7-cfr/1.yaml", text)
    with pytest.raises(ValueError, match="1.yaml can't be searched: "):
        _search(tmp_path)


@pytest.mark.parametrize("linked", ["us-zz", "us-zz/regulations"])
def test_a_linked_root_stops_the_search_also_when_it_is_empty(tmp_path, linked):
    (tmp_path / "other/regulations").mkdir(parents=True)
    path = tmp_path / "checkout" / linked
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(ValueError, match="us-zz/regulations can't be searched"):
        _search(tmp_path / "checkout")


@pytest.mark.parametrize("kind", ["file", "folder", "root", "pipe"])
def test_a_link_or_a_special_file_stops_the_search(tmp_path, kind):
    other = _write(tmp_path / "other", "a.yaml", _module("us/statute/7/2014"))
    folder = tmp_path / "checkout/us-zz/regulations"
    folder.parent.mkdir(parents=True)
    if kind == "root":
        folder.symlink_to(other.parent, target_is_directory=True)
    else:
        folder.mkdir()
        if kind == "file":
            (folder / "a.yaml").symlink_to(other)
        elif kind == "folder":
            (folder / "7-cfr").symlink_to(other.parent, target_is_directory=True)
        else:
            os.mkfifo(folder / "a.yaml")
    with pytest.raises(ValueError, match="us-zz/regulations.* can't be searched"):
        _search(tmp_path / "checkout")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
@pytest.mark.parametrize("what", ["file", "folder"])
def test_a_file_without_permission_stops_the_search(tmp_path, what):
    path = _write(tmp_path, "us-zz/regulations/1.yaml", _module("us/statute/7/2014"))
    locked = path if what == "file" else path.parent
    locked.chmod(0)
    try:
        with pytest.raises(ValueError, match="can't be searched"):
            _search(tmp_path)
    finally:
        locked.chmod(0o755)


def test_at_most_ten_citing_modules_are_named():
    citing = tuple(f"us-zz/policies/{number}.yaml" for number in range(12))
    with pytest.raises(ValueError, match="/9.yaml and 2 more; re-encode"):
        _path(citing=citing)


def test_a_failed_search_stops_the_switch():
    def fail(_page):
        raise ValueError("us-zz/a.yaml can't be searched: why")

    new = _path()[0]
    with pytest.raises(ValueError, match="cannot write a module for .*: us-zz/a.yaml"):
        new_rulemaking_module.require_new(
            new, path_exists=lambda _path: False, citing_modules=fail
        )
