"""A module that repeats a rule of another module, in a ``restates`` record.

The page is Montana's real module with its real row. The memo is the row of the
USDA memorandum whose amount the page repeats; its module is cut to that rule.
"""

import hashlib
import json

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import CarryStatus
from axiom_encode.harness.validator_pipeline import find_source_relation_issues
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import _bind, _real_attestation, _write_rows
from tests.test_corpus_attestation_carry_guard import (
    SWITCH,
    TOOLCHAIN,
    WORKFLOW,
    _filesystem_head,
    _git_show,
    _release,
    _toolchain,
)

MONTANA = ("us-mt", "manual", "2026-12-25-snap-fy2027-state-documents")
USDA = ("us", "guidance", "2026-09-24-snap-fy2027-cola")
STATUTES = ("us", "statute", "2026-01-01-statutes")
FOLDER = "dphhs/snap-policy-manual/snap001-table-of-standards-gmi-nmi-thrifty-food-plan--edition-2026-10"  # noqa: E501
CHAPTER = f"us-mt/manual/{FOLDER}"
PAGE = f"{CHAPTER}/page-4"
MEMO = "us/guidance/usda/fns/snap-fy2027-cola"
MEMO_PAGE = f"{MEMO}/page-6"
STATUTE = "us/statute/7/2014"

ROWS = {
    MONTANA: {
        CHAPTER: {
            "body": None,
            "heading": "Montana SNAP Policy Manual 001: Table of Standards",
        },
        PAGE: {
            "body": "Homeless Shelter Deduction- $ 205.66\n\nEffective Date: October 1, 2026",
            "heading": "Page 4",
        },
    },
    USDA: {
        MEMO: {
            "body": None,
            "heading": "SNAP - Fiscal Year 2027 Cost-of-Living Adjustments",
        },
        MEMO_PAGE: {
            "body": "DEDUCTIONS OCTOBER 1, 2026, TO SEPTEMBER 30, 2027 Maximum Homeless "
            "Shelter Deductions Area Maximum Amount 48 States and D.C. $205.66",
            "heading": "Page 6",
        },
    },
    STATUTES: {
        STATUTE: {"body": None, "heading": "Eligible households"},
        f"{STATUTE}/e": {"body": "(e) Deductions from income."},
    },
}

PAGE_FILE = f"us-mt/policies/{FOLDER}/page-4.yaml"
MEMO_FILE = "us/policies/usda/fns/snap-fy2027-cola/page-6.yaml"
STATUTE_FILE = "us/statutes/7/2014/e.yaml"

PAGE_MODULE = """\
format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: us-mt/manual/dphhs/snap-policy-manual/snap001-table-of-standards-gmi-nmi-thrifty-food-plan--edition-2026-10/page-4
    source_sha256: 7dca3f1ec59cf92c81a7cf7ea46b1f46772b11120ac2207c798bb6b35ebe8bda
  summary: |-
    Homeless Shelter Deduction- $ 205.66

    Effective Date: October 1, 2026
rules:
  - name: mt_snap_homeless_shelter_deduction_amount
    kind: parameter
    dtype: Money
    unit: USD
    description: "The homeless shelter deduction for a month, one amount for a household of any size, with its cents. This is only the amount; section 602-4 says who gets it."
    source: Montana SNAP Policy Manual 001, October 2026 edition, page 4
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: amount
            source:
              corpus_citation_path: us-mt/manual/dphhs/snap-policy-manual/snap001-table-of-standards-gmi-nmi-thrifty-food-plan--edition-2026-10/page-4
              excerpt: Homeless Shelter Deduction- $ 205.66
          - path: versions[0].effective_from
            kind: effective_period
            source:
              corpus_citation_path: us-mt/manual/dphhs/snap-policy-manual/snap001-table-of-standards-gmi-nmi-thrifty-food-plan--edition-2026-10/page-4
              excerpt: "Effective Date: October 1, 2026"
          - path: versions[0].effective_to
            kind: effective_period
            source:
              corpus_citation_path: us/guidance/usda/fns/snap-fy2027-cola/page-6
              excerpt: DEDUCTIONS OCTOBER 1, 2026, TO SEPTEMBER 30, 2027
    versions:
      - effective_from: '2026-10-01'
        effective_to: '2027-09-30'
        formula: |-
          205.66
  - name: mt_snap_homeless_shelter_deduction_amount_restates_usda
    kind: source_relation
    source_relation:
      type: restates
      target: us:policies/usda/fns/snap-fy2027-cola/page-6#snap_homeless_shelter_deduction
      value: us-mt:policies/dphhs/snap-policy-manual/snap001-table-of-standards-gmi-nmi-thrifty-food-plan--edition-2026-10/page-4#mt_snap_homeless_shelter_deduction_amount
"""
RECORD = PAGE_MODULE[
    PAGE_MODULE.index("  - name: mt_snap_homeless_shelter_deduction_amount_") :
]
TARGET = "us:policies/usda/fns/snap-fy2027-cola/page-6#snap_homeless_shelter_deduction"
# The page also cites the memo itself, for its last day. Here only the record leads
# to the memo.
ONLY_BY_RECORD = PAGE_MODULE.replace(f"corpus_citation_path: {MEMO_PAGE}", "note: x")

MEMO_MODULE = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/guidance/usda/fns/snap-fy2027-cola/page-6
rules:
- name: snap_homeless_shelter_deduction
  kind: parameter
  dtype: Money
  unit: USD
  source: USDA FY2027 SNAP COLA memo, page 6, Maximum Homeless Shelter Deductions
  versions:
  - effective_from: '2026-10-01'
    effective_to: '2027-09-30'
    formula: "205.66"
"""
STATUTE_MODULE = f"""\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {STATUTE}/e
rules: []
"""
MODULES = {
    PAGE_FILE: PAGE_MODULE,
    MEMO_FILE: MEMO_MODULE,
    STATUTE_FILE: STATUTE_MODULE,
}


def _rows(scope, texts):
    source = "sources/{}/{}/{}/fixture-source.txt".format(*scope)
    return [
        {"source_path": source, "citation_path": path, **fields}
        for path, fields in texts.items()
    ]


def _next(scope):
    return (*scope[:2], f"{scope[2]}-next")


def _checkout(root, modules=None):
    """The signed page and the modules beside it; returns the checkout and holder."""

    repo = root / "rulespec-us"
    files = {**MODULES, **(modules or {})}
    bound = {
        path: _bind(repo, path, text.encode())
        for path, text in files.items()
        if text is not None
    }
    attestation = _real_attestation(root, list(ROWS), PAGE)
    attestation["rulespec_root"] = "rulespec-us/us-mt"
    holder = {"source_attestation": attestation, "applied_files": [bound[PAGE_FILE]]}
    (repo / "page-4.json").write_text(json.dumps(holder), encoding="utf-8")
    return repo, holder


def _open(root, repo, new, changed=(TOOLCHAIN,)):
    """The guard's carry from the release of ROWS to one that holds ``new``."""

    old = bind_test_corpus_release(root, "rel-a", list(ROWS))
    later = _release(root, "rel-b", list(new), "2026-08-01T00:00:00Z")
    base = {WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}
    opened, report = carry.open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=later,
        changed=list(changed),
        git_show=_git_show(base),
    )
    if opened is not None:
        opened.head_blob = _filesystem_head(repo)
    return opened, report


def _decide(root, *, modules=None, moved=(), changes=None, head=None):
    """What the guard decides on the page: ``carried`` or the status of a refusal.

    The sets in ``moved`` get a new name in the new release. ``changes`` gives rows
    other fields there, or takes them out (None).
    """

    for scope, texts in ROWS.items():
        _write_rows(root, scope, _rows(scope, texts))
    repo, holder = _checkout(root, modules)
    new = []
    for scope, texts in ROWS.items():
        if scope not in moved:
            new.append(scope)
            continue
        texts = {
            path: {**fields, **((changes or {}).get(path) or {})}
            for path, fields in texts.items()
            if (changes or {}).get(path, {}) is not None
        }
        new.append(_next(scope))
        _write_rows(root, new[-1], _rows(new[-1], texts))
    opened, report = _open(root, repo, new)
    assert opened is not None, report
    if head is not None:
        opened.head_blob = head(repo)
    with carry.active_guard_carry(opened):
        accepted = carry.guard_carry_accepts(
            holder["source_attestation"], holder, manifest_label="page-4.json"
        )
    assert accepted is (report["carried"] == ["page-4.json"])
    return "carried" if accepted else report["refused"]["page-4.json"]


def _record(**fields):
    """The page's module with another ``source_relation`` in its record."""

    lines = [f"      {key}: {value}\n" for key, value in fields.items()]
    head, _, _ = RECORD.partition("      type: restates\n")
    return PAGE_MODULE.replace(RECORD, head + "".join(lines))


NOT_VERIFIABLE = CarryStatus.NOT_VERIFIABLE.value
CONTEXT_CHANGED = CarryStatus.CONTEXT_CHANGED.value
UNIT_CHANGED = CarryStatus.UNIT_CHANGED.value


# --- what carries ------------------------------------------------------------


@pytest.mark.parametrize(
    "moved", [(), (USDA,), (MONTANA,), (STATUTES,), (USDA, MONTANA)]
)
@pytest.mark.parametrize(
    "page", [PAGE_MODULE, ONLY_BY_RECORD], ids=["as it is", "only by the record"]
)
def test_a_page_that_repeats_an_unchanged_rule_carries(tmp_path, page, moved):
    assert _decide(tmp_path, modules={PAGE_FILE: page}, moved=moved) == "carried"


def test_the_texts_of_the_repeated_rule_count_as_cited(tmp_path):
    assert MEMO_PAGE in PAGE_MODULE and MEMO_PAGE not in ONLY_BY_RECORD
    for scope, texts in ROWS.items():
        _write_rows(tmp_path, scope, _rows(scope, texts))
    memo = MEMO_MODULE + "imports:\n- us:statutes/7/2014/e\n"
    modules = {PAGE_FILE: ONLY_BY_RECORD, MEMO_FILE: memo}
    repo, holder = _checkout(tmp_path, modules)
    visited = []
    cited, dependencies, problems = carry._bound_references(repo, holder, visited)
    assert (dependencies, problems) == ((), ())
    assert set(cited) == {PAGE, MEMO_PAGE, f"{STATUTE}/e"}
    assert dict(visited) == {
        (repo / path).resolve(): hashlib.sha256((repo / path).read_bytes()).hexdigest()
        for path in (MEMO_FILE, STATUTE_FILE)
    }


# --- what a text that changed does -------------------------------------------


@pytest.mark.parametrize(
    "path,change,status",
    [
        (PAGE, {"body": "Homeless Shelter Deduction- $ 210.00"}, UNIT_CHANGED),
        (PAGE, {"heading": "Page 5"}, UNIT_CHANGED),
        (PAGE, None, "unit-missing"),
        (CHAPTER, {"heading": "Another chapter"}, CONTEXT_CHANGED),
        (CHAPTER, None, CONTEXT_CHANGED),
        (MEMO_PAGE, {"body": "48 States and D.C. $210.00"}, CONTEXT_CHANGED),
        (MEMO_PAGE, {"heading": "Page 7"}, CONTEXT_CHANGED),
        (MEMO_PAGE, None, CONTEXT_CHANGED),
        (MEMO, {"heading": "Fiscal Year 2028"}, CONTEXT_CHANGED),
        (MEMO, None, CONTEXT_CHANGED),
    ],
)
@pytest.mark.parametrize(
    "page", [PAGE_MODULE, ONLY_BY_RECORD], ids=["as it is", "only by the record"]
)
def test_a_change_in_either_text_or_above_it_refuses(
    tmp_path, page, path, change, status
):
    moved = MONTANA if path.startswith("us-mt/") else USDA
    changes = {path: change}
    modules = {PAGE_FILE: page}
    assert _decide(tmp_path, modules=modules, moved=(moved,), changes=changes) == status


@pytest.mark.parametrize("words", ["(e) Deductions from income.", "(e) Other words."])
def test_the_texts_behind_the_repeated_module_count_too(tmp_path, words):
    memo = MEMO_MODULE + "imports:\n- us:statutes/7/2014/e\n"
    changes = {f"{STATUTE}/e": {"body": words}}
    verdict = _decide(
        tmp_path, modules={MEMO_FILE: memo}, moved=(STATUTES,), changes=changes
    )
    assert verdict == ("carried" if "income" in words else CONTEXT_CHANGED)


# --- what stays refused ------------------------------------------------------

SECOND = RECORD.replace("restates_usda", "again")
REFERRAL = "  - name: referral\n    kind: source_relation\n    source_relation:\n"
OTHER_FORMS = {
    "cites": _record(type="cites", target=TARGET),
    "cites, without a rule": _record(type="cites", target=TARGET.partition("#")[0]),
    "sets": _record(type="sets", target=TARGET, value=f"us-mt:policies/{FOLDER}#x"),
    "unknown type": _record(type="repeats", target=TARGET),
    "type in capitals": _record(type="Restates", target=TARGET),
    "no type": _record(target=TARGET),
    "no target": _record(type="restates"),
    "a target that is no text": _record(type="restates", target="[1]"),
    "a target without a rule": _record(
        type="restates", target=TARGET.partition("#")[0]
    ),
    "a target without a jurisdiction": _record(
        type="restates", target=TARGET.partition(":")[2]
    ),
    "a corpus path as target": _record(type="restates", target=MEMO_PAGE),
    "a field that no one compares": _record(
        type="restates", target=TARGET, basis="{delegation: x}"
    ),
    "a relation inside the record": _record(
        type="restates", target=TARGET, value="{source_relation: {type: cites}}"
    ),
    "beside a cites record": PAGE_MODULE
    + REFERRAL
    + "      type: cites\n      target: us:policies/usda/fns/snap-fy2027-cola/page-6\n",
    "a rule of another kind": PAGE_MODULE.replace(
        "kind: source_relation", "kind: derived"
    ),
    "in the notes of a rule": PAGE_MODULE.replace(
        "    metadata:\n",
        f"    metadata:\n      source_relation: {{target: '{TARGET}'}}\n",
    ),
    "in the notes of the record": PAGE_MODULE
    + "    metadata: {source_relation: {type: cites}}\n",
    "outside the rules": PAGE_MODULE + "source_relation: {type: restates}\n",
    "as the source of a derived relation": PAGE_MODULE
    + "  - name: members\n    kind: derived_relation\n"
    "    derived_relation: {source_relation: household_members}\n",
}


@pytest.mark.parametrize("form", sorted(OTHER_FORMS))
def test_every_other_relation_stays_unverifiable(tmp_path, form):
    assert OTHER_FORMS[form] != PAGE_MODULE
    assert _decide(tmp_path, modules={PAGE_FILE: OTHER_FORMS[form]}) == NOT_VERIFIABLE


MISSING_RULE = MEMO_MODULE.replace("snap_homeless_shelter_deduction", "another_rule")
RELATION = (
    "- name: r\n  kind: source_relation\n  source_relation:\n    type: restates\n"
)
TARGETS = {
    "is missing": {MEMO_FILE: None},
    "is no strict YAML": {MEMO_FILE: MEMO_MODULE + "format: again\n"},
    "is no module": {MEMO_FILE: "[]\n"},
    "lacks the rule": {MEMO_FILE: MISSING_RULE},
    "cites nothing": {MEMO_FILE: MEMO_MODULE.replace("corpus_citation_path", "note")},
    "cites nothing, but its import does": {
        MEMO_FILE: MEMO_MODULE.replace("corpus_citation_path", "note")
        + "imports:\n- us:statutes/7/2014/e\n"
    },
    "has a relation of its own": {
        MEMO_FILE: MEMO_MODULE + RELATION + "    target: us:statutes/7/2014/e#x\n"
    },
    "imports a module with a relation": {
        MEMO_FILE: MEMO_MODULE + "imports:\n- us:statutes/7/2014/e\n",
        STATUTE_FILE: STATUTE_MODULE.replace("rules: []\n", "rules:\n")
        + RELATION
        + f"    target: {TARGET}\n",
    },
    "imports a module that is missing": {
        MEMO_FILE: MEMO_MODULE + "imports:\n- us:statutes/7/2015\n"
    },
    "is the page itself": {
        PAGE_FILE: _record(
            type="restates",
            target=f"us-mt:policies/{FOLDER}/page-4#mt_snap_homeless_shelter_deduction_amount",
        )
    },
    "is good, but the second one lacks its rule": {
        PAGE_FILE: PAGE_MODULE + SECOND.replace(TARGET, TARGET + "_alaska")
    },
}


@pytest.mark.parametrize("case", sorted(TARGETS))
def test_a_repeated_rule_that_cannot_be_read_is_not_verifiable(tmp_path, case):
    assert _decide(tmp_path, modules=TARGETS[case]) == NOT_VERIFIABLE


def test_a_repeated_module_whose_text_is_in_no_release_refuses(tmp_path):
    memo = MEMO_MODULE.replace("/page-6\n", "/page-9\n")
    assert _decide(tmp_path, modules={MEMO_FILE: memo}) == CONTEXT_CHANGED


def test_two_records_for_two_rules_of_one_module_carry(tmp_path):
    second = MEMO_MODULE[MEMO_MODULE.index("- name:") :]
    names = (
        "snap_homeless_shelter_deduction",
        "snap_homeless_shelter_deduction_alaska",
    )
    modules = {
        PAGE_FILE: PAGE_MODULE + SECOND.replace(TARGET, TARGET + "_alaska"),
        MEMO_FILE: MEMO_MODULE + second.replace(*names),
    }
    assert _decide(tmp_path, modules=modules) == "carried"


def test_a_target_without_a_jurisdiction_is_no_rule_of_the_page_s_own_state(tmp_path):
    """The validator calls such a target invalid, also when a file stands there."""

    target = TARGET.partition(":")[2]
    modules = {
        PAGE_FILE: _record(type="restates", target=target),
        MEMO_FILE.replace("us/", "us-mt/"): MEMO_MODULE,
    }
    assert _decide(tmp_path, modules=modules) == NOT_VERIFIABLE


def test_an_imported_module_with_a_restates_record_stays_unverifiable(tmp_path):
    page = PAGE_MODULE.replace(RECORD, "")
    modules = {
        PAGE_FILE: page + "imports:\n- us:policies/usda/fns/snap-fy2027-cola/page-6\n",
        MEMO_FILE: MEMO_MODULE + RELATION + "    target: us:statutes/7/2014/e#x\n",
    }
    assert _decide(tmp_path, modules=modules) == NOT_VERIFIABLE


# --- the amount that the page repeats ----------------------------------------


def test_the_repeated_module_must_be_the_one_of_the_head_commit(tmp_path):
    def head(repo):
        committed = _filesystem_head(repo)

        def read(path):
            blob = committed(path)
            return blob.replace(b"205.66", b"210.00") if path == MEMO_FILE else blob

        return read

    assert _decide(tmp_path, head=head) == carry.HEAD_TREE_MISMATCH


@pytest.mark.parametrize("path", [MEMO_FILE, STATUTE_FILE])
def test_no_file_carries_when_a_rule_changes_with_the_pin(tmp_path, path):
    """The amount can't change in the same move: a pin move changes no rule."""

    for scope, texts in ROWS.items():
        _write_rows(tmp_path, scope, _rows(scope, texts))
    repo, _holder = _checkout(tmp_path)
    opened, report = _open(tmp_path, repo, ROWS, changed=(TOOLCHAIN, path))
    assert opened is None
    assert report["active"] is False and report["carried"] == []
    assert report["reason"] == "the change touches files other than the corpus pin"


@pytest.mark.parametrize("amount", ["205.66", "210.00"])
def test_the_validator_compares_the_repeated_amount(tmp_path, amount):
    """In every other change the validator holds the two amounts together."""

    memo = MEMO_MODULE.replace("205.66", amount)
    for path, text in ((PAGE_FILE, PAGE_MODULE), (MEMO_FILE, memo)):
        _bind(tmp_path / "rulespec-us", path, text.encode())
    issues = find_source_relation_issues(
        PAGE_MODULE,
        rules_file=tmp_path / "rulespec-us" / PAGE_FILE,
        policy_repo_path=tmp_path / "rulespec-us" / "us-mt",
    )
    assert [("fails amounts" in str(issue)) for issue in issues] == (
        [] if amount == "205.66" else [True]
    )
