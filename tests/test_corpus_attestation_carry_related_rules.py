"""Records that point to rules of other modules: ``sets`` and ``delegates``.

The records are the real ones of New York's utility allowances and of the federal
section that leaves them to the States; modules and texts are cut to what they need.
``restates`` has its own file (test_corpus_attestation_carry_restates.py).
"""

import pytest

from axiom_encode import corpus_attestation_carry as carry
from axiom_encode.corpus_attestation_carry import CarryStatus
from tests.test_corpus_attestation_carry import _write_rows
from tests.test_corpus_attestation_carry_restates import _checkout, _decide, _rows

NYCRR = ("us-ny", "regulation", "2026-01-01-18-nycrr")
CFR = ("us", "regulation", "2026-01-01-7-cfr")
MEMOS = ("us", "guidance", "2026-01-01-usda")
CLAUSES = "us-ny/regulation/18-nycrr/387/12/f/3/v"
SECTION = "us/regulation/7/273/9"
MEMO = "us/guidance/usda/fns/snap-fy2026-cola/page-1"
ROWS = {
    NYCRR: {
        CLAUSES: {"heading": "Standard allowances", "body": None},
        f"{CLAUSES}/a": {"heading": None, "body": "(a) heating/cooling: $1,062"},
        f"{CLAUSES}/b": {"heading": None, "body": "(b) utilities: $421"},
    },
    CFR: {
        "us/regulation/7/273": {"heading": "Certification", "body": None},
        SECTION: {
            "heading": "Income and deductions",
            "body": "(iii) a State agency must develop standard utility allowances",
        },
        "us/regulation/7/274/1": {"heading": None, "body": "Issuance"},
    },
    MEMOS: {MEMO: {"heading": None, "body": "Maximum shelter deduction: $744"}},
}

PARENT = "us:regulations/7-cfr/273/9"
STATE = "us-ny:regulations/18-nycrr/387/12/f/3/v"
PARENT_FILE = "us/regulations/7-cfr/273/9.yaml"
MEMO_FILE = "us/policies/usda/snap/fy-2026-cola/deductions.yaml"
A_FILE = "us-ny/regulations/18-nycrr/387/12/f/3/v/a.yaml"
B_FILE = "us-ny/regulations/18-nycrr/387/12/f/3/v/b.yaml"


def _module(unit, rules, *imports):
    lines = "".join(f"  - {item}\n" for item in imports)
    return (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {unit}\n"
        + (f"imports:\n{lines}" if lines else "")
        + f"rules:\n{rules}"
    )


def _rule(name):
    return (
        f"  - name: {name}\n    kind: derived\n    versions:\n"
        "      - effective_from: '2025-10-01'\n        formula: '0'\n"
    )


def _record(name, **fields):
    lines = "".join(f"      {key}: {value}\n" for key, value in fields.items())
    return f"  - name: {name}\n    kind: source_relation\n    source_relation:\n{lines}"


DELEGATES = {
    "type": "delegates",
    "target": f"{PARENT}#snap_utility_allowance_for_shelter_costs",
    "authority": "federal",
}
BASIS = f"{PARENT}#snap_state_standard_utility_allowance_delegation"


def _sets(clause, slot, value):
    return {
        "type": "sets",
        "target": f"{PARENT}#{slot}",
        "authority": "state",
        "value": f"{STATE}/{clause}#{value}",
        "basis": f"\n        delegation: {BASIS}",
    }


SETS = _sets(
    "a",
    "snap_standard_utility_allowance_state_option",
    "snap_standard_utility_allowance",
)
SETS_B = _sets(
    "b", "snap_limited_utility_allowance_state_option", "snap_limited_utility_allowance"
)
SLOTS = (
    _rule("snap_standard_utility_allowance_state_option")
    + _rule("snap_limited_utility_allowance_state_option")
    + _rule("snap_utility_allowance_for_shelter_costs")
)


def _parent(rules=SLOTS, unit=SECTION, **fields):
    record = _record(
        "snap_state_standard_utility_allowance_delegation", **(fields or DELEGATES)
    )
    return _module(
        unit, record + rules, "us:policies/usda/snap/fy-2026-cola/deductions"
    )


def _state(clause="a", *, imports=(PARENT,), **fields):
    value = {
        "a": "snap_standard_utility_allowance",
        "b": "snap_limited_utility_allowance",
    }[clause]
    record = _record("sets_the_allowance", **fields)
    return _module(f"{CLAUSES}/{clause}", record + _rule(value), *imports)


MODULES = {
    PARENT_FILE: _parent(),
    MEMO_FILE: _module(MEMO, _rule("snap_maximum_excess_shelter_deduction")),
    A_FILE: _state(**SETS),
    # As in the real file, the import of clause (a) leads to the federal section.
    B_FILE: _state("b", imports=(f"{STATE}/a",), **SETS_B),
}
SIGNED = {
    "sets": (A_FILE, f"{CLAUSES}/a"),
    "sets, beside an import with a record": (B_FILE, f"{CLAUSES}/b"),
    "delegates": (PARENT_FILE, SECTION),
}
# The same pages without an import: only the record leads to the other text.
ONLY_BY_RECORD = {A_FILE: _state(imports=(), **SETS)}
NOT_VERIFIABLE = CarryStatus.NOT_VERIFIABLE.value
CONTEXT_CHANGED = CarryStatus.CONTEXT_CHANGED.value


def _verdict(root, page="sets", modules=None, **case):
    signed, unit = SIGNED[page]
    modules = {**MODULES, **(modules or {})}
    return _decide(root, modules=modules, rows=ROWS, unit=unit, signed=signed, **case)


def _references(root, page="sets", modules=None):
    for scope, texts in ROWS.items():
        _write_rows(root, scope, _rows(scope, texts))
    signed, unit = SIGNED[page]
    modules = {**MODULES, **(modules or {})}
    repo, holder = _checkout(root, modules, rows=ROWS, unit=unit, signed=signed)
    visited = []
    cited, _dependencies, problems = carry._bound_references(repo, holder, visited)
    files = {path.relative_to(repo.resolve()).as_posix() for path, _ in visited}
    return set(cited), files, problems


# --- what counts as cited ----------------------------------------------------


@pytest.mark.parametrize("page", sorted(SIGNED))
def test_every_text_behind_a_record_counts_as_cited(tmp_path, page):
    cited, files, problems = _references(tmp_path, page)
    own = {
        "sets": {f"{CLAUSES}/a"},
        "sets, beside an import with a record": {f"{CLAUSES}/a", f"{CLAUSES}/b"},
        "delegates": set(),
    }[page]
    assert (cited, problems) == ({SECTION, MEMO, *own}, ())
    assert {PARENT_FILE, MEMO_FILE} <= files


@pytest.mark.parametrize("field", ["target", "value", "basis"])
@pytest.mark.parametrize("on_the_way", [False, True], ids=["own record", "on the way"])
def test_each_address_of_a_record_is_followed(tmp_path, field, on_the_way):
    """One address leads to the memo; the two others stay in the page's own file."""

    own = f"{STATE}/a#snap_standard_utility_allowance"
    memo = "us:policies/usda/snap/fy-2026-cola/deductions"
    fields = {
        "type": "sets",
        "target": own,
        "value": own,
        "basis": f"{{delegation: '{own}'}}",
    }
    other = f"{memo}#snap_maximum_excess_shelter_deduction"
    fields[field] = f"{{delegation: '{other}'}}" if field == "basis" else other
    modules = {
        A_FILE: _state(imports=(), **fields),
        B_FILE: _module(
            f"{CLAUSES}/b", _rule("snap_limited_utility_allowance"), f"{STATE}/a"
        ),
    }
    page = "sets, beside an import with a record" if on_the_way else "sets"
    cited, files, problems = _references(tmp_path, page, modules)
    assert (cited - {f"{CLAUSES}/b"}, problems) == ({f"{CLAUSES}/a", MEMO}, ())
    assert files == {A_FILE, MEMO_FILE}


# --- what a text that changed does -------------------------------------------


@pytest.mark.parametrize("page", sorted(SIGNED))
@pytest.mark.parametrize("moved", [(), (CFR,), (NYCRR,), (MEMOS,), tuple(ROWS)])
def test_a_page_whose_texts_are_the_same_carries(tmp_path, page, moved):
    assert _verdict(tmp_path, page, moved=moved) == "carried"


CHANGES = {
    "another word": (CFR, {"changes": {SECTION: {"body": "(iii) may develop"}}}),
    "another heading": (CFR, {"changes": {SECTION: {"heading": "Income"}}}),
    "another heading above": (
        CFR,
        {"changes": {"us/regulation/7/273": {"heading": "Households"}}},
    ),
    "the text is missing": (CFR, {"changes": {SECTION: None}}),
    "a text more, below": (
        CFR,
        {"added": {CFR: {f"{SECTION}/d": {"heading": None, "body": "(d) more"}}}},
    ),
    "another word behind the import": (
        MEMOS,
        {"changes": {MEMO: {"body": "Maximum shelter deduction: $999"}}},
    ),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
@pytest.mark.parametrize("page", ["sets", "sets, only by the record", *sorted(SIGNED)])
def test_a_change_behind_a_record_refuses(tmp_path, page, change):
    moved, case = CHANGES[change]
    modules = ONLY_BY_RECORD if page == "sets, only by the record" else None
    verdict = _verdict(
        tmp_path, page.partition(", only")[0], modules, moved=(moved,), **case
    )
    if page != "delegates":
        assert verdict == CONTEXT_CHANGED
    else:  # the section is the page's own text there
        assert verdict in {
            CONTEXT_CHANGED,
            CarryStatus.UNIT_CHANGED.value,
            CarryStatus.UNIT_MISSING.value,
        }


@pytest.mark.parametrize("change", [None, *sorted(CHANGES)])
def test_a_delegates_record_that_points_to_another_module(tmp_path, change):
    """On main such a record names a rule of its own module; another is followed."""

    modules = {A_FILE: _state(imports=(), **DELEGATES)}
    moved, case = CHANGES[change] if change else (CFR, {})
    verdict = _verdict(tmp_path, modules=modules, moved=(moved,), **case)
    assert verdict == (CONTEXT_CHANGED if change else "carried")


def test_a_change_far_from_every_text_behind_a_record_carries(tmp_path):
    changes = {"us/regulation/7/274/1": {"body": "Other words"}}
    assert _verdict(tmp_path, moved=(CFR,), changes=changes) == "carried"


# --- what stays refused ------------------------------------------------------

GONE = f"{PARENT}#a_rule_that_is_gone"
NOWHERE = "us:regulations/7-cfr/273/99#limit"
UNTITLED = _parent().replace("corpus_citation_path", "note")
LEADS_NOWHERE = {
    "target, no module": ({**SETS, "target": NOWHERE}, NOWHERE),
    "target, no rule": ({**SETS, "target": GONE}, GONE),
    "value, no module": ({**SETS, "value": NOWHERE}, NOWHERE),
    "value, no rule": ({**SETS, "value": f"{STATE}/a#gone"}, f"{STATE}/a#gone"),
    "basis, no module": ({**SETS, "basis": f"{{delegation: '{NOWHERE}'}}"}, NOWHERE),
    "basis, no rule": ({**SETS, "basis": f"{{delegation: '{GONE}'}}"}, GONE),
    "delegates, no rule": ({**DELEGATES, "target": GONE}, GONE),
}


@pytest.mark.parametrize("on_the_way", [False, True], ids=["own record", "on the way"])
@pytest.mark.parametrize("case", sorted(LEADS_NOWHERE))
def test_an_address_that_leads_nowhere_refuses_and_is_named(tmp_path, case, on_the_way):
    fields, address = LEADS_NOWHERE[case]
    page = "sets, beside an import with a record" if on_the_way else "sets"
    _cited, _files, (problem,) = _references(tmp_path, page, {A_FILE: _state(**fields)})
    assert carry.NOT_VERIFIABLE_PREFIX in problem and repr(address) in problem


def test_an_address_in_a_module_that_cites_nothing_refuses(tmp_path):
    _cited, _files, (problem,) = _references(tmp_path, modules={PARENT_FILE: UNTITLED})
    assert "is no rule of a module that cites a corpus text" in problem


OTHER_FORMS = {
    "sets without a value": {k: v for k, v in SETS.items() if k != "value"},
    "sets without a target": {k: v for k, v in SETS.items() if k != "target"},
    "sets without a basis": {k: v for k, v in SETS.items() if k != "basis"},
    "sets with an empty basis": {**SETS, "basis": "{}"},
    "sets with a basis that is a text": {**SETS, "basis": BASIS},
    "sets with more in the basis": {
        **SETS,
        "basis": f"{{delegation: '{BASIS}', note: x}}",
    },
    "sets with a value that is no address": {**SETS, "value": "1062"},
    "sets with a list as value": {**SETS, "value": f"['{BASIS}']"},
    "sets with another authority": {**SETS, "authority": "county"},
    "sets with an empty authority": {**SETS, "authority": None},
    "sets with an unknown field": {**SETS, "amendment": "{operation: replace}"},
    "delegates with a value": {**DELEGATES, "value": BASIS},
    "delegates with a basis": {**DELEGATES, "basis": f"{{delegation: '{BASIS}'}}"},
    "restates with a basis": {
        **DELEGATES,
        "type": "restates",
        "basis": f"{{delegation: '{BASIS}'}}",
    },
    **{
        f"the type {kind}": {**SETS, "type": kind}
        for kind in ("implements", "amends", "cites", "defines", "Sets", "[sets]")
    },
}


@pytest.mark.parametrize("on_the_way", [False, True], ids=["own record", "on the way"])
@pytest.mark.parametrize("form", sorted(OTHER_FORMS))
def test_every_other_record_refuses(tmp_path, form, on_the_way):
    page = "sets, beside an import with a record" if on_the_way else "sets"
    modules = {A_FILE: _state(**OTHER_FORMS[form])}
    assert _verdict(tmp_path, page, modules) == NOT_VERIFIABLE


@pytest.mark.parametrize("field", ["target", "value", "basis"])
def test_an_address_without_a_jurisdiction_refuses_beside_good_ones(tmp_path, field):
    """A file stands there, in the page's own State, and the others are addresses."""

    own = SETS["value"].partition(":")[2]
    fields = {**SETS, field: f"{{delegation: '{own}'}}" if field == "basis" else own}
    assert _verdict(tmp_path, modules={A_FILE: _state(**fields)}) == NOT_VERIFIABLE


@pytest.mark.parametrize("authority", ["federal", "state"])
@pytest.mark.parametrize("kind", ["restates", "delegates"])
def test_the_authority_names_no_text(tmp_path, kind, authority):
    fields = {**DELEGATES, "type": kind, "authority": authority}
    modules = {A_FILE: _state(imports=(), **fields)}
    cited, files, problems = _references(tmp_path, modules=modules)
    assert (cited, problems) == ({f"{CLAUSES}/a", SECTION, MEMO}, ())
    assert files == {PARENT_FILE, MEMO_FILE}


def test_records_that_point_to_each_other_end(tmp_path):
    back = {**SETS, "target": f"{STATE}/a#snap_standard_utility_allowance"}
    modules = {PARENT_FILE: _parent(**back)}
    assert _verdict(tmp_path, modules=modules) == "carried"


@pytest.mark.parametrize("on_the_way", [False, True], ids=["own list", "on the way"])
@pytest.mark.parametrize(
    "form",
    [
        "imports: [{0}]\n",
        "imports:\n  [{0}]\n",
        "imports: # a note\n  - {0}\n",
        "'imports':\n  - {0}\n",
        "imports:\n  - {{path: {0}}}\n",
        "imports: {0}\n",
        "imports: {{parent: {0}}}\n",
        "imports:\n  the-parent: {0}\n",
        "imports:\n  parent: [{0}]\n",
        "imports:\n  parent: {0}\n  2: us:statutes/7/2015\n",
    ],
)
def test_an_import_that_the_validator_does_not_see_refuses(tmp_path, form, on_the_way):
    page = "sets, beside an import with a record" if on_the_way else "sets"
    plain = f"imports:\n  - {PARENT}\n"
    assert plain in MODULES[A_FILE]
    modules = {A_FILE: MODULES[A_FILE].replace(plain, form.format(PARENT))}
    _cited, _files, (problem,) = _references(tmp_path, page, modules)
    assert carry.NOT_VERIFIABLE_PREFIX in problem
    assert "in a form that the validator does not read" in problem


@pytest.mark.parametrize("on_the_way", [False, True], ids=["own list", "on the way"])
@pytest.mark.parametrize("quote", ["", "'"])
def test_a_mapping_of_names_to_imports_is_read(tmp_path, quote, on_the_way):
    """The validator reads this form, so its texts count as cited."""

    page = "sets, beside an import with a record" if on_the_way else "sets"
    plain = f"imports:\n  - {PARENT}\n"
    form = f"imports:\n  parent: {quote}{PARENT}{quote}\n"
    a, b = "snap_standard_utility_allowance", "snap_limited_utility_allowance"
    modules = {  # without a record: only the import leads to the other texts
        A_FILE: _module(f"{CLAUSES}/a", _rule(a), PARENT).replace(plain, form),
        B_FILE: _module(f"{CLAUSES}/b", _rule(b), f"{STATE}/a"),
    }
    assert form in modules[A_FILE]
    cited, files, problems = _references(tmp_path, page, modules)
    assert (cited - {f"{CLAUSES}/b"}, problems) == ({f"{CLAUSES}/a", SECTION, MEMO}, ())
    assert {PARENT_FILE, MEMO_FILE} <= files
    assert _verdict(tmp_path / "same", page, modules, moved=(CFR,)) == "carried"
    changed = {"moved": (CFR,), "changes": {SECTION: {"body": "(iii) may develop"}}}
    assert _verdict(tmp_path / "other", page, modules, **changed) == CONTEXT_CHANGED


@pytest.mark.parametrize(
    "empty", ["imports:\n", "imports: []\n", "imports: null\n", "imports: {}\n", ""]
)
def test_a_module_without_imports_needs_no_list(tmp_path, empty):
    plain = f"imports:\n  - {PARENT}\n"
    modules = {A_FILE: MODULES[A_FILE].replace(plain, empty)}
    assert _verdict(tmp_path, modules=modules) == "carried"
