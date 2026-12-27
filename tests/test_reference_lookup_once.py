"""A case resolves each input name twice, however many rows name it.

To resolve a name such as ``us:statutes/1/1#input.paid`` the validator finds the
module's file in the checkout and reads the checkout's state. A case with 360
monthly payments names the same few inputs in each row. The answer is kept for one
dataset only, so these tests also change what it depends on between two datasets.

Every module here is invented.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from axiom_encode.harness import validator_pipeline as vp

LOAN = "us:statutes/1/1"
BORROWER = "us:statutes/1/2"
MONTHS = f"{LOAN}#relation.months"
PAID = f"{LOAN}#input.paid"
LOAN_MODULE = """\
format: rulespec/v1
rules:
  - name: months
    kind: data_relation
    data_relation:
      arity: 2
      arguments: [Month, Person]
  - name: month_counts
    kind: derived
    entity: Month
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: paid and on_time
"""
BORROWER_MODULE = """\
format: rulespec/v1
rules:
  - name: works_full_time
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: weekly_hours >= 30
"""


def pipeline(base: Path, **modules: str) -> vp.ValidatorPipeline:
    """A checkout under ``base`` with the two modules, or those given instead."""

    content = base / "rulespec-us" / "us"
    for name, text in ({"1": LOAN_MODULE, "2": BORROWER_MODULE} | modules).items():
        path = content / "statutes" / "1" / f"{name.strip('_')}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return vp.ValidatorPipeline(
        policy_repo_path=content,
        axiom_rules_path=base / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )


def row(number: int, **more: object) -> dict[str, object]:
    return {
        f"{LOAN}#input.paid": number % 2 == 0,
        f"{LOAN}#input.on_time": True,
        f"{BORROWER}#input.weekly_hours": number,
        **more,
    }


def dataset(pipe: vp.ValidatorPipeline, case_input: object = None, **options):
    return pipe._build_rulespec_dataset(
        {MONTHS: [row(1), row(2)]} if case_input is None else case_input,
        period={"start": "2026-07-01", "end": "2026-07-31"},
        query_entity="Person",
        query_entity_id="case",
        require_legal_input_keys=True,
        **options,
    )


def loan_file(pipe: vp.ValidatorPipeline) -> Path:
    return pipe.policy_repo_path / "statutes" / "1" / "1.yaml"


@pytest.fixture
def looked_up(monkeypatch) -> list[str]:
    names: list[str] = []
    resolve = vp._rulespec_absolute_test_reference_issue

    def count(reference, **options):
        names.append(reference)
        return resolve(reference, **options)

    monkeypatch.setattr(vp, "_rulespec_absolute_test_reference_issue", count)
    return names


@pytest.mark.parametrize("place", ["relation", "table"])
def test_a_long_history_looks_each_input_up_twice(tmp_path, looked_up, place):
    rows = [row(number) for number in range(360)]
    pipe = pipeline(tmp_path)

    if place == "relation":
        built = dataset(pipe, {MONTHS: rows})
    else:
        built = dataset(pipe, {}, case_tables={"Month": rows})

    names = [*row(0)]
    assert looked_up == ([MONTHS] if place == "relation" else []) + names * 2
    assert [item["name"] for item in built["inputs"]] == names * 360
    hours = built["inputs"][2::3]
    assert [item["value"]["value"] for item in hours] == [*range(360)]
    assert len({item["entity_id"] for item in hours}) == 360


def test_the_next_case_looks_each_name_up_again(tmp_path, looked_up):
    pipe = pipeline(tmp_path)

    first, second = dataset(pipe), dataset(pipe)

    assert first == second
    assert looked_up == [MONTHS, *row(0), *row(0)] * 2


@pytest.mark.parametrize("place", ["flat", "relation", "table"])
@pytest.mark.parametrize("delete", [False, True], ids=["rewrite", "delete"])
def test_file_changes_between_rows(tmp_path, place, delete):
    pipe = pipeline(tmp_path)
    path = loan_file(pipe)

    class Rows(list):
        def __iter__(self):
            # For a flat input the first value is already in the case mapping.
            if place != "flat":
                yield {PAID: True}
            if delete:
                path.unlink()
            else:
                path.write_text(LOAN_MODULE.replace("paid and", "eligible and"))
            yield {PAID: False}

    with pytest.raises(ValueError) as error:
        if place == "relation":
            dataset(pipe, {MONTHS: Rows()})
        else:
            flat = {PAID: True} if place == "flat" else {}
            dataset(pipe, flat, case_tables={"Month": Rows()})

    expected = (
        "input `us:statutes/1/1#input.paid` points to a RuleSpec file that could "
        "not be resolved: rulespec-us/statutes/1/1.yaml."
        if delete
        else "input `us:statutes/1/1#input.paid` does not resolve to an input slot "
        "in statutes/1/1.yaml."
    )
    assert str(error.value) == expected


def test_a_different_answer_ends_the_case(tmp_path, monkeypatch):
    answers = iter(["paid", "eligible"])
    monkeypatch.setattr(
        vp, "_rulespec_runtime_name_for_test_input_key", lambda *a, **kw: next(answers)
    )
    with pytest.raises(ValueError) as error:
        dataset(pipeline(tmp_path), {PAID: True})
    assert PAID in str(error.value)
    assert "file changed while the case was read" in str(error.value)


def test_flat_relation_and_table_share_one_input(tmp_path, looked_up):
    built = dataset(
        pipeline(tmp_path),
        {PAID: True, MONTHS: [{"id": "r", PAID: False}]},
        case_tables={"Month": [{"id": "t", PAID: True}]},
    )
    assert looked_up == [PAID, MONTHS, PAID]
    interval = {"start": "2026-07-01", "end": "2026-07-31"}
    assert built["inputs"] == [
        {
            "name": PAID,
            "entity": entity,
            "entity_id": identifier,
            "interval": interval,
            "value": {"kind": "bool", "value": value},
        }
        for entity, identifier, value in [
            ("Person", "case", True),
            ("Months", "r", False),
            ("Month", "t", True),
        ]
    ]
    assert built["relations"] == [
        {"name": MONTHS, "tuple": ["r", "case"], "interval": interval}
    ]


def test_two_addresses_with_one_short_name_keep_their_own_answers(tmp_path, looked_up):
    """Both addresses end in ``paid``; only the full address says which file is meant."""
    other = f"{BORROWER}#input.paid"
    with_paid = BORROWER_MODULE.replace(">= 30", ">= 30 and paid")
    months = {MONTHS: [{PAID: True, other: False}, {other: True, PAID: False}]}

    built = dataset(pipeline(tmp_path / "both", _2=with_paid), months)

    assert looked_up == [MONTHS, PAID, other, PAID, other]
    assert [(item["name"], item["value"]["value"]) for item in built["inputs"]] == [
        (PAID, True),
        (other, False),
        (other, True),
        (PAID, False),
    ]
    # Where the second file has no such input, the first file's answer doesn't help.
    with pytest.raises(ValueError) as error:
        dataset(pipeline(tmp_path / "one"), months)
    assert str(error.value) == (
        "input `us:statutes/1/2#input.paid` does not resolve to an input slot "
        "in statutes/1/2.yaml."
    )


UNPAID = f"{LOAN}#input.unpaid"
NO_SLOT = (
    "input `us:statutes/1/1#input.unpaid` does not resolve to an input slot "
    "in statutes/1/1.yaml."
)
FRIENDLY = (
    "input `paid` must use an absolute legal RuleSpec id instead of the friendly name."
)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(UNPAID, "paid", NO_SLOT), ("paid", UNPAID, FRIENDLY)],
)
def test_first_refusal_wins(tmp_path, first, second, expected):
    with pytest.raises(ValueError) as error:
        dataset(pipeline(tmp_path), {first: True, second: False})
    assert str(error.value) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (UNPAID, NO_SLOT),
        (
            f"{LOAN}/nowhere#input.paid",
            "input `us:statutes/1/1/nowhere#input.paid` points to a RuleSpec file "
            "that could not be resolved: rulespec-us/statutes/1/1/nowhere.yaml.",
        ),
        (
            MONTHS,
            "input `us:statutes/1/1#relation.months` resolves to a relation, "
            "which is not allowed here.",
        ),
        ("paid", FRIENDLY),
        (
            f"{LOAN}#",
            "input `us:statutes/1/1#` must be an absolute legal RuleSpec reference.",
        ),
    ],
    ids=["no input", "no file", "a relation", "a friendly name", "no name"],
)
def test_a_refused_name_is_refused_in_the_same_words_in_any_row(
    tmp_path, name, expected
):
    pipe = pipeline(tmp_path)

    with pytest.raises(ValueError) as alone:
        dataset(pipe, {MONTHS: [{name: True}]})
    with pytest.raises(ValueError) as last:
        dataset(pipe, {MONTHS: [*map(row, range(9)), row(9, **{name: True})]})
    with pytest.raises(ValueError) as in_table:
        dataset(pipe, {}, case_tables={"Month": [row(1), {name: True}]})

    assert name in str(alone.value)
    assert str(last.value) == str(alone.value) == str(in_table.value) == expected


# -- what an answer depends on, changed between two datasets ---------------------------


def test_a_name_is_accepted_once_its_file_is_there(tmp_path):
    pipe = pipeline(tmp_path)
    path = pipe.policy_repo_path / "statutes" / "1" / "2.yaml"
    path.unlink()

    with pytest.raises(ValueError, match="could not be resolved"):
        dataset(pipe)
    path.write_text(BORROWER_MODULE)

    assert len(dataset(pipe)["inputs"]) == 6


@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        (LOAN_MODULE.replace("on_time", "in_full"), "does not resolve to an input"),
        (None, "could not be resolved"),
    ],
    ids=["written again", "gone"],
)
def test_a_name_is_refused_once_its_file_has_changed(tmp_path, text, refusal):
    pipe = pipeline(tmp_path)
    before = dataset(pipe)

    if text is None:
        loan_file(pipe).unlink()
    else:
        loan_file(pipe).write_text(text)
    with pytest.raises(ValueError, match=refusal):
        dataset(pipe)
    loan_file(pipe).write_text(LOAN_MODULE)

    assert dataset(pipe) == before


def test_a_link_put_into_the_checkout_is_refused_by_the_next_case(tmp_path):
    pipe = pipeline(tmp_path)
    dataset(pipe)

    (loan_file(pipe).parent / "3.yaml").symlink_to(loan_file(pipe))

    with pytest.raises(vp.UnsafeRulespecContextPath, match="contains a symlink"):
        dataset(pipe)


def test_the_same_name_is_looked_up_in_each_checkout(tmp_path):
    one = pipeline(tmp_path / "one")
    two = pipeline(tmp_path / "two", _1=LOAN_MODULE.replace("on_time", "in_full"))

    assert len(dataset(one)["inputs"]) == 6
    with pytest.raises(ValueError, match="does not resolve to an input"):
        dataset(two)
    assert len(dataset(one)["inputs"]) == 6


def test_a_name_of_another_country_needs_its_root_each_time(tmp_path):
    pipe = pipeline(tmp_path)
    other = tmp_path / "rulespec-uk" / "uk" / "statutes" / "1" / "2.yaml"
    other.parent.mkdir(parents=True)
    other.write_text(BORROWER_MODULE)
    case = {"uk:statutes/1/2#input.weekly_hours": 35}

    with vp._authoritative_rulespec_dependency_scope((tmp_path / "rulespec-uk",)):
        assert len(dataset(pipe, case)["inputs"]) == 1
    with pytest.raises(ValueError, match="could not be resolved"):
        dataset(pipe, case)


def test_a_friendly_name_is_refused_only_where_full_names_are_asked(tmp_path):
    pipe = pipeline(tmp_path)

    built = pipe._build_rulespec_dataset(
        {"months": [{"paid": True}, {"paid": False}]},
        period={"start": "2026-07-01", "end": "2026-07-31"},
        query_entity="Person",
        query_entity_id="case",
    )

    assert [item["name"] for item in built["inputs"]] == ["paid", "paid"]
    with pytest.raises(ValueError, match="must use an absolute legal RuleSpec id"):
        dataset(pipe, {MONTHS: [{"paid": True}]})
