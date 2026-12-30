"""A fact named after the condition with its subject (#2968)."""

import pytest

from axiom_encode.harness import predicate_name as names
from axiom_encode.harness import source_completeness as sc
from tests.pair_cases import pair_finding

SPACE = "The officer can limit attendance at the hearing if space is limited."
STATEMENT = "The statement on the resource is accepted as proof unless questionable."


def _finding(law, name, *, output="allowed", formula=None, holds=None, base="applied"):
    """The pair finding of a rule that reads ``name`` beside another fact."""

    turns_off = " unless " in law
    formula = formula or (f"not {name}" if turns_off else name)
    holds = holds or (lambda value: value != formula.startswith("not "))
    cases = [
        ("2021", {base: True, name: value}, {output: holds(value)})
        for value in (False, True)
    ]
    return pair_finding(law, {output: f"{base} and {formula}"}, cases)


def _is_read(monkeypatch, *args, **options):
    """Whether this route takes a pair, also where an older one takes it too."""

    read, original = [], names.states_the_condition
    monkeypatch.setattr(
        sc, "_source_exception_selector_is_relevant", lambda *a, **k: False
    )
    monkeypatch.setattr(
        names,
        "states_the_condition",
        lambda *a, **k: read.append(original(*a, **k)) or read[-1],
    )
    _finding(*args, **options)
    assert read
    return any(read)


@pytest.mark.parametrize(
    ("law", "name"),
    [
        (SPACE, "space_at_hearing_is_limited"),
        (SPACE, "attendance_space_hearing_limited"),
        (STATEMENT, "resource_statement_is_questionable"),
        (STATEMENT, "resource_statement_questionable"),
        ("Aid is restored in the period if household circumstances change.",
         "household_circumstances_have_changed"),
        ("Public service is a way to repay if authorized by a court.",
         "public_service_authorized_by_court"),
        ("The cost of dependent care is proved if questionable.",
         "dependent_care_cost_is_questionable"),
        ("The statement on the resource is accepted unless questionable, when the "
         "income is low.", "resource_statement_is_questionable"),
    ],
)  # fmt: skip
def test_a_name_may_say_what_the_condition_is_about(law, name, monkeypatch):
    assert _finding(law, name) is None
    monkeypatch.setattr(names, "_name_states", lambda *a: False)
    assert _finding(law, name) is not None


@pytest.mark.parametrize(
    ("law", "name"),
    [
        # A subject that the sentence doesn't name, also when another one does.
        (SPACE, "parking_space_near_house_is_limited"),
        (f"The parking is free. {SPACE}", "parking_space_at_hearing_is_limited"),
        # Another end, another order, or a word of the condition is missing.
        (SPACE, "limited_space_at_hearing_officer"),
        (SPACE, "limited_attendance_at_hearing_space"),
        (SPACE, "attendance_at_hearing_is_limited"),
        ("The officer can limit attendance at the hearing if public space is limited.",
         "space_at_hearing_is_limited"),
        # Another statement about the same thing.
        (SPACE, "officer_can_attendance_space_limited"),
        ("The officer notes a request to limit attendance at the hearing if space is "
         "limited.", "request_hearing_attendance_space_limited"),
        ("The officer limits attendance or the hearing if space is limited.",
         "attendance_or_hearing_space_is_limited"),
        ("The officer can limit other attendance at the hearing if space is limited.",
         "other_space_at_hearing_is_limited"),
        # "Reporting" isn't "reported", and a short word has no other form.
        ("The person in the program registers if the change is reported.",
         "program_person_registers_change_reporting"),
        ("The person in the program registers if the aid is cut.",
         "program_person_registers_aids_cut"),
    ],
)  # fmt: skip
def test_another_statement_stays_refused(law, name):
    assert _finding(law, name) is not None


@pytest.mark.parametrize(
    "condition",
    [
        "if space is not limited",
        "if space or time is limited",
        "if space and time is limited",
        "if other space is limited",
        "if space that is public is limited",
        "if space before noon is limited",
        "if space may be limited",
        "if space, time or staff is limited",
        "if space in 3 rooms is limited",
        "if space is limited, and time",
        "if space is limited: note it",
        "if the space of a room in the house of the one is limited",
        "where space is limited",
    ],
)
def test_only_one_plain_statement_is_read(condition, monkeypatch):
    law = f"The officer can limit attendance at the hearing with time {condition}."
    time = "time_" if "time" in condition else ""
    name = f"attendance_hearing_space_{time}is_limited"
    assert not _is_read(monkeypatch, law, name)


def test_the_reader_of_this_route(monkeypatch):
    assert _is_read(monkeypatch, SPACE, "space_at_hearing_is_limited")


def test_the_pair_shows_the_direction_of_the_sentence():
    name, statement = (
        "space_at_hearing_is_limited",
        "resource_statement_is_questionable",
    )
    assert _finding(SPACE, name, formula=f"not {name}") is not None
    assert _finding(STATEMENT, statement, formula=statement) is not None
    # An output that states a bar, and a sentence that denies its effect.
    assert _finding(SPACE, name, output="attendance_barred") is not None
    law = "The officer can not limit attendance at the hearing if space is limited."
    assert _finding(law, name) is not None
    # A fact whose name denies the statement.
    law = "The officer can limit attendance at the hearing if no space is limited."
    assert _finding(law, "hearing_no_space_is_limited") is not None


def test_two_forms_of_a_word():
    for left, right in (
        ("change", "changed"),
        ("changed", "change"),
        ("limit", "limited"),
        ("cost", "costs"),
        ("full", "full"),
    ):
        assert names._same_word(left, right)
    for left, right in (
        ("reported", "reporting"),
        ("aid", "aids"),
        ("change", "changeed"),
        ("cost", "costd"),
        ("limit", "limitation"),
        ("paid", "unpaid"),
    ):
        assert not names._same_word(left, right)


def test_the_sentence_of_a_clause():
    law = "One is here. Two is at 7.5 there; so is\nthree. Four is last."
    sentence = "Two is at 7.5 there; so is three."
    start = law.index("so is")
    assert names._sentence(law, start, "so is three") == sentence
    assert names._sentence(law, start, "Four") == ""
    assert names._sentence(law, None, "so") == ""
    assert names._sentence(law, len(law), "last") == ""
