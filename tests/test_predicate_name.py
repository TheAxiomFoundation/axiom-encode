"""A fact named after the condition with its subject (#2968)."""

from types import SimpleNamespace

import pytest

from axiom_encode.harness import predicate_name as names
from axiom_encode.harness import source_completeness as sc
from tests.pair_cases import pair_finding

SPACE = "The officer can close attendance at the hearing if space is limited."
STATEMENT = "The statement on the resource is accepted as proof unless questionable."


def _finding(
    law,
    name,
    *,
    output="aid_closed_or_allowed",
    formula=None,
    holds=None,
    base="applied",
):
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
        ("The officer can close attendance at the hearing if public space is limited.",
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
    ],
)
def test_only_one_plain_statement_is_read(condition, monkeypatch):
    law = f"The officer can close attendance at the hearing with time {condition}."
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
    law = "The officer can not close attendance at the hearing if space is limited."
    assert _finding(law, name) is not None
    # A fact whose name denies the statement.
    law = "The officer can close attendance at the hearing if no space is limited."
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
        ("limit", "limiting"),
        ("paid", "unpaid"),
        ("space", "claims"),
        ("room", "stated"),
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


def _reads(law, name, *, result="allowed", on=None, **changes):
    """The answer of the route for the one condition of ``law``."""

    cue = min(law.index(f" {word} ") for word in ("if", "when", "unless", "where")
              if f" {word} " in law) + 1  # fmt: skip
    on = " unless " not in law if on is None else on
    witness = {
        "rule_name": result,
        "selector_name": name,
        "active_value": True,
        "blocks": not on,
        "boolean_effect": True,
        "numeric_transition": None,
        **changes,
    }
    return names.states_the_condition(
        SimpleNamespace(**witness),
        SimpleNamespace(start=0),
        condition_text=law[cue:],
        source_text=law,
        rule={"name": result},
    )


TIED = (
    "not no nor none never neither cannot without lack lacks lacking fails refuses and "
    "or but that which who whom whose where when if unless except as than before after "
    "until since while during within from with under over because due other otherwise "
    "another any some only both either same so there more less fewer least most later "
    "earlier first last next previously prior former may can could would should must "
    "shall will might does do did"
).split()
SHIFTS = (
    "request requested ask asks report reported claim claims claiming alleged state "
    "states stated stating says said declare declares declared notified informed notice "
    "apply applies applied verified determined decided decision finds finding found "
    "expected appears seems required needed becomes became partly partially almost part "
    "exceeds unpaid incomplete incorrect"
).split()


@pytest.mark.parametrize("word", TIED)
def test_a_word_that_ties_the_condition_is_not_read(word):
    law = "Attendance at the hearing is allowed if space {}room is limited."
    name = "hearing_space_{}room_is_limited"
    assert _reads(law.format(""), name.format(""))
    law, name = law.format(f"{word} "), name.format(f"{word}_")
    assert not _reads(law, name, on=True)
    assert not _reads(law, name, on=False)


@pytest.mark.parametrize("word", ["any", "former", "other", "same", *SHIFTS])
def test_a_word_that_makes_another_statement_is_not_read(word):
    law = "The {} attendance at the hearing is allowed if space is limited."
    name = "{}_hearing_space_is_limited"
    assert _reads(law.format("full"), name.format("full"))
    assert not _reads(law.format(word), name.format(word))


@pytest.mark.parametrize(
    "before",
    ["even", "as", "but not", "regardless", "irrespective", "other than", "except"]
    + ["whether", "not", "till", "to", "of", "on", "from", "before", "after", "about"]
    + ["in a week", "in the year", "to a point", "at the moment", "for", "than"]
    + ["in each instance", "in situations"]
    + ["until", "on the date", "for the days", "at the time", "in the month", "by"]
    + ["in the case", "in cases", "in an event", "under the circumstances", "since"],
)
def test_a_cue_that_states_no_condition_is_not_read(before):
    law = "Attendance at the hearing is allowed {} when space is limited."
    assert _reads(law.replace("{} ", ""), "hearing_space_is_limited")
    assert not _reads(law.format(before), "hearing_space_is_limited")


@pytest.mark.parametrize(
    ("act", "result"),
    [
        ("ends", "attendance_ends"),
        ("ceases", "attendance_ceases"),
        ("loses", "attendance_loses"),
        ("stops", "attendance_stopped"),
        ("is terminated", "attendance_terminated"),
        ("is closed", "attendance_closed"),
        ("is discontinued", "attendance_discontinued"),
        ("is suspended", "attendance_suspended"),
        ("is lost", "attendance_lost"),
        ("is reduced", "attendance_reduced"),
        ("is limited", "attendance_limited"),
        ("is restricted", "attendance_restricted"),
        ("is removed", "attendance_removed"),
        ("is withdrawn", "attendance_withdrawn"),
        ("is revoked", "attendance_revoked"),
        ("is cancelled", "attendance_cancelled"),
        ("expires", "attendance_expires"),
        ("is exempt", "attendance_exempt"),
        ("is waived", "attendance_waived"),
        ("is disregarded", "attendance_disregarded"),
        ("is omitted", "attendance_omitted"),
        ("is forfeited", "attendance_forfeited"),
        ("is withheld", "attendance_withheld"),
        ("is refused", "attendance_refused"),
        ("is returned", "attendance_returned"),
    ],
)
def test_a_result_that_a_sentence_takes_away_names_the_act(act, result):
    law = f"Attendance at the hearing {act} if space is scarce."
    assert _reads(law, "hearing_space_is_scarce", result=result)
    assert not _reads(law, "hearing_space_is_scarce", result="attendance_goes_on")


def test_a_time_before_if_is_the_time_of_the_rule():
    law = "Aid is allowed in the period {} household circumstances change."
    name = "household_circumstances_changed"
    assert _reads(law.format("if"), name)
    assert not _reads(law.format("when"), name)


def test_the_pair_is_a_yes_or_no_in_the_direction_of_the_sentence():
    law = "Attendance at the hearing is allowed if space is limited."
    name = "hearing_space_is_limited"
    assert _reads(law, name)
    assert _reads(law.replace(" if ", " when "), name)
    assert _reads(law.replace(" if ", " unless "), name)
    assert not _reads(law.replace(" if ", " unless "), name, on=True)
    assert not _reads(law, name, on=False)
    assert not _reads(law, name, active_value=False)
    assert not _reads(law, name, boolean_effect=False)
    assert not _reads(law, name, numeric_transition=(0.0, 1.0))
    assert not _reads(law, name, result="attendance_denied")
    excluded = law.replace("allowed", "excluded")
    assert not _reads(excluded, name)
    assert not _reads(excluded, name, result="attendance_excluded")
    assert not _reads(law, name, result="attendance_not_allowed")
    assert not _reads(law.replace(" is allowed", " is not allowed"), name)
    assert not _reads(law.replace(" if ", " where "), name)


def test_the_condition_is_short_and_ends_the_sentence():
    law = "Attendance at the hearing is allowed if space{} is limited."
    words = " one two three four five"
    name = "hearing_space{}_is_limited"
    assert _reads(law.format(words), name.format(words.replace(" ", "_")))
    words += " six"
    assert not _reads(law.format(words), name.format(words.replace(" ", "_")))
    name = "hearing_space_is_limited"
    assert not _reads(
        "Attendance at the hearing is allowed if space is limited 9.", name
    )
    assert _reads("A hearing is held if space is limited, if so asked.", name)
    assert not _reads("A hearing is held if space is limited, it is said.", name)


def test_a_name_ends_with_the_end_of_the_condition():
    law = "Attendance at the hearing is allowed if space is limited."
    assert not _reads(law, "space_limited_hearing")
    assert not _reads(law, "space_limited_at_hearing")
    assert not _reads(law, "is_limited")
    assert not _reads(law, "is_at")
