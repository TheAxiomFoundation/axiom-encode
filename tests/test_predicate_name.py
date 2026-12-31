"""A fact named after the condition with its subject (#2968)."""

from types import SimpleNamespace

import pytest

from axiom_encode.harness import predicate_name as names
from tests.pair_cases import pair_finding

SPACE = "The officer can limit attendance at the hearing if space is scarce."
LIMIT = "officer_can_limit_attendance"
STATEMENT = "Accept the statement on the resource as proof unless questionable."
ACCEPTED = "resource_statement_accepted"
LAW = "Attendance at the hearing is allowed if space is limited."
ALLOWED = "attendance_allowed"
NAME = "hearing_space_is_limited"


def _finding(law, name, output, formula=None):
    """The pair finding of a rule that reads ``name`` beside another fact."""

    formula = formula or (f"not {name}" if " unless " in law else name)
    cases = [
        (
            "2021",
            {"applied": True, name: value},
            {output: value != formula.startswith("not ")},
        )
        for value in (False, True)
    ]
    return pair_finding(law, {output: f"applied and {formula}"}, cases)


def _reads(law, name=NAME, result=ALLOWED, *, on=None, **changes):
    """The answer of the route for the one condition of ``law``."""

    cues = [f" {word} " for word in ("if", "when", "unless", "where")]
    cue = min(law.index(word) for word in cues if word in law) + 1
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
        SimpleNamespace(start=cue),
        condition_text=law[cue:],
        source_text=law,
        rule={"name": result},
    )


@pytest.mark.parametrize(
    ("law", "name", "output"),
    [
        (SPACE, "space_at_hearing_is_scarce", LIMIT),
        (SPACE, "hearing_space_scarce", LIMIT),
        (STATEMENT, "resource_statement_is_questionable", ACCEPTED),
        (STATEMENT, "resource_statement_questionable", ACCEPTED),
        (
            "Aid may be restored in the period if household circumstances change.",
            "household_circumstances_have_changed",
            "aid_restored",
        ),
        (
            "Accept the statement on the resource unless questionable, when the income "
            "is low.",
            "resource_statement_is_questionable",
            ACCEPTED,
        ),
    ],
)
def test_a_name_may_say_what_the_condition_is_about(law, name, output, monkeypatch):
    assert _finding(law, name, output) is None
    monkeypatch.setattr(names, "_name_states", lambda *a: False)
    assert _finding(law, name, output) is not None


def test_the_pair_shows_the_direction_of_the_sentence():
    space, statement = "space_at_hearing_is_scarce", "resource_statement_questionable"
    assert _finding(SPACE, space, LIMIT, f"not {space}") is not None
    assert _finding(STATEMENT, statement, ACCEPTED, statement) is not None
    assert _finding(SPACE, space, "officer_cannot_limit_attendance") is not None
    law = SPACE.replace("can limit", "cannot limit")
    assert _finding(law, space, LIMIT) is not None


@pytest.mark.parametrize(
    "name",
    [
        # A subject that the sentence doesn't name.
        "parking_space_is_limited",
        # Another end, another order, or a word of the condition is missing.
        "limited_space_at_hearing",
        "space_limited_hearing",
        "space_limited_at_hearing",
        "attendance_at_hearing_is_limited",
        "is_limited",
        "is_at",
        # Another subject.
        "space_hearing_is_limited",
        "space_attendance_at_hearing_is_limited",
        "attendance_at_space_is_limited",
        "attendance_of_hearing_space_is_limited",
    ],
)
def test_a_name_with_another_subject_is_not_read(name):
    assert _reads(LAW)
    assert _reads(LAW, "space_at_hearing_is_limited")
    assert _reads(LAW, "at_hearing_space_is_limited")
    assert not _reads(LAW, name)


def test_the_words_of_the_name_come_from_one_sentence():
    assert not _reads(f"The parking is free. {LAW}", "parking_space_is_limited")
    assert not _reads(LAW.replace("space", "public space"))


@pytest.mark.parametrize("word", ["all", "each", "every"])
def test_a_word_before_the_subject_can_stand_first(word):
    law = LAW.replace("space is", f"{word} space is")
    assert _reads(law, f"{word}_hearing_space_is_limited")
    assert _reads(law, f"{word}_space_is_limited")
    assert not _reads(law)


def test_a_condition_without_a_subject_needs_it_in_the_result():
    law = "A statement on income of a client is accepted unless questionable."
    accepted = "statement_accepted"
    assert _reads(law, "client_statement_is_questionable", accepted)
    assert not _reads(law, "client_income_is_questionable", accepted)
    assert not _reads(law, "questionable", accepted)
    assert not _reads(law, "is_questionable", accepted)


@pytest.mark.parametrize(
    ("act", "result"),
    [
        ("may restore", "aid_restored"),
        ("can restore", "restore_aid"),
        ("must restore", "must_restore_aid"),
        ("shall restore", "aid_restoration_required"),
        ("will be restored", "aid_restored"),
        ("has the right to restore", "right_to_restore_aid"),
        ("has the authority to restore", "aid_restoration_authority_available"),
        ("has discretion to restore", "discretion_to_restore_aid"),
        ("may be eligible for restoration", "aid_restored"),
        ("is permitted", "aid_permitted"),
        ("is considered acceptable", "aid_accepted"),
        ("are allowed", "aid_allowed"),
        ("may end", "aid_end"),
    ],
)
def test_the_result_names_the_act_of_the_sentence(act, result):
    law = f"The aid of a person {act} {{}} if space is limited."
    assert _reads(law.format("then"), "person_space_is_limited", result)
    for other in ("aid", "aid_available", f"{result}_later", f"{result}_waived"):
        assert not _reads(law.format("then"), "person_space_is_limited", other)
    # A second act, a second result, or no act.
    for more in ("and may be paid", "and paid", "or paid", "but paid"):
        assert not _reads(law.format(more), "person_space_is_limited", result)
    assert not _reads(
        law.format("then").replace(act, "restores"), "person_space_is_limited", result
    )


@pytest.mark.parametrize("word", ["Accept", "Allow", "Permit"])
def test_an_order_opens_the_sentence(word):
    law = f"{word} the aid of a person if space is limited."
    result = f"aid_{word.lower()}ed"
    assert _reads(law, "person_space_is_limited", result)
    law = f"The staff {word.lower()} the aid of a person if space is limited."
    assert not _reads(law, "person_space_is_limited", result)


def test_a_result_word_is_in_the_sentence():
    assert _reads(LAW, result="attendance_may_be_allowed")
    assert _reads(LAW, result="hearing_attendance_allowed")
    assert not _reads(LAW, result="allowed_attendance_cancelled")
    assert not _reads(LAW, result="visitor_attendance_allowed")
    # A short word needs its own form.
    assert not _reads(LAW, result="att_allowed")
    law = LAW.replace("is allowed", "may end")
    assert _reads(law, result="attendance_may_end")
    assert not _reads(law, result="attendance_ending")


@pytest.mark.parametrize(
    "result",
    ["may_restore_aid", "can_restore_aid", "must_restore_aid", "aid_is_restored"]
    + ["restored_aid_permitted", "restored_aid_allowed", "restored_aid_required"]
    + ["restored_aid_available", "discretion_to_restore_aid", "right_to_restore_aid"]
    + ["authority_to_restore_aid"],
)
def test_a_result_word_can_say_that_the_act_is_allowed_or_due(result):
    law = "The staff of a hearing will restore aid if space is limited."
    assert _reads(law, result=result)


def test_another_act_with_the_same_start_is_not_the_act():
    law = "The staff of a hearing may {} aid if space is limited."
    assert _reads(law.format("restrict"), result="aid_restricted")
    assert not _reads(law.format("restrict"), result="aid_restored")


def test_two_acts_close_the_route():
    law = "The aid that staff may restore at a hearing {} if space is limited."
    assert _reads(law.format("then"), result="aid_restored")
    assert not _reads(law.format("is allowed"), result="aid_restored")


def test_a_further_word_needs_its_own_preposition():
    law = LAW.replace("space", "public space")
    assert _reads(law, "public_at_hearing_space_is_limited")
    assert not _reads(law, "public_at_hearing_space_attendance_is_limited")


DENIES = (
    "no not neither none denies denied prohibited rejected barred void invalid "
    "ineligible disqualified unavailable cannot never nor without hardly unable fails "
    "failure instead rather isn't can\u2019t"
).split()


@pytest.mark.parametrize("word", DENIES)
def test_a_word_that_denies_closes_the_route(word):
    assert _reads(f"The full {LAW}")
    assert not _reads(f"The {word} {LAW}")
    law = LAW[:-1] + ", if {} so."
    assert _reads(law.format("just"))
    assert not _reads(law.format(word))
    assert not _reads(LAW, result=f"{word}_{ALLOWED}")


ASKS = (
    "determine determining see sees ask asks check checks verify verifies decide "
    "decides find finds know knows learn learns document documents record records "
    "indicate indicates confirm confirms consider considers establish establishes tell "
    "tells inquire inquires review reviews evaluate evaluates note notes explain "
    "explains specify specifies state states discuss discusses assess assesses inform "
    "informs report reports"
).split()


@pytest.mark.parametrize("word", ASKS)
def test_a_verb_that_can_ask_the_condition_closes_the_route(word):
    law = "Attendance at the hearing is allowed to {} if space is limited."
    assert _reads(law.format("work"))
    assert not _reads(law.format(word))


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
    "exceeds unpaid incomplete incorrect average gross net projected estimated new total "
    "minimum maximum initial final potential possible proposed future half"
).split()


@pytest.mark.parametrize("word", TIED)
def test_a_word_that_ties_the_condition_is_not_read(word):
    law = LAW.replace("space is", "space {}room is")
    name = "hearing_space_{}room_is_limited"
    assert _reads(law.format(""), name.format(""))
    law, name = law.format(f"{word} "), name.format(f"{word}_")
    assert not _reads(law, name, on=True)
    assert not _reads(law, name, on=False)


@pytest.mark.parametrize("word", ["any", "former", "other", "same", *SHIFTS])
def test_a_word_that_makes_another_statement_is_not_read(word):
    law = f"The {{}} {LAW}"
    assert _reads(law.format("full"), f"full_{NAME}")
    assert not _reads(law.format(word), f"{word}_{NAME}")


@pytest.mark.parametrize(
    "condition",
    [
        "if space or time is limited",
        "if space, time is limited",
        "if space in 3 rooms is limited",
        "if space is limited 9",
        "if space is limited, it is said",
        "if space is limited, and time",
        "if space is limited: note it",
    ],
)
def test_only_one_plain_statement_is_read(condition):
    law = f"Attendance at the hearing in time is allowed {condition}."
    assert not _reads(law)
    assert not _reads(law, "hearing_space_time_is_limited")


def test_the_condition_is_short():
    words = " one two three four five"
    law, name = LAW.replace("space", "space{}"), "hearing_space{}_is_limited"
    assert _reads(law.format(words), name.format(words.replace(" ", "_")))
    words += " six"
    assert not _reads(law.format(words), name.format(words.replace(" ", "_")))
    assert _reads(LAW[:-1] + ", if so noted.")
    assert _reads(LAW[:-1] + ", when so noted.")
    assert _reads(LAW[:-1])
    assert _reads(LAW[:-1] + ";")
    assert _reads(LAW.replace("space", "work-space"), "hearing_work_space_is_limited")


@pytest.mark.parametrize(
    "before",
    ["even", "as", "regardless", "irrespective", "except", "whether", "till", "to"]
    + ["of", "on", "from", "before", "after", "about", "for", "than", "until", "by"]
    + ["since", "in a week", "in the year", "to a point", "at the moment"]
    + ["in each instance", "in situations", "on the date", "for the days"]
    + ["at the time", "in the month", "in the period", "in the case", "in cases"]
    + ["in an event", "under the circumstances"],
)
def test_a_cue_that_states_no_condition_is_not_read(before):
    law = LAW.replace(" if ", " {} when ")
    assert _reads(law.format("then"))
    assert not _reads(law.format(before))


def test_a_time_before_if_is_the_time_of_the_rule():
    law = "Aid is allowed in the period {} household circumstances change."
    name = "household_circumstances_changed"
    assert _reads(law.format("if"), name, "aid_allowed")
    assert not _reads(law.format("when"), name, "aid_allowed")


def test_the_pair_is_a_yes_or_no_in_the_direction_of_the_sentence():
    assert _reads(LAW.replace(" if ", " when "))
    assert _reads(LAW.replace(" if ", " unless "))
    assert not _reads(LAW.replace(" if ", " unless "), on=True)
    assert not _reads(LAW.replace(" if ", " where "))
    assert not _reads(LAW, on=False)
    assert not _reads(LAW, active_value=False)
    assert not _reads(LAW, boolean_effect=False)
    assert not _reads(LAW, numeric_transition=(0.0, 1.0))
    # The result stands for an exclusion.
    excluded = LAW.replace("is allowed", "may be excluded")
    assert not _reads(excluded, result="attendance_excluded")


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


@pytest.mark.parametrize(
    "short",
    ["U.S.", "i.e.", "Sec.", "secs.", "No.", "Nos.", "Art.", "Par.", "Para.", "Pt."]
    + ["Ch.", "Reg.", "App.", "Ex.", "Fig.", "Dept.", "St.", "Inc.", "etc.", "vs."]
    + ["approx.", "Mr.", "Mrs.", "Ms.", "Dr.", "Jr.", "Sr.", "Co.", "Corp.", "Stat."]
    + ["Supp.", "Rev.", "Vol.", "p.", "pp."],
)
def test_a_full_stop_inside_a_sentence_closes_the_route(short):
    assert _reads(f"It is here. {LAW}")
    assert not _reads(f"It is not in {short} {LAW}")
    assert not _reads(LAW[:-1] + f", if the {short} is there.")
