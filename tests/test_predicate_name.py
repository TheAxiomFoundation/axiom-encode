"""A fact's name that says more than the words of its condition (#2968)."""

import pytest

from axiom_encode.harness.predicate_name import plain_name
from tests.pair_cases import pair_finding

STATEMENT = "Accept the client's written statement unless questionable."
NAME = "client_statement_questionable"


def _finding(law, name, output):
    """The pair finding of a rule that reads ``name`` beside another fact."""

    formula = f"not {name}" if " unless " in law else name
    cases = [
        (
            "2021",
            {"applied": True, name: value},
            {output: value == formula.startswith(name)},
        )
        for value in (False, True)
    ]
    return pair_finding(law, {output: f"applied and {formula}"}, cases)


def _plain(law, name=NAME, cue=None):
    """``name`` in the plain form for the last condition of ``law``."""

    cue = cue or next(word for word in ("unless ", "when ", "if ") if word in law)
    start = law.index(cue)
    return plain_name(name, law[start:], law, start)


def _read(law, name=NAME, **changes):
    return _plain(law, name, **changes) == "questionable"


@pytest.mark.parametrize(
    ("law", "name", "output"),
    [
        (STATEMENT, NAME, "statement_accepted"),
        (
            "Client statements are considered acceptable proof unless questionable.",
            "client_statement_is_questionable",
            "statement_accepted",
        ),
        (
            "Accept the statement declaring that their resources are below the limit, "
            "unless questionable, when their income is low.",
            "resource_statement_questionable",
            "statement_accepted",
        ),
        (
            "Aid may be restored if household circumstances change.",
            "household_circumstances_have_changed",
            "aid_restored",
        ),
    ],
)
def test_the_present_rules_read_the_plain_name(law, name, output, monkeypatch):
    assert _finding(law, name, output) is None
    monkeypatch.setattr(
        "axiom_encode.harness.predicate_name.plain_name", lambda name, *_: name
    )
    assert _finding(law, name, output) is not None


@pytest.mark.parametrize(
    ("law", "name", "output"),
    [
        # Another subject than the statement.
        (STATEMENT, "client_written_income_questionable", "statement_accepted"),
        (
            "The client's statement is accepted for food loss unless questionable.",
            "client_food_loss_questionable",
            "food_loss_accepted",
        ),
        # The condition names its own subject.
        (
            "The stepparent of a child may receive aid if rent is late.",
            "child_parent_rent_is_late",
            "stepparent_may_receive_aid",
        ),
    ],
)
def test_a_name_with_another_subject_is_refused(law, name, output):
    assert _finding(law, name, output) is not None


@pytest.mark.parametrize(
    ("name", "plain"),
    [
        ("circumstances_have_changed", "circumstances_changed"),
        ("circumstances_have_been_changed", "circumstances_changed"),
        ("rules_were_met", "rules_met"),
        ("rule_been_met", "rule_met"),
        ("have_changed", "have_changed"),
        ("clients_have_income", "clients_have_income"),
        ("clients_have_needed_aid", "clients_needed_aid"),
        ("clients_have_reduction", "clients_have_reduction"),
        ("where_they_were", "where_they_were"),
    ],
)
def test_a_helping_verb_leaves_the_name(name, plain):
    assert plain_name(name, "if so many of them do", "", None) == plain
    assert plain_name(name, "if so", "", None) == plain


@pytest.mark.parametrize(
    "name",
    [
        "statement_questionable",
        "written_statement_is_questionable",
        "client_written_statement_questionable",
        "client_statements_are_questionable",
    ],
)
def test_the_name_holds_the_subject_and_the_condition(name):
    assert _read(STATEMENT, name)


@pytest.mark.parametrize(
    "name",
    [
        "questionable",
        "questionable_statement",
        "client_questionable",
        "statement_client_questionable",
        "landlord_statement_questionable",
        "client_statement_income_questionable",
        "client_statement_of_income_questionable",
        "client_statement_not_questionable",
        "client_statement_questioned",
        "clientss_statement_questionable",
    ],
)
def test_another_name_stays_as_it_is(name):
    assert _plain(STATEMENT, name) == name


@pytest.mark.parametrize(
    "condition",
    [
        "unless questionable",
        "unless questionable;",
        "unless questionable, when the income is low.",
        "unless questionable, if the income is low.",
        "when questionable.",
        "if questionable.",
        "Unless\nquestionable.",
    ],
)
def test_the_condition_is_one_word(condition):
    law = f"Accept the client's statement {condition}"
    assert _read(law, cue=condition)


@pytest.mark.parametrize(
    "condition",
    [
        "unless it is questionable.",
        "unless questionable or late.",
        "unless questionable, and the income is low.",
        "unless questionable: late.",
        "where questionable.",
        "unless late.",
    ],
)
def test_a_longer_condition_is_not_read(condition):
    law = f"Accept the client's statement {condition}"
    assert not _read(law, cue=condition)


@pytest.mark.parametrize(
    "clause",
    [
        "Accept client's statement",
        "Accept a client's statement,",
        "Accept an old client's statement",
        "Accept any client\u2019s statement",
        "accept each client's statement",
        "Accept every client's statement",
        "Accept all clients' statements",
        "Accept client's two three four five statement",
        "Accept client\u2019s statement",
        "Accept the client's statement\nof the\nrent,",
        "Accept the client's statement as proof",
        "The client's statement is accepted",
        "A client's statement is considered acceptable",
        "The client statements are accepted as proof,",
        "Client statements are accepted proof",
        "It is so. Accept the client's statement",
        "It is so; accept the client's statement",
        "Is it so? Accept the client's statement",
        "It is so! Accept the client's statement",
        "Do so: accept the client's statement",
        "Proof\n\nAccept the client's statement",
        *(
            f"Accept the client's statement {word} the rent,"
            for word in ("that of", "of", "on", "about", "for", "from", "by", "in")
        ),
        *(
            f"Accept the client's statement {word} the rent,"
            for word in ("as proof of", "to", "with", "showing")
        ),
    ],
)
def test_the_subject_stands_in_a_closed_form(clause):
    assert _read(f"{clause} unless questionable.")


@pytest.mark.parametrize(
    "clause",
    [
        "Accept client's two three four five six statement",
        "Accept the client's statement of the rent",
        "Accept the client's statement next to the rent,",
        "Accept the client's statement of rent. 5,",
        "Accept the client's statement as proof of rent",
        "Accept the client's statement of rent; note it,",
        "Accept the client's statement of rent: note it,",
        "Staff accept the client's statement",
        "Reject the client's statement",
        "Do not accept the client's statement",
        "No client statement is accepted",
        "The client's statement is not accepted",
        "The client's statement is late",
        "The client's statement is accepted for the rent",
        "The client's statement is accepted as proof of rent",
        "Accept the client's statement that is not late,",
        *(
            f"Accept the client's statement of rent {word} pay it,"
            for word in ("and", "or", "but", "if", "when", "unless", "except")
        ),
        "Proof\nAccept the client's statement",
    ],
)
def test_another_clause_gives_no_subject(clause):
    assert not _read(f"{clause} unless questionable.", cue="unless questionable")


@pytest.mark.parametrize(
    "states",
    [
        "declaring that their",
        "stating that the",
        "that his",
        "of",
        "on her",
        "about a",
        "of an",
    ],
)
def test_a_further_word_can_be_what_the_subject_states(states):
    law = f"Accept the statement {states} income of a sponsor is low, unless questionable."
    assert _read(law, "income_statement_questionable")
    assert not _read(law, "sponsor_statement_questionable")
    # What it states isn't the subject.
    assert not _read(law, "statement_income_questionable")


def test_the_owner_of_what_is_stated_is_no_further_word():
    law = "Accept the statement of the {} income, unless questionable."
    assert _read(law.format("new"), "new_statement_questionable")
    for owner in ("sponsor's", "sponsor\u2019s", "sponsors'"):
        assert not _read(law.format(owner), "sponsor_statement_questionable")
    law = "Accept the statement in the income table, unless questionable."
    assert not _read(law, "income_statement_questionable")


def test_the_clause_holds_the_cue_once():
    law = f"{STATEMENT} {STATEMENT}"
    for start in (law.index("unless"), law.rindex("unless")):
        assert plain_name(NAME, "unless questionable.", law, start) == "questionable"
    for start in (None, -1, len(law)):
        assert plain_name(NAME, "unless questionable.", law, start) == NAME
    twice = "Accept the client's statement unless questionable, if questionable, unless questionable."
    assert not _read(twice, cue="unless questionable.")
    assert plain_name(NAME, "unless questionable.", STATEMENT, 0) == "questionable"
    law = f"Do so. {STATEMENT}"
    assert plain_name(NAME, "unless questionable.", law, 0) == NAME
    start = law.index("Accept")
    assert plain_name(NAME, "unless questionable.", law, start) == "questionable"
