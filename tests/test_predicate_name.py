"""A fact's name that says more than the words of its condition (#2968)."""

import pytest

from axiom_encode.harness.predicate_name import plain_name
from tests.pair_cases import pair_finding

STATEMENT = "Accept the client's written statement unless questionable."
NAME = "client_statement_questionable"


def _finding(law, name, output, formula=None):
    """The pair finding of a rule that reads ``name`` beside another fact."""

    formula = formula or (f"not {name}" if " unless " in law else name)
    cases = [
        (
            "2021",
            {"applied": True, name: value},
            {output: value == formula.startswith(name)},
        )
        for value in (False, True)
    ]
    return pair_finding(law, {output: f"applied and {formula}"}, cases)


def _read(law, name=NAME, cue="unless questionable"):
    """Whether the condition of ``law`` reads ``name`` as the questionable statement."""

    start = law.index(cue)
    plain = plain_name(name, law[start:], law, start)
    assert plain in {name, "questionable"}
    return plain == "questionable"


RESTORED = "Aid may be restored if {}."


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
            RESTORED.format("household circumstances change"),
            "household_circumstances_have_changed",
            "aid_restored",
        ),
        (
            RESTORED.format("a penalty is imposed"),
            "penalty_has_been_imposed",
            "aid_restored",
        ),
    ],
)
def test_the_present_rules_read_the_plain_name(law, name, output, monkeypatch):
    assert _finding(law, name, output) is None
    if " unless " in law:
        assert _finding(law, name, output, name) is not None
    monkeypatch.setattr(
        "axiom_encode.harness.predicate_name.plain_name", lambda name, *_: name
    )
    assert _finding(law, name, output) is not None


@pytest.mark.parametrize("owner", ["absent parent", "client with missing income"])
def test_a_negative_word_of_the_owner_does_not_turn_the_pair(owner):
    law = f"Accept the {owner}'s statement unless questionable."
    name = f"{owner.replace(' ', '_')}_statement_questionable"
    for formula in (name, f"not {name}"):
        assert _finding(law, name, "statement_accepted", formula) is not None


@pytest.mark.parametrize(
    ("law", "name"),
    [
        # Another subject than the statement.
        (STATEMENT, "client_written_income_questionable"),
        (
            "The client's statement is accepted for food loss unless questionable.",
            "client_food_loss_questionable",
        ),
        (
            "Accept a statement from the client's employer unless questionable.",
            "client_employer_questionable",
        ),
        # The name says more than the condition.
        (
            RESTORED.format("a penalty is imposed"),
            "fraud_penalty_abroad_has_been_imposed",
        ),
        # The condition names its own subject.
        (
            "The stepparent of a child may receive aid if rent is late.",
            "child_parent_rent_is_late",
        ),
        # The fact turns the one who acts into the one who is acted on.
        (
            "Aid is payable if the client has paid the rent.",
            "client_has_been_paid",
        ),
        (
            RESTORED.format("the parents support the child"),
            "parents_have_been_supported",
        ),
        (
            RESTORED.format("the parents of the child are married"),
            "child_parents_have_married_friend",
        ),
        (
            "Claimants are exempt if the claimants are permanently disabled.",
            "claimants_have_disabled_household_member",
        ),
        (
            "Aid is payable if the rent of the client is paid.",
            "client_has_been_paid",
        ),
        (
            "Aid is payable unless the landlord is notified by the tenant.",
            "tenant_has_been_notified",
        ),
        (
            "Accept a letter confirming the client's statement unless questionable.",
            NAME,
        ),
    ],
)
def test_another_fact_is_refused(law, name):
    assert _finding(law, name, "statement_accepted") is not None


@pytest.mark.parametrize(
    ("condition", "name", "plain"),
    [
        ("if rules change", "rules_have_changed", "rules_changed"),
        ("if rules changed", "rules_have_changed", "rules_changed"),
        ("if clients need aid", "clients_have_needed_aid", "clients_needed_aid"),
        ("if it is shown that any rules change", "shown_rules_have_changed", "+"),
        ("if a an the such his her their rule change", "rule_have_changed", "+"),
        # The name holds every word before the verb, and the word behind it.
        ("if the clients of the state need aid", "clients_have_needed_aid", None),
        ("if state clients need aid", "clients_have_needed_aid", None),
        ("if they need aid", "clients_have_needed_aid", None),
        ("if rents unneeded", "un_rents_have_needed", None),
        ("if the rent basis paid", "rent_bas_were_paid", None),
        ("if need be", "clients_have_needed", None),
        ("if clients need aid", "clients_have_needed_rent", None),
        ("if clients need aids", "clients_have_needed_aid", None),
        ("if parents support a child", "parents_have_support", None),
        ("if parents retire", "parents_have_retired_son", None),
        ("if parents are legally married", "parents_have_married", None),
        ("if parents are legally married", "parents_were_married", None),
        ("if the client's rent is paid", "client_has_been_paid", None),
        ("if the rent of a client is paid", "client_has_been_paid", None),
        ("if rent is paid by the client", "client_has_been_paid", None),
        ("if the rent is paid", "rent_has_been_paid", "rent_has_paid"),
        ("if rents are paid", "rents_have_been_paid", "rents_paid"),
        ("if rents were paid", "rents_were_paid", "rents_paid"),
        *(
            (f"if the rent {be} PAID late", "rent_been_paid_late", "rent_paid_late")
            for be in ("is", "are", "was", "were", "be", "been", "being")
        ),
        # The verb of the condition has another voice, or is another verb.
        ("if they paid rent", "rent_has_been_paid", None),
        ("if they paid rent", "rents_have_been_paid", None),
        ("if they paid rent", "rents_were_paid", None),
        ("if the rent is late paid", "rents_were_paid", None),
        ("if they are married", "they_have_married", None),
        ("if the basis paid", "rents_were_paid", None),
        ("if rules stay", "rules_have_changed", None),
        ("if rules interchange", "rules_have_changed", None),
        ("if rules changes", "rules_have_changed", None),
        ("if rent is prepaid", "rents_were_paid", None),
        ("if of", "rents_have_ed", None),
        ("if rules change", "rules_changed", None),
        ("if rules have", "rules_have", None),
        ("if rules change", "have_changed", None),
    ],
)
def test_a_helping_verb_leaves_the_name(condition, name, plain):
    plain = name.replace("_have_", "_") if plain == "+" else plain or name
    assert plain_name(name, condition, "", None) == plain


@pytest.mark.parametrize(
    "name",
    [
        "written_statement_is_questionable",
        "client_written_statement_questionable",
        "client_statements_are_questionable",
        "clients_statement_questionable",
    ],
)
def test_the_name_holds_the_statement_and_the_condition(name):
    assert _read(STATEMENT, name)


@pytest.mark.parametrize(
    "name",
    [
        "questionable",
        "statement_questionable",
        "questionable_statement",
        "client_questionable",
        "statement_client_questionable",
        "landlord_statement_questionable",
        "client_landlord_statement_questionable",
        "client_statement_income_questionable",
        "client_statement_of_income_questionable",
        "client_statement_not_questionable",
        "client_statement_questionable_late",
        "client_statement_questioned",
        "clientss_statement_questionable",
    ],
)
def test_another_name_stays_as_it_is(name):
    assert plain_name(name, "unless questionable.", STATEMENT, 0) == name


@pytest.mark.parametrize(
    "condition",
    [
        "unless questionable",
        "unless questionable;",
        "unless questionable, when the income is low.",
        "unless questionable, if the income is low.",
        "Unless\nquestionable.",
    ],
)
def test_the_condition_is_one_word(condition):
    assert _read(f"Accept the client's statement {condition}", cue=condition)


@pytest.mark.parametrize(
    "condition",
    [
        "unless it is questionable.",
        "unless questionable or late.",
        "unless questionable, and the income is low.",
        "unless questionable: late.",
        "if questionable.",
        "unless late.",
    ],
)
def test_another_condition_is_not_read(condition):
    assert not _read(f"Accept the client's statement {condition}", cue=condition)


@pytest.mark.parametrize(
    "clause",
    [
        "Accept client's statement",
        "Accept client\u2019s statement,",
        "Accept clients' statements",
        *(
            f"Accept {word} client's statement"
            for word in ("an", "a", "any", "each", "every", "all", "his", "her")
        ),
        "Accept their client statement",
        *(
            f"accept the {word} client's {word} statement"
            for word in ("current", "written", "signed", "own")
        ),
        "Accept current written client own signed statement",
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
        "Accept the client's statement\nof the\nrent,",
        *(
            f"Accept the client's statement {word} the rent,"
            for word in ("declaring", "stating", "that", "of", "on", "about")
        ),
    ],
)
def test_the_statement_stands_in_a_closed_form(clause):
    assert _read(f"{clause} unless questionable.")


@pytest.mark.parametrize(
    "clause",
    [
        "Accept other client's statement",
        "Accept the client's bank statement",
        "Accept evidence contradicting the client's statement",
        "Accept documents before client statements",
        "A letter confirming the client's statement is accepted",
        "Accept the client's employer's statement",
        "Accept the client's letter",
        "Accept the client's statement of the rent",
        "Accept the client's statement next to the rent,",
        "Accept the client's statement in place of a receipt,",
        "Accept the client's statement of rent. 5,",
        "Accept the client's statement as proof of rent",
        "Staff accept the client's statement",
        "Reject the client's statement",
        "Keep the client's statement",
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
        *(
            f"Accept a letter {word} client statement"
            for word in ("from", "by", "of", "on", "about", "for", "in", "at", "to")
        ),
        *(
            f"Accept a letter {word} client statement"
            for word in ("with", "without", "against", "under")
        ),
        "Proof\nAccept the client's statement",
    ],
)
def test_another_clause_gives_no_statement(clause):
    assert not _read(f"{clause} unless questionable.")


@pytest.mark.parametrize(
    "about",
    [
        "declaring that their income",
        "stating that the income",
        "that his income",
        "of income",
        "on her income",
        "about resources",
        "of the assets",
        "of expenses",
    ],
)
def test_a_further_word_can_be_what_the_statement_is_about(about):
    law = f"Accept the statement {about} of a sponsor, unless questionable."
    thing = about.split()[-1].removesuffix("s")
    assert _read(law, f"{thing}_statement_questionable")
    assert not _read(law, "sponsor_statement_questionable")
    # What it is about isn't the statement.
    assert not _read(law, f"statement_{thing}_questionable")


def test_a_person_in_the_statement_is_no_further_word():
    law = "Accept the client's statement that their employer pays, unless questionable."
    assert not _read(law, "employer_statement_questionable")
    law = "Accept the statement of incomes, unless questionable."
    assert _read(law, "income_statement_questionable")
    law = "Accept the statement of incomeless clients, unless questionable."
    assert not _read(law, "income_statement_questionable")


def test_the_clause_holds_the_cue_once():
    cue = "unless questionable"
    law = f"{STATEMENT} {STATEMENT}"
    for start in (law.index(cue), law.rindex(cue)):
        assert plain_name(NAME, f"{cue}.", law, start) == "questionable"
    for start in (None, -1, len(law)):
        assert plain_name(NAME, f"{cue}.", law, start) == NAME
    twice = f"Accept the client's statement {cue}, or income {cue}."
    assert plain_name(NAME, f"{cue}.", twice, 0) == NAME
    assert plain_name(NAME, f"{cue}.", STATEMENT, 0) == "questionable"
    law = f"Do so. {STATEMENT}"
    assert plain_name(NAME, f"{cue}.", law, 0) == NAME
    assert plain_name(NAME, f"{cue}.", law, law.index("Accept")) == "questionable"
