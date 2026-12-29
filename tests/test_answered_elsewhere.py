"""A reviewed entry for one demand that has its answer elsewhere. Made-up law and rules."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from datetime import date

import pytest
import yaml

import tests.pair_cases as pairs
from axiom_encode import checks
from axiom_encode.harness import answered_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from tests.pair_cases import CITATION, pair_finding

FIRST = "(1) A reader who moves may keep a reading card if the town has picked the green shelf."
SECOND = "(2) A reader who stays may keep a reading card if the town has asked for a short story."
LAW = f"{FIRST}\n{SECOND}"
OTHER = "us:statutes/7/9998/b"
PICKED = f"{OTHER}#town_has_picked"
IMPORT = {
    "target": PICKED,
    "output": "town_has_picked",
    "hash": "sha256:" + "0" * 64,
}
KEEPS_1, KEEPS_2, STORY = (
    "keeps_when_moving",
    "keeps_when_staying",
    "town_asked_for_story",
)
RULES = {
    KEEPS_1: [("2020-01-01", "reader_moves and town_has_picked", FIRST)],
    KEEPS_2: [("2020-01-01", f"reader_stays and {STORY}", SECOND)],
}
WHERE = "7 USC 9999(a)(1), 7 USC 9999(a)(2)"


def entry(text=FIRST, law=LAW, demand="pair", output="town_has_picked", **change):
    row = {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "answered_elsewhere",
        "answered_by": {
            "citation_path": "us/statute/7/9998/b",
            "output": output,
            "demand": demand,
        },
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    }
    row["reviewer_must_verify"] = answered_elsewhere.questions(row)
    return row | change


def case(moves, stays, story, keeps_1, keeps_2):
    facts = {"reader_moves": moves, "reader_stays": stays, STORY: story}
    return ("2021", facts, {KEEPS_1: keeps_1, KEEPS_2: keeps_2})


# The pair on the story is there. No case of this file switches the town's choice.
CASES = [
    case(False, True, False, False, False),
    case(False, True, True, False, True),
]


@pytest.fixture
def check(monkeypatch):
    """The finding of the whole check for the pairs, and the notes that its report holds."""

    def run(entries, rules=RULES, cases=CASES, law=LAW, imports=None, **more):
        lines = "\n".join(map(json.dumps, entries))
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        reports, replay = [], pairs.replay_case

        def kept(made):
            reports.append(replay(made))
            return reports[-1]

        used = {KEEPS_1: [IMPORT]} if imports is None else imports
        with monkeypatch.context() as patch:
            patch.setattr(pairs, "replay_case", kept)
            finding = pair_finding(
                law, rules, cases, where=more.pop("where", WHERE), imports=used, **more
            )
        (report,) = reports
        return finding, used_entries(report)

    return run


def used_entries(report):
    """The notes on used entries in the report of the whole check."""
    return [n for n in report["advisory"] if "(`answered_elsewhere`," in str(n)]


def test_an_entry_takes_away_one_demand_and_says_so(check):
    asked, notes = check([])
    assert FIRST in asked and SECOND not in asked and notes == []
    finding, (note,) = check([entry()])
    assert finding is None
    assert (
        FIRST in note and PICKED in note and answered_elsewhere.digest(entry()) in note
    )
    assert checks.partition_by_enforcement([note]) == ([], [note])


def test_the_log_line_names_the_entry_of_a_long_place():
    row = entry() | {"text": FIRST * 20}
    places = object.__new__(answered_elsewhere.Places)
    places._used = {(0, 1): row}
    (note,) = places.notes()
    line = checks.advisory_log_line(note, unit=CITATION)
    assert answered_elsewhere.digest(row) in line


def test_the_other_sentence_keeps_its_demand(check):
    asked, notes = check([entry()], cases=CASES[:1])
    assert SECOND in asked and FIRST not in asked and len(notes) == 1


def as_rows(made):
    """The same cases, each written as a table with one row."""
    cases = [
        case
        | {
            "input": {},
            "tables": {"Person": [case["input"]]},
            "output": {name: [value] for name, value in case["output"].items()},
        }
        for case in yaml.safe_load(made.tests)
    ]
    return dataclasses.replace(made, tests=yaml.safe_dump(cases, sort_keys=False))


@pytest.mark.parametrize("rows", [False, True])
@pytest.mark.parametrize("answered", ["painted", "emptied"])
def test_a_pair_that_fits_the_entry_doesnt_go_to_another_sentence(
    check, monkeypatch, answered, rows
):
    if rows:
        replay = pairs.replay_case
        monkeypatch.setattr(pairs, "replay_case", lambda made: replay(as_rows(made)))
    # One fact fits both sentences, so one pair can't show both of them.
    first, second = (
        f"A reader may keep a reading card if the town library has {done} the green shelf."
        for done in ("painted", "emptied")
    )
    law, fact = f"(1) {first}\n(2) {second}", "town_library_has_changed_green_shelf"
    more = {
        "rules": {
            "keeps_card": [("2020-01-01", fact, law)],
            "town_picks": [("2020-01-01", "town_has_picked", law)],
        },
        "cases": [("2021", {fact: yes}, {"keeps_card": yes}) for yes in (False, True)],
        "law": law,
        "imports": {"town_picks": [IMPORT]},
    }
    asked, _ = check([], **more)
    assert asked and (first in asked) != (second in asked)
    row = entry(f"(1) {first}" if answered == "painted" else f"(2) {second}", law)
    finding, notes = check([row], **more)
    assert notes == [] and (first in finding) != (second in finding)
    # The file meets the entry, so nothing says what would.
    assert PICKED not in finding


def test_the_file_imports_the_output_for_a_rule(check):
    finding, notes = check([entry()], imports={})
    assert FIRST in finding and notes == []
    assert f"import {PICKED} into the proof" in finding
    other = IMPORT | {"target": f"{OTHER}#town_has_asked", "output": "town_has_asked"}
    finding, notes = check([entry()], imports={KEEPS_1: [other]})
    assert FIRST in finding and notes == []
    # Both the module's list and the proof of a rule hold it.
    assert imported()
    assert imported(again=reads(IMPORT, name=KEEPS_2))
    assert not imported(imports=[])
    assert not imported(imports=[f"{PICKED}_2"])
    assert not imported(reads(other))


def reads(*proofs, name=KEEPS_1, formula="reader_moves and town_has_picked"):
    """A rule with these imports in its proof."""
    atoms = [{"path": "versions[0].formula", "import": proof} for proof in proofs]
    proof = {"metadata": {"proof": {"atoms": atoms}}}
    return {"name": name, "versions": [{"formula": formula}]} | proof


def imported(rule=None, imports=(PICKED,), inputs=(), **more):
    """Whether the entry for the first sentence counts for this file."""
    rules = [rule or reads(IMPORT), *more.values()]
    given = [{"name": name} for name in inputs]
    file = {"imports": list(imports), "inputs": given, "rules": rules}
    return counts(entry(), LAW, file, [])


def test_the_proof_and_the_formula_name_the_reviewed_output(check):
    # The proof holds the right target with another output, which the formula reads.
    another = IMPORT | {"output": "studies"}
    rules = RULES | {KEEPS_1: [("2020-01-01", "reader_moves and studies", FIRST)]}
    finding, notes = check([entry()], rules=rules, imports={KEEPS_1: [another]})
    assert FIRST in finding and notes == []
    assert not imported(reads(another, formula="reader_moves and studies"))
    assert not imported(reads(another))
    # Another module's output of the same name, alone or beside the right one.
    other = "us:statutes/7/9997/c#town_has_picked"
    assert not imported(reads(IMPORT | {"target": other}))
    assert not imported(reads(IMPORT, IMPORT | {"target": other}))
    assert not imported(imports=[PICKED, other])
    # Two proofs that don't agree, and one without a digest.
    changed_since = IMPORT | {"hash": "sha256:" + "1" * 64}
    assert not imported(reads(IMPORT, changed_since))
    assert not imported(again=reads(changed_since, name=KEEPS_2))
    assert not imported(reads(IMPORT | {"hash": ""}))
    # A second proof for the same address names what the formula reads beside it.
    for more in (another, IMPORT | {"target": f" {PICKED}", "output": "studies"}):
        both = "town_has_picked and studies"
        assert not imported(reads(IMPORT, more, formula=both))
        assert not imported(again=reads(more, name=KEEPS_2, formula="studies"))
    # The rule with the proof reads the name, and the name means nothing else here.
    assert not imported(reads(IMPORT, formula="reader_moves"))
    for formula in (
        "studies # town_has_picked",
        'status == "town_has_picked"',
        "studies or 'town_has_picked' == status",
        "town_has_picked(studies)",
        "pupils.town_has_picked",
        "town_has_picked.studies",
        "pupils -> town_has_picked",
        '"""town_has_picked""" studies',
    ):
        assert not imported(reads(IMPORT, formula=formula)), formula
    # The rule that reads it has the proof itself.
    unproved = reads(name=KEEPS_2, formula="town_has_picked")
    assert not imported(reads(IMPORT, formula="reader_moves"), again=unproved)
    said = 'town_has_picked and status == "studies"  # as printed'
    assert imported(reads(IMPORT, formula=said))
    for more in ("", "#", "#x#town_has_picked"):
        assert not imported(imports=[PICKED, f"us:statutes/7/9997/c{more}"]), more
    assert not imported(inputs=["town_has_picked"])
    assert not imported(again={"name": "town_has_picked"})


@pytest.mark.parametrize("text", [LAW, FIRST[:-1], FIRST[4:], "picked"])
def test_only_exactly_the_place_of_the_demand_counts(check, text):
    finding, notes = check([entry(text)])
    assert FIRST in finding and notes == []


def test_a_hint_goes_to_the_entrys_own_words_only(check):
    # Only the second sentence is open, and its finding says nothing of the entry.
    pair = [
        ("2021", facts | {"town_has_picked": picked}, results | {KEEPS_1: picked})
        for picked in (False, True)
        for _day, facts, results in [case(True, False, False, False, False)]
    ]
    rules = RULES | {KEEPS_1: [("2020-01-01", "town_has_picked", FIRST)]}
    finding, notes = check([entry()], rules=rules, cases=pair, imports={})
    assert SECOND in finding and FIRST not in finding and notes == []
    assert PICKED not in finding


def test_a_text_with_definitions_gets_nothing():
    file = {"imports": [PICKED], "rules": [reads(IMPORT)]}
    assert answered_elsewhere.shown(entry(), LAW, file, [])
    # One such line stands above several results.
    law = (
        f"(1) Mover means a reader who lives elsewhere now.\n(2) {SECOND[4:]}\n{FIRST}"
    )
    assert answered_elsewhere.shown(entry(law=law), law, file, [])
    law = f"mover means a reader who lives elsewhere now.\nstayer means any other. {FIRST[4:]}"
    assert not answered_elsewhere.shown(entry(FIRST[4:], law), law, file, [])
    last = FIRST[FIRST.index("if the") :]
    law = f"(1) Mover means a reader who keeps the card {last}"
    assert not answered_elsewhere.shown(entry(last, law), law, file, [])


SHARED = (
    "Book fees in excess of 40 percent of the reader's pocket money once the bus ticket"
    " is bought."
)
COUNTED = "Only stamps and copies are book fees."
COSTS = f"Fees. {SHARED} {COUNTED}"
COST_RULES = {
    "fee_share": [("2020-01-01", "0.4", SHARED)],
    "book_fees": [("2020-01-01", "stamps + copies", COUNTED)],
}
SHARE = "40 percent"
WAIVED = "The library waives a fine of more than 30 dollars."


def numbers(
    monkeypatch, entries, told=f"The share that {PICKED} takes.", law=COSTS, fines=()
):
    """The findings that ask for a case at the number, and the used entries' notes."""
    lines = "\n".join(map(json.dumps, entries))
    monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
    reports, replay = [], pairs.replay_case
    build = pairs._rule

    def described(name, *rest):
        rule = build(name, *rest)
        return rule | {"description": told} if name == "fee_share" else rule

    def kept(made):
        reports.append(replay(made))
        return reports[-1]

    with monkeypatch.context() as patch:
        patch.setattr(pairs, "_rule", described)
        patch.setattr(pairs, "replay_case", kept)
        facts, results = {"stamps": 500, "copies": 20}, {"book_fees": 520}
        given = [
            ("2021", facts | {"fine": fine}, results | {"fine_is_waived": fine > 30})
            for fine in fines
        ]
        waived = {"fine_is_waived": [("2020-01-01", "fine > 30", WAIVED)]}
        rules = COST_RULES | (waived if fines else {})
        pair_finding(law, rules, given or [("2021", facts, results)])
    (report,) = reports
    return (
        [issue for issue in report["issues"] if "=0.4" in issue],
        used_entries(report),
    )


def test_a_number_that_another_file_applies_needs_no_case_here(monkeypatch):
    row = entry(SHARE, COSTS, "case_at_number")
    asked, notes = numbers(monkeypatch, [])
    assert len(asked) == 1 and "applies" not in asked[0] and notes == []
    asked, notes = numbers(monkeypatch, [row])
    assert asked == [] and len(notes) == 1
    # Without the address between blanks in a description, the demand stays.
    for told in ("A share.", f"The share that {PICKED}_2 takes."):
        asked, notes = numbers(monkeypatch, [row], told)
        assert f"name {PICKED} in a description" in asked[0] and notes == []


def test_advice_on_a_number_goes_to_its_own_place_only(monkeypatch):
    law = f"Fees. The advertised rate is {SHARE}. {SHARED} {COUNTED}"
    first, second = (
        entry(SHARE, law, "case_at_number", physical_start=place)
        for place in (law.index(SHARE), law.rindex(SHARE))
    )
    advice = f"name {PICKED} in a description"
    # The check asks for a case at the second one only.
    for rows, advised in (([first], False), ([second], True), ([first, second], True)):
        asked, notes = numbers(monkeypatch, rows, "A share.", law)
        assert len(asked) == 1 and asked[0].count(advice) == advised and notes == []
    asked, notes = numbers(monkeypatch, [first], law=law)
    assert len(asked) == 1 and notes == []
    asked, notes = numbers(monkeypatch, [second], law=law)
    assert asked == [] and len(notes) == 1
    # A number that has its case needs no advice on the finding for another one.
    law = f"{COSTS} {WAIVED}"
    row = entry("30", law, "case_at_number")
    for fines, advised in (((10, 50), True), ((29, 30, 31), False)):
        (asked,), notes = numbers(monkeypatch, [row], "A share.", law, fines)
        assert (advice in asked, "=30" in asked) == (advised, advised) and notes == []


@pytest.mark.parametrize("text", ["40", "of 40 percent", SHARED])
def test_a_number_is_named_exactly_as_the_check_reads_it(monkeypatch, text):
    asked, notes = numbers(monkeypatch, [entry(text, COSTS, "case_at_number")])
    assert len(asked) == 1 and notes == []


def test_an_entry_for_one_demand_doesnt_answer_the_other(check, monkeypatch):
    finding, notes = check([entry(demand="case_at_number")])
    assert FIRST in finding and notes == []
    asked, notes = numbers(monkeypatch, [entry(SHARE, COSTS)])
    assert len(asked) == 1 and notes == []


@pytest.mark.parametrize(
    "by",
    [
        {"citation_path": None},
        {"citation_path": ["us/statute/7/9998/b"]},
        {"citation_path": ""},
        # The file itself, under each spelling.
        {"citation_path": CITATION},
        {"citation_path": f"{CITATION}/"},
        {"citation_path": CITATION.replace("7/", "7//")},
        {"citation_path": CITATION.replace("statute", "statutes")},
        {"citation_path": f" {CITATION}"},
        {"citation_path": CITATION.upper()},
        {"output": None},
        {"output": "not town_has_picked"},
        {"output": " town_has_picked"},
        {"output": "a#b"},
        {"demand": "both"},
        {"demand": None},
        {"more": "x"},
    ],
)
def test_a_broken_entry_is_refused(monkeypatch, by):
    assert rr.parse(json.dumps(entry()))
    row = entry()
    row["answered_by"] |= by
    refused(monkeypatch, row)


def refused(monkeypatch, row):
    """The entry breaks its list, and the check goes on without a list."""
    try:
        assert not answered_elsewhere.valid(row)
    except (ValueError, TypeError):
        pass
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row)))
    with pytest.raises((ValueError, TypeError)):
        rr.load()
    assert rr.on_path(CITATION) == ()


@pytest.mark.parametrize("path", [None, 7])
def test_an_entry_without_a_path_is_refused_and_not_a_crash(path):
    with pytest.raises((ValueError, TypeError)):
        rr.parse(json.dumps(entry(citation_path=path)))


def test_a_place_has_one_entry():
    second = entry(output="town_has_asked")
    with pytest.raises(ValueError):
        rr.parse("\n".join(map(json.dumps, (entry(), second))))


@pytest.mark.parametrize("demand", ["pair", "case_at_number"])
def test_the_entry_holds_every_question(demand):
    row = entry(demand=demand)
    questions = row["reviewer_must_verify"]
    assert PICKED in questions[1] and "us/statute/7/9998/b" in questions[1]
    for left_out in range(len(questions)):
        kept = questions[:left_out] + questions[left_out + 1 :]
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row | {"reviewer_must_verify": kept}))


OPENS = "A reading card is given to a reader in town unless:"
ITEMS = {
    "(A)": ("the reader has lost three books;", "item_lost"),
    "(B)": ("a brother has borrowed the same book; or", "item_borrowed"),
    "(C)": ("the library is being painted.", "item_closed"),
}
LISTED = "\n".join([OPENS, *(f"{mark} {words}" for mark, (words, _) in ITEMS.items())])
OWN = "us:statutes/7/9999/a"
FACTS = ("reader_lost_books", "brother_has_book", "library_is_closed")
HOME = "reader_in_town"
LIST_RULES = {
    **{
        name: [("2020-01-01", fact, words)]
        for (words, name), fact in zip(ITEMS.values(), FACTS)
    },
    "card_is_refused": [
        ("2020-01-01", "item_lost or item_borrowed or item_closed", OPENS)
    ],
    "card_is_given": [("2020-01-01", f"{HOME} and not card_is_refused", OPENS)],
}
CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]


def opening(text=OPENS, law=LISTED, **by):
    row = entry(text, law)
    row["answered_by"] = {
        "demand": "opening",
        "items": {mark: f"{OWN}#{name}" for mark, (_, name) in ITEMS.items()},
        "join": "or",
        "result": f"{OWN}#card_is_given",
        "effect": "lowers",
    } | by
    row["reviewer_must_verify"] = answered_elsewhere.questions(row)
    return row


def changed(**formulas):
    """The rules of the list with other formulas for some of them."""
    return LIST_RULES | {
        name: [(LIST_RULES[name][0][0], formula, LIST_RULES[name][0][2])]
        for name, formula in formulas.items()
    }


def worked(rules, corners, day="2021-01", home=lambda met: True, **more):
    """One case for each corner, with what the rules give there."""
    cases = []
    for met in corners:
        facts = {fact: bool(yes) for fact, yes in zip(FACTS, met)}
        facts |= {HOME: home(met)} | more
        known = dict(facts)
        for name, versions in rules.items():
            formula = " ".join(versions[-1][1].split())
            known[name] = bool(eval(formula, {"__builtins__": {}}, known))
        cases.append((day, facts, {name: known[name] for name in rules}))
    return cases


@pytest.fixture
def listed(check):
    def run(rules=LIST_RULES, cases=None, entries=None, **more):
        cases = worked(rules, CORNERS) if cases is None else cases
        entries = [opening()] if entries is None else entries
        more = {"law": LISTED, "imports": {}, "where": CITATION} | more
        return check(entries, rules, cases, **more)

    return run


def test_the_items_below_an_if_answer_it(listed):
    asked, notes = listed(entries=[])
    assert OPENS in asked and notes == []
    finding, (note,) = listed()
    assert finding is None
    assert OPENS in note and f"(B) {OWN}#item_borrowed" in note
    assert checks.partition_by_enforcement([note]) == ([], [note])


@pytest.mark.parametrize(
    "wrong",
    [
        {"card_is_refused": "item_lost and item_borrowed and item_closed"},
        {"card_is_refused": "item_lost or item_borrowed"},
        {"card_is_refused": "item_lost or item_borrowed or item_borrowed"},
        {"card_is_given": f"{HOME} and card_is_refused"},
        {"card_is_given": HOME},
        {"card_is_given": f"{HOME} and not item_lost"},
    ],
)
def test_the_cases_show_the_list_as_the_page_joins_it(listed, wrong):
    finding, notes = listed(changed(**wrong))
    assert OPENS in finding and notes == []
    assert "with each one alone, and with all" in finding
    assert f"(C) {OWN}#item_closed" in finding


@pytest.mark.parametrize(
    "wrong",
    [
        # These give the right answers in all five cases.
        {"card_is_refused": f"item_lost or item_borrowed or item_closed or not {HOME}"},
        {
            "card_is_refused": "(item_lost or item_borrowed or item_closed) and not"
            " (item_lost and item_borrowed and not item_closed)"
        },
        {
            "card_is_given": f"{HOME} and not (item_lost or item_borrowed or item_closed)"
        },
        {"card_is_given": f"{HOME} and not card_is_refused and not item_lost"},
        {"card_is_given": f"{HOME} and not card_is_refused and not reader_lost_books"},
    ],
)
def test_one_rule_holds_the_join_and_no_more(listed, wrong):
    finding, notes = listed(changed(**wrong))
    assert OPENS in finding and notes == []
    assert "in one rule that holds no more" in finding
    # The items can stand in any order.
    finding, notes = listed(
        changed(card_is_refused="item_closed or item_lost or item_borrowed")
    )
    assert finding is None and len(notes) == 1


def test_the_result_goes_on_from_the_join(listed):
    # It reads the same facts and never the join.
    facts = " or ".join(FACTS)
    past = changed(card_is_given=f"{HOME} and not ({facts})")
    finding, notes = listed(past)
    assert OPENS in finding and notes == []
    # The join isn't the result, even if no other rule reads it.
    row = opening(result=f"{OWN}#card_is_refused", effect="raises")
    for rules in (LIST_RULES, {**LIST_RULES, "card_is_given": past["card_is_given"]}):
        finding, notes = listed(rules, entries=[row])
        assert OPENS in finding and notes == []


def test_the_join_has_one_version(listed):
    start, formula, quote = LIST_RULES["card_is_refused"][0]
    later = [(start, formula, quote), ("2021-01-01", f"{formula} or not {HOME}", quote)]
    finding, notes = listed(LIST_RULES | {"card_is_refused": later})
    assert OPENS in finding and notes == []


@pytest.mark.parametrize(
    ("first", "last", "counts"),
    [
        (None, None, True),
        ("2020-12-31", None, True),
        ("2020-12-31", "2026-12-31", True),
        (None, "2026-12-31", False),
        ("2030-12-31", "2026-12-31", False),
    ],
)
def test_no_earlier_version_counts_again(first, last, counts):
    # A rule that an item reads. With an earlier version that outlasts the last one, the
    # item turns wrong on the day after the last one ends.
    helper = {
        "name": "has_borrowed",
        "versions": [
            {"effective_from": "2021-01-01", "formula": "brother_has_book"},
            {"effective_from": "2020-01-01", "formula": "false"},
        ],
    }
    for version, end in zip(helper["versions"], (last, first)):
        version |= {"effective_to": end} if end else {}
    assert stated(changed(item_borrowed="has_borrowed"), more=[helper]) == counts


def test_a_line_with_a_condition_of_its_own_keeps_its_demand(listed):
    opens = "A reading card is given if the town has picked the green shelf, unless:"
    rules = {
        name: [(start, formula, quote.replace(OPENS, opens))]
        for name, ((start, formula, quote),) in LIST_RULES.items()
    }
    law = LISTED.replace(OPENS, opens)
    finding, notes = listed(rules, entries=[opening(opens, law)], law=law)
    assert opens in finding and notes == []


@pytest.mark.parametrize("left_out", range(5))
def test_every_corner_is_there(listed, left_out):
    corners = CORNERS[:left_out] + CORNERS[left_out + 1 :]
    finding, notes = listed(cases=worked(LIST_RULES, corners))
    assert OPENS in finding and notes == []


def test_nothing_else_changes_in_these_cases(listed):
    # The result ignores the list, and ends in each case because the reader lives elsewhere.
    ignored = changed(
        card_is_given=f"{HOME} and (card_is_refused or not card_is_refused)"
    )
    for home in (lambda met: not any(met), lambda met: met != (0, 1, 0)):
        finding, notes = listed(ignored, worked(ignored, CORNERS, home=home))
        assert OPENS in finding and notes == []
    # All of them stand in one period.
    cases = worked(LIST_RULES, CORNERS)
    cases[2] = ("2021-02", *cases[2][1:])
    finding, notes = listed(cases=cases)
    assert OPENS in finding and notes == []
    # More cases do no harm if they agree, and one that doesn't refuses them all.
    more = worked(LIST_RULES, [*CORNERS, (1, 1, 0)])
    finding, notes = listed(cases=more)
    assert finding is None and len(notes) == 1
    more[-1][2]["card_is_given"] = True
    finding, notes = listed(cases=more)
    assert OPENS in finding and notes == []


def test_what_the_result_reads_beside_the_list_is_stated_and_the_same():
    # Where the reader lives stands in a rule of its own, here from another file.
    third = "us:statutes/7/9997/c#is_on_town_list"
    town = {"lives_here": [("2020-01-01", "is_on_town_list", "a reader in town")]}
    right = changed(card_is_given="lives_here and not card_is_refused") | town
    ignores = "lives_here and (card_is_refused or not card_is_refused)"
    wrong = changed(card_is_given=ignores) | town

    def cases(here, left_out=False):
        made = worked(LIST_RULES, CORNERS)
        for (_day, _facts, results), met in zip(made, CORNERS):
            results |= {} if left_out else {"lives_here": here(met)}
            results["card_is_given"] = not any(met)
        return made

    imports = [third]
    assert stated(right, cases(lambda met: True), imports=imports)
    assert not stated(right, cases(lambda met: True, left_out=True), imports=imports)
    # The result ignores the list, and the reader moves away with each item.
    assert not stated(wrong, cases(lambda met: not any(met)), imports=imports)
    # Read without a rule, nothing states what the other file gives.
    direct = changed(card_is_given="is_on_town_list and not card_is_refused")
    assert not stated(direct, imports=imports)
    # A whole file as an import gives names that nothing here lists.
    assert not stated(direct, imports=["us:statutes/7/9997/c"])
    assert not stated(direct)
    assert not stated(LIST_RULES, imports=["us:statutes/7/9997/c"])
    assert stated(LIST_RULES, imports=[third])
    # A rule beside the list that reads an item says no more than the list, or too much.
    two = "item_lost and item_borrowed and not item_closed"
    rules = {"two_met": [("2020-01-01", two, "a reader in town")]}
    rules |= changed(card_is_given="not card_is_refused or two_met")
    told = [
        (day, facts, results | {"two_met": False})
        for day, facts, results in worked(LIST_RULES, CORNERS)
    ]
    assert not stated(rules, told)
    # A formula beside the versions and not in one isn't read.
    past = changed(card_is_given="not card_is_refused or two_met")
    aside = {"name": "two_met"} | JUDGMENT
    assert stated(past, told, more=[aside | {"versions": [{"formula": HOME}]}])
    for formula in (HOME, two):
        rule = aside | {"formula": formula, "versions": []}
        assert not stated(past, told, more=[rule])
    # One rule further up counts as well.
    further = "card_is_refused or not lives_here"
    up = right | {"refused_or_away": [("2020-01-01", further, OPENS)]}
    up |= changed(card_is_given="not refused_or_away") | {
        name: up[name] for name in ("refused_or_away", "lives_here")
    }
    assert stated(up, cases(lambda met: True), imports=imports)
    assert not stated(up, cases(lambda met: True, left_out=True), imports=imports)


def test_a_fact_that_the_result_reads_is_stated_in_each_case():
    declared = facts("floor", HOME, *FACTS)
    ignores = "(card_is_refused or not card_is_refused)"

    def cases(floor):
        """The reader has the floor in these cases, or no case says anything about it."""
        made = worked(LIST_RULES, CORNERS)
        for (_day, given, _results), met in zip(made, CORNERS):
            given |= {} if floor is None else {"floor": floor(met)}
        return made

    # A fact with the name of a function is a fact.
    right = changed(card_is_given="floor and not card_is_refused")
    wrong = changed(card_is_given=f"floor and {ignores}")
    assert stated(right, cases(lambda met: True), inputs=declared)
    for rules, floor in (
        (right, None),
        (wrong, None),
        (wrong, lambda met: not any(met)),
    ):
        assert not stated(rules, cases(floor), inputs=declared)
    assert not stated(right, cases(lambda met: True), inputs=declared[1:])
    # One case leaves the fact out, or gives another file's fact of this name.
    for name in (None, "=us:statutes/7/9997/c#input.floor"):
        made = cases(lambda met: True)
        _day, given, _results = made[2]
        del given["floor"]
        given |= {name: True} if name else {}
        assert not stated(right, made, inputs=declared)


@pytest.mark.parametrize(
    "word", "entity amend from to match if elif else and or not true False".split()
)
def test_no_name_of_the_file_is_a_word_of_the_language(word):
    declared = facts(HOME, *FACTS)
    assert stated(LIST_RULES, inputs=[*declared, *facts("holds")])
    assert not stated(LIST_RULES, inputs=[*declared, *facts(word)])
    assert not stated(LIST_RULES, imports=[f"{OTHER}#{word}"])
    # And it's the whole name for it.
    for more in ("#x", " x", " ", "/x"):
        assert not stated(LIST_RULES, inputs=[*declared, *facts(f"holds{more}")]), more


def test_only_yes_or_no_stands_beside_the_list():
    def beside(value, dtype="Boolean", needs="extra"):
        rules = changed(card_is_given=f"{needs} and not card_is_refused")
        made = worked(LIST_RULES, CORNERS, extra=value)
        inputs = [*facts(HOME, *FACTS), *facts("extra", dtype=dtype)]
        return stated(rules, made, inputs=inputs)

    assert beside(True) and beside(True, "Judgment")
    # The runner takes these for a text or a number.
    for value in ("holds", "true", "Holds", 1, 1.0, "1", None):
        assert not beside(value), value
    for dtype in ("Text", "Count", "Money", None):
        assert not beside(True, dtype), dtype
    # No comparison, call, number, text or remark in these rules.
    for needs in (
        "extra == true",
        "extra > 1",
        "floor(extra) > 0",
        'extra == "holds"',
        "1 > 0",
        "(extra if extra else extra)",
        "true",
        "(extra or entity)",
    ):
        assert not beside(True, needs=needs), needs
    noted = changed(card_is_given="not card_is_refused # and extra")
    assert not stated(noted, inputs=facts("extra", HOME, *FACTS))


@pytest.mark.parametrize(
    "lines", [" or\n", "\nor ", "\n  or\n\t", "  or  ", "\r\nor\f"]
)
def test_a_formula_can_stand_on_several_lines(listed, lines):
    join = LIST_RULES["card_is_refused"][0][1].replace(" or ", lines)
    rules = changed(card_is_refused=f"{join}\n", card_is_given="(\n  not stops\n)\n")
    rules["stops"] = [("", f"\ncard_is_refused{lines}not {HOME}\n", OPENS)]
    assert stated(rules)
    finding, notes = listed(rules=changed(card_is_refused=join))
    assert finding is None and len(notes) == 1
    # A line that starts with another word, a remark, or another blank is no plain one.
    for wrong in (
        join.replace("or", "and", 1),
        join.replace("or", "# or", 1),
        join + "# as printed",
        join.replace("or", "or\N{NO-BREAK SPACE}", 1),
        join + f"\nor {HOME}",
    ):
        assert not stated(changed(card_is_refused=wrong)), wrong
    for wrong in (
        "not card_is_refused\n# and x",
        "not card_is_refused\n== true",
        "not\N{NO-BREAK SPACE}card_is_refused",
    ):
        assert not stated(changed(card_is_given=wrong)), wrong
    # In a rule beside the list a remark ends with its line, and what follows is read.
    beside = {"name": "stays"} | JUDGMENT
    beside["versions"] = [{"formula": f"{HOME} # remark\nor item_lost"}]
    needs = changed(card_is_given="stays and not card_is_refused")

    def told(cases):
        for case in cases:
            case["output"] |= {f"{OWN}#stays": "holds"}
        return cases

    assert not stated(needs, edit=told, more=[beside])
    beside["versions"] = [{"formula": f"{HOME} # remark\nor {HOME}"}]
    assert stated(needs, edit=told, more=[beside])


@pytest.mark.parametrize(
    "join",
    [
        "(item_lost or item_borrowed or item_closed)",
        "(item_lost or item_borrowed) or item_closed",
        "(\n  item_lost\n  or (item_borrowed or item_closed)\n)\n",
    ],
)
def test_brackets_round_the_join_change_nothing(listed, join):
    finding, notes = listed(rules=changed(card_is_refused=join))
    assert finding is None and len(notes) == 1
    assert stated(changed(card_is_refused=join))
    for word, other in (
        ("or", "and"),
        ("item_lost", "not item_lost"),
        ("item_lost", "item_borrowed"),
        ("item_closed", f"item_closed or {HOME}"),
        ("item_closed", "item_closed()"),
        ("item_closed", "item_closed # as printed"),
    ):
        wrong = join.replace(word, other, 1)
        assert not stated(changed(card_is_refused=wrong)), wrong


def test_only_rules_that_hold_or_dont_stand_beside_the_list():
    def beside(answer="holds", needs="stays", formula=HOME, **kind):
        rule = {"name": "stays"} | JUDGMENT | {"versions": [{"formula": formula}]}
        rules = changed(card_is_given=f"{needs} and not card_is_refused")

        def edit(cases):
            for case in cases:
                case["output"] |= {f"{OWN}#stays": answer} if answer else {}
            return cases

        return stated(rules, edit=edit, more=[rule | kind])

    # Such a rule may read a text or a number itself. Its answer is what counts.
    for formula in (HOME, 'status == "card_is_refused"', "age >= 18 # item_lost"):
        assert beside(formula=formula), formula
    for answer in (None, True, 5, "Holds"):
        assert not beside(answer), answer
    for kind in ({"dtype": "Money"}, {"dtype": "Text"}, {"kind": "parameter"}):
        assert not beside(**kind), kind
    # A printed number is one of these too, and so is a name that looks like one.
    printed = {"kind": "parameter", "dtype": "Money"}
    for formula in ("5", "_1"):
        assert not beside(5, "stays > 0", formula, **printed)
    # What it reads has to be readable, and none of it is an item.
    for formula in ("item_lost", 'x == """', "a & b", "statutes/x"):
        assert not beside(formula=formula), formula


SIXTH = (1, 1, 0)
MONTH = {"period_kind": "month", "start": "2021-01-01", "end": "2021-01-31"}


def sixth(answer=True, table=False, **change):
    """Adds a case with two items met, whose result is this one, in another form."""

    def edit(cases):
        ((_day, facts, results),) = worked(LIST_RULES, [SIXTH])
        case = {
            "period": "2021-01",
            "input": {f"{OWN}#input.{name}": given for name, given in facts.items()},
            "output": {
                f"{OWN}#{name}": "holds" if yes else "not_holds"
                for name, yes in (results | {"card_is_given": answer}).items()
            },
        }
        if table:
            case["tables"] = {"Person": [{"id": 1} | case["input"]] * table}
            case["output"] = {name: [v] * table for name, v in case["output"].items()}
            case["input"] = {}
        return [*cases, {name: v for name, v in (case | change).items() if v}]

    return edit


def test_no_case_contradicts_the_others_in_any_form():
    turned = dict(reversed(MONTH.items()))
    # A case that agrees does no harm, in each form that the check reads.
    for form in ({}, {"table": 1}, {"period": MONTH}, {"period": turned}):
        assert stated(LIST_RULES, edit=sixth(answer=False, **form))
        assert not stated(LIST_RULES, edit=sixth(**form))
    # No rule changes after the last start, so another month is the same.
    for period in ("2021-02", "2020-02", MONTH | {"end": "2021-12-31"}):
        assert not stated(LIST_RULES, edit=sixth(period=period))
    # In another form than these, a case that gives the result can't be read.
    given = {f"{OWN}#card_is_given": "holds"}
    for form in (
        {"table": 2},
        {"period": "2021"},
        {"period": None},
        {"output": given},
        {"output": {f"{OWN}#card_is_given": True}},
        {"output": {"card_is_given": "holds"}},
        {"input": given, "output": {f"{OWN}#item_lost": "holds"}},
        {"notes": "x"},
    ):
        assert not stated(LIST_RULES, edit=sixth(answer=False, **form)), form
    for broken in (["card_is_given"], "x", {"input": {}}, {"output": ["item_lost"]}):
        assert not stated(LIST_RULES, edit=lambda cases: [*cases, broken]), broken
    # One that says nothing about the result can have any form, also in its title, and no
    # text that it gives counts.
    for answer in (True, "card_is_given"):
        other = {"output": {f"{OWN}#reason_code": answer}, "period": "2021"}
        assert stated(LIST_RULES, edit=sixth(**other, name="card_is_given, two items"))


def test_the_finding_names_two_cases_that_contradict_each_other(listed):
    cases = worked(LIST_RULES, [*CORNERS, SIXTH])
    cases[-1][2]["card_is_given"] = True
    finding, notes = listed(cases=cases)
    assert notes == []
    assert "The cases `case_1` and `case_5` agree on whether the list is met" in finding
    # A case without a title has its number.
    with pytest.raises(answered_elsewhere.Contradiction, match="`1` and `6`"):
        payload = {"inputs": facts(HOME, *FACTS), "rules": []}
        given = []
        stated(LIST_RULES, edit=lambda cases: given.extend(sixth()(cases)) or cases)
        for name, ((_day, formula, _quote),) in LIST_RULES.items():
            rule = {"name": name} | JUDGMENT | {"versions": [{"formula": formula}]}
            payload["rules"].append(rule)
        given = given[1:2] + given[:1] + given[2:]
        answered_elsewhere.shown(opening(), LISTED, payload, given)


def test_a_month_is_the_same_however_it_is_written():
    turned = dict(reversed(MONTH.items()))
    spelled = MONTH | {"start": date(2021, 1, 1)}

    def written(*periods):
        return lambda cases: [
            case | {"period": period} for case, period in zip(cases, periods)
        ]

    assert stated(LIST_RULES, edit=written("2021-01", MONTH, turned, spelled, MONTH))
    for other in ("2021-02", MONTH | {"end": "2021-02-28"}):
        assert not stated(
            LIST_RULES, edit=written("2021-01", MONTH, other, spelled, MONTH)
        )


def test_a_case_that_is_no_case_is_not_passed_over(listed, monkeypatch):
    replay = pairs.replay_case

    def with_more(*more):
        def made(file):
            cases = [*yaml.safe_load(file.tests), *more]
            tests = yaml.safe_dump(cases, sort_keys=False)
            return replay(dataclasses.replace(file, tests=tests))

        monkeypatch.setattr(pairs, "replay_case", made)
        return listed()

    finding, notes = with_more({"output": {f"{OWN}#item_lost": "holds"}, "input": {}})
    assert finding is None and len(notes) == 1
    for broken in (["item_lost"], ["card_is_given"]):
        finding, notes = with_more(broken)
        assert OPENS in finding and notes == []


def test_what_a_case_tells_an_outside_program_is_left_out(listed, monkeypatch):
    told = {"policyengine": {"state_code": "CA", f"{OWN}#item_lost": True}}

    def with_part(name, value=told):
        def edit(cases):
            cases[1][name] = value
            return cases

        return edit

    assert stated(LIST_RULES, edit=with_part("oracle_inputs"))
    for name in ("oracle_input", "oracles", "inputs", "expect", "notes"):
        assert not stated(LIST_RULES, edit=with_part(name)), name

    def and_another(cases):
        # It doesn't give the result, though its part for the other program has the name.
        more = {
            "period": "2021-01",
            "input": {},
            "output": {f"{OWN}#item_lost": "holds"},
        }
        named = {"policyengine": {"card_is_given": True}}
        return [*cases, more | {"oracle_inputs": named}]

    assert stated(LIST_RULES, edit=and_another)
    # What the file itself reads or gives stays where it is.
    for name in ("input", "output", "period"):
        assert not stated(LIST_RULES, edit=with_part(name)), name
    replay = pairs.replay_case

    def made(file):
        cases = with_part("oracle_inputs")(yaml.safe_load(file.tests))
        tests = yaml.safe_dump(cases, sort_keys=False)
        return replay(dataclasses.replace(file, tests=tests))

    monkeypatch.setattr(pairs, "replay_case", made)
    finding, notes = listed()
    assert finding is None and len(notes) == 1


def test_the_advice_names_the_form_of_a_case(listed, monkeypatch):
    replay = pairs.replay_case

    def with_table(people):
        def made(file):
            cases = yaml.safe_load(file.tests)
            first = yaml.safe_load(as_rows(file).tests)[0]
            first["tables"]["Person"] *= people
            first["output"] = {name: v * people for name, v in first["output"].items()}
            tests = yaml.safe_dump([*cases, first], sort_keys=False)
            return replay(dataclasses.replace(file, tests=tests))

        monkeypatch.setattr(pairs, "replay_case", made)
        return listed()

    finding, notes = with_table(1)
    assert finding is None and len(notes) == 1
    # Two people in one case, whose answers are right too.
    finding, notes = with_table(2)
    assert OPENS in finding and notes == []
    assert "as a plain case or the only row of a table" in finding


def test_the_five_cases_can_be_rows(listed, monkeypatch):
    replay = pairs.replay_case
    monkeypatch.setattr(pairs, "replay_case", lambda made: replay(as_rows(made)))
    asked, notes = listed(entries=[])
    assert OPENS in asked and notes == []
    finding, notes = listed()
    assert finding is None and len(notes) == 1
    more = worked(LIST_RULES, [*CORNERS, SIXTH])
    more[-1][2]["card_is_given"] = True
    finding, notes = listed(cases=more)
    assert OPENS in finding and notes == []


def test_a_day_stands_where_the_check_reads_it():
    # The engine also takes `from` and `to`, and days beside a rule's name.
    def fee(**rule):
        version = {"formula": "1"} | rule.pop("version", {})
        rule |= {"name": "fee", "kind": "parameter", "versions": [version]}
        return stated(LIST_RULES, more=[rule])

    assert fee() and fee(version={"effective_from": "2020-01-01"})
    for name in ("from", "to"):
        assert not fee(version={name: "2020-01-01"})
    for name in ("from", "to", "effective_from", "effective_to"):
        assert not fee(**{name: "2020-01-01"})


def test_a_case_before_an_unrelated_change_still_contradicts():
    def file(day):
        version = {"effective_from": day, "formula": "5"}
        return [{"name": "fee", "kind": "parameter", "versions": [version]}]

    assert stated(LIST_RULES, more=file("2021-01-01"))
    assert not stated(LIST_RULES, more=file("2021-01-02"))
    early = {"more": file("2021-01-01"), "period": "2020-12"}
    for answer in (True, False):
        edit = sixth(answer, period=early["period"])
        assert stated(LIST_RULES, edit=edit, more=early["more"]) != answer


def test_a_case_before_these_rules_start_can_differ():
    rules = changed(card_is_given="not refused_or_away")
    rules["refused_or_away"] = [("", f"card_is_refused or not {HOME}", OPENS)]
    cases = worked(LIST_RULES, CORNERS)
    for name in rules:
        version = {"effective_from": "2021-01-01", "formula": rules[name][0][1]}
        kinds = {name: {"versions": [version]}}
        for period, counts in (("2020-12", True), ("2021-02", False)):
            given = stated(rules, cases, sixth(period=period), kinds)
            assert given == counts, name


def test_the_cases_stand_on_or_after_the_last_change(listed):
    # From 2022 on (B) no longer counts, here or one rule further down.
    ends = [
        ("2020-01-01", FACTS[1], ITEMS["(B)"][0]),
        ("2022-01-01", "false", ITEMS["(B)"][0]),
    ]
    cases = worked(LIST_RULES, CORNERS)
    finding, notes = listed(LIST_RULES | {"item_borrowed": ends}, cases)
    assert OPENS in finding and notes == []
    deeper = {"borrowed_by_then": ends} | changed(item_borrowed="borrowed_by_then")
    known = [
        (day, facts, given | {"borrowed_by_then": facts[FACTS[1]]})
        for day, facts, given in cases
    ]
    finding, notes = listed(deeper, known)
    assert OPENS in finding and notes == []


def test_a_case_gives_no_result_as_an_input(listed):
    shared = {"item_borrowed": [("2020-01-01", "town_has_picked", ITEMS["(B)"][0])]}
    rules = LIST_RULES | shared

    def cases(name):
        given = worked(rules, CORNERS, town_has_picked=False)
        for (_day, facts, results), met in zip(given, CORNERS):
            del facts["town_has_picked"], facts["brother_has_book"]
            facts[name] = bool(met[1])
            results["item_borrowed"] = bool(met[1])
            results["card_is_refused"] = any(met)
            results["card_is_given"] = not any(met)
        return given

    imports = {"item_borrowed": [IMPORT]}
    finding, notes = listed(rules, cases(f"{OTHER}#input.picked"), imports=imports)
    assert finding is None and len(notes) == 1
    for name in ("town_has_picked", PICKED, f"{OTHER}#input.town_has_picked"):
        finding, notes = listed(rules, cases(name), imports=imports)
        assert OPENS in finding and notes == []


def facts(*names, dtype="Boolean"):
    return [{"name": name, "dtype": dtype} for name in names]


def stated(rules, cases=None, edit=None, kinds=None, **file):
    """Whether these cases show the list to the check itself, as the file has them.

    ``edit`` changes the written cases, and ``kinds`` the declaration of a rule.
    """
    made = [
        {
            "name": name,
            "kind": "derived",
            "entity": "Person",
            "dtype": "Judgment",
            "versions": [{"formula": formula}],
        }
        for name, ((_day, formula, _quote),) in rules.items()
    ]
    for rule in made:
        rule |= (kinds or {}).get(rule["name"], {})
    cases = written(worked(LIST_RULES, CORNERS) if cases is None else cases)
    cases = edit(cases) if edit else cases
    more = file.pop("more", [])
    payload = {"inputs": facts(HOME, *FACTS), "rules": [*made, *more], **file}
    return counts(opening(), LISTED, payload, cases)


def written(cases):
    """These cases as a file holds them. A key after ``=`` stays as it is."""
    made = [
        {
            "period": "2021-01",
            "input": {
                name if name.startswith("=") else f"{OWN}#input.{name}": given
                for name, given in facts.items()
            },
            "output": {
                f"{OWN}#{name}": "holds" if yes else "not_holds"
                for name, yes in results.items()
            },
        }
        for _day, facts, results in cases
    ]
    for case in made:
        case["input"] = {k.removeprefix("="): v for k, v in case["input"].items()}
    return made


def counts(row, law, file, cases):
    """Whether the entry counts. As in the whole check, it doesn't after a ``ValueError``."""
    try:
        return answered_elsewhere.shown(row, law, file, cases)
    except ValueError:
        return False


JUDGMENT = {"kind": "derived", "entity": "Person", "dtype": "Judgment"}


def test_each_name_is_one_rule_and_none_sets_a_value():
    assert stated(LIST_RULES)
    sets = {"name": "more", "source_relation": {"type": "sets"}, "versions": []}
    again = {"name": "item_lost", "versions": [{"formula": "reader_lost_books"}]}
    assert not stated(LIST_RULES, more=[sets])
    assert not stated(LIST_RULES, more=[again])
    assert not stated(LIST_RULES, inputs=facts(HOME, "item_lost"))
    # A fact that the result reads has to be declared.
    assert stated(LIST_RULES, inputs=facts(HOME))
    assert not stated(LIST_RULES, inputs=[])


def test_items_and_result_are_yes_or_no_rules():
    assert stated(LIST_RULES)
    # The same cases, and one other declaration.
    for name in ("item_lost", "card_is_refused", "card_is_given"):
        for kind in (
            *({"dtype": "Money"}, {"kind": "parameter"}, {"rounding": "up"}),
            {"unit": "card"},
        ):
            assert not stated(LIST_RULES, kinds={name: kind})
    # An item that is a fact of the file and no rule any more.
    declared = facts(HOME, *FACTS)
    rules = {name: rule for name, rule in LIST_RULES.items() if name != "item_lost"}
    lost = {
        "name": "item_lost",
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "versions": [{"formula": "reader_lost_books"}],
    }
    assert stated(rules, more=[lost])
    assert not stated(rules, inputs=[*declared, *facts("item_lost")])


def test_a_bare_key_gives_no_result():
    rules = changed(item_lost="left")
    imports = [f"{OTHER}#left"]
    picked = [
        (day, facts | {f"={OTHER}#input.picked": facts["reader_lost_books"]}, results)
        for day, facts, results in worked(LIST_RULES, CORNERS)
    ]
    assert stated(rules, picked, imports=imports)
    for name in ("=left", "=item_lost"):
        given = [(day, facts | {name: True}, results) for day, facts, results in picked]
        assert not stated(rules, given, imports=imports)


def test_items_and_result_can_count_the_same_list():
    people = {"name": "people", "kind": "data_relation", "versions": []}
    many = {"many": [("2020-01-01", "len(people) > 0", "a reader in town")]}
    rules = many | changed(
        item_lost="count_where(people, reader_lost_books) > 0",
        card_is_given="many and not card_is_refused",
    )
    imports = [f"{OTHER}#people"]

    def household(module, lost=1):
        """The five cases for four people, of whom ``lost`` lost books where one did."""

        def edit(cases):
            for case in cases:
                given = case["input"]
                met = given.pop(f"{OWN}#input.reader_lost_books")
                del given[f"{OWN}#input.{HOME}"]
                given[f"{module}#relation.people"] = [
                    {f"{OWN}#input.reader_lost_books": met and 0 < person <= lost}
                    for person in range(4)
                ]
                # As the two rules count these people.
                rows = given[f"{module}#relation.people"]
                item = sum(row[f"{OWN}#input.reader_lost_books"] for row in rows) > 0
                refused = item or any(v is True for v in given.values())
                for name, yes in (
                    ("many", len(rows) > 0),
                    ("item_lost", item),
                    ("card_is_refused", refused),
                    ("card_is_given", len(rows) > 0 and not refused),
                ):
                    case["output"][f"{OWN}#{name}"] = "holds" if yes else "not_holds"
            return cases

        return edit

    (first, second, *_) = [
        case["output"] for case in household(OWN)(written(worked(LIST_RULES, CORNERS)))
    ]
    assert first[f"{OWN}#card_is_given"] == second[f"{OWN}#item_lost"] == "holds"
    assert second[f"{OWN}#card_is_given"] == "not_holds"
    assert stated(rules, edit=household(OWN), more=[people])
    assert stated(rules, edit=household(OTHER), imports=imports)
    # Nobody in the list has lost a book, so the case for this item alone is missing.
    assert not stated(rules, edit=household(OWN, lost=0), more=[people])
    # The list itself needs a rule of its own, whose answer the cases state.
    direct = rules | changed(card_is_given="len(people) > 0 and not card_is_refused")
    direct["item_lost"] = rules["item_lost"]
    assert not stated(direct, edit=household(OWN), more=[people])
    assert not stated(direct, edit=household(OTHER), imports=imports)


def test_an_and_list_has_its_own_corners(listed):
    law = LISTED.replace("; or", "; and").replace("unless:", "if:")
    rules = {
        name: [(day, formula, quote.replace("; or", "; and").replace("unless:", "if:"))]
        for name, ((day, formula, quote),) in changed(
            card_is_refused="item_lost and item_borrowed and item_closed",
            card_is_given=f"{HOME} and card_is_refused",
        ).items()
    }
    row = opening(OPENS.replace("unless:", "if:"), law, join="and", effect="raises")
    corners = [(1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 0)]
    finding, notes = listed(rules, worked(rules, corners), [row], law=law)
    assert finding is None and len(notes) == 1
    finding, notes = listed(rules, worked(rules, CORNERS), [row], law=law)
    assert "with each one alone missing, and with none" in finding and notes == []


@pytest.mark.parametrize(
    ("text", "is_bare"),
    [
        ("A card is given if:", True),
        ("A card is not given unless\u2014", True),
        ("The shelf rule does not apply if:", True),
        ("A card is given if the town has picked, unless:", False),
        ("A card is given if the reader is:", False),
        ("Except on Mondays, a card is given if:", False),
        ("A card is given if the town has picked.", False),
    ],
)
def test_the_words_of_the_condition_are_the_if_alone(text, is_bare):
    assert answered_elsewhere.bare(text) == is_bare


def test_only_the_whole_line_counts(listed):
    for text in ("unless:", OPENS[2:], f"{OPENS}\n(A)"):
        finding, notes = listed(entries=[opening(text)])
        assert OPENS in finding and notes == []


@pytest.mark.parametrize(
    "by",
    [
        {"items": {"(A)": f"{OWN}#item_lost"}},
        {"items": [f"{OWN}#item_lost", f"{OWN}#item_borrowed"]},
        {"items": {"(A)": f"{OWN}#item_lost", "(B)": f"{OWN}#item_lost"}},
        {"items": {"(A)": f"{OWN}#item_lost", "(B)": f"{OTHER}#item_borrowed"}},
        {"items": {"(A)": f"{OWN}#item_lost", "(B)": "item_borrowed"}},
        {"items": {"(A)": f"{OWN}#item_lost", "B": f"{OWN}#item_borrowed"}},
        {"result": f"{OWN}#item_lost"},
        {"result": f"{OTHER}#card_is_given"},
        {"join": "nor"},
        {"effect": "changes"},
        {"more": "x"},
    ],
)
def test_a_broken_entry_for_a_list_is_refused(monkeypatch, by):
    assert rr.parse(json.dumps(opening()))
    row = opening()
    row["answered_by"] |= by
    refused(monkeypatch, row)


@pytest.mark.parametrize("field", ["items", "join", "result", "effect"])
def test_an_entry_for_a_list_says_what_it_lacks(monkeypatch, field):
    row = opening()
    del row["answered_by"][field]
    refused(monkeypatch, row)
    with pytest.raises(ValueError, match="holds `items` by their marks and exactly"):
        rr.load()


def test_the_reviewer_is_asked_for_the_direction_of_the_list(listed):
    lowers, raises = (
        " ".join(opening(effect=effect)["reviewer_must_verify"])
        for effect in ("lowers", "raises")
    )
    assert "When the list is met, this result doesn't hold." in lowers
    assert "When the list is met, this result holds." in raises
    _finding, (note,) = listed()
    assert f"when met, it lowers {OWN}#card_is_given" in note


@pytest.mark.parametrize("row", [entry(), opening()])
def test_the_reviewer_is_asked_for_what_the_file_leaves_out(row):
    questions = row["reviewer_must_verify"]
    (asked,) = (each for each in questions if "that the file leaves out?" in each)
    named = row["answered_by"].get("result", "Take each result that the sentence")
    assert named in asked
    assert "beside each the file's own fact or rule for it" in asked
    assert "a day that a formula compares with" in " ".join(questions)
    # An entry can hold the questions in any order, so none points to another one.
    rr.parse(json.dumps(row | {"reviewer_must_verify": questions[::-1]}))
    assert not any("question before" in each for each in questions)


def test_the_reviewer_is_told_that_the_file_may_state_the_number():
    questions = entry(demand="case_at_number")["reviewer_must_verify"]
    (asked,) = (each for each in questions if "(0.5, 50 / 100, income / 2)" in each)
    assert asked.startswith("This file may state the number as a parameter. Does any")
    assert "apply the limit by itself" in asked


def test_a_refused_entry_for_a_list_keeps_the_others(listed):
    law = f"{LISTED}\n{SECOND}"
    rules = LIST_RULES | {KEEPS_2: [("2020-01-01", "town_has_picked", SECOND)]}
    cases = worked(LIST_RULES, CORNERS)
    other = entry(SECOND, law)

    def with_list(**by):
        entries = [opening(law=law, **by), other]
        return listed(rules, cases, entries, law=law, imports={KEEPS_2: [IMPORT]})

    finding, notes = with_list()
    assert finding is None and len(notes) == 2
    # The first one's result isn't in this file. Its demand stays, and only that.
    finding, (note,) = with_list(result=f"{OWN}#card_is_due")
    assert OPENS in finding and SECOND not in finding and "card_is_due" in finding
    assert answered_elsewhere.digest(other) in note


def test_the_finding_and_each_note_name_their_own_place(listed):
    law = f"{LISTED}\n{SECOND}"
    rules = LIST_RULES | {KEEPS_2: [("2020-01-01", "town_has_picked", SECOND)]}
    entries = [opening(law=law), entry(SECOND, law)]
    places = [
        f"{law.index(words)}:{law.index(words) + len(words)}"
        for words in (OPENS, SECOND)
    ]

    def run(*used):
        return listed(
            rules,
            worked(LIST_RULES, CORNERS),
            [entries[n] for n in used],
            law=law,
            imports={KEEPS_2: [IMPORT]},
        )

    for used, place in (((), 0), ((1,), 0), ((0,), 1)):
        finding, notes = run(*used)
        assert finding.subject.span == places[place], used
        assert finding.evidence.startswith((OPENS, SECOND)[place][:40])
        assert [note.subject.span for note in notes] == [places[n] for n in used]
    finding, notes = run(0, 1)
    assert finding is None and [note.subject.span for note in notes] == places
    prints = {
        checks.issue_fingerprint(note.check, note.subject, note.expected)
        for note in notes
    }
    assert len(prints) == 2


def by_digest(row):
    words, start = row["text"], row["physical_start"]
    listed = {field: value for field, value in row.items() if field != "text"}
    return listed | {
        "physical_end": start + len(words),
        "text_sha256": hashlib.sha256(words.encode()).hexdigest(),
    }


def test_an_entry_can_name_its_words_by_their_digest(listed, check, monkeypatch):
    row = by_digest(opening())
    assert OPENS not in json.dumps(row)
    finding, (note,) = listed(entries=[row])
    assert finding is None
    assert OPENS in note and answered_elsewhere.digest(row) in note
    finding, notes = check([by_digest(entry())])
    assert finding is None and len(notes) == 1
    # The module's reviewer reads the words themselves.
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(row)))
    assert OPENS in rr.for_the_reviewer(CITATION, LISTED)


@pytest.mark.parametrize(
    "change",
    [
        {"physical_end": len(OPENS) - 1},
        {"physical_end": len(OPENS) + 1},
        {"physical_end": len(LISTED) + 1},
        {"physical_start": 1},
        {"text_sha256": "0" * 64},
    ],
)
def test_other_words_at_its_place_change_nothing(listed, change):
    finding, notes = listed(entries=[by_digest(opening()) | change])
    assert OPENS in finding and notes == []


def test_a_wrong_entry_says_which_one_and_which_field(monkeypatch, caplog):
    questions = entry()["reviewer_must_verify"]
    digests = by_digest(entry())
    for row, field in (
        (
            entry(reviewer_must_verify=[questions[0] + "?", *questions[1:]]),
            "reviewer_must_verify",
        ),
        (entry(more=1), "more"),
        ({k: v for k, v in entry().items() if k != "reason"}, "reason"),
        (entry(output="a b"), "answered_by"),
        (entry(citation_path=" "), "citation_path"),
        (entry(not_examined=[]), "not_examined"),
        (digests | {"text_sha256": "0"}, "text_sha256"),
        (digests | {"physical_end": 0}, "physical_end"),
        (entry() | {"physical_start": -1}, "physical_start"),
        (entry(source_text_sha256="0"), "source_text_sha256"),
        (entry(reviewer="A"), "reviewer"),
        (entry(reviewed_at="2999-01-01"), "reviewed_at"),
        (entry(review_evidence="../x.md"), "review_evidence"),
    ):
        with pytest.raises(ValueError) as found:
            rr.parse(json.dumps(row))
        said = str(found.value)
        assert field in said and f"at {row['physical_start']}" in said, said
        assert said.count("invalid reviewed reading") == 1
        assert repr(row["citation_path"]) in said
    with pytest.raises(ValueError, match="a second entry for this place"):
        rr.parse("\n".join([json.dumps(entry())] * 2))
    with monkeypatch.context() as patch, pytest.raises(ValueError) as found:
        patch.setattr(rr, "in_checkout", lambda: True)
        rr.parse(json.dumps(entry(review_evidence="docs/no-such-file.md")))
    said = "invalid reviewed reading: no evidence file at docs/no-such-file.md, in the"
    assert str(found.value).startswith(said)
    # A line that can't be read says nothing of the entry above it.
    for line in ("{", "[]", '{"reading": "x"}', '{"a": 1, "a": 1}'):
        with pytest.raises(ValueError) as found:
            rr.parse(json.dumps(entry()) + "\n" + line)
        assert "answered_elsewhere" not in str(found.value), line
    # The digest of other words is no missing entry.
    other = by_digest(entry(SECOND))["text_sha256"]
    for change, words in (
        (
            {"text_sha256": other},
            "`text_sha256` isn't the digest of the words from 0 to",
        ),
        ({"physical_end": len(LAW) + 7}, "lies beyond the text"),
    ):
        caplog.clear()
        monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(digests | change)))
        rr._warn_once.cache_clear()
        for _ in range(2):
            assert rr.applying(CITATION, LAW) == ()
        (said,) = (record.getMessage() for record in caplog.records)
        assert CITATION in said and words in said
        # For another text the entry says nothing.
        caplog.clear()
        assert rr.applying(CITATION, LAW + " ") == () and not caplog.records


def named(row):
    """The field that the refusal of this entry names."""
    with pytest.raises(ValueError) as found:
        rr.parse(json.dumps(row))
    said = re.match(
        r"invalid reviewed reading: (?:`([^`]+)`, in the |(\w+) must be )",
        str(found.value),
    )
    assert said, str(found.value)
    return said[1] or said[2]


@pytest.mark.parametrize("make", [entry, opening])
@pytest.mark.parametrize("empty", [None, "", " ", 0, [], {}])
def test_an_unfinished_entry_names_its_field(make, empty):
    row = make()
    for field in row.keys() - {"reading"}:
        # A place can be 0.
        if (field, empty) == ("physical_start", 0):
            continue
        # Without any field it lacks the first one that the check reads.
        lacks = "answered_by.demand" if (field, empty) == ("answered_by", {}) else field
        assert named(row | {field: empty}) == lacks
    for field in row["answered_by"]:
        by = row["answered_by"] | {field: empty}
        assert named(row | {"answered_by": by}) == f"answered_by.{field}"
    for mark in row["answered_by"].get("items", ()):
        by = {"items": row["answered_by"]["items"] | {mark: empty}}
        by = row["answered_by"] | by
        assert named(row | {"answered_by": by}) == f"answered_by.items {mark}"


@pytest.mark.parametrize(
    ("make", "by", "field"),
    [
        (entry, {"demand": "typo"}, "demand"),
        (entry, {"demand": "openings"}, "demand"),
        (entry, {"output": "a b"}, "output"),
        (entry, {"citation_path": "somewhere"}, "citation_path"),
        (entry, {"citation_path": "us/somewhere"}, "citation_path"),
        (entry, {"citation_path": CITATION}, "citation_path"),
        (opening, {"demand": "typo"}, "demand"),
        (opening, {"items": [f"{OWN}#item_lost", f"{OWN}#item_closed"]}, "items"),
        (opening, {"join": "nor"}, "join"),
        (opening, {"effect": "changes"}, "effect"),
        (opening, {"result": f"{OWN}#item_lost"}, "result"),
    ],
)
def test_a_wrong_field_is_named(make, by, field):
    row = make()
    row["answered_by"] |= by
    assert named(row) == f"answered_by.{field}"
    for path in ("somewhere", "us/somewhere"):
        assert named(make() | {"citation_path": path}) == "citation_path"


def test_two_items_with_one_rule_are_both_named():
    row = opening()
    first, second, third = row["answered_by"]["items"]
    row["answered_by"]["items"][third] = row["answered_by"]["items"][first]
    assert named(row) == f"answered_by.items {first} and {third}"


def test_an_end_beyond_the_text_is_no_place(monkeypatch):
    # The words up to the end of the text are the right ones, and so is their digest.
    row = by_digest(entry(SECOND))
    assert row["physical_end"] == len(LAW)
    for more, count in ((0, 1), (1, 0), (100, 0)):
        listed = json.dumps(row | {"physical_end": len(LAW) + more})
        monkeypatch.setattr(rr, "load", lambda: rr.parse(listed))
        assert len(rr.applying(CITATION, LAW)) == count


@pytest.mark.parametrize(
    "change",
    [
        {"physical_end": 0},
        {"physical_end": None},
        {"physical_end": 4.0},
        {"text_sha256": "0" * 16},
        {"text_sha256": None},
        {"text": OPENS},
    ],
)
def test_a_broken_digest_is_refused(change):
    row = by_digest(opening())
    assert rr.parse(json.dumps(row))
    with pytest.raises((ValueError, TypeError)):
        rr.parse(json.dumps(row | change))
    for field in ("physical_end", "text_sha256"):
        left_out = {name: value for name, value in row.items() if name != field}
        with pytest.raises((ValueError, KeyError)):
            rr.parse(json.dumps(left_out))


def test_the_entry_for_a_list_holds_every_question():
    questions = opening()["reviewer_must_verify"]
    assert len(questions) == 7 and "the other file" not in questions[0]
    for left_out in range(7):
        kept = questions[:left_out] + questions[left_out + 1 :]
        with pytest.raises(ValueError):
            rr.parse(json.dumps(opening() | {"reviewer_must_verify": kept}))


CLAUSE = "The fee is twice the cost."
WORDS = "the librarian finds that the reader visits at least 15 days a month"
VISITS = f"A reader qualifies if {WORDS}."
FACT = "visits_confirmed"
FINDING = {"demand": "finding", "fact": FACT, "words": WORDS}
NO_CALCULATION = {"demand": "no_calculation"}


def local_entry(law, text, by):
    row = entry(text, law, answered_by=by)
    row["reviewer_must_verify"] = answered_elsewhere.questions(row)
    return row


@pytest.fixture
def answers(monkeypatch):
    """Read the two demands and the notes from the whole check."""
    replay = pairs.replay_case

    def run(law, entries, rules, cases, edit=None, rows=False):
        lines = "\n".join(map(json.dumps, entries))
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        reports = []

        def read(made):
            payload = yaml.safe_load(made.candidate)
            for item in payload["inputs"]:
                if item["name"] == FACT:
                    item["description"] = WORDS.replace("visits at", "visits\n at")
            given = yaml.safe_load(made.tests)
            if edit:
                edit(payload, given)
            made = dataclasses.replace(
                made, candidate=yaml.safe_dump(payload), tests=yaml.safe_dump(given)
            )
            reports.append(replay(as_rows(made) if rows else made))
            return reports[-1]

        monkeypatch.setattr(pairs, "replay_case", read)
        pair_finding(law, rules, cases)
        (report,) = reports
        return report["issues"], used_entries(report)

    return run


def visits(answers, entries, law=VISITS, **options):
    rules = {"qualifies": FACT, "visit_limit": "15"}
    cases = [("2021", {FACT: yes}, {"qualifies": yes}) for yes in (True, False)]
    issues, notes = answers(law, entries, rules, cases, **options)
    return [issue for issue in issues if "source-stated boundary input" in issue], notes


@pytest.mark.parametrize("rows", [False, True])
def test_an_official_finds_the_number(answers, rows):
    row = local_entry(VISITS, "15", FINDING)
    (asked,), notes = visits(answers, [], rows=rows)
    assert "=15" in asked and not notes
    asked, (note,) = visits(answers, [by_digest(row)], rows=rows)
    assert not asked
    assert f"answered by the fact `{FACT}`, which an official finds" in note


@pytest.mark.parametrize(
    "missing",
    [
        "unique",
        "inside",
        "declared",
        "once",
        "type",
        "rule",
        "import",
        "description",
        "reads",
        "proof",
        "same_rule",
        "true",
        "false",
        "result",
        "boolean",
    ],
)
def test_the_file_needs_the_whole_finding_and_both_answers(
    answers, missing, monkeypatch
):
    law = VISITS
    if missing == "unique":
        law += f" Again {WORDS}."
    if missing == "inside":
        law += " The library waives a fine of more than 15 dollars."
    row = local_entry(law, "15", FINDING)
    row["physical_start"] = law.rindex("15") if missing == "inside" else law.index("15")

    if missing == "rule":
        # The declaration check stops a collision before the entry is read.
        # Present it at the entry itself so the boundary still asks for advice.
        shown = answered_elsewhere.shown

        def collision(row, text, payload, cases):
            reader, limit = payload["rules"]
            return shown(
                row, text, payload | {"rules": [reader, limit | {"name": FACT}]}, cases
            )

        monkeypatch.setattr(answered_elsewhere, "shown", collision)

    def edit(payload, cases):
        facts = payload["inputs"]
        reader = payload["rules"][0]
        if missing == "declared":
            facts.clear()
        elif missing == "once":
            facts.append(facts[0].copy())
        elif missing == "type":
            facts[0]["dtype"] = "Money"
        elif missing == "import":
            payload["imports"] = [f"{OTHER}#{FACT}"]
        elif missing == "description":
            facts[0]["description"] = WORDS[:-1]
        elif missing in ("reads", "same_rule"):
            reader["versions"][0]["formula"] = f"members.{FACT}"
            if missing == "same_rule":
                payload["rules"].append(
                    pairs._rule(
                        "reads_only",
                        [("2020-01-01", FACT, "A reader")],
                        True,
                        CITATION,
                        (),
                        CITATION,
                    )
                )
                for case in cases:
                    case["output"][f"{OWN}#reads_only"] = "holds"
        elif missing == "proof":
            reader["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = WORDS[:-1]
        elif missing in ("true", "false"):
            cases.pop(int(missing == "false"))
        elif missing == "result":
            cases[0]["output"] = {f"{OWN}#visit_limit": 15}
        elif missing == "boolean":
            cases[0]["input"][f"{OWN}#input.{FACT}"] = "true"

    (asked,), notes = visits(answers, [row], law, edit=edit)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "parameter" in asked and FACT in asked


CLAIM = "The twice-weekly reading group may use the hall."
OTHER_CLAIM = "The twice-weekly writing group may use the desk."


def clauses(answers, entries, law=CLAIM, formula="cost", **options):
    rules = {"fee": formula, "limit": "1 + 1"}
    cases = [("2021", {"cost": 4}, {"fee": 4})]
    issues, notes = answers(law, entries, rules, cases, **options)
    return [issue for issue in issues if "demonstrate formula branch" in issue], notes


def test_the_clause_gives_nothing_to_calculate(answers):
    row = local_entry(CLAIM, CLAIM, NO_CALCULATION)
    (asked,), notes = clauses(answers, [])
    assert CLAIM in asked and not notes
    asked, (note,) = clauses(answers, [by_digest(row)])
    assert not asked
    assert "answered by the clause, which gives this file nothing to calculate" in note


@pytest.mark.parametrize(
    "formula",
    [
        "cost + 1",
        "cost - 1",
        "cost * 3",
        "cost / 2",
        "cost % 2",
        "abs(cost)",
        "cost @",
        "older",
    ],
)
def test_every_version_quoting_the_clause_needs_a_readable_formula_without_a_calculation(
    answers, formula
):
    row = local_entry(CLAIM, CLAIM, NO_CALCULATION)
    if formula == "older":
        formula = [
            ("2019-01-01", "cost + 1", "reading group"),
            ("2020-01-01", "cost", CLAIM),
        ]
    (asked,), notes = clauses(answers, [row], formula=formula)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "without arithmetic or a function call" in asked


def test_the_other_clause_keeps_its_demand(answers):
    law = f"{CLAIM} {OTHER_CLAIM}"
    row = local_entry(law, CLAIM, NO_CALCULATION)
    before, _ = clauses(answers, [], law)
    after, (note,) = clauses(answers, [row], law)
    assert len(before) == 2 and after == [before[1]] and CLAIM in note


def test_the_cases_go_to_the_same_clauses(answers, monkeypatch):
    from axiom_encode.harness import source_completeness as sc

    law = f"{CLAIM} {CLAUSE}"
    row = local_entry(law, CLAIM, NO_CALCULATION)
    rules = {
        "visits": [("2020-01-01", "cost", CLAIM)],
        "fee": [("2020-01-01", "2 * cost", CLAUSE)],
    }
    cases = [("2021", {"cost": 4}, {"visits": 4, "fee": 8})]
    assign = sc._unwitnessed_formula_branches
    shared = []

    def record(branches, **kwargs):
        shared.append([(b.start, b.end) for b in branches])
        return assign(branches, **kwargs)

    monkeypatch.setattr(sc, "_unwitnessed_formula_branches", record)
    before, _ = answers(law, [], rules, cases)
    after, (note,) = answers(law, [row], rules, cases)
    assert len(shared) == 2 and len(shared[0]) == 2 and shared[0] == shared[1]
    assert CLAIM in note
    assert (
        [i for i in before if "formula branch" in i and CLAIM not in i]
        == [i for i in after if "formula branch" in i]
        == []
    )


@pytest.mark.parametrize("by", [NO_CALCULATION, FINDING])
def test_a_character_outside_the_place_changes_nothing(answers, by):
    law, text, read = (
        (CLAIM, CLAIM, clauses) if by == NO_CALCULATION else (VISITS, "15", visits)
    )
    row = local_entry(law, text, by)
    before = read(answers, [])
    for change in (
        {"physical_start": row["physical_start"] + 1},
        {"text": text[:-1]},
        {"text": text[:-1] + "x"},
    ):
        assert read(answers, [row | change]) == before


def test_one_finding_leaves_the_other_numbers(answers):
    law = (
        VISITS[:-1]
        + " and pays more than $30. The library waives a fine of more than 15 dollars."
    )
    row = local_entry(law, "15", FINDING)
    (asked,), (note,) = visits(answers, [row], law)
    assert "=30" in asked and "=15" in asked and FACT in note


@pytest.mark.parametrize("by", [NO_CALCULATION, FINDING])
def test_the_entry_names_only_its_fields(by):
    row = local_entry(VISITS, "15", by)
    for key in by:
        missing = {k: v for k, v in by.items() if k != key}
        for changed in (missing, by | {key: ""}):
            assert named(row | {"answered_by": changed}) == f"answered_by.{key}"
    assert named(row | {"answered_by": by | {"other": 1}}) == "answered_by.other"


def test_a_condition_and_a_clause_begin_at_the_same_letter():
    law = "A reader qualifies if the town has picked the twice-weekly story."
    rows = [entry(law, law), local_entry(law, law, NO_CALCULATION)]
    assert list(rr.parse("\n".join(map(json.dumps, rows)))) == rows


@pytest.mark.parametrize("by", [NO_CALCULATION, FINDING])
def test_the_reviewer_has_every_question_about_this_place(by):
    row = local_entry(VISITS, "15", by)
    questions = row["reviewer_must_verify"]
    written = answered_elsewhere._WRITTEN.format(other="")
    days = answered_elsewhere._DAYS
    left = answered_elsewhere._LEFT_OUT
    results = answered_elsewhere._RESULTS
    if by == NO_CALCULATION:
        expected = [
            written,
            "Read the whole page first, with its headings, tables, notes and examples. Does this"
            " clause, alone or together with another place on the page, tell somebody to work out"
            " an amount, a number, a share, a date or a rounding? Leaving something out of a total,"
            " adding it or taking a share of it is working out. Then the entry is wrong, unless"
            " only an official does it, inside a finding that the file asks for as a yes or no."
            " Say in one sentence what the clause does instead.",
            "Which rules of the file quote words of this clause, and what does each of them do?"
            " If none does, why does nothing of it belong in the file? Does one give an amount,"
            " or compare an amount, a share or a count, that somebody has to work out first?"
            " Then its fact says so in its description, and names the page that tells how."
            " Does a rule that doesn't quote the clause work out something that belongs to it?",
            "Write out every condition, person and period in the clause, and beside each the"
            " file's own rule or fact for it. For each number, also one in words such as twice"
            " or half: what does the file give just below, at and above it? Take each result"
            " that the clause governs and work it out with all of these conditions met, with"
            " each one alone met and with each one alone missing. Is each one right? Does one"
            " turn on anything that the page doesn't name?"
            + left.format(these="the clause"),
            days.format(this="the clause's conditions met"),
        ]
    else:
        expected = [
            written,
            "Who makes this finding, about whom and for which time? Quote the words. Does this"
            " person's or office's yes settle the number, so that nobody else states a figure?"
            " If the household, an employer or another page states it, the entry is wrong.",
            "Does the fact visits_confirmed ask for the whole finding: the same number with its unit,"
            " the same person, the same period, and who finds it? Does yes mean that the"
            " finding was made?",
            "Does the file ask anywhere for the figure itself, or compare a stated figure"
            " with this number? Then the entry doesn't fit the file.",
            results + " Work it out for every combination of the finding with the other"
            " conditions on the page. Is each one right? Does one turn on anything that the"
            " page doesn't name? What do the page's own words say"
            " when nobody has made the finding yet, and what does the file give then?"
            + left.format(these="the finding"),
            "Which rules read the fact, also through a rule that hands it on, and what does"
            " each do with it? Is each of them right by itself, also where the last result"
            " doesn't show it? Does one that should read it not do so?",
            days.format(this="the finding made"),
        ]
    assert questions == expected
    for i in range(len(expected)):
        with pytest.raises(ValueError, match="reviewer_must_verify"):
            rr.parse(
                json.dumps(
                    row | {"reviewer_must_verify": questions[:i] + questions[i + 1 :]}
                )
            )


def test_both_entries_count_among_definitions(answers):
    law = (
        "mover means a reader who lives elsewhere now.\nstayer means any other. "
        + CLAIM
        + " "
        + VISITS
    )
    rows = [local_entry(law, CLAIM, NO_CALCULATION), local_entry(law, "15", FINDING)]
    assert all(answered_elsewhere.in_definitions(row, law) for row in rows)
    assert len(visits(answers, rows, law)[1]) == 2


@pytest.mark.parametrize("bare", [True, False])
def test_the_entry_uses_the_page_words_at_the_printed_offsets(answers, bare):
    law = (
        "1\nA person is entitled if—\na\nthe person visits twice a week."
        if bare
        else "The twice-weekly reading group " + "with a card " * 40 + "may enter."
    )

    def edit(payload, cases):
        if bare:
            payload["rules"][0]["source"] = "7 USC 9999(a)(1), 7 USC 9999(a)(1)(a)"

    (asked,), _ = clauses(answers, [], law, edit=edit)
    start, end = map(int, re.search(r"characters (\d+):(\d+)", asked).groups())
    text = law[start:end]
    assert "\na\n" in text if bare else len(text) > 360
    assert " ".join(text.split()) not in asked
    row = local_entry(law, text, NO_CALCULATION)
    asked, (note,) = clauses(answers, [row], law, edit=edit)
    assert not asked and text in note


def test_a_missing_formula_output_gets_no_note(answers):
    law = CLAIM + " " + OTHER_CLAIM
    row = local_entry(law, CLAIM, NO_CALCULATION)
    rules = {"fee": [("2020-01-01", "cost", OTHER_CLAIM)]}
    issues, notes = answers(law, [row], rules, [("2021", {"cost": 4}, {"fee": 4})])
    assert any("formula-output" in issue and "clause 1" in issue for issue in issues)
    assert not notes


def test_the_fact_can_be_a_judgment_and_an_unreadable_case_is_passed_over(answers):
    def edit(payload, cases):
        payload["inputs"][0]["dtype"] = "Judgment"
        cases.insert(0, cases[0] | {"input": {}, "name": "unknown"})

    row = local_entry(VISITS, "15", FINDING)
    asked, (note,) = visits(answers, [row], edit=edit)
    assert not asked and FACT in note


def test_overlapping_copies_do_not_name_one_finding():
    words = "15 days in 15"
    law = "The librarian confirms 15 days in 15 days in 15 weeks."
    row = local_entry(law, "15", FINDING | {"words": words})
    rule = pairs._rule(
        "qualifies", [("2020-01-01", FACT, law)], True, CITATION, (), CITATION
    )
    file = {"rules": [rule], "inputs": [facts(FACT)[0] | {"description": words}]}
    cases = written(
        [("2021", {FACT: yes}, {"qualifies": yes}) for yes in (True, False)]
    )
    assert not counts(row, law, file, cases)


def test_comparisons_and_conditions_leave_nothing_to_calculate():
    row = local_entry(CLAIM, CLAIM, NO_CALCULATION)
    formula = "if (cost >= 1 and not waived) or paid: cost else: 0"
    rule = pairs._rule(
        "fee", [("2020-01-01", formula, CLAIM)], 4, CITATION, (), CITATION
    )
    assert counts(row, CLAIM, {"rules": [rule]}, [])


def test_a_derived_relation_quoting_the_clause_must_not_calculate(answers):
    row = local_entry(CLAIM, CLAIM, NO_CALCULATION)

    def relation(payload, cases):
        payload["rules"][1]["kind"] = "derived_relation"

    (asked,), notes = clauses(answers, [row], edit=relation)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "`derived_relation`" in asked

    def plain(payload, cases):
        relation(payload, cases)
        payload["rules"][1]["versions"][0]["formula"] = "cost"

    asked, (note,) = clauses(answers, [row], edit=plain)
    assert not asked and CLAIM in note


def test_a_rule_quoting_the_clause_needs_dated_versions(answers):
    row = local_entry(CLAIM, CLAIM, NO_CALCULATION)

    def beside(payload, cases):
        payload["rules"][0]["formula"] = "cost"

    (asked,), notes = clauses(answers, [row], edit=beside)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "formulas in dated versions" in asked
    asked, (note,) = clauses(answers, [row])
    assert not asked and CLAIM in note


@pytest.mark.parametrize("split", [False, True])
def test_the_same_rule_must_give_different_results_for_the_finding(answers, split):
    row = local_entry(VISITS, "15", FINDING)

    def edit(payload, cases):
        if split:
            reader = payload["rules"][0]
            payload["rules"].append(reader | {"name": "eligible"})
            cases[1]["output"] = {f"{OWN}#eligible": "not_holds"}
        else:
            cases[1]["output"] = cases[0]["output"].copy()

    (asked,), notes = visits(answers, [row], edit=edit)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "different results for the same rule" in asked


def test_the_rule_reading_the_finding_can_give_an_amount(answers):
    row = local_entry(VISITS, "15", FINDING)

    def amount(payload, cases):
        reader = payload["rules"][0]
        reader["dtype"] = "Money"
        reader["versions"][0]["formula"] = f"if {FACT}: 4 else: 0"
        for case, value in zip(cases, (4, 0)):
            case["output"][f"{OWN}#qualifies"] = value

    asked, (note,) = visits(answers, [row], edit=amount)
    assert not asked and FACT in note


@pytest.mark.parametrize(
    "run,law,text,by",
    [(clauses, CLAIM, CLAIM, NO_CALCULATION), (visits, VISITS, "15", FINDING)],
)
def test_proof_words_of_every_nonparameter_rule_belong_under_excerpt(
    answers, run, law, text, by
):
    row = local_entry(law, text, by)

    def quoted(payload, cases):
        extra = pairs._rule(
            "other", [("2020-01-01", "1", law)], 1, CITATION, (), CITATION
        )
        source = extra["metadata"]["proof"]["atoms"][0]["source"]
        source["quote"] = source.pop("excerpt")
        payload["rules"].append(extra)

    (asked,), notes = run(answers, [row], edit=quoted)
    assert not notes and asked.endswith(answered_elsewhere.steps(row))
    assert "`excerpt`, never `quote`" in asked

    def parameter(payload, cases):
        quoted(payload, cases)
        payload["rules"][-1]["kind"] = "parameter"

    asked, (note,) = run(answers, [row], edit=parameter)
    assert not asked and text in note
