"""The reviewed entries for the SNAP files of January 2027, each with a small file.

The texts are the stored ones. The rules, facts and cases are made up for these tests.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

EVIDENCE = "docs/review-evidence/reviewed-readings/snap-"
PAGES = {
    page["citation_path"]: page
    for page in map(
        json.loads,
        (Path(__file__).parent / "fixtures/snap_january_entries/texts.jsonl")
        .read_text("utf8")
        .splitlines(),
    )
}
CFR, USC = "us/regulation/7/273", "us/statute/7/2015/o"
BARRED, STUDENT, EXEMPT = f"{CFR}/2/j/2/vii", f"{CFR}/5/a", f"{CFR}/5/b"
LIMITS, STANDARDS = (f"us/guidance/usda/fns/snap-fy2027-cola/page-{n}" for n in (2, 3))
MONTHS, FREED, DUTIES = f"{USC}/2", f"{USC}/3", f"{CFR}/7/a/1"
# This row has an edition in its address. The one without it has the same words.
WORK = f"{CFR}/7/b/1--edition-2026-04"
ALLOTMENT, SAVINGS, INCOME, NET = (
    f"{CFR}/{end}" for end in ("10/e/2/ii", "8/b", "9/a", "10/e/1")
)
# Each place: its text, the first character of its entry, and the paragraph that a rule
# for it cites.
PLACES = {
    "who is never categorically eligible": (BARRED, 0, "§ 273.2(j)(2)(vii)"),
    "student at half time": (STUDENT, 58, "7 CFR 273.5(a)"),
    "student with an exemption": (STUDENT, 19, "7 CFR 273.5(a)"),
    "older child": (EXEMPT, 2468, "7 CFR 273.5(b)(9)"),
    "one older or disabled member": (LIMITS, 547, "USDA, page 2"),
    "months without enough work": (MONTHS, 0, "7 USC 2015(o)(2)"),
    "whom the time limit leaves out": (FREED, 0, "7 USC 2015(o)(3)"),
    "pupil at half time": (WORK, 3256, "7 CFR 273.7(b)(1)(viii)"),
    "college at half time": (WORK, 3373, "7 CFR 273.7(b)(1)(viii)"),
    "below half time": (WORK, 3625, "7 CFR 273.7(b)(1)(viii)"),
    "wage of a suitable job": (DUTIES, 1152, "7 CFR 273.7(a)(1)(vi)"),
    "minimum benefit": (ALLOTMENT, 1176, "7 CFR 273.10(e)(2)(ii)(C)"),
    "way of rounding": (ALLOTMENT, 399, "7 CFR 273.10(e)(2)(ii)"),
    "savings each October": (SAVINGS, 530, "7 CFR 273.8(b)(1)"),
    "gross, 48 States": (INCOME, 943, "7 CFR 273.9(a)(1)(i)"),
    "gross, Alaska": (INCOME, 1186, "7 CFR 273.9(a)(1)(ii)"),
    "gross, Hawaii": (INCOME, 1307, "7 CFR 273.9(a)(1)(iii)"),
    "gross, each year": (INCOME, 2180, "7 CFR 273.9(a)(3)(i)"),
    "gross, above eight": (INCOME, 2347, "7 CFR 273.9(a)(3)(i)"),
    "net, each year": (INCOME, 2541, "7 CFR 273.9(a)(3)(ii)"),
    "net, above eight": (INCOME, 2702, "7 CFR 273.9(a)(3)(ii)"),
    "medical costs": (NET, 1127, "7 CFR 273.10(e)(1)(i)(D)"),
    "care costs": (NET, 1180, "7 CFR 273.10(e)(1)(i)(E)"),
    "homeless deduction": (NET, 1542, "7 CFR 273.10(e)(1)(i)(G)"),
    "what is left of shelter costs": (NET, 1918, "7 CFR 273.10(e)(1)(i)(H)"),
    "from the excess to the deduction": (NET, 2056, "7 CFR 273.10(e)(1)(i)(H)"),
    "household without a cap": (NET, 2416, "7 CFR 273.10(e)(1)(i)(I)"),
}
# The questions of January's files that the entries stand for, as these files name them.
SCHOOL = "member_is_in_any_school_or_training_at_least_half_time"
OLDER = "snap_household_has_elderly_or_disabled_member"
QUESTIONS = {
    "student at half time": "enrolled_at_least_half_time",
    "older child": (
        "responsible_for_care_of_dependent_household_member_age_six_to_under_twelve"
    ),
    "one older or disabled member": OLDER,
    "months without enough work": "snap_abawd_countable_months_in_three_year_period",
    "pupil at half time": SCHOOL,
    "college at half time": SCHOOL,
    "below half time": (
        "member_graduated_left_school_or_does_not_intend_to_register_for_next_term"
    ),
    "wage of a suitable job": "member_refused_suitable_job_without_good_reason",
    "way of rounding": "state_agency_rounds_thirty_percent_net_income_up",
    "medical costs": "household_medical_expenses",
    "care costs": "household_dependent_care_expenses",
    "homeless deduction": "household_takes_homeless_shelter_deduction",
    "what is left of shelter costs": "household_shelter_costs",
    "from the excess to the deduction": "household_shelter_costs",
    "household without a cap": OLDER,
}
# The seven entries on the income limits: the table of page 3, its columns, and whether the
# entry holds the amount for each additional member too.
GROSS = "Gross Monthly Income Eligibility Standards (130 Percent of Poverty Level)"
POOR = "Net Monthly Income Eligibility Standards (100 Percent of Poverty Level)"
AREAS = ("48_states_dc", "alaska", "hawaii")
COLUMNS = {
    "gross, 48 States": (GROSS, AREAS[:1], False),
    "gross, Alaska": (GROSS, AREAS[1:2], False),
    "gross, Hawaii": (GROSS, AREAS[2:], False),
    "gross, each year": (GROSS, AREAS, False),
    "gross, above eight": (GROSS, AREAS, True),
    "net, each year": (POOR, AREAS, False),
    "net, above eight": (POOR, AREAS, True),
}
HALF = "student_enrolled_at_least_half_time"
TRADE = "student_enrolled_in_trade_school_requiring_high_school_diploma"
COLLEGE = "student_enrolled_in_regular_college_curriculum"


def entries():
    return tuple(r for r in rr.load() if r["review_evidence"].startswith(EVIDENCE))


def entry(place):
    (row,) = (
        r
        for r in entries()
        if (r["citation_path"], r["physical_start"]) == PLACES[place][:2]
    )
    return row


def sentence(row):
    """The whole sentence, or list item, that holds the words of the entry."""
    text, start = PAGES[row["citation_path"]]["text"], row["physical_start"]
    first = max(text.rfind(mark, 0, start) + 2 for mark in (". ", "\n\n", ") "))
    ends = (text.find(mark, start + len(row["text"]) - 1) for mark in (".", "\n"))
    return text[first if first > 1 else 0 : min(e for e in ends if e > 0) + 1].strip()


class File:
    """A made-up file for one text, with its cases."""

    def __init__(self, place):
        self.cite, _start, self.source = PLACES[place]
        self.rules, self.cases, self.facts, self.imports = [], [], {}, []
        self.own = "us:made-up"

    def rule(self, name, formula, *quotes, judgment=True, source=None, imports=()):
        atoms = [
            {
                "path": "versions[0].formula",
                "kind": "formula",
                "source": {"corpus_citation_path": cite or self.cite, "excerpt": words},
            }
            for cite, words in quotes
        ]
        for target in imports:
            self.imports.append(target)
            read = {"target": target, "output": target.partition("#")[2]}
            read["hash"] = "sha256:" + "0" * 64
            atoms.append(
                {"path": "versions[0].formula", "kind": "import", "import": read}
            )
        self.rules.append(
            {
                "name": name,
                "kind": "derived",
                "dtype": "Judgment" if judgment else "Money",
                "entity": "Household",
                "period": "Month",
                "source": source or self.source,
                "metadata": {"proof": {"atoms": atoms}},
                "versions": [{"effective_from": "2026-10-01", "formula": formula}],
            }
        )

    def case(self, facts, results, **elsewhere):
        def said(value):
            return ("not_holds", "holds")[value] if isinstance(value, bool) else value

        self.facts |= facts
        given = {f"{self.own}#input.{name}": value for name, value in facts.items()}
        given |= elsewhere
        stated = {f"{self.own}#{name}": said(v) for name, v in results.items()}
        name = f"case {len(self.cases)}"
        self.cases.append(
            {"name": name, "period": "2026-10", "input": given, "output": stated}
        )

    def payload(self):
        kinds = {bool: "Judgment", int: "Money"}
        return {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": self.cite}},
            "imports": self.imports,
            "inputs": [
                {
                    "name": name,
                    "dtype": kinds[type(value)],
                    "entity": "Household",
                    "period": "Month",
                }
                for name, value in self.facts.items()
            ],
            "rules": self.rules,
        }


def module(cite):
    """The address of the file for a stored text."""
    words = cite.replace("us/regulation/7/", "us/regulations/7-cfr/")
    words = words.replace("us/statute/", "us/statutes/")
    return words.replace("us/guidance/", "us/policies/").replace("us/", "us:", 1)


def one_fact(place, row):
    """One rule reads the facts that the entry names, and two cases switch them."""
    made, facts = File(place), ["_".join(words) for words in row["operand_words"]]
    made.rule("outcome", " or ".join(facts), (None, sentence(row)))
    for met in (True, False):
        made.case(dict.fromkeys(facts, met), {"outcome": met})
    return made


def used_months(place, row, *, counted=True, read=True):
    """One rule says that the three months are used up, and the result reads it.

    The result also reads the exceptions of another file, as the January file does.
    """
    made, months = File(place), QUESTIONS[place]
    opens, excepted = (None, row["text"]), "snap_member_abawd_exception_applies"
    target = f"{module(FREED)}#{excepted}"
    made.rule("months_allowed", "3", opens)
    made.rules[0] |= {"kind": "parameter", "dtype": "Count"}
    formula = f"{months} >= months_allowed" if counted else "not works_enough"
    made.rule("months_are_used_up", formula, opens)
    formula = f"works_enough or {excepted}" + " or not months_are_used_up" * read
    made.rule("may_take_part", formula, opens, imports=[target])
    for used, works in ((0, False), (2, False), (3, False), (3, True)):
        up = used >= 3 if counted else not works
        can = works or (read and not up)
        results = {"months_are_used_up": up, "may_take_part": can}
        made.case({months: used, "works_enough": works}, results, **{target: False})
    return made


def two_ways(place, row):
    """The State's choice switches between the two ways of rounding 30 percent."""
    made, up = File(place), "state_rounds_thirty_percent_up"
    text = PAGES[made.cite]["text"]
    made.rule("share", "0.30", (None, text[: text.index(" If 30 percent")]))
    made.rules[0] |= {"kind": "parameter", "dtype": "Rate"}
    formula = f"if {up}: ceil(net_income * share) else: net_income * share"
    made.rule("share_of_income", formula, (None, sentence(row)), judgment=False)
    for income in (100, 101, 102):
        for choice in (True, False):
            due = math.ceil(income * 0.3) if choice else income * 3 / 10
            made.case({up: choice, "net_income": income}, {"share_of_income": due})
    return made


def list_of_items(place, row):
    """A rule for each item, one for their join, and the result."""
    made, by = File(place), row["answered_by"]
    made.own = module(made.cite)
    names = {mark: name.partition("#")[2] for mark, name in by["items"].items()}
    text, lowers = PAGES[made.cite]["text"], by["effect"] == "lowers"
    for mark, name in names.items():
        (item,) = (part for part in text.split("\n\n") if part.startswith(mark))
        made.rule(name, f"fact_{name}", (None, item), source=f"{made.source}{mark}")
    opens = (None, row["text"])
    made.rule("one_item_is_met", " or ".join(names.values()), opens)
    result = by["result"].partition("#")[2]
    formula = "everything_else_fits and not one_item_is_met"
    made.rule(result, formula if lowers else "one_item_is_met", opens)
    count = len(names)
    for met in ([], *([n] for n in range(count)), range(count)):
        held = {name: n in met for n, name in enumerate(names.values())}
        facts = {f"fact_{name}": value for name, value in held.items()}
        if lowers:
            facts["everything_else_fits"] = True
        results = held | {"one_item_is_met": bool(met), result: bool(met) != lowers}
        made.case(facts, results)
    return made


def dollars(printed):
    return float(printed.replace("$", "").replace(",", ""))


def printed_amounts(place, row):
    """One rule hands each printed amount on, and the cases state all of them."""
    made, by = File(place), row["answered_by"]
    made.own, page = module(made.cite), module(by["citation_path"])
    outputs = by["outputs"]
    for name, output in outputs.items():
        quotes = [(None, row["text"]), (by["citation_path"], output["words"])]
        target = f"{page}#{name}"
        made.rule(f"{name}_here", name, *quotes, judgment=False, imports=[target])
    sizes = {name: output["amounts"] for name, output in outputs.items()}
    if isinstance(next(iter(sizes.values())), list):
        ((name, amounts),) = sizes.items()
        for count, amount in enumerate(amounts):
            made.case({"household_size": count + 1}, {f"{name}_here": dollars(amount)})
        return made
    last = len(next(iter(sizes.values())))
    above = 2 if "more" in next(iter(outputs.values())) else 0
    for size in range(1, last + above + 1):
        made.case(
            {"household_size": size},
            {
                f"{name}_here": dollars(o["amounts"][str(min(size, last))])
                + (dollars(o["more"]) * (size - last) if size > last else 0)
                for name, o in outputs.items()
            },
        )
    return made


def student(place, row, *, half=True, school=True):
    """Half-time enrollment and the kind of school are this file's own conditions."""
    made, by = File(place), row["answered_by"]
    made.own = module(made.cite)
    target = f"{module(by['citation_path'])}#{by['output']}"
    text = PAGES[made.cite]["text"]
    if school:
        kind = text[text.index("An individual is considered") :]
        made.rule("enrolled_in_higher_education", f"{TRADE} or {COLLEGE}", (None, kind))
    terms = [HALF] * half + ["enrolled_in_higher_education"] * school
    formula = " and ".join([*terms, f"not {by['output']}"])
    made.rule("student_is_barred", formula, (None, row["text"]), imports=[target])
    facts = [HALF] * half + [TRADE, COLLEGE] * school
    for met in ((HALF, COLLEGE), (HALF, TRADE), (HALF,), (COLLEGE,), ()):
        given = {name: name in met for name in facts}
        higher = not school or given[TRADE] or given[COLLEGE]
        results = {"enrolled_in_higher_education": higher} if school else {}
        results["student_is_barred"] = (not half or given[HALF]) and higher
        made.case(given, results, **{target: False})
    return made


def made_for(place):
    row = entry(place)
    by = row.get("answered_by", {}).get("demand")
    builders = {"opening": list_of_items, "printed": printed_amounts, "pair": student}
    own = {"way of rounding": two_ways, "months without enough work": used_months}
    return builders.get(by, own.get(place, one_fact))(place, row)


def asked(monkeypatch, made, rows, text=None):
    """What the check still asks for, and its notes on used entries."""
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: tuple(rows))
        issues = sc.analyze_complete_source_unit(
            json.dumps(made.payload()),
            text or PAGES[made.cite]["text"],
            corpus_citation_path=made.cite,
            test_cases=made.cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    found, notes = Counter(), []
    for issue in issues:
        kind, words = issue.check.rpartition("/")[2], str(issue)
        if kind == "answered-elsewhere":
            notes.append(words)
        elif kind == "value-unnamed":
            found[kind, re.search(r"numeric value (\S+) has no", words)[1]] += 1
        elif kind == "boundary-unexercised":
            missing = re.search(r"missing: (.*?)\. Boundary details", words)[1]
            found.update((kind, limit) for limit in missing.split(", "))
        elif kind == "exception-pair-missing":
            clauses = re.findall(r"\[\w+\]: `([^`]{0,40})", words)
            found.update((kind, clause) for clause in clauses)
        elif kind == "formula-branch-unwitnessed":
            place = re.search(r"computation \(characters (\d+:\d+)\)", words)
            found[kind, place[1] if place else words] += 1
        elif kind == "rounding-formula-absent":
            found[
                kind, re.search(r"rounding rule at (?:paragraph )?(\S+)", words)[1]
            ] += 1
        else:
            # Behind the place stands only advice, which can change with other rules.
            found[kind, words.partition(" has no ")[0]] += 1
    return found, notes


CLAUSE, LIMIT, NUMBER, PAIR = (
    "formula-branch-unwitnessed",
    "boundary-unexercised",
    "value-unnamed",
    "exception-pair-missing",
)
ROUNDING = "rounding-formula-absent"
ABOVE = "For households greater than eight person"
EXCESS = "If there is excess shelter cost, compute"
# What each entry settles in its small file, and nothing else.
OWN = {
    "who is never categorically eligible": {
        (PAIR, "(vii) Under no circumstances shall any h")
    },
    "student at half time": {(NUMBER, "0.5"), (LIMIT, "(a)=0.5")},
    "student with an exemption": {(PAIR, "An individual who is enrolled at least h")},
    "older child": {(LIMIT, "(9)=12")},
    "one older or disabled member": {(LIMIT, "source unit=1")},
    "months without enough work": {(PAIR, "Subject to the other provisions of this ")},
    "whom the time limit leaves out": {
        (PAIR, "Paragraph (2) shall not apply to an indi")
    },
    # Three places of (viii) print it, and each entry takes one of them.
    "pupil at half time": {(LIMIT, "(viii)=0.5")},
    "college at half time": {(LIMIT, "(viii)=0.5")},
    "below half time": {(LIMIT, "(viii)=0.5")},
    "wage of a suitable job": {(NUMBER, "0.8"), (CLAUSE, "928:1325")},
    "minimum benefit": {
        (CLAUSE, "1176:1294"),
        (ROUNDING, "(C)"),
    },
    "way of rounding": {(CLAUSE, "308:425")},
    "savings each October": {(ROUNDING, "(1)")},
    "gross, 48 States": {(CLAUSE, "939:1179")},
    "gross, Alaska": {(CLAUSE, "1181:1299")},
    "gross, Hawaii": {(CLAUSE, "1301:1420")},
    "gross, each year": {(CLAUSE, "2176:2346")},
    "gross, above eight": {(CLAUSE, "2347:2534"), (PAIR, ABOVE)},
    "net, each year": {(CLAUSE, "2536:2701")},
    "net, above eight": {
        (CLAUSE, "2702:2862"),
        (PAIR, ABOVE),
        (LIMIT, "(i) formula clause 19=8"),
    },
    "medical costs": {(PAIR, "If so, subtract that portion which excee")},
    "care costs": {(PAIR, "(E) Subtract allowable monthly dependent")},
    "homeless deduction": {(PAIR, "(G) Subtract the homeless shelter deduct")},
    # Both sentences name the shelter costs. The one pair of cases fits this sentence
    # before, and with the entry it's free for the next one.
    "what is left of shelter costs": {(PAIR, EXCESS)},
    "from the excess to the deduction": {(PAIR, EXCESS)},
    "household without a cap": {(PAIR, "Households not subject to a capped shelt")},
}
# A number is named once for each paragraph. Without the one in this sentence, the check
# names the same number in the sentence on the gross limits.
NAMED_INSTEAD = {"net, above eight": {(LIMIT, "(i) formula clause 17=8")}}


def test_the_entries_and_their_evidence():
    rows = entries()
    places = [(r["citation_path"], r["physical_start"]) for r in rows]
    assert sorted(places) == sorted(place[:2] for place in PLACES.values())
    for row in rows:
        held, start = PAGES[row["citation_path"]], row["physical_start"]
        assert held["sha256"] == row["source_text_sha256"]
        assert held["sha256"] == rr.text_sha256(held["text"])
        assert held["text"].startswith(row["text"], start)
        page = (rr.ROOT / row["review_evidence"]).read_text("utf8")
        heading = f": characters {start}–{start + len(row['text'])}\n\nReader: "
        assert page.count(heading) == 1 and held["sha256"] in page
        said = page.split(heading)[1].split("\n")[0]
        assert said.startswith("GPT-6.3 Astra (") and " Finding: " in said


def test_each_entry_belongs_to_one_text():
    for row in entries():
        cite = row["citation_path"]
        text = PAGES[cite]["text"]
        assert row in rr.lookup(cite, text)
        plain, edition, _ = cite.partition("--edition-")
        same_law = plain if edition else f"{cite}--edition-2026-04"
        assert row not in (*rr.lookup(f"{cite}/1", text), *rr.lookup(same_law, text))
        for other in [text[:-1], *(PAGES[c]["text"] for c in PAGES if c != cite)]:
            assert row not in rr.lookup(cite, other)


def test_each_entry_names_the_question_that_it_stands_for():
    named = {place: entry(place).get("operand_words") for place in PLACES}
    assert {place for place, words in named.items() if words} == QUESTIONS.keys()
    for place, question in QUESTIONS.items():
        fitting = {q for q in QUESTIONS.values() if rr.fits(q, named[place])}
        assert fitting == {question}
    pairs = [row["pair"] for row in entries() if "pair" in row]
    assert len(pairs) == 7 and {pair["effect"] for pair in pairs} == {"raises"}


@pytest.mark.parametrize("place", COLUMNS)
def test_the_income_limits_stand_in_their_row_and_column(place):
    """Each amount, the quoted table and the year are read from the stored page."""
    (table, areas, above), text = COLUMNS[place], PAGES[STANDARDS]["text"]
    printed = text[text.index(table) :]
    line = r" (?:\d|Each additional member)" + r" \$[\d,]+" * 3
    words = re.match(r".*? Alaska Hawaii" + f"(?:{line}){{9}}", printed)[0]
    head = " Household Size 48 States, D.C., Guam, Virgin Islands Alaska Hawaii 1 $"
    assert text.count(table) == 1 and words.startswith(table + head)
    lines = [re.findall(r"\$[\d,]+", each) for each in re.findall(line, words)]
    kind, output = ("gross", "130") if table == GROSS else ("net", "100"), {}
    for area in areas:
        column = [amounts[AREAS.index(area)] for amounts in lines]
        name = f"snap_{kind[0]}_income_limit_{kind[1]}_percent_fpl_{area}"
        output[name] = {
            "words": words,
            "by": "household_size",
            "amounts": {str(size): column[size - 1] for size in range(1, 9)},
        } | ({"more": column[8]} if above else {})
    assert " OCTOBER 1, 2026, TO SEPTEMBER 30, 2027 " in text[: text.index(table)]
    assert entry(place)["answered_by"] == {
        "demand": "printed",
        "citation_path": STANDARDS,
        "outputs": output,
        "from": "2026-10-01",
        "to": "2027-09-30",
    }


@pytest.mark.parametrize("place", PLACES)
def test_an_entry_settles_its_own_demand_and_no_other_one(monkeypatch, place):
    made = made_for(place)
    before, _notes = asked(monkeypatch, made, [])
    after, notes = asked(monkeypatch, made, [entry(place)])
    assert before - after == Counter(OWN[place])
    assert after - before == Counter(NAMED_INSTEAD.get(place, ()))
    assert len(notes) == ("answered_by" in entry(place))


@pytest.mark.parametrize("place", PLACES)
def test_an_entry_needs_the_file_to_show_it(monkeypatch, place):
    """It settles nothing with one case, or if the file doesn't import the answer."""
    made = made_for(place)
    if place == "student with an exemption":
        made.imports.clear()
    else:
        del made.cases[1:]
    before, _notes = asked(monkeypatch, made, [])
    after, notes = asked(monkeypatch, made, [entry(place)])
    # A finding can come twice here, once with the advice on how to meet the entry.
    assert before.keys() == after.keys() and notes == []
    assert OWN[place] & before.keys()


@pytest.mark.parametrize(
    "place",
    ["student with an exemption", "whom the time limit leaves out", "minimum benefit"],
)
def test_an_import_of_a_whole_file_keeps_the_demand(monkeypatch, place):
    made = made_for(place)
    made.imports.append(module(WORK))
    found, notes = asked(monkeypatch, made, [entry(place)])
    assert notes == [] and OWN[place] <= found.keys()


def test_used_months_have_to_be_counted(monkeypatch):
    """A rule that reads work alone and ignores the month count leaves the demand open."""
    place = "months without enough work"
    row = entry(place)
    found, _notes = asked(monkeypatch, used_months(place, row, counted=False), [row])
    assert OWN[place] <= found.keys()


def test_whether_used_months_keep_a_person_out_is_for_the_reviewer(monkeypatch):
    """The entry settles the demand on used months, and no other one.

    What the result does with that rule stands under "not examined" and in the last
    question.
    """
    place = "months without enough work"
    row = entry(place)
    made = used_months(place, row, read=False)
    before, _notes = asked(monkeypatch, made, [])
    after, _notes = asked(monkeypatch, made, [row])
    assert before - after == Counter(OWN[place]) and not OWN[place] & after.keys()
    assert "whether that rule keeps the person out" in row["not_examined"][0]
    last = row["reviewer_must_verify"][-1]
    assert "who can take part this month? Which rule hands the used months on" in last


def test_half_time_and_the_kind_of_school_stay_demanded(monkeypatch):
    """The entry for the exemption stands only for the words behind "unless"."""
    both = [entry("student at half time"), entry("student with an exemption")]
    place, row = "student with an exemption", both[1]
    found, notes = asked(monkeypatch, student(place, row), both)
    assert not found and len(notes) == 1
    found, _notes = asked(monkeypatch, student(place, row, half=False), both)
    assert set(found) == {(NUMBER, "0.5"), (LIMIT, "(a)=0.5")}
    found, _notes = asked(monkeypatch, student(place, row, school=False), both)
    # Each of the two conditions is named by its first 40 characters.
    text = PAGES[STUDENT]["text"]
    first, second = (m.start() for m in re.finditer("if the individual is", text))
    assert set(found) == {
        (PAIR, text[first : first + 40]),
        (PAIR, text[second : second + 40]),
    }
