"""Records of pages whose printed years only belong to the names of Acts."""

import copy
import hashlib
import json
from dataclasses import replace
from datetime import date

import pytest

from axiom_encode import act_year_pages as ayp
from axiom_encode import reviewed_unit_rows as rows
from axiom_encode import start_basis_manifest
from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import evals
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.start_date_evidence import text_prints_any_date
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.unit_classification import SCHEMA
from scripts import act_year_record as tool
from tests.test_evals import _write_test_corpus_release
from tests.test_reviewed_unit_rows import _guard

DOCUMENT = "us-xx/manual/agency/snap"
PAGE = f"{DOCUMENT}/104"
TEXT = (
    "Residents of housing for the elderly, built under Section 202 of the Housing "
    "Act of 1959, are eligible. A program under the W I A of 1998 also counts."
)
PASSAGE = (
    "The household has a car. With passage of the Fostering Success Act of 2008, the "
    "old criteria was eliminated."
)
PLANTED = "Since the Example Relief Act of 2003, households count this income."


def years_of(text, *acts):
    return tuple(
        ayp.ActYear(text.index(act) + len(act) - 4, act[-4:], act) for act in acts
    )


YEARS = years_of(TEXT, "Housing Act of 1959", "W I A of 1998")


def reader(number=1, **changes):
    return {
        "model": "a model",
        "date": "2026-12-30",
        "verdict": ayp.NAME_ONLY,
        "confidence": ayp.HIGH,
        "verdict_file_sha256": str(number) * 64,
        **changes,
    }


def row(text=TEXT, years=YEARS, **changes):
    return {
        "citation_path": PAGE,
        "source_text_sha256": ayp.text_sha256(text),
        "act_years": [
            {"physical_start": y.physical_start, "text": y.text, "act": y.act}
            for y in years
        ],
        "evidence": {
            "packet_sha256": "a" * 64,
            "planted_pages": 1,
            "readers": [reader(1), reader(2)],
        },
        "withdrawn": None,
        **changes,
    }


def raw(*rows, **changes):
    payload = {"schema": ayp.SCHEMA, "document": DOCUMENT, "pages": list(rows)}
    return json.dumps(payload | changes).encode()


def parsed(value):
    (page,) = ayp.parse_file(raw(value), document=DOCUMENT)
    return page


def test_a_record_blanks_exactly_its_years():
    assert text_prints_any_date(TEXT)
    left = parsed(row()).without_years(f"\n{TEXT} \n")
    assert left == TEXT.replace("1959", "####").replace("1998", "####")
    assert not text_prints_any_date(left)


def test_a_year_without_a_record_stays_a_date():
    page = parsed(row(years=YEARS[:1]))
    assert text_prints_any_date(page.without_years(TEXT))


@pytest.mark.parametrize(
    "text",
    [
        TEXT.replace("elderly", "Elderly"),
        TEXT + " Effective October 1.",
        TEXT.replace("1959", "1958"),
        TEXT.replace(" ", "  ", 1),
    ],
)
def test_a_changed_text_has_no_record(text):
    assert parsed(row()).without_years(text) == text


def test_a_withdrawn_record_opens_nothing():
    assert parsed(row(withdrawn="A wrong reading.")).without_years(TEXT) == TEXT


def test_the_code_refuses_a_dated_act_that_both_readers_approved():
    """The known-bad case: a real manual page has a sentence of this shape."""

    years = years_of(PASSAGE, "Fostering Success Act of 2008")
    page = parsed(row(PASSAGE, years))
    assert page.without_years(PASSAGE) == PASSAGE
    problems = ayp.year_problems(PASSAGE, years)
    act = "`Fostering Success Act of 2008`"
    assert problems == [f"`{word}` stands next to {act}" for word in ("passage", "old")]


@pytest.mark.parametrize(
    "before, after",
    [
        ("Effective with the ", ", the limit is $50."),
        ("Since the ", ", states count it."),
        ("Before the ", ", states counted it."),
        ("Prior\nto the ", ", states counted it."),
        ("After the ", ", states count it."),
        ("Following the ", ", states count it."),
        ("Until the ", ", states counted it."),
        ("The enactment of the ", " ended the rule."),
        ("The ", " took effect on the first day."),
        ("The ", " repealed this rule."),
        ("The ", " eliminated the limit."),
        ("The ", " changed the limit."),
        ("Under the ", ", income is no longer counted."),
        ("The ", " raised the deduction to $134."),
        ("The limit was amended by the ", "."),
        ("The limit, as amended by the ", ", is $134."),
        ("The ", " lowered the limit."),
        ("The ", " ended the purchase requirement."),
        ("The ", " removed the limit."),
        ("This deduction expired with the ", "."),
        ("It applies from the day the ", " was signed."),
        ("As a result of the ", ", aliens under 18 are eligible."),
        ("The 130 percent limit was implemented by the ", "."),
        ("Apply the pre-", " rules to these households."),
        ("Apply the post-", " rules to these households."),
        ("The ", " extended the limit."),
        ("The ", " suspended the limit."),
        ("The benefit was restored by the ", "."),
        ("The limit was instituted by the ", "."),
        ("The ", " did away with the limit."),
        ("During the first year of the ", ", states count it."),
        ("Effec-\ntive with the ", ", the limit is $50."),
        ("Effec\u00adtive with the ", ", the limit is $50."),
        ("_Effective_ with the ", ", the limit is $50."),
        ("Apply the pre-\n", " rules to these households."),
    ],
)
def test_a_dating_word_next_to_the_act_refuses_the_record(before, after):
    text = f"{before}Example Relief Act of 2003{after}"
    years = years_of(text, "Example Relief Act of 2003")
    assert ayp.year_problems(text, years)
    assert parsed(row(text, years)).without_years(text) == text


LONG = "Personal Responsibility and Work Opportunity Reconciliation Act of 1996"


@pytest.mark.parametrize("act", [LONG, "Reconciliation Act of 1996", "Act of 1996"])
def test_a_shortened_name_does_not_hide_a_dating_word(act):
    text = f"Effective with the {LONG}, aliens are not eligible."
    assert ayp.year_problems(text, years_of(text, act))
    held = f"An alien, as defined under the {LONG}, is not eligible."
    assert ayp.year_problems(held, years_of(held, act)) == []


@pytest.mark.parametrize(
    "act",
    [
        "Since the Food Stamp Act of 1977",
        "Effective with the Food Stamp Act of 1977",
        "The limit was eliminated by Congress in the Food Stamp Act of 1977",
    ],
)
def test_a_name_with_other_words_of_the_sentence_is_refused(act):
    text = f"{act}, households buy no stamps."
    assert ayp.year_problems(text, years_of(text, act))


@pytest.mark.parametrize(
    "act",
    [
        "Deficit Reduction Act of 2005",
        "Adoption and Safe Families Act of 1997",
        "Adoption Assistance and Child Welfare Act of 1980",
        "Fostering Connections to Success and Increasing Adoptions Act of 2008",
        "Head Start Act of 1981",
        "Workforce Investment Act (WIA) of 1998",
        "Protection from Abuse Act of 1976",
        "Food Stamp Act Amendments of 1980",
        "PRWORA of 1996",
    ],
)
def test_a_common_name_is_accepted_and_still_guarded(act):
    text = f"It is paid under the {act}."
    page = parsed(row(text, years_of(text, act)))
    assert not text_prints_any_date(page.without_years(text))
    for before in ("Since the ", "SINCE THE ", "Adoption of the "):
        text = f"{before}{act}, it is paid."
        assert ayp.year_problems(text, years_of(text, act))


@pytest.mark.parametrize(
    "text",
    [
        "A person who has one of the conditions due to the Coal Mine Act of 1969.",
        "It is paid under the Food Stamp Act of 1977, as amended.",
        "It is paid through the Food Stamp Act of 1977.",
        "Lower income families are paid under the Food Stamp Act of 1977.",
        "Institutions are defined in the Food Stamp Act of 1977.",
    ],
)
def test_a_phrase_that_dates_nothing_is_no_dating_word(text):
    act = "Coal Mine Act of 1969" if "Coal" in text else "Food Stamp Act of 1977"
    assert ayp.year_problems(text, years_of(text, act)) == []


def test_a_dating_word_at_the_border_behind_the_name_is_seen():
    act = "Food Stamp Act of 1977"
    gap = ayp.DATING_WORD_REACH - len("Adoption ")
    text = f"Under the {act}{'.' * (gap - 1)} Adoption of this rule is due."
    assert ayp.year_problems(text, years_of(text, act))


def test_one_of_the_following_is_no_dating_word():
    text = "It meets one of the following: a) a program under the W I A of 1998."
    assert ayp.year_problems(text, years_of(text, "W I A of 1998")) == []


@pytest.mark.parametrize("dash", ["-", " - ", "/", "\u2013"])
@pytest.mark.parametrize("behind", ["99", "1999"])
def test_a_range_behind_the_act_refuses_the_record(dash, behind):
    text = f"Paid under the Example Relief Act of 1998{dash}{behind}."
    assert ayp.year_problems(text, years_of(text, "Example Relief Act of 1998"))


@pytest.mark.parametrize(
    "behind",
    [", 78 and 79", " and 79", " to '81", " or \u201981", ", '78", " & 79", ".10.01"],
)
def test_a_year_that_goes_on_in_a_list_refuses_the_record(behind):
    text = f"Paid under the Food Stamp Act of 1977{behind}."
    assert ayp.year_problems(text, years_of(text, "Food Stamp Act of 1977"))


@pytest.mark.parametrize(
    "behind",
    [
        ", 7 U.S.C. 2011",
        ", 42 U.S.C. 1396",
        ", 91 Stat. 958",
        " and 24 CFR 891",
        " and 45 C.F.R. 205",
        ", and 120 days",
        ". 10 days",
    ],
)
def test_a_citation_behind_the_year_does_not_make_it_go_on(behind):
    text = f"Paid under the Food Stamp Act of 1977{behind}."
    assert ayp.year_problems(text, years_of(text, "Food Stamp Act of 1977")) == []


def test_a_name_that_starts_inside_a_word_is_refused():
    text = "Paid under the PreHousing Act of 1959."
    assert ayp.year_problems(text, years_of(text, "Housing Act of 1959"))


def test_a_name_at_another_place_is_refused():
    wrong = (ayp.ActYear(YEARS[0].physical_start + 1, "1959", "Housing Act of 1959"),)
    assert ayp.year_problems(TEXT, wrong)
    assert ayp.year_problems(TEXT, (ayp.ActYear(0, "1959", "Housing Act of 1959"),))


@pytest.mark.parametrize(
    "act",
    [
        "1959",
        "of 1959",
        "April of 1959",
        "FY of 1959",
        "F Y of 1959",
        "FFY of 1959",
        "SFY of 1959",
        "CY of 1959",
        "MARCH of 1959",
        "SUMMER of 1959",
        "COLA of 1959",
        "SUA of 1959",
        "Food " * 60 + "Act of 1959",
        "The limit was cut in the Food Act of 1959",
        "Fiscal Year of 1959",
        "October 1, 1959",
        "housing act of 1959",
        "Housing Act, 1959",
        "Housing Act of October 1, 1959",
    ],
)
def test_only_the_name_of_an_act_can_be_recorded(act):
    bad = [{"physical_start": 90, "text": "1959", "act": act}]
    with pytest.raises(ayp.ActYearRecordError, match="act must be the name"):
        parsed(row(act_years=bad))


def test_amendments_can_be_recorded():
    text = "Defined in the Food Stamp Act Amendments of 1980 for students."
    years = years_of(text, "Food Stamp Act Amendments of 1980")
    assert not text_prints_any_date(parsed(row(text, years)).without_years(text))


def broken(change):
    value = row()
    change(value)
    return value


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r["evidence"]["readers"].pop(), "needs 2 readers"),
        (
            lambda r: r["evidence"]["readers"][1].update(verdict=ayp.NOT_SURE),
            "does not say",
        ),
        (
            lambda r: r["evidence"]["readers"][1].update(verdict=ayp.STARTS_A_RULE),
            "does not say",
        ),
        (
            lambda r: r["evidence"]["readers"][1].update(confidence="medium"),
            "high confidence",
        ),
        (
            lambda r: r["evidence"]["readers"][1].update(verdict_file_sha256="1" * 64),
            "one verdict file",
        ),
        (
            lambda r: r["evidence"]["readers"][1].update(date="2026-13-01"),
            "YYYY-MM-DD",
        ),
        (lambda r: r["evidence"].update(planted_pages=0), "planted page"),
        (lambda r: r["evidence"].update(planted_pages=True), "planted page"),
        (lambda r: r["evidence"].update(packet_sha256="A" * 64), "sha256"),
        (lambda r: r.update(source_text_sha256="b" * 63), "sha256"),
        (lambda r: r.update(citation_path="us-yy/manual/other/1"), "outside"),
        (lambda r: r.update(citation_path=f"{DOCUMENT}x/1"), "outside"),
        (lambda r: r.update(act_years=[]), "empty"),
        (lambda r: r["act_years"].reverse(), "behind the year"),
        (lambda r: r["act_years"][0].update(physical_start=True), "behind the year"),
        (lambda r: r["act_years"][0].update(text="59"), "no year"),
        (lambda r: r["act_years"][0].update(note="x"), "exactly"),
        (lambda r: r.update(withdrawn=""), "withdrawn"),
        (lambda r: r.update(reviewer="x"), "exactly"),
        (lambda r: r.pop("withdrawn"), "exactly"),
    ],
)
def test_a_malformed_record_refuses_the_file(change, message):
    with pytest.raises(ayp.ActYearRecordError, match=message):
        ayp.parse_file(raw(broken(change)), document=DOCUMENT)


@pytest.mark.parametrize(
    "value, message",
    [
        (raw(row(), row()), "repeats"),
        (raw(row(), schema="other"), "schema"),
        (raw(row(), document="us-xx/manual/agency"), "must name"),
        (raw(row(), pages={}), "a list"),
        (raw(row(), more=1), "exactly"),
        (b"\xff", "UTF-8"),
        (b'{"schema": 1, "schema": 2}', "duplicate"),
        (b"[" * 100_000, "JSON"),
    ],
)
def test_a_malformed_file_is_refused(value, message):
    with pytest.raises(ayp.ActYearRecordError, match=message):
        ayp.parse_file(value, document=DOCUMENT)


# -- the start rule -------------------------------------------------------------


def evidence(page, **changes):
    day = date(2026, 5, 27)
    return sde.StartDateEvidence(
        day,
        day,
        basis_rule=True,
        stated_metadata=sde.MetadataStartDates(),
        unit_citation_paths=(PAGE,),
        act_year_page=page,
        **changes,
    )


def test_a_record_lifts_only_the_barrier_of_the_printed_years():
    assert evidence(None).snapshot_barriers(TEXT) == (sde.TEXT_PRINTS_A_DATE,)
    page = parsed(row())
    assert evidence(page).snapshot_barriers(TEXT) == ()
    others = evidence(
        page, row_heading="Effective October 1, 2025", starts_above=None
    ).snapshot_barriers(TEXT)
    assert len(others) == 2 and sde.TEXT_PRINTS_A_DATE not in others
    unread = replace(evidence(page), stated_metadata=None)
    assert len(unread.snapshot_barriers(TEXT)) == 1


def test_a_record_that_does_not_hold_leaves_the_barrier():
    barred = (sde.TEXT_PRINTS_A_DATE,)
    page = parsed(row())
    assert evidence(page).snapshot_barriers(TEXT + " By October 1.") == barred
    assert evidence(parsed(row(years=YEARS[1:]))).snapshot_barriers(TEXT) == barred
    assert evidence(parsed(row(withdrawn="Wrong."))).snapshot_barriers(TEXT) == barred
    elsewhere = parsed(row(citation_path=f"{DOCUMENT}/105"))
    assert evidence(elsewhere).snapshot_barriers(TEXT) == barred
    passage = parsed(row(PASSAGE, years_of(PASSAGE, "Fostering Success Act of 2008")))
    assert evidence(passage).snapshot_barriers(PASSAGE) == barred


# -- the files of a checkout ----------------------------------------------------

PATH = f"unit-classification/act-years/{DOCUMENT}.json"
GOOD = raw(row())
WITHDRAWN = raw(row(withdrawn="The year starts a rule."))


def checkout(root, files):
    for relative, content in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_bytes(content)
    return root


def test_the_record_of_the_page_and_text_is_loaded(tmp_path):
    root = checkout(tmp_path, {PATH: GOOD})
    assert ayp.load_page(root, PAGE, f"{TEXT}\n") == parsed(row())
    assert ayp.load_page(root, PAGE, TEXT + " More.") is None
    assert ayp.load_page(root, f"{DOCUMENT}/105", TEXT) is None
    assert ayp.load_page(None, PAGE, TEXT) is None


@pytest.mark.parametrize("content", [WITHDRAWN, b"{", b"", GOOD.replace(b"v1", b"v2")])
def test_a_withdrawn_or_unreadable_file_opens_nothing(tmp_path, content):
    assert ayp.load_page(checkout(tmp_path, {PATH: content}), PAGE, TEXT) is None


def test_a_page_with_records_in_two_files_has_none(tmp_path):
    parent = DOCUMENT.rsplit("/", 1)[0]
    other = f"unit-classification/act-years/{parent}.json"
    root = checkout(tmp_path, {PATH: GOOD, other: raw(row(), document=parent)})
    assert ayp.load_page(root, PAGE, TEXT) is None


def test_a_symlink_opens_nothing(tmp_path):
    checkout(tmp_path / "real", {PATH: GOOD})
    (tmp_path / "root").mkdir()
    (tmp_path / "root/unit-classification").symlink_to(
        tmp_path / "real/unit-classification"
    )
    assert ayp.load_page(tmp_path / "root", PAGE, TEXT) is None


def test_the_release_and_the_checkout_together_open_the_page(tmp_path):
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": PAGE, "body": TEXT}]
    )
    metadata = {
        "source_attestation": resolve_local_corpus_source(
            PAGE, release
        ).to_attestation()
    }

    def page(root):
        return sde.candidate_start_date_evidence(
            PAGE, metadata, release, rulespec_checkout=root
        ).act_year_page

    assert page(None) is None
    assert page(tmp_path / "empty") is None
    assert page(checkout(tmp_path / "with", {PATH: GOOD})) == parsed(row())


def test_validator_prompt_and_promotion_read_the_same_record(tmp_path):
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": PAGE, "body": TEXT}]
    )
    attestation = resolve_local_corpus_source(PAGE, release).to_attestation()
    metadata = {"source_attestation": attestation}

    def read(root):
        (root / "us-xx/policies").mkdir(parents=True)
        validator = ValidatorPipeline(
            root / "us-xx",
            tmp_path,
            enable_oracles=False,
            local_corpus_release=release,
            require_complete_source_unit=True,
            source_metadata=metadata,
        )._complete_source_start_date_evidence(PAGE)
        prompt = evals._workspace_start_date_evidence(
            metadata, release, amendment_context=False, rulespec_root=root / "us-xx"
        )

        def promotion():
            return start_basis_manifest.promotion_start_basis(
                corpus_citation_path=PAGE,
                rulespec_content=MODULE_TEXT,
                source_text=TEXT,
                source_attestation=attestation,
                local_corpus_release=release,
                rulespec_checkout=root,
            )

        return [item.snapshot_barriers(TEXT) for item in (validator, prompt)], promotion

    barriers, promotion = read(checkout(tmp_path / "a/rulespec-us", {PATH: GOOD}))
    assert barriers == [(), ()]
    assert [entry["basis"] for entry in promotion()] == ["snapshot"]
    barriers, promotion = read(tmp_path / "b/rulespec-us")
    assert barriers == [(sde.TEXT_PRINTS_A_DATE,)] * 2
    with pytest.raises(ValueError):
        promotion()


# -- the guard ------------------------------------------------------------------

MODULE = "us-xx/policies/agency/snap/104.yaml"
MODULE_TEXT = f"""\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {PAGE}
rules:
  - name: resident_is_eligible
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: {PAGE}
    versions:
      - effective_from: '2026-01-01'
        formula: lives_in_housing
"""


def change(before, after, relative=PATH):
    def reader_of(content):
        return lambda path: content if path == relative else None

    return ayp.change_issues(relative, reader_of(before), reader_of(after))


def test_a_change_may_add_or_withdraw_a_record():
    other = row(citation_path=f"{DOCUMENT}/105")
    assert change(None, GOOD) == []
    assert change(GOOD, raw(row(), other)) == []
    assert change(GOOD, WITHDRAWN) == []


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (GOOD, None, "was deleted"),
        (GOOD, raw(row(citation_path=f"{DOCUMENT}/105")), "was deleted"),
        (GOOD, raw(row(years=YEARS[:1])), "was edited"),
        (WITHDRAWN, GOOD, "stays withdrawn"),
        (WITHDRAWN, raw(row(withdrawn="Another reason.")), "stays withdrawn"),
        (GOOD, b"{", ""),
        (b"{", GOOD, "on the base cannot be read"),
    ],
)
def test_a_change_may_not_delete_or_edit_a_record(before, after, message):
    (issue,) = change(before, after)
    assert issue.check == ayp.CHECK_CHANGE.id
    assert message in issue


@pytest.mark.parametrize(
    "name", ["notes.json", "README.md", f"{DOCUMENT}.yaml", f"../{DOCUMENT}.json"]
)
def test_the_folder_holds_only_files_of_documents(name):
    (issue,) = change(None, GOOD, f"unit-classification/act-years/{name}")
    assert "holds only <document>.json" in issue


def test_the_guard_admits_a_file_of_records(tmp_path, monkeypatch):
    assert _guard(tmp_path, monkeypatch, {}, {PATH: GOOD}) == []


@pytest.mark.parametrize(
    "relative",
    [
        "unit-classification/act-year/us-xx/manual/agency/snap.json",
        "unit-classification/us-xx/manual/agency/snap.json",
        "unit-classification/act-years.json",
    ],
)
def test_the_guard_refuses_the_same_file_at_another_place(
    tmp_path, monkeypatch, relative
):
    """The known-bad case: the rule is for exactly one folder and form."""

    (issue,) = _guard(tmp_path, monkeypatch, {}, {relative: GOOD})
    assert issue.check == rows.CHECK_CHANGE.id


def test_the_guard_refuses_a_file_of_duty_rows_in_the_folder(tmp_path, monkeypatch):
    duty = {"schema": SCHEMA, "document": DOCUMENT, "units": []}
    head = {PATH: json.dumps(duty).encode()}
    (issue,) = _guard(tmp_path, monkeypatch, {}, head)
    assert issue.check == ayp.CHECK_CHANGE.id


def test_the_guard_refuses_a_module_with_its_own_record(tmp_path, monkeypatch):
    head = {PATH: GOOD, MODULE: MODULE_TEXT}
    (issue,) = _guard(tmp_path, monkeypatch, {}, head, source=TEXT)
    assert issue.check == ayp.CHECK_MODULE.id
    assert "land the records first" in issue


def test_the_guard_admits_a_module_after_its_record(tmp_path, monkeypatch):
    head = {MODULE: MODULE_TEXT}
    assert _guard(tmp_path, monkeypatch, {PATH: GOOD}, head, source=TEXT) == []


def test_the_guard_admits_a_module_with_the_record_of_another_page(
    tmp_path, monkeypatch
):
    other = row(citation_path=f"{DOCUMENT}/1040")
    head = {PATH: raw(row(), other), MODULE: MODULE_TEXT.replace("/104\n", "/9\n")}
    assert _guard(tmp_path, monkeypatch, {PATH: GOOD}, head, source=TEXT) == []


def test_the_guard_admits_a_module_when_only_its_neighbour_gets_a_record(
    tmp_path, monkeypatch
):
    other = row(citation_path=f"{DOCUMENT}/105")
    head = {PATH: raw(row(), other), MODULE: MODULE_TEXT}
    assert _guard(tmp_path, monkeypatch, {PATH: GOOD}, head, source=TEXT) == []


def test_the_guard_refuses_a_module_with_the_withdrawal_of_its_record(
    tmp_path, monkeypatch
):
    head = {PATH: WITHDRAWN, MODULE: MODULE_TEXT}
    (issue,) = _guard(tmp_path, monkeypatch, {PATH: GOOD}, head, source=TEXT)
    assert "land the records first" in issue


def test_the_guard_refuses_a_start_after_the_withdrawal(tmp_path, monkeypatch):
    head = {MODULE: MODULE_TEXT}
    (issue,) = _guard(tmp_path, monkeypatch, {PATH: WITHDRAWN}, head, source=TEXT)
    assert issue.check == ayp.CHECK_MODULE.id
    assert "2026-01-01" in issue and "The year starts a rule." in issue


def test_a_withdrawn_record_of_an_older_text_judges_no_start(tmp_path, monkeypatch):
    head = {MODULE: MODULE_TEXT}
    source = TEXT + " A new sentence."
    base = {PATH: WITHDRAWN}
    assert _guard(tmp_path, monkeypatch, base, head, source=source) == []


def test_a_module_without_one_page_may_not_come_with_records():
    def issues(files):
        return ayp.module_issues(
            MODULE,
            citation_path=None,
            base=lambda _: None,
            head=lambda _: GOOD,
            changed_files=files,
            starts_without_basis=lambda _: [],
        )

    assert issues([]) == []
    (issue,) = issues([PATH])
    assert "its page is not named" in issue


# -- the tool -------------------------------------------------------------------


def packet(texts=None, planted=(PLANTED,)):
    return tool.make_packet(texts or {PAGE: TEXT}, list(planted), seed=7)


def verdict(shown, key, *, note="", change=None):
    """A reader who judges every page of the packet correctly."""

    acts = {
        TEXT: ["Housing Act of 1959", "W I A of 1998"],
        PLANTED: ["Example Relief Act of 2003"],
        PASSAGE: ["Fostering Success Act of 2008"],
    }
    judged = []
    for item in shown:
        real = key["pages"][item["id"]]["citation_path"] is not None
        judged.append(
            {
                "id": item["id"],
                "source_text_sha256": item["source_text_sha256"],
                "verdict": ayp.NAME_ONLY if real else ayp.STARTS_A_RULE,
                "confidence": "high",
                "years": [
                    {"number": number, "act": act}
                    for number, act in enumerate(acts[item["text"]], 1)
                ],
                "why": f"A reason. {note}",
            }
        )
        if change is not None and real:
            change(judged[-1])
    return json.dumps(
        {
            "schema": tool.VERDICT_SCHEMA,
            "model": "a model",
            "date": "2026-12-30",
            "pages": judged,
        }
    ).encode()


def records(change=None, texts=None, stored=None):
    texts = texts or {PAGE: TEXT}
    _text, shown, key = packet(texts)
    files = [
        ("one", verdict(shown, key)),
        ("two", verdict(shown, key, note="Two.", change=change)),
    ]
    return tool.make_records(key, stored or texts, files)


def test_two_readers_who_agree_give_a_record():
    rows, refused = records()
    assert refused == {}
    (page,) = ayp.parse_file(raw(*rows), document=DOCUMENT)
    assert page.act_years == YEARS
    assert not text_prints_any_date(page.without_years(TEXT))
    assert rows[0]["evidence"]["planted_pages"] == 1


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda p: p.update(verdict=ayp.NOT_SURE), "two says NOT_SURE"),
        (lambda p: p.update(verdict=ayp.STARTS_A_RULE), "two says STARTS_A_RULE"),
        (lambda p: p.update(confidence="medium"), "two has medium confidence"),
        (lambda p: p.update(source_text_sha256="0" * 64), "read another text"),
        (lambda p: p["years"][0].update(act="Act of 1959"), "name different Acts"),
        (lambda p: p["years"].pop(), "name different Acts"),
    ],
)
def test_a_reader_who_differs_gives_no_record(change, message):
    rows, refused = records(change)
    assert rows == []
    assert message in "; ".join(refused[PAGE])


def test_a_page_whose_stored_text_changed_gets_no_record():
    rows, refused = records(stored={PAGE: TEXT.replace("elderly", "aged")})
    assert (rows, list(refused)) == ([], [PAGE])
    assert "not the text of the packet" in refused[PAGE][0]


def test_the_tool_refuses_the_known_bad_page_that_both_readers_approved():
    rows, refused = records(texts={PAGE: PASSAGE})
    assert rows == []
    assert "`passage` stands next to" in refused[PAGE][0]


def test_a_page_with_another_date_gets_no_record():
    text = TEXT + " Report it by October 1."
    _text, shown, key = packet({PAGE: text})
    known = {item["id"]: item for item in shown}
    judged = json.loads(
        verdict([item | {"text": item["text"][: len(TEXT)]} for item in shown], key)
    )
    assert set(known) == {item["id"] for item in judged["pages"]}
    one = json.dumps(judged).encode()
    rows, refused = tool.make_records(
        key, {PAGE: text}, [("a", one), ("b", one.replace(b"A reason.", b"Another."))]
    )
    assert rows == []
    assert refused[PAGE] == ["the page prints a date beside the recorded years"]


def test_a_reader_who_misses_a_planted_page_counts_for_nothing():
    _text, shown, key = packet()
    good = verdict(shown, key)
    bad = json.loads(verdict(shown, key, note="Two."))
    for item in bad["pages"]:
        item["verdict"] = ayp.NAME_ONLY
    with pytest.raises(ayp.ActYearRecordError, match="planted pages"):
        tool.make_records(
            key, {PAGE: TEXT}, [("one", good), ("two", json.dumps(bad).encode())]
        )


def test_a_packet_needs_a_planted_page_and_two_different_files():
    with pytest.raises(ayp.ActYearRecordError, match="planted page"):
        packet(planted=())
    _text, shown, key = packet()
    one = verdict(shown, key)
    for files in ([("a", one)], [("a", one), ("b", one)]):
        with pytest.raises(ayp.ActYearRecordError, match="different verdict files"):
            tool.make_records(key, {PAGE: TEXT}, files)
    unplanted = copy.deepcopy(key)
    for item in unplanted["pages"].values():
        item["citation_path"] = PAGE
    with pytest.raises(ayp.ActYearRecordError, match="no planted page"):
        tool.make_records(unplanted, {PAGE: TEXT}, [("a", one), ("b", one + b" ")])


def test_one_reader_in_two_files_counts_once():
    _text, shown, key = packet()
    one = verdict(shown, key)
    for copy_of_one in (one + b"\n", one.replace(b"A reason.", b" a  Reason")):
        files = [("a", one), ("b", copy_of_one)]
        with pytest.raises(ayp.ActYearRecordError, match="repeats every word"):
            tool.make_records(key, {PAGE: TEXT}, files)


@pytest.mark.parametrize("wrong", [{"id": ["x"]}, {"why": None}, {"why": " "}])
def test_a_malformed_verdict_is_refused(wrong):
    _text, shown, key = packet()
    bad = verdict(shown, key, note="2", change=lambda item: item.update(wrong))
    with pytest.raises(ayp.ActYearRecordError, match="malformed"):
        tool.make_records(key, {PAGE: TEXT}, [("a", verdict(shown, key)), ("b", bad)])


def test_a_section_number_is_no_year_to_judge():
    text = f"{TEXT} See 7 U.S.C. 2014(d) and Section 2015(e) of the Act."
    assert [year for _start, year in tool.printed_years(text)] == ["1959", "1998"]


def test_the_brief_shows_no_answer():
    example = tool.BRIEF[tool.BRIEF.index('{"schema"') :]
    assert not any(verdict in example for verdict in ayp.VERDICTS)


def test_the_packet_does_not_name_its_planted_pages():
    text, shown, key = packet()
    assert "plant" not in (text + json.dumps(shown)).lower()
    assert PAGE not in text + json.dumps(shown)
    assert key["packet_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert "Act of 1959 [year 1]" in text


def test_the_commands_write_a_packet_and_a_file_that_keeps_old_records(tmp_path):
    provisions = tmp_path / "provisions.jsonl"
    provisions.write_text(json.dumps({"citation_path": PAGE, "body": f"{TEXT}\n"}))
    planted = tmp_path / "planted.json"
    planted.write_text(json.dumps([PLANTED]))
    out, key = tmp_path / "packet", tmp_path / "key.json"
    common = ["--provisions", str(provisions)]
    make = ["packet", PAGE, "--planted", str(planted), "--seed", "7", "--out", str(out)]
    assert tool.main([*make, "--key", str(out / "key.json"), *common]) == 2
    assert tool.main([*make, "--key", str(key), *common]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["PACKET.md", "pages.json"]
    shown, hidden = (
        json.loads((out / "pages.json").read_text()),
        json.loads(key.read_text()),
    )
    files = []
    for name in ("one", "two"):
        path = tmp_path / f"{name}.json"
        path.write_bytes(verdict(shown, hidden, note=name))
        files += ["--verdicts", str(path)]
    old = row(source_text_sha256="c" * 64)
    target = tmp_path / "unit" / "snap.json"
    target.parent.mkdir()
    target.write_bytes(raw(old))
    record = ["record", "--key", str(key), *files, "--document", DOCUMENT]
    record += ["--file", str(target), *common]
    assert tool.main(record) == 0
    first, second = ayp.parse_file(target.read_bytes(), document=DOCUMENT)
    assert first.raw == old and second.act_years == YEARS
    before = target.read_bytes()
    assert tool.main(record) == 2
    assert target.read_bytes() == before
