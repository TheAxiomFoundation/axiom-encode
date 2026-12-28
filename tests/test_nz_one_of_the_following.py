"""The list digit in made-up New Zealand sections, in recall and in a calculation."""

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/kites/section/8"
EXTRACT = vp.extract_typed_numeric_inventory_occurrences_from_text


def check_numbers(
    introduction, expected, *, path=NZ, marked=True, kind="label", gap="\n"
):
    heading = "Kite levy\n"
    clause = (
        f"The levy is calculated by adding $17 to {introduction}{gap}"
        "a\nthe launch fee of $23:\nb\nthe landing fee of $31."
    )
    body = "\n " + heading + clause + "\n"
    first = body.index("a\nthe launch")
    second = body.index("b\nthe landing")
    marks = None
    if marked:
        marks = parse_publisher_spans(
            [[first, first + 1, kind], [second, second + 1, "label"]],
            body=body,
            citation_path=path,
        )
    recalled = sc.complete_source_numeric_recall_occurrences(
        body,
        corpus_citation_path=path,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
    )
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        clause,
        len(heading),
        len(body.strip()),
        publisher_spans=marks,
    )
    operands = sc._formula_branch_computation_occurrences(
        branch, interval=None, extract_numeric_occurrences=EXTRACT
    )
    for occurrences in (recalled, operands):
        assert sorted(item.value for item in occurrences) == sorted(
            [17, *expected, 23, 31]
        )


@pytest.mark.parametrize(
    "introduction",
    [
        "1 of the following:",
        "1 OF\ntHe\tFOLLOWING cost-flow methods to allocate costs—",
        "1 of the following, as applicable–",
        "1 of the following amounts-",
        "the charge to which 1 of the following applies:",
        "the amount payable to a company 1 of the following rules covers:",
    ],
)
def test_a_marked_list_of_alternatives(introduction):
    check_numbers(introduction, [], gap=" \r\n \n")


@pytest.mark.parametrize(
    "qualifier",
    [
        "at least",
        "At least",
        "at\nmost",
        "only",
        "Only",
        "exactly",
        "any",
        "more than",
        "less than",
        "fewer than",
        "up to",
        "no more than",
        "no less than",
        "not more than",
        "not less than",
    ],
)
def test_a_count_stays(qualifier):
    check_numbers(f"{qualifier} 1 of the following:", [1])


@pytest.mark.parametrize(
    "introduction, expected",
    [
        ("11 of the following:", [11]),
        ("$1 of the following amount:", [1]),
        ("1.1 of the following amounts:", [1.1]),
        ("1 of the followings:", [1]),
        ("1 of a following amount:", [1]),
        ("1 of-the following:", [1]),
        ("1 of the following amounts", [1]),
        ("1 of the following. The charges are:", [1]),
        ("1 of the following; the charges are:", [1]),
    ],
)
def test_the_words_and_the_end_of_the_introduction(introduction, expected):
    check_numbers(introduction, expected)


@pytest.mark.parametrize(
    "options",
    [
        {"path": "au/statute/kites/section/8"},
        {"marked": False},
        {"kind": "citation"},
        {"gap": " "},
        {"gap": "\nThe charges are\n"},
    ],
)
def test_the_next_thing_must_be_a_new_zealand_label(options):
    check_numbers("1 of the following:", [1], **options)


def test_the_other_one_in_the_same_sentence_stays():
    check_numbers("1 of the following amounts for 1 employer:", [1])
    check_numbers("1 of the following amounts for 2 kites:", [2])


def test_an_item_takes_the_other_numbers_of_the_introduction():
    introduction = "The levy is calculated by adding $17 to 1 of the following:"
    item = "the launch fee times 23"
    body = f"{introduction}\na\n{item}\nb\nthe landing fee."
    label = len(introduction) + 1
    marks = parse_publisher_spans(
        [[label, label + 1, "label"]], body=body, citation_path=NZ
    )
    start = label + 2
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        item,
        start,
        start + len(item),
        publisher_spans=marks,
        computation_chapeaux=((0, len(introduction), introduction),),
    )
    operands = sc._formula_branch_computation_occurrences(
        branch, interval=None, extract_numeric_occurrences=EXTRACT
    )
    assert sorted(item.value for item in operands) == [17, 23]


def test_the_label_can_follow_the_calculation_clause():
    clause = "The levy is calculated using 1 of the following:"
    body = clause + "\na\nthe launch fee:\nb\nthe landing fee."
    start = len(clause) + 1
    marks = parse_publisher_spans(
        [[start, start + 1, "label"]], body=body, citation_path=NZ
    )
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "levy", clause, 0, len(clause), publisher_spans=marks
    )
    assert not sc._formula_branch_computation_occurrences(
        branch, interval=None, extract_numeric_occurrences=EXTRACT
    )
