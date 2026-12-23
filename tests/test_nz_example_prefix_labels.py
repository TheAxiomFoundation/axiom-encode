import pytest

from axiom_encode.harness.source_completeness import authoritative_numeric_recall_text

NZ = "nz/regulation/regulation/public/2025/0101/regulation/17"
UK = "uk/regulation/regulation/public/2025/0101/regulation/17"


@pytest.mark.parametrize(
    ("joiner", "chapeau"),
    [
        ("", "The fee is payable—"),
        ("\ufeff", "The amount of the fee that may be charged—"),
    ],
)
def test_nz_example_prefix_masks_proven_roots_only(joiner, chapeau):
    prefix = (
        f"1\n{chapeau}\n"
        "a\nif the applicant owes $17; or\n"
        "b\nif the applicant owes $19.\n"
        f"2\nSubclause (1){joiner}(a) overrides subclause (1){joiner}(b).\n"
    )
    source = (
        f"{prefix}3\nThis regulation requires a deposit of $3.\n"
        "Example 1—A sample deposit\n1 | The sample deposit is $23."
    )

    def recall(text, citation=NZ):
        return authoritative_numeric_recall_text(text, corpus_citation_path=citation)

    assert "\n3\n" not in recall(source)
    assert "deposit of $3." in recall(source)
    assert "\n3\n" in recall(source, UK)
    assert "\n3\n" in recall(source.replace("(a) overrides", "(c) overrides"))
    assert "\n3\n" in recall(source.replace("(b).", "(a)."))
    assert "\n3\n" in recall(source.replace("This regulation requires", "dollars,"))
    assert "\n4\n" in recall(source.replace("\n3\n", "\n4\n"))
