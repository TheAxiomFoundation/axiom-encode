"""Report-only scan damage in proof evidence."""

import json

import pytest

from scripts.scan_damage import scan, suspect_words

WORDS = set(
    "calculated from fifty Fifty cents money income total and o lt lie tie the term means".split()
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("calculated from fifly cents", ["fifly"]),
        ("calculated from fifty cents", []),
        ("rnoney, incorne and t0tal", ["rnoney", "incorne", "t0tal"]),
        ("Fifly", []),
        ("0 ll", []),
        ("The term “fifly” means fifty cents", []),
        ("the l0tal", []),
        ("calculated from lolal", []),
        ("fifly fifly", ["fifly"]),
        ("rnoney-42", []),
        ("lie", []),  # already English even though tie would be a near match
        ("calculated from fiflyy and t0lal", []),
        ("Fifly FIFLY T0TAL A-fifly-12 fifly_id 2fifly fiflyé", []),
        ("der Betrag für das rnoney", []),
    ],
)
def test_suspect_words(text, expected):
    assert list(suspect_words(text, WORDS)) == expected


def test_scan_only_effective_proof_sources(tmp_path):
    folder = tmp_path / "nested"
    folder.mkdir()
    excerpt = "calculated from fifly cents"
    proof = {"atoms": [{"source": {"excerpt": excerpt}}]}
    other = {"atoms": [{"source": {"quote": "t0tal income"}}]}
    module = {
        "summary": "rnoney",
        "rules": [{"proof": proof}, {"proof": proof, "metadata": {"proof": other}}],
    }
    (folder / "one.yaml").write_text(json.dumps(module))
    (folder / "two.yml").write_text(json.dumps({"rules": [{"proof": proof}]}))
    (folder / "unrelated.yaml").write_text("excerpt: rnoney")
    assert list(scan(tmp_path, WORDS)) == [
        ("nested/one.yaml", excerpt, "fifly"),
        ("nested/one.yaml", "t0tal income", "t0tal"),
        ("nested/two.yml", excerpt, "fifly"),
    ]
