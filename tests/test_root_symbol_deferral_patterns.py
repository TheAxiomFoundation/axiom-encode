"""Root-symbol deferrals share citation patterns within one coverage pass."""

import re
from collections import Counter

import pytest

from axiom_encode.harness import source_completeness as sc


@pytest.mark.parametrize(
    ("citation", "anchor", "reference"),
    [
        ("us/statute/7/2014", "us:statutes/7/2014", "7 U.S.C. 2014"),
        ("us-la/statute/47:12", "us-la:statutes/47/12", "La. R.S. 47:12"),
    ],
)
def test_root_deferrals_compile_each_branch_once(
    monkeypatch, citation, anchor, reference
):
    branches = [
        sc.SourceStructureBranch((str(k),), "paragraph", str(k), "Duty.", 0, 5)
        for k in range(1, 601)
    ]
    records = [
        {
            "output": f"{anchor}#eligibility_{k}",
            "reason": f"{reference}({k}) cannot be encoded until section 3000 is available.",
        }
        for k in (1, 600, 2)
    ]
    compiled = Counter()
    compile_pattern = re._compiler.compile

    def count(pattern, flags):
        if isinstance(pattern, str) and r"\(\s*517\s*\)" in pattern:
            compiled[pattern] += 1
        return compile_pattern(pattern, flags)

    re.purge()
    monkeypatch.setattr(re._compiler, "compile", count)
    sc._deferred_coverage(
        {"module": {"deferred_outputs": records}, "rules": []},
        corpus_citation_path=citation,
        source_text="Duty.",
        branches=branches,
    )
    # Branch 517 is scanned for every reason but never cited.
    assert compiled
    assert set(compiled.values()) == {1}
