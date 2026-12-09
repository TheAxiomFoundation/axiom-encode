"""Both core checklists in one prompt: the named values, then the tests.

The test obligation checklist and the named value checklist are separate
changes. This pins how they stand together: each block once, the numbers
before the tests, both after the source and before the general rules, and
each block equal to what its own module renders. The source is invented.
"""

from __future__ import annotations

import hashlib

from axiom_encode.harness import evals
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.harness.named_value_obligations import format_named_value_checklist
from axiom_encode.harness.test_obligations import format_test_obligation_checklist

REGULATION = "us/regulation/7/273/999"
SOURCE = (
    "(a) General rule. A household is eligible for the example benefit if its "
    "countable income does not exceed the limit in paragraph (b).\n"
    "(b) Limit. The limit is $1,000 per month, increased by $250 for each "
    "additional member.\n"
    "(c) Exception. Paragraph (a) does not apply to a household that the "
    "State agency determines is ineligible under section 9.\n"
)


def _prompt(tmp_path, citation: str, *, complete: bool = True) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(SOURCE, encoding="utf-8")
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": citation,
                "resolved_text_sha256": hashlib.sha256(
                    SOURCE.encode("utf-8")
                ).hexdigest(),
            }
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="999.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


def test_both_blocks_render_once_in_order_after_the_source(tmp_path):
    prompt = _prompt(tmp_path, REGULATION)
    values = format_named_value_checklist(SOURCE, REGULATION, complete_source_unit=True)
    tests = format_test_obligation_checklist(
        SOURCE, REGULATION, complete_source_unit=True
    )

    assert values and tests
    assert prompt.count(values) == 1
    assert prompt.count(tests) == 1
    assert values + tests in prompt
    assert prompt.index("=== END SOURCE.TXT ===") < prompt.index(values)
    assert prompt.index(tests) < prompt.index("RuleSpec requirements:")


def test_neither_block_renders_outside_their_scope(tmp_path):
    for citation, complete in (
        (REGULATION, False),
        ("uk/statute/2020/1/section/1", True),
    ):
        prompt = _prompt(tmp_path, citation, complete=complete)

        assert "NAMED VALUE CHECKLIST" not in prompt
        assert "TEST OBLIGATION CHECKLIST" not in prompt
