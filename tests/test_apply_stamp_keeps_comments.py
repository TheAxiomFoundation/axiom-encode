"""The apply stamp keeps the module's top-level comments (axiom-encode#2376).

``encode --apply`` writes the resolver's source identity into
``module.source_verification``. It re-dumps the whole module to do so, which
erased every comment the model wrote. It still writes that dump, line for
line, and now adds the model's top-level comments back on lines of their own
(see ``repair_overlay_text``).
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.generalist_review_record import (
    applied_pair,
    apply_stamp_dump,
    dumped_review_content_sha256,
    review_content_sha256,
)

CITATION = "us-az/manual/des/faa5/example/block-1"
# Real digests are hex; these start with a letter so that they load as strings.
SOURCE_SHA256 = "f" + "5" * 63
STALE_SHA256 = "e" + "4" * 63
ATTESTATION = {
    "requested_corpus_citation_path": CITATION,
    "resolved_corpus_citation_path": CITATION,
    "source_sha256": SOURCE_SHA256,
}

MODULE = f"""\
# Arizona FAA5 coal utility block.
format: rulespec/v1  # the RuleSpec format
module:
  source_verification:
    corpus_citation_path: {CITATION}
    source_sha256: {STALE_SHA256}
  summary: |-
    Coal used as a utility is allowable.
# 2026-08-01 is an evidence floor, not a commencement date.
inputs:
  # Coal used as a utility.
  - name: coal_used_as_utility
    entity: Household
    dtype: Boolean
    period: Month
rules:
  - name: coal_heating_sua_condition  # this source's condition only
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          coal_used_as_utility
          and not coal_used_as_utility
# End of block 1.
"""


@contextmanager
def _attested():
    with (
        patch.object(
            cli,
            "_generated_result_source_attestation",
            return_value=dict(ATTESTATION),
        ),
        patch.object(cli, "_source_attestation_structure_issues", return_value=[]),
    ):
        yield


def _stamp(path):
    with _attested():
        cli._stamp_generated_source_attestation_for_apply(
            SimpleNamespace(backend="codex"), path
        )
    return path.read_bytes()


def _expected_payload(text: str) -> dict:
    payload = yaml.safe_load(text)
    module = payload.setdefault("module", {})
    verification = module.setdefault("source_verification", {})
    verification["corpus_citation_path"] = CITATION
    verification["source_sha256"] = SOURCE_SHA256
    return payload


def _is_comment(line: str) -> bool:
    return line.lstrip(" ").startswith("#")


def _without_comment_lines(text: str) -> str:
    return "\n".join(line for line in text.split("\n") if not _is_comment(line))


def test_stamp_writes_the_dump_with_the_top_level_comments_added_back(tmp_path):
    module = tmp_path / "block-1.yaml"
    module.write_text(MODULE, encoding="utf-8")

    stamped = _stamp(module).decode()

    dump = apply_stamp_dump(_expected_payload(MODULE))
    assert dump.startswith("format: rulespec/v1\nmodule:\n")
    assert "\ninputs:\n" in dump and dump.endswith("\n")
    assert stamped == (
        "# Arizona FAA5 coal utility block.\n# the RuleSpec format\n"
        + dump.replace(
            "\ninputs:\n",
            "\n# 2026-08-01 is an evidence floor, not a commencement date.\ninputs:\n",
            1,
        )
        + "# End of block 1.\n"
    )
    # Every other line is the dump's, and the comments inside an entry (above
    # an input, after a rule's name) are left out.
    assert _without_comment_lines(stamped) == _without_comment_lines(dump)
    assert "Coal used as a utility." not in stamped.replace(
        "Coal used as a utility is allowable", ""
    )
    assert "this source's condition only" not in stamped
    assert yaml.safe_load(stamped) == _expected_payload(MODULE)
    # Before #2376 the stamp wrote the dump alone.
    assert [line for line in dump.split("\n") if _is_comment(line)] == []


def test_a_stamped_module_keeps_its_bytes(tmp_path):
    module = tmp_path / "block-1.yaml"
    module.write_text(MODULE, encoding="utf-8")

    first = _stamp(module)

    assert _stamp(module) == first


def test_a_missing_source_verification_is_added_under_the_module(tmp_path):
    module = tmp_path / "block-1.yaml"
    text = MODULE.replace(
        f"  source_verification:\n    corpus_citation_path: {CITATION}\n"
        f"    source_sha256: {STALE_SHA256}\n",
        "",
    )
    module.write_text(text, encoding="utf-8")

    stamped = _stamp(module).decode()

    assert yaml.safe_load(stamped) == _expected_payload(text)
    assert _without_comment_lines(stamped) == _without_comment_lines(
        apply_stamp_dump(_expected_payload(text))
    )
    assert stamped.startswith("# Arizona FAA5 coal utility block.\n")
    assert stamped.endswith("# End of block 1.\n")


ESCAPED_SUMMARY = MODULE.replace(
    "  summary: |-\n    Coal used as a utility is allowable.\n",
    '  summary: "Coal used as a utility is allowable (r\\u00e9sum\\u00e9)."\n',
)
ESCAPED_COMMENT = MODULE.replace(
    "# End of block 1.\n", "# End of block 1 (r\\u00e9sum\\u00e9).\n"
)


@pytest.mark.parametrize(
    "text",
    [MODULE, ESCAPED_SUMMARY, ESCAPED_COMMENT],
    ids=["plain", "escaped value", "escaped comment"],
)
def test_stamping_is_idempotent_across_the_validation_rewrite(tmp_path, text):
    # Overlay validation stamps the module, undoes the model's non-ASCII
    # escapes and records the bytes; apply stamps again and refuses unless
    # the bytes are unchanged.
    module = tmp_path / "block-1.yaml"
    module.write_text(text, encoding="utf-8")

    first = _stamp(module)
    assert _stamp(module) == first
    cli._rewrite_generated_yaml_without_non_ascii_escapes(module)
    validated = module.read_bytes()
    if text is ESCAPED_COMMENT:
        # The rewrite reaches the comment the stamp added back.
        assert validated != first
        assert validated.decode().endswith("# End of block 1 (r\u00e9sum\u00e9).\n")
    else:
        assert validated == first
    assert _stamp(module) == validated
    assert _without_comment_lines(validated.decode()) == _without_comment_lines(
        apply_stamp_dump(_expected_payload(text))
    )


OTHER_TEXTS = {
    "nonspecific tag": MODULE.replace(
        "period: Month\nrules:", 'period: ! "10"\nrules:'
    ),
    "YAML 1.2 float": MODULE.replace("dtype: Judgment", "dtype: 1e5"),
    "anchor": MODULE.replace(
        "entity: Household\n    dtype: Boolean",
        "entity: &e Household\n    dtype: Boolean",
    ),
    "duplicate key": MODULE.replace(
        "format: rulespec/v1  #", "format: rulespec/v1\nformat: rulespec/v1  #"
    ),
    "explicit tag": MODULE.replace("kind: derived", "kind: !!str derived"),
    "quoted top-level key": MODULE.replace("\ninputs:\n", "\n'inputs':\n"),
    "spaced top-level key": MODULE.replace("\nrules:\n", "\nrules :\n"),
    "document start": "---\n" + MODULE,
    "comment holding a key": MODULE.replace(
        "# End of block 1.", "# rules:\n# imports:\n#   - other"
    ),
}


@pytest.mark.parametrize("text", OTHER_TEXTS.values(), ids=OTHER_TEXTS)
def test_every_other_line_is_the_dump_whatever_the_model_wrote(tmp_path, text):
    module = tmp_path / "block-1.yaml"
    module.write_bytes(text.encode())

    stamped = _stamp(module).decode()

    dump = apply_stamp_dump(_expected_payload(text))
    assert _without_comment_lines(stamped) == _without_comment_lines(dump)
    assert yaml.safe_load(stamped) == yaml.safe_load(dump)


_SUMMARY = "  summary: |-\n    Coal used as a utility is allowable.\n"
REFUSED_TEXTS = {
    "carriage return": MODULE.replace("\n", "\r\n"),
    "next line": MODULE.replace(_SUMMARY, '  summary: "Coal used\x85as a utility."\n'),
    "line separator": MODULE.replace(
        _SUMMARY, '  summary: "Coal used\u2028as a utility."\n'
    ),
    "byte order mark in a comment": MODULE.replace(
        "# End of block 1.", "# End of\ufeffblock 1."
    ),
}


@pytest.mark.parametrize("text", REFUSED_TEXTS.values(), ids=REFUSED_TEXTS)
def test_text_with_another_line_break_gets_the_dump_alone(tmp_path, text):
    module = tmp_path / "block-1.yaml"
    module.write_bytes(text.encode())

    assert _stamp(module) == apply_stamp_dump(_expected_payload(text)).encode()


def test_the_comments_leave_the_review_binding_as_main_had_it(tmp_path):
    # The review record binds the applied file's content digest (which leaves
    # out the two stamped keys) to the digest of the bytes the reviewer read.
    module = tmp_path / "block-1.yaml"
    module.write_text(MODULE, encoding="utf-8")

    applied = _stamp(module)

    dumped = apply_stamp_dump(_expected_payload(MODULE)).encode()
    digest = review_content_sha256(MODULE.encode(), rulespec=True)
    assert digest is not None
    assert applied_pair(applied, None).rulespec_content_sha256 == digest
    assert review_content_sha256(dumped, rulespec=True) == digest
    assert dumped_review_content_sha256(MODULE.encode()) == digest


def test_a_spelling_the_dump_changes_binds_as_main_bound_it(tmp_path):
    # `+1` dumps as `1`, a different scalar text: main's dump could not carry
    # the reviewed verdict, and the comments added back do not change that.
    reviewed = MODULE.replace(
        "period: Month\nrules:", "period: Month\n    rank: +1\nrules:"
    )
    module = tmp_path / "block-1.yaml"
    module.write_text(reviewed, encoding="utf-8")

    applied = _stamp(module)

    dumped = apply_stamp_dump(_expected_payload(reviewed)).encode()
    reviewed_digest = review_content_sha256(reviewed.encode(), rulespec=True)
    assert applied_pair(applied, None).rulespec_content_sha256 == (
        review_content_sha256(dumped, rulespec=True)
    )
    assert review_content_sha256(dumped, rulespec=True) != reviewed_digest
    assert dumped_review_content_sha256(reviewed.encode()) is None
