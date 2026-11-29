"""The apply stamp keeps the module's text (axiom-encode#2376).

``encode --apply`` writes the resolver's source identity into
``module.source_verification``. It used to re-dump the whole module to do so,
which erased every comment and folded block-scalar formulas into escaped
one-line strings. It now changes only the two stamped scalars and keeps the
rest of the text, under the repair overlay's checks; text those checks refuse
gets the old dump, byte for byte.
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
format: rulespec/v1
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


def _comments(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if "#" in line]


def test_stamp_changes_only_the_stamped_scalar_and_keeps_the_text(tmp_path):
    module = tmp_path / "block-1.yaml"
    module.write_text(MODULE, encoding="utf-8")

    stamped = _stamp(module).decode()

    assert stamped == MODULE.replace(STALE_SHA256, SOURCE_SHA256)
    assert yaml.safe_load(stamped) == _expected_payload(MODULE)
    assert _comments(stamped) == _comments(MODULE)
    assert "formula: |-\n" in stamped
    # The old stamp wrote no comment and an escaped one-line formula.
    old = apply_stamp_dump(_expected_payload(MODULE))
    assert _comments(old) == []
    assert "formula: |-" not in old


def test_a_module_that_already_holds_the_stamp_keeps_its_bytes(tmp_path):
    module = tmp_path / "block-1.yaml"
    current = MODULE.replace(STALE_SHA256, SOURCE_SHA256)
    module.write_text(current, encoding="utf-8")

    assert _stamp(module) == current.encode()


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
    assert _comments(stamped) == _comments(text)
    assert "formula: |-\n" in stamped
    # The two stamped keys follow the module's last key; nothing else moved.
    assert stamped == text.replace(
        "    Coal used as a utility is allowable.\n",
        "    Coal used as a utility is allowable.\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\n"
        f"    source_sha256: {SOURCE_SHA256}\n",
    )


ESCAPED_MODULE = MODULE.replace(
    "  summary: |-\n    Coal used as a utility is allowable.\n",
    '  summary: "Coal used as a utility is allowable (r\\u00e9sum\\u00e9)."\n',
)


@pytest.mark.parametrize("text", [MODULE, ESCAPED_MODULE], ids=["plain", "escaped"])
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
    if text is ESCAPED_MODULE:
        assert validated != first
        assert "(résumé)" in validated.decode()
    assert _stamp(module) == validated
    assert _comments(validated.decode()) == _comments(text)


UNSAFE_TEXTS = {
    "nonspecific tag": MODULE.replace(
        "period: Month\nrules:", 'period: ! "10"\nrules:'
    ),
    "YAML 1.2 float": MODULE.replace("dtype: Judgment", "dtype: 1e5"),
    "anchor": MODULE.replace(
        "entity: Household\n    dtype: Boolean",
        "entity: &e Household\n    dtype: Boolean",
    ),
    "duplicate key": MODULE.replace(
        "format: rulespec/v1\n", "format: rulespec/v1\nformat: rulespec/v1\n"
    ),
    "carriage return": MODULE.replace("\n", "\r\n"),
    "explicit tag": MODULE.replace("kind: derived", "kind: !!str derived"),
}


@pytest.mark.parametrize("text", UNSAFE_TEXTS.values(), ids=UNSAFE_TEXTS)
def test_text_the_overlay_checks_refuse_gets_the_old_dump(tmp_path, text):
    module = tmp_path / "block-1.yaml"
    module.write_bytes(text.encode())

    stamped = _stamp(module)

    assert stamped == apply_stamp_dump(_expected_payload(text)).encode()


def test_kept_text_binds_the_review_where_the_dump_would_not(tmp_path):
    # The review record binds the applied file's content digest (which leaves
    # out the two stamped keys) to the digest of the bytes the reviewer read.
    reviewed = MODULE.replace(
        "period: Month\nrules:", "period: Month\n    rank: +1\nrules:"
    )
    module = tmp_path / "block-1.yaml"
    module.write_text(reviewed, encoding="utf-8")

    applied = _stamp(module)

    reviewed_digest = review_content_sha256(reviewed.encode(), rulespec=True)
    assert reviewed_digest is not None
    assert applied_pair(applied, None).rulespec_content_sha256 == reviewed_digest
    # The full dump writes `+1` as `1`, a different scalar text, so the old
    # stamp's output could not carry the reviewed verdict.
    dumped = apply_stamp_dump(_expected_payload(reviewed)).encode()
    assert review_content_sha256(dumped, rulespec=True) != reviewed_digest
