"""Plan schema v3: the decided plural-citation shape and the values proof."""

from __future__ import annotations

import json

import pytest
import yaml

from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_V2,
    PLAN_SCHEMA_V3,
    PLURAL_HISTORY_RATIONALE,
    PLURAL_HISTORY_STATUS,
    RECEIPT_SCHEMA_V3,
    RetiredSourceMetadataError,
    build_migration,
    load_plan_bytes,
    require_primaries_resolve,
    rewrite_source_metadata,
    verify_migration_replay,
)

BASE = "a" * 40
TREE = "b" * 40
PRIMARY = "us/statutes/26/example.yaml"
FIRST = "us/regulation/7/273/7"
SECOND = "us/statute/7/2015/d/2"
THIRD = "us/guidance/usda/fns/example-memo/page-1"

RULES = """rules:
  - name: example_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2025-01-01'
        formula: '0.20'
  - name: example_table
    kind: parameter
    dtype: Money
    indexed_by: household_size
    versions:
      - effective_from: '2025-01-01'
        values:
          1: 100
          2: 200
  - name: example_output
    kind: derived
    dtype: Money
    versions:
      - effective_from: '2025-01-01'
        formula: example_table * example_rate
"""


def _module(block: str, *, rules: str = "rules: []\n") -> bytes:
    return (
        "format: rulespec/v1\nmodule:\n  summary: Keep this exact string.\n"
        "  source_verification:\n" + block + rules
    ).encode()


def _plural(*paths: str, indent: str = "      ") -> str:
    return "    corpus_citation_paths:\n" + "".join(
        f"{indent}- {path}\n" for path in paths
    )


UPSTREAM = (
    "    upstream_source_check:\n"
    "      status: checked_higher_authority\n"
    "      checked_paths:\n"
    f"      - {SECOND}\n"
    "      rationale: The statute controls the rule.\n"
)


def _verification(raw: bytes) -> dict:
    return yaml.safe_load(raw)["module"]["source_verification"]


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_earlier_plan_schemas_still_refuse_a_list_without_one_ancestor(schema):
    with pytest.raises(RetiredSourceMetadataError, match="exactly one ancestor"):
        rewrite_source_metadata(_module(_plural(FIRST, SECOND)), plan_schema=schema)


@pytest.mark.parametrize("indent", ["      ", "    "])
def test_first_listed_path_becomes_primary_and_a_record_keeps_every_path(indent):
    before = _module(_plural(FIRST, SECOND, indent=indent))
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {
        "corpus_citation_path": FIRST,
        "upstream_source_check": {
            "status": PLURAL_HISTORY_STATUS,
            "checked_paths": [FIRST, SECOND],
            "rationale": PLURAL_HISTORY_RATIONALE,
        },
    }
    assert rewrite.corpus_citation_path == FIRST
    assert rewrite.removed_corpus_citation_paths == (FIRST, SECOND)
    assert rewrite.added_checked_paths == (FIRST, SECOND)
    assert rewrite.created_upstream_source_check is True


def test_only_the_named_block_changes_byte_for_byte():
    """Every byte outside source_verification's edited lines is identical."""

    before = _module(_plural(FIRST, SECOND, indent="    ") + UPSTREAM, rules=RULES)
    after = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3).after
    old, new = before.decode().splitlines(), after.decode().splitlines()
    removed = [line for line in old if line not in new]
    added = [line for line in new if line not in old]
    assert removed == [
        "    corpus_citation_paths:",
        f"    - {FIRST}",
        f"    - {SECOND}",
    ]
    assert added == [f"    corpus_citation_path: {FIRST}", f"      - {FIRST}"]
    assert before[before.index(b"rules:") :] == after[after.index(b"rules:") :]


def test_missing_paths_are_appended_to_an_existing_record_in_listed_order():
    before = _module(_plural(FIRST, SECOND, THIRD, indent="    ") + UPSTREAM)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    verification = _verification(rewrite.after)
    assert verification["corpus_citation_path"] == FIRST
    assert verification["upstream_source_check"] == {
        "status": "checked_higher_authority",
        "checked_paths": [SECOND, FIRST, THIRD],
        "rationale": "The statute controls the rule.",
    }
    assert rewrite.added_checked_paths == (FIRST, THIRD)
    assert rewrite.created_upstream_source_check is False


def test_a_record_that_already_keeps_every_path_is_left_unchanged():
    upstream = UPSTREAM.replace(
        f"      - {SECOND}\n", f"      - {SECOND}\n      - {FIRST}\n"
    )
    before = _module(_plural(FIRST, SECOND) + upstream)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert rewrite.added_checked_paths == ()
    assert upstream.encode() in rewrite.after


def test_a_single_ancestor_list_keeps_the_earlier_rule():
    before = _module(_plural(FIRST + "/a", FIRST))
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {"corpus_citation_path": FIRST}
    assert rewrite.added_checked_paths is None


def test_singular_and_plural_together_need_the_singular_to_be_first():
    block = f"    corpus_citation_path: {FIRST}\n" + _plural(FIRST, SECOND)
    rewrite = rewrite_source_metadata(_module(block), plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after)["corpus_citation_path"] == FIRST
    assert _verification(rewrite.after)["upstream_source_check"]["checked_paths"] == [
        FIRST,
        SECOND,
    ]
    other = f"    corpus_citation_path: {SECOND}\n" + _plural(FIRST, SECOND)
    with pytest.raises(RetiredSourceMetadataError, match="not the first listed"):
        rewrite_source_metadata(_module(other), plan_schema=PLAN_SCHEMA_V3)


@pytest.mark.parametrize(
    ("block", "message"),
    [
        (_plural(FIRST, FIRST), "distinct canonical paths"),
        (_plural("US/Regulation/7/273/7", SECOND), "canonical corpus citation"),
        (_plural(FIRST, SECOND) + "    source_sha256: " + "0" * 64 + "\n", "ambiguous"),
        (
            _plural(FIRST, SECOND)
            + "    upstream_source_check:\n      status: x\n      checked_paths:\n"
            f"      - {SECOND}\n",
            "exact three-field record",
        ),
        (
            _plural(FIRST, SECOND) + "    upstream_source_check:\n      status: x\n"
            f"      checked_paths: [{SECOND}]\n      rationale: y\n",
            "canonical block YAML",
        ),
        (
            _plural(FIRST, SECOND)
            + "    upstream_source_check:\n      status: x\n      checked_paths:\n"
            f"      - {SECOND} # note\n      rationale: y\n",
            "canonical block YAML",
        ),
        ("    corpus_citation_paths: [" + FIRST + ", " + SECOND + "]\n", "block YAML"),
    ],
)
def test_known_bad_plural_shapes_stay_refused(block, message):
    with pytest.raises(RetiredSourceMetadataError, match=message):
        rewrite_source_metadata(_module(block), plan_schema=PLAN_SCHEMA_V3)


def _values(table: str, rate: str = "0.2") -> str:
    return (
        f"    corpus_citation_path: {FIRST}\n    values:\n"
        f"      example_rate: {rate}\n      example_table:\n" + table
    )


def test_values_that_restate_the_parameter_rules_are_removed():
    before = _module(_values("        1: 100\n        2: 200\n"), rules=RULES)
    rewrite = rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    assert _verification(rewrite.after) == {"corpus_citation_path": FIRST}
    assert (
        before[before.index(b"rules:") :]
        == rewrite.after[rewrite.after.index(b"rules:") :]
    )


@pytest.mark.parametrize(
    ("table", "rate", "message"),
    [
        ("        1: 100\n        2: 201\n", "0.2", "differs from its parameter"),
        ("        1: 100\n", "0.2", "differs from its parameter"),
        ("        1: 100\n        2: 200\n", "0.25", "differs from its parameter"),
    ],
)
def test_a_removed_number_without_a_matching_parameter_is_refused(table, rate, message):
    before = _module(_values(table, rate), rules=RULES)
    with pytest.raises(RetiredSourceMetadataError, match=message):
        rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    # The earlier schemas keep their recorded behaviour: they only record it.
    assert rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA).removed_values


def test_a_removed_entry_must_name_a_parameter_rule_not_a_derived_one():
    block = (
        f"    corpus_citation_path: {FIRST}\n    values:\n      example_output: 20\n"
    )
    with pytest.raises(RetiredSourceMetadataError, match="exactly one parameter rule"):
        rewrite_source_metadata(_module(block, rules=RULES), plan_schema=PLAN_SCHEMA_V3)


def test_a_rewrite_can_never_change_a_formula():
    """The structural proof refuses any difference outside the named blocks."""

    from axiom_encode import retired_source_metadata as module

    before = _module(_plural(FIRST, SECOND), rules=RULES)
    original = module._yaml
    calls = {"count": 0}

    def tampered(raw: bytes):
        calls["count"] += 1
        if calls["count"] == 2:
            raw = raw.replace(b"example_table * example_rate", b"example_table")
        return original(raw)

    module._yaml = tampered
    try:
        with pytest.raises(RetiredSourceMetadataError, match="unrelated RuleSpec"):
            rewrite_source_metadata(before, plan_schema=PLAN_SCHEMA_V3)
    finally:
        module._yaml = original


def test_v3_receipt_records_the_decision_and_replays_exactly():
    before = _module(_plural(FIRST, SECOND, indent="    ") + UPSTREAM, rules=RULES)
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    migration = build_migration(plan, base_tree=TREE, base_files={PRIMARY: before})
    assert migration.receipt["schema_version"] == RECEIPT_SCHEMA_V3
    (primary,) = migration.receipt["primaries"]
    assert primary["corpus_citation_path"] == FIRST
    assert primary["removed_corpus_citation_paths"] == [FIRST, SECOND]
    assert primary["added_checked_paths"] == [FIRST]
    assert primary["created_upstream_source_check"] is False
    replay = verify_migration_replay(
        migration.receipt_bytes, base_files={PRIMARY: before}
    )
    assert replay.receipt_bytes == migration.receipt_bytes
    forged = json.loads(migration.receipt_bytes)
    forged["primaries"][0]["corpus_citation_path"] = SECOND
    with pytest.raises(RetiredSourceMetadataError):
        verify_migration_replay(
            (json.dumps(forged, sort_keys=True, separators=(",", ":")) + "\n").encode(),
            base_files={PRIMARY: before},
        )
    relabelled = json.loads(migration.receipt_bytes)
    relabelled["schema_version"] = relabelled["schema_version"].replace("/v3", "/v2")
    with pytest.raises(RetiredSourceMetadataError, match="does not match its plan"):
        verify_migration_replay(
            (
                json.dumps(relabelled, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode(),
            base_files={PRIMARY: before},
        )


def _v3_migration(before: bytes):
    plan = load_plan_bytes(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": BASE,
                "modules": [PRIMARY],
            }
        ).encode()
    )
    return build_migration(plan, base_tree=TREE, base_files={PRIMARY: before})


def test_a_first_path_that_does_not_resolve_in_the_release_is_refused():
    migration = _v3_migration(_module(_plural(FIRST, SECOND)))
    seen = []

    def resolves(citation: str) -> None:
        seen.append(citation)

    require_primaries_resolve(migration, resolves)
    assert seen == [FIRST]

    def missing(citation: str) -> None:
        raise LookupError(f"no provision row for {citation}")

    with pytest.raises(RetiredSourceMetadataError, match="does not resolve"):
        require_primaries_resolve(migration, missing)


def test_an_unchanged_singular_citation_is_not_resolved_by_the_migration():
    before = _module(_values("        1: 100\n        2: 200\n"), rules=RULES)

    def missing(citation: str) -> None:
        raise LookupError(citation)

    require_primaries_resolve(_v3_migration(before), missing)
