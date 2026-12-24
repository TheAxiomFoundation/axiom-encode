"""The census splits its count by the kind of owner manifest (#2564).

The manifests here are unsigned and the verifier is replaced: the tests read
only how the census classifies payloads that the verifier has admitted.
"""

import json
from types import SimpleNamespace

import pytest

import axiom_encode.cli as cli

MODEL = {"backend": "codex", "tool": cli.APPLIED_ENCODING_MODEL_TOOL}
PROMOTION = {"tool": cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL}
REPAIR = {"tool": cli.APPLIED_ENCODING_REVIEWED_REPAIR_TOOL}
DEPENDENT = {"tool": cli.APPLIED_ENCODING_LEGACY_EXACT_DEPENDENT_TOOL}
SUCCESSOR = {"tool": cli.APPLIED_ENCODING_LEGACY_RETAINED_SUCCESSOR_TOOL}
REFRESH = {"tool": cli.APPLIED_ENCODING_PIN_REFRESH_TOOL, "backend": "codex"}
MANUAL = {"tool": "axiom-encode sign", "backend": "manual"}


def moved(payload):
    return {
        "tool": cli.APPLIED_ENCODING_PATH_MIGRATION_TOOL,
        "migrated_manifest": payload,
    }


def migrated(kind, payload):
    """A metadata migration; ``kind`` marks a prior owner that is only lineage."""

    prior = {"manifest": payload, **({} if kind is None else {"kind": kind})}
    return {"tool": cli.RETIRED_SOURCE_METADATA_TOOL, "prior_manifest": prior}


def nested(payload, depth):
    for _ in range(depth):
        payload = moved(payload)
    return payload


@pytest.mark.parametrize(
    ("payload", "kind"),
    [
        (MODEL, "model_run"),
        (PROMOTION, "reviewed_promotion"),
        # A reviewed lane stays one when a payload also names a backend.
        ({**PROMOTION, "backend": "openai"}, "reviewed_promotion"),
        (REPAIR, "reviewed_repair"),
        (DEPENDENT, "legacy_migration"),
        (SUCCESSOR, "legacy_migration"),
        ({**SUCCESSOR, "retained_successor_manifest": MODEL}, "model_run"),
        ({**SUCCESSOR, "retained_successor_manifest": MANUAL}, "legacy_migration"),
        (moved(MODEL), "model_run"),
        (moved(REPAIR), "reviewed_repair"),
        (
            {
                "tool": cli.APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL,
                "replacement_manifest": PROMOTION,
            },
            "reviewed_promotion",
        ),
        (
            {
                "tool": cli.RETIRED_SOURCE_METADATA_TOOL,
                "prior_manifest": {"kind": "absent", "manifest": MODEL},
            },
            None,
        ),
        (migrated(None, MODEL), "model_run"),
        (migrated(None, REPAIR), "reviewed_repair"),
        (migrated("legacy", MODEL), None),
        (REFRESH, None),
        ({**MODEL, cli._PIN_REFRESH_FIELD_NAME: {}}, None),
        (moved(REFRESH), None),
        (MANUAL, None),
        (moved(MANUAL), None),
        (moved("no manifest"), None),
        ({}, None),
        ({"tool": ["a", "list"]}, None),
        (nested(MODEL, 31), "model_run"),
        (nested(MODEL, 32), None),
    ],
)
def test_owner_kind(payload, kind):
    assert cli._applied_manifest_owner_kind(payload) == kind
    # The protected-content guard counts the same payloads as before.
    assert cli._applied_manifest_counts_as_generated(payload) is (kind is not None)


@pytest.fixture
def census(tmp_path, monkeypatch):
    """Write modules and owner manifests, then run the census on them."""

    repo = tmp_path / "rulespec-be"
    monkeypatch.setattr(cli, "_resolve_canonical_rulespec_checkout", lambda p, **_: p)
    monkeypatch.setattr(cli, "_legacy_replacement_pending_paths", lambda *a, **k: [])
    monkeypatch.setattr(cli, "_rulespec_module_paths", lambda *a, **k: [])
    monkeypatch.setattr(
        cli, "_read_only_guard_encoder_execution_identity", lambda *_: {}
    )
    monkeypatch.setattr(cli, "_applied_encoding_manifest_verifier", lambda: object())
    monkeypatch.setattr(
        cli, "verify_rulespec_validation_waiver_set", lambda *_: "c" * 64
    )

    def admitted(repo_path, manifest_path, **_):
        return json.loads((repo_path / manifest_path).read_text()), "", "d" * 64, []

    monkeypatch.setattr(
        cli, "_load_verified_applied_encoding_manifest_payload", admitted
    )

    def write(name, *owners):
        module = repo / f"be/statutes/{name}.yaml"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(f"format: rulespec/v1\nrules: []\n# {name}\n")
        for index, (payload, sha256) in enumerate(owners):
            manifest = (
                repo / f".axiom/encoding-manifests/be/statutes/{name}{index}.json"
            )
            manifest.parent.mkdir(parents=True, exist_ok=True)
            item = {
                "path": f"be/statutes/{name}.yaml",
                "sha256": sha256 or cli._sha256_file(module),
            }
            manifest.write_text(json.dumps({**payload, "applied_files": [item]}))

    return SimpleNamespace(
        repo=repo,
        write=write,
        run=lambda: cli._manifest_census(repo, roots=("statutes",)),
    )


def test_each_owner_kind_is_counted_on_its_own(census):
    census.write("model", (MODEL, None))
    census.write("moved", (moved(MODEL), None))
    census.write("promoted", (PROMOTION, None))
    census.write("repaired", (REPAIR, None))
    census.write("legacy", (DEPENDENT, None))
    census.write("manual", (MANUAL, None))
    census.write("bare")
    census.write("stale", (MODEL, "0" * 64))

    result = census.run()

    assert result["owner_kinds"] == {
        "model_run": 2,
        "reviewed_promotion": 1,
        "reviewed_repair": 1,
        "legacy_migration": 1,
        "conflicting": 0,
    }
    assert result["unmanifested_with_other_owner"] == 1  # the manual owner
    # The total, the denominator and the headline share stay what they were.
    assert (result["total"], result["encoder"], result["unmanifested"]) == (8, 5, 3)
    assert result["encoder_pct"] == 62.5
    assert result["model_run_pct"] == 25.0
    assert result["unmanifested_paths"] == [
        f"be/statutes/{name}.yaml" for name in ("bare", "manual", "stale")
    ]


@pytest.mark.parametrize("swap", [False, True])
def test_a_file_is_credited_to_the_manifest_of_its_current_bytes(census, swap):
    def write(name, *owners):
        census.write(name, *(reversed(owners) if swap else owners))

    old = "0" * 64
    write("repaired", (MODEL, old), (REPAIR, None))
    write("manual", (MODEL, old), (MANUAL, None))

    result = census.run()

    assert result["owner_kinds"] == {
        "model_run": 0,
        "reviewed_promotion": 0,
        "reviewed_repair": 1,
        "legacy_migration": 0,
        "conflicting": 0,
    }
    assert result["unmanifested_paths"] == ["be/statutes/manual.yaml"]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize(
    "other",
    [REPAIR, PROMOTION, DEPENDENT, MANUAL, REFRESH, migrated("absent", None)],
)
def test_a_model_run_has_no_credit_beside_another_owner_of_the_bytes(
    census, other, swap
):
    owners = [(MODEL, None), (other, None)]
    census.write("both", *(reversed(owners) if swap else owners))
    result = census.run()
    assert {k: n for k, n in result["owner_kinds"].items() if n} == {"conflicting": 1}
    assert (result["encoder"], result["model_run_pct"]) == (1, 0.0)


@pytest.mark.parametrize("owners", [(REPAIR, PROMOTION), (PROMOTION, REPAIR)])
def test_a_repair_and_a_promotion_of_the_same_bytes_conflict(census, owners):
    census.write("both", *((owner, None) for owner in owners))
    result = census.run()
    assert {k: n for k, n in result["owner_kinds"].items() if n} == {"conflicting": 1}


def test_two_model_runs_of_the_same_bytes_are_one_model_run(census):
    census.write("twice", (MODEL, None), (moved(MODEL), None))
    result = census.run()
    assert {k: n for k, n in result["owner_kinds"].items() if n} == {"model_run": 1}


def test_an_empty_checkout_has_zero_shares(census):
    (census.repo / "be/statutes").mkdir(parents=True)
    result = census.run()
    assert (result["total"], result["encoder"], result["unmanifested"]) == (0, 0, 0)
    assert result["encoder_pct"] == result["model_run_pct"] == 0.0
    assert cli._manifest_census_badge(result)["color"] == "lightgrey"


def test_the_summary_gives_the_model_run_share_its_own_line(census, capsys):
    census.write("model", (MODEL, None))
    census.write("repaired", (REPAIR, None))
    census.write("manual", (MANUAL, None))
    cli.cmd_manifest_census(SimpleNamespace(repo=census.repo, corpus_path=None))
    assert capsys.readouterr().out == (
        "rulespec-be: 66.7% encoder-lane owners (2/3); "
        "unmanifested=1 (1 with another verified owner)\n"
        "only a model run recorded: 33.3% (1/3)\n"
        "reviewed repair: 1\n"
        "reviewed promotion: 0\n"
        "legacy migration: 0\n"
        "conflicting: 0\n"
    )
