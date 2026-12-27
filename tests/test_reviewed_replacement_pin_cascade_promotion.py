"""The pin cascade through the replacement writer, end to end (writer off).

A synthetic tree: the primary ``f``, a pinner ``g`` (depth 1, a v1 owner in
the jurisdiction layout), a pinner of the pinner ``h`` (depth 2, no owner)
and a Tennessee module that holds a pre-existing stale pin of ``g``. The
admission, whole-tree validation (real tools), the transaction and the guard
run for real; only signing-runtime inputs are stubbed, as in
``test_reviewed_replacement_promotion``.
"""

from __future__ import annotations

import hashlib
import json

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_pin_cascade as pc
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_universe as universe
from tests import test_reviewed_replacement_promotion as promotion
from tests.test_cli import TEST_APPLY_SIGNING_BROKER
from tests.test_reviewed_replacement_promotion import (
    CANONICAL,
    COMPANION,
    LIMIT,
    PRIMARY,
    Writer,
    git,
    module,
)

# The real validation engine, program engine and composer (a fixture).
tools = promotion.tools

PINNER = "us/statutes/7/2015/g.yaml"
DEEP = "us/statutes/7/2015/h.yaml"
STALE = "us-tn/statutes/1/tn.yaml"
P_CANONICAL, P_JURISDICTION, _P_HISTORICAL = receipt.owner_layout_paths(PINNER)
D_CANONICAL = receipt.owner_layout_paths(DEEP)[0]
ROOTS = tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def reader(name: str, imports: str, formula: str, target: str, pin: str) -> bytes:
    return (
        "format: rulespec/v1\n"
        "module:\n"
        f"  summary: Reads {imports}.\n"
        "imports:\n"
        f"  - {imports}\n"
        "rules:\n"
        f"  - name: {name}\n"
        "    kind: derived\n"
        "    entity: Person\n"
        "    dtype: Money\n"
        "    period: Year\n"
        "    unit: USD\n"
        "    metadata:\n"
        "      proof:\n"
        "        atoms:\n"
        "          - path: versions[0].formula\n"
        "            kind: import\n"
        "            import:\n"
        f"              target: {target}\n"
        "              output: x\n"
        f"              hash: {pin}\n"
        "    versions:\n"
        "      - effective_from: '2020-01-01'\n"
        f"        formula: {formula}\n"
    ).encode()


def v1_owner(backend: str, path: str, *, jurisdiction_relative: bool) -> bytes:
    listed = path.split("/", 1)[1] if jurisdiction_relative else path
    return (
        json.dumps(
            {
                "schema_version": "axiom-encode/applied-rulespec/v1",
                "backend": backend,
                "applied_files": [{"path": listed}],
            },
            sort_keys=True,
        )
        + "\n"
    ).encode()


V1_MANUAL_PINNER = v1_owner("manual", PINNER, jurisdiction_relative=True)
V1_GENERATED_PINNER = v1_owner("openai", PINNER, jurisdiction_relative=True)
V1_GENERATED_DEEP = v1_owner("openai", DEEP, jurisdiction_relative=False)


@pytest.fixture
def lane_on(monkeypatch):
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", True)
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)


def cascade_writer(
    tmp_path,
    tools,
    monkeypatch,
    *,
    new_limit: str = "1",
    refresh: tuple[str, ...] = (PINNER, DEEP),
    cascade_on: bool = True,
    manual_ok: bool = True,
    pinner_owner: bytes | None = None,
    deep_owner: bytes | None = None,
    primary_rules: str = "",
    engine_pin: str | None = None,
) -> Writer:
    """Base: f <- g (fresh) <- h (fresh); tn pins g stale. Candidate: f + refresh.

    ``manual_ok`` is the owner decision ``PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER``
    (by default the pinner owner is a v1 manual manifest, the deep pinner has
    none).
    """
    pinner_owner = V1_MANUAL_PINNER if pinner_owner is None else pinner_owner
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", cascade_on)
    monkeypatch.setattr(pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER", manual_ok)
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    git(run.repo, "checkout", "-q", run.base)
    git(run.repo, "checkout", "-q", "-B", "main")
    old_primary = module("old", rules=LIMIT.format(value="1"))
    run.write(PRIMARY, old_primary)
    run.write(COMPANION, b"[]  # old\n")
    pinner = reader(
        "g_amount",
        "us:statutes/7/2015/f",
        "demo_income * limit",
        "us:statutes/7/2015/f#limit",
        "sha256:" + sha(old_primary),
    )
    run.write(PINNER, pinner)
    run.write(P_JURISDICTION, pinner_owner)
    if deep_owner is not None:
        run.write(D_CANONICAL, deep_owner)
    run.write(
        DEEP,
        reader(
            "h_amount",
            "us:statutes/7/2015/g",
            "g_amount * 2",
            "us:statutes/7/2015/g#g_amount",
            "sha256:" + sha(pinner),
        ),
    )
    run.write(
        STALE,
        reader(
            "tn_amount",
            "us:statutes/7/2015/g",
            "g_amount * 3",
            "us:statutes/7/2015/g#g_amount",
            "sha256:" + "c9" * 32,
        ),
    )
    if engine_pin is None:
        engine_pin = tools.identities["validation_engine"]["commit"]
    if engine_pin:
        run.write(
            ".axiom/workflow-toolchain.toml",
            f'[workflow_toolchain]\naxiom_rules_engine_ref = "{engine_pin}"\n'.encode(),
        )
    run.base = run.commit("base: a pinned limit, two pinners and a stale pin")
    run.owners = {}
    new_primary = module("new", rules=LIMIT.format(value=new_limit) + primary_rules)
    run.write(PRIMARY, new_primary)
    run.write(COMPANION, b"[]  # new\n")
    files = {path: run.blob(run.base, path) for path in (PRIMARY, PINNER, DEEP, STALE)}
    with pytest.MonkeyPatch.context() as switch:
        for target, name in (
            (pc, "PIN_CASCADE_ENABLED"),
            (admission, "REVIEWED_REPLACEMENT_ENABLED"),
        ):
            switch.setattr(target, name, True)
        derived = pc.derive_cascade(files, PRIMARY, new_primary)
    for item in derived.pinners:
        if item.path in refresh:
            run.write(item.path, item.after)
    run.head = run.commit("candidate: the replacement and its pin refresh")
    run.args.reviewed_rulespec_ref = run.head
    run.record = run.admission_record()
    run.admitted = run.live_record = run.record
    run.derived = derived
    return run


def status(run) -> set[str]:
    return run.status()


# --- End to end ---------------------------------------------------------------------


def test_pin_cascade_end_to_end(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    assert run.record["schema"] == admission.RECORD_SCHEMA_V3
    assert [item["path"] for item in run.record["pin_cascade"]["pinners"]] == [
        PINNER,
        DEEP,
    ]
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    binding = payload[receipt.BINDING_FIELD]
    record = binding["pin_cascade"]
    assert pc.cascade_record_issues(record, "r") == []
    assert [(p["path"], p["level"]) for p in record["pinners"]] == [
        (PINNER, 1),
        (DEEP, 2),
    ]
    assert [
        (s["importer_path"], s["target_path"]) for s in record["preexisting_stale"]
    ] == [(STALE, PINNER)]
    assert {(g["importer_path"], g["target_path"]) for g in record["guarded"]} == {
        (PINNER, PRIMARY),
        (DEEP, PINNER),
        (STALE, PINNER),
    }
    assert [o["pinner_path"] for o in record["owners"]] == [PINNER, DEEP]
    assert [o["path"] for o in record["owners"][0]["superseded_manifests"]] == [
        P_JURISDICTION
    ]
    # The engine ignores proof metadata: each pinner compiled the same with
    # and without its refresh, and the whole-tree comparison saw no change.
    assert [n["path"] for n in record["neutral"]] == [PINNER, DEEP]
    assert all(n["outcome"].startswith("artifact:") for n in record["neutral"])
    assert receipt.install_paths(binding) >= {
        CANONICAL,
        P_CANONICAL,
        P_JURISDICTION,
        D_CANONICAL,
    }
    # One signed pin-refresh manifest per pinner; the v1 owner is deleted.
    assert status(run) == {
        "?? " + CANONICAL,
        "?? " + P_CANONICAL,
        "?? " + D_CANONICAL,
        " D " + P_JURISDICTION,
    }
    assert run.signed == 3
    for pinner, manifest in ((PINNER, P_CANONICAL), (DEEP, D_CANONICAL)):
        raw = (run.repo / manifest).read_bytes()
        refreshed = json.loads(raw)
        assert refreshed["tool"] == cli.APPLIED_ENCODING_PIN_REFRESH_TOOL
        assert not cli._applied_encoding_manifest_signature_issue(
            refreshed, TEST_APPLY_SIGNING_BROKER
        )
        assert (
            cli._applied_manifest_exact_schema_issues(
                refreshed, manifest_label=manifest, admit_v6=True
            )
            == []
        )
        assert (
            cli._pin_refresh_manifest_issues(
                run.repo, refreshed, manifest_bytes=raw, manifest_label=manifest
            )
            == []
        )
        assert refreshed["applied_files"] == [
            {"path": pinner, "sha256": run.derived.pinner(pinner).after_sha256}
        ]
        # Its own owner kind: never a generator owner. The v1 manual owner it
        # superseded (owner decision on in this test) is recorded.
        assert cli._applied_manifest_counts_as_generated(refreshed) is False
        assert pc.owner_class(raw) == pc.OWNER_PIN_REFRESH
        assert refreshed[pc.PIN_REFRESH_FIELD]["prior_owner_class"] in {
            pc.OWNER_NOT_GENERATED,
            pc.OWNER_NONE,
        }
    # The downstream guard accepts what was installed.
    changed = [
        CANONICAL,
        P_CANONICAL,
        D_CANONICAL,
        P_JURISDICTION,
        PRIMARY,
        PINNER,
        DEEP,
    ]
    assert (
        cli._guard_reviewed_replacement_issues(
            run.repo,
            changed=changed,
            base_ref=run.base,
            head_ref="HEAD",
            base_tree_cache={},
            roots=ROOTS,
        )
        == []
    )


def test_a_landed_cascade_leaves_verified_owners_on_the_base(
    tmp_path, monkeypatch, tools
):
    """What the writer signed, read as the protected base of a later change."""
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    landed = run.commit("the cascade landed")
    readers = {
        "repo_path": run.repo,
        "historical_head_ref": "HEAD",
        "retrospective": False,
        "roots": ROOTS,
        "signing_broker": TEST_APPLY_SIGNING_BROKER,
    }
    for manifest, files in (
        (CANONICAL, {PRIMARY, COMPANION}),
        (P_CANONICAL, {PINNER}),
        (D_CANONICAL, {DEEP}),
    ):
        raw = (run.repo / manifest).read_bytes()
        assert cli._guard_base_manifest_claims(
            raw, manifest_path=manifest, snapshot_commit=landed, **readers
        ) == (files, [])
        # No pinner had a canonical v1 owner, so none is locked.
        assert (
            cli._base_owner_lock_issue(raw, manifest_path=manifest, **readers) is None
        )


def test_the_guard_refuses_a_restored_pinner_owner(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    run.write(P_JURISDICTION, V1_MANUAL_PINNER)
    issues = cli._guard_reviewed_replacement_issues(
        run.repo,
        changed=[P_JURISDICTION],
        base_ref=run.base,
        head_ref="HEAD",
        base_tree_cache={},
        roots=ROOTS,
    )
    assert any(
        i.check == pc.CHECK_PIN_REFRESH.id and P_JURISDICTION in i for i in issues
    )


def test_a_pinner_edited_after_signing_fails_replay(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    raw = (run.repo / P_CANONICAL).read_bytes()
    run.write(PINNER, (run.repo / PINNER).read_bytes() + b"# edited\n")
    issues = cli._pin_refresh_manifest_issues(
        run.repo, json.loads(raw), manifest_bytes=raw, manifest_label=P_CANONICAL
    )
    assert any("differs from its signed pin refresh" in i for i in issues)


# --- Refusals -----------------------------------------------------------------------


def test_pin_cascade_end_to_end_refuses_changed_pinned_value(
    tmp_path, monkeypatch, tools
):
    """The invariant through the real admission: the pinned limit changes."""
    with pytest.raises(admission.AdmissionError, match="whose value changes"):
        cascade_writer(tmp_path, tools, monkeypatch, new_limit="2")


def test_a_cascade_missing_from_the_pr_refuses_at_signing(tmp_path, monkeypatch, tools):
    # The PR refreshes g only. The admission sees only the PR's modules and
    # admits g; the signing run derives from the whole base tree, finds h
    # too, and refuses before validating or signing anything.
    run = cascade_writer(tmp_path, tools, monkeypatch, refresh=(PINNER,))
    assert [p["path"] for p in run.record["pin_cascade"]["pinners"]] == [PINNER]
    with pytest.raises(ValueError, match="differs from the admitted cascade"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_switched_off_a_pinned_primary_keeps_the_blanket_refusal(
    tmp_path, monkeypatch, tools
):
    run = cascade_writer(tmp_path, tools, monkeypatch, refresh=(), cascade_on=False)
    assert run.record["schema"] == admission.RECORD_SCHEMA
    assert "pin_cascade" not in run.record
    with pytest.raises(ValueError, match="pins a proof import of"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_switched_off_a_refreshing_pr_is_outside_the_replacement(
    tmp_path, monkeypatch, tools
):
    with pytest.raises(admission.AdmissionError, match="outside the replacement"):
        cascade_writer(tmp_path, tools, monkeypatch, cascade_on=False)


def test_a_v3_record_refuses_once_the_switch_is_off(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", False)
    # The live re-verification is the attested record (a test stand-in), so
    # the writer's own schema check decides.
    run.admitted = None
    with pytest.raises(ValueError, match="admission record is not"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_a_pinner_census_other_than_admitted_refuses(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    tampered = json.loads(json.dumps(run.record))
    tampered["pin_cascade"]["owners"][0]["superseded_manifests"] = []
    run.record = run.live_record = tampered
    run.admitted = None
    with pytest.raises(ValueError, match="owner census of pinner"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_a_refresh_that_the_engine_sees_refuses(tmp_path, monkeypatch, tools):
    """Neutrality is measured, not assumed: a stand-in engine that compiles a
    pinner differently with its stale pins makes whole-tree validation refuse."""
    run = cascade_writer(tmp_path, tools, monkeypatch)
    real = universe.compile_module

    def compile_module(tools_, tree, module_path, work):
        result = real(tools_, tree, module_path, work)
        if work.name.startswith("pin-neutral-") and module_path == PINNER:
            return universe.UnitResult(True, None, "0" * 64, result.artifact)
        return result

    monkeypatch.setattr(universe, "compile_module", compile_module)
    with pytest.raises(ValueError, match="changes what the validation engine compiles"):
        run.run(monkeypatch)
    run.assert_untouched()


def _guard(run, changed, base_ref):
    return cli._guard_reviewed_replacement_issues(
        run.repo,
        changed=changed,
        base_ref=base_ref,
        head_ref="HEAD",
        base_tree_cache={},
        roots=ROOTS,
    )


def test_pin_cascade_moved_main_refuses(tmp_path, monkeypatch, tools):
    """A pinner changed on main after signing: installation refuses."""
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    installed = {
        path: (run.repo / path).read_bytes()
        for path in (CANONICAL, P_CANONICAL, D_CANONICAL)
    }
    git(run.repo, "stash", "-q", "-u")
    git(run.repo, "checkout", "-q", "-b", "moved", run.base)
    run.write(PINNER, run.blob(run.base, PINNER) + b"# moved on main\n")
    moved = run.commit("main moved: the pinner changed")
    git(run.repo, "checkout", "-q", "main")
    git(run.repo, "stash", "pop", "-q")
    for path, raw in installed.items():
        assert (run.repo / path).read_bytes() == raw
    issues = _guard(run, [CANONICAL, P_CANONICAL, D_CANONICAL], moved)
    assert any(f"pinner digest differs from the bytes of {PINNER}" in i for i in issues)


def test_the_receipt_must_list_each_installed_pin_refresh(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    payload[receipt.BINDING_FIELD]["pin_cascade"]["pinners"].pop()
    (run.repo / CANONICAL).write_text(json.dumps(payload, indent=2, sort_keys=True))
    issues = _guard(run, [CANONICAL, P_CANONICAL, D_CANONICAL], run.base)
    assert any(i.startswith(D_CANONICAL) and "is not listed" in i for i in issues), (
        issues
    )


# --- Owner decision (PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER) -----------------------


def test_the_owner_decision_is_on_and_pinned():
    from pathlib import Path

    source = Path(pc.__file__).read_text(encoding="utf-8")
    assert pc.PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER is True
    assert "\nPIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER: Final[bool] = True\n" in source


@pytest.mark.parametrize("owner", ["manual", "generated"])
def test_owner_decision_off_refuses_a_non_generator_pinner_owner(
    tmp_path, monkeypatch, tools, owner
):
    """A v1 manual pinner owner, or a pinner without any owner (the deep one)."""
    pinner_owner = V1_MANUAL_PINNER if owner == "manual" else V1_GENERATED_PINNER
    with pytest.raises(admission.AdmissionError, match="owner class is") as caught:
        cascade_writer(
            tmp_path, tools, monkeypatch, manual_ok=False, pinner_owner=pinner_owner
        )
    expected = PINNER if owner == "manual" else DEEP
    assert f"pinner {expected} owner class" in str(caught.value)


def test_owner_decision_off_supersedes_generator_owners(tmp_path, monkeypatch, tools):
    run = cascade_writer(
        tmp_path,
        tools,
        monkeypatch,
        manual_ok=False,
        pinner_owner=V1_GENERATED_PINNER,
        deep_owner=V1_GENERATED_DEEP,
    )
    run.run(monkeypatch)
    for manifest in (P_CANONICAL, D_CANONICAL):
        raw = (run.repo / manifest).read_bytes()
        refreshed = json.loads(raw)
        binding = refreshed[pc.PIN_REFRESH_FIELD]
        assert binding["prior_owner_class"] == pc.OWNER_GENERATED
        assert {o["owner_class"] for o in binding["superseded_manifests"]} == {
            pc.OWNER_GENERATED
        }
        assert pc.owner_class(raw) == pc.OWNER_PIN_REFRESH_OF_GENERATED
        assert cli._applied_manifest_counts_as_generated(refreshed) is False
    assert run.status() == {
        "?? " + CANONICAL,
        "?? " + P_CANONICAL,
        " M " + D_CANONICAL,
        " D " + P_JURISDICTION,
    }


def test_the_owner_decision_is_read_again_at_signing(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)  # admitted with it on
    monkeypatch.setattr(pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER", False)
    run.admitted = None
    with pytest.raises(ValueError, match="owner class is"):
        run.run(monkeypatch)
    run.assert_untouched()


@pytest.mark.parametrize(
    ("prior", "decision", "passes"),
    [
        ("generated", False, True),
        ("not-generated", False, False),
        ("none", False, False),
        ("not-generated", True, True),
        (None, True, False),
    ],
)
def test_the_protected_content_gate_reads_the_prior_owner_class(
    monkeypatch, lane_on, prior, decision, passes
):
    monkeypatch.setattr(pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER", decision)
    record = {
        "manifest": "m",
        "backend": "",
        "is_generated": False,
        "pin_refresh_prior": prior,
    }
    assert cli._pin_refresh_owner_satisfies_provenance(record) is passes
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", False)
    assert cli._pin_refresh_owner_satisfies_provenance(record) is False


def test_owner_class_agrees_with_the_cli_classifier():
    samples = [
        {"backend": "openai", "tool": "axiom-encode encode --apply"},
        {"backend": " Codex ", "tool": "x"},
        {"backend": "manual"},
        {"runner": "deterministic-repair"},
        {"tool": "axiom-encode promote-reviewed-candidate"},
        {"tool": "axiom-encode apply-reviewed-repair"},
        {"tool": cli.APPLIED_ENCODING_LEGACY_EXACT_DEPENDENT_TOOL},
        {"tool": cli.APPLIED_ENCODING_LEGACY_RETAINED_SUCCESSOR_TOOL},
        {
            "tool": cli.APPLIED_ENCODING_PATH_MIGRATION_TOOL,
            "migrated_manifest": {"backend": "claude"},
        },
        {
            "tool": cli.APPLIED_ENCODING_PATH_MIGRATION_TOOL,
            "migrated_manifest": {"backend": "manual"},
        },
        {
            "tool": cli.APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL,
            "replacement_manifest": {"backend": "openai"},
        },
        {
            "tool": cli.RETIRED_SOURCE_METADATA_TOOL,
            "prior_manifest": {"manifest": {"backend": "openai"}},
        },
        {"tool": cli.APPLIED_ENCODING_PIN_REFRESH_TOOL},
    ]
    for payload in samples:
        raw = json.dumps(payload).encode()
        expected = cli._applied_manifest_counts_as_generated(payload)
        assert (pc.owner_class(raw) == pc.OWNER_GENERATED) is expected, payload
    assert pc.GENERATED_BACKENDS == cli.APPLIED_ENCODING_GENERATED_BACKENDS


# --- Declared changes and captured names -------------------------------------------


def test_a_declared_change_of_a_pinned_name_refuses_the_writer(
    tmp_path, monkeypatch, tools
):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    monkeypatch.setattr(
        universe,
        "declared_changes",
        lambda report: {"limit": universe.Permission(definitions_from="0001-01-01")},
    )
    with pytest.raises(ValueError, match="declares as changed"):
        run.run(monkeypatch)
    run.assert_untouched()


CAPTURE_INPUT = """\
  - name: demo_income
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: '7'
"""


def _compile(tools, tree, module_path):
    import tempfile
    from pathlib import Path

    (tree.parent / universe.WORK_DIRECTORY).mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tree.parent / universe.WORK_DIRECTORY) as work:
        return universe.compile_module(tools, tree, module_path, Path(work).resolve())


def test_an_added_rule_that_captures_an_input_refuses(tmp_path, monkeypatch, tools):
    """Case 2, engine-verified: the pinner imports the primary whole and reads
    its own input ``demo_income``; the replacement adds a rule of that name.
    The real engine binds the pinner to the new rule; admission refuses."""
    import shutil

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(admission.AdmissionError, match="could now bind"):
        cascade_writer(run_dir, tools, monkeypatch, primary_rules=CAPTURE_INPUT)
    repo = run_dir / "rulespec-us"
    outcomes = {}
    for label, extra in (("before", ""), ("after", CAPTURE_INPUT)):
        tree = (tmp_path / label / "rulespec-us").resolve()
        shutil.copytree(repo, tree, ignore=shutil.ignore_patterns(".git"))
        (tree / PRIMARY).write_bytes(module("x", rules=LIMIT.format(value="1") + extra))
        outcomes[label] = _compile(tools, tree, PINNER)
    assert outcomes["before"].ok and outcomes["after"].ok
    assert outcomes["before"].artifact_sha256 != outcomes["after"].artifact_sha256


CASE_ONE_PRIMARY = """\
format: rulespec/v1
module:
  summary: A derived amount that reads an input.
rules:
  - name: a
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: x * 2
"""
CASE_ONE_ADDED = """\
  - name: x
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: '5'
"""


def test_an_added_rule_that_captures_a_guarded_input_refuses(
    tmp_path, monkeypatch, tools, lane_on
):
    """Case 1, engine-verified: the pinned rule ``a`` reads ``x`` as an input;
    the replacement adds a rule ``x``. The engine binds ``a`` to it; the guard
    refuses (the pinner imports by fragment only)."""
    primary_path = "us/statutes/9/f.yaml"
    old = CASE_ONE_PRIMARY.encode()
    new = (CASE_ONE_PRIMARY + CASE_ONE_ADDED).encode()
    pinner = reader(
        "g", "us:statutes/9/f", "a * 2", "us:statutes/9/f#a", "sha256:" + sha(old)
    ).replace(b"imports:\n  - us:statutes/9/f\n", b"")
    files = {primary_path: old, "us/statutes/9/g.yaml": pinner}
    with pytest.raises(pc.PinCascadeError, match="could now bind") as caught:
        pc.admit_cascade(files, primary_path, new)
    assert {i.found for i in caught.value.issues} == {pc.FINDING_CAPTURE}
    outcomes = {}
    for label, raw in (("before", old), ("after", new)):
        tree = (tmp_path / label / "rulespec-us").resolve()
        (tree / primary_path).parent.mkdir(parents=True)
        (tree / primary_path).write_bytes(raw)
        outcomes[label] = _compile(tools, tree, primary_path)
    assert outcomes["before"].ok and outcomes["after"].ok
    entries = {
        label: next(
            entry
            for entry in result.artifact["program"]["derived"]
            if entry.get("id", "").endswith("#a")
        )
        for label, result in outcomes.items()
    }
    assert entries["before"] != entries["after"]


# --- Round 2 of the review: the engine gate (real engine) ---------------------------

R2_PRIMARY = "us/statutes/9/f.yaml"
R2_PINNER = "us/statutes/9/g.yaml"
R2_HEAD = "format: rulespec/v1\nmodule:\n  summary: s\n"


def r2_par(name, value, start="2020-01-01", extra="", end=None):
    until = f"        effective_to: '{end}'\n" if end else ""
    return (
        f"  - name: {name}\n    kind: parameter\n    dtype: Money\n    unit: USD\n"
        f"    indexed_by: household_size\n{extra}    versions:\n"
        f"      - effective_from: '{start}'\n{until}        values:\n          0: {value}\n"
    )


def r2_der(name, formula):
    return (
        f"  - name: {name}\n    kind: derived\n    entity: Person\n    dtype: Money\n"
        f"    period: Year\n    unit: USD\n    versions:\n"
        f"      - effective_from: '2020-01-01'\n        formula: {formula}\n"
    )


def r2_mod(rules, imports=()):
    text = R2_HEAD
    if imports:
        text += "imports:\n" + "".join(f"  - {item}\n" for item in imports)
    return (text + "rules:\n" + rules).encode()


def r2_pinner(pin_hash, fragment, imports, formula):
    rule = r2_der("g", formula).replace(
        "    versions:\n",
        "    metadata:\n      proof:\n        atoms:\n"
        "          - path: versions[0].formula\n            kind: import\n"
        "            import:\n"
        f"              target: us:statutes/9/f#{fragment}\n"
        f"              hash: {pin_hash}\n    versions:\n",
        1,
    )
    return r2_mod(rule, imports)


R2_M = {"us/statutes/9/m.yaml": r2_mod(r2_der("m", "b[0]"), ["us:statutes/9/f"])}
R2_Q = {"us/statutes/9/q.yaml": r2_mod(r2_par("c", 5, end="2024-12-31"))}
R2_QY = {
    "us/statutes/9/q.yaml": r2_mod(
        r2_par("c", 5, end="2024-12-31", extra="    source: Y\n")
    )
}
R2_CASES = {
    "T1 transitive: a value read through M": (
        r2_mod(r2_par("a", 1) + r2_par("b", 8)),
        r2_mod(r2_par("a", 1) + r2_par("b", 9)),
        "a",
        ["us:statutes/9/m"],
        "a[0] + m",
        R2_M,
    ),
    "T2 transitive: a value the pinner reads itself": (
        r2_mod(r2_par("a", 1) + r2_par("b", 8)),
        r2_mod(r2_par("a", 1) + r2_par("b", 9)),
        "a",
        ["us:statutes/9/m"],
        "a[0] + b[0]",
        R2_M,
    ),
    "T4 an added parameter merges with another import's": (
        r2_mod(r2_par("a", 1) + r2_par("b", 8)),
        r2_mod(r2_par("a", 1) + r2_par("b", 8) + r2_par("c", 7, start="2025-01-01")),
        "a",
        ["us:statutes/9/m", "us:statutes/9/q"],
        "a[0] + c[0]",
        {**R2_M, **R2_Q},
    ),
    "S1 a source change makes duplicates merge": (
        r2_mod(r2_par("c", 7, start="2025-01-01", extra="    source: X\n")),
        r2_mod(r2_par("c", 7, start="2025-01-01", extra="    source: Y\n")),
        "c",
        ["us:statutes/9/f", "us:statutes/9/q"],
        "c[0]",
        R2_QY,
    ),
    "S2 a source change splits merged duplicates": (
        r2_mod(r2_par("c", 7, start="2025-01-01", extra="    source: Y\n")),
        r2_mod(r2_par("c", 7, start="2025-01-01", extra="    source: X\n")),
        "c",
        ["us:statutes/9/f", "us:statutes/9/q"],
        "c[0]",
        R2_QY,
    ),
}


@pytest.mark.parametrize("label", sorted(R2_CASES))
def test_round_two_escapes_are_refused_by_each_gate(tmp_path, tools, lane_on, label):
    """Each gate alone refuses: the YAML guard, and the engine gate run with
    the YAML guard switched off (it is not called)."""
    old, new, fragment, imports, formula, extra = R2_CASES[label]
    files = {
        R2_PRIMARY: old,
        R2_PINNER: r2_pinner("sha256:" + sha(old), fragment, imports, formula),
        **extra,
    }
    cascade = pc.derive_cascade(files, R2_PRIMARY, new)
    issues, _ = pc.semantic_issues(files, cascade, new_primary=new)
    assert issues, label
    tree = (tmp_path / "c" / "rulespec-us").resolve()
    candidate = dict(files, **{R2_PRIMARY: new})
    candidate.update({item.path: item.after for item in cascade.pinners})
    for path, raw in candidate.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(raw)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            pc, "semantic_issues", lambda *a, **k: pytest.fail("YAML guard used")
        )
        engine, refusals = universe.pin_cascade_engine_gate(
            tools, tree, primary=R2_PRIMARY, base_primary=old, cascade=cascade
        )
    assert refusals, (label, engine)
    assert (tree / R2_PRIMARY).read_bytes() == new


def test_the_engine_gate_admits_an_unchanged_meaning(tmp_path, tools, lane_on):
    old = r2_mod(r2_par("a", 1) + r2_par("b", 8))
    new = old.replace(b"summary: s", b"summary: t")
    files = {
        R2_PRIMARY: old,
        R2_PINNER: r2_pinner(
            "sha256:" + sha(old), "a", ["us:statutes/9/m"], "a[0] + m"
        ),
        **R2_M,
    }
    cascade = pc.derive_cascade(files, R2_PRIMARY, new)
    tree = (tmp_path / "c" / "rulespec-us").resolve()
    candidate = dict(files, **{R2_PRIMARY: new})
    candidate.update({item.path: item.after for item in cascade.pinners})
    for path, raw in candidate.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(raw)
    engine, refusals = universe.pin_cascade_engine_gate(
        tools, tree, primary=R2_PRIMARY, base_primary=old, cascade=cascade
    )
    assert refusals == []
    assert [row["identical"] for row in engine["importers"]] == [True]


def test_the_engine_gate_refuses_when_the_stub_does_not_compile(
    tmp_path, tools, lane_on
):
    """Fail closed: a base the engine cannot load even as a stub."""
    old = r2_mod(r2_par("a", 1)).replace(
        b"    kind: parameter\n", b"    kind: nonsense\n"
    )
    new = r2_mod(r2_par("a", 1))
    files = {
        R2_PRIMARY: old,
        R2_PINNER: r2_pinner("sha256:" + sha(old), "a", ["us:statutes/9/f"], "a[0]"),
    }
    cascade = pc.derive_cascade(files, R2_PRIMARY, new)
    tree = (tmp_path / "c" / "rulespec-us").resolve()
    candidate = dict(files, **{R2_PRIMARY: new})
    candidate.update({item.path: item.after for item in cascade.pinners})
    for path, raw in candidate.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(raw)
    _engine, refusals = universe.pin_cascade_engine_gate(
        tools, tree, primary=R2_PRIMARY, base_primary=old, cascade=cascade
    )
    assert any("cannot decide" in item for item in refusals)


def test_an_admitted_owner_class_other_than_the_bytes_refuses_at_signing(
    tmp_path, monkeypatch, tools
):
    """The signing run classifies the owner bytes again: a record that calls
    the v1 manual owner generated refuses, whatever the owner decision."""
    run = cascade_writer(tmp_path, tools, monkeypatch)
    tampered = json.loads(json.dumps(run.record))
    owner = tampered["pin_cascade"]["owners"][0]["superseded_manifests"][0]
    owner["owner_class"] = pc.OWNER_GENERATED
    tampered["pin_cascade"]["owners"][0]["prior_owner_class"] = pc.OWNER_GENERATED
    run.record = run.live_record = tampered
    run.admitted = None
    with pytest.raises(ValueError, match="admitted owner class"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_the_engine_gate_stubs_an_unrelated_retired_import(tmp_path, tools, lane_on):
    """An import the engine refuses only for retired source metadata is stubbed
    on both sides, so the pinner can still be compared (not 'cannot decide')."""
    old = r2_mod(r2_par("a", 1))
    new = old.replace(b"summary: s", b"summary: t")
    retired = r2_mod(r2_par("z", 3)).replace(
        b"  summary: s\n",
        b"  summary: s\n  source_verification:\n    corpus_citation_path: us/statute/9/z\n"
        b"    values:\n      z: 3\n",
    )
    files = {
        R2_PRIMARY: old,
        "us/statutes/9/z.yaml": retired,
        R2_PINNER: r2_pinner(
            "sha256:" + sha(old),
            "a",
            ["us:statutes/9/f", "us:statutes/9/z"],
            "a[0] + z[0]",
        ),
    }
    cascade = pc.derive_cascade(files, R2_PRIMARY, new)
    tree = (tmp_path / "c" / "rulespec-us").resolve()
    candidate = dict(files, **{R2_PRIMARY: new})
    candidate.update({item.path: item.after for item in cascade.pinners})
    for path, raw in candidate.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(raw)
    engine, refusals = universe.pin_cascade_engine_gate(
        tools, tree, primary=R2_PRIMARY, base_primary=old, cascade=cascade
    )
    assert refusals == [] and engine["environment"] == [
        {"path": "us/statutes/9/z.yaml", "steps": [pc.STUB_STEP_VALUES]}
    ]
    assert (tree / "us/statutes/9/z.yaml").read_bytes() == retired


# --- Round 3 of the review: gate wiring, engine pin, signed gate record ------------


def test_a_changed_value_ends_in_an_engine_refusal_with_the_yaml_guard_off(
    tmp_path, monkeypatch, tools
):
    """The YAML guard returns nothing; the value change is declared, so
    replacement_check and the whole-tree comparison accept it. Only the
    engine gate can refuse it, and only with a stub of the GIT BASE (a stub
    of the candidate would compile the same as the candidate)."""
    from tests.test_reviewed_replacement_promotion import LIMIT_CHANGE

    monkeypatch.setattr(pc, "semantic_issues", lambda *a, **k: ([], []))
    run = cascade_writer(tmp_path, tools, monkeypatch, new_limit="2")
    run.behavior_change_record = LIMIT_CHANGE
    with pytest.raises(ValueError, match="whole-tree validation refused") as caught:
        run.run(monkeypatch)
    assert "compiles differently against the replacement" in str(caught.value)
    run.assert_untouched()


@pytest.mark.parametrize(
    ("pin", "message"), [("0" * 40, "but the base pins"), ("", "it has none")]
)
def test_the_engine_gate_needs_the_pinned_validation_engine(
    tmp_path, monkeypatch, tools, pin, message
):
    run = cascade_writer(tmp_path, tools, monkeypatch, engine_pin=pin)
    with pytest.raises(ValueError, match=message):
        run.run(monkeypatch)
    run.assert_untouched()


def test_the_receipt_signs_the_engine_gate_and_the_guard_replays_it(
    tmp_path, monkeypatch, tools
):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    binding = payload[receipt.BINDING_FIELD]
    gate = binding["pin_cascade"]["engine_gate"]
    assert (
        gate["validation_engine_commit"]
        == tools.identities["validation_engine"]["commit"]
    )
    assert (
        gate["validation_engine_commit"]
        == (binding["cross_jurisdiction"]["tools"]["validation_engine"]["commit"])
    )
    assert {row["path"] for row in gate["importers"]} == {PINNER, DEEP, STALE}
    assert all(
        row["identical"] and row["candidate_sha256"] == row["base_stub_sha256"]
        for row in gate["importers"]
    )
    assert gate["stub_steps"] == [] and gate["environment"] == []
    changed = [CANONICAL, P_CANONICAL, D_CANONICAL]
    assert _guard(run, changed, run.base) == []
    # A stub step the base bytes do not give is caught without an engine.
    binding["pin_cascade"]["engine_gate"]["stub_steps"] = [pc.STUB_STEP_VALUES]
    (run.repo / CANONICAL).write_text(json.dumps(payload, indent=2, sort_keys=True))
    issues = _guard(run, changed, run.base)
    assert any("do not replay from its base bytes" in i for i in issues)


def _gate(tmp_path, tools, files, old, new):
    cascade = pc.derive_cascade(files, R2_PRIMARY, new)
    tree = (tmp_path / "c" / "rulespec-us").resolve()
    candidate = dict(files, **{R2_PRIMARY: new})
    candidate.update({item.path: item.after for item in cascade.pinners})
    for path, raw in candidate.items():
        (tree / path).parent.mkdir(parents=True, exist_ok=True)
        (tree / path).write_bytes(raw)
    return cascade, universe.pin_cascade_engine_gate(
        tools, tree, primary=R2_PRIMARY, base_primary=old, cascade=cascade
    )


def test_the_engine_gate_compiles_a_stale_only_importer(tmp_path, tools, lane_on):
    """The cascade's only importer holds a pre-existing stale pin."""
    old = r2_mod(r2_par("a", 1))
    new = r2_mod(r2_par("a", 2))
    files = {
        R2_PRIMARY: old,
        R2_PINNER: r2_pinner("sha256:" + "c9" * 32, "a", ["us:statutes/9/f"], "a[0]"),
    }
    cascade, (engine, refusals) = _gate(tmp_path, tools, files, old, new)
    assert cascade.pinners == () and cascade.importers == ((R2_PINNER, R2_PRIMARY),)
    assert [row["path"] for row in engine["importers"]] == [R2_PINNER]
    assert any("compiles differently" in item for item in refusals)


def test_the_engine_gate_checks_every_importer(tmp_path, tools, lane_on):
    """Two importers: the first does not import the primary's values and is
    equal; only the SECOND differs."""
    old = r2_mod(r2_par("a", 1))
    new = r2_mod(r2_par("a", 2))
    first = "us/statutes/9/a_first.yaml"
    files = {
        R2_PRIMARY: old,
        first: r2_pinner("sha256:" + sha(old), "a", [], "'1'"),
        R2_PINNER: r2_pinner("sha256:" + sha(old), "a", ["us:statutes/9/f"], "a[0]"),
    }
    _cascade, (engine, refusals) = _gate(tmp_path, tools, files, old, new)
    rows = {row["path"]: row["identical"] for row in engine["importers"]}
    assert rows == {first: True, R2_PINNER: False}
    assert [item.split(":", 1)[0] for item in refusals] == [R2_PINNER]


def test_the_engine_gate_compiles_the_replacement_as_it_is(tmp_path, tools, lane_on):
    """The replacement is never stubbed: one that still carries retired
    source metadata cannot be compiled, and the gate refuses."""
    old = r2_mod(r2_par("a", 1))
    new = old.replace(
        b"  summary: s\n",
        b"  summary: s\n  source_verification:\n    corpus_citation_path: us/statute/9/f\n"
        b"    values:\n      a: 1\n",
    )
    files = {
        R2_PRIMARY: old,
        R2_PINNER: r2_pinner("sha256:" + sha(old), "a", ["us:statutes/9/f"], "a[0]"),
    }
    _cascade, (_engine, refusals) = _gate(tmp_path, tools, files, old, new)
    assert any("cannot decide" in item for item in refusals)


# --- Round 4 of the review: nits ----------------------------------------------------


def _tamper_receipt(run, change):
    payload = json.loads((run.repo / CANONICAL).read_text())
    change(payload[receipt.BINDING_FIELD])
    (run.repo / CANONICAL).write_text(json.dumps(payload, indent=2, sort_keys=True))
    return _guard(run, [CANONICAL, P_CANONICAL, D_CANONICAL], run.base)


def test_the_guard_rechecks_the_engine_pin_of_the_base(tmp_path, monkeypatch, tools):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)

    def both(binding):
        binding["pin_cascade"]["engine_gate"]["validation_engine_commit"] = "1" * 40
        binding["cross_jurisdiction"]["tools"]["validation_engine"]["commit"] = "1" * 40

    issues = _tamper_receipt(run, both)
    assert any("but the base pins" in i for i in issues), issues


def test_the_receipt_engine_commit_must_equal_the_tools_commit(
    tmp_path, monkeypatch, tools
):
    run = cascade_writer(tmp_path, tools, monkeypatch)
    run.run(monkeypatch)

    def gate_only(binding):
        binding["pin_cascade"]["engine_gate"]["validation_engine_commit"] = "1" * 40

    issues = _tamper_receipt(run, gate_only)
    assert any("names another validation engine" in i for i in issues), issues


def test_a_pre_monorepo_owner_of_a_pinner_refuses(tmp_path, monkeypatch):
    """Gap D1: a pinner's owner at the historical-root position that names it
    only without the jurisdiction. No citation of a pinner is admitted, so
    the admission can neither supersede it nor leave it."""
    module_globals = globals()
    monkeypatch.setitem(module_globals, "P_JURISDICTION", _P_HISTORICAL)
    with pytest.raises(admission.AdmissionError) as caught:
        cascade_writer(
            tmp_path,
            None,
            monkeypatch,
            engine_pin="",
            # Even with the replacement's own citation: it is not the pinner's.
            pinner_owner=(
                json.dumps(
                    json.loads(V1_GENERATED_PINNER) | {"citation": promotion.CITATION},
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
    assert str(caught.value).startswith(
        f"pinner {PINNER}: owner manifest {_P_HISTORICAL} names this module only "
        "through paths without the jurisdiction"
    )
