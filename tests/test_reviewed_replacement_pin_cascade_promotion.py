"""The pin cascade through the replacement writer, end to end (switched off).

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


V1_MANUAL_PINNER = (
    json.dumps(
        {
            "schema_version": "axiom-encode/applied-rulespec/v1",
            "backend": "manual",
            "applied_files": [{"path": PINNER.split("/", 1)[1]}],
        },
        sort_keys=True,
    )
    + "\n"
).encode()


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
) -> Writer:
    """Base: f <- g (fresh) <- h (fresh); tn pins g stale. Candidate: f + refresh."""
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", cascade_on)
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
    run.write(P_JURISDICTION, V1_MANUAL_PINNER)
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
    run.base = run.commit("base: a pinned limit, two pinners and a stale pin")
    run.owners = {}
    new_primary = module("new", rules=LIMIT.format(value=new_limit))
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
        assert cli._applied_manifest_counts_as_generated(refreshed)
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
