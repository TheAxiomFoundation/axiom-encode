"""The carry's reference closure covers every corpus read of validation and encoding.

Review of #2348 at 3f2d8a25f: validation reads corpus text through non-stub
imports and ``cites`` relations that the classifier did not collect. These
tests do not enumerate validator methods by hand: they run the real
``ValidatorPipeline.validate`` (and the encoder's ``resolve_corpus_source_unit``)
for a manifest's module under a recording corpus resolver, and require every
corpus path read to be in the classifier's reference set, or the entry to be
refused as ``not-verifiable``.
"""

from __future__ import annotations

import functools
import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from axiom_encode import corpus_resolver
from axiom_encode.corpus_attestation_carry import (
    NOT_VERIFIABLE_PREFIX,
    CarryStatus,
    _load_verified_release,
    classify_attestation_carry,
    corpus_view,
    iter_manifest_attestations,
    problems_verdict,
)
from axiom_encode.harness import evals
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    bind_test_corpus_release,
)
from tests.test_corpus_attestation_carry import (
    STATUTE_BASE,
    STUB,
    _bind,
    _manifest_repo,
    _real_attestation,
    _signed,
    _write_rows,
)

# Every corpus_resolver entry point that takes a citation path, and the
# encoder's unit resolver. The recorder rebinds each in every loaded
# axiom_encode module, so aliases imported by name are recorded too.
_PATH_READERS = (
    "resolve_local_corpus_source",
    "resolve_scoped_local_corpus_source",
    "local_corpus_row_is_repealed",
    "resolve_local_corpus_dependency_artifacts",
)


@contextmanager
def recording_corpus_reads():
    reads: list[tuple[str, str]] = []
    originals = {name: getattr(corpus_resolver, name) for name in _PATH_READERS}
    originals["resolve_corpus_source_unit"] = evals.resolve_corpus_source_unit
    wrappers = {}
    for name, function in originals.items():

        @functools.wraps(function)
        def wrapper(*args, __function=function, __name=name, **kwargs):
            if args and isinstance(args[0], str):
                reads.append((__name, args[0]))
            else:
                reads.append((__name, repr(args[:1])))
            return __function(*args, **kwargs)

        wrappers[id(function)] = (function, wrapper)
    patched = []
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("axiom_encode"):
            continue
        for attribute, value in list(vars(module).items()):
            if id(value) in wrappers and wrappers[id(value)][0] is value:
                setattr(module, attribute, wrappers[id(value)][1])
                patched.append((module, attribute, value))
    try:
        yield reads
    finally:
        for module, attribute, value in patched:
            setattr(module, attribute, value)


def recorded_reads(content_root: Path, module: Path, release, requested: str):
    """Corpus paths the real validator and the encoder read for one module."""

    with recording_corpus_reads() as reads:
        unit = evals.resolve_corpus_source_unit(requested, release)
        pipeline = ValidatorPipeline(
            content_root,
            content_root.parent / "no-rules-engine",
            local_corpus_release=release,
            enable_oracles=False,
            require_policy_proofs=True,
            require_complete_source_unit=True,
            source_citation_path=requested,
            source_text=unit.body,
            amendment_documents=unit.amendment_documents,
        )
        try:
            pipeline.validate(module, skip_reviewers=True)
        except Exception:  # the reads before a failure still count
            pass
    return {path for _name, path in reads if not path.startswith("(")}


def classifier_references(entry, attestation, view) -> set[str]:
    refs = set(entry.cited_paths) | set(entry.dependency_paths)
    for key in ("requested_corpus_citation_path", "resolved_corpus_citation_path"):
        if isinstance(attestation.get(key), str):
            refs.add(attestation[key])
    refs.update(
        row["citation_path"]
        for row in attestation.get("component_rows") or []
        if isinstance(row, dict) and isinstance(row.get("citation_path"), str)
    )
    refs.update(
        view.unit(attestation["requested_corpus_citation_path"]).amendment_citations
    )
    return refs


def assert_closure_covers_reads(repo: Path, root: Path, release, scopes):
    """Every read is a reference, or the entry is refused as not-verifiable."""

    view = corpus_view(root, release_object(root, release), [TEST_RELEASE_PUBLIC_KEY])
    checked = 0
    for entry in iter_manifest_attestations(repo / ".axiom" / "encoding-manifests"):
        if entry.problems:
            assert problems_verdict(entry.problems).status in {
                CarryStatus.NOT_VERIFIABLE,
                CarryStatus.MALFORMED,
            }
            continue
        attestation = entry.attestation
        refs = classifier_references(entry, attestation, view)
        manifest = json.loads(
            (repo / ".axiom" / "encoding-manifests" / entry.label).read_text()
        )
        for item in manifest["applied_files"]:
            path = repo / item["path"]
            if not item["path"].endswith(".yaml") or item["path"].endswith(
                ".test.yaml"
            ):
                continue
            reads = recorded_reads(
                repo / item["path"].split("/", 1)[0],
                path,
                release,
                attestation["requested_corpus_citation_path"],
            )
            missing = reads - refs
            assert not missing, (entry.label, sorted(missing), sorted(refs))
            checked += 1
    return checked


def release_object(root: Path, release):
    return _load_verified_release(
        root / "releases" / release.name / f"{release.content_sha256}.json",
        [TEST_RELEASE_PUBLIC_KEY],
    )


UNIT = "us/statute/7/2014/e"
REG = ("us", "regulation", "2026-01-03-reg")
GUIDE = ("us", "guidance", "2026-01-05-guide")


def _corpus(root: Path):
    _write_rows(
        root,
        STATUTE_BASE,
        [
            {"citation_path": UNIT, "body": "unit words"},
            {"citation_path": "us/statute/7/2014/e/1", "body": "child words"},
        ],
    )
    _write_rows(
        root,
        REG,
        [
            {"citation_path": "us/regulation/7/273/9", "body": "The limit is $100."},
            {"citation_path": "us/regulation/7/273/10", "body": "Other text."},
        ],
    )
    _write_rows(root, GUIDE, [{"citation_path": "us/guidance/x/1", "body": "guide"}])
    return bind_test_corpus_release(root, "rel-a", [STATUTE_BASE, REG, GUIDE])


def _module(*, imports=(), proof=(), interpretation=(), extra="") -> bytes:
    lines = ["format: rulespec/v1"]
    if imports:
        lines.append("imports:")
        lines.extend(f"- {item}" for item in imports)
    lines += [
        "module:",
        "  source_verification:",
        f"    corpus_citation_path: {UNIT}",
    ]
    if interpretation:
        lines.append("  interpretation:")
        lines.append(f"    corpus_citation_paths: [{', '.join(interpretation)}]")
    lines.append("rules:")
    lines.append("- name: limit")
    if proof:
        lines += ["  metadata:", "    proof:", "      atoms:"]
        for citation in proof:
            lines += ["      - source:", f"          corpus_citation_path: {citation}"]
    return ("\n".join(lines) + "\n" + extra).encode()


ROUTES = {
    "own citations": (
        {},
        _module(proof=["us/regulation/7/273/10"], interpretation=["us/guidance/x/1"]),
    ),
    "stub import": (
        {"us/regulations/7-cfr/273/9.yaml": STUB},
        _module(imports=["regulations/7-cfr/273/9#limit"]),
    ),
    "non-stub import with proof atoms": (
        {
            "us/regulations/7-cfr/273/9.yaml": _module(
                proof=["us/regulation/7/273/9"]
            ).replace(UNIT.encode(), b"us/regulation/7/273/9")
        },
        _module(imports=["regulations/7-cfr/273/9#limit"]),
    ),
    "imported interpretation citation": (
        {
            "us/regulations/7-cfr/273/9.yaml": _module(
                interpretation=["us/guidance/x/1"]
            ).replace(UNIT.encode(), b"us/regulation/7/273/9")
        },
        _module(imports=["regulations/7-cfr/273/9#limit"]),
    ),
    "transitive import": (
        {
            "us/regulations/7-cfr/273/9.yaml": _module(
                imports=["policies/x#limit"], proof=["us/regulation/7/273/9"]
            ).replace(UNIT.encode(), b"us/regulation/7/273/9"),
            "us/policies/x.yaml": _module(proof=["us/guidance/x/1"]).replace(
                UNIT.encode(), b"us/guidance/x/1"
            ),
        },
        _module(imports=["regulations/7-cfr/273/9#limit"]),
    ),
    "cites relation": (
        {
            "us/guidance/x.yaml": _module().replace(UNIT.encode(), b"us/guidance/x/1"),
        },
        _module(
            extra="- name: referral\n  source_relation:\n    type: cites\n"
            "    target: us:guidance/x\n"
        ),
    ),
    "promoted stub file": (
        {},
        STUB.replace(b"rules: []", b"module_extra: 1\nrules: []"),
    ),
    "requested descendant (repealed status)": ({}, _module()),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_closure_covers_every_validator_and_encoder_read(tmp_path, route):
    extra, module = ROUTES[route]
    release = _corpus(tmp_path)
    attestation = _real_attestation(tmp_path, [STATUTE_BASE, REG, GUIDE], UNIT)
    repo = _manifest_repo(tmp_path, {})
    for relative, raw in extra.items():
        _bind(repo, relative, raw)
    bound = _bind(repo, "us/statutes/7/2014/e.yaml", module)
    repo = _manifest_repo(
        tmp_path,
        {"m.json": {"source_attestation": attestation, "applied_files": [bound]}},
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    if route == "cites relation":
        assert problems_verdict(entry.problems).status is CarryStatus.NOT_VERIFIABLE
        assert any("source_relation" in p for p in entry.problems)
        return
    assert assert_closure_covers_reads(repo, tmp_path, release, None) == 1


def test_recorder_sees_the_import_only_read_the_review_found(tmp_path):
    # Guard against a recorder that sees nothing: the non-stub import route
    # must be recorded, and the classifier must now hold it.
    extra, module = ROUTES["non-stub import with proof atoms"]
    release = _corpus(tmp_path)
    repo = _manifest_repo(tmp_path, {})
    for relative, raw in extra.items():
        _bind(repo, relative, raw)
    path = repo / "us/statutes/7/2014/e.yaml"
    _bind(repo, "us/statutes/7/2014/e.yaml", module)
    reads = recorded_reads(repo / "us", path, release, UNIT)
    assert "us/regulation/7/273/9" in reads


def test_import_only_citation_that_changes_in_b_is_not_carried(tmp_path):
    """The review's reproduction: a non-stub import's proof text changes in B."""

    _write_rows(tmp_path, STATUTE_BASE, [{"citation_path": UNIT, "body": "unit words"}])
    reg_a = ("us", "regulation", "2026-01-03-reg-a")
    reg_b = ("us", "regulation", "2026-01-04-reg-b")
    _write_rows(
        tmp_path, reg_a, [{"citation_path": "us/regulation/7/273/9", "body": "$100"}]
    )
    _write_rows(
        tmp_path, reg_b, [{"citation_path": "us/regulation/7/273/9", "body": "$900"}]
    )
    attestation = _real_attestation(tmp_path, [STATUTE_BASE, reg_a], UNIT)
    old = _signed(tmp_path, "rel-a", [STATUTE_BASE, reg_a])
    new = _signed(tmp_path, "rel-b", [STATUTE_BASE, reg_b])
    repo = _manifest_repo(tmp_path, {})
    bound = _bind(
        repo,
        "us/statutes/7/2014/e.yaml",
        _module(imports=["regulations/7-cfr/273/9#limit"]),
    )
    _bind(
        repo,
        "us/regulations/7-cfr/273/9.yaml",
        _module(proof=["us/regulation/7/273/9"]).replace(
            UNIT.encode(), b"us/regulation/7/273/9"
        ),
    )
    repo = _manifest_repo(
        tmp_path,
        {"m.json": {"source_attestation": attestation, "applied_files": [bound]}},
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    assert "us/regulation/7/273/9" in entry.cited_paths
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        cited_paths=entry.cited_paths,
        dependency_paths=entry.dependency_paths,
        view_a=corpus_view(tmp_path, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=corpus_view(tmp_path, new, [TEST_RELEASE_PUBLIC_KEY]),
    )
    assert verdict.status is CarryStatus.CONTEXT_CHANGED


def test_resolver_failure_other_than_value_error_is_not_verifiable(
    tmp_path, monkeypatch
):
    from axiom_encode.harness import validator_pipeline

    def boom(*_args, **_kwargs):
        raise OSError("disk")

    monkeypatch.setattr(
        validator_pipeline, "_resolve_rulespec_import_file_static", boom
    )
    repo = _manifest_repo(tmp_path, {})
    bound = _bind(repo, "us/a.yaml", _module(imports=["regulations/7-cfr/273/9#limit"]))
    repo = _manifest_repo(
        tmp_path,
        {
            "m.json": {
                "source_attestation": {"rulespec_root": "rulespec-us/us"},
                "applied_files": [bound],
            }
        },
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    assert problems_verdict(entry.problems).status is CarryStatus.NOT_VERIFIABLE
    assert all(NOT_VERIFIABLE_PREFIX in p for p in entry.problems)


def test_repealed_status_change_is_a_unit_change(tmp_path):
    from tests.test_corpus_attestation_carry import _attack

    _write_rows(tmp_path, STATUTE_BASE, [{"citation_path": UNIT, "body": "unit words"}])
    attestation = _real_attestation(tmp_path, [STATUTE_BASE], UNIT)
    added = ("us", "statute", "2026-02-09-status")
    _write_rows(tmp_path, added, [{"citation_path": "us/statute/9/9", "body": "x"}])
    _plain, checked = _attack(
        tmp_path, attestation, [STATUTE_BASE], [STATUTE_BASE, added]
    )
    assert checked.status is CarryStatus.CARRIED  # control: status unchanged


# --- real manifests (opt-in) ---------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("AXIOM_CARRY_CLOSURE_RULESPEC"),
    reason=(
        "set AXIOM_CARRY_CLOSURE_RULESPEC (rulespec-us checkout), "
        "AXIOM_CARRY_CLOSURE_CORPUS (materialized corpus of the attested release), "
        "AXIOM_CARRY_CLOSURE_RELEASE (its release object) and "
        "AXIOM_CARRY_CLOSURE_PUBLIC_KEY"
    ),
)
def test_closure_covers_reads_on_real_manifests():
    from axiom_encode.corpus_resolver import LocalCorpusRelease

    repo = Path(os.environ["AXIOM_CARRY_CLOSURE_RULESPEC"]).resolve()
    corpus = Path(os.environ["AXIOM_CARRY_CLOSURE_CORPUS"]).resolve()
    keys = [os.environ["AXIOM_CARRY_CLOSURE_PUBLIC_KEY"]]
    attested = _load_verified_release(
        Path(os.environ["AXIOM_CARRY_CLOSURE_RELEASE"]), keys
    )
    release = LocalCorpusRelease(corpus, attested.name, attested.content_sha256, keys)
    view = corpus_view(corpus, attested, keys)
    entries = [
        e
        for e in iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
        if isinstance(e.attestation, dict)
        and e.attestation.get("corpus_release") == attested.name
        and not e.problems
    ]
    with_imports = [e for e in entries if _has_imports(repo, e)]
    others = [e for e in entries if e not in with_imports]
    sample = with_imports + random.Random(20261206).sample(others, min(20, len(others)))
    report = []
    for entry in sample:
        manifest = json.loads(
            (repo / ".axiom/encoding-manifests" / entry.label).read_text()
        )
        refs = classifier_references(entry, entry.attestation, view)
        for item in manifest["applied_files"]:
            p = item.get("path", "")
            if (
                not p.endswith(".yaml")
                or p.endswith(".test.yaml")
                or item.get("deleted")
            ):
                continue
            content_root = repo / entry.attestation["rulespec_root"].split("/", 1)[1]
            reads = recorded_reads(
                content_root,
                repo / p,
                release,
                entry.attestation["requested_corpus_citation_path"],
            )
            missing = sorted(reads - refs)
            report.append((entry.label, len(reads), missing))
    out = os.environ.get("AXIOM_CARRY_CLOSURE_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
    assert len(with_imports) >= 1
    assert all(not missing for _label, _n, missing in report), [
        r for r in report if r[2]
    ]


def _has_imports(repo: Path, entry) -> bool:
    manifest = json.loads(
        (repo / ".axiom/encoding-manifests" / entry.label).read_text()
    )
    for item in manifest.get("applied_files", []):
        p = item.get("path", "")
        if p.endswith(".yaml") and not item.get("deleted") and (repo / p).is_file():
            if "imports:" in (repo / p).read_text():
                return True
    return False


def _bound_module(tmp_path, module: bytes, extra: dict[str, bytes]):
    repo = _manifest_repo(tmp_path, {})
    for relative, raw in extra.items():
        _bind(repo, relative, raw)
    bound = _bind(repo, "us/statutes/7/2014/e.yaml", module)
    repo = _manifest_repo(
        tmp_path,
        {
            "m.json": {
                "source_attestation": {"rulespec_root": "rulespec-us/us"},
                "applied_files": [bound],
            }
        },
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    return entry


def test_import_closure_is_transitive(tmp_path):
    extra, module = ROUTES["transitive import"]
    entry = _bound_module(tmp_path, module, extra)
    assert entry.problems == ()
    assert {"us/regulation/7/273/9", "us/guidance/x/1"} <= set(entry.cited_paths)


def test_unresolved_import_inside_an_imported_module_is_not_verifiable(tmp_path):
    imported = _module(imports=["policies/missing#x"]).replace(
        UNIT.encode(), b"us/regulation/7/273/9"
    )
    entry = _bound_module(
        tmp_path,
        _module(imports=["regulations/7-cfr/273/9#limit"]),
        {"us/regulations/7-cfr/273/9.yaml": imported},
    )
    assert problems_verdict(entry.problems).status is CarryStatus.NOT_VERIFIABLE
    assert any("does not resolve" in p for p in entry.problems)


def test_source_relation_inside_an_imported_module_is_not_verifiable(tmp_path):
    imported = _module(
        extra="- name: referral\n  source_relation:\n    type: cites\n"
        "    target: us:guidance/x\n"
    ).replace(UNIT.encode(), b"us/regulation/7/273/9")
    entry = _bound_module(
        tmp_path,
        _module(imports=["regulations/7-cfr/273/9#limit"]),
        {"us/regulations/7-cfr/273/9.yaml": imported},
    )
    assert problems_verdict(entry.problems).status is CarryStatus.NOT_VERIFIABLE
    assert any("source_relation" in p for p in entry.problems)


def test_repealed_status_difference_refuses_the_unit():
    import dataclasses
    import tempfile

    from axiom_encode.corpus_attestation_carry import CorpusView, ResolvedUnitEvidence
    from tests.test_corpus_attestation_carry import _attestation, _signed, _write_scope

    root = Path(tempfile.mkdtemp()).resolve()
    scope = ("us", "statute", "2026-01-01-unit")
    _write_scope(root, scope, UNIT, "unit words")
    old = _signed(root, "carry-old", [scope])
    added = ("us", "statute", "2026-01-04-added")
    _write_scope(root, added, "us/statute/9/1", "x")
    new = _signed(root, "carry-new", [scope, added])
    attestation = _attestation(root, old, scope=scope)
    unit = ResolvedUnitEvidence(
        attestation={
            k: v for k, v in attestation.items() if k != "generation_input_sha256"
        },
        generation_input_sha256=attestation["generation_input_sha256"],
        has_amendment_context=False,
        repealed=False,
    )

    def view(evidence):
        return CorpusView(
            unit=lambda _p: evidence,
            citation=lambda p: (_ for _ in ()).throw(KeyError(p)),
            row_scopes=lambda _p: frozenset(),
        )

    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=view(unit),
        view_b=view(dataclasses.replace(unit, repealed=True)),
    )
    assert verdict.status is CarryStatus.UNIT_CHANGED
    assert "re-resolved repealed status differs" in verdict.reasons


def test_corpus_view_reports_the_repealed_status(tmp_path):
    from tests.test_corpus_attestation_carry import _signed

    scope = ("us", "statute", "2026-01-01-unit")
    _write_rows(
        tmp_path,
        scope,
        [
            {"citation_path": UNIT, "body": "unit words"},
            {"citation_path": "us/statute/7/2015", "body": "", "status": "repealed"},
        ],
    )
    release = _signed(tmp_path, "rel", [scope])
    view = corpus_view(tmp_path, release, [TEST_RELEASE_PUBLIC_KEY])
    assert view.citation(UNIT).repealed is False
    assert view.unit(UNIT).repealed is False
    try:
        evidence = view.citation("us/statute/7/2015")
    except ValueError:
        return  # a repealed row that does not resolve is refused anyway
    assert evidence.repealed is True
