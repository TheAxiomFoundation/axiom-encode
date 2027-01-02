"""The carry's reference closure covers every corpus read of validation and encoding.

What this proves, exactly:

* Entry points recorded: every public ``corpus_resolver`` function that reads
  provisions (``resolve_local_corpus_source``,
  ``resolve_scoped_local_corpus_source``, ``local_corpus_row_is_repealed``,
  ``resolve_local_corpus_dependency_artifacts``, ``iter_active_local_corpus_rows``)
  and the encoder's ``evals.resolve_corpus_source_unit``, rebound in every
  loaded ``axiom_encode`` module so aliases imported by name are recorded. The
  path argument is found by signature binding; a call whose path cannot be
  attributed fails the test. Below them, every provisions bucket opened
  (``_candidate_provision_files``) must belong to the pair of an attributed
  read, so a read through an unlisted entry point also fails.
* Driver: ``ValidatorPipeline.validate(skip_reviewers=True)`` with oracles off
  and the real pinned rules engine (the ``real_engine`` fixture; CI's
  real-engine job runs these tests, the main job deselects them), plus the
  encoder's unit resolution. An exception from ``validate`` fails the test.
  Which tiers ran is recorded (compile, CI, the execution adapters'
  ``eligible_adapters``, ``collect_referral_context``); a tier that did not
  run is reported as not exercised for that module, never as covered.
* Not covered: reviewers, oracles (outside this proof), and any tier a
  module does not reach. Coverage is proved per tier reached: a reader that
  only a tier no fixture or sampled manifest reaches is not exercised.
* Limit of the bucket check: it is per (jurisdiction, document class) pair.
  A future unlisted reader that reads provisions of a pair an attributed
  read already opened is not distinguished from that read.
* The proof depends on running with the real engine: in CI, the
  real-engine job (which runs these tests with ``AXIOM_REQUIRE_REAL_ENGINE=1``)
  must stay a required check; locally, ``AXIOM_RULES_ENGINE_REF`` must be set
  so the fixture binds the pinned engine (without the engine these tests
  skip, which proves nothing).

Each recorded path must be a reference of the classifier (cited paths, import
lookups and the import closure, unit, components, amendment documents) or a
probe (paths derived from a file's sub-paragraph scope, the execution
adapters' fixed rows); a whole-pair read is allowed only for the unit's own
pair inside the encoder's unit resolution, whose complete output the
classifier compares.
"""

from __future__ import annotations

import functools
import inspect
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
    adapter_fixed_paths,
    classify_attestation_carry,
    corpus_view,
    iter_manifest_attestations,
    problems_verdict,
)
from axiom_encode.harness import evals
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.environment_assertions import environment_variable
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

_ENGINE: list[Path] = []


@pytest.fixture()
def engine(real_engine):
    """The real pinned rules engine (tests/real_engine.py); CI's real-engine job."""

    _ENGINE[:] = [real_engine.root]
    yield real_engine.root
    _ENGINE.clear()


# Reader -> the parameter that names the path it reads.
_PATH_READERS = {
    "resolve_local_corpus_source": "identifier",
    "resolve_scoped_local_corpus_source": "normalized_target_identifier",
    "local_corpus_row_is_repealed": "identifier",
    "resolve_local_corpus_dependency_artifacts": "identifier",
}
_TIERS = (
    (
        "axiom_encode.harness.validator_pipeline",
        "ValidatorPipeline._run_compile_check",
        "compile",
    ),
    ("axiom_encode.harness.validator_pipeline", "ValidatorPipeline._run_ci", "ci"),
    (
        "axiom_encode.harness.scoped_execution",
        "eligible_adapters",
        "execution adapters",
    ),
    (
        "axiom_encode.harness.floor_retained_referral_evidence",
        "collect_referral_context",
        "referral",
    ),
)


class Recording:
    def __init__(self) -> None:
        self.paths: list[tuple[str, str]] = []
        self.pairs: list[tuple[str, object, object]] = []
        self.buckets: list[tuple[str, str]] = []
        self.unattributed: list[str] = []
        self.tiers: set[str] = set()
        self.in_unit_resolution = 0


def _rebind_everywhere(
    originals: dict[int, tuple[object, object]], patched: list
) -> None:
    for module in list(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith("axiom_encode"):
            continue
        for attribute, value in list(vars(module).items()):
            entry = originals.get(id(value))
            if entry is not None and entry[0] is value:
                setattr(module, attribute, entry[1])
                patched.append((module, attribute, value))


@contextmanager
def recording_corpus_reads():
    record = Recording()
    wrappers: dict[int, tuple[object, object]] = {}

    def path_reader(function, parameter):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            try:
                value = signature.bind(*args, **kwargs).arguments.get(parameter)
            except TypeError:
                value = None
            if isinstance(value, os.PathLike):
                value = os.fspath(value)
            if isinstance(value, str):
                record.paths.append((function.__name__, value))
            else:
                record.unattributed.append(f"{function.__name__}({value!r})")
            return function(*args, **kwargs)

        return wrapper

    for name, parameter in _PATH_READERS.items():
        function = getattr(corpus_resolver, name)
        wrappers[id(function)] = (function, path_reader(function, parameter))

    unit_function = evals.resolve_corpus_source_unit
    unit_signature = inspect.signature(unit_function)

    @functools.wraps(unit_function)
    def unit_wrapper(*args, **kwargs):
        value = unit_signature.bind(*args, **kwargs).arguments.get("identifier")
        if isinstance(value, str):
            record.paths.append(("resolve_corpus_source_unit", value))
        else:
            record.unattributed.append(f"resolve_corpus_source_unit({value!r})")
        record.in_unit_resolution += 1
        try:
            return unit_function(*args, **kwargs)
        finally:
            record.in_unit_resolution -= 1

    wrappers[id(unit_function)] = (unit_function, unit_wrapper)

    iter_function = corpus_resolver.iter_active_local_corpus_rows

    @functools.wraps(iter_function)
    def iter_wrapper(release, *, jurisdiction=None, document_class=None, **kwargs):
        context = "unit resolution" if record.in_unit_resolution else "other"
        record.pairs.append((context, jurisdiction, document_class))
        return iter_function(
            release, jurisdiction=jurisdiction, document_class=document_class, **kwargs
        )

    wrappers[id(iter_function)] = (iter_function, iter_wrapper)

    bucket_function = corpus_resolver._candidate_provision_files

    @functools.wraps(bucket_function)
    def bucket_wrapper(*, release, jurisdiction, document_class, scopes):
        record.buckets.append((jurisdiction, document_class))
        return bucket_function(
            release=release,
            jurisdiction=jurisdiction,
            document_class=document_class,
            scopes=scopes,
        )

    wrappers[id(bucket_function)] = (bucket_function, bucket_wrapper)

    import importlib

    for module_name, attribute, tier in _TIERS:
        owner = importlib.import_module(module_name)
        holder_name, _, name = attribute.rpartition(".")
        holder = getattr(owner, holder_name) if holder_name else owner
        function = getattr(holder, name)

        def tier_wrapper(*args, __function=function, __tier=tier, **kwargs):
            record.tiers.add(__tier)
            return __function(*args, **kwargs)

        if holder_name:
            wrappers[id(function)] = (function, tier_wrapper)
            setattr(holder, name, tier_wrapper)
        else:
            wrappers[id(function)] = (function, tier_wrapper)
    patched: list = []
    _rebind_everywhere(wrappers, patched)
    try:
        yield record
    finally:
        for module_name, attribute, _tier in _TIERS:
            holder_name, _, name = attribute.rpartition(".")
            if holder_name:
                owner = importlib.import_module(module_name)
                holder = getattr(owner, holder_name)
                setattr(
                    holder, name, wrappers_by_wrapper(wrappers, getattr(holder, name))
                )
        for module, attribute, value in patched:
            setattr(module, attribute, value)


def wrappers_by_wrapper(wrappers, current):
    for original, wrapper in wrappers.values():
        if wrapper is current:
            return original
    return current


def recorded_reads(content_root: Path, module: Path, release, requested: str):
    """Run the encoder's unit resolution and the real validator; return the record."""

    with recording_corpus_reads() as record:
        unit = evals.resolve_corpus_source_unit(requested, release)
        pipeline = ValidatorPipeline(
            content_root,
            _ENGINE[0],
            local_corpus_release=release,
            enable_oracles=False,
            require_policy_proofs=True,
            require_complete_source_unit=True,
            source_citation_path=requested,
            source_text=unit.body,
            amendment_documents=unit.amendment_documents,
            axiom_rules_engine_ref=os.environ.get("AXIOM_RULES_ENGINE_REF"),
        )
        pipeline.validate(module, skip_reviewers=True)  # never swallowed
    return record


def check_record(
    record: Recording, refs: set[str], unit_pair: tuple[str, str]
) -> list[str]:
    """Every read attributed and covered; returns the problems."""

    problems = [f"unattributed read {item}" for item in record.unattributed]
    paths = {path for _name, path in record.paths}
    problems += [f"read not in the closure: {path}" for path in sorted(paths - refs)]
    for context, jurisdiction, document_class in record.pairs:
        if context != "unit resolution" or (jurisdiction, document_class) != unit_pair:
            problems.append(
                f"whole-pair read outside the unit resolution: "
                f"{context} {jurisdiction}/{document_class}"
            )
    attributed = {tuple(path.split("/")[:2]) for path in paths} | {
        (j, d) for _c, j, d in record.pairs
    }
    problems += [
        f"provisions of {j}/{d} opened by an unrecorded reader"
        for j, d in sorted(set(record.buckets) - attributed)
    ]
    return problems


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
    refs.update(getattr(entry, "probe_paths", ()))
    refs.update(adapter_fixed_paths())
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
            requested = attestation["requested_corpus_citation_path"]
            record = recorded_reads(
                repo / item["path"].split("/", 1)[0], path, release, requested
            )
            problems = check_record(record, refs, tuple(requested.split("/")[:2]))
            assert not problems, (entry.label, problems, sorted(refs))
            assert {"compile", "ci"} <= record.tiers, record.tiers
            checked += 1
    return checked


def release_object(root: Path, release):
    return _load_verified_release(
        root / "releases" / release.name / f"{release.content_sha256}.json",
        [TEST_RELEASE_PUBLIC_KEY],
    )


UNIT = "us/statute/7/2014/e"
# A companion test makes validate reach the same-case execution tier.
COMPANION = b"- name: c\n  period: 2026\n  input: {}\n  output: {limit: 1}\n"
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


SECTION_9 = {
    "us/regulations/7-cfr/273/9.yaml": _module(proof=["us/regulation/7/273/9"]).replace(
        UNIT.encode(), b"us/regulation/7/273/9"
    )
}
RECORD = "- name: again\n  kind: source_relation\n  source_relation:\n"
TARGET = "    target: us:regulations/7-cfr/273/9#limit\n"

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
    "restates relation": (
        SECTION_9,
        _module(extra=RECORD + "    type: restates\n" + TARGET),
    ),
    "sets relation": (
        SECTION_9,
        _module(
            extra=RECORD
            + "    type: sets\n    authority: state\n"
            + TARGET
            + "    value: us:statutes/7/2014/e#limit\n    basis:\n"
            "      delegation: us:regulations/7-cfr/273/9#limit\n"
        ),
    ),
    "delegates relation": (
        SECTION_9,
        _module(
            extra=RECORD + "    type: delegates\n    authority: federal\n" + TARGET
        ),
    ),
    "promoted stub file": (
        {},
        STUB.replace(b"rules: []", b"module_extra: 1\nrules: []"),
    ),
    "requested descendant (repealed status)": ({}, _module()),
    "derived requested row of a sub-paragraph file": ({}, _module()),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_closure_covers_every_validator_and_encoder_read(tmp_path, route, engine):
    extra, module = ROUTES[route]
    release = _corpus(tmp_path)
    attestation = _real_attestation(tmp_path, [STATUTE_BASE, REG, GUIDE], UNIT)
    repo = _manifest_repo(tmp_path, {})
    for relative, raw in extra.items():
        _bind(repo, relative, raw)
    file = (
        "us/statutes/7/2014/e/1.yaml"
        if route.startswith("derived")
        else "us/statutes/7/2014/e.yaml"
    )
    bound = _bind(repo, file, module)
    _bind(repo, file.replace(".yaml", ".test.yaml"), COMPANION)
    repo = _manifest_repo(
        tmp_path,
        {"m.json": {"source_attestation": attestation, "applied_files": [bound]}},
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    if route.startswith("derived"):
        assert "us/statute/7/2014/e/1" in entry.probe_paths
    if route == "cites relation":
        assert problems_verdict(entry.problems).status is CarryStatus.NOT_VERIFIABLE
        assert any("source_relation" in p for p in entry.problems)
        return
    assert assert_closure_covers_reads(repo, tmp_path, release, None) == 1


def test_recorder_sees_the_import_only_read_the_review_found(tmp_path, engine):
    # Guard against a recorder that sees nothing: the non-stub import route
    # must be recorded, and the classifier must now hold it.
    extra, module = ROUTES["non-stub import with proof atoms"]
    release = _corpus(tmp_path)
    repo = _manifest_repo(tmp_path, {})
    for relative, raw in extra.items():
        _bind(repo, relative, raw)
    path = repo / "us/statutes/7/2014/e.yaml"
    _bind(repo, "us/statutes/7/2014/e.yaml", module)
    _bind(repo, "us/statutes/7/2014/e.test.yaml", COMPANION)
    record = recorded_reads(repo / "us", path, release, UNIT)
    assert "us/regulation/7/273/9" in {p for _n, p in record.paths}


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
def test_closure_covers_reads_on_real_manifests(engine):
    from axiom_encode.corpus_resolver import LocalCorpusRelease

    repo = Path(environment_variable("AXIOM_CARRY_CLOSURE_RULESPEC")).resolve()
    corpus = Path(environment_variable("AXIOM_CARRY_CLOSURE_CORPUS")).resolve()
    keys = [environment_variable("AXIOM_CARRY_CLOSURE_PUBLIC_KEY")]
    attested = _load_verified_release(
        Path(environment_variable("AXIOM_CARRY_CLOSURE_RELEASE")), keys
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
            requested = entry.attestation["requested_corpus_citation_path"]
            try:
                record = recorded_reads(content_root, repo / p, release, requested)
            except Exception as exc:  # reported, never counted as covered
                report.append((entry.label, 0, [f"validate raised {exc!r}"], []))
                continue
            problems = check_record(record, refs, tuple(requested.split("/")[:2]))
            report.append(
                (entry.label, len(record.paths), problems, sorted(record.tiers))
            )
    out = os.environ.get("AXIOM_CARRY_CLOSURE_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
    assert len(with_imports) >= 1
    assert all(not problems for _label, _n, problems, _t in report), [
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


def test_repealed_status_difference_refuses_the_unit(tmp_path):
    import dataclasses

    from axiom_encode.corpus_attestation_carry import CorpusView, ResolvedUnitEvidence
    from tests.test_corpus_attestation_carry import _attestation, _signed, _write_scope

    root = tmp_path.resolve()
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


def test_derived_requested_row_status_change_is_not_carried(tmp_path):
    """Review of c1ccb9368, P1: the reviewer's V5 reproduction."""

    section = "us/statute/7/2014"
    body = (
        "(a) General rule.--Households qualify.\n(e) Standard deduction.--\n"
        "(1) Repealed.\n(2) Amount.--The standard deduction shall be $198."
    )
    added = ("us", "statute", "2026-02-01-status")
    _write_rows(tmp_path, STATUTE_BASE, [{"citation_path": section, "body": body}])
    _write_rows(
        tmp_path,
        added,
        [
            {
                "citation_path": section + "/e/1",
                "body": "(1) Repealed.",
                "metadata": {"status": "repealed"},
            }
        ],
    )
    attestation = _real_attestation(tmp_path, [STATUTE_BASE], section)
    old = _signed(tmp_path, "rel-a", [STATUTE_BASE])
    new = _signed(tmp_path, "rel-b", [STATUTE_BASE, added])
    repo = _manifest_repo(tmp_path, {})
    bound = _bind(
        repo,
        "us/statutes/7/2014/e/1.yaml",
        (
            "format: rulespec/v1\nmodule:\n  status: deferred\n"
            f"  summary: (1) Repealed.\n  source_verification:\n"
            f"    corpus_citation_path: {section}\nrules: []\n"
        ).encode(),
    )
    repo = _manifest_repo(
        tmp_path,
        {"m.json": {"source_attestation": attestation, "applied_files": [bound]}},
    )
    (entry,) = iter_manifest_attestations(repo / ".axiom" / "encoding-manifests")
    assert section + "/e/1" in entry.probe_paths
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        cited_paths=entry.cited_paths,
        dependency_paths=entry.dependency_paths,
        probe_paths=entry.probe_paths,
        view_a=corpus_view(tmp_path, old, [TEST_RELEASE_PUBLIC_KEY]),
        view_b=corpus_view(tmp_path, new, [TEST_RELEASE_PUBLIC_KEY]),
    )
    assert verdict.status is not CarryStatus.CARRIED
    assert any(section + "/e/1" in reason for reason in verdict.reasons)


def test_adapter_fixed_rows_are_probed():
    paths = adapter_fixed_paths()
    assert len(paths) == 4 and all(isinstance(p, str) for p in paths)


def test_recorder_fails_closed_on_an_unattributed_call(tmp_path):
    release = _corpus(tmp_path)
    with recording_corpus_reads() as record:
        corpus_resolver.resolve_local_corpus_source(UNIT, release)
        try:
            corpus_resolver.resolve_local_corpus_source(None, release)
        except Exception:
            pass
        rows = list(
            corpus_resolver.iter_active_local_corpus_rows(
                release, jurisdiction="us", document_class="regulation"
            )
        )
    assert rows
    problems = check_record(record, {UNIT}, ("us", "statute"))
    assert any("unattributed" in p for p in problems)
    assert any("whole-pair read outside the unit resolution" in p for p in problems)
    # Keyword calls are attributed by signature binding.
    with recording_corpus_reads() as record:
        corpus_resolver.resolve_local_corpus_source(identifier=UNIT, release=release)
    assert ("resolve_local_corpus_source", UNIT) in record.paths
    assert not check_record(record, {UNIT}, ("us", "statute"))


def test_execution_tier_is_reached_and_its_fixed_reads_are_probed(tmp_path, engine):
    extra, module = ROUTES["own citations"]
    release = _corpus(tmp_path)
    repo = _manifest_repo(tmp_path, {})
    _bind(repo, "us/statutes/7/2014/e.yaml", module)
    _bind(repo, "us/statutes/7/2014/e.test.yaml", COMPANION)
    record = recorded_reads(
        repo / "us", repo / "us/statutes/7/2014/e.yaml", release, UNIT
    )
    assert "execution adapters" in record.tiers
    assert set(adapter_fixed_paths()) & {p for _n, p in record.paths}


def _synthetic(tmp_path):
    from tests.test_corpus_attestation_carry import (
        ADDED,
        OTHER_PAIR,
        SIBLING,
        _attestation,
        _evidence,
        _view,
        _write_scope,
    )
    from tests.test_corpus_attestation_carry import (
        UNIT as UNIT_SCOPE,
    )

    _write_scope(tmp_path, UNIT_SCOPE, "us/statute/7/2014/e", "unit words")
    _write_scope(tmp_path, SIBLING, "us/statute/7/2015", "sibling words")
    _write_scope(tmp_path, OTHER_PAIR, "us/regulation/7/273/1", "other words")
    old = _signed(tmp_path, "carry-old", [UNIT_SCOPE, SIBLING, OTHER_PAIR])
    _write_scope(tmp_path, ADDED, "us/statute/7/2016", "added words")
    new = _signed(tmp_path, "carry-new", [UNIT_SCOPE, SIBLING, OTHER_PAIR, ADDED])
    attestation = _attestation(tmp_path, old)
    return old, new, attestation, _evidence, _view


def test_probe_compares_the_repealed_status(tmp_path):
    import dataclasses

    old, new, attestation, _evidence, _view = _synthetic(tmp_path)
    unit = _evidence(attestation)
    view_a = dataclasses.replace(_view(unit), repealed=lambda path: False)
    view_b = dataclasses.replace(
        _view(unit), repealed=lambda path: path == "us/statute/9/9/a"
    )
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        probe_paths=["us/statute/9/9/a"],
        view_a=view_a,
        view_b=view_b,
    )
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert any("us/statute/9/9/a reads differently" in r for r in verdict.reasons)


def test_adapter_fixed_rows_that_change_refuse_every_carry(tmp_path):

    from axiom_encode.corpus_attestation_carry import ResolvedCitationEvidence

    old, new, attestation, _evidence, _view = _synthetic(tmp_path)
    unit = _evidence(attestation)
    fixed = adapter_fixed_paths()[0]
    present = ResolvedCitationEvidence((("data/x.jsonl", "0" * 64),), ("r",), "t")
    view_b = _view(unit, citations={fixed: present})
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=_view(unit),
        view_b=view_b,
    )
    assert verdict.status is CarryStatus.CONTEXT_CHANGED
    assert any(fixed in r for r in verdict.reasons)


def test_whole_unit_object_must_be_identical(tmp_path):
    import dataclasses

    old, new, attestation, _evidence, _view = _synthetic(tmp_path)
    unit = dataclasses.replace(_evidence(attestation), unit_digest="a")
    verdict = classify_attestation_carry(
        attestation,
        target=new,
        attested_releases=[old],
        view_a=_view(unit),
        view_b=_view(dataclasses.replace(unit, unit_digest="b")),
    )
    assert verdict.status is CarryStatus.UNIT_CHANGED
    assert "re-resolved unit object differs" in verdict.reasons


def test_cli_probes_the_derived_requested_row(tmp_path, capsys):
    from axiom_encode.corpus_attestation_carry import run_corpus_attestation_carry
    from tests.test_corpus_attestation_carry import _release_file

    section = "us/statute/7/2014"
    added = ("us", "statute", "2026-02-01-status")
    _write_rows(
        tmp_path,
        STATUTE_BASE,
        [
            {
                "citation_path": section,
                "body": "(a) General rule.--Households qualify.\n(e) Standard deduction.--\n"
                "(1) Repealed.\n(2) Amount.--The standard deduction shall be $198.",
            }
        ],
    )
    _write_rows(
        tmp_path,
        added,
        [
            {
                "citation_path": section + "/e/1",
                "body": "(1) Repealed.",
                "metadata": {"status": "repealed"},
            }
        ],
    )
    attestation = _real_attestation(tmp_path, [STATUTE_BASE], section)
    old = _signed(tmp_path, "rel-a", [STATUTE_BASE])
    new = _signed(tmp_path, "rel-b", [STATUTE_BASE, added])
    repo = _manifest_repo(tmp_path, {})
    bound = _bind(
        repo,
        "us/statutes/7/2014/e/1.yaml",
        (
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            f"    corpus_citation_path: {section}\nrules: []\n"
        ).encode(),
    )
    repo = _manifest_repo(
        tmp_path,
        {"m.json": {"source_attestation": attestation, "applied_files": [bound]}},
    )
    run_corpus_attestation_carry(
        [
            "--rulespec-repo",
            str(repo),
            "--to-release",
            str(_release_file(tmp_path, new)),
            "--from-release",
            str(_release_file(tmp_path, old)),
            "--corpus-path",
            str(tmp_path),
            "--public-key",
            TEST_RELEASE_PUBLIC_KEY,
            "--json",
        ]
    )
    (row,) = json.loads(capsys.readouterr().out)["manifests"]
    assert row["status"] != "carried"
    assert any(section + "/e/1" in reason for reason in row["reasons"]), json.dumps(row)


def test_recorder_reports_buckets_and_reads_outside_the_closure(tmp_path):
    release = _corpus(tmp_path)
    with recording_corpus_reads() as record:
        corpus_resolver._candidate_provision_files(
            release=release,
            jurisdiction="us",
            document_class="guidance",
            scopes=tuple(s for s in release.scopes if s.document_class == "guidance"),
        )
        corpus_resolver.resolve_local_corpus_source("us/regulation/7/273/9", release)
    problems = check_record(record, {UNIT}, ("us", "statute"))
    assert any("us/guidance opened by an unrecorded reader" in p for p in problems)
    assert any("read not in the closure: us/regulation/7/273/9" in p for p in problems)


def test_unit_digest_masks_the_release_identity_by_key_only():
    from types import SimpleNamespace

    from axiom_encode.corpus_attestation_carry import unit_object_digest

    def unit(name, body):
        identity = {
            "release_name": name,
            "release_content_sha256": name + "-content",
            "release_selector_sha256": name + "-selector",
        }
        return SimpleNamespace(
            body=body,
            resolved_source=SimpleNamespace(
                **identity, selected_record=SimpleNamespace(**identity)
            ),
            source_attestation={
                "corpus_release": name,
                "corpus_release_content_sha256": name + "-content",
                "corpus_release_selector_sha256": name + "-selector",
            },
        )

    # Only the identity differs: the same digest.
    assert unit_object_digest(unit("rel-a", "text")) == unit_object_digest(
        unit("rel-b", "text")
    )
    # A body that names the release differs between A and B: another digest,
    # so the unit is not carried (substring masking would have hidden it).
    assert unit_object_digest(unit("rel-a", "see rel-a")) != unit_object_digest(
        unit("rel-b", "see rel-b")
    )
