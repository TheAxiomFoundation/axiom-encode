"""Shared planning and materialization for canonical dependency stubs."""

from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.corpus_resolver import (
    CorpusSourceNotFoundError,
    LocalCorpusRelease,
    resolve_local_corpus_dependency_artifacts,
)
from axiom_encode.repo_routing import (
    _checkout_identity_memo_scope,
    canonical_rulespec_repo_name,
    find_policy_repo_root,
)
from axiom_encode.scan_memo import (
    ParseOutcome,
    TextFactsUnavailable,
    register_text_facts,
    scan_cache_enabled,
    text_facts,
)
from axiom_encode.yaml_serialization import safe_dump_yaml


@dataclass(frozen=True)
class ResolvedDefinedTerm:
    """One canonical legal term resolved to an import target."""

    term: str
    import_target: str
    symbol: str
    citation: str
    entity: str
    period: str
    dtype: str
    label: str


@dataclass(frozen=True)
class ResolvedCanonicalConcept:
    """One high-confidence nearby canonical concept resolved from the corpus."""

    term: str
    import_target: str
    symbol: str
    citation: str
    entity: str
    period: str
    dtype: str
    label: str
    rulespec_file: Path


_REGISTERED_DEFINED_TERM_PATTERNS: tuple[
    tuple[re.Pattern[str], ResolvedDefinedTerm], ...
] = (
    (
        re.compile(r"\bmixed-age couple\b", re.IGNORECASE),
        ResolvedDefinedTerm(
            term="mixed-age couple",
            import_target="legislation/ukpga/2002/16/section/3ZA/3#is_member_of_mixed_age_couple",
            symbol="is_member_of_mixed_age_couple",
            citation="State Pension Credit Act 2002 section 3ZA(3)",
            entity="Person",
            period="Day",
            dtype="Boolean",
            label=(
                "`mixed-age couple` -> import "
                "`legislation/ukpga/2002/16/section/3ZA/3#is_member_of_mixed_age_couple` "
                "(State Pension Credit Act 2002 section 3ZA(3))"
            ),
        ),
    ),
)

_REGISTERED_STUBS_BY_KEY = {
    (term.import_target.split("#", 1)[0], term.symbol): term
    for _, term in _REGISTERED_DEFINED_TERM_PATTERNS
}
_EMBEDDED_SOURCE_PATTERN = re.compile(r'\s*"""(.*?)"""\s*', re.DOTALL)
_MEANS_PATTERN = re.compile("means", re.IGNORECASE)
_QUOTED_DEFINITION_PATTERN = re.compile(
    r"[\"“]([^\"”]+)[\"”](?:\s+or\s+[\"“]([^\"”]+)[\"”])?\s+means\b",
    re.IGNORECASE,
)
_CORPUS_PROVISION_KINDS = {
    "guidance",
    "legislation",
    "policy",
    "regulation",
    "regulations",
    "rulemaking",
    "statute",
    "statutes",
}
_MAX_RULESPEC_CONTEXT_BYTES = 10 * 1024 * 1024
_RULESPEC_CONTEXT_SUFFIXES = frozenset({".yaml"})
_EXPLICIT_CONTEXT_SUFFIXES = frozenset(
    {".json", ".md", ".markdown", ".rst", ".text", ".txt", ".yaml", ".yml"}
)


class UnsafeRulespecContextPath(ValueError):
    """A context file escapes or uses indirection outside trusted RuleSpec roots."""


def validate_rulespec_context_file(
    path: Path,
    policy_root: Path,
) -> Path:
    """Return a safe regular RuleSpec context file.

    Context may come from the active policy root or a separate recognized
    ``rulespec-*`` checkout (for canonical cross-jurisdiction imports). Reject
    symlinks before reading or copying so repository content cannot redirect a
    model-bearing process to credentials such as ``/proc/self/environ``.
    """

    return _validate_context_file(
        path,
        policy_root,
        allow_explicit_path=False,
        allowed_suffixes=_RULESPEC_CONTEXT_SUFFIXES,
    )


def validate_explicit_context_file(path: Path, policy_root: Path) -> Path:
    """Return one bounded textual context file explicitly authorized by a caller."""

    return _validate_context_file(
        path,
        policy_root,
        allow_explicit_path=True,
        allowed_suffixes=_EXPLICIT_CONTEXT_SUFFIXES,
    )


def validate_rulespec_context_directory(
    path: Path,
    policy_root: Path,
) -> Path | None:
    """Return a contained non-symlink directory, or ``None`` when absent."""

    raw_path = Path(os.path.abspath(Path(path).expanduser()))
    raw_policy_root = Path(os.path.abspath(Path(policy_root).expanduser()))
    if raw_policy_root.is_symlink():
        raise UnsafeRulespecContextPath(
            f"RuleSpec context root is a symlink: {raw_policy_root}"
        )
    if not raw_policy_root.exists():
        return None
    try:
        resolved_policy_root = raw_policy_root.resolve(strict=True)
        relative = raw_path.relative_to(raw_policy_root)
    except (OSError, ValueError) as exc:
        raise UnsafeRulespecContextPath(
            f"RuleSpec context directory is outside {raw_policy_root}: {raw_path}"
        ) from exc

    cursor = resolved_policy_root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise UnsafeRulespecContextPath(
                f"RuleSpec context directory contains a symlink: {raw_path}"
            )
    if not cursor.exists():
        return None
    resolved = cursor.resolve(strict=True)
    try:
        resolved.relative_to(resolved_policy_root)
    except ValueError as exc:
        raise UnsafeRulespecContextPath(
            f"RuleSpec context directory escapes {resolved_policy_root}: {raw_path}"
        ) from exc
    if not resolved.is_dir():
        raise UnsafeRulespecContextPath(
            f"RuleSpec context path is not a directory: {raw_path}"
        )
    return resolved


def _validate_context_file(
    path: Path,
    policy_root: Path,
    *,
    allow_explicit_path: bool,
    allowed_suffixes: frozenset[str],
) -> Path:
    """Validate one model-readable file before any content access."""

    raw_path = Path(os.path.abspath(Path(path).expanduser()))
    raw_policy_root = Path(os.path.abspath(Path(policy_root).expanduser()))
    try:
        resolved_policy_root = raw_policy_root.resolve(strict=True)
    except OSError as exc:
        raise UnsafeRulespecContextPath(
            f"RuleSpec context root does not exist: {raw_policy_root}"
        ) from exc

    try:
        relative = raw_path.relative_to(raw_policy_root)
        allowed_root = resolved_policy_root
    except ValueError:
        try:
            resolved_path = raw_path.resolve(strict=True)
        except OSError as exc:
            raise UnsafeRulespecContextPath(
                f"RuleSpec context file does not exist: {raw_path}"
            ) from exc
        external_root = find_policy_repo_root(resolved_path)
        if external_root is None:
            if not allow_explicit_path:
                raise UnsafeRulespecContextPath(
                    "RuleSpec context file is outside the active policy root and "
                    f"a recognized RuleSpec checkout: {raw_path}"
                )
            allowed_root = Path(raw_path.anchor)
            relative = raw_path.relative_to(allowed_root)
        else:
            allowed_root = external_root.resolve(strict=True)
            try:
                relative = raw_path.relative_to(allowed_root)
            except ValueError as exc:
                raise UnsafeRulespecContextPath(
                    "RuleSpec context path uses indirection outside "
                    f"{allowed_root}: {raw_path}"
                ) from exc

    cursor = allowed_root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise UnsafeRulespecContextPath(
                f"RuleSpec context path contains a symlink: {raw_path}"
            )

    try:
        resolved = cursor.resolve(strict=True)
    except OSError as exc:
        raise UnsafeRulespecContextPath(
            f"RuleSpec context file does not exist: {raw_path}"
        ) from exc
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise UnsafeRulespecContextPath(
            f"RuleSpec context file escapes {allowed_root}: {raw_path}"
        ) from exc
    if resolved.suffix.lower() not in allowed_suffixes:
        expected = ", ".join(sorted(allowed_suffixes))
        raise UnsafeRulespecContextPath(
            f"Context file must use one of these suffixes ({expected}): {raw_path}"
        )
    if not resolved.is_file():
        raise UnsafeRulespecContextPath(
            f"RuleSpec context path is not a regular file: {raw_path}"
        )
    if resolved.stat().st_size > _MAX_RULESPEC_CONTEXT_BYTES:
        raise UnsafeRulespecContextPath(
            "RuleSpec context file exceeds the "
            f"{_MAX_RULESPEC_CONTEXT_BYTES}-byte safety limit: {raw_path}"
        )
    return resolved


def resolve_defined_terms_from_text(text: str) -> list[ResolvedDefinedTerm]:
    """Resolve registered legally-defined terms mentioned in source text."""
    resolved: list[ResolvedDefinedTerm] = []
    for pattern, term in _REGISTERED_DEFINED_TERM_PATTERNS:
        if pattern.search(text) and term not in resolved:
            resolved.append(term)
    return resolved


def resolve_canonical_concepts_from_text(
    text: str,
    corpus_root: Path,
    *,
    current_file: Path | None = None,
) -> list[ResolvedCanonicalConcept]:
    """Resolve high-confidence reusable legal concepts from nearby corpus files."""
    memoized = scan_cache_enabled()
    index: dict[str, list[ResolvedCanonicalConcept]] = {}
    with _checkout_identity_memo_scope() if memoized else contextlib.nullcontext():
        validated_corpus_root = validate_rulespec_context_directory(
            corpus_root,
            corpus_root,
        )
        if validated_corpus_root is None:
            return []

        for source_root_name in sorted(RULESPEC_ATOMIC_MODULE_ROOTS):
            source_root = validate_rulespec_context_directory(
                validated_corpus_root / source_root_name,
                validated_corpus_root,
            )
            if source_root is None:
                continue
            for candidate_file in sorted(source_root.rglob("*.yaml")):
                if candidate_file.name.endswith(".test.yaml"):
                    continue
                candidate_file = validate_rulespec_context_file(
                    candidate_file,
                    validated_corpus_root,
                )
                if (
                    current_file is not None
                    and candidate_file.resolve() == current_file.resolve()
                ):
                    continue

                # The unmemoized calls stay in this function, exactly as they
                # were before the memos, so the parse runs at the same stack
                # depth and a deeply nested module raises ``RecursionError`` in
                # the same cases with the memos on, off or absent.
                candidate: Any = _UNMEMOIZED
                if memoized:
                    candidate = _build_canonical_concept_candidate_memoized(
                        candidate_file,
                        validated_corpus_root,
                    )
                if candidate is _UNMEMOIZED:
                    candidate = _build_canonical_concept_candidate(
                        candidate_file,
                        validated_corpus_root,
                    )
                if candidate is None:
                    continue

                terms: Sequence[str] | None = None
                if memoized:
                    terms = _embedded_source_concept_terms_memoized(
                        candidate_file.read_text()
                    )
                if terms is None:
                    terms = _extract_defined_concept_terms_from_source(
                        _extract_embedded_source_text(candidate_file.read_text())
                    )
                for term in terms:
                    index.setdefault(term, []).append(
                        _with_concept_term(candidate, term)
                    )

    resolved: list[ResolvedCanonicalConcept] = []
    seen_targets: set[tuple[str, str]] = set()

    for term, candidates in index.items():
        if len(candidates) != 1:
            continue
        if not _source_text_mentions_term(text, term):
            continue

        candidate = candidates[0]
        key = (candidate.import_target, candidate.symbol)
        if key in seen_targets:
            continue
        seen_targets.add(key)
        resolved.append(candidate)

    return resolved


def find_registered_stub_specs(
    import_path: str,
    symbol_names: Sequence[str],
) -> list[ResolvedDefinedTerm]:
    """Return registered canonical stub specs for one unresolved import target."""
    normalized_import = import_path.strip().strip('"').strip("'")
    if normalized_import.endswith(".yaml"):
        normalized_import = str(Path(normalized_import).with_suffix(""))
    specs: list[ResolvedDefinedTerm] = []
    for symbol in symbol_names:
        spec = _REGISTERED_STUBS_BY_KEY.get((normalized_import, symbol))
        if spec is None:
            return []
        specs.append(spec)
    return specs


def import_target_to_relative_rulespec_path(import_target: str) -> Path:
    """Convert an import target like legislation/...#name into a .yaml path."""
    normalized = import_target.strip().strip('"').strip("'").split("#", 1)[0]
    if ":" in normalized:
        prefix, rest = normalized.split(":", 1)
        if re.fullmatch(r"[a-z][a-z0-9-]*", prefix) and rest:
            normalized = rest
    relative = Path(normalized)
    if (
        relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or not relative.parts
        or relative.parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS
    ):
        raise UnsafeRulespecContextPath(
            "RuleSpec dependency targets must be under one of the four atomic "
            f"module roots {sorted(RULESPEC_ATOMIC_MODULE_ROOTS)}: {import_target}"
        )
    if normalized.endswith(".yaml"):
        return relative
    return Path(f"{normalized}.yaml")


def build_registered_stub_content(specs: Sequence[ResolvedDefinedTerm]) -> str:
    """Return deterministic stub file content for one registered dependency file."""
    if not specs:
        raise ValueError("At least one stub spec is required")

    base_paths = {
        str(Path(spec.import_target.split("#", 1)[0]).with_suffix(""))
        if spec.import_target.split("#", 1)[0].endswith(".yaml")
        else spec.import_target.split("#", 1)[0]
        for spec in specs
    }
    if len(base_paths) != 1:
        raise ValueError(
            "All registered stub specs must belong to the same target file"
        )

    summary = (
        f"Canonical definition stub for `{specs[0].term}`. "
        f"Resolved to {specs[0].citation}."
        if len(specs) == 1
        else "Canonical definition stubs. Resolved to "
        + ", ".join(sorted({spec.citation for spec in specs}))
        + "."
    )
    payload = {
        "format": "rulespec/v1",
        "module": {
            "summary": summary,
            "status": "stub",
        },
        "rules": [
            {
                "name": spec.symbol,
                "kind": "derived",
                "entity": spec.entity,
                "period": spec.period,
                "dtype": spec.dtype,
                "versions": [
                    {
                        "effective_from": "0001-01-01",
                        "formula": "false" if spec.dtype == "Boolean" else "0",
                    }
                ],
            }
            for spec in specs
        ],
    }
    return safe_dump_yaml(payload, sort_keys=False)


def materialize_registered_stub(
    root: Path,
    specs: Sequence[ResolvedDefinedTerm],
    *,
    prefix: Path | None = None,
) -> Path:
    """Write one deterministic canonical stub file under the given root."""
    if not specs:
        raise ValueError("At least one stub spec is required")

    relative_path = import_target_to_relative_rulespec_path(specs[0].import_target)
    target = (
        root / prefix / relative_path if prefix is not None else root / relative_path
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build_registered_stub_content(specs))
    return target


def rulespec_content_has_stub_status(content: str) -> bool:
    """Return whether a RuleSpec file declares `module.status: stub`."""
    with contextlib.suppress(
        yaml.YAMLError, TypeError, ValueError, AttributeError, NameError
    ):
        payload = yaml.safe_load(content)
        if isinstance(payload, dict):
            module = payload.get("module")
            if isinstance(module, dict):
                return str(module.get("status", "")).strip() == "stub"
    return False


def rulespec_file_has_stub_status(rules_file: Path) -> bool:
    """Return whether a RuleSpec file exists and declares `module.status: stub`."""
    try:
        return rules_file.exists() and rulespec_content_has_stub_status(
            rules_file.read_text()
        )
    except OSError:
        return False


def has_corpus_provision_for_import_target(
    import_target: str,
    rules_repo_root: Path,
    *,
    corpus_release: LocalCorpusRelease,
) -> bool:
    """Return whether the import target has a local corpus.provisions row."""
    return bool(
        find_corpus_provision_artifacts(
            import_target,
            rules_repo_root,
            corpus_release=corpus_release,
        )
    )


def find_corpus_provision_artifacts(
    import_target: str,
    rules_repo_root: Path,
    *,
    corpus_release: LocalCorpusRelease,
) -> list[Path]:
    """Locate active corpus artifacts that resolve the import target.

    Resolution is delegated to the shared corpus resolver so dependency checks
    use the same verified release object, ambiguity handling, and parent slicing as
    generation and validation. A malformed or ambiguous corpus fails closed
    instead of being mistaken for authoritative source coverage.
    """
    artifacts: list[Path] = []
    seen: set[Path] = set()
    citation_paths = _candidate_corpus_paths_for_import_target(
        import_target,
        rules_repo_root,
    )
    if not citation_paths:
        return []
    try:
        resolved_artifacts = resolve_local_corpus_dependency_artifacts(
            citation_paths[0],
            corpus_release,
        )
    except CorpusSourceNotFoundError:
        return []
    for resolved in resolved_artifacts:
        if resolved not in seen:
            seen.add(resolved)
            artifacts.append(resolved)
    return artifacts


def _candidate_corpus_paths_for_import_target(
    import_target: str,
    rules_repo_root: Path,
) -> tuple[str, ...]:
    normalized = import_target.strip().strip('"').strip("'").split("#", 1)[0]
    if normalized.endswith(".yaml"):
        normalized = str(Path(normalized).with_suffix(""))
    normalized = normalized.strip("/")
    if not normalized:
        return ()

    if _looks_like_corpus_citation_path(normalized):
        primary = normalized
    else:
        jurisdiction = _jurisdiction_for_rules_repo(rules_repo_root)
        relative = normalized
        if ":" in normalized:
            prefix, relative = normalized.split(":", 1)
            if prefix.strip():
                jurisdiction = prefix.strip()

        parts = Path(relative).parts
        if not parts:
            return ()
        kind, rest = _corpus_kind_and_rest(parts)
        primary = "/".join((jurisdiction, kind, *rest))

    return (primary.strip().strip("/"),)


def _looks_like_corpus_citation_path(identifier: str) -> bool:
    parts = identifier.split("/")
    # ``jurisdiction:root/...`` and bare ``root/...`` import targets are
    # RuleSpec paths, not corpus citations, even when the next segment names a
    # corpus kind (``policies/rulemaking/...``).
    return (
        len(parts) >= 3
        and ":" not in parts[0]
        and parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS
        and parts[1] in _CORPUS_PROVISION_KINDS
    )


def _jurisdiction_for_rules_repo(rules_repo_root: Path) -> str:
    name = (
        canonical_rulespec_repo_name(Path(rules_repo_root))
        or Path(rules_repo_root).resolve().name
    )
    if name.startswith("rulespec-"):
        return name.removeprefix("rulespec-")
    return "us"


def _corpus_kind_and_rest(parts: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    head = parts[0]
    if head in {"statute", "statutes"}:
        return "statute", parts[1:]
    if head in {"regulation", "regulations"}:
        return "regulation", parts[1:]
    if head in {"policy", "policies"}:
        if len(parts) >= 3 and parts[1] == "rulemaking":
            # policies/rulemaking/ is the reserved output namespace for
            # <jurisdiction>/rulemaking/... (Federal Register) sources.
            return "rulemaking", parts[2:]
        return "policy", parts[1:]
    if head == "rulemaking":
        return "rulemaking", parts[1:]
    if head in {"guidance", "legislation"}:
        return head, parts[1:]
    return "policy", parts


def _extract_embedded_source_text(content: str) -> str:
    with contextlib.suppress(yaml.YAMLError, TypeError, ValueError):
        payload = yaml.safe_load(content)
        if isinstance(payload, dict):
            module = payload.get("module")
            if isinstance(module, dict):
                summary = module.get("summary")
                if isinstance(summary, str) and summary.strip():
                    return summary.strip()
    match = _EMBEDDED_SOURCE_PATTERN.match(content)
    return match.group(1).strip() if match else ""


def _extract_defined_concept_terms_from_source(source_text: str) -> list[str]:
    terms: list[str] = []
    for match in _QUOTED_DEFINITION_PATTERN.finditer(source_text):
        for group in match.groups():
            raw = " ".join((group or "").split()).strip()
            normalized = _normalize_concept_term(group)
            if not normalized or not _is_high_confidence_term(raw):
                continue
            if normalized not in terms:
                terms.append(normalized)
    return terms


def _normalize_concept_term(term: str | None) -> str:
    if not term:
        return ""
    return " ".join(term.split()).strip().lower()


def _is_high_confidence_term(raw_term: str) -> bool:
    if not raw_term:
        return False
    if len(raw_term.split()) >= 2:
        return True
    return raw_term.isupper()


def _source_text_mentions_term(source_text: str, term: str) -> bool:
    if not term:
        return False
    escaped = re.escape(term)
    patterns = (
        rf"[\"“]{escaped}[\"”]",
        rf"(?im)^\s*{escaped}(?=$|[\s),.;:])",
        rf"\b(?:a|an|the|this|that|these|those|such|any|each|every)\s+{escaped}(?=$|[\s),.;:])",
        rf"\b(?:of|for|to|by|in|from|with|under|on|into)\s+(?:(?:a|an|the|this|that|these|those)\s+)?{escaped}(?=$|[\s),.;:])",
    )
    return any(
        re.search(pattern, source_text, flags=re.IGNORECASE) for pattern in patterns
    )


def _build_canonical_concept_candidate(
    candidate_file: Path,
    corpus_root: Path,
) -> ResolvedCanonicalConcept | None:
    content = candidate_file.read_text()
    source_text = _extract_embedded_source_text(content)
    if not source_text:
        return None

    metadata = _extract_principal_symbol_metadata(content)
    if metadata is None:
        return None

    return _canonical_concept_candidate_for_path(
        candidate_file,
        corpus_root,
        source_text=source_text,
        metadata=metadata,
    )


def _canonical_concept_candidate_for_path(
    candidate_file: Path,
    corpus_root: Path,
    *,
    source_text: str,
    metadata: tuple[str, str, str, str],
) -> ResolvedCanonicalConcept | None:
    symbol, entity, period, dtype = metadata
    try:
        relative = candidate_file.resolve().relative_to(corpus_root.resolve())
    except ValueError:
        return None

    if not relative.parts or relative.parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS:
        return None

    citation = _first_nonempty_line(source_text) or relative.as_posix()
    import_base = relative.with_suffix("").as_posix()
    repo_name = canonical_rulespec_repo_name(candidate_file)
    if repo_name and len(repo_name) > len("rulespec-"):
        import_base = f"{repo_name.removeprefix('rulespec-')}:{import_base}"
    return ResolvedCanonicalConcept(
        term="",
        import_target=f"{import_base}#{symbol}",
        symbol=symbol,
        citation=citation,
        entity=entity,
        period=period,
        dtype=dtype,
        label="",
        rulespec_file=candidate_file,
    )


@dataclass(frozen=True)
class _ConceptFileFacts:
    """Text-only facts of one module, equal to the unmemoized helpers' results."""

    source_text: str
    principal: tuple[str, str, str, str] | None
    terms: tuple[str, ...]


_CONCEPT_FILE_FACTS = "canonical-concept-file-facts"

# Returned by a memoized helper that has no value for this text.
_UNMEMOIZED = object()


def _concept_file_facts(content: str) -> _ConceptFileFacts | None:
    """Return the module's text facts, or ``None`` to run the helpers instead.

    One parse serves both the embedded-source and the principal-symbol reads
    (and the other registered scans; see ``axiom_encode.scan_memo``). ``None``
    means the memos are off or some step raised an exception that the helpers
    do not suppress; nothing is memoized and the caller runs the original
    helpers, which raise it again from the same place.
    """

    try:
        return text_facts(content, _CONCEPT_FILE_FACTS)
    except TextFactsUnavailable:
        return None


def _compute_concept_file_facts(
    content: str,
    outcome: ParseOutcome,
) -> _ConceptFileFacts:
    """The helpers' results for one text, from one parse outcome.

    ``_extract_embedded_source_text`` and ``_extract_principal_symbol_metadata``
    both suppress ``yaml.YAMLError``, ``TypeError`` and ``ValueError`` from the
    parse; any other parse error is re-raised so that no value is memoized.
    """

    parsed = outcome.error is None
    if not parsed and not isinstance(
        outcome.error, (yaml.YAMLError, TypeError, ValueError)
    ):
        raise outcome.error  # type: ignore[misc]
    payload = outcome.payload

    # ``_extract_embedded_source_text``
    source_text = ""
    if parsed and isinstance(payload, dict):
        module = payload.get("module")
        if isinstance(module, dict):
            summary = module.get("summary")
            if isinstance(summary, str) and summary.strip():
                source_text = summary.strip()
    if not source_text:
        match = _EMBEDDED_SOURCE_PATTERN.match(content)
        source_text = match.group(1).strip() if match else ""

    # ``_extract_principal_symbol_metadata``
    principal: tuple[str, str, str, str] | None = None
    if parsed and isinstance(payload, dict) and isinstance(payload.get("rules"), list):
        for rule in payload["rules"]:
            if not isinstance(rule, dict):
                continue
            name = str(rule.get("name") or "").strip()
            entity = str(rule.get("entity") or "").strip()
            period = str(rule.get("period") or "").strip()
            dtype = str(rule.get("dtype") or "").strip()
            if name and entity and period and dtype:
                principal = (name, entity, period, dtype)

    return _ConceptFileFacts(
        source_text=source_text,
        principal=principal,
        terms=tuple(_extract_defined_concept_terms_from_source(source_text)),
    )


register_text_facts(_CONCEPT_FILE_FACTS, _compute_concept_file_facts)


def _embedded_source_concept_terms_memoized(content: str) -> Sequence[str] | None:
    """Return the memoized terms; ``None`` means the caller runs the helpers."""

    facts = _concept_file_facts(content)
    if facts is None:
        return None
    return facts.terms


def _build_canonical_concept_candidate_memoized(
    candidate_file: Path,
    corpus_root: Path,
) -> Any:
    """``_build_canonical_concept_candidate`` with the text facts memoized.

    Everything that depends on the path (containment, the import base, the
    repository name) is computed on every call, as the original does.
    Returns ``_UNMEMOIZED`` when there are no text facts; the scan then calls
    ``_build_canonical_concept_candidate`` itself.
    """

    content = candidate_file.read_text()
    if "\\" not in content and not _MEANS_PATTERN.search(content):
        return None
    facts = _concept_file_facts(content)
    if facts is None:
        return _UNMEMOIZED
    if not facts.source_text:
        return None
    if facts.principal is None:
        return None
    return _canonical_concept_candidate_for_path(
        candidate_file,
        corpus_root,
        source_text=facts.source_text,
        metadata=facts.principal,
    )


def _extract_principal_symbol_metadata(
    content: str,
) -> tuple[str, str, str, str] | None:
    with contextlib.suppress(yaml.YAMLError, TypeError, ValueError):
        payload = yaml.safe_load(content)
        if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
            return None
        principal: tuple[str, str, str, str] | None = None
        for rule in payload["rules"]:
            if not isinstance(rule, dict):
                continue
            name = str(rule.get("name") or "").strip()
            entity = str(rule.get("entity") or "").strip()
            period = str(rule.get("period") or "").strip()
            dtype = str(rule.get("dtype") or "").strip()
            if name and entity and period and dtype:
                principal = (name, entity, period, dtype)
        return principal
    return None


def _first_nonempty_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def _with_concept_term(
    candidate: ResolvedCanonicalConcept,
    term: str,
) -> ResolvedCanonicalConcept:
    return ResolvedCanonicalConcept(
        term=term,
        import_target=candidate.import_target,
        symbol=candidate.symbol,
        citation=candidate.citation,
        entity=candidate.entity,
        period=candidate.period,
        dtype=candidate.dtype,
        label=(
            f"`{term}` -> import `{candidate.import_target}` ({candidate.citation})"
        ),
        rulespec_file=candidate.rulespec_file,
    )
