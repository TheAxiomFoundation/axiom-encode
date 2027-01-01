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
    """A defining file, with a #symbol and its metadata only for a unique fit."""

    term: str
    import_target: str
    symbol: str | None
    citation: str
    entity: str | None
    period: str | None
    dtype: str | None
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
    index: dict[str, list[tuple[Path, _ConceptFileFacts]]] = {}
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

                content = candidate_file.read_text()
                if (
                    memoized
                    and "\\" not in content
                    and not _MEANS_PATTERN.search(content)
                ):
                    continue
                facts = _read_concept_file_facts(content, memoized=memoized)
                if facts.outputs is None:
                    continue
                for term in facts.terms:
                    index.setdefault(term, []).append((candidate_file, facts))

        resolved: list[ResolvedCanonicalConcept] = []
        for term, candidates in index.items():
            if len(candidates) != 1 or not _source_text_mentions_term(text, term):
                continue
            path, facts = candidates[0]
            resolved.append(
                _resolve_concept_term(term, path, validated_corpus_root, facts)
            )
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


@dataclass(frozen=True)
class _ConceptOutput:
    name: str
    entity: str
    period: str
    dtype: str
    description: str


@dataclass(frozen=True)
class _ConceptFileFacts:
    """Only malformed documents lack an output list. A valid list can be empty."""

    source_text: str
    outputs: tuple[_ConceptOutput, ...] | None
    terms: tuple[str, ...]


_CONCEPT_FILE_FACTS = "canonical-concept-file-facts"


def _read_concept_file_facts(content: str, *, memoized: bool) -> _ConceptFileFacts:
    if memoized:
        facts = _concept_file_facts(content)
        if facts is not None:
            return facts
    return _compute_concept_file_facts(content, _parse_concept_module(content))


def _parse_concept_module(content: str) -> ParseOutcome:
    # Keep safe_load two frames below the resolver, including on memo fallback.
    # Changing the depth changes which nested modules raise RecursionError.
    try:
        return ParseOutcome(yaml.safe_load(content), None)
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        return ParseOutcome(None, exc)


def _concept_file_facts(content: str) -> _ConceptFileFacts | None:
    """Return cached text facts, or None to parse at the original stack depth."""
    try:
        return text_facts(content, _CONCEPT_FILE_FACTS)
    except TextFactsUnavailable:
        return None


def _compute_concept_file_facts(
    content: str,
    outcome: ParseOutcome,
) -> _ConceptFileFacts:
    """Extract the same immutable facts from either parser's result."""
    if outcome.error is not None and not isinstance(
        outcome.error, (yaml.YAMLError, TypeError, ValueError)
    ):
        raise outcome.error
    payload = outcome.payload
    source_text = ""
    if isinstance(payload, dict):
        module = payload.get("module")
        if isinstance(module, dict):
            summary = module.get("summary")
            if isinstance(summary, str) and summary.strip():
                source_text = summary.strip()
    if not source_text:
        match = _EMBEDDED_SOURCE_PATTERN.match(content)
        source_text = match.group(1).strip() if match else ""

    terms = tuple(_extract_defined_concept_terms_from_source(source_text))
    outputs: list[_ConceptOutput] = []
    if terms and isinstance(payload, dict) and isinstance(payload.get("rules"), list):
        for rule in payload["rules"]:
            if not isinstance(rule, dict):
                continue
            name = str(rule.get("name") or "").strip()
            entity = str(rule.get("entity") or "").strip()
            period = str(rule.get("period") or "").strip()
            dtype = str(rule.get("dtype") or "").strip()
            if name and entity and period and dtype:
                description = rule.get("description")
                outputs.append(
                    _ConceptOutput(
                        name,
                        entity,
                        period,
                        dtype,
                        description if isinstance(description, str) else "",
                    )
                )

    return _ConceptFileFacts(
        source_text=source_text,
        outputs=tuple(outputs) if isinstance(payload, dict) else None,
        terms=terms,
    )


register_text_facts(_CONCEPT_FILE_FACTS, _compute_concept_file_facts)


def _first_nonempty_line(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


# A prefix must be a known scope. Accepting an arbitrary leading word would,
# for example, turn adjusted_net_capital_gain into a second net_capital_gain.
_PROGRAM_PREFIXES = frozenset(
    {
        "chip",
        "ctc",
        "eitc",
        "food_excise",
        "liheap",
        "medicaid",
        "medicare",
        "niit",
        "snap",
        "social_security",
        "ssdi",
        "ssi",
        "tanf",
        "wic",
    }
)


def _concept_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def _plural(word: str) -> str:
    if word == "child":
        return "children"
    if re.search(r"[^aeiou]y$", word):
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def _concept_prefix(prefix: str, jurisdiction: str) -> bool:
    if not prefix or prefix in _PROGRAM_PREFIXES:
        return True
    codes = _concept_words(jurisdiction)
    for scope in {*codes, "_".join(codes)}:
        if prefix == scope or (
            prefix.startswith(scope + "_")
            and prefix.removeprefix(scope + "_") in _PROGRAM_PREFIXES
        ):
            return True
    return False


def _description_states_term(description: str, words: list[str]) -> bool:
    # Require a boundary that ends the subject. "Income tax" and "income for
    # subpart B only" both start with "income" but state different concepts.
    if not description:
        return False
    phrase = r"[\s,_‐‑–-]+".join(map(re.escape, words))
    subject = rf'["“]?{phrase}["”]?'
    text = " ".join(description.casefold().split())
    return bool(
        re.match(
            rf"(?:(?:defines|definition of) )?(?:the )?(?:term )?{subject}"
            r"(?:$|[.:,]| (?:is|are|means|equals|under|as defined|as determined)\b)",
            text,
        )
        or re.search(rf"\bthe term {subject} (?:means|is defined as)\b", text)
    )


def _matching_concept_output(
    term: str, outputs: tuple[_ConceptOutput, ...], jurisdiction: str
) -> _ConceptOutput | None:
    """A unique whole name or defining description, never a positional guess."""
    words = _concept_words(term)
    if not words:
        return None
    term_name = "_".join(words)
    match = None
    for output in outputs:
        name = _concept_words(output.name)
        if name and (
            name[-1] == _plural(words[-1]) or _plural(name[-1]) == words[-1]
        ):
            name[-1] = words[-1]
        # A description can explain an opaque name. When the name already
        # contains the term, a qualifier or transformation disqualifies it.
        prefix, found, suffix = ("_" + "_".join(name) + "_").partition(
            f"_{term_name}_"
        )
        if found:
            if suffix or not _concept_prefix(prefix.lstrip("_"), jurisdiction):
                continue
        elif not _description_states_term(output.description, words):
            continue
        if match is not None:
            return None
        match = output
    return match


def _resolve_concept_term(
    term: str, path: Path, root: Path, facts: _ConceptFileFacts
) -> ResolvedCanonicalConcept:
    relative = path.relative_to(root)
    citation = _first_nonempty_line(facts.source_text) or relative.as_posix()
    import_base = relative.with_suffix("").as_posix()
    repo_name = canonical_rulespec_repo_name(path)
    jurisdiction = repo_name.removeprefix("rulespec-") if repo_name else ""
    if jurisdiction:
        import_base = f"{jurisdiction}:{import_base}"

    output = _matching_concept_output(term, facts.outputs or (), jurisdiction)
    target = f"{import_base}#{output.name}" if output else import_base
    return ResolvedCanonicalConcept(
        term=term,
        import_target=target,
        symbol=output.name if output else None,
        citation=citation,
        entity=output.entity if output else None,
        period=output.period if output else None,
        dtype=output.dtype if output else None,
        label=(
            f"`{term}` -> import `{target}` ({citation})"
            if output
            else f"`{term}` -> inspect `{target}`"
        ),
        rulespec_file=path,
    )
