"""Invocation-local, pinned Explain evidence; never a source-proof substitute.

Only an ordinary single-root module closure is supported. Unsupported callers
retain their existing validation, without receiving execution evidence.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import time
import weakref
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterator

import yaml

_MATERIALIZED_CAPTURES: dict[int, weakref.ReferenceType] = {}


def _materialized_capture(capture: Any) -> bool:
    reference = _MATERIALIZED_CAPTURES.get(id(capture))
    return reference is not None and reference() is capture


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def case_key(case: dict[str, Any]) -> str | None:
    def supported(value: Any) -> bool:
        if value is None or type(value) in (str, bool, int, float):
            return True
        if isinstance(value, list):
            return all(supported(v) for v in value)
        if isinstance(value, dict):
            return all(type(k) is str and supported(v) for k, v in value.items())
        return False

    if not supported(case):
        return None
    try:
        return digest(
            json.dumps(
                case, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
    except (ValueError, TypeError):
        return None


def _payload(raw: bytes) -> dict[str, Any]:
    from .validator_pipeline import _safe_load_unique_keys

    if any(
        isinstance(t, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken))
        for t in yaml.scan(raw)
    ):
        raise ValueError("source aliases are outside the execution snapshot contract")
    value = _safe_load_unique_keys(raw.decode())
    if not isinstance(value, dict) or value.get("format") != "rulespec/v1":
        raise ValueError("ordinary RuleSpec required")
    module = value.get("module")
    if not isinstance(module, dict) or module.get("kind") == "composition":
        raise ValueError("composition cannot supply same-case evidence")
    imports = value.get("imports", [])
    if not isinstance(imports, list) or not all(isinstance(x, str) for x in imports):
        raise ValueError("literal import list required")
    return value


def _formula_names(text: str) -> set[str] | None:
    from . import source_completeness as s

    node = s._parse_first_formula_branch_node(text)
    if node is not None:
        if text[: node.start].strip() or text[node.end :].strip():
            return None
        parts = [_formula_names(part) for part in (*node.selectors, *node.choices)]
        return None if any(p is None for p in parts) else set().union(*parts)
    expression = s._parse_formula_expression(text)
    return (
        None
        if expression is None
        else {n.id for n in ast.walk(expression) if isinstance(n, ast.Name)}
    )


def _has_consumer(
    pipe: Any, content: str, payload: dict[str, Any], imports: set[str]
) -> bool:
    """Cheap proof-bound dependency test before any clone or compilation."""
    from . import source_completeness as s

    sources = pipe._proof_source_texts_for_rulespec_content(
        content, source_texts=pipe._source_texts_for_rulespec_content(content)
    )
    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, list) or not all(
        isinstance(r, dict) for r in raw_rules
    ):
        return False
    rules = {r["name"]: r for r in raw_rules if isinstance(r.get("name"), str)}
    edges: dict[str, set[str]] = {}
    for name, rule in rules.items():
        names: set[str] = set()
        versions = rule.get("versions", [])
        if not isinstance(versions, list):
            return False
        for version in versions:
            if not isinstance(version, dict) or not isinstance(
                version.get("formula"), str
            ):
                continue
            found = _formula_names(version["formula"])
            if found is not None:
                names.update(found)
        edges[name] = names

    def reaches(name: str, seen: set[str]) -> bool:
        if name in seen:
            return False
        return bool(edges.get(name, set()) & imports) or any(
            reaches(n, seen | {name}) for n in edges.get(name, set()) if n in rules
        )

    for name, rule in rules.items():
        if rule.get("kind") != "derived" or not reaches(name, set()):
            continue
        metadata = rule.get("metadata")
        proof = metadata.get("proof") if isinstance(metadata, dict) else None
        atoms = proof.get("atoms") if isinstance(proof, dict) else None
        if not isinstance(atoms, list):
            continue
        for atom in atoms:
            if not isinstance(atom, dict) or atom.get("kind") != "formula":
                continue
            source = atom.get("source")
            if not isinstance(source, dict):
                continue
            citation, excerpt = (
                source.get("corpus_citation_path"),
                source.get("excerpt"),
            )
            if not isinstance(citation, str):
                continue
            body = sources.get(citation) if sources else None
            if (
                not isinstance(body, str)
                or not isinstance(excerpt, str)
                or not excerpt
                or body.count(excerpt) != 1
            ):
                continue
            with s._proven_household_size_row_scope(body):
                states_computation = s.source_states_explicit_computation(excerpt)
            if states_computation:
                return True
            rows = s._unconflicted_printed_rows(body, (), corpus_citation_path=citation)
            start = body.index(excerpt)
            if rows and any(
                start <= a < b <= start + len(excerpt) for a, b in rows.additions
            ):
                return True
    return False


def _directory_identity(path: Path) -> tuple[int, int]:
    # Reject aliases before resolving; a symlink must not launder an origin.
    if path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError("execution origin must be an exact directory")
    directory_stat = path.stat()
    return directory_stat.st_dev, directory_stat.st_ino


def _checkout_head(root: Path) -> str:
    lines = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=10,
    ).splitlines()
    if (
        len(lines) != 2
        or Path(lines[0]) != root
        or not re.fullmatch(r"[0-9a-f]{40}", lines[1])
    ):
        raise ValueError("execution origin is not a checkout root")
    return lines[1]


@dataclass(frozen=True)
class ExecutionOverlayOrigin:
    """Private staging capability: Git base is separate from candidate bytes.

    Only trusted eval/apply staging constructs this; no RuleSpec or environment
    field can grant it. Closure files and all ordinary checks still use overlay.
    """

    source_content_root: Path
    overlay_content_root: Path
    git_head: str
    directory_identities: tuple[tuple[int, int], ...]

    def fresh(self, root: Path) -> bool:
        from axiom_encode.repo_routing import canonical_rulespec_root_identity

        try:
            source, overlay = self.source_content_root, self.overlay_content_root
            identity = canonical_rulespec_root_identity(source)
            return (
                root == overlay.parent
                and source.parent != overlay.parent
                and identity is not None
                and canonical_rulespec_root_identity(overlay) == identity
                and tuple(
                    _directory_identity(p)
                    for p in (source.parent, source, overlay.parent, overlay)
                )
                == self.directory_identities
                and _checkout_head(source.parent) == self.git_head
            )
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            return False


@dataclass(frozen=True)
class ExecutionGitOrigin:
    """Original checkout identity captured before the trusted staging copy."""

    source_content_root: Path
    git_head: str
    directory_identities: tuple[tuple[int, int], ...]

    def fresh(self) -> bool:
        try:
            source = self.source_content_root
            return (
                tuple(_directory_identity(p) for p in (source.parent, source))
                == self.directory_identities
                and _checkout_head(source.parent) == self.git_head
            )
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            subprocess.SubprocessError,
        ):
            return False


def capture_execution_git_origin(
    source_content_root: Path,
) -> ExecutionGitOrigin | None:
    from axiom_encode.repo_routing import canonical_rulespec_root_identity

    try:
        source = Path(source_content_root)
        if canonical_rulespec_root_identity(source) is None:
            return None
        origin = ExecutionGitOrigin(
            source,
            _checkout_head(source.parent),
            tuple(_directory_identity(p) for p in (source.parent, source)),
        )
        return origin if origin.fresh() else None
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
        return None


def bind_execution_overlay_origin(
    original: ExecutionGitOrigin | None, overlay_content_root: Path
) -> ExecutionOverlayOrigin | None:
    """Bind the staged copy only if its pre-copy Git identity is still current."""
    try:
        if not isinstance(original, ExecutionGitOrigin) or not original.fresh():
            return None
        source, overlay = original.source_content_root, Path(overlay_content_root)
        origin = ExecutionOverlayOrigin(
            source,
            overlay,
            original.git_head,
            original.directory_identities
            + tuple(_directory_identity(p) for p in (overlay.parent, overlay)),
        )
        return origin if origin.fresh(overlay.parent) else None
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError):
        return None


def _file_matches(path: Path, raw: bytes) -> bool:
    """Do not accept a same-byte symlink or a replaced file during reading."""
    try:
        if path.resolve(strict=True) != path:
            return False
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode):
            return False
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            opened = os.fstat(stream.fileno())
            data = stream.read(len(raw) + 1)
        after = path.lstat()
        return (
            stat.S_ISREG(after.st_mode)
            and (before.st_dev, before.st_ino)
            == (opened.st_dev, opened.st_ino)
            == (after.st_dev, after.st_ino)
            and path.resolve(strict=True) == path
            and data == raw
        )
    except (OSError, ValueError):
        return False


@dataclass(frozen=True)
class ClosureFile:
    relative: str
    original: Path
    raw: bytes


@dataclass(frozen=True)
class CaseExecution:
    case_sha256: str
    request_json: str
    response_json: str
    case_index: int | None = None


def strict_explain_metadata(request: dict[str, Any], response: dict[str, Any]) -> bool:
    """Accept only closed explain metadata and a corroborated strict binding."""
    metadata = response.get("metadata")
    if not isinstance(metadata, dict):
        return False
    expected = {
        "requested_mode": "explain",
        "actual_mode": "explain",
        "fallback_reason": None,
    }
    # Historical engines omitted binding metadata. New engines echo the
    # strict default; an explicit request must be corroborated by that echo.
    if request.get("relation_binding", "strict") != "strict":
        return False
    if "relation_binding" in metadata:
        expected["relation_binding"] = "strict"
    elif "relation_binding" in request:
        return False
    return request.get("mode") == "explain" and metadata == expected


@dataclass
class ExecutionCapture:
    """Private mutable staging; exposed evidence is frozen after all tests pass."""

    original_root: Path
    snapshot_root: Path
    root_relative: str
    files: tuple[ClosureFile, ...]
    binary: Path
    binary_sha256: str
    engine_pin: str
    clone_seconds: float
    git_head: str
    artifact: Path | None = None
    artifact_sha256: str | None = None
    records: list[CaseExecution] = field(default_factory=list)
    overlay_origin: ExecutionOverlayOrigin | None = None
    # Cases in the test file, and cases whose record the checks received.
    test_cases: int = field(default=0, init=False)
    handed_cases: int = field(default=0, init=False)
    # The same for a page with a total over people or items, whose checks read
    # their own records (`local_relation_source_evidence.py`).
    relation_cases: int = field(default=0, init=False)
    # Why no case has a record: how far the run got.
    stopped: str | None = field(default="the module did not compile", init=False)
    _capital_gift_owned: bool = field(default=False, init=False, repr=False)
    _capital_gift_context: Any = field(default=None, init=False, repr=False)
    _capital_gift_refusals: list = field(default_factory=list, init=False, repr=False)
    _investment_adjustment_owned: bool = field(default=False, init=False, repr=False)
    _investment_adjustment_context: Any = field(default=None, init=False, repr=False)
    _investment_adjustment_refusals: list = field(
        default_factory=list, init=False, repr=False
    )

    # Minted only by snapshot materialization from resolver-owned source bodies.
    # Neither constructor arguments nor RuleSpec/environment metadata grant it.
    _child_credit_seed: Any = field(default=None, init=False, repr=False)
    _child_credit_context: Any = field(default=None, init=False, repr=False)
    _retirement_transfer_seed: Any = field(default=None, init=False, repr=False)
    _retirement_transfer_context: Any = field(default=None, init=False, repr=False)

    def fresh(self) -> bool:
        try:
            return (
                (
                    self.overlay_origin is None
                    or self.overlay_origin.fresh(self.original_root)
                )
                and digest(self.binary.read_bytes()) == self.binary_sha256
                and all(
                    _file_matches(f.original, f.raw)
                    and _file_matches(self.snapshot_root / f.relative, f.raw)
                    for f in self.files
                )
                and (
                    self.artifact is None
                    or digest(self.artifact.read_bytes()) == self.artifact_sha256
                )
            )
        except OSError:
            return False

    def compiled(self, artifact: Path) -> None:
        self.stopped = "the test file was refused before a case ran"
        self.records.clear()
        self._capital_gift_refusals.clear()
        self._investment_adjustment_refusals.clear()
        self._capital_gift_context = None
        self._investment_adjustment_context = None
        self._child_credit_context = None
        self._retirement_transfer_context = None
        self.artifact = artifact
        raw = artifact.read_bytes()
        self.artifact_sha256 = digest(raw)
        from .scoped_execution import adapter

        selected = adapter(self)
        if selected is not None:
            if (
                self._child_credit_seed is not None
                or self._retirement_transfer_seed is not None
            ):
                return
            module, prefix = selected
            setattr(self, prefix + "_context", module.mint(self))
            return
        if (
            self._child_credit_seed is not None
            and self._retirement_transfer_seed is not None
        ):
            return
        if self._child_credit_seed is not None:
            from .child_credit_execution import _bind_capture_context

            root = next(
                (f for f in self.files if f.relative == self.root_relative), None
            )
            companion_path = str(Path(self.root_relative).with_suffix(".test.yaml"))
            companion = next(
                (f for f in self.files if f.relative == companion_path), None
            )
            if root is not None and companion is not None:
                self._child_credit_context = _bind_capture_context(
                    self._child_credit_seed,
                    root.raw.decode(),
                    self.root_relative,
                    self.engine_pin,
                    raw,
                    companion.raw,
                )

        if self._retirement_transfer_seed is not None:
            from .retirement_transfer_execution import _bind_capture_context

            root = next(
                (f for f in self.files if f.relative == self.root_relative), None
            )
            companion_path = str(Path(self.root_relative).with_suffix(".test.yaml"))
            companion = next(
                (f for f in self.files if f.relative == companion_path), None
            )
            if root is not None and companion is not None:
                self._retirement_transfer_context = _bind_capture_context(
                    self._retirement_transfer_seed,
                    root.raw.decode(),
                    self.root_relative,
                    self.engine_pin,
                    raw,
                    companion.raw,
                )

    def stage_refusal(
        self, case, request, returncode, stdout, stderr, binary, artifact, case_index
    ) -> bool:
        """Separate bounded failure evidence; never fall back to generic stage."""
        from .scoped_execution import adapter

        selected = adapter(self)
        if (
            selected is None
            or binary != self.binary
            or artifact != self.artifact
            or not self.fresh()
        ):
            return False
        module, prefix = selected
        return module.stage_refusal(
            getattr(self, prefix + "_context"),
            self,
            case,
            request,
            returncode,
            stdout,
            stderr,
            case_index,
        )

    def stage(
        self,
        case: dict[str, Any],
        request: dict[str, Any],
        response: dict[str, Any],
        binary: Path,
        artifact: Path,
        case_index: int | None = None,
    ) -> None:
        if binary != self.binary or artifact != self.artifact or not self.fresh():
            return
        if not strict_explain_metadata(request, response):
            return
        if self._capital_gift_owned or self._investment_adjustment_owned:
            from .scoped_execution import adapter

            selected = adapter(self)
            if selected is not None:
                module, prefix = selected
                module.stage(
                    getattr(self, prefix + "_context"),
                    self,
                    case,
                    request,
                    response,
                    case_index,
                )
            return
        # Initially one Person query, no nested/table/assessment transport.
        queries = request.get("queries")
        rows = response.get("results")
        if (
            not isinstance(queries, list)
            or len(queries) != 1
            or not isinstance(rows, list)
            or len(rows) != 1
        ):
            return
        q, row = queries[0], rows[0]
        if any(
            row.get(k) != q.get(k) for k in ("entity_id", "period", "assessment_date")
        ):
            return
        trace = row.get("trace")
        if (
            self._child_credit_seed is not None
            and self._retirement_transfer_seed is not None
        ):
            return
        if self._child_credit_seed is not None:
            context = self._child_credit_context
            if (
                context is None
                or context.binding != self._child_credit_seed
                or context.root_relative != self.root_relative
                or context.engine_pin != self.engine_pin
                or not context.accepts(
                    self.artifact.read_bytes(), case, request, response, case_index
                )
            ):
                return
        elif self._retirement_transfer_seed is not None:
            context = self._retirement_transfer_context
            companion_path = str(Path(self.root_relative).with_suffix(".test.yaml"))
            closure = {f.relative: f.raw for f in self.files}
            if (
                context is None
                or len(self.files) != 2
                or set(closure) != {self.root_relative, companion_path}
                or context.content.encode() != closure.get(self.root_relative)
                or context.companion_bytes != closure.get(companion_path)
                or context.binding != self._retirement_transfer_seed
                or context.root_relative != self.root_relative
                or context.engine_pin != self.engine_pin
                or not context.accepts(
                    self.artifact.read_bytes(), case, request, response, case_index
                )
            ):
                return
        elif not isinstance(trace, dict) or any(
            not isinstance(n, dict)
            or n.get("id") != key
            or n.get("entity_id") != q.get("entity_id")
            for key, n in trace.items()
        ):
            return
        key = case_key(case)
        if key is None:
            return
        self.records.append(
            CaseExecution(
                key,
                json.dumps(request, sort_keys=True),
                json.dumps(response, sort_keys=True),
                case_index if type(case_index) is int and case_index > 0 else None,
            )
        )

    def evidence(self) -> SameCaseEvidence | None:
        self.handed_cases = 0
        if not self.records or not self.fresh() or self.artifact is None:
            return None
        evidence = SameCaseEvidence(
            self.files,
            self.root_relative,
            self.snapshot_root,
            self.git_head,
            self.binary_sha256,
            self.engine_pin,
            self.artifact.read_bytes(),
            tuple(self.records),
            self.overlay_origin,
        )
        if self._capital_gift_owned or self._investment_adjustment_owned:
            from .scoped_execution import adapter

            selected = adapter(self)
            if selected is None:
                return None
            module, prefix = selected
            if not module.register_evidence(
                getattr(self, prefix + "_context"), self, evidence
            ):
                return None
        self.handed_cases = len(self.records)
        return evidence


@dataclass(frozen=True)
class SameCaseEvidence:
    files: tuple[ClosureFile, ...]
    root_relative: str
    snapshot_root: Path
    git_head: str
    binary_sha256: str
    engine_pin: str
    artifact_bytes: bytes
    records: tuple[CaseExecution, ...]
    overlay_origin: ExecutionOverlayOrigin | None = None

    def bound(self, content: str, imports: Any) -> bool:
        originals = {str(f.original): f for f in self.files}
        root = next((f for f in self.files if f.relative == self.root_relative), None)
        try:
            if (
                root is None
                or (
                    self.overlay_origin is not None
                    and (
                        not self.overlay_origin.fresh(
                            self.overlay_origin.overlay_content_root.parent
                        )
                        or any(
                            f.original
                            != self.overlay_origin.overlay_content_root.parent
                            / f.relative
                            for f in self.files
                        )
                    )
                )
                or root.raw.decode() != content
                or any(
                    not _file_matches(f.original, f.raw)
                    or not _file_matches(self.snapshot_root / f.relative, f.raw)
                    for f in self.files
                )
            ):
                return False
            for record in imports:
                f = originals.get(record.resolved_path)
                if (
                    f is None
                    or record.content.encode() != f.raw
                    or record.content_sha256 != digest(f.raw)
                ):
                    return False
            return True
        except OSError:
            return False

    def values(
        self, case: dict[str, Any], content: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Canonical direct imports only; local trace outputs corroborate replay."""
        from .scoped_execution import owns_evidence

        if owns_evidence(self):
            # The private positive observer does not grant generic source credit.
            return None
        key = case_key(case)
        if key is None:
            return None
        matches = [r for r in self.records if r.case_sha256 == key]
        if len(matches) != 1:
            return None
        payload = _payload(content.encode())
        imports = payload.get("imports", [])
        aliases = [x.rsplit("#", 1)[-1] for x in imports]
        local = {r.get("name") for r in payload.get("rules", [])} | {
            i.get("name") for i in payload.get("inputs", [])
        }
        if len(aliases) != len(set(aliases)) or local & set(aliases):
            return None
        artifact = json.loads(self.artifact_bytes)
        compiled = artifact.get("program", {}).get("derived", [])
        by_id = {r.get("id"): r for r in compiled}
        if len(by_id) != len(compiled):
            return None
        response = json.loads(matches[0].response_json)
        trace = response["results"][0]["trace"]
        request = json.loads(matches[0].request_json)
        query = request["queries"][0]
        values = {}
        for ref, node in trace.items():
            declaration = by_id.get(ref)
            if (
                declaration is None
                or declaration.get("entity") != "Person"
                or declaration.get("period") != "Year"
            ):
                continue
            if node.get("entity_id") != query["entity_id"]:
                return None
            if declaration.get("semantics") == "judgment":
                if (
                    node.get("kind") != "judgment"
                    or node.get("unit") != declaration.get("unit")
                    or declaration.get("unit") is not None
                    or ("dtype" in node and node["dtype"] != declaration.get("dtype"))
                ) or node.get("outcome") not in {
                    "holds",
                    "not_holds",
                }:
                    continue
                value = node["outcome"] == "holds"
            else:
                if (
                    node.get("kind") != "scalar"
                    or node.get("dtype") != declaration.get("dtype")
                    or node.get("unit") != declaration.get("unit")
                ):
                    continue
                wire = node.get("value", {})
                if wire.get("kind") == "integer" and type(wire.get("value")) is int:
                    value = Decimal(wire["value"])
                elif wire.get("kind") == "decimal" and isinstance(
                    wire.get("value"), str
                ):
                    try:
                        value = Decimal(wire["value"])
                    except InvalidOperation:
                        continue
                    if not value.is_finite():
                        continue
                else:
                    continue
            values[ref] = value
        module = self.root_relative.removesuffix(".yaml").removesuffix(".yml")
        module = self.snapshot_module(module)
        imported = {
            alias: values[ref]
            for alias, ref in zip(aliases, imports, strict=True)
            if ref in values
        }
        local_values = {
            ref.split("#", 1)[1]: value
            for ref, value in values.items()
            if ref.startswith(module + "#")
        }
        return imported, local_values

    @staticmethod
    def snapshot_module(relative: str) -> str:
        # Relative paths are below the country checkout, including jurisdiction.
        jurisdiction, path = relative.split("/", 1)
        return jurisdiction + ":" + path


def _no_record(why: list[str] | None, reason: str) -> None:
    """Note in ``why`` the reason that the test cases get no engine record."""
    if why is not None:
        why.append(reason)


def _form_engine_commit(capture: ExecutionCapture) -> str | None:
    """The one engine commit whose answers the check of this printed form reads."""
    from . import child_credit_execution, retirement_transfer_execution
    from .scoped_execution import adapter

    selected = adapter(capture)
    if selected is not None:
        return selected[0].ENGINE_PIN
    if getattr(capture, "_child_credit_seed", None) is not None:
        return child_credit_execution._PROFILE_PIN
    if getattr(capture, "_retirement_transfer_seed", None) is not None:
        return retirement_transfer_execution._PROFILE_PIN
    return None


_UNRECORDED_CASE = (
    "such a case asks only for parameters or for table rows, holds a date without "
    "quotes, expects a refusal, or got an answer in a form that is not recorded"
)


def engine_record_status(
    capture: ExecutionCapture | None, reason: str | None
) -> dict[str, Any]:
    """How many test cases have an engine record and why the others have none.

    ``reason`` says why there is no capture. ``reason`` is None in the result
    when every case has a record.
    """
    recorded = 0
    if capture is not None:
        recorded = max(
            getattr(capture, "handed_cases", 0), getattr(capture, "relation_cases", 0)
        )
        if recorded:
            others = capture.test_cases - recorded
            reason = (
                f"cases without one: {others}; {_UNRECORDED_CASE}" if others else None
            )
        elif not capture.records:
            commit = _form_engine_commit(capture)
            reason = (
                getattr(capture, "stopped", None)
                or f"no case can be recorded; {_UNRECORDED_CASE}"
                if commit is None or commit == capture.engine_pin
                else "the check of this printed form reads only the answers of "
                f"engine commit {commit}"
            )
        else:
            reason = (
                "the recorded answers could not be tied to the module and the "
                "engine, so no check used them"
            )
    return {"cases_with_record": recorded, "reason": reason}


# The status of a candidate that never got as far as its test cases.
NO_ENGINE_RECORD = {
    "cases_with_record": 0,
    "reason": "the candidate was refused before its test cases ran",
}


def engine_record_of(results: Mapping[str, Any]) -> dict[str, Any]:
    """The status that one validation's results hold."""
    details = getattr(results.get("ci"), "details", {})
    return details.get("engine_record", NO_ENGINE_RECORD)


def engine_record_sentence(status: dict[str, Any]) -> str:
    """The status as one line for a person."""
    line = f"test cases with an engine record: {status['cases_with_record']}"
    return f"{line} ({status['reason']})" if status["reason"] else line


def _snapshot_plan(
    pipe: Any, rules_file: Path, why: list[str] | None = None
) -> tuple | None:
    from . import validator_pipeline as v

    no_reader = "no single check reads an engine record for this form of module"
    if not pipe.require_complete_source_unit:
        return _no_record(why, "the complete-source checks are off")
    if pipe._declared_engine_pin() is None:
        return _no_record(why, "no engine commit was named")
    try:
        root = pipe._rulespec_compile_roots()[0]
        content = rules_file.read_text()
        payload = _payload(content.encode())
        imports = payload.get("imports", [])
        companion = pipe._rulespec_test_path(rules_file)
        if pipe.rulespec_dependency_roots:
            return _no_record(why, "a dependency checkout is in use")
        if not companion.is_file():
            return _no_record(why, "the module has no test file")
        if imports == []:
            from .actual_floor_evidence import bind_same_page_floors
            from .actual_local_relation_evidence import local_relation_snapshot_eligible
            from .bound_form_operands import bind_local_form_snapshot
            from .child_credit_execution import _capture_source_binding
            from .retirement_transfer_execution import (
                _capture_source_binding as bind_transfer,
            )
            from .scoped_execution import eligible_adapters

            owners = eligible_adapters(pipe, content)
            if len(owners) > 1:
                return _no_record(why, no_reader)
            sources = (
                pipe._proof_source_texts_for_rulespec_content(
                    content,
                    source_texts=pipe._source_texts_for_rulespec_content(content),
                )
                or {}
            )
            relative = rules_file.relative_to(root).as_posix()
            child_seed = _capture_source_binding(content, sources, relative)
            transfer_seed = bind_transfer(content, sources, relative)
            if (
                sum((bool(owners), child_seed is not None, transfer_seed is not None))
                > 1
            ):
                return _no_record(why, no_reader)
            if not owners and not (
                child_seed is not None
                or transfer_seed is not None
                or bind_local_form_snapshot(content, sources, relative)
                or bind_same_page_floors(content, sources)
                or local_relation_snapshot_eligible(payload)
            ):
                return _no_record(why, no_reader)
        else:
            exports = pipe._complete_source_unit_import_bindings(rules_file)
            derived = set()
            for export in exports:
                provider = _payload(export.content.encode())
                if any(
                    isinstance(r, dict)
                    and r.get("name") == export.export_name
                    and r.get("kind") == "derived"
                    for r in provider.get("rules", [])
                ):
                    derived.add(export.export_name)
            if not derived or not _has_consumer(pipe, content, payload, derived):
                return _no_record(why, no_reader)
        pending = [rules_file]
        files: dict[Path, ClosureFile] = {}
        while pending:
            current = v.validate_rulespec_context_file(
                pending.pop(), pipe.policy_repo_path
            )
            if current in files:
                continue
            raw = current.read_bytes()
            parsed = _payload(raw)
            files[current] = ClosureFile(
                current.relative_to(root).as_posix(), current, raw
            )
            for imported in parsed.get("imports", []):
                if "#" not in imported or v._parse_rulespec_target(imported) is None:
                    raise ValueError("canonical exported imports required")
                target = v._resolve_rulespec_import_file_static(
                    imported,
                    rules_file=current,
                    policy_repo_path=pipe.policy_repo_path,
                    rulespec_dependency_roots=(),
                )
                if target is None:
                    raise ValueError("unresolved import")
                if not target.is_relative_to(pipe.policy_repo_path):
                    return _no_record(
                        why,
                        "the module or one of its imports reads a rule of another "
                        "jurisdiction",
                    )
                pending.append(target)
        companion = v.validate_rulespec_context_file(companion, pipe.policy_repo_path)
        files[companion] = ClosureFile(
            companion.relative_to(root).as_posix(), companion, companion.read_bytes()
        )
        origin = getattr(pipe, "execution_overlay_origin", None)
        if origin is not None:
            if (
                not isinstance(origin, ExecutionOverlayOrigin)
                or not origin.fresh(root)
                or pipe.policy_repo_path != origin.overlay_content_root
            ):
                return _no_record(
                    why, "the staged copy could not be tied to its git checkout"
                )
            clone_root, head = origin.source_content_root.parent, origin.git_head
        else:
            clone_root, head = root, _checkout_head(root)
        binary = pipe._axiom_rules_binary()
        binary_sha = digest(binary.read_bytes())
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as exc:
        return _no_record(
            why,
            "the module, its imports, its git checkout or the engine could not be "
            f"read ({exc})",
        )
    return root, files, head, binary, binary_sha, clone_root, origin


def _materialize_snapshot(
    pipe: Any, rules_file: Path, plan: tuple, directory: str
) -> ExecutionCapture | None:
    root, files, head, binary, binary_sha, clone_root, origin = plan
    snapshot_root = Path(directory).resolve() / root.name
    start = time.monotonic()
    cloned = subprocess.run(
        [
            "git",
            "clone",
            "--no-local",
            "--no-hardlinks",
            "--no-checkout",
            str(clone_root),
            str(snapshot_root),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if cloned.returncode:
        return None
    actual_head = subprocess.check_output(
        ["git", "-C", str(snapshot_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if (
        actual_head != head
        or not (snapshot_root / ".git").is_dir()
        or (snapshot_root / ".git/objects/info/alternates").exists()
        or (snapshot_root / ".git/commondir").exists()
        or any(p.is_symlink() for p in snapshot_root.rglob("*"))
    ):
        return None
    for item in files.values():
        target = snapshot_root / item.relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(item.raw)
    inventory = {
        p.relative_to(snapshot_root).as_posix()
        for p in snapshot_root.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(snapshot_root).parts
    }
    if inventory != {f.relative for f in files.values()}:
        return None
    capture = ExecutionCapture(
        root,
        snapshot_root,
        rules_file.relative_to(root).as_posix(),
        tuple(files.values()),
        binary,
        binary_sha,
        pipe._declared_engine_pin().sha,
        time.monotonic() - start,
        head,
        overlay_origin=origin,
    )
    if not capture.fresh():
        return None
    capture_identity = id(capture)
    _MATERIALIZED_CAPTURES[capture_identity] = weakref.ref(
        capture, lambda _: _MATERIALIZED_CAPTURES.pop(capture_identity, None)
    )
    root_file = next(f for f in capture.files if f.relative == capture.root_relative)
    content = root_file.raw.decode()
    if _payload(root_file.raw).get("imports", []) == []:
        from .bound_form_operands import bind_local_form_snapshot
        from .child_credit_execution import _capture_source_binding

        sources = (
            pipe._proof_source_texts_for_rulespec_content(
                content, source_texts=pipe._source_texts_for_rulespec_content(content)
            )
            or {}
        )
        from .retirement_transfer_execution import (
            _capture_source_binding as bind_transfer,
        )

        seed = _capture_source_binding(content, sources, capture.root_relative)
        transfer_seed = bind_transfer(content, sources, capture.root_relative)
        from .scoped_execution import eligible_adapters

        owners = eligible_adapters(pipe, content)
        if (
            len(owners) > 1
            or sum((bool(owners), seed is not None, transfer_seed is not None)) > 1
        ):
            return None
        if owners:
            module, prefix = owners[0]
            if not module.activate(pipe, capture):
                return None
            setattr(capture, prefix + "_owned", True)
            return capture
        if transfer_seed is not None:
            companion = str(Path(capture.root_relative).with_suffix(".test.yaml"))
            if {f.relative for f in capture.files} != {
                capture.root_relative,
                companion,
            }:
                return None
            capture._retirement_transfer_seed = transfer_seed
        elif seed is not None:
            companion = str(Path(capture.root_relative).with_suffix(".test.yaml"))
            if {f.relative for f in capture.files} != {
                capture.root_relative,
                companion,
            }:
                return None
            capture._child_credit_seed = seed
        elif not bind_local_form_snapshot(content, sources, capture.root_relative):
            from .actual_floor_evidence import bind_same_page_floors

            # An eligible local graph cannot fall back to an unbound same-entity
            # capture if its resolver selection changed during cloning. A
            # same-page floor file is eligible through its own binding.
            from .actual_local_relation_evidence import local_relation_snapshot_eligible

            if not bind_same_page_floors(
                content, sources
            ) and not local_relation_snapshot_eligible(_payload(root_file.raw)):
                return None
    return capture


@contextmanager
def compilation_snapshot(
    pipe: Any, rules_file: Path, why: list[str] | None = None
) -> Iterator[ExecutionCapture | None]:
    """Yield the capture, or None after noting the reason in ``why``."""
    plan = _snapshot_plan(pipe, rules_file, why)
    if plan is None:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="axiom-execution-snapshot-") as directory:
        try:
            from .local_compile_custody import _materialize_registered

            capture = _materialize_registered(pipe, rules_file, plan, directory)
        except (OSError, ValueError, subprocess.SubprocessError):
            capture = None
        if capture is None:
            _no_record(why, "the module could not be copied for the engine run")
        # Never catch exceptions raised by the caller's validation body.
        try:
            yield capture
        finally:
            from .local_compile_custody import _expire

            _expire(capture)


def formula_witnesses(
    evidence: SameCaseEvidence, branch: Any, **kwargs: Any
) -> set[tuple[str, str]]:
    """Replay only this exact case, with private caches and observed imports.

    No imported value enters the legacy caches, case maps, boundary evaluator or
    expected-output bridge. Trace membership alone is not target reachability.

    An observed amount is read as an amount of this case, like one that the
    household enters. It is no constant of the law: an amount that happens to
    equal a printed number must not stand in for that number.
    """
    from . import source_completeness as s

    content = kwargs.pop("content")
    witnesses: set[tuple[str, str]] = set()
    principal = kwargs["principal_rules"]
    for name in kwargs["rule_names"]:
        for case in kwargs["asserted_by_rule"].get(name, ()):
            bound = evidence.values(case, content)
            if bound is None:
                continue
            imported, observed_local = bound
            constants = kwargs["formula_environment"]
            inputs = case.get("input")
            if (
                not imported
                or not isinstance(inputs, dict)
                or imported.keys() & (constants.keys() | inputs.keys())
            ):
                continue
            observed = {**case, "input": {**inputs, **imported}}
            # This evaluator never substitutes assertions for missing imports.
            replayed = s._case_dependency_environment(
                principal,
                observed,
                formula_environment=constants,
                require_asserted_value=False,
            )
            dependencies = {
                key: value
                for key, value in replayed.items()
                if key in observed_local
                and s._formula_runtime_values_equal(value, observed_local[key])
                and s._asserted_formula_runtime_values_equal(
                    principal[key], value, s._test_case_asserted_output_value(case, key)
                )
            }
            if name not in dependencies:
                continue
            execution = s._case_formula_execution(
                principal[name],
                observed,
                formula_environment=constants,
                dependency_environment=dependencies,
            )
            if execution is None:
                continue
            evaluation = s._case_formula_identifier_environment(
                observed,
                formula_environment=constants,
                dependency_environment=dependencies,
            )
            if evaluation is None:
                continue
            # Inspect actually selected local operations, not all trace nodes.
            pending = [execution]
            reached_imports: set[str] = set()
            visited = {name}
            while pending:
                current = pending.pop()
                reached = s._reached_formula_expression_identifier_names(
                    current.leaf, environment=evaluation
                )
                for step in current.trace:
                    for selector in step.selectors:
                        reached.update(
                            s._reached_formula_expression_identifier_names(
                                selector, environment=evaluation
                            )
                        )
                reached_imports.update(reached & imported.keys())
                for local in (reached & principal.keys()) - visited:
                    visited.add(local)
                    child = s._case_formula_execution(
                        principal[local],
                        observed,
                        formula_environment=constants,
                        dependency_environment=dependencies,
                    )
                    if child is not None:
                        pending.append(child)
            if not reached_imports:
                continue
            private = dict(kwargs)
            private.update(
                rule_names={name},
                asserted_by_rule={name: [observed]},
                dependency_cache={id(observed): dependencies},
                execution_cache={(name, id(observed)): execution},
            )
            # One case stays one witness, whichever of its two forms is read.
            witnesses.update(
                (rule, f"case:{id(case)}" if key == f"case:{id(observed)}" else key)
                for rule, key in s._formula_branch_test_witnesses(branch, **private)
            )
    return witnesses
