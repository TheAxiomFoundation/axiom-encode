"""Facts about RuleSpec modules at one ref of a repository. Read-only.

For each module path this reads, from the blob at the ref:

- the module kind (a ``composition`` defines rules that no provision states);
- whether the module carries a retired source-metadata shape
  (``source_verification`` with ``values``, ``corpus_citation_paths`` or
  ``source_urls``);
- whether an encoder manifest under ``.axiom/encoding-manifests/`` binds the
  file, and whether its recorded sha256 equals the blob's sha256 (an edit
  after signing breaks the binding);
- whether the file is listed in ``known-validation-gaps.yaml`` (waived);
- the number of companion test cases (``<module>.test.yaml``).

The manifest's signature is not verified here; ``encoder_manifest`` says
only that a signed-encoder manifest names the exact file.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

MANIFEST_ROOT = ".axiom/encoding-manifests"
VALIDATION_GAPS = "known-validation-gaps.yaml"
ORACLE_PENDING = "oracle-coverage-pending.yaml"
APPLIED_SCHEMAS = ("axiom-encode/applied-rulespec/",)
# The retired source-metadata shapes that `migrate-retired-source-metadata`
# removes (retired_source_metadata.py).
RETIRED_SOURCE_FIELDS = frozenset({"values", "corpus_citation_paths", "source_urls"})

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@dataclass(frozen=True)
class ModuleFacts:
    path: str
    exists: bool
    kind: str | None
    retired_metadata: bool
    encoder_manifest: str  # "bound", "edited-after-signing", "none"
    encoder_version: str | None
    waived: bool
    test_cases: int

    @property
    def conformance(self) -> str:
        """One class per module, in order of precedence."""
        if not self.exists:
            return "missing"
        if self.kind == "composition":
            return "hand-written-composition"
        if self.encoder_manifest == "bound":
            return "encoder-signed"
        if self.encoder_manifest == "edited-after-signing":
            return "edited-after-signing"
        return "hand-written"


class RepoAtRef:
    """Blob reads at one resolved commit, batched through ``git cat-file``."""

    def __init__(self, repo: str | Path, ref: str) -> None:
        self.repo = Path(repo)
        self.sha = self._git("rev-parse", "--verify", f"{ref}^{{commit}}").strip()

    def _git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def read_many(self, paths: Iterable[str]) -> dict[str, bytes | None]:
        paths = list(dict.fromkeys(paths))
        if not paths:
            return {}
        request = "".join(f"{self.sha}:{p}\n" for p in paths).encode()
        output = subprocess.run(
            ["git", "-C", str(self.repo), "cat-file", "--batch"],
            input=request,
            check=True,
            capture_output=True,
        ).stdout
        result: dict[str, bytes | None] = {}
        offset = 0
        for path in paths:
            end = output.index(b"\n", offset)
            header = output[offset:end].decode()
            offset = end + 1
            if header.endswith(" missing"):
                result[path] = None
                continue
            size = int(header.rsplit(" ", 1)[1])
            result[path] = output[offset : offset + size]
            offset += size + 1
        return result

    def read(self, path: str) -> bytes | None:
        return self.read_many([path])[path]


def _yaml(raw: bytes | None) -> object:
    if raw is None:
        return None
    try:
        return yaml.load(raw, Loader=_LOADER)
    except yaml.YAMLError:
        return None


def manifest_path(module: str) -> str:
    return f"{MANIFEST_ROOT}/{module[: -len('.yaml')]}.json"


def test_path(module: str) -> str:
    return f"{module[: -len('.yaml')]}.test.yaml"


def waived_paths(repo: RepoAtRef) -> set[str]:
    document = _yaml(repo.read(VALIDATION_GAPS))
    found: set[str] = set()
    if isinstance(document, dict):
        for section in document.values():
            if isinstance(section, dict):
                found.update(k for k in section if isinstance(k, str))
    return found


def oracle_pending_ids(repo: RepoAtRef) -> set[str]:
    document = _yaml(repo.read(ORACLE_PENDING))
    found: set[str] = set()
    if isinstance(document, dict):
        for entry in document.get("entries") or []:
            if isinstance(entry, dict) and isinstance(entry.get("legal_id"), str):
                found.add(entry["legal_id"])
    return found


def module_facts(repo: RepoAtRef, modules: Iterable[str]) -> dict[str, ModuleFacts]:
    modules = sorted(set(modules))
    blobs = repo.read_many(
        [p for m in modules for p in (m, manifest_path(m), test_path(m))]
    )
    waived = waived_paths(repo)
    facts: dict[str, ModuleFacts] = {}
    for path in modules:
        raw = blobs.get(path)
        document = _yaml(raw)
        module = document.get("module") if isinstance(document, dict) else None
        module = module if isinstance(module, dict) else {}
        verification = module.get("source_verification")
        retired = isinstance(verification, dict) and bool(
            RETIRED_SOURCE_FIELDS & verification.keys()
        )
        status, version = "none", None
        manifest_raw = blobs.get(manifest_path(path))
        if raw is not None and manifest_raw is not None:
            try:
                manifest = json.loads(manifest_raw)
            except ValueError:
                manifest = None
            if isinstance(manifest, dict) and str(
                manifest.get("schema_version", "")
            ).startswith(APPLIED_SCHEMAS):
                version = manifest.get("axiom_encode_version")
                digest = hashlib.sha256(raw).hexdigest()
                named = [
                    f.get("sha256")
                    for f in manifest.get("applied_files") or []
                    if isinstance(f, dict) and f.get("path") == path
                ]
                if named:
                    status = "bound" if digest in named else "edited-after-signing"
        tests = _yaml(blobs.get(test_path(path)))
        facts[path] = ModuleFacts(
            path=path,
            exists=raw is not None,
            kind=module.get("kind") if isinstance(module.get("kind"), str) else None,
            retired_metadata=bool(retired),
            encoder_manifest=status,
            encoder_version=version if isinstance(version, str) else None,
            waived=path in waived,
            test_cases=len(tests) if isinstance(tests, list) else 0,
        )
    return facts
