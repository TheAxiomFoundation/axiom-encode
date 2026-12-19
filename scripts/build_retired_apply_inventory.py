#!/usr/bin/env python3
"""Freeze signed apply artifacts from local, complete RuleSpec Git histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from base64 import b64decode
from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from axiom_encode import cli
from axiom_encode import retired_apply as retired
from axiom_encode.toolchain import _canonical_local_public_key

MAX_INVENTORY_BYTES = 16 * 1024 * 1024
MAX_BLOB_BYTES = 16 * 1024 * 1024
type TreeEntry = tuple[bytes, bytes, bytes, bytes]  # mode, kind, object ID, size


def _check_checkout(repo: Path, cutoff: str) -> str:
    git = retired._git_text
    if not retired._COMMIT.fullmatch(cutoff):
        raise ValueError("cutoff must be a full lowercase commit SHA")
    if (
        repo.resolve(strict=True) != repo
        or Path(git(repo, "rev-parse", "--show-toplevel")) != repo
    ):
        raise ValueError("expected a canonical checkout root")
    slug = retired._repository_identity(
        git(repo, "remote", "get-url", "--all", "origin")
    )
    if slug is None or slug.split("/")[1] != repo.name:
        raise ValueError("origin must match the canonical RuleSpec repository")
    if git(repo, "rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("shallow checkout requires complete history")
    issue = cli._guard_encoder_git_metadata_issue(repo)
    if issue:
        raise ValueError(issue)
    if git(repo, "rev-parse", "--verify", f"{cutoff}^{{commit}}") != cutoff:
        raise ValueError("cutoff must identify a commit")
    default = git(repo, "symbolic-ref", "refs/remotes/origin/HEAD")
    if not default.startswith("refs/remotes/origin/"):
        raise ValueError("origin/HEAD must point to an origin branch")
    tip = git(repo, "show-ref", "--verify", "--hash", default)
    if not retired._git(
        repo, "merge-base", "--is-ancestor", cutoff, tip, ancestry=True
    ):
        raise ValueError(f"cutoff is not an ancestor of {default}")
    return slug


def _tree(repo: Path, cutoff: str) -> dict[str, TreeEntry]:
    listing = retired._git(repo, "ls-tree", "-r", "-l", "-z", "--full-tree", cutoff)
    entries = {}
    for record in listing.split(b"\0"):
        if not record:
            continue
        metadata, name = record.split(b"\t", 1)
        path = os.fsdecode(name)
        if path in entries:
            raise ValueError(f"ambiguous tree entry {path!r}")
        mode, kind, oid, size = metadata.split()
        entries[path] = mode, kind, oid, size
    return entries


def _read_blob(batch: subprocess.Popen[bytes], entry: TreeEntry) -> bytes:
    mode, kind, oid, size = entry
    if (mode, kind) != (b"100644", b"blob"):
        raise ValueError("expected a regular 0644 blob")
    if not size.isdigit() or int(size) > MAX_BLOB_BYTES:
        raise ValueError("unavailable or oversized blob")
    assert batch.stdin is not None and batch.stdout is not None
    batch.stdin.write(oid + b"\n")
    batch.stdin.flush()
    if batch.stdout.readline().split() != [oid, kind, size]:
        raise ValueError("cannot read listed Git blob")
    raw = batch.stdout.read(int(size))
    if len(raw) != int(size) or batch.stdout.read(1) != b"\n":
        raise ValueError("truncated Git blob")
    return raw


def _historical_source(repo: Path, cutoff: str, path: str, digest: str) -> str:
    # Only commits introducing a version at this exact path can be needed.
    # Follow all merge parents, including a version dropped by the merge.
    history = retired._git_text(repo, "rev-list", "--full-history", cutoff, "--", path)
    for commit in history.splitlines():
        if commit == cutoff:
            continue
        try:
            raw = retired._blob(repo, commit, path)
        except ValueError:
            # A deletion (or a non-regular entry) cannot supply the bytes.
            continue
        if hashlib.sha256(raw).hexdigest() == digest:
            return commit
    raise ValueError(f"no ancestor supplies {path} with sha256 {digest}")


def _artifact(
    path: str,
    raw: bytes,
    public_key: Ed25519PublicKey,
    live_digest: Callable[[str], str | None],
    source: Callable[[str, str], str],
) -> dict:
    try:
        payload = cli._strict_owner_json(raw)
    except ValueError as exc:
        raise ValueError(f"unreadable JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    issue = cli._applied_encoding_manifest_signature_issue(payload, public_key)
    if issue:
        raise ValueError(issue)

    prefix = path.split(".axiom/", 1)[0]
    hashes = set(retired._payload_file_hashes(payload, prefix))
    # A historical source can never substitute for a direct live binding.
    root = payload.get("applied_files")
    live = set()
    if isinstance(root, list):
        current = [
            item
            for item in root
            if isinstance(item, dict) and item.get("deleted") is not True
        ]
        live.update(retired._payload_file_hashes({"applied_files": current}, prefix))
    covered = []
    for name, digest in sorted(hashes):
        if name == path:
            raise ValueError("artifact covers itself")
        entry = {"path": name, "sha256": digest}
        if live_digest(name) != digest:
            if (name, digest) in live:
                raise ValueError(f"live file {name} does not match the cutoff")
            entry["source_commit"] = source(name, digest)
        covered.append(entry)
    return {
        "path": path,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "covered_files": covered,
    }


def _scan(repo: Path, cutoff: str, public_key: Ed25519PublicKey) -> tuple[dict, dict]:
    slug = _check_checkout(repo, cutoff)
    tree = _tree(repo, cutoff)
    artifacts, unlisted = [], {}
    env = retired._git_environment()
    git = shutil.which("git", path=env.get("PATH") or None)
    if not git:
        raise ValueError("Git executable unavailable")
    with subprocess.Popen(
        [git, "-C", str(repo), "cat-file", "--batch"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as batch:

        @cache
        def live_digest(name: str) -> str | None:
            if name not in tree or tree[name][:2] != (b"100644", b"blob"):
                return None
            return hashlib.sha256(_read_blob(batch, tree[name])).hexdigest()

        @cache
        def source(name: str, digest: str) -> str:
            return _historical_source(repo, cutoff, name, digest)

        for path in sorted(tree):
            relative = Path(path)
            prefix = cli._unreceipted_retirement_inventory_prefix(relative)
            if prefix is None:
                continue
            if (
                len(relative.parts) > len(prefix)
                and relative.suffix != ".json"
                and tree[path][0] != b"120000"
            ):
                continue
            try:
                retired._inventory_path(path)
                if len(relative.parts) <= len(prefix):
                    raise ValueError("expected a regular receipt directory")
                raw = _read_blob(batch, tree[path])
                artifacts.append(_artifact(path, raw, public_key, live_digest, source))
            except (ValueError, RecursionError) as exc:
                unlisted[path] = str(exc)
    if batch.returncode:
        raise ValueError("git cat-file failed")
    return {
        "repository": slug,
        "cutoff_commit": cutoff,
        "artifacts": artifacts,
    }, unlisted


def _read_allowed(files: list[Path]) -> set[str]:
    allowed = set()
    for path in files:
        with path.open(encoding="utf-8") as entries:
            for line in entries:
                label = line.removesuffix("\n").partition("\t")[0]
                if label.strip() and not label.lstrip().startswith("#"):
                    allowed.add(label)
    return allowed


def _write_atomic(path: Path, raw: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(raw)
        tmp.close()
        os.replace(tmp.name, path)


def _build(args: argparse.Namespace) -> bytes:
    key = _canonical_local_public_key(args.retired_apply_root, "--retired-apply-root")
    public_key = Ed25519PublicKey.from_public_bytes(b64decode(key))
    repositories = []
    allowed = set(args.allow_unlisted)
    file_allowed = _read_allowed(args.allow_unlisted_file)
    unlisted = {}
    refused = 0
    for checkout, cutoff in args.repo:
        repo, issues = _scan(Path(checkout).absolute(), cutoff, public_key)
        slug = repo["repository"]
        print(
            f"{slug} {cutoff}: {len(repo['artifacts'])} listed, {len(issues)} unlisted"
        )
        for path, reason in issues.items():
            qualified = f"{slug}:{path}"
            # Use the same one-line label in the report and the review file.
            label = qualified if qualified.isprintable() else ascii(qualified)
            unlisted[label] = reason
            accepted = (
                label in file_allowed
                or qualified in allowed
                or (len(args.repo) == 1 and path in allowed)
            )
            if not accepted:
                refused += 1
            status = "allowed" if accepted else "unlisted"
            print(f"{status} {label}: {reason}", file=sys.stderr)
        repositories.append(repo)
    for reason, count in Counter(unlisted.values()).most_common():
        print(f"{count:,} {reason}", file=sys.stderr)
    if args.write_unlisted is not None:
        # A refused run must not turn a previous review into new approvals.
        reserved = [args.output, *args.allow_unlisted_file]
        if args.write_unlisted.resolve() in {path.resolve() for path in reserved}:
            raise ValueError(
                "--write-unlisted must differ from --output and --allow-unlisted-file"
            )
        report = "".join(
            f"{label}\t{reason}\n" for label, reason in sorted(unlisted.items())
        )
        _write_atomic(args.write_unlisted, report.encode())
    unmatched = file_allowed.difference(unlisted)
    if unmatched:
        raise ValueError(
            f"--allow-unlisted-file has no matching exclusion for {min(unmatched)!r}"
        )
    if refused:
        raise ValueError(f"{refused} unlisted artifact(s) require review")
    inventory = retired.validate_retired_apply_inventory(
        {
            "schema": retired.RETIRED_APPLY_INVENTORY_SCHEMA,
            "repositories": sorted(repositories, key=lambda item: item["repository"]),
        }
    )
    raw = (json.dumps(inventory, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if len(raw) > MAX_INVENTORY_BYTES:
        raise ValueError("inventory exceeds 16 MiB")
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        nargs=2,
        metavar=("CHECKOUT", "FULL_SHA"),
        action="append",
        required=True,
    )
    parser.add_argument(
        "--retired-apply-root", required=True, help="base64 raw Ed25519 public key"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-unlisted",
        action="append",
        default=[],
        metavar="REPOSITORY:PATH",
        help="exact reported path (repository prefix optional for one checkout)",
    )
    parser.add_argument(
        "--allow-unlisted-file",
        type=Path,
        action="append",
        default=[],
        metavar="PATH",
        help="reviewed REPOSITORY:PATH entries, one per line (repeatable)",
    )
    parser.add_argument(
        "--write-unlisted",
        type=Path,
        metavar="PATH",
        help="write all exclusions and their reasons for review, even on refusal",
    )
    args = parser.parse_args(argv)
    try:
        raw = _build(args)
        _write_atomic(args.output, raw)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(raw)} bytes, SHA-256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
