"""Expand the dispatched ``source_bundle_json`` input into one file.

GitHub refuses a workflow dispatch whose inputs exceed about 65 KB. A retired
source metadata migration plan with a waiver transition carries the full base
and post validation outcome of every operation and can be several times that
size. This script accepts one additional, compact form of the input:

    {"schema": "axiom-encode/compressed-source-bundle/v1",
     "sha256": "<sha256 hex of the expanded bytes>",
     "gzip_base64": "<base64 of one gzip member>"}

The compact form only carries a retired source metadata migration plan or an end
date plan. Every
other input (including an empty one) is written to the output file byte for
byte, so the plain path is unchanged.

The compact form fails closed on: extra or missing keys, a wrong schema, a
malformed sha256, base64 that is not canonical, a stream that is not exactly
one complete gzip member (trailing data or a second member), an expanded size
over ``MAX_EXPANDED_BYTES``, expanded bytes that differ from the declared
sha256, expanded bytes that are not one UTF-8 JSON object, and an expanded
payload that is not a migration plan (which also refuses a compact form nested
in a compact form).

The workflow runs this script with ``python3 -I`` before any step that holds a
credential. It reads only ``RAW_SOURCE_BUNDLE_JSON`` and writes only ``--out``.
It never prints the input.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import sys
import zlib
from pathlib import Path

COMPACT_SCHEMA_PREFIX = "axiom-encode/compressed-source-bundle/"
COMPACT_SCHEMA = COMPACT_SCHEMA_PREFIX + "v1"
COMPACT_KEYS = frozenset({"schema", "sha256", "gzip_base64"})
# The plan schemas of axiom_encode.retired_source_metadata (PLAN_SCHEMA,
# PLAN_SCHEMA_V2, PLAN_SCHEMA_V3, PLAN_SCHEMA_END_DATE); a test keeps this set
# equal to them.
MIGRATION_PLAN_SCHEMAS = frozenset(
    {
        "axiom-encode/retired-source-metadata-migration-plan/v1",
        "axiom-encode/retired-source-metadata-migration-plan/v2",
        "axiom-encode/retired-source-metadata-migration-plan/v3",
        "axiom-encode/rule-end-date-migration-plan/v1",
    }
)
MAX_EXPANDED_BYTES = 8 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GZIP_WBITS = 16 + zlib.MAX_WBITS


class CompactInputError(ValueError):
    """The compact form is malformed; the run must stop."""


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    payload = dict(pairs)
    if len(payload) != len(pairs):
        raise CompactInputError("compact source bundle repeats a key")
    return payload


def _compact_payload(raw: bytes) -> dict | None:
    """Return the compact object, or None when the input is a plain input.

    An input whose text contains the compact schema name (unescaped) must
    be exactly one compact object: a plan or wrapper that embeds a compact
    form (both forms in one input) is refused, not passed through. A name
    hidden by JSON escapes passes as plain text, and no consumer expands it.
    """

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    # Any version of the compact schema family is checked, so an unknown
    # version is refused instead of passed through as a plain input.
    if COMPACT_SCHEMA_PREFIX not in text:
        return None
    try:
        payload = json.loads(text, object_pairs_hook=_unique_keys)
    except RecursionError:
        raise CompactInputError("compact source bundle is nested too deeply") from None
    except ValueError as error:
        if isinstance(error, CompactInputError):
            raise
        raise CompactInputError("compact source bundle is not JSON") from None
    if not isinstance(payload, dict) or payload.get("schema") != COMPACT_SCHEMA:
        raise CompactInputError(
            "source_bundle_json names the compact schema outside an exact "
            "compact object"
        )
    return payload


def _gunzip_one_member(data: bytes) -> bytes:
    decompressor = zlib.decompressobj(_GZIP_WBITS)
    try:
        expanded = decompressor.decompress(data, MAX_EXPANDED_BYTES + 1)
    except zlib.error as error:
        raise CompactInputError(f"compact source bundle is not gzip: {error}") from None
    if len(expanded) > MAX_EXPANDED_BYTES or decompressor.unconsumed_tail:
        raise CompactInputError(
            f"compact source bundle expands past {MAX_EXPANDED_BYTES} bytes"
        )
    if not decompressor.eof:
        raise CompactInputError("compact source bundle gzip stream is incomplete")
    if decompressor.unused_data:
        raise CompactInputError(
            "compact source bundle has data after its single gzip member"
        )
    return expanded


def expand(raw: bytes) -> bytes:
    """Return the exact bytes every consumer reads."""

    payload = _compact_payload(raw)
    if payload is None:
        return raw
    if set(payload) != COMPACT_KEYS:
        raise CompactInputError(
            "compact source bundle must contain exactly schema, sha256, gzip_base64"
        )
    digest = payload["sha256"]
    encoded = payload["gzip_base64"]
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise CompactInputError("compact source bundle sha256 must be lowercase hex")
    if not isinstance(encoded, str) or not encoded:
        raise CompactInputError("compact source bundle gzip_base64 must be a string")
    try:
        data = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error):
        raise CompactInputError("compact source bundle base64 is malformed") from None
    if base64.b64encode(data).decode("ascii") != encoded:
        raise CompactInputError("compact source bundle base64 is not canonical")
    expanded = _gunzip_one_member(data)
    if hashlib.sha256(expanded).hexdigest() != digest:
        raise CompactInputError("compact source bundle sha256 differs")
    try:
        plan = json.loads(expanded.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise CompactInputError("compact source bundle is not UTF-8 JSON") from None
    if not isinstance(plan, dict) or plan.get("schema_version") not in (
        MIGRATION_PLAN_SCHEMAS
    ):
        raise CompactInputError(
            "compact source bundle must carry a retired source metadata migration plan"
        )
    return expanded


def compact(expanded: bytes) -> str:
    """Build the compact input for ``expanded`` (dispatcher side)."""

    import gzip

    text = json.dumps(
        {
            "schema": COMPACT_SCHEMA,
            "sha256": hashlib.sha256(expanded).hexdigest(),
            "gzip_base64": base64.b64encode(
                gzip.compress(expanded, compresslevel=9, mtime=0)
            ).decode("ascii"),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    if expand(text.encode("utf-8")) != expanded:
        raise CompactInputError("compact source bundle does not round-trip")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.required = False
    parser.add_argument("--out", type=Path)
    build = commands.add_parser("compact")
    build.add_argument("plan", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compact":
        sys.stdout.write(compact(args.plan.read_bytes()))
        return 0
    if args.out is None:
        parser.error("--out is required")
    raw = os.environb.get(b"RAW_SOURCE_BUNDLE_JSON")
    if raw is None:
        print("RAW_SOURCE_BUNDLE_JSON is not set", file=sys.stderr)
        return 1
    try:
        expanded = expand(raw)
    except CompactInputError as error:
        print(f"source_bundle_json refused: {error}", file=sys.stderr)
        return 1
    if args.out.exists() or args.out.is_symlink():
        print(f"{args.out} already exists", file=sys.stderr)
        return 1
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(expanded)
    form = "compact" if expanded is not raw else "plain"
    print(
        f"source_bundle_json: {form} form, {len(expanded)} bytes, "
        f"sha256 {hashlib.sha256(expanded).hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
