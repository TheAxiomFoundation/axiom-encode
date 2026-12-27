"""Read the dispatched ``source_bundle_json`` from its expanded file.

The signed re-encode workflow expands the ``source_bundle_json`` input once,
before any credential step, into one file
(``scripts/expand_source_bundle_input.py``). Each consumer step receives the
file's path and sha256 from that step's outputs, as ``ATOMIC_SOURCE_JSON_FILE``
and ``ATOMIC_SOURCE_JSON_SHA256``. No workflow step receives the raw input. A
plain input is copied byte for byte, so the text read here equals the text
that the ``ATOMIC_SOURCE_JSON`` environment variable carried before.

Outside the workflow (local runs and tests) the legacy environment variable is
still read when no file is named.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path

FILE_VARIABLE = "ATOMIC_SOURCE_JSON_FILE"
SHA256_VARIABLE = "ATOMIC_SOURCE_JSON_SHA256"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def read_verified_source_bundle_file(path: Path | str, expected_sha256: str) -> str:
    """Return the file text after its bytes match ``expected_sha256``."""

    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise ValueError("expanded source bundle sha256 is missing or malformed")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("expanded source bundle differs from its recorded sha256")
    return data.decode("utf-8")


def read_dispatched_source_bundle(
    environment: Mapping[str, str] | None = None,
    *,
    legacy_variable: str = "ATOMIC_SOURCE_JSON",
    default: str | None = None,
) -> str | None:
    """Return the verified expanded input, or the legacy variable when no file is set."""

    env = os.environ if environment is None else environment
    path = env.get(FILE_VARIABLE) or ""
    expected = env.get(SHA256_VARIABLE) or ""
    if path or expected:
        # The workflow always sets both; one without the other is refused
        # instead of falling back to the legacy variable.
        if not path:
            raise ValueError("expanded source bundle sha256 is set without its file")
        return read_verified_source_bundle_file(path, expected)
    return env.get(legacy_variable, default)
