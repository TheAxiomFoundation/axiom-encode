"""Install the owner-pinned inventory for the planned apply signing key change."""

import base64
import hashlib
import http.client
import os
import re
import stat
import sys
from pathlib import Path

INVENTORY = Path("/etc/axiom-retired-apply-inventory.json")
LIMIT = 16 * 1024 * 1024


def _active_key(value: str) -> bytes:
    value = value.strip().replace("\\n", "\n")
    if value.startswith("-----BEGIN PUBLIC KEY-----"):
        # Ed25519 PKIX SubjectPublicKeyInfo wraps the raw 32 bytes.
        lines = value.splitlines()
        der = base64.b64decode("".join(lines[1:-1]), validate=True)
        prefix = bytes.fromhex("302a300506032b6570032100")
        if lines[-1] != "-----END PUBLIC KEY-----" or not der.startswith(prefix):
            raise SystemExit("Invalid active apply public key")
        raw = der[len(prefix) :]
    else:
        raw = base64.b64decode("".join(value.splitlines()), validate=True)
    if len(raw) != 32:
        raise SystemExit("Invalid active apply public key")
    return raw


def _fetch(commit: str, digest: str) -> bytes:
    # A single HTTPS request. Never follow redirects or parse unverified data.
    connection = http.client.HTTPSConnection("raw.githubusercontent.com", timeout=180)
    try:
        connection.request(
            "GET",
            f"/TheAxiomFoundation/.github/{commit}/.github/retired-apply-inventory.json",
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise SystemExit(f"Retired apply inventory HTTP {response.status}")
            data = response.read(LIMIT + 1)
    finally:
        connection.close()
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit("Retired apply inventory size or SHA-256 mismatch")
    return data


def _install(data: bytes) -> None:
    for parent in reversed(INVENTORY.parents):
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o022:
            raise SystemExit("Unprotected retired apply inventory directory")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(INVENTORY, flags, 0o400), "wb") as output:
        info = os.fstat(output.fileno())
        if info.st_uid or not stat.S_ISREG(info.st_mode):
            raise SystemExit("Expected a root-owned regular file")
        output.write(data)
        os.fchmod(output.fileno(), 0o444)


def main(commit: str, digest: str, roots: str, active: str) -> None:
    if not (commit or digest or roots):
        return
    if not (
        re.fullmatch("[0-9a-f]{40}", commit)
        and re.fullmatch("[0-9a-f]{64}", digest)
        and roots
    ):
        raise SystemExit(
            "Pin the retired apply commit, SHA-256 and public roots together"
        )
    current = _active_key(active)
    args = []
    for root in roots.split(" "):
        raw = base64.b64decode(root, validate=True)
        if len(raw) != 32 or base64.b64encode(raw).decode() != root:
            raise SystemExit("Invalid retired apply public root")
        if raw == current:
            raise SystemExit("Retired apply public root matches the active key")
        args.extend(("--retired-apply-root", root))
    # The provisioner validates the JSON schema from these exact protected bytes.
    _install(_fetch(commit, digest))
    print(*args, "--retired-apply-inventory", INVENTORY)


if __name__ == "__main__":
    main(*sys.argv[1:])
