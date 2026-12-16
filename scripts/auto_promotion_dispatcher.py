"""One pass of the automatic promotion dispatcher.

SWITCHED OFF: while a switch of ``auto_promotion_dispatch.enabled`` is off
this script reads no token, calls nothing and exits 0.

Run by ``.github/workflows/auto-promotion-dispatcher.yml`` on encoder
``main``, from a full-history checkout. It reads GitHub with the workflow
token (``GH_TOKEN``), asks the gate about the oldest candidates, and starts
at most one signing run with the same token, so the run's actor is the
Actions bot. The dispatcher is not trusted: the signing run reads every fact
again without a token and decides with the same gate
(docs/automatic-promotion-signing.md).

The token goes only to the fixed GitHub API origin, with no proxy and no
redirect, and only to paths of this organization. It is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from axiom_encode import auto_promotion_dispatch, version_provenance  # noqa: E402

API = "https://api.github.com"
PREFIX = "/repos/TheAxiomFoundation/"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("a GitHub request must not redirect")


def _call(token: str, method: str, path: str, body: bytes | None) -> bytes:
    if not path.startswith(PREFIX) or "#" in path or ".." in path:
        raise ValueError("not a path of this organization")
    request = urllib.request.Request(
        API + path,
        data=body,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "axiom-encode-auto-promotion-dispatcher",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=30) as response:
            status = response.status
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        # The error carries the request, and the request the token.
        raise ValueError(f"GitHub answered {exc.code}") from None
    except urllib.error.URLError as exc:
        raise ValueError(f"GitHub was not reached: {exc.reason}") from None
    if status not in (200, 204) or len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError(f"GitHub answered {status}")
    return raw


def encoder_facts(repo: Path) -> tuple[bool, str | None]:
    """Whether the checked-out head is covered by a bump, and its version."""
    try:
        if version_provenance.unversioned_changes(repo, "HEAD"):
            return False, None
        versions = set(version_provenance.versions_at(repo, "HEAD").values())
    except (ValueError, OSError) as exc:
        print(f"the encoder version was not read: {exc}")
        return False, None
    if len(versions) != 1 or None in versions:
        return False, None
    return True, versions.pop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="TheAxiomFoundation/rulespec-us")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not auto_promotion_dispatch.enabled():
        print("switched off: nothing read, nothing dispatched")
        return 0
    token = os.environ.get("GH_TOKEN", "")
    if not token:
        print("GH_TOKEN is not set", file=sys.stderr)
        return 1
    versioned, version = encoder_facts(ROOT)

    def fetch(path: str) -> object:
        return json.loads(_call(token, "GET", path, None))

    def dispatch(inputs: dict[str, str]) -> None:
        _call(
            token,
            "POST",
            f"/repos/{auto_promotion_dispatch.ENCODER_REPOSITORY}/actions/workflows/"
            f"{auto_promotion_dispatch.SIGNING_WORKFLOW}/dispatches",
            json.dumps({"ref": "main", "inputs": inputs}).encode("utf-8"),
        )

    outcome = auto_promotion_dispatch.run_pass(
        fetch,
        dispatch,
        repository=args.repository,
        encoder_head_versioned=versioned,
        signing_encoder_version=version,
        dry_run=args.dry_run,
    )
    for note in outcome.notes:
        print(note)
    if outcome.dispatched is not None:
        print(
            "dispatched: "
            + json.dumps(
                {
                    key: outcome.dispatched[key]
                    for key in ("citation", "rulespec_ref", "pr_base_branch")
                }
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
