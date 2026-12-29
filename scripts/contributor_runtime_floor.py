"""Whether the contributor runtime floor is behind main, and the version to raise it to.

``CONTRIBUTOR_RUNTIME_FLOOR`` (``src/axiom_encode/encode_queue/kit.py``) is the
oldest runtime that a contributor run may use. It must move up when a merged
change makes the output of an older runtime invalid or unsafe. This script
reads main's history and finds those changes, and the lowest version that
carries all of them and that the provisioner can install.

A merged pull request needs a raise when it changes the runtime (an encoder
file, the version files outside a bump merge, or the signing supervisor and its
provisioner; not ``encode_queue/`` and the local runner) and

- its body declares ``Validation effect: loosen`` or ``tighten`` (a validator
  false-positive fix, or a tightened gate that signing applies), or
- it changes the encode input: a file in ``ENCODE_INPUT_PATHS`` (the prompt
  and the workspace that the encoder reads).

A body line ``Contributor floor: raise`` or ``Contributor floor: none``, read
in every pull request merge, overrides that inference (read leniently; another
value counts as raise), for example for a security fix or a change to the
runtime output that the local runner reads. A pull request that changes only
the kit or the local runner needs no raise unless it declares one: both run
from the contributor's checkout, and preflight requires that checkout to be
main's version. A first-parent commit that is no pull request merge and
changes the runtime counts as a raise, for a person to judge.

A version can be installed when the provisioner at its bump's merge accepts
that merge (``version_provenance.unversioned_changes`` is empty there). Before
axiom-encode#2942 the provisioner counted the version from the bump's own
commit, so a bump with encoder changes between its base and its merge could
not be installed. From #2942 on, the merge that is exactly the bump App's
landing counts (``version_provenance.counted_from``).

Exit status: 0 when the floor is current, 1 when it is behind (the report names
the version), 2 on an error. Pull requests that no installable version carries
yet are reported and do not fail the check: the next bump brings them. With
``--warn-only`` (the workflow's push to main, which must never turn main red)
a floor that is behind or any error is one ``::warning::`` line, and the exit
status is 0. An error also goes to the job summary.

It uses only the standard library and ``version_provenance``, so a workflow
can run it with a bare ``python3``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


vp = _load(
    "contributor_floor_version_provenance",
    ROOT / "src" / "axiom_encode" / "version_provenance.py",
)
effects = _load(
    "contributor_floor_validation_effect",
    ROOT / "scripts" / "check_validation_effect.py",
)

FLOOR_FILE = "src/axiom_encode/encode_queue/kit.py"
_FLOOR = re.compile(r'(?m)^CONTRIBUTOR_RUNTIME_FLOOR\s*=\s*"([^"]+)"\s*$')
# The merge of axiom-encode#2942. A provisioner at a merge that holds it counts
# a version from the bump App's landing; an older one, from the bump's commit.
LANDING_RULE_MERGE = "76694ed268866274f688499cda5db470d67e5b18"
# Run from the contributor's checkout, which preflight holds at main's version.
CHECKOUT_PREFIXES = ("src/axiom_encode/encode_queue/", "scripts/local_encode_runner/")
# Runtime files outside the encoder package: the signing supervisor and its
# provisioner, which the installed runtime holds.
EXTRA_RUNTIME_PREFIXES = (
    "cmd/axiom-encode-signing-supervisor/",
    "scripts/provision_verification_supervisor.py",
    "go.mod",
    "go.sum",
)
# The prompt and the workspace that the encoder reads. A heuristic: some of
# these files also hold code that changes no encoder input, and such a change
# counts as a raise too (an extra install), which costs less than a missed one
# (a unit's only attempt).
ENCODE_INPUT_PATHS = (
    "src/axiom_encode/prompts/",
    "src/axiom_encode/packs/",
    "src/axiom_encode/concepts/data/",
    "src/axiom_encode/retry_feedback.py",
    "src/axiom_encode/producer_review_guidance.py",
    "src/axiom_encode/harness/evals.py",
    "src/axiom_encode/harness/eval_prompt_surface.py",
    "src/axiom_encode/harness/surrounding_context.py",
    "src/axiom_encode/harness/limiting_text.py",
    "src/axiom_encode/harness/reviewed_context_pages.py",
    "src/axiom_encode/harness/data/reviewed_context_pages.jsonl",
    "src/axiom_encode/harness/coverage_index.py",
    "src/axiom_encode/harness/context_budget.py",
    "src/axiom_encode/harness/importer_interface.py",
    "src/axiom_encode/harness/split_offer.py",
    "src/axiom_encode/harness/dependency_stubs.py",
    "src/axiom_encode/harness/start_date_evidence.py",
    "src/axiom_encode/harness/text_number_forms.py",
    "src/axiom_encode/harness/text_unchanged_since.py",
    "src/axiom_encode/harness/publisher_history_notes.py",
)
_PULL_REQUEST = re.compile(r"^Merge pull request #(\d+) from \S+?/(\S+)$")
# A "Contributor floor" key, after headings, list markers, quotes and
# emphasis, with any hyphen, underscore or space between the words; then the
# value.
_FLOOR_KEY = re.compile(
    r"^contributor[\s\-_\u2010-\u2015\u00a0]*floor(?![A-Za-z0-9])[\s*_`]*:?[\s*_`]*(.*)$",
    re.I,
)
_LINE_LEAD = re.compile(r"^(?:\s*(?:#{1,6}|[-*+>]|\d+[.)])\s+|\s*[*_`]+|\s+)+")
REPOSITORY = "TheAxiomFoundation/axiom-encode"


@dataclass(frozen=True)
class Release:
    version: str
    merge: str  # main's first commit at this version: the bump's merge
    installable: bool
    reason: str


@dataclass(frozen=True)
class Change:
    commit: str
    number: int | None
    reason: str

    @property
    def name(self) -> str:
        return f"#{self.number}" if self.number else self.commit[:12]


@dataclass(frozen=True)
class Verdict:
    floor: str
    head: str
    head_version: str
    raise_to: str | None
    changes: tuple[Change, ...]
    carried: Mapping[str, str]  # change commit -> lowest version that holds it
    pending: tuple[Change, ...]
    skipped: tuple[Release, ...]  # versions above the floor that cannot be installed
    # The merge of the raise_to bump: CONTRIBUTOR_RUNTIME_FLOOR_COMMIT moves to it.
    raise_to_merge: str | None = None


def _git(repo: Path, *args: str) -> str:
    return vp._git(repo, *args)


def _numeric(version: str) -> tuple[int, ...]:
    key = vp._numeric(version)
    if key is None:
        raise ValueError(f"{version!r} is not a numeric version")
    return key


def floor_at(repo: Path, ref: str) -> str:
    match = _FLOOR.search(vp.show_file(repo, ref, FLOOR_FILE) or "")
    if match is None:
        raise ValueError(f"{FLOOR_FILE} at {ref} declares no CONTRIBUTOR_RUNTIME_FLOOR")
    return match.group(1)


def _is_ancestor(repo: Path, older: str, newer: str) -> bool:
    completed = subprocess.run(
        [
            vp._git_binary(),
            "-C",
            str(repo),
            "merge-base",
            "--is-ancestor",
            older,
            newer,
        ],
        capture_output=True,
        env=vp._git_environment(),
    )
    return completed.returncode == 0  # 1: not an ancestor; 128: unknown commit


def installable(
    repo: Path, version: str, merge: str, landing_rule_merge: str | None
) -> tuple[bool, str]:
    """Whether the provisioner at ``merge`` accepts ``merge`` as ``version``."""
    declared = vp.versions_at(repo, merge)
    if set(declared.values()) != {version}:
        return False, f"the version files disagree ({declared})"
    bump = vp.latest_version_commit(repo, merge)
    if bump is None:
        return False, "no bump commit"
    landing_rule = bool(landing_rule_merge) and _is_ancestor(
        repo, landing_rule_merge, merge
    )
    start = vp.counted_from(repo, merge, bump, version) if landing_rule else bump
    changed = set(vp._changed_since(repo, start, merge))
    changed.update(vp.main_history_changes(repo, merge, start, version))
    if not changed:
        return True, ""
    rule = (
        "counts from the bump's own commit"
        if start == bump
        else "counts from the bump's merge"
    )
    return False, (
        f"{len(changed)} encoder file(s) changed after {start[:12]}, and the "
        f"provisioner at this merge {rule} (e.g. {sorted(changed)[0]})"
    )


def arrivals(repo: Path, ref: str) -> list[tuple[str, str]]:
    """``(version, merge)`` for each version that main reached on its
    first-parent line, oldest first, at the commit where it arrived (the bump's
    merge: a contributor installs the runtime of that commit)."""
    seen: tuple[int, ...] = ()
    found: list[tuple[str, str]] = []
    for commit, version in reversed(vp.first_parent_versions(repo, ref)):
        key = vp._numeric(version) if version else None
        if key is not None and key > seen:
            seen = key
            found.append((version, commit))
    return found


def _changed_paths(repo: Path, commit: str) -> list[str]:
    parents = _git(repo, "rev-list", "--parents", "-n", "1", commit).split()[1:]
    if not parents:
        return []
    names = _git(
        repo, "diff", "--name-only", "--no-renames", "-z", parents[0], commit
    ).split("\0")
    return [name for name in names if name]


def declared_floor(body: str) -> tuple[str | None, str]:
    """The ``Contributor floor`` declaration of a body: ``raise``, ``none`` or
    None, and the words as written.

    Lenient, never an error: the key may carry list markers, emphasis and a
    hyphen; the value is its first word. A value other than raise or none
    counts as raise, and so does a body that declares both.
    """
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    text = effects._FENCE_RE.sub("", text)
    values = []
    for line in text.splitlines():
        match = _FLOOR_KEY.match(_LINE_LEAD.sub("", line, count=1))
        if match:
            words = match.group(1).split()
            values.append(words[0].strip("`*_.,;:!?()[]\"'").lower() if words else "")
    if not values:
        return None, ""
    written = ", ".join(value or "(empty)" for value in values)
    if all(value == "none" for value in values):
        return "none", written
    return "raise", written


def runtime_paths(paths: list[str], *, bump_merge: bool) -> list[str]:
    """The changed paths that the installed runtime holds. The version files
    count, except in a merge of the bump App's pull request."""
    return [
        path
        for path in paths
        if (vp.is_versioned_path(path) or path.startswith(EXTRA_RUNTIME_PREFIXES))
        and not path.startswith(CHECKOUT_PREFIXES)
        and not (bump_merge and path in vp.VERSION_FILES)
    ]


def _candidates(
    repo: Path, start: str, ref: str
) -> list[tuple[str, int | None, list[str]]]:
    """Every pull request merge on the first-parent line after ``start``, and
    every other commit there that changes the runtime: ``(commit, pull
    request, runtime paths)``, oldest first."""
    found = []
    for commit in _git(
        repo, "rev-list", "--first-parent", "--reverse", f"{start}..{ref}"
    ).split():
        subject = _git(repo, "log", "-1", "--format=%s", commit).strip()
        match = _PULL_REQUEST.match(subject)
        bump_merge = bool(match) and match.group(2).startswith(vp._BUMP_BRANCH)
        runtime = runtime_paths(_changed_paths(repo, commit), bump_merge=bump_merge)
        if match or runtime:
            found.append((commit, int(match.group(1)) if match else None, runtime))
    return found


def classify(number: int | None, runtime: list[str], body: str | None) -> str | None:
    """Why this change needs a raise, or None."""
    declared, written = declared_floor(body or "")
    if declared == "raise":
        if written == "raise":
            return "declares 'Contributor floor: raise'"
        return (
            f"declares 'Contributor floor: {written}' (read as raise: only raise "
            "or none is known)"
        )
    if declared == "none" or not runtime:
        return None
    if number is None:
        return "changes the runtime outside a pull request; judge it by hand"
    effect, _ = effects.validation_effect_issues(body)
    if effect in ("loosen", "tighten"):
        return f"Validation effect: {effect}"
    inputs = sorted(p for p in runtime if p.startswith(ENCODE_INPUT_PATHS))
    if inputs:
        return f"changes the encode input ({', '.join(inputs)})"
    return None


def fetch_bodies(
    numbers: list[int], repository: str = REPOSITORY, token: str | None = None
) -> dict[int, str]:
    """Pull request bodies, read with GitHub's GraphQL API in batches of 50."""
    if not numbers:
        return {}
    if not token:
        raise ValueError("set GITHUB_TOKEN (or GH_TOKEN), or pass --pr-bodies")
    owner, name = repository.split("/", 1)
    bodies: dict[int, str] = {}
    for index in range(0, len(numbers), 50):
        batch = numbers[index : index + 50]
        fields = " ".join(
            f"p{number}: pullRequest(number: {number}) {{ number body }}"
            for number in batch
        )
        query = (
            "query($owner: String!, $name: String!) { "
            f"repository(owner: $owner, name: $name) {{ {fields} }} }}"
        )
        request = urllib.request.Request(
            "https://api.github.com/graphql",
            data=json.dumps(
                {"query": query, "variables": {"owner": owner, "name": name}}
            ).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
        if payload.get("errors"):
            raise ValueError(f"GitHub refused the query: {payload['errors']}")
        repository_data = (payload.get("data") or {}).get("repository") or {}
        for item in repository_data.values():
            if item:
                bodies[int(item["number"])] = item.get("body") or ""
    missing = sorted(set(numbers) - set(bodies))
    if missing:
        raise ValueError(f"no pull request body for {missing}")
    return bodies


def check(
    repo: Path,
    ref: str = "HEAD",
    *,
    bodies: Mapping[int, str] | None = None,
    floor: str | None = None,
    landing_rule_merge: str | None = LANDING_RULE_MERGE,
    repository: str = REPOSITORY,
    token: str | None = None,
) -> Verdict:
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise ValueError(f"{repo} is a shallow clone; the check needs full history")
    head = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}").strip()
    floor = floor or floor_at(repo, head)
    history = arrivals(repo, head)
    if not history:
        raise ValueError(f"no version on the first-parent line of {ref}")
    head_version = history[-1][0]
    by_version = dict(history)
    if floor not in by_version:
        raise ValueError(f"the floor {floor} is not a version that main reached")
    floor_merge = by_version[floor]
    candidates = _candidates(repo, floor_merge, head)
    wanted = sorted({number for _, number, _ in candidates if number})
    if bodies is None:
        bodies = fetch_bodies(wanted, repository, token)
    changes = []
    for commit, number, runtime in candidates:
        if number is not None and number not in bodies:
            raise ValueError(f"no pull request body for #{number}")
        reason = classify(number, runtime, bodies.get(number) if number else None)
        if reason:
            changes.append(Change(commit, number, reason))
    order = {
        commit: index
        for index, commit in enumerate(
            _git(
                repo,
                "rev-list",
                "--first-parent",
                "--reverse",
                f"{floor_merge}..{head}",
            ).split()
        )
    }
    above = [(v, merge) for v, merge in history if _numeric(v) > _numeric(floor)]
    carried = {
        change.commit: next(
            (v for v, merge in above if order[change.commit] <= order[merge]), ""
        )
        for change in changes
    }
    checked: list[Release] = []
    for version, merge in above if changes else []:
        ok, why = installable(repo, version, merge, landing_rule_merge)
        checked.append(Release(version, merge, ok, why))
    usable = [release for release in checked if release.installable]
    covered = (
        [c for c in changes if order[c.commit] <= order[usable[-1].merge]]
        if usable
        else []
    )
    raise_to = raise_to_merge = None
    if covered:
        last = max(order[c.commit] for c in covered)
        raise_to, raise_to_merge = next(
            (r.version, r.merge) for r in usable if order[r.merge] >= last
        )
    pending = tuple(c for c in changes if c not in covered)
    skipped = tuple(
        r
        for r in checked
        if not r.installable
        and (raise_to is None or _numeric(r.version) < _numeric(raise_to))
    )
    return Verdict(
        floor,
        head,
        head_version,
        raise_to,
        tuple(changes),
        carried,
        pending,
        skipped,
        raise_to_merge,
    )


def report(verdict: Verdict) -> str:
    lines = [
        f"Contributor runtime floor: {verdict.floor}; main at "
        f"{verdict.head[:12]} is {verdict.head_version}.",
        "",
    ]
    if verdict.raise_to:
        lines += [
            f"**Raise the floor to {verdict.raise_to}**: the lowest version that "
            "carries every change below and that the provisioner can install. "
            f'Set `CONTRIBUTOR_RUNTIME_FLOOR = "{verdict.raise_to}"` and '
            f'`CONTRIBUTOR_RUNTIME_FLOOR_COMMIT = "{verdict.raise_to_merge}"` '
            f"(the bump's merge, which contributors install and preflight "
            f"checks) in `{FLOOR_FILE}` in a pull request.",
            "",
        ]
    else:
        lines += ["The floor is current.", ""]
    if verdict.changes:
        lines += [
            "| Change | Merge | Why | First version with it |",
            "|---|---|---|---|",
        ]
        for change in verdict.changes:
            lines.append(
                f"| {change.name} | {change.commit[:12]} | {change.reason} | "
                f"{verdict.carried.get(change.commit) or 'no bump yet'} |"
            )
        lines.append("")
    for release in verdict.skipped:
        lines.append(f"- {release.version} cannot be installed: {release.reason}.")
    if verdict.pending:
        names = ", ".join(change.name for change in verdict.pending)
        if lines[-1]:
            lines.append("")
        lines += [
            f"Waiting for an installable version bump: {names}. Raise the floor "
            "again when one carries them.",
        ]
    return "\n".join(lines).rstrip() + "\n"


def _summarize(path: Path | None, text: str) -> None:
    if path is None:
        return
    try:
        with path.open("a", encoding="utf-8") as summary:
            summary.write(text)
    except OSError as exc:
        print(f"::warning::could not write the job summary: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument(
        "--floor", help="the floor to judge (default: the one declared at --ref)"
    )
    parser.add_argument(
        "--pr-bodies",
        type=Path,
        help="a JSON object of pull request number to body, read instead of GitHub",
    )
    parser.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY") or REPOSITORY
    )
    parser.add_argument("--summary", type=Path, help="also append the report here")
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="report a floor that is behind, or an error, as a warning; exit 0",
    )
    args = parser.parse_args(argv)
    bodies = None
    if args.pr_bodies:
        raw = json.loads(args.pr_bodies.read_text(encoding="utf-8"))
        bodies = {int(number): body or "" for number, body in raw.items()}
    try:
        verdict = check(
            args.repo,
            args.ref,
            bodies=bodies,
            floor=args.floor,
            repository=args.repository,
            token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
        )
    except Exception as exc:  # noqa: BLE001 - a push to main must not turn red
        if not args.warn_only and not isinstance(
            exc, (ValueError, subprocess.CalledProcessError, OSError)
        ):
            raise
        message = f"contributor runtime floor check failed: {exc}"
        _summarize(args.summary, f"**{message}**\n")
        level = "warning" if args.warn_only else "error"
        print(f"::{level}::{message}")
        return 0 if args.warn_only else 2
    text = report(verdict)
    print(text, end="")
    _summarize(args.summary, text)
    if verdict.raise_to:
        names = ", ".join(
            change.name for change in verdict.changes if change not in verdict.pending
        )
        level = "warning" if args.warn_only else "error"
        print(
            f"::{level}::the contributor runtime floor {verdict.floor} is behind; "
            f"raise it to {verdict.raise_to} for {names}"
        )
        return 0 if args.warn_only else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
