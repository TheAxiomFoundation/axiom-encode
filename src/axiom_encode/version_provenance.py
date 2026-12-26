"""Encoder version provenance at any git ref, with no third-party imports.

The encoder version must name exactly one encoder state: an encoder-affecting
file may not change after the latest commit that increased the version, or
after the merge that landed that commit on the published ``main`` when the
merge is exactly a version bump (``counted_from``). The
``--apply`` guard in ``cli.py`` and the provisioner enforce this at ``HEAD``.
This module checks the same rule at any ref, so that

- ``ci_parity`` can refuse an encoder pin whose code is newer than its version,
- the re-encode workflow can pick the newest versioned commit of ``main``
  to sign from (``signing_commit``), and refuse before the encode job starts
  when there is none (and before the attempt budget counts the run), and
- the post-merge bump workflow can tell whether ``main`` needs a bump, and make
  it (axiom-encode#2048).

The bump leaves ``changelog.d/`` alone: those are towncrier fragments, which
CI checks with ``towncrier build --draft`` and nothing compiles yet.

It uses only the standard library, so a workflow can run it as a script with a
bare ``python3`` before any dependency is installed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION_FILES = (
    "pyproject.toml",
    "src/axiom_encode/__init__.py",
    "uv.lock",
)
VERSIONED_PREFIXES = ("src/axiom_encode/",)
VERSIONED_FILES = frozenset({"pyproject.toml", "uv.lock"})
CHANGELOG = "CHANGELOG.md"

_PYPROJECT_VERSION = re.compile(r'(?m)^version\s*=\s*"([^"]+)"\s*$')
# The same patterns as cli's _extract_*_version, so both read one version.
_PACKAGE_VERSION = re.compile(r'(?m)^__version__\s*=\s*"([^"]+)"\s*$')
_LOCK_VERSION = re.compile(
    r'(?ms)^\[\[package\]\]\s*^name\s*=\s*"axiom-encode"\s*^version\s*=\s*"([^"]+)"'
)
_BUMP_BRANCH = "automation/encoder-version-"
# The bump workflow's GitHub App, as a pull request's author login.
BUMP_APP_LOGIN = "axiom-encoder-version-bump[bot]"
BUMP_WORKFLOW = ".github/workflows/encoder-version-bump.yml"
# Signing from the newest versioned main commit C below an unversioned head H
# (``signing_commit``). The provisioner keeps its own copy of every value
# here; a test keeps them equal.
SIGNING_WORKFLOW = ".github/workflows/targeted-signed-reencode.yml"
# At most this many first-parent merges may lie between C and H, and the
# oldest of them may be at most this old: a bump that stalls closes signing
# again, as before, so the stall is noticed. The measured bump lag over
# 2026-11-10..24 was 62 min median and 179 min at most.
SIGNING_MAX_BEHIND = 5
SIGNING_MAX_AGE_SECONDS = 4 * 3600
# What may differ between C and H besides the versioned paths: files that no
# step of the signed re-encode job reads from the encoder checkout. Anything
# else (scripts/, cmd/, go.mod, data/, review-guidance/, .github/, agent
# instruction files, any new path) means the run would execute stale
# non-versioned code or data, so signing waits for the bump, as before.
SIGNING_INERT_PREFIXES = ("tests/", "docs/", "changelog.d/")
SIGNING_INERT_FILES = frozenset({"CHANGELOG.md", "README.md", "PROGRESS.md"})
# Versioned paths that must nevertheless be equal at C and H: the code that
# decides whether a run may sign, which commit it signs from, and that holds
# or checks the signing trust. A run of C executes C's copy, so a pending
# change here is never used before its bump; but a pending change here may be
# a fix to the lane itself, and then C's copy must not keep signing either.
# Signing waits for the bump, as before. Other encoder source (``cli.py``
# included) is not listed: it changes in a third of all merges, and a fix
# there is forced with ``AXIOM_SIGNING_HEAD_ONLY``.
SIGNING_LANE_PREFIXES = ("src/axiom_encode/notary/",)
SIGNING_LANE_FILES = frozenset(
    {
        "src/axiom_encode/version_provenance.py",
        "src/axiom_encode/reviewed_pr_admission.py",
        "src/axiom_encode/prepare_signed_backfill.py",
        # Holds the part of the module above that decides a cascade publication.
        "src/axiom_encode/reviewed_replacement_pin_cascade.py",
        # The receipt readers, the admission and the run binding of the lane.
        "src/axiom_encode/reviewed_replacement_receipt.py",
        "src/axiom_encode/reviewed_replacement_admission.py",
        "src/axiom_encode/reviewed_replacement_run.py",
        # The page that a person reads before the approval of an end date.
        "src/axiom_encode/stated_day.py",
        "src/axiom_encode/signing_broker.py",
        "src/axiom_encode/_trusted_signing_bootstrap.py",
    }
)
_PR_MERGE = re.compile(r"^Merge pull request #(\d+) from \S+?/(\S+)$")


def _git_environment() -> dict[str, str]:
    """The ambient environment minus GIT_* values, with history rewrites off.

    A GIT_DIR, GIT_CONFIG_* or similar value would read another repository or
    another history than the one at ``repo``. Replacement refs and grafts in
    ``repo`` itself would do the same: ``git replace --graft`` can drop a
    commit's parents, so an unversioned commit looks like its own bump. Every
    read here therefore sees the stored objects only, as ``reviewed_replacement``
    and ``retired_apply`` do. ``log.showSignature`` stays off, so a repository's
    ``gpg.program`` never runs on a read here.
    """
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith("GIT_")
    }
    environment.update(
        GIT_GRAFT_FILE=os.devnull,
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_NO_LAZY_FETCH="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_COUNT="2",
        GIT_CONFIG_KEY_0="core.commitGraph",
        GIT_CONFIG_VALUE_0="false",
        GIT_CONFIG_KEY_1="log.showSignature",
        GIT_CONFIG_VALUE_1="false",
        GIT_TERMINAL_PROMPT="0",
    )
    return environment


def _git_binary() -> str:
    """git from the caller's PATH: a scrubbed environment may have none."""
    return shutil.which("git") or "git"


def _git(
    repo: Path,
    *args: str,
    environment: dict[str, str] | None = None,
    timeout: float | None = None,
) -> str:
    """Run git at ``repo`` under ``environment`` (default: ``_git_environment``).

    A caller with a stricter environment, such as the ``--apply`` guard's
    ``_read_only_git_environment``, passes its own.
    """
    return subprocess.run(
        [_git_binary(), "-C", str(repo), *args],
        capture_output=True,
        check=True,
        text=True,
        env=environment if environment is not None else _git_environment(),
        timeout=timeout,
    ).stdout


def show_file(repo: Path, ref: str, path: str) -> str | None:
    """``path`` at ``ref`` as stored, or None when it is missing or unreadable."""
    try:
        return _show(repo, ref, path)
    except subprocess.CalledProcessError:
        return None


def _show(repo: Path, ref: str, path: str) -> str | None:
    """``path`` at ``ref`` as stored, or None when ``ref``'s tree has no such
    path.

    Only a tree that was read and does not list the path is "absent". A git
    failure raises ``CalledProcessError``: the version rule must never take an
    unreadable version file for a missing one, which would make a versioned
    commit look unversioned and let an older commit sign.
    """
    listed = _git(repo, "ls-tree", "-z", "--full-tree", ref, "--", path)
    if not listed:
        return None
    return _git(repo, "show", "--end-of-options", f"{ref}:{path}", "--")


def _first(pattern: re.Pattern[str], text: str | None) -> str | None:
    match = pattern.search(text or "")
    return match.group(1) if match else None


def versions_at(repo: Path, ref: str) -> dict[str, str | None]:
    """The version each version file declares at ``ref``."""
    return {
        "pyproject": _first(_PYPROJECT_VERSION, _show(repo, ref, "pyproject.toml")),
        "package": _first(
            _PACKAGE_VERSION, _show(repo, ref, "src/axiom_encode/__init__.py")
        ),
        "lock": _first(_LOCK_VERSION, _show(repo, ref, "uv.lock")),
    }


def _numeric(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    if not parts or any(not part.isdecimal() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _increased(current: str | None, previous: str | None) -> bool:
    if not current:
        return False
    if not previous:
        return True
    current_key, previous_key = _numeric(current), _numeric(previous)
    if current_key is None or previous_key is None:
        return current > previous
    return current_key > previous_key


def _first_parent(repo: Path, commit: str) -> str | None:
    parts = _git(repo, "rev-list", "--parents", "-n", "1", commit).split()
    return parts[1] if len(parts) > 1 else None


def latest_version_commit(repo: Path, ref: str = "HEAD") -> str | None:
    """The latest commit reachable from ``ref`` that increased the version.

    Same choice as ``cli._latest_axiom_encode_version_commit`` and the
    provisioner: prefer the bump to the version ``ref`` declares, else the
    latest increase of any kind. ``main_history_changes`` adds two rules on
    ``ref``'s first-parent history that all three copies apply.
    """
    ref_version = versions_at(repo, ref).get("pyproject")
    if not ref_version:
        return None
    fallback = None
    for commit in _git(repo, "log", "--format=%H", ref, "--", *VERSION_FILES).split():
        current = versions_at(repo, commit)
        if not current.get("pyproject") or not current.get("package"):
            continue
        parent = _first_parent(repo, commit)
        previous = versions_at(repo, parent).get("pyproject") if parent else None
        if not _increased(current.get("pyproject"), previous):
            continue
        if fallback is None:
            fallback = commit
        if current.get("pyproject") == ref_version:
            return commit
    return fallback


def _pyproject_versions(
    repo: Path, commits: list[str], environment: dict[str, str] | None = None
) -> list[str | None]:
    """The pyproject version at each commit, read in one ``git cat-file`` run."""
    if not commits:
        return []
    completed = subprocess.run(
        [_git_binary(), "-C", str(repo), "cat-file", "--batch"],
        input="".join(f"{commit}:pyproject.toml\n" for commit in commits).encode(),
        capture_output=True,
        check=True,
        env=environment if environment is not None else _git_environment(),
    )
    data, offset, versions = completed.stdout, 0, []
    for commit in commits:
        end = data.index(b"\n", offset)
        header = data[offset:end].decode().split()
        offset = end + 1
        if len(header) != 3:  # "<object> missing": no content follows
            # git says "missing" for a path that the tree does not list and
            # for a listed blob that the repository lacks. Only the first is
            # "declares no version"; reading the second one raises.
            if _git(
                repo,
                "ls-tree",
                "--full-tree",
                commit,
                "--",
                "pyproject.toml",
                environment=environment,
            ):
                _git(
                    repo,
                    "cat-file",
                    "-e",
                    f"{commit}:pyproject.toml",
                    environment=environment,
                )
            versions.append(None)
            continue
        size = int(header[2])
        content = data[offset : offset + size]
        offset += size + 1  # every object's content, a blob or not, then LF
        if header[1] != "blob":
            versions.append(None)
            continue
        versions.append(_first(_PYPROJECT_VERSION, content.decode("utf-8", "replace")))
    return versions


def first_parent_versions(
    repo: Path, ref: str = "HEAD", environment: dict[str, str] | None = None
) -> list[tuple[str, str | None]]:
    """``(commit, version)`` for each first-parent commit of ``ref`` that changed
    pyproject.toml against its first parent, newest first.

    This is the version history of ``main`` itself: a merged branch's own
    commits are not on it, and a merge counts as one change to the version
    that ``main`` declares.
    """
    commits = _git(
        repo,
        "log",
        "--first-parent",
        "--format=%H",
        ref,
        "--",
        "pyproject.toml",
        environment=environment,
    ).split()
    return list(zip(commits, _pyproject_versions(repo, commits, environment)))


def _highest(versions: list[str | None]) -> str | None:
    numeric = [(key, v) for v in versions if v and (key := _numeric(v)) is not None]
    return max(numeric)[1] if numeric else None


def _first_parent_arrival(
    history: list[tuple[str, str | None]], version: str
) -> str | None:
    """The oldest first-parent commit at which ``main`` came to declare
    ``version``: every commit after it runs under that version, also when
    ``main`` left the version and declared it again later.

    ``history`` is newest first, so this walks it from the end.
    """
    for index, (commit, declared) in reversed(list(enumerate(history))):
        if declared != version:
            continue
        older = history[index + 1][1] if index + 1 < len(history) else None
        if older != version:
            return commit
    return None


def is_versioned_path(path: str) -> bool:
    return path in VERSIONED_FILES or path.startswith(VERSIONED_PREFIXES)


def unversioned_changes(repo: Path, ref: str = "HEAD") -> list[str]:
    """Encoder-affecting paths that changed at ``ref`` after its latest bump
    (after the merge that landed it, see ``counted_from``).

    Deletions and both sides of a move count, and ``-z`` keeps non-ASCII names
    unquoted, as in cli and the provisioner. Raises ``ValueError`` when the
    history is shallow, the version files disagree or no bump exists.
    """
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        # A shallow boundary commit reads as a bump and hides older changes.
        raise ValueError(f"{repo} is a shallow clone; the check needs full history")
    versions = versions_at(repo, ref)
    if not all(versions.values()) or len(set(versions.values())) != 1:
        raise ValueError(
            f"inconsistent encoder version metadata at {ref} "
            f"(pyproject={versions['pyproject']}, package={versions['package']}, "
            f"lock={versions['lock']})"
        )
    bump = latest_version_commit(repo, ref)
    if bump is None:
        raise ValueError(f"no committed encoder version bump is reachable from {ref}")
    start = counted_from(repo, ref, bump, versions["pyproject"])
    changed = set(_changed_since(repo, start, ref))
    changed.update(main_history_changes(repo, ref, start, versions["pyproject"]))
    return sorted(changed)


def signing_commit(
    repo: Path,
    ref: str = "HEAD",
    *,
    head_only: bool = False,
    max_behind: int = SIGNING_MAX_BEHIND,
    max_age_seconds: int = SIGNING_MAX_AGE_SECONDS,
    now: float | None = None,
    workflow: str = SIGNING_WORKFLOW,
) -> str:
    """The encoder commit that a signed run dispatched at ``ref`` executes.

    ``ref`` (H) itself when ``unversioned_changes`` is empty there. Otherwise
    the newest commit C on H's first-parent history at which it is empty,
    provided that

    - ``head_only`` is off;
    - C and every first-parent commit after it up to H is a two-parent merge,
      so each of them was a main head (no rebase-merged intermediate commit);
    - at most ``max_behind`` such merges lie after C;
    - the oldest of them was committed at most ``max_age_seconds`` before
      ``now``;
    - H differs from C only in versioned paths and in
      ``SIGNING_INERT_PREFIXES`` / ``SIGNING_INERT_FILES``, so every
      non-versioned file the run reads (scripts, Go sources, data, workflows)
      is H's own; in particular ``workflow`` is byte for byte H's;
    - no signing-lane path (``SIGNING_LANE_PREFIXES`` / ``SIGNING_LANE_FILES``)
      differs between C and H: a pending change to the lane waits for its
      bump, and until then nothing signs.

    Only the newest versioned commit is ever a candidate; when it fails one of
    the conditions the run refuses, as it did before. A commit whose version
    files disagree counts as unversioned. Raises ``ValueError`` with the reason.
    """
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        raise ValueError(f"{repo} is a shallow clone; the check needs full history")
    if max_behind < 0:
        raise ValueError("the signing lag bound must not be negative")
    try:
        head = _git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
        ).strip()
    except subprocess.CalledProcessError:
        raise ValueError(f"{ref} does not name a commit in {repo}") from None
    if _blob(repo, head, workflow) is None:
        raise ValueError(f"{workflow} is absent at {head[:12]}")
    chain = _git(
        repo, "rev-list", "--first-parent", f"--max-count={max_behind + 1}", head
    ).split()
    wait = "re-dispatch once the version bump has landed"
    for index, commit in enumerate(chain):
        try:
            versioned = not unversioned_changes(repo, commit)
        except ValueError:
            versioned = False
        if versioned:
            break
        if head_only:
            raise ValueError(
                f"encoder-affecting files changed at {head[:12]} after the "
                "latest encoder version bump, and this run signs only from the "
                f"dispatched head; {wait}"
            )
    else:
        raise ValueError(
            f"no versioned encoder commit among the {len(chain)} newest "
            f"first-parent commits of {head[:12]} (at most {max_behind} merges "
            f"may wait for a bump); {wait}"
        )
    if index == 0:
        return head
    refusal = _signing_lag_refusal(
        repo,
        commit,
        head,
        chain[: index + 1],
        max_age_seconds=max_age_seconds,
        now=time.time() if now is None else now,
        workflow=workflow,
    )
    if refusal:
        raise ValueError(
            f"the newest versioned commit {commit[:12]} cannot sign for "
            f"{head[:12]}: {refusal}; {wait}"
        )
    return commit


def is_signing_inert_path(path: str) -> bool:
    """A path that no step of the signed re-encode job reads from the encoder."""
    return path in SIGNING_INERT_FILES or path.startswith(SIGNING_INERT_PREFIXES)


def is_signing_lane_path(path: str) -> bool:
    """A versioned path whose pending change closes signing until its bump."""
    return path in SIGNING_LANE_FILES or path.startswith(SIGNING_LANE_PREFIXES)


def _signing_lag_refusal(
    repo: Path,
    commit: str,
    head: str,
    span: list[str],
    *,
    max_age_seconds: int,
    now: float,
    workflow: str,
) -> str | None:
    """Why ``commit`` may not sign for ``head``, or None. ``span`` is the
    first-parent history from ``head`` down to ``commit``, both included."""
    for member in span:
        parents = _git(repo, "rev-list", "--parents", "-n", "1", member).split()
        if len(parents) != 3:
            return f"{member[:12]} is not a two-parent merge"
    oldest_after = span[-2]
    committed = int(_git(repo, "show", "-s", "--format=%ct", oldest_after).strip())
    age = now - committed
    if age < 0:
        return f"its first unversioned merge {oldest_after[:12]} is dated in the future"
    if age > max_age_seconds:
        return (
            f"its first unversioned merge {oldest_after[:12]} is older than "
            f"{max_age_seconds // 3600} h; the version bump looks stalled"
        )
    # Every path, whatever the repository's own diff configuration: no rename
    # pairing (a moved script must count at its old path) and no hidden
    # submodule (gitlink) change.
    changed = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        "--ignore-submodules=none",
        "--no-relative",
        "-z",
        commit,
        head,
    ).split("\0")
    outside = sorted(
        path
        for path in changed
        if path and not is_versioned_path(path) and not is_signing_inert_path(path)
    )
    if outside:
        shown = ", ".join(outside[:8])
        more = f", and {len(outside) - 8} more" if len(outside) > 8 else ""
        return f"non-versioned files changed after it: {shown}{more}"
    lane = sorted(path for path in changed if path and is_signing_lane_path(path))
    if lane:
        shown = ", ".join(lane[:8])
        more = f", and {len(lane) - 8} more" if len(lane) > 8 else ""
        return f"signing-lane files changed after it: {shown}{more}"
    if _blob(repo, commit, workflow) != _blob(repo, head, workflow):
        return f"{workflow} differs"
    return None


def _blob(repo: Path, commit: str, path: str) -> str | None:
    try:
        return _git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{commit}:{path}"
        ).strip()
    except subprocess.CalledProcessError:
        return None


def counted_from(
    repo: Path,
    ref: str,
    bump: str,
    version: str,
    *,
    environment: dict[str, str] | None = None,
) -> str:
    """The commit after which an encoder change needs a new version: ``bump``,
    or the merge that brought it to main when that merge is exactly a bump.

    The bump workflow writes its commit on the main head it sees. A pull request
    that is ahead of the bump in the merge queue lands between that head and
    the bump's merge. On main's first-parent line the version starts at the
    merge, so it still names one encoder state there: the merge's own, which
    holds that pull request. Changes after the merge need a new bump, as before.

    Only ``ref``'s first-parent arrival at ``version`` can count, only when
    that merge is on the first-parent line of GitHub's main (``_is_published``),
    GitHub made it for the bump App's pull request (``_is_the_apps_landing``),
    and ``_bump_landing_refusal`` finds nothing. Any other merge, such as one of a
    pull request with a hand bump, counts from ``bump`` as before. So does a
    merge of the bump's commit into a private branch, whose own changes no
    published version names: GitHub signs no commit of a person with the App
    as its author, also when the origin is a private clone or a fork.
    The ``--apply`` guard calls this function; the provisioner keeps its own
    copy.
    """
    arrival = _first_parent_arrival(
        first_parent_versions(repo, ref, environment), version
    )
    if arrival is None or arrival == bump:
        return bump
    if _parents(repo, arrival, environment)[1:] != [bump]:
        return bump
    if not _changed_since(repo, bump, arrival, environment):
        return bump  # Nothing landed ahead of it: both starts give one verdict.
    if not _is_the_apps_landing(repo, arrival, environment):
        return bump
    if _bump_landing_refusal(repo, arrival, environment) is not None:
        return bump
    if not _is_published(arrival, environment):
        return bump
    return arrival


# The encoder's own repository, which is public: reading it needs no login.
PUBLISHED_REPOSITORY = "https://github.com/TheAxiomFoundation/axiom-encode"


def _is_published(commit: str, environment: dict[str, str] | None = None) -> bool:
    """Whether ``commit`` is on the first-parent line of GitHub's main.

    Asks GitHub, because the checkout's ``origin/main`` can name another commit:
    someone moved it, the checkout is a clone of a fork, or, on a file system
    that ignores letter case, a fetch wrote a branch named ``Main`` over it.
    main's commits, without their files, are fetched by its full name into a new
    empty repository. Nothing of the checkout is read.

    False when GitHub cannot be read: the rule then counts from the bump's
    commit, as it did before it knew landings. Any other git failure raises.
    """
    with tempfile.TemporaryDirectory() as directory:
        empty = Path(directory)
        _git(empty, "init", "--quiet", "--bare", "--template=", environment=environment)
        try:
            _git(
                empty,
                *_FETCH_PUBLISHED_MAIN,
                PUBLISHED_REPOSITORY,
                "+refs/heads/main:refs/axiom/checked-main",
                environment=environment,
                timeout=PUBLISHED_READ_SECONDS,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(
                f"could not read main from {PUBLISHED_REPOSITORY}, so the encoder "
                f"version counts from its bump's own commit: {exc} {exc.stderr or ''}",
                file=sys.stderr,
            )
            return False
        line = _git(
            empty,
            "rev-list",
            "--first-parent",
            "refs/axiom/checked-main",
            environment=environment,
        )
    return commit in line.split()


PUBLISHED_READ_SECONDS = 60
_FETCH_PUBLISHED_MAIN = (
    "fetch",
    "--quiet",
    "--no-tags",
    "--no-write-fetch-head",
    "--no-auto-maintenance",
    "--filter=tree:0",
)


# The merge queue names the pull request's author as the merge's author, and
# GitHub as the committer: each once, in this order.
_BUMP_MERGE_IDENTITIES = [
    b"author axiom-encoder-version-bump[bot] "
    b"<353372766+axiom-encoder-version-bump[bot]@users.noreply.github.com>",
    b"committer GitHub <noreply@github.com>",
]
# The key that signs GitHub's own commits (https://github.com/web-flow.gpg), as
# its RSA modulus; the exponent is 65537. Fingerprint
# 968479A1AFF927E37D1A566BB5690EEEBB952194. After a key change no merge verifies
# and the rule is the old one, until a reviewed change pins the new key. Keep
# this one then: the landings that it signed stay on main.
_GITHUB_KEY_MODULUS = int(
    "b237ee2f88540ce904282abd00d96d2b19d3286d3270399b28d903e97b06f206cb8bdeb356e4e987"
    "ad6c170213ca36a508c8ecddabc3284b1a134eea8b92ca1a862c442ff5f69f284e07147d1a4633fe"
    "823d4779d870b45a150a1226855f3adeb5a2990b5336d601e8696e04fc10a967f09b0436ad3ed270"
    "e55908b487643da069aa960573b24c26559f0b7b2bf8320ee137ab30c99ee6a197e49290f9f94ed9"
    "d9756eac2ce44927e0e336f694c44b268b3678201cef8f440ac5f4b7b3817ed17e62a8232178b15e"
    "c9b646b52abd4e3b3a43ad65e021bc061e9db0b7a6bf4585ae4dc6805411afb5d4c2bd5ba39c461c"
    "2fc55094acc511e854d26720bffd5a574d3b6b4653aaa54e7018c6cfdf3a67f607aa3970a5f2b17b"
    "fb58003c6fe8f901504c1b1512bbb08b8256a20890b90c8ec0022515effb76f6b15991a9bffc96db"
    "e2f782e2fbc5a1ca1551ac6b28658ad410e576be3f589280a4970f245e09b5a8b5fa807a6a4fc922"
    "36e4b1e1dd271723a3607474ab481685a23c007e0c5b3d3110e9a748b0a1c24287eb9cbacd6b750e"
    "7860c688e38ad1a615de38840c6028b9ab6435fdaaf39128b23d5ff65682a801f760b243edd7129d"
    "ed620a12b9a914c1c8cbc8c9e483d0d6cd9d5305386a57c92c96b4a6f695da6ef00581409b09b3d1"
    "66601716006040da9a7e2316829faac120722c51515137c39564ab04b01916cb",
    16,
)
_SHA256_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def _is_the_apps_landing(
    repo: Path, commit: str, environment: dict[str, str] | None = None
) -> bool:
    """Whether GitHub made this merge for the bump App's pull request.

    The author is plain text, which a local commit can carry too. GitHub's
    signature covers it, with the parents and the tree, and only GitHub can make
    one. GitHub also signs a person's commits, for example in a Codespace, but
    then the author is that person. So both must hold, and a commit with two
    author lines never counts. The committer is GitHub on every landing.
    """
    raw = _object_bytes(repo, "commit", commit, environment)
    identities = [
        line.rsplit(b" ", 2)[0]
        for line in raw.split(b"\n\n", 1)[0].split(b"\n")
        if line.startswith((b"author ", b"committer "))
    ]
    return identities == _BUMP_MERGE_IDENTITIES and _signed_by_github(raw)


def _signed_by_github(commit: bytes) -> bool:
    """Whether GitHub's pinned key signed this raw commit object.

    Reads only the form that GitHub writes: one ``gpgsig`` header with one
    OpenPGP version 4 packet, RSA with SHA-256 over the commit without that
    header. The RSA result must equal the complete expected padding and digest.
    Anything else, readable or not, is not GitHub's signature.
    """
    header, separator, message = commit.partition(b"\n\n")
    kept: list[bytes] = []
    armor: list[bytes] = []
    signatures = 0
    target = kept
    for line in header.split(b"\n"):
        if not line.startswith(b" "):
            signed = line.startswith(b"gpgsig ")
            signatures += signed
            target = armor if signed else kept
        target.append(line)
    if signatures != 1 or b" " not in armor:
        return False
    encoded = []
    for line in armor[armor.index(b" ") + 1 :]:
        if line.startswith((b" =", b" -")):
            break
        encoded.append(line[1:])
    try:
        packet = base64.b64decode(b"".join(encoded), validate=True)
    except ValueError:
        return False
    body = packet[3:]
    if (
        len(body) < 6
        or packet[0] != 0xC2  # a signature packet with a two-byte length
        or not 192 <= packet[1] < 224
        or ((packet[1] - 192) << 8) + packet[2] + 192 != len(body)
        or body[:4] != b"\x04\x00\x01\x08"  # version 4, a document, RSA, SHA-256
    ):
        return False
    hashed_end = 6 + int.from_bytes(body[4:6], "big")
    unhashed = int.from_bytes(body[hashed_end : hashed_end + 2], "big")
    # Two bytes of the digest and the bit count precede the RSA value.
    value = int.from_bytes(body[hashed_end + 2 + unhashed + 4 :], "big")
    if value >= _GITHUB_KEY_MODULUS:
        return False
    digest = hashlib.sha256(
        b"\n".join(kept)
        + separator
        + message
        + body[:hashed_end]
        + b"\x04\xff"
        + hashed_end.to_bytes(4, "big")
    ).digest()
    suffix = b"\x00" + _SHA256_DIGEST_INFO + digest
    size = (_GITHUB_KEY_MODULUS.bit_length() + 7) // 8
    expected = b"\x00\x01" + b"\xff" * (size - 2 - len(suffix)) + suffix
    return pow(value, 65537, _GITHUB_KEY_MODULUS) == int.from_bytes(expected, "big")


def main_history_changes(
    repo: Path,
    ref: str,
    bump: str,
    version: str,
    *,
    environment: dict[str, str] | None = None,
) -> set[str]:
    """What else needs a bump, judged on ``ref``'s first-parent history.

    One version must name one encoder state on main as well (axiom-encode#2051
    review). Two cases need a bump beyond the latest-bump rule, both from
    hand-picked versions. The ``--apply`` guard and the provisioner apply the
    same two rules. ``bump`` is the commit that the rule counts from
    (``counted_from``).

    1. The head declares a version below the highest numeric declaration on
       main's first-parent line, for example a merge that kept a pull request's
       older hand bump. Its number may already name another state, so the
       version files need a bump.
    2. Main first reached this version at another commit than ``bump``, for
       example the bump workflow's commit when a merged branch carries its own
       hand bump to the same number. Encoder changes after that commit run
       under a number that already names the commit's state.

    A nonnumeric head is below every numeric declaration, so rule 1 asks for
    a bump when main's first-parent line contains a numeric declaration.
    """
    changed: set[str] = set()
    history = first_parent_versions(repo, ref, environment)
    highest = _highest([declared for _, declared in history])
    if highest is not None and _numeric(highest) > (_numeric(version) or ()):
        changed.update(VERSION_FILES)
    arrival = _first_parent_arrival(history, version)
    if arrival is not None and arrival != bump:
        changed.update(_changed_since(repo, arrival, ref, environment))
    return changed


def _changed_since(
    repo: Path, base: str, ref: str, environment: dict[str, str] | None = None
) -> list[str]:
    changed = _git(
        repo,
        "diff",
        "--name-only",
        "--no-renames",
        "--diff-filter=ACDMRT",
        "-z",
        base,
        ref,
        environment=environment,
    ).split("\0")
    return [path for path in changed if path and is_versioned_path(path)]


def hand_picked_version(
    repo: Path,
    base: str,
    ref: str,
    *,
    author: str,
    head_repository: str,
    repository: str,
) -> str | None:
    """Why a pull request may not change the encoder version, or None.

    Only the bump workflow's App picks versions once that workflow is on the
    base branch. A pull request from anyone else must leave the version lines
    of ``base`` as they are: a hand bump can land below or beside a number the
    workflow already used. The author decides, not the branch name, which
    anyone can choose; a fork's pull request never counts as the App's.

    Raises ``ValueError`` when ``base`` or ``ref`` does not name a commit, so a
    checkout that cannot read the base refuses instead of passing as a base
    without the bump workflow.
    """
    for commit in (base, ref):
        try:
            _git(
                repo,
                "rev-parse",
                "--verify",
                "--quiet",
                "--end-of-options",
                f"{commit}^{{commit}}",
            )
        except subprocess.CalledProcessError:
            raise ValueError(f"{commit} does not name a commit in {repo}") from None
    if show_file(repo, base, BUMP_WORKFLOW) is None:
        return None  # Before axiom-encode#2048 lands, pull requests still bump.
    if author == BUMP_APP_LOGIN and head_repository == repository:
        return None
    before, after = versions_at(repo, base), versions_at(repo, ref)
    if before == after:
        return None
    return (
        f"this pull request changes the encoder version ({before['pyproject']} "
        f"to {after['pyproject']}); versions are assigned after merge by "
        f"{BUMP_WORKFLOW} (axiom-encode#2048). Take the base branch's "
        "pyproject.toml, src/axiom_encode/__init__.py and uv.lock version lines."
    )


def next_version(version: str) -> str:
    """Increase the last numeric component: ``0.2.2298`` becomes ``0.2.2299``."""
    key = _numeric(version)
    if key is None:
        raise ValueError(f"cannot increase non-numeric encoder version {version!r}")
    return ".".join(str(part) for part in (*key[:-1], key[-1] + 1))


def _replace_once(path: Path, pattern: re.Pattern[str], version: str) -> None:
    text = path.read_text()
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"{path} declares no encoder version")
    start, end = match.span(1)
    path.write_text(text[:start] + version + text[end:])


def _changelog_line(subject: str, body: str) -> str | None:
    """A pull request merge reads as its title; a bump pull request is left out."""
    merge = _PR_MERGE.match(subject)
    if merge is None:
        return None if subject.startswith("Bump encoder version to ") else subject
    number, branch = merge.groups()
    if branch.startswith(_BUMP_BRANCH):
        return None
    title = next((line.strip() for line in body.splitlines() if line.strip()), "")
    return f"{title} (#{number})" if title else subject


def _changelog_entry(repo: Path, ref: str, bump_commit: str | None) -> str:
    """One bullet per change merged to ``ref`` since the previous bump."""
    span = f"{bump_commit}..{ref}" if bump_commit else ref
    records = _git(repo, "log", "--first-parent", "--format=%s%x00%b%x1e", span)
    lines = []
    for record in records.split("\x1e"):
        subject, _, body = record.strip("\n").partition("\0")
        line = _changelog_line(subject.strip(), body) if subject.strip() else None
        if line:
            lines.append(f"- {line}")
    return "\n".join(lines)


def bump(repo: Path, ref: str = "HEAD", *, files: Path | None = None) -> str:
    """Write the next version into the version files and a changelog header.

    Changes the working tree only; the caller commits it. Returns the version.
    ``files`` is the directory that holds the four files (default: ``repo``);
    ``bump_pull_request_refusal`` points it at a copy to regenerate a bump.
    """
    tree = repo if files is None else files
    current = versions_at(repo, ref)["pyproject"]
    if not current:
        raise ValueError(f"pyproject.toml declares no version at {ref}")
    # One more than the highest numeric version on main's first-parent line,
    # so a merge that lowered the version never makes us reissue a used number.
    highest = _highest([current, *(v for _, v in first_parent_versions(repo, ref))])
    version = next_version(highest or current)
    _replace_once(tree / "pyproject.toml", _PYPROJECT_VERSION, version)
    _replace_once(tree / "src/axiom_encode/__init__.py", _PACKAGE_VERSION, version)
    _replace_once(tree / "uv.lock", _LOCK_VERSION, version)
    entry = _changelog_entry(repo, ref, latest_version_commit(repo, ref))
    changelog = tree / CHANGELOG
    previous = changelog.read_text() if changelog.exists() else ""
    changelog.write_text(f"## {version}\n\n{entry}\n\n{previous}")
    return version


# The files a bump pull request changes: exactly what the bump workflow commits.
BUMP_FILES = (*VERSION_FILES, CHANGELOG)
_VERSION_PATTERNS = {
    "pyproject.toml": _PYPROJECT_VERSION,
    "src/axiom_encode/__init__.py": _PACKAGE_VERSION,
    "uv.lock": _LOCK_VERSION,
}
_REGULAR_FILE = "100644"


def _raw_diff(
    repo: Path, old: str, new: str, environment: dict[str, str] | None = None
) -> list[tuple[str, str, str, str, str, str]]:
    """``(old mode, new mode, old blob, new blob, status, path)`` per changed
    path: every path, no rename pairing, no hidden submodule."""
    # A path that is not UTF-8 is still a path: a strict decode would turn it
    # into an error, and an error can read as an unversioned commit.
    out = subprocess.run(
        [
            _git_binary(),
            "-C",
            str(repo),
            "diff",
            "--raw",
            "-z",
            "--no-abbrev",
            "--no-renames",
            "--ignore-submodules=none",
            "--no-relative",
            "--no-ext-diff",
            "--no-textconv",
            old,
            new,
        ],
        capture_output=True,
        check=True,
        env=environment if environment is not None else _git_environment(),
    ).stdout.decode("utf-8", "surrogateescape")
    fields = out.split("\0")
    entries = []
    for index in range(0, len(fields) - 1, 2):
        meta, path = fields[index], fields[index + 1]
        parts = meta.lstrip(":").split()
        if len(parts) != 5:
            raise ValueError(f"unreadable diff entry {meta!r}")
        entries.append((*parts, path))
    return entries


def _object_bytes(
    repo: Path, kind: str, oid: str, environment: dict[str, str] | None = None
) -> bytes:
    return subprocess.run(
        [_git_binary(), "-C", str(repo), "cat-file", kind, oid],
        capture_output=True,
        check=True,
        env=environment if environment is not None else _git_environment(),
    ).stdout


def _parents(
    repo: Path, commit: str, environment: dict[str, str] | None = None
) -> list[str]:
    return _git(
        repo, "rev-list", "--parents", "-n", "1", commit, environment=environment
    ).split()[1:]


def _bump_landing_refusal(
    repo: Path, merge: str, environment: dict[str, str] | None = None
) -> str | None:
    """Why the merge commit ``merge`` does not land exactly a version bump, or
    None when it does. Read from the commits, never from a name or a title:

    1. ``merge`` has two parents, the base and the bump commit. The bump commit
       has one parent, and that parent is on the base's first-parent line, so it
       was a main head.
    2. The bump commit changes exactly ``BUMP_FILES``, each a regular file
       before and after (mode 100644, status M).
    3. The merge changes its base by the same files, from the same blobs to the
       same blobs: the landed tree is the base plus the bump and nothing else.
    4. In each version file only the encoder version differs, so the bump
       carries no dependency, hash or source change.

    Conditions 1 to 4 of ``bump_pull_request_refusal``, which CI applies before
    the merge, with a stricter condition 1. That proof also regenerates the
    changelog text, which is no encoder state.
    """
    parents = _parents(repo, merge, environment)
    if len(parents) != 2:
        return f"{merge[:12]} is not a two-parent merge"
    base, head = parents
    head_parents = _parents(repo, head, environment)
    if len(head_parents) != 1:
        return "the merged head is not one commit on a single parent"
    (start,) = head_parents
    main_line = _git(
        repo, "rev-list", "--first-parent", base, environment=environment
    ).split()
    if start not in main_line:
        return "the merged head's parent is not on the base's first-parent line"
    bumped = sorted(_raw_diff(repo, start, head, environment), key=lambda e: e[5])
    if [entry[5] for entry in bumped] != sorted(BUMP_FILES):
        return f"the merged head does not change exactly {', '.join(BUMP_FILES)}"
    if any(
        entry[:2] + entry[4:5] != (_REGULAR_FILE, _REGULAR_FILE, "M")
        for entry in bumped
    ):
        return "the merged head changes a bump file's type or mode"
    if sorted(_raw_diff(repo, base, merge, environment), key=lambda e: e[5]) != bumped:
        return "the merge changes the base by more or less than the bump"
    blobs = {entry[5]: (entry[2], entry[3]) for entry in bumped}
    declared = _first(
        _PYPROJECT_VERSION,
        _object_bytes(repo, "blob", blobs["pyproject.toml"][1], environment).decode(
            "utf-8", "replace"
        ),
    )
    if not declared:
        return "pyproject.toml declares no version in the merged head"
    for path, pattern in _VERSION_PATTERNS.items():
        old, new = (
            _object_bytes(repo, "blob", oid, environment) for oid in blobs[path]
        )
        if _with_version(old, pattern, declared) != new:
            return f"{path} changes more than the encoder version"
    return None


def _with_version(
    content: bytes, pattern: re.Pattern[str], version: str
) -> bytes | None:
    """``content`` with its declared version replaced, or None without one."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return None
    match = pattern.search(text)
    if match is None:
        return None
    return (text[: match.start(1)] + version + text[match.end(1) :]).encode("utf-8")


def bump_pull_request_refusal(repo: Path, ref: str = "HEAD") -> str | None:
    """Why the pull request merge commit ``ref`` is not exactly a version bump,
    or None when it is.

    CI takes a short path for a bump pull request (no second full suite before
    the merge queue, which runs the full suite on the tree that lands) only when
    this returns None. Every condition is read from the commits, never from the
    author, branch or title:

    1. ``ref`` merges the pull request head (second parent) into its base (first
       parent), and the head is one commit on top of P, an ancestor of the base.
    2. P to head changes exactly ``BUMP_FILES``, each a regular file before and
       after (mode 100644, status M): no other path, no new, deleted, moved,
       executable or symlinked file, no submodule.
    3. The base to ``ref`` changes exactly the same files to the same blobs, so
       the tree under test is the base plus the bump and nothing else; for that,
       the base still has P's ``BUMP_FILES``.
    4. In each version file the head differs from P only in the version value
       itself; in ``uv.lock`` only the version of the ``axiom-encode`` package
       entry, so no dependency, hash or source changes.
    5. ``bump`` run on P's files and history writes the head's four files byte
       for byte.
    6. The version files agree at ``ref``, and the base has no encoder change
       that is newer than the bump. ``counted_from`` accepts such a merge once
       it is on main; here it means that the pull request is behind its base,
       and the full suite runs.
    """
    if _git(repo, "rev-parse", "--is-shallow-repository").strip() == "true":
        return f"{repo} is a shallow clone; the proof needs full history"
    try:
        merge = _git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
        ).strip()
    except subprocess.CalledProcessError:
        return f"{ref} does not name a commit"
    parents = _parents(repo, merge)
    if len(parents) != 2:
        return f"{ref} is not a two-parent pull request merge commit"
    base, head = parents
    head_parents = _parents(repo, head)
    if len(head_parents) != 1:
        return "the pull request head is not one commit on a single parent"
    (start,) = head_parents
    ancestor = subprocess.run(
        [_git_binary(), "-C", str(repo), "merge-base", "--is-ancestor", start, base],
        capture_output=True,
        env=_git_environment(),
    )
    if ancestor.returncode != 0:
        return "the pull request head's parent is not an ancestor of its base"

    expected = set(BUMP_FILES)
    head_diff = _raw_diff(repo, start, head)
    paths = [entry[5] for entry in head_diff]
    if sorted(paths) != sorted(expected):
        shown = ", ".join(sorted(set(paths) ^ expected)[:8])
        return f"the pull request does not change exactly {', '.join(BUMP_FILES)} ({shown})"
    blobs: dict[str, tuple[str, str]] = {}
    for old_mode, new_mode, old_blob, new_blob, status, path in head_diff:
        if (old_mode, new_mode, status) != (_REGULAR_FILE, _REGULAR_FILE, "M"):
            return (
                f"{path} is not a modified regular file "
                f"({old_mode} -> {new_mode}, status {status})"
            )
        blobs[path] = (old_blob, new_blob)
    if any(entry[5] in expected for entry in _raw_diff(repo, start, base)):
        return "the base changed a bump file after the pull request's parent"
    merge_diff = sorted(_raw_diff(repo, base, merge), key=lambda entry: entry[5])
    if merge_diff != sorted(
        (
            (_REGULAR_FILE, _REGULAR_FILE, old_blob, new_blob, "M", path)
            for path, (old_blob, new_blob) in blobs.items()
        ),
        key=lambda entry: entry[5],
    ):
        return "the merge commit changes the base by more than the bump's files"

    old = {path: _object_bytes(repo, "blob", pair[0]) for path, pair in blobs.items()}
    new = {path: _object_bytes(repo, "blob", pair[1]) for path, pair in blobs.items()}
    version = _first(
        _PYPROJECT_VERSION, new["pyproject.toml"].decode("utf-8", "replace")
    )
    if not version:
        return "pyproject.toml declares no version in the pull request"
    for path, pattern in _VERSION_PATTERNS.items():
        try:
            text = old[path].decode("utf-8")
        except UnicodeDecodeError:
            return f"{path} is not UTF-8 at the pull request's parent"
        match = pattern.search(text)
        if match is None:
            return f"{path} declares no encoder version at the pull request's parent"
        spliced = text[: match.start(1)] + version + text[match.end(1) :]
        if spliced.encode("utf-8") != new[path]:
            return f"{path} changes more than the encoder version"

    with tempfile.TemporaryDirectory(prefix="bump-proof-") as scratch:
        files = Path(scratch)
        for path, content in old.items():
            (files / path).parent.mkdir(parents=True, exist_ok=True)
            (files / path).write_bytes(content)
        try:
            regenerated = bump(repo, start, files=files)
        except ValueError as exc:
            return f"the bump tool refuses the pull request's parent: {exc}"
        if regenerated != version:
            return f"the bump tool assigns {regenerated}, the pull request {version}"
        for path in BUMP_FILES:
            if (files / path).read_bytes() != new[path]:
                return f"{path} is not byte for byte the bump tool's output"

    versions = versions_at(repo, merge)
    if set(versions.values()) != {version}:
        return f"the version files disagree at {ref}: {versions}"
    try:
        pending = sorted(
            {*unversioned_changes(repo, merge), *_changed_since(repo, head, merge)}
        )
    except ValueError as exc:
        return str(exc)
    if pending:
        return f"encoder changes at {ref} stay unversioned: {', '.join(pending[:8])}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser(
        "check", help="exit 1 when encoder files changed after the latest bump"
    )
    check.add_argument("--repo", type=Path, default=Path("."))
    check.add_argument("--ref", default="HEAD")
    check.add_argument(
        "--github-output",
        type=Path,
        help="write needs_bump=true|false here and exit 0 instead of failing",
    )
    signing = sub.add_parser(
        "signing-commit",
        help="print the encoder commit a signed run at --ref executes, or exit 1",
    )
    signing.add_argument("--repo", type=Path, default=Path("."))
    signing.add_argument("--ref", default="HEAD")
    signing.add_argument(
        "--head-only",
        action="store_true",
        help="refuse unless --ref itself is versioned",
    )
    proof = sub.add_parser(
        "bump-pull-request",
        help="report whether the pull request merge commit --ref is exactly a "
        "version bump (short=true) or not (short=false)",
    )
    proof.add_argument("--repo", type=Path, default=Path("."))
    proof.add_argument("--ref", default="HEAD")
    proof.add_argument(
        "--github-output",
        type=Path,
        required=True,
        help="write short=true|false here; every refusal or error writes false",
    )
    do_bump = sub.add_parser(
        "bump", help="write the next version and a changelog header"
    )
    do_bump.add_argument("--repo", type=Path, default=Path("."))
    do_bump.add_argument("--ref", default="HEAD")
    pull_request = sub.add_parser(
        "pull-request",
        help="exit 1 when a pull request not opened by the bump App changes "
        "the encoder version",
    )
    pull_request.add_argument("--repo", type=Path, default=Path("."))
    pull_request.add_argument("--base", required=True)
    pull_request.add_argument("--ref", default="HEAD")
    pull_request.add_argument("--author", required=True)
    pull_request.add_argument("--head-repository", required=True)
    pull_request.add_argument("--repository", required=True)
    args = parser.parse_args(argv)

    if args.command == "bump":
        print(bump(args.repo, args.ref))
        return 0
    if args.command == "bump-pull-request":
        # Only a completed proof may write true; a refusal, an exception or a
        # git failure writes false, and CI then runs the full suite.
        try:
            reason = bump_pull_request_refusal(args.repo, args.ref)
        except Exception as exc:  # any failure is "not proven", never a pass
            reason = f"the proof failed ({type(exc).__name__}: {exc})"
        with args.github_output.open("a") as output:
            output.write(f"short={'false' if reason else 'true'}\n")
        if reason:
            # The reason can quote path names from the pull request; repr()
            # keeps a newline in one from starting a workflow command line.
            print(
                f"encoder version provenance: not a bump pull request: {reason!r}; "
                "the full suite runs",
                file=sys.stderr,
            )
        else:
            print("encoder version provenance: exactly the bump tool's output")
        return 0
    if args.command == "signing-commit":
        try:
            print(signing_commit(args.repo, args.ref, head_only=args.head_only))
        except ValueError as exc:
            print(f"encoder version provenance: {exc}", file=sys.stderr)
            return 1
        except subprocess.CalledProcessError as exc:
            # A git read that failed is a refusal, never "unversioned".
            print(
                f"encoder version provenance: git failed ({exc.stderr.strip()}); "
                "no commit can sign",
                file=sys.stderr,
            )
            return 1
        return 0
    if args.command == "pull-request":
        try:
            reason = hand_picked_version(
                args.repo,
                args.base,
                args.ref,
                author=args.author,
                head_repository=args.head_repository,
                repository=args.repository,
            )
        except ValueError as exc:
            reason = str(exc)
        if reason:
            print(f"encoder version provenance: {reason}", file=sys.stderr)
            return 1
        return 0
    try:
        changes = unversioned_changes(args.repo, args.ref)
    except ValueError as exc:
        print(f"encoder version provenance: {exc}", file=sys.stderr)
        return 1
    if args.github_output is not None:
        with args.github_output.open("a") as output:
            output.write(f"needs_bump={'true' if changes else 'false'}\n")
        return 0
    if changes:
        shown = ", ".join(changes[:8])
        more = f", and {len(changes) - 8} more" if len(changes) > 8 else ""
        print(
            f"encoder-affecting files changed at {args.ref} after the latest "
            f"encoder version bump: {shown}{more}. The post-merge version bump "
            "has not landed yet; re-dispatch once it has.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
