"""The modules on RuleSpec main as attempts, so that every party skips them.

Reads one commit of a ``rulespec-<country>`` git repository with git only (no
working tree, no network, no GitHub API) and writes one line per landed
corpus citation in the format of a local runner ``results.jsonl``:

    {"citation": "...", "outcome": "already_cited_on_main",
     "ended_utc": "<landing time>", "rulespec_commit": "<sha>", "modules": [...]}

``ended_utc`` is the time of the newest commit on the first-parent line of
the ref that changed one of the citation's modules (one ``git log`` pass),
so a new landing changes only the lines of its own citations.

``queue attempts publish --results rulespec-main=landed.jsonl`` publishes the
file. ``already_cited_on_main`` maps to the attempt outcome ``blocked``, and a
line has no ``encoder_version``, so the entry blocks **every** encoder version
(an attempt with no version does), and the tree rule of the attempt list
blocks the units above and below the citation too. No schema changes. The
``unblock`` text of such a unit still says "attempted on machine 1"; a source
kind of its own would fix the wording later, but older kits would refuse it.

``--empty-output FILE`` writes the citations that only modules with zero
rules name (``build.has_rules``) to a second file, for ``--results
rulespec-main-empty=FILE``. Their attempts block their own unit only, never
the units above or below it (``model.ATTEMPT_UNIT_ONLY_SOURCES``): such a
module encodes nothing, so the text around it is not encoded. A zero-rule
module counts only at the target path of each citation it names
(``build.at_own_target``); one at another path keeps the tree rule. Without
the option every citation goes to ``--output`` and blocks the tree, as
before.

The citations of a module are ``module.source_verification.corpus_citation_path``
and every entry of ``module.source_verification.corpus_citation_paths``. A
``corpus_citation_path`` inside a rule (``source:`` of one formula) names text
that the module uses, not the unit it encodes, and is not read.

Fail closed: a module file that is not valid YAML, a module (by its format
line) that is not a regular file (mode 100644), a citation that is not a valid queue citation,
and a module with no module-level citation (unless ``--allow-uncited`` names
it) refuse the whole run, so a publish never loses the landed units of one
bad file without notice.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.build import at_own_target, has_rules
from axiom_encode.encode_queue.model import QueueError

LANDED_OUTCOME = "already_cited_on_main"
# The label to publish the file with (``--results rulespec-main=FILE``).
DEFAULT_LABEL = "rulespec-main"
# The label of the ``--empty-output`` file: a unit-only source.
EMPTY_LABEL = model.ATTEMPT_UNIT_ONLY_SOURCES[0]
# ``format: rulespec/v1``, quoted (``"rulespec/v1"``, ``'rulespec/v1'``), or
# block style with the value on the next line (``format:`` or ``format: >-``,
# then an indented ``rulespec/v1``).
_RULESPEC_FORMAT = re.compile(
    rb"^format:[ \t]*(?:[|>][-+]?[ \t]*)?(?:\r?\n[ \t]+)?[\"']?rulespec/", re.M
)
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_KEEP_GIT_ENV = ("GIT_SSH", "GIT_SSH_COMMAND", "GIT_SSL_CAINFO", "GIT_SSL_CAPATH")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _git(
    repo: Path, *argv: str, data: bytes | None = None, config: tuple[str, ...] = ()
) -> bytes:
    """Run one read-only git command in ``repo``.

    No ``GIT_*`` variable of the caller reaches git (``GIT_DIR`` could point
    the read at another repository), and no transport is allowed.
    """

    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") or k in _KEEP_GIT_ENV
    }
    environment["GIT_TERMINAL_PROMPT"] = "0"
    settings = [x for c in ("protocol.allow=never", *config) for x in ("-c", c)]
    command = ["git", *settings, "-C", str(repo), *argv]
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            command, input=data, capture_output=True, check=False, env=environment
        )
    except FileNotFoundError as error:
        raise QueueError("the landed import needs git") from error
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip()[:300]
        raise QueueError(f"git {argv[0]} failed: {message}")
    return result.stdout


def _commit_time(raw: bytes) -> str:
    """The committer time of a raw commit object, as a queue time (UTC)."""

    for line in raw.split(b"\n"):
        if not line:
            break  # the end of the header
        if line.startswith(b"committer "):
            seconds = int(line.rsplit(b" ", 2)[1])
            return model.format_time(datetime.fromtimestamp(seconds, UTC))
    raise QueueError("the commit has no committer line")


def _is_module_path(path: str) -> bool:
    """A RuleSpec module file: ``*.yaml``, not a companion test, not under a
    dot folder."""

    pure = PurePosixPath(path)
    return (
        pure.suffix == ".yaml"
        and not pure.name.endswith(".test.yaml")
        and not any(part.startswith(".") for part in pure.parts)
    )


def _citations(document: Any) -> tuple[list[str], str]:
    """The corpus citations a module names, and ``singular``, ``plural``,
    ``both`` or ``none``."""

    module = document.get("module") if isinstance(document, dict) else None
    verification = (
        module.get("source_verification") if isinstance(module, dict) else None
    )
    if not isinstance(verification, dict):
        return [], "none"
    found: list[str] = []
    one = verification.get("corpus_citation_path")
    many = verification.get("corpus_citation_paths")
    if one is not None:
        found.append(one)
    if many is not None:
        if not isinstance(many, list):
            raise QueueError("corpus_citation_paths is not a list")
        found += many
    kind = {
        (True, False): "singular",
        (False, True): "plural",
        (True, True): "both",
        (False, False): "none",
    }[(one is not None, many is not None)]
    return found, kind


def _named_anywhere(value: Any) -> set[str]:
    """Every ``corpus_citation_path`` value and ``corpus_citation_paths`` entry
    anywhere in a loaded module (also the source of a rule)."""

    found: set[str] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, inner in item.items():
                if key == "corpus_citation_path" and isinstance(inner, str):
                    found.add(inner)
                elif key == "corpus_citation_paths" and isinstance(inner, list):
                    found.update(x for x in inner if isinstance(x, str))
                else:
                    stack.append(inner)
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _last_changes(repo: Path, commit: str) -> dict[str, str]:
    """Path -> the time of the newest commit on the first-parent line of
    ``commit`` that changed it (the time it landed on main, for a merge),
    in one ``git log`` pass. A path that the log does not reach (a shallow
    clone) is left out; the caller uses the commit time for it."""

    # A signature check (log.showSignature in the user's config) would print
    # its lines into the output: switched off both ways.
    raw = _git(
        repo, "log", "--no-show-signature", "--first-parent", "-m",
        "--no-renames", "--name-only", "-z", "--format=%x01%ct", commit,
        config=("log.showSignature=false",),
    )  # fmt: skip
    times: dict[str, str] = {}
    current = None
    for token in raw.split(b"\0"):
        if token.startswith(b"\x01"):
            seconds = int(token[1:].decode())
            current = model.format_time(datetime.fromtimestamp(seconds, UTC))
            continue
        path = token.lstrip(b"\n").decode("utf-8", "replace")
        if path and current is not None:
            times.setdefault(path, current)
    return times


def landed(
    repo: Path, ref: str, *, allow_uncited: tuple[str, ...] = ()
) -> dict[str, Any]:
    """The landed citations of ``ref`` in the git repository ``repo``.

    Returns the commit, its time, per citation the module paths that name
    it and the time the newest of them last changed on the first-parent
    line, and counts. Raises :class:`QueueError` on a bad file or citation,
    a module (by its format line) that is not a regular file (mode 100644),
    and a module with no module-level citation unless ``allow_uncited``
    names its path.
    """

    if not ref or ref.startswith("-"):
        raise QueueError(f"invalid ref {ref!r:.80}")
    try:
        commit = (
            _git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
            .decode()
            .strip()
        )
    except QueueError as error:
        raise QueueError(f"ref {ref} does not name a commit: {error}") from None
    if not _COMMIT_RE.fullmatch(commit):
        raise QueueError(f"{ref} does not name a commit")
    committed_at = _commit_time(_git(repo, "cat-file", "commit", commit))
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit)
    blobs: list[tuple[str, str]] = []
    for item in listing.split(b"\0"):
        if not item:
            continue
        meta, _, raw_path = item.partition(b"\t")
        mode, kind, sha = meta.decode().split()
        path = raw_path.decode("utf-8", "replace")
        if kind == "blob" and _is_module_path(path):
            blobs.append((path, sha, mode))
    contents = _git(
        repo,
        "cat-file",
        "--batch",
        data="".join(f"{s}\n" for _, s, _ in blobs).encode(),
    )
    counts: Counter[str] = Counter(yaml_files=len(blobs))
    by_citation: dict[str, list[str]] = {}
    with_rules: set[str] = set()
    uncited: list[str] = []
    position = 0
    for path, sha, mode in blobs:
        end = contents.index(b"\n", position)
        header = contents[position:end].decode().split()
        if len(header) != 3 or header[0] != sha:
            raise QueueError(f"git cat-file answered out of order at {path}")
        size = int(header[2])
        body = contents[end + 1 : end + 1 + size]
        position = end + 1 + size + 1
        if not _RULESPEC_FORMAT.search(body):
            continue
        if mode != "100644":
            # A module by its format line, but an executable (or a link whose
            # target text reads as one): never read around it (fail closed).
            raise QueueError(f"{path} has mode {mode}, not a regular file")
        counts["modules"] += 1
        try:
            document = yaml.load(body, Loader=_LOADER)  # noqa: S506 - safe loader
        except yaml.YAMLError as error:
            raise QueueError(f"{path} is not valid YAML: {error}") from None
        try:
            found, how = _citations(document)
        except QueueError as error:
            raise QueueError(f"{path}: {error}") from None
        counts[f"modules_{how}"] += 1
        ruled = has_rules(document)
        if not ruled:
            counts["modules_zero_rules"] += 1
            if not at_own_target(path, found):
                # A zero-rule module at another path than the target of its
                # citation keeps the tree rule (fail closed): its file
                # blocks the unit at its own path in the build and the kit.
                counts["modules_zero_rules_off_target"] += 1
                ruled = True
        if ruled:
            # A path that a module with rules names, also in the source of
            # one rule, is not empty (as in the build).
            with_rules.update(_named_anywhere(document))
        if not found:
            uncited.append(path)
        for citation in found:
            try:
                model.check_citation(citation)
            except QueueError:
                raise QueueError(
                    f"{path} names an invalid corpus citation {citation!r:.80}"
                ) from None
            by_citation.setdefault(citation, []).append(path)
    allowed = set(allow_uncited)
    refused = sorted(set(uncited) - allowed)
    if refused:
        listed = ", ".join(refused[:20])
        if len(refused) > 20:
            listed += f", and {len(refused) - 20} more"
        raise QueueError(
            f"{len(refused)} module(s) name no module-level corpus citation, so "
            f"their units would stay free: {listed}. Accept a module by name "
            "with --allow-uncited PATH"
        )
    unused = sorted(allowed - set(uncited))
    if unused:
        raise QueueError(
            f"--allow-uncited names no uncited module: {', '.join(unused)}"
        )
    changes = _last_changes(repo, commit)
    times = {
        c: max(changes.get(p, committed_at) for p in by_citation[c])
        for c in by_citation
    }
    counts["modules_time_from_commit"] = sum(
        1 for paths in by_citation.values() for p in paths if p not in changes
    )
    per_jurisdiction = Counter(c.split("/", 1)[0] for c in by_citation)
    # A landed citation that no module with rules names.
    empty = sorted(c for c in by_citation if c not in with_rules)
    return {
        "rulespec_commit": commit,
        "committed_at": committed_at,
        "accepted_uncited": sorted(uncited),
        "times": {c: times[c] for c in sorted(times)},
        "citations": {c: sorted(by_citation[c]) for c in sorted(by_citation)},
        "empty": empty,
        "counts": {
            **{key: counts[key] for key in sorted(counts)},
            "citations": len(by_citation),
            "citations_zero_rules": len(empty),
            "citations_named_by_two_or_more_modules": sum(
                1 for paths in by_citation.values() if len(paths) > 1
            ),
        },
        "citations_per_jurisdiction": dict(per_jurisdiction.most_common()),
    }


def results_lines(result: dict[str, Any], *, empty: bool | None = None) -> list[str]:
    """One runner-format line per landed citation, sorted. ``empty``: only
    the citations that only zero-rule modules name (``True``), only the
    others (``False``), or all (``None``)."""

    zero = set(result.get("empty", []))

    return [
        json.dumps(
            {
                "citation": citation,
                "outcome": LANDED_OUTCOME,
                "ended_utc": result["times"][citation],
                "rulespec_commit": result["rulespec_commit"],
                "modules": paths,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        for citation, paths in result["citations"].items()
        if empty is None or (citation in zero) == empty
    ]


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    temporary.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="landed_attempts.py",
        description="Write the corpus citations of the modules on one RuleSpec "
        "commit as a runner results file for `queue attempts publish "
        f"--results {DEFAULT_LABEL}=FILE`. Reads with git only.",
    )
    parser.add_argument(
        "--rulespec",
        required=True,
        type=Path,
        help="A git repository (a clone or a bare repository) of rulespec-<country>.",
    )
    parser.add_argument(
        "--ref",
        default="origin/main",
        help="The commit to read (default origin/main). Fetch it first.",
    )
    parser.add_argument(
        "--allow-uncited",
        action="append",
        default=[],
        metavar="PATH",
        help="Accept this module (a path in the repository) although it names "
        "no module-level corpus citation. Repeat for each. Without it such a "
        "module refuses the run.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write the results file here.")
    action.add_argument(
        "--dry-run", action="store_true", help="Print the counts; write nothing."
    )
    parser.add_argument(
        "--empty-output",
        type=Path,
        help="With --output: write the citations that only modules with zero "
        "rules name here, not to --output, for `--results "
        f"{EMPTY_LABEL}=FILE`. Their attempts block their own unit only, "
        "never the units above or below it. Without it every citation goes "
        "to --output and blocks the tree.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.empty_output is not None and args.output is None:
        parser.error("--empty-output needs --output")
    if args.empty_output is not None and (
        args.empty_output.resolve() == args.output.resolve()
    ):
        parser.error("--empty-output and --output name the same file")
    try:
        result = landed(
            args.rulespec, args.ref, allow_uncited=tuple(args.allow_uncited)
        )
    except QueueError as error:
        print(f"landed: refused: {error}", file=sys.stderr)
        return 1
    summary = {
        "rulespec_commit": result["rulespec_commit"],
        "committed_at": result["committed_at"],
        "counts": result["counts"],
        "citations_per_jurisdiction": result["citations_per_jurisdiction"],
        "accepted_uncited": result["accepted_uncited"],
    }
    if args.dry_run:
        print(json.dumps({**summary, "written": None}, indent=1, sort_keys=True))
        return 0
    if args.empty_output is None:
        _write(args.output, results_lines(result))
        written: Any = str(args.output)
    else:
        _write(args.empty_output, results_lines(result, empty=True))
        _write(args.output, results_lines(result, empty=False))
        written = {DEFAULT_LABEL: str(args.output), EMPTY_LABEL: str(args.empty_output)}
    print(json.dumps({**summary, "written": written}, indent=1, sort_keys=True))
    return 0
