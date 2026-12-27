"""Read contributor candidate branches into review-intake unit records.

``axiom-encode contributor publish`` (:mod:`axiom_encode.encode_queue.kit`)
pushes one branch ``contrib/<login>/<citation slug>`` to
``TheAxiomFoundation/rulespec-us`` per reviewed clean candidate: one commit on
the newest main that adds the module and its companion test, with the review
record in the pull request body. This module reads those branches for the
queue owner's local review intake. It never writes to a branch or to
``rulespec-us``: it fetches with git (no GitHub API call; the owner's API budget
is shared with signing), checks each branch and writes one unit record and the
two files per accepted branch into an output folder.

A branch is accepted only when all of these hold (fail closed):

- its commits beyond ``origin/main`` form one line of non-merge commits whose
  base (the merge base) is an ancestor of ``origin/main``;
- its change set against that base is exactly one module and its companion,
  both added (``reviewed_pr_admission._batch_scope_issue``, the admission
  scope rule of the promotion lane, called directly), both regular files
  (mode ``100644``), and neither path is on ``origin/main``. Unlike the lane,
  a change to the derived index is refused too: ``publish`` never makes one;
- the module has ``module.source_verification.corpus_citation_path`` and
  ``source_sha256`` and at least one rule
  (``program_checklist.units.module_has_rules``);
- exactly one review record names the module, and it admits these bytes
  (``candidate_review_record.unit_record_issues``: status ``passed``, the
  same citation, path and both SHA-256 values, an encoder version not newer
  than this checkout). The record is not signed: here it is a prefilter that
  binds the bytes, not review evidence. The owner's own reviewers still run,
  and no record is written to the output;
- the record's citation is the module's own ``corpus_citation_path``, its
  RuleSpec path is the module path, and the branch name is the one that
  ``publish`` gives that citation;
- the corpus ref of the unit is known (``--corpus REF=PATH``).

A branch whose unit (key ``<short>.<module sha256[:12]>``) is already in the
output folder, or in a ``--seen`` folder, is reported ``harvested`` and
nothing is written: a second run is idempotent. An error in one branch (git,
YAML, encoding) refuses that branch only; only a failed fetch, a wrong
origin, bad arguments or a failed write to the output stops the run.

The unit record has the field set of the intake's own harvest. Its ``base``
is the ``origin/main`` commit of this run, so the owner's review builds on
the current main; the branch's own base stays in ``intake.json``. The local
intake must be changed to read the output folder: see
docs/contributor-encode-queue.md, "What happens after publish".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from axiom_encode import __version__ as ENCODER_VERSION
from axiom_encode.candidate_review_record import (
    ReviewRecordError,
    canonical_json,
    extract_records,
    load_record_file_text,
    unit_record_issues,
)
from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.kit import (
    BUNDLE_SCHEMA,
    CLEAN,
    KitError,
    branch_name,
    check_origin,
)
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.program_checklist.units import module_has_rules
from axiom_encode.reviewed_pr_admission import INDEX_PATH, _batch_scope_issue

# Where the fetched contributor branches are kept in the owner's checkout: a
# private namespace, so no local branch and no remote-tracking branch of
# another tool is touched.
INTAKE_NAMESPACE = "refs/axiom-contrib-intake/"
BRANCH_PREFIX = "contrib/"
# The intake's unit record: exactly these fields, in this order.
UNIT_FIELDS = (
    "key",
    "short",
    "citation",
    "path",
    "companion",
    "generated",
    "run",
    "encoder",
    "corpus_ref",
    "corpus",
    "base",
    "primary_sha256",
    "companion_sha256",
    "source",
    "clean_at",
    "program",
    "jurisdiction",
    "harvested_at",
)
PROVENANCE_SCHEMA = "axiom-encode/contrib-branch-intake/v1"
# A program name found as a whole segment word of the citation; else "other".
PROGRAMS = (
    "snap",
    "ssi",
    "tanf",
    "medicaid",
    "medicare",
    "wic",
    "chip",
    "ccdf",
    "tax",
    "csfp",
    "liheap",
)
# ``git diff --name-status`` letters, in the words of the GitHub files list
# that ``_batch_scope_issue`` reads.
_STATUS = {
    "A": "added",
    "M": "modified",
    "D": "removed",
    "T": "changed",
    "C": "copied",
    "R": "renamed",
    "U": "unmerged",
}
_LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

ACCEPTED = "accepted"
HARVESTED = "harvested"
REFUSED = "refused"


class IntakeError(Exception):
    """The intake cannot run at all (git, arguments, inputs)."""


class Refused(Exception):
    """One branch is refused; the message is the reason."""


@dataclass(frozen=True)
class _Unit:
    """The duck type of a selector that ``_batch_scope_issue`` reads."""

    citation: str
    rulespec_path: str

    @property
    def companion(self) -> str:
        return self.rulespec_path.removesuffix(".yaml") + ".test.yaml"


@dataclass
class Outcome:
    branch: str
    status: str
    reason: str = ""
    key: str | None = None

    def line(self) -> str:
        if self.status == REFUSED:
            return f"refused {self.branch}: {self.reason}"
        if self.status == HARVESTED:
            return f"harvested {self.branch} {self.key}: {self.reason}"
        return f"accepted {self.branch} {self.key}"


@dataclass
class Inputs:
    """What the owner supplies besides the branches."""

    records: list[dict] = field(default_factory=list)
    pr_bodies: dict[str, list[str]] = field(default_factory=dict)
    corpora: dict[str, str] = field(default_factory=dict)
    default_corpus_ref: str | None = None
    bundle_refs: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    program: str | None = None
    seen: list[Path] = field(default_factory=list)


class Git:
    def __init__(self, repo: Path, git: str = "git") -> None:
        self.repo = repo
        self.git = git

    def raw(self, *argv: str, check: bool = True) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [self.git, "-C", str(self.repo), *argv], capture_output=True
        )
        if check and result.returncode != 0:
            message = result.stderr.decode("utf-8", "replace").strip()[:300]
            raise IntakeError(f"git {' '.join(argv[:3])}: {message}")
        return result

    def text(self, *argv: str) -> str:
        return self.raw(*argv).stdout.decode("utf-8", "replace").strip()

    def ok(self, *argv: str) -> bool:
        return self.raw(*argv, check=False).returncode == 0


# ----------------------------------------------------------------- inputs


def short_of(citation: str) -> str:
    return "u-" + re.sub(r"[^a-z0-9]+", "-", citation.lower()).strip("-")


def program_of(citation: str) -> str:
    words = set(re.split(r"[^a-z0-9]+", citation.lower()))
    return next((name for name in PROGRAMS if name in words), "other")


def load_pr_bodies(path: Path) -> dict[str, list[str]]:
    """Bodies by head branch from ``gh pr list --json headRefName,body,...``.

    Only an entry whose ``isCrossRepository`` is exactly false is used: a
    candidate branch is in ``rulespec-us`` itself. An entry from a fork, or
    one without the field, is skipped.
    """

    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise IntakeError(f"{path}: not a JSON list of pull requests: {error}")
    if not isinstance(data, list):
        raise IntakeError(f"{path}: not a JSON list of pull requests")
    bodies: dict[str, list[str]] = {}
    for entry in data:
        if not isinstance(entry, dict) or entry.get("isCrossRepository") is not False:
            continue
        name, body = entry.get("headRefName"), entry.get("body")
        if isinstance(name, str) and isinstance(body, str):
            bodies.setdefault(name, []).append(body)
    return bodies


def load_bundle_refs(paths: Sequence[Path]) -> dict[tuple[str, str], set[str]]:
    """``(person, citation) -> corpus refs`` of clean units in kit bundles."""

    refs: dict[tuple[str, str], set[str]] = {}
    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise IntakeError(f"{path}: not a results bundle: {error}")
        if not isinstance(data, dict) or data.get("schema") != BUNDLE_SCHEMA:
            raise IntakeError(f"{path}: not a {BUNDLE_SCHEMA} document")
        person, ref = data.get("person"), data.get("corpus_ref")
        if not isinstance(person, str) or not isinstance(ref, str) or not ref:
            raise IntakeError(f"{path}: the bundle lacks its person or corpus_ref")
        for unit in data.get("units") or []:
            if isinstance(unit, dict) and unit.get("result") == CLEAN:
                citation = unit.get("citation")
                if isinstance(citation, str):
                    refs.setdefault((person.lower(), citation), set()).add(ref)
    return refs


def load_record_files(paths: Sequence[Path]) -> list[dict]:
    records = []
    for path in paths:
        try:
            records.append(load_record_file_text(path.read_text()))
        except (OSError, ReviewRecordError) as error:
            raise IntakeError(f"{path}: not a review record: {error}")
    return records


def parse_corpora(values: Sequence[str]) -> dict[str, str]:
    corpora = {}
    for value in values:
        ref, sep, path = value.partition("=")
        if not sep or not ref or not path:
            raise IntakeError(f"--corpus {value!r}: give REF=PATH")
        corpora[ref] = str(Path(path).expanduser().resolve())
    return corpora


# --------------------------------------------------------------- branches


def fetch(git: Git, remote: str) -> None:
    """Fetch main and every ``contrib/*`` branch; prune gone branches.

    Only ``refs/remotes/<remote>/main`` and the private intake namespace
    change in the checkout.
    """

    check_origin(git.text("config", "--get", f"remote.{remote}.url"))
    git.text(
        "fetch",
        "--quiet",
        "--no-tags",
        "--prune",
        remote,
        f"+refs/heads/main:refs/remotes/{remote}/main",
        f"+refs/heads/{BRANCH_PREFIX}*:{INTAKE_NAMESPACE}{BRANCH_PREFIX}*",
    )


def list_branches(git: Git, logins: Sequence[str] = ()) -> list[tuple[str, str]]:
    """``(branch, head)`` of the fetched contributor branches, sorted."""

    wanted = {login.lower() for login in logins}
    listing = git.text(
        "for-each-ref",
        "--format=%(refname) %(objectname)",
        INTAKE_NAMESPACE + BRANCH_PREFIX,
    )
    found = []
    for line in listing.splitlines():
        ref, _, head = line.partition(" ")
        branch = ref.removeprefix(INTAKE_NAMESPACE)
        parts = branch.split("/")
        if wanted and (len(parts) < 2 or parts[1].lower() not in wanted):
            continue
        found.append((branch, head))
    return sorted(found)


def change_set(git: Git, base: str, head: str) -> list[dict[str, str]]:
    """The files of ``base..head`` as ``{"filename", "status"}`` items."""

    raw = git.raw(
        "-c",
        "core.quotePath=false",
        "diff",
        "--no-renames",
        "--name-status",
        "-z",
        base,
        head,
    ).stdout.decode("utf-8", "surrogateescape")
    fields = raw.split("\0")
    if fields and fields[-1] == "":
        fields.pop()
    files = []
    for letter, path in zip(fields[0::2], fields[1::2]):
        files.append({"filename": path, "status": _STATUS.get(letter[:1], letter)})
    return files


def _base(git: Git, main: str, head: str) -> str:
    """The base of a branch: the parent of its first commit beyond main."""

    commits = [
        line.split()
        for line in git.text("rev-list", "--parents", f"{main}..{head}").splitlines()
    ]
    if not commits:
        raise Refused("the branch has no commit beyond origin/main")
    if any(len(entry) != 2 for entry in commits):
        raise Refused(
            "the branch has a merge commit or a root commit beyond origin/main"
        )
    own = {entry[0] for entry in commits}
    roots = [entry[1] for entry in commits if entry[1] not in own]
    if len(roots) != 1:
        raise Refused("the commits beyond origin/main are not one line")
    base = roots[0]
    # Defensive: with one line of non-merge commits whose parent is outside
    # the range, that parent is reachable from main and is the merge base, so
    # this refusal cannot be reached today. It stays in case the checks above
    # change.
    merge_base = git.raw("merge-base", main, head, check=False)
    if (
        merge_base.returncode != 0
        or merge_base.stdout.decode().strip() != base
        or not git.ok("merge-base", "--is-ancestor", base, main)
    ):
        raise Refused(f"the branch base {base[:12]} is not an ancestor of origin/main")
    return base


def _module_fields(raw: bytes) -> tuple[str, str]:
    """The module's corpus citation path and source SHA-256, or refuse."""

    try:
        document = yaml.load(raw.decode("utf-8"), Loader=_LOADER)  # noqa: S506
    except (UnicodeDecodeError, yaml.YAMLError):
        raise Refused("the module is not readable YAML") from None
    block = document.get("module") if isinstance(document, dict) else None
    verification = block.get("source_verification") if isinstance(block, dict) else None
    verification = verification if isinstance(verification, dict) else {}
    citation = verification.get("corpus_citation_path")
    source_sha256 = verification.get("source_sha256")
    if not isinstance(citation, str) or not citation:
        raise Refused("the module lacks source_verification.corpus_citation_path")
    if not isinstance(source_sha256, str) or not _SHA256.fullmatch(source_sha256):
        raise Refused("the module lacks source_verification.source_sha256")
    return citation, source_sha256


def _record_for(
    branch: str, module_path: str, digests: tuple[str, str], inputs: Inputs
) -> dict:
    """The one review record that names the module, from bodies or files.

    Records of several branches can name one path (two contributors, one
    unit): then only the records of these exact bytes stay candidates.
    """

    pool: dict[str, dict] = {}
    for body in inputs.pr_bodies.get(branch, []):
        try:
            found = extract_records(body)
        except ReviewRecordError as error:
            raise Refused(f"the pull request body has no readable record: {error}")
        for record in found:
            pool.setdefault(canonical_json(record), record)
    for record in inputs.records:
        pool.setdefault(canonical_json(record), record)
    named = [
        record for record in pool.values() if record.get("rulespec_path") == module_path
    ]
    if not named:
        raise Refused(f"no review record names {module_path}")
    if len(named) > 1:
        named = [
            record
            for record in named
            if isinstance(record.get("reviewed"), dict)
            and (
                record["reviewed"].get("rulespec_sha256"),
                record["reviewed"].get("companion_sha256"),
            )
            == digests
        ] or named
    if len(named) > 1:
        raise Refused(f"{len(named)} different review records name {module_path}")
    return named[0]


def _corpus_ref(login: str, citation: str, inputs: Inputs) -> tuple[str, str]:
    refs = inputs.bundle_refs.get((login.lower(), citation))
    if refs and len(refs) > 1:
        raise Refused(f"the bundles give {len(refs)} corpus refs for {citation}")
    ref = next(iter(refs)) if refs else inputs.default_corpus_ref
    if not ref:
        raise Refused("no corpus ref: give --bundle or --corpus-ref")
    corpus = inputs.corpora.get(ref)
    if corpus is None:
        raise Refused(f"unknown corpus ref {ref}: give --corpus {ref}=PATH")
    return ref, corpus


def _utc(git: Git, head: str) -> str:
    seconds = int(git.text("log", "-1", "--format=%ct", head))
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


def _harvested(key: str, out: Path, inputs: Inputs) -> Path | None:
    for folder in (out, *inputs.seen):
        if (folder / key / "unit.json").is_file():
            return folder / key / "unit.json"
    return None


def inspect_branch(
    git: Git, branch: str, head: str, main: str, out: Path, inputs: Inputs
) -> tuple[Outcome, dict[str, Any] | None]:
    """Check one branch. Returns its outcome and, if accepted, what to write."""

    try:
        return _inspect(git, branch, head, main, out, inputs)
    except Refused as refusal:
        return Outcome(branch, REFUSED, str(refusal)), None
    except (
        IntakeError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
        yaml.YAMLError,
        QueueError,
    ) as error:
        # A git or parse error of one branch refuses that branch only.
        reason = str(error).splitlines()[0][:300] if str(error) else ""
        return (
            Outcome(
                branch,
                REFUSED,
                f"cannot read the branch: {type(error).__name__}: {reason}",
            ),
            None,
        )


def _inspect(
    git: Git, branch: str, head: str, main: str, out: Path, inputs: Inputs
) -> tuple[Outcome, dict[str, Any] | None]:
    parts = branch.split("/")
    if len(parts) != 3 or parts[0] != "contrib" or not _LOGIN.fullmatch(parts[1]):
        raise Refused("the branch name is not contrib/<login>/<unit>")
    login = parts[1]
    base = _base(git, main, head)

    files = change_set(git, base, head)
    if any(item["filename"] == INDEX_PATH for item in files):
        # Stricter than the promotion lane on purpose: publish never changes
        # the derived index.
        raise Refused(f"the branch changes {INDEX_PATH}; publish never does")
    primaries = sorted(
        item["filename"]
        for item in files
        if item["filename"].endswith(".yaml")
        and not item["filename"].endswith(".test.yaml")
    )
    if len(primaries) != 1:
        raise Refused(
            f"the branch changes {len(primaries)} modules, not one"
            + (f" ({', '.join(primaries[:4])})" if primaries else "")
        )
    module_path = primaries[0]
    unit = _Unit(citation=module_path, rulespec_path=module_path)
    issue = _batch_scope_issue((unit,), files)  # type: ignore[arg-type]
    if issue is not None:
        raise Refused(issue.replace("candidate PR", "the branch"))
    bad = [
        item["filename"]
        for item in files
        if item["status"] not in ("added", "modified")
    ]
    if bad:
        raise Refused(f"the branch does not add or modify {bad[0]}")
    for path in (module_path, unit.companion):
        entry = git.text("ls-tree", "-z", head, "--", path).rstrip("\0")
        mode, kind = (entry.split(None, 2) + ["", ""])[:2]
        if (mode, kind) != ("100644", "blob"):
            raise Refused(
                f"{path} is not a regular file (mode {mode or 'none'}, "
                f"{kind or 'no entry'})"
            )
    for path in (module_path, unit.companion):
        if git.ok("cat-file", "-e", f"{main}:{path}"):
            raise Refused(f"{path} is already on origin/main")

    module = git.raw("cat-file", "blob", f"{head}:{module_path}").stdout
    companion = git.raw("cat-file", "blob", f"{head}:{unit.companion}").stdout
    module_sha256 = hashlib.sha256(module).hexdigest()
    companion_sha256 = hashlib.sha256(companion).hexdigest()
    corpus_citation, source_sha256 = _module_fields(module)
    if not module_has_rules(module.decode("utf-8")):
        raise Refused("the module has zero rules")

    record = _record_for(branch, module_path, (module_sha256, companion_sha256), inputs)
    citation = record.get("citation")
    if citation != corpus_citation:
        raise Refused(
            f"the record names citation {citation}, but the module's "
            f"corpus_citation_path is {corpus_citation}"
        )
    try:
        expected_path = model.target_path(citation)
    except QueueError as error:
        raise Refused(str(error)) from None
    if expected_path != module_path:
        raise Refused(
            f"the module is at {module_path}, not at {expected_path}, the "
            f"RuleSpec path of {citation}"
        )
    if branch_name(login, citation) != branch:
        raise Refused(
            f"the branch is not {branch_name(login, citation)}, the branch of "
            f"{citation}"
        )
    issues = unit_record_issues(
        record,
        citation=citation,
        rulespec_path=module_path,
        rulespec_sha256=module_sha256,
        companion_sha256=companion_sha256,
        encoder_version=ENCODER_VERSION,
    )
    if issues:
        raise Refused(
            "the review record does not admit these bytes: " + "; ".join(issues)
        )

    short = short_of(citation)
    key = f"{short}.{module_sha256[:12]}"
    seen = _harvested(key, out, inputs)
    if seen is not None:
        earlier = _read_json(seen) or {}
        if (
            earlier.get("primary_sha256") != module_sha256
            or earlier.get("companion_sha256") != companion_sha256
        ):
            raise Refused(f"{seen} holds other bytes under key {key}")
        return Outcome(branch, HARVESTED, "the same bytes are harvested", key), None

    corpus_ref, corpus = _corpus_ref(login, citation, inputs)
    run_id = (record.get("run") or {}).get("id")
    run = (
        run_id.removeprefix("local:")
        if isinstance(run_id, str) and run_id.removeprefix("local:")
        else f"contrib-{login.lower()}-{head[:12]}"
    )
    stem = Path(module_path).name.removesuffix(".yaml")
    folder = (out / key).resolve()
    unit_record = {
        "key": key,
        "short": short,
        "citation": citation,
        "path": module_path,
        "companion": unit.companion,
        "generated": str(folder / stem),
        "run": run,
        "encoder": record["encoder"]["version"],
        "corpus_ref": corpus_ref,
        "corpus": corpus,
        "base": main,
        "primary_sha256": module_sha256,
        "companion_sha256": companion_sha256,
        "source": None,
        "clean_at": _utc(git, head),
        "program": inputs.program or program_of(citation),
        "jurisdiction": citation.split("/")[0],
        "harvested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    assert tuple(unit_record) == UNIT_FIELDS
    provenance = {
        "schema": PROVENANCE_SCHEMA,
        "branch": branch,
        "login": login,
        "head": head,
        "branch_base": base,
        "main": main,
        "source_sha256": source_sha256,
        "review_record_sha256": hashlib.sha256(
            canonical_json(record).encode("ascii")
        ).hexdigest(),
        # The contributor's unsigned record: a prefilter, not review evidence.
        "prefilter_review_status": record["status"],
    }
    payload = {
        "folder": folder,
        "stem": stem,
        "module": module,
        "companion": companion,
        "unit": unit_record,
        "provenance": provenance,
    }
    return Outcome(branch, ACCEPTED, key=key), payload


# ------------------------------------------------------------------ write


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_unit(payload: dict[str, Any]) -> None:
    """The two files and the provenance first, ``unit.json`` last.

    An importer that waits for ``unit.json`` never sees a unit whose files
    are not in place.
    """

    folder: Path = payload["folder"]
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / f"{payload['stem']}.yaml", payload["module"])
    _write_atomic(folder / f"{payload['stem']}.test.yaml", payload["companion"])
    for name, value in (
        ("intake.json", payload["provenance"]),
        ("unit.json", payload["unit"]),
    ):
        _write_atomic(
            folder / name, (json.dumps(value, indent=1) + "\n").encode("utf-8")
        )


# -------------------------------------------------------------------- run


def run_intake(
    git: Git,
    out: Path,
    inputs: Inputs,
    *,
    remote: str = "origin",
    logins: Sequence[str] = (),
    do_fetch: bool = True,
    emit: Callable[[Outcome], None] = lambda outcome: None,
) -> list[Outcome]:
    """Inspect every branch; ``emit`` each outcome as soon as it is known.

    A failed write to ``out`` stops the run (``IntakeError``): the folder is
    shared by every branch.
    """

    if do_fetch:
        fetch(git, remote)
    main = git.text("rev-parse", "--verify", f"refs/remotes/{remote}/main^{{commit}}")
    outcomes = []
    for branch, head in list_branches(git, logins):
        outcome, payload = inspect_branch(git, branch, head, main, out, inputs)
        if payload is not None:
            try:
                write_unit(payload)
            except OSError as error:
                raise IntakeError(
                    f"cannot write {payload['folder']} for {branch}: {error}"
                ) from None
        outcomes.append(outcome)
        emit(outcome)
    return outcomes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contrib_branch_intake",
        description="Read contributor candidate branches of rulespec-us into "
        "review-intake unit records. Git transport only; writes only --out.",
    )
    parser.add_argument(
        "--rulespec",
        required=True,
        type=Path,
        help="A rulespec-us checkout whose remote is the canonical repository.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Folder for <key>/unit.json and the two files of each unit.",
    )
    parser.add_argument("--remote", default="origin")
    parser.add_argument(
        "--login",
        action="append",
        default=[],
        help="Read only the branches of this login (repeatable).",
    )
    parser.add_argument(
        "--no-fetch", action="store_true", help="Use the branches of the last fetch."
    )
    parser.add_argument(
        "--pr-bodies",
        type=Path,
        help="Output of `gh pr list --repo TheAxiomFoundation/rulespec-us "
        "--state open --search head:contrib/ --json "
        "headRefName,isCrossRepository,body --limit 200`.",
    )
    parser.add_argument(
        "--review-record",
        action="append",
        default=[],
        type=Path,
        help="A review record JSON file (repeatable).",
    )
    parser.add_argument(
        "--bundle",
        action="append",
        default=[],
        type=Path,
        help="A contributor results bundle that gives corpus_ref (repeatable).",
    )
    parser.add_argument(
        "--corpus-ref", help="The corpus ref of a unit that no bundle names."
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="REF=PATH: the local corpus checkout of a corpus ref (repeatable); "
        "the same path as the intake's config entry for that ref.",
    )
    parser.add_argument(
        "--program",
        help="The program of every unit read in this run; give it per package "
        "(with --login). Without it, a program name in the citation, else other.",
    )
    parser.add_argument(
        "--seen",
        action="append",
        default=[],
        type=Path,
        help="Another folder of <key>/unit.json to treat as harvested (read only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0: every branch accepted or harvested. 1: a branch refused. 2: no run."""

    args = _parser().parse_args(argv)
    try:
        if not args.pr_bodies and not args.review_record:
            raise IntakeError("give --pr-bodies or --review-record: no record, no unit")
        inputs = Inputs(
            records=load_record_files(args.review_record),
            pr_bodies=load_pr_bodies(args.pr_bodies) if args.pr_bodies else {},
            corpora=parse_corpora(args.corpus),
            default_corpus_ref=args.corpus_ref,
            bundle_refs=load_bundle_refs(args.bundle),
            program=args.program,
            seen=list(args.seen),
        )
        try:
            args.out.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise IntakeError(f"cannot make {args.out}: {error}") from None
        outcomes = run_intake(
            Git(args.rulespec),
            args.out,
            inputs,
            remote=args.remote,
            logins=args.login,
            do_fetch=not args.no_fetch,
            emit=lambda outcome: print(outcome.line(), flush=True),
        )
    except (IntakeError, KitError) as error:
        print(f"contrib-intake: cannot run: {error}", file=sys.stderr)
        return 2
    counts = {
        status: sum(1 for outcome in outcomes if outcome.status == status)
        for status in (ACCEPTED, HARVESTED, REFUSED)
    }
    print(
        f"contrib-intake: {len(outcomes)} branches: {counts[ACCEPTED]} accepted, "
        f"{counts[HARVESTED]} already harvested, {counts[REFUSED]} refused"
    )
    return 1 if counts[REFUSED] else 0


if __name__ == "__main__":
    raise SystemExit(main())
