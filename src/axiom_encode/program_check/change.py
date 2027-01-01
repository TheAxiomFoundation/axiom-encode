"""Main and what a change makes of it, read as Git objects.

Nothing here opens a file of the change in a working tree, follows a symlink or
runs anything that the change brings.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

MAIN = "refs/remotes/origin/main"
REGULAR = "100644"
#: The shared validator looks back this far when a change restores main.
EARLIER_COMMITS = 20


class CheckError(ValueError):
    """The change can't be compared, so it is refused."""


def git(
    root: Path,
    *args: str,
    data: bytes | None = None,
    ok: tuple[int, ...] = (0,),
    env: Mapping[str, str] | None = None,
) -> bytes:
    ran = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(root), *args],
        input=data,
        capture_output=True,
        check=False,
        env={**os.environ, **(env or {})},
    )
    if ran.returncode not in ok:
        said = ran.stderr.decode(errors="replace").strip()
        raise CheckError(f"git {args[0]}: {said or 'failed'}")
    return ran.stdout


class Entry(NamedTuple):
    mode: str
    oid: str


class Commit:
    """The files of one commit: path -> mode and object id."""

    def __init__(self, root: Path, name: str) -> None:
        self.root, self.name = root, name
        self._blobs: dict[str, bytes] = {}

    @cached_property
    def entries(self) -> dict[str, Entry]:
        return self._listed()

    def _listed(self, *paths: str) -> dict[str, Entry]:
        listing = git(
            self.root, "ls-tree", "-r", "-z", "--full-tree", self.name, "--", *paths
        )
        found = {}
        for line in filter(None, listing.split(b"\0")):
            head, path = line.split(b"\t", 1)
            mode, _, oid = head.decode().split()
            found[path.decode(errors="surrogateescape")] = Entry(mode, oid)
        return found

    def only(self, paths: tuple[str, ...]) -> dict[str, Entry]:
        """These files alone, without listing the whole commit."""
        return self._listed(*paths)

    def fetch(self, paths: Iterable[str]) -> None:
        """Read many files with one call."""
        entries = [self.entries[path] for path in paths if path in self.entries]
        oids = [
            e.oid for e in entries if e.mode != "160000" and e.oid not in self._blobs
        ]
        oids = list(dict.fromkeys(oids))
        if not oids:
            return
        batch = git(self.root, "cat-file", "--batch", data="\n".join(oids).encode())
        at = 0
        for oid in oids:
            end = batch.index(b"\n", at)
            size = int(batch[at:end].split()[2])
            self._blobs[oid] = batch[end + 1 : end + 1 + size]
            at = end + size + 2

    def read(self, path: str) -> bytes | None:
        """The bytes of an ordinary file; None for anything else."""
        entry = self.entries.get(path)
        if entry is None or entry.mode not in (REGULAR, "100755"):
            return None
        self.fetch([path])
        return self._blobs[entry.oid]

    def mentioning(self, texts: Iterable[str], folder: str = ".") -> list[str]:
        """The files under ``folder`` that hold one of these texts."""
        wanted = [word for text in texts for word in ("-e", text)]
        args = ("grep", "-z", "-l", "-F", *wanted, self.name, "--", folder)
        found = git(self.root, *args, ok=(0, 1)).decode(errors="surrogateescape")
        return [line.split(":", 1)[1] for line in found.split("\0") if line]


class Change:
    """One step from ``before`` to ``after``. ``main`` is where scripts come from.

    ``notes`` is what the check has to say without refusing the change.
    """

    def __init__(self, before: Commit, after: Commit, main: Commit) -> None:
        self.before, self.after, self.main = before, after, main
        self.root = main.root
        self.notes: list[str] = []

    @cached_property
    def changed(self) -> list[str]:
        """Paths whose mode or content differs. A rename is two of them."""
        old, new = self.before.entries, self.after.entries
        return sorted(
            path for path in old.keys() | new if old.get(path) != new.get(path)
        )

    def stood_on_main(self, *paths: str) -> bool:
        """Whether these files stood on main together, just as they are in the change."""
        entries = self.after.entries
        now = {path: entries[path] for path in paths if path in entries}
        log = ("log", "--first-parent", "--format=%H", self.before.name, "--", *paths)
        return any(
            Commit(self.root, commit).only(paths) == now
            for commit in git(self.root, *log).decode().split()
        )

    def undone(self, *paths: str) -> bool:
        """Whether these files are again what they were together before main's last
        change of one of them."""
        entries = self.after.entries
        now = {path: entries[path] for path in paths if path in entries}
        log = ("log", "--first-parent", "-n", "1", "--format=%P", self.before.name)
        parents = git(self.root, *log, "--", *paths).decode().split()
        return bool(parents) and Commit(self.root, parents[0]).only(paths) == now

    def last_with(self, path: str) -> Commit | None:
        """Main just before it lost this file; None if it never had it."""
        log = ("log", "--first-parent", "-n", "1", "--format=%H", self.before.name)
        gone = git(self.root, *log, "--", path).decode().strip()
        return Commit(self.root, f"{gone}^1") if gone else None

    @cached_property
    def restores_main(self) -> bool:
        """Whether the change puts back, file for file, one of main's last commits."""
        log = ("log", "--first-parent", "--format=%T", "-n")
        now = git(self.root, *log, "1", self.after.name, "--")
        last = git(self.root, *log, str(EARLIER_COMMITS + 1), self.before.name, "--")
        return now.strip() in last.split()

    def settled(self, paths: Iterable[str]) -> str:
        """A commit like ``before`` that has these files as ``after`` has them.

        Compared with it, the change lacks what is already allowed. The commit is
        written into the clone and belongs to no branch.
        """
        lines = []
        for path in paths:
            mode, oid = self.after.entries.get(path, Entry("0", "0" * 40))
            lines.append(f"{mode} {oid}\t{path}".encode(errors="surrogateescape"))
        with tempfile.TemporaryDirectory() as folder:
            index = {"GIT_INDEX_FILE": str(Path(folder, "index"))}
            git(self.root, "read-tree", self.before.name, env=index)
            update = ("update-index", "-z", "--index-info")
            git(
                self.root,
                *update,
                data=b"".join(line + b"\0" for line in lines),
                env=index,
            )
            tree = git(self.root, "write-tree", env=index).decode().strip()
        who = {
            f"GIT_{role}_{part}": "program-check"
            for role in ("AUTHOR", "COMMITTER")
            for part in ("NAME", "EMAIL")
        }
        commit = ("commit-tree", tree, "-p", self.before.name, "-m", "allowed already")
        return git(self.root, *commit, env=who).decode().strip()


def changes(root: Path, head: str, main_ref: str = MAIN) -> list[Change]:
    """The steps from main to ``head``: one for each pull request in it.

    GitHub merges a pull request into main, and a merge group one after the other,
    so each commit on ``head``'s own line, first parents only, is one step.

    Main is the newest commit on its own line that ``head`` contains. Git's merge
    base would not do: it can name a commit of a merged branch, whose files never
    stood on main.
    """
    if git(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise CheckError("the history isn't complete, so main can't be found")
    name = git(root, "rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
    line = git(root, "rev-list", "--first-parent", main_ref, "--").decode().split()
    behind = set(git(root, "rev-list", name, "--").decode().split())
    main = next((commit for commit in line if commit in behind), None)
    if main is None:
        raise CheckError(f"{name} contains no commit of main")
    steps = ("rev-list", "--first-parent", "--reverse", name, f"^{main}", "--")
    commits = [Commit(root, c) for c in (main, *git(root, *steps).decode().split())]
    return [
        Change(before, after, commits[0])
        for before, after in zip(commits, commits[1:], strict=False)
    ]
