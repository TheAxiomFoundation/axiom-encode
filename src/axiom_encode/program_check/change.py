"""Main and what a change makes of it, read as Git objects.

Nothing here opens a file of the change in a working tree, follows a symlink or
runs anything that the change brings.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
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
    root: Path, *args: str, data: bytes | None = None, ok: tuple[int, ...] = (0,)
) -> bytes:
    ran = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(root), *args],
        input=data,
        capture_output=True,
        check=False,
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
    """From ``main`` to ``head``.

    ``main`` is the newest commit on main's own line, first parents only, that
    ``head`` contains. Git's merge base would not do: it can name a commit of a
    merged branch, whose files never stood on main.
    """

    def __init__(self, root: Path, head: str, main_ref: str = MAIN) -> None:
        if git(root, "rev-parse", "--is-shallow-repository").strip() != b"false":
            raise CheckError("the history isn't complete, so main can't be found")
        name = git(root, "rev-parse", "--verify", f"{head}^{{commit}}").decode().strip()
        line = git(root, "rev-list", "--first-parent", main_ref, "--").decode().split()
        behind = set(git(root, "rev-list", name, "--").decode().split())
        self.line = line[
            next((i for i, c in enumerate(line) if c in behind), len(line)) :
        ]
        if not self.line:
            raise CheckError(f"{name} contains no commit of main")
        self.root = root
        self.main, self.head = Commit(root, self.line[0]), Commit(root, name)

    @cached_property
    def changed(self) -> list[str]:
        """Paths whose mode or content differs. A rename is two of them."""
        old, new = self.main.entries, self.head.entries
        return sorted(
            path for path in old.keys() | new if old.get(path) != new.get(path)
        )

    def stood_on_main(self, *paths: str) -> bool:
        """Whether these files stood on main together, just as they are in the change."""
        now = {
            path: self.head.entries[path] for path in paths if path in self.head.entries
        }
        touched = git(
            self.root,
            "log",
            "--first-parent",
            "--format=%H",
            self.main.name,
            "--",
            *paths,
        )
        return any(
            Commit(self.root, commit).only(paths) == now
            for commit in touched.decode().split()
        )

    @cached_property
    def restores_main(self) -> bool:
        """Whether the change puts back, file for file, one of main's last commits."""
        trees = [
            git(self.root, "rev-parse", f"{commit}^{{tree}}")
            for commit in [self.head.name, *self.line[: EARLIER_COMMITS + 1]]
        ]
        return trees[0] in trees[1:]
