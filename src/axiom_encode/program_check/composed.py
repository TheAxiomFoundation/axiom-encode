"""Programs of the composer: a request waits on main, and a script writes the program.

A request (slot map) names a program and its outputs. Until the program is built it
waits at ``.axiom/composer/waiting/<path>.request.yaml``, where ``programs assemble``
never looks. The change that brings the program moves the request to its place,
``.axiom/composer/<path>.slot-map.yaml``, byte for byte. Three things are compared:

* the request is the one that waited on main,
* it doesn't wait any more, and
* the program is what ``programs assemble`` writes from it.

Whatever a program rests on is on main first: rules, facts, lists of people and yearly
series. So the script reads main's files, and the change may hold nothing else
(``beside``). The commits of the composer and the engine are main's too.
"""

from __future__ import annotations

import argparse
import re
import tempfile
import tomllib
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from axiom_encode import program_assemble
from axiom_encode.program_build import load_means
from axiom_encode.program_check.change import Change, CheckError, Commit, git

REQUESTS = f"{program_assemble.SLOT_MAPS_ROOT}/"
WAITING = f"{REQUESTS}waiting/"
#: Where main names the tools, and the key of each.
PINS = "/".join(program_assemble.WORKFLOW_TOOLCHAIN)
TOOLS = {
    "composer": "axiom_assembled_compose_ref",
    "engine": "axiom_artifact_rules_engine_ref",
}


def is_request(path: str) -> bool:
    return path.startswith(REQUESTS) and path.endswith(program_assemble.SLOT_MAP_SUFFIX)


def places(content: bytes) -> tuple[str, str]:
    """Where a request with this content stands, and where it waits.

    The composer's own reader decides what a request is, and it takes no key that it
    doesn't know, so no program passes as one. Its ``program_file`` says the place.
    ``CheckError`` has the reader's reason if it is no request.
    """
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder, "request.yaml")
        file.write_bytes(content)
        try:
            place = program_assemble.slot_map_of(
                program_assemble.load_slot_map(file).program_file
            )
        except (
            *(yaml.YAMLError, ValueError, RecursionError),
            *(LookupError, AttributeError, TypeError),
        ) as error:
            raise CheckError(str(error)) from error
    inside = place.removeprefix(REQUESTS)
    inside = inside.removesuffix(program_assemble.SLOT_MAP_SUFFIX)
    return place, f"{WAITING}{inside}.request.yaml"


def request_of(change: Change, program: str) -> str | None:
    """The request that stands for a program, after the change or before it."""
    if not (program.startswith("programs/") and program.endswith(".yaml")):
        return None
    place = program_assemble.slot_map_of(program)
    there = place in change.after.entries or place in change.before.entries
    return place if there else None


def has_a_program(change: Change) -> bool:
    """Whether the change has a program to write again: it, or its request, changed."""
    for path in change.changed:
        program = program_assemble._program_of(path) if is_request(path) else path
        if request_of(change, program) in change.after.entries:
            return True
    return False


def not_as_it_waited(change: Change, program: str, request: str) -> str | None:
    """Why the request can't stand there; nothing if the change leaves it alone."""
    content = change.after.read(request)
    if content is None:
        return f"its request {request} is gone, or no ordinary file"
    place, waits = places(content)
    if place != request:
        return f"{request} is the request of another program"
    if program not in change.after.entries:
        return f"there is no such program yet, so its request waits at {waits}"
    if content == change.before.read(request):
        return None
    if content != change.before.read(waits):
        return f"its request {request} doesn't wait on main, at {waits}"
    if waits in change.after.entries:
        return f"its request stands at {request} now, so {waits} goes"
    return None


def beside(change: Change, its_own: Collection[str]) -> list[str]:
    """What a change with a program of the composer may not hold: anything that isn't
    ``its_own``, but for a text (``.md``). The script hasn't seen it, or it judges."""
    return [
        path
        for path in change.changed
        if path not in its_own and not path.endswith(".md")
    ]


def pins(commit: Commit) -> dict[str, str]:
    """The commits of the tools that a commit of the rules repository names."""
    try:
        text = (commit.read(PINS) or b"").decode()
        table = tomllib.loads(text)["workflow_toolchain"]
        found = {name: table[key] for name, key in TOOLS.items()}
    except (LookupError, TypeError, ValueError) as error:
        raise CheckError(f"{PINS} on main can't be read: {error!r}") from error
    for name, pinned in found.items():
        if not re.fullmatch(r"[0-9a-f]{40}", str(pinned)):
            raise CheckError(f"{PINS} on main has no whole commit as {TOOLS[name]}")
    return found


@dataclass(frozen=True)
class Writer:
    """What ``programs assemble`` needs to write a program again."""

    composer: Path
    engine: Path
    #: The name of the rules repository. The engine finds a checkout by its name.
    repository: str
    public_key: str | None = None

    def differences(
        self, change: Change, requests: Mapping[str, str]
    ) -> Iterator[tuple[str, str]]:
        """(program, why) for each program that isn't what the script writes.

        ``requests`` has the request of each program.
        """
        if pins(change.before) != pins(change.main):
            raise CheckError(
                "a change ahead of this one moves the composer or the engine, so no "
                "program can be written again before it's merged"
            )
        waiting = [places(change.after.read(r) or b"")[1] for r in requests.values()]
        commit = change.settled([*requests, *requests.values(), *waiting])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / self.repository
            hooks = ("-c", "core.hooksPath=/dev/null")
            tree = ("worktree", "add", "--quiet", "--detach", str(root), commit)
            git(change.root, *hooks, *tree)
            try:
                yield from self._asked(root, change.before.name, requests)
            finally:
                git(change.root, "worktree", "remove", "--force", str(root))

    def _asked(
        self, root: Path, before: str, requests: Mapping[str, str]
    ) -> Sequence[tuple[str, str]]:
        options = argparse.Namespace(composer=self.composer, engine=self.engine)
        try:
            verifier = program_assemble._apply_verifier(self.public_key or "")
            means = load_means(options)
            records = program_assemble._base_records(root, before)
        except (OSError, ValueError) as error:
            raise CheckError(f"no program can be written again: {error}") from error
        return [
            (program, why)
            for program, request in requests.items()
            for why in program_assemble.check_one(
                root, root / request, verifier, means, records, pinned=False
            )[0]
        ]
