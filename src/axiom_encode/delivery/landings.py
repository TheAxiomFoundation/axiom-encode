"""Replay a RuleSpec repository's first-parent history into "unit done" events.

A unit (corpus citation path) is done while at least one module on ``main``
cites it and that module states something: one rule or more, or a recorded
deferred output. A module with neither (an empty module) does not count.

The time of an event is the committer time of the first-parent commit on
``main`` that made the change, which is the merge time for merged pull
requests. A module that is removed or rewritten so that it no longer cites a
unit takes the unit back: progress can fall, it never rises by a recount.
"""

from __future__ import annotations

import subprocess
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, Iterator

import yaml

MODULE_PATHSPECS = ("us/**/*.yaml", "us-*/**/*.yaml")
# Bump when the replay rules change, so cached events are not reused.
REPLAY_VERSION = 3
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@dataclass(frozen=True)
class DoneEvent:
    """One unit's done state changed at ``at``: ``delta`` is +1 or -1."""

    at: datetime
    citation: str
    delta: int
    commit: str


def module_citations(text: str) -> frozenset[str]:
    """The units one module counts as done: empty when it states nothing."""
    if "corpus_citation_path" not in text:
        return frozenset()
    try:
        document = yaml.load(text, Loader=_LOADER)  # noqa: S506 - safe loader
    except yaml.YAMLError:
        return frozenset()
    if not isinstance(document, dict):
        return frozenset()
    rules = document.get("rules") or []
    module = document.get("module") or {}
    deferred = (
        module.get("deferred_outputs") if isinstance(module, dict) else None
    ) or []
    if not rules and not deferred:
        return frozenset()
    found: set[str] = set()

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "corpus_citation_path" and isinstance(item, str):
                    found.add(item)
                elif key == "corpus_citation_paths" and isinstance(item, list):
                    found.update(x for x in item if isinstance(x, str))
                else:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(module)
    walk(rules)
    return frozenset(found)


def is_module_path(path: str) -> bool:
    head = path.split("/", 1)[0]
    return (
        path.endswith(".yaml")
        and not path.endswith(".test.yaml")
        and (head == "us" or head.startswith("us-"))
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _first_parent_changes(
    repo: Path, ref: str
) -> list[tuple[str, int, list[tuple[str, str]]]]:
    """(commit, committer epoch, [(status, path)]) oldest first."""
    out = _git(
        repo,
        "log",
        "--first-parent",
        "-m",
        "--reverse",
        "--no-renames",
        "--name-status",
        "--format=C %H %ct",
        ref,
        "--",
        *MODULE_PATHSPECS,
    )
    commits: list[tuple[str, int, list[tuple[str, str]]]] = []
    for line in out.splitlines():
        if line.startswith("C "):
            _, sha, epoch = line.split()
            commits.append((sha, int(epoch), []))
        elif line and commits:
            status, _, path = line.partition("\t")
            if is_module_path(path):
                commits[-1][2].append((status[:1], path))
    return commits


def _read_blobs(repo: Path, specs: list[str]) -> list[str]:
    """Contents of ``<commit>:<path>`` specs, in order, through one cat-file."""
    if not specs:
        return []
    process = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input=("\n".join(specs) + "\n").encode(),
        capture_output=True,
        check=True,
    )
    data = process.stdout
    texts: list[str] = []
    offset = 0
    for _ in specs:
        newline = data.index(b"\n", offset)
        header = data[offset:newline].decode()
        offset = newline + 1
        if header.endswith(" missing"):
            texts.append("")
            continue
        size = int(header.rsplit(" ", 1)[1])
        texts.append(data[offset : offset + size].decode("utf-8", "replace"))
        offset += size + 1
    return texts


def replay_done_events(repo: str | Path, ref: str = "origin/main") -> list[DoneEvent]:
    """Every unit done-state change on ``ref``'s first-parent line, oldest first."""
    repo = Path(repo)
    commits = _first_parent_changes(repo, ref)
    specs = [
        f"{sha}:{path}"
        for sha, _, changes in commits
        for status, path in changes
        if status != "D"
    ]
    blobs = iter(_read_blobs(repo, specs))
    module_units: dict[str, frozenset[str]] = {}
    citers: dict[str, int] = defaultdict(int)
    events: list[DoneEvent] = []
    latest = 0
    for sha, epoch, changes in commits:
        # Committer times on the first-parent line are not guaranteed to grow.
        # A commit that is earlier than its parent counts at its parent's time,
        # so events stay in commit order and time order at once.
        latest = max(latest, epoch)
        at = datetime.fromtimestamp(latest, tz=UTC)
        touched: set[str] = set()
        before: dict[str, bool] = {}
        for status, path in changes:
            new = frozenset() if status == "D" else module_citations(next(blobs))
            old = module_units.get(path, frozenset())
            for unit in new ^ old:
                if unit not in before:
                    before[unit] = citers[unit] > 0
                touched.add(unit)
            for unit in new - old:
                citers[unit] += 1
            for unit in old - new:
                citers[unit] -= 1
            if new:
                module_units[path] = new
            else:
                module_units.pop(path, None)
        # One event per unit per commit, on the net change: a module moved or
        # split inside one commit does not take a unit back and give it again.
        for unit in sorted(touched):
            after = citers[unit] > 0
            if after != before[unit]:
                events.append(DoneEvent(at, unit, 1 if after else -1, sha))
    return events


def done_at(
    events: Iterable[DoneEvent], when: datetime, units: frozenset[str] | set[str]
) -> int:
    """How many of ``units`` are done at ``when`` (events at ``when`` included)."""
    state: dict[str, int] = {}
    for event in events:
        if event.at > when:
            break
        if event.citation in units:
            state[event.citation] = state.get(event.citation, 0) + event.delta
    return sum(1 for value in state.values() if value > 0)


def iter_scoped(
    events: Iterable[DoneEvent], units: frozenset[str] | set[str]
) -> Iterator[DoneEvent]:
    for event in events:
        if event.citation in units:
            yield event
