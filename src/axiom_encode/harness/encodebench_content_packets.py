"""Blind content read, first half: which cases are read, and the packets.

The content read asks whether a module that passed the gate and the reviewer
computes what its text says. This module draws the cases and writes one prompt
per reader. :mod:`axiom_encode.harness.encodebench_content_read` settles the
votes and folds them. Nothing here calls a model.

A read is one folder outside Git::

    sample.json                 the production sample and the queue's counts
    core.json ...               more streams, one file each
    key.json                    what each case is; never shown to a reader
    cases/<id>.txt              the rendered text of each case
    readers/<packet>-<reader>/  prompt.txt, later verdicts.jsonl and reader.json

The production sample is a systematic random draw: the candidates stand in the
order of their group of demanded numbers and their stratum (random inside a
stratum) and every ``N/n``-th is taken. So every
candidate has the same chance, and each stratum gets its share without a
minimum. A small stratum gets its cases over several weeks.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusResolutionError,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    resolve_local_corpus_source,
)
from axiom_encode.harness.encodebench_facts import queue_outcome_class

STREAM_SCHEMA = "axiom-encode/encodebench-content-stream/v1"
KEY_SCHEMA = "axiom-encode/encodebench-content-key/v1"
PRODUCTION = "production"
STREAMS = (PRODUCTION, "core", "cells")
READER_PROGRAMS = ("snap", "ssi", "tanf", "medicaid", "chip", "ui", "several", "none")
NO_PROGRAM = "not named"
#: ``attention``: a fault that an earlier read found. ``miss_estimate``: a fault
#: that was found another way. The two are never added up.
CONTROL_TYPES = ("attention", "miss_estimate")
PACKET_CASES = 20
PACKET_CHARACTERS = 230_000
CASE_CHARACTERS = 90_000
#: A control is small, so that it fits in every packet beside the cases.
CONTROL_CHARACTERS = 25_000
#: The rest of a unit's page is shown whole up to here. A reader that saw three
#: clipped neighbours missed faults that the page proves.
PAGE_CHARACTERS = 40_000
#: Names the form of a packet; a read under another form is another protocol.
PACKET_FORM = "whole-page/3"
_BLOCK = re.compile(r"block-\d+")
_PAGE = re.compile(r"page-\d+")
#: Documents that are cut into pages, so that a rule can run over two units.
_PAGED = frozenset({"manual", "policy", "guidance"})
#: Whose regulations number the parts of a section by dots. Elsewhere such a number
#: can be a section of its own: Oklahoma put 340:50-5-7.1 in after 340:50-5-7.
_DOTTED = frozenset({"us-ca", "us-co", "us-de", "us-ne"})
#: Of these, whose digits go down a level too: 3.520.71 stands under 3.520.7. In
#: Delaware 9093.10 comes after 9093.9.
_BY_DIGIT = frozenset({"us-ca", "us-co"})
#: Tried in order until a case fits: rows below, characters of each, units near
#: it, characters of each, characters of an imported module, of the unit text, of
#: the page or section around it. The unit's own text is cut last.
CASE_LIMITS = (
    (None, None, 12, 2_500, 5_000, None, PAGE_CHARACTERS),
    (None, None, 5, 1_200, 3_000, None, PAGE_CHARACTERS),
    (None, None, 5, 1_200, 1_500, None, 15_000),
    (None, None, 5, 1_200, 1_500, None, 0),
    (40, 6_000, 5, 1_200, 1_500, None, 0),
    (12, 2_500, 5, 1_200, 1_500, 40_000, 0),
)
_CITATION = re.compile(
    r"us(?:-[a-z]{2})?/(?:statute|regulation|manual|policy|guidance)/[^\s\"'#:,)]+"
)
_IMPORT = re.compile(r"^\s*-\s+[\"']?(us(?:-[a-z]{2})?:[^\s\"'#]+)", re.MULTILINE)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NOT_A_DATE_FIELD = frozenset({"version", "source_path", "id"})
QUEUE_RESULTS = ("passed", "not_passed", "no_rules")
_RULE_FREE = frozenset({"deferred_module", "deferred_only", "non_computational"})


class ContentReadError(ValueError):
    """Inputs of a content read that cannot be used."""


def sha256(data: bytes | str) -> str:
    return hashlib.sha256(
        data.encode("utf-8") if isinstance(data, str) else data
    ).hexdigest()


def brief() -> str:
    return (
        resources.files("axiom_encode")
        .joinpath("data/encodebench_content_read_brief.md")
        .read_text(encoding="utf-8")
    )


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", "utf-8")


def check_folder(folder: Path) -> Path:
    """A read holds modules, texts and local paths, so it stays out of Git.

    A home folder that is itself a checkout does not count: every local archive
    is below it.
    """
    folder = Path(folder).expanduser().resolve()
    for parent in (folder, *folder.parents):
        if parent != Path.home().resolve() and (parent / ".git").exists():
            raise ContentReadError(
                f"{folder} is inside a Git checkout; a content read stays outside"
            )
    return folder


# -- which cases -----------------------------------------------------------------


def source_kind(citation: str) -> str:
    """``federal statute``, ``state manual-policy``, ...: from the citation only."""
    jurisdiction, _, rest = citation.partition("/")
    document = rest.partition("/")[0]
    if document in ("manual", "policy", "guidance"):
        document = "manual-policy"
    return f"{'federal' if jurisdiction == 'us' else 'state'} {document}"


#: The queue holds units back by the count of numbers that a module must ground, so
#: a week can hold mostly units of one group. A rate over all of them moves with it.
NUMBER_GROUPS = ("no demanded number", "1 or 2", "3 or more")
NOT_COUNTED = "not counted"


def number_group(citation: str, numbers: Mapping[str, Sequence[Any] | None]) -> str:
    """The group of a unit, from its list of demanded numbers."""
    listed = numbers.get(citation)
    if listed is None:
        return NOT_COUNTED
    count = len(listed)
    return NUMBER_GROUPS[0 if count == 0 else 1 if count <= 2 else 2]


def _moment(value: Any) -> datetime:
    moment = datetime.fromisoformat(str(value))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def draw(
    records: Iterable[Mapping[str, Any]],
    *,
    first_day: date,
    end_day: date,
    cases: int,
    seed: int,
    reviewer_model: str,
    programs: Mapping[str, str] | None = None,
    numbers: Mapping[str, Sequence[Any] | None] | None = None,
) -> dict[str, Any]:
    """The production stream: a seeded draw from the reviewed passes of a window.

    ``records`` are queue attempts. The window is ``first_day`` up to, not
    including, ``end_day`` (UTC), by the end of the attempt. The population is
    the newest gate pass with a reviewer yes of each unit. ``programs`` maps a
    citation to its program; a unit without one is ``not named``, never guessed.
    ``numbers`` maps every unit that ran to the list of its demanded numbers, or to
    null when nobody could count. With it, each group of units gets its share of the
    cases and stands apart in the row.
    """
    if end_day <= first_day:
        raise ContentReadError("the window ends before it begins")
    if cases < 1:
        raise ContentReadError("a sample needs at least one case")
    programs = programs or {}
    ran: set[str] = set()
    rule_free: set[str] = set()
    with_rules: set[str] = set()
    newest: dict[str, tuple[datetime, str, Mapping[str, Any]]] = {}
    for record in records:
        if queue_outcome_class(record) != "attempt" or not record.get("ended_utc"):
            continue
        ended = _moment(record["ended_utc"])
        if not first_day <= ended.astimezone(timezone.utc).date() < end_day:
            continue
        citation = str(record["citation"])
        ran.add(citation)
        (rule_free if record["outcome"] in _RULE_FREE else with_rules).add(citation)
        if (
            record["outcome"] == "clean_candidate"
            and record.get("generalist_review") == "yes"
        ):
            key = (ended, str(record.get("run_name")), record)
            if citation not in newest or key[:2] > newest[citation][:2]:
                newest[citation] = key

    unnamed = ran - set(numbers) if numbers is not None else set()
    if unnamed:
        # The units without a count would be a selection of their own.
        raise ContentReadError(
            f"{len(unnamed)} of {len(ran)} units that ran have no entry in the files "
            f"of demanded numbers, for example {min(unnamed)}"
        )

    def stratum(citation: str) -> str:
        return f"{programs.get(citation, NO_PROGRAM)}|{source_kind(citation)}"

    # The units themselves, as short digests: a unit that runs in two weeks must
    # count once in a report over both.
    def by_result() -> dict[str, list[str]]:
        return {name: [] for name in QUEUE_RESULTS}

    def group(citation: str) -> str:
        return number_group(citation, numbers or {})

    queue: dict[str, dict[str, list[str]]] = defaultdict(by_result)
    grouped: dict[str, dict[str, list[str]]] = defaultdict(by_result)
    for citation in sorted(ran):
        if citation in newest:
            result = "passed"
        elif citation in rule_free - with_rules:
            # Only modules without a rule: neither a pass nor a refusal.
            result = "no_rules"
        else:
            result = "not_passed"
        for units in (queue[stratum(citation)], grouped[group(citation)]):
            units[result].append(sha256(citation)[:12])
    if not newest:
        raise ContentReadError("the window has no gate pass with a reviewer yes")
    rng = random.Random(seed)
    order = sorted(newest)
    rng.shuffle(order)
    order.sort(key=lambda citation: (group(citation), stratum(citation)))
    taken = min(cases, len(order))
    step = len(order) / taken
    offset = rng.random() * step
    drawn = [order[min(int(offset + i * step), len(order) - 1)] for i in range(taken)]
    in_group = Counter(map(group, order))
    return {
        "schema": STREAM_SCHEMA,
        "stream": PRODUCTION,
        "window": {"first_day": first_day.isoformat(), "end_day": end_day.isoformat()},
        "seed": seed,
        "population": len(order),
        "strata": dict(sorted(Counter(map(stratum, order)).items())),
        "queue": dict(sorted(queue.items())),
        "number_groups": {}
        if numbers is None
        else {
            name: {"population": in_group[name], "queue": units}
            for name, units in sorted(grouped.items())
        },
        "reviewer_model": reviewer_model,
        "cases": [
            {
                "citation": citation,
                "program": programs.get(citation, NO_PROGRAM),
                "source_kind": source_kind(citation),
                "number_group": group(citation),
                "weight": len(order) / taken,
                "module": record.get("candidate_path"),
                "module_sha256": record["candidate_sha256"],
                "policy_commit": record.get("policy_repo_head"),
                "encoder_model": record.get("model"),
                # Never shown to a reader; the packet is checked for them.
                "hidden": [
                    str(record[key])
                    for key in ("run_name", "encoder_version")
                    if record.get(key)
                ],
            }
            for citation in drawn
            for _, _, record in [newest[citation]]
        ],
    }


def run_cases(
    stream: str,
    row: Mapping[str, Any],
    records: Iterable[Mapping[str, Any]],
    run_dir: Path,
    *,
    reviewer_model: str,
) -> dict[str, Any]:
    """A stream from one run of a panel: its reviewer-yes passes on real rules.

    A pass on a control unit is judged by the key of the panel and is not read.
    The module is found by its digest below the run folder.
    """
    if stream not in STREAMS or stream == PRODUCTION:
        raise ContentReadError(f"{stream!r} is not the stream of a run")
    last: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if record["run_id"] != row["run_id"]:
            raise ContentReadError("the records are not of the run of this row")
        if record["kind"] == "attempt" and record["artifact"]:
            last[record["unit"]["citation"]] = record
    paths: dict[str, Path] = {}
    for path in sorted(Path(run_dir).rglob("*.yaml")):
        if path.is_file() and not path.name.endswith(".test.yaml"):
            paths.setdefault(sha256(path.read_bytes()), path)
    cases = []
    for unit in row["per_unit"]:
        citation = unit["citation"]
        # The two are independent in a row: a refused module can have a reviewer yes.
        if not (unit["gate_pass"] and unit["reviewer_yes"]):
            continue
        if unit["kind"].endswith("_control"):
            continue
        if citation not in last:
            raise ContentReadError(f"no record of the reviewed pass of {citation}")
        record = last[citation]
        digest = record["artifact"]["rulespec_sha256"]
        cases.append(
            {
                "citation": citation,
                "program": unit.get("program") or NO_PROGRAM,
                "source_kind": source_kind(citation),
                "weight": 1.0,
                "module": str(paths[digest]) if digest in paths else None,
                "module_sha256": digest,
                "policy_commit": record["context"]["policy_repo_commit"],
                "encoder_model": record["runner"]["model"],
                "hidden": [row["run_id"], row["encoder"]["version"]],
            }
        )
    if not cases:
        raise ContentReadError("the run has no reviewed pass to read")
    return {
        "schema": STREAM_SCHEMA,
        "stream": stream,
        "reference_run_id": row["run_id"],
        "reviewer_model": reviewer_model,
        "cases": cases,
    }


def load_stream(path: Path) -> dict[str, Any]:
    stream = json.loads(Path(path).read_text(encoding="utf-8"))
    if stream.get("schema") != STREAM_SCHEMA or stream.get("stream") not in STREAMS:
        raise ContentReadError(f"{path}: not a stream of a content read")
    return stream


def load_controls(path: Path) -> list[dict[str, Any]]:
    """Control cases: JSON lines with a module whose fault is known.

    Keys: ``id``, ``type``, ``citation``, ``module`` (relative to the file),
    ``module_sha256``, ``policy_commit`` (null when the module imports nothing),
    ``fault`` (what is wrong) and ``found_by``.
    """
    path = Path(path).expanduser()
    keys = {"id", "type", "citation", "module", "module_sha256", "policy_commit"}
    keys |= {"fault", "found_by"}
    controls = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        control = json.loads(line)
        if set(control) != keys or control["type"] not in CONTROL_TYPES:
            raise ContentReadError(
                f"{path}:{number}: a control has the keys {sorted(keys)} and a type "
                f"of {CONTROL_TYPES}"
            )
        control["module"] = str(path.parent / control["module"])
        controls.append(control)
    if len({c["id"] for c in controls}) != len(controls):
        raise ContentReadError(f"{path}: two controls have the same id")
    return controls


# -- the text of a case ----------------------------------------------------------


@dataclass(frozen=True)
class Beside:
    title: str
    lines: list[str]
    #: The units whose text stands in the lines.
    shown: set[str]


class CorpusView:
    """Rows of a verified release in document order, read bucket by bucket."""

    def __init__(self, release: LocalCorpusRelease) -> None:
        self.release = release
        self._buckets: dict[tuple[str, str], list[ActiveCorpusBodyRow]] = {}
        self._place: dict[str, tuple[tuple[str, str], int]] = {}

    def _bucket(self, citation: str) -> list[ActiveCorpusBodyRow]:
        parts = citation.split("/")
        if len(parts) < 3:
            return []
        bucket = (parts[0], parts[1])
        if bucket not in self._buckets:
            try:
                rows = list(
                    iter_active_local_corpus_rows(
                        self.release,
                        jurisdiction=bucket[0],
                        document_class=bucket[1],
                        include_bodyless=True,
                    )
                )
            except CorpusResolutionError as exc:
                raise ContentReadError(f"the corpus cannot be read: {exc}") from exc
            rows.sort(key=lambda r: (r.row.provision_file, r.row.line_number))
            self._buckets[bucket] = rows
            for index, row in enumerate(rows):
                self._place[row.row.citation_path] = (bucket, index)
        return self._buckets[bucket]

    def row(self, citation: str) -> ActiveCorpusBodyRow | None:
        rows = self._bucket(citation)
        place = self._place.get(citation)
        return rows[place[1]] if place else None

    def below(self, citation: str) -> list[ActiveCorpusBodyRow]:
        prefix = citation + "/"
        return [
            r for r in self._bucket(citation) if r.row.citation_path.startswith(prefix)
        ]

    def around(self, citation: str) -> list[ActiveCorpusBodyRow]:
        """Units near it: three before and three after, in the same file.

        First of the units of the same parent, then of all rows. Some files hold
        the first block of every page, then the second one of every page, so the
        rows beside a block can be blocks of other pages.
        """
        rows = self._bucket(citation)
        index = self._place[citation][1]
        file = rows[index].row.provision_file
        parent = citation.rpartition("/")[0]

        def is_sibling(row: ActiveCorpusBodyRow) -> bool:
            return row.row.citation_path.rpartition("/")[0] == parent

        before = [r for r in rows[:index] if r.row.provision_file == file]
        after = [
            r
            for r in rows[index + 1 :]
            if r.row.provision_file == file
            and not r.row.citation_path.startswith(citation + "/")
        ]
        return [
            *list(filter(is_sibling, before))[-3:],
            *list(filter(is_sibling, after))[:3],
            *before[-3:],
            *after[:3],
        ]

    def text_of(self, row: ActiveCorpusBodyRow) -> str:
        """The text of a unit; without one, the text of the rows below it."""
        if row.body:
            return row.body
        below = [r for r in self.below(row.row.citation_path) if r.body]
        if not below:
            return "(no text of its own)"
        rows = "\n".join(_row_text(r, None) for r in below)
        return f"(its text stands in the rows below it)\n{rows}"

    def beside(self, citation: str, room: int) -> Beside | None:
        """The text that a unit belongs to, whole, in at most ``room`` characters.

        For a block these are the other blocks of its page. For another page of a
        document, and for each unit of a manual, a policy or a guidance, they are the
        unit before it and the one after it, because a page break cuts sentences and
        lists. For a part of a section of law it is the text of its section, or, when
        the section is numbered by dots and holds no text of its parts, those parts.
        """
        parent, _, name = citation.rpartition("/")
        is_block = _BLOCK.fullmatch(name)
        is_page = _PAGE.fullmatch(name) or citation.split("/")[1] in _PAGED
        rows = self._bucket(citation)
        file = rows[self._place[citation][1]].row.provision_file
        units = [
            r
            for r in rows
            if r.row.provision_file == file
            and r.row.citation_path.rpartition("/")[0] == parent
        ]
        if not is_page and not is_block:
            section = self._section(citation, room)
            if section is not None:
                return section
            units = _dotted_section(citation, units)
        at = next(i for i, r in enumerate(units) if r.row.citation_path == citation)
        if is_page and not is_block:
            title = "THE UNITS BEFORE AND AFTER IT (not part of the unit)"
            others = [i for i in (at - 1, at + 1) if 0 <= i < len(units)]
        else:
            whole = "BLOCKS OF ITS PAGE" if is_block else "PARTS OF ITS SECTION"
            title = f"THE OTHER {whole} (not part of the unit)"
            others = [i for i in range(len(units)) if i != at]
        if not others:
            return None
        texts = {i: self.text_of(units[i]) for i in others}
        # The nearest blocks or parts first; of two neighbours the shorter one first.
        # Before all of them the texts that a part stands under: they can say when
        # and for whom it applies.
        may_cut = is_page and not is_block
        dot = "" if citation.split("/")[0] in _BY_DIGIT else "."
        above = {
            i
            for i in others
            if not (is_page or is_block)
            and citation.startswith(units[i].row.citation_path + dot)
        }
        order = sorted(
            others,
            key=lambda i: (
                i not in above,
                len(texts[i]) if may_cut else abs(i - at),
            ),
        )
        shown: dict[int, str] = {}
        for i in order:
            text = texts[i]
            if len(text) > room:
                if i in above:
                    continue
                if not may_cut or not room:
                    break
                # The end of the unit before, or the beginning of the one after.
                cut = f"[cut here: {len(text) - room} more characters]"
                text = f"{cut}\n{text[-room:]}" if i < at else f"{text[:room]}\n{cut}"
            shown[i] = text
            room = max(0, room - len(texts[i]))
        lines = [
            f"[{units[i].row.citation_path}] {units[i].heading or ''}\n{shown[i]}"
            for i in sorted(shown)
        ]
        missing = [
            f"{units[i].row.citation_path} ({len(texts[i])} characters)"
            for i in others
            if i not in shown
        ]
        if missing:
            lines.append(f"[not shown, too long: {', '.join(missing)}]")
        return Beside(title, lines, {units[i].row.citation_path for i in shown})

    def _section(self, citation: str, room: int) -> Beside | None:
        """The widest text above a part of a section that fits, or a stretch of the
        nearest one around the unit."""
        parts = citation.split("/")
        above = [self.row("/".join(parts[:n])) for n in range(3, len(parts))]
        above = [r for r in above if r is not None and r.body]
        if not above:
            return None
        title = "THE SECTION IT STANDS IN (it holds the text of the unit again)"
        fits = [r for r in above if len(r.body) <= room]
        row = fits[0] if fits else above[-1]
        path = row.row.citation_path
        text = row.body
        if not fits:
            if not room:
                line = f"[not shown, too long: {path} ({len(text)} characters)]"
                return Beside(title, [line], set())
            own = [self.row(citation), *self.below(citation)]
            words = next((r.body for r in own if r is not None and r.body), "")
            place = _find(words, text)
            start = min(max(0, (place or 0) - room // 2), len(text) - room)
            left = len(text) - room - start
            text = "\n".join(
                [
                    *(
                        ["[the place of the unit in this text was not found]"]
                        if place is None
                        else []
                    ),
                    *([f"[cut here: {start} characters before]"] if start else []),
                    text[start : start + room],
                    *([f"[cut here: {left} more characters]"] if left else []),
                ]
            )
        return Beside(title, [f"[{path}] {row.heading or ''}\n{text}"], {path})


def _dotted_section(
    citation: str, units: Sequence[ActiveCorpusBodyRow]
) -> list[ActiveCorpusBodyRow]:
    """The units of the section that a unit such as ``004.01.a`` is a part of.

    The section is the shortest part of its number that is a unit itself. Without
    such a unit the dots prove nothing: in ``65.12`` they can be a part of the
    number of a section, and ``65.11`` is then another one. In a statute and in the
    regulations of most States they prove nothing at all: ``25-2-1.1`` is a section
    that was put in after ``25-2-1``.
    """

    def name(row: ActiveCorpusBodyRow) -> str:
        return row.row.citation_path.rpartition("/")[2]

    parts = citation.rpartition("/")[2].split(".")
    numbers = {name(r) for r in units}
    section = next(
        number
        for n in range(1, len(parts) + 1)
        if (number := ".".join(parts[:n])) in numbers
    )
    state, kind = citation.split("/")[:2]
    if kind != "regulation" or state not in _DOTTED:
        return [r for r in units if r.row.citation_path == citation]
    return [r for r in units if f"{name(r)}.".startswith(f"{section}.")]


def _find(words: str, text: str) -> int | None:
    """Where a text begins in another one, whatever its line breaks."""
    for count in (30, 8):
        first = words.split()[:count]
        found = first and re.search(r"\s+".join(map(re.escape, first)), text)
        if found:
            return found.start()
    return None


def _clip(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    return f"{text[:limit]}\n[cut here: {len(text) - limit} more characters]"


def _row_text(row: ActiveCorpusBodyRow, limit: int | None) -> str:
    body = _clip(row.body, limit) if row.body else "(no text of its own)"
    return f"[{row.row.citation_path}] {row.heading or ''}\n{body}"


def _date_fields(value: Mapping[str, Any], prefix: str = "") -> Iterable[str]:
    for key, item in value.items():
        if isinstance(item, Mapping):
            yield from _date_fields(item, f"{prefix}{key}.")
        elif (
            key not in _NOT_A_DATE_FIELD
            and isinstance(item, str)
            and _DATE.search(item)
        ):
            yield f"{prefix}{key}={item[:120]}"


def _git(policy_repo: Path, *words: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(policy_repo), *words], capture_output=True, text=True
    )
    return result.stdout if result.returncode == 0 else None


def _import_texts(
    names: Sequence[str], commit: str | None, policy_repo: Path | None
) -> dict[str, str | None]:
    """The imported modules in the policy tree of the encode, when it is given."""
    if policy_repo is None or not names:
        return dict.fromkeys(names)
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise ContentReadError("a module with imports has no policy commit")
    if _git(policy_repo, "cat-file", "-e", f"{commit}^{{commit}}") is None:
        raise ContentReadError(f"{policy_repo} has no commit {commit}")
    return {
        name: _git(policy_repo, "show", f"{commit}:{name.replace(':', '/', 1)}.yaml")
        for name in names
    }


def render_case(
    case: Mapping[str, Any], corpus: CorpusView, policy_repo: Path | None = None
) -> tuple[str | None, str | None]:
    """The text of a case without its number, or the reason why it is not read."""
    if not case["module"] or not Path(case["module"]).is_file():
        return None, "the module is gone"
    data = Path(case["module"]).read_bytes()
    if sha256(data) != case["module_sha256"]:
        return None, "the module has another digest than its record"
    module = data.decode("utf-8")
    citation = case["citation"]
    row = corpus.row(citation)
    if row is None:
        return None, "the unit is not in the corpus release"
    below = corpus.below(citation)
    if not row.body and not any(r.body for r in below):
        return None, "the unit has no text"
    stated = re.search(r"source_sha256:\s*[\"']?([0-9a-f]{64})", module)
    if stated:
        try:
            # Of a unit without its own text, this is the text of its rows below.
            now = resolve_local_corpus_source(citation, corpus.release)
        except CorpusResolutionError:
            return None, "the text of the unit does not resolve"
        if stated[1] not in (now.stored_body_sha256, now.resolved_text_sha256):
            return None, "the text of the unit changed after the encode"
    own = {citation, *(r.row.citation_path for r in below)}
    parts = citation.split("/")
    parents = [corpus.row("/".join(parts[:n])) for n in range(3, len(parts))]
    named = [corpus.row(name) for name in sorted(set(_CITATION.findall(module)))]
    around = corpus.around(citation)
    imports = _import_texts(
        sorted(set(_IMPORT.findall(module))), case.get("policy_commit"), policy_repo
    )
    dates = [
        f"source_as_of={row.row.source_as_of}",
        f"expression_date={row.row.expression_date}",
        *_date_fields(row.metadata),
    ]
    for limits in CASE_LIMITS:
        rows, row_limit, units, unit_limit, import_limit, text_limit, room = limits
        beside = corpus.beside(citation, room)
        whole = own | (beside.shown if beside else set())
        near = {
            r.row.citation_path: r
            for r in (*named, *parents, *around)
            if r is not None and r.row.citation_path not in whole
        }
        text = [
            citation,
            f"heading: {row.heading}",
            f"date fields of the row: {'; '.join(dates)}",
            "--- UNIT TEXT",
            _clip(row.body, text_limit)
            if row.body
            else "(the text stands in the rows below)",
        ]
        if below:
            text.append("--- ROWS BELOW THE UNIT (part of the unit)")
            text += [_row_text(r, row_limit) for r in below[:rows]]
            if rows is not None and len(below) > rows:
                text.append(f"[cut here: {len(below) - rows} more rows]")
        text += ["--- MODULE", module.rstrip()]
        for name, body in imports.items():
            text.append(f"--- IMPORTED MODULE {name}")
            text.append(_clip(body, import_limit) if body else "(not shown)")
        if beside:
            text += [f"--- {beside.title}", *beside.lines]
        text.append("--- UNITS NEAR IT (not part of the unit)")
        text += [_row_text(r, unit_limit) for r in list(near.values())[:units]]
        if len(near) > units:
            text.append(f"[cut here: {len(near) - units} more units]")
        rendered = "\n".join(text) + "\n"
        if len(rendered) <= CASE_CHARACTERS:
            break
    for hidden in (case["module_sha256"], *case.get("hidden", ())):
        if hidden in rendered:
            raise ContentReadError(
                f"the packet text of {citation} shows {hidden!r}, which a reader "
                "must not see"
            )
    return rendered, None


# -- packets ---------------------------------------------------------------------


def prompt_text(cases: Sequence[str]) -> str:
    """The one prompt of a packet: the brief, then the numbered cases."""
    body = "\n".join(f"######## Case {n}. {text}" for n, text in enumerate(cases, 1))
    return f"{brief()}\n# Packet: {len(cases)} cases\n\n{body}"


def write_reader(
    folder: Path, key: dict[str, Any], packet: str, reader: str, ids: Sequence[str]
) -> None:
    name = f"{packet}-{reader}"
    prompt = prompt_text(
        [(folder / "cases" / f"{i}.txt").read_text(encoding="utf-8") for i in ids]
    )
    target = folder / "readers" / name
    # A folder that the key does not name is left from a step that was stopped.
    target.mkdir(parents=True, exist_ok=True)
    if any(p.name != "prompt.txt" for p in target.iterdir()):
        raise ContentReadError(f"{target} holds an answer to another packet")
    (target / "prompt.txt").write_text(prompt, encoding="utf-8")
    key["readers"].append(
        {
            "folder": name,
            "reader": reader,
            "cases": list(ids),
            "prompt_sha256": sha256(prompt),
        }
    )


def _bins(
    sizes: Mapping[str, int], order: Sequence[str], *, room: int, reserve: int = 0
) -> list[list[str]]:
    """Cases in packets, below the case and the character limit.

    ``reserve`` characters stay free for the control cases. The brief and the
    line above each case count too.
    """
    packets: list[list[str]] = [[]]
    used = 0
    limit = PACKET_CHARACTERS - len(brief()) - 1_000 - reserve
    for case in order:
        if packets[-1] and (len(packets[-1]) >= room or used + sizes[case] > limit):
            packets.append([])
            used = 0
        packets[-1].append(case)
        used += sizes[case]
    return packets


def build_packets(
    folder: Path,
    streams: Sequence[Mapping[str, Any]],
    controls: Sequence[Mapping[str, Any]],
    release: LocalCorpusRelease,
    *,
    read_id: str,
    seed: int,
    policy_repo: Path | None = None,
    allow_missing_controls: bool = False,
) -> dict[str, Any]:
    """Write the packets of readers A and B and the key. One control of each
    type stands in every packet; readers A and B get the same bytes."""
    folder = check_folder(folder)
    if (folder / "key.json").exists():
        raise ContentReadError(f"{folder} already has packets")
    names = [s["stream"] for s in streams]
    if not names or len(set(names)) != len(names):
        raise ContentReadError("give each stream once")
    corpus = CorpusView(release)
    rng = random.Random(seed)
    key: dict[str, Any] = {
        "schema": KEY_SCHEMA,
        "read_id": read_id,
        "seed": seed,
        "corpus": {
            "release": release.name,
            "release_content_sha256": release.content_sha256,
        },
        "brief_sha256": sha256(brief()),
        "packet_form": PACKET_FORM,
        "streams": [{k: v for k, v in s.items() if k != "cases"} for s in streams],
        "cases": {},
        "readers": [],
    }
    entries = [(s["stream"], c) for s in streams for c in s["cases"]]
    ids = [f"c{n:03}" for n in range(1, len(entries) + 1)]
    rng.shuffle(ids)
    texts: dict[str, str] = {}
    same_module: dict[tuple[str, str], str] = {}
    for case_id, (stream, case) in zip(ids, entries):
        entry = {"stream": stream, **{k: v for k, v in case.items() if k != "hidden"}}
        text, reason = render_case(case, corpus, policy_repo)
        if text is None:
            entry["not_read"] = reason
        else:
            twin = same_module.setdefault(
                (case["citation"], case["module_sha256"]), case_id
            )
            if twin != case_id:
                raise ContentReadError(
                    f"{case['citation']}: the same module is in two streams"
                )
            texts[case_id] = text
        key["cases"][case_id] = entry
    if not texts:
        raise ContentReadError("no case can be read")
    order = sorted(texts)
    rng.shuffle(order)
    sizes = {case_id: len(text) for case_id, text in texts.items()}
    taken = {c["citation"] for _, c in entries}
    shown: dict[str, str] = {}
    for control in controls:
        text, reason = render_case(control, corpus, policy_repo)
        if text is not None and len(text) > CONTROL_CHARACTERS:
            reason = f"it has more than {CONTROL_CHARACTERS} characters"
        if text is None or reason:
            raise ContentReadError(f"control {control['id']}: {reason}")
        shown[control["id"]] = text
    reserve = len(CONTROL_TYPES) * max(map(len, shown.values()), default=0)
    room = PACKET_CASES - len(CONTROL_TYPES)
    packets = _bins(sizes, order, room=room, reserve=reserve)
    number = 0
    for kind in CONTROL_TYPES:
        pool = [c for c in controls if c["type"] == kind]
        rng.shuffle(pool)
        for index, packet in enumerate(packets):
            # A control on a unit of this read would show its unit twice.
            pool = [c for c in pool if c["citation"] not in taken]
            if not pool:
                if allow_missing_controls:
                    continue
                raise ContentReadError(
                    f"packet {index + 1} of {len(packets)} has no {kind} control"
                )
            control = pool.pop()
            taken.add(control["citation"])
            number += 1
            case_id = f"k{number:03}"
            key["cases"][case_id] = {"stream": "control", **control}
            texts[case_id] = shown[control["id"]]
            packet.append(case_id)
    (folder / "cases").mkdir(parents=True, exist_ok=True)
    for case_id, text in texts.items():
        (folder / "cases" / f"{case_id}.txt").write_text(text, encoding="utf-8")
    for index, packet in enumerate(packets, 1):
        rng.shuffle(packet)
        for reader in "AB":
            write_reader(folder, key, f"p{index:02}", reader, packet)
    write_json(folder / "key.json", key)
    return key
