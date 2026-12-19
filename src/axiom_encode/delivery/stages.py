"""Per-unit stage timeline: when each unit reached each delivery stage, and why
it waited in between. Read-only.

A unit's stages, in order:

``first_attempt``  the first encode attempt started (bulk-runner record)
``clean_candidate`` the first attempt that ended as a clean candidate
``reviewer_verdict`` the first clean attempt whose generalist review said yes
``second_review``  the second review pass finished (the last review record
                   within ``REVIEW_PASS`` of the first one after the verdict)
``audit``          the structural audit (event input)
``signing_dispatch`` the signing run that signed the unit was created
``signed``         the signed manifest was generated
``train_pr_opened`` the train pull request that holds the unit was opened
``landed``         the unit became done on the policy repo's main line
``served_read``    a served output reads the unit (event input)

Every interval between two reached stages, and the open interval after the
last reached stage, gets one wait reason (``WAIT_REASONS``). The default
reason of an interval is the work the next stage waits for; recorded
evidence overrides it: attempt outcomes (a refusal, an infra failure, a
reviewer no; a retry on a newer runtime waits for that runtime,
``runtime_install``, until it is first in use anywhere, and in the queue,
``queue_wait``, after; the gap between two refused attempts on the same
runtime counts as ``encoder_refusal``, the cause of the retry) and explicit
wait events (``merge_queue_failure``, ``re_pin``, ``waiver_change`` and the
like, over a time window). Nothing is guessed: a stage with no source stays
missing, an interval that skips an unrecorded stage is ``unattributed``, and
the open interval before a stage with no input source is ``unattributed``.

A unit that landed before its first recorded attempt (an earlier pipeline
landed it) is counted, but left out of the durations and the wait shares.

Inputs that GitHub or a person holds (signing runs, train pull requests,
audits, served reads, wait windows) come in as an events file, one JSON
object per line:

``{"citation": ..., "stage": <stage>, "at": <ISO time>}``
``{"citation": ..., "wait": <reason>, "start": <ISO time>, "end": <ISO time>}``
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from .dimensions import unit_dimensions
from .projection import quantile

SCHEMA = "axiom-encode/stage-timeline/v1"
ATTEMPT_SCHEMA = "axiom-encode-bulk/attempt/v1"
REVIEW_RECORD_SCHEMA = "axiom-encode/candidate-review-record/v1"
PASS_OUTCOME = "clean_candidate"
INFRA_OUTCOMES = frozenset({"rate_limited", "infra_error", "interrupted"})
NOTE_OUTCOMES = frozenset({"already_cited_on_main", "review_retry_not_run"})

STAGES = (
    "first_attempt",
    "clean_candidate",
    "reviewer_verdict",
    "second_review",
    "audit",
    "signing_dispatch",
    "signed",
    "train_pr_opened",
    "landed",
    "served_read",
)
# The default wait reason of the interval that ends at each stage.
DEFAULT_WAIT = {
    "clean_candidate": "encoding",
    "reviewer_verdict": "review_no",
    "second_review": "review_wait",
    "audit": "audit_wait",
    "signing_dispatch": "signing_window_closed",
    "signed": "signing_run",
    "train_pr_opened": "train_batching",
    "landed": "ci",
    "served_read": "not_wired",
}
WAIT_REASONS = (
    "encoding",
    "encoder_refusal",
    "runtime_install",
    "infra",
    "review_no",
    "review_wait",
    "audit_wait",
    "signing_window_closed",
    "signing_run",
    "queue_wait",
    "re_pin",
    "waiver_change",
    "train_batching",
    "ci",
    "merge_queue_failure",
    "not_wired",
    "unattributed",
)
# Review records written within this time of the first one belong to one pass.
REVIEW_PASS = timedelta(hours=6)
PROGRAMS = ("snap", "tanf", "ssi", "medicaid", "eitc", "ctc")
DIMENSIONS = ("program", "jurisdiction", "document_kind", "rule_kind")


def parse_time(value: object) -> datetime | None:
    """An aware UTC time from an ISO string (``Z`` allowed), else None."""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _iso(moment: datetime | None) -> str | None:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z") if moment else None


@dataclass
class Attempt:
    citation: str
    started: datetime
    ended: datetime
    outcome: str
    review: str
    encoder_version: str
    run_name: str
    candidate_path: str | None = None

    @property
    def clean(self) -> bool:
        return self.outcome == PASS_OUTCOME

    @property
    def infra(self) -> bool:
        return self.outcome in INFRA_OUTCOMES


@dataclass
class Segment:
    start: datetime
    end: datetime
    reason: str

    @property
    def seconds(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds())


@dataclass
class UnitTimeline:
    citation: str
    stages: dict[str, datetime] = field(default_factory=dict)
    segments: list[Segment] = field(default_factory=list)
    dimensions: dict[str, str] = field(default_factory=dict)
    attempts: int = 0

    @property
    def landed_before_first_attempt(self) -> bool:
        landed = self.stages.get("landed")
        first = self.stages.get("first_attempt")
        return landed is not None and (first is None or landed < first)

    @property
    def last_stage(self) -> str | None:
        reached = [s for s in STAGES if s in self.stages]
        return reached[-1] if reached else None

    def to_json(self) -> dict[str, Any]:
        return {
            "citation": self.citation,
            "dimensions": dict(self.dimensions),
            "attempts": self.attempts,
            "stages": {s: _iso(self.stages[s]) for s in STAGES if s in self.stages},
            "last_stage": self.last_stage,
            "wait_seconds": {
                reason: round(seconds, 1)
                for reason, seconds in sorted(wait_totals([self]).items())
            },
        }


# -- readers ------------------------------------------------------------------------------


def read_attempt_rows(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Bulk-runner attempt rows (notes left out), from ``results.jsonl`` files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(row, dict)
                    and row.get("schema") == ATTEMPT_SCHEMA
                    and row.get("citation")
                    and row.get("outcome") not in NOTE_OUTCOMES
                ):
                    rows.append(row)
    return rows


def attempts_from_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[Attempt]]:
    by_unit: dict[str, list[Attempt]] = defaultdict(list)
    for row in rows:
        started = parse_time(row.get("started_utc"))
        ended = parse_time(row.get("ended_utc")) or started
        if started is None or ended is None:
            continue
        by_unit[str(row["citation"])].append(
            Attempt(
                citation=str(row["citation"]),
                started=started,
                ended=max(started, ended),
                outcome=str(row.get("outcome") or ""),
                review=str(row.get("generalist_review") or "absent"),
                encoder_version=str(row.get("encoder_version") or "unknown"),
                run_name=str(row.get("run_name") or ""),
                candidate_path=row.get("candidate_path") or None,
            )
        )
    for attempts in by_unit.values():
        attempts.sort(key=lambda a: (a.started, a.ended))
    return dict(by_unit)


def read_review_records(paths: Iterable[str | Path]) -> dict[str, list[datetime]]:
    """Times of the candidate review records per citation (folders or files)."""
    times: dict[str, list[datetime]] = defaultdict(list)
    for raw in paths:
        path = Path(raw)
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for file in files:
            try:
                record = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(record, dict) or record.get("schema") != (
                REVIEW_RECORD_SCHEMA
            ):
                continue
            moment = parse_time(record.get("created_at"))
            if moment and record.get("citation"):
                times[str(record["citation"])].append(moment)
    return {c: sorted(t) for c, t in times.items()}


@dataclass(frozen=True)
class WaitWindow:
    citation: str
    reason: str
    start: datetime
    end: datetime


def read_events(
    paths: Iterable[str | Path],
) -> tuple[dict[str, dict[str, datetime]], list[WaitWindow]]:
    """Stage events (earliest per stage) and wait windows from JSONL files."""
    stages: dict[str, dict[str, datetime]] = defaultdict(dict)
    waits: list[WaitWindow] = []
    for path in paths:
        for number, line in enumerate(
            Path(path).read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: not JSON ({error.msg})") from None
            if not isinstance(event, dict):
                raise ValueError(f"{path}:{number}: not a JSON object")
            citation = str(event.get("citation") or "")
            if not citation:
                raise ValueError(f"{path}:{number}: event without a citation")
            if "stage" in event:
                stage = event["stage"]
                moment = parse_time(event.get("at"))
                if stage not in STAGES or moment is None:
                    raise ValueError(f"{path}:{number}: bad stage event {event!r}")
                if stage in _ATTEMPT_STAGES:
                    raise ValueError(
                        f"{path}:{number}: {stage} comes from attempt records only"
                    )
                current = stages[citation].get(stage)
                if current is None or moment < current:
                    stages[citation][stage] = moment
            elif "wait" in event:
                reason = event["wait"]
                start, end = (
                    parse_time(event.get("start")),
                    parse_time(event.get("end")),
                )
                if reason not in WAIT_REASONS or start is None or end is None:
                    raise ValueError(f"{path}:{number}: bad wait event {event!r}")
                waits.append(WaitWindow(citation, reason, start, max(start, end)))
            else:
                raise ValueError(f"{path}:{number}: neither stage nor wait")
    return dict(stages), waits


# -- timeline -----------------------------------------------------------------------------


def program_of(run_names: Iterable[str]) -> str:
    found = sorted(
        {p for name in run_names for p in PROGRAMS if p in name.lower().split("-")}
    )
    return found[0] if len(found) == 1 else ("mixed" if found else "unknown")


def _attempt_stages(attempts: Sequence[Attempt]) -> dict[str, datetime]:
    stages: dict[str, datetime] = {}
    if attempts:
        stages["first_attempt"] = attempts[0].started
    clean = [a for a in attempts if a.clean]
    if clean:
        stages["clean_candidate"] = clean[0].ended
    yes = [a for a in clean if a.review == "yes"]
    if yes:
        stages["reviewer_verdict"] = yes[0].ended
    return stages


def _version_key(version: str) -> tuple[int, ...]:
    parts = version.split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else ()


def runtime_first_seen(
    attempts: Mapping[str, Sequence[Attempt]],
) -> dict[str, datetime]:
    """The first attempt start on each encoder version, over all units: when
    that runtime was in use."""
    seen: dict[str, datetime] = {}
    for unit in attempts.values():
        for attempt in unit:
            current = seen.get(attempt.encoder_version)
            if current is None or attempt.started < current:
                seen[attempt.encoder_version] = attempt.started
    return seen


def _runtime_split(
    start: datetime, end: datetime, ready: datetime | None
) -> list[Segment]:
    """A wait for a newer runtime: ``runtime_install`` until it was in use,
    ``queue_wait`` after (the runtime was there, the unit was not scheduled)."""
    if ready is None or ready >= end:
        return [Segment(start, end, "runtime_install")]
    if ready <= start:
        return [Segment(start, end, "queue_wait")]
    return [Segment(start, ready, "runtime_install"), Segment(ready, end, "queue_wait")]


def _newer_runtime_ready(
    version: str, runtimes: Mapping[str, datetime]
) -> datetime | None:
    """When the first runtime newer than ``version`` came into use, if any."""
    key = _version_key(version)
    if not key:
        return None
    times = [t for v, t in runtimes.items() if _version_key(v) > key]
    return min(times) if times else None


def _replace_span(attempt: Attempt, start: datetime, end: datetime) -> Attempt:
    return Attempt(
        attempt.citation,
        start,
        end,
        attempt.outcome,
        attempt.review,
        attempt.encoder_version,
        attempt.run_name,
    )


def _attempt_segments(
    attempts: Sequence[Attempt],
    until: datetime,
    runtimes: Mapping[str, datetime] | None = None,
) -> list[Segment]:
    """Reasons over the attempt phase, up to ``until``. Attempts that overlap
    (parallel runs) are clipped so that no time counts twice."""
    segments: list[Segment] = []
    clipped: list[Attempt] = []
    covered: datetime | None = None
    for attempt in attempts:
        start = attempt.started if covered is None else max(attempt.started, covered)
        if covered is not None and attempt.ended <= covered:
            if attempt.clean and clipped and not clipped[-1].clean:
                # A clean attempt inside a failed one: the clean one wins its
                # own span; the rest stays with the outer attempt.
                outer = clipped.pop()
                clipped.append(_replace_span(outer, outer.started, attempt.started))
                clipped.append(_replace_span(attempt, attempt.started, attempt.ended))
                clipped.append(_replace_span(outer, attempt.ended, outer.ended))
                clipped = [a for a in clipped if a.ended > a.started]
            continue
        clipped.append(
            Attempt(
                attempt.citation,
                start,
                attempt.ended,
                attempt.outcome,
                attempt.review,
                attempt.encoder_version,
                attempt.run_name,
            )
        )
        covered = attempt.ended
    attempts = clipped
    for index, attempt in enumerate(attempts):
        if attempt.started >= until:
            break
        end = min(attempt.ended, until)
        reason = (
            "infra"
            if attempt.infra
            else (
                "encoding"
                if attempt.clean or attempt.outcome == "running"
                else "encoder_refusal"
            )
        )
        segments.append(Segment(attempt.started, end, reason))
        if index + 1 >= len(attempts) or end >= until:
            continue
        following = attempts[index + 1]
        gap_end = min(following.started, until)
        if gap_end <= end:
            continue
        if attempt.clean:
            gap = "review_no" if attempt.review != "yes" else "unattributed"
        elif attempt.infra:
            gap = "infra"
        elif following.encoder_version != attempt.encoder_version:
            segments.extend(
                _runtime_split(
                    end,
                    gap_end,
                    _newer_runtime_ready(attempt.encoder_version, runtimes or {}),
                )
            )
            continue
        else:
            gap = "encoder_refusal"
        segments.append(Segment(end, gap_end, gap))
    return segments


def _paint(segments: list[Segment], windows: Sequence[WaitWindow]) -> list[Segment]:
    """Override the reasons of ``segments`` where a wait window covers them."""
    for window in windows:
        painted: list[Segment] = []
        for segment in segments:
            low, high = max(segment.start, window.start), min(segment.end, window.end)
            if low >= high:
                painted.append(segment)
                continue
            if segment.start < low:
                painted.append(Segment(segment.start, low, segment.reason))
            painted.append(Segment(low, high, window.reason))
            if high < segment.end:
                painted.append(Segment(high, segment.end, segment.reason))
        segments = painted
    return segments


def _as_of(
    now: datetime | None,
    attempts: Sequence[Attempt],
    review_times: Sequence[datetime],
    landed: datetime | None,
    events: Mapping[str, datetime] | None,
    waits: Sequence[WaitWindow],
):
    """The inputs as they stood at ``now``: later records are left out and
    running attempts and wait windows end at ``now``."""
    if now is None:
        return attempts, review_times, landed, dict(events or {}), list(waits)
    kept = []
    for attempt in attempts:
        if attempt.started >= now:
            continue
        if attempt.ended > now:
            attempt = Attempt(
                attempt.citation,
                attempt.started,
                now,
                "running",
                "absent",
                attempt.encoder_version,
                attempt.run_name,
                attempt.candidate_path,
            )
        kept.append(attempt)
    return (
        kept,
        [t for t in review_times if t <= now],
        landed if landed is not None and landed <= now else None,
        {s: t for s, t in (events or {}).items() if t <= now},
        [
            WaitWindow(w.citation, w.reason, w.start, min(w.end, now))
            for w in waits
            if w.start < now
        ],
    )


def build_timeline(
    citation: str,
    *,
    attempts: Sequence[Attempt] = (),
    review_times: Sequence[datetime] = (),
    landed: datetime | None = None,
    events: Mapping[str, datetime] | None = None,
    waits: Sequence[WaitWindow] = (),
    now: datetime | None = None,
    rule_kind: str = "unknown",
    program: str | None = None,
    runtimes: Mapping[str, datetime] | None = None,
    sources: Collection[str] | None = None,
) -> UnitTimeline:
    """One unit's stages and wait segments as of ``now``; the open interval
    runs to ``now``. ``sources``: the stages that have an input source (None:
    all); the open interval before a stage without one is ``unattributed``."""
    attempts, review_times, landed, events, waits = _as_of(
        now, attempts, review_times, landed, events, waits
    )
    timeline = UnitTimeline(citation=citation, attempts=len(attempts))
    stages = _attempt_stages(attempts)
    verdict = stages.get("reviewer_verdict")
    if verdict is not None:
        later = [t for t in review_times if t >= verdict]
        if later:
            # The review pass: the first record after the verdict and the
            # records of the same pass (within REVIEW_PASS of it).
            stages["second_review"] = max(
                t for t in later if t - later[0] <= REVIEW_PASS
            )
    for stage, moment in events.items():
        if stage not in _ATTEMPT_STAGES:
            stages.setdefault(stage, moment)
    if landed is not None:
        stages.setdefault("landed", landed)
    timeline.stages = stages
    level = unit_dimensions(citation)
    timeline.dimensions = {
        "program": program or program_of(a.run_name for a in attempts),
        "jurisdiction": str(level["jurisdiction"]),
        "document_kind": str(level["source_kind"]),
        "rule_kind": rule_kind,
    }
    reached = [(s, stages[s]) for s in STAGES if s in stages]
    if not reached:
        return timeline
    segments: list[Segment] = []
    cursor = reached[0][1]
    previous = reached[0][0]
    if attempts:
        first = attempts[0].started
        later_stages = [
            t for s, t in reached if s not in _ATTEMPT_STAGES and t >= first
        ]
        # The attempt phase ends at the reviewer verdict; without one, at the
        # first later stage (a unit landed without a verdict), else at now.
        horizon = verdict or (
            min(later_stages)
            if later_stages
            else (now if now else max(a.ended for a in attempts))
        )
        segments.extend(_attempt_segments(attempts, horizon, runtimes))
        cursor = max([first, *[seg.end for seg in segments]])
        if verdict is None and horizon > cursor:
            # Not accepted: since the last attempt the unit waits on a newer
            # runtime (``runtime_install``, then ``queue_wait`` once one is in
            # use), or on the reviewer, or on the infrastructure.
            last = attempts[-1]
            if last.clean and last.review != "yes":
                segments.append(Segment(cursor, horizon, "review_no"))
            elif last.infra or last.outcome == "running":
                segments.append(
                    Segment(cursor, horizon, "infra" if last.infra else "encoding")
                )
            else:
                ready = _newer_runtime_ready(last.encoder_version, runtimes or {})
                segments.extend(_runtime_split(cursor, horizon, ready))
            cursor = horizon
        previous = next(
            s for s in reversed(STAGES) if s in stages and s in _ATTEMPT_STAGES
        )
        if verdict is None and later_stages:
            previous = None  # the next stage starts at the cursor
    elif reached[0][0] in _ATTEMPT_STAGES:
        previous = reached[0][0]
    for stage, moment in reached:
        if stage in _ATTEMPT_STAGES or moment < cursor:
            continue
        if moment > cursor and previous is not None:
            segments.append(Segment(cursor, moment, _interval_reason(previous, stage)))
        cursor = moment
        previous = stage
    last_stage = timeline.last_stage
    if (
        now
        and now > cursor
        and last_stage != STAGES[-1]
        and (verdict is not None or not attempts or last_stage not in _ATTEMPT_STAGES)
    ):
        following = next(
            s
            for s in STAGES[STAGES.index(last_stage) + 1 :]
            if s not in OPTIONAL_STAGES or s == STAGES[-1]
        )
        has_source = sources is None or following in sources
        reason = (
            DEFAULT_WAIT.get(following, "unattributed")
            if has_source
            else "unattributed"
        )
        segments.append(Segment(cursor, now, reason))
    timeline.segments = _paint(segments, waits)
    return timeline


_ATTEMPT_STAGES = frozenset({"first_attempt", "clean_candidate", "reviewer_verdict"})
# Stages a unit may skip without a gap in the record.
OPTIONAL_STAGES = frozenset({"audit"})


def _interval_reason(previous: str, stage: str) -> str:
    """The default reason of the interval from ``previous`` to ``stage``; when
    stages between them are not recorded, the interval is ``unattributed``."""
    between = STAGES[STAGES.index(previous) + 1 : STAGES.index(stage)]
    if any(s not in OPTIONAL_STAGES for s in between):
        return "unattributed"
    return DEFAULT_WAIT.get(stage, "unattributed")


def wait_totals(
    timelines: Iterable[UnitTimeline], phase: str = "all"
) -> dict[str, float]:
    """Seconds per wait reason. ``phase``: ``to_landing`` (before the unit
    landed, or all of an unlanded unit's time), ``after_landing``, or ``all``."""
    totals: dict[str, float] = defaultdict(float)
    for timeline in timelines:
        landed = timeline.stages.get("landed")
        for segment in timeline.segments:
            if phase == "all" or landed is None:
                if phase != "after_landing":
                    totals[segment.reason] += segment.seconds
                continue
            cut = min(max(landed, segment.start), segment.end)
            part = (
                (cut - segment.start).total_seconds()
                if phase == "to_landing"
                else (segment.end - cut).total_seconds()
            )
            if part > 0:
                totals[segment.reason] += part
    return dict(totals)


# -- statistics ---------------------------------------------------------------------------


def _hours(seconds: float) -> float:
    return round(seconds / 3600.0, 2)


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"units": 0, "median_h": None, "p90_h": None}
    return {
        "units": len(values),
        "median_h": _hours(quantile(values, 0.5)),
        "p90_h": _hours(quantile(values, 0.9)),
    }


def _required_before(stage: str) -> str:
    """The stage just before ``stage``, optional stages not counted."""
    index = STAGES.index(stage) - 1
    while STAGES[index] in OPTIONAL_STAGES:
        index -= 1
    return STAGES[index]


def stage_durations(
    timeline: UnitTimeline,
) -> dict[str, tuple[float | None, float]]:
    """Per stage reached after the first attempt: (seconds since the stage
    just before it, optional stages not counted, or None when that stage is
    not recorded; seconds since the first attempt). A unit with no recorded
    attempt, and a unit that landed before its first attempt, give nothing."""
    first = timeline.stages.get("first_attempt")
    out: dict[str, tuple[float | None, float]] = {}
    if first is None or timeline.landed_before_first_attempt:
        return out
    stages = {s: t for s, t in timeline.stages.items() if t >= first}
    for stage in STAGES[1:]:
        if stage not in stages:
            continue
        before = stages.get(_required_before(stage))
        step = (
            max(0.0, (stages[stage] - before).total_seconds())
            if before is not None
            else None
        )
        out[stage] = (step, max(0.0, (stages[stage] - first).total_seconds()))
    return out


def stage_table(timelines: Sequence[UnitTimeline]) -> dict[str, dict[str, Any]]:
    """Per stage: units that reached it, units waiting for it (reached the
    stage before it, not this one), and median/p90 of the step and of the
    time since the first attempt, over the units that reached it (so the
    figures leave out units still waiting)."""
    table: dict[str, dict[str, Any]] = {}
    per_stage: dict[str, list[tuple[float | None, float]]] = defaultdict(list)
    for timeline in timelines:
        for stage, pair in stage_durations(timeline).items():
            per_stage[stage].append(pair)
    for stage in STAGES[1:]:
        pairs = per_stage.get(stage, [])
        before = _required_before(stage)
        table[stage] = {
            "reached": sum(1 for t in timelines if stage in t.stages),
            # An optional stage has no waiting units: a unit may skip it.
            "waiting": None
            if stage in OPTIONAL_STAGES
            else sum(
                1
                for t in timelines
                if before in t.stages
                and STAGES.index(t.last_stage) < STAGES.index(stage)
            ),
            "step": _summary([p[0] for p in pairs if p[0] is not None]),
            "since_first": _summary([p[1] for p in pairs]),
        }
    return table


def wait_shares(
    timelines: Sequence[UnitTimeline], phase: str = "to_landing"
) -> dict[str, dict[str, float]]:
    totals = wait_totals(
        [t for t in timelines if not t.landed_before_first_attempt], phase
    )
    whole = sum(totals.values())
    return {
        reason: {
            "hours": _hours(seconds),
            "share": round(seconds / whole, 4) if whole else 0.0,
        }
        for reason, seconds in sorted(totals.items(), key=lambda kv: -kv[1])
    }


def summarize(
    timelines: Sequence[UnitTimeline], *, label: str, now: datetime | None
) -> dict[str, Any]:
    """Stage table and wait shares, overall and split by each dimension."""
    splits: dict[str, dict[str, Any]] = {}
    for dimension in DIMENSIONS:
        groups: dict[str, list[UnitTimeline]] = defaultdict(list)
        for timeline in timelines:
            groups[timeline.dimensions.get(dimension, "unknown")].append(timeline)
        splits[dimension] = {
            value: {
                "units": len(group),
                "stages": stage_table(group),
                "waits": wait_shares(group),
            }
            for value, group in sorted(groups.items())
        }
    reached = defaultdict(int)
    for timeline in timelines:
        reached[timeline.last_stage or "none"] += 1
    return {
        "schema": SCHEMA,
        "label": label,
        "as_of": _iso(now),
        "units": len(timelines),
        "last_stage": {s: reached[s] for s in (*STAGES, "none") if reached.get(s)},
        "stages": stage_table(timelines),
        "landed_before_first_attempt": sum(
            1 for t in timelines if t.landed_before_first_attempt
        ),
        "waits": wait_shares(timelines),
        "waits_after_landing": wait_shares(timelines, "after_landing"),
        "by": splits,
    }


def build_timelines(
    citations: Sequence[str],
    *,
    attempts: Mapping[str, Sequence[Attempt]],
    review_times: Mapping[str, Sequence[datetime]],
    landed: Mapping[str, datetime],
    events: Mapping[str, Mapping[str, datetime]],
    waits: Sequence[WaitWindow],
    now: datetime | None,
    rule_kind_of: Callable[[str, Sequence[Attempt]], str] | None = None,
    programs: Mapping[str, str] | None = None,
    sources: Collection[str] | None = None,
) -> list[UnitTimeline]:
    runtimes = runtime_first_seen(
        {
            c: [a for a in unit if now is None or a.started < now]
            for c, unit in attempts.items()
        }
    )
    by_unit: dict[str, list[WaitWindow]] = defaultdict(list)
    for window in waits:
        by_unit[window.citation].append(window)
    out = []
    for citation in citations:
        unit_attempts = attempts.get(citation, ())
        out.append(
            build_timeline(
                citation,
                attempts=unit_attempts,
                review_times=review_times.get(citation, ()),
                landed=landed.get(citation),
                events=events.get(citation),
                waits=by_unit.get(citation, ()),
                now=now,
                rule_kind=(
                    rule_kind_of(citation, unit_attempts) if rule_kind_of else "unknown"
                ),
                program=(programs or {}).get(citation),
                runtimes=runtimes,
                sources=sources,
            )
        )
    return out


def first_landed(done_events: Iterable[Any]) -> dict[str, datetime]:
    """The first time each unit became done (``DoneEvent`` with ``delta`` +1)."""
    landed: dict[str, datetime] = {}
    for event in done_events:
        if event.delta > 0 and event.citation not in landed:
            landed[event.citation] = event.at
    return landed


# -- markdown -----------------------------------------------------------------------------


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 48:
        return f"{value / 24:.1f} d"
    return f"{value:.1f} h"


def markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"## {summary['label']}",
        "",
        f"Units: {summary['units']}. As of {summary['as_of'] or 'the inputs'}.",
        "Last stage reached: "
        + ", ".join(f"{s} {n}" for s, n in summary["last_stage"].items())
        + ".",
        "",
        f"Landed before any recorded attempt (left out of the durations): "
        f"{summary['landed_before_first_attempt']}.",
        "",
        "Durations run from the first attempt, over the units that reached the stage "
        "(units still waiting are left out). Step = since the stage just before it "
        "(audit not counted), where that stage is recorded.",
        "",
        "| Stage | Reached | Waiting | Step median | Step p90 | Since first attempt median | Since first attempt p90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stage, row in summary["stages"].items():
        lines.append(
            f"| {stage} | {row['reached']} | "
            f"{'-' if row['waiting'] is None else row['waiting']} | "
            f"{_fmt(row['step']['median_h'])} | "
            f"{_fmt(row['step']['p90_h'])} | {_fmt(row['since_first']['median_h'])} | "
            f"{_fmt(row['since_first']['p90_h'])} |"
        )
    lines += [
        "",
        "Time to landing (unlanded units: up to the as-of time), by wait reason:",
        "",
        "| Wait reason | Unit-hours | Share |",
        "|---|---:|---:|",
    ]
    for reason, row in summary["waits"].items():
        lines.append(f"| {reason} | {row['hours']:.0f} | {row['share'] * 100:.1f}% |")
    after = summary.get("waits_after_landing") or {}
    if after:
        lines += [
            "",
            "After landing: "
            + ", ".join(
                f"{reason} {row['hours']:.0f} unit-hours"
                for reason, row in after.items()
            )
            + ".",
        ]
    for dimension, groups in summary["by"].items():
        lines += [
            "",
            f"By {dimension.replace('_', ' ')}:",
            "",
            "| Value | Units | Landed after first attempt | First attempt to landed, median | p90 | Largest wait to landing |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for value, group in groups.items():
            landed = group["stages"]["landed"]
            top = next(iter(group["waits"].items()), None)
            lines.append(
                f"| {value} | {group['units']} | {landed['since_first']['units']} | "
                f"{_fmt(landed['since_first']['median_h'])} | "
                f"{_fmt(landed['since_first']['p90_h'])} | "
                + (f"{top[0]} {top[1]['share'] * 100:.0f}%" if top else "-")
                + " |"
            )
    return "\n".join(lines) + "\n"
