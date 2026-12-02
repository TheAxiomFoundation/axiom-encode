"""Decide whether a recorded finding explains an oracle difference.

INACTIVE. Nothing in the encoder, the promotion lane or a workflow calls this
module yet; ``docs/oracle-unexplained-gate.md`` specifies the hooks. It is
pure: it reads no network and runs no counterpart. The caller passes the
observed differences, the findings of the pinned axiom-mappings release, the
taxonomy causes of that release and, optionally, the issue states it read.

The rule (owner, 2026-12-01): a landing is refused when an output that is
comparable with a counterpart disagrees with it and no recorded finding
explains the difference. Every difference ends in exactly one of:

1. our rule is wrong: it is fixed through the encoder;
2. the counterpart is wrong or behind: an issue in the counterpart's GitHub
   repository, and a finding that links it;
3. the counterpart has no repository: an entry in the oracles dashboard
   ledger, and a finding that names it.

A finding explains a difference only when ALL of the following hold
(``disposition`` checks them in this order and names the first that fails):

* identity -- see ``finding_identity_matches``;
* provenance -- the finding was merged before the candidate, by a different
  author (``provenance_problem``; owner decision B1, 2026-12-02);
* cause -- a cause of the pinned taxonomy, never ``unclassified`` or empty,
  with an evidence rule in ``EVIDENCE_RULES``;
* evidence -- a link that fits the cause (``evidence_problem``);
* freshness -- the linked issue is not closed, and the counterpart version is
  below the finding's ``fixed_in``;
* bounds -- the finding states what it explains (values, or a largest
  absolute difference) and the observed difference lies inside: values,
  period, counterpart version window;
* licence -- for ``axiom-encoding-wrong``: the candidate does not introduce the
  wrong value and does not change it to another value that still differs.

The bounds live in the finding's free ``evidence`` object, because the
axiom-mappings findings schema allows no new top-level keys::

    evidence:
      axiom_ids: [us-va:statutes/58.1/58/1-339/8#federal_eitc_refundable_credit_rate]
      counterpart_id: policyengine-us        # required when counterpart is "other"
      dashboard_record: oracles-ledger:axiom_oracles/data/ghamod_issues.json#<entry id>
      observed:
        axiom: 0.15
        counterpart: 0.2
        from: '2025-01-01'
        to: '2026-12-31'                     # null or absent: open
        counterpart_versions: {from: 2.150.0, to_exclusive: 2.200.0}
        fixed_in: 2.170.0                    # the counterpart release that fixes it
      max_abs_diff: 0.05                     # instead of axiom/counterpart values
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import re
import subprocess
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import yaml

SCHEMA = "axiom-encode/oracle-findings/v1"
COUNTERPARTS_PATH = (
    Path(__file__).resolve().parent / "data" / "oracle_counterparts.json"
)

#: The causes of axiom-mappings ``data/taxonomy.yaml`` at 4d7bb4bb11f0. The
#: caller passes the causes of the pinned release; this is only the default.
KNOWN_CAUSES = frozenset(
    {
        "counterpart-differs-from-law",
        "axiom-encoding-wrong",
        "mapping-wrong",
        "convention",
        "unclassified",
    }
)
UNCLASSIFIED = "unclassified"

#: What evidence each cause needs. A taxonomy cause missing here explains
#: nothing (``cause-without-evidence-rule``), so a new cause is a reviewed
#: change to this table, not a silent pass.
EVIDENCE_RULES: Mapping[str, str] = {
    "axiom-encoding-wrong": "our-rules-issue",
    "counterpart-differs-from-law": "counterpart-issue-or-dashboard",
    "mapping-wrong": "mappings-issue",
    "convention": "note",
}

#: Every reason an ``Unexplained`` can carry. Closed: tests enumerate it.
REASONS = (
    "counterpart-unknown",
    "no-finding",
    "identity-ambiguous",
    "finding-not-merged-before-candidate",
    "finding-not-on-protected-main",
    "finding-provenance-unknown",
    "candidate-author-unknown",
    "finding-same-author",
    "cause-unclassified",
    "cause-unknown",
    "cause-without-evidence-rule",
    "evidence-missing",
    "evidence-wrong-repository",
    "evidence-dashboard-not-allowed",
    "evidence-dashboard-unknown-ledger",
    "evidence-unresolvable",
    "finding-stale",
    "finding-unbounded",
    "outside-values",
    "outside-period",
    "outside-version-window",
    "counterpart-version-unknown",
    "known-wrong-not-licence",
)

ORG = "TheAxiomFoundation"
_ISSUE_URL = re.compile(
    r"https://github\.com/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/(?:issues|pull)/(?P<number>[1-9][0-9]*)"
)
_DASHBOARD_RECORD = re.compile(
    r"oracles-ledger:(?P<ledger>axiom_oracles/data/[a-z0-9_]+_issues\.json)#(?P<entry>[a-z0-9]+(?:-[a-z0-9]+)*)"
)
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_PERIOD = re.compile(r"(?P<y>[0-9]{4})(?:-(?P<m>[0-9]{2})(?:-(?P<d>[0-9]{2}))?)?")

Value = float | int | bool | str


# --------------------------------------------------------------------------
# Counterpart registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Counterpart:
    """One counterpart the oracles compare with."""

    key: str
    repository: str | None
    mappings_counterpart: str
    dashboard_ledger: str | None = None
    encode_gate: bool = False


def load_counterpart_registry(path: Path | None = None) -> dict[str, Counterpart]:
    """Read the closed counterpart registry (``data/oracle_counterparts.json``)."""

    document = json.loads((path or COUNTERPARTS_PATH).read_text(encoding="utf-8"))
    if document.get("schema") != "axiom-encode/oracle-counterparts/v1":
        raise ValueError("unknown counterpart registry schema")
    registry = {}
    for key, entry in document["counterparts"].items():
        repository = entry.get("repository")
        if repository is not None and not re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository
        ):
            raise ValueError(f"counterpart {key}: repository must be owner/name")
        registry[key] = Counterpart(
            key=key,
            repository=repository,
            mappings_counterpart=entry["mappings_counterpart"],
            dashboard_ledger=entry.get("dashboard_ledger"),
            encode_gate=bool(entry.get("encode_gate")),
        )
    return registry


# --------------------------------------------------------------------------
# Observed difference
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tolerance:
    """The tolerance the comparison used: equal when |a-b| <= max(abs, rel*max(|a|,|b|))."""

    absolute: float = 0.0
    relative: float = 0.0

    def close(self, left: Value, right: Value) -> bool:
        if isinstance(left, bool) or isinstance(right, bool):
            return left is right
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if not (math.isfinite(left) and math.isfinite(right)):
                return False
            bound = max(self.absolute, self.relative * max(abs(left), abs(right)))
            return abs(left - right) <= bound
        return left == right


@dataclass(frozen=True)
class ObservedDifference:
    """One comparison where our output and the counterpart's disagree.

    Identity: ``legal_id`` (the Axiom output, ``<jurisdiction>:<module path>#<rule>``)
    and/or ``program`` (the axiom-mappings program name), plus the counterpart's
    ``variable`` (a variable name, or a parameter path with its cell, as
    axiom-mappings writes it) and ``kind``. ``base_ours`` is our value for the
    same output and period on the base revision (main), ``None`` with
    ``base_has_output=False`` when main has no such output.
    """

    counterpart: str
    variable: str
    period: str
    ours: Value
    theirs: Value
    counterpart_version: str
    legal_id: str | None = None
    program: str | None = None
    kind: Literal["variable", "parameter"] = "variable"
    entity: str | None = None
    tolerance: Tolerance = field(default_factory=Tolerance)
    base_ours: Value | None = None
    base_has_output: bool = True

    def __post_init__(self) -> None:
        if not (self.legal_id or self.program):
            raise ValueError("a difference needs a legal_id or a program")
        if self.kind not in ("variable", "parameter"):
            raise ValueError("kind must be variable or parameter")
        period_interval(self.period)
        if self.tolerance.close(self.ours, self.theirs):
            raise ValueError("the values agree within the tolerance; not a difference")


@dataclass(frozen=True)
class Comparison:
    """One comparison that ran, agreeing or not (for the staleness ratchet)."""

    counterpart: str
    variable: str
    period: str
    agreed: bool
    counterpart_version: str
    legal_id: str | None = None
    program: str | None = None
    kind: Literal["variable", "parameter"] = "variable"


@dataclass(frozen=True)
class Explained:
    finding: Mapping[str, Any]
    note: str = ""


@dataclass(frozen=True)
class Unexplained:
    reason: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise ValueError(f"unknown reason {self.reason!r}")


Decision = Explained | Unexplained


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def period_interval(period: str) -> tuple[str, str]:
    """``2025`` -> the year; ``2025-03`` -> the month; ``2025-03-04`` -> the day."""

    match = _PERIOD.fullmatch(str(period).strip())
    if not match:
        raise ValueError(f"period {period!r} is not YYYY, YYYY-MM or YYYY-MM-DD")
    year = int(match["y"])
    if match["d"]:
        day = _dt.date(year, int(match["m"]), int(match["d"]))
        return day.isoformat(), day.isoformat()
    if match["m"]:
        month = int(match["m"])
        start = _dt.date(year, month, 1)
        following = _dt.date(year + (month == 12), month % 12 + 1, 1)
        return start.isoformat(), (following - _dt.timedelta(days=1)).isoformat()
    return f"{year:04d}-01-01", f"{year:04d}-12-31"


def parse_version(version: Any) -> tuple[int, ...] | None:
    text = str(version or "").strip().lstrip("v")
    if not _VERSION.fullmatch(text):
        return None
    return tuple(int(part) for part in text.split("."))


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, _dt.date):
        return value.isoformat()
    text = str(value).strip()
    return text if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text) else None


def _evidence(finding: Mapping[str, Any]) -> Mapping[str, Any]:
    evidence = finding.get("evidence")
    return evidence if isinstance(evidence, Mapping) else {}


def finding_axiom_ids(finding: Mapping[str, Any]) -> tuple[str, ...]:
    """The Axiom legal ids a finding names: ``axiom`` (finding.schema.json) and
    ``evidence.axiom_ids`` (findings.yaml)."""

    ids: list[str] = []
    if isinstance(finding.get("axiom"), str):
        ids.append(finding["axiom"])
    raw = _evidence(finding).get("axiom_ids")
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        ids.extend(str(item) for item in raw)
    return tuple(dict.fromkeys(ids))


def legal_id_jurisdiction(legal_id: str) -> str:
    return legal_id.partition(":")[0]


def our_rules_repositories(legal_id: str | None) -> frozenset[str]:
    """``TheAxiomFoundation/rulespec-<country>`` and ``rulespec-<jurisdiction>``."""

    if not legal_id:
        return frozenset({f"{ORG}/rulespec-us"})
    jurisdiction = legal_id_jurisdiction(legal_id)
    country = jurisdiction.partition("-")[0]
    return frozenset({f"{ORG}/rulespec-{country}", f"{ORG}/rulespec-{jurisdiction}"})


def finding_identity_matches(
    difference: ObservedDifference,
    finding: Mapping[str, Any],
    counterpart: Counterpart,
) -> bool:
    """The identity rule.

    A finding is about a difference when:

    * its ``counterpart`` is the registry's ``mappings_counterpart`` of the
      difference's counterpart (axiom-mappings says ``policyengine``, we say
      ``policyengine-us``; the country is the findings file's directory), and,
      for ``other``, ``evidence.counterpart_id`` names our key exactly;
    * its ``variable`` equals the difference's counterpart variable or
      parameter path, character for character (cell included);
    * its ``kind`` (default ``variable``) equals the difference's kind;
    * the Axiom side: when the finding names Axiom legal ids (``axiom`` or
      ``evidence.axiom_ids``), the difference's ``legal_id`` is one of them.
      The legal id is the stronger identity, so ``program`` is then not
      compared. When it names none, the difference must carry a ``program``
      equal to the finding's. A difference with only a legal id is never
      matched by a finding without legal ids.
    """

    if finding.get("counterpart") != counterpart.mappings_counterpart:
        return False
    if counterpart.mappings_counterpart == "other":
        if _evidence(finding).get("counterpart_id") != counterpart.key:
            return False
    if finding.get("variable") != difference.variable:
        return False
    if (finding.get("kind") or "variable") != difference.kind:
        return False
    axiom_ids = finding_axiom_ids(finding)
    if axiom_ids:
        return difference.legal_id is not None and difference.legal_id in axiom_ids
    return (
        difference.program is not None and finding.get("program") == difference.program
    )


def evidence_problem(
    difference: ObservedDifference,
    finding: Mapping[str, Any],
    counterpart: Counterpart,
    issue_states: Mapping[str, str] | None,
) -> Unexplained | None:
    """The evidence a cause needs; ``None`` when it is there.

    * ``axiom-encoding-wrong``: ``issue`` is an issue in our rules repository
      for the legal id's jurisdiction (``rulespec-us`` or ``rulespec-us-va``).
    * ``counterpart-differs-from-law``: when the registry gives the
      counterpart a repository, ``issue`` is an issue or pull request in
      exactly that repository and a dashboard record is not enough; when it
      gives none, ``evidence.dashboard_record`` (or ``issue``) is
      ``oracles-ledger:<the registry's ledger>#<entry id>``.
    * ``mapping-wrong``: an issue in ``TheAxiomFoundation/axiom-mappings``.
    * ``convention``: a non-empty ``note``; no external link.

    ``issue_states`` maps an issue URL to ``open``, ``closed`` or ``missing``
    (read by the hook); ``missing`` is unresolvable, ``closed`` is stale.
    Without it only the link's form and repository are checked.
    """

    cause = finding["cause"]
    rule = EVIDENCE_RULES[cause]
    if rule == "note":
        if not str(finding.get("note") or "").strip():
            return Unexplained("evidence-missing", "a convention finding needs a note")
        return None
    issue = str(finding.get("issue") or "").strip()
    dashboard = str(_evidence(finding).get("dashboard_record") or "").strip()
    if not dashboard and issue.startswith("oracles-ledger:"):
        dashboard, issue = issue, ""
    if rule == "counterpart-issue-or-dashboard" and counterpart.repository is None:
        if not dashboard:
            return Unexplained(
                "evidence-missing",
                f"{counterpart.key} has no repository: the finding needs a dashboard record",
            )
        match = _DASHBOARD_RECORD.fullmatch(dashboard)
        if not match:
            return Unexplained(
                "evidence-unresolvable", f"malformed dashboard record {dashboard!r}"
            )
        if (
            counterpart.dashboard_ledger is None
            or match["ledger"] != counterpart.dashboard_ledger
        ):
            return Unexplained(
                "evidence-dashboard-unknown-ledger",
                f"{counterpart.key} ledger is {counterpart.dashboard_ledger!r}, the record names {match['ledger']!r}",
            )
        return None
    if not issue:
        if dashboard and rule == "counterpart-issue-or-dashboard":
            return Unexplained(
                "evidence-dashboard-not-allowed",
                f"{counterpart.key} has a repository ({counterpart.repository}): file an issue there",
            )
        return Unexplained("evidence-missing", f"cause {cause} needs an issue link")
    match = _ISSUE_URL.fullmatch(issue)
    if not match:
        return Unexplained("evidence-unresolvable", f"not an issue URL: {issue!r}")
    repo = match["repo"]
    if rule == "our-rules-issue":
        allowed = our_rules_repositories(difference.legal_id)
    elif rule == "mappings-issue":
        allowed = frozenset({f"{ORG}/axiom-mappings"})
    else:
        allowed = frozenset({str(counterpart.repository)})
    if repo.lower() not in {item.lower() for item in allowed}:
        return Unexplained(
            "evidence-wrong-repository",
            f"cause {cause} needs an issue in {' or '.join(sorted(allowed))}, not {repo}",
        )
    state = (issue_states or {}).get(issue)
    if state == "missing":
        return Unexplained("evidence-unresolvable", f"{issue} does not resolve")
    if state == "closed":
        return Unexplained(
            "finding-stale", f"{issue} is closed: re-verify and remove the finding"
        )
    return None


def bounds_problem(
    difference: ObservedDifference, finding: Mapping[str, Any]
) -> Unexplained | None:
    """Is the observed difference inside what the finding describes?

    A finding must state both values (``observed.axiom`` and
    ``observed.counterpart``) or a largest absolute difference
    (``max_abs_diff``); otherwise it is ``finding-unbounded``: a finding about
    15% against 20% must not explain 15% against 25%. Every value it states
    is checked, with the comparison's own tolerance, so a series that the
    counterpart indexes year by year is stated as our constant value plus
    ``max_abs_diff`` and a period. ``observed.from``/``to``
    bound the period (the whole difference period must lie inside), and
    ``observed.counterpart_versions`` bounds the counterpart version
    (``from`` inclusive, ``to_exclusive`` exclusive). ``observed.fixed_in``
    makes the finding stale once the counterpart version reaches it.
    """

    evidence = _evidence(finding)
    observed = evidence.get("observed")
    observed = observed if isinstance(observed, Mapping) else {}
    version = parse_version(difference.counterpart_version)
    fixed_in = observed.get("fixed_in")
    window = observed.get("counterpart_versions")
    if fixed_in is not None or isinstance(window, Mapping):
        if version is None:
            return Unexplained(
                "counterpart-version-unknown",
                f"cannot order counterpart version {difference.counterpart_version!r}",
            )
    if fixed_in is not None:
        fixed = parse_version(fixed_in)
        if fixed is None or version >= fixed:
            return Unexplained(
                "finding-stale",
                f"counterpart {difference.counterpart_version} is at or past fixed_in {fixed_in}",
            )
    if isinstance(window, Mapping):
        low = (
            parse_version(window.get("from"))
            if window.get("from") is not None
            else None
        )
        high = (
            parse_version(window.get("to_exclusive"))
            if window.get("to_exclusive") is not None
            else None
        )
        if (low is not None and version < low) or (
            high is not None and version >= high
        ):
            return Unexplained(
                "outside-version-window",
                f"counterpart {difference.counterpart_version} is outside {dict(window)}",
            )

    has_values = "axiom" in observed and "counterpart" in observed
    max_abs = evidence.get("max_abs_diff")
    if not has_values and not isinstance(max_abs, (int, float)):
        return Unexplained(
            "finding-unbounded",
            "the finding states neither the two values nor max_abs_diff",
        )
    for side, value, label in (
        ("axiom", difference.ours, "ours"),
        ("counterpart", difference.theirs, "the counterpart's"),
    ):
        if side in observed and not difference.tolerance.close(value, observed[side]):
            return Unexplained(
                "outside-values",
                f"{label} value is {value!r}; the finding explains {observed[side]!r}",
            )
    if isinstance(max_abs, (int, float)) and not isinstance(max_abs, bool):
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in (difference.ours, difference.theirs)
        ):
            return Unexplained("outside-values", "max_abs_diff needs numeric values")
        if (
            abs(difference.ours - difference.theirs)
            > max_abs + difference.tolerance.absolute
        ):
            return Unexplained(
                "outside-values",
                f"|{difference.ours} - {difference.theirs}| exceeds max_abs_diff {max_abs}",
            )

    start, end = period_interval(difference.period)
    low_date = _iso(observed.get("from"))
    high_date = _iso(observed.get("to"))
    if (low_date and start < low_date) or (high_date and end > high_date):
        return Unexplained(
            "outside-period",
            f"period {difference.period} is outside {low_date or '-inf'}..{high_date or 'open'}",
        )
    return None


def licence_problem(difference: ObservedDifference) -> Unexplained | None:
    """A known-wrong encoding is not a licence to land more wrong values.

    Under an ``axiom-encoding-wrong`` finding the landing passes only when
    main already serves the same output with the same value for the same
    period (the candidate leaves the wrong value as it is; it is pre-existing
    and tracked). It is refused when the candidate introduces the output with
    the wrong value (main has none) or changes it to another value that still
    differs: a candidate that touches a known-wrong value must be the fix,
    and a fix removes the difference.
    """

    if not difference.base_has_output:
        return Unexplained(
            "known-wrong-not-licence",
            "the candidate introduces an output that a finding records as wrong",
        )
    if difference.base_ours is None or not difference.tolerance.close(
        difference.ours, difference.base_ours
    ):
        return Unexplained(
            "known-wrong-not-licence",
            f"the candidate changes the value from {difference.base_ours!r} to "
            f"{difference.ours!r} and it still differs from the counterpart",
        )
    return None


# --------------------------------------------------------------------------
# Provenance: merged before the candidate, by a different author
# --------------------------------------------------------------------------

#: The rules-repository file that pins the axiom-mappings commit a signing
#: run reads findings from (proposed; see docs/oracle-unexplained-gate.md).
FINDINGS_PIN_FILE: Final = ".axiom/oracle-findings.toml"
#: Where axiom-mappings keeps the US findings: its data ships inside the package
#: (``axiom_mappings/data/<country>/``), not at the repository root.
FINDINGS_PATH: Final = "axiom_mappings/data/us/findings.yaml"
PROTECTED_MAIN_REF: Final = "origin/main"

#: Committer identities that a hosting platform writes on merges made in its
#: web interface. They name no author, so they never count as one.
PLATFORM_IDENTITIES: Final = frozenset({"noreply@github.com"})

_NOREPLY = re.compile(r"[0-9]+\+(?P<login>[^@]+)@users\.noreply\.github\.com")


def normalize_identity(email: str) -> str | None:
    """A git e-mail as an author identity: lower case, GitHub's numbered
    no-reply form folded to the login form; ``None`` for a platform identity
    or an empty value."""

    text = str(email or "").strip().lower()
    match = _NOREPLY.fullmatch(text)
    if match:
        text = f"{match['login']}@users.noreply.github.com"
    if not text or text in PLATFORM_IDENTITIES:
        return None
    return text


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (_dt.date, _dt.datetime)):
        return value.isoformat()
    return value


def finding_key(finding: Mapping[str, Any]) -> str:
    """The identity of one finding entry *in its exact form*: the SHA-256 of
    its canonical JSON. Editing an entry (wider bounds, another issue) makes
    a new key, so the edit counts as a new finding by the editor."""

    text = json.dumps(_canonical(finding), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FindingOrigin:
    """The axiom-mappings commit that introduced one finding in its exact form.

    ``commit`` is on the first-parent history of the pinned commit.
    ``identities`` are the normalized author and committer e-mails of that
    commit and, when it is a merge, of every commit it brought in that
    touched the findings file.
    """

    commit: str
    identities: frozenset[str]


@dataclass(frozen=True)
class FindingsProvenance:
    """Where the findings a run reads came from.

    ``pin`` is the axiom-mappings commit the findings were read at;
    ``pin_on_protected_main`` is ``True`` when it is an ancestor of the
    protected main ref of the local clone, ``False`` when it is not and
    ``None`` when that could not be decided; ``origins`` maps
    ``finding_key`` to its ``FindingOrigin``.
    """

    pin: str
    pin_on_protected_main: bool | None
    origins: Mapping[str, FindingOrigin]


@dataclass(frozen=True)
class CandidateIdentity:
    """The candidate side of the provenance rule.

    ``base_findings_pin`` is the axiom-mappings commit that the rules
    repository pins at the candidate's *base* revision (``None``: no pin).
    ``identities`` are the normalized author and committer e-mails of the
    candidate's commits (base..head) plus any actor the caller adds (for
    example the encode run's git identity).
    """

    base_findings_pin: str | None
    identities: frozenset[str]


def provenance_problem(
    finding: Mapping[str, Any],
    provenance: FindingsProvenance,
    candidate: CandidateIdentity,
) -> Unexplained | None:
    """Owner decision B1: a finding explains a difference only if it was
    merged BEFORE the candidate and by a DIFFERENT author.

    * merged before: the findings were read at the axiom-mappings commit that
      the rules repository pins at the candidate's base revision, and that
      commit is on axiom-mappings' protected main. A finding that only the
      candidate's own pin bump brings in, or that sits on a branch, does not
      count.
    * different author: no identity of the commit that introduced the finding
      in its exact form is an identity of the candidate.

    Every unknown fails closed.
    """

    if candidate.base_findings_pin is None or provenance.pin != (
        candidate.base_findings_pin
    ):
        return Unexplained(
            "finding-not-merged-before-candidate",
            f"findings read at {provenance.pin[:12] or '-'}; the candidate's base "
            f"pins {(candidate.base_findings_pin or 'nothing')[:12]}",
        )
    if provenance.pin_on_protected_main is not True:
        state = "unknown" if provenance.pin_on_protected_main is None else "no"
        return Unexplained(
            "finding-not-on-protected-main",
            f"pinned commit {provenance.pin[:12]} on protected main: {state}",
        )
    origin = provenance.origins.get(finding_key(finding))
    finding_authors = {
        normalized
        for identity in (origin.identities if origin is not None else ())
        if (normalized := normalize_identity(identity))
    }
    if origin is None or not finding_authors:
        return Unexplained(
            "finding-provenance-unknown",
            "no introducing commit with an author identity for this exact entry",
        )
    candidate_authors = {
        normalized
        for identity in candidate.identities
        if (normalized := normalize_identity(identity))
    }
    if not candidate_authors:
        return Unexplained(
            "candidate-author-unknown", "the candidate has no author identity"
        )
    shared = finding_authors & candidate_authors
    if shared:
        return Unexplained(
            "finding-same-author",
            f"finding introduced in {origin.commit[:12]} by an author of the "
            f"candidate ({', '.join(sorted(shared))})",
        )
    return None


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=False
    )


def _commit_identities(repo: Path, rev_range: str, path: str | None) -> set[str]:
    args = ["log", "--format=%ae%x00%ce", rev_range]
    if path is not None:
        args += ["--", path]
    result = _git(repo, *args)
    if result.returncode != 0:
        raise ValueError(f"git log {rev_range} failed")
    identities: set[str] = set()
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        for email in line.split("\0"):
            normalized = normalize_identity(email)
            if normalized:
                identities.add(normalized)
    return identities


def _findings_at(repo: Path, commit: str, path: str) -> list[Mapping[str, Any]]:
    shown = _git(repo, "show", f"{commit}:{path}")
    if shown.returncode != 0:
        return []
    payload = yaml.safe_load(shown.stdout) or {}
    entries = payload.get("findings") if isinstance(payload, Mapping) else None
    return [entry for entry in entries or [] if isinstance(entry, Mapping)]


def read_findings_provenance(
    mappings_repo: Path,
    pin: str,
    *,
    path: str = FINDINGS_PATH,
    protected_ref: str = PROTECTED_MAIN_REF,
) -> tuple[list[Mapping[str, Any]], FindingsProvenance]:
    """Read the findings at ``pin`` and where each came from, from a local
    axiom-mappings clone only (no network).

    The first-parent history of ``pin`` that touched ``path`` is replayed from
    the oldest commit: an entry's origin is the commit since which its exact
    form has been in the file without a break. For a merge commit, the
    identities of the merged commits that touched the file are added, so a
    merger does not hide the author.
    """

    resolved = _git(mappings_repo, "rev-parse", "--verify", f"{pin}^{{commit}}")
    if resolved.returncode != 0:
        raise ValueError(f"unknown axiom-mappings commit {pin!r}")
    pin = resolved.stdout.decode().strip()
    ancestor = _git(mappings_repo, "merge-base", "--is-ancestor", pin, protected_ref)
    on_main = {0: True, 1: False}.get(ancestor.returncode)
    listed = _git(
        mappings_repo, "rev-list", "--first-parent", "--reverse", pin, "--", path
    )
    if listed.returncode != 0:
        raise ValueError(f"git rev-list {pin} failed")
    origins: dict[str, FindingOrigin] = {}
    for commit in listed.stdout.decode().split():
        parents = _git(mappings_repo, "rev-list", "--parents", "-n", "1", commit)
        parent_ids = parents.stdout.decode().split()[1:]
        identities = _commit_identities(mappings_repo, f"{commit}^!", None)
        if len(parent_ids) > 1:
            identities |= _commit_identities(
                mappings_repo, f"{parent_ids[0]}..{commit}", path
            )
        current: dict[str, FindingOrigin] = {}
        for entry in _findings_at(mappings_repo, commit, path):
            key = finding_key(entry)
            current[key] = origins.get(key) or FindingOrigin(
                commit, frozenset(identities)
            )
        origins = current
    findings = _findings_at(mappings_repo, pin, path)
    return findings, FindingsProvenance(pin, on_main, origins)


def findings_pin_at(rules_repo: Path, rev: str) -> str | None:
    """The ``axiom_mappings_commit`` that ``FINDINGS_PIN_FILE`` names at ``rev``
    of the rules repository (read as a git object); ``None`` without one."""

    shown = _git(rules_repo, "show", f"{rev}:{FINDINGS_PIN_FILE}")
    if shown.returncode != 0:
        return None
    try:
        document = tomllib.loads(shown.stdout.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return None
    commit = document.get("axiom_mappings_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return None
    return commit


def candidate_identity(
    rules_repo: Path, base: str, head: str, *, actors: Iterable[str] = ()
) -> CandidateIdentity:
    """The candidate's identities from a local rules-repository clone: the
    findings pin at ``base`` and the author and committer e-mails of
    ``base..head``, plus ``actors``."""

    identities = _commit_identities(rules_repo, f"{base}..{head}", None)
    identities |= {
        normalized for actor in actors if (normalized := normalize_identity(actor))
    }
    return CandidateIdentity(findings_pin_at(rules_repo, base), frozenset(identities))


# --------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------


def disposition(
    difference: ObservedDifference,
    findings: Iterable[Mapping[str, Any]],
    *,
    counterpart_registry: Mapping[str, Counterpart],
    provenance: FindingsProvenance,
    candidate: CandidateIdentity,
    taxonomy_causes: Iterable[str] = KNOWN_CAUSES,
    issue_states: Mapping[str, str] | None = None,
) -> Decision:
    """``Explained(finding)`` or ``Unexplained(reason)`` for one difference.

    ``provenance`` and ``candidate`` are required: without them no finding
    can be shown to be merged before the candidate by another author.
    """

    counterpart = counterpart_registry.get(difference.counterpart)
    if counterpart is None:
        return Unexplained("counterpart-unknown", difference.counterpart)
    matching = [
        finding
        for finding in findings
        if isinstance(finding, Mapping)
        and finding_identity_matches(difference, finding, counterpart)
    ]
    if not matching:
        return Unexplained(
            "no-finding",
            f"no finding for {difference.legal_id or difference.program} / "
            f"{difference.variable} / {counterpart.mappings_counterpart}",
        )
    if len(matching) > 1:
        return Unexplained("identity-ambiguous", f"{len(matching)} findings match")
    finding = matching[0]
    problem = provenance_problem(finding, provenance, candidate)
    if problem is not None:
        return problem
    cause = str(finding.get("cause") or "").strip()
    causes = frozenset(taxonomy_causes)
    if not cause or cause == UNCLASSIFIED:
        return Unexplained("cause-unclassified", "investigate and classify the finding")
    if cause not in causes:
        return Unexplained("cause-unknown", f"{cause!r} is not a taxonomy cause")
    if cause not in EVIDENCE_RULES:
        return Unexplained("cause-without-evidence-rule", cause)
    problem = evidence_problem(difference, finding, counterpart, issue_states)
    if problem is None:
        problem = bounds_problem(difference, finding)
    if problem is None and cause == "axiom-encoding-wrong":
        problem = licence_problem(difference)
    if problem is not None:
        return problem
    note = (
        "pre-existing wrong value, unchanged by the candidate"
        if cause == "axiom-encoding-wrong"
        else ""
    )
    return Explained(finding, note)


def stale_findings(
    findings: Iterable[Mapping[str, Any]],
    comparisons: Iterable[Comparison],
    *,
    counterpart_registry: Mapping[str, Counterpart],
    issue_states: Mapping[str, str] | None = None,
) -> list[tuple[Mapping[str, Any], str]]:
    """Findings that no longer match what is observed (the other ratchet).

    A classified finding is stale when a comparison with its identity ran
    inside its period and version window and agreed (the difference
    disappeared), when its linked issue is closed, or when the counterpart
    version reached its ``fixed_in``. A stale finding must be removed. It
    never refuses the candidate that made it stale (the fix lands first, the
    record follows); axiom-mappings' validator refuses the stale entry.
    """

    stale: list[tuple[Mapping[str, Any], str]] = []
    comparisons = list(comparisons)
    for finding in findings:
        if not isinstance(finding, Mapping) or finding.get("cause") in (
            None,
            "",
            UNCLASSIFIED,
        ):
            continue
        issue = str(finding.get("issue") or "")
        if (issue_states or {}).get(issue) == "closed":
            stale.append((finding, f"issue closed: {issue}"))
            continue
        observed = _evidence(finding).get("observed")
        observed = observed if isinstance(observed, Mapping) else {}
        for comparison in comparisons:
            counterpart = counterpart_registry.get(comparison.counterpart)
            if counterpart is None:
                continue
            probe = _ComparisonProbe(comparison)
            if not finding_identity_matches(probe, finding, counterpart):  # type: ignore[arg-type]
                continue
            version = parse_version(comparison.counterpart_version)
            fixed = (
                parse_version(observed.get("fixed_in"))
                if observed.get("fixed_in")
                else None
            )
            if fixed is not None and version is not None and version >= fixed:
                stale.append(
                    (
                        finding,
                        f"counterpart {comparison.counterpart_version} reached fixed_in",
                    )
                )
                break
            start, end = period_interval(comparison.period)
            low, high = _iso(observed.get("from")), _iso(observed.get("to"))
            inside = not ((low and start < low) or (high and end > high))
            if comparison.agreed and inside:
                stale.append(
                    (
                        finding,
                        f"agrees for {comparison.period} at {comparison.counterpart_version}",
                    )
                )
                break
    return stale


@dataclass(frozen=True)
class _ComparisonProbe:
    comparison: Comparison

    @property
    def legal_id(self) -> str | None:
        return self.comparison.legal_id

    @property
    def program(self) -> str | None:
        return self.comparison.program

    @property
    def variable(self) -> str:
        return self.comparison.variable

    @property
    def kind(self) -> str:
        return self.comparison.kind


# --------------------------------------------------------------------------
# Typed checks
# --------------------------------------------------------------------------

GATE_COUNTERPARTS = ("policyengine-us",)


def check_id(counterpart: str, name: str) -> str:
    return f"oracle:{counterpart}/{name}"


#: Specified, not declared. ``oracle:<counterpart>/finding-stale`` must be
#: advisory (refusing would deadlock the fix that made the finding stale), and
#: ``tests/test_check_enforcement.py`` pins exactly one advisory check today.
#: Declaring it is an owner decision; until then stale findings go to the PR or
#: train body through ``stale_report_lines`` and never into an issue list (an
#: undeclared check id would block).
FINDING_STALE_SPEC: Mapping[str, str] = {
    "title": "A recorded finding no longer matches what is observed",
    "requires": (
        "Each classified finding still describes an observed difference: its issue "
        "is open, the counterpart has not reached its fixed_in, and the outputs "
        "still disagree inside its period."
    ),
    "why": (
        "A finding that outlives its difference can later explain a new, different "
        "difference; findings must shrink as differences close."
    ),
    "fix": (
        "Remove or update the finding in axiom-mappings findings.yaml in a follow-up "
        "pull request; name it in the train body. The landing that closed the "
        "difference is not refused for it."
    ),
    "cause": "validator",
    "gate": "ci",
    "severity": "minor",
    "enforcement": "advisory",
}


def register_checks(declare: Any) -> None:
    """Declare the oracle gate's checks (``checks.CHECK_MODULES`` imports this)."""

    site = "axiom_encode/oracle_findings.py:gate_issues"
    for counterpart in GATE_COUNTERPARTS:
        declare(
            check_id(counterpart, "unexplained-difference"),
            title=f"Output disagrees with {counterpart} and no finding explains it",
            requires=(
                "Every comparable output agrees with the counterpart, or a classified "
                "finding at the pinned axiom-mappings release explains the difference "
                "(same output, real cause, evidence link, values and period inside)."
            ),
            why=(
                "An unexplained difference means one side is wrong and nobody knows "
                "which; the landing would serve a number nobody can defend."
            ),
            fix=(
                "Read the law for the period. If the encoding is wrong, fix the rule "
                "and re-validate. If the counterpart is wrong or behind, file an issue "
                "in its repository and record a finding that links it, with the two "
                "values and the period, in axiom-mappings (reviewed by someone other "
                "than this candidate's author). Do not change a correct rule to match "
                "the counterpart."
            ),
            cause="encoder_output",
            gate="oracle",
            site=site,
        )
        declare(
            check_id(counterpart, "runtime-unavailable"),
            title=f"{counterpart} could not run for a comparable output",
            requires=(
                "The pinned counterpart runtime runs and returns a value for every "
                "output that the registry marks comparable."
            ),
            why=(
                "A comparable output that was not compared must not pass silently: "
                "without the comparison, an unexplained difference cannot be excluded."
            ),
            fix=(
                "Check the pinned counterpart runtime (version, install, adapter) and "
                "retry the validation without changing the RuleSpec. The candidate is "
                "not at fault."
            ),
            cause="infra",
            gate="oracle",
            site=site,
        )


def gate_issues(
    decisions: Sequence[tuple[ObservedDifference, Decision]],
    *,
    unavailable: Sequence[tuple[str, str, str]] = (),
) -> list[Any]:
    """Typed, blocking issues for the gate: one per unexplained difference and
    one per comparable output that could not be compared
    (``(counterpart, legal id or program, reason)``)."""

    from axiom_encode.checks import IssueSubject, ValidationIssue

    issues: list[Any] = []
    for difference, decision in decisions:
        if not isinstance(decision, Unexplained):
            continue
        who = difference.legal_id or difference.program
        issues.append(
            ValidationIssue(
                f"[oracle:{difference.counterpart}] {who} -> {difference.variable} "
                f"({difference.period}): ours {difference.ours!r}, "
                f"{difference.counterpart} {difference.theirs!r}; unexplained "
                f"({decision.reason}: {decision.detail})",
                check=check_id(difference.counterpart, "unexplained-difference"),
                subject=IssueSubject(
                    rule=difference.legal_id, field=difference.variable
                ),
                expected=difference.theirs,
                found=difference.ours,
                evidence=f"{decision.reason}; counterpart {difference.counterpart_version}",
            )
        )
    for counterpart, who, reason in unavailable:
        issues.append(
            ValidationIssue(
                f"[oracle:{counterpart}] {who}: comparable but not compared ({reason})",
                check=check_id(counterpart, "runtime-unavailable"),
                subject=IssueSubject(rule=who),
                evidence=reason,
            )
        )
    return issues


# --------------------------------------------------------------------------
# Mode (owner decision B2, 2026-12-02): report-only for one train first
# --------------------------------------------------------------------------

MODE_OFF: Final = "off"
MODE_REPORT: Final = "report"
MODE_REFUSE: Final = "refuse"
MODES: Final = (MODE_OFF, MODE_REPORT, MODE_REFUSE)

#: The gate's mode, read when the gate runs. Shipped as ``report``: the gate
#: computes every decision and records it, and refuses nothing. There is no
#: environment variable and no flag: moving to ``refuse`` after one train is a
#: reviewed one-line change here (same pattern as the stating-text checks).
ORACLE_GATE_MODE: Final[str] = MODE_REPORT

#: Bounds for the report-mode record (it goes to the CI result and the PR or
#: train body, never into an issue list).
MAX_REPORT_RECORDS: Final = 200
MAX_REPORT_BYTES: Final = 256 * 1024
MAX_REPORT_MESSAGE_CHARS: Final = 2000


def gate_mode() -> str:
    """The current mode; a value outside ``MODES`` raises, so a typo never
    silently changes a verdict."""

    mode = globals()["ORACLE_GATE_MODE"]
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"ORACLE_GATE_MODE must be one of {MODES}, not {mode!r}")
    return mode


@dataclass(frozen=True)
class GateOutcome:
    """What the gate hands its caller.

    ``blocking`` is the only part a caller may add to an issue list, a retry
    feedback or a reviewer input; it is empty unless the mode is ``refuse``.
    ``report`` holds bounded ``validation-issue/v2`` records for the CI result
    and the PR or train body; ``truncated`` counts, per check, the records
    left out.
    """

    mode: str
    blocking: tuple[Any, ...]
    report: tuple[dict[str, Any], ...]
    truncated: Mapping[str, int]


def bounded_report(
    issues: Iterable[Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """At most ``MAX_REPORT_RECORDS`` records and ``MAX_REPORT_BYTES`` of
    JSON, each message cut at ``MAX_REPORT_MESSAGE_CHARS``."""

    from axiom_encode.checks import issue_record

    records: list[dict[str, Any]] = []
    truncated: dict[str, int] = {}
    size = 2
    for issue in issues:
        record = issue_record(
            issue, gate="oracle", message_limit=MAX_REPORT_MESSAGE_CHARS
        )
        record_size = len(json.dumps(record, sort_keys=True).encode("utf-8")) + 2
        if len(records) >= MAX_REPORT_RECORDS or size + record_size > MAX_REPORT_BYTES:
            check = str(getattr(issue, "check", "") or "")
            truncated[check] = truncated.get(check, 0) + 1
            continue
        records.append(record)
        size += record_size
    return records, truncated


def gate_outcome(
    decisions: Sequence[tuple[ObservedDifference, Decision]],
    *,
    unavailable: Sequence[tuple[str, str, str]] = (),
) -> GateOutcome:
    """Route ``gate_issues`` by ``gate_mode()``.

    ``off``: nothing. ``report``: no blocking issue, every issue in the bounded
    report. ``refuse``: every issue blocking, nothing in the report. The
    decisions themselves do not depend on the mode.
    """

    mode = gate_mode()
    if mode == MODE_OFF:
        return GateOutcome(mode, (), (), {})
    issues = gate_issues(decisions, unavailable=unavailable)
    if mode == MODE_REFUSE:
        return GateOutcome(mode, tuple(issues), (), {})
    records, truncated = bounded_report(issues)
    return GateOutcome(mode, (), tuple(records), truncated)


def stale_report_lines(
    stale: Sequence[tuple[str, Mapping[str, Any], str]],
) -> list[str]:
    """Follow-up lines for the PR or train body, one per stale finding
    (``(counterpart, finding, reason)``). They refuse nothing."""

    return [
        f"[oracle:{counterpart}/finding-stale] remove or update "
        f"{finding.get('program')} / {finding.get('variable')} in axiom-mappings: {reason}"
        for counterpart, finding, reason in stale
    ]


# --------------------------------------------------------------------------
# Drafts: issue text and finding entries
# --------------------------------------------------------------------------


class PrivateDataError(ValueError):
    """A draft input holds a local path, an e-mail address or a microdata row."""


_PRIVATE_PATTERNS = (
    (
        "local path",
        re.compile(
            r"(?:/Users/|/home/|/private/|/tmp/|/var/folders/|[A-Za-z]:\\\\|~/)"
        ),
    ),
    ("e-mail address", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    (
        "microdata row",
        re.compile(
            r"\b(?:household_id|person_id|tax_unit_id|spm_unit_id|recid|serialno|h_seq)\b",
            re.I,
        ),
    ),
)


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def private_data_problems(value: Any) -> list[str]:
    """Kinds of private data found in any string of ``value`` (keys included)."""

    found = []
    for text in _strings(value):
        for label, pattern in _PRIVATE_PATTERNS:
            if pattern.search(text):
                found.append(label)
    return sorted(set(found))


def _number_text(value: Value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return repr(value)
    return f"{value:,.10g}"


@dataclass(frozen=True)
class IssueDraft:
    repository: str
    title: str
    body: str
    duplicate_search: tuple[str, ...]


def duplicate_search_queries(
    difference: ObservedDifference, citation: str
) -> tuple[str, ...]:
    """Searches to run, read-only, before filing (spec).

    Run each as ``gh search issues <query> --repo <repository> --state all``
    and read every hit, open or closed, before filing. The queries are the
    full parameter path or variable (cell removed), its last two path
    segments, the rule name, and the legal citation. A hit on the same path
    and period is a duplicate: link it in the finding instead of filing.
    """

    variable = re.sub(r"\[[^\]]*\]", "", difference.variable)
    parts = variable.split(".")
    queries = [variable]
    if len(parts) >= 2:
        queries.append(".".join(parts[-2:]))
    if difference.legal_id and "#" in difference.legal_id:
        queries.append(difference.legal_id.rpartition("#")[2])
    queries.append(citation)
    return tuple(dict.fromkeys(q for q in queries if q))


def reproduction(
    difference: ObservedDifference, household: Mapping[str, Any] | None
) -> str:
    """A minimal PolicyEngine-US reproduction: a parameter read or a household."""

    year = period_interval(difference.period)[0][:4]
    if difference.kind == "parameter":
        path = re.sub(r"\[[^\]]*\]", "", difference.variable)
        return (
            "```python\n"
            "from policyengine_us import CountrySystem\n\n"
            "parameters = CountrySystem().parameters\n"
            f'print(parameters.{path}("{period_interval(difference.period)[0]}"))\n'
            "```"
        )
    if household is None:
        raise ValueError("a variable difference needs a minimal household")
    return (
        "```python\n"
        "from policyengine_us import Simulation\n\n"
        f"situation = {json.dumps(household, indent=2, sort_keys=True)}\n"
        f'print(Simulation(situation=situation).calculate("{difference.variable}", {year}))\n'
        "```"
    )


def counterpart_issue_draft(
    difference: ObservedDifference,
    *,
    citation: str,
    law_summary: str,
    law_url: str,
    counterpart_registry: Mapping[str, Counterpart],
    household: Mapping[str, Any] | None = None,
) -> IssueDraft:
    """Ready-to-file text for case 2 (the counterpart is wrong or behind).

    Neutral and quantitative: what the law says, what the counterpart
    returns, for which period and version, and how to reproduce it. Nothing
    is posted. Raises ``PrivateDataError`` when any input holds a local path,
    an e-mail address or a microdata row identifier.
    """

    counterpart = counterpart_registry[difference.counterpart]
    if counterpart.repository is None:
        raise ValueError(
            f"{counterpart.key} has no repository: record a dashboard entry"
        )
    inputs = {
        "citation": citation,
        "law_summary": law_summary,
        "law_url": law_url,
        "household": household,
        "variable": difference.variable,
        "legal_id": difference.legal_id,
    }
    problems = private_data_problems(inputs)
    if problems:
        raise PrivateDataError(", ".join(problems))
    start, end = period_interval(difference.period)
    title = (
        f"{difference.variable}: "
        f"{_number_text(difference.theirs)} for {difference.period}, "
        f"{citation} gives {_number_text(difference.ours)}"
    )
    body = "\n".join(
        [
            "## What differs",
            "",
            f"For {start} to {end}, `{difference.variable}` returns "
            f"{_number_text(difference.theirs)} in policyengine-us "
            f"{difference.counterpart_version}. {citation} gives "
            f"{_number_text(difference.ours)} for that period.",
            "",
            "## The law",
            "",
            law_summary.strip(),
            "",
            f"Source: {law_url}",
            "",
            "## Reproduce",
            "",
            reproduction(difference, household),
            "",
            "## Comparison",
            "",
            "| | Value |",
            "| --- | --- |",
            f"| {citation} | {_number_text(difference.ours)} |",
            f"| policyengine-us {difference.counterpart_version} | {_number_text(difference.theirs)} |",
            "",
            "Found by comparing the Axiom encoding of this provision with PolicyEngine-US.",
        ]
    )
    if private_data_problems(body):
        raise PrivateDataError("the rendered body holds private data")
    return IssueDraft(
        repository=counterpart.repository,
        title=title,
        body=body,
        duplicate_search=duplicate_search_queries(difference, citation),
    )


def draft_finding_entry(
    difference: ObservedDifference,
    *,
    cause: str,
    note: str,
    report: str,
    counterpart_registry: Mapping[str, Counterpart],
    program: str | None = None,
    issue: str | None = None,
    dashboard_record: str | None = None,
    period_from: str | None = None,
    period_to: str | None = None,
) -> dict[str, Any]:
    """A ``findings.yaml`` entry (axiom-mappings ``findings.schema.json`` item)."""

    counterpart = counterpart_registry[difference.counterpart]
    observed: dict[str, Any] = {
        "axiom": difference.ours,
        "counterpart": difference.theirs,
        "from": period_from or period_interval(difference.period)[0],
        "to": period_to,
        "counterpart_versions": {"from": difference.counterpart_version},
    }
    evidence: dict[str, Any] = {"report": report, "observed": observed}
    if difference.legal_id:
        evidence["axiom_ids"] = [difference.legal_id]
    if counterpart.mappings_counterpart == "other":
        evidence["counterpart_id"] = counterpart.key
    if dashboard_record:
        evidence["dashboard_record"] = dashboard_record
    entry: dict[str, Any] = {
        "program": program
        or difference.program
        or legal_id_jurisdiction(difference.legal_id or ""),
        "variable": difference.variable,
        "counterpart": counterpart.mappings_counterpart,
        "cause": cause,
        "kind": difference.kind,
        "note": note,
        "evidence": evidence,
    }
    if issue:
        entry["issue"] = issue
    problems = private_data_problems(entry)
    if problems:
        raise PrivateDataError(", ".join(problems))
    return entry


def finding_record(entry: Mapping[str, Any], *, map_release: str) -> dict[str, Any]:
    """The same finding as the record a consumer emits (``finding.schema.json``).

    The two axiom-mappings schemas cannot hold one object: ``finding.schema.json``
    requires ``map_release`` and ``evidence.report``, and the findings file's
    item schema forbids ``map_release``. So the record is derived.
    """

    record = {
        key: entry[key]
        for key in ("program", "counterpart", "variable", "cause", "issue", "note")
        if key in entry
    }
    ids = finding_axiom_ids(entry)
    if ids:
        record["axiom"] = ids[0]
    record["map_release"] = map_release
    record["evidence"] = dict(entry.get("evidence") or {"report": "unknown"})
    return record
