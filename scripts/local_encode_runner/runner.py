"""Local, serial, subscription-only bulk encode runner.

One citation at a time through the installed trusted signing supervisor, on the
Codex ChatGPT subscription. No signing, no --apply, no telemetry sync, no GitHub
writes. Standard library only. Python 3.11+.

    python3.11 -I runner.py --config config.toml            # run
    python3.11 -I runner.py --config config.toml --dry-run  # print commands only

See README.md for outcomes, stop and resume.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

if sys.version_info < (3, 11):  # tomllib
    sys.exit("runner.py needs Python 3.11 or newer")

import tomllib

RUNNER_VERSION = "1.2.0"
ATTEMPT_SCHEMA = "axiom-encode-bulk/attempt/v1"
SUMMARY_SCHEMA = "axiom-encode-bulk/summary/v1"

BARE_RUNTIME = "/opt/axiom-verification"
RUNTIME_NAME_RX = re.compile(r"axiom-verification-(\d+\.\d+\.\d+)([-.\w]*)")
CITATION_RX = re.compile(r"[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)+")
MODEL_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
RUN_NAME_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# The only names the child process may see.
BASE_ENV_NAMES = ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "PATH")
# Extra names are allowed only with this prefix (reviewer routing, no secrets).
EXTRA_ENV_PREFIX = "AXIOM_ENCODE_REVIEWER_"
FORBIDDEN_ARG_PREFIXES = ("--apply", "--sync", "--sign", "--push", "--publish", "--dispatch")
# Every argument that starts with "-" must be one of these. Nothing else can reach the supervisor.
ALLOWED_FLAGS = frozenset({
    "--trusted-signing-roots", "--trusted-codex-cli-config", "--codex-subscription-auth", "--codex-auth-outbox",
    "--trusted-python-runtime-root", "--trusted-python-import-root", "--trusted-python-package-root", "--",
    "--backend", "--model", "--escalation-model", "--no-escalation", "--require-complete-source-unit", "--no-sync",
    "--corpus-path", "--axiom-rules-engine-path", "--axiom-rules-engine-ref", "--policy-repo-path", "--output",
    "--db", "--emit-final-rejected-candidate", "--review-findings", "--required-import-rulespec-path", "--help",
})

# Outcomes.
CLEAN = "clean_candidate"
REFUSED = "refused"
INFRA = "infra_error"
TIMEOUT = "timeout"
RATE_LIMITED = "rate_limited"
UNKNOWN = "unknown"
# Validated module with `status: deferred`, `rules: []` and so no companion tests, or a
# validated deferral-only module (encode status `standalone_deferred_only`).
# Terminal, never counted as a clean candidate.
DEFERRED = "deferred_module"
# `outcome.status` of a validated deferral-only encode without apply
# (axiom_encode.harness.non_computational.DEFERRED_ONLY_STATUS). A tuple, not an outcome name.
DEFERRED_ONLY_STATUSES = ("standalone_deferred_only",)
# A gate-clean module that proves the unit encodes nothing (encode status
# `standalone_non_computational`, exit 1 because it is not a pass). Terminal, never clean.
NON_COMPUTATIONAL = "non_computational"
NON_COMPUTATIONAL_STATUSES = ("standalone_non_computational",)
INTERRUPTED = "interrupted"
# The encoder's pre-encode gate stopped the unit before any model call: its page has more text around the
# unit than the input may hold. Terminal for the unit, uses no attempt; it waits for a page split.
CONTEXT_INCOMPLETE = "context_incomplete"
# A RuleSpec module in the policy repo already cites the unit's exact corpus citation path.
# Terminal for the unit, no encoder call. A person decides if the main module covers the block.
CITED = "already_cited_on_main"
MODEL_OUTCOMES = (REFUSED, TIMEOUT, UNKNOWN)  # these use the per-unit attempt budget
INFRA_GAVE_UP = "infra_gave_up"
# A note record (attempt 0, no encoder call): --review-retry was on, the unit's clean candidate has the
# review verdict "no", and the runner did not start a reviewer-feedback retry. The record says why.
REVIEW_NOTE = "review_retry_not_run"
NOTE_OUTCOMES = (CITED, REVIEW_NOTE)  # records in results.jsonl that are not attempts
NO_RESULT_OUTCOMES = (INFRA, RATE_LIMITED, INTERRUPTED)  # an attempt that must be repeated
# Result of a reviewer-feedback retry attempt (row field `review_retry_result`).
REVIEW_REPLACED = "review_retry_replaced"
REVIEW_NOT_BETTER = "review_retry_not_better"

# From the stage 2 A/B supervisor (CODEX_PATTERNS). First match wins.
INFRA_PATTERNS = [
    (re.compile(r"rate.?limit|usage limit|Too Many Requests|\b429\b|quota|You've hit your", re.I), "rate_limit"),
    (re.compile(r"\b401\b|Unauthorized|not logged in|login required|token (has )?expired|refresh token", re.I),
     "auth"),
    (re.compile(r"nodename nor servname|failed to lookup address|Network is unreachable|waiting for network"
                r"|Connection refused|error sending request|connection reset|stream disconnected", re.I), "network"),
]

# --------------------------------------------------------------------------- feedback retry constants
# Finding ids. A typed finding = its check id from the encoder's check registry. An untyped finding =
# "untyped:" + the encoder's own message class (classify_validation_issue: a named class, or the
# first six word tokens of the message; this is the encoder's key, the runner does not shorten it).
DEFAULT_FEEDBACK_ALLOW = [
    "complete-source-unit:tests/negative-clamp-unwitnessed",
    "complete-source-unit:tests/output-unasserted",
    "compile:rules-engine/failed",
    "untyped:fixture_execution",
    "tests:period/before-start",  # was untyped:fixture_execution
    "untyped:test_case_output_is_not_a",
    "untyped:test_case_input_invalid_input_does",
]
DEFAULT_FEEDBACK_DENY = [
    "complete-source-unit:source-explicit-conditions/gates-collapsed",
    "complete-source-unit:numeric-recall/value-unnamed",
    "untyped:source_numeric_value_appears_time_s",
]
FEEDBACK_FILE_NAME = "automatic-validator-feedback.txt"
# Fixed text. No double quotes: the encoder treats every double-quoted phrase of a findings file
# as a protected proof excerpt.
FEEDBACK_HEADER = (
    "AUTOMATIC VALIDATOR OUTPUT. NOT A HUMAN REVIEW.\n"
    "This file was made mechanically by the bulk encode runner. It holds only (1) the unedited messages of the\n"
    "axiom-encode validator for a previous rejected attempt on the same source unit and (2) the fix text of the\n"
    "validator check registry for each failed check. No person wrote, selected or reviewed this text.\n"
)
FEEDBACK_MESSAGES_TITLE = "Validator messages from the previous attempt:"
FEEDBACK_FIXES_TITLE = "Check registry fix text:"
REGISTRY_RELATIVE_PATH = "python/lib/python3.13/site-packages/axiom_encode/data/check_registry.json"

# --------------------------------------------------------------------------- review retry constants
REVIEW_FEEDBACK_FILE_NAME = "automatic-reviewer-feedback.txt"
# Fixed text; only the attempt number changes. No double quotes (see FEEDBACK_HEADER).
REVIEW_FEEDBACK_HEADER = (
    "AUTOMATIC COPY OF INDEPENDENT REVIEWER FINDINGS. NOT A HUMAN REVIEW.\n"
    "This file was made mechanically by the bulk encode runner. It holds only the unedited critical and important\n"
    "findings that the automatic axiom-encode reviewers (model reviewers) that did not pass recorded for attempt\n"
    "{attempt} on the same source unit. Findings that a reviewer marked [non-blocking] are left out. No person wrote,\n"
    "selected, edited or checked this text. Each paragraph below is one finding.\n"
)
NON_BLOCKING_PREFIX = "[non-blocking]"
REVIEW_ISSUE_KEYS = ("critical_issues", "important_issues")

# Readable names for the encoder's untyped message classes that are a six-token message prefix.
UNTYPED_CLASS_LABELS = {
    "source_numeric_value_appears_time_s": "source-numeric-occurrence-unnamed",
    "test_case_output_is_not_a": "test-case-output-not-in-module",
    "test_case_input_invalid_input_does": "test-case-input-does-not-resolve",
}

EXIT_OK = 0
EXIT_REFUSED_START = 2
EXIT_AUTH = 3
EXIT_LOCK = 4
EXIT_STOPPED = 10
EXIT_ABORTED = 20
EXIT_INTERRUPTED = 130


class StartRefused(Exception):
    def __init__(self, message: str, code: int = EXIT_REFUSED_START):
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------------- helpers
def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def local_now() -> str:
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def slugify(citation: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", citation.lower()).strip("-")


def git_head(path: Path) -> str | None:
    try:
        r = subprocess.run(["/usr/bin/git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                           timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", out) else None


def git_status_lines(path: Path) -> list[str] | None:
    """Changed and untracked paths of a git checkout. None = not a git checkout or git failed."""
    try:
        r = subprocess.run(["/usr/bin/git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"],
                           capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [line for line in r.stdout.splitlines() if line.strip()]


def category_label(key: str) -> str:
    """Stable readable name of a finding category key (`<gate>:<class>`). The key stays the group id."""
    gate, sep, cls = key.partition(":")
    if not sep or gate == "untyped" or "/" in cls:
        return key
    if cls in UNTYPED_CLASS_LABELS:
        return f"{gate}:untyped/{UNTYPED_CLASS_LABELS[cls]}"
    if len(cls.split("_")) >= 6:  # an unknown six-token message prefix: mark it as a prefix
        return f"{gate}:untyped/{cls.replace('_', '-')}..."
    return key


# --------------------------------------------------------------------------- cited on main
CITATION_FIELD_RX = re.compile(r"^\s*(?:- )?corpus_citation_path:[ \t]+(\S.*?)\s*$")
CITATION_LIST_FIELD_RX = re.compile(r"^(\s*)(?:- )?corpus_citation_paths:\s*$")
CITATION_LIST_ITEM_RX = re.compile(r"^(\s*)- (\S.*?)\s*$")
RULESPEC_FORMAT_RX = re.compile(r"(?m)^format: rulespec/")


def _yaml_plain_value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def cited_citation_paths(text: str) -> set[str]:
    """Every value of a `corpus_citation_path:` field or a `corpus_citation_paths:` list item.

    A value is the whole scalar of the line. So `.../block-1` and `.../block-10` are two values.
    """
    found = set()
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        match = CITATION_FIELD_RX.match(line)
        if match:
            found.add(_yaml_plain_value(match.group(1)))
        elif CITATION_LIST_FIELD_RX.match(line):
            indent = len(CITATION_LIST_FIELD_RX.match(line).group(1))
            while index + 1 < len(lines):
                item = CITATION_LIST_ITEM_RX.match(lines[index + 1])
                if not item or len(item.group(1)) < indent:
                    break
                found.add(_yaml_plain_value(item.group(2)))
                index += 1
        index += 1
    return found


def scan_citing_modules(policy_repo: str, citations: list[str]) -> dict[str, list[str]]:
    """citation -> RuleSpec modules of the policy repo (relative paths) that cite exactly this path.

    Read-only. A module = a `.yaml` file (not `.test.yaml`) with a top-level `format: rulespec/...` line.
    Only a literal field value that equals the citation path counts.
    """
    wanted = set(citations)
    out: dict[str, list[str]] = {}
    root = Path(policy_repo) if policy_repo else None
    if root is None or not root.is_dir() or not wanted:
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in sorted(filenames):
            if not name.endswith(".yaml") or name.endswith(".test.yaml"):
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    text = handle.read()
            except OSError:
                continue
            if "corpus_citation_path" not in text or not RULESPEC_FORMAT_RX.search(text):
                continue
            for citation in cited_citation_paths(text) & wanted:
                out.setdefault(citation, []).append(os.path.relpath(path, root))
    return {citation: sorted(paths) for citation, paths in out.items()}


# --------------------------------------------------------------------------- feedback retry
def load_check_registry(path: str) -> dict:
    """{'path', 'sha256', 'fixes': {check id: fix text}, 'problem'} from the runtime's check registry."""
    info = {"path": path, "sha256": None, "fixes": {}, "problem": None}
    data = read_json(Path(path)) if path else None
    checks = data.get("checks") if isinstance(data, dict) else None
    if not isinstance(checks, list):
        info["problem"] = f"cannot read the check registry {path}"
        return info
    info["sha256"] = sha256_file(Path(path))
    for check in checks:
        if isinstance(check, dict) and isinstance(check.get("id"), str):
            info["fixes"][check["id"]] = check.get("fix") if isinstance(check.get("fix"), str) else ""
    return info


def attempt_findings(row: dict, issues: dict, registry_ids) -> tuple[list[str], list[str]]:
    """(finding ids, messages) of one refused attempt, in a stable order, without duplicates.

    Ids come from two places and both must agree with the allow-list: the typed issue records of
    issues.json, and the keys of the encoder's own `validation_failure_counts` (`<gate>:<class>`).
    """
    ids: list[str] = []

    def add(value: str) -> None:
        if value not in ids:
            ids.append(value)

    typed = issues.get("typed_issues")
    for record in (typed.get("issues") if isinstance(typed, dict) else None) or []:
        if not isinstance(record, dict):
            add("untyped:malformed-record")
        elif record.get("check"):
            add(str(record["check"]))
        else:
            add(f"untyped:{record.get('kind') or 'unclassified'}")
    for key in sorted(row.get("validation_failure_counts") or {}):
        cls = key.partition(":")[2] or key
        add(cls if cls in registry_ids else f"untyped:{cls}")
    messages: list[str] = []
    for message in issues.get("issues") or []:
        if isinstance(message, str) and message.strip() and message not in messages:
            messages.append(message)
    return ids, messages


def render_feedback(messages: list[str], fixes: list[tuple[str, str]]) -> str:
    """The findings file: fixed header, validator messages, registry fix texts. Nothing else."""
    lines = [FEEDBACK_HEADER, FEEDBACK_MESSAGES_TITLE, ""]
    for number, message in enumerate(messages, start=1):
        lines += [f"{number}. {message}", ""]
    if fixes:
        lines += [FEEDBACK_FIXES_TITLE, ""]
        lines += [f"- {check}: {fix}" for check, fix in fixes]
    return "\n".join(lines).rstrip("\n") + "\n"


def feedback_eligibility(row: dict, allow: list[str], deny: list[str], registry: dict) -> dict:
    """Decide if the refused attempt `row` may get one automatic feedback retry, and build its file.

    Eligible only if every finding id is on the allow-list. A denied or unknown id blocks the unit:
    a file with a part of the findings would push the encoder toward a wrong encoding for the rest.
    """
    out = {"eligible": False, "reason": None, "source_attempt": row.get("attempt"), "finding_ids": [],
           "content": None, "sha256": None, "double_quoted_phrases": 0}
    if registry.get("problem"):
        out["reason"] = registry["problem"]
        return out
    issues_path = Path(row.get("attempt_dir") or "") / "rejected" / "issues.json"
    issues = read_json(issues_path)
    if not isinstance(issues, dict) or not isinstance(issues.get("issues"), list):
        out["reason"] = f"no readable {issues_path}"
        return out
    if issues.get("citation") not in (None, row.get("citation")):
        out["reason"] = "issues.json is for another citation"
        return out
    ids, messages = attempt_findings(row, issues, registry["fixes"])
    out["finding_ids"] = ids
    if not ids or not messages:
        out["reason"] = "the attempt has no finding id or no validator message"
        return out
    denied = [i for i in ids if i in deny]
    unknown = [i for i in ids if i not in deny and i not in allow]
    if denied or unknown:
        parts = ([f"denied: {', '.join(denied)}"] if denied else []) + \
                ([f"not on the allow-list: {', '.join(unknown)}"] if unknown else [])
        out["reason"] = "; ".join(parts)
        return out
    fixes = []
    for check in ids:
        if check.startswith("untyped:"):
            continue  # an untyped finding has no registry entry and so no fix text
        fix = registry["fixes"].get(check)
        if not fix:
            out["reason"] = f"the check registry has no fix text for {check}"
            return out
        fixes.append((check, fix))
    content = render_feedback(messages, fixes)
    out.update(eligible=True, content=content, sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
               double_quoted_phrases=len(re.findall(r'"[^"]+"', content)))
    return out


# --------------------------------------------------------------------------- review retry
def read_review_db_row(db: Path, row: dict) -> tuple[dict | None, str | None]:
    """(encoding_runs row, None) for the attempt `row`, or (None, why the lookup is not exact).

    Exact = all of: the attempt recorded an encoder run id (from its own console.log); the database has
    exactly one `encoding_runs` row with that id; that row has the same citation; its `file_path` is
    inside the attempt folder; and, if the database keeps the RuleSpec text, its SHA-256 equals the
    candidate SHA-256 of the attempt. Citation or time alone is never used to pick a row.
    """
    run_id = row.get("run_id")
    if not run_id:
        return None, "the attempt has no encoder run id"
    if not db.is_file():
        return None, f"no database {db}"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        con.row_factory = sqlite3.Row
        found = [dict(r) for r in con.execute("select * from encoding_runs where id = ?", (run_id,)).fetchall()]
        con.close()
    except sqlite3.Error as exc:
        return None, f"cannot read encoding_runs: {type(exc).__name__}"
    if len(found) != 1:
        return None, f"{len(found)} encoding_runs rows have the id {run_id} (need exactly 1)"
    db_row = found[0]
    if db_row.get("citation") != row.get("citation"):
        return None, f"encoding_runs row {run_id} is for another citation"
    attempt_dir = row.get("attempt_dir") or ""
    file_path = db_row.get("file_path") or ""
    try:
        inside = bool(attempt_dir and file_path) and Path(attempt_dir).resolve() in Path(file_path).resolve().parents
    except OSError:
        inside = False
    if not inside:
        return None, f"encoding_runs row {run_id} has a file_path outside the attempt folder"
    content = db_row.get("rulespec_content")
    if isinstance(content, str) and content:
        if not row.get("candidate_sha256") \
                or hashlib.sha256(content.encode("utf-8")).hexdigest() != row["candidate_sha256"]:
            return None, f"encoding_runs row {run_id} holds a RuleSpec text that is not the candidate of the attempt"
    return db_row, None


def render_review_feedback(source_attempt: int, findings: list[str]) -> str:
    """The reviewer findings file: fixed header, then each finding unedited as one paragraph. Nothing else."""
    return REVIEW_FEEDBACK_HEADER.format(attempt=source_attempt) + "\n" + "\n\n".join(findings) + "\n"


def review_retry_eligibility(row: dict, db: Path) -> dict:
    """Decide if the clean attempt `row` (review verdict "no") may get one reviewer-feedback retry.

    status: "eligible", "refused" (the reviewer findings of this attempt cannot be identified exactly or
    cannot be read) or "not_eligible" (no blocking finding of a reviewer that did not pass).
    """
    out = {"status": "refused", "reason": None, "source_attempt": row.get("attempt"),
           "source_run_id": row.get("run_id"), "source_score": row.get("generalist_score"),
           "source_review": row.get("generalist_review"), "reviewers": [], "findings": [], "content": None,
           "sha256": None, "double_quoted_phrases": 0}
    db_row, problem = read_review_db_row(db, row)
    if problem:
        out["reason"] = "no exact encoding_runs row: " + problem
        return out
    try:
        data = json.loads(db_row.get("review_results_json") or "null")
    except ValueError:
        data = None
    reviews = data.get("reviews") if isinstance(data, dict) else None
    if not isinstance(reviews, list) or not all(isinstance(r, dict) for r in reviews):
        out["reason"] = f"encoding_runs row {row.get('run_id')} has no readable review_results_json reviews list"
        return out
    findings: list[str] = []
    reviewers: list[str] = []
    for review in reviews:
        if review.get("passed") is not False:
            continue
        name = review.get("reviewer")
        kept = []
        for key in REVIEW_ISSUE_KEYS:
            items = review.get(key) or []
            if not isinstance(items, list) or not all(isinstance(i, str) for i in items):
                out["reason"] = f"reviewer {name!r}: {key} is not a list of texts"
                return out
            kept += [i for i in items if i.strip() and not i.lstrip().lower().startswith(NON_BLOCKING_PREFIX)]
        if not kept:
            continue
        if not isinstance(name, str) or not name:
            out["reason"] = "a reviewer that did not pass has no name"
            return out
        reviewers.append(name)
        findings += [i for i in kept if i not in findings]
    if not findings:
        out.update(status="not_eligible",
                   reason="no critical or important finding of a reviewer that did not pass, other than "
                          "[non-blocking] items")
        return out
    content = render_review_feedback(row.get("attempt"), findings)
    out.update(status="eligible", reviewers=reviewers, findings=findings, content=content,
               sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
               double_quoted_phrases=len(re.findall(r'"[^"]+"', content)))
    return out


def chosen_clean_row(rows: list[dict]) -> dict | None:
    """The attempt that holds the unit's candidate: a reviewer-feedback retry that replaced it, else the
    clean attempt that is not a reviewer-feedback retry."""
    clean = [r for r in rows if r["outcome"] == CLEAN]
    replaced = [r for r in clean if r.get("review_retry_result") == REVIEW_REPLACED]
    if replaced:
        return replaced[-1]
    plain = [r for r in clean if r.get("review_feedback_source_attempt") is None]
    return plain[-1] if plain else (clean[0] if clean else None)


# --------------------------------------------------------------------------- auth pre-check
def forbidden_env_names(environ) -> list[str]:
    """Names that show a provider API key, R2 or Supabase configuration (values are never read)."""
    bad = []
    for name in environ:
        upper = name.upper()
        if (upper.endswith(("_API_KEY", "_API_TOKEN")) or upper.startswith(("ANTHROPIC_", "OPENAI_", "R2_", "AWS_",
                                                                              "CLOUDFLARE_"))
                or "SUPABASE" in upper or upper in ("CODEX_HOME", "CODEX_API_KEY")):
            bad.append(name)
    return sorted(bad)


def check_auth(auth_file: Path, environ, login_status_cmd: list[str] | None, login_env: dict | None = None) -> dict:
    """Subscription-only check (logic of stage2-ab/tools/check_auth.py, Codex part).

    Only modes and booleans go into the result. No credential value is kept, printed or copied.
    """
    out = {"ok": False, "problems": [], "checked_at_utc": utc_now(), "codex_auth_file": str(auth_file)}
    problems = out["problems"]
    try:
        data = json.loads(auth_file.read_text())
        if not isinstance(data, dict):
            raise ValueError("not an object")
        out["codex_auth_mode"] = data.get("auth_mode") if isinstance(data.get("auth_mode"), str) else None
        out["codex_auth_json_has_api_key"] = bool(data.get("OPENAI_API_KEY"))
        if data.get("auth_mode") != "chatgpt":
            problems.append(f"codex auth_mode is {out['codex_auth_mode']!r}, not 'chatgpt' (ChatGPT subscription)")
        if data.get("OPENAI_API_KEY"):
            problems.append("codex auth file holds an OPENAI_API_KEY value")
        del data
    except Exception as exc:  # noqa: BLE001
        problems.append(f"cannot read codex auth file: {type(exc).__name__}")
    if login_status_cmd:
        try:
            r = subprocess.run(login_status_cmd, capture_output=True, text=True, timeout=60,
                               stdin=subprocess.DEVNULL, env=login_env)
            text = (r.stdout or "") + (r.stderr or "")
            ok = r.returncode == 0 and "Logged in using ChatGPT" in text
        except Exception as exc:  # noqa: BLE001
            ok, text = False, type(exc).__name__
        out["codex_login_status_is_chatgpt"] = ok
        if not ok:
            last = text.strip().splitlines()[-1][:120] if text.strip() else ""
            problems.append(f"`codex login status` does not say 'Logged in using ChatGPT': {last!r}")
    else:
        out["codex_login_status_is_chatgpt"] = None
    bad = forbidden_env_names(environ)
    out["forbidden_env_names"] = bad
    if bad:
        problems.append(f"forbidden environment names (API key / provider / R2 / Supabase): {bad}")
    out["ok"] = not problems
    return out


# --------------------------------------------------------------------------- config
DEFAULTS = {
    "run_name": "",
    "worklist": "",
    "runtime_prefix": "",
    "corpus_path": "",
    "corpus_ref": "",
    "engine_path": "",
    "engine_ref": "",
    "policy_repo_path": "",
    "model": "gpt-6.1-sol",
    "output_root": "",
    "lock_file": "",
    "tmp_root": "",
    "max_attempts": 2,
    # Room for two encoder calls that stop after 900 silent seconds, and the checks.
    "timeout_min": 45.0,
    "max_infra_retries_per_unit": 2,
    "abort_after_consecutive_infra": 3,
    "gap_seconds": 15.0,
    "kill_grace_seconds": 10.0,
    "rate_limit_pause_min": 30.0,
    "rate_limit_pause_max_min": 240.0,
    "auth_check_every_units": 5,
    "review_findings": [],
    "feedback_dir": "",
    "include_cited": False,
    "feedback_retry": False,
    "review_retry": False,
    "feedback_allow": list(DEFAULT_FEEDBACK_ALLOW),
    "feedback_deny": list(DEFAULT_FEEDBACK_DENY),
    "check_registry": "",
    "child_path": "/usr/bin:/bin:/usr/sbin:/sbin",
    "child_lang": "en_US.UTF-8",
    "extra_env": {},
    "selection": {"filters": {"tier": "1-run-first"}, "status_column": "status", "require_status": "untried"},
    "auth": {"codex_auth_file": "~/.codex/auth.json", "codex_auth_outbox": "", "codex_bin": "",
             "login_status_check": True},
}
PATH_KEYS = ("worklist", "runtime_prefix", "corpus_path", "engine_path", "policy_repo_path", "output_root",
             "lock_file", "tmp_root", "feedback_dir", "check_registry")


def expand(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path)) if path else ""


def load_config(args) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if args.config:
        with open(args.config, "rb") as handle:
            loaded = tomllib.load(handle)
        for key, value in loaded.items():
            if key not in DEFAULTS:
                raise StartRefused(f"config: unknown key {key!r}")
            if isinstance(DEFAULTS[key], dict) and key != "extra_env":
                unknown = set(value) - set(DEFAULTS[key])
                if unknown:
                    raise StartRefused(f"config: unknown key(s) in [{key}]: {sorted(unknown)}")
                cfg[key].update(value)
            else:
                cfg[key] = value
    overrides = {"worklist": args.worklist, "runtime_prefix": args.runtime, "corpus_path": args.corpus,
                 "engine_path": args.engine, "engine_ref": args.engine_ref, "policy_repo_path": args.policy_repo,
                 "model": args.model, "max_attempts": args.max_attempts, "timeout_min": args.timeout_min,
                 "output_root": args.output_root, "run_name": args.run_name}
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    if args.filter:
        filters = {}
        for item in args.filter:
            column, sep, value = item.partition("=")
            if not sep or not column:
                raise StartRefused(f"--filter needs column=value, got {item!r}")
            filters[column] = value
        cfg["selection"]["filters"] = filters
    if args.include_retry:
        cfg["selection"]["require_status"] = ""
    if args.include_cited:
        cfg["include_cited"] = True
    if args.feedback_retry:
        cfg["feedback_retry"] = True
    if args.review_retry:
        cfg["review_retry"] = True
    for key in ("include_cited", "feedback_retry", "review_retry"):
        if not isinstance(cfg[key], bool):
            raise StartRefused(f"config: {key} must be true or false")
    for key in ("feedback_allow", "feedback_deny"):
        if not isinstance(cfg[key], list) or not all(isinstance(v, str) and v for v in cfg[key]):
            raise StartRefused(f"config: {key} must be a list of finding ids")
    for key in PATH_KEYS:
        cfg[key] = expand(cfg[key])
    cfg["review_findings"] = [expand(p) for p in cfg["review_findings"]]
    auth = cfg["auth"]
    auth["codex_auth_file"] = expand(auth["codex_auth_file"])
    if not cfg["output_root"]:
        raise StartRefused("output_root is required")
    if not cfg["run_name"]:
        cfg["run_name"] = os.path.basename(cfg["output_root"])
    if not RUN_NAME_RX.fullmatch(cfg["run_name"]):
        raise StartRefused(f"run_name {cfg['run_name']!r} must match {RUN_NAME_RX.pattern}")
    if not MODEL_RX.fullmatch(str(cfg["model"])):
        raise StartRefused(f"model {cfg['model']!r} is not a plain model name")
    if not auth["codex_auth_outbox"]:
        auth["codex_auth_outbox"] = os.path.join(os.path.dirname(auth["codex_auth_file"]),
                                                 f"{cfg['run_name']}-auth.refreshed.json")
    auth["codex_auth_outbox"] = expand(auth["codex_auth_outbox"])
    auth["codex_bin"] = expand(auth["codex_bin"]) if auth["codex_bin"] else ""
    if not cfg["lock_file"]:
        cfg["lock_file"] = os.path.join(cfg["output_root"], "runner.lock")
    if not cfg["tmp_root"]:
        cfg["tmp_root"] = os.path.join(cfg["output_root"], "tmp")
    if not cfg["check_registry"] and cfg["runtime_prefix"]:
        cfg["check_registry"] = os.path.join(cfg["runtime_prefix"], REGISTRY_RELATIVE_PATH)
    if int(cfg["max_attempts"]) < 1 or float(cfg["timeout_min"]) <= 0:
        raise StartRefused("max_attempts must be >= 1 and timeout_min > 0")
    for name in cfg["extra_env"]:
        if not name.startswith(EXTRA_ENV_PREFIX) or forbidden_env_names([name]):
            raise StartRefused(f"extra_env name {name!r} is not allowed (only {EXTRA_ENV_PREFIX}* names)")
    return cfg


def validate_runtime_prefix(prefix: str) -> tuple[str | None, list[str]]:
    """Return (version from the folder name, problems). The bare /opt/axiom-verification is refused."""
    problems = []
    if not prefix:
        return None, ["runtime_prefix is empty"]
    norm = os.path.normpath(prefix)
    real = os.path.realpath(norm)
    if norm == BARE_RUNTIME or real == BARE_RUNTIME or norm.startswith(BARE_RUNTIME + "/") \
            or real.startswith(BARE_RUNTIME + "/"):
        return None, [f"runtime prefix {prefix!r} is the bare {BARE_RUNTIME} path, which holds an old runtime; "
                      f"use a versioned prefix such as {BARE_RUNTIME}-<version>"]
    if not os.path.isabs(prefix):
        problems.append(f"runtime prefix {prefix!r} must be an absolute path")
    match = RUNTIME_NAME_RX.fullmatch(os.path.basename(norm))
    if not match:
        problems.append(f"runtime prefix folder {os.path.basename(norm)!r} must be named axiom-verification-<version>")
        return None, problems
    return match.group(1), problems


# --------------------------------------------------------------------------- worklist
def load_worklist(path: str) -> list[dict]:
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        if "citation_path" not in header:
            raise StartRefused(f"worklist {path} has no 'citation_path' column")
        double = sorted({column for column in header if column and header.count(column) > 1})
        if double:
            raise StartRefused(f"worklist {path}: the header names a column more than once: {double}")
        rows = []
        for row in reader:
            extra = row.get(None) or []  # the cells after the last column of the header
            if any(cell.strip() for cell in extra):
                raise StartRefused(f"worklist {path}: the row that ends on line {reader.line_num} has "
                                   f"{len(header) + len(extra)} cells for {len(header)} columns (a cell with a "
                                   f"comma needs quotes)")
            rows.append(row)
    if not rows:
        raise StartRefused(f"worklist {path} has no rows")
    for column in rows[0]:
        if column and column != "required_imports" and re.fullmatch(r"\W*required[\s_-]*imports?\W*", column, re.I):
            raise StartRefused(f"worklist {path}: column {column!r} must be named 'required_imports'")
    return rows


def select_units(rows: list[dict], selection: dict, only: list[str] | None) -> list[dict]:
    if only:
        by_citation = collections.defaultdict(list)
        for row in rows:
            by_citation[row["citation_path"]].append(row)
        chosen = []
        for citation in only:
            if len(by_citation.get(citation, [])) != 1:
                raise StartRefused(f"--only {citation!r}: {len(by_citation.get(citation, []))} worklist rows "
                                   f"(need exactly 1)")
            chosen.append(by_citation[citation][0])
    else:
        filters = selection.get("filters") or {}
        for column in filters:
            if column not in rows[0]:
                raise StartRefused(f"selection column {column!r} is not in the worklist")
        chosen = [row for row in rows if all(row.get(c, "") == str(v) for c, v in filters.items())]
    want = selection.get("require_status") or ""
    column = selection.get("status_column") or "status"
    if want:
        if column not in rows[0]:
            raise StartRefused(f"status column {column!r} is not in the worklist (set require_status = \"\")")
        blocked = [row["citation_path"] for row in chosen if row.get(column, "") != want]
        if only and blocked:
            raise StartRefused(f"--only: status is not {want!r} for {blocked}; add --include-retry to run them")
        chosen = [row for row in chosen if row.get(column, "") == want]
    seen, units = set(), []
    for row in chosen:
        citation = row["citation_path"]
        if not CITATION_RX.fullmatch(citation):
            raise StartRefused(f"worklist citation {citation!r} is not a plain citation path")
        if citation in seen:
            raise StartRefused(f"worklist citation {citation!r} is selected more than once")
        seen.add(citation)
        units.append(row)
    return units


# Required imports of a unit. The worklist column `required_imports` holds checkout-relative module paths,
# separated by ";". The encoder (`encode --required-import-rulespec-path`) checks the list too. The runner
# checks it first, so that a wrong list stops the run at the start.
MAX_REQUIRED_IMPORTS = 16
ATOMIC_MODULE_ROOTS = ("legislation", "policies", "regulations", "statutes")
# The one form in which a findings file names a required import. Any other line with the words "required import"
# (any case, one or more, with Markdown marks) is an error, because it could ask for an import that the encoder
# does not get. Other words for the same wish are not found.
REQUIRED_IMPORT_LINE_RX = re.compile(r"Required import: (\S(?:.*\S)?)")
REQUIRED_IMPORT_WORDS_RX = re.compile(r"\brequired[\s_-]+imports?\b", re.I)
MARKDOWN_MARKS_RX = re.compile(r"[*`|]+|(?<!\w)_+|_+(?!\w)")
# The encoder's own refusal of a listed module, before a model call. It knows more rules than the runner (for
# example a module that contains the unit's source, or that does not fit the context budget).
# The line must open as a message of the encoder does.
REQUIRED_IMPORT_REFUSAL_RX = re.compile(
    r"^(?:[\w.]*Error: )?((?:Unavailable required import: |Cannot fit required import |at most \d+ required import |"
    r"Could not safely open required import RuleSpec "
    r"|required import (?:RuleSpec\b|is not\b|jurisdiction\b|must\b|\S*/)|required imports need ).*)$", re.M)


def parse_required_imports(row: dict) -> tuple[list[str], list[str]]:
    """(the well-formed module paths of the unit, problems). No column or an empty cell = ([], [])."""
    text = (row.get("required_imports") or "").strip()
    if not text:
        return [], []
    citation = row["citation_path"]
    jurisdiction = citation.split("/")[0]
    target = (row.get("target_path") or "").strip() or f"{jurisdiction}/{expected_candidate_tail(row)}"
    good, problems = [], []
    for item in (part.strip() for part in text.split(";")):
        parts = item.split("/")
        if not item:
            reason = "is empty"
        elif not item.isprintable() or str(PurePosixPath(item)) != item or item.startswith("/") or ".." in parts:
            reason = "is not a plain checkout-relative path"
        elif parts[0] != jurisdiction:
            reason = f"is not in the unit's jurisdiction {jurisdiction!r}"
        elif len(parts) < 3 or parts[1] not in ATOMIC_MODULE_ROOTS or not item.endswith(".yaml") \
                or item.endswith(".test.yaml"):
            reason = "is not a RuleSpec module path"
        elif item == target:
            reason = "is the unit's own target"
        elif item in good:
            reason = "is listed more than once"
        else:
            good.append(item)
            continue
        problems.append(f"{citation}: required import {item!r} {reason}")
    if len(good) > MAX_REQUIRED_IMPORTS:
        problems.append(f"{citation}: {len(good)} required imports (at most {MAX_REQUIRED_IMPORTS})")
    return good, problems


def required_import_refusal(console_text: str, exit_code: int | None) -> str | None:
    """The encoder's message when it refused a listed module. Such a refusal ends before the run id is printed."""
    if not exit_code or parse_console(console_text)["run_id"]:
        return None
    found = REQUIRED_IMPORT_REFUSAL_RX.findall(console_text)
    return found[-1].strip()[:300] if found else None


def untracked_required_imports(citation: str, imports: list[str], policy_repo: str) -> list[str]:
    """Problems of listed modules that are not regular 0644 files of the policy repo's HEAD commit."""
    problems = []
    for path in imports:
        try:
            r = subprocess.run(["/usr/bin/git", "--literal-pathspecs", "-C", policy_repo, "ls-tree", "-z", "HEAD",
                                "--", path], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
            found = r.stdout if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            found = ""
        if not (found.startswith("100644 blob ") and found.endswith(f"\t{path}\0")):
            problems.append(f"{citation}: required import {path!r} is not a regular 0644 file at HEAD of the "
                            f"policy repo")
        elif not os.path.isfile(os.path.join(policy_repo, path)):
            problems.append(f"{citation}: required import {path!r} is missing in the policy repo worktree")
    return problems


def findings_import_problems(citation: str, imports: list[str], files: list[str]) -> list[str]:
    """Problems of `Required import: <path>` lines in the findings files that a person gave.

    In each file that has such lines, the lines must name exactly the unit's list. Paths in other sentences
    are never read: a findings text may name modules that the unit must not import."""
    problems = []
    for path in files:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"{citation}: cannot read the findings file {path}: {type(exc).__name__}")
            continue
        named, wrong_form = [], []
        for number, line in enumerate(text.splitlines(), 1):
            match = REQUIRED_IMPORT_LINE_RX.fullmatch(line.rstrip())
            if match:
                named.append(match.group(1))
            elif REQUIRED_IMPORT_WORDS_RX.search(MARKDOWN_MARKS_RX.sub("", line)):
                wrong_form.append(number)
        if wrong_form:
            problems.append(f"{citation}: findings file {path}: line(s) {wrong_form} have the words "
                            f"'required import' but not the exact form 'Required import: <path>'")
        if named and sorted(named) != sorted(imports):
            problems.append(f"{citation}: findings file {path} names the required imports {sorted(named)}, but the "
                            f"worklist column 'required_imports' has {sorted(imports)}")
    return problems


def expected_candidate_tail(row: dict) -> str:
    """Path of the candidate below generated/<runner>/, for example policies/des/faa5/<doc>/block-3.yaml."""
    target = (row.get("target_path") or "").strip()
    if target and "/" in target:
        return target.split("/", 1)[1]
    parts = row["citation_path"].split("/")
    return "policies/" + "/".join(parts[2:]) + ".yaml"


def main_module_info(row: dict, policy_repo: str) -> dict:
    """Existing modules on main for the same document. Recorded only; a later landing step decides."""
    target = (row.get("target_path") or "").strip()
    jurisdiction = row["citation_path"].split("/")[0]
    tail = expected_candidate_tail(row)
    target = target or f"{jurisdiction}/{tail}"
    doc_dir = os.path.dirname(target)
    base = os.path.dirname(doc_dir)
    legacy = [f"{base}/{name}" for name in (row.get("legacy_doc_modules_on_main_same_document") or "").split(";")
              if name.strip()]
    info = {"target_path": target, "legacy_modules_on_main_from_worklist": legacy,
            "same_document_modules_in_policy_repo": None, "target_exists_in_policy_repo": None}
    live_dir = Path(policy_repo) / doc_dir if policy_repo else None
    if live_dir is not None and Path(policy_repo).is_dir():
        found = sorted(f"{doc_dir}/{p.name}" for p in live_dir.glob("*.yaml")
                       if not p.name.endswith(".test.yaml")) if live_dir.is_dir() else []
        info["target_exists_in_policy_repo"] = target in found
        info["same_document_modules_in_policy_repo"] = [p for p in found if p != target]
    return info


# --------------------------------------------------------------------------- command
def child_env(cfg: dict, tmpdir: str) -> dict:
    env = {
        "HOME": os.environ.get("HOME") or os.path.expanduser("~"),
        "USER": os.environ.get("USER") or os.environ.get("LOGNAME") or "",
        "LANG": cfg["child_lang"],
        "PATH": cfg["child_path"],
        "TMPDIR": tmpdir.rstrip("/") + "/",
    }
    env["LOGNAME"] = env["USER"]
    env["AXIOM_ENCODE_REVIEWER_CLI"] = "codex"
    env["AXIOM_ENCODE_REVIEWER_CODEX_MODEL"] = cfg["model"]
    env.update({k: str(v) for k, v in cfg["extra_env"].items()})
    return env


def build_command(cfg: dict, citation: str, attempt_dir: Path, engine_ref: str, review_findings: list[str],
                  help_only: bool = False, required_imports: list[str] | tuple[str, ...] = ()) -> list[str]:
    p = cfg["runtime_prefix"]
    site = f"{p}/python/lib/python3.13/site-packages"
    cmd = [
        f"{p}/axiom-encode-signing-supervisor",
        "--trusted-signing-roots", f"{p}/signing-trust-roots.json",
        "--trusted-codex-cli-config", f"{p}/codex-cli.json",
        "--codex-subscription-auth", cfg["auth"]["codex_auth_file"],
        "--codex-auth-outbox", cfg["auth"]["codex_auth_outbox"],
        "--trusted-python-runtime-root", f"{p}/python",
        "--trusted-python-import-root", site,
        "--trusted-python-package-root", f"{site}/axiom_encode",
        "--", f"{p}/axiom-encode", "encode",
    ]
    if help_only:
        return cmd + ["--help"]
    cmd += [
        citation, "--backend", "codex", "--model", cfg["model"],
        "--escalation-model", cfg["model"], "--no-escalation",
        "--require-complete-source-unit", "--no-sync",
        "--corpus-path", cfg["corpus_path"],
        "--axiom-rules-engine-path", cfg["engine_path"],
        "--axiom-rules-engine-ref", engine_ref,
        "--policy-repo-path", cfg["policy_repo_path"],
        "--output", str(attempt_dir / "generated"),
        "--db", os.path.join(cfg["output_root"], "encodings.db"),
        "--emit-final-rejected-candidate", str(attempt_dir / "rejected"),
    ]
    for path in review_findings:
        cmd += ["--review-findings", path]
    for path in required_imports:
        cmd += ["--required-import-rulespec-path", path]
    return cmd


def missing_encode_flags(cmd: list[str], help_text: str) -> list[str]:
    """The `--flags` after `encode` in cmd that the runtime's `encode --help` does not name.

    The kit lets a runtime be older than this runner (CONTRIBUTOR_RUNTIME_FLOOR), so a flag
    that main added to build_command may be unknown to the installed runtime."""
    known = set(re.findall(r"(?<![\w-])--[A-Za-z0-9][A-Za-z0-9-]*", help_text))
    after = cmd[cmd.index("encode") + 1:] if "encode" in cmd else []
    return sorted({a for a in after if a.startswith("--") and a not in known})


def refuse_missing_encode_flags(cfg: dict, root: Path, engine_ref: str, help_text: str, log_dir: Path,
                                required_imports: bool = False) -> None:
    """Refuse a start when the runtime's `encode --help` lacks a flag that build_command passes.

    `required_imports`: a pending unit has a list of required imports, so its flag is needed too.

    Both runners call this after a successful `encode --help`. A flag that the encode parser hides
    (`help=argparse.SUPPRESS`) and that build_command passes would refuse every start; a test runs
    this check against the real encode parser so that such a change fails in CI first."""
    sample = build_command(cfg, "x", root, engine_ref, ["x"], required_imports=["x"] if required_imports else ())
    missing = missing_encode_flags(sample, help_text)
    if missing:
        raise StartRefused(f"preflight: the installed runtime's `encode` does not know {missing}, "
                           f"which this runner passes; install a newer runtime "
                           f"(full text in {log_dir}/preflight-encode-help.log)")


def assert_safe(cmd: list[str], env: dict, cfg: dict) -> None:
    """Refuse a command that could apply, sync, sign or leak a key. Called before every start."""
    problems = []
    for arg in cmd:
        if any(arg == pre or arg.startswith(pre + "=") or arg.startswith(pre + "-") for pre in FORBIDDEN_ARG_PREFIXES):
            problems.append(f"forbidden argument {arg!r}")
        elif arg.startswith("-") and arg not in ALLOWED_FLAGS:
            problems.append(f"argument {arg!r} is not in the allow-list")
    if cmd.count("--") != 1:
        problems.append("the command must have exactly one '--' separator")
    encode_args = cmd[cmd.index("--") + 1:] if "--" in cmd else []
    if "--help" not in encode_args:
        for required in ("--no-sync", "--require-complete-source-unit", "--no-escalation"):
            if cmd.count(required) != 1:
                problems.append(f"{required} must appear exactly once")
        if "--backend" not in cmd or cmd[cmd.index("--backend") + 1] != "codex":
            problems.append("--backend must be codex")
        db = cmd[cmd.index("--db") + 1] if "--db" in cmd else ""
        root = cfg["output_root"].rstrip("/") + "/"
        if not db.startswith(root):
            problems.append("--db must be a local file in the output root")
        for flag in ("--output", "--emit-final-rejected-candidate"):
            value = cmd[cmd.index(flag) + 1] if flag in cmd else ""
            if not value.startswith(root):
                problems.append(f"{flag} must be in the output root")
    allowed = set(BASE_ENV_NAMES)
    for name in env:
        if name not in allowed and not name.startswith(EXTRA_ENV_PREFIX):
            problems.append(f"environment name {name!r} is not in the allow-list")
    bad = forbidden_env_names(env)
    if bad:
        problems.append(f"forbidden environment names {bad}")
    if problems:
        raise RuntimeError("unsafe command refused: " + "; ".join(problems))


# --------------------------------------------------------------------------- classification
def parse_console(text: str) -> dict:
    def last(rx, flags=re.M):
        found = re.findall(rx, text, flags)
        return found[-1] if found else None

    review = last(r"^\s*generalist_review=(\S+)(?:\s+score=(\S+))?")
    score = None
    if review and review[1]:
        try:
            score = float(review[1].split("/")[0])
        except ValueError:
            score = None
    gates = last(r"^\s*compile=(\w+)\s+ci=(\w+)")
    accesses = last(r"^\s*unexpected_accesses=(\d+)")
    return {
        "run_id": last(r"^\s*run_id=(\S+)"),
        "success": last(r"^\s*success=(True|False)\b"),
        "compile": gates[0] if gates else None,
        "ci": gates[1] if gates else None,
        "error": last(r"^\s*error=(.*)$"),
        "generalist_review": review[0] if review else None,
        "generalist_score": score,
        "unexpected_accesses": int(accesses) if accesses else None,
        "file": (last(r"^\s*file=(.*)$") or "").strip() or None,
        "final_rejected_candidate": (last(r"^\s*final_rejected_candidate=(.*)$") or "").strip() or None,
        "error_lines": re.findall(r"^\s*error=(.*)$", text, re.M),
        "supervisor_lines": [s for s in re.findall(r"^signing supervisor: (.*)$", text, re.M)
                             if not re.fullmatch(r"trusted generation failed: exit status \d+", s.strip())],
    }


def read_db_row(db: Path, run_id: str | None) -> dict | None:
    if not run_id or not db.is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        con.row_factory = sqlite3.Row
        row = con.execute("select * from encoding_runs where id = ?", (run_id,)).fetchone()
        con.close()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    out = dict(row)
    for key in ("outcome_json", "iterations_json"):
        try:
            out[key[:-5]] = json.loads(out.get(key) or "null")
        except ValueError:
            out[key[:-5]] = None
    return out


def find_infra(console: dict, db_row: dict | None, console_text: str) -> tuple[str, str] | None:
    texts = list(console["error_lines"]) + list(console["supervisor_lines"])
    iterations = (db_row or {}).get("iterations") or []
    if iterations and isinstance(iterations[-1], dict):
        for err in iterations[-1].get("errors") or []:
            if isinstance(err, dict) and err.get("message"):
                texts.append(str(err["message"]))
    if not console["run_id"]:  # startup failure: the whole tail is supervisor / CLI output
        texts += console_text.splitlines()[-200:]
    for text in texts:
        for rx, kind in INFRA_PATTERNS:
            if rx.search(text):
                return kind, text.strip()[:300]
    return None


def finding_categories(db_row: dict | None, issues: dict | None, console: dict) -> tuple[list[str], dict, list[str]]:
    counts = ((db_row or {}).get("outcome") or {}).get("validation_failure_counts") or {}
    counts = {str(k): v for k, v in counts.items()} if isinstance(counts, dict) else {}
    checks = []
    typed = ((issues or {}).get("typed_issues") or {}).get("issues") or []
    for issue in typed:
        if isinstance(issue, dict) and issue.get("check"):
            check = str(issue["check"])
            gate = str(issue.get("gate") or "")
            if check not in checks:
                checks.append(check)
            if not any(key == check or key.endswith(":" + check) for key in counts):
                counts.setdefault(f"{gate}:{check}" if gate else check, 0)
                counts[f"{gate}:{check}" if gate else check] += 1
    if not counts:
        for message in (issues or {}).get("issues") or []:
            match = re.match(r"\[([^\]]+)\]", str(message))
            key = f"untyped:{match.group(1)}" if match else "untyped:unclassified"
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        for gate in ("compile", "ci"):
            if console.get(gate) == "no":
                counts[f"{gate}:unclassified"] = 1
                break
    return sorted(counts), counts, checks


def locate_candidate(attempt_dir: Path, console: dict, tail: str) -> tuple[Path | None, Path | None]:
    generated = (attempt_dir / "generated").resolve()
    candidates = []
    if console.get("file"):
        candidates.append(Path(console["file"]))
    candidates += sorted(generated.glob(f"*/{tail}"))
    for path in candidates:
        try:
            real = path.resolve()
        except OSError:
            continue
        if generated in real.parents and real.is_file() and str(real).endswith("/" + tail):
            return real, real.with_name(real.name[:-len(".yaml")] + ".test.yaml")
    return None, None


def _is_deferred_only_module(candidate) -> bool:
    """True only for a module whose text has an empty rule list and a `deferred_outputs` entry."""
    try:
        text = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, AttributeError):
        return False
    return (re.search(r"(?m)^rules:\s*\[\]\s*$", text) is not None
            and re.search(r"(?m)^\s+deferred_outputs:\s*$", text) is not None)


def _is_deferred_module_without_rules(candidate) -> bool:
    """True only for a module whose text declares `status: deferred` and an empty rule list."""
    try:
        text = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, AttributeError):
        return False
    return (re.search(r"(?m)^  status: deferred\s*$", text) is not None
            and re.search(r"(?m)^rules: \[\]\s*$", text) is not None
            and re.search(r"(?m)^rules:\s*\n\s*-", text) is None)


def context_incomplete_reason(db_row: dict | None) -> str | None:
    """The gate's reason when the database row proves a `context_incomplete` stop without a model call."""
    outcome = (db_row or {}).get("outcome")
    if not isinstance(outcome, dict) or outcome.get("status") != "pre_encode_blocked":
        return None
    count = db_row.get("generation_attempt_count")
    if isinstance(count, bool) or count != 0:   # an absent count is no proof
        return None
    gate = outcome.get("pre_encode_gate")
    findings = gate.get("findings") if isinstance(gate, dict) else None
    for finding in findings if isinstance(findings, list) else []:
        if (isinstance(finding, dict) and finding.get("check") == CONTEXT_INCOMPLETE
                and finding.get("enforce") is True):
            return str(finding.get("reason") or CONTEXT_INCOMPLETE)
    return None


def classify(*, timed_out: bool, interrupted: bool, exit_code: int | None, console_text: str,
             db_row: dict | None, issues: dict | None, attempt_dir: Path, tail: str) -> dict:
    """Design note section 5, first match wins. A clean candidate needs the files that prove it."""
    console = parse_console(console_text)
    outcome_json = (db_row or {}).get("outcome") or {}
    categories, counts, checks = finding_categories(db_row, issues, console)
    candidate, tests = locate_candidate(attempt_dir, console, tail)
    result = {
        "outcome": UNKNOWN, "infra_kind": None, "outcome_detail": None,
        "run_id": console["run_id"], "status": outcome_json.get("status"),
        "primary_error": outcome_json.get("primary_error") or console["error"],
        "finding_categories": [], "validation_failure_counts": {}, "failed_checks": [],
        "generalist_review": console["generalist_review"] or "absent",
        "generalist_score": console["generalist_score"],
        "unexpected_accesses": console["unexpected_accesses"],
        "compile": console["compile"], "ci": console["ci"],
        "candidate_file": str(candidate) if candidate else None,
        "tests_file": str(tests) if tests and tests.is_file() else None,
    }
    if interrupted:
        result["outcome"] = INTERRUPTED
        return result
    if timed_out:
        result["outcome"] = TIMEOUT
        return result
    incomplete = context_incomplete_reason(db_row) if exit_code != 0 else None
    if incomplete:
        result.update(outcome=CONTEXT_INCOMPLETE, outcome_detail=incomplete)
        return result
    infra = find_infra(console, db_row, console_text)
    if infra:
        kind, sample = infra
        result.update(outcome=RATE_LIMITED if kind == "rate_limit" else INFRA, infra_kind=kind, outcome_detail=sample)
        return result
    if exit_code != 0 and not console["run_id"] and db_row is None:
        tail_lines = [line for line in console_text.strip().splitlines() if line.strip()]
        result.update(outcome=INFRA, infra_kind="setup", outcome_detail=(tail_lines[-1][:300] if tail_lines else ""))
        return result
    status = outcome_json.get("status")
    if exit_code == 0 and status in DEFERRED_ONLY_STATUSES:
        if outcome_json.get("final_success") is not True:
            result["outcome_detail"] = f"exit 0, status {status} but final_success is not true"
        elif not _is_deferred_only_module(candidate):
            result["outcome_detail"] = (f"exit 0, status {status} but generated/*/{tail} is not a module "
                                        f"with no rules and deferred outputs")
        else:
            result["outcome"] = DEFERRED
            result["outcome_detail"] = f"validated deferral-only module ({status})"
        return result
    if status in NON_COMPUTATIONAL_STATUSES:
        if outcome_json.get("standalone_validation_success") is not True:
            result["outcome_detail"] = f"exit {exit_code}, status {status} but the gate did not pass"
        elif candidate is None or candidate.stat().st_size == 0:
            result["outcome_detail"] = f"exit {exit_code}, status {status} but no candidate file generated/*/{tail}"
        else:
            result["outcome"] = NON_COMPUTATIONAL
            result["outcome_detail"] = f"gate-clean module that encodes nothing ({status})"
        return result
    if exit_code == 0:
        missing = []
        if not (outcome_json.get("status") == "standalone_validated" and outcome_json.get("final_success") is True):
            missing.append("database row with status standalone_validated and final_success true")
        if console["success"] != "True" or console["compile"] != "yes" or console["ci"] != "yes":
            missing.append("console lines success=True, compile=yes, ci=yes")
        if candidate is None or candidate.stat().st_size == 0:
            missing.append(f"candidate file generated/*/{tail}")
        if tests is None or not tests.is_file() or tests.stat().st_size == 0:
            missing.append("companion test file (.test.yaml)")
        if issues is not None or (attempt_dir / "rejected" / "issues.json").exists():
            missing.append("no rejected/issues.json (one exists)")
        if not missing:
            result["outcome"] = CLEAN
        elif missing == ["companion test file (.test.yaml)"] and _is_deferred_module_without_rules(candidate):
            result["outcome"] = DEFERRED
            result["outcome_detail"] = "validated deferred module with no rules and no companion tests"
        else:
            result["outcome_detail"] = "exit 0 but proof is missing: " + "; ".join(missing)
        return result
    failed = outcome_json.get("status") == "standalone_failed" or (db_row is None and console["success"] == "False")
    evidence = bool(counts) or issues is not None
    if failed and evidence:
        result.update(outcome=REFUSED, finding_categories=categories, validation_failure_counts=counts,
                      failed_checks=checks)
        return result
    result["outcome_detail"] = (f"exit {exit_code}, status {outcome_json.get('status')!r}, "
                                f"no validation finding and no infrastructure pattern")
    return result


# --------------------------------------------------------------------------- unit state
def unit_state(rows: list[dict], max_attempts: int, max_infra_retries: int, scope: str | None = None) -> dict:
    """State of one unit from its attempt rows. `scope` = invocation id for --retry-refused."""
    rows = [r for r in rows if r["outcome"] not in NOTE_OUTCOMES]  # a note record is not an attempt
    ever_clean = next((r for r in rows if r["outcome"] == CLEAN), None)
    counted = [r for r in rows if scope is None or r.get("invocation_id") == scope]
    model = [r for r in counted if r["outcome"] in MODEL_OUTCOMES]
    infra = [r for r in counted if r["outcome"] == INFRA]
    state = {"attempts_used": len(rows), "model_attempts": len(model), "infra_attempts": len(infra),
             "ever_clean": bool(ever_clean), "last_outcome": rows[-1]["outcome"] if rows else None}
    if ever_clean:
        state.update(terminal=True, result=CLEAN)
    elif any(r["outcome"] == DEFERRED for r in rows):
        state.update(terminal=True, result=DEFERRED)
    elif any(r["outcome"] == NON_COMPUTATIONAL for r in rows):
        state.update(terminal=True, result=NON_COMPUTATIONAL)
    elif counted and counted[-1]["outcome"] == CONTEXT_INCOMPLETE:
        state.update(terminal=True, result=CONTEXT_INCOMPLETE)
    elif len(model) >= max_attempts:
        state.update(terminal=True, result=model[-1]["outcome"])
    elif len(infra) > max_infra_retries:
        state.update(terminal=True, result=INFRA_GAVE_UP)
    else:
        state.update(terminal=False, result="pending")
    return state


# --------------------------------------------------------------------------- runner
class RequiredImportsError(RuntimeError):
    """A unit's required imports are wrong, or a findings file names others. Raised before the encoder starts."""


class Runner:
    units: list[dict] = []

    def __init__(self, cfg: dict, args):
        self.cfg = cfg
        self.args = args
        self.fake = args.fake_encoder
        self.root = Path(cfg["output_root"])
        self.invocation_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-{os.getpid()}"
        self.interrupted = False
        self.lock_handle = None
        self.rows: list[dict] = []
        self.pins: dict = {}
        self.units: list[dict] = []
        self.unit_info: dict = {}
        self.run_state = {"status": "running", "reason": None}
        self.cited: dict[str, list[str]] = {}   # citation -> modules in the policy repo that cite it
        self.registry: dict | None = None       # check registry of the runtime (feedback retry only)
        self._eligibility: dict = {}
        self._review_eligibility: dict = {}

    # -- logging
    def log(self, line: str) -> None:
        text = f"{local_now()} {line}"
        print(text, flush=True)
        if not self.args.dry_run:
            with open(self.root / "runner.log", "a") as handle:
                handle.write(text + "\n")

    # -- lock
    def acquire_lock(self) -> None:
        path = Path(self.cfg["lock_file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.seek(0)
            holder = handle.read().strip()[:200]
            handle.close()
            raise StartRefused(f"another runner holds the lock {path} ({holder})", EXIT_LOCK) from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started={local_now()} output_root={self.root}\n")
        handle.flush()
        self.lock_handle = handle

    # -- auth
    def login_status_cmd(self) -> tuple[list[str] | None, dict | None]:
        auth = self.cfg["auth"]
        if not auth["login_status_check"]:
            return None, None
        codex = auth["codex_bin"] or shutil.which("codex") or ""
        if not codex or not os.path.isfile(codex):
            raise StartRefused("auth: codex CLI not found for `codex login status`; set [auth] codex_bin "
                               "(or login_status_check = false)", EXIT_AUTH)
        env = {"HOME": os.environ.get("HOME", ""), "USER": os.environ.get("USER", ""),
               "LOGNAME": os.environ.get("USER", ""), "LANG": self.cfg["child_lang"],
               "PATH": os.path.dirname(codex) + ":" + self.cfg["child_path"]}
        return [codex, "login", "status"], env

    def auth_check(self, label: str) -> dict:
        cmd, env = self.login_status_cmd()
        result = check_auth(Path(self.cfg["auth"]["codex_auth_file"]), os.environ, cmd, env)
        result["label"] = label
        with open(self.root / "auth-checks.jsonl", "a") as handle:
            handle.write(json.dumps(result) + "\n")
        return result

    # -- preflight
    def preflight(self, report_only: bool) -> list[str]:
        cfg = self.cfg
        problems, notes = [], []
        version, runtime_problems = validate_runtime_prefix(cfg["runtime_prefix"])
        if runtime_problems and (BARE_RUNTIME in runtime_problems[0] and "bare" in runtime_problems[0]):
            raise StartRefused(runtime_problems[0])
        problems += runtime_problems
        for key in ("worklist", "corpus_path", "engine_path", "policy_repo_path"):
            if not cfg[key]:
                problems.append(f"{key} is empty")
        self.pins = {"runtime_prefix": cfg["runtime_prefix"], "runtime_version_from_name": version,
                     "encoder_version": None, "encoder_commit": None, "codex_cli_version": None,
                     "corpus_ref": None, "engine_ref": cfg["engine_ref"] or None, "policy_repo_head": None,
                     "toolchain_pin": None}
        if self.fake:
            self.pins["encoder_version"] = f"fake-{version}" if version else "fake"
            self.pins["corpus_ref"] = git_head(Path(cfg["corpus_path"])) or cfg["corpus_ref"] or None
            self.pins["engine_ref"] = cfg["engine_ref"] or git_head(Path(cfg["engine_path"])) or "0" * 40
            self.pins["policy_repo_head"] = git_head(Path(cfg["policy_repo_path"]))
            notes.append("fake encoder: runtime, pin, power and supervisor-process checks are skipped")
        else:
            prefix = Path(cfg["runtime_prefix"])
            if not prefix.is_dir():
                problems.append(f"runtime prefix {prefix} does not exist (provision it first)")
            else:
                attestation = read_json(prefix / "python" / "runtime-attestation.json") or {}
                encoder = attestation.get("axiom_encode") or {}
                self.pins["encoder_version"] = encoder.get("version")
                self.pins["encoder_commit"] = encoder.get("commit")
                self.pins["codex_cli_version"] = (attestation.get("codex_cli") or {}).get("version")
                if not encoder.get("version"):
                    problems.append(f"cannot read the encoder version from {prefix}/python/runtime-attestation.json")
                elif version and encoder["version"] != version:
                    problems.append(f"runtime folder says {version} but its attestation says {encoder['version']}")
                for name in ("axiom-encode-signing-supervisor", "axiom-encode", "signing-trust-roots.json",
                             "codex-cli.json"):
                    if not (prefix / name).exists():
                        problems.append(f"missing {prefix / name}")
                writable = self.writable_paths(prefix)
                if writable:
                    problems.append(f"runtime tree has group- or other-writable paths (supervisor will refuse): "
                                    f"{writable[:3]}")
            for key, label in (("corpus_path", "corpus"), ("engine_path", "engine"),
                               ("policy_repo_path", "policy repo")):
                if cfg[key] and not Path(cfg[key]).is_dir():
                    problems.append(f"{label} path {cfg[key]} does not exist")
            corpus_head = git_head(Path(cfg["corpus_path"])) if cfg["corpus_path"] else None
            engine_head = git_head(Path(cfg["engine_path"])) if cfg["engine_path"] else None
            policy_head = git_head(Path(cfg["policy_repo_path"])) if cfg["policy_repo_path"] else None
            self.pins.update(corpus_ref=corpus_head, policy_repo_head=policy_head,
                             engine_ref=cfg["engine_ref"] or engine_head)
            if self.pins["engine_ref"] and not re.fullmatch(r"[0-9a-f]{40}", self.pins["engine_ref"]):
                problems.append(f"engine_ref {self.pins['engine_ref']!r} is not a full commit id")
            if cfg["corpus_ref"] and corpus_head and corpus_head != cfg["corpus_ref"]:
                problems.append(f"corpus checkout is at {corpus_head}, config corpus_ref is {cfg['corpus_ref']}")
            if cfg["engine_ref"] and engine_head and engine_head != cfg["engine_ref"]:
                problems.append(f"engine checkout is at {engine_head}, config engine_ref is {cfg['engine_ref']}")
            for label, head, key in (("corpus", corpus_head, "corpus_path"), ("engine", engine_head, "engine_path"),
                                     ("policy repo", policy_head, "policy_repo_path")):
                if cfg[key] and Path(cfg[key]).is_dir() and not head:
                    problems.append(f"{label} path {cfg[key]} is not a git checkout")
            if cfg["engine_path"] and Path(cfg["engine_path"]).is_dir() \
                    and not (Path(cfg["engine_path"]) / "target/release/axiom-rules-engine").is_file():
                problems.append(f"engine binary missing: {cfg['engine_path']}/target/release/axiom-rules-engine")
            toolchain = self.read_toolchain(Path(cfg["policy_repo_path"])) if cfg["policy_repo_path"] else None
            self.pins["toolchain_pin"] = toolchain
            if toolchain:
                for name, have in (("axiom_corpus_ref", corpus_head), ("axiom_rules_engine_ref", self.pins["engine_ref"])):
                    want = toolchain.get(name)
                    if want and have and want != have:
                        message = (f"policy repo .axiom/workflow-toolchain.toml {name} = {want}, "
                                   f"local checkout is at {have}")
                        (notes if self.args.allow_pin_mismatch else problems).append(
                            message + (" (allowed by --allow-pin-mismatch)" if self.args.allow_pin_mismatch else
                                       "; pass --allow-pin-mismatch to run anyway"))
            if self.on_battery():
                if getattr(self.args, "allow_battery", False):
                    notes.append("the Mac is on battery power (allowed by --allow-battery)")
                else:
                    problems.append("the Mac is on battery power; connect AC power or pass --allow-battery")
        for path in cfg["review_findings"]:
            if not os.path.isfile(path):
                problems.append(f"review_findings file {path} does not exist")
            elif cfg["policy_repo_path"] and not path.startswith(cfg["policy_repo_path"].rstrip("/") + "/"):
                problems.append(f"review_findings file {path} must be under the policy repo path")
        if cfg["feedback_dir"] and cfg["policy_repo_path"] \
                and not cfg["feedback_dir"].startswith(cfg["policy_repo_path"].rstrip("/") + "/"):
            problems.append(f"feedback_dir {cfg['feedback_dir']} must be under the policy repo path")
        if cfg["feedback_retry"]:
            self.registry = load_check_registry(cfg["check_registry"])
            if self.registry["problem"]:
                problems.append(f"feedback retry: {self.registry['problem']}")
            both = sorted(set(cfg["feedback_allow"]) & set(cfg["feedback_deny"]))
            if both:
                notes.append(f"feedback retry: ids on both lists are denied: {both}")
        if cfg["feedback_retry"] or cfg["review_retry"]:
            dirty = git_status_lines(Path(cfg["policy_repo_path"])) if cfg["policy_repo_path"] else None
            if dirty:
                mode = "feedback retry" if cfg["feedback_retry"] else "review retry"
                problems.append(f"{mode}: the policy repo worktree is not clean ({len(dirty)} paths, "
                                f"first: {dirty[0]!r})")
        for row in self.units:
            if not self.state_for(row["citation_path"])["terminal"]:
                problems += self.required_import_problems(row)
        for note in notes:
            self.log(f"preflight note: {note}")
        if problems and not report_only:
            raise StartRefused("preflight failed:\n  - " + "\n  - ".join(problems))
        return problems

    @staticmethod
    def writable_paths(prefix: Path, limit: int = 5) -> list[str]:
        found = []
        for dirpath, dirnames, filenames in os.walk(prefix):
            for name in [""] + dirnames + filenames:
                path = os.path.join(dirpath, name) if name else dirpath
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if not os.path.islink(path) and st.st_mode & 0o022:
                    found.append(path)
                    if len(found) >= limit:
                        return found
        return found

    @staticmethod
    def read_toolchain(policy_repo: Path) -> dict | None:
        try:
            with open(policy_repo / ".axiom" / "workflow-toolchain.toml", "rb") as handle:
                data = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            return None
        flat = {}

        def walk(node):
            for key, value in node.items():
                if isinstance(value, dict):
                    walk(value)
                elif key in ("axiom_encode_version", "axiom_encode_ref", "axiom_corpus_ref", "axiom_rules_engine_ref"):
                    flat[key] = str(value)
        walk(data)
        return flat or None

    @staticmethod
    def on_battery() -> bool:
        try:
            out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return "Battery Power" in out

    def other_supervisor_pids(self) -> list[int]:
        if self.fake:
            return []
        try:
            out = subprocess.run(["/usr/bin/pgrep", "-f", "axiom-encode-signing-supervisor"], capture_output=True,
                                 text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [int(p) for p in out.split() if p.isdigit() and int(p) != os.getpid()]

    def help_preflight(self) -> None:
        if self.fake or self.args.skip_help_preflight:
            return
        tmpdir = self.make_tmpdir("help")
        env = child_env(self.cfg, tmpdir)
        cmd = build_command(self.cfg, "", self.root, self.pins["engine_ref"] or "", [], help_only=True)
        assert_safe(cmd, env, self.cfg)
        try:
            r = subprocess.run(cmd, env=env, cwd=self.root, capture_output=True, text=True, timeout=180,
                               stdin=subprocess.DEVNULL)
            rc, text = r.returncode, (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError) as exc:
            rc, text = 99, f"{type(exc).__name__}: {exc}"
        self.remove_tmpdir(tmpdir)
        (self.root / "preflight-encode-help.log").write_text(text)
        if rc != 0:
            last = text.strip().splitlines()[-1][:300] if text.strip() else ""
            raise StartRefused(f"preflight: supervised `encode --help` failed with exit {rc}: {last} "
                               f"(full text in {self.root}/preflight-encode-help.log; "
                               f"--skip-help-preflight skips this check)")
        refuse_missing_encode_flags(self.cfg, self.root, self.pins["engine_ref"] or "", text, self.root,
                                    self.any_required_imports())

    # -- required imports
    def any_required_imports(self) -> bool:
        return any(parse_required_imports(row)[0] for row in self.units
                   if not self.state_for(row["citation_path"])["terminal"])

    def required_import_problems(self, row: dict, files: list[str] | None = None) -> list[str]:
        """Problems of the unit's list and of the findings files that a person gave. `files` = the files of one
        attempt; None = every file that an attempt of this unit could get."""
        citation = row["citation_path"]
        imports, problems = parse_required_imports(row)
        problems += untracked_required_imports(citation, imports, self.cfg["policy_repo_path"])
        if files is None:
            files = [path for path in self.feedback_files(slugify(citation), 2) if os.path.isfile(path)]
        return problems + findings_import_problems(citation, imports, files)

    # -- results
    def load_rows(self) -> None:
        self.rows = []
        path = self.root / "results.jsonl"
        if path.is_file():
            for line in path.read_text().splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))

    def rows_for(self, citation: str) -> list[dict]:
        return [r for r in self.rows if r["citation"] == citation]

    def state_for(self, citation: str) -> dict:
        rows = self.rows_for(citation)
        state = unit_state(rows, int(self.cfg["max_attempts"]), int(self.cfg["max_infra_retries_per_unit"]))
        if self.args.retry_refused and state["terminal"] and state["result"] != CLEAN:
            # New budget: only the attempts of this invocation count.
            state = unit_state(rows, int(self.cfg["max_attempts"]), int(self.cfg["max_infra_retries_per_unit"]),
                               scope=self.invocation_id)
        state["feedback"] = None
        state["review_feedback"] = None   # eligibility of a reviewer-feedback retry that would run now
        state["review_retry"] = None      # {"status", "reason", ...} when --review-retry looked at the unit
        if state["result"] == CLEAN:
            if self.cfg["review_retry"]:
                verdict = self.review_retry_for(rows)
                state["review_retry"] = verdict
                if verdict and verdict["status"] == "eligible":
                    # The unit stays a clean candidate. It is only not final until the one retry has a result.
                    state.update(terminal=False, review_feedback=verdict)
            return state
        if state["result"] == DEFERRED:
            return state
        if citation in self.cited and not self.cfg["include_cited"]:
            state.update(terminal=True, result=CITED)
            return state
        if self.cfg["feedback_retry"]:
            attempts = [r for r in rows if r["outcome"] not in NOTE_OUTCOMES]
            scoped = [r for r in attempts if not self.args.retry_refused or r.get("invocation_id") == self.invocation_id]
            done = [r for r in scoped if r.get("feedback_source_attempt") is not None
                    and r["outcome"] in MODEL_OUTCOMES]
            if done:  # one feedback attempt had a result: no further retry of any kind
                state.update(terminal=True, result=done[-1]["outcome"])
                return state
            eligibility = self.feedback_for(attempts)
            if eligibility and eligibility["eligible"]:
                state.update(terminal=False, result="pending", feedback=eligibility)
        return state

    def feedback_for(self, attempts: list[dict]) -> dict | None:
        """Eligibility of the unit's last attempt with a result (None = that attempt is not a plain refusal)."""
        results = [r for r in attempts if r["outcome"] not in NO_RESULT_OUTCOMES]
        if not results or results[-1]["outcome"] != REFUSED or results[-1].get("feedback_source_attempt") is not None:
            return None
        last = results[-1]
        key = (last["citation"], last["attempt"])
        if key not in self._eligibility:
            if self.registry is None:
                self.registry = load_check_registry(self.cfg["check_registry"])
            self._eligibility[key] = feedback_eligibility(last, self.cfg["feedback_allow"], self.cfg["feedback_deny"],
                                                          self.registry)
        return self._eligibility[key]

    def review_retry_for(self, rows: list[dict]) -> dict | None:
        """Reviewer-feedback retry verdict for a clean unit. None = the review verdict is not "no".

        At most one reviewer-feedback retry per unit, ever: every earlier invocation counts.
        """
        attempts = [r for r in rows if r["outcome"] not in NOTE_OUTCOMES]
        retries = [r for r in attempts if r.get("review_feedback_source_attempt") is not None]
        done = [r for r in retries if r["outcome"] not in NO_RESULT_OUTCOMES]
        if done:
            return {"status": "done", "reason": None, "source_attempt": done[-1]["review_feedback_source_attempt"],
                    "attempt": done[-1]["attempt"], "result": done[-1].get("review_retry_result")}
        if len([r for r in retries if r["outcome"] == INFRA]) > int(self.cfg["max_infra_retries_per_unit"]):
            return {"status": "infra_gave_up", "reason": "too many infrastructure failures of the review retry",
                    "source_attempt": retries[-1]["review_feedback_source_attempt"]}
        results = [r for r in attempts if r["outcome"] not in NO_RESULT_OUTCOMES]
        if not results or results[-1]["outcome"] != CLEAN or results[-1].get("generalist_review") != "no":
            return None
        last = results[-1]
        key = (last["citation"], last["attempt"])
        if key not in self._review_eligibility:
            self._review_eligibility[key] = review_retry_eligibility(last, self.root / "encodings.db")
        return self._review_eligibility[key]

    def record_review_note(self, row: dict) -> None:
        """One note record in results.jsonl when --review-retry did not start a retry for a clean unit
        whose review verdict is "no". The record says why (`review_retry_status`, `review_retry_reason`)."""
        if not self.cfg["review_retry"]:
            return
        citation = row["citation_path"]
        verdict = self.state_for(citation).get("review_retry")
        if not verdict or verdict["status"] not in ("refused", "not_eligible", "infra_gave_up"):
            return
        same = [r for r in self.rows_for(citation) if r["outcome"] == REVIEW_NOTE
                and r.get("review_retry_source_attempt") == verdict["source_attempt"]
                and r.get("review_retry_status") == verdict["status"]
                and r.get("review_retry_reason") == verdict["reason"]]
        if same:
            return
        info = self.unit_info[citation]
        now = utc_now()
        self.append_row({
            "schema": ATTEMPT_SCHEMA, "runner_version": RUNNER_VERSION, "run_name": self.cfg["run_name"],
            "invocation_id": self.invocation_id, "unit": slugify(citation), "citation": citation,
            "attempt": 0, "model_attempt_index": None, "started_utc": now, "ended_utc": now, "wall_s": 0,
            "exit_code": None, "outcome": REVIEW_NOTE, "infra_kind": None,
            "outcome_detail": "no reviewer-feedback retry was started; the unit keeps its clean candidate",
            "review_retry_status": verdict["status"], "review_retry_reason": verdict["reason"],
            "review_retry_source_attempt": verdict["source_attempt"],
            "review_retry_source_run_id": verdict.get("source_run_id"),
            "runtime_prefix": self.cfg["runtime_prefix"],
            "finding_categories": [], "validation_failure_counts": {}, "failed_checks": [],
            "review_findings_used": [], "feedback_source_attempt": None, "review_feedback_source_attempt": None,
            "target_path": info["target_path"],
        })
        self.log(f"NOTE  {citation}: no review retry ({verdict['status']}): {verdict['reason']}")

    def record_cited(self, row: dict) -> None:
        """One skip record in results.jsonl for a unit that a module on main already cites."""
        citation = row["citation_path"]
        modules = self.cited[citation]
        head = git_head(Path(self.cfg["policy_repo_path"])) or self.pins.get("policy_repo_head")
        previous = self.rows_for(citation)
        if previous and previous[-1]["outcome"] == CITED and previous[-1].get("citing_modules") == modules \
                and previous[-1].get("policy_repo_head") == head:
            return
        info = self.unit_info[citation]
        now = utc_now()
        self.append_row({
            "schema": ATTEMPT_SCHEMA, "runner_version": RUNNER_VERSION, "run_name": self.cfg["run_name"],
            "invocation_id": self.invocation_id, "unit": slugify(citation), "citation": citation,
            "attempt": 0, "model_attempt_index": None, "started_utc": now, "ended_utc": now, "wall_s": 0,
            "exit_code": None, "outcome": CITED, "infra_kind": None,
            "outcome_detail": "a RuleSpec module in the policy repo cites this exact corpus citation path; "
                              "no encoder call (override: --include-cited)",
            "citing_modules": modules, "policy_repo_head": head, "runtime_prefix": self.cfg["runtime_prefix"],
            "finding_categories": [], "validation_failure_counts": {}, "failed_checks": [],
            "review_findings_used": [], "feedback_source_attempt": None,
            "target_path": info["target_path"],
            "legacy_modules_on_main_from_worklist": info["legacy_modules_on_main_from_worklist"],
            "same_document_modules_in_policy_repo": info["same_document_modules_in_policy_repo"],
            "target_exists_in_policy_repo": info["target_exists_in_policy_repo"],
        })
        self.log(f"SKIP  {citation}: {CITED} by {', '.join(modules)}")

    def append_row(self, row: dict) -> None:
        self.rows.append(row)
        with open(self.root / "results.jsonl", "a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # -- tmp
    def make_tmpdir(self, name: str) -> str:
        path = Path(self.cfg["tmp_root"]) / name
        path.mkdir(parents=True, exist_ok=True)
        os.chmod(path, 0o700)
        return str(path)

    @staticmethod
    def remove_tmpdir(path: str) -> bool:
        """Remove the attempt TMPDIR when it is empty. Leftovers stay for inspection."""
        try:
            for dirpath, dirnames, filenames in os.walk(path, topdown=False):
                if not filenames:
                    os.rmdir(dirpath)
            return not os.path.exists(path)
        except OSError:
            return False

    # -- one attempt
    def feedback_files(self, slug: str, model_index: int) -> list[str]:
        files = list(self.cfg["review_findings"])
        if self.cfg["feedback_dir"] and model_index > 1:
            specific = os.path.join(self.cfg["feedback_dir"], f"{slug}.md")
            if os.path.isfile(specific):
                files.append(specific)
        return files

    def plan_attempt(self, row: dict) -> dict:
        citation = row["citation_path"]
        slug = slugify(citation)
        unit_dir = self.root / "units" / slug
        numbers = [int(m.group(1)) for p in unit_dir.glob("attempt-*") if (m := re.fullmatch(r"attempt-(\d+)", p.name))]
        numbers += [r["attempt"] for r in self.rows_for(citation)]
        attempt = max(numbers, default=0) + 1
        state = self.state_for(citation)
        model_index = state["model_attempts"] + 1
        attempt_dir = unit_dir / f"attempt-{attempt}"
        tmpdir = os.path.join(self.cfg["tmp_root"], f"a{len(self.rows) + 1:04d}-{attempt}")
        findings = self.feedback_files(slug, model_index)
        authored_findings = list(findings)
        required_imports = parse_required_imports(row)[0]
        feedback = state.get("feedback")
        feedback_path = str(attempt_dir / FEEDBACK_FILE_NAME) if feedback else None
        if feedback_path:
            findings.append(feedback_path)
        review = state.get("review_feedback")
        review_path = str(attempt_dir / REVIEW_FEEDBACK_FILE_NAME) if review else None
        if review_path:
            findings.append(review_path)
        cmd = build_command(self.cfg, citation, attempt_dir, self.pins.get("engine_ref") or "", findings,
                            required_imports=required_imports)
        env = child_env(self.cfg, tmpdir)
        assert_safe(cmd, env, self.cfg)
        argv = [sys.executable, "-I", self.fake] + cmd if self.fake else cmd
        return {"citation": citation, "slug": slug, "attempt": attempt, "model_index": model_index,
                "attempt_dir": attempt_dir, "tmpdir": tmpdir, "cmd": cmd, "argv": argv, "env": env,
                "review_findings": findings, "authored_findings": authored_findings,
                "required_imports": required_imports, "feedback": feedback, "feedback_path": feedback_path,
                "review_feedback": review, "review_feedback_path": review_path}

    def discard_orphans(self, row: dict) -> None:
        """An attempt folder with no row in results.jsonl (crash or kill -9) moves to discarded/."""
        citation = row["citation_path"]
        unit_dir = self.root / "units" / slugify(citation)
        known = {r["attempt"] for r in self.rows_for(citation)}
        for path in sorted(unit_dir.glob("attempt-*")):
            match = re.fullmatch(r"attempt-(\d+)", path.name)
            if match and int(match.group(1)) not in known:
                dest = self.root / "discarded" / f"{slugify(citation)}-{path.name}-{int(time.time())}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(dest))
                self.log(f"discarded orphan attempt folder {path} -> {dest}")

    def run_attempt(self, row: dict) -> dict:
        plan = self.plan_attempt(row)
        # Checked again here: a findings file can appear or change after the preflight.
        problems = self.required_import_problems(row, plan["authored_findings"])
        if problems:
            raise RequiredImportsError("required imports: " + "; ".join(problems))
        required_imports_used = [{"path": path, "sha256": sha256_file(Path(self.cfg["policy_repo_path"]) / path)}
                                 for path in plan["required_imports"]]
        attempt_dir: Path = plan["attempt_dir"]
        attempt_dir.mkdir(parents=True, exist_ok=False)
        feedback = plan["feedback"]
        if feedback:
            # The encoder accepts an explicit findings file outside the policy repo, so the file stays in
            # the attempt folder and nothing is written to the worktree.
            Path(plan["feedback_path"]).write_text(feedback["content"], encoding="utf-8")
            if sha256_file(Path(plan["feedback_path"])) != feedback["sha256"]:
                raise RuntimeError(f"feedback file {plan['feedback_path']} does not have the planned content")
        review = plan["review_feedback"]
        if review:
            # Same place as the validator feedback file: the attempt folder, never the policy repo worktree.
            Path(plan["review_feedback_path"]).write_text(review["content"], encoding="utf-8")
            if sha256_file(Path(plan["review_feedback_path"])) != review["sha256"]:
                raise RuntimeError(f"review feedback file {plan['review_feedback_path']} does not have the "
                                   f"planned content")
        self.make_tmpdir(os.path.basename(plan["tmpdir"]))
        policy_head = git_head(Path(self.cfg["policy_repo_path"])) or self.pins.get("policy_repo_head")
        timing = {"command": plan["argv"], "environment": plan["env"], "cwd": str(self.root),
                  "start_utc": utc_now(), "timeout_seconds": float(self.cfg["timeout_min"]) * 60}
        write_atomic(attempt_dir / "timing.json", json.dumps(timing, indent=2) + "\n")
        self.log(f"START {plan['citation']} attempt {plan['attempt']} (model attempt {plan['model_index']})"
                 + (f" FEEDBACK RETRY from attempt {feedback['source_attempt']}" if feedback else "")
                 + (f" REVIEW RETRY from attempt {review['source_attempt']}" if review else ""))
        t0 = time.monotonic()
        deadline = t0 + float(self.cfg["timeout_min"]) * 60
        timed_out = interrupted = False
        with open(attempt_dir / "console.log", "xb") as console:
            proc = subprocess.Popen(plan["argv"], cwd=self.root, env=plan["env"], stdout=console,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            while True:
                try:
                    proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if self.interrupted or time.monotonic() >= deadline:
                    interrupted, timed_out = self.interrupted, not self.interrupted
                    self.kill_group(proc)
                    break
        wall = time.monotonic() - t0
        exit_code = proc.returncode
        timing.update(end_utc=utc_now(), wall_seconds=round(wall, 3), exit_code=exit_code, timed_out=timed_out,
                      interrupted=interrupted)
        write_atomic(attempt_dir / "timing.json", json.dumps(timing, indent=2) + "\n")
        tmp_removed = self.remove_tmpdir(plan["tmpdir"])
        worktree_changes = git_status_lines(Path(self.cfg["policy_repo_path"])) if feedback or review else None

        console_text = (attempt_dir / "console.log").read_text(errors="replace")
        issues_path = attempt_dir / "rejected" / "issues.json"
        issues = read_json(issues_path) if issues_path.is_file() else None
        if issues_path.is_file() and not isinstance(issues, dict):
            issues = {}
        console = parse_console(console_text)
        db_row = read_db_row(self.root / "encodings.db", console["run_id"])
        tail = expected_candidate_tail(row)
        verdict = classify(timed_out=timed_out, interrupted=interrupted, exit_code=exit_code,
                           console_text=console_text, db_row=db_row, issues=issues, attempt_dir=attempt_dir, tail=tail)
        refusal = required_import_refusal(console_text, exit_code) if plan["required_imports"] else None
        if refusal and db_row is None and not interrupted and not timed_out:
            # Before the other infrastructure patterns: a module path such as 401.yaml is no login error.
            verdict.update(outcome=INFRA, infra_kind="required_import", outcome_detail=refusal)
        evidence = self.copy_evidence(attempt_dir, verdict, tail)
        candidate = Path(verdict["candidate_file"]) if verdict["candidate_file"] else None
        tests = Path(verdict["tests_file"]) if verdict["tests_file"] else None
        is_clean = verdict["outcome"] == CLEAN
        cases = None
        tests_for_count = tests if tests else next(iter(sorted((attempt_dir / "rejected").glob("**/*.test.yaml"))), None)
        if tests_for_count and tests_for_count.is_file():
            cases = len(re.findall(r"^- name:", tests_for_count.read_text(errors="replace"), re.M))
        info = self.unit_info[plan["citation"]]
        review_result = review_detail = None
        if review and verdict["outcome"] not in NO_RESULT_OUTCOMES:
            # The retry replaces the candidate only if it is clean AND (its review verdict is yes OR its
            # score is higher). In every other case the unit keeps the earlier clean candidate.
            score, old = verdict["generalist_score"], review["source_score"]
            better = is_clean and (verdict["generalist_review"] == "yes"
                                   or (score is not None and old is not None and score > old))
            review_result = REVIEW_REPLACED if better else REVIEW_NOT_BETTER
            review_detail = (f"retry attempt {plan['attempt']}: {verdict['outcome']}, review "
                             f"{verdict['generalist_review']}, score {score}; source attempt "
                             f"{review['source_attempt']}: review {review['source_review']}, score {old}")
        result = {
            "schema": ATTEMPT_SCHEMA, "runner_version": RUNNER_VERSION, "run_name": self.cfg["run_name"],
            "invocation_id": self.invocation_id, "unit": plan["slug"], "citation": plan["citation"],
            "attempt": plan["attempt"],
            "model_attempt_index": plan["model_index"] if verdict["outcome"] in MODEL_OUTCOMES + (CLEAN,) else None,
            "started_utc": timing["start_utc"], "ended_utc": timing["end_utc"], "wall_s": round(wall, 1),
            "exit_code": exit_code, "outcome": verdict["outcome"], "infra_kind": verdict["infra_kind"],
            "outcome_detail": verdict["outcome_detail"], "run_id": verdict["run_id"],
            "encoder_version": (db_row or {}).get("axiom_encode_version") or self.pins.get("encoder_version"),
            "encoder_commit": self.pins.get("encoder_commit"), "runtime_prefix": self.cfg["runtime_prefix"],
            "model": self.cfg["model"], "corpus_ref": self.pins.get("corpus_ref"),
            "engine_ref": self.pins.get("engine_ref"), "policy_repo_head": policy_head,
            "status": verdict["status"], "primary_error": verdict["primary_error"],
            "compile": verdict["compile"], "ci": verdict["ci"],
            "finding_categories": verdict["finding_categories"],
            "validation_failure_counts": verdict["validation_failure_counts"],
            "failed_checks": verdict["failed_checks"], "failed_check_count": len(verdict["finding_categories"]),
            "generalist_review": verdict["generalist_review"], "generalist_score": verdict["generalist_score"],
            "review_clean": bool(is_clean and verdict["generalist_review"] == "yes"),
            "companion_case_count": cases, "unexpected_accesses": verdict["unexpected_accesses"],
            "input_tokens": (db_row or {}).get("input_tokens"), "output_tokens": (db_row or {}).get("output_tokens"),
            "cache_read_tokens": (db_row or {}).get("cache_read_tokens"),
            "source_chars": int(row["source_chars"]) if (row.get("source_chars") or "").isdigit() else None,
            "date_silent": {"True": True, "False": False}.get(row.get("date_silent_manual", "")),
            "candidate_path": evidence.get("candidate") if is_clean else None,
            "candidate_sha256": sha256_file(candidate) if is_clean and candidate else (issues or {}).get("rulespec_sha256"),
            "tests_sha256": sha256_file(tests) if is_clean and tests else (issues or {}).get("tests_sha256"),
            "rejected_candidate_path": evidence.get("rejected_candidate"),
            "rejected_issues_path": evidence.get("issues"),
            "source_metadata_path": evidence.get("source_metadata"),
            "attempt_dir": str(attempt_dir), "console_log_path": str(attempt_dir / "console.log"),
            "review_findings_used": [{"path": path, "sha256": sha256_file(Path(path))}
                                     for path in plan["review_findings"]],
            # The modules that the command named as required imports, with their bytes before the start.
            "required_imports_used": required_imports_used,
            "feedback_source_attempt": feedback["source_attempt"] if feedback else None,
            "feedback_finding_ids": feedback["finding_ids"] if feedback else None,
            "feedback_check_registry_sha256": self.registry["sha256"] if feedback and self.registry else None,
            # Reviewer-feedback retry (--review-retry). All None on any other attempt.
            "review_feedback_source_attempt": review["source_attempt"] if review else None,
            "review_feedback_source_run_id": review["source_run_id"] if review else None,
            "review_feedback_reviewers": review["reviewers"] if review else None,
            "review_feedback_finding_count": len(review["findings"]) if review else None,
            "review_feedback_file": ({"path": plan["review_feedback_path"],
                                      "sha256": sha256_file(Path(plan["review_feedback_path"]))} if review else None),
            "review_retry_result": review_result, "review_retry_detail": review_detail,
            # None = not a feedback or review attempt, or the policy repo is not a git checkout.
            "policy_repo_clean_after": (not worktree_changes) if worktree_changes is not None else None,
            "policy_repo_changes_after": worktree_changes[:20] if worktree_changes else [],
            "tmpdir_removed": tmp_removed,
            "target_path": info["target_path"],
            "legacy_modules_on_main_from_worklist": info["legacy_modules_on_main_from_worklist"],
            "same_document_modules_in_policy_repo": info["same_document_modules_in_policy_repo"],
            "target_exists_in_policy_repo": info["target_exists_in_policy_repo"],
        }
        write_atomic(attempt_dir / "result.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
        self.append_row(result)
        extra = f" {verdict['infra_kind']}" if verdict["infra_kind"] else ""
        if verdict["outcome"] == REFUSED:
            extra = " " + ";".join(verdict["finding_categories"])[:200]
        if is_clean:
            extra = f" generalist_review={verdict['generalist_review']} score={verdict['generalist_score']}"
        if review_result:
            extra += f" {review_result}"
        self.log(f"END   {plan['citation']} attempt {plan['attempt']}: {verdict['outcome']}{extra} "
                 f"({round(wall)} s, exit {exit_code})")
        return result

    def kill_group(self, proc: subprocess.Popen) -> None:
        """SIGTERM to the whole process group, then SIGKILL after the grace time."""
        for sig, wait in ((signal.SIGTERM, float(self.cfg["kill_grace_seconds"])), (signal.SIGKILL, 30.0)):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass

    @staticmethod
    def copy_evidence(attempt_dir: Path, verdict: dict, tail: str) -> dict:
        """Copies of candidate, companion tests, issues and source metadata in <attempt>/evidence/."""
        evidence_dir = attempt_dir / "evidence"
        out = {}

        def copy(src: Path | None, name: str, key: str | None = None) -> None:
            if src and src.is_file():
                dest = evidence_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                if key:
                    out[key] = str(dest)

        if verdict["candidate_file"]:
            candidate = Path(verdict["candidate_file"])
            copy(candidate, f"candidate/{candidate.name}", "candidate")
            copy(Path(verdict["tests_file"]) if verdict["tests_file"] else None,
                 f"candidate/{candidate.name[:-5]}.test.yaml", "tests")
            copy(candidate.with_name(candidate.name[:-5] + ".repair.json"), f"candidate/{candidate.name[:-5]}.repair.json")
        rejected = attempt_dir / "rejected"
        copy(rejected / "issues.json", "rejected/issues.json", "issues")
        rejected_yaml = rejected / tail
        copy(rejected_yaml, f"rejected/{rejected_yaml.name}", "rejected_candidate")
        copy(rejected_yaml.with_name(rejected_yaml.name[:-5] + ".test.yaml"),
             f"rejected/{rejected_yaml.name[:-5]}.test.yaml", "rejected_tests")
        for workspace in sorted((attempt_dir / "generated").glob("_eval_workspaces/*/*/workspace")):
            copy(workspace / "source-metadata.json", "source/source-metadata.json", "source_metadata")
            copy(workspace / "context-manifest.json", "source/context-manifest.json")
            copy(workspace / "provision-metadata.txt", "source/provision-metadata.txt")
            copy(workspace / "publisher-history-notes.txt", "source/publisher-history-notes.txt")
            copy(workspace / "source.txt", "source/source.txt")
            copy(workspace / "surrounding-context.txt", "source/surrounding-context.txt")
            break
        return out

    # -- summary
    def summarize(self) -> dict:
        max_attempts = int(self.cfg["max_attempts"])
        units = []
        for row in self.units:
            citation = row["citation_path"]
            rows = [r for r in self.rows_for(citation) if r["outcome"] not in NOTE_OUTCOMES]
            notes = [r for r in self.rows_for(citation) if r["outcome"] == REVIEW_NOTE]
            state = self.state_for(citation)
            categories = sorted({c for r in rows for c in r.get("finding_categories") or []})
            clean = chosen_clean_row(rows)
            review_rows = [r for r in rows if r.get("review_feedback_source_attempt") is not None]
            review_done = [r for r in review_rows if r.get("review_retry_result")]
            verdict = state.get("review_retry")
            if review_done:
                review_status, review_reason = review_done[-1]["review_retry_result"], review_done[-1].get(
                    "review_retry_detail")
            elif verdict:
                review_status, review_reason = verdict["status"], verdict.get("reason")
            elif notes:
                review_status, review_reason = notes[-1]["review_retry_status"], notes[-1]["review_retry_reason"]
            else:
                review_status = review_reason = None
            info = self.unit_info[citation]
            units.append({
                "citation": citation, "unit": slugify(citation), "result": state["result"],
                "terminal": state["terminal"], "attempts_used": state["attempts_used"],
                "model_attempts": state["model_attempts"], "last_outcome": state["last_outcome"],
                "ever_clean": state["ever_clean"], "finding_categories": categories,
                "generalist_review": clean["generalist_review"] if clean else None,
                "generalist_score": clean["generalist_score"] if clean else None,
                "review_clean": bool(clean and clean["review_clean"]),
                "candidate_path": clean["candidate_path"] if clean else None,
                "wall_s": round(sum(r.get("wall_s") or 0 for r in rows), 1),
                "citing_modules_on_main": self.cited.get(citation, []),
                "feedback_attempts": [r["attempt"] for r in rows if r.get("feedback_source_attempt") is not None],
                "candidate_attempt": clean["attempt"] if clean else None,
                "review_retry_attempts": [r["attempt"] for r in review_rows],
                "review_retry_status": review_status, "review_retry_reason": review_reason,
                **info,
            })
        selected = {u["citation"] for u in units}
        rows = [r for r in self.rows if r["citation"] in selected and r["outcome"] not in NOTE_OUTCOMES]
        by_attempts = collections.Counter(c for r in rows for c in r.get("finding_categories") or [])
        by_units = collections.Counter(c for u in units for c in u["finding_categories"])
        clean_units = [u for u in units if u["result"] == CLEAN]
        clean_rows = {u["citation"]: chosen_clean_row([r for r in rows if r["citation"] == u["citation"]])
                      for u in clean_units}
        review_attempts = [r for r in rows if r.get("review_feedback_source_attempt") is not None]
        review_status_counts = collections.Counter(u["review_retry_status"] for u in units if u["review_retry_status"])
        summary = {
            "schema": SUMMARY_SCHEMA, "runner_version": RUNNER_VERSION, "run_name": self.cfg["run_name"],
            "generated_at_utc": utc_now(), "run_state": dict(self.run_state),
            "config": {"runtime_prefix": self.cfg["runtime_prefix"], "encoder_version": self.pins.get("encoder_version"),
                       "encoder_commit": self.pins.get("encoder_commit"), "model": self.cfg["model"],
                       "corpus_ref": self.pins.get("corpus_ref"), "engine_ref": self.pins.get("engine_ref"),
                       "policy_repo_head": self.pins.get("policy_repo_head"), "max_attempts": max_attempts,
                       "timeout_min": float(self.cfg["timeout_min"]), "worklist": self.cfg["worklist"],
                       "selection": self.cfg["selection"], "fake_encoder": bool(self.fake)},
            "totals": {"units_selected": len(units), "units_done": sum(u["terminal"] for u in units),
                       "units_pending": sum(not u["terminal"] for u in units), "attempts": len(rows),
                       "wall_s": round(sum(r.get("wall_s") or 0 for r in rows), 1)},
            "units_by_result": dict(sorted(collections.Counter(u["result"] for u in units).items())),
            "attempts_by_outcome": dict(sorted(collections.Counter(r["outcome"] for r in rows).items())),
            "clean_by_generalist_review": dict(sorted(collections.Counter(
                u["generalist_review"] or "absent" for u in clean_units).items())),
            "finding_categories": [{"category": c, "attempts": n, "units": by_units.get(c, 0)}
                                   for c, n in sorted(by_attempts.items(), key=lambda kv: (-kv[1], kv[0]))],
            # Readable name per category key. The key (the encoder's own class) stays the group id.
            "finding_category_labels": {c: category_label(c) for c in sorted(by_attempts)},
            # Every selected unit that a RuleSpec module in the policy repo cites by its exact corpus
            # citation path. A person must decide if the main module covers the whole block.
            "already_cited_on_main": {
                "skip_active": not self.cfg["include_cited"],
                "units": [{"citation": u["citation"], "result": u["result"],
                           "citing_modules": u["citing_modules_on_main"]}
                          for u in units if u["citing_modules_on_main"]]},
            "feedback_retry": {
                "active": bool(self.cfg["feedback_retry"]), "allow": list(self.cfg["feedback_allow"]),
                "deny": list(self.cfg["feedback_deny"]),
                "attempts": [{"citation": r["citation"], "attempt": r["attempt"],
                              "feedback_source_attempt": r["feedback_source_attempt"], "outcome": r["outcome"],
                              "finding_ids": r.get("feedback_finding_ids"),
                              "review_findings_used": r.get("review_findings_used")}
                             for r in rows if r.get("feedback_source_attempt") is not None]},
            # Reviewer-feedback retries (--review-retry): one extra attempt for a clean candidate whose
            # review verdict is "no". A retry never makes a clean unit refused.
            "review_retry": {
                "active": bool(self.cfg["review_retry"]),
                "counts": {
                    "attempts": len(review_attempts),
                    "units_with_a_retry_result": review_status_counts.get(REVIEW_REPLACED, 0)
                    + review_status_counts.get(REVIEW_NOT_BETTER, 0),
                    "replaced": review_status_counts.get(REVIEW_REPLACED, 0),
                    "not_better": review_status_counts.get(REVIEW_NOT_BETTER, 0),
                    "eligible_not_run_yet": review_status_counts.get("eligible", 0),
                    "refused_no_exact_findings": review_status_counts.get("refused", 0),
                    "not_eligible": review_status_counts.get("not_eligible", 0),
                    "infra_gave_up": review_status_counts.get("infra_gave_up", 0)},
                "attempts": [{"citation": r["citation"], "attempt": r["attempt"],
                              "review_feedback_source_attempt": r["review_feedback_source_attempt"],
                              "outcome": r["outcome"], "generalist_review": r.get("generalist_review"),
                              "generalist_score": r.get("generalist_score"),
                              "review_retry_result": r.get("review_retry_result"),
                              "review_retry_detail": r.get("review_retry_detail"),
                              "reviewers": r.get("review_feedback_reviewers"),
                              "review_feedback_file": r.get("review_feedback_file")} for r in review_attempts],
                "units_without_a_retry": [{"citation": u["citation"], "status": u["review_retry_status"],
                                           "reason": u["review_retry_reason"]} for u in units
                                          if u["review_retry_status"] in ("refused", "not_eligible", "infra_gave_up",
                                                                          "eligible")]},
            "clean_candidates": [{
                "citation": u["citation"], "attempt": clean_rows[u["citation"]]["attempt"],
                "generalist_review": u["generalist_review"], "generalist_score": u["generalist_score"],
                "review_clean": u["review_clean"], "candidate_path": u["candidate_path"],
                "candidate_sha256": clean_rows[u["citation"]]["candidate_sha256"],
                "tests_sha256": clean_rows[u["citation"]]["tests_sha256"],
                "companion_case_count": clean_rows[u["citation"]]["companion_case_count"],
                "target_path": u["target_path"],
                "legacy_modules_on_main_from_worklist": u["legacy_modules_on_main_from_worklist"],
                "same_document_modules_in_policy_repo": u["same_document_modules_in_policy_repo"],
                "target_exists_in_policy_repo": u["target_exists_in_policy_repo"],
            } for u in clean_units],
            "units": units,
        }
        return summary

    def write_summary(self) -> None:
        s = self.summarize()
        write_atomic(self.root / "summary.json", json.dumps(s, indent=2, sort_keys=True) + "\n")
        c, t = s["config"], s["totals"]
        lines = [
            f"# Bulk encode run `{s['run_name']}`", "",
            f"Updated {local_now()}. State: **{s['run_state']['status']}**"
            + (f" ({s['run_state']['reason']})" if s["run_state"]["reason"] else "") + ".", "",
            f"- Runtime: `{c['runtime_prefix']}` (encoder {c['encoder_version']}, commit {c['encoder_commit']})"
            + (" **FAKE ENCODER, test data**" if c["fake_encoder"] else ""),
            f"- Model: `{c['model']}`; max attempts per unit {c['max_attempts']}; timeout {c['timeout_min']:g} min",
            f"- Pins: corpus `{c['corpus_ref']}`, engine `{c['engine_ref']}`, policy repo `{c['policy_repo_head']}`",
            f"- Units: {t['units_selected']} selected, {t['units_done']} done, {t['units_pending']} pending; "
            f"{t['attempts']} attempts; {t['wall_s'] / 60:.1f} min encode time", "",
            "## Units by result", "", "| Result | Units |", "|---|---:|",
        ]
        lines += [f"| {k} | {v} |" for k, v in s["units_by_result"].items()]
        lines += ["", "## Attempts by outcome", "", "| Outcome | Attempts |", "|---|---:|"]
        lines += [f"| {k} | {v} |" for k, v in s["attempts_by_outcome"].items()]
        lines += ["", "## Top finding categories (refused attempts)", "", "| Category | Attempts | Units |",
                  "|---|---:|---:|"]
        lines += [f"| `{s['finding_category_labels'][f['category']]}` | {f['attempts']} | {f['units']} |"
                  for f in s["finding_categories"][:20]] \
            or ["| (none) | 0 | 0 |"]
        lines += ["", "An `untyped/...` name is the runner's readable name for an encoder message class that has "
                      "no check id. `summary.json` maps the encoder's own key to it (`finding_category_labels`)."]
        cited = s["already_cited_on_main"]
        lines += ["", "## Already cited on main", "",
                  "A RuleSpec module in the policy repo cites the exact corpus citation path of these units. "
                  + ("The runner does not encode them (result `already_cited_on_main`)." if cited["skip_active"]
                     else "`--include-cited` is on: the runner does not skip them.")
                  + " A person must decide if the main module covers the whole block.", "",
                  "| Citation | Result | Citing modules on main |", "|---|---|---|"]
        lines += [f"| `{u['citation']}` | {u['result']} | {', '.join(f'`{m}`' for m in u['citing_modules'])} |"
                  for u in cited["units"]] or ["| (none) | | |"]
        feedback = s["feedback_retry"]
        if feedback["active"] or feedback["attempts"]:
            lines += ["", "## Automatic validator-feedback retries", "",
                      "One extra attempt with a findings file made mechanically from the validator output of the "
                      "refused attempt. Only for units whose findings are all on the allow-list.", "",
                      "| Citation | Attempt | Source attempt | Outcome | Findings file (SHA-256) |",
                      "|---|---:|---:|---|---|"]
            for a in feedback["attempts"]:
                files = "; ".join(f"`{f['path']}` ({(f['sha256'] or '')[:12]})" for f in a["review_findings_used"] or [])
                lines.append(f"| `{a['citation']}` | {a['attempt']} | {a['feedback_source_attempt']} | "
                             f"{a['outcome']} | {files} |")
            if not feedback["attempts"]:
                lines.append("| (none) | | | | |")
        review = s["review_retry"]
        if review["active"] or review["attempts"] or review["units_without_a_retry"]:
            n = review["counts"]
            lines += ["", "## Automatic reviewer-feedback retries", "",
                      "One extra attempt for a clean candidate whose review verdict is `no`, with a file that is an "
                      "automatic copy of the blocking findings of the reviewers that did not pass. The retry "
                      "replaces the candidate only if it is clean and its verdict is `yes` or its score is higher "
                      "(`review_retry_replaced`); in every other case the unit keeps its earlier clean candidate "
                      "(`review_retry_not_better`).", "",
                      f"- Retry attempts: {n['attempts']}; replaced: {n['replaced']}; not better: {n['not_better']}",
                      f"- No retry: {n['refused_no_exact_findings']} refused (reviewer findings not identified "
                      f"exactly), {n['not_eligible']} not eligible (no blocking finding), {n['infra_gave_up']} "
                      f"infrastructure gave up; eligible and not run yet: {n['eligible_not_run_yet']}", "",
                      "| Citation | Attempt | Source attempt | Outcome | Review | Score | Result | Reviewers | "
                      "Findings file (SHA-256) |", "|---|---:|---:|---|---|---:|---|---|---|"]
            for a in review["attempts"]:
                f = a["review_feedback_file"] or {}
                lines.append(f"| `{a['citation']}` | {a['attempt']} | {a['review_feedback_source_attempt']} | "
                             f"{a['outcome']} | {a['generalist_review']} | "
                             f"{a['generalist_score'] if a['generalist_score'] is not None else ''} | "
                             f"{a['review_retry_result'] or ''} | {', '.join(a['reviewers'] or [])} | "
                             f"`{f.get('path')}` ({(f.get('sha256') or '')[:12]}) |")
            if not review["attempts"]:
                lines.append("| (none) | | | | | | | | |")
            if review["units_without_a_retry"]:
                lines += ["", "| Citation | No retry: status | Reason |", "|---|---|---|"]
                lines += [f"| `{u['citation']}` | {u['status']} | {u['reason'] or ''} |"
                          for u in review["units_without_a_retry"]]
        lines += ["", "## Clean candidates", "",
                  "A clean candidate passed compile and CI locally. It is not signed, not applied and not published. "
                  "`generalist_review` is a separate verdict: only `yes` is review-clean.", "",
                  "| Citation | Attempt | generalist_review | Score | Cases | Existing main modules, same document |",
                  "|---|---:|---|---:|---:|---|"]
        for cand in s["clean_candidates"]:
            modules = cand["same_document_modules_in_policy_repo"]
            if modules is None:
                modules = cand["legacy_modules_on_main_from_worklist"]
            names = ", ".join(f"`{os.path.basename(m)}`" for m in modules) or "none"
            lines.append(f"| `{cand['citation']}` | {cand['attempt']} | {cand['generalist_review']} | "
                         f"{cand['generalist_score'] if cand['generalist_score'] is not None else ''} | "
                         f"{cand['companion_case_count'] if cand['companion_case_count'] is not None else ''} | "
                         f"{names} |")
        if not s["clean_candidates"]:
            lines.append("| (none) | | | | | |")
        lines += ["", "## All units", "", "| Citation | Result | Attempts | Findings |", "|---|---|---:|---|"]
        for u in s["units"]:
            lines.append(f"| `{u['citation']}` | {u['result']} | {u['attempts_used']} | "
                         f"{'; '.join(category_label(c) for c in u['finding_categories'])} |")
        lines += ["", "Files: `results.jsonl` (one row per attempt), `results.csv`, `summary.json`, "
                      "`units/<unit>/attempt-<n>/` (console.log, timing.json, result.json, evidence/)."]
        write_atomic(self.root / "summary.md", "\n".join(lines) + "\n")
        fields = []
        for r in self.rows:
            fields += [k for k in r if k not in fields]
        with open(self.root / "results.csv.tmp", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for r in self.rows:
                writer.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else json.dumps(v, sort_keys=True)
                                     if isinstance(v, dict) else v) for k, v in r.items()})
        (self.root / "results.csv.tmp").replace(self.root / "results.csv")

    # -- control
    def stop_reason(self) -> str | None:
        if self.interrupted:
            return "interrupted by signal"
        if (self.root / "STOP").exists():
            return "STOP file"
        if self.args.stop_at and datetime.datetime.now() >= datetime.datetime.fromisoformat(self.args.stop_at):
            return f"stop-at {self.args.stop_at}"
        return None

    def sleep(self, seconds: float) -> str | None:
        """Sleep in short steps. Returns a stop reason if one appears."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            reason = self.stop_reason()
            if reason:
                return reason
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))
        return self.stop_reason()

    def abort(self, reason: str) -> int:
        (self.root / "ABORTED").write_text(f"{local_now()} {reason}\n")
        self.run_state = {"status": "aborted", "reason": reason}
        self.log(f"ABORT: {reason}")
        self.write_summary()
        return EXIT_ABORTED

    def stopped(self, reason: str) -> int:
        self.run_state = {"status": "stopped", "reason": reason}
        self.log(f"STOP: {reason}")
        self.write_summary()
        return EXIT_INTERRUPTED if self.interrupted else EXIT_STOPPED

    def dry_run(self) -> int:
        cfg = self.cfg
        print(f"# DRY RUN ({local_now()}). Nothing is started. No model call, no file is written.")
        print(f"# runner {RUNNER_VERSION}; config {self.args.config}; output root {self.root}")
        print(f"# arguments: {shlex.join(sys.argv[1:])}")
        problems = self.preflight(report_only=True)
        auth = check_auth(Path(cfg["auth"]["codex_auth_file"]), os.environ, None)
        print(f"# auth pre-check (file and environment only; `codex login status` runs only in a real run): "
              f"ok={auth['ok']} auth_mode={auth.get('codex_auth_mode')!r} "
              f"api_key_in_auth_file={auth.get('codex_auth_json_has_api_key')} "
              f"forbidden_env_names={auth['forbidden_env_names']}")
        for problem in auth["problems"]:
            print(f"#   AUTH PROBLEM (a real run refuses to start): {problem}")
        for problem in problems:
            print(f"#   PREFLIGHT PROBLEM (a real run refuses to start): {problem}")
        print(f"# pins: {json.dumps(self.pins, sort_keys=True)}")
        print(f"# selection: filters={cfg['selection']['filters']} require_status={cfg['selection']['require_status']!r}"
              f" only={self.args.only or None}; {len(self.units)} units selected")
        print(f"# cwd for every command: {self.root}")
        print("# The auth file and the auth outbox are passed as paths only. Their content is never shown.")
        print(f"# cited on main: {len(self.cited)} of {len(self.units)} selected units are cited by a RuleSpec module "
              f"in the policy repo; skip is {'OFF (--include-cited)' if cfg['include_cited'] else 'ON'}")
        for citation, modules in self.cited.items():
            print(f"#   {citation} <- {', '.join(modules)}")
        if cfg["feedback_retry"]:
            registry = self.registry or load_check_registry(cfg["check_registry"])
            print(f"# feedback retry: ON. check registry {registry['path']} (sha256 {registry['sha256']})")
            print(f"#   allow: {cfg['feedback_allow']}")
            print(f"#   deny (always wins): {cfg['feedback_deny']}")
            eligible, other = [], []
            for row in self.units:
                citation = row["citation_path"]
                state = self.state_for(citation)
                if state["feedback"]:
                    eligible.append(citation)
                elif state["result"] not in (CLEAN, DEFERRED):
                    attempts = [r for r in self.rows_for(citation) if r["outcome"] != CITED]
                    verdict = self.feedback_for(attempts)
                    if state["result"] == CITED:
                        reason = "already cited on main (skipped before the feedback check)"
                    elif verdict is None:
                        reason = "the last attempt with a result is not a plain refusal" if attempts else "no attempt"
                    else:
                        reason = verdict["reason"] or "a feedback attempt already has a result"
                    other.append((citation, reason))
            print(f"# feedback retry ELIGIBLE units ({len(eligible)}):")
            for citation in eligible:
                print(f"#   {citation}")
            print(f"# feedback retry NOT eligible ({len(other)}):")
            for citation, reason in other:
                print(f"#   {citation}: {reason}")
        if cfg["review_retry"]:
            print(f"# review retry: ON. Reviewer findings come from {self.root / 'encodings.db'} (encoding_runs."
                  f"review_results_json), row found by the encoder run id of the attempt; at most one per unit, ever.")
            eligible, other = [], []
            for row in self.units:
                citation = row["citation_path"]
                state = self.state_for(citation)
                verdict = state.get("review_retry")
                if state["review_feedback"]:
                    eligible.append((citation, verdict))
                elif state["result"] == CLEAN:
                    if verdict is None:
                        reason = "the review verdict of the clean candidate is not no"
                    elif verdict["status"] == "done":
                        reason = (f"a review retry already has a result (attempt {verdict['attempt']}: "
                                  f"{verdict['result']})")
                    else:
                        reason = f"{verdict['status']}: {verdict['reason']}"
                    other.append((citation, reason))
            print(f"# review retry ELIGIBLE units ({len(eligible)}):")
            for citation, verdict in eligible:
                print(f"#   {citation} (attempt {verdict['source_attempt']}, run id {verdict['source_run_id']}, "
                      f"score {verdict['source_score']}, reviewers {verdict['reviewers']})")
            print(f"# review retry NOT eligible, clean units ({len(other)}):")
            for citation, reason in other:
                print(f"#   {citation}: {reason}")
        shown = 0
        for row in self.units:
            citation = row["citation_path"]
            state = self.state_for(citation)
            info = self.unit_info[citation]
            if state["result"] == CITED:
                print(f"\n# SKIP {citation}: {CITED} by {', '.join(self.cited[citation])} (no encoder call)")
                continue
            if state["terminal"]:
                print(f"\n# SKIP {citation}: already {state['result']} ({state['attempts_used']} attempts)")
                continue
            if self.args.max_units and shown >= self.args.max_units:
                break
            shown += 1
            plan = self.plan_attempt(row)
            budget = ("one automatic feedback retry, outside the attempt budget if the budget is used"
                      if plan["feedback"] else
                      "one automatic reviewer-feedback retry, outside the attempt budget; the unit keeps its clean "
                      "candidate unless the retry is better" if plan["review_feedback"]
                      else f"of at most {cfg['max_attempts']} model attempts")
            print(f"\n# UNIT {shown}: {citation}  (attempt {plan['attempt']}: {budget}; "
                  f"timeout {cfg['timeout_min']:g} min)")
            print(f"#   attempt folder: {plan['attempt_dir']}")
            if plan["feedback"]:
                fb = plan["feedback"]
                print(f"#   FEEDBACK RETRY from attempt {fb['source_attempt']}; finding ids: {fb['finding_ids']}")
                print(f"#   findings file (written at the start of the attempt): {plan['feedback_path']}")
                print(f"#   sha256 {fb['sha256']}; double-quoted phrases (the encoder protects them as proof "
                      f"excerpts): {fb['double_quoted_phrases']}")
                print(f"# ----- BEGIN {FEEDBACK_FILE_NAME} ({citation}) -----")
                print(fb["content"], end="")
                print(f"# ----- END {FEEDBACK_FILE_NAME} -----")
            if plan["review_feedback"]:
                rv = plan["review_feedback"]
                print(f"#   REVIEW RETRY from attempt {rv['source_attempt']} (encoder run id {rv['source_run_id']}, "
                      f"review {rv['source_review']}, score {rv['source_score']}); reviewers that did not pass: "
                      f"{rv['reviewers']}; {len(rv['findings'])} findings")
                print(f"#   findings file (written at the start of the attempt): {plan['review_feedback_path']}")
                print(f"#   sha256 {rv['sha256']}; double-quoted phrases (the encoder protects them as proof "
                      f"excerpts): {rv['double_quoted_phrases']}")
                print(f"# ----- BEGIN {REVIEW_FEEDBACK_FILE_NAME} ({citation}) -----")
                print(rv["content"], end="")
                print(f"# ----- END {REVIEW_FEEDBACK_FILE_NAME} -----")
            print(f"#   existing main modules for the same document (worklist): "
                  f"{info['legacy_modules_on_main_from_worklist']}")
            env_text = " ".join(f"{k}={shlex.quote(v)}" for k, v in plan["env"].items())
            print(f"env -i {env_text} \\\n  {shlex.join(plan['argv'])}")
        print(f"\n# {shown} units would run. Environment names passed to the child: "
              f"{sorted(child_env(cfg, cfg['tmp_root']))}")
        return EXIT_OK

    def run(self) -> int:
        cfg, args = self.cfg, self.args
        rows = load_worklist(cfg["worklist"])
        self.units = select_units(rows, cfg["selection"], args.only)
        self.unit_info = {r["citation_path"]: main_module_info(r, cfg["policy_repo_path"]) for r in self.units}
        # Read-only scan of the policy repo. Always done; --include-cited only stops the skip.
        self.cited = scan_citing_modules(cfg["policy_repo_path"], [r["citation_path"] for r in self.units])
        if args.dry_run:
            self.load_rows()
            return self.dry_run()
        version, runtime_problems = validate_runtime_prefix(cfg["runtime_prefix"])
        if runtime_problems:
            raise StartRefused(runtime_problems[0])
        bad_env = forbidden_env_names(os.environ)
        if bad_env:
            raise StartRefused(f"forbidden environment names (API key / provider / R2 / Supabase): {bad_env}; "
                               f"start the runner with `env -i` as in README.md", EXIT_AUTH)
        self.root.mkdir(parents=True, exist_ok=True)
        self.acquire_lock()
        if (self.root / "STOP").exists():
            raise StartRefused(f"{self.root}/STOP exists; remove it to run")
        others = self.other_supervisor_pids()
        if others:
            raise StartRefused(f"another axiom-encode-signing-supervisor process is alive (pid {others}); "
                               f"it shares the Codex subscription login. Wait for it to end.")
        self.load_rows()
        self.preflight(report_only=False)
        auth = self.auth_check("start")
        if not auth["ok"]:
            raise StartRefused("subscription auth pre-check failed:\n  - " + "\n  - ".join(auth["problems"]), EXIT_AUTH)
        self.help_preflight()
        if (self.root / "ABORTED").exists():
            (self.root / "ABORTED").rename(self.root / f"ABORTED.{int(time.time())}")
        signal.signal(signal.SIGTERM, self.on_signal)
        signal.signal(signal.SIGINT, self.on_signal)
        with open(self.root / "invocations.jsonl", "a") as handle:
            handle.write(json.dumps({
                "invocation_id": self.invocation_id, "started_utc": utc_now(), "pid": os.getpid(),
                "runner_version": RUNNER_VERSION, "argv": sys.argv[1:], "pins": self.pins,
                "worklist_sha256": sha256_file(Path(cfg["worklist"])), "units_selected": len(self.units),
                "config": {k: v for k, v in cfg.items()}, "fake_encoder": self.fake}, sort_keys=True) + "\n")
        for row in self.units:
            self.discard_orphans(row)
        for row in self.units:
            if self.state_for(row["citation_path"])["result"] == CITED:
                self.record_cited(row)
        for row in self.units:
            self.record_review_note(row)
        if self.cited and cfg["include_cited"]:
            self.log(f"--include-cited: {len(self.cited)} selected units are cited by a module on main and are not "
                     f"skipped")
        pending = [r for r in self.units if not self.state_for(r["citation_path"])["terminal"]]
        self.log(f"RUN {cfg['run_name']} invocation {self.invocation_id}: {len(self.units)} units selected, "
                 f"{len(pending)} pending, runtime {cfg['runtime_prefix']} (encoder {self.pins.get('encoder_version')})")
        self.write_summary()

        consecutive_infra = 0
        rate_streak = 0
        units_started = 0
        for row in self.units:
            citation = row["citation_path"]
            if self.state_for(citation)["terminal"]:
                continue
            if args.max_units and units_started >= args.max_units:
                return self.stopped(f"max-units {args.max_units}")
            if units_started and int(cfg["auth_check_every_units"]) > 0 \
                    and units_started % int(cfg["auth_check_every_units"]) == 0:
                auth = self.auth_check(f"before unit {units_started + 1}")
                if not auth["ok"]:
                    return self.abort("subscription auth pre-check failed: " + "; ".join(auth["problems"]))
            units_started += 1
            while not self.state_for(citation)["terminal"]:
                reason = self.stop_reason()
                if reason:
                    return self.stopped(reason)
                waited = 0
                while self.other_supervisor_pids():
                    if waited >= 1800:
                        return self.abort("another signing supervisor process stayed alive for 30 min")
                    if waited == 0:
                        self.log("another signing supervisor process is alive; waiting")
                    reason = self.sleep(30)
                    if reason:
                        return self.stopped(reason)
                    waited += 30
                if self.state_for(citation)["review_feedback"]:
                    dirty = git_status_lines(Path(cfg["policy_repo_path"]))
                    if dirty:
                        return self.abort(f"the policy repo worktree is not clean before the review retry of "
                                          f"{citation}: {dirty[:3]}")
                try:
                    result = self.run_attempt(row)
                except RequiredImportsError as exc:
                    return self.abort(str(exc))
                self.write_summary()
                outcome = result["outcome"]
                if outcome == INTERRUPTED:
                    return self.stopped("interrupted by signal")
                if result["policy_repo_clean_after"] is False:
                    kind = "review retry" if result.get("review_feedback_source_attempt") is not None else "feedback"
                    return self.abort(f"the policy repo worktree is not clean after the {kind} attempt "
                                      f"{result['attempt']} of {citation}: {result['policy_repo_changes_after'][:3]}")
                if outcome == UNKNOWN:
                    return self.abort(f"unknown outcome for {citation} attempt {result['attempt']}: "
                                      f"{result['outcome_detail']}")
                if outcome in (INFRA, RATE_LIMITED):
                    consecutive_infra += 1
                    if result["infra_kind"] == "required_import":
                        return self.abort(f"the encoder refused a required import of {citation}: "
                                          f"{result['outcome_detail']} (correct the worklist)")
                    if result["infra_kind"] == "auth":
                        return self.abort(f"auth failure on {citation}: {result['outcome_detail']} "
                                          f"(operator: run `codex login`; the runner never touches credentials)")
                    if consecutive_infra >= int(cfg["abort_after_consecutive_infra"]):
                        return self.abort(f"{consecutive_infra} consecutive infrastructure failures "
                                          f"(last: {result['infra_kind']} on {citation})")
                    if outcome == RATE_LIMITED:
                        rate_streak += 1
                        pause = min(float(cfg["rate_limit_pause_min"]) * 2 ** (rate_streak - 1),
                                    float(cfg["rate_limit_pause_max_min"]))
                        self.log(f"rate limit: pause {pause:g} min, then one probe attempt")
                        reason = self.sleep(pause * 60)
                        if reason:
                            return self.stopped(reason)
                        auth = self.auth_check("after rate limit")
                        if not auth["ok"]:
                            return self.abort("subscription auth pre-check failed: " + "; ".join(auth["problems"]))
                        continue
                    auth = self.auth_check("after infrastructure error")
                    if not auth["ok"]:
                        return self.abort("subscription auth pre-check failed: " + "; ".join(auth["problems"]))
                elif outcome != CONTEXT_INCOMPLETE:   # that stop made no model call: it proves nothing on the login
                    consecutive_infra = 0
                    rate_streak = 0
                reason = self.sleep(float(cfg["gap_seconds"]))
                if reason:
                    return self.stopped(reason)
            self.record_review_note(row)
            self.write_summary()
        pending = [r for r in self.units if not self.state_for(r["citation_path"])["terminal"]]
        self.run_state = {"status": "complete" if not pending else "stopped", "reason": None}
        self.log(f"DONE: {len(self.units) - len(pending)} of {len(self.units)} units have a final result")
        self.write_summary()
        return EXIT_OK

    def on_signal(self, signum, frame) -> None:  # noqa: ARG002
        self.interrupted = True


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="config.toml (CLI flags override it)")
    ap.add_argument("--worklist", help="worklist CSV with a citation_path column")
    ap.add_argument("--filter", action="append", metavar="COLUMN=VALUE",
                    help="select worklist rows (repeat for AND). Default from config: tier=1-run-first")
    ap.add_argument("--include-retry", action="store_true",
                    help="also run rows whose status is not 'untried' (drops the status guard)")
    ap.add_argument("--only", action="append", metavar="CITATION",
                    help="run only this citation (repeat or comma-separate); bypasses --filter, not the status guard")
    ap.add_argument("--allow-battery", action="store_true",
                    help="run although the Mac is on battery power (the operator watches the machine)")
    ap.add_argument("--runtime", help=f"runtime prefix, for example {BARE_RUNTIME}-0.2.2384 (never the bare path)")
    ap.add_argument("--corpus", help="corpus checkout")
    ap.add_argument("--engine", help="rules-engine checkout with target/release/axiom-rules-engine")
    ap.add_argument("--engine-ref", help="rules-engine commit (default: HEAD of --engine)")
    ap.add_argument("--policy-repo", help="clean rulespec-us worktree at current main")
    ap.add_argument("--model")
    ap.add_argument("--max-attempts", type=int, help="model attempts per unit (default 2)")
    ap.add_argument("--timeout-min", type=float, help="wall timeout per attempt in minutes (default 45)")
    ap.add_argument("--output-root")
    ap.add_argument("--run-name")
    ap.add_argument("--retry-refused", action="store_true",
                    help="give units with a final non-clean result a new attempt budget in this invocation")
    ap.add_argument("--include-cited", action="store_true",
                    help="also encode units that a RuleSpec module in the policy repo already cites "
                         "(default: skip them with the result already_cited_on_main)")
    ap.add_argument("--feedback-retry", action="store_true",
                    help="one extra attempt for a refused unit whose findings are all on the allow-list, with a "
                         "findings file made mechanically from the validator output (--review-findings)")
    ap.add_argument("--review-retry", action="store_true",
                    help="one extra attempt, at most once per unit, for a clean candidate whose review verdict is "
                         "no, with an automatic copy of the reviewer findings (--review-findings); the unit keeps "
                         "its clean candidate unless the retry is better")
    ap.add_argument("--max-units", type=int, default=0, help="start at most this many units in this invocation")
    ap.add_argument("--stop-at", help="local time, for example 2026-11-18T07:30; no new attempt starts after it")
    ap.add_argument("--allow-pin-mismatch", action="store_true",
                    help="run although the policy repo toolchain pin differs from the corpus or engine checkout")
    ap.add_argument("--skip-help-preflight", action="store_true", help="skip the supervised `encode --help` check")
    ap.add_argument("--dry-run", action="store_true", help="print the exact commands and environment; run nothing")
    ap.add_argument("--fake-encoder", metavar="SCRIPT", help="tests only: run this script in place of the supervisor")
    args = ap.parse_args(argv)
    if args.only:
        args.only = [c.strip() for item in args.only for c in item.split(",") if c.strip()]
    if args.fake_encoder:
        args.fake_encoder = os.path.abspath(args.fake_encoder)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    runner = None
    try:
        cfg = load_config(args)
        if args.fake_encoder and not os.path.isfile(args.fake_encoder):
            raise StartRefused(f"--fake-encoder {args.fake_encoder} does not exist")
        runner = Runner(cfg, args)
        return runner.run()
    except StartRefused as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return exc.code
    finally:
        if runner is not None and runner.lock_handle is not None:
            runner.lock_handle.close()


if __name__ == "__main__":
    sys.exit(main())
