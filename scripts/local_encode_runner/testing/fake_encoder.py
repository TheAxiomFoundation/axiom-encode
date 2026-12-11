"""Fake encoder for runner tests. It never calls a model and never reads a credential.

The runner starts it as: python -I fake_encoder.py <the full real supervisor command>.
It writes the same files and console lines as the real supervisor + `axiom-encode encode`
(shapes copied from real attempt folders of a local batch run).

Behaviour comes from <output root>/fake-scenario.json (the folder of --db):

    {"default": "clean", "units": {"<citation>": ["refused", "clean"]}}

The n-th call for a citation uses the n-th entry (the last entry repeats). Behaviours:
clean, clean_review_no, clean_missing_files, clean_touch_stop, refused, refused_compile, infra, auth401,
rate_limit, hang, unknown, clean_dirty_policy (leaves an untracked file in the policy repo), and
"refused_checks=<id>+<id>": a refusal with these findings. An id with "/" is a typed check id; any
other id is an untyped message class (no check id). With no typed id, issues.json has no
`typed_issues` (as the real encoder).

Review behaviours: "clean_review_no" (verdict no, score 6.5), "clean_review=<verdict>:<score>" (for
example clean_review=no:7.5) and "clean_review_no_nonblocking". With the verdict "no" the database row
gets a `review_results_json` like the real encoder: one reviewer that did not pass with one important
finding and one "[non-blocking]" item (only "[non-blocking]" items for clean_review_no_nonblocking), one
passed reviewer with a critical item (a passed reviewer must be ignored).

Every call also records the --review-findings files it got (path, exists, sha256) in
fake-invocations.jsonl.
"""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from pathlib import Path


REVIEW_FINDING = ("The source says the payment is an allowable deduction, but the encoding adds a "
                  "`made_up_gate` predicate. The cited slice does not state this restriction.")
NON_BLOCKING_ITEM = "[non-blocking] Tests do not cover the limit."
PASSED_REVIEWER_ITEM = "An item of a reviewer that passed."
MINOR_ITEM = "A minor item."


def arg(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main() -> int:
    argv = sys.argv[1:]
    encode = argv[argv.index("--") + 1:]
    if "--help" in encode:
        print("usage: axiom-encode encode (fake)")
        return 0
    citation = encode[2]
    model = arg(encode, "--model")
    output = Path(arg(encode, "--output"))
    rejected = Path(arg(encode, "--emit-final-rejected-candidate"))
    db_path = Path(arg(encode, "--db"))
    root = db_path.parent

    findings = []
    for index, value in enumerate(encode):
        if value == "--review-findings":
            path = Path(encode[index + 1])
            findings.append({"path": str(path), "exists": path.is_file(),
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None})
    with open(root / "fake-invocations.jsonl", "a") as handle:
        handle.write(json.dumps({"argv": argv, "env": dict(os.environ), "cwd": os.getcwd(),
                                 "citation": citation, "review_findings": findings}) + "\n")
    scenario = json.loads((root / "fake-scenario.json").read_text()) if (root / "fake-scenario.json").is_file() else {}
    state_path = root / "fake-state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    call = state.get(citation, 0)
    state[citation] = call + 1
    state_path.write_text(json.dumps(state))
    plan = scenario.get("units", {}).get(citation) or [scenario.get("default", "clean")]
    behaviour = plan[min(call, len(plan) - 1)]

    if behaviour == "infra":
        print("signing supervisor: untrusted Python runtime: could not validate trusted tree (fake)")
        return 2
    if behaviour == "hang":
        child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(600)"])
        (root / "fake-hang-pids.txt").write_text(f"{os.getpid()} {child.pid}\n")
        print("  try=1 phase=model_call", flush=True)
        time.sleep(600)
        return 0

    slug = citation.replace("/", "-")
    runner_name = f"codex-{model}"
    tail = "policies/" + "/".join(citation.split("/")[2:])
    candidate = output / runner_name / (tail + ".yaml")
    tests = output / runner_name / (tail + ".test.yaml")
    workspace = output / "_eval_workspaces" / runner_name / slug / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "source.txt").write_text("Fake source text.\n")
    (workspace / "context-manifest.json").write_text(json.dumps({"fake": True}) + "\n")
    (workspace / "source-metadata.json").write_text(json.dumps(
        {"source_attestation": {"requested_corpus_citation_path": citation, "source_as_of": "2026-07-17"}}) + "\n")
    trace = output / "traces" / runner_name / f"{slug}.json"
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text("{}\n")
    run_id = uuid.uuid4().hex[:8]
    rulespec = f"format: rulespec/v1\nmodule: {citation}\n"
    tests_text = "- name: case_one\n  output: {}\n- name: case_two\n  output: {}\n"

    success, compile_ok, ci_ok, error, review, exit_code = True, "yes", "yes", None, "yes score=8.5/10", 0
    outcome = {"status": "standalone_validated", "final_success": True, "primary_error": None,
               "apply_requested": False}
    iteration_errors = []
    write_candidate = True
    write_tests = True
    reviews = [{"reviewer": "rulespec_reviewer", "passed": True, "critical_issues": [], "important_issues": [],
                "minor_issues": [], "lessons": ""}]
    if behaviour == "clean_review_no" or behaviour == "clean_review_no_nonblocking" \
            or behaviour.startswith("clean_review="):
        verdict, _, score = (behaviour.split("=", 1)[1] if "=" in behaviour else "no:6.5").partition(":")
        review = f"{verdict} score={score}/10"
        if verdict == "no":
            blocking = [] if behaviour == "clean_review_no_nonblocking" else [REVIEW_FINDING]
            reviews += [
                {"reviewer": "formula_reviewer", "passed": True, "critical_issues": [PASSED_REVIEWER_ITEM],
                 "important_issues": [], "minor_issues": [], "lessons": ""},
                {"reviewer": "integration_reviewer", "passed": False, "critical_issues": [],
                 "important_issues": blocking + [NON_BLOCKING_ITEM], "minor_issues": [MINOR_ITEM], "lessons": ""}]
    elif behaviour == "clean_missing_files":
        write_candidate = False
    elif behaviour in ("refused", "refused_compile"):
        check = "complete-source-unit:source-explicit-conditions/gates-collapsed"
        success, ci_ok, review, exit_code = False, "no", None, 2
        error = "Generated RuleSpec failed CI validation"
        counts = {f"ci:{check}": 1, "ci:fixture_execution": 1}
        if behaviour == "refused_compile":
            compile_ok, error, counts = "no", "Generated RuleSpec failed compile validation", {"compile:schema": 1,
                                                                                              "ci:schema": 1}
        outcome = {"status": "standalone_failed", "final_success": False, "primary_error": error,
                   "validation_failure_counts": counts, "apply_requested": False}
        iteration_errors = [{"error_type": "validation", "message": error}]
        if behaviour == "refused":
            target = rejected / (tail + ".yaml")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rulespec)
            target.with_name(target.name[:-5] + ".test.yaml").write_text(tests_text)
            (rejected / "issues.json").write_text(json.dumps({
                "schema": "axiom-encode/failed-encode-candidate/v1", "citation": citation, "attempt_count": 1,
                "encoder_version": "0.0.0-fake", "path": tail + ".yaml",
                "issues": ["[complete-source-unit:source-explicit-conditions] gates collapsed (fake)"],
                "rulespec_sha256": hashlib.sha256(rulespec.encode()).hexdigest(),
                "tests_sha256": hashlib.sha256(tests_text.encode()).hexdigest(),
                "typed_issues": {"schema": "axiom-encode/validation-issue/v2", "total": 1, "typed": 1, "issues": [
                    {"gate": "ci", "check": check, "kind": check,
                     "category": "complete-source-unit:source-explicit-conditions"}]},
            }, indent=1) + "\n")
    elif behaviour.startswith("refused_checks="):
        ids = [i for i in behaviour.split("=", 1)[1].split("+") if i]
        success, ci_ok, review, exit_code = False, "no", None, 2
        error = "Generated RuleSpec failed CI validation"
        messages, records = [], []
        for number, check in enumerate(ids, start=1):
            typed = "/" in check
            message = (f"[{check.split('/')[0]}] Finding {number} for `rule_{number}` in `max(0, input_{number})`."
                       if typed else f"Test case `case_{number}` finding of class {check}.")
            messages.append(message)
            records.append({"gate": "ci" if typed else "validation", "check": check if typed else None,
                            "kind": check, "message": message,
                            "category": check.split("/")[0] if typed else None})
        outcome = {"status": "standalone_failed", "final_success": False, "primary_error": error,
                   "validation_failure_counts": {f"ci:{check}": 1 for check in ids}, "apply_requested": False}
        iteration_errors = [{"error_type": "validation", "message": error}]
        target = rejected / (tail + ".yaml")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rulespec)
        target.with_name(target.name[:-5] + ".test.yaml").write_text(tests_text)
        document = {
            "schema": "axiom-encode/failed-encode-candidate/v1", "citation": citation, "attempt_count": 1,
            "encoder_version": "0.0.0-fake", "path": tail + ".yaml", "issues": messages,
            "rulespec_sha256": hashlib.sha256(rulespec.encode()).hexdigest(),
            "tests_sha256": hashlib.sha256(tests_text.encode()).hexdigest()}
        if any("/" in check for check in ids):
            document["typed_issues"] = {"schema": "axiom-encode/validation-issue/v2", "total": len(ids),
                                        "typed": sum("/" in check for check in ids), "issues": records}
        (rejected / "issues.json").write_text(json.dumps(document, indent=1) + "\n")
    elif behaviour == "clean_dirty_policy":
        (Path(arg(encode, "--policy-repo-path")) / "stray-file-from-fake-encoder.txt").write_text("stray\n")
    elif behaviour in ("auth401", "rate_limit"):
        success, compile_ok, review, exit_code, write_candidate = False, None, None, 2, False
        error = ("workspace routing discovery unauthorized (401)" if behaviour == "auth401"
                 else "You've hit your usage limit. Try again later.")
        outcome = {"status": "standalone_failed", "final_success": False, "primary_error": error,
                   "apply_requested": False}
        iteration_errors = [{"error_type": "validation", "message": error}]
    elif behaviour == "unknown":
        success, compile_ok, review, exit_code, write_candidate = False, None, None, 5, False
        error = "something new happened"
        outcome = {"status": "standalone_failed", "final_success": False, "primary_error": error}
    elif behaviour == "clean_touch_stop":
        (root / "STOP").write_text("stop requested by the fake encoder\n")
    elif behaviour == "deferred_module":
        # A validated module with no executable rule: no companion test file.
        rulespec = "format: rulespec/v1\nmodule:\n  status: deferred\n  summary: |-\n    Intro text.\nrules: []\n"
        write_tests = False
    elif behaviour == "rules_without_tests":
        rulespec = "format: rulespec/v1\nmodule:\n  status: active\nrules:\n  - name: some_rule\n"
        write_tests = False
    elif behaviour == "deferred_with_rules_without_tests":
        rulespec = "format: rulespec/v1\nmodule:\n  status: deferred\nrules:\n  - name: some_rule\n"
        write_tests = False
    elif behaviour != "clean":
        print(f"fake encoder: unknown behaviour {behaviour!r}")
        return 99

    if write_candidate:
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_text(rulespec)
        if write_tests:
            tests.write_text(tests_text)

    con = sqlite3.connect(db_path)
    con.execute("create table if not exists encoding_runs (id text primary key, timestamp text, citation text, "
                "file_path text, iterations_json text, review_results_json text, axiom_encode_version text, "
                "outcome_json text, input_tokens integer, output_tokens integer, cache_read_tokens integer, "
                "agent_model text, rulespec_content text)")
    review_results = json.dumps({"reviews": reviews, "policyengine_match": None, "oracle_context": {},
                                 "lessons": ""}) if review else "null"
    con.execute("insert into encoding_runs values (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        run_id, time.strftime("%Y-%m-%dT%H:%M:%S"), citation, str(candidate) if write_candidate else "",
        json.dumps([{"attempt": 1, "success": success, "errors": iteration_errors}]), review_results, "0.0.0-fake",
        json.dumps(outcome), 1000 if success else 0, 100 if success else 0, 500 if success else 0, model,
        rulespec))
    con.commit()
    con.close()

    print(f"Output root: {output}")
    print(f"Runner: codex:{model}")
    print("")
    print(f"{citation} [{runner_name}]")
    print(f"  success={success} duration_ms=10 cost_est=unknown")
    print("  tokens in=1000 out=100 cache_read=500 cache_write=0 reasoning_out=0")
    print("  unexpected_accesses=1")
    if compile_ok:
        print(f"  compile={compile_ok} ci={ci_ok}")
    if review:
        print(f"  generalist_review={review}")
    if error:
        print(f"  error={error}")
    print(f"  file={candidate if write_candidate else ''}")
    print(f"  trace={trace}")
    print(f"  manifest={workspace / 'context-manifest.json'}")
    print(f"  run_id={run_id}")
    if behaviour == "refused" or behaviour.startswith("refused_checks="):
        print(f"  final_rejected_candidate={rejected}")
    if exit_code:
        print("signing supervisor: trusted generation failed: exit status 1")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
