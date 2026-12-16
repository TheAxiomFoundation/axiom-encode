"""The automatic promotion dispatcher: one pass, at most one dispatch.

Shipped state: switched off. A test that dispatches opens every switch with
``opened_dispatcher``.
"""

from __future__ import annotations

import ast
import base64
import copy
import importlib.util
import json
import re
from pathlib import Path

import pytest

from axiom_encode import auto_promotion_dispatch as dispatcher
from axiom_encode import auto_promotion_gate as gate
from axiom_encode import reviewed_pr_admission as admission
from tests import test_harness_admission as world
from tests.test_harness_admission import api, opened, record  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "TheAxiomFoundation/rulespec-us"
ROOT = world.ROOT
HEAD = world.HEAD
SINCE = "2026-12-01T10:00:00Z"
CORPUS = "1" * 40
ENGINE = "2" * 40
PULLS = f"{ROOT}/pulls?state=open&base=main&sort=created&direction=asc&per_page=100"
FILES = f"{ROOT}/pulls/42/files?per_page=100"
STATUSES = f"{ROOT}/commits/{HEAD}/statuses?per_page=100"
RUNS = (
    "/repos/TheAxiomFoundation/axiom-encode/actions/workflows/"
    "targeted-signed-reencode.yml/runs?actor=github-actions%5Bbot%5D"
    f"&event=workflow_dispatch&created=%3E%3D{SINCE}&per_page=100"
)
TOOLCHAIN = f"{ROOT}/contents/.axiom/workflow-toolchain.toml?ref={HEAD}"
TOML = (
    "[workflow_toolchain]\n"
    f'axiom_corpus_ref = "{CORPUS}"\n'
    f'axiom_rules_engine_ref = "{ENGINE}"\n'
).encode()


@pytest.fixture
def opened_dispatcher(opened, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(dispatcher, "DISPATCHER_ENABLED", True)


@pytest.fixture
def live(api: dict) -> dict:  # noqa: F811
    """The state of ``api`` with what the dispatcher reads besides the gate."""
    state = dict(api)
    state[PULLS] = [copy.deepcopy(api[world.PR])]
    state[FILES] = api[world.FILES]
    state[STATUSES] = [dict(api[world.STATUSES][0], created_at=SINCE)]
    state[RUNS] = {"total_count": 0, "workflow_runs": []}
    state[TOOLCHAIN] = {
        "encoding": "base64",
        "content": base64.b64encode(TOML).decode(),
    }
    return state


def run(state: dict, **changes: object) -> tuple[dispatcher.Outcome, list, list]:
    seen: list[str] = []
    sent: list[dict] = []

    def fetch(path: str) -> object:
        seen.append(path)
        return state[path]

    arguments = {
        "repository": REPOSITORY,
        "encoder_head_versioned": True,
        "signing_encoder_version": world.VERSION,
    } | changes
    outcome = dispatcher.run_pass(fetch, sent.append, **arguments)
    return outcome, seen, sent


# --- The shipped state --------------------------------------------------------


def test_the_shipped_switch_is_off() -> None:
    assert dispatcher.DISPATCHER_ENABLED is False
    assert dispatcher.enabled() is False


def test_switched_off_a_pass_reads_nothing_and_dispatches_nothing(live) -> None:
    outcome, seen, sent = run(live)
    assert outcome.dispatched is None and seen == [] and sent == []
    assert outcome.notes == ("switched off: nothing read, nothing dispatched",)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (dispatcher, "DISPATCHER_ENABLED"),
        (gate, "AUTO_PROMOTION_ENABLED"),
        (admission, "HARNESS_ADMISSION_ENABLED"),
    ],
)
@pytest.mark.parametrize("value", [False, None, 1, "true", [True]])
def test_each_switch_alone_keeps_the_pass_closed(
    opened_dispatcher, monkeypatch, live, module, name, value
) -> None:
    monkeypatch.setattr(module, name, value)
    outcome, seen, sent = run(live)
    assert outcome.dispatched is None and seen == [] and sent == []


def test_the_script_switched_off_reads_no_token(monkeypatch, capsys) -> None:
    spec = importlib.util.spec_from_file_location(
        "auto_promotion_dispatcher_script",
        REPO_ROOT / "scripts" / "auto_promotion_dispatcher.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("no call while switched off")

    monkeypatch.setattr(script, "_call", refuse)
    monkeypatch.setattr(script, "encoder_facts", refuse)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert script.main([]) == 0
    assert "switched off" in capsys.readouterr().out


def test_the_script_calls_only_paths_of_the_organization() -> None:
    spec = importlib.util.spec_from_file_location(
        "auto_promotion_dispatcher_script",
        REPO_ROOT / "scripts" / "auto_promotion_dispatcher.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for path in (
        "/repos/Other/rulespec-us/pulls",
        "/user",
        "/repos/TheAxiomFoundation/../Other/x",
        "/repos/TheAxiomFoundation/x#y",
        "https://example.org/repos/TheAxiomFoundation/x",
    ):
        with pytest.raises(ValueError, match="not a path of this organization"):
            script._call("unused", "GET", path, None)


def test_the_workflow_has_no_schedule_and_runs_on_main_only() -> None:
    text = (
        REPO_ROOT / ".github" / "workflows" / "auto-promotion-dispatcher.yml"
    ).read_text(encoding="utf-8")
    text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "schedule:" not in text and "cron" not in text
    assert text.count("\n  workflow_dispatch:\n") == 1
    assert "pull_request" not in text and "push:" not in text
    assert "if: github.ref == 'refs/heads/main'" in text
    assert "permissions:\n  actions: write\n  contents: read\n" in text
    assert "secrets." not in text
    assert "default: true" in text  # a manual run is a dry run unless told
    for line in text.splitlines():
        if "uses:" in line:
            assert re.search(r"@[0-9a-f]{40} # v", line), line


def test_the_dispatcher_module_makes_no_network_call_of_its_own() -> None:
    tree = ast.parse(Path(dispatcher.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported.isdisjoint({"urllib", "http", "socket", "subprocess", "os"})


# --- One pass, switched on ----------------------------------------------------


def test_a_pass_dispatches_the_one_admitted_candidate(opened_dispatcher, live) -> None:
    outcome, seen, sent = run(live)
    assert sent == [outcome.dispatched]
    inputs = sent[0]
    wrapper = json.loads(inputs.pop("source_bundle_json"))
    assert inputs == {
        "citation": world.CITATION,
        "country": "us",
        "rulespec_ref": HEAD,
        "pr_base_branch": "codex/medical",
        "corpus_ref": CORPUS,
        "rules_engine_ref": ENGINE,
        "replace_rulespec_path": world.PATH,
        "open_pr": "true",
    }
    assert wrapper == {
        "schema": "axiom-encode/reviewed-pr-promotion/v1",
        "rulespec_pr": 42,
        "transaction": {
            "schema": "axiom-encode/atomic-source-transaction/v5",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [],
            "require_complete_source_unit": True,
            "manifest_only_refresh": False,
            "reviewed_candidate_promotion": True,
        },
    }
    assert seen[0] == PULLS and seen[-1] == TOOLCHAIN
    assert outcome.notes == (f"#42 {HEAD[:12]}: dispatch",)


def test_the_dispatched_inputs_name_only_inputs_of_the_signing_workflow(
    opened_dispatcher, live
) -> None:
    workflow = (
        REPO_ROOT / ".github" / "workflows" / "targeted-signed-reencode.yml"
    ).read_text(encoding="utf-8")
    declared = set(
        re.findall(r"^      ([a-z_]+):$", workflow.split("\npermissions:")[0], re.M)
    )
    outcome, _seen, _sent = run(live)
    assert set(outcome.dispatched) <= declared
    assert "queue_id" not in outcome.dispatched


def test_a_dry_run_dispatches_nothing(opened_dispatcher, live) -> None:
    for value in (True, "false", None, 0):
        outcome, _seen, sent = run(live, dry_run=value)
        assert sent == [] and outcome.dispatched is None
        assert outcome.notes[-1] == "dry run: no dispatch"


@pytest.mark.parametrize("versioned", [False, None, "true", 1])
def test_an_unversioned_encoder_head_ends_the_pass_unread(
    opened_dispatcher, live, versioned
) -> None:
    outcome, seen, sent = run(live, encoder_head_versioned=versioned)
    assert seen == [] and sent == [] and outcome.dispatched is None


@pytest.mark.parametrize(
    "repository", ["TheAxiomFoundation/axiom-encode", "Other/rulespec-us", None, ""]
)
def test_only_a_rulespec_repository_is_read(
    opened_dispatcher, live, repository
) -> None:
    outcome, seen, sent = run(live, repository=repository)
    assert seen == [] and sent == [] and outcome.dispatched is None


def test_a_failed_list_read_ends_the_pass(opened_dispatcher, live) -> None:
    del live[PULLS]
    outcome, _seen, sent = run(live)
    assert sent == [] and "was not read" in outcome.notes[0]


@pytest.mark.parametrize("missing", [FILES, STATUSES, RUNS, TOOLCHAIN, world.QUEUE])
def test_a_failed_read_of_a_candidate_never_dispatches(
    opened_dispatcher, live, missing
) -> None:
    del live[missing]
    outcome, _seen, sent = run(live)
    assert sent == [] and outcome.dispatched is None


def test_an_earlier_automatic_run_refuses(opened_dispatcher, live) -> None:
    live[RUNS] = {
        "total_count": 1,
        "workflow_runs": [
            {
                "display_title": f"Targeted signed RuleSpec re-encode [adhoc:adhoc:adhoc] {world.CITATION}",
                "created_at": "2026-12-01T10:30:00Z",
            }
        ],
    }
    outcome, _seen, sent = run(live)
    assert sent == []
    assert "already started for this head" in outcome.notes[0]


def test_a_run_of_another_citation_does_not_count(opened_dispatcher, live) -> None:
    live[RUNS] = {
        "total_count": 1,
        "workflow_runs": [
            {
                "display_title": f"Targeted signed RuleSpec re-encode [a:b:c] x{world.CITATION}",
                "created_at": "2026-12-01T10:30:00Z",
            }
        ],
    }
    _outcome, _seen, sent = run(live)
    assert len(sent) == 1


def test_a_status_of_a_stranger_gives_no_candidate(opened_dispatcher, live) -> None:
    live[STATUSES] = [
        dict(live[STATUSES][0], creator={"id": 7, "login": "x", "type": "User"})
    ]
    outcome, seen, sent = run(live)
    assert sent == [] and RUNS not in seen
    assert "no status of an enrolled publisher" in outcome.notes[0]


def test_the_gate_decides_not_the_dispatcher(opened_dispatcher, live) -> None:
    """A candidate that passes the cheap checks is still refused by the gate."""
    live[world.PR] = dict(live[world.PR], draft=True)
    outcome, _seen, sent = run(live)
    assert sent == [] and "the gate refuses" in outcome.notes[0]


def test_unreadable_pins_refuse(opened_dispatcher, live) -> None:
    for content in (
        b"not toml [",
        b"[workflow_toolchain]\naxiom_corpus_ref = 'main'\n",
    ):
        live[TOOLCHAIN] = {
            "encoding": "base64",
            "content": base64.b64encode(content).decode(),
        }
        outcome, _seen, sent = run(live)
        assert sent == [] and "toolchain pins" in outcome.notes[0]


# --- The parts ----------------------------------------------------------------


def pull(number: int, **changes: object) -> dict:
    value = {
        "number": number,
        "state": "open",
        "draft": False,
        "body": "",
        "head": {"sha": "a" * 40, "ref": "b", "repo": {"full_name": REPOSITORY}},
        "base": {"ref": "main", "repo": {"full_name": REPOSITORY}},
    }
    return value | changes


def test_candidates_are_the_oldest_ready_pull_requests_of_the_repository() -> None:
    fork = {"sha": "a" * 40, "ref": "b", "repo": {"full_name": "fork/rulespec-us"}}
    pulls = [
        pull(9),
        pull(3),
        pull(4, draft=True),
        pull(5, draft=None),
        pull(6, state="closed"),
        pull(7, head=fork),
        pull(8, base={"ref": "dev", "repo": {"full_name": REPOSITORY}}),
        pull(True),
        pull(10, head={"sha": "A" * 40, "ref": "b", "repo": {"full_name": REPOSITORY}}),
        pull(
            11,
            head={"sha": "a" * 40, "ref": "a/../b", "repo": {"full_name": REPOSITORY}},
        ),
        "text",
    ]
    assert [c.number for c in dispatcher.candidates(pulls, REPOSITORY)] == [3, 9]
    assert dispatcher.candidates({"number": 1}, REPOSITORY) == ()
    many = [pull(n) for n in range(1, 60)]
    assert len(dispatcher.candidates(many, REPOSITORY)) == dispatcher.MAX_SCANNED


def test_a_pass_asks_the_gate_about_a_bounded_number(opened_dispatcher, live) -> None:
    """Refused candidates stop the pass at the bound; skipped ones do not count."""
    refused = dict(live[world.PR], draft=False)
    skipped = [pull(n) for n in range(1, 4)]
    live[PULLS] = skipped + [dict(refused, number=42)] * (dispatcher.MAX_INSPECTED + 3)
    for n in range(1, 4):
        live[f"{ROOT}/pulls/{n}/files?per_page=100"] = []
    live[world.QUEUE] = [{"ref": "refs/heads/gh-readonly-queue/main/pr-1"}]
    outcome, _seen, sent = run(live)
    assert sent == []
    gate_notes = [note for note in outcome.notes if "the gate refuses" in note]
    assert len(gate_notes) == dispatcher.MAX_INSPECTED
    assert len(outcome.notes) == 3 + dispatcher.MAX_INSPECTED


def test_single_unit(record) -> None:  # noqa: F811
    body = world.crr.render_blocks([record])
    added = [
        {"filename": world.PATH, "status": "added"},
        {"filename": world.COMPANION_PATH, "status": "added"},
    ]
    assert dispatcher.single_unit(added, body) == (world.CITATION, world.PATH)
    assert dispatcher.single_unit(added[::-1], body) == (world.CITATION, world.PATH)
    assert dispatcher.single_unit(added, "") is None
    assert dispatcher.single_unit(added, None) is None
    assert dispatcher.single_unit(added, body + "\n" + body) is None
    assert dispatcher.single_unit(added[:1], body) is None
    assert dispatcher.single_unit(added + added[:1], body) is None
    modified = [added[0], dict(added[1], status="modified")]
    assert dispatcher.single_unit(modified, body) is None
    other = [added[0], {"filename": "us-az/policies/x.test.yaml", "status": "added"}]
    assert dispatcher.single_unit(other, body) is None
    two = [added[0], {"filename": "us-az/policies/x.yaml", "status": "added"}]
    assert dispatcher.single_unit(two, body) is None
    elsewhere = [
        {"filename": "us-az/policies/x.yaml", "status": "added"},
        {"filename": "us-az/policies/x.test.yaml", "status": "added"},
    ]
    assert dispatcher.single_unit(elsewhere, body) is None


def test_prior_dispatches_counts_or_is_unread() -> None:
    def runs(*titles: str, **changes: object) -> dict:
        listed = [{"display_title": t, "created_at": SINCE} for t in titles]
        return {"total_count": len(listed), "workflow_runs": listed} | changes

    count = dispatcher.prior_dispatches
    assert count(runs(), "c/1", SINCE) == 0
    assert count(runs("x [a] c/1", "x [a] c/1", "x [a] c/12"), "c/1", SINCE) == 2
    assert count(runs("x c/1", total_count=2), "c/1", SINCE) is None
    assert count(runs("x c/1", total_count=True), "c/1", SINCE) is None
    assert count({"workflow_runs": []}, "c/1", SINCE) is None
    assert count(None, "c/1", SINCE) is None
    assert count(runs(), "c/1", None) is None
    assert count(runs(), "c/1", "2026-12-01") is None
    full = runs(*["x"] * dispatcher.PER_PAGE)
    assert count(full, "c/1", SINCE) is None
    bad = {
        "total_count": 1,
        "workflow_runs": [{"display_title": 1, "created_at": SINCE}],
    }
    assert count(bad, "c/1", SINCE) is None
    early = {
        "total_count": 1,
        "workflow_runs": [
            {"display_title": "x c/1", "created_at": "2026-11-30T00:00:00Z"}
        ],
    }
    assert count(early, "c/1", SINCE) == 0


def test_first_trusted_status_time(opened_dispatcher) -> None:
    def status(created: object, **changes: object) -> dict:
        return {
            "context": gate.REVIEW_STATUS_CONTEXT,
            "creator": {
                "id": world.PUBLISHER_ID,
                "login": world.PUBLISHER,
                "type": "User",
            },
            "created_at": created,
        } | changes

    first = dispatcher.first_trusted_status_time
    later = "2026-12-02T00:00:00Z"
    assert first([status(later), status(SINCE)]) == SINCE
    assert first([]) is None and first(None) is None
    assert first([status(SINCE, context="other")]) is None
    assert first([status("yesterday")]) is None
    stranger = {"id": 1, "login": world.PUBLISHER, "type": "User"}
    renamed = {"id": world.PUBLISHER_ID, "login": "other", "type": "User"}
    bot = {"id": world.PUBLISHER_ID, "login": world.PUBLISHER, "type": "Bot"}
    for creator in (stranger, renamed, bot, None):
        assert first([status(SINCE, creator=creator)]) is None
    assert first([status(SINCE)] * dispatcher.PER_PAGE) is None


def test_toolchain_pins() -> None:
    assert dispatcher.toolchain_pins(TOML) == (CORPUS, ENGINE)
    assert dispatcher.toolchain_pins(TOML.decode()) is None
    assert dispatcher.toolchain_pins(b"\xff") is None
    assert dispatcher.toolchain_pins(b"[workflow_toolchain]\n") is None
    short = TOML.replace(CORPUS.encode(), b"1" * 39)
    assert dispatcher.toolchain_pins(short) is None


def test_dispatch_inputs_refuse_another_repository() -> None:
    candidate = dispatcher.Candidate(1, "a" * 40, "b", "")
    with pytest.raises(ValueError, match="not a RuleSpec repository"):
        dispatcher.dispatch_inputs(
            "Other/rulespec-us", candidate, "c", "p", CORPUS, ENGINE
        )
