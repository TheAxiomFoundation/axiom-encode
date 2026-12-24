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
from axiom_encode import auto_promotion_facts as facts_reader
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
PULLS = (
    f"{ROOT}/pulls?state=open&base=main&sort=updated&direction=desc&per_page=100&page=1"
)
MAIN = ROOT + "/git/ref/heads/main"
FILES = f"{ROOT}/pulls/42/files?per_page=100"
STATUSES = f"{ROOT}/commits/{HEAD}/statuses?per_page=100"
RUNS = (
    "/repos/TheAxiomFoundation/axiom-encode/actions/workflows/"
    "targeted-signed-reencode.yml/runs?actor=github-actions%5Bbot%5D"
    f"&event=workflow_dispatch&created=%3E%3D{SINCE}&per_page=100&page=1"
)
UNFINISHED = {
    status: "/repos/TheAxiomFoundation/axiom-encode/actions/workflows/"
    f"targeted-signed-reencode.yml/runs?status={status}&per_page=100"
    for status in ("waiting", "pending", "requested", "queued", "in_progress")
}
ALL_RUNS = UNFINISHED["queued"].replace("status=queued&", "")
NO_RUNS = {"total_count": 0, "workflow_runs": []}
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
    state[RUNS] = NO_RUNS
    state |= dict.fromkeys([ALL_RUNS, *UNFINISHED.values()], NO_RUNS)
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
        "query": lambda _text, _variables: world._page(),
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


def test_the_script_sends_only_the_fixed_queries(monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "auto_promotion_dispatcher_script",
        REPO_ROOT / "scripts" / "auto_promotion_dispatcher.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    sent: list[tuple] = []

    def send(_token: str, method: str, path: str, body: bytes) -> bytes:
        sent.append((method, path, json.loads(body)))
        return b'{"data": null}'

    monkeypatch.setattr(script, "_send", send)
    for text in (
        facts_reader.OPEN_PULL_REQUESTS_QUERY,
        facts_reader.PULL_REQUEST_FILES_QUERY,
        facts_reader.MANIFESTS_QUERY,
    ):
        assert text.startswith("query(") and "mutation" not in text
        assert script._query("unused", text, {"after": None}) == {"data": None}
        assert sent.pop() == (
            "POST",
            "/graphql",
            {"query": text, "variables": {"after": None}},
        )
    with pytest.raises(ValueError, match="not a query of the facts reader"):
        script._query("unused", "mutation{x}", {})
    assert sent == []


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
    # Only a manual run can be a dry run: a scheduled pass has no inputs.
    assert (
        'if [ "$EVENT" = workflow_dispatch ] && [ "$DRY_RUN" != false ]; then' in text
    )
    # The token is in the environment of the pass alone, not of the install.
    assert text.count("github.token") == 1
    install, one_pass = text.split("- name: One pass")
    assert "uv sync --locked" in install and "GH_TOKEN" not in install
    assert "uv " not in one_pass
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
    assert seen[:2] == [MAIN, PULLS] and seen[-1] == TOOLCHAIN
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
    assert sent == [] and "were not read" in outcome.notes[0]


@pytest.mark.parametrize(
    "missing",
    [FILES, STATUSES, RUNS, TOOLCHAIN, world.QUEUE, ALL_RUNS, *UNFINISHED.values()],
)
def test_a_failed_read_of_a_candidate_never_dispatches(
    opened_dispatcher, live, missing
) -> None:
    del live[missing]
    outcome, _seen, sent = run(live)
    assert sent == [] and outcome.dispatched is None


def test_an_earlier_automatic_run_skips_the_candidate(opened_dispatcher, live) -> None:
    live[RUNS] = {
        "total_count": 1,
        "workflow_runs": [
            {
                "display_title": f"Targeted signed RuleSpec re-encode [adhoc:adhoc:adhoc] {world.CITATION}",
                "created_at": "2026-12-01T10:30:00Z",
                "id": 1,
            }
        ],
    }
    outcome, _seen, sent = run(live)
    assert sent == []
    assert "already started for this head" in outcome.notes[0]
    assert world.QUEUE not in _seen  # the gate was not asked


def test_a_run_of_another_citation_does_not_count(opened_dispatcher, live) -> None:
    live[RUNS] = {
        "total_count": 1,
        "workflow_runs": [
            {
                "display_title": f"Targeted signed RuleSpec re-encode [a:b:c] x{world.CITATION}",
                "created_at": "2026-12-01T10:30:00Z",
                "id": 1,
            }
        ],
    }
    _outcome, _seen, sent = run(live)
    assert len(sent) == 1


def _unfinished(
    *titles: object, total: object = None, status: object = "in_progress"
) -> dict:
    return {
        "total_count": len(titles) if total is None else total,
        "workflow_runs": [
            {"id": 100 + n, "display_title": title, "status": status}
            for n, title in enumerate(titles)
        ],
    }


def _title(citation: str) -> str:
    return f"Targeted signed RuleSpec re-encode [adhoc:adhoc:adhoc] {citation}"


@pytest.mark.parametrize("status", UNFINISHED)
@pytest.mark.parametrize(
    "title",
    [
        _title("us/statute/7/2024/e"),
        _title("us-ks/statute/79-32-296"),
        _title("not a citation"),
        _title("us/manual/section to/x"),
        "renamed",
    ],
)
def test_an_unfinished_signing_run_stops_the_pass(
    opened_dispatcher, live, status, title
) -> None:
    live[UNFINISHED[status]] = _unfinished(title)
    outcome, seen, sent = run(live)
    assert sent == [] and FILES not in seen
    assert outcome.notes == (
        "a new signature must wait: unfinished signing runs (1): 100",
    )


def test_an_unfinished_run_of_another_country_stops_nothing(
    opened_dispatcher, live
) -> None:
    live[UNFINISHED["in_progress"]] = _unfinished(
        _title("uk/statute/x/1"), _title("tw/statute/1")
    )
    _outcome, _seen, sent = run(live)
    assert len(sent) == 1


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {"total_count": 0},
        _unfinished(_title("uk/statute/x"), total=2),
        _unfinished(None),
        _unfinished(_title("uk/statute/x"), status=None),
        {"total_count": True, "workflow_runs": [{}]},
        {"total_count": 1, "workflow_runs": [{"display_title": _title("uk/a/b")}]},
    ],
)
def test_unfinished_runs_that_are_not_read_stop_the_pass(
    opened_dispatcher, live, answer
) -> None:
    live[UNFINISHED["queued"]] = answer
    outcome, seen, sent = run(live)
    assert sent == [] and FILES not in seen
    assert "were not read" in outcome.notes[0]


@pytest.mark.parametrize("status", ["queued", "waiting", "in_progress", "new one"])
def test_a_run_that_moves_between_the_statuses_is_seen(
    opened_dispatcher, live, status
) -> None:
    """No list for one status holds it; the page of all runs does."""
    live[ALL_RUNS] = _unfinished(_title("us/statute/x"), status=status)
    outcome, _seen, sent = run(live)
    assert sent == [] and "unfinished signing runs (1)" in outcome.notes[0]


def test_ended_runs_stop_nothing_and_a_full_page_is_read(
    opened_dispatcher, live
) -> None:
    titles = [_title("us/statute/x")] * dispatcher.PER_PAGE
    live[ALL_RUNS] = _unfinished(*titles, total=4000, status="completed")
    assert len(run(live)[2]) == 1
    live[ALL_RUNS] = _unfinished(*titles[1:], total=4000, status="completed")
    outcome, _seen, sent = run(live)
    assert sent == [] and "were not read" in outcome.notes[0]


def test_the_runs_are_read_before_the_open_pull_requests(
    opened_dispatcher, live
) -> None:
    """A run that ends in between has opened its pull request by then."""
    order: list[str] = []

    def query(_text: str, _variables: dict) -> object:
        order.append("pull requests")
        return world._page()

    dispatcher.landing_stop(
        lambda path: order.append("runs") or live[path], query, REPOSITORY, "us"
    )
    assert order == ["runs"] * 6 + ["pull requests"]


@pytest.mark.parametrize(
    ("page", "text"),
    [
        (world._page(world._open(7, world.PIN)), "changes the corpus pin"),
        (
            world._page(world._open(8, world.MANIFEST, draft=True)),
            "another signed unit has not landed",
        ),
        (world._page(world._open(9), total=2), "were not read"),
        (None, "were not read"),
    ],
)
def test_only_the_next_unit_to_land_is_signed(
    opened_dispatcher, live, page, text
) -> None:
    outcome, seen, sent = run(live, query=_answers(page, world._manifest()))
    assert sent == [] and FILES not in seen
    assert outcome.notes[0].startswith("a new signature must wait: ")
    assert text in outcome.notes[0]


def test_a_signed_unit_that_cannot_land_stops_nothing(opened_dispatcher, live) -> None:
    page = world._page(world._open(8, world.MANIFEST, draft=True))
    stale = world._manifest(source_attestation=world.OLD_ATTESTATION)
    _outcome, _seen, sent = run(live, query=_answers(page, stale))
    assert len(sent) == 1


def _answers(page: object, manifest: object) -> object:
    """What GitHub answers: the open list, and the manifests by their query."""
    return lambda text, _variables: (
        world._blobs(manifest) if text == facts_reader.MANIFESTS_QUERY else page
    )


def test_a_landing_that_is_not_waited_for_reaches_the_gate(
    opened_dispatcher, live, monkeypatch
) -> None:
    """The gate gets the state that the pass read, not a constant."""
    monkeypatch.setattr(dispatcher.auto_promotion_gate, "landing_reasons", _none)
    asked: dict = {}

    def decide(_fetch: object, **facts: object) -> tuple:
        asked.update(facts)
        return None, ("asked",)

    monkeypatch.setattr(dispatcher.auto_promotion_admission, "decide", decide)
    page = world._page(world._open(7, world.PIN), world._open(8, world.MANIFEST))
    run(live, query=_answers(page, world._manifest()))
    assert asked["corpus_pin_pull_requests"] == (7,)
    assert asked["signed_pull_requests"] == (8,)


def _none(_pins: object, _signed: object) -> list[str]:
    return []


def test_without_a_candidate_nothing_more_is_read(opened_dispatcher, live) -> None:
    live[PULLS] = []
    outcome, seen, _sent = run(live, query=None)
    assert outcome.notes == ("no candidate",) and seen == [MAIN, PULLS]


def test_a_status_of_a_stranger_gives_no_candidate(opened_dispatcher, live) -> None:
    live[STATUSES] = [
        dict(live[STATUSES][0], creator={"id": 7, "login": "x", "type": "User"})
    ]
    outcome, seen, sent = run(live)
    assert sent == [] and RUNS not in seen
    assert "no passed review status" in outcome.notes[0]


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
        "base": {"ref": "main", "sha": world.BASE, "repo": {"full_name": REPOSITORY}},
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
        pull(
            8, base={"ref": "dev", "sha": world.BASE, "repo": {"full_name": REPOSITORY}}
        ),
        pull(
            14, base={"ref": "main", "sha": "9" * 40, "repo": {"full_name": REPOSITORY}}
        ),
        pull(15, base={"ref": "main", "repo": {"full_name": REPOSITORY}}),
        pull(True),
        pull(0),
        pull(-2),
        pull(
            12,
            base={
                "ref": "main",
                "sha": world.BASE,
                "repo": {"full_name": "fork/rulespec-us"},
            },
        ),
        pull(
            13, head={"sha": "a" * 40, "ref": "a b", "repo": {"full_name": REPOSITORY}}
        ),
        pull(10, head={"sha": "A" * 40, "ref": "b", "repo": {"full_name": REPOSITORY}}),
        pull(
            11,
            head={"sha": "a" * 40, "ref": "a/../b", "repo": {"full_name": REPOSITORY}},
        ),
        "text",
    ]
    assert [c.number for c in dispatcher.candidates(pulls, REPOSITORY, world.BASE)] == [
        3,
        9,
    ]
    assert dispatcher.candidates({"number": 1}, REPOSITORY, world.BASE) == ()
    assert dispatcher.candidates(pulls, REPOSITORY, None) == ()
    assert dispatcher.candidates([pull(15)], REPOSITORY, None) == ()
    empty = pull(16, base={"ref": "main", "sha": "", "repo": {"full_name": REPOSITORY}})
    assert dispatcher.candidates([empty], REPOSITORY, "") == ()
    assert dispatcher.MAX_SCANNED == 30 and dispatcher.MAX_INSPECTED == 5
    many = [pull(n) for n in range(1, 60)]
    assert (
        len(dispatcher.candidates(many, REPOSITORY, world.BASE))
        == dispatcher.MAX_SCANNED
    )


def test_a_pass_asks_the_gate_about_a_bounded_number(opened_dispatcher, live) -> None:
    """Candidates that the gate refuses stop the pass at the bound."""
    live[PULLS] = [live[world.PR]] * (dispatcher.MAX_INSPECTED + 3)
    live[world.QUEUE] = [{"ref": "refs/heads/gh-readonly-queue/main/pr-1"}]
    outcome, _seen, sent = run(live)
    assert sent == []
    assert len(outcome.notes) == dispatcher.MAX_INSPECTED
    assert all("the gate refuses" in note for note in outcome.notes)


def _ahead(live: dict, kind: str) -> None:
    """Put more skipped candidates than the bound ahead of the good one."""
    good = live[world.PR]
    count = dispatcher.MAX_INSPECTED + 1
    older = []
    for n in range(1, count + 1):
        head = f"{n:040x}"
        older.append(dict(good, number=n, head=dict(good["head"], sha=head)))
        files = live[FILES]
        status = dict(live[STATUSES][0])
        if kind == "not one unit":
            files = files[:1]
        elif kind == "failed review":
            status["state"] = "failure"
        elif kind == "no status":
            status = None
        elif kind == "earlier run":
            status["created_at"] = "2026-11-01T00:00:00Z"
        elif kind == "runs unread":
            status["created_at"] = "2026-11-02T00:00:00Z"
        live[f"{ROOT}/pulls/{n}/files?per_page=100"] = files
        live[f"{ROOT}/commits/{head}/statuses?per_page=100"] = (
            [] if status is None else [status]
        )
    title = f"Targeted signed RuleSpec re-encode [a:b:c] {world.CITATION}"
    live[RUNS.replace(SINCE, "2026-11-01T00:00:00Z")] = {
        "total_count": 1,
        "workflow_runs": [
            {"display_title": title, "created_at": "2026-11-05T00:00:00Z", "id": 3}
        ],
    }
    live[RUNS.replace(SINCE, "2026-11-02T00:00:00Z")] = {"total_count": 4}
    live[PULLS] = older + [good]


@pytest.mark.parametrize(
    "kind",
    ["not one unit", "failed review", "no status", "earlier run", "runs unread"],
)
def test_skipped_candidates_do_not_hold_the_lane(opened_dispatcher, live, kind) -> None:
    """More old candidates than the bound that can never pass, then a good one."""
    _ahead(live, kind)
    outcome, _seen, sent = run(live)
    assert len(sent) == 1 and sent[0]["rulespec_ref"] == HEAD
    assert len(outcome.notes) == dispatcher.MAX_INSPECTED + 2
    assert "the gate refuses" not in "".join(outcome.notes)


def test_pull_requests_off_the_main_head_cost_no_read(opened_dispatcher, live) -> None:
    """Any number of old pull requests on another base cannot stop the lane."""
    good = live[world.PR]
    stale = [
        dict(good, number=n, base=dict(good["base"], sha="9" * 40))
        for n in range(1, 101)
    ]
    live[PULLS] = stale
    live[PULLS.removesuffix("1") + "2"] = stale[:59] + [good]
    outcome, seen, sent = run(live)
    assert len(sent) == 1 and outcome.notes == (f"#42 {HEAD[:12]}: dispatch",)
    assert seen[:3] == [MAIN, PULLS, PULLS.removesuffix("1") + "2"]


def test_the_pull_request_list_is_read_in_bounded_pages(
    opened_dispatcher, live
) -> None:
    full = [pull(n, base={"ref": "dev"}) for n in range(100)]
    for page in range(1, 9):
        live[PULLS.removesuffix("1") + str(page)] = full
    outcome, seen, sent = run(live)
    assert sent == [] and len(outcome.notes) == 1
    assert "the oldest changes were not read" in outcome.notes[0]
    assert len(seen) == 1 + dispatcher.MAX_PULL_PAGES
    live[PULLS] = {"message": "no"}
    outcome, _seen, sent = run(live)
    assert sent == [] and "were not read" in outcome.notes[0]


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
    def runs(*titles: str) -> list:
        return [{"display_title": t, "created_at": SINCE} for t in titles]

    count = dispatcher.prior_dispatches
    assert count(runs(), "c/1", SINCE) == 0
    assert count(runs("x [a] c/1", "x [a] c/1", "x [a] c/12"), "c/1", SINCE) == 2
    assert count(None, "c/1", SINCE) is None
    assert count({"workflow_runs": []}, "c/1", SINCE) is None
    assert count(runs(), "c/1", None) is None
    assert count(runs(), "c/1", "2026-12-01") is None
    assert count([{"display_title": 1, "created_at": SINCE}], "c/1", SINCE) is None
    assert count([{"display_title": "x c/1", "created_at": 5}], "c/1", SINCE) is None
    assert (
        count([{"display_title": "x c/1", "created_at": "soon"}], "c/1", SINCE) is None
    )
    early = [{"display_title": "x c/1", "created_at": "2026-11-30T00:00:00Z"}]
    assert count(early, "c/1", SINCE) == 0


def test_the_run_list_is_read_in_bounded_pages() -> None:
    def pages(*sizes: int, total: object = None) -> tuple[dict, list]:
        seen: list[str] = []
        count = sum(sizes) if total is None else total
        state = {
            RUNS.removesuffix("&page=1") + f"&page={n}": {
                "total_count": count,
                "workflow_runs": [{"id": n * 1000 + i} for i in range(size)],
            }
            for n, size in enumerate(sizes, 1)
        }

        def fetch(path: str) -> object:
            seen.append(path)
            return state[path]

        return fetch, seen

    fetch, seen = pages(100, 100, 7)
    assert len(dispatcher.read_runs(fetch, SINCE)) == 207 and len(seen) == 3
    fetch, seen = pages(0)
    assert dispatcher.read_runs(fetch, SINCE) == []
    fetch, _ = pages(100, 100, 100, 100, 100, 1)
    assert dispatcher.read_runs(fetch, SINCE) is None
    fetch, _ = pages(100, 3, total=500)
    assert dispatcher.read_runs(fetch, SINCE) is None
    fetch, _ = pages(3, total=True)
    assert dispatcher.read_runs(fetch, SINCE) is None
    assert dispatcher.read_runs(lambda _p: {"total_count": 0}, SINCE) is None
    assert dispatcher.read_runs(lambda _p: [], SINCE) is None
    twice = {"total_count": 2, "workflow_runs": [{"id": 1}, {"id": 1}]}
    assert dispatcher.read_runs(lambda _p: twice, SINCE) is None
    no_id = {"total_count": 1, "workflow_runs": [{"name": "x"}]}
    assert dispatcher.read_runs(lambda _p: no_id, SINCE) is None
    yes = {"total_count": True, "workflow_runs": [{"id": 1}]}
    assert dispatcher.read_runs(lambda _p: yes, SINCE) is None

    def too_long(path: str) -> dict:
        size = 101 if path.endswith("&page=1") else 0
        return {"total_count": 101, "workflow_runs": [{"id": i} for i in range(size)]}

    assert dispatcher.read_runs(too_long, SINCE) is None


def test_an_unread_run_list_skips_the_candidate(opened_dispatcher, live) -> None:
    live[RUNS] = {"total_count": 9, "workflow_runs": []}
    outcome, seen, sent = run(live)
    assert sent == [] and world.QUEUE not in seen
    assert "were not read" in outcome.notes[0]


def test_a_candidate_off_the_main_head_is_no_candidate(opened_dispatcher, live) -> None:
    live[MAIN] = {"object": {"sha": "f" * 40}}
    outcome, seen, sent = run(live)
    assert sent == [] and seen == [MAIN, PULLS]
    assert outcome.notes == ("no candidate",)
    live[MAIN] = {"object": {}}
    outcome, seen, sent = run(live)
    assert sent == [] and outcome.notes == ("no candidate",)
    del live[MAIN]
    outcome, seen, sent = run(live)
    assert sent == [] and seen == [MAIN] and "were not read" in outcome.notes[0]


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
            "state": "success",
        } | changes

    first = dispatcher.first_trusted_status_time
    later = "2026-12-02T00:00:00Z"
    assert first([status(SINCE)]) == SINCE
    # The gate takes exactly one trusted status; two never pass on this head.
    assert first([status(later), status(SINCE)]) is None
    assert first([status(SINCE, state="failure"), status(later)]) is None
    assert first([]) is None and first(None) is None
    assert first([status(SINCE, context="other")]) is None
    assert first([status("yesterday")]) is None
    stranger = {"id": 1, "login": world.PUBLISHER, "type": "User"}
    renamed = {"id": world.PUBLISHER_ID, "login": "other", "type": "User"}
    bot = {"id": world.PUBLISHER_ID, "login": world.PUBLISHER, "type": "Bot"}
    for creator in (stranger, renamed, bot, None):
        assert first([status(SINCE, creator=creator)]) is None
    others = [status(SINCE, context="ci/other")] * (dispatcher.PER_PAGE - 1)
    assert first([status(SINCE)] + others[:-1]) == SINCE
    assert first([status(SINCE)] + others) is None  # the page may not be complete
    # Two trusted statuses never pass, also when one has no readable time.
    assert first([status(SINCE), status("soon")]) is None
    assert first([status(SINCE, state="failure")]) is None
    other = status(later, context="ci/other", state="failure")
    assert first([status(SINCE), other]) == SINCE


def test_toolchain_pins() -> None:
    assert dispatcher.toolchain_pins(TOML) == (CORPUS, ENGINE)
    assert dispatcher.toolchain_pins(TOML.decode()) is None
    assert dispatcher.toolchain_pins(b"\xff") is None
    assert dispatcher.toolchain_pins(b"[workflow_toolchain]\n") is None
    short = TOML.replace(CORPUS.encode(), b"1" * 39)
    assert dispatcher.toolchain_pins(short) is None
    branch = TOML.replace(ENGINE.encode(), b"main")
    assert dispatcher.toolchain_pins(branch) is None


def test_dispatch_inputs_refuse_another_repository() -> None:
    candidate = dispatcher.Candidate(1, "a" * 40, "b", "")
    with pytest.raises(ValueError, match="not a RuleSpec repository"):
        dispatcher.dispatch_inputs(
            "Other/rulespec-us", candidate, "c", "p", CORPUS, ENGINE
        )
