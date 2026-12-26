"""The ``harness`` admission basis and the reader of its facts.

Shipped state: the basis does not exist. Every test that admits something
opens the switches with ``opened``.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.abc
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from axiom_encode import auto_promotion_admission as harness_gate
from axiom_encode import auto_promotion_facts as facts_reader
from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record as crr
from axiom_encode import reviewed_pr_admission as admission
from tests import test_candidate_review_record as records
from tests import test_reviewed_pr_admission as owner_lane

HEAD = "a" * 40
BASE = "b" * 40
RUN_COMMIT = "e" * 40
CITATION = "us-az/manual/des/faa5/medical/block-7"
PATH = "us-az/policies/des/faa5/medical/block-7.yaml"
COMPANION_PATH = "us-az/policies/des/faa5/medical/block-7.test.yaml"
ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR = ROOT + "/pulls/42"
RUN = "/repos/TheAxiomFoundation/axiom-encode/actions/runs/12345"
REVIEWS = PR + "/reviews?per_page=100&page=1"
FILES = PR + "/files?per_page=100&page=1"
STATUSES = f"{ROOT}/commits/{HEAD}/statuses?per_page=100&page=1"
QUEUE = f"{ROOT}/git/matching-refs/heads/gh-readonly-queue/main/?per_page=100"
BOT = {"id": 41898282, "login": "github-actions[bot]", "type": "Bot"}
PUBLISHER_ID = 4242
PUBLISHER = "review-publisher"
VERSION = gate.REVIEW_MIN_ENCODER_VERSION
PRIMARY = (
    "format: rulespec/v1\n"
    "module:\n"
    "  source_verification:\n"
    f"    corpus_citation_path: {CITATION}\n"
    f"    source_sha256: {'d' * 64}\n"
    "  summary: |-\n"
    "    Synthetic fixture text.\n"
    "rules:\n"
    "  - name: fixture_amount\n"
    "    kind: parameter\n"
).encode()
COMPANION = b"fixture companion\n"
CONTEXT = admission.HarnessContext(
    encoder_head_versioned=True,
    signing_encoder_version=VERSION,
    prior_dispatches=0,
    corpus_pin_pull_requests=(),
    signed_pull_requests=(),
)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every lock open: both switches on and one publisher enrolled."""

    monkeypatch.setattr(admission, "HARNESS_ADMISSION_ENABLED", True)
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})


def selector() -> admission.PromotionSelector:
    return admission.PromotionSelector(
        "us", 42, HEAD, CITATION, PATH, "codex/medical", BOT["login"], "12345"
    )


@pytest.fixture
def record(tmp_path: Path) -> dict:
    return records.make_record(
        tmp_path,
        citation=CITATION,
        rulespec_path=PATH,
        rule=PRIMARY,
        companion=COMPANION,
        encoder_version=VERSION,
    )


def trusted_status(record: dict, **changes: object) -> dict:
    return {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": "success",
        "description": gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest([record]),
        "creator": {"id": PUBLISHER_ID, "login": PUBLISHER, "type": "User"},
        **changes,
    }


@pytest.fixture
def api(record: dict) -> dict:
    """Live GitHub state of one candidate that the harness basis admits."""

    files = [PATH, COMPANION_PATH]
    raw = {PATH: PRIMARY, COMPANION_PATH: COMPANION}
    result: dict = {
        RUN: {
            "id": 12345,
            "event": "workflow_dispatch",
            "path": ".github/workflows/targeted-signed-reencode.yml",
            "head_branch": "main",
            "head_sha": RUN_COMMIT,
            "status": "in_progress",
            "run_attempt": 1,
            "actor": dict(BOT),
            "triggering_actor": dict(BOT),
        },
        PR: {
            "number": 42,
            "state": "open",
            "draft": False,
            "merged": False,
            "changed_files": 2,
            "body": crr.render_blocks([record]),
            "head": {
                "sha": HEAD,
                "ref": "codex/medical",
                "repo": {"full_name": "TheAxiomFoundation/rulespec-us"},
            },
            "base": {
                "sha": BASE,
                "ref": "main",
                "repo": {"full_name": "TheAxiomFoundation/rulespec-us"},
            },
            "user": {"id": 999},
        },
        ROOT + "/git/ref/heads/main": {"object": {"sha": BASE}},
        ROOT + f"/compare/{BASE}...{HEAD}": {
            "status": "ahead",
            "merge_base_commit": {"sha": BASE},
            "files": [{"filename": p, "status": "added"} for p in files],
        },
        ROOT + f"/git/trees/{BASE}?recursive=1": {"truncated": False, "tree": []},
        ROOT + "/git/ref/heads/codex%2Fmedical": {"object": {"sha": HEAD}},
        FILES: [{"filename": p, "status": "added"} for p in files],
        REVIEWS: [],
        ROOT + f"/git/trees/{HEAD}?recursive=1": {
            "truncated": False,
            "tree": [
                {"path": p, "type": "blob", "mode": "100644", "sha": "c" * 40}
                for p in files
            ],
        },
        STATUSES: [trusted_status(record)],
        QUEUE: [],
    }
    for path in files:
        result[f"{ROOT}/contents/{path}?ref={HEAD}"] = {
            "type": "file",
            "path": path,
            "encoding": "base64",
            "content": base64.b64encode(raw[path]).decode(),
            "size": len(raw[path]),
            "sha": "c" * 40,
        }
    return result


def admit(api: dict, context: object = CONTEXT) -> dict:
    return admission.verify_reviewed_pr(
        selector(),
        fetch=api.__getitem__,
        harness_context=context,
        harness_gate=harness_gate,
    )


# --- The shipped state --------------------------------------------------------


def test_the_shipped_switch_is_off() -> None:
    assert admission.HARNESS_ADMISSION_ENABLED is False
    assert gate.AUTO_PROMOTION_ENABLED is False


def test_switched_off_the_bot_is_not_a_dispatch_actor() -> None:
    with pytest.raises(admission.AdmissionError, match="^invalid dispatch actor$"):
        selector()


def test_switched_off_the_basis_is_unknown(monkeypatch, api) -> None:
    monkeypatch.setattr(admission, "HARNESS_ADMISSION_ENABLED", True)
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})
    payload = admit(api)
    monkeypatch.setattr(admission, "HARNESS_ADMISSION_ENABLED", False)
    with pytest.raises(admission.AdmissionError, match="^unknown admission basis$"):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )


@pytest.mark.parametrize("value", [None, 1, "true", "True", 0, [True]])
def test_only_exactly_true_opens_the_basis(monkeypatch, value) -> None:
    monkeypatch.setattr(admission, "HARNESS_ADMISSION_ENABLED", value)
    with pytest.raises(admission.AdmissionError, match="invalid dispatch actor"):
        selector()


def _recorded(api: dict) -> tuple[list[str], object]:
    seen: list[str] = []

    def fetch(path: str) -> object:
        seen.append(path)
        return copy.deepcopy(api[path])

    try:
        result: object = admission.verify_reviewed_pr(owner_lane.SELECTOR, fetch=fetch)
    except admission.AdmissionError as exc:
        result = ("refused", str(exc))
    return seen, result


@pytest.mark.parametrize("owner_approval", [False, True])
@pytest.mark.parametrize(
    "change", ["none", "changes_requested", "extra_file", "moved_main"]
)
def test_the_owner_lane_reads_and_answers_the_same_with_the_switch_on_or_off(
    monkeypatch, owner_approval: bool, change: str
) -> None:
    """The switch changes nothing for a run that an account dispatched."""

    monkeypatch.setattr(admission, "OWNER_APPROVAL_REQUIRED", owner_approval)
    api = owner_lane.api.__wrapped__()  # type: ignore[attr-defined]
    if change == "changes_requested":
        api[owner_lane.REVIEWS].append(
            {"id": 9, "state": "CHANGES_REQUESTED", "user": {"id": 5, "login": "x"}}
        )
    elif change == "extra_file":
        api[owner_lane.PR + "/files?per_page=100&page=1"].append(
            {"filename": "README.md", "status": "added"}
        )
    elif change == "moved_main":
        api[owner_lane.ROOT + "/git/ref/heads/main"] = {"object": {"sha": "9" * 40}}
    off = _recorded(api)
    monkeypatch.setattr(admission, "HARNESS_ADMISSION_ENABLED", True)
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})
    assert _recorded(api) == off


class _NoGate(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.startswith("axiom_encode"):
            raise AssertionError(f"the admission imported {name}")
        return None


def test_switched_off_the_admission_loads_alone_and_imports_no_gate() -> None:
    """As the root provisioner loads it: by file path, outside the package."""

    api = owner_lane.api.__wrapped__()  # type: ignore[attr-defined]
    spec = importlib.util.spec_from_file_location(
        "_standalone_reviewed_pr_admission", admission.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    blocker = _NoGate()
    hidden = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name.startswith("axiom_encode")
    }
    sys.modules[spec.name] = module
    sys.meta_path.insert(0, blocker)
    try:
        spec.loader.exec_module(module)
        chosen = module.selector_from_payload(dict(owner_lane.SELECTOR.__dict__))
        payload = module.verify_reviewed_pr(chosen, fetch=api.__getitem__)
        module.revalidate_admission(payload, fetch=api.__getitem__)
        with pytest.raises(module.AdmissionError, match="unknown admission basis"):
            module.revalidate_admission(
                {**payload, "admission_basis": "harness"}, fetch=api.__getitem__
            )
    finally:
        sys.meta_path.remove(blocker)
        del sys.modules[spec.name]
        sys.modules.update(hidden)
    assert payload["admission_basis"] == "owner_dispatch"


# --- The admission -------------------------------------------------------------


def test_a_bot_run_that_the_gate_admits_is_admitted(opened, api, record) -> None:
    payload = admit(api)
    assert payload["admission_basis"] == "harness"
    assert payload["harness"] == {
        "actor_id": 41898282,
        "run_attempt": 1,
        "review_status": gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest([record]),
    }
    assert "dispatcher" not in payload and "approvals" not in payload
    assert payload["record"]["binding"] == {
        "citation": CITATION,
        "rulespec_path": PATH,
        "rulespec_sha256": hashlib.sha256(PRIMARY).hexdigest(),
        "companion_sha256": hashlib.sha256(COMPANION).hexdigest(),
    }
    assert "Automatic promotion" in payload["record"]["purpose"]
    assert (
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )
        == payload
    )


def _run(api: dict, **changes: object) -> None:
    api[RUN].update(changes)


def _pull(api: dict, **changes: object) -> None:
    api[PR].update(changes)


BAD = {
    # The run.
    "actor is an account": (
        lambda api, record: _run(
            api, actor={"id": 110687043, "login": "PavelMakarchuk", "type": "User"}
        ),
        "not started by the Actions bot",
    ),
    "actor has the bot's login and another id": (
        lambda api, record: _run(api, actor={**BOT, "id": 7}),
        "not started by the Actions bot",
    ),
    "actor id is not an integer": (
        lambda api, record: _run(api, actor={**BOT, "id": "41898282"}),
        "not started by the Actions bot",
    ),
    "actor is a user named as the bot": (
        lambda api, record: _run(api, actor={**BOT, "type": "User"}),
        "not started by the Actions bot",
    ),
    "actor is absent": (
        lambda api, record: api[RUN].pop("actor"),
        "is not an object",
    ),
    "triggering actor has the bot's login and another id": (
        lambda api, record: _run(api, triggering_actor={**BOT, "id": 7}),
        "not started by the Actions bot",
    ),
    "triggering actor id is not an integer": (
        lambda api, record: _run(api, triggering_actor={**BOT, "id": "41898282"}),
        "not started by the Actions bot",
    ),
    "triggering actor is a user named as the bot": (
        lambda api, record: _run(api, triggering_actor={**BOT, "type": "User"}),
        "not started by the Actions bot",
    ),
    "a second attempt": (
        lambda api, record: _run(api, run_attempt=2),
        "not the first attempt",
    ),
    "the attempt is not a number": (
        lambda api, record: _run(api, run_attempt=True),
        "not the first attempt",
    ),
    "the attempt is absent": (
        lambda api, record: api[RUN].pop("run_attempt"),
        "not the first attempt",
    ),
    # The review status.
    "no status": (
        lambda api, record: api.__setitem__(STATUSES, []),
        "automatic promotion refused",
    ),
    "status by an account that is not enrolled": (
        lambda api, record: api.__setitem__(
            STATUSES,
            [
                trusted_status(
                    record, creator={"id": 5, "login": PUBLISHER, "type": "User"}
                )
            ],
        ),
        "automatic promotion refused",
    ),
    "status of a failed review": (
        lambda api, record: api.__setitem__(
            STATUSES, [trusted_status(record, state="failure")]
        ),
        "automatic promotion refused",
    ),
    "status for other records": (
        lambda api, record: api.__setitem__(
            STATUSES,
            [
                trusted_status(
                    record, description=gate.REVIEW_DESCRIPTION_PREFIX + "0" * 64
                )
            ],
        ),
        "automatic promotion refused",
    ),
    "two trusted statuses": (
        lambda api, record: api.__setitem__(
            STATUSES, [trusted_status(record), trusted_status(record)]
        ),
        "automatic promotion refused",
    ),
    "the status list cannot be read": (
        lambda api, record: api.pop(STATUSES),
        "automatic promotion refused",
    ),
    # The candidate.
    "a draft": (
        lambda api, record: _pull(api, draft=True),
        "is a draft",
    ),
    "no record in the body": (
        lambda api, record: _pull(api, body="prose only"),
        "automatic promotion refused",
    ),
    "the index file also changes": (
        lambda api, record: (
            api[FILES].append({"filename": admission.INDEX_PATH, "status": "modified"}),
            api[ROOT + f"/compare/{BASE}...{HEAD}"]["files"].append(
                {"filename": admission.INDEX_PATH, "status": "modified"}
            ),
            api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"].append(
                {
                    "path": admission.INDEX_PATH,
                    "type": "blob",
                    "mode": "100644",
                    "sha": "c" * 40,
                }
            ),
            api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"].append(
                {
                    "path": admission.INDEX_PATH,
                    "type": "blob",
                    "mode": "100644",
                    "sha": "1" * 40,
                }
            ),
            _pull(api, changed_files=3),
        ),
        "not a unit's module or companion",
    ),
    "changes requested": (
        lambda api, record: api[REVIEWS].append(
            {"id": 3, "state": "CHANGES_REQUESTED", "user": {"id": 5, "login": "x"}}
        ),
        "unresolved changes requested",
    ),
    # The repository.
    "the merge queue holds an entry": (
        lambda api, record: api.__setitem__(
            QUEUE, [{"ref": "refs/heads/gh-readonly-queue/main/pr-7-" + "1" * 40}]
        ),
        "merge queue is not empty",
    ),
    "the merge queue cannot be read": (
        lambda api, record: api.pop(QUEUE),
        "merge queue was not read",
    ),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_each_bad_harness_run_refuses(opened, api, record, name: str) -> None:
    change, reason = BAD[name]
    change(api, record)
    with pytest.raises(admission.AdmissionError, match=reason):
        admit(api)


def test_a_module_without_an_executable_rule_refuses(opened, api, tmp_path) -> None:
    empty = PRIMARY.split(b"rules:")[0] + b"rules:\n  - name: note\n    kind: note\n"
    record = records.make_record(
        tmp_path,
        citation=CITATION,
        rulespec_path=PATH,
        rule=empty,
        companion=COMPANION,
        encoder_version=VERSION,
    )
    entry = api[f"{ROOT}/contents/{PATH}?ref={HEAD}"]
    entry["content"] = base64.b64encode(empty).decode()
    entry["size"] = len(empty)
    api[PR]["body"] = crr.render_blocks([record])
    api[STATUSES] = [trusted_status(record)]
    with pytest.raises(admission.AdmissionError, match="no executable rule"):
        admit(api)


@pytest.mark.parametrize(
    ("context", "reason"),
    [
        (None, "not covered by a version bump"),
        ("context", "not covered by a version bump"),
        (replace(CONTEXT, encoder_head_versioned=1), "not covered by a version bump"),
        (replace(CONTEXT, signing_encoder_version=None), "version was not read"),
        (replace(CONTEXT, signing_encoder_version="0.0.1"), "automatic promotion"),
        (replace(CONTEXT, prior_dispatches=1), "already started for this head"),
        (replace(CONTEXT, prior_dispatches=None), "were not read"),
        (replace(CONTEXT, prior_dispatches=False), "were not read"),
        (replace(CONTEXT, corpus_pin_pull_requests=(7,)), "to tell: #7"),
        (replace(CONTEXT, corpus_pin_pull_requests=None), "corpus pin were not read"),
        (replace(CONTEXT, signed_pull_requests=(8,)), "may hold one: #8"),
        (replace(CONTEXT, signed_pull_requests=None), "not landed were not read"),
    ],
)
def test_the_context_facts_must_be_read(opened, api, context, reason) -> None:
    with pytest.raises(admission.AdmissionError, match=reason):
        admit(api, context)


def test_the_provisioner_call_without_a_context_refuses(opened, api) -> None:
    """``verify_reviewed_pr(selector)`` as every caller makes it today."""

    with pytest.raises(admission.AdmissionError, match="gate was not supplied"):
        admission.verify_reviewed_pr(selector(), fetch=api.__getitem__)
    # With the gate and no context, the facts of the context are unread.
    with pytest.raises(admission.AdmissionError, match="automatic promotion refused"):
        admission.verify_reviewed_pr(
            selector(), fetch=api.__getitem__, harness_gate=harness_gate
        )


def test_the_gate_switch_alone_also_refuses(monkeypatch, opened, api) -> None:
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", False)
    with pytest.raises(admission.AdmissionError, match="switched off"):
        admit(api)


def test_nobody_enrolled_refuses(monkeypatch, opened, api) -> None:
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {})
    with pytest.raises(admission.AdmissionError, match="automatic promotion refused"):
        admit(api)


def test_an_account_cannot_take_the_harness_basis(opened, api) -> None:
    """An enrolled owner's selector is judged on the owner basis."""

    owner = replace(selector(), actor="PavelMakarchuk")
    account = {"id": 110687043, "login": "PavelMakarchuk", "type": "User"}
    _run(api, actor=account, triggering_actor=account)
    payload = admission.verify_reviewed_pr(
        owner, fetch=api.__getitem__, harness_context=CONTEXT, harness_gate=harness_gate
    )
    assert payload["admission_basis"] == "owner_dispatch"
    forged = {key: value for key, value in payload.items() if key != "dispatcher"} | {
        "admission_basis": "harness",
        "harness": {"actor_id": 41898282, "run_attempt": 1, "review_status": "x"},
    }
    with pytest.raises(admission.AdmissionError, match="not the policy in force"):
        admission.revalidate_admission(
            forged, fetch=api.__getitem__, harness_gate=harness_gate
        )


def test_a_bot_run_cannot_take_an_owner_basis(opened, api) -> None:
    payload = admit(api)
    forged = {key: value for key, value in payload.items() if key != "harness"} | {
        "admission_basis": "owner_dispatch",
        "dispatcher": dict(owner_lane.DISPATCHER),
    }
    with pytest.raises(admission.AdmissionError, match="not the policy in force"):
        admission.revalidate_admission(
            forged, fetch=api.__getitem__, harness_gate=harness_gate
        )


# --- Revalidation ---------------------------------------------------------------


REVALIDATION_BAD = {
    "the status is gone": lambda api, record: api.__setitem__(STATUSES, []),
    "a second trusted status": lambda api, record: api[STATUSES].append(
        trusted_status(record, state="failure")
    ),
    "the status names other records": lambda api, record: api.__setitem__(
        STATUSES,
        [trusted_status(record, description=gate.REVIEW_DESCRIPTION_PREFIX + "0" * 64)],
    ),
    "the status failed": lambda api, record: api.__setitem__(
        STATUSES, [trusted_status(record, state="failure")]
    ),
    "the status list cannot be read": lambda api, record: api.pop(STATUSES),
    "a later attempt": lambda api, record: _run(api, run_attempt=2),
    "another triggering actor": lambda api, record: _run(
        api,
        triggering_actor={"id": 110687043, "login": "PavelMakarchuk", "type": "User"},
    ),
    "triggering actor with another id": lambda api, record: _run(
        api, triggering_actor={**BOT, "id": 7}
    ),
    "triggering actor of another type": lambda api, record: _run(
        api, triggering_actor={**BOT, "type": "User"}
    ),
    "actor with another id": lambda api, record: _run(api, actor={**BOT, "id": 7}),
    "changes requested": lambda api, record: api[REVIEWS].append(
        {"id": 3, "state": "CHANGES_REQUESTED", "user": {"id": 5, "login": "x"}}
    ),
    "main moved": lambda api, record: api.__setitem__(
        ROOT + "/git/ref/heads/main", {"object": {"sha": "9" * 40}}
    ),
}


@pytest.mark.parametrize("name", sorted(REVALIDATION_BAD))
def test_revalidation_refuses_each_change(opened, api, record, name: str) -> None:
    payload = admit(api)
    REVALIDATION_BAD[name](api, record)
    with pytest.raises(admission.AdmissionError):
        admission.revalidate_admission(
            payload, fetch=api.get, harness_gate=harness_gate
        )


def test_revalidation_refuses_when_the_gate_is_switched_off(
    monkeypatch, opened, api
) -> None:
    payload = admit(api)
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", False)
    with pytest.raises(admission.AdmissionError, match="differs from provisioned"):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )


@pytest.mark.parametrize(
    "evidence",
    [
        {"actor_id": 41898282, "run_attempt": 1},
        {"actor_id": 41898282, "run_attempt": 1, "review_status": "x", "more": 1},
        {"actor_id": 1, "run_attempt": 1, "review_status": "x"},
        {"actor_id": 41898282.0, "run_attempt": 1, "review_status": "same"},
        {"actor_id": 41898282, "run_attempt": True, "review_status": "same"},
        {"actor_id": 41898282, "run_attempt": 1.0, "review_status": "same"},
        {"actor_id": 41898282, "run_attempt": 1, "review_status": None},
        [],
    ],
)
def test_revalidation_refuses_other_evidence(opened, api, evidence) -> None:
    payload = admit(api)
    if type(evidence) is dict and evidence.get("review_status") == "same":
        evidence = evidence | {"review_status": payload["harness"]["review_status"]}
    payload = payload | {"harness": evidence}
    with pytest.raises(admission.AdmissionError):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )


def test_the_preflight_token_branch_passes_the_harness_through(
    opened, api, monkeypatch
) -> None:
    world = owner_lane._HeaderWorld(api, monkeypatch)
    payload = admission.verify_reviewed_pr(
        selector(),
        read_token=owner_lane.TOKEN,
        harness_context=CONTEXT,
        harness_gate=harness_gate,
    )
    assert payload == admit(api)
    assert world.headers() == {f"Bearer {owner_lane.TOKEN}"}
    with pytest.raises(admission.AdmissionError, match="may hold one: #8"):
        admission.verify_reviewed_pr(
            selector(),
            read_token=owner_lane.TOKEN,
            harness_context=replace(CONTEXT, signed_pull_requests=(8,)),
            harness_gate=harness_gate,
        )


def test_revalidation_reads_one_status_page_more_than_the_owner_lane(
    opened, api
) -> None:
    payload = admit(api)
    seen: list[str] = []

    def fetch(path: str) -> object:
        seen.append(path)
        return api[path]

    admission.revalidate_admission(payload, fetch=fetch, harness_gate=harness_gate)
    assert seen == [RUN, PR, ROOT + "/git/ref/heads/main", REVIEWS, STATUSES]


# --- The reader of the facts ----------------------------------------------------


def read(api: dict, **changes: object) -> gate.Facts:
    arguments: dict = {
        "repository": "TheAxiomFoundation/rulespec-us",
        "pull_request": 42,
        "head": HEAD,
        "units": ((CITATION, PATH),),
        "encoder_head_versioned": True,
        "signing_encoder_version": VERSION,
        "prior_dispatches": 0,
        "corpus_pin_pull_requests": (),
        "signed_pull_requests": (),
    } | changes
    return facts_reader.read_facts(api.__getitem__, **arguments)


def test_the_reader_gives_facts_that_the_gate_admits(opened, api) -> None:
    assert gate.decide(read(api)) == gate.Decision(True, ())


def test_the_reader_never_raises_and_the_gate_refuses_every_missing_read(
    opened, api
) -> None:
    for missing in list(api):
        if missing == RUN or "/git/trees/" in missing or "codex%2F" in missing:
            continue  # not a read of the facts reader
        partial = {path: value for path, value in api.items() if path != missing}
        decision = gate.decide(read(partial))
        assert decision.dispatch is False, missing


@pytest.mark.parametrize(
    "response", [None, [], "text", 7, {"number": 43}, {"number": "42"}]
)
def test_a_pull_request_of_another_shape_is_not_read(opened, api, response) -> None:
    api[PR] = response
    facts = read(api)
    assert facts.head_sha is None and facts.pr_state is None
    assert gate.decide(facts).dispatch is False


def test_a_pull_request_that_moved_has_no_head(opened, api) -> None:
    api[PR]["head"]["sha"] = "9" * 40
    facts = read(api)
    assert facts.head_sha is None
    assert facts.statuses == () and facts.statuses_complete is False
    assert all(unit.module_sha256 is None for unit in facts.units)
    assert gate.decide(facts).dispatch is False


def test_the_changed_file_count_must_equal_the_list(opened, api) -> None:
    api[PR]["changed_files"] = 3
    assert read(api).changed_files_complete is False


@pytest.mark.parametrize(
    ("raw", "count"),
    [
        (PRIMARY, 1),
        (PRIMARY + b"  - name: b\n    kind: derived\n", 2),
        (PRIMARY + b"  - name: b\n    kind: Derived_Relation \n", 2),
        (PRIMARY + b"  - name: b\n    kind: note\n", 1),
        (PRIMARY.split(b"rules:")[0] + b"rules: []\n", 0),
        (PRIMARY.split(b"rules:")[0], 0),
        (PRIMARY.split(b"rules:")[0] + b"rules: text\n", None),
        (b"format: other/v1\nrules:\n  - kind: parameter\n", None),
        (b"- a list\n", None),
        (b"\xff\xfe", None),
        (b"rules: [", None),
    ],
)
def test_the_rule_count(raw: bytes, count: int | None) -> None:
    assert facts_reader.rule_count(raw) == count


def _review(identity: object, reviewer: object, state: object) -> dict:
    return {"id": identity, "user": {"id": reviewer}, "state": state}


@pytest.mark.parametrize(
    ("reviews", "expected"),
    [
        ([], False),
        ([_review(1, 5, "APPROVED")], False),
        ([_review(1, 5, "CHANGES_REQUESTED")], True),
        ([_review(1, 5, "CHANGES_REQUESTED"), _review(2, 5, "APPROVED")], False),
        ([_review(2, 5, "CHANGES_REQUESTED"), _review(1, 5, "APPROVED")], True),
        ([_review(1, 5, "CHANGES_REQUESTED"), _review(2, 5, "COMMENTED")], True),
        ([_review(1, 5, "CHANGES_REQUESTED"), _review(2, 5, "DISMISSED")], False),
        ([_review(1, 5, "CHANGES_REQUESTED"), _review(2, 6, "APPROVED")], True),
        ([_review(1, 5, "NEW_STATE")], None),
        ([_review("1", 5, "APPROVED")], None),
        ([_review(1, None, "APPROVED")], None),
        ([_review(True, 5, "APPROVED")], None),
        ([{"id": 1, "state": "APPROVED"}], None),
    ],
)
def test_changes_requested(reviews: list[dict], expected: bool | None) -> None:
    assert facts_reader._changes_requested(reviews) is expected


def test_reviews_that_cannot_be_judged_are_not_complete(opened, api) -> None:
    api[REVIEWS] = [_review(1, 5, "NEW_STATE")]
    facts = read(api)
    assert facts.reviews_complete is False and facts.changes_requested is None


@pytest.mark.parametrize(
    ("refs", "expected"),
    [
        ([], 0),
        ([{"ref": "refs/heads/gh-readonly-queue/main/pr-1-" + "1" * 40}], 1),
        ([{"ref": "refs/heads/other"}], None),
        ([{"name": "x"}], None),
        (["text"], None),
        ({"message": "Not Found"}, None),
        (None, None),
        ([{"ref": "refs/heads/gh-readonly-queue/main/pr-1"}] * 100, None),
    ],
)
def test_merge_queue_entries(api, refs: object, expected: int | None) -> None:
    api[QUEUE] = refs
    assert (
        facts_reader._merge_queue_entries(
            api.__getitem__, "TheAxiomFoundation/rulespec-us"
        )
        == expected
    )


@pytest.mark.parametrize(
    "change",
    [
        {"type": "symlink"},
        {"path": "other.yaml"},
        {"encoding": "none"},
        {"content": "!!!"},
        {"content": None},
        {"size": 1},
        {"size": True},
    ],
)
def test_a_file_that_is_not_a_regular_file_is_not_read(opened, api, change) -> None:
    api[f"{ROOT}/contents/{PATH}?ref={HEAD}"].update(change)
    facts = read(api)
    assert facts.units[0].module_sha256 is None and facts.units[0].rule_count is None
    assert gate.decide(facts).dispatch is False


@pytest.mark.parametrize(
    "unit",
    [(None, PATH), (CITATION, None), (CITATION, COMPANION_PATH), (CITATION, "x.txt")],
)
def test_a_unit_that_is_not_a_module_is_not_read(opened, api, unit) -> None:
    facts = read(api, units=(unit,))
    assert facts.units[0].record is None
    assert gate.decide(facts).dispatch is False


def test_two_records_for_one_unit_are_no_record(opened, api, record) -> None:
    api[PR]["body"] = crr.render_blocks([record, record])
    assert read(api).units[0].record is None


# --- What a new signature waits for --------------------------------------------

PIN = ".axiom/toolchain.toml"
MANIFEST = ".axiom/encoding-manifests/us/statutes/7/2024/e.json"
RELEASE = "us-rulespec-2026-12-23"
OLD_RELEASE = "us-rulespec-2026-10-29"
LEDGER = "1" * 64
OLD_LEDGER = "2" * 64
PIN_TEXT = (
    "[toolchain]\n"
    f'axiom_corpus_release = "{RELEASE}"\n'
    f'axiom_corpus_release_content_sha256 = "{"3" * 64}"\n'
    f'validation_waiver_set_sha256 = "{LEDGER}"\n'
)


def _manifest(**changes: object) -> dict:
    """A signed manifest that binds the pin of ``main``; the live case."""
    return {
        "schema_version": "axiom-encode/applied-rulespec/v5",
        "source_attestation": {
            "corpus_release": RELEASE,
            "corpus_release_content_sha256": "3" * 64,
        },
        "validation_waiver_set_sha256": LEDGER,
    } | changes


def _blob(value: object, truncated: object = False) -> dict:
    text = value if type(value) is str else json.dumps(value)
    return {"text": text, "isTruncated": truncated}


def _blobs(*values: object, pin: object = PIN_TEXT) -> dict:
    slots = [value if value is None else _blob(value) for value in values]
    slots += slots[-1:] * (facts_reader.MANIFESTS_PER_REQUEST - len(slots))
    named = {f"m{n}": slot for n, slot in enumerate(slots)}
    return {"data": {"repository": {"pin": _blob(pin), **named}}}


def _files(*paths: object, total: object = None, cursor: object = None) -> dict:
    return {
        "totalCount": len(paths) if total is None else total,
        "pageInfo": {"hasNextPage": cursor is not None, "endCursor": cursor},
        "nodes": [{"path": path, "changeType": "ADDED"} for path in paths],
    }


def _open(
    number: object,
    *paths: str,
    draft: object = False,
    changed: object = "as listed",
    **more: object,
) -> dict:
    files = _files(*paths, **more)
    return {
        "number": number,
        "isDraft": draft,
        "isCrossRepository": False,
        "baseRefName": "main",
        "headRefName": f"branch-{number}",
        "headRefOid": "c" * 40,
        "changedFiles": files["totalCount"] if changed == "as listed" else changed,
        "files": files,
    }


def _page(
    *pulls: dict,
    total: object = None,
    cursor: object = None,
    pin: object = PIN_TEXT,
) -> dict:
    return {
        "data": {
            "repository": {
                "pin": _blob(pin),
                "pullRequests": {
                    "totalCount": len(pulls) if total is None else total,
                    "pageInfo": {
                        "hasNextPage": cursor is not None,
                        "endCursor": cursor,
                    },
                    "nodes": list(pulls),
                },
            }
        }
    }


def _landing(
    *answers: object, unused: int = 0
) -> tuple[facts_reader.LandingState, list[dict]]:
    left = list(answers)
    asked: list[dict] = []

    def query(text: str, variables: dict) -> object:
        assert text.startswith("query(")
        asked.append(variables)
        return left.pop(0)

    state = facts_reader.read_landing_state(query, "TheAxiomFoundation/rulespec-us")
    assert len(left) == unused
    return state, asked


def test_an_open_list_without_a_pin_or_a_manifest_holds_nothing_back() -> None:
    state, asked = _landing(_page(_open(1, "us/statutes/7/2024/e.yaml"), _open(2)))
    assert state == facts_reader.LandingState((), ())
    assert asked == [
        {"owner": "TheAxiomFoundation", "name": "rulespec-us", "after": None}
    ]


def test_a_ready_pin_change_and_every_signed_unit_are_named() -> None:
    state, _asked = _landing(
        _page(
            _open(1, PIN),
            _open(2, PIN, draft=True),
            _open(3, ".axiom/workflow-toolchain.toml"),
            _open(4, "us/statutes/7/2024/e.yaml", MANIFEST, draft=True),
            _open(5, MANIFEST),
            _open(6, "docs/.axiom/toolchain.toml", "x/.axiom/encoding-manifests/a"),
        ),
        _blobs(_manifest(), _manifest()),
    )
    assert state == facts_reader.LandingState((1, 3), (4, 5))


def test_every_page_of_pull_requests_and_of_files_is_read() -> None:
    long = _open(7, *(f"us/{n}.yaml" for n in range(100)), total=101, cursor="f1")
    state, asked = _landing(
        _page(long, total=2, cursor="p1"),
        _page(_open(8, PIN), total=2),
        {
            "data": {
                "repository": {"pullRequest": {"files": _files(MANIFEST, total=101)}}
            }
        },
        _blobs(_manifest()),
    )
    assert state == facts_reader.LandingState((8,), (7,))
    assert asked[1]["after"] == "p1"
    assert (asked[2]["number"], asked[2]["after"]) == (7, "f1")


@pytest.mark.parametrize(
    "answers",
    [
        (None,),
        ({"errors": [{"message": "x"}], **_page(_open(1))},),
        ({"data": {"repository": None}},),
        (_page(_open(1), total=2),),
        (_page(_open(1), _open(1)),),
        (_page(_open(True)),),
        (_page(_open(0)),),
        (_page(_open(1, draft=None)),),
        (_page(_open(1, PIN, total=2)),),
        (_page({"number": 1, "isDraft": False, "files": None}),),
        (_page(_open(1, changed=None)),),
        (_page(_open(1, changed=False)),),
        (_page(_open(1, None)),),  # type: ignore[arg-type]
        (_page(_open(1), total=2, cursor=""),),
        (_page(_open(1), total=2, cursor="p1"), None),
        (_page(_open(1, "a", total=2, cursor="f1")), {"data": None}),
    ],
)
def test_an_incomplete_list_is_unread_and_the_gate_refuses(
    opened, api, answers: tuple
) -> None:
    state, _asked = _landing(*answers)
    assert state == facts_reader.LandingState(None, None)
    decision = gate.decide(
        read(
            api,
            corpus_pin_pull_requests=state.corpus_pin_pull_requests,
            signed_pull_requests=state.signed_pull_requests,
        )
    )
    assert decision.dispatch is False
    assert len(decision.reasons) == 2


def test_a_file_list_that_github_cuts_short_counts_as_both() -> None:
    """GitHub lists 3,000 files and counts 3,000; the pull request has more."""
    state, asked = _landing(
        _page(
            _open(1, "us/a.yaml", total=3000, changed=4702, cursor="f1"),
            _open(2, "us/a.yaml", total=3000, changed=4702, cursor="f1", draft=True),
        )
    )
    assert state == facts_reader.LandingState((1,), (1, 2))
    assert len(asked) == 1


def test_a_list_past_the_page_bound_is_unread() -> None:
    pulls = facts_reader.MAX_PAGES + 1
    listed = [_page(_open(n), total=pulls, cursor=f"p{n}") for n in range(1, pulls)]
    listed.append(_page(_open(pulls), total=pulls))
    state, asked = _landing(*listed, unused=1)
    assert state == facts_reader.LandingState(None, None)
    assert len(asked) == facts_reader.MAX_PAGES

    pages = facts_reader.MAX_FILE_PAGES + 1
    more = [_files("us/a.yaml", total=pages, cursor="f") for _ in range(pages - 2)]
    more.append(_files("us/a.yaml", total=pages))
    answers = [{"data": {"repository": {"pullRequest": {"files": f}}}} for f in more]
    first = _page(_open(1, "us/a.yaml", total=pages, cursor="f"))
    state, asked = _landing(first, *answers, unused=1)
    assert state == facts_reader.LandingState(None, None)
    assert len(asked) == facts_reader.MAX_FILE_PAGES  # the first page is in the list


def test_files_pushed_while_the_pages_are_read_are_unread() -> None:
    first = _page(_open(1, "us/a.yaml", total=2, cursor="f"))
    grown = _files("us/b.yaml", "us/c.yaml", total=3)
    state, _asked = _landing(
        first, {"data": {"repository": {"pullRequest": {"files": grown}}}}
    )
    assert state == facts_reader.LandingState(None, None)


def _state_of(*manifests: object, **changes: object) -> facts_reader.LandingState:
    """One draft of the signing lane that holds ``manifests``."""
    paths = [f"{MANIFEST[:-5]}/{n}.json" for n in range(len(manifests))]
    pull = _open(4, *paths, draft=True) | changes
    return _landing(_page(pull), _blobs(*manifests))[0]


LIVE = facts_reader.LandingState((), (4,))
STALE = facts_reader.LandingState((), ())
OLD_ATTESTATION = {
    "corpus_release": OLD_RELEASE,
    "corpus_release_content_sha256": "4" * 64,
}


@pytest.mark.parametrize(
    "manifest",
    [
        _manifest(),
        # No attestation (a migration signs such manifests): the ledger counts.
        {k: v for k, v in _manifest().items() if k != "source_attestation"},
        # Per-file bindings survive a change of the waiver set.
        _manifest(
            validation_waiver_bindings={}, validation_waiver_set_sha256=OLD_LEDGER
        ),
        {
            k: v
            for k, v in _manifest(validation_waiver_bindings={}).items()
            if k != "validation_waiver_set_sha256"
        },
        # A prior manifest inside it that is stale says nothing about it.
        _manifest(prior_manifest={"manifest": _manifest(schema_version="old")}),
        # What cannot be judged can land as far as the reader knows.
        _manifest(schema_version="axiom-encode/applied-rulespec/v9"),
        _manifest(source_attestation=None, validation_waiver_set_sha256=None),
        "not JSON",
        "[]",
        None,
    ],
)
def test_a_live_signed_unit_that_has_not_landed_blocks(
    opened, api, manifest: object
) -> None:
    state = _state_of(manifest)
    assert state == LIVE
    decision = gate.decide(read(api, signed_pull_requests=state.signed_pull_requests))
    assert decision.dispatch is False and "#4" in decision.reasons[0]


@pytest.mark.parametrize(
    "manifest",
    [
        _manifest(source_attestation=OLD_ATTESTATION),
        _manifest(
            source_attestation=OLD_ATTESTATION, validation_waiver_set_sha256=OLD_LEDGER
        ),
        _manifest(source_attestation=OLD_ATTESTATION | {"corpus_release": RELEASE}),
        _manifest(
            source_attestation=OLD_ATTESTATION
            | {"corpus_release_content_sha256": "3" * 64}
        ),
        _manifest(validation_waiver_set_sha256=OLD_LEDGER),
        _manifest(validation_waiver_bindings={}, source_attestation=OLD_ATTESTATION),
        _manifest(schema_version="axiom-encode/applied-rulespec/v1"),
    ],
)
def test_a_signed_unit_that_the_guard_refuses_on_this_pin_does_not_block(
    opened, api, manifest: object
) -> None:
    state = _state_of(manifest)
    assert state == STALE
    assert (
        gate.decide(read(api, signed_pull_requests=state.signed_pull_requests)).dispatch
        is True
    )


def test_one_live_manifest_among_stale_ones_blocks() -> None:
    stale = _manifest(validation_waiver_set_sha256=OLD_LEDGER)
    assert _state_of(stale, stale, _manifest(), stale) == LIVE
    assert _state_of(stale, stale, stale, stale) == STALE


def test_one_request_keeps_the_pull_requests_apart() -> None:
    stale = _manifest(validation_waiver_set_sha256=OLD_LEDGER)
    pulls = _page(_open(1, MANIFEST), _open(2, MANIFEST), _open(3, MANIFEST))
    assert _landing(pulls, _blobs(stale, _manifest(), stale))[0] == (
        facts_reader.LandingState((), (2,))
    )


def test_a_deleted_manifest_is_no_signed_unit() -> None:
    pull = _open(4, MANIFEST)
    pull["files"]["nodes"][0]["changeType"] = "DELETED"
    assert _landing(_page(pull))[0] == STALE


@pytest.mark.parametrize("kind", ["MODIFIED", "RENAMED", "COPIED", "CHANGED"])
def test_a_manifest_that_is_not_new_is_judged_too(kind: str) -> None:
    pull = _open(4, MANIFEST)
    pull["files"]["nodes"][0]["changeType"] = kind
    assert _landing(_page(pull), _blobs(_manifest()))[0] == LIVE


def test_a_file_beside_the_manifests_is_none() -> None:
    """The guard takes JSON files only."""
    beside = MANIFEST.replace(".json", ".md")
    assert _landing(_page(_open(4, beside)))[0] == STALE


@pytest.mark.parametrize("order", [(1, 2, 3), (3, 2, 1), (2, 3, 1)])
def test_a_pull_request_on_top_of_a_moved_pin_counts(order: tuple) -> None:
    """Its manifest binds the pin of the branch below, also through a chain."""
    pulls = {
        1: _open(1, PIN, draft=True),
        2: _open(2, "us/a.yaml", draft=True) | {"baseRefName": "branch-1"},
        3: _open(3, MANIFEST, draft=True) | {"baseRefName": "branch-2"},
    }
    state = _landing(_page(*(pulls[n] for n in order)))[0]
    assert state == facts_reader.LandingState((), (3,))


def test_a_pull_request_from_main_does_not_move_the_pin_of_main() -> None:
    stale = _manifest(source_attestation=OLD_ATTESTATION)
    pulls = _page(
        _open(1, PIN, draft=True),
        _open(2, "us/a.yaml") | {"headRefName": "main", "baseRefName": "branch-1"},
        _open(3, PIN, draft=True) | {"headRefName": "main"},
        _open(4, MANIFEST),
    )
    assert _landing(pulls, _blobs(stale))[0] == STALE


@pytest.mark.parametrize("name", ["main", "branch-9"])
def test_a_fork_that_moves_the_pin_counts_under_any_branch_name(name: str) -> None:
    fork = {"headRefName": name, "isCrossRepository": True}
    pulls = _page(_open(4, PIN, MANIFEST, draft=True) | fork)
    assert _landing(pulls)[0] == LIVE
    on_top = {**fork, "baseRefName": "branch-1"}
    pulls = _page(_open(4, MANIFEST) | on_top, _open(1, PIN, draft=True))
    assert _landing(pulls)[0] == LIVE


def test_a_branch_of_a_fork_is_not_the_branch_of_that_name_here() -> None:
    """A base is a branch of this repository."""
    stale = _manifest(source_attestation=OLD_ATTESTATION)
    pulls = _page(
        _open(1, "us/a.yaml"),
        _open(2, PIN, draft=True)
        | {"headRefName": "branch-1", "isCrossRepository": True},
        _open(4, MANIFEST) | {"baseRefName": "branch-1"},
    )
    assert _landing(pulls, _blobs(stale))[0] == STALE


def test_a_pull_request_on_top_of_an_ordinary_branch_is_judged() -> None:
    """The signing lane opens its pull requests into the candidate branch."""
    stale = _manifest(source_attestation=OLD_ATTESTATION)
    pulls = _page(
        _open(1, "us/a.yaml"), _open(4, MANIFEST) | {"baseRefName": "branch-1"}
    )
    assert _landing(pulls, _blobs(stale))[0] == STALE
    assert _landing(pulls, _blobs(_manifest()))[0] == LIVE


def test_a_pull_request_that_moves_the_pin_counts_with_its_own_manifests() -> None:
    """They bind the pin of the pull request, not the pin of ``main``."""
    draft = _open(4, PIN, MANIFEST, draft=True)
    assert _landing(_page(draft))[0] == LIVE
    ready = _open(4, PIN, MANIFEST)
    assert _landing(_page(ready))[0] == facts_reader.LandingState((4,), (4,))


def test_manifests_are_read_in_full_requests_at_the_head_of_their_pull_request() -> (
    None
):
    size = facts_reader.MANIFESTS_PER_REQUEST
    paths = [f"{MANIFEST[:-5]}/{n}.json" for n in range(size)]
    stale = _manifest(validation_waiver_set_sha256=OLD_LEDGER)
    pulls = _page(_open(1, *paths), _open(2, MANIFEST))
    state, asked = _landing(pulls, _blobs(*[stale] * size), _blobs(_manifest()))
    assert state == facts_reader.LandingState((), (2,))
    assert asked[1]["e0"] == f"{'c' * 40}:{paths[0]}"
    assert asked[2]["e0"] == asked[2][f"e{size - 1}"] == f"{'c' * 40}:{MANIFEST}"


@pytest.mark.parametrize(
    "answers",
    [
        # Another pin in the second answer: ``main`` moved during the read.
        (
            _page(_open(4, MANIFEST)),
            _blobs(_manifest(), pin=PIN_TEXT.replace(LEDGER, OLD_LEDGER)),
        ),
        (_page(_open(4, MANIFEST)), None),
        (_page(_open(4, MANIFEST)), {"errors": [1], **_blobs(_manifest())}),
        (_page(pin="not toml ["),),
        (_page(pin="[toolchain]\n"),),
        (_page(pin=PIN_TEXT.replace(LEDGER, "short")),),
        (_page(pin=PIN_TEXT.replace(RELEASE, "")),),
        (_page(_open(4) | {"headRefOid": None}),),
        (_page(_open(4) | {"headRefName": None}),),
        (_page(_open(4) | {"baseRefName": None}),),
        (_page(_open(4) | {"isCrossRepository": None}),),
    ],
)
def test_without_one_readable_pin_nothing_is_known(answers: tuple) -> None:
    assert _landing(*answers)[0] == facts_reader.LandingState(None, None)


def test_a_pin_file_that_github_cuts_short_is_unread() -> None:
    page = _page()
    page["data"]["repository"]["pin"]["isTruncated"] = True
    assert _landing(page)[0] == facts_reader.LandingState(None, None)


def test_a_manifest_that_github_cuts_short_blocks() -> None:
    stale = json.dumps(_manifest(validation_waiver_set_sha256=OLD_LEDGER))
    answer = _blobs(stale)
    answer["data"]["repository"]["m0"]["isTruncated"] = True
    assert _landing(_page(_open(4, MANIFEST)), answer)[0] == LIVE


def test_a_query_that_fails_is_unread() -> None:
    def query(_text: str, _variables: dict) -> object:
        raise ValueError("GitHub answered 502")

    assert facts_reader.read_landing_state(
        query, "TheAxiomFoundation/rulespec-us"
    ) == facts_reader.LandingState(None, None)


# --- The environment of a signing run -------------------------------------------

HARNESS_RUN = {
    "actor": "github-actions[bot]",
    "run_attempt": 1,
    "queue_id": "",
    "promotion": True,
}


def test_switched_off_every_run_signs_in_the_reviewed_environment() -> None:
    assert admission.signing_environment_name(**HARNESS_RUN) == "production-signing"


def test_a_harness_run_signs_in_the_automatic_environment(opened) -> None:
    assert admission.signing_environment_name(**HARNESS_RUN) == "apply-signing"
    assert (
        admission.HARNESS_SIGNING_ENVIRONMENT != admission.REVIEWED_SIGNING_ENVIRONMENT
    )


@pytest.mark.parametrize(
    "change",
    [
        {"actor": "PavelMakarchuk"},
        {"actor": "github-actions"},
        {"actor": "GitHub-Actions[bot]"},
        {"actor": None},
        {"run_attempt": 2},
        {"run_attempt": "1"},
        {"run_attempt": True},
        {"run_attempt": 1.0},
        {"queue_id": "snap-ut"},
        {"queue_id": None},
        {"promotion": False},
        {"promotion": 1},
        {"promotion": "true"},
        {"promotion": None},
    ],
)
def test_every_other_run_signs_in_the_reviewed_environment(opened, change) -> None:
    assert (
        admission.signing_environment_name(**(HARNESS_RUN | change))
        == "production-signing"
    )


def test_the_signing_job_still_names_the_reviewed_environment_as_a_literal() -> None:
    workflow = (
        Path(admission.__file__).parents[2]
        / ".github"
        / "workflows"
        / "targeted-signed-reencode.yml"
    ).read_text(encoding="utf-8")
    assert workflow.count("    environment: production-signing\n") == 1
    assert "apply-signing" not in workflow
    assert "signing_environment" not in workflow


# --- Review round 1 -------------------------------------------------------------


def _counted(api: dict) -> tuple[list[str], object]:
    seen: list[str] = []

    def fetch(path: str) -> object:
        seen.append(path)
        return api[path]

    return seen, fetch


def test_the_anonymous_reads_of_one_harness_run_fit_one_hour(opened, api) -> None:
    """Two admissions and three revalidations, as one signing run makes them."""

    seen, fetch = _counted(api)
    payload = admission.verify_reviewed_pr(
        selector(), fetch=fetch, harness_context=CONTEXT, harness_gate=harness_gate
    )
    admitted = len(seen)
    admission.revalidate_admission(payload, fetch=fetch, harness_gate=harness_gate)
    revalidated = len(seen) - admitted
    units = 1
    assert admitted == 18 + 4 * units
    assert revalidated == 5
    assert admission.HARNESS_MAX_UNITS == 1
    assert (
        2 * admitted + 3 * revalidated
        == 51 + 8 * admission.HARNESS_MAX_UNITS
        <= admission.ANONYMOUS_REQUESTS_PER_HOUR
    )
    assert 51 + 8 * (admission.HARNESS_MAX_UNITS + 1) > 60


def test_a_batch_over_the_harness_unit_limit_refuses(opened, api, monkeypatch) -> None:
    calls: list[object] = []
    monkeypatch.setattr(admission, "HARNESS_MAX_UNITS", 0)
    monkeypatch.setattr(gate, "decide", lambda facts: calls.append(facts))
    with pytest.raises(admission.AdmissionError, match="1 units; the limit is 0"):
        admit(api)
    assert calls == []


@pytest.mark.parametrize("limit", [True, None, "1", 1.0])
def test_a_unit_limit_that_is_not_a_number_refuses(
    opened, api, monkeypatch, limit
) -> None:
    monkeypatch.setattr(admission, "HARNESS_MAX_UNITS", limit)
    with pytest.raises(admission.AdmissionError, match="the limit is"):
        admit(api)


def test_a_gate_from_another_directory_refuses(
    opened, api, monkeypatch, tmp_path
) -> None:
    """The provisioner loads the admission from the attested encoder."""

    payload = admit(api)
    monkeypatch.setattr(gate, "__file__", str(tmp_path / "auto_promotion_gate.py"))
    with pytest.raises(admission.AdmissionError, match="not the one of this encoder"):
        admit(api)
    with pytest.raises(admission.AdmissionError, match="not the one of this encoder"):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )


@pytest.mark.parametrize("module", [facts_reader, None])
def test_a_reader_from_another_directory_refuses(
    opened, api, monkeypatch, tmp_path, module
) -> None:
    from axiom_encode import candidate_review_status

    payload = admit(api)
    if module is None:
        monkeypatch.setattr(candidate_review_status, "__file__", str(tmp_path / "x.py"))
        with pytest.raises(admission.AdmissionError, match="not the one of this"):
            admission.revalidate_admission(
                payload, fetch=api.__getitem__, harness_gate=harness_gate
            )
    else:
        monkeypatch.setattr(module, "__file__", None)
        with pytest.raises(admission.AdmissionError, match="not the one of this"):
            admit(api)


# --- The gate is passed in, never imported -------------------------------------


def test_without_a_gate_the_harness_basis_refuses_before_any_candidate_read(
    opened, api
) -> None:
    payload = admit(api)
    seen, fetch = _counted(api)
    with pytest.raises(admission.AdmissionError, match="gate was not supplied"):
        admission.verify_reviewed_pr(selector(), fetch=fetch, harness_context=CONTEXT)
    assert seen == [RUN]
    seen, fetch = _counted(api)
    with pytest.raises(admission.AdmissionError, match="gate was not supplied"):
        admission.revalidate_admission(payload, fetch=fetch)
    assert seen == [RUN]


class _Gate:
    """A stand-in with the two questions and a chosen file."""

    def __init__(self, file: object, answer: object = None) -> None:
        self.__file__ = file
        self.answer = answer

    def decide(self, fetch, **facts):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def status_unchanged(self, fetch, **facts):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(
    "file",
    [
        None,
        1,
        "auto_promotion_admission.py",
        str(Path(admission.__file__).with_name("auto_promotion_gate.py")),
        str(
            Path(admission.__file__).parent / "harness" / "auto_promotion_admission.py"
        ),
    ],
)
def test_a_gate_that_is_not_the_module_beside_the_admission_refuses(
    opened, api, file
) -> None:
    payload = admit(api)
    other = _Gate(file, ("x", ()))
    with pytest.raises(admission.AdmissionError, match="not the one of this encoder"):
        admission.verify_reviewed_pr(
            selector(),
            fetch=api.__getitem__,
            harness_context=CONTEXT,
            harness_gate=other,
        )
    with pytest.raises(admission.AdmissionError, match="not the one of this encoder"):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=other
        )


def test_an_object_that_names_the_gate_file_is_not_the_gate(opened, api) -> None:
    """Only the imported module passes, as an import by name would give it."""

    import types

    payload = admit(api)
    named = _Gate(harness_gate.__file__, ("forged", ()))
    copy_ = types.ModuleType(harness_gate.__name__)
    copy_.__file__ = harness_gate.__file__
    copy_.decide = lambda fetch, **facts: ("forged", ())  # type: ignore[attr-defined]
    copy_.status_unchanged = lambda fetch, **facts: True  # type: ignore[attr-defined]
    for forged in (named, copy_):
        with pytest.raises(admission.AdmissionError, match="not the one of this"):
            admission.verify_reviewed_pr(
                selector(),
                fetch=api.__getitem__,
                harness_context=CONTEXT,
                harness_gate=forged,
            )
        with pytest.raises(admission.AdmissionError, match="not the one of this"):
            admission.revalidate_admission(
                payload, fetch=api.__getitem__, harness_gate=forged
            )


@pytest.mark.parametrize(
    "answer",
    [
        None,
        True,
        "status",
        ("status",),
        ("status", (), ()),
        ["status", ()],
        ("status", []),
        ("status", None),
        ("status", ("a reason",)),
        ("", ()),
        (None, ()),
        (b"status", ()),
        (None, ("a reason", "another")),
        RuntimeError("the reader broke"),
        KeyError("x"),
    ],
)
def test_any_answer_but_a_status_and_no_reason_refuses(
    opened, api, monkeypatch, answer
) -> None:
    stand_in = _Gate(harness_gate.__file__, answer)
    monkeypatch.setattr(harness_gate, "decide", stand_in.decide)
    with pytest.raises(admission.AdmissionError, match="automatic promotion refused"):
        admit(api)


@pytest.mark.parametrize(
    "answer", [None, False, 1, "True", [True], RuntimeError("the reader broke")]
)
def test_any_answer_but_true_fails_revalidation(
    opened, api, monkeypatch, answer
) -> None:
    payload = admit(api)
    stand_in = _Gate(harness_gate.__file__, answer)
    monkeypatch.setattr(harness_gate, "status_unchanged", stand_in.status_unchanged)
    with pytest.raises(admission.AdmissionError):
        admission.revalidate_admission(
            payload, fetch=api.__getitem__, harness_gate=harness_gate
        )


def test_the_gate_side_refuses_as_a_value_not_as_an_error(opened, api) -> None:
    facts = {
        "repository": "TheAxiomFoundation/rulespec-us",
        "pull_request": 42,
        "head": HEAD,
        "units": ((CITATION, PATH),),
        "encoder_head_versioned": CONTEXT.encoder_head_versioned,
        "signing_encoder_version": CONTEXT.signing_encoder_version,
        "prior_dispatches": CONTEXT.prior_dispatches,
        "corpus_pin_pull_requests": CONTEXT.corpus_pin_pull_requests,
        "signed_pull_requests": CONTEXT.signed_pull_requests,
    }
    status, reasons = harness_gate.decide(api.__getitem__, **facts)
    assert type(status) is str and status and reasons == ()
    refused = harness_gate.decide(
        api.__getitem__, **(facts | {"encoder_head_versioned": None})
    )
    assert refused[0] is None and refused[1]
    assert harness_gate.status_unchanged(
        api.__getitem__, repository=facts["repository"], head=HEAD, review_status=status
    )
    assert not harness_gate.status_unchanged(
        api.__getitem__, repository=facts["repository"], head=HEAD, review_status="x"
    )


def test_the_admission_file_names_no_module_of_the_package() -> None:
    """The merge guard bundle and the root provisioner load it without the gate."""

    import ast

    tree = ast.parse(Path(admission.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names = [node.module or ""]
        else:
            continue
        assert all(name.split(".")[0] in sys.stdlib_module_names for name in names)


def test_the_reader_of_the_facts_imports_nothing_of_the_harness() -> None:
    import ast

    tree = ast.parse(Path(facts_reader.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert "harness" not in (node.module or ""), ast.dump(node)
            assert all("harness" not in alias.name for alias in node.names)
        if isinstance(node, ast.Import):
            assert all("harness" not in alias.name for alias in node.names)
    # Every import is at module level, inside the admission's import guard.
    assert all(
        not isinstance(inner, (ast.Import, ast.ImportFrom))
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        for inner in ast.walk(node)
    )
