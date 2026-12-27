"""Central encode queue: direct claims (``queue claim --citation``).

A party that encodes outside the packages (a line of direct signed encodes)
claims one named citation before it encodes, then reports the outcome or
releases the claim. The claim, its outcome and its expiry keep every other
party off the unit, the units above it and the units below it. The tests
marked known-bad fail on main: main has no direct claim, and its package
claim hands out a unit whose parent is leased in another package.
"""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base
from tests import test_encode_queue_attempts as attempts_tests
from tests import test_encode_queue_global_lists as global_tests

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim = base.make_queue, base.seed, base.claim
A, B, V1, V2 = base.A, base.B, base.V1, base.V2
entry = attempts_tests.entry

DOC = "us-az/manual/des/doc"
OUTSIDE = "us-nh/manual/dhhs/fam/600"
MAX = {"machine": "direct-line", "person": "bob"}


def direct(queue, citation, *, version=V1, owner=MAX, **kwargs):
    return queue.claim_citation(citation, encoder_version=version, **owner, **kwargs)


# ------------------------------------------------------------- known-bad


def test_a_direct_claim_keeps_every_party_off_the_tree(store, clock):
    """Known-bad: main has no direct claim, so a direct encode and a queue
    worker can encode the same text."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, f"{DOC}/p1", f"{DOC}/p2/i", A]})
    answer = direct(queue, f"{DOC}/p2", hold_hours=6)
    assert answer["state"] == "claimed" and answer["repeated"] is False
    assert model.is_direct_lease(answer["claim_id"])
    assert answer["expires_at"] == model.format_time(clock.now + timedelta(hours=6))
    # A package claim skips the unit above and the unit below.
    claimed = [x["citation"] for x in claim(queue, count=4)]
    assert claimed == [f"{DOC}/p1", A]
    # A second direct claim on the tree is refused, for every party.
    for citation in (DOC, f"{DOC}/p2", f"{DOC}/p2/i/a"):
        with pytest.raises(QueueError, match="is not free: direct claim"):
            direct(queue, citation, owner={"machine": "m2", "person": "carol"})
    states = base.states(queue)
    assert states[DOC] == states[f"{DOC}/p2/i"] == "blocked"


def test_a_package_claim_refuses_a_unit_whose_tree_is_leased_elsewhere(store):
    """Known-bad: on main a unit whose parent has a live lease in another
    package is handed out, so two workers encode overlapping text."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC], "tanf-us-az": [f"{DOC}/p1", B]})
    assert [x["citation"] for x in claim(queue, package="snap-us-az")] == [DOC]
    claimed = claim(queue, package="tanf-us-az", count=2)
    assert [x["citation"] for x in claimed] == [B]
    queue.release(DOC, ledger_lease(queue, DOC), machine="m1", person="alice")
    queue.release(B, claimed[0]["lease_id"], machine="m1", person="alice")
    # And the other way: a leased child keeps its parent from a claim.
    assert [x["citation"] for x in claim(queue, package="tanf-us-az")] == [f"{DOC}/p1"]
    assert claim(queue, package="snap-us-az") == []


def test_a_lease_in_the_same_package_does_not_block_its_tree(store):
    """The tree rule across packages only: one worker of one package keeps
    its existing order."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, f"{DOC}/p1"]})
    assert [x["citation"] for x in claim(queue, count=2)] == [DOC, f"{DOC}/p1"]


# ------------------------------------------------------------ the claim


def test_a_direct_claim_is_refused_on_a_held_attempted_or_claimed_tree(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, DOC], "tanf-us-az": [OUTSIDE]})
    global_tests.publish_holds(queue, [f"{A}/x"], scope="all")
    attempts_tests.publish(queue, [entry(f"{B}/y", "candidate")], scope="all")
    with pytest.raises(QueueError, match="on the hold list|hold"):
        direct(queue, A)
    with pytest.raises(QueueError, match="attempted"):
        direct(queue, B)
    lease = claim(queue, count=1, package="snap-us-az")
    assert lease[0]["citation"] == DOC
    with pytest.raises(QueueError, match="reserved in package snap-us-az"):
        direct(queue, f"{DOC}/p9")
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    with pytest.raises(QueueError, match="assigned to carol"):
        direct(queue, OUTSIDE)
    # The assignee may claim it directly.
    direct(queue, OUTSIDE, owner={"machine": "m3", "person": "carol"})
    # A citation that no list or package names is free.
    assert direct(queue, "us-tx/manual/hhsc/a/1")["state"] == "claimed"


def test_the_same_request_returns_the_same_claim(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    one = direct(queue, OUTSIDE, request_id="req-00000001")
    two = direct(queue, OUTSIDE, request_id="req-00000001")
    assert two["repeated"] is True and two["claim_id"] == one["claim_id"]
    with pytest.raises(QueueError, match="already claimed"):
        direct(queue, f"{OUTSIDE}/x", request_id="req-00000001")
    assert len(queue.claim_list()["claims"]) == 1


def test_hold_hours_are_bounded_and_ids_are_checked(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    for hours in (0, 169, True):
        with pytest.raises(QueueError, match="1 to 168 hours|wrong type"):
            direct(queue, OUTSIDE, hold_hours=hours)
    answer = direct(queue, OUTSIDE, hold_hours=168)
    for bad in ("direct:xyz", "snap-us-az:" + "0" * 32, None):
        with pytest.raises(QueueError):
            queue.release_citation(OUTSIDE, bad, **MAX, category="not-dispatched")
    with pytest.raises(QueueError, match="is on"):
        queue.release_citation(
            f"{OUTSIDE}/x", answer["claim_id"], **MAX, category="not-dispatched"
        )


# ------------------------------------------------------- release, report


def test_a_release_frees_the_unit_and_a_report_is_an_attempt(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, f"{DOC}/p1"]})
    first = direct(queue, DOC)
    with pytest.raises(QueueError, match="another owner"):
        queue.release_citation(
            DOC, first["claim_id"], machine="m1", person="alice",
            category="not-dispatched",
        )  # fmt: skip
    with pytest.raises(QueueError, match="with --sweep"):
        queue.release_citation(
            DOC, first["claim_id"], **MAX, category="owner-sweep-no-run"
        )
    released = queue.release_citation(
        DOC, first["claim_id"], **MAX, category="not-dispatched"
    )
    assert released["state"] == "released" and released["category"] == "not-dispatched"
    again = queue.release_citation(
        DOC, first["claim_id"], **MAX, category="not-dispatched"
    )
    assert again["repeated"] is True
    with pytest.raises(QueueError, match="was released"):
        queue.report_citation(DOC, first["claim_id"], **MAX, outcome="candidate")
    assert [x["citation"] for x in claim(queue, count=1)] == [DOC]
    queue.release(DOC, ledger_lease(queue, DOC), machine="m1", person="alice")

    second = direct(queue, f"{DOC}/p1", version=V1)
    reported = queue.report_citation(
        f"{DOC}/p1", second["claim_id"], **MAX, outcome="refused",
        signing_run=42409703021,
    )  # fmt: skip
    assert reported["outcome"] == "refused" and reported["signing_run"] == 42409703021
    with pytest.raises(QueueError, match="already reported as refused"):
        queue.report_citation(f"{DOC}/p1", second["claim_id"], **MAX, outcome="unknown")
    with pytest.raises(QueueError, match="not released"):
        queue.release_citation(
            f"{DOC}/p1", second["claim_id"], **MAX, category="not-dispatched"
        )
    # Refused blocks its own version, by the rule of the attempt list:
    # under V1 the unit and its parent stay blocked; under V2 they are free.
    assert claim(queue, count=2, encoder_version=V1) == []
    with pytest.raises(QueueError, match="direct claim"):
        direct(queue, DOC, version=V1)
    status = base.states(queue, encoder_version=V2)
    assert status[DOC] == "ready"


def ledger_lease(queue, citation, package="snap-us-az"):
    return base.ledger(queue, package)[citation]["lease_id"]


def test_a_candidate_report_blocks_every_version(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC]})
    answer = direct(queue, f"{DOC}/p1")
    queue.report_citation(
        f"{DOC}/p1", answer["claim_id"], **MAX, outcome="candidate", candidate_pr=7
    )
    for version in (V1, V2):
        assert claim(queue, count=1, encoder_version=version) == []
    row = queue.check(DOC)
    assert row["free"] is False and row["blocking_claims"] == 1
    assert row["claims"][0]["relation"] == "below"
    assert row["claims"][0]["candidate_pr"] == 7


def test_an_expired_claim_counts_as_unknown_until_reported_or_swept(store, clock):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC]})
    answer = direct(queue, DOC, hold_hours=1)
    with pytest.raises(QueueError, match="a sweep frees only an expired claim"):
        queue.release_citation(
            DOC, answer["claim_id"], machine="m1", person="alice",
            category="owner-sweep-no-run", sweep=True,
        )  # fmt: skip
    clock.advance(3600 + model.LEASE_GRACE_SECONDS + 1)
    # Expired with no report: an attempt with outcome unknown, every version.
    for version in (V1, V2):
        assert claim(queue, count=1, encoder_version=version) == []
    open_claims = queue.status()["claims"]["open"]
    assert [(c["effective"], c["citation"]) for c in open_claims] == [("expired", DOC)]
    with pytest.raises(QueueError, match="is expired"):
        queue.heartbeat_citation(DOC, answer["claim_id"], **MAX)
    export = queue.central_attempts()["units"]
    assert [(r["citation"], r["state"], r["category"]) for r in export] == [
        (DOC, "direct-expired", "unknown")
    ]
    # The queue owner checks that no signing run exists, then sweeps it.
    swept = queue.release_citation(
        DOC, answer["claim_id"], machine="m1", person="alice",
        category="owner-sweep-no-run", sweep=True,
    )  # fmt: skip
    stored = queue.claim_list()["claims"][0]
    assert swept["state"] == "released"
    assert (stored["close_kind"], stored["closed_by"]) == ("sweep", "alice")
    assert [x["citation"] for x in claim(queue, count=1)] == [DOC]


def test_a_heartbeat_extends_a_live_claim(store, clock):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    answer = direct(queue, OUTSIDE, hold_hours=2)
    clock.advance(3000)
    longer = queue.heartbeat_citation(OUTSIDE, answer["claim_id"], **MAX, hold_hours=3)
    assert model.parse_time(longer["expires_at"]) == clock.now + timedelta(hours=3)
    with pytest.raises(QueueError, match="another owner"):
        queue.heartbeat_citation(
            OUTSIDE, answer["claim_id"], machine="m1", person="alice"
        )


def test_a_package_lease_ends_at_heartbeat_under_a_later_direct_claim(store, clock):
    """A lease that expired, then a direct claim, then the old holder's
    heartbeat: the lease ends as attempted and its unit never starts."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC]})
    lease = claim(queue, count=1, lease_seconds=60)[0]
    clock.advance(60 + model.LEASE_GRACE_SECONDS + 1)
    direct(queue, f"{DOC}/p1")
    answer = queue.heartbeat({DOC: lease["lease_id"]}, machine="m1", person="alice")[
        DOC
    ]
    assert answer["ok"] is False and answer["attempted"] and answer["direct"]
    assert "direct claim" in answer["error"]


# ------------------------------------------------------------ the store


def test_the_first_claim_marks_the_list_required_and_a_loss_is_damage(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    direct(queue, OUTSIDE)
    snapshot = store.snapshot()
    assert snapshot.read(model.PACKAGES_DOC)["claims"] == "required"
    store.commit(snapshot.revision, {"lists/claims.json": None}, "lose it")
    with pytest.raises(model.DamagedClaimsError, match="claims: required"):
        claim(queue, count=1)
    status = queue.status()
    assert "damaged" in status["claims"]
    assert status["packages"][0]["units"][0]["state"] == "blocked"


def test_a_claims_list_edited_by_hand_is_refused(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    direct(queue, OUTSIDE, hold_hours=2)
    snapshot = store.snapshot()
    document = snapshot.read("lists/claims.json")
    document["claims"][0]["expires_at"] = "2027-12-31T00:00:00Z"
    store.commit(snapshot.revision, {"lists/claims.json": document}, "hand")
    with pytest.raises(QueueError, match="hold seconds"):
        claim(queue, count=1)


# ------------------------------------------------------------- the kit


def test_the_kit_drops_a_unit_claimed_directly_after_its_claim(store, tmp_path):
    from axiom_encode.encode_queue.kit import Kit

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    lease = claim(queue, count=1)[0]
    lease["package"] = "snap-us-az"
    # The direct line claims a child after the lease, while the lease is
    # live: refused, so the kit's re-read finds nothing.
    with pytest.raises(QueueError, match="reserved in package"):
        direct(queue, f"{DOC}/p1")
    kit = Kit.__new__(Kit)
    kit.queue = queue
    kit.owner = {"machine": "m1", "person": "alice"}
    keep, dropped = kit.recheck_attempts([lease])
    assert keep == [lease] and dropped == []


def test_the_kit_recheck_reads_the_direct_claims(store):
    from axiom_encode.encode_queue.kit import Kit, _attempted_line

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, A]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    direct(queue, f"{DOC}/p1")
    kit = Kit.__new__(Kit)
    kit.queue = queue
    kit.owner = {"machine": "m1", "person": "alice"}
    released = []
    kit._release = released.extend
    fake = [{"citation": DOC, "package": "snap-us-az", "lease_id": "x"}]
    keep, dropped = kit.recheck_attempts(fake)
    assert keep == [] and dropped[0]["claims"][0]["citation"] == f"{DOC}/p1"
    assert released == fake
    assert "direct claim by bob" in _attempted_line(dropped[0])


# --------------------------------------------------------------- the CLI


def test_the_cli_claims_reports_and_releases_a_citation(tmp_path, capsys):
    store_dir = tmp_path / "q"
    seed(make_queue(base.LocalFileStore(store_dir)), {"snap-us-az": [A]})
    who = ("--machine", "direct-line", "--person", "bob")
    code, answer = base.run(
        capsys, store_dir, "claim", "--citation", OUTSIDE, "--hold-hours", "4",
        "--encoder-version", V1, *who,
    )  # fmt: skip
    assert code == 0 and answer["state"] == "claimed"
    claim_id = answer["claim_id"]
    code, _ = base.run(
        capsys, store_dir, "claim", "--citation", f"{OUTSIDE}/x", "--count", "2", *who
    )
    assert code == 1
    code, _ = base.run(capsys, store_dir, "claim", "--hold-hours", "4", *who)
    assert code == 1
    code, text = base.run(capsys, store_dir, "status")
    assert "Direct claims: 1 in all, 1 open" in text and claim_id in text
    code, answer = base.run(
        capsys, store_dir, "heartbeat", "--claim", f"{OUTSIDE}={claim_id}",
        "--hold-hours", "8", *who,
    )  # fmt: skip
    assert code == 0 and answer["state"] == "claimed"
    code, _ = base.run(
        capsys, store_dir, "release", OUTSIDE, "--claim-id", claim_id, *who
    )
    assert code == 1  # no category
    code, answer = base.run(
        capsys, store_dir, "report", OUTSIDE, "--claim-id", claim_id,
        "--outcome", "candidate", "--signing-run", "42409703021",
        "--candidate-pr", "9", *who,
    )  # fmt: skip
    assert code == 0 and answer["outcome"] == "candidate"
    code, answer = base.run(capsys, store_dir, "check", "--citation", OUTSIDE)
    assert answer["free"] is False and answer["claims"][0]["outcome"] == "candidate"
    out = tmp_path / "export.tsv"
    code, _ = base.run(
        capsys, store_dir, "attempts", "export", "--output", str(out),
    )  # fmt: skip
    assert f"{OUTSIDE}\tcentral-direct-reported\t" in out.read_text()
    second = base.run(
        capsys, store_dir, "claim", "--citation", "us-tx/manual/hhsc/a", *who
    )[1]["claim_id"]
    code, answer = base.run(
        capsys, store_dir, "release", "us-tx/manual/hhsc/a", "--claim-id", second,
        "--category", "run-stopped-before-model", *who,
    )  # fmt: skip
    assert code == 0 and answer["state"] == "released"
    assert json.loads((store_dir / "lists" / "claims.json").read_text())["schema"] == (
        model.CLAIMS_SCHEMA
    )
