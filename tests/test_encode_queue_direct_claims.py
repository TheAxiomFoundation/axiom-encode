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


def seed_open(queue, packages):
    """Seed, then open direct claims (the owner's last rollout step)."""

    seed(queue, packages)
    queue.init_claims(person="alice")


def direct(queue, citation, *, version=V1, owner=MAX, **kwargs):
    return queue.claim_citation(citation, encoder_version=version, **owner, **kwargs)


# ------------------------------------------------------------- known-bad


def test_a_direct_claim_keeps_every_party_off_the_tree(store, clock):
    """Known-bad: main has no direct claim, so a direct encode and a queue
    worker can encode the same text."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC, f"{DOC}/p1", f"{DOC}/p2/i", A]})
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
    seed_open(queue, {"snap-us-az": [DOC], "tanf-us-az": [f"{DOC}/p1", B]})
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
    seed_open(queue, {"snap-us-az": [DOC, f"{DOC}/p1"]})
    assert [x["citation"] for x in claim(queue, count=2)] == [DOC, f"{DOC}/p1"]


# ------------------------------------------------------------ the claim


def test_a_direct_claim_is_refused_on_a_held_attempted_or_claimed_tree(store):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A, B, DOC], "tanf-us-az": [OUTSIDE]})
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
    seed_open(queue, {"snap-us-az": [A]})
    one = direct(queue, OUTSIDE, request_id="req-00000001")
    two = direct(queue, OUTSIDE, request_id="req-00000001")
    assert two["repeated"] is True and two["claim_id"] == one["claim_id"]
    with pytest.raises(QueueError, match="already claimed"):
        direct(queue, f"{OUTSIDE}/x", request_id="req-00000001")
    assert len(queue.claim_list()["direct_claims"]) == 1


def test_hold_hours_are_bounded_and_ids_are_checked(store):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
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
    seed_open(queue, {"snap-us-az": [DOC, f"{DOC}/p1"]})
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
    seed_open(queue, {"snap-us-az": [DOC]})
    answer = direct(queue, f"{DOC}/p1")
    queue.report_citation(
        f"{DOC}/p1", answer["claim_id"], **MAX, outcome="candidate", candidate_pr=7
    )
    for version in (V1, V2):
        assert claim(queue, count=1, encoder_version=version) == []
    row = queue.check(DOC)
    assert row["free"] is False and row["blocking_claims"] == 1
    assert row["direct_claims"][0]["relation"] == "below"
    assert row["direct_claims"][0]["candidate_pr"] == 7


def test_an_expired_claim_counts_as_unknown_until_reported_or_swept(store, clock):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC]})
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
    open_claims = queue.status()["direct_claims"]["open"]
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
    stored = queue.claim_list()["direct_claims"][0]
    assert swept["state"] == "released"
    assert (stored["close_kind"], stored["closed_by"]) == ("sweep", "alice")
    assert [x["citation"] for x in claim(queue, count=1)] == [DOC]


def test_a_heartbeat_extends_a_live_claim(store, clock):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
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
    seed_open(queue, {"snap-us-az": [DOC]})
    lease = claim(queue, count=1, lease_seconds=60)[0]
    clock.advance(60 + model.LEASE_GRACE_SECONDS + 1)
    direct(queue, f"{DOC}/p1")
    answer = queue.heartbeat({DOC: lease["lease_id"]}, machine="m1", person="alice")[
        DOC
    ]
    assert answer["ok"] is False and answer["attempted"] and answer["direct"]
    assert "direct claim" in answer["error"]


# ------------------------------------------------------------ the store


def test_no_direct_claim_before_the_owner_opens_them(store):
    """Known-bad: on the first head of this PR the first claim wrote the
    marker itself, so one claim by another party locked every older runtime
    and kit out of the whole queue."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    with pytest.raises(QueueError, match="queue direct-claims init"):
        direct(queue, OUTSIDE)
    assert "direct_claims" not in store.snapshot().read(model.PACKAGES_DOC)
    assert queue.claim_list() is None
    first = queue.init_claims(person="alice")
    assert first == {"changed": True, "claims_required": True}
    assert queue.init_claims(person="alice")["changed"] is False
    assert queue.claim_list() == model.empty_claims()
    assert direct(queue, OUTSIDE)["state"] == "claimed"


def test_init_never_makes_a_lost_list_again_and_a_loss_is_damage(store):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
    direct(queue, OUTSIDE)
    snapshot = store.snapshot()
    assert snapshot.read(model.PACKAGES_DOC)["direct_claims"] == "required"
    store.commit(snapshot.revision, {"lists/direct_claims.json": None}, "lose it")
    with pytest.raises(QueueError, match="restore it from the branch history"):
        queue.init_claims(person="alice")
    with pytest.raises(model.DamagedClaimsError, match="direct_claims: required"):
        claim(queue, count=1)
    status = queue.status()
    assert "damaged" in status["direct_claims"]
    assert status["packages"][0]["units"][0]["state"] == "blocked"


def test_a_claims_list_edited_by_hand_is_refused(store):
    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
    direct(queue, OUTSIDE, hold_hours=2)
    snapshot = store.snapshot()
    document = snapshot.read("lists/direct_claims.json")
    document["direct_claims"][0]["expires_at"] = "2027-12-31T00:00:00Z"
    store.commit(snapshot.revision, {"lists/direct_claims.json": document}, "hand")
    with pytest.raises(QueueError, match="hold seconds"):
        claim(queue, count=1)


# ------------------------------------------------------------- the kit


def test_a_direct_claim_on_a_leased_tree_is_refused_so_the_kit_keeps_its_unit(
    store, tmp_path
):
    from axiom_encode.encode_queue.kit import Kit

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC]})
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
    seed_open(queue, {"snap-us-az": [DOC, A]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    direct(queue, f"{DOC}/p1")
    kit = Kit.__new__(Kit)
    kit.queue = queue
    kit.owner = {"machine": "m1", "person": "alice"}
    released = []
    kit._release = released.extend
    fake = [{"citation": DOC, "package": "snap-us-az", "lease_id": "x"}]
    keep, dropped = kit.recheck_attempts(fake)
    assert keep == [] and dropped[0]["direct_claims"][0]["citation"] == f"{DOC}/p1"
    assert released == fake
    assert "direct claim by bob" in _attempted_line(dropped[0])


# --------------------------------------------------------------- the CLI


def test_the_cli_claims_reports_and_releases_a_citation(tmp_path, capsys):
    store_dir = tmp_path / "q"
    seed_open(make_queue(base.LocalFileStore(store_dir)), {"snap-us-az": [A]})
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
    assert (
        answer["free"] is False and answer["direct_claims"][0]["outcome"] == "candidate"
    )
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
    stored = json.loads((store_dir / "lists" / "direct_claims.json").read_text())
    assert stored["schema"] == model.CLAIMS_SCHEMA
    assert model.CLAIMS_SCHEMA == "axiom-encode/central-queue/direct-claims/v1"


# ------------------------------------------------ second review of #3384


def test_every_export_row_says_it_blocks_the_tree(store):
    """Known-bad: the first head had no ``match``, and machine 1's filter
    matched the ``unit`` column exactly, so a claim on DOC did not keep it
    off DOC/p1."""

    from axiom_encode.encode_queue.cli import EXPORT_HEADER, export_tsv

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
    claim(queue, count=1)
    direct(queue, DOC)
    export = queue.central_attempts()
    assert {r["match"] for r in export["units"]} == {"tree"}
    text = export_tsv(export)
    assert EXPORT_HEADER[-1] == "match"
    assert "# match: tree rows block the unit, every unit above it" in text
    assert f"{DOC}\tcentral-direct-live\t" in text
    assert all(line.endswith("\ttree") for line in text.splitlines()[-2:])


def test_a_live_claim_never_hides_behind_an_earlier_reported_one(store):
    """Known-bad: the export kept one row per citation, so a live claim
    under V2 after a refused one under V1 was not a row."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
    first = direct(queue, OUTSIDE, version=V1)
    queue.report_citation(OUTSIDE, first["claim_id"], **MAX, outcome="refused")
    second = direct(queue, OUTSIDE, version=V2)
    rows = [r for r in queue.central_attempts()["units"] if r["citation"] == OUTSIDE]
    assert [r["state"] for r in rows] == ["direct-live", "direct-reported"]
    assert second["state"] == "claimed"


def sweep(queue, citation, claim_id, note=""):
    return queue.release_citation(
        citation, claim_id, machine="m1", person="alice",
        category="owner-sweep-no-run", sweep=True, note=note,
    )  # fmt: skip


def test_the_owner_report_after_a_sweep_is_recorded_and_blocks(store, clock):
    """Known-bad: on the first head a report after a sweep was refused, so
    a run that did reach the model left no attempt and the unit was free."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC]})
    answer = direct(queue, DOC, hold_hours=1)
    clock.advance(3600 + model.LEASE_GRACE_SECONDS + 1)
    sweep(queue, DOC, answer["claim_id"], note="no signing run found")
    assert base.states(queue)[DOC] == "ready"
    late = queue.report_citation(
        DOC, answer["claim_id"], **MAX, outcome="candidate", signing_run=5
    )
    assert late["state"] == "reported" and late["outcome"] == "candidate"
    assert (late["swept_by"], late["closed_by"]) == ("alice", "bob")
    stored = queue.claim_list()["direct_claims"][0]
    assert stored["swept_at"] and stored["close_kind"] == "report"
    assert "category" not in stored
    # The sweeper's note stays, as ``swept_note``.
    assert stored["swept_note"] == late["swept_note"] == "no signing run found"
    assert "note" not in stored
    for version in (V1, V2):
        assert claim(queue, count=1, encoder_version=version) == []
    # A second report is the same answer; another outcome is refused.
    again = queue.report_citation(DOC, answer["claim_id"], **MAX, outcome="candidate")
    assert again["repeated"] is True
    # A plain release is never reported over.
    other = direct(queue, OUTSIDE)
    queue.release_citation(OUTSIDE, other["claim_id"], **MAX, category="not-dispatched")
    with pytest.raises(QueueError, match="was released"):
        queue.report_citation(OUTSIDE, other["claim_id"], **MAX, outcome="unknown")


def test_a_sweep_and_claims_init_act_as_the_gh_login(
    tmp_path, capsys, monkeypatch: pytest.MonkeyPatch, clock
):
    """Known-bad: on the first head a sweep took any typed --person."""

    from axiom_encode.encode_queue import cli

    store_dir = tmp_path / "q"
    local = base.LocalFileStore(store_dir, clock=clock)
    seed(make_queue(local), {"snap-us-az": [A]})
    monkeypatch.setattr(cli, "_store", lambda args: local)
    monkeypatch.setattr(cli, "_gh_login", lambda: "alice")
    repo = ("--repo", "example/repo")
    code = base.run_queue([*repo, "direct-claims", "init", "--person", "mallory"])
    assert code == 1 and "is not the gh login 'alice'" in capsys.readouterr().err
    code = base.run_queue([*repo, "direct-claims", "init", "--person", "alice"])
    assert code == 0 and json.loads(capsys.readouterr().out)["claims_required"]
    who = ("--machine", "direct-line", "--person", "bob")
    assert base.run_queue([*repo, "claim", "--citation", OUTSIDE, *who]) == 0
    claim_id = json.loads(capsys.readouterr().out)["claim_id"]
    clock.advance(48 * 3600 + model.LEASE_GRACE_SECONDS + 1)
    argv = [
        *repo, "release", OUTSIDE, "--claim-id", claim_id, "--sweep",
        "--category", "owner-sweep-no-run", "--machine", "m1",
    ]  # fmt: skip
    assert base.run_queue([*argv, "--person", "mallory"]) == 1
    assert "is not the gh login" in capsys.readouterr().err
    assert base.run_queue([*argv, "--person", "alice"]) == 0
    capsys.readouterr()
    stored = make_queue(local).claim_list()["direct_claims"][0]
    assert (stored["closed_by"], stored["close_kind"]) == ("alice", "sweep")


def test_an_expired_encoding_lease_elsewhere_blocks_the_tree(store, clock):
    """Known-bad: the first head counted live leases only, so the parent of
    a unit whose encode may have reached the model was handed out."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC], "tanf-us-az": [f"{DOC}/p1"]})
    lease = claim(queue, package="tanf-us-az", lease_seconds=60)[0]
    queue.heartbeat({lease["citation"]: lease["lease_id"]}, machine="m1",
                    person="alice", encoding=True)  # fmt: skip
    clock.advance(60 + model.LEASE_GRACE_SECONDS + 1)
    assert claim(queue, package="snap-us-az") == []
    # The direct claim says the same about the same tree.
    with pytest.raises(QueueError, match="attempted in package tanf-us-az"):
        direct(queue, DOC)


def test_two_direct_claims_racing_for_one_citation_get_it_once(store):
    """A write conflict retries on a new snapshot and checks again."""

    import threading

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [A]})
    racing = base._MeetAfterFirstRead(store)
    results: dict[str, object] = {}

    def worker(person: str) -> None:
        try:
            results[person] = direct(
                make_queue(racing), OUTSIDE,
                owner={"machine": f"line-{person}", "person": person},
            )  # fmt: skip
        except QueueError as error:
            results[person] = error

    threads = [threading.Thread(target=worker, args=(p,)) for p in ("bob", "carol")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    won = [p for p, r in results.items() if isinstance(r, dict)]
    lost = [r for r in results.values() if isinstance(r, QueueError)]
    assert len(won) == 1 and len(lost) == 1
    assert "is not free: direct claim" in str(lost[0])
    assert len(queue.claim_list()["direct_claims"]) == 1


def test_an_encoding_heartbeat_on_a_revived_lease_never_starts_it(store, clock):
    """An expired ``reserved`` lease is still its owner's until another
    claim. A direct claim on its tree in between: the heartbeat that marks
    it ``encoding`` ends it instead, and the unit never starts."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [DOC]})
    lease = claim(queue, count=1, lease_seconds=60)[0]
    clock.advance(60 + model.LEASE_GRACE_SECONDS + 1)
    direct(queue, f"{DOC}/p1")
    answer = queue.heartbeat(
        {DOC: lease["lease_id"]}, machine="m1", person="alice", encoding=True
    )[DOC]
    assert answer["ok"] is False and answer["direct"] is True
    assert base.ledger(queue)[DOC]["state"] == "ready"


def test_a_direct_claim_on_a_one_attempt_tree_counts_every_attempt(store):
    """Known-bad: the first head judged attempts by version only, so a
    citation refused under V1 above a member of a one-attempt package was
    claimed directly under V2."""

    queue = make_queue(store)
    seed_open(queue, {"snap-us-az": [B], "tanf-us-az": [f"{DOC}/p1"]})
    queue.set_package_policy("tanf-us-az", person="alice", one_attempt=True)
    attempts_tests.publish(queue, [entry(DOC, "refused", V1)], scope="all")
    with pytest.raises(QueueError, match="attempted"):
        direct(queue, DOC, version=V2)
    # A closed claim counts the same way: refused under V1 on B/x.
    first = direct(queue, f"{OUTSIDE}/x", version=V1)
    queue.report_citation(f"{OUTSIDE}/x", first["claim_id"], **MAX, outcome="refused")
    second = direct(queue, f"{OUTSIDE}/x", version=V2)
    assert second["state"] == "claimed"
    queue.release_citation(
        f"{OUTSIDE}/x", second["claim_id"], **MAX, category="not-dispatched"
    )
    seed(queue, {"wic-us-nh": [f"{OUTSIDE}/x/y"]})
    # Without the one-attempt rule, the refused V1 claim leaves V2 free.
    assert queue.check(OUTSIDE, encoder_version=V2, person="carol")["free"] is True
    queue.set_package_policy("wic-us-nh", person="alice", one_attempt=True)
    # Now only the closed V1 claim, under the one-attempt rule, refuses.
    with pytest.raises(QueueError, match="direct claim"):
        direct(queue, OUTSIDE, version=V2, owner={"machine": "m3", "person": "carol"})


def test_free_means_the_direct_claim_succeeds(store, clock):
    """Property on a few states: a direct claim of C by a person succeeds
    exactly when ``check(C, V, person)`` says ``free`` and ``claims_open``.
    ``check`` with no version counts every attempt, so its ``free`` is never
    true where the versioned one is false."""

    queue = make_queue(store)
    seed(
        queue,
        {
            "snap-us-az": [f"{DOC}/leased", f"{DOC}/ready"],
            "tanf-us-az": [f"{B}/theirs"],
            "wic-us-az": [f"{A}/once"],
            "ccap-us-ca": ["us-ca/manual/x/enc"],
        },
    )
    # Claims not yet open: nothing is claimed, and check says why.
    for citation in (f"{DOC}/ready/x", "us-tx/manual/hhsc/free"):
        answer = queue.check(citation, encoder_version=V2, person="bob")
        assert answer["free"] is True and answer["claims_open"] is False
        with pytest.raises(QueueError, match="direct-claims init"):
            direct(queue, citation, version=V2)
    queue.init_claims(person="alice")
    # An expired direct claim and an expired encoding lease, both unknown.
    direct(queue, "us-tx/manual/hhsc/expired", hold_hours=1)
    lease = claim(queue, package="ccap-us-ca", lease_seconds=60)[0]
    queue.heartbeat({lease["citation"]: lease["lease_id"]}, machine="m1",
                    person="alice", encoding=True)  # fmt: skip
    clock.advance(3600 + model.LEASE_GRACE_SECONDS + 1)
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    queue.set_package_policy("wic-us-az", person="alice", one_attempt=True)
    global_tests.publish_holds(queue, ["us-tx/manual/hhsc/held"], scope="all")
    attempts_tests.publish(
        queue,
        [entry(A, "refused", V1), entry("us-tx/manual/hhsc/tried", "candidate")],
        scope="all",
    )
    claim(queue, package="snap-us-az", count=1)  # leases DOC/leased
    taken = direct(queue, "us-tx/manual/hhsc/claimed")
    assert taken["state"] == "claimed"
    cases = [
        DOC, f"{DOC}/leased", f"{DOC}/ready", f"{DOC}/ready/x", B,
        f"{B}/theirs", A, f"{A}/once", "us-tx/manual/hhsc/held/a",
        "us-tx/manual/hhsc/tried", "us-tx/manual/hhsc/claimed/a",
        "us-tx/manual/hhsc/free", "us-tx/manual/hhsc/expired",
        "us-tx/manual/hhsc/expired/a", "us-ca/manual/x",
        "us-ca/manual/x/enc", "us-ca/manual/x/enc/1", "us-ca/manual/y",
    ]  # fmt: skip
    outcomes = {}
    for citation in cases:
        answer = queue.check(citation, encoder_version=V2, person="bob")
        unversioned = queue.check(citation, person="bob")["free"]
        assert answer["claims_open"] is True
        assert not unversioned or answer["free"], citation
        try:
            claimed = direct(queue, citation, version=V2)
        except QueueError:
            claimed = None
        assert answer["free"] == (claimed is not None), citation
        outcomes[citation] = answer["free"]
        if claimed is not None:
            queue.release_citation(
                citation, claimed["claim_id"], **MAX, category="not-dispatched"
            )
    assert {c for c, free in outcomes.items() if free} == {
        f"{DOC}/ready",
        f"{DOC}/ready/x",
        "us-tx/manual/hhsc/free",
        "us-ca/manual/y",
    }


# -------------------------------------------------------- third review


def test_queue_apply_never_sweeps_and_never_opens_claims(store, clock):
    """Known-bad: ``queue apply --ops`` ran a sweep and so skipped the gh
    login binding of ``queue release --sweep``."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    for name in ("claims_init", "init_claims"):
        result = queue.apply([{"op": name, "person": "alice"}])[0]
        assert result["ok"] is False and "queue direct-claims init" in result["error"]
    assert queue.check(OUTSIDE)["claims_open"] is False
    queue.init_claims(person="alice")
    answer = direct(queue, OUTSIDE, hold_hours=1)
    clock.advance(3600 + model.LEASE_GRACE_SECONDS + 1)
    op = {
        "op": "direct_release", "citation": OUTSIDE,
        "claim_id": answer["claim_id"], "machine": "m1", "person": "alice",
        "category": "owner-sweep-no-run",
    }  # fmt: skip
    for value in (True, "yes", 1):
        result = queue.apply([{**op, "sweep": value}])[0]
        assert result["ok"] is False and "queue release --sweep" in result["error"]
    assert queue.claim_list()["direct_claims"][0]["state"] == "claimed"
    # The login-bound command still sweeps.
    assert sweep(queue, OUTSIDE, answer["claim_id"])["state"] == "released"


def test_the_tree_rule_checks_the_unit_itself_in_another_package():
    """Known-bad: ``_tree_leased`` looked above and below the unit but not
    at the unit itself in another package. A build keeps a unit in one
    package's members and drops a non-live ledger entry outside them, so
    through the public commands this state needs a ledger the build has not
    cleaned; the rule is checked directly."""

    from axiom_encode.encode_queue import service

    unit = f"{DOC}/p1"
    index = {unit: {"tanf-us-az"}}
    below = service._below_index(index)
    assert service._tree_leased(unit, "snap-us-az", index, below) is True
    assert service._tree_leased(unit, "tanf-us-az", index, below) is False
    assert service._tree_leased(DOC, "snap-us-az", index, below) is True
    assert service._tree_leased(f"{unit}/a", "snap-us-az", index, below) is True
    assert service._tree_leased(f"{DOC}/p2", "snap-us-az", index, below) is False
