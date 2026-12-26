"""The signing run takes an end date plan as it takes the other migrations (#3138).

Nothing here is dispatched. The workflow's own scripts run with stand-ins for
``gh`` and ``git``; the key is a test key.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import axiom_encode.retired_source_metadata as plans
import axiom_encode.retired_source_metadata_workflow as signing_run
from axiom_encode import stated_day
from axiom_encode.retired_source_metadata import RetiredSourceMetadataError
from scripts.enforce_attempt_budget import is_retired_source_metadata_plan
from scripts.expand_source_bundle_input import CompactInputError, compact, expand
from tests.test_retired_source_metadata_cli import git, repository_bytes
from tests.test_rule_end_date import (
    AMOUNT,
    BODY,
    CASES,
    CITATION,
    COMPANION,
    FIRST_DAY,
    MODULE,
    NEW_TABLE,
    PINNER,
    PROGRAM_CHANGED,
    READER,
    READER_RULE,
    day,
    make_checkout,
    new_table,
    payload,
    program_changed,
    section,
    sign,
)

BASE = "a" * 40
WORKFLOW = Path(__file__).parents[1] / ".github/workflows/targeted-signed-reencode.yml"


def resolve(plan, base=BASE, inputs=None):
    return signing_run.resolve_request(
        plan if isinstance(plan, str) else json.dumps(plan),
        base_ref=base,
        environment={"CITATION": CITATION, **(inputs or {})},
    )


# --- the request -----------------------------------------------------------------


def test_the_run_takes_an_end_date_plan_for_the_dispatched_base():
    assert signing_run.PLAN_SCHEMA_END_DATE == plans.PLAN_SCHEMA_END_DATE
    assert resolve(payload()) == payload()
    # A model's failed attempts for the same citation don't stop this run.
    assert is_retired_source_metadata_plan(json.dumps(payload()))


def test_a_plan_for_another_base_is_refused():
    with pytest.raises(ValueError, match="must equal dispatched rulespec_ref"):
        resolve(payload(), base="b" * 40)


@pytest.mark.parametrize(
    "schema",
    [
        "axiom-encode/rule-end-date-migration-plan/v2",
        "axiom-encode/rule-end-date-migration-receipt/v1",
        "axiom-encode/rule-end-date-migration-plan/v1 ",
        "",
        None,
    ],
)
def test_another_kind_of_plan_selects_nothing(schema):
    plan = {**payload(), "schema_version": schema}
    assert resolve(plan) is None
    assert not is_retired_source_metadata_plan(json.dumps(plan))


@pytest.mark.parametrize(
    "schema", [plans.PLAN_SCHEMA, plans.PLAN_SCHEMA_V2, plans.PLAN_SCHEMA_V3]
)
def test_no_other_plan_may_carry_an_end_date(schema):
    with pytest.raises(RetiredSourceMetadataError, match="must contain exactly"):
        resolve({**payload(), "schema_version": schema})


@pytest.mark.parametrize(
    "change",
    [
        {"encoder_ref": "main"},
        {"waiver_transition": {}},
        {"modules": [MODULE, PINNER]},
        {"modules": ["../outside.yaml"]},
        {"end_date": None},
        {"end_date": {**section(), "effective_from": "2020-01-01"}},
        {"end_date": section(day={"quote": FIRST_DAY})},
        {"end_date": section(day=day("It takes effect on January 2, 2024."))},
        {"end_date": section(day=day(claim="last-day"))},
        {"end_date": section(new_state={"kind": "amounts", "amounts": []})},
        {
            "end_date": section(
                new_state={"kind": "amounts", "amounts": [{**AMOUNT, "command": "x"}]}
            )
        },
    ],
)
def test_a_plan_with_another_shape_is_refused_before_the_key(change):
    with pytest.raises(RetiredSourceMetadataError):
        resolve({**payload(), **change})


def test_a_repeated_key_is_refused():
    text = json.dumps(payload())
    with pytest.raises(ValueError, match="duplicate JSON key"):
        resolve(text[:-1] + ', "modules": []}')


@pytest.mark.parametrize(
    "name", signing_run.EXCLUSIVE_INPUTS + signing_run.EXCLUSIVE_ARRAY_INPUTS
)
def test_an_end_date_mixes_with_no_other_input(name):
    value = '["x"]' if name in signing_run.EXCLUSIVE_ARRAY_INPUTS else "x"
    with pytest.raises(ValueError, match=name):
        resolve(payload(), inputs={name: value})


def test_the_compact_form_carries_the_same_plan():
    """It is for a plan with so many quotes that GitHub's input limit stops it."""

    raw = json.dumps(payload()).encode()
    assert resolve(expand(compact(raw).encode()).decode()) == payload()
    another = json.dumps({**payload(), "schema_version": "another/v1"}).encode()
    with pytest.raises(CompactInputError):
        compact(another)


# --- what the run signs and packages -----------------------------------------------


def signed_checkout(tmp_path, monkeypatch, capsys, **kwargs):
    checkout = make_checkout(tmp_path, monkeypatch, **kwargs)
    checkout.before = repository_bytes(checkout.repo)
    checkout.report = sign(checkout, capsys)
    checkout.request = checkout.args.plan
    return checkout


def inventory(checkout):
    return signing_run.migration_changes(
        checkout.repo, checkout.base, request=checkout.request
    )


def test_the_package_holds_exactly_what_the_command_wrote(
    tmp_path, monkeypatch, capsys
):
    checkout = signed_checkout(tmp_path, monkeypatch, capsys)
    after = repository_bytes(checkout.repo)
    written = {path for path in after if after[path] != checkout.before.get(path)}
    changes = inventory(checkout)
    assert {item["path"] for item in changes["changes"]} == (
        written | (checkout.before.keys() - after.keys())
    )
    assert {MODULE, PINNER, checkout.report["receipt_path"]} <= written
    assert changes["end_date"] == stated_day.shown(payload())

    # The run commits these paths and no other.
    package = tmp_path / "changes.json"
    package.write_text(json.dumps(changes))
    arguments = {"request": checkout.request, "inventory": package}
    signing_run.stage_inventory(checkout.repo, **arguments)
    git(checkout.repo, "commit", "-m", "end date")
    signing_run.verify_committed_inventory(checkout.repo, **arguments)


def test_the_package_refuses_every_file_that_the_plan_does_not_explain(
    tmp_path, monkeypatch, capsys
):
    checkout = signed_checkout(tmp_path, monkeypatch, capsys)
    signed = repository_bytes(checkout.repo)
    assert inventory(checkout)

    def restore():
        for path in repository_bytes(checkout.repo).keys() - signed.keys():
            (checkout.repo / path).unlink()
        for path, raw in signed.items():
            (checkout.repo / path).write_bytes(raw)

    changed = {
        "a new file": ("us/policies/example/other.yaml", b"rules: []\n"),
        "a test file": (COMPANION, signed[COMPANION] + b"\n"),
        "the end date": (MODULE, signed[MODULE].replace(b"2023-12-31", b"2024-12-31")),
        "the amount": (MODULE, signed[MODULE].replace(b"'1.60'", b"'1.85'")),
    }
    for label, (path, raw) in changed.items():
        assert raw != signed.get(path), label
        (checkout.repo / path).write_bytes(raw)
        with pytest.raises((ValueError, RuntimeError)):
            inventory(checkout)
        restore()
    (checkout.repo / PINNER).unlink()
    with pytest.raises((ValueError, RuntimeError)):
        inventory(checkout)
    restore()
    assert inventory(checkout)

    # A dispatched plan with another day isn't the plan of this receipt.
    other = json.loads(checkout.request.read_text())
    other["end_date"]["new_state"] = PROGRAM_CHANGED
    checkout.request.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="not for the dispatched plan"):
        inventory(checkout)


def test_one_plan_ends_several_rules_of_one_file(tmp_path, monkeypatch, capsys):
    aged = "Older people have a limit of 95 percent of the poverty line."
    changes = {
        "rules": ["pregnant_limit", "pregnant_effective_limit", "aged_limit"],
        "new_state": {
            "kind": "amounts",
            "amounts": [
                dict(AMOUNT),
                {**AMOUNT, "rule": "aged_limit", "amount": "0.95", "quote": aged},
            ],
        },
    }
    checkout = signed_checkout(
        tmp_path,
        monkeypatch,
        capsys,
        body=f"{BODY}\n{aged}",
        files={COMPANION: CASES.split("- name: another")[0]},
        **changes,
    )
    rules = yaml.safe_load((checkout.repo / MODULE).read_text())["rules"]
    assert [rule["versions"][-1]["effective_to"] for rule in rules] == (
        ["2023-12-31"] * 3
    )
    rules = ", ".join(f"`{name}`" for name in changes["rules"])
    assert f"Rules: {rules}\n" in inventory(checkout)["end_date"]


def test_the_run_refuses_a_quote_that_the_corpus_does_not_hold(
    tmp_path, monkeypatch, capsys
):
    """The signing command makes the same checks as migrate-rule-end-date."""

    checkout = make_checkout(tmp_path, monkeypatch, body=BODY.replace("185", "195"))
    before = repository_bytes(checkout.repo)
    with pytest.raises((SystemExit, RuntimeError), match="stands 0 times"):
        sign(checkout, capsys)
    assert repository_bytes(checkout.repo) == before


# --- what a person sees before the approval ------------------------------------------


SHOWN = """## End date for named rules

**Last day of the old amount: 2023-12-31. First day of the new one: 2024-01-01.**

File: `us/policies/example/income-limits.yaml`

Rules: `pregnant_limit`, `pregnant_effective_limit`

The sentence, from `us/statute/26/1`:

    This amendment takes effect on January 1, 2024.

The date in it: **2024-01-01**. The plan claims: **the printed day is the first day of the new rule.**

New amount of `pregnant_limit`: `1.85`, from `us/statute/26/1`:

    The limit for pregnant people is 185 percent of the poverty line.

**Read the sentence before you approve.** The tool reads no words. Before the approval it checked only that the sentence prints this date and that the last day fits the claim. After the approval it also checks that every quote stands in the stored law, and this sentence there as a whole. It never sees whether the words say what the plan claims ("until March 31" can mean two days), whether they are about these rules, or what the law says around them. No plan takes an end back.
"""


def show(tmp_path, plan, citation=CITATION, sha256=None):
    """The step before the approval: the file alone, without the package."""

    raw = plan if isinstance(plan, bytes) else json.dumps(plan).encode()
    source = tmp_path / "source-bundle-input.json"
    source.write_bytes(raw)
    inputs = {
        "CITATION": citation,
        "ATOMIC_SOURCE_JSON_FILE": str(source),
        "ATOMIC_SOURCE_JSON_SHA256": sha256 or hashlib.sha256(raw).hexdigest(),
    }
    return subprocess.run(
        [sys.executable, "-I", stated_day.__file__],
        capture_output=True,
        text=True,
        env=inputs,
    )


def test_the_page_of_the_run_shows_the_sentence_and_the_claim(tmp_path):
    done = show(tmp_path, payload())
    assert (done.returncode, done.stderr) == (0, "")
    assert done.stdout == SHOWN + "\n"
    # The pull request begins with the same text.
    assert stated_day.shown(payload()) == SHOWN


def test_the_page_says_which_of_two_dates_the_plan_chose():
    quote = "In force from April 1, 2026 until March 31, 2027."
    choice = day(quote, "last-day", printed_day="2027-03-31")
    text = stated_day.shown(payload(day=choice, last_day="2027-03-31"))
    assert (
        "Last day of the old amount: 2027-03-31. First day of the new one: 2027-04-01."
        in text
    )
    assert f"    {quote}\n" in text
    assert (
        "The date in it: **2027-03-31**. The plan claims: **the printed day is the last day.**"
        in text
    )
    assert "prints 2 dates: 2026-04-01, 2027-03-31. The plan chose this one." in text


def test_the_page_shows_every_quote_whole_and_plain():
    odd = "# heading\n@someone <b>x</b> `y` \u202e " + "many words " * 160 + "end."
    changed = {**program_changed(READER_RULE), "quote": odd}
    text = stated_day.shown(payload(new_state=changed))
    lines = [line for line in text.splitlines() if "@someone" in line or "many" in line]
    assert all(line.startswith("    ") for line in lines)
    whole = " ".join(line.strip() for line in lines)
    assert whole == " ".join(odd.replace("\u202e", "\\u202e").split())
    assert f"The program changed, from `{CITATION}`:" in text
    # A reader sees which rules stop.
    assert f"no answer after 2023-12-31: `{READER}` (`is_eligible`)\n" in text
    none = stated_day.shown(payload(new_state=PROGRAM_CHANGED))
    assert "no answer after 2023-12-31: none\n" in none
    table = stated_day.shown(payload(new_state=new_table()))
    assert (
        f"New table of `pregnant_limit`, from `{CITATION}`:\n\n    {NEW_TABLE}" in table
    )


@pytest.mark.parametrize(
    "plan", [b"", b"[]", b"{", b"3", {"schema_version": plans.PLAN_SCHEMA_V3}]
)
def test_any_other_input_shows_nothing(tmp_path, plan):
    done = show(tmp_path, plan)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def test_a_plan_that_does_not_fit_uses_no_approval(tmp_path):
    repeated = json.dumps(payload())[:-1] + ', "modules": []}'
    for plan, reason in (
        (payload(day=day(claim="last-day")), "last_day can't be 2023-12-31"),
        (payload(day=day("Effective January 2024")), "prints no date"),
        (payload(rules=["`x` <b>"]), "a name that can't be shown"),
        (payload(new_state={"kind": "other"}), "can't be approved"),
        (repeated.encode(), "repeats a key"),
    ):
        done = show(tmp_path, plan)
        assert (done.returncode, done.stdout) == (1, "")
        assert reason in done.stderr
    # The name of the run shows the citation, so it has to be the plan's.
    assert "the citation input" in show(tmp_path, payload(), citation="us/a").stderr
    assert "changed after it was read" in show(tmp_path, payload(), sha256="0").stderr


def test_the_request_check_compares_what_was_shown():
    with pytest.raises(ValueError, match="the citation input"):
        resolve(payload(), inputs={"CITATION": "us/statute/26/2"})
    readers = [(READER, f"a_rule_with_a_long_name_{number}") for number in range(1200)]
    with pytest.raises(ValueError, match="too long to be shown"):
        resolve(payload(new_state=program_changed(*readers)))


# --- the workflow --------------------------------------------------------------------


def step(name):
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["encode"]["steps"]
    return next(item for item in steps if item.get("name") == name)


def test_the_workflow_has_one_way_for_both_kinds():
    """No input, secret, permission or switch was added for an end date."""

    workflow = yaml.safe_load(WORKFLOW.read_text())
    inputs = workflow.get("on", workflow.get(True))["workflow_dispatch"]["inputs"]
    assert len(inputs) == 25
    assert not [name for name in inputs if "end_date" in name]
    assert workflow["jobs"]["encode"]["environment"] == "production-signing"
    command = step("Migrate retired source metadata")["run"]
    assert command.count("axiom-encode migrate-retired-source-metadata") == 1
    named = re.findall(r"^.*end.date.*$", WORKFLOW.read_text(), re.IGNORECASE | re.M)
    assert not [line for line in named if "secrets." in line or "vars." in line]


def test_the_page_is_written_before_the_approval_and_without_a_secret():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    before = jobs["attempt_budget"]
    assert "environment" not in before
    assert jobs["encode"]["needs"] == "attempt_budget"
    [shows] = [item for item in before["steps"] if "stated_day.py" in str(item)]
    assert shows["run"].endswith('>> "$GITHUB_STEP_SUMMARY"\n')
    assert "if" not in shows
    assert shows["env"] == {
        "CITATION": "${{ inputs.citation }}",
        "ATOMIC_SOURCE_JSON_FILE": "${{ steps.source_bundle_input.outputs.path }}",
        "ATOMIC_SOURCE_JSON_SHA256": "${{ steps.source_bundle_input.outputs.sha256 }}",
    }
    checks = step("Resolve retired source metadata migration request")
    assert checks["env"]["CITATION"] == "${{ inputs.citation }}"


def published(tmp_path, changes):
    """The pull request that the publish step would open, sent to a stand-in."""

    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("the publish step needs jq")
    programs = tmp_path / "programs"
    artifact = tmp_path / "targeted-reencode"
    for folder in (programs, artifact):
        folder.mkdir()
    (programs / "jq").symlink_to(jq)
    created = json.dumps({"number": 1, "base": {"ref": "main", "sha": BASE}})
    (programs / "gh").write_text(f"#!/bin/sh\necho '{created}'\n")
    (programs / "git").write_text("#!/bin/sh\nexit 0\n")
    for name in ("gh", "git"):
        (programs / name).chmod(0o755)
    (artifact / "retired-source-metadata-changes.json").write_text(json.dumps(changes))
    subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-c"]
        + [
            step(
                "Push retired source metadata migration branch and open draft "
                "pull request"
            )["run"]
        ],
        check=True,
        capture_output=True,
        env={
            "PATH": f"{programs}:/usr/bin:/bin",
            "RUNNER_TEMP": str(tmp_path),
            "PRIOR_STATUS": "success",
            "GH_TOKEN": "a-stand-in",
            "COUNTRY": "us",
            "RULESPEC_REF": BASE,
            "PR_BASE_BRANCH": "main",
            "RULESPEC_CHECKOUT": "rulespec-us",
            "PREPARED_BRANCH": "a-branch",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "TheAxiomFoundation/axiom-encode",
            "GITHUB_RUN_ID": "1",
        },
    )
    return json.loads(
        (tmp_path / "retired-source-metadata-pr-request.json").read_text()
    )


CHANGES = {
    "modules": [MODULE],
    "receipt_path": ".axiom/retired-source-metadata-migrations/x.json",
    "receipt_sha256": "c" * 64,
}


def test_the_pull_request_begins_with_the_text_of_the_page(tmp_path):
    request = published(tmp_path, {**CHANGES, "end_date": SHOWN})
    assert request["title"] == "Add an end date to named rules"
    assert request["draft"] is True
    assert request["body"].startswith(SHOWN + "\nBase commit: ")
    assert "retired source_verification" not in request["body"]


def test_the_text_of_the_other_migrations_stays(tmp_path):
    request = published(tmp_path, CHANGES)
    assert request["title"] == "Migrate retired source verification metadata"
    assert request["body"].startswith(
        "Migrate retired source_verification metadata through the model-free "
        "protected signing lane. The receipt preserves removed values"
    )
    assert "end date" not in request["body"]
