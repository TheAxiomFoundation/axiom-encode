"""The signing run takes an end date plan as it takes the other migrations (#3138).

Nothing here is dispatched. The workflow's own scripts run with stand-ins for
``gh`` and ``git``; the key is a test key.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

import axiom_encode.retired_source_metadata as plans
import axiom_encode.retired_source_metadata_workflow as signing_run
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
    NEW_AMOUNT,
    NEW_TABLE,
    PINNER,
    PROGRAM_CHANGED,
    READER,
    READER_RULE,
    make_checkout,
    new_table,
    payload,
    program_changed,
    section,
    sign,
)

BASE = "a" * 40
WORKFLOW = Path(__file__).parents[1] / ".github/workflows/targeted-signed-reencode.yml"


def resolve(plan, base=BASE, environment=None):
    return signing_run.resolve_request(
        plan if isinstance(plan, str) else json.dumps(plan),
        base_ref=base,
        environment=environment or {},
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
        {"end_date": section(first_new_day={"quote": FIRST_DAY})},
        {
            "end_date": section(
                first_new_day={
                    "corpus_citation_path": CITATION,
                    "quote": "This amendment takes effect on January 2, 2024.",
                }
            )
        },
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
        resolve(payload(), environment={name: value})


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
    assert changes["end_date"] == section()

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
    assert inventory(checkout)["end_date"]["rules"] == changes["rules"]


def test_the_run_refuses_a_quote_that_the_corpus_does_not_hold(
    tmp_path, monkeypatch, capsys
):
    """The signing command makes the same checks as migrate-rule-end-date."""

    checkout = make_checkout(tmp_path, monkeypatch, body=BODY.replace("185", "195"))
    before = repository_bytes(checkout.repo)
    with pytest.raises((SystemExit, RuntimeError), match="stands 0 times"):
        sign(checkout, capsys)
    assert repository_bytes(checkout.repo) == before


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


def test_the_pull_request_shows_what_a_reader_has_to_confirm(tmp_path):
    request = published(tmp_path, {**CHANGES, "end_date": section()})
    assert request["title"] == "Add an end date to named rules"
    assert request["draft"] is True
    body = request["body"]
    assert "**To confirm before this draft is marked ready:**" in body
    assert "Rules: `pregnant_limit`, `pregnant_effective_limit`" in body
    # The quote gives the day after the last one, or the last one itself.
    words = f"The words that give this day, from `{CITATION}`:\n\n"
    quote = f"    {json.dumps(FIRST_DAY)}\n"
    assert f"Last valid day: 2023-12-31\n\n{words}{quote}" in body
    assert "New amount of `pregnant_limit`: 1.85" in body
    assert f"    {json.dumps(NEW_AMOUNT)}\n" in body
    assert "retired source_verification" not in body


def test_a_changed_program_and_a_strange_quote_stay_on_one_code_line(tmp_path):
    odd = "# heading\n@someone <b>x</b> `y` " + "z" * 400
    changed = {**program_changed(READER_RULE), "quote": odd}
    body = published(tmp_path, {**CHANGES, "end_date": section(new_state=changed)})[
        "body"
    ]
    [line] = [line for line in body.splitlines() if "@someone" in line]
    assert line.startswith('    "# heading\\n@someone')
    assert line.endswith(' ..."')
    assert f"The program changed, from `{CITATION}`:" in body
    # A reader sees which rules stop.
    assert f"after the last valid day: `{READER}` (`is_eligible`)\n" in body


def test_the_pull_request_shows_a_new_table_and_an_empty_list(tmp_path):
    tables = tmp_path / "tables"
    changed = tmp_path / "changed"
    for folder in (tables, changed):
        folder.mkdir()
    end_date = section(new_state=new_table())
    body = published(tables, {**CHANGES, "end_date": end_date})["body"]
    assert f"New table of `pregnant_limit`, from `{CITATION}`:\n" in body
    assert f"    {json.dumps(NEW_TABLE)}\n" in body
    end_date = section(new_state=PROGRAM_CHANGED)
    body = published(changed, {**CHANGES, "end_date": end_date})["body"]
    assert "with no answer after the last valid day: none\n" in body


def test_the_text_of_the_other_migrations_stays(tmp_path):
    request = published(tmp_path, CHANGES)
    assert request["title"] == "Migrate retired source verification metadata"
    assert request["body"].startswith(
        "Migrate retired source_verification metadata through the model-free "
        "protected signing lane. The receipt preserves removed values"
    )
    assert "end date" not in request["body"]
