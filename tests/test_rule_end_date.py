"""An end date for named rules of a signed file, and nothing else (#3138).

The modules, sources and amounts here are made up.
"""

import copy
import hashlib
import json
import os
from datetime import date
from types import SimpleNamespace

import pytest
import yaml

import axiom_encode.cli as cli
import axiom_encode.retired_source_metadata_workflow as signing_run
from axiom_encode import rule_end_date, validation_waiver_migration
from axiom_encode.dated_rule_join import SERIES_FORMAT, SERIES_PATH
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_END_DATE,
    RECEIPT_DIR,
    RetiredSourceMetadataError,
    build_migration,
    canonical_json_bytes,
    load_plan_bytes,
    receipt_identity_sha256,
    verify_migration_replay,
)
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.environment_assertions import Names
from tests.test_cli import TestGuardGenerated as _GuardFixtures
from tests.test_cli import _bind_test_corpus_release
from tests.test_retired_source_metadata_cli import (
    BROKER,
    ENCODER,
    PRIVATE,
    PROVENANCE,
    git,
    repository_bytes,
)
from tests.test_retired_source_metadata_legacy_owner import (
    changed,
    guard,
    owner_path,
    write_owner,
)
from tests.test_retired_source_metadata_waiver_transition import (
    ENGINE_PIN,
    ENGINE_PIN_FILE,
    LEDGER,
    engine_at,
    ledger_text,
    measured,
    record,
)

MODULE = "us/policies/example/income-limits.yaml"
COMPANION = "us/policies/example/income-limits.test.yaml"
# Holds a hash pin of the module and reads none of its rules.
PINNER = "us/policies/example/overview.yaml"
READER = "us/policies/example/eligibility.yaml"
CITATION = "us/statute/26/1"
OLD_TABLE = "The limit for pregnant people is 160 percent of the poverty line."
FIRST_DAY = "This amendment takes effect on January 1, 2024."
NEW_AMOUNT = "The limit for pregnant people is 185 percent of the poverty line."
BODY = "\n".join((OLD_TABLE, "Older people keep 90 percent.", FIRST_DAY, NEW_AMOUNT))

RULES = """rules:
  - name: pregnant_limit
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2023-12-01'
        formula: '1.60'
  - name: pregnant_effective_limit
    kind: derived
    entity: Person
    dtype: Rate
    period: Month
    versions:
      - effective_from: '2023-12-01'
        formula: pregnant_limit + 0.05
  - name: aged_limit
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2021-01-01'
        effective_to: '2022-12-31'
        formula: '0.80'
      - effective_from: '2023-01-01'
        formula: '0.90'
"""
HEAD = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {CITATION}
"""
TEXT = HEAD + RULES
END = "        effective_to: '2023-12-31'\n"
ENDED = TEXT.replace("        formula: '1.60'\n", END + "        formula: '1.60'\n")
ENDED = ENDED.replace(
    "        formula: pregnant_limit + 0.05\n",
    END + "        formula: pregnant_limit + 0.05\n",
)
CASES = """- name: december
  period: 2023-12
  input: {}
  output:
    us:policies/example/income-limits#pregnant_limit: 1.6
- name: another rule later
  period: 2024-06
  input: {}
  output:
    us:policies/example/income-limits#aged_limit: 0.9
"""
READER_TEXT = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {CITATION}
imports:
  - us:policies/example/income-limits#pregnant_effective_limit
rules:
  - name: is_eligible
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2023-12-01'
        formula: income_share <= pregnant_effective_limit
"""
AMOUNT = {
    "rule": "pregnant_limit",
    "amount": "1.85",
    "corpus_citation_path": CITATION,
    "quote": NEW_AMOUNT,
}
PROGRAM_CHANGED = {
    "kind": "program-changed",
    "statement": "The State replaced this group on that day.",
}


def section(**changes):
    return {
        "rules": ["pregnant_limit", "pregnant_effective_limit"],
        "last_day": "2023-12-31",
        "first_new_day": {"corpus_citation_path": CITATION, "quote": FIRST_DAY},
        "new_state": {"kind": "amounts", "amounts": [dict(AMOUNT)]},
        **changes,
    }


def payload(base="a" * 40, **changes):
    return {
        "schema_version": PLAN_SCHEMA_END_DATE,
        "base_commit": base,
        "modules": [MODULE],
        "end_date": section(**changes),
    }


def build(text=TEXT, files=None, **changes):
    """The planned migration over virtual base files."""

    base_files = {MODULE: text.encode(), COMPANION: CASES.encode()}
    base_files.update({path: raw.encode() for path, raw in (files or {}).items()})
    plan = load_plan_bytes(json.dumps(payload(**changes)).encode())
    return build_migration(plan, base_tree="b" * 40, base_files=base_files), base_files


def refusal(*args, **kwargs):
    with pytest.raises(RetiredSourceMetadataError) as error:
        build(*args, **kwargs)
    return str(error.value)


# --- the edit --------------------------------------------------------------------


def test_the_edit_adds_the_end_of_the_named_rules_and_nothing_else():
    migration, _ = build()
    [item] = migration.files
    assert item.after.decode() == ENDED
    [primary] = migration.receipt["primaries"]
    assert [
        (entry["rule"], entry["version_index"], entry["effective_to"])
        for entry in primary["ended_rules"]
    ] == [
        ("pregnant_limit", 0, "2023-12-31"),
        ("pregnant_effective_limit", 0, "2023-12-31"),
    ]
    # The receipt says what changed: the plan is part of it.
    assert migration.receipt["plan"]["end_date"]["new_state"]["amounts"] == [AMOUNT]
    assert primary["cited_sources"] == [CITATION]


@pytest.mark.parametrize("quote", ["'", '"', ""])
def test_the_end_is_written_as_the_start_is(quote):
    start = f"      - effective_from: {quote}2023-12-01{quote}\n"
    text = TEXT.replace("      - effective_from: '2023-12-01'\n", start)
    migration, _ = build(text)
    written = f"        effective_to: {quote or chr(39)}2023-12-31{quote or chr(39)}\n"
    after = migration.files[0].after.decode()
    assert after.count(start + written) == 2
    assert after.replace(written, "") == text


def test_a_rule_with_an_ended_earlier_version_gets_its_end():
    changes = {
        "rules": ["aged_limit"],
        "new_state": {
            "kind": "amounts",
            "amounts": [{**AMOUNT, "rule": "aged_limit"}],
        },
    }
    without_later_case = CASES.split("- name: another")[0]
    migration, _ = build(files={COMPANION: without_later_case}, **changes)
    after = yaml.safe_load(migration.files[0].after)["rules"][2]["versions"]
    assert [version.get("effective_to") for version in after] == [
        "2022-12-31",
        "2023-12-31",
    ]


def test_the_answers_are_compared_day_by_day():
    def rule(*spans):
        return {
            "name": "limit",
            "versions": [
                {"effective_from": first, **({"effective_to": last} if last else {})}
                for first, last in spans
            ],
        }

    last = date(2023, 12, 31)
    before = rule(("2020-01-01", "2022-12-31"), ("2023-01-01", None))
    after = rule(("2020-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"))
    rule_end_date.require_same_answers(before, after, last)
    for wrong in (
        before,
        rule(("2020-01-01", None), ("2023-01-01", "2023-12-31")),
        rule(("2020-01-01", "2022-12-31"), ("2023-01-01", "2023-11-30")),
        rule(("2020-01-01", "2022-12-31"), ("2023-02-01", "2023-12-31")),
    ):
        with pytest.raises(RetiredSourceMetadataError, match="another answer"):
            rule_end_date.require_same_answers(before, wrong, last)


# --- each refusal that the issue lists ---------------------------------------------


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        (
            "This amendment takes effect on January 2, 2024.",
            "does not state 2024-01-01",
        ),
        ("This amendment takes effect in 2024.", "does not state 2024-01-01"),
        (
            "Approved October 3, 2023. This takes effect on January 1, 2024.",
            "also states 2023-10-03",
        ),
        ("in effect 1/1/2024 to 6/30/2024", "also states 2024-06-30"),
        ("January 1, 2024", "holds nothing but the date"),
        ("", "quote must be a text"),
    ],
)
def test_the_quote_states_the_day_after_the_last_one(quote, reason):
    first = {"corpus_citation_path": CITATION, "quote": quote}
    assert reason in refusal(first_new_day=first)


@pytest.mark.parametrize(
    "quote",
    [
        "Effective 1/1/2024",
        "effective 2024-01-01",
        "takes effect on the 1st day of January, 2024",
        "effective Jan. 1, 2024",
        "Effective Date: January 2024",
    ],
)
def test_other_printed_forms_of_the_day_count(quote):
    first = {"corpus_citation_path": CITATION, "quote": quote}
    assert build(first_new_day=first)[0].files


def test_a_numeric_date_counts_only_where_the_month_comes_first():
    day = date(2024, 1, 4)
    assert (
        rule_end_date.quote_states_day("from 1/4/2024", day, jurisdiction="us-ny")
        is None
    )
    assert rule_end_date.quote_states_day("from 1/4/2024", day, jurisdiction="uk")


@pytest.mark.parametrize(
    ("body", "found"),
    [(BODY.replace("takes effect", "applies"), 0), (BODY + "\n" + FIRST_DAY, 2)],
)
def test_the_quote_stands_once_in_the_stored_text(body, found):
    migration, _ = build()
    assert (
        rule_end_date.require_quotes_in_corpus(
            migration, {CITATION: BODY.replace("takes effect", "takes\n  effect")}.get
        )
        is None
    )
    for text in ({CITATION: body}, {}):
        with pytest.raises(RetiredSourceMetadataError, match="exactly once") as error:
            rule_end_date.require_quotes_in_corpus(migration, text.get)
        assert f"stands {found if text else 0} times" in str(error.value)


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ({}, "must give the new amounts"),
        ({"kind": "amounts", "amounts": []}, "must name the new amount"),
        (
            {"kind": "program-changed", "statement": "changed"},
            "how the program changed",
        ),
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "rule": "aged_limit"}]},
            "names a rule that this plan does not end",
        ),
        (
            {
                "kind": "amounts",
                "amounts": [{**AMOUNT, "rule": "pregnant_effective_limit"}],
            },
            "gives no new amount for pregnant_limit",
        ),
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "amount": "1.90"}]},
            "does not state the amount 1.90",
        ),
        (
            {
                "kind": "amounts",
                "amounts": [{**AMOUNT, "amount": "1.6", "quote": OLD_TABLE}],
            },
            "is its present amount 1.60",
        ),
    ],
)
def test_the_receipt_says_what_changed(state, reason):
    assert reason in refusal(new_state=state)


def test_a_table_has_no_single_new_amount():
    text = TEXT.replace(
        "        formula: '1.60'\n", "        values:\n          1: 1.60\n"
    ).replace(
        "    dtype: Rate\n    versions:\n      - effective_from: '2023-12-01'\n        values",
        "    dtype: Rate\n    indexed_by: size\n    versions:\n"
        "      - effective_from: '2023-12-01'\n        values",
    )
    assert "table of amounts" in refusal(text)
    assert build(text, new_state=PROGRAM_CHANGED)[0].files


def test_a_reader_in_the_same_file_ends_on_the_same_day():
    text = refusal(rules=["pregnant_limit"])
    assert "must end with it: pregnant_effective_limit" in text


def test_a_reader_of_a_reader_is_named_too():
    third = TEXT + (
        "  - name: pregnant_income_limit\n    kind: derived\n    entity: Person\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2023-12-01'\n"
        "        formula: pregnant_effective_limit * poverty_line\n"
    )
    assert "must end with it: pregnant_effective_limit, pregnant_income_limit" in (
        refusal(third, rules=["pregnant_limit"])
    )


def test_a_reader_in_another_file_needs_the_new_rule_in_the_same_change():
    text = refusal(files={READER: READER_TEXT})
    assert f"{READER} (is_eligible)" in text
    assert "the new rule must land in the same change" in text

    # When the program itself changed, no answer is lost. The file is listed.
    migration, _ = build(files={READER: READER_TEXT}, new_state=PROGRAM_CHANGED)
    assert migration.receipt["primaries"][0]["files_that_name_the_module"] == [
        {"path": READER, "readers_after_last_day": ["is_eligible"]}
    ]


def test_a_reader_through_another_file_is_found():
    second = "us/policies/example/benefit.yaml"
    text = (
        READER_TEXT.replace("income-limits#pregnant_effective_limit", "eligibility")
        .replace("is_eligible", "benefit")
        .replace("income_share <= pregnant_effective_limit", "is_eligible")
    )
    migration, _ = build(
        files={READER: READER_TEXT, second: text}, new_state=PROGRAM_CHANGED
    )
    listed = migration.receipt["primaries"][0]["files_that_name_the_module"]
    assert {"path": second, "readers_after_last_day": ["benefit"]} in listed


def test_a_file_that_only_names_the_module_is_listed_and_no_reason_to_refuse():
    text = READER_TEXT.replace(
        "income_share <= pregnant_effective_limit", "income_share <= 1"
    )
    migration, _ = build(files={READER: text})
    assert migration.receipt["primaries"][0]["files_that_name_the_module"] == [
        {"path": READER, "readers_after_last_day": []}
    ]


def test_no_earlier_version_comes_back_into_force():
    changes = {
        "rules": ["aged_limit"],
        "new_state": {
            "kind": "amounts",
            "amounts": [{**AMOUNT, "rule": "aged_limit"}],
        },
    }
    text = TEXT.replace("        effective_to: '2022-12-31'\n", "")
    assert "would be in force again after that day" in refusal(text, **changes)


@pytest.mark.parametrize(
    "period", ["2024-01", "{start: 2024-02-01, end: 2024-02-29}", "?"]
)
@pytest.mark.parametrize("name", ["pregnant_limit", "pregnant_effective_limit"])
def test_no_case_asks_an_ended_rule_for_a_later_day(period, name):
    later = CASES + (
        f"- name: too late\n  period: {period if period != '?' else 'soon'}\n"
        f"  output:\n    us:policies/example/income-limits#{name}: 1.6\n"
    )
    assert f"{COMPANION} case too late asks an ended rule" in refusal(
        files={COMPANION: later}
    )


def test_no_case_of_a_reader_asks_for_a_later_day():
    cases = (
        "- name: too late\n  period: 2024-03\n  output:\n"
        "    us:policies/example/eligibility#is_eligible: holds\n"
    )
    files = {READER: READER_TEXT, READER.replace(".yaml", ".test.yaml"): cases}
    assert "eligibility.test.yaml case too late" in refusal(
        files=files, new_state=PROGRAM_CHANGED
    )


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        (
            "        formula: '1.60'\n",
            "        effective_to: '2025-12-31'\n        formula: '1.60'\n",
            "already ends on 2025-12-31",
        ),
        ("'2023-12-01'\n        formula: '1.60'", "'2024-05-01'\n        formula: '1.60'", "after the last day"),
        ("name: pregnant_limit", "name: another_limit", "0 rules with the name"),
        ("name: aged_limit", "name: pregnant_limit", "2 rules with the name"),
        (
            "      - effective_from: '2023-12-01'\n        formula: '1.60'\n",
            "      - {effective_from: '2023-12-01', formula: '1.60'}\n",
            "plain block versions",
        ),
        (
            "      - effective_from: '2023-12-01'\n        formula: '1.60'\n",
            "      - from: '2023-12-01'\n        formula: '1.60'\n",
            "without plain effective_from",
        ),
        ("formula: '1.60'", "formula: &a '1.60'", "anchor or alias"),
        ("    kind: parameter\n", "    kind: relation\n", "no parameter and no derived"),
        ("format: rulespec/v1", "format: rulespec/v0", "no rulespec/v1 module"),
    ],
)  # fmt: skip
def test_a_shape_that_the_edit_cannot_prove_is_refused(before, after, reason):
    assert before in TEXT
    assert reason in refusal(TEXT.replace(before, after, 1))


@pytest.mark.parametrize(
    "change",
    [
        {"modules": [MODULE, PINNER]},
        {"modules": []},
        {"waiver_transition": {}},
        {"note": "also change the amount"},
        {"end_date": {**section(), "effective_from": "2020-01-01"}},
        {"end_date": section(last_day="2023-13-31")},
        {"end_date": section(last_day="9999-12-31")},
        {"end_date": section(rules=[])},
        {"end_date": section(rules=["pregnant_limit", "pregnant_limit"])},
        {"end_date": section(rules=["../x"])},
        {"schema_version": PLAN_SCHEMA},
    ],
)
def test_a_plan_has_one_exact_shape(change):
    with pytest.raises(RetiredSourceMetadataError):
        load_plan_bytes(json.dumps({**payload(), **change}).encode())


# --- the command and the guard --------------------------------------------------------


def make_checkout(
    tmp_path,
    monkeypatch,
    *,
    owner="legacy",
    waived=None,
    files=None,
    body=BODY,
    **changes,
):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "End date test")
    git(repo, "config", "user.email", "end-date@example.com")
    corpus = tmp_path / "axiom-corpus"
    release = _bind_test_corpus_release(repo, corpus, body=body)
    (repo / MODULE).parent.mkdir(parents=True)
    (repo / MODULE).write_text(TEXT)
    (repo / COMPANION).write_text(CASES)
    (repo / PINNER).write_text(f"""{HEAD}rules:
  - name: overview
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:policies/example/income-limits#pregnant_limit
              hash: sha256:{hashlib.sha256(TEXT.encode()).hexdigest()}
""")
    for path, text in (files or {}).items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    write_owner(repo, MODULE, [MODULE, COMPANION], owner, _GuardFixtures())
    ledger = (repo / LEDGER).read_bytes()
    if waived:
        ledger = ledger_text(
            {path: record("active", mark) for path, mark in waived.items()}
        ).encode()
        (repo / LEDGER).write_bytes(ledger)
        toolchain = repo / ".axiom/toolchain.toml"
        toolchain.write_bytes(
            validation_waiver_migration.toolchain_postimage(
                toolchain.read_bytes(), ledger
            )
        )
        (repo / ENGINE_PIN_FILE).write_text(
            f'[workflow_toolchain]\naxiom_rules_engine_ref = "{ENGINE_PIN}"\n'
        )
        monkeypatch.setattr(
            cli, "_git_checkout_execution_identity", engine_at(ENGINE_PIN)
        )
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(payload(base, **changes)))
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    monkeypatch.setattr(
        cli,
        "verify_rulespec_validation_waiver_set",
        lambda *_: hashlib.sha256(ledger).hexdigest(),
    )
    monkeypatch.setattr(
        cli, "_applied_encoding_manifest_verifier", lambda: PRIVATE.public_key()
    )
    monkeypatch.setattr(
        cli, "_current_guard_encoder_execution_identity", lambda: ENCODER
    )
    monkeypatch.setattr(
        cli, "_read_only_guard_encoder_execution_identity", lambda *_: ENCODER
    )
    monkeypatch.setattr(
        cli, "_require_clean_axiom_encode_git_provenance", lambda: PROVENANCE
    )
    signer = SimpleNamespace(asked=0)

    def require_signer():
        signer.asked += 1
        return BROKER

    monkeypatch.setattr(
        cli, "_require_applied_encoding_manifest_signer", require_signer
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()
    return SimpleNamespace(
        repo=repo,
        base=base,
        signer=signer,
        args=SimpleNamespace(
            policy_repo_path=repo, corpus_path=corpus, plan=plan, dry_run=False
        ),
    )


def prepare(checkout, capsys):
    cli.cmd_migrate_rule_end_date(checkout.args)
    return json.loads(capsys.readouterr().out)


def sign(checkout, capsys):
    """What the signing run would do with the plan, with a test key."""
    cli.cmd_migrate_retired_source_metadata(checkout.args)
    return json.loads(capsys.readouterr().out)


def command_refuses(checkout, match):
    before = repository_bytes(checkout.repo)
    with pytest.raises((SystemExit, RuntimeError), match=match):
        cli.cmd_migrate_rule_end_date(checkout.args)
    assert repository_bytes(checkout.repo) == before
    assert checkout.signer.asked == 0


def test_the_command_writes_the_file_the_receipt_and_the_pins_and_signs_nothing(
    tmp_path, monkeypatch, capsys
):
    checkout = make_checkout(tmp_path, monkeypatch)
    before = repository_bytes(checkout.repo)
    report = prepare(checkout, capsys)
    after = repository_bytes(checkout.repo)

    assert after[MODULE].decode() == ENDED
    new_hash = hashlib.sha256(ENDED.encode()).hexdigest()
    old_hash = hashlib.sha256(TEXT.encode()).hexdigest()
    assert after[PINNER].decode() == before[PINNER].decode().replace(old_hash, new_hash)
    assert {path for path in after if after[path] != before.get(path)} == {
        MODULE,
        PINNER,
        report["receipt_path"],
    }
    assert before.keys() <= after.keys()
    assert checkout.signer.asked == 0
    assert report["signed"] is False
    assert "must confirm" in report["to_confirm"]
    receipt = json.loads(after[report["receipt_path"]])
    [bound] = receipt["corpus_binding"]["primaries"]
    assert bound["corpus_citation_path"] == CITATION
    # Without a signature the guard admits nothing.
    assert guard(checkout, changed(report))


@pytest.mark.parametrize("owner", ["legacy", "absent"])
def test_the_guard_admits_the_signed_edit_as_one_whole_change(
    tmp_path, monkeypatch, capsys, owner
):
    checkout = make_checkout(tmp_path, monkeypatch, owner=owner)
    report = sign(checkout, capsys)
    assert (checkout.repo / MODULE).read_text() == ENDED
    paths = changed(report)
    assert (
        cli._retired_source_metadata_change_set_issues(
            checkout.repo, paths, base_ref=checkout.base
        )
        == []
    )
    # It must land alone, whole, and on its own base.
    (checkout.repo / READER).write_text("format: rulespec/v1\nrules: []\n")
    assert cli._retired_source_metadata_change_set_issues(
        checkout.repo, [*paths, READER], base_ref=checkout.base
    )
    (checkout.repo / READER).unlink()
    assert cli._retired_source_metadata_change_set_issues(
        checkout.repo,
        [path for path in paths if path != PINNER],
        base_ref=checkout.base,
    )


def _resign(checkout, path):
    """Bind the file's present bytes in a manifest with a valid signature."""

    target = checkout.repo / owner_path(path)
    manifest = json.loads(target.read_text())
    for entry in manifest["applied_files"]:
        entry["sha256"] = hashlib.sha256(
            (checkout.repo / entry["path"]).read_bytes()
        ).hexdigest()
    del manifest["signature"]
    cli._sign_applied_encoding_manifest(manifest, BROKER)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _rewrite_receipt(checkout, report, path, raw):
    """Name other bytes in a receipt with a right identity, and bind it."""

    old = checkout.repo / report["receipt_path"]
    receipt = json.loads(old.read_bytes())
    for item in receipt["files"]:
        if item["path"] == path:
            item["after_sha256"] = hashlib.sha256(raw).hexdigest()
    receipt["identity_sha256"] = receipt_identity_sha256(receipt)
    data = canonical_json_bytes(receipt) + b"\n"
    old.unlink()
    relative = RECEIPT_DIR / f"{receipt['identity_sha256']}.json"
    (checkout.repo / relative).write_bytes(data)
    for item in receipt["files"]:
        target = checkout.repo / owner_path(item["path"])
        manifest = json.loads(target.read_text())
        manifest["retired_source_metadata"] = {
            "receipt_path": relative.as_posix(),
            "receipt_sha256": hashlib.sha256(data).hexdigest(),
        }
        target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _resign(checkout, item["path"])
    paths = [item for item in changed(report) if item != report["receipt_path"]]
    return sorted([*paths, relative.as_posix()])


# (the file, what it holds after the edit, what a signed change puts there)
OTHER_CHANGES = {
    "the amount": (MODULE, "'1.60'", "'1.85'"),
    "the formula": (MODULE, "limit + 0.05", "limit + 0.10"),
    "the start day": (MODULE, "'2023-12-01'", "'2022-12-01'"),
    "the source": (MODULE, f": {CITATION}", ": us/statute/26/2"),
    "an earlier version": (MODULE, "'0.80'", "'0.85'"),
    "an earlier end": (MODULE, "'2022-12-31'", "'2022-11-30'"),
    "another last day": (MODULE, "'2023-12-31'", "'2024-12-31'"),
    "the end of one rule only": (MODULE, END, ""),
    "another file": (PINNER, "name: overview", "name: summary"),
    "the companion": (COMPANION, ": 1.6", ": 1.7"),
}


@pytest.mark.parametrize("with_receipt", [False, True])
def test_the_guard_refuses_every_other_difference_even_when_it_is_signed(
    tmp_path, monkeypatch, capsys, with_receipt
):
    """Each change alone: the file's manifest, and also the receipt, bind it."""

    checkout = make_checkout(tmp_path, monkeypatch)
    report = sign(checkout, capsys)
    signed = repository_bytes(checkout.repo)

    def admitted(paths):
        cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
        return (
            cli._retired_source_metadata_change_set_issues(
                checkout.repo, paths, base_ref=checkout.base
            )
            == []
        )

    # The control: the untouched change, written and signed again, is admitted.
    if with_receipt:
        same = _rewrite_receipt(checkout, report, MODULE, signed[MODULE])
        assert same == changed(report)
    _resign(checkout, MODULE)
    assert admitted(changed(report))

    wrongly_admitted = []
    for label, (path, before, after) in OTHER_CHANGES.items():
        text = signed[path].decode()
        assert before in text, label
        (checkout.repo / path).write_text(text.replace(before, after, 1))
        paths = sorted({*changed(report), path})
        if with_receipt:
            raw = (checkout.repo / path).read_bytes()
            paths = _rewrite_receipt(checkout, report, path, raw)
        _resign(checkout, MODULE if path == COMPANION else path)
        if admitted(paths) or guard(checkout, paths) == []:
            wrongly_admitted.append(label)
        for extra in repository_bytes(checkout.repo).keys() - signed.keys():
            (checkout.repo / extra).unlink()
        for name, raw in signed.items():
            (checkout.repo / name).write_bytes(raw)
    assert wrongly_admitted == []


def test_a_replay_refuses_a_plan_that_no_longer_fits_the_receipt():
    migration, base_files = build()
    assert (
        verify_migration_replay(migration.receipt_bytes, base_files=base_files).files
        == migration.files
    )
    for change in ("last_day", "rules"):
        receipt = copy.deepcopy(dict(migration.receipt))
        plan = receipt["plan"]["end_date"]
        plan[change] = {"last_day": "2023-11-30", "rules": ["pregnant_limit"]}[change]
        receipt["identity_sha256"] = receipt_identity_sha256(receipt)
        with pytest.raises(RetiredSourceMetadataError):
            verify_migration_replay(
                canonical_json_bytes(receipt) + b"\n", base_files=base_files
            )


def test_the_command_refuses_a_quote_that_the_corpus_does_not_hold(
    tmp_path, monkeypatch
):
    checkout = make_checkout(tmp_path, monkeypatch, body=BODY.replace("185", "195"))
    command_refuses(checkout, "stands 0 times in the stored text")


def test_the_command_refuses_a_source_that_the_release_does_not_hold(
    tmp_path, monkeypatch
):
    first = {"corpus_citation_path": "us/statute/26/99", "quote": FIRST_DAY}
    checkout = make_checkout(tmp_path, monkeypatch, first_new_day=first)
    command_refuses(checkout, "us/statute/26/99")


def test_the_command_refuses_another_validator_finding(tmp_path, monkeypatch):
    checkout = make_checkout(tmp_path, monkeypatch)
    real = cli.static_ci_findings

    def one_more(module, **kwargs):
        ended = "effective_to: '2023-12-31'" in module.read_text()
        return [*real(module, **kwargs), *([{"message": "new"}] if ended else [])]

    monkeypatch.setattr(cli, "static_ci_findings", one_more)
    command_refuses(checkout, "changes the module's validator findings: 1 gained")


FAILS = "sha256:" + "1" * 64
FAILS_OTHERWISE = "sha256:" + "2" * 64


def test_a_waived_file_must_fail_as_before(tmp_path, monkeypatch, capsys):
    checkout = make_checkout(tmp_path, monkeypatch, waived={MODULE: FAILS})
    command_refuses(checkout, "needs --axiom-rules-engine-path")

    checkout.args.axiom_rules_path = tmp_path / "engine"
    for observed in (FAILS_OTHERWISE, None):
        monkeypatch.setattr(
            cli,
            "_fingerprint_validation_waiver_modules",
            measured({MODULE: observed, PINNER: None}),
        )
        command_refuses(checkout, "active record|must be retired")

    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({MODULE: FAILS, PINNER: None}),
    )
    report = prepare(checkout, capsys)
    assert report["waived_files_measured"] == [MODULE]
    assert LEDGER not in {item["path"] for item in report["files"]}


def test_a_waived_reader_in_another_file_must_fail_as_before(tmp_path, monkeypatch):
    checkout = make_checkout(
        tmp_path,
        monkeypatch,
        waived={READER: FAILS},
        files={READER: READER_TEXT},
        new_state=PROGRAM_CHANGED,
    )
    command_refuses(checkout, f"needs --axiom-rules-engine-path: .*{READER}")
    checkout.args.axiom_rules_path = tmp_path / "engine"
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({MODULE: None, PINNER: None, READER: FAILS_OTHERWISE}),
    )
    command_refuses(checkout, "active record")


def test_a_member_of_a_dated_series_is_refused(tmp_path, monkeypatch):
    series = {
        "format": SERIES_FORMAT,
        "series": [
            {
                "id": "limits",
                "periods": [
                    {
                        "from": first,
                        "to": last,
                        "source": "made up",
                        "modules": [module],
                    }
                    for first, last, module in (
                        ("2023-01-01", "2023-12-31", MODULE),
                        ("2024-01-01", "2024-12-31", PINNER),
                    )
                ],
            }
        ],
    }
    for period in series["series"][0]["periods"]:
        period["modules"] = [
            item.removesuffix(".yaml").replace("/", ":", 1)
            for item in period["modules"]
        ]
    checkout = make_checkout(
        tmp_path, monkeypatch, files={SERIES_PATH.as_posix(): json.dumps(series)}
    )
    command_refuses(checkout, "is a member of the dated series limits")


def test_a_program_is_listed_and_may_not_put_out_an_ended_rule(
    tmp_path, monkeypatch, capsys
):
    program = "programs/us-xx/medical/fy-2026.yaml"
    text = (
        "program: us-xx/medical\nperiod: 2026-01\noutputs:\n  - pregnant_limit\n"
        "scope:\n  federal:\n    - policies/example/income-limits\n"
    )
    checkout = make_checkout(tmp_path, monkeypatch, files={program: text})
    command_refuses(checkout, f"{program} puts out pregnant_limit")

    (checkout.repo / program).write_text(text.replace("pregnant", "aged"))
    git(checkout.repo, "commit", "-am", "another output")
    plan = json.loads(checkout.args.plan.read_text())
    plan["base_commit"] = git(checkout.repo, "rev-parse", "HEAD")
    checkout.args.plan.write_text(json.dumps(plan))
    report = prepare(checkout, capsys)
    assert report["programs_that_name_the_module"] == [program]


def test_each_command_takes_its_own_plan_and_the_signing_run_takes_no_end_date(
    tmp_path, monkeypatch
):
    checkout = make_checkout(tmp_path, monkeypatch)
    plan = checkout.args.plan.read_text()
    assert (
        signing_run.resolve_request(plan, base_ref=checkout.base, environment={})
        is None
    )

    checkout.args.plan.write_text(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA,
                "base_commit": checkout.base,
                "modules": [MODULE],
            }
        )
    )
    command_refuses(checkout, "nothing-to-migrate|takes only an end date plan")


# --- the answers --------------------------------------------------------------------


def test_real_engine_answers_the_same_up_to_the_last_day(real_engine, tmp_path):
    """December gives the old amount, January is refused, the other rule goes on."""

    answers = {}
    for label, text in (("before", TEXT), ("after", ENDED)):
        root = tmp_path / label / "rulespec-us"
        module = root / MODULE
        module.parent.mkdir(parents=True)
        module.write_text(text)
        artifact = tmp_path / f"{label}.json"
        compiled = run_rulespec_compile(
            binary=real_engine.binary,
            program=module,
            rulespec_roots=[root],
            output=artifact,
            cwd=real_engine.root,
            env=Names(os.environ),
        )
        assert compiled.returncode == 0, compiled.stderr or compiled.stdout
        name = "us:policies/example/income-limits#pregnant_effective_limit"
        for month in ("2023-12", "2024-01"):
            test_file = module.with_suffix(".test.yaml")
            test_file.write_text(
                yaml.safe_dump(
                    [
                        {
                            "name": "x",
                            "period": month,
                            "input": {},
                            "output": {name: 1.65},
                        }
                    ]
                )
            )
            result = cli._execute_rulespec_test_file(
                test_file,
                binary=real_engine.binary,
                axiom_rules_path=real_engine.root,
                env=Names(os.environ),
                rulespec_roots=[root],
                tmp_path=tmp_path,
                compiled_cache={module: (artifact, json.loads(artifact.read_text()))},
                policy_repo_path=root / "us",
            )
            answers[label, month] = result["failures"] == []
    assert answers == {
        ("before", "2023-12"): True,
        ("before", "2024-01"): True,
        ("after", "2023-12"): True,
        ("after", "2024-01"): False,
    }
