"""A replacement encode is offered the starts that it may carry."""

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness import evals
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.amendment_start_evidence import AmendmentStarts
from axiom_encode.harness.eval_prompt_surface import render_start_basis_guidance
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
    _write_test_source_unit,
)
from tests.test_start_date_basis import (
    FLOOR,
    PARENT_BODY,
    REGULATION_UNIT,
    REPLACED_PATH,
    SILENT,
    SLICE,
    _row,
    _sliced_workspace,
    evidence,
    found,
)
from tests.test_text_unchanged_since import FIELD, proof
from tests.test_text_unchanged_since import SECTION as PROVED_SECTION
from tests.test_text_unchanged_since import UNIT as PROVED_UNIT

UNIT_ROW = "us-zz/statute/7/2014"
MODULE_PATH = "us-zz/statutes/7/2014/a.yaml"
OLD = date(2009, 10, 1)


def _module(*rules: tuple[str, str], excerpt: str | None = None) -> str:
    proof = {
        "proof": {
            "atoms": [
                {
                    "path": "versions[0].formula",
                    "kind": "effective_period",
                    "source": {
                        "corpus_citation_path": REGULATION_UNIT,
                        "excerpt": excerpt,
                    },
                }
            ]
        }
    }
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": name,
                    "kind": "derived",
                    **({"metadata": proof} if excerpt else {}),
                    "versions": [{"effective_from": start, "formula": "pays"}],
                }
                for name, start in rules
            ],
        },
        sort_keys=False,
    )


def _offered(content: str, *, path: str = REPLACED_PATH, source=SILENT, **fields):
    return sde.offered_carried_starts(
        evidence(
            replaced_module=sde.ReplacedModule(path, content),
            **{"unit_citation_paths": (REGULATION_UNIT,), **fields},
        ),
        source,
    )


def test_each_carriable_start_is_offered_with_its_place():
    content = _module(("allowance", "2009-10-01"), ("second_rule", "2015-07-01"))
    assert _offered(content) == (
        ("allowance", "versions[0].effective_from", OLD, None),
        ("second_rule", "versions[0].effective_from", date(2015, 7, 1), None),
    )


@pytest.mark.parametrize(
    "start", ["0001-01-01", "1974-01-01", "1990-01-01", "2024-01-01"]
)
def test_a_default_start_is_not_offered_beside_a_real_one(start):
    content = _module(("allowance", start), ("second_rule", "2009-10-01"))
    assert [name for name, *_ in _offered(content)] == ["second_rule"]


def _versions(*starts: str, field: str = "effective_from") -> str:
    versions = [{field: start, "formula": "pays"} for start in starts]
    rule = {"name": "allowance", "kind": "derived", "versions": versions}
    return yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]}, sort_keys=False)


def test_a_rule_is_offered_all_its_starts_or_none():
    """A start is carried only beside every other start of its rule: a part of
    them would offer a start that the check then refuses."""
    assert [
        start for *_, start, _ in _offered(_versions("2009-10-01", "2015-07-01"))
    ] == [
        OLD,
        date(2015, 7, 1),
    ]
    assert _offered(_versions("0001-01-01", "2009-10-01")) == ()
    assert _offered(_versions("2009-10-01", "2024-01-01", "2025-07-01")) == ()
    # A first version without a start key leaves a gap.
    gap = yaml.safe_load(_versions("2009-10-01", "2015-07-01"))
    del gap["rules"][0]["versions"][0]["effective_from"]
    assert _offered(yaml.safe_dump(gap, sort_keys=False)) == ()


def test_the_default_date_of_2008_is_offered_to_the_decided_modules_only():
    """Every other module needs a reviewed statement that the rule was in force."""
    content = _module(("allowance", "2008-10-01"))
    assert _offered(content) == ()
    assert _offered(content, path="us/statutes/7/2017/a.yaml")


def test_an_old_end_is_offered_with_its_start():
    """The check refuses a replacement that drops the end, so the text names it."""
    ended = yaml.safe_load(_versions("2009-10-01", "2015-07-01"))
    ended["rules"][0]["versions"][0]["effective_to"] = "2012-09-30"
    offered = _offered(yaml.safe_dump(ended, sort_keys=False))
    assert [end for *_, end in offered] == [date(2012, 9, 30), None]
    text = _guidance(carried_starts=offered)
    assert "`2009-10-01` with `effective_to: 2012-09-30`, `allowance` at" in text
    assert "write a listed `effective_to` unchanged" in text
    ended["rules"][0]["versions"][0]["effective_to"] = "September 2012"
    assert _offered(yaml.safe_dump(ended, sort_keys=False)) == ()


def test_another_start_key_is_not_offered():
    assert _offered(_versions("2009-10-01", field="from")) == ()


def test_a_trial_with_amendment_documents_is_refused_a_default_start():
    """The trial refuses what the promotion refuses, before the review."""
    payload = yaml.safe_load(_versions("2024-01-01"))
    # The documents state the date, so a new module may write it.
    fields = {
        "unit_citation_paths": (REGULATION_UNIT,),
        "amendment_context": True,
        "amendment_starts": AmendmentStarts(commencement_dates=(date(2024, 1, 1),)),
    }
    module = sde.ReplacedModule(REPLACED_PATH, _versions("2009-10-01"))
    assert found(payload, evidence(**fields), citation=REGULATION_UNIT) == []
    assert found(
        payload, evidence(replaced_module=module, **fields), citation=REGULATION_UNIT
    )


@pytest.mark.parametrize(
    ("content", "options"),
    [
        (
            _module(("allowance", "2009-10-01")),
            {"source": SILENT + " This rule takes effect on October 1, 2024."},
        ),
        (
            _module(("allowance", "2009-10-01")),
            {
                "stated_metadata": sde.MetadataStartDates(
                    dates=(("effective_date", date(2024, 10, 1)),)
                )
            },
        ),
        (_module(("allowance", "2009-10-01")), {"amendment_context": True}),
        (
            _module(("allowance", "2009-10-01")),
            {"unit_citation_paths": ("us-zz/manual/agency/page/block-1",)},
        ),
        (
            _module(("allowance", "2009-10-01"), excerpt="from October 1, 2024"),
            {},
        ),
        (_module(("allowance", "2009-10-01"), ("allowance", "2009-10-01")), {}),
        (
            _module(("allowance", "2009-10-01")),
            {"texts_above": ("Beginning October 1, 2020, the following apply:",)},
        ),
        (_module(("allowance", "2009-10-01")), {"texts_above": None}),
        ("rules: [", {}),
        ("- not a module\n", {}),
    ],
    ids=[
        "dated-text",
        "dated-metadata",
        "amendment-documents",
        "manual",
        "dated-proof",
        "repeated-name",
        "later-start-above",
        "text-above-not-read",
        "unreadable",
        "no-mapping",
    ],
)
def test_nothing_is_offered(content, options):
    assert _offered(content, **options) == ()


def test_no_replaced_module_offers_nothing():
    assert sde.offered_carried_starts(evidence(), SILENT) == ()


def test_a_doubtful_module_is_offered_nothing(monkeypatch):
    content = _module(("allowance", "2009-10-01"))
    assert _offered(content)
    monkeypatch.setattr(sde, "doubtful_start_modules", lambda: {REPLACED_PATH})
    assert _offered(content) == ()


def _guidance(**options) -> str:
    return render_start_basis_guidance(
        source_as_of=date(2026, 7, 17),
        evidence_floor=FLOOR,
        preferred_start=FLOOR,
        **options,
    )


def test_the_text_of_every_other_encode_names_no_carried_start():
    assert _guidance() == _guidance(carried_starts=())
    assert "carried" not in _guidance()


def test_the_text_names_each_offered_start_and_the_preference():
    text = _guidance(
        carried_starts=(("allowance", "versions[0].effective_from", OLD, None),)
    )
    assert "add none where none is listed" in text
    assert "Only these: `allowance` at `versions[0].effective_from`: `2009-10-01`." in (
        text
    )
    assert "For a rule listed under `carried`, write its carried start" in text
    assert "no `effective_period` proof atom that quotes a date" in text
    assert "do not give today's content an earlier start" in text
    assert "choose its start as for a rule that is not listed" in text
    # The other rules keep the preference of every other encode.
    assert "For every other rule: prefer a printed date" in text
    assert f"use `{FLOOR.isoformat()}`" in text


def test_the_carried_starts_stand_beside_the_unchanged_since_date():
    """The two parts of the text do not disturb each other. No encode has both
    today: a unit with that proof is offered nothing (the test below on a unit
    with a proof since a date)."""
    since = date(2024, 5, 1)
    text = _guidance(
        carried_starts=(("allowance", "versions[0].effective_from", OLD, None),),
        unchanged_since=since,
        snapshot_barriers=("the corpus proves the text unchanged",),
    )
    assert "`unchanged_since`: exactly `2024-05-01`" in text
    assert "Only these: `allowance` at `versions[0].effective_from`: `2009-10-01`." in (
        text
    )
    assert (
        "or the `unchanged_since` date when nothing else states a date, or a start "
        "listed under `carried`. The bases for this unit are:"
    ) in text
    assert "snapshot floor when" not in text
    assert "The one exception is a start listed under `carried`." in text


@pytest.mark.parametrize("replacement", [True, False])
def test_the_prompt_and_the_validation_read_the_same_replaced_module(
    tmp_path, replacement
):
    """The start that the prompt offers is the start that the validation of the
    same encode admits; without a replaced module neither knows it."""

    release = _write_test_corpus_release(tmp_path, [_row(UNIT_ROW, body=PARENT_BODY)])
    content = _module(("allowance", "2009-10-01"))
    replaced = sde.ReplacedModule(MODULE_PATH, content) if replacement else None
    with evals._replaced_module_scope(replaced):
        unit, workspace, prompt = _sliced_workspace(tmp_path, release, SLICE)
        pipeline = _eval_pipeline(tmp_path, release, unit)
    assert evals._REPLACED_MODULE.get() is None
    checked = pipeline._complete_source_start_date_evidence(unit.requested)
    assert workspace.start_date_evidence == checked
    assert ("`allowance` at `versions[0].effective_from`" in prompt) is replacement
    issues = found(
        yaml.safe_load(content),
        checked,
        citation=SLICE,
        text=unit.body,
    )
    assert (issues == []) is replacement


@pytest.mark.parametrize(
    ("heading", "start", "carried"),
    [
        ("Pay for January 2018", "2009-10-01", False),
        ("Pay for January 2018", "2018-02-01", False),
        ("Pay for January 2026", "2023-05-01", False),
        ("Pay for January 2026", "2026-02-01", True),
        ("Pay", "2009-10-01", True),
    ],
)
def test_the_offer_reads_the_title_month_that_the_validation_reads(
    tmp_path, heading, start, carried
):
    """The rest of the text leaves the title months out; the offer must not."""
    page = "us/guidance/agency/pay"
    block = f"{page}/block-1"
    release = _write_test_corpus_release(
        tmp_path, [_row(page, body="", heading=heading), _row(block, body=SILENT)]
    )
    content = _module(("allowance", start))
    with evals._replaced_module_scope(sde.ReplacedModule(MODULE_PATH, content)):
        unit, workspace, prompt = _sliced_workspace(tmp_path, release, block)
    assert ("`allowance` at `versions[0].effective_from`" in prompt) is carried
    issues = found(
        yaml.safe_load(content),
        workspace.start_date_evidence,
        citation=block,
        text=unit.body,
    )
    assert (issues == []) is carried


def test_a_unit_with_a_proof_since_a_date_is_offered_nothing(tmp_path):
    """The proof is a metadata date, so the check admits no carried start."""
    release = _write_test_corpus_release(
        tmp_path,
        [
            _row(PROVED_SECTION, body=f"The following rules apply:\n(d) {SILENT}"),
            _row(
                PROVED_UNIT, body=f"(d) {SILENT}", metadata={FIELD: proof("2019-04-16")}
            ),
        ],
    )
    content = _module(("allowance", "2009-10-01"))
    with evals._replaced_module_scope(sde.ReplacedModule(MODULE_PATH, content)):
        unit, workspace, prompt = _sliced_workspace(tmp_path, release, PROVED_UNIT)
    assert workspace.start_date_evidence.unchanged_since_start(unit.body)
    assert "`unchanged_since`: exactly `2019-04-16`" in prompt
    assert "listed under `carried`" not in prompt
    assert found(
        yaml.safe_load(content),
        workspace.start_date_evidence,
        citation=PROVED_UNIT,
        text=unit.body,
    )


def _eval_pipeline(tmp_path, release, unit):
    root = _canonical_rulespec_content_root(tmp_path, "zz")
    return evals._eval_validator_pipeline(
        validation_file=root / "statutes" / "7" / "2014" / "a.yaml",
        policy_repo_root=root,
        axiom_rules_path=tmp_path / "engine",
        axiom_compose_path=None,
        oracle="none",
        policyengine_runtime=None,
        policyengine_rule_hint=None,
        source_text=unit.body,
        source_metadata={"source_attestation": unit.source_attestation},
        local_corpus_release=release,
        source_citation_path=unit.requested,
        rulespec_dependency_roots=(),
        require_complete_source_unit=True,
        amendment_documents=(),
        existing_target_oracle_contract=None,
        execution_git_origin=None,
    )


@pytest.mark.parametrize("given", [True, False])
def test_the_model_eval_runs_inside_the_scope_of_its_replaced_module(tmp_path, given):
    release, source_unit = _write_test_source_unit(
        tmp_path, "authoritative source", citation_path="us/statute/26/1"
    )
    module = sde.ReplacedModule("us/statutes/26/1.yaml", "rules: []\n")
    seen = []

    def run(**_kwargs):
        seen.append(evals._REPLACED_MODULE.get())
        return Mock()

    with (
        patch.object(evals, "resolve_corpus_source_unit", return_value=source_unit),
        patch.object(evals, "_run_single_eval", side_effect=run),
    ):
        evals.run_model_eval(
            citations=["us/statute/26/1"],
            runner_specs=["openai:model"],
            output_root=tmp_path / "out",
            policy_path=tmp_path / "rulespec",
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=release,
            **({"replaced_module": module} if given else {}),
        )
    assert seen == [module if given else None]
    assert evals._REPLACED_MODULE.get() is None


@pytest.mark.parametrize(
    ("trial", "legacy", "pair", "given"),
    [
        (True, None, (b"rules: []\n", None), True),
        # An apply signs without a start label.
        (False, None, (b"rules: []\n", None), False),
        # A move to another path keeps no start.
        (True, object(), (b"rules: []\n", None), False),
        (True, None, None, False),
        (True, None, (b"\xff", None), False),
    ],
    ids=["trial", "apply", "legacy", "no-pair", "not-text"],
)
def test_only_a_same_path_trial_gives_the_replaced_module(trial, legacy, pair, given):
    target = cli._EncodeReplacementTarget(
        Path("statutes/7/2014/a.yaml"),
        (),
        legacy_replacement=legacy,
        replaced_pair=pair,
    )
    args = SimpleNamespace(
        replacement_trial=trial, replace_rulespec_path=Path(MODULE_PATH)
    )
    expected = sde.ReplacedModule(MODULE_PATH, "rules: []\n") if given else None
    assert cli._trial_replaced_module(args, target) == expected
    assert cli._trial_replaced_module(args, None) is None
