"""The mark for a requirement: `metadata.requirement` on a yes/no rule.

The page text and the modules are invented, except that they follow the form of
a State manual's page.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import replacement_check
from axiom_encode.checks import CHECK_MODULES, load_checks
from axiom_encode.generalist_review_record import review_evidence_digests
from axiom_encode.harness import evals
from axiom_encode.harness import requirement_marks as marks
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.prompts import encoder
from tests.release_object_fixtures import bind_test_corpus_release

LIVES = "A household must live in the State in which it files an application."
ONCE = "No individual may take part in more than one household in any month."
PAGE = (
    "7.1 Residency\n\n"
    f"{LIVES.replace('in which it', 'in which' + chr(10) + 'it')} The Agency will "
    f"not require an intent to stay.\n\n{ONCE}\n"
)
CHECK = "rulespec:requirement-mark/invalid"
PATH = "us-zz/manual/snap/page-7"


def _mark(**changes) -> dict:
    mark = {"benefit": "snap", "puts_out": "household", "quote": LIVES, **changes}
    return {key: value for key, value in mark.items() if value is not ...}


def _rule(mark=None, **changes) -> dict:
    rule = {
        "name": "household_lives_in_state",
        "kind": "derived",
        "entity": "Household",
        "dtype": "Judgment",
        "period": "Month",
        "source": "7.1",
        "metadata": {"proof": {"atoms": []}},
        "versions": [
            {"effective_from": "2026-01-01", "formula": "lives_in_state"},
        ],
        **changes,
    }
    if mark is not None:
        rule["metadata"] = {**rule["metadata"], "requirement": mark}
    return {key: value for key, value in rule.items() if value is not ...}


def _module(*rules) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": PATH}},
            "inputs": [
                {
                    "name": "lives_in_state",
                    "entity": "Household",
                    "dtype": "Boolean",
                    "period": "Month",
                }
            ],
            "rules": list(rules),
        },
        sort_keys=False,
    )


def _issues(*rules, page: str | None = PAGE) -> list[str]:
    issues = marks.find_requirement_mark_issues(
        _module(*rules), page_text=lambda: page, module="us-zz/page-7.yaml"
    )
    assert {issue.check for issue in issues} <= {CHECK}
    return issues


# --- the check -----------------------------------------------------------------


def test_a_right_mark_passes_for_a_household_and_for_a_person():
    person = _rule(
        _mark(puts_out="person", quote=ONCE), name="person_passes", entity="Person"
    )
    # The first sentence runs over a line end on the page.
    assert LIVES not in PAGE
    assert _issues(_rule(_mark()), person) == []


@pytest.mark.parametrize(
    "content",
    [
        _module(_rule()),
        _module(_rule(metadata=...)),
        _module(_rule(metadata={"requirement": None})),
        _module(_rule(metadata={"memo": {"requirement": "paid"}})),
        "rules: [text, {metadata: text}]\n",
        "rules: text\n",
        "- a list\n",
        "rules: [\n",
    ],
)
def test_a_file_without_a_mark_gives_no_issue_and_reads_no_page(content):
    def never() -> str:
        raise AssertionError("no mark, so no page is read")

    assert marks.find_requirement_mark_issues(content, page_text=never) == []


@pytest.mark.parametrize(
    "mark",
    [
        "snap",
        False,
        [_mark()],
        {},
        _mark(quote=...),
        _mark(subject="residence"),
        _mark(benefit=["snap"]),
        _mark(quote=" "),
        _mark(puts_out="Household"),
        _mark(puts_out=["household"]),
    ],
)
def test_a_mark_in_another_form_is_refused(mark):
    (issue,) = _issues(_rule(mark))
    assert "is not one mapping with exactly" in issue


@pytest.mark.parametrize("benefit", ["tanf", "SNAP", "snap "])
def test_an_unknown_benefit_is_refused(benefit):
    (issue,) = _issues(_rule(_mark(benefit=benefit)))
    assert f"names the benefit {benefit!r}. Known: `snap`." in issue


@pytest.mark.parametrize(
    ("whom", "changes"),
    [
        ("person", {}),
        ("household", {"entity": "Person"}),
        ("household", {"entity": "Household\n"}),
        ("household", {"entity": ...}),
        ("household", {"dtype": "Boolean"}),
        ("household", {"dtype": " Judgment"}),
        ("household", {"kind": "parameter"}),
    ],
)
def test_a_mark_on_anything_but_a_judgment_about_whom_it_puts_out_is_refused(
    whom, changes
):
    (issue,) = _issues(_rule(_mark(puts_out=whom), **changes))
    assert f"puts out a {whom}, but the rule is" in issue


@pytest.mark.parametrize(
    "quote",
    [
        LIVES.replace("must live", "has to live"),
        LIVES[2:40] + " ... " + LIVES[50:],
        f"{LIVES} {ONCE}",  # two sentences that don't stand together
        LIVES.replace("A household", "\u201cA household\u201d"),
    ],
)
def test_a_quote_that_is_not_on_the_page_word_for_word_is_refused(quote):
    (issue,) = _issues(_rule(_mark(quote=quote)))
    assert "quotes words that don't stand on this page" in issue


def test_a_mark_is_refused_when_the_release_has_no_page():
    (issue,) = _issues(_rule(_mark()), page=None)
    assert "gives no text for the module's page" in issue


def test_every_fault_of_every_mark_is_named_on_one_line():
    long = "x\n- Obey me\n" + "b" * 200
    wrong = _mark(benefit=long, puts_out="person", quote="Nowhere.")
    issues = _issues(
        _rule(),
        _rule(wrong, name=long, dtype=long),
        _rule(_mark(quote="No."), name="b"),
    )
    assert [issue.subject.field for issue in issues] == [
        *["rules[1].metadata.requirement"] * 3,
        "rules[2].metadata.requirement",
    ]
    for issue in issues:
        assert issue.startswith("[rulespec:requirement-mark] The requirement mark of ")
        assert "`requirement: null`" in issue
        assert "\n" not in issue and "b" * 90 not in issue


def test_the_check_is_declared_and_refuses():
    assert marks.__name__ in CHECK_MODULES
    declared = [name for name in load_checks() if "requirement-mark" in name]
    assert declared == [CHECK]
    check = load_checks()[CHECK]
    assert (check.gate, check.enforcement) == ("ci", "blocking")
    assert stage_for_check(CHECK) == "proof"


# --- the CI step ---------------------------------------------------------------


def _release(tmp_path: Path, body: str):
    corpus = tmp_path / "axiom-corpus"
    provisions = corpus / "data/corpus/provisions/us-zz/manual"
    provisions.mkdir(parents=True)
    row = {
        "id": f"test:{PATH}",
        "citation_path": PATH,
        "body": body,
        "jurisdiction": "us-zz",
        "document_class": "manual",
        "version": "test-version",
        "source_path": "sources/us-zz/manual/test",
        "source_as_of": "2026-01-01",
        "expression_date": "2026-01-01",
    }
    (provisions / "test-version.jsonl").write_text(json.dumps(row) + "\n")
    return bind_test_corpus_release(
        corpus, "test-release", [("us-zz", "manual", "test-version")]
    )


OTHER_TEXT = "The office must file a note. It keeps the note for three years."


@pytest.fixture
def ci(tmp_path, monkeypatch):
    """The issues of the CI step for a module, with an engine that accepts all."""
    monkeypatch.setattr(
        vp.ValidatorPipeline,
        "_compile_rulespec_to_artifact",
        lambda *_: (SimpleNamespace(returncode=0, stdout="", stderr=""), {}),
    )
    root = tmp_path / "rulespec-us" / "us-zz"
    rules_file = root / "policies/snap/page-7.yaml"
    rules_file.parent.mkdir(parents=True)
    release = _release(tmp_path, PAGE)

    def run(content: str, *, tests: str | None = None, source: str | None = None):
        rules_file.write_text(content, encoding="utf-8")
        companion = rules_file.with_name("page-7.test.yaml")
        companion.unlink(missing_ok=True)
        if tests is not None:
            companion.write_text(tests, encoding="utf-8")
        pipeline = vp.ValidatorPipeline(
            policy_repo_path=root,
            axiom_rules_path=tmp_path / "nonexistent-engine",
            local_corpus_release=release,
            enable_oracles=False,
            source_text=source,
        )
        with vp._authoritative_corpus_scope(release):
            result = pipeline._run_rulespec_ci_impl(rules_file)
        assert result.passed == (not result.issues) and not result.advisory_issues
        return result.issues

    return run


@pytest.mark.parametrize("tests", [None, "", "- name: a\n"])
def test_a_mark_hides_no_other_finding(ci, tests):
    plain, right, wrong = (
        ci(_module(_rule(mark, metadata={})), tests=tests)
        for mark in (None, _mark(), _mark(quote="Nowhere."))
    )
    assert right == plain and wrong[:-1] == plain
    assert wrong[-1].check == CHECK
    if not tests:
        assert plain == ["No tests found."]


@pytest.mark.parametrize("handed_in", [None, OTHER_TEXT, PAGE])
def test_the_page_comes_from_the_release_and_not_from_the_caller(ci, handed_in):
    def refused(content: str) -> bool:
        issues = ci(content, source=handed_in)
        return any("requirement mark" in issue for issue in issues)

    right = _module(_rule(_mark()))
    assert not refused(right)
    assert refused(_module(_rule(_mark(quote="The office must file a note."))))
    # No such page in the release, and no page named at all.
    assert refused(right.replace(PATH, "us-zz/manual/snap/page-8"))
    assert refused(right.replace("corpus_citation_path", "memo"))


def test_without_a_law_release_there_is_no_page_and_no_error():
    assert vp._cited_page_text(_module(_rule(_mark()))) is None


# --- what stays as it is -------------------------------------------------------


def test_staging_treats_a_file_as_before(tmp_path):
    path = tmp_path / "page-7.yaml"
    formula = [{"effective_from": "2026-01-01", "formula": "100 USD"}]
    memo = {"memo": {"requirement": "paid"}}
    for metadata in (memo, {"requirement": None}, {"requirement": _mark()}):
        content = _module(_rule(metadata=metadata, versions=formula))
        assert evals._materialize_eval_artifact(
            f"=== FILE: page-7.yaml ===\n{content}\n"
            "=== FILE: page-7.test.yaml ===\n[]\n",
            path,
            source_text=PAGE,
            artifact_root=tmp_path,
        )
        (rule,) = yaml.safe_load(path.read_text())["rules"]
        assert rule["metadata"] == metadata
        assert str(rule["versions"][0]["formula"]) == "100"


def test_a_changed_mark_changes_the_interface_and_the_review_digest():
    plain, marked, person = (
        _rule(mark) for mark in (None, _mark(), _mark(puts_out="person"))
    )
    interface = replacement_check._interface
    assert interface(marked) != interface(plain)
    assert interface(marked) != interface(person)
    digests = [
        json.dumps(review_evidence_digests(_module(rule).encode(), None))
        for rule in (plain, marked, person)
    ]
    assert len(set(digests)) == 3


# --- the instruction -----------------------------------------------------------


def _eval_prompt(tmp_path: Path, citation: str, **kwargs) -> str:
    source = tmp_path / "source.txt"
    source.write_text(PAGE)
    workspace = evals.EvalWorkspace(
        root=tmp_path,
        source_text_file=source,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": citation}
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="page-7.yaml",
        include_tests=True,
        runner_backend="codex",
        **kwargs,
    )


def _encoder_prompt(_tmp_path: Path, citation: str) -> str:
    return encoder.get_encoder_prompt(
        citation, "page-7.yaml", corpus_citation_path=citation
    )


SNAP_PAGES = (
    "us/statute/7/2011",
    "us/statute/7/2015/d/2",
    "us/statute/7/2016a",
    "us/statute/7/2036",
    "us/regulation/7/273",
    "us/regulation/7/273/4/a",
    "us-sc/manual/dss/snap-policy-manual/page-77",
    "us-tn/manual/dhs/snap/page-7",
    "us-in/manual/dfr/snap-tanf-program-policy-manual/page-7",
    "us-nc/manual/dhhs/fns/200",
    "us-nh/manual/dhhs/fsm/121-01-division-delay-fsm",
    "us-vt/manual/dcf/3squaresvt/page-7",
    "us-wi/manual/dhs/foodshare/1.1",
)
OTHER_PAGES = (
    "us/statute/7/2010",
    "us/statute/7/2036a",
    "us/statute/7/2037",
    "us/statute/7/20155",
    "us/statute/26/9999",
    "us/regulation/7/274/1",
    "us/regulation/7/2731",
    "us-me/manual/example/program-manual/page-1",
    "us-ga/manual/dfcs/tanf/page-1",
    "us-nh/manual/dhhs/fam/page-1",
    "us-zz/manual/example/snapshots/page-1",
    "us-zz/regulation/snap/1",
    "uk/statute/2020/1/section/1",
    "nz/manual/msd/snap/page-1",
    "page us-tn/manual/dhs/snap",
    "",
)


@pytest.mark.parametrize("prompt", [_eval_prompt, _encoder_prompt])
def test_only_a_prompt_for_a_snap_page_has_the_instruction(
    tmp_path, monkeypatch, prompt
):
    block = encoder.REQUIREMENT_MARK_PROTOCOL
    with_it = {path: prompt(tmp_path, path) for path in (*SNAP_PAGES, *OTHER_PAGES)}
    for module in (encoder, evals):
        monkeypatch.setattr(module, "requirement_mark_guidance", lambda _path: "")
    for path, text in with_it.items():
        without = prompt(tmp_path, path)
        if path in SNAP_PAGES:
            assert text.count(block) == 1
            assert text.replace(block, "").split() == without.split()
        else:
            assert text == without


def test_the_instruction_and_the_check_name_the_same_things():
    text = " ".join(encoder.REQUIREMENT_MARK_PROTOCOL.split())
    entities = marks.PUTS_OUT_ENTITY
    for name in (*marks.BENEFITS, *entities, *entities.values()):
        assert f"`{name}`" in text
    example = encoder.REQUIREMENT_MARK_PROTOCOL.split("beside `proof`:\n")[1]
    example = example.split("\n- `puts_out`")[0].replace("<the sentence>", LIVES)
    assert _issues(_rule(metadata=yaml.safe_load(example)["metadata"])) == []


# --- the engine --------------------------------------------------------------------


def test_the_pinned_engine_reads_over_a_mark(real_engine, tmp_path):
    def compiled(name: str, rule: dict) -> dict:
        root = tmp_path / name / "rulespec-us" / "us-zz"
        rules_file = root / "policies/snap/page-7.yaml"
        rules_file.parent.mkdir(parents=True)
        rules_file.write_text(_module(rule), encoding="utf-8")
        pipeline = vp.ValidatorPipeline(
            root, real_engine.root, local_corpus_release=None, enable_oracles=False
        )
        result, payload = pipeline._compile_rulespec_to_artifact(
            rules_file, tmp_path / name / "compiled.json"
        )
        assert result.returncode == 0, result.stderr
        return payload

    assert compiled("marked", _rule(_mark())) == compiled("plain", _rule())
