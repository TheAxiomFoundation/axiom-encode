"""A repair may remove an input that an imported file has under the same name.

Every module and test here is made up. Each case has a small checkout, since a
test key is let through only if the validator finds its input there.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.validator_pipeline import (
    _authoritative_rulespec_dependency_scope,
)
from tests.test_repair_overlay_failure_is_retryable import (
    _bind_corpus,
    _make_workspace,
)

FACT = "person_joined_new_household"
PAGE = "us-ma:regulations/106-cmr/362/340"
BLOCK = f"{PAGE}/block-1"


def rule(name: str, formula: object, **more: object) -> dict:
    version = {"effective_from": "2026-01-01", "formula": formula}
    shape = {"kind": "derived", "entity": "Person", "dtype": "Judgment"}
    return {"name": name, **shape, "versions": [version], **more}


def rulespec(*rules: dict, imports: tuple[str, ...] = ()) -> str:
    return yaml.safe_dump(
        {"format": "rulespec/v1", "imports": list(imports), "rules": list(rules)},
        sort_keys=False,
    )


#: Like most modules on record, it lists no inputs: its formula reads one.
READS_IT = rulespec(rule("is_counted", FACT))


def checkout_of(root: Path, files: dict[str, str], target: str = PAGE) -> Path:
    """Write the modules, and return the folder of the repaired file's country."""

    def folder(country: str) -> Path:
        return root / "checkouts" / f"rulespec-{country[:2]}" / country

    for module, text in files.items():
        country, _, path = module.partition(":")
        file = folder(country) / f"{path.removesuffix('.yaml')}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    own = folder(target.partition(":")[0])
    own.mkdir(parents=True, exist_ok=True)
    return own


SHAPES = {
    "flat": lambda key: {"input": {key: True}},
    "table row": lambda key: {"tables": {"Person": [{"id": "p", key: True}]}},
    "relation row": lambda key: {"input": {f"{PAGE}#relation.of": [{key: True}]}},
    "output": lambda key: {"input": {}, "output": {key: "holds"}},
    "value": lambda key: {"input": {f"{PAGE}#input.other": key}},
}


def referenced(
    root: Path,
    key: str,
    *,
    files: dict[str, str] | None = None,
    imports: tuple[str, ...] = (f"{BLOCK}#is_counted",),
    shape: str = "flat",
    target: str = PAGE,
    named: bool = True,
    file: Path | None = None,
    removed: str = FACT,
    computed: tuple[str, ...] = (),
    policy: bool = True,
) -> bool:
    """Whether a companion test with ``key`` keeps the removal refused."""
    policy_repo_path = checkout_of(
        root, {BLOCK: READS_IT} if files is None else files, target
    )
    found = evals._repair_overlay_removed_input_references(
        {"imports": list(imports), "rules": [rule(name, "x") for name in computed]},
        [{"name": "t", **SHAPES[shape](key)}],
        [removed],
        rulespec_file=file or root / f"out/runner/{target.partition(':')[2]}.yaml",
        artifact_root=root / "out",
        target_ref_prefix=target if named else None,
        policy_repo_path=policy_repo_path if policy else None,
        computed_rule_names=set(computed),
    )
    assert found in ([], [removed])
    return found == [removed]


def imported(module: str, text: str = READS_IT) -> dict:
    """A repaired file that imports ``module``, which reads the removed name."""
    return {"files": {module: text}, "imports": (f"{module}#is_counted",)}


# --- an input of an imported file --------------------------------------------


@pytest.mark.parametrize("shape", ["flat", "table row", "relation row"])
@pytest.mark.parametrize("named", [True, False])
def test_an_input_of_an_imported_file_does_not_count(tmp_path, shape, named):
    key = f"{BLOCK}#input.{FACT}"
    assert not referenced(tmp_path, key, shape=shape, named=named)


@pytest.mark.parametrize(
    "target, module",
    [
        (BLOCK, PAGE),
        (BLOCK, f"{PAGE}/block-10"),
        (PAGE, f"{PAGE}/part-1"),
        (PAGE, f"{PAGE}/part(2)"),
        (PAGE, "us-ma:regulations/106-cmr/362/34"),
        (PAGE, "us-ma:policies/106-cmr/362/340"),
        (PAGE, "us:regulations/7-cfr/273/1"),
        ("us:statutes/26/63", "us:statutes/26/63/c"),
        ("us-az:regulations/7-cfr/273/7", "us:regulations/7-cfr/273/7"),
    ],
)
def test_the_imported_file_can_lie_anywhere_else(tmp_path, target, module):
    key = f"{module}#input.{FACT}"
    assert not referenced(tmp_path, key, target=target, **imported(module))


def test_an_input_can_be_written_with_the_rule_that_reads_it(tmp_path):
    assert not referenced(tmp_path, f"{BLOCK}#is_counted.input.{FACT}")
    assert referenced(tmp_path, f"{BLOCK}#no_such_rule.input.{FACT}")


def test_the_index_of_an_imported_table_is_an_input(tmp_path):
    table = {"kind": "parameter", "indexed_by": FACT}
    files = {BLOCK: rulespec({**rule("amount", 1), **table})}
    assert not referenced(tmp_path, f"{BLOCK}#input.{FACT}", files=files)


def test_a_file_that_an_imported_file_imports_counts_as_imported(tmp_path):
    below = "us:regulations/7-cfr/273/1"
    files = {
        BLOCK: rulespec(
            rule("is_counted", "is_member"), imports=(f"{below}#is_member",)
        ),
        below: rulespec(rule("is_member", FACT)),
    }
    assert not referenced(tmp_path, f"{below}#input.{FACT}", files=files)


def test_a_file_of_another_country_needs_the_checkout_that_the_run_was_given(tmp_path):
    module = "uk:policies/treaty/us"
    key = f"{module}#input.{FACT}"
    assert referenced(tmp_path, key, **imported(module))
    with _authoritative_rulespec_dependency_scope([tmp_path / "checkouts/rulespec-uk"]):
        assert not referenced(tmp_path, key, **imported(module))


# --- a key that belongs to no input of an imported file ----------------------


@pytest.mark.parametrize("shape", ["flat", "table row", "relation row"])
@pytest.mark.parametrize(
    "changed",
    [
        pytest.param({"files": {}}, id="no such file"),
        pytest.param(
            {"files": {BLOCK: rulespec(rule("is_counted", "other"))}},
            id="no such input",
        ),
        pytest.param({"files": {BLOCK: "rules: [unterminated\n"}}, id="unreadable"),
        pytest.param({"files": {BLOCK: "[]\n"}}, id="not a module"),
        pytest.param({"imports": ()}, id="not imported"),
        pytest.param({"policy": False}, id="no checkout"),
        pytest.param(
            {"files": {BLOCK: rulespec(rule(FACT, "x"), rule("is_counted", FACT))}},
            id="a rule there",
        ),
        pytest.param(
            {
                "files": {
                    BLOCK: rulespec(
                        rule("is_counted", FACT), imports=(f"{PAGE}/block-2#{FACT}",)
                    ),
                    f"{PAGE}/block-2": rulespec(rule(FACT, "x")),
                }
            },
            id="a rule that the file imports",
        ),
        pytest.param(
            {
                "files": {
                    BLOCK: READS_IT,
                    f"{PAGE}/block-2": rulespec(rule(FACT, "x")),
                },
                "imports": (f"{BLOCK}#is_counted", f"{PAGE}/block-2#other"),
            },
            id="a rule of another imported file",
        ),
        pytest.param({"computed": (FACT,)}, id="a rule of the repaired file"),
        pytest.param(
            {"files": {BLOCK: rulespec(rule("is_counted", f"kind == '{FACT}'"))}},
            id="a word in quotes",
        ),
        pytest.param(
            {"files": {BLOCK: rulespec(rule("is_counted", f"x  # not {FACT}"))}},
            id="a word in a comment",
        ),
    ],
)
def test_a_key_without_an_input_behind_it_counts(tmp_path, shape, changed):
    assert referenced(tmp_path, f"{BLOCK}#input.{FACT}", shape=shape, **changed)


@pytest.mark.parametrize("shape", ["output", "value"])
def test_only_a_key_that_sets_an_input_is_let_through(tmp_path, shape):
    assert referenced(tmp_path, f"{BLOCK}#input.{FACT}", shape=shape)


# --- the file under repair, in every spelling --------------------------------


@pytest.mark.parametrize(
    "module",
    [
        PAGE,
        f"{PAGE}.yaml",
        f"{PAGE}.YAML",
        f"{PAGE}.yml",
        f"{PAGE}.test.yaml",
        "us-ma:regulations/106-CMR/362/340",
        "us-ma:Regulations/106-cmr/362/340",
        "US-MA:regulations/106-cmr/362/340",
        "us-ma:regulation/106-cmr/362/340",
        "us-ma/regulation/106-cmr/362/340",
        "us-ma/regulations/106-cmr/362/340",
        "regulations/106-cmr/362/340",
        "regulation/106-cmr/362/340",
        "us-ma:regulations/106\N{EN DASH}cmr/362/340",
        "us-ma:regulations//106-cmr/362/340",
        "us-ma:regulations/106-cmr/./362/340",
        "us-ma:regulations/106-cmr/362/340/",
        "/regulations/106-cmr/362/340",
        "340.yaml",
        "340",
        "",
        f" {PAGE}",
        f"'{PAGE}'",
    ],
)
@pytest.mark.parametrize("computed", [(), (FACT,)])
def test_an_input_of_the_repaired_file_counts_in_every_spelling(
    tmp_path, module, computed
):
    key = f"{module}#input.{FACT}"
    # An older copy of the file is in the checkout, and something imports it.
    old = {"files": {PAGE: READS_IT}, "imports": (f"{module}#x", f"{PAGE}#x")}
    assert referenced(tmp_path, key, computed=computed, **old)
    # Without the canonical name of the file its path decides.
    assert referenced(tmp_path, key, computed=computed, named=False, **old)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    "target, module",
    [
        ("us:statutes/7/2014/e/6/A", "us:statutes/7/2014/e/6/a"),
        ("us:regulations/7-cfr/273/8", "us:regulations/7/273/8"),
        ("us:regulations/7-cfr/273/8", "us:regulations/7-CFR/273/8"),
        ("us:regulations/7-cfr/273/8", "us:regulations/7.273.8"),
        ("us-la:statutes/47/294", "us-la:statutes/47:294"),
        ("us-xx:policies/manual/63-503/132", "us-xx:policies/manual/63-503.132"),
        (
            "uk:regulations/uksi/2014/355/37",
            "uk:regulations/uksi/2014/355/regulation/37",
        ),
        (
            "uk:regulations/uksi/2014/355/37",
            "uk:regulations/legislation.gov.uk/uksi/2014/355/37",
        ),
        (
            "uk:regulations/uksi/2014/355/37",
            "uk:regulations/LEGISLATION.GOV.UK/uksi/2014/355/37",
        ),
        (
            "uk:regulations/uksi/2014/355/37",
            "uk:regulations/Legislation.gov.uk/uksi/2014/355/Regulation/37",
        ),
        (BLOCK, f"{PAGE}/Block-1"),
    ],
)
def test_two_spellings_of_one_path_are_one_file(
    tmp_path, target, module, named, turned
):
    if turned:
        target, module = module, target
    key = f"{module}#input.{FACT}"
    assert referenced(tmp_path, key, target=target, named=named, **imported(module))


def test_the_same_path_in_another_country_is_another_file_only_by_name(tmp_path):
    other = "us:regulations/7-cfr/273/7"
    here = {"target": "us-az:regulations/7-cfr/273/7", **imported(other)}
    assert not referenced(tmp_path, f"{other}#input.{FACT}", **here)
    assert referenced(tmp_path, f"{other}#input.{FACT}", named=False, **here)


@pytest.mark.parametrize(
    "file",
    [
        "policies/out/runner/source/patch.yaml",
        "policies/out/runner/patch.yaml",
        "policies/out/policies/source/patch.yaml",
        "policies/out/patch.yaml",
        "policies/elsewhere/runner/policies/patch.yaml",
    ],
)
def test_a_folder_above_the_output_does_not_name_the_file(tmp_path, file):
    root = tmp_path / "policies"
    key = f"{BLOCK}#input.{FACT}"
    assert referenced(root, key, named=False, file=tmp_path / file)
    inside = root / "out/runner/policies/patch.yaml"
    assert not referenced(root, key, named=False, file=inside)


def test_a_name_that_the_validator_cannot_read_keeps_the_refusal(tmp_path):
    key = f"{BLOCK}#input.{FACT}"
    own = tmp_path / "out/runner/regulations/106-cmr/362/340.yaml"
    assert referenced(tmp_path, key, target="106-cmr/362/340", file=own)


# --- everything that is not such a reference counts as before ----------------


@pytest.mark.parametrize(
    "text",
    [
        FACT,
        f"not {FACT}",
        f"{BLOCK}#{FACT}",
        f"{BLOCK}#{FACT}.input.other",
        f"{BLOCK}#input.other and {FACT}",
        f"Set {BLOCK}#input.{FACT} in a test.",
        f"{BLOCK}#input.{FACT},{PAGE}#input.{FACT}",
        f"{BLOCK}, or {PAGE}#input.{FACT}",
        f"{BLOCK},{PAGE}#input.{FACT}",
        f"{BLOCK}#input.x#input.{FACT}",
        f"{BLOCK}.yaml#input.{FACT}",
        f"'{BLOCK}#input.{FACT}'",
        f"{BLOCK} or {FACT}",
        f"{BLOCK},{FACT}",
    ],
)
@pytest.mark.parametrize("shape", ["flat", "output", "value"])
def test_a_bare_name_or_a_longer_text_counts_as_before(tmp_path, text, shape):
    assert referenced(tmp_path, text, shape=shape)


# --- a removed name that stands only in a path -------------------------------

NAMED_ALIKE = "us:policies/benefits/eligible_adult"


def removed_name_counts(tmp_path: Path, key: str, *imports: str, **more) -> bool:
    text = rulespec(
        rule("is_counted", "eligible_adult and other"),
        rule("member", 1, kind="data_relation"),
    )
    return referenced(
        tmp_path,
        key,
        files={NAMED_ALIKE: text},
        imports=imports or (f"{NAMED_ALIKE}#is_counted",),
        removed="eligible_adult",
        **{"target": "us:policies/benefits/adults", **more},
    )


@pytest.mark.parametrize(
    "shape, name",
    [
        ("flat", "input.eligible_adult"),
        ("flat", "input.other"),
        ("flat", "is_counted.input.other"),
        ("flat", "relation.member"),
        ("table row", "input.eligible_adult"),
        ("output", "is_counted"),
    ],
)
def test_the_path_of_an_imported_file_names_no_input(tmp_path, shape, name):
    assert not removed_name_counts(tmp_path, f"{NAMED_ALIKE}#{name}", shape=shape)
    assert not removed_name_counts(tmp_path, "x", NAMED_ALIKE)


def test_an_import_of_a_rule_with_the_removed_name_counts(tmp_path):
    assert removed_name_counts(tmp_path, "x", f"{NAMED_ALIKE}#eligible_adult")
    assert removed_name_counts(tmp_path, "x", "us:policies/other#eligible_adult")


@pytest.mark.parametrize("name", ["input.missing", "relation.missing"])
def test_a_path_alone_counts_in_a_test_key_that_names_nothing(tmp_path, name):
    assert removed_name_counts(tmp_path, f"{NAMED_ALIKE}#{name}")


def test_the_path_of_the_repaired_file_names_no_input_either(tmp_path):
    own = {"imports": (), "removed": "eligible_adult", "target": NAMED_ALIKE}
    for shape, name in (("flat", "input.other"), ("output", "is_counted")):
        assert not referenced(tmp_path, f"{NAMED_ALIKE}#{name}", shape=shape, **own)
    assert referenced(tmp_path, f"{NAMED_ALIKE}#input.eligible_adult", **own)


# --- the whole overlay -------------------------------------------------------

DRAFT = f"""format: rulespec/v1
inputs:
- {{name: {FACT}, entity: Person, dtype: Boolean, period: Month}}
- {{name: person_is_minor, entity: Person, dtype: Boolean, period: Month}}
rules:
- name: person_counts
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  versions:
  - {{effective_from: '2026-01-01', formula: {FACT}}}
- name: minor_counts
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  versions:
  - {{effective_from: '2026-01-01', formula: person_counts and person_is_minor}}
- name: day_limit
  kind: parameter
  dtype: Integer
  versions:
  - {{effective_from: '2026-01-01', formula: 30}}
"""
REPAIR = f"""format: rulespec/v1
imports:
- {BLOCK}#person_counts
inputs:
- {{name: {FACT}, repair_remove: true}}
rules:
- {{name: person_counts, repair_remove: true}}
"""


def case(name: str, *modules: str, output: str = "minor_counts: holds") -> str:
    facts = "".join(f"    {module}#input.{FACT}: true\n" for module in modules)
    return (
        f"- name: {name}\n  period: 2026-01\n  input:\n{facts}"
        f"    {PAGE}#input.person_is_minor: true\n"
        f"  output:\n    {PAGE}#{output}\n"
    )


def overlay(
    tmp_path,
    tests: str,
    *,
    repair: str = REPAIR,
    target: str | None = PAGE,
    imported_rule: dict | None = None,
):
    module = rulespec(imported_rule or rule("person_counts", FACT))
    file = tmp_path / "runner" / "regulations" / "106-cmr" / "362" / "340.yaml"
    file.parent.mkdir(parents=True)
    file.write_text(repair, encoding="utf-8")
    companion = file.with_name("340.test.yaml")
    companion.write_text(tests, encoding="utf-8")
    repairs = evals._recorded_retry_candidate_overlay(
        file,
        artifact_root=tmp_path,
        candidate=evals.ValidationRetryCandidate(DRAFT, case("first", PAGE)),
        target_ref_prefix=target,
        policy_repo_path=checkout_of(tmp_path, {BLOCK: module}),
    )
    return (
        repairs,
        yaml.safe_load(file.read_text()),
        yaml.safe_load(companion.read_text()),
    )


@pytest.mark.parametrize("output", ["minor_counts: holds", "day_limit: 30"])
@pytest.mark.parametrize("target", [PAGE, None])
def test_a_repair_that_imports_the_rules_of_another_file_is_kept(
    tmp_path, target, output
):
    tests = case("first", BLOCK, output=output)
    repairs, module, tests = overlay(tmp_path, tests, target=target)
    assert f"removed_input:{FACT}" in repairs
    assert module["imports"] == [f"{BLOCK}#person_counts"]
    assert [item["name"] for item in module["inputs"]] == ["person_is_minor"]
    assert [item["name"] for item in module["rules"]] == ["minor_counts", "day_limit"]
    # No test is left that sets an input which the file no longer has.
    declared = {f"{PAGE}#input.{item['name']}" for item in module["inputs"]}
    keys = {key for test in tests for key in test["input"]}
    assert {key for key in keys if key.startswith(f"{PAGE}#")} <= declared
    assert f"{BLOCK}#input.{FACT}" in keys


@pytest.mark.parametrize(
    "tests",
    [
        case("first", PAGE),
        case("first", BLOCK, PAGE),
        case("first", BLOCK) + case("second", PAGE),
        case("first", BLOCK, "regulations/106-cmr/362/340"),
        # The answer leaves the old case out, so the overlay restores it.
        case("second", BLOCK),
        # No engine run would tell that a key of a test of one amount is wrong.
        case("first", f"{PAGE}/block-2", output="day_limit: 30"),
        case("first", "us:statutes/26/63", output="day_limit: 30"),
    ],
)
@pytest.mark.parametrize("target", [PAGE, None])
def test_a_test_that_still_sets_the_removed_fact_refuses_the_repair(
    tmp_path, tests, target
):
    with pytest.raises(ValueError, match=f"remain referenced: `{FACT}`"):
        overlay(tmp_path, tests, target=target)


def test_an_import_whose_rule_no_longer_reads_the_fact_refuses_the_repair(tmp_path):
    tests = case("first", BLOCK, output="day_limit: 30")
    with pytest.raises(ValueError, match=f"remain referenced: `{FACT}`"):
        overlay(tmp_path, tests, imported_rule=rule("person_counts", "other"))


def test_a_formula_that_still_reads_the_removed_fact_refuses_the_repair(tmp_path):
    repair = REPAIR.replace("- {name: person_counts, repair_remove: true}\n", "")
    repair = repair.replace("rules:\n", "rules: []\n")
    with pytest.raises(ValueError, match=f"remain referenced: `{FACT}`"):
        overlay(tmp_path, case("first", BLOCK), repair=repair)


def test_a_run_gives_the_overlay_its_checkout(tmp_path, capsys):
    page = "us-ca:regulations/mpp/63-503"
    block = f"{page}/block-1"

    def here(text: str) -> str:
        return text.replace(PAGE, page)

    release = _bind_corpus(tmp_path)
    answer = (
        f"=== FILE: 63-503.yaml ===\n{here(REPAIR)}\n"
        f"=== FILE: 63-503.test.yaml ===\n{here(case('first', BLOCK))}"
    )
    module = rulespec(rule("person_counts", FACT))
    with (
        patch.object(
            evals,
            "prepare_eval_workspace",
            return_value=_make_workspace(tmp_path / "out/_eval_workspaces/w"),
        ),
        patch.object(
            evals,
            "_run_prompt_eval",
            return_value=evals.EvalPromptResponse(text=answer, duration_ms=1),
        ),
        patch.object(evals, "evaluate_artifact", return_value=None),
        patch.object(evals, "_hydrate_eval_root"),
    ):
        result = evals._run_single_eval(
            citation="us-ca/regulation/mpp/63-503",
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            policy_path=checkout_of(tmp_path, {block: module}, page),
            runtime_axiom_rules_path=tmp_path,
            corpus_release=release,
            mode="cold",
            extra_context_paths=[],
            include_tests=True,
            validation_retry_candidate=evals.ValidationRetryCandidate(
                here(DRAFT), here(case("first", PAGE))
            ),
        )
    assert f"removed_input:{FACT}" in capsys.readouterr().out
    kept = yaml.safe_load(Path(result.output_file).read_text())
    assert kept["imports"] == [f"{block}#person_counts"]
    assert [item["name"] for item in kept["inputs"]] == ["person_is_minor"]
