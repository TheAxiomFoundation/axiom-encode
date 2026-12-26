"""A repair may remove a fact that an imported file has under the same name.

Every module and test here is made up.
"""

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals

FACT = "person_joined_new_household"
PAGE = "us-ma:regulations/106-cmr/362/340"
BLOCK = f"{PAGE}/block-1"


def referenced(
    text: str,
    *,
    target: str | None = PAGE,
    file: str = "out/runner/regulations/106-cmr/362/340.yaml",
    computed: tuple[str, ...] = (),
) -> bool:
    """Whether a companion test that sets ``text`` keeps the removal refused."""
    found = evals._repair_overlay_removed_input_references(
        [[{"name": "t", "input": {text: True}}]],
        [FACT],
        rulespec_file=Path(file),
        target_ref_prefix=target,
        computed_rule_names=set(computed),
    )
    assert found in ([], [FACT])
    return found == [FACT]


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
def test_a_fact_of_the_repaired_file_counts_in_every_spelling(module, computed):
    assert referenced(f"{module}#input.{FACT}", computed=computed)
    # Without the canonical name of the file its path decides.
    assert referenced(f"{module}#input.{FACT}", target=None, computed=computed)


@pytest.mark.parametrize(
    "target, module",
    [
        ("us:statutes/26/63", "us:statute/26/63"),
        ("us:statutes/26/63", "statutes/26/63"),
        ("us:statutes/7/2014/e/6/A", "us:statutes/7/2014/e/6/a"),
        ("us:regulations/7-cfr/273/7", "us:regulations/7/273/7"),
        ("us:policies/usda/notice", "us:guidance/usda/notice"),
        ("us-la:statutes/47/294", "us-la:statutes/47:294"),
        ("us-xx:policies/manual/63-503/132", "us-xx:policies/manual/63-503.132"),
        (
            "uk:regulations/uksi/2013/376/36",
            "uk:regulations/uksi/2013/376/regulation/36",
        ),
        (BLOCK, BLOCK),
        (BLOCK, f"{BLOCK}.yaml"),
    ],
)
def test_the_corpus_form_of_the_path_is_the_file_too(target, module):
    file = f"out/runner/{target.partition(':')[2]}.yaml"
    for prefix in (target, None):
        assert referenced(f"{module}#input.{FACT}", target=prefix, file=file)


# --- another file ------------------------------------------------------------


@pytest.mark.parametrize(
    "target, module",
    [
        (PAGE, BLOCK),
        (PAGE, f"{BLOCK}.yaml"),
        (BLOCK, PAGE),
        (BLOCK, f"{PAGE}/block-10"),
        (PAGE, "us-ma:regulations/106-cmr/362/34"),
        (PAGE, "us-ma:policies/106-cmr/362/340"),
        (PAGE, "us:regulations/7-cfr/273/1"),
        ("us:statutes/26/63", "us:statutes/26/63/c"),
    ],
)
@pytest.mark.parametrize("computed", [(), (FACT,)])
def test_a_fact_of_another_file_does_not_count(target, module, computed):
    file = f"out/runner/{target.partition(':')[2]}.yaml"
    for prefix in (target, None):
        assert not referenced(
            f"{module}#input.{FACT}", target=prefix, file=file, computed=computed
        )


def test_the_same_path_in_another_country_is_another_file_only_by_name():
    other = f"us:regulations/7-cfr/273/7#input.{FACT}"
    file = "out/runner/regulations/7-cfr/273/7.yaml"
    assert not referenced(other, target="us-az:regulations/7-cfr/273/7", file=file)
    assert referenced(other, target=None, file=file)


@pytest.mark.parametrize(
    "target, file",
    [
        (None, "out/runner/patch.yaml"),
        (None, "out/runner/source/106-cmr/362/340.yaml"),
        ("106-cmr/362/340", "out/runner/regulations/106-cmr/362/340.yaml"),
    ],
)
def test_a_file_without_a_known_name_keeps_the_refusal(target, file):
    assert referenced(f"{BLOCK}#input.{FACT}", target=target, file=file)


# --- everything that is not such a reference counts as before ----------------


@pytest.mark.parametrize(
    "text",
    [
        FACT,
        f"not {FACT}",
        f"{BLOCK}#{FACT}",
        f"{BLOCK}#some_rule.input.{FACT}",
        f"{BLOCK}#input.other and {FACT}",
        f"Set {BLOCK}#input.{FACT} in a test.",
        f"{BLOCK}#input.{FACT},{PAGE}#input.{FACT}",
        f"{BLOCK}, or {PAGE}#input.{FACT}",
        f"{BLOCK},{PAGE}#input.{FACT}",
        f"{BLOCK}#input.x#input.{FACT}",
    ],
)
def test_a_bare_name_or_a_longer_text_counts_as_before(text):
    assert referenced(text)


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
"""
REPAIR = f"""format: rulespec/v1
imports:
- {BLOCK}#person_counts
inputs:
- {{name: {FACT}, repair_remove: true}}
rules:
- {{name: person_counts, repair_remove: true}}
"""


def case(name: str, *modules: str) -> str:
    facts = "".join(f"    {module}#input.{FACT}: true\n" for module in modules)
    return (
        f"- name: {name}\n  period: 2026-01\n  input:\n{facts}"
        f"    {PAGE}#input.person_is_minor: true\n"
        f"  output:\n    {PAGE}#minor_counts: holds\n"
    )


def overlay(tmp_path, tests: str, *, repair: str = REPAIR, target: str | None = PAGE):
    file = tmp_path / "runner" / "regulations" / "106-cmr" / "362" / "340.yaml"
    file.parent.mkdir(parents=True)
    file.write_text(repair, encoding="utf-8")
    companion = file.with_name("340.test.yaml")
    companion.write_text(tests, encoding="utf-8")
    repairs = evals._overlay_validation_retry_candidate(
        file,
        artifact_root=tmp_path,
        candidate=evals.ValidationRetryCandidate(DRAFT, case("first", PAGE)),
        target_ref_prefix=target,
    )
    return (
        repairs,
        yaml.safe_load(file.read_text()),
        yaml.safe_load(companion.read_text()),
    )


@pytest.mark.parametrize("target", [PAGE, None])
def test_a_repair_that_imports_the_rules_of_another_file_is_kept(tmp_path, target):
    repairs, module, tests = overlay(tmp_path, case("first", BLOCK), target=target)
    assert f"removed_input:{FACT}" in repairs
    assert module["imports"] == [f"{BLOCK}#person_counts"]
    assert [item["name"] for item in module["inputs"]] == ["person_is_minor"]
    assert [item["name"] for item in module["rules"]] == ["minor_counts"]
    # No test is left that sets a fact which the file no longer has.
    declared = {f"{PAGE}#input.{item['name']}" for item in module["inputs"]}
    keys = {key for test in tests for key in test["input"]}
    assert {key for key in keys if key.startswith(f"{PAGE}#")} <= declared
    assert f"{BLOCK}#input.{FACT}" in keys


def test_the_overlay_knows_the_country_of_its_file(tmp_path):
    federal = case("first", "us:regulations/106-cmr/362/340")
    repairs, _module, _tests = overlay(tmp_path / "named", federal)
    assert f"removed_input:{FACT}" in repairs
    with pytest.raises(ValueError, match="remain referenced"):
        overlay(tmp_path / "unnamed", federal, target=None)


@pytest.mark.parametrize(
    "tests",
    [
        case("first", PAGE),
        case("first", BLOCK, PAGE),
        case("first", BLOCK) + case("second", PAGE),
        case("first", BLOCK, "regulations/106-cmr/362/340"),
        # The answer leaves the old case out, so the overlay restores it.
        case("second", BLOCK),
    ],
)
@pytest.mark.parametrize("target", [PAGE, None])
def test_a_test_that_still_sets_the_removed_fact_refuses_the_repair(
    tmp_path, tests, target
):
    with pytest.raises(ValueError, match=f"remain referenced: `{FACT}`"):
        overlay(tmp_path, tests, target=target)


def test_a_formula_that_still_reads_the_removed_fact_refuses_the_repair(tmp_path):
    repair = REPAIR.replace("- {name: person_counts, repair_remove: true}\n", "")
    repair = repair.replace("rules:\n", "rules: []\n")
    with pytest.raises(ValueError, match=f"remain referenced: `{FACT}`"):
        overlay(tmp_path, case("first", BLOCK), repair=repair)
