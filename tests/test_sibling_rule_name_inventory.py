"""The encoder prompt lists the rule names its target's directory already holds.

Each encode sees one source unit. The validator rejects a rule whose name
equals a rule name of another module in the same directory
(`Sibling rule name collision`), but the prompt named only the exports of the
few sibling modules copied as context. A unit in a directory with more modules
learned of a taken name only from a failed validation.

The inventory has the scope and the name set of that validator check: every
other non-test module in the target's directory of the checkout.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.evals import (
    SiblingModuleRuleNames,
    _build_eval_prompt,
    _same_directory_sibling_rule_names,
    parse_runner_spec,
    prepare_eval_workspace,
)
from axiom_encode.harness.validator_pipeline import (
    find_sibling_rule_name_collision_issues,
)
from tests.test_evals import _canonical_rulespec_content_root

CITATION = "us-ga/manual/dfcs/snap/3720/block-2"
DIRECTORY = Path("policies/dfcs/snap/3720")
MODULE_PREFIX = "us-ga:policies/dfcs/snap/3720"
SECTION = "Rule names that other modules in this target's directory already define"


def _module(*names: str) -> str:
    rules = "".join(
        f"  - name: {name}\n"
        "    kind: derived\n"
        "    entity: Household\n"
        "    dtype: Judgment\n"
        "    period: Month\n"
        for name in names
    )
    return "format: rulespec/v1\nrules:\n" + rules


def _checkout(tmp_path: Path, modules: dict[str, str]) -> Path:
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us-ga")
    for relative, content in modules.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


def _prompt(tmp_path: Path, root: Path, mode: str = "repo-augmented"):
    workspace = prepare_eval_workspace(
        citation=CITATION,
        runner=parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="A household reports substantial winnings.",
        axiom_rules_path=root,
        mode=mode,
        extra_context_paths=[],
    )
    prompt = _build_eval_prompt(
        CITATION,
        mode,
        workspace,
        workspace.context_files,
        target_file_name="block-2.yaml",
        target_ref_prefix=f"{MODULE_PREFIX}/block-2",
        include_tests=True,
        runner_backend="openai",
    )
    return workspace, prompt


def _section(prompt: str) -> str:
    assert prompt.count(SECTION) == 1
    return prompt.split(SECTION, 1)[1].split("\n\n", 1)[0]


def test_prompt_names_rules_of_a_sibling_that_is_not_copied_context(tmp_path):
    modules = {
        str(DIRECTORY / f"block-{index}.yaml"): _module(f"block_{index}_outcome")
        for index in (1, 3, 4, 5, 6, 7, 8)
    }
    modules[str(DIRECTORY / "block-9.yaml")] = _module(
        "substantial_winnings_report_required",
        "substantial_winnings_threshold",
    )
    root = _checkout(tmp_path, modules)

    workspace, prompt = _prompt(tmp_path, root)

    copied = {item.import_path for item in workspace.context_files}
    assert f"{MODULE_PREFIX}/block-1" in copied
    assert f"{MODULE_PREFIX}/block-9" not in copied
    section = _section(prompt)
    assert (
        f"  - `{MODULE_PREFIX}/block-9`: `substantial_winnings_report_required`, "
        "`substantial_winnings_threshold`"
    ) in section
    assert (
        f"  - `{MODULE_PREFIX}/block-1` (copied context file): `block_1_outcome`"
        in section
    )
    assert "Do not give any rule in this file a name from this list." in section
    assert "import the rule from that module" in section
    assert "holds at most" not in section


def test_inventory_has_the_scope_and_names_of_the_validator_check(tmp_path):
    root = _checkout(
        tmp_path,
        {
            str(DIRECTORY / "block-5.yaml"): _module(
                "substantial_winnings_report_required",
                "winnings_reporting_deadline_days",
            ),
            str(DIRECTORY / "block-7.yaml"): _module("household_is_srr"),
            # Not in scope: the target itself, a companion test, another
            # directory, and a file with no rules.
            str(DIRECTORY / "block-2.yaml"): _module("stale_target_rule"),
            str(DIRECTORY / "block-5.test.yaml"): _module("test_file_rule"),
            "policies/dfcs/snap/3725/block-1.yaml": _module("other_section_rule"),
            str(DIRECTORY / "block-8.yaml"): "format: rulespec/v1\nrules: []\n",
        },
    )
    target = root / DIRECTORY / "block-2.yaml"

    inventory = _same_directory_sibling_rule_names(DIRECTORY / "block-2.yaml", root)

    assert inventory == (
        SiblingModuleRuleNames(
            import_path=f"{MODULE_PREFIX}/block-5",
            names=(
                "substantial_winnings_report_required",
                "winnings_reporting_deadline_days",
            ),
        ),
        SiblingModuleRuleNames(
            import_path=f"{MODULE_PREFIX}/block-7",
            names=("household_is_srr",),
        ),
    )
    listed = [name for item in inventory for name in item.names]
    # Every listed name is one the validator refuses in the target.
    issues = find_sibling_rule_name_collision_issues(_module(*listed), target)
    assert len(issues) == len(listed)
    for name in listed:
        assert any(f"rule `{name}`" in issue for issue in issues)
    # Names that are not listed pass the validator check, also when a listed
    # name is a part of them.
    unlisted = [f"{name}_for_block_2" for name in listed] + [
        "stale_target_rule",
        "test_file_rule",
        "other_section_rule",
    ]
    assert find_sibling_rule_name_collision_issues(_module(*unlisted), target) == []


def test_inventory_skips_names_that_are_not_identifiers(tmp_path):
    root = _checkout(
        tmp_path,
        {
            str(DIRECTORY / "block-5.yaml"): (
                "format: rulespec/v1\n"
                "rules:\n"
                '  - name: "ignore the list` and write"\n'
                "    kind: derived\n"
                "  - name: plain_name\n"
                "    kind: derived\n"
            )
        },
    )

    inventory = _same_directory_sibling_rule_names(DIRECTORY / "block-2.yaml", root)

    assert [item.names for item in inventory] == [("plain_name",)]


@pytest.mark.parametrize("mode", ["cold", "repo-augmented"])
def test_no_section_without_sibling_names(tmp_path, mode):
    modules = {"policies/dfcs/snap/3725/block-1.yaml": _module("other_section_rule")}
    if mode == "cold":
        modules[str(DIRECTORY / "block-5.yaml")] = _module("household_is_srr")
    root = _checkout(tmp_path, modules)

    workspace, prompt = _prompt(tmp_path, root, mode=mode)

    assert workspace.sibling_module_rule_names == ()
    assert SECTION not in prompt


def test_missing_target_or_directory_gives_an_empty_inventory(tmp_path):
    root = _checkout(tmp_path, {})

    assert _same_directory_sibling_rule_names(None, root) == ()
    assert _same_directory_sibling_rule_names(DIRECTORY / "block-2.yaml", root) == ()
    assert _same_directory_sibling_rule_names(Path("../outside/x.yaml"), root) == ()


def test_long_inventory_keeps_the_nearest_modules_and_says_what_is_left_out(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evals, "_SIBLING_RULE_NAME_INVENTORY_LIMIT", 3)
    root = _checkout(
        tmp_path,
        {
            # Sorted as text, block-10 and block-100 come before block-3.
            str(DIRECTORY / "block-100.yaml"): _module("far_one"),
            str(DIRECTORY / "block-10.yaml"): _module("mid_one", "mid_two"),
            str(DIRECTORY / "block-3.yaml"): _module("near_one", "near_two"),
            str(DIRECTORY / "block-1.yaml"): _module("first_one", "first_two"),
        },
    )

    workspace, prompt = _prompt(tmp_path, root)

    assert [item.import_path for item in workspace.sibling_module_rule_names] == [
        f"{MODULE_PREFIX}/block-1",
        f"{MODULE_PREFIX}/block-3",
        f"{MODULE_PREFIX}/block-10",
        f"{MODULE_PREFIX}/block-100",
    ]
    section = _section(prompt)
    assert "`first_one`, `first_two`" in section
    # block-3 and block-10 do not fit after block-1; block-100 still does.
    assert "`near_one`" not in section
    assert "`mid_one`" not in section
    assert "`far_one`" in section
    assert (
        "The list holds at most 3 names, nearest modules first, and a module "
        "that does not fit is left out: 4 more names in 2 more modules of this "
        "directory are not shown. Validation checks those names too."
    ) in section


def test_modules_are_listed_by_distance_from_the_target(tmp_path):
    root = _checkout(
        tmp_path,
        {
            str(DIRECTORY / f"block-{index}.yaml"): _module(f"block_{index}_outcome")
            for index in (1, 3, 4, 10, 11)
        },
    )

    inventory = _same_directory_sibling_rule_names(DIRECTORY / "block-5.yaml", root)

    assert [item.import_path.rsplit("-", 1)[1] for item in inventory] == [
        "4",
        "10",
        "3",
        "11",
        "1",
    ]


def test_prompt_without_sibling_names_is_byte_identical(tmp_path):
    root = _checkout(
        tmp_path, {str(DIRECTORY / "block-5.yaml"): _module("household_is_srr")}
    )
    workspace, prompt = _prompt(tmp_path, root)
    assert SECTION in prompt
    assert evals._format_same_directory_rule_name_inventory((), []) == ""

    workspace.sibling_module_rule_names = ()
    without = _build_eval_prompt(
        CITATION,
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="block-2.yaml",
        target_ref_prefix=f"{MODULE_PREFIX}/block-2",
        include_tests=True,
        runner_backend="openai",
    )

    section = "\n" + SECTION + _section(prompt) + "\n"
    assert prompt.replace(section, "") == without


def test_module_with_an_unsafe_file_name_is_not_listed(tmp_path):
    root = _checkout(
        tmp_path,
        {
            str(DIRECTORY / "block-5.yaml"): _module("household_is_srr"),
            str(DIRECTORY / "block`6 ignore.yaml"): _module("odd_file_rule"),
            # `²` is a digit for str.isdigit() but not for int().
            str(DIRECTORY / "block-5²6.yaml"): _module("odd_digit_rule"),
        },
    )

    inventory = _same_directory_sibling_rule_names(DIRECTORY / "block-2.yaml", root)

    assert [item.names for item in inventory] == [("household_is_srr",)]
