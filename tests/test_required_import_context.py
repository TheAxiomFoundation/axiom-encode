"""Required imports must be visible before generation starts."""

import json
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode.harness import context_budget as cb
from axiom_encode.harness import evals
from tests import test_evals
from tests.test_evals import _canonical_rulespec_content_root


def test_required_import_precedes_optional_files_and_leaves_room_for_fixed_ones():
    p = cb.ContextPriority
    decisions = cb.plan_context_budget(
        [
            cb.ContextBudgetEntry(10, priority)
            for priority in (p.CITED, p.REQUIRED_IMPORT, p.REQUIRED_IMPORT, p.FIXED)
        ],
        interface_chars=lambda index: 5 if index < 3 else None,
        max_total_chars=25,
    )
    assert [d.action for d in decisions] == ["dropped", "full", "interface", "full"]


def test_no_required_import_is_lost_while_every_smallest_form_fits():
    rng = random.Random(2899)
    p = cb.ContextPriority
    tight = 0
    for _ in range(3000):
        entries = [
            cb.ContextBudgetEntry(
                rng.randint(1, 60),
                rng.choice([p.REQUIRED_IMPORT] * 3 + [p.FIXED, p.CITED]),
            )
            for _ in range(rng.randint(2, 8))
        ]
        views = [rng.choice([None, rng.randint(1, 70)]) for _ in entries]
        cap = 40
        budget = rng.randint(20, 200)
        needed = 0
        for entry, view in zip(entries, views):
            if entry.priority == p.FIXED:
                needed += entry.chars
            elif entry.priority == p.REQUIRED_IMPORT:
                whole = entry.chars if entry.chars <= cap else None
                forms = [size for size in (whole, view) if size is not None]
                needed += min(forms) if forms else budget + 1
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=views.__getitem__,
            max_total_chars=budget,
            max_full_module_chars=cap,
        )
        kept = sum(
            entry.chars if decision.action == "full" else decision.interface_chars or 0
            for entry, decision in zip(entries, decisions)
            if decision.action != "dropped"
        )
        if needed <= budget:
            tight += any(d.action == "interface" for d in decisions)
            assert kept <= budget
            assert all(
                decision.action != "dropped"
                for entry, decision in zip(entries, decisions)
                if entry.priority == p.REQUIRED_IMPORT
            )
    assert tight > 300


RULES = "rules:\n" + "".join(
    f"  - name: toy_rule_with_a_long_name_{n}\n" for n in range(135)
)


def test_every_required_import_is_shown_when_their_views_fit(context):
    """The runs that the first version stopped, though main could prepare them."""

    module, prepare = context
    for count, size in ((5, 61000), (16, 63000)):
        imports = [module(i, size) for i in range(2, 2 + count)]
        for path in imports:
            text = RULES + "#"
            path.write_text(text + "x" * (size - len(text)))
        workspace = prepare(module(1, 75000), required_import_paths=imports)
        manifest = json.loads(workspace.manifest_file.read_text())
        shown = [f for f in manifest["context_files"] if f.get("required_import")]
        assert {f["source_path"] for f in shown} == set(map(str, imports))
        assert {f["kind"] for f in shown} > {cb.CONTEXT_INTERFACE_KIND}
        budget = manifest["context_budget"]
        assert (
            budget["kept_chars"]
            + budget["required_input_chars"]
            + budget["manifest_chars"]
            <= budget["max_total_chars"]
        )


def test_a_canonical_concept_stays_whole_when_it_is_also_required(context):
    """A file that is kept in any case isn't cut because it is also required."""

    module, prepare = context
    concept, other = module(2, 70000), module(3)

    def item(*, resolved_concept, workspace_root, **_):
        path, root = resolved_concept, workspace_root
        target = root / "context/statutes/99/2.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(path.read_text())
        return evals.EvalContextFile(
            source_path=str(path.resolve()),
            workspace_path="context/statutes/99/2.yaml",
            import_path="us:statutes/99/2",
            kind="canonical_concept",
        )

    with (
        patch.object(
            evals, "resolve_canonical_concepts_from_text", return_value=[concept]
        ),
        patch.object(
            evals,
            "_materialize_resolved_canonical_concept",
            side_effect=item,
        ),
        patch.object(
            evals,
            "_materialize_resolved_canonical_concept_companion_test",
            return_value=None,
        ),
    ):
        workspace = prepare(required_import_paths=[concept, other])
    files = json.loads(workspace.manifest_file.read_text())["context_files"]
    shown = [f for f in files if f["source_path"] == str(concept)]
    assert shown and all(f["required_import"] for f in shown)
    assert cb.CONTEXT_INTERFACE_KIND not in {f["kind"] for f in shown}


@pytest.fixture
def context(tmp_path):
    root = _canonical_rulespec_content_root(tmp_path, "us")
    folder = root / "statutes/99"
    folder.mkdir(parents=True)

    def module(name, padding=0):
        path = folder / f"{name}.yaml"
        path.write_text(f"rules:\n  - name: toy_{name}\n#" + "x" * padding)
        return path

    def prepare(*optional, **kwargs):
        return evals.prepare_eval_workspace(
            citation="us/statute/99/1",
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            axiom_rules_path=root,
            target_relative_output=folder.relative_to(root) / "1.yaml",
            extra_context_paths=list(optional),
            **{
                "mode": "repo-augmented",
                "source_text": "A made-up example.",
                **kwargs,
            },
        )

    return module, prepare


def test_required_import_first_and_marked_even_when_everything_fits(context):
    module, prepare = context
    target, optional, required = module(1), module(2), module(3)
    workspace = prepare(target, optional, required, required_import_paths=[required])
    manifest = json.loads(workspace.manifest_file.read_text())
    files = manifest["context_files"]
    assert workspace.context_files[0].source_path == str(required)
    assert [f["source_path"] for f in files if f.get("required_import")] == [
        str(required)
    ]
    assert files[0]["required_import"] is True
    assert len(files) == 3


def test_a_state_unit_gets_the_module_of_its_country_as_a_required_import(tmp_path):
    country = _canonical_rulespec_content_root(tmp_path, "us")
    required = country / "regulations/7-cfr/273/10/e/1.yaml"
    required.parent.mkdir(parents=True)
    required.write_text("rules:\n  - name: toy_amount\n")
    state = country.parent / "us-az"
    neighbour = state / "policies/des/block-3.yaml"
    neighbour.parent.mkdir(parents=True)
    neighbour.write_text("rules:\n  - name: toy_neighbour\n")
    workspace = evals.prepare_eval_workspace(
        citation="us-az/manual/des/block-4",
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=tmp_path / "out",
        axiom_rules_path=state,
        mode="repo-augmented",
        source_text="A made-up example.",
        target_relative_output=Path("policies/des/block-4.yaml"),
        required_import_paths=[required],
    )
    first, *others = json.loads(workspace.manifest_file.read_text())["context_files"]
    assert first["source_path"] == str(required)
    assert first["import_path"] == "us:regulations/7-cfr/273/10/e/1"
    assert first["required_import"] is True
    assert [item["import_path"] for item in others] == ["us-az:policies/des/block-3"]


@pytest.mark.parametrize(
    ("required_by", "brought"),
    [
        # A State module brings the federal module that it imports, as an
        # ordinary context file: the unit need not import that one.
        ("us-az", [("us:regulations/7-cfr/273/10/e/1", None)]),
        # A federal module for a State unit comes without its own imports.
        ("us", []),
    ],
)
def test_what_a_required_import_brings_of_its_own_imports(
    tmp_path, required_by, brought
):

    country = _canonical_rulespec_content_root(tmp_path, "us")
    state = country.parent / "us-az"
    state.mkdir()
    required = country.parent / required_by / "policies/a/required.yaml"
    imported = country / "regulations/7-cfr/273/10/e/1.yaml"
    for module in (required, imported):
        module.parent.mkdir(parents=True, exist_ok=True)
    required.write_text(
        "imports:\n  - us:regulations/7-cfr/273/10/e/1#toy_amount\n"
        "rules:\n  - name: toy_result\n"
    )
    imported.write_text("rules:\n  - name: toy_amount\n")
    workspace = evals.prepare_eval_workspace(
        citation="us-az/manual/des/block-4",
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=tmp_path / "out",
        axiom_rules_path=state,
        mode="repo-augmented",
        source_text="A made-up example.",
        target_relative_output=Path("policies/des/block-4.yaml"),
        required_import_paths=[required],
    )
    files = json.loads(workspace.manifest_file.read_text())["context_files"]
    assert [(item["import_path"], item.get("required_import")) for item in files] == [
        (f"{required_by}:policies/a/required", True),
        *brought,
    ]


def test_required_import_interface_precedes_large_target(context):
    module, prepare = context
    target = module(1, 75000)
    required = target.parent.parent / "100/2.yaml"
    required.parent.mkdir()
    required.write_text("rules:\n  - name: toy_2\n#" + "x" * 80000)
    workspace = prepare(target, required_import_paths=[required])
    manifest = json.loads(workspace.manifest_file.read_text())
    first, baseline = manifest["context_files"]
    assert baseline["kind"] == "existing_target"
    assert first["required_import"] is True
    assert first["kind"] == cb.CONTEXT_INTERFACE_KIND
    assert "toy_2" in (workspace.root / first["workspace_path"]).read_text()
    assert any(
        row["priority"] == "required_import"
        for row in manifest["context_budget"]["withheld"]
    )


def test_required_import_failure_lists_space_consumers(context):
    module, prepare = context
    imports = [module(i) for i in range(2, 6)]
    for path in imports:
        path.write_text("rules:\n  - name: " + "y" * 63000)
    blocked = module(6)
    blocked.write_text("rules:\n  - name: " + "y" * 15000)
    with pytest.raises(ValueError, match="required import") as exc:
        prepare(required_import_paths=[*imports, blocked])
    for detail in (
        "6.yaml",
        str(len(blocked.read_text())),
        "260000",
        "2.yaml",
        "context-manifest.json",
    ):
        assert detail in str(exc.value)


def test_missing_required_import_stops_workspace(context):
    module, prepare = context
    missing = module(2).with_name("missing.yaml")
    with pytest.raises(ValueError, match="missing.yaml"):
        prepare(required_import_paths=[missing])


def test_no_required_imports_match_base_workspace(context):
    module, prepare = context
    paths = [module(1), module(3), module(2)]
    # Captured from 500b712, with the temporary checkout path substituted.
    ordered = sorted(paths)
    baseline = {
        "citation": "us/statute/99/1",
        "context_files": [
            {
                "import_path": f"us:statutes/99/{path.stem}",
                "kind": "existing_target"
                if path.stem == "1"
                else "implementation_precedent",
                "label": None,
                "source_path": str(path),
                "workspace_path": f"context/statutes/99/{path.name}",
            }
            for path in ordered
        ],
        "mode": "repo-augmented",
        "policy_prefix": "us",
        "provision_metadata_file": None,
        "review_findings_files": [],
        "source_metadata": None,
        "source_metadata_file": None,
        "source_text_file": "source.txt",
    }
    for kwargs in ({}, {"required_import_paths": []}):
        workspace = prepare(*paths, **kwargs)
        assert [
            (item.source_path, (workspace.root / item.workspace_path).read_bytes())
            for item in workspace.context_files
        ] == [(str(path), path.read_bytes()) for path in ordered]
        assert workspace.manifest_file.read_text() == json.dumps(
            baseline, indent=2, sort_keys=True
        )


def test_target_yields_to_required_modules(context):
    module, prepare = context
    target = module(1, 75000)
    imports = [module(i, 61000) for i in range(2, 6)]
    workspace = prepare(target, required_import_paths=imports)
    files = json.loads(workspace.manifest_file.read_text())["context_files"]
    assert [f["source_path"] for f in files[:4]] == list(map(str, imports))
    assert files[-1]["kind"] == cb.CONTEXT_INTERFACE_KIND
    assert files[-1]["source_path"] == str(target)


TARGET_MODULE = """format: rulespec/v1
rules:
  - name: toy_total
    kind: derived
    entity: TaxUnit
    dtype: Money
    period: Year
    versions:
      - effective_from: '2024-01-01'
        formula: toy_received
"""


@pytest.mark.parametrize("target_fits", [True, False])
def test_abridged_target_keeps_its_contract_in_the_prompt(context, target_fits):
    module, prepare = context
    target = module(1)
    target.write_text(TARGET_MODULE + "#" + "x" * (75000 if not target_fits else 0))
    imports = [module(i, 61000) for i in range(2, 6)]
    workspace = prepare(
        target,
        required_import_paths=imports,
        source_text="The total under section 1 of this title applies.",
    )
    (item,) = [i for i in workspace.context_files if i.source_path == str(target)]
    assert item.kind == (
        "existing_target" if target_fits else cb.CONTEXT_INTERFACE_KIND
    )
    prompt = evals._build_eval_prompt(
        "us/statute/99/1",
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="1.yaml",
        target_ref_prefix="us:statutes/99/1",
        require_complete_source_unit=True,
    )
    assert "`us:statutes/99/1#toy_total` (kind=derived; entity=TaxUnit" in prompt
    assert "`us:statutes/99/1#input.toy_received`" in prompt
    # The section on cited sources names the target once, not its view as well.
    cited = "copied context target `us:statutes/99/1` exports"
    assert prompt.count(cited) == 1
    # The coverage index reads the real module.
    assert '{"baseline_name":"toy_total","candidate_name_present":null}' in prompt
    listing = next(
        line
        for line in prompt.splitlines()
        if line.startswith(f"- inspect `{item.workspace_path}`")
    )
    assert "import only the exact rule names" not in listing
    if not target_fits:
        assert "never import it" in listing
        view = (workspace.root / item.workspace_path).read_text()
        assert "never import it" in view
        assert "Import its outputs" not in view


def test_required_import_that_contains_the_unit_is_refused_with_the_reason(context):
    module, prepare = context
    parent = module(1).parent.with_suffix(".yaml")
    parent.write_text(
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        "    corpus_citation_path: us/statute/99\nrules:\n  - name: toy_2\n"
    )
    with pytest.raises(
        ValueError, match="99.yaml: its source `us/statute/99` contains"
    ):
        prepare(required_import_paths=[parent])


def test_abridged_target_supplied_as_the_baseline_is_not_listed_again(context):
    module, prepare = context
    target = module(1)
    target.write_text(TARGET_MODULE + "#" + "x" * 75000)
    workspace = prepare(
        target, required_import_paths=[module(i, 61000) for i in range(2, 6)]
    )
    (item,) = [i for i in workspace.context_files if i.source_path == str(target)]
    prompt = evals._build_eval_prompt(
        "us/statute/99/1",
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="1.yaml",
        target_ref_prefix="us:statutes/99/1",
        validation_retry_candidate=evals.ValidationRetryCandidate(
            rulespec=target.read_text(),
            tests=None,
            context_role="replacement_baseline",
        ),
    )
    assert f"- inspect `{item.workspace_path}`" not in prompt
    assert "`us:statutes/99/1#toy_total` (kind=derived" not in prompt


def test_required_import_needs_context(context):
    module, prepare = context
    with pytest.raises(ValueError, match="need repo-augmented context"):
        prepare(required_import_paths=[module(2)], mode="cold")


def test_failure_names_the_review_findings_that_took_the_space(context, tmp_path):
    module, prepare = context
    findings = tmp_path / "findings.md"
    findings.write_text("f" * 250000)
    with pytest.raises(ValueError, match=r"review-findings/\S+ \(250000 chars\)"):
        prepare(required_import_paths=[module(2)], review_findings_paths=[findings])


def test_fixed_files_take_their_room_before_a_required_import(tmp_path):
    def plan(**sizes):
        items = []
        for name, size in sizes.items():
            path = tmp_path / f"context/{name}.yaml"
            path.parent.mkdir(exist_ok=True)
            path.write_text("rules: []\n#" + "x" * size)
            items.append(
                evals.EvalContextFile(
                    source_path=str(path),
                    workspace_path=f"context/{name}.yaml",
                    import_path=f"us:statutes/99/{name}",
                    kind="implementation_precedent",
                )
            )
        visible, _, record = evals._enforce_eval_context_budget(
            workspace_root=tmp_path,
            withheld_root=tmp_path / "withheld",
            context_files=items,
            context_priorities=[
                (cb.ContextPriority.REQUIRED_IMPORT, None),
                (cb.ContextPriority.FIXED, None),
            ],
            citation="us/statute/99/1",
            source_text="A made-up example.",
            required_input_chars=150000,
        )
        return [item.kind for item in visible], record

    kinds, record = plan(required=60000, fixed=60000)
    assert kinds == [cb.CONTEXT_INTERFACE_KIND, "implementation_precedent"]
    # The import is a view, so nothing is over the budget.
    assert "fixed_over_budget" not in record
    # The fixed file is named when it leaves no room.
    with pytest.raises(ValueError, match=r"context/fixed.yaml \(120011 chars\)"):
        plan(required=60000, fixed=120000)


class _Stop(Exception):
    pass


def test_model_eval_hands_the_required_imports_to_the_workspace(tmp_path):
    release, unit = test_evals._write_test_source_unit(
        tmp_path, "A made-up example.", citation_path="us/statute/99/1"
    )
    required = tmp_path / "2.yaml"
    with (
        patch.object(evals, "resolve_corpus_source_unit", return_value=unit),
        patch.object(evals, "prepare_eval_workspace", side_effect=_Stop) as prepare,
        pytest.raises(_Stop),
    ):
        evals.run_model_eval(
            citations=["us/statute/99/1"],
            runner_specs=["codex:model-a"],
            output_root=tmp_path / "out",
            policy_path=_canonical_rulespec_content_root(tmp_path, "us"),
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=release,
            required_import_paths=(required,),
        )
    assert prepare.call_args.kwargs["required_import_paths"] == (required,)
