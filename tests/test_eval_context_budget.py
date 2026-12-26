"""Total context budget for eval workspaces.

`_enforce_eval_context_budget` owns the final context set: every file that
enters the workspace as context counts against one total character budget
and one file count, whatever selector proposed it. When the budget binds,
files are kept by priority (existing target > cited modules > their direct
imports > same-directory precedents > everything else > companion tests); a
cited module too large to give in full is given in interface form; the
manifest records what the model did not see. Within the budget the workspace
is the one the selectors produced.
"""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import context_budget as cb
from axiom_encode.harness import evals
from tests.test_cfr_cited_section_context import tree as cfr_tree  # noqa: F401
from tests.test_evals import _canonical_rulespec_content_root

P = cb.ContextPriority


def _entries(*specs):
    return [cb.ContextBudgetEntry(*spec) for spec in specs]


def _no_interface(_index):
    return None


class TestPlan:
    def test_everything_fits_keeps_everything_in_full(self):
        entries = _entries(
            (10, P.FIXED),
            (10, P.CITED),
            (10, P.TEST, 1),
            (10, P.PRECEDENT),
            (10, P.OTHER),
        )
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=50,
            max_files=5,
            max_full_module_chars=10,
        )
        assert [d.action for d in decisions] == ["full"] * 5

    def test_priority_order_when_budget_binds(self):
        # Original order is the reverse of the priority order.
        entries = _entries(
            (10, P.TEST, 4),  # 0: test of the cited module
            (10, P.OTHER),  # 1
            (10, P.PRECEDENT),  # 2
            (10, P.DIRECT_IMPORT),  # 3
            (10, P.CITED),  # 4
            (10, P.FIXED),  # 5
        )
        for budget, kept in [
            (10, {5}),
            (20, {5, 4}),
            (30, {5, 4, 3}),
            (40, {5, 4, 3, 2}),
            (50, {5, 4, 3, 2, 1}),
            (60, {0, 1, 2, 3, 4, 5}),
        ]:
            decisions = cb.plan_context_budget(
                entries,
                interface_chars=_no_interface,
                max_total_chars=budget,
                max_files=10,
                max_full_module_chars=100,
            )
            assert {i for i, d in enumerate(decisions) if d.action == "full"} == kept

    def test_tests_follow_the_priority_of_their_modules(self):
        entries = _entries(
            (10, P.PRECEDENT),  # 0
            (10, P.CITED),  # 1
            (10, P.TEST, 0),  # 2: precedent's test
            (10, P.TEST, 1),  # 3: cited module's test
        )
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=30,
            max_files=10,
            max_full_module_chars=100,
        )
        assert [d.action for d in decisions] == ["full", "full", "dropped", "full"]
        assert decisions[2].reason == "total_chars_budget"

    def test_fixed_files_stay_over_the_budget(self):
        entries = _entries((90, P.FIXED), (90, P.FIXED), (5, P.CITED))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=100,
            max_files=10,
            max_full_module_chars=10,
        )
        assert [d.action for d in decisions] == ["full", "full", "dropped"]

    def test_oversized_cited_module_becomes_interface_and_its_test_is_dropped(
        self,
    ):
        entries = _entries((500, P.CITED), (40, P.TEST, 0), (20, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 30 if index == 0 else None,
            max_total_chars=1000,
            max_files=10,
            max_full_module_chars=100,
        )
        assert decisions[0] == cb.ContextBudgetDecision(
            "interface", "module_exceeds_full_text_cap", interface_chars=30
        )
        assert decisions[1] == cb.ContextBudgetDecision(
            "dropped", "module_not_in_full_context"
        )
        assert decisions[2].action == "full"

    def test_direct_import_gets_interface_but_precedent_is_dropped(self):
        entries = _entries((500, P.DIRECT_IMPORT), (500, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 30,
            max_total_chars=1000,
            max_files=10,
            max_full_module_chars=100,
        )
        assert decisions[0].action == "interface"
        assert decisions[1] == cb.ContextBudgetDecision(
            "dropped", "module_exceeds_full_text_cap"
        )

    def test_cited_module_that_misses_the_remaining_budget_becomes_interface(
        self,
    ):
        entries = _entries((80, P.FIXED), (50, P.CITED))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 15,
            max_total_chars=100,
            max_files=10,
            max_full_module_chars=100,
        )
        assert decisions[1] == cb.ContextBudgetDecision(
            "interface", "total_chars_budget", interface_chars=15
        )

    def test_interface_that_does_not_fit_is_dropped(self):
        entries = _entries((80, P.FIXED), (500, P.CITED))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 30,
            max_total_chars=100,
            max_files=10,
            max_full_module_chars=100,
        )
        assert decisions[1] == cb.ContextBudgetDecision(
            "dropped", "module_exceeds_full_text_cap; interface total_chars_budget"
        )

    def test_file_count_budget(self):
        entries = _entries((1, P.CITED), (1, P.CITED), (1, P.OTHER))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=1000,
            max_files=2,
            max_full_module_chars=100,
        )
        assert [d.action for d in decisions] == ["full", "full", "dropped"]
        assert decisions[2].reason == "file_count_budget"

    def test_budget_constants_are_the_documented_values(self):
        assert cb.MAX_EVAL_CONTEXT_TOTAL_CHARS == 260_000
        assert cb.MAX_EVAL_CONTEXT_FILES == 48
        assert cb.MAX_EVAL_CONTEXT_FULL_MODULE_CHARS == 64_000
        assert cb.CONTEXT_INTERFACE_FORMULA_CHARS == 300


def _rule(name: str, source: str, formula: str) -> dict:
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "source": source,
        "metadata": {"proof": {"atoms": [{"kind": "condition"}]}},
        "versions": [
            {"effective_from": "2020-01-01", "formula": "true"},
            {"effective_from": "2025-10-01", "formula": formula},
        ],
    }


def _big_module(rule_count: int = 60, formula_chars: int = 800) -> str:
    rules = [
        _rule(
            f"rule_{index:03d}",
            f"7 CFR 273.4(a)({index % 7 + 1})" if index else "7 CFR 273.4(c)(2)",
            " or ".join(f"fact_{index}_{n}" for n in range(formula_chars // 12)),
        )
        for index in range(rule_count)
    ]
    rules.append(
        {
            "name": "parameter_amount",
            "kind": "parameter",
            "dtype": "Money",
            "unit": "USD",
            "source": "7 CFR 273.4(b)",
            "versions": [{"effective_from": "2025-10-01", "value": 42}],
        }
    )
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "Citizenship and alien status.\nSecond line.",
                "source_verification": {
                    "corpus_citation_path": "us/regulation/7/273/4"
                },
                "deferred_outputs": [{"output": "us:regulations/7-cfr/273/4#later"}],
            },
            "rules": rules,
        },
        sort_keys=False,
    )


class TestInterfaceRendering:
    def test_round_trip_lists_every_rule_and_the_full_hash(self):
        text = _big_module()
        full_hash = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
        view = cb.render_context_module_interface(
            text, import_path="us:regulations/7-cfr/273/4", full_sha256=full_hash
        )
        assert view is not None
        assert len(view) < len(text)
        parsed = yaml.safe_load(view)
        names = [rule["name"] for rule in yaml.safe_load(text)["rules"]]
        assert [rule["name"] for rule in parsed["rules"]] == names
        assert parsed["interface_of"] == "us:regulations/7-cfr/273/4"
        assert parsed["full_module_sha256"] == full_hash
        assert parsed["full_module_chars"] == len(text)
        assert full_hash in view.splitlines()[4]
        assert parsed["module"]["deferred_outputs"] == [
            "us:regulations/7-cfr/273/4#later"
        ]
        first = parsed["rules"][0]
        assert {
            "kind": "derived",
            "entity": "Person",
            "dtype": "Judgment",
            "period": "Month",
            "source": "7 CFR 273.4(c)(2)",
            "versions": 2,
            "latest_effective_from": "2025-10-01",
        }.items() <= first.items()
        assert "metadata" not in first
        assert first["formula"].startswith("fact_0_0 or ")
        assert len(first["formula"]) < 300 + 40
        assert first["formula"].endswith("more characters]")
        parameter = parsed["rules"][-1]
        assert parameter["unit"] == "USD"
        # Plain scalars stay text, as the engine reads them.
        assert parameter["value_source_text"] == "value: '42'\n"

    def test_rules_cited_by_paragraph_come_first_with_full_formula(self):
        text = _big_module(rule_count=8)
        view = cb.render_context_module_interface(
            text,
            import_path="us:regulations/7-cfr/273/4",
            full_sha256="sha256:x",
            section_key=("273", "4"),
            referenced_fragment_paths=(("a", "3"),),
        )
        parsed = yaml.safe_load(view)
        source = {rule["name"]: rule for rule in yaml.safe_load(text)["rules"]}
        cited = [rule for rule in parsed["rules"] if rule.get("cited_by_this_unit")]
        assert [rule["name"] for rule in cited] == ["rule_002"]
        assert parsed["rules"][0]["name"] == "rule_002"
        assert (
            parsed["rules"][0]["formula"]
            == source["rule_002"]["versions"][-1]["formula"]
        )
        assert sorted(rule["name"] for rule in parsed["rules"]) == sorted(source)

    def test_section_citation_without_paragraph_marks_nothing(self):
        view = cb.render_context_module_interface(
            _big_module(rule_count=4),
            import_path="us:regulations/7-cfr/273/4",
            full_sha256="sha256:x",
            section_key=("273", "4"),
            referenced_fragment_paths=((),),
        )
        assert not any(
            rule.get("cited_by_this_unit") for rule in yaml.safe_load(view)["rules"]
        )

    def test_rendering_is_deterministic_and_rejects_non_modules(self):
        text = _big_module(rule_count=5)
        kwargs = {"import_path": "us:x", "full_sha256": "sha256:x"}
        assert cb.render_context_module_interface(
            text, **kwargs
        ) == cb.render_context_module_interface(text, **kwargs)
        assert cb.render_context_module_interface("- a\n", **kwargs) is None
        assert cb.render_context_module_interface("a: [", **kwargs) is None


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _small(name: str, imports: tuple[str, ...] = ()) -> str:
    block = "".join(f"  - {target}\n" for target in imports)
    return (
        "format: rulespec/v1\n" + (f"imports:\n{block}" if imports else "") + "rules:\n"
        f"  - name: {name}\n"
        "    kind: derived\n"
        "    entity: Person\n"
        "    dtype: Judgment\n"
        "    period: Month\n"
        "    versions:\n"
        "      - effective_from: '2014-01-01'\n"
        "        formula: true\n"
    )


UNIT = "us/regulation/7/273/1"
SOURCE = "Aliens and students as specified in §§ 273.4 and 273.5, respectively."


@pytest.fixture
def part_tree(tmp_path):
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
    part = root / "regulations" / "7-cfr" / "273"
    files = {
        "4": _write(
            part / "4.yaml",
            _big_module(rule_count=110).replace(
                "rules:\n", "imports:\n  - us:statutes/7/2012/j\nrules:\n", 1
            ),
        ),
        "4.test": _write(part / "4.test.yaml", "- name: t\n" + "#" * 90_000 + "\n"),
        "5": _write(part / "5.yaml", _small("student_rule")),
        "5.test": _write(part / "5.test.yaml", "[]\n"),
        "10": _write(part / "10.yaml", _small("p")),
        "j": _write(
            root / "statutes" / "7" / "2012" / "j.yaml",
            _small("j_rule_with_a_name_longer_than_the_precedent_rule"),
        ),
    }
    return root, files


def _prepare(root: Path, out: Path, source: str = SOURCE, citation: str = UNIT):
    return evals.prepare_eval_workspace(
        citation=citation,
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=out,
        source_text=source,
        axiom_rules_path=root,
        mode="repo-augmented",
        extra_context_paths=[],
    )


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class TestWorkspaceBudget:
    def test_oversized_cited_module_is_given_as_interface(self, part_tree, tmp_path):
        root, files = part_tree
        workspace = _prepare(root, tmp_path / "out")
        by_kind = {}
        for item in workspace.context_files:
            by_kind.setdefault(item.kind, []).append(item)
        (interface,) = by_kind[cb.CONTEXT_INTERFACE_KIND]
        assert (
            interface.workspace_path
            == "context-views/regulations/7-cfr/273/4.yaml/interface.txt"
        )
        assert interface.source_path == str(files["4"])
        assert interface.import_path == "us:regulations/7-cfr/273/4"
        # The model's workspace does not hold the full module or its test.
        assert not (workspace.root / "context/regulations/7-cfr/273/4.yaml").exists()
        assert not (
            workspace.root / "context/regulations/7-cfr/273/4.test.yaml"
        ).exists()
        view = (workspace.root / interface.workspace_path).read_text()
        real_hash = "sha256:" + hashlib.sha256(files["4"].read_bytes()).hexdigest()
        assert yaml.safe_load(view)["full_module_sha256"] == real_hash
        # The direct import of the cited module is still given in full.
        assert any(
            item.workspace_path == "context/statutes/7/2012/j.yaml"
            for item in workspace.context_files
        )

    def test_prompt_lists_the_hash_of_the_real_module(self, part_tree, tmp_path):
        root, files = part_tree
        workspace = _prepare(root, tmp_path / "out")
        (interface,) = [
            item
            for item in workspace.context_files
            if item.kind == cb.CONTEXT_INTERFACE_KIND
        ]
        listing = evals._format_context_file_listing(interface)
        real_hash = "sha256:" + hashlib.sha256(files["4"].read_bytes()).hexdigest()
        view_hash = (
            "sha256:"
            + hashlib.sha256(
                (workspace.root / interface.workspace_path).read_bytes()
            ).hexdigest()
        )
        assert f"context hash `{real_hash}`" in listing
        assert view_hash not in listing
        assert "abridged interface view" in listing
        assert "`us:regulations/7-cfr/273/4#rule_000`" in listing
        prompt = evals._build_eval_prompt(
            UNIT,
            "repo-augmented",
            workspace,
            workspace.context_files,
            "1.yaml",
            include_tests=True,
            runner_backend="codex",
        )
        assert listing in prompt

    def test_manifest_records_what_the_model_did_not_see(self, part_tree, tmp_path):
        root, files = part_tree
        workspace = _prepare(root, tmp_path / "out")
        manifest = json.loads(workspace.manifest_file.read_text())
        record = manifest["context_budget"]
        assert record["max_total_chars"] == cb.MAX_EVAL_CONTEXT_TOTAL_CHARS
        withheld = {item["workspace_path"]: item for item in record["withheld"]}
        module = withheld["context/regulations/7-cfr/273/4.yaml"]
        assert module["action"] == "interface"
        assert module["priority"] == "cited"
        assert module["reason"] == "module_exceeds_full_text_cap"
        assert module["chars"] == len(files["4"].read_text())
        assert module["sha256"] == (
            "sha256:" + hashlib.sha256(files["4"].read_bytes()).hexdigest()
        )
        assert module["interface_path"] == (
            "context-views/regulations/7-cfr/273/4.yaml/interface.txt"
        )
        test = withheld["context/regulations/7-cfr/273/4.test.yaml"]
        assert test["action"] == "dropped"
        assert test["reason"] == "module_not_in_full_context"
        listed = {item["workspace_path"] for item in manifest["context_files"]}
        assert not listed & set(withheld) - {module["interface_path"]}
        assert record["kept_chars"] <= cb.MAX_EVAL_CONTEXT_TOTAL_CHARS
        assert record["candidate_chars"] > record["kept_chars"]

    def test_eval_root_gets_the_real_bytes_of_withheld_files(self, part_tree, tmp_path):
        root, files = part_tree
        workspace = _prepare(root, tmp_path / "out")
        eval_root = tmp_path / "eval-root"
        eval_root.mkdir()
        evals._hydrate_eval_root(eval_root, workspace)
        hydrated = eval_root / "regulations/7-cfr/273/4.yaml"
        assert hydrated.read_bytes() == files["4"].read_bytes()
        assert (eval_root / "regulations/7-cfr/273/4.test.yaml").read_bytes() == (
            files["4.test"].read_bytes()
        )
        assert not list(eval_root.rglob("interface.txt"))
        # The withheld store is outside the model's workspace.
        assert workspace.withheld_context_root is not None
        assert workspace.root not in workspace.withheld_context_root.parents

    def test_eval_root_is_the_same_as_without_the_budget(
        self, part_tree, tmp_path, monkeypatch
    ):
        root, _files = part_tree
        budgeted = _prepare(root, tmp_path / "budgeted")
        monkeypatch.setattr(
            evals,
            "_enforce_eval_context_budget",
            lambda **kwargs: (kwargs["context_files"], [], None),
        )
        unbudgeted = _prepare(root, tmp_path / "unbudgeted")
        roots = []
        for name, workspace in (("a", budgeted), ("b", unbudgeted)):
            eval_root = tmp_path / f"eval-{name}"
            eval_root.mkdir()
            evals._hydrate_eval_root(eval_root, workspace)
            roots.append(_tree(eval_root))
        assert roots[0] == roots[1]

    @pytest.mark.parametrize(
        "source",
        [
            "Students as specified in § 273.5.",
            "Nothing cited here.",
            "See § 273.5 and § 273.10 of this part.",
        ],
    )
    def test_workspace_within_the_budget_is_unchanged(
        self, part_tree, tmp_path, monkeypatch, source
    ):
        root, files = part_tree
        # Without 273.4 in the directory the context fits.
        files["4"].unlink()
        files["4.test"].unlink()
        budgeted = _prepare(root, tmp_path / "budgeted", source=source)
        monkeypatch.setattr(
            evals,
            "_enforce_eval_context_budget",
            lambda **kwargs: (kwargs["context_files"], [], None),
        )
        unbudgeted = _prepare(root, tmp_path / "unbudgeted", source=source)
        assert _tree(budgeted.root) == _tree(unbudgeted.root)
        assert budgeted.context_files == unbudgeted.context_files
        assert budgeted.withheld_context_files == []
        assert budgeted.withheld_context_root is None
        assert "context_budget" not in json.loads(budgeted.manifest_file.read_text())
        assert not (budgeted.root.parent / "withheld-context").exists()

    def test_same_directory_precedents_lose_to_cited_modules(
        self, part_tree, tmp_path, monkeypatch
    ):
        root, files = part_tree
        # The precedent is smaller than the import: only the priority order
        # keeps the import and drops the precedent.
        assert len(files["10"].read_text()) < len(files["j"].read_text())
        budget = len(files["5"].read_text()) + len(files["j"].read_text())
        monkeypatch.setattr(
            evals,
            "plan_context_budget",
            # The manifest's share is reserved on top of the two modules.
            lambda entries, **kwargs: cb.plan_context_budget(
                entries, max_total_chars=budget + kwargs["reserved_chars"], **kwargs
            ),
        )
        workspace = _prepare(root, tmp_path / "out")
        manifest = json.loads(workspace.manifest_file.read_text())
        withheld = {
            item["workspace_path"]: item
            for item in manifest["context_budget"]["withheld"]
        }
        kept = {item.workspace_path for item in workspace.context_files}
        # 273.5 (cited) and 7 USC 2012(j) (direct import of cited 273.4) are
        # kept; 273.10 is only a same-directory precedent and is dropped.
        assert kept == {
            "context/regulations/7-cfr/273/5.yaml",
            "context/statutes/7/2012/j.yaml",
        }
        assert withheld["context/regulations/7-cfr/273/10.yaml"]["priority"] == (
            "precedent"
        )
        assert withheld["context/regulations/7-cfr/273/10.yaml"]["reason"] == (
            "total_chars_budget"
        )
        assert withheld["context/regulations/7-cfr/273/4.yaml"]["action"] == ("dropped")
        assert withheld["context/regulations/7-cfr/273/4.yaml"]["reason"] == (
            "module_exceeds_full_text_cap; interface total_chars_budget"
        )
        assert withheld["context/regulations/7-cfr/273/5.test.yaml"]["reason"] == (
            "total_chars_budget"
        )
        assert not (workspace.root / "context/regulations").exists() or not any(
            (workspace.root / "context/regulations").rglob("10.yaml")
        )


_CFR_SOURCES = [
    "The agency uses the standard established under 42 CFR 435.811.",
    "See § 435.120 and § 435.230.",
    "Under § 435.230(a) or § 435.230(b)(1).",
    "Groups in §§ 435.120 through 435.236.",
    "See 20 CFR 416.1100 for income.",
    "Under § 435.603(d) and § 435.603(e).",
    "MAGI under § 435.603.",
    "See § 435.123(b) and paragraph (c) of this section.",
    "Nothing cited.",
    "See § 435.811 and 20 CFR 416.1100.",
    "Under § 435.236.",
    "Under § 435.230(c).",
    "See §§ 435.811, 435.120 and 435.230.",
    "As in paragraph (a)(1) of this section.",
    "Under 42 CFR 435.603(e)(2)(i).",
    "See § 435.725 only.",
    "Under § 435.123.",
    "See § 435.120(a) and § 435.811(b).",
    "Under 42 C.F.R. 435.230 and § 435.603(f).",
    "See § 435.811; § 435.123; § 435.603; § 435.230; § 435.120.",
]


@pytest.mark.parametrize("source", _CFR_SOURCES)
@pytest.mark.parametrize(
    "citation", ["us/regulation/42/435/725", "us/regulation/42/436/10"]
)
def test_units_within_the_budget_get_the_same_workspace(
    cfr_tree,  # noqa: F811 - the imported cited-section fixture
    tmp_path,
    monkeypatch,
    source,
    citation,
):
    """Forty unit/source pairs: the budget changes no file and no manifest."""
    root, _files = cfr_tree
    budgeted = _prepare(root, tmp_path / "budgeted", source=source, citation=citation)
    monkeypatch.setattr(
        evals,
        "_enforce_eval_context_budget",
        lambda **kwargs: (kwargs["context_files"], [], None),
    )
    unbudgeted = _prepare(
        root, tmp_path / "unbudgeted", source=source, citation=citation
    )
    assert _tree(budgeted.root) == _tree(unbudgeted.root)
    assert budgeted.manifest_file.read_bytes() == unbudgeted.manifest_file.read_bytes()
    assert budgeted.context_files == unbudgeted.context_files


def test_cfr_budget_cases_copy_cited_modules(cfr_tree, tmp_path):  # noqa: F811
    """The byte-identity cases above are not vacuous: most copy modules."""
    root, _files = cfr_tree
    copied = [
        len(
            _prepare(
                root,
                tmp_path / str(index),
                source=source,
                citation="us/regulation/42/436/10",
            ).context_files
        )
        for index, source in enumerate(_CFR_SOURCES)
    ]
    assert sum(1 for count in copied if count) >= 15


class TestReviewRoundOne:
    def test_equal_priority_keeps_the_original_order(self):
        entries = _entries((10, P.CITED), (10, P.CITED), (10, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=10,
            max_files=10,
            max_full_module_chars=100,
        )
        assert [d.action for d in decisions] == ["full", "dropped", "dropped"]

    def test_reserved_required_inputs_are_taken_first(self):
        entries = _entries((10, P.FIXED), (10, P.CITED))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=100,
            max_files=10,
            max_full_module_chars=100,
            reserved_chars=95,
        )
        assert [d.action for d in decisions] == ["full", "dropped"]

    def test_view_shows_visibility_and_the_chronologically_latest_version(self):
        text = yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "rules": [
                    {
                        "name": "public_rule",
                        "kind": "derived",
                        "visibility": "public",
                        "versions": [
                            {"effective_from": "2026-01-01", "formula": "false"},
                            {
                                "effective_from": "2020-01-01",
                                "effective_to": "2025-12-31",
                                "formula": "true",
                            },
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
        rule = yaml.safe_load(
            cb.render_context_module_interface(
                text, import_path="us:x", full_sha256="sha256:x"
            )
        )["rules"][0]
        assert rule["visibility"] == "public"
        assert rule["latest_effective_from"] == "2026-01-01"
        assert rule["formula"] == "false"
        assert rule["versions"] == 2

    def test_interface_path_does_not_overwrite_a_real_file(self, tmp_path):
        root = tmp_path / "ws"
        real_dir = tmp_path / "rules"
        module_rel = "context/regulations/7-cfr/273/4.yaml"
        other_rel = "context/regulations/7-cfr/273/4.interface.txt"
        module_source = _write(real_dir / "4.yaml", _big_module(rule_count=110))
        other_source = _write(real_dir / "4.interface.txt", "real file\n")
        _write(root / module_rel, module_source.read_text())
        _write(root / other_rel, other_source.read_text())
        context_files = [
            evals.EvalContextFile(
                str(other_source), other_rel, None, "definition_stub"
            ),
            evals.EvalContextFile(
                str(module_source),
                module_rel,
                "us:regulations/7-cfr/273/4",
                "implementation_precedent",
            ),
        ]
        visible, withheld, record = evals._enforce_eval_context_budget(
            workspace_root=root,
            withheld_root=tmp_path / "withheld-context",
            context_files=context_files,
            context_priorities=[(P.FIXED, None), (P.CITED, None)],
            citation=UNIT,
            source_text=SOURCE,
        )
        (view,) = [i for i in visible if i.kind == cb.CONTEXT_INTERFACE_KIND]
        assert view.workspace_path == (
            "context-views/regulations/7-cfr/273/4.yaml/interface.txt"
        )
        assert (root / other_rel).read_text() == "real file\n"
        assert record["withheld"][0]["interface_path"] == view.workspace_path
        source = _write(root / "source.txt", SOURCE)
        workspace = evals.EvalWorkspace(
            root,
            source,
            root / "context-manifest.json",
            context_files=visible,
            policy_prefix="us",
            withheld_context_root=tmp_path / "withheld-context",
            withheld_context_files=withheld,
            context_copy_sha256={
                item.workspace_path: hashlib.sha256(
                    (folder / item.workspace_path).read_bytes()
                ).hexdigest()
                for folder, items in (
                    (root, visible),
                    (tmp_path / "withheld-context", withheld),
                )
                for item in items
            },
        )
        eval_root = tmp_path / "eval-root"
        eval_root.mkdir()
        evals._hydrate_eval_root(eval_root, workspace)
        assert (eval_root / "regulations/7-cfr/273/4.yaml").read_bytes() == (
            module_source.read_bytes()
        )
        assert not [
            path
            for path in eval_root.rglob("*")
            if path.is_file() and "ABRIDGED" in path.read_text()
        ]

    def test_cycle_guidance_follows_withheld_modules(self, tmp_path):
        rules = tmp_path / "rules"
        four = _write(
            rules / "4.yaml", _small("section_4_rule", ("us:statutes/9/a#a_rule",))
        )
        a = _write(rules / "a.yaml", _small("a_rule", ("us:statutes/9/b#b_rule",)))
        b = _write(
            rules / "b.yaml",
            _small("b_rule", ("us:regulations/7-cfr/273/1#unit_rule",)),
        )
        visible = [
            evals.EvalContextFile(
                str(four),
                "context/regulations/7-cfr/273/4.yaml",
                "us:regulations/7-cfr/273/4",
                "implementation_precedent",
            ),
            evals.EvalContextFile(
                str(a), "context/statutes/9/a.yaml", "us:statutes/9/a", "x"
            ),
        ]
        withheld = [
            evals.EvalContextFile(
                str(b), "context/statutes/9/b.yaml", "us:statutes/9/b", "x"
            )
        ]
        kwargs = {"target_ref_prefix": "us:regulations/7-cfr/273/1"}
        source = "Students as specified in § 273.4."
        unaware = evals._format_cited_regulation_context_guidance(
            UNIT, source, visible, **kwargs
        )
        aware = evals._format_cited_regulation_context_guidance(
            UNIT, source, visible, withheld_context_files=withheld, **kwargs
        )
        assert "us:regulations/7-cfr/273/4#section_4_rule" in unaware
        assert "us:regulations/7-cfr/273/4" not in aware

    def test_required_inputs_take_their_share_first(self, part_tree, tmp_path):
        root, files = part_tree
        # The manifest repeats the findings, so they take their share twice.
        findings = _write(root / "findings.txt", "f" * 125_000 + "\n")
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text=SOURCE,
            axiom_rules_path=root,
            mode="repo-augmented",
            extra_context_paths=[],
            review_findings_paths=[findings],
        )
        record = json.loads(workspace.manifest_file.read_text())["context_budget"]
        assert record["required_input_chars"] == 125_001
        assert record["required_input_files"] == 1
        assert record["required_inputs_over_budget"] is False
        assert record["manifest_chars"] >= len(workspace.manifest_file.read_text())
        withheld = {item["workspace_path"]: item for item in record["withheld"]}
        # About 7,500 characters remain: the 273.4 view does not fit.
        assert withheld["context/regulations/7-cfr/273/4.yaml"]["action"] == "dropped"
        assert len(workspace.review_findings_files) == 1
        non_source = sum(
            chars for _p, chars, role in workspace.input_accounting if role != "source"
        )
        assert non_source <= cb.MAX_EVAL_CONTEXT_TOTAL_CHARS

    def test_required_input_overflow_is_recorded(self, tmp_path):
        root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
        findings = _write(root / "findings.txt", "f" * 300_000 + "\n")
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text="Nothing cited.",
            axiom_rules_path=root,
            mode="cold",
            extra_context_paths=[],
            review_findings_paths=[findings],
        )
        record = json.loads(workspace.manifest_file.read_text())["context_budget"]
        assert record["required_input_chars"] == 300_001
        assert record["required_inputs_over_budget"] is True
        assert record["withheld"] == []


class TestReviewRoundTwo:
    def test_reserved_file_slots_are_taken_first(self):
        entries = _entries((1, P.FIXED), (1, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=_no_interface,
            max_total_chars=1000,
            max_files=2,
            max_full_module_chars=100,
            reserved_files=1,
        )
        assert decisions[1] == cb.ContextBudgetDecision("dropped", "file_count_budget")

    def test_an_interface_view_takes_a_file_slot(self):
        entries = _entries((500, P.CITED), (1, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 10,
            max_total_chars=1000,
            max_files=1,
            max_full_module_chars=100,
        )
        assert decisions[0].action == "interface"
        assert decisions[1] == cb.ContextBudgetDecision("dropped", "file_count_budget")

    def test_an_interface_view_takes_its_characters(self):
        entries = _entries((500, P.CITED), (95, P.PRECEDENT))
        decisions = cb.plan_context_budget(
            entries,
            interface_chars=lambda index: 10,
            max_total_chars=100,
            max_files=10,
            max_full_module_chars=100,
        )
        assert decisions[1] == cb.ContextBudgetDecision("dropped", "total_chars_budget")

    @pytest.mark.parametrize(
        ("versions", "expected"),
        [
            (
                [
                    {"from": "2026-01-01", "formula": "false"},
                    {"from": "2020-01-01", "to": "2025-12-31", "formula": "true"},
                ],
                ("2026-01-01", "false"),
            ),
            (
                [
                    {"effective_from": "2025-10-10", "formula": "later"},
                    {"effective_from": "2025-10-2", "formula": "earlier"},
                ],
                ("2025-10-10", "later"),
            ),
        ],
    )
    def test_latest_version_uses_engine_aliases_and_calendar_dates(
        self, versions, expected
    ):
        text = yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "rules": [{"name": "r", "kind": "derived", "versions": versions}],
            },
            sort_keys=False,
        )
        rule = yaml.safe_load(
            cb.render_context_module_interface(
                text, import_path="us:x", full_sha256="sha256:x"
            )
        )["rules"][0]
        assert (rule["latest_effective_from"], rule["formula"]) == expected
        assert "to" not in rule.get("value", "")

    def test_rule_names_keep_yaml_1_2_string_types(self):
        text = (
            "format: rulespec/v1\n"
            "rules:\n"
            "  - name: off\n"
            "    kind: derived\n"
            "    versions:\n"
            "      - effective_from: 2025-01-01\n"
            "        formula: yes\n"
            "  - name: yes\n"
            "    kind: parameter\n"
            "    versions:\n"
            "      - effective_from: 2025-01-01\n"
            "        value: 1\n"
        )
        view = cb.render_context_module_interface(
            text + "# pad\n" * 20_000, import_path="us:x", full_sha256="sha256:x"
        )
        rules = yaml.load(view, Loader=cb._EngineScalarLoader)["rules"]
        assert [rule["name"] for rule in rules] == ["off", "yes"]
        assert rules[0]["formula"] == "yes"
        assert rules[0]["latest_effective_from"] == "2025-01-01"
        assert "'off'" in view and "'yes'" in view

    def test_interface_path_skips_a_directory_of_the_same_name(self, tmp_path):
        root = tmp_path / "ws"
        rules = tmp_path / "rules"
        module_rel = "context/statutes/1/foo.yaml"
        child_rel = "context/statutes/1/foo.interface.txt/child.yaml"
        module_source = _write(rules / "foo.yaml", _big_module(rule_count=110))
        child_source = _write(rules / "child.yaml", _small("child_rule"))
        _write(root / module_rel, module_source.read_text())
        _write(root / child_rel, child_source.read_text())
        context_files = [
            evals.EvalContextFile(
                str(child_source),
                child_rel,
                "us:statutes/1/foo.interface.txt/child",
                "implementation_precedent",
            ),
            evals.EvalContextFile(
                str(module_source),
                module_rel,
                "us:statutes/1/foo",
                "implementation_precedent",
            ),
        ]
        visible, _withheld, _record = evals._enforce_eval_context_budget(
            workspace_root=root,
            withheld_root=tmp_path / "withheld-context",
            context_files=context_files,
            context_priorities=[(P.CITED, None), (P.CITED, None)],
            citation=UNIT,
            source_text=SOURCE,
        )
        (view,) = [i for i in visible if i.kind == cb.CONTEXT_INTERFACE_KIND]
        assert view.workspace_path == "context-views/statutes/1/foo.yaml/interface.txt"
        assert (root / view.workspace_path).is_file()
        assert (root / child_rel).read_text() == child_source.read_text()


class TestReviewRoundThree:
    def test_usc_guidance_follows_withheld_modules(self, tmp_path):
        rules = tmp_path / "rules"
        target = "us:statutes/26/21"
        cited = _write(rules / "152.yaml", _small("a", ("us:statutes/26/153#b",)))
        hidden = _write(rules / "153.yaml", _small("b", (f"{target}#target",)))
        visible = [
            evals.EvalContextFile(
                str(cited),
                "context/statutes/26/152.yaml",
                "us:statutes/26/152",
                "implementation_precedent",
            )
        ]
        withheld = [
            evals.EvalContextFile(
                str(hidden),
                "context/statutes/26/153.yaml",
                "us:statutes/26/153",
                "implementation_dependency",
            )
        ]
        source = "The amount determined under section 152 shall be added to income."
        unaware = evals._format_cited_context_import_guidance(
            source, visible, target_ref_prefix=target
        )
        aware = evals._format_cited_context_import_guidance(
            source, visible, target_ref_prefix=target, withheld_context_files=withheld
        )
        assert "`us:statutes/26/152#a`" in unaware
        assert aware == ""
        cycles = evals._format_cycle_prone_context_import_guidance(
            visible, target_ref_prefix=target, withheld_context_files=withheld
        )
        assert f"`us:statutes/26/153` already imports `{target}`" in cycles
        assert f"`us:statutes/26/152` reaches `{target}`" in cycles
        assert (
            evals._format_cycle_prone_context_import_guidance(
                visible, target_ref_prefix=target
            )
            == ""
        )

    def test_fixed_overflow_is_recorded(self, tmp_path):
        root = tmp_path / "ws"
        rel = "context/regulations/7-cfr/273/1.yaml"
        source = _write(tmp_path / "rules" / "1.yaml", "#" * 260_001 + "\n")
        _write(root / rel, source.read_text())
        item = evals.EvalContextFile(
            str(source), rel, "us:regulations/7-cfr/273/1", "existing_target"
        )
        visible, withheld, record = evals._enforce_eval_context_budget(
            workspace_root=root,
            withheld_root=tmp_path / "withheld-context",
            context_files=[item],
            context_priorities=[(P.FIXED, None)],
            citation=UNIT,
            source_text=SOURCE,
        )
        assert visible == [item] and withheld == []
        assert record["fixed_over_budget"] is True
        assert record["withheld"] == []
        assert (root / rel).read_text() == source.read_text()


class TestReviewRoundFour:
    def test_view_cannot_collide_with_a_case_variant_of_a_real_file(
        self, part_tree, tmp_path
    ):
        """Oversized 4.yaml with an explicit 4.INTERFACE.txt (review case)."""
        root, files = part_tree
        part = root / "regulations" / "7-cfr" / "273"
        other = _write(part / "4.INTERFACE.txt", "real file\n")
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text=SOURCE,
            axiom_rules_path=root,
            mode="repo-augmented",
            extra_context_paths=[other],
        )
        (view,) = [
            i for i in workspace.context_files if i.kind == cb.CONTEXT_INTERFACE_KIND
        ]
        assert view.workspace_path.startswith("context-views/")
        explicit = [i for i in workspace.context_files if i.source_path == str(other)]
        assert explicit and all(
            (workspace.root / i.workspace_path).read_text() == "real file\n"
            for i in explicit
        )
        eval_root = tmp_path / "eval-root"
        eval_root.mkdir()
        evals._hydrate_eval_root(eval_root, workspace)
        hydrated = {
            path.relative_to(eval_root).as_posix(): path.read_bytes()
            for path in eval_root.rglob("*")
            if path.is_file()
        }
        assert hydrated["regulations/7-cfr/273/4.yaml"] == files["4"].read_bytes()
        assert not any(b"ABRIDGED INTERFACE VIEW" in data for data in hydrated.values())

    def test_no_context_file_is_ever_written_under_the_view_root(self, part_tree):
        root, _files = part_tree
        assert not (root / evals._CONTEXT_VIEW_ROOT).exists()
        assert evals._context_interface_view_path("context/a/b.yaml").parts[0] == (
            evals._CONTEXT_VIEW_ROOT
        )

    @pytest.mark.parametrize(
        "case", ["cold", "augmented", "findings", "provision", "amendment-free"]
    )
    def test_every_workspace_input_is_accounted(self, part_tree, tmp_path, case):
        """A new workspace input that is not listed makes this test fail."""
        root, _files = part_tree
        findings = _write(root / "findings.txt", "f" * 1_000 + "\n")
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text=SOURCE + " An amount of $25 applies.",
            axiom_rules_path=root,
            mode="cold" if case == "cold" else "repo-augmented",
            source_metadata_payload={
                "source_attestation": {"requested_corpus_citation_path": UNIT}
            },
            provision_metadata=(
                {"note": "x" * 600} if case in {"provision", "findings"} else None
            ),
            extra_context_paths=[],
            review_findings_paths=[findings] if case == "findings" else None,
        )
        on_disk = {
            path.relative_to(workspace.root).as_posix(): len(
                path.read_bytes().decode("utf-8")
            )
            for path in workspace.root.rglob("*")
            if path.is_file()
        }
        accounted = {path: chars for path, chars, _role in workspace.input_accounting}
        # Exact: no tolerance.
        assert accounted == on_disk
        assert sum(accounted.values()) == sum(on_disk.values())

    def test_provision_metadata_takes_its_share_first(self, part_tree, tmp_path):
        """Review case: 239,000 findings + 6,001 provision metadata + a sibling."""
        root, files = part_tree
        files["4"].unlink()
        files["4.test"].unlink()
        findings = _write(root / "findings.txt", "f" * 238_999 + "\n")
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text="Nothing cited.",
            axiom_rules_path=root,
            mode="repo-augmented",
            provision_metadata={"note": "x" * 6000},
            extra_context_paths=[],
            review_findings_paths=[findings],
        )
        record = json.loads(workspace.manifest_file.read_text())["context_budget"]
        provision = (workspace.root / "provision-metadata.txt").read_text()
        assert record["required_input_chars"] == 239_000 + len(provision)
        assert record["required_input_files"] == 2
        assert record["required_inputs_over_budget"] is True
        assert record["kept_files"] == 0
        assert all(
            i.kind != "implementation_precedent" for i in workspace.context_files
        )
        roles = {path: role for path, _chars, role in workspace.input_accounting}
        assert roles["provision-metadata.txt"] == "required"


# Observed with serde_yaml 0.9.34 (the engine's pin) and the engine's
# `deserialize_optional_string_like` (axiom-rules-engine 89571cc,
# src/rulespec.rs:4101-4117) and `name: String` (src/rulespec.rs:669), by a
# Rust program that runs exactly that conversion. Columns: plain scalar, the
# formula text the engine reads (None: no formula), whether the view can
# reproduce it (False: the view shows the source text and marks it raw),
# the name text the engine reads.
_ENGINE_SCALAR_PARITY = [
    ("012", "012", True, "012"),
    ("09", "09", True, "09"),
    ("0x1F", "31", True, "0x1F"),
    ("+0x1F", "31", True, "+0x1F"),
    ("-0x1F", "-31", True, "-0x1F"),
    ("0o17", "15", True, "0o17"),
    ("-0o17", "-15", True, "-0o17"),
    ("0b101", "5", True, "0b101"),
    ("-0b11", "-3", True, "-0b11"),
    ("0o8", "0o8", True, "0o8"),
    ("0x", "0x", True, "0x"),
    ("1_000", "1_000", True, "1_000"),
    ("1_000.5", "1_000.5", True, "1_000.5"),
    ("1e3", "1000.0", True, "1e3"),
    ("1E3", "1000.0", True, "1E3"),
    ("0.5e1", "5.0", True, "0.5e1"),
    ("1e15", "1000000000000000.0", True, "1e15"),
    ("1.5e-4", "0.00015", True, "1.5e-4"),
    ("0.0001", "0.0001", True, "0.0001"),
    ("2.50", "2.5", True, "2.50"),
    ("1.", "1.0", True, "1."),
    (".5", "0.5", True, ".5"),
    ("007.5", "7.5", True, "007.5"),
    ("-0.0", "-0.0", True, "-0.0"),
    ("+1.5", "1.5", True, "+1.5"),
    ("+5", "5", True, "+5"),
    ("-0", "0", True, "-0"),
    ("+012", "+012", True, "+012"),
    ("-012", "-012", True, "-012"),
    ("+-1", "+-1", True, "+-1"),
    ("+-1.5", "+-1.5", True, "+-1.5"),
    ("TRUE", "true", True, "TRUE"),
    ("True", "true", True, "True"),
    ("false", "false", True, "false"),
    ("yes", "yes", True, "yes"),
    ("off", "off", True, "off"),
    ("~", None, True, "~"),
    ("null", None, True, "null"),
    (".inf", ".inf", True, ".inf"),
    ("+.inf", ".inf", True, "+.inf"),
    ("-.inf", "-.inf", True, "-.inf"),
    (".NaN", ".nan", True, ".NaN"),
    ("1e999", "1e999", True, "1e999"),
    ("18446744073709551615", "18446744073709551615", True, "18446744073709551615"),
    ("income * tax_rate", "income * tax_rate", True, "income * tax_rate"),
    # ryu writes these as 0.00001, 1e16 and 1e22; the view shows them raw.
    ("1e-5", "0.00001", False, "1e-5"),
    ("1e16", "1e16", False, "1e16"),
    ("1e22", "1e22", False, "1e22"),
    # The engine rejects integers only u128/i128 hold; shown raw.
    ("18446744073709551616", None, False, "18446744073709551616"),
]


@pytest.mark.parametrize(("plain", "formula", "exact", "name"), _ENGINE_SCALAR_PARITY)
def test_formula_and_name_scalars_match_the_engine(plain, formula, exact, name):
    text, reproduced = cb._engine_string_like(cb._PlainScalar(plain))
    assert reproduced is exact
    if exact:
        assert text == formula
    else:
        assert text == plain
    view = cb.render_context_module_interface(
        "format: rulespec/v1\n"
        "rules:\n"
        f"  - name: {plain}\n"
        "    kind: parameter\n"
        "    versions:\n"
        "      - effective_from: 2025-01-01\n"
        f"        formula: {plain}\n" + "# pad\n" * 20_000,
        import_path="us:x",
        full_sha256="sha256:x",
    )
    assert view is not None
    (rule,) = yaml.safe_load(view)["rules"]
    assert rule["name"] == name
    if formula is None and exact:
        assert "formula" not in rule and "formula_source_text" not in rule
    elif exact:
        assert rule["formula"] == formula
        assert "formula_source_text" not in rule
    else:
        assert rule["formula_source_text"] == plain
        assert "formula" not in rule


@pytest.mark.parametrize("quoted", ["'0x1F'", '"TRUE"', "'012'", "'off'"])
def test_quoted_formula_scalars_keep_their_text(quoted):
    view = cb.render_context_module_interface(
        "format: rulespec/v1\nrules:\n  - name: r\n    kind: derived\n"
        f"    versions:\n      - effective_from: 2025-01-01\n        formula: {quoted}\n",
        import_path="us:x",
        full_sha256="sha256:x",
    )
    assert yaml.safe_load(view)["rules"][0]["formula"] == quoted[1:-1]


def test_manifest_takes_its_share_first(part_tree, tmp_path):
    """Review case: 121,000 characters of metadata, repeated in the manifest."""
    root, files = part_tree
    files["4"].unlink()
    files["4.test"].unlink()
    _write(
        root / "regulations/7-cfr/273/3.yaml",
        _small("sibling_rule") + "# pad\n" * 8_400,
    )
    workspace = evals.prepare_eval_workspace(
        citation=UNIT,
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="Nothing cited.",
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload={"note": "x" * 121_000},
        extra_context_paths=[],
    )
    manifest = workspace.manifest_file.read_text()
    record = json.loads(manifest)["context_budget"]
    assert record["manifest_chars"] >= len(manifest) > 121_000
    withheld = {item["workspace_path"] for item in record["withheld"]}
    assert "context/regulations/7-cfr/273/3.yaml" in withheld
    roles = {path: role for path, _chars, role in workspace.input_accounting}
    assert roles["context-manifest.json"] == "manifest"
    non_source = sum(
        chars for _p, chars, role in workspace.input_accounting if role != "source"
    )
    assert non_source <= cb.MAX_EVAL_CONTEXT_TOTAL_CHARS


# Explicitly tagged scalars, observed with the same Rust program (serde_yaml
# 0.9.34, the engine's `deserialize_optional_string_like` and
# `name: String`). Both engine pins in use read them alike: 89571cc (the
# encoder's local runs; src/rulespec.rs:4101-4117, name at :669) and
# 363c6a6 (this repository's CI, `AXIOM_RULES_ENGINE_REF`;
# src/rulespec.rs:4890-4906, name at :1119) have the same conversion and
# lock serde_yaml 0.9.34. Columns as in `_ENGINE_SCALAR_PARITY`; a formula
# the engine rejects is shown raw (False).
_ENGINE_TAGGED_SCALAR_PARITY = [
    ("!!str TRUE", "TRUE", True, "TRUE"),
    ("!!str 0x1F", "0x1F", True, "0x1F"),
    ("!!str ~", "~", True, "~"),
    ("!!str 012", "012", True, "012"),
    ("!!str '12'", "12", True, "12"),
    ("!!bool TRUE", "true", True, "TRUE"),
    ("!!bool FALSE", "false", True, "FALSE"),
    ("!!bool true", "true", True, "true"),
    ("!!bool 'TRUE'", "true", True, "TRUE"),
    ("!!bool yes", None, False, "yes"),
    ("!!int 0x1F", "31", True, "0x1F"),
    ("!!int -0x1F", "-31", True, "-0x1F"),
    ("!!int '12'", "12", True, "12"),
    ("!!int 012", None, False, "012"),
    ("!!int 09", None, False, "09"),
    ("!!int 1_000", None, False, "1_000"),
    ("!!int TRUE", None, False, "TRUE"),
    ("!!float 1", "1.0", True, "1"),
    ("!!float 1e3", "1000.0", True, "1e3"),
    ("!!float 012", "12.0", True, "012"),
    ("!!float .inf", ".inf", True, ".inf"),
    ("!!float 1e-5", None, False, "1e-5"),
    ("!!null ~", None, True, "~"),
    ("!!null x", None, False, "x"),
    ("!custom x", None, False, "x"),
    ("!!binary aGk=", None, False, "aGk="),
]


@pytest.mark.parametrize(
    ("tagged", "formula", "exact", "name"), _ENGINE_TAGGED_SCALAR_PARITY
)
def test_tagged_scalars_match_the_engine(tagged, formula, exact, name):
    view = cb.render_context_module_interface(
        "format: rulespec/v1\n"
        "rules:\n"
        f"  - name: {tagged}\n"
        "    kind: parameter\n"
        "    versions:\n"
        "      - effective_from: 2025-01-01\n"
        f"        formula: {tagged}\n" + "# pad\n" * 20_000,
        import_path="us:x",
        full_sha256="sha256:x",
    )
    assert view is not None
    (rule,) = yaml.safe_load(view)["rules"]
    assert rule["name"] == name
    if exact and formula is None:
        assert "formula" not in rule and "formula_source_text" not in rule
    elif exact:
        assert rule["formula"] == formula
        assert "formula_source_text" not in rule
    else:
        assert "formula" not in rule
        assert rule["formula_source_text"] == name


def test_tagged_names_are_all_listed_lexically():
    """Review case: names `!!bool TRUE`/`!!bool FALSE`, formula `!!str TRUE`."""
    view = cb.render_context_module_interface(
        "format: rulespec/v1\n"
        "rules:\n"
        "  - name: !!bool TRUE\n    kind: parameter\n    versions:\n"
        "      - effective_from: 2025-01-01\n        formula: 7\n"
        "  - name: !!bool FALSE\n    kind: parameter\n    versions:\n"
        "      - effective_from: 2025-01-01\n        formula: 8\n"
        "  - name: uses_true\n    kind: derived\n    versions:\n"
        "      - effective_from: 2025-01-01\n        formula: !!str TRUE\n"
        + "# padding\n"
        * 7000,
        import_path="us:x",
        full_sha256="sha256:x",
    )
    rules = yaml.safe_load(view)["rules"]
    assert [rule["name"] for rule in rules] == ["TRUE", "FALSE", "uses_true"]
    assert rules[2]["formula"] == "TRUE"


def _context_module(name: str, padding: int = 0) -> str:
    return (
        "format: rulespec/v1\n"
        "rules:\n"
        f"  - name: {name}\n"
        "    kind: parameter\n"
        "    versions:\n"
        "      - effective_from: '2025-01-01'\n"
        "        formula: 1\n" + "#" * padding + ("\n" if padding else "")
    )


def _check_budget_invariants(workspace) -> None:
    on_disk = {
        path.relative_to(workspace.root).as_posix(): len(
            path.read_bytes().decode("utf-8")
        )
        for path in workspace.root.rglob("*")
        if path.is_file()
    }
    accounted = {path: chars for path, chars, _role in workspace.input_accounting}
    assert accounted == on_disk
    record = json.loads(workspace.manifest_file.read_text()).get("context_budget")
    non_source = sum(
        chars for _p, chars, role in workspace.input_accounting if role != "source"
    )
    if record is None or not (
        record.get("fixed_over_budget") or record.get("required_inputs_over_budget")
    ):
        assert non_source <= cb.MAX_EVAL_CONTEXT_TOTAL_CHARS


def test_cascading_manifest_share_plans_without_iterating(tmp_path):
    """Review case: a 240,417-character target and 46 cited 180-char modules."""
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
    target = _write(
        root / "statutes/26/1.yaml",
        _context_module("target_rule", 240_416 - len(_context_module("target_rule"))),
    )
    assert len(target.read_text()) == 240_417
    extra = []
    for index in range(46):
        body = _context_module(f"rule_{index:03d}")
        body += "#" * (180 - len(body) - 1) + "\n"
        assert len(body) == 180
        extra.append(_write(root / f"statutes/99/{index:03d}.yaml", body))
    workspace = evals.prepare_eval_workspace(
        citation="us/statute/26/1",
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="Nothing cited.",
        axiom_rules_path=root,
        mode="repo-augmented",
        extra_context_paths=extra,
    )
    _check_budget_invariants(workspace)
    record = json.loads(workspace.manifest_file.read_text())["context_budget"]
    assert record["withheld"]
    assert any(item.kind == "existing_target" for item in workspace.context_files)
    # Each withheld file adds a record of several hundred characters to the
    # manifest, more than the 180 it frees, so the smallest workspace keeps
    # only the target and still goes over by its manifest: recorded.
    assert record["fixed_over_budget"] is True


def test_unsettled_manifest_share_falls_back_without_raising(tmp_path):
    root = tmp_path / "ws"
    # One file over the full-module cap is dropped, so every plan has a
    # budget record; the three small ones fit any of these shares.
    items = _sized_items(root, tmp_path, [64_001, 300, 300, 300])
    calls = iter(range(1, 10_000))

    def growing_manifest(_visible, _record):
        # Grows on every measurement: never settles, outgrows the bound too.
        return 1_000 * next(calls)

    visible, withheld, record = evals._enforce_eval_context_budget(
        workspace_root=root,
        withheld_root=tmp_path / "withheld-context",
        context_files=items,
        context_priorities=[(P.PRECEDENT, None)] * 4,
        citation=UNIT,
        source_text=SOURCE,
        manifest_size=growing_manifest,
    )
    # Only the last fallback (every optional file withheld) keeps the budget.
    assert record is not None
    assert visible == [] and len(withheld) == 4
    assert record["manifest_chars"] == cb.MAX_EVAL_CONTEXT_TOTAL_CHARS + 1


def _sized_items(root: Path, tmp_path: Path, sizes: list[int]):
    items = []
    for index, size in enumerate(sizes):
        rel = f"context/statutes/9/{index}.yaml"
        source = _write(tmp_path / "rules" / f"{index}.yaml", "#" * (size - 1) + "\n")
        _write(root / rel, source.read_text())
        items.append(
            evals.EvalContextFile(
                str(source), rel, f"us:statutes/9/{index}", "implementation_precedent"
            )
        )
    return items


def test_settled_manifest_share_keeps_the_exact_plan(tmp_path):
    """The measured share settles; the conservative bound is not used."""
    root = tmp_path / "ws"
    items = _sized_items(root, tmp_path, [61_000] * 5)

    def manifest(_visible, record):
        return 10_000 + 5_000 * len(record["withheld"] if record else [])

    visible, withheld, record = evals._enforce_eval_context_budget(
        workspace_root=root,
        withheld_root=tmp_path / "withheld-context",
        context_files=items,
        context_priorities=[(P.PRECEDENT, None)] * 5,
        citation=UNIT,
        source_text=SOURCE,
        manifest_size=manifest,
    )
    # Exact: 4 x 61,000 + a 15,000 manifest = 259,000. The bound (35,000)
    # would keep only three.
    assert len(visible) == 4 and len(withheld) == 1
    assert record["manifest_chars"] == 15_000


def test_unsettled_share_uses_the_bound_plan(tmp_path):
    """The share oscillates; the bound plan keeps what fits under the bound."""
    root = tmp_path / "ws"
    items = _sized_items(root, tmp_path, [50_000] * 6)
    measurements = iter([10_000] + [10_001 + n for n in range(100)])

    def manifest(_visible, record):
        if record is not None and record.get("kept_files") == 10**15:
            return 40_000  # the bound's placeholder record
        return next(measurements)

    visible, withheld, record = evals._enforce_eval_context_budget(
        workspace_root=root,
        withheld_root=tmp_path / "withheld-context",
        context_files=items,
        context_priorities=[(P.PRECEDENT, None)] * 6,
        citation=UNIT,
        source_text=SOURCE,
        manifest_size=manifest,
    )
    assert record["manifest_chars"] == 40_000
    assert len(visible) == 4


@pytest.mark.parametrize("seed", range(24))
def test_budget_properties_on_random_workspaces(tmp_path, seed):
    """Terminates; within the budget unless an overflow is recorded; exact
    accounting."""
    import random

    rng = random.Random(seed)
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
    if rng.random() < 0.5:
        _write(
            root / "statutes/26/1.yaml",
            _context_module("target_rule", rng.choice([0, 1_000, 200_000, 255_000])),
        )
    extra = [
        _write(
            root / f"statutes/99/{index:03d}.yaml",
            _context_module(
                f"rule_{index:03d}",
                rng.choice([0, 100, 5_000, 30_000, 70_000]),
            ),
        )
        for index in range(rng.randint(0, 60))
    ]
    workspace = evals.prepare_eval_workspace(
        citation="us/statute/26/1",
        runner=evals.parse_runner_spec("codex:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="Nothing cited.",
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload=(
            {"note": "x" * rng.choice([10, 20_000, 140_000])}
            if rng.random() < 0.5
            else None
        ),
        extra_context_paths=extra,
    )
    _check_budget_invariants(workspace)


_PAD = "# padding\n" * 7_000  # over the full-module cap: forces a view


def _adversarial_modules() -> list[tuple[str, bytes]]:
    digits = "1" * 4_301
    head = "format: rulespec/v1\nrules:\n"
    rule = (
        "  - name: {name}\n    kind: derived\n    source: {source}\n"
        "    versions:\n      - effective_from: 2025-01-01\n        formula: {formula}\n"
    )

    def module(name="r", source="7 CFR 273.4(a)", formula="x", extra=""):
        return (
            head + rule.format(name=name, source=source, formula=formula) + extra + _PAD
        )

    return [
        ("long-source-digits", module(source=digits).encode()),
        ("long-formula-digits", module(formula="9" * 10_000).encode()),
        ("leading-zero-run", module(formula="0" * 5_000 + "1").encode()),
        ("negative-run", module(formula="-" + "9" * 5_000).encode()),
        ("hex-run", module(formula="0x" + "F" * 5_000).encode()),
        ("tagged-int-run", module(formula="!!int " + "7" * 5_000).encode()),
        ("tagged-float-run", module(formula="!!float " + "7" * 5_000).encode()),
        ("huge-exponent", module(formula="1e99999").encode()),
        (
            "deep-nesting",
            (
                head
                + "  - name: r\n    kind: derived\n    source: "
                + "[" * 3_000
                + "]" * 3_000
                + "\n"
                + _PAD
            ).encode(),
        ),
        (
            "anchors-aliases",
            (
                head + "  - &base\n    name: a\n    kind: derived\n    versions: &v\n"
                "      - effective_from: 2025-01-01\n        formula: x\n"
                + "".join(f"  - name: n{i}\n    versions: *v\n" for i in range(50))
                + _PAD
            ).encode(),
        ),
        (
            "merge-key",
            (
                "base: &base\n  kind: derived\n" + head + "  - <<: *base\n    name: m\n"
                "    versions:\n      - effective_from: 2025-01-01\n        formula: x\n"
                + _PAD
            ).encode(),
        ),
        ("binary-tag", module(formula="!!binary aGVsbG8=").encode()),
        ("timestamp-tag", module(formula="!!timestamp 2025-01-01").encode()),
        (
            "set-and-omap",
            (head + "  - !!set {a, b}\n  - !!omap [a: 1]\n" + _PAD).encode(),
        ),
        ("invalid-utf8", module().encode() + b"\xff\xfe broken\n"),
        ("nul", (module(formula="x\x00y")).encode()),
        ("not-a-mapping", ("- just\n- a list\n" + _PAD).encode()),
        ("empty-rules", (head.replace("rules:\n", "rules: []\n") + _PAD).encode()),
    ]


@pytest.mark.parametrize(
    ("case", "data"), _adversarial_modules(), ids=[c for c, _ in _adversarial_modules()]
)
def test_rendering_and_planning_never_raise(tmp_path, case, data):
    view, error = cb.render_context_module_interface_checked(
        data.decode("utf-8", errors="replace"),
        import_path="us:regulations/7-cfr/273/4",
        full_sha256="sha256:x",
    )
    assert view is None or isinstance(view, str)
    root = tmp_path / "ws"
    rel = "context/regulations/7-cfr/273/4.yaml"
    source = tmp_path / "rules" / "4.yaml"
    source.parent.mkdir(parents=True)
    source.write_bytes(data)
    (root / rel).parent.mkdir(parents=True)
    (root / rel).write_bytes(data)
    small = _write(tmp_path / "rules" / "5.yaml", _small("student_rule"))
    _write(root / "context/regulations/7-cfr/273/5.yaml", small.read_text())
    items = [
        evals.EvalContextFile(
            str(source), rel, "us:regulations/7-cfr/273/4", "implementation_precedent"
        ),
        evals.EvalContextFile(
            str(small),
            "context/regulations/7-cfr/273/5.yaml",
            "us:regulations/7-cfr/273/5",
            "implementation_precedent",
        ),
    ]
    visible, withheld, record = evals._enforce_eval_context_budget(
        workspace_root=root,
        withheld_root=tmp_path / "withheld-context",
        context_files=items,
        context_priorities=[(P.CITED, None), (P.CITED, None)],
        citation=UNIT,
        source_text=SOURCE,
        manifest_size=lambda v, r: 1_000 + len(json.dumps(r or {})),
    )
    # The oversized module never stays in full; its real bytes are kept.
    (entry,) = [w for w in record["withheld"] if w["workspace_path"] == rel]
    assert entry["action"] in {"interface", "dropped"}
    assert (tmp_path / "withheld-context" / rel).read_bytes() == data
    if entry["action"] == "interface":
        assert (root / entry["interface_path"]).is_file()
    if case == "invalid-utf8":
        assert entry == {**entry, "action": "dropped", "reason": "view-render-error"}
    assert [i.workspace_path for i in visible][-1] == (
        "context/regulations/7-cfr/273/5.yaml"
    )
    assert len(withheld) == 1


# Selection code that runs before the budget (and on main) reads these
# modules as text or YAML first and fails there: an invalid UTF-8 file in
# `_expand_context_files`, a 3,000-deep nesting in the canonical-concept
# resolver (`dependency_stubs._extract_embedded_source_text`). The budget
# and the view handle both (`test_rendering_and_planning_never_raise`).
_SELECTION_FAILS = {"invalid-utf8", "deep-nesting"}


def test_long_digit_source_is_a_string_like_the_engine_reads():
    """Review case: a 4,301-digit `source:`; serde_yaml reads it as text
    (beyond u128, and infinite as a float)."""
    digits = "1" * 4_301
    view = cb.render_context_module_interface(
        "format: rulespec/v1\nrules:\n  - name: r\n    kind: derived\n"
        f"    source: {digits}\n" + _PAD,
        import_path="us:x",
        full_sha256="sha256:x",
    )
    assert yaml.safe_load(view)["rules"][0]["source"] == digits
    # 309 digits are a finite float, which ryu writes in exponent form.
    text, exact = cb._engine_string_like(cb._PlainScalar("1" * 309))
    assert (text, exact) == ("1" * 309, False)
    # Leading zeros do not count against the 128-bit bound (`0x00..1F` is 31).
    assert cb._engine_string_like(cb._PlainScalar("0x" + "0" * 100 + "1F")) == (
        "31",
        True,
    )


@pytest.mark.parametrize(
    ("case", "data"),
    [c for c in _adversarial_modules() if c[0] not in _SELECTION_FAILS],
    ids=[c for c, _ in _adversarial_modules() if c not in _SELECTION_FAILS],
)
def test_workspace_with_adversarial_cited_module_accounts_exactly(
    part_tree, tmp_path, case, data
):
    root, files = part_tree
    files["4"].write_bytes(data)
    workspace = _prepare(root, tmp_path / "out")
    _check_budget_invariants(workspace)
