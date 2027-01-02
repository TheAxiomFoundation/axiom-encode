"""Selection, prompt guidance and file-level import checks for quoted terms."""

from pathlib import Path

import pytest
import yaml

from axiom_encode import repo_routing
from axiom_encode.harness import dependency_stubs, evals
from axiom_encode.harness.dependency_stubs import resolve_canonical_concepts_from_text
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.scan_memo import SCAN_CACHE_ENVIRONMENT_VARIABLE


@pytest.fixture
def root(tmp_path, monkeypatch):
    # The temporary checkout may itself be inside an unrelated Git checkout.
    monkeypatch.setattr(
        repo_routing,
        "_canonical_country_checkout_name",
        lambda path, **kwargs: path.name if path.name == "rulespec-us" else None,
    )
    content = tmp_path / "rulespec-us" / "us"
    (content / "statutes").mkdir(parents=True)
    return content


def _write(path: Path, terms, *rules):
    path.parent.mkdir(exist_ok=True, parents=True)
    summary = "\n".join(f'The term "{term}" means a defined value.' for term in terms)
    path.write_text(
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "module": {"summary": summary},
                "rules": [
                    {
                        "kind": "derived",
                        "entity": "TaxUnit",
                        "period": "Year",
                        "dtype": "Money",
                        **({"name": rule} if isinstance(rule, str) else rule),
                    }
                    for rule in rules
                ],
            }
        )
    )


def _resolve(root, monkeypatch, text):
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    expected = resolve_canonical_concepts_from_text(text, root)
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "1")
    for _ in range(2):
        assert resolve_canonical_concepts_from_text(text, root) == expected
    return expected


def test_1411_selects_income_before_tax(root, monkeypatch):
    _write(
        root / "statutes/26/1411.yaml",
        ["net investment income"],
        "net_investment_income_gross_items",
        "net_investment_income",
        {"name": "net_investment_income_tax", "entity": "Person", "period": "Month"},
    )
    (concept,) = _resolve(root, monkeypatch, "The net investment income applies.")
    assert concept.import_target == "us:statutes/26/1411#net_investment_income"
    assert (concept.entity, concept.period, concept.dtype) == (
        "TaxUnit",
        "Year",
        "Money",
    )
    assert "net_investment_income_tax" not in concept.label


def test_643a_selects_income_before_charitable_reduction(root, monkeypatch):
    _write(
        root / "statutes/26/643/a.yaml",
        ["distributable net income"],
        "distributable_net_income",
        {
            "name": "distributable_net_income_for_subpart_b",
            "description": "Distributable net income for subpart B only.",
        },
        "charitable_reduction_of_income_modifications",
    )
    (concept,) = _resolve(root, monkeypatch, "The distributable net income applies.")
    assert concept.import_target == "us:statutes/26/643/a#distributable_net_income"


@pytest.mark.parametrize(
    ("term", "name"),
    [
        ("gross income", "gross_income"),
        ("gross income", "us_gross_income"),
        ("gross income", "snap_gross_income"),
        ("adjusted gross income", "food_excise_adjusted_gross_income"),
        ("gross income", "us_snap_gross_income"),
        ("short-term capital gain", "short_term_capital_gains"),
        ("capital loss", "capital_losses"),
        ("qualified families", "qualified_family"),
        ("qualifying child", "qualifying_children"),
    ],
)
def test_one_complete_whole_name(root, monkeypatch, term, name):
    _write(
        root / "statutes/example.yaml",
        [term],
        name,
        {"name": name, "period": None},
        "unrelated_rule",
    )
    (concept,) = _resolve(root, monkeypatch, f"The {term} applies.")
    assert concept.symbol == name


@pytest.mark.parametrize(
    "description",
    [
        "Gross income.",
        "Gross income under this section.",
        "The term “gross income” means receipts.",
        'For this section, the term "gross income" means receipts.',
        "Defines gross income.",
    ],
)
def test_description_only(root, monkeypatch, description):
    _write(
        root / "statutes/example.yaml",
        ["gross income"],
        {"name": "receipts", "description": description},
        "other",
    )
    (concept,) = _resolve(root, monkeypatch, "The gross income applies.")
    assert concept.symbol == "receipts"


@pytest.mark.parametrize(
    "rules",
    [
        [],
        ["gross_income", "snap_gross_income"],
        ["gross_income", {"name": "receipts", "description": "Gross income."}],
        ["gross_income_tax", "gross_income_limit", "gross_income_rate"],
        ["adjusted_gross_income", "reduction_of_gross_income"],
        ["gross_income_for_section_1", "income_gross", "gross_incomeset"],
        [{"name": "charge", "description": "Gross income tax."}],
        [{"name": "charge", "description": "Gross income for subpart B only."}],
        [{"name": "charge", "description": "Tax on gross income."}],
        [{"name": "gross_income_rate", "description": "Gross income."}],
    ],
)
def test_no_unique_fit_keeps_only_file(root, monkeypatch, rules):
    path = root / "statutes/example.yaml"
    _write(path, ["gross income"], *rules)
    (concept,) = _resolve(root, monkeypatch, "The gross income applies.")
    assert concept.rulespec_file == path.resolve()
    assert concept.import_target == "us:statutes/example"
    assert concept.symbol is concept.entity is concept.period is concept.dtype is None
    assert "#" not in concept.label and "import" not in concept.label


def test_same_file_resolves_each_term_and_drops_ambiguous_files(root, monkeypatch):
    path = root / "statutes/example.yaml"
    _write(path, ["gross income", "net income", "base amount"], "net_income")
    text = "The gross income, the net income and the base amount apply."
    assert [(c.term, c.symbol) for c in _resolve(root, monkeypatch, text)] == [
        ("gross income", None),
        ("net income", "net_income"),
        ("base amount", None),
    ]
    _write(root / "statutes/other.yaml", ["net income"], "net_income_tax")
    assert [c.term for c in _resolve(root, monkeypatch, text)] == [
        "gross income",
        "base amount",
    ]


def test_warm_memo_observes_description_change_and_fallback(root, monkeypatch):
    path = root / "statutes/example.yaml"
    text = "The gross income applies."
    _write(path, ["gross income"], {"name": "receipts", "description": "Gross income."})
    assert _resolve(root, monkeypatch, text)[0].symbol == "receipts"
    path.write_text(path.read_text().replace("Gross income.", "Other income."))
    assert _resolve(root, monkeypatch, text)[0].symbol is None
    monkeypatch.setattr(dependency_stubs, "_concept_file_facts", lambda content: None)
    assert _resolve(root, monkeypatch, text)[0].symbol is None


@pytest.mark.parametrize("named", [False, True])
def test_prompt_gives_each_term_its_own_instruction(root, tmp_path, named):
    path = root / "statutes/26/1411.yaml"
    terms = ["gross income", "net income"]
    _write(path, terms, "gross_income_tax", "net_income" if named else "net_income_tax")
    path.with_suffix(".test.yaml").write_text("[]\n")
    workspace = evals.prepare_eval_workspace(
        citation="26 USC 21",
        runner=evals.parse_runner_spec("codex:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text="The gross income and the net income apply.",
        axiom_rules_path=root,
        mode="cold",
        extra_context_paths=[],
    )
    kinds = [i.kind for i in workspace.context_files]
    assert kinds.count("canonical_concept") == 1
    assert kinds.count("implementation_test_context") == 1
    prompt = evals._build_eval_prompt(
        "26 USC 21",
        "cold",
        workspace,
        workspace.context_files,
        target_file_name="example.yaml",
        include_tests=True,
        runner_backend="codex",
    )
    assert "`gross income` -> inspect `us:statutes/26/1411`" in prompt
    assert "Look up which output in this file states the term" in prompt
    assert "If none does, do not import another output in its place" in prompt
    assert "#gross_income_tax" not in prompt
    assert ("import or re-export that exact canonical concept" in prompt) is named
    if named:
        assert "`net income` -> import `us:statutes/26/1411#net_income`" in prompt
    else:
        assert "`net income` -> inspect `us:statutes/26/1411`" in prompt


@pytest.mark.parametrize(
    "outputs",
    [["gross_income_tax"], ["gross_income", "snap_gross_income"], ["gross_income"]],
)
def test_check_requires_a_file_import_only_for_one_fit(root, outputs):
    _write(root / "statutes/example.yaml", ["gross income"], *outputs, "other")
    target = root / "statutes/target.yaml"
    target.write_text(
        "format: rulespec/v1\nmodule:\n  summary: The gross income applies.\n"
    )
    pipeline = ValidatorPipeline(
        root, root, local_corpus_release=None, enable_oracles=False
    )
    check = pipeline._check_resolved_canonical_concept_imports
    issues = check(target)
    if outputs == ["gross_income"]:
        assert len(issues) == 1
        assert "us:statutes/example#gross_income " in issues[0]
        assert "#other" not in issues[0]
    else:
        assert issues == []
    # The check still accepts any import from that file.
    target.write_text(target.read_text() + "imports:\n  - us:statutes/example#other\n")
    assert check(target) == []
