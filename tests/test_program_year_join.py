"""A program that imports two fiscal years is validated as it is built.

The small corpus has one document in two years with the same rule names. The
engine refuses a program that reaches both. With the series declaration of
rulespec-us#4027, the validator joins them as the program build does.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import dated_rule_join, program_year_join
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.dated_rule_join import DatedRuleJoinError
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.program_year_join import (
    STAGE_DIRECTORY,
    check_composed_program,
    composed_program_roots,
    stage_joined_checkout,
)

# tools/dated_rule_join.py at rulespec-us 34f25688e6 (rulespec-us#4027). A
# change of that file needs the same change here and in this value.
RULE_SHA256 = "48e21a4268fd05189c029b226754366f7622282e476e620b583443f603423140"
SPEC = "programs/us/small/fy-2026.yaml"
COMPOSITION = "us/policies/small/composition.yaml"

AMOUNT = {
    "name": "amount",
    "kind": "derived",
    "entity": "Household",
    "dtype": "Money",
    "period": "Month",
    "unit": "USD",
}
RATE = {"name": "rate", "kind": "parameter", "dtype": "Money", "unit": "USD"}


def _version(start: str, formula: str) -> list[dict]:
    return [{"effective_from": start, "formula": formula}]


MODULES = {
    "us/policies/a/y1.yaml": {
        "rules": [
            {**RATE, "versions": _version("2025-10-01", "298")},
            {**AMOUNT, "versions": _version("2025-10-01", "rate")},
        ]
    },
    # Its formula reads a rule that only this year has.
    "us/policies/a/y2.yaml": {
        "rules": [
            {**RATE, "versions": _version("2026-10-01", "300")},
            {**RATE, "name": "extra", "versions": _version("2026-10-01", "6")},
            {**AMOUNT, "versions": _version("2026-10-01", "rate + extra")},
        ]
    },
    "us/statutes/1.yaml": {
        "imports": ["us:policies/a/y1"],
        "rules": [
            {**AMOUNT, "name": "benefit", "versions": _version("2025-10-01", "amount")}
        ],
    },
    COMPOSITION: {
        "module": {"kind": "composition", "summary": "A small program."},
        "imports": ["us:statutes/1", "us:policies/a/y1", "us:policies/a/y2"],
        "rules": [],
    },
}
PROGRAM = {
    "program": "us/small",
    "period": "2025-10",
    "outputs": ["benefit"],
    "scope": {"federal": ["policies/small/composition"]},
}
SERIES = {
    "format": dated_rule_join.SERIES_FORMAT,
    "series": [
        {
            "id": "small",
            "periods": [
                {
                    "from": "2025-10-01",
                    "to": "2026-09-30",
                    "source": "the first year",
                    "modules": ["us:policies/a/y1"],
                },
                {
                    "from": "2026-10-01",
                    "to": "2027-09-30",
                    "source": "the second year",
                    "modules": ["us:policies/a/y2"],
                },
            ],
        }
    ],
}


def _case(month: str, last: str, value: int) -> dict:
    return {
        "name": f"benefit_{month.replace('-', '_')}",
        "period": {
            "period_kind": "month",
            "start": f"{month}-01",
            "end": f"{month}-{last}",
        },
        "input": {},
        "output": {"us:statutes/1#benefit": value},
    }


COMPANION = [_case("2026-09", "30", 298), _case("2026-10", "31", 306)]


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "tree" / "rulespec-us"
    for relative, payload in MODULES.items():
        _write(root / relative, {"format": "rulespec/v1", **payload})
    _write(root / COMPOSITION.replace(".yaml", ".test.yaml"), COMPANION)
    _write(root / SPEC, PROGRAM)
    rule = root / "tools/dated_rule_join.py"
    rule.parent.mkdir()
    rule.write_bytes(Path(dated_rule_join.__file__).read_bytes())
    _declare(root, SERIES)
    return root


@pytest.fixture
def work(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _declare(root: Path, declaration: dict) -> None:
    path = root / dated_rule_join.SERIES_PATH
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(declaration))


def _files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_the_rule_is_the_reviewed_file_of_rulespec_us():
    content = Path(dated_rule_join.__file__).read_bytes()
    assert hashlib.sha256(content).hexdigest() == RULE_SHA256


# --- what is staged ---


def test_two_years_are_joined_in_a_copy(corpus, work):
    (corpus / "_axiom/rulespec-us/us").mkdir(parents=True)
    (corpus / "_axiom/rulespec-us/us/other.yaml").write_text("rules: []\n")
    before = _files(corpus)
    joined = stage_joined_checkout(corpus, corpus / SPEC, work)
    assert _files(corpus) == before
    assert joined.root == work.resolve() / STAGE_DIRECTORY / "rulespec-us"
    assert joined.spec == joined.root / SPEC
    assert joined.year_names == {"rate", "amount", "extra"}

    staged = _files(joined.root)
    assert set(staged) == {
        name
        for name in before
        if name.endswith(".yaml")
        and not name.endswith(".test.yaml")
        and not name.startswith("_axiom/")
    }
    changed = {name for name in staged if staged[name] != before[name]}
    assert changed == {"us/policies/a/y1.yaml", "us/policies/a/y2.yaml"}
    starts = [
        (rule["name"], version["effective_from"])
        for name in changed
        for rule in yaml.safe_load(staged[name])["rules"]
        for version in rule["versions"]
    ]
    assert sorted((name, str(start)) for name, start in starts) == [
        ("amount", "2025-10-01"),
        ("amount", "2026-10-01"),
        ("extra", "2026-10-01"),
        ("rate", "2025-10-01"),
        ("rate", "2026-10-01"),
    ]


@pytest.mark.parametrize("case", ["no declaration", "one year"])
def test_a_program_without_a_join_is_not_touched(corpus, work, case):
    if case == "no declaration":
        (corpus / dated_rule_join.SERIES_PATH).unlink()
    else:
        _write(corpus / SPEC, {**PROGRAM, "scope": {"federal": ["statutes/1"]}})
        # The rule of the build is not needed, so it is not compared.
        (corpus / "tools/dated_rule_join.py").write_text("changed")
    assert stage_joined_checkout(corpus, corpus / SPEC, work) is None
    assert list(work.iterdir()) == []
    composed = work / "composed.yaml"
    assert composed_program_roots(composed, corpus, (corpus,)) == (corpus,)


def test_the_staged_checkout_has_its_exact_path(corpus, work, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(work)
    joined = stage_joined_checkout(corpus, corpus / SPEC, alias)
    assert joined.root == work.resolve() / STAGE_DIRECTORY / "rulespec-us"
    assert composed_program_roots(alias / "composed.yaml", corpus, (corpus,)) == (
        joined.root,
    )


def test_a_staged_checkout_of_an_earlier_program_is_removed(corpus, work):
    stage_joined_checkout(corpus, corpus / SPEC, work)
    other = corpus / "programs/us/other/fy-2026.yaml"
    _write(
        other,
        {**PROGRAM, "program": "us/other", "scope": {"federal": ["statutes/1"]}},
    )
    assert stage_joined_checkout(corpus, other, work) is None
    assert list(work.iterdir()) == []


def test_the_staged_checkout_takes_the_place_of_its_source_only(corpus, work, tmp_path):
    joined = stage_joined_checkout(corpus, corpus / SPEC, work)
    other = tmp_path / "rulespec-uk"
    composed = work / "composed.yaml"
    assert composed_program_roots(composed, corpus, (corpus, other)) == (
        joined.root,
        other,
    )
    with pytest.raises(DatedRuleJoinError, match="not one of the RuleSpec roots"):
        composed_program_roots(composed, corpus, (other,))


# --- what is refused ---


def _change_rule(root):
    (root / "tools/dated_rule_join.py").write_text("# another rule\n")


def _remove_rule(root):
    (root / "tools/dated_rule_join.py").unlink()


def _octal(root):
    path = root / "us/policies/a/y2.yaml"
    path.write_text(path.read_text().replace("'300'", "0777"))


def _bad_declaration(root):
    (root / dated_rule_join.SERIES_PATH).write_text("{}")


def _link(root):
    (root / "us/link.yaml").symlink_to(root / "us/statutes/1.yaml")


def _missing_year_module(root):
    (root / "us/policies/a/y2.yaml").unlink()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_change_rule, "is not the rule that this validator applies"),
        (_remove_rule, "cannot be read"),
        (_octal, "y2.yaml:.*0777 can change"),
        (_bad_declaration, "dated-rule-series.json"),
        (_link, "us/link.yaml is a symbolic link"),
        (_missing_year_module, "us:policies/a/y2 cannot be read"),
    ],
)
def test_an_unsafe_join_is_refused(corpus, work, change, message):
    change(corpus)
    with pytest.raises(DatedRuleJoinError, match=message):
        stage_joined_checkout(corpus, corpus / SPEC, work)


def test_a_module_of_a_dependency_checkout_is_not_joined(corpus, work, tmp_path):
    dependency = tmp_path / "dependency" / "rulespec-us"
    moved = dependency / "us/policies/a/y2.yaml"
    moved.parent.mkdir(parents=True)
    (corpus / "us/policies/a/y2.yaml").rename(moved)
    with pytest.raises(DatedRuleJoinError, match="y2 is not a module of this checkout"):
        stage_joined_checkout(
            corpus, corpus / SPEC, work, dependency_roots=(dependency,)
        )


@pytest.mark.parametrize(
    ("composed", "message"),
    [
        ({"rules": [{"name": "extra"}]}, "itself defines names"),
        ({"imports": ["us:policies/b"]}, "outside the joined scope"),
        ([], "is not a mapping"),
    ],
)
def test_a_composed_program_that_the_join_does_not_cover(
    corpus, work, composed, message
):
    joined = stage_joined_checkout(corpus, corpus / SPEC, work)
    path = work / "composed.yaml"
    path.write_text(yaml.safe_dump({"imports": ["us:statutes/1#benefit"]}))
    check_composed_program(joined, path)
    path.write_text(yaml.safe_dump(composed))
    with pytest.raises(DatedRuleJoinError, match=message):
        check_composed_program(joined, path)


# --- the two validators, with the real tools ---


@pytest.fixture
def tools(real_engine, real_program_tools, monkeypatch) -> universe.Tools:
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    return universe.Tools(
        validation_engine=real_engine.binary,
        program_engine=real_program_tools.program_engine,
        composer=real_program_tools.composer,
    )


def _compile_composition(corpus, work, tools, real_engine):
    pipeline = ValidatorPipeline(
        policy_repo_path=corpus / "us",
        axiom_rules_path=real_engine.root,
        axiom_compose_path=tools.composer,
        enable_oracles=False,
        local_corpus_release=None,
    )
    result, payload = pipeline._compile_rulespec_to_artifact(
        corpus / COMPOSITION, work / "pipeline.json"
    )
    return result, payload


def test_the_validators_accept_a_program_with_two_years(
    corpus, work, tools, real_engine
):
    unit = universe.compile_program(tools, corpus, SPEC, work)
    assert unit.ok, unit.error
    assert {"us/policies/a/y1.yaml", "us/policies/a/y2.yaml"} <= unit.loaded_modules

    result, payload = _compile_composition(corpus, work, tools, real_engine)
    assert result.returncode == 0, result.stderr
    assert payload["program"]["derived"]

    # 298 is the first year's rate; 300 + 6 is the second year's formula.
    outcome = universe.run_companion_tests(
        real_engine.root, corpus, COMPOSITION, tools.composer
    )
    assert outcome["file_error"] is None
    assert list(outcome["cases"].values()) == ["pass", "pass"]


def test_the_validators_refuse_two_years_without_a_declaration(
    corpus, work, tools, real_engine
):
    (corpus / dated_rule_join.SERIES_PATH).unlink()
    assert not universe.compile_program(tools, corpus, SPEC, work).ok
    result, _payload = _compile_composition(corpus, work, tools, real_engine)
    assert result.returncode != 0


def test_the_validators_report_a_refused_join(corpus, work, tools, real_engine):
    _change_rule(corpus)
    unit = universe.compile_program(tools, corpus, SPEC, work)
    assert not unit.ok
    assert unit.error.startswith("join: tools/dated_rule_join.py of the checkout")
    result, _payload = _compile_composition(corpus, work, tools, real_engine)
    assert result.returncode == 1
    assert "fiscal years cannot be joined" in result.stderr
    outcome = universe.run_companion_tests(
        real_engine.root, corpus, COMPOSITION, tools.composer
    )
    assert outcome["file_error_stage"] == "composer"


def test_the_packaged_rule_is_used_and_never_the_rule_of_the_checkout():
    assert program_year_join.dated_rule_join is dated_rule_join
