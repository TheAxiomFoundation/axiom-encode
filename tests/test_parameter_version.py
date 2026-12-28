"""A companion case reads a parameter only inside the dates of a version (#3138).

The module here is made up.
"""

import json
import os
from pathlib import Path

import pytest
import yaml

from axiom_encode.cli import _execute_rulespec_test_case, _execute_rulespec_test_file
from axiom_encode.harness.parameter_version import version_in_force
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.environment_assertions import Names

MODULE = "us:policies/example/limits"
# (first day, last day, amount) of each version.
PARAMETERS = {
    "ended_limit": [("2023-01-01", "2023-12-31", 160)],
    "limit_with_gap": [("2020-01-01", "2020-06-30", 10), ("2021-01-01", None, 20)],
    # A version without an end holds again when the later one ends.
    "limit_that_returns": [
        ("2019-01-01", None, 190),
        ("2022-01-01", "2023-12-31", 200),
    ],
    # The order of the file doesn't matter.
    "limit_newest_first": [
        ("2024-03-15", None, 7),
        ("2024-01-01", "2024-03-14", 6),
    ],
}
# The amount that the engine uses in a month, or None where it refuses.
AMOUNTS = [
    ("ended_limit", "2022-12", None),
    ("ended_limit", "2023-01", 160),
    ("ended_limit", "2023-12", 160),
    ("ended_limit", "2024-01", None),
    ("ended_limit", "2031-07", None),
    ("limit_with_gap", "2020-06", 10),
    ("limit_with_gap", "2020-07", None),
    ("limit_with_gap", "2020-12", None),
    ("limit_with_gap", "2021-01", 20),
    ("limit_that_returns", "2021-12", 190),
    ("limit_that_returns", "2023-12", 200),
    ("limit_that_returns", "2024-01", 190),
    ("limit_newest_first", "2023-12", None),
    ("limit_newest_first", "2024-03", 6),
    ("limit_newest_first", "2024-04", 7),
]


def _payload():
    return {
        "program": {
            "derived": [],
            "parameters": [
                {
                    "name": name,
                    "id": f"{MODULE}#{name}",
                    "versions": [
                        {
                            "effective_from": first,
                            "effective_to": last,
                            "values": {"0": {"kind": "integer", "value": amount}},
                        }
                        for first, last, amount in versions
                    ],
                }
                for name, versions in PARAMETERS.items()
            ],
        }
    }


def _module(tmp_path: Path) -> Path:
    rules = []
    for name, versions in PARAMETERS.items():
        rules.append(
            {
                "name": name,
                "kind": "parameter",
                "dtype": "Integer",
                "versions": [
                    {
                        "effective_from": first,
                        **({"effective_to": last} if last else {}),
                        "formula": str(amount),
                    }
                    for first, last, amount in versions
                ],
            }
        )
        rules.append(
            {
                "name": f"reads_{name}",
                "kind": "derived",
                "entity": "Household",
                "dtype": "Integer",
                "period": "Month",
                "versions": [
                    {"effective_from": "2000-01-01", "formula": f"{name} + 0"}
                ],
            }
        )
    module = tmp_path / "rulespec-us/us/policies/example/limits.yaml"
    module.parent.mkdir(parents=True)
    module.write_text(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}, sort_keys=False)
    )
    return module


def _case(output, month, amount):
    return {
        "name": "one",
        "period": month,
        "input": {},
        "output": {f"{MODULE}#{output}": amount},
    }


def _test_command(module, artifact, payload, case, engine=None):
    """The failures of ``axiom-encode test``."""
    test_file = module.with_suffix(".test.yaml")
    test_file.write_text(yaml.safe_dump([case]))
    root = module.parents[3]
    result = _execute_rulespec_test_file(
        test_file,
        binary=engine.binary if engine else root / "no-engine",
        axiom_rules_path=engine.root if engine else root,
        env=Names(os.environ),
        rulespec_roots=[root],
        tmp_path=artifact.parent,
        compiled_cache={module: (artifact, payload)},
        policy_repo_path=root / "us",
    )
    assert result["cases"] == 1
    return [failure["message"] for failure in result["failures"]]


def _validator(module, artifact, payload, case, engine=None):
    """The findings of ``axiom-encode validate`` on the companion cases."""
    root = module.parents[3]
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=engine.root if engine else root / "no-engine",
        enable_oracles=False,
        local_corpus_release=None,
        enforce_repository_layout=False,
    )
    return pipeline._run_rulespec_test_cases(
        rules_file=module,
        compiled_path=artifact,
        compiled_payload=payload,
        cases=[case],
    )


RUNNERS = pytest.mark.parametrize("runner", [_test_command, _validator])


@RUNNERS
@pytest.mark.parametrize(("name", "month", "amount"), AMOUNTS)
def test_a_parameter_case_gets_the_amount_of_the_engine(
    tmp_path, runner, name, month, amount
):
    module = _module(tmp_path)
    artifact = tmp_path / "compiled.json"
    held = [value for _first, _last, value in PARAMETERS[name]]

    for value in held:
        failures = runner(module, artifact, _payload(), _case(name, month, value))
        assert (failures == []) is (value == amount), failures
        if amount is None:
            assert "has no version at" in " ".join(failures)


@RUNNERS
def test_the_failure_names_the_last_day(tmp_path, runner):
    module = _module(tmp_path)
    [failure, *_] = runner(
        module,
        tmp_path / "compiled.json",
        _payload(),
        _case("ended_limit", "2024-01", 160),
    )
    assert (
        "parameter `ended_limit` has no version at 2024-01-01; "
        "it ended on 2023-12-31" in failure
    )


def test_a_missing_or_unreadable_version_list_has_no_amount():
    for versions in (None, [], ["2020-01-01"]):
        with pytest.raises(ValueError, match="`x` has no version at 2024-01-01$"):
            version_in_force({"name": "x", "versions": versions}, "2024-01-01")


def test_a_request_without_a_run_records_the_refusal(tmp_path):
    """``engine-pin-diff`` compares these parameter outcomes of two engines."""
    module = _module(tmp_path)
    parameters = {item["id"]: item for item in _payload()["program"]["parameters"]}
    request = _execute_rulespec_test_case(
        module.with_suffix(".test.yaml"),
        _case("ended_limit", "2024-01", 160),
        case_name="one",
        compiled_path=tmp_path / "unused.json",
        binary=tmp_path / "no-engine",
        axiom_rules_path=tmp_path,
        env={},
        parameter_by_id=parameters,
        derived_ids=set(),
        derived_by_id={},
        declared_relation_names=set(),
        declared_relation_slots={},
        policy_repo_path=module.parents[2],
        rulespec_roots=[module.parents[3]],
        request_only=True,
    )
    [outcome] = request["_companion_parameters"].values()
    assert "has no version at 2024-01-01" in outcome["error"]


def test_real_engine_gives_the_same_amounts(real_engine, tmp_path):
    module = _module(tmp_path)
    artifact = tmp_path / "compiled.json"
    compiled = run_rulespec_compile(
        binary=real_engine.binary,
        program=module,
        rulespec_roots=[module.parents[3]],
        output=artifact,
        cwd=real_engine.root,
        env=Names(os.environ),
    )
    assert compiled.returncode == 0, compiled.stderr or compiled.stdout
    payload = json.loads(artifact.read_text())

    for name, month, amount in AMOUNTS:
        for value in {item for _first, _last, item in PARAMETERS[name]}:
            for runner in (_test_command, _validator):
                # The derived rule goes through the engine, the parameter doesn't.
                engine, runner_only = (
                    runner(
                        module,
                        artifact,
                        payload,
                        _case(output, month, value),
                        real_engine,
                    )
                    for output in (f"reads_{name}", name)
                )
                assert (engine == []) is (value == amount), (name, month, engine)
                assert (runner_only == []) is (value == amount), (name, month)
