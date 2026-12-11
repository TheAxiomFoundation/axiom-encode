"""``axiom-encode pipeline-written-tests``: the registry of pipeline-written cases."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import entrypoint
from axiom_encode import pipeline_written_tests as pwt

MODULE = "us-xx/policies/agency/manual/page-1"


def _case(name: str, value: object = 0) -> dict:
    return {
        "name": name,
        "period": "2026-01",
        "input": {},
        "output": {"us-xx:policies/agency/manual/page-1#benefit": value},
    }


def _write_tests(root: Path, relative: str, cases: list[dict]) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cases, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    _write_tests(
        root,
        f"{MODULE}.test.yaml",
        [
            _case("model_written_base_case", 120),
            _case("auto_zero_benefit"),
            _case("auto_positive_benefit_eligible", "holds"),
            _case("oracle_parameter_benefit_cap", 300),
        ],
    )
    _write_tests(
        root,
        "us/statutes/7/2014/a.test.yaml",
        [_case("auto_output_gross_income", 10), _case("auto_negative_x", "not_holds")],
    )
    _write_tests(root, "us-xx/policies/clean.test.yaml", [_case("model_only")])
    return root


def _run(*argv: str) -> int:
    return pwt.run_pipeline_written_tests(list(argv))


def test_classify_names():
    assert pwt.classify("auto_zero_x") == pwt.REASON_PIPELINE_WRITTEN
    assert pwt.classify("auto_output_x") == pwt.REASON_PIPELINE_WRITTEN
    assert pwt.classify("auto_positive_x") == pwt.REASON_PIPELINE_WRITTEN
    assert pwt.classify("auto_negative_x") == pwt.REASON_PIPELINE_WRITTEN
    assert pwt.classify("oracle_parameter_x") == pwt.REASON_PARAMETER_ECHO
    for name in (
        "automatic_zero",
        "auto_outputs_x",
        "auto_zero",
        "x_auto_zero_y",
        "oracle_x",
    ):
        assert pwt.classify(name) is None


def test_sync_lists_every_pipeline_case_sorted_and_is_byte_stable(repo):
    assert _run("sync", "--policy-repo-path", str(repo)) == 0
    first = (repo / pwt.REGISTRY_FILE).read_bytes()
    assert _run("sync", "--policy-repo-path", str(repo)) == 0
    assert (repo / pwt.REGISTRY_FILE).read_bytes() == first
    registry = pwt.parse(first.decode())
    assert registry.ceiling == 5
    assert registry.cases == {
        (f"{MODULE}.test.yaml", pwt.REASON_PIPELINE_WRITTEN, "auto_zero_benefit"),
        (
            f"{MODULE}.test.yaml",
            pwt.REASON_PIPELINE_WRITTEN,
            "auto_positive_benefit_eligible",
        ),
        (
            f"{MODULE}.test.yaml",
            pwt.REASON_PARAMETER_ECHO,
            "oracle_parameter_benefit_cap",
        ),
        (
            "us/statutes/7/2014/a.test.yaml",
            pwt.REASON_PIPELINE_WRITTEN,
            "auto_output_gross_income",
        ),
        (
            "us/statutes/7/2014/a.test.yaml",
            pwt.REASON_PIPELINE_WRITTEN,
            "auto_negative_x",
        ),
    }
    entries = yaml.safe_load(first)["entries"]
    assert [(e["test"], e["reason"]) for e in entries] == sorted(
        (e["test"], e["reason"]) for e in entries
    )
    assert all(e["cases"] == sorted(e["cases"]) for e in entries)


def test_check_passes_on_a_synced_tree(repo, capsys):
    _run("sync", "--policy-repo-path", str(repo))
    assert _run("check", "--policy-repo-path", str(repo)) == 0
    assert "ok (0 listed cases gone)" in capsys.readouterr().out


def test_check_fails_on_a_new_auto_case_that_is_not_listed(repo, capsys):
    """The must-fail case: a new pipeline-written case anywhere."""

    _run("sync", "--policy-repo-path", str(repo))
    _write_tests(
        repo,
        "us-yy/regulations/new.test.yaml",
        [_case("model_written"), _case("auto_zero_new_branch")],
    )
    assert _run("check", "--policy-repo-path", str(repo)) == 1
    err = capsys.readouterr().err
    assert (
        "unlisted pipeline-written-test: us-yy/regulations/new.test.yaml auto_zero_new_branch"
        in err
    )


def test_check_fails_on_a_new_case_in_a_listed_file(repo):
    _run("sync", "--policy-repo-path", str(repo))
    path = repo / f"{MODULE}.test.yaml"
    cases = yaml.safe_load(path.read_text())
    cases.append(_case("auto_output_second"))
    path.write_text(yaml.safe_dump(cases, sort_keys=False))
    assert _run("check", "--policy-repo-path", str(repo)) == 1


def test_check_fails_on_an_unlisted_parameter_echo_case(repo):
    _run("sync", "--policy-repo-path", str(repo))
    _write_tests(repo, "us-zz/policies/p.test.yaml", [_case("oracle_parameter_cap")])
    assert _run("check", "--policy-repo-path", str(repo)) == 1


def test_a_listed_case_that_is_gone_is_reported_not_failed(repo, capsys):
    _run("sync", "--policy-repo-path", str(repo))
    _write_tests(
        repo, "us/statutes/7/2014/a.test.yaml", [_case("model_rewritten_case")]
    )
    assert _run("check", "--policy-repo-path", str(repo)) == 0
    out = capsys.readouterr().out
    assert (
        "gone (run sync to shrink): us/statutes/7/2014/a.test.yaml auto_output_gross_income"
        in out
    )
    assert "ok (2 listed cases gone)" in out
    # sync then shrinks the list and the ceiling.
    _run("sync", "--policy-repo-path", str(repo))
    assert pwt.parse((repo / pwt.REGISTRY_FILE).read_text()).ceiling == 3


def test_check_fails_when_listed_cases_exceed_the_ceiling(repo, capsys):
    _run("sync", "--policy-repo-path", str(repo))
    cases = pwt.parse((repo / pwt.REGISTRY_FILE).read_text()).cases
    (repo / pwt.REGISTRY_FILE).write_text(pwt.render(cases, ceiling=4))
    assert _run("check", "--policy-repo-path", str(repo)) == 1
    assert "5 listed cases exceed the ceiling 4" in capsys.readouterr().err


def test_check_fails_on_a_hand_edited_registry(repo, capsys):
    _run("sync", "--policy-repo-path", str(repo))
    path = repo / pwt.REGISTRY_FILE
    text = path.read_text()
    path.write_text(text.replace("ceiling: 5", "ceiling:   5"))
    assert _run("check", "--policy-repo-path", str(repo)) == 1
    assert "not the canonical rendering" in capsys.readouterr().err


def test_check_fails_when_the_registry_is_missing(repo, capsys):
    assert _run("check", "--policy-repo-path", str(repo)) == 1
    assert "is missing" in capsys.readouterr().err


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(extra=1),
        lambda d: d.update(version=2),
        lambda d: d.update(ceiling=-1),
        lambda d: d.update(ceiling=True),
        lambda d: d["reasons"].update(other="x"),
        lambda d: d["entries"][0].update(reason="other"),
        lambda d: d["entries"][0].update(cases=[]),
        lambda d: d["entries"][0].update(test="x.yaml"),
        lambda d: d["entries"][0]["cases"].append("model_case"),
    ],
)
def test_parse_refuses_anything_but_the_schema(repo, mutate):
    _run("sync", "--policy-repo-path", str(repo))
    document = yaml.safe_load((repo / pwt.REGISTRY_FILE).read_text())
    mutate(document)
    with pytest.raises(pwt.RegistryError):
        pwt.parse(yaml.safe_dump(document, sort_keys=False))


def test_hidden_directories_and_non_companion_files_are_skipped(repo):
    _write_tests(repo, ".axiom/x/a.test.yaml", [_case("auto_zero_hidden")])
    _write_tests(repo, "us-xx/policies/not-a-test.yaml", [_case("auto_zero_module")])
    assert all(".axiom" not in test for test, _, _ in pwt.scan(repo))
    assert all(test.endswith(".test.yaml") for test, _, _ in pwt.scan(repo))


def test_unreadable_test_file_fails_closed(repo, capsys):
    _run("sync", "--policy-repo-path", str(repo))
    (repo / "us-xx/policies/broken.test.yaml").write_text(
        "- name: auto_zero_x\n  output: [\n"
    )
    assert _run("check", "--policy-repo-path", str(repo)) == 1
    assert "cannot read test file" in capsys.readouterr().err


def test_dict_shaped_test_files_are_read(repo):
    path = repo / "us-xx/policies/dict.test.yaml"
    path.write_text(yaml.safe_dump({"tests": [_case("auto_output_y")]}))
    assert (
        "us-xx/policies/dict.test.yaml",
        pwt.REASON_PIPELINE_WRITTEN,
        "auto_output_y",
    ) in pwt.scan(repo)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        },
    ).stdout.strip()


@pytest.fixture
def git_repo(repo: Path) -> tuple[Path, str]:
    _git(repo, "init", "-q", "-b", "main")
    _run("sync", "--policy-repo-path", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_ratchet_refuses_a_ceiling_higher_than_the_base(git_repo, capsys):
    """A PR adds a case and raises the ceiling with sync: the base refuses it."""

    repo, base = git_repo
    _write_tests(repo, "us-yy/new.test.yaml", [_case("auto_zero_new")])
    _run("sync", "--policy-repo-path", str(repo))
    assert _run("check", "--policy-repo-path", str(repo)) == 0  # without the base
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", base) == 1
    assert "ceiling 6 is higher than the base revision's 5" in capsys.readouterr().err


def test_ratchet_accepts_an_equal_or_lower_ceiling(git_repo):
    repo, base = git_repo
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", base) == 0
    _write_tests(repo, "us/statutes/7/2014/a.test.yaml", [_case("model_case")])
    _run("sync", "--policy-repo-path", str(repo))
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", base) == 0


def test_ratchet_swap_below_the_ceiling_still_needs_the_new_case_listed(git_repo):
    """Known residual: one case removed and one added keeps the ceiling, so the
    ratchet passes. Removing the encoder's generators closes it."""

    repo, base = git_repo
    _write_tests(
        repo, "us/statutes/7/2014/a.test.yaml", [_case("auto_output_gross_income")]
    )
    _write_tests(repo, "us-yy/new.test.yaml", [_case("auto_zero_new")])
    _run("sync", "--policy-repo-path", str(repo))
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", base) == 0


def test_base_without_a_registry_is_not_compared(repo, capsys):
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "before the registry")
    base = _git(repo, "rev-parse", "HEAD")
    _run("sync", "--policy-repo-path", str(repo))
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", base) == 0
    assert "base revision has no registry" in capsys.readouterr().out


def test_an_unavailable_base_fails_closed(git_repo, capsys):
    repo, _ = git_repo
    assert _run("check", "--policy-repo-path", str(repo), "--base-ref", "0" * 40) == 1
    assert "is not available" in capsys.readouterr().err


def test_base_file_is_compared(repo, tmp_path):
    _run("sync", "--policy-repo-path", str(repo))
    base_file = tmp_path / "base.yaml"
    cases = pwt.parse((repo / pwt.REGISTRY_FILE).read_text()).cases
    base_file.write_text(pwt.render(cases, ceiling=4))
    assert (
        _run("check", "--policy-repo-path", str(repo), "--base-file", str(base_file))
        == 1
    )
    base_file.write_text(pwt.render(cases, ceiling=5))
    assert (
        _run("check", "--policy-repo-path", str(repo), "--base-file", str(base_file))
        == 0
    )


def test_entrypoint_dispatches_the_command(repo, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "axiom-encode",
            "pipeline-written-tests",
            "sync",
            "--policy-repo-path",
            str(repo),
        ],
    )
    assert entrypoint.main() == 0
    assert (repo / pwt.REGISTRY_FILE).is_file()
