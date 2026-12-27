"""A test can't start a real model program, and is told so by name."""

import subprocess

import pytest

from axiom_encode.harness import validator_pipeline
from tests import model_program_guard

pytest_plugins = ("pytester",)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A `codex` and a `claude` that count as real: outside the temporary folder."""
    programs = tmp_path / "bin"
    programs.mkdir()
    for name in ("codex", "claude"):
        program = programs / name
        program.write_text("#!/bin/sh\necho started\n")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}:/usr/bin:/bin")
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(temporary))
    return programs


@pytest.mark.parametrize("name", ["codex", "claude"])
def test_a_real_program_is_refused(installed, name):
    for program in (name, str(installed / name)):
        with pytest.raises(FileNotFoundError, match="may not start the real"):
            subprocess.run([program, "--version"], check=False)
        assert model_program_guard.take_refused() == [program]


def test_a_program_that_is_not_installed_is_refused_too(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="may not start the real"):
        subprocess.run(["codex", "--version"], check=False)
    assert model_program_guard.take_refused() == ["codex"]


def test_the_reviewer_start_is_recorded_though_its_error_is_handled(installed):
    output, code = validator_pipeline.run_claude_code("Say hello")
    assert "started" not in output and code != 0
    assert model_program_guard.take_refused()


def test_a_stand_in_runs(tmp_path, monkeypatch):
    program = tmp_path / "codex"
    program.write_text("#!/bin/sh\necho stand-in\n")
    program.chmod(0o755)
    for command in ([str(program)], ["codex"]):
        monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        assert done.stdout == "stand-in\n"
    assert model_program_guard.take_refused() == []


def test_other_programs_run():
    assert subprocess.run(["true"], check=False).returncode == 0
    assert model_program_guard.take_refused() == []


def test_a_test_that_starts_one_fails_by_name(pytester):
    pytester.makeconftest(
        """
        from tests.conftest import _no_real_model_program
        """
    )
    pytester.makepyfile(
        test_inner="""
        import subprocess

        def test_quiet_start():
            try:
                subprocess.run(["codex", "--version"])
            except OSError:
                pass

        def test_nothing_started():
            pass
        """
    )
    result = pytester.runpytest_inprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*tried to start a real model program: codex*"])
