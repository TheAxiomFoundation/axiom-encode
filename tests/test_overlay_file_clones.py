"""A validation overlay clones files where the system can, and copies elsewhere.

``clonefile`` exists on macOS only. Each test runs with a stand-in that does
what the manual page says, so Linux runs them too, and on macOS also with the
system's own call.
"""

import ctypes
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.dependency_stubs import UnsafeRulespecContextPath

_COPY2 = shutil.copy2


class _StandInClonefile:
    """Refuse like ``clonefile``, or create the destination and return 0."""

    def __call__(self, source: bytes, destination: bytes, flags: int) -> int:
        assert flags == 0x0001  # CLONE_NOFOLLOW
        if os.path.lexists(destination) or not os.path.lexists(source):
            return -1
        kind = os.lstat(source).st_mode
        if stat.S_ISLNK(kind):
            os.symlink(os.readlink(source), destination)
        elif stat.S_ISDIR(kind):
            os.mkdir(destination)
        elif stat.S_ISREG(kind):
            _COPY2(source, destination)
        else:
            return -1
        return 0


def _use_library(monkeypatch, platform: str, load) -> None:
    monkeypatch.setattr(evals, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        evals,
        "ctypes",
        SimpleNamespace(
            CDLL=load,
            c_char_p=ctypes.c_char_p,
            c_int=ctypes.c_int,
            c_uint32=ctypes.c_uint32,
        ),
    )


@pytest.fixture(
    params=[
        "stand-in",
        pytest.param(
            "system",
            marks=pytest.mark.skipif(
                sys.platform != "darwin", reason="clonefile is a macOS call"
            ),
        ),
    ]
)
def copied(request, monkeypatch) -> list[str]:
    """Return the names of the files that ``copy2`` copied, not a clone."""

    names: list[str] = []

    def recording_copy2(source, destination, **options):
        names.append(os.path.basename(source))
        return _COPY2(source, destination, **options)

    monkeypatch.setattr(shutil, "copy2", recording_copy2)
    if request.param == "stand-in":
        library = SimpleNamespace(clonefile=_StandInClonefile())
        _use_library(monkeypatch, "darwin", lambda name: library)
    return names


@pytest.fixture
def source(tmp_path) -> Path:
    root = tmp_path / "rulespec-us"
    for index, (name, mode) in enumerate(
        {"a.yaml": 0o644, "us/b.yaml": 0o444, "us/run.sh": 0o755}.items()
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{name}\n")
        path.chmod(mode)
        os.utime(
            path, ns=(1_700_000_000_123_456_789, 1_600_000_000_987_654_321 + index)
        )
    return root


def _state(root: Path) -> dict[str, tuple[bytes, int, int]]:
    return {
        path.relative_to(root).as_posix(): (
            path.read_bytes(),
            path.lstat().st_mode,
            path.lstat().st_mtime_ns,
        )
        for path in sorted(root.rglob("*"))
        if not path.is_dir()
    }


def test_clones_keep_contents_mode_and_modified_time(source, tmp_path, copied):
    evals._copy_validation_overlay_tree(source, tmp_path / "overlay")

    assert _state(tmp_path / "overlay") == _state(source)
    assert len(_state(source)) == 3
    assert copied == []


def test_a_write_on_one_side_leaves_the_other_alone(source, tmp_path, copied):
    overlay = tmp_path / "overlay"
    evals._copy_validation_overlay_tree(source, overlay)
    before = _state(source)

    with (overlay / "a.yaml").open("r+") as file:
        file.write("OVERLAY")
    assert _state(source) == before

    with (source / "us/run.sh").open("r+") as file:
        file.write("SOURCE")
    assert (overlay / "us/run.sh").read_text() == "us/run.sh\n"
    assert copied == []


def test_the_ignore_functions_still_decide_what_is_copied(source, tmp_path, copied):
    for name in (".git", ".venv", "us/__pycache__", ".pytest_cache"):
        (source / name).mkdir()
        (source / name / "left-out").write_text("x")
    overlay = tmp_path / "overlay"
    evals._copy_validation_overlay_tree(source, overlay)
    assert set(_state(overlay)) == {"a.yaml", "us/b.yaml", "us/run.sh"}

    evals._copy_validation_overlay_tree(
        source, tmp_path / "other", ignore=lambda directory, names: set(names) - {"us"}
    )
    assert [path.name for path in (tmp_path / "other").iterdir()] == ["us"]

    (source / "us/link.yaml").symlink_to(source / "a.yaml")
    with pytest.raises(UnsafeRulespecContextPath, match="contains a symlink"):
        evals._copy_validation_overlay_tree(source, tmp_path / "refused")
    assert copied == []


@pytest.mark.parametrize("replacement", ["symlink", "directory"])
def test_a_file_replaced_after_the_listing_is_refused(
    source, tmp_path, copied, replacement
):
    outside = tmp_path / "outside.yaml"
    outside.write_text("outside\n")

    def replace_after_listing(directory, names):
        ignored = evals._validation_overlay_ignore(directory, names)
        if "a.yaml" in names:
            (source / "a.yaml").unlink()
            if replacement == "symlink":
                (source / "a.yaml").symlink_to(outside)
            else:
                (source / "a.yaml").mkdir()
        return ignored

    with pytest.raises(
        UnsafeRulespecContextPath, match=r"no longer a regular file: .*/a\.yaml$"
    ):
        evals._copy_validation_overlay_tree(
            source, tmp_path / "overlay", ignore=replace_after_listing
        )
    assert copied == []


def test_existing_files_are_overwritten_only_with_dirs_exist_ok(
    source, tmp_path, copied
):
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "a.yaml").write_text("an older and longer text\n")
    (overlay / "own.yaml").write_text("own\n")
    with pytest.raises(FileExistsError):
        evals._copy_validation_overlay_tree(source, overlay)

    evals._copy_validation_overlay_tree(source, overlay, dirs_exist_ok=True)

    state = _state(overlay)
    assert state.pop("own.yaml")[0] == b"own\n"
    assert state == _state(source)
    assert copied == ["a.yaml"]


def test_errors_name_every_file_that_was_not_copied(source, tmp_path, copied):
    os.mkfifo(source / "pipe")
    overlay = tmp_path / "overlay"

    def remove_after_listing(directory, names):
        if "b.yaml" in names:
            (source / "us/b.yaml").unlink()
        return set()

    with pytest.raises(shutil.Error) as caught:
        evals._copy_validation_overlay_tree(
            source, overlay, ignore=remove_after_listing
        )

    errors = {
        (Path(failed).relative_to(source).as_posix(), Path(target)): message
        for failed, target, message in caught.value.args[0]
    }
    assert set(errors) == {
        ("pipe", overlay / "pipe"),
        ("us/b.yaml", overlay / "us/b.yaml"),
    }
    assert "is a named pipe" in errors["pipe", overlay / "pipe"]
    assert "No such file" in errors["us/b.yaml", overlay / "us/b.yaml"]
    assert set(_state(overlay)) == {"a.yaml", "us/run.sh"}


def test_a_refused_clone_is_copied(source, tmp_path, monkeypatch):
    refused = []

    class Refusing(_StandInClonefile):
        def __call__(self, source, destination, flags):
            refused.append(os.path.basename(source))
            return -1

    library = SimpleNamespace(clonefile=Refusing())
    _use_library(monkeypatch, "darwin", lambda name: library)
    evals._copy_validation_overlay_tree(source, tmp_path / "overlay")

    assert sorted(refused) == [b"a.yaml", b"b.yaml", b"run.sh"]
    assert _state(tmp_path / "overlay") == _state(source)


def _not_loaded(name):
    raise AssertionError("no library is loaded off macOS")


def _missing_library(name):
    raise OSError("no such library")


@pytest.fixture(
    params=[
        ("linux", _not_loaded),
        ("darwin", _missing_library),
        ("darwin", lambda name: SimpleNamespace()),
    ],
    ids=["not macOS", "no library", "no clonefile"],
)
def without_clones(request, monkeypatch) -> None:
    _use_library(monkeypatch, *request.param)


def test_without_clonefile_copy2_copies_every_file(
    source, tmp_path, monkeypatch, without_clones
):
    copied = []

    def recording_copy2(source, destination, **options):
        copied.append(os.path.basename(source))
        return _COPY2(source, destination, **options)

    monkeypatch.setattr(shutil, "copy2", recording_copy2)
    evals._copy_validation_overlay_tree(source, tmp_path / "overlay")

    assert sorted(copied) == ["a.yaml", "b.yaml", "run.sh"]
    assert _state(tmp_path / "overlay") == _state(source)


def test_copy2_refuses_a_file_that_became_a_symlink(source, tmp_path, without_clones):
    outside = tmp_path / "outside.yaml"
    outside.write_text("outside\n")

    def replace_after_listing(directory, names):
        if "a.yaml" in names:
            (source / "a.yaml").unlink()
            (source / "a.yaml").symlink_to(outside)
        return set()

    overlay = tmp_path / "overlay"
    with pytest.raises(
        UnsafeRulespecContextPath, match=r"no longer a regular file: .*/a\.yaml$"
    ):
        evals._copy_validation_overlay_tree(
            source, overlay, ignore=replace_after_listing
        )
    assert (overlay / "a.yaml").is_symlink()


def test_a_symlink_put_there_during_a_refused_clone_is_refused(
    source, tmp_path, monkeypatch
):
    outside = tmp_path / "outside.yaml"
    outside.write_text("outside\n")

    class ReplacedMeanwhile(_StandInClonefile):
        """The source goes away during the call, and a symlink takes its place."""

        def __call__(self, source, destination, flags):
            if not source.endswith(b"/a.yaml"):
                return super().__call__(source, destination, flags)
            os.unlink(source)
            os.symlink(outside, source)
            return -1

    library = SimpleNamespace(clonefile=ReplacedMeanwhile())
    _use_library(monkeypatch, "darwin", lambda name: library)

    overlay = tmp_path / "overlay"
    with pytest.raises(
        UnsafeRulespecContextPath, match=r"no longer a regular file: .*/a\.yaml$"
    ):
        evals._copy_validation_overlay_tree(source, overlay)
    assert (overlay / "a.yaml").is_symlink()


@pytest.mark.skipif(sys.platform != "darwin", reason="file flags of macOS")
def test_a_locked_file_stays_locked_and_the_temporary_folder_goes(source):
    locked = source / "a.yaml"
    os.chflags(locked, stat.UF_IMMUTABLE)
    try:
        with tempfile.TemporaryDirectory() as directory:
            clone = Path(directory) / "overlay"
            evals._copy_validation_overlay_tree(source, clone)
            copy = Path(directory) / "copy2.yaml"
            shutil.copy2(locked, copy)
            assert (clone / "a.yaml").stat().st_flags == stat.UF_IMMUTABLE
            assert copy.stat().st_flags == stat.UF_IMMUTABLE
        assert not Path(directory).exists()
    finally:
        os.chflags(locked, 0)
