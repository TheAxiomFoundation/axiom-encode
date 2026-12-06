"""The pack registry: schema, selection, load order, readers, identity.

Every pack here is built in a temporary directory. The shipped registry has
one pack (`tw`), and one test pins that it selects nothing for other targets.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import yaml

import axiom_encode.pack_registry as registry_module
from axiom_encode.pack_registry import (
    MAX_PACK_PROMPT_CHARS,
    PACK_GUIDANCE_HEADER,
    PackError,
    ReaderResult,
    load_pack,
    load_registry,
    normalize_citation_path,
)


def _write_pack(
    root: Path,
    pack_id: str,
    *,
    pack_type: str = "jurisdiction",
    prefixes: tuple[str, ...] = ("xx/",),
    depends_on: tuple[str, ...] = (),
    prompt: str | None = None,
    provides: tuple[str, ...] = (),
    checks: tuple[str, ...] = (),
    extra: dict | None = None,
) -> Path:
    directory = root / pack_id.replace("-", "_")
    directory.mkdir(parents=True)
    data: dict = {
        "schema": "axiom-encode/pack/v1",
        "id": pack_id,
        "type": pack_type,
        "version": 1,
        "selectors": {"citation_prefixes": list(prefixes)},
        "owners": ["example-owner"],
    }
    if depends_on:
        data["depends_on"] = list(depends_on)
    if prompt is not None:
        data["prompt"] = {"file": "prompt.md", "max_chars": MAX_PACK_PROMPT_CHARS}
        (directory / "prompt.md").write_bytes(prompt.encode("utf-8"))
    if provides:
        data["reader"] = {"module": "reader", "provides": list(provides)}
        (directory / "reader.py").write_text("", encoding="utf-8")
    if checks:
        data["checks"] = list(checks)
    data.update(extra or {})
    (directory / "pack.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return directory


def test_shipped_registry_selects_nothing_outside_its_packs():
    shipped = load_registry()
    assert [pack.id for pack in shipped.packs] == ["tw"]
    for path in (
        "us/statute/26/32",
        "twn/statute/example/10",
        "tw-x/statute/example/10",
        "uk/ukpga/2020/1",
        "us-la/statute/47:295",
        "us-co/regulation/10 CCR 2506-1/4.207.3",
        "us/statute/42/1437c\u20131",
    ):
        selection = shipped.select(path)
        assert selection.selected == ()
        assert selection.prompt_section() == ""
        assert selection.identity() == ()
        assert selection.readers == {}


def test_prefix_matches_whole_segments_only(tmp_path):
    _write_pack(tmp_path, "us", prefixes=("us/",))
    _write_pack(tmp_path, "us-me", prefixes=("us-me",))
    registry = load_registry(tmp_path)
    assert registry.select("us/statute/26/32").pack_ids == ("us",)
    assert registry.select("us-me/manual/x").pack_ids == ("us-me",)
    assert registry.select("/us/").pack_ids == ("us",)
    assert registry.select("usa/statute/1").pack_ids == ()
    assert registry.select("uk/us/1").pack_ids == ()


def test_load_order_is_type_then_parent_before_child_then_id(tmp_path):
    _write_pack(tmp_path, "snap", pack_type="program", prefixes=("us/regulation/7",))
    _write_pack(tmp_path, "us-cfr", prefixes=("us/regulation",), depends_on=("us",))
    _write_pack(tmp_path, "us", prefixes=("us",), depends_on=("lang-en",))
    _write_pack(tmp_path, "lang-en", pack_type="language", prefixes=("us", "uk"))
    _write_pack(tmp_path, "form", pack_type="document-form", prefixes=("us",))
    selection = load_registry(tmp_path).select("us/regulation/7/273/9")
    assert selection.pack_ids == ("lang-en", "us", "us-cfr", "form", "snap")
    assert [item.matched_prefix_length for item in selection.selected] == [
        1,
        1,
        2,
        1,
        3,
    ]


def test_a_dependency_comes_first_among_equal_ranks(tmp_path):
    _write_pack(tmp_path, "a", prefixes=("xx",), depends_on=("b",))
    _write_pack(tmp_path, "b", prefixes=("xx",))
    _write_pack(tmp_path, "c", prefixes=("xx",))
    assert load_registry(tmp_path).select("xx/1").pack_ids == ("b", "a", "c")


def test_a_dependency_that_reverses_parent_before_child_is_refused(tmp_path):
    _write_pack(tmp_path, "parent", prefixes=("us",), depends_on=("child",))
    _write_pack(tmp_path, "child", prefixes=("us", "us/statute"))
    registry = load_registry(tmp_path)
    assert registry.select("us/regulation/1").pack_ids == ("child", "parent")
    with pytest.raises(PackError, match="contradict the load order"):
        registry.select("us/statute/26")


def test_a_dependency_cannot_bring_a_pack_outside_its_own_prefixes(tmp_path):
    """A pack acts only where its own prefixes match, also as a dependency."""
    _write_pack(tmp_path, "tw", prefixes=("tw",), depends_on=("jp",))
    _write_pack(tmp_path, "jp", prefixes=("jp",), prompt="Japan.\n")
    with pytest.raises(PackError, match="covers tw, which its dependency jp does not"):
        load_registry(tmp_path)


def test_a_dependency_must_cover_every_prefix_of_its_dependent(tmp_path):
    _write_pack(tmp_path / "ok", "tw", prefixes=("tw/statute",), depends_on=("zh",))
    _write_pack(tmp_path / "ok", "zh", pack_type="language", prefixes=("tw", "hk"))
    registry = load_registry(tmp_path / "ok")
    assert registry.select("tw/statute/a/10").pack_ids == ("zh", "tw")
    assert registry.select("tw/regulation/a/10").pack_ids == ("zh",)

    _write_pack(tmp_path / "bad", "tw", prefixes=("tw", "mo"), depends_on=("zh",))
    _write_pack(tmp_path / "bad", "zh", pack_type="language", prefixes=("tw",))
    with pytest.raises(PackError, match="covers mo"):
        load_registry(tmp_path / "bad")


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (("a", ("b",)), ("b", ("a",)), "dependency cycle: a -> b -> a"),
        (("a", ("missing",)), ("b", ()), "depends on unknown pack missing"),
    ],
)
def test_bad_dependencies_refuse_the_registry(tmp_path, first, second, message):
    for pack_id, depends_on in (first, second):
        _write_pack(tmp_path, pack_id, depends_on=depends_on)
    with pytest.raises(PackError, match=message):
        load_registry(tmp_path)


def test_dependency_on_a_later_type_is_refused(tmp_path):
    _write_pack(tmp_path, "lang", pack_type="language", depends_on=("us",))
    _write_pack(tmp_path, "us")
    with pytest.raises(PackError, match="which loads after it"):
        load_registry(tmp_path)


def test_prompt_section_is_delimited_and_in_load_order(tmp_path):
    _write_pack(tmp_path, "us", prefixes=("us",), prompt="Parent text.\n")
    _write_pack(tmp_path, "us-me", prefixes=("us/me",), prompt="Child text.\n")
    _write_pack(tmp_path, "quiet", prefixes=("us",), pack_type="program")
    section = load_registry(tmp_path).select("us/me/1").prompt_section()
    assert section == (
        PACK_GUIDANCE_HEADER
        + "\n### Pack: us\nParent text.\n\n### Pack: us-me\nChild text.\n"
    )
    assert "the core rules apply" in PACK_GUIDANCE_HEADER


def test_prompt_text_over_the_selection_limit_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(registry_module, "MAX_SELECTION_PROMPT_CHARS", 30)
    _write_pack(tmp_path, "a", prompt="x" * 20)
    _write_pack(tmp_path, "b", prompt="y" * 20)
    registry = load_registry(tmp_path)
    with pytest.raises(PackError, match="the limit is 30"):
        registry.select("xx/1")


def test_prompt_file_limits(tmp_path):
    directory = _write_pack(tmp_path, "a", prompt="text\n")
    data = yaml.safe_load((directory / "pack.yaml").read_text())
    data["prompt"]["max_chars"] = 3
    (directory / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(PackError, match="prompt.max_chars is 3"):
        load_pack(directory)
    data["prompt"]["max_chars"] = MAX_PACK_PROMPT_CHARS + 1
    (directory / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(PackError, match="prompt.max_chars must be from 1 to"):
        load_pack(directory)
    data["prompt"] = {"file": "../prompt.md", "max_chars": 10}
    (directory / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(PackError, match="prompt.file must be"):
        load_pack(directory)


def test_reader_child_wins_over_parent_and_document_form_over_jurisdiction(tmp_path):
    _write_pack(tmp_path, "us", prefixes=("us",), provides=("structure",))
    _write_pack(
        tmp_path,
        "us-me",
        prefixes=("us/me",),
        provides=("structure", "citation_grammar"),
    )
    _write_pack(
        tmp_path,
        "form",
        pack_type="document-form",
        prefixes=("us/me/form",),
        provides=("citation_grammar",),
    )
    registry = load_registry(tmp_path)
    assert registry.select("us/x").readers == {"structure": "us"}
    assert registry.select("us/me/form/1").readers == {
        "structure": "us-me",
        "citation_grammar": "form",
    }


def test_two_readers_with_equal_precedence_refuse_the_selection(tmp_path):
    _write_pack(tmp_path, "a", prefixes=("xx",), provides=("structure",))
    _write_pack(tmp_path, "b", prefixes=("xx",), provides=("structure",))
    registry = load_registry(tmp_path)
    with pytest.raises(PackError, match="both read structure"):
        registry.select("xx/1")
    assert registry.select("yy/1").readers == {}


def test_unknown_capability_and_missing_reader_module_are_refused(tmp_path):
    directory = _write_pack(tmp_path, "a", provides=("verdict",))
    with pytest.raises(PackError, match="unknown capabilities"):
        load_pack(directory)
    other = _write_pack(tmp_path, "b", provides=("structure",))
    (other / "reader.py").unlink()
    with pytest.raises(PackError, match="reader module reader.py is not in the pack"):
        load_pack(other)


@pytest.mark.parametrize(
    "extra",
    [
        {"model": "any"},
        {"timeout_seconds": 10},
        {"advisory_checks": ["x"]},
        {"disable_checks": ["compile"]},
        {"repairs": ["x"]},
    ],
)
def test_a_field_outside_the_schema_is_refused(tmp_path, extra):
    directory = _write_pack(tmp_path, "a", extra=extra)
    with pytest.raises(PackError, match="unknown fields"):
        load_pack(directory)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"schema": "axiom-encode/pack/v2"}, "schema must be"),
        ({"type": "repair"}, "type must be one of"),
        ({"version": 0}, "version must be a positive integer"),
        ({"version": True}, "version must be a positive integer"),
        ({"owners": []}, "owners must not be empty"),
        ({"owners": ["a@example.org"]}, "is not an account handle"),
        ({"selectors": {"citation_prefixes": []}}, "must not be empty"),
        ({"selectors": {"citation_prefixes": ["us/../uk"]}}, "invalid citation path"),
        ({"selectors": {"citation_prefixes": ["us", "us/"]}}, "duplicate entry"),
        ({"selectors": {"regex": ".*"}}, "unknown fields"),
        ({"depends_on": ["a"]}, "cannot depend on itself"),
        ({"checks": ["compile:rules-engine/failed"]}, "must be pack:a/<name>"),
        ({"checks": ["pack:b/other"]}, "must be pack:a/<name>"),
        ({"suite": "cases/suite.yaml"}, "suite must be an existing"),
        ({"id": "b"}, "belongs in directory b"),
    ],
)
def test_invalid_field_values_are_refused(tmp_path, extra, message):
    directory = _write_pack(tmp_path, "a", extra=extra)
    with pytest.raises(PackError, match=message):
        load_pack(directory)


def test_required_fields_and_duplicate_keys(tmp_path):
    directory = _write_pack(tmp_path, "a")
    text = (directory / "pack.yaml").read_text()
    (directory / "pack.yaml").write_text(text + "version: 2\n")
    with pytest.raises(PackError, match="duplicate mapping key"):
        load_pack(directory)
    data = yaml.safe_load(text)
    del data["owners"]
    (directory / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(PackError, match="lacks required fields: owners"):
        load_pack(directory)
    (directory / "pack.yaml").write_text("- a\n")
    with pytest.raises(PackError, match="pack.yaml must be a mapping"):
        load_pack(directory)


def test_the_same_check_id_or_pack_id_twice_is_refused(tmp_path):
    first = load_pack(_write_pack(tmp_path / "one", "a", checks=("pack:a/x",)))
    second = load_pack(_write_pack(tmp_path / "two", "a", checks=("pack:a/x",)))
    with pytest.raises(PackError, match="duplicate pack id: a"):
        registry_module.PackRegistry((first, second))


def test_a_directory_without_a_pack_file_refuses_the_registry(tmp_path):
    _write_pack(tmp_path, "a")
    (tmp_path / "stray").mkdir()
    with pytest.raises(PackError, match="pack stray"):
        load_registry(tmp_path)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_symbolic_links_are_refused(tmp_path):
    directory = _write_pack(tmp_path / "packs", "a", prompt="text\n")
    outside = tmp_path / "outside.md"
    outside.write_text("outside\n")
    (directory / "prompt.md").unlink()
    (directory / "prompt.md").symlink_to(outside)
    with pytest.raises(PackError, match="prompt.md is a symbolic link"):
        load_pack(directory)
    (directory / "prompt.md").unlink()
    (directory / "prompt.md").write_bytes(b"text\n")
    (directory / "notes.md").symlink_to(outside)
    with pytest.raises(PackError, match="notes.md is a symbolic link"):
        load_pack(directory)
    (tmp_path / "packs" / "linked").symlink_to(directory)
    (directory / "notes.md").unlink()
    with pytest.raises(
        PackError, match="linked is a symbolic link or cannot be opened"
    ):
        load_registry(tmp_path / "packs")


def test_identity_covers_every_file_of_the_pack(tmp_path):
    directory = _write_pack(tmp_path, "a", prompt="text\n", provides=("structure",))
    registry = load_registry(tmp_path)
    before = registry.select("xx/1").identity()
    assert before == ({"id": "a", "version": 1, "sha256": registry.packs[0].sha256},)
    assert load_registry(tmp_path).select("xx/1").identity() == before

    (directory / "__pycache__").mkdir()
    (directory / "__pycache__" / "reader.cpython-313.pyc").write_bytes(b"cache")
    assert load_registry(tmp_path).select("xx/1").identity() == before

    (directory / "reader.py").write_text("# changed\n")
    changed = load_registry(tmp_path).select("xx/1").identity()
    assert changed[0]["sha256"] != before[0]["sha256"]

    (directory / "cases").mkdir()
    (directory / "cases" / "new.yaml").write_text("")
    assert load_registry(tmp_path).select("xx/1").identity() != changed


def test_only_bytecode_is_left_out_of_the_identity(tmp_path):
    directory = _write_pack(tmp_path, "a")
    (directory / "cases" / "__pycache__").mkdir(parents=True)
    (directory / "cases" / "__pycache__" / "expected.yaml").write_text("x")
    with pytest.raises(PackError, match="expected.yaml is not bytecode"):
        load_pack(directory)


def test_identity_frames_each_file_name_and_content():
    """Without the length prefixes these two snapshots hash the same bytes."""
    one = {"a.md": b"", "b.mdX": b""}
    two = {"a.mdb.md": b"X"}
    assert b"".join(k.encode() + v for k, v in one.items()) == b"".join(
        k.encode() + v for k, v in two.items()
    )
    assert registry_module._snapshot_sha256(one) != registry_module._snapshot_sha256(
        two
    )


def test_the_prompt_text_and_the_identity_come_from_one_read(tmp_path, monkeypatch):
    directory = _write_pack(tmp_path, "a", prompt="old\n")
    expected = load_pack(directory)
    real_read = registry_module._read_snapshot
    assert callable(real_read)
    calls = []

    def read_then_change(pack_fd):
        files = real_read(pack_fd)
        calls.append(pack_fd)
        (directory / "prompt.md").write_bytes(b"new\n")
        return files

    monkeypatch.setattr(registry_module, "_read_snapshot", read_then_change)
    pack = load_pack(directory)
    assert len(calls) == 1
    assert (pack.prompt_text, pack.sha256) == ("old\n", expected.sha256)
    monkeypatch.undo()
    changed = load_pack(directory)
    assert changed.prompt_text == "new\n" and changed.sha256 != expected.sha256


def test_an_oversized_file_is_refused_without_reading_all_of_it(tmp_path, monkeypatch):
    directory = _write_pack(tmp_path, "a")
    monkeypatch.setattr(registry_module, "_MAX_PACK_FILE_BYTES", 16)
    (directory / "big.md").write_bytes(b"x" * 1000)
    requested = []
    real_read = os.read

    def counting_read(descriptor, size):
        requested.append(size)
        return real_read(descriptor, size)

    monkeypatch.setattr(registry_module.os, "read", counting_read)
    with pytest.raises(PackError, match="big.md is larger than 16 bytes"):
        load_pack(directory)
    assert max(requested) <= registry_module._MAX_PACK_YAML_BYTES + 1
    assert 17 in requested


@pytest.mark.parametrize(
    "text",
    ["a: " + "[" * 700 + "1" + "]" * 700, "version: " + "9" * 5000, "a: [", "\x00"],
)
def test_a_manifest_that_cannot_be_parsed_is_a_pack_error(tmp_path, text):
    directory = _write_pack(tmp_path, "a")
    (directory / "pack.yaml").write_bytes(text.encode("utf-8"))
    with pytest.raises(PackError):
        load_pack(directory)


@pytest.mark.parametrize(
    "raised", [RecursionError("deep"), ValueError("digits"), yaml.YAMLError("bad")]
)
def test_a_parser_exception_is_translated(tmp_path, monkeypatch, raised):
    directory = _write_pack(tmp_path, "a")

    def fail(*arguments, **keywords):
        raise raised

    monkeypatch.setattr(registry_module.yaml, "load", fail)
    with pytest.raises(PackError, match="pack a: ") as caught:
        load_pack(directory)
    assert caught.value.__cause__ is raised or (
        caught.value.__cause__.__cause__ is raised
    )


def test_a_long_dependency_chain_is_not_a_recursion_error(tmp_path):
    ids = [f"p{number:04d}" for number in range(1100)]
    chain = tuple(
        registry_module.Pack(
            id=pack_id,
            type="jurisdiction",
            version=1,
            citation_prefixes=(("xx",),),
            depends_on=(ids[index + 1],) if index + 1 < len(ids) else (),
            prompt_text="",
            reader_module=None,
            reader_provides=(),
            checks=(),
            suite=None,
            owners=("example-owner",),
            sha256="0" * 64,
        )
        for index, pack_id in enumerate(ids)
    )
    registry = registry_module.PackRegistry(chain)
    assert registry.select("xx/1").pack_ids == tuple(reversed(ids))
    looped = (
        *chain[:-1],
        registry_module.Pack(**{**vars(chain[-1]), "depends_on": (ids[0],)}),
    )
    with pytest.raises(PackError, match="pack dependency cycle: p0000 -> "):
        registry_module.PackRegistry(looped)


def test_entry_and_byte_limits_count_everything(tmp_path, monkeypatch):
    directory = _write_pack(tmp_path, "a")
    (directory / "__pycache__").mkdir()
    for number in range(5):
        (directory / "__pycache__" / f"x{number}.pyc").write_bytes(b"")
    monkeypatch.setattr(registry_module, "_MAX_PACK_ENTRIES", 6)
    with pytest.raises(PackError, match="the pack has more than 6 entries"):
        load_pack(directory)
    monkeypatch.setattr(registry_module, "_MAX_PACK_ENTRIES", 7)
    load_pack(directory)

    monkeypatch.setattr(registry_module, "_MAX_PACK_ENTRIES", 100)
    monkeypatch.setattr(registry_module, "_MAX_PACK_BYTES", 300)
    (directory / "one.md").write_bytes(b"x" * 150)
    (directory / "two.md").write_bytes(b"x" * 150)
    with pytest.raises(PackError, match="the pack is larger than 300 bytes"):
        load_pack(directory)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_a_root_that_changes_after_it_is_opened_changes_nothing(tmp_path, monkeypatch):
    """Packs are opened relative to the open root, not by path."""
    _write_pack(tmp_path / "packs", "a")
    _write_pack(tmp_path / "outside", "b")
    real_names = registry_module._entry_names

    def swap_then_list(directory_fd, remaining, where, limit):
        if where == "the packs root":
            (tmp_path / "packs").rename(tmp_path / "moved")
            (tmp_path / "packs").symlink_to(tmp_path / "outside")
        return real_names(directory_fd, remaining, where, limit)

    monkeypatch.setattr(registry_module, "_entry_names", swap_then_list)
    assert [pack.id for pack in load_registry(tmp_path / "packs").packs] == ["a"]
    monkeypatch.undo()
    with pytest.raises(PackError, match="the packs root is not a directory"):
        load_registry(tmp_path / "packs")


def test_a_manifest_that_is_not_utf8_is_a_pack_error(tmp_path):
    directory = _write_pack(tmp_path, "a")
    (directory / "pack.yaml").write_bytes(b"\xff\xfe")
    with pytest.raises(PackError, match="pack.yaml cannot be parsed"):
        load_pack(directory)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_named_pipe_in_a_pack_is_refused_and_does_not_block(tmp_path):
    directory = _write_pack(tmp_path, "a")
    os.mkfifo(directory / "pipe.md")
    with pytest.raises(PackError, match="pipe.md is not a regular file"):
        load_pack(directory)


def test_a_file_in_the_packs_root_is_refused(tmp_path):
    _write_pack(tmp_path, "a")
    (tmp_path / "__init__.py").write_text("")
    (tmp_path / "__pycache__").mkdir()
    assert [pack.id for pack in load_registry(tmp_path).packs] == ["a"]
    (tmp_path / "registry.py").write_text("")
    with pytest.raises(PackError, match="registry.py does not belong"):
        load_registry(tmp_path)


def test_an_io_error_while_the_root_is_read_is_a_pack_error(tmp_path, monkeypatch):
    _write_pack(tmp_path, "a")

    def fail(*arguments, **keywords):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(registry_module.os, "scandir", fail)
    with pytest.raises(PackError, match="the packs root cannot be read"):
        load_registry(tmp_path)


def test_no_pack_directory_can_shadow_the_registry_module():
    """The registry is not inside the directory that holds contributor packs."""
    root = registry_module.builtin_packs_root()
    assert root.name == "packs"
    assert Path(registry_module.__file__).resolve().parent == root.parent
    assert sorted(
        child.name for child in root.iterdir() if child.name != "__pycache__"
    ) == ["__init__.py", "tw"]


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/",
        "us//x",
        "us/../x",
        "us/./x",
        "us\\x",
        "us/ x",
        "us/x\ty",
        "us/x\u200by",
        "a/" * 64 + "a",
        "us/" + "a" * 4094,
        None,
        3,
    ],
)
def test_invalid_citation_paths_are_refused(path):
    with pytest.raises(PackError):
        normalize_citation_path(path)


def test_citation_path_limits_match_the_corpus_resolver():
    from axiom_encode import corpus_resolver

    assert (
        registry_module._MAX_CITATION_PATH_CHARS
        == corpus_resolver.MAX_CORPUS_CITATION_LENGTH
    )
    assert (
        registry_module._MAX_CITATION_PATH_SEGMENTS
        == corpus_resolver.MAX_CORPUS_CITATION_SEGMENTS
    )
    long_path = "us/statute/" + "a" * 512 + "/" + "b" * 512
    assert load_registry().select(long_path).selected == ()
    assert normalize_citation_path("\n/us/x/\t") == ("us", "x")


def test_reader_result_states():
    assert ReaderResult("no-branches").value == ()
    assert ReaderResult("branches", ("a",)).value == ("a",)
    assert ReaderResult("unsupported", reason="unknown layout").state == "unsupported"
    for arguments in (
        ("empty",),
        ("no-branches", ("a",)),
        ("branches",),
        ("unsupported",),
        ("no-branches", []),
        ("branches", ["a"]),
        ("unsupported", (), None),
    ):
        with pytest.raises(PackError):
            ReaderResult(*arguments)


def test_the_registry_imports_no_writer_repair_or_harness_module():
    """The registry reads packs. It cannot write rules or run a check."""
    source = Path(registry_module.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert imported == {
        "__future__",
        "hashlib",
        "re",
        "os",
        "stat",
        "collections.abc",
        "dataclasses",
        "pathlib",
        "yaml",
    }
    assert "importlib" not in source and "exec(" not in source


def test_prefix_comparison_is_exact(tmp_path):
    _write_pack(tmp_path, "a", prefixes=("us/statute/47:295", "us-co/10 CCR"))
    registry = load_registry(tmp_path)
    assert registry.select("us/statute/47:295/a").pack_ids == ("a",)
    assert registry.select("us-co/10 CCR/4.207").pack_ids == ("a",)
    assert registry.select("US/statute/47:295").pack_ids == ()
    assert registry.select("us/statute/47:2950").pack_ids == ()
