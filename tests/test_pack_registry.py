"""The pack registry: schema, selection, load order, readers, identity.

Every pack here is built in a temporary directory. The shipped registry has
no packs, and one test pins that.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import yaml

from axiom_encode import packs
from axiom_encode.packs import registry as registry_module
from axiom_encode.packs.registry import (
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
        (directory / "prompt.md").write_text(prompt, encoding="utf-8")
    if provides:
        data["reader"] = {"module": "reader", "provides": list(provides)}
        (directory / "reader.py").write_text("", encoding="utf-8")
    if checks:
        data["checks"] = list(checks)
    data.update(extra or {})
    (directory / "pack.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return directory


def test_shipped_registry_has_no_packs_and_selects_nothing():
    shipped = load_registry()
    assert shipped.packs == ()
    for path in ("us/statute/26/32", "tw/statute/example/10", "uk/ukpga/2020/1"):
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


def test_load_order_is_type_then_parent_before_child_then_dependencies(tmp_path):
    _write_pack(tmp_path, "snap", pack_type="program", prefixes=("us/regulation/7",))
    _write_pack(tmp_path, "us-cfr", prefixes=("us/regulation",), depends_on=("us",))
    _write_pack(tmp_path, "us", prefixes=("us",), depends_on=("lang-en",))
    _write_pack(tmp_path, "lang-en", pack_type="language", prefixes=("zz",))
    _write_pack(tmp_path, "form", pack_type="document-form", prefixes=("us",))
    selection = load_registry(tmp_path).select("us/regulation/7/273/9")
    assert selection.pack_ids == ("lang-en", "us", "us-cfr", "form", "snap")
    assert [item.matched_prefix_length for item in selection.selected] == [
        0,
        1,
        2,
        1,
        3,
    ]


def test_dependency_is_selected_without_a_prefix_match(tmp_path):
    _write_pack(tmp_path, "tw", prefixes=("tw",), depends_on=("lang-zh-hant",))
    _write_pack(tmp_path, "lang-zh-hant", pack_type="language", prefixes=("zz",))
    registry = load_registry(tmp_path)
    assert registry.select("tw/statute/a/10").pack_ids == ("lang-zh-hant", "tw")
    assert registry.select("jp/statute/a/10").pack_ids == ()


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
    with pytest.raises(PackError, match="not a regular file"):
        load_pack(directory)
    (directory / "prompt.md").unlink()
    (directory / "prompt.md").write_text("text\n")
    (directory / "notes.md").symlink_to(outside)
    with pytest.raises(PackError, match="symbolic link"):
        load_pack(directory)
    (tmp_path / "packs" / "linked").symlink_to(directory)
    (directory / "notes.md").unlink()
    with pytest.raises(PackError, match="linked is a symbolic link"):
        load_registry(tmp_path / "packs")


def test_identity_covers_every_file_of_the_pack(tmp_path):
    directory = _write_pack(tmp_path, "a", prompt="text\n", provides=("structure",))
    registry = load_registry(tmp_path)
    before = registry.select("xx/1").identity()
    assert before == ({"id": "a", "version": 1, "sha256": registry.packs[0].sha256},)
    assert load_registry(tmp_path).select("xx/1").identity() == before

    (directory / "__pycache__").mkdir()
    (directory / "__pycache__" / "reader.pyc").write_bytes(b"cache")
    assert load_registry(tmp_path).select("xx/1").identity() == before

    (directory / "reader.py").write_text("# changed\n")
    changed = load_registry(tmp_path).select("xx/1").identity()
    assert changed[0]["sha256"] != before[0]["sha256"]

    (directory / "cases").mkdir()
    (directory / "cases" / "new.yaml").write_text("")
    assert load_registry(tmp_path).select("xx/1").identity() != changed


def test_identity_separates_a_file_name_from_its_content(tmp_path):
    one = _write_pack(tmp_path / "one", "a")
    two = _write_pack(tmp_path / "two", "a")
    (one / "ab.md").write_text("c")
    (two / "a.md").write_text("bc")
    assert load_pack(one).sha256 != load_pack(two).sha256


@pytest.mark.parametrize(
    "path", ["", "/", "us//x", "us/../x", "us/./x", "us\\x", "us/x y", None, 3]
)
def test_invalid_citation_paths_are_refused(path):
    with pytest.raises(PackError):
        normalize_citation_path(path)


def test_reader_result_states():
    assert ReaderResult("no-branches").value == ()
    assert ReaderResult("branches", ("a",)).value == ("a",)
    assert ReaderResult("unsupported", reason="unknown layout").state == "unsupported"
    for arguments in (
        ("empty",),
        ("no-branches", ("a",)),
        ("branches",),
        ("unsupported",),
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
        "collections.abc",
        "dataclasses",
        "pathlib",
        "yaml",
    }
    assert "importlib" not in source and "exec(" not in source


def test_public_names():
    for name in packs.__all__:
        assert getattr(packs, name) is getattr(registry_module, name)
