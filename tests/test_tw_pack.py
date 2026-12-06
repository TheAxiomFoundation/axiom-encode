"""The `tw` pack: selection, the three reader states, and fail closed.

The first real pack. These tests pin how the core reaches it (through
`axiom_encode.pack_runtime` only), that a target outside `tw` gets nothing
from it, that "no branches" and "cannot read this text" are two states with
two effects, and that a missing or broken pack refuses the encode instead of
falling back to the core reader. The source texts are invented sentences.
"""

from __future__ import annotations

import functools
import hashlib
import shutil
import types
from pathlib import Path

import pytest

from axiom_encode import pack_runtime
from axiom_encode.checks import BLOCKING, get_check
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.pack_registry import (
    PackError,
    ReaderResult,
    builtin_packs_root,
    load_registry,
)
from axiom_encode.packs.tw import reader

UNIT = "tw/statute/z9999999/1"
UNSUPPORTED_CHECK = "complete-source-unit:structure/reader-unsupported"

# Three 項; the second lists two 款.
BRANCHES_TEXT = (
    "範例津貼之金額，每月為新臺幣一百元。\n\n"
    "有下列情形之一者，不適用前項規定：\n\n"
    "一、未設籍於本國。\n\n"
    "二、年滿六十五歲。\n\n"
    "前二項之辦法，由主管機關定之。"
)
# One 項 and no 款: a proven reading with no branches.
NO_BRANCHES_TEXT = "範例津貼之金額，每月為新臺幣一百元。"
UNSUPPORTED_TEXTS = {
    "character": ("範例津貼 café 之金額。", "allow-list"),
    "heading": ("第一章 總則\n\n範例津貼之金額，每月為新臺幣一百元。", "block shape"),
    "colon": ("有下列情形之一者，不適用：", "not followed by a deeper block"),
    "owner": ("一、未設籍於本國。\n\n二、年滿六十五歲。", "no owner"),
    "count": ("有下列情形之一者，不適用：\n\n二、年滿六十五歲。", "count from one"),
}

MODULE = f"""format: rulespec/v1
module:
  summary: Example allowance.
  source_verification:
    corpus_citation_path: {UNIT}
rules:
  - name: example_allowance_amount
    kind: parameter
    dtype: Money
    unit: TWD
    source: {UNIT}
    versions:
      - effective_from: '0001-01-01'
        formula: 100
"""


@pytest.fixture(autouse=True)
def _fresh_pack_caches():
    pack_runtime.clear_pack_caches()
    yield
    pack_runtime.clear_pack_caches()


def _issues(source_text: str, *, path: str = UNIT) -> tuple[str, ...]:
    profile = vp._numeric_profile_for_citation_path(path)
    analysis = sc.analyze_complete_source_unit(
        MODULE.replace(UNIT, path),
        source_text,
        corpus_citation_path=path,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return tuple(analysis.issues)


def _prompt(tmp_path, *, citation: str = UNIT, source_text: str = BRANCHES_TEXT) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(source_text, encoding="utf-8")
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": citation,
                "resolved_text_sha256": hashlib.sha256(
                    source_text.encode("utf-8")
                ).hexdigest(),
            }
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="1.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
    )


# --- Selection ----------------------------------------------------------------


def test_a_taiwan_path_selects_the_tw_pack_and_its_reader():
    selection = pack_runtime.select_packs(UNIT)

    assert selection.pack_ids == ("tw",)
    assert dict(selection.readers) == {
        "structure": "tw",
        "citation_grammar": "tw",
        "branch_citation": "tw",
    }
    for capability in pack_runtime.READER_FUNCTIONS:
        assert pack_runtime.pack_reader(capability, UNIT) == ("tw", reader)


@pytest.mark.parametrize(
    "path",
    [
        "us/statute/26/21",
        "us-me/manual/snap/301",
        "uk/ukpga/2020/1",
        "de/statute/beispielg/1",
        "twn/statute/z9999999/1",
        "tw-x/statute/z9999999/1",
        "xtw/statute/z9999999/1",
        "TW/statute/z9999999/1",
    ],
)
def test_a_path_outside_tw_selects_no_pack(path):
    selection = pack_runtime.select_packs(path)

    assert selection.pack_ids == ()
    assert pack_runtime.pack_prompt_section(path) == ""
    for capability in pack_runtime.READER_FUNCTIONS:
        assert pack_runtime.pack_reader(capability, path) is None
    assert sc.pack_source_structure_reading(BRANCHES_TEXT, path) is None


@pytest.mark.parametrize(
    "path",
    ["", None, 7, f" {UNIT}", f"{UNIT} ", f"{UNIT}/", f"/{UNIT}", "tw//1", "tw/../1"],
)
def test_a_path_that_is_not_canonical_is_no_pack_target(path):
    """The core passes paths as it holds them; only the canonical one counts."""
    assert pack_runtime.select_packs(path) is None
    assert pack_runtime.pack_prompt_section(path) == ""
    assert pack_runtime.pack_reader("structure", path) is None


@pytest.mark.parametrize(
    "path",
    [
        "tw",
        "tw/statute/z9999999",
        "tw/statute/z9999999/fulu",
        "tw/statute/z9999999/4-1-1",
    ],
)
def test_a_tw_path_that_is_not_an_article_keeps_the_core_reader(path):
    """The pack is selected, but its reader states that it does not read it."""
    text = "(a) The amount is 100.\n(b) Paragraph (a) does not apply to a child.\n"

    assert pack_runtime.select_packs(path).pack_ids == ("tw",)
    assert pack_runtime.pack_reader("structure", path) is None
    assert sc.pack_source_structure_reading(text, path) is None
    assert sc.recognize_source_structure(
        text, corpus_citation_path=path
    ) == sc.recognize_source_structure(
        text, corpus_citation_path=path.replace("tw", "zz", 1)
    )
    assert not any(UNSUPPORTED_CHECK in issue for issue in _issues(text, path=path))


def test_the_core_names_no_pack_module():
    """The core reaches a pack reader through the registry, never by import."""
    harness = Path(sc.__file__).resolve().parent
    for name in ("source_completeness.py", "evals.py", "validator_pipeline.py"):
        text = (harness / name).read_text(encoding="utf-8")
        assert "axiom_encode.packs" not in text
        assert "taiwan_article_structure" not in text


# --- The three reader states --------------------------------------------------


def test_branches_state():
    result = reader.read_structure(BRANCHES_TEXT, UNIT)

    assert result.state == "branches"
    assert result.value == reader.taiwan_article_branches(BRANCHES_TEXT)
    assert [branch.path for branch in result.value] == [
        ("1",),
        ("2",),
        ("2", "1"),
        ("2", "2"),
        ("3",),
    ]
    assert [
        branch.path
        for branch in sc.recognize_source_structure(
            BRANCHES_TEXT, corpus_citation_path=UNIT
        )
    ] == [branch.path for branch in result.value]
    assert not any(UNSUPPORTED_CHECK in issue for issue in _issues(BRANCHES_TEXT))


def test_no_branches_state_is_a_proven_reading():
    result = reader.read_structure(NO_BRANCHES_TEXT, UNIT)

    assert result == ReaderResult("no-branches")
    assert (
        sc.recognize_source_structure(NO_BRANCHES_TEXT, corpus_citation_path=UNIT) == ()
    )
    # The unit goes on: the core checks run without branches.
    assert not any(UNSUPPORTED_CHECK in issue for issue in _issues(NO_BRANCHES_TEXT))


@pytest.mark.parametrize("name", sorted(UNSUPPORTED_TEXTS))
def test_unsupported_state_has_a_reason_and_refuses_the_unit(name):
    text, reason_part = UNSUPPORTED_TEXTS[name]

    result = reader.read_structure(text, UNIT)
    assert result.state == "unsupported"
    assert reason_part in result.reason
    # The old reader gave the same empty result as for "no branches".
    assert reader.taiwan_article_branches(text) == ()
    assert sc.recognize_source_structure(text, corpus_citation_path=UNIT) == ()

    issues = _issues(text)
    assert len(issues) == 1
    assert issues[0].startswith(f"[{UNSUPPORTED_CHECK}] ")
    assert UNIT in issues[0]
    assert result.reason in issues[0]


def test_the_same_text_outside_tw_is_not_refused():
    for text, _reason in UNSUPPORTED_TEXTS.values():
        issues = _issues(text, path="zz/statute/z9999999/1")
        assert not any(UNSUPPORTED_CHECK in issue for issue in issues)


def test_the_refusal_is_a_declared_blocking_check_that_is_not_the_encoders():
    check = get_check(UNSUPPORTED_CHECK)

    assert check.enforcement == BLOCKING
    assert check.cause == "validator"


def test_structure_on_a_path_the_reader_does_not_read_is_unsupported():
    result = reader.read_structure(BRANCHES_TEXT, "tw/statute/z9999999/fulu")

    assert result.state == "unsupported"
    assert "not an article path" in result.reason


def test_citation_grammar_has_two_states():
    found = reader.read_source_citations("第1條第2項第1款", UNIT)
    assert found.state == "branches"
    assert [(item.path, item.kind) for item in found.value] == [
        (("2", "1"), "subparagraph")
    ]
    assert reader.read_source_citations("26 U.S.C. 21(a)", UNIT) == ReaderResult(
        "no-branches"
    )


def test_branch_citation_functions():
    assert reader.branch_citation(UNIT, ("2", "1"), "subparagraph") == "第1條第2項第1款"
    assert reader.branch_level_label(("2", "1"), "subparagraph") == "第2項第1款"
    assert reader.branch_level_label(("2",), "subparagraph") == "第2款"
    assert reader.branch_level_label(("1", "2", "3"), "subparagraph") is None
    assert reader.branch_level_label(("1",), "letter") is None


# --- The prompt ---------------------------------------------------------------


def test_a_taiwan_target_gets_the_pack_guidance_once_after_the_core_rules(tmp_path):
    prompt = _prompt(tmp_path)
    pack_text = (builtin_packs_root() / "tw" / "prompt.md").read_text(encoding="utf-8")

    assert prompt.count("## Pack guidance\n") == 1
    assert f"\n### Pack: tw\n{pack_text.strip()}\n\nMinimal RuleSpec shape:" in prompt
    assert prompt.index("Additional encoding guidance:") < prompt.index(
        "## Pack guidance\n"
    )
    assert prompt.index("=== END SOURCE.TXT ===") < prompt.index("## Pack guidance\n")
    # The text moved; it is not also in the checklist.
    assert prompt.count("A definition paragraph") == 1
    assert "=== BEGIN TAIWAN PARAGRAPH COVERAGE CHECKLIST ===" in prompt


def test_a_text_the_reader_cannot_read_gets_no_checklist(tmp_path):
    prompt = _prompt(tmp_path, source_text=UNSUPPORTED_TEXTS["heading"][0])

    assert "TAIWAN PARAGRAPH COVERAGE CHECKLIST" not in prompt
    assert prompt.count("## Pack guidance\n") == 1


def test_a_target_outside_tw_gets_no_pack_guidance(tmp_path):
    prompt = _prompt(
        tmp_path,
        citation="de/statute/beispielg/1",
        source_text="(1) Der Beispielbetrag beträgt 100 Euro je Monat.\n",
    )

    assert "Pack guidance" not in prompt
    assert "### Pack:" not in prompt
    assert "A definition paragraph" not in prompt


# --- Fail closed --------------------------------------------------------------


def _use_packs_root(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(pack_runtime, "load_registry", lambda: load_registry(root))
    pack_runtime.clear_pack_caches()


def _copy_shipped_packs(tmp_path: Path) -> Path:
    root = tmp_path / "packs"
    shutil.copytree(
        builtin_packs_root(), root, ignore=shutil.ignore_patterns("__pycache__")
    )
    return root


def _assert_every_core_entry_refuses(tmp_path, message: str) -> None:
    for call in (
        lambda: pack_runtime.select_packs(UNIT),
        lambda: pack_runtime.pack_prompt_section(UNIT),
        lambda: pack_runtime.pack_reader("structure", UNIT),
        lambda: sc.recognize_source_structure(BRANCHES_TEXT, corpus_citation_path=UNIT),
        lambda: _issues(BRANCHES_TEXT),
        lambda: _prompt(tmp_path),
    ):
        with pytest.raises(PackError, match=message):
            call()


def test_a_missing_pack_refuses_and_does_not_fall_back(tmp_path, monkeypatch):
    root = _copy_shipped_packs(tmp_path)
    shutil.rmtree(root / "tw")
    _use_packs_root(monkeypatch, root)

    _assert_every_core_entry_refuses(tmp_path, "required packs are missing: tw")
    # The registry is refused as a whole, also for a target that no pack covers.
    with pytest.raises(PackError, match="required packs are missing: tw"):
        pack_runtime.select_packs("us/statute/26/21")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda pack: (pack / "pack.yaml").unlink(), "pack.yaml is not in the pack"),
        (
            lambda pack: (pack / "pack.yaml").write_text(
                (pack / "pack.yaml").read_text() + "model: other\n"
            ),
            "unknown fields: model",
        ),
        (lambda pack: (pack / "prompt.md").unlink(), "prompt.md is not in the pack"),
        (lambda pack: (pack / "reader.py").unlink(), "reader.py is not in the pack"),
        (
            lambda pack: (pack / "prompt.md").write_text("x" * 1501),
            "prompt.max_chars is 1500",
        ),
    ],
)
def test_an_invalid_pack_refuses(tmp_path, monkeypatch, damage, message):
    root = _copy_shipped_packs(tmp_path)
    damage(root / "tw")
    _use_packs_root(monkeypatch, root)

    _assert_every_core_entry_refuses(tmp_path, message)


def test_one_invalid_pack_beside_tw_refuses_every_target(tmp_path, monkeypatch):
    root = _copy_shipped_packs(tmp_path)
    (root / "broken").mkdir()
    _use_packs_root(monkeypatch, root)

    for path in (UNIT, "us/statute/26/21"):
        with pytest.raises(PackError, match="pack broken"):
            pack_runtime.select_packs(path)


def test_a_reader_that_does_not_import_refuses(tmp_path, monkeypatch):
    root = _copy_shipped_packs(tmp_path)
    pack = root / "tw"
    (pack / "reader.py").rename(pack / "absent_reader.py")
    (pack / "pack.yaml").write_text(
        (pack / "pack.yaml")
        .read_text()
        .replace("module: reader", "module: absent_reader")
    )
    _use_packs_root(monkeypatch, root)

    with pytest.raises(PackError, match="absent_reader does not import"):
        pack_runtime.pack_reader("structure", UNIT)
    with pytest.raises(PackError, match="does not import"):
        sc.recognize_source_structure(BRANCHES_TEXT, corpus_citation_path=UNIT)
    with pytest.raises(PackError, match="does not import"):
        _issues(BRANCHES_TEXT)


def test_a_reader_without_an_interface_function_refuses(monkeypatch):
    partial = types.ModuleType("partial_reader")
    partial.reads_path = reader.reads_path
    partial.read_structure = reader.read_structure
    monkeypatch.setattr(pack_runtime.importlib, "import_module", lambda name: partial)

    with pytest.raises(
        PackError,
        match="lacks branch_citation, branch_level_label, read_source_citations",
    ):
        pack_runtime.pack_reader("structure", UNIT)


@pytest.mark.parametrize("returned", [(), None, [], "no-branches", ("branches",)])
def test_a_reader_result_of_another_type_is_not_read_as_no_branches(
    monkeypatch, returned
):
    monkeypatch.setattr(reader, "read_structure", lambda text, path: returned)

    with pytest.raises(PackError, match="must return a ReaderResult"):
        sc.recognize_source_structure(BRANCHES_TEXT, corpus_citation_path=UNIT)
    with pytest.raises(PackError, match="must return a ReaderResult"):
        _issues(BRANCHES_TEXT)


def test_a_reads_path_answer_that_is_not_a_bool_refuses(monkeypatch):
    monkeypatch.setattr(reader, "reads_path", lambda path: "yes")

    with pytest.raises(PackError, match="reads_path must return a bool"):
        pack_runtime.pack_reader("structure", UNIT)


def test_an_unknown_capability_or_function_refuses():
    with pytest.raises(PackError, match="unknown reader capability"):
        pack_runtime.pack_reader("deferral_grammar", UNIT)
    with pytest.raises(PackError, match="is not a structure reader function"):
        pack_runtime.read_with_pack("structure", "branch_citation", UNIT)
