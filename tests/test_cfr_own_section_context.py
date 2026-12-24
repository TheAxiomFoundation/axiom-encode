"""Own-section context for CFR units.

A CFR unit that refers to another paragraph of its own section (`paragraph
(e)(1) of this section`) gets that paragraph's RuleSpec module, or the section
file when the paragraph has no module of its own. The reference grammar is
closed, each path is re-parsed by the corpus resolver, the unit's own module
is never selected, and the added context is bounded.
"""

import json
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from tests.test_cfr_cited_section_context import _DEFERRED, _live, _write
from tests.test_evals import _canonical_rulespec_content_root

UNIT = "us/regulation/7/273/10/e/2/ii"
TARGET = Path("regulations/7-cfr/273/10/e/2/ii.yaml")


@pytest.fixture
def tree(tmp_path):
    root = _canonical_rulespec_content_root(tmp_path / "repos", "us")
    part = root / "regulations" / "7-cfr" / "273"
    files = {
        "10": _write(part / "10.yaml", _live("net_monthly_income")),
        "9": _write(part / "9.yaml", _live("gross_income")),
    }
    _write(part / "10.test.yaml", "[]\n")
    return root, files


def _paths(text: str, unit: str = UNIT) -> list[tuple[str, ...]]:
    group = evals._own_cfr_section_reference_group(unit, text)
    return [] if group is None else list(group.fragment_paths)


class TestOwnSectionReferenceGrammar:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("as calculated in paragraph (e)(1) of this section.", [("e", "1")]),
            ("under Paragraph (a) of this section", [("a",)]),
            (
                "Except as provided in paragraphs (a)(1), (e)(2)(iii) and "
                "(e)(2)(vi) of this section, the allotment",
                [("a", "1"), ("e", "2", "iii"), ("e", "2", "vi")],
            ),
            (
                "paragraphs (c)(1), (c)(2), or (c)(3) of this section",
                [("c", "1"), ("c", "2"), ("c", "3")],
            ),
            (
                "paragraphs (d)(1) through (d)(6) of this section",
                [("d", "1"), ("d", "6")],
            ),
            ("paragraph (e)(1)\nof this section", [("e", "1")]),
            ("the limit in § 273.10(d)(3) applies", [("d", "3")]),
            (
                "paragraph (f) of this section and paragraph (f) of this section",
                [("f",)],
            ),
        ],
    )
    def test_reads_paragraph_references_to_this_section(self, text, expected):
        assert _paths(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "as calculated in paragraph (e)(1).",
            "paragraph (e)(1) of this part",
            "paragraph (e)(1) of that section",
            "subparagraph (e)(1) of this section",
            "clause (e)(1) of this section",
            "paragraph e of this section",
            "paragraph (e)(1), of this section",
            "this section",
            "§ 273.10 applies",
            "§ 273.9(d)(3) applies",
        ],
    )
    def test_does_not_read_forms_outside_the_grammar(self, text):
        assert _paths(text) == []

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            # `(ii)` fits the roman level and the letter level: both are kept.
            (
                "paragraphs (d)(4)(i) and (ii) of this section",
                [("d", "4", "i"), ("d", "4", "ii"), ("ii",)],
            ),
            (
                "paragraphs (c)(1)(i) and (v) of this section",
                [("c", "1", "i"), ("c", "1", "v"), ("v",)],
            ),
            (
                "paragraphs (h)(1)(i)(A) through (i)(3) of this section",
                [("h", "1", "i", "A"), ("i", "3")],
            ),
            (
                "paragraphs (a)(1)(i) and (2) of this section",
                [("a", "1", "i"), ("a", "2")],
            ),
            (
                "paragraphs (a)(1) and (2)(i) of this section",
                [("a", "1"), ("a", "2", "i")],
            ),
            (
                "paragraphs (a)(1)(i)(A)(1) and (2) of this section",
                [("a", "1", "i", "A", "1"), ("a", "1", "i", "A", "2"), ("a", "2")],
            ),
            # No reading: a later item deeper than the six marker levels.
            (
                "paragraphs (a)(1)(i)(A)(1)(i) and (a)(1)(i)(A)(1)(i)(B) of this "
                "section",
                [("a", "1", "i", "A", "1", "i")],
            ),
            # No reading: an upper-case marker after a two-marker path.
            ("paragraphs (a)(1) and (B) of this section", [("a", "1")]),
            ("paragraphs (a)(1) and (2) of this section", [("a", "1"), ("a", "2")]),
            (
                "paragraphs (c)(2)(i)(A) through (C) of this section",
                [("c", "2", "i", "A"), ("c", "2", "i", "C")],
            ),
            (
                "paragraphs (d)(4)(i), (5)(ii) and (iii) of this section",
                [("d", "4", "i"), ("d", "5", "ii"), ("d", "5", "iii"), ("iii",)],
            ),
            # A lower-case letter that is not a roman numeral is a new paragraph.
            (
                "paragraphs (d)(4)(i) and (f) of this section",
                [("d", "4", "i"), ("f",)],
            ),
            # A roman-looking letter after a path with no roman marker is too.
            ("paragraphs (a)(1) and (c) of this section", [("a", "1"), ("c",)]),
            ("paragraphs (a) and (b)(1) of this section", [("a",), ("b", "1")]),
        ],
    )
    def test_a_short_list_item_takes_its_leading_markers_from_the_item_before(
        self, text, expected
    ):
        assert _paths(text, "us/regulation/7/273/10/z") == expected

    @pytest.mark.parametrize(
        "text",
        [
            "paragraph (1) of this section",
            "paragraph (A) of this section",
            "paragraphs (1) and (2) of this section",
        ],
    )
    def test_a_first_item_that_is_not_a_paragraph_letter_is_dropped(self, text):
        assert _paths(text) == []

    @pytest.mark.parametrize(
        "text",
        [
            "paragraph (a)(\u0130)(1) of this section",
            "paragraph (\u0131) of this section",
            "paragraph (\u212a) of this section",
            "paragraph (\u0661) of this section",
        ],
    )
    def test_a_marker_outside_ascii_makes_no_reference(self, text):
        assert _paths(text) == []

    def test_the_keyword_and_the_suffix_ignore_case_and_the_markers_do_not(self):
        assert _paths("PARAGRAPH (e)(1) OF THIS SECTION") == [("e", "1")]
        assert _paths("PARAGRAPHS (a), (b) AND (c) Through (d) OF THIS SECTION") == [
            ("a",),
            ("b",),
            ("c",),
            ("d",),
        ]
        assert _paths(
            "paragraph (c)(2)(i)(A) of this section and "
            "paragraph (c)(2)(i)(a) of this section"
        ) == [("c", "2", "i", "A"), ("c", "2", "i", "a")]

    def test_reading_stops_at_the_path_bound(self, monkeypatch):
        calls = []
        real = evals._corpus_resolver.normalize_corpus_identifier

        def counting(identifier):
            calls.append(identifier)
            return real(identifier)

        monkeypatch.setattr(
            evals._corpus_resolver, "normalize_corpus_identifier", counting
        )
        text = " ".join(f"paragraph (a)({n}) of this section" for n in range(5_000))
        assert len(_paths(text)) == 16
        assert len(calls) < 40

    def test_one_long_list_is_read_one_item_at_a_time(self, monkeypatch):
        read = []
        real = evals._own_section_markers_fit

        def counting(markers, depth):
            read.append(markers)
            return real(markers, depth)

        monkeypatch.setattr(evals, "_own_section_markers_fit", counting)
        text = (
            "paragraphs "
            + ", ".join(f"(a)({n})" for n in range(5_000))
            + " of this section"
        )
        assert len(_paths(text)) == 16
        assert len(set(read)) < 40

    def test_the_tied_reading_at_the_last_marker_depth_comes_first(self, tree):
        root, files = tree
        deep = _write(root / "regulations/7-cfr/273/10/c/1/v.yaml", _live("deep_v"))
        top = _write(root / "regulations/7-cfr/273/10/v.yaml", _live("top_v"))
        selected = evals._select_own_cfr_section_context_files(
            UNIT,
            "paragraphs (c)(1)(i) and (v) of this section",
            root,
            base_selected=[],
            target_rel=TARGET,
        )
        assert selected[:2] == [deep, top]

    def test_paragraph_references_come_before_section_sign_references(self):
        assert _paths("see § 273.10(d)(3) and paragraph (a) of this section") == [
            ("a",),
            ("d", "3"),
        ]

    def test_a_reference_inside_the_unit_is_not_read(self):
        assert _paths("paragraph (e)(2)(ii)(A) of this section") == []
        assert _paths("paragraph (e)(2)(ii) of this section") == []

    def test_an_ancestor_paragraph_is_read(self):
        assert _paths("paragraph (e) of this section") == [("e",)]

    def test_a_section_grain_unit_reads_none(self):
        assert (
            _paths("paragraph (e)(1) of this section", "us/regulation/7/273/10") == []
        )

    @pytest.mark.parametrize(
        "unit", ["us/statute/7/2014/e", "us-ga/manual/dfcs/snap/3415/block-11"]
    )
    def test_a_unit_that_is_not_a_us_cfr_provision_reads_none(self, unit):
        assert _paths("paragraph (e)(1) of this section", unit) == []

    def test_drops_a_path_the_resolver_parses_differently(self, monkeypatch):
        real = evals._corpus_resolver.normalize_corpus_identifier

        def fake(identifier):
            if identifier == "7 CFR 273.10(e)(1)":
                return "us/regulation/7/273/10/e"
            return real(identifier)

        monkeypatch.setattr(evals._corpus_resolver, "normalize_corpus_identifier", fake)
        assert _paths("paragraphs (a) and (e)(1) of this section") == [("a",)]

    def test_keeps_the_first_sixteen_paths(self):
        letters = "abcdfghijklmnopqrs"
        text = " ".join(f"paragraph ({letter}) of this section." for letter in letters)
        assert evals._MAX_OWN_SECTION_REFERENCE_PATHS == 16
        assert _paths(text) == [(letter,) for letter in letters[:16]]

    def test_a_long_space_run_does_not_backtrack(self):
        text = ("paragraph (a)" + " " * 20_000 + "x ") * 20
        assert _paths(text) == []


class TestOwnSectionModules:
    def _select(self, root, text, *, base=(), unit=UNIT, target=TARGET):
        return evals._select_own_cfr_section_context_files(
            unit, text, root, base_selected=list(base), target_rel=target
        )

    def test_falls_back_to_the_section_file(self, tree):
        root, files = tree
        assert self._select(root, "paragraph (e)(1) of this section") == [files["10"]]

    def test_no_reference_selects_nothing(self, tree):
        root, _files = tree
        assert self._select(root, "the maximum allotment for the household") == []

    def test_a_referenced_paragraph_module_comes_before_the_section_file(self, tree):
        root, files = tree
        paragraph = _write(
            root / "regulations/7-cfr/273/10/e/1.yaml", _live("net_income_e1")
        )
        assert self._select(root, "paragraph (e)(1) of this section") == [
            paragraph,
            files["10"],
        ]

    def test_a_missing_paragraph_uses_its_nearest_ancestor_module(self, tree):
        root, files = tree
        ancestor = _write(root / "regulations/7-cfr/273/10/a.yaml", _live("month_rule"))
        assert self._select(root, "paragraph (a)(1) of this section") == [
            ancestor,
            files["10"],
        ]

    def test_the_unit_module_is_never_selected(self, tree):
        root, files = tree
        own = _write(root / TARGET, _live("old_allotment"))
        sibling = _write(
            root / "regulations/7-cfr/273/10/e/2/iii.yaml", _live("sibling_rule")
        )
        selected = self._select(root, "paragraph (e)(2)(iii) of this section")
        assert own not in selected
        assert selected == [sibling, files["10"]]

    def test_a_path_that_holds_only_the_unit_module_uses_the_next_ancestor(self, tree):
        root, files = tree
        _write(root / TARGET, _live("old_allotment"))
        for letter in "abc":
            _write(
                root / f"regulations/7-cfr/273/10/{letter}.yaml",
                _live(f"rule_{letter}"),
            )
        ancestor = _write(root / "regulations/7-cfr/273/10/e.yaml", _live("rule_e"))
        selected = self._select(root, "paragraph (e)(2) of this section")
        assert selected[0] == ancestor
        assert root / TARGET not in selected

    def test_a_deferred_section_file_is_kept_when_nothing_is_live(self, tree):
        root, files = tree
        files["10"].write_text(_DEFERRED)
        assert self._select(root, "paragraph (e)(1) of this section") == [files["10"]]

    def test_an_excluded_section_file_is_not_the_deferred_fallback(self, tree):
        root, files = tree
        files["10"].write_text(_DEFERRED)
        group = evals._CitedCfrSectionGroup("7", "273", "10", (("e", "1"),))
        assert evals._cfr_section_group_context_modules(root, group) == [files["10"]]
        assert (
            evals._cfr_section_group_context_modules(root, group, exclude=files["10"])
            == []
        )

    def test_the_per_section_module_bound_applies(self, tree):
        root, _files = tree
        for letter in "abcdef":
            _write(
                root / f"regulations/7-cfr/273/10/{letter}.yaml",
                _live(f"rule_{letter}"),
            )
        text = "paragraphs (a), (b), (c), (d) and (f) of this section"
        assert [p.stem for p in self._select(root, text)] == ["a", "b", "c", "d"]

    def test_the_bounds_are_stated(self):
        assert evals._MAX_OWN_SECTION_CONTEXT_ADDED_FILES == 16
        assert evals._MAX_OWN_SECTION_CONTEXT_ADDED_CHARS == 96_000

    def test_skips_a_candidate_over_the_character_bound(self, tree, monkeypatch):
        root, files = tree
        monkeypatch.setattr(evals, "_MAX_OWN_SECTION_CONTEXT_ADDED_CHARS", 10)
        assert self._select(root, "paragraph (e)(1) of this section") == []
        assert files["10"].exists()

    def test_counts_transitive_imports_against_the_file_bound(self, tree, monkeypatch):
        root, files = tree
        files["10"].write_text(
            _live("net_monthly_income", imports=("us:regulations/7-cfr/273/9",))
        )
        monkeypatch.setattr(evals, "_MAX_OWN_SECTION_CONTEXT_ADDED_FILES", 1)
        assert self._select(root, "paragraph (e)(1) of this section") == []
        assert self._select(
            root, "paragraph (e)(1) of this section", base=[files["9"]]
        ) == [files["10"]]

    def test_a_section_larger_than_the_cited_bound_is_still_selected(self, tree):
        root, files = tree
        files["10"].write_text(_live("net_monthly_income") + "# " + "x" * 40_000 + "\n")
        assert len(files["10"].read_text()) > evals._MAX_CITED_CFR_CONTEXT_ADDED_CHARS
        assert self._select(root, "paragraph (e)(1) of this section") == [files["10"]]


class TestCitedSelectionIsUnchanged:
    def test_own_section_context_does_not_change_the_cited_modules(
        self, tree, tmp_path
    ):
        root, files = tree
        part = root / "regulations" / "7-cfr" / "273"
        pad = "# " + "x" * 20_000 + "\n"
        files["10"].write_text(_live("net_monthly_income") + pad)
        eleven = _write(
            part / "11.yaml",
            _live("rule_11", imports=("us:regulations/7-cfr/273/10",)) + pad,
        )
        twelve = _write(part / "12.yaml", _live("rule_12") + pad)
        text = "paragraph (e)(1) of this section; § 273.11 and § 273.12"
        # 273.11 with its import of 273.10 is over the cited bound; 273.12 fits.
        assert evals._select_cited_cfr_section_context_files(
            UNIT, text, root, base_selected=[], target_rel=TARGET
        ) == [twelve]
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("openai:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text=text,
            axiom_rules_path=root,
            mode="repo-augmented",
            source_metadata_payload={
                "source_attestation": {"requested_corpus_citation_path": UNIT}
            },
            extra_context_paths=[],
        )
        copied = {
            item["source_path"]
            for item in json.loads(workspace.manifest_file.read_text())["context_files"]
        }
        assert str(twelve) in copied
        assert str(files["10"]) in copied
        assert str(eleven) not in copied

    def test_a_companion_test_another_selector_brought_in_stays(self, tree, tmp_path):
        root, files = tree
        workspace = evals.prepare_eval_workspace(
            citation=UNIT,
            runner=evals.parse_runner_spec("openai:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text="paragraph (e)(1) of this section",
            axiom_rules_path=root,
            mode="repo-augmented",
            source_metadata_payload={
                "source_attestation": {"requested_corpus_citation_path": UNIT}
            },
            extra_context_paths=[files["10"]],
        )
        copied = {
            item["source_path"]
            for item in json.loads(workspace.manifest_file.read_text())["context_files"]
        }
        assert str(files["10"]) in copied
        assert str(files["10"].with_suffix(".test.yaml")) in copied


class TestOwnSectionGuidance:
    def _items(self, root, *paths):
        items = []
        for path in paths:
            relative = evals._context_import_relative_target(path, root)
            items.append(
                evals.EvalContextFile(
                    source_path=str(path),
                    workspace_path=str(Path("context") / relative),
                    import_path=evals._context_import_target(path, relative),
                    kind="implementation_precedent",
                )
            )
        return items

    def test_lists_the_exports_of_the_own_section_module(self, tree):
        root, files = tree
        guidance = evals._format_cited_regulation_context_guidance(
            UNIT,
            "net monthly income as calculated in paragraph (e)(1) of this section",
            self._items(root, files["10"]),
        )
        assert (
            "- Source cites `7 CFR 273.10 (paragraphs of this section)`; copied "
            "context `us:regulations/7-cfr/273/10` exports "
            "`us:regulations/7-cfr/273/10#net_monthly_income`."
        ) in guidance

    def test_the_unit_module_is_not_listed(self, tree):
        root, files = tree
        own = _write(root / TARGET, _live("old_allotment"))
        items = self._items(root, own, files["10"])
        items[0].kind = "existing_target"
        guidance = evals._format_cited_regulation_context_guidance(
            UNIT, "paragraph (e)(1) of this section", items
        )
        assert "273/10/e/2/ii" not in guidance
        assert "us:regulations/7-cfr/273/10#net_monthly_income" in guidance

    def test_a_module_that_imports_the_unit_is_not_listed(self, tree):
        root, files = tree
        ancestor = _write(
            root / "regulations/7-cfr/273/10/e.yaml",
            _live("e_total", imports=("us:regulations/7-cfr/273/10/e/2/ii",)),
        )
        text = "paragraph (e) of this section"
        items = self._items(root, ancestor, files["10"])
        listed = evals._format_cited_regulation_context_guidance(UNIT, text, items)
        assert "us:regulations/7-cfr/273/10/e#e_total" in listed
        guarded = evals._format_cited_regulation_context_guidance(
            UNIT,
            text,
            items,
            target_ref_prefix="us:regulations/7-cfr/273/10/e/2/ii",
        )
        assert "273/10/e#e_total" not in guarded
        assert "us:regulations/7-cfr/273/10#net_monthly_income" in guarded

    def test_a_module_that_reaches_the_unit_through_another_is_not_listed(self, tree):
        root, files = tree
        e3 = _write(
            root / "regulations/7-cfr/273/10/e/3.yaml",
            _live("e3_rule", imports=("us:regulations/7-cfr/273/10/e/2/ii#x",)),
        )
        e1 = _write(
            root / "regulations/7-cfr/273/10/e/1.yaml",
            _live("e1_rule", imports=("us:regulations/7-cfr/273/10/e/3",)),
        )
        guidance = evals._format_cited_regulation_context_guidance(
            UNIT,
            "paragraph (e)(1) of this section",
            self._items(root, e1, e3, files["10"]),
            target_ref_prefix="us:regulations/7-cfr/273/10/e/2/ii",
        )
        assert "e1_rule" not in guidance
        assert "e3_rule" not in guidance
        assert "us:regulations/7-cfr/273/10#net_monthly_income" in guidance

    def test_a_cited_section_module_that_imports_the_unit_is_not_listed(self, tree):
        root, files = tree
        files["9"].write_text(
            _live("gross_income", imports=("us:regulations/7-cfr/273/10/e/2/ii",))
        )
        items = self._items(root, files["9"])
        assert "gross_income" in evals._format_cited_regulation_context_guidance(
            UNIT, "See § 273.9", items
        )
        assert (
            evals._format_cited_regulation_context_guidance(
                UNIT,
                "See § 273.9",
                items,
                target_ref_prefix="us:regulations/7-cfr/273/10/e/2/ii",
            )
            == ""
        )

    def test_no_guidance_without_a_paragraph_reference(self, tree):
        root, files = tree
        assert (
            evals._format_cited_regulation_context_guidance(
                UNIT, "see § 273.10", self._items(root, files["10"])
            )
            == ""
        )


def test_prepare_eval_workspace_copies_the_own_section_module(tree, tmp_path):
    root, files = tree
    workspace = evals.prepare_eval_workspace(
        citation=UNIT,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text=(
            "reduced by 30 percent of the household's net monthly income as "
            "calculated in paragraph (e)(1) of this section."
        ),
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload={
            "source_attestation": {"requested_corpus_citation_path": UNIT}
        },
        extra_context_paths=[],
    )
    manifest = json.loads(workspace.manifest_file.read_text())
    copied = {item["source_path"]: item for item in manifest["context_files"]}
    assert copied[str(files["10"])]["import_path"] == "us:regulations/7-cfr/273/10"
    assert copied[str(files["10"])]["kind"] == "implementation_precedent"
    assert str(files["10"].with_suffix(".test.yaml")) not in copied


def test_prepare_eval_workspace_without_a_reference_copies_no_section_module(
    tree, tmp_path
):
    root, files = tree
    workspace = evals.prepare_eval_workspace(
        citation=UNIT,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="The allotment equals the maximum allotment.",
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload={
            "source_attestation": {"requested_corpus_citation_path": UNIT}
        },
        extra_context_paths=[],
    )
    manifest = json.loads(workspace.manifest_file.read_text())
    assert str(files["10"]) not in {
        item["source_path"] for item in manifest["context_files"]
    }


def _with_source(text: str, citation: str) -> str:
    return text.replace(
        "format: rulespec/v1\n",
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {citation}\n",
        1,
    )


def test_prepare_eval_workspace_leaves_out_a_section_module_that_contains_the_unit(
    tree, tmp_path, monkeypatch
):
    # The load-probe arm is off. The section module whose source contains the
    # unit is still left out, because the compile gate refuses its import; the
    # sibling paragraph module stays, and the note lists the section's names.
    monkeypatch.delenv(evals.CONTEXT_IMPORT_GUARD_ENV, raising=False)
    root, files = tree
    files["10"].write_text(
        _with_source(_live("net_monthly_income"), "us/regulation/7/273/10")
    )
    sibling = _write(
        root / "regulations" / "7-cfr" / "273" / "10" / "e" / "1.yaml",
        _with_source(_live("household_net_income"), "us/regulation/7/273/10/e/1"),
    )
    workspace = evals.prepare_eval_workspace(
        citation=UNIT,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text=(
            "reduced by 30 percent of the household's net monthly income as "
            "calculated in paragraph (e)(1) of this section."
        ),
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload={
            "source_attestation": {"requested_corpus_citation_path": UNIT}
        },
        extra_context_paths=[],
    )
    manifest = json.loads(workspace.manifest_file.read_text())
    copied = {item["source_path"] for item in manifest["context_files"]}
    assert str(sibling) in copied
    assert str(files["10"]) not in copied
    assert str(files["10"].with_suffix(".test.yaml")) not in copied
    assert list(manifest["excluded_import_modules"]) == ["us:regulations/7-cfr/273/10"]
    note = (workspace.root / evals.EXCLUDED_IMPORT_FILE_NAME).read_text()
    assert "`us:regulations/7-cfr/273/10`" in note
    assert "net_monthly_income" in note
    assert "household_net_income" not in note


def test_prepare_eval_workspace_keeps_a_section_module_of_another_section(
    tree, tmp_path, monkeypatch
):
    # Known-bad guard: a module whose source does not contain the unit stays.
    monkeypatch.delenv(evals.CONTEXT_IMPORT_GUARD_ENV, raising=False)
    root, files = tree
    files["10"].write_text(
        _with_source(_live("net_monthly_income"), "us/regulation/7/273/10")
    )
    workspace = evals.prepare_eval_workspace(
        citation="us/regulation/7/273/9/a/1",
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=tmp_path / "out",
        source_text="the net monthly income in § 273.10(e)(1) applies.",
        axiom_rules_path=root,
        mode="repo-augmented",
        source_metadata_payload={
            "source_attestation": {
                "requested_corpus_citation_path": "us/regulation/7/273/9/a/1"
            }
        },
        extra_context_paths=[files["10"]],
    )
    manifest = json.loads(workspace.manifest_file.read_text())
    assert str(files["10"]) in {
        item["source_path"] for item in manifest["context_files"]
    }
    assert "excluded_import_modules" not in manifest
