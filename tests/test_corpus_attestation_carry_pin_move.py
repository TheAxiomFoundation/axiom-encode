"""The guard's finding on a signed manifest across a corpus pin move.

Three signed releases on one pin line: the manifests are signed on ``rel-r``
(or ``rel-a``), the protected base pins ``rel-a`` and the change pins
``rel-b``. The real guard runs on the change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from axiom_encode import cli, corpus_resolver
from axiom_encode import corpus_attestation_carry as carry_module
from axiom_encode.corpus_attestation_carry import (
    GUARD_CARRY_PINS_DIFFER,
    GUARD_SWITCH_ON,
    CarryStatus,
    CarryVerdict,
    GuardCarry,
    SuccessorRefusal,
    active_guard_carry,
    guard_pin_move_issues,
)
from axiom_encode.harness import evals
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.repin_allowance import Release
from axiom_encode.validation_waivers import DEFAULT_WAIVER_PATH
from tests import test_corpus_attestation_carry_earlier as earlier
from tests.test_corpus_attestation_carry_earlier import EARLIER, NEW, OLD
from tests.test_corpus_attestation_carry_guard import (
    TOOLCHAIN,
    WORKFLOW,
    _carry_guard,
    _git,
    _write,
)

UNIT, CITED, IMPORTED, STUB = (
    "us/statute/26/1",
    "us/statute/26/2",
    "us/statute/7/9",
    "us/statute/42/3",
)
MODULE = "us/statutes/26/1.yaml"
IMPORT = "us/statutes/7/9/b.yaml"
MANIFEST = ".axiom/encoding-manifests/us/statutes/26/1.json"
IMPORT_MANIFEST = ".axiom/encoding-manifests/us/statutes/7/9/b.json"
AMENDMENT = {
    "document_type": "amendment",
    "amendment_targets": [UNIT],
}
# One row for each scope; ``x2`` holds another text at the citation of ``x``.
ROWS = {
    "unit": (UNIT, "words", None),
    "unit2": (UNIT, "other words", None),
    "cited": (CITED, "text", None),
    "cited2": (CITED, "text two", None),
    "cited3": (CITED, "text three", None),
    "amount": (CITED, "The amount is ten dollars.", None),
    "amount-moved": (CITED, "The amount is ten dollars.", None),
    "amount-changed": (CITED, "The amount is twelve dollars.", None),
    "imported": (IMPORTED, "nine", None),
    "imported2": (IMPORTED, "nine two", None),
    "stub": (STUB, "three", None),
    "stub2": (STUB, "three two", None),
    "below": (f"{IMPORTED}/b", "a row at the module's own path", None),
    "amends": ("us/statute/pl-119-99/sec-5", "Strike one, insert two.", AMENDMENT),
    "other": ("us/statute/15/8", "unrelated", None),
}
SIGNED = ("unit", "cited", "imported", "stub")


def _scopes(*names: str) -> list[tuple[str, str, str]]:
    return [("us", "statute", f"2026-{name}") for name in names]


def _swap(old: str, new: str) -> tuple[str, ...]:
    return tuple(new if name == old else name for name in SIGNED)


def _add_a_comment(repo: Path) -> None:
    with (repo / MODULE).open("a") as file:
        file.write("# A comment.\n")


def _link_the_pin(repo: Path) -> None:
    (repo / TOOLCHAIN).rename(repo / ".axiom/pin.toml")
    (repo / TOOLCHAIN).symlink_to("pin.toml")


def _named(issues) -> dict[str, str]:
    """The reason of each finding of the check, by manifest."""

    found = [
        str(issue)
        for issue in issues
        if getattr(issue, "check", None) == GUARD_CARRY_PINS_DIFFER.id
    ]
    named = {}
    for text in found:
        label, _, rest = text.partition(" names neither corpus pin, ")
        named[label] = rest.partition("read the same at both: ")[2]
    assert len(named) == len(found)
    return named


@pytest.mark.parametrize(
    ("name", "digest", "is_a_pin"),
    [
        ("rel-a", "1", True),
        ("rel-b", "2", True),
        ("rel-a", "2", False),
        ("rel-r", "1", False),
        (None, None, False),
    ],
)
def test_a_manifest_names_a_pin_by_its_name_and_digest(name, digest, is_a_pin):
    pins = Release("rel-a", "1"), Release("rel-b", "2")
    carry = GuardCarry(Path("."), *pins, None, None, {"reason": "why"})
    attestation = {"corpus_release": name, "corpus_release_content_sha256": digest}
    with active_guard_carry(carry):
        issues = guard_pin_move_issues(attestation, {}, manifest_label="a.json")
    assert _named(issues) == ({} if is_a_pin else {"a.json": "why"})


class TestPinMove:
    _keys = earlier.TestEarlierReleaseEndToEnd._keys
    _commit = earlier.TestEarlierReleaseEndToEnd._commit

    def _build(
        self,
        tmp_path: Path,
        *,
        base=SIGNED,
        new=(*SIGNED, "other"),
        signed=SIGNED,
        import_signed_on="rel-r",
        new_time=NEW,
        nested=False,
        base_edit=None,
        module_tail="rules: []\n",
        edit=None,
    ):
        from tests.test_cli import TEST_VALIDATION_WAIVER_TEXT, _signed_manifest_payload

        corpus, repo = tmp_path / "axiom-corpus", tmp_path / "rulespec-us"
        for name, (path, body, metadata) in ROWS.items():
            row = {"citation_path": path, "body": body}
            row.update({"metadata": metadata} if metadata else {})
            if path == CITED:
                # The document that each release signs for the scope.
                source = f"sources/us/statute/2026-{name}/fixture-source.txt"
                row["source_path"] = source
            _write(corpus, *_scopes(name), [row])
        selectors = corpus / "manifests/releases"
        selectors.mkdir(parents=True)
        for name, scopes, text in (
            ("rel-r", signed, "First cut."),
            ("rel-a", base, "Successor to rel-r on the pin line."),
        ):
            (selectors / f"{name}.json").write_bytes(
                earlier._selector(name, _scopes(*scopes), text)
            )
        _git(corpus, "init", "-q")
        (corpus / ".gitignore").write_text("/data/\n/releases/\n")
        commit = self._commit(corpus, "selectors")
        release = {
            name: earlier._local(corpus, name, _scopes(*scopes), time, commit)
            for name, scopes, time in (
                ("rel-r", signed, EARLIER),
                ("rel-a", base, OLD),
                ("rel-b", new, new_time),
            )
        }
        (repo / ".axiom").mkdir(parents=True)
        _git(repo, "init", "-q")
        ledger = TEST_VALIDATION_WAIVER_TEXT.encode()
        (repo / DEFAULT_WAIVER_PATH).write_bytes(ledger)
        waiver = hashlib.sha256(ledger).hexdigest()

        def toolchain(name: str) -> str:
            return (
                f'[toolchain]\naxiom_corpus_release = "{name}"\n'
                "axiom_corpus_release_content_sha256 = "
                f'"{release[name].content_sha256}"\n'
                f'validation_waiver_set_sha256 = "{waiver}"\n'
            )

        def write(path: str, text: str) -> None:
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text)

        def sign(path: str, label: str, citation: str, name: str, imports, tail):
            unit = resolve_corpus_source_unit(citation, release[name])
            attestation = dict(unit.source_attestation)
            attestation["generation_input_sha256"] = attestation["resolved_text_sha256"]
            attestation["rulespec_root"] = "rulespec-us/us"
            write(
                path,
                f"format: rulespec/v1\n{imports}module:\n  source_verification:\n"
                f"    corpus_citation_path: {citation}\n"
                f"    source_sha256: {attestation['source_sha256']}\n{tail}",
            )
            digest = hashlib.sha256((repo / path).read_bytes()).hexdigest()
            payload = {
                "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
                "backend": "codex",
                "source_attestation": attestation,
                "applied_files": [{"path": path, "sha256": digest}],
                "validation_waiver_set_sha256": waiver,
            }
            if nested:
                payload["replacement_manifest"] = {"source_attestation": attestation}
                payload["applied_files"] += [
                    {"path": DEFAULT_WAIVER_PATH, "sha256": "0" * 64},
                    {"path": TOOLCHAIN, "sha256": "0" * 64},
                    {"path": "us/statutes/26/9.yaml", "deleted": True},
                ]
            write(label, json.dumps(_signed_manifest_payload(payload)) + "\n")
            (repo / label).chmod(0o644)

        write(TOOLCHAIN, toolchain("rel-a"))
        write(
            WORKFLOW,
            f'[workflow_toolchain]\naxiom_encode_ref = "{"a" * 40}"\n'
            f'corpus_attestation_carry = "{GUARD_SWITCH_ON}"\n',
        )
        write("us/statutes/42/3.yaml", "format: rulespec/v1\nmodule:\n  status: stub\n")
        sign(IMPORT, IMPORT_MANIFEST, IMPORTED, import_signed_on, "", "rules: []\n")
        sign(
            MODULE,
            MANIFEST,
            UNIT,
            "rel-r",
            "imports:\n  - us:statutes/7/9/b\n  - us:statutes/42/3\n",
            f"  context:\n    corpus_citation_path: {CITED}\n{module_tail}",
        )
        if base_edit is not None:
            base_edit(repo)
        self.base = self._commit(repo, "base")
        self.repo, self.corpus, self.release = repo, corpus, release
        (repo / TOOLCHAIN).unlink()
        write(TOOLCHAIN, toolchain("rel-b"))
        if edit is not None:
            edit(repo)
        self._commit(repo, "re-pin")

    def _issues(self, **options) -> list:
        self.report: dict = {}
        return _carry_guard(
            self.repo,
            corpus_path=self.corpus,
            base_ref=self.base,
            attestation_carry_report=self.report,
            **{"all_files": True, **options},
        )

    def test_a_manifest_that_carries_has_no_finding(self, tmp_path):
        self._build(tmp_path)
        assert _named(self._issues()) == {}
        assert self.report["refused"] == {}
        assert self.report["carried"] == [MANIFEST, IMPORT_MANIFEST]

    @pytest.mark.parametrize(
        ("options", "status"),
        [
            # The cited text differs from the signed one, at both pins alike.
            (
                {"base": _swap("cited", "cited2"), "new": _swap("cited", "cited2")},
                "context-changed",
            ),
            # The signed release holds no row for an imported module.
            (
                {"signed": ("unit", "cited", "stub"), "import_signed_on": "rel-a"},
                "context-changed",
            ),
            ({"nested": True}, "embedded-attestation"),
            ({"base_edit": _add_a_comment}, "not-in-head-tree"),
        ],
        ids=[
            "cited-text",
            "import-not-in-the-signed-release",
            "nested-manifest",
            "module-with-a-later-comment",
        ],
    )
    def test_a_refused_manifest_whose_texts_are_equal_at_both_pins_is_not_named(
        self, tmp_path, options, status
    ):
        new = (*options.pop("new", SIGNED), "other")
        self._build(tmp_path, new=new, **options)
        assert _named(self._issues()) == {}
        assert self.report["refused"][MANIFEST] == status

    @pytest.mark.parametrize("cited", ["cited", "cited2"])
    def test_the_signed_release_is_not_needed(self, tmp_path, monkeypatch, cited):
        self._build(tmp_path, new=(*_swap("cited", cited), "other"))

        def assert_decided_without_it() -> None:
            assert list(_named(self._issues())) == [MANIFEST] * (cited == "cited2")
            assert set(self.report["refused"].values()) == {"not-in-lineage"}

        with monkeypatch.context() as patch:
            patch.setattr(carry_module, "MAX_EARLIER_RELEASES", 0)
            assert_decided_without_it()
        Path(self.release["rel-r"].release_object_path).unlink()
        assert_decided_without_it()

    @pytest.mark.parametrize(
        ("options", "reasons"),
        [
            ({"new": _swap("unit", "unit2")}, {MANIFEST: "unit-missing"}),
            ({"new": (*SIGNED, "amends")}, {MANIFEST: "unit-changed"}),
            ({"new": _swap("cited", "cited2")}, {MANIFEST: CITED}),
            (
                {"base": _swap("cited", "cited2"), "new": _swap("cited", "cited3")},
                {MANIFEST: CITED},
            ),
            (
                {"new": _swap("imported", "imported2")},
                {MANIFEST: IMPORTED, IMPORT_MANIFEST: "unit-missing"},
            ),
            ({"new": _swap("stub", "stub2")}, {MANIFEST: STUB}),
            ({"new": (*SIGNED, "below")}, {IMPORT_MANIFEST: f"{IMPORTED}/b reads"}),
            ({"new": _swap("cited", "cited2"), "nested": True}, {MANIFEST: CITED}),
        ],
        ids=[
            "unit",
            "instrument-that-amends-the-unit",
            "cited-text",
            "cited-text-that-differs-in-all-three-releases",
            "text-of-an-imported-module",
            "text-of-an-imported-stub",
            "row-at-the-module-path",
            "nested-manifest",
        ],
    )
    def test_a_manifest_whose_texts_differ_between_the_pins_is_named(
        self, tmp_path, options, reasons
    ):
        self._build(tmp_path, **options)
        named = _named(self._issues())
        assert list(named) == sorted(reasons)
        assert all(reason in named[label] for label, reason in reasons.items())
        assert self.report["guard_passed"] is False

    # At the citation, the release that the manifest names holds another text
    # than the base pin, or the same one.
    @pytest.mark.parametrize("signed", ["cited", "amount"])
    def test_a_manifest_whose_cited_text_only_moved_between_the_pins_is_not_named(
        self, tmp_path, signed
    ):
        self._build(
            tmp_path,
            signed=_swap("cited", signed),
            base=_swap("cited", "amount"),
            new=(*_swap("cited", "amount-moved"), "other"),
        )
        assert _named(self._issues()) == {}
        refused = {MANIFEST: "context-changed"} if signed == "cited" else {}
        assert self.report["refused"] == refused

    @pytest.mark.parametrize("signed", ["cited", "amount"])
    def test_a_manifest_whose_cited_text_moved_with_another_word_is_named(
        self, tmp_path, signed
    ):
        self._build(
            tmp_path,
            signed=_swap("cited", signed),
            base=_swap("cited", "amount"),
            new=(*_swap("cited", "amount-changed"), "other"),
        )
        ((label, reason),) = _named(self._issues()).items()
        assert label == MANIFEST
        assert reason.startswith(
            f"context-changed: {CITED} resolves differently in the two releases; "
            f"{SuccessorRefusal.TEXT_DIFFERS.value}: "
        )
        assert self.report["refused"] == {MANIFEST: "context-changed"}

    def test_a_manifest_that_names_the_base_pin_is_not_named(self, tmp_path):
        new = _swap("imported", "imported2")
        self._build(tmp_path, new=new, import_signed_on="rel-a")
        assert list(_named(self._issues())) == [MANIFEST]
        assert self.report["refused"][IMPORT_MANIFEST] == "unit-missing"

    @pytest.mark.parametrize(
        ("options", "reason"),
        [
            (
                {"edit": lambda repo: (repo / "README.md").write_text("x\n")},
                "the change touches files other than the corpus pin",
            ),
            (
                {"new_time": "2026-06-15T00:00:00Z"},
                "the base pin was not signed before the new pin",
            ),
            (
                {"base_edit": _link_the_pin},
                "cannot inspect the change: ValueError: unsupported change",
            ),
        ],
        ids=["another-file", "pin-that-moves-back", "base-pin-that-is-a-link"],
    )
    def test_a_pin_move_without_a_carry_names_each_manifest_of_another_release(
        self, tmp_path, options, reason
    ):
        self._build(tmp_path, **options)
        named = _named(self._issues())
        assert list(named) == [MANIFEST, IMPORT_MANIFEST]
        assert all(why.startswith(reason) for why in named.values())
        assert self.report["active"] is False

    def test_the_finding_gives_the_manifest_and_the_reason(self, tmp_path):
        self._build(
            tmp_path,
            import_signed_on="rel-a",
            edit=lambda repo: (repo / "README.md").write_text("x\n"),
        )
        # The other manifest names the base pin.
        assert [
            str(issue)
            for issue in self._issues()
            if getattr(issue, "check", None) == GUARD_CARRY_PINS_DIFFER.id
        ] == [
            f"{MANIFEST} names neither corpus pin, and what it rests on is not "
            "shown to read the same at both: the change touches files other than "
            "the corpus pin"
        ]

    @pytest.mark.parametrize("cited", ["cited", "cited2"])
    def test_the_pins_are_compared_when_the_change_turns_the_switch_off(
        self, tmp_path, cited
    ):
        def edit(repo: Path) -> None:
            path = repo / WORKFLOW
            path.write_text(path.read_text().replace(GUARD_SWITCH_ON, "off"))

        self._build(tmp_path, new=_swap("cited", cited), edit=edit)
        assert list(_named(self._issues())) == [MANIFEST] * (cited == "cited2")

    def test_a_run_without_a_pin_move_has_no_finding(self, tmp_path):
        self._build(tmp_path, new=_swap("cited", "cited2"))
        assert list(_named(self._issues())) == [MANIFEST]
        # A change that keeps the pin.
        self.base = _git(self.repo, "rev-parse", "HEAD")
        (self.repo / "README.md").write_text("x\n")
        self._commit(self.repo, "another change")
        assert _named(self._issues()) == {}

    def test_a_new_pin_that_cannot_be_read_is_refused_by_the_guard(self, tmp_path):
        self._build(tmp_path, edit=lambda repo: (repo / TOOLCHAIN).unlink())
        (issue,) = self._issues()
        assert issue.startswith("RuleSpec corpus/toolchain binding is invalid: ")

    @pytest.mark.parametrize(
        ("options", "reason"),
        [
            (
                {"base": SIGNED[1:], "new": SIGNED[1:]},
                "the comparison failed: ValueError: No local corpus source text",
            ),
            (
                {"module_tail": "rules: []\nrules: []\n"},
                f"applied file {MODULE} is not strict YAML: ",
            ),
            (
                {"base_edit": lambda repo: (repo / MODULE).unlink()},
                f"applied file {MODULE} is not a regular file",
            ),
        ],
        ids=[
            "unit-that-the-pins-lack",
            "module-that-is-not-strict-yaml",
            "module-that-is-not-there",
        ],
    )
    def test_texts_that_cannot_be_compared_are_a_finding(
        self, tmp_path, options, reason
    ):
        self._build(tmp_path, **options)
        assert _named(self._issues())[MANIFEST].startswith(reason)

    def test_a_comparison_that_proves_nothing_is_a_finding(self, tmp_path, monkeypatch):
        self._build(tmp_path)

        def fail(*_args, **_kwargs):
            raise RuntimeError("no reading")

        for name, replacement, reason in (
            (
                "classify_attestation_carry",
                lambda *_a, **_k: CarryVerdict(CarryStatus.CARRIED),
                "carried: ",
            ),
            (
                "classify_attestation_carry",
                fail,
                "the comparison failed: RuntimeError: no reading",
            ),
            ("_imported_binding_problem", lambda *_a: "another blob", "another blob"),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(carry_module, name, replacement)
                assert _named(self._issues()) == {
                    MANIFEST: reason,
                    IMPORT_MANIFEST: reason,
                }

    def test_the_comparison_reads_no_waiver_ledger_and_each_text_once(
        self, tmp_path, monkeypatch
    ):
        self._build(tmp_path, nested=True)
        files, texts = [], []

        def counted(module, name: str, seen: list, key) -> None:
            function = getattr(module, name)

            def call(*args):
                seen.append(key(*args))
                return function(*args)

            monkeypatch.setattr(module, name, call)

        counted(
            carry_module,
            "_bound_references",
            files,
            lambda _root, holder, *_: tuple(
                item["path"] for item in holder["applied_files"]
            ),
        )
        for module, name in (
            (evals, "resolve_corpus_source_unit"),
            (corpus_resolver, "local_corpus_row_is_repealed"),
        ):
            counted(
                module, name, texts, lambda path, local, n=name: (n, path, local.name)
            )
        self._issues()
        deleted = "us/statutes/26/9.yaml"
        assert set(files) == {(p, TOOLCHAIN, deleted) for p in (MODULE, IMPORT)}
        assert {local for _name, _path, local in texts} == {"rel-a", "rel-b"}
        assert len(texts) == len(set(texts))
