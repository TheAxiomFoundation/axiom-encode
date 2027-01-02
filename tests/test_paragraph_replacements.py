"""New files that replace an old one paragraph by paragraph, in the two checks that compare them."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.paragraph_replacements import (
    PARAGRAPH_REPLACEMENTS,
    ReplacementsError,
    listed_paragraphs,
    read_replacements,
)
from axiom_encode.harness.validator_pipeline import (
    find_child_fragment_reencoding_issues,
    find_upstream_placement_issues,
)

OLD = "us/statutes/7/9001.yaml"
NEW = "us/statutes/7/9001/a.yaml"
NEXT = "us/statutes/7/9001/b.yaml"


def _rule(name: str, formula: str, **more: Any) -> dict[str, Any]:
    versions = [{"effective_from": "2026-01-01", "formula": formula}]
    source = "7 U.S.C. 9001(a)(1) and 7 U.S.C. 9001(b)"
    return {"name": name, **more, "source": source, "versions": versions}


def _limit() -> dict[str, Any]:
    return _rule("hours_needed", "20", kind="parameter", dtype="Count")


def _yes(name: str, formula: str) -> dict[str, Any]:
    person = {"entity": "Person", "dtype": "Judgment", "period": "Month"}
    return _rule(name, formula, kind="derived", **person)


class Checkout:
    """A rules repository with one old file and what the two checks say about it."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.law(OLD, _limit(), _yes("works_enough", "weekly_hours >= hours_needed"))

    def law(self, path: str, *rules: dict[str, Any], imports: str = "") -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump({"format": "rulespec/v1", "rules": list(rules)})
        file.write_text(imports + text, encoding="utf-8")

    def new(self, path: str = NEW, imports: str = "") -> None:
        works = _yes("works_or_is_excused", "weekly_hours >= hours_needed or excused")
        self.law(path, _limit(), works, imports=imports)

    def content(self, *paragraphs: str) -> dict[str, Any]:
        digest = hashlib.sha256((self.root / OLD).read_bytes()).hexdigest()
        issue = "https://github.com/an-owner/rulespec-us/issues/1"
        entry = {"sha256": digest, "issue": issue, "paragraphs": list(paragraphs)}
        return {
            "format": "axiom-paragraph-replacements/v1",
            "replacements": {OLD: entry},
        }

    def write(self, text: str | bytes) -> None:
        file = self.root / PARAGRAPH_REPLACEMENTS
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)

    def list(self, *paragraphs: str) -> None:
        self.write(yaml.safe_dump(self.content(*paragraphs)))

    def says(self, path: str = OLD) -> list[str]:
        # One run of the validator reads the files of a checkout once.
        validator_pipeline._rulespec_executable_index_for_roots.cache_clear()
        file = self.root / path
        text, home = file.read_text(encoding="utf-8"), self.root / path.split("/")[0]
        return [
            *find_child_fragment_reencoding_issues(
                text, rules_file=file, policy_repo_path=home
            ),
            *find_upstream_placement_issues(text, rules_file=file),
        ]


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path / "rulespec-us")


def _kinds(issues: list[str]) -> list[str]:
    return [issue.split(":")[0] for issue in issues]


ALL = [
    "Child fragment re-encoded",
    "Child fragment numeric output re-encoded",
    "Upstream placement violation",
]


def test_a_listed_paragraph_is_left_out_of_both_checks(checkout: Checkout) -> None:
    checkout.list(NEW, NEXT)
    assert checkout.says() == []  # Neither of the two is there yet.
    checkout.new()
    assert checkout.says() == []
    (checkout.root / PARAGRAPH_REPLACEMENTS).unlink()
    assert _kinds(checkout.says()) == ALL


def test_without_the_listed_files_the_index_reports_every_copy(
    checkout: Checkout,
) -> None:
    checkout.list(NEW)
    checkout.new()
    assert checkout.says() == []
    file = checkout.root / OLD
    issues = validator_pipeline._find_duplicate_upstream_executable_issues(
        rules=yaml.safe_load(file.read_text(encoding="utf-8"))["rules"],
        rules_file=file,
        rulespec_dependency_roots=None,
    )
    assert _kinds(issues) == ALL[2:]


def test_a_paragraph_that_is_not_listed_is_reported(checkout: Checkout) -> None:
    checkout.list(NEW)
    checkout.new()
    checkout.new(NEXT)
    issues = checkout.says()
    assert _kinds(issues) == ALL
    assert all("9001/b" in issue for issue in issues)


def test_a_file_below_a_listed_one_is_not_listed(checkout: Checkout) -> None:
    checkout.list(NEW)
    checkout.new()
    checkout.new(NEW.replace("a.yaml", "a/1.yaml"))
    issues = checkout.says()
    assert _kinds(issues) == ALL and all("9001/a/1" in issue for issue in issues)


def test_the_entry_ends_when_the_old_file_changes(checkout: Checkout) -> None:
    checkout.list(NEW)
    checkout.new()
    file = checkout.root / OLD
    file.write_text(file.read_text(encoding="utf-8") + "# A word more.\n")
    assert _kinds(checkout.says()) == ALL


def test_the_entry_names_the_next_repair_of_the_old_file(checkout: Checkout) -> None:
    """Before the repair, with it, after it, and when it is undone."""
    checkout.new()
    file = checkout.root / OLD
    old = file.read_text(encoding="utf-8")
    repaired = old + "# A word more.\n"
    entry = checkout.content(NEW)
    digest = hashlib.sha256(repaired.encode()).hexdigest()
    entry["replacements"][OLD]["next_sha256"] = digest
    checkout.write(yaml.safe_dump(entry))
    for text in (old, repaired, old):
        file.write_text(text, encoding="utf-8")
        assert checkout.says() == []
        # Everything else is still reported.
        checkout.new(NEXT)
        assert all("9001/b" in issue for issue in checkout.says()) and checkout.says()
        (checkout.root / NEXT).unlink()
    file.write_text(repaired + "# And one more.\n", encoding="utf-8")
    assert _kinds(checkout.says()) == ALL
    # Once main has the repaired file, its digest is the only one.
    file.write_text(repaired, encoding="utf-8")
    checkout.list(NEW)
    assert checkout.says() == []
    file.write_text(old, encoding="utf-8")
    assert _kinds(checkout.says()) == ALL


@pytest.mark.parametrize(
    "imports",
    [
        "imports:\n  - us:statutes/7/9001#works_enough\n",
        "imports: [us:statutes/7/9001]\n",
        "imports: us:statutes/7/9001\n",
        "imports:\n  - path: us:statutes/7/9001\n",
        "extends: us:statutes/7/9001\n",
    ],
)
def test_a_paragraph_that_imports_the_old_file_is_reported(
    checkout: Checkout, imports: str
) -> None:
    checkout.list(NEW)
    checkout.new(imports=imports)
    assert "Upstream placement violation" in _kinds(checkout.says())


def test_a_paragraph_that_the_old_file_imports_is_reported(checkout: Checkout) -> None:
    imports = "imports:\n  - us:statutes/7/9001/a#works_or_is_excused\n"
    checkout.law(OLD, _limit(), _yes("works", "works_or_is_excused"), imports=imports)
    checkout.list(NEW)
    checkout.new()
    assert _kinds(checkout.says()) == ALL[1:]


THIRD = "us/statutes/7/9500.yaml"
_TO = {path: f"imports: [us:{path[3:-5]}]\n" for path in (OLD, NEW, NEXT, THIRD)}


@pytest.mark.parametrize("through", [NEXT, THIRD])
def test_a_paragraph_that_imports_the_old_file_through_another_is_reported(
    checkout: Checkout, through: str
) -> None:
    other = _rule("other", "1", kind="parameter", dtype="Count")
    checkout.law(through, other)
    checkout.list(NEW, NEXT)
    checkout.new(imports=_TO[through])
    assert checkout.says() == []
    checkout.law(through, other, imports=_TO[OLD])
    assert _kinds(checkout.says()) == ALL


def test_a_paragraph_that_the_old_file_imports_through_another_is_reported(
    checkout: Checkout,
) -> None:
    other = _rule("other", "1", kind="parameter", dtype="Count")
    checkout.law(THIRD, other)
    works = _yes("works_enough", "weekly_hours >= hours_needed")
    checkout.law(OLD, _limit(), works, imports=_TO[THIRD])
    checkout.list(NEW)
    checkout.new()
    assert checkout.says() == []
    checkout.law(THIRD, other, imports=_TO[NEW])
    assert _kinds(checkout.says()) == ALL


@pytest.mark.parametrize(
    "text",
    [
        None,
        b"\xff",
        "[a list]",
        "rules: [",
        "a: !!bool tru",
        "imports: 5",
        "imports: [5]",
        "imports: [us:statutes/7/9999]",
        "imports: ['../9001']",
        "[" * 2000,
    ],
)
def test_a_file_on_the_way_that_cannot_be_read_counts_as_an_import(
    checkout: Checkout, text: str | bytes | None
) -> None:
    other = checkout.root / THIRD
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text("format: rulespec/v1\n", encoding="utf-8")
    checkout.list(NEW)
    checkout.new(imports=_TO[THIRD])
    assert checkout.says() == []
    if text is None:
        other.unlink()
    else:
        other.write_bytes(text.encode() if isinstance(text, str) else text)
    assert _kinds(checkout.says()) == ALL


def test_an_old_file_with_an_import_that_is_not_found_is_reported(
    checkout: Checkout,
) -> None:
    works = _yes("works_enough", "weekly_hours >= hours_needed")
    checkout.law(OLD, _limit(), works, imports=_TO[THIRD])
    checkout.list(NEW)
    checkout.new()
    assert _kinds(checkout.says()) == ALL


def test_files_that_import_each_other_are_followed_once(checkout: Checkout) -> None:
    other = _rule("other", "1", kind="parameter", dtype="Count")
    checkout.law(THIRD, other, imports=_TO[NEXT])
    checkout.law(NEXT, other, imports=_TO[THIRD])
    checkout.list(NEW)
    checkout.new(imports=_TO[THIRD])
    assert checkout.says() == []


def test_a_paragraph_may_import_its_neighbor(checkout: Checkout) -> None:
    checkout.list(NEW, NEXT)
    checkout.new(NEXT)
    checkout.new(imports="imports:\n  - us:statutes/7/9001/b#works_or_is_excused\n")
    assert checkout.says() == []


def test_a_paragraph_that_nobody_can_read_stops_nothing(checkout: Checkout) -> None:
    checkout.new(NEXT)
    (checkout.root / NEW).write_bytes(b"\xff")
    without = checkout.says()
    checkout.list(NEW)
    assert checkout.says() == without != []


def test_a_copy_in_a_file_of_a_state_is_still_reported(checkout: Checkout) -> None:
    checkout.list(NEW)
    checkout.new()
    copy_of_it = "us-co/regulations/1/1.yaml"
    checkout.law(copy_of_it, _limit())
    assert _kinds(checkout.says(copy_of_it)) == ALL[2:]


def test_other_findings_about_the_old_file_stay_the_same(checkout: Checkout) -> None:
    """A waiver names the findings of a file, so a new paragraph may not change them."""

    checkout.new(NEXT)
    before = checkout.says()
    assert _kinds(before) == ALL
    checkout.list(NEW)
    checkout.new()
    assert checkout.says() == before


def _with(**change: Any) -> Callable[[dict[str, Any]], Any]:
    def edit(content: dict[str, Any]) -> None:
        content["replacements"][OLD] |= change

    return edit


def _without(key: str) -> Callable[[dict[str, Any]], Any]:
    return lambda content: content["replacements"][OLD].pop(key) and None


@pytest.mark.parametrize(
    "edit",
    [
        lambda content: content | {"format": "axiom-paragraph-replacements/v2"},
        lambda content: content | {"note": "a word"},
        lambda content: {"replacements": content["replacements"]},
        lambda content: content | {"replacements": [OLD]},
        lambda content: [content],
        lambda content: content["replacements"].update({"statutes/7": None}),
        lambda content: content["replacements"].update({5: None}),
        lambda content: content["replacements"].update({OLD: [5]}),
        _with(note="a word"),
        _with(sha256="0" * 63),
        _with(sha256=None),
        _with(next_sha256="0" * 63),
        _with(next_sha256=None),
        _with(next_sha256=["0" * 64, "1" * 64]),
        lambda content: content["replacements"][OLD].update(
            next_sha256=content["replacements"][OLD]["sha256"]
        ),
        _with(next_sha256="0" * 64, note="a word"),
        _with(issue="see the plan"),
        _with(paragraphs=[]),
        _with(paragraphs=NEW),
        _with(paragraphs=[NEW, NEW]),
        _with(paragraphs=[NEW, 5]),
        _with(paragraphs=[NEW, OLD]),
        _with(paragraphs=[NEW, "us/statutes/7/9002/a.yaml"]),
        _with(paragraphs=[NEW, "us/statutes/7/9001/../9002.yaml"]),
        _with(paragraphs=[NEW, "us/statutes/7/9001/a.test.yaml"]),
        _without("sha256"),
        _without("issue"),
        _without("paragraphs"),
    ],
)
def test_a_list_of_another_form_leaves_out_nothing(
    checkout: Checkout, edit: Callable[[dict[str, Any]], Any]
) -> None:
    checkout.new()
    content = copy.deepcopy(checkout.content(NEW))
    checkout.write(yaml.safe_dump(content))
    assert checkout.says() == []
    changed = edit(content)
    checkout.write(yaml.safe_dump(content if changed is None else changed))
    assert _kinds(checkout.says()) == ALL
    with pytest.raises(ReplacementsError, match=" needs "):
        read_replacements((checkout.root / PARAGRAPH_REPLACEMENTS).read_bytes())


@pytest.mark.parametrize(
    "edit",
    [
        lambda text: text + text,  # Each key twice.
        lambda text: "",
        lambda text: text + "a: [",
        lambda text: b"\xff" + text.encode(),
        lambda text: text + "note: !!bool tru\n",
        lambda text: text + "note: !!timestamp x\n",
        lambda text: text + "note: !!int ''\n",
        lambda text: text + "? [a]\n: b\n",
        lambda text: text + "note: " + "[" * 2000,
    ],
)
def test_a_list_that_nobody_can_read_leaves_out_nothing(
    checkout: Checkout, edit: Callable[[str], str | bytes]
) -> None:
    checkout.new()
    checkout.write(edit(yaml.safe_dump(checkout.content(NEW))))
    assert _kinds(checkout.says()) == ALL
    with pytest.raises(ReplacementsError, match=f"^{PARAGRAPH_REPLACEMENTS} "):
        read_replacements((checkout.root / PARAGRAPH_REPLACEMENTS).read_bytes())


def test_only_a_file_of_a_rules_repository_has_a_list(tmp_path: Path) -> None:
    other = Checkout(tmp_path / "somewhere")
    other.list(NEW)
    other.new()
    text = (other.root / OLD).read_text(encoding="utf-8")
    assert listed_paragraphs(text, other.root / OLD) == frozenset()
