"""A program doesn't load an old file and a new one for a paragraph of it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_pairs import PAIR, REPLACEMENTS
from tests.program_stand_in import without_the_tools  # noqa: F401
from tests.test_program_assemble_check import COMMIT
from tests.test_program_assemble_joins import STATE, Program, _usd

OLD, NEW = f"{STATE}/old.yaml", f"{STATE}/old/a.yaml"


class Pairs(Program):
    """A program of ``root``, which reads two amounts, and a list of replaced files."""

    def read(self, first: str, second: str) -> None:
        self.file("old", _usd("old_amount", "asked"))
        self.file("old/a", _usd("new_amount", "asked"))
        self.file("old/b", _usd("next_amount", "asked"))
        self.file("old/c", _usd("last_amount", "asked"))
        # Who reads the free amount loads the whole file, and the old one with it.
        other = [_usd("other_amount", "old_amount"), _usd("free_amount", "asked")]
        self.file("other", *other, imports=["old#old_amount"])
        formula = " + ".join(name.partition("#")[2] for name in (first, second))
        self.file("root", _usd("out", formula), imports=[first, second])
        self.map()

    def list(self, text: str) -> None:
        file = self.root / REPLACEMENTS
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)

    def pairs(self) -> list[str]:
        found = [one for one in self.assemble().refusals if one.op == PAIR]
        assert [f"refused {PAIR} {one.slot}: {one.reason}" for one in found] == [
            why for why in self.check() if why.startswith(f"refused {PAIR} ")
        ]
        return [f"{one.slot}: {one.reason}" for one in found]


@pytest.fixture
def program(tmp_path: Path, monkeypatch) -> Pairs:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    made = Pairs(tmp_path)
    entry = {
        "sha256": "0" * 64,
        "issue": "x",
        "paragraphs": [NEW, f"{STATE}/old/c.yaml"],
    }
    made.list(yaml.safe_dump({"format": "x", "replacements": {OLD: entry}}))
    return made


OF_OLD, OF_A, OF_B = "old#old_amount", "old/a#new_amount", "old/b#next_amount"


OLDS = [OF_OLD, "other#other_amount", "other#free_amount"]


@pytest.mark.parametrize("old", OLDS)
def test_an_old_file_and_a_new_one_are_refused_together(program: Pairs, old) -> None:
    program.read(old, OF_A)
    why = f"{OLD}: {NEW} replaces a part of it, and the program loads both"
    assert program.pairs() == [why]


def test_each_new_file_of_an_entry_counts(program: Pairs) -> None:
    program.read(OF_OLD, "old/c#last_amount")
    [why] = program.pairs()
    assert f"{STATE}/old/c.yaml replaces a part of it" in why


@pytest.mark.parametrize("names", [(OF_OLD, OF_B), (OF_A, OF_B)])
def test_a_program_with_one_of_the_two_is_not_refused(program: Pairs, names) -> None:
    program.read(*names)
    assert program.reasons() == [] == program.check()


def test_without_a_list_nothing_is_refused(program: Pairs) -> None:
    program.read(OF_OLD, OF_A)
    (program.root / REPLACEMENTS).unlink()
    assert program.reasons() == [] == program.check()


@pytest.mark.parametrize(
    "text",
    [
        *("", "[a]", "a: [", "replacements: x", "replacements: {a: !!bool tru}"),
        *("replacements: {a: {}}", "replacements: {a: {paragraphs: a/b.yaml}}"),
    ],
)
def test_a_list_that_cannot_be_read_refuses_every_program(program: Pairs, text) -> None:
    program.read(OF_A, OF_B)
    program.list(text)
    [why] = program.pairs()
    assert why.startswith(f"{REPLACEMENTS}: the list can't be read")


def test_a_list_that_is_a_link_to_nothing_refuses_too(program: Pairs) -> None:
    program.read(OF_A, OF_B)
    (program.root / REPLACEMENTS).unlink()
    (program.root / REPLACEMENTS).symlink_to("nothing.yaml")
    assert len(program.pairs()) == 1
