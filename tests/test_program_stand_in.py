"""The stand-in for composer and engine gives the same numbers as the two."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import dated_rule_join
from axiom_encode import program_assemble as pa
from axiom_encode.program_amounts import numbers_reached
from axiom_encode.program_compiled import DERIVED, RELATION, Tools, compile_program
from axiom_encode.program_year_join import CHECKOUT_RULE_PATH
from tests.program_stand_in import stand_in
from tests.test_program_amounts import PAGES, _file, _made
from tests.test_program_assemble_check import COMMIT
from tests.test_program_stops import FORMS, HELPERS, Program


def _program(folder: Path) -> tuple[Path, Path]:
    """A program with each thing that the stand-in knows."""

    root, file = folder / "rulespec-us", folder / "program.yaml"
    rule = root / CHECKOUT_RULE_PATH
    rule.parent.mkdir(parents=True)
    rule.write_bytes(Path(dated_rule_join.__file__).read_bytes())
    periods = []
    for page, amount, year in (("one", 310, 2026), ("two", 340, 2027)):
        days = f"{year}-01-01", f"{year}-12-31"
        _file(root, page, _made("part", amount, days[0]))
        period = {"from": days[0], "to": days[1], "source": "its first line"}
        periods.append(period | {"modules": [f"{PAGES}/{page}"]})
    series = {"format": dated_rule_join.SERIES_FORMAT}
    series["series"] = [{"id": "yearly-table", "periods": periods}]
    declared = root / dated_rule_join.SERIES_PATH
    declared.parent.mkdir(parents=True)
    declared.write_text(json.dumps(series))
    table = {"effective_from": "2018-01-01", "values": {1: 332, 2: 478}}
    rates = {"name": "rates", "kind": "parameter", "dtype": "Money", "unit": "USD"}
    _file(root, "table", rates | {"indexed_by": "size", "versions": [table]})
    people = {"name": "member_of_home", "kind": "data_relation"}
    people["data_relation"] = {"arity": 2, "arguments": ["Person", "Household"]}
    filters = {"arity": 2, "entity": "Household"}
    filters["source_relation"] = f"{PAGES}/root#relation.member_of_home"
    filters |= {"member_relation": "senior_of_home"}
    filters |= {"slot_entities": ["Person", "Household"]}
    seniors = {"name": "seniors", "kind": "derived_relation"}
    version = {"effective_from": "2018-01-01", "effective_to": "2019-12-31"}
    seniors |= {"derived_relation": filters}
    seniors |= {"versions": [version | {"formula": "age >= 62"}]}
    sets = {"name": "local_sets_base", "kind": "source_relation"}
    sets["source_relation"] = {
        "type": "sets",
        "basis": {"delegation": f"{PAGES}/base#base_limit"},
        "target": f"{PAGES}/base#base_limit",
        "value": f"{PAGES}/root#local_limit",
    }
    _file(root, "base", _made("base_limit", 110))
    formula = (
        "match status:\n    1 => part + rates[size]\n    2 => base_limit * -0.5\n"
        "    _ => if len(seniors) > 0: max(0, pay) else: 0"
    )
    rules = (_made("result", formula), _made("local_limit", 455))
    imports = ["one", "two", "table", "base"]
    _file(root, "root", *rules, people, seniors, sets, imports=imports)
    entry = {"name": "out", "pattern": "derived_formula", "entity": "Household"}
    entry |= {"dtype": "Money", "period": "Month", "unit": "USD"}
    entry |= {"effective_from": "2018-01-01", "formula": "result + 221"}
    spec = {"program": "us-xx/relief", "period": "2027-01", "outputs": ["out"]}
    spec |= {"scope": {"state": ["policies/manual/root"]}, "transformations": [entry]}
    file.write_text(yaml.safe_dump(spec))
    return root, file


@pytest.mark.parametrize("year", ["2026", "2027"])
def test_the_engine_and_its_stand_in_read_the_same(
    tmp_path: Path, real_program_tools, year: str
) -> None:
    root, file = _program(tmp_path)
    tools = Tools(real_program_tools.composer, real_program_tools.program_engine)
    real, stand = (
        {
            (one.rule or one.item[1]): sorted(
                float(n.says) for n in one.version.numbers
            )
            for one in numbers_reached(
                build(root, file, tools), ["out"], f"{year}-01-01", f"{year}-12-31"
            )
        }
        for build in (compile_program, stand_in)
    )
    assert real[f"{PAGES}/one#part"] == [340.0 if year == "2027" else 310.0]
    assert real[f"{PAGES}/base#base_limit"] == [455.0]
    assert len(real) == 6
    assert stand == real


def test_both_build_the_assemblers_own_rules_alike(
    tmp_path: Path, monkeypatch, real_program_tools, real_assembled_composer
) -> None:
    """A stop, a check, a list and an answer, as the assembler writes them."""

    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)
    program = Program(tmp_path)
    program.file("root", *HELPERS, FORMS["help"])
    program.map(outputs=("help",))
    slot_map = pa.load_slot_map(program.slots)
    assembly = pa.assemble(slot_map, *pa._load_inputs(program.root, slot_map))
    file = tmp_path / "program.yaml"
    file.write_bytes(assembly.text)
    tools = Tools(real_assembled_composer, real_program_tools.program_engine)
    built = [make(program.root, file, tools) for make in (compile_program, stand_in)]
    for entry in assembly.spec["transformations"]:
        kind = RELATION if entry["pattern"] == "derived_relation" else DERIVED
        real, stand = (
            [
                (one.begins, one.ends, [n.says for n in one.numbers], {*one.reads})
                for one in program.versions((kind, entry["name"]))
            ]
            for program in built
        )
        assert stand == real, entry["name"]
        if kind == DERIVED:
            rules = [program.rule((kind, entry["name"])) for program in built]
            for field in ("unit", "source"):
                assert rules[0][field] == rules[1][field] == entry.get(field)
