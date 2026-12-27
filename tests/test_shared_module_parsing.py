"""Module texts parsed once are never shared in a way a reader can see."""

import pytest

from axiom_encode import companion_entities
from axiom_encode.harness import imported_export_evidence as exports

MODULE = "format: rulespec/v1\ninputs:\n- {name: fee, entity: Person}\n"


def entities(path):
    return companion_entities.declared_input_entities(
        path,
        ["fee"],
        resolve_reference=lambda _key: None,
        resolve_import=lambda _key, _path: None,
    )


def test_a_payload_is_parsed_once_and_each_reader_owns_its_copy(monkeypatch):
    exports._parsed.cache_clear()
    first = exports._payload(MODULE)
    first["inputs"][0]["name"] = "changed"
    with monkeypatch.context() as patch:
        patch.setattr(exports.yaml, "load", None)
        assert exports._payload(MODULE)["inputs"] == [
            {"name": "fee", "entity": "Person"}
        ]


@pytest.mark.parametrize("text", ["a: 1\na: 2\n", "a: [\n", "[]", "format: other\n"])
def test_a_refused_payload_stays_refused(text):
    assert exports._payload(text) is None
    assert exports._payload(text) is None


def test_a_changed_module_file_is_read_again(tmp_path):
    path = tmp_path / "module.yaml"
    path.write_text(MODULE)
    assert entities(path) == {"fee": "Person"}
    path.write_text(MODULE.replace("Person", "Household"))
    assert entities(path) == {"fee": "Household"}


def test_a_module_text_is_parsed_once_for_every_case(tmp_path, monkeypatch):
    path = tmp_path / "module.yaml"
    path.write_text(MODULE + "# parsed once\n")
    assert entities(path) == {"fee": "Person"}
    monkeypatch.setattr(companion_entities.yaml, "safe_load", None)
    assert entities(path) == {"fee": "Person"}
