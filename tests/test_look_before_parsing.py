"""Compare the two text filters with the unfiltered scans on tiny checkouts."""

import pytest
import yaml

from axiom_encode import cli, scan_memo
from axiom_encode.harness import dependency_stubs as concepts
from axiom_encode.harness import validator_pipeline as validator

_ALPHA = "alpha_concept"
_DEFINITION = 'The "canonical alpha concept" means something.'
_ESCAPED = r'"The \"canonical alpha concept\" \x6deans something."'
_INDEX = validator._rulespec_executable_index_for_roots


def _module(name=_ALPHA, summary="Just a summary."):
    name_line = "" if name is None else f"    name: {name}\n"
    return (
        "format: rulespec/v1\n"
        f"module:\n  summary: {summary}\n"
        "rules:\n"
        "  - kind: derived\n"
        f"{name_line}"
        "    entity: Person\n"
        "    period: Year\n"
        "    dtype: Boolean\n"
        "    versions:\n"
        "      - formula: income_limit * 7\n"
    )


def _rules(name):
    return yaml.safe_load(_module(name))["rules"]


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "rulespec-us" / "us"
    (root / "statutes").mkdir(parents=True)
    return root


@pytest.fixture
def parsed(monkeypatch):
    texts = []
    load = scan_memo._safe_load_with_node

    def count(content, *args, **kwargs):
        texts.append(content)
        return load(content, *args, **kwargs)

    monkeypatch.setattr(scan_memo, "_safe_load_with_node", count)
    return texts


@pytest.fixture
def same(monkeypatch):
    """Run independent scans, comparing exceptions as well as return values."""

    def compare(call, error=None):
        results = []
        for enabled in ("0", "1"):
            monkeypatch.setenv(scan_memo.SCAN_CACHE_ENVIRONMENT_VARIABLE, enabled)
            _INDEX.cache_clear()
            scan_memo.clear_scan_memos()
            if error is None:
                results.append(call())
            else:
                with pytest.raises(error) as exc:
                    call()
                results.append((type(exc.value), str(exc.value)))
        assert results[0] == results[1]
        return results[1]

    yield compare
    _INDEX.cache_clear()
    scan_memo.clear_scan_memos()


def _scan(root):
    return concepts.resolve_canonical_concepts_from_text(
        "A canonical alpha concept applies.",
        root,
        current_file=root / "statutes/own.yaml",
    )


def _check(root, rules, path="statutes/own.yaml"):
    return validator._find_duplicate_upstream_executable_issues(
        rules=rules, rules_file=root / path, rulespec_dependency_roots=()
    )


def test_skip_non_definition(root, same, parsed):
    text = _module(summary=_DEFINITION)
    (root / "statutes/a.yaml").write_text(text)
    (root / "statutes/b.yaml").write_text(_module("other"))
    assert same(lambda: _scan(root))
    assert parsed == [text]


@pytest.mark.parametrize(
    "summary",
    [
        _DEFINITION,
        _DEFINITION.replace("means", "MEANS"),
        _DEFINITION.replace("means", "meanſ"),
        '|\n    The "canonical alpha concept"\n    means something.',
        _ESCAPED,
        f"&definition {_DEFINITION}\n  summary: *definition",
    ],
)
def test_definition_forms(root, same, summary):
    text = _module(summary=summary)
    if summary.startswith("&"):
        text = text.replace("summary: &", "original: &")
    (root / "statutes/a.yaml").write_text(text)
    assert [c.term for c in same(lambda: _scan(root))] == ["canonical alpha concept"]


def test_invalid_yaml(root, same):
    (root / "statutes/a.yaml").write_text(f'"""{_DEFINITION}"""\nrules: [\n')
    assert same(lambda: _scan(root)) == []


def test_validate_before_filter(root, same):
    target = root / "elsewhere.yaml"
    target.write_text(_module())
    (root / "statutes/a.yaml").symlink_to(target)
    same(lambda: _scan(root), concepts.UnsafeRulespecContextPath)


def test_decode_before_filter(root, same):
    (root / "statutes/a.yaml").write_bytes(b"\xff")
    same(lambda: _scan(root), UnicodeDecodeError)


def test_only_matching_module(root, same, parsed):
    for name in ("other", _ALPHA, "third"):
        (root / f"statutes/{name}.yaml").write_text(_module(name))
    assert same(lambda: _check(root, _rules(_ALPHA)))
    assert parsed == [_module()]


@pytest.mark.parametrize(
    "name", ["yes", ".NaN", "1_000", None, r'"\x61lpha_concept"', "alpha-beta"]
)
def test_indirect_name(root, same, name):
    (root / "statutes/a.yaml").write_text(_module(name))
    assert same(lambda: _check(root, _rules(name)))


def test_whole_word(root, same, parsed):
    (root / "statutes/a.yaml").write_text(_module("base_rate"))
    assert same(lambda: _check(root, _rules("rate"))) == []
    assert parsed == []


@pytest.mark.parametrize("order", ["az", "za"])
def test_first_match(root, same, order):
    for i, letter in enumerate(order):
        (root / f"statutes/{letter}.yaml").write_text(_module() + f"# {i}\n")
    (finding,) = same(lambda: _check(root, _rules(_ALPHA)))
    assert "us:statutes/a#alpha_concept" in finding


@pytest.mark.parametrize("name", [_ALPHA, "yes"])
def test_snapshot_until_clear(root, same, name):
    path = root / "statutes/a.yaml"

    def sequence():
        path.write_text(_module(name))
        assert not _check(root, _rules("unrelated"))
        path.write_text(_module("new_name"))
        old = _check(root, _rules(name))
        _INDEX.cache_clear()
        return old, _check(root, _rules(name)), _check(root, _rules("new_name"))

    old, gone, new = same(sequence)
    assert old and not gone and new


@pytest.mark.parametrize("copy", [True, False])
def test_repair(root, same, parsed, copy):
    (root / "statutes/a.yaml").write_text(_module())
    result = same(
        lambda: cli._upstream_placement_duplicate_targets(
            rules=_rules(_ALPHA if copy else "other"),
            rules_file=root / "statutes/own.yaml",
            repo_path=root,
        )
    )
    if copy:
        assert result == ({_ALPHA: "us:statutes/a#alpha_concept"}, {0})
    else:
        assert result == ({}, set())
        assert parsed == []


@pytest.mark.parametrize("rules", [[], _rules("other")])
@pytest.mark.parametrize("executable", [True, False])
def test_list_even_without_rules(tmp_path, root, same, executable, rules):
    target = tmp_path / "outside.yaml"
    target.write_text(_module() if executable else "format: rulespec/v1\nrules: []")
    (root / "statutes/link.yaml").symlink_to(target)
    if executable:
        same(lambda: _check(root, rules), ValueError)
    else:
        assert same(lambda: _check(root, rules)) == []


def test_words_once(root, monkeypatch):
    monkeypatch.setenv(scan_memo.SCAN_CACHE_ENVIRONMENT_VARIABLE, "1")
    words = validator._executable_words
    words.cache_clear()
    for i in range(3):
        (root / f"statutes/{i}.yaml").write_text(_module(f"symbol_{i % 2}"))
    for i in range(100):
        _check(root, _rules(f"symbol_{i}"))
    assert words.cache_info().misses == 2
    _INDEX.cache_clear()
    words.cache_clear()


@pytest.fixture
def modules(root):
    folder = root / "statutes"
    for i in range(10):
        (folder / f"extra_{i}.yaml").write_text(_module(f"extra_{i}"))
    return folder


def test_definition_parse_list(modules, root, same, parsed):
    summaries = ["means", "MEANS", "meanſ", _ESCAPED]
    expected = [_module(f"term_{i}", summary) for i, summary in enumerate(summaries)]
    for i, content in enumerate(expected):
        (modules / f"term_{i}.yaml").write_text(content)
    same(lambda: _scan(root))
    assert parsed == expected


@pytest.mark.parametrize("name", [_ALPHA, "yes", '"False"', ".NaN", ".Inf", "a-b"])
def test_executable_parse_list(modules, root, same, parsed, name):
    (modules / "a.yaml").write_text(_module())
    (modules / "b.yaml").write_text(_module(r'"\x62eta"'))
    target = modules / "target.test.yaml"
    target.write_text(_module("linked"))
    (modules / "c.yaml").symlink_to(target)
    expected = sorted(set(modules.glob("*.yaml")) - {target})
    if name == _ALPHA:
        expected = [modules / f"{key}.yaml" for key in "abc"]
    same(lambda: _check(root, _rules(name)))
    assert parsed == [file.read_text() for file in expected]


@pytest.mark.parametrize("path", ["programs/made-up/own.yaml", "notes/x.yaml"])
@pytest.mark.parametrize("name", [_ALPHA, "nobody", None])
@pytest.mark.parametrize("executable", [True, False])
def test_candidate_place(root, same, path, name, executable):
    if executable:
        (root / "statutes/a.yaml").write_text(_module())
    rules = _rules(name) if name else []
    if executable and rules:
        same(lambda: _check(root, rules, path), ValueError)
    else:
        assert same(lambda: _check(root, rules, path)) == []


def test_fallback_uses_snapshot(root, same, monkeypatch):
    path = root / "statutes/a.yaml"

    def unavailable(content, name):
        raise scan_memo.TextFactsUnavailable(name)

    monkeypatch.setattr(validator, "text_facts", unavailable)

    def sequence():
        path.write_text(_module())
        assert not _check(root, _rules("other"))
        path.write_text(_module("replacement"))
        return _check(root, _rules(_ALPHA))

    assert same(sequence)


def test_overlapping_roots_share_text(root, same):
    (root / "statutes/a.yaml").write_text(_module())
    state = root.parent / "us-ak"
    state.mkdir()
    federal = _INDEX((str(root),), texts_only=True)
    combined = _INDEX((str(state), str(root)), texts_only=True)
    assert combined[0].text is federal[0].text


def test_shared_name_resolves_upstream_target_once(root, same, monkeypatch):
    source = root / "statutes/a.yaml"
    source.write_text(_module())
    canonical = validator._canonical_rulespec_target
    upstream = []

    def count(**kwargs):
        if kwargs["rules_file"] == source:
            upstream.append(source)
        return canonical(**kwargs)

    monkeypatch.setattr(validator, "_canonical_rulespec_target", count)

    def sequence():
        upstream.clear()
        return [_check(root, _rules(_ALPHA), f"statutes/{i}.yaml") for i in range(10)]

    assert all(same(sequence))
    assert upstream == [source]
