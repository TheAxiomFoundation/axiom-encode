"""The anchors of a generated draft are written out before the first check.

All modules here are made up.
"""

from __future__ import annotations

import datetime
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import yaml_anchor_expansion as expansion
from axiom_encode import yaml_anchor_limit
from axiom_encode.generalist_review_record import review_content_sha256
from axiom_encode.harness import evals
from axiom_encode.harness.evals import ValidationRetryCandidate
from axiom_encode.source_verification_binding import (
    SourceBindingShapeError,
    bind_source_verification,
)
from axiom_encode.yaml_anchor_expansion import expand_yaml_anchors

_QUOTE = "Household size 1 2 3: the standard is $973, $1,311 and $1,649 a month."
_CITATION = "us-xx/manual/example/appendix-a"


def _typed(value):
    """A value with the type of each part and the order of each mapping."""

    if isinstance(value, dict):
        return ("dict", [(_typed(k), _typed(v)) for k, v in value.items()])
    if isinstance(value, list):
        return ("list", [_typed(item) for item in value])
    return (type(value).__name__, repr(value))


def _lexical(text: str, loader) -> list:
    """Each scalar as written, in document order, with aliases followed.

    An unquoted scalar is marked, because readers type it in their own way. A
    text with a space or a comma in it is a string for all of them.
    """

    found: list = []

    def walk(node):
        if isinstance(node, yaml.ScalarNode):
            value = node.value
            plain = not node.style and not set(value) & set(" ,?[]{}")
            found.append((value, plain))
        elif isinstance(node, yaml.SequenceNode):
            found.append("[")
            for item in node.value:
                walk(item)
            found.append("]")
        else:
            found.append("{")
            for key, item in node.value:
                walk(key)
                walk(item)
            found.append("}")

    walk(yaml.compose(text, Loader=loader))
    return found


def _assert_written_out(text: str) -> str:
    expanded = expand_yaml_anchors(text)
    assert expanded != text
    assert not any(
        isinstance(token, (yaml.AnchorToken, yaml.AliasToken))
        for token in yaml.scan(expanded)
    )
    assert _typed(yaml.safe_load(expanded)) == _typed(yaml.safe_load(text))
    for loader in (yaml.SafeLoader, yaml.CSafeLoader):
        assert _lexical(expanded, loader) == _lexical(text, loader)
    return expanded


# --- a draft of a printed table ------------------------------------------


def _table_draft(rows: int = 80) -> str:
    lines = [
        "format: rulespec/v1",
        "module:",
        "  summary: A made-up table.",
        "  source_verification:",
        f"    corpus_citation_path: &citation {_CITATION}",
        "rules:",
    ]
    for row in range(1, rows + 1):
        excerpt = "*quote" if row > 1 else f"&quote '{_QUOTE}'"
        lines += [
            f"  - name: standard_{row}",
            "    kind: parameter",
            "    dtype: Money",
            "    period: Month",
            "    metadata:",
            "      proof:",
            "        atoms:",
            "          - path: versions[0].formula",
            "            kind: amount",
            "            source:",
            "              corpus_citation_path: *citation",
            f"              excerpt: {excerpt}",
            "    versions:",
            "      - effective_from: '2026-10-01'",
            f"        formula: {900 + row}  # row {row}",
        ]
    return "\n".join(lines) + "\n"


_TESTS = """- name: first
  period: &month 2026-10
  input: &facts
    size: 1
    disabled: false
  output:
    standard_1: 901
- name: second
  period: *month
  input: *facts
  output:
    standard_2: 902
"""

_ATTESTATION = {
    "requested_corpus_citation_path": _CITATION,
    "source_sha256": "a" * 64,
}


def _stage(tmp_path: Path, main: str, tests: str = _TESTS):
    tmp_path.mkdir(exist_ok=True)
    out = tmp_path / "example.yaml"
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        wrote = evals._materialize_eval_artifact(
            f"=== FILE: example.yaml ===\n{main}\n"
            f"=== FILE: example.test.yaml ===\n{tests}",
            out,
            source_text=_QUOTE,
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert wrote
    return (
        out.read_text(),
        out.with_name("example.test.yaml").read_text(),
        [r for r in records if r["repair"] == "yaml_anchor_expansion"],
    )


def test_a_draft_with_one_quote_used_80_times_is_staged_without_anchors(tmp_path):
    draft = _table_draft()
    main, tests, records = _stage(tmp_path, draft)

    assert main.count(_QUOTE) == 80
    assert main.count(_CITATION) == 81
    assert "*quote" not in main and "&" not in main
    assert "# row 80" in main
    assert _typed(yaml.safe_load(main)) == _typed(yaml.safe_load(draft))
    assert "&" not in tests and "*" not in tests
    assert yaml.safe_load(tests) == yaml.safe_load(_TESTS)
    assert [r["file"] for r in records] == ["example.yaml", "example.test.yaml"]


def test_the_first_check_refuses_the_draft_only_as_the_model_wrote_it(tmp_path):
    draft = _table_draft()
    with pytest.raises(SourceBindingShapeError, match="an anchor or alias"):
        _bind(draft)
    assert review_content_sha256(_TESTS.encode(), rulespec=False) is None

    main, tests, _records = _stage(tmp_path, draft)
    _bind(main)
    assert review_content_sha256(main.encode(), rulespec=True)
    assert review_content_sha256(tests.encode(), rulespec=False)


def _bind(text: str):
    return bind_source_verification(text.encode(), _ATTESTATION)


@pytest.mark.parametrize(
    "line",
    ["corpus_citation_path: *citation", "excerpt: *quote"],
)
def test_an_alias_on_its_own_line_is_written_out_in_staging(tmp_path, line):
    key, alias = line.split(" ")
    draft = _table_draft(2)
    assert f"              {line}\n" in draft
    draft = draft.replace(
        f"              {line}\n", f"              {key}\n                {alias}\n"
    )
    main, _tests, records = _stage(tmp_path, draft)
    assert [r["file"] for r in records] == ["example.yaml", "example.test.yaml"]
    assert _typed(yaml.safe_load(main)) == _typed(yaml.safe_load(draft))
    _bind(main)
    assert review_content_sha256(main.encode(), rulespec=True)


def test_a_model_file_in_the_workspace_is_written_out(tmp_path):
    out = tmp_path / "out" / "example.yaml"
    out.parent.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert evals._materialize_eval_artifact(
        "Done.",
        out,
        source_text=_QUOTE,
        workspace_root=workspace,
        workspace_artifacts={
            "example.yaml": _table_draft(3),
            "example.test.yaml": _TESTS,
        },
    )
    assert "&" not in out.read_text()
    assert "&" not in out.with_name("example.test.yaml").read_text()


@pytest.mark.parametrize("module_limit", [expansion.MAX_EXPANDED_BYTES, 50])
def test_a_tests_only_repair_is_written_out(tmp_path, monkeypatch, module_limit):
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", module_limit)
    out = tmp_path / "example.yaml"
    first = "".join(_TESTS.partition("- name: second")[:1])
    candidate = ValidationRetryCandidate("format: rulespec/v1\nrules: []\n", first)
    contract = {
        "name": "second",
        "period": "2026-10",
        "input": {"size": 1, "disabled": False},
        "required_output": {"standard_2": 902},
    }
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        assert evals._materialize_eval_artifact(
            f"=== FILE: example.test.yaml ===\n{_TESTS}",
            out,
            repair_candidate=candidate,
            required_test_case_contracts=(contract,),
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    written = out.with_name("example.test.yaml").read_text()
    assert "&" not in written and "*" not in written
    assert yaml.safe_load(written) == yaml.safe_load(_TESTS)
    assert "yaml_anchor_expansion" in [r["repair"] for r in records]


# --- a companion test larger than a module may be ----------------------------


_MONTH = "size: 1, disabled: false"
_CASE = "- name: {}\n  period: {}\n  input: {{{}}}\n  output: {{standard_1: 901}}\n"
#: What two rows or cases share, and what a loader makes one object of.
_LONG_TESTS = {
    "a date in each row": _CASE.format(
        "a", "2026-10", f"months: [&m {{{_MONTH}, start: 2026-10-01}}, *m, *m]"
    ),
    "a date in two cases": _CASE.format("a", "2026-10", "hired: &d 2007-10-01")
    + _CASE.format("b", "2026-10", "hired: *d"),
    "a table": _CASE.format("a", "2026-10", _MONTH)
    + f"  tables:\n    Month: [&m {{{_MONTH}}}, *m, *m]\n",
    "a period": _CASE.format(
        "a",
        "&p {period_kind: month, start: 2026-10-01, end: 2026-10-31}",
        _MONTH,
    )
    + _CASE.format("b", "*p", _MONTH),
}


@pytest.mark.parametrize("tests", _LONG_TESTS.values(), ids=_LONG_TESTS)
def test_a_companion_over_the_limit_of_a_module_is_written_out(
    tmp_path, monkeypatch, tests
):
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", 100)
    module = _table_draft(2)

    main, written, records = _stage(tmp_path, module, tests)

    assert _typed(yaml.safe_load(written)) == _typed(yaml.safe_load(tests))
    assert "&" not in written and "*" not in written
    assert review_content_sha256(written.encode(), rulespec=False)
    assert [r["file"] for r in records] == ["example.test.yaml"]
    # A module keeps its limit.
    assert main == module


def test_a_history_of_360_rows_with_a_date_is_written_out(tmp_path):
    inputs = ", ".join(f"us-xx:manual/example#input.fact_{n}: true" for n in range(9))
    row = f"{{{inputs}, us-xx:manual/example#input.start: 2026-10-01}}"
    tests = "".join(
        _CASE.format(name, "2026-10", f"months: {months}")
        for name, months in (
            ("a", f"&h [&m {row}{', *m' * 359}]"),
            ("b", "*h"),
            ("c", "*h"),
            ("d", "*h"),
        )
    )

    _main, written, _records = _stage(tmp_path, _table_draft(1), tests)

    assert len(written) > expansion.MAX_EXPANDED_BYTES > 50 * len(tests)
    assert written.count("fact_0: true") == 4 * 360
    assert "&" not in written and "*" not in written
    assert yaml.safe_load(written) == yaml.safe_load(tests)
    assert review_content_sha256(written.encode(), rulespec=False)


def test_a_long_companion_needs_the_same_proof(monkeypatch):
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", 10)
    text = "a: &q 1\nb: *q\nc: &m {x: 1}\nd:\n  <<: *m\n"
    assert expand_yaml_anchors(text, max_bytes=10_000) == text
    text = "a: &q 1\nb: *q\nc: 2\n"
    assert expand_yaml_anchors(text) == text
    assert expand_yaml_anchors(text, max_bytes=10_000) == "a: 1\nb: 1\nc: 2\n"


def test_a_draft_that_stands_for_too_much_is_still_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(yaml_anchor_limit, "MAX_WRITTEN_OUT_BYTES", 200)
    with pytest.raises(yaml_anchor_limit.OversizedDraftError):
        _stage(tmp_path, _table_draft(1), _LONG_TESTS["a date in each row"])


# --- what the written-out text looks like -----------------------------------


def test_only_the_anchors_and_aliases_change():
    text = """# head
first: &a 'It''s 5%'   # kept
second: *a   # also kept
map: &m
  # inside
  when: 2026-10-01
  list: [1, 1.50, yes, ~]
rows:
  - *m
  - again: *m
flow: {x: *a, y: [*m]}
"""
    assert (
        _assert_written_out(text)
        == """# head
first: 'It''s 5%'   # kept
second: 'It''s 5%'   # also kept
map:
  # inside
  when: 2026-10-01
  list: [1, 1.50, yes, ~]
rows:
  - when: 2026-10-01
    list: [1, 1.50, yes, ~]
  - again:
      when: 2026-10-01
      list: [1, 1.50, yes, ~]
flow: {x: 'It''s 5%', y: [{when: 2026-10-01, list: [1, 1.50, yes, ~]}]}
"""
    )


def test_an_alias_on_its_own_line_keeps_its_line():
    text = """a: &q 'one'
m: &m
  x: 1
  y: [2]
s: &s
- 1
f: &f |
  if x:
    1
b:
    *q
c: # note
  *m
d:
     *s
e:
  *f
g:
  - k:
      *m
"""
    assert (
        _assert_written_out(text).partition("b:\n")[2]
        == """    'one'
c: # note
  x: 1
  y: [2]
d:
     - 1
e:
  |
  if x:
    1
g:
  - k:
      x: 1
      y: [2]
"""
    )


def test_a_literal_formula_stays_a_literal_block():
    text = """a:
  formula: &f |
    if x:
      1

    else: 2
b:
  formula: *f
c:
  formula: *f # note
"""
    assert _assert_written_out(text).endswith("""b:
  formula: |
    if x:
      1

    else: 2
c:
  formula: "if x:\\n  1\\n\\nelse: 2\\n" # note
""")


@pytest.mark.parametrize(
    "text",
    [
        "a: &d 2026-10-01\nb: *d\n",
        "a: &n 1e5\nb: *n\n",
        "a: &n 0o17\nb: *n\n",
        "a: &n 0x10\nb: *n\n",
        "a: &n .20\nb: *n\n",
        "a: &b yes\nb: *b\n",
        "a: &b 'yes'\nb: *b\n",
        "a: &e\nb: *e\nc:\n  - *e\n  - 1\n",
        "a: &m\n  x:\n  y: 1\nb: *m\n",
        "a: &e ''\nb: *e\n",
        "a: &p one, two\nb: [*p]\nc: *p\n",
        "a: &p one\n  two\nb: *p\n",
        'a: &q "one\n  two \\\n  three"\nb: *q\n',
        "a: &k >-\n  one\n  two\n\n  three\nb: *k\n",
        "a: &k |+\n  one\n\nb: *k\n",
        "a: &k |2\n    one\n   two\nb: *k\n",
        "a: &u '\u00a7 5 \u2013 \U0001f600'\nb: *u\n",
        "a: &s [1, {b: c}]\nb: *s\n",
        "a: &s []\nb: *s\nc:\n  - *s\n",
        "a: &s\n- 1\n- - 2\n  - 3\nb: *s\nc:\n- *s\n- - *s\n",
        "a: &x\n  b: &y\n    c: &z 1\nd: *x\ne: *y\nf: *z\n",
        "&k key: 1\nother: *k\n",
        "a: &k name\nb:\n  *k : 1\n",
        "- &m\n  x: 1\n- *m\n",
        "- &m x: 1\n  y: 2\n- *m\n",
        "a: &unused 1\nb: 2\n",
        # Blanks behind an alias, a line of blanks below it, no final line break.
        "a: &f |\n  x\nb: *f  \nc: 1\n",
        "a: &m\n  f: |-\n    x\nb:\n  - *m  \n  - 1\n",
        "a: &f |\n  x\nb: *f\n\n     \nc: 1\n",
        "a: &f |\n  x\nb: *f",
        "a: &f |\n  x\nb: *f\n   ",
        "a: &u https://example.org/a?b=1\nb: {url: *u}\nc: *u\n",
        "a: &e\nb: {x: *e}\n",
        "a: &c 1\r\nm: &m\r\n  x: *c\r\nn: *m\r\n",
        "a: &m\n  x: 1\nb: *m",
        "a:\n  &m\n  x: 1\nb:\n  *m\n",
    ],
)
def test_each_form_is_written_out_with_the_same_meaning(text):
    _assert_written_out(text)


def test_a_comment_below_an_alias_of_a_literal_block_stays_a_comment():
    text = "a: &f |\n  x\nb: *f\n\n    # note\nc: 1\n"
    assert _assert_written_out(text) == ('a: |\n  x\nb: "x\\n"\n\n    # note\nc: 1\n')


def test_blanks_behind_an_alias_keep_a_literal_block():
    text = "a: &f |\n  x\nb: *f  \nc: 1\n"
    assert _assert_written_out(text) == "a: |\n  x\nb: |\n  x\nc: 1\n"


def test_types_survive_by_value():
    text = "a: &d 2026-10-01\nb: &s '2026-10-01'\nc: *d\nd: *s\n"
    loaded = yaml.safe_load(expand_yaml_anchors(text))
    assert loaded["c"] == datetime.date(2026, 10, 1)
    assert loaded["d"] == "2026-10-01"


# --- what stays as it is ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "a: 1  # no anchor\nb: 'x & y'\n",
        "a: '&x'\nb: '*x'\n",
        "text: a &b c\n",
        "",
        # A merge key, whatever else the file holds.
        "a: &m {x: 1}\nb:\n  <<: *m\n  y: 2\n",
        "a: &q 1\nb: *q\nc:\n  <<: {x: 1}\n",
        # A repeated key, also in the spelling of another YAML version.
        "a: &q 1\nb: *q\nb: 2\n",
        "a: &q {x: 1, x: 2}\nb: *q\n",
        "a: &q 1\nb: *q\nc: {0x10: 1, 16: 2}\n",
        "a: &k name\nb: {*k : 1, name: 2}\n",
        # An alias inside its own anchor, an unknown one, a repeated anchor.
        "a: &r [*r]\n",
        "a: &r\n  b: *r\n",
        "a: *missing\nb: &q 1\n",
        "a: &q 1\nb: &q 2\nc: *q\n",
        # An explicit tag, a second document, a broken file, a bad date.
        "a: &q !!str 1\nb: *q\n",
        # `!` makes a string in YAML 1.2, but PyYAML reads the number.
        "a: &q ! 1\nb: *q\n",
        "a: &q 1\nb: *q\nc: !custom 2\n",
        "a: &q 1\nb: *q\n---\nc: 1\n",
        "a: &q 1\nb: *q\n c: [\n",
        "a: &q 2026-02-30\nb: *q\n",
        "a: &q =\nb: *q\n",
        # An empty value has no form in a flow list.
        "a: &e\nb: [*e]\n",
        # A mapping as a key.
        "a: &m {x: 1}\n? *m\n: 1\n",
    ],
)
def test_a_text_that_cannot_be_written_out_safely_stays_as_it_is(text):
    assert expand_yaml_anchors(text) == text


def test_a_merge_key_and_a_repeated_key_are_still_refused(tmp_path):
    draft = _table_draft(3)
    merged = draft + "  - <<: &base {kind: parameter}\n    name: extra\n"
    repeated = draft.replace(
        "    kind: parameter\n", "    kind: parameter\n    kind: parameter\n", 1
    )
    for number, text in enumerate((merged, repeated)):
        folder = tmp_path / str(number)
        folder.mkdir()
        main, _tests, records = _stage(folder, text)
        assert main == text
        assert [r["file"] for r in records] == ["example.test.yaml"]
        assert review_content_sha256(main.encode(), rulespec=True) is None
        with pytest.raises(SourceBindingShapeError, match="an anchor or alias"):
            _bind(main)


def test_the_written_out_size_is_limited(monkeypatch):
    text = "a: &q '" + "x" * 100 + "'\nb:\n" + "  - *q\n" * 5
    size = len(_assert_written_out(text).encode())
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", size)
    assert expand_yaml_anchors(text) != text
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", size - 1)
    assert expand_yaml_anchors(text) == text


def test_anchors_that_multiply_stop_at_the_limit():
    lines = ["a0: &a0 [x, x]"]
    lines += [f"a{n}: &a{n} [*a{n - 1}, *a{n - 1}]" for n in range(1, 60)]
    text = "\n".join(lines) + "\n"
    assert expand_yaml_anchors(text) == text


def test_the_limit_stops_the_writing_itself():
    text = "a: &q " + "x" * 100 + "\nb: [*q, *q]\n"
    _root, aliased = expansion._compose(text)
    with pytest.raises(expansion._NotExpandable, match="too large"):
        expansion._edits(text, aliased, 150)


def test_deep_nesting_stays_as_it_is():
    text = "a: &q 1\nb: *q\nc: " + "[" * 3000 + "]" * 3000 + "\n"
    assert expand_yaml_anchors(text) == text


# --- the proof ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "wrong"),
    [
        ("a: &d 2026-10-01\nb: *d\n", " '2026-10-01'"),
        ("a: &d '1'\nb: *d\n", " 1"),
        ("a: &m {x: 1, y: 2}\nb: *m\n", " {y: 2, x: 1}"),
        ("a: &d 1\nb: *d\n", " 1.0"),
        ("a: &d 1\nb: *d\n", " true"),
        # `safe_load` reads the same string, a YAML 1.2 reader does not.
        ("a: &d 1e5\nb: *d\n", " '1e5'"),
        ("a: &d '1e5'\nb: *d\n", " 1e5"),
        # `safe_load` reads the same number, another reader may not.
        ("a: &d 010\nb: *d\n", " 8"),
        ("a: &d 1\nb: *d\n", " &e 1"),
        # The engine reads an empty name and the name `null`.
        ("a: &d\nb: *d\n", " null"),
    ],
)
def test_a_wrong_replacement_is_not_used(monkeypatch, text, wrong):
    monkeypatch.setattr(expansion, "_alias_text", lambda alias, writer: wrong)
    assert expand_yaml_anchors(text) == text


def test_a_difference_that_only_libyaml_sees_is_not_used(monkeypatch):
    text = "a: &d x\nb: *d\n"
    assert expand_yaml_anchors(text) == "a: x\nb: x\n"

    class Other(yaml.SafeLoader):
        def compose_node(self, parent, index):
            anchored = self.check_event(yaml.AliasEvent)
            node = super().compose_node(parent, index)
            if anchored:
                return yaml.ScalarNode(node.tag, "other", style=node.style)
            return node

    monkeypatch.setattr(yaml, "CSafeLoader", Other)
    assert expand_yaml_anchors(text) == text


def test_without_libyaml_nothing_is_written_out(monkeypatch):
    monkeypatch.delattr(yaml, "CSafeLoader")
    text = "a: &d x\nb: *d\n"
    assert expand_yaml_anchors(text) == text


# --- properties ---------------------------------------------------------------

_WORDS = st.lists(
    st.sampled_from(
        ["the", "$1,265", "130%", "it's", '"net"', "a: b", "#4", "x,", "[y]", "§", "–"]
        + ["{z}", "- w", "\\n", "*", "&", "1"]
    ),
    min_size=1,
    max_size=6,
)
_PLAIN = st.sampled_from(
    "0 1 -7 1.50 .5 1e5 1_000 0o17 0x1F 010 1:30 yes No true FALSE null ~ 2026-10-01 "
    "2026-10-01T10:00:00Z .inf .nan word two_words 12abc".split()
    + ["two words", "who? me", "one, two", "it's $5", ""]
)


def _block(words: list[str], header: str, indent: int) -> str:
    pad = "\n" + " " * indent
    return header + pad + pad.join(["start", *words])


@st.composite
def _scalar(draw, indent: int) -> str:
    kind = draw(st.sampled_from(["plain", "single", "double", "lines", "|", ">"]))
    words = draw(_WORDS)
    text = " ".join(words)
    if kind == "plain":
        return draw(_PLAIN)
    if kind == "single":
        return "'" + text.replace("'", "''") + "'"
    if kind == "double":
        return yaml.dump(text, default_style='"', width=float("inf")).strip()
    if kind == "lines":
        return "'" + ("\n" + " " * indent).join(["one", "two", "", "three"]) + "'"
    return _block(words, kind + draw(st.sampled_from(["", "-", "+"])), indent)


@st.composite
def _document(draw) -> str:
    """Anchored values, some built from earlier ones, and places that use them."""

    lines = ["# a comment", "values:"]
    names: list[str] = []
    for number in range(draw(st.integers(1, 5))):
        name = f"v{number}"
        shape = draw(st.sampled_from(["scalar", "list", "map", "flow"]))
        if shape == "scalar" or not names:
            lines.append(f"  - &{name} {draw(_scalar(6))}")
        elif shape == "flow":
            one, two = draw(st.sampled_from(names)), draw(st.sampled_from(names))
            lines.append(f"  - &{name} [*{one} , {{k: *{two} , n: 2}}]  # flow")
        else:
            lines.append(f"  - &{name}")
            for entry in range(draw(st.integers(1, 3))):
                head = "- " if shape == "list" else f"k{entry}: "
                old = draw(st.sampled_from(names))
                value = draw(st.one_of(st.just(f"*{old}"), _scalar(10)))
                inner = f"&{name}n{entry} " if draw(st.booleans()) else ""
                if value.startswith("*"):
                    inner = ""
                lines.append(f"    {head}{inner}{value}")
        names.append(name)
    lines.append("uses:")
    for number in range(draw(st.integers(1, 5))):
        name = draw(st.sampled_from(names))
        lines.append(
            "  "
            + draw(
                st.sampled_from(
                    [
                        f"- *{name}",
                        f"- key: *{name}\n    next: 2026-01-01",
                        f"- key:\n      *{name}\n    next: 1",
                        f"- - *{name}\n    - *{name} # two",
                        f"- {{a: *{name} , b: [*{name} ]}}",
                    ]
                )
            )
        )
        if draw(st.booleans()):
            lines.append(
                " " * draw(st.integers(0, 8)) + draw(st.sampled_from(["", "#"]))
            )
    return "\n".join(lines) + "\n"


@settings(max_examples=400, deadline=None)
@given(_document())
def test_any_document_means_the_same(text):
    expanded = expand_yaml_anchors(text)
    if expanded == text:
        # The only reason here: an empty value used in a flow collection.
        assert re.search(r"^ +(?:- |k\d: )?&\w+ $", text, flags=re.MULTILINE) or (
            re.search(r"^    (?:- |k\d: )$", text, flags=re.MULTILINE)
        )
        assert "{" in text
        return
    _assert_written_out(text)
    # A second pass finds nothing to do.
    assert expand_yaml_anchors(expanded) == expanded


# --- the rules engine -----------------------------------------------------------


def test_the_engine_compiles_both_texts_to_one_program(real_engine, tmp_path):
    draft = _table_draft(5)
    main, _tests, _records = _stage(tmp_path / "staged", draft)
    programs = []
    for number, text in enumerate((draft, main)):
        checkout = tmp_path / str(number) / "rulespec-us"
        module = checkout / "us/policies/example.yaml"
        module.parent.mkdir(parents=True)
        module.write_text(text)
        output = tmp_path / f"{number}.json"
        subprocess.run(
            [
                str(real_engine.binary),
                "compile",
                "--program",
                str(module),
                "--rulespec-root",
                str(checkout),
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        programs.append(output.read_text().replace(str(checkout), "root"))
    assert programs[0] == programs[1]
    assert "standard_5" in programs[1]


# --- the steps that run after the write-out ---------------------------------


@pytest.mark.parametrize(
    "values",
    [
        "{size: &n 1, amounts: [*n,100]}",
        "{size: &n 100, amounts: [1,*n]}",
        "{amounts: [1,&n 100], size: *n}",
        "{amounts: [1,&n 100,*n,*n,200], size: *n}",
    ],
)
def test_numbers_in_a_flow_list_do_not_become_one_number(tmp_path, values):
    # A later step takes the comma out of `1,100`, as a thousands separator.
    tests = f"- name: first\n  period: 2026-10\n  input: {values}\n  output: {{}}\n"
    _main, staged, records = _stage(tmp_path, _table_draft(2), tests)
    assert yaml.safe_load(staged)[0]["input"] == yaml.safe_load(values)
    assert [r["file"] for r in records] == ["example.yaml", "example.test.yaml"]


@pytest.mark.parametrize("use", ["{r0: *n }", "{r0: [*n ]}"])
def test_an_amount_with_a_comma_becomes_the_same_number_in_each_place(tmp_path, use):
    # The later step makes a number of an unquoted `1,234.50`, not of a quoted
    # one, so this file goes on with its anchor, as it did before.
    tests = (
        "- name: first\n  period: 2026-10\n  input:\n    size: &n 1,234.50\n"
        f"  output: {use}\n"
    )
    _main, staged, records = _stage(tmp_path, _table_draft(2), tests)
    case = yaml.safe_load(staged)[0]
    assert case["input"]["size"] == 1234.5
    assert case["output"]["r0"] in (1234.5, [1234.5])
    assert [r["file"] for r in records] == ["example.yaml"]


_TWO_CASES = {
    "list used twice": "      pair: &p [1,100]\n      pairs: *p\n",
    "amount with a comma": "      price: &p 1,234.50\n      prices: [*p]\n",
    "digit at the end of the name only": "",
}


@pytest.mark.parametrize("single_amount", [False, True])
@pytest.mark.parametrize("rest", list(_TWO_CASES.values()), ids=list(_TWO_CASES))
def test_a_test_file_that_the_comma_step_breaks_keeps_its_anchors(
    tmp_path, monkeypatch, rest, single_amount
):
    # The step makes `*n1100`, an unknown alias, of `*n1,100`. Then nothing can
    # be compared, and the file is staged as it was before anchors were written
    # out: it does not load and has no digest.
    monkeypatch.setattr(
        evals, "_is_single_amount_table_slice", lambda _text: single_amount
    )
    tests = (
        "- name: first\n  period: 2026-10\n  input:\n      count: &n1 1\n"
        f"      amounts: [*n1,100]\n{rest}  output: {{}}\n"
    )
    assert expand_yaml_anchors(tests) != tests
    _main, staged, records = _stage(tmp_path, _table_draft(2), tests)
    assert staged == evals._normalize_comma_numeric_literals(tests).strip() + "\n"
    assert "[*n1100]" in staged
    assert review_content_sha256(staged.encode(), rulespec=False) is None
    assert [r["file"] for r in records] == ["example.yaml"]


@pytest.mark.parametrize("single_amount", [False, True])
@pytest.mark.parametrize(
    ("rest", "expected"),
    [
        # The older step joins the two numbers of each list, on main too.
        (_TWO_CASES["list used twice"], {"pair": [1100], "pairs": [1100]}),
        (_TWO_CASES["amount with a comma"], {"price": 1234.5, "prices": [1234.5]}),
    ],
)
def test_one_value_stays_one_value_in_a_test_file(
    tmp_path, monkeypatch, rest, expected, single_amount
):
    monkeypatch.setattr(
        evals, "_is_single_amount_table_slice", lambda _text: single_amount
    )
    tests = f"- name: first\n  period: 2026-10\n  input:\n{rest}  output: {{}}\n"
    _main, staged, _records = _stage(tmp_path, _table_draft(2), tests)
    assert _typed(yaml.safe_load(staged)[0]["input"]) == _typed(expected)


def test_a_test_file_is_written_out_once(tmp_path, monkeypatch):
    calls = []

    def counted(text, **options):
        calls.append(text)
        return expand_yaml_anchors(text, **options)

    monkeypatch.setattr(evals, "expand_yaml_anchors", counted)
    _stage(tmp_path, _table_draft(2))
    assert len(calls) == 2  # the module and the test file


@pytest.mark.parametrize("value", ["&n Text\u00a0", "&n |-\n      Text\u00a0"])
def test_a_no_break_space_at_the_end_of_a_module_survives_staging(tmp_path, value):
    draft = _table_draft(1) + f"    source: {value}\n    note: *n\n"
    main, _tests, _records = _stage(tmp_path, draft)
    rule = yaml.safe_load(main)["rules"][0]
    assert rule["source"] == rule["note"] == "Text\u00a0"


def test_blanks_at_the_end_of_a_literal_block_survive_staging(tmp_path):
    draft = _table_draft(2).replace(
        "formula: 901  # row 1", "formula: &f |-\n          901  "
    )
    draft = draft.replace("formula: 902  # row 2", "formula: *f")
    main, _tests, _records = _stage(tmp_path, draft)
    formulas = [r["versions"][0]["formula"] for r in yaml.safe_load(main)["rules"]]
    assert formulas == ["901  ", "901  "]


def test_the_limit_counts_bytes(monkeypatch):
    text = "a: &q '" + "§" * 100 + "'\nb: *q\n"
    size = len(_assert_written_out(text).encode())
    monkeypatch.setattr(expansion, "MAX_EXPANDED_BYTES", size - 1)
    assert expand_yaml_anchors(text) == text


def test_a_difference_that_only_pyyaml_sees_is_not_used(monkeypatch):
    text = "a: &d x\nb: *d\n"
    compose = yaml.compose

    def other(stream, Loader=yaml.SafeLoader):
        node = compose(stream, Loader)
        if Loader is yaml.SafeLoader and "&" not in stream:
            node.value[1][1].value = "other"
        return node

    monkeypatch.setattr(yaml, "compose", other)
    assert expand_yaml_anchors(text) == text
