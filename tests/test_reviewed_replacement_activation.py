"""Activation readiness of the reviewed-replacement lane (every switch is off).

Each switch of the lane is a ``Final`` constant that is ``False`` on main.
Turning one on is meant to be one small reviewed change of one line
(``docs/reviewed-replacement-activation.md``). This file is the evidence that
such a change does only what it says:

1. Inventory: the lane has exactly the switches that the activation document
   lists; each is declared once as ``Final[bool] = False`` and nothing else
   in the encoder assigns it.
2. Off: with the shipped values every entry point refuses before it reads,
   and a change set that a later switch would admit gets today's refusal.
3. Order: one switch turned on alone leaves the gates of the other switches
   closed, so the switches can be turned on one pull request at a time.
4. On: with the switches on (by injection in the test, never by an edit of
   the constant), each admission rule refuses its known-bad case, and the
   owner decision ``PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER`` (F5) lifts only
   the owner-class refusal.

Synthetic bytes only, served through a fake GitHub API as in
``test_reviewed_replacement_admission``. No engine, no network, no key.
"""

from __future__ import annotations

import ast
import base64
import copy
import hashlib
import inspect
import json
import re
from pathlib import Path

import pytest

import axiom_encode.cli as cli
from axiom_encode import replacement_check
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_pin_cascade as pc
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_run as run_binding
from axiom_encode import reviewed_replacement_split as split
from axiom_encode import reviewed_replacement_split_content as split_content
from axiom_encode import reviewed_replacement_split_value as split_value
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.reviewed_pr_admission import AdmissionError
from axiom_encode.reviewed_replacement_admission import (
    ReplacementSelector,
    verify_replacement_candidate,
)
from tests import test_reviewed_replacement_pin_cascade as pc_case
from tests import test_reviewed_replacement_receipt as receipt_case
from tests import test_reviewed_replacement_split as split_case

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src" / "axiom_encode"
ACTIVATION_DOC = REPO / "docs" / "reviewed-replacement-activation.md"

# The switches, in the order the activation document turns them on.
SWITCHES = (
    (receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED"),
    (pc, "PIN_CASCADE_ENABLED"),
    (universe, "UNIVERSE_VALIDATION_ENABLED"),
    (pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER"),
    (admission, "REVIEWED_REPLACEMENT_ENABLED"),
    (split, "REPLACEMENT_SPLIT_ENABLED"),
)
SWITCH_NAMES = tuple(name for _module, name in SWITCHES)
# The shipped value of each switch: the only part of this file that a PR
# which turns a switch on changes (``docs/reviewed-replacement-activation.md``).
SHIPPED = {name: False for name in SWITCH_NAMES} | {
    "REVIEWED_REPLACEMENT_RECEIPT_ENABLED": True,
    "PIN_CASCADE_ENABLED": True,
    "UNIVERSE_VALIDATION_ENABLED": True,
    "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER": True,
}
# A switch declaration, with or without a trailing comment.
_DECLARATION = re.compile(
    r"^([A-Z][A-Z0-9_]*): Final\[bool\] = (True|False)\s*(?:#.*)?$", re.M
)

HEAD = "a" * 40
BASE = "b" * 40
ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR = ROOT + "/pulls/7"
PRIMARY = pc_case.PRIMARY
PINNER = pc_case.PINNER
DEEP = pc_case.DEEP
UNRELATED = pc_case.UNRELATED
COMPANION = PRIMARY.removesuffix(".yaml") + ".test.yaml"
CITATION = "us/guidance/usda/fns/snap-fy2026-cola/page-2"
SELECTOR = ReplacementSelector("us", 7, HEAD, CITATION, PRIMARY, "codex/replace")
_PIN_LINE = f"    corpus_citation_path: {CITATION}\n".encode()


# --- Fixtures ------------------------------------------------------------------


def _set(monkeypatch, names, value=True):
    for module, name in SWITCHES:
        if name in names:
            monkeypatch.setattr(module, name, value)


@pytest.fixture(autouse=True)
def all_off(monkeypatch):
    """Every test starts with every switch off and names the ones it turns on,
    so no test here depends on the shipped values (only ``SHIPPED`` does)."""
    _set(monkeypatch, SWITCH_NAMES, False)


SHAPE_ONE = tuple(name for name in SWITCH_NAMES if name != "REPLACEMENT_SPLIT_ENABLED")


@pytest.fixture
def activated(monkeypatch):
    """The five shape-(i) switches on, as after the planned activation."""
    _set(monkeypatch, SHAPE_ONE)


@pytest.fixture
def activated_without_owner_decision(monkeypatch):
    _set(monkeypatch, set(SHAPE_ONE) - {"PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER"})


def new_primary(**change) -> bytes:
    """The candidate primary: the retired block dropped, the source pinned."""
    raw = pc_case.primary(retired_values=False, **change)
    assert raw.count(_PIN_LINE) == 1
    return raw.replace(
        _PIN_LINE, _PIN_LINE + b"    source_sha256: " + b"d" * 64 + b"\n"
    )


def owner(path: str, backend: str, *, covers: tuple[str, ...] = ()) -> bytes:
    """A v1 owner manifest of ``path`` (and of ``covers``) by ``backend``."""
    files = [{"path": item} for item in (path, *covers)]
    payload = {
        "schema_version": "axiom-encode/applied-rulespec/v1",
        "backend": backend,
        "applied_files": files,
    }
    return (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()


def canonical(path: str) -> str:
    return receipt.owner_layout_paths(path)[0]


def base_files(*, pinner_owner: bytes | None = None) -> dict[str, bytes]:
    """primary <- PINNER <- DEEP, a stale pinner, an unrelated module, owners."""
    files = dict(pc_case.base_tree())
    files[COMPANION] = b"[]  # old\n"
    files["README.md"] = b"readme\n"
    files[canonical(PINNER)] = (
        owner(PINNER, "openai") if pinner_owner is None else pinner_owner
    )
    files[canonical(DEEP)] = owner(DEEP, "openai")
    return files


def head_files(base: dict[str, bytes], new: bytes, *, refresh: bool = True) -> dict:
    """The candidate: the new primary and companion and the derived refresh."""
    files = dict(base)
    files[PRIMARY] = new
    files[COMPANION] = b"[]  # new\n"
    if refresh:
        modules = {path: raw for path, raw in base.items() if path.endswith(".yaml")}
        for pinner in pc.derive_cascade(modules, PRIMARY, new).pinners:
            files[pinner.path] = pinner.after
    return files


def _blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def _tree(files: dict[str, bytes]) -> dict:
    directories = set()
    for path in files:
        parts = path.split("/")[:-1]
        directories.update("/".join(parts[: end + 1]) for end in range(len(parts)))
    entries = [
        {"path": path, "type": "tree", "mode": "040000", "sha": "f" * 40}
        for path in sorted(directories)
    ]
    entries += [
        {"path": path, "type": "blob", "mode": "100644", "sha": _blob_id(raw)}
        for path, raw in sorted(files.items())
    ]
    return {"truncated": False, "tree": entries}


def fake_api(base: dict[str, bytes], head: dict[str, bytes]) -> dict:
    """GitHub as it serves a candidate PR from ``base`` (main) to ``head``."""
    changed = []
    for path in sorted(base.keys() | head.keys()):
        if base.get(path) == head.get(path):
            continue
        status = (
            "added"
            if path not in base
            else "removed"
            if path not in head
            else "modified"
        )
        changed.append({"filename": path, "status": status})
    api = {
        PR: {
            "number": 7,
            "state": "open",
            "merged": False,
            "changed_files": len(changed),
            "head": {
                "sha": HEAD,
                "ref": SELECTOR.branch,
                "repo": {"full_name": SELECTOR.repository},
            },
            "base": {
                "sha": BASE,
                "ref": "main",
                "repo": {"full_name": SELECTOR.repository},
            },
            "user": {"id": 110687043},
        },
        ROOT + "/git/ref/heads/main": {"object": {"sha": BASE}},
        ROOT + f"/compare/{BASE}...{HEAD}": {
            "status": "ahead",
            "merge_base_commit": {"sha": BASE},
            "files": copy.deepcopy(changed),
        },
        ROOT + "/git/ref/heads/codex%2Freplace": {"object": {"sha": HEAD}},
        PR + "/files?per_page=100&page=1": changed,
        ROOT + f"/git/trees/{BASE}?recursive=1": _tree(base),
        ROOT + f"/git/trees/{HEAD}?recursive=1": _tree(head),
    }
    for files in (base, head):
        for raw in files.values():
            api[f"{ROOT}/git/blobs/{_blob_id(raw)}"] = {
                "sha": _blob_id(raw),
                "size": len(raw),
                "encoding": "base64",
                "content": base64.b64encode(raw).decode(),
            }
    return api


class Reads(dict):
    """The fake API; counts every read."""

    def __init__(self, api):
        super().__init__(api)
        self.paths: list[str] = []

    def __call__(self, path):
        self.paths.append(path)
        return copy.deepcopy(self[path])


def admit(base: dict, head: dict) -> dict:
    return verify_replacement_candidate(SELECTOR, fetch=Reads(fake_api(base, head)))


def refused(base: dict, head: dict, match: str) -> AdmissionError:
    with pytest.raises(AdmissionError, match=match) as caught:
        admit(base, head)
    return caught.value


# --- 1. Inventory ----------------------------------------------------------------


def _declared_switches() -> dict[str, list[tuple[str, str]]]:
    found: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(SOURCE.glob("reviewed_replacement*.py")):
        for name, value in _DECLARATION.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, []).append((path.name, value))
    return found


def test_the_lane_has_exactly_the_listed_switches_each_declared_once():
    """The shipped values: a PR that turns a switch on changes ``SHIPPED``."""
    found = _declared_switches()
    assert sorted(found) == sorted(SWITCH_NAMES)
    for module, name in SWITCHES:
        assert found[name] == [(Path(module.__file__).name, str(SHIPPED[name]))]


def test_the_document_states_every_shipped_value():
    text = ACTIVATION_DOC.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([A-Z_]+)` \| `(True|False)` \|$", text, re.M)
    assert rows == [(name, str(SHIPPED[name])) for name in SWITCH_NAMES]


def test_nothing_else_in_the_encoder_assigns_a_switch():
    """A flip is a diff of one line: no second definition, no runtime source.

    The only other assignment is the whole-tree worker, which copies the
    parent's switch value into its own process (``_run_test_batch``).
    """
    worker = (
        'UNIVERSE_VALIDATION_ENABLED = payload.get("enabled") is True'
        "  # type: ignore[misc]"
    )
    for path in sorted(SOURCE.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in SWITCH_NAMES:
            assigned = re.findall(
                rf"^\s*(?:\w+\.)?{name}\s*(?::[^=\n]*)?=(?!=).*$", text, re.M
            )
            expected = (
                [f"{name}: Final[bool] = {SHIPPED[name]}"]
                if any(
                    path.name == Path(module.__file__).name and n == name
                    for module, n in SWITCHES
                )
                else []
            )
            if path.name == "reviewed_replacement_universe.py" and (
                name == "UNIVERSE_VALIDATION_ENABLED"
            ):
                expected.append(worker)
            assert [line.strip() for line in assigned] == expected, (path, name)
            for line in text.splitlines():
                if name in line:
                    assert "environ" not in line and "getenv" not in line, line


def _switch_writes(tree: ast.AST) -> list[str]:
    """Each way code could set a switch, found structurally.

    A name binding of a switch (assignment, augmented or annotated
    assignment, loop, ``with``, walrus or ``except`` target, ``del``, import
    alias, function or class name, match capture, ``global``/``nonlocal``),
    an attribute or subscript write of it, a keyword argument named after it,
    and any string literal equal to its name (which covers ``setattr``,
    ``object.__setattr__``, ``operator.setitem``, ``globals()[...]`` and
    ``__dict__.update({...})``). A plain read of the name is not a write.
    """
    names = set(SWITCH_NAMES)
    writes = []

    def target_names(target):
        if isinstance(target, ast.Name) and target.id in names:
            yield target.id
        elif isinstance(target, ast.Attribute) and target.attr in names:
            yield target.attr
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                yield from target_names(element)
        elif isinstance(target, ast.Starred):
            yield from target_names(target.value)

    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = [node.target]
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            targets = [node.target]
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            targets = [item.optional_vars for item in node.items if item.optional_vars]
        elif isinstance(node, ast.Delete):
            writes.extend(
                f"del {name}"
                for target in node.targets
                for name in target_names(target)
            )
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            writes.extend(
                f"{type(node).__name__} {n}" for n in node.names if n in names
            )
        elif isinstance(node, ast.alias):
            bound = node.asname or node.name.rsplit(".", 1)[-1]
            if bound in names:
                writes.append(f"import {bound}")
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) or isinstance(node, ast.ExceptHandler):
            if getattr(node, "name", None) in names:
                writes.append(f"define {node.name}")
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name in names:
                writes.append(f"match {node.name}")
        elif isinstance(node, ast.MatchMapping):
            if node.rest in names:
                writes.append(f"match {node.rest}")
        elif isinstance(node, ast.TypeAlias):
            targets = [node.name]
        elif isinstance(node, ast.keyword):
            if node.arg in names:
                writes.append(f"keyword {node.arg}")
        elif isinstance(node, ast.Constant) and node.value in names:
            writes.append(f"string {node.value}")
        for target in targets:
            writes.extend(f"assign {name}" for name in target_names(target))
    return writes


def test_no_code_in_the_encoder_writes_a_switch_another_way():
    """The only writes in ``src/`` are the declarations and the worker copy
    (its ``global`` statement and assignment); no string names a switch."""
    for path in sorted(SOURCE.rglob("*.py")):
        writes = _switch_writes(ast.parse(path.read_text(encoding="utf-8")))
        expected = [
            f"assign {name}"
            for module, name in SWITCHES
            if path.name == Path(module.__file__).name
        ]
        if path.name == "reviewed_replacement_universe.py":
            expected += ["Global UNIVERSE_VALIDATION_ENABLED"]
            expected += ["assign UNIVERSE_VALIDATION_ENABLED"]
        assert sorted(writes) == sorted(expected), path


@pytest.mark.parametrize(
    "source",
    [
        "REVIEWED_REPLACEMENT_ENABLED = True",
        "REVIEWED_REPLACEMENT_ENABLED: bool = True",
        "REVIEWED_REPLACEMENT_ENABLED |= True",
        "mod.PIN_CASCADE_ENABLED = True",
        "a, REPLACEMENT_SPLIT_ENABLED = 1, True",
        "for REVIEWED_REPLACEMENT_ENABLED in (True,): pass",
        "with x as PIN_CASCADE_ENABLED: pass",
        "(PIN_CASCADE_ENABLED := True)",
        "del mod.PIN_CASCADE_ENABLED",
        "from x import y as PIN_CASCADE_ENABLED",
        "def PIN_CASCADE_ENABLED(): pass",
        "try:\n    pass\nexcept E as PIN_CASCADE_ENABLED:\n    pass",
        "match x:\n    case PIN_CASCADE_ENABLED:\n        pass",
        "match x:\n    case {**PIN_CASCADE_ENABLED}:\n        pass",
        "type REVIEWED_REPLACEMENT_ENABLED = int",
        "def f():\n    global PIN_CASCADE_ENABLED",
        "def f():\n    def g():\n        nonlocal PIN_CASCADE_ENABLED",
        "vars(mod).update(REVIEWED_REPLACEMENT_RECEIPT_ENABLED=True)",
        'setattr(mod, "UNIVERSE_VALIDATION_ENABLED", True)',
        'object.__setattr__(mod, "UNIVERSE_VALIDATION_ENABLED", True)',
        'operator.setitem(globals(), "REPLACEMENT_SPLIT_ENABLED", True)',
        'globals()["PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER"] = True',
        'mod.__dict__.update({"PIN_CASCADE_ENABLED": True})',
    ],
)
def test_the_switch_write_scan_finds_each_kind_of_write(source):
    """The scan above is able to fail: each known-bad write is found."""
    assert _switch_writes(ast.parse(source)), source


def test_the_switch_write_scan_ignores_a_read():
    for source in (
        "x = REVIEWED_REPLACEMENT_ENABLED",
        "if mod.PIN_CASCADE_ENABLED is True: pass",
        "f(REPLACEMENT_SPLIT_ENABLED)",
    ):
        assert _switch_writes(ast.parse(source)) == [], source


def _switch_section(text: str, number: int) -> str:
    start = re.search(rf"^### {number}\. `", text, re.M)
    assert start, number
    end = re.search(r"^#{2,3} ", text[start.end() :], re.M)
    return text[start.end() : start.end() + end.start()] if end else text[start.end() :]


def _field(section: str, label: str) -> str:
    """One top-level bullet of a switch section, whitespace normalised."""
    body = section.split(f"\n- {label}:", 1)[1].split("\n- ", 1)[0]
    return " ".join(body.split())


@pytest.mark.parametrize(
    ("number", "heading"),
    [
        (1, "**Reviewer trust is live and required.**"),
        (5, "**Reviewer trust is still live and required**"),
    ],
)
def test_the_reader_and_writer_switches_require_live_reviewer_trust(number, heading):
    """Until a reviewer attests, the PR body and a dispatch could forge the
    review record and the binding; switch 1 (the readers) waits for the
    check, and switch 5 (the writer) checks it again."""
    section = _switch_section(ACTIVATION_DOC.read_text(encoding="utf-8"), number)
    preconditions = _field(section, "Preconditions")
    assert heading in preconditions
    assert "`axiom/candidate-review`" in preconditions
    if number == 1:
        for term in (
            "exact candidate head",
            "review record",
            "replacement binding",
            "`replacement_review_binding`",
        ):
            assert term in preconditions, term
    assert "`axiom/candidate-review`" in _field(section, "Owner ask")


def test_the_activation_document_lists_each_switch_in_order():
    text = ACTIVATION_DOC.read_text(encoding="utf-8")
    headings = re.findall(r"^### \d+\. `([A-Z0-9_]+)`", text, re.M)
    assert headings == list(SWITCH_NAMES)
    # No machine-local path in a committed document.
    assert not re.search(r"(/Users/|/home/|~/|/private/tmp)", text)


# --- 2. Off: today's behaviour ------------------------------------------------


class Tripwire:
    """An argument that records every use of it."""

    touched: list[str] = []

    def _touch(self, what):
        Tripwire.touched.append(what)
        raise LookupError(f"argument read before the switch gate ({what})")

    def __getattr__(self, name):
        self._touch(f".{name}")

    def __getitem__(self, key):
        self._touch("[]")

    def __iter__(self):
        self._touch("iter")

    def __len__(self):
        self._touch("len")

    def __bool__(self):
        self._touch("bool")

    def __call__(self, *args, **kwargs):
        self._touch("call")

    def __contains__(self, item):
        self._touch("in")

    def __eq__(self, other):
        self._touch("==")

    def __hash__(self):
        self._touch("hash")

    def __str__(self):
        self._touch("str")

    def __fspath__(self):
        self._touch("fspath")


GATED_MODULES = (
    admission,
    receipt,
    pc,
    universe,
    split,
    split_content,
    split_value,
    # The hosted run binding (slice 5): its public entry points refuse first.
    run_binding,
)
# The gates: each refuses unless its switches are exactly on.
_GATES = frozenset({"_require_enabled", "_require_readers", "_lane"})


def _gate_first_functions() -> list[tuple[str, object]]:
    """Every public function whose first statement is its module's gate."""
    found = []
    for module in GATED_MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
                body = body[1:]
            first = body[0] if body else None
            call = first.value if isinstance(first, ast.Expr) else None
            if isinstance(first, ast.Assign):
                call = first.value
            func = call.func if isinstance(call, ast.Call) else None
            gate = getattr(func, "id", None) or getattr(func, "attr", None)
            if gate in _GATES:
                label = f"{module.__name__.rsplit('.', 1)[1]}.{node.name}"
                found.append((label, getattr(module, node.name)))
    return found


GATE_FIRST = _gate_first_functions()
# The number of gate-first public functions today. A function that drops its
# gate changes the count; a new gated function adds one (update it then).
GATE_FIRST_COUNT = 72


def test_a_public_function_that_calls_a_gate_calls_it_first():
    """A gate moved below other work would drop out of the tripwire set."""
    first = {label for label, _function in GATE_FIRST}
    for module in GATED_MODULES:
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
                continue
            gates = {
                getattr(call.func, "id", None) or getattr(call.func, "attr", None)
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
            } & _GATES
            label = f"{module.__name__.rsplit('.', 1)[1]}.{node.name}"
            assert not gates or label in first, label


def test_the_writers_and_readers_are_gated_first():
    """The lane's entry points are in the structural set the next test calls."""
    labels = {label for label, _function in GATE_FIRST}
    for entry in (
        "reviewed_replacement_admission.verify_replacement_candidate",
        "reviewed_replacement_admission.replacement_scope_issue",
        "reviewed_replacement_receipt.build_binding",
        "reviewed_replacement_receipt.binding_issues",
        "reviewed_replacement_receipt.base_issues",
        "reviewed_replacement_receipt.installation_issues",
        "reviewed_replacement_receipt.persistent_issues",
        "reviewed_replacement_receipt.superseded_claims",
        "reviewed_replacement_pin_cascade.derive_cascade",
        "reviewed_replacement_pin_cascade.build_pin_refresh_binding",
        "reviewed_replacement_pin_cascade.pin_refresh_issues",
        "reviewed_replacement_pin_cascade.pin_refresh_base_issues",
        "reviewed_replacement_pin_cascade.publication_set",
        "reviewed_replacement_pin_cascade.verify_publication",
        "reviewed_replacement_universe.validate_replacement",
        "reviewed_replacement_split.split_scope",
        "reviewed_replacement_split_content.verify_split_candidate",
        "reviewed_replacement_run.verify_replacement_run",
        "reviewed_replacement_run.attestation_member",
        "reviewed_replacement_run.read_selector_file",
        "reviewed_replacement_run.selector_file_payload",
        "reviewed_replacement_run.revalidate_replacement_run",
    ):
        assert entry in labels, entry
    assert len(labels) == GATE_FIRST_COUNT


@pytest.mark.parametrize(
    "function", [f for _l, f in GATE_FIRST], ids=[label for label, _f in GATE_FIRST]
)
def test_off_every_gated_function_refuses_before_it_reads(function):
    """Each argument is a tripwire: the refusal must come before any use."""
    signature = inspect.signature(function)
    positional, keywords = [], {}
    for parameter in signature.parameters.values():
        if parameter.default is not inspect.Parameter.empty:
            keywords[parameter.name] = Tripwire()
        elif parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keywords[parameter.name] = Tripwire()
        elif parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional.append(Tripwire())
    Tripwire.touched = []
    with pytest.raises(Exception, match="switched off") as caught:
        function(*positional, **keywords)
    assert not isinstance(caught.value, LookupError)
    assert Tripwire.touched == []


def _off_entry_points():
    """(label, call(fetch), error type) for the entry points that fetch."""
    tree = _tree({PRIMARY: b"x"})
    return [
        (
            "admission.verify_replacement_candidate",
            lambda fetch: verify_replacement_candidate(SELECTOR, fetch=fetch),
            AdmissionError,
        ),
        (
            "admission.predecessor_census",
            lambda fetch: admission.predecessor_census(
                fetch, SELECTOR.repository, BASE, PRIMARY, base_tree=tree
            ),
            AdmissionError,
        ),
        (
            "split_content.verify_split_candidate",
            lambda fetch: split_content.verify_split_candidate(SELECTOR, fetch=fetch),
            split_content.SplitContentError,
        ),
    ]


@pytest.mark.parametrize(
    ("label", "call", "error"),
    _off_entry_points(),
    ids=[item[0] for item in _off_entry_points()],
)
def test_off_an_entry_point_that_fetches_reads_nothing(label, call, error):
    reads = Reads({})
    with pytest.raises(error, match="switched off"):
        call(reads)
    assert reads.paths == []


def test_off_every_gate_is_closed():
    assert receipt.enabled() is False
    assert pc.switch_on() is False
    assert pc.readers_enabled() is False
    assert pc.enabled() is False
    assert universe.enabled() is False
    assert split.enabled() is False
    with pytest.raises(universe.UniverseError, match="switched off"):
        universe._require_enabled()


def test_off_the_cascade_switch_keeps_todays_refusal_of_a_refreshing_pr(monkeypatch):
    """Only the admission switch on: a PR that also refreshes pinners is
    outside the replacement, word for word as before the cascade existed."""
    base = base_files()
    _set(monkeypatch, SHAPE_ONE)
    head = head_files(base, new_primary())
    _set(monkeypatch, set(SHAPE_ONE) - {"REVIEWED_REPLACEMENT_ENABLED"}, False)
    refused(base, head, f"changes {PINNER}, which is outside the replacement of")


def test_off_the_owner_decision_refuses_a_manual_pinner_owner(
    activated_without_owner_decision,
):
    base = base_files(pinner_owner=owner(PINNER, "manual"))
    error = refused(base, head_files(base, new_primary()), "owner class is")
    assert f"pinner {PINNER} owner class is not-generated" in str(error)


def test_off_the_owner_decision_refuses_a_pinner_without_an_owner(
    activated_without_owner_decision,
):
    base = base_files()
    del base[canonical(DEEP)]
    error = refused(base, head_files(base, new_primary()), "owner class is")
    assert f"pinner {DEEP} owner class is none" in str(error)


def test_the_cascade_and_owner_switches_do_not_change_a_plain_replacement(
    monkeypatch,
):
    """A primary that nobody pins: the record is the same v2 record with the
    admission switch alone and with all five shape-(i) switches."""
    base = {
        PRIMARY: pc_case.primary(),
        COMPANION: b"[]  # old\n",
        "README.md": b"readme\n",
    }
    head = dict(base, **{PRIMARY: new_primary(), COMPANION: b"[]  # new\n"})
    _set(monkeypatch, {"REVIEWED_REPLACEMENT_ENABLED"})
    alone = admit(base, head)
    _set(monkeypatch, SHAPE_ONE)
    together = admit(base, head)
    assert alone == together
    assert alone["schema"] == admission.RECORD_SCHEMA
    assert "pin_cascade" not in alone


# --- 3. Order: one switch at a time ---------------------------------------------


@pytest.mark.parametrize("name", SWITCH_NAMES)
def test_one_switch_alone_opens_no_other_gate(monkeypatch, name):
    _set(monkeypatch, {name})
    gates = {
        "receipt readers": receipt.enabled(),
        "pin cascade readers": pc.readers_enabled(),
        "pin cascade writer": pc.enabled(),
        "whole-tree validation": universe.enabled(),
        "admission": admission.REVIEWED_REPLACEMENT_ENABLED is True,
        "split": split.enabled(),
    }
    opened = {gate for gate, value in gates.items() if value}
    expected = {
        "REVIEWED_REPLACEMENT_RECEIPT_ENABLED": {"receipt readers"},
        "PIN_CASCADE_ENABLED": set(),
        "UNIVERSE_VALIDATION_ENABLED": {"whole-tree validation"},
        "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER": set(),
        "REVIEWED_REPLACEMENT_ENABLED": {"admission"},
        "REPLACEMENT_SPLIT_ENABLED": set(),
    }[name]
    assert opened == expected
    # The guard's protected-content gate for a pin refresh over a manual owner
    # opens only with the readers on (receipt + pin cascade) AND the decision.
    record = {"manifest": "m", "pin_refresh_prior": pc.OWNER_NOT_GENERATED}
    assert cli._pin_refresh_owner_satisfies_provenance(record) is False


@pytest.mark.parametrize("count", range(1, len(SWITCH_NAMES) + 1))
def test_each_prefix_of_the_activation_order_opens_only_its_gates(monkeypatch, count):
    on = set(SWITCH_NAMES[:count])
    _set(monkeypatch, on)
    assert receipt.enabled() is ("REVIEWED_REPLACEMENT_RECEIPT_ENABLED" in on)
    assert pc.readers_enabled() is (count >= 2)
    assert universe.enabled() is (count >= 3)
    assert pc.enabled() is (count >= 5)
    assert split.enabled() is (count >= 6)
    record = {"manifest": "m", "pin_refresh_prior": pc.OWNER_NOT_GENERATED}
    assert cli._pin_refresh_owner_satisfies_provenance(record) is (count >= 4)


# --- 4. On: each admission rule refuses its known-bad case ----------------------


def test_on_the_derived_cascade_is_admitted(activated):
    """The positive control of every known-bad case below."""
    base = base_files()
    record = admit(base, head_files(base, new_primary()))
    assert record["schema"] == admission.RECORD_SCHEMA_V3
    assert [item["path"] for item in record["pin_cascade"]["pinners"]] == [
        PINNER,
        DEEP,
    ]
    assert {item["prior_owner_class"] for item in record["pin_cascade"]["owners"]} == {
        pc.OWNER_GENERATED
    }


# K1: the old digest does not match main.


def test_on_a_candidate_whose_base_is_not_current_main_refuses(activated):
    base = base_files()
    api = fake_api(base, head_files(base, new_primary()))
    api[ROOT + "/git/ref/heads/main"] = {"object": {"sha": "c" * 40}}
    with pytest.raises(AdmissionError, match="PR base is not the current main head"):
        verify_replacement_candidate(SELECTOR, fetch=Reads(api))


def test_on_old_bytes_that_are_not_the_main_blob_refuse(activated):
    base = base_files()
    api = fake_api(base, head_files(base, new_primary()))
    key = f"{ROOT}/git/blobs/{_blob_id(base[PRIMARY])}"
    forged = base[PRIMARY].replace(b"209", b"210", 1)
    api[key] = dict(
        api[key],
        size=len(forged),
        content=base64.b64encode(forged).decode(),
    )
    with pytest.raises(AdmissionError, match="does not hash to its Git blob"):
        verify_replacement_candidate(SELECTOR, fetch=Reads(api))


@pytest.mark.parametrize("which", ["primary", "companion"])
def test_on_a_receipt_whose_old_digest_is_not_main_refuses_at_the_guard(
    tmp_path, activated, which
):
    case = receipt_case.Replacement(tmp_path, "v1-manual")
    binding = case.binding()
    binding["predecessor"][f"{which}_sha256"] = "9" * 64
    case.install(case.payload(binding))
    issues = case.guard()
    assert any(f"predecessor {which} digest differs" in issue for issue in issues)


def test_on_a_receipt_with_the_main_digests_passes_the_guard(tmp_path, activated):
    case = receipt_case.Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    assert case.guard() == []


# K2: a module with importers whose interface changes.

INTERFACE_CHANGES = {
    "rule-name": (
        b"  - name: snap_standard_deduction\n",
        b"  - name: snap_standard_deduction_amount\n",
    ),
    "entity": (b"    entity: Household\n", b"    entity: Person\n"),
    "period": (b"    period: Month\n", b"    period: Year\n"),
    "dtype": (
        b"    dtype: Money\n    period: Month\n",
        b"    dtype: Rate\n    period: Month\n",
    ),
}


@pytest.mark.parametrize("change", sorted(INTERFACE_CHANGES))
def test_on_an_interface_change_that_a_pinner_reads_refuses(activated, change):
    old, new = INTERFACE_CHANGES[change]
    candidate = new_primary()
    assert candidate.count(old) == 1
    candidate = candidate.replace(old, new)
    base = base_files()
    finding = (
        "#snap_standard_deduction, which the replacement removes"
        if change == "rule-name"
        else "#snap_standard_deduction, whose interface changes in the replacement"
    )
    # The candidate carries exactly the derived refresh: the only refusal
    # left is the meaning of the pinned name.
    error = refused(base, head_files(base, candidate), re.escape(finding))
    assert str(error).startswith(f"{PINNER} imports")


@pytest.fixture
def importer_repo(tmp_path):
    """The old module, a whole-module importer and a ``#name`` importer."""
    from tests.test_replacement_check import module, rule, write

    root = tmp_path / "rulespec"
    write(root / PRIMARY, _rules_module())
    write(
        root / "us/regulations/7-cfr/273/9.yaml",
        module(
            rule("net", "snap_standard_deduction + 1"),
            imports=["us:policies/usda/snap/fy-2026/deductions"],
        ),
    )
    write(
        root / "us/regulations/7-cfr/273/10.yaml",
        module(
            rule("named", "snap_standard_deduction"),
            imports=[
                "us:policies/usda/snap/fy-2026/deductions#snap_standard_deduction"
            ],
        ),
    )
    return root


def _rules_module(**change):
    from tests.test_replacement_check import module, rule

    fields = {"entity": "Household", "period": "Month", "dtype": "Money"}
    name = change.pop("name", "snap_standard_deduction")
    fields.update(change)
    body = rule(name, "100")
    body.update(fields)
    return module(body, rule("snap_unread", "1"))


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({}, None),
        ({"name": "snap_standard_deduction_amount"}, "export_removed"),
        ({"entity": "Person"}, "export_type_changed"),
        ({"period": "Year"}, "export_type_changed"),
        ({"dtype": "Rate"}, "export_type_changed"),
    ],
    ids=["unchanged", "rule-name", "entity", "period", "dtype"],
)
def test_on_an_interface_change_that_an_importer_reads_refuses(
    importer_repo, tmp_path, change, code
):
    """Importers without a pin: ``replacement_check``, which the writer runs
    and refuses on (``passed`` false), names the change and its readers."""
    from tests.test_replacement_check import write

    new = write(tmp_path / "candidate.yaml", _rules_module(**change))
    report = replacement_check.check_replacement(importer_repo, PRIMARY, {PRIMARY: new})
    codes = [issue["code"] for issue in report["issues"]]
    if code is None:
        assert report["passed"] is True and codes == []
    else:
        assert report["passed"] is False
        assert codes == [code]
        assert "us/regulations/7-cfr/273/9.yaml" in report["issues"][0]["message"]


# K3: a receipt that covers more or fewer files than the reviewed set.


@pytest.mark.parametrize(
    ("applied", "match"),
    [
        ("as-signed", None),
        ("primary-only", "needs exactly the primary and its companion"),
        ("one-more", "needs exactly the primary and its companion"),
        ("other-companion", "candidate digests differ from its applied files"),
        ("other-file", "candidate digests differ from its applied files"),
    ],
)
def test_on_a_receipt_that_covers_other_files_than_reviewed_refuses(
    tmp_path, activated, applied, match
):
    case = receipt_case.Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    files = payload["applied_files"]
    if applied == "primary-only":
        files[:] = files[:1]
    elif applied == "one-more":
        files.append({"path": receipt_case.DEPENDENT, "sha256": "9" * 64})
    elif applied == "as-signed":
        pass
    elif applied == "other-companion":
        files[1] = dict(files[1], sha256="9" * 64)
    else:
        files[1] = {"path": receipt_case.DEPENDENT, "sha256": files[1]["sha256"]}
    issues = receipt.binding_issues(
        payload, manifest_label="m", manifest_path=receipt_case.CANONICAL
    )
    if match is None:
        assert issues == []
    else:
        assert any(match in issue for issue in issues)


def test_on_a_pinner_owner_that_covers_more_than_the_pinner_refuses(monkeypatch):
    """Superseding it whole would retire another file's claim; F5 on too."""
    _set(monkeypatch, SHAPE_ONE)
    base = base_files(pinner_owner=owner(PINNER, "manual", covers=(UNRELATED,)))
    refused(base, head_files(base, new_primary()), f"also covers {UNRELATED}")


# K4: a pin cascade that would touch an unrelated module.


def test_on_a_cascade_that_edits_an_unrelated_module_refuses(activated):
    base = base_files()
    head = head_files(base, new_primary())
    head[UNRELATED] = base[UNRELATED] + b"# edited\n"
    refused(base, head, f"{UNRELATED}, which is not in the derived pin cascade")


def test_on_a_cascade_that_adds_a_module_refuses(activated):
    base = base_files()
    head = head_files(base, new_primary())
    head["us/statutes/7/2014/f.yaml"] = base[UNRELATED]
    refused(base, head, "nor a modified module its pin cascade may refresh")


def test_on_a_refresh_that_changes_more_than_the_pin_refuses(activated):
    base = base_files()
    head = head_files(base, new_primary())
    head[PINNER] = head[PINNER].replace(b"summary: A pinner.", b"summary: A pinner!")
    refused(base, head, f"bytes of {PINNER} are not the derived pin refresh")


def test_on_a_cascade_without_a_needed_refresh_refuses_at_signing(activated):
    """The admission ACCEPTS this PR: it derives the cascade from the PR's own
    files only. The signing run derives the cascade from the whole base tree
    (``admit_cascade``) and refuses unless the admitted record matches it
    (``record_matches``); the closure check names the stale pinner. That the
    signing run calls ``record_matches`` is shown in
    ``tests/test_reviewed_replacement_pin_cascade_promotion.py`` ("differs
    from the admitted cascade")."""
    base = base_files()
    head = head_files(base, new_primary())
    head[DEEP] = base[DEEP]
    record = admit(base, head)
    assert [item["path"] for item in record["pin_cascade"]["pinners"]] == [PINNER]
    modules = {path: raw for path, raw in base.items() if path.endswith(".yaml")}
    whole, _guarded = pc.admit_cascade(modules, PRIMARY, head[PRIMARY])
    assert [item.path for item in whole.pinners] == [PINNER, DEEP]
    assert pc.record_matches(record["pin_cascade"], whole) is False
    candidate = {path: raw for path, raw in head.items() if path.endswith(".yaml")}
    issues = pc.closure_issues(candidate, whole)
    assert [str(issue) for issue in issues] == [
        f"{DEEP} does not hold its derived bytes in the tree"
    ]
    # The positive control: the complete PR matches the whole-tree cascade.
    complete = admit(base, head_files(base, new_primary()))
    assert pc.record_matches(complete["pin_cascade"], whole) is True


# K5: a split that leaves a thin parent (decision 2026-12-17: delete the old).


@pytest.mark.parametrize(
    "parent", [b"thin parent\n", None], ids=["thin-parent", "parent-unchanged"]
)
def test_on_a_split_that_keeps_the_old_module_refuses(monkeypatch, parent):
    _set(monkeypatch, set(SWITCH_NAMES))
    case = split_case.Case()
    case.head[split_case.OLD] = case.base[split_case.OLD] if parent is None else parent
    with pytest.raises(split.SplitScopeError) as caught:
        case.run()
    assert any(
        issue.check == split.CHECK_SPLIT_SCOPE.id for issue in caught.value.issues
    )
    assert str(caught.value) == (
        f"candidate PR does not remove {split_case.OLD}; a module that stays "
        "at its path is replaced in place, not split"
    )


def test_on_the_split_that_deletes_the_old_module_is_admitted(monkeypatch):
    """The positive control of the thin-parent case."""
    _set(monkeypatch, set(SWITCH_NAMES))
    scope = split_case.Case().run()
    assert scope.replaced == split_case.OLD
    assert scope.added == split_case.CHILDREN


def test_on_a_same_path_replacement_that_adds_child_modules_refuses(
    activated, monkeypatch
):
    """A thin parent through shape (i): the old module edited in place and
    paragraph modules added beside it. A replacement adds no module: with
    the cascade off the children are outside the replacement, and with it on
    only modified pinners may change, so they refuse either way."""
    base = {
        PRIMARY: pc_case.primary(),
        COMPANION: b"[]  # old\n",
        "README.md": b"readme\n",
    }
    child = PRIMARY.removesuffix(".yaml") + "/a.yaml"
    head = dict(base, **{PRIMARY: new_primary(), COMPANION: b"[]  # new\n"})
    head[child] = pc_case.module([("snap_child", [])])
    head[child.removesuffix(".yaml") + ".test.yaml"] = b"[]\n"
    test = child.removesuffix(".yaml") + ".test.yaml"
    refused(base, head, f"changes {test}, which is neither the replacement of")
    del head[test]
    refused(base, head, f"changes {child}, which is neither the replacement of")
    _set(monkeypatch, {"PIN_CASCADE_ENABLED"}, False)
    refused(base, head, f"changes {child}, which is outside the replacement of")


# F5: the owner decision lifts only the owner-class refusal.


def test_f5_on_admits_a_refresh_over_a_manual_owner(activated):
    base = base_files(pinner_owner=owner(PINNER, "manual"))
    record = admit(base, head_files(base, new_primary()))
    owners = {item["pinner_path"]: item for item in record["pin_cascade"]["owners"]}
    assert owners[PINNER]["prior_owner_class"] == pc.OWNER_NOT_GENERATED
    assert owners[DEEP]["prior_owner_class"] == pc.OWNER_GENERATED


@pytest.mark.parametrize("pinner_owner", ["manual", "deterministic", "none"])
def test_f5_on_a_refresh_that_changes_a_value_still_refuses(activated, pinner_owner):
    base = base_files(
        pinner_owner=owner(PINNER, pinner_owner) if pinner_owner != "none" else b""
    )
    if pinner_owner == "none":
        del base[canonical(PINNER)]
    candidate = new_primary(values="1: 210\n          2: 209")
    error = refused(
        base,
        head_files(base, candidate),
        "#snap_standard_deduction_table, whose value changes in the replacement",
    )
    assert "owner class" not in str(error)


def test_f5_on_a_refresh_over_an_unreadable_owner_still_refuses(activated):
    base = base_files(pinner_owner=b"not json\n")
    refused(base, head_files(base, new_primary()), "cannot be read for coverage")


@pytest.mark.parametrize(
    ("prior", "passes"),
    [
        (None, False),  # a manual owner record that is not a pin refresh
        (pc.OWNER_NOT_GENERATED, True),
        (pc.OWNER_NONE, True),
        (pc.OWNER_GENERATED, True),
    ],
)
def test_f5_on_the_guard_admits_only_pin_refresh_records(activated, prior, passes):
    """The decision opens the protected-content gate for a pin refresh only:
    an owner record that is neither generated nor a pin refresh (no
    ``pin_refresh_prior``) still fails it."""
    record = {
        "manifest": "m",
        "backend": "manual",
        "is_generated": False,
        "pin_refresh_prior": prior,
    }
    assert cli._pin_refresh_owner_satisfies_provenance(record) is passes


def test_f5_on_a_manual_owner_never_counts_as_generated(activated):
    payload = json.loads(owner(PINNER, "manual"))
    assert cli._applied_manifest_counts_as_generated(payload) is False
    assert pc.owner_class(owner(PINNER, "manual")) == pc.OWNER_NOT_GENERATED


@pytest.mark.parametrize(
    "tamper",
    ["unknown-owner-class", "prior-claims-generated"],
)
def test_f5_on_a_pin_refresh_binding_cannot_relabel_its_prior_owner(activated, tamper):
    tree = pc_case.base_tree()
    cascade = pc.derive_cascade(tree, pc_case.PRIMARY, pc_case.metadata_only())
    pinner = cascade.pinner(PINNER).record()
    manual = owner(PINNER, "manual")
    binding = pc.build_pin_refresh_binding(
        repository="TheAxiomFoundation/rulespec-us",
        pr=42,
        base_commit="a" * 40,
        candidate_commit="b" * 40,
        replacement_path=pc_case.PRIMARY,
        pinner=pinner,
        companion_sha256="c" * 64,
        superseded_manifests=[
            {
                "path": canonical(PINNER),
                "sha256": hashlib.sha256(manual).hexdigest(),
                "layout": receipt.LAYOUT_CANONICAL,
                "evidence": receipt.evidence_label(manual),
                "owner_class": pc.owner_class(manual),
            }
        ],
        ignored_at_position=[],
        axiom_encode_version="0.2.1",
        axiom_encode_commit="d" * 40,
    )
    assert binding["prior_owner_class"] == pc.OWNER_NOT_GENERATED
    assert pc.pin_refresh_shape_issues(binding) == []
    if tamper == "unknown-owner-class":
        binding["superseded_manifests"][0]["owner_class"] = "manual"
        match = "superseded_manifests[0] is invalid"
    else:
        binding["prior_owner_class"] = pc.OWNER_GENERATED
        match = "prior_owner_class does not follow"
    issues = pc.pin_refresh_shape_issues(binding)
    assert any(match in issue for issue in issues)
