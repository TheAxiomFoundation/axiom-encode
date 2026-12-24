"""The inactive same-path replacement admission (slices 1-2).

Synthetic fixtures only. The predecessor manifests below copy the SHAPES of
real owner manifests on rulespec-us main (named in each fixture), not their
bytes.
"""

import ast
import base64
import copy
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

import pytest

from axiom_encode import reviewed_replacement_admission as rra
from axiom_encode.legacy_replacement import (
    legacy_generated_manifest_issues,
    legacy_manual_manifest_issues,
    legacy_v1_manifest_issues,
)
from axiom_encode.reviewed_pr_admission import INDEX_PATH, AdmissionError
from axiom_encode.reviewed_replacement_admission import (
    RECORD_SCHEMA,
    SWITCHED_OFF,
    ReplacementSelector,
    owner_coverage,
    owner_evidence,
    predecessor_census,
    replacement_admission_record,
    replacement_scope_issue,
    verify_replacement_candidate,
)

HEAD = "a" * 40
BASE = "b" * 40
ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR = ROOT + "/pulls/7"
PATH = "us-az/policies/des/faa5/example/block.yaml"
COMPANION = "us-az/policies/des/faa5/example/block.test.yaml"
CITATION = "us-az/manual/des/faa5/example/block-1"
SELECTOR = ReplacementSelector("us", 7, HEAD, CITATION, PATH, "codex/replace")
CANONICAL = ".axiom/encoding-manifests/us-az/policies/des/faa5/example/block.json"
JURISDICTION = "us-az/.axiom/encoding-manifests/policies/des/faa5/example/block.json"
HISTORICAL = ".axiom/encoding-manifests/policies/des/faa5/example/block.json"


def primary(text: str) -> bytes:
    return (
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\n"
        f"    source_sha256: {'d' * 64}\n"
        "  summary: |-\n"
        f"    {text}\n"
        "rules: []\n"
    ).encode()


OLD_PRIMARY = primary("Old synthetic text.")
NEW_PRIMARY = primary("New synthetic text.")
OLD_COMPANION = b"- name: old case\n"
NEW_COMPANION = b"- name: new case\n"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def hmac_signature() -> dict:
    return {
        "algorithm": "hmac-sha256",
        "key_id": "axiom-encode-apply-v1",
        "value": "e" * 64,
    }


def old_files(relative: bool = False, companion: bool = True) -> list[dict]:
    files = [{"path": PATH, "sha256": sha256(OLD_PRIMARY)}]
    if companion:
        files.append({"path": COMPANION, "sha256": sha256(OLD_COMPANION)})
    if relative:
        for item in files:
            item["path"] = item["path"].removeprefix("us-az/")
    return files


def manual_v1() -> dict:
    """Shape of .axiom/encoding-manifests/us/regulations/7-cfr/273/10.json."""
    return {
        "applied_files": old_files(),
        "axiom_encode_git": {
            "commit": "1" * 40,
            "dirty_tracked": False,
            "root": "axiom-encode",
            "version": "0.2.1201",
            "version_commit": "2" * 40,
        },
        "axiom_encode_version": "0.2.1201",
        "backend": "manual",
        "citation": "us-az:policies/des/faa5/example/block",
        "context_manifest_file": None,
        "context_manifest_sha256": None,
        "generated_at": "2026-07-11T19:27:32+00:00",
        "generated_output_file": "sign-applied/block.yaml",
        "generated_output_root": "sign-applied",
        "generated_output_sha256": sha256(OLD_PRIMARY),
        "generation_prompt_sha256": None,
        "manual_exception": "TheAxiomFoundation/rulespec-us#1",
        "model": "",
        "run_id": None,
        "runner": "manual-attestation",
        "schema_version": "axiom-encode/applied-rulespec/v1",
        "signature": hmac_signature(),
        "supersedes": {"manifest_sha256": "3" * 64, "tool": "x"},
        "tool": "axiom-encode sign-applied-files",
        "trace_file": None,
        "trace_sha256": None,
    }


def generated_v1(citation: str = CITATION) -> dict:
    """Shape of us-az/.axiom/.../shelter-deduction.json (openai, relative)."""
    return {
        "applied_files": old_files(relative=True),
        "axiom_encode_git": {
            "commit": "1" * 40,
            "dirty_tracked": False,
            "root": "axiom-encode",
            "version": "0.2.329",
            "version_commit": "2" * 40,
        },
        "axiom_encode_version": "0.2.329",
        "backend": "openai",
        "citation": citation,
        "context_manifest_file": "run/context.json",
        "context_manifest_sha256": "4" * 64,
        "generated_at": "2026-05-27T13:26:44+00:00",
        "generated_output_file": "run/block.yaml",
        "generated_output_root": "run",
        "generated_output_sha256": sha256(OLD_PRIMARY),
        "generation_prompt_sha256": "5" * 64,
        "model": "gpt-5.5",
        "run_id": "0ed86e98",
        "runner": "openai-gpt-5.5",
        "schema_version": "axiom-encode/applied-rulespec/v1",
        "signature": hmac_signature(),
        "tool": "axiom-encode encode --apply",
        "trace_file": "run/trace.json",
        "trace_sha256": "6" * 64,
    }


def deterministic_repair_v1() -> dict:
    """Shape of .axiom/encoding-manifests/regulations/7-cfr/273/8.json."""
    return {
        "applied_files": old_files(relative=True),
        "axiom_encode_git": {"commit": "1" * 40, "dirty_tracked": False, "root": "r"},
        "axiom_encode_version": "0.2.93",
        "backend": "deterministic",
        "citation": "us-az:policies/des/faa5/example/block",
        "context_manifest_file": None,
        "context_manifest_sha256": None,
        "generated_at": "2026-05-22T09:17:53+00:00",
        "generated_output_file": None,
        "generated_output_root": None,
        "generated_output_sha256": None,
        "generation_prompt_sha256": None,
        "model": "manual-repair-v1",
        "run_id": "deterministic-repair",
        "runner": "deterministic-repair",
        "schema_version": "axiom-encode/applied-rulespec/v1",
        "signature": hmac_signature(),
        "tool": "axiom-encode deterministic/manual repair",
        "trace_file": None,
        "trace_sha256": None,
    }


def signed_v5() -> dict:
    """Shape of .axiom/encoding-manifests/us/regulations/7-cfr/273/4.json."""
    return {
        "applied_files": old_files(),
        "axiom_encode_git": {"commit": "1" * 40},
        "axiom_encode_version": "0.2.2049",
        "citation": CITATION,
        "generated_at": "2026-09-25T17:27:35+00:00",
        "reviewed_rulespec_ref": "7" * 40,
        "run_id": "36166100091",
        "schema_version": "axiom-encode/applied-rulespec/v5",
        "signature": {
            "algorithm": "ed25519-domain-v1",
            "key_id": "sha256:" + "8" * 64,
            "value": base64.b64encode(b"\x01" * 64).decode(),
        },
        "source_attestation": {"source_sha256": "9" * 64},
        "tool": "axiom-encode promote-reviewed-candidate",
        "validation_execution": {"schema": "x"},
        "validation_waiver_set_sha256": "a" * 64,
    }


def encode(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


def entry(path: str, raw: bytes, mode: str = "100644") -> dict:
    return {"path": path, "type": "blob", "mode": mode, "sha": blob_id(raw)}


def git_blob(raw: bytes) -> dict:
    """The Git blob API response (base64 for any size up to 100 MB)."""
    return {
        "sha": blob_id(raw),
        "size": len(raw),
        "encoding": "base64",
        "content": base64.b64encode(raw).decode(),
        "node_id": "x",
        "url": "x",
    }


def blob_key(raw: bytes) -> str:
    return f"{ROOT}/git/blobs/{blob_id(raw)}"


def make_api(
    *,
    companion: str = "modified",
    owners: dict | None = None,
    extra_head: dict | None = None,
    extra_both: dict | None = None,
    new_primary: bytes = NEW_PRIMARY,
) -> dict:
    """A same-path replacement of PATH on BASE by HEAD, as GitHub serves it."""
    owners = {CANONICAL: encode(manual_v1())} if owners is None else owners
    base_files = {PATH: OLD_PRIMARY, **owners, "README.md": b"readme\n"}
    head_files = {PATH: new_primary, **owners, "README.md": b"readme\n"}
    base_files.update(extra_both or {})
    head_files.update(extra_both or {})
    changed = [{"filename": PATH, "status": "modified"}]
    if companion == "modified":
        base_files[COMPANION] = OLD_COMPANION
        head_files[COMPANION] = NEW_COMPANION
        changed.append({"filename": COMPANION, "status": "modified"})
    elif companion == "added":
        head_files[COMPANION] = NEW_COMPANION
        changed.append({"filename": COMPANION, "status": "added"})
    else:
        base_files[COMPANION] = OLD_COMPANION
        head_files[COMPANION] = OLD_COMPANION
    for path, raw in (extra_head or {}).items():
        head_files[path] = raw
        changed.append(
            {
                "filename": path,
                "status": "modified" if path in base_files else "added",
            }
        )

    def tree(files: dict) -> dict:
        dirs = set()
        for path in files:
            parts = path.split("/")[:-1]
            dirs.update("/".join(parts[: i + 1]) for i in range(len(parts)))
        trees = [
            {"path": d, "type": "tree", "mode": "040000", "sha": "f" * 40}
            for d in sorted(dirs)
        ]
        return {
            "truncated": False,
            "tree": trees + [entry(p, raw) for p, raw in sorted(files.items())],
        }

    result = {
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
        ROOT + f"/git/trees/{BASE}?recursive=1": tree(base_files),
        ROOT + f"/git/trees/{HEAD}?recursive=1": tree(head_files),
    }
    for files in (base_files, head_files):
        for raw in files.values():
            result[blob_key(raw)] = git_blob(raw)
    return result


class Reads(dict):
    def __init__(self, api):
        super().__init__(api)
        self.paths = []

    def __call__(self, path):
        self.paths.append(path)
        return copy.deepcopy(self[path])


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", True)


def admit(api):
    return verify_replacement_candidate(SELECTOR, fetch=Reads(api))


def refused(api, match):
    with pytest.raises(AdmissionError, match=match):
        admit(api)


def change_set(api):
    """Rewrite the PR file list and the comparison together."""
    return api[PR + "/files?per_page=100&page=1"], api[
        ROOT + f"/compare/{BASE}...{HEAD}"
    ]["files"]


# --- The switch ----------------------------------------------------------------


def test_the_switch_is_off_and_pinned():
    """The one pin of the shipped value. Turning it on changes it here."""
    source = Path(rra.__file__).read_text()
    assert rra.REVIEWED_REPLACEMENT_ENABLED is False
    assert "\nREVIEWED_REPLACEMENT_ENABLED: Final[bool] = False\n" in source
    assert "os.environ" not in source and "getenv" not in source


def _entry_points():
    api = make_api()
    reads = Reads(api)
    tree = api[ROOT + f"/git/trees/{BASE}?recursive=1"]
    yield "verify", lambda: verify_replacement_candidate(SELECTOR, fetch=reads), reads
    yield (
        "scope",
        lambda: replacement_scope_issue(SELECTOR, [], tree, tree, {"files": []}),
        reads,
    )
    yield (
        "owner",
        lambda: predecessor_census(reads, SELECTOR.repository, BASE, PATH),
        reads,
    )
    yield (
        "evidence",
        lambda: owner_evidence(
            encode(manual_v1()),
            expected_files={},
            primary=PATH,
            citation=CITATION,
            layout="canonical",
        ),
        reads,
    )
    yield (
        "coverage",
        lambda: owner_coverage(encode(manual_v1()), layout="canonical", primary=PATH),
        reads,
    )
    yield "record", lambda: replacement_admission_record(**record_args()), reads
    yield (
        "re-verification",
        lambda: rra.reverify_replacement_candidate(
            SELECTOR,
            {"candidate_commit": HEAD, "base_commit": BASE},
            checkout=Path("/nonexistent-checkout"),
            fetch=reads,
        ),
        reads,
    )
    yield (
        "checkout reader",
        lambda: rra.local_immutable_reader(
            Path("/nonexistent-checkout"),
            repository=SELECTOR.repository,
            pr=SELECTOR.pr,
            base=BASE,
            head=HEAD,
        ),
        reads,
    )


@pytest.mark.parametrize("value", [False, None, 0, 1, "True", [True]])
def test_switch_not_exactly_true_refuses_every_entry_point_without_reading(
    monkeypatch, value
):
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", value)
    for name, call, reads in _entry_points():
        with pytest.raises(AdmissionError, match=SWITCHED_OFF):
            call()
        assert reads.paths == [], name


# The list of signing-lane files names this module as a path
# (``version_provenance.SIGNING_LANE_FILES`` and the provisioner's copy).
LANE_LIST_FILES = ("version_provenance.py", "provision_verification_supervisor.py")
LANE_LIST_ENTRY = '        "src/axiom_encode/reviewed_replacement_admission.py",\n'


def test_nothing_imports_the_module():
    """Only inactive, gated code imports it.

    The gated importers: the replacement writer (slice 4), the pin cascade,
    the split modules and the hosted run binding (slice 5), each behind its
    switches. The writer, ``cli._cmd_promote_reviewed_replacement`` with its trusted
    admission reader, refuses unless
    this switch and the receipt switch are both on. The receipt module only
    names it in a comment.
    """
    import inspect

    from axiom_encode import cli

    root = Path(rra.__file__).resolve().parents[2]
    writer = (
        inspect.getsource(cli._cmd_promote_reviewed_replacement),
        inspect.getsource(cli._trusted_reviewed_replacement_admission),
    )
    for path in [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        if path.name == "reviewed_replacement_admission.py":
            continue
        text = path.read_text()
        if path.name in LANE_LIST_FILES:
            assert text.count(LANE_LIST_ENTRY) == 1, path
            text = text.replace(LANE_LIST_ENTRY, "")
        # The main command module only; other packages have their own cli.py.
        if path == root / "src" / "axiom_encode" / "cli.py":
            for source in writer:
                text = text.replace(source, "")
            # The parser exposes --replace only under the receipt switch.
            gated = (
                "    if _replacement_receipt.enabled():\n"
                "        # Exposed only with both replacement switches on: switched off, the\n"
                "        # parser, its help and its errors are those of main, and the admission\n"
                "        # module is not imported.\n"
                "        from . import reviewed_replacement_admission as _replacement_admission\n"
            )
            assert text.count(gated) == 1, path
            text = text.replace(gated, "").replace(
                "_replacement_admission.REVIEWED_REPLACEMENT_ENABLED", ""
            )
        elif path.name == "reviewed_replacement_pin_cascade.py":
            # It reads this switch only, inside ``enabled()``, after its own
            # switch.
            from axiom_encode import reviewed_replacement_pin_cascade as pc

            enabled = inspect.getsource(pc.enabled)
            assert enabled.index("if not switch_on():") < enabled.index(
                "reviewed_replacement_admission"
            )
            text = text.replace(enabled, "")
        elif path.name == "reviewed_replacement_split.py":
            # Inactive too. It imports this module only inside ``enabled()``
            # after its own switch (off on main) has returned False, and
            # inside ``split_scope`` after ``_require_enabled()`` has refused.
            from axiom_encode import reviewed_replacement_split as rs

            enabled = inspect.getsource(rs.enabled)
            assert enabled.index("if not switch_on():") < enabled.index(
                "reviewed_replacement_admission"
            )
            scope = inspect.getsource(rs.split_scope)
            body = scope.split('"""', 2)[2]
            assert body.lstrip().startswith("_require_enabled()")
            text = text.replace(enabled, "").replace(scope, "")
            assert "import" not in "".join(
                line
                for line in text.splitlines()
                if "reviewed_replacement_admission" in line
            ), path
            continue
        elif path.name == "reviewed_replacement_split_content.py":
            # Inactive too. Its one import of this module is in ``_lane``,
            # after ``_require_enabled()`` (both switches) has refused.
            from axiom_encode import reviewed_replacement_split_content as rc

            lane = inspect.getsource(rc._lane)
            assert lane.split("\n", 1)[1].lstrip().startswith("_require_enabled()")
            text = text.replace(lane, "")
        elif path in (
            root / "src" / "axiom_encode" / "runtime_attestation.py",
            root / "scripts" / "provision_verification_supervisor.py",
        ):
            # Shape-only readers and writers of the attestation key
            # ``reviewed_replacement_admission`` (replacement lane slice 5):
            # they name the key, and never import or load this module.
            assert _shape_only_reader_sites(text) == [], path
            continue
        elif path == root / "src" / "axiom_encode" / "reviewed_replacement_run.py":
            # The slice 5 run binding imports this module only behind both
            # switches (see ``_gated_run_binding_problems``).
            assert _gated_run_binding_problems(text) == [], path
            continue
        elif path.name == "reviewed_replacement_receipt.py":
            assert "import" not in "".join(
                line
                for line in text.splitlines()
                if "reviewed_replacement_admission" in line
            ), path
            continue
        assert "reviewed_replacement_admission" not in text, path


_ADMISSION = "reviewed_replacement_admission"


def _names_admission_module(value: str) -> bool:
    # ``pkg.mod``, ``pkg/mod.py`` and ``pkg:mod`` (``pkgutil.resolve_name``).
    return _ADMISSION in re.split(r"[./:]", value.removesuffix(".py"))


def _admission_import_sites(text: str) -> list[int]:
    """Lines that import or load this module, or reach it as an attribute.

    An import or ``from`` import of it, any call given a string that names
    it as a module (``importlib.import_module``, ``__import__``, a file
    loader), and an attribute access ``.reviewed_replacement_admission``.
    A key string in a subscript, a constant or a docstring is not a site, but
    a string constant that holds the name is parsed as code too (a script
    may run Python from a string), and a loader call must name its module
    with a plain string or a ``path / "file"`` join (a name built at run
    time could be this module). The readers name the key through their
    constant, never as a call argument.
    """
    loaders = {
        "import_module",
        "__import__",
        "spec_from_file_location",
        "find_spec",
        "resolve_name",
        "run_module",
        "run_path",
    }

    def plain(argument: ast.expr) -> bool:
        if isinstance(argument, ast.Constant):
            return isinstance(argument.value, str)
        return (
            isinstance(argument, ast.BinOp)
            and isinstance(argument.op, ast.Div)
            and isinstance(argument.right, ast.Constant)
            and isinstance(argument.right.value, str)
        )

    sites = []
    for node in ast.walk(ast.parse(text)):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _ADMISSION in node.value
            and node.value != _ADMISSION
        ):
            try:
                inner = _admission_import_sites(node.value)
            except SyntaxError:
                # A piece of an f-string does not parse alone: an import
                # line in it still counts.
                inner = [
                    line
                    for line in node.value.splitlines()
                    if re.match(r"\s*(from|import)\b.*" + _ADMISSION, line)
                ]
            if inner:
                sites.append(node.lineno)
        if isinstance(node, ast.Call):
            called = node.func
            name = (
                called.id
                if isinstance(called, ast.Name)
                else called.attr
                if isinstance(called, ast.Attribute)
                else ""
            )
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            if name in loaders and not all(plain(argument) for argument in arguments):
                sites.append(node.lineno)
        if isinstance(node, ast.Import):
            if any(_names_admission_module(alias.name) for alias in node.names):
                sites.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if _names_admission_module(node.module or "") or any(
                alias.name == _ADMISSION for alias in node.names
            ):
                sites.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == _ADMISSION:
            sites.append(node.lineno)
        elif isinstance(node, ast.Call):
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            if any(
                isinstance(part, ast.Constant)
                and isinstance(part.value, str)
                and _names_admission_module(part.value)
                for argument in arguments
                for part in ast.walk(argument)
            ):
                sites.append(node.lineno)
    return sites


def _admission_key_uses(text: str) -> list[int]:
    """Lines that use the key as more than a lookup key.

    A module-level constant that holds the bare name, and the bare name
    itself, may appear only as that one assignment, a subscript key, a
    comparison operand or the first argument of ``.get``. Any other use
    (a join, an f-string, an alias, another call's argument) could build a
    module name for a loader that ``_admission_import_sites`` cannot see,
    such as an aliased ``import_module`` or ``exec``.
    """
    tree = ast.parse(text)
    keys = {
        target.id
        for statement in tree.body
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
        and isinstance(statement.value, ast.Constant)
        and statement.value.value == _ADMISSION
        for target in (
            statement.targets
            if isinstance(statement, ast.Assign)
            else [statement.target]
        )
        if isinstance(target, ast.Name)
    }
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in keys:
                continue
        elif not (isinstance(node, ast.Constant) and node.value == _ADMISSION):
            continue
        parent = parents.get(node)
        if (
            isinstance(parent, (ast.Assign, ast.AnnAssign))
            and parent in tree.body
            and parent.value is node
            and isinstance(node, ast.Constant)
        ):
            continue  # the constant's one definition
        if isinstance(parent, ast.Subscript) and parent.slice is node:
            continue
        if isinstance(parent, ast.Compare):
            continue
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Attribute)
            and parent.func.attr == "get"
            and parent.args
            and parent.args[0] is node
        ):
            continue
        sites.append(node.lineno)
    return sites


def _shape_only_reader_sites(text: str) -> list[int]:
    return sorted({*_admission_import_sites(text), *_admission_key_uses(text)})


def _gated_run_binding_problems(text: str) -> list[str]:
    """Where the run binding could import this module with a switch off.

    Its imports sit only in ``enabled`` (after the receipt switch has
    returned False), ``RunSelector.replacement_selector`` (a selector exists
    only after ``__post_init__`` called ``_require_enabled()``) and
    ``_verify_replacement_run_once`` (called only by
    ``verify_replacement_run``, which starts with ``_require_enabled()``).
    """
    tree = ast.parse(text)
    functions = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    functions[f"{node.name}.{item.name}"] = item
        elif isinstance(node, ast.FunctionDef) and node in tree.body:
            functions[node.name] = node
    allowed = {
        "enabled",
        "RunSelector.replacement_selector",
        "_verify_replacement_run_once",
    }
    problems = []
    if _admission_key_uses(text):
        problems.append("the key used as more than a lookup key")
    # A function's body only: defaults and decorators run at import time.
    inside = set()
    for name, function in functions.items():
        body_source = "\n".join(ast.unparse(item) for item in function.body)
        if _admission_import_sites(body_source):
            inside.add(name)
    every = _admission_import_sites(text)
    covered = {
        site
        for name in inside
        for item in functions[name].body
        for site in range(item.lineno, item.end_lineno + 1)
    }
    if any(site not in covered for site in every):
        problems.append("an import outside a function body")
    if not inside <= allowed:
        problems.append(f"imports in {sorted(inside - allowed)}")

    def body(name):
        statements = functions[name].body if name in functions else []
        if (
            statements
            and isinstance(statements[0], ast.Expr)
            and isinstance(statements[0].value, ast.Constant)
        ):
            statements = statements[1:]
        return statements

    def starts_with_require(name):
        statements = body(name)
        return bool(statements) and ast.unparse(statements[0]) == "_require_enabled()"

    if "enabled" in inside:
        statements = body("enabled")
        refusal = next(
            (
                index
                for index, statement in enumerate(statements)
                if isinstance(statement, ast.If)
                and ast.unparse(statement.test) == "receipt.enabled() is not True"
                and ast.unparse(statement.body[0]) == "return False"
            ),
            None,
        )
        first_import = next(
            (
                index
                for index, statement in enumerate(statements)
                if _admission_import_sites(ast.unparse(statement))
            ),
            None,
        )
        if refusal is None or first_import is None or first_import < refusal:
            problems.append("enabled imports before the receipt switch refuses")
    if not starts_with_require("RunSelector.__post_init__"):
        problems.append("a selector can exist with a switch off")
    if not starts_with_require("verify_replacement_run"):
        problems.append("verify_replacement_run does not refuse first")
    # Any reference, not only a call (a partial or an alias passes it on).
    callers = {
        name
        for name, function in functions.items()
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and node.id == "_verify_replacement_run_once"
    }
    if any(
        isinstance(node, ast.Name) and node.id == "_verify_replacement_run_once"
        for statement in tree.body
        if not isinstance(statement, (ast.FunctionDef, ast.ClassDef))
        for node in ast.walk(statement)
    ):
        callers.add("<module>")
    if callers - {"verify_replacement_run"}:
        problems.append(f"_verify_replacement_run_once called by {sorted(callers)}")
    return problems


def _source(relative: str) -> str:
    return (Path(rra.__file__).resolve().parents[2] / relative).read_text()


def test_the_shape_only_readers_import_nothing_of_the_module():
    for relative in (
        "src/axiom_encode/runtime_attestation.py",
        "scripts/provision_verification_supervisor.py",
    ):
        text = _source(relative).replace(LANE_LIST_ENTRY, "")
        assert _ADMISSION in text, relative
        assert _admission_import_sites(text) == [], relative


@pytest.mark.parametrize(
    "line",
    [
        "from axiom_encode import reviewed_replacement_admission",
        "from . import reviewed_replacement_admission as admission",
        "from .reviewed_replacement_admission import verify_replacement_candidate",
        "import axiom_encode.reviewed_replacement_admission",
        "importlib.import_module('axiom_encode.reviewed_replacement_admission')",
        "__import__('axiom_encode.reviewed_replacement_admission')",
        "spec_from_file_location('x', 'src/axiom_encode/reviewed_replacement_admission.py')",
        "axiom_encode.reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED",
        # Python run from a string, as the provisioner runs its child.
        "CHILD = 'from axiom_encode import reviewed_replacement_admission'",
        "importlib.import_module(f'axiom_encode.{REVIEWED_REPLACEMENT_ADMISSION_KEY}')",
        "importlib.import_module('axiom_encode.' + REVIEWED_REPLACEMENT_ADMISSION_KEY)",
        "CHILD = f'''\\nfrom axiom_encode import reviewed_replacement_admission\\nx = {limit}\\n'''",
        "importlib.import_module(name='axiom_encode.' + REVIEWED_REPLACEMENT_ADMISSION_KEY)",
        "spec_from_file_location('x', location=package / REVIEWED_REPLACEMENT_ADMISSION_KEY)",
        "pkgutil.resolve_name('axiom_encode:reviewed_replacement_admission')",
        "runpy.run_module('axiom_encode.reviewed_replacement_admission')",
        # A module name built from the key for a loader the scan cannot name.
        "im = importlib.import_module; im('axiom_encode.' + REVIEWED_REPLACEMENT_ADMISSION_KEY)",
        "exec(f'from axiom_encode import {REVIEWED_REPLACEMENT_ADMISSION_KEY}')",
        "getattr(importlib, 'import_module')('axiom_encode.' + REVIEWED_REPLACEMENT_ADMISSION_KEY)",
        "name = REVIEWED_REPLACEMENT_ADMISSION_KEY",
        "subprocess.run(['python', '-c', CODE, 'axiom_encode.' + REVIEWED_REPLACEMENT_ADMISSION_KEY])",
    ],
)
def test_a_real_import_in_a_shape_only_reader_fails_the_guard(line):
    text = _source("src/axiom_encode/runtime_attestation.py")
    assert _shape_only_reader_sites(text) == []
    assert _shape_only_reader_sites(text + "\n\ndef _bad():\n    " + line + "\n")


@pytest.mark.parametrize(
    "old,new",
    [
        # An import at module level.
        (
            "from .reviewed_pr_admission import (",
            "from . import reviewed_replacement_admission as eager\n"
            "from .reviewed_pr_admission import (",
        ),
        # enabled() imports before the receipt switch refuses.
        (
            "    if receipt.enabled() is not True:\n        return False\n"
            "    from . import reviewed_replacement_admission as admission\n",
            "    from . import reviewed_replacement_admission as admission\n"
            "    if receipt.enabled() is not True:\n        return False\n",
        ),
        # A selector without the switch check.
        (
            "        _require_enabled()\n        # The candidate fields",
            "        # The candidate fields",
        ),
        # The binding pass reachable without verify_replacement_run's refusal.
        (
            "def admission_problems(admission: object) -> list[str]:\n",
            "def admission_problems(admission: object) -> list[str]:\n"
            "    _verify_replacement_run_once(None, None, reread_stale_run=False)\n",
        ),
        (
            "def admission_problems(admission: object) -> list[str]:\n",
            "def admission_problems(admission: object) -> list[str]:\n"
            "    once = functools.partial(_verify_replacement_run_once)\n",
        ),
        # A default runs at import time, before any switch is read.
        (
            "    reread_stale_run: bool,\n) -> dict:\n",
            "    reread_stale_run: bool,\n"
            "    _eager=__import__('axiom_encode.reviewed_replacement_admission'),\n"
            ") -> dict:\n",
        ),
        # An inverted receipt refusal.
        (
            "    if receipt.enabled() is not True:\n",
            "    if receipt.enabled() is True:\n",
        ),
        # The key passed on as a module name.
        (
            "def admission_problems(admission: object) -> list[str]:\n",
            "def admission_problems(admission: object) -> list[str]:\n"
            "    name = 'axiom_encode.' + ATTESTATION_KEY\n",
        ),
    ],
)
def test_an_ungated_import_in_the_run_binding_fails_the_guard(old, new):
    text = _source("src/axiom_encode/reviewed_replacement_run.py")
    assert _gated_run_binding_problems(text) == []
    assert text.count(old) == 1
    assert _gated_run_binding_problems(text.replace(old, new))


def test_the_document_states_the_switch():
    text = (
        Path(__file__).resolve().parents[1] / "docs/local-reviewed-replacements.md"
    ).read_text()
    section = text.split("## Slice 1–2: replacement admission (inactive)")[1]
    assert ("**Switched off.**" in section) is (
        rra.REVIEWED_REPLACEMENT_ENABLED is False
    )
    assert "`REVIEWED_REPLACEMENT_ENABLED = False`" in section
    assert RECORD_SCHEMA in section
    assert "not implemented or activated" in text


# --- A valid replacement --------------------------------------------------------


def test_valid_replacement_is_admitted_and_bound(on):
    api = make_api()
    record = admit(api)
    assert record == {
        "authorizes_signing": False,
        "base_commit": BASE,
        "candidate_commit": HEAD,
        "citation": CITATION,
        "companion": {
            "new_sha256": sha256(NEW_COMPANION),
            "old_sha256": sha256(OLD_COMPANION),
        },
        "pr": 7,
        "predecessor": {
            "base_commit": BASE,
            "companion_sha256": sha256(OLD_COMPANION),
            "ignored_at_position": [],
            "owners": [
                {
                    "binds_current_bytes": True,
                    "blob_sha": blob_id(encode(manual_v1())),
                    "coverage": "exact",
                    "evidence": "v1-manual",
                    "layout": "canonical",
                    "path": CANONICAL,
                    "reasons": [],
                    "sha256": sha256(encode(manual_v1())),
                    "signature_verified": False,
                    "size": len(encode(manual_v1())),
                }
            ],
            "primary_sha256": sha256(OLD_PRIMARY),
        },
        "primary": {
            "new_sha256": sha256(NEW_PRIMARY),
            "old_sha256": sha256(OLD_PRIMARY),
        },
        "repository": "TheAxiomFoundation/rulespec-us",
        "rulespec_path": PATH,
        "schema": RECORD_SCHEMA,
    }
    assert list(record) == sorted(record)
    assert json.dumps(record) == json.dumps(admit(make_api()))


def test_companion_unchanged(on):
    record = admit(make_api(companion="unchanged"))
    assert record["companion"] == {
        "new_sha256": sha256(OLD_COMPANION),
        "old_sha256": sha256(OLD_COMPANION),
    }


def test_companion_added(on):
    manifest = manual_v1()
    manifest["applied_files"] = old_files(companion=False)
    record = admit(make_api(companion="added", owners={CANONICAL: encode(manifest)}))
    assert record["companion"] == {
        "new_sha256": sha256(NEW_COMPANION),
        "old_sha256": None,
    }


def test_index_path_is_permitted_as_in_the_new_module_lane(on):
    assert admit(make_api(extra_head={INDEX_PATH: b"{}\n"}))["pr"] == 7


def test_a_pin_cascade_may_not_change_the_index(on, monkeypatch):
    """The cascade's receipt does not name the index, so its publication would
    refuse it after signing; without a cascade the index stays permitted."""
    from axiom_encode import reviewed_replacement_pin_cascade as pc
    from axiom_encode import reviewed_replacement_receipt as receipt
    from axiom_encode import reviewed_replacement_universe as universe

    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", True)
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    assert admit(make_api(extra_head={INDEX_PATH: b"{}\n"}))["pr"] == 7
    pinner = "us/statutes/7/2015/g.yaml"
    refused(
        make_api(
            extra_both={pinner: b"rules: []\n"},
            extra_head={pinner: b"rules: []\n# refreshed\n", INDEX_PATH: b"{}\n"},
        ),
        f"changes {INDEX_PATH} together with a pin cascade",
    )
    outside = "us/notes/7/pinner.yaml"
    refused(
        make_api(
            extra_both={outside: b"rules: []\n"},
            extra_head={outside: b"rules: []\n# refreshed\n"},
        ),
        f"changes {outside}, which is neither the replacement",
    )


# --- Scope refusals ---------------------------------------------------------------


def test_primary_missing_from_base_is_a_new_module(on):
    api = make_api()
    base = api[ROOT + f"/git/trees/{BASE}?recursive=1"]
    base["tree"] = [e for e in base["tree"] if e["path"] != PATH]
    for item in change_set(api):
        item[0]["status"] = "added"
    refused(api, "promotion lane")


@pytest.mark.parametrize("status", ["added", "removed", "renamed", "copied", None])
def test_primary_status_other_than_modified(on, status):
    api = make_api()
    for item in change_set(api):
        item[0]["status"] = status
    refused(api, "modif|removes and renames nothing")


@pytest.mark.parametrize("status", ["removed", "renamed"])
def test_companion_removed_or_renamed(on, status):
    api = make_api()
    for item in change_set(api):
        item[1]["status"] = status
    refused(api, "removes and renames nothing")


def test_companion_status_must_match_base(on):
    api = make_api(companion="added")
    for item in change_set(api):
        item[1]["status"] = "modified"
    refused(api, "must show .* as added")


@pytest.mark.parametrize(
    ("cascade", "reason"),
    [
        (False, "outside the replacement"),
        (True, "README.md, which is neither the replacement of .* nor a modified"),
    ],
)
def test_extra_changed_file(on, monkeypatch, cascade, reason):
    from axiom_encode import reviewed_replacement_pin_cascade as pc

    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", cascade)
    refused(make_api(extra_head={"README.md": b"changed\n"}), reason)


@pytest.mark.parametrize(
    "path",
    [
        CANONICAL,
        JURISDICTION,
        ".axiom/legacy-replacements/" + "0" * 64 + ".json",
        ".axiom/pending-validation-fingerprints.json",
        "us/.axiom/encoding-manifests/regulations/x.json",
    ],
)
def test_manifest_receipt_or_axiom_path_changed(on, path):
    refused(make_api(extra_head={path: b"{}\n"}), "written by the signing run")


@pytest.mark.parametrize("mode", ["100755", "120000"])
def test_non_regular_candidate_mode(on, mode):
    api = make_api()
    tree = api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"]
    next(e for e in tree if e["path"] == PATH)["mode"] = mode
    refused(api, "not a regular blob")


def test_non_regular_primary_on_main(on):
    api = make_api()
    tree = api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"]
    next(e for e in tree if e["path"] == PATH)["mode"] = "100755"
    refused(api, "on main is not a regular 100644 blob")


def test_file_list_that_hides_a_tree_change(on):
    api = make_api()
    tree = api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"]
    tree.append(entry(".github/workflows/x.yml", b"x"))
    refused(api, "file scope differs from complete immutable tree delta")


def test_stale_base(on):
    api = make_api()
    api[ROOT + "/git/ref/heads/main"] = {"object": {"sha": "c" * 40}}
    refused(api, "not the current main head")


def test_not_ahead(on):
    api = make_api()
    api[ROOT + f"/compare/{BASE}...{HEAD}"]["status"] = "diverged"
    refused(api, "descend from the current main head")


def test_branch_moved(on):
    api = make_api()
    api[ROOT + "/git/ref/heads/codex%2Freplace"] = {"object": {"sha": "c" * 40}}
    refused(api, "branch moved")


def test_pr_moves_during_admission(on):
    api = make_api()
    reads = Reads(api)
    calls = {"n": 0}

    def fetch(path):
        if path == PR:
            calls["n"] += 1
            if calls["n"] == 2:
                moved = copy.deepcopy(api[PR])
                moved["base"]["sha"] = "c" * 40
                return moved
        return reads(path)

    with pytest.raises(AdmissionError, match="moved during admission"):
        verify_replacement_candidate(SELECTOR, fetch=fetch)


def test_missing_source_pin(on):
    api = make_api()
    raw = NEW_PRIMARY.replace(b"source_sha256", b"source_digest")
    head_tree = api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"]
    next(e for e in head_tree if e["path"] == PATH)["sha"] = blob_id(raw)
    api[blob_key(raw)] = git_blob(raw)
    refused(api, "not bound to its source")


# --- Content binding ------------------------------------------------------------


def test_blob_response_sha_differs_from_tree(on):
    api = make_api()
    api[blob_key(NEW_PRIMARY)]["sha"] = "c" * 40
    refused(api, "not the blob of its tree")


def test_blob_without_base64_content_is_refused(on):
    """The contents API shape of a file over 1 MB: no content."""
    api = make_api()
    api[blob_key(NEW_PRIMARY)].update(encoding="none", content="")
    refused(api, "not the blob of its tree")


def test_blob_bytes_do_not_hash_to_the_tree_blob(on):
    api = make_api()
    swapped = git_blob(primary("Substituted text."))
    swapped["sha"] = blob_id(NEW_PRIMARY)  # claims the tree's blob id
    api[blob_key(NEW_PRIMARY)] = swapped
    refused(api, "does not hash to its Git blob")


def test_old_bytes_bound_too(on):
    api = make_api()
    swapped = git_blob(primary("Substituted old."))
    swapped["sha"] = blob_id(OLD_PRIMARY)
    api[blob_key(OLD_PRIMARY)] = swapped
    refused(api, "does not hash to its Git blob")


def test_size_mismatch(on):
    api = make_api()
    api[blob_key(NEW_PRIMARY)]["size"] += 1
    refused(api, "size differs")


def test_primary_over_one_megabyte_is_read_through_the_blob_api(on):
    big = primary("x" * (2 * 1024 * 1024))
    reads = Reads(make_api(new_primary=big))
    record = verify_replacement_candidate(SELECTOR, fetch=reads)
    assert record["primary"]["new_sha256"] == sha256(big)
    assert blob_key(big) in reads.paths
    assert not any("/contents/" in path for path in reads.paths)


def test_blob_over_its_bound_is_refused_before_decoding(on, monkeypatch):
    monkeypatch.setattr(rra, "MAX_MODULE_BYTES", len(NEW_PRIMARY) - 1)
    refused(make_api(), "exceeds its bound")


def test_merge_base_differs_from_the_pr_base(on):
    api = make_api()
    api[ROOT + f"/compare/{BASE}...{HEAD}"]["merge_base_commit"] = {"sha": "c" * 40}
    refused(api, "descend from the current main head")


# --- Predecessor owner -----------------------------------------------------------


def test_zero_owners_are_admitted_with_an_empty_census(on):
    """Owner decision 2026-12-01: no owner is evidence too; the base bytes rule."""
    record = admit(make_api(owners={}))
    assert record["predecessor"]["owners"] == []
    assert record["predecessor"]["primary_sha256"] == sha256(OLD_PRIMARY)


def exact_owner(layout_path: str, payload: dict) -> bytes:
    """``payload`` with applied_files that cover exactly the pair at that position."""
    payload = copy.deepcopy(payload)
    payload["applied_files"] = old_files(relative=layout_path == JURISDICTION)
    return encode(payload)


@pytest.mark.parametrize(
    "layouts",
    [
        (CANONICAL, HISTORICAL),
        (CANONICAL, JURISDICTION),
        (JURISDICTION, HISTORICAL),
        (CANONICAL, JURISDICTION, HISTORICAL),
    ],
)
def test_several_exact_owners_are_all_in_the_census(on, layouts):
    """Distinct bytes per owner: each entry binds its own blob, digest and size."""
    shapes = [manual_v1(), deterministic_repair_v1(), signed_v5()]
    labels = ["v1-manual", "deterministic-repair", "v5-signed-shape"]
    owners = {path: exact_owner(path, shape) for path, shape in zip(layouts, shapes)}
    census = admit(make_api(owners=owners))["predecessor"]["owners"]
    assert [owner["path"] for owner in census] == sorted(layouts)
    by_path = {owner["path"]: owner for owner in census}
    assert len({raw for raw in owners.values()}) == len(layouts)
    for (path, raw), label in zip(owners.items(), labels):
        owner = by_path[path]
        assert owner["blob_sha"] == blob_id(raw)
        assert owner["sha256"] == sha256(raw)
        assert owner["size"] == len(raw)
        assert owner["coverage"] == "exact"
        assert owner["signature_verified"] is False
        # The manual class needs repository paths; a jurisdiction owner lists
        # relative ones, so it is evidence of another shape there.
        expected = "other" if (label, path) == ("v1-manual", JURISDICTION) else label
        assert owner["evidence"] == expected


@pytest.mark.parametrize("layout", [CANONICAL, JURISDICTION, HISTORICAL])
def test_each_layout_alone_is_the_census(on, layout):
    api = make_api(owners={layout: encode(manual_v1())})
    (owner,) = predecessor_census(Reads(api), SELECTOR.repository, BASE, PATH)
    assert owner["path"] == layout
    assert owner["sha256"] == sha256(encode(manual_v1()))
    assert owner["size"] == len(encode(manual_v1()))
    assert owner["blob_sha"] == blob_id(encode(manual_v1()))


def test_census_lists_layouts_in_order(on):
    owners = {p: encode(manual_v1()) for p in (HISTORICAL, CANONICAL, JURISDICTION)}
    census = predecessor_census(
        Reads(make_api(owners=owners)), SELECTOR.repository, BASE, PATH
    )
    assert [o["layout"] for o in census] == [
        "canonical",
        "jurisdiction",
        "historical-root",
    ]


def test_owner_directory_counts_as_present_and_refuses(on):
    """``git ls-tree`` lists a tree at the path; the cli then refuses it."""
    api = make_api(owners={CANONICAL + "/x": b"{}"})
    with pytest.raises(AdmissionError, match="not a regular 100644 blob"):
        predecessor_census(Reads(api), SELECTOR.repository, BASE, PATH)


def test_owner_bytes_bound_to_tree(on):
    api = make_api()
    swapped = git_blob(b"{}")
    swapped["sha"] = blob_id(encode(manual_v1()))
    api[blob_key(encode(manual_v1()))] = swapped
    refused(api, "does not hash to its Git blob")


# Paths that the cli function and this module both see; the parity test runs
# the cli function with Git replaced by a recorder.
PARITY_PATHS = [
    "us/regulations/7-cfr/273/3.yaml",
    "us/regulations/7-cfr/273/10.yaml",
    "us/policies/usda/snap/state-plan-composition.yaml",
    PATH,
    "us-az/policies/des/faa5/na-eligibility-and-benefit-determination/"
    "fy-2026-benefit-calculation.yaml",
    "nz/legislation/act/1964/136/s-1.2.yaml",
    "us-tn/a/b",
    "us/x/y.z.yaml",
]


@pytest.mark.parametrize("source", PARITY_PATHS)
def test_owner_path_rules_equal_the_cli_function(source, monkeypatch):
    from axiom_encode import cli

    asked = []

    def git_bytes(repo, *args):
        asked.append(args[-1])
        return b"listed" if args[-1] == asked[0] else b""

    monkeypatch.setattr(cli, "_rulespec_migration_git_bytes", git_bytes)
    monkeypatch.setattr(cli, "_rulespec_migration_base_blob", lambda *a: b"")
    found = cli._legacy_replacement_base_manifest_path(
        Path("."), BASE, PurePosixPath(source)
    )
    assert tuple(asked) == rra._owner_manifest_candidates(source)
    assert found.as_posix() == rra._owner_manifest_candidates(source)[0]


@pytest.mark.parametrize("source", ["us/a.yaml", "/us/a/b.yaml", "us/../a/b.yaml"])
def test_owner_path_rules_refuse_like_the_cli_function(source):
    from axiom_encode import cli

    with pytest.raises(RuntimeError):
        cli._legacy_replacement_base_manifest_path(
            Path("."), BASE, PurePosixPath(source)
        )
    with pytest.raises(AdmissionError, match="canonical jurisdiction path"):
        rra._owner_manifest_candidates(source)


# --- Owner evidence labels -------------------------------------------------------


def classify(payload, *, companion=True, layout="canonical"):
    expected = {PATH: sha256(OLD_PRIMARY)}
    if companion:
        expected[COMPANION] = sha256(OLD_COMPANION)
    raw = payload if isinstance(payload, bytes) else encode(payload)
    return owner_evidence(
        raw, expected_files=expected, primary=PATH, citation=CITATION, layout=layout
    )


def test_label_v1_manual(on):
    assert classify(manual_v1()) == {
        "label": "v1-manual",
        "reasons": [],
        "signature_verified": False,
        "binds_current_bytes": True,
    }


def test_label_v1_manual_without_manual_exception_in_place(on):
    payload = manual_v1()
    del payload["manual_exception"]
    assert classify(payload)["label"] == "v1-manual"


def test_label_v1_generated(on):
    verdict = classify(generated_v1(), layout="jurisdiction")
    assert verdict["label"] == "v1-generated" and verdict["reasons"] == []
    assert verdict["binds_current_bytes"] is True


def test_label_v5_signed_shape(on):
    assert classify(signed_v5()) == {
        "label": "v5-signed-shape",
        "reasons": [],
        "signature_verified": False,
        "binds_current_bytes": True,
    }


def test_v5_owner_is_in_the_census(on):
    record = admit(make_api(owners={CANONICAL: encode(signed_v5())}))
    (owner,) = record["predecessor"]["owners"]
    assert owner["evidence"] == "v5-signed-shape"
    assert owner["signature_verified"] is False


@pytest.mark.parametrize(
    "change,label",
    [
        (lambda p: p["signature"].update(algorithm="hmac-sha256"), "other"),
        (lambda p: p["signature"].update(key_id="axiom-encode-apply-v1"), "other"),
        (lambda p: p["signature"].update(value="AAAA"), "other"),
        (lambda p: p["signature"].pop("value"), "other"),
        (lambda p: p.update(citation="us-az/other"), "v5-signed-shape"),
        (lambda p: p.pop("tool"), "v5-signed-shape"),
    ],
)
def test_v5_shape_problems_are_reasons_not_refusals(on, change, label):
    payload = signed_v5()
    change(payload)
    verdict = classify(payload)
    assert verdict["label"] == label and verdict["reasons"]


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["applied_files"].pop(),
        lambda p: p["applied_files"][0].update(sha256="0" * 64),
    ],
)
def test_binds_current_bytes_false_when_digests_differ(on, change):
    payload = signed_v5()
    change(payload)
    verdict = classify(payload)
    assert verdict["binds_current_bytes"] is False
    assert verdict["label"] == "v5-signed-shape"


def test_label_deterministic_repair(on):
    verdict = classify(deterministic_repair_v1(), layout="jurisdiction")
    assert verdict == {
        "label": "deterministic-repair",
        "reasons": [],
        "signature_verified": False,
        "binds_current_bytes": True,
    }
    record = admit(make_api(owners={JURISDICTION: encode(deterministic_repair_v1())}))
    (owner,) = record["predecessor"]["owners"]
    assert owner["evidence"] == "deterministic-repair"
    assert owner["binds_current_bytes"] is True


def test_deterministic_repair_refused_by_the_legacy_reader_too():
    issues = legacy_v1_manifest_issues(
        deterministic_repair_v1(),
        expected_files={PATH: sha256(OLD_PRIMARY), COMPANION: sha256(OLD_COMPANION)},
        expected_primary_path=PATH,
        expected_citation=CITATION,
        jurisdiction_prefix="us-az",
        allow_unmarked_manual_exception=True,
        allow_in_place_module_citation=True,
    )
    assert issues == ["legacy ownership manifest class is unsupported"]


def test_generated_with_module_path_citation_is_other(on):
    """Shape of the real shelter-deduction owner: citation is the module path."""
    verdict = classify(
        generated_v1("us-az/policies/des/faa5/example/block"), layout="jurisdiction"
    )
    assert verdict["label"] == "other"
    assert verdict["binds_current_bytes"] is True
    assert verdict["reasons"] == [
        "v1-generated shape refused: legacy generated ownership manifest "
        "citation is stale"
    ]


def test_manual_that_binds_only_the_companion_is_other(on):
    """Shape of the real state-plan-composition owner."""
    payload = manual_v1()
    payload["applied_files"] = payload["applied_files"][1:]
    verdict = classify(payload)
    assert verdict["label"] == "other"
    assert verdict["binds_current_bytes"] is False


def test_manual_apply_manifest_codex_is_other(on):
    """Shape of the real canonical 7 CFR 273.9 owner (codex backend, manual runner)."""
    payload = generated_v1()
    payload.update(tool="axiom-encode manual-apply-manifest", runner="manual")
    assert classify(payload, layout="jurisdiction")["label"] == "other"


@pytest.mark.parametrize(
    "raw,reason",
    [
        (b"\xff", "not strict UTF-8 JSON"),
        (b'{"schema_version": 1, "schema_version": 2}', "duplicate JSON key"),
        (b'{"a": NaN}', "non-finite"),
        (b'{"a": -Infinity}', "non-finite"),
        (b'{"a": 1e999}', "non-finite"),
        (b"[]", "not a JSON object"),
    ],
)
def test_label_unparseable(on, raw, reason):
    verdict = classify(raw)
    assert verdict["label"] == "unparseable"
    assert verdict["binds_current_bytes"] is None
    assert reason in verdict["reasons"][0]


@pytest.mark.parametrize("path", [CANONICAL, JURISDICTION, HISTORICAL])
def test_unparseable_owner_is_refused_in_every_layout(on, path):
    raw = b'{"schema_version": 1, "schema_version": 2}'
    refused(make_api(owners={path: raw}), "cannot be read for coverage")


@pytest.mark.parametrize(
    "raw,reason",
    [
        (encode({"schema_version": "axiom-encode/applied-rulespec/v6"}), "v6"),
        (encode({"schema_version": "axiom-encode/applied-rulespec/v4"}), "v4"),
        (encode({"schema_version": "axiom-encode/applied-rulespec/v1"}), "class"),
    ],
)
def test_label_other(on, raw, reason):
    verdict = classify(raw)
    assert verdict["label"] == "other"
    assert reason in verdict["reasons"][0]


@pytest.mark.parametrize(
    "payload", [manual_v1(), generated_v1(), deterministic_repair_v1(), signed_v5()]
)
def test_v1_label_matches_the_legacy_dispatch(payload):
    """The label this module names is the class the legacy reader dispatches to."""
    expected = {PATH: sha256(OLD_PRIMARY), COMPANION: sha256(OLD_COMPANION)}
    common = dict(expected_files=expected)
    label = rra._v1_label(payload)
    full = legacy_v1_manifest_issues(
        payload,
        **common,
        expected_primary_path=PATH,
        expected_citation=CITATION,
        jurisdiction_prefix="us-az",
        allow_unmarked_manual_exception=True,
        allow_in_place_module_citation=True,
    )
    if label == "v1-manual":
        assert full == legacy_manual_manifest_issues(
            payload, **common, allow_unmarked_manual_exception=True
        )
    elif label == "v1-generated":
        assert full == legacy_generated_manifest_issues(
            payload,
            **common,
            expected_primary_path=PATH,
            expected_citation=CITATION,
            jurisdiction_prefix="us-az",
            allow_in_place_module_citation=True,
        )
    else:
        assert full == ["legacy ownership manifest class is unsupported"]


# --- Record -----------------------------------------------------------------


def census_entry(**change):
    entry = {
        "path": CANONICAL,
        "layout": "canonical",
        "blob_sha": "5" * 40,
        "sha256": "4" * 64,
        "size": 10,
        "evidence": "deterministic-repair",
        "reasons": [],
        "signature_verified": False,
        "binds_current_bytes": False,
        "coverage": "exact",
    }
    entry.update(change)
    return entry


def ignored_entry(**change):
    entry = {
        "path": HISTORICAL,
        "layout": "historical-root",
        "blob_sha": "6" * 40,
        "sha256": "7" * 64,
        "size": 11,
        "coverage": "unrelated",
    }
    entry.update(change)
    return entry


def record_args(**change):
    args = dict(
        repository="TheAxiomFoundation/rulespec-us",
        pr=7,
        base_commit=BASE,
        candidate_commit=HEAD,
        citation=CITATION,
        rulespec_path=PATH,
        old_primary_sha256="1" * 64,
        new_primary_sha256="2" * 64,
        old_companion_sha256=None,
        new_companion_sha256="3" * 64,
        owners=[census_entry()],
    )
    args.update(change)
    return args


def test_record_schema_and_exact_keys(on):
    record = replacement_admission_record(**record_args())
    assert record["schema"] == "axiom-encode/reviewed-rulespec-replacement-admission/v2"
    assert set(record) == {
        "authorizes_signing",
        "base_commit",
        "candidate_commit",
        "citation",
        "companion",
        "predecessor",
        "pr",
        "primary",
        "repository",
        "rulespec_path",
        "schema",
    }
    assert set(record["primary"]) == {"old_sha256", "new_sha256"}
    assert set(record["companion"]) == {"old_sha256", "new_sha256"}
    assert record["predecessor"] == {
        "base_commit": BASE,
        "companion_sha256": None,
        "ignored_at_position": [],
        "owners": [dict(sorted(census_entry().items()))],
        "primary_sha256": "1" * 64,
    }
    assert record["authorizes_signing"] is False
    assert record["companion"]["old_sha256"] is None
    dumped = json.dumps(record)
    assert dumped == json.dumps(record, sort_keys=True)
    assert "generated_at" not in dumped and "time" not in dumped


def test_record_sorts_owners_and_drops_raw(on):
    owners = [
        census_entry(path=HISTORICAL, layout="historical-root") | {"raw": b"x"},
        census_entry(),
    ]
    record = replacement_admission_record(**record_args(owners=owners))
    assert [o["path"] for o in record["predecessor"]["owners"]] == sorted(
        [HISTORICAL, CANONICAL]
    )
    assert "raw" not in json.dumps(record)


def test_record_carries_ignored_manifests(on):
    record = replacement_admission_record(
        **record_args(ignored_at_position=[ignored_entry() | {"raw": b"x"}])
    )
    assert record["predecessor"]["ignored_at_position"] == [
        dict(sorted(ignored_entry().items()))
    ]


def test_record_with_no_owner(on):
    record = replacement_admission_record(**record_args(owners=[]))
    assert record["predecessor"]["owners"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"old_primary_sha256": "X" * 64},
        {"new_primary_sha256": "1" * 64},
        {"old_companion_sha256": "short"},
        {"base_commit": "main"},
        {"owners": [census_entry(layout="jurisdiction")]},
        {"owners": [census_entry(path="us-az/other.json")]},
        {"owners": [census_entry(evidence="v5-signed")]},
        {"owners": [census_entry(signature_verified=True)]},
        {"owners": [census_entry(sha256="short")]},
        {"owners": [census_entry(binds_current_bytes="yes")]},
        {"owners": [census_entry(), census_entry()]},
        {"owners": [{"path": CANONICAL}]},
        {"owners": [census_entry(coverage="partial")]},
        {"owners": [census_entry(coverage="unrelated")]},
        {"owners": [census_entry(coverage="unreadable")]},
        {
            "owners": [
                census_entry(
                    path=HISTORICAL, layout="historical-root", coverage="unreadable"
                )
            ]
        },
        {"ignored_at_position": [ignored_entry(coverage="exact")]},
        {"ignored_at_position": [ignored_entry(layout="canonical")]},
        {"ignored_at_position": [ignored_entry(path=CANONICAL, layout="canonical")]},
    ],
)
def test_record_refuses_bad_inputs(on, change):
    with pytest.raises(AdmissionError):
        replacement_admission_record(**record_args(**change))


# --- Selector -----------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("country", "USA"),
        ("pr", 0),
        ("head", "main"),
        ("rulespec_path", "us-az/a/b.test.yaml"),
        ("rulespec_path", "us-az/../b.yaml"),
        ("citation", "nz/act/1"),
    ],
)
def test_selector_validation(field, value):
    fields = dict(SELECTOR.__dict__)
    fields[field] = value
    with pytest.raises(AdmissionError):
        ReplacementSelector(**fields)


# --- Owner layout semantics ---------------------------------------------------


def relative_v5() -> dict:
    payload = signed_v5()
    payload["applied_files"] = old_files(relative=True)
    return payload


def test_jurisdiction_owner_with_relative_entries_binds(on):
    record = admit(make_api(owners={JURISDICTION: encode(relative_v5())}))
    (owner,) = record["predecessor"]["owners"]
    assert owner["evidence"] == "v5-signed-shape"
    assert owner["binds_current_bytes"] is True
    assert classify(relative_v5(), layout="jurisdiction")["binds_current_bytes"]


def test_jurisdiction_owner_with_repository_paths_does_not_bind(on):
    """Readers prefix the jurisdiction: these entries name us-az/us-az/..."""
    verdict = classify(signed_v5(), layout="jurisdiction")
    assert verdict["binds_current_bytes"] is False
    assert "jurisdiction layout do not bind" in verdict["reasons"][0]
    record = admit(make_api(owners={JURISDICTION: encode(signed_v5())}))
    # Those entries name us-az/us-az/...: no path of the pair, so the
    # manifest is unrelated, left untouched and recorded by digest.
    assert record["predecessor"]["owners"] == []
    (ignored,) = record["predecessor"]["ignored_at_position"]
    assert ignored["coverage"] == "unrelated" and ignored["path"] == JURISDICTION


@pytest.mark.parametrize("layout", ["canonical", "historical-root"])
def test_root_owner_with_relative_entries_does_not_bind(on, layout):
    assert classify(relative_v5(), layout=layout)["binds_current_bytes"] is False
    verdict = classify(generated_v1(), layout=layout)
    assert verdict["label"] == "v1-generated"
    assert verdict["binds_current_bytes"] is False
    assert verdict["reasons"] == [
        f"applied_files read for the {layout} layout do not bind "
        "the exact old primary/test bytes"
    ]


def test_jurisdiction_manual_owner_cannot_bind(on):
    """The manual class needs repository paths; the layout needs relative ones."""
    assert classify(manual_v1(), layout="jurisdiction")["binds_current_bytes"] is False
    payload = manual_v1()
    payload["applied_files"] = old_files(relative=True)
    assert classify(payload, layout="jurisdiction")["label"] == "other"


def test_owner_reports_its_layout(on):
    for layout, path in (
        ("canonical", CANONICAL),
        ("jurisdiction", JURISDICTION),
        ("historical-root", HISTORICAL),
    ):
        api = make_api(owners={path: encode(manual_v1())})
        (owner,) = predecessor_census(Reads(api), SELECTOR.repository, BASE, PATH)
        assert owner["layout"] == layout


def test_unknown_layout_is_refused(on):
    with pytest.raises(AdmissionError, match="unknown owner manifest layout"):
        classify(manual_v1(), layout="root")


# --- Folded aliases ------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ".AXIOM/encoding-manifests/us-az/x.json",
        "us-az/.Axiom/encoding-manifests/x.json",
        ".axiom/INDEX/provisions_to_rules.json",
        ".AXIOM/index/provisions_to_rules.json",
    ],
)
def test_axiom_case_aliases_are_signing_owned(on, path):
    refused(make_api(extra_head={path: b"{}\n"}), "written by the signing run")


@pytest.mark.parametrize(
    "path",
    [
        ".axiom./encoding-manifests/x.json",
        "us-az/.axiom../x.json",
        "us-az/\uff0eaxiom/x.json",
        "us-az/policies/des/faa5/example/bl\u00f6ck.yaml",
        "us-az/policies/des/faa5/example/block .yaml",
    ],
)
def test_non_plain_changed_paths_are_refused(on, path):
    refused(make_api(extra_head={path: b"x\n"}), "not a plain ASCII path")


@pytest.mark.parametrize(
    "segment", [".AXIOM", ".axiom.", ".axiom. ", "\uff0eaxiom", ".\uff41xiom"]
)
def test_signing_owned_folds_every_alias(segment):
    assert rra._is_signing_owned(f"us/{segment}/x.json")
    assert not rra._is_signing_owned(INDEX_PATH)


@pytest.mark.parametrize(
    "rulespec_path",
    [
        "us/.AXIOM/foo/x.yaml",
        "us/.axiom/foo/x.yaml",
        "us/a./b/x.yaml",
        "us/\u00e4/b/x.yaml",
    ],
)
def test_selector_refuses_folded_or_non_plain_primary(rulespec_path):
    with pytest.raises(AdmissionError):
        ReplacementSelector("us", 7, HEAD, "us/x", rulespec_path, "b")


# --- Case collisions -----------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "us-az/policies/des/faa5/example/Block.yaml",
        "us-az/policies/des/faa5/example/BLOCK.test.yaml",
        "us-az/policies/des/faa5/Example/other.yaml",
        "US-AZ/readme.md",
        "us-az/policies/des/faa5/example/block.yaml./x",
    ],
)
def test_case_collision_with_the_primary_or_its_directories(on, path):
    refused(make_api(extra_both={path: b"x\n"}), "collides with")


def test_case_collision_only_at_the_head_is_refused(on):
    api = make_api(extra_head={"us-az/policies/des/faa5/example/Block.yaml": b"x"})
    with pytest.raises(AdmissionError, match="collides with|not a plain|outside"):
        admit(api)


def test_owner_case_variant_alone_is_refused(on):
    variant = CANONICAL.replace("example/block.json", "example/Block.json")
    with pytest.raises(AdmissionError, match="case variant"):
        predecessor_census(
            Reads(make_api(owners={variant: encode(manual_v1())})),
            SELECTOR.repository,
            BASE,
            PATH,
        )


def test_owner_and_its_case_variant_are_refused(on):
    variant = CANONICAL.replace("us-az/", "US-AZ/", 1)
    owners = {CANONICAL: encode(manual_v1()), variant: encode(manual_v1())}
    refused(make_api(owners=owners), "case variant")


def test_case_collision_with_an_owner_directory(on):
    refused(
        make_api(extra_both={".axiom/Encoding-Manifests/x.json": b"{}"}),
        "collides with",
    )


def test_unrelated_paths_do_not_collide(on):
    assert admit(make_api(extra_both={"us-az/policies/other/Block.yaml": b"x"}))


def test_owner_lookup_alone_refuses_a_directory_collision(on):
    api = make_api(extra_both={".axiom/Encoding-Manifests/x.json": b"{}"})
    with pytest.raises(AdmissionError, match="collides with"):
        predecessor_census(Reads(api), SELECTOR.repository, BASE, PATH)


def test_head_only_owner_directory_collision_reaches_the_final_check(on, monkeypatch):
    """Defence in depth: with the scope check out of the way, the final
    owner check against the head tree refuses a head-only owner alias."""
    api = make_api()
    alias = ".axiom/encoding-manifests/US-AZ/x.json"
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"] += [
        {"path": ".axiom/encoding-manifests/US-AZ", "type": "tree"}
        | {"mode": "040000", "sha": "f" * 40},
        entry(alias, b"{}"),
    ]
    monkeypatch.setattr(rra, "replacement_scope_issue", lambda *args: None)
    refused(api, ".axiom/encoding-manifests/US-AZ collides with")


def test_head_only_owner_alias_is_refused_by_the_scope_first(on):
    api = make_api()
    alias = ".axiom/encoding-manifests/US-AZ/x.json"
    api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"].append(entry(alias, b"{}"))
    for item in change_set(api):
        item.append({"filename": alias, "status": "added"})
    api[PR]["changed_files"] += 1
    refused(api, "written by the signing run")


def test_pr_file_count_differs_from_its_file_list(on):
    api = make_api()
    api[PR]["changed_files"] += 1
    refused(api, "file count differs")


@pytest.mark.parametrize(
    "alias,colliding",
    [
        (
            ".axiom/index/Provisions_to_rules.json",
            ".axiom/index/Provisions_to_rules.json",
        ),
        (".axiom/INDEX/other.json", ".axiom/INDEX"),
    ],
)
def test_changed_index_is_checked_for_case_collisions(on, alias, colliding):
    refused(
        make_api(extra_head={INDEX_PATH: b"{}\n"}, extra_both={alias: b"OUTSIDE\n"}),
        f"{colliding} collides with",
    )


def test_unchanged_index_alias_is_not_an_admitted_collision(on):
    """Without an index change the index is not admitted, as before."""
    assert admit(make_api(extra_both={".axiom/INDEX/other.json": b"x\n"}))


# --- Empty directories and entry kinds -----------------------------------------

EMPTY = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def tree_entry(path: str, sha: str = EMPTY) -> dict:
    return {"path": path, "type": "tree", "mode": "040000", "sha": sha}


def add_to(api, ref, *entries):
    api[ROOT + f"/git/trees/{ref}?recursive=1"]["tree"].extend(entries)


def test_empty_alternate_owner_tree_added_in_the_head(on):
    """The reviewer's case: a second owner as an empty tree at the head."""
    api = make_api()
    add_to(
        api,
        HEAD,
        tree_entry("us-az/.axiom", "f" * 40),
        tree_entry("us-az/.axiom/encoding-manifests", "f" * 40),
        tree_entry("us-az/.axiom/encoding-manifests/policies", "f" * 40),
        tree_entry(JURISDICTION),
    )
    refused(api, "empty directory " + JURISDICTION)


@pytest.mark.parametrize(
    "path",
    [".axiom/legacy-replacements/x", "us-az/policies/des/faa5/example/new"],
)
def test_empty_tree_added(on, path):
    api = make_api()
    add_to(api, HEAD, tree_entry(path))
    refused(api, "empty directory " + path)


def test_terminal_tree_with_another_id_added(on):
    api = make_api()
    add_to(api, HEAD, tree_entry(".axiom/receipts", "1" * 40))
    refused(api, "empty directory .axiom/receipts")


def test_empty_tree_removed(on):
    api = make_api()
    add_to(api, BASE, tree_entry(".axiom/empty"))
    refused(api, "empty directory .axiom/empty")


def test_unchanged_empty_tree_is_admitted(on):
    api = make_api()
    add_to(api, BASE, tree_entry("us-az/empty"))
    add_to(api, HEAD, tree_entry("us-az/empty"))
    assert admit(api)["pr"] == 7


@pytest.mark.parametrize("ref", [BASE, HEAD])
def test_submodule_anywhere_is_refused(on, ref):
    api = make_api()
    add_to(
        api,
        ref,
        {"path": "vendor", "type": "commit", "mode": "160000"} | {"sha": "1" * 40},
    )
    with pytest.raises(
        AdmissionError, match="holds vendor, which is not a blob or a directory"
    ):
        admit(api)


def test_companion_symlink_on_main_made_regular(on):
    """Base companion mode 120000, head 100644, same blob: refused."""
    api = make_api(companion="unchanged")
    base = api[ROOT + f"/git/trees/{BASE}?recursive=1"]["tree"]
    next(e for e in base if e["path"] == COMPANION)["mode"] = "120000"
    for item in change_set(api):
        item.append({"filename": COMPANION, "status": "modified"})
    api[PR]["changed_files"] += 1
    refused(api, COMPANION + " on main is not a regular 100644 blob")


def test_directory_listed_with_the_empty_tree_id_and_children(on):
    """An inconsistent listing: the empty tree id on a directory with files."""
    api = make_api()
    head = api[ROOT + f"/git/trees/{HEAD}?recursive=1"]["tree"]
    next(e for e in head if e["path"] == "us-az")["sha"] = EMPTY
    refused(api, "empty directory us-az")


# --- Coverage of a manifest at an owner position (review round 4) --------------

OTHER = "us-az/policies/other.yaml"


def coverage_of(entries, layout):
    return owner_coverage(
        encode({"applied_files": entries}), layout=layout, primary=PATH
    )


LAYOUT_OF = {
    CANONICAL: "canonical",
    JURISDICTION: "jurisdiction",
    HISTORICAL: "historical-root",
}


def entries_for(layout, paths):
    """applied_files that name ``paths`` as a reader of ``layout`` resolves them."""
    strip = layout == "jurisdiction"
    return [
        {"path": p.removeprefix("us-az/") if strip else p, "sha256": "1" * 64}
        for p in paths
    ]


@pytest.mark.parametrize("layout", ["canonical", "jurisdiction", "historical-root"])
@pytest.mark.parametrize(
    "paths,expected",
    [
        ([PATH, COMPANION], ("exact", ())),
        ([PATH], ("exact", ())),
        ([COMPANION], ("exact", ())),
        ([PATH, COMPANION, OTHER], ("partial", (OTHER,))),
        ([OTHER], ("unrelated", ())),
        ([], ("unrelated", ())),
    ],
)
def test_coverage_classes_in_each_layout(on, layout, paths, expected):
    assert coverage_of(entries_for(layout, paths), layout) == expected


@pytest.mark.parametrize("layout", ["canonical", "jurisdiction", "historical-root"])
@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b'{"applied_files": [], "applied_files": []}',
        b"[]",
        b"{}",
        b'{"applied_files": {}}',
        b'{"applied_files": [{"sha256": "x"}]}',
        b'{"applied_files": [7]}',
    ],
)
def test_coverage_unreadable_in_each_layout(on, layout, raw):
    assert owner_coverage(raw, layout=layout, primary=PATH) == ("unreadable", ())


def test_deleted_entries_are_not_coverage(on):
    entries = [*entries_for("canonical", [PATH]), {"path": OTHER, "deleted": True}]
    assert coverage_of(entries, "canonical") == ("exact", ())


def test_jurisdiction_layout_resolves_relative_paths(on):
    """Repository paths in a jurisdiction manifest name us-az/us-az/...: unrelated."""
    assert coverage_of(entries_for("canonical", [PATH]), "jurisdiction") == (
        "unrelated",
        (),
    )


def test_reviewer_partial_owner_is_refused_through_the_verifier(on):
    """Round-4 reproduction (a): superseding would retire other.yaml's owner."""
    manifest = manual_v1()
    manifest["applied_files"].append({"path": OTHER, "sha256": sha256(b"OTHER")})
    refused(
        make_api(owners={CANONICAL: encode(manifest)}, extra_both={OTHER: b"OTHER"}),
        f"also covers {OTHER}",
    )


def test_reviewer_california_owner_at_historical_root_is_ignored(on):
    """Round-4 reproduction (b): another jurisdiction's module at the same
    relative path is not superseded; it is recorded, by digest, as ignored.
    (Its relative spelling, ``policies/des/...`` without a jurisdiction, is
    refused instead: ``test_pre_monorepo_owner_of_another_citation_refuses``.)
    """
    manifest = deterministic_repair_v1()
    manifest["applied_files"] = [
        {"path": "us-ca/policies/des/faa5/example/block.yaml", "sha256": "1" * 64}
    ]
    raw = encode(manifest)
    record = admit(make_api(owners={CANONICAL: encode(manual_v1()), HISTORICAL: raw}))
    predecessor = record["predecessor"]
    assert [o["path"] for o in predecessor["owners"]] == [CANONICAL]
    assert predecessor["ignored_at_position"] == [
        {
            "blob_sha": blob_id(raw),
            "coverage": "unrelated",
            "layout": "historical-root",
            "path": HISTORICAL,
            "sha256": sha256(raw),
            "size": len(raw),
        }
    ]


@pytest.mark.parametrize("path", [CANONICAL, JURISDICTION, HISTORICAL])
@pytest.mark.parametrize(
    "raw",
    [
        b'{"applied_files": 1, "applied_files": 2}',
        b"{}",
        b'{"applied_files": [7]}',
    ],
)
def test_unreadable_owner_is_refused_in_every_layout(on, path, raw):
    refused(make_api(owners={path: raw}), "cannot be read for coverage")


def partial_with_bad_metadata(path: str, metadata: bytes) -> bytes:
    """A partial owner (pair plus OTHER) made unreadable by bad metadata."""
    manifest = manual_v1()
    manifest["applied_files"] = old_files(relative=path == JURISDICTION)
    other = OTHER.removeprefix("us-az/") if path == JURISDICTION else OTHER
    manifest["applied_files"].append({"path": other, "sha256": sha256(b"OTHER")})
    text = json.dumps(manifest, sort_keys=True)
    return (text[:-1] + ", " + metadata.decode() + "}").encode()


@pytest.mark.parametrize("path", [CANONICAL, JURISDICTION, HISTORICAL])
@pytest.mark.parametrize(
    "metadata",
    [
        b'"tool": "duplicate"',
        b'"generated_at": NaN',
        b'"trace_sha256": Infinity',
        b'"size": 1e999',
    ],
)
def test_partial_owner_with_bad_metadata_is_refused(on, path, metadata):
    """Round-5 reproduction: unreadable must not hide a claim on OTHER."""
    raw = partial_with_bad_metadata(path, metadata)
    assert owner_coverage(raw, layout=LAYOUT_OF[path], primary=PATH) == (
        "unreadable",
        (),
    )
    refused(
        make_api(owners={path: raw}, extra_both={OTHER: b"OTHER"}),
        "cannot be read for coverage",
    )


def test_companion_only_owner_is_exact(on):
    """Shape of the real state-plan-composition owner: it lists the companion."""
    manifest = manual_v1()
    manifest["applied_files"] = manifest["applied_files"][1:]
    (owner,) = admit(make_api(owners={CANONICAL: encode(manifest)}))["predecessor"][
        "owners"
    ]
    assert owner["coverage"] == "exact"
    assert owner["binds_current_bytes"] is False


# --- A pre-monorepo owner at the historical-root position (gap D1) ------------
#
# Shape of .axiom/encoding-manifests/statutes/7/2014/a.json on rulespec-us
# main: a v1 generated owner whose applied_files name the module without the
# jurisdiction (``statutes/7/2014/a.yaml``) and whose citation is the unit.

RIVAL = "us-ca/policies/des/faa5/example/block.yaml"
ROOT_RIVAL = "policies/des/faa5/example/block.yaml"


def pre_monorepo_v1(*, citation: str | None = CITATION, extra=()) -> dict:
    manifest = generated_v1()
    manifest["applied_files"] = old_files(relative=True) + [
        {"path": path, "sha256": "1" * 64} for path in extra
    ]
    if citation is None:
        del manifest["citation"]
    else:
        manifest["citation"] = citation
    return manifest


def historical_coverage(manifest, *, citation=CITATION, tree=(PATH, COMPANION)):
    return owner_coverage(
        encode(manifest),
        layout="historical-root",
        primary=PATH,
        citation=citation,
        tree_paths=None if tree is None else frozenset(tree),
    )


def test_pre_monorepo_owner_is_exact(on):
    assert historical_coverage(pre_monorepo_v1()) == ("exact", ())
    # Only the companion, or only the primary, as for any owner.
    for files in ([old_files(relative=True)[0]], [old_files(relative=True)[1]]):
        manifest = pre_monorepo_v1()
        manifest["applied_files"] = files
        assert historical_coverage(manifest) == ("exact", ())


def test_pre_monorepo_owner_is_superseded_through_the_verifier(on):
    raw = encode(pre_monorepo_v1())
    record = admit(make_api(owners={HISTORICAL: raw}))
    (owner,) = record["predecessor"]["owners"]
    assert owner["path"] == HISTORICAL
    assert owner["layout"] == "historical-root"
    assert owner["coverage"] == "exact"
    assert owner["sha256"] == sha256(raw)
    assert record["predecessor"]["ignored_at_position"] == []
    # Beside a canonical owner, both are superseded.
    record = admit(make_api(owners={CANONICAL: encode(manual_v1()), HISTORICAL: raw}))
    assert [o["path"] for o in record["predecessor"]["owners"]] == sorted(
        [CANONICAL, HISTORICAL]
    )


@pytest.mark.parametrize(
    "citation",
    [
        "us-az/manual/des/faa5/example/block-2",
        "us-az:policies/des/faa5/example/block",
        "us-ca/manual/des/faa5/example/block-1",
        "",
        None,
    ],
)
def test_pre_monorepo_owner_of_another_citation_refuses(on, citation):
    manifest = pre_monorepo_v1(citation=citation)
    assert historical_coverage(manifest) == ("ambiguous", ())
    refused(
        make_api(owners={HISTORICAL: encode(manifest)}),
        "not this module's owner beyond doubt: its citation",
    )


def test_pre_monorepo_owner_needs_a_citation_and_the_tree(on):
    assert historical_coverage(pre_monorepo_v1(), citation=None) == ("ambiguous", ())
    assert historical_coverage(pre_monorepo_v1(), tree=None) == ("ambiguous", ())


@pytest.mark.parametrize("rival", [RIVAL, ROOT_RIVAL])
def test_pre_monorepo_owner_with_two_candidate_modules_refuses(on, rival):
    """The same relative path is also a file of another jurisdiction (or a
    file at the repository root): the manifest may be that module's owner."""
    assert historical_coverage(pre_monorepo_v1(), tree=(PATH, COMPANION, rival)) == (
        "ambiguous",
        (rival,),
    )
    refused(
        make_api(
            owners={HISTORICAL: encode(pre_monorepo_v1())}, extra_both={rival: b"x"}
        ),
        f"another file has the same relative path \\({rival}\\)",
    )


def test_pre_monorepo_owner_that_covers_another_file_refuses(on):
    manifest = pre_monorepo_v1(extra=["policies/other.yaml"])
    assert historical_coverage(manifest) == ("partial", (OTHER,))
    refused(
        make_api(owners={HISTORICAL: encode(manifest)}, extra_both={OTHER: b"OTHER"}),
        f"also covers {OTHER}",
    )


def test_relative_entries_of_another_module_stay_unrelated(on):
    manifest = pre_monorepo_v1()
    manifest["applied_files"] = [{"path": "policies/other.yaml", "sha256": "1" * 64}]
    assert historical_coverage(manifest) == ("unrelated", ())
    raw = encode(manifest)
    record = admit(make_api(owners={HISTORICAL: raw}))
    assert record["predecessor"]["owners"] == []
    assert [i["path"] for i in record["predecessor"]["ignored_at_position"]] == [
        HISTORICAL
    ]


@pytest.mark.parametrize("layout", ["canonical", "jurisdiction"])
def test_only_the_historical_root_layout_reads_relative_paths(on, layout):
    """A root canonical manifest with relative paths names no path of the
    pair, as before; a jurisdiction manifest's relative paths are its own."""
    raw = encode(pre_monorepo_v1())
    expected = ("unrelated", ()) if layout == "canonical" else ("exact", ())
    assert (
        owner_coverage(
            raw,
            layout=layout,
            primary=PATH,
            citation=CITATION,
            tree_paths=frozenset({PATH, COMPANION}),
        )
        == expected
    )


def test_jurisdiction_directory_names_are_the_guards():
    from axiom_encode import cli

    assert rra._JURISDICTION_PART.pattern == cli._OWNER_LAYOUT_JURISDICTION.pattern


def _covers_pair_cases():
    owner = [p.removeprefix("us-az/") for p in (PATH, COMPANION)]
    paths = [PATH, COMPANION, OTHER, RIVAL, *owner, "policies/other.yaml"]
    for size in (0, 1, 2):
        for first in range(len(paths)):
            for second in range(first, len(paths)) if size == 2 else [first]:
                yield [paths[first], paths[second]][:size] if size else []


@pytest.mark.parametrize("layout", ["canonical", "jurisdiction", "historical-root"])
def test_receipt_covers_pair_agrees_with_owner_coverage(on, layout):
    """The receipt's persistent check refuses a manifest at an ignored owner
    position that names the module. Admission must never record one as
    ignored: ``unrelated`` here exactly when ``covers_pair`` is False."""
    from axiom_encode import reviewed_replacement_receipt as receipt

    position = dict(zip(rra.LAYOUTS, rra._owner_manifest_candidates(PATH)))[layout]
    for entries in _covers_pair_cases():
        for citation in (CITATION, "us-ca/other"):
            manifest = {
                "applied_files": [{"path": p} for p in entries],
                "citation": citation,
            }
            raw = encode(manifest)
            for tree in ((PATH, COMPANION), (PATH, COMPANION, RIVAL)):
                coverage, _ = owner_coverage(
                    raw,
                    layout=layout,
                    primary=PATH,
                    citation=CITATION,
                    tree_paths=frozenset(tree),
                )
                names = receipt.covers_pair(raw, path=position, primary=PATH)
                assert (coverage == "unrelated") is (names is False), (
                    entries,
                    citation,
                    tree,
                )


def test_admission_agrees_with_the_guards_old_layout_reader(on, tmp_path):
    """Where the merge guard's old-layout owner check counts a historical-root
    manifest for this module (and so refuses a change that leaves it), the
    admission never records it as ignored: it supersedes it or refuses."""
    from axiom_encode import cli

    for path in (PATH, COMPANION):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
    owner = tmp_path / HISTORICAL
    owner.parent.mkdir(parents=True, exist_ok=True)
    pair = {PATH, COMPANION}
    for entries in _covers_pair_cases():
        for citation in (CITATION, "us-ca/other"):
            raw = encode(
                {"applied_files": [{"path": p} for p in entries], "citation": citation}
            )
            owner.write_bytes(raw)
            guard = cli._old_layout_owner_coverage(
                tmp_path,
                Path(HISTORICAL),
                layout="historical-root",
                jurisdiction="us-az",
            )
            coverage, _ = owner_coverage(
                raw,
                layout="historical-root",
                primary=PATH,
                citation=CITATION,
                tree_paths=frozenset(pair),
            )
            if guard & pair:
                assert coverage != "unrelated", (entries, citation)
