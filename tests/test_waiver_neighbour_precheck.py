"""The waiver neighbour pre-check (scripts/waiver_neighbour_precheck.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/waiver_neighbour_precheck.py"
_SPEC = importlib.util.spec_from_file_location("waiver_neighbour_precheck", SCRIPT)
wnp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wnp)

PINS = {
    "axiom_encode_version": "0.0.1",
    "axiom_encode_ref": "a" * 40,
    "axiom_rules_engine_ref": "b" * 40,
    "axiom_compose_ref": "c" * 40,
}
TOOLCHAIN = "[workflow_toolchain]\n" + "".join(
    f'{k} = "{v}"\n' for k, v in PINS.items()
)
MODULE = "format: rulespec/v1\nrules: []\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def _write(root: Path, rel: str, text: str = MODULE) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A rulespec-us repository with a waived parent and a passing module."""

    root = tmp_path / "src" / "rulespec-us"
    root.mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    _write(root, ".axiom/workflow-toolchain.toml", TOOLCHAIN)
    _write(
        root,
        "known-validation-gaps.yaml",
        "validate_failures:\n"
        "  us/statutes/26/32.yaml:\n"
        "    active:\n"
        "      fingerprint: sha256:ledger32\n",
    )
    _write(root, "us/statutes/26/32.yaml", "imports:\n  - us:statutes/26/24\n")
    _write(root, "us/statutes/26/24.yaml")
    _write(root, "us/regulations/7-cfr/273/5.yaml", "text: see 273.5(b)\n")
    _write(
        root,
        "us/regulations/7-cfr/273/9.yaml",
        "imports:\n  - us:regulations/7-cfr/273/5/b\n",
    )
    _write(root, "us-az/policies/des/faa3/residency/block-1.yaml")
    _write(root, "us-az/policies/des/faa3/other/block-1.yaml")
    _write(root, "us-az/policies/des/faa3/residency/block-2/x.yaml")
    _git(root, "add", "-A")
    _git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@invalid",
        "commit",
        "-q",
        "-m",
        "base",
    )
    return root


def _worktree(repo: Path, name: str) -> Path:
    tree = repo.parent.parent / name / "rulespec-us"
    tree.parent.mkdir(parents=True)
    _git(repo, "worktree", "add", "-q", "--detach", str(tree), "HEAD")
    return tree


# --- classes ---------------------------------------------------------------


def test_place_classes_cover_ancestor_sibling_descendant_and_section(
    repo: Path,
) -> None:
    modules = wnp.all_module_paths(repo)
    got = wnp.place_neighbours(
        modules,
        ["us/statutes/26/32/e.yaml", "us-az/policies/des/faa3/residency/block-2.yaml"],
    )
    assert got["us/statutes/26/32.yaml"] == [
        "ancestor of us/statutes/26/32/e.yaml",
        "section of us/statutes/26/32/e.yaml",
    ]
    # Siblings in a policies directory (gap c) and modules below the new path.
    assert (
        "sibling of us-az/policies/des/faa3/residency/block-2.yaml"
        in got["us-az/policies/des/faa3/residency/block-1.yaml"]
    )
    assert got["us-az/policies/des/faa3/residency/block-2/x.yaml"] == [
        "descendant of us-az/policies/des/faa3/residency/block-2.yaml"
    ]
    assert "us-az/policies/des/faa3/other/block-1.yaml" not in got


def test_section_class_reaches_other_jurisdictions() -> None:
    modules = [
        "us/statutes/26/32.yaml",
        "us-az/statutes/26/32/a.yaml",
        "us/statutes/26/24.yaml",
    ]
    got = wnp.place_neighbours(modules, ["us/statutes/26/32/e.yaml"])
    assert set(got) == {"us/statutes/26/32.yaml", "us-az/statutes/26/32/a.yaml"}


def test_text_classes_find_importers_of_new_directories_and_citations(
    repo: Path,
) -> None:
    modules = wnp.all_module_paths(repo)
    new = ["us/regulations/7-cfr/273/5/b/4.yaml"]
    dirs = wnp.new_directories(repo, new)
    assert dirs == ["us/regulations/7-cfr/273/5", "us/regulations/7-cfr/273/5/b"]
    got = wnp.text_neighbours(repo, modules, new, dirs)
    # 273/9 imports the directory that the new module creates (gap b).
    assert "mention: 7-cfr/273/5/b" in got["us/regulations/7-cfr/273/9.yaml"]
    assert got["us/regulations/7-cfr/273/5.yaml"] == ["citation: CFR section 273.5"]


def test_statute_citation_class_reads_only_statutes(tmp_path: Path) -> None:
    _write(tmp_path, "us/statutes/26/152.yaml", "text: as defined in section 32\n")
    _write(tmp_path, "us/statutes/26/1.yaml", "name: section_32_c_amount\n")
    _write(tmp_path, "us/statutes/26/2.yaml", "text: 132 and 32a are not 32 x\n")
    _write(tmp_path, "us/policies/irs/x.yaml", "text: section 32\n")
    modules = wnp.all_module_paths(tmp_path)
    got = wnp.text_neighbours(tmp_path, modules, ["us/statutes/26/32/e.yaml"], [])
    assert set(got) == {
        "us/statutes/26/152.yaml",
        "us/statutes/26/1.yaml",
        "us/statutes/26/2.yaml",
    }


def test_selector_reasons_other_than_searches_are_fingerprinted() -> None:
    selected = {
        "us/a.yaml": [f"{wnp.SEARCHES_REASON}: us/n.yaml"],
        "us/comp.yaml": ["validation reads changed path: us/n.yaml"],
        "us/unknown.yaml": ["validation read set could not be established: x"],
        "us/odd.yaml": ["a reason kind nobody knows: y", f"{wnp.SEARCHES_REASON}: z"],
        "us/bare.yaml": [],
        "us/n.yaml": ["module changed"],
    }
    got = wnp.selector_fingerprint_set(selected, ["us/n.yaml"])
    assert set(got) == {
        "us/comp.yaml",
        "us/unknown.yaml",
        "us/odd.yaml",
        "us/bare.yaml",
    }


# --- scan-site guard ---------------------------------------------------------


def test_guard_runs_on_the_installed_encoder() -> None:
    """The table is reviewed for the pinned encoder; a newer encoder may refuse."""

    import axiom_encode

    issues = wnp.guard_issues(Path(axiom_encode.__file__).resolve().parent)
    assert all(
        i.startswith(("unreviewed reader site", "reviewed reader site changed"))
        for i in issues
    )
    for key, (digest, label) in wnp.REVIEWED_SITES.items():
        kind, _, rest = key.partition(" ")
        assert kind in {"scan", "exist"} and ":" in rest and len(digest) == 16 and label


def test_guard_refuses_an_unreviewed_scan_and_a_called_dead_check(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "axiom_encode"
    _write(
        pkg,
        "harness/validator_pipeline.py",
        "class ValidatorPipeline:\n"
        "    def _check_resolved_canonical_concept_imports(self):\n"
        "        return resolve_canonical_concepts_from_text()\n"
        "    def validate(self, root):\n"
        "        self._check_resolved_canonical_concept_imports()\n"
        "        return list(root.rglob('*.yaml'))\n",
    )
    issues = wnp.guard_issues(pkg)
    assert any(
        "unreviewed reader site" in i and "ValidatorPipeline.validate" in i
        for i in issues
    )
    assert any(
        "_check_resolved_canonical_concept_imports is reviewed as not called" in i
        for i in issues
    )


def test_scan_sites_ignore_ast_walk_but_not_path_walk() -> None:
    src = (
        "import ast, os\n"
        "def f(t):\n    ast.walk(t)\n"
        "def g(p):\n    return list(p.walk())\n"
        "def h(t):\n    def walk(x):\n        return x\n    return walk(t)\n"
    )
    assert set(wnp.scan_sites(src)) == {"g"}


def test_guard_refuses_a_changed_reviewed_function(tmp_path: Path) -> None:
    pkg = tmp_path / "axiom_encode"
    _write(
        pkg,
        wnp.VALIDATOR_FILE,
        "def find_sibling_rule_name_collision_issues(content, rules_file):\n"
        "    return list(rules_file.parent.glob('*.yaml')) + list(rules_file.parent.parent.glob('*'))\n",
    )
    issues = [i for i in wnp.guard_issues(pkg) if "is missing" not in i]
    assert issues == [
        "reviewed reader site changed since review: "
        "scan harness/validator_pipeline.py:find_sibling_rule_name_collision_issues"
    ]


def test_guard_refuses_a_missing_validator_and_an_unreviewed_existence_check(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "axiom_encode"
    pkg.mkdir()
    assert "cannot run" in wnp.guard_issues(pkg)[0]
    _write(
        pkg,
        wnp.VALIDATOR_FILE,
        "def new_reader(root, cite):\n    return (root / cite).is_dir()\n",
    )
    issues = wnp.guard_issues(pkg)
    assert "guarded encoder file is missing: validation_waivers.py" in issues
    assert [i for i in issues if "is missing" not in i] == [
        "unreviewed reader site in the encoder: exist harness/validator_pipeline.py:new_reader"
    ]


# --- change set ----------------------------------------------------------------


def test_change_set_refuses_ignored_files_companions_and_new_roots(repo: Path) -> None:
    cand = _worktree(repo, "c1")
    _write(cand, ".gitignore", "*.tmp.yaml\n")
    _git(cand, "add", ".gitignore")
    _git(
        cand,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@invalid",
        "commit",
        "-q",
        "-m",
        "ignore",
    )
    _write(cand, "us/statutes/26/32/e.yaml")
    _write(cand, "us/statutes/26/24.test.yaml")  # companion of an existing module
    _write(cand, "us/statutes/26/x.tmp.yaml")  # ignored but readable
    _write(cand, "us-zz/policies/a/b.yaml")  # creates a jurisdiction
    added, refusals = wnp.change_set(repo, cand)
    text = "\n".join(refusals)
    assert "changed path is not an added file" not in text
    assert (
        "added path is not a RuleSpec module, companion or manifest: .gitignore" in text
    )
    assert (
        "added companion of a module that is not new: us/statutes/26/24.test.yaml"
        in text
    )
    assert "ignored file in the candidate: us/statutes/26/x.tmp.yaml" in text
    assert "added path creates a jurisdiction or root: us-zz/policies/a/b.yaml" in text
    assert "us/statutes/26/32/e.yaml" in added


def test_read_pins_refuses_a_missing_pin(tmp_path: Path) -> None:
    _write(
        tmp_path,
        wnp.TOOLCHAIN_FILE,
        '[workflow_toolchain]\naxiom_encode_version = "1"\n',
    )
    with pytest.raises(wnp.Refusal, match="does not declare"):
        wnp.read_pins(tmp_path)


# --- check_trees with a stubbed encoder ------------------------------------------


class FakeEncoder:
    """Stands in for the encoder subprocesses: analysis and fingerprints."""

    def __init__(self, base: dict, cand: dict, selector: dict | None = None, **enc):
        self.base, self.cand = base, cand
        self.selector = selector or {}
        self.enc = {
            "version": PINS["axiom_encode_version"],
            "head": PINS["axiom_encode_ref"],
            "clean": True,
            "package_dir": "x",
            **enc,
        }
        self.fingerprinted: dict[str, list[str]] = {}
        self.base_tree: Path | None = None
        self.fail_chunks = False
        self.success = True
        self.drop: set[str] = set()
        self.calls = 0
        self.delay = 0.0

    def run_encoder(self, s, *args, python=None):
        if args[0] == "_identity":
            return {k: self.enc[k] for k in ("version", "head", "clean")}
        cand = Path(args[args.index("--candidate-tree") + 1])
        base = Path(args[args.index("--base-tree") + 1])
        added = json.loads(Path(args[args.index("--added") + 1]).read_text())
        modules = wnp.all_module_paths(cand)
        new = [p for p in added if wnp.is_module_path(p)]
        dirs = wnp.new_directories(base, added)
        if args[0] == "_select":
            return {
                "encoder": self.enc,
                "scope": "incremental",
                "fallback_reason": None,
                "selected": len(self.selector),
                "seconds": 0,
                "reason_kinds": {},
                "fingerprint": wnp.selector_fingerprint_set(self.selector, new),
            }
        return {
            "encoder": self.enc,
            "guard_issues": [],
            "modules": len(modules),
            "new_modules": new,
            "new_directories": dirs,
            "classes": wnp.merge_reasons(
                wnp.place_neighbours(modules, new),
                wnp.text_neighbours(cand, modules, new, dirs),
            ),
        }

    def chunk(self, tree, chunk, pins, s, procs):
        label = "base" if Path(tree) == self.base_tree else "candidate"
        if self.calls:
            time.sleep(self.delay)
        self.calls += 1
        if procs.stopped:
            return None, "stopped"
        self.fingerprinted.setdefault(label, []).extend(chunk)
        if self.fail_chunks:
            return None, "exit 1: boom"
        table = self.base if label == "base" else self.cand
        modules = [
            {"path": m, **table.get(m, {"passed": True, "fingerprint": "sha256:pass"})}
            for m in chunk
            if m not in self.drop
        ]
        return {"success": self.success, "modules": modules}, ""


def _settings(tmp_path: Path, variables: tuple[str, ...] = (), **kw) -> object:
    import argparse

    tmp_path.mkdir(parents=True, exist_ok=True)
    roots = tmp_path / "trust-roots.json"
    roots.write_text("{}")
    ns = argparse.Namespace(
        encoder_python=None,
        selector_python=None,
        corpus_path=str(tmp_path),
        axiom_rules_engine_path=str(tmp_path),
        axiom_compose_path=str(tmp_path),
        trust_roots=str(roots),
        preload=None,
        allow_preload=False,
        complete=True,
        extra_variables=list(variables),
        compare="ledger",
        jobs=2,
        chunk=2,
        nice=0,
        out=str(tmp_path / "out"),
    )
    for k, v in kw.items():
        setattr(ns, k, v)
    return wnp.Settings(ns)


def _run(monkeypatch, tmp_path, repo, cand, fake, **kw):
    fake.base_tree = repo
    monkeypatch.setattr(wnp, "run_encoder", fake.run_encoder)
    monkeypatch.setattr(wnp, "run_fingerprint_chunk", fake.chunk)
    monkeypatch.setattr(
        wnp, "checkout_head", lambda _p: (PINS["axiom_compose_ref"], True)
    )
    monkeypatch.setattr(wnp, "compose_checkout", lambda _p: tmp_path)
    monkeypatch.setattr(
        wnp, "repo_head", lambda _p: (PINS["axiom_rules_engine_ref"], True)
    )
    return wnp.check_trees(repo, cand, _settings(tmp_path, **kw), tmp_path / "out")


WAIVED_OK = {
    "us/statutes/26/32.yaml": {"passed": False, "fingerprint": "sha256:ledger32"}
}


def test_known_bad_parent_drift_refuses(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c2")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(
        WAIVED_OK,
        {"us/statutes/26/32.yaml": {"passed": False, "fingerprint": "sha256:moved"}},
    )
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert r["result"] == "REFUSE"
    assert any(
        "us/statutes/26/32.yaml: refuse: waiver fingerprint drift" in f
        for f in r["failures"]
    )


def test_known_bad_new_module_that_fails_refuses(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    """Gap d: the new modules are fingerprinted and must pass."""

    cand = _worktree(repo, "c3")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(
        WAIVED_OK,
        {
            **WAIVED_OK,
            "us/statutes/26/32/e.yaml": {"passed": False, "fingerprint": "sha256:f"},
        },
    )
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert "us/statutes/26/32/e.yaml: refuse: new module does not pass" in r["failures"]
    assert "us/statutes/26/32/e.yaml" in fake.fingerprinted["candidate"]
    assert "us/statutes/26/32/e.yaml" not in fake.fingerprinted["base"]


def test_known_bad_composition_reader_refuses(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    """Gap a: a module that only the selector names ("reads changed path")."""

    cand = _worktree(repo, "c4")
    _write(cand, "us-az/policies/des/faa9/new/block-1.yaml")
    comp = "us/regulations/7-cfr/273/9.yaml"
    fake = FakeEncoder(
        {},
        {comp: {"passed": False, "fingerprint": "sha256:broken"}},
        selector={
            comp: [
                "validation reads changed path: us-az/policies/des/faa9/new/block-1.yaml"
            ]
        },
    )
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert (
        f"{comp}: refuse: passing module fails with the new module(s)" in r["failures"]
    )


def test_zero_readers_refuses(monkeypatch, tmp_path: Path, repo: Path) -> None:
    """Gap a: a run that would fingerprint no existing module refuses."""

    cand = _worktree(repo, "c5")
    _write(cand, "us-az/policies/zz/new/block-1.yaml")
    r = _run(monkeypatch, tmp_path, repo, cand, FakeEncoder({}, {}))
    assert "no existing module to fingerprint: the reader set is empty" in r["failures"]


def test_known_bad_importer_of_new_directory_refuses(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    """Gap b: a module in another section imports the directory that the change creates."""

    cand = _worktree(repo, "c6")
    _write(cand, "us/regulations/7-cfr/273/5/b/4.yaml")
    importer = "us/regulations/7-cfr/273/9.yaml"
    fake = FakeEncoder(
        {}, {importer: {"passed": False, "fingerprint": "sha256:now-resolves"}}
    )
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert (
        f"{importer}: refuse: passing module fails with the new module(s)"
        in r["failures"]
    )


def test_known_bad_policies_sibling_refuses(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    """Gap c: a sibling in a policies directory (rule name collision)."""

    cand = _worktree(repo, "c7")
    _write(cand, "us-az/policies/des/faa3/residency/block-3.yaml")
    sib = "us-az/policies/des/faa3/residency/block-1.yaml"
    r = _run(
        monkeypatch,
        tmp_path,
        repo,
        cand,
        FakeEncoder({}, {sib: {"passed": False, "fingerprint": "sha256:collision"}}),
    )
    assert (
        f"{sib}: refuse: passing module fails with the new module(s)" in r["failures"]
    )


def test_wrong_encoder_refuses(monkeypatch, tmp_path: Path, repo: Path) -> None:
    cand = _worktree(repo, "c8")
    _write(cand, "us/statutes/26/32/e.yaml")
    r = _run(
        monkeypatch,
        tmp_path,
        repo,
        cand,
        FakeEncoder(WAIVED_OK, WAIVED_OK, head="d" * 40),
    )
    assert any(f.startswith("encoder is 0.0.1 at ddd") for f in r["failures"])


def test_clean_candidate_passes(monkeypatch, tmp_path: Path, repo: Path) -> None:
    cand = _worktree(repo, "c9")
    _write(cand, "us/statutes/26/32/e.yaml")
    r = _run(monkeypatch, tmp_path, repo, cand, FakeEncoder(WAIVED_OK, WAIVED_OK))
    assert r["result"] == "PASS", r["failures"]
    assert r["class_counts"]["ancestor"] == 1


# --- train mode ------------------------------------------------------------------


def _group(repo: Path, name: str, files: dict[str, str]) -> dict:
    base = _git(repo, "rev-parse", "HEAD").strip()
    tree = repo.parent.parent / f"g-{name}"
    _git(repo, "worktree", "add", "-q", "--detach", str(tree), base)
    for rel, text in files.items():
        _write(tree, rel, text)
    _git(tree, "add", "-A")
    _git(
        tree,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@invalid",
        "commit",
        "-q",
        "-m",
        name,
    )
    head = _git(tree, "rev-parse", "HEAD").strip()
    _git(repo, "worktree", "remove", "--force", str(tree))
    return {"short": name, "base": base, "head": head}


def test_load_groups_refuses_an_unknown_group(tmp_path: Path) -> None:
    staged = tmp_path / "staged.json"
    staged.write_text(json.dumps([{"short": "a", "base": "1" * 40, "head": "2" * 40}]))
    with pytest.raises(wnp.Refusal, match=r"unknown --group name\(s\): \['b'\]"):
        wnp.load_groups(staged, ["a", "b"])


def test_train_combines_groups_on_one_tree(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    """Gap d: group A adds 32/e/1, group B adds 32/e; only the combined tree shows the effect."""

    ga = _group(repo, "a", {"us/statutes/26/32/e/1.yaml": MODULE})
    gb = _group(repo, "b", {"us/statutes/26/32/e.yaml": MODULE})
    staged = tmp_path / "staged.json"
    staged.write_text(json.dumps([ga, gb]))
    seen: list[tuple[str, list[str]]] = []

    def fake_check(base, cand, s, out):
        added, refusals = wnp.change_set(base, cand)
        seen.append((out.name, added))
        bad = (
            "us/statutes/26/32/e.yaml" in added
            and "us/statutes/26/32/e/1.yaml" in added
        )
        return {
            "result": "REFUSE" if bad or refusals else "PASS",
            "failures": refusals or (["e"] if bad else []),
        }

    monkeypatch.setattr(wnp, "check_trees", fake_check)
    import argparse

    a = argparse.Namespace(
        repo=str(repo),
        staged=str(staged),
        group=[],
        each_group=True,
        prefixes=True,
        leave_one_out=False,
        train_base="group-base",
    )
    rc = wnp.run_train(a, _settings(tmp_path))
    assert rc == 1
    names = dict(seen)
    assert names["combined"] == [
        "us/statutes/26/32/e.yaml",
        "us/statutes/26/32/e/1.yaml",
    ]
    assert names["group-a"] == ["us/statutes/26/32/e/1.yaml"]
    assert "prefix-01" not in names  # the same group set as group-a: checked once
    # Every worktree is removed again.
    assert len(_git(repo, "worktree", "list").splitlines()) == 1


def test_train_refuses_two_groups_adding_one_path_differently(
    tmp_path: Path, repo: Path
) -> None:
    ga = _group(repo, "a", {"us/statutes/26/32/e.yaml": MODULE})
    gb = _group(repo, "b", {"us/statutes/26/32/e.yaml": MODULE + "# other\n"})
    with pytest.raises(wnp.Refusal, match="with different bytes"):
        wnp.build_combined(repo, [ga, gb], tmp_path / "x" / "rulespec-us", ga["base"])


def test_import_targets_read_every_target_string() -> None:
    text = (
        "imports:\n  - us:statutes/26/24/h#ctc\n"
        "proof: {import: 'us-az:policies/des/faa3/x/block-1#y'}\n"
        "note: us:regulations/7-cfr/273/5/b.\n"
    )
    assert wnp.import_targets(text) == {
        "us/statutes/26/24/h.yaml",
        "us-az/policies/des/faa3/x/block-1.yaml",
        "us/regulations/7-cfr/273/5/b.yaml",
    }


def test_closure_class_follows_importers_transitively(tmp_path: Path) -> None:
    """Gap b: a reader two imports away from the module that names the new path."""

    _write(tmp_path, "us/statutes/1/a.yaml", "imports:\n  - us:statutes/1/new#x\n")
    _write(tmp_path, "us/statutes/1/b.yaml", "imports:\n  - us:statutes/1/a#y\n")
    _write(tmp_path, "us/statutes/1/c.yaml", "rules: []\n")
    _write(tmp_path, "us/statutes/1/c.test.yaml", "inputs:\n  us:statutes/1/b#z: 1\n")
    _write(tmp_path, "us/statutes/1/d.yaml", "rules: []\n")
    modules = wnp.all_module_paths(tmp_path)
    got = wnp.closure_neighbours(tmp_path, modules, ["us/statutes/1/a.yaml"], [])
    assert set(got) == {"us/statutes/1/b.yaml", "us/statutes/1/c.yaml"}


def test_composition_class_takes_every_composition(tmp_path: Path) -> None:
    _write(tmp_path, "us-az/policies/a/comp.yaml", "module:\n  kind: composition\n")
    _write(
        tmp_path,
        "us-az/policies/a/user.yaml",
        "imports:\n  - us:policies/snap/state-plan-composition\n",
    )
    _write(tmp_path, "us-az/policies/a/bad.yaml", "composition: [unclosed\n")
    got = wnp.composition_neighbours(tmp_path, wnp.all_module_paths(tmp_path))
    assert set(got) == {"us-az/policies/a/comp.yaml", "us-az/policies/a/bad.yaml"}


def test_fingerprint_output_checks_refuse(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c10")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(WAIVED_OK, WAIVED_OK)
    fake.drop = {"us/statutes/26/32.yaml"}
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert any("modules returned" in f for f in r["failures"])
    fake2 = FakeEncoder(WAIVED_OK, WAIVED_OK)
    fake2.success = False
    r2 = _run(monkeypatch, tmp_path / "o2", repo, cand, fake2)
    assert any("success=False" in f for f in r2["failures"])


def test_cache_resumes_and_keys_on_added_bytes(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c11")
    _write(cand, "us/statutes/26/32/e.yaml")
    first = FakeEncoder(WAIVED_OK, WAIVED_OK)
    assert _run(monkeypatch, tmp_path, repo, cand, first)["result"] == "PASS"
    second = FakeEncoder(WAIVED_OK, WAIVED_OK)
    assert _run(monkeypatch, tmp_path, repo, cand, second)["result"] == "PASS"
    assert second.fingerprinted == {}
    _write(cand, "us/statutes/26/32/e.yaml", MODULE + "# changed\n")
    third = FakeEncoder(WAIVED_OK, WAIVED_OK)
    _run(monkeypatch, tmp_path, repo, cand, third)
    assert "us/statutes/26/32/e.yaml" in third.fingerprinted["candidate"]
    assert "base" not in third.fingerprinted  # the base records stay valid


def test_first_refusal_stops_the_run(monkeypatch, tmp_path: Path, repo: Path) -> None:
    cand = _worktree(repo, "c12")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(
        WAIVED_OK, {"us/statutes/26/32/e.yaml": {"passed": False, "fingerprint": "x"}}
    )
    fake.delay = 0.3
    r = _run(monkeypatch, tmp_path, repo, cand, fake, complete=False, jobs=1, chunk=1)
    assert "us/statutes/26/32/e.yaml: refuse: new module does not pass" in r["failures"]
    assert r["not_fingerprinted"] > 0


def test_compare_base_and_base_differs_from_ledger(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c13")
    _write(cand, "us/statutes/26/32/e.yaml")
    other = {
        "us/statutes/26/32.yaml": {
            "passed": False,
            "fingerprint": "sha256:hosted-corpus",
        }
    }
    r = _run(monkeypatch, tmp_path, repo, cand, FakeEncoder(other, WAIVED_OK))
    assert any("base already differs from the ledger" in f for f in r["failures"])
    r2 = _run(
        monkeypatch,
        tmp_path / "o2",
        repo,
        cand,
        FakeEncoder(other, other),
        compare="base",
    )
    assert r2["result"] == "PASS", r2["failures"]


def test_unwaived_failing_module_must_keep_its_fingerprint() -> None:
    base = {"fingerprint": "a", "passed": False}
    assert (
        wnp.verdict("m", new=False, base=base, cand=base, ledger=None, compare="ledger")
        == "ok"
    )
    moved = {"fingerprint": "b", "passed": False}
    assert wnp.verdict(
        "m", new=False, base=base, cand=moved, ledger=None, compare="ledger"
    ).startswith("refuse: failure of a module without an active waiver changed")
    assert (
        wnp.verdict(
            "m",
            new=False,
            base=base,
            cand={"fingerprint": "b"},
            ledger=None,
            compare="ledger",
        )
        == "refuse: no pass/fail result"
    )


def test_old_selector_and_fallback_refuse(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c14")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(WAIVED_OK, WAIVED_OK)
    real = fake.run_encoder

    def old_selector(s, *args, python=None):
        out = real(s, *args, python=python)
        if args[0] == "_select":
            out = {
                **out,
                "encoder": {**fake.enc, "version": "0.0.0"},
                "fallback_reason": "x",
            }
        return out

    fake.run_encoder = old_selector
    r = _run(monkeypatch, tmp_path, repo, cand, fake)
    assert any(f.startswith("selector encoder is 0.0.0") for f in r["failures"])
    assert "waiver scope selector fell back to a full audit: x" in r["failures"]


def test_compose_mismatch_and_empty_directory_refuse(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c15")
    _write(cand, "us/regulations/7-cfr/273/5/b/4.yaml")
    (cand / "us/regulations/7-cfr/273/6/a").mkdir(parents=True)
    fake = FakeEncoder({}, {})
    fake.base_tree = repo
    monkeypatch.setattr(wnp, "run_encoder", fake.run_encoder)
    monkeypatch.setattr(wnp, "run_fingerprint_chunk", fake.chunk)
    monkeypatch.setattr(wnp, "checkout_head", lambda _p: ("d" * 40, True))
    monkeypatch.setattr(wnp, "compose_checkout", lambda _p: tmp_path)
    monkeypatch.setattr(
        wnp, "repo_head", lambda _p: (PINS["axiom_rules_engine_ref"], True)
    )
    r = wnp.check_trees(repo, cand, _settings(tmp_path), tmp_path / "out")
    assert any(f.startswith("composer checkout is ddd") for f in r["failures"])
    assert any(
        "empty directory under a RuleSpec root" in f and "273/6/a" in f
        for f in r["failures"]
    )


def test_modified_tracked_file_refuses(repo: Path) -> None:
    cand = _worktree(repo, "c16")
    _write(cand, "us/statutes/26/24.yaml", "changed: true\n")
    _git(
        cand,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@invalid",
        "commit",
        "-qam",
        "edit",
    )
    _added, refusals = wnp.change_set(repo, cand)
    assert refusals == ["changed path is not an added file: M us/statutes/26/24.yaml"]


def test_preload_needs_allow_preload(tmp_path: Path) -> None:
    pre = tmp_path / "pre.py"
    pre.write_text("")
    with pytest.raises(wnp.Refusal, match="--allow-preload"):
        _settings(tmp_path, preload=str(pre))
    s = _settings(tmp_path, preload=str(pre), allow_preload=True)
    assert s.provenance()["preload_sha256"]


def test_train_base_must_contain_group_bases(tmp_path: Path, repo: Path) -> None:
    ga = _group(repo, "a", {"us/statutes/26/32/e.yaml": MODULE})
    later = {**ga, "base": ga["head"]}
    with pytest.raises(wnp.Refusal, match="is not an ancestor"):
        wnp.resolve_train_base(repo, [later], ga["base"])
    assert wnp.resolve_train_base(repo, [ga], "group-base") == ga["base"]
    assert (
        wnp.resolve_train_base(repo, [ga], "HEAD")
        == _git(repo, "rev-parse", "HEAD").strip()
    )


def test_train_refuses_a_symlink_in_a_group(tmp_path: Path, repo: Path) -> None:
    base = _git(repo, "rev-parse", "HEAD").strip()
    tree = repo.parent.parent / "g-link"
    _git(repo, "worktree", "add", "-q", "--detach", str(tree), base)
    (tree / "us/statutes/26/32").mkdir(parents=True)
    (tree / "us/statutes/26/32/e.yaml").symlink_to("../24.yaml")
    _git(tree, "add", "-A")
    _git(
        tree,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@invalid",
        "commit",
        "-q",
        "-m",
        "link",
    )
    head = _git(tree, "rev-parse", "HEAD").strip()
    _git(repo, "worktree", "remove", "--force", str(tree))
    g = {"short": "link", "base": base, "head": head}
    with pytest.raises(wnp.Refusal, match="is not a regular file"):
        wnp.build_combined(repo, [g], tmp_path / "x" / "rulespec-us", base)


def test_leave_one_out_plans() -> None:
    groups = [{"short": n} for n in "abc"]
    names = [n for n, _ in wnp.train_plans(groups, False, False, True)]
    assert names == ["combined", "without-a", "without-b", "without-c"]


def test_guard_hash_covers_the_outer_function_and_decorators() -> None:
    plain = "def outer(p):\n    def inner():\n        return p.exists()\n    return inner()\n"
    changed_outer = plain.replace("return inner()", "return inner() or p")
    decorated = "import functools\n@functools.lru_cache(maxsize=64)\n" + plain
    sites = [
        wnp.guard_sites(src, wnp.EXISTENCE_CALLS)
        for src in (plain, changed_outer, decorated)
    ]
    assert all(set(x) == {"outer.inner"} for x in sites)
    assert len({x["outer.inner"] for x in sites}) == 3


def test_imported_walk_is_a_scan() -> None:
    assert set(
        wnp.scan_sites("from os import walk\ndef f(p):\n    return list(walk(p))\n")
    ) == {"f"}


def test_leave_one_out_with_two_groups_and_bad_group_names(tmp_path: Path) -> None:
    names = [
        n
        for n, _ in wnp.train_plans(
            [{"short": "a"}, {"short": "b"}], False, False, True
        )
    ]
    assert names == ["combined", "without-a", "without-b"]
    staged = tmp_path / "staged.json"
    staged.write_text(
        json.dumps([{"short": "../x", "base": "a" * 40, "head": "b" * 40}])
    )
    with pytest.raises(wnp.Refusal, match="short names must match"):
        wnp.load_groups(staged, [])


def test_env_may_not_override_the_fixed_keys(tmp_path: Path) -> None:
    with pytest.raises(wnp.Refusal, match="may not override"):
        _settings(tmp_path, variables=("AXIOM_CORPUS_NO_FETCH=0",))
    s = _settings(tmp_path, variables=("SECRET=token-value-42",))
    assert "token-value-42" not in json.dumps(s.provenance())


def test_cache_key_changes_with_the_runner_code(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    s = _settings(tmp_path)
    monkeypatch.setattr(wnp, "repo_head", lambda _p: ("e" * 40, True))
    before = wnp.tree_identity("a" * 40, repo, [], PINS, s)

    def run_fingerprint_child(argv):  # a different runner
        return 1

    monkeypatch.setattr(wnp, "run_fingerprint_child", run_fingerprint_child)
    assert wnp.tree_identity("a" * 40, repo, [], PINS, s) != before
    monkeypatch.setattr(wnp, "repo_head", lambda _p: ("f" * 40, True))
    assert wnp.tree_identity("a" * 40, repo, [], PINS, s) != before


def test_a_failed_chunk_refuses(monkeypatch, tmp_path: Path, repo: Path) -> None:
    cand = _worktree(repo, "c17")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(WAIVED_OK, WAIVED_OK)
    fake.fail_chunks = True
    r = _run(monkeypatch, tmp_path, repo, cand, fake, complete=False)
    assert r["result"] == "REFUSE"
    assert any(f.startswith("fingerprint run failed") for f in r["failures"])


def test_engine_checkout_must_match_the_pin(
    monkeypatch, tmp_path: Path, repo: Path
) -> None:
    cand = _worktree(repo, "c18")
    _write(cand, "us/statutes/26/32/e.yaml")
    fake = FakeEncoder(WAIVED_OK, WAIVED_OK)
    fake.base_tree = repo
    monkeypatch.setattr(wnp, "run_encoder", fake.run_encoder)
    monkeypatch.setattr(wnp, "run_fingerprint_chunk", fake.chunk)
    monkeypatch.setattr(
        wnp, "checkout_head", lambda _p: (PINS["axiom_compose_ref"], True)
    )
    monkeypatch.setattr(wnp, "compose_checkout", lambda _p: tmp_path)
    monkeypatch.setattr(wnp, "repo_head", lambda _p: ("0" * 40, True))
    r = wnp.check_trees(repo, cand, _settings(tmp_path), tmp_path / "out")
    assert any(f.startswith("rules engine checkout is 000") for f in r["failures"])
