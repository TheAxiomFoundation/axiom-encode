"""Compare admission's view of synthetic commits with Git's own diff."""

import base64
import hashlib
import io
import random
import subprocess
from functools import cache

import pytest

from axiom_encode import reviewed_pr_admission as admission
from tests import test_multi_unit_promotion_admission as fixture


def _git(repo, *args, data=b""):
    return subprocess.run(
        ["git", *args], cwd=repo, input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def _commit(repo, files):
    """Make real objects without checking out any of the synthetic entries."""
    if not (repo / ".git").exists():
        _git(repo, "init", "-q")
    root = {}
    for path, value in files.items():
        *dirs, name = path.split("/")
        folder = root
        for part in dirs:
            folder = folder.setdefault(part, {})
        folder[name] = value

    @cache
    def blob(content):
        return _git(repo, "hash-object", "-w", "--stdin", data=content).decode().strip()

    def write(folder):
        entries = []
        for name, item in folder.items():
            if isinstance(item, dict):
                mode, kind, sha = "040000", "tree", write(item)
            elif isinstance(item, tuple):
                mode, kind, sha = item
            else:
                mode, kind, sha = "100644", "blob", blob(item)
            entries.append(f"{mode} {kind} {sha}\t{name}\0".encode())
        return _git(repo, "mktree", "-z", data=b"".join(entries)).decode().strip()

    who = "Codex <noreply@openai.com> 1700000000 +0000"
    raw = f"tree {write(root)}\nauthor {who}\ncommitter {who}\n\nSynthetic\n"
    return (
        _git(repo, "hash-object", "-t", "commit", "-w", "--stdin", data=raw.encode())
        .decode()
        .strip()
    )


def _tree(repo, commit):
    return _git(repo, "rev-parse", f"{commit}^{{tree}}").decode().strip()


class Trees:
    def __init__(self, repo, limit=None):
        self.repo = repo
        self.limit = limit
        self.reads = []
        self.inner_cuts = 0

    def __call__(self, path):
        self.reads.append(path)
        ref, _, query = path.split("/git/trees/")[1].partition("?")
        assert query in ("", "recursive=1")
        flags = ("-r", "-t") if query else ()
        sha = _tree(self.repo, ref)
        raw = _git(self.repo, "ls-tree", "-z", *flags, ref)
        rows = raw.split(b"\0")[:-1]
        cut = self.limit is not None and len(rows) > self.limit
        if cut and query and ref == sha:
            self.inner_cuts += 1
        entries = []
        for row in rows[: self.limit]:
            info, name = row.decode().split("\t", 1)
            mode, kind, oid = info.split()
            entries.append(dict(path=name, type=kind, mode=mode, sha=oid))
        return dict(sha=sha, tree=entries, truncated=cut)


def _delta(base, head):
    def leaves(tree):
        return {
            path: (item["mode"], item["sha"])
            for path, item in admission._leaf_entries(tree).items()
        }

    before, after = leaves(base), leaves(head)
    result = {}
    missing = "000000", "0" * 40
    for path in before.keys() | after.keys():
        old, new = before.get(path, missing), after.get(path, missing)
        if old == new:
            continue
        if old == missing:
            status = "A"
        elif new == missing:
            status = "D"
        elif old[0][:3] != new[0][:3]:
            status = "T"
        else:
            status = "M"
        result[path] = (status, *old, *new)
    return result


def compare_commits(repo, base, head, limit):
    """Check one pair against Git and return the number of cut inner answers."""
    full = Trees(repo)
    left, right = [full(f"/git/trees/{rev}?recursive=1") for rev in (base, head)]
    fetch = Trees(repo, limit)
    a, b, count = admission.read_changed_folders(
        fetch, "", left["sha"], right["sha"], max_reads=26
    )
    assert count == len(fetch.reads)
    raw = _git(repo, "diff-tree", "-r", "--no-renames", "--no-abbrev", "-z", base, head)
    fields = iter(raw.decode().split("\0")[:-1])
    expected = {}
    for info, name in zip(fields, fields, strict=True):
        old, new, old_sha, new_sha, status = info.removeprefix(":").split()
        expected[name] = (status, old, old_sha, new, new_sha)
    assert _delta(left, right) == _delta(a, b) == expected
    return fetch.inner_cuts


def test_generated_pairs(tmp_path):
    rng = random.Random(2906)
    base = _commit(tmp_path, {"stable/file": b"fixed"})
    cut_pairs = 0
    for index in range(300):
        files = {"stable/file": b"fixed", "top/a/n/id": str(index).encode()}
        for folder in ("a", "b", "c"):
            for i in range(3):
                if i == 0 or rng.randrange(4):
                    files[f"top/{folder}/n/{i}"] = rng.choice([b"x", b"y"])
        head = _commit(tmp_path, files)
        limit = (4, 6, 100)[index % 3]
        cut_pairs += compare_commits(tmp_path, base, head, limit) > 0
        base = head
    assert cut_pairs == 200


def test_git_names_modes_and_types(tmp_path):
    base = _commit(
        tmp_path,
        {
            "a": b"file",
            "b/c": b"child",
            "removed/file": b"gone",
            "mode": b"same",
            "edit": b"x",
            "removed.txt": b"gone",
        },
    )
    oid = _git(tmp_path, "rev-parse", f"{base}:mode").decode().strip()
    head = _commit(
        tmp_path,
        {
            "a/file": b"file",
            "a.yaml": b"",
            "a-b": b"",
            "b": b"leaf",
            "new/has space": b"",
            "new/line\n": b"",
            "new/café": b"",
            "mode": ("100755", "blob", oid),
            "edit": b"y",
            "link": ("120000", "blob", oid),
            "module": ("160000", "commit", base),
            "empty": {},
        },
    )
    compare_commits(tmp_path, base, head, 20)
    compare_commits(tmp_path, head, base, 20)


def test_cut_answers_discarded_and_equal_folders_retained(tmp_path):
    files = {"equal/file": b"", "change/deep/x": b"x", "change/deep/y": b""}
    base = _tree(tmp_path, _commit(tmp_path, files))
    head = _tree(tmp_path, _commit(tmp_path, {**files, "change/deep/x": b"y"}))
    fetch = Trees(tmp_path, limit=2)

    def poison(path):
        answer = fetch(path)
        if answer["truncated"]:
            answer["tree"] = [None]
        return answer

    a, b, count = admission.read_changed_folders(poison, "", base, head, max_reads=8)
    assert count == len(fetch.reads) == 8
    for side in (a, b):
        assert {item["path"] for item in side["tree"]} == {
            "equal",
            "change",
            "change/deep",
            "change/deep/x",
            "change/deep/y",
        }
        assert side["truncated"] is False


def test_empty_tree_and_read_limit(tmp_path):
    empty = _tree(tmp_path, _commit(tmp_path, {}))
    for count in (25, 26):
        head = _tree(
            tmp_path,
            _commit(tmp_path, {f"d{i}/file": str(i).encode() for i in range(count)}),
        )
        fetch = Trees(tmp_path)
        if count == 25:
            _, _, used = admission.read_changed_folders(
                fetch, "", empty, head, max_reads=26
            )
            assert used == 26
        else:
            with pytest.raises(admission.AdmissionError, match="read limit"):
                admission.read_changed_folders(fetch, "", empty, head, max_reads=26)
        assert len(fetch.reads) == 26
        assert all(empty not in path for path in fetch.reads)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("omit", "rebuild"),
        ("extra", "rebuild"),
        ("changed", "rebuild"),
        ("other", "sha"),
        ("missing flag", "truncated"),
        ("zero", "truncated"),
        ("one", "truncated"),
        ("cut root", "one-level Git tree truncated"),
        ("duplicate", "duplicate"),
        ("bad mode", "invalid"),
        ("bad type", "invalid"),
        ("bad path", "invalid"),
        ("sha not text", "invalid Git tree entry"),
        ("unlisted", "parent"),
        ("surrogate", "UTF-8"),
        ("root omission", "rebuild"),
    ],
)
def test_dishonest_answer(tmp_path, damage, message):
    base = _tree(tmp_path, _commit(tmp_path, {"a/deep/file": b"x", "stable": b"same"}))
    head = _tree(tmp_path, _commit(tmp_path, {"a/deep/file": b"y", "stable": b"same"}))
    fetch = Trees(tmp_path)

    def dishonest(path):
        answer = fetch(path)
        entries = answer["tree"]
        if "?" not in path:
            if damage == "cut root":
                answer["truncated"] = True
            if damage == "root omission":
                entries.pop()
            return answer
        leaf = entries[-1]
        match damage:
            case "omit":
                entries.pop()
            case "extra":
                entries.append(dict(leaf, path="deep/extra"))
            case "changed":
                leaf["sha"] = "f" * 40
            case "other":
                return fetch(f"/git/trees/{base}?recursive=1")
            case "missing flag":
                del answer["truncated"]
            case "zero":
                answer["truncated"] = 0
            case "one":
                answer["truncated"] = 1
            case "duplicate":
                entries.append(leaf)
            case "bad type":
                leaf["type"] = []
            case "bad mode":
                leaf["mode"] = "100666"
            case "bad path":
                leaf["path"] = "deep/.."
            case "sha not text":
                leaf["sha"] = int("1" * 40)
            case "unlisted":
                entries.pop(0)
            case "surrogate":
                leaf["path"] = "deep/\ud800"
        return answer

    with pytest.raises(admission.AdmissionError, match=message):
        admission.read_changed_folders(dishonest, "", base, head, max_reads=26)


def test_two_entries_folded_into_one_name(tmp_path):
    """The rebuilt id alone does not see an entry hidden behind a NUL."""
    # An id of ASCII bytes fits in a name. Git takes any id for a submodule.
    module = ("160000", "commit", "61" * 20)
    base, head = [
        _tree(tmp_path, _commit(tmp_path, {"a": module, "b": content}))
        for content in (b"x", b"y")
    ]
    fetch = Trees(tmp_path)

    def folded(path):
        answer = fetch(path)
        first, second = answer["tree"]
        name = "a\0" + "a" * 20 + "100644 b"
        answer["tree"] = [dict(first, path=name, sha=second["sha"])]
        assert admission._rebuilt_tree_id(answer["tree"]) == answer["sha"]
        return answer

    with pytest.raises(admission.AdmissionError, match="invalid Git tree entry"):
        admission.read_changed_folders(folded, "", base, head, max_reads=26)
    assert len(fetch.reads) == 1


def test_large_tree(tmp_path):
    files = {f"big/{i // 100}/{i}": b"x" for i in range(20_000)}
    base = _tree(tmp_path, _commit(tmp_path, files))
    files["big/0/1"] = b"y"
    head = _tree(tmp_path, _commit(tmp_path, files))
    fetch = Trees(tmp_path)
    left, right, count = admission.read_changed_folders(
        fetch, "", base, head, max_reads=26
    )
    assert count == len(fetch.reads) == 4
    assert set(_delta(left, right)) == {"big/0/1"}


class Candidate:
    """Synthetic laws and real Git objects behind the usual PR fixture."""

    def __init__(self, repo, k=1, *, hidden=False, existing=False, deep=False):
        units = [(f"us/fictitious/{i}", f"fake{i}/rule.yaml") for i in range(k)]
        if deep:
            units = [("us/fictitious/deep", "fake0/" + "d/" * 10 + "rule.yaml")]
        self.selector = fixture.single(units[0]) if k == 1 else fixture.batch(units)
        self.api = fixture.make_api(units)
        initial = {f"fake{i}/unchanged": b"x" for i in range(k)}
        if deep:
            initial = {"fake0/stable/a": b"x", "fake0/stable/b": b"y"}
        workflow = ".github/workflows/hidden.yml"
        initial[workflow] = b"old"
        if existing:
            initial[units[0][1]] = b"old"
        changes = {}
        for path in fixture.unit_files(units):
            item = self.api[f"{fixture.ROOT}/contents/{path}?ref={fixture.HEAD}"]
            changes[path] = base64.b64decode(item["content"])
            item["sha"] = hashlib.sha1(
                b"blob %d\0" % len(changes[path]) + changes[path]
            ).hexdigest()
        if hidden:
            changes[workflow] = b"hidden"
        self.refs = {
            fixture.BASE: _commit(repo, initial),
            fixture.HEAD: _commit(repo, initial | changes),
        }
        comparison = self.api[fixture.COMPARE]
        comparison["merge_base_commit"]["commit"] = {
            "tree": {"sha": _tree(repo, self.refs[fixture.BASE])}
        }
        comparison["commits"] = [
            {"sha": "d" * 40},
            {
                "sha": fixture.HEAD,
                "commit": {"tree": {"sha": _tree(repo, self.refs[fixture.HEAD])}},
            },
        ]
        self.trees = Trees(repo)
        self.log = []
        self.cut = None

    def __call__(self, path):
        self.log.append(path)
        if "/git/trees/" not in path:
            return self.api[path]
        if path == self.cut:
            return {"truncated": True, "tree": [None]}
        for ref, commit in self.refs.items():
            path = path.replace(ref, commit)
        return self.trees(path)

    def verify(self, cut=None, **kwargs):
        self.cut = cut
        self.log.clear()
        return admission.verify_reviewed_pr(self.selector, fetch=self, **kwargs)


@pytest.mark.parametrize("k", [1, 6])
def test_admission(tmp_path, k):
    candidate = Candidate(tmp_path, k)
    whole = candidate.verify()
    assert len(candidate.log) == 11 + 2 * k
    assert candidate.log == [
        fixture.RUN,
        fixture.PR,
        fixture.ROOT + "/git/ref/heads/main",
        fixture.COMPARE,
        fixture.ROOT + "/git/ref/heads/codex%2Fbatch",
        fixture.FILES,
        fixture.BASE_TREE,
        fixture.REVIEWS,
        fixture.HEAD_TREE,
        *sorted(p for p in candidate.api if "/contents/" in p),
        fixture.PR,
        fixture.REVIEWS,
    ]
    for cut, cost in [(fixture.BASE_TREE, 5), (fixture.HEAD_TREE, 6)]:
        assert candidate.verify(cut) == whole
        assert (fixture.HEAD_TREE in candidate.log) == (cut == fixture.HEAD_TREE)
        assert sum("/git/trees/" in p for p in candidate.log) == cost + 2 * (k - 1)
    assert 24 + 2 * admission.MAX_PROMOTION_UNITS - 2 + admission._MAX_TREE_READS == 60


@pytest.mark.parametrize("cut", [fixture.BASE_TREE, fixture.HEAD_TREE])
def test_scope(tmp_path, cut):
    with pytest.raises(admission.AdmissionError, match="immutable tree delta"):
        Candidate(tmp_path, hidden=True).verify(cut)
    with pytest.raises(admission.AdmissionError, match="already exist"):
        Candidate(tmp_path, existing=True).verify(cut)


@pytest.mark.parametrize("side", ["base", "head"])
@pytest.mark.parametrize("bad", [None, "a" * 39, "g" * 40])
def test_missing_id(tmp_path, side, bad):
    candidate = Candidate(tmp_path)
    comparison = candidate.api[fixture.COMPARE]
    item = (
        comparison["merge_base_commit"] if side == "base" else comparison["commits"][-1]
    )
    item["commit"]["tree"]["sha"] = bad
    with pytest.raises(admission.AdmissionError, match="comparison tree"):
        candidate.verify(fixture.BASE_TREE)


@pytest.mark.parametrize("cut", [fixture.BASE_TREE, fixture.HEAD_TREE])
@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("no commits", "missing comparison commits"),
        ("head absent", "missing or ambiguous comparison head"),
        ("head twice", "missing or ambiguous comparison head"),
    ],
)
def test_comparison_commits(tmp_path, cut, damage, message):
    candidate = Candidate(tmp_path)
    comparison = candidate.api[fixture.COMPARE]
    match damage:
        case "no commits":
            del comparison["commits"]
        case "head absent":
            comparison["commits"].pop()
        case "head twice":
            comparison["commits"].append(dict(comparison["commits"][-1]))
    with pytest.raises(admission.AdmissionError, match=message):
        candidate.verify(cut)
    # Refused at the cut listing, before the walk reads a folder.
    assert candidate.log[-1] == cut


@pytest.mark.parametrize(
    ("reserve", "left", "waits"), [(25, 28, 0), (25, 27, 1), (0, 0, 0)]
)
def test_reserve(tmp_path, monkeypatch, reserve, left, waits):
    candidate = Candidate(tmp_path)
    candidate.cut = fixture.BASE_TREE
    sleeps = []
    monkeypatch.setattr(admission._reset_waits, "started", 0)
    monkeypatch.setattr(admission.time, "sleep", sleeps.append)
    observed = []
    original = admission._reserve_wait_seconds

    def record(value):
        observed.append(value)
        return original(value)

    monkeypatch.setattr(admission, "_reserve_wait_seconds", record)

    def fetch(path):
        admission._read_budget.last = (left, int(admission.time.time()) + 300, None)
        if path == fixture.RUN and sleeps:
            candidate.cut = None
        return candidate(path)

    admission.verify_reviewed_pr(
        candidate.selector, fetch=fetch, may_wait_for_reset=True, reserve_reads=reserve
    )
    assert len(sleeps) == waits
    assert observed == ([28, 25] if waits else [28 if reserve else 0])


@pytest.mark.parametrize("flag", [None, 0, 1, "false"])
def test_whole_flag(flag):
    with pytest.raises(admission.AdmissionError, match="cannot be inspected"):
        admission._whole_tree(
            lambda _: {"tree": [], "truncated": flag}, "", "id", "base"
        )


@pytest.mark.parametrize("size", [5_999_999, 6_000_000])
def test_size(size, capsys):
    def fetch(_):
        class Opener:
            def open(self, request, timeout):
                response = io.BytesIO(b" " * size)
                response.status = 200
                return response

        admission._read_bounded(Opener(), None)
        return {"sha": "a" * 40, "tree": [{"path": "secret"}], "truncated": False}

    admission._whole_tree(fetch, "", "id", "candidate")
    line = capsys.readouterr().err
    assert line.startswith("warning:") == (size >= 6_000_000)
    assert str(size) in line and "1 entries" in line and "secret" not in line
    assert "100000" in line and "7000000" in line


def test_admission_counts_discarded_reads(tmp_path):
    candidate = Candidate(tmp_path, deep=True)
    whole = candidate.verify()
    # Two roots, two reads for the base folder, ten cut and re-read
    # folders on head and one complete final listing cost 25 reads.
    candidate.trees.limit = 2
    assert candidate.verify(fixture.BASE_TREE) == whole
    assert sum("/git/trees/" in p for p in candidate.log) == 26

    # Keep the first full listing intact to spend one more read.
    def fetch(path):
        if path == fixture.BASE_TREE:
            candidate.log.append(path)
            return Trees(tmp_path)(
                path.replace(fixture.BASE, candidate.refs[fixture.BASE])
            )
        return candidate(path)

    candidate.log.clear()
    candidate.cut = fixture.HEAD_TREE
    with pytest.raises(admission.AdmissionError, match="read limit"):
        admission.verify_reviewed_pr(candidate.selector, fetch=fetch)
    assert sum("/git/trees/" in p for p in candidate.log) == 26


def test_entry_warning_with_unknown_size(capsys):
    def fetch(_):
        return {"tree": [None] * 90_000, "truncated": True}

    assert admission._whole_tree(fetch, "", "id", "base") is None
    line = capsys.readouterr().err
    assert line.startswith("warning: GitHub base tree: 90000 entries (limits:")


def test_incomplete_delta_refused():
    with pytest.raises(admission.AdmissionError, match="cannot be inspected"):
        admission._leaf_entries({"tree": [], "truncated": True})


def test_whole_listing_without_byte_count(capsys):
    def fetch(_):
        return {"sha": "a" * 40, "tree": [], "truncated": False}

    admission._whole_tree(fetch, "", "id", "base")
    assert capsys.readouterr().err.startswith("GitHub base tree: 0 entries (limits:")
