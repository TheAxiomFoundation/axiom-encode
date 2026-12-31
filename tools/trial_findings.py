"""A trial, never merged: every finding of the complete-source check for each rule file.

Arguments: a checkout of this repository, a checkout of rule files, a checkout with the
stored rows of the law, a piece such as 0/8, the file for the findings, and ``control`` if
every demand that an entry could take away is to go. It prints counts only.
"""

import collections
import hashlib
import json
import multiprocessing
import re
import signal
import sys
from pathlib import Path

SIDE, RULES, CORPUS, PIECE, OUT, *MORE = sys.argv[1:]
sys.path[:0] = [f"{SIDE}/src", SIDE]
ROOTS = ("legislation", "policies", "regulations", "statutes")
LIMIT = 3600
PATH = re.compile(rb'"citation_path":\s*"([^"]*)"')


def modules():
    """Each rule file with the prefix of its law and its path below it."""
    root = Path(RULES)
    for path in sorted(root.rglob("*.yaml")):
        parts = path.relative_to(root).parts
        at = next((n for n, part in enumerate(parts) if part in ROOTS), None)
        if at is None or at > 1 or parts[0].startswith("."):
            continue
        if not path.name.endswith(".test.yaml"):
            prefix = parts[0] if at else root.name.removeprefix("rulespec-")
            yield path, prefix, "/".join(parts[at:])


def quotes(value):
    if isinstance(value, dict):
        for key, one in value.items():
            if key in ("excerpt", "quote") and isinstance(one, str):
                yield one.strip()
            else:
                yield from quotes(one)
    elif isinstance(value, list):
        for one in value:
            yield from quotes(one)


def rows(wanted):
    """The stored words for each wanted path, from the last file that has any."""
    found = {}
    folder = Path(CORPUS, "data/corpus/provisions")
    for country in sorted({path.split("/")[0] for path in wanted}):
        for file in sorted((folder / country).rglob("*.jsonl")):
            with file.open("rb") as lines:
                for line in lines:
                    named = PATH.search(line)
                    if named and named[1].decode() in wanted:
                        row = json.loads(line)
                        if row["citation_path"] in wanted and row.get("body"):
                            found[row["citation_path"]] = row["body"]
    return found


class TooLong(BaseException):
    """No check catches this one."""


def stop(*_):
    raise TooLong


def start():
    global replay
    from scripts import replay_us_failure_bundles as replay

    from axiom_encode.harness import source_completeness

    assert Path(source_completeness.__file__).is_relative_to(Path(SIDE).resolve())
    if "control" in MORE:
        from axiom_encode.harness import answered_elsewhere

        answered_elsewhere.Places.frees = lambda *_args, **_more: True
    signal.signal(signal.SIGALRM, stop)


def look(job):
    path, prefix, module, citation, source, kind, context = job
    tests = path.with_name(path.name.removesuffix(".yaml") + ".test.yaml")
    case = replay.ReplayCase(
        str(path),
        "0",
        citation,
        module,
        path.read_text("utf-8"),
        tests.read_text("utf-8") if tests.is_file() else None,
        source,
        None,
        prefix,
        {key: Path(file).read_text("utf-8") for key, file in context.items()},
    )
    signal.alarm(LIMIT)
    try:
        report = replay.replay_case(case)
    except TooLong:
        report = {"issues": [], "advisory": [], "error": "TooLong"}
    finally:
        signal.alarm(0)
    found = [
        (part, issue.check, issue.fingerprint, hashlib.sha256(issue.encode()).hexdigest())
        for part in ("issues", "advisory")
        for issue in report[part]
    ]
    error = report["error"] and report["error"].split(":")[0]
    name = str(path.relative_to(RULES))
    return {"file": name, "text": kind, "error": error, "found": found}


def main():
    import yaml

    # The four processes are copies of this one, so an error here ends the step.
    start()
    part, parts = map(int, PIECE.split("/"))
    counts = collections.Counter()
    listed = [one for n, one in enumerate(modules()) if n % parts == part]
    every = {f"{prefix}:{module.removesuffix('.yaml')}": path for path, prefix, module in modules()}
    known, told = {}, {}
    for path, prefix, _module in listed:
        content = path.read_text("utf-8")
        cited = replay._declared_citations(content)
        known[path] = cited[0] if cited else None
        told[path] = "\n".join(
            dict.fromkeys(quotes(yaml.load(content, Loader=yaml.CSafeLoader)))
        )
    stored = rows({cited for cited in known.values() if cited})
    jobs = []
    for path, prefix, module in listed:
        source, kind = stored.get(known[path]), "stored"
        if not source:
            source, kind = told[path], "quotes"
        if not known[path] or not source:
            counts["no law named or no words of it"] += 1
            continue
        needs = replay.referenced_context_keys(path.read_text("utf-8"), prefix)
        context = {key: str(every[key]) for key in needs if key in every}
        jobs.append((path, prefix, module, known[path], source, kind, context))
    with multiprocessing.get_context("fork").Pool(4) as pool, open(OUT, "w") as out:
        for one in pool.imap_unordered(look, jobs):
            counts[f"read against its {one['text']} words"] += 1
            counts[f"error: {one['error']}"] += 1 if one["error"] else 0
            out.write(json.dumps(one) + "\n")
    print(Path(RULES).name, PIECE, "files", len(listed), dict(+counts))


if __name__ == "__main__":
    main()
