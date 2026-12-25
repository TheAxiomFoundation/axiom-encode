"""Build a made-up module and its cases, and return its exception-pair finding."""

import yaml

from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/statute/7/9999/a"
MODULE = "us:statutes/7/9999/a"
COMMON = {"entity": "Person", "period": "Year"}


def _rule(name, versions, result, where, imports):
    source = {"corpus_citation_path": CITATION}
    atoms = [
        {"path": f"versions[{n}].formula", "source": {**source, "excerpt": quote}}
        for n, (_start, _formula, quote) in enumerate(versions)
    ]
    atoms += [{"path": "versions[0].formula", "import": item} for item in imports]
    dtype = "Judgment" if isinstance(result, bool) else "Money"
    kind = "parameter" if result is None else "derived"
    return {
        **{"name": name, "kind": kind, "dtype": dtype, "source": where, **COMMON},
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": s, "formula": f} for s, f, _quote in versions],
    }


def pair_finding(
    law, rules, cases, *, where=CITATION, imports=None, context=None, table=False
):
    """The finding or ``None``.

    A rule is ``name: formula`` or ``name: [(start, formula, quote), ...]``, a case
    ``(day, facts, results)``; a rule without a result is a parameter, and ``imports``
    gives each rule's imported outputs. ``table`` writes the cases as rows.
    """

    facts = {
        name: value for _day, given, _out in cases for name, value in given.items()
    }
    results = {
        name: value for _day, _given, out in cases for name, value in out.items()
    }
    imports = imports or {}
    built = []
    for name, text in rules.items():
        versions = [("2020-01-01", text, law)] if isinstance(text, str) else text
        built.append(
            _rule(name, versions, results.get(name), where, imports.get(name, ()))
        )
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "imports": sorted({i["target"] for used in imports.values() for i in used}),
        "inputs": [
            {
                "name": n,
                "dtype": "Boolean" if isinstance(v, bool) else "Money",
                **COMMON,
            }
            for n, v in facts.items()
            if "#" not in n
        ],
        "rules": built,
    }
    tests = []
    for index, (day, given, out) in enumerate(cases):
        inputs = {n if "#" in n else f"{MODULE}#input.{n}": v for n, v in given.items()}
        outputs = {
            f"{MODULE}#{n}": ("not_holds", "holds")[v] if isinstance(v, bool) else v
            for n, v in out.items()
        }
        case = {"name": f"case_{index}", "period": day}
        tests.append({**case, "input": inputs, "output": outputs})
    if table:
        # One case, with a row for each case.
        rows = [case["input"] for case in tests]
        lists = {
            key: [case["output"][key] for case in tests] for key in tests[0]["output"]
        }
        tests = [{**tests[0], "input": {}, "tables": {"Person": rows}, "output": lists}]
    texts = [yaml.safe_dump(part, sort_keys=False) for part in (module, tests)]
    path = "statutes/7/9999/a.yaml"
    report = replay_case(
        ReplayCase(
            "made-up", "0", CITATION, path, *texts, law, None, "us", context or {}
        )
    )
    assert report["error"] is None
    found = [i for i in report["issues"] if "paired positive/blocking" in i]
    return found[0] if found else None
