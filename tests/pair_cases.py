"""Build a made-up module and its cases, and return its exception-pair finding."""

import yaml

from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/statute/7/9999/a"
MODULE = "us:statutes/7/9999/a"
COMMON = {"entity": "Person", "period": "Year"}


def _rule(name, versions, result, where, imports):
    atoms = [
        {
            "path": f"versions[{index}].formula",
            "source": {"corpus_citation_path": CITATION, "excerpt": quote},
        }
        for index, (_start, _formula, quote) in enumerate(versions)
    ]
    atoms += [{"path": "versions[0].formula", "import": item} for item in imports]
    return {
        "name": name,
        "kind": "derived",
        **COMMON,
        "dtype": "Judgment" if isinstance(result, bool) else "Money",
        "source": where,
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": s, "formula": f} for s, f, _quote in versions],
    }


def pair_finding(law, rules, cases, *, where=CITATION, imports=None, context=None):
    """The finding or ``None``.

    A rule is ``name: formula`` or ``name: [(start, formula, quote), ...]``, a case
    ``(day, facts, results)``; ``imports`` gives each rule's imported outputs.
    """

    facts = {
        name: value for _day, given, _out in cases for name, value in given.items()
    }
    results = {
        name: value for _day, _given, out in cases for name, value in out.items()
    }
    imports = imports or {}
    rules = {
        name: [("2020-01-01", text, law)] if isinstance(text, str) else text
        for name, text in rules.items()
    }
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "imports": sorted({i["target"] for used in imports.values() for i in used}),
        "inputs": [
            {
                "name": n,
                **COMMON,
                "dtype": "Boolean" if isinstance(v, bool) else "Money",
            }
            for n, v in facts.items()
            if "#" not in n
        ],
        "rules": [
            _rule(name, versions, results[name], where, imports.get(name, ()))
            for name, versions in rules.items()
        ],
    }
    truth = {True: "holds", False: "not_holds"}
    tests = [
        {
            "name": f"case_{index}",
            "period": day,
            "input": {
                n if "#" in n else f"{MODULE}#input.{n}": v for n, v in given.items()
            },
            "output": {
                f"{MODULE}#{n}": truth[v] if isinstance(v, bool) else v
                for n, v in out.items()
            },
        }
        for index, (day, given, out) in enumerate(cases)
    ]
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
