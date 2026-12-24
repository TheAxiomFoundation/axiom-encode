"""Build a made-up module and its cases, and return its exception-pair finding."""

from __future__ import annotations

import yaml

from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/statute/7/9999/a"
MODULE = "us:statutes/7/9999/a"


def _dtype(value):
    return "Boolean" if isinstance(value, bool) else "Money"


def pair_finding(law, rules, cases, *, where=CITATION, imports=(), context=None):
    """The finding or ``None``.

    A rule is ``name: formula`` or ``name: [(start, formula, quote), ...]``, a case
    ``(day, facts, results)`` and an import ``(rule, target, output, hash)``.
    """

    facts = {
        name: value for _day, given, _out in cases for name, value in given.items()
    }
    results = {
        name: value for _day, _given, out in cases for name, value in out.items()
    }
    built = []
    for name, versions in rules.items():
        if isinstance(versions, str):
            versions = [("2020-01-01", versions, law)]
        atoms = [
            {
                "path": f"versions[{index}].formula",
                "kind": "formula",
                "source": {"corpus_citation_path": CITATION, "excerpt": quote},
            }
            for index, (_start, _formula, quote) in enumerate(versions)
        ] + [
            {
                "path": "versions[0].formula",
                "kind": "import",
                "import": {"target": target, "output": output, "hash": digest},
            }
            for reader, target, output, digest in imports
            if reader == name
        ]
        built.append(
            {
                "name": name,
                "kind": "derived",
                "entity": "Person",
                "dtype": "Judgment" if isinstance(results[name], bool) else "Money",
                "period": "Year",
                "source": where,
                "metadata": {"proof": {"atoms": atoms}},
                "versions": [
                    {"effective_from": start, "formula": formula}
                    for start, formula, _quote in versions
                ],
            }
        )
    own = [name for name in facts if "#" not in name]
    module = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Made-up law.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "imports": sorted({target for _rule, target, _output, _hash in imports}),
        "inputs": [
            {"name": n, "entity": "Person", "dtype": _dtype(facts[n]), "period": "Year"}
            for n in own
        ],
        "rules": built,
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
    report = replay_case(
        ReplayCase(
            case_id="made-up",
            run_id="made-up",
            citation=CITATION,
            module_path="statutes/7/9999/a.yaml",
            candidate=yaml.safe_dump(module, sort_keys=False),
            tests=yaml.safe_dump(tests, sort_keys=False),
            source=law,
            source_metadata=None,
            policy_prefix="us",
            context=context or {},
        )
    )
    assert report["error"] is None
    found = [i for i in report["issues"] if "paired positive/blocking" in i]
    return found[0] if found else None
