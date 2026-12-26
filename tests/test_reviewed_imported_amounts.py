"""`names_a_class` with an amount that a rule imports from another file.

"Appendix C-3" names the page that prints the amount. The page has a file of its own,
often a table, which the case evaluator can't read. The handbook here is made up.
"""

import copy
import json
import os

import pytest
import yaml

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
CHART = "us:policies/fns/synthetic-handbook/page-10"
IMPORT = "chart_standard_deduction"
SOURCE = (
    "The household's net income is its income less the standard deduction in "
    "Appendix C-3."
)
PHRASE = "Appendix C-3"
UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
SIZE = f"{CHART}#input.household_size"
HOUSEHOLD = {"entity": "Household", "period": "Month"}
MONEY = {"dtype": "Money", "unit": "USD"}


def typed(dtype):
    return MONEY if dtype == "Money" else {"dtype": dtype}


def fact(name, dtype="Money"):
    return {"name": name, **HOUSEHOLD, **typed(dtype)}


def rule(name, formula, *, excerpt=None, start="2026-01-01", dtype="Money", **extra):
    """A derived rule, with a proof if it stands in the file for the sentence."""
    source = {"corpus_citation_path": CITATION, "excerpt": excerpt}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        "name": name,
        "kind": "derived",
        **HOUSEHOLD,
        **typed(dtype),
        "source": "synthetic",
        **({"metadata": {"proof": {"atoms": [atom]}}} if excerpt else {}),
        "versions": [{"effective_from": start, "formula": formula}],
        **extra,
    }


def amount(name, value):
    return rule(name, str(value), kind="parameter")


def chart(*rules, start="2026-01-01", imports=()):
    """The file for Appendix C-3: 217 for up to three members, 229 for four."""
    table = {
        "name": "deduction_by_size",
        "kind": "parameter",
        **MONEY,
        "indexed_by": "household_size",
        "source": "synthetic",
        "versions": [
            {"effective_from": start, "values": {1: 217, 2: 217, 3: 217, 4: 229}}
        ],
    }
    return {
        "format": "rulespec/v1",
        **({"imports": list(imports)} if imports else {}),
        "module": {"summary": "Synthetic chart."},
        "inputs": [fact("household_size", "Integer")],
        "rules": [
            table,
            *(
                rules
                or [rule(IMPORT, "deduction_by_size[household_size]", start=start)]
            ),
        ],
    }


def handing(name="deduction_from_the_chart", export=IMPORT, **extra):
    return rule(name, export, excerpt="the standard deduction in Appendix C-3", **extra)


def net_income(formula):
    return rule("net_income", formula, excerpt=SOURCE.rstrip("."))


def module(*rules, facts=("income",), imports=(IMPORT,)):
    return {
        "format": "rulespec/v1",
        "imports": [i if ":" in i else f"{CHART}#{i}" for i in imports],
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [fact(name) for name in facts],
        "rules": list(rules),
    }


def cases(*results, size=SIZE, period="2026-05"):
    """One case for three members and one for four, with the income of 1000."""
    return [
        {
            "name": f"household_of_{members}",
            "period": period,
            "input": {f"{PREFIX}#input.income": 1000, size: members},
            "output": {f"{PREFIX}#{key}": value for key, value in result.items()},
        }
        for members, result in zip((3, 4), results)
    ]


def results(name="deduction_from_the_chart", first=217, last=229):
    return [
        {"net_income": 1000 - first, name: first},
        {"net_income": 1000 - last, name: last},
    ]


def entry(words):
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(SOURCE),
        "physical_start": SOURCE.index(PHRASE),
        "text": PHRASE,
        "reading": "names_a_class",
        "operand_words": words,
        "reason": "Synthetic",
        "not_examined": ["meaning"],
        "reviewer_must_verify": ["meaning"],
        "author": "A",
        "reviewer": "Model B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/validator-checks.md",
    }


@pytest.fixture
def findings(monkeypatch):
    def check(
        payload, tests, provider, *, words=("standard", "deduction"), listed=True
    ):
        rows = rr.parse(json.dumps(entry([list(words)])) if listed else "")
        monkeypatch.setattr(rr, "load", lambda: rows)
        result = replay_case(
            ReplayCase(
                case_id="synthetic",
                run_id="synthetic",
                citation=CITATION,
                module_path=f"{MODULE}.yaml",
                candidate=yaml.safe_dump(payload, sort_keys=False),
                tests=yaml.safe_dump(tests, sort_keys=False),
                source=SOURCE,
                source_metadata=None,
                policy_prefix="us",
                context={}
                if provider is None
                else {CHART: yaml.safe_dump(provider, sort_keys=False)},
            )
        )
        assert result["error"] is None
        return sorted({issue.check for issue in result["issues"]})

    return check


@pytest.mark.parametrize(
    "provider",
    [
        chart(),
        # What the other file reads elsewhere is the engine's work too.
        chart(imports=["us:policies/fns/synthetic-handbook/page-11#rounded_size"]),
        chart(
            amount("small_household_amount", 217),
            amount("large_household_amount", 229),
            rule(
                IMPORT,
                "if household_size <= 3: small_household_amount "
                "else: large_household_amount",
            ),
        ),
    ],
    ids=["table", "chain of files", "amounts and a choice"],
)
@pytest.mark.parametrize(
    "formula", [f"income - {IMPORT}", "income - deduction_from_the_chart"]
)
def test_an_imported_amount_can_be_the_operand(findings, provider, formula):
    payload = module(handing(), net_income(formula))
    assert findings(payload, cases(*results()), provider) == []
    assert UNNAMED in findings(payload, cases(*results()), provider, listed=False)


def test_the_sentence_s_own_rule_can_be_the_import(findings):
    payload = module(handing("standard_deduction"), facts=())
    tests = cases({"standard_deduction": 217}, {"standard_deduction": 229})
    for item in tests:
        del item["input"][f"{PREFIX}#input.income"]
    assert findings(payload, tests, chart()) == []
    assert UNNAMED in findings(payload, tests[:1], chart())


READS = f"income - {IMPORT}"
RIGHT = module(handing(), net_income(READS))
NOT_ASSERTED = [
    {"net_income": row["net_income"]} for row in results("deduction_from_the_chart")
]
MADE_UP = amount("made_up_deduction", 217) | {
    "metadata": handing()["metadata"],
}


@pytest.mark.parametrize(
    "payload,tests,provider",
    [
        # No rule hands the import on, so no case says what it was.
        (module(net_income(READS)), cases(*NOT_ASSERTED), chart()),
        # The result leaves the import out, or reads it in one of the cases only.
        (
            module(handing(), net_income("income")),
            cases(
                {"net_income": 1000, "deduction_from_the_chart": 217},
                {"net_income": 1000, "deduction_from_the_chart": 229},
            ),
            chart(),
        ),
        (
            module(
                handing(),
                net_income(f"if household_size > 3: {READS} else: income"),
            ),
            cases(
                {"net_income": 1000, "deduction_from_the_chart": 217},
                {"net_income": 771, "deduction_from_the_chart": 229},
            ),
            chart(),
        ),
        # A made-up amount stands in for the import.
        (
            module(MADE_UP, net_income("income - made_up_deduction")),
            cases({"net_income": 783}, {"net_income": 783}),
            chart(),
        ),
        # The two cases don't differ in the import.
        (RIGHT, cases(*results(last=217)), chart()),
        # An amount that starts after the month of the cases.
        (RIGHT, cases(*results()), chart(start="2026-10-01")),
        # A missing file, a missing rule, and two rules of one name.
        (RIGHT, cases(*results()), None),
        (RIGHT, cases(*results()), chart(rule("another_amount", "household_size"))),
        (
            RIGHT,
            cases(*results()),
            chart(rule(IMPORT, "household_size"), rule(IMPORT, "household_size")),
        ),
        # Two imports of one name.
        (
            module(
                handing(),
                net_income(READS),
                imports=(IMPORT, f"us:policies/fns/other/page-1#{IMPORT}"),
            ),
            cases(*results()),
            chart(),
        ),
        # The name stands for a fact in this file.
        (
            module(handing(), net_income(READS), facts=("income", IMPORT)),
            cases(*results()),
            chart(),
        ),
        # Rules that hand each other on.
        (
            module(
                handing("standard_deduction_a", "standard_deduction_b"),
                handing("standard_deduction_b", "standard_deduction_a"),
                net_income("income - standard_deduction_a"),
            ),
            cases(
                {"net_income": 783, "standard_deduction_a": 217},
                {"net_income": 771, "standard_deduction_a": 229},
            ),
            chart(),
        ),
        # A rule that rounds the import doesn't tell what it was.
        (
            module(
                handing(rounding={"mode": "floor", "unit": "USD", "minor_units": 0}),
                net_income(READS),
            ),
            cases(*results()),
            chart(),
        ),
    ],
    ids=[
        "not handed on",
        "not used",
        "used in one case",
        "made up",
        "same in both cases",
        "later start",
        "no file",
        "no such rule",
        "two rules of one name",
        "two imports of one name",
        "a fact of that name",
        "circle",
        "rounded",
    ],
)
def test_the_number_stays_asked_for(findings, payload, tests, provider):
    assert UNNAMED in findings(payload, tests, provider)


def bound(**change):
    content = json.dumps(chart())
    uri = f"{CHART}#{IMPORT}"
    record = {
        "import_uri": uri,
        "canonical_target": uri,
        "export_name": IMPORT,
        "resolved_path": "page-10.yaml",
        "jurisdiction_root": None,
        "content_sha256": rr.text_sha256(content),
        "content": content,
        "consumer_imports": (uri,),
    }
    return ResolvedImportedExport(**(record | change))


@pytest.mark.parametrize(
    "change,taken",
    [
        ({}, ()),
        ({}, ("rules", "inputs", "env")),
        ({"content_sha256": "0" * 64}, ()),
        ({"consumer_imports": (f"us:policies/x#{IMPORT}",)}, ()),
        ({"consumer_imports": (f"{CHART}#{IMPORT}", f"us:policies/x#{IMPORT}")}, ()),
    ],
)
def test_the_name_must_be_free_and_the_file_the_one_that_was_read(change, taken):
    """`taken` names each place of this file, one at a time, that has the name."""
    record = bound(**change)

    def names(place=None):
        here = {IMPORT: {}} if place else {}
        rules, env = here if place == "rules" else {}, here if place == "env" else {}
        inputs = set(here) if place == "inputs" else set()
        return set(rr.imported(sc, rules, [record], inputs, env))

    assert names() == (set() if change else {IMPORT})
    assert not any(names(place) for place in taken)


def test_an_assertion_for_rows_gives_no_amount(findings):
    tests = cases(*results())
    for item in tests:
        said = item["output"]
        said[f"{PREFIX}#deduction_from_the_chart"] = [
            said[f"{PREFIX}#deduction_from_the_chart"]
        ]
    assert UNNAMED in findings(RIGHT, tests, chart())


def test_two_rules_that_say_different_things_of_one_import(findings):
    payload = module(handing(), handing("the_same_again"), net_income(READS))
    tests = cases(*results())
    for item, value in zip(tests, (217, 229)):
        item["output"][f"{PREFIX}#the_same_again"] = value
    assert findings(payload, tests, chart()) == []
    tests[0]["output"][f"{PREFIX}#the_same_again"] = 218
    assert UNNAMED in findings(payload, tests, chart())


def test_the_import_counts_by_its_own_name(findings):
    """A good name for the rule that hands it on doesn't hide the wrong import."""
    wrong = chart(rule("shelter_limit", "deduction_by_size[household_size]"))
    payload = module(
        handing("standard_deduction", "shelter_limit"),
        net_income("income - standard_deduction"),
        imports=("shelter_limit",),
    )
    tests = cases(*results("standard_deduction"))
    assert UNNAMED in findings(payload, tests, wrong)
    assert findings(payload, tests, wrong, words=("shelter", "limit")) == []


def test_an_imported_condition_can_be_the_operand(findings):
    """Two cases that differ in the condition only, with different results."""
    met = "chart_standard_deduction_applies"
    said = "the_deduction_applies"
    provider = chart(rule(met, "household_size > 3", dtype="Judgment"))
    read = handing(said, met, dtype="Judgment")
    income = net_income(f"if {met}: income - 100 else: income")
    payload = module(read, income, imports=(met,))
    tests = cases(
        {"net_income": 1000, said: "not_holds"}, {"net_income": 900, said: "holds"}
    )
    assert UNNAMED not in findings(payload, tests, provider)
    assert UNNAMED in findings(payload, tests, provider, listed=False)
    income["versions"][0]["formula"] = "income - 100"
    tests[0]["output"][f"{PREFIX}#net_income"] = 900
    assert UNNAMED in findings(payload, tests, provider)


def test_an_amount_beside_the_import_is_left_to_the_reader(findings):
    """The entry shows that the import counts, not that nothing else does."""
    extra = amount("extra_deduction", 5) | {"metadata": handing()["metadata"]}
    payload = module(handing(), extra, net_income(f"{READS} - extra_deduction"))
    tests = cases(*results())
    for item in tests:
        item["output"][f"{PREFIX}#net_income"] -= 5
    assert findings(payload, tests, chart()) == []


def test_other_readings_keep_today_s_operands(monkeypatch):
    seen = []
    monkeypatch.setattr(rr, "witness", lambda *a: seen.append(a[-1]) or False)
    # `imported` is asked for reviewed `names_a_class` entries only.
    monkeypatch.setattr(rr, "imported", lambda *a: pytest.fail("not for this reading"))
    row = entry([["standard", "deduction"]]) | {"reading": "replaced_wording"}
    row["replaced_by"] = {
        "citation_path": "us/statute/99/888",
        "excerpt": "other words",
        "from": "2020-01-01",
        "to": None,
    }
    rows = rr.parse(json.dumps(row))
    monkeypatch.setattr(rr, "load", lambda: rows)
    result = replay_case(
        ReplayCase(
            case_id="synthetic",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(RIGHT, sort_keys=False),
            tests=yaml.safe_dump(cases(*results()), sort_keys=False),
            source=SOURCE,
            source_metadata=None,
            policy_prefix="us",
            context={CHART: yaml.safe_dump(chart(), sort_keys=False)},
        )
    )
    assert result["error"] is None
    assert seen and not any(seen)


@pytest.mark.parametrize("attack", ["wrong amount", "chart of a later year"])
def test_the_engine_refuses_a_wrong_asserted_import(tmp_path, real_engine, attack):
    """What the asserted amount rests on: the engine works it out from the other file."""
    wrong = attack == "wrong amount"
    provider = chart(rule(IMPORT, "deduction_by_size[household_size]"))
    if not wrong:
        provider["rules"][0]["versions"][0]["effective_from"] = "2027-01-01"
    root = tmp_path / "rulespec-us"
    path = root / "us" / f"{MODULE}.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(RIGHT, sort_keys=False))
    path.with_name("page-10.yaml").write_text(yaml.safe_dump(provider, sort_keys=False))
    artifact = tmp_path / "compiled.json"
    built = run_rulespec_compile(
        binary=real_engine.binary,
        program=path,
        rulespec_roots=[root],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert built.returncode == 0, built.stderr or built.stdout
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=real_engine.root,
        local_corpus_release=None,
        enable_oracles=False,
        enforce_repository_layout=False,
    )

    def run(tests):
        return pipeline._run_rulespec_test_cases(
            rules_file=path,
            compiled_path=artifact,
            compiled_payload=json.loads(artifact.read_text()),
            cases=yaml.safe_load(yaml.safe_dump(tests)),
        )

    tests = cases(*results())
    if wrong:
        assert run(copy.deepcopy(tests)) == []
        tests = cases(*results(first=218, last=230))
    assert len(run(tests)) >= len(tests)
