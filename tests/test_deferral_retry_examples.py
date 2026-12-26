"""Each example in the imprecise-deferral retry message passes the check itself."""

import functools
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

# Every example the retry message can print, with the unit and branch it stands on
# and the words that cite the other provision. A new example needs a row.
EXAMPLES = {
    "_US_IMPRECISE_DEFERRAL_RETRY_EXAMPLE": (
        "us/statute/26/63",
        ("g",),
        "under section 7703",
    ),
    "_IMPRECISE_DEFERRAL_RETRY_EXAMPLE": (
        "de/statute/estg/99",
        ("1",),
        "nach § 26",
    ),
}
OWN_CONDITION = re.compile(
    r"\d|\b(?:age|years?|if|unless|who|whose|and|or|except|Alter|Jahr\w*|Lebensjahr\w*|"
    r"wenn|sofern|falls|soweit|und|oder|außer|der|die|das)\b"
)


def _printed_example(citation, path):
    """The example's branch text and record, from the message this unit gets."""
    shape = sc._imprecise_deferral_retry_shape(corpus_citation_path=citation, path=path)
    block = re.search(r"^module:\n  deferred_outputs:\n(?:    .*\n)+", shape, re.M)
    assert block is not None, shape
    (branch,) = re.findall(r'^    # .*?branch: "(.*)"$', block.group(0), re.M)
    (record,) = yaml.safe_load(block.group(0))["module"]["deferred_outputs"]
    return branch, record


def _deferral_findings(citation, source, record):
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "source_verification": {"corpus_citation_path": citation},
                "deferred_outputs": [record],
            },
            "rules": [],
        },
        allow_unicode=True,
    )
    profile = "de-DE" if citation.startswith("de/") else "en-US"
    result = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [
        issue for issue in result.issues if "[complete-source-unit:deferral]" in issue
    ]


def test_every_example_has_a_row():
    names = {name for name in vars(sc) if name.endswith("DEFERRAL_RETRY_EXAMPLE")}
    assert names == set(EXAMPLES)


@pytest.mark.parametrize("name", EXAMPLES)
def test_printed_example_passes_the_check_that_prints_it(name):
    citation, path, _reference = EXAMPLES[name]
    branch, record = _printed_example(citation, path)
    assert record["reason"] in getattr(sc, name)
    assert record["output"].partition("#")[0].endswith("/".join(path))

    assert sc._reason_dependency_is_source_bound(
        record["reason"], branch, corpus_citation_path=citation, path=path
    )
    assert _deferral_findings(citation, branch, record) == []


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_is_refused_where_the_source_cites_another_provision(name):
    citation, path, reference = EXAMPLES[name]
    branch, record = _printed_example(citation, path)
    other = branch.replace(reference, re.sub(r"\d+", "71", reference))
    assert other != branch

    (finding,) = _deferral_findings(citation, other, record)
    assert "does not name an exact missing dependency" in finding


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_branch_is_nothing_but_a_cross_reference(name):
    citation, path, reference = EXAMPLES[name]
    branch, _record = _printed_example(citation, path)
    label = f"({path[-1]}) "
    assert branch.startswith(label) and branch.endswith(f"{reference}.")
    # "Die" opens the German sentence; a relative "die" would be a condition.
    own_words = branch.removeprefix(label).removesuffix(f"{reference}.")
    assert OWN_CONDITION.search(own_words) is None

    shape = sc._imprecise_deferral_retry_shape(corpus_citation_path=citation, path=path)
    assert (
        "a condition that the branch states itself is encoded, not deferred." in shape
    )


@pytest.mark.parametrize(
    "words",
    [
        "A child who has not attained age 17 is determined ",
        "der bisherige Ehegatte wieder geheiratet hat und ",
    ],
)
def test_the_cross_reference_test_sees_a_condition(words):
    assert OWN_CONDITION.search(words)


@pytest.mark.parametrize(
    ("citation", "output"),
    [
        ("us/statute/26/63", "us:statutes/26/63/1#marital_status"),
        ("de/statute/estg/99", "de:statutes/estg/99/1#spousal_assessment"),
    ],
)
def test_first_line_of_the_finding_is_unchanged(citation, output):
    # The words of main before the examples changed, byte for byte.
    (finding,) = _deferral_findings(
        citation,
        "(1) Marital status is determined under section 7703.",
        {"output": output, "reason": "Not implemented."},
    )
    assert finding.split("\n")[0] == (
        "[complete-source-unit:deferral] `module.deferred_outputs[0]` identifies "
        "source branch (1) (`1`) but its deferral does not name an exact missing "
        "dependency, input, or runtime capability. Until it is precise, 1 source "
        "branch that it would cover is neither encoded nor precisely deferred and is "
        "not reported separately; encode each one or cover it with a deferral that "
        "names its own exact missing dependency: `1`."
    )
