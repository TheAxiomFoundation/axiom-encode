"""Each example in the imprecise-deferral retry message passes the check itself."""

import functools
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

# Every example the retry message can print, with a made-up source text whose
# branch cites the provision the example names. A new example needs a row.
EXAMPLES = {
    "_US_IMPRECISE_DEFERRAL_RETRY_EXAMPLE": (
        "us/statute/26/24",
        ("c", "1"),
        "(a) Credit. A credit is allowed.\n"
        "(b) Limit. The credit is limited.\n"
        "(c) Meaning of terms.\n"
        "(1) A listed child is a child who meets the conditions under section "
        "152(c).\n",
    ),
    "_IMPRECISE_DEFERRAL_RETRY_EXAMPLE": (
        "de/statute/estg/32a",
        ("6",),
        "(6) Das Verfahren ist bei Ehegatten nach § 26 anzuwenden.\n",
    ),
}


def _printed_record(citation, path):
    """The one example record of the message that this unit's encode gets."""
    shape = sc._imprecise_deferral_retry_shape(corpus_citation_path=citation, path=path)
    block = re.search(r"^module:\n  deferred_outputs:\n(?:    .*\n)+", shape, re.M)
    assert block is not None, shape
    (record,) = yaml.safe_load(block.group(0))["module"]["deferred_outputs"]
    return record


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
    citation, path, source = EXAMPLES[name]
    record = _printed_record(citation, path)
    assert record["reason"] in getattr(sc, name)
    assert record["output"].partition("#")[0].endswith("/".join(path))

    assert sc._reason_dependency_is_source_bound(
        record["reason"], source, corpus_citation_path=citation, path=path
    )
    assert _deferral_findings(citation, source, record) == []


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_is_refused_where_the_source_cites_another_provision(name):
    citation, path, source = EXAMPLES[name]
    record = _printed_record(citation, path)
    other = source.replace("152(c)", "153(c)").replace("§ 26", "§ 27")
    assert other != source

    (finding,) = _deferral_findings(citation, other, record)
    assert "does not name an exact missing dependency" in finding
