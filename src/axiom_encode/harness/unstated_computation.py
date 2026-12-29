"""A clause of a US source that states no operation asks for no computed test case.

The formula check reads some printed signs and words as arithmetic that are none: a
dash before a title, a slash in a form number, "or less" in a limit. It then asks for
a case that proves a computation the page doesn't have.

``unstated_computation_rule`` and ``unstated_computation_forms`` decide this. They hold
the code that was frozen before it was measured, so don't reformat or edit them:
``tests/test_unstated_computation.py`` checks their hashes. A change of a rule needs a
new measurement. See "Clauses that state no operation" in ``docs/validator-checks.md``.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .unstated_computation_rule import judge

# The word list is English and was measured on US units only.
_US_CITATION = re.compile(r"us(?:-[a-z]{2})?/")
# Two lines that were added after the measurement; both only keep more findings. The
# frozen list reads "add … to" only in small letters, and it misses an operation in
# unusual words, such as "computed without applying the disregard".
_ADD = re.compile(r"\badd(?:s|ed|ing)?\b[^.;]{0,120}\b(?:to|and|together)\b", re.I)
_COMPUTE = re.compile(r"\b(?:re)?(?:comput|calculat)\w*", re.I)


def states_no_computation(
    corpus_citation_path: str,
    clause: str,
    module_payload: Mapping[str, Any] | None,
    test_cases: Sequence[object] | None,
) -> bool:
    """Say if the clause states no operation and no rule that quotes it computes.

    Whatever can't be read keeps the finding.
    """
    if not _US_CITATION.match(corpus_citation_path) or not clause.strip():
        return False
    if _ADD.search(clause) or _COMPUTE.search(clause):
        return False
    try:
        verdict, _, _ = judge(
            clause, (module_payload or {}).get("rules"), list(test_cases or ()) or None
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False
    return verdict == "released"
