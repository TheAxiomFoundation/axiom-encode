"""A trial, never merged: a pytest plugin that records each call of the complete-source check.

It keeps the test's name, a digest of the file, its cases and its law, and a digest of the
findings. ``TRIAL_RECORD`` names the folder for the records.
"""

import functools
import hashlib
import inspect
import json
import os
from collections import Counter

from hypothesis.internal.conjecture import providers

from axiom_encode import checks
from axiom_encode.harness import source_completeness

OUT = os.path.join(os.environ["TRIAL_RECORD"], f"{os.getpid()}.jsonl")
CHECK = source_completeness.analyze_complete_source_unit
CALLS: Counter = Counter()
SHAPE = inspect.signature(CHECK)


def digest(value):
    text = json.dumps(value, default=str, sort_keys=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


@functools.wraps(CHECK)
def recorded(*args, **more):
    analysis = CHECK(*args, **more)
    given = SHAPE.bind(*args, **more).arguments
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rpartition(" (")[0]
    CALLS[test] += 1
    issues, _advisory = checks.partition_by_enforcement(analysis.issues)
    row = {
        "test": test,
        "call": CALLS[test],
        "file": digest(
            [
                given[name]
                for name in (
                    "content",
                    "authoritative_source_text",
                    "corpus_citation_path",
                    "test_cases",
                )
            ]
        ),
        "refused": len(issues),
        "found": digest([[str(getattr(i, "check", "")), str(i)] for i in analysis.issues]),
        "checks": sorted({str(getattr(i, "check", "")) for i in issues}),
    }
    with open(OUT, "a", encoding="utf-8") as out:
        out.write(json.dumps(row) + "\n")
    return analysis


source_completeness.analyze_complete_source_unit = recorded
# Hypothesis also draws values from the project's own code, so more code gives other files.
NONE = providers.Constants()
providers._get_local_constants = lambda: NONE
