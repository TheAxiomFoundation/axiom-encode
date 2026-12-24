"""Condition cues and exception direction for English sources (#2970)."""

import pytest

from tests.test_nz_counterfactual_pair_obligations import NZ, _pair_findings


@pytest.mark.parametrize("namespace", ["nz", "us", "us-ca", "ca", "ca-on"])
@pytest.mark.parametrize(
    "text",
    [
        "The tax year in which the relationship period falls.",
        "The amount falls below the limit.",
        "The payment falls due on Monday.",
        "Payment Falls Due\n(1) The fee is payable.",
    ],
)
def test_english_falls_needs_no_pair(namespace, text):
    assert not _pair_findings(text, f"{namespace}/statute/example")
    (finding,) = _pair_findings(
        "The rule applies if the day falls on Monday.", f"{namespace}/statute/example"
    )
    assert finding.found == "1 condition(s) unpaired"


def test_only_english_paths_discard_falls():
    text = "The payment falls due on Monday."
    assert not _pair_findings(text, NZ)
    assert _pair_findings(
        "Der Betrag steigt, falls der Antrag eingeht.", "de/statute/x"
    )
    assert _pair_findings(text, "")
