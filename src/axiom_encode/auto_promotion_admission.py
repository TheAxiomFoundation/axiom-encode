"""The gate side of the ``harness`` admission basis.

``reviewed_pr_admission`` imports nothing of this package: the root
provisioner loads it alone by file path, and the merge guard bundle runs it
under ``python -I -S``. The caller that provisions an automatic signing run
passes this module to it as ``harness_gate``. The admission keeps every
check of its own and asks this module two questions:

* ``decide``: does the gate admit this candidate now, and on which trusted
  review status;
* ``status_unchanged``: is that review status still the one trusted
  ``success`` on the head.

Nothing here raises the admission's error: a refusal is a return value, and
the admission turns any exception into a refusal. This module activates
nothing; ``reviewed_pr_admission.HARNESS_ADMISSION_ENABLED`` and
``auto_promotion_gate.AUTO_PROMOTION_ENABLED`` are both off.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from axiom_encode import (
    auto_promotion_facts,
    auto_promotion_gate,
    candidate_review_status,
)

NOT_OWN_GATE = "the automatic promotion gate is not the one of this encoder"


def _require_own_package(*modules: object) -> None:
    """Refuse a gate module that is not beside this file.

    A version guard, not a security boundary: a gate of another version
    would bring its own switch, publishers and rules.
    """
    own = os.path.dirname(os.path.realpath(__file__))
    for module in modules:
        path = getattr(module, "__file__", None)
        if type(path) is not str or os.path.dirname(os.path.realpath(path)) != own:
            raise ValueError(NOT_OWN_GATE)


def _trusted(statuses: object) -> list:
    """Every review status by an enrolled publisher."""
    publishers = auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS
    return [
        status
        for status in statuses  # type: ignore[attr-defined]
        if status.context == auto_promotion_gate.REVIEW_STATUS_CONTEXT
        and type(status.creator_id) is int
        and status.creator_id in publishers
        and status.creator_login == publishers[status.creator_id]
        and status.creator_type == "User"
    ]


def decide(
    fetch: Callable[[str], object],
    *,
    repository: str,
    pull_request: int,
    head: str,
    units: tuple[tuple[str, str], ...],
    encoder_head_versioned: object,
    signing_encoder_version: object,
    prior_dispatches: object,
    corpus_pin_pull_requests: object,
    signed_pull_requests: object,
) -> tuple[str | None, tuple[str, ...]]:
    """The gate's decision on facts read now.

    Returns the description of the one trusted review status and no reason,
    or ``None`` and the reasons of the refusal.
    """
    _require_own_package(auto_promotion_facts, auto_promotion_gate)
    facts = auto_promotion_facts.read_facts(
        fetch,
        repository=repository,
        pull_request=pull_request,
        head=head,
        units=units,
        encoder_head_versioned=encoder_head_versioned,
        signing_encoder_version=signing_encoder_version,
        prior_dispatches=prior_dispatches,
        corpus_pin_pull_requests=corpus_pin_pull_requests,
        signed_pull_requests=signed_pull_requests,
    )
    decision = auto_promotion_gate.decide(facts)
    if decision.dispatch is not True:
        return None, tuple(decision.reasons) or ("no decision",)
    trusted = _trusted(facts.statuses)
    if (
        len(trusted) != 1
        or type(trusted[0].description) is not str
        or not trusted[0].description
    ):
        return None, ("no single trusted status",)
    return trusted[0].description, ()


def status_unchanged(
    fetch: Callable[[str], object],
    *,
    repository: str,
    head: str,
    review_status: object,
) -> bool:
    """Read the status list again: still one trusted ``success``, the same one."""
    _require_own_package(auto_promotion_gate, candidate_review_status)
    if auto_promotion_gate.AUTO_PROMOTION_ENABLED is not True:
        return False
    statuses, complete = candidate_review_status.read_statuses(fetch, repository, head)
    if complete is not True:
        return False
    trusted = _trusted(statuses)
    return (
        len(trusted) == 1
        and trusted[0].state == "success"
        and type(trusted[0].description) is str
        and trusted[0].description == review_status
    )
