"""Declared checks of the owner-manifest rules in ``guard-generated``."""

from __future__ import annotations

from .checks import declare_check

OWNER_ROLLBACK_CHECK = declare_check(
    "guard:owner/rollback",
    title="A new owner manifest must be signed after every owner it displaces",
    requires=(
        "A new or changed owner manifest whose signed generated_at is later than "
        "every signature-verified base owner of the files it lists, at any path."
    ),
    why=(
        "An older signed manifest restored over a newer one, or copied to another "
        "manifest path, would roll a module back to superseded bytes without a "
        "new signature."
    ),
    fix=(
        "Sign the change again with the current encoder (a fresh encode, refresh "
        "or retirement); never restore an older signed owner manifest by hand."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_owner_rollback_issues",
)

SINGLE_SIGNED_OWNER_CHECK = declare_check(
    "guard:owner/single-signed",
    title="One signed owner manifest per RuleSpec file",
    requires=(
        "At most one signed owner manifest that lists a touched protected "
        "RuleSpec file as live."
    ),
    why=(
        "Two signed owners of one file leave the guard to pick one record of "
        "provenance and let a stale record survive beside the current one."
    ),
    fix=(
        "Keep exactly one owner manifest for the file: delete the stale copy or "
        "move the claim into the owner that the change writes."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_single_signed_owner_issues",
)

OLD_LAYOUT_OWNER_CHECK = declare_check(
    "guard:owner/old-layout",
    title="No stale old-layout owner beside a module the change touches",
    requires=(
        "No jurisdiction-layout or historical-root owner record that covers the "
        "touched module, unless a verified owner binds it as its predecessor."
    ),
    why=(
        "A stale record in an old layout leaves two owner records for one file "
        "and blocks a later legacy replacement of that module."
    ),
    fix=(
        "Delete the stale old-layout owner record in the same change, or repair "
        "it so it can be read for coverage."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_old_layout_owner_issues",
)
