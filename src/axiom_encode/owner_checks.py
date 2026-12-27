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

UNVERIFIED_OWNER_CHECK = declare_check(
    "guard:owner/unverified",
    title="No verified manifest covers the file; an unverified one stands for it",
    requires=(
        "In a full-tree guard run, every protected RuleSpec file has a verified "
        "owner manifest that lists it."
    ),
    why=(
        "A base and a head result are compared. Without this line one standing "
        "manifest issue hides a file that no verified manifest covers."
    ),
    fix=(
        "Repair the manifest that the line names through a signing lane (a fresh "
        "encode, a refresh or a retirement); never edit it by hand."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_generated_change_issues",
)

REGULAR_FILES_CHECK = declare_check(
    "guard:files/regular-only",
    title="Protected folders hold regular files only",
    requires=(
        "No symbolic link and no submodule at a jurisdiction folder, at a "
        "protected root or anywhere below one, in the head and in the index."
    ),
    why=(
        "The guard compares the bytes of each protected file with the manifest "
        "that lists it. A link or a submodule entry holds no such bytes of its own."
    ),
    fix=(
        "Replace the link or submodule with the regular files themselves, with each "
        "rule module and its companion test listed in the module's encoder "
        "manifest, or move it out of the protected folder."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_guard_provenance_inventory_git_issues",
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

LEGACY_V1_OWNER_SHAPE_CHECK = declare_check(
    "guard:owner/legacy-v1-shape",
    title="A v1 owner that a metadata migration binds has the exact v1 shape",
    requires=(
        "A historical v1 owner manifest that is strict JSON with the v1 schema "
        "label, a tool name and the v1 signature shape, that carries no lineage "
        "field of the signed lane, and whose applied_files entries are exact "
        "path and sha256 pairs equal to the base bytes of the files it covers."
    ),
    why=(
        "The guard does not verify a v1 signature, so the manifest is untrusted "
        "lineage. Only its structure and the exact base bytes it binds can show "
        "that a metadata-only migration replaces the owner of the same files."
    ),
    fix=(
        "Do not edit the v1 manifest. Take the module out of the migration plan "
        "and change it through a lane that replaces a v1 owner (a re-encode "
        "with a reviewed replacement), which writes a verified owner."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/retired_source_metadata.py:legacy_owner_manifest_issues",
)

RETIRED_SOURCE_METADATA_RECEIPT_CHECK = declare_check(
    "guard:migration/retired-source-metadata-receipt",
    title="A retired source metadata migration receipt replays on its base",
    requires=(
        "A migration receipt and manifest whose plan replays byte for byte on "
        "the receipt's base commit, whose prior owners equal the verified base "
        "blobs, and that land with their exact Git change set."
    ),
    why=(
        "The guard trusts no byte of a migration that it cannot rebuild from "
        "the plan and the base commit. A receipt that does not replay, or a "
        "change set with a missing or an extra path, can carry an edit that "
        "the migration did not make."
    ),
    fix=(
        "Do not edit the receipt, the manifest or a migrated file by hand. "
        "Discard the change, and run migrate-retired-source-metadata again on "
        "the current base commit with a plan of the same modules."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/cli.py:_retired_source_metadata_refusal_issue",
)
