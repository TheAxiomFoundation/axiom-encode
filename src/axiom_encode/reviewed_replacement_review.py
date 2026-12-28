"""Generalist review of a reviewed replacement: context and binding (inactive).

A reviewed replacement (shape i: one module replaced in place, same path)
must pass the same generalist model review as a new module, and the reviewer
must also see what it replaces (owner decision F6, 2026-12-17: "the reviewer
gets the old-versus-new difference, the review record binds the old digests").

This module holds the two pieces that the writer
(``promote-reviewed-candidate --replace``), the PR-body review record and the
hosted workflow share. It calls no model, reads no file and writes nothing.
The writer's switch (``REVIEWED_REPLACEMENT_ENABLED``) stays off; nothing turns
it on here.

1. **The replacement context** (``axiom-encode/replacement-review-context/v1``),
   :func:`replacement_review_context`. A deterministic text built only from
   the old module and companion bytes on the base and the ``replacement_check``
   report of the pair. It is given to the reviewer after the source excerpt
   (``generalist_review_source(advisory_context=...)``). The candidate bytes
   reach the reviewer as for a new module. The context is bounded
   (:data:`MAX_CONTEXT_CHARS`); a pair whose context does not fit is refused,
   never cut: the reviewer sees the whole old module or there is no review.

2. **The binding** (``axiom-encode/replacement-review-binding/v1``),
   :func:`build_binding` and :func:`binding_problems`. It ties one embedded
   ``axiom-encode/generalist-review/v2`` record (no reviewer prose) to the
   replacement: the old and the new primary and companion digests, the base
   commit, the digest of the ``replacement_check`` report, the digest of the
   behaviour-change record and the digest of the context the reviewer saw.
   :func:`binding_problems` recomputes every digest from the bytes and the
   report that are about to be signed. It refuses when one differs, when the
   check did not pass or is not a same-path check of these bytes, when the
   review did not pass, or when the review did not read the new primary and
   companion in full at their manifest paths.

3. **The reader's comparison**, :func:`receipt_problems`. A reader of the
   signed manifest holds neither the bytes nor the report nor the review
   record. It compares the binding with the replacement receipt of the same
   manifest, value for value, wherever both state one.

The exact field list, the verification order and what each reader must do
are in ``docs/reviewed-replacement-review-record.md``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from axiom_encode.generalist_review_chunks import quoted_block
from axiom_encode.generalist_review_record import (
    GENERALIST_REVIEW_SCHEMA,
    companion_test_manifest_path,
    generalist_review_record_issues,
    is_rulespec_module_path,
    review_requirement_refusal,
)

BINDING_SCHEMA = "axiom-encode/replacement-review-binding/v1"
CONTEXT_SCHEMA = "axiom-encode/replacement-review-context/v1"
REPLACEMENT_CHECK_SCHEMA = "axiom-encode/replacement-check/v1"

#: Upper bound of the replacement context, in characters. The context is
#: repeated in every call of a chunked review, so it is bounded on its own.
#: A pair over the bound has no review (refused), it is never shortened.
MAX_CONTEXT_CHARS = 60_000

BINDING_FIELDS = frozenset(
    {
        "schema",
        "rulespec_path",
        "base_commit",
        "old",
        "new",
        "replacement_check_sha256",
        "behavior_change_record_sha256",
        "generator_sha256",
        "context_schema",
        "context_sha256",
        "generalist_review_sha256",
    }
)
PAIR_FIELDS = frozenset({"rulespec_sha256", "companion_sha256"})

_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


class ReplacementReviewError(ValueError):
    """A replacement review that cannot be built or does not bind."""


def canonical_sha256(value: object) -> str:
    """SHA-256 of the canonical JSON of ``value`` (sorted keys, no spaces).

    The same form as ``candidate_review_record.canonical_json``; NaN and
    infinity are refused.
    """

    text = json.dumps(
        value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    for character in "<>&`":
        text = text.replace(character, f"\\u{ord(character):04x}")
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _sha(raw: bytes | None) -> str | None:
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def _text(raw: bytes, label: str) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReplacementReviewError(f"{label} is not UTF-8 text") from exc
    if "\x00" in text:
        raise ReplacementReviewError(f"{label} holds a NUL character")
    return text


def _names(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ReplacementReviewError("replacement check report is malformed")
    return value


def _fence(text: str) -> str:
    """A fence of backticks longer than any backtick run in ``text``."""

    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _same_path_report(check_report: Mapping[str, Any], rulespec_path: str) -> None:
    if (
        not isinstance(check_report, Mapping)
        or check_report.get("schema") != REPLACEMENT_CHECK_SCHEMA
        or check_report.get("form") != "same_path"
        or not isinstance(check_report.get("old"), Mapping)
        or check_report["old"].get("path") != rulespec_path
        or not isinstance(check_report.get("new"), list)
        or len(check_report["new"]) != 1
        or not isinstance(check_report["new"][0], Mapping)
        or check_report["new"][0].get("path") != rulespec_path
    ):
        raise ReplacementReviewError(
            "replacement check report is not a same-path report of this module"
        )


#: The line after which a context quotes the two modules and the check's report.
DIFFERENCE_LINE = "Rule-level difference (replacement_check):"


def with_marked_quotes(context: str) -> str:
    """The context of :func:`replacement_review_context` with its quotes in blocks.

    One block holds the sentence with the path, the other what stands after
    :data:`DIFFERENCE_LINE`. Without their marker lines, it is the context again.
    """

    title, path, rest = context.split("\n", 2)
    ours, line, quoted = rest.partition(f"\n{DIFFERENCE_LINE}\n")
    named = quoted_block("REPLACED PATH", path)
    module = quoted_block("REPLACED MODULE", quoted.rstrip("\n"))
    return f"{title}\n{named}{ours}{line}{module}"


def replacement_review_context(
    *,
    rulespec_path: str,
    old_rulespec: bytes,
    old_companion: bytes | None,
    check_report: Mapping[str, Any],
) -> str:
    """The text the reviewer gets about the module that is replaced.

    Built only from the old bytes on the base and the ``replacement_check``
    report; the same inputs always give the same text. Refuses a report that
    is not a same-path report of ``rulespec_path`` whose old digest is the
    digest of ``old_rulespec``, and a context over :data:`MAX_CONTEXT_CHARS`.
    """

    if not is_rulespec_module_path(rulespec_path):
        raise ReplacementReviewError("rulespec path is not a module manifest path")
    _same_path_report(check_report, rulespec_path)
    if check_report["old"].get("sha256") != _sha(old_rulespec):
        raise ReplacementReviewError(
            "replacement check report was made for other old bytes"
        )
    exports = check_report.get("exports")
    if not isinstance(exports, Mapping):
        raise ReplacementReviewError("replacement check report is malformed")
    preserved = _names(exports.get("preserved"))
    removed = _names(exports.get("removed"))
    added = _names(exports.get("added"))
    type_changed = exports.get("type_changed")
    behavior = check_report.get("behavior_changes")
    readers = check_report.get("readers")
    if not isinstance(type_changed, list) or not isinstance(readers, Mapping):
        raise ReplacementReviewError("replacement check report is malformed")
    if behavior is None:
        behavior = []
    if not isinstance(behavior, list):
        raise ReplacementReviewError("replacement check report is malformed")
    touched = sorted(
        set(removed)
        | {
            str(item.get("name"))
            for item in type_changed
            if isinstance(item, Mapping) and isinstance(item.get("name"), str)
        }
        | {
            str(item.get("name"))
            for item in behavior
            if isinstance(item, Mapping) and isinstance(item.get("name"), str)
        }
    )

    def listed(names: Sequence[str]) -> str:
        return ", ".join(names) if names else "(none)"

    old_text = _text(old_rulespec, "old module")
    lines = [
        f"REPLACEMENT REVIEW ({CONTEXT_SCHEMA})",
        f"The candidate replaces the module that is on main at {rulespec_path}.",
        "Review the candidate against the source text exactly as a new module.",
        "In addition:",
        "- Each difference between the old rules and the candidate rules must be "
        "supported by the source text. A difference the source text does not "
        "support is a blocking finding.",
        "- A rule of the old module that another module reads, and that the "
        "candidate removes or gives another kind, entity, period, type or unit, "
        "is a blocking finding unless the source text no longer states it.",
        "- This last finding blocks also when you cannot give a case (rule A): "
        "name the rule and what changed.",
        "- The old module is context. It is not an authority on the law; the "
        "source text is.",
        "",
        DIFFERENCE_LINE,
        f"- kept names: {listed(preserved)}",
        f"- removed names: {listed(removed)}",
        f"- added names: {listed(added)}",
        "- type changes: "
        + (
            "(none)"
            if not type_changed
            else json.dumps(type_changed, sort_keys=True, ensure_ascii=True)
        ),
        "- behaviour changes: "
        + (
            "(none)"
            if not behavior
            else json.dumps(behavior, sort_keys=True, ensure_ascii=True)
        ),
    ]
    for name in touched:
        who = readers.get(name)
        if isinstance(who, list) and who:
            lines.append(f"- readers of {name}: {', '.join(str(x) for x in who)}")
    fence = _fence(old_text)
    lines += [
        "",
        f"Old module {rulespec_path} (sha256 {_sha(old_rulespec)}):",
        fence + "yaml",
        old_text.rstrip("\n"),
        fence,
    ]
    companion_path = companion_test_manifest_path(rulespec_path)
    if old_companion is None:
        lines += ["", f"Old companion test {companion_path}: none on main."]
    else:
        companion_text = _text(old_companion, "old companion test")
        fence = _fence(companion_text)
        lines += [
            "",
            f"Old companion test {companion_path} (sha256 {_sha(old_companion)}):",
            fence + "yaml",
            companion_text.rstrip("\n"),
            fence,
        ]
    context = "\n".join(lines) + "\n"
    if len(context) > MAX_CONTEXT_CHARS:
        raise ReplacementReviewError(
            f"replacement context has {len(context)} characters, over the bound "
            f"of {MAX_CONTEXT_CHARS}: no review (the old module is never cut)"
        )
    return context


def build_binding(
    *,
    rulespec_path: str,
    base_commit: str,
    old_rulespec: bytes,
    old_companion: bytes | None,
    new_rulespec: bytes,
    new_companion: bytes | None,
    check_report: Mapping[str, Any],
    behavior_change_record: Mapping[str, Any] | None,
    generator: Mapping[str, Any],
    review_record: Mapping[str, Any],
) -> dict[str, object]:
    """The binding of one replacement review; refuses when it would not bind.

    The returned binding always satisfies :func:`binding_problems` for the same
    inputs: a binding that its own verifier refuses is never written.
    """

    context = replacement_review_context(
        rulespec_path=rulespec_path,
        old_rulespec=old_rulespec,
        old_companion=old_companion,
        check_report=check_report,
    )
    binding: dict[str, object] = {
        "schema": BINDING_SCHEMA,
        "rulespec_path": rulespec_path,
        "base_commit": base_commit,
        "old": {
            "rulespec_sha256": _sha(old_rulespec),
            "companion_sha256": _sha(old_companion),
        },
        "new": {
            "rulespec_sha256": _sha(new_rulespec),
            "companion_sha256": _sha(new_companion),
        },
        "replacement_check_sha256": canonical_sha256(check_report),
        "behavior_change_record_sha256": (
            None
            if behavior_change_record is None
            else canonical_sha256(behavior_change_record)
        ),
        "generator_sha256": canonical_sha256(generator),
        "context_schema": CONTEXT_SCHEMA,
        "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "generalist_review_sha256": canonical_sha256(review_record),
    }
    problems = binding_problems(
        binding,
        rulespec_path=rulespec_path,
        base_commit=base_commit,
        old_rulespec=old_rulespec,
        old_companion=old_companion,
        new_rulespec=new_rulespec,
        new_companion=new_companion,
        check_report=check_report,
        behavior_change_record=behavior_change_record,
        generator=generator,
        review_record=review_record,
    )
    if problems:
        raise ReplacementReviewError("; ".join(problems))
    return binding


def _review_read_in_full(
    review_record: Mapping[str, Any], path: str, sha256: str | None
) -> bool:
    files = review_record.get("files")
    if not isinstance(files, list):
        return False
    entries = [
        item for item in files if isinstance(item, Mapping) and item.get("path") == path
    ]
    return (
        len(entries) == 1
        and entries[0].get("sha256") == sha256
        and entries[0].get("reviewed") is True
        and entries[0].get("complete") is True
    )


def binding_problems(
    binding: object,
    *,
    rulespec_path: str,
    base_commit: str,
    old_rulespec: bytes,
    old_companion: bytes | None,
    new_rulespec: bytes,
    new_companion: bytes | None,
    check_report: Mapping[str, Any],
    behavior_change_record: Mapping[str, Any] | None,
    generator: Mapping[str, Any],
    review_record: Mapping[str, Any],
) -> list[str]:
    """Every reason why ``binding`` does not admit this replacement review.

    Empty only when every field is exactly the value recomputed here from
    the bytes, the report, the record and the review that are about to be
    signed, the check passed for exactly these bytes, and the review passed
    and read the new primary and companion in full.
    """

    if not isinstance(binding, Mapping) or set(binding) != BINDING_FIELDS:
        return ["replacement review binding does not have exactly the v1 fields"]
    problems: list[str] = []
    if binding["schema"] != BINDING_SCHEMA:
        problems.append(f"replacement review binding schema is not {BINDING_SCHEMA}")
    if binding["rulespec_path"] != rulespec_path or not is_rulespec_module_path(
        rulespec_path
    ):
        problems.append("replacement review binding names another module path")
    if (
        not isinstance(base_commit, str)
        or _COMMIT.fullmatch(base_commit) is None
        or binding["base_commit"] != base_commit
    ):
        problems.append("replacement review binding names another base commit")
    for side, rulespec, companion in (
        ("old", old_rulespec, old_companion),
        ("new", new_rulespec, new_companion),
    ):
        pair = binding[side]
        if not isinstance(pair, Mapping) or set(pair) != PAIR_FIELDS:
            problems.append(f"replacement review binding {side} pair is malformed")
            continue
        if pair["rulespec_sha256"] != _sha(rulespec):
            problems.append(f"replacement review binding {side} module digest differs")
        if pair["companion_sha256"] != _sha(companion):
            problems.append(
                f"replacement review binding {side} companion digest differs"
            )
    if new_companion is None:
        problems.append("a replacement candidate has no companion test")
    if _sha(old_rulespec) == _sha(new_rulespec):
        problems.append("the candidate module is byte-equal to the old module")

    try:
        _same_path_report(check_report, rulespec_path)
    except ReplacementReviewError as exc:
        problems.append(str(exc))
    else:
        if check_report["old"].get("sha256") != _sha(old_rulespec) or check_report[
            "new"
        ][0].get("sha256") != _sha(new_rulespec):
            problems.append("replacement check report was made for other bytes")
        if check_report.get("passed") is not True:
            problems.append("replacement check did not pass")
    try:
        check_digest = canonical_sha256(check_report)
    except (TypeError, ValueError):
        check_digest = None
    if binding["replacement_check_sha256"] != check_digest:
        problems.append(
            "replacement review binding names another replacement check report"
        )
    try:
        record_digest = (
            None
            if behavior_change_record is None
            else canonical_sha256(behavior_change_record)
        )
    except (TypeError, ValueError):
        record_digest = "unreadable"
    if binding["behavior_change_record_sha256"] != record_digest:
        problems.append(
            "replacement review binding names another behaviour-change record"
        )

    if not isinstance(generator, Mapping) or not generator:
        problems.append("replacement review has no generator evidence")
    else:
        try:
            generator_digest = canonical_sha256(generator)
        except (TypeError, ValueError):
            generator_digest = None
        if binding["generator_sha256"] != generator_digest:
            problems.append("replacement review binding names another generator")

    if binding["context_schema"] != CONTEXT_SCHEMA:
        problems.append(f"replacement review context schema is not {CONTEXT_SCHEMA}")
    try:
        context = replacement_review_context(
            rulespec_path=rulespec_path,
            old_rulespec=old_rulespec,
            old_companion=old_companion,
            check_report=check_report,
        )
    except ReplacementReviewError as exc:
        problems.append(f"replacement review context cannot be rebuilt: {exc}")
    else:
        if (
            binding["context_sha256"]
            != hashlib.sha256(context.encode("utf-8")).hexdigest()
        ):
            problems.append("the reviewer saw another replacement context")

    if (
        not isinstance(review_record, Mapping)
        or review_record.get("schema") != GENERALIST_REVIEW_SCHEMA
    ):
        problems.append(f"embedded review is not a {GENERALIST_REVIEW_SCHEMA} record")
        return problems
    # The record must list exactly the files that are signed: the new module
    # and its companion, with their byte digests.
    signed_files = [(rulespec_path, _sha(new_rulespec))]
    if new_companion is not None:
        signed_files.append(
            (companion_test_manifest_path(rulespec_path), _sha(new_companion))
        )
    record_problems = [
        str(problem)
        for problem in generalist_review_record_issues(review_record, signed_files)
    ]
    if record_problems:
        problems.append(
            "embedded review record is not valid: " + "; ".join(record_problems)
        )
    try:
        review_digest = canonical_sha256(review_record)
    except (TypeError, ValueError):
        review_digest = None
    if binding["generalist_review_sha256"] != review_digest:
        problems.append("replacement review binding names another review record")
    if review_requirement_refusal(review_record) is not None:
        problems.append(
            f"the generalist review did not pass (status {review_record.get('status')})"
        )
    if not _review_read_in_full(review_record, rulespec_path, _sha(new_rulespec)):
        problems.append("the review did not read the new module in full at its path")
    if new_companion is not None and not _review_read_in_full(
        review_record, companion_test_manifest_path(rulespec_path), _sha(new_companion)
    ):
        problems.append(
            "the review did not read the new companion test in full at its path"
        )
    return problems


#: What the binding and the receipt of one manifest both state:
#: (name in a refusal, keys in the binding, keys in the receipt, may be null).
#: The two digests of the replacement-check report are not here: the receipt
#: digests it in another canonical form.
_RECEIPT_COMPARISONS = (
    ("module path", ("rulespec_path",), ("rulespec_path",), False),
    ("base commit", ("base_commit",), ("base_commit",), False),
    (
        "old module digest",
        ("old", "rulespec_sha256"),
        ("predecessor", "primary_sha256"),
        False,
    ),
    (
        "old companion digest",
        ("old", "companion_sha256"),
        ("predecessor", "companion_sha256"),
        True,
    ),
    (
        "new module digest",
        ("new", "rulespec_sha256"),
        ("candidate", "primary_sha256"),
        False,
    ),
    (
        "new companion digest",
        ("new", "companion_sha256"),
        ("candidate", "companion_sha256"),
        False,
    ),
    (
        "behaviour-change record",
        ("behavior_change_record_sha256",),
        ("replacement_check", "declared_changes_sha256"),
        True,
    ),
)


def receipt_problems(binding: Mapping[str, Any], receipt: object) -> list[str]:
    """Every value of ``binding`` that the receipt of its manifest contradicts.

    ``binding`` has exactly the binding fields; ``receipt`` is the
    ``reviewed_replacement`` field of the same signed manifest, not yet
    checked. A value that the receipt does not state is a difference: a missing
    field never equals a missing or a null one. The generator is compared by
    the digest of the receipt's ``generator``. The three digests that no field
    of the receipt can confirm must at least be digests, so a binding that
    names no review record, report or context refuses.
    """

    def stated(value: object, keys: tuple[str, ...]) -> tuple[bool, object]:
        for key in keys:
            if not isinstance(value, Mapping) or key not in value:
                return False, None
            value = value[key]
        return True, value

    problems: list[str] = []
    for side in ("old", "new"):
        if not isinstance(binding[side], Mapping) or set(binding[side]) != PAIR_FIELDS:
            problems.append(f"{side} pair is malformed")
    for name, own_keys, receipt_keys, nullable in _RECEIPT_COMPARISONS:
        has_own, own = stated(binding, own_keys)
        has_other, other = stated(receipt, receipt_keys)
        if (
            not (has_own and has_other)
            or not (isinstance(own, str) or (nullable and own is None))
            or type(own) is not type(other)
            or own != other
        ):
            problems.append(f"{name} differs from the receipt of its manifest")
    _found, generator = stated(receipt, ("generator",))
    try:
        generator_digest = (
            canonical_sha256(generator)
            if isinstance(generator, Mapping) and generator
            else None
        )
    except (TypeError, ValueError, RecursionError):
        generator_digest = None
    if generator_digest is None or binding["generator_sha256"] != generator_digest:
        problems.append("generator differs from the receipt of its manifest")
    if binding["context_schema"] != CONTEXT_SCHEMA:
        problems.append(f"context schema is not {CONTEXT_SCHEMA}")
    for key in (
        "replacement_check_sha256",
        "context_sha256",
        "generalist_review_sha256",
    ):
        if not isinstance(binding[key], str) or _SHA256.fullmatch(binding[key]) is None:
            problems.append(f"{key} is not a digest")
    return problems


def require_bound_replacement_review(binding: object, **inputs: Any) -> None:
    """Refuse unless ``binding`` admits this replacement review (see
    :func:`binding_problems`). Nothing is signed after a refusal."""

    problems = binding_problems(binding, **inputs)
    if problems:
        raise ReplacementReviewError(
            "reviewed replacement review does not bind: " + "; ".join(problems)
        )
