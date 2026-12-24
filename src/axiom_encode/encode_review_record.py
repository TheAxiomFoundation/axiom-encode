"""The candidate review record that a plain ``encode`` run leaves (#2319).

``encode --write-candidate-review-record FILE`` keeps the generalist review
that the encode itself made of a clean candidate, in the form of
``review-record create`` (``candidate_review_record``). A second reviewer call
for the same bytes is then not needed.

Nothing here calls a model or builds a prompt. The input is the result object
of the reviewer call that already ran: its verdict, its findings, its raw
output, its calls, and the digests of the files it read. The record is made by
``build_candidate_review_record`` and is kept only when
``require_passed_unit_records``, the check of the signing side, admits it for
the bytes that the run left on disk.

``reviewed.commit`` is null: at review time the candidate is in no commit. The
two file hashes bind the review (docs/reviewed-pr-promotion.md, "Review
record").
"""

from __future__ import annotations

import getpass
import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable, Sequence

from axiom_encode import __version__
from axiom_encode.candidate_review_record import (
    ReviewRecordError,
    build_candidate_review_record,
    canonical_json,
    load_record_file_text,
    require_passed_unit_records,
    review_calls,
)
from axiom_encode.corpus_resolver import (
    read_bounded_regular_file,
    require_canonical_corpus_citation_path,
)

OPTION = "--write-candidate-review-record"

# A path below a directory that belongs to one machine or one person.
_LOCAL_PATH = re.compile(r"(?<![\w.])/(?:Users|Volumes|home|root|private|tmp|var)/\S")
# With a top-level domain of letters: ``package@1.2.3`` is a version.
_EMAIL = re.compile(r"[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}(?![\w-])")


def requested_record_file(args: Any) -> Path | None:
    """The file that this encode was asked to write, or ``None``."""

    value = getattr(args, "write_candidate_review_record", None)
    return Path(value) if isinstance(value, (str, Path)) else None


def check_encode_review_record_request(args: Any) -> None:
    """Refuse a request that cannot give a record, before any model call.

    For a valid request, keep the commit of the encoder that starts the run:
    the checkout can move on while the run is on its way.
    """

    target = requested_record_file(args)
    if target is None:
        return
    if getattr(args, "apply", False) is True:
        raise ValueError(
            f"encode {OPTION} cannot be used with --apply: --apply rewrites the "
            "candidate after its review and keeps its own review record"
        )
    if getattr(args, "skip_reviewers", False) is True:
        raise ValueError(f"encode {OPTION} cannot be used with --skip-reviewers")
    if (
        getattr(args, "replace_rulespec_path", None) is not None
        or getattr(args, "replacement_trial", False) is True
    ):
        raise ValueError(
            f"encode {OPTION} cannot be used for a replacement; use review-record "
            "create --replacement-base"
        )
    try:
        _check_target(target, Path(args.policy_repo_path))
    except ReviewRecordError as exc:
        raise ValueError(f"encode {OPTION}: {exc}") from exc

    from axiom_encode import cli

    args.review_record_encoder_commit = cli._review_record_encoder_commit()


def _texts(value: object) -> Iterable[str]:
    """Every text in a JSON value, as it reads before it is escaped."""

    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _texts(item)


def _local_detail(texts: Iterable[str], local_paths: Iterable[Path]) -> str | None:
    """Name the kind of machine or personal detail in ``texts``, if any.

    The login name counts only in a path or before an ``@``: a name such as
    "max" is also an ordinary word.
    """

    try:
        login = re.escape(getpass.getuser())
    except (ImportError, KeyError, OSError):
        login = ""
    name = re.compile(
        rf"(?<![\w.])[~/](?:[\w.+-]+/)*{login}(?!\w)|(?<!\w){login}@\w", re.IGNORECASE
    )
    paths = [str(path) for path in local_paths if len(path.parts) > 1]
    for text in texts:
        if _LOCAL_PATH.search(text) or any(path in text for path in paths):
            return "a machine-local path"
        if _EMAIL.search(text):
            return "an e-mail address"
        if login and name.search(text):
            return "the login name"
    return None


def encode_review_record_text(
    *,
    citation: str,
    rulespec_path: str,
    rulespec: bytes,
    companion: bytes,
    review: Any,
    generalist_review: Mapping[str, object],
    encoder_version: str,
    encoder_commit: str | None,
    run_id: str,
    attempt: int,
    local_paths: Iterable[Path] = (),
) -> str:
    """The record file of one reviewed clean candidate, or a refusal.

    ``rulespec`` and ``companion`` are the bytes that the run left on disk,
    ``review`` is the reviewer's result and ``generalist_review`` its v2
    record. Raises ``ReviewRecordError`` when no passing record can be made.
    """

    record = build_candidate_review_record(
        citation=citation,
        rulespec_path=rulespec_path,
        rulespec=rulespec,
        companion=companion,
        reviewed_commit=None,
        encoder_version=encoder_version,
        encoder_commit=encoder_commit,
        generalist_review=generalist_review,
        issues=review.issues,
        calls=review_calls(
            review.details,
            passed=review.passed,
            score=review.score,
            prompt_sha256=review.prompt_sha256,
        ),
        raw_output=review.raw_output,
        run_id=run_id,
        attempt=attempt,
    )
    text = canonical_json(record) + "\n"
    digests = [hashlib.sha256(raw).hexdigest() for raw in (rulespec, companion)]
    # The check of the signing side, on the file as it will be read back.
    require_passed_unit_records(
        [load_record_file_text(text)],
        [(citation, rulespec_path, *digests)],
        encoder_version=encoder_version,
    )
    # The v2 record binds by content digest, so it also admits other bytes with
    # the same loaded value. This record states the bytes "as reviewed": they
    # must be exactly the bytes that the reviewer call read.
    evidence = review.details.get("review_evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    if digests != [
        evidence.get("reviewed_rulespec_sha256"),
        evidence.get("reviewed_test_sha256"),
    ]:
        raise ReviewRecordError(
            "the module or its companion test changed after the review"
        )
    detail = _local_detail(_texts(record), local_paths)
    if detail is not None:
        raise ReviewRecordError(f"the reviewer's findings hold {detail}")
    return text


def _raw_target(target: Path) -> Path:
    return target.with_name(target.name + ".raw.txt")


def _check_target(target: Path, checkout: Path) -> None:
    """Refuse a file that ``review-record create`` would refuse too."""

    for path in (target, _raw_target(target)):
        if os.path.lexists(path):
            raise ReviewRecordError(f"the file already exists: {path.name}")
    if not target.parent.is_dir():
        raise ReviewRecordError("the directory of the record file does not exist")
    if checkout.resolve() in (target.parent.resolve() / target.name).parents:
        raise ReviewRecordError("the record file must be outside the RuleSpec checkout")


def write_record_files(
    target: Path, text: str, raw_output: object, *, checkout: Path
) -> None:
    """Write the record and, beside it, the raw reviewer output.

    The same two files as ``review-record create``: an existing file is never
    replaced, and the RuleSpec checkout is never written. A record is never
    left in part or without its raw output. The target is checked again: the
    check of the request is from the start of the run.
    """

    _check_target(target, checkout)
    contents = {target: text}
    if isinstance(raw_output, str):
        contents = {_raw_target(target): raw_output, target: text}
    created: list[Path] = []
    try:
        for path, content in contents.items():
            with open(path, "x", encoding="utf-8") as handle:
                created.append(path)
                handle.write(content)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def write_encode_review_record(
    args: Any,
    target: Path,
    result: Any,
    outcome: Mapping[str, object],
    *,
    run_id: str,
    earlier_results: Sequence[object],
) -> None:
    """Write the review record of the final candidate, or say why there is none.

    ``earlier_results`` are the results of the earlier tries of this run. Prints
    one line in each case. It never raises and never changes the result of the
    encode.
    """

    from axiom_encode.harness.evals import (
        GENERALIST_REVIEW_COUNT_ATTR,
        GENERALIST_REVIEW_RESULT_ATTR,
    )

    try:
        if (
            outcome.get("final_success") is not True
            or outcome.get("status") != "standalone_validated"
        ):
            raise ReviewRecordError(
                f"the candidate is not clean ({outcome.get('status')})"
            )
        review = getattr(result.metrics, GENERALIST_REVIEW_RESULT_ATTR, None)
        if review is None:
            raise ReviewRecordError("no reviewer ran on the final candidate")
        # Which review of the unit in this run, counted from 1.
        attempt = sum(
            getattr(getattr(item, "metrics", None), GENERALIST_REVIEW_COUNT_ATTR, 0)
            for item in (*earlier_results, result)
        )
        text = _final_candidate_record_text(
            args, result, review, run_id=run_id, attempt=attempt
        )
        write_record_files(
            target, text, review.raw_output, checkout=Path(args.policy_repo_path)
        )
    except Exception as exc:  # noqa: BLE001 - never changes the encode's result
        reason = (
            str(exc)
            if isinstance(exc, ReviewRecordError)
            else f"{type(exc).__name__}: {exc}"
        )
        print("  candidate_review_record=not_written:" + " ".join(reason.split()))
    else:
        print(f"  candidate_review_record=written:{target}")


def _final_candidate_record_text(
    args: Any, result: Any, review: Any, *, run_id: str, attempt: int
) -> str:
    """The record of the encode's own review, for the bytes now on disk."""

    # Lazy: ``cli`` imports this module.
    from axiom_encode import cli
    from axiom_encode.prepare_signed_backfill import citation_rulespec_path

    citation = require_canonical_corpus_citation_path(str(result.citation))
    relative = Path(citation_rulespec_path(citation))
    generated = cli._relative_generated_output_path(result, output_root=args.output)
    if generated != Path(*relative.parts[1:]):
        raise ReviewRecordError(
            f"the candidate is not at the RuleSpec path of {citation}"
        )
    root = Path(args.output).resolve() / result.runner
    files = {
        relative.parts[0] / member: read_bounded_regular_file(
            root, root / member, label="candidate file", max_bytes=10 * 1024 * 1024
        )
        for member in (generated, cli._rulespec_test_path(generated))
    }
    rulespec, companion = files.values()
    refusal = cli.zero_rule_admission_refusal(rulespec)
    if refusal is not None:
        # As in review-record create: a module with zero rules never lands.
        raise ReviewRecordError(refusal)
    roots = (
        Path.home(),
        args.output,
        args.policy_repo_path,
        args.corpus_path,
        args.axiom_rules_path,
    )
    return encode_review_record_text(
        citation=citation,
        rulespec_path=relative.as_posix(),
        rulespec=rulespec,
        companion=companion,
        review=review,
        generalist_review=cli._reviewed_unit_record(review, files, relative),
        encoder_version=__version__,
        encoder_commit=getattr(args, "review_record_encoder_commit", None),
        run_id=f"local:{run_id}",
        attempt=attempt,
        local_paths=[
            path
            for value in roots
            for path in (Path(value), Path(value).resolve())
            if path.is_absolute()
        ],
    )
