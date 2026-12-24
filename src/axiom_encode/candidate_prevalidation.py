"""``promote-reviewed-candidate --validate-only``: the signing validation, unsigned.

A promotion validates the candidate again, with the current encoder, after the
``production-signing`` approval and after the signing runtime is built. A
candidate that an older encoder accepted can then be refused by a newer check
(signing run 51489153685). This mode runs that same validation before the
approval, in the unprotected ``candidate_validation`` job.

It is a filter, not an admission. It calls the function that the promotion
calls (``cli._validate_reviewed_candidate_unit``: complete-source mode, the
same overlay, the two passes of a batch), but it reads no admission, opens no
signer and writes nothing. A pass is recorded nowhere and grants nothing: the
promotion validates the same bytes again before it signs.

Exit status: 0 the validator accepts every unit (or the unit is a composition,
which this mode does not judge); 1 the validator refuses a unit; 2 no verdict
(wrong inputs, a missing tool, a validator that did not finish).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

EXIT_ACCEPTED = 0
EXIT_REFUSED = 1
EXIT_NO_VERDICT = 2

REFUSED_ADVICE = "re-encode needed, no attempt spent"
NO_VERDICT_ADVICE = "no verdict on the candidate, no attempt spent"
MAX_CANDIDATE_BYTES = 10 * 1024 * 1024

# Options that only --validate-only reads. A signing promotion refuses them, so
# no caller can believe that they changed what the promotion trusts.
_VALIDATE_ONLY_OPTIONS = {
    "batch_unit": "--batch-unit",
    "corpus_release_public_key": "--corpus-release-public-key",
    "corpus_release_retired_public_key": "--corpus-release-retired-public-key",
    "apply_public_key": "--apply-public-key",
    "eval_public_key": "--eval-public-key",
}
# Options of the signing promotion that have no meaning without a signature.
_SIGNING_OPTIONS = {
    "replace": "--replace",
    "require_review": "--require-review",
    "review_record_file": "--review-record-file",
    "run_attempt": "--run-attempt",
    "require_review_record": "--require-review-record",
}


class CandidateRefused(Exception):
    """The current validator refuses one unit of the candidate."""

    def __init__(self, unit: str, issues: Sequence[str]):
        super().__init__(unit)
        self.unit = unit
        self.issues = tuple(issues)


def add_arguments(parser) -> None:
    """Add ``--validate-only`` and its options to the promotion parser."""

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Run only the validation that the promotion runs before it signs, "
            "with the public roots given below. Reads no admission, signs "
            "nothing, writes nothing. Exit 1: the validator refuses the "
            "candidate; exit 2: no verdict"
        ),
    )
    parser.add_argument(
        "--batch-unit",
        action="append",
        default=[],
        metavar="CITATION",
        help=(
            "With --validate-only, one unit of a multi-unit candidate; repeat "
            "it for every unit, --citation included"
        ),
    )
    parser.add_argument(
        "--corpus-release-public-key",
        default=None,
        help="With --validate-only (required), the corpus release public root",
    )
    parser.add_argument(
        "--corpus-release-retired-public-key",
        action="append",
        default=[],
        help="With --validate-only, a retired corpus release public root",
    )
    parser.add_argument(
        "--apply-public-key",
        default=None,
        help="With --validate-only, the apply-manifest public root",
    )
    parser.add_argument(
        "--eval-public-key",
        default=None,
        help="With --validate-only, the eval-evidence public root",
    )


def _given(args, options: dict[str, str]) -> list[str]:
    return [flag for name, flag in options.items() if getattr(args, name, None)]


def refuse_validate_only_options(args) -> None:
    """Refuse a signing promotion that was given an option of this mode."""

    given = _given(args, _VALIDATE_ONLY_OPTIONS)
    if given:
        raise ValueError(
            f"promote-reviewed-candidate: {', '.join(given)} requires --validate-only"
        )


def _refuse_protected_runtime() -> None:
    """Refuse the signing runtime: this mode brings its own public roots.

    CI alone is no reason to refuse. This mode exists for an unprotected
    Actions job, which has no broker and no trusted runtime.
    """

    from . import signing_broker

    if (
        getattr(signing_broker, "_active_broker", None) is not None
        or getattr(signing_broker, "_trusted_subprocess_base_environment", None)
        is not None
        or os.environ.get("AXIOM_ENCODE_TRUSTED_RUNTIME") == "1"
    ):
        raise ValueError(
            "--validate-only cannot run under an attached signing broker or the "
            "trusted signing runtime"
        )


def issue_check_ids(issues: Sequence[object]) -> list[str]:
    """The distinct registered check ids of the issues, in order."""

    from .checks import get_check

    return list(
        dict.fromkeys(
            check
            for check in (getattr(issue, "check", None) for issue in issues)
            if isinstance(check, str) and get_check(check) is not None
        )
    )


def _one_line(value: object, limit: int = 2000) -> str:
    """One printable line: candidate text never starts a line of the log."""

    text = " ".join(re.sub(r"[^\x20-\x7e\u00a0-\uffff]+", " ", str(value)).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def cmd_validate_reviewed_candidate(args) -> int:
    """Validate every unit as the promotion would; report and return a status."""

    try:
        accepted = _validate(args)
    except CandidateRefused as refusal:
        ids = issue_check_ids(refusal.issues)
        named = (
            "check " + ", ".join(ids)
            if ids
            else "a check without an id (read the message)"
        )
        _report(
            "Current validator refuses the candidate",
            f"candidate-validation: REFUSED {refusal.unit}: {named}. "
            f"{REFUSED_ADVICE}. Nothing was approved or signed.",
        )
        for issue in refusal.issues:
            print(f"  - {_one_line(issue)}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception as exc:
        # Every other failure, also an unexpected one: status 1 must mean
        # that the validator refused the candidate, and nothing else.
        _report(
            "Candidate validation gave no verdict",
            f"candidate-validation: ERROR: {NO_VERDICT_ADVICE}. Read the "
            "cause below and correct it before another dispatch.",
        )
        print(f"  - {type(exc).__name__}: {_one_line(exc)}", file=sys.stderr)
        return EXIT_NO_VERDICT
    for line in accepted:
        print(f"candidate-validation: {line}")
    return EXIT_ACCEPTED


def _report(title: str, message: str) -> None:
    print(message, file=sys.stderr)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::error title={title}::{message}")


def _validate(args) -> list[str]:
    from . import cli
    from .toolchain import local_corpus_release_verification

    signing = _given(args, _SIGNING_OPTIONS)
    if signing:
        raise ValueError(f"--validate-only cannot be used with {', '.join(signing)}")
    _refuse_protected_runtime()
    if not args.corpus_release_public_key:
        raise ValueError("--validate-only requires --corpus-release-public-key")
    with local_corpus_release_verification(
        args.corpus_release_public_key,
        retired_public_keys=tuple(args.corpus_release_retired_public_key or ()),
        apply_public_key=args.apply_public_key,
        eval_public_key=args.eval_public_key,
    ):
        return _validate_units(args, cli)


def _unit_targets(args) -> list[tuple[str, str]]:
    """``(citation, path)`` of every unit, in the admission's order (by path)."""

    from .prepare_signed_backfill import citation_rulespec_path

    citation, path = str(args.citation), str(args.rulespec_path)
    batch = [str(unit) for unit in args.batch_unit or ()]
    if batch and (citation not in batch or len(set(batch)) != len(batch)):
        raise ValueError(
            "--batch-unit must name every unit once, the --citation unit included"
        )
    if str(citation_rulespec_path(citation)) != path:
        raise ValueError(
            "reviewed candidate path does not match the citation's canonical path"
        )
    return sorted(
        ((unit, str(citation_rulespec_path(unit))) for unit in batch or [citation]),
        key=lambda target: target[1],
    )


def _validate_units(args, cli) -> list[str]:
    repo_path = cli._resolve_canonical_rulespec_checkout(
        args.repo, label="RuleSpec checkout"
    )
    axiom_rules_path = cli._resolve_explicit_existing_directory(
        args.axiom_rules_path, label="Axiom rules engine"
    )
    axiom_compose_path = cli._resolve_optional_axiom_compose_path(
        args.axiom_compose_path
    )
    corpus_path = cli._resolve_explicit_existing_directory(
        args.corpus_path, label="Axiom Corpus"
    )
    dependency_roots = cli._normalize_rulespec_dependency_roots(
        cli._rulespec_dependency_roots_from_args(args)
    )
    _require_exact_clean_head(repo_path, str(args.reviewed_rulespec_ref))

    units: list[dict[str, object]] = []
    for citation, path in _unit_targets(args):
        relative = Path(path)
        if not cli._is_protected_rulespec_yaml_path(
            relative, roots=tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))
        ):
            raise ValueError(f"{path} is not a protected RuleSpec module")
        manifest = repo_path / cli._applied_encoding_manifest_path(relative)
        if manifest.exists() or manifest.is_symlink():
            raise ValueError(f"{path} already has an apply manifest")
        companion = cli._rulespec_test_path(relative)
        units.append(
            {
                "label": f"unit {citation} ({path})",
                "citation": citation,
                "rulespec_relative": relative,
                "companion_relative": companion,
                "before": {
                    member: _head_bytes(repo_path, member)
                    for member in (relative, companion)
                },
            }
        )
    if args.batch_unit:
        import_issue = cli._promotion_batch_import_issue(
            repo_path,
            {
                unit["rulespec_relative"]: unit["before"][unit["rulespec_relative"]]
                for unit in units
            },
            rulespec_dependency_roots=dependency_roots,
        )
        if import_issue:
            raise ValueError(import_issue)

    accepted: list[str] = []
    with cli._authoritative_rulespec_dependency_scope(dependency_roots):
        release = cli.load_rulespec_local_corpus_release(repo_path, corpus_path)
        for unit in units:
            label = unit["label"]
            primary = unit["before"][unit["rulespec_relative"]]
            if axiom_compose_path is None and _is_composition(cli, primary):
                accepted.append(
                    f"NOT JUDGED {label}: a composition module needs axiom-compose, "
                    "which only the signing job builds; that job validates it."
                )
                continue
            refusal = cli.zero_rule_admission_refusal(primary)
            if refusal is not None:
                raise CandidateRefused(label, (refusal,))
            try:
                cli._validate_reviewed_candidate_unit(
                    repo_path=repo_path,
                    citation=unit["citation"],
                    rulespec_relative=unit["rulespec_relative"],
                    companion_relative=unit["companion_relative"],
                    before=unit["before"],
                    local_corpus_release=release,
                    axiom_rules_path=axiom_rules_path,
                    axiom_compose_path=axiom_compose_path,
                    dependency_roots=dependency_roots,
                    isolate_from=cli._promotion_batch_isolated_paths(units, unit),
                )
            except RuntimeError as exc:
                issues = getattr(exc, "validation_issues", None)
                if issues is None or _says_nothing_about_the_candidate(
                    issues, unjudged=getattr(exc, "validation_unjudged", False)
                ):
                    raise RuntimeError(f"{label}: {exc}") from exc
                raise CandidateRefused(label, issues) from exc
            accepted.append(
                f"PASS {label}. The signing job validates the same bytes again."
            )
    return accepted


def _says_nothing_about_the_candidate(
    issues: Sequence[object], *, unjudged: bool = False
) -> bool:
    """Whether every issue is a failure of the tools, not a finding.

    The registry's ``cause`` decides: an engine that crashed (``infra``) or a
    validation that could not be bound, for example by an encoder checkout
    with local changes (``validator``), is no verdict on the candidate. An
    issue without a check id counts as a finding, unless the validation says
    that a validator did not finish (``unjudged``): a timeout or a crash is
    reported as such a plain text. A named finding always decides.
    """

    from .checks import get_check

    checks = [get_check(str(getattr(issue, "check", None))) for issue in issues]
    return bool(checks) and all(
        unjudged if check is None else check.cause in {"infra", "validator"}
        for check in checks
    )


def _is_composition(cli, primary: bytes) -> bool:
    try:
        payload = cli._safe_load_unique_keys(primary.decode("utf-8"))
    except Exception:
        return False  # The validator reports a module that cannot be read.
    module = payload.get("module") if isinstance(payload, dict) else None
    return isinstance(module, dict) and module.get("kind") == "composition"


def _require_exact_clean_head(repo_path: Path, ref: str) -> None:
    git = ["git", "-C", str(repo_path)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != ref:
        raise ValueError("reviewed candidate checkout does not match its exact ref")
    status = subprocess.check_output(
        [
            *git,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--ignored=matching",
        ],
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )
    if status:
        raise ValueError("reviewed candidate validation requires a clean checkout")


def _head_bytes(repo_path: Path, relative: Path) -> bytes:
    from .corpus_resolver import UnsafeCorpusPathError, read_bounded_regular_file

    try:
        raw = read_bounded_regular_file(
            repo_path,
            repo_path / relative,
            label="reviewed candidate file",
            max_bytes=MAX_CANDIDATE_BYTES,
        )
        tracked = subprocess.check_output(
            ["git", "-C", str(repo_path), "show", f"HEAD:{relative.as_posix()}"]
        )
    except (OSError, subprocess.CalledProcessError, UnsafeCorpusPathError) as exc:
        raise ValueError(
            f"{relative.as_posix()} must be a regular file tracked at HEAD"
        ) from exc
    if raw != tracked:
        raise ValueError(f"{relative.as_posix()} differs from the reviewed HEAD")
    return raw
