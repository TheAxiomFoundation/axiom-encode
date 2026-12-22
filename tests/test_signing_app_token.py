"""Repository tokens of the signing workflows: App path and legacy path.

The variable AXIOM_SIGNING_APP_CLIENT_ID switches each repository step from the
personal AXIOM_REPO_TOKEN to a token minted by the signing GitHub App. These
tests evaluate every token expression with GitHub's `&&`/`||` semantics:

- App path (variable set): no step resolves to the personal token, also when a
  mint output is empty; each mint is scoped to one repository and the minimum
  permissions of its step.
- Legacy path (variable not set): each step resolves to the value it had
  before the switch existed, and every mint step is skipped.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"

SWITCH = "vars.AXIOM_SIGNING_APP_CLIENT_ID"
APP_KEY = "secrets.AXIOM_SIGNING_APP_KEY"
MINT_ACTION = "actions/create-github-app-token@"
PERSONAL = "AXIOM_REPO_TOKEN"

TODAY_FALLBACK = "${{ secrets.AXIOM_REPO_TOKEN || secrets.GITHUB_TOKEN }}"
TODAY_PERSONAL = "${{ secrets.AXIOM_REPO_TOKEN }}"

COUNTRY_REPOSITORY = "rulespec-${{ inputs.country }}"
LANE = (
    "inputs.open_pr && steps.retired_source_metadata_request.outputs.enabled != 'true'"
)
RETIRED = (
    "inputs.open_pr && steps.retired_source_metadata_request.outputs.enabled == 'true'"
)

# consumer step -> (field, value before the switch, mint id, repository,
# permissions, mint condition besides the switch)
ENCODE_CONSUMERS: dict[str, tuple[str, str, str, str, dict[str, str], str | None]] = {
    "Checkout canonical RuleSpec country": (
        "token",
        TODAY_FALLBACK,
        "app_token_rulespec_checkout",
        COUNTRY_REPOSITORY,
        {"contents": "read"},
        None,
    ),
    "Checkout axiom-corpus": (
        "token",
        TODAY_FALLBACK,
        "app_token_corpus_checkout",
        "axiom-corpus",
        {"contents": "read"},
        None,
    ),
    "Checkout axiom-rules-engine": (
        "token",
        TODAY_FALLBACK,
        "app_token_rules_engine_checkout",
        "axiom-rules-engine",
        {"contents": "read"},
        None,
    ),
    "Checkout RuleSpec-pinned axiom-compose": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_compose_checkout",
        "axiom-compose",
        {"contents": "read"},
        "steps.axiom_compose_request.outputs.ref != ''",
    ),
    "Fetch RuleSpec-pinned program engine": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_program_engine_fetch",
        "axiom-rules-engine",
        {"contents": "read"},
        "steps.program_engine_request.outputs.enabled == 'true'",
    ),
    "Download corpus export metadata": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_corpus_export_metadata",
        "axiom-corpus",
        {"actions": "read"},
        "steps.corpus_artifact_transport.outputs.run_id != ''",
    ),
    "Download authenticated corpus export archive": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_corpus_export_archive",
        "axiom-corpus",
        {"actions": "read"},
        "steps.corpus_artifact_transport.outputs.run_id != ''",
    ),
    "Download authenticated provision export metadata": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_provision_export_metadata",
        "axiom-corpus",
        {"actions": "read"},
        None,
    ),
    "Download authenticated provision export archives": (
        "GH_TOKEN",
        TODAY_FALLBACK,
        "app_token_provision_export_archives",
        "axiom-corpus",
        {"actions": "read"},
        None,
    ),
    "Verify reviewed lane pull request base": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_verify_lane_base",
        COUNTRY_REPOSITORY,
        {"contents": "read"},
        LANE,
    ),
    "Push lane branch and open draft pull request": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_publish_lane",
        COUNTRY_REPOSITORY,
        {"contents": "write", "pull-requests": "write"},
        LANE,
    ),
    "Check retired source metadata publication token": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_check_retired_publication",
        COUNTRY_REPOSITORY,
        {"contents": "read"},
        RETIRED,
    ),
    "Verify retired source metadata pull request base": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_verify_retired_base",
        COUNTRY_REPOSITORY,
        {"contents": "read"},
        RETIRED,
    ),
    "Push retired source metadata migration branch and open draft pull request": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_publish_retired",
        COUNTRY_REPOSITORY,
        {"contents": "write", "pull-requests": "write"},
        RETIRED,
    ),
}

FINALIZE_CONSUMERS: dict[str, tuple[str, str, str, str, dict[str, str], str | None]] = {
    "Open reviewed queue activation pull request": (
        "GH_TOKEN",
        TODAY_PERSONAL,
        "app_token_activation_pull_request",
        "${{ github.event.repository.name }}",
        {"pull-requests": "write"},
        None,
    ),
}

# The base check follows the live authorization recheck directly
# (tests/test_targeted_repo_token_boundary.py), so its mint comes before the
# recheck. Every other mint comes directly before its consumer.
MINT_PLACEMENT = {
    "Verify reviewed lane pull request base": (
        "Recheck live reviewed PR authorization before publication"
    ),
}


def switched_token(today: str, mint_id: str) -> str:
    """The switched form of a token expression that was ``today``."""
    inner = today.removeprefix("${{ ").removesuffix(" }}")
    if " || " in inner:
        inner = f"({inner})"
    return (
        f"${{{{ ({SWITCH} == '' && {inner}) || ({SWITCH} != '' && "
        f"steps.{mint_id}.outputs.token) || '' }}}}"
    )


# --- A small evaluator for the expression grammar these steps use ----------

_TOKEN = re.compile(
    r"\s*(?:(?P<op>&&|\|\||==|!=|\(|\))|(?P<str>'[^']*')"
    r"|(?P<ref>[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*))"
)


class UnsupportedExpression(AssertionError):
    pass


def _lex(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    source = source.rstrip()
    while position < len(source):
        match = _TOKEN.match(source, position)
        if match is None or match.end() == position:
            raise UnsupportedExpression(f"unsupported syntax at {source[position:]!r}")
        position = match.end()
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match[kind]))
    return tokens


def _truthy(value: Any) -> bool:
    return value not in (None, "", False, 0)


def _loose_equal(left: Any, right: Any) -> bool:
    # GitHub compares a null with a string by coercing both to numbers: an
    # unset variable equals ''. Only strings and nulls occur here.
    left = "" if left is None else left
    right = "" if right is None else right
    if not isinstance(left, str) or not isinstance(right, str):
        raise UnsupportedExpression("comparison of a non-string")
    return left == right


def evaluate(expression: str, context: dict[str, Any]) -> Any:
    """Evaluate ``${{ ... }}`` with GitHub's operator semantics.

    `a && b` is `a` when `a` is falsy, else `b`; `a || b` is `a` when `a` is
    truthy, else `b`. A reference missing from ``context`` is null. Any other
    syntax (functions, indexing, `!`, literals other than '') is refused.
    """
    match = re.fullmatch(r"\$\{\{(.*)\}\}", expression.strip(), flags=re.S)
    if match is None:
        raise UnsupportedExpression(f"not one expression: {expression!r}")
    tokens = _lex(match[1])
    # Context names are case-insensitive in Actions.
    values = {name.lower(): value for name, value in context.items()}
    index = 0

    def peek() -> tuple[str, str] | None:
        return tokens[index] if index < len(tokens) else None

    def take() -> tuple[str, str]:
        nonlocal index
        if index >= len(tokens):
            raise UnsupportedExpression("unexpected end")
        index += 1
        return tokens[index - 1]

    def primary() -> Any:
        kind, value = take()
        if (kind, value) == ("op", "("):
            result = disjunction()
            if take() != ("op", ")"):
                raise UnsupportedExpression("missing )")
            return result
        if kind == "str":
            return value[1:-1]
        if kind == "ref":
            return values.get(value.lower())
        raise UnsupportedExpression(f"unexpected {value!r}")

    def comparison() -> Any:
        left = primary()
        if peek() in {("op", "=="), ("op", "!=")}:
            _, operator = take()
            right = primary()
            equal = _loose_equal(left, right)
            return equal if operator == "==" else not equal
        return left

    def conjunction() -> Any:
        left = comparison()
        while peek() == ("op", "&&"):
            take()
            right = comparison()
            left = right if _truthy(left) else left
        return left

    def disjunction() -> Any:
        left = conjunction()
        while peek() == ("op", "||"):
            take()
            right = conjunction()
            left = left if _truthy(left) else right
        return left

    result = disjunction()
    if peek() is not None:
        raise UnsupportedExpression(f"trailing {peek()!r}")
    return result


def as_input(value: Any) -> str:
    """How Actions writes an expression result into env or `with`."""
    if value is None:
        return ""
    if value is True:
        return "true"
    if value is False:
        return "false"
    return str(value)


PAT = "personal-token"
GITHUB = "workflow-token"
APP = "app-token"


def contexts(*, app: bool, mint_ids: set[str], mint_output: str | None) -> list[dict]:
    """All relevant states of one path: personal secret set or empty."""
    result = []
    switch_values = ["client-id"] if app else [None, ""]
    for switch in switch_values:
        for personal in (PAT, ""):
            context: dict[str, Any] = {
                SWITCH: switch,
                "secrets.AXIOM_REPO_TOKEN": personal,
                "secrets.GITHUB_TOKEN": GITHUB,
            }
            for mint_id in mint_ids:
                context[f"steps.{mint_id}.outputs.token"] = mint_output
            result.append(context)
    return result


# --- Workflow access ----------------------------------------------------------


def _steps(workflow: str, job: str) -> list[dict]:
    loaded = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    return loaded["jobs"][job]["steps"]


SIGNING_JOBS = [
    ("targeted-signed-reencode.yml", "encode", ENCODE_CONSUMERS),
    ("finalize-signed-snap-queue.yml", "finalize", FINALIZE_CONSUMERS),
]


def _expressions(step: dict) -> list[tuple[str, str]]:
    found = []
    for section in ("env", "with"):
        for key, value in (step.get(section) or {}).items():
            if isinstance(value, str) and "${{" in value:
                found.append((f"{section}.{key}", value))
    return found


def _version_bump_pin() -> str:
    for step in _steps("encoder-version-bump.yml", "bump"):
        if str(step.get("uses", "")).startswith(MINT_ACTION):
            return step["uses"]
    raise AssertionError("encoder-version-bump.yml has no App token step")


# --- Checks, as functions so the known-bad cases can call them ---------------


def _first_personal_resolution(expression: str, mint_ids: set[str]) -> str:
    for mint_output in (APP, "", None):
        for context in contexts(app=True, mint_ids=mint_ids, mint_output=mint_output):
            try:
                value = as_input(evaluate(expression, context))
            except UnsupportedExpression as error:
                return str(error)
            if value == PAT:
                return f"personal token with mint output {mint_output!r}"
    return ""


def personal_token_on_app_path(steps: list[dict]) -> list[str]:
    """Each expression that can resolve to the personal token on the App path.

    An expression that names the personal token in a form the evaluator does
    not support counts as a finding: it cannot be proven safe.
    """
    mint_ids = {step["id"] for step in steps if "id" in step}
    findings = []
    for step in steps:
        for where, expression in _expressions(step):
            if PERSONAL not in expression.upper():
                continue
            finding = _first_personal_resolution(expression, mint_ids)
            if finding:
                findings.append(f"{step.get('name')} {where}: {finding}")
    return sorted(set(findings))


def normalized_expressions(step: dict) -> list[str]:
    """The step's `${{ }}` expressions, in one spelling.

    Context names are case-insensitive and `steps['x']` is `steps.x`, so
    both are folded before any text check.
    """
    found = []
    for expression in re.findall(r"\$\{\{(.*?)\}\}", str(step), flags=re.S):
        text = expression.lower()
        text = re.sub(r"\[\s*['\"]([^'\"]+)['\"]\s*\]", r".\1", text)
        text = re.sub(r"\s*\.\s*", ".", text)
        found.append(text)
    return found


def may_read_step_output(step: dict, mint_id: str) -> bool:
    """Whether the step can read an output of step ``mint_id``.

    A use of the whole `steps` object (`toJSON(steps)`, `steps.*`, a computed
    index) can read every output, so it counts too.
    """
    for text in normalized_expressions(step):
        if f"steps.{mint_id.lower()}." in text:
            return True
        if re.search(r"\bsteps\b(?!\.[a-z_][a-z0-9_-]*)", text):
            return True
    return False


def mint_step_problems(
    mint: dict, consumer: dict, spec: tuple, steps: list[dict]
) -> list[str]:
    field, _today, mint_id, repository, permissions, condition = spec
    problems = []
    if mint.get("id") != mint_id:
        problems.append(f"id {mint.get('id')!r} != {mint_id!r}")
    if mint.get("uses") != _version_bump_pin():
        problems.append(f"action {mint.get('uses')!r} is not the bump pin")
    expected_if = (
        f"${{{{ {SWITCH} != '' && ({condition}) }}}}"
        if condition
        else f"${{{{ {SWITCH} != '' }}}}"
    )
    if mint.get("if") != expected_if:
        problems.append(f"if {mint.get('if')!r} != {expected_if!r}")
    expected_with = {
        "client-id": f"${{{{ {SWITCH} }}}}",
        "private-key": f"${{{{ {APP_KEY} }}}}",
        "owner": "${{ github.repository_owner }}",
        "repositories": repository,
        **{f"permission-{name}": level for name, level in permissions.items()},
    }
    if mint.get("with") != expected_with:
        problems.append(f"with {mint.get('with')!r} != {expected_with!r}")
    if set(mint) - {"name", "id", "if", "uses", "with"}:
        problems.append(
            f"extra keys {sorted(set(mint) - {'name', 'id', 'if', 'uses', 'with'})}"
        )
    references = [
        step.get("name")
        for step in steps
        if step is not mint and may_read_step_output(step, mint_id)
    ]
    if references != [consumer.get("name")]:
        problems.append(f"token of {mint_id} is read by {references}")
    return problems


# --- Tests ----------------------------------------------------------------------


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_the_personal_token_is_named_only_by_the_switched_consumers(
    workflow: str, job: str, consumers: dict
) -> None:
    steps = _steps(workflow, job)
    named = {step.get("name") for step in steps if PERSONAL in str(step).upper()}
    assert named == set(consumers)
    # No indirection through env: the job and workflow env name neither
    # token, so a step cannot reach one through `env.`.
    loaded = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
    # Job outputs cannot carry a minted token to another job.
    outputs = {"outputs": loaded["jobs"][job].get("outputs") or {}}
    for _field, _today, mint_id, *_rest in consumers.values():
        assert not may_read_step_output(outputs, mint_id), mint_id
    for scope in (loaded.get("env") or {}, loaded["jobs"][job].get("env") or {}):
        text = str(scope).lower()
        assert PERSONAL.lower() not in text
        assert "outputs.token" not in text
        assert "axiom_signing_app_key" not in text
    for step in steps:
        if step.get("name") not in consumers:
            continue
        field, today, mint_id, *_ = consumers[step["name"]]
        section = "with" if field == "token" else "env"
        assert step[section][field] == switched_token(today, mint_id), step["name"]
        # Nowhere else in the step: not in another field, `if:` or `run:`.
        rest = yaml.safe_load(yaml.safe_dump(step))
        del rest[section][field]
        assert PERSONAL not in str(rest).upper(), step["name"]


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_no_signing_step_resolves_to_the_personal_token_on_the_app_path(
    workflow: str, job: str, consumers: dict
) -> None:
    assert personal_token_on_app_path(_steps(workflow, job)) == []


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_app_path_uses_only_the_minted_token_and_fails_closed(
    workflow: str, job: str, consumers: dict
) -> None:
    steps = {step.get("name"): step for step in _steps(workflow, job)}
    for name, (field, _today, mint_id, *_rest) in consumers.items():
        section = "with" if field == "token" else "env"
        expression = steps[name][section][field]
        for context in contexts(app=True, mint_ids={mint_id}, mint_output=APP):
            assert as_input(evaluate(expression, context)) == APP, name
        # A mint that produced nothing gives an empty token, never another one.
        for mint_output in ("", None):
            for context in contexts(
                app=True, mint_ids={mint_id}, mint_output=mint_output
            ):
                assert as_input(evaluate(expression, context)) == "", name


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_legacy_path_resolves_each_step_to_its_value_before_the_switch(
    workflow: str, job: str, consumers: dict
) -> None:
    steps = {step.get("name"): step for step in _steps(workflow, job)}
    for name, (field, today, mint_id, *_rest) in consumers.items():
        section = "with" if field == "token" else "env"
        expression = steps[name][section][field]
        # A skipped mint step has no output; a stray output must not matter.
        for mint_output in (None, APP):
            for context in contexts(
                app=False, mint_ids={mint_id}, mint_output=mint_output
            ):
                assert as_input(evaluate(expression, context)) == as_input(
                    evaluate(today, context)
                ), (name, context)


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_every_mint_step_is_skipped_on_the_legacy_path(
    workflow: str, job: str, consumers: dict
) -> None:
    mints = [
        step
        for step in _steps(workflow, job)
        if str(step.get("uses", "")).startswith(MINT_ACTION)
    ]
    assert len(mints) == len(consumers)
    for step in mints:
        gate = re.fullmatch(
            r"\$\{\{ (vars\.AXIOM_SIGNING_APP_CLIENT_ID != '')(?: && \(.*\))? \}\}",
            step["if"],
        )
        assert gate is not None, step["name"]
        # The switch is the first operand of a top-level `&&`: false skips it.
        for switch in (None, ""):
            assert evaluate(f"${{{{ {gate[1]} }}}}", {SWITCH: switch}) is False


@pytest.mark.parametrize(("workflow", "job", "consumers"), SIGNING_JOBS)
def test_each_mint_is_scoped_to_one_repository_and_its_steps_permissions(
    workflow: str, job: str, consumers: dict
) -> None:
    steps = _steps(workflow, job)
    names = [step.get("name") for step in steps]
    for name, spec in consumers.items():
        consumer = steps[names.index(name)]
        before = MINT_PLACEMENT.get(name, name)
        mint = steps[names.index(before) - 1]
        assert mint_step_problems(mint, consumer, spec, steps) == [], name


def test_country_scoped_mints_follow_the_country_validation() -> None:
    steps = _steps("targeted-signed-reencode.yml", "encode")
    names = [step.get("name") for step in steps]
    validation = names.index("Validate country routing input")
    assert "validate-country" in steps[validation]["run"]
    for index, step in enumerate(steps):
        if "inputs.country" in str((step.get("with") or {}).get("repositories")):
            # The two-letter check runs first, so the input cannot add a
            # second repository to the comma-separated list.
            assert index > validation, step["name"]


def test_only_mint_steps_read_the_app_private_key() -> None:
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in (workflow.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                text = str(step)
                if "AXIOM_SIGNING_APP_KEY" not in text.upper():
                    continue
                assert str(step.get("uses", "")).startswith(MINT_ACTION), (
                    path.name,
                    job_name,
                    step.get("name"),
                )
                assert step["with"]["private-key"] == f"${{{{ {APP_KEY} }}}}"
                assert (
                    "AXIOM_SIGNING_APP_KEY"
                    not in str(
                        {k: v for k, v in step["with"].items() if k != "private-key"}
                    ).upper()
                )
            assert "AXIOM_SIGNING_APP_KEY" not in str(job.get("env", {})).upper()
        assert "AXIOM_SIGNING_APP_KEY" not in str(workflow.get("env", {})).upper()


def test_the_switch_and_key_live_in_main_only_environments() -> None:
    for workflow, job, environment in (
        ("targeted-signed-reencode.yml", "encode", "production-signing"),
        ("finalize-signed-snap-queue.yml", "finalize", "snap-queue-finalization"),
    ):
        loaded = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))
        assert loaded["jobs"][job]["environment"] == environment
        assert "github.ref == 'refs/heads/main'" in loaded["jobs"][job]["if"]


# --- Known-bad cases: each check must be able to fail ------------------------

KNOWN_BAD_EXPRESSIONS = [
    # Today's direct reference: on the App path it is still the personal token.
    "${{ secrets.AXIOM_REPO_TOKEN }}",
    TODAY_FALLBACK,
    # A silent fallback: an empty mint output falls through to the person.
    "${{ steps.app_token_publish_lane.outputs.token || secrets.AXIOM_REPO_TOKEN }}",
    "${{ vars.AXIOM_SIGNING_APP_CLIENT_ID != '' && "
    "steps.app_token_publish_lane.outputs.token || secrets.AXIOM_REPO_TOKEN }}",
    # The switch inverted.
    "${{ (vars.AXIOM_SIGNING_APP_CLIENT_ID != '' && secrets.AXIOM_REPO_TOKEN) || '' }}",
    # Forms the evaluator cannot prove.
    "${{ secrets['AXIOM_REPO_TOKEN'] }}",
    "${{ format('{0}', secrets.AXIOM_REPO_TOKEN) }}",
    "${{ !vars.X && secrets.AXIOM_REPO_TOKEN }}",
    "${{ secrets.axiom_repo_token }}",
]


@pytest.mark.parametrize("expression", KNOWN_BAD_EXPRESSIONS)
def test_known_bad_token_expressions_are_found(expression: str) -> None:
    steps = [
        {"name": "Create", "id": "app_token_publish_lane", "uses": "x"},
        {"name": "Publish", "env": {"GH_TOKEN": expression}, "run": "true"},
    ]
    assert personal_token_on_app_path(steps) != []


def test_known_good_switched_expressions_are_not_found() -> None:
    for today in (TODAY_FALLBACK, TODAY_PERSONAL):
        steps = [
            {"name": "Create", "id": "app_token_x", "uses": "x"},
            {
                "name": "Publish",
                "env": {"GH_TOKEN": switched_token(today, "app_token_x")},
                "run": "true",
            },
        ]
        assert personal_token_on_app_path(steps) == []


def test_known_bad_legacy_form_without_the_empty_tail_changes_the_value() -> None:
    # Without `|| ''`, an empty personal secret on the legacy path would put
    # the word "false" into GH_TOKEN, which passes `test -n`.
    without_tail = (
        f"${{{{ ({SWITCH} == '' && secrets.AXIOM_REPO_TOKEN) || "
        f"({SWITCH} != '' && steps.app_token_x.outputs.token) }}}}"
    )
    context = {SWITCH: None, "secrets.AXIOM_REPO_TOKEN": ""}
    assert as_input(evaluate(without_tail, context)) == "false"
    assert as_input(evaluate(TODAY_PERSONAL, context)) == ""
    assert (
        as_input(evaluate(switched_token(TODAY_PERSONAL, "app_token_x"), context)) == ""
    )


def _good_mint() -> tuple[dict, dict, tuple, list[dict]]:
    spec = ENCODE_CONSUMERS["Push lane branch and open draft pull request"]
    steps = _steps("targeted-signed-reencode.yml", "encode")
    names = [step.get("name") for step in steps]
    consumer = steps[names.index("Push lane branch and open draft pull request")]
    mint = steps[names.index("Push lane branch and open draft pull request") - 1]
    return mint, consumer, spec, steps


def test_the_good_mint_passes_the_mint_check() -> None:
    assert mint_step_problems(*_good_mint()) == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["with"].update({"permission-administration": "write"}),
        lambda m: m["with"].update({"permission-contents": "read"}),
        lambda m: m["with"].pop("repositories"),
        lambda m: m["with"].update({"repositories": "rulespec-us,axiom-encode"}),
        lambda m: m["with"].pop("owner"),
        lambda m: m["with"].update({"private-key": "${{ secrets.AXIOM_REPO_TOKEN }}"}),
        lambda m: m.update({"uses": "actions/create-github-app-token@v3"}),
        lambda m: m.update({"if": "${{ inputs.open_pr }}"}),
        lambda m: m.update({"if": "${{ always() }}"}),
        lambda m: m.update({"continue-on-error": True}),
        lambda m: m.update({"id": "app_token_other"}),
    ],
)
def test_known_bad_mint_steps_are_refused(mutate) -> None:
    mint, consumer, spec, steps = _good_mint()
    bad = yaml.safe_load(yaml.safe_dump(mint))
    mutate(bad)
    steps = [bad if step is mint else step for step in steps]
    assert mint_step_problems(bad, consumer, spec, steps) != []


def test_known_bad_second_reader_of_a_minted_token_is_refused() -> None:
    mint, consumer, spec, steps = _good_mint()
    reader = {
        "name": "Another step",
        "env": {"GH_TOKEN": "${{ steps.app_token_publish_lane.outputs.token }}"},
        "run": "true",
    }
    assert mint_step_problems(mint, consumer, spec, [*steps, reader]) != []


@pytest.mark.parametrize(
    "reference",
    [
        "${{ steps.app_token_publish_lane.outputs.token }}",
        "${{ STEPS.App_Token_Publish_Lane.outputs.token }}",
        "${{ steps['app_token_publish_lane'].outputs.token }}",
        '${{ steps["APP_TOKEN_PUBLISH_LANE"]["outputs"]["token"] }}',
        "${{ steps . app_token_publish_lane . outputs . token }}",
        "${{ toJSON(steps) }}",
        "${{ steps.*.outputs.token }}",
        "${{ steps[env.MINT].outputs.token }}",
    ],
)
def test_known_bad_reader_spellings_of_a_minted_token_are_found(reference: str) -> None:
    mint, consumer, spec, steps = _good_mint()
    reader = {"name": "Another step", "env": {"VALUE": reference}, "run": "true"}
    assert may_read_step_output(reader, "app_token_publish_lane")
    assert mint_step_problems(mint, consumer, spec, [*steps, reader]) != []


def test_other_step_outputs_are_not_minted_token_reads() -> None:
    step = {"env": {"REF": "${{ steps.axiom_compose_request.outputs.ref }}"}}
    assert not may_read_step_output(step, "app_token_publish_lane")


def test_known_bad_unswitched_consumer_is_found_by_the_inventory() -> None:
    steps = _steps("targeted-signed-reencode.yml", "encode")
    extra = {
        "name": "New repository step",
        "env": {"GH_TOKEN": "${{ secrets.AXIOM_REPO_TOKEN }}"},
        "run": "gh api repos/x",
    }
    assert personal_token_on_app_path([*steps, extra]) == [
        "New repository step env.GH_TOKEN: personal token with mint output 'app-token'"
    ]


def test_evaluator_follows_github_operator_semantics() -> None:
    context = {"a": "x", "b": "", "c": "y"}
    assert evaluate("${{ a && c }}", context) == "y"
    assert evaluate("${{ b && c }}", context) == ""
    assert evaluate("${{ b || c }}", context) == "y"
    assert evaluate("${{ a || c }}", context) == "x"
    assert evaluate("${{ missing == '' }}", context) is True
    assert evaluate("${{ b == '' && a || c }}", context) == "x"
    assert evaluate("${{ a == '' && a || c }}", context) == "y"
    for unsupported in ("${{ fromJSON(a) }}", "${{ a[0] }}", "${{ !a }}", "${{ 1 }}"):
        with pytest.raises(UnsupportedExpression):
            evaluate(unsupported, context)
