"""Write one commit status as the candidate review GitHub App, and prove its limits.

The only program that gets the App's private key. It runs in its own jobs
(``candidate-review-publish.yml`` and ``candidate-review-app-check.yml``, the
environment ``candidate-review-status``) as ``python3 -I -S``: the standard
library, no installed package, no import from this repository. It judges no
review. ``scripts/plan_app_review_status.py`` does that before, in a job that
has no key, and hands over one planned status.

* ``publish`` writes the planned status on one rulespec-us commit.
* ``check`` proves what the App can and cannot do, and writes one test status
  (``axiom/app-check``) on a closed candidate.
* ``settings`` gets no key. It runs in a job without an environment, before the
  key jobs, and refuses when that job can read the key (it was saved as a
  repository or organization secret) or when the environment does not keep the
  key to ``main``.

``publish`` and ``check`` run only for an enrolled signing owner.

The key arrives in the environment variable of the one step that runs this
program. The program deletes it from ``os.environ`` at the start, so no child
inherits it. The operating system still shows a process's first environment to
the same user and to root while the process runs; the protection against that
is that the job runs no other code beside the pinned checkout. The key goes to
``openssl`` through a pipe: never in an argument or a file. ``openssl`` signs the
App's token request (RS256), so no package and no action has to be trusted with
the key. An installation token lives in this process only and is revoked at the
end, also after a failure or a cancelled run. No answer body, header or
unexpected error text is printed: a message names the request and the status
code.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Iterator, TypeVar

API = "https://api.github.com"
ORGANIZATION = "TheAxiomFoundation"
ENCODER = f"{ORGANIZATION}/axiom-encode"
RULESPEC = f"{ORGANIZATION}/rulespec-us"
APP_SLUG = "axiom-candidate-review"
KEY_VARIABLE = "AXIOM_CANDIDATE_REVIEW_APP_KEY"
CLIENT_ID_VARIABLE = "AXIOM_CANDIDATE_REVIEW_APP_CLIENT_ID"
READ_TOKEN_VARIABLE = "AXIOM_ADMISSION_READ_TOKEN"
PUBLICATION_VARIABLE = "PUBLICATION_JSON"
# "false" when a job without an environment cannot read the key.
KEY_OUTSIDE_VARIABLE = "KEY_OUTSIDE_ENVIRONMENT"
ENVIRONMENT = "candidate-review-status"
# Equal to ``reviewed_pr_admission.TRUSTED_SIGNING_REVIEWERS``; a test compares
# them. Numeric account id to login.
SIGNING_OWNERS = {6076111: "MaxGhenis", 110687043: "PavelMakarchuk"}
# Everything that the commands read from the environment, beside the key.
VARIABLES = (
    "GITHUB_REPOSITORY",
    "GITHUB_EVENT_NAME",
    "GITHUB_REF",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_ACTOR",
    "GITHUB_ACTOR_ID",
    "GITHUB_TRIGGERING_ACTOR",
    "PULL_REQUEST",
    "HEAD_SHA",
    "EXPECTED_STATE",
    "EXPECTED_DESCRIPTION",
    KEY_OUTSIDE_VARIABLE,
    CLIENT_ID_VARIABLE,
    READ_TOKEN_VARIABLE,
    PUBLICATION_VARIABLE,
)
PUBLICATION_SCHEMA = "axiom-encode/app-review-publication/v1"
# Equal to the constants of ``auto_promotion_gate``; a test compares them. This
# program imports nothing from the package.
REVIEW_CONTEXT = "axiom/candidate-review"
CHECK_CONTEXT = "axiom/app-check"
PERMISSIONS = {"statuses": "write", "metadata": "read"}
OPENSSL = "/usr/bin/openssl"
# GitHub's text for a request that an App may not make. A 403 with another
# text (a rate limit) is not a refusal.
REFUSAL = "Resource not accessible by integration"
MAX_BYTES = 1024 * 1024
MAX_KEY_BYTES = 8192

_SHA = re.compile(r"[0-9a-f]{40}")
_NO_COMMIT = "0" * 40
_NUMBER = re.compile(r"[1-9][0-9]{0,8}")
_CLIENT_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_TOKEN = re.compile(r"[A-Za-z0-9._-]{20,2048}")
_PEM = re.compile(
    r"-----BEGIN (RSA )?PRIVATE KEY-----\n[A-Za-z0-9+/=\n]+"
    r"-----END (RSA )?PRIVATE KEY-----\n?"
)
_DESCRIPTION = re.compile(r"(records|replacement)-sha256:[0-9a-f]{64}")
_SIGNALS = (signal.SIGINT, signal.SIGTERM)

# (method, URL, headers, body) -> (status code, answer bytes)
Transport = Callable[[str, str, dict, "bytes | None"], "tuple[int, bytes]"]


Result = TypeVar("Result")


class Refused(Exception):
    """A refusal whose text is safe to print."""


class _Cancel:
    """The cancel signals of this process, held back while a token is at risk.

    ``held``: a signal is only noted, and raised by the next ``release``. A
    signal that raises holds every later one, so that no second signal can
    break into the cleanup that the first one started.
    """

    def __init__(self) -> None:
        self.held = False
        self.waiting = False

    def signalled(self, _number: int, _frame: object) -> None:
        if self.held:
            self.waiting = True
            return
        self.held = True
        raise Refused("the run was cancelled")

    def release(self) -> None:
        # In this order, so that no signal falls between the two lines.
        self.held = False
        if self.waiting:
            self.waiting = False
            self.held = True
            raise Refused("the run was cancelled")


_cancel = _Cancel()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


def https(
    method: str, url: str, headers: dict, body: bytes | None
) -> tuple[int, bytes]:
    """One HTTPS request: no environment proxy, no redirect, no retry."""

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with opener.open(request, timeout=30) as response:
            return response.status, response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as answer:
        with answer:
            return answer.code, answer.read(MAX_BYTES + 1)


def call(
    transport: Transport,
    method: str,
    path: str,
    credential: str,
    body: dict | None = None,
) -> tuple[int, object]:
    """One GitHub API request. Returns the status code and the parsed answer."""

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "axiom-encode-candidate-review-app",
        "Authorization": f"Bearer {credential}",
    }
    data = None
    if body is not None:
        data = json.dumps(body).encode("ascii")
        headers["Content-Type"] = "application/json"
    try:
        code, raw = transport(method, API + path, headers, data)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # Only the kind of the error: its text is not ours.
        raise Refused(f"{method} {path}: no answer ({type(exc).__name__})") from None
    if len(raw) > MAX_BYTES:
        raise Refused(f"{method} {path}: the answer is too large")
    try:
        return code, json.loads(raw) if raw else None
    except (ValueError, RecursionError):
        return code, None


def expect(
    transport: Transport,
    method: str,
    path: str,
    credential: str,
    code: int,
    body: dict | None = None,
) -> object:
    """``call``, and refuse every answer but ``code``."""

    actual, answer = call(transport, method, path, credential, body)
    if actual != code:
        raise Refused(f"{method} {path}: status {actual}, expected {code}")
    return answer


def fields(value: object) -> dict:
    """``value`` as a JSON object; anything else has no field."""

    return value if type(value) is dict else {}


# --- The App's credentials ---------------------------------------------------


def sign(key: str, message: bytes) -> bytes:
    """RSASSA-PKCS1-v1_5 with SHA-256, by the runner's ``openssl``."""

    text = key.replace("\r\n", "\n")
    if len(text) > MAX_KEY_BYTES or _PEM.fullmatch(text) is None:
        raise Refused(f"{KEY_VARIABLE} is not set to one unencrypted PEM private key")
    read_end, write_end = os.pipe()
    try:
        try:
            # Smaller than every pipe buffer, so the write does not wait.
            os.write(write_end, text.encode("ascii"))
        finally:
            os.close(write_end)
        done = subprocess.run(
            [OPENSSL, "dgst", "-sha256", "-sign", f"/dev/fd/{read_end}"],
            input=message,
            capture_output=True,
            env={},
            pass_fds=(read_end,),
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise Refused("openssl did not run") from None
    finally:
        os.close(read_end)
    # 2,048-bit keys, the size GitHub makes, sign with 256 bytes.
    if done.returncode != 0 or len(done.stdout) < 256:
        raise Refused("openssl did not sign with this key")
    return done.stdout


def app_token(client_id: str, key: str, now: int) -> str:
    """The App's own short token (nine minutes), for its installation only."""

    if _CLIENT_ID.fullmatch(client_id) is None:
        raise Refused(f"{CLIENT_ID_VARIABLE} is not set to a client ID")

    def part(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")

    claims = {"iat": now - 60, "exp": now + 480, "iss": client_id}
    message = ".".join(
        part(json.dumps(item, separators=(",", ":")).encode("ascii"))
        for item in ({"alg": "RS256", "typ": "JWT"}, claims)
    )
    return f"{message}.{part(sign(key, message.encode('ascii')))}"


def with_installation_token(
    transport: Transport,
    jwt: str,
    installation: int,
    limits: dict | None,
    work: Callable[[str, dict], Result],
) -> Result:
    """Run ``work(token, GitHub's description of it)``, then revoke the token.

    A cancel signal waits while the token is made and while it is revoked: a
    token that exists always reaches its revocation. A function and not a
    context manager, which has a moment between the token and the ``with``
    block where a signal would skip the revocation.
    """

    path = f"/app/installations/{installation}/access_tokens"
    _cancel.held = True
    answer = fields(expect(transport, "POST", path, jwt, 201, limits))
    token = answer.pop("token", None)
    if type(token) is not str or _TOKEN.fullmatch(token) is None:
        raise Refused("GitHub's answer holds no installation token")
    try:
        try:
            _cancel.release()
            return work(token, answer)
        finally:
            # A signal before this line raises here; the outer ``finally`` still
            # runs, and that signal holds every later one.
            _cancel.held = True
    finally:
        try:
            expect(transport, "DELETE", "/installation/token", token, 204)
        except Refused as exc:
            # Chained: ``main`` prints this, the refusal of the revocation and
            # a failure that came before it.
            raise Refused(
                "the installation token was not revoked; it expires one hour "
                "after it was made"
            ) from exc
        # A signal that came during the revocation stops the run here.
        _cancel.release()


# The publisher's token: rulespec-us and commit statuses, nothing else.
ONE_REPOSITORY = {
    "repositories": [RULESPEC.split("/")[1]],
    "permissions": {"statuses": "write"},
}


def require_one_repository(description: dict) -> None:
    """The token is limited as asked, in GitHub's own words."""

    permissions = description.get("permissions")
    if permissions not in (PERMISSIONS, {"statuses": "write"}):
        raise Refused("the token does not hold exactly the asked permissions")
    repositories = description.get("repositories")
    if type(repositories) is not list or [
        fields(item).get("full_name") for item in repositories
    ] != [RULESPEC]:
        raise Refused(f"the token is not limited to {RULESPEC}")


def write_status(
    transport: Transport, token: str, head: str, payload: dict, creator: dict
) -> dict:
    """Create one status and compare GitHub's record of it. Returns its creator."""

    answer = fields(
        expect(
            transport, "POST", f"/repos/{RULESPEC}/statuses/{head}", token, 201, payload
        )
    )
    author = fields(answer.get("creator"))
    if (
        {name: answer.get(name) for name in payload} != payload
        or author.get("type") != "Bot"
        or type(author.get("id")) is not int
        or any(author.get(name) != value for name, value in creator.items())
    ):
        raise Refused(
            "a status was written, but GitHub names another author or other "
            "content than was planned"
        )
    return author


# --- publish -----------------------------------------------------------------


def require_main_dispatch(given: dict) -> None:
    """This run is a dispatch of a workflow of encoder main."""

    if (
        given.get("GITHUB_REPOSITORY") != ENCODER
        or given.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or given.get("GITHUB_REF") != "refs/heads/main"
    ):
        raise Refused(f"this runs only by a dispatch on {ENCODER} main")


def require_owner(given: dict) -> None:
    """One enrolled signing owner dispatched this run and started this attempt.

    The plan job checks this too; this program does not rely on that job.
    """

    identity = given.get("GITHUB_ACTOR_ID", "")
    login = SIGNING_OWNERS.get(int(identity)) if _NUMBER.fullmatch(identity) else None
    if (
        login is None
        or given.get("GITHUB_ACTOR") != login
        or given.get("GITHUB_TRIGGERING_ACTOR") != login
    ):
        raise Refused("the run was not started by one enrolled signing owner")


def read_publication(text: str) -> dict:
    """The planned status, in the one form that this program writes."""

    try:
        plan = json.loads(text)
    except (ValueError, RecursionError):
        raise Refused("the planned publication is not JSON") from None
    plan = fields(plan)
    payload, creator = fields(plan.get("payload")), fields(plan.get("creator"))
    description = payload.get("description")
    if (
        set(plan) != {"schema", "repository", "head", "payload", "creator"}
        or plan["schema"] != PUBLICATION_SCHEMA
        or plan["repository"] != RULESPEC
        or type(plan["head"]) is not str
        or _SHA.fullmatch(plan["head"]) is None
        or set(payload) != {"context", "state", "description"}
        or payload["context"] != REVIEW_CONTEXT
        or payload["state"] not in ("success", "failure")
        or type(description) is not str
        or _DESCRIPTION.fullmatch(description) is None
        or set(creator) != {"id", "login"}
        or type(creator["id"]) is not int
        or creator["login"] != f"{APP_SLUG}[bot]"
    ):
        raise Refused("the planned publication has another form")
    return plan


def publish(given: dict, key: str, transport: Transport, now: int) -> list[str]:
    require_main_dispatch(given)
    require_owner(given)
    # A re-run would use the plan of the first attempt again.
    if given.get("GITHUB_RUN_ATTEMPT") != "1":
        raise Refused("a re-run does not publish; dispatch the workflow again")
    plan = read_publication(given.get(PUBLICATION_VARIABLE, ""))
    head, payload = plan["head"], plan["payload"]
    # The dispatch names the result of the review, from the record files. The
    # plan job read the pull request body, which can change after the dispatch.
    if (head, payload["state"], payload["description"]) != (
        given.get("HEAD_SHA"),
        given.get("EXPECTED_STATE"),
        given.get("EXPECTED_DESCRIPTION"),
    ):
        raise Refused("the plan is not the status that the dispatch names")
    jwt = app_token(given.get(CLIENT_ID_VARIABLE, ""), key, now)
    installation = fields(
        expect(transport, "GET", f"/repos/{RULESPEC}/installation", jwt, 200)
    )
    number = installation.get("id")
    if installation.get("app_slug") != APP_SLUG or type(number) is not int:
        raise Refused("the key is not the key of the enrolled App")

    def write(token: str, description: dict) -> None:
        require_one_repository(description)
        write_status(transport, token, head, payload, plan["creator"])

    with_installation_token(transport, jwt, number, ONE_REPOSITORY, write)
    return [f"Published {payload['state']} on {head}: {payload['description']}"]


# --- settings ----------------------------------------------------------------


def settings(given: dict, key: str, transport: Transport, _now: int) -> list[str]:
    """The key is kept to encoder main, as far as GitHub shows it. No key here."""

    require_main_dispatch(given)
    if key or given.get(KEY_OUTSIDE_VARIABLE) != "false":
        raise Refused(
            f"{KEY_VARIABLE} can be read by a job without an environment: it is "
            "saved as a repository or organization secret, where a workflow on "
            "any branch reads it. Delete that secret and the App's key, and "
            f"save a new key in the environment {ENVIRONMENT} only"
        )
    token = given.get(READ_TOKEN_VARIABLE, "")
    if _TOKEN.fullmatch(token) is None:
        raise Refused("the job's read token is not set")
    path = f"/repos/{ENCODER}/environments/{ENVIRONMENT}"
    environment = fields(expect(transport, "GET", path, token, 200))
    policies = fields(
        expect(transport, "GET", f"{path}/deployment-branch-policies", token, 200)
    ).get("branch_policies")
    if (
        environment.get("deployment_branch_policy")
        != {"protected_branches": False, "custom_branch_policies": True}
        or type(policies) is not list
        or [(fields(item).get("name"), fields(item).get("type")) for item in policies]
        != [("main", "branch")]
    ):
        raise Refused(f"the environment {ENVIRONMENT} does not allow main only")
    if environment.get("can_admins_bypass") is not False:
        raise Refused(
            f"administrators can bypass the rules of the environment {ENVIRONMENT}"
        )
    return [
        f"The key is not readable outside the environment {ENVIRONMENT}, which "
        "allows the branch main only, with no administrator bypass."
    ]


# --- check -------------------------------------------------------------------

# One request for each kind of write that the App must not have. Each one is
# also invalid by itself (a required field is missing, or the commit does not
# exist), so it changes nothing even if GitHub accepts the App for it.
FORBIDDEN_WRITES: tuple[tuple[str, str, str, dict], ...] = (
    (
        "a new branch",
        "POST",
        f"/repos/{RULESPEC}/git/refs",
        {"ref": "refs/heads/axiom-app-check", "sha": _NO_COMMIT},
    ),
    (
        "a file",
        "PUT",
        f"/repos/{RULESPEC}/contents/axiom-app-check",
        {"branch": "axiom-app-check-no-such-branch"},
    ),
    ("an issue", "POST", f"/repos/{RULESPEC}/issues", {}),
    ("a pull request", "POST", f"/repos/{RULESPEC}/pulls", {}),
    ("a check run", "POST", f"/repos/{RULESPEC}/check-runs", {}),
    (
        "a status on axiom-encode",
        "POST",
        f"/repos/{ENCODER}/statuses/{_NO_COMMIT}",
        {"state": "not-a-state"},
    ),
)


def closed_candidate_head(transport: Transport, number: str, token: str) -> str:
    """The head commit of a closed rulespec-us pull request, or refuse."""

    if _NUMBER.fullmatch(number) is None:
        raise Refused("the pull request input is not a number")
    if _TOKEN.fullmatch(token) is None:
        raise Refused("the job's read token is not set")
    path = f"/repos/{RULESPEC}/pulls/{number}"
    pull = fields(expect(transport, "GET", path, token, 200))
    if pull.get("number") != int(number) or pull.get("state") != "closed":
        raise Refused(f"pull request #{number} is not closed")
    head = fields(pull.get("head"))
    if fields(head.get("repo")).get("full_name") != RULESPEC:
        raise Refused(f"the head of pull request #{number} is not in {RULESPEC}")
    sha = head.get("sha")
    if type(sha) is not str or _SHA.fullmatch(sha) is None:
        raise Refused(f"the head of pull request #{number} was not read")
    return sha


def check(given: dict, key: str, transport: Transport, now: int) -> list[str]:
    """Every statement of the proof, or refuse at the first that is not true.

    The test status cannot be deleted, so it is written last, after every other
    statement held.
    """

    require_main_dispatch(given)
    require_owner(given)
    number = given.get("PULL_REQUEST", "")
    head = closed_candidate_head(transport, number, given.get(READ_TOKEN_VARIABLE, ""))
    jwt = app_token(given.get(CLIENT_ID_VARIABLE, ""), key, now)
    proof: list[str] = []

    app = fields(expect(transport, "GET", "/app", jwt, 200))
    if app.get("slug") != APP_SLUG:
        raise Refused(f"the App is not {APP_SLUG}")
    if app.get("permissions") != PERMISSIONS:
        raise Refused("the App does not ask for exactly the two permissions")
    installations = expect(transport, "GET", "/app/installations", jwt, 200)
    if type(installations) is not list or len(installations) != 1:
        raise Refused("the App does not have exactly one installation")
    installation = fields(installations[0])
    if (
        fields(installation.get("account")).get("login") != ORGANIZATION
        or installation.get("repository_selection") != "selected"
        or type(installation.get("id")) is not int
    ):
        raise Refused(
            f"the App is not installed on selected repositories of {ORGANIZATION}"
        )
    if installation.get("permissions") != PERMISSIONS:
        raise Refused("the installation does not hold exactly the two permissions")
    proof.append("GitHub lists exactly two permissions: statuses write, metadata read.")

    def prove_limits(token: str, description: dict) -> None:
        if description.get("permissions") != PERMISSIONS:
            raise Refused("the App's token does not hold exactly the two permissions")
        listed = fields(
            expect(transport, "GET", "/installation/repositories", token, 200)
        )
        repositories = listed.get("repositories")
        if (
            listed.get("total_count") != 1
            or type(repositories) is not list
            or [fields(item).get("full_name") for item in repositories] != [RULESPEC]
        ):
            raise Refused(f"the App does not reach exactly one repository, {RULESPEC}")
        proof.append(f"GitHub lists exactly one repository: {RULESPEC}.")
        not_refused = []
        for name, method, path, body in FORBIDDEN_WRITES:
            code, answer = call(transport, method, path, token, body)
            if code != 403 or fields(answer).get("message") != REFUSAL:
                not_refused.append(f"{name} (status {code})")
            else:
                proof.append(f"GitHub refuses (403) {name}.")
        if not_refused:
            raise Refused(
                "GitHub did not answer with its refusal for: " + ", ".join(not_refused)
            )

    def write_test(token: str, description: dict) -> dict:
        require_one_repository(description)
        return write_status(
            transport,
            token,
            head,
            {
                "context": CHECK_CONTEXT,
                "state": "success",
                "description": "Test of the review status App. Not a review.",
            },
            {"login": f"{APP_SLUG}[bot]"},
        )

    identity = installation["id"]
    # Everything the App can do: a token with no limit of its own. A limited
    # token would be refused for its limit, and would prove nothing.
    with_installation_token(transport, jwt, identity, None, prove_limits)
    # The publisher's own path: the limited token and one status.
    author = with_installation_token(
        transport, jwt, identity, ONE_REPOSITORY, write_test
    )
    proof.append(
        f"The App wrote {CHECK_CONTEXT} on {head} (closed pull request #{number}); "
        f"the author is {APP_SLUG}[bot], type Bot, numeric id {author['id']}."
    )
    proof.append("GitHub accepted the revocation of both tokens.")
    return proof


# --- The command line --------------------------------------------------------


def _reasons(exc: BaseException | None) -> Iterator[str]:
    """Our own texts of a failure and of the failures it happened in.

    Of any other error only the name of its type: its text is not ours.
    """

    if exc is not None and not isinstance(exc, Refused):
        yield f"unexpected {type(exc).__name__}"
    while exc is not None:
        if isinstance(exc, Refused):
            yield str(exc)
        exc = exc.__context__


def main(argv: list[str] | None = None, transport: Transport = https) -> int:
    # First of all: no child process inherits the key.
    key = os.environ.pop(KEY_VARIABLE, "")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["publish", "check", "settings"])
    commands = {"publish": publish, "check": check, "settings": settings}
    command = commands[parser.parse_args(argv).command]
    given = {name: os.environ.get(name, "") for name in VARIABLES}
    for number in _SIGNALS:
        signal.signal(number, _cancel.signalled)
    try:
        lines = command(given, key, transport, int(time.time()))
    except Exception as exc:  # noqa: BLE001 - every failure refuses, with no traceback
        for reason in _reasons(exc):
            print(f"::error::Candidate review App: {reason}")
        return 1
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    for line in lines:
        print(line)
        if summary:
            with open(summary, "a", encoding="utf-8") as stream:
                stream.write(f"- {line}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
