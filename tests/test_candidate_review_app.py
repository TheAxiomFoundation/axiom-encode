"""The review status App: the key program, its proof and the plan job's script.

No test reaches GitHub: the API is a scripted object, and the key is made here.
"""

from __future__ import annotations

import base64
import contextlib
import functools
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record as crr
from axiom_encode import candidate_review_status as crs
from axiom_encode import reviewed_pr_admission
from tests import test_candidate_review_status as cases
from tests.environment_assertions import hides_environment

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        f"_{name}", REPO / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


app = _load("candidate_review_app")
planner = _load("plan_app_review_status")

NOW = 1_800_000_000
CLIENT_ID = "Iv23liTESTONLY"
BOT_ID = 990001
BOT = "axiom-candidate-review[bot]"
HEAD = "b" * 40
FULL_TOKEN = "ghs_" + "f" * 36
LIMITED_TOKEN = "ghs_" + "l" * 36
READ_TOKEN = "ghs_" + "r" * 36
INSTALLATION = 71
OWNER_ID, OWNER = next(iter(reviewed_pr_admission.TRUSTED_SIGNING_REVIEWERS.items()))


@functools.cache
def _private_key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@functools.cache
def pem(form: str = "TraditionalOpenSSL") -> str:
    """A key made in this process. GitHub's download has the first form."""

    return (
        _private_key()
        .private_bytes(
            serialization.Encoding.PEM,
            getattr(serialization.PrivateFormat, form),
            serialization.NoEncryption(),
        )
        .decode("ascii")
    )


def jwt_claims(token: str) -> dict:
    """Verify the signature with the public key and return the claims."""

    head, claims, signature = token.split(".")

    def raw(part: str) -> bytes:
        return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))

    _private_key().public_key().verify(
        raw(signature),
        f"{head}.{claims}".encode("ascii"),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )
    assert json.loads(raw(head)) == {"alg": "RS256", "typ": "JWT"}
    return json.loads(raw(claims))


class GitHub:
    """A scripted GitHub that knows which credential each request may carry.

    ``changes`` replaces the answer of one request: ``(method, path)`` to
    ``(status code, answer)``, or to an exception that the transport raises.
    """

    def __init__(self, changes: dict | None = None) -> None:
        self.changes = changes or {}
        self.calls: list[tuple[str, str, str, dict | None]] = []

    def __call__(self, method, url, headers, body):
        assert url.startswith("https://api.github.com/")
        path = url.removeprefix("https://api.github.com")
        credential = headers["Authorization"].removeprefix("Bearer ")
        sent = None if body is None else json.loads(body)
        self.calls.append((method, path, credential, sent))
        changed = self.changes.get((method, path))
        if callable(changed):
            changed = changed(sent)
        if isinstance(changed, BaseException):
            raise changed
        code, answer = changed or self.answer(method, path, credential, sent)
        return code, b"" if answer is None else json.dumps(answer).encode()

    def answer(self, method, path, credential, sent):
        permissions = {"statuses": "write", "metadata": "read"}
        if path in ("/app", "/app/installations", INSTALLATION_PATH, TOKENS_PATH):
            claims = jwt_claims(credential)
            assert claims == {"iat": NOW - 60, "exp": NOW + 480, "iss": CLIENT_ID}
        if (method, path) == ("GET", "/app"):
            return 200, {"slug": "axiom-candidate-review", "permissions": permissions}
        if (method, path) == ("GET", "/app/installations"):
            return 200, [
                {
                    "id": INSTALLATION,
                    "account": {"login": "TheAxiomFoundation"},
                    "repository_selection": "selected",
                    "permissions": permissions,
                }
            ]
        if (method, path) == ("GET", INSTALLATION_PATH):
            return 200, {"id": INSTALLATION, "app_slug": "axiom-candidate-review"}
        if (method, path) == ("POST", TOKENS_PATH):
            if sent is None:
                return 201, {"token": FULL_TOKEN, "permissions": permissions}
            assert sent == {
                "repositories": ["rulespec-us"],
                "permissions": {"statuses": "write"},
            }
            return 201, {
                "token": LIMITED_TOKEN,
                "permissions": permissions,
                "repositories": [{"full_name": app.RULESPEC}],
            }
        if (method, path) == ("DELETE", "/installation/token"):
            assert credential in (FULL_TOKEN, LIMITED_TOKEN)
            return 204, None
        if (method, path) == ("GET", "/installation/repositories"):
            assert credential == FULL_TOKEN
            return 200, {
                "total_count": 1,
                "repositories": [{"full_name": app.RULESPEC}],
            }
        if (method, path) == ("GET", ENVIRONMENT_PATH):
            assert credential == READ_TOKEN
            return 200, ENVIRONMENT_ANSWER
        if (method, path) == ("GET", POLICIES_PATH):
            return 200, {"branch_policies": [{"name": "main", "type": "branch"}]}
        if (method, path) == ("GET", PULL_PATH):
            assert credential == READ_TOKEN
            return 200, pull()
        if (method, path) == ("POST", STATUS_PATH):
            assert credential == LIMITED_TOKEN
            return 201, sent | {"creator": {"id": BOT_ID, "login": BOT, "type": "Bot"}}
        if (method, path) in PROBES:
            assert credential == FULL_TOKEN
            return 403, {"message": "Resource not accessible by integration"}
        raise AssertionError((method, path))

    def made(self, method: str, path: str) -> list:
        return [call for call in self.calls if call[:2] == (method, path)]


INSTALLATION_PATH = f"/repos/{app.RULESPEC}/installation"
TOKENS_PATH = f"/app/installations/{INSTALLATION}/access_tokens"
STATUS_PATH = f"/repos/{app.RULESPEC}/statuses/{HEAD}"
PULL_PATH = f"/repos/{app.RULESPEC}/pulls/1200"
REVOKE = ("DELETE", "/installation/token")
ENVIRONMENT_PATH = f"/repos/{app.ENCODER}/environments/candidate-review-status"
POLICIES_PATH = f"{ENVIRONMENT_PATH}/deployment-branch-policies"
PROBES = {(method, path) for _, method, path, _ in app.FORBIDDEN_WRITES}


# The fields that GitHub gives for an environment with a custom branch rule.
ENVIRONMENT_ANSWER = {
    "name": "candidate-review-status",
    "can_admins_bypass": False,
    "deployment_branch_policy": {
        "protected_branches": False,
        "custom_branch_policies": True,
    },
}


def pull(**changes: object) -> dict:
    return {
        "number": 1200,
        "state": "closed",
        "head": {"sha": HEAD, "repo": {"full_name": app.RULESPEC}},
    } | changes


def publication(**changes: object) -> dict:
    return {
        "schema": app.PUBLICATION_SCHEMA,
        "repository": app.RULESPEC,
        "head": HEAD,
        "payload": {
            "context": "axiom/candidate-review",
            "state": "success",
            "description": "records-sha256:" + "3" * 64,
        },
        "creator": {"id": BOT_ID, "login": BOT},
    } | changes


def given(**changes: str) -> dict:
    return {
        "GITHUB_REPOSITORY": "TheAxiomFoundation/axiom-encode",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_ACTOR": OWNER,
        "GITHUB_ACTOR_ID": str(OWNER_ID),
        "GITHUB_TRIGGERING_ACTOR": OWNER,
        "HEAD_SHA": HEAD,
        "EXPECTED_STATE": "success",
        "EXPECTED_DESCRIPTION": "records-sha256:" + "3" * 64,
        app.KEY_OUTSIDE_VARIABLE: "false",
        app.CLIENT_ID_VARIABLE: CLIENT_ID,
        app.READ_TOKEN_VARIABLE: READ_TOKEN,
        app.PUBLICATION_VARIABLE: json.dumps(publication()),
        "PULL_REQUEST": "1200",
    } | changes


# --- The signature -------------------------------------------------------------


@pytest.mark.parametrize("form", ["TraditionalOpenSSL", "PKCS8"])
@pytest.mark.parametrize("ending", ["\n", "", "crlf"])
def test_the_app_token_verifies_with_the_public_key(form: str, ending: str) -> None:
    text = pem(form).rstrip("\n")
    text = text.replace("\n", "\r\n") + "\r\n" if ending == "crlf" else text + ending
    claims = jwt_claims(app.app_token(CLIENT_ID, text, NOW))
    assert claims == {"iat": NOW - 60, "exp": NOW + 480, "iss": CLIENT_ID}
    # GitHub refuses a token that lasts more than ten minutes.
    assert claims["exp"] - claims["iat"] <= 600


def test_the_key_reaches_openssl_only_through_a_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict = {}
    real = subprocess.run

    @hides_environment
    def watched(command, *, env, input, **options):
        seen.update(command=command, env=env, input=input)
        return real(command, env=env, input=input, **options)

    monkeypatch.setattr(app.subprocess, "run", watched)
    app.app_token(CLIENT_ID, pem(), NOW)
    assert seen["command"][:4] == ["/usr/bin/openssl", "dgst", "-sha256", "-sign"]
    assert seen["command"][4].startswith("/dev/fd/")
    child_variables = sorted(seen["env"])
    assert child_variables == []
    assert b"PRIVATE" not in seen["input"]
    assert "PRIVATE" not in str(seen["command"])


BAD_KEYS = [
    "",
    "not a key",
    "-----BEGIN RSA PRIVATE KEY-----\nAAAA\n-----END RSA PRIVATE KEY-----\n",
    "-----BEGIN ENCRYPTED PRIVATE KEY-----\nAAAA\n-----END ENCRYPTED PRIVATE KEY-----",
    "x" * 9000,
]


@pytest.mark.parametrize("key", BAD_KEYS)
def test_a_value_that_is_not_a_key_refuses_and_is_not_repeated(key: str) -> None:
    with pytest.raises(app.Refused) as caught:
        app.app_token(CLIENT_ID, key, NOW)
    assert not key or key[:20] not in str(caught.value)


@pytest.mark.parametrize("client_id", ["", "a b", "x" * 65, 'x"y', "Iv1\n"])
def test_a_client_id_of_another_form_refuses(client_id: str) -> None:
    with pytest.raises(app.Refused, match="client ID"):
        app.app_token(client_id, pem(), NOW)


# --- publish -------------------------------------------------------------------

NOT_AN_OWNER = [
    {"GITHUB_ACTOR": "contributor", "GITHUB_ACTOR_ID": "7"},
    {"GITHUB_ACTOR": "contributor"},
    {"GITHUB_ACTOR_ID": "7"},
    {"GITHUB_ACTOR_ID": ""},
    {"GITHUB_ACTOR_ID": f"0{OWNER_ID}"},
    # Another account's re-run of an owner's dispatch, and the reverse.
    {"GITHUB_TRIGGERING_ACTOR": "contributor"},
    {"GITHUB_ACTOR": "github-actions[bot]", "GITHUB_ACTOR_ID": "41898282"},
]


def test_publish_writes_one_status_with_a_limited_token_and_revokes_it() -> None:
    github = GitHub()
    lines = app.publish(given(), pem(), github, NOW)
    assert [call[:2] for call in github.calls] == [
        ("GET", INSTALLATION_PATH),
        ("POST", TOKENS_PATH),
        ("POST", STATUS_PATH),
        REVOKE,
    ]
    assert github.calls[2][2:] == (LIMITED_TOKEN, publication()["payload"])
    assert github.calls[3][2] == LIMITED_TOKEN
    assert lines == [f"Published success on {HEAD}: records-sha256:{'3' * 64}"]


@pytest.mark.parametrize(
    "changes",
    [
        {"GITHUB_REF": "refs/heads/feature"},
        {"GITHUB_REF": "refs/tags/main"},
        {"GITHUB_EVENT_NAME": "push"},
        {"GITHUB_EVENT_NAME": "pull_request_target"},
        {"GITHUB_REPOSITORY": "someone/axiom-encode"},
        {"GITHUB_RUN_ATTEMPT": "2"},
        {"GITHUB_RUN_ATTEMPT": ""},
        *NOT_AN_OWNER,
        # The dispatch names another commit, state or digest than the plan.
        {"HEAD_SHA": "c" * 40},
        {"HEAD_SHA": ""},
        {"EXPECTED_STATE": "failure"},
        {"EXPECTED_STATE": ""},
        {"EXPECTED_DESCRIPTION": "records-sha256:" + "4" * 64},
        {"EXPECTED_DESCRIPTION": "replacement-sha256:" + "3" * 64},
        {"EXPECTED_DESCRIPTION": ""},
    ],
)
def test_publish_refuses_another_run_before_any_request(changes: dict) -> None:
    github = GitHub()
    with pytest.raises(app.Refused):
        app.publish(given(**changes), pem(), github, NOW)
    assert github.calls == []


def _payload(**changes: object) -> dict:
    return {"payload": publication()["payload"] | changes}


BAD_PUBLICATIONS = [
    {"schema": "other"},
    {"repository": "TheAxiomFoundation/rulespec-tw"},
    {"head": "b" * 39},
    {"head": "B" * 40},
    {"head": None},
    {"head": HEAD + "/../x"},
    {"extra": 1},
    {"payload": None},
    _payload(context="validate / validate"),
    _payload(state="pending"),
    _payload(state=["success"]),
    _payload(description="records-sha256:" + "3" * 63),
    _payload(description=None),
    _payload(target_url="https://example.invalid"),
    {"creator": {"id": BOT_ID, "login": "github-actions[bot]"}},
    {"creator": {"id": str(BOT_ID), "login": BOT}},
    {"creator": {"id": True, "login": BOT}},
    {"creator": {"login": BOT}},
]


@pytest.mark.parametrize("changes", BAD_PUBLICATIONS)
def test_publish_refuses_a_plan_of_another_form(changes: dict) -> None:
    github = GitHub()
    text = json.dumps(publication(**changes))
    with pytest.raises(app.Refused, match="another form"):
        app.publish(given(PUBLICATION_JSON=text), pem(), github, NOW)
    assert github.calls == []


@pytest.mark.parametrize("text", ["", "[]", "null", "{", "[" * 100_000])
def test_publish_refuses_a_plan_that_is_not_an_object(text: str) -> None:
    github = GitHub()
    with pytest.raises(app.Refused):
        app.publish(given(PUBLICATION_JSON=text), pem(), github, NOW)
    assert github.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        (404, {"message": "Not Found"}),
        (200, {"id": INSTALLATION, "app_slug": "another-app"}),
        (200, {"id": str(INSTALLATION), "app_slug": "axiom-candidate-review"}),
        (200, []),
        OSError("no route"),
    ],
)
def test_publish_makes_no_token_for_another_app(answer: object) -> None:
    github = GitHub({("GET", INSTALLATION_PATH): answer})
    with pytest.raises(app.Refused):
        app.publish(given(), pem(), github, NOW)
    assert len(github.calls) == 1


def _token(**changes: object) -> tuple[int, dict]:
    return 201, {
        "token": LIMITED_TOKEN,
        "permissions": {"statuses": "write", "metadata": "read"},
        "repositories": [{"full_name": app.RULESPEC}],
    } | changes


@pytest.mark.parametrize(
    "changes",
    [
        {"permissions": {"statuses": "write", "contents": "write"}},
        {"permissions": {"statuses": "read", "metadata": "read"}},
        {"permissions": None},
        {"repositories": None},
        {"repositories": []},
        {"repositories": [{"full_name": app.RULESPEC}, {"full_name": app.ENCODER}]},
        {"repositories": [{"full_name": app.ENCODER}]},
    ],
)
def test_a_token_that_is_not_limited_as_asked_is_revoked_unused(changes: dict) -> None:
    github = GitHub({("POST", TOKENS_PATH): _token(**changes)})
    with pytest.raises(app.Refused):
        app.publish(given(), pem(), github, NOW)
    assert github.made("POST", STATUS_PATH) == []
    assert len(github.made(*REVOKE)) == 1


@pytest.mark.parametrize(
    "answer",
    [
        (403, {"message": "x"}),
        (201, {}),
        _token(token=7),
        _token(token="a\nb"),
        (201, []),
    ],
)
def test_no_token_means_no_further_request(answer: object) -> None:
    github = GitHub({("POST", TOKENS_PATH): answer})
    with pytest.raises(app.Refused):
        app.publish(given(), pem(), github, NOW)
    assert github.calls[-1][:2] == ("POST", TOKENS_PATH)


def _creator(**changes: object):
    author = {"id": BOT_ID, "login": BOT, "type": "Bot"} | changes
    return lambda sent: (201, sent | {"creator": author})


@pytest.mark.parametrize(
    "answer",
    [
        (422, {"message": "No commit found"}),
        (403, {"message": "x"}),
        (201, None),
        OSError("reset"),
        RuntimeError("other"),
        _creator(id=BOT_ID + 1),
        _creator(login="github-actions[bot]"),
        _creator(type="User"),
        lambda sent: (201, sent | {"creator": None}),
        lambda sent: (201, sent | {"state": "failure"}),
    ],
)
def test_the_token_is_revoked_after_each_failure_of_the_status(answer) -> None:
    github = GitHub({("POST", STATUS_PATH): answer})
    with pytest.raises((app.Refused, RuntimeError)):
        app.publish(given(), pem(), github, NOW)
    assert len(github.made("POST", STATUS_PATH)) == 1
    assert len(github.made(*REVOKE)) == 1
    assert github.calls[-1][:2] == REVOKE


@pytest.fixture
def cancellable():
    """The program's own signal handler, as ``main`` installs it."""

    before = {number: signal.getsignal(number) for number in app._SIGNALS}
    app._cancel.__init__()
    for number in before:
        signal.signal(number, app._cancel.signalled)
    yield
    for number, handler in before.items():
        signal.signal(number, handler)
    app._cancel.__init__()


def _cancelled_then(answer, times: int = 1):
    def reply(sent):
        for _ in range(times):
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except app.Refused:
                if times == 1:
                    raise
        return answer(sent)

    return reply


@pytest.mark.parametrize("request_line", [("POST", TOKENS_PATH), ("POST", STATUS_PATH)])
def test_a_cancel_signal_revokes_the_token(cancellable, request_line) -> None:
    """While the token is made, the signal waits until it can be revoked."""

    answer = {TOKENS_PATH: lambda _sent: _token(), STATUS_PATH: _creator()}
    github = GitHub({request_line: _cancelled_then(answer[request_line[1]])})
    with pytest.raises(app.Refused, match="cancelled"):
        app.publish(given(), pem(), github, NOW)
    assert len(github.made("POST", STATUS_PATH)) == (request_line[1] == STATUS_PATH)
    assert github.calls[-1][:2] == REVOKE


def test_a_second_signal_does_not_stop_the_revocation(cancellable) -> None:
    """GitHub sends SIGINT and, seconds later, SIGTERM."""

    seen: list[str] = []

    def revoke(_sent):
        os.kill(os.getpid(), signal.SIGINT)
        seen.append("revoked")
        return 204, None

    github = GitHub(
        {("POST", STATUS_PATH): _cancelled_then(_creator()), REVOKE: revoke}
    )
    with pytest.raises(app.Refused, match="cancelled"):
        app.publish(given(), pem(), github, NOW)
    assert seen == ["revoked"]


def test_a_signal_at_the_start_of_the_revocation_does_not_skip_it(cancellable) -> None:
    """A signal on every line between the end of the work and the DELETE."""

    code = app.with_installation_token.__code__
    lines = sorted({line for _, _, line in code.co_lines() if line})
    revoked_after_signal = 0
    for target in lines:
        app._cancel.__init__()
        github = GitHub()
        fired: list[int] = []
        worked: list[bool] = []

        def work(_token, _description, worked=worked):
            worked.append(True)

        def trace(frame, event, _arg, target=target, fired=fired, worked=worked):
            if frame.f_code is not code:
                return None
            if event == "line" and frame.f_lineno == target and worked and not fired:
                fired.append(target)
                os.kill(os.getpid(), signal.SIGTERM)
            return trace

        old = sys.gettrace()
        sys.settrace(trace)
        try:
            app.with_installation_token(
                github,
                app.app_token(CLIENT_ID, pem(), NOW),
                INSTALLATION,
                None,
                work,
            )
        except app.Refused as exc:
            assert "cancelled" in str(exc)
        finally:
            sys.settrace(old)
        assert len(github.made(*REVOKE)) == 1, target
        revoked_after_signal += bool(fired)
    # At least the two lines before the request and the request itself.
    assert revoked_after_signal >= 3


def test_a_cancelled_proof_does_not_go_on_to_the_test_status(cancellable) -> None:
    """The signal comes while the first token is revoked."""

    github = GitHub({REVOKE: _cancelled_then(lambda _sent: (204, None))})
    with pytest.raises(app.Refused, match="cancelled"):
        app.check(given(), pem(), github, NOW)
    assert len(github.made(*REVOKE)) == 1
    assert github.made("POST", STATUS_PATH) == []


# --- The command line: exit code, output, environment --------------------------


@contextlib.contextmanager
def _process(monkeypatch: pytest.MonkeyPatch, **changes: str):
    """The environment, clock and signal handlers of one run."""

    handlers = {number: signal.getsignal(number) for number in app._SIGNALS}
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    for name, value in (given() | {app.KEY_VARIABLE: pem()} | changes).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(app.time, "time", lambda: float(NOW))
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            yield output
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)
        app._cancel.__init__()


def _no_secret(text: str) -> None:
    body = "".join(pem().split("\n")[1:-2])
    assert "PRIVATE KEY-----" not in text
    assert body[:40] not in text.replace("\n", "")
    for token in (FULL_TOKEN, LIMITED_TOKEN, READ_TOKEN, "eyJ"):
        assert token not in text


def test_a_run_removes_the_key_from_its_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = tmp_path / "summary.md"
    during: list[bool] = []

    def spy(sent):
        during.append(app.KEY_VARIABLE in os.environ)
        return _creator()(sent)

    with _process(monkeypatch, GITHUB_STEP_SUMMARY=str(summary)) as output:
        assert app.main(["publish"], GitHub({("POST", STATUS_PATH): spy})) == 0
    assert during == [False]
    assert "Published success" in output.getvalue()
    assert "Published success" in summary.read_text(encoding="utf-8")
    _no_secret(output.getvalue() + summary.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("changes", "texts"),
    [
        (
            # GitHub echoes the credential in its answers and errors.
            {("POST", STATUS_PATH): (422, {"message": LIMITED_TOKEN})},
            ["status 422, expected 201"],
        ),
        (
            {("POST", STATUS_PATH): RuntimeError(LIMITED_TOKEN)},
            ["unexpected RuntimeError"],
        ),
        (
            {("POST", TOKENS_PATH): OSError(FULL_TOKEN)},
            ["no answer (OSError)"],
        ),
        (
            {REVOKE: (500, {"message": LIMITED_TOKEN})},
            ["was not revoked", "status 500, expected 204"],
        ),
        (
            # Both failures are named: the revocation and the one before it.
            {
                ("POST", STATUS_PATH): (403, {"message": "x"}),
                REVOKE: OSError(LIMITED_TOKEN),
            },
            ["was not revoked", "no answer (OSError)", "status 403, expected 201"],
        ),
    ],
)
def test_a_failure_exits_1_and_prints_no_secret(
    monkeypatch: pytest.MonkeyPatch, changes: dict, texts: list[str]
) -> None:
    with _process(monkeypatch) as output:
        assert app.main(["publish"], GitHub(changes)) == 1
    for text in texts:
        assert text in output.getvalue()
    assert "Published" not in output.getvalue()
    _no_secret(output.getvalue())


def test_a_missing_key_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    github = GitHub()
    with _process(monkeypatch, **{app.KEY_VARIABLE: ""}) as output:
        assert app.main(["publish"], github) == 1
    assert app.KEY_VARIABLE in output.getvalue()
    assert github.calls == []


def test_the_program_runs_with_the_standard_library_alone() -> None:
    """As the workflow runs it: isolated, with no site-packages. It refuses
    here, before any request, because this is not a dispatch on main."""

    done = subprocess.run(
        [sys.executable, "-I", "-S", "scripts/candidate_review_app.py", "publish"],
        cwd=REPO,
        env={app.KEY_VARIABLE: "x"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 1
    assert "only by a dispatch" in done.stdout
    assert done.stderr == ""


def test_the_programs_constants_are_those_of_the_package() -> None:
    assert app.REVIEW_CONTEXT == gate.REVIEW_STATUS_CONTEXT
    assert app.CHECK_CONTEXT != gate.REVIEW_STATUS_CONTEXT
    assert app.REFUSAL == "Resource not accessible by integration"
    for prefix in (gate.REVIEW_DESCRIPTION_PREFIX, crs.REPLACEMENT_DESCRIPTION_PREFIX):
        assert app._DESCRIPTION.fullmatch(prefix + "0" * 64)
    assert app.PUBLICATION_SCHEMA == planner.PUBLICATION_SCHEMA
    assert app.RULESPEC == planner.REPOSITORY == cases.script.APP_REPOSITORY
    assert app.SIGNING_OWNERS == reviewed_pr_admission.TRUSTED_SIGNING_REVIEWERS
    assert app.READ_TOKEN_VARIABLE == planner.READ_TOKEN_VARIABLE
    assert gate._APP_LOGIN.fullmatch(f"{app.APP_SLUG}[bot]")


# --- check ---------------------------------------------------------------------


def test_the_proof_states_every_limit_and_writes_the_test_status_last() -> None:
    github = GitHub()
    proof = "\n".join(app.check(given(), pem(), github, NOW))
    assert "exactly two permissions" in proof
    assert "exactly one repository: TheAxiomFoundation/rulespec-us" in proof
    for name, *_ in app.FORBIDDEN_WRITES:
        assert f"refuses (403) {name}." in proof
    assert f"numeric id {BOT_ID}" in proof
    writes = [call for call in github.calls if call[:2] == ("POST", STATUS_PATH)]
    assert [call[3]["context"] for call in writes] == ["axiom/app-check"]
    order = [call[:2] for call in github.calls]
    assert max(order.index(probe) for probe in PROBES) < order.index(
        ("POST", STATUS_PATH)
    )
    # The first token has no limit of its own: it shows the App's whole power.
    assert [call[3] for call in github.made("POST", TOKENS_PATH)][0] is None
    assert [call[2] for call in github.made(*REVOKE)] == [FULL_TOKEN, LIMITED_TOKEN]


def test_each_forbidden_write_is_invalid_by_itself() -> None:
    by_name = {
        name: (method, path, body) for name, method, path, body in app.FORBIDDEN_WRITES
    }
    assert list(by_name) == [
        "a new branch",
        "a file",
        "an issue",
        "a pull request",
        "a check run",
        "a status on axiom-encode",
    ]
    # Each lacks a field that GitHub requires, or names a commit that no
    # repository holds.
    assert by_name["a new branch"][2]["sha"] == "0" * 40
    assert not {"message", "content"} & set(by_name["a file"][2])
    assert "title" not in by_name["an issue"][2]
    assert not {"title", "head", "base"} & set(by_name["a pull request"][2])
    assert not {"name", "head_sha"} & set(by_name["a check run"][2])
    _, path, body = by_name["a status on axiom-encode"]
    assert path == f"/repos/{app.ENCODER}/statuses/{'0' * 40}"
    assert body["state"] not in ("error", "failure", "pending", "success")


APP_ANSWER = {
    "slug": "axiom-candidate-review",
    "permissions": {"statuses": "write", "metadata": "read"},
}
INSTALLED = {
    "id": INSTALLATION,
    "account": {"login": "TheAxiomFoundation"},
    "repository_selection": "selected",
    "permissions": {"statuses": "write", "metadata": "read"},
}
MORE = {"statuses": "write", "metadata": "read", "contents": "read"}
BAD_PROOFS = [
    ({("GET", PULL_PATH): (200, pull(state="open"))}, "not closed"),
    ({("GET", PULL_PATH): (200, pull(number=1201))}, "not closed"),
    ({("GET", PULL_PATH): (404, None)}, "status 404"),
    (
        {
            ("GET", PULL_PATH): (
                200,
                pull(head={"sha": HEAD, "repo": {"full_name": "someone/rulespec-us"}}),
            )
        },
        "is not in",
    ),
    ({("GET", PULL_PATH): (200, pull(head={"sha": HEAD, "repo": None}))}, "is not in"),
    ({("GET", "/app"): (401, None)}, "status 401"),
    ({("GET", "/app"): (200, APP_ANSWER | {"slug": "other"})}, "the App is not"),
    ({("GET", "/app"): (200, APP_ANSWER | {"permissions": MORE})}, "two permissions"),
    ({("GET", "/app/installations"): (200, [])}, "exactly one installation"),
    (
        {("GET", "/app/installations"): (200, [INSTALLED, INSTALLED])},
        "exactly one installation",
    ),
    (
        {("GET", "/app/installations"): (200, [INSTALLED | {"permissions": MORE}])},
        "two permissions",
    ),
    (
        {
            ("GET", "/app/installations"): (
                200,
                [INSTALLED | {"repository_selection": "all"}],
            )
        },
        "selected repositories",
    ),
    (
        {
            ("GET", "/app/installations"): (
                200,
                [INSTALLED | {"account": {"login": "someone"}}],
            )
        },
        "selected repositories",
    ),
    (
        {
            ("POST", TOKENS_PATH): lambda sent: (
                201,
                {"token": FULL_TOKEN, "permissions": MORE},
            )
        },
        "two permissions",
    ),
    (
        {
            ("GET", "/installation/repositories"): (
                200,
                {
                    "total_count": 2,
                    "repositories": [
                        {"full_name": app.RULESPEC},
                        {"full_name": app.ENCODER},
                    ],
                },
            )
        },
        "exactly one repository",
    ),
    *(
        ({probe: answer}, "did not answer with its refusal")
        for probe in sorted(PROBES)
        for answer in (
            (422, {"message": "Validation Failed"}),
            (404, {"message": "Not Found"}),
            (201, {}),
            # A 403 for another reason proves nothing about permissions.
            (403, {"message": "You have exceeded a secondary rate limit"}),
        )
    ),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_PROOFS)
def test_each_untrue_statement_stops_before_the_test_status(
    changes: dict, reason: str
) -> None:
    github = GitHub(changes)
    with pytest.raises(app.Refused, match=reason):
        app.check(given(), pem(), github, NOW)
    assert github.made("POST", STATUS_PATH) == []
    assert len(github.made(*REVOKE)) == len(github.made("POST", TOKENS_PATH))


@pytest.mark.parametrize(
    "author",
    [
        {"type": "User"},
        {"login": "axiom-candidate-review"},
        {"login": "github-actions[bot]"},
        {"id": None},
    ],
)
def test_the_proof_refuses_another_author(author: dict) -> None:
    github = GitHub({("POST", STATUS_PATH): _creator(**author)})
    with pytest.raises(app.Refused, match="another author"):
        app.check(given(), pem(), github, NOW)
    assert github.calls[-1][:2] == REVOKE


@pytest.mark.parametrize("number", ["", "0", "12a", "1200/../1", "-1"])
def test_the_proof_refuses_an_input_that_is_not_a_number(number: str) -> None:
    github = GitHub()
    with pytest.raises(app.Refused, match="not a number"):
        app.check(given(PULL_REQUEST=number), pem(), github, NOW)
    assert github.calls == []


@pytest.mark.parametrize("changes", [{"GITHUB_REF": "refs/heads/x"}, *NOT_AN_OWNER])
def test_the_proof_runs_only_on_main_and_for_an_owner(changes: dict) -> None:
    github = GitHub()
    with pytest.raises(app.Refused, match="only by a dispatch|signing owner"):
        app.check(given(**changes), pem(), github, NOW)
    assert github.calls == []


# --- settings ------------------------------------------------------------------


def test_the_settings_of_the_owners_steps_are_accepted() -> None:
    github = GitHub()
    (line,) = app.settings(given(), "", github, NOW)
    assert "main only" in line
    assert [call[:2] for call in github.calls] == [
        ("GET", ENVIRONMENT_PATH),
        ("GET", POLICIES_PATH),
    ]


@pytest.mark.parametrize("outside", ["true", "", "False", "x"])
def test_a_key_outside_the_environment_refuses(outside: str) -> None:
    """The key is saved as a repository or organization secret."""

    github = GitHub()
    with pytest.raises(app.Refused, match="without an environment"):
        app.settings(given(KEY_OUTSIDE_ENVIRONMENT=outside), "", github, NOW)
    with pytest.raises(app.Refused, match="without an environment") as caught:
        app.settings(given(), pem(), github, NOW)
    assert github.calls == []
    _no_secret(str(caught.value))


def _policies(*items: tuple[str, str]) -> dict:
    return {
        ("GET", POLICIES_PATH): (
            200,
            {"branch_policies": [{"name": name, "type": kind} for name, kind in items]},
        )
    }


@pytest.mark.parametrize(
    "changes",
    [
        {("GET", ENVIRONMENT_PATH): (404, {"message": "Not Found"})},
        {("GET", ENVIRONMENT_PATH): (403, {"message": "x"})},
        # Every branch may use the environment.
        {
            ("GET", ENVIRONMENT_PATH): (
                200,
                ENVIRONMENT_ANSWER | {"deployment_branch_policy": None},
            )
        },
        {
            ("GET", ENVIRONMENT_PATH): (
                200,
                ENVIRONMENT_ANSWER | {"can_admins_bypass": True},
            )
        },
        {
            ("GET", ENVIRONMENT_PATH): (
                200,
                {
                    name: value
                    for name, value in ENVIRONMENT_ANSWER.items()
                    if name != "can_admins_bypass"
                },
            )
        },
        _policies(),
        _policies(("*", "branch")),
        _policies(("main", "tag")),
        _policies(("main", "branch"), ("release", "branch")),
        {("GET", POLICIES_PATH): (200, [])},
        {("GET", POLICIES_PATH): (403, None)},
    ],
)
def test_an_environment_with_weaker_rules_refuses(changes: dict) -> None:
    with pytest.raises(app.Refused):
        app.settings(given(), "", GitHub(changes), NOW)


# --- The plan job --------------------------------------------------------------


@pytest.fixture
def app_enrolled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gate, "TRUSTED_REVIEW_PUBLISHERS", {BOT_ID: gate.AppPublisher(BOT)}
    )


def expected_of(records: list, binding: dict | None = None) -> tuple[str, str]:
    """The state and description that the review machine dispatches."""

    if binding is not None:
        digest = crs.replacement_review_digest(records[0], binding)
        return "success", crs.REPLACEMENT_DESCRIPTION_PREFIX + digest
    passed = all(record["status"] == "passed" for record in records)
    return (
        "success" if passed else "failure",
        gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest(records),
    )


def make_plan(
    tmp_path: Path,
    api,
    repo: Path,
    head: str,
    binding: str = "",
    expected: tuple[str, str] | None = None,
) -> dict:
    return planner.plan(
        expected=expected or expected_of([cases.record()]),
        pull_request=3556,
        head=head,
        repo=repo,
        binding=binding,
        scratch=tmp_path,
        api=api,
    )


def test_nobody_is_enrolled_so_the_plan_job_reads_no_candidate(
    tmp_path: Path,
) -> None:
    assert crs.enrolled_app() is None
    api = cases.scripted_api(HEAD)
    with pytest.raises(crs.PublishRefused, match="not exactly one"):
        make_plan(tmp_path, api, tmp_path, HEAD)
    assert api.calls == []


def test_the_plan_is_the_one_the_key_program_and_the_reader_accept(
    app_enrolled: None, tmp_path: Path
) -> None:
    repo, head = cases.checkout(tmp_path)
    made = make_plan(tmp_path, cases.scripted_api(head), repo, head)
    assert made["payload"] == {
        "context": "axiom/candidate-review",
        "state": "success",
        "description": gate.REVIEW_DESCRIPTION_PREFIX
        + gate.records_digest([cases.record()]),
    }
    assert app.read_publication(json.dumps(made)) == made
    # The status that GitHub then lists is a trusted one.
    entry = made["payload"] | {"creator": made["creator"] | {"type": "Bot"}}
    statuses, complete = crs.read_statuses(
        cases.pages([entry]), planner.REPOSITORY, head
    )
    assert complete is True
    assert len(crs.trusted_review_statuses(statuses)) == 1


def test_a_failed_review_is_planned_as_failure(
    app_enrolled: None, tmp_path: Path
) -> None:
    repo, head = cases.checkout(tmp_path)
    failed = cases.record(output=cases.records.FAIL)
    api = cases.scripted_api(head, body=crr.render_blocks([failed]))
    made = make_plan(tmp_path, api, repo, head, expected=expected_of([failed]))
    assert made["payload"]["state"] == "failure"


def test_a_body_that_changed_after_the_dispatch_is_not_planned(
    app_enrolled: None, tmp_path: Path
) -> None:
    """The review failed; the body then shows a passed record of the same
    bytes, written by hand. The dispatch still names the failure."""

    repo, head = cases.checkout(tmp_path)
    failed = cases.record(output=cases.records.FAIL)
    forged = cases.scripted_api(head, body=crr.render_blocks([cases.record()]))
    with pytest.raises(crs.PublishRefused, match="another result"):
        make_plan(tmp_path, forged, repo, head, expected=expected_of([failed]))
    passed_state = ("success", expected_of([failed])[1])
    with pytest.raises(crs.PublishRefused, match="another result"):
        make_plan(tmp_path, forged, repo, head, expected=passed_state)
    with pytest.raises(crs.PublishRefused, match="another result"):
        make_plan(tmp_path, forged, repo, head, expected=("", ""))


def test_a_replacement_binding_is_planned_through_the_same_function(
    app_enrolled: None, tmp_path: Path
) -> None:
    repo, head = cases.checkout(tmp_path)
    binding = cases.replacement_binding()
    made = make_plan(
        tmp_path,
        cases.scripted_api(head),
        repo,
        head,
        json.dumps(binding),
        expected_of([cases.record()], binding),
    )
    assert made["payload"]["description"] == (
        crs.REPLACEMENT_DESCRIPTION_PREFIX
        + crs.replacement_review_digest(cases.record(), binding)
    )
    with pytest.raises(crs.PublishRefused, match="not readable JSON"):
        make_plan(tmp_path, cases.scripted_api(head), repo, head, "{")


def test_the_plan_job_refuses_what_the_publisher_refuses(
    app_enrolled: None, tmp_path: Path
) -> None:
    repo, head = cases.checkout(tmp_path)
    trusted = {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": "failure",
        "description": None,
        "creator": {"id": BOT_ID, "login": BOT, "type": "Bot"},
    }
    for changes, reason in (
        ({"body": "no record"}, "exactly one plain JSON review record|1 to"),
        ({"statuses": [trusted]}, "already has a review status"),
        ({"statuses": RuntimeError("x")}, "not completely read"),
        ({"pull": {"state": "closed"}}, "not open"),
        ({"pull": {"head": {"sha": "c" * 40}}}, "not this head"),
    ):
        with pytest.raises(crs.PublishRefused, match=reason):
            make_plan(tmp_path, cases.scripted_api(head, **changes), repo, head)


def test_two_enrolled_apps_are_not_one(monkeypatch: pytest.MonkeyPatch) -> None:
    one = {BOT_ID: gate.AppPublisher(BOT)}
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", one)
    assert crs.enrolled_app() == crs.Publisher(BOT_ID, BOT, "Bot")
    monkeypatch.setattr(
        gate, "TRUSTED_REVIEW_PUBLISHERS", one | {5: gate.AppPublisher("other[bot]")}
    )
    assert crs.enrolled_app() is None
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {OWNER_ID: OWNER})
    assert crs.enrolled_app() is None


def sender(**changes: object) -> dict:
    return {"sender": {"id": OWNER_ID, "login": OWNER, "type": "User"} | changes}


def test_an_enrolled_owner_may_dispatch_the_plan() -> None:
    assert planner.require_owner_dispatch(given(), sender()) == OWNER


@pytest.mark.parametrize(
    ("changes", "event"),
    [
        ({}, sender(id=7, login="contributor")),
        ({}, sender(login="contributor")),
        ({}, sender(id=7)),
        ({}, sender(id=str(OWNER_ID))),
        ({}, sender(type="Bot")),
        ({}, {}),
        ({}, None),
        ({"GITHUB_ACTOR": "contributor"}, sender()),
        ({"GITHUB_TRIGGERING_ACTOR": "contributor"}, sender()),
        ({"GITHUB_RUN_ATTEMPT": "2"}, sender()),
        ({"GITHUB_REF": "refs/heads/x"}, sender()),
        ({"GITHUB_EVENT_NAME": "schedule"}, sender()),
        ({"GITHUB_REPOSITORY": "someone/axiom-encode"}, sender()),
    ],
)
def test_a_dispatch_by_anyone_else_is_refused(changes: dict, event: object) -> None:
    """A contributor can write a passed record into a pull request body by hand;
    the App must not turn it into a trusted status."""

    with pytest.raises(crs.PublishRefused):
        planner.require_owner_dispatch(given(**changes), event)


def test_the_plan_script_writes_the_output_of_the_job(
    app_enrolled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, head = cases.checkout(tmp_path)
    event, output = tmp_path / "event.json", tmp_path / "output"
    event.write_text(json.dumps(sender()), encoding="utf-8")
    api = cases.scripted_api(head)
    tokens: list[object] = []

    def github_json(path: str, *, token: str | None = None) -> object:
        tokens.append((token, planner.READ_TOKEN_VARIABLE in os.environ))
        return api(path)

    monkeypatch.setattr(reviewed_pr_admission, "github_json", github_json)
    for name, value in given(
        GITHUB_EVENT_PATH=str(event),
        GITHUB_OUTPUT=str(output),
        PULL_REQUEST="3556",
        HEAD_SHA=head,
        EXPECTED_DESCRIPTION=expected_of([cases.record()])[1],
    ).items():
        monkeypatch.setenv(name, value)
    shown = io.StringIO()
    with contextlib.redirect_stdout(shown):
        assert planner.main(["--repo", str(repo)]) == 0
    assert tokens and set(tokens) == {(READ_TOKEN, False)}
    (line,) = output.read_text(encoding="utf-8").splitlines()
    name, _, value = line.partition("=")
    assert name == "publication"
    assert app.read_publication(value)["head"] == head

    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {})
    output.unlink()
    with contextlib.redirect_stderr(shown):
        assert planner.main(["--repo", str(repo)]) == 1
    assert not output.exists()


# --- The review machine's side: --through-app ----------------------------------

OWNER_ACCOUNT = {"id": OWNER_ID, "login": OWNER, "type": "User"}


class Machine:
    """One review machine: a checkout, a ledger and a scripted GitHub.

    A dispatch runs the real plan and the real key program at once, on the body
    that the pull request shows then.
    """

    def __init__(self, folder: Path, records: list | None = None) -> None:
        self.folder = folder
        self.repo, self.head = cases.checkout(folder)
        self.records = records or [cases.record()]
        self.body = crr.render_blocks(self.records)
        self.statuses: list[dict] = []
        self.dispatches: list[dict] = []
        self.sleeps: list[float] = []
        self.user: object = OWNER_ACCOUNT
        self.runs = True
        self.on_dispatch = lambda: None
        self.errors: list[str] = []

    @property
    def ledger(self) -> Path:
        return self.folder / "ledger.json"

    def api(self, path: str, *, method: str = "GET", fields: dict | None = None):
        if path == cases.script.APP_WORKFLOW:
            assert method == "POST"
            self.dispatches.append(fields)
            self.on_dispatch()
            if self.runs:
                self.run_workflow(fields)
            return None
        assert method == "GET", "the review machine writes no status itself"
        return cases.scripted_api(
            self.head, user=self.user, body=self.body, statuses=self.statuses
        )(path)

    def run_workflow(self, sent: dict) -> None:
        inputs = {
            name.removeprefix("inputs[").removesuffix("]"): value
            for name, value in sent.items()
            if name != "ref"
        }
        try:
            made = planner.plan(
                pull_request=int(inputs["pull_request"]),
                head=inputs["head"],
                repo=self.repo,
                binding=inputs["replacement_binding"],
                scratch=self.folder,
                api=self.api,
                expected=(inputs["expected_state"], inputs["expected_description"]),
            )
            path = f"/repos/{app.RULESPEC}/statuses/{self.head}"

            def store(payload):
                creator = {"id": BOT_ID, "login": BOT, "type": "Bot"}
                self.statuses.insert(0, payload | {"creator": creator})
                return 201, self.statuses[0]

            app.publish(
                given(
                    PUBLICATION_JSON=json.dumps(made),
                    HEAD_SHA=inputs["head"],
                    EXPECTED_STATE=inputs["expected_state"],
                    EXPECTED_DESCRIPTION=inputs["expected_description"],
                ),
                pem(),
                GitHub({("POST", path): store}),
                NOW,
            )
        except (crs.PublishRefused, app.Refused) as exc:
            self.errors.append(str(exc))

    def publish(self, records: list | None = None, **changes: object) -> dict:
        files = []
        for index, record in enumerate(records or self.records):
            files.append(self.folder / f"record-{index}.json")
            files[-1].write_text(json.dumps(record), encoding="utf-8")
        return cases.script.publish(
            **{
                "repository": app.RULESPEC,
                "pull_request": 3556,
                "head": self.head,
                "repo": self.repo,
                "record_files": files,
                "ledger_path": self.ledger,
                "api": self.api,
                "new_ledger": not self.ledger.exists(),
                "through_app": True,
                "sleep": self.sleeps.append,
            }
            | changes
        )

    def entries(self) -> list:
        return json.loads(self.ledger.read_text(encoding="utf-8"))["entries"]


def test_the_review_machine_records_dispatches_and_reads_back_once(
    app_enrolled: None, tmp_path: Path
) -> None:
    machine = Machine(tmp_path)
    held: list[int] = []
    # The ledger is on disk before the dispatch.
    machine.on_dispatch = lambda: held.append(len(machine.entries()))
    payload = machine.publish()
    state, description = expected_of([cases.record()])
    assert held == [1]
    assert machine.dispatches == [
        {
            "ref": "main",
            "inputs[pull_request]": "3556",
            "inputs[head]": machine.head,
            "inputs[expected_state]": state,
            "inputs[expected_description]": description,
            "inputs[replacement_binding]": "",
        }
    ]
    assert machine.errors == []
    assert (payload["state"], payload["description"]) == (state, description)
    assert machine.sleeps == [cases.script.READ_BACK_SECONDS]


def test_a_failed_review_and_a_replacement_go_through_the_app(
    app_enrolled: None, tmp_path: Path
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    machine = Machine(tmp_path / "a", [cases.record(output=cases.records.FAIL)])
    assert machine.publish()["state"] == "failure"
    assert machine.statuses[0]["state"] == "failure"

    machine = Machine(tmp_path / "b")
    binding = cases.replacement_binding()
    file = tmp_path / "binding.json"
    file.write_text(json.dumps(binding, indent=2), encoding="utf-8")
    payload = machine.publish(replacement_binding_file=file)
    assert payload["description"] == expected_of([cases.record()], binding)[1]
    assert machine.statuses[0]["description"] == payload["description"]


def test_a_body_changed_after_the_dispatch_gives_no_status(
    app_enrolled: None, tmp_path: Path
) -> None:
    failed = cases.record(output=cases.records.FAIL)
    machine = Machine(tmp_path, [failed])
    honest = machine.body

    def forge() -> None:
        machine.body = crr.render_blocks([cases.record()])

    machine.on_dispatch = forge
    with pytest.raises(crs.PublishRefused, match="not on the head yet"):
        machine.publish()
    assert machine.statuses == []
    assert "another result" in machine.errors[0]

    # The body is right again: the same record is safe to publish again.
    machine.body, machine.on_dispatch = honest, lambda: None
    before = machine.entries()
    assert machine.publish()["state"] == "failure"
    assert machine.entries() == before
    assert len(machine.statuses) == 1


def test_a_repeat_after_the_status_is_there_dispatches_nothing(
    app_enrolled: None, tmp_path: Path
) -> None:
    machine = Machine(tmp_path)
    first = machine.publish()
    ledger = machine.ledger.read_bytes()
    assert machine.publish() == first
    assert len(machine.dispatches) == 1
    assert len(machine.sleeps) == 1
    assert machine.ledger.read_bytes() == ledger


def test_a_late_run_and_a_repeat_give_one_status(
    app_enrolled: None, tmp_path: Path
) -> None:
    """The first run is still queued when the command is repeated."""

    machine = Machine(tmp_path)
    machine.runs = False
    for _ in range(2):
        with pytest.raises(crs.PublishRefused, match="not on the head yet"):
            machine.publish()
    assert len(machine.entries()) == 1
    for sent in machine.dispatches:
        machine.run_workflow(sent)
    assert len(machine.statuses) == 1
    assert "already has a review status" in machine.errors[0]
    assert machine.publish()["state"] == "success"


def test_the_ledger_stops_a_second_review_before_a_dispatch(
    app_enrolled: None, tmp_path: Path
) -> None:
    failed = cases.record(output=cases.records.FAIL)
    machine = Machine(tmp_path, [failed])
    machine.publish()
    # A second review of the same bytes, on a head without a status.
    machine.statuses = []
    machine.body = crr.render_blocks([cases.record()])
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        machine.publish([cases.record()])
    assert len(machine.dispatches) == 1


def test_another_trusted_status_on_the_head_refuses(
    app_enrolled: None, tmp_path: Path
) -> None:
    machine = Machine(tmp_path)
    creator = {"id": BOT_ID, "login": BOT, "type": "Bot"}
    state, description = expected_of([cases.record()])
    right = {"context": gate.REVIEW_STATUS_CONTEXT, "creator": creator}
    right |= {"state": state, "description": description}
    for statuses in (
        [right | {"state": "failure"}],
        [right | {"description": "records-sha256:" + "0" * 64}],
        [right, right],
    ):
        machine.statuses = statuses
        with pytest.raises(crs.PublishRefused, match="another review status"):
            machine.publish()
    assert machine.dispatches == []


def test_the_app_mode_is_closed_while_no_app_is_enrolled(tmp_path: Path) -> None:
    machine = Machine(tmp_path)
    calls: list[str] = []
    with pytest.raises(crs.PublishRefused, match="not exactly one GitHub App"):
        machine.publish(api=calls.append)
    assert calls == []
    # The review was made, so it counts.
    assert len(machine.entries()) == 1


@pytest.mark.parametrize(
    "user",
    [
        {"id": 7, "login": "contributor", "type": "User"},
        OWNER_ACCOUNT | {"login": "contributor"},
        OWNER_ACCOUNT | {"type": "Bot"},
        {"id": BOT_ID, "login": BOT, "type": "Bot"},
    ],
)
def test_the_app_mode_needs_a_signing_owner(
    app_enrolled: None, tmp_path: Path, user: dict
) -> None:
    machine = Machine(tmp_path)
    machine.user = user
    with pytest.raises(crs.PublishRefused, match="not an enrolled signing owner"):
        machine.publish()
    assert machine.dispatches == []


def test_the_app_mode_is_for_the_apps_one_repository(
    app_enrolled: None, tmp_path: Path
) -> None:
    machine = Machine(tmp_path)
    with pytest.raises(crs.PublishRefused, match="only on"):
        machine.publish(repository="TheAxiomFoundation/rulespec-uk")
    assert machine.dispatches == []


def test_gh_api_reads_a_dispatch_answer_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for text, value in (("", None), ("\n", None), ('{"a": 1}', {"a": 1})):
        done = subprocess.CompletedProcess([], 0, stdout=text, stderr="")

        @hides_environment
        def run(*_args, done=done, **_options):
            return done

        monkeypatch.setattr(cases.script.subprocess, "run", run)
        assert cases.script.gh_api("/x", method="POST", fields={"ref": "main"}) == value


def test_gh_api_reports_the_error_of_gh_and_not_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for text, shown in (
        ("gh: Not Found (HTTP 404)\n", "gh: Not Found (HTTP 404)"),
        ("", "exit 1"),
    ):
        done = subprocess.CompletedProcess([], 1, stdout='{"a": 1}', stderr=text)

        @hides_environment
        def run(*_args, done=done, **_options):
            return done

        monkeypatch.setattr(cases.script.subprocess, "run", run)
        with pytest.raises(RuntimeError) as caught:
            cases.script.gh_api(
                "/x", method="POST", fields={"inputs[replacement_binding]": "long"}
            )
        assert str(caught.value) == f"POST /x failed: {shown}"
