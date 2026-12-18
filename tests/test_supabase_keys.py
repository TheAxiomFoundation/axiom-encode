"""Exercise the registry and SDK request paths with synthetic project keys."""

import io
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import supabase
import yaml

from axiom_encode import ci_parity, local_run_sync, supabase_sync
from axiom_encode.live_run_telemetry import LiveRunTelemetry
from benchmarks.verifier.real_defects_v0.tools import build_real_defects as builder
from scripts import verify_real_defects as verifier

ROOT = Path(__file__).resolve().parents[1]
URL = "https://project.invalid"
LEGACY = "header.payload.sig"
SECRET = "sb_secret_test"
PUBLIC = "sb_publishable_test"


def registry_headers(key):
    headers = {"apikey": key}
    if key == LEGACY:
        headers["Authorization"] = f"Bearer {key}"
    return {**headers, "Accept-Profile": "corpus"}


def test_ci_registry_headers(tmp_path):
    toolchain = SimpleNamespace(
        corpus_release="test", corpus_release_content_sha256="a" * 64
    )
    for key in (LEGACY, PUBLIC, SECRET):
        caller = SimpleNamespace(
            inputs={
                "corpus-release-registry-url": URL,
                "corpus-release-registry-anon-key": key,
            },
            release_base_url="",
        )
        fetch = Mock(side_effect=OSError(f"bad header {key}"))
        with pytest.raises(ValueError) as error:
            ci_parity.acquire_workflow_release_object(
                Mock(), toolchain, tmp_path, caller, offline=False, fetcher=fetch
            )
        assert fetch.call_args.args[1] == registry_headers(key)
        assert key not in str(error.value)
        assert error.value.__suppress_context__


@pytest.mark.parametrize("listing", [True, False], ids=["build", "verify"])
def test_benchmark_registry_headers(monkeypatch, tmp_path, listing):
    content = {"git": {"commit": "test"}}
    digest = verifier.canonical_content_sha256(content)
    payload = {"release": "test", "content": content, "content_sha256": digest}
    rows = [] if listing else [{"release_object": payload}]
    monkeypatch.setenv(verifier.REGISTRY_URL_ENV, URL)
    for index, key in enumerate((LEGACY, PUBLIC, SECRET)):
        monkeypatch.setenv(verifier.REGISTRY_KEY_ENV, key)
        fetch = Mock(return_value=io.BytesIO(json.dumps(rows).encode()))
        monkeypatch.setattr(urllib.request, "urlopen", fetch)
        if listing:
            builder.list_registry_releases("test", tmp_path / str(index))
        else:
            verifier.fetch_release_object("test", digest, None)
        assert fetch.call_args.args[0].headers == {
            name.capitalize(): value for name, value in registry_headers(key).items()
        }


@pytest.mark.parametrize(
    ("workflow", "variable"),
    [
        ("prepare-all-state-snap-queue", "CORPUS_READ_KEY"),
        ("validate-snap-queue-activation", "SUPABASE_ANON_KEY"),
    ],
)
def test_queue_registry_headers(workflow, variable, tmp_path):
    document = yaml.safe_load(
        (ROOT / ".github/workflows" / f"{workflow}.yml").read_text()
    )
    job = next(iter(document["jobs"].values()))
    script = next(
        s["run"] for s in job["steps"] if "/rest/v1/release_objects" in s.get("run", "")
    )
    request = script[
        script.index('url="${SUPABASE_URL') : script.index("jq -e 'if length")
    ]
    # Only Bash and a fake curl are on PATH. Compare in the child without logging headers.
    (tmp_path / "bash").symlink_to(shutil.which("bash"))
    curl = tmp_path / "curl"
    curl.write_text("""#!/usr/bin/env bash
set -eu
headers=()
while (( $# )); do
    if [[ $1 == --header ]]; then headers+=("$2"); shift; fi
    shift
done
IFS=$'\\n'
[[ "${headers[*]}" == "$EXPECTED" ]] || exit 1
echo checked
""")
    curl.chmod(0o755)
    for key in (LEGACY, PUBLIC, SECRET):
        result = subprocess.run(
            [str(tmp_path / "bash"), "-euc", request],
            cwd=ROOT,
            env={
                "PATH": str(tmp_path),
                variable: key,
                "SUPABASE_URL": URL,
                "RELEASE_NAME": "test",
                "RELEASE_SHA": "test",
                "response": "unused",
                "EXPECTED": "\n".join(
                    f"{k}: {v}" for k, v in registry_headers(key).items()
                ),
            },
            capture_output=True,
        )
        assert result.returncode == 0
        assert result.stdout == b"checked\n" and not result.stderr


@pytest.mark.parametrize("path", ["read", "local", "live"])
def test_sdk_request_headers(monkeypatch, path):
    requests = []

    def send(self, request, **kwargs):
        requests.append(request.headers.raw)
        return httpx.Response(200, json=[{"id": "test"}], request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_URL", URL)
    monkeypatch.delenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", raising=False)

    def exercise():
        if path == "read":
            supabase_sync.fetch_runs_from_supabase()
        elif path == "local":
            plan = local_run_sync.SyncPlan(rows=[{"id": "test"}])
            client = local_run_sync.get_supabase_client()
            assert local_run_sync.write_rows(plan, client)["written"] == 1
        else:
            live = LiveRunTelemetry(
                citation="test", backend="test", model="test", encoder_version="test"
            )
            assert live._start_direct()
            live._send_direct("finish", {"status": "completed"})

    for key in (LEGACY, PUBLIC if path == "read" else SECRET):
        setting = "ANON" if path == "read" else "SECRET"
        monkeypatch.setenv(f"AXIOM_ENCODE_SUPABASE_{setting}_KEY", key)
        # Compare every header with the unmodified installed SDK.
        with monkeypatch.context() as patch:

            def raw(**kwargs):
                return supabase.create_client(URL, key)

            patch.setattr(supabase_sync, "get_supabase_client", raw)
            patch.setattr(local_run_sync, "get_supabase_client", raw)
            exercise()
        expected = [
            [
                (k, v)
                for k, v in headers
                if key == LEGACY or k.lower() != b"authorization"
            ]
            for headers in requests
        ]
        requests.clear()
        exercise()
        assert requests == expected
        assert len(requests) == (2 if path == "live" else 1)
        for headers in requests:
            assert httpx.Headers(headers)["apikey"] == key
            assert httpx.Headers(headers).get("authorization") == (
                f"Bearer {key}" if key == LEGACY else None
            )
        requests.clear()


def test_sdk_keeps_user_authorization(monkeypatch):
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_URL", URL)
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", SECRET)
    user = "Bearer user.token.sig"
    for authorization, expected in [(user, user), (f"Bearer {SECRET}", None)]:
        client = supabase.create_client(URL, SECRET)
        client.options.headers["Authorization"] = authorization
        monkeypatch.setattr(supabase_sync, "create_client", lambda url, key: client)
        headers = supabase_sync.get_supabase_client().options.headers
        assert headers.get("Authorization") == expected


def test_local_sync_refuses_project_keys():
    assert local_run_sync.privacy_violations({"note": "sb_123"}, ()) == []
    for key in (PUBLIC, SECRET):
        assert local_run_sync.privacy_violations({"note": key}, ()) == [
            "auth_material:api_key"
        ]


# Made-up strings in the shape of the two project key formats and of a
# personal access token; not real keys. Built at run time so that no
# key-shaped literal is in the source.
KEY_SHAPED = tuple(
    prefix + body
    for prefix, body in (
        ("sb_publishable_", "Q7xvT2mNcR9pLw4KdY8sFb_3hJk1ZeA"),
        ("sb_secret_", "Vn5cK8rTq2LwXe9HbZ4pMj_7GdUa0Ys"),
        ("sb_secret-", "Vn5cK8rTq2LwXe9HbZ4pMj"),
        ("sbp_", "3f9a1c7e5b2d8046af1e9c3b7d5a2f8e0c4b6a19"),
    )
)


@pytest.mark.parametrize("key", KEY_SHAPED)
def test_local_sync_refuses_key_shaped_text(key):
    for text in (key, f"apikey {key} in a log line", json.dumps({"k": key})):
        assert local_run_sync.privacy_violations({"note": text}, ()) == [
            "auth_material:api_key"
        ]


@pytest.mark.parametrize(
    "text",
    [
        # Bill names in rule names and citation paths are not keys.
        "sb_1383_organic_waste_reduction_target",
        "us-ca/statute/sb-1383-short-lived-climate-pollutants",
        "sb_9_2021_lot_split_minimum_parcel_size",
        "us-ca/legislation/sb-951-paid-family-leave-wage-replacement",
        "us-tx/session-laws/sb-1-2023-property-tax-relief-homestead",
        "rule sb_1162_pay_scale_disclosure_employer_threshold applies",
        # A bare ``sb`` prefix is not a key without digits either.
        "sb_secretary_of_state_filing_deadline",
        "sb_publication_requirements_for_public_notices",
    ],
)
def test_local_sync_keeps_bill_names(text):
    assert local_run_sync.privacy_violations({"note": text}, ()) == []


def test_registry_and_sdk_errors_hide_project_keys(monkeypatch, capsys):
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_URL", URL)
    monkeypatch.setenv(verifier.REGISTRY_URL_ENV, URL)
    for key in (LEGACY, SECRET):
        monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", key)
        monkeypatch.setenv(verifier.REGISTRY_KEY_ENV, key)
        fail = Mock(side_effect=ValueError(f"invalid header {key}"))
        monkeypatch.setattr(urllib.request, "urlopen", fail)
        monkeypatch.setattr(httpx.Client, "send", fail)
        with pytest.raises(ValueError) as registry:
            verifier.fetch_release_object("test", "a" * 64, None)
        with pytest.raises(ValueError) as sdk:
            supabase_sync.fetch_runs_from_supabase()
        for error in (registry, sdk):
            assert key not in str(error.value)
            assert error.value.__suppress_context__
        client = supabase_sync.get_supabase_client()
        assert not supabase_sync.upsert_encoding_run_payload(client, {"id": "test"})
        live = LiveRunTelemetry(
            citation="test", backend="test", model="test", encoder_version="test"
        )
        assert not live._start_direct()
        output = capsys.readouterr()
        assert key not in output.out + output.err
