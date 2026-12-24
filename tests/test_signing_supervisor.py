"""Integration and adversarial tests for the compiled signing supervisor."""

from __future__ import annotations

import hashlib
import json
import os
import re
import select
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tarfile
import threading
from base64 import b64decode, b64encode
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from unittest.mock import patch

import _cffi_backend
import cryptography
import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import __version__
from axiom_encode.cli import (
    APPLIED_ENCODING_MANIFEST_SCHEMA,
    APPLIED_ENCODING_MODEL_TOOL,
    _sign_applied_encoding_manifest,
)
from axiom_encode.corpus_resolver import MAX_RELEASE_OBJECT_BYTES
from axiom_encode.harness.dependency_stubs import validate_explicit_context_file
from axiom_encode.harness.evals import resolve_corpus_source_unit
from scripts import prepare_signed_backfill as compatibility_backfill
from scripts import provision_verification_supervisor as provisioner
from scripts.prepare_signed_backfill import parse_canonical_refresh_bundle
from tests.environment_assertions import (
    Names,
    environment_variable,
    hides_environment,
)
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
    TEST_EVAL_PUBLIC_KEY_B64,
    install_test_eval_evidence_keys,
)
from tests.process_limits import HANG_TIMEOUT_SECONDS, run_with_progress_timeout
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    bind_test_corpus_release,
)
from tests.signing_broker_fixtures import SigningBrokerFixture
from tests.test_cli import TestCmdEncode as _TestCmdEncode
from tests.test_signing_app_token import switched_token

ROOT = Path(__file__).parents[1]
SUPERVISOR_PACKAGE = "./cmd/axiom-encode-signing-supervisor"
PRIVATE_ENV_NAMES = (
    "AXIOM_ENCODE_APPLY_SIGNING_KEY",
    "AXIOM_ENCODE_APPLY_SIGNING_PRIVATE_KEY",
    "AXIOM_ENCODE_EVAL_SIGNING_PRIVATE_KEY",
)
PUBLIC_ENV_NAMES = (
    "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY",
    "AXIOM_ENCODE_EVAL_SIGNING_PUBLIC_KEY",
    "AXIOM_CORPUS_RELEASE_PUBLIC_KEY",
)
SIGNATURE_DOMAIN = b"axiom-encode/external-signer-sign/v2\0"
# Consumer steps get the expanded source bundle input as a file path and sha256.
SOURCE_BUNDLE_FILE_ENV = {
    "ATOMIC_SOURCE_JSON_FILE": "${{ steps.source_bundle_input.outputs.path }}",
    "ATOMIC_SOURCE_JSON_SHA256": "${{ steps.source_bundle_input.outputs.sha256 }}",
}
SOURCE_BUNDLE_LOADER = (
    'test -r "${ATOMIC_SOURCE_JSON_FILE:?}"\n'
    "IFS= read -r -d '' ATOMIC_SOURCE_JSON < \"$ATOMIC_SOURCE_JSON_FILE\" || true\n"
)


def _reads_source_bundle_file(step: dict) -> bool:
    """The step gets the verified file, never the raw input variable."""
    env = step.get("env", {})
    return (
        all(env.get(name) == value for name, value in SOURCE_BUNDLE_FILE_ENV.items())
        and "ATOMIC_SOURCE_JSON" not in env
        and "SOURCE_BUNDLE_JSON" not in env
    )


@hides_environment
def _with_source_bundle_file(env, directory: Path) -> Names:
    """Hand a step the source bundle input the way the workflow does.

    The workflow expands ``source_bundle_json`` once into a file and passes
    consumer steps only its path and sha256 (``ATOMIC_SOURCE_JSON_FILE`` and
    ``ATOMIC_SOURCE_JSON_SHA256``). A fixture that sets ``ATOMIC_SOURCE_JSON``
    and names no file gets that exact text written to a file, and the variable
    replaced by the file's path and sha256.
    """
    if "ATOMIC_SOURCE_JSON" not in env or env.get("ATOMIC_SOURCE_JSON_FILE"):
        return Names(env)
    data = env["ATOMIC_SOURCE_JSON"].encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    path = Path(directory) / f"source-bundle-input-{digest}.json"
    path.write_bytes(data)
    environment = {
        name: value for name, value in env.items() if name != "ATOMIC_SOURCE_JSON"
    }
    environment["ATOMIC_SOURCE_JSON_FILE"] = str(path)
    environment["ATOMIC_SOURCE_JSON_SHA256"] = digest
    return Names(environment)


@hides_environment
def _run_targeted_inline_package(*args, **kwargs):
    """Give legacy packaging fixtures the workflow event present on a real runner."""
    # The packaging fragment runs after the step's source bundle loader, which
    # exports ATOMIC_SOURCE_JSON, so the fixture's variable is passed as it is.
    env = kwargs["env"]
    event_path = Path(kwargs["cwd"]) / "original-inline-workflow-event.json"
    inputs = {
        "citation": env["CITATION"],
        "review_finding": env.get("REVIEW_FINDING", ""),
    }
    assert not inputs["review_finding"].startswith(
        "axiom-producer-review-guidance-ref:"
    )
    event_path.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    env = Names(
        {
            **env,
            "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_SHA": "a" * 40,
            "AXIOM_ENCODER_COMMIT": "b" * 40,
        }
    )
    return subprocess.run(*args, **{**kwargs, "env": env})


def _keypair(seed: bytes) -> tuple[str, Ed25519PrivateKey]:
    private_key = Ed25519PrivateKey.from_private_bytes(seed)
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return b64encode(public_key).decode("ascii"), private_key


@pytest.fixture(scope="session")
def signing_supervisor(tmp_path_factory: pytest.TempPathFactory) -> Path:
    go = shutil.which("go")
    if go is None:
        pytest.skip("Go is required to build the signing supervisor")
    build_dir = tmp_path_factory.mktemp("signing-supervisor-build").resolve()
    binary = build_dir / "axiom-encode-signing-supervisor-test-fixture"
    # Completed packages on stderr renew the ceiling during a cold Go build.
    completed = run_with_progress_timeout(
        [
            go,
            "build",
            "-v",
            "-trimpath",
            "-buildvcs=false",
            "-ldflags=-buildid=",
            "-tags=signing_supervisor_test_fixture",
            "-o",
            str(binary),
            SUPERVISOR_PACKAGE,
        ],
        cwd=ROOT,
        env=Names({**os.environ, "CGO_ENABLED": "0"}),
        timeout=HANG_TIMEOUT_SECONDS,
    )
    completed.check_returncode()
    return binary


@pytest.fixture(scope="session")
def trusted_python_runtime(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    source_interpreter = Path(sys.executable).resolve()
    source_runtime = Path(sys.base_prefix).resolve()
    runtime_root = tmp_path_factory.mktemp("trusted-python-runtime").resolve()
    shutil.copytree(source_runtime, runtime_root, dirs_exist_ok=True, symlinks=False)
    for forbidden in (
        *runtime_root.rglob("*.pth"),
        *runtime_root.rglob("*.egg-link"),
        *runtime_root.rglob("sitecustomize.py"),
        *runtime_root.rglob("usercustomize.py"),
        *runtime_root.rglob("pyvenv.cfg"),
        *runtime_root.rglob("__editable__*"),
    ):
        if forbidden.is_file():
            forbidden.unlink()
    interpreter = runtime_root / source_interpreter.relative_to(source_runtime)
    site_packages = (
        runtime_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    site_packages.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        Path(cryptography.__file__).resolve().parent,
        site_packages / "cryptography",
        dirs_exist_ok=True,
        symlinks=False,
    )
    shutil.copy2(Path(_cffi_backend.__file__).resolve(), site_packages)
    package_root = site_packages / "axiom_encode"
    package_root.mkdir()
    (package_root / "__init__.py").write_text('"""Trusted fixture package."""\n')
    shutil.copy2(ROOT / "src" / "axiom_encode" / "signing_broker.py", package_root)
    shutil.copy2(ROOT / "src" / "axiom_encode" / "retired_apply.py", package_root)
    shutil.copy2(
        ROOT / "src" / "axiom_encode" / "_trusted_signing_bootstrap.py",
        package_root,
    )
    (package_root / "entrypoint.py").write_text(
        """from __future__ import annotations
import json
import os
import subprocess
import sys
from base64 import b64encode

def main():
    from axiom_encode.signing_broker import (
        SigningBrokerError,
        get_signing_broker,
        scrub_private_signing_environment,
    )
    broker = get_signing_broker()
    descriptor = broker._connection.fileno()
    fork_read, fork_write = os.pipe()
    fork_pid = os.fork()
    if fork_pid == 0:
        os.close(fork_read)
        state = {}
        try:
            get_signing_broker()
        except SigningBrokerError:
            state[\"broker\"] = \"closed\"
        else:
            state[\"broker\"] = \"open\"
        try:
            os.fstat(descriptor)
        except OSError:
            state[\"descriptor\"] = \"closed\"
        else:
            state[\"descriptor\"] = \"open\"
        os.write(fork_write, json.dumps(state).encode())
        os._exit(0)
    os.close(fork_write)
    fork_state = json.loads(os.read(fork_read, 4096))
    os.close(fork_read)
    os.waitpid(fork_pid, 0)
    child_code = \"import json,os,sys; fd=int(sys.argv[1]); state='open';\\ntry: os.fstat(fd)\\nexcept OSError: state='closed'\\nprint(json.dumps({'environment':dict(os.environ),'descriptor':state}))\"
    child = subprocess.run(
        [sys.executable, \"-I\", \"-S\", \"-c\", child_code, str(descriptor)],
        check=True,
        capture_output=True,
        text=True,
        env=scrub_private_signing_environment(),
    )
    if os.environ.get("CODEX_HOME"):
        from pathlib import Path
        codex_home = Path(os.environ["CODEX_HOME"])
        codex_auth = codex_home / "auth.json"
        codex_auth_before_refresh = codex_auth.read_text()
        if "--fixture-malformed-refresh" in sys.argv:
            codex_auth.write_text('{"tokens":')
        else:
            codex_auth.write_text(
                json.dumps({"tokens": {
                    "id_token": "test-id",
                    "access_token": "test-access",
                    "refresh_token": "new",
                }}) + "\\n"
            )
    result = {
        \"isolated\": sys.flags.isolated,
        \"no_site\": sys.flags.no_site,
        \"dont_write_bytecode\": sys.dont_write_bytecode,
        \"dont_write_bytecode_flag\": sys.flags.dont_write_bytecode,
        \"package_origin\": __import__(\"axiom_encode\").__file__,
        \"sys_path\": sys.path,
        \"environment\": dict(os.environ),
        \"child\": json.loads(child.stdout),
        \"fork\": fork_state,
        \"capabilities\": sorted(broker.capabilities),
        \"roots\": {
            \"apply\": b64encode(broker.apply_public_key_raw).decode(\"ascii\"),
            \"eval\": b64encode(broker.eval_public_key_raw).decode(\"ascii\"),
            \"corpus_release\": b64encode(
                broker.corpus_release_public_key_raw
            ).decode(\"ascii\"),
            \"corpus_release_keys\": [
                b64encode(public_key).decode(\"ascii\")
                for public_key in broker.corpus_release_public_keys_raw
            ],
        },
    }
    if broker.retired_apply_public_keys_raw:
        result["roots"]["retired_apply_keys"] = [
            b64encode(key).decode("ascii") for key in broker.retired_apply_public_keys_raw
        ]
        result["retired_apply_inventory"] = {
            "schema": "axiom-encode/retired-apply-inventory/v1",
            "repositories": [
                {
                    "repository": repository["repository"],
                    "cutoff_commit": repository["cutoff_commit"],
                    "artifacts": [
                        {
                            "path": artifact["path"],
                            "sha256": artifact["sha256"],
                            "covered_files": [
                                dict(covered) for covered in artifact["covered_files"]
                            ],
                        }
                        for artifact in repository["artifacts"].values()
                    ],
                }
                for repository in broker.retired_apply_inventory.values()
            ],
        }
    if os.environ.get("CODEX_HOME"):
        metadata = codex_home.stat()
        result["codex_home_mode"] = metadata.st_mode & 0o777
        result["codex_home_uid"] = metadata.st_uid
        result["codex_auth_read_path"] = str(codex_auth)
        result["codex_auth_before_refresh"] = codex_auth_before_refresh
    if \"apply_ed25519\" in broker.capabilities:
        result[\"apply_signature\"] = b64encode(
            broker.apply_ed25519_sign(b\"compiled-apply-boundary\")
        ).decode(\"ascii\")
    if \"eval_ed25519\" in broker.capabilities:
        result[\"eval_signature\"] = b64encode(
            broker.eval_ed25519_sign(b\"compiled-eval-boundary\")
        ).decode(\"ascii\")
    if os.environ.get("CODEX_HOME") and "--fixture-wait-for-signal" in sys.argv:
        import select
        reader, writer = os.pipe()
        helper = os.fork()
        if helper == 0:
            os.close(writer)
            os.setpgid(0, 0)
            # Announce readiness only after leaving the private group. Exit
            # on EOF when the supervisor kills the bootstrap, or on timeout.
            print(json.dumps(result, sort_keys=True), flush=True)
            select.select([reader], [], [], 30)
            os._exit(0)
        os.close(reader)
        os.waitpid(helper, 0)
        raise RuntimeError("supervisor did not stop the waiting bootstrap")
    print(json.dumps(result, sort_keys=True))
    broker.close()
    if os.environ.get("CODEX_HOME") and "--fixture-generation-failure" in sys.argv:
        return 7
    return 0
"""
    )
    return interpreter, runtime_root, package_root


@pytest.fixture(scope="session")
def trusted_real_cli_runtime(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Path]:
    """Build a hermetic runtime containing the real CLI and its dependencies."""

    source_interpreter = Path(sys.executable).resolve()
    source_runtime = Path(sys.base_prefix).resolve()
    runtime_root = tmp_path_factory.mktemp("trusted-real-cli-runtime").resolve()
    shutil.copytree(source_runtime, runtime_root, dirs_exist_ok=True, symlinks=False)
    interpreter = runtime_root / source_interpreter.relative_to(source_runtime)
    site_packages = (
        runtime_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    source_site_packages = Path(pytest.__file__).resolve().parents[1]
    shutil.copytree(
        source_site_packages,
        site_packages,
        dirs_exist_ok=True,
        symlinks=False,
        ignore=shutil.ignore_patterns(
            "axiom_encode",
            "*.pth",
            "*.egg-link",
            "sitecustomize.py",
            "usercustomize.py",
            "pyvenv.cfg",
            "__editable__*",
            "__pycache__",
            "*.pyc",
        ),
    )
    for forbidden in (
        *runtime_root.rglob("*.pth"),
        *runtime_root.rglob("*.egg-link"),
        *runtime_root.rglob("sitecustomize.py"),
        *runtime_root.rglob("usercustomize.py"),
        *runtime_root.rglob("pyvenv.cfg"),
        *runtime_root.rglob("__editable__*"),
    ):
        if forbidden.is_file():
            forbidden.unlink()

    package_root = runtime_root / "src" / "axiom_encode"
    shutil.copytree(
        ROOT / "src" / "axiom_encode",
        package_root,
        symlinks=False,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(ROOT / "pyproject.toml", runtime_root)
    shutil.copy2(ROOT / "uv.lock", runtime_root)
    (runtime_root / ".gitignore").write_text(
        "*\n"
        "!/.gitignore\n"
        "!/pyproject.toml\n"
        "!/uv.lock\n"
        "!/src/\n"
        "!/src/axiom_encode/\n"
        "!/src/axiom_encode/**\n"
        "/src/axiom_encode/**/__pycache__/\n"
        "/src/axiom_encode/**/*.pyc\n"
    )

    real_git = shutil.which("git")
    if real_git is None:
        pytest.skip("Git is required for guarded encoder identity verification")
    git_wrapper = interpreter.parent / "git"
    git_wrapper.write_text(
        f"#!{interpreter}\n"
        "import os\n"
        "import sys\n"
        f"git = {str(Path(real_git).resolve())!r}\n"
        "os.execv(git, [git, *sys.argv[1:]])\n"
    )
    git_wrapper.chmod(0o700)

    git_environment = {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(runtime_root),
        "PATH": os.environ.get("PATH", ""),
    }
    subprocess.run(
        [real_git, "init", "--quiet", str(runtime_root)],
        check=True,
        env=git_environment,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            real_git,
            "-C",
            str(runtime_root),
            "add",
            ".gitignore",
            "pyproject.toml",
            "uv.lock",
            "src/axiom_encode",
        ],
        check=True,
        env=git_environment,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            real_git,
            "-c",
            "user.name=Axiom test fixture",
            "-c",
            "user.email=fixture@axiom-foundation.org",
            "-c",
            "core.hooksPath=/dev/null",
            "-C",
            str(runtime_root),
            "commit",
            "--quiet",
            "--no-gpg-sign",
            "-m",
            "Build trusted real CLI fixture",
        ],
        check=True,
        env=git_environment,
        capture_output=True,
        text=True,
    )
    head = subprocess.run(
        [real_git, "-C", str(runtime_root), "rev-parse", "HEAD"],
        check=True,
        env=git_environment,
        capture_output=True,
        text=True,
    ).stdout.strip()
    # Model the root-provisioned runtime end to end: the supervisor sets
    # AXIOM_ENCODE_TRUSTED_RUNTIME=1, so _apply_encoder_execution_identity takes
    # the attestation branch and byte-binds the running package to
    # package_tree_sha256. Record the digest of the runtime's own package and a
    # commit that agrees with the live checkout (the agreement path).
    from axiom_encode.harness.evals import _deterministic_tree_identity

    package_tree_sha256 = _deterministic_tree_identity(
        package_root, excluded_directory_names=frozenset({"__pycache__"})
    )["tree_sha256"]
    (runtime_root / "runtime-attestation.json").write_text(
        json.dumps(
            {
                "schema": "axiom-encode/trusted-runtime-attestation/v1",
                "provisioned_at": "2026-07-18T00:00:00+00:00",
                "axiom_encode": {
                    "origin_repository": "github.com/TheAxiomFoundation/axiom-encode",
                    "commit": head,
                    "version": __version__,
                    "package_tree_sha256": package_tree_sha256,
                },
            }
        )
    )
    return interpreter, runtime_root, package_root


def _runtime_arguments(runtime: tuple[Path, Path, Path]) -> list[str]:
    _interpreter, runtime_root, package_root = runtime
    import_roots = [package_root.parent]
    site_packages = (
        runtime_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if site_packages.is_dir() and site_packages not in import_roots:
        import_roots.append(site_packages)
    arguments = [
        "--trusted-python-runtime-root",
        str(runtime_root),
    ]
    for import_root in import_roots:
        arguments.extend(("--trusted-python-import-root", str(import_root)))
    arguments.extend(("--trusted-python-package-root", str(package_root)))
    return arguments


def _launcher(
    tmp_path: Path, runtime: tuple[Path, Path, Path], body: str | None = None
) -> Path:
    interpreter, _runtime_root, _package_root = runtime
    launcher = tmp_path.resolve() / "axiom-encode"
    launcher.write_text(
        f"#!{interpreter} -I\n"
        + (body if body is not None else "raise SystemExit('launcher executed')\n")
    )
    launcher.chmod(0o700)
    return launcher


def _trust_config(
    tmp_path: Path,
    apply_public: str,
    eval_public: str,
    corpus_release_public: str | None = None,
    corpus_release_public_keys: tuple[str, ...] | None = None,
    retired_apply_public_keys: tuple[str, ...] = (),
    retired_apply_inventory: dict[str, object] | None = None,
) -> Path:
    if corpus_release_public is None:
        corpus_release_public, _private_key = _keypair(b"\x17" * 32)
    path = tmp_path.resolve() / "signing-trust-roots.json"
    payload = {
        "schema": "axiom-encode/signing-trust-roots/v2",
        "apply_ed25519_public_key": apply_public,
        "eval_ed25519_public_key": eval_public,
        "corpus_release_ed25519_public_key": corpus_release_public,
    }
    if corpus_release_public_keys is not None:
        payload["schema"] = "axiom-encode/signing-trust-roots/v3"
        payload.pop("corpus_release_ed25519_public_key")
        payload["corpus_release_ed25519_public_keys"] = corpus_release_public_keys
    if retired_apply_public_keys:
        payload["schema"] = "axiom-encode/signing-trust-roots/v4"
        payload["retired_apply_ed25519_public_keys"] = retired_apply_public_keys
        payload["retired_apply_inventory"] = retired_apply_inventory
    path.write_text(json.dumps(payload, sort_keys=True) + "\n")
    path.chmod(0o600)
    return path


def _write_signed_corpus_release(
    corpus_root: Path,
    *,
    release_name: str,
    citation_path: str,
    version: str,
    body: str,
):
    jurisdiction, document_class, *_rest = citation_path.split("/")
    provision = (
        corpus_root
        / "data"
        / "corpus"
        / "provisions"
        / jurisdiction
        / document_class
        / f"{version}.jsonl"
    )
    provision.parent.mkdir(parents=True, exist_ok=True)
    provision.write_text(
        json.dumps(
            {
                "id": f"fixture:{citation_path}",
                "citation_path": citation_path,
                "body": body,
                "jurisdiction": jurisdiction,
                "document_class": document_class,
                "version": version,
                "source_path": "sources/supervisor-fixture.txt",
                "source_as_of": "2026-07-11",
                "expression_date": "2026-07-11",
            }
        )
        + "\n"
    )
    return bind_test_corpus_release(
        corpus_root,
        release_name,
        [(jurisdiction, document_class, version)],
    )


def _write_rulespec_toolchain(rulespec_root: Path, release) -> str:
    waiver = rulespec_root / "known-validation-gaps.yaml"
    waiver.parent.mkdir(parents=True, exist_ok=True)
    waiver.write_text("validate_failures: {}\n")
    waiver_sha256 = hashlib.sha256(waiver.read_bytes()).hexdigest()
    toolchain = rulespec_root / ".axiom" / "toolchain.toml"
    toolchain.parent.mkdir()
    toolchain.write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{release.name}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        f'validation_waiver_set_sha256 = "{waiver_sha256}"\n'
    )
    return waiver_sha256


def _runtime_commit(runtime_root: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(runtime_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write_signed_guard_fixture(
    tmp_path: Path,
    runtime_root: Path,
    apply_public: str,
) -> tuple[Path, Path]:
    rulespec_root = tmp_path / "rulespec-us"
    corpus_root = tmp_path / "axiom-corpus"
    citation_path = "us/statute/1"
    body = "The signed supervisor source is authoritative.\n"
    release = _write_signed_corpus_release(
        corpus_root,
        release_name="supervisor-guard-release",
        citation_path=citation_path,
        version="2026-supervisor-guard",
        body=body,
    )
    waiver_sha256 = _write_rulespec_toolchain(rulespec_root, release)
    source_unit = resolve_corpus_source_unit(citation_path, release)
    source_attestation = dict(source_unit.source_attestation)
    source_attestation["generation_input_sha256"] = hashlib.sha256(
        body.encode()
    ).hexdigest()
    source_attestation["rulespec_root"] = "rulespec-us/us"

    rule = rulespec_root / "us" / "statutes" / "1.yaml"
    rule.parent.mkdir(parents=True)
    rule.write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {citation_path}\n"
        f"    source_sha256: {source_attestation['source_sha256']}\n"
        "rules: []\n"
    )
    commit = _runtime_commit(runtime_root)
    payload = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "generated_at": "2026-07-11T00:00:00+00:00",
        "tool": APPLIED_ENCODING_MODEL_TOOL,
        "axiom_encode_version": __version__,
        "axiom_encode_git": {
            "root": str(runtime_root),
            "commit": commit,
            "dirty_tracked": False,
            "version": __version__,
            "version_commit": commit,
            "identity_source": "git",
        },
        "generation_prompt_sha256": None,
        "run_id": None,
        "citation": "1 USC 1",
        "runner": "codex:fixture",
        "backend": "codex",
        "model": "fixture",
        "validation_waiver_set_sha256": waiver_sha256,
        "generated_output_root": str(tmp_path / "generated"),
        "generated_output_file": None,
        "generated_output_sha256": None,
        "trace_file": None,
        "trace_sha256": None,
        "context_manifest_file": None,
        "context_manifest_sha256": None,
        "applied_files": [
            {
                "path": "us/statutes/1.yaml",
                "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
            }
        ],
        "source_attestation": source_attestation,
        "validation_execution": {
            "schema": "axiom-encode/apply-validation-execution/v1",
            "axiom_encode": {
                "repository": "github.com/TheAxiomFoundation/axiom-encode",
                "commit": commit,
                "version": __version__,
                "identity_source": "git",
            },
            "axiom_rules_engine": {
                "repository": ("github.com/TheAxiomFoundation/axiom-rules-engine"),
                "commit": "e" * 40,
            },
            "policy_pre_apply": {
                "rulespec_root": "rulespec-us/us",
                "pre_apply_content_sha256": "c" * 64,
                "pre_apply_file_count": 0,
                "toolchain_contract_sha256": "d" * 64,
                "validation_waiver_set_sha256": waiver_sha256,
            },
            "rulespec_dependencies": [],
        },
    }
    apply_private = b64encode(b"\xab" * 32).decode("ascii")
    _sign_applied_encoding_manifest(
        payload,
        SigningBrokerFixture(
            apply_private_key=apply_private,
            apply_public_key=apply_public,
        ),
    )
    manifest = (
        rulespec_root / ".axiom" / "encoding-manifests" / "us" / "statutes" / "1.json"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return rulespec_root, corpus_root


def _write_current_engine_fixture(tmp_path: Path) -> tuple[Path, Path]:
    rulespec_root = tmp_path / "rulespec-us"
    corpus_root = tmp_path / "axiom-corpus"
    citation_path = "us/guidance/example/sua"
    release = _write_signed_corpus_release(
        corpus_root,
        release_name="supervisor-current-engine-release",
        citation_path=citation_path,
        version="2026-supervisor-engine",
        body="The standard utility allowance for a household is $451.\n",
    )
    _write_rulespec_toolchain(rulespec_root, release)
    rules = rulespec_root / "us" / "policies" / "example" / "rules.yaml"
    rules.parent.mkdir(parents=True)
    rules.write_text(
        """format: rulespec/v1
module:
  summary: The standard utility allowance is $451.
  source_verification:
    corpus_citation_path: us/guidance/example/sua
rules:
  - name: standard_utility_allowance_value
    kind: parameter
    source: us/guidance/example/sua
    dtype: Money
    unit: USD
    versions:
      - effective_from: '2026-01-01'
        formula: '451'
  - name: standard_utility_allowance
    kind: derived
    source: us/guidance/example/sua
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    versions:
      - effective_from: '2026-01-01'
        formula: standard_utility_allowance_value
"""
    )
    rules.with_name("rules.test.yaml").write_text(
        """- name: signed corpus and current engine
  period: 2026-01
  input: {}
  output:
    us:policies/example/rules#standard_utility_allowance: 451
"""
    )
    return rules, corpus_root


def _receive_exact(connection: socket.socket, length: int) -> bytes:
    chunks: list[bytes] = []
    while length:
        chunk = connection.recv(length)
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        length -= len(chunk)
    return b"".join(chunks)


def _serve_external_signer(
    connection: socket.socket,
    private_key: Ed25519PrivateKey,
    behavior: str,
) -> None:
    try:
        public_key = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        while True:
            try:
                header = _receive_exact(connection, 4)
            except EOFError:
                return
            request = json.loads(
                _receive_exact(connection, struct.unpack(">I", header)[0]).decode()
            )
            request_id = request["id"]
            scope = request.get("scope")
            if request.get("version") != 2:
                response = {
                    "version": 2,
                    "id": request_id,
                    "ok": False,
                    "error": "unsupported protocol",
                }
            elif request.get("op") == "challenge":
                nonce = b64decode(request["challenge"], validate=True)
                message = (
                    b"axiom-encode/external-signer-challenge/v2\0"
                    + scope.encode("ascii")
                    + b"\0"
                    + nonce
                )
                signature = private_key.sign(message)
                if behavior == "wrong_challenge_signature":
                    signature = private_key.sign(b"wrong")
                response = {
                    "version": 2,
                    "id": request_id,
                    "ok": True,
                    "public_key": b64encode(public_key).decode("ascii"),
                    "signature": b64encode(signature).decode("ascii"),
                }
                if behavior == "extra_challenge_field":
                    response["legacy"] = True
            elif request.get("op") == "sign":
                payload = b64decode(request["payload"], validate=True)
                message = SIGNATURE_DOMAIN + scope.encode("ascii") + b"\0" + payload
                signature = private_key.sign(message)
                if behavior == "wrong_sign_signature":
                    signature = private_key.sign(payload)
                response = {
                    "version": 2,
                    "id": request_id,
                    "ok": True,
                    "signature": b64encode(signature).decode("ascii"),
                }
                if behavior == "extra_sign_field":
                    response["legacy"] = True
            else:
                response = {
                    "version": 2,
                    "id": request_id,
                    "ok": False,
                    "error": "unsupported request",
                }
            if behavior == "legacy_v1_response":
                response["version"] = 1
            raw = json.dumps(response, separators=(",", ":"), sort_keys=True).encode()
            connection.sendall(struct.pack(">I", len(raw)) + raw)
    finally:
        connection.close()


@contextmanager
def _signers(*keys: Ed25519PrivateKey, behavior: str = "valid"):
    supervisor_connections: list[socket.socket] = []
    threads: list[threading.Thread] = []
    for key in keys:
        signer_connection, supervisor_connection = socket.socketpair()
        thread = threading.Thread(
            target=_serve_external_signer,
            args=(signer_connection, key, behavior),
            daemon=True,
        )
        thread.start()
        supervisor_connections.append(supervisor_connection)
        threads.append(thread)
    try:
        yield [connection.fileno() for connection in supervisor_connections]
    finally:
        for connection in supervisor_connections:
            connection.close()
        for thread in threads:
            thread.join(timeout=5)


class _Run(subprocess.CompletedProcess[str]):
    """A supervisor run, printed without its output.

    The trusted runtime's entrypoint prints its own environment and its
    child's, so a failing assert on a run shows its exit status and error
    output alone.
    """

    def __repr__(self) -> str:
        return f"_Run(returncode={self.returncode!r}, stderr={self.stderr!r})"


@hides_environment
def _invoke(
    supervisor: Path,
    runtime: tuple[Path, Path, Path],
    launcher: Path,
    trust_config: Path,
    descriptors: list[int],
    *,
    environment: dict[str, str] | None = None,
    command_args: tuple[str, ...] = (),
    supervisor_args: tuple[str, ...] = (),
    signal_on_report: signal.Signals | None = None,
    timeout: int = HANG_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    signer_arguments: list[str] = []
    if descriptors:
        signer_arguments.extend(("--apply-signer-fd", str(descriptors[0])))
    if len(descriptors) > 1:
        signer_arguments.extend(("--eval-signer-fd", str(descriptors[1])))
    args = [
        str(supervisor),
        *signer_arguments,
        "--trusted-signing-roots",
        str(trust_config),
        *supervisor_args,
        *_runtime_arguments(runtime),
        "--",
        str(launcher),
        *command_args,
    ]
    if signal_on_report is not None:
        with subprocess.Popen(
            args,
            env={} if environment is None else environment,
            pass_fds=tuple(descriptors),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            try:
                if not select.select([process.stdout], [], [], timeout)[0]:
                    pytest.fail("generation did not report readiness")
                process.send_signal(signal_on_report)
                stdout, stderr = process.communicate(timeout=timeout)
                return _Run(args, process.returncode, stdout, stderr)
            finally:
                if process.poll() is None:
                    process.kill()
    # The trusted entrypoint line-buffers stdout: progress lines flush on
    # newline, while partial lines can stay buffered. Captured bytes renew
    # the hang ceiling even when total validation takes longer.
    completed = run_with_progress_timeout(
        args,
        env={} if environment is None else environment,
        pass_fds=tuple(descriptors),
        timeout=timeout,
    )
    return _Run(
        completed.args, completed.returncode, completed.stdout, completed.stderr
    )


def _report(completed: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """The trusted runtime's report of a run, its environments as ``Names``."""
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        # The decoder's frames print the output they are passed, the
        # environments in it included.
        raise AssertionError(
            f"the runtime's report is not JSON: {error.msg} at {error.pos}"
        ) from None
    report["environment"] = Names(report["environment"])
    report["child"]["environment"] = Names(report["child"]["environment"])
    return report


def _codex_host_config(codex: Path) -> dict[str, str]:
    host = codex.parent / "codex-code-mode-host"
    host.write_text("#!/bin/sh\nexit 0\n")
    host.chmod(0o755)
    return {
        "code_mode_host_path": str(host),
        "code_mode_host_sha256": hashlib.sha256(host.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    ("fixture_args", "expected_status"),
    [
        ([], 0),
        (["--fixture-wait-for-signal"], 3),
        (["--fixture-generation-failure"], 2),
        (["--fixture-malformed-refresh"], 4),
        (["--fixture-generation-failure", "--fixture-malformed-refresh"], 4),
    ],
)
@settings(deadline=None)
@given(data=st.data())
def test_subscription_auth_is_isolated_refreshed_and_wiped(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path_factory: pytest.TempPathFactory,
    fixture_args: list[str],
    expected_status: int,
    data: st.DataObject,
) -> None:
    # A malformed refresh takes precedence regardless of fixture flag order.
    command_args = tuple(data.draw(st.permutations(fixture_args)))
    signal_on_report = None
    if "--fixture-wait-for-signal" in fixture_args:
        # No pinned process needs SIGINT. Each registered signal should permit
        # publication once the observed helper exits on either platform.
        signal_on_report = data.draw(
            st.sampled_from([signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
        )
    tmp_path = tmp_path_factory.mktemp("subscription")
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, eval_key = _keypair(b"\xcd" * 32)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    trusted = tmp_path / "trusted"
    (trusted / "bin").mkdir(parents=True)
    legacy_scratch = trusted / "runtime-codex-homes"
    legacy_scratch.mkdir(mode=0o700)
    legacy_scratch.chmod(0o000)
    codex = trusted / "bin/codex"
    codex.write_text("#!/bin/sh\nexit 0\n")
    codex.chmod(0o755)
    digest = hashlib.sha256(codex.read_bytes()).hexdigest()
    config = trusted / "codex-cli.json"
    config.write_text(
        json.dumps(
            {
                "schema": "axiom-encode/trusted-codex-cli/v2",
                **_codex_host_config(codex),
                "version": "test",
                "sha256": digest,
                "path": str(codex),
            }
        )
        + "\n"
    )
    config.chmod(0o444)
    auth = tmp_path / "operator-auth.json"
    tokens = {
        "id_token": "test-id",
        "access_token": "test-access",
        "refresh_token": "old",
    }
    auth.write_text(json.dumps({"tokens": tokens}) + "\n")
    auth.chmod(0o600)
    outbox = tmp_path / "refreshed-auth.json"
    prior_outbox = json.dumps({"tokens": {**tokens, "refresh_token": "prior"}}) + "\n"
    outbox.write_text(prior_outbox)
    outbox.chmod(0o600)
    operator_home_auth = tmp_path / "operator-home/.codex/auth.json"
    operator_home_auth.parent.mkdir(parents=True)
    operator_home_auth.write_text('{"must":"not-cross"}\n')
    launcher = _launcher(tmp_path, trusted_python_runtime)
    with _signers(apply_key, eval_key) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            descriptors,
            environment={"HOME": str(tmp_path / "operator-home")},
            command_args=command_args,
            signal_on_report=signal_on_report,
            supervisor_args=(
                "--codex-subscription-auth",
                str(auth),
                "--codex-auth-outbox",
                str(outbox),
                "--trusted-codex-cli-config",
                str(config),
            ),
        )
    legacy_scratch.chmod(0o700)
    assert completed.returncode == expected_status, completed.stderr
    if "--fixture-generation-failure" in fixture_args:
        assert "trusted generation failed: exit status 7" in completed.stderr
    result = _report(completed)
    codex_home = Path(result["environment"]["CODEX_HOME"])
    assert codex_home.name.startswith("axiom-codex-")
    assert not codex_home.exists()
    assert result["codex_home_mode"] == 0o700
    assert result["codex_home_uid"] == os.geteuid()
    assert Path(result["codex_auth_read_path"]) == codex_home / "auth.json"
    assert Path(result["codex_auth_read_path"]) != operator_home_auth
    assert json.loads(result["codex_auth_before_refresh"]) == {"tokens": tokens}
    assert result["environment"]["AXIOM_ENCODE_TRUSTED_CODEX_BIN"] == str(codex)
    assert result["environment"]["AXIOM_ENCODE_TRUSTED_CODEX_SHA256"] == digest
    assert result["environment"]["AXIOM_ENCODE_TRUSTED_CODEX_VERSION"] == "test"
    assert str(codex.parent) not in result["environment"]["PATH"].split(os.pathsep)
    assert result["environment"]["HOME"] != str(tmp_path / "operator-home")
    assert result["child"]["descriptor"] == "closed"
    assert json.loads(operator_home_auth.read_text()) == {"must": "not-cross"}
    if expected_status == 4:
        assert "Codex auth validation failed" in completed.stderr
        assert outbox.read_bytes() == prior_outbox.encode()
    else:
        assert json.loads(outbox.read_text()) == {
            "tokens": {**tokens, "refresh_token": "new"}
        }


def test_subscription_tampered_binary_hard_fails_before_child(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _ = _keypair(b"\xab" * 32)
    eval_public, _ = _keypair(b"\xcd" * 32)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    codex = tmp_path / "codex"
    codex.write_text("tampered")
    codex.chmod(0o755)
    config = tmp_path / "codex-cli.json"
    config.write_text(
        json.dumps(
            {
                "schema": "axiom-encode/trusted-codex-cli/v2",
                **_codex_host_config(codex),
                "version": "test",
                "sha256": "0" * 64,
                "path": str(codex),
            }
        )
    )
    config.chmod(0o444)
    auth = tmp_path / "auth.json"
    auth.write_text("{}")
    launcher = _launcher(
        tmp_path, trusted_python_runtime, body="raise RuntimeError('must not execute')"
    )
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        launcher,
        trust_config,
        [],
        supervisor_args=(
            "--codex-subscription-auth",
            str(auth),
            "--codex-auth-outbox",
            str(tmp_path / "out.json"),
            "--trusted-codex-cli-config",
            str(config),
        ),
    )
    assert completed.returncode == 2
    assert "sha256 mismatch" in completed.stderr


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "digest",
        "symlink",
        "not-executable",
        "writable",
        "wrong-sibling",
        "legacy",
    ],
)
def test_subscription_host_fault_fails_before_auth_or_child(
    signing_supervisor, trusted_python_runtime, tmp_path, fault
):
    apply_public, _ = _keypair(b"\xab" * 32)
    eval_public, _ = _keypair(b"\xcd" * 32)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    codex = tmp_path / "codex"
    codex.write_text("#!/bin/sh\nexit 0\n")
    codex.chmod(0o755)
    payload = {
        "schema": "axiom-encode/trusted-codex-cli/v2",
        "version": "test",
        "path": str(codex),
        "sha256": hashlib.sha256(codex.read_bytes()).hexdigest(),
        **_codex_host_config(codex),
    }
    host = Path(payload["code_mode_host_path"])
    if fault == "missing":
        host.unlink()
    elif fault == "digest":
        payload["code_mode_host_sha256"] = "0" * 64
    elif fault == "symlink":
        host.unlink()
        host.symlink_to(codex)
    elif fault == "not-executable":
        host.chmod(0o644)
    elif fault == "writable":
        host.chmod(0o777)
    elif fault == "wrong-sibling":
        payload["code_mode_host_path"] = str(codex)
    else:
        payload["schema"] = "axiom-encode/trusted-codex-cli/v1"
        del payload["code_mode_host_path"]
        del payload["code_mode_host_sha256"]
    config = tmp_path / "codex-cli.json"
    config.write_text(json.dumps(payload))
    config.chmod(0o444)
    launcher = _launcher(
        tmp_path, trusted_python_runtime, body="raise RuntimeError('must not execute')"
    )
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        launcher,
        trust_config,
        [],
        supervisor_args=(
            "--codex-subscription-auth",
            str(tmp_path / "auth-does-not-exist.json"),
            "--codex-auth-outbox",
            str(tmp_path / "out.json"),
            "--trusted-codex-cli-config",
            str(config),
        ),
    )
    assert completed.returncode == 2
    expected = (
        "config has invalid fields"
        if fault in {"wrong-sibling", "legacy"}
        else "Code Mode host"
    )
    assert expected in completed.stderr
    assert "could not materialize Codex auth" not in completed.stderr
    assert "auth-does-not-exist" not in completed.stderr
    assert not (tmp_path / "out.json").exists()
    assert "must not execute" not in completed.stderr


@pytest.mark.parametrize(
    "outbox_kind",
    ["symlink", "fifo", "socket", "device", "writable-directory"],
)
def test_subscription_refuses_unsafe_auth_outbox(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    outbox_kind: str,
) -> None:
    apply_public, _ = _keypair(b"\xab" * 32)
    eval_public, _ = _keypair(b"\xcd" * 32)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    codex = tmp_path / "codex"
    codex.write_text("#!/bin/sh\nexit 0\n")
    codex.chmod(0o755)
    config = tmp_path / "codex-cli.json"
    config.write_text(
        json.dumps(
            {
                "schema": "axiom-encode/trusted-codex-cli/v2",
                **_codex_host_config(codex),
                "version": "test",
                "sha256": hashlib.sha256(codex.read_bytes()).hexdigest(),
                "path": str(codex),
            }
        )
    )
    config.chmod(0o444)
    auth = tmp_path / "auth.json"
    auth.write_text("{}")
    target = tmp_path / "target.json"
    target.write_text('{"preserve":true}\n')
    outbox_socket = None
    if outbox_kind == "symlink":
        outbox = tmp_path / "out.json"
        outbox.symlink_to(target)
    elif outbox_kind == "fifo":
        outbox = tmp_path / "out.json"
        os.mkfifo(outbox)
    elif outbox_kind == "socket":
        socket_directory = Path.cwd() / f".outbox-{os.getpid()}"
        socket_directory.mkdir(mode=0o700)
        outbox = socket_directory / "o"
        outbox_socket = socket.socket(socket.AF_UNIX)
        try:
            outbox_socket.bind(str(outbox))
        except PermissionError:
            outbox_socket.close()
            socket_directory.rmdir()
            pytest.skip("sandbox does not permit creating Unix-domain sockets")
    elif outbox_kind == "device":
        outbox = Path("/dev/null")
    else:
        unsafe_directory = tmp_path / "unsafe-outbox"
        unsafe_directory.mkdir(mode=0o777)
        unsafe_directory.chmod(0o777)
        outbox = unsafe_directory / "out.json"
    try:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            _launcher(tmp_path, trusted_python_runtime),
            trust_config,
            [],
            supervisor_args=(
                "--codex-subscription-auth",
                str(auth),
                "--codex-auth-outbox",
                str(outbox),
                "--trusted-codex-cli-config",
                str(config),
            ),
        )
    finally:
        if outbox_socket is not None:
            outbox_socket.close()
            shutil.rmtree(socket_directory)
    assert completed.returncode == 2
    assert "outbox" in completed.stderr
    assert json.loads(target.read_text()) == {"preserve": True}


def test_subscription_refuses_ambient_codex_home_outside_scratch(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _ = _keypair(b"\xab" * 32)
    eval_public, _ = _keypair(b"\xcd" * 32)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        _launcher(tmp_path, trusted_python_runtime),
        trust_config,
        [],
        environment={"CODEX_HOME": str(tmp_path / "outside")},
        supervisor_args=(
            "--codex-subscription-auth",
            str(tmp_path / "auth.json"),
            "--codex-auth-outbox",
            str(tmp_path / "out.json"),
            "--trusted-codex-cli-config",
            str(tmp_path / "codex-cli.json"),
        ),
    )
    assert completed.returncode == 2
    assert "ambient CODEX_HOME is outside supervisor custody" in completed.stderr


def test_fixture_binary_is_explicitly_nonpublishable(signing_supervisor: Path) -> None:
    completed = subprocess.run(
        [str(signing_supervisor), "--build-kind"], capture_output=True, text=True
    )
    assert completed.stdout.strip() == "test-fixture-nonpublishable"


def test_every_invocation_requires_protected_three_root_config(
    signing_supervisor: Path,
) -> None:
    completed = subprocess.run(
        [str(signing_supervisor), "--", "/nonexistent/axiom-encode"],
        env={},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "--trusted-signing-roots is required" in completed.stderr


@pytest.mark.skipif(
    "AXIOM_ENCODE_PRODUCTION_SIGNING_FIXTURE" not in os.environ,
    reason="root-owned production fixture is prepared only in signing CI",
)
def test_untagged_production_binary_root_owned_end_to_end() -> None:
    fixture = Path(environment_variable("AXIOM_ENCODE_PRODUCTION_SIGNING_FIXTURE"))
    supervisor = fixture / "axiom-encode-signing-supervisor"
    runtime_root = fixture / "python"
    interpreter = runtime_root / Path(sys.executable).resolve().relative_to(
        Path(sys.base_prefix).resolve()
    )
    package_root = (
        runtime_root
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/axiom_encode"
    )
    completed_kind = subprocess.run(
        [str(supervisor), "--build-kind"], capture_output=True, text=True
    )
    assert completed_kind.stdout.strip() == "production"
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, eval_key = _keypair(b"\xcd" * 32)
    with _signers(apply_key, eval_key) as descriptors:
        completed = _invoke(
            supervisor,
            (interpreter, runtime_root, package_root),
            fixture / "axiom-encode",
            fixture / "signing-trust-roots.json",
            descriptors,
        )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    apply_key.public_key().verify(
        b64decode(result["apply"]),
        SIGNATURE_DOMAIN + b"apply_ed25519\0production-apply",
    )
    eval_key.public_key().verify(
        b64decode(result["eval"]),
        SIGNATURE_DOMAIN + b"eval_ed25519\0production-eval",
    )
    assert apply_public != eval_public


def test_compiled_supervisor_uses_isolated_direct_runtime_and_domain_signatures(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    sentinels = {
        "AXIOM_ENCODE_WAIVER_AUDIT_WORKERS": "4",
        "OPENAI_API_KEY": "openai-sentinel",
        "ANTHROPIC_API_KEY": "anthropic-sentinel",
        "PATH": "/hostile/bin",
        "PYTHONPATH": "/hostile/python",
        "GIT_CONFIG_GLOBAL": "/hostile/gitconfig",
        "AWS_SECRET_ACCESS_KEY": "aws-sentinel",
        "GH_TOKEN": "gh-sentinel",
        "AXIOM_ENCODE_SUPABASE_SECRET_KEY": "supabase-sentinel",
        "OTEL_EXPORTER_OTLP_HEADERS": "otel-sentinel",
        "HTTPS_PROXY": "http://proxy.invalid",
    }
    with _signers(apply_key, eval_key) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            descriptors,
            environment=sentinels,
        )
    assert completed.returncode == 0, completed.stderr
    result = _report(completed)
    assert result["isolated"] == 1
    assert result["no_site"] == 1
    # -I ignores PYTHONDONTWRITEBYTECODE; only the supervisor's -B sets these.
    assert result["dont_write_bytecode"] is True
    assert result["dont_write_bytecode_flag"] == 1
    assert Path(result["package_origin"]) == trusted_python_runtime[2] / "__init__.py"
    assert result["capabilities"] == ["apply_ed25519", "eval_ed25519"]
    for name in (
        *PRIVATE_ENV_NAMES,
        *PUBLIC_ENV_NAMES,
        "AXIOM_ENCODE_SIGNING_BROKER_FD",
        "AXIOM_ENCODE_SIGNING_BROKER_PID",
        "AXIOM_ENCODE_SIGNING_BROKER_ACTIVE",
    ):
        assert name not in result["environment"]
    assert all(
        Path(path).is_relative_to(trusted_python_runtime[1])
        for path in result["sys_path"]
    )
    parent_only = {
        "AXIOM_ENCODE_WAIVER_AUDIT_WORKERS",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "AXIOM_ENCODE_SUPABASE_SECRET_KEY",
        "OTEL_EXPORTER_OTLP_HEADERS",
    }
    for name, value in sentinels.items():
        if name in parent_only:
            assert result["environment"][name] == value
        elif name in {"PATH", "GIT_CONFIG_GLOBAL"}:
            assert result["environment"][name] != value
        else:
            assert name not in result["environment"]
        if name not in parent_only:
            reported = value in completed.stdout
            assert not reported, name
    assert {"LANG", "PYTHONDONTWRITEBYTECODE"} <= set(result["child"]["environment"])
    for name, value in sentinels.items():
        assert result["child"]["environment"].get(name) != value
    assert result["child"]["environment"]["PATH"] == result["environment"]["PATH"]
    assert result["child"]["environment"]["HOME"] == result["environment"]["HOME"]
    assert result["child"]["environment"]["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert result["child"]["descriptor"] == "closed"
    assert result["fork"] == {"broker": "closed", "descriptor": "closed"}
    apply_key.public_key().verify(
        b64decode(result["apply_signature"]),
        SIGNATURE_DOMAIN + b"apply_ed25519\0compiled-apply-boundary",
    )
    eval_key.public_key().verify(
        b64decode(result["eval_signature"]),
        SIGNATURE_DOMAIN + b"eval_ed25519\0compiled-eval-boundary",
    )
    with pytest.raises(Exception):
        eval_key.public_key().verify(
            b64decode(result["apply_signature"]),
            SIGNATURE_DOMAIN + b"eval_ed25519\0compiled-apply-boundary",
        )


_START_FLAGS_PATTERN = re.compile(
    r"^var trustedPythonStartFlags = \[\]string\{(?P<flags>[^}]*)\}$", re.MULTILINE
)
_TRIAL_PRECONDITION_PROGRAM = """
import importlib.util, json, sys, types
spec = importlib.util.spec_from_file_location("replacement_trial", sys.argv[1])
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
args = types.SimpleNamespace(
    replacement_trial=True,
    replace_rulespec_path="us/policies/example.yaml",
    mode="repo-augmented",
    sync=False,
    db=None,
)
try:
    trial.check_replacement_trial_request(args)
    refusal = None
except ValueError as error:
    refusal = str(error)
print(json.dumps({
    "dont_write_bytecode": sys.dont_write_bytecode,
    "refusal": refusal,
}))
"""


def _supervisor_python_start_flags() -> list[str]:
    """Return the interpreter options exactly as the supervisor's Go source has them."""

    source = (ROOT / SUPERVISOR_PACKAGE / "main.go").read_text()
    matches = _START_FLAGS_PATTERN.findall(source)
    assert len(matches) == 1, "main.go must define trustedPythonStartFlags once"
    flags = re.findall(r'"([^"\\]*)"', matches[0])
    assert flags and len(flags) == matches[0].count(",") + 1
    return flags


def _replacement_trial_precondition(flags: list[str]) -> dict[str, object]:
    # The supervisor's child environment also carries PYTHONDONTWRITEBYTECODE=1;
    # -I must make Python ignore it, so only an interpreter option can count.
    completed = subprocess.run(
        [
            sys.executable,
            *flags,
            "-c",
            _TRIAL_PRECONDITION_PROGRAM,
            str(ROOT / "src/axiom_encode/replacement_trial.py"),
        ],
        env={"PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


def test_supervisor_python_start_mode_admits_a_replacement_trial() -> None:
    flags = _supervisor_python_start_flags()
    assert {"-I", "-S", "-B"} <= set(flags)

    result = _replacement_trial_precondition(flags)

    assert result["dont_write_bytecode"] is True
    # Past the bytecode precondition: the next precondition is the missing --db.
    assert result["refusal"] == "encode --replacement-trial requires --db"


def test_an_isolated_start_without_b_still_refuses_a_replacement_trial() -> None:
    flags = _supervisor_python_start_flags()
    flags.remove("-B")

    result = _replacement_trial_precondition(flags)

    assert result["dont_write_bytecode"] is False
    assert "writes no Python bytecode" in str(result["refusal"])


@pytest.mark.parametrize("drop_b", [True, False])
def test_trusted_bootstrap_requires_the_no_bytecode_start(
    trusted_python_runtime: tuple[Path, Path, Path], drop_b: bool
) -> None:
    interpreter, runtime_root, package_root = trusted_python_runtime
    flags = _supervisor_python_start_flags()
    if drop_b:
        flags.remove("-B")
    completed = subprocess.run(
        [
            str(interpreter),
            *flags,
            str(package_root / "_trusted_signing_bootstrap.py"),
            "--runtime-root",
            str(runtime_root),
            "--package-root",
            str(package_root),
            "--import-root",
            str(package_root.parent),
            "--",
            "--help",
        ],
        env={"PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"},
        capture_output=True,
        text=True,
        timeout=HANG_TIMEOUT_SECONDS,
    )

    assert completed.returncode != 0
    assert "exact -I -S isolation" not in completed.stderr
    if drop_b:
        assert "must start with -B" in completed.stderr
    else:
        # Preflight passed; only the absent broker stops this start.
        assert "must start with -B" not in completed.stderr
        assert "broker" in completed.stderr.lower()


def test_compiled_supervisor_admits_a_real_replacement_trial_precondition(
    signing_supervisor: Path,
    trusted_real_cli_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    completed = _invoke(
        signing_supervisor,
        trusted_real_cli_runtime,
        _launcher(tmp_path, trusted_real_cli_runtime),
        _trust_config(tmp_path, apply_public, eval_public),
        [],
        command_args=(
            "encode",
            "us/statute/7/2014",
            "--mode",
            "repo-augmented",
            "--replace-rulespec-path",
            "us/policies/example.yaml",
            "--replacement-trial",
            "--no-sync",
            "--policy-repo-path",
            str(tmp_path / "rulespec"),
            "--corpus-path",
            str(tmp_path / "corpus"),
            "--axiom-rules-engine-path",
            str(tmp_path / "engine"),
        ),
    )

    output = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "writes no Python bytecode" not in output
    # The checkout check runs after the bytecode check: the trial got past it.
    assert "encode --replacement-trial requires an existing checkout" in output


def test_python_startup_rejects_corpus_public_root_environment() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "src/axiom_encode/_trusted_signing_bootstrap.py")],
        env={"AXIOM_CORPUS_RELEASE_PUBLIC_KEY": "counterfeit"},
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "authenticated broker" in completed.stderr
    assert "AXIOM_CORPUS_RELEASE_PUBLIC_KEY" in completed.stderr


def test_verification_only_invocation_exposes_roots_without_signing_capability(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    corpus_release_public, _corpus_release_key = _keypair(b"\x17" * 32)
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        _launcher(tmp_path, trusted_python_runtime),
        _trust_config(
            tmp_path,
            apply_public,
            eval_public,
            corpus_release_public,
        ),
        [],
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["capabilities"] == []
    assert result["roots"] == {
        "apply": apply_public,
        "eval": eval_public,
        "corpus_release": corpus_release_public,
        "corpus_release_keys": [corpus_release_public],
    }


def test_v3_trust_config_exposes_ordered_corpus_release_keyring(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    current_public, _current_key = _keypair(b"\x18" * 32)
    retired_public, _retired_key = _keypair(b"\x17" * 32)
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        _launcher(tmp_path, trusted_python_runtime),
        _trust_config(
            tmp_path,
            apply_public,
            eval_public,
            corpus_release_public_keys=(current_public, retired_public),
        ),
        [],
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["roots"] == {
        "apply": apply_public,
        "eval": eval_public,
        "corpus_release": current_public,
        "corpus_release_keys": [current_public, retired_public],
    }


@pytest.mark.parametrize("mutation", ["empty", "malformed", "wrong_length", "conflict"])
def test_v3_trust_config_rejects_invalid_corpus_release_keyrings(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    mutation: str,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    current_public, _current_key = _keypair(b"\x18" * 32)
    other_public, _other_key = _keypair(b"\x19" * 32)
    trust_config = _trust_config(
        tmp_path,
        apply_public,
        eval_public,
        corpus_release_public_keys=(current_public,),
    )
    payload = json.loads(trust_config.read_text())
    if mutation == "empty":
        payload["corpus_release_ed25519_public_keys"] = []
    elif mutation == "malformed":
        payload["corpus_release_ed25519_public_keys"] = ["not-base64!!"]
    elif mutation == "wrong_length":
        payload["corpus_release_ed25519_public_keys"] = [b64encode(b"short").decode()]
    else:
        payload["corpus_release_ed25519_public_key"] = other_public
    trust_config.write_text(json.dumps(payload) + "\n")

    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        _launcher(tmp_path, trusted_python_runtime),
        trust_config,
        [],
    )

    assert completed.returncode == 2
    assert "corpus release public key" in completed.stderr


def test_verification_only_supervisor_accepts_retired_release_key_from_v3_keyring(
    signing_supervisor: Path,
    trusted_real_cli_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    current_corpus_release_public, _current_corpus_release_key = _keypair(b"\x18" * 32)
    retired_corpus_release_public, _retired_corpus_release_key = _keypair(b"\x17" * 32)
    rulespec_root, corpus_root = _write_signed_guard_fixture(
        tmp_path,
        trusted_real_cli_runtime[1],
        apply_public,
    )
    completed = _invoke(
        signing_supervisor,
        trusted_real_cli_runtime,
        _launcher(tmp_path, trusted_real_cli_runtime),
        _trust_config(
            tmp_path,
            apply_public,
            eval_public,
            corpus_release_public_keys=(
                current_corpus_release_public,
                retired_corpus_release_public,
            ),
        ),
        [],
        command_args=(
            "guard-generated",
            "--repo",
            str(rulespec_root),
            "--corpus-path",
            str(corpus_root),
            "--all",
            "--json",
        ),
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "repo": str(rulespec_root.resolve()),
        "passed": True,
        "issues": [],
    }


def test_protected_supervisor_stages_authenticated_v8_exact_dependent_transaction(
    signing_supervisor: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the installed staging command through every protected seam."""

    install_test_eval_evidence_keys(
        monkeypatch,
        apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
        apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
    )
    test_case = _TestCmdEncode()
    preflights = test_case._neutralize_encode_preflights.__wrapped__(
        test_case,
        tmp_path,
    )
    next(preflights)
    captured: dict[str, object] = {}

    class TransactionCaptured(Exception):
        pass

    real_authorized = compatibility_backfill.authorized_changed_paths

    def capture_transaction(repo: Path, *, corpus_root: Path) -> tuple[Path, ...]:
        captured["repo"] = Path(repo)
        captured["corpus"] = Path(corpus_root)
        captured["paths"] = tuple(real_authorized(repo, corpus_root=corpus_root))
        raise TransactionCaptured

    try:
        with (
            patch(
                "axiom_encode.cli._manifest_census",
                return_value={"unmanifested_paths": []},
            ),
            patch("axiom_encode.cli.guard_generated_change_issues", return_value=[]),
            patch.object(
                compatibility_backfill,
                "authorized_changed_paths",
                side_effect=capture_transaction,
            ),
            pytest.raises(TransactionCaptured),
        ):
            test_case.test_apply_atomically_migrates_exact_legacy_dependent(
                tmp_path,
                "manual",
            )
    finally:
        with pytest.raises(StopIteration):
            next(preflights)

    rulespec_root = captured["repo"]
    corpus_root = captured["corpus"]
    expected_paths = captured["paths"]
    assert isinstance(rulespec_root, Path)
    assert isinstance(corpus_root, Path)
    assert isinstance(expected_paths, tuple)
    assert len(expected_paths) == 34
    assert {
        PurePosixPath(".axiom/retired-schema-freeze.json"),
        PurePosixPath("tests/test_legacy_rulespec_freeze.py"),
    } <= set(expected_paths)

    runtime = trusted_real_cli_runtime.__wrapped__(tmp_path_factory)
    interpreter, runtime_root, _package_root = runtime
    runtime_git = interpreter.parent / "git"
    runtime_git.unlink()
    production_git = Path("/usr/bin/git")
    if not production_git.is_file():
        pytest.skip("Protected staging requires production Git at /usr/bin/git")
    production_git = provisioner._resolve_trusted_git(production_git)
    provisioner._install_trusted_git_wrapper(
        interpreter.parent,
        interpreter,
        production_git,
    )
    warmed_git = subprocess.run(
        [
            runtime_git,
            "-C",
            str(rulespec_root),
            "rev-parse",
            "--show-toplevel",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=HANG_TIMEOUT_SECONDS,
        env={"HOME": str(runtime_root), "PATH": str(interpreter.parent)},
    )
    assert Path(warmed_git.stdout.strip()).resolve() == rulespec_root.resolve()

    completed = _invoke(
        signing_supervisor,
        runtime,
        _launcher(tmp_path, runtime),
        _trust_config(
            tmp_path,
            TEST_APPLY_PUBLIC_KEY_B64,
            TEST_EVAL_PUBLIC_KEY_B64,
            TEST_RELEASE_PUBLIC_KEY,
        ),
        [],
        command_args=(
            "stage-signed-backfill",
            "--repo",
            str(rulespec_root),
            "--corpus-path",
            str(corpus_root),
        ),
        timeout=HANG_TIMEOUT_SECONDS,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == ""
    staged_raw = subprocess.run(
        [
            production_git,
            "-C",
            str(rulespec_root),
            "diff",
            "--cached",
            "--name-only",
            "--no-renames",
            "-z",
        ],
        check=True,
        capture_output=True,
    ).stdout
    staged_paths = {item.decode() for item in staged_raw.split(b"\0") if item}
    assert staged_paths == {path.as_posix() for path in expected_paths}
    for relative in expected_paths:
        live = rulespec_root / relative
        indexed = subprocess.run(
            [
                production_git,
                "-C",
                str(rulespec_root),
                "show",
                f":{relative.as_posix()}",
            ],
            check=False,
            capture_output=True,
        )
        if live.exists():
            assert indexed.returncode == 0, indexed.stderr.decode()
            assert indexed.stdout == live.read_bytes()
        else:
            assert indexed.returncode != 0


def test_supervised_validate_uses_signed_release_and_current_engine_end_to_end(
    real_engine,
    signing_supervisor: Path,
    trusted_real_cli_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    rules, corpus_root = _write_current_engine_fixture(tmp_path)
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    corpus_release_public, _corpus_release_key = _keypair(b"\x17" * 32)
    completed = _invoke(
        signing_supervisor,
        trusted_real_cli_runtime,
        _launcher(tmp_path, trusted_real_cli_runtime),
        _trust_config(
            tmp_path,
            apply_public,
            eval_public,
            corpus_release_public,
        ),
        [],
        command_args=(
            "validate",
            str(rules),
            "--corpus-path",
            str(corpus_root),
            "--axiom-rules-engine-path",
            str(real_engine.root),
            "--skip-reviewers",
        ),
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert "CI: ✓" in completed.stdout
    assert "Result: ✓ PASSED" in completed.stdout


@pytest.mark.parametrize("name", PRIVATE_ENV_NAMES)
@pytest.mark.parametrize("value", ["secret", ""])
def test_every_legacy_and_current_private_environment_name_is_fatal(
    signing_supervisor: Path,
    name: str,
    value: str,
) -> None:
    completed = subprocess.run(
        [str(signing_supervisor), "--help"],
        env={name: value},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert name in completed.stderr


@pytest.mark.parametrize("name", PUBLIC_ENV_NAMES)
@pytest.mark.parametrize("value", ["counterfeit", ""])
def test_environment_public_roots_cannot_define_trust(
    signing_supervisor: Path,
    name: str,
    value: str,
) -> None:
    completed = subprocess.run(
        [str(signing_supervisor), "--help"],
        env={name: value},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "must come from --trusted-signing-roots" in completed.stderr


@pytest.mark.parametrize("aliased", ["apply_eval", "apply_corpus", "eval_corpus"])
def test_aliased_roots_fail_even_for_verification_only_invocation(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    aliased: str,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    corpus_release_public, _corpus_release_key = _keypair(b"\x17" * 32)
    if aliased == "apply_eval":
        eval_public = apply_public
    elif aliased == "apply_corpus":
        corpus_release_public = apply_public
    else:
        corpus_release_public = eval_public
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(
        tmp_path,
        apply_public,
        eval_public,
        corpus_release_public,
    )
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        launcher,
        trust_config,
        [],
    )
    assert completed.returncode == 2
    assert "must be distinct" in completed.stderr


@pytest.mark.parametrize(
    "mutation",
    ["old_schema", "missing_eval", "missing_corpus", "extra_field"],
)
def test_trust_config_is_exact_and_has_no_legacy_shape(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    mutation: str,
) -> None:
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    payload = json.loads(trust_config.read_text())
    if mutation == "old_schema":
        payload["schema"] = "axiom-encode/signing-trust-roots/v1"
    elif mutation == "missing_eval":
        payload.pop("eval_ed25519_public_key")
    elif mutation == "missing_corpus":
        payload.pop("corpus_release_ed25519_public_key")
    else:
        payload["legacy"] = True
    trust_config.write_text(json.dumps(payload) + "\n")
    with _signers(apply_key) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            descriptors,
        )
    assert completed.returncode == 2
    assert "trust-root config" in completed.stderr


@pytest.mark.parametrize(
    "forbidden_name",
    ["attack.pth", "sitecustomize.py", "pyvenv.cfg", "__editable__attack.py"],
)
def test_runtime_startup_and_editable_injection_is_rejected_before_attachment(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    forbidden_name: str,
) -> None:
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    forbidden = trusted_python_runtime[2].parent / forbidden_name
    forbidden.write_text("raise SystemExit('injected')\n")
    try:
        with _signers(apply_key) as descriptors:
            completed = _invoke(
                signing_supervisor,
                trusted_python_runtime,
                launcher,
                trust_config,
                descriptors,
            )
    finally:
        forbidden.unlink()
    assert completed.returncode == 2
    assert "forbidden startup or editable injection" in completed.stderr
    assert completed.stdout == ""


@pytest.mark.parametrize(
    ("behavior", "detail", "expected"),
    [
        (
            "wrong_challenge_signature",
            "external apply signer challenge response is invalid",
            "External apply signer initialization failed",
        ),
        (
            "legacy_v1_response",
            "external signer response identity is invalid",
            "External apply signer initialization failed",
        ),
        (
            "extra_challenge_field",
            'signing broker frame is malformed: json: unknown field "legacy"',
            "External apply signer initialization failed",
        ),
        (
            "wrong_sign_signature",
            "external apply signer returned an invalid signature",
            "External apply signer failed",
        ),
        (
            "extra_sign_field",
            'signing broker frame is malformed: json: unknown field "legacy"',
            "External apply signer failed",
        ),
    ],
)
def test_invalid_external_signer_response_fails_closed(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
    behavior: str,
    detail: str,
    expected: str,
) -> None:
    apply_public, apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    with _signers(apply_key, behavior=behavior) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            descriptors,
        )
    assert completed.returncode != 0
    # The broker sends its peer only the generic error and writes the detail to
    # stderr first, so the detail survives the supervisor killing the broker
    # and always precedes the generic error. main() must not print it again.
    diagnostic = f"signing broker: {detail}\n"
    broker_lines = [
        line
        for line in completed.stderr.splitlines()
        if line.startswith("signing broker: ")
    ]
    assert broker_lines == [diagnostic.rstrip("\n")], completed.stderr
    assert expected in completed.stderr
    assert completed.stderr.index(diagnostic) < completed.stderr.index(expected)


def test_non_socket_signer_descriptor_is_rejected(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    apply_public, _apply_key = _keypair(b"\xab" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    read_fd, write_fd = os.pipe()
    try:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            [read_fd],
        )
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert completed.returncode == 2
    assert "connected socket" in completed.stderr


# --- Production external apply-signer binary (cmd/axiom-encode-apply-signer) ---
#
# The tests above use an in-process Python signer to drive the broker. These
# exercise the real, separately compiled production external signer as the
# broker's protocol v2 socket peer, proving wire compatibility with the actual
# supervisor rather than a re-implementation.

_APPLY_SIGNER_PACKAGE = "./cmd/axiom-encode-apply-signer"
_SIGNER_REPOSITORY = "TheAxiomFoundation/rulespec-uk"
_SIGNER_WORKFLOW_REF = (
    "TheAxiomFoundation/rulespec-uk/.github/workflows/bulk-encode.yml@refs/heads/main"
)


@pytest.fixture(scope="session")
def apply_signer_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    go = shutil.which("go")
    if go is None:
        pytest.skip("Go is required to build the apply signer")
    build_dir = tmp_path_factory.mktemp("apply-signer-build").resolve()
    binary = build_dir / "axiom-encode-apply-signer"
    # Completed packages on stderr renew the ceiling during a cold Go build.
    completed = run_with_progress_timeout(
        [
            go,
            "build",
            "-v",
            "-trimpath",
            "-buildvcs=false",
            "-ldflags=-buildid=",
            "-o",
            str(binary),
            _APPLY_SIGNER_PACKAGE,
        ],
        cwd=ROOT,
        env=Names({**os.environ, "CGO_ENABLED": "0"}),
        timeout=HANG_TIMEOUT_SECONDS,
    )
    completed.check_returncode()
    return binary


@contextmanager
def _external_apply_signer(binary: Path, seed: bytes, audit_path: Path):
    """Run the production signer binary as the broker's protocol v2 peer.

    The signer's audit stream is redirected to a file, not a pipe: the signer
    stays alive until the socket tears down in this manager's finally, so reading
    a pipe inline would deadlock.
    """

    signer_connection, supervisor_connection = socket.socketpair()
    key_read, key_write = os.pipe()
    os.write(key_write, b64encode(seed))
    os.close(key_write)
    with open(audit_path, "w") as audit_file:
        process = subprocess.Popen(
            [
                str(binary),
                "serve",
                "--scope",
                "apply_ed25519",
                "--socket-fd",
                str(signer_connection.fileno()),
                "--key-fd",
                str(key_read),
                "--expected-github-repository",
                _SIGNER_REPOSITORY,
                "--allowed-workflow-ref",
                _SIGNER_WORKFLOW_REF,
                "--allowed-event-name",
                "workflow_dispatch",
            ],
            pass_fds=(signer_connection.fileno(), key_read),
            env={
                "GITHUB_ACTIONS": "true",
                "GITHUB_REPOSITORY": _SIGNER_REPOSITORY,
                "GITHUB_WORKFLOW_REF": _SIGNER_WORKFLOW_REF,
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_SHA": "0" * 40,
                "GITHUB_RUN_ID": "1",
                "PATH": os.environ.get("PATH", ""),
            },
            stdout=audit_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
    signer_connection.close()
    os.close(key_read)
    try:
        yield [supervisor_connection.fileno()]
    finally:
        supervisor_connection.close()
        try:
            process.wait(timeout=HANG_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=HANG_TIMEOUT_SECONDS)


def test_production_apply_signer_binary_signs_through_real_broker(
    signing_supervisor: Path,
    apply_signer_binary: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    seed = b"\x2a" * 32
    apply_public, apply_key = _keypair(seed)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    launcher = _launcher(tmp_path, trusted_python_runtime)
    trust_config = _trust_config(tmp_path, apply_public, eval_public)
    audit_path = tmp_path / "signer-audit.log"
    with _external_apply_signer(apply_signer_binary, seed, audit_path) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            launcher,
            trust_config,
            descriptors,
        )
    signer_output = audit_path.read_text()
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["capabilities"] == ["apply_ed25519"]
    # The apply signature the real broker obtained from the production binary
    # verifies with the public half over the exact apply domain.
    apply_key.public_key().verify(
        b64decode(result["apply_signature"]),
        SIGNATURE_DOMAIN + b"apply_ed25519\0compiled-apply-boundary",
    )
    # It is scope-bound: the apply signature must not verify as an eval one.
    with pytest.raises(Exception):
        apply_key.public_key().verify(
            b64decode(result["apply_signature"]),
            b"axiom-encode/external-signer-sign/v2\0eval_ed25519\0compiled-apply-boundary",
        )
    # The signer's audit stream records the signing event and never the key.
    assert "event=sign" in signer_output
    assert b64encode(seed).decode() not in signer_output


def test_production_apply_signer_binary_rejects_wrong_ci_context(
    apply_signer_binary: Path,
) -> None:
    seed = b"\x2a" * 32
    signer_connection, supervisor_connection = socket.socketpair()
    key_read, key_write = os.pipe()
    os.write(key_write, b64encode(seed))
    os.close(key_write)
    try:
        completed = subprocess.run(
            [
                str(apply_signer_binary),
                "serve",
                "--scope",
                "apply_ed25519",
                "--socket-fd",
                str(signer_connection.fileno()),
                "--key-fd",
                str(key_read),
                "--expected-github-repository",
                _SIGNER_REPOSITORY,
                "--allowed-workflow-ref",
                _SIGNER_WORKFLOW_REF,
                "--allowed-event-name",
                "workflow_dispatch",
            ],
            pass_fds=(signer_connection.fileno(), key_read),
            env={
                "GITHUB_ACTIONS": "true",
                # Fork-controlled repository: must be refused before the key is read.
                "GITHUB_REPOSITORY": "attacker/rulespec-uk",
                "GITHUB_WORKFLOW_REF": _SIGNER_WORKFLOW_REF,
                "GITHUB_EVENT_NAME": "workflow_dispatch",
                "PATH": os.environ.get("PATH", ""),
            },
            capture_output=True,
            text=True,
            timeout=HANG_TIMEOUT_SECONDS,
        )
    finally:
        signer_connection.close()
        supervisor_connection.close()
        os.close(key_read)
    assert completed.returncode == 2
    assert "does not match the expected repository" in completed.stderr


def test_targeted_signed_reencode_shell_steps_have_valid_syntax(tmp_path: Path) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )

    for job_name, job in workflow["jobs"].items():
        for index, step in enumerate(job.get("steps", [])):
            command = step.get("run")
            if command is None:
                continue
            script = tmp_path / f"{job_name}-{index}.bash"
            script.write_text(command, encoding="utf-8")
            subprocess.run(["bash", "-n", str(script)], check=True)


def test_targeted_signed_reencode_binds_protected_composer_to_rulespec_pin() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    parse = next(
        step
        for step in steps
        if step.get("name") == "Parse RuleSpec-pinned axiom-compose reference"
    )
    checkout = next(
        step
        for step in steps
        if step.get("name") == "Checkout RuleSpec-pinned axiom-compose"
    )["run"]
    build = next(
        step
        for step in steps
        if step.get("name") == "Build protected axiom-compose runtime"
    )["run"]
    encode = next(
        step
        for step in steps
        if step.get("name") == "Encode, review, validate, and apply"
    )["run"]

    assert 'workflow_toolchain.get("axiom_compose_ref")' in parse["run"]
    assert "GH_TOKEN" not in parse["env"]
    assert "python" not in checkout
    assert 'git -C axiom-compose checkout --detach "$compose_ref"' in checkout
    assert 'test "$(git -C axiom-compose rev-parse HEAD)" = "$compose_ref"' in checkout
    assert "git -C axiom-compose merge-base --is-ancestor" in checkout
    assert "uv export" in build
    assert "--locked" in build
    assert "--no-emit-project" in build
    assert "provision_axiom_compose_runtime.py" in build
    assert '--compose-ref "$AXIOM_COMPOSE_REF"' in build
    assert "--destination /opt/axiom-compose-verification" in build
    assert all(
        'mv "$RUNNER_TEMP/axiom-compose-verification"' not in step.get("run", "")
        for step in steps
    )
    assert "--axiom-compose-path" in encode
    assert "/opt/axiom-compose-verification/axiom-compose" in encode
    assert encode.count("--axiom-compose-path") == 3


def test_targeted_signed_reencode_only_allows_audited_legacy_index_shrink() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Encode, review, validate, and apply"
    )
    command = step["run"]

    assert "authorize-legacy-index-manifest-shrink" in command
    assert "args+=(--allow-shrink)" in command
    assert command.count("--allow-shrink") == 1
    assert '[ -n "$replacement_path" ] && [ -z "$legacy_source_path" ]' in command


def test_targeted_signed_reencode_reconciles_retired_inventory_before_commits() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Encode, review, validate, and apply"
    )
    command = step["run"]
    invocation = "queue_operation reconcile"

    assert command.count(invocation) == 3
    assert '[ "$source_bundle_enabled" = "false" ]' in command
    assert '[ "$source_repair_candidates_json" != "[]" ]' in command
    assert '[ -n "$REPLACE_RULESPEC_PATH" ]' in command
    assert '[ -z "$REPLACE_LEGACY_RULESPEC_PATH" ]' in command

    refresh_apply = command.index('"$refresh_citation" "$refresh_finding"')
    refresh_reconciliation = command.index(invocation, refresh_apply)
    refresh_checkpoint = command.index(
        "Refresh signed canonical module for ${refresh_citation}",
        refresh_reconciliation,
    )
    assert refresh_apply < refresh_reconciliation < refresh_checkpoint

    preflight_apply = command.index("target-preflight")
    preflight_reconciliation = command.index(invocation, preflight_apply)
    preflight_checkpoint = command.index(
        "Canonicalize signed replacement target before source bundle",
        preflight_reconciliation,
    )
    assert preflight_apply < preflight_reconciliation < preflight_checkpoint

    normal_gate = command.index('[ "$source_bundle_enabled" = "false" ]')
    normal_reconciliation = command.index(
        invocation,
        preflight_reconciliation + len(invocation),
    )
    assert normal_gate < normal_reconciliation
    assert normal_reconciliation < command.index(
        'if [ "$source_bundle_enabled" = "true" ]; then',
        normal_reconciliation,
    )


def test_provision_prefetch_is_authenticated_before_release_fetch() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    names = [step.get("name") for step in steps]
    release = names.index("Fetch pinned signed corpus release object")
    select = names.index("Select authenticated signed provision export runs")
    metadata = names.index("Download authenticated provision export metadata")
    validate = names.index("Validate authenticated provision export metadata")
    archives = names.index("Download authenticated provision export archives")
    prefetch = names.index("Prefetch authenticated signed provision members")
    fetch = names.index("Fetch pinned corpus provision objects")
    assert release < select < metadata < validate < archives < prefetch < fetch
    assert "provision-run-ids" in steps[select]["run"]
    assert "GH_TOKEN" not in steps[select].get("env", {})
    assert "validate-export \\" in steps[validate]["run"]
    assert '--provision-run-id "$export_run"' in steps[validate]["run"]
    assert "GH_TOKEN" not in steps[validate].get("env", {})
    assert _reads_source_bundle_file(steps[validate])
    assert "materialize \\" in steps[prefetch]["run"]
    assert "env -u GH_TOKEN" in steps[prefetch]["run"]
    assert "GH_TOKEN" not in steps[prefetch].get("env", {})
    assert _reads_source_bundle_file(steps[prefetch])
    assert "GH_TOKEN" in steps[metadata]["env"]
    assert "GH_TOKEN" in steps[archives]["env"]
    assert steps[prefetch]["env"]["TRUST_CORPUS_RELEASE_ROOT"] == (
        "${{ vars.AXIOM_CORPUS_RELEASE_PUBLIC_KEY }}"
    )


def test_provision_prefetch_workflow_has_all_eleven_authenticated_slots() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = {step.get("name"): step for step in workflow["jobs"]["encode"]["steps"]}
    metadata = steps["Download authenticated provision export metadata"]["run"]
    archives = steps["Download authenticated provision export archives"]["run"]
    for index in range(11):
        assert f"corpus-provision-{index}-run.json" in metadata
        assert f"corpus-provision-{index}-artifacts.json" in metadata
        assert f"corpus-provision-{index}.zip" in archives
    assert "corpus-provision-11-run.json" not in metadata
    assert "corpus-provision-11.zip" not in archives


def test_transport_legacy_required_cases_keep_all_three_protected_guards() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = {
        step["name"]: step
        for step in workflow["jobs"]["encode"]["steps"]
        if "name" in step
    }
    guard = re.compile(
        re.escape(
            '{ [ "$REPLACE_RULESPEC_PATH" != "$REPLACE_LEGACY_RULESPEC_PATH" ] && \\'
        )
        + r"\n\s+"
        + re.escape('[ -z "$CORPUS_EXPORT_RUN_ID" ]; }')
    )
    for name in (
        "Validate atomic source inputs",
        "Verify existing signed imports",
        "Encode, review, validate, and apply",
    ):
        step = steps[name]
        assert step["env"]["CORPUS_EXPORT_RUN_ID"] == (
            "${{ steps.corpus_artifact_transport.outputs.run_id }}"
        )
        assert guard.search(step["run"])
        assert '[ -n "${REPLACE_LEGACY_RULESPEC_PATH:-}" ]' in step["run"]
        assert '[ "$primary_required_test_cases_json" != "[]" ]' in step["run"]


@pytest.mark.parametrize(
    "step_name",
    ["Validate atomic source inputs", "Verify existing signed imports"],
)
def test_transport_dependent_review_finding_reaches_workflow_preflight(
    step_name: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == step_name
    )
    legacy_path = (
        "us-az/policies/des/faa5/na-categorical-eligibility/"
        "expanded-categorical-eligibility.yaml"
    )
    transaction = {
        "schema": "axiom-encode/atomic-source-transaction/v3",
        "source_bundle": [],
        "canonical_refresh_bundle": [],
        "primary_required_test_cases": [],
        "require_complete_source_unit": True,
    }
    request = json.dumps(
        {
            "schema": "axiom-encode/corpus-artifact-transport/v1",
            "transaction": transaction,
            "corpus_artifact_run_id": "123",
        }
    )
    values = {
        "${{ inputs.source_bundle_json }}": request,
        "${{ inputs.citation }}": (
            "us-az/manual/des/faa5/na-categorical-eligibility/block-4"
        ),
        "${{ inputs.dependent_citation }}": (
            "us-az/manual/des/faa5/na-categorical-eligibility/block-5"
        ),
        "${{ inputs.dependent_review_finding }}": (
            "Regenerate the dependent against its signed source."
        ),
        "${{ inputs.replace_rulespec_path }}": legacy_path,
        "${{ inputs.replace_legacy_rulespec_path }}": legacy_path,
    }
    projected_env = {
        name: values.get(expression, "") for name, expression in step["env"].items()
    }
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/prepare_signed_backfill.py"),
            "resolve-atomic-repair-mode",
            request,
            "--check-selected",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=Names({**os.environ, "DEPENDENT_REVIEW_FINDING": "", **projected_env}),
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {
        "mode": "full_artifact",
        "tests_only": False,
    }


def test_targeted_signed_reencode_workflow_is_main_dispatch_only() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    trigger = workflow.get("on", workflow.get(True))
    assert set(trigger) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"actions": "read", "contents": "read"}
    assert workflow["concurrency"] == {
        "group": (
            "targeted-signed-reencode-${{ "
            "github.actor == 'github-actions[bot]' && inputs.queue_id && "
            "inputs.queue_item_generation_sha256 || github.run_id }}"
        ),
        "cancel-in-progress": False,
    }

    def concurrency_suffix(
        actor: str, queue_id: str, generation_sha: str, run_id: str
    ) -> str:
        return (
            generation_sha
            if actor == "github-actions[bot]" and queue_id and generation_sha
            else run_id
        )

    assert (
        concurrency_suffix("github-actions[bot]", "snap", "queue-generation", "run-1")
        == "queue-generation"
    )
    assert (
        concurrency_suffix("manual-user", "snap", "queue-generation", "run-2")
        == "run-2"
    )
    assert concurrency_suffix("manual-user", "", "queue-generation", "run-3") == "run-3"
    assert concurrency_suffix("github-actions[bot]", "snap", "", "run-4") == "run-4"
    inputs = trigger["workflow_dispatch"]["inputs"]
    assert len(inputs) <= 25  # GitHub rejects the entire workflow above this cap.
    assert "allowlisted reviewed SHA" in inputs["rulespec_ref"]["description"]
    assert "artifact-only" in inputs["rulespec_ref"]["description"]
    assert inputs["country"] == {
        "description": "Canonical RuleSpec country checkout (for rulespec-<country>)",
        "required": True,
        "default": "us",
        "type": "string",
    }
    assert inputs["open_pr"]["type"] == "boolean"
    assert inputs["open_pr"]["default"] is False
    assert inputs["repair_run_id"] == {
        "description": (
            "Prior failed protected run ID, or reviewed memo success run "
            "35160240952 for tests-only revision"
        ),
        "required": False,
        "type": "string",
    }
    assert "repair_run_lane" not in inputs
    assert "repair_rulespec_path" not in inputs
    assert "repair_candidate_tests_only" not in inputs
    assert inputs["pr_base_branch"]["type"] == "string"
    assert inputs["pr_base_branch"]["default"] == "main"
    assert inputs["source_bundle_json"] == {
        "description": (
            "Atomic source input: corpus-artifact-transport/v1 wrapping v3 "
            "with signed corpus/provision export run IDs (fresh, or exact authenticated "
            "legacy-primary repair after dependent failure); "
            "corpus-provision-prefetch/v1 wrapping exact v2-v3 with signed provision run IDs; "
            "legacy citation array/refresh object, v2-v5 contract, "
            "or v6 {transaction: exact v2-v5, repair_mode: full_artifact|tests_only} "
            "for an authenticated failed ordinary single-target repair"
        ),
        "required": False,
        "default": "[]",
        "type": "string",
    }
    assert "canonical_refresh_bundle_json" not in inputs
    assert inputs["existing_signed_imports_json"] == {
        "description": (
            "JSON array of tracked same-jurisdiction signed-v5 modules to reuse "
            "as direct imports"
        ),
        "required": False,
        "default": "[]",
        "type": "string",
    }
    assert inputs["replace_rulespec_path"]["required"] is False
    assert inputs["replace_legacy_rulespec_path"]["required"] is False
    assert inputs["dependent_citation"]["required"] is False
    assert inputs["dependent_review_finding"]["required"] is False
    assert inputs["second_dependent_citation"]["required"] is False
    assert inputs["second_dependent_review_finding"]["required"] is False
    assert inputs["queue_id"]["required"] is False
    assert inputs["queue_item_id"]["required"] is False
    assert inputs["queue_manifest_sha256"]["required"] is False
    assert inputs["queue_item_generation_sha256"]["required"] is False
    assert inputs["queue_dispatcher_run_id"]["required"] is False
    assert "[${{ inputs.queue_id || 'adhoc' }}:" in workflow["run-name"]

    job = workflow["jobs"]["encode"]
    assert job["name"] == "Queue protected signed RuleSpec re-encode"
    assert job["environment"] == "production-signing"
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "github.actor == 'github-actions[bot]'" in job["if"]
    assert "github.run_attempt == 1" in job["if"]
    attempt_step = next(
        step
        for step in workflow["jobs"]["attempt_budget"]["steps"]
        if step.get("name") == "Enforce failed-attempt budget"
    )
    assert attempt_step["env"]["REPAIR_RUN_ID"] == "${{ inputs.repair_run_id }}"
    steps = job["steps"]
    country_step = next(
        step for step in steps if step.get("name") == "Validate country routing input"
    )
    assert "prepare_signed_backfill.py" in country_step["run"]
    assert 'validate-country "$COUNTRY"' in country_step["run"]
    assert "validate-queue-tracking" in country_step["run"]
    assert '"$QUEUE_ID" "$QUEUE_ITEM_ID"' in country_step["run"]
    assert '"$QUEUE_MANIFEST_SHA256"' in country_step["run"]
    assert '"$QUEUE_ITEM_GENERATION_SHA256"' in country_step["run"]
    assert "prepare_signed_queue.py" in country_step["run"]
    assert "validate-dispatch" in country_step["run"]
    assert "QUEUE_DISPATCHER_RUN_ID" in country_step["env"]
    assert (
        "queue target must be created by an authenticated dispatcher"
        in (country_step["run"])
    )
    assert 'GITHUB_RUN_ATTEMPT" != "1"' in country_step["run"]
    assert "dispatch-signed-snap-queue.yml" in country_step["run"]
    assert ".run_attempt >= 1" in country_step["run"]
    assert "jobs?filter=all&per_page=100" in country_step["run"]
    assert "Dispatch protected SNAP queue" in country_step["run"]
    assert '.conclusion == "skipped"' in country_step["run"]
    assert "snap-queue-reconciliation-$QUEUE_DISPATCHER_RUN_ID" in (country_step["run"])
    assert "snap-queue-plan.json" in country_step["run"]
    assert "dispatched-run-records.jsonl" in country_step["run"]
    assert "workflow_run_id == $run_id" in country_step["run"]
    assert "workflow_run_attempt == 1" in country_step["run"]
    assert (
        '"axiom-encode/data/encoding-queues/${QUEUE_ID}.json"' in (country_step["run"])
    )
    assert steps.index(country_step) < next(
        index
        for index, step in enumerate(steps)
        if step.get("name") == "Checkout canonical RuleSpec country"
    )
    checkout_steps = [
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkout_steps
    assert all(step["with"]["persist-credentials"] is False for step in checkout_steps)
    assert all(step["with"]["fetch-depth"] == 0 for step in checkout_steps)

    source_bundle_step = next(
        step for step in steps if step.get("name") == "Validate atomic source inputs"
    )
    source_bundle_command = source_bundle_step["run"]
    assert _reads_source_bundle_file(source_bundle_step)
    assert SOURCE_BUNDLE_LOADER in source_bundle_command
    assert source_bundle_command.index(SOURCE_BUNDLE_LOADER) < (
        source_bundle_command.index("split-atomic-source-input")
    )
    assert source_bundle_step["env"]["EXISTING_SIGNED_IMPORTS_JSON"] == (
        "${{ inputs.existing_signed_imports_json }}"
    )
    assert source_bundle_step["env"]["REPAIR_RUN_ID"] == ("${{ inputs.repair_run_id }}")
    assert "split-atomic-source-input" in source_bundle_command
    assert 'parse-source-bundle "$source_bundle_json"' in source_bundle_command
    assert 'primary_required_test_cases_json="$(jq -cer' in source_bundle_command
    assert "--primary-required-test-cases-json" in source_bundle_command
    assert "validate-source-add-targets" in source_bundle_command
    assert 'validate-source-add-targets "$RULESPEC_CHECKOUT"' in (source_bundle_command)
    assert 'parse-existing-signed-imports "$RULESPEC_CHECKOUT"' in (
        source_bundle_command
    )
    assert 'existing_import_args+=(--source-citation "$source_citation")' in (
        source_bundle_command
    )
    assert 'existing_import_args+=(--exclude-rulespec-path "$reserved_path")' in (
        source_bundle_command
    )
    assert '--primary-citation "$CITATION"' in source_bundle_command
    assert 'source_bundle_args+=(--exclude-citation "$DEPENDENT_CITATION")' in (
        source_bundle_command
    )
    assert (
        "queue-authorized re-encodes cannot add source inputs until queue "
        "generation identity binds them"
    ) in source_bundle_command
    assert (
        "source-bundle replacements cannot include dependent migrations"
        in source_bundle_command
    )
    assert (
        "source bundles require legacy replacements to merge first"
        in source_bundle_command
    )
    assert steps.index(source_bundle_step) > next(
        index
        for index, step in enumerate(steps)
        if step.get("name") == "Install encoder"
    )

    repair_step = next(
        step
        for step in steps
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    )
    repair_preflight = repair_step["run"].split('api_version="', 1)[0]
    assert "split-atomic-source-input" in repair_preflight
    normalized_preflight = " ".join(repair_preflight.replace("\\\n", " ").split())
    assert (
        "axiom-encode/.venv/bin/python "
        "axiom-encode/scripts/prepare_signed_backfill.py "
        'citation-rulespec-path "$DEPENDENT_CITATION"'
    ) in normalized_preflight
    identity_step = next(
        step
        for step in steps
        if step.get("name") == "Verify immutable checkout identities"
    )
    identity_command = identity_step["run"]
    assert "^[0-9a-f]{40}$" in identity_command
    assert "rev-parse HEAD" in identity_command
    assert "merge-base --is-ancestor" in identity_command
    assert "validate-rulespec-base" in identity_command
    assert '"$RULESPEC_REF" "$OPEN_PR" "$PR_BASE_BRANCH"' in identity_command
    assert identity_step["env"]["OPEN_PR"] == "${{ inputs.open_pr }}"
    assert identity_step["env"]["PR_BASE_BRANCH"] == ("${{ inputs.pr_base_branch }}")
    assert '"https://github.com/TheAxiomFoundation/rulespec-$COUNTRY"' in (
        identity_command
    )

    release_step = next(
        step
        for step in steps
        if step.get("name") == "Fetch pinned signed corpus release object"
    )
    assert release_step["env"] == {
        **SOURCE_BUNDLE_FILE_ENV,
        "CITATION": "${{ inputs.citation }}",
        "REPLACE_RULESPEC_PATH": "${{ inputs.replace_rulespec_path }}",
        "REPAIR_RUN_ID": "${{ inputs.repair_run_id }}",
        "QUEUE_ITEM_ID": "${{ inputs.queue_item_id }}",
        "QUEUE_ITEM_GENERATION_SHA256": "${{ inputs.queue_item_generation_sha256 }}",
        "QUEUE_DISPATCHER_RUN_ID": "${{ inputs.queue_dispatcher_run_id }}",
        "DEPENDENT_CITATION": "${{ inputs.dependent_citation }}",
        "SECOND_DEPENDENT_CITATION": "${{ inputs.second_dependent_citation }}",
        "DEPENDENT_REVIEW_FINDING": "${{ inputs.dependent_review_finding }}",
        "SECOND_DEPENDENT_REVIEW_FINDING": "${{ inputs.second_dependent_review_finding }}",
        "REPLACE_LEGACY_RULESPEC_PATH": "${{ inputs.replace_legacy_rulespec_path }}",
        "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "${{ inputs.legacy_exact_dependent_rulespec_path }}",
        "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "${{ inputs.second_legacy_exact_dependent_rulespec_path }}",
        "EXISTING_SIGNED_IMPORTS_JSON": "${{ inputs.existing_signed_imports_json }}",
        "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "${{ inputs.legacy_retained_successor_rulespec_paths_json }}",
        "TRUST_CORPUS_RELEASE_ROOT": "${{ vars.AXIOM_CORPUS_RELEASE_PUBLIC_KEY }}",
        "RELEASE_BASE_URL": ("https://pub-a8952f8657fc49fda358146ac001366c.r2.dev"),
        "RULESPEC_CHECKOUT": "rulespec-${{ inputs.country }}",
        "QUEUE_ID": "${{ inputs.queue_id }}",
        "QUEUE_MANIFEST_SHA256": "${{ inputs.queue_manifest_sha256 }}",
        "EXPORT_RUN": "${{ steps.corpus_artifact_transport.outputs.run_id }}",
    }
    release_command = release_step["run"]
    assert "materialize_corpus_release.py" in release_command
    assert "$RULESPEC_CHECKOUT/.axiom/toolchain.toml" in release_command
    assert 'pin --toolchain "$toolchain"' in release_command
    assert "validate-release-pin" in release_command
    assert '--manifest-sha256 "$QUEUE_MANIFEST_SHA256"' in release_command
    assert 'mktemp "$RUNNER_TEMP/' in release_command
    assert "/releases/${release_name}/${release_sha}.json" in release_command
    assert "--proto '=https' --proto-redir '=https' --tlsv1.2" in release_command
    assert f"--max-filesize {MAX_RELEASE_OBJECT_BYTES}" in release_command
    assert "NEXT_PUBLIC_SUPABASE_ANON_KEY" not in release_command
    assert "SUPABASE" not in release_command
    assert "jq -ce" in release_command
    assert "release_object" in release_command
    assert (
        'materialize --toolchain "$toolchain" --response "$response"' in release_command
    )
    assert "--corpus-root axiom-corpus" in release_command
    assert 'merge-base --is-ancestor "$release_commit" HEAD' in release_command
    assert "axiom_encode.corpus_artifact_transport materialize" in release_command
    fetch_step = next(
        step
        for step in steps
        if step.get("name") == "Fetch pinned corpus provision objects"
    )
    assert fetch_step["env"] == {
        "RELEASE_OBJECT": "${{ steps.pinned_corpus_release.outputs.release_object }}",
        "R2_ACCESS_KEY_ID": "${{ secrets.R2_CORPUS_READ_ACCESS_KEY_ID }}",
        "R2_SECRET_ACCESS_KEY": "${{ secrets.R2_CORPUS_READ_SECRET_ACCESS_KEY }}",
    }
    fetch_command = fetch_step["run"]
    assert "axiom_encode.corpus_artifact_transport" not in fetch_command
    assert "if [ -d axiom-corpus/.axiom/corpus-locks ]; then" in fetch_command
    assert 'select(.artifact_class == "provisions")' in fetch_command
    provision_filter = fetch_command.split("provision_paths_json=", 1)[1].split("'", 2)[
        1
    ]
    assert "\\" not in provision_filter
    if jq_binary := shutil.which("jq"):
        sample_release = {
            "content": {
                "artifacts": [
                    {
                        "artifact_class": "provisions",
                        "path": "data/corpus/provisions/a",
                    },
                    {"artifact_class": "documents", "path": "data/corpus/documents/b"},
                ]
            }
        }
        selected = subprocess.run(
            [jq_binary, "-ce", provision_filter],
            input=json.dumps(sample_release),
            text=True,
            capture_output=True,
            check=False,
        )
        assert selected.returncode == 0, selected.stderr
        assert json.loads(selected.stdout) == ["data/corpus/provisions/a"]
        sample_release["content"]["artifacts"] = []
        missing = subprocess.run(
            [jq_binary, "-ce", provision_filter],
            input=json.dumps(sample_release),
            text=True,
            capture_output=True,
            check=False,
        )
        assert missing.returncode != 0
    assert "axiom-corpus-ingest corpus fetch --repo axiom-corpus" in fetch_command
    assert '--no-cache --verify "${fetch_args[@]}"' in fetch_command
    assert "test -d axiom-corpus/data/corpus/provisions" in fetch_command

    repair_step = next(
        step
        for step in steps
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    )
    assert repair_step["id"] == "repair_candidate"
    assert repair_step["if"] == "${{ inputs.repair_run_id != '' }}"
    assert repair_step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert repair_step["env"]["REPAIR_RUN_ID"] == "${{ inputs.repair_run_id }}"
    assert "REPAIR_RUN_LANE" not in repair_step["env"]
    assert "REPAIR_RULESPEC_PATH" not in repair_step["env"]
    assert repair_step["env"]["RULESPEC_CHECKOUT"] == ("rulespec-${{ inputs.country }}")
    assert "REPAIR_TESTS_ONLY" not in repair_step["env"]
    repair_command = repair_step["run"]
    install_step = next(step for step in steps if step.get("name") == "Install encoder")
    assert steps.index(install_step) < steps.index(repair_step)
    assert "axiom-encode/.venv/bin/python" in repair_command
    assert '.conclusion == "failure"' in repair_command
    assert '.event == "workflow_dispatch"' in repair_command
    assert '.head_branch == "main"' in repair_command
    assert ".run_attempt == 1" in repair_command
    assert '.path == ".github/workflows/targeted-signed-reencode.yml"' in repair_command
    assert "merge-base --is-ancestor" in repair_command
    assert '"$repair_encoder_commit" "$GITHUB_SHA"' in repair_command
    assert "legacy replay also requires its exact target path" in repair_command
    assert _reads_source_bundle_file(repair_step)
    assert repair_command.index(SOURCE_BUNDLE_LOADER) < repair_command.index(
        'resolve-atomic-repair-mode "${ATOMIC_SOURCE_JSON:-[]}"'
    )
    assert "repair_tests_only=\"$(jq -r '.tests_only'" in repair_command
    assert 'echo "tests_only=$repair_tests_only" >> "$GITHUB_OUTPUT"' in (
        repair_command
    )
    assert 'if [ "$REPAIR_RUN_ID" = "35160240952" ]; then' in (repair_command)
    assert "79ffd74fe3d3c83665335ec64feb7458d9cc877a" in repair_command
    assert 'git -C "$RULESPEC_CHECKOUT" diff --quiet HEAD' in repair_command
    assert 'test ! -L "$RULESPEC_CHECKOUT/$candidate_tests_path"' in repair_command
    assert 'test -n "$REPLACE_RULESPEC_PATH"' not in repair_command
    assert "targeted-reencode-failure-${REPAIR_RUN_ID}-1" in repair_command
    assert "extract_repair_candidate.py" in repair_command
    assert '--atomic-source-json "$ATOMIC_SOURCE_JSON"' in repair_command
    assert (
        '--existing-signed-imports-json "${EXISTING_SIGNED_IMPORTS_JSON:-[]}"'
        in repair_command
    )
    assert "echo \"lane=$(jq -r '.lane'" in repair_command
    assert '.lane == "source-only"' in repair_command
    assert 'if [ -n "$repair_candidate_path" ]; then' in repair_command
    assert '--repair-lane "$REPAIR_RUN_LANE"' in repair_command
    for immutable_argument in (
        "--citation",
        "--country",
        "--encoder-commit",
        "--corpus-ref",
        "--rules-engine-ref",
        "--rulespec-ref",
        "--replace-rulespec-path",
        "--transaction-citation",
        "--transaction-rulespec-path",
        "--workflow-run-id",
    ):
        assert immutable_argument in repair_command
    assert "--allow-rulespec-base-advance" in repair_command
    assert "verify_repair_base_advance.py" in repair_command
    assert '--source-ref "$repair_source_rulespec_ref"' in repair_command
    assert '--current-ref "$RULESPEC_REF"' in repair_command
    assert '--candidate-path "$repair_candidate_path"' in repair_command
    assert '--rulespec-path "$repair_rulespec_path"' in repair_command
    assert 'echo "runner=$(jq -r' in repair_command
    assert 'echo "source_rulespec_ref=$repair_source_rulespec_ref"' in repair_command

    provision_step = next(
        step
        for step in steps
        if step.get("name") == "Provision protected signing supervisor"
    )
    assert provision_step["id"] == "provision_signing_supervisor"
    assert steps.index(repair_step) < steps.index(provision_step)
    assert "sudo chown 0:0 /opt" in provision_step["run"]
    assert "sudo chmod go-w /opt" in provision_step["run"]
    assert "--git /usr/bin/git" in provision_step["run"]
    assert (
        '--encoder-git-root "$GITHUB_WORKSPACE/axiom-encode"' in provision_step["run"]
    )
    # The newest versioned main commit, proven again against the run head.
    assert '--encoder-commit "$AXIOM_ENCODER_COMMIT"' in provision_step["run"]
    assert '--workflow-commit "$GITHUB_SHA"' in provision_step["run"]
    assert (
        "--encoder-origin-repository "
        "github.com/TheAxiomFoundation/axiom-encode" in provision_step["run"]
    )

    routing_step = next(
        step
        for step in steps
        if step.get("name") == "Verify protected RuleSpec routing"
    )
    routing_command = routing_step["run"]
    assert "trusted_path=/opt/axiom-verification/python/bin" in routing_command
    assert 'env -i PATH="$trusted_path" HOME="$trusted_home"' in routing_command
    assert "canonical_rulespec_repo_name(checkout)" in routing_command
    assert "inspect_canonical_rulespec_checkout" in routing_command
    assert '_harden_signing_capability_process(role="routing-probe")' in routing_command
    assert "libc.prctl(38, 1, 0, 0, 0)" in routing_command
    assert "protected RuleSpec routing rejected checkout" in routing_command
    assert "hardened RuleSpec routing rejected checkout" in routing_command

    cascade_step = next(
        step for step in steps if step.get("name") == "Validate dependent cascade"
    )
    assert "inputs.dependent_citation != ''" in cascade_step["if"]
    assert "inputs.second_dependent_citation != ''" in cascade_step["if"]
    assert "validate-dependent-cascade" in cascade_step["run"]
    assert 'dependent_citations=("$DEPENDENT_CITATION")' in cascade_step["run"]
    assert (
        'dependent_citations+=("$SECOND_DEPENDENT_CITATION")' in (cascade_step["run"])
    )
    assert (
        '"$RULESPEC_CHECKOUT" "$CITATION" "${dependent_citations[@]}"'
        not in (cascade_step["run"])
    )
    assert cascade_step["env"]["REPLACE_RULESPEC_PATH"] == (
        "${{ inputs.replace_rulespec_path }}"
    )
    assert 'cascade_target="$REPLACE_RULESPEC_PATH"' in cascade_step["run"]
    assert 'cascade_target="$REPLACE_LEGACY_RULESPEC_PATH"' in cascade_step["run"]
    assert (
        'cascade_args+=(--target-rulespec-path "$cascade_target")'
        in cascade_step["run"]
    )
    assert 'cascade_args+=("${dependent_citations[@]}")' in cascade_step["run"]
    assert "--allow-proof-import-subset" in cascade_step["run"]
    assert (
        "all-direct|all-direct-proof-chain|proof-import-subset|proof-import-subset-chain|proof-import-chain"
        in cascade_step["run"]
    )
    assert 'cascade_result="$("${cascade_args[@]}")"' in cascade_step["run"]
    assert "cascade_args+=(--json)" in cascade_step["run"]
    assert "DEPENDENT_CASCADE_MODE=%s" in cascade_step["run"]
    assert "DEPENDENT_RULESPEC_PATHS_JSON=%s" in cascade_step["run"]

    signed_import_step = next(
        step for step in steps if step.get("name") == "Verify existing signed imports"
    )
    signed_import_command = signed_import_step["run"]
    assert steps.index(cascade_step) < steps.index(signed_import_step)
    assert "/opt/axiom-verification/axiom-encode-signing-supervisor" in (
        signed_import_command
    )
    assert "signed-import-inventory" in signed_import_command
    assert '--base-ref "$RULESPEC_REF"' in signed_import_command
    assert '--rulespec-path "$existing_import_path"' in signed_import_command
    assert '> "$RUNNER_TEMP/existing-signed-import-inventory.json"' in (
        signed_import_command
    )

    apply_step = next(
        step
        for step in steps
        if step.get("name") == "Encode, review, validate, and apply"
    )
    assert apply_step["id"] == "prepare_encode_apply"
    assert "AXIOM_ENCODE_APPLY_SIGNING_KEY" not in apply_step["env"]
    signer_step = next(step for step in steps if step.get("id") == "apply_signing_01")
    assert signer_step["env"]["AXIOM_ENCODE_APPLY_SIGNING_KEY"] == (
        "${{ secrets.AXIOM_ENCODE_APPLY_SIGNING_KEY }}"
    )
    assert "AXIOM_ENCODE_APPLY_CHECKOUT" not in apply_step["env"]
    command = apply_step["run"]
    assert "run_signed_encode()" in command
    signer_command = signer_step["run"]
    assert "/opt/axiom-verification/axiom-encode-apply-signer run" in signer_command
    assert "--key-env AXIOM_ENCODE_APPLY_SIGNING_KEY" in signer_command
    assert (
        "TheAxiomFoundation/axiom-encode/.github/workflows/"
        "targeted-signed-reencode.yml@refs/heads/main" in signer_command
    )
    assert "--allowed-event-name workflow_dispatch" in signer_command
    assert "--apply" in command
    assert "--require-complete-source-unit" in command
    assert 'local require_complete_source_unit="${10:-true}"' in command
    assert 'target_require_complete_source_unit="$(jq -r' in command
    assert 'manifest_only_refresh="$(jq -r' in command
    assert "'.manifest_only_refresh // false'" in command
    assert 'if [ "$manifest_only_refresh" = "true" ]' in command
    assert "refresh-applied-manifest" in command
    assert '--rulespec-path "$REPLACE_RULESPEC_PATH"' in command
    assert '--run-id "$GITHUB_RUN_ID"' in command
    assert (
        "manifest-only refresh requires exactly one existing target and cannot mix "
        "with other transaction modes"
    ) in command
    assert (
        "scoped source-unit validation requires a normal source-bundle replacement"
        in command
    )
    assert '"$target_require_complete_source_unit"' in command
    assert "--emit-final-rejected-candidate" in command
    assert '"$RUNNER_TEMP/generated/$output_lane/final-rejected-candidate"' in command
    assert 'mkdir -p "$RUNNER_TEMP/generated/$output_lane"' in command
    assert command.index(
        'mkdir -p "$RUNNER_TEMP/generated/$output_lane"'
    ) < command.index("local -a args=(")
    assert "--skip-reviewers" not in command
    assert 'mktemp -d "$RUNNER_TEMP/axiom-targeted-review-finding.XXXXXX"' in command
    assert 'review_finding_path="$review_finding_dir/review-finding.txt"' in command
    assert "$GITHUB_WORKSPACE/axiom-rules-engine/.axiom-targeted" not in command
    assert "printf '%s\\n' \"$review_finding\"" in command
    assert 'args+=(--review-findings "$review_finding_path")' in command
    assert '--repair-candidate-root "$candidate_root"' in command
    assert (
        'if [ -n "${REPAIR_CANDIDATE_ROOT:-}" ] && \\\n'
        '     { [ "$output_lane" = "$REPAIR_RUN_LANE" ] || \\\n'
        '       { [ "$REPAIR_RUN_LANE" = "target" ] && \\\n'
        '         [[ "$output_lane" =~ ^target(-preflight)?$ ]]; }; }; then'
    ) in command
    assert '--repair-candidate-path "$candidate_path"' in command
    assert "--repair-candidate-rulespec-sha256" in command
    assert '"$candidate_rulespec_sha256"' in command
    assert "--repair-candidate-tests-sha256" in command
    assert '"$candidate_tests_sha256"' in command
    assert '[[ "$output_lane" =~ ^source-[0-9]{2}$ ]]' in command
    assert ".lane == $lane and .citation == $citation" in command
    assert '--source-rulespec-paths-json "$source_rulespec_paths_json"' in command
    assert "--existing-signed-imports-json" in command
    assert 'source_repair_candidates_json="$(' in command
    assert "args+=(--repair-candidate-tests-only)" in command
    assert (
        len(
            re.findall(
                r'"\$required_imports_enabled" "\[\]" \\\n[ \t]+'
                r'"\$primary_required_test_cases_json"',
                command,
            )
        )
        == 2
    )
    assert apply_step["env"]["REPAIR_CANDIDATE_ROOT"] == (
        "${{ steps.repair_candidate.outputs.root }}"
    )
    assert apply_step["env"]["REPAIR_CANDIDATE_PATH"] == (
        "${{ steps.repair_candidate.outputs.path }}"
    )
    assert apply_step["env"]["REPAIR_CANDIDATE_RULESPEC_SHA256"] == (
        "${{ steps.repair_candidate.outputs.rulespec_sha256 }}"
    )
    assert apply_step["env"]["REPAIR_CANDIDATE_TESTS_SHA256"] == (
        "${{ steps.repair_candidate.outputs.tests_sha256 }}"
    )
    assert apply_step["env"]["REPAIR_TESTS_ONLY"] == (
        "${{ steps.repair_candidate.outputs.tests_only }}"
    )
    assert (
        apply_step["env"]["REPAIR_RUN_LANE"]
        == "${{ steps.repair_candidate.outputs.lane }}"
    )
    assert apply_step["env"]["REPAIR_RULESPEC_PATH"] == (
        "${{ steps.repair_candidate.outputs.rulespec_path }}"
    )
    assert ': "${REPAIR_TESTS_ONLY:=false}"' in command
    assert "REPAIR_TESTS_ONLY=false" not in command
    assert "REPAIR_TESTS_ONLY=true" not in command
    assert "args+=(--apply-target-only)" in command
    assert 'args+=(--replace-rulespec-path "$replacement_path")' in command
    assert 'local require_direct_imports="$7"' in command
    assert 'args+=(--required-import-rulespec-path "$required_import_path")' in (
        command
    )
    assert "--legacy-dependent-rulespec-path" in command
    assert "dependent_rulespec_path=\"$(jq -er '.[0]'" in command
    assert '[ "$target_only" = "true" ]' in command
    assert (
        "queue-authorized re-encodes cannot override the RuleSpec target path"
        in command
    )
    assert '--output "$RUNNER_TEMP/generated/$output_lane"' in command
    assert '"$SECOND_DEPENDENT_CITATION"' in command
    assert '"$SECOND_DEPENDENT_REVIEW_FINDING" false dependent-2 \\' in command
    assert '"$second_replacement_path" "" false' in command
    assert '"$second_dependent_rulespec_path" != "$canonical_second_path"' in command
    assert '"$CITATION" "$REVIEW_FINDING" "$primary_target_only" target \\\n' in command
    assert 'local scheduled_dependent_paths_json="${11:-[]}"' in command
    assert "--scheduled-dependent-rulespec-path" in command
    assert 'DEPENDENT_CASCADE_MODE:-}" = "proof-import-subset"' in command
    assert 'DEPENDENT_CASCADE_MODE:-}" = "proof-import-subset-chain"' in command
    assert 'DEPENDENT_CASCADE_MODE:-}" = "proof-import-chain"' in command
    assert 'DEPENDENT_CASCADE_MODE:-}" = "source-bound-proof-alias"' in command
    assert 'scheduled_dependent_paths_json="$(' in command
    assert '--arg first "$dependent_rulespec_path"' in command
    assert '"$DEPENDENT_CITATION" "$DEPENDENT_REVIEW_FINDING" \\\n' in command
    assert '"$REPLACE_RULESPEC_PATH" "$REPLACE_LEGACY_RULESPEC_PATH"' in command
    assert '"$CITATION" "$REVIEW_FINDING" false \\\n' in command
    assert "dependent review finding is required with dependent citation" in command
    assert "parse-source-bundle" in command
    assert "parse-existing-signed-imports" in command
    assert "parse-canonical-refresh-bundle" in command
    assert "verify-canonical-refresh-target" in command
    assert '"$refresh_citation" "$refresh_finding" false "$refresh_lane"' in command
    assert '"$RUNNER_TEMP/existing-signed-import-paths.txt"' in command
    assert "source_bundle_count + existing_import_count" in command
    assert '> "$RUNNER_TEMP/source-bundle.json"' in command
    assert '> "$RUNNER_TEMP/source-bundle-citations.txt"' in command
    assert 'source_lane="$(printf \'source-%02d\' "$source_index")"' in command
    assert '"$source_citation" "" true "$source_lane" "" "" false' in command
    assert '"$CITATION" "$REVIEW_FINDING" false target-preflight \\' in command
    assert '"$REPLACE_RULESPEC_PATH" "" false' in command
    assert "source bundles require legacy replacements to merge first" in command
    assert "source-bundle replacements cannot include dependent migrations" in command
    assert "Canonicalize signed replacement target before source bundle" in command
    assert "checkpoint_signed_changes()" in command
    assert "unset AXIOM_ENCODE_APPLY_SIGNING_KEY" in command
    assert ') > "$guard_json" 2> "$guard_stderr"' in command
    assert 'local guard_status="$?"' in command
    assert "if ! jq -e -s" in command
    assert "length == 1" in command
    assert 'and keys == ["issues", "passed", "repo"]' in command
    assert 'and (.issues | type == "array"' in command
    assert 'if [ "$guard_status" -eq 0 ]; then' in command
    assert 'checkpoint-guard-generated.stdout.log"' in command
    assert '"$workflow_python" "$backfill_helper" stage "$RULESPEC_CHECKOUT"' in (
        command
    )
    assert 'commit -m "$message"' in command
    source_loop = "while IFS= read -r source_citation; do"
    assert command.rindex(source_loop) < command.rindex('"$CITATION" "$REVIEW_FINDING"')
    assert "Compose signed source bundle for ${CITATION}" in command
    assert (
        "queue-authorized re-encodes cannot add source inputs until queue "
        "generation identity binds them"
    ) in command
    assert steps.index(cascade_step) < steps.index(apply_step)
    assert steps.index(signed_import_step) < steps.index(apply_step)

    failure_package_step = next(
        step
        for step in steps
        if step.get("name") == "Package failed re-encode diagnostics"
    )
    assert steps.index(
        upload_step := next(
            step
            for step in steps
            if step.get("name") == "Upload signed re-encode artifact"
        )
    ) + 1 == steps.index(failure_package_step)
    assert failure_package_step["if"] == "${{ failure() && !cancelled() }}"
    assert set(failure_package_step["env"]) == {
        "RETIRED_SOURCE_METADATA_REQUEST_CONCLUSION",
        "RETIRED_SOURCE_METADATA_REQUEST_OUTCOME",
        "RETIRED_SOURCE_METADATA_MIGRATION_CONCLUSION",
        "RETIRED_SOURCE_METADATA_MIGRATION_OUTCOME",
        "PACKAGE_RETIRED_SOURCE_METADATA_CHANGES_CONCLUSION",
        "PACKAGE_RETIRED_SOURCE_METADATA_CHANGES_OUTCOME",
        "COMMIT_RETIRED_SOURCE_METADATA_MIGRATION_CONCLUSION",
        "COMMIT_RETIRED_SOURCE_METADATA_MIGRATION_OUTCOME",
        "PUBLISH_RETIRED_SOURCE_METADATA_PULL_REQUEST_CONCLUSION",
        "PUBLISH_RETIRED_SOURCE_METADATA_PULL_REQUEST_OUTCOME",
        "ATOMIC_SOURCE_JSON_FILE",
        "ATOMIC_SOURCE_JSON_SHA256",
        "CITATION",
        "CORPUS_REF",
        "COUNTRY",
        "DEPENDENT_CITATION",
        "ENCODE_APPLY_CONCLUSION",
        "ENCODE_APPLY_OUTCOME",
        "EXISTING_SIGNED_IMPORTS_JSON",
        "FINALIZE_SIGNED_REENCODE_ARTIFACT_CONCLUSION",
        "FINALIZE_SIGNED_REENCODE_ARTIFACT_OUTCOME",
        "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH",
        "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON",
        "OPEN_PR",
        "PACKAGE_EXACT_GENERATED_CHANGES_CONCLUSION",
        "PACKAGE_EXACT_GENERATED_CHANGES_OUTCOME",
        "COMMIT_REVIEWED_LANE_CHANGES_CONCLUSION",
        "COMMIT_REVIEWED_LANE_CHANGES_OUTCOME",
        "PR_BASE_BRANCH",
        "REPAIR_CANDIDATE_CONCLUSION",
        "REPAIR_CANDIDATE_LANE",
        "REPAIR_CANDIDATE_OUTCOME",
        "REPAIR_CANDIDATE_PATH",
        "REPAIR_CANDIDATE_RUNNER",
        "REPAIR_CANDIDATE_SOURCE_RULESPEC_REF",
        "REPAIR_CANDIDATE_RULESPEC_SHA256",
        "REPAIR_CANDIDATE_TESTS_SHA256",
        "REPAIR_RUN_ID",
        "REPAIR_EXECUTION_JSON",
        "PROVISION_SIGNING_SUPERVISOR_CONCLUSION",
        "PUBLISH_LANE_PULL_REQUEST_CONCLUSION",
        "PUBLISH_LANE_PULL_REQUEST_OUTCOME",
        "QUEUE_DISPATCHER_RUN_ID",
        "QUEUE_ID",
        "QUEUE_ITEM_GENERATION_SHA256",
        "QUEUE_ITEM_ID",
        "QUEUE_MANIFEST_SHA256",
        "REPLACE_LEGACY_RULESPEC_PATH",
        "REPLACE_RULESPEC_PATH",
        "RULES_ENGINE_REF",
        "RULESPEC_REF",
        "SECOND_DEPENDENT_CITATION",
        "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH",
        "UPLOAD_SIGNED_REENCODE_ARTIFACT_CONCLUSION",
        "UPLOAD_SIGNED_REENCODE_ARTIFACT_OUTCOME",
        "VERIFY_EXISTING_SIGNED_IMPORT_INTEGRITY_CONCLUSION",
        "VERIFY_EXISTING_SIGNED_IMPORT_INTEGRITY_OUTCOME",
        "VERIFY_GENERATED_PROVENANCE_CONCLUSION",
        "VERIFY_GENERATED_PROVENANCE_OUTCOME",
    }
    assert (
        failure_package_step["env"]["PROVISION_SIGNING_SUPERVISOR_CONCLUSION"]
        == "${{ steps.provision_signing_supervisor.conclusion }}"
    )
    assert "toJSON(steps)" not in json.dumps(failure_package_step)
    assert failure_package_step["env"]["REPAIR_CANDIDATE_PATH"] == (
        "${{ steps.repair_candidate.outputs.path }}"
    )
    assert failure_package_step["env"]["REPAIR_CANDIDATE_LANE"] == (
        "${{ steps.repair_candidate.outputs.lane }}"
    )
    assert failure_package_step["env"]["REPAIR_CANDIDATE_RUNNER"] == (
        "${{ steps.repair_candidate.outputs.runner }}"
    )
    assert failure_package_step["env"]["REPAIR_CANDIDATE_SOURCE_RULESPEC_REF"] == (
        "${{ steps.repair_candidate.outputs.source_rulespec_ref }}"
    )
    assert failure_package_step["env"]["REPAIR_CANDIDATE_RULESPEC_SHA256"] == (
        "${{ steps.repair_candidate.outputs.rulespec_sha256 }}"
    )
    assert failure_package_step["env"]["REPAIR_CANDIDATE_TESTS_SHA256"] == (
        "${{ steps.repair_candidate.outputs.tests_sha256 }}"
    )
    failure_package_command = failure_package_step["run"]
    assert "workflow_python=/usr/bin/python3" in failure_package_command
    assert '"${PROVISION_SIGNING_SUPERVISOR_CONCLUSION:-}" = success' in (
        failure_package_command
    )
    assert "workflow_python=/opt/axiom-verification/python/bin/python" in (
        failure_package_command
    )
    assert 'test -x "$workflow_python"' in failure_package_command
    assert '"$workflow_python" -I -' in failure_package_command
    assert "read_bounded_regular_file" in failure_package_command
    assert "followlinks=False" in failure_package_command
    assert "generated diagnostics exceed entry limit" in failure_package_command
    assert "generated diagnostics exceed file limit" in failure_package_command
    assert "generated diagnostics exceed size limit" in failure_package_command
    assert 'tar -cf "$RUNNER_TEMP/targeted-reencode-failure.tar"' in (
        failure_package_command
    )
    assert '-C "$artifact" .' in failure_package_command
    assert '"failed_steps": failed_steps' in failure_package_command
    assert '"generated_lanes": generated_lanes' in failure_package_command
    assert '"queue_item_generation_sha256"' in failure_package_command
    assert '"step_outcomes": step_outcomes' in failure_package_command
    assert '"schema": "axiom-encode/failed-reencode-diagnostics/v1"' in (
        failure_package_command
    )
    assert 'guard_root / "repair-candidate.json"' not in failure_package_command
    assert "consumed_rulespec_sha256 = os.environ.get(" in failure_package_command
    assert "consumed_tests_sha256 = os.environ.get(" in failure_package_command

    failure_upload_step = next(
        step
        for step in steps
        if step.get("name") == "Upload failed re-encode diagnostics"
    )
    assert steps.index(failure_package_step) + 1 == steps.index(failure_upload_step)
    assert "failure() && !cancelled()" in failure_upload_step["if"]
    assert (
        "steps.package_failed_reencode_diagnostics.outcome == 'success'"
        in (failure_upload_step["if"])
    )
    assert failure_upload_step["with"] == {
        "name": (
            "targeted-reencode-failure-${{ github.run_id }}-${{ github.run_attempt }}"
        ),
        "path": "${{ runner.temp }}/targeted-reencode-failure.tar",
        "if-no-files-found": "error",
        "retention-days": 90,
    }

    integrity_step = next(
        step
        for step in steps
        if step.get("name") == "Verify existing signed import integrity"
    )
    assert integrity_step["id"] == "verify_existing_signed_import_integrity"
    integrity_command = integrity_step["run"]
    assert steps.index(apply_step) < steps.index(integrity_step)
    assert "signed-import-inventory" in integrity_command
    assert "existing-signed-import-inventory-final.json" in integrity_command
    assert "cmp --silent" in integrity_command

    package_step = next(
        step for step in steps if step.get("name") == "Package exact generated changes"
    )
    assert package_step["id"] == "package_exact_generated_changes"
    package_command = package_step["run"]
    assert package_step["env"]["REVIEW_FINDING_PRESENT"] == (
        "${{ inputs.review_finding != '' }}"
    )
    assert package_step["env"]["REVIEW_FINDING"] == "${{ inputs.review_finding }}"
    assert package_step["env"]["DEPENDENT_REVIEW_FINDING_PRESENT"] == (
        "${{ inputs.dependent_review_finding != '' }}"
    )
    assert package_step["env"]["DEPENDENT_REVIEW_FINDING"] == (
        "${{ inputs.dependent_review_finding }}"
    )
    assert package_step["env"]["SECOND_DEPENDENT_REVIEW_FINDING"] == (
        "${{ inputs.second_dependent_review_finding }}"
    )
    assert package_step["env"]["PR_BASE_BRANCH"] == ("${{ inputs.pr_base_branch }}")
    assert package_step["env"]["RULESPEC_REF"] == "${{ inputs.rulespec_ref }}"
    assert package_step["env"]["REPAIR_CANDIDATE_PATH"] == (
        "${{ steps.repair_candidate.outputs.path }}"
    )
    assert package_step["env"]["REPAIR_CANDIDATE_LANE"] == (
        "${{ steps.repair_candidate.outputs.lane }}"
    )
    assert package_step["env"]["REPAIR_CANDIDATE_RUNNER"] == (
        "${{ steps.repair_candidate.outputs.runner }}"
    )
    assert package_step["env"]["REPAIR_CANDIDATE_SOURCE_RULESPEC_REF"] == (
        "${{ steps.repair_candidate.outputs.source_rulespec_ref }}"
    )
    assert package_step["env"]["REPAIR_CANDIDATE_RULESPEC_SHA256"] == (
        "${{ steps.repair_candidate.outputs.rulespec_sha256 }}"
    )
    assert package_step["env"]["REPAIR_CANDIDATE_TESTS_SHA256"] == (
        "${{ steps.repair_candidate.outputs.tests_sha256 }}"
    )
    assert '"$RULESPEC_REF" > "$artifact/tracked.patch"' in package_command
    assert '"$RULESPEC_REF" HEAD >> "$artifact/status.txt"' in package_command
    assert "diff --binary --full-index HEAD" not in package_command
    assert 'cp "$RUNNER_TEMP/source-bundle.json" "$artifact/source-bundle.json"' in (
        package_command
    )
    assert (
        'cp "$RUNNER_TEMP/canonical-refresh-bundle.json" \\\n'
        '  "$artifact/canonical-refresh-bundle.json"'
    ) in package_command
    assert '"$artifact/existing-signed-imports.json"' in package_command
    assert '"$artifact/signed-import-inventory.json"' in package_command
    assert '"$artifact/context-manifest.json"' in package_command
    assert '".axiom/encoding-manifests"' in package_command
    assert 'citation = effective.get("citation")' in package_command
    assert 'evidence_manifest["context_manifest_file"]' in package_command
    assert "evidence_manifest.get(" in package_command
    assert "is still pending" in package_command
    assert "primary_paths != [normalized_replacement_path]" in package_command
    assert "replacement apply manifest primary path does not " in package_command
    assert "match the requested RuleSpec target" in package_command
    assert 'finding.get("content")' in package_command
    assert 'finding.get("sha256")' in package_command
    assert '"dependent-context-manifest.json"' in package_command
    assert 'f"{source_lane}-context-manifest.json"' in package_command
    assert 'os.environ["RULESPEC_REF"], "--"' in package_command
    assert '"source_bundle": json.loads(' in package_command
    assert '"existing_signed_imports": json.loads(' in package_command
    assert '"signed_import_inventory_sha256": hashlib.sha256(' in package_command
    assert '"rulespec_base": os.environ["RULESPEC_REF"]' in package_command
    assert '"rulespec_generated_head": rev(os.environ["RULESPEC_CHECKOUT"])' in (
        package_command
    )
    assert '"pr_base_branch": os.environ["PR_BASE_BRANCH"]' in package_command
    assert '"queue_id": os.environ.get("QUEUE_ID") or None' in package_command
    assert '"queue_item_id": os.environ.get("QUEUE_ITEM_ID") or None' in (
        package_command
    )
    assert '"queue_item_generation_sha256": (' in package_command
    assert '"queue_manifest_sha256": (' in package_command
    assert '"repair_candidate": repair_candidate' in package_command
    assert 'Path(os.environ["RUNNER_TEMP"]) / "repair-candidate.json"' not in (
        package_command
    )
    assert "consumed_rulespec_sha256 = os.environ.get(" in package_command
    assert "consumed_tests_sha256 = os.environ.get(" in package_command
    assert '"repair_run_id": os.environ.get("REPAIR_RUN_ID") or None' in (
        package_command
    )
    assert '"workflow_run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"])' in (
        package_command
    )
    trusted_python = "/opt/axiom-verification/python/bin/python"
    assert f"workflow_python=({trusted_python} -I)" in package_command
    assert '"${workflow_python[@]}" - \\\n' in package_command

    commit_step = next(
        step
        for step in steps
        if step.get("name") == "Commit reviewed lane changes locally"
    )
    assert commit_step["id"] == "commit_reviewed_lane_changes"
    assert _reads_source_bundle_file(commit_step)
    assert SOURCE_BUNDLE_LOADER in commit_step["run"]
    assert 'manifest_only_refresh="$(jq -r \\' in commit_step["run"]
    assert '[ "$manifest_only_refresh" = "true" ] || \\' in commit_step["run"]
    assert f"workflow_python=({trusted_python} -I)" in commit_step["run"]
    assert '"${workflow_python[@]}" \\\n' in commit_step["run"]
    assert "axiom-encode-signing-supervisor \\\n" in commit_step["run"]
    assert "--trusted-signing-roots" in commit_step["run"]
    assert "--trusted-python-runtime-root" in commit_step["run"]
    assert "--trusted-python-import-root" in commit_step["run"]
    assert "--trusted-python-package-root" in commit_step["run"]
    assert (
        "-- /opt/axiom-verification/axiom-encode stage-signed-backfill"
        in (commit_step["run"])
    )
    assert '--repo "$RULESPEC_CHECKOUT"' in commit_step["run"]
    assert '--corpus-path "$GITHUB_WORKSPACE/axiom-corpus"' in commit_step["run"]

    guard_step = next(
        step for step in steps if step.get("name") == "Verify generated provenance"
    )
    assert guard_step["id"] == "verify_generated_provenance"
    assert "guard-generated" in guard_step["run"]
    # The dispatched ref, except for a reviewed replacement: that run takes its
    # attested base (tests/test_reviewed_replacement_provenance_step.py).
    assert guard_step["run"].count('guard_base_ref="') == 2
    assert (
        'guard_base_ref="$RULESPEC_REF"\nif [ "${REVIEWED_REPLACEMENT:-'
        in (guard_step["run"])
    )
    assert '--base-ref "$guard_base_ref"' in guard_step["run"]
    assert "guard_ref_args" not in guard_step["run"]
    assert 'guard_status="$?"' in guard_step["run"]
    assert 'jq . "$RUNNER_TEMP/guard-generated.json" >&2' in guard_step["run"]

    secret_steps = [
        step
        for step in steps
        if "AXIOM_ENCODE_APPLY_SIGNING_KEY" in (step.get("env") or {})
    ]
    metadata_migration_step = next(
        step for step in steps if step.get("name") == "Migrate retired source metadata"
    )
    assert secret_steps == [metadata_migration_step] + [
        step for step in steps if step.get("id", "").startswith("apply_signing_")
    ]
    assert len(secret_steps) == 20

    publish_step = next(
        step
        for step in steps
        if step.get("name") == "Push lane branch and open draft pull request"
    )
    assert publish_step["id"] == "publish_lane_pull_request"
    assert publish_step["if"] == (
        "${{ !cancelled() && "
        "steps.verify_reviewed_lane_pull_request_base.outcome != 'skipped' && "
        "inputs.open_pr && "
        "steps.retired_source_metadata_request.outputs.enabled != 'true' }}"
    )
    assert publish_step["env"]["GH_TOKEN"] == switched_token(
        "${{ secrets.AXIOM_REPO_TOKEN }}", "app_token_publish_lane"
    )
    assert publish_step["env"]["PR_BASE_BRANCH"] == ("${{ inputs.pr_base_branch }}")
    assert "AXIOM_ENCODE_APPLY_SIGNING_KEY" not in publish_step["env"]
    publish_command = publish_step["run"]
    prepare_branch = next(
        step
        for step in steps
        if step.get("name") == "Prepare reviewed lane pull request branch"
    )
    verify_base = next(
        step
        for step in steps
        if step.get("name") == "Verify reviewed lane pull request base"
    )
    assert f"workflow_python=({trusted_python} -I)" in prepare_branch["run"]
    assert "GH_TOKEN" not in prepare_branch["env"]
    assert "python" not in publish_command
    assert 'repo="TheAxiomFoundation/rulespec-${COUNTRY}"' in publish_command
    assert '"$COUNTRY" "$GITHUB_RUN_ID" "$GITHUB_RUN_ATTEMPT"' in prepare_branch["run"]
    assert "core.hooksPath=/dev/null" in publish_command
    verify_command = verify_base["run"]
    prepare_command = prepare_branch["run"]
    assert "fetch --no-tags origin \\\n" in verify_command
    assert "refs/remotes/origin/${PR_BASE_BRANCH}" in verify_command
    assert (
        "merge-base --is-ancestor \\\n"
        '  "$RULESPEC_REF" "refs/remotes/origin/${PR_BASE_BRANCH}"'
    ) in verify_command
    assert steps.index(verify_base) < steps.index(prepare_branch)
    assert steps.index(prepare_branch) < steps.index(publish_step)
    assert (
        "axiom-encode/scripts/prepare_signed_backfill.py \\\n"
        "  advance-publication-base \\\n"
        '  "$RULESPEC_CHECKOUT" "$RULESPEC_REF" "$PR_BASE_BRANCH" \\\n'
        '  > "$publication_base"'
    ) in prepare_command
    assert (
        'publication_base="$RUNNER_TEMP/targeted-reencode/publication-base.json"'
        in prepare_command
    )
    assert '" = "$published_base"' in prepare_command
    assert '" = "$published_head"' in prepare_command
    assert '"$RULESPEC_REF" "$published_base"' in prepare_command
    assert ".base_advance_paths | length" in prepare_command
    assert 'base_advance_paths" ' not in prepare_command
    for output in (
        "branch",
        "published_base",
        "published_head",
        "base_advance_count",
        "publication_base_sha256",
    ):
        assert f'echo "{output}=${output}"' in prepare_command
        assert publish_step["env"][
            output.upper() if output != "branch" else ("PREPARED_BRANCH")
        ] == (f"${{{{ steps.reviewed_lane_pull_request_branch.outputs.{output} }}}}")
    assert '" = "$PUBLISHED_HEAD"' in publish_command
    assert "Base commit: \\`${RULESPEC_REF}\\`" in publish_command
    assert "Published base commit: \\`${PUBLISHED_BASE}\\`" in publish_command
    assert (
        "Base advance paths: ${BASE_ADVANCE_COUNT} (publication-base.json sha256 "
        "\\`${PUBLICATION_BASE_SHA256}\\`)"
    ) in publish_command
    identity_step = next(
        step
        for step in steps
        if step.get("name") == "Verify immutable checkout identities"
    )
    for env_name, input_name in (
        ("REPLACE_LEGACY_RULESPEC_PATH", "replace_legacy_rulespec_path"),
        (
            "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH",
            "legacy_exact_dependent_rulespec_path",
        ),
        (
            "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH",
            "second_legacy_exact_dependent_rulespec_path",
        ),
        (
            "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON",
            "legacy_retained_successor_rulespec_paths_json",
        ),
    ):
        assert identity_step["env"][env_name] == f"${{{{ inputs.{input_name} }}}}"
        assert f"${env_name}" in identity_step["run"] or (
            f"${{{env_name}" in identity_step["run"]
        )
    assert "base_args+=(--require-exact-tip)" in identity_step["run"]
    assert '${base_args[@]+"${base_args[@]}"}' in identity_step["run"]
    assert '"HEAD:refs/heads/${branch}"' in publish_command
    assert publish_command.count('"HEAD:refs/heads/${branch}"') == 1
    assert "gh api --method POST" in publish_command
    assert '-f base="$PR_BASE_BRANCH"' in publish_command
    assert "-F draft=true" in publish_command
    assert "Queue item:" in publish_command
    assert "Queue generation SHA-256:" in publish_command
    assert "Queue manifest SHA-256:" in publish_command
    assert '--arg sha "$PUBLISHED_BASE"' in publish_command
    assert '--arg head "$PUBLISHED_HEAD"' in publish_command
    assert (
        "'.base.ref == $branch and .base.sha == $sha and .head.sha == $head'"
        in publish_command
    )
    assert "pulls/${pr_number}" in publish_command
    assert "-f state=closed" in publish_command
    assert '":refs/heads/${branch}"' in publish_command
    assert "created pull request does not target the reviewed base SHA" in (
        publish_command
    )
    assert "SHA256SUMS" not in publish_command
    assert not any(
        " push " in f" {step.get('run', '')} "
        for step in steps[: steps.index(publish_step)]
    )

    checksum_step = next(
        step
        for step in steps
        if step.get("name") == "Finalize signed re-encode artifact checksums"
    )
    assert checksum_step["id"] == "finalize_signed_reencode_artifact"
    assert "if" not in checksum_step
    checksum_command = checksum_step["run"]
    assert 'artifact="$RUNNER_TEMP/targeted-reencode"' in checksum_command
    assert 'cd "$artifact"' in checksum_command
    assert "find . -type f ! -path ./SHA256SUMS -print0" in checksum_command
    assert "xargs -0 -r sha256sum > SHA256SUMS" in checksum_command
    assert "sha256sum --check SHA256SUMS" in checksum_command
    assert 'sha256sum "$RUNNER_TEMP/targeted-reencode"/*' not in checksum_command
    assert upload_step["id"] == "upload_signed_reencode_artifact"
    assert upload_step["with"]["name"] == (
        "targeted-reencode-${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert steps.index(checksum_step) + 1 == steps.index(upload_step)
    assert steps.index(failure_upload_step) == len(steps) - 1


def test_targeted_reencode_checksums_include_nested_admission_files(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Finalize signed re-encode artifact checksums"
    )
    artifact = tmp_path / "targeted-reencode"
    admission = artifact / "source-admission" / "target"
    admission.mkdir(parents=True)
    (artifact / "lane-pull-request.json").write_text('{"number":1770}\n')
    (admission / "source.json").write_text('{"admitted":true}\n')

    completed = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", command],
        env=Names({**os.environ, "RUNNER_TEMP": str(tmp_path)}),
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    checksums = (artifact / "SHA256SUMS").read_text()
    assert "./lane-pull-request.json" in checksums
    assert "./source-admission/target/source.json" in checksums
    assert "./SHA256SUMS" not in checksums

    (artifact / "unexpected-link").symlink_to(admission / "source.json")
    rejected = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", command],
        env=Names({**os.environ, "RUNNER_TEMP": str(tmp_path)}),
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "artifact contains a symlink" in rejected.stderr


def test_targeted_reencode_defaults_legacy_manifest_refresh_mode_to_false() -> None:
    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("jq is required for workflow value-flow coverage")
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    match = re.search(
        r'manifest_only_refresh="\$\(jq -r \\\n\s+\'([^\']+)\'',
        command,
    )
    assert match is not None
    legacy_payload = compatibility_backfill.split_atomic_source_input("[]")

    completed = subprocess.run(
        [jq, "-r", match.group(1)],
        input=json.dumps(legacy_payload),
        capture_output=True,
        text=True,
        check=True,
    )

    assert completed.stdout == "false\n"


def test_targeted_reencode_has_fail_closed_reviewed_candidate_promotion() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )

    assert "reviewed_candidate_promotion" in command
    assert "promote-reviewed-candidate" in command
    assert '--reviewed-rulespec-ref "$RULESPEC_REF"' in command
    assert '--rulespec-path "$REPLACE_RULESPEC_PATH"' in command
    # Admission records come from the attested runtime prefix, never from a
    # caller-controlled argument.
    assert "--reviewed-rulespec-refs-root" not in command
    assert "cannot mix with other transaction modes" in command
    assert command.index("promote-reviewed-candidate") < command.index(
        'elif [ "$canonical_refresh_enabled" = "true" ]'
    )


def test_targeted_reencode_extracts_false_complete_source_scope() -> None:
    jq = shutil.which("jq")
    if jq is None:
        pytest.skip("jq is required to execute the workflow extraction")
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    assignment_start = command.index("target_require_complete_source_unit=")
    assignment_end = command.index(
        "\n", command.index('<<< "$atomic_source_payload")', assignment_start)
    )
    assignment = command[assignment_start:assignment_end]
    payload = json.dumps(
        {
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [],
            "require_complete_source_unit": False,
            "source_bundle": ["us/guidance/usda/fns/example"],
        }
    )
    completed = subprocess.run(
        [
            "bash",
            "-c",
            "\n".join(
                (
                    "set -euo pipefail",
                    f"atomic_source_payload={shlex.quote(payload)}",
                    assignment,
                    "printf '%s\\n' \"$target_require_complete_source_unit\"",
                )
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "false\n"


@pytest.mark.parametrize(
    ("atomic_source_json", "expected_tests_only"),
    [
        ("[]", "false"),
        (
            json.dumps(
                {
                    "schema": "axiom-encode/atomic-source-transaction/v2",
                    "source_bundle": ["us/statute/7/2015/f"],
                    "canonical_refresh_bundle": [],
                    "primary_required_test_cases": [],
                }
            ),
            "false",
        ),
        (
            json.dumps(
                {
                    "schema": "axiom-encode/atomic-source-transaction/v2",
                    "source_bundle": [],
                    "canonical_refresh_bundle": [],
                    "primary_required_test_cases": [
                        {
                            "name": "required control",
                            "period": {
                                "period_kind": "tax_year",
                                "start": "2026-01-01",
                                "end": "2026-12-31",
                            },
                            "input": {"example_input": 1},
                            "required_output": {"example_output": 1},
                        }
                    ],
                }
            ),
            "true",
        ),
    ],
)
def test_repair_preflight_splits_atomic_source(
    tmp_path: Path,
    atomic_source_json: str,
    expected_tests_only: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )

    command += '\nprintf "%s\\n" "$REPAIR_RUN_LANE" "$repair_rulespec_path"\n'

    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": atomic_source_json,
                "CITATION": "us-ri/statute/44-30-2.6",
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "GITHUB_OUTPUT": str(tmp_path / "github-output"),
                "GITHUB_RUN_ID": "200",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPAIR_RULESPEC_PATH": "",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": "us-ri/statutes/44-30-2.6.yaml",
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "target\nus-ri/statutes/44-30-2.6.yaml\n"
    mode = "tests_only" if expected_tests_only == "true" else "full_artifact"
    outputs = dict(
        line.split("=", 1)
        for line in (tmp_path / "github-output")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert outputs["tests_only"] == expected_tests_only
    assert outputs["mode"] == mode
    assert json.loads(outputs["execution"]) == {
        "mode": mode,
        "requested_mode": "legacy_inference",
        "tests_only": expected_tests_only == "true",
    }


def test_signed_head_tests_only_preflight_binds_exact_reviewed_files(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )
    checkout = tmp_path / "rulespec-us"
    target = Path(
        "us/policies/usda/fns/snap-obbb-alien-eligibility-implementation-memo.yaml"
    )
    rulespec_file = checkout / target
    tests_file = rulespec_file.with_name(
        "snap-obbb-alien-eligibility-implementation-memo.test.yaml"
    )
    tests_file.parent.mkdir(parents=True)
    rulespec_file.write_text("format: rulespec/v1\n", encoding="utf-8")
    tests_file.write_text("cases: []\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "add",
            "--",
            str(target),
            str(tests_file.relative_to(checkout)),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "signed fixture",
        ],
        check=True,
    )
    case_contract = json.dumps(
        {
            "schema": "axiom-encode/atomic-source-transaction/v2",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [
                {
                    "name": "required control",
                    "period": {
                        "period_kind": "custom",
                        "name": "day",
                        "start": "2025-07-04",
                        "end": "2025-07-04",
                    },
                    "input": {"example_input": True},
                    "required_output": {"example_output": "holds"},
                }
            ],
        }
    )
    env = {
        **os.environ,
        "ATOMIC_SOURCE_JSON": case_contract,
        "CITATION": "us/guidance/usda/fns/snap-obbb-alien-eligibility-implementation-memo",
        "CORPUS_REF": "aad094d00e42b2766b12393e662473bda81411b0",
        "COUNTRY": "us",
        "DEPENDENT_CITATION": "",
        "EXISTING_SIGNED_IMPORTS_JSON": "[]",
        "GITHUB_OUTPUT": str(tmp_path / "github-output"),
        "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
        "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
        "OPEN_PR": "true",
        "PR_BASE_BRANCH": "axiom/signed-backfill-us-35160240952-1",
        "QUEUE_ID": "",
        "REPAIR_RUN_ID": "35160240952",
        "REPLACE_LEGACY_RULESPEC_PATH": "",
        "REPLACE_RULESPEC_PATH": target.as_posix(),
        "RULES_ENGINE_REF": "af6e4ea2920b0c0a97bf6a6f45b0c6643e93c0ca",
        "RULESPEC_CHECKOUT": str(checkout),
        "RULESPEC_REF": "79ffd74fe3d3c83665335ec64feb7458d9cc877a",
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
    }

    def run_preflight() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", command],
            check=False,
            capture_output=True,
            text=True,
            env=_with_source_bundle_file(env, tmp_path),
        )

    valid = run_preflight()
    assert valid.returncode == 0, valid.stderr
    output = (tmp_path / "github-output").read_text(encoding="utf-8")
    assert "tests_only=true\n" in output
    assert "lane=target\n" in output
    assert f"rulespec_path={target.as_posix()}\n" in output
    assert f"root={checkout.resolve()}\n" in output
    assert f"path={target.as_posix()}\n" in output
    assert "runner=signed-rulespec-head\n" in output
    assert "source_rulespec_ref=79ffd74fe3d3c83665335ec64feb7458d9cc877a\n" in output

    env["RULESPEC_REF"] = "0" * 40
    invalid_ref = run_preflight()
    assert invalid_ref.returncode != 0
    env["RULESPEC_REF"] = "79ffd74fe3d3c83665335ec64feb7458d9cc877a"

    tests_file.write_text("cases: [changed]\n", encoding="utf-8")
    dirty_checkout = run_preflight()
    assert dirty_checkout.returncode != 0


def test_repair_preflight_accepts_one_bound_dependent_lane(tmp_path: Path) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )

    command += '\nprintf "%s\\n" "$REPAIR_RUN_LANE" "$repair_rulespec_path"\n'

    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": "[]",
                "CITATION": "us/guidance/primary/source",
                "DEPENDENT_CITATION": "us/statute/42/1437c-1",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "GITHUB_OUTPUT": str(tmp_path / "github-output"),
                "GITHUB_RUN_ID": "200",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPAIR_RUN_LANE": "target",  # Ambient values must not select the lane.
                "REPAIR_RULESPEC_PATH": "us/statutes/42/unrelated.yaml",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": "us/guidance/primary/source.yaml",
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "dependent\nus/statutes/42/1437c-1.yaml\n"
    outputs = dict(
        line.split("=", 1)
        for line in (tmp_path / "github-output")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert outputs["tests_only"] == "false"
    assert outputs["mode"] == "full_artifact"
    assert json.loads(outputs["execution"]) == {
        "mode": "full_artifact",
        "requested_mode": "legacy_inference",
        "tests_only": False,
    }


def test_repair_preflight_accepts_bound_legacy_transport(tmp_path: Path) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )
    legacy_path = "us-az/policies/des/faa5/expanded-categorical-eligibility.yaml"
    atomic_source = json.dumps(
        {
            "schema": "axiom-encode/corpus-artifact-transport/v1",
            "transaction": {
                "schema": "axiom-encode/atomic-source-transaction/v3",
                "source_bundle": [],
                "canonical_refresh_bundle": [],
                "require_complete_source_unit": True,
                "primary_required_test_cases": [
                    {
                        "name": "March boundary",
                        "period": {
                            "period_kind": "month",
                            "start": "2026-03-01",
                            "end": "2026-03-31",
                        },
                        "input": {"us-az:test#input": 1000},
                        "required_output": {"us-az:test#output": 2.0},
                    }
                ],
            },
            "corpus_artifact_run_id": "123",
        }
    )
    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": atomic_source,
                "CITATION": "us-az/manual/des/faa5/na-categorical-eligibility/block-4",
                "DEPENDENT_CITATION": "us-az/manual/des/faa5/na-categorical-eligibility/block-5",
                "DEPENDENT_REVIEW_FINDING": "Re-encode against the signed source boundary.",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "GITHUB_OUTPUT": str(tmp_path / "github-output"),
                "GITHUB_RUN_ID": "200",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPLACE_LEGACY_RULESPEC_PATH": legacy_path,
                "REPLACE_RULESPEC_PATH": legacy_path,
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )
    assert completed.returncode == 0, completed.stderr
    outputs = dict(
        line.split("=", 1)
        for line in (tmp_path / "github-output").read_text().splitlines()
    )
    assert outputs["mode"] == "full_artifact"
    assert outputs["tests_only"] == "false"


@pytest.mark.parametrize("second_without_first", [False, True])
def test_repair_preflight_accepts_new_source_target(
    tmp_path: Path, second_without_first: bool
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )
    command += '\nprintf "%s\\n" "$REPAIR_RUN_LANE" "$repair_rulespec_path"\n'

    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": "[]",
                "CITATION": "us/guidance/example/new-source",
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "GITHUB_OUTPUT": str(tmp_path / "github-output"),
                "GITHUB_RUN_ID": "200",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPAIR_RULESPEC_PATH": "",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": "",
                "SECOND_DEPENDENT_CITATION": "us/statute/42/402/w"
                if second_without_first
                else "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    if second_without_first:
        assert completed.returncode != 0
        assert "repair replay is limited" in completed.stderr
        return
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == "target\n\n"
    outputs = dict(
        line.split("=", 1)
        for line in (tmp_path / "github-output")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert outputs["tests_only"] == "false"
    assert outputs["mode"] == "full_artifact"
    assert json.loads(outputs["execution"]) == {
        "mode": "full_artifact",
        "requested_mode": "legacy_inference",
        "tests_only": False,
    }


def test_repair_preflight_rejects_tests_only_new_source(tmp_path: Path) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Resolve trusted prior-run repair candidate"
    ).split('api_version="', 1)[0]
    command = command.replace("axiom-encode/.venv/bin/python", sys.executable)
    command = command.replace(
        "axiom-encode/scripts/prepare_signed_backfill.py",
        str(ROOT / "scripts/prepare_signed_backfill.py"),
    )
    required_case = {
        "name": "required control",
        "period": {
            "period_kind": "tax_year",
            "start": "2026-01-01",
            "end": "2026-12-31",
        },
        "input": {"example_input": 1},
        "required_output": {"example_output": 1},
    }

    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": json.dumps(
                    {
                        "schema": "axiom-encode/atomic-source-transaction/v2",
                        "source_bundle": [],
                        "canonical_refresh_bundle": [],
                        "primary_required_test_cases": [required_case],
                    }
                ),
                "CITATION": "us/guidance/example/new-source",
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "GITHUB_OUTPUT": str(tmp_path / "github-output"),
                "GITHUB_RUN_ID": "200",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": "",
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode != 0
    assert "repair replay is limited" in completed.stderr


def test_fresh_v2_required_test_cases_do_not_require_a_repair_run(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = (
        next(
            step["run"]
            for step in workflow["jobs"]["encode"]["steps"]
            if step.get("name") == "Validate atomic source inputs"
        )
        .replace(
            "axiom-encode/.venv/bin/python",
            sys.executable,
        )
        .replace(
            "axiom-encode/scripts/prepare_signed_backfill.py",
            str(ROOT / "scripts/prepare_signed_backfill.py"),
        )
    )
    checkout, primary_citation, primary_path, _additions = (
        _prepare_canonical_refresh_inputs(tmp_path)
    )
    required_cases_payload = json.dumps(
        {
            "schema": "axiom-encode/atomic-source-transaction/v2",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [
                {
                    "name": "required control",
                    "period": {
                        "period_kind": "tax_year",
                        "start": "2026-01-01",
                        "end": "2026-12-31",
                    },
                    "input": {"example_input": 1},
                    "required_output": {"example_output": 1},
                }
            ],
        }
    )
    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": required_cases_payload,
                "CITATION": primary_citation,
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": primary_path,
                "RULESPEC_CHECKOUT": str(checkout),
                "RULESPEC_REF": subprocess.check_output(
                    ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
                ).strip(),
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode == 0, completed.stderr


def test_repair_required_test_cases_do_not_enable_canonical_refresh(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = (
        next(
            step["run"]
            for step in workflow["jobs"]["encode"]["steps"]
            if step.get("name") == "Validate atomic source inputs"
        )
        .replace("axiom-encode/.venv/bin/python", sys.executable)
        .replace(
            "axiom-encode/scripts/prepare_signed_backfill.py",
            str(ROOT / "scripts/prepare_signed_backfill.py"),
        )
    )
    checkout, primary_citation, primary_path, _additions = (
        _prepare_canonical_refresh_inputs(tmp_path)
    )
    manifest = (
        checkout / ".axiom/encoding-manifests" / Path(primary_path).with_suffix(".json")
    )
    manifest.write_text('{"schema_version":"legacy"}\n', encoding="utf-8")
    required_cases_payload = json.dumps(
        {
            "schema": "axiom-encode/atomic-source-transaction/v2",
            "source_bundle": [],
            "canonical_refresh_bundle": [],
            "primary_required_test_cases": [
                {
                    "name": "required repair control",
                    "period": {
                        "period_kind": "tax_year",
                        "start": "2026-01-01",
                        "end": "2026-12-31",
                    },
                    "input": {"example_input": 1},
                    "required_output": {"example_output": 1},
                }
            ],
        }
    )
    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": required_cases_payload,
                "CITATION": primary_citation,
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "100",
                "REPAIR_MODE": "tests_only",
                "REPAIR_TESTS_ONLY": "true",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": primary_path,
                "RULESPEC_CHECKOUT": str(checkout),
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode == 0, completed.stderr


def test_repair_witness_routing_is_rechecked_in_protected_steps() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    validate = next(
        step for step in steps if step.get("name") == "Validate atomic source inputs"
    )
    verify = next(
        step for step in steps if step.get("name") == "Verify existing signed imports"
    )
    encode = next(
        step
        for step in steps
        if step.get("name") == "Encode, review, validate, and apply"
    )

    assert 'if [ -n "${REPAIR_RUN_ID:-}" ]; then' in validate["run"]
    assert verify["env"]["REPAIR_TESTS_ONLY"] == (
        "${{ steps.repair_candidate.outputs.tests_only }}"
    )
    assert 'if [ -n "${REPAIR_RUN_ID:-}" ] ||' in verify["run"]
    assert '[ "${REPAIR_TESTS_ONLY:-false}" = "true" ]; then' in verify["run"]
    assert (
        'if [ -n "${REPAIR_RUN_ID:-}" ] || [ "$REPAIR_TESTS_ONLY" = "true" ]; then'
        in encode["run"]
    )
    for step in (validate, verify, encode):
        assert '"$canonical_refresh_primary_required_test_cases_json"' in step["run"]


@pytest.mark.parametrize(
    ("provision_conclusion", "protected_runtime_state"),
    [
        ("skipped", "missing"),
        ("failure", "executable-remnant"),
        ("success", "trusted"),
    ],
)
def test_targeted_signed_reencode_packages_bounded_failure_diagnostics(
    tmp_path: Path,
    provision_conclusion: str,
    protected_runtime_state: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Package failed re-encode diagnostics"
    )
    protected_python = tmp_path / "protected-python"
    protected_runtime_marker = tmp_path / "protected-runtime-invoked"
    if protected_runtime_state == "executable-remnant":
        protected_python.write_text("#!/bin/sh\nexit 127\n")
        protected_python.chmod(0o755)
    elif protected_runtime_state == "trusted":
        protected_python.write_text(
            "#!/bin/sh\n"
            ': > "$PROTECTED_RUNTIME_MARKER"\n'
            f'exec {shlex.quote(sys.executable)} "$@"\n'
        )
        protected_python.chmod(0o755)
    command = step["run"].replace(
        "/opt/axiom-verification/python/bin/python",
        str(protected_python),
    )
    generated = tmp_path / "generated" / "target" / "model"
    generated.mkdir(parents=True)
    (generated / "statutes").mkdir()
    (generated / "statutes/54a:4-7.test.yaml").write_text("format: rulespec/v1\n")
    (generated / "target.repair.json").write_text('{"outcome": "blocked"}\n')
    (generated / "ignored.bin").write_bytes(b"not diagnostic output")
    (tmp_path / "guard-generated.json").write_text(
        json.dumps(
            {
                "repo": "/runner/rulespec-us",
                "passed": False,
                "issues": ["waiver transition requires protected base"],
            }
        )
        + "\n"
    )
    preflight_guard_payload = {
        "repo": "/runner/rulespec-us",
        "passed": True,
        "issues": [],
    }
    preflight_guard_raw = json.dumps(preflight_guard_payload) + "\n"
    (tmp_path / "target-preflight-guard-generated.json").write_text(preflight_guard_raw)
    checkpoint_stderr_raw = "checkpoint supervisor rejected the invocation\n"
    (tmp_path / "checkpoint-guard-generated.stderr.log").write_text(
        checkpoint_stderr_raw
    )
    # A failed resolver can leave the shell redirection target empty. Failure
    # packaging must preserve that resolver failure without parsing partial evidence.
    (tmp_path / "repair-candidate.json").write_text("")
    env = {
        **os.environ,
        # The protected workflow runs on Linux; macOS tar otherwise adds
        # AppleDouble entries that are unrelated to these diagnostic bounds.
        "COPYFILE_DISABLE": "1",
        "CITATION": "us/statute/42/1437c-1",
        "CORPUS_REF": "corpus-ref",
        "COUNTRY": "us",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_RUN_ID": "1234",
        "GITHUB_SHA": "encoder-ref",
        "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
        "ENCODE_APPLY_CONCLUSION": "failure",
        "ENCODE_APPLY_OUTCOME": "failure",
        "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": '["us/statutes/old.yaml"]',
        "RULES_ENGINE_REF": "rules-engine-ref",
        "RULESPEC_REF": "rulespec-ref",
        "RUNNER_TEMP": str(tmp_path),
        "VERIFY_GENERATED_PROVENANCE_CONCLUSION": "skipped",
        "VERIFY_GENERATED_PROVENANCE_OUTCOME": "skipped",
        "QUEUE_ID": "us-snap-all-states-2026-07",
        "QUEUE_ITEM_GENERATION_SHA256": "generation-sha",
        "QUEUE_ITEM_ID": "us/statute/42/1437c-1",
        "QUEUE_MANIFEST_SHA256": "manifest-sha",
        "PROVISION_SIGNING_SUPERVISOR_CONCLUSION": provision_conclusion,
        "PROTECTED_RUNTIME_MARKER": str(protected_runtime_marker),
    }

    subprocess.run(["bash", "-c", command], env=Names(env), check=True)
    assert protected_runtime_marker.exists() is (protected_runtime_state == "trusted")

    archive = tmp_path / "targeted-reencode-failure.tar"
    with tarfile.open(archive, mode="r") as bundle:
        file_member_names = {
            member.name.removeprefix("./")
            for member in bundle.getmembers()
            if member.isfile()
        }
        assert file_member_names == {
            "generated/target/model/statutes/54a:4-7.test.yaml",
            "generated/target/model/target.repair.json",
            "guards/guard-generated.json",
            "guards/checkpoint-guard-generated.stderr.log",
            "guards/target-preflight-guard-generated.json",
            "metadata.json",
        }
        assert "generated/target/model/ignored.bin" not in file_member_names
        target = bundle.extractfile(
            "./generated/target/model/statutes/54a:4-7.test.yaml"
        )
        repair = bundle.extractfile("./generated/target/model/target.repair.json")
        guard = bundle.extractfile("./guards/guard-generated.json")
        checkpoint_stderr = bundle.extractfile(
            "./guards/checkpoint-guard-generated.stderr.log"
        )
        preflight_guard = bundle.extractfile(
            "./guards/target-preflight-guard-generated.json"
        )
        metadata_file = bundle.extractfile("./metadata.json")
        assert target is not None
        assert repair is not None
        assert guard is not None
        assert checkpoint_stderr is not None
        assert preflight_guard is not None
        assert metadata_file is not None
        assert target.read() == b"format: rulespec/v1\n"
        assert json.loads(repair.read()) == {"outcome": "blocked"}
        assert json.loads(guard.read()) == {
            "repo": "/runner/rulespec-us",
            "passed": False,
            "issues": ["waiver transition requires protected base"],
        }
        assert checkpoint_stderr.read() == checkpoint_stderr_raw.encode()
        assert json.loads(preflight_guard.read()) == preflight_guard_payload
        metadata = json.loads(metadata_file.read())
    assert metadata["schema"] == "axiom-encode/failed-reencode-diagnostics/v1"
    assert metadata["workflow_run_id"] == "1234"
    # The run head for the repair binding, and the encoder that ran.
    assert metadata["encoder_commit"] == "encoder-ref"
    assert metadata["executed_encoder_commit"] == "executed-encoder-ref"
    assert metadata["failed_steps"] == ["encode_apply"]
    assert metadata["generated_lanes"] == ["target"]
    guards_by_path = {item["path"]: item for item in metadata["guards"]}
    assert set(guards_by_path) == {
        "guards/guard-generated.json",
        "guards/checkpoint-guard-generated.stderr.log",
        "guards/target-preflight-guard-generated.json",
    }
    preflight_inventory = guards_by_path["guards/target-preflight-guard-generated.json"]
    assert preflight_inventory["size"] == len(preflight_guard_raw.encode())
    assert (
        preflight_inventory["sha256"]
        == hashlib.sha256(preflight_guard_raw.encode()).hexdigest()
    )
    assert metadata["legacy_retained_successor_rulespec_paths_input"] == (
        '["us/statutes/old.yaml"]'
    )
    assert metadata["queue_id"] == "us-snap-all-states-2026-07"
    assert metadata["queue_item_generation_sha256"] == "generation-sha"
    assert metadata["queue_item_id"] == "us/statute/42/1437c-1"
    assert metadata["queue_manifest_sha256"] == "manifest-sha"
    assert metadata["step_outcomes"] == {
        "encode_apply": {"conclusion": "failure", "outcome": "failure"},
        "verify_generated_provenance": {
            "conclusion": "skipped",
            "outcome": "skipped",
        },
    }
    assert [item["path"] for item in metadata["files"]] == [
        "target/model/statutes/54a:4-7.test.yaml",
        "target/model/target.repair.json",
    ]
    target_inventory = metadata["files"][0]
    assert target_inventory["size"] == len(b"format: rulespec/v1\n")
    assert (
        target_inventory["sha256"]
        == hashlib.sha256(b"format: rulespec/v1\n").hexdigest()
    )


@pytest.mark.parametrize("repair_lane", ["target", "source-only"])
def test_failed_reencode_metadata_uses_consumed_identity_after_evidence_mutation(
    tmp_path: Path, repair_lane: str
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Package failed re-encode diagnostics"
    )
    command = step["run"].replace(
        "/opt/axiom-verification/python/bin/python",
        sys.executable,
    )
    (tmp_path / "generated").mkdir()
    (tmp_path / "repair-candidate.json").write_text(
        json.dumps(
            {
                "path": "statutes/42/mutated.yaml",
                "root": "/mutated",
                "rulespec_sha256": "b" * 64,
                "runner": "mutated-runner",
                "tests_sha256": "c" * 64,
            }
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": "us/statute/42/1437c-1",
                "CORPUS_REF": "corpus-ref",
                "COUNTRY": "us",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "5678",
                "GITHUB_SHA": "encoder-ref",
                "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
                "REPAIR_CANDIDATE_CONCLUSION": "success",
                "REPAIR_CANDIDATE_OUTCOME": "success",
                "REPAIR_CANDIDATE_PATH": (
                    "" if repair_lane == "source-only" else "statutes/42/1437c-1.yaml"
                ),
                "REPAIR_CANDIDATE_LANE": repair_lane,
                "REPAIR_CANDIDATE_RUNNER": (
                    "" if repair_lane == "source-only" else "openai-gpt-5.6-sol"
                ),
                "REPAIR_CANDIDATE_SOURCE_RULESPEC_REF": "f" * 40,
                "REPAIR_CANDIDATE_RULESPEC_SHA256": (
                    "" if repair_lane == "source-only" else "d" * 64
                ),
                "REPAIR_CANDIDATE_TESTS_SHA256": (
                    "" if repair_lane == "source-only" else "e" * 64
                ),
                "REPAIR_RUN_ID": "1234",
                "RULES_ENGINE_REF": "rules-engine-ref",
                "RULESPEC_REF": "rulespec-ref",
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
    )

    assert completed.returncode == 0, completed.stderr
    archive = tmp_path / "targeted-reencode-failure.tar"
    with tarfile.open(archive, mode="r") as bundle:
        metadata_file = bundle.extractfile("./metadata.json")
        assert metadata_file is not None
        metadata = json.loads(metadata_file.read())
    expected = {
        "lane": repair_lane,
        "run_id": "1234",
        "source_rulespec_ref": "f" * 40,
    }
    if repair_lane == "target":
        expected.update(
            {
                "path": "statutes/42/1437c-1.yaml",
                "rulespec_sha256": "d" * 64,
                "runner": "openai-gpt-5.6-sol",
                "tests_sha256": "e" * 64,
            }
        )
    assert metadata["repair_candidate"] == expected


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        ("symlink", "Could not safely open"),
        ("oversize", "safety limit"),
        ("malformed", "not valid JSON"),
        ("wrong_shape", "invalid shape"),
    ],
)
@pytest.mark.parametrize(
    "guard_name",
    ["guard-generated.json", "target-preflight-guard-generated.json"],
)
def test_targeted_signed_reencode_rejects_unsafe_guard_diagnostics(
    tmp_path: Path,
    mutation: str,
    expected_error: str,
    guard_name: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Package failed re-encode diagnostics"
    )
    command = step["run"].replace(
        "/opt/axiom-verification/python/bin/python",
        sys.executable,
    )
    (tmp_path / "generated").mkdir()
    guard = tmp_path / guard_name
    if mutation == "symlink":
        outside = tmp_path / "outside.json"
        outside.write_text('{"repo":"outside","passed":false,"issues":[]}\n')
        guard.symlink_to(outside)
    elif mutation == "oversize":
        guard.write_bytes(b"x" * (1024 * 1024 + 1))
    elif mutation == "malformed":
        guard.write_text("{\n")
    else:
        guard.write_text(
            json.dumps(
                {
                    "repo": "/runner/rulespec-us",
                    "passed": False,
                    "issues": [],
                    "unexpected": True,
                }
            )
            + "\n"
        )

    completed = subprocess.run(
        ["bash", "-c", command],
        env=Names(
            {
                **os.environ,
                "CITATION": "us/statute/42/1437c-1",
                "CORPUS_REF": "corpus-ref",
                "COUNTRY": "us",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "1234",
                "GITHUB_SHA": "encoder-ref",
                "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
                "RULES_ENGINE_REF": "rules-engine-ref",
                "RULESPEC_REF": "rulespec-ref",
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert expected_error in completed.stderr
    assert not (tmp_path / "targeted-reencode-failure.tar").exists()


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        ("symlink", "Could not safely open"),
        ("oversize", "safety limit"),
    ],
)
def test_targeted_signed_reencode_rejects_unsafe_raw_guard_diagnostics(
    tmp_path: Path,
    mutation: str,
    expected_error: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Package failed re-encode diagnostics"
    )
    command = step["run"].replace(
        "/opt/axiom-verification/python/bin/python",
        sys.executable,
    )
    (tmp_path / "generated").mkdir()
    guard_log = tmp_path / "checkpoint-guard-generated.stderr.log"
    if mutation == "symlink":
        outside = tmp_path / "outside.log"
        outside.write_text("outside diagnostic\n")
        guard_log.symlink_to(outside)
    else:
        guard_log.write_bytes(b"x" * (1024 * 1024 + 1))

    completed = subprocess.run(
        ["bash", "-c", command],
        env=Names(
            {
                **os.environ,
                "CITATION": "us/statute/42/1437c-1",
                "CORPUS_REF": "corpus-ref",
                "COUNTRY": "us",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "1234",
                "GITHUB_SHA": "encoder-ref",
                "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
                "RULES_ENGINE_REF": "rules-engine-ref",
                "RULESPEC_REF": "rulespec-ref",
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert expected_error in completed.stderr
    assert not (tmp_path / "targeted-reencode-failure.tar").exists()


def test_targeted_signed_reencode_preserves_checkpoint_guard_failure(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    checkpoint = _signed_reencode_checkpoint_body(command)
    guard_stub = tmp_path / "guard-stub"
    guard_stub.write_text(
        "#!/bin/sh\n"
        'if [ -n "${AXIOM_ENCODE_APPLY_SIGNING_KEY:-}" ]; then\n'
        "  echo 'signing key reached direct supervisor invocation' >&2\n"
        "  exit 91\n"
        "fi\n"
        "printf '%s\\n' "
        '\'{"repo":"/runner/rulespec-us","passed":false,'
        '"issues":["checkpoint manifest mismatch"]}\'\n'
        "echo 'bounded checkpoint failure detail' >&2\n"
        "exit 7\n"
    )
    guard_stub.chmod(0o700)
    script = (
        "set -euo pipefail\n"
        "checkpoint_signed_changes() {"
        + checkpoint.replace(
            "/opt/axiom-verification/axiom-encode-signing-supervisor",
            '"$GUARD_STUB"',
        )
        + "\n}\ncheckpoint_signed_changes test\n"
    )

    completed = subprocess.run(
        ["bash", "-c", script],
        env=Names(
            {
                **os.environ,
                "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
                "GITHUB_WORKSPACE": str(tmp_path),
                "GUARD_STUB": str(guard_stub),
                "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 7
    assert "checkpoint manifest mismatch" in completed.stderr
    assert "bounded checkpoint failure detail" in completed.stderr
    assert (
        tmp_path / "checkpoint-guard-generated.stderr.log"
    ).read_text() == "bounded checkpoint failure detail\n"
    assert json.loads((tmp_path / "checkpoint-guard-generated.json").read_text()) == {
        "repo": "/runner/rulespec-us",
        "passed": False,
        "issues": ["checkpoint manifest mismatch"],
    }


@pytest.mark.parametrize(
    "guard_stdout",
    [
        pytest.param("", id="empty"),
        pytest.param(
            '{"repo":"/runner/rulespec-us","passed":false,"issues":[]}\n{}\n',
            id="multiple-json-roots",
        ),
    ],
)
def test_targeted_signed_reencode_packages_noncontract_checkpoint_failure(
    tmp_path: Path,
    guard_stdout: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    apply_command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Encode, review, validate, and apply"
    )
    checkpoint = _signed_reencode_checkpoint_body(apply_command)
    guard_stub = tmp_path / "guard-stub"
    guard_stub.write_text(
        "#!/bin/sh\n"
        'if [ -n "${AXIOM_ENCODE_APPLY_SIGNING_KEY:-}" ]; then\n'
        "  echo 'signing key reached direct supervisor invocation' >&2\n"
        "  exit 91\n"
        "fi\n"
        "printf '%s' \"${GUARD_STDOUT:-}\"\n"
        "echo 'private keys are forbidden in the signing supervisor' >&2\n"
        "exit 7\n"
    )
    guard_stub.chmod(0o700)
    checkpoint_script = (
        "set -euo pipefail\n"
        "checkpoint_signed_changes() {"
        + checkpoint.replace(
            "/opt/axiom-verification/axiom-encode-signing-supervisor",
            '"$GUARD_STUB"',
        )
        + "\n}\ncheckpoint_signed_changes test\n"
    )
    checkpoint_result = subprocess.run(
        ["bash", "-c", checkpoint_script],
        env=Names(
            {
                **os.environ,
                "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
                "GITHUB_WORKSPACE": str(tmp_path),
                "GUARD_STDOUT": guard_stdout,
                "GUARD_STUB": str(guard_stub),
                "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
        capture_output=True,
        text=True,
    )

    assert checkpoint_result.returncode == 7
    assert "private keys are forbidden" in checkpoint_result.stderr
    assert not (tmp_path / "checkpoint-guard-generated.json").exists()
    assert (
        tmp_path / "checkpoint-guard-generated.stdout.log"
    ).read_text() == guard_stdout
    assert (
        tmp_path / "checkpoint-guard-generated.stderr.log"
    ).read_text() == "private keys are forbidden in the signing supervisor\n"

    (tmp_path / "generated").mkdir()
    package_command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Package failed re-encode diagnostics"
    ).replace(
        "/opt/axiom-verification/python/bin/python",
        sys.executable,
    )
    package_result = subprocess.run(
        ["bash", "-c", package_command],
        env=Names(
            {
                **os.environ,
                "COPYFILE_DISABLE": "1",
                "CITATION": "us-la/statute/47:294",
                "CORPUS_REF": "corpus-ref",
                "COUNTRY": "us",
                "ENCODE_APPLY_CONCLUSION": "failure",
                "ENCODE_APPLY_OUTCOME": "failure",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "31017990537",
                "GITHUB_SHA": "encoder-ref",
                "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
                "PROVISION_SIGNING_SUPERVISOR_CONCLUSION": "success",
                "RULES_ENGINE_REF": "rules-engine-ref",
                "RULESPEC_REF": "rulespec-ref",
                "RUNNER_TEMP": str(tmp_path),
            }
        ),
        capture_output=True,
        text=True,
    )

    assert package_result.returncode == 0, package_result.stderr
    with tarfile.open(tmp_path / "targeted-reencode-failure.tar", mode="r") as bundle:
        file_member_names = {
            member.name.removeprefix("./")
            for member in bundle.getmembers()
            if member.isfile()
        }
        assert file_member_names == {
            "guards/checkpoint-guard-generated.stderr.log",
            "guards/checkpoint-guard-generated.stdout.log",
            "metadata.json",
        }
        metadata_file = bundle.extractfile("./metadata.json")
        assert metadata_file is not None
        metadata = json.loads(metadata_file.read())
    assert [item["path"] for item in metadata["guards"]] == [
        "guards/checkpoint-guard-generated.stderr.log",
        "guards/checkpoint-guard-generated.stdout.log",
    ]


def test_targeted_signed_reencode_rejects_symlinked_failure_diagnostics(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    step = next(
        item
        for item in workflow["jobs"]["encode"]["steps"]
        if item.get("name") == "Package failed re-encode diagnostics"
    )
    command = step["run"].replace(
        "/opt/axiom-verification/python/bin/python",
        sys.executable,
    )
    generated = tmp_path / "generated"
    generated.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("secret\n")
    (generated / "candidate.yaml").symlink_to(outside)
    env = {
        **os.environ,
        "CITATION": "us/statute/42/1437c-1",
        "CORPUS_REF": "corpus-ref",
        "COUNTRY": "us",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_RUN_ID": "1234",
        "GITHUB_SHA": "encoder-ref",
        "AXIOM_ENCODER_COMMIT": "executed-encoder-ref",
        "ENCODE_APPLY_CONCLUSION": "failure",
        "ENCODE_APPLY_OUTCOME": "failure",
        "RULES_ENGINE_REF": "rules-engine-ref",
        "RULESPEC_REF": "rulespec-ref",
        "RUNNER_TEMP": str(tmp_path),
    }

    completed = subprocess.run(
        ["bash", "-c", command],
        env=Names(env),
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "non-regular file" in completed.stderr
    assert not (
        tmp_path / "targeted-reencode-failure/generated/candidate.yaml"
    ).exists()
    assert not (tmp_path / "targeted-reencode-failure.tar").exists()


def test_signed_snap_queue_dispatcher_is_bounded_and_idempotent() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/dispatch-signed-snap-queue.yml").read_text()
    )
    trigger = workflow.get("on", workflow.get(True))
    assert set(trigger) == {"workflow_dispatch"}
    inputs = trigger["workflow_dispatch"]["inputs"]
    assert inputs["dispatch"]["type"] == "boolean"
    assert inputs["dispatch"]["default"] is False
    assert inputs["limit"]["options"] == ["1", "2", "3", "4"]
    assert workflow["permissions"] == {
        "actions": "write",
        "contents": "read",
        "issues": "write",
    }
    assert workflow["concurrency"] == {
        "group": "dispatch-signed-snap-queue",
        "cancel-in-progress": False,
    }

    job = workflow["jobs"]["dispatch"]
    assert job["name"] == "Dispatch protected SNAP queue"
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "github.run_attempt == 1" in job["if"]
    assert "environment" not in job
    steps = job["steps"]
    checkout = steps[0]
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["fetch-depth"] == 0

    selection = next(
        step
        for step in steps
        if step.get("name") == "Select and validate bounded queue tranche"
    )
    selection_command = selection["run"]
    assert 'test "$(git rev-parse HEAD)" = "$GITHUB_SHA"' in selection_command
    assert "prepare_signed_queue.py validate" in selection_command
    assert "activation_merge_run_id" in inputs
    assert "verify-merge-authorization" in selection_command
    assert '--merge-jobs "$RUNNER_TEMP/activation-merge-jobs.json"' in (
        selection_command
    )
    assert "snap-queue-merge-authorization-$ACTIVATION_MERGE_RUN_ID" in (
        selection_command
    )
    assert "git log --first-parent" in selection_command
    assert "commits/$rulespec_ref/check-runs?per_page=100" in selection_command
    assert "prepare_signed_queue.py select" in selection_command
    assert '--item-ids "$ITEM_IDS" --limit "$LIMIT"' in selection_command
    assert "prepare_signed_queue.py candidates" in selection_command
    assert 'if [ -n "$ITEM_IDS" ]' not in selection_command
    assert "prepare_signed_queue.py sha256" in selection_command

    dispatch = next(
        step
        for step in steps
        if step.get("name") == "Plan or dispatch idempotent protected runs"
    )
    assert "if" not in dispatch
    assert dispatch["env"]["DO_DISPATCH"] == "${{ inputs.dispatch }}"
    assert dispatch["env"]["GH_TOKEN"] == "${{ github.token }}"
    command = dispatch["run"]
    assert "rulespec-us/pulls?state=all" in command
    assert "prepare_signed_queue.py reconcile" in command
    assert "retry_failed" not in inputs
    assert "--retry-failed" not in command
    assert "snap-queue-reconciled.json" in command
    assert "the current tranche must be finalized" in command
    assert "any(.items[]; .dispatchable == false)" in command
    assert "targeted-signed-reencode.yml/dispatches" not in command
    assert "actions/workflows/$workflow/dispatches" in command
    assert 'ref: "main"' in command
    assert 'open_pr: "true"' in command
    assert "queue_item_generation_sha256" in command
    assert "queue_manifest_sha256" in command
    assert "queue_dispatcher_run_id: $dispatcher_run_id" in command
    assert command.index(
        'queue_id="$(jq -r \'.queue_id\' "$candidates")"'
    ) < command.index('> "$selection"')
    assert 'if [ "$selected_count" -ge "$LIMIT" ]' in command
    assert "signed-encoding-queue-plan/v1" in command
    assert 'if [ "$DO_DISPATCH" = "true" ]' in command
    assert "X-GitHub-Api-Version: 2026-03-10" in command
    assert "workflow_run_id" in command
    assert "workflow_run_attempt: 1" in command
    assert "dispatched-run-records.jsonl" in command
    assert "sleep 5" not in command
    assert 'gh issue comment "$issue"' in command

    upload = next(
        step
        for step in steps
        if step.get("name") == "Upload queue reconciliation record"
    )
    assert upload["with"]["retention-days"] == 90
    assert upload["with"]["if-no-files-found"] == "warn"
    assert "snap-queue-seed.json" in upload["with"]["path"]
    assert "snap-queue-reconciled.json" in upload["with"]["path"]
    assert "snap-queue-plan.json" in upload["with"]["path"]
    assert "dispatched-run-records.jsonl" in upload["with"]["path"]


def test_signed_snap_queue_finalizer_uses_live_fail_closed_evidence() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/finalize-signed-snap-queue.yml").read_text()
    )
    trigger = workflow.get("on", workflow.get(True))
    assert set(trigger) == {"workflow_dispatch"}
    assert workflow["permissions"] == {
        "actions": "read",
        "contents": "write",
        "pull-requests": "write",
    }
    assert workflow["concurrency"] == {
        "group": "finalize-signed-snap-queue",
        "cancel-in-progress": False,
    }
    job = workflow["jobs"]["finalize"]
    assert job["name"] == "Finalize protected SNAP queue tranche"
    assert "github.run_attempt == 1" in job["if"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    steps = job["steps"]
    checkouts = [
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    ]
    assert len(checkouts) == 2
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)
    assert all(step["with"]["fetch-depth"] == 0 for step in checkouts)

    evidence = next(
        step for step in steps if step.get("name") == "Fetch live finalization evidence"
    )
    command = evidence["run"]
    assert 'test "$(jq -r \'.state\' "$queue")" = "paused"' in command
    assert "git/ref/heads/$pr_base_branch" in command
    assert "commits/$NEW_RULESPEC_REF/check-runs?per_page=100" in command
    assert '.status == "completed"' in command
    assert 'IN("success", "neutral", "skipped")' in command
    assert "rulespec-us/pulls?state=all" in command
    assert "targeted-signed-reencode.yml/runs" in command
    assert "finalize-repin" in command
    assert "finalization-target-plan" in command
    assert '"targeted-reencode-${run_id}-${run_attempt}"' in command
    assert "jobs?filter=all&per_page=100" in command
    assert "--slurpfile jobs" in command
    assert "sha256sum -c SHA256SUMS" in command
    assert '--target-evidence "$RUNNER_TEMP/target-evidence.json"' in command
    assert '"$queue" rulespec-us' in command
    assert '--check-runs "$RUNNER_TEMP/rulespec-check-runs.json"' in command
    assert '--finalizer-head-sha "$GITHUB_SHA"' in command
    assert "--finalizer-run-url" in command
    assert command.count("\"$branch_ref\" --jq '.object.sha'") == 2

    activation = next(
        step
        for step in steps
        if step.get("name") == "Create exact queue activation commit"
    )
    activation_command = activation["run"]
    assert "uv version --bump patch" in activation_command
    assert "uv lock --offline" in activation_command
    assert 'test "$(git rev-parse refs/remotes/origin/main)" = "$GITHUB_SHA"' in (
        activation_command
    )
    assert "activation-commit.json" in activation_command
    assert "activation-changed-files.json" in activation_command
    assert "HEAD^{tree}" in activation_command
    upload = next(
        step for step in steps if step.get("name") == "Upload finalization evidence"
    )
    assert "activation-commit.json" in upload["with"]["path"]
    assert steps.index(activation) < steps.index(upload)

    publish = next(
        step
        for step in steps
        if step.get("name") == "Open reviewed queue activation pull request"
    )
    publish_command = publish["run"]
    assert "gh api --method POST" in publish_command
    assert "-F draft=true" in publish_command
    assert "required independent review-fix cycle" in publish_command
    assert steps.index(upload) < steps.index(publish)


def test_snap_queue_activation_checks_and_merge_revalidate_live_state() -> None:
    validate = yaml.safe_load(
        (ROOT / ".github/workflows/validate-snap-queue-activation.yml").read_text()
    )
    trigger = validate.get("on", validate.get(True))
    assert set(trigger) == {"pull_request"}
    assert validate["permissions"] == {"actions": "read", "contents": "read"}
    validate_command = validate["jobs"]["validate"]["steps"][1]["run"]
    assert "verify-activation" in validate_command
    assert "verify-paused-transition" in validate_command
    assert '--previous-queue "$previous_queue"' in validate_command
    assert '--expected-base-sha "$BASE_SHA"' in validate_command
    assert "--require-success false" in validate_command
    assert "verify-activation-commit" in validate_command
    assert '--finalizer-jobs "$RUNNER_TEMP/finalizer-jobs.json"' in validate_command
    assert "snap-queue-finalization-$run_id" in validate_command
    assert "git/ref/heads/$pr_base_branch" in validate_command
    assert 'echo "initial=$authenticate_queue" >> "$GITHUB_OUTPUT"' in validate_command
    assert ".dispatch != $previous[0].dispatch" in validate_command
    assert ".release != $previous[0].release" in validate_command

    steps = validate["jobs"]["validate"]["steps"]
    initial_checkouts = [
        step
        for step in steps
        if step.get("name", "").startswith("Checkout exact queue")
    ]
    assert len(initial_checkouts) == 3
    assert all(
        step["if"] == "${{ steps.transition.outputs.initial == 'true' }}"
        for step in initial_checkouts
    )
    assert {step["with"]["repository"] for step in initial_checkouts} == {
        "TheAxiomFoundation/axiom-corpus",
        "TheAxiomFoundation/rulespec-us",
        "TheAxiomFoundation/axiom-rules-engine",
    }
    provenance = next(
        step
        for step in steps
        if step.get("name") == "Regenerate and authenticate initial queue"
    )
    provenance_command = provenance["run"]
    assert (
        "AXIOM_CORPUS_RELEASE_PUBLIC_KEY"
        in provenance["env"]["CORPUS_RELEASE_PUBLIC_KEY"]
    )
    assert "release_objects?select=release_object" in provenance_command
    assert "build_command=build-snap-all-states" in provenance_command
    assert "build_command=build-snap" in provenance_command
    assert '"$build_command" initial-axiom-corpus initial-rulespec-us' in (
        provenance_command
    )
    assert "unsupported initial SNAP queue" in provenance_command
    assert "--state paused" in provenance_command
    assert "cmp --silent" in provenance_command
    assert "rulespec-us/git/ref/heads/$PR_BASE_BRANCH" in provenance_command
    assert provenance["env"]["PR_BASE_BRANCH"] == (
        "${{ steps.transition.outputs.pr_base_branch }}"
    )
    assert "initial-axiom-rules-engine merge-base --is-ancestor" in (provenance_command)
    assert "rules-engine-check-runs.json" in provenance_command

    merge = yaml.safe_load(
        (ROOT / ".github/workflows/merge-snap-queue-activation.yml").read_text()
    )
    trigger = merge.get("on", merge.get(True))
    assert set(trigger) == {"workflow_dispatch"}
    assert merge["permissions"] == {
        "actions": "read",
        "contents": "write",
        "pull-requests": "write",
    }
    assert "github.ref == 'refs/heads/main'" in merge["jobs"]["merge"]["if"]
    assert "github.run_attempt == 1" in merge["jobs"]["merge"]["if"]
    assert merge["jobs"]["merge"]["name"] == "Merge reviewed SNAP queue activation"
    steps = merge["jobs"]["merge"]["steps"]
    checkout = next(
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["ref"] == "${{ steps.pull.outputs.base_sha }}"
    assert checkout["with"]["persist-credentials"] is False
    command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Revalidate evidence and merge against live RuleSpec tip"
    )
    assert "--require-success true" in command
    assert "verify-activation-commit" in command
    assert 'test "$(git rev-parse HEAD)" = "$BASE_SHA"' in command
    assert 'git fetch --no-tags origin "$HEAD_SHA"' in command
    assert "--current-changed-files" in command
    assert '--finalizer-jobs "$RUNNER_TEMP/finalizer-jobs.json"' in command
    assert "merge_workflow_run_attempt: 1" in command
    assert "commits/$HEAD_SHA/check-runs?per_page=100" in command
    assert "commits/$rulespec_ref/check-runs?per_page=100" in command
    assert '--previous-queue "$RUNNER_TEMP/previous-snap-queue.json"' in command
    assert '--expected-base-sha "$BASE_SHA"' in command
    assert "git/ref/heads/$pr_base_branch" in command
    assert '--match-head-commit "$HEAD_SHA"' in command
    assert "git log --first-parent" in command
    upload = next(
        step
        for step in steps
        if step.get("name") == "Upload trusted queue merge authorization"
    )
    assert (
        "snap-queue-merge-authorization-${{ github.run_id }}" == upload["with"]["name"]
    )
    assert upload["with"]["retention-days"] == 90


def _prepare_empty_signed_import_inputs(runner_temp: Path) -> None:
    (runner_temp / "canonical-refresh-bundle.json").write_text("[]\n")
    (runner_temp / "existing-signed-imports.json").write_text("[]\n")
    (runner_temp / "existing-signed-import-paths.txt").write_text("")


def _signed_reencode_checkpoint_body(command: str) -> str:
    return command.split("checkpoint_signed_changes() {", 1)[1].split(
        "\n}\n\n# Capture only named non-secret inputs",
        1,
    )[0]


def _stub_signed_reencode_checkpoints(command: str) -> str:
    body = _signed_reencode_checkpoint_body(command)
    return command.replace(
        "checkpoint_signed_changes() {" + body + "\n}",
        "checkpoint_signed_changes() {\n"
        + '  printf \'%s\\n\' "$1" >> "$CHECKPOINTS_PATH"\n'
        + '  : > "$RUNNER_TEMP/checkpoint-guard-generated.json"\n'
        + "}",
        1,
    )


def _stub_signed_reencode_reconciliation(command: str, replacement: str) -> str:
    original = (
        '      "$workflow_python" "$backfill_helper" \\\n'
        "        reconcile-retired-manifest-inventory \\\n"
        '        "$RULESPEC_CHECKOUT" "${operation[1]}"'
    )
    assert original in command
    return command.replace(original, replacement, 1)


@hides_environment
def _run_prepared_signed_reencode(
    command: str,
    *,
    env: dict[str, str],
    check: bool = True,
    capture_output: bool = False,
    text: bool = True,
    cwd: Path = ROOT,
    signing_slots: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the workflow's init, signer, and advance steps in separate processes."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    initialization = next(
        step for step in steps if step.get("id") == "prepare_encode_apply"
    )
    environment = {
        name: value if "${{" not in value else ""
        for name, value in initialization["env"].items()
    }
    environment.update(env)
    for name in PRIVATE_ENV_NAMES:
        environment.pop(name, None)
    assert not any(name in environment for name in PRIVATE_ENV_NAMES)
    runner_temp = Path(environment["RUNNER_TEMP"])
    # After the "${{" blanking above, so the step's blank file name is replaced.
    # A fixture that sets no source bundle gets the empty input, as before.
    if "ATOMIC_SOURCE_JSON_FILE" in initialization["env"]:
        environment.setdefault("ATOMIC_SOURCE_JSON", "")
    environment = dict(_with_source_bundle_file(environment, runner_temp))
    shutil.rmtree(runner_temp / "signed-encode", ignore_errors=True)
    output = runner_temp / "prepared-step-output"
    environment["GITHUB_OUTPUT"] = str(output)
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    @hides_environment
    def run_step(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        output.write_text("")
        completed = subprocess.run(
            ["bash", "-c", script],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
        )
        stdout_parts.append(completed.stdout)
        stderr_parts.append(completed.stderr)
        return completed

    completed = run_step(command, environment)
    signer_steps = [
        step for step in steps if step.get("id", "").startswith("apply_signing_")
    ]
    if signing_slots is not None:
        signer_steps = signer_steps[:signing_slots]
    advance = next(step for step in steps if step.get("id") == "prepare_apply_02")
    for signer in signer_steps:
        if completed.returncode or "ready=true" not in output.read_text().splitlines():
            break
        signer_script = signer["run"].replace(
            "/opt/axiom-verification/axiom-encode-apply-signer run",
            '"$SIGNER_STUB"',
        )
        completed = run_step(
            signer_script,
            {**environment, "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key"},
        )
        if completed.returncode:
            break
        if signer is signer_steps[-1]:
            break
        completed = run_step(advance["run"], environment)
    if completed.returncode == 0:
        finish = next(step for step in steps if step.get("id") == "encode_apply")
        completed = run_step(finish["run"], {**environment, "PRIOR_STATUS": "success"})
    result = subprocess.CompletedProcess(
        args=["bash", "-c", command],
        returncode=completed.returncode,
        stdout="".join(stdout_parts),
        stderr="".join(stderr_parts),
    )
    if check:
        result.check_returncode()
    return result


def _prepare_canonical_refresh_inputs(
    tmp_path: Path,
) -> tuple[Path, str, str, list[dict[str, str]]]:
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    targets = [
        ("us-la/statute/47:294", "us-la/statutes/47/294.yaml"),
        ("us-la/statute/47:295", "us-la/statutes/47/295.yaml"),
        ("us-la/statute/47:297.4", "us-la/statutes/47/297/4.yaml"),
        ("us-la/statute/47:297.8", "us-la/statutes/47/297/8.yaml"),
    ]
    for citation, relative in targets:
        rule = repo / relative
        rule.parent.mkdir(parents=True, exist_ok=True)
        rule.write_text("format: rulespec/v1\nrules: []\n", encoding="utf-8")
        manifest = (
            repo / ".axiom/encoding-manifests" / Path(relative).with_suffix(".json")
        )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": "axiom-encode/applied-rulespec/v5",
                    "tool": "axiom-encode encode --apply",
                    "citation": citation,
                    "applied_files": [
                        {
                            "path": relative,
                            "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                        }
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "add canonical refresh fixtures",
        ],
        check=True,
    )
    primary_citation, primary_path = targets[0]
    additions = [
        {"citation": citation, "replace_rulespec_path": relative}
        for citation, relative in targets[1:]
    ]
    return repo, primary_citation, primary_path, additions


def test_targeted_signed_reencode_runs_canonical_refresh_bundle_in_order(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    command = _stub_signed_reencode_checkpoints(command)
    command = _stub_signed_reencode_reconciliation(
        command,
        '      printf \'%s\\n\' "${operation[1]}" >> "$RECONCILIATIONS_PATH"',
    )

    repo, primary_citation, primary_path, additions = _prepare_canonical_refresh_inputs(
        tmp_path
    )
    additions[0]["review_finding"] = "Preserve the R.S. 47:32 ownership boundary."
    additions[0]["deferred_output_contracts"] = [
        {
            "output": "us-la:statutes/47/295/a#individual_louisiana_income_tax_amount",
            "reason": "Exact source-bound missing dependency.",
        }
    ]
    mixed_output = "us-la:statutes/47/297/4#mixed_contract_output"
    additions[1]["deferred_output_contracts"] = [
        {"output": mixed_output, "reason": "Exact mixed v2 contract reason."}
    ]
    additions[1]["required_test_cases"] = [
        {
            "name": "mixed v2 addition lane",
            "period": {
                "period_kind": "tax_year",
                "start": "2025-01-01",
                "end": "2025-12-31",
            },
            "input": {},
            "required_output": {mixed_output: 0},
        }
    ]
    additions[2]["review_finding"] = "Preserve the five-year carryforward limit."
    single = (
        "us-la:statutes/47/294#input."
        "federal_return_filing_status_is_single_or_married_separate"
    )
    joint = (
        "us-la:statutes/47/294#input."
        "federal_return_filing_status_is_joint_surviving_spouse_or_head_of_household"
    )
    primary_required_test_cases = [
        {
            "name": name,
            "period": {
                "period_kind": "tax_year",
                "start": "2025-01-01",
                "end": "2025-12-31",
            },
            "input": {single: single_value, joint: joint_value},
            "required_output": {
                "us-la:statutes/47/294#standard_deduction": expected,
            },
        }
        for name, single_value, joint_value, expected in (
            (
                "2025 single individual or married separate standard deduction",
                True,
                False,
                12500,
            ),
            (
                "2025 joint surviving spouse or head of household standard deduction",
                False,
                True,
                25000,
            ),
            ("2025 no listed filing status group fails closed", False, False, 0),
            ("2025 conflicting filing status groups fail closed", True, True, 0),
        )
    ]
    normalized = parse_canonical_refresh_bundle(
        repo,
        json.dumps(additions),
        primary_citation=primary_citation,
        primary_rulespec_path=primary_path,
        primary_required_test_cases_json=json.dumps(primary_required_test_cases),
    )
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    (runner_temp / "canonical-refresh-bundle.json").write_text(
        json.dumps(normalized, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (runner_temp / "existing-signed-imports.json").write_text("[]\n")
    (runner_temp / "existing-signed-import-paths.txt").write_text("")

    calls_path = tmp_path / "calls.jsonl"
    checkpoints_path = tmp_path / "checkpoints.txt"
    reconciliations_path = tmp_path / "reconciliations.txt"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

calls_path = Path(os.environ["CALLS_PATH"])
with calls_path.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
mutation_path = os.environ.get("MUTATE_AFTER_FIRST_PATH")
if mutation_path and len(calls_path.read_text(encoding="utf-8").splitlines()) == 1:
    Path(mutation_path).write_text("[]\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )
    signer_stub.chmod(0o700)

    environment = {
        **os.environ,
        "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
        "AXIOM_TEST_PYTHON": sys.executable,
        "CALLS_PATH": str(calls_path),
        "ATOMIC_SOURCE_JSON": json.dumps(
            {
                "schema": "axiom-encode/atomic-source-transaction/v2",
                "source_bundle": [],
                "canonical_refresh_bundle": additions,
                "primary_required_test_cases": primary_required_test_cases,
            }
        ),
        "CHECKPOINTS_PATH": str(checkpoints_path),
        "CITATION": primary_citation,
        "DEPENDENT_CITATION": "",
        "DEPENDENT_REVIEW_FINDING": "",
        "EXISTING_SIGNED_IMPORTS_JSON": "[]",
        "GITHUB_WORKSPACE": str(tmp_path),
        "REPLACE_RULESPEC_PATH": primary_path,
        "RECONCILIATIONS_PATH": str(reconciliations_path),
        "REVIEW_FINDING": "Refresh the independent Louisiana modules.",
        "RULESPEC_CHECKOUT": str(repo),
        "RULESPEC_REF": "a" * 40,
        "RUNNER_TEMP": str(runner_temp),
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_DEPENDENT_REVIEW_FINDING": "",
        "SIGNER_STUB": str(signer_stub),
    }
    _run_prepared_signed_reencode(
        command,
        cwd=ROOT,
        check=True,
        env=environment,
    )

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 4
    encode_args = [call[call.index("--") + 1 :] for call in calls]
    expected_citations = [item["citation"] for item in normalized]
    expected_paths = [item["rulespec_path"] for item in normalized]
    assert [args[-1] for args in encode_args] == expected_citations
    assert [
        args[args.index("--replace-rulespec-path") + 1] for args in encode_args
    ] == expected_paths
    assert [Path(args[args.index("--output") + 1]).name for args in encode_args] == [
        "target",
        "canonical-refresh-01",
        "canonical-refresh-02",
        "canonical-refresh-03",
    ]
    assert ["--review-findings" in args for args in encode_args] == [
        True,
        True,
        False,
        True,
    ]
    supplied_findings = [
        (
            Path(args[args.index("--review-findings") + 1]).read_text(encoding="utf-8")
            if "--review-findings" in args
            else None
        )
        for args in encode_args
    ]
    assert supplied_findings == [
        "Refresh the independent Louisiana modules.\n",
        "Preserve the R.S. 47:32 ownership boundary.\n",
        None,
        "Preserve the five-year carryforward limit.\n",
    ]
    assert [
        (
            json.loads(args[args.index("--review-contract-json") + 1])
            if "--review-contract-json" in args
            else None
        )
        for args in encode_args
    ] == [
        {
            "schema": "axiom-encode/review-contract/v2",
            "citation": primary_citation,
            "rulespec_path": primary_path,
            "required_deferred_outputs": [],
            "required_test_cases": primary_required_test_cases,
        },
        {
            "schema": "axiom-encode/review-contract/v1",
            "citation": additions[0]["citation"],
            "rulespec_path": additions[0]["replace_rulespec_path"],
            "required_deferred_outputs": additions[0]["deferred_output_contracts"],
        },
        {
            "schema": "axiom-encode/review-contract/v2",
            "citation": additions[1]["citation"],
            "rulespec_path": additions[1]["replace_rulespec_path"],
            "required_deferred_outputs": additions[1]["deferred_output_contracts"],
            "required_test_cases": additions[1]["required_test_cases"],
        },
        None,
    ]
    forbidden = {
        "--apply-target-only",
        "--required-import-rulespec-path",
        "--replace-legacy-rulespec-path",
        "--legacy-dependent-rulespec-path",
        "--legacy-exact-dependent-rulespec-path",
        "--legacy-retained-successor-rulespec-path",
    }
    assert all(not forbidden.intersection(args) for args in encode_args)
    assert checkpoints_path.read_text(encoding="utf-8").splitlines() == [
        f"Refresh signed canonical module for {citation}"
        for citation in expected_citations
    ]
    assert reconciliations_path.read_text(encoding="utf-8").splitlines() == (
        expected_paths
    )

    calls_path.unlink()
    checkpoints_path.unlink()
    reconciliations_path.unlink()
    future_companion = repo / str(normalized[1]["companion_path"])
    blocked = _run_prepared_signed_reencode(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        env={
            **environment,
            "MUTATE_AFTER_FIRST_PATH": str(future_companion),
        },
    )
    assert blocked.returncode != 0
    assert "companion changed before its signed refresh lane" in blocked.stderr
    assert len(calls_path.read_text(encoding="utf-8").splitlines()) == 1
    assert checkpoints_path.read_text(encoding="utf-8").splitlines() == [
        f"Refresh signed canonical module for {expected_citations[0]}"
    ]


@pytest.mark.parametrize(
    ("dependent_count", "cascade_mode", "repair_lane"),
    [
        (0, "", ""),
        (0, "", "target-new-source"),
        (1, "", ""),
        (1, "proof-import-subset", ""),
        (1, "", "dependent"),
        (1, "", "target-existing"),
        (1, "proof-import-subset", "target-existing"),
        (2, "", ""),
        (2, "", "target-existing"),
        (2, "all-direct", "target-existing"),
        (2, "all-direct-proof-chain", "target-existing"),
        (2, "proof-import-subset-chain", "target-existing"),
        (2, "proof-import-chain", "target-existing"),
    ],
)
def test_targeted_signed_reencode_orders_target_and_dependents(
    tmp_path: Path,
    dependent_count: int,
    cascade_mode: str,
    repair_lane: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    command = command.replace(
        "/opt/axiom-verification/axiom-encode-apply-signer run",
        '"$SIGNER_STUB"',
    )

    calls_path = tmp_path / "calls.jsonl"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import hashlib
import json
import os
import sys
from pathlib import Path

with Path(os.environ["CALLS_PATH"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
"""
    )
    if repair_lane == "target-existing":
        # The native encoder is stubbed above; materialize its minimal apply output
        # so the real manifest-maintenance commands still run against a Git repo.
        signer_stub.write_text(
            signer_stub.read_text()
            + """
if sys.argv[-1] == os.environ["CITATION"]:
    repo = Path(os.environ["RULESPEC_CHECKOUT"])
    relative = os.environ["REPLACE_RULESPEC_PATH"]
    target = repo / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("rules: []\\n")
    manifest = repo / ".axiom/encoding-manifests" / Path(relative).with_suffix(".json")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({
        "schema_version": "axiom-encode/applied-rulespec/v5",
        "tool": "axiom-encode encode --apply",
        "backend": "openai",
        "signature": {"algorithm": "ed25519-domain-v1", "key_id": "fixture", "value": "fixture"},
        "applied_files": [{"path": relative, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}],
    }))
"""
        )
        repo = tmp_path / "rulespec-us"
        subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.test",
                "commit",
                "--allow-empty",
                "-m",
                "Base",
            ],
            check=True,
            capture_output=True,
        )
    signer_stub.chmod(0o700)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)

    environment = {
        **os.environ,
        "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
        "AXIOM_TEST_PYTHON": sys.executable,
        "CALLS_PATH": str(calls_path),
        "CITATION": "us/regulation/42/435/555",
        "DEPENDENT_CITATION": "",
        "DEPENDENT_REVIEW_FINDING": "",
        "DEPENDENT_CASCADE_MODE": cascade_mode,
        "GITHUB_WORKSPACE": str(tmp_path),
        "REVIEW_FINDING": "Preserve the target source.",
        "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
        "RULESPEC_REF": "a" * 40,
        "RUNNER_TEMP": str(runner_temp),
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_DEPENDENT_REVIEW_FINDING": "",
        "SIGNER_STUB": str(signer_stub),
        "ATOMIC_SOURCE_JSON": '{"canonical_refresh_bundle":[]}',
    }
    if dependent_count >= 1:
        environment.update(
            {
                "DEPENDENT_CITATION": "us/regulation/42/435/559",
                "DEPENDENT_REVIEW_FINDING": "Preserve the dependent source.",
                "DEPENDENT_RULESPEC_PATHS_JSON": json.dumps(
                    ["us/regulations/42-cfr/435/559.yaml"]
                ),
            }
        )
    if repair_lane == "dependent":
        environment.update(
            {
                "REPAIR_CANDIDATE_PATH": "regulations/42-cfr/435/559.yaml",
                "REPAIR_CANDIDATE_ROOT": str(tmp_path / "repair-candidate"),
                "REPAIR_CANDIDATE_RULESPEC_SHA256": "b" * 64,
                "REPAIR_CANDIDATE_TESTS_SHA256": "c" * 64,
                "REPAIR_RUN_LANE": "dependent",
                "REPAIR_RULESPEC_PATH": "us/regulations/42-cfr/435/559.yaml",
            }
        )
    elif repair_lane == "target-new-source":
        environment.update(
            {
                "CITATION": "us/guidance/example/new-source",
                "REPAIR_CANDIDATE_PATH": "policies/example/new-source.yaml",
                "REPAIR_CANDIDATE_ROOT": str(tmp_path / "repair-candidate"),
                "REPAIR_CANDIDATE_RULESPEC_SHA256": "b" * 64,
                "REPAIR_CANDIDATE_TESTS_SHA256": "c" * 64,
                "REPAIR_RUN_LANE": "target",
                "REPAIR_RULESPEC_PATH": "",
                "REPAIR_TESTS_ONLY": "false",
            }
        )
    elif repair_lane == "target-existing":
        environment.update(
            {
                "REPAIR_CANDIDATE_PATH": "regulations/42-cfr/435/555.yaml",
                "REPAIR_CANDIDATE_ROOT": str(tmp_path / "repair-candidate"),
                "REPAIR_CANDIDATE_RULESPEC_SHA256": "b" * 64,
                "REPAIR_CANDIDATE_TESTS_SHA256": "c" * 64,
                "REPAIR_RUN_LANE": "target",
                "REPAIR_RULESPEC_PATH": "us/regulations/42-cfr/435/555.yaml",
                "REPLACE_RULESPEC_PATH": "us/regulations/42-cfr/435/555.yaml",
                "REPAIR_TESTS_ONLY": "false",
            }
        )
    if dependent_count == 2:
        environment.update(
            {
                "SECOND_DEPENDENT_CITATION": "us/regulation/42/435/561",
                "SECOND_DEPENDENT_REVIEW_FINDING": (
                    "Preserve the second dependent source."
                ),
                "DEPENDENT_RULESPEC_PATHS_JSON": json.dumps(
                    [
                        "us/regulations/42-cfr/435/559.yaml",
                        "us/regulations/42-cfr/435/561/c.yaml"
                        if cascade_mode
                        in {
                            "all-direct",
                            "all-direct-proof-chain",
                            "proof-import-subset-chain",
                            "proof-import-chain",
                        }
                        else "us/regulations/42-cfr/435/561.yaml",
                    ]
                ),
            }
        )

    _run_prepared_signed_reencode(command, check=True, env=environment)

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == dependent_count + 1
    encode_args = [call[call.index("--") + 1 :] for call in calls]
    assert all(
        args.count("--require-complete-source-unit") == 1 for args in encode_args
    )
    expected_primary_citation = (
        "us/guidance/example/new-source"
        if repair_lane == "target-new-source"
        else "us/regulation/42/435/555"
    )
    assert encode_args[0][-1] == expected_primary_citation
    assert ("--repair-candidate-root" in encode_args[0]) is (
        repair_lane in {"target-new-source", "target-existing"}
    )
    if repair_lane == "target-existing":
        assert encode_args[0][encode_args[0].index("--repair-candidate-path") + 1] == (
            "regulations/42-cfr/435/555.yaml"
        )
        assert encode_args[0][encode_args[0].index("--replace-rulespec-path") + 1] == (
            "us/regulations/42-cfr/435/555.yaml"
        )
    if repair_lane == "target-new-source":
        assert "--replace-rulespec-path" not in encode_args[0]
        expected_repair_values = {
            "--repair-candidate-root": str(tmp_path / "repair-candidate"),
            "--repair-candidate-path": "policies/example/new-source.yaml",
            "--repair-candidate-rulespec-sha256": "b" * 64,
            "--repair-candidate-tests-sha256": "c" * 64,
        }
        for option, expected_value in expected_repair_values.items():
            assert encode_args[0][encode_args[0].index(option) + 1] == expected_value
        assert "--repair-candidate-tests-only" not in encode_args[0]
    assert ("--apply-target-only" in encode_args[0]) is (
        dependent_count > 0
        and cascade_mode
        not in {
            "proof-import-subset",
            "proof-import-subset-chain",
            "proof-import-chain",
        }
    )
    scheduled_option = "--scheduled-dependent-rulespec-path"
    assert (scheduled_option in encode_args[0]) is (
        cascade_mode
        in {
            "proof-import-subset",
            "proof-import-subset-chain",
            "proof-import-chain",
        }
    )
    if cascade_mode in {
        "proof-import-subset",
        "proof-import-subset-chain",
        "proof-import-chain",
    }:
        assert encode_args[0][encode_args[0].index(scheduled_option) + 1] == (
            "us/regulations/42-cfr/435/559.yaml"
        )
        if cascade_mode in {
            "all-direct",
            "all-direct-proof-chain",
            "proof-import-subset-chain",
            "proof-import-chain",
        }:
            assert encode_args[0].count(scheduled_option) == 2
            second = encode_args[0].index(
                scheduled_option, encode_args[0].index(scheduled_option) + 1
            )
            assert encode_args[0][second + 1] == (
                "us/regulations/42-cfr/435/561/c.yaml"
            )
    assert (
        Path(encode_args[0][encode_args[0].index("--review-findings") + 1])
        .read_text(encoding="utf-8")
        .strip()
        == "Preserve the target source."
    )
    if dependent_count >= 1:
        assert encode_args[1][-1] == "us/regulation/42/435/559"
        assert ("--repair-candidate-root" in encode_args[1]) is (
            repair_lane == "dependent"
        )
        if repair_lane == "dependent":
            replacement_index = encode_args[1].index("--replace-rulespec-path")
            assert encode_args[1][replacement_index + 1] == (
                "us/regulations/42-cfr/435/559.yaml"
            )
            assert encode_args[1].count("--repair-candidate-root") == 1
            assert encode_args[1].count("--repair-candidate-path") == 1
            assert encode_args[1].count("--repair-candidate-rulespec-sha256") == 1
            assert encode_args[1].count("--repair-candidate-tests-sha256") == 1
        assert "--apply-target-only" not in encode_args[1]
        assert (scheduled_option in encode_args[1]) is (
            cascade_mode
            in {
                "proof-import-chain",
                "all-direct-proof-chain",
                "proof-import-subset-chain",
            }
        )
        if cascade_mode in {
            "proof-import-chain",
            "all-direct-proof-chain",
            "proof-import-subset-chain",
        }:
            assert encode_args[1].count(scheduled_option) == 1
            assert encode_args[1][encode_args[1].index(scheduled_option) + 1] == (
                "us/regulations/42-cfr/435/561/c.yaml"
            )
        assert (
            Path(encode_args[1][encode_args[1].index("--review-findings") + 1])
            .read_text(encoding="utf-8")
            .strip()
            == "Preserve the dependent source."
        )
    if dependent_count == 2:
        assert encode_args[2][-1] == "us/regulation/42/435/561"
        assert "--apply-target-only" not in encode_args[2]
        assert "--repair-candidate-root" not in encode_args[2]
        if cascade_mode in {
            "all-direct",
            "all-direct-proof-chain",
            "proof-import-subset-chain",
            "proof-import-chain",
        }:
            assert (
                encode_args[2][encode_args[2].index("--replace-rulespec-path") + 1]
                == "us/regulations/42-cfr/435/561/c.yaml"
            )
        else:
            assert "--replace-rulespec-path" not in encode_args[2]
        assert (
            Path(encode_args[2][encode_args[2].index("--review-findings") + 1])
            .read_text(encoding="utf-8")
            .strip()
            == "Preserve the second dependent source."
        )


@pytest.mark.parametrize("replay_source_candidates", [False, True])
def test_targeted_signed_reencode_composes_nonempty_source_bundle(
    tmp_path: Path, replay_source_candidates: bool
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    command = _stub_signed_reencode_checkpoints(command)
    command = _stub_signed_reencode_reconciliation(
        command,
        '      printf \'%s\\n\' "${operation[1]}" >> "$RECONCILIATIONS_PATH"',
    )

    calls_path = tmp_path / "calls.jsonl"
    checkpoints_path = tmp_path / "checkpoints.txt"
    reconciliations_path = tmp_path / "reconciliations.txt"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
if "target-preflight" in args[args.index("--output") + 1]:
    if "--apply-target-only" in args:
        raise SystemExit("replacement preflight must validate the complete checkout")
    if "--replace-legacy-rulespec-path" in args:
        raise SystemExit("source bundle preflight cannot perform legacy migration")

with Path(os.environ["CALLS_PATH"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
""",
        encoding="utf-8",
    )
    signer_stub.chmod(0o700)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    primary = "us-ri/statute/44-30-2.6"
    replacement_path = "us-ri/statutes/44-30-2.6.yaml"
    checkout = tmp_path / "rulespec-us"
    canonical = checkout / replacement_path
    canonical.parent.mkdir(parents=True)
    canonical.write_text("format: rulespec/v1\nrules: []\n")
    canonical.with_name(f"{canonical.stem}.test.yaml").write_text("[]\n")
    sources = [
        "us-ri/statute/44-30-1",
        "us-ri/guidance/revenue/2026/rate-schedule",
    ]
    if replay_source_candidates:
        source_candidates = [
            {
                "citation": citation,
                "lane": f"source-{index:02d}",
                "path": path.removeprefix("us-ri/"),
                "root": str(tmp_path / f"source-candidate-{index:02d}"),
                "runner": "openai-gpt-5.6-sol",
                "rulespec_sha256": f"{index}" * 64,
                "tests_sha256": f"{index + 2}" * 64,
            }
            for index, (citation, path) in enumerate(
                zip(
                    sources,
                    [
                        "us-ri/statutes/44-30-1.yaml",
                        "us-ri/policies/revenue/2026/rate-schedule.yaml",
                    ],
                    strict=True,
                ),
                start=1,
            )
        ]
        command = command.replace(
            'source_repair_candidates_json="[]"',
            "source_repair_candidates_json=\"$(printf '%s' "
            + shlex.quote(json.dumps(source_candidates))
            + ')"',
        )

    _run_prepared_signed_reencode(
        command,
        check=True,
        env={
            **os.environ,
            "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
            "AXIOM_TEST_PYTHON": sys.executable,
            "CALLS_PATH": str(calls_path),
            "CHECKPOINTS_PATH": str(checkpoints_path),
            "CITATION": primary,
            "DEPENDENT_CITATION": "",
            "DEPENDENT_REVIEW_FINDING": "",
            "GITHUB_WORKSPACE": str(tmp_path),
            "REPLACE_LEGACY_RULESPEC_PATH": "",
            "REPLACE_RULESPEC_PATH": replacement_path,
            "REPAIR_CANDIDATE_PATH": "statutes/44-30-2.6.yaml",
            "REPAIR_CANDIDATE_ROOT": str(tmp_path / "repair-candidate"),
            "REPAIR_CANDIDATE_RULESPEC_SHA256": "b" * 64,
            "REPAIR_CANDIDATE_TESTS_SHA256": "c" * 64,
            "REPAIR_TESTS_ONLY": "false",
            "RECONCILIATIONS_PATH": str(reconciliations_path),
            "REVIEW_FINDING": "Preserve the composed target semantics.",
            "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
            "RULESPEC_REF": "a" * 40,
            "RUNNER_TEMP": str(runner_temp),
            "SECOND_DEPENDENT_CITATION": "",
            "SECOND_DEPENDENT_REVIEW_FINDING": "",
            "SIGNER_STUB": str(signer_stub),
            "ATOMIC_SOURCE_JSON": json.dumps(sources),
        },
    )

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    expected_call_count = 3 if replay_source_candidates else 4
    assert len(calls) == expected_call_count
    encode_args = [call[call.index("--") + 1 :] for call in calls]
    source_offset = 0
    if not replay_source_candidates:
        preflight_args = encode_args[0]
        assert preflight_args[-1] == primary
        assert "--apply-target-only" not in preflight_args
        review_index = preflight_args.index("--review-findings")
        assert Path(preflight_args[review_index + 1]).read_text(encoding="utf-8") == (
            "Preserve the composed target semantics.\n"
        )
        replacement_index = preflight_args.index("--replace-rulespec-path")
        assert preflight_args[replacement_index + 1] == replacement_path
        assert "--replace-legacy-rulespec-path" not in preflight_args
        assert "--required-import-rulespec-path" not in preflight_args
        assert "--repair-candidate-root" in preflight_args
        source_offset = 1

    for index, source in enumerate(sources, start=1):
        source_args = encode_args[index - 1 + source_offset]
        assert source_args[-1] == source
        assert "--apply-target-only" in source_args
        assert "--required-import-rulespec-path" not in source_args
        assert ("--repair-candidate-root" in source_args) is (replay_source_candidates)
        if replay_source_candidates:
            candidate_index = source_args.index("--repair-candidate-root")
            assert source_args[candidate_index + 1] == str(
                tmp_path / f"source-candidate-{index:02d}"
            )

    primary_args = encode_args[-1]
    assert primary_args[-1] == primary
    assert "--apply-target-only" not in primary_args
    assert "--replace-legacy-rulespec-path" not in primary_args
    assert "--repair-candidate-root" in primary_args
    required_indexes = [
        index
        for index, value in enumerate(primary_args)
        if value == "--required-import-rulespec-path"
    ]
    assert [primary_args[index + 1] for index in required_indexes] == [
        "us-ri/statutes/44-30-1.yaml",
        "us-ri/policies/revenue/2026/rate-schedule.yaml",
    ]
    expected_checkpoints = [
        f"Add signed source module for {sources[0]}",
        f"Add signed source module for {sources[1]}",
        f"Compose signed source bundle for {primary}",
    ]
    if not replay_source_candidates:
        expected_checkpoints.insert(
            0, "Canonicalize signed replacement target before source bundle"
        )
    assert checkpoints_path.read_text(encoding="utf-8").splitlines() == (
        expected_checkpoints
    )
    assert reconciliations_path.read_text(encoding="utf-8").splitlines() == [
        replacement_path
    ]
    assert canonical.is_file()


@pytest.mark.parametrize("failure_point", ["none", "signer", "checkpoint", "limit"])
def test_targeted_signed_reencode_handles_all_nineteen_signing_slots(
    tmp_path: Path, failure_point: str
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("id") == "prepare_encode_apply"
    )
    # This capacity test keeps the real input parsers. Avoid sixteen identical
    # package startups for the fixture's already-known citation path mapping.
    source_path_lookup = (
        '  "$workflow_python" "$backfill_helper" \\\n'
        '    citation-rulespec-path "$source_citation" \\\n'
        '    >> "$RUNNER_TEMP/source-bundle-rulespec-paths.txt"'
    )
    assert command.count(source_path_lookup) == 1
    command = command.replace(
        source_path_lookup,
        "  printf 'us/policies/%s.yaml\\n' "
        '"${source_citation#us/guidance/}" \\\n'
        '    >> "$RUNNER_TEMP/source-bundle-rulespec-paths.txt"',
        1,
    )
    command = _stub_signed_reencode_checkpoints(command).replace(
        '  : > "$RUNNER_TEMP/checkpoint-guard-generated.json"\n',
        '  : > "$RUNNER_TEMP/checkpoint-guard-generated.json"\n'
        '  test -z "${AXIOM_ENCODE_APPLY_SIGNING_KEY+x}"\n'
        '  if [ "${FAIL_CHECKPOINT:-}" = true ]; then return 29; fi\n',
        1,
    )
    command = 'test -z "${AXIOM_ENCODE_APPLY_SIGNING_KEY+x}"\n' + command
    command = command.replace(
        "# Each invocation runs key-free post-signing work and prepares one request.\n",
        "# Each invocation runs key-free post-signing work and prepares one request.\n"
        'test -z "${AXIOM_ENCODE_APPLY_SIGNING_KEY+x}"\n',
        1,
    )
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    calls_path = tmp_path / "calls.jsonl"
    checkpoints_path = tmp_path / "checkpoints.txt"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

assert os.environ["AXIOM_ENCODE_APPLY_SIGNING_KEY"] == "test-key"
calls = Path(os.environ["CALLS_PATH"])
with calls.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
if os.environ["FAIL_SIGNER"] == "true" and len(calls.read_text().splitlines()) == 2:
    raise SystemExit(23)
""",
        encoding="utf-8",
    )
    signer_stub.chmod(0o700)
    primary = "us/guidance/example/target"
    sources = [f"us/guidance/example/source-{index:02d}" for index in range(1, 17)]
    dependents = ["us/guidance/example/dependent-1", "us/guidance/example/dependent-2"]
    result = _run_prepared_signed_reencode(
        command,
        check=False,
        signing_slots=18 if failure_point == "limit" else None,
        env={
            **os.environ,
            "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
            "AXIOM_TEST_PYTHON": sys.executable,
            "ATOMIC_SOURCE_JSON": json.dumps(sources),
            "CALLS_PATH": str(calls_path),
            "CHECKPOINTS_PATH": str(checkpoints_path),
            "CITATION": primary,
            "DEPENDENT_CITATION": dependents[0],
            "DEPENDENT_REVIEW_FINDING": "Preserve the first dependent.",
            "DEPENDENT_RULESPEC_PATHS_JSON": json.dumps(
                [
                    "us/policies/example/dependent-1.yaml",
                    "us/policies/example/dependent-2.yaml",
                ]
            ),
            "FAIL_CHECKPOINT": str(failure_point == "checkpoint").lower(),
            "FAIL_SIGNER": str(failure_point == "signer").lower(),
            "GITHUB_WORKSPACE": str(tmp_path),
            "REVIEW_FINDING": "Preserve the target.",
            "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
            "RULESPEC_REF": "a" * 40,
            "RUNNER_TEMP": str(runner_temp),
            "SECOND_DEPENDENT_CITATION": dependents[1],
            "SECOND_DEPENDENT_REVIEW_FINDING": "Preserve the second dependent.",
            "SIGNER_STUB": str(signer_stub),
        },
    )
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    citations = [call[-1] for call in calls]
    checkpoints = checkpoints_path.read_text().splitlines()
    if failure_point == "none":
        assert result.returncode == 0, result.stderr
        assert citations == [*sources, primary, *dependents]
        target_args = calls[len(sources)]
        required_imports = [
            target_args[index + 1]
            for index, value in enumerate(target_args)
            if value == "--required-import-rulespec-path"
        ]
        assert required_imports == [
            f"us/policies/example/source-{index:02d}.yaml" for index in range(1, 17)
        ]
        for source_args in calls[: len(sources)]:
            assert "--apply-target-only" in source_args
            assert "--required-import-rulespec-path" not in source_args
        assert checkpoints == [
            *(f"Add signed source module for {citation}" for citation in sources),
            f"Compose signed source bundle for {primary}",
        ]
    elif failure_point == "signer":
        assert result.returncode == 23
        assert citations == sources[:2]
        assert checkpoints == [f"Add signed source module for {sources[0]}"]
    elif failure_point == "checkpoint":
        assert result.returncode == 29
        assert citations == sources[:1]
        assert checkpoints == [f"Add signed source module for {sources[0]}"]
    else:
        assert result.returncode != 0
        assert "exceeded the bounded signing slots" in result.stderr
        assert citations == [*sources, primary, dependents[0]]
        assert len(checkpoints) == 16


@pytest.mark.parametrize(
    ("legacy_source", "dependent_citation", "expected_error"),
    [
        (
            "us-ri/statutes/44:30-2.6.yaml",
            "",
            "source bundles require legacy replacements to merge first",
        ),
        (
            "",
            "us-ri/statute/44-30-2.7",
            "source-bundle replacements cannot include dependent migrations",
        ),
    ],
)
def test_targeted_signed_reencode_rejects_nonatomic_source_bundle_replacements_early(
    tmp_path: Path,
    legacy_source: str,
    dependent_citation: str,
    expected_error: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = (
        next(
            step["run"]
            for step in workflow["jobs"]["encode"]["steps"]
            if step.get("name") == "Validate atomic source inputs"
        )
        .replace(
            "axiom-encode/.venv/bin/python",
            sys.executable,
        )
        .replace(
            "axiom-encode/scripts/prepare_signed_backfill.py",
            str(ROOT / "scripts/prepare_signed_backfill.py"),
        )
    )
    checkout = tmp_path / "rulespec-us"
    checkout.mkdir()

    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "CITATION": "us-ri/statute/44-30-2.6",
                "DEPENDENT_CITATION": dependent_citation,
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPLACE_LEGACY_RULESPEC_PATH": legacy_source,
                "REPLACE_RULESPEC_PATH": "us-ri/statutes/44-30-2.6.yaml",
                "RULESPEC_CHECKOUT": str(checkout),
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "ATOMIC_SOURCE_JSON": '["us-ri/statute/44-30-1"]',
            },
            tmp_path,
        ),
    )

    assert completed.returncode != 0
    assert expected_error in completed.stderr


def test_targeted_signed_reencode_rejects_existing_source_add_targets_early(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = (
        next(
            step["run"]
            for step in workflow["jobs"]["encode"]["steps"]
            if step.get("name") == "Validate atomic source inputs"
        )
        .replace("axiom-encode/.venv/bin/python", sys.executable)
        .replace(
            "axiom-encode/scripts/prepare_signed_backfill.py",
            str(ROOT / "scripts/prepare_signed_backfill.py"),
        )
    )
    checkout = tmp_path / "rulespec-us"
    for relative in (
        "us-la/statutes/47/294.yaml",
        "us-la/statutes/47/295.yaml",
        "us-la/statutes/47/32.yaml",
        "us-la/statutes/47:32.yaml",
    ):
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("format: rulespec/v1\nrules: []\n", encoding="utf-8")

    completed = subprocess.run(
        ["bash", "-c", command],
        cwd=ROOT.parent,
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(
            {
                **os.environ,
                "ATOMIC_SOURCE_JSON": '["us-la/statute/47:295"]',
                "CITATION": "us-la/statute/47:294",
                "DEPENDENT_CITATION": "",
                "EXISTING_SIGNED_IMPORTS_JSON": "[]",
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": "[]",
                "QUEUE_ID": "",
                "REPAIR_RUN_ID": "",
                "REPLACE_LEGACY_RULESPEC_PATH": "",
                "REPLACE_RULESPEC_PATH": "",
                "RULESPEC_CHECKOUT": str(checkout),
                "SECOND_DEPENDENT_CITATION": "",
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": "",
            },
            tmp_path,
        ),
    )

    assert completed.returncode != 0
    assert "existing modules must use canonical_refresh_bundle" in completed.stderr
    assert "us-la/statutes/47/294.yaml" in completed.stderr
    assert "us-la/statutes/47/295.yaml" in completed.stderr


def test_targeted_signed_reencode_reuses_verified_existing_import(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    ).replace(
        "/opt/axiom-verification/axiom-encode-apply-signer run",
        '"$SIGNER_STUB"',
    )

    calls_path = tmp_path / "calls.jsonl"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

with Path(os.environ["CALLS_PATH"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
""",
        encoding="utf-8",
    )
    signer_stub.chmod(0o700)

    rulespec_repo = tmp_path / "rulespec-us"
    existing_path = "us-ri/statutes/44-30-1.yaml"
    manifest_path = (
        rulespec_repo / ".axiom/encoding-manifests/us-ri/statutes/44-30-1.json"
    )
    rule = rulespec_repo / existing_path
    rule.parent.mkdir(parents=True)
    rule.write_text("format: rulespec/v1\nrules: []\n")
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps({"schema_version": "axiom-encode/applied-rulespec/v5"}) + "\n"
    )
    subprocess.run(["git", "-C", str(rulespec_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(rulespec_repo), "add", "."], check=True)

    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    normalized_existing = json.dumps([existing_path], separators=(",", ":"))
    (runner_temp / "existing-signed-imports.json").write_text(
        normalized_existing + "\n"
    )
    (runner_temp / "existing-signed-import-paths.txt").write_text(existing_path + "\n")
    (runner_temp / "canonical-refresh-bundle.json").write_text("[]\n")

    _run_prepared_signed_reencode(
        command,
        check=True,
        env={
            **os.environ,
            "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
            "AXIOM_TEST_PYTHON": sys.executable,
            "CALLS_PATH": str(calls_path),
            "CITATION": "us-ri/statute/44-30-2.6",
            "DEPENDENT_CITATION": "",
            "DEPENDENT_REVIEW_FINDING": "",
            "EXISTING_SIGNED_IMPORTS_JSON": normalized_existing,
            "GITHUB_WORKSPACE": str(tmp_path),
            "REVIEW_FINDING": "Preserve direct composition semantics.",
            "RULESPEC_CHECKOUT": str(rulespec_repo),
            "RULESPEC_REF": "a" * 40,
            "RUNNER_TEMP": str(runner_temp),
            "SECOND_DEPENDENT_CITATION": "",
            "SECOND_DEPENDENT_REVIEW_FINDING": "",
            "SIGNER_STUB": str(signer_stub),
            "ATOMIC_SOURCE_JSON": "[]",
        },
    )

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 1
    encode_args = calls[0][calls[0].index("--") + 1 :]
    assert encode_args[-1] == "us-ri/statute/44-30-2.6"
    required_index = encode_args.index("--required-import-rulespec-path")
    assert encode_args[required_index + 1] == existing_path


@pytest.mark.parametrize("with_dependent", [False, True])
def test_targeted_signed_reencode_runs_replacement_target(
    tmp_path: Path,
    with_dependent: bool,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    command = _stub_signed_reencode_reconciliation(
        command,
        "      printf '%s\\n' 'retired manifest inventory unchanged'",
    )
    calls_path = tmp_path / "calls.jsonl"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

with Path(os.environ["CALLS_PATH"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
"""
    )
    signer_stub.chmod(0o700)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    replacement_path = "us-nc/policies/income_tax/pilot_liability_pipeline.yaml"
    dependent_citation = "us-nc/statute/105/105-153.5" if with_dependent else ""
    dependent_finding = (
        "Preserve the resident pipeline semantics." if with_dependent else ""
    )

    environment = {
        **os.environ,
        "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
        "AXIOM_TEST_PYTHON": sys.executable,
        "CALLS_PATH": str(calls_path),
        "CITATION": "us-nc/statute/105/105-153.7",
        "DEPENDENT_CITATION": dependent_citation,
        "DEPENDENT_REVIEW_FINDING": dependent_finding,
        "DEPENDENT_RULESPEC_PATHS_JSON": json.dumps(
            ["us-nc/statutes/105/105-153.5.yaml"] if with_dependent else []
        ),
        "GITHUB_WORKSPACE": str(tmp_path),
        "REPLACE_LEGACY_RULESPEC_PATH": (
            "us-nc/policies/income_tax/PILOT_LIABILITY_PIPELINE.yaml"
            if with_dependent
            else ""
        ),
        "REPLACE_RULESPEC_PATH": replacement_path,
        "REVIEW_FINDING": "Preserve all supported existing semantics.",
        "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
        "RULESPEC_REF": "a" * 40,
        "RUNNER_TEMP": str(runner_temp),
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_DEPENDENT_REVIEW_FINDING": "",
        "SIGNER_STUB": str(signer_stub),
        "ATOMIC_SOURCE_JSON": "[]",
    }
    _run_prepared_signed_reencode(command, check=True, env=environment)

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == (2 if with_dependent else 1)
    encode_args = [call[call.index("--") + 1 :] for call in calls]
    assert ("--apply-target-only" in encode_args[0]) is with_dependent
    assert encode_args[0][encode_args[0].index("--replace-rulespec-path") + 1] == (
        replacement_path
    )
    assert encode_args[0][-1] == "us-nc/statute/105/105-153.7"
    if with_dependent:
        assert "--replace-legacy-rulespec-path" in encode_args[0]
        assert "--legacy-dependent-rulespec-path" in encode_args[0]
        assert "--replace-rulespec-path" not in encode_args[1]
        assert "--apply-target-only" not in encode_args[1]
        assert encode_args[1][-1] == dependent_citation

    blocked = _run_prepared_signed_reencode(
        command,
        check=False,
        capture_output=True,
        text=True,
        env={**environment, "QUEUE_ID": "us-snap-all-states-2026-07"},
    )
    assert blocked.returncode != 0
    assert (
        "queue-authorized re-encodes cannot override the RuleSpec target path"
        in blocked.stderr
    )


def test_targeted_signed_reencode_passes_exact_legacy_dependents_atomically(
    tmp_path: Path,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    ).replace(
        "/opt/axiom-verification/axiom-encode-apply-signer run",
        '"$SIGNER_STUB"',
    )
    calls_path = tmp_path / "calls.jsonl"
    signer_stub = tmp_path / "signer-stub"
    signer_stub.write_text(
        """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

with Path(os.environ["CALLS_PATH"]).open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(sys.argv[1:]) + "\\n")
"""
    )
    signer_stub.chmod(0o700)
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    source = "us-la/statutes/47:32.yaml"
    destination = "us-la/statutes/47/32.yaml"
    exact_dependents = [
        "us-la/policies/income_tax/2026_resident_core.yaml",
        "us-la/policies/income_tax/pilot_liability_pipeline.yaml",
    ]
    retained_successors = [
        "us-la/statutes/47:294.yaml",
        "us-la/statutes/47:295.yaml",
        "us-la/statutes/47:297/4.yaml",
        "us-la/statutes/47:297/8.yaml",
    ]
    environment = {
        **os.environ,
        "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
        "AXIOM_TEST_PYTHON": sys.executable,
        "CALLS_PATH": str(calls_path),
        "CITATION": "us-la/statute/47:32",
        "DEPENDENT_CITATION": "",
        "DEPENDENT_REVIEW_FINDING": "",
        "GITHUB_WORKSPACE": str(tmp_path),
        "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": exact_dependents[0],
        "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": json.dumps(
            retained_successors
        ),
        "REPLACE_LEGACY_RULESPEC_PATH": source,
        "REPLACE_RULESPEC_PATH": destination,
        "REVIEW_FINDING": "Preserve all supported existing semantics.",
        "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
        "RULESPEC_REF": "a" * 40,
        "RUNNER_TEMP": str(runner_temp),
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_DEPENDENT_REVIEW_FINDING": "",
        "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": exact_dependents[1],
        "SIGNER_STUB": str(signer_stub),
        "ATOMIC_SOURCE_JSON": "[]",
    }

    _run_prepared_signed_reencode(command, check=True, env=environment)

    calls = [
        json.loads(line) for line in calls_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 1
    encode_args = calls[0][calls[0].index("--") + 1 :]
    assert encode_args[encode_args.index("--replace-rulespec-path") + 1] == destination
    assert (
        encode_args[encode_args.index("--replace-legacy-rulespec-path") + 1] == source
    )
    exact_indexes = [
        index
        for index, value in enumerate(encode_args)
        if value == "--legacy-exact-dependent-rulespec-path"
    ]
    assert [encode_args[index + 1] for index in exact_indexes] == exact_dependents
    retained_indexes = [
        index
        for index, value in enumerate(encode_args)
        if value == "--legacy-retained-successor-rulespec-path"
    ]
    assert [encode_args[index + 1] for index in retained_indexes] == (
        retained_successors
    )
    assert "--apply-target-only" not in encode_args


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            {
                "SECOND_DEPENDENT_CITATION": "us/regulation/42/435/561",
                "SECOND_DEPENDENT_REVIEW_FINDING": "Preserve the second source.",
            },
            "first dependent citation is required before a second dependent",
        ),
        (
            {
                "DEPENDENT_CITATION": "us/regulation/42/435/559",
                "DEPENDENT_REVIEW_FINDING": "Preserve the dependent source.",
                "SECOND_DEPENDENT_CITATION": "us/regulation/42/435/559",
                "SECOND_DEPENDENT_REVIEW_FINDING": "Preserve the second source.",
            },
            "second dependent citation must be unique",
        ),
        (
            {
                "DEPENDENT_CITATION": "us/regulation/42/435/559",
                "DEPENDENT_REVIEW_FINDING": "Preserve the dependent source.",
                "SECOND_DEPENDENT_REVIEW_FINDING": "Preserve the second source.",
            },
            "second dependent citation is required with its review finding",
        ),
        (
            {
                "SECOND_LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": (
                    "us-la/policies/income_tax/pilot_liability_pipeline.yaml"
                ),
            },
            "exact legacy dependents require a legacy source replacement",
        ),
        (
            {
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": (
                    "us-la/policies/income_tax/2026_resident_core.yaml"
                ),
                "REPLACE_LEGACY_RULESPEC_PATH": "us-la/statutes/47:32.yaml",
                "REPLACE_RULESPEC_PATH": "us-la/statutes/47/32.yaml",
                "DEPENDENT_CITATION": "us-la/statute/47:294",
                "DEPENDENT_REVIEW_FINDING": "Preserve dependent semantics.",
            },
            "exact and model-regenerated dependent modes cannot be combined",
        ),
    ],
)
def test_targeted_signed_reencode_rejects_invalid_second_dependent_inputs(
    tmp_path: Path,
    overrides: dict[str, str],
    error: str,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    command = next(
        step["run"]
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Encode, review, validate, and apply"
    )
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    environment = {
        **os.environ,
        "AXIOM_ENCODE_APPLY_SIGNING_KEY": "test-key",
        "CITATION": "us/regulation/42/435/555",
        "DEPENDENT_CITATION": "",
        "DEPENDENT_REVIEW_FINDING": "",
        "GITHUB_WORKSPACE": str(tmp_path),
        "REVIEW_FINDING": "Preserve the target source.",
        "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
        "RULESPEC_REF": "a" * 40,
        "RUNNER_TEMP": str(runner_temp),
        "SECOND_DEPENDENT_CITATION": "",
        "SECOND_DEPENDENT_REVIEW_FINDING": "",
        "ATOMIC_SOURCE_JSON": "[]",
        **overrides,
    }

    completed = subprocess.run(
        ["bash", "-c", command],
        check=False,
        capture_output=True,
        text=True,
        env=_with_source_bundle_file(environment, tmp_path),
    )

    assert completed.returncode != 0
    assert error in completed.stderr


def test_targeted_review_finding_temp_file_is_valid_context(tmp_path: Path) -> None:
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    _prepare_empty_signed_import_inputs(runner_temp)
    policy_root = tmp_path / "rulespec-us" / "us"
    policy_root.mkdir(parents=True)
    completed = subprocess.run(
        [
            "bash",
            "-c",
            'path="$(mktemp "$RUNNER_TEMP/'
            'axiom-targeted-review-finding.XXXXXX.txt")"; '
            "printf '%s\\n' 'Preserve the supported provision.' > \"$path\"; "
            "printf '%s' \"$path\"",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=Names({**os.environ, "RUNNER_TEMP": str(runner_temp)}),
    )

    finding_path = Path(completed.stdout)
    assert finding_path.parent == runner_temp
    assert finding_path.suffix == ".txt"
    assert validate_explicit_context_file(finding_path, policy_root) == finding_path


@pytest.mark.parametrize("contract_case", ["none", "exact", "tampered", "admission"])
def test_targeted_artifact_packages_signed_review_context(
    tmp_path: Path, contract_case: str
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    package_command = next(
        step
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Package exact generated changes"
    )["run"]
    marker = (
        '"${workflow_python[@]}" - \\\n'
        '  "$artifact/context-manifest.json" \\\n'
        "  \"$artifact/apply-manifests.json\" <<'PY'\n"
    )
    script = package_command.split(marker, 1)[1].split(
        '\nPY\n"${workflow_python[@]}" - "$artifact/metadata.json"', 1
    )[0]

    rulespec = tmp_path / "rulespec-nz"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)
    base = rulespec / "README.md"
    base.write_text("fixture\n")
    subprocess.run(["git", "add", "README.md"], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()
    (tmp_path / "source-bundle.json").write_text("[]\n", encoding="utf-8")
    (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n", encoding="utf-8")

    citation = "us-la/statute/47:294"
    review_content = "Preserve every supported provision.\n"
    context_payload = {
        "citation": citation,
        "review_findings_files": [
            {
                "content": review_content,
                "sha256": hashlib.sha256(review_content.encode()).hexdigest(),
            }
        ],
    }
    replacement_path = "us-la/statutes/47/294.yaml"
    required_cases = [
        {
            "name": "status_changes_on_enactment",
            "period": {
                "period_kind": "custom",
                "name": "day",
                "start": "2025-07-04",
                "end": "2025-07-04",
            },
            "input": {"us-la:statutes/47/294#input.status": False},
            "required_output": {"us-la:statutes/47/294#eligible": "not_holds"},
        }
    ]
    if contract_case != "none":
        context_payload["review_contract"] = {
            "schema": "axiom-encode/review-contract/v2",
            "citation": citation,
            "rulespec_path": replacement_path,
            "required_deferred_outputs": [],
            "required_test_cases": required_cases,
        }
        if contract_case == "tampered":
            context_payload["review_contract"]["required_test_cases"] = [
                {
                    **required_cases[0],
                    "required_output": {"us-la:statutes/47/294#eligible": "holds"},
                }
            ]
    context_bytes = json.dumps(context_payload, sort_keys=True).encode()
    context_path = tmp_path / "generated" / "target" / "context-manifest.json"
    context_path.parent.mkdir(parents=True)
    context_path.write_bytes(context_bytes)
    admission_bytes = b'{"contract":"retired-source-containment/v1","sources":[]}\n'
    if contract_case == "admission":
        (context_path.parent / "retired-source-admission.json").write_bytes(
            admission_bytes
        )
    applied_manifest = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "citation": citation,
        "context_manifest_file": str(context_path),
        "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
    }
    if contract_case != "none":
        applied_manifest["applied_files"] = [{"path": replacement_path}]
    applied_path = (
        rulespec / ".axiom" / "encoding-manifests" / "statutes" / "47" / "294.yaml.json"
    )
    applied_path.parent.mkdir(parents=True)
    applied_path.write_text(json.dumps(applied_manifest))

    packaged_context = tmp_path / "artifact" / "context-manifest.json"
    packaged_inventory = tmp_path / "artifact" / "apply-manifests.json"
    packaged_context.parent.mkdir()
    completed = _run_targeted_inline_package(
        [sys.executable, "-", str(packaged_context), str(packaged_inventory)],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": citation,
                "PYTHONPATH": str(ROOT / "src"),
                "REVIEW_FINDING": review_content.rstrip("\n"),
                "REVIEW_FINDING_PRESENT": "true",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-nz",
                "RULESPEC_REF": rulespec_ref,
                "REPLACE_RULESPEC_PATH": (
                    replacement_path if contract_case != "none" else ""
                ),
                "ATOMIC_SOURCE_JSON": (
                    json.dumps(
                        {
                            "schema": "axiom-encode/atomic-source-transaction/v2",
                            "source_bundle": [],
                            "canonical_refresh_bundle": [],
                            "primary_required_test_cases": required_cases,
                        }
                    )
                    if contract_case != "none"
                    else "[]"
                ),
            }
        ),
    )

    if contract_case == "tampered":
        assert completed.returncode != 0
        assert "context manifest does not bind the normalized review contract" in (
            completed.stderr
        )
        return
    assert completed.returncode == 0, completed.stderr
    assert packaged_context.read_bytes() == context_bytes
    inventory = json.loads(packaged_inventory.read_text())
    assert inventory["schema"] == "axiom-encode/applied-manifest-inventory/v1"
    assert inventory["items"] == [
        {
            "citation": citation,
            **(
                {
                    "source_admission": {
                        "path": "source-admission/target/retired-source-admission.json",
                        "sha256": hashlib.sha256(admission_bytes).hexdigest(),
                    }
                }
                if contract_case == "admission"
                else {}
            ),
            "path": applied_path.relative_to(rulespec).as_posix(),
            "sha256": hashlib.sha256(applied_path.read_bytes()).hexdigest(),
        }
    ]

    if contract_case == "admission":
        assert (
            packaged_context.parent / inventory["items"][0]["source_admission"]["path"]
        ).read_bytes() == admission_bytes


def _targeted_package_script() -> str:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    package_command = next(
        step
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Package exact generated changes"
    )["run"]
    marker = (
        '"${workflow_python[@]}" - \\\n'
        '  "$artifact/context-manifest.json" \\\n'
        "  \"$artifact/apply-manifests.json\" <<'PY'\n"
    )
    return package_command.split(marker, 1)[1].split(
        '\nPY\n"${workflow_python[@]}" - "$artifact/metadata.json"', 1
    )[0]


def _targeted_metadata_script() -> str:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    package_command = next(
        step
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Package exact generated changes"
    )["run"]
    marker = '"${workflow_python[@]}" - "$artifact/metadata.json" <<\'PY\'\n'
    return package_command.split(marker, 1)[1].split(
        '\nPY\ntest -s "$artifact/status.txt"', 1
    )[0]


@pytest.mark.parametrize(
    ("mutation", "expected_error"),
    [
        (None, None),
        (
            "swapped-manifests",
            "canonical refresh apply manifest does not match its exact requested target",
        ),
        (
            "missing-manifest",
            "canonical refresh changed manifest inventory differs from its exact requested targets",
        ),
        (
            "extra-manifest",
            "canonical refresh changed manifest inventory differs from its exact requested targets",
        ),
        (
            "unrelated-companion",
            "canonical refresh apply manifest does not match its exact requested target",
        ),
        (
            "wrong-companion-finding",
            "context manifest does not bind the supplied review finding",
        ),
        (
            "unexpected-companion-finding",
            "context manifest contains an unexpected review finding",
        ),
        (
            "wrong-review-contract",
            "context manifest does not bind the normalized review contract",
        ),
        (
            "wrong-review-contract-input-type",
            "context manifest does not bind the normalized review contract",
        ),
        (
            "wrong-review-contract-output-type",
            "context manifest does not bind the normalized review contract",
        ),
        (
            "control-companion-finding",
            "normalized canonical refresh bundle is malformed",
        ),
    ],
)
def test_targeted_artifact_enforces_exact_canonical_refresh_inventory(
    tmp_path: Path,
    mutation: str | None,
    expected_error: str | None,
) -> None:
    script = _targeted_package_script()
    rulespec = tmp_path / "rulespec-us"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)
    (rulespec / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()

    target_rows = [
        (
            "us-la/statute/47:294",
            "us-la/statutes/47/294.yaml",
            ".axiom/encoding-manifests/us-la/statutes/47/294.json",
            "target",
        ),
        (
            "us-la/statute/47:295",
            "us-la/statutes/47/295.yaml",
            ".axiom/encoding-manifests/us-la/statutes/47/295.json",
            "canonical-refresh-01",
        ),
    ]
    inventory: list[dict[str, str | None]] = []
    manifests: list[tuple[Path, dict[str, object]]] = []
    expected_contexts: dict[str, bytes] = {}
    for index, (citation, rulespec_path, manifest_path, lane) in enumerate(target_rows):
        rule = rulespec / rulespec_path
        rule.parent.mkdir(parents=True, exist_ok=True)
        rule.write_text(f"format: rulespec/v1\nrules: [{index}]\n", encoding="utf-8")
        finding = (
            "Preserve the primary semantics.\n"
            if index == 0
            else "Preserve the companion ownership boundary.\n"
        )
        required_test_cases = (
            [
                {
                    "name": "2025 single",
                    "period": {
                        "period_kind": "tax_year",
                        "start": "2025-01-01",
                        "end": "2025-12-31",
                    },
                    "input": {
                        "us-la:statutes/47/294#input.single": True,
                        "us-la:statutes/47/294#input.joint": False,
                    },
                    "required_output": {
                        "us-la:statutes/47/294#standard_deduction": 12500,
                    },
                }
            ]
            if index == 0
            else []
        )
        context = {
            "citation": citation,
            "review_findings_files": (
                [
                    {
                        "content": finding,
                        "sha256": hashlib.sha256(finding.encode()).hexdigest(),
                    }
                ]
                if finding
                else []
            ),
        }
        if required_test_cases:
            context["review_contract"] = {
                "schema": "axiom-encode/review-contract/v2",
                "citation": citation,
                "rulespec_path": rulespec_path,
                "required_deferred_outputs": [],
                "required_test_cases": json.loads(json.dumps(required_test_cases)),
            }
            if mutation == "wrong-review-contract":
                context["review_contract"]["required_test_cases"][0]["required_output"][
                    "us-la:statutes/47/294#standard_deduction"
                ] = 0
            if mutation == "wrong-review-contract-input-type":
                context["review_contract"]["required_test_cases"][0]["input"][
                    "us-la:statutes/47/294#input.single"
                ] = 1
            if mutation == "wrong-review-contract-output-type":
                context["review_contract"]["required_test_cases"][0]["required_output"][
                    "us-la:statutes/47/294#standard_deduction"
                ] = 12500.0
        if mutation == "control-companion-finding" and index > 0:
            finding = "Preserve the companion\x00 ownership boundary.\n"
            context["review_findings_files"] = [
                {
                    "content": finding,
                    "sha256": hashlib.sha256(finding.encode()).hexdigest(),
                }
            ]
        context_bytes = json.dumps(context, sort_keys=True).encode()
        context_path = tmp_path / "generated" / lane / "context-manifest.json"
        context_path.parent.mkdir(parents=True, exist_ok=True)
        context_path.write_bytes(context_bytes)
        expected_contexts[lane] = context_bytes
        payload: dict[str, object] = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "tool": "axiom-encode encode --apply",
            "citation": citation,
            "context_manifest_file": str(context_path),
            "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
            "applied_files": [
                {
                    "path": rulespec_path,
                    "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                }
            ],
        }
        manifests.append((rulespec / manifest_path, payload))
        inventory.append(
            {
                "citation": citation,
                "review_finding": (
                    (
                        "A different companion finding."
                        if mutation == "wrong-companion-finding"
                        else finding.rstrip("\n")
                    )
                    if index > 0 and mutation != "unexpected-companion-finding"
                    else None
                ),
                "deferred_output_contracts": [],
                "required_test_cases": required_test_cases,
                "rulespec_path": rulespec_path,
                "rulespec_sha256": "a" * 64,
                "companion_path": str(
                    Path(rulespec_path).with_name(
                        f"{Path(rulespec_path).stem}.test.yaml"
                    )
                ),
                "companion_sha256": None,
                "manifest_path": manifest_path,
                "manifest_sha256": "b" * 64,
            }
        )

    if mutation == "swapped-manifests":
        first_payload = manifests[0][1]
        second_payload = manifests[1][1]
        manifests[0] = (manifests[0][0], second_payload)
        manifests[1] = (manifests[1][0], first_payload)
    if mutation == "missing-manifest":
        manifests.pop()
    if mutation == "unrelated-companion":
        applied_files = manifests[0][1]["applied_files"]
        assert isinstance(applied_files, list)
        applied_files.append(
            {
                "path": "us-la/statutes/47/295.test.yaml",
                "sha256": "c" * 64,
            }
        )
    for path, payload in manifests:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    if mutation == "extra-manifest":
        extra = (
            rulespec / ".axiom/encoding-manifests/us-la/statutes/47/unrequested.json"
        )
        extra.parent.mkdir(parents=True, exist_ok=True)
        extra.write_text(
            json.dumps(
                {
                    "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
                    "tool": "axiom-encode encode --apply",
                    "citation": "us-la/statute/47:999",
                    "applied_files": [],
                }
            )
            + "\n",
            encoding="utf-8",
        )

    (tmp_path / "source-bundle.json").write_text("[]\n", encoding="utf-8")
    (tmp_path / "canonical-refresh-bundle.json").write_text(
        json.dumps(inventory) + "\n",
        encoding="utf-8",
    )
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    packaged_context = artifact / "context-manifest.json"
    packaged_inventory = artifact / "apply-manifests.json"
    completed = _run_targeted_inline_package(
        [sys.executable, "-", str(packaged_context), str(packaged_inventory)],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": target_rows[0][0],
                "PYTHONPATH": str(ROOT / "src"),
                "REVIEW_FINDING": "Preserve the primary semantics.",
                "REVIEW_FINDING_PRESENT": "true",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-us",
                "RULESPEC_REF": rulespec_ref,
                "REPLACE_RULESPEC_PATH": target_rows[0][1],
            }
        ),
    )

    if expected_error is not None:
        assert completed.returncode != 0
        assert expected_error in completed.stderr
        return
    assert completed.returncode == 0, completed.stderr
    assert packaged_context.read_bytes() == expected_contexts["target"]
    assert (
        artifact / "canonical-refresh-01-context-manifest.json"
    ).read_bytes() == expected_contexts["canonical-refresh-01"]
    packaged = json.loads(packaged_inventory.read_text())
    assert [item["citation"] for item in packaged["items"]] == [
        row[0] for row in target_rows
    ]


@pytest.mark.parametrize("repair_lane", ["target", "source-only"])
@pytest.mark.parametrize("selected_mode", ["full_artifact", "tests_only", ""])
def test_targeted_metadata_uses_consumed_repair_identity_after_evidence_mutation(
    tmp_path: Path, repair_lane: str, selected_mode: str
) -> None:
    script = _targeted_metadata_script()
    heads: dict[str, str] = {}
    for name in ("axiom-encode", "axiom-corpus", "axiom-rules-engine", "rulespec-us"):
        repository = tmp_path / name
        repository.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=repository,
            check=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=repository,
            check=True,
        )
        (repository / "README.md").write_text("fixture\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=repository, check=True)
        subprocess.run(["git", "commit", "-qm", "fixture"], cwd=repository, check=True)
        heads[name] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip()

    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    (runner_temp / "source-bundle.json").write_text("[]\n", encoding="utf-8")
    (runner_temp / "canonical-refresh-bundle.json").write_text("[]\n", encoding="utf-8")
    (runner_temp / "existing-signed-imports.json").write_text("[]\n", encoding="utf-8")
    (runner_temp / "existing-signed-import-inventory.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (runner_temp / "repair-candidate.json").write_text(
        json.dumps(
            {
                "path": "statutes/42/mutated.yaml",
                "root": "/mutated",
                "rulespec_sha256": "b" * 64,
                "runner": "mutated-runner",
                "tests_sha256": "c" * 64,
            }
        ),
        encoding="utf-8",
    )

    metadata_path = tmp_path / "metadata.json"
    completed = subprocess.run(
        [sys.executable, "-", str(metadata_path)],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": "us/statute/42/1437c\u20131",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "5678",
                # The run head differs from the versioned encoder commit that ran.
                "GITHUB_SHA": "a" * 40,
                "PR_BASE_BRANCH": "hard-cut/canonical-layout-us",
                "REPAIR_CANDIDATE_PATH": (
                    "" if repair_lane == "source-only" else "statutes/42/1437c-1.yaml"
                ),
                "REPAIR_CANDIDATE_LANE": repair_lane,
                "REPAIR_CANDIDATE_RUNNER": (
                    "" if repair_lane == "source-only" else "openai-gpt-5.6-sol"
                ),
                "REPAIR_CANDIDATE_SOURCE_RULESPEC_REF": "f" * 40,
                "REPAIR_CANDIDATE_RULESPEC_SHA256": (
                    "" if repair_lane == "source-only" else "d" * 64
                ),
                "REPAIR_CANDIDATE_TESTS_SHA256": (
                    "" if repair_lane == "source-only" else "e" * 64
                ),
                "REPAIR_RUN_ID": "1234" if selected_mode else "",
                "REPAIR_MODE": selected_mode,
                "REPAIR_TESTS_ONLY": (
                    "true" if selected_mode == "tests_only" else "false"
                )
                if selected_mode
                else "",
                "PYTHONPATH": str(ROOT / "src"),
                "RULESPEC_CHECKOUT": str(tmp_path / "rulespec-us"),
                "RULESPEC_REF": heads["rulespec-us"],
                "RUNNER_TEMP": str(runner_temp),
            }
        ),
    )

    if selected_mode == "tests_only":
        assert completed.returncode != 0
        assert "repair execution mode differs" in completed.stderr
        return
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    # The queue finalizer binds encoder_commit to the run head; the encoder
    # that ran is recorded beside it.
    assert payload["encoder_commit"] == "a" * 40
    assert payload["executed_encoder_commit"] == heads["axiom-encode"]
    if not selected_mode:
        assert payload["repair_execution"] is None
        assert payload["repair_candidate"] is None
        return
    assert payload["repair_execution"] == {
        "requested_mode": "legacy_inference",
        "mode": "full_artifact",
        "tests_only": False,
    }
    expected = {
        "lane": repair_lane,
        "run_id": "1234",
        "source_rulespec_ref": "f" * 40,
    }
    if repair_lane == "target":
        expected.update(
            {
                "path": "statutes/42/1437c-1.yaml",
                "rulespec_sha256": "d" * 64,
                "runner": "openai-gpt-5.6-sol",
                "tests_sha256": "e" * 64,
            }
        )
    assert payload["repair_candidate"] == expected


@pytest.mark.parametrize("receipt_version", [4, 5, 6, 7])
@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("success", None),
        ("missing-input", "retained successors differ from inputs"),
        ("extra-input", "retained successors differ from inputs"),
        ("reordered-input", "retained successors differ from inputs"),
        ("tampered-evidence", "retained predecessor file digest differs"),
        ("missing-deleted-manifest", "deleted manifest inventory differs"),
        ("extra-deleted-manifest", "deleted manifest inventory differs"),
        ("tampered-exact-binding", "exact dependent manifest binding differs"),
    ],
)
def test_targeted_artifact_packages_replacement_closure(
    tmp_path: Path,
    receipt_version: int,
    mutation: str,
    error: str | None,
) -> None:
    if mutation == "tampered-exact-binding" and receipt_version != 7:
        pytest.skip("exact-dependent v7 binding case")
    script = _targeted_package_script()
    rulespec = tmp_path / "rulespec-us"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)

    def write(path: str, raw: bytes) -> Path:
        target = rulespec / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return target

    def evidence(path: Path) -> dict[str, str]:
        return {
            "path": path.relative_to(rulespec).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    main_old = write("us/statutes/47:32.yaml", b"old main\n")
    main_old_manifest = write(
        ".axiom/encoding-manifests/us/statutes/47:32.json", b"old main manifest\n"
    )
    unrelated_manifest = write(
        ".axiom/encoding-manifests/us/statutes/unrelated.json", b"unrelated\n"
    )
    retained_rows: list[dict[str, object]] = []
    retained_sources = [
        "us/statutes/47:294.yaml",
        "us/statutes/47:295.yaml",
    ]
    for number in (294, 295):
        old = write(f"us/statutes/47:{number}.yaml", f"old {number}\n".encode())
        old_test = write(f"us/statutes/47:{number}.test.yaml", b"[]\n")
        old_manifest = write(
            f".axiom/encoding-manifests/us/statutes/47:{number}.json",
            f"old manifest {number}\n".encode(),
        )
        successor = write(f"us/statutes/47/{number}.yaml", old.read_bytes())
        successor_test = write(
            f"us/statutes/47/{number}.test.yaml", old_test.read_bytes()
        )
        successor_files = [evidence(successor), evidence(successor_test)]
        original_payload = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "tool": "axiom-encode encode --apply",
            "backend": "codex",
            "citation": f"us/statute/47:{number}",
            "applied_files": successor_files,
        }
        original_raw = (
            json.dumps(original_payload, indent=2, sort_keys=True) + "\n"
        ).encode()
        successor_manifest = write(
            f".axiom/encoding-manifests/us/statutes/47/{number}.json",
            original_raw,
        )
        retained_rows.append(
            {
                "source": old.relative_to(rulespec).as_posix(),
                "destination": successor.relative_to(rulespec).as_posix(),
                "legacy_owner_class": "v1-manual-hmac-untrusted",
                "legacy_manifest": evidence(old_manifest),
                "legacy_files": [evidence(old), evidence(old_test)],
                "successor_manifest": {
                    **evidence(successor_manifest),
                    "payload": original_payload,
                },
                "successor_files": successor_files,
            }
        )
    exact_primary_path = "us/policies/income_tax/2026_resident_core.yaml"
    exact_manifest_path = (
        ".axiom/encoding-manifests/us/policies/income_tax/2026_resident_core.json"
    )
    exact_legacy_file: dict[str, str] | None = None
    exact_legacy_manifest: dict[str, str] | None = None
    if receipt_version == 7:
        exact_legacy_file = evidence(
            write(exact_primary_path, b"old exact dependent\n")
        )
        exact_legacy_manifest = evidence(
            write(exact_manifest_path, b"old exact dependent manifest\n")
        )
    subprocess.run(["git", "add", "."], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()

    main_old.unlink()
    main_old_manifest.unlink()
    for row in retained_rows:
        for item in row["legacy_files"]:
            (rulespec / item["path"]).unlink()
        (rulespec / row["legacy_manifest"]["path"]).unlink()
    main_live = write("us/statutes/47/32.yaml", b"new main\n")
    exact_dependents: list[dict[str, object]] = []
    if receipt_version == 7:
        assert exact_legacy_file is not None
        assert exact_legacy_manifest is not None
        exact_live = write(exact_primary_path, b"new exact dependent\n")
        exact_live_file = evidence(exact_live)
        exact_dependents.append(
            {
                "primary": exact_primary_path,
                "legacy_manifest": exact_legacy_manifest,
                "legacy_files": [exact_legacy_file],
                "live_files": [exact_live_file],
                "rewrites": [
                    {
                        "path": exact_primary_path,
                        "before_sha256": exact_legacy_file["sha256"],
                        "after_sha256": exact_live_file["sha256"],
                        "replacements": [],
                        "proof_import_repairs": 0,
                        "proof_excerpt_reanchors": [],
                    }
                ],
                "source_verification_migration": None,
                "concept_replacements": [],
            }
        )
    citation = "us/statute/47:32"
    review_content = "Retain the canonical successors.\n"
    context_payload = {
        "citation": citation,
        "review_findings_files": [
            {
                "content": review_content,
                "sha256": hashlib.sha256(review_content.encode()).hexdigest(),
            }
        ],
    }
    context_bytes = json.dumps(context_payload, sort_keys=True).encode()
    context_path = tmp_path / "generated/target/context-manifest.json"
    context_path.parent.mkdir(parents=True)
    context_path.write_bytes(context_bytes)
    nested = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply",
        "backend": "codex",
        "citation": citation,
        "context_manifest_file": str(context_path),
        "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
        "applied_files": [evidence(main_live)],
    }
    receipt_payload = {
        "schema_version": (
            f"axiom-encode/legacy-fresh-reencode-receipt/v{receipt_version}"
        ),
        "replacement": {
            "source": "us/statutes/47:32.yaml",
            "destination": "us/statutes/47/32.yaml",
            "scheduled_dependents": [],
            "exact_dependents": exact_dependents,
            "retained_successors": retained_rows,
            "metadata_reconciliations": [],
        },
    }
    receipt_path = rulespec / ".axiom/legacy-replacements" / f"{'a' * 64}.json"
    receipt_path.parent.mkdir(parents=True)

    if mutation == "tampered-evidence":
        retained_rows[0]["legacy_files"][0]["sha256"] = "0" * 64
    if mutation == "missing-deleted-manifest":
        first_manifest = retained_rows[0]["legacy_manifest"]
        (rulespec / first_manifest["path"]).write_text("old manifest 294\n")
    if mutation == "extra-deleted-manifest":
        unrelated_manifest.unlink()

    receipt_path.write_text(json.dumps(receipt_payload, sort_keys=True) + "\n")
    receipt_digest = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    for row in retained_rows:
        refreshed = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "tool": (
                "axiom-encode encode --apply --legacy-retained-successor-rulespec-path"
            ),
            "applied_files": row["successor_files"],
            "retained_successor_manifest": row["successor_manifest"]["payload"],
            "legacy_migration": {
                "receipt_path": receipt_path.relative_to(rulespec).as_posix(),
                "receipt_sha256": receipt_digest,
                "source": row["source"],
                "destination": row["destination"],
                "legacy_manifest_path": row["legacy_manifest"]["path"],
                "legacy_manifest_sha256": row["legacy_manifest"]["sha256"],
                "successor_manifest_sha256": row["successor_manifest"]["sha256"],
            },
        }
        (rulespec / row["successor_manifest"]["path"]).write_text(
            json.dumps(refreshed, sort_keys=True) + "\n"
        )
    exact_manifest: Path | None = None
    if receipt_version == 7:
        exact_migration = {
            "receipt_path": receipt_path.relative_to(rulespec).as_posix(),
            "receipt_sha256": receipt_digest,
            "primary": exact_primary_path,
        }
        if mutation == "tampered-exact-binding":
            exact_migration["receipt_sha256"] = "0" * 64
        exact_manifest = write(
            exact_manifest_path,
            (
                json.dumps(
                    {
                        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
                        "tool": (
                            "axiom-encode encode --apply "
                            "--legacy-exact-dependent-rulespec-path"
                        ),
                        "applied_files": exact_dependents[0]["live_files"],
                        "legacy_migration": exact_migration,
                    },
                    sort_keys=True,
                )
                + "\n"
            ).encode(),
        )
    outer = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply --replace-legacy-rulespec-path",
        "replacement_manifest": nested,
        "replacement": {
            "receipt_path": receipt_path.relative_to(rulespec).as_posix(),
            "receipt_sha256": receipt_digest,
        },
    }
    outer_path = write(
        ".axiom/encoding-manifests/us/statutes/47/32.json",
        (json.dumps(outer, sort_keys=True) + "\n").encode(),
    )
    (tmp_path / "source-bundle.json").write_text("[]\n")
    (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n")
    selected_inputs = list(retained_sources)
    if mutation == "missing-input":
        selected_inputs.pop()
    elif mutation == "extra-input":
        selected_inputs.append("us/statutes/47:296.yaml")
    elif mutation == "reordered-input":
        selected_inputs.reverse()
    packaged_context = tmp_path / "artifact/context-manifest.json"
    packaged_inventory = tmp_path / "artifact/apply-manifests.json"
    packaged_context.parent.mkdir()
    completed = _run_targeted_inline_package(
        [sys.executable, "-", str(packaged_context), str(packaged_inventory)],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": citation,
                "PYTHONPATH": str(ROOT / "src"),
                "REVIEW_FINDING": review_content.rstrip("\n"),
                "REVIEW_FINDING_PRESENT": "true",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-us",
                "RULESPEC_REF": rulespec_ref,
                "REPLACE_LEGACY_RULESPEC_PATH": "us/statutes/47:32.yaml",
                "REPLACE_RULESPEC_PATH": "us/statutes/47/32.yaml",
                "LEGACY_RETAINED_SUCCESSOR_RULESPEC_PATHS_JSON": json.dumps(
                    selected_inputs
                ),
                "LEGACY_EXACT_DEPENDENT_RULESPEC_PATH": (
                    exact_primary_path if receipt_version == 7 else ""
                ),
            }
        ),
    )

    if error is not None:
        assert completed.returncode != 0
        assert error in completed.stderr
        return
    assert completed.returncode == 0, completed.stderr
    inventory_paths = {
        item["path"] for item in json.loads(packaged_inventory.read_text())["items"]
    }
    assert outer_path.relative_to(rulespec).as_posix() in inventory_paths
    assert {str(row["successor_manifest"]["path"]) for row in retained_rows}.issubset(
        inventory_paths
    )
    if exact_manifest is not None:
        assert exact_manifest.relative_to(rulespec).as_posix() in inventory_paths


@pytest.mark.parametrize("receipt_version", [1, 2, 3])
def test_targeted_artifact_preserves_pre_v4_replacement_receipts(
    tmp_path: Path,
    receipt_version: int,
) -> None:
    script = _targeted_package_script()
    rulespec = tmp_path / "rulespec-us"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)
    old = rulespec / "us/statutes/47:32.yaml"
    old_manifest = rulespec / ".axiom/encoding-manifests/us/statutes/47:32.json"
    old.parent.mkdir(parents=True)
    old_manifest.parent.mkdir(parents=True)
    old.write_text("old\n")
    old_manifest.write_text("old manifest\n")
    subprocess.run(["git", "add", "."], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()
    old.unlink()
    old_manifest.unlink()
    live = rulespec / "us/statutes/47/32.yaml"
    live.parent.mkdir(parents=True)
    live.write_text("new\n")
    citation = "us/statute/47:32"
    context_payload = {"citation": citation, "review_findings_files": []}
    context_bytes = json.dumps(context_payload, sort_keys=True).encode()
    context_path = tmp_path / "generated/target/context-manifest.json"
    context_path.parent.mkdir(parents=True)
    context_path.write_bytes(context_bytes)
    nested = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply",
        "backend": "codex",
        "citation": citation,
        "context_manifest_file": str(context_path),
        "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
        "applied_files": [],
    }
    receipt_replacement = {
        "source": "us/statutes/47:32.yaml",
        "destination": "us/statutes/47/32.yaml",
        "scheduled_dependents": [],
    }
    if receipt_version >= 2:
        receipt_replacement["exact_dependents"] = []
    if receipt_version >= 3:
        receipt_replacement["destination_predecessor_class"] = (
            "canonicalized-unowned-duplicate"
        )
        receipt_replacement["destination_predecessor_files"] = []
    receipt_payload = {
        "schema_version": (
            f"axiom-encode/legacy-fresh-reencode-receipt/v{receipt_version}"
        ),
        "replacement": receipt_replacement,
    }
    receipt_path = rulespec / ".axiom/legacy-replacements" / f"{'b' * 64}.json"
    receipt_path.parent.mkdir(parents=True)
    receipt_path.write_text(json.dumps(receipt_payload) + "\n")
    outer = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply --replace-legacy-rulespec-path",
        "replacement_manifest": nested,
        "replacement": {
            "receipt_path": receipt_path.relative_to(rulespec).as_posix(),
            "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
        },
    }
    outer_path = rulespec / ".axiom/encoding-manifests/us/statutes/47/32.json"
    outer_path.parent.mkdir(parents=True, exist_ok=True)
    outer_path.write_text(json.dumps(outer) + "\n")
    (tmp_path / "source-bundle.json").write_text("[]\n")
    (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    completed = _run_targeted_inline_package(
        [
            sys.executable,
            "-",
            str(artifact / "context-manifest.json"),
            str(artifact / "apply-manifests.json"),
        ],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": citation,
                "PYTHONPATH": str(ROOT / "src"),
                "REVIEW_FINDING": "",
                "REVIEW_FINDING_PRESENT": "false",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-us",
                "RULESPEC_REF": rulespec_ref,
                "REPLACE_LEGACY_RULESPEC_PATH": "us/statutes/47:32.yaml",
                "REPLACE_RULESPEC_PATH": "us/statutes/47/32.yaml",
            }
        ),
    )

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("none", None),
        ("wrong-owner-hash", "historical legacy replacement manifest binding differs"),
        (
            "wrong-receipt-and-owner-hash",
            "historical legacy replacement manifest binding differs",
        ),
        ("wrong-owner-path", "historical legacy replacement manifest binding differs"),
        ("moved-manifest", "in-place legacy replacement manifest path differs"),
        ("owner-not-deleted", "deleted manifest inventory differs"),
    ],
)
def test_targeted_artifact_packages_historical_in_place_owner(
    tmp_path: Path, mutation: str, error: str | None
) -> None:
    rulespec = tmp_path / "rulespec-us"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)
    primary_path = "us-az/policies/des/faa5/expanded.yaml"
    old_manifest_path = (
        "us-az/.axiom/encoding-manifests/policies/des/faa5/expanded.json"
    )
    new_manifest_path = (
        ".axiom/encoding-manifests/us-az/policies/des/faa5/expanded.json"
    )
    primary = rulespec / primary_path
    primary.parent.mkdir(parents=True)
    primary.write_bytes(b"old rule\n")
    old_manifest = rulespec / old_manifest_path
    old_manifest.parent.mkdir(parents=True)
    old_manifest.write_bytes(b"old owner\n")
    old_owner_sha = hashlib.sha256(old_manifest.read_bytes()).hexdigest()
    subprocess.run(["git", "add", "."], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()

    primary.write_bytes(b"new rule\n")
    if mutation != "owner-not-deleted":
        old_manifest.unlink()
    citation = "us-az/manual/des/faa5/block-4"
    context = {"citation": citation, "review_findings_files": []}
    context_bytes = json.dumps(context, sort_keys=True).encode()
    context_path = tmp_path / "generated/target/context-manifest.json"
    context_path.parent.mkdir(parents=True)
    context_path.write_bytes(context_bytes)
    nested_manifest = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply",
        "backend": "codex",
        "citation": citation,
        "context_manifest_file": str(context_path),
        "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
        "applied_files": [
            {
                "path": primary_path,
                "sha256": hashlib.sha256(primary.read_bytes()).hexdigest(),
            }
        ],
    }
    receipt_payload = {
        "schema_version": "axiom-encode/legacy-fresh-reencode-receipt/v8",
        "legacy": {
            "manifest": {
                "path": old_manifest_path,
                "sha256": (
                    "0" * 64
                    if mutation == "wrong-receipt-and-owner-hash"
                    else old_owner_sha
                ),
            }
        },
        "replacement": {
            "source": primary_path,
            "destination": primary_path,
            "scheduled_dependents": [],
            "exact_dependents": [],
            "retained_successors": [],
            "metadata_reconciliations": [],
        },
    }
    receipt = rulespec / ".axiom/legacy-replacements" / f"{'a' * 64}.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(receipt_payload) + "\n")
    outer = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode encode --apply --replace-legacy-rulespec-path",
        "replacement_manifest": nested_manifest,
        "replacement": {
            "receipt_path": receipt.relative_to(rulespec).as_posix(),
            "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "legacy_manifest_path": (
                new_manifest_path
                if mutation == "wrong-owner-path"
                else old_manifest_path
            ),
            "legacy_manifest_sha256": (
                "0" * 64
                if mutation in {"wrong-owner-hash", "wrong-receipt-and-owner-hash"}
                else old_owner_sha
            ),
        },
    }
    new_manifest = rulespec / (
        new_manifest_path.replace("expanded.json", "moved.json")
        if mutation == "moved-manifest"
        else new_manifest_path
    )
    new_manifest.parent.mkdir(parents=True)
    new_manifest.write_text(json.dumps(outer) + "\n")
    (tmp_path / "source-bundle.json").write_text("[]\n")
    (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n")
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    completed = _run_targeted_inline_package(
        [
            sys.executable,
            "-",
            str(artifact / "context-manifest.json"),
            str(artifact / "apply-manifests.json"),
        ],
        cwd=tmp_path,
        input=_targeted_package_script(),
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": citation,
                "PYTHONPATH": str(ROOT / "src"),
                "REVIEW_FINDING": "",
                "REVIEW_FINDING_PRESENT": "false",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-us",
                "RULESPEC_REF": rulespec_ref,
                "REPLACE_LEGACY_RULESPEC_PATH": primary_path,
                "REPLACE_RULESPEC_PATH": primary_path,
            }
        ),
    )
    if error:
        assert completed.returncode != 0
        assert error in completed.stderr
    else:
        assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("target_lane", "dependent_lane", "dependent_context_citation", "error"),
    [
        ("target", "dependent", None, None),
        (
            "dependent",
            "target",
            None,
            "signed context manifest is outside assigned target lane",
        ),
        (
            "target",
            "target",
            None,
            "signed context manifest is outside assigned dependent lane",
        ),
        (
            "target",
            "dependent",
            "us/regulation/42/435/555",
            "signed context manifest citation does not match",
        ),
    ],
)
def test_targeted_artifact_enforces_target_and_dependent_context_lanes(
    tmp_path: Path,
    target_lane: str,
    dependent_lane: str,
    dependent_context_citation: str | None,
    error: str | None,
) -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    package_command = next(
        step
        for step in workflow["jobs"]["encode"]["steps"]
        if step.get("name") == "Package exact generated changes"
    )["run"]
    marker = (
        '"${workflow_python[@]}" - \\\n'
        '  "$artifact/context-manifest.json" \\\n'
        "  \"$artifact/apply-manifests.json\" <<'PY'\n"
    )
    script = package_command.split(marker, 1)[1].split(
        '\nPY\n"${workflow_python[@]}" - "$artifact/metadata.json"', 1
    )[0]

    rulespec = tmp_path / "rulespec-us"
    rulespec.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=rulespec, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=rulespec,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=rulespec, check=True)
    base = rulespec / "README.md"
    base.write_text("fixture\n")
    subprocess.run(["git", "add", "README.md"], cwd=rulespec, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=rulespec, check=True)
    rulespec_ref = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=rulespec, text=True
    ).strip()
    (tmp_path / "source-bundle.json").write_text("[]\n", encoding="utf-8")
    (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n", encoding="utf-8")

    target_citation = "us/regulation/42/435/555"
    dependent_citation = "us/regulation/42/435/559"
    second_dependent_citation = "us/regulation/42/435/561"
    generated_root = tmp_path / "generated"
    contexts: dict[str, bytes] = {}
    for citation, context_citation, lane, section, finding in (
        (
            target_citation,
            target_citation,
            target_lane,
            "555",
            "Preserve the target source.\n",
        ),
        (
            dependent_citation,
            dependent_context_citation or dependent_citation,
            dependent_lane,
            "559",
            "Preserve the dependent source.\n",
        ),
        (
            second_dependent_citation,
            second_dependent_citation,
            "dependent-2",
            "561",
            "Preserve the second dependent source.\n",
        ),
    ):
        context_payload = {
            "citation": context_citation,
            "review_findings_files": [
                {
                    "content": finding,
                    "sha256": hashlib.sha256(finding.encode()).hexdigest(),
                }
            ],
        }
        context_bytes = json.dumps(context_payload, sort_keys=True).encode()
        context_path = (
            generated_root
            / lane
            / "_eval_workspaces"
            / section
            / "context-manifest.json"
        )
        context_path.parent.mkdir(parents=True)
        context_path.write_bytes(context_bytes)
        contexts[citation] = context_bytes

        applied_manifest = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "citation": citation,
            "context_manifest_file": str(context_path),
            "context_manifest_sha256": hashlib.sha256(context_bytes).hexdigest(),
        }
        applied_path = (
            rulespec
            / ".axiom"
            / "encoding-manifests"
            / "regulations"
            / "42-cfr"
            / "435"
            / f"{section}.yaml.json"
        )
        applied_path.parent.mkdir(parents=True, exist_ok=True)
        applied_path.write_text(json.dumps(applied_manifest))

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    packaged_target = artifact / "context-manifest.json"
    packaged_inventory = artifact / "apply-manifests.json"
    completed = _run_targeted_inline_package(
        [sys.executable, "-", str(packaged_target), str(packaged_inventory)],
        cwd=tmp_path,
        input=script,
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": target_citation,
                "DEPENDENT_CITATION": dependent_citation,
                "DEPENDENT_REVIEW_FINDING": "Preserve the dependent source.",
                "DEPENDENT_REVIEW_FINDING_PRESENT": "true",
                "PYTHONPATH": str(ROOT / "src"),
                "SECOND_DEPENDENT_CITATION": second_dependent_citation,
                "SECOND_DEPENDENT_REVIEW_FINDING": (
                    "Preserve the second dependent source."
                ),
                "SECOND_DEPENDENT_REVIEW_FINDING_PRESENT": "true",
                "REVIEW_FINDING": "Preserve the target source.",
                "REVIEW_FINDING_PRESENT": "true",
                "RUNNER_TEMP": str(tmp_path),
                "RULESPEC_CHECKOUT": "rulespec-us",
                "RULESPEC_REF": rulespec_ref,
            }
        ),
    )

    if error is not None:
        assert completed.returncode != 0
        assert error in completed.stderr
        return

    assert completed.returncode == 0, completed.stderr
    assert packaged_target.read_bytes() == contexts[target_citation]
    assert (artifact / "dependent-context-manifest.json").read_bytes() == contexts[
        dependent_citation
    ]
    assert (artifact / "dependent-2-context-manifest.json").read_bytes() == contexts[
        second_dependent_citation
    ]


def _retired_apply_frozen_inventory() -> dict[str, object]:
    return {
        "schema": "axiom-encode/retired-apply-inventory/v1",
        "repositories": [
            {
                "repository": "TheAxiomFoundation/rulespec-us",
                "cutoff_commit": "a" * 40,
                "artifacts": [
                    {
                        "path": ".axiom/encoding-manifests/frozen.json",
                        "sha256": "b" * 64,
                        "covered_files": [
                            {"path": "statute/frozen.yaml", "sha256": "c" * 64}
                        ],
                    }
                ],
            }
        ],
    }


def test_supervisor_v4_forwards_frozen_retired_apply_trust(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    active_public, _active_key = _keypair(b"\xab" * 32)
    retired_public, _retired_key = _keypair(b"\xac" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    inventory = _retired_apply_frozen_inventory()
    completed = _invoke(
        signing_supervisor,
        trusted_python_runtime,
        _launcher(tmp_path, trusted_python_runtime),
        _trust_config(
            tmp_path,
            active_public,
            eval_public,
            retired_apply_public_keys=(retired_public,),
            retired_apply_inventory=inventory,
        ),
        [],
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["capabilities"] == []
    assert result["roots"]["apply"] == active_public
    assert result["roots"]["retired_apply_keys"] == [retired_public]
    assert result["retired_apply_inventory"] == inventory


def test_retired_apply_leaf_signer_fails_active_root_challenge(
    signing_supervisor: Path,
    trusted_python_runtime: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    active_public, _active_key = _keypair(b"\xab" * 32)
    retired_public, retired_key = _keypair(b"\xac" * 32)
    eval_public, _eval_key = _keypair(b"\xcd" * 32)
    trust = _trust_config(
        tmp_path,
        active_public,
        eval_public,
        retired_apply_public_keys=(retired_public,),
        retired_apply_inventory=_retired_apply_frozen_inventory(),
    )
    with _signers(retired_key) as descriptors:
        completed = _invoke(
            signing_supervisor,
            trusted_python_runtime,
            _launcher(tmp_path, trusted_python_runtime),
            trust,
            descriptors,
        )
    assert completed.returncode != 0
    assert "External apply signer initialization failed" in completed.stderr
    assert completed.stdout == ""
