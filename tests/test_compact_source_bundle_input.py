"""The compact ``source_bundle_json`` input and its single verified expansion.

GitHub refuses workflow_dispatch inputs over about 65 KB. The signed re-encode
workflow expands the input once (scripts/expand_source_bundle_input.py), before
any credential step, and every consumer reads the expanded file through its
recorded sha256.
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
import tracemalloc
import zlib
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

import scripts.check_candidate_source_pin as pin_mod
import scripts.enforce_attempt_budget as budget_mod
import scripts.expand_source_bundle_input as expand_mod
from axiom_encode import dispatched_source_bundle as dsb
from axiom_encode import retired_source_metadata_workflow as rsm_workflow
from axiom_encode.retired_source_metadata import PLAN_SCHEMA, PLAN_SCHEMAS
from axiom_encode.retired_source_metadata_workflow import (
    EXCLUSIVE_ARRAY_INPUTS,
    EXCLUSIVE_INPUTS,
)
from tests.environment_assertions import hides_environment, unset_variable

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "expand_source_bundle_input.py"
WORKFLOW = ROOT / ".github" / "workflows" / "targeted-signed-reencode.yml"
COMPACT_SCHEMA = expand_mod.COMPACT_SCHEMA
CompactInputError = expand_mod.CompactInputError
RAW = b"RAW_SOURCE_BUNDLE_JSON"
PLAN_V3 = "axiom-encode/retired-source-metadata-migration-plan/v3"
PRIMARY = "us/statutes/26/1.yaml"
EXPAND_STEP = "Expand source bundle input"
FILE_EXPR = "${{ steps.source_bundle_input.outputs.path }}"
SHA_EXPR = "${{ steps.source_bundle_input.outputs.sha256 }}"
DISTINCTIVE = "distinctive-plan-marker-7f3c"
_DEFAULT = object()

LOADER_LINES = (
    'test -r "${ATOMIC_SOURCE_JSON_FILE:?}"',
    "IFS= read -r -d '' ATOMIC_SOURCE_JSON < \"$ATOMIC_SOURCE_JSON_FILE\" || true",
    "test \"$(printf '%s' \"$ATOMIC_SOURCE_JSON\" | sha256sum | cut -d ' ' -f 1)\" \\",
    '  = "${ATOMIC_SOURCE_JSON_SHA256:?}"',
    "export ATOMIC_SOURCE_JSON",
)
LOADER_BLOCK = "\n".join(LOADER_LINES)
PACKAGE_LOADER_LINES = (
    'test -r "${ATOMIC_SOURCE_JSON_FILE:?}"',
    "IFS= read -r -d '' dispatched_input < \"$ATOMIC_SOURCE_JSON_FILE\" || true",
    "test \"$(printf '%s' \"$dispatched_input\" | sha256sum | cut -d ' ' -f 1)\" \\",
    '  = "${ATOMIC_SOURCE_JSON_SHA256:?}"',
)
PACKAGE_LOADER_BLOCK = "\n".join(PACKAGE_LOADER_LINES)
# Steps that may use ATOMIC_SOURCE_JSON without the verified loader, each with a
# reason. None is needed.
LOADER_ALLOWLIST: dict[str, str] = {}
_WORD = re.compile(r"\bATOMIC_SOURCE_JSON\b")


# --------------------------------------------------------------------------
# helpers


def _small_plan(**extra: object) -> dict[str, object]:
    plan: dict[str, object] = {
        "schema_version": PLAN_V3,
        "base_commit": "a" * 40,
        "modules": [PRIMARY],
        "note": DISTINCTIVE,
    }
    plan.update(extra)
    return plan


def _plan_bytes(**extra: object) -> bytes:
    return json.dumps(_small_plan(**extra), indent=2).encode("utf-8") + b"\n"


@lru_cache(maxsize=1)
def _big_plan_bytes() -> bytes:
    """A synthetic v3 plan over 200 KB with long repeated validation messages."""

    operations = []
    index = 0
    while True:
        module = f"us/statutes/26/{index}.yaml"
        finding = {
            "code": "retired-source-metadata-field",
            "path": module,
            "message": (
                f"Module {module} carries retired source metadata values that "
                "the current RuleSpec validator refuses; the waiver transition "
                "records the base and post validation outcome of this operation "
                f"(operation {index}, field source_verification.values)."
            ),
        }
        operations.append(
            {
                "module": module,
                "preimage_sha256": hashlib.sha256(f"pre{index}".encode()).hexdigest(),
                "postimage_sha256": hashlib.sha256(f"post{index}".encode()).hexdigest(),
                "base_validation": {"status": "failed", "findings": [finding] * 3},
                "post_validation": {
                    "status": "passed",
                    "findings": [],
                    "summary": f"{module}: no findings after migration",
                },
            }
        )
        index += 1
        plan = _small_plan(operations=operations)
        text = json.dumps(plan, indent=2, sort_keys=True).encode("utf-8") + b"\n"
        if len(text) > 210_000:
            return text


def _compact_raw(
    expanded: bytes,
    *,
    gz: bytes | None = None,
    sha: object = _DEFAULT,
    b64: object = _DEFAULT,
    schema: object = COMPACT_SCHEMA,
    drop: tuple[str, ...] = (),
    **extra: object,
) -> bytes:
    data = gzip.compress(expanded, compresslevel=9, mtime=0) if gz is None else gz
    payload: dict[str, object] = {
        "schema": schema,
        "sha256": hashlib.sha256(expanded).hexdigest() if sha is _DEFAULT else sha,
        "gzip_base64": (
            base64.b64encode(data).decode("ascii") if b64 is _DEFAULT else b64
        ),
    }
    for key in drop:
        del payload[key]
    payload.update(extra)
    return json.dumps(payload).encode("utf-8")


def _run_main(monkeypatch, out: Path, raw: bytes) -> int:
    monkeypatch.setitem(os.environb, RAW, raw)
    return expand_mod.main(["--out", str(out)])


def _refused(raw: bytes, match: str, tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(CompactInputError, match=match):
        expand_mod.expand(raw)
    out = tmp_path / "expanded.json"
    assert _run_main(monkeypatch, out, raw) == 1
    assert not out.exists() and not out.is_symlink()


def _expanded_text(raw: bytes, tmp_path: Path, monkeypatch) -> bytes:
    out = tmp_path / "expanded.json"
    assert _run_main(monkeypatch, out, raw) == 0
    return out.read_bytes()


# --------------------------------------------------------------------------
# 1. plain path is byte identical

PLAIN_INPUTS = {
    "empty": b"",
    "empty-array": b"[]",
    "padded-array": b" [] \n",
    "non-json": b"this is { not json",
    "json-array": json.dumps([{"citation": "26 USC 1"}, {"x": [1, 2]}]).encode(),
    "plain-v3-plan": _plan_bytes(),
    "promotion": json.dumps(
        {"schema": "axiom-encode/reviewed-pr-promotion/v1", "rulespec_pr": 7}
    ).encode(),
    "non-ascii": "Größe – ½ € 東京 \n\n".encode(),
    "plain-60kb": json.dumps(
        _small_plan(padding=["x" * 100 + str(i) for i in range(580)])
    ).encode(),
}


@pytest.mark.parametrize("raw", PLAIN_INPUTS.values(), ids=PLAIN_INPUTS.keys())
def test_plain_input_is_byte_identical(raw: bytes, tmp_path: Path, monkeypatch):
    assert expand_mod.expand(raw) == raw
    assert _expanded_text(raw, tmp_path, monkeypatch) == raw


def test_plain_60kb_input_is_about_60kb() -> None:
    assert 55_000 < len(PLAIN_INPUTS["plain-60kb"]) < 65_000


def test_main_subprocess_with_env_bytes_writes_exact_bytes(tmp_path: Path) -> None:
    raw = ' leading\n{"k": "Größe"}\n\n'.encode()
    out = tmp_path / "expanded.json"
    completed = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--out", str(out)],
        env={b"PATH": os.environb.get(b"PATH", b"/usr/bin:/bin"), RAW: raw},
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert out.read_bytes() == raw
    assert hashlib.sha256(raw).hexdigest().encode() in completed.stdout


def test_main_refuses_without_raw_variable(tmp_path: Path, monkeypatch) -> None:
    if RAW.decode() in os.environ:
        unset_variable(monkeypatch, RAW.decode())
    out = tmp_path / "expanded.json"
    assert expand_mod.main(["--out", str(out)]) == 1
    assert not out.exists()


# --------------------------------------------------------------------------
# 2. compact round trip


def test_compact_round_trip_of_large_plan(tmp_path: Path, monkeypatch) -> None:
    plan = _big_plan_bytes()
    assert len(plan) > 200_000
    text = expand_mod.compact(plan)
    assert len(text.encode("utf-8")) < 60_000
    assert expand_mod.expand(text.encode("utf-8")) == plan
    assert _expanded_text(text.encode("utf-8"), tmp_path, monkeypatch) == plan


def test_compact_cli_prints_round_tripping_text(tmp_path: Path, capsys) -> None:
    source = tmp_path / "plan.json"
    source.write_bytes(_big_plan_bytes())
    assert expand_mod.main(["compact", str(source)]) == 0
    text = capsys.readouterr().out
    assert expand_mod.expand(text.encode("utf-8")) == _big_plan_bytes()


def test_expansion_exactly_at_cap_is_accepted(monkeypatch) -> None:
    plan = _plan_bytes()
    monkeypatch.setattr(expand_mod, "MAX_EXPANDED_BYTES", len(plan))
    assert expand_mod.expand(_compact_raw(plan)) == plan


# --------------------------------------------------------------------------
# 3. known-bad compact inputs


def test_refuses_sha256_mismatch(tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), sha=hashlib.sha256(b"other").hexdigest())
    _refused(raw, "sha256 differs", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "sha",
    [
        hashlib.sha256(_plan_bytes()).hexdigest().upper(),
        hashlib.sha256(_plan_bytes()).hexdigest()[:63],
        hashlib.sha256(_plan_bytes()).hexdigest() + "0",
        hashlib.sha256(_plan_bytes()).hexdigest() + "\n",
        "",
        123,
        None,
    ],
    ids=["uppercase", "short", "long", "newline", "empty", "int", "null"],
)
def test_refuses_malformed_sha256(sha, tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), sha=sha)
    _refused(raw, "sha256 must be lowercase hex", tmp_path, monkeypatch)


@pytest.mark.parametrize("key", ["schema", "sha256", "gzip_base64"])
def test_refuses_missing_key(key: str, tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), drop=(key,))
    if key == "schema":
        # Without its schema key the object names the compact schema nowhere
        # as its schema value.
        raw = json.dumps({**json.loads(raw), "label": COMPACT_SCHEMA}).encode()
        _refused(raw, "outside an exact compact object", tmp_path, monkeypatch)
    else:
        _refused(raw, "must contain exactly", tmp_path, monkeypatch)


def test_refuses_extra_key(tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), comment="extra")
    _refused(raw, "must contain exactly", tmp_path, monkeypatch)


def test_refuses_repeated_key(tmp_path: Path, monkeypatch) -> None:
    good = json.loads(_compact_raw(_plan_bytes()))
    raw = (
        '{"schema": %s, "sha256": %s, "sha256": %s, "gzip_base64": %s}'
        % (
            json.dumps(good["schema"]),
            json.dumps("0" * 64),
            json.dumps(good["sha256"]),
            json.dumps(good["gzip_base64"]),
        )
    ).encode()
    _refused(raw, "repeats a key", tmp_path, monkeypatch)


def test_refuses_deeply_nested_expansion_without_traceback(
    tmp_path: Path, monkeypatch
) -> None:
    expanded = b"[" * 200000 + b"]" * 200000
    raw = _compact_raw(expanded)
    _refused(raw, "not UTF-8 JSON", tmp_path, monkeypatch)


def test_refuses_deep_nesting_without_traceback(tmp_path: Path, monkeypatch) -> None:
    raw = ("[" * 200000 + json.dumps(COMPACT_SCHEMA) + "]" * 200000).encode()
    _refused(raw, "nested too deeply", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "schema",
    [COMPACT_SCHEMA + "-extra", " " + COMPACT_SCHEMA, [COMPACT_SCHEMA]],
    ids=["suffix", "prefix-space", "list"],
)
def test_refuses_wrong_schema_value(schema, tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), schema=schema)
    _refused(raw, "outside an exact compact object", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "schema",
    [
        "axiom-encode/compressed-source-bundle/v2",
        "axiom-encode/compressed-source-bundle/",
    ],
    ids=["v2", "no-version"],
)
def test_refuses_other_compact_schema_versions(
    schema, tmp_path: Path, monkeypatch
) -> None:
    # Another version of the compact family must not pass through as plain.
    raw = _compact_raw(_plan_bytes(), schema=schema)
    _refused(raw, "outside an exact compact object", tmp_path, monkeypatch)


def _gzip_with_padding() -> tuple[bytes, bytes]:
    """A plan and its gzip whose length is not a multiple of three."""

    for spaces in range(8):
        plan = _plan_bytes() + b" " * spaces
        data = gzip.compress(plan, compresslevel=9, mtime=0)
        if len(data) % 3:
            return plan, data
    raise AssertionError("no padded gzip length found")


def _nonzero_trailing_bits() -> str:
    _, data = _gzip_with_padding()
    canonical = base64.b64encode(data).decode("ascii")
    stripped = canonical.rstrip("=")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    last = alphabet[alphabet.index(stripped[-1]) ^ 1]
    altered = stripped[:-1] + last + canonical[len(stripped) :]
    assert altered != canonical
    assert base64.b64decode(altered, validate=True) == data
    return altered


def _base64_variant(kind: str) -> object:
    _, data = _gzip_with_padding()
    canonical = base64.b64encode(data).decode("ascii")
    if kind == "missing-padding":
        return canonical.rstrip("=")
    if kind == "embedded-newline":
        return canonical[:40] + "\n" + canonical[40:]
    if kind == "urlsafe":
        return base64.urlsafe_b64encode(data).decode("ascii")
    if kind == "trailing-whitespace":
        return canonical + " "
    if kind == "non-ascii":
        return canonical[:10] + "é" + canonical[10:]
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "missing-padding",
        "embedded-newline",
        "urlsafe",
        "trailing-whitespace",
        "non-ascii",
    ],
)
def test_refuses_malformed_base64(kind: str, tmp_path: Path, monkeypatch) -> None:
    plan, data = _gzip_with_padding()
    if kind == "urlsafe" and base64.urlsafe_b64encode(data) == base64.b64encode(data):
        pytest.skip("the gzip bytes encode without + or /")
    raw = _compact_raw(plan, gz=data, b64=_base64_variant(kind))
    _refused(raw, "base64 is malformed", tmp_path, monkeypatch)


def test_refuses_base64_with_nonzero_trailing_bits(tmp_path: Path, monkeypatch) -> None:
    plan, data = _gzip_with_padding()
    raw = _compact_raw(plan, gz=data, b64=_nonzero_trailing_bits())
    _refused(raw, "base64 is not canonical", tmp_path, monkeypatch)


@pytest.mark.parametrize("b64", ["", 7, None], ids=["empty", "int", "null"])
def test_refuses_non_string_or_empty_base64(b64, tmp_path: Path, monkeypatch):
    raw = _compact_raw(_plan_bytes(), b64=b64)
    _refused(raw, "gzip_base64 must be a string", tmp_path, monkeypatch)


def test_refuses_data_that_is_not_gzip(tmp_path: Path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), gz=b"this is not a gzip stream at all")
    _refused(raw, "is not gzip", tmp_path, monkeypatch)


@pytest.mark.parametrize("cut", [4, 8, 40], ids=["crc", "trailer", "mid-stream"])
def test_refuses_truncated_gzip(cut: int, tmp_path: Path, monkeypatch) -> None:
    plan = _plan_bytes()
    data = gzip.compress(plan, mtime=0)
    raw = _compact_raw(plan, gz=data[:-cut])
    _refused(raw, "gzip stream is incomplete", tmp_path, monkeypatch)


def test_refuses_trailing_bytes_after_gzip(tmp_path: Path, monkeypatch) -> None:
    plan = _plan_bytes()
    raw = _compact_raw(plan, gz=gzip.compress(plan, mtime=0) + b"trailing")
    _refused(raw, "data after its single gzip member", tmp_path, monkeypatch)


def test_refuses_second_gzip_member(tmp_path: Path, monkeypatch) -> None:
    plan = _plan_bytes()
    member = gzip.compress(plan, mtime=0)
    # gzip.decompress would accept the concatenation as one stream.
    assert gzip.decompress(member + member) == plan + plan
    raw = _compact_raw(plan, gz=member + member)
    _refused(raw, "data after its single gzip member", tmp_path, monkeypatch)


def test_refuses_expansion_one_byte_over_cap(tmp_path: Path, monkeypatch) -> None:
    plan = _plan_bytes()
    monkeypatch.setattr(expand_mod, "MAX_EXPANDED_BYTES", len(plan) - 1)
    _refused(_compact_raw(plan), "expands past", tmp_path, monkeypatch)


def test_refuses_decompression_bomb_at_real_cap(tmp_path: Path, monkeypatch):
    zeros = b"\0" * (expand_mod.MAX_EXPANDED_BYTES + 1)
    data = gzip.compress(zeros, mtime=0)
    assert len(data) < 64 * 1024
    raw = _compact_raw(zeros, gz=data)
    _refused(raw, "expands past", tmp_path, monkeypatch)


def _streamed_zero_bomb(size: int) -> bytes:
    compressor = zlib.compressobj(9, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
    chunk = b"\0" * (1 << 20)
    parts = [compressor.compress(chunk) for _ in range(size // len(chunk))]
    parts.append(compressor.flush())
    return b"".join(parts)


def test_decompression_bomb_stops_near_cap(tmp_path: Path, monkeypatch) -> None:
    cap = 64 * 1024
    monkeypatch.setattr(expand_mod, "MAX_EXPANDED_BYTES", cap)
    data = _streamed_zero_bomb(64 << 20)  # 64 MiB of zeros
    raw = _compact_raw(b"\0", gz=data)
    tracemalloc.start()
    try:
        with pytest.raises(CompactInputError, match="expands past"):
            expand_mod.expand(raw)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 * len(raw) + 8 * cap + (1 << 20)
    out = tmp_path / "expanded.json"
    assert _run_main(monkeypatch, out, raw) == 1
    assert not out.exists()


def test_refuses_expanded_bytes_that_are_not_utf8(tmp_path: Path, monkeypatch):
    expanded = b'{"schema_version": "' + PLAN_V3.encode() + b'", "x": "\xff\xfe"}'
    _refused(_compact_raw(expanded), "not UTF-8 JSON", tmp_path, monkeypatch)


def test_refuses_expanded_bytes_that_are_not_json(tmp_path: Path, monkeypatch):
    expanded = b'{"schema_version": "' + PLAN_V3.encode() + b'", '
    _refused(_compact_raw(expanded), "not UTF-8 JSON", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "expanded",
    [b"[]", b'"text"', b"null", json.dumps([_small_plan()]).encode()],
    ids=["array", "string", "null", "array-of-plan"],
)
def test_refuses_expanded_json_that_is_not_object(expanded, tmp_path, monkeypatch):
    _refused(_compact_raw(expanded), "migration plan", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "expanded",
    [
        json.dumps(
            {"schema": "axiom-encode/reviewed-pr-promotion/v1", "rulespec_pr": 7}
        ).encode(),
        json.dumps(
            {"schema": "axiom-encode/reviewed-repair-transaction/v1", "x": 1}
        ).encode(),
        json.dumps(
            _small_plan(
                schema_version="axiom-encode/retired-source-metadata-migration-plan/v4"
            )
        ).encode(),
        json.dumps({"modules": [PRIMARY]}).encode(),
    ],
    ids=["promotion", "reviewed-repair", "plan-v4", "no-schema"],
)
def test_refuses_expanded_object_that_is_not_a_plan(expanded, tmp_path, monkeypatch):
    _refused(_compact_raw(expanded), "migration plan", tmp_path, monkeypatch)


def test_refuses_compact_form_nested_in_compact_form(tmp_path, monkeypatch) -> None:
    inner = expand_mod.compact(_plan_bytes()).encode("utf-8")
    assert expand_mod.expand(inner) == _plan_bytes()
    _refused(_compact_raw(inner), "migration plan", tmp_path, monkeypatch)


def _both_forms(kind: str) -> bytes:
    compact_text = expand_mod.compact(_plan_bytes())
    compact_object = json.loads(compact_text)
    if kind == "plan-with-compact-string":
        return json.dumps(_small_plan(carried=compact_text)).encode()
    if kind == "plan-with-compact-object":
        return json.dumps(_small_plan(carried=compact_object)).encode()
    if kind == "array-wrapper":
        return json.dumps([compact_object]).encode()
    if kind == "object-wrapper":
        return json.dumps({"source_bundle": compact_object}).encode()
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "plan-with-compact-string",
        "plan-with-compact-object",
        "array-wrapper",
        "object-wrapper",
    ],
)
def test_refuses_both_forms_in_one_input(kind: str, tmp_path, monkeypatch) -> None:
    _refused(
        _both_forms(kind), "outside an exact compact object", tmp_path, monkeypatch
    )


def test_refuses_compact_object_carrying_plan_keys(tmp_path, monkeypatch) -> None:
    raw = _compact_raw(_plan_bytes(), schema_version=PLAN_V3, base_commit="a" * 40)
    _refused(raw, "must contain exactly", tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "raw",
    [
        f"see {COMPACT_SCHEMA} for details".encode(),
        (expand_mod.compact(_plan_bytes()) + "\n}").encode(),
        expand_mod.compact(_plan_bytes()).encode()[:-1],
    ],
    ids=["prose", "trailing-brace", "truncated-json"],
)
def test_refuses_compact_schema_in_non_json_text(raw, tmp_path, monkeypatch) -> None:
    _refused(raw, "is not JSON", tmp_path, monkeypatch)


# --------------------------------------------------------------------------
# 4. schema set stays in step with the plan module


def test_migration_plan_schemas_match_plan_module() -> None:
    assert expand_mod.MIGRATION_PLAN_SCHEMAS == set(PLAN_SCHEMAS)
    assert PLAN_SCHEMA in expand_mod.MIGRATION_PLAN_SCHEMAS


# --------------------------------------------------------------------------
# 5. main(): output file discipline and silence


def test_main_refuses_existing_output(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "expanded.json"
    out.write_bytes(b"old")
    assert _run_main(monkeypatch, out, _plan_bytes()) == 1
    assert out.read_bytes() == b"old"


@pytest.mark.parametrize("dangling", [True, False], ids=["dangling", "existing"])
def test_main_refuses_symlink_output(dangling: bool, tmp_path, monkeypatch) -> None:
    target = tmp_path / "target.json"
    if not dangling:
        target.write_bytes(b"old")
    out = tmp_path / "expanded.json"
    out.symlink_to(target)
    assert _run_main(monkeypatch, out, _plan_bytes()) == 1
    assert out.is_symlink()
    if dangling:
        assert not target.exists()
    else:
        assert target.read_bytes() == b"old"


@pytest.mark.parametrize("dangling", [True, False], ids=["symlink", "file"])
def test_main_open_is_exclusive_even_if_check_races(
    dangling: bool, tmp_path: Path, monkeypatch
) -> None:
    # Simulate the output appearing between the existence check and the open.
    out = tmp_path / "expanded.json"
    target = tmp_path / "target.json"
    if dangling:
        out.symlink_to(target)
    else:
        out.write_bytes(b"old")
    monkeypatch.setattr(expand_mod.Path, "exists", lambda self: False)
    monkeypatch.setattr(expand_mod.Path, "is_symlink", lambda self: False)
    monkeypatch.setitem(os.environb, RAW, _plan_bytes())
    with pytest.raises(FileExistsError):
        expand_mod.main(["--out", str(out)])
    monkeypatch.undo()
    if dangling:
        assert not target.exists()
    else:
        assert out.read_bytes() == b"old"


def test_main_output_is_read_only(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "expanded.json"
    raw = expand_mod.compact(_plan_bytes()).encode("utf-8")
    assert _run_main(monkeypatch, out, raw) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o444


@pytest.mark.parametrize("variant", ["accepted", "sha-mismatch", "nested", "plain"])
def test_main_never_prints_payload(variant: str, tmp_path, monkeypatch, capsys):
    plan = _big_plan_bytes()
    compact_text = expand_mod.compact(plan)
    encoded = json.loads(compact_text)["gzip_base64"]
    raw = {
        "accepted": compact_text.encode(),
        "sha-mismatch": _compact_raw(plan, sha="0" * 64),
        "nested": _compact_raw(compact_text.encode()),
        "plain": plan,
    }[variant]
    if variant == "nested":
        encoded = json.loads(raw)["gzip_base64"]
    _run_main(monkeypatch, tmp_path / "expanded.json", raw)
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert output
    assert encoded not in output
    assert encoded[:32] not in output
    assert DISTINCTIVE not in output
    assert "us/statutes/26/" not in output


# --------------------------------------------------------------------------
# 6. the three readers of the expanded file


@hides_environment
def _src_reader(env):
    return dsb.read_dispatched_source_bundle(env)


READERS = [
    pytest.param(
        _src_reader, "ATOMIC_SOURCE_JSON", None, id="dispatched_source_bundle"
    ),
    pytest.param(
        budget_mod.dispatched_source_bundle,
        "SOURCE_BUNDLE_JSON",
        "",
        id="enforce_attempt_budget",
    ),
    pytest.param(
        pin_mod.dispatched_source_bundle,
        "SOURCE_BUNDLE_JSON",
        "",
        id="check_candidate_source_pin",
    ),
]
READER_TEXT = ' [{"x": "Größe"}]\n\n'


def _reader_file(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "source-bundle-input.json"
    path.write_bytes(READER_TEXT.encode("utf-8"))
    return path, hashlib.sha256(READER_TEXT.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("reader, legacy, default", READERS)
def test_reader_returns_verified_file_text(reader, legacy, default, tmp_path):
    path, digest = _reader_file(tmp_path)
    env = {
        "ATOMIC_SOURCE_JSON_FILE": str(path),
        "ATOMIC_SOURCE_JSON_SHA256": digest,
        legacy: "legacy-must-be-ignored",
    }
    assert reader(env) == READER_TEXT


@pytest.mark.parametrize("reader, legacy, default", READERS)
def test_reader_refuses_wrong_sha256(reader, legacy, default, tmp_path) -> None:
    path, _ = _reader_file(tmp_path)
    env = {
        "ATOMIC_SOURCE_JSON_FILE": str(path),
        "ATOMIC_SOURCE_JSON_SHA256": hashlib.sha256(b"other").hexdigest(),
        legacy: READER_TEXT,
    }
    with pytest.raises(ValueError, match="differs"):
        reader(env)


@pytest.mark.parametrize("reader, legacy, default", READERS)
@pytest.mark.parametrize(
    "sha", [None, "", "upper", "short", "nonhex"], ids=lambda value: str(value)
)
def test_reader_refuses_missing_or_malformed_sha256(
    reader, legacy, default, sha, tmp_path
) -> None:
    path, digest = _reader_file(tmp_path)
    env = {"ATOMIC_SOURCE_JSON_FILE": str(path), legacy: READER_TEXT}
    if sha is not None:
        env["ATOMIC_SOURCE_JSON_SHA256"] = {
            "": "",
            "upper": digest.upper(),
            "short": digest[:-1],
            "nonhex": "g" * 64,
        }[sha]
    with pytest.raises(ValueError, match="missing or malformed"):
        reader(env)


@pytest.mark.parametrize("reader, legacy, default", READERS)
def test_reader_without_file_falls_back_to_legacy(reader, legacy, default) -> None:
    assert reader({legacy: READER_TEXT}) == READER_TEXT
    assert reader({"ATOMIC_SOURCE_JSON_FILE": "", legacy: "[]"}) == "[]"
    assert reader({}) == default


@pytest.mark.parametrize("reader, legacy, default", READERS)
def test_reader_refuses_sha256_without_file(reader, legacy, default, tmp_path):
    # The workflow always sets both variables; a sha256 without its file must
    # not fall back to the legacy variable.
    _, digest = _reader_file(tmp_path)
    for path in ("", None):
        env = {"ATOMIC_SOURCE_JSON_SHA256": digest, legacy: READER_TEXT}
        if path is not None:
            env["ATOMIC_SOURCE_JSON_FILE"] = path
        with pytest.raises(ValueError, match="set without its file"):
            reader(env)


def test_src_reader_keyword_fallbacks() -> None:
    assert dsb.read_dispatched_source_bundle({}, default="[]") == "[]"
    assert (
        dsb.read_dispatched_source_bundle({"OTHER": "x"}, legacy_variable="OTHER")
        == "x"
    )


# --------------------------------------------------------------------------
# 7. resolve-request --input-file


def _resolve(monkeypatch, capsys, *args: str) -> str:
    for name in (*EXCLUSIVE_INPUTS, *EXCLUSIVE_ARRAY_INPUTS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_retired_source_metadata.py", "resolve-request", *args],
    )
    rsm_workflow.main()
    return capsys.readouterr().out


def _resolver_plan() -> dict[str, object]:
    return {
        "schema_version": PLAN_SCHEMA,
        "base_commit": "a" * 40,
        "modules": [PRIMARY],
    }


def test_resolve_request_input_file_matches_positional(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    text = json.dumps(_resolver_plan())
    path = tmp_path / "input.json"
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    positional = _resolve(monkeypatch, capsys, text, "--base-ref", "a" * 40)
    from_file = _resolve(
        monkeypatch,
        capsys,
        "--input-file",
        str(path),
        "--input-sha256",
        digest,
        "--base-ref",
        "a" * 40,
    )
    assert from_file == positional
    assert json.loads(from_file) == _resolver_plan()


@pytest.mark.parametrize("sha", ["wrong", "missing", "upper"])
def test_resolve_request_input_file_refuses_bad_sha(
    sha: str, tmp_path: Path, monkeypatch, capsys
) -> None:
    text = json.dumps(_resolver_plan())
    path = tmp_path / "input.json"
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    args = ["--input-file", str(path), "--base-ref", "a" * 40]
    if sha == "wrong":
        args += ["--input-sha256", hashlib.sha256(b"other").hexdigest()]
    elif sha == "upper":
        args += ["--input-sha256", digest.upper()]
    with pytest.raises(SystemExit) as raised:
        _resolve(monkeypatch, capsys, *args)
    assert "refused" in str(raised.value.code)
    assert capsys.readouterr().out == ""


def test_resolve_request_empty_input_file_means_empty_array(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    path = tmp_path / "input.json"
    path.write_bytes(b"")
    digest = hashlib.sha256(b"").hexdigest()
    out = _resolve(
        monkeypatch,
        capsys,
        "--input-file",
        str(path),
        "--input-sha256",
        digest,
        "--base-ref",
        "a" * 40,
    )
    assert out == ""


def test_resolve_request_missing_input_file_refuses(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    with pytest.raises(SystemExit) as raised:
        _resolve(
            monkeypatch,
            capsys,
            "--input-file",
            str(tmp_path / "absent.json"),
            "--input-sha256",
            hashlib.sha256(b"").hexdigest(),
            "--base-ref",
            "a" * 40,
        )
    assert "refused" in str(raised.value.code)


def test_resolve_request_sha_without_file_refuses(monkeypatch, capsys) -> None:
    text = json.dumps(_resolver_plan())
    with pytest.raises(SystemExit) as raised:
        _resolve(
            monkeypatch,
            capsys,
            text,
            "--input-sha256",
            hashlib.sha256(text.encode()).hexdigest(),
            "--base-ref",
            "a" * 40,
        )
    assert "needs --input-file" in str(raised.value.code)
    assert capsys.readouterr().out == ""


def test_resolve_request_refuses_both_sources(tmp_path, monkeypatch, capsys) -> None:
    text = json.dumps(_resolver_plan())
    path = tmp_path / "input.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as raised:
        _resolve(
            monkeypatch,
            capsys,
            text,
            "--input-file",
            str(path),
            "--input-sha256",
            hashlib.sha256(text.encode()).hexdigest(),
            "--base-ref",
            "a" * 40,
        )
    assert raised.value.code == 2


# --------------------------------------------------------------------------
# 8. workflow structure


@lru_cache(maxsize=1)
def _workflow_text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _workflow() -> dict:
    return yaml.safe_load(_workflow_text())


def _all_steps():
    for job_name, job in _workflow()["jobs"].items():
        for index, step in enumerate(job.get("steps") or []):
            yield job_name, index, step


def _expand_index(job_name: str) -> int:
    steps = _workflow()["jobs"][job_name]["steps"]
    matches = [i for i, step in enumerate(steps) if step.get("name") == EXPAND_STEP]
    assert len(matches) == 1, job_name
    return matches[0]


def _encode_step(name: str) -> dict:
    matches = [
        s for s in _workflow()["jobs"]["encode"]["steps"] if s.get("name") == name
    ]
    assert len(matches) == 1, name
    return matches[0]


def test_workflow_raw_input_reaches_only_the_expansion_steps() -> None:
    assert True in _workflow()  # "on" parses as True
    assert "source_bundle_json" in _workflow()[True]["workflow_dispatch"]["inputs"]
    assert _workflow_text().count("inputs.source_bundle_json") == 3
    holders = [
        (job_name, step.get("name"), key)
        for job_name, _, step in _all_steps()
        for key, value in (step.get("env") or {}).items()
        if "inputs.source_bundle_json" in str(value)
    ]
    assert sorted(holders) == [
        ("attempt_budget", EXPAND_STEP, "RAW_SOURCE_BUNDLE_JSON"),
        ("candidate_validation", EXPAND_STEP, "RAW_SOURCE_BUNDLE_JSON"),
        ("encode", EXPAND_STEP, "RAW_SOURCE_BUNDLE_JSON"),
    ]
    for job_name in ("attempt_budget", "candidate_validation", "encode"):
        step = _workflow()["jobs"][job_name]["steps"][_expand_index(job_name)]
        assert step["env"] == {
            "RAW_SOURCE_BUNDLE_JSON": "${{ inputs.source_bundle_json }}"
        }
        assert step["id"] == "source_bundle_input"


# Steps that see the raw dispatch inputs another way (all inputs as one
# value, or the event file). Each ignores a compact input, which is only ever
# a migration plan, so the file readers stay the one source of the bundle.
RAW_INPUT_READERS = {
    ("dispatch_record", "Write dispatch record"): "records the inputs as sent",
    ("encode", "Preflight live reviewed PR promotion"): (
        "a migration plan is not a promotion request"
    ),
    ("encode", "Decide the review record switch"): (
        "a migration plan is not a promotion request"
    ),
    ("encode", "Read candidate review records"): (
        "a migration plan is not a promotion request"
    ),
    ("encode", "Validate producer guidance transport mode"): (
        "guidance needs review_finding, which a migration refuses"
    ),
    ("encode", "Package exact generated changes"): "runs only for non-migration lanes",
}


def test_workflow_lists_every_other_raw_input_reader() -> None:
    readers = set()
    for job_name, _, step in _all_steps():
        text = json.dumps(step)
        if any(
            needle in text
            for needle in (
                "toJSON(inputs)",
                "GITHUB_EVENT_PATH",
                "github.event.inputs",
                "inputs[",
                "inputs.get(",
            )
        ):
            readers.add((job_name, step.get("name")))
    assert readers == set(RAW_INPUT_READERS)


def test_failure_diagnostics_record_the_verified_input(tmp_path) -> None:
    step = next(
        step
        for _, _, step in _all_steps()
        if step.get("name") == "Package failed re-encode diagnostics"
    )
    run = step["run"]
    assert '"atomic_source_input": dispatched_source_input(),' in run
    body = run[run.index("def dispatched_source_input():") :]
    body = body[: body.index("def recorded_repair_selection():")]
    assert "read_bytes()" in body and "read_text" not in body
    assert "hashlib.sha256(data).hexdigest() != expected" in body
    namespace = {"hashlib": hashlib, "os": os, "Path": Path}
    exec(textwrap.dedent(body), namespace)  # noqa: S102 - the step's own code
    read = namespace["dispatched_source_input"]
    tmp = tmp_path
    data = '{"a":"\u00e9"}\r\n\n '.encode()
    (tmp / "in.json").write_bytes(data)
    good = {
        "ATOMIC_SOURCE_JSON_FILE": str(tmp / "in.json"),
        "ATOMIC_SOURCE_JSON_SHA256": hashlib.sha256(data).hexdigest(),
    }
    with _patched_environ(good):
        assert read().encode() == data
    with _patched_environ({**good, "ATOMIC_SOURCE_JSON_SHA256": "0" * 64}):
        with pytest.raises(SystemExit, match="differs"):
            read()
    with _patched_environ({"ATOMIC_SOURCE_JSON_FILE": ""}):
        assert read() == "[]"
    with _patched_environ({**good, "ATOMIC_SOURCE_JSON_FILE": str(tmp / "no")}):
        assert read() == "[]"


@contextlib.contextmanager
def _patched_environ(values: dict[str, str]):
    saved = dict(os.environ)
    os.environ.pop("ATOMIC_SOURCE_JSON_FILE", None)
    os.environ.pop("ATOMIC_SOURCE_JSON_SHA256", None)
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_workflow_has_no_raw_source_variables() -> None:
    forbidden = {"ATOMIC_SOURCE_JSON", "SOURCE_BUNDLE_JSON"}
    assert not forbidden & set(_workflow().get("env") or {})
    for job_name, job in _workflow()["jobs"].items():
        assert not forbidden & set(job.get("env") or {}), job_name
    for job_name, _, step in _all_steps():
        assert not forbidden & set(step.get("env") or {}), (job_name, step.get("name"))


@pytest.mark.parametrize(
    "job_name", ["attempt_budget", "candidate_validation", "encode"]
)
def test_expansion_runs_before_any_credential(job_name: str) -> None:
    steps = _workflow()["jobs"][job_name]["steps"]
    index = _expand_index(job_name)
    # attempt_budget: right after the checkout. encode: right after the
    # versioned encoder commit is selected, so the selected commit's script
    # runs (never the head's), which itself follows the checkout.
    before = index - 1
    if job_name == "encode":
        assert steps[before]["name"] == "Select the versioned encoder commit"
        before -= 1
    elif job_name == "candidate_validation":
        assert steps[before]["name"] == "Check out the encoder commit that will sign"
        before -= 1
    checkout = steps[before]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["path"] == "axiom-encode"
    assert checkout["with"]["persist-credentials"] is False
    credential = [
        i
        for i, step in enumerate(steps)
        if "secrets." in json.dumps(step)
        or "create-github-app-token" in json.dumps(step)
    ]
    assert credential and index < credential[0]
    own = json.dumps(steps[index])
    for needle in ("secrets.", "github.token", "GH_TOKEN", "create-github-app-token"):
        assert needle not in own
    job = _workflow()["jobs"][job_name]
    assert "secrets." not in json.dumps(job.get("env") or {})
    assert "secrets." not in json.dumps(_workflow().get("env") or {})
    run = steps[index]["run"]
    assert 'python3 -I "$GITHUB_WORKSPACE/axiom-encode/scripts/' in run
    assert "expand_source_bundle_input.py" in run
    assert run.lstrip().startswith("set -euo pipefail")


def test_inputs_reach_scripts_only_through_env() -> None:
    patterns = (
        re.compile(r"\$\{\{\s*inputs\.source_bundle_json"),
        re.compile(r"\$\{\{\s*steps\.source_bundle_input\.outputs"),
    )
    for job_name, _, step in _all_steps():
        texts = [step.get("run") or "", json.dumps(step.get("with") or {})]
        for text in texts:
            for pattern in patterns:
                assert not pattern.search(text), (job_name, step.get("name"))
    consumers = [
        step
        for _, _, step in _all_steps()
        if "ATOMIC_SOURCE_JSON_FILE" in (step.get("env") or {})
    ]
    assert _workflow_text().count("steps.source_bundle_input.outputs") == 2 * len(
        consumers
    )


def test_shell_uses_of_atomic_source_json_load_verified_file() -> None:
    checked = []
    for job_name, _, step in _all_steps():
        run = step.get("run") or ""
        if not _WORD.search(run):
            continue
        name = step.get("name")
        if name in LOADER_ALLOWLIST:
            continue
        start = run.find(LOADER_BLOCK)
        assert start >= 0, (job_name, name)
        end = start + len(LOADER_BLOCK)
        assert run.find("set -euo pipefail") < start, (job_name, name)
        first_outside = [
            m.start() for m in _WORD.finditer(run) if not start <= m.start() < end
        ]
        assert all(position >= end for position in first_outside), (job_name, name)
        env = step.get("env") or {}
        assert env.get("ATOMIC_SOURCE_JSON_FILE") == FILE_EXPR, (job_name, name)
        checked.append(name)
    assert len(checked) >= 7
    assert LOADER_ALLOWLIST == {}


def test_every_file_consumer_has_exact_sha_expression() -> None:
    seen = 0
    for job_name, index, step in _all_steps():
        env = step.get("env") or {}
        if not {"ATOMIC_SOURCE_JSON_FILE", "ATOMIC_SOURCE_JSON_SHA256"} & set(env):
            continue
        seen += 1
        assert env.get("ATOMIC_SOURCE_JSON_FILE") == FILE_EXPR, step.get("name")
        assert env.get("ATOMIC_SOURCE_JSON_SHA256") == SHA_EXPR, step.get("name")
        assert index > _expand_index(job_name), step.get("name")
    assert seen >= 15


def test_migration_resolver_and_packaging_read_verified_file() -> None:
    resolver = _encode_step("Resolve retired source metadata migration request")
    run = resolver["run"]
    assert 'resolve-request --input-file "$ATOMIC_SOURCE_JSON_FILE"' in run
    assert '--input-sha256 "$ATOMIC_SOURCE_JSON_SHA256"' in run
    package = _encode_step("Package retired source metadata migration changes")
    run = package["run"]
    assert PACKAGE_LOADER_BLOCK in run
    assert run.find(PACKAGE_LOADER_BLOCK) < run.find(
        'printf \'%s\\n\' "$dispatched_input" > "$dispatched_plan"'
    )
    assert '--request "$dispatched_plan"' in run


# --------------------------------------------------------------------------
# 9. the shell loader


def _loader_text() -> str:
    run = _encode_step("Resolve trusted prior-run repair candidate")["run"]
    start = run.index(LOADER_LINES[0])
    end = run.index(LOADER_LINES[-1], start) + len(LOADER_LINES[-1])
    return run[start:end]


def _package_loader_text() -> str:
    run = _encode_step("Package retired source metadata migration changes")["run"]
    start = run.index(PACKAGE_LOADER_LINES[0])
    end = run.index(PACKAGE_LOADER_LINES[-1], start) + len(PACKAGE_LOADER_LINES[-1])
    return run[start:end]


LOADER_CONTENT = '  leading spaces\n{"k": "Größe – 東京"}\\n backslash\n\n\n'


def _run_loader(script: str, env_extra: dict[str, str], tmp_path: Path):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin:/sbin"), **env_extra}
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        check=False,
        cwd=tmp_path,
    )


needs_sha256sum = pytest.mark.skipif(
    shutil.which("sha256sum") is None, reason="sha256sum is not installed"
)


def _loader_inputs(tmp_path: Path) -> tuple[Path, str, Path]:
    source = tmp_path / "source-bundle-input.json"
    source.write_bytes(LOADER_CONTENT.encode("utf-8"))
    return (
        source,
        hashlib.sha256(LOADER_CONTENT.encode("utf-8")).hexdigest(),
        tmp_path / "loaded.bin",
    )


@needs_sha256sum
def test_loader_reads_exact_bytes(tmp_path: Path) -> None:
    source, digest, out = _loader_inputs(tmp_path)
    script = (
        _loader_text()
        + '\nprintf \'%s\' "$ATOMIC_SOURCE_JSON" > "$OUT"'
        + '\nbash -c \'printf %s "$ATOMIC_SOURCE_JSON"\' > "$OUT.child"'
    )
    completed = _run_loader(
        script,
        {
            "ATOMIC_SOURCE_JSON_FILE": str(source),
            "ATOMIC_SOURCE_JSON_SHA256": digest,
            "OUT": str(out),
        },
        tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert out.read_bytes() == source.read_bytes()
    assert Path(f"{out}.child").read_bytes() == source.read_bytes()


@needs_sha256sum
@pytest.mark.parametrize("loader", ["shared", "package"])
@pytest.mark.parametrize("fault", ["wrong-sha", "missing-file", "unset-sha"])
def test_loader_refuses_bad_input(loader: str, fault: str, tmp_path: Path) -> None:
    source, digest, out = _loader_inputs(tmp_path)
    env = {"ATOMIC_SOURCE_JSON_FILE": str(source), "ATOMIC_SOURCE_JSON_SHA256": digest}
    if fault == "wrong-sha":
        env["ATOMIC_SOURCE_JSON_SHA256"] = hashlib.sha256(b"other").hexdigest()
    elif fault == "missing-file":
        env["ATOMIC_SOURCE_JSON_FILE"] = str(tmp_path / "absent.json")
    else:
        del env["ATOMIC_SOURCE_JSON_SHA256"]
    text = _loader_text() if loader == "shared" else _package_loader_text()
    completed = _run_loader(
        text + '\necho reached > "$OUT"', {**env, "OUT": str(out)}, tmp_path
    )
    assert completed.returncode != 0
    assert not out.exists()


@needs_sha256sum
def test_package_loader_reads_exact_bytes(tmp_path: Path) -> None:
    source, digest, out = _loader_inputs(tmp_path)
    script = _package_loader_text() + '\nprintf \'%s\' "$dispatched_input" > "$OUT"'
    completed = _run_loader(
        script,
        {
            "ATOMIC_SOURCE_JSON_FILE": str(source),
            "ATOMIC_SOURCE_JSON_SHA256": digest,
            "OUT": str(out),
        },
        tmp_path,
    )
    assert completed.returncode == 0, completed.stderr
    assert out.read_bytes() == source.read_bytes()
