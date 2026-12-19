# Reviewed replacement: review record (slice 4, inactive)

Status: **inactive**. The replacement lane switches (`REVIEWED_REPLACEMENT_ENABLED`,
`REVIEWED_REPLACEMENT_RECEIPT_ENABLED`) stay `False`. This document fixes the
record format that the writer, the PR-body review record and the hosted workflow
share, so that they can be built separately. Code:
`src/axiom_encode/reviewed_replacement_review.py`.

Owner decision F6 (2026-12-17): the generalist reviewer of a replacement gets the
old-versus-new difference, the review record binds the old digests, and the
reviewer change is measured on EncodeBench by rule kind before it merges.

Scope: shape (i) only, one module replaced in place at the same path. A split
(shape ii) is not covered and is refused.

## 1. Replacement context `axiom-encode/replacement-review-context/v1`

A text that the reviewer receives after the source excerpt
(`generalist_review_source(source_text, advisory_context=<context>)`). The
candidate module and companion reach the reviewer as for a new module.

Inputs, and nothing else:

- the module path (same path on base and candidate);
- the old module bytes and the old companion bytes (or none) read from the
  base commit by Git object;
- the `axiom-encode/replacement-check/v1` report of the pair
  (`replacement_check.check_replacement(repo, path, {path: candidate})`).

Content, in this order: a fixed instruction block; the rule-level difference
(kept, removed and added names, type changes, behaviour changes, readers of
each removed or changed name); the whole old module; the whole old companion.
The same inputs give the same text (`replacement_review_context`).

Refusals: a report that is not a same-path report of this path, or whose old
digest is not the digest of the old bytes; old bytes that are not UTF-8 or hold
NUL; a context over `MAX_CONTEXT_CHARS` (60,000). The old module is never cut:
a pair over the bound has no review and is not signed.

## 2. Binding `axiom-encode/replacement-review-binding/v1`

A JSON object with exactly these fields:

| Field | Value |
|---|---|
| `schema` | `axiom-encode/replacement-review-binding/v1` |
| `rulespec_path` | manifest path of the module, for example `us/statutes/7/2017/a.yaml` |
| `base_commit` | 40-hex commit of protected main that the old bytes are read from |
| `old` | `{rulespec_sha256, companion_sha256}`: SHA-256 of the old bytes; `companion_sha256` is `null` when main has no companion |
| `new` | `{rulespec_sha256, companion_sha256}`: SHA-256 of the candidate bytes that are signed; the companion is required |
| `replacement_check_sha256` | SHA-256 of the canonical JSON of the replacement-check report |
| `behavior_change_record_sha256` | SHA-256 of the canonical JSON of the behaviour-change record, or `null` when there is none |
| `generator_sha256` | SHA-256 of the canonical JSON of the `generator` member of the trusted runtime attestation key `reviewed_replacement_admission` (generator identity and evidence digest); a missing or empty generator refuses |
| `context_schema` | `axiom-encode/replacement-review-context/v1` |
| `context_sha256` | SHA-256 of the UTF-8 context text the reviewer received |
| `generalist_review_sha256` | SHA-256 of the canonical JSON of the embedded `axiom-encode/generalist-review/v2` record |

Canonical JSON: `json.dumps(value, sort_keys=True, ensure_ascii=True,
allow_nan=False, separators=(",", ":"))` with `<`, `>`, `&` and the backtick
written as `\uXXXX` (the form of `candidate_review_record.canonical_json`).

The binding holds no reviewer prose. It travels next to the embedded v2 record:

- in the signed manifest of a replacement, beside the `generalist_review`
  field (writer, slice 4; the receipt readers are not changed by slice 4);
- in the promotion review record file (`--review-record-file`), as the member
  `replacement_review`;
- in the PR-body candidate review record of a replacement unit, as the member
  `replacement_review` (the record of a new module has no such member, and a
  replacement unit without it is refused).

## 3. Verification (`binding_issues`)

A reader recomputes every value from the bytes it is about to sign and refuses
on the first difference of any kind. All of these must hold:

1. exactly the fields above; the schema strings are exact;
2. `rulespec_path` and `base_commit` are the ones of the admitted replacement;
3. `old` digests equal the base bytes; `new` digests equal the signed bytes;
   the candidate has a companion; the candidate module differs from the old one;
4. the replacement-check report is a same-path report of these exact old and new
   bytes, it passed, and its canonical digest equals `replacement_check_sha256`;
5. the behaviour-change record digest equals `behavior_change_record_sha256`
   (`null` only when there is no record); the record itself comes from the trusted
   attestation member `behavior_change_record`, never from the caller;
6. the generator evidence of the trusted attestation (member `generator`) is
   present and hashes to `generator_sha256`;
7. the context rebuilt from the base bytes and the report hashes to `context_sha256`;
8. the embedded v2 record is valid, its canonical digest equals
   `generalist_review_sha256`, its status is `passed`, and it read the new module
   and the new companion in full at their manifest paths with their signed digests.

A binding that its own builder would refuse is never written (`build_binding`
checks its result with `binding_issues`).

## 4. What each piece must do (for parallel builders)

- Writer (`promote-reviewed-candidate --replace`, slice 4): with
  `--require-review`, build the context, run the generalist review with it,
  build the binding, refuse unless it binds, and write the record file member
  `replacement_review` when `--review-record-file` is given. With
  `--require-review-record`, the PR-body record of the unit must carry a binding
  that verifies against the same inputs.
- Hosted workflow (slice 5): put the five members that the writer reads into the
  trusted runtime attestation key `reviewed_replacement_admission`:
  `workflow_commit`, `selector`, `record`, `generator` (generator identity and
  evidence sha256), `behavior_change_record` (the record or `null`). The binding
  digests `generator` and `behavior_change_record` from there. Then pass `--require-review` and, where the new-module
  lane does, `--review-record-file` / `--require-review-record` to the
  `--replace` call unchanged. It must not compute or edit a binding.
- Receipt and guard readers (slice 6 / activation): unchanged by slice 4. A later
  slice may add `generalist_review_sha256` of the binding to the receipt; until
  then the binding is evidence in the manifest and the record file.

## 5. Not covered

Shape (ii) splits, composition modules, readers in other repositories, and the
reviewer's judgement itself (the binding proves what the reviewer saw and that
it passed; it does not prove that the verdict is right).
