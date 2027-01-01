# Reviewed replacement: review record (slice 4, inactive)

Status: **inactive**. The writer's switch (`REVIEWED_REPLACEMENT_ENABLED`) is
`False`; the receipt readers are on. This document fixes the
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
| `context_sha256` | SHA-256 of the UTF-8 context text the reviewer received. Beside reviewed entries, the sentence with the module's path and the text after "Rule-level difference (replacement_check):" stand in two marked blocks, whose marker lines are not in this digest |
| `generalist_review_sha256` | SHA-256 of the canonical JSON of the embedded `axiom-encode/generalist-review/v2` record |

Canonical JSON: `json.dumps(value, sort_keys=True, ensure_ascii=True,
allow_nan=False, separators=(",", ":"))` with `<`, `>`, `&` and the backtick
written as `\uXXXX` (the form of `candidate_review_record.canonical_json`).

The binding holds no reviewer prose. Where it travels:

- in the signed manifest of a replacement, as the top-level member
  `replacement_review`, admitted by the exact manifest schema next to the
  receipt `reviewed_replacement`. The manifest does not embed the v2 record
  (promotion manifests never do); `generalist_review_sha256` names the v2
  record embedded in the candidate review record of the pull request body;
- in the local binding file `<record file>.replacement-binding.json` that
  `review-record create --replacement-base` writes, and from there in the
  dispatch wrapper and the trusted attestation member
  `replacement_review_binding`.

The PR-body candidate review record keeps its v1 schema; it carries no binding.

## 3. Verification (`binding_problems`)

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
7. the context rebuilt from the base bytes and the report hashes to `context_sha256`
   (a statement of the binding: the v2 record does not carry the context, so the
   check shows that the claimed context fits these inputs, not that the
   reviewer received it);
8. the embedded v2 record is valid, its canonical digest equals
   `generalist_review_sha256`, its status is `passed`, and it read the new module
   and the new companion in full at their manifest paths with their signed digests.

A binding that its own builder would refuse is never written (`build_binding`
checks its result with `binding_problems`).

## 4. What each piece must do (for parallel builders)

The review is made on the local subscription. The hosted signing runner never
calls a model; it verifies.

- Local step, before dispatch (`review-record create --replacement-base <base
  commit> --replacement-admission-file <file>`, built): the admission file holds
  exactly `generator` and `behavior_change_record`, the same object the dispatch
  wrapper carries. The command reads the predecessor pair from the base as raw
  Git blobs, runs `replacement_check` against the materialized base tree, builds
  the context, and runs the generalist review with it. It writes the candidate
  review record (published in the pull request body as for new modules) and,
  for a passed review, the binding to `<record file>.replacement-binding.json`.
- Dispatcher: the wrapper key `replacement` is an object with `generator`,
  `behavior_change_record` and `review_binding` (the binding file's content),
  and the wrapper carries `require_review_record: true`.
- Hosted workflow (slice 5): the binding is required on the hosted path. The
  wrapper parser checks `review_binding` for shape only (a non-empty object with
  `schema` `axiom-encode/replacement-review-binding/v1`). The provisioner always
  writes all six members of the trusted runtime attestation key
  `reviewed_replacement_admission`: `workflow_commit`, `selector`, `record`,
  `generator`, `behavior_change_record`, `replacement_review_binding` (from
  `review_binding`); its protected reader requires all six, and the provision
  step checks that the attested binding equals the wrapper's. Pass
  `--require-review-record` (the document read from the pull request body, as
  for new modules) to the `--replace` call; never `--require-review`. The
  workflow must not compute or edit a binding; the writer verifies it.
- Writer (`promote-reviewed-candidate --replace`, slice 4, built): requires
  `--require-review-record`. It makes no review of its own: it refuses
  `--require-review`, and `--review-record-file` and `--run-attempt`, which
  record such a review. Its attestation reader requires all six members. The
  pull request body must hold a passed record of the unit bound to the exact
  candidate bytes, read at the reviewed head, and the attested binding must verify (`binding_problems`)
  against the predecessor bytes read from the base, the check report the writer
  computes, the attested generator and behaviour-change record, and the record's
  embedded v2 review. A missing, stale or other-bytes record or binding refuses
  before any signature. The signed manifest carries the binding as the
  top-level member `replacement_review`.
- Receipt and guard readers: the exact manifest schema admits
  `replacement_review` only next to the receipt (switch on), requires it
  there, and refuses a member that is not an exact binding object (`null`,
  `{}`, another schema). A reader does not recompute the binding: it lacks the
  review record and the check report. It compares the binding with the receipt
  of the same manifest (`receipt_problems`) and refuses when one value differs
  or when either side doesn't state it:

  | Binding | Receipt |
  |---|---|
  | `rulespec_path`, `base_commit` | the same fields |
  | `old` | `predecessor.primary_sha256`, `predecessor.companion_sha256` |
  | `new` | `candidate.primary_sha256`, `candidate.companion_sha256` |
  | `generator_sha256` | the digest of `generator`, computed by the reader |
  | `behavior_change_record_sha256` | `replacement_check.declared_changes_sha256` |

  The writer signs both digests of the behaviour-change record in the
  canonical form of the binding. The two digests of the check report have
  different canonical forms and are not compared. `replacement_check_sha256`,
  `context_sha256` and `generalist_review_sha256` must be SHA-256 digests; no
  reader can confirm them from the manifest.
- A review that does not pass in the local step writes its record and no
  binding file (exit status 1). Such a record signs nothing.

### Trust

The record and the binding are not signed by a reviewer identity. Every
digest in them can be computed from public bytes, so whoever can edit the
candidate pull request body and write the dispatch can produce a matching
pair by hand without a model call. The binding proves consistency (the
claimed review, context, predecessor and generator fit these exact bytes), not
that a model produced the review. This is the same limit as the new-module
review record (docs/reviewed-pr-promotion.md, "Review record"). It closes with
the enrolled-publisher commit status (`axiom/candidate-review` on the exact
head, creator enrolled): its description is `replacement-sha256:` and the
digest of the record and the binding
(`candidate_review_status.replacement_review_digest`), and the replacement
run refuses without exactly one such status (docs/reviewed-pr-promotion.md,
"Trusted review status"). Nobody is enrolled yet; until a publisher is, every
replacement run refuses.

## 5. Not covered

Shape (ii) splits, composition modules, readers in other repositories, and the
reviewer's judgement itself (the binding states what the reviewer saw and that
it passed; it does not prove that the reviewer received the context or that the
verdict is right). Open: put a digest of the advisory context into the reviewer
evidence of the v2 record, so that `context_sha256` is checked against the
record and not only stated.
