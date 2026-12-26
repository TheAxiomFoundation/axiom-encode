# Trusted signing supervisor

Signed apply, retire, and evaluation operations cross a compiled trust boundary.
Private Ed25519 keys remain inside two distinct external signers. Neither the Go
supervisor/broker nor Python receives raw private-key material.

## Deployment boundary

Build the production binary separately from the Python wheel:

```bash
CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags='-buildid=' \
  -o build/axiom-encode-signing-supervisor \
  ./cmd/axiom-encode-signing-supervisor
test "$(build/axiom-encode-signing-supervisor --build-kind)" = production
```

The `signing_supervisor_test_fixture` build tag produces a binary that reports
`test-fixture-nonpublishable`. It exists only for tests and must never be
published or installed.

Install the production binary, one self-contained Python runtime, the complete
`axiom_encode` package, its explicit import roots, and the trust-root config as
root-owned paths that the service account cannot change through modes or ACLs.
The runtime must contain only regular files/directories and no symlinks or
special files. Set-ID/sticky bits, group/other-write access, Linux
`security.capability` xattrs, and caller-writable paths are rejected. The caller
must be unprivileged with matching identities; Linux permitted, effective, and
ambient capabilities must all be zero.

Python is executed directly as:

```text
/opt/axiom/python/bin/python3.13 -I -S -B \
  /opt/axiom/python/lib/python3.13/site-packages/axiom_encode/_trusted_signing_bootstrap.py ...
```

`-B` keeps the interpreter from writing bytecode from its start. `-I` makes
Python ignore every `PYTHON*` variable, so the `PYTHONDONTWRITEBYTECODE=1` in
the child environment reaches only child Pythons started without `-I`. A
replacement trial (`encode --replacement-trial`) requires
`sys.dont_write_bytecode`, so that no `__pycache__` write reaches the RuleSpec
checkout.

The protected bootstrap runs before attaching the broker descriptor. It checks
the exact runtime/package/import roots, isolated/no-site/no-bytecode flags, every initial
`sys.path` root, compiled and virtual-environment prefixes, `sysconfig` paths,
the interpreter path, and the exact `axiom_encode.__file__` and package path.
Only then does it authenticate and attach the anonymous broker socket.

### Python startup carriers

The supervisor also refuses the names and positions below, which CPython
acts on before the bootstrap runs or in a site-enabled start of the same
interpreter. Names match in any case, under Unicode simple case folding.
CPython's path configuration opens these names through the file system, and
a lookup on the case-insensitive default macOS file system takes, as one
character in place of an ASCII letter, the characters simple folding groups
with it and no others: its other case, U+017F LATIN SMALL LETTER LONG S for
`s`, and U+212A KELVIN SIGN for `k`. A lookup of `Modules` there finds an entry
spelled `MODULES`, or one spelled with U+017F for the final `s`, and the
supervisor refuses both. The same file system reads U+00DF and U+1E9E as
`ss`, and the ligatures U+FB00-U+FB06 as `ff`, `fi`, `fl`, `ffi`, `ffl` and
`st`; no name that path configuration opens contains any of those letter
sequences. `sitecustomize` and `usercustomize` contain `st`, but the import
system finds them by matching its listing of the
directory, exactly, or after `str.lower` when `PYTHONCASEOK` is set and `-I`
is not. Neither match turns a ligature into `st`, so the supervisor admits a
ligature spelling of either name, and CPython never imports it.

- Anywhere in the runtime, package, or import trees, as a file or a directory:
  `pyvenv.cfg`, `pybuilddir.txt`, any name ending in `.pth`, `._pth`, or
  `.egg-link`, any name starting with `__editable__`, and `sitecustomize` or
  `usercustomize` with or without an extension (`.py`, `.pyc`, an extension
  module, a package directory). Path configuration reads `._pth`,
  `pybuilddir.txt`, and `pyvenv.cfg` even under `-I -S -B`. `site` reads the
  `.pth` files (`__editable__*.pth` among them) and `sitecustomize` in any
  site-enabled start, such as the launcher's `-I` shebang, and `usercustomize`
  in a start that enables the user site. The supervisor also refuses
  `.egg-link` and the other `__editable__*` names as guards.
- Directly in `lib/` or `lib64/` of the interpreter's directory or of any
  ancestor of it, up to `/`: any `python3*.zip` entry, file or directory.
  Path configuration searches upward for `lib/python3XY.zip` before it looks
  for the standard library, from `bin/` or the runtime root depending on the
  build (see below), and that search does not stop at the runtime root: the
  ancestor that holds a zip file found above the root becomes `sys.prefix`.
  `sys.path` lists `<prefix>/lib/python3XY[t].zip` first even when it does
  not exist, and CPython imports from a zip file or a directory of that
  name under `-I -S -B`.
  Above the runtime root, a directory of that name leaves `sys.prefix` alone,
  because the search looks for a file; the supervisor refuses it as a guard.
  The same name deeper in the tree is an ordinary data file.
- Every `lib/` or `lib64/` that exists above the runtime root must resolve to
  a directory that meets the owner and mode rules of the runtime itself, with
  trusted ancestors, so the caller cannot add a stdlib zip to it after the
  check. A symlink by either name above the root must resolve.
- The interpreter must sit directly in the runtime's `bin/`, and every entry
  in `bin/` must be a regular file. This prevents a `bin/lib/python3.X` tree
  from setting `sys.prefix` on builds that search from `bin/`.
- No entry named `Modules`, in any case, file or directory, may sit directly
  in the runtime root, `bin/`, `lib/`, or `lib64/`. The supervisor refuses
  the marker in every directory the search could read, on every platform,
  whichever directory a build starts from. Path configuration takes
  `Modules/Setup.local` as the mark of a build tree in the directory it treats
  as the interpreter's. The marker moves `sys.prefix` to the build's
  configured prefix and puts that prefix's `lib/python3XY.zip` first on
  `sys.path`. CPython 3.13.15 and 3.14.7 removed the landmark check.
  ([gh-151544, CVE-2026-12003][gh-151544], [3.13 diff][diff-313],
  [3.14 diff][diff-314])
- No entry named `lib` or `lib64`, in any case, may sit directly in the
  runtime's `lib/` or `lib64/`. On the CPython 3.14.0 macOS build used for
  the #2370 checks, `lib/lib/python314.zip` or `lib/lib/python3.14/os.py`
  moves `sys.prefix` to `lib/`. On the CPython 3.13.9 macOS build used for
  those checks, a `lib/lib` plant leaves `sys.prefix` alone.

CPython's `Modules/getpath.py` and `Modules/getpath.c` have identical blob
IDs in 3.13.9 and 3.13.13, and in 3.14.0 and 3.14.4. For
python-build-standalone, the getpath patch determines where a build looks
for the marker. It changes `dirname(library)` to `dirname(dirname(library))`
in the macOS directory selection and the library-relative prefix search.
macOS builds incorporating the 3.14 patch
(`patch-python-getpath-3.14.patch`, merged 2025-12-05 in
[python-build-standalone #896][pbs-896]) or its 3.11–3.13 extension
([#924][pbs-924], merged 2025-12-16, which adds
`patch-python-getpath-backport-3.1x.patch` and applies the same patch,
renamed `patch-python-getpath-library.patch`, to 3.11 and later) search for
`Modules/Setup.local` in the runtime root while the check is present.
The backport also brings the code that fills `library` to 3.11–3.13.

Older 3.13 macOS builds look for the marker in `bin/`. An unpatched 3.14.0
macOS build starts its library-relative prefix search in `lib/` because
upstream `getpath.c` fills `library` via `dladdr`. It can read the marker
in `lib/` when it finds a nested library there. The CPython 3.13.9 and
3.14.0 macOS builds used for the #2370 checks read the marker in `bin/`.
CPython 3.13.15 and 3.14.7 removed the landmark check itself.
([`getpath.c` in CPython 3.14.0][getpath-c], [gh-151544][gh-151544])

[pbs-896]: https://github.com/astral-sh/python-build-standalone/pull/896
[pbs-924]: https://github.com/astral-sh/python-build-standalone/pull/924
[getpath-c]: https://github.com/python/cpython/blob/v3.14.0/Modules/getpath.c
[gh-151544]: https://github.com/python/cpython/issues/151544
[diff-313]: https://github.com/python/cpython/compare/v3.13.14...v3.13.15
[diff-314]: https://github.com/python/cpython/compare/v3.14.6...v3.14.7

`scripts/provision_verification_supervisor.py` purges these forms, in any
case, from the runtime it builds, and refuses an interpreter that sits at the
prefix root.

Rules on names and positions cannot see five forms that change what the
interpreter runs:

- a changed byte in a standard-library module, such as
  `encodings/__init__.py`;
- an extension module beside a standard-library source, such as
  `encodings/__init__.cpython-313-darwin.so`, which the import system tries
  before the source;
- cached bytecode that the import system runs in place of an unchanged
  source, such as a hash-based `.pyc` in `__pycache__` whose header asks for
  no source check;
- a new module in an earlier `sys.path` entry that shadows one in a later
  entry, such as `lib/python3.13/_dbm.py` ahead of
  `lib/python3.13/lib-dynload/_dbm.cpython-313-darwin.so`;
- a package directory beside a standard-library module of the same name, in
  the same directory, such as `encodings/utf_8/__init__.py` beside
  `encodings/utf_8.py`, which the import system tries before the module.

Each of these can run before the broker attaches, at interpreter start or
when the bootstrap imports the module. Planting one needs write access to the
root-owned runtime or to the source prefix the provisioner copied it from,
which already allows any other change. A pinned digest of the whole runtime
tree, names and bytes, checked before exec would close all five; the
supervisor does not check one yet
([#2378](https://github.com/TheAxiomFoundation/axiom-encode/issues/2378)).

## Protected trust roots

Every invocation requires one protected JSON file containing three pairwise
distinct public roots, even when the command uses no signing capability:

```json
{
  "schema": "axiom-encode/signing-trust-roots/v2",
  "apply_ed25519_public_key": "BASE64_RAW_32_BYTES",
  "eval_ed25519_public_key": "DISTINCT_BASE64_RAW_32_BYTES",
  "corpus_release_ed25519_public_key": "THIRD_DISTINCT_BASE64_RAW_32_BYTES"
}
```

The v2 form remains valid and supplies a one-key corpus-release verification
ring. During corpus-release key rotation, use the v3 form. The first key is the
current signing identity; later keys are retired and verification-only:

```json
{
  "schema": "axiom-encode/signing-trust-roots/v3",
  "apply_ed25519_public_key": "BASE64_RAW_32_BYTES",
  "eval_ed25519_public_key": "DISTINCT_BASE64_RAW_32_BYTES",
  "corpus_release_ed25519_public_keys": [
    "CURRENT_BASE64_RAW_32_BYTES",
    "RETIRED_BASE64_RAW_32_BYTES"
  ]
}
```

A v3 file may retain the singular field, use the plural field, or include both
when the singular key equals the first plural key. The supervisor rejects an
empty ring, invalid base64, non-32-byte entries, duplicate or aliased roots,
unknown schemas, and conflicting singular/plural current keys. The broker
retains its singular current-key status field and also passes the ordered ring
to Python release verification. Release signing is unchanged and uses only the
current private signing identity.

PKIX public-key PEM is also accepted for singular key fields; plural keyring
entries are raw 32-byte keys in base64. Environment public-key values never
define trust and are rejected, including `AXIOM_CORPUS_RELEASE_PUBLIC_KEY`.
These three legacy/current private-key environment names are fatal when
present, including with an empty value:

```text
AXIOM_ENCODE_APPLY_SIGNING_KEY
AXIOM_ENCODE_APPLY_SIGNING_PRIVATE_KEY
AXIOM_ENCODE_EVAL_SIGNING_PRIVATE_KEY
```

They are documented here solely as forbidden inputs; do not configure them.

## Invocation

The process manager pre-opens one connected local Unix stream socket per
operation scope. Descriptor 3 below is the apply signer:

```bash
build/axiom-encode-signing-supervisor \
  --apply-signer-fd 3 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode encode ... --apply
```

Use `--eval-signer-fd` for eval evidence and both flags only when both
capabilities are needed. Verification-only invocations omit both signer flags;
the broker still exposes all three protected public roots but no signing
capability.
The launcher is validated but never executed; the
supervisor executes the validated interpreter and protected bootstrap directly.

### Requiring the generalist review

`encode --apply` records its generalist review in the encode outcome, and in
the signed manifest for a target that verifies with the main encoder. That is
a target whose protected base sets `[workflow_toolchain] encoder_verifier =
"main"` and sets no `encoder_verifier_hold`. A hold verifies with one exact
earlier encoder commit, which may predate the record field, so a held target
gets the record in the encode outcome only, like a pinned target. The mode and
the hold are read from one protected commit. By
default a review that is unavailable, failed or partial does not stop the
apply. To make it stop, add `--require-review` to the supervised command:

```text
  -- /opt/axiom/python/bin/axiom-encode encode ... --apply --require-review
```

With the flag, the encode applies only when the reviewer ran, passed, and was
shown the whole content of every applied file; otherwise it ends
`apply_blocked_review` with a non-zero exit and nothing applied.

One reviewer call shows at most the first 6,000 characters of the module, the
first 3,000 characters of the companion test file and the first 4,000
characters of the source excerpt. A candidate within all three limits gets
that one call, and its prompt did not change. A larger candidate is reviewed
in ordered chunks, so the reviewer still sees the whole content:

- The module and the companion test file are cut at the start of a root-level
  entry: a top-level key, one rule, one test case. The positions come from the
  YAML parser. The source excerpt is cut after a blank line, and a paragraph
  larger than one chunk is cut after a line break. A cut is never inside a
  line, a rule or a recorded reading.
- A test case larger than one chunk is cut inside, at the start of one of its
  own entries: a key or a list item, such as a row of a table. The outermost
  entries that give parts within a chunk are used. Each call that shows a part
  of such a file says in which case and entry the part starts or stops, by
  number, which input, table, output and refusal keys the whole case has, and that an
  input or output in another part is not a defect. When the inputs and the
  expected output are in different parts, no call can check one against the
  other. A file whose cases all fit keeps the cuts between cases.
- When those cuts give no plan, the module may also be cut at the start of an
  item of `module.interpretations`. Each item is one recorded reading of the
  law. A module with an alias, a merge key or the same key written twice gets no
  such cut. Two spellings of one key, such as `1` and `0x1`, are not caught here:
  the calls are made, and the record is then `unavailable`.
  When a module is cut this way, each call says which readings it shows, by
  number, and that the outline does not list them. A module that has a plan
  without these cuts keeps its chunks, calls and prompts.
- When those cuts give no plan either, a module of at most 56,000 characters is
  shown whole in every call, if each prompt stays within the byte limit below.
- Any other chunk has at most 24,000 characters. One call shows one module
  chunk, at most one source chunk and at most one companion chunk, each between two
  marker lines that carry the SHA-256 of that chunk. The calls together show
  every module chunk beside every source chunk, and every companion chunk
  once.
- A module with several chunks also gets an outline in every call: one line
  for each import, unit, input entry and rule of the whole module (name, kind,
  entity, dtype, period). RuleSpec needs no entry for a fact that the caller
  supplies, such as `household_size`, so the outline can lack a name that a test
  sets. Each call is told that this alone is not a defect, and that such a name
  can still be a mistake. The outline comes from the candidate, so it stands
  in a marked data block of its own. A name or attribute that is not a plain
  identifier is shown as `[not-an-identifier sha256=...]`, never as text. A
  module whose root names one key twice gets no outline, so it is not cut. The
  companion chunks of a module with several chunks are judged against the
  outline, not against the rule bodies.
- Each call names the texts it shows whole and the texts it shows in part. A
  call that shows everything says that it is the whole review and that no
  other call judges anything. Only for a text shown in part does a call tell
  the reviewer that another call judges the rest.
- The review passes only when every call returns its own `"passed": true`.
  The calls run in order and stop at the first call that does not pass. A
  call that fails makes the record `failed`. A call with no readable verdict
  makes it `unavailable`. The score of the review is the lowest score of its
  calls.

The cost has two caps: at most 8 chunks for one text and at most 12 reviewer
calls for one unit. Above a cap, with a text that cannot be cut into chunks, or
with a prompt above 120,000 bytes, the review is incomplete: no reviewer call is
made. The encode prints `generalist_review=incomplete` and the reason, and the
record is `unavailable` (`reviewer_error`). That is no pass and no refusal of
the candidate. The flag refuses it. An eval suite counts it as an artifact
without a pass, like a reviewer that could not start. Until December 2026 the reviewer got the
start of each file in that case, and could refuse a correct module as truncated;
such records say `partial` (`review_saw_truncated_file`, or
`review_saw_truncated_source` when only the source excerpt was cut).

These counts are from November 2026, when this repository had 65
replay-benchmark candidates. It has gained more since, and the counts were not
taken again. Then 62 got a full chunk plan under these caps (4 in the one
unchanged call, 35 in one chunked call), with a median of 1 call, a mean of 2.4
and a maximum of 11. The other 3 had a companion test file above 180,000
characters. A full plan is not yet a record that can pass: with a reviewer that
passes every call, 58 of the 65 got a `passed` record. One of the 3 above the
caps was `partial`. Six were `unavailable` because a file had no canonical
content digest (see below): five had a companion test file with anchors and
aliases or merge keys (two of them were also above the caps), and one had a
module with a merge key. That digest limit is the next one to lift (#2252).

Chunked review is on for every generalist review, also without the flag: a
large candidate in an `encode` run costs up to 12 reviewer calls of up to 300
seconds each, where it cost one call before.

The record (`axiom-encode/generalist-review/v2`) has a `coverage` block for
this. It holds the number of planned and made calls and, for the module, the
companion test file and the source excerpt, the size and SHA-256 of the
reviewed text and the byte range and SHA-256 of every chunk. A file is
`complete` only when its chunks cover every byte of the reviewed text exactly
once, in order, within the caps, with every planned call made. The number of
planned calls must be the number that the chunk counts give.
`reviewed.source_sha256` is the digest of the source excerpt the reviewer was
given, and a `passed` record needs coverage of exactly that text. A reader
refuses a record of another schema version. The byte ranges are of the
reviewed file. When the apply stamp changes the bytes, the content digest
binds the reviewed file to the applied file, as described below.

Limits of a chunked review, to weigh before a lane requires it. A call judges
what it shows, so a defect that needs two parts at once can pass every call:
a test case against a rule body in another chunk, a rule against its recorded
reading in another chunk, or, when the source excerpt itself is split, a rule
that no part of the source supports. The second case is common in a module cut
between readings: the readings can fill the first chunks and the rules the later
ones, so that no call shows a rule beside its reading. The measured effect of
chunking on review verdicts is unknown: no model call was made to build or test
this.

A verdict is exactly one JSON object that is the whole reviewer reply. Two
shapes are read: the object alone, or one code fence (plain or marked `json`,
with the object on its own lines) that holds the object alone. One leading
byte order mark and surrounding JSON whitespace (space, tab, line feed,
carriage return) are dropped. The object is strict JSON with one repair: a
trailing comma between a value and its closer is dropped. Every reviewer
prompt states this shape.

The object must match the schema that the reviewer prompt asks for, in keys
and in value types:

| Reviewer | Keys and types |
| --- | --- |
| generalist | `score` number, `passed` boolean, `blocking_issues` list of strings, `non_blocking_issues` list of strings, `reasoning` string |
| the other reviewers | `score` number, `passed` boolean, `issues` list of strings, `reasoning` string |

`score` must be present. A pass is the reviewer's own `"passed": true` in that
object.

Everything else is not a verdict, and the record says `unavailable`
(`reviewer_error`): an array, an object under another key, two objects, text
before or after the object or the fence, an object that the output does not
close, an object without `score`, an object with any other key (for example
`pass`, `failed`, `verdict`, `details` or `"Passed"`), and a value of another
type (for example an issue written as an object, or `reasoning` as an object).
Not strict JSON, and refused too: a repeated key, `NaN` and `Infinity`, a
comma that follows no value (`[,]`), whitespace that JSON does not define
(for example U+3000), and a raw control character inside a string. The last
one is a choice: strict JSON forbids it, no stored reviewer output has one,
and a string can then not hold a line that looks like a fence. The earlier
checks still run first: a second verdict object and another spelling of a
verdict key anywhere in the output are refused.

The reply is read from the reviewer CLI as follows. The default backend is the
Claude CLI; `AXIOM_ENCODE_REVIEWER_CLI=codex` selects the Codex CLI, and it is
also the fallback when the Claude CLI is not installed. For the Claude CLI the
reply is stdout alone when the run exits 0; the length of stderr is logged,
and stderr is not part of the reply. For the Codex CLI the event stream is stdout alone when the run exits 0, and the reply is the text of the
one agent message in it. The stream is unreadable, and the record says
`unavailable`, when it holds more than one agent message with text, no agent
message, an `error` or `turn.failed` event, a line that is not a JSON
object, or an agent message whose `text` is not a string. A line ends at a
line feed, and only JSON whitespace (space, tab, line feed, carriage return)
is stripped from it: a stream whose events are separated by a lone carriage
return, or a line that holds or is padded with another whitespace character
(for example a form feed, U+00A0 or U+2028 outside a string), is unreadable. An object with no `type` or an unknown
`type`, and an `item.completed` whose `item` is not an object, are ignored:
the CLI writes these lines, not the reviewer. A reviewer run with a preamble message before its verdict is therefore
unreadable by design: the reader cannot tell a harmless preamble from an
earlier verdict in other words. This can be relaxed later with data; none of
the 45 stored Codex reviews has more than one agent message. A
run that exits non-zero has no reply for either backend, whatever it printed:
the record says `unavailable`.
Eval scoring keeps its older fallback from the score.
A pass that the fallback infers never reaches the record as a pass: a score
without `passed` is recorded as `failed` when the fallback says fail (for
example `{"score": 2}`) and as `unavailable` otherwise, and a non-boolean
`passed` is recorded as `unavailable` (`reviewer_error`).

The record binds a verdict by canonical YAML content, not by bytes. "Shown the
whole content" means: the prompt showed the whole text of a file whose
canonical content equals the applied file. Comments, key order and harmless
quoting can differ; the record names the byte digests of both sides. Quoting
is not harmless when it changes the value that the companion-test loader
(`yaml.safe_load`) reads: plain `yes`, `0b10`, `1_000`, `1:30` and
`2001-01-01` are a boolean, numbers and a date there, and strings when
quoted. Such a pair has two canonical contents, so a review of one spelling
does not cover the other. A plain float that every modeled reader
(`yaml.safe_load`, a YAML 1.2 core reader, a reader of both typed forms)
reads as one value is bound by that value, because the apply dump respells
it: `0.20` and `0.2` are one content. A quoted number, a tagged number, an
integer, `-0.0` against `0.0`, and a spelling that one dialect reads another
way (`1_000.0`, `1.5e3`) keep their exact text. So does a number that
overflows to infinity (`1.0e+999`): only `.inf`, `-.inf` and `.nan`, in their
three letter cases, are one infinity or NaN for every reader.

The record binds review coverage to each manifest path. Its `files` list has
one entry per applied path, with that path's byte digest. The verdict covers
only the module path that the reviewer was asked about and the companion test
path of that module. Another applied file stays not reviewed also when its
bytes equal a reviewed file, for example a repaired dependent companion test
that is byte-identical to the reviewed one: its path selects another module
as its validation context, and the reviewer did not read that context. The
record is then `partial` and a required apply refuses. Paths have one
spelling (relative, `/` separators, no `.` or `..` segment); a list with
another spelling, or with two paths that differ only by case or Unicode
composition, binds no verdict.

The manifest reader checks the record against the manifest alone. It checks
the exact (path, digest) list, the shape of each path, that the reviewed
entries are the named module and its companion test, and that the reviewed
and applied content digests are equal. It does not check which module the
reviewer read, and it cannot recompute a content digest from the listed byte
digests: a forged record that names other bytes as `applied.rulespec_sha256`
and keeps the reviewed content digest is accepted by the reader. The reader
relies on the manifest signature for that. The manifest writer is the only
site that puts the record in a manifest, and it builds the record from the
files it signs.

A retry that accepts a retained repair candidate without a new model call
does not run the reviewer. Its record is `skipped` (`reviewer_not_run`), so
with `--require-review` that encode ends `apply_blocked_review` even where a
reviewer CLI is available. Encode the citation again to get a reviewed
candidate.

For a deferred module without a companion test, apply writes an empty
companion test (`[]`). The reviewer prompt shows that generated companion and
the record binds its canonical content, so the whole-file statement also
holds for it. An empty list is one canonical content whatever its formatting
or comments. A null document (a 0-byte file, a file with only comments, `~`)
and an empty mapping are other contents, because the companion-test loader
refuses them, and an absent companion is a content of its own. A reviewed
empty companion covers none of them, and a companion with test cases is
never covered by a review of an empty one. A companion file that exists is
always shown in the prompt, also when it is empty. A companion that the
reviewer was not shown binds no verdict: the record is `unavailable` and a
required apply refuses.

A file has no canonical content digest, and so no binding, when its mapping
keys are ambiguous: a repeated key, two keys that PyYAML (YAML 1.1), a YAML
1.2 core reader or a mix of their typed forms reads as one value (`0x10` and
`16`, `0o20` and `0b10000`), a key that is not a scalar, or a key that one of
those two dialects cannot construct (`!!value`, `!!timestamp`, a local tag).
No other YAML dialect is modeled. The flag is
the only switch. There is no environment variable for it, because the
supervisor builds the child environment from empty and would drop one.

Turn it on only where a reviewer CLI can start under the supervisor: the local
trusted lane (#2037), after the trusted runtime is re-provisioned at a commit
that has the flag. The hosted signed workflow has no reviewer CLI on its
runner, so the flag would block every run there.

The promotion lane has the same switch. `promote-reviewed-candidate` signs a
reviewed candidate after validation and runs no model reviewer. With
`--require-review` it also runs the generalist reviewer on the exact candidate
bytes, after validation and before the signature request:

```text
  -- /opt/axiom/python/bin/axiom-encode promote-reviewed-candidate ... --require-review
```

The command builds the same record, with the rules above, against the two
files it signs. It prints the record on one line and signs only when the
status is `passed`. Otherwise it ends with a non-zero exit, signs nothing and
installs no manifest. The flag is the only switch, it is read when the command
runs, and it defaults to off: without it no reviewer runs and the promotion is
unchanged. The reviewer gets the body of the cited source unit. It gets no
advisory validator findings and no amendment documents, so it cannot judge
what an attached amendment changes; the validators still read them.

The promotion manifest does not carry the record, because older verifiers
refuse an unknown manifest field. To keep the record, add
`--review-record-file <absolute path>` and, in a workflow, `--run-attempt
<number>`. The command then writes one new JSON file
(`axiom-encode/promotion-generalist-review/v1`) with the record, the run id,
the run attempt, the citation, the module path and the reviewed commit, also
when the review does not pass. The path must be outside the RuleSpec checkout
and must not exist. Put it in the directory that the run uploads as its
artifact. What stays open: no verifier reads this file, so a signed promotion
manifest does not prove that a review ran; and a refused review can be run
again until it passes. The run attempt makes a rerun visible, it does not
prevent one (#2319). `targeted-signed-reencode.yml` does not pass the
flag and has no input for it, because its runner has no reviewer CLI. To use
it there, a later change must provision a reviewer CLI for the supervisor,
add a workflow input that defaults to `false`, and append `--require-review`,
`--review-record-file "$RUNNER_TEMP/targeted-reencode/promotion-generalist-review.json"`
and `--run-attempt "$GITHUB_RUN_ATTEMPT"` to `promotion_args` when that input
is `true`.

The hosted workflow has a second, separate switch that runs no reviewer:
`promote-reviewed-candidate --require-review-record <file>`. A promotion
dispatch whose wrapper carries `"require_review_record": true` is signed only
when the body of the candidate pull request holds, for every unit, one review
record (`axiom-encode/candidate-review-record/v1`) with the status `passed`
whose citation, module path and SHA-256 of the module and of the companion
equal the bytes that the command signs. The workflow reads the body once, in a
step that holds only the job's read-only workflow token (before provisioning;
`docs/reviewed-pr-promotion.md`, "Which reads send a credential"), and gives
the supervised command the document it wrote.
The record comes from `axiom-encode review-record create` on the machine that
encoded the candidate. It is not signed: the gate proves that a hash-bound
review record was published for exactly the signed bytes, not that a model
produced it. `docs/reviewed-pr-promotion.md`, "Review record", has the
record, the commands, every refusal and the limits.

The Python environment is constructed from empty. It contains fixed locale,
bytecode/isolation controls, a fixed path containing only the validated runtime
tool directory, and the anonymous
broker markers only. Ambient Python/loader paths, Git configuration, proxies,
cloud/GitHub credentials are not forwarded. The exact Axiom Supabase and
OpenTelemetry variables documented by the CLI are parent-only allowlist values;
the subprocess scrub removes them before model/reviewer execution.
`AXIOM_ENCODE_WAIVER_AUDIT_WORKERS` is separately validated and forwarded
unchanged when present: one or two ASCII decimal digits with a value from 0
through 32 (leading zero allowed). Zero means one worker; the audit also bounds
workers by its module count. An absent value retains Python's CPU-based default.
Malformed values are rejected before broker or child startup. Every supervised
command receives the validated value, including `encode --apply` and Python
help probes; only `validation-waivers audit` reads it, to control process
fan-out. The subprocess scrub also excludes this setting from model/reviewer
execution.
Every required subprocess tool must therefore be installed at a protected
absolute location in that runtime; ambient system or user tool lookup is not a
deployment input.
Purpose-specific model/reviewer subprocess environments are separately rebuilt
without the broker capability or parent-only service configuration.

Retirement uses the apply signer as well. For a protected module whose primary
and companion test have no manifest or receipt owner, select the explicit
unreceipted route:

```bash
build/axiom-encode-signing-supervisor \
  --apply-signer-fd 3 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode retire \
  uk-arun/policies/arun/council-tax-reduction.yaml \
  --unreceipted \
  --policy-repo-path /srv/rulespec-uk \
  --corpus-path /srv/axiom-corpus \
  --reason "superseded by section encodings after the corpus rebind"
```

Omit `--unreceipted` for the existing retirement of a module covered by a
verified model apply manifest. The unreceipted route refuses any receipt owner
for either file and signs a separate `axiom-encode retire-unreceipted` v5
deletion receipt at the canonical mirrored manifest path. It binds both files'
exact deleted bytes, its immutable retirement base, the reason, encoder identity,
waiver-set identity, and generation time, without source or execution
attestation. Verification replays that base's bytes and receipt inventory, so
the verification checkout must retain its Git history. The diff guard also
checks the pull request's protected base. It uses the same preflight and atomic
transaction checks as receipted retirement.
`guard-generated --all` without a base audits settled receipts as a snapshot and
cannot detect a settled receipt reused for a deletion that already merged; pass
`--all --base-ref <parent>` to audit that deletion.

A full-tree result with a base is compared with the result of that base, which an
earlier encoder may have written. So when a manifest issue stands, `--all --base-ref`
lists the issues of a RuleSpec file only if the change touches the file. That is the
case when the change adds, edits, renames or deletes the module, its companion test,
or a manifest that names one of them on the base or on the head. It is also the case
when the base holds no file at the module's path. Manifest issues are always listed.
A line on standard error counts the files with issues that aren't listed. Without a
base, or when no manifest issue stands, `--all` lists every file. A change that
clears the last standing manifest issue therefore lists all of them at once.

No configuration file decides which files are protected or which tools count as a
generator: the encoder and the manifests do. A new pin, waiver ledger or encoder can
still change how an unchanged manifest reads. If the manifest no longer verifies, its
manifest issue is listed. If an untouched file gets another issue from that reading,
the file is counted and not listed.

The Python client marks the broker descriptor non-inheritable immediately and
closes it in fork children. It authenticates the actual peer using kernel socket
credentials (a Linux `SO_PASSCRED`/`SCM_CREDENTIALS` challenge response from the
post-fork broker; Darwin `LOCAL_PEERPID`, plus peer euid/egid when exposed),
rather than trusting the environment PID marker or socket-creation credentials.

## Protocols and signature domains

External signer protocol v2 and internal broker protocol v4 use unsigned
32-bit big-endian length-prefixed JSON with exact schemas. They enforce bounded frames,
exact fields, no duplicate/unknown keys, positive increasing IDs, fixed scopes,
and ten-second external-signer deadlines.

The supervisor completes the broker's private initialization frame before
Python starts. On Linux, the post-fork broker then answers a one-byte pre-frame
challenge while `SO_PASSCRED` is enabled; Python admits v4 traffic only when the
attached `SCM_CREDENTIALS` PID/euid/egid matches the expected broker. This avoids
the stale creator credentials returned by `SO_PEERCRED` for a pre-fork
socketpair.

The v2 challenge signs:

```text
"axiom-encode/external-signer-challenge/v2\0" + scope + "\0" + nonce
```

For every sign request the signer signs, and the broker verifies, these exact
persisted-signature bytes:

```text
"axiom-encode/external-signer-sign/v2\0" + scope + "\0" + canonical_payload
```

The only scopes are `apply_ed25519` and `eval_ed25519`. Apply signatures cannot
verify as eval signatures or vice versa, even if the same test key is used.
Production also rejects any equal pair among the three roots before connecting
either signer.

This breaking cut emits only apply manifest
`axiom-encode/applied-rulespec/v5`, eval verdict
`axiom-encode/eval-result-verdict/v5`, and homogeneous eval suite v5 schemas,
with signature algorithm `ed25519-domain-v1`. Older schemas/protocols are
rejected; there is no translator or compatibility path.

## Byte-identical manifest refresh

`refresh-applied-manifest` is the supported path for rebinding an existing
model apply manifest to the current validation toolchain without regenerating
the RuleSpec. It must run with the protected apply signer. The command requires
a completely clean canonical RuleSpec checkout, verifies the historical
signature, requires that the manifest exclusively covers the exact tracked
primary and companion bytes at `HEAD`, revalidates those bytes against the
current engine and corpus release, and aborts if validation changes any
RuleSpec byte. The required `--axiom-rules-engine-ref` argument is a full
lowercase commit SHA; validation must bind the engine to that revision. A
successful run changes only the signed manifest.

The targeted workflow selects this mode with an exact
`axiom-encode/atomic-source-transaction/v4` envelope whose
`manifest_only_refresh` member is `true`. The source, canonical-refresh, and
required-test bundles must be empty, and the mode cannot be combined with
repair, import, dependency, migration, or queue operations.

## Reviewed candidate promotion

`promote-reviewed-candidate` is the non-regenerating path for a reviewed
RuleSpec head that has no historical signed manifest. The country and exact
commit must appear in the encoder's reviewed-head allowlist, the checkout must
be clean and byte-identical to that commit, the canonical primary and companion
must pass current complete-source overlay validation, and the protected signer
may add only a new manifest. The manifest identifies the reviewed RuleSpec
commit and current validation execution; it does not claim that the reviewed
bytes were freshly generated by a model.

The targeted workflow selects this mode with an exact
`axiom-encode/atomic-source-transaction/v5` envelope whose
`reviewed_candidate_promotion` member is `true`. All source, refresh, import,
repair, dependency, migration, and queue inputs must be empty. Pull-request
publication remains limited to an allowlisted reviewed-head/base-branch pair.

## Program engine

rulespec-us pins two engines in `.axiom/workflow-toolchain.toml`.
`axiom_rules_engine_ref` validates modules. `axiom_artifact_rules_engine_ref`
compiles the composed programs that rulespec-us publishes and the API serves.
The validation engine cannot compile every published program, so a check of
what is served needs the program engine too
(`reviewed-replacement-cross-jurisdiction.md`, "Engines").

The provisioner takes `--program-rules-engine-binary` and
`--program-rules-engine-commit`, together or not at all, and only with an
attested encoder snapshot. Before anything is staged, it reads the binary and
its `engine-bind` receipt (non-blocking, no symlink, regular files only,
bounded) and requires the receipt to name that commit and the binary's exact
bytes. After staging, it writes those verified bytes to
`<destination>/python/program-rules-engine/axiom-rules-engine` (mode 0555),
inside the runtime prefix that the supervisor validates at every start
(`validateTrustedTree`: root ownership, no group or other write, no setuid,
setgid or sticky bit, no writable ACL, no symlink, no special file, trusted
ancestors). It hashes the copy again; a failure removes the new directory.
It records `program_rules_engine: {commit, sha256, path}` in
`runtime-attestation.json`. Without the arguments, the attestation has no
new member.

`axiom_encode.program_engine` reads the member back. It reads the attestation
once, through `axiom_encode.runtime_attestation`, the single bounded reader of
that file (one non-blocking, no-follow descriptor of a regular file, at most
1 MiB, identity validated and document parsed from that one read).

In the package, the three readers of the attestation use that reader and do
not reopen the file: the encoder identity
(`cli._load_trusted_runtime_attestation`), the reviewed-PR admission in
`promote-reviewed-candidate` (`cli._load_trusted_runtime_attestation_document`),
and `program_engine.trusted_program_rules_engine`. A test fails if another
package module names the file. Readers outside the package do not use it:

- `scripts/prepare_reviewed_pr_promotion.py verify-publication` (workflow
  step "Recheck live reviewed PR authorization before publication") parses
  the file with an unbounded `json.loads(Path.read_text())`;
- the step "Finalize signed re-encode artifact checksums" copies it with `cp`
  into the run artifact;
- `issue233-canada-source-diagnostic.yml` copies it with `cp` into its
  report, and `provision-selftest.yml` reads the file it provisioned to
  check it.

`trusted_program_rules_engine` requires the trusted runtime, the commit equal to the RuleSpec pin, the fixed path inside the
runtime prefix, and the recorded digest of the bytes there now. It rechecks
the supervisor's rules on the engine and its directory (owner, no group or
other write, no setuid, setgid or sticky bit, no symlink). It returns the
path: the unprivileged encoder cannot change a root-owned file between the
check and the exec. No module of the package calls it yet.

`targeted-signed-reencode.yml` provisions the engine only for a lane whose
`.axiom/workflow-toolchain.toml` declares `axiom_artifact_rules_engine_ref`:

1. "Parse RuleSpec-pinned program engine reference" reads the job variable
   `AXIOM_PROGRAM_ENGINE_PROVISIONING` once. It must be exactly `on` or `off`.
   With `on`, a lane that does not declare the pin gets `enabled=false`; the
   file is read exactly as the axiom-compose step reads it, so such a lane
   fails nowhere it did not fail before. A declared pin must be a full
   lowercase commit in a regular, unlinked file. Every later step reads this
   step's `enabled` output, never the variable.
2. "Fetch RuleSpec-pinned program engine" clones without a checkout,
   checks the origin, and fetches engine `main` and `release/v0.1`. It is the
   only program-engine step that holds the repository token, so it stays
   inside the restricted shell grammar of token steps
   (`tests/test_targeted_repo_token_boundary.py`).
3. "Checkout RuleSpec-pinned program engine" runs without the token. It
   requires the pin to be an ancestor of one of the fetched branches before
   `git checkout --detach`. Only status 1 of `git merge-base --is-ancestor`
   means "not an ancestor"; any other non-zero status is a git error and
   fails the step, also when the other branch holds the pin. Each git output
   is assigned to a variable before it is compared, so a failing `git` call
   fails the step.
4. "Build and bind the program engine to its RuleSpec pin" runs `engine-bind`.
5. "Provision protected signing supervisor" passes the two provisioner
   options only when `enabled` is `true`.
6. "Verify the attested program engine" runs the runtime's own reader
   (`trusted_program_rules_engine`) on the provisioned runtime and prints the
   attested path.

Any failure fails the run. `off` turns the engine off for every lane. A lane
without the pin provisions exactly as before: no program-engine step after the
parse step runs, and the attestation has no `program_rules_engine` member.

An operator-provisioned runtime (the sudo command in "ChatGPT subscription
generation") does not get the engine unless the operator adds it. Install
custody stays with the operator; never automate this sudo invocation. With a
clean `axiom-rules-engine` checkout at the RuleSpec pin, built and bound by
`axiom-encode engine-bind --axiom-rules-engine-path <checkout> --pin <pin>`,
add to that command:

```bash
  --program-rules-engine-binary <checkout>/target/release/axiom-rules-engine \
  --program-rules-engine-commit <pin>
```

## Platform hardening

Linux and macOS set the core limit to zero. Linux sets
`PR_SET_DUMPABLE=0` and `PR_SET_NO_NEW_PRIVS=1`; macOS calls
`PT_DENY_ATTACH`. The broker revalidates its own protected binary and
unprivileged identity after re-exec. Only the broker receives the external
signer descriptors, and it exits when the anonymous Python capability closes.

## Production external apply-signer (`cmd/axiom-encode-apply-signer`)

The supervisor and broker never hold a private key: they connect out to an
*external signer* that speaks protocol v2 and holds the key. `cmd/axiom-encode-signing-supervisor`
is the broker (protocol v2 client); `cmd/axiom-encode-apply-signer` is the
production signer (protocol v2 server) plus a launcher that wires it to the
supervisor inside GitHub Actions. It is what makes an autonomous, signed
`encode --apply` CI leg possible without ever placing a raw key in the encoder's
environment.

The binary has two subcommands and a single production build (its `--build-kind`
is always `production`; there is no fixture policy because it validates no
filesystem trust chain — it is an unprivileged leaf that holds one key).

### `serve` — the leaf signer

Serves protocol v2 over one pre-connected Unix stream socket (`--socket-fd`) with
one operation-scoped key (`--scope apply_ed25519`). Key ingestion and capability:

- The private key is read from a **pipe or socket** descriptor (`--key-fd`),
  never from the environment, never from argv, never from a regular file, and
  never written to disk. A regular-file, tty, or device descriptor is refused so
  the key is never read from a persistent, re-readable path. The accepted formats
  are a PKCS8 PEM or the base64 of the raw 32-byte Ed25519 seed (the format used
  by the eval and corpus-release keys). A legacy HMAC secret is not a valid
  Ed25519 key and is refused — the signer fails closed rather than producing an
  unverifiable signature. The key material buffer is zeroized after parsing.
- It signs only its provisioned scope: a request for any other scope (including a
  valid-but-different one such as `eval_ed25519`) is refused. It answers only the
  two domain-bound message shapes protocol v2 defines — the challenge and the
  persisted signature — and there is no generic blob-signing endpoint. The
  payload is opaque to the signer; the `axiom-encode/external-signer-sign/v2\0apply_ed25519\0`
  domain is applied by the signer itself, so a `sign` request cannot be coerced
  into producing a signature that verifies in any other context.
- The request envelope is strict: protocol version 2 only, positive strictly
  increasing IDs, exact field sets, bounded frames, and duplicate-key/trailing/
  unknown-field rejection, mirroring the broker's own frame discipline.

Context binding (the trust that the run is genuine CI, enforced from explicit
flags rather than the ambient environment alone):

- `--expected-github-repository`, one or more `--allowed-workflow-ref`, and one
  or more `--allowed-event-name` are required. The signer refuses unless
  `GITHUB_ACTIONS=true` and the ambient `GITHUB_REPOSITORY` / `GITHUB_WORKFLOW_REF`
  / `GITHUB_EVENT_NAME` match those explicit allowlists.
- `pull_request` and `pull_request_target` are refused unconditionally, beneath
  the allowlist, because those events run with fork-controlled refs.
- `--allow-local-dev` is the only way to run outside Actions, and it is refused
  *inside* Actions. In local-dev mode the signer **self-generates a throwaway
  keypair and never reads `--key-fd`**, printing the throwaway public key so a
  developer can build a matching trust root. It is therefore structurally
  impossible to sign with a production key outside GitHub Actions.

Each process is hardened (core dumps denied; Linux `PR_SET_DUMPABLE=0` /
`PR_SET_NO_NEW_PRIVS=1`; macOS `PT_DENY_ATTACH`) as its first action, before the
key is ingested. This ordering matters: `execve` resets `PR_SET_DUMPABLE` to 1,
so the signer re-hardens immediately on start and only then reads the key — no
key material is ever resident while the process is dumpable. Zeroization of the
key buffer is best-effort: Go's `ed25519.PrivateKey` retains an internal copy the
language does not let us wipe, so the actual control against key recovery is the
process hardening (no core dump, no `ptrace`/`/proc/<pid>/mem` access from a
sibling) plus the short-lived, single-purpose process — not the `zero()` call.
Structured audit lines go to stdout — bind context, per-request content and
message SHA-256, a best-effort sanitized citation, and a shutdown count — and
never contain key material.

### `run` — the launcher / process manager

The launcher is the process manager the deployment model calls for. It:

1. hardens itself (as its first instruction in `main`, before flags are parsed —
   the key is already in its inherited environment), then reads the base64/PEM
   key from a named environment variable (`--key-env`) and **clears that variable
   from its own environment before spawning any child**, so no descendant — least
   of all the supervised encoder — can inherit it;
2. spawns the signer by its **running inode** (`/proc/self/exe` on Linux), never
   an on-disk path an operator flag or a same-UID writer could redirect, over a
   pre-opened connected socket (`socketpair`), a key pipe, and a readiness pipe,
   with a minimal `GITHUB_*`-only environment;
3. **delivers the key only after the signer signals — over the readiness pipe —
   that it has hardened** (denied core dumps, ptrace, and `/proc/<pid>/fd`
   access). The key therefore never sits on the pipe while the freshly-`exec`'d
   signer is still dumpable; if the signer exits without signaling (e.g. a
   context-binding refusal), the launcher observes EOF and aborts without writing
   the key. The key buffer is zeroized immediately after the write;
4. executes the compiled supervisor with the signer attached on
   `--apply-signer-fd 3`, the trusted-python flags, and the `-- axiom-encode
   encode … --apply` command, passing through the environment the encoder needs
   (model API keys, corpus/engine paths) but not the key (already cleared); and
5. propagates the supervisor's exit code and tears the signer down.

The supervisor performs its own forbidden-private-key-environment rejection and
per-child scrub, so the launcher is a wiring layer, not a second trust boundary.

For subscription-backed generation, `run` also accepts the supervisor's
`--trusted-codex-cli-config`, `--codex-subscription-auth`, and
`--codex-auth-outbox` flags before the `--` separator. Supply all three together.
Before it reads the signing key, the launcher rejects a partial configuration,
an ambient `CODEX_HOME` (which the supervisor would also refuse), and a
non-empty `OPENAI_API_KEY` or `CODEX_API_KEY`, which would otherwise reach the
supervised encoder beside the subscription home. It forwards the paths
unchanged and never opens them: the supervisor owns credential-file
validation, isolation, and refresh, so a path the supervisor rejects is
refused only after the key has been delivered to the signer. The signer's
minimal environment and CI context requirements still apply. Omitting all three
subscription flags preserves the existing supervisor arguments.

Codex children can read the `auth.json` in their home despite the read-only
sandbox. The encoder therefore reads that file's credential strings before and
after each Codex generation and review run. It replaces them, verbatim and
JSON-escaped, in the child's stdout and stderr, in the extracted reviewer text,
and in the generation last-message file, which it reads once and then deletes
from the workspace. The redaction matches whole strings only: it stops a
token from being copied out by accident, not a deliberate leak. A child that
encodes a token (for example as base64) or prints it in pieces gets it past
the redaction, so treat Codex output as sensitive wherever it is kept.

Generation runs Codex in a temporary home whose `auth.json` and `auth.lock` are
symlinks to the encoder's own. The login is never copied: if either file cannot
be linked, or the lock cannot be opened or created for writing, the run stops
before Codex starts, with an error that names the source home. A login with no
refresh token, such as a saved API key, is never refreshed, so a run on one
goes ahead without a lock it cannot use. A token refresh that writes through
the symlink updates the encoder's file. A refresh that replaces the symlink
itself stays in the temporary home and is discarded with it, so the encoder's
file keeps the older token, which the provider may already have rotated out.
Codex 0.177.3 takes `auth.lock` while it saves a login, so the link makes
generation wait for any other Codex process that is saving to the same home.
Codex creates the lock in the source home, through the link, if it is not there
yet. Under the supervisor, the encoder's files are those in the supervisor's
scratch home. The reviewer runs in that home directly.

After a launch, the supervisor validates the scratch `auth.json` once it has
confirmed that the private group and all observed descendants have exited.
It publishes the exact validated bytes to `--codex-auth-outbox` even if
generation failed.
The file must be valid JSON with unique object keys and a `tokens` object
containing non-empty strings for `id_token`, `access_token`, and
`refresh_token`. Failed validation or publication leaves the prior outbox
bytes in place.

The supervisor checks for SIGTERM, SIGINT, or SIGHUP one last time just before
`command.Start()`. A signal received before that check stops startup without
publication, even if broker initialization is waiting for a reply.
A later signal follows the post-launch path if launch succeeds. During
generation it stops the bootstrap. A signal received after generation ends,
including during publication, does not change the exit status.

On Linux and Darwin the supervisor checks the private session and the parent
tree across groups. It remembers owned processes by PID and start time. This
includes a reparented process that changed groups in the private session.
An executable path alone cannot establish ownership. Even a sandbox helper
can run the pinned Codex executable.

The pinned Codex CLI (`rust-v0.159.0`) [detaches shell commands](https://github.com/openai/codex/blob/rust-v0.159.0/codex-rs/core/src/spawn.rs#L96-L102)
with [`setsid()` or a `setpgid()` fallback](https://github.com/openai/codex/blob/rust-v0.159.0/codex-rs/utils/pty/src/process_group.rs#L51).
[PTY commands also call `setsid()`](https://github.com/openai/codex/blob/rust-v0.159.0/codex-rs/utils/pty/src/pty.rs#L662).
This leaves a gap even in ordinary runs. A tool or its descendant in a new
session can lose its parent before any census sees it. The supervisor may
then have no way to link it to the generation. Codex limits this risk by
[killing each tool group on completion, cancellation, timeout or Ctrl-C](https://github.com/openai/codex/blob/rust-v0.159.0/codex-rs/core/src/exec.rs#L1035-L1152).
On Linux it also [sets a parent-death signal for tool children](https://github.com/openai/codex/blob/rust-v0.159.0/codex-rs/core/src/spawn.rs).
Neither measure guarantees that the supervisor observes every descendant.

On Linux the supervisor sends one SIGINT through a stable process handle to
each verified private group member running the pinned Codex executable. It
scans again after one second and allows up to 95 more seconds for successful
deliveries to finish. This covers both of Codex's 45-second shutdown waits.
It also attempts graceful shutdown for pinned group members left behind when
the bootstrap exits on its own. If delivery cannot be confirmed, the supervisor
skips the grace wait, cleans up the private group, and returns status 4 while
preserving the previous outbox. Live pinned members on Darwin take this path
because Darwin has no supported identity-bound SIGINT in the supervisor.
Further signals are ignored during shutdown. Callers should allow about
100 seconds before resorting to SIGKILL.

The supervisor freezes and inspects the private group before sending SIGKILL
to it. This stops surviving helpers and reparented group members, including if
the bootstrap exited on its own. It never signals an escaped process or its
group. After the private group's SIGKILL pass, the supervisor waits up to
one second in total for the remaining observed identities to exit. A PID
with a different start time belongs to a different process. The supervisor
holds the bootstrap PID through this final reconciliation, then reaps it,
handles the outbox, removes the scratch home, and stops the broker.

| Exit | Before generation launch | After generation launch |
| --- | --- | --- |
| **2** | Startup failed. The source credential was unused by generation. | Generation failed. The supervisor validated and published auth. |
| **3** | A signal stopped startup. The source credential was unused by generation. | Generation was interrupted, Codex shutdown was verified clean, and the supervisor validated and published auth. |
| **4** | | A live owned process at final reconciliation, unverified shutdown, or failed auth validation or publication leaves the previous outbox in place. If a confirmed SIGINT timed out but escalation confirmed every observed process dead, the supervisor publishes the validated on-disk auth and still reports an unclean shutdown. |

Status 4 takes precedence over generation success or failure. A failed
census or identity check always prevents publication. The apply-signer
launcher passes the supervisor's exit status through to callers.

A supervisor runs the encoder package that was provisioned into its root-owned
runtime. The reviewer's `CODEX_HOME` and the output redaction above therefore
reach a long-lived supervisor only when it is re-provisioned with an encoder
that contains them; a supervisor provisioned from an older encoder runs its
reviewer without the supervisor's `CODEX_HOME`. The central signed re-encode
workflow provisions at its own commit on every run, so it needs no extra step.
The launcher checks ship in the apply-signer binary, which is rebuilt separately.

### ChatGPT subscription generation

The tier-1 provisioner can additionally install the repository-pinned Codex CLI:

```bash
sudo .venv/bin/python scripts/provision_verification_supervisor.py \
  --destination /opt/axiom-verification \
  --supervisor build/axiom-encode-signing-supervisor \
  --site-packages .venv/lib/python3.13/site-packages \
  --apply-root "$APPLY_ROOT" --eval-root "$EVAL_ROOT" \
  --corpus-release-root "$CORPUS_RELEASE_ROOT" \
  --retired-corpus-release-root "$RETIRED_CORPUS_RELEASE_ROOT" \
  --git /usr/bin/git \
  --encoder-origin-repository github.com/TheAxiomFoundation/axiom-encode \
  --encoder-commit "$(git rev-parse HEAD)" --encoder-git-root "$PWD" \
  --install-pinned-codex-cli
```

Omit `--retired-corpus-release-root` to retain the v2 one-key file. Repeat it
for each retired verification-only key; the provisioner writes a v3 ring with
the current `--corpus-release-root` first. Repository encode workflows require
the `AXIOM_CORPUS_RELEASE_RETIRED_PUBLIC_KEY` organization variable during the
2026-07 rotation so they cannot silently provision only the new key.

Install custody remains with the operator: never automate this sudo invocation.
For a subscription run, explicitly name the source credential and its refreshed
outbox (both are credential-bearing files):

```bash
CODEX_AUTH_SOURCE="$CODEX_HOME/auth.json"
CODEX_AUTH_OUTBOX="$CODEX_HOME/auth.json.refreshed"
unset CODEX_HOME
/opt/axiom-verification/axiom-encode-signing-supervisor \
  --trusted-signing-roots /opt/axiom-verification/signing-trust-roots.json \
  --trusted-codex-cli-config /opt/axiom-verification/codex-cli.json \
  --codex-subscription-auth "$CODEX_AUTH_SOURCE" \
  --codex-auth-outbox "$CODEX_AUTH_OUTBOX" \
  --trusted-python-runtime-root /opt/axiom-verification/python \
  --trusted-python-import-root /opt/axiom-verification/python/lib/python3.13/site-packages \
  --trusted-python-package-root /opt/axiom-verification/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom-verification/axiom-encode encode ... --backend codex \
     --model gpt-6.1-sol --escalation-model gpt-6.1-sol
```

The explicit flags select GPT-6.1 Sol for both generation and escalation;
omit them to use the encoder defaults (`gpt-6-luna`, escalating to `gpt-6-sol`).
The provisioner pins Codex CLI 0.159.0 and verifies the archive digest and both
extracted executable digests (`codex` and its sibling `codex-code-mode-host`).
The protected `trusted-codex-cli/v2` configuration binds both paths and hashes.
Before copying subscription authentication or starting a model, the supervisor
requires both regular, executable, protected files and verifies their hashes.
Legacy v1 configurations require a new reviewed provisioning run into a fresh
protected prefix; copying an unverified helper into an existing runtime or
disabling Code Mode is not a migration. The adapter also rejects reported
runtime startup failures rather than accepting subsequent candidate text.
This repair does not establish the semantic correctness of prior candidates.
Model availability depends on the signed-in
account and CLI; availability hints are emitted only for actual account rejections.

The supervisor creates an euid-owned per-run `0700` home in the operating
system's temporary directory, copies auth into it, sets `CODEX_HOME` only to
that directory, disables update checks, binds execution and provenance to the
exact hash-verified Codex executable, exports any refresh atomically, and
removes the scratch tree. The outbox must be an absolute path in an
operator-owned directory with no group/other write access; symlinked directories
and symlink/special-file destinations are rejected.

This is environment and lookup isolation, not same-uid filesystem isolation.
The child cannot discover the operator home through `HOME`, `CODEX_HOME`, XDG
variables, or the curated `PATH`, and Codex receives only the scratch copy.
Because the supervisor and child intentionally run as the same non-root
operator, a malicious child that already knows an absolute path to a readable
operator-home file can still open it. Enforcing otherwise requires a separate
OS sandbox or identity boundary; changing `HOME` alone cannot provide that
property. Without the subscription flags, the original environment and API-key
execution path are unchanged.

### Workflow deployment and secrets discipline

Production signed re-encodes run centrally through
[`targeted-signed-reencode.yml`](../.github/workflows/targeted-signed-reencode.yml)
in `TheAxiomFoundation/axiom-encode`. Its signing job requires approval through
the `production-signing` environment. The apply private key belongs only in that
protected environment; do not configure ungated repository or organization
copies or pass signing keys from jurisdiction repositories.

The ungated apply-signing and caller App keys were removed during the October
2026 key rotation. The one-time `migrate-apply-signing-key.yml` export lane and its
`signing-key-migration` environment are retired, as is
`signed-apply-reusable.yml`, which previously accepted caller-provided keys.
Route signed re-encodes through the central targeted workflow.

The central signed-apply leg runs the same provisioning as the verification supervisor
(`scripts/provision_verification_supervisor.py`, a root-owned tree), then invokes
`axiom-encode-apply-signer run …` in place of a bare supervisor call. The private
key in `targeted-signed-reencode.yml` is bound only to the `env:` of 20 signer
launch steps. Actions supplies it to each launch shell, which uses only shell
builtins before replacing itself with the owned apply-signer binary via `exec`
and `--key-env`. These scripts never launch Python, workflow helpers, the CLI,
or another external executable directly. Their fixed Bash invocation uses
privileged mode to ignore inherited startup files, shell functions, and shell
options; their step environment explicitly clears `LD_PRELOAD`, `LD_AUDIT`, and
`LD_LIBRARY_PATH`. The launcher consumes and clears the key before spawning the
supervisor. Its private key pipe connects only owned signer processes.

In `targeted-signed-reencode.yml`, input refusals, source-bundle parsing, repair
extraction, corpus and queue preparation all run in earlier steps without the
apply key. Preparation writes NUL-delimited arguments and ordered operations,
never key material. Nineteen launch steps read this argument data without
evaluating it, after using builtin regular-file and symlink checks to refuse
a missing, non-regular, or symbolic-link arguments file. The check narrows a
race-prone path: another process can replace the file between the check and
the read, and the check does nothing against `sudo`. The twentieth launch
step, retired-metadata migration, passes its arguments inline and reads no
prepared data before `exec`. The next preparation step reconciles inventory and
runs the checkpoint guard before preparing another signature, preserving the
checks between source, dependent, and canonical-refresh lanes. Nineteen signing
slots cover the existing maximum of sixteen sources plus a target and two dependents;
an unfinished transaction fails closed. The final `encode_apply` step reports
upstream failures and completes the last checkpoint.

The CLI and helpers can request signatures through the broker when supervised,
but the workflow does not give them the raw key through their environment,
arguments, files, or descriptors. Keeping the key out of every step except the
20 signer launch steps prevents helpers from reading it by inheritance,
logging their environment, or inspecting `os.environ`. Repository-token helpers
also run in separate steps before token-bearing checkout or publication commands.

This confinement does not isolate the key from repository code that runs
earlier in the same job on the same runner. That code shares the runner user,
passwordless `sudo`, `$RUNNER_TEMP`, and values written to `GITHUB_ENV`; it can
use that access to influence or intercept a later launch. Removing `sudo`
alone would not close this: a leftover same-user process could still race the
argument check, read the launch shell's environment, or set `GITHUB_ENV` values.
Isolation from such code requires signing in a separate job on a fresh runner
that runs no repository helper code; the workflow does not do that today.

**The signing leg runs only on `workflow_dispatch` from the main-branch
workflow definition, never on `pull_request`.** The workflow requires
`refs/heads/main` before entering the protected environment. The signer's own
event-name binding (refusing `pull_request*` beneath the allowlist) and
workflow-ref allowlist (pinned to `@refs/heads/main`) enforce this a second time,
independently of the YAML.

### Threat model

- **Who can trigger it.** Only an actor who can dispatch the main-branch
  workflow — i.e. a repository collaborator — can request signing, which still
  requires the protected environment approval. A fork contributor
  cannot: their PR neither receives the secret nor matches the pinned workflow
  ref / permitted event.
- **What the context binding is (and is not).** The `GITHUB_*` values and the
  allowlist flags both originate from the workflow definition, so the binding is
  **defense-in-depth against misconfiguration** (an accidental `pull_request`
  trigger, or invoking the signer from the wrong workflow), not a cryptographic
  authentication of the runner. The primary boundary is external to this code:
  the private key is held in the approval-gated `production-signing` environment,
  and the workflow is restricted to `workflow_dispatch` on main. An
  actor who could actually forge `GITHUB_*` would have to be able to edit the
  main-branch workflow — a trusted collaborator who can already dispatch it and
  request signing approval. The binding therefore never widens who can
  sign; it only narrows it further.
- **A compromised or malicious PR** can change the module content a future
  generation session encodes. Its PR-triggered run cannot receive the key:
  the signing leg does not run on its event and the secret is absent from
  PR-triggered runs. The supervised encoder has no key in its environment or
  argv. These controls do not protect against malicious repository code after
  it is merged and runs earlier in a signing job with the shared runner access
  described above. Content validation and human review remain necessary.
- **Signer misuse for arbitrary payloads.** The signer signs only domain-bound
  `apply_ed25519` messages presented over the socket. There is no endpoint that
  signs an attacker-chosen pre-image, and an apply signature cannot be replayed as
  an eval or corpus-release signature (distinct domains and scopes).
- **Log/artifact exfiltration.** Audit lines carry content hashes, not key bytes;
  the sanitized citation is bounded and stripped of control characters to prevent
  audit-line forgery. GitHub also masks the registered secret value in logs.
- **Local-dev flag abuse.** `--allow-local-dev` cannot be used to strip context
  binding inside Actions (it is refused there) and cannot sign with a real key (it
  self-generates and ignores `--key-fd`).

### Key rotation

The apply signing identity remains singular. A signer must answer its startup
challenge with the active `apply_ed25519_public_key`; retired roots cannot answer
that challenge or authorize a new apply, refresh, migration, or retirement
signature. Changing the active public root and private signer independently
fails closed at startup.

Before rotating the root, the owner freezes protected main for each affected
repository, records its exact commit SHA, and builds and reviews an inventory of
the historical attestations that remain in use. Run the commands separately
from the encoder checkout with the base64 Ed25519 public key, repeating
`--repo CHECKOUT FULL_SHA` for each complete checkout with an up-to-date
`origin/HEAD`.

The builder reports earlier HMAC manifests (`axiom-encode-apply-v1`) as unlisted
because no Ed25519 key can verify them, and the historical signature readers
also reject HMAC. When there are exclusions, the first command writes the
review file and exits with an error. Run the second command only after
reviewing and accepting every omission.

```bash
python scripts/build_retired_apply_inventory.py \
  --repo "$RULESPEC_CHECKOUT" "$CUTOFF_SHA" \
  --retired-apply-root "$RETIRED_APPLY_PUBLIC_ROOT" \
  --write-unlisted unlisted.tsv \
  --output "$OWNER_FROZEN_APPLY_INVENTORY"

# After reviewing unlisted.tsv
python scripts/build_retired_apply_inventory.py \
  --repo "$RULESPEC_CHECKOUT" "$CUTOFF_SHA" \
  --retired-apply-root "$RETIRED_APPLY_PUBLIC_ROOT" \
  --allow-unlisted-file unlisted.tsv \
  --output "$OWNER_FROZEN_APPLY_INVENTORY"
```

Each file entry must match an unlisted `REPOSITORY:PATH` exactly. The builder
ignores blank lines, `#` comments and everything from the first tab onward.
You can repeat `--allow-unlisted-file` and combine it with individual
`--allow-unlisted REPOSITORY:PATH` flags. A stale entry or an unaccepted
exclusion prevents the build.
Check the counts and SHA-256 before copying the inventory into protected storage.
Provision that inventory with
the retired **public** roots into the protected runner trust file:

```bash
scripts/provision_verification_supervisor.py \
  --retired-apply-root "$RETIRED_APPLY_PUBLIC_ROOT" \
  --retired-apply-inventory "$OWNER_FROZEN_APPLY_INVENTORY" \
  ...
```

Repeat `--retired-apply-root` for additional retired public roots. Neither
argument is a verification-command input. Provisioning copies the reviewed
inventory inline into the root-owned trust configuration, and the compiled
supervisor passes it to Python over the authenticated broker. Repository files,
environment variables, moving branches, manifest timestamps, and CLI callers
cannot supply historical authority. Existing v2/v3 configurations continue to
read as before; without retired apply trust, provisioning keeps their existing
format. The provisioner's inventory input must itself be a root-owned,
non-writable regular file under protected parents, with no symlink components.
The v4 trust file is bounded to 16 MiB; existing v2/v3 files retain their 64 KiB
bound. Retired apply trust uses v4 with the active apply and evaluation roots,
the corpus release ring, and these additional fields:

```json
{
  "schema": "axiom-encode/signing-trust-roots/v4",
  "apply_ed25519_public_key": "ACTIVE_BASE64_RAW_32_BYTES",
  "eval_ed25519_public_key": "DISTINCT_BASE64_RAW_32_BYTES",
  "corpus_release_ed25519_public_keys": ["THIRD_BASE64_RAW_32_BYTES"],
  "retired_apply_ed25519_public_keys": ["RETIRED_BASE64_RAW_32_BYTES"],
  "retired_apply_inventory": {
    "schema": "axiom-encode/retired-apply-inventory/v1",
    "repositories": [{
      "repository": "TheAxiomFoundation/rulespec-us",
      "cutoff_commit": "0123456789abcdef0123456789abcdef01234567",
      "artifacts": [{
        "path": ".axiom/encoding-manifests/us/statutes/26/1.json",
        "sha256": "EXACT_ARTIFACT_BYTES_SHA256_HEX",
        "covered_files": [{
          "path": "us/statutes/26/1.yaml",
          "sha256": "EXACT_GENERATED_BYTES_SHA256_HEX"
        }]
      }]
    }]
  }
}
```

All paths are canonical checkout-relative paths. Digests are 64 lowercase
hexadecimal characters and bind the exact serialized manifest or receipt bytes,
including whitespace, and the exact covered generated-file bytes. The repository
identity must match the canonical GitHub origin, and the immutable cutoff must
be available locally with complete Git history and no graft or replacement
metadata. Shallow checkouts fail closed. Inventory entries grant no authority to a relocated,
newly introduced, changed, or replayed attestation. A committed post-cutoff
replacement or removal prevents direct admission on descendant heads, even if
the original bytes are later restored. Explicit retrospective verification can
still admit frozen evidence at pre-cutoff heads.

Inventory every signed container that the historical readers consume, including
standalone migration and legacy replacement receipts, and include the file hashes
from all recursively embedded `applied_files` evidence. A covered file normally
binds its live bytes and the cutoff blob. If a retirement deleted it, or migration
changed its path or contents before the cutoff, its `covered_files` entry may also
contain `"source_commit": "FULL_LOWERCASE_SHA"`. That immutable source commit must
be an ancestor of the cutoff and provide the exact original file bytes. It grants
only historical evidence verification; it does not authorize restoring those
bytes in the live checkout. Distinct historical versions of the same path need
separate entries with their respective source commits and byte digests.

Persisted artifact readers explicitly request historical verification:
`guard-generated --all`, golden regeneration admission, signed import inventory,
manifest census, and the input admission for `refresh-applied-manifest`. They
still enforce their existing source, toolchain, path, byte, and structural
checks. After successful retired-root signature and frozen-byte admission,
producer checks bind the frozen signed encoder identity; deploying a newer
verifier does not turn that historical producer into a fresh one. Its internal
provenance and execution evidence must still agree. Active-root manifests retain
the existing producer-pin checks. A successful refresh signs its replacement
with the active root. Ordinary
`guard-generated` diffs require the active root. A scheduled or manual audit of
an already frozen commit must explicitly use `guard-generated --retrospective`;
its actual checkout head must equal or precede the trusted cutoff, and its
`--head-ref` must resolve to that checkout head (for example `HEAD`, its exact
SHA, or a branch that points at it); refs are resolved once before any Git
inspection.

A retired-root manifest at the base of a guard range is admitted only as the
exact frozen payload (or evidence nested in it), because the inventory holds one
frozen payload per path. An older retired-signed payload of the same manifest,
from before a pre-cutoff re-encode, has no trust anchor and is refused, fail
closed. So a `--retrospective` audit, or a `--base-ref` diff, must start at or
after the last pre-cutoff payload change of every manifest it changes.

The broker validates and detaches the inventory once at attachment, exposing a
read-only index by repository and artifact path. Its hash tables and nested data
are stored in native tuples, with no mutable backing dictionaries. Its instance
attributes cannot be set or deleted, and reassigning its `__class__` fails closed:
admission accepts only the exact broker index type or a raw `dict`.
Reinitialization is a no-op; state restoration and pickling are rejected, and
shallow/deep copies return the same view. These are protections
for the exposed values, not an isolation boundary against arbitrary Python code
that replaces classes or changes the verifier. Each guard invocation
owns fresh repository-history and covered-source caches, including retrospective
preflight. Successful repository checks (identity, complete history,
graft/replacement exclusion and cutoff ancestry) are snapshots
for that operation and resolved HEAD only. Each admission rereads HEAD. Direct
admission checks its own frozen blobs, live bytes, coverage and supersession
history. Nested guards have independent caches; return or exception discards
the operation's caches.
Calls outside an operation do not share history caches.

Nested retirement, migration, legacy replacement, and retained successor
evidence uses the same protected inventory. Each retired signature must identify
the exact embedded historical payload preserved by a frozen inventoried
container at its original repository and path. Wrapping a new old-key payload in
an active-root outer attestation cannot admit it. Active-root signatures continue
to verify without historical inventory.

After deploying the reviewed verifier and trust configuration, the owner changes
the active public root and the central private signer while entrypoints remain
frozen. Prove both a new-root artifact and the frozen historical readers before
resuming. The shared verification workflow must separately provision the retired
roots and owner inventory and select restricted retrospective mode for historical
scheduled guards; callers must deploy the corresponding reviewed verifier pins.
The shared-workflow follow-up must source the inventory from owner-reviewed
protected configuration at an immutable revision, provision it into protected
runner paths, and keep pull-request inputs and repository artifacts out of that
trust source. Deploy the reviewed shared-workflow and encoder pins before the
owner changes either active signing identity.

The active public root is published as the `AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY`
Actions variable, which the workflows provision into the supervisors' root-owned
trust file. The active private seed is the `production-signing` environment's
signing secret.

### Signing while a version bump is pending

A signed re-encode dispatched at a `main` head that waits for its version bump
executes the newest versioned commit of main's first-parent history
(`version_provenance.signing_commit`), not the head. A pending change to the
workflow, `scripts/`, the Go sources, `data/`, or a signing-lane module
(`SIGNING_LANE_FILES`, `SIGNING_LANE_PREFIXES`) closes signing until the bump.
A pending change to other encoder source does not: the older, versioned code
keeps signing for at most 5 merges and 4 hours.

Rule for a validator fix or a security fix outside the lane list (for example
in `cli.py` or `harness/validator_pipeline.py`):

1. Before the merge, set the repository variable `AXIOM_SIGNING_HEAD_ONLY` to
   `true`. Every run then signs only from a versioned head; re-runs included.
2. Merge the fix and wait for its version bump to land.
3. Set the variable to `false` or delete it.

The same variable is the rollback for this behavior.
