# Local batch run telemetry sync

A local batch runner calls `axiom-encode encode <citation> ... --no-sync` once
per unit, through the signing supervisor, in an environment that holds no
telemetry credential. With `--no-sync` the encode command opens no live-run row
and writes no `encodings.encoding_runs` row, so the ops dashboard does not see
the work.

`python -m axiom_encode.local_run_sync` reads a **finished** run folder
afterwards and upserts one `encodings.encoding_runs` row per encode attempt. It
runs outside the encode process and outside the supervisor. The write
credential is needed only in the environment of this one command.

```bash
# No network, no credential: print the rows and a summary line.
python -m axiom_encode.local_run_sync --dry-run <run folder> [<run folder> ...]
python -m axiom_encode.local_run_sync --dry-run --summary-only <run folder>

# Upsert. Needs AXIOM_ENCODE_SUPABASE_URL and AXIOM_ENCODE_SUPABASE_SECRET_KEY
# in the environment of this command.
python -m axiom_encode.local_run_sync --write <run folder> [<run folder> ...]
```

One of `--dry-run` and `--write` is required. The command exits 0 when every
row was written (or would be), also when the privacy check held text back, 1 when
an upsert failed, and 2 when a run folder cannot be read (it does not exist,
`results.jsonl` is missing or malformed, two folders share a name) or `--write`
has no credential. A folder is named by its resolved path, so `.` and the full
path give the same rows.

## What it reads

Nothing in the run folder is created or changed.

| File | Use |
| --- | --- |
| `summary.json` | `run_state.status`. A folder without the file, or with an in-flight status (`running`, `in_progress`, `starting`, `pending`), is skipped whole. |
| `results.jsonl` | One object per encode attempt: `citation`, `run_id` (the encoder's own run id), `attempt`, `worker`, `outcome`, `ended_utc`, `target_path`, and the commit ids `encoder_commit`, `engine_ref`, `corpus_ref`, `policy_repo_head`. |
| `workers/w<worker>/encodings.db` (`encodings.db` for a serial run) | The encoder's own record of the attempt, read through SQLite's immutable read-only mode. |

The place of the database comes from the folder layout. The absolute paths that
`results.jsonl` records are not used.

## The row

The row is the same payload the encode command syncs for a hosted run
(`supabase_sync.encoding_run_payload`, then `supabase_sync.publishable_run_row`),
with these differences:

| Column | Local row |
| --- | --- |
| `id` | `local-<encoder run id>-<8 hex of sha256(run name, citation)>`. A hosted id is eight hex characters, so a local row can never replace a hosted row. The same folder always gives the same ids: a second sync rewrites the same rows. |
| `data_source` | `local_batch` |
| `timestamp` | The end of the encode loop in UTC (`outcome.encode_loop_timing.finished_at`, else the runner's `ended_utc`). The encoder database stores wall-clock time without a zone, which the remote `timestamptz` column would read as UTC. An attempt with neither time is skipped. |
| `file_path` | `local-batch/generated/target/<model>/<target path>`, or null when the target path is not a relative module path that starts with a jurisdiction (`us-il/...yaml`). Never a path on the machine, and never equal to a repository path. |
| `rulespec_content` | Not sent. The candidate is unreviewed, and the public site can show the content of a row whose `file_path` matches a provision. |
| `session_id` | Not sent. The session and its events (`telemetry.sdk_sessions`, `telemetry.sdk_session_events`) are not uploaded: they hold the working directory and file paths. |
| `outcome.local_batch` | `{schema, run_name, encoder_run_id, attempt, worker, runner_outcome, encoder_commit, engine_ref, corpus_ref, policy_repo_head}`: which batch and attempt the row came from. |
| `iterations[].untyped_messages`, `iterations[].rejected_files` | Not sent, here or for a hosted run. They hold a failed try's messages and file paths for the local machine only. |
| `github_run_id`, `github_run_attempt`, `github_run_url` | Never set: there is no Actions run. |

Sent as for a hosted run: `citation`, `complexity`, `iterations` (attempt,
duration, success, errors with their typed `issue_document`, model, token
counts, timing and phases), `total_duration_ms`, `agent_type`, `agent_model`,
`encoder_version`, `has_issues`, `note`, the token and cost columns,
`generation_attempt_count`, `outcome`, `scores`, `synced_at`.

No row is written to `encodings.live_encoding_runs`: that table is presence of
a run in flight, and the sync runs after the batch.

## Privacy check

Every string of a row, keys included, goes through two steps before the row
counts as writable. A string that is itself a JSON object or list, such as the
outcome an encode stores, is read decoded at every level, because an escaped line
break or quote can hide what follows it:

1. **Scrub.** A machine-local path becomes `<local-path>`: a path under a home
   root (`/Users/...`, `/home/...`, `~/...`, `$HOME/...`; taken to the end of
   its line or quote, because a user folder may hold spaces), also where the home
   root stands below another folder (`/mnt/c/Users/...`) or right after a flag of
   one letter (`-I/home/...`); a `file:` URL, a drive or UNC path, a path under a
   system root (`/opt`, `/private`, `/var`, `/tmp`, `/nix`, `/workspace`, ...),
   and any other absolute path of three segments or more. An e-mail address
   becomes `<email>`. The summary counts the replacements. The scrub can remove
   harmless text too (the rest of a line after a home path, an absolute path
   inside a repository, a line break that was escaped twice). A `home` or
   `users` segment inside a relative path, a citation or a URL is kept. So are
   two texts that look like a drive: a formula line that ends in `_b:` and an
   escaped line break, and a heading such as `Schedule A:\nIncome\nExpenses`.
   The scrub looks at a text up to five times, because what stood behind an
   address can read as a path once the address is gone. What is still there after
   that is held back by the next step.
2. **Hold back.** A string is held back when, after the scrub, it still holds a
   local path, an e-mail address, or the user or host name of the machine that
   runs the sync (names of four characters or more); or when, before or after the
   scrub, it holds text shaped like auth material:
   - a JWT, a provider API key, or a private key header
   - a bearer or basic header whose token holds a digit or `=`
   - a URL with a password, also with an empty user name, or a Slack webhook URL
   - the name of a credential with a value: a password, an API key, a secret key,
     a signing key or a private key, an access key id, a session token, or the
     signature of a presigned URL
   - a flag for a password, a key, a token or a secret with its value
     (`--password X`, `--token=X`, `'--api-key', 'X'`)
   - the name `access_token`, `refresh_token` or `id_token` by itself
   - a name that ends in `token` with a value of 16 characters or more in which a
     letter stands beside a digit

   The whole string is replaced by `<withheld: kinds>`, for example
   `<withheld: auth_material:bearer>`, and the rest of the row is written. The
   summary lists the row id, the fields and the kinds under `withheld_text`,
   never the matched text.

A terminal code for a color, a cursor or a character set right before a path, an
address or a key doesn't hide it. Nor does an escaped character that Python, JSON
or YAML writes in quoted text (`\n`, `\xa0`, `\u201c`, `\_`, `\302\240`), nor
`%20`, `%22` or `%2F`. The one exception is an escaped letter or section sign
right before an absolute path outside the home and system roots: there the text
is a word or a citation.

The name of a rule or a provision can start like an API key: `sk_` is also
Saskatchewan, and `sess-2023-chapter-12-section-4` is a session law. After such a
prefix, lower-case words of up to 19 letters and numbers of up to 8 digits,
joined by `_` or `-`, are read as a name and kept. After `sk_`, a key must also
go on with `live_`, `test_` or `org_`, or with 20 letters and digits in a row,
before which one short word can stand (`sk_prod_...`). After `sk_live_` and
`sk_test_`, any 20 letters, digits, `_` and `-` are a key, whatever words they
make.

The check is a pattern list, not a proof. It can also hold back prose that is
shaped like auth material, such as "password: a personal number". Validator
messages quote short fragments of the source and of the candidate, as they do in
hosted rows.

### Not covered

These get through the scrub and the check:

- A key made of ordinary words, or of groups that hold only letters or only
  digits. It can't be told from the name of a rule. The same goes for a key after
  `sk_<word>_` whose parts are shorter than 20 characters.
- A key of a provider that isn't in the list, unless a credential name or a flag
  stands before it.
- A credential without such a name right before it: `curl -u user:x`, "API key: x"
  in words, a name and its value in separate fields or list items
  (`{"name": ..., "value": ...}`), `Signature=` or `sig=` in a URL, a name that
  isn't in the list (`..._READ_KEY`), or a list under `token` inside a text.
- A user folder whose name holds a space, below a root other than `/Users/` and
  `/home/`: the path stops at the space.
- `host:/folder/...`, `~name/file`, `//server/...` and `smb://...`, and a path
  whose slashes are written as `%2F` or `\/`.
- `C:\n\...`, a drive path in which every folder starts with `n`
  (`C:\nina\notes`), and one whose first folder is an `n` before a capital. They
  read as a line break after a colon. In a module, each `C:\n` does.
- An e-mail address with letters outside a-z.
- What follows a terminal code other than those above or one that lost its escape
  character, and a key or a name with a terminal code inside it or between the
  name and the value.
- A text that the encoder cut short before it stored it: half of a key or an
  address isn't recognized.
- A found or expected value of an issue that is private only because of the
  message beside it.

## Run rows

The row that `encode` uploads for a hosted or local run goes through the same two
steps (`supabase_sync.publishable_run_row`). It is always written, because the
dashboard and the run count need it. A row in which neither step finds anything
is sent unchanged, except that its note is cut to length and that
[a class with words the row doesn't show](#classes-made-from-messages) is
replaced.

| Column | Can it hold free text? |
| --- | --- |
| `citation` | Yes: what the user typed. It gets the same two steps as any other text. |
| `file_path` | Yes: a path on the machine. A module below `generated/<lane>/<model>/` keeps that part, as `local-path/generated/...`, because the dashboard reads the repository path from it. Any other local path becomes `<local-path>`. |
| `rulespec_content` | Yes: the module the model wrote. It is sent as written or not at all: a path or an address that the scrub would replace also holds it back, because a module with a word replaced reads as other rules. It is held back as an empty string, because the site shows any other text as the rules of a provision. |
| `note` | Yes: the apply error, the messages of the iterations and the review findings. It is cut to 2,000 characters after the check. |
| `iterations` | Yes: `errors[].message`, `variable`, `fix_applied`, the `model` that the user chose, and the texts of `issue_document` (`message`, `expected`, `found`, `evidence`, `value`, and the locators). `kind` and `category` can hold words of the message. The attempt, times, costs, gate, check id and fingerprint are the encoder's own. |
| `outcome` | Yes: `primary_error`, `apply_error`, `applied_files`, `validation_failures[].detail`, the evidence of `failure_class`, the review texts, and the class names that the encoder made from the words of a message. `status`, times and hashes are the encoder's own. |
| `complexity` | Only `cross_references`, which quotes the source. |
| `agent_model`, `session_id` | Yes: what the user typed or a caller passed. A model name made only of public words and numbers (`claude-opus-5-6`, `gpt-6.1-sol`) is not compared with the names of the machine, because an account can be called `claude`. |
| `id`, `agent_type`, `encoder_version`, `data_source`, `timestamp`, `synced_at`, `github_run_*` | No. They are checked too, but not compared with the names of the machine, which can share a word such as `codex`. |
| `has_issues`, `scores`, the duration, token, cost and attempt columns | No: numbers and flags. |

Inside `iterations` and `outcome`, the encoder's own words (a status, a gate, a
check id, a hash, a time, and the category of a declared check) are not compared
with the names of the machine either.

The names of the columns are not compared with the names of the machine. A field
name inside a column is, word by word between its underscores. On a machine whose
account is `validation`, the name `validation_failure_counts` is therefore held
back, and its counts are kept.

What stands beside the name of a credential inside a column depends on its form:

- A text, a list or an object under a name such as `password`, `api_key`,
  `access_token` or `token`, or under any name that ends in `token`, is held back
  together with the name, whatever it says.
- A number, a flag or a null under such a name is kept, and mostly the name too
  (`max_token: 64000`). Two kinds of name are replaced all the same:
  `access_token`, `refresh_token` and `id_token` always, and the name of a
  password or a key when a number stands beside it.

An id that is itself private is replaced by a hash of it, so that each run keeps
its own row.

When a text was held back, `outcome.withheld_text` says so:

```json
{
  "schema": "axiom-encode/withheld-text/v1",
  "fields": [{"field": "note", "kinds": ["auth_material:bearer"]}]
}
```

`encode` and `sync-applied-runs` also print one line per such run to stderr:
`run_text_withheld=<run id>: note (auth_material:bearer)`. It names ten fields at
most.

### Classes made from messages

An issue without a declared check is classed by a fixed name, such as `compile`
or `proof_atoms`, or else by the first words of its message. "login failed,
password: x" gives the class `login_failed_password_x`, which is also a key of
`validation_failure_counts`. So where the scrub or the check changes a message,
its class becomes `unclassified` in `kind`, in `message_class` and in the counts.
The counts of all such classes are added, so their sum stays the same. Fixed names
and declared check ids are kept.

The same goes for a class with a word that the row doesn't show, because the
encoder cut the message or left it out: the outcome lists the first 40 failures
and counts all of them. A category that the cleaned message no longer starts with
becomes null.

### The live row

The live row of a run in flight (`encodings.live_encoding_runs`) holds free text
in `citation` and `model`, which are what the user typed. Both go through the
same two steps. Its `runner` names the machine and the account on purpose, so
that the dashboard can count machines; the comparison with those names is left
out. The other fields are ids, times, phases and short tokens. An error is named
there by a declared check id or by the class of the exception, not by a message.

## Encoder session uploads

The local batch sync above continues to omit sessions. The separate
`axiom-encode sync-agent-sessions` command reads sessions with a non-empty
`run_id` from the encoder database. Use `--session encode-<run_id>` to narrow
the selection. A folder name, version, or explicit session ID cannot substitute
for a run ID. A database without that column has no eligible sessions.
There is no longer an `--all` option or a `sync-transcripts` command.
`transcript-stats` reads historical upload markers from the local database.

This command and the session upload at the end of `encode` check the session
and all its events before the first session or event write. They send
`cwd` as null, which also clears an old path on replay. They check the full
original text for auth material, scrub strings including metadata keys, check
the scrubbed rows, then limit each event's content to 10,000 characters. An
event that stores the outcome of an encode gets the same
[classes](#classes-made-from-messages) as the run row.
A finding anywhere skips the entire session. The warning lists the finding
kinds and the session ID, redacting the ID if it is itself private.
On GitHub Actions (`GITHUB_ACTIONS=true` with a numeric run ID),
the shared account name `runner` and the name of the home folder are exempt from
the machine identity check, because a hosted encode runs with its Python
installation as the home folder. Paths under the home folder still get scrubbed.

A refused session sends nothing, so rows that an earlier version uploaded for it
stay as they were. The database doesn't record `encode --no-sync`, so
`sync-agent-sessions` also reads those sessions; pass `--session` to send one.

A refused session leaves the separate `encoding_runs` upload and the exit
status of `encode` unchanged. That run row has [its own pass](#run-rows) through
the same scrub and check: it is sent without the text that fails.

## Skips

The summary counts every attempt that gives no row:

| Key | Meaning |
| --- | --- |
| `run_without_summary`, `run_not_finished` | The folder is not a finished run. |
| `attempt_without_encoder_record` | The attempt ended before the encoder logged a run (a setup failure, a timeout). A hosted run in that state has no `encoding_runs` row either. |
| `encoder_record_not_found`, `citation_mismatch`, `attempt_with_malformed_run_id` | The attempt and the encoder database do not agree (or the database cannot be opened). |
| `encoder_record_unreadable` | The encoder's own row parser rejects the record. |
| `encoder_db_has_journal` | A non-empty `-wal` or `-journal` file sits next to the database, so the immutable read could be stale. |
| `attempt_without_utc_time` | No time with a zone. |
| `duplicate_run_folder`, `duplicate_attempt` | The same folder or attempt was given twice. Two different folders with one name are an error. |

## What the ops dashboard shows

- **Fleet activity** reads `encoding_runs` directly, so a synced batch moves
  "last encode". The batch appears after the sync, never while it runs.
- **Pipeline** and **Validator rules** read `encodings.pipeline_attempts`,
  which the axiom.org collector builds from GitHub Actions runs. A local row
  has no Actions run, so those views do not count it until the collector reads
  `data_source = local_batch` rows as cases of their own.
- The collector joins an `encoding_runs` row without a run id to a dispatch by
  citation and time window. It must leave `local_batch` rows out of that join
  **before** the first sync, or local rows land on the hosted runs that ran at
  the same time.

## Database

`data_source` had a `CHECK` constraint in `migrations/001_encoding_runs.sql`.
If the live table still has one, it must allow `local_batch`; an upsert that
the constraint rejects fails and writes nothing.

```sql
ALTER TABLE encodings.encoding_runs
    DROP CONSTRAINT IF EXISTS encoding_runs_data_source_check;
ALTER TABLE encodings.encoding_runs
    ADD CONSTRAINT encoding_runs_data_source_check
    CHECK (data_source IN ('reviewer_agent', 'ci_only', 'mock', 'manual_estimate',
                           'apply_manifest', 'local_batch', 'unknown'));
```

To remove every local row again:

```sql
DELETE FROM encodings.encoding_runs WHERE data_source = 'local_batch';
```
