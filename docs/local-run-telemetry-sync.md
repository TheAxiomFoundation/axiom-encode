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
row was written (or would be), 1 when a row was refused by the privacy check or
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
(`supabase_sync.encoding_run_payload`), with these differences:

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
   its line or quote, because a user folder may hold spaces), a `file:` URL, a
   drive or UNC path, a path under a system root (`/opt`, `/private`, `/var`,
   `/tmp`, `/nix`, `/workspace`, ...), and any other absolute path of three
   segments or more. An e-mail address becomes `<email>`. The summary counts
   the replacements. The scrub can remove harmless text too (the rest of a
   line after a home path, an absolute path inside a repository). A `home` or
   `users` segment inside a relative path, a citation or a URL is kept.
2. **Refuse.** A row is not written when, after the scrub, it still holds a
   local path, an e-mail address, or
   the user or host name of the machine that runs the sync (names of four
   characters or more); or when, before or after the scrub, it holds text
   shaped like auth material (a JWT, a provider API key, a bearer or basic
   header whose token holds a digit or `=`, a token or password field with a
   value, a URL with a password, a private key header). The summary lists the
   row id and the kind of finding, never the matched text.

The check is a pattern list, not a proof. It can also refuse prose that is
shaped like auth material, such as "password: a personal number". Validator
messages quote short fragments of the source and of the candidate, as they do in
hosted rows.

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
the scrubbed rows, then limit each event's content to 10,000 characters.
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
status of `encode` unchanged. That run row does not go through this check.
The broader scrub of local batch rows described above still applies.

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
| `refused_privacy` | See above. |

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
