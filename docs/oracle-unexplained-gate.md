# Oracle gate: refuse unexplained differences

Status: decision logic only (`src/axiom_encode/oracle_findings.py`). Nothing calls
it. This page specifies the hooks; they touch `cli.py` and the promotion lane,
which need a code-owner review.

## The rule

Owner, 2026-12-01: "we should refuse anything that is unexplained, like in the end
we either fix, or file an issue if a github repo is present for PE or log it
somewhere in the oracles dashboard if no repo present".

When an output that is comparable with a counterpart (PolicyEngine-US first)
disagrees with it, the landing is refused unless a recorded finding explains the
difference. Each difference ends in exactly one of:

| Outcome | Finding cause (axiom-mappings taxonomy) | Evidence the finding must link |
| --- | --- | --- |
| Our rule is wrong: fix it through the encoder | `axiom-encoding-wrong` | An issue in `TheAxiomFoundation/rulespec-<country>` or `rulespec-<jurisdiction>` |
| The counterpart is wrong or behind, and it has a repository | `counterpart-differs-from-law` | An issue or pull request in the repository that `data/oracle_counterparts.json` names |
| The counterpart is wrong or behind, and it has no repository | `counterpart-differs-from-law` | `evidence.dashboard_record: oracles-ledger:<the registry's ledger>#<entry id>` |
| The two engines were not fed the same case | `mapping-wrong` | An issue in `TheAxiomFoundation/axiom-mappings` |
| Same law, different reporting convention | `convention` | A `note`; and bounds (below) |

`unclassified`, an empty cause, a cause outside the pinned taxonomy, and a cause
without a row in `EVIDENCE_RULES` explain nothing.

## When a finding explains a difference

`disposition(difference, findings, *, counterpart_registry, provenance, candidate,
taxonomy_causes, issue_states)` returns `Explained(finding)` only when all of these hold. It checks
them in this order and returns the first failure as `Unexplained(reason)`; the
reasons form the closed list `REASONS`.

1. **Counterpart known.** The difference's counterpart is a key of the closed
   registry (`counterpart-unknown`).
2. **Identity.** Exactly one finding matches (`no-finding`, `identity-ambiguous`):
   - `counterpart` equals the registry's `mappings_counterpart` (we say
     `policyengine-us`, axiom-mappings says `policyengine`; the country is the
     findings file's directory). For `other`, `evidence.counterpart_id` must be our
     key exactly.
   - `variable` equals the counterpart variable, or the parameter path with its
     cell, character for character. `kind` (default `variable`) is equal.
   - The Axiom side: when the finding names legal ids (`axiom` in the record form,
     `evidence.axiom_ids` in findings.yaml), the difference's legal id must be one of
     them, and `program` is not compared. When it names none, the difference must
     carry an axiom-mappings `program` equal to the finding's. A legal id alone never
     matches a finding without legal ids. Recommendation: every new finding names
     its legal ids; `verify parameters --file-findings` already writes them.
3. **Provenance** (owner, 2026-12-02): the finding was merged before the
   candidate, by a different author. See "Who may explain" below
   (`finding-not-merged-before-candidate`, `finding-not-on-protected-main`,
   `finding-provenance-unknown`, `candidate-author-unknown`,
   `finding-same-author`).
4. **Cause** (`cause-unclassified`, `cause-unknown`, `cause-without-evidence-rule`).
5. **Evidence** fits the cause, per the table above (`evidence-missing`,
   `evidence-wrong-repository`, `evidence-dashboard-not-allowed` when the
   counterpart has a repository, `evidence-dashboard-unknown-ledger`,
   `evidence-unresolvable`). With `issue_states` from the hook, `missing` is
   unresolvable and `closed` is `finding-stale`.
6. **Bounds.** The finding states both values (`evidence.observed.axiom`,
   `.counterpart`) or `evidence.max_abs_diff`, else `finding-unbounded`. Every value
   it states must match with the comparison's own tolerance (`outside-values`): a
   finding about 15% against 20% does not explain 15% against 25%. A series that the
   counterpart indexes each year is stated as our constant value plus
   `max_abs_diff` plus a period. `observed.from`/`to` bound the period; the whole
   period of the difference must lie inside (`outside-period`).
   `observed.counterpart_versions.from`/`to_exclusive` bound the counterpart version
   (`outside-version-window`); `observed.fixed_in` makes the finding stale once the
   pinned version reaches it (`finding-stale`). An unparseable version with a
   window is `counterpart-version-unknown`.
7. **Licence** (`axiom-encoding-wrong` only). A known-wrong encoding is not a licence
   to land more wrong values. The landing passes only when main already serves the
   same output with the same value for that period: the wrong value is
   pre-existing and tracked, and the candidate does not touch it. It is refused
   (`known-wrong-not-licence`) when the candidate introduces the output with the
   wrong value, or changes the value to another one that still differs. A candidate
   that touches a known-wrong value must be the fix, and a fix makes the difference
   disappear.

All bounds sit in the finding's free `evidence` object, because the findings file
schema allows no new top-level keys.

## Who may explain (B1)

Owner, 2026-12-02: an encode cannot explain its own difference in the same
change. A finding explains a difference only if it was merged **before** the
candidate and by a **different author**. With the data a gate has offline (a
local axiom-mappings clone and a local rules-repository clone, no GitHub API):

- **Merged before.** The findings are read at the axiom-mappings commit that the
  rules repository pins (`.axiom/oracle-findings.toml`, `axiom_mappings_commit`)
  at the candidate's **base** revision, never at its head
  (`findings_pin_at(rules_repo, base)`). A finding that only the candidate's own
  pin bump brings in does not count (`finding-not-merged-before-candidate`; also
  when the base has no pin). That pinned commit must be an ancestor of the
  protected main ref of the local clone (`origin/main`;
  `git merge-base --is-ancestor`); no or unknown is
  `finding-not-on-protected-main`.
- **Author.** The finding's author is every normalized identity (author and
  committer e-mail; GitHub's numbered no-reply form folded to the login form;
  GitHub's web-flow committer `noreply@github.com` dropped) of the commit that
  introduced the entry **in its exact form** on the first-parent history of the
  pin, plus, when that commit is a merge, of every merged commit that touched the
  findings file (`read_findings_provenance`). Editing an entry (wider bounds,
  another link) makes a new entry by the editor (`finding_key` is the SHA-256 of
  the canonical entry). An entry removed and added again starts over. No origin
  or no identity is `finding-provenance-unknown`.
- **Candidate author.** The identities of the candidate's commits `base..head` in
  the rules repository, plus the actors the caller adds (for example the encode
  run's git identity) (`candidate_identity`). None is `candidate-author-unknown`.
  Any shared identity is `finding-same-author`.

Not enforceable without GitHub data (each is listed so nobody assumes it holds):

- **PR author and approver.** Who opened and who approved the axiom-mappings pull
  request is not in git. "A different person approved" (proposed 2026-12-01) is
  not checked.
- **Merged by pull request.** Whether the commit reached main through a reviewed
  pull request or a direct push, and whether main was protected at the time, is
  not in git.
- **Person, not account.** Git identities are self-asserted and unsigned here. When
  several agents and a person commit under one account (the case today), "different
  author" cannot tell them apart: such findings refuse that account's candidates,
  and two accounts of one person pass.
- **Co-author trailers** are not read; one identity written two ways (a real e-mail
  and a no-reply e-mail) is two identities.
- **Freshness of the local clone.** `origin/main` is what the clone last fetched.
  An ancestor of an older protected main is still on main (no force pushes on a
  protected branch); a pin made after the last fetch reads as not on main and
  refuses, which fails closed.

## Mode (B2): report-only for one train

`ORACLE_GATE_MODE` in `oracle_findings.py` is a typed constant, `off`, `report` or
`refuse`, shipped as `report`. There is no environment variable and no flag; the
change to `refuse` after one train is a reviewed one-line change (the same pattern
as the stating-text checks). `gate_outcome(decisions, unavailable=...)` routes by
mode: `off` returns nothing; `report` returns no blocking issue and every issue as
a bounded `validation-issue/v2` record (`MAX_REPORT_RECORDS` 200,
`MAX_REPORT_BYTES` 256 KiB, `MAX_REPORT_MESSAGE_CHARS` 2,000, with a per-check
count of left-out records); `refuse` returns them all as blocking. A caller adds
only `blocking` to an issue list, a retry feedback or a reviewer input, so in
report mode the gate changes no verdict, no issue list, no retry feedback and no
reviewer input. The decisions do not depend on the mode.

## Staleness: a ratchet both ways

`stale_findings` lists classified findings whose issue is closed, whose `fixed_in`
the pinned counterpart reached, or whose identity was compared inside its period
and agreed. A stale finding must be removed, so that it cannot later explain a new
difference. It never refuses the landing that made it stale: the fix must land
before the record can go (axiom-mappings' validator already fails on a filed
parameter finding that no longer differs). So `oracle:<counterpart>/finding-stale`
should be advisory; today it is listed in the train body as a follow-up (see Checks).

## Checks

| Check | Cause | Enforcement | Why |
| --- | --- | --- | --- |
| `oracle:policyengine-us/unexplained-difference` | `encoder_output` until explained | blocking, gate `oracle` | The owner's rule |
| `oracle:policyengine-us/runtime-unavailable` | `infra` | blocking, gate `oracle`, retryable | A comparable output that was not compared cannot pass silently; the candidate is not at fault, so the cause is infra and a retry without changes is the fix |
| `oracle:policyengine-us/finding-stale` | `validator` | advisory, gate `ci`: **specified, not declared** (`FINDING_STALE_SPEC`) | Refusing would deadlock the fix (above). `tests/test_check_enforcement.py` pins exactly one advisory check, so declaring a second is an owner decision; until then `stale_report_lines` puts stale findings in the PR or train body and never in an issue list, where an undeclared check id would block |

The first two are in `data/check_registry.json`.

PR #2405 named `oracle:policyengine/mismatch` and `/inconclusive` in prose. Here a
mismatch that a finding explains is not a refusal, so the refusing check is
`unexplained-difference`; `inconclusive` (the case ran but returned no number)
folds into `runtime-unavailable`.

## Drafts

- `counterpart_issue_draft`: title and body for outcome 2: citation, the two values,
  the period, the counterpart version and a parameter read or minimal household
  that reproduces it. It raises `PrivateDataError` on a local path, an e-mail
  address or a microdata row identifier in any input. It writes nothing and posts
  nothing.
- `duplicate_search_queries`: before filing, run each query as
  `gh search issues "<query>" --repo <repository> --state all` and read every hit.
  The queries are the variable or parameter path without its cell, its last two
  segments, the rule name and the citation. A hit on the same path and period is a
  duplicate: link it in the finding instead.
- `draft_finding_entry` / `finding_record`: the findings.yaml item and the
  consumer record. The two axiom-mappings schemas cannot hold one object
  (`finding.schema.json` requires `map_release`; the file schema forbids it), so
  the record is derived. Tests validate both against copies in
  `tests/fixtures/axiom_mappings/`.

## The oracles dashboard

axiom.org/oracles is a rewrite (`axiom.org/vercel.json`) to the axiom-oracles
dashboard (`axiom-oracles/dashboard`, Next.js, `basePath: /oracles`). It already
publishes hand-kept finding ledgers for counterparts that have no issue tracker
of their own: `axiom_oracles/data/<model>_issues.json`, written to
`dashboard/public/data/{euromod,southmod}-issues.json` by
`scripts/publish_issue_ledgers.py` and shown by
`dashboard/src/components/SouthmodFindings.jsx` and `utils/data.js`. A no-repository
finding names one entry there: `oracles-ledger:axiom_oracles/data/ghamod_issues.json#<id>`.

No page renders axiom-mappings `findings.yaml` today, and TAXSIM, SPSM, PRD,
ACCESS NYC and entitledto have no ledger, so their differences cannot be explained
yet. Smallest addition: a `<counterpart>_issues.json` ledger in the same shape for
the first such counterpart that a gate compares (TAXSIM first), registered in
`publish_issue_ledgers.py`, and its path set as `dashboard_ledger` in
`data/oracle_counterparts.json`. No new app.

## Hooks (not implemented)

Line numbers are on `claude/oracle-class-at-encode` (c6367d7e3).

1. **Collect differences.** `harness/validator_pipeline.py:44786-44796`
   (`_run_policyengine_bound`, from `:44555`): where a mismatch is appended as a
   plain string today, build an `ObservedDifference` (legal id = module prefix +
   `#` + `raw_test_rule_name`; variable = `pe_target`; kind from
   `mapping.policyengine_parameter`; period; ours = `expected_float`; theirs =
   `pe_value`; tolerance relative 0.02; counterpart version from
   `runtime.canonical_identity()`; base value from the base-revision artifact). The
   unavailable and adapter-error branches (`:44679`, `:44744`, `:44763`, `:44768`)
   become `runtime-unavailable` for outputs the registry marks comparable.
   Note: "ours" there is the companion test's expected value, which the compile
   gate already ties to the engine's output.
2. **Decide.** Replace `passed = score is not None and score >= 0.8` (`:44835`) by:
   passed when every difference is `Explained` and no comparable output was
   unavailable. Emit `gate_issues(...)`, typed, so the untyped-issue ratchet in
   `tests/test_checks.py` does not grow.
3. **Turn it on.** Encode: `harness/evals.py:9739`
   (`enable_oracles=oracle != "none"`; `encode` passes `none`). Promotion:
   `cli.py:68983`, `:69031`, `:69041`
   (`_validate_generated_encoding_candidate_in_policy_overlay_with_release`,
   `enable_oracles=False`). Both need the PolicyEngine runtime pin (a separate
   task) and are code-owner paths. The mode constant starts in `report` (B2).
4. **Pin the findings.** The signing run reads `findings.yaml` and `taxonomy.yaml`
   from `TheAxiomFoundation/axiom-mappings` at a commit named in the rules
   repository (proposal: `.axiom/oracle-findings.toml` in rulespec-us with
   `axiom_mappings_commit` and the `sha256` of both files), read as git objects with
   no install and no new dependency. axiom-encode does not depend on axiom-mappings
   today. The run records the commit and digests in its evidence; the issue states
   it read (`gh api`, read-only) go into `issue_states` and the evidence.
5. **Who may explain.** Implemented offline as "Who may explain (B1)" above:
   the hook calls `read_findings_provenance(mappings_clone, findings_pin_at(rules,
   base))` and `candidate_identity(rules, base, head, actors=[run identity])`. The
   approval part needs GitHub data and is not implemented. `axiom-encoding-wrong`
   cannot be self-serving in any case (the licence rule).
6. **PR and train body.** One table per counterpart: legal id, counterpart
   variable, period, ours, theirs, disposition (`agrees`; `explained by <finding>`
   with cause and link; `REFUSED <reason>`), then the stale findings to remove, the
   counterpart version, and the axiom-mappings commit and digests.
7. **Mode.** Call `gate_outcome`, not `gate_issues`, and add only
   `outcome.blocking` to the issues; put `outcome.report` in the CI result and the
   PR or train body.

## First caller: the parameter comparison on a landing

`python -m axiom_encode.oracle_parameter_report` is the first code that calls this
module. It runs in the rules repository's CI on every pull request (the changed
modules) and on a schedule (every mapped output), in report mode.

- **What it compares.** Each RuleSpec `kind: parameter` output that a
  `parameter_value` mapping ties to a PolicyEngine-US parameter cell, over its
  whole dated history. The comparison is axiom-mappings `verify parameters`;
  PolicyEngine's side is read from the parameter YAML of the commit that
  `.axiom/policyengine-runtime.toml` pins (`axiom_mappings.verify.offline`), so the
  step installs no PolicyEngine and needs no model and no secret.
- **Rows.** The axiom-mappings rows at the checked-out commit, plus the
  axiom-oracles `parameter_value` rows for outputs axiom-mappings does not map yet
  (axiom-oracles is the map `oracle-coverage` reads, so a landing's new outputs are
  there first).
- **Differences.** Each current `disagree`/`stale-*` interval of an output in scope
  is one `ObservedDifference` (variable: the cell as verify names it; period: the
  interval's first day; tolerance: to the cent for money, 1e-9 otherwise; base
  value: the same interval read at the base revision). Hooks 4 and 5 are used as
  specified: findings at `findings_pin_at(rules, base)`, candidate from
  `base..head`. A run over every output has no candidate; it checks provenance
  against an identity that wrote no finding.
- **Not covered.** Derived outputs (they need the rules engine), variable-level
  household comparisons (hooks 1 to 3), values PolicyEngine uprates at run time
  after a cell's last explicit value (read as projections offline), and issue
  states (`issue_states` is not passed; links are checked for form only).
