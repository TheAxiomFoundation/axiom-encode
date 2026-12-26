# Judge stages

The judge stages are the model-backed checks that run beside the deterministic
gates. They live in `src/axiom_encode/judges/`, share one event shape
(`JudgeEvent` in `judges/run_log.py`, mapped onto the canonical
`axiom_encode.run_log.v1` run log as a `judge` stage event) and one contract: a
judge that cannot reach a verdict emits a `judge_error` event and never a silent
pass (`error_event` is the only way to build one, and `validate_event_dict`
rejects an error without its cause). This page documents the statutory-fidelity
screen in depth and the other stages briefly. Every mechanism claim below points
at code or a test.

## Stages at a glance

| Stage | `judge_stage` | Runs on | Emits |
|---|---|---|---|
| Statutory-fidelity screen | `statutory_fidelity_screen` | TypeSafe System One (family `typesafe`) | Advisory verdict, per-kind probabilities, a cascade decision |
| Statutory-fidelity referee | `statutory_fidelity` | Claude (family `anthropic`) | Advisory verdict with located findings; the `needs-review` label |
| Grid adequacy | `grid_adequacy` | Claude | Untested boundaries as gaps with follow-up cells |
| Disposition | `disposition` | Claude plus arithmetic | Whether a causal claim reproduces on sampled records |
| Worklist pre-classifier | `worklist_preclassify` | Heuristics plus a Claude arbiter | Route to generate or skip-with-reason |
| Golden drift | `golden_drift` | Packaged regenerator | Drift between merged and regenerated modules |

The cross-family rule (`model_family` and `cross_family_problem` in
`judges/client.py`) refuses a judge whose model family matches the generator's
and refuses any model whose family it cannot classify. Families are
`anthropic`, `openai`, `google` and, for the screen, `typesafe` (model ids
starting with `jev`). Successful model calls record the judge model, the
generator model and token spend. Deterministic outcomes, such as the heuristic
pre-classifier and an insufficient-record disposition, have no judge model.
An error event always records its cause and records the model only when one
responded.

## Statutory-fidelity referee: marks and imports

Beside its four questions on branches, clauses, boundaries and amounts, the
referee (`judges/statutory_fidelity.py`) gets three more:

- Is each [requirement mark](validator-checks.md#requirement-marks) right? A
  wrong one is a `requirement_mark_wrong` finding. That includes a "No", an
  "Only" or an exception that stands beside the quote on the page and that the
  quote and the rule leave out: the validator doesn't see it.
- Is a mark missing? The finding is `requirement_mark_missing` and names the
  sentence. The validator never asks for a mark, so this finding is where a
  reader learns of it.
- Does the provision speak of every result that the artifact imports? If not, the
  finding is `untraceable_branch`.

The findings are advisory: they set the `needs-review` label and refuse nothing.
The referee runs only when somebody starts `judge-fidelity`. The reviewer of an
encode (`GENERALIST_REVIEWER_PROMPT` in `harness/validator_pipeline.py`) gets the
two questions on marks as well and reports them as non-blocking issues. An encode
with `--skip-reviewers` runs without it. If neither ran, nobody has judged the
marks: the validator looks only at their form and whether the quote is on the page.
The reviewer also gets the page around each quote, as the advisory finding
`rulespec:requirement-mark/context`. So do the four reviewers of `validate`, with the
general instruction for such findings: they can fail their review over a mark.

The screen below isn't asked about marks. In cascade mode a screen that skips the
referee also skips these questions.

## Statutory-fidelity screen

The screen (`judges/statutory_fidelity_screen.py`) runs before the
statutory-fidelity referee on the same inputs: the provision window, truncated
with `truncate_provision` exactly as the referee truncates it, and the generated
RuleSpec artifact. It calls TypeSafe System One through
`judges/system_one.py`, a typed-question client that sits beside the referee's
`JudgeClient`. TypeSafe describes its training as reinforcement learning for
calibrated decisions; reward and data undisclosed.

### What it asks

One `Choice` and five `Noul` questions (`build_state` and `build_questions`):

- `verdict`: a pass or flag choice, with a probability per label and a
  reported confidence.
- One `Noul` per fidelity finding kind: `unrepresented_clause`,
  `untraceable_branch`, `boundary_direction`, `amount_mismatch`. Each returns a
  probability in [0, 1].
- `faithful`: an overall faithfulness probability, recorded only.

A changed state shape or question text makes probabilities from different runs
incomparable, so the event records `screen.questions_version` and
`judge_prompt_sha256` (a digest of the state and questions actually sent).

### What it records

The event carries `judge_stage = statutory_fidelity_screen`, `advisory =
true` (hard-wired; the screen has no promoted form), the responding model id,
`judge_model_family = typesafe`, token usage, and under `attrs.screen`: the
policy mode and thresholds, every probability, latency in milliseconds, and the
cascade decision. On an error the event carries the policy, the questions
version, latency and the cascade decision, but no probabilities and, unless a
model responded, no model id.

Findings carry a kind and a probability and nothing else. System One returns
no clause reference, no rule path and no explanation, so both locators are
left empty rather than fabricated, the explanation says so, and the probability
lands in the canonical finding's `evidence` field as `probability=0.9700`. A
finding is emitted only for a kind whose probability reaches its configured
threshold. The verdict is `flag` when the choice is flag or any finding was
emitted, `pass` otherwise, and `error` when the client failed for any reason.

The screen never produces the `needs-review` label; `needs_review_label`
in `judges/statutory_fidelity.py` answers only for the referee's stage.

### Cascade policy

`ScreenPolicy` holds a mode and per-kind thresholds. `cascade_decision`
turns a screen event into a `CascadeDecision` that says whether the referee
should run and why:

| Situation | Referee | Reason |
|---|---|---|
| Screen errored | requested | `screen_error` |
| A configured kind has no probability | requested | `screen_incomplete` |
| Mode `advisory` (default) | requested | `advisory_mode` |
| Mode `cascade`, some kind at or above its threshold | requested | `threshold_exceeded` |
| Mode `cascade`, every kind below its threshold | skipped | `below_threshold` |

By default only `amount_mismatch` and `boundary_direction` carry a threshold.
The other two are recorded but never reported as findings or used by the cascade
unless a per-kind threshold is configured. Cascade mode refuses a policy with no
thresholds at all (`ScreenPolicy.__post_init__`), since that would skip the
referee on every artifact.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `TYPESAFE_API_KEY` | unset | Required. Missing key is a fail-closed `missing_api_key` error. Never printed or logged. |
| `AXIOM_JUDGE_SCREEN_MODE` | `advisory` | `advisory` or `cascade`. |
| `AXIOM_JUDGE_SCREEN_THRESHOLD` | `0.25` (placeholder) | Threshold for the cascade kinds. |
| `AXIOM_JUDGE_SCREEN_THRESHOLD_<KIND>` | unset | Per-kind override; also enables a record-only kind (for example `AXIOM_JUDGE_SCREEN_THRESHOLD_UNREPRESENTED_CLAUSE`). |
| `AXIOM_JUDGE_SCREEN_MODEL` | unset (SDK default `jev-latest`) | Pin a System One model id. The responding id is recorded regardless. |
| `AXIOM_JUDGE_SCREEN_TIMEOUT_SECONDS` | `30` | Per-request timeout. |
| `AXIOM_JUDGE_SCREEN_MAX_RETRIES` | `2` | SDK-side retries on transient failures. |
| `AXIOM_JUDGE_PROVISION_CHARS` | `24000` | Provision window, shared with the referee. |
| `AXIOM_GENERATOR_MODEL` | `gpt-5.6-terra` | Generator whose family the guard compares against. |

The `typesafe` extra pins the SDK: `pip install axiom-encode[typesafe]`
installs `typesafe-sdk==0.6.0`. The SDK is imported lazily, so the package and
its tests work without it; a missing SDK is a fail-closed `sdk_missing` error.

### Running it

```bash
axiom-encode judge-fidelity-screen --root rulespec-us --corpus-path axiom-corpus \
  --corpus-citation-path us/statute/26/32 --rule-file rulespec-us/us/statutes/26/32.yaml --json
```

```bash
AXIOM_JUDGE_SCREEN_MODE=cascade axiom-encode judge-fidelity --screen \
  --root rulespec-us --corpus-path axiom-corpus \
  --corpus-citation-path us/statute/26/32 --rule-file rulespec-us/us/statutes/26/32.yaml \
  --run-id <encode-run-id> --json
```

With `--screen`, `judge-fidelity` prints one JSON object with `screen`,
`cascade` and `referee` (null when the cascade skipped it). Both events append
to the run log when `--run-id` is given; the referee event also carries the
cascade decision under `attrs.screen_cascade`. `--screen-mode` overrides the
environment for one run.

Invalid policy settings make the CLI return exit status 2 before running either
judge. The library entry point `statutory_fidelity_screen.run()` instead handles
an invalid policy from the environment by returning a `judge_error` event whose
cascade decision requests the referee. That decision does not itself run the
referee.

### Placeholder threshold and the evidence behind it

The default threshold of 0.25 is a placeholder, marked as such in
`constants.py`. It was chosen on a small internal pilot in September 2026 whose
scores were not published, so this page gives none of its figures. No published
result supports 0.25 or shows what a cascade would miss there. The verifier
benchmark (`benchmarks/verifier/`) is the authority for the real threshold, and
has not set one yet.

The benchmark takes a clean module, plants one change in a copy, and asks a model
how likely each of the two is to have that kind of defect. "Clean" means that the
module passed the automatic checks, not that a person confirmed it. The
[published board](../benchmarks/verifier/boards/synthetic_us_v1/board.md) tests
`jev-1.13.0`. The screen uses `jev-latest` unless a model is set, and that may be
a newer model. The board has these figures for the three kinds of change that
match one of the screen's kinds, with 30 pairs of modules each:

| Planted change | The screen's kind | AUC | Found when at most 10% of clean modules are flagged |
|---|---|---|---|
| Amount changed | `amount_mismatch` | 0.998 | 100% |
| Boundary flipped, such as `>=` to `>` | `boundary_direction` | 0.924 | 73% |
| Condition dropped | `unrepresented_clause` | 0.753 | 50% |

- **AUC** is the chance that a changed module scores above a clean one: 1 is
  perfect, and 0.5 is a coin toss.
- **The last column** needs a cutoff: a module that scores above it is flagged.
  The board picks a cutoff for each row afterwards, so that at most 3 of that
  row's 30 clean modules are flagged. The three shares don't come from one
  setting.

The board can't set this screen's threshold:

- It gives no result at a cutoff of 0.25, and doesn't publish the cutoffs that
  it picked.
- Its questions are close to the screen's, but not the same. The amount and
  boundary questions differ by a few words, and the question about conditions is
  narrower. Each set is also asked alongside different questions.
- The planted changes are synthetic. The recorded real defects in
  `benchmarks/verifier/real_defects_v0/` include only 4 wrong amounts and 1 wrong
  boundary. A September 2026 run on an earlier version of them is held back,
  because many cases lacked the text that shows the defect (see "Boards" in
  [encodebench-verifier.md](encodebench-verifier.md)).

The calibration harness in `judges/calibration.py` can't set the value either:
its labels are the outcomes of the compile and CI gates, which a reader of
provision and artifact can't see.

### Limits

- Cascade mode is off by default. A cascade that skips the referee may miss a
  dropped condition: its kind, `unrepresented_clause`, has the weakest figures in
  the table above and carries no threshold.
- The cascade uses only the per-kind probabilities, not the pass or flag verdict.
  On the benchmark's board that verdict flagged 71% of the clean modules.
- The screen returns no location, so it cannot replace the referee's located
  findings; it can only decide whether to request them.

### Cost and latency

On the same board `jev-1.13.0` took a median of 0.19 seconds per case, and a case
cost about 0.013 cents at the price recorded in `benchmarks/verifier/pricing.json`.
Those are the benchmark's calls; the screen records its own latency and tokens in
each event.

### What the verifier benchmark must decide

- Whether the cascade may skip the referee at all, given how weakly dropped
  conditions are found and any other kinds the real-defect corpus surfaces.
- The threshold per kind on real defects, replacing the placeholder, and
  whether `unrepresented_clause` or `untraceable_branch` ever earn one.
- Whether the choice verdict or the `faithful` probability should join the
  cascade trigger.
- Whether the referee should run only on the triggered kinds, which would need
  a narrower referee prompt.
