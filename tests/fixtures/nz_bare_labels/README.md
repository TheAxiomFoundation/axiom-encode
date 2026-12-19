Unless an entry below names another release, these verbatim bodies come from
the pinned `nz-rulespec-2026-07-25` release,
manifest `fec362b985739f27910f0e950fc03e298528a42cdff6f694b19c9ed0850c8405`.
Sections 71, 72 and 74 are from the Social Security Act 2018
(`nz/statute/act/public/2018/0032/section/{71,72,74}`). The Schedule 4 Part 8
clause `LMS118454` demonstrates inline pipe-delimited table labels, which
must retain their numeric demands rather than being treated as bare markers.

`property_relationships_s16.txt` is section 16 of the Property (Relationships)
Act 1976 (`nz/statute/act/public/1976/0166/section/16`) from the same release.
It preserves the computation chapeau and its first child operands.

`property_relationships_s1g.txt`, `property_relationships_s20b.txt` and
`property_relationships_s21d.txt` preserve three complete computation excerpts
from the same Act and release. Their punctuation clauses span introductory
text or multiple bare-labelled children, all of which must remain represented
in the formula gate.

`property_relationships_s45.txt` is section 45 of the same Act
(`nz/statute/act/public/1976/0166/section/45`). Its ambiguous numeric outline
must retain the $2,000 fine when the standalone numeric lines are demanded.

`schedule1_part8_clause93.txt` is Schedule 1 Part 8 clause 93 of the Social
Security Act 2018 (`nz/statute/act/public/2018/0032/schedule/1/part/8/clause/93`).
Its detached `Amendment Act` definition tests capitalized definition boundaries.

`gst_s8.txt` is section 8 of the Goods and Services Tax Act 1985
(`nz/statute/act/public/1985/0141/section/8`) from the same release. It preserves
two calendar day operands and a packaging count that suppressed the distinct
$1,000 amount in the original numeric collector before its final filtering.
This eleventh fixture is the complete 8,364-character body from row 472 of
`2026-06-16-rulespec-nz-pco.jsonl`, whose artifact SHA-256 is
`e18cbb943d3055b93528989afaec4816fd13b4dadc1945a3fde35ffd16a3fd42`.
The exact body SHA-256 is
`ce41e1fb0af748986bbc3175cb832f0b4546ce9ffd4eb9b6c701798505cb9908`.

`income_tax_sdg18.txt` and `income_tax_seb19.txt` are complete bodies of
Income Tax Act 2007 sections DG 18 and EB 19
(`nz/statute/act/public/2007/0097/section/{dg-18,eb-19}`), from rows 4000
and 4179 of the same June artifact. Their ambiguous outlines must preserve
the existing root and formula boundary owners, complete conditions, and
distinct repeated amounts. Physical boundary deduplication requires a
positively authenticated bare outline; it never changes this fallback.
Their body SHA-256 values are, respectively,
`146ba6bb66d83c3e7542983805223ae01cd234e9ba5602f988aa241e0c2cba0b` and
`e5b7ca6907ad58193ee700d230f62dcc202592094cca709573eb1980eac05c1a`.

`s220.txt` is section 220 of the Social Security Act 2018
(`nz/statute/act/public/2018/0032/section/220`). It is the excerpt the NZ
harness regressions have quoted since #1992, from the same
`nz-rulespec-2026-07-25` release. It matches that release's row
`nz/statute/act/public/2018/0032/section/220` byte for byte, apart from the
trailing newline this file adds. Its body SHA-256 (with the trailing newline) is
`ea0294e80f9b5df3c2402fe02e46ce9a60308bc32bef91a9d1b0cf8ad651aca4`. Its
subsection (1) cites `subsection (2)`. Under a complete-section path that
citation lets `bare_outline` own roots 1 and 2; root 3 follows the highest
cited subsection, so its label stays an obligation.

`nz_harness_defect_receipts.json` holds the replay receipts for both NZ
harness fixes. For the outline admission: every `.txt` fixture under
`tests/fixtures`, read under one complete-section path per jurisdiction, with
the body hash, the outline from the pinned base module and from the current
one, and, where they differ or for these NZ bodies, both numeric recalls. For
the counterfactual gate: the count of fixture clauses compared and every
clause whose conjunctive fact gates differ. Regenerate it with
`uv run python scripts/nz_harness_defect_receipts.py --write`. The tests
`tests/test_nz_s220_self_cited_outline.py` and
`tests/test_nz_counterfactual_ceteris_paribus.py` replay it and require that
only `s220.txt` and `amendment_2026_0054_s15_clause6a.txt` change.

`amendment_2026_0054_s15_clause6a.txt` is replacement clause 6A of Schedule 4,
Part 7 of the Social Security Act 2018, as quoted by section 15 of the
amending Act 2026/54 (`nz/statute/act/public/2026/0054/section/15`), the
Social Security (Jobseeker Support and Accommodation Supplement) Amendment Act
2026, assented on 3 September 2026. Unlike the bodies above, it comes from the
`nz-rulespec-2026-10-20` release, which carries ingest scope
`2026-10-20-rulespec-nz-pco`; the July release predates the Act. It is the `6A` row of the
`REPLACEMENT_TABLE` excerpt that the NZ harness regressions have quoted since
#1992; it was not re-read from the corpus when this file was added. Its body
SHA-256 (with the trailing newline) is `82263c4886395f02eda335092c6a530dabbdd73d6dd35ad4eaa18d4a9c71163e`. Its
"(and their other circumstances were unchanged)" holds a counterfactual rate
fixed and is not a fact the encoder must prove.

## NZ numeric recall round 2

`nz_numeric_recall_round2_receipts.json` records the complete-source-unit
replay for NZ provision references and programme titles. Each unit includes
its corpus citation, body hash, candidate ref and module, counts by registered
check, and the values and source code-point offsets of dropped findings. The
first offset is the location reported by the analyzer. A second offset, where
present, records another occurrence of the dropped value in the base inventory.
An additional proven span identifies a citation already absent from that
inventory. The head commit is `null` because the replay ran on an uncommitted
worktree. Its validator source SHA-256 identifies the code tested. The corpus
bodies are held outside this repository, so no test replays this receipt.
Synthetic tests cover the same evidence and fail-closed cases.

## NZ paired cases round 2

`nz_paired_cases_round2_receipts.json` records the complete-source-unit replay
for NZ external provision reservations and cited-provision counterfactuals.
It lists the corpus and candidate provenance,
the replayed body SHA-256, and before and after counts by registered check for
each available unit. It also records the source code-point offsets of each
dropped finding or removed condition. The encoder head is `null` because the
replay used an uncommitted worktree, identified by its validator source SHA-256.
No test replays this receipt because its source bodies are held outside the
repository. Synthetic tests cover the corresponding evidence and refusal cases.

## NZ list-introducing conditions round 3

`nz_list_cue_round3_receipts.json` records the 20-unit complete-source-unit
comparison for NZ list-introducing conditions. The replay found no changes, so
the changed-units map is empty. Changed-unit entries carry corpus and candidate
provenance, check counts, body hashes and whole-chapeau code-point offsets.
The encoder head is `null` for the uncommitted replay and the validator source
SHA-256 identifies the code tested. No test replays the receipt because its
source bodies are held outside the repository. Synthetic tests cover the
conditions under which child pairs can witness the chapeau.

## NZ sole-row companion witnesses

`nz_sole_row_witness_round2_receipts.json` records the before and after
complete-source-unit replay for sole-row companion cases. It lists the corpus
and candidate provenance, body hashes, counts by registered check, and
source code-point offsets for the removed condition entries. The encoder head
is `null` because the replay used an uncommitted worktree. Its validator source
SHA-256 identifies the code tested. The source bodies live outside the
repository, so no test replays the receipt. Synthetic tests exercise the row
shape and its flat-case equivalent.
