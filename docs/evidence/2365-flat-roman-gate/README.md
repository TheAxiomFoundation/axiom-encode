# PR2365 flat direct Roman list gate evidence

PR #2365 opens the proof validator's flat direct Roman list path on one source record only: the 42 CFR 435.554 body that TheAxiomFoundation/axiom-corpus#1018 signs. `_FLAT_DIRECT_ROMAN_LIST_RECORDS` in `src/axiom_encode/harness/proof_validator.py`, a tuple of (SHA-256, length) pairs, lists that record, and the path opens only when both the source text and the record are exact `str` objects. On any other record the gate stays shut, and `_source_flattened_alpha_numeric_roman_coordinate_occurrences` runs main's code. This note records the checks behind that design. The author ran them locally; they are not signed attestations.

## The listed bytes are the bytes the validator receives

- **Source.** axiom-corpus#1018 at commit `04624cf83425b96451ffc4bbfca6bb7bf26a9a09` adds the corpus version `2026-06-29-cms-2454-ifc-42-cfr-435-community-engagement-corrected-r2026-07-24-self-contained-r2026-11-26-fr-page-markers`. The commit holds that version's lock and its signed ingest manifest, and both pin the provisions file at SHA-256 `ce06ea8480732f5127c37c61487428eae6d6af8d08fd3c8ccd84c700ba7356df`. The repository does not track `data/`, so the file itself is not in the commit; the local build of #1018's branch that was signed has that hash.
- **Row.** Row 5 of that file is the unique row with `citation_path` `us/regulation/42/435/554`. Its body is 8,649 characters, and its UTF-8 bytes hash to `1edf90a97135cdf21fb051c3cf55fbebff88b892480e70e0e601243e658e5751`. That is the one entry in `_FLAT_DIRECT_ROMAN_LIST_RECORDS`.
- **What the validator receives.** The validator's source text is the corpus row's proof evidence text: the body, then each `metadata.source_history` segment, joined by `PROOF_EVIDENCE_SEGMENT_SEPARATOR`. The proof pass splits the text on that separator and hashes each record. This row has no `source_history`. When a proof atom cites the section path `us/regulation/42/435/554`, as all 58 atoms of the retained candidate do, the resolver passes the body unchanged. An atom that cites a subsection path has no row of its own here, so the resolver passes a slice of the body, which does not match the hash: that atom gets main's verdict.
- **Not yet checked.** A release-bound resolve, through the release that rulespec-us will pin, cannot run until #1018's version is published in a release. At the rulespec-us re-pin, resolve `us/regulation/42/435/554` through the pinned release and compare the record's SHA-256 with the listed one. If they differ, the gate stays shut and main's verdict holds: the change fails closed.

`tests/fixtures/proof-roman-435-554/` keeps the exported row bytes, the body (`source.txt`), the rejected candidate and its companion, with `provenance.json` recording each hash. `tests/test_flat_direct_roman_list_gate.py::test_listed_record_is_the_signed_public_435_554_body` checks those hashes against the listed constant.

## The owners come from eCFR's hierarchy

The owners were derived from eCFR's paragraph hierarchy, not from the validator's output. The source was the eCFR renderer for 42 CFR 435.554 on 2026-11-24: `https://www.ecfr.gov/api/renderer/v1/content/enhanced/2026-11-24/title-42?part=435&section=435.554`. It was retrieved on 2026-11-27 at 11:18Z, and the response had SHA-256 `18c6c9565f2f26df4fb3dfa93961be39324155b56c52c3f03140d2c6a3396fa2`. eCFR text is public domain. For each rendered paragraph whose id ends in a Roman designation, the owner is the id's designated levels before it. The offset is the unique match of the paragraph's marker and first six words in the signed body.

| eCFR paragraph id | Owner | Offset |
|---|---|---:|
| `p-435.554(a)(Caretaker relative)(i)` | (a) | 434 |
| `p-435.554(a)(Caretaker relative)(ii)` | (a) | 642 |
| `p-435.554(a)(Caretaker relative)(iii)` | (a) | 758 |
| `p-435.554(a)(Caretaker relative)(iv)` | (a) | 866 |
| `p-435.554(c)(3)(i)` | (c)(3) | 3,632 |
| `p-435.554(c)(3)(ii)` | (c)(3) | 4,898 |
| `p-435.554(c)(5)(i)` | (c)(5) | 5,447 |
| `p-435.554(c)(5)(ii)` | (c)(5) | 6,930 |

The branch's occurrences on the listed body are exactly these eight (owner, marker, offset) triples. Main's are none. `test_listed_record_owners_are_ecfrs_paragraph_hierarchy` compares the branch's occurrences with `provenance.json`'s eCFR-derived list.

(a)(i) to (a)(iv) sit inside the undesignated definition "Caretaker relative" in paragraph (a). eCFR's id names that term as a level; a citation does not, so the owner drops it, and an excerpt from (a)(ii) is in scope for `42 CFR 435.554(a)(ii)`.

## Every other source keeps main's verdict

- **The gate.** `_flat_direct_roman_list_record_is_listed` refuses any record that is not an exact `str`, then compares the record's length, then the SHA-256 of its UTF-8 bytes (`surrogatepass`), with the one listed entry, calling `str.__len__` and `str.encode` directly. The flat pass also checks that the source text is an exact `str` before it consults the gate. When either check fails, the loop runs main's code: no direct-list state is set, so every direct-list branch is skipped.
- **Why a tuple.** Round 5 of the review found that `gc.get_referents` exposed the dict behind the earlier `MappingProxyType`, so code in the same process could add its own digest and open the path on other text. A tuple of string and integer pairs has no mutable part to reach that way; `test_the_list_has_no_mutable_part` runs round 5's input against it. Code that rebinds the module attribute or replaces a function can change any check, as the tests' own monkeypatches do, and is outside what the gate guards.
- **Why exact strings.** Round 4 of the review found that a `str` subclass whose own `encode` returns the listed bytes passed the hash while the patterns read other text: `(a) Scope:\n(i) One.\n(ii) Two.` padded to 8,649 characters got owners for (i) and (ii) under (a), where main gives none. A subclass can also override `split`, so the records and offsets the pass sees need not be the source's text. With both checks, that input, a plain subclass holding the listed body, and a source whose `split` returns the listed body all get main's owners. The resolver builds the validator's source text with `str.join` (`proof_evidence_text` in `src/axiom_encode/corpus_resolver.py`), which returns an exact `str`, so the signed body still opens the path.
- **Differential.** `_source_flattened_alpha_numeric_roman_coordinate_occurrences` was run at main 7505f7d89 and at this branch on three sets of inputs:
  - every local corpus body (101,717) and #1018's 14 successor bodies;
  - 42,043 texts from the round-3 review's metamorphic check: each body with a line-initial Roman header (deduplicated, up to 200,000 characters), as stored and re-rendered in that check's layouts and prefix modes;
  - 3,924 splices: the real 435.554(a) text up to its (b), joined to the (b)-onward tail of 436 donor records, in 9 layouts.
  The outputs differ on one successor body and one variant, and each of those is the listed body. They agree on every other input. The run was repeated after the exact-string checks and after the change to a tuple, with the same result each time.
- **Replay benchmark.** `snapshot --base-ref origin/main` adds the case `local-435-554-flat-roman-20261127` and changes no existing case. The replay runs the complete-source-unit checks, not the proof validator's scope check, though some of its evidence certifiers call into the proof validator. Across all 66 fixtures, the gate was consulted 72 times, all in `local-t2036-country-case-selection-20261113`, and never opened. With the list emptied, every fixture's findings were identical. On the new fixture the gate was never consulted: the fixture records the candidate's two companion-test findings, which are the same on main and this branch. The gate's effect on that candidate is pinned by `test_retained_candidate_clears_the_scope_finding_and_keeps_its_page_rule` and `test_retained_candidate_keeps_its_scope_finding_when_unlisted`.
- **Tests.** `tests/test_flat_direct_roman_list_gate.py` checks that each of these leaves the record unlisted: a substitution at every position (`x`, or `y` for an `x`), the deletion of every character, a space inserted before every character, a trailing newline, and an unpaired surrogate. It also checks that sampled changes get main's owners, that round 3's three confirmed wrong-owner inputs are unlisted and rejected as main rejects them, and that round 4's `str` subclass inputs get main's owners.

## Flip condition

If a second source needs this path, revisit the design rather than lengthen the list. 42 CFR 435.558 does not need it: on #1018's normalized rows, main already resolves every 435.558 case.
