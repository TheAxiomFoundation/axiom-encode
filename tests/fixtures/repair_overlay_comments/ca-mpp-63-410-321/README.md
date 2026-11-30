# California MPP 63-410.321 companion test

A companion test file whose header comment sits directly above its first case,
the layout of 51 of the 96 rulespec-us test files that carry comments at
`475bff33`. The repair overlay keeps a header above the model's first case and
restores a left-out case from the baseline without its comments, so a
replacement that leaves out this first case must not carry the 11 header lines
to the restored case at the end of the file (axiom-encode#2376).

- `baseline.test.yaml` is `us-ca/regulations/mpp/63-410/321.test.yaml` from
  TheAxiomFoundation/rulespec-us at commit
  `475bff3308d583be03062c924f75e1f0bae01281`. No byte was edited.
- Git blob id: `67acab3598bba463fac3b3a0f84beb5586ffb8b8`.
- SHA-256: `b127b0d26157b6e88a4c185a5593a36784f10ff74a9b7ec64a2fff66164f79cb`.

`tests/test_repair_overlay_keeps_comments.py` derives the model's replacement
from these bytes in the test itself: the first case is left out and the
header is kept, rewritten or left out.
