# Arizona FAA5 utility block 6 replacement baseline

The module and companion test that a replacement re-encode of
`us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-6` (Arizona
DES FAA5 manual, public text) starts from. The signed re-encode in
rulespec-us#2669 started from these bytes and its applied module lost all
three comment lines (axiom-encode#2376).

- `baseline.yaml` is `us-az/policies/des/faa5/na-utility-expenses-and-allowances/block-6.yaml`
  and `baseline.test.yaml` is the companion `block-6.test.yaml`, both from
  TheAxiomFoundation/rulespec-us at commit
  `475bff3308d583be03062c924f75e1f0bae01281`. No byte was edited.
- Git blob ids: `e8ed03d17a63978aeb607426967efff3319e66e9` (module) and
  `707ce98cf577ded4348d4db1490dafdd5cf9954c` (tests).
- SHA-256: `e3ef4f1753e19f64c2338929a89a569a561b7b256f4ed7c5cbf39a1704a6c938`
  (module) and `a2534b2ba5a3d396569b3ac1382ce22071dee98b28309063ab8d82b05ca390ec`
  (tests).

- `source_attestation.json` is the `source_attestation` object of
  `.axiom/encoding-manifests/us-az/policies/des/faa5/na-utility-expenses-and-allowances/block-6.json`
  at the same commit, written with sorted keys and two-space indentation
  (values unchanged). The end-to-end test stamps with it as `encode --apply`
  does.

`tests/test_repair_overlay_keeps_comments.py` derives the model's replacement
from these bytes in the test itself, with the edits the run's findings asked
for.
