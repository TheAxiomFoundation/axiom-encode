# Arizona FAA5 utility block 11 replacement baseline

The module that a replacement re-encode of
`us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-11` (Arizona
DES FAA5 manual, public text) starts from. The signed re-encode in
rulespec-us#2668 started from these bytes and its applied module lost all nine
comment lines (axiom-encode#2376). The nine lines sit between `module:` and
`inputs:`, so they are the comment lines directly above `inputs:`.

- `baseline.yaml` is `us-az/policies/des/faa5/na-utility-expenses-and-allowances/block-11.yaml`
  and `baseline.test.yaml` is the companion `block-11.test.yaml`, both from
  TheAxiomFoundation/rulespec-us at commit
  `475bff3308d583be03062c924f75e1f0bae01281`. No byte was edited.
- Git blob ids: `80457209b2cb9723d9df9c91399c8ac0d761131f` (module) and
  `efbe3f77559595e628459dee9d8da65c77ae7a08` (tests).
- SHA-256: `766feff5256049f0c6fb62090448d06878c585c392dacd52327db1c3db035b6f`
  (module) and `4f09811d7ed2e1b55d640d301beeef41e8cdbbe9559212e4b919c2386a5eba83`
  (tests).
- `source_attestation.json` is the `source_attestation` object of
  `.axiom/encoding-manifests/us-az/policies/des/faa5/na-utility-expenses-and-allowances/block-11.json`
  at the same commit, written with sorted keys and two-space indentation
  (values unchanged). The end-to-end test stamps with it as `encode --apply`
  does.

The tests file writes three input keys longer than 128 characters as explicit
`? key` / `: value` pairs: that is how PyYAML's dumper writes long keys.

`tests/test_repair_overlay_keeps_comments.py` derives the model's replacement
from these bytes in the test itself: it keeps some of the notes, drops others,
adds one, and leaves out the unchanged `inputs:` key, which the overlay
restores from this baseline.
