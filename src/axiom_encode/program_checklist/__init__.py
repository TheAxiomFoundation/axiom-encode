"""Read-only program checklist: one scorecard per program, from recorded facts.

The scorecard answers six questions for a program, with validation between
them: scope, have, rules of encoding, conformance, compiles and served, plus
validation (tests, oracle coverage, reviewer results, household cases). Every
count comes from a file or a repository state given as input; nothing is
encoded, signed, compiled or written to a repository here.
"""
