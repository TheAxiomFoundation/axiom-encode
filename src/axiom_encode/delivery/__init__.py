"""Delivery measurement: one fact layer for encoding progress and projection.

Read-only. Nothing here writes to a RuleSpec repository, the corpus, the queue
or a database.

- :mod:`.config` loads the one config file of programs, milestones, regime
  breaks and the minimums below which no date is shown.
- :mod:`.dimensions` computes the dimension block of one unit.
- :mod:`.scope` reads program-bundle membership (Tier 1) and the corpus units
  under it, at a chosen corpus revision.
- :mod:`.units` is the one definition of an encode unit: the largest row
  inside the size limits, with the long and the short rows reported apart.
- :mod:`.landings` replays the first-parent history of a RuleSpec repository
  into "unit done" events (main merge committer time).
- :mod:`.projection` turns weekly landed counts into P50/P80 dates, or into
  "no date" with the reason.
- :mod:`.compare` refuses cross-version rate comparisons on unequal unit mixes.
- :mod:`.backtest` fits at a past cutoff and scores against what happened,
  next to a naive linear-pace baseline.
"""
