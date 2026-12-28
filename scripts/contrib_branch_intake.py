"""Read contributor candidate branches of rulespec-us into review-intake records.

A thin entry point: the code is ``axiom_encode.encode_queue.contrib_intake``,
beside the contributor kit that writes these branches, so that it reuses the
kit's branch naming, the promotion lane's admission scope rule and the review
record reader instead of copies. See docs/contributor-encode-queue.md, "What
happens after publish".

Exit 0: every branch accepted or already harvested. 1: a branch was refused.
2: the intake could not run.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from axiom_encode.encode_queue.contrib_intake import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
