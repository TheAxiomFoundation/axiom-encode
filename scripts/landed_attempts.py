"""Write the modules on RuleSpec main as attempts for the central queue.

A thin entry point: the code is ``axiom_encode.encode_queue.landed``. It reads
one commit of a rulespec-<country> git repository with git only and writes a
runner results file for ``queue attempts publish --results
rulespec-main=FILE``; ``--dry-run`` prints the counts and writes nothing. See
docs/central-encode-queue.md, "Landed modules".

Exit 0: done. 1: refused (a bad module file or citation, or a git error).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from axiom_encode.encode_queue.landed import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
