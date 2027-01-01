"""Sections whose words differ between two corpus copies of the same law.

The attestation carry stops a signed file when a section that its texts name has
other words in the new release. An entry here says that independent readers compared
one such pair of texts and that the law is the same, so the file carries. Each entry
holds for exactly these two texts: any other word in either of them, and it no longer
applies. Words that the new text adds can be new law, so there is no entry by kind
of change, only by pair.

``old_sha256`` and ``new_sha256`` are the sha256 of the section's text in each
release without white space, in UTF-8 (:func:`section_words_sha256`).
"""

from __future__ import annotations

import hashlib
import re
from typing import NamedTuple


class ReviewedSectionChange(NamedTuple):
    section: str
    old_sha256: str
    new_sha256: str
    reason: str
    checked_by: tuple[str, ...]


_READINGS = (
    "Claude, first reading, January 1, 2027",
    "Claude, independent second reading, January 1, 2027",
    "Claude Opus 5.6, independent reader, January 1, 2027",
)


def section_words_sha256(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()


REVIEWED_SECTION_CHANGES: tuple[ReviewedSectionChange, ...] = (
    ReviewedSectionChange(
        section="us/regulation/7/273/2",
        old_sha256="0f1f4326cce53f42314d6c5d984d54f829938344162d6dff48fd11f1717aae45",
        new_sha256="596fc52dbb1b3fec19df2728e916dbcaf77c0f158c3e06a85e9bed78b5bd9b01",
        reason=(
            "The rows of both copies give April 29, 2026. The older copy "
            'lacks the paragraph behind (i)(4)(i)(B) from "State agencies also may '
            'verify factors other than identity, residency, and income", and the '
            "editorial note at the end. The yearly editions of 2016, 2020 and 2025 "
            "print the same paragraph."
        ),
        checked_by=_READINGS,
    ),
    ReviewedSectionChange(
        section="us/regulation/7/273/8",
        old_sha256="5c38d8359342d6d74b689017cc2b316de9d8af4dee254cadfe26acc8465ce185",
        new_sha256="1908a42409b490711247a4ed0bb05cef9b6ff97a95c553569415912b381bdaba",
        reason=(
            "The rows of both copies give April 29, 2026. The older copy "
            "lacks the table of the periods of disqualification in (h)(4) and the "
            "editorial note at the end. The yearly editions of 2016, 2020 and 2025 "
            "print the same table."
        ),
        checked_by=_READINGS,
    ),
)


def is_reviewed_change(section: str, old_text: str, new_text: str) -> bool:
    """Whether this pair of texts of the section is on the reviewed list."""

    pair = (section, section_words_sha256(old_text), section_words_sha256(new_text))
    return any(change[:3] == pair for change in REVIEWED_SECTION_CHANGES)
