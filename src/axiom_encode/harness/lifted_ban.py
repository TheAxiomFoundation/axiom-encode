"""A ban on taking part that "unless" lifts, and outputs that state the ban (#3213).

"No individual may participate as a member of more than one household, unless C": C
lifts the ban. Only the printed openings in ``_PRINTED_BAN`` are read so. Any other
sentence has the direction that ``source_completeness`` gives it.
"""

from __future__ import annotations

import re


class LiftedBan(str):
    """ "enable", where the exception lifts a ban, such as "No person is eligible"."""


class PrintedBan(LiftedBan):
    """The same for one of the printed openings below."""


_WHO = r"(?:individual|person|household|family)"
_PRINTED_BAN = re.compile(
    # The start of the text or of a sentence, and clause markers such as "(b)" or "B.".
    r"(?:\A|[.;]\s+)(?:\(?\w{1,4}[.)]\s+)*"
    rf"(?:no\s+{_WHO}\s+(?:may|shall)|"
    rf"(?:an?\s+{_WHO}|(?:individuals|persons|households|families))\s+"
    r"(?:(?:may|shall|must)\s+not|cannot))\s+"
    r"(?:participate|receive|be\s+certified)\b"
    # Another verb or condition before the exception could own it.
    r"(?:(?!\b(?:may|shall|must|will|can|cannot|is|are|if|when|where|except|unless)\b)"
    r"[^.;:])*\Z",
    flags=re.IGNORECASE,
)
# The ban in an output's name: "participation_barred", "person_barred_for_...",
# "individual_may_not_be_certified", but not "prohibited_transfer_made".
_BAN_IN_NAME = re.compile(
    r"(?<!not_)(?<!never_)(?<!longer_)(?:barred|prohibited)"
    r"(?=\Z|_(?:after|as|because|by|for|from|in|over|to|under|while)_)|"
    r"(?:\A|_)(?:(?:may|shall|must)_not|cannot)_(?!only_)"
)
_BAN_IN_DESCRIPTION = re.compile(
    r"(?<!who )(?<!that )(?<!which )\b(?:is|are|becomes?)\s+(?:barred|prohibited)\b",
    flags=re.IGNORECASE,
)


def is_printed_ban(text: str) -> bool:
    """Whether the words before "unless" are one of the printed bans."""

    return _PRINTED_BAN.search(text) is not None


def name_states_ban(normalized_name: str) -> bool:
    return _BAN_IN_NAME.search(normalized_name) is not None


def description_states_ban(output_clause: str) -> bool:
    return _BAN_IN_DESCRIPTION.search(output_clause) is not None
