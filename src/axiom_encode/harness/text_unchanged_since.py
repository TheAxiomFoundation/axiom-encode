"""The corpus proof that a row's text stood unchanged since a date (#2212).

An eCFR row can carry ``metadata.text_unchanged_since``. The corpus compared
the publisher's version of the section on every date of eCFR's change list and
wrote the first day of the unbroken period in which the paragraph, its place
and the text above it are the row's text. The comparison is the corpus's: this
module cannot repeat it. It reads the field from a row of the signed release
and checks its form.

The date is a fact about text: "in force at least since". It is not an
effective date and does not say that the rule was the law. A statute can
override a regulation whose text did not change; that is a separate check.

Every value that this reader does not know is no proof. A new comparison
method, another publisher or another key needs a reviewed change here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from typing import Any
from urllib.parse import urlsplit

FIELD = "text_unchanged_since"
#: The comparison methods that the corpus writes for eCFR rows.
COMPARED_KINDS = ("ecfr-renderer-paragraph-blocks",)
COMPARED_TEXTS = (
    "paragraph_with_the_text_above_it",
    "section_without_its_notes",
)
PUBLISHER_HOST = "www.ecfr.gov"
_FIELDS = frozenset(
    {
        "date",
        "through",
        "compared_version",
        "change_list",
        "compared",
        "start_of_history",
    }
)
_VERSION_FIELDS = frozenset({"kind", "renderer_url", "content_sha256", "retrieved"})
_CHANGE_LIST_FIELDS = frozenset({"url", "retrieved", "sha256"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)


def _iso_date(value: object) -> date | None:
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _is_publisher_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return parts.scheme == "https" and parts.netloc == PUBLISHER_HOST


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _member(value: object, known: tuple[str, ...]) -> bool:
    return isinstance(value, str) and value in known


def read_text_unchanged_since(
    metadata: Mapping[str, Any], *, source_as_of: date | None
) -> date | None:
    """The proved date of one corpus row, or ``None`` when it proves nothing.

    The value must be one object with exactly the known keys, the period must
    end on the row's own capture day (``source_as_of``), and it must not start
    after it.
    """

    value = metadata.get(FIELD)
    if not isinstance(value, Mapping) or set(value) != _FIELDS:
        return None
    version, changes = value["compared_version"], value["change_list"]
    if not isinstance(version, Mapping) or set(version) != _VERSION_FIELDS:
        return None
    if not isinstance(changes, Mapping) or set(changes) != _CHANGE_LIST_FIELDS:
        return None
    if not (
        _member(version["kind"], COMPARED_KINDS)
        and _member(value["compared"], COMPARED_TEXTS)
        and isinstance(value["start_of_history"], bool)
        and _is_publisher_url(version["renderer_url"])
        and _is_publisher_url(changes["url"])
        and _is_digest(version["content_sha256"])
        and _is_digest(changes["sha256"])
        and _iso_date(version["retrieved"]) is not None
        and _iso_date(changes["retrieved"]) is not None
    ):
        return None
    since, through = _iso_date(value["date"]), _iso_date(value["through"])
    if since is None or through is None or through != source_as_of or since > through:
        return None
    return since
