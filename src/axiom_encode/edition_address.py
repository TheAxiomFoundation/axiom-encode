"""The place in the law that an address with an edition names.

A paragraph can be stored a second time under an address with an edition at its end,
such as ``us/regulation/7/273/7/b/1--edition-2026-04``. It's a unit of its own:
whatever compares, stores or counts addresses takes the whole address. Only its
title, section and paragraph are read as in the address without the edition.
"""

from __future__ import annotations

import re
from pathlib import Path

_EDITION = r"--edition-[0-9]{4}-(?:0[1-9]|1[0-2])"
_LABELS = r"(?:/(?:(?!--edition)[^/\s])+)+"
_WITH_EDITION = re.compile(
    rf"(?P<place>(?:us/(?:statute|regulation)|us:(?:statutes|regulations)){_LABELS})"
    + _EDITION
)
_FILE_WITH_EDITION = re.compile(
    r"(?P<place>(?:.*/)?us/"
    rf"(?:statutes/[0-9]+[a-z]?|regulations/[0-9]+-cfr){_LABELS}){_EDITION}"
    r"(?P<suffix>(?:\.test)?\.ya?ml|)",
    flags=re.DOTALL,
)


def place_in_the_law(address: str) -> str:
    """The address without the edition at its end; any other address as it is.

    Only the address of a federal statute or regulation, or of its rule file, is read
    so. One edition counts, and only at the end.
    """

    match = _WITH_EDITION.fullmatch(address or "")
    return match["place"] if match else address


def own_address_as_place(text: str, address: str) -> str:
    """``text`` with the unit's own address in it written without its edition.

    The address of another edition, the one without an edition, and an address that
    goes on behind the edition (``/i``) stay as they are.
    """

    place = place_in_the_law(address)
    if place == address:
        return text
    return re.sub(rf"(?<![\w:/-]){re.escape(address)}(?![\w/-])", place, text)


def labels_at_their_place(address: str, labels: tuple[str, ...]) -> tuple[str, ...]:
    """The paragraph labels below ``address``, the last one without its edition."""

    base = place_in_the_law(address.strip("/"))
    whole = place_in_the_law("/".join((base, *labels)))
    return tuple(whole.removeprefix(base).split("/")[1:])


def file_at_its_place(path: Path) -> Path:
    """The path that a federal rule file has without the edition in its name.

    The path has to name the jurisdiction (``us/statutes/…``): a State can have the
    same title numbers.

    For reading the title, section and paragraph out of a path, and for finding the
    rule files below it. No file has to be there.
    """

    match = _FILE_WITH_EDITION.fullmatch(path.as_posix())
    return Path(match["place"] + match["suffix"]) if match else path
