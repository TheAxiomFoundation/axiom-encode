"""The connection between the closed core and the shipped packs.

`axiom_encode.pack_registry` validates packs and selects them; it imports no
reader. This module is the one place where the core asks "which packs apply
to this target" and loads the reader that a selection names. The prompt
builder and the completeness reader call it; nothing else does.

Fail closed. A pack that does not load, a pack that the core expects and
that is missing, a reader module that does not import, a reader that lacks
an interface function, and a reader that returns something other than a
`ReaderResult` all raise `PackError`. None of them falls back to the core
reader: a silent fallback would hide every branch that the pack reader
exists to show.

A target with no pack gets ``None`` from every function here, and the core
then does exactly what it did before packs existed.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from types import ModuleType

from axiom_encode.pack_registry import (
    PackError,
    PackRegistry,
    PackSelection,
    ReaderResult,
    load_registry,
    normalize_citation_path,
    pack_directory_name,
)

# Packs that this core was built with. Core code still holds text that
# belongs to these packs (the Taiwan paragraph checklist), so a wheel
# without them is refused, not read as "no pack applies".
REQUIRED_PACK_IDS: tuple[str, ...] = ("tw",)

# The functions that a reader module must have for each capability that its
# pack declares. `reads_path` is required of every reader.
READER_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "structure": ("read_structure",),
    "citation_grammar": ("read_source_citations",),
    "branch_citation": ("branch_citation", "branch_level_label"),
}
_READS_PATH = "reads_path"


@lru_cache(maxsize=1)
def shipped_registry() -> PackRegistry:
    """The registry of the packs in this wheel, loaded once."""
    registry = load_registry()
    present = {pack.id for pack in registry.packs}
    missing = [pack_id for pack_id in REQUIRED_PACK_IDS if pack_id not in present]
    if missing:
        raise PackError(f"required packs are missing: {', '.join(missing)}")
    return registry


@lru_cache(maxsize=4096)
def _select(citation_path: str) -> PackSelection | None:
    try:
        segments = normalize_citation_path(citation_path)
    except PackError:
        return None
    if "/".join(segments) != citation_path:
        return None
    return shipped_registry().select(citation_path)


def select_packs(corpus_citation_path: object) -> PackSelection | None:
    """The packs for a target, or ``None`` for a path that is not canonical.

    The core passes citation paths as it holds them: an empty string for a
    caller with no path, and sometimes a path with outer space. Only the
    canonical spelling of a path (no outer space, no outer `/`, valid
    segments) is a pack target. Any other value gets no pack, as before
    packs existed. A registry or selection failure is not swallowed, and is
    not remembered: the next call fails again.
    """
    if not isinstance(corpus_citation_path, str) or not corpus_citation_path:
        return None
    # Load (or refuse) the registry before the path is judged, so that a
    # broken registry refuses every target, not only the canonical paths.
    shipped_registry()
    return _select(corpus_citation_path)


def pack_prompt_section(corpus_citation_path: object) -> str:
    """The "Pack guidance" prompt section of a target, or ``""``."""
    selection = select_packs(corpus_citation_path)
    return "" if selection is None else selection.prompt_section()


@lru_cache(maxsize=None)
def _reader_module(pack_id: str) -> ModuleType:
    pack = next(pack for pack in shipped_registry().packs if pack.id == pack_id)
    if pack.reader_module is None:
        raise PackError(f"pack {pack_id} declares no reader")
    name = f"axiom_encode.packs.{pack_directory_name(pack_id)}.{pack.reader_module}"
    try:
        module = importlib.import_module(name)
    except Exception as error:  # a reader that does not import is a pack error
        raise PackError(f"pack {pack_id}: reader {name} does not import") from error
    required = [_READS_PATH]
    for capability in pack.reader_provides:
        required.extend(READER_FUNCTIONS[capability])
    absent = [
        function
        for function in required
        if not callable(getattr(module, function, None))
    ]
    if absent:
        raise PackError(
            f"pack {pack_id}: reader {name} lacks {', '.join(sorted(absent))}"
        )
    return module


def pack_reader(
    capability: str, corpus_citation_path: object
) -> tuple[str, ModuleType] | None:
    """The pack id and reader module that answer a capability for a target.

    ``None`` when no selected pack reads the capability, or when the reader
    states that it does not read this path (`reads_path`). In both cases the
    core reads the target itself.
    """
    if capability not in READER_FUNCTIONS:
        raise PackError(f"unknown reader capability: {capability!r}")
    selection = select_packs(corpus_citation_path)
    if selection is None:
        return None
    pack_id = selection.readers.get(capability)
    if pack_id is None:
        return None
    module = _reader_module(pack_id)
    reads = module.reads_path(corpus_citation_path)
    if not isinstance(reads, bool):
        raise PackError(f"pack {pack_id}: reads_path must return a bool")
    return (pack_id, module) if reads else None


def read_with_pack(
    capability: str, function: str, corpus_citation_path: object, *arguments: object
) -> ReaderResult | None:
    """Call a three-state reader function, or ``None`` when no pack reads.

    ``function`` is one of the capability's interface functions. A result
    that is not a `ReaderResult` is a pack error, not "no branches".
    """
    found = pack_reader(capability, corpus_citation_path)
    if found is None:
        return None
    pack_id, module = found
    if function not in READER_FUNCTIONS[capability]:
        raise PackError(f"{function} is not a {capability} reader function")
    result = getattr(module, function)(*arguments)
    if not isinstance(result, ReaderResult):
        raise PackError(
            f"pack {pack_id}: {function} must return a ReaderResult, not "
            f"{type(result).__name__}"
        )
    return result


def clear_pack_caches() -> None:
    """Forget the loaded registry and readers (for tests)."""
    shipped_registry.cache_clear()
    _select.cache_clear()
    _reader_module.cache_clear()
