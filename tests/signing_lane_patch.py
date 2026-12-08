"""Patch a name that ``cli`` and the modules split out of it bind.

Before the signing-lane split, ``axiom_encode.cli`` held one binding for each
of these names, so one patch reached every caller. ``cli`` now imports the
moved names from ``signing_lane``: ``encode`` callers read the ``cli``
binding and signing-lane callers read the ``signing_lane`` binding. These
helpers patch every binding with the same object, which is what the patch
did before the split. ``signing_maintenance`` and later split modules are
covered the same way.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

from axiom_encode import cli, eval_lane, gate_lane, signing_lane, signing_maintenance

_MODULES = (cli, signing_lane, signing_maintenance, gate_lane, eval_lane)


def setattr_cli_and_lane(
    monkeypatch: Any, name: str, value: Any, raising: bool = True
) -> None:
    """``monkeypatch.setattr`` on every module of the pair that binds ``name``."""

    owners = [module for module in _MODULES if hasattr(module, name)]
    if not owners and raising:
        raise AttributeError(f"neither cli nor signing_lane binds {name!r}")
    for module in owners:
        monkeypatch.setattr(module, name, value, raising=raising)


class patch_cli_and_lane:  # noqa: N801 - used like mock.patch
    """``mock.patch`` of ``<name>`` on ``cli``, mirrored onto ``signing_lane``.

    A name only one of the two modules binds is patched there alone.
    """

    def __init__(self, name: str, *args: Any, **kwargs: Any) -> None:
        owners = [module for module in _MODULES if hasattr(module, name)]
        if not owners:
            raise AttributeError(f"neither cli nor signing_lane binds {name!r}")
        self._name = name
        self._first_module = owners[0]
        self._mirrors = owners[1:]
        self._first = mock.patch.object(owners[0], name, *args, **kwargs)
        self._second: list[Any] = []

    def __enter__(self) -> Any:
        value = self._first.__enter__()
        current = getattr(self._first_module, self._name)
        for module in self._mirrors:
            patcher = mock.patch.object(module, self._name, current)
            patcher.__enter__()
            self._second.append(patcher)
        return value

    def __exit__(self, *exc_info: Any) -> Any:
        while self._second:
            self._second.pop().__exit__(*exc_info)
        return self._first.__exit__(*exc_info)

    def start(self) -> Any:
        return self.__enter__()

    def stop(self) -> Any:
        return self.__exit__(None, None, None)
