"""Patch a name that ``cli`` and ``signing_lane`` both bind.

Before the signing-lane split, ``axiom_encode.cli`` held one binding for each
of these names, so one patch reached every caller. ``cli`` now imports the
moved names from ``signing_lane``: ``encode`` callers read the ``cli``
binding and signing-lane callers read the ``signing_lane`` binding. These
helpers patch both bindings with the same object, which is what the patch
did before the split.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

from axiom_encode import cli, signing_lane

_MODULES = (cli, signing_lane)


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
    """``mock.patch("axiom_encode.cli.<name>", ...)`` mirrored onto ``signing_lane``."""

    def __init__(self, name: str, *args: Any, **kwargs: Any) -> None:
        self._name = name
        self._first = mock.patch(f"axiom_encode.cli.{name}", *args, **kwargs)
        self._second: Any = None

    def __enter__(self) -> Any:
        value = self._first.__enter__()
        self._second = mock.patch.object(
            signing_lane, self._name, getattr(cli, self._name)
        )
        self._second.__enter__()
        return value

    def __exit__(self, *exc_info: Any) -> Any:
        self._second.__exit__(*exc_info)
        return self._first.__exit__(*exc_info)

    def start(self) -> Any:
        return self.__enter__()

    def stop(self) -> Any:
        return self.__exit__(None, None, None)
