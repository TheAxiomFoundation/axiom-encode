"""A stand-in for the text around a unit, for tests without a real release."""

from unittest.mock import patch

from axiom_encode.harness.surrounding_context import AncestorText, SurroundingContext

FUNCTION = "axiom_encode.harness.surrounding_context.surrounding_context"
HEADING_FUNCTION = "axiom_encode.harness.evals.encoder_shown_heading"


def ancestor_text_of(citation_path: str) -> str:
    return f"Ancestor text of {citation_path}, from the release."


def surrounding_context_of(citation_path, release) -> SurroundingContext:
    """What the stub gives; it names the unit, so a wrong path is seen."""

    assert isinstance(citation_path, str)
    assert release is not None
    return SurroundingContext(
        ancestors=(
            AncestorText(
                citation_path.rpartition("/")[0], (ancestor_text_of(citation_path),)
            ),
        )
    )


class _Patches:
    """The text around a unit patched, and no unit heading. Used like ``patch``."""

    def __init__(self, **surrounding_context):
        self._patches = (
            patch(FUNCTION, **surrounding_context),
            patch(HEADING_FUNCTION, return_value=None),
        )

    def start(self):
        for item in self._patches:
            item.start()

    def stop(self):
        for item in reversed(self._patches):
            item.stop()

    def __enter__(self):
        self.start()

    def __exit__(self, *_exc):
        self.stop()


def stub_surrounding_context():
    return _Patches(side_effect=surrounding_context_of)


def no_surrounding_context():
    """A unit with no text around it: every prompt is what it was before."""

    return _Patches(return_value=SurroundingContext())
