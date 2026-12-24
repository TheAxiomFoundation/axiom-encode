"""A stand-in for the text around a unit, for tests without a real release."""

from contextlib import contextmanager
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


@contextmanager
def stub_surrounding_context():
    with (
        patch(FUNCTION, side_effect=surrounding_context_of),
        patch(HEADING_FUNCTION, return_value=None),
    ):
        yield


@contextmanager
def no_surrounding_context():
    """A unit with no text around it: every prompt is what it was before."""

    with (
        patch(FUNCTION, return_value=SurroundingContext()),
        patch(HEADING_FUNCTION, return_value=None),
    ):
        yield
