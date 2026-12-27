"""Project key handling for Supabase Data API requests."""

from contextlib import contextmanager


def supabase_headers(key: str, headers: dict[str, str] | None = None) -> dict[str, str]:
    """Build request headers or adjust the SDK's defaults in place."""
    if headers is None:
        headers = {}
    # Preserve supabase-py's spelling and the order of legacy headers.
    headers["apiKey" if "apiKey" in headers else "apikey"] = key
    bearer = f"Bearer {key}"
    if not key.startswith("sb_"):
        headers.setdefault("Authorization", bearer)
    elif headers.get("Authorization") == bearer:
        del headers["Authorization"]
    return headers


@contextmanager
def protect_project_key(key: str | None):
    """Suppress exception text and chaining if a transport echoes the key."""
    try:
        yield
    except Exception as exc:
        if isinstance(key, str) and key and key in str(exc):
            raise ValueError(
                f"Supabase request failed ({type(exc).__name__})"
            ) from None
        raise
