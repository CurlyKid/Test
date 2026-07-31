"""Smoke tests establishing a green baseline for the nl2dsl scaffold."""

from __future__ import annotations


def test_import_nl2dsl() -> None:
    import nl2dsl

    assert nl2dsl is not None


def test_version_is_nonempty_string() -> None:
    import nl2dsl

    assert isinstance(nl2dsl.__version__, str)
    assert nl2dsl.__version__ != ""
