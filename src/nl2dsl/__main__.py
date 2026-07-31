"""``python -m nl2dsl`` entry point: delegates to the experiment CLI.

This lets ``python -m nl2dsl`` and ``python -m nl2dsl.experiment`` behave the
same. It is an ``ml``-only entry point (not imported by the domain core), so
importing the experiment module (and its ``torch``/``matplotlib`` deps) here is
fine and does not affect NFR2.
"""

from __future__ import annotations

from nl2dsl.experiment import main

if __name__ == "__main__":
    raise SystemExit(main())
