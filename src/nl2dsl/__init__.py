"""nl2dsl: verifiable natural-language to DSL translation fine-tuning framework.

This package is organized as a hexagonal (ports & adapters) architecture. The
domain core is pure Python and depends only on port interfaces; concrete
adapters (Python reference, plus optional Julia/Mojo accelerators) live under
``nl2dsl.adapters``.

Only the package skeleton is defined at this stage; ports, adapters, and domain
logic are filled in by later features.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
