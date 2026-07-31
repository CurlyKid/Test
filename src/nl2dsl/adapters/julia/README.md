# Julia accelerator adapters (stub + Python fallback)

This directory holds the **optional** Julia accelerator adapters described in
`DESIGN.md` sections 6.2 and 7. Julia targets numerically heavy work: eval
scoring at scale and optimizer experiments.

## Julia is not required

Everything here sits behind a port with a **mandatory Python fallback** and a
runtime capability check (`nl2dsl.capability.julia_available`). If the Julia
toolchain is absent, or a Julia bridge (`juliacall` / `julia`) fails to import,
the adapter transparently uses the pure-Python reference path. No feature is
reachable only through Julia.

- A Julia bridge is **never** imported at module top level; any bridge import is
  deferred and guarded with `try/except` so a missing or broken toolchain
  degrades to Python instead of breaking `import`.
- The "optional accelerators, never load-bearing" invariant is exercised by
  `tests/test_fallback_invariant.py`, which runs with Julia absent.
- `optimizer_stub.py` is a **stub** in this pass: the Julia-backed kernels are
  filled in behind the existing port later; the Python fallback already
  produces correct results.

You do **not** need Julia installed to build, test, or use `nl2dsl`.
