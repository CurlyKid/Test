# Mojo accelerator adapters (stub + Python fallback)

This directory holds the **optional** Mojo accelerator adapters described in
`DESIGN.md` sections 6.3 and 7. Mojo targets hot-path kernels: adapter matmuls
and the per-token IcePop ratio masking, via FFI and GPU access where Mojo is
strongest.

## Mojo is not required, and is treated as substitutable

Mojo is in **early stable release**, so its packages, ABI, and language surface
may change erratically. The failover strategy handles this directly:

- Every Mojo adapter sits behind a port with a **mandatory Python fallback** and
  a runtime capability check (`nl2dsl.capability.mojo_available`).
- A Mojo module is **never** imported at module top level. Any Mojo import is
  deferred and guarded with `try/except`, so a missing toolchain **or an
  ABI/package mismatch** degrades to the pure-Python kernels rather than
  breaking `import`.
- The fallback masking delegates to the reference `icepop_mask` /
  `icepop_mask_seq` in `adapters/python/grpo_icepop.py`, so the accelerator and
  the reference agree bit-for-bit. `tests/test_fallback_invariant.py` asserts
  `MojoKernelAdapter` masking equals the pure-Python reference.
- If Mojo churn becomes too costly, these adapters can be retired without any
  change to the domain core or the ports (DESIGN section 7.3).

`kernels_stub.py` is a **stub** in this pass. You do **not** need Mojo installed
to build, test, or use `nl2dsl`.
