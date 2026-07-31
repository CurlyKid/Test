"""Adapter implementations grouped by backend language.

``python`` holds the always-works reference adapters. ``julia`` and ``mojo``
hold optional accelerator adapters that sit behind their port with a mandatory
Python fallback and a runtime capability check. Populated by later features.
"""
