"""Test package.

Present so test modules can share the geometry builders in ``conftest`` through
an ordinary relative import.  It is excluded from the distribution by the
``packages.find`` include filter in ``pyproject.toml``, so shipping a wheel does
not ship the tests.
"""
