"""Packaged data files.

Kept as an importable package (rather than a bare directory) so the defaults are
read through :mod:`importlib.resources` and therefore work identically from a
source checkout, an installed wheel, and a zipped egg.

Note the deliberate name: this cannot be called ``config``, because
:mod:`geometry_engine.config` is already a module and a package of the same name
would shadow it.
"""
