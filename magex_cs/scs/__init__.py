"""
Schatten current sheet (SCS) model (Schatten 1971).

Mirrors the layout of `sunkit_magex.pfss`: build an `Input`, call `scs`, get an `Output`.
"""
from magex_cs.scs.input import Input
from magex_cs.scs.output import Output
from magex_cs.scs.scs import scs

__all__ = ['Input', 'Output', 'scs']
