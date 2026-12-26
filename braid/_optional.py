"""Keep pure array computations usable without the alignment or JIT wheels.

No simulated alignments. An actual alignment request still needs pysam.
"""
from __future__ import annotations

import logging


def __getattr__(name):
    if name in {"njit", "prange"}:
        try:
            import numba
        except ModuleNotFoundError as exc:
            if exc.name != "numba":
                raise
            logging.getLogger(__name__).warning(
                "Numba unavailable, running numerical kernels as serial Python"
            )
            globals().update(njit=_serial, prange=range)
        else:
            globals().update(njit=numba.njit, prange=numba.prange)
    elif name == "pysam":
        try:
            import pysam
        except ModuleNotFoundError as exc:
            if exc.name != "pysam":
                raise
            globals()[name] = _MissingAlignmentIO()
        else:
            globals()[name] = pysam
    else:
        raise AttributeError(name)
    return globals()[name]


def _serial(**kwargs):
    return lambda fn: fn


class _MissingAlignmentIO:
    @staticmethod
    def _missing(*args, **kwargs):
        raise ModuleNotFoundError("BAM/FASTA operations require the pysam package")

    AlignmentFile = FastaFile = faidx = _missing

    def __getattr__(self, name):
        self._missing()
