"""Encoders: the interface and the built-in encoder families.

An encoder prepares the condition-dependent input state ``|phi(c)>`` and
supplies the three operations of the :class:`Encoder` protocol: ``sample``
and ``amplitude_ratios``, which make training classically tractable, and
``preparation``, which only :mod:`iqp_cond.simulation` uses.
:class:`ExactEncoder` adds ``post_hadamard_amplitudes`` for exact
small-system work.  Every array has a leading condition axis.  The families
live in :mod:`~iqp_cond.encoders.product` (:class:`AngleEncoder`) and
:mod:`~iqp_cond.encoders.symmetric` (the Hamming-weight encoders); a new
family goes in its own module and is re-exported here.
"""

from .base import Encoder, ExactEncoder
from .product import AngleEncoder, layered_amplitudes
from .symmetric import (
    CollectivePhaseEncoder,
    ParityEncoder,
    SpinSymmetricEncoder,
    TwistedParityEncoder,
)

__all__ = [
    "AngleEncoder",
    "CollectivePhaseEncoder",
    "Encoder",
    "ExactEncoder",
    "ParityEncoder",
    "SpinSymmetricEncoder",
    "TwistedParityEncoder",
    "layered_amplitudes",
]
