"""Conditional IQP generation with classically tractable encoders."""

import jax

jax.config.update("jax_enable_x64", True)

from ._precision import FORMATS, PRECISIONS, Precision, accumulate, precision, quantize
from .encoders import (
    AngleEncoder,
    CollectivePhaseEncoder,
    Encoder,
    ParityEncoder,
    SpinSymmetricEncoder,
    TwistedParityEncoder,
)
from .guidelines import gram_constants, guideline
from .model import Ansatz, ConditionalModel
from .training import TrainingConfig, train

__all__ = [
    "FORMATS",
    "PRECISIONS",
    "AngleEncoder",
    "Ansatz",
    "CollectivePhaseEncoder",
    "ConditionalModel",
    "Encoder",
    "EncoderCheck",
    "ParityEncoder",
    "Precision",
    "SpinSymmetricEncoder",
    "TrainingConfig",
    "TwistedParityEncoder",
    "accumulate",
    "check_encoder",
    "gram_constants",
    "guideline",
    "precision",
    "quantize",
    "train",
]


def __getattr__(name: str) -> object:
    if name in {"EncoderCheck", "check_encoder"}:
        from .verification import EncoderCheck, check_encoder

        return {"EncoderCheck": EncoderCheck, "check_encoder": check_encoder}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
