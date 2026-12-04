"""Conditional IQP generation with classically tractable encoders."""

import os

import jax

jax.config.update("jax_enable_x64", True)
if jax.config.jax_compilation_cache_dir is None:
    _cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    jax.config.update("jax_compilation_cache_dir", os.path.join(_cache, "iqp_cond"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)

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
