import os
from pathlib import Path

import jax

_cache = Path(__file__).resolve().parents[1] / ".pytest_cache" / "jax"
try:
    _cache.mkdir(parents=True, exist_ok=True)
except OSError:
    pass
# An unwritable cache warns on every write, which -W error turns into failures.
if os.access(_cache, os.W_OK):
    jax.config.update("jax_compilation_cache_dir", str(_cache))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
