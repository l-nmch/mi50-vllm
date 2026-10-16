"""The rail: load libmgk_serve.so, probe it, expose readiness to vLLM code.

Load-time contract (mirrors exllama.py's dot4 loader):
  path  = $VLLM_GFX906_MGK_LIB or /usr/local/lib/libmgk_serve.so
  fail  = silent None + one warning (never abort boot; gate is off by default)
"""
import ctypes
import logging
import os

logger = logging.getLogger(__name__)

_LIB = None
_LIB_TRIED = False


def mgk_enabled() -> bool:
    return os.environ.get("VLLM_GFX906_MGK_MLP", "0") == "1"


def mgk_lib():
    """Load (once) the megakernel serving rail; None if unavailable."""
    global _LIB, _LIB_TRIED
    if _LIB is not None or _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    path = os.getenv("VLLM_GFX906_MGK_LIB", "/usr/local/lib/libmgk_serve.so")
    try:
        lib = ctypes.CDLL(path)
        lib.mgk_serve_version.restype = ctypes.c_int
        lib.mgk_serve_status.restype = ctypes.c_char_p
        ver = lib.mgk_serve_version()
        status = lib.mgk_serve_status().decode()
        # stage-2 entry: the MLP decode launch (raw pointers + stream).
        lib.mgk_mlp_launch.restype = ctypes.c_int
        lib.mgk_mlp_launch.argtypes = [ctypes.c_void_p] * 18
        logger.info("MGK serving rail loaded: %s (version %d)", status, ver)
        _LIB = lib
    except (OSError, AttributeError) as e:
        logger.warning("MGK serving rail not loadable at %s: %s", path, e)
    return _LIB
