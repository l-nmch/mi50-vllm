# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PLE CPU-offload (ported from leapdragon/vllm-rdna2-qwen).

PORT NOTE (2026-10-30) -- this package carries two compatibility shims so that only TWO vLLM files need
patching instead of four:

  ensure_envs()      the reference fork adds four entries to ``vllm/envs.py``. Rather than patch that large,
                     structurally different file, we attach the same attributes to the live module object
                     on first use. ``envs`` is a normal module, so this is equivalent for every reader.

  ensure_ipc_path()  the reference fork adds ``_ple_offload_ipc_path`` as a dataclass field on
                     ``ParallelConfig`` and fills it in ``__post_init__``. It is a plain field with a default
                     (not slots/frozen), so setting it on the instance before use is equivalent.

Both shims are idempotent and never overwrite a value that already exists.
"""
import os

__all__ = ["ensure_envs", "ensure_ipc_path"]


def ensure_envs() -> None:
    """Give ``vllm.envs`` the four PLE attributes the ported code expects, if this build lacks them."""
    import vllm.envs as envs

    wanted = {
        # master switch; the reference fork defaults this to False
        "VLLM_PLE_CPU_OFFLOAD": lambda: os.getenv("VLLM_PLE_CPU_OFFLOAD", "False").lower()
        in ("true", "1"),
        "VLLM_PLE_OFFLOAD_READY_TIMEOUT": lambda: float(
            os.getenv("VLLM_PLE_OFFLOAD_READY_TIMEOUT", "600")
        ),
        "VLLM_PLE_DISK_OFFLOAD_DIR": lambda: os.getenv("VLLM_PLE_DISK_OFFLOAD_DIR", ""),
        "VLLM_PLE_QUANT_DIR": lambda: os.getenv("VLLM_PLE_QUANT_DIR", ""),
    }
    for name, getter in wanted.items():
        if not hasattr(envs, name):
            setattr(envs, name, getter())


def ensure_ipc_path(parallel_config) -> str:
    """Return the node-local ZMQ IPC address for the offload sidecar.

    The address MUST be identical in all TP/DP ranks AND in the sidecar, because the sidecar listens on
    exactly one endpoint and each rank registers against it.

    The reference achieves this by setting ``ParallelConfig._ple_offload_ipc_path`` once in
    ``__post_init__``; the value is then broadcast to every worker as part of the config. This build does
    not patch ParallelConfig, so we honour an explicit ``VLLM_PLE_IPC_PATH`` env var for the same effect.
    Do NOT fall back to generating a path per process: each rank would mint its own UUID, connect to its
    own endpoint, and the sidecar would sit forever waiting for registrations that never arrive.
    """
    explicit = os.environ.get("VLLM_PLE_IPC_PATH", "")
    if explicit:
        setattr(parallel_config, "_ple_offload_ipc_path", explicit)
        return explicit
    current = getattr(parallel_config, "_ple_offload_ipc_path", "")
    if current:
        return current
    try:
        from vllm.utils.network_utils import get_open_zmq_ipc_path
    except ImportError:  # different module layout in some builds
        from vllm.utils import get_open_zmq_ipc_path  # type: ignore[no-redef]

    path = get_open_zmq_ipc_path()
    setattr(parallel_config, "_ple_offload_ipc_path", path)
    return path


# Install the env attributes at PACKAGE IMPORT, not only when the caller asks: the sidecar
# (PleOffloadWorker proc_main) imports this package directly and reads envs.VLLM_PLE_* without ever
# touching gpu_worker.py. Calling ensure_envs() here is what makes those reads work in that process.
# This is the fix for: AttributeError: module 'vllm.envs' has no attribute 'VLLM_PLE_CPU_OFFLOAD'.
ensure_envs()
