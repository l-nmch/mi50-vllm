"""car_allreduce.py — vLLM-facing wrapper around libcar3 (MI50 PCIe-P2P all-reduce).

Installed into the vLLM package by the launcher; selected by the CudaCommunicator seam when
VLLM_MI50_CAR=1.

Design decisions that matter
----------------------------
* **Init is per-worker and explicit.** vLLM's TP workers are independent processes, so the workspace IPC
  handles travel through `torch.distributed.all_gather_object` on the CPU group, and the shared flags page is
  a `/dev/shm` file that every rank maps and then registers ONE RANK AT A TIME (concurrent `hipHostRegister`
  of the same pages is a KFD page-table deadlock we have hit for real).
* **Only intercepted when it wins.** `should_custom_ar` accepts small payloads only. Above the crossover
  (measured: ~120 KB) RCCL is faster, and eager-path calls are slower than RCCL too — but eager only happens
  for large prefill payloads, which are excluded by the size gate, so decode (always captured) is the only
  thing that lands here.
* **Out of place**, like vLLM's own custom AR: it allocates and returns a new tensor.
* **Capture-aware**: no synchronising call may happen while a stream is capturing (a synchronous D2H inside a
  capture invalidates it — that bug cost us a day).
"""
from __future__ import annotations

import ctypes
import os
import sys
from contextlib import contextmanager
from typing import Optional

import torch
import torch.distributed as dist

HANDLE_SZ = 64
_PROFILE = os.environ.get("CAR_PROFILE", "0") == "1"
_PROFILE_EVERY = int(os.environ.get("CAR_PROFILE_EVERY", "200"))
DEFAULT_MAX_BYTES = 131072          # library workspace; the size gate below is what decides use
# Measured crossover on this hardware (in-graph, 96 collectives):
#   5 KB  : CAR 44.0 us vs RCCL 41.1 us  -> CAR wins at the 1-token shape only when it costs <41
#   20 KB : CAR 62.4 us vs RCCL 44.9 us  -> RCCL clearly wins (we move 3xB, ring moves 1.5xB)
# Production's verify batch is 4 tokens = 20 KB, so the 96 KB gate was putting us in the losing
# region for almost every real collective. Gate at 8 KB: take the shapes we win, hand the rest to RCCL.
SIZE_GATE_BYTES = 8192              # ~1-2 token shapes only


def _load_lib(path: str):
    lib = ctypes.CDLL(path)
    sig = {
        "car_stage_alloc": ([ctypes.c_int, ctypes.c_int, ctypes.c_size_t], ctypes.c_int),
        "car_get_handle": ([ctypes.c_char_p], ctypes.c_int),
        "car_open_peers": ([ctypes.c_char_p, ctypes.c_int], ctypes.c_int),
        "car_flags_map": ([ctypes.c_char_p], ctypes.c_int),
        "car_flags_register": ([], ctypes.c_int),
        "car_stage_finish": ([], ctypes.c_int),
        "car_all_reduce": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p],
                           ctypes.c_int),
        "car_ready": ([], ctypes.c_int),
        "car_advance_slot": ([], None),
        "car_shutdown": ([], None),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    return lib


class CarAllreduce:
    """Drop-in for vLLM's CustomAllreduce, backed by our gfx906 PCIe-P2P collective."""

    def __init__(self, group, device, max_bytes: int = DEFAULT_MAX_BYTES):
        self.disabled = True
        self.group = group
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.max_bytes = max_bytes
        self.shm_name = os.environ.get("VLLM_MI50_CAR_SHM", "/vllm_mi50_car_flags")

        lib_path = os.environ.get("VLLM_MI50_CAR_LIB", "/car/libcar3.so")
        if not os.path.exists(lib_path):
            raise RuntimeError(f"CAR library not found at {lib_path}")

        self._lib = _load_lib(lib_path)
        self._warned = False
        self._stats = {}
        self._calls = 0
        self._dev_group = None

        rc = self._lib.car_stage_alloc(self.rank, self.world, max_bytes)
        if rc != 0:
            raise RuntimeError(f"car_stage_alloc rc={rc}")
        buf = ctypes.create_string_buffer(HANDLE_SZ)
        if self._lib.car_get_handle(buf) != 0:
            raise RuntimeError("car_get_handle failed")

        # handles through the torch store — the same channel vLLM's own CustomAllreduce uses
        gathered = [None] * self.world
        dist.all_gather_object(gathered, bytes(buf.raw), group=group)
        if self._lib.car_open_peers(b"".join(gathered), self.world) != 0:
            raise RuntimeError("car_open_peers failed")

        if self._lib.car_flags_map(self.shm_name.encode()) != 0:
            raise RuntimeError(f"car_flags_map failed for {self.shm_name}")
        # registration is NOT safe to do concurrently across processes
        for i in range(self.world):
            if self.rank == i:
                rc = self._lib.car_flags_register()
                if rc != 0:
                    raise RuntimeError(f"car_flags_register rc={rc}")
            dist.barrier(group=group)

        rc = self._lib.car_stage_finish()
        if rc != 0:
            raise RuntimeError(f"car_stage_finish rc={rc}")
        dist.barrier(group=group)

        self.disabled = self._lib.car_ready() != 1
        if not self.disabled:
            self._stream = torch.cuda.current_stream(self.device).cuda_stream

    # -- vLLM interface -----------------------------------------------------
    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled or self.world != 4:
            return False
        if inp.dtype != torch.float16 and inp.dtype != torch.bfloat16:
            return False
        # CAR_EAGER=1 also takes over when the stream is NOT capturing.
        # Rationale: the eager collective measured 29.18 us at 5 KB in the standalone harness, which is
        # FASTER than RCCL's in-graph cost (41.07 us). The earlier eager attempt that looked bad (23 t/s)
        # ran while the captured path was silently returning unsummed tensors, so it proved nothing.
        if not torch.cuda.is_current_stream_capturing() and os.environ.get("CAR_EAGER", "0") != "1":
            return False
        nbytes = inp.numel() * inp.element_size()
        return 16 <= nbytes <= SIZE_GATE_BYTES

    def custom_all_reduce(self, inp: torch.Tensor) -> Optional[torch.Tensor]:
        if self.disabled:
            return None

        # --- instrumentation: what does a decode step ACTUALLY ask of us? ---
        # Answers "how many collectives per step, at what sizes" instead of assuming 56.
        if _PROFILE:
            nb = inp.numel() * inp.element_size()
            self._stats[nb] = self._stats.get(nb, 0) + 1
            self._calls += 1
            if self._calls % _PROFILE_EVERY == 0:
                top = sorted(self._stats.items(), key=lambda kv: -kv[1])[:8]
                print(f"[car-profile] calls={self._calls} distinct_sizes={len(self._stats)} "
                      f"top=" + ", ".join(f"{k}B x{v}" for k, v in top), file=sys.stderr, flush=True)

        out = torch.empty_like(inp)
        stream = torch.cuda.current_stream(inp.device).cuda_stream
        rc = self._lib.car_all_reduce(
            ctypes.c_void_p(inp.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_size_t(inp.numel() * inp.element_size()),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            # vLLM does `assert out is not None` on this path, so returning None kills the worker.
            # Log once, then produce a correct result the slow way rather than corrupting or crashing.
            if not self._warned:
                self._warned = True
                print(f"[car] all_reduce rc={rc} at {inp.numel() * inp.element_size()} bytes; "
                      f"falling back to torch.distributed", file=sys.stderr, flush=True)
            out = inp.clone()
            torch.distributed.all_reduce(out, group=self._device_group())
            return out
        return out

    def _device_group(self):
        if self._dev_group is None:
            from vllm.distributed.parallel_state import get_tp_group
            self._dev_group = get_tp_group().device_group
        return self._dev_group

    # -- the rest of the API surface vLLM touches (parallel_state.py) ---------
    @contextmanager
    def capture(self):
        """vLLM wraps cudagraph capture in this context manager so a backend can register graph
        buffers. Ours needs nothing: the workspace is a fixed hipMalloc allocation and the ring
        rotation happens inside the library while the graph is being traced."""
        yield

    def register_graph_buffers(self) -> None:
        return None

    def custom_all_gather(self, inp, dim: int = -1):
        """DP-attention only; not used on this deployment's TP-only path."""
        return None

    def custom_reduce_scatter(self, inp, dim: int = -1):
        """DP-attention only; not used on this deployment's TP-only path."""
        return None

    def advance_slot_for_capture(self) -> None:
        """Call once per traced collective so the ring rotates inside a captured graph."""
        self._lib.car_advance_slot()

    def close(self) -> None:
        try:
            self._lib.car_shutdown()
        except Exception:
            pass
        self.disabled = True
