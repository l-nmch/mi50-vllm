"""gfx906 host-bounce all-reduce.

Peer-BAR writes between these MI50s only become visible to the other GPU after ~4-5 ms (measured),
so a peer-flag collective is impossible; host pinned memory is coherent, so the exchange bounces
through a shared /dev/shm buffer instead. One kernel does push -> publish -> wait -> reduce.

The reduce is exposed as an opaque torch.library custom op: the model is compiled with
torch.compile(fullgraph=True), and any raw Python/ctypes call inside the graph is a hard compiler
error ("User compiler error"). A custom op is traced as a single opaque node and runs for real
during cudagraph capture, so the kernel lands in the captured graph.

Env:
  VLLM_GFX906_HOST_AR=1              enable
  VLLM_GFX906_HOST_AR_LIB=<path>     path to libhost_ar.so
  VLLM_GFX906_HOST_AR_SHM=<name>     shared buffer name, unique per server instance
  VLLM_GFX906_HOST_AR_MAXELEM=<n>    only route tensors with numel <= n (default 16384)
"""

import ctypes
import os
import sys

import torch

_lib = None
_inited = False
_failed = False
_logged = False
_skipped_sizes = set()
_traced_sizes = set()
_routed = {}
# Cached at import: reading env / calling os.getpid inside a torch.compile(fullgraph) region is a
# hard compiler error, so the traced path must only touch plain module-level constants.
_ENABLED = os.getenv("VLLM_GFX906_HOST_AR", "0").lower() in ("1", "true", "yes")
_MAXELEM = int(os.getenv("VLLM_GFX906_HOST_AR_MAXELEM", "16384"))
_PID = os.getpid()
_RANK = -1
_WORLD = 0
_capture_logged = False
_TRACE = os.getenv("VLLM_GFX906_HOST_AR_TRACE", "0").lower() in ("1", "true", "yes")
_seen_capture = False
_worker_started = False
_post_capture = False
_WORKER_MODE = os.getenv("VLLM_GFX906_HOST_AR_WORKER", "0").lower() in ("1", "true", "yes")
# vnext's START_ON_FIRST_USE: when graph capture never runs (cudagraph_mode=NONE), the post-capture
# hook never fires, so the worker must be started on the first eager use instead.
_START_NOW = os.getenv("VLLM_GFX906_HOST_AR_START_NOW", "0").lower() in ("1", "true", "yes")
# vnext's START_AFTER_PREFILL: do NOT start the resident worker at init. Startup/profile collectives
# then keep using RCCL, and the worker comes up only once the engine is serving. Starting it at init
# deadlocks the engine (verified: shm_broadcast stalls, then EngineDeadError).
_START_AFTER_CALLS = int(os.getenv("VLLM_GFX906_HOST_AR_START_AFTER_CALLS", "0") or 0)
# When our op is registered in compilation_config.splitting_ops it is never captured - it executes
# eagerly at replay, so the resident worker can serve it. In that arrangement the capture bail is
# wrong and must be disabled explicitly (guard against wedging capture if the split is missing).
_ALLOW_CAPTURE = os.getenv("VLLM_GFX906_HOST_AR_ALLOW_CAPTURE", "0").lower() in ("1", "true", "yes")
# Deterministic start trigger (vnext's post-capture / post-prefill timing, without guessing call
# counts): the launcher touches this file once the server answers /v1/models, and the next routed
# call starts the worker. Count-based triggers race with startup collectives and deadlock.
_START_FILE = os.getenv("VLLM_GFX906_HOST_AR_START_FILE", "")
_trace_fh = None
_trace_n = 0


def _enabled() -> bool:
    return os.getenv("VLLM_GFX906_HOST_AR", "0").lower() in ("1", "true", "yes")


def _log(msg: str) -> None:
    global _logged
    if _logged:
        return
    _logged = True
    print(f"[gfx906_host_ar pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _load():
    global _lib, _failed
    if _lib is not None or _failed:
        return _lib
    path = os.getenv("VLLM_GFX906_HOST_AR_LIB", "")
    if not path or not os.path.exists(path):
        _log(f"library not found: {path!r}")
        _failed = True
        return None
    lib = ctypes.CDLL(path)
    lib.host_ar_init.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.host_ar_init.restype = ctypes.c_int
    lib.host_ar_allreduce.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p]
    lib.host_ar_allreduce.restype = ctypes.c_int
    lib.host_ar_destroy.argtypes = []
    lib.host_ar_destroy.restype = ctypes.c_int
    if hasattr(lib, "host_ar_start_worker"):
        lib.host_ar_start_worker.argtypes = []
        lib.host_ar_start_worker.restype = ctypes.c_int
    _lib = lib
    return lib


def init(rank: int, world: int) -> bool:
    """Create/join the shared buffer for this server instance. Idempotent."""
    global _inited
    if _inited:
        return True
    if not _enabled():
        return False
    lib = _load()
    if lib is None:
        return False
    name = os.getenv("VLLM_GFX906_HOST_AR_SHM", "")
    if not name:
        _log("VLLM_GFX906_HOST_AR_SHM not set; refusing to guess a shared name")
        return False
    max_bytes = int(os.getenv("VLLM_GFX906_HOST_AR_MAXBYTES", str(1 << 20)))
    rc = lib.host_ar_init(int(rank), int(world), name.encode(), max_bytes)
    if rc != 0:
        _log(f"host_ar_init failed rc={rc} (rank={rank} world={world} name={name})")
        return False
    _inited = True
    _log(f"initialised rank={rank} world={world} name={name} maxbytes={max_bytes}")
    return True


def _bootstrap() -> bool:
    """Post-capture bring-up: resolve rank/world, map the shared buffer, start the worker.

    Nothing may touch the device or register host memory before capture - doing so wedges
    vLLM's CUDA-graph capture (observed: capture_model never returns).
    """
    global _RANK, _WORLD, _post_capture
    if _post_capture:
        return _worker_started
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        _RANK = int(getattr(group, "rank_in_group", -1))
        _WORLD = int(getattr(group, "world_size", 0))
    except Exception as exc:
        print(f"[gfx906_host_ar pid={_PID}] bootstrap: no tp group ({exc})", file=sys.stderr, flush=True)
        return False
    if _RANK < 0 or _WORLD <= 0:
        return False
    if not init(_RANK, _WORLD):
        return False
    _post_capture = True
    return start_worker()


def start_worker() -> bool:
    """Start the resident worker. Called after graph capture, never during it."""
    global _worker_started
    if _worker_started:
        return True
    if not _inited:
        if _RANK < 0 or _WORLD <= 0:
            print(f"[gfx906_host_ar pid={_PID}] worker start skipped: no rank/world", file=sys.stderr, flush=True)
            return False
        if not init(_RANK, _WORLD):
            return False
    lib = _load()
    if lib is None or not hasattr(lib, "host_ar_start_worker"):
        return False
    if lib.host_ar_start_worker() != 0:
        return False
    _worker_started = True
    print(f"[gfx906_host_ar pid={_PID}] worker started (post-capture)", file=sys.stderr, flush=True)
    return True


def _install_postcapture_hook() -> None:
    """Start the worker right after GPUModelRunner.capture_model() returns.

    Modelled on vnext's sitecustomize_postcapture_start.py: wrapping the runner keeps vLLM untouched
    and gives an exact, deterministic post-capture point (is_current_stream_capturing() is never true
    on our call path, so it cannot be used as the trigger).
    """
    GPUModelRunner = None
    for modpath in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu_model_runner"):
        try:
            mod = __import__(modpath, fromlist=["GPUModelRunner"])
            GPUModelRunner = getattr(mod, "GPUModelRunner", None)
            if GPUModelRunner is not None:
                break
        except Exception:
            continue
    if GPUModelRunner is None:  # pragma: no cover
        print(f"[gfx906_host_ar pid={_PID}] no post-capture hook: GPUModelRunner not found",
              file=sys.stderr, flush=True)
        return
    # This build may enter capture through any of these; wrap them all and start the worker after
    # the outermost one returns (the innermost also returns only once capture is complete).
    wrapped_any = False
    for name in ("capture_model", "_warmup_and_capture", "_capture_cudagraphs"):
        orig = getattr(GPUModelRunner, name, None)
        if orig is None or getattr(orig, "_gfx906_wrapped", False):
            continue

        def make(orig_fn, fn_name):
            def wrapped(self, *args, **kwargs):
                result = orig_fn(self, *args, **kwargs)
                print(f"[gfx906_host_ar pid={_PID}] {fn_name} returned -> starting worker",
                      file=sys.stderr, flush=True)
                try:
                    _bootstrap()
                except Exception as exc:
                    print(f"[gfx906_host_ar pid={_PID}] post-capture start failed: {exc}",
                          file=sys.stderr, flush=True)
                return result
            wrapped._gfx906_wrapped = True
            return wrapped

        setattr(GPUModelRunner, name, make(orig, name))
        wrapped_any = True
    if wrapped_any:
        print(f"[gfx906_host_ar pid={_PID}] post-capture hooks installed on {GPUModelRunner.__module__}",
              file=sys.stderr, flush=True)


if _ENABLED:
    _install_postcapture_hook()


def max_numel() -> int:
    return int(os.getenv("VLLM_GFX906_HOST_AR_MAXELEM", "16384"))


def _rank_world(group):
    rank = int(getattr(group, "rank_in_group", -1))
    world = int(getattr(group, "world_size", 0))
    return rank, world


@torch.library.custom_op("gfx906_host_ar::all_reduce_", mutates_args=("x",))
def _all_reduce_op(x: torch.Tensor, rank: int, world: int) -> None:
    """All-reduce x in place over the TP group (opaque: one node in the compiled graph)."""
    if not init(rank, world):
        raise RuntimeError("gfx906 host all-reduce is not initialised")
    lib = _lib
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.host_ar_allreduce(ctypes.c_void_p(x.data_ptr()), ctypes.c_long(x.numel()),
                               ctypes.c_void_p(stream))
    if rc != 0:
        raise RuntimeError(f"gfx906 host all-reduce failed rc={rc} numel={x.numel()}")
    key = (os.getpid(), int(x.numel()))
    _routed[key] = _routed.get(key, 0) + 1
    if _routed[key] <= 3:
        print(f"[gfx906_host_ar pid={os.getpid()}] ROUTED numel={x.numel()} "
              f"(call #{_routed[key]})", file=sys.stderr, flush=True)


@_all_reduce_op.register_fake
def _(x: torch.Tensor, rank: int, world: int) -> None:
    return None


def try_all_reduce_inplace(tensor: torch.Tensor, group=None) -> bool:
    """All-reduce `tensor` in place over the TP group. Returns True if the custom path ran.

    Traced by torch.compile(fullgraph=True): the body may only read module-level constants and the
    tensor's own metadata, then call the opaque custom op. Everything else (logging, ctypes init,
    env lookups, os.getpid) happens only when we are NOT compiling.
    """
    global _RANK, _WORLD
    if not _ENABLED:
        return False
    if tensor.dtype is not torch.float16 or not tensor.is_cuda or not tensor.is_contiguous():
        return False
    n = tensor.numel()
    if n == 0 or n > _MAXELEM or n % 8 != 0:
        if not torch.compiler.is_compiling() and n not in _skipped_sizes and len(_skipped_sizes) < 6:
            _skipped_sizes.add(n)
            print(f"[gfx906_host_ar pid={_PID}] SKIP numel={n} (cap {_MAXELEM})",
                  file=sys.stderr, flush=True)
        return False

    # vnext's capture choreography (sitecustomize_postcapture_start.py): the sidecar must NOT be
    # inside a captured graph - a resident worker plus a wait-value packet wedges capture. Skip the
    # custom path while capturing so the graph keeps RCCL, and serve the eager calls.
    if not torch.compiler.is_compiling():
        try:
            # Never inside a capture: a resident worker plus a wait-value packet wedges it.
            if torch.cuda.is_current_stream_capturing() and not _ALLOW_CAPTURE:
                if not _capture_logged:
                    print(f"[gfx906_host_ar pid={_PID}] inside capture -> RCCL",
                          file=sys.stderr, flush=True)
                    globals()["_capture_logged"] = True
                return False
            # The worker is started by the post-capture hook (see _install_postcapture_hook), which
            # mirrors vnext's sitecustomize_postcapture_start.py. Until then, stay on RCCL.
        except Exception:
            pass
        # Two modes:
        #   percall (default): the kernel is launched per call and is CAPTURED into the compiled
        #     graph, so it must be initialised early (during profile) - that is the only way the hot
        #     per-layer collects get off RCCL, because the graph is built at startup.
        #   worker: a resident kernel cannot be captured, so nothing is touched before capture and
        #     the worker is started afterwards; only eager calls use it.
        if not _post_capture:
            if _WORKER_MODE and not (_START_NOW or _START_AFTER_CALLS > 0):
                return False   # worker mode normally waits for the post-capture hook
            if _RANK < 0 or _WORLD <= 0:
                if group is None:
                    from vllm.distributed.parallel_state import get_tp_group

                    group = get_tp_group()
                globals()["_RANK"] = int(getattr(group, "rank_in_group", -1))
                globals()["_WORLD"] = int(getattr(group, "world_size", 0))
                if _RANK < 0 or _WORLD <= 0:
                    return False
                if not init(_RANK, _WORLD):
                    return False
                globals()["_post_capture"] = True
                if _START_NOW:
                    start_worker()
                    globals()["_worker_started"] = True

    if _RANK < 0 or _WORLD <= 0:
        return False

    # START_AFTER_PREFILL: count eager calls and bring the worker up once the engine is past
    # startup/profile. Before that, stay on RCCL so init collectives never touch the ring.
    if _WORKER_MODE and not globals().get("_worker_started"):
        if not torch.compiler.is_compiling():
            _c = globals().get("_call_count", 0) + 1
            globals()["_call_count"] = _c
            _fire = False
            if _START_FILE and _c % 64 == 0:
                _fire = os.path.exists(_START_FILE)
            elif _START_AFTER_CALLS and _c >= _START_AFTER_CALLS:
                _fire = True
            if _fire:
                start_worker()
                globals()["_worker_started"] = True
                print(f"[gfx906_host_ar pid={_PID}] worker started after {_c} eager calls "
                      f"(START_AFTER_CALLS)", file=sys.stderr, flush=True)
        if not globals().get("_worker_started"):
            return False

    torch.ops.gfx906_host_ar.all_reduce_(tensor, _RANK, _WORLD)
    if _TRACE:
        global _trace_fh, _trace_n
        if _trace_fh is None:
            _trace_fh = open(f"/dev/shm/ar_trace_{_PID}_{_RANK}.log", "a", buffering=1)
        _trace_n += 1
        _trace_fh.write(f"{_trace_n} n={n}\n")
    return True
