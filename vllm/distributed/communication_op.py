# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import torch.distributed

from .parallel_state import get_tp_group


def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group.

    VLLM_AR_STUB=1 skips the collective entirely: numerics are wrong by design and the output
    is garbage, but the step time is valid. Used to measure the all-reduce share of a step.
    """
    import os as _os
    if _os.getenv("VLLM_GFX906_PERSISTENT_AR", "0") == "1":
        try:
            from vllm.distributed.device_communicators import gfx906_persistent_ar as _par
            _grp = get_tp_group()
            _dc = getattr(_grp, "device_communicator", None)
            _pnccl = getattr(_dc, "pynccl_comm", None)
            if _pnccl is not None and _par.try_all_reduce_inplace(_pnccl, input_):
                return input_          # the sidecar reduces in place
        except Exception:
            pass
    if _os.getenv("VLLM_GFX906_HOST_AR", "0") == "1":
        try:
            from vllm.distributed.device_communicators import gfx906_host_ar as _har
            if _har.try_all_reduce_inplace(input_):
                return input_          # host-bounce all-reduce reduces in place
        except Exception:
            pass
    if _os.getenv("VLLM_AR_STUB") == "1":
        return input_
    return get_tp_group().all_reduce(input_)


def tensor_model_parallel_all_reduce_inplace_kind(
    input_: torch.Tensor, kind: str
) -> torch.Tensor:
    """In-place TP all-reduce with a static row-parallel family label.

    Mirrors vnext's `tensor_model_parallel_all_reduce_inplace_kind`: `kind` is a compile-time
    constant supplied by `RowParallelLinear`, which is what lets the custom collective be traced and
    captured instead of being a runtime decision.
    """
    import os as _os
    if _os.getenv("VLLM_GFX906_HOST_AR", "0") == "1":
        try:
            from vllm.distributed.device_communicators import gfx906_host_ar as _har
            if _har.try_all_reduce_inplace(input_):
                return input_          # reduces in place
        except Exception:
            pass
    if _os.getenv("VLLM_AR_STUB") == "1":
        return input_                  # measurement only: numerics are wrong by design
    return get_tp_group().all_reduce(input_)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    return get_tp_group().all_gather(input_, dim)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Reduce-Scatter the input tensor across model parallel group."""
    return get_tp_group().reduce_scatter(input_, dim)


def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    return get_tp_group().gather(input_, dst, dim)


def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)
