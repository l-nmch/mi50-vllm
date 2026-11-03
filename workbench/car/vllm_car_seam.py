"""Patch vLLM's CudaCommunicator to use our MI50 custom all-reduce — no monkeypatching.

WHY THIS INSTEAD OF patch_vllm()
--------------------------------
The earlier `patch_vllm()` assigned `vcar.init_custom_ar = _init_custom_ar`. That is dead code on this vLLM:
`vllm/distributed/device_communicators/custom_all_reduce.py` has **no module-level `init_custom_ar`** — the
only occurrence is `self._ptr = ops.init_custom_ar(...)` inside `CustomAllreduce.__init__`. The class is
constructed directly by `CudaCommunicator` (`self.ca_comm = CustomAllreduce(...)`, line ~145), and dispatch
happens at ~384-386 via `ca_comm.should_custom_ar(input_)` / `ca_comm.custom_all_reduce(input_)`.

So there are exactly two sanctioned ways in:
  A. edit the construction site in `cuda_communicator.py` (this patch), or
  B. replace the `CustomAllreduce` class body.

(A) is smaller, explicit, env-gated, falls back cleanly, and leaves vLLM's own class untouched for the
non-MI50 path. Because the fork is MI50-only this is a legitimate change, not a hack.

APPLY
-----
    python3 vllm_car_seam.py --vllm-root /usr/local/lib/python3.12/dist-packages/vllm          # dry run
    python3 vllm_car_seam.py --vllm-root /usr/local/lib/python3.12/dist-packages/vllm --write

It is idempotent: a file already containing the marker is left alone. A `.bak-car` copy is made before writing.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

MARKER = "# --- MI50 CAR seam (vllm_car_seam.py) ---"

OLD = """        if use_custom_allreduce and self.aiter_ar_comm is None and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                symm_mem_enabled=(
                    self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                ),
            )"""

NEW = """        if use_custom_allreduce and self.aiter_ar_comm is None and self.world_size > 1:
            {MARKER}
            # Prefer the purpose-built MI50 PCIe-P2P collective when it is enabled and can initialise.
            # Everything about the default path below is preserved as the fallback.
            self.ca_comm = None
            try:
                import os as _os
                from vllm.logger import init_logger as _init_logger
                _log = _init_logger(__name__)
                if (
                    _os.environ.get("VLLM_MI50_CAR", "0") == "1"
                    and self.world_size == 4
                    and current_platform.is_rocm()
                ):
                    from vllm.distributed.device_communicators.car_allreduce import (
                        CarAllreduce,
                    )
                    _car = CarAllreduce(group=self.cpu_group, device=self.device)
                    if _car.disabled:
                        _log.warning("MI50 CAR disabled itself; using the default custom all-reduce")
                        _car.close()
                    else:
                        _log.info("MI50 CAR enabled (purpose-built PCIe-P2P all-reduce)")
                        self.ca_comm = _car
            except Exception as _e:      # never take the model down over this
                from vllm.logger import init_logger as _init_logger
                _init_logger(__name__).warning(
                    "MI50 CAR init failed (%s); using the default custom all-reduce", _e
                )
                self.ca_comm = None

            if self.ca_comm is None:
                # Initialize a custom fast all-reduce implementation.
                self.ca_comm = CustomAllreduce(
                    group=self.cpu_group,
                    device=self.device,
                    symm_mem_enabled=(
                        self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                    ),
                )"""



ROC_OLD = """    def use_custom_allreduce(cls) -> bool:
        # We only enable custom allreduce for MI300 series
        return any(gfx in _GCN_ARCH for gfx in ["gfx94", "gfx95"])"""

ROC_NEW = """    def use_custom_allreduce(cls) -> bool:
        # We only enable custom allreduce for MI300 series
        # MI50 fork: gfx906 has no custom allreduce of its own, but the purpose-built PCIe-P2P
        # collective (libcar3) is selected at the CudaCommunicator seam when VLLM_MI50_CAR=1.
        import os as _os
        if _os.environ.get("VLLM_MI50_CAR", "0") == "1" and "gfx906" in _GCN_ARCH:
            return True
        return any(gfx in _GCN_ARCH for gfx in ["gfx94", "gfx95"])"""

PLAT_MARKER = "# MI50 CAR: allow gfx906 through the platform gate"


def patch_platform(vllm_root: pathlib.Path, write: bool) -> int:
    """`use_custom_allreduce()` is what sets disable_custom_all_reduce=True on gfx906, which stops the
    communicator from ever reaching the seam. Allow gfx906 through when CAR is requested."""
    import py_compile
    target = vllm_root / "platforms/rocm.py"
    if not target.exists():
        print(f"not found: {target}")
        return 2
    src = target.read_text()
    if PLAT_MARKER in src:
        print("platform already patched — nothing to do")
        return 0
    if src.count(ROC_OLD) != 1:
        print(f"platform anchor not found exactly once (found {src.count(ROC_OLD)}) — patch by hand")
        return 3
    if not write:
        print("DRY RUN — would allow gfx906 through use_custom_allreduce() when VLLM_MI50_CAR=1")
        return 0
    target.with_suffix(target.suffix + ".bak-car").write_text(src)
    new = src.replace(ROC_OLD, ROC_NEW.replace("import os as _os", "import os as _os  " + PLAT_MARKER))
    target.write_text(new)
    try:
        py_compile.compile(str(target), doraise=True)
        print(f"patched {target}  (syntax OK)")
        return 0
    except Exception as e:
        print(f"syntax check FAILED: {e}\nrestoring backup")
        target.write_text(src)
        return 4



def patch_communicator(vllm_root: pathlib.Path, write: bool) -> int:
    """Replace the CustomAllreduce construction with the CAR-first seam."""
    import py_compile
    target = vllm_root / "distributed/device_communicators/cuda_communicator.py"
    if not target.exists():
        print(f"not found: {target}")
        return 2
    src = target.read_text()

    if MARKER in src:
        print("communicator already patched (marker present) — nothing to do")
        return 0
    if src.count(OLD) != 1:
        print(f"anchor not found exactly once (found {src.count(OLD)}) — vLLM version differs, patch by hand")
        return 3

    if not write:
        print(f"DRY RUN — would replace the CustomAllreduce construction ({len(OLD)} -> {len(NEW)} chars)")
        return 0

    patched = src.replace(OLD, NEW.replace("{MARKER}", MARKER))
    (target.with_suffix(target.suffix + ".bak-car")).write_text(src)
    target.write_text(patched)
    try:
        py_compile.compile(str(target), doraise=True)
        print(f"patched {target}  (syntax OK)")
        return 0
    except Exception as e:
        print(f"syntax check FAILED: {e} — restoring backup")
        target.write_text(src)
        return 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-root", required=True, help="path to the installed vllm package")
    ap.add_argument("--write", action="store_true", help="apply (default: dry run)")
    a = ap.parse_args()
    root = pathlib.Path(a.vllm_root)

    rc1 = patch_platform(root, a.write)
    rc2 = patch_communicator(root, a.write)
    if a.write:
        print(f"RESULT: platform={rc1} communicator={rc2}")
    return rc1 or rc2


if __name__ == "__main__":
    sys.exit(main())
