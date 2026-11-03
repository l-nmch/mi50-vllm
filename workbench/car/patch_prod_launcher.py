"""Put the MI50 CAR backend into the prod llama-swap launcher.

Surgical edits only — the vllm serve flags are byte-identical to the test launcher apart from
`--disable-custom-all-reduce`, which is what forces RCCL in prod and must go.

Deliberate flag choices:
  IMAGE          v31-dflash:car  (CAR compiled + patched at build time)
  CAR_CAP_MODE=7 direct node insertion — the ONLY capture mode that works end to end
                 (6 = child-graph passes the harness but corrupts the real model)
  CAR_EAGER=0    the eager path is not correct for multi-collective use
  *(NOT set)*    GPU_MAX_HW_QUEUES / HIP_FORCE_DEV_KERNARG — measured -13 % / -28 % on gfx906
  *(NOT set)*    use_local_argmax_reduction — implemented but neutral; leave it off
  lib path       /opt/car/libcar3.so — baked into the image; prod has no /car mount
"""
import pathlib
import shutil
import sys

P = pathlib.Path("/srv/src/p2p-tools/llama_swap_flashnext.sh")
s = P.read_text()
orig = s

if "VLLM_MI50_CAR" in s:
    print("already patched — nothing to do")
    sys.exit(0)

shutil.copy2(P, P.with_suffix(".sh.bak-preCAR"))

# 1) image
s = s.replace("  v31-dflash:1.33 \\\n", "  v31-dflash:car \\\n")

# 2) backend env
anchor = "  -e HIP_VISIBLE_DEVICES=0,1,2,3 \\\n"
assert s.count(anchor) == 1, "HIP_VISIBLE_DEVICES anchor"
s = s.replace(anchor, anchor +
              "  -e VLLM_MI50_CAR=1 \\\n"
              "  -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so \\\n"
              "  -e VLLM_MI50_CAR_SHM=/vllm_mi50_car_flags \\\n"
              "  -e CAR_CAP_MODE=7 \\\n"
              "  -e CAR_EAGER=0 \\\n")

# 3) the flag that forces RCCL (last argument, no continuation backslash)
assert s.count("  --disable-custom-all-reduce\n") == 1, "disable-custom-all-reduce anchor"
s = s.replace("  --disable-custom-all-reduce\n", "")

# 4) stale /dev/shm flags page from a crashed run
s = s.replace('docker rm -f "$NAME" flashnext >/dev/null 2>&1',
              'docker rm -f "$NAME" flashnext >/dev/null 2>&1\nrm -f /dev/shm/vllm_mi50_car_flags')

P.write_text(s)
print(f"patched {P}  ({len(orig)} -> {len(s)} bytes)")
print("backup:", P.with_suffix(".sh.bak-preCAR"))
for line in s.splitlines():
    if any(k in line for k in ("v31-dflash", "VLLM_MI50_CAR", "CAR_CAP_MODE", "CAR_EAGER",
                               "disable-custom-all-reduce", "vllm_mi50_car_flags")):
        print("  |", line)
