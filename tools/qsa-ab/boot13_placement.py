#!/usr/bin/env python3
"""boot13_placement.py — boot #13 with placement attribution.

Round-1 amendments (from the panel) folded in:
  * 5 s cadence, not 30 s                     (all five: 15 s already missed a transient)
  * sample until container DEATH, not just READY  (glm: "once at idle" presumes survival)
  * KFD per-PID per-card VRAM                 (qwen/claude; verified working on this box)
  * per-card mem_info_vram_used AND gtt_used  (google; gtt is where an ANON pool must land)
  * /proc/<pid>/maps not /proc/<pid>/fd       (chatgpt: fd can close, the mapping persists)
  * VmRSS + smaps_rollup as the ANON gauge    (qwen Bug 1: ANON=1 copies shards to anon RSS,
                                               so `Cached` must NOT be the primary counter)
  * each sample tagged with the engine log's last frame
  * baseline captured at T=0 so every reading is a delta
Decision table (corrected per qwen Bug 1):
  sidecar VRAM ~0 + sidecar VmRSS -> +29.8 GiB          -> design holds (table is host-anon)
  sidecar VRAM ~7.45 GiB/card                          -> the int4 TP4 shard is on the card
  worker PIDs carry ~11 GiB, sidecar ~0                -> in-process raw allocation (not PLE placement)
  no PID accounts for the device total                 -> driver/unattributed
"""
import json
import os
import re
import subprocess
import sys
import time

NAME = "qsa-ab-boot13"
IMG = os.environ.get("IMG", "mi50-vllm:2.1-qsa")
MODEL = "/srv/models/Qwen3.8-Flash-Next-W4A8-ple-int4"
PLE = "/srv/models/ple-quant-ours"
CFG = "/srv/worktrees/disagg/tools/qsa-ab/config-fullctx.json"
OUT = "/srv/patch-stage/qsa-test"
CACHE = f"/srv/vllm-caches/boot13-{IMG.replace('/','_').replace(':','_')}"
STAMP = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
SAMPLE_F = f"{OUT}/boot13-samples-{STAMP}.txt"
LOG_F = f"{OUT}/boot13-engine-{STAMP}.log"
GIB = 1 << 30
GID_MAP = {}  # KFD gpu_id -> drm card, set in main()


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def rd(path, default=0):
    try:
        return int(open(path).read().strip())
    except Exception:
        return default


def cards():
    """Per-card vram/gtt used, exact bytes from sysfs (skip phantom 0-total cards)."""
    out = []
    for n in range(8):
        base = f"/sys/class/drm/card{n}/device"
        if not os.path.isdir(base):
            continue
        tot = rd(f"{base}/mem_info_vram_total")
        if tot == 0:
            continue
        out.append((n, rd(f"{base}/mem_info_vram_used"), rd(f"{base}/mem_info_gtt_used"), tot))
    return out


def gpu_ids():
    """KFD gpu_id -> drm card index.

    The KFD topology node carries gpu_id + properties.location_id, and
    location_id == (pci_bus << 8) | (dev << 3) | fn. The drm card's uevent
    carries PCI_SLOT_NAME, so bus number is the join key. AMDGPU does not
    expose /sys/class/drm/cardN/device/kfd on this kernel, hence topology.
    """
    bus2card = {}
    for n in range(8):
        base = f"/sys/class/drm/card{n}/device"
        if not os.path.isdir(base):
            continue
        try:
            slot = ""
            for line in open(f"{base}/uevent"):
                if line.startswith("PCI_SLOT_NAME="):
                    slot = line.split("=", 1)[1].strip()
            if slot:
                bus = int(slot.split(":")[1], 16)
                bus2card[bus] = n
        except Exception:
            continue
    m = {}
    topo = "/sys/class/kfd/kfd/topology/nodes"
    try:
        nodes = os.listdir(topo)
    except Exception:
        return m
    for node in nodes:
        d = f"{topo}/{node}"
        gid = rd(f"{d}/gpu_id")
        if gid == 0:  # CPU node
            continue
        loc = 0
        try:
            for line in open(f"{d}/properties"):
                if line.lower().startswith("location_id"):
                    loc = int(line.split()[1])
        except Exception:
            pass
        bus = loc >> 8
        if bus in bus2card:
            m[str(gid)] = bus2card[bus]
    return m


def kfd_pids():
    """Per-PID VRAM from KFD sysfs: /sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>."""
    res = {}
    try:
        pids = os.listdir("/sys/class/kfd/kfd/proc")
    except Exception:
        return res
    for pid in pids:
        tot = 0
        per_gpu = {}
        for f in os.listdir(f"/sys/class/kfd/kfd/proc/{pid}"):
            if f.startswith("vram_"):
                v = rd(f"/sys/class/kfd/kfd/proc/{pid}/{f}")
                per_gpu[f[5:]] = v
                tot += v
        if tot > 0:
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()[:48]
            except Exception:
                cmd = "?"
            res[pid] = (tot, cmd.strip(), per_gpu)
    return res


def container_pids():
    """PIDs inside the container, with cmdline, to find the PLE sidecar."""
    r = sh(f"docker top {NAME} -eo pid,args 2>/dev/null")
    out = []
    for line in r.stdout.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        pid, _, args = line.partition(" ")
        out.append((pid.strip(), args.strip()))
    return out


def sidecar(pids):
    """The PLE sidecar: a container process whose cmdline mentions ple_offload/PleOffload."""
    hits = [(p, a) for p, a in pids
            if re.search(r"ple_offload|PleOffload|ple-worker", a, re.I)]
    return hits


def proc_mem(pid):
    """VmRSS/VmSwap + smaps_rollup Anon/Shared_File, read on the HOST (container shares the pid ns)."""
    d = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(("VmRSS:", "VmSwap:", "VmSize:")):
                k, v = line.split(":", 1)
                d[k] = v.strip()
    except Exception:
        return d
    try:
        for line in open(f"/proc/{pid}/smaps_rollup"):
            if line.startswith(("Rss:", "Pss:", "Anonymous:", "Shared_Clean:", "Shared_Dirty:")):
                k, v = line.split(":", 1)
                d["smaps_" + k] = v.strip()
    except Exception:
        pass
    try:
        maps = open(f"/proc/{pid}/maps").read()
        d["maps_ples_int4"] = len(re.findall(r"ples_int4", maps))
        d["maps_total"] = len(maps.splitlines())
    except Exception:
        pass
    return d


def frame():
    """Last meaningful engine log line, so a memory step maps to a named stage."""
    r = sh(f"docker logs --tail 400 {NAME} 2>&1")
    keys = ("Loading weights", "repack", "spawn", "PleOffload", "KV cache", "startup complete",
            "profile", "Memory profiling", "Capture", "create_weights", "stubbed")
    last = ""
    for line in r.stdout.splitlines():
        if any(k.lower() in line.lower() for k in keys):
            last = line.strip()[:120]
    return last or "(no frame marker yet)"


def sample(label, gid_map=None):
    gid_map = GID_MAP if gid_map is None else gid_map
    lines = [f"\n=== {time.strftime('%H:%M:%SZ', time.gmtime())} [{label}]"]
    cs = cards()
    for n, v, g, t in cs:
        lines.append(f"  card{n}: vram {v/GIB:6.2f}/{t/GIB:.2f} GiB   gtt {g/GIB:6.2f} GiB")
    pids = kfd_pids()
    by_card = {}
    for pid, (tot, cmd, per_gpu) in pids.items():
        for gid, v in per_gpu.items():
            if v <= 0:
                continue
            n = gid_map.get(gid, f"gpu{gid}")
            by_card.setdefault(n, []).append((v, pid, cmd))
    for n in sorted(by_card, key=str):
        tot = sum(v for v, _, _ in by_card[n])
        lines.append(f"  card{n} KFD total {tot/GIB:6.2f} GiB across {len(by_card[n])} pid(s):")
        for v, pid, cmd in sorted(by_card[n], reverse=True)[:6]:
            lines.append(f"      {v/GIB:6.2f} GiB  pid {pid}  {cmd}")
    cps = container_pids()
    sc = sidecar(cps)
    lines.append(f"  container procs: {len(cps)}   sidecar matches: {len(sc)}")
    for pid, args in sc:
        m = proc_mem(pid)
        kfd = pids.get(pid, (0, "", {}))
        lines.append(f"    sidecar pid {pid}  {args[:70]}")
        lines.append(f"      KFD vram {kfd[0]/GIB:.2f} GiB   VmRSS {m.get('VmRSS','?')}   VmSwap {m.get('VmSwap','?')}")
        lines.append(f"      smaps Anon {m.get('smaps_Anonymous','?')}  Shared_Clean {m.get('smaps_Shared_Clean','?')}")
        lines.append(f"      maps: {m.get('maps_ples_int4','?')} ples_int4 lines / {m.get('maps_total','?')} total")
    if not sc:
        lines.append("    (no sidecar match — dumping all container cmdlines)")
        for pid, args in cps[:12]:
            lines.append(f"      pid {pid}: {args[:80]}")
    mi = {}
    for line in open("/proc/meminfo"):
        k = line.split(":")[0]
        if k in ("MemAvailable", "Cached", "AnonPages", "Mlocked"):
            mi[k] = line.split(":", 1)[1].strip()
    lines.append(f"  host: {mi}")
    lines.append(f"  frame: {frame()}")
    with open(SAMPLE_F, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def _sample_loop(t0):
    """Sample every 5 s, through READY and on to container death."""
    ready = False
    while time.time() - t0 < 1200:  # 20 min hard stop
        el = int(time.time() - t0)
        running = sh(f"docker inspect -f '{{{{.State.Running}}}}' {NAME}").stdout.strip()
        if running != "true":
            sample(f"DEAD t+{el}s")
            return ready
        sample(f"t+{el}s")
        if not ready and sh(f"docker logs {NAME} 2>&1").stdout.find("Application startup complete") >= 0:
            ready = True
            print("READY", flush=True)
        if ready and el > 60:
            time.sleep(5)
            sample(f"idle t+{el}s")
            return ready
        time.sleep(5)
    return ready


def main():
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    global GID_MAP
    gid_map = gpu_ids()
    GID_MAP = gid_map
    print(f"KFD gpu_id -> card map: {gid_map}")
    # T=0 baseline BEFORE anything starts
    base = cards()
    print("T=0 baseline (prod must be down):")
    for n, v, g, t in base:
        print(f"  card{n}: vram {v/GIB:6.2f} GiB  gtt {g/GIB:6.2f} GiB  ({t/GIB:.2f} total)")
    busy = [n for n, v, g, t in base if v / GIB > 1.0]
    if busy:
        print(f"\nREFUSING TO BOOT: cards {busy} already hold >1 GiB. Prod is up. "
              f"Get a window first — hipMemGetInfo is device-wide", file=sys.stderr)
        return 2

    sh(f"docker rm -f {NAME}")

    envs = (
        "-e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE "
        "-e TRITON_CACHE_DIR=/root/.triton/cache -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/torchinductor "
        "-e VLLM_MTP_DENSE=1 -e VLLM_PLE_CPU_OFFLOAD=1 -e VLLM_PLE_QUANT_DIR=/ple/ples_int4 "
        "-e VLLM_PLE_IPC_PATH=ipc:///tmp/vllm-ple-offload.sock "
        "-e VLLM_PLE_OFFLOAD_READY_TIMEOUT=3600 -e PLE_OFFLOAD_ANON=1 "
        "-e VLLM_GFX906_QWEN4_EXP_ALLOW_FULL_CUDAGRAPH=1 "
        "-e VLLM_MI50_CAR=1 -e VLLM_MI50_CAR_LIB=/opt/car/libcar3.so "
        f"-e VLLM_MI50_CAR_SHM=/vllm_mi50_carflags{int(time.time())} "
        "-e CAR_CAP_MODE=7 -e CAR_EAGER=0 -e VLLM_GFX906_BANNER=1 -e HIP_VISIBLE_DEVICES=0,1,2,3"
    )
    # deliberately NO python file mounts: the image carries them
    cmd = f"""docker run -d --name {NAME} \
      --device=/dev/kfd --device=/dev/dri --group-add video --group-add 993 \
      --shm-size=32g --network host \
      --cap-add=SYS_NICE --cap-add=IPC_LOCK --security-opt seccomp=unconfined \
      -v {MODEL}:/models/Qwen3.8-Flash-Next-W4A8-ple-int4:ro \
      -v {CFG}:/models/Qwen3.8-Flash-Next-W4A8-ple-int4/config.json:ro \
      -v {PLE}:/ple:ro \
      -v {CACHE}/vllm:/root/.cache/vllm -v {CACHE}/triton:/root/.triton/cache \
      -v {CACHE}/inductor:/root/.cache/torchinductor \
      {envs} {IMG} \
      vllm serve /models/Qwen3.8-Flash-Next-W4A8-ple-int4 \
        --served-model-name local-flashnext \
        --tensor-parallel-size 4 --enable-expert-parallel \
        --dtype float16 --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32 \
        --max-model-len 262144 --max-num-seqs 10 --max-num-batched-tokens 512 \
        --gpu-memory-utilization 0.93 --trust-remote-code \
        --host 0.0.0.0 --port 8000 \
        --speculative-config '{{"method":"mtp","num_speculative_tokens":3}}' \
        --compilation-config '{{"cudagraph_capture_sizes":[4,8,12,16,24,32,40],"cudagraph_mode":"FULL"}}'"""
    r = sh(cmd)
    if r.returncode != 0:
        print("docker run failed:", r.stdout, r.stderr, file=sys.stderr)
        return 1

    t0 = time.time()
    ready = False
    try:
        ready = _sample_loop(t0)
    finally:
        # NEVER leave the container behind: the daemon restores prod on every terminal path,
        # and a surviving test container collides with it on the same cards.
        sh(f"docker logs {NAME} > {LOG_F} 2>&1")
        sh(f"docker rm -f {NAME}")
        print(f"container {NAME} removed (finally)", flush=True)

    sh(f"docker logs {NAME} > {LOG_F} 2>&1")
    log = open(LOG_F, errors="ignore").read() if os.path.exists(LOG_F) else ""

    def c(pat, flags=re.I):
        return len(re.findall(pat, log, flags))

    print("\n########## THE TEN ##########")
    print(f"  1 PleOffload: registered  {c('PleOffload: registered')}")
    print(f"  2 stubbed (should be >0)  {c('stubbed')}")
    print(f"  3 backend/PLE line        {[l.strip()[:110] for l in log.splitlines() if 'PleOffload' in l or 'PLE quant' in l][:3]}")
    print(f"  4 qsa.py:964 warning      {c('beyond the top-k kernel')}")
    kv = re.findall(r"GPU KV cache size: [\d,]+ tokens", log)
    print(f"  5 KV figure               {kv[-1] if kv else 'n/a'}")
    for p in ("illegal memory access", "HSA_STATUS_ERROR", "OutOfMemoryError", "hipErrorInvalidValue"):
        print(f"    {p:24s} {c(p)}")
    print(f"  samples -> {SAMPLE_F}")
    print(f"  engine log -> {LOG_F}")
    sh(f"docker rm -f {NAME}")
    print("\ncontainer removed; cards:")
    for n, v, g, t in cards():
        print(f"  card{n}: vram {v/GIB:6.2f}  gtt {g/GIB:6.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
