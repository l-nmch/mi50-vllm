#!/usr/bin/env python3
"""manual_sample.py <seconds> [interval] — per-process VRAM/RSS + per-card vram/gtt.

Attribution only; it never touches the container. Sidecar is identified structurally
(a container process that is NOT one of the TP workers and holds ≥1 GiB RSS), because
its cmdline is a bare `multiprocessing.spawn` child and carries no 'ple' string.
"""
import os
import re
import subprocess
import sys
import time

NAME = os.environ.get("NAME", "qsa-ab-manual")
GIB = 1 << 30
DUR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
IV = int(sys.argv[2]) if len(sys.argv) > 2 else 10


def rd(p, d=0):
    try:
        return int(open(p).read().strip())
    except Exception:
        return d


def cards():
    out = []
    for n in range(8):
        b = f"/sys/class/drm/card{n}/device"
        if not os.path.isdir(b) or rd(f"{b}/mem_info_vram_total") == 0:
            continue
        out.append((n, rd(f"{b}/mem_info_vram_used"), rd(f"{b}/mem_info_gtt_used")))
    return out


def gid_map():
    bus = {}
    for n in range(8):
        b = f"/sys/class/drm/card{n}/device"
        if not os.path.isdir(b):
            continue
        try:
            for line in open(f"{b}/uevent"):
                if line.startswith("PCI_SLOT_NAME="):
                    bus[int(line.split("=")[1].strip().split(":")[1], 16)] = n
        except Exception:
            pass
    m = {}
    for node in os.listdir("/sys/class/kfd/kfd/topology/nodes"):
        d = f"/sys/class/kfd/kfd/topology/nodes/{node}"
        g = rd(f"{d}/gpu_id")
        if not g:
            continue
        loc = 0
        try:
            for line in open(f"{d}/properties"):
                if line.lower().startswith("location_id"):
                    loc = int(line.split()[1])
        except Exception:
            pass
        if (loc >> 8) in bus:
            m[str(g)] = bus[loc >> 8]
    return m


def kfd():
    """pid -> (total bytes, {card: bytes})"""
    out = {}
    try:
        pids = os.listdir("/sys/class/kfd/kfd/proc")
    except Exception:
        return out
    for p in pids:
        tot, per = 0, {}
        for f in os.listdir(f"/sys/class/kfd/kfd/proc/{p}"):
            if f.startswith("vram_"):
                v = rd(f"/sys/class/kfd/kfd/proc/{p}/{f}")
                if v:
                    per[f[5:]] = v
                    tot += v
        if tot > 0:
            out[p] = (tot, per)
    return out


def procs():
    r = subprocess.run(f"docker top {NAME} -eo pid,args", shell=True,
                       capture_output=True, text=True)
    ps = []
    for line in r.stdout.splitlines()[1:]:
        line = line.strip()
        if line:
            pid, _, args = line.partition(" ")
            ps.append((pid.strip(), args.strip()))
    return ps


def stat(pid):
    d = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            for k in ("VmRSS", "VmSwap", "VmSize"):
                if line.startswith(k):
                    d[k] = int(line.split()[1]) // 1024  # MiB
    except Exception:
        pass
    return d


def frame():
    r = subprocess.run(f"docker logs --tail 300 {NAME} 2>&1", shell=True,
                       capture_output=True, text=True)
    keys = ("Loading weights", "Loading safetensors", "repack", "spawn",
            "PleOffload", "KV cache", "startup complete", "profiling", "Capture",
            "create_weights", "stubbed", "registered", "Error", "error")
    last = ""
    for line in r.stdout.splitlines():
        if any(k.lower() in line.lower() for k in keys):
            last = re.sub(r"\s+", " ", line.strip())[:130]
    return last or "(none)"


def main():
    gm = gid_map()
    print(f"gpu->card {gm}", flush=True)
    t0 = time.time()
    while time.time() - t0 < DUR:
        el = int(time.time() - t0)
        cs = cards()
        print(f"\n--- t+{el}s  " + "  ".join(
            f"c{n}:{v/GIB:.2f}/{g/GIB:.2f}" for n, v, g in cs), flush=True)
        k = kfd()
        for pid, args in procs():
            tot, per = k.get(pid, (0, {}))
            st = stat(pid)
            tag = ""
            if "Worker_TP" in args:
                tag = re.search(r"Worker_TP\d", args).group(0)
            elif "EngineCore" in args:
                tag = "EngineCore"
            elif "vllm serve" in args:
                tag = "APIServer"
            elif "spawn_main" in args:
                tag = "spawn-child"
            else:
                tag = "other"
            cards_s = ",".join(f"c{gm.get(g, g)}={v/GIB:.2f}" for g, v in per.items()) or "-"
            print(f"   {tag:12s} pid {pid:>8}  vram {tot/GIB:6.2f} GiB [{cards_s}]"
                  f"  RSS {st.get('VmRSS', 0)/1024:7.2f} GiB  swap {st.get('VmSwap', 0)/1024:5.2f}",
                  flush=True)
        print(f"   frame: {frame()}", flush=True)
        r = subprocess.run(f"docker inspect -f '{{{{.State.Running}}}}' {NAME}",
                           shell=True, capture_output=True, text=True)
        if r.stdout.strip() != "true":
            print("CONTAINER NOT RUNNING", flush=True)
            break
        time.sleep(IV)


if __name__ == "__main__":
    main()
