# Test/profiling toolchain on top of the CURRENT prod image (v31-dflash:1.43-dot4v12).
# SIBLING tag: prod keeps running 1.43-dot4v12; this image is for measurement windows.
FROM v31-dflash:1.43-dot4v12

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends gdb strace ltrace procps file ca-certificates && rm -rf /var/lib/apt/lists/*

# py-spy = Python CPU sampling (needs only CAP_SYS_PTRACE at run time)
# perfetto = trace_processor SQL over rocprof-sys perfetto traces
RUN pip install --break-system-packages --no-cache-dir py-spy perfetto

COPY . /opt/testkit/
RUN chmod +x /opt/testkit/*.sh /opt/testkit/*.py \
 && python3 /opt/testkit/rocpd_summary.py 2>&1 | head -2 \
 && python3 /opt/testkit/summarize_trace.py --selftest

RUN set -e; py-spy --version; gdb --version | head -1; strace -V | head -1; /opt/rocm/bin/rocprof-sys-run --version 2>&1 | head -1; /opt/rocm/bin/rocprofv3 --version 2>&1 | head -1

LABEL org.opencontainers.image.description="prod 1.43-dot4v12 + profiling/test toolchain (sibling tag, not for prod)"
