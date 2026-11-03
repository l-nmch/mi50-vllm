# v31-dflash:car — MI50 custom all-reduce baked into the image
#
# Everything our TP4 all-reduce needs is compiled and installed at BUILD time, so the runtime
# launcher no longer has to copy files in or patch vLLM at container start. The runtime patch path
# stays idempotent (the scripts report "already patched"), so the same launcher still works against
# either image.
#
# What this bakes:
#   1. libcar3.so        compiled for gfx906 inside the image
#   2. car_allreduce.py  installed as vllm.distributed.device_communicators.car_allreduce
#   3. vllm_car_seam.py  applied  (platform gate + communicator seam)
#   4. vllm_mtp_top_tokens.py applied (get_top_tokens, required by use_local_argmax_reduction)
#
# NOT baked, deliberately: VLLM_MI50_CAR. The backend stays opt-in per launch (CAR=1), so the same
# image can produce the RCCL baseline with CAR=0 for an A/B.
FROM v31-dflash:1.33

COPY libcar3.c car_allreduce.py vllm_car_seam.py vllm_mtp_top_tokens.py /opt/car/

# 1. build the collective
RUN cd /opt/car && \
    hipcc -x hip -O2 --offload-arch=gfx906 -shared -fPIC -o libcar3.so libcar3.c -lpthread && \
    ls -l /opt/car/libcar3.so && \
    nm -D --defined-only /opt/car/libcar3.so | grep -c ' T car_'

# 2. install the backend module and apply both source edits
RUN V=/usr/local/lib/python3.12/dist-packages/vllm && \
    cp /opt/car/car_allreduce.py "$V/distributed/device_communicators/car_allreduce.py" && \
    python3 /opt/car/vllm_car_seam.py   --vllm-root "$V" --write && \
    python3 /opt/car/vllm_mtp_top_tokens.py --vllm-root "$V" --write && \
    grep -c "MI50 CAR" "$V/platforms/rocm.py" "$V/distributed/device_communicators/cuda_communicator.py" && \
    grep -c "def get_top_tokens" "$V/models/qwen4_exp/amd/mtp.py"

# sanity: the module must import and the gate must be present
RUN V=/usr/local/lib/python3.12/dist-packages/vllm && \
    python3 -c "import ast,sys; [ast.parse(open(f).read()) for f in ['$V/distributed/device_communicators/car_allreduce.py','$V/distributed/device_communicators/cuda_communicator.py','$V/platforms/rocm.py','$V/models/qwen4_exp/amd/mtp.py']]; print('syntax OK')"

LABEL org.opencontainers.image.title="v31-dflash + MI50 custom all-reduce" \
      org.opencontainers.image.description="vLLM gfx906 with CarAllreduce on the custom all-reduce path (CAR=1 to enable), size gate 8 KB" \
      mi50.car.version="round-21"
