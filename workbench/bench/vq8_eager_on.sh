#!/bin/bash
PORT=8818
IMG=vllm-gfx906:0.31.0-dot4-ptqr-mc
docker rm -f vq8-on >/dev/null 2>&1; sleep 3
docker create --name vq8-on --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri --group-add 993 --group-add video   --ipc host --network host -v /srv/models:/models:ro -v /srv/patch-stage/v031-merge-recon/wt/build/temp.linux-x86_64-cpython-312/_gfx906_fa_C.cpython-312-x86_64-linux-gnu.so:/usr/local/lib/python3.12/dist-packages/vllm/_gfx906_fa_C.cpython-312-x86_64-linux-gnu.so:ro -v /srv/patch-stage/v031-merge-recon/wt/vllm/gfx906_fa/gfx906_fa_paged.py:/usr/local/lib/python3.12/dist-packages/vllm/gfx906_fa/gfx906_fa_paged.py:ro -v /srv/patch-stage/v031-merge-recon/wt/vllm/gfx906_fa/gfx906_fa_backend.py:/usr/local/lib/python3.12/dist-packages/vllm/gfx906_fa/gfx906_fa_backend.py:ro   -e VLLM_USE_V2_MODEL_RUNNER=1 -e FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE   -e HIP_VISIBLE_DEVICES=0,1,2,3 -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0   -e GFX906_FA_INT8_KV_V=1 -e GFX906_FA_INT8_KV_V_DEBUG=1 -e GFX906_FA_FWD_DEBUG=1 -e VLLM_GFX906_DOT4=col -e VLLM_GFX906_SINGLE_LAYOUT=1   $IMG vllm serve /models/Qwen3.8-27B-GPTQ-INT8-W8A8-GS128-PTQR     --served-model-name vq8 --tensor-parallel-size 4 --dtype float16     --kv-cache-dtype float16 --mamba-ssm-cache-dtype float32     --max-model-len 32768 --max-num-seqs 16 --max-num-batched-tokens 1632     --gpu-memory-utilization 0.92 --trust-remote-code --host 0.0.0.0 --port $PORT     --enforce-eager     --speculative-config '{"method":"dflash","model":"/models/Qwen3.8-27B-DFlash2-GPTQ-INT8-W8A8-GS128-PTQR","num_speculative_tokens":7,"kv_cache_dtype":"float16","attention_backend":"CUSTOM"}'     >/dev/null 2>&1
docker start vq8-on >/dev/null
for i in $(seq 1 200); do
  curl -s -o /dev/null --max-time 3 http://127.0.0.1:$PORT/health && { echo READY; break; }
  docker ps --format '{{.Names}}' | grep -qx vq8-on || { echo DIED; break; }
  sleep 5
done
