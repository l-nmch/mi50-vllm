# v31-dflash:1.39-kv-multikv — 1.39-kv with ONE Python file replaced so MultiConnector can chain
# [MooncakeConnector (HIP transfer, kv_buffer_device=cuda) + MooncakeStoreConnector (L1 DRAM / L2 SSD)].
#
# Why: vLLM upstream's MultiConnectorPromMetrics.observe() asserts every child connector exports
# Prometheus metrics. MooncakeConnector does not (only MooncakeStoreConnector does), so the engine core
# dies on the first request of a chained deployment. The patch skips children without metrics.
# Full diff: multi_connector.patch.  Re-generate it against the new base after any image bump.
FROM v31-dflash:1.39-kv
COPY multi_connector.patched.py \
     /usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py
