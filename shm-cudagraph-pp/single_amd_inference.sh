docker exec -it \
  -e VLLM_LOGGING_LEVEL=INFO \
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_HOST_IP=127.0.0.1 \
  linshuili-vllm-amd bash -lc '
    set -x
    exec vllm serve /models/Qwen2.5-3B-Instruct \
      --served-model-name Qwen2.5-3B-Instruct \
      --dtype bfloat16 \
      --pipeline-parallel-size 1 \
      --tensor-parallel-size 1 \
      --host 127.0.0.1 \
      --port 8001 \
      --async-scheduling \
      --max-model-len 4096 \
      --max-num-seqs 8 \
      --max-num-batched-tokens 1024 \
      --disable-custom-all-reduce \
      --generation-config vllm \
      --distributed-executor-backend mp \
      --no-enable-prefix-caching
      '