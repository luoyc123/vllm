docker exec -it \
  -e PYTHONPATH=/work/patch_shm \
  -e GAN_SHM_SPSC=1 \
  -e GAN_SHM_SESSION=manual-lsl \
  -e GAN_SHM_LIBRARY=/work/native/libppshm.so \
  -e GAN_SHM_USE_FUTEX=1 \
  -e GAN_SHM_D2D_STAGE=1 \
  -e GAN_SHM_EARLY_META=0 \
  -e GAN_SHM_RAW_DMA=1 \
  -e GAN_SHM_PACKED_RECV=1 \
  -e GAN_SHM_NATIVE_PUBLISHER=1 \
  -e GAN_SHM_FUSED=1 \
  -e GAN_SHM_FEEDBACK_GPU_GATE="${GAN_SHM_FEEDBACK_GPU_GATE:-auto}" \
  -e GAN_SHM_PROFILE=1 \
<<<<<<< HEAD
=======
<<<<<<< Updated upstream
  -e GAN_SHM_E2E_LATENCY="${GAN_SHM_E2E_LATENCY:-0}" \
  -e GAN_SHM_HANDOFF_LATENCY="${GAN_SHM_HANDOFF_LATENCY:-0}" \
=======
  -e GAN_SHM_PROFILE_CLOCK_PROBE=1 \
>>>>>>> Stashed changes
>>>>>>> d53c926 (profile clock align)
  -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_HOST_IP=127.0.0.1 \
  -e VLLM_CACHE_ROOT=/work/runs/manual-1008a/cache-1 \
  -e VLLM_PP_LAYER_PARTITION=18,18 \
  -e GLOO_SOCKET_IFNAME=lo \
  -e OMP_NUM_THREADS=4 \
  -e VLLM_LOGGING_LEVEL=INFO \
  linshuili-vllm-amd bash -lc '
    exec vllm serve /models/Qwen2.5-3B-Instruct \
      --served-model-name Qwen2.5-3B-Instruct \
      --dtype bfloat16 \
      --pipeline-parallel-size 2 \
      --tensor-parallel-size 1 \
      --distributed-executor-backend mp \
      --nnodes 2 \
      --node-rank 1 \
      --master-addr 127.0.0.1 \
      --master-port 29745 \
      --max-model-len 4096 \
      --max-num-seqs 8 \
      --max-num-batched-tokens 1024 \
      --gpu-memory-utilization 0.80 \
      --async-scheduling \
      --enforce-eager \
      --disable-custom-all-reduce \
      --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/work/results/vllm_profile/shm\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":false,\"torch_profiler_with_memory\":false}" \
      --generation-config vllm \
      --no-enable-prefix-caching \
      --headless
  '
