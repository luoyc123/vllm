docker run -d \
  --cpuset-cpus="0-17,36-53" \
  --cpuset-mems="0" \
  --name linshuili-vllm-nv \
  --gpus device=0 \
  --ipc=host \
  --network=host \
  -v /data/models/Qwen2.5-14B-Instruct:/models/Qwen2.5-14B-Instruct:ro \
  -v /data/linshuili/gloo_infer:/work \
  --entrypoint /bin/bash vllm/vllm-openai:latest -lc 'sleep infinity' \