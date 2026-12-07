#!/usr/bin/env bash
set -Eeuo pipefail

# 在宿主机执行。每轮会：
#   1. 停掉两个 PP rank 的 vLLM；
#   2. 重建 SHM，再用新的分层启动 NV rank 0 (API Server) / AMD rank 1 (Headless)；
#   3. 等待 NV 的 PORT 端口可用；
#   4. 在 NV 容器内执行 vllm bench serve；
#   5. 保存完整 stdout、vLLM JSON 结果和汇总 TSV。
#
# 默认启用当前 CUDA Graph 启动脚本中的 fused、early metadata 和 feedback GPU gate。
# 如果容器名或结果目录不同，可以这样覆盖：
#   AMD_CONTAINER=... NV_CONTAINER=... ./sweep_nvrank0_pp_partition.sh
# 默认负载：14B 模型、100 请求、128 输入/64 输出、request-rate inf、最多 8 并发。
# 服务端不传 --max-num-seqs，使用当前 vLLM 的默认值，与 profile_cudagraph 脚本一致。
# 关闭 feedback gate：GAN_SHM_FEEDBACK_GPU_GATE=0 PARTITIONS='30,18' ./sweep_nvrank0_pp_partition.sh
# 换模型需同步调整容器中的模型挂载、TOTAL_LAYERS、运行参数和 SHM 容量。

AMD_CONTAINER="${AMD_CONTAINER:-linshuili-vllm-amd}"
NV_CONTAINER="${NV_CONTAINER:-linshuili-vllm-nv}"
MODEL="${MODEL:-/models/Qwen2.5-14B-Instruct}"
MODEL_NAME="${MODEL_NAME:-${MODEL##*/}}"
TOTAL_LAYERS="${TOTAL_LAYERS:-48}"
PARTITION_STEP="${PARTITION_STEP:-2}"
DTYPE="${DTYPE:-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.80}"
RANDOM_INPUT_LEN="${RANDOM_INPUT_LEN:-128}"
RANDOM_OUTPUT_LEN="${RANDOM_OUTPUT_LEN:-64}"
NUM_PROMPTS="${NUM_PROMPTS:-100}"
REQUEST_RATE="${REQUEST_RATE:-inf}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
AMD_ROCBLAS_USE_HIPBLASLT="${AMD_ROCBLAS_USE_HIPBLASLT:-auto}"
AMD_ATTENTION_BACKEND="${AMD_ATTENTION_BACKEND:-auto}"
PREFLIGHT_MAX_TOKENS="${PREFLIGHT_MAX_TOKENS:-2048}"
PORT="${PORT:-18082}"
MASTER_PORT="${MASTER_PORT:-29745}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-1800}"
PREFLIGHT_REQUIRED="${PREFLIGHT_REQUIRED:-1}"
PARTITIONS="${PARTITIONS:-}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
RESULT_ROOT="${RESULT_ROOT:-$PWD/nvrank0_sweep_results/$RUN_TAG}"
SUMMARY="$RESULT_ROOT/summary.tsv"
SCRIPT_LOG="$RESULT_ROOT/sweep.log"
STATE_FILE="$RESULT_ROOT/state.env"
BATCH_PID=""

# 两个容器共用的环境变量；优化开关支持宿主机环境变量覆盖，便于 A/B 对比。
COMMON_ENV=(
  -e PYTHONPATH=/work/patch_shm
  -e GAN_SHM_SPSC=1
  -e GAN_SHM_PP_DECODE_BALANCE="${GAN_SHM_PP_DECODE_BALANCE:-1}"
  -e GAN_SHM_PP_DECODE_BALANCE_MODE="${GAN_SHM_PP_DECODE_BALANCE_MODE:-dynamic}"
  -e GAN_SHM_SESSION=manual-lsl
  -e GAN_SHM_LIBRARY=/work/native/libppshm.so
  -e GAN_SHM_USE_FUTEX=1
  -e GAN_SHM_D2D_STAGE=1
  -e GAN_SHM_EARLY_META="${GAN_SHM_EARLY_META:-1}"
  -e GAN_SHM_RAW_DMA=1
  -e GAN_SHM_PACKED_RECV=1
  -e GAN_SHM_NATIVE_PUBLISHER=1
  -e GAN_SHM_FUSED="${GAN_SHM_FUSED:-1}"
  -e GAN_SHM_FEEDBACK_GPU_GATE="${GAN_SHM_FEEDBACK_GPU_GATE:-auto}"
  -e GAN_SHM_PROFILE=0
  -e VLLM_NO_USAGE_STATS=1
  -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn
  -e VLLM_HOST_IP=127.0.0.1
  -e GLOO_SOCKET_IFNAME=lo
  -e OMP_NUM_THREADS=4
  -e VLLM_LOGGING_LEVEL=INFO
)

# 只覆盖 AMD rank 的算子选择；NV rank 继续使用原来的 CUDA 实现。
AMD_TUNING_ENV=()
if [[ "$AMD_ROCBLAS_USE_HIPBLASLT" != auto ]]; then
  AMD_TUNING_ENV+=(-e "ROCBLAS_USE_HIPBLASLT=$AMD_ROCBLAS_USE_HIPBLASLT")
fi

die() {
  echo "ERROR: $*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "找不到命令: $1"
}

require_command docker
require_command curl
require_command python3
require_command timeout

initialize_run() {
  mkdir -p "$RESULT_ROOT"
  # 保存实际传入两个 rank 的配置，避免对比实验时混淆优化开关。
  printf '%s\n' "${COMMON_ENV[@]}" | sed '/^-e$/d' > "$RESULT_ROOT/transport.env"
  printf 'amd_rocblas_use_hipblaslt=%s\namd_attention_backend=%s\n' \
    "$AMD_ROCBLAS_USE_HIPBLASLT" "$AMD_ATTENTION_BACKEND" >> "$RESULT_ROOT/transport.env"
  if [[ ! -f "$SUMMARY" || "${RESET_RESULTS:-0}" == "1" ]]; then
    printf '%s\n' \
      $'partition\tserver_ready\tpreflight_ok\tbench_rc\tresult_json\tduration\tcompleted\tfailed\trequest_throughput\toutput_throughput\ttotal_token_throughput\tmean_ttft_ms\tmedian_ttft_ms\tp99_ttft_ms\tmean_tpot_ms\tmedian_tpot_ms\tp99_tpot_ms\tmean_itl_ms\tmedian_itl_ms\tp99_itl_ms' \
      > "$SUMMARY"
  fi
  touch "$SCRIPT_LOG"
  set_run_state "" "initialized"
}

set_run_state() {
  local partition="$1"
  local phase="$2"
  local state_tmp="${STATE_FILE}.tmp"
  printf '%s\n' \
    "partition=$partition" \
    "phase=$phase" \
    "updated_at=$(date '+%F %T %z')" \
    > "$state_tmp"
  mv "$state_tmp" "$STATE_FILE"
}

state_value() {
  local key="$1"
  [[ -f "$STATE_FILE" ]] || return 0
  sed -n "s/^${key}=//p" "$STATE_FILE" | head -n 1
}

check_containers() {
  docker inspect "$AMD_CONTAINER" >/dev/null 2>&1 || die "AMD 容器不存在: $AMD_CONTAINER"
  docker inspect "$NV_CONTAINER" >/dev/null 2>&1 || die "NV 容器不存在: $NV_CONTAINER"
}

start_containers() {
  [[ -x "$PWD/start_nv_container.sh" ]] || die "找不到可执行脚本: $PWD/start_nv_container.sh"
  [[ -x "$PWD/start_amd_container.sh" ]] || die "找不到可执行脚本: $PWD/start_amd_container.sh"
  # 上一轮或手工 profile 可能仍占用同名容器；重建后再初始化本轮 SHM。
  docker rm -f "$NV_CONTAINER" "$AMD_CONTAINER" >/dev/null 2>&1 || true
  echo "启动 NV 容器..."
  ./start_nv_container.sh
  echo "启动 AMD 容器..."
  ./start_amd_container.sh
  check_containers
}

stop_rm_containers() {
  [[ -x "$PWD/stop_rm_container.sh" ]] || die "找不到可执行脚本: $PWD/stop_rm_container.sh"
  echo "停止并删除本轮容器..."
  ./stop_rm_container.sh
}

stop_one() {
  local container="$1"
  # [v]llm 避免 pkill 把执行 pkill 的命令行本身匹配进去。
  docker exec "$container" bash -lc \
    'pkill -TERM -f "[v]llm" >/dev/null 2>&1 || true; sleep 3; pkill -KILL -f "[v]llm" >/dev/null 2>&1 || true' \
    >/dev/null 2>&1 || true
}

stop_servers() {
  stop_one "$AMD_CONTAINER"
  stop_one "$NV_CONTAINER"
}

reset_shm() {
  [[ -f "$PWD/shm_rm.sh" && -f "$PWD/create_shm.sh" ]] || \
    die "找不到 shm_rm.sh / create_shm.sh"
  # 当前两个初始化脚本与 COMMON_ENV 一样使用 manual-lsl 会话。
  # 上一轮失败会留下共享 error 和队列状态，每轮必须在两个 rank 停止后重建。
  echo "重建本轮 SHM..."
  bash ./shm_rm.sh
  bash ./create_shm.sh
}

start_servers() {
  local partition="$1"
  local server_dir="/tmp/vllm_pp_partition_sweep_${RUN_TAG}/${partition}"
  local -a serve_args=(
    vllm serve "$MODEL"
    --served-model-name "$MODEL_NAME"
    --dtype "$DTYPE"
    --pipeline-parallel-size 2
    --tensor-parallel-size 1
    --distributed-executor-backend mp
    --nnodes 2
    --master-addr 127.0.0.1
    --master-port "$MASTER_PORT"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --async-scheduling
    --disable-custom-all-reduce
    --generation-config vllm
    --no-enable-prefix-caching
  )
  local -a amd_attention_args=()
  if [[ "$AMD_ATTENTION_BACKEND" != auto ]]; then
    amd_attention_args=(--attention-backend "$AMD_ATTENTION_BACKEND")
  fi

  docker exec "$AMD_CONTAINER" mkdir -p "$server_dir"
  docker exec "$NV_CONTAINER" mkdir -p "$server_dir"

  # 先启动 rank 1 (AMD Headless)，再启动 NV rank 0 (API Server)；两边最终会在 master-port 上汇合。
  docker exec -d "${COMMON_ENV[@]}" "${AMD_TUNING_ENV[@]}" \
    -e VLLM_PP_LAYER_PARTITION="$partition" \
    -e VLLM_CACHE_ROOT=/work/runs/manual-1008a/cache-1 \
    "$AMD_CONTAINER" bash -lc 'log=$1; shift; exec "$@" > "$log" 2>&1' \
    bash "$server_dir/amd-rank1.log" "${serve_args[@]}" "${amd_attention_args[@]}" --node-rank 1 --headless

  docker exec -d "${COMMON_ENV[@]}" \
    -e VLLM_PP_LAYER_PARTITION="$partition" \
    -e VLLM_CACHE_ROOT=/work/runs/manual-1008a/cache-0 \
    "$NV_CONTAINER" bash -lc 'log=$1; shift; exec "$@" > "$log" 2>&1' \
    bash "$server_dir/nv-rank0.log" "${serve_args[@]}" --node-rank 0 \
    --host 127.0.0.1 --port "$PORT"
}

wait_ready() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  while (( SECONDS < deadline )); do
    # 服务绑定在 NV 容器内；宿主机的 127.0.0.1 不一定能访问到它。
    if docker exec "$NV_CONTAINER" curl -fsS --max-time 5 \
      "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  return 1
}

write_summary_row() {
  local json_file="$1"
  local partition="$2"
  local ready="$3"
  local preflight_ok="$4"
  local bench_rc="$5"

  python3 - "$json_file" "$partition" "$ready" "$preflight_ok" "$bench_rc" "$SUMMARY" <<'PY'
import json
import pathlib
import sys

json_file, partition, ready, preflight_ok, bench_rc, summary = sys.argv[1:]
keys = [
    "duration", "completed", "failed", "request_throughput",
    "output_throughput", "total_token_throughput", "mean_ttft_ms",
    "median_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms",
    "p99_tpot_ms", "mean_itl_ms", "median_itl_ms", "p99_itl_ms",
]
values = {key: "NA" for key in keys}
if pathlib.Path(json_file).is_file():
    try:
        data = json.loads(pathlib.Path(json_file).read_text())
        for key in keys:
            value = data.get(key, "NA")
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            values[key] = value
    except Exception as exc:
        print(f"warning: cannot parse {json_file}: {exc}", file=sys.stderr)

row = [partition, ready, preflight_ok, bench_rc, json_file] + [str(values[key]) for key in keys]
with open(summary, "a", encoding="utf-8") as stream:
    stream.write("\t".join(row) + "\n")
PY
}

run_preflight() {
  local partition="$1"
  local case_dir="$2"
  local request_file="$case_dir/preflight_request.json"
  local response_file="$case_dir/preflight_response.json"
  local stderr_file="$case_dir/preflight_stderr.log"
  local check_file="$case_dir/preflight_check.txt"
  local curl_rc json_rc preflight_ok

  python3 - "$MODEL_NAME" "$PREFLIGHT_MAX_TOKENS" > "$request_file" <<'PY'
import json
import sys

print(json.dumps({"model": sys.argv[1],
                  "messages": [{"role": "user", "content": "介绍一下LLM"}],
                  "max_tokens": int(sys.argv[2])}, ensure_ascii=False))
PY

  echo "[$partition] benchmark 前预检请求响应："
  set +e
  # 预检请求发往 NV 容器 (Rank 0, API Server)
  docker exec -i "$NV_CONTAINER" curl -fsS --max-time "$BENCH_TIMEOUT" \
    "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    --data-binary @- < "$request_file" 2>"$stderr_file" | tee "$response_file"
  curl_rc=${PIPESTATUS[0]}
  set -e
  echo

  set +e
  python3 - "$response_file" > "$check_file" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
try:
    data = json.loads(path.read_text())
    choices = data.get("choices") or []
    content = (((choices[0] or {}).get("message") or {}).get("content")) if choices else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("choices[0].message.content 为空")
    print("preflight_ok=1")
    print("content=" + content.replace("\n", "\\n"))
except Exception as exc:
    print("preflight_ok=0")
    print("error=" + str(exc))
    raise SystemExit(1)
PY
  json_rc=$?
  set -e

  preflight_ok=0
  if (( curl_rc == 0 && json_rc == 0 )); then
    preflight_ok=1
  fi
  printf '%s\n' \
    "partition=$partition" \
    "curl_rc=$curl_rc" \
    "json_rc=$json_rc" \
    "preflight_ok=$preflight_ok" \
    > "$case_dir/preflight_status.txt"
  cat "$check_file"
  RUN_PREFLIGHT_OK="$preflight_ok"

  if (( preflight_ok == 0 && PREFLIGHT_REQUIRED == 1 )); then
    return 1
  fi
  return 0
}

archive_server_logs() {
  local partition="$1"
  local case_dir="$2"
  local server_dir="/tmp/vllm_pp_partition_sweep_${RUN_TAG}/${partition}"
  # 更新日志文件名以匹配新的 rank 分配
  docker cp "$NV_CONTAINER:$server_dir/nv-rank0.log" "$case_dir/nv-rank0.log" >/dev/null 2>&1 || true
  docker cp "$AMD_CONTAINER:$server_dir/amd-rank1.log" "$case_dir/amd-rank1.log" >/dev/null 2>&1 || true
}

cleanup_on_interrupt() {
  # 先解除 trap，避免清理期间再次按 Ctrl-C 递归进入本函数。
  trap - INT TERM
  echo >&2
  echo "收到中断，停止当前两个 vLLM rank。" >&2
  if [[ -n "$BATCH_PID" ]] && kill -0 "$BATCH_PID" >/dev/null 2>&1; then
    kill -TERM "$BATCH_PID" >/dev/null 2>&1 || true
    wait "$BATCH_PID" >/dev/null 2>&1 || true
  fi
  stop_servers
  if [[ -x "$PWD/stop_rm_container.sh" ]]; then
    ./stop_rm_container.sh || true
  fi
  exit 130
}
trap cleanup_on_interrupt INT TERM

run_batch() {
  local -a partition_list
  local partition first
  [[ "$TOTAL_LAYERS" =~ ^[1-9][0-9]*$ ]] && (( TOTAL_LAYERS >= 2 )) || \
    die "TOTAL_LAYERS 必须是至少为 2 的整数"
  [[ "$PARTITION_STEP" =~ ^[1-9][0-9]*$ ]] && (( PARTITION_STEP < TOTAL_LAYERS )) || \
    die "PARTITION_STEP 必须是小于 TOTAL_LAYERS 的正整数"
  [[ "$MAX_CONCURRENCY" == none || "$MAX_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || \
    die "MAX_CONCURRENCY 必须是正整数或 none"
  [[ "$AMD_ROCBLAS_USE_HIPBLASLT" == auto || "$AMD_ROCBLAS_USE_HIPBLASLT" == 0 || "$AMD_ROCBLAS_USE_HIPBLASLT" == 1 ]] || \
    die "AMD_ROCBLAS_USE_HIPBLASLT 必须是 auto、0 或 1"
  [[ "$AMD_ATTENTION_BACKEND" == auto || "$AMD_ATTENTION_BACKEND" == ROCM_ATTN || "$AMD_ATTENTION_BACKEND" == TRITON_ATTN ]] || \
    die "AMD_ATTENTION_BACKEND 必须是 auto、ROCM_ATTN 或 TRITON_ATTN"
  if [[ -n "$PARTITIONS" ]]; then
    read -r -a partition_list <<< "$PARTITIONS"
  else
    partition_list=()
    for ((first = PARTITION_STEP; first < TOTAL_LAYERS; first += PARTITION_STEP)); do
      partition_list+=("${first},$((TOTAL_LAYERS - first))")
    done
  fi
  # 在启动/清理任何容器前检查全部分层，避免扫描到中途才发现配置错误。
  for partition in "${partition_list[@]}"; do
    [[ "$partition" =~ ^([1-9][0-9]*),([1-9][0-9]*)$ ]] || \
      die "非法 partition: $partition（应为 NV层数,AMD层数，且两边至少一层）"
    (( BASH_REMATCH[1] + BASH_REMATCH[2] == TOTAL_LAYERS )) || \
      die "partition $partition 的层数之和不等于 TOTAL_LAYERS=$TOTAL_LAYERS"
  done
  initialize_run
  if [[ "${BACKGROUND_BATCH:-0}" == "1" ]]; then
    # 交互控制器仍占用终端时，后台实验只写总日志，避免打断菜单输入。
    exec >> "$SCRIPT_LOG" 2>&1
  else
    exec > >(tee -a "$SCRIPT_LOG") 2>&1
  fi

  echo "结果目录: $RESULT_ROOT"
  echo "脚本日志: $SCRIPT_LOG"
  echo "NV (Rank 0, API Server) 容器: $NV_CONTAINER"
  echo "AMD (Rank 1, Headless) 容器: $AMD_CONTAINER"
  echo "模型: $MODEL；总层数: $TOTAL_LAYERS；benchmark 请求数: $NUM_PROMPTS；请求速率: $REQUEST_RATE；最大并发: $MAX_CONCURRENCY"
  echo "AMD GEMM: $AMD_ROCBLAS_USE_HIPBLASLT；AMD attention: $AMD_ATTENTION_BACKEND"
  echo "传输配置已保存: $RESULT_ROOT/transport.env"

  set_run_state "" "running"

  for partition in "${partition_list[@]}"; do
    case_dir="$RESULT_ROOT/$partition"
    mkdir -p "$case_dir"

    echo
    echo "===== 开始配置 $partition ====="
    set_run_state "$partition" "starting_containers"
    start_containers
    stop_servers
    set_run_state "$partition" "initializing_shm"
    reset_shm
    set_run_state "$partition" "starting_vllm"
    start_servers "$partition"

    ready=0
    set_run_state "$partition" "waiting_for_health"
    if wait_ready; then
      ready=1
      echo "[$partition] 服务已就绪，开始 NV 容器内 benchmark。"
    else
      echo "[$partition] 等待服务就绪超时，跳过 benchmark。" >&2
      printf '%s\n' "partition=$partition" "server_ready=0" "bench_rc=service_not_ready" > "$case_dir/status.txt"
      archive_server_logs "$partition" "$case_dir"
      write_summary_row "$case_dir/result.json" "$partition" "$ready" "NA" "service_not_ready"
      stop_rm_containers
      continue
    fi

    preflight_ok=0
    set_run_state "$partition" "preflight"
    if run_preflight "$partition" "$case_dir"; then
      preflight_ok="$RUN_PREFLIGHT_OK"
    else
      preflight_ok="$RUN_PREFLIGHT_OK"
      echo "[$partition] 预检失败，跳过 benchmark；响应已保存到 $case_dir/preflight_response.json" >&2
      printf '%s\n' "partition=$partition" "server_ready=$ready" "preflight_ok=$preflight_ok" "bench_rc=preflight_failed" > "$case_dir/status.txt"
      write_summary_row "$case_dir/result.json" "$partition" "$ready" "$preflight_ok" "preflight_failed"
      archive_server_logs "$partition" "$case_dir"
      stop_rm_containers
      continue
    fi

    printf '%s\n' \
      "partition=$partition" \
      "container=$NV_CONTAINER" \
      "base_url=http://127.0.0.1:$PORT" \
      "model=$MODEL_NAME" \
      "tokenizer=$MODEL" \
      "dtype=$DTYPE" \
      "total_layers=$TOTAL_LAYERS" \
      "max_model_len=$MAX_MODEL_LEN" \
      "max_num_seqs=vllm_default" \
      "max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS" \
      "gpu_memory_utilization=$GPU_MEMORY_UTILIZATION" \
      "random_input_len=$RANDOM_INPUT_LEN" \
      "random_output_len=$RANDOM_OUTPUT_LEN" \
      "num_prompts=$NUM_PROMPTS" \
      "request_rate=$REQUEST_RATE" \
      "max_concurrency=$MAX_CONCURRENCY" \
      "amd_rocblas_use_hipblaslt=$AMD_ROCBLAS_USE_HIPBLASLT" \
      "amd_attention_backend=$AMD_ATTENTION_BACKEND" \
      "ignore_eos=true" \
      > "$case_dir/command.txt"

    container_result_dir="/tmp/vllm_pp_partition_sweep_${RUN_TAG}/${partition}"
    result_name="result.json"
    log_file="$case_dir/benchmark.log"

    set_run_state "$partition" "benchmark"
    set +e
    # 参数直接传给 docker exec，模型路径等字符串不拼接进 shell 命令。
    bench_concurrency_args=()
    if [[ "$MAX_CONCURRENCY" != none ]]; then
      bench_concurrency_args=(--max-concurrency "$MAX_CONCURRENCY")
    fi
    timeout --signal=TERM "$BENCH_TIMEOUT" docker exec \
      "$NV_CONTAINER" vllm bench serve \
          --backend openai-chat \
          --base-url "http://127.0.0.1:$PORT" \
          --endpoint /v1/chat/completions \
          --model "$MODEL_NAME" \
          --tokenizer "$MODEL" \
          --tokenizer-mode hf \
          --dataset-name random \
          --random-input-len "$RANDOM_INPUT_LEN" \
          --random-output-len "$RANDOM_OUTPUT_LEN" \
          --num-prompts "$NUM_PROMPTS" \
          --request-rate "$REQUEST_RATE" \
          "${bench_concurrency_args[@]}" \
          --ignore-eos \
          --save-result \
          --result-dir "$container_result_dir" \
          --result-filename "$result_name" \
      2>&1 | tee "$log_file"
    bench_rc=${PIPESTATUS[0]}
    set -e

    # stdout 日志始终保存；JSON 由 vLLM 生成时再额外复制到该配置目录。
    docker cp "$NV_CONTAINER:$container_result_dir/$result_name" "$case_dir/$result_name" >/dev/null 2>&1 || true
    printf '%s\n' "partition=$partition" "server_ready=$ready" "preflight_ok=$preflight_ok" "bench_rc=$bench_rc" > "$case_dir/status.txt"
    write_summary_row "$case_dir/$result_name" "$partition" "$ready" "$preflight_ok" "$bench_rc"

    if (( bench_rc == 0 )); then
      echo "[$partition] benchmark 完成，结果已保存到 $case_dir"
    else
      echo "[$partition] benchmark 返回码为 $bench_rc，保留日志并继续下一组。" >&2
    fi

    archive_server_logs "$partition" "$case_dir"
    set_run_state "$partition" "completed"
    stop_rm_containers
  done

  set_run_state "" "finished"
  echo
  echo "===== sweep 完成 ====="
  echo "汇总: $SUMMARY"
  echo "每组目录: $RESULT_ROOT/<first,second>/"
  echo "每组测例结束后均已调用 stop_rm_container.sh 停止并删除容器。"
}

latest_result_root() {
  find "$PWD/nvrank0_sweep_results" -mindepth 1 -maxdepth 1 -type d -print 2>/dev/null | sort | tail -n 1
}

pick_result_root() {
  local candidate
  candidate="${RESULT_ROOT:-}"
  if [[ -d "$candidate" && -f "$candidate/summary.tsv" ]]; then
    printf '%s\n' "$candidate"
    return 0
  fi
  candidate="$(latest_result_root)"
  if [[ -n "$candidate" ]]; then
    printf '%s\n' "$candidate"
    return 0
  fi
  return 1
}

state_value_from_root() {
  local root="$1"
  local key="$2"
  [[ -f "$root/state.env" ]] || return 0
  sed -n "s/^${key}=//p" "$root/state.env" | head -n 1
}

read_partition() {
  local root="$1"
  local partition default_partition
  default_partition="$(state_value_from_root "$root" partition)"
  if [[ -n "$default_partition" ]]; then
    read -r -p "配置 [${default_partition}]: " partition
    partition="${partition:-$default_partition}"
  else
    read -r -p "输入配置（例如 2,46）: " partition
  fi
  if [[ ! "$partition" =~ ^[0-9]+,[0-9]+$ ]]; then
    echo "配置格式错误，应为例如 2,46。" >&2
    return 1
  fi
  printf '%s\n' "$partition"
}

follow_with_q() {
  local description="$1"
  shift
  local follow_pid key
  echo "实时查看 $description；按 q 返回菜单（不会停止实验）。"
  trap - INT TERM
  "$@" &
  follow_pid=$!
  while kill -0 "$follow_pid" >/dev/null 2>&1; do
    key=""
    if IFS= read -r -s -n 1 -t 0.2 key </dev/tty; then
      if [[ "$key" == "q" || "$key" == "Q" ]]; then
        kill -TERM "$follow_pid" >/dev/null 2>&1 || true
        break
      fi
    fi
  done
  wait "$follow_pid" >/dev/null 2>&1 || true
  trap cleanup_on_interrupt INT TERM
  echo
}

show_full_log() {
  local description="$1"
  shift
  echo "完整查看 $description；在 less 中按 q 返回菜单。"
  if command -v less >/dev/null 2>&1; then
    set +e
    "$@" | less -R
    set -e
  else
    "$@"
  fi
}

view_container_log() {
  local device="$1"
  local mode="$2"
  local root partition run_tag container log_name log_path archived_log
  root="$(pick_result_root)" || { echo "没有找到结果目录。" >&2; return 1; }
  partition="$(read_partition "$root")" || return 1
  run_tag="${root##*/}"
  # 更新日志文件名映射：NV 对应 rank0，AMD 对应 rank1
  if [[ "$device" == "nv" ]]; then
    container="$NV_CONTAINER"
    log_name="nv-rank0.log"
  else
    container="$AMD_CONTAINER"
    log_name="amd-rank1.log"
  fi
  log_path="/tmp/vllm_pp_partition_sweep_${run_tag}/${partition}/${log_name}"
  archived_log="$root/$partition/$log_name"
  if [[ "$mode" == "live" ]]; then
    if ! docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null | grep -qx true; then
      echo "容器未运行，无法实时追踪；可选完整日志查看已归档的 $archived_log。" >&2
      return 1
    fi
    follow_with_q "$container:$log_path" docker exec "$container" tail -n 100 -F "$log_path"
  elif docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null | grep -qx true; then
    show_full_log "$container:$log_path" docker exec "$container" cat "$log_path"
  elif [[ -f "$archived_log" ]]; then
    show_full_log "$archived_log" cat "$archived_log"
  else
    echo "容器日志不可用，且尚未归档: $archived_log" >&2
    return 1
  fi
}

view_benchmark_log() {
  local mode="$1"
  local root partition log_file
  root="$(pick_result_root)" || { echo "没有找到结果目录。" >&2; return 1; }
  partition="$(read_partition "$root")" || return 1
  log_file="$root/$partition/benchmark.log"
  [[ -f "$log_file" ]] || { echo "日志尚未生成: $log_file" >&2; return 1; }
  if [[ "$mode" == "live" ]]; then
    follow_with_q "$log_file" tail -n 100 -F "$log_file"
  else
    show_full_log "$log_file" cat "$log_file"
  fi
}

view_script_log() {
  local mode="$1"
  local root
  root="$(pick_result_root)" || { echo "没有找到结果目录。" >&2; return 1; }
  [[ -f "$root/sweep.log" ]] || { echo "脚本日志尚未生成: $root/sweep.log" >&2; return 1; }
  if [[ "$mode" == "live" ]]; then
    follow_with_q "$root/sweep.log" tail -n 100 -F "$root/sweep.log"
  else
    show_full_log "$root/sweep.log" cat "$root/sweep.log"
  fi
}

view_summary() {
  local root
  root="$(pick_result_root)" || { echo "没有找到结果目录。" >&2; return 1; }
  column -t -s $'\t' "$root/summary.tsv" 2>/dev/null || cat "$root/summary.tsv"
}

batch_is_running() {
  [[ -n "$BATCH_PID" ]] && kill -0 "$BATCH_PID" >/dev/null 2>&1
}

show_current_status() {
  local root
  root="$(pick_result_root)" || { echo "没有找到结果目录。" >&2; return 1; }
  echo "结果目录: $root"
  if [[ -f "$root/state.env" ]]; then
    cat "$root/state.env"
  else
    echo "尚未写入运行状态。"
  fi
  if batch_is_running; then
    echo "batch_pid=$BATCH_PID (running)"
  else
    echo "batch_pid=${BATCH_PID:-N/A} (not running)"
  fi
}

stop_active_batch() {
  if ! batch_is_running; then
    echo "当前没有后台批测进程。"
    return 0
  fi
  read -r -p "确认停止当前批测和两个 vLLM rank？[y/N]: " answer
  [[ "$answer" == "y" || "$answer" == "Y" ]] || return 0
  kill -TERM "$BATCH_PID" >/dev/null 2>&1 || true
  wait "$BATCH_PID" >/dev/null 2>&1 || true
  BATCH_PID=""
  stop_servers
  set_run_state "" "stopped_by_user"
  echo "已停止批测和两个 vLLM rank。"
}

running_menu() {
  while batch_is_running; do
    echo
    echo "========== 实验运行中 =========="
    echo "当前: partition=$(state_value partition || true) phase=$(state_value phase || true)"
    echo "1) NV 启动实时日志        2) NV 启动完整日志"
    echo "3) AMD 启动实时日志       4) AMD 启动完整日志"
    echo "5) benchmark 实时日志     6) benchmark 完整日志"
    echo "7) 脚本实时日志           8) 脚本完整日志"
    echo "9) 当前状态/汇总          s) 停止实验"
    read -r -p "选择（实时日志按 q 返回）: " choice
    case "$choice" in
      1) view_container_log nv live || true ;;
      2) view_container_log nv full || true ;;
      3) view_container_log amd live || true ;;
      4) view_container_log amd full || true ;;
      5) view_benchmark_log live || true ;;
      6) view_benchmark_log full || true ;;
      7) view_script_log live || true ;;
      8) view_script_log full || true ;;
      9) show_current_status; view_summary || true ;;
      s|S) stop_active_batch ;;
      *) echo "无效选项。" >&2 ;;
    esac
  done

  if [[ -n "$BATCH_PID" ]]; then
    set +e
    wait "$BATCH_PID"
    local batch_rc=$?
    set -e
    BATCH_PID=""
    echo "后台批测已结束，退出码: $batch_rc"
  fi
}

start_interactive_batch() {
  if batch_is_running; then
    echo "已有批测在运行（PID $BATCH_PID）。"
    return 1
  fi
  BACKGROUND_BATCH=1 run_batch &
  BATCH_PID=$!
  echo "批测已在后台启动（PID $BATCH_PID）。日志菜单可随时查看进度。"
  running_menu
}

interactive_menu() {
  while true; do
    echo
    echo "========== vLLM 不对称切层实验 =========="
    echo "1) 启动全部配置（总层数 $TOTAL_LAYERS，步长 $PARTITION_STEP）"
    echo "2) 启动指定配置"
    echo "3) 查看 vLLM 启动日志（NV/AMD）"
    echo "4) 查看 benchmark 日志"
    echo "5) 查看脚本总日志"
    echo "6) 查看汇总结果"
    echo "7) 退出"
    read -r -p "请选择 [1-7]: " choice
    case "$choice" in
      1)
        PARTITIONS=""
        start_interactive_batch
        ;;
      2)
        read -r -p "输入配置列表，例如 '2,46 4,44': " PARTITIONS
        start_interactive_batch
        ;;
      3) view_container_log nv live || true ;;
      4) view_benchmark_log live || true ;;
      5) view_script_log live || true ;;
      6) view_summary || true ;;
      7) return
        ;;
      *) echo "无效选项。" >&2 ;;
    esac
  done
}

if [[ "${INTERACTIVE:-0}" == "1" || ($# -eq 0 && -z "$PARTITIONS" && -t 0) ]]; then
  interactive_menu
else
  run_batch
fi
