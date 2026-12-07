# gloo_infer

NVIDIA + AMD 异构双卡流水线并行（PP=2）推理优化工程。基于 vLLM 0.27.1（NV 侧）/
0.27.1+rocm723（AMD 侧）：rank0 为 NVIDIA（API Server），rank1 为 AMD（headless），
两 rank 之间通过共享内存（SHM）+ 自研 native 传输层交换流水线激活值。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `patch_shm/` | Python 补丁包，通过 `PYTHONPATH=/work/patch_shm` 与 `sitecustomize.py` 注入 vLLM 进程 |
| `native/` | 传输层 C 源码（`ppshm.c/.h` → `libppshm.so`，`gpu_copy.c` → `libppdma.so`）及编译产物 |
| `docs/` | 各优化项设计说明（PP decode balance、feedback GPU gate、fused early metadata、profile 时钟对齐） |
| `tests/` | 各优化项的自检脚本 |
| `tools/` | profile trace 时钟探测 / 修复工具 |
| `cudagraph_{nv,amd}_model.sh` | CUDA Graph 模式启动脚本（日常使用入口） |
| `profile_{nv,amd}_model_cudagraph.sh` | 带 profiler 的启动脚本 |
| `run_{nv,amd}_model.sh`、`single_*_inference.sh` | 基础启动 / 单卡推理脚本 |
| `create_shm.sh`、`shm_rm.sh` | SHM 创建（NUMA 绑定）/ 清理 |
| `start_{nv,amd}_container.sh`、`stop_rm_container.sh` | 容器启停 |
| `sweep_nvrank0_pp_partition.sh`、`sweep_amdrank0_pp_partition.sh` | PP 分层比例扫描 + `vllm bench serve` 压测，输出 `summary.tsv` |
| `bench_serve_c8.py` | 并发 benchmark 客户端脚本 |

## 主要优化开关（环境变量）

| 变量 | 说明 |
| --- | --- |
| `GAN_SHM_SPSC=1` | 启用 SHM 传输层（补丁包前置条件） |
| `GAN_SHM_PP_DECODE_BALANCE=1` | 启用 PP decode 均衡（移植 vLLM PR #57433），详见 `docs/PP_DECODE_BALANCE.md` |
| `GAN_SHM_PP_DECODE_BALANCE_MODE=dynamic\|fixed` | 均衡模式，默认 `dynamic` |
| `GAN_SHM_FEEDBACK_GPU_GATE=1` | feedback GPU gate（CPU-GPU overlap），详见 `docs/FEEDBACK_GPU_GATE.md` |
| `GAN_SHM_EARLY_META=1` | fused early metadata，详见 `docs/FUSED_EARLY_META.md` |
| `GAN_SHM_D2D_STAGE=1`、`GAN_SHM_USE_FUTEX=1` | SHM 传输层选项 |
| `AMD_ROCBLAS_USE_HIPBLASLT`、`AMD_ATTENTION_BACKEND` | AMD rank1 算子后端选择（sweep 脚本支持 `auto`） |

## 快速开始

```bash
# 1. 启动两个容器（NVIDIA / AMD 各一）
./start_nv_container.sh
./start_amd_container.sh

# 2. 创建共享内存（绑定 NUMA node0）
./create_shm.sh

# 3. 分别启动两个 PP rank（先 AMD 后 NV，或按脚本提示）
./cudagraph_amd_model.sh
./cudagraph_nv_model.sh

# 4. 分层比例扫描 + 压测（宿主机执行，自动重启服务并输出 summary.tsv）
PARTITIONS='30,18 32,16' ./sweep_nvrank0_pp_partition.sh
```

profile 抓取时将启动脚本换成 `profile_{nv,amd}_model_cudagraph.sh`；
trace 时钟对齐说明见 `docs/PROFILE_CLOCK_ALIGNMENT.md`。
