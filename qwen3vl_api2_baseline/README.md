# Qwen3-VL-8B-Instruct 单卡优化基线 (`api2`)

本目录仅包含单卡 RTX 5090（`qwen3vl:vllm0.33.0`）当前最新最优基线 **`api2`** 的源码、Overlay 组装脚本、CUDA 编译脚本与压测启动脚本（不含 trace、日志、模型权重、二进制产物或任何凭据）。

## 目录结构

```text
api2_baseline/
├── ops_overlay/                  # 运行时算子注入（通过 PYTHONPATH 最前段挂载）
│   ├── sitecustomize.py          # 按环境变量自动安装下述两个钩子
│   ├── fused_mrope_kv.py         # QK RMSNorm + MRoPE + Paged KV 写入融合 Triton 内核（FlashInfer）
│   └── gemm_down_hook.py         # down_proj (K=12288, N=4096) cuBLASLt FP32 Split-K 调度钩子
├── gemm_cuda/
│   ├── lt_probe.cpp              # cuBLASLt Split-K 原生库源码
│   └── build_lt_probe.sh         # 容器内编译 liblt_probe.so 脚本
├── vllm_suffix_overlay/          # vLLM 0.33.0 GPU Suffix（V2 Runner）7 个修改/新增文件
│   ├── manifest.json             # 源文件 SHA-256 校验清单
│   ├── build_overlay.py          # 在容器内基于已安装 vLLM 0.33.0 生成完整符号链接 overlay
│   └── vllm/...                  # config/vllm.py, config/speculative.py, core.py, model_runner.py, spec_decode/
└── benchmarks/
    ├── configs/
    │   └── logging-config.json   # ViT Encoder CUDA Graph 日志配置
    ├── api2_c8_500/              # 2026-12-02 确立 api2 基线（C8, 500 请求）启动脚本
    ├── noopt_vs_api2/            # 2026-12-04 全关闭原生基线 vs api2 对照脚本（C8/C1）
    └── video_c1_probe/           # 2026-12-04 30s 4fps 视频 C1 探针与 profiling 脚本
```

## 核心优化栈（`api2`）

- **Attention 后端**：`--attention-backend FLASHINFER`
- **V2 Runner + 异步调度**：`VLLM_USE_V2_MODEL_RUNNER=1`、`--async-scheduling`
- **GPU Suffix 投机解码**：`--speculative-config '{"method":"suffix","num_speculative_tokens":3}'`（由 `vllm_suffix_overlay` 提供）
- **CUDA Graph（含 ViT Encoder）**：`--compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_mm_encoder":true}'`
- **融合算子**：`QWEN_FUSED_MROPE_KV=1`（QK Norm + MRoPE + Paged KV）、`QWEN_DOWN_SPLIT_K=1`（`down_proj` Split-K）
- **Prefix Caching 与双 API 进程**：`--enable-prefix-caching`、`--api-server-count 2`

## 容器内构建步骤

基于镜像 `qwen3vl:vllm0.33.0`（vLLM `0.33.0`、PyTorch `2.14.0+cu130`、CUDA `13.0`）：

1. **编译 `liblt_probe.so`**：
   ```bash
   bash gemm_cuda/build_lt_probe.sh /gemm_study/liblt_probe.so
   ```
2. **构建 `vllm_suffix_overlay`**：
   ```bash
   /opt/qwen3vl-venv/bin/python vllm_suffix_overlay/build_overlay.py /runs/vllm_suffix_overlay
   ```
3. **启动服务**：参考 [benchmarks/api2_c8_500/serve.sh](benchmarks/api2_c8_500/serve.sh)，将 `PYTHONPATH` 设为 `<ops_overlay>:<vllm_suffix_overlay>`，并按实际宿主机目录调整 `--mount` 路径即可。

## 基线实测参考（RTX 5090 单卡，512×512 单图，输出 1024 token）

| 场景 | 对照组 | 输出吞吐 (tok/s) | TTFT 均值 (ms) | TPOT 均值 (ms) | E2E 均值 (ms) |
|---|---|---:|---:|---:|---:|
| C8 / 500 请求 (2026-12-02) | `api2` | 963.88 | 139.14 | 8.10 | 8,427.70 |
| C8 / 500 请求 (2026-12-04) | `noopt` vs `api2` | 670.97 → **951.54** (+41.81%) | 296.27 → **159.23** | 11.54 → **8.20** | 12,102.29 → **8,549.43** |
| C1 / 100 请求 (2026-12-04) | `noopt` vs `api2` | 96.18 → **126.82** (+31.86%) | 140.53 → **113.94** | 10.27 → **7.78** | 10,646.06 → **8,073.74** |
