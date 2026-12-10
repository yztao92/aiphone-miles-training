# AIPhone — Miles 多任务训练仓库 (`aiphone-miles-training`)

本仓库（`yztao92/aiphone-miles-training`）是面向多卡 GPU 集群（H200 / A100 / L4）的**自包含 Miles 训练独立仓库**，仅包含 SFT + GRPO RL 训练、规则奖励函数（Reward Verifier）、Grouped XML (`gxml_v2`) 压缩裁剪器与 Raw UI IR 管线、数据集构建/审计脚本、128 条冒烟子集与单测，不包含 Android 端或历史主仓库大文件。

---

## 1. 数据集概览 (`miles_global_v3`，推荐；历史归档 `miles_global_v2` / `miles_global_v1`)

最新全量训练/验证数据通过 GitHub Release [`miles-global-v3-data`](https://github.com/yztao92/aiphone-miles-training/releases/tag/miles-global-v3-data) 分发（总计 **117,956 Train + 6,244 Val**，含 SFT / GRPO RL / When2Call DPO，0 泄露、0 跨分片 Prompt 重叠；历史 T3A 版 `miles_global_v2` 与 `miles_global_v1` 分别保留于 [`miles-global-v2-data`](https://github.com/yztao92/aiphone-miles-training/releases/tag/miles-global-v2-data) 与 [`miles-global-v1-data`](https://github.com/yztao92/aiphone-miles-training/releases/tag/miles-global-v1-data)）：

### 相比 `v2` 的核心升级（端侧同构 + 70.6× UI 压缩）
- **训练-推理 100% 同构 (`gxml_v2` + `v1compat`)**：将 Bucket 3（AndroidControl 20 shards）从 AndroidWorld 扁平 T3A 格式全面切换为与 Android 端侧 Kotlin (`GroupedXmlTreePruner.kt` / `PrunerV3.kt`) 比特级一致的 **Grouped XML vNext (`gxml_v2`)**（`pruner_hash=193a9bd17f57`、`prompt_hash=520da9963fdf`，`runtime_slim=True` 最多 30 节点 + 320-tok 纯整数确定性预算控制器，0 节点丢失）。
- **极致 Token 压缩（Qwen3.5-4B 真实 BPE 实测）**：
  - 纯 UI 部分：均值 **10,474.8 tok → 148.3 tok（-98.58%，70.6× 压缩）**；
  - 完整 RL Prompt：均值 **12,186.6 tok → 583.6 tok（-95.21%，20.9× 压缩，max 847 tok）**；
  - 磁盘体积：`sft_train.jsonl` 263 MB（-70.3%）、`rl_train.jsonl` 570 MB（-66.3%），显著提升集群吞吐与 Batch Size。
- **协议与不可达任务闭环**：双端统一 `[id:excluded]` 语法与 `{"action":"terminate","status":"done"|"fail"}` 不可达协议，`gxml_infeasible` 严格控比 `<= 2%`（237 个唯一不可达目标），配合几何替代节点 `acceptable_alt_ids` 与 `miles_reward.py` 对称惩罚。
- **Raw UI IR 解耦 (`raw_ui_ir.py`)**：支持持久化轻量原始界面树（20 shards 仅 127 MB），未来调整压缩规则可全离线秒级重渲染。

| 文件 | 样本数 | 用途 | 桶配比 / 核心指标 |
| --- | ---: | --- | --- |
| `sft_train.jsonl` | 39,082 | Stage A 全量 SFT 训练 | `tool_call` 29.88% / `multi_turn` 25.04% / `android_gxml` 45.07%（并行调用 **30.82%**） |
| `sft_val.jsonl` | 2,083 | Stage A SFT 验证 | 95/5 分组切分（Prompt 重叠 = 0） |
| `rl_train.jsonl` | 70,423 | Stage B 全量 GRPO RL 训练 | `tool_call` 29.93% / `multi_turn` 25.04% / `android_gxml` 45.03%（并行调用 **23.91%**，UI 均 **148.3 BPE tok**） |
| `rl_val.jsonl` | 3,720 | Stage B GRPO RL 验证 | 95/5 分组切分（Prompt 重叠 = 0） |
| `dpo_train.jsonl` | 8,451 | `When2Call` 边界校准 DPO 训练 | 保留真实 `(chosen, rejected)` 偏好对（`chosen==rejected` = 0） |
| `dpo_val.jsonl` | 441 | `When2Call` DPO 验证 | 95/5 分组切分（与 SFT/RL 零重叠） |
| `sft_smoke_128.jsonl` | 128 | SFT 冒烟集（已随仓库内置） | 分层抽样 |
| `rl_smoke_128.jsonl` | 128 | RL 冒烟集（已随仓库内置） | 分层抽样 |
| `stats_and_audit.json` / `manifest.json` | — | 分布统计、泄露拦截与 SHA-256 清单（已随仓库内置） | BFCL v4 + tau2-bench 0 泄露，`gxml_infeasible` 1.73%/1.74%（237 独立目标），51,949 条 `android_gxml` 0 违规 |

数据来源均为公开开源数据集（`ToolACE`、`When2Call`、`APIGen-MT-5k`、`Agent-Ark/Toucan-1.5M` 真实 MCP 并行/多轮/报错恢复精选、`AndroidControl` 20 shards 压缩版 `gxml_v2` 格式），详见 `model_training/data/miles_global_v3/stats_and_audit.json` 与 `manifest.json`。

---

## 2. 目录结构

```text
.
├── README.md
├── .gitignore
└── model_training/
    ├── __init__.py
    ├── miles_reward.py                     # Miles --custom-rm-path 多任务规则奖励器（含 android_gxml / tool_call / t3a）
    ├── pruner_grouped_xml.py               # Grouped-XML vNext (gxml_v2) 压缩裁剪器（与 Android Kotlin 逐字节对齐）
    ├── commander_protocol.py               # Commander v1compat 动作协议解析（含 terminate done|fail）
    ├── protocol_v2.py                      # 历史折叠渲染器 (HistoryRenderer 对齐) 与 v2 协议辅助
    ├── raw_ui_ir.py                        # 紧凑 RawUiSnapshot 原始树中间层与离线重渲染引擎
    ├── raw_rerender.py                     # 原始树重渲染对齐辅助模块
    ├── audit_commander_dataset.py          # miles_global_v3 全量格式/哈希/泄露审计器
    ├── t3a_formatter.py                    # AndroidWorld 官方 T3A 1:1 解码器（v2 历史兼容）
    ├── build_miles_global_dataset.py       # miles_global_v3 全量数据构建与审计脚本（默认 --version v3）
    ├── build_commander_dataset.py          # AndroidControl TFRecord / Protobuf 解析依赖
    ├── eval_commander_xml.py               # Commander XML 协议辅助模块
    ├── scripts/
    │   └── run_miles_l4_smoke.sh           # 单卡 L4 端到端 Preflight + SFT + GRPO 冒烟脚本
    ├── tests/
    │   ├── test_miles_global_dataset.py    # 奖励函数 / gxml_v2 / 数据清洗与组装单测
    │   └── test_raw_ui_ir.py               # Raw UI IR / 环状树安全 / OCR 融合对齐单测
    └── data/
        ├── miles_global_v3/                # 最新压缩同构版（推荐）
        │   ├── manifest.json
        │   ├── stats_and_audit.json
        │   ├── sft_smoke_128.jsonl
        │   └── rl_smoke_128.jsonl          # 解压 Release 后将补充 *_train.jsonl / *_val.jsonl
        ├── miles_global_v2/                # 历史 T3A 版归档
        └── miles_global_v1/                # 历史基线归档
```

---

## 3. 快速上手（集群部署步骤）

### Step 1：拉取代码

直接克隆本公开独立仓库（默认分支 `main`，无需鉴权，体积极小、不包含无关历史大文件）：

```bash
git clone https://github.com/yztao92/aiphone-miles-training.git
cd aiphone-miles-training
```

### Step 2：下载并校验全量 `miles_global_v3` 数据集

直接从公开 Release [`miles-global-v3-data`](https://github.com/yztao92/aiphone-miles-training/releases/tag/miles-global-v3-data) 通过 `curl` 下载（无需登录）并解压到 `model_training/data/miles_global_v3/`：

```bash
curl -fLO https://github.com/yztao92/aiphone-miles-training/releases/download/miles-global-v3-data/miles_global_v3_dataset.tar.gz
curl -fLO https://github.com/yztao92/aiphone-miles-training/releases/download/miles-global-v3-data/miles_global_v3_dataset.tar.gz.sha256

# 校验 SHA256（Linux 使用 sha256sum，macOS 使用 shasum -a 256）
sha256sum -c miles_global_v3_dataset.tar.gz.sha256

# 解压到数据目录（归档内为扁平文件）
tar -xzf miles_global_v3_dataset.tar.gz -C model_training/data/miles_global_v3/

# 确认 10 个数据文件齐全（sft/rl/dpo/smoke/stats/manifest）并可选跑审计自检
ls -lh model_training/data/miles_global_v3/
python3 model_training/audit_commander_dataset.py --miles-dir model_training/data/miles_global_v3 --expected-schema gxml_v2
```

> 可选：如环境已安装 GitHub CLI（`gh`），也可使用 `gh release download` 下载：
> ```bash
> gh release download miles-global-v3-data \
>   --repo yztao92/aiphone-miles-training \
>   -p "miles_global_v3_dataset.tar.gz" \
>   -p "miles_global_v3_dataset.tar.gz.sha256"
> ```

### Step 3：运行本地单测与 Reward 导入自检

```bash
python3 -m unittest discover -s model_training/tests -v
python3 -c "from model_training.miles_reward import reward_func; print(reward_func)"
```

> 说明：2 条依赖主仓库 `bench/global_eval/vendor/` 的 AndroidWorld 源码字节对齐测试在本独立仓库中会自动 `skip`，其余单测应全部 `OK`。

### Step 4：启动 `radixark/miles:latest` 容器

务必带上 `--cap-add=SYS_PTRACE`（以及共享内存 `--shm-size` 与 `--ipc=host`）：

```bash
docker run -it --rm --gpus all \
  --ipc=host --shm-size=64g \
  --cap-add=SYS_PTRACE \
  -v "$(pwd)":/workspace \
  -w /workspace \
  radixark/miles:latest bash
```

> 如集群使用 Enroot / Singularity / Apptainer，请保持对 `SYS_PTRACE` 权限及 `/workspace` 挂载的等价配置。

### Step 5：运行单卡端到端冒烟测试

容器内直接运行冒烟脚本（会依次执行 **Pre-flight 模板/LossMask/Reward 校验 → Stage A SFT 3 steps → Stage B GRPO RL 3 rollouts**）：

```bash
# 显式指定 DATA_DIR 为仓库内的 miles_global_v3 路径
DATA_DIR=/workspace/model_training/data/miles_global_v3 \
MODEL_REPO=LiquidAI/LFM2.5-1.2B-Instruct \
STAGE=all \
bash model_training/scripts/run_miles_l4_smoke.sh
```

常用环境变量：
- `STAGE=preflight | sft | rl | all`（可先跑 `STAGE=preflight` 秒级校验新基座模型与数据兼容性）
- `MODEL_REPO`：HF 仓库名（默认 `LiquidAI/LFM2.5-1.2B-Instruct`，也可换成 `Qwen/Qwen3-4B` 等）
- `MODEL_LOCAL`：本地已下载好的 HF 权重目录（离线集群直接指向本地权重目录即可跳过联网下载）
- `TOKENIZER_TYPE`：Miles LossMask 分词器类型（默认 `qwen`，与 ChatML `<|im_start|>` 模板一致）
- `OUT_DIR`：冒烟日志与临时 checkpoint 输出目录（默认 `/workspace/smoke_out`）

---

## 4. 多卡全量训练关键要点（SFT → GRPO）

以下 **5 项已实测踩坑修复** 在多卡全量训练中务必保持一致：

1. **修复 `opentelemetry-api` 版本冲突（防 Ray `dashboard_agent` 崩溃）**
   上游 `radixark/miles:latest` 镜像中 `opentelemetry-api` (1.46.1) 与 `opentelemetry-sdk` (1.45.2) 不匹配，启动前执行：
   ```bash
   python3 -c 'from opentelemetry.metrics._internal.instrument import _MetricsHistogramAdvisory' 2>/dev/null || \
     pip install -q --no-deps "opentelemetry-api==1.45.2"
   ```
2. **容器必须启用 `--cap-add=SYS_PTRACE`**
   `--colocate` 模式下 SGLang `TorchMemorySaver` 与 FSDP 权重同步/内存回收依赖 `SYS_PTRACE` 能力，缺少该 capability 会导致权重更新或显存卸载异常。
3. **显存碎片参数必须仅通过 `--train-env-vars` 传给训练侧**
   **严禁**在 `ray start` 之前全局 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`！SGLang `TorchMemorySaver` 在 `--colocate` 模式下禁止 `expandable_segments`。正确做法是：
   - 启动 Ray 前 `unset PYTORCH_CUDA_ALLOC_CONF`；
   - 仅在 `train.py` 参数中传入：
     ```bash
     --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}'
     ```
4. **统一多任务自定义奖励路径**
   确保 `PYTHONPATH="/workspace:${MILES_ROOT}:${PYTHONPATH:-}"`，并在 GRPO 启动参数中指定：
   ```bash
   --custom-rm-path model_training.miles_reward.reward_func
   ```
   `reward_func` 根据每条样本的 `metadata.task_type` 自动分发：
   - `tool_call`（支持 Qwen3 `<tool_call>` 与 LFM2.5 `<|tool_call_start|>` 语法，覆盖并行调用/拒答/澄清）；
   - `android_gxml` / `commander_xml`（`v3` 默认：`gxml_v2` 格式、`acceptable_alt_ids` 几何等价点、幻觉节点 `-0.75`、过早 `terminate(done)` `-1.0`、不可达 `terminate(fail)` 校验）；
   - `android_t3a` / `android_t3a_summary`（兼容 `v2`/`v1` 历史数据）。
   所有分支输出平滑且有界于 `[-1.0, 1.0]`。
5. **按 GPU 架构选择 Attention Backend**
   - **Hopper（H200 / H100，SM 9.0）**：SGLang 推荐 `--sglang-attention-backend fa3`（FlashAttention-3）；FSDP 训练侧推荐 `--attn-implementation flash_attention_2`（若模型架构不支持 FA2 可回退 `sdpa`）。
   - **Ampere（A100，SM 8.0）与 Ada（L4 / RTX 4090，SM 8.9）**：不支持 FA3，SGLang 须使用 `--sglang-attention-backend flashinfer`（或 `fa2`），FSDP 训练侧使用 `--attn-implementation sdpa` 或 `flash_attention_2`。

---

## 5. 多卡全量训练参考启动模板（以 8x GPU 为例）

> 请根据集群卡数（`NGPUS`）、基座模型（`MODEL_LOCAL`）、架构（H200 vs A100）和全局 batch size 调整超参。

### 通用初始化（容器内）

```bash
export WORK_DIR=/workspace
export DATA_DIR=/workspace/model_training/data/miles_global_v3
export MILES_ROOT="$(python3 -c 'import miles, pathlib; p = pathlib.Path(list(miles.__path__)[0]).resolve().parent; print(p if (p / "train.py").exists() else "/root/miles")')"
export PYTHONPATH="${WORK_DIR}:${MILES_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export RAY_memory_monitor_refresh_ms=0
unset PYTORCH_CUDA_ALLOC_CONF || true

# 修复 opentelemetry 版本冲突
python3 -c 'from opentelemetry.metrics._internal.instrument import _MetricsHistogramAdvisory' 2>/dev/null || \
  pip install -q --no-deps "opentelemetry-api==1.45.2"

# 启动单机多卡 Ray Head（多机请按集群常规方式 ray start --address=...）
NGPUS=8
ray stop --force >/dev/null 2>&1 || true
ray start --head --num-gpus "${NGPUS}" --include-dashboard=false --disable-usage-stats
```

### Stage A：全量 SFT (`sft_train.jsonl`, 39,082 条)

```bash
MODEL_LOCAL="/workspace/models/<your-base-model>"
SFT_OUT="/workspace/checkpoints/miles_global_v3_sft"

python3 "${MILES_ROOT}/train.py" \
    --hf-checkpoint "${MODEL_LOCAL}" \
    --save "${SFT_OUT}" \
    --save-interval 50 \
    --train-backend fsdp \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node "${NGPUS}" \
    --gradient-checkpointing \
    --attn-implementation flash_attention_2 \
    --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}' \
    --rollout-function-path miles.rollout.sft_rollout.generate_rollout \
    --prompt-data "${DATA_DIR}/sft_train.jsonl" \
    --input-key messages \
    --metadata-key metadata \
    --rollout-shuffle \
    --num-rollout 611 \
    --rollout-batch-size 64 \
    --global-batch-size 64 \
    --loss-type sft_loss \
    --calculate-per-token-loss \
    --disable-compute-advantages-and-returns \
    --debug-train-only \
    --optimizer adam \
    --lr 2e-5 \
    --lr-decay-style cosine \
    --use-dynamic-batch-size \
    --max-tokens-per-gpu 16384
```

> 注：39,082 / 64 ≈ 611 steps/epoch；按需调整 `--num-rollout` 与 `--max-tokens-per-gpu`。若卡显存紧张可加 `--optimizer-cpu-offload`。

### Stage B：全量 GRPO RL (`rl_train.jsonl`, 70,423 条)

将 `--hf-checkpoint` 指向 Stage A 产出的 HF checkpoint 目录（或导出后的 HF 权重）：

```bash
SFT_CKPT="/workspace/checkpoints/miles_global_v3_sft/<final_hf_ckpt>"
RL_OUT="/workspace/checkpoints/miles_global_v3_grpo"

# Hopper (H200/H100) 用 fa3；Ampere (A100) / Ada (L4) 用 flashinfer
SGLANG_ATTN_BACKEND="fa3"

python3 "${MILES_ROOT}/train.py" \
    --hf-checkpoint "${SFT_CKPT}" \
    --save "${RL_OUT}" \
    --save-interval 50 \
    --train-backend fsdp \
    --actor-num-nodes 1 \
    --actor-num-gpus-per-node "${NGPUS}" \
    --colocate \
    --gradient-checkpointing \
    --attn-implementation flash_attention_2 \
    --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}' \
    --rollout-num-gpus-per-engine 1 \
    --sglang-mem-fraction-static 0.70 \
    --sglang-attention-backend "${SGLANG_ATTN_BACKEND}" \
    --sglang-chunked-prefill-size 4096 \
    --prompt-data "${DATA_DIR}/rl_train.jsonl" \
    --input-key prompt \
    --label-key label \
    --tool-key tools \
    --metadata-key metadata \
    --apply-chat-template \
    --rollout-max-prompt-len 7168 \
    --rollout-max-response-len 512 \
    --rollout-temperature 0.8 \
    --rollout-shuffle \
    --custom-rm-path model_training.miles_reward.reward_func \
    --advantage-estimator grpo \
    --kl-coef 0.00 \
    --entropy-coef 0.00 \
    --eps-clip 0.2 \
    --eps-clip-high 0.28 \
    --num-rollout 400 \
    --rollout-batch-size 64 \
    --n-samples-per-prompt 8 \
    --global-batch-size 512 \
    --optimizer adam \
    --lr 1e-6 \
    --lr-decay-style cosine \
    --use-dynamic-batch-size \
    --max-tokens-per-gpu 16384
```

> 提示：
> - 得益于 `miles_global_v3` 的 `gxml_v2` 压缩（GUI 样本均值仅 ~584 tok，max 847 tok），GRPO rollout 吞吐和显存利用率相比 `v2` 显著提升；`--rollout-max-prompt-len 7168` 主要覆盖长多轮工具调用样本。
> - 若基座为较大尺寸模型（如 7B/8B+），可结合模型参数量与显存调整 `--rollout-num-gpus-per-engine`（如 2 或 4）、`--sglang-mem-fraction-static` 与 `--optimizer-cpu-offload`。
> - 建议先在单卡/小 batch 上用 `rl_smoke_128.jsonl` 跑通 3 步 rollout 并核对 reward 曲线上升，再切到全量 `rl_train.jsonl`。
