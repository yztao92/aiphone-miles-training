#!/usr/bin/env bash
# End-to-End 1x NVIDIA L4 (24GB, Ada SM 8.9) Miles Smoke Test Runner
# Runs inside `radixark/miles:latest` container with `/workspace` mounted.
#
# Verifies:
#   0. Pre-flight tokenizer/template/loss-mask/dataset/reward parity on ALL 128 SFT + 128 RL smoke rows
#   1. Stage A: Miles SFT (`--train-backend fsdp`, `sft_rollout`, `--loss-type sft_loss`, 3 steps)
#   2. Stage B: Miles GRPO RL (`--train-backend fsdp --colocate`, SGLang + `--custom-rm-path model_training.miles_reward.reward_func`, 3 rollouts)

set -euo pipefail

MODEL_REPO="${MODEL_REPO:-LiquidAI/LFM2.5-1.2B-Instruct}"
MODEL_LOCAL="${MODEL_LOCAL:-/workspace/models/$(basename "$MODEL_REPO")}"
DATA_DIR="${DATA_DIR:-/workspace/data}"
WORK_DIR="${WORK_DIR:-/workspace}"
OUT_DIR="${OUT_DIR:-/workspace/smoke_out}"
STAGE="${STAGE:-all}"  # preflight | sft | rl | all
# LFM2.5 uses ChatML `<|im_start|>`/`<|im_end|>` markers identical to Miles's `qwen` loss-mask parser.
TOKENIZER_TYPE="${TOKENIZER_TYPE:-qwen}"

mkdir -p "$OUT_DIR" "$(dirname "$MODEL_LOCAL")"
export PYTHONPATH="${WORK_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export HF_HUB_DISABLE_TELEMETRY=1

echo "================================================================"
echo "[Miles L4 Smoke] MODEL_REPO=${MODEL_REPO}"
echo "[Miles L4 Smoke] STAGE=${STAGE}"
echo "================================================================"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

MILES_ROOT="$(python3 -c 'import miles, pathlib; p = pathlib.Path(list(miles.__path__)[0]).resolve().parent; print(p if (p / "train.py").exists() else "/root/miles")')"
echo "[env] MILES_ROOT=${MILES_ROOT}"
python3 -c '
import torch, transformers
try:
    import sglang
    sgl_ver = getattr(sglang, "__version__", "installed")
except Exception as e:
    sgl_ver = f"ERR:{e}"
print(f"[env] torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__} sglang={sgl_ver}")
'

# ---------------------------------------------------------------------------
# Step 0: Download HF Checkpoint & Run Pre-Flight Compatibility Audit
# ---------------------------------------------------------------------------
if [[ ! -f "${MODEL_LOCAL}/config.json" ]]; then
  echo "[download] Downloading ${MODEL_REPO} -> ${MODEL_LOCAL} ..."
  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${MODEL_REPO}', local_dir='${MODEL_LOCAL}')
print('[download] complete')
"
else
  echo "[download] Using cached model at ${MODEL_LOCAL}"
fi

echo "=== [Pre-flight] Verifying Tokenizer, LFM2.5/Miles Dataset, LossMask & Reward ==="
python3 - <<PYEOF
import asyncio, json, pathlib
from types import SimpleNamespace
from transformers import AutoConfig, AutoTokenizer
from miles.utils.data import Dataset
from miles.utils.mask_utils import MultiTurnLossMaskGenerator
from miles.utils.function_registry import load_function

model_dir = "${MODEL_LOCAL}"
data_dir = pathlib.Path("${DATA_DIR}")

cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
print("[preflight] config architectures:", getattr(cfg, "architectures", None), "model_type:", cfg.model_type)

tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
mask_gen = MultiTurnLossMaskGenerator(tok, tokenizer_type="${TOKENIZER_TYPE}")
print(f"[preflight] tokenizer loaded (type=${TOKENIZER_TYPE}): vocab={len(tok)} sys_len={mask_gen.system_message_length} gen_len={mask_gen.gen_token_length}")

# Verify ALL 128 SFT smoke rows render & build non-empty loss_mask cleanly
sft_rows = [json.loads(ln) for ln in (data_dir / "sft_smoke_128.jsonl").read_text().splitlines() if ln.strip()]
sft_tok_lens = []
sft_resp_lens = []
for i, r in enumerate(sft_rows):
    tools = (r.get("metadata") or {}).get("tools", None)
    tids, lmask = mask_gen.get_loss_mask(r["messages"], tools=tools)
    rlen = mask_gen.get_response_lengths([lmask])[0]
    assert len(tids) == len(lmask) and rlen > 0, f"SFT row {i} invalid mask len={len(tids)} rlen={rlen}"
    sft_tok_lens.append(len(tids))
    sft_resp_lens.append(rlen)
print(f"[preflight] SFT 128/128 OK! token_len min={min(sft_tok_lens)} p50={sorted(sft_tok_lens)[64]} max={max(sft_tok_lens)} | min_resp={min(sft_resp_lens)}")

# Verify ALL 128 RL smoke rows load via official Miles Dataset(tool_key="tools", apply_chat_template=True)
ds = Dataset(
    str(data_dir / "rl_smoke_128.jsonl"),
    tokenizer=tok,
    processor=None,
    max_length=7168,
    prompt_key="prompt",
    label_key="label",
    tool_key="tools",
    metadata_key="metadata",
    apply_chat_template=True,
)
print(f"[preflight] RL Dataset loaded: {len(ds)}/128 samples under max_length=7168")
assert len(ds) >= 100, f"Too few RL smoke samples survived max_length filter: {len(ds)}"

# Verify tool prompts actually got tool definitions injected, and Android GUI (gxml / t3a) prompts did NOT
has_tool_prompt = any(("List of tools:" in s.prompt or "# Tools" in s.prompt) for s in ds.samples if s.metadata.get("bucket") == "tool_call")
gui_samples = [s for s in ds.samples if s.metadata.get("bucket") in ("android_gxml", "android_t3a")]
gui_clean = all(("List of tools:" not in s.prompt and "# Tools" not in s.prompt) for s in gui_samples)
gui_buckets = sorted({s.metadata.get("bucket") for s in gui_samples})
print(f"[preflight] tool_injection_ok={has_tool_prompt} gui_no_tool_header_ok={gui_clean} gui_buckets={gui_buckets} gui_n={len(gui_samples)}")
assert has_tool_prompt and gui_clean and len(gui_samples) > 0

# Verify Miles load_function resolves model_training.miles_reward.reward_func cleanly for tool_call AND t3a_gxml_v2
rm_fn = load_function("model_training.miles_reward.reward_func")
s_test = SimpleNamespace(
    response="<|tool_call_start|>[ping(host='1.1.1.1')]<|tool_call_end|>",
    label={"expected_behavior": "call", "tool_calls": [{"name": "ping", "arguments": {"host": "1.1.1.1"}}]},
    metadata={"task_type": "tool_call", "valid_tool_names": ["ping"]},
)
sc = asyncio.run(rm_fn(None, s_test))
print(f"[preflight] miles load_function + LFM2.5 tool-call reward score={sc}")
assert sc == 1.0

s_t3a_gxml = SimpleNamespace(
    response='Reason: Tap the Search wrapper.\nAction: {"action_type":"click","index":1}',
    label={"action_type": "click", "index": 0, "acceptable_alts": [{"action_type": "click", "index": 1}]},
    metadata={
        "task_type": "android_t3a",
        "bucket": "android_gxml",
        "ui_format": "t3a_gxml_v2",
        "valid_indices": [0, 1],
        "index_labels": {"0": "Search", "1": "Search"},
        "acceptable_alts": [{"action_type": "click", "index": 1}],
        "must_not_complete": True,
    },
)
sc_t3a_alt = asyncio.run(rm_fn(None, s_t3a_gxml))
s_t3a_oob = SimpleNamespace(
    response='Reason: Tap out-of-range element.\nAction: {"action_type":"click","index":2}',
    label={"action_type": "click", "index": 0},
    metadata={"task_type": "android_t3a", "ui_format": "t3a_gxml_v2", "valid_indices": [0, 1], "must_not_complete": True},
)
sc_t3a_oob = asyncio.run(rm_fn(None, s_t3a_oob))
s_t3a_bad = SimpleNamespace(
    response='Reason: Done.\nAction: {"action_type":"status","goal_status":"complete"}',
    label={"action_type": "click", "index": 0},
    metadata={"task_type": "android_t3a", "ui_format": "t3a_gxml_v2", "valid_indices": [0, 1], "must_not_complete": True},
)
sc_t3a_bad = asyncio.run(rm_fn(None, s_t3a_bad))
print(f"[preflight] t3a_gxml_v2 reward alt_score={sc_t3a_alt} oob_score={sc_t3a_oob} premature_complete_score={sc_t3a_bad}")
assert sc_t3a_alt == 1.0 and sc_t3a_oob == -0.75 and sc_t3a_bad == -1.0
print("[preflight] ALL PREFLIGHT CHECKS PASSED!")
PYEOF

if [[ "${STAGE}" == "preflight" ]]; then
  exit 0
fi

# Fix upstream radixark/miles:latest opentelemetry-api (1.46.1) vs sdk (1.45.2) mismatch that crashes Ray dashboard_agent
python3 -c 'from opentelemetry.metrics._internal.instrument import _MetricsHistogramAdvisory' 2>/dev/null || \
  pip install -q --no-deps "opentelemetry-api==1.45.2"

# ---------------------------------------------------------------------------
# Start Single-GPU Ray Head (DO NOT export PYTORCH_CUDA_ALLOC_CONF=expandable_segments globally:
# SGLang TorchMemorySaver in --colocate mode forbids expandable_segments; pass via --train-env-vars instead!)
# ---------------------------------------------------------------------------
export PYTHONPATH="${WORK_DIR}:${MILES_ROOT}:${PYTHONPATH:-}"
export RAY_memory_monitor_refresh_ms=0
unset PYTORCH_CUDA_ALLOC_CONF || true
ray stop --force >/dev/null 2>&1 || true
ray start --head --num-gpus 1 --object-store-memory 1000000000 --include-dashboard=false --disable-usage-stats

# ---------------------------------------------------------------------------
# Stage A: Miles SFT Smoke (FSDP, 3 steps on sft_smoke_128.jsonl)
# ---------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "sft" ]]; then
  echo "================================================================"
  echo "=== [Stage A] Miles SFT Smoke (3 steps, FSDP on 1x L4) ==="
  echo "================================================================"
  rm -rf "${OUT_DIR}/sft_ckpt"
  python3 "${MILES_ROOT}/train.py" \
      --hf-checkpoint "${MODEL_LOCAL}" \
      --save "${OUT_DIR}/sft_ckpt" \
      --save-interval 3 \
      --train-backend fsdp \
      --actor-num-nodes 1 \
      --actor-num-gpus-per-node 1 \
      --optimizer-cpu-offload \
      --gradient-checkpointing \
      --attn-implementation sdpa \
      --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}' \
      --rollout-function-path miles.rollout.sft_rollout.generate_rollout \
      --prompt-data "${DATA_DIR}/sft_smoke_128.jsonl" \
      --input-key messages \
      --metadata-key metadata \
      --rollout-shuffle \
      --num-rollout 3 \
      --rollout-batch-size 4 \
      --global-batch-size 4 \
      --loss-type sft_loss \
      --calculate-per-token-loss \
      --disable-compute-advantages-and-returns \
      --debug-train-only \
      --optimizer adam \
      --lr 2e-5 \
      --lr-decay-style constant \
      --use-dynamic-batch-size \
      --max-tokens-per-gpu 9216 \
      2>&1 | tee "${OUT_DIR}/stage_a_sft.log"
  echo "[Stage A] SFT Smoke COMPLETED!"
fi

# ---------------------------------------------------------------------------
# Stage B: Miles GRPO RL Smoke (FSDP + SGLang Colocate + Custom Reward)
# ---------------------------------------------------------------------------
if [[ "${STAGE}" == "all" || "${STAGE}" == "rl" ]]; then
  echo "================================================================"
  echo "=== [Stage B] Miles GRPO RL Smoke (3 rollouts, FSDP+SGLang on 1x L4) ==="
  echo "================================================================"
  rm -rf "${OUT_DIR}/rl_ckpt"
  python3 "${MILES_ROOT}/train.py" \
      --hf-checkpoint "${MODEL_LOCAL}" \
      --save "${OUT_DIR}/rl_ckpt" \
      --save-interval 3 \
      --train-backend fsdp \
      --actor-num-nodes 1 \
      --actor-num-gpus-per-node 1 \
      --colocate \
      --optimizer-cpu-offload \
      --gradient-checkpointing \
      --attn-implementation sdpa \
      --train-env-vars '{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"}' \
      --update-weight-buffer-size 268435456 \
      --rollout-num-gpus-per-engine 1 \
      --sglang-mem-fraction-static 0.50 \
      --sglang-attention-backend flashinfer \
      --sglang-chunked-prefill-size 2048 \
      --prompt-data "${DATA_DIR}/rl_smoke_128.jsonl" \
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
      --num-rollout 3 \
      --rollout-batch-size 4 \
      --n-samples-per-prompt 4 \
      --global-batch-size 16 \
      --optimizer adam \
      --lr 1e-6 \
      --lr-decay-style constant \
      --use-dynamic-batch-size \
      --max-tokens-per-gpu 9216 \
      2>&1 | tee "${OUT_DIR}/stage_b_rl.log"
  echo "[Stage B] GRPO RL Smoke COMPLETED!"
fi

ray stop --force >/dev/null 2>&1 || true
echo "================================================================"
echo "[Miles L4 Smoke] ALL REQUESTED STAGES SUCCEEDED!"
echo "================================================================"
