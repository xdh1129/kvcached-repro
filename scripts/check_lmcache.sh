#!/bin/bash
# Compatibility check: LMCache MP server + vLLM (LMCacheMPConnector) + kvcached + tiered sleep with
# TIERED_KV=recompute + FP8 KV, on one GPU. Runs scripts/check_lmcache.py against it.
# Env: LMC_EXTRA (extra "lmcache.mp.*" JSON entries), VLLM_ARGS (extra vllm serve args), TOKENS (16384)
#      GPU (7), CHECK_MODEL (meta-llama/Llama-3.1-8B-Instruct), PORT (31301), LMC_PORT (6555),
#      LMC_ARGS (extra server args, e.g. a GDS L1), CHECK_TAG (dram), KV_DTYPE (fp8), MAX_LEN (32768)
# Output: results/lmcache_check/<tag>/{check.json,server.log,lmcache.log}
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/configs/experiment.env"
source "$ROOT/.venv/bin/activate"
source "$ROOT/scripts/cuda_env.sh"
export PATH="$CUDA_HOME/bin:$PATH"  # FlashInfer JIT (e.g. the FP8-KV XQA decode kernel) needs nvcc
export PYTHONPATH="$ROOT/third_party/lmcache_site${PYTHONPATH:+:$PYTHONPATH}"

GPU=${GPU:-7} PORT=${PORT:-31301} LMC_PORT=${LMC_PORT:-6555}
MODEL=${CHECK_MODEL:-meta-llama/Llama-3.1-8B-Instruct}
TAG=${CHECK_TAG:-dram}
OUT="$ROOT/results/lmcache_check/$TAG"
mkdir -p "$OUT"
DIR=/mnt/raid0/xdh/tiered/lmcache_check_$TAG
rm -rf "$DIR" && mkdir -p "$DIR"

used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
((used < 1024)) || { echo "GPU $GPU busy ($used MiB)" >&2; exit 1; }

LMC_PID= VLLM_PID=
cleanup() {
    [[ -n "$VLLM_PID" ]] && kill -TERM -- "-$VLLM_PID" 2> /dev/null
    [[ -n "$LMC_PID" ]] && kill -TERM -- "-$LMC_PID" 2> /dev/null
    sleep 5
    rm -rf "$DIR"
}
trap cleanup EXIT

if [[ "${CONNECTOR:-lmcache}" == lmcache ]]; then
CUDA_VISIBLE_DEVICES=$GPU setsid python -m lmcache.v1.multiprocess.server --host 127.0.0.1 --port "$LMC_PORT" \
    --l1-size-gb "${LMC_L1_GB:-16}" --eviction-policy LRU ${LMC_ARGS:-} > "$OUT/lmcache.log" 2>&1 < /dev/null &
LMC_PID=$!
sleep 15
kill -0 "$LMC_PID" 2> /dev/null || { echo "LMCache server exited; see $OUT/lmcache.log" >&2; tail -20 "$OUT/lmcache.log"; exit 1; }
fi

export VLLM_USE_V1=1 VLLM_SERVER_DEV_MODE=1
export ENABLE_KVCACHED=true KVCACHED_AUTOPATCH=1 KVCACHED_PAGE_PREALLOC_ENABLED=true KVCACHED_SANITY_CHECK=false
export KVCACHED_GPU_UTILIZATION KVCACHED_MIN_RESERVED_PAGES KVCACHED_MAX_RESERVED_PAGES
KVCFG="{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"tcp://127.0.0.1\",\"lmcache.mp.port\":$LMC_PORT,\"lmcache.mp.mp_transfer_mode\":\"${LMC_MODE:-engine_driven}\"${LMC_EXTRA:+,$LMC_EXTRA}}}"
# CONNECTOR=offloading: vLLM's own OffloadingConnector (CPU tier, OFFLOAD_CPU_MB), no LMCache server
# CONNECTOR=ssddirect: tiered_restore.kv_offload_ssd (GPU <-> SSD slab, SSD_STORE=gds|phoenix, SSD_MB)
if [[ "${CONNECTOR:-lmcache}" == ssddirect ]]; then
    mkdir -p "$DIR/kvoff"
    KVCFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"SsdDirectOffloadingSpec\",\"spec_module_path\":\"tiered_restore.kv_offload_ssd\",\"ssd_dir\":\"$DIR/kvoff\",\"ssd_bytes_to_use\":$(( ${SSD_MB:-8192} << 20 )),\"ssd_store\":\"${SSD_STORE:-gds}\"}}"
    export TIERED_KVOFF_LOG="$OUT/kvoff.jsonl" TIERED_GDS_STAGE_MB=${TIERED_GDS_STAGE_MB:-256}
    : > "$OUT/kvoff.jsonl"
fi
if [[ "${CONNECTOR:-lmcache}" == offloading ]]; then
    KVCFG="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$(( ${OFFLOAD_CPU_MB:-16384} << 20 ))${OFFLOAD_EXTRA:+,$OFFLOAD_EXTRA}}}"
fi
TIERED_KEEP_CONNECTOR_CACHE=1 TIERED_WEIGHTS=dram TIERED_KV=recompute TIERED_DIR="$DIR" TIERED_LOG="$OUT/tiered.jsonl" TIERED_PARALLEL=1 \
CUDA_VISIBLE_DEVICES=$GPU KVCACHED_IPC_NAME="kvc_lmccheck_$PORT" setsid vllm serve "$MODEL" \
    --host localhost --port "$PORT" --max-model-len "${MAX_LEN:-32768}" --enable-sleep-mode \
    --kv-cache-dtype "${KV_DTYPE:-fp8}" --kv-transfer-config "$KVCFG" ${VLLM_ARGS:-} > "$OUT/server.log" 2>&1 < /dev/null &
VLLM_PID=$!
deadline=$((SECONDS + 900))
until curl -sf "http://localhost:$PORT/health" > /dev/null; do
    kill -0 "$VLLM_PID" 2> /dev/null || { echo "vLLM exited; see $OUT/server.log" >&2; tail -30 "$OUT/server.log"; exit 1; }
    ((SECONDS < deadline)) || { echo "vLLM not healthy" >&2; exit 1; }
    sleep 3
done
python "$ROOT/scripts/check_lmcache.py" --port "$PORT" --model "$MODEL" --out "$OUT" --tokens "${TOKENS:-16384}" --evict-tokens "${EVICT_TOKENS:-0}"
echo "--- lmcache log (hits/stores) ---"
grep -iE "hit|retriev|store|error" "$OUT/lmcache.log" | tail -15
