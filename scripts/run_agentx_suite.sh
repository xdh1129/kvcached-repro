#!/bin/bash
# AgentX trace replay on GPUs 6 and 7 (scripts/agentx_replay.py through run_agent_rr.sh,
# CLIENT=agentx), one run per offload configuration. Each GPU holds L / M / S =
# Qwen3-Coder-30B-A3B / Mistral-Nemo-12B / Llama-3.1-8B; requests follow the trace's model
# field (opus|fable -> L, sonnet -> M, haiku -> S). 6 lanes per GPU, gaps capped at 60 s,
# tokens x0.5 of the 256k corpus (plan: scripts/agentx_plan.py). GPUs are not synchronized.
#   usage: run_agentx_suite.sh [paths ...]
#          (default: dram+dram dram+ssd dram+phoenix split+phoenix meet+phoenix)
# phoenix paths need phoenixfs.ko loaded and read access to /dev/phxfs_dev, nvme1n1, nvme2n1.
# Env: AGENTX_PLAN (configs/agentx/plan_g67_l6_s0.json), AGENTX_DURATION_S (1200),
#      SPLIT_FRAC (0.20), NAME_PREFIX (agentx_g67)
# Report: analysis/agentx_report.py <out.md> results/<NAME_PREFIX>_*
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATHS_LIST=("$@")
((${#PATHS_LIST[@]})) || PATHS_LIST=(dram+dram dram+ssd dram+phoenix split+phoenix meet+phoenix)
export GPUS=${GPUS:-6 7}
SPLIT_FRAC=${SPLIT_FRAC:-0.20}
PREFIX=${NAME_PREFIX:-agentx_g67}
export CLIENT=agentx COPIES=1 MONITOR_FAST=1 KV_CAP=${KV_CAP:-auto} PROXY_ARGS=${PROXY_ARGS:---reclaim-idle}
export AGENTX_PLAN=${AGENTX_PLAN:-$ROOT/configs/agentx/plan_g67_l6_s0.json}
export AGENTX_DURATION_S=${AGENTX_DURATION_S:-1200}
export POOL=${POOL:-Qwen/Qwen3-Coder-30B-A3B-Instruct,mistralai/Mistral-Nemo-Instruct-2407,meta-llama/Llama-3.1-8B-Instruct}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
export REQUEST_TIMEOUT_S=${REQUEST_TIMEOUT_S:-900}
export TIERED_PARALLEL=1 TIERED_PARALLEL_SAVE=1 TIERED_GDS_STAGE_MB=${TIERED_GDS_STAGE_MB:-256}
export TIERED_PHX_LIB=${TIERED_PHX_LIB:-/home/poc/xdh/phoenix-eval/phoenix/build_t16/libphoenix.so}

phoenix_ready() {
    grep -q '^phoenixfs ' /proc/modules || { echo "phoenixfs.ko is not loaded" >&2; return 1; }
    for f in /dev/phxfs_dev /dev/nvme1n1 /dev/nvme2n1; do
        [[ -r $f ]] || { echo "no read access to $f" >&2; return 1; }
    done
}

for p in "${PATHS_LIST[@]}"; do
    name=${PREFIX}_$p
    if [[ "$p" == split* ]]; then
        name=${PREFIX}_${p}_f$SPLIT_FRAC
        export TIERED_SPLIT_FRAC=$SPLIT_FRAC
    fi
    echo "=== $(date -Is) $name"
    if [[ "$p" == *phoenix* ]] && ! phoenix_ready; then
        echo "=== $name skipped: Phoenix not ready"
        continue
    fi
    PATHS=$p bash "$ROOT/scripts/run_agent_rr.sh" "$name" || echo "=== $name failed (exit $?)"
    unset TIERED_SPLIT_FRAC
    sleep 10
done
echo "=== $(date -Is) suite done"
