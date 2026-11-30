#!/bin/bash
# AgentX round 2 on GPUs 6+7 (decided 2026-11-29). Per GPU: L/M/S = Llama-3.3-70B-Instruct FP8 /
# Qwen3-Coder-30B-A3B / Qwen3-14B, FP8 KV, max_model_len 65536. Role routing (main -> L,
# subagent -> M, haiku/short -> S), tokens x0.25 (configs/agentx/plan2_g67_l6_s0.json), 12 lanes,
# global model-affinity router. Sleep drops the GPU KV; prefix KV is offloaded per path through
# vLLM's OffloadingConnector (scripts/agentx2_instance_args.py).
#   usage: run_agentx2_suite.sh [paths ...]   (default: dram+dram dram+ssd dram+phoenix meet+phoenix)
# Env: NAME_PREFIX (agentx2_g67), AGENTX_DURATION_S (1200), REQUEST_TIMEOUT_S (900),
#      AGENTX_SCHEDULE (reference requests.jsonl: same requests and GPUs, no deadline),
#      DROP_CACHES=1 (drop the page cache before each run)
# Phoenix paths load phoenixfs (after refreshing its PAT snapshot) and member read ACLs; both
# are undone when the suite exits.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATHS_LIST=("$@")
((${#PATHS_LIST[@]})) || PATHS_LIST=(dram+dram dram+ssd dram+phoenix meet+phoenix)
PREFIX=${NAME_PREFIX:-agentx2_g67}
export GPUS="6 7" CLIENT=agentx COPIES=1 MONITOR_FAST=1 KV_CAP=auto HEADROOM_GIB=3
export PROXY_ARGS=--reclaim-idle AGENTX_ROUTER=${AGENTX_ROUTER:-model-affinity}
export AGENTX_PLAN=$ROOT/configs/agentx/plan2_g67_l6_s0.json AGENTX_DURATION_S=${AGENTX_DURATION_S:-1200}
export POOL=RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic,Qwen/Qwen3-Coder-30B-A3B-Instruct,Qwen/Qwen3-14B
export MAX_MODEL_LEN=65536 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 VLLM_EXTRA_ARGS="--kv-cache-dtype fp8 --moe-backend triton"  # triton MoE as in round 1 (FlashInfer CUTLASS MoE JIT fails: no -lnvrtc)
export REQUEST_TIMEOUT_S=${REQUEST_TIMEOUT_S:-900}
export TIERED_PARALLEL=1 TIERED_PARALLEL_SAVE=1 TIERED_GDS_STAGE_MB=256
export TIERED_PHX_LIB=/home/poc/xdh/phoenix-eval/phoenix/build_t16/libphoenix.so
MODDIR=/home/poc/xdh/phoenix-eval/phoenix/build/module

LOADED=0
restore() {
    if ((LOADED)); then
        grep -q '^phoenixfs ' /proc/modules && sudo rmmod phoenixfs
        sudo setfacl -x u:poc /dev/nvme1n1 /dev/nvme2n1
        echo "=== $(date -Is) restored: phoenixfs unloaded, ACLs removed"
    fi
}
trap restore EXIT
phoenix_up() {
    if ! grep -q '^phoenixfs ' /proc/modules; then
        make -C "$MODDIR" refresh-pat-snapshot > /dev/null && sudo insmod "$MODDIR/phoenixfs.ko" phxfs_numa_node=1 phxfs_map_mode=1 || return 1
    fi
    sudo setfacl -m u:poc:r /dev/nvme1n1 /dev/nvme2n1 || return 1
    LOADED=1
}

for p in "${PATHS_LIST[@]}"; do
    name=${PREFIX}_$p
    case $p in
        meet+phoenix) run_paths=meet+phoenix ;;
        *) run_paths=dram+dram ;;  # weights in DRAM; the KV path is the offload config (KVOFF)
    esac
    echo "=== $(date -Is) $name"
    if [[ "$p" == *phoenix* ]] && ! phoenix_up; then
        echo "=== $name skipped: Phoenix setup failed"
        continue
    fi
    if [[ "${DROP_CACHES:-0}" == 1 ]]; then
        sync && echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null && echo "=== page cache dropped"
    fi
    KVOFF=$p PATHS=$run_paths bash "$ROOT/scripts/run_agent_rr.sh" "$name" || echo "=== $name failed (exit $?)"
    sleep 15
done
echo "=== $(date -Is) suite done"
