#!/bin/bash
# Full AgentX suite on GPUs 6+7 (user-approved 2026-11-22), meant to run detached:
#   1. dram+dram, dram+ssd                       (no privileges)
#   2. load phoenixfs + read ACLs on the RAID0 members (sudo), auto-restored on exit
#   3. Phoenix checksum checks with Qwen3-Coder-30B-A3B on GPU 7 (dram+phoenix, meet via phoenix);
#      any mismatch -> the Phoenix runs are skipped
#   4. dram+phoenix, split+phoenix, meet+phoenix
#   5. report: results/comparison/agentx_g67.md
# Log: results/.agentx_g67_suite.log
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PHX_KO=/home/poc/xdh/phoenix-eval/phoenix/build/module/phoenixfs.ko
LOADED=0

restore() {
    if ((LOADED)); then
        grep -q '^phoenixfs ' /proc/modules && sudo rmmod phoenixfs
        sudo setfacl -x u:poc /dev/nvme1n1 /dev/nvme2n1
        echo "=== $(date -Is) restored: phoenixfs unloaded, ACLs removed"
    fi
}
trap restore EXIT

echo "=== $(date -Is) stage 1: dram+dram dram+ssd"
bash scripts/run_agentx_suite.sh dram+dram dram+ssd

echo "=== $(date -Is) stage 2: load phoenixfs"
if grep -q '^phoenixfs ' /proc/modules; then
    echo "phoenixfs already loaded by someone else; not touching it" >&2
else
    sudo insmod "$PHX_KO" phxfs_numa_node=1 phxfs_map_mode=1 || exit 1
    LOADED=1
fi
sudo setfacl -m u:poc:r /dev/nvme1n1 /dev/nvme2n1 || exit 1
LOADED=1

echo "=== $(date -Is) stage 3: Phoenix checks (Coder-30B, GPU 7)"
CK=results/.check_coder30b_phoenix.log
export TIERED_PHX_LIB=/home/poc/xdh/phoenix-eval/phoenix/build_t16/libphoenix.so
GPU=7 PORT=31171 CHECK_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct CHECK_TAG=coder30b \
    bash scripts/check_tiered_restore.sh dram+phoenix > "$CK" 2>&1
TIERED_MEET=phoenix GPU=7 PORT=31172 CHECK_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct CHECK_TAG=coder30b_meet \
    bash scripts/check_tiered_restore.sh dram+dram >> "$CK" 2>&1
cat "$CK" | grep -E "==|resume"
ok=$(grep -E "resume 0:" "$CK" | grep -c "weights_mismatch': 0.*kv_mismatch': 0")
if [[ "$ok" != 2 ]]; then
    echo "=== Phoenix checks failed ($ok/2 clean); skipping Phoenix runs"
else
    echo "=== $(date -Is) stage 4: Phoenix runs"
    bash scripts/run_agentx_suite.sh dram+phoenix split+phoenix meet+phoenix
fi
restore
LOADED=0

echo "=== $(date -Is) stage 5: report"
mkdir -p results/comparison
.venv/bin/python analysis/agentx_report.py results/comparison/agentx_g67.md \
    $(ls -d results/agentx_g67_* 2>/dev/null) > /dev/null && echo "report: results/comparison/agentx_g67.md"
echo "=== $(date -Is) all done"
