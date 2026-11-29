#!/bin/bash
# Re-run meet+phoenix (first run: g7_a2 died on an OffloadingConnector scheduler assert after wake).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while kill -0 285165 2>/dev/null; do sleep 10; done
for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] ' || break; sleep 5; done
mv results/agentx2_g67_meet+phoenix results/agentx2_g67_meet+phoenix.crash
echo "=== $(date -Is) rerun agentx2_g67_meet+phoenix"
bash scripts/run_agentx2_suite.sh meet+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2_g67.md results/agentx2_g67_dram+dram results/agentx2_g67_dram+ssd \
    results/agentx2_g67_dram+phoenix results/agentx2_g67_meet+phoenix > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2_g67.md"
echo "=== $(date -Is) rerun done"
