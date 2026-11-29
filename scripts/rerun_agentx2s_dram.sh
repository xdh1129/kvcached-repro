#!/bin/bash
# Re-run the static dram+dram control after the overnight script (its first launch hit a busy port).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while kill -0 239791 2>/dev/null; do sleep 10; done
for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] ' || break; sleep 5; done
mv results/agentx2s_g67_dram+dram results/agentx2s_g67_dram+dram.portfail
echo "=== $(date -Is) rerun agentx2s_g67_dram+dram"
NAME_PREFIX=agentx2s_g67 AGENTX_ROUTER=static bash scripts/run_agentx2_suite.sh dram+dram
$PY analysis/agentx2_report.py results/comparison/agentx2s_g67.md results/agentx2s_g67_dram+dram results/agentx2s_g67_dram+phoenix \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2s_g67.md"
echo "=== $(date -Is) rerun done"
