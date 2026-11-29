#!/bin/bash
# Re-run the runs hit by the OffloadingConnector preempted-load assert, with the plugin fix
# (_flush_loads_of_preempted): static dram+dram, meet+phoenix, static dram+phoenix.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
NAME_PREFIX=agentx2s_g67 AGENTX_ROUTER=static bash scripts/run_agentx2_suite.sh dram+dram
sleep 30
bash scripts/run_agentx2_suite.sh meet+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2_g67.md results/agentx2_g67_dram+dram results/agentx2_g67_dram+ssd \
    results/agentx2_g67_dram+phoenix results/agentx2_g67_meet+phoenix > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2_g67.md"
sleep 30
NAME_PREFIX=agentx2s_g67 AGENTX_ROUTER=static bash scripts/run_agentx2_suite.sh dram+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2s_g67.md results/agentx2s_g67_dram+dram results/agentx2s_g67_dram+phoenix \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2s_g67.md"
echo "=== $(date -Is) all reruns done"
