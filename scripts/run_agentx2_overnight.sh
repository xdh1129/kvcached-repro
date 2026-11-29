#!/bin/bash
# Overnight AgentX round 2 (2026-11-29): the four paths with the model-affinity global router, then
# static-router controls for dram+dram and dram+phoenix; reports after each stage.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY=.venv/bin/python
mkdir -p results/comparison
NAME_PREFIX=agentx2_g67 AGENTX_ROUTER=model-affinity bash scripts/run_agentx2_suite.sh dram+dram dram+ssd dram+phoenix meet+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2_g67.md results/agentx2_g67_dram+dram results/agentx2_g67_dram+ssd \
    results/agentx2_g67_dram+phoenix results/agentx2_g67_meet+phoenix > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2_g67.md"
NAME_PREFIX=agentx2s_g67 AGENTX_ROUTER=static bash scripts/run_agentx2_suite.sh dram+dram dram+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2s_g67.md results/agentx2s_g67_dram+dram results/agentx2s_g67_dram+phoenix \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2s_g67.md"
echo "=== $(date -Is) overnight done"
