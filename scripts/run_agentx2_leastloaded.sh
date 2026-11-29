#!/bin/bash
# AgentX round 2 with the least-loaded global router, all four paths (same setup as agentx2_g67).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for p in dram+dram dram+ssd dram+phoenix meet+phoenix; do
    for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] |:33999 ' || break; sleep 5; done
    NAME_PREFIX=agentx2l_g67 AGENTX_ROUTER=least-loaded bash scripts/run_agentx2_suite.sh $p
    $PY analysis/agentx2_report.py results/comparison/agentx2l_g67.md $(ls -d results/agentx2l_g67_* | grep -v '\.') \
        > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2l_g67.md"
    sleep 30
done
echo "=== $(date -Is) least-loaded done"
