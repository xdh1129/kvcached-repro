#!/bin/bash
# Second re-run of least-loaded dram+phoenix: run 2 lost g7_a1 to the sleep reset seeing
# deferred-free blocks (async scheduling); now freed in tiered_restore's _reset_caches.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] |:33999 ' || break; sleep 5; done
mv results/agentx2l_g67_dram+phoenix results/agentx2l_g67_dram+phoenix.deferfree
NAME_PREFIX=agentx2l_g67 AGENTX_ROUTER=least-loaded bash scripts/run_agentx2_suite.sh dram+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2l_g67.md $(ls -d results/agentx2l_g67_* | grep -v '\.') \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2l_g67.md"
echo "=== $(date -Is) rerun done"
