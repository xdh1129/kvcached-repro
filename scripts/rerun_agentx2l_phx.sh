#!/bin/bash
# Re-run least-loaded dram+phoenix (first run: g6_a1 died on a failed phxfs_open; now retried / GDS fallback).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while kill -0 546380 2>/dev/null; do sleep 10; done
for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] |:33999 ' || break; sleep 5; done
mv results/agentx2l_g67_dram+phoenix results/agentx2l_g67_dram+phoenix.phxopen
NAME_PREFIX=agentx2l_g67 AGENTX_ROUTER=least-loaded bash scripts/run_agentx2_suite.sh dram+phoenix
$PY analysis/agentx2_report.py results/comparison/agentx2l_g67.md $(ls -d results/agentx2l_g67_* | grep -v '\.') \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2l_g67.md"
echo "=== $(date -Is) rerun done"
