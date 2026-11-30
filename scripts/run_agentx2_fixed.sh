#!/bin/bash
# Fixed-workload AgentX round 2: every path serves the same 126 requests on the same GPUs
# (configs/agentx/schedule2_ll_126.jsonl, from the least-loaded dram+phoenix run), no deadline,
# 3600 s request timeout, page cache dropped before each run. dram+dram is agentx2f_g67 (test run 1).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export AGENTX_SCHEDULE=$PWD/configs/agentx/schedule2_ll_126.jsonl REQUEST_TIMEOUT_S=3600 DROP_CACHES=1
for p in ${PATHS_FIXED:-dram+ssd dram+phoenix meet+phoenix}; do
    for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] |:33999 ' || break; sleep 5; done
    NAME_PREFIX=agentx2f_g67 bash scripts/run_agentx2_suite.sh $p
    $PY analysis/agentx2_report.py results/comparison/agentx2f_g67.md $(ls -d results/agentx2f_g67_* | grep -v '\.') \
        > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2f_g67.md"
    sleep 30
done
echo "=== $(date -Is) fixed suite done"
