#!/bin/bash
# Fixed-workload check: dram+dram twice on the same schedule (126 requests and their GPUs from
# the least-loaded dram+phoenix run), no deadline, 3600 s request timeout, page cache dropped.
# If the two runs agree, the paths differ only in the data path. Run 1 (agentx2f_g67) is done.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export AGENTX_SCHEDULE=$PWD/configs/agentx/schedule2_ll_126.jsonl REQUEST_TIMEOUT_S=3600 DROP_CACHES=1
for pre in ${PREFIXES:-agentx2f_g67 agentx2f2_g67}; do
    for i in $(seq 60); do ss -ltn | grep -qE ':3300[1-6] |:33999 ' || break; sleep 5; done
    NAME_PREFIX=$pre bash scripts/run_agentx2_suite.sh dram+dram
    sleep 30
done
$PY analysis/agentx2_report.py results/comparison/agentx2f_test.md results/agentx2f_g67_dram+dram results/agentx2f2_g67_dram+dram \
    > /dev/null 2>&1 && echo "=== report: results/comparison/agentx2f_test.md"
echo "=== $(date -Is) fixed test done"
