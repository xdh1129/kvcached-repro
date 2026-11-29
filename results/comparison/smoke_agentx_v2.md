# AgentX replay: TTFT, DRAM/SSD contention, GPU stall

Runs: `smoke_agentx_v2_dram+dram` (dram+dram, 29/29 ok, 981 s)

## 1. TTFT (s)

| config | group | n | p50 | p90 | p99 | mean | mean swap wait |
|---|---|---|---|---|---|---|---|
| dram+dram | all | 29 | 27.11 | 63.26 | 82.97 | 27.11 | 3.18 |
| dram+dram | warm | 15 | 24.01 | 55.68 | 64.62 | 24.25 | 2.93 |
| dram+dram | cold (waited for a wake) | 15 | 17.73 | 45.57 | 60.49 | 23.65 | 6.15 |
| dram+dram | no swap wait | 14 | 27.36 | 75.14 | 83.68 | 30.82 | 0.00 |
| dram+dram | target L | 23 | 29.80 | 64.50 | 83.25 | 32.22 | 2.12 |
| dram+dram | target M | 4 | 10.96 | 12.16 | 12.52 | 11.07 | 10.75 |
| dram+dram | target S | 2 | 0.34 | 0.51 | 0.55 | 0.34 | 0.18 |

## 2. Contention (both GPUs moving data on the same tier)

| config | tier | busy GPU a / b (s) | both busy (s) | share of a / b busy time | solo wake rate (GiB/s, n) | contended wake rate (GiB/s, n) |
|---|---|---|---|---|---|---|
| dram+dram | DRAM | 22.4 / 1.8 | 0.4 | 1.8% / 22.7% | 53.7 (10) | - (0) |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% | - (0) | - (0) |
| dram+dram | DRAM x SSD (cross) | | 0.0 | | | |

## 3. GPU stall (requests waiting for a swap)

| config | GPU | wakes | stall (s) | stall share of workload | contention extra in stall (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 9 | 50.6 | 5.2% | 0.0 | 0.00% | 0.0% |
| dram+dram | 7 | 2 | 1.6 | 0.2% | 0.0 | 0.00% | 0.0% |
