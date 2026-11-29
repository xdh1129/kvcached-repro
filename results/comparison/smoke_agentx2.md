# AgentX round 2: TTFT, traffic, contention, stall

- `smoke_agentx2_dram+dram` (dram+dram): 31/31 ok, workload 1255 s, router awake/cold = 26/5

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 31 | 66.17 | 271.76 | 283.86 | 123.68 | 0.51 | 0.21 | 111.00 | 0.00 | 12.16 | 13.60 | 0.15 |
| dram+dram | target L | 22 | 222.75 | 281.39 | 283.92 | 173.18 | 0.08 | 0.00 | 156.11 | 0.00 | 16.99 | 18.44 | 0.07 |
| dram+dram | target M | 7 | 0.18 | 6.68 | 6.94 | 2.51 | 1.10 | 0.95 | 0.96 | 0.00 | 0.41 | 1.48 | 0.68 |
| dram+dram | target S | 2 | 3.28 | 4.20 | 4.40 | 3.28 | 3.13 | 0.00 | 0.00 | 0.00 | 0.15 | 2.87 | 0.00 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 257.3 | 226.4 | 229.0 | 171.5 | 1.9 | 2.0 |
| dram+dram | 7 | 81.8 | 136.5 | 68.3 | 0.0 | 4.8 | 110.8 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 7.6 / 3.4 | 0.0 | 0.6% / 1.3% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 4.4 / 1.4 | 0.0 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 5 | 15.5 | 1.2% | 0.0 | 0.00% | 0.0% |
| dram+dram | 7 | 1 | 1.7 | 0.1% | 0.0 | 0.00% | 0.0% |
