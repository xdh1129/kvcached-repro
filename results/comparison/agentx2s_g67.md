# AgentX round 2: TTFT, traffic, contention, stall

- `agentx2s_g67_dram+dram` (dram+dram): 98/116 ok, workload 3622 s, router awake/cold = 0/0
- `agentx2s_g67_dram+phoenix` (dram+phoenix): 95/113 ok, workload 3719 s, router awake/cold = 0/0

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 101 | 29.43 | 92.53 | 139.64 | 39.74 | 3.04 | 4.34 | 32.88 | 0.09 | 2.08 | 12.76 | 0.81 |
| dram+dram | target L | 59 | 66.09 | 100.54 | 143.53 | 63.63 | 0.95 | 7.43 | 56.27 | 0.13 | 3.46 | 20.87 | 0.78 |
| dram+dram | target M | 7 | 9.06 | 10.05 | 10.50 | 7.26 | 6.77 | 0.01 | 0.05 | 0.02 | 0.42 | 3.10 | 0.68 |
| dram+dram | target S | 35 | 8.37 | 8.94 | 12.52 | 5.98 | 5.83 | 0.00 | 0.03 | 0.02 | 0.09 | 1.71 | 0.95 |
| dram+phoenix | all | 96 | 25.16 | 97.65 | 152.41 | 42.69 | 3.79 | 4.41 | 35.84 | 0.51 | 1.25 | 12.87 | 0.80 |
| dram+phoenix | target L | 54 | 71.98 | 112.01 | 152.78 | 69.58 | 0.63 | 7.84 | 63.63 | 0.82 | 2.14 | 21.21 | 0.77 |
| dram+phoenix | target M | 7 | 10.56 | 11.70 | 11.81 | 8.61 | 8.07 | 0.01 | 0.08 | 0.09 | 0.40 | 3.09 | 0.68 |
| dram+phoenix | target S | 35 | 8.41 | 9.13 | 14.47 | 8.03 | 7.80 | 0.00 | 0.11 | 0.12 | 0.05 | 2.19 | 0.95 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 983.8 | 1088.0 | 838.3 | 838.3 | 60.8 | 32.7 |
| dram+dram | 7 | 3191.3 | 3179.9 | 2527.6 | 2527.6 | 426.7 | 38.3 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |
| dram+phoenix | 6 | 988.1 | 1085.5 | 838.3 | 838.3 | 60.8 | 0.0 |
| dram+phoenix | 7 | 4013.5 | 4056.4 | 3346.8 | 3278.5 | 366.2 | 0.0 |
| dram+phoenix | NVMe (both members) | read 427.1 | write 68.8 | busy 41 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 34.1 / 104.7 | 5.6 | 16.6% / 5.4% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 17.8 / 58.3 | 1.3 |  |
| dram+phoenix | DRAM | 35.5 / 128.6 | 8.7 | 24.4% / 6.7% |
| dram+phoenix | SSD | 76.5 / 135.1 | 20.8 | 27.2% / 15.4% |
| dram+phoenix | link_rx_over_2GBs | 23.1 / 95.4 | 4.0 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 16 | 67.5 | 1.9% | 0.6 | 0.02% | 0.9% |
| dram+dram | 7 | 57 | 248.6 | 6.9% | 0.6 | 0.02% | 0.2% |
| dram+phoenix | 6 | 16 | 72.5 | 1.9% | 2.0 | 0.05% | 2.7% |
| dram+phoenix | 7 | 69 | 311.1 | 8.4% | 10.5 | 0.28% | 3.4% |
