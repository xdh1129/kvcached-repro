# AgentX round 2: TTFT, traffic, contention, stall

- `agentx2_g67_dram+dram` (dram+dram): 71/71 ok, workload 2145 s, router awake/cold = 65/6
- `agentx2_g67_dram+ssd` (dram+ssd): 86/86 ok, workload 1999 s, router awake/cold = 80/6
- `agentx2_g67_dram+phoenix` (dram+phoenix): 124/124 ok, workload 2869 s, router awake/cold = 118/6
- `agentx2_g67_meet+phoenix` (meet+phoenix): 71/71 ok, workload 2201 s, router awake/cold = 65/6

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 71 | 248.28 | 309.52 | 361.69 | 197.08 | 0.25 | 0.09 | 184.36 | 0.00 | 12.45 | 16.26 | 0.06 |
| dram+dram | target L | 59 | 260.78 | 321.48 | 364.27 | 236.72 | 0.03 | 0.00 | 221.77 | 0.00 | 14.92 | 19.03 | 0.02 |
| dram+dram | target M | 7 | 0.20 | 6.68 | 6.93 | 2.55 | 1.10 | 0.95 | 0.77 | 0.01 | 0.43 | 1.48 | 0.68 |
| dram+dram | target S | 5 | 2.07 | 3.53 | 4.39 | 1.76 | 1.68 | 0.00 | 0.00 | 0.00 | 0.09 | 4.31 | 0.00 |
| dram+ssd | all | 86 | 163.24 | 228.76 | 272.30 | 138.01 | 0.21 | 0.08 | 131.73 | 0.05 | 6.01 | 15.43 | 0.55 |
| dram+ssd | target L | 73 | 171.14 | 230.31 | 275.07 | 162.22 | 0.02 | 0.00 | 155.11 | 0.05 | 7.03 | 17.57 | 0.55 |
| dram+ssd | target M | 7 | 0.18 | 6.73 | 6.93 | 2.55 | 1.11 | 0.95 | 0.77 | 0.01 | 0.43 | 1.49 | 0.68 |
| dram+ssd | target S | 6 | 1.08 | 3.31 | 4.41 | 1.49 | 1.40 | 0.00 | 0.00 | 0.00 | 0.08 | 5.65 | 0.00 |
| dram+phoenix | all | 124 | 114.58 | 203.81 | 255.79 | 97.09 | 0.14 | 0.05 | 94.03 | 0.51 | 2.64 | 12.77 | 0.76 |
| dram+phoenix | target L | 81 | 141.51 | 216.76 | 282.56 | 148.26 | 0.02 | 0.00 | 143.88 | 0.78 | 3.95 | 18.59 | 0.73 |
| dram+phoenix | target M | 7 | 0.26 | 6.76 | 6.94 | 2.57 | 1.11 | 0.95 | 0.79 | 0.03 | 0.41 | 1.50 | 0.68 |
| dram+phoenix | target S | 36 | 0.09 | 0.71 | 3.68 | 0.36 | 0.23 | 0.00 | 0.00 | 0.00 | 0.12 | 1.87 | 0.95 |
| meet+phoenix | all | 71 | 245.74 | 305.20 | 347.54 | 193.90 | 0.25 | 0.09 | 181.27 | 0.00 | 12.37 | 16.79 | 0.06 |
| meet+phoenix | target L | 59 | 258.03 | 312.51 | 352.77 | 232.88 | 0.03 | 0.00 | 218.03 | 0.00 | 14.83 | 19.66 | 0.02 |
| meet+phoenix | target M | 7 | 0.21 | 6.73 | 6.91 | 2.55 | 1.11 | 0.94 | 0.96 | 0.01 | 0.43 | 1.51 | 0.68 |
| meet+phoenix | target S | 5 | 2.06 | 3.54 | 4.42 | 1.76 | 1.68 | 0.00 | 0.00 | 0.00 | 0.08 | 4.32 | 0.00 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 85.2 | 365.3 | 68.3 | 0.0 | 4.7 | 310.4 |
| dram+dram | 7 | 290.9 | 301.0 | 257.2 | 229.0 | 1.9 | 2.2 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |
| dram+ssd | 6 | 307.2 | 217.0 | 68.3 | 0.0 | 207.7 | 158.2 |
| dram+ssd | 7 | 292.2 | 301.8 | 257.2 | 229.0 | 1.9 | 2.3 |
| dram+ssd | NVMe (both members) | read 2137.5 | write 78.1 | busy 214 s | | | |
| dram+phoenix | 6 | 439.8 | 140.9 | 68.3 | 0.0 | 318.3 | 0.0 |
| dram+phoenix | 7 | 292.4 | 305.4 | 257.2 | 229.0 | 1.9 | 0.0 |
| dram+phoenix | NVMe (both members) | read 320.4 | write 112.2 | busy 39 s | | | |
| meet+phoenix | 6 | 85.8 | 364.0 | 68.3 | 0.0 | 4.7 | 311.3 |
| meet+phoenix | 7 | 291.4 | 294.8 | 257.2 | 229.0 | 1.9 | 2.2 |
| meet+phoenix | NVMe (both members) | read 71.0 | write 0.0 | busy 6 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 7.2 / 9.2 | 0.0 | 0.0% / 0.0% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 1.4 / 4.9 | 0.0 |  |
| dram+ssd | DRAM | 8.3 / 9.2 | 0.0 | 0.0% / 0.0% |
| dram+ssd | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+ssd | link_rx_over_2GBs | 5.9 / 5.0 | 0.0 |  |
| dram+phoenix | DRAM | 1.3 / 9.1 | 0.0 | 0.0% / 0.0% |
| dram+phoenix | SSD | 316.0 / 7.9 | 3.2 | 1.0% / 40.8% |
| dram+phoenix | link_rx_over_2GBs | 27.9 / 5.1 | 0.0 |  |
| meet+phoenix | DRAM | 7.3 / 9.2 | 0.0 | 0.0% / 0.0% |
| meet+phoenix | SSD | 1.2 / 4.6 | 0.0 | 0.0% / 0.0% |
| meet+phoenix | link_rx_over_2GBs | 1.4 / 5.0 | 0.0 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 1 | 1.5 | 0.1% | 0.0 | 0.00% | 0.0% |
| dram+dram | 7 | 6 | 17.5 | 0.8% | 0.0 | 0.00% | 0.0% |
| dram+ssd | 6 | 1 | 1.5 | 0.1% | 0.0 | 0.00% | 0.0% |
| dram+ssd | 7 | 6 | 17.6 | 0.9% | 0.0 | 0.00% | 0.0% |
| dram+phoenix | 6 | 1 | 1.5 | 0.1% | 0.0 | 0.00% | 0.0% |
| dram+phoenix | 7 | 6 | 17.6 | 0.6% | 0.0 | 0.00% | 0.0% |
| meet+phoenix | 6 | 1 | 1.5 | 0.1% | 0.0 | 0.00% | 0.0% |
| meet+phoenix | 7 | 6 | 17.6 | 0.8% | 0.0 | 0.00% | 0.0% |
