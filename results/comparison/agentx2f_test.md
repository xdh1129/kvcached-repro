# AgentX round 2: TTFT, traffic, contention, stall

- `agentx2f_g67_dram+dram` (dram+dram): 126/126 ok, workload 1356 s, router awake/cold = 0/0
- `agentx2f2_g67_dram+dram` (dram+dram): 126/126 ok, workload 1355 s, router awake/cold = 0/0

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 126 | 23.90 | 96.71 | 152.03 | 39.37 | 1.52 | 1.82 | 33.70 | 0.05 | 2.84 | 15.95 | 0.70 |
| dram+dram | target L | 83 | 62.18 | 117.73 | 154.13 | 58.35 | 1.06 | 2.77 | 51.13 | 0.08 | 4.18 | 22.80 | 0.67 |
| dram+dram | target M | 7 | 6.05 | 10.43 | 10.44 | 6.27 | 5.02 | 0.01 | 0.24 | 0.01 | 0.99 | 4.51 | 0.36 |
| dram+dram | target S | 36 | 0.09 | 2.84 | 23.61 | 2.03 | 1.91 | 0.00 | 0.00 | 0.00 | 0.12 | 2.39 | 0.95 |
| dram+dram | all | 126 | 24.45 | 96.24 | 152.05 | 39.37 | 1.64 | 1.75 | 33.54 | 0.05 | 2.97 | 16.00 | 0.70 |
| dram+dram | target L | 83 | 62.02 | 117.58 | 153.98 | 58.33 | 1.21 | 2.65 | 50.89 | 0.08 | 4.37 | 22.87 | 0.67 |
| dram+dram | target M | 7 | 6.62 | 10.61 | 10.87 | 6.44 | 5.19 | 0.01 | 0.24 | 0.01 | 0.99 | 4.52 | 0.36 |
| dram+dram | target S | 36 | 0.09 | 2.86 | 23.91 | 2.05 | 1.93 | 0.00 | 0.00 | 0.00 | 0.12 | 2.39 | 0.95 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 1595.6 | 1622.1 | 1274.8 | 1206.5 | 164.5 | 70.6 |
| dram+dram | 7 | 649.4 | 547.7 | 416.4 | 348.1 | 171.1 | 73.5 |
| dram+dram | NVMe (both members) | read 0.5 | write 0.0 | busy 0 s | | | |
| dram+dram | 6 | 1599.7 | 1621.0 | 1274.8 | 1206.5 | 164.5 | 70.6 |
| dram+dram | 7 | 651.1 | 550.0 | 416.4 | 348.1 | 170.5 | 73.5 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 53.5 / 21.3 | 6.7 | 12.4% / 31.3% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 28.8 / 12.8 | 2.1 |  |
| dram+dram | DRAM | 53.9 / 21.7 | 7.6 | 14.1% / 34.9% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 28.9 / 13.0 | 2.5 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 24 | 110.7 | 8.2% | 1.0 | 0.07% | 0.9% |
| dram+dram | 7 | 7 | 41.8 | 3.1% | 0.9 | 0.07% | 2.2% |
| dram+dram | 6 | 24 | 111.5 | 8.2% | 1.2 | 0.09% | 1.0% |
| dram+dram | 7 | 7 | 42.1 | 3.1% | 1.2 | 0.09% | 2.8% |
