# AgentX round 2: TTFT, traffic, contention, stall

- `agentx2l_g67_dram+dram` (dram+dram): 44/61 ok, workload 2267 s, router awake/cold = 34/27
- `agentx2l_g67_dram+phoenix` (dram+phoenix): 117/126 ok, workload 2931 s, router awake/cold = 70/56
- `agentx2l_g67_dram+ssd` (dram+ssd): 94/106 ok, workload 2295 s, router awake/cold = 83/23
- `agentx2l_g67_meet+phoenix` (meet+phoenix): 104/120 ok, workload 2879 s, router awake/cold = 58/62

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 45 | 44.48 | 129.93 | 168.63 | 52.32 | 3.58 | 2.51 | 41.45 | 0.07 | 4.84 | 14.74 | 0.57 |
| dram+dram | target L | 33 | 55.72 | 143.51 | 170.40 | 68.37 | 2.18 | 3.42 | 56.47 | 0.09 | 6.37 | 18.47 | 0.59 |
| dram+dram | target M | 7 | 6.39 | 10.48 | 10.55 | 6.37 | 5.12 | 0.01 | 0.24 | 0.01 | 0.99 | 3.63 | 0.36 |
| dram+dram | target S | 5 | 11.03 | 17.22 | 20.71 | 10.69 | 10.62 | 0.00 | 0.00 | 0.00 | 0.08 | 6.43 | 0.00 |
| dram+phoenix | all | 118 | 36.34 | 107.49 | 199.23 | 43.71 | 1.53 | 1.53 | 38.01 | 0.61 | 3.01 | 15.83 | 0.71 |
| dram+phoenix | target L | 75 | 56.85 | 131.01 | 212.33 | 67.29 | 1.13 | 2.40 | 59.72 | 0.89 | 4.63 | 23.43 | 0.67 |
| dram+phoenix | target M | 7 | 6.18 | 10.33 | 10.78 | 6.31 | 5.05 | 0.01 | 0.26 | 0.13 | 0.87 | 3.69 | 0.36 |
| dram+phoenix | target S | 36 | 0.86 | 3.44 | 11.86 | 1.88 | 1.66 | 0.00 | 0.11 | 0.12 | 0.04 | 2.56 | 0.95 |
| dram+ssd | all | 95 | 48.13 | 99.57 | 122.15 | 50.30 | 1.80 | 1.80 | 42.32 | 0.07 | 5.30 | 16.63 | 0.63 |
| dram+ssd | target L | 82 | 55.11 | 102.72 | 129.17 | 57.22 | 1.11 | 2.08 | 49.03 | 0.08 | 6.07 | 18.24 | 0.64 |
| dram+ssd | target M | 7 | 9.74 | 10.29 | 10.83 | 7.03 | 6.11 | 0.01 | 0.06 | 0.01 | 0.84 | 4.29 | 0.36 |
| dram+ssd | target S | 6 | 5.74 | 10.57 | 11.22 | 6.25 | 6.16 | 0.00 | 0.00 | 0.00 | 0.08 | 9.28 | 0.00 |
| meet+phoenix | all | 104 | 7.79 | 71.59 | 127.40 | 23.81 | 1.87 | 1.49 | 18.77 | 0.05 | 2.07 | 15.01 | 0.76 |
| meet+phoenix | target L | 62 | 29.22 | 90.77 | 138.72 | 37.61 | 1.07 | 2.50 | 31.45 | 0.08 | 3.28 | 23.48 | 0.75 |
| meet+phoenix | target M | 7 | 5.64 | 10.38 | 10.39 | 6.14 | 4.91 | 0.01 | 0.24 | 0.01 | 0.97 | 4.55 | 0.36 |
| meet+phoenix | target S | 35 | 0.77 | 8.43 | 23.58 | 2.88 | 2.68 | 0.00 | 0.03 | 0.02 | 0.15 | 2.09 | 0.91 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 1107.7 | 1229.5 | 945.4 | 945.4 | 60.6 | 39.3 |
| dram+dram | 7 | 570.9 | 514.4 | 416.4 | 348.1 | 103.9 | 51.1 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |
| dram+phoenix | 6 | 2408.0 | 2588.6 | 1999.3 | 1999.3 | 169.7 | 0.0 |
| dram+phoenix | 7 | 616.6 | 443.9 | 348.1 | 279.8 | 199.6 | 0.0 |
| dram+phoenix | NVMe (both members) | read 369.2 | write 135.0 | busy 44 s | | | |
| dram+ssd | 6 | 1133.0 | 1036.6 | 792.7 | 724.4 | 233.7 | 84.2 |
| dram+ssd | 7 | 915.0 | 1004.6 | 721.9 | 721.9 | 97.8 | 66.3 |
| dram+ssd | NVMe (both members) | read 1117.7 | write 140.7 | busy 128 s | | | |
| meet+phoenix | 6 | 1981.8 | 2137.4 | 1693.8 | 1693.8 | 88.3 | 35.6 |
| meet+phoenix | 7 | 997.8 | 881.0 | 705.7 | 637.4 | 203.2 | 64.6 |
| meet+phoenix | NVMe (both members) | read 521.1 | write 0.0 | busy 43 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 39.8 / 19.6 | 6.7 | 16.9% / 34.3% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 20.2 / 11.1 | 2.1 |  |
| dram+phoenix | DRAM | 76.6 / 13.3 | 3.4 | 4.5% / 25.7% |
| dram+phoenix | SSD | 165.5 / 210.6 | 60.1 | 36.3% / 28.5% |
| dram+phoenix | link_rx_over_2GBs | 53.8 / 24.0 | 1.9 |  |
| dram+ssd | DRAM | 36.3 / 32.1 | 4.1 | 11.2% / 12.7% |
| dram+ssd | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+ssd | link_rx_over_2GBs | 21.3 / 16.8 | 1.8 |  |
| meet+phoenix | DRAM | 67.8 / 32.0 | 6.1 | 9.0% / 19.1% |
| meet+phoenix | SSD | 31.0 / 13.4 | 1.4 | 4.5% / 10.5% |
| meet+phoenix | link_rx_over_2GBs | 35.1 / 18.6 | 1.5 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 18 | 68.7 | 3.0% | 1.0 | 0.04% | 1.4% |
| dram+dram | 7 | 7 | 41.9 | 1.8% | 1.0 | 0.04% | 2.4% |
| dram+phoenix | 6 | 54 | 108.8 | 3.7% | 0.8 | 0.03% | 0.7% |
| dram+phoenix | 7 | 6 | 29.6 | 1.0% | 0.6 | 0.02% | 2.2% |
| dram+ssd | 6 | 14 | 63.6 | 2.8% | 0.8 | 0.04% | 1.3% |
| dram+ssd | 7 | 15 | 62.0 | 2.7% | 0.9 | 0.04% | 1.5% |
| meet+phoenix | 6 | 46 | 95.0 | 3.3% | 1.5 | 0.05% | 1.6% |
| meet+phoenix | 7 | 13 | 69.7 | 2.4% | 1.2 | 0.04% | 1.7% |
