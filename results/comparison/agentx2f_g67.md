# AgentX round 2: TTFT, traffic, contention, stall

- `agentx2f_g67_dram+dram` (dram+dram): 126/126 ok, workload 1282 s, router awake/cold = 0/0
- `agentx2f_g67_dram+phoenix` (dram+phoenix): 126/126 ok, workload 1233 s, router awake/cold = 0/0
- `agentx2f_g67_dram+ssd` (dram+ssd): 126/126 ok, workload 1311 s, router awake/cold = 0/0
- `agentx2f_g67_meet+phoenix` (meet+phoenix): 126/126 ok, workload 1356 s, router awake/cold = 0/0

## 1. TTFT (s) and its parts (means)

| path | group | n | p50 | p90 | p99 | mean | swap wait | frozen | queue | offload load | prefill | decode | prefix hit frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dram+dram | all | 126 | 24.57 | 108.55 | 145.14 | 37.09 | 1.33 | 1.92 | 31.74 | 0.05 | 3.04 | 16.73 | 0.70 |
| dram+dram | target L | 83 | 44.68 | 119.38 | 147.51 | 55.05 | 0.92 | 2.92 | 48.16 | 0.08 | 4.48 | 23.82 | 0.67 |
| dram+dram | target M | 7 | 5.53 | 10.03 | 10.39 | 6.13 | 4.89 | 0.01 | 0.23 | 0.01 | 0.98 | 3.64 | 0.36 |
| dram+dram | target S | 36 | 0.09 | 3.84 | 16.05 | 1.70 | 1.58 | 0.00 | 0.00 | 0.00 | 0.12 | 2.93 | 0.95 |
| dram+phoenix | all | 126 | 27.11 | 90.30 | 138.78 | 35.91 | 1.52 | 2.55 | 30.45 | 0.81 | 2.21 | 17.10 | 0.72 |
| dram+phoenix | target L | 83 | 45.52 | 108.19 | 143.15 | 53.18 | 1.13 | 3.88 | 46.20 | 1.22 | 3.23 | 24.32 | 0.70 |
| dram+phoenix | target M | 7 | 9.83 | 12.18 | 13.28 | 7.77 | 6.53 | 0.01 | 0.27 | 0.14 | 0.83 | 4.00 | 0.36 |
| dram+phoenix | target S | 36 | 0.10 | 3.78 | 16.51 | 1.56 | 1.44 | 0.00 | 0.00 | 0.01 | 0.11 | 3.02 | 0.95 |
| dram+ssd | all | 126 | 30.10 | 111.89 | 204.87 | 42.64 | 1.50 | 2.19 | 36.77 | 0.56 | 2.56 | 16.33 | 0.72 |
| dram+ssd | target L | 83 | 50.95 | 119.78 | 220.93 | 63.47 | 1.18 | 3.33 | 55.80 | 0.84 | 3.76 | 23.33 | 0.70 |
| dram+ssd | target M | 7 | 6.79 | 10.28 | 10.65 | 6.48 | 5.22 | 0.01 | 0.24 | 0.06 | 0.96 | 4.56 | 0.36 |
| dram+ssd | target S | 36 | 0.10 | 4.80 | 17.89 | 1.64 | 1.52 | 0.00 | 0.00 | 0.00 | 0.12 | 2.47 | 0.95 |
| meet+phoenix | all | 126 | 24.26 | 96.69 | 152.08 | 39.39 | 1.59 | 1.73 | 33.66 | 0.05 | 2.93 | 15.95 | 0.70 |
| meet+phoenix | target L | 83 | 62.23 | 117.71 | 154.02 | 58.39 | 1.17 | 2.62 | 51.07 | 0.08 | 4.31 | 22.80 | 0.67 |
| meet+phoenix | target M | 7 | 5.83 | 10.41 | 10.42 | 6.21 | 4.96 | 0.01 | 0.24 | 0.01 | 0.99 | 4.54 | 0.36 |
| meet+phoenix | target S | 36 | 0.09 | 2.84 | 23.57 | 2.02 | 1.90 | 0.00 | 0.00 | 0.00 | 0.12 | 2.39 | 0.95 |

## 2. Traffic (GiB over the workload)

| path | GPU | NVML rx | NVML tx | wake (weights) | sleep (weights) | KV offload load | KV offload store |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 1832.5 | 1859.9 | 1467.7 | 1399.4 | 190.6 | 70.5 |
| dram+dram | 7 | 648.3 | 552.5 | 416.4 | 348.1 | 167.1 | 74.0 |
| dram+dram | NVMe (both members) | read 0.0 | write 0.0 | busy 0 s | | | |
| dram+phoenix | 6 | 1852.7 | 1845.9 | 1467.7 | 1399.4 | 197.5 | 0.0 |
| dram+phoenix | 7 | 688.5 | 528.2 | 416.4 | 348.1 | 195.6 | 0.0 |
| dram+phoenix | NVMe (both members) | read 393.0 | write 140.6 | busy 47 s | | | |
| dram+ssd | 6 | 1588.4 | 1609.7 | 1274.8 | 1206.5 | 159.9 | 0.0 |
| dram+ssd | 7 | 675.1 | 549.1 | 416.4 | 348.1 | 195.8 | 0.0 |
| dram+ssd | NVMe (both members) | read 355.7 | write 140.0 | busy 47 s | | | |
| meet+phoenix | 6 | 1603.3 | 1590.8 | 1274.8 | 1206.5 | 164.5 | 70.6 |
| meet+phoenix | 7 | 652.4 | 539.2 | 416.4 | 348.1 | 171.1 | 73.5 |
| meet+phoenix | NVMe (both members) | read 367.4 | write 0.0 | busy 31 s | | | |

## 3. Contention (both GPUs moving data at once)

| path | measure | busy GPU 6 / 7 (s) | both (s) | share of 6 / 7 busy time |
|---|---|---|---|---|
| dram+dram | DRAM | 60.6 / 20.5 | 4.9 | 8.1% / 24.0% |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% |
| dram+dram | link_rx_over_2GBs | 32.8 / 12.4 | 1.7 |  |
| dram+phoenix | DRAM | 55.8 / 16.1 | 4.5 | 8.0% / 27.6% |
| dram+phoenix | SSD | 188.7 / 208.3 | 76.6 | 40.6% / 36.8% |
| dram+phoenix | link_rx_over_2GBs | 45.7 / 26.0 | 3.2 |  |
| dram+ssd | DRAM | 48.6 / 16.1 | 5.9 | 12.1% / 36.7% |
| dram+ssd | SSD | 147.2 / 190.2 | 40.3 | 27.3% / 21.2% |
| dram+ssd | link_rx_over_2GBs | 38.3 / 26.4 | 1.6 |  |
| meet+phoenix | DRAM | 53.0 / 20.9 | 6.5 | 12.2% / 31.0% |
| meet+phoenix | SSD | 23.7 / 8.2 | 1.6 | 6.5% / 18.9% |
| meet+phoenix | link_rx_over_2GBs | 28.4 / 12.4 | 1.7 |  |

## 4. GPU stall (swap wait + frozen)

| path | GPU | wakes | stall (s) | share of workload | contention extra (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 28 | 123.2 | 9.6% | 0.8 | 0.06% | 0.7% |
| dram+dram | 7 | 7 | 37.7 | 2.9% | 0.8 | 0.06% | 2.0% |
| dram+phoenix | 6 | 28 | 118.3 | 9.6% | 2.9 | 0.23% | 2.4% |
| dram+phoenix | 7 | 7 | 38.9 | 3.2% | 6.0 | 0.49% | 15.5% |
| dram+ssd | 6 | 24 | 108.8 | 8.3% | 0.8 | 0.06% | 0.7% |
| dram+ssd | 7 | 7 | 42.6 | 3.2% | 0.8 | 0.06% | 1.9% |
| meet+phoenix | 6 | 24 | 110.4 | 8.1% | 1.5 | 0.11% | 1.4% |
| meet+phoenix | 7 | 7 | 41.5 | 3.1% | 1.2 | 0.09% | 3.0% |
