# AgentX replay: TTFT, DRAM/SSD contention, GPU stall

Runs: `agentx_g67_dram+dram` (dram+dram, 171/171 ok, 2912 s), `agentx_g67_dram+phoenix` (dram+phoenix, 167/167 ok, 2870 s), `agentx_g67_dram+ssd` (dram+ssd, 163/163 ok, 1983 s), `agentx_g67_meet+phoenix` (meet+phoenix, 171/171 ok, 2911 s), `agentx_g67_split+phoenix_f0.20` (split+phoenix, 167/167 ok, 2905 s)

## 1. TTFT (s)

| config | group | n | p50 | p90 | p99 | mean | mean swap wait |
|---|---|---|---|---|---|---|---|
| dram+dram | all | 171 | 42.99 | 78.24 | 111.22 | 43.03 | 2.55 |
| dram+dram | warm | 150 | 50.12 | 79.34 | 112.16 | 44.57 | 2.47 |
| dram+dram | cold (waited for a wake) | 63 | 12.01 | 77.37 | 117.09 | 30.91 | 6.91 |
| dram+dram | no swap wait | 108 | 53.89 | 78.20 | 98.88 | 50.09 | 0.00 |
| dram+dram | target L | 135 | 54.56 | 81.19 | 112.83 | 51.95 | 0.73 |
| dram+dram | target M | 4 | 10.98 | 12.33 | 12.75 | 11.14 | 10.82 |
| dram+dram | target S | 32 | 9.59 | 12.14 | 13.61 | 9.38 | 9.19 |
| dram+phoenix | all | 167 | 44.07 | 78.51 | 126.72 | 43.76 | 2.63 |
| dram+phoenix | warm | 147 | 48.01 | 80.30 | 136.22 | 45.43 | 2.71 |
| dram+phoenix | cold (waited for a wake) | 54 | 11.82 | 57.12 | 103.34 | 23.99 | 8.15 |
| dram+phoenix | no swap wait | 113 | 54.26 | 82.34 | 151.02 | 53.20 | 0.00 |
| dram+phoenix | target L | 131 | 53.99 | 82.74 | 143.82 | 52.91 | 0.54 |
| dram+phoenix | target M | 4 | 11.30 | 11.78 | 11.79 | 10.77 | 10.46 |
| dram+phoenix | target S | 32 | 10.72 | 12.90 | 15.00 | 10.40 | 10.22 |
| dram+ssd | all | 163 | 42.32 | 83.40 | 126.83 | 45.59 | 2.95 |
| dram+ssd | warm | 143 | 46.32 | 83.26 | 128.70 | 46.77 | 3.05 |
| dram+ssd | cold (waited for a wake) | 56 | 14.33 | 76.05 | 137.41 | 32.87 | 8.60 |
| dram+ssd | no swap wait | 107 | 54.21 | 84.26 | 116.35 | 52.24 | 0.00 |
| dram+ssd | target L | 129 | 54.93 | 86.09 | 130.01 | 54.32 | 0.51 |
| dram+ssd | target M | 4 | 13.39 | 13.88 | 13.89 | 12.51 | 12.20 |
| dram+ssd | target S | 30 | 13.12 | 15.45 | 16.92 | 12.43 | 12.24 |
| meet+phoenix | all | 171 | 42.30 | 75.96 | 110.52 | 42.26 | 2.34 |
| meet+phoenix | warm | 150 | 48.22 | 76.62 | 114.41 | 43.40 | 2.27 |
| meet+phoenix | cold (waited for a wake) | 62 | 11.25 | 66.51 | 76.77 | 26.42 | 6.44 |
| meet+phoenix | no swap wait | 109 | 54.84 | 80.66 | 122.00 | 51.26 | 0.00 |
| meet+phoenix | target L | 135 | 54.43 | 76.91 | 117.19 | 51.03 | 0.52 |
| meet+phoenix | target M | 4 | 11.04 | 12.27 | 12.65 | 11.14 | 10.83 |
| meet+phoenix | target S | 32 | 9.30 | 11.52 | 12.43 | 9.14 | 8.96 |
| split+phoenix | all | 167 | 43.91 | 79.01 | 118.91 | 43.74 | 2.77 |
| split+phoenix | warm | 146 | 46.25 | 81.57 | 119.06 | 45.35 | 2.82 |
| split+phoenix | cold (waited for a wake) | 66 | 12.54 | 89.18 | 122.45 | 34.97 | 7.01 |
| split+phoenix | no swap wait | 101 | 52.46 | 77.92 | 97.18 | 49.48 | 0.00 |
| split+phoenix | target L | 131 | 53.67 | 89.03 | 119.17 | 53.07 | 0.89 |
| split+phoenix | target M | 4 | 11.05 | 11.14 | 11.15 | 10.63 | 10.32 |
| split+phoenix | target S | 32 | 10.04 | 12.46 | 14.07 | 9.71 | 9.52 |

## 2. Contention (both GPUs moving data on the same tier)

| config | tier | busy GPU a / b (s) | both busy (s) | share of a / b busy time | solo wake rate (GiB/s, n) | contended wake rate (GiB/s, n) |
|---|---|---|---|---|---|---|
| dram+dram | DRAM | 22.6 / 132.9 | 0.3 | 1.5% / 0.3% | 53.7 (76) | - (0) |
| dram+dram | SSD | 0.0 / 0.0 | 0.0 | -% / -% | - (0) | - (0) |
| dram+dram | DRAM x SSD (cross) | | 0.0 | | | |
| dram+phoenix | DRAM | 15.7 / 115.0 | 0.0 | 0.0% / 0.0% | 41.5 (77) | - (0) |
| dram+phoenix | SSD | 17.6 / 159.9 | 0.0 | 0.0% / 0.0% | 13.0 (77) | - (0) |
| dram+phoenix | DRAM x SSD (cross) | | 0.0 | | | |
| dram+ssd | DRAM | 13.3 / 78.8 | 0.0 | 0.0% / 0.0% | 53.7 (67) | - (0) |
| dram+ssd | SSD | 29.5 / 204.4 | 0.0 | 0.0% / 0.0% | 8.1 (67) | - (0) |
| dram+ssd | DRAM x SSD (cross) | | 0.0 | | | |
| meet+phoenix | DRAM | 22.5 / 132.6 | 0.4 | 1.8% / 0.3% | 42.1 (76) | - (0) |
| meet+phoenix | SSD | 8.6 / 61.3 | 0.0 | 0.0% / 0.0% | 12.1 (77) | - (0) |
| meet+phoenix | DRAM x SSD (cross) | | 0.4 | | | |
| split+phoenix | DRAM | 17.8 / 124.3 | 0.0 | 0.0% / 0.0% | 43.1 (77) | - (0) |
| split+phoenix | SSD | 15.2 / 129.0 | 0.0 | 0.0% / 0.0% | 13.0 (77) | - (0) |
| split+phoenix | DRAM x SSD (cross) | | 0.0 | | | |

## 3. GPU stall (requests waiting for a swap)

| config | GPU | wakes | stall (s) | stall share of workload | contention extra in stall (s) | share of workload | share of stall |
|---|---|---|---|---|---|---|---|
| dram+dram | 6 | 9 | 50.9 | 1.7% | 0.0 | 0.00% | 0.0% |
| dram+dram | 7 | 68 | 317.0 | 10.9% | 0.0 | 0.00% | 0.0% |
| dram+phoenix | 6 | 9 | 49.5 | 1.7% | 0.0 | 0.00% | 0.0% |
| dram+phoenix | 7 | 68 | 343.8 | 12.0% | 0.0 | 0.00% | 0.0% |
| dram+ssd | 6 | 9 | 53.3 | 2.7% | 0.0 | 0.00% | 0.0% |
| dram+ssd | 7 | 58 | 377.7 | 19.0% | 0.0 | 0.00% | 0.0% |
| meet+phoenix | 6 | 9 | 51.0 | 1.8% | 0.0 | 0.00% | 0.0% |
| meet+phoenix | 7 | 68 | 302.9 | 10.4% | 0.0 | 0.00% | 0.0% |
| split+phoenix | 6 | 9 | 48.9 | 1.7% | 0.0 | 0.00% | 0.0% |
| split+phoenix | 7 | 68 | 332.8 | 11.5% | 0.0 | 0.00% | 0.0% |
