# Sub-Microsecond Projective–Tropical Crater Navigation, Variational Plume Gating, and 3D HJB Hover-Slam for Autonomous Lunar Landing

**Author:** Arkadii O. Skvortsov  
**Date:** December 29, 2026

## Overview
This repository provides the complete mathematical formulation, 6-DOF powered-descent simulator, register-resident C++/CUDA flight kernel, and reproducible verification notebook for autonomous pinpoint lunar landing without GNSS.

### Key Results (25 Monte Carlo Missions from 2,000 m, 35° Tilt, 40% Polar Shadow, $h < 35\text{ m}$ Dust Plume)

| Architecture | Landing Miss (m) | Touchdown $V_z$ (m/s) | Propellant (kg) | Nav Error (m) |
| :--- | :---: | :---: | :---: | :---: |
| *Industry Baseline (6-DOF EKF + Crater TRN + Apollo ZEM/ZEV)* | *0.46* | *19.29 (Crash)* | *30.7 (Crash)* | *0.88* |
| Approach 1: Blind IMU + Continuous ZEM/ZEV | 296.64 | 24.09 | 30.0 (Crash) | 271.06 |
| Approach 3: Frame-by-Frame $\mathrm{PGL}(3)$ TRN + ZEM/ZEV | 3.26 | 18.82 | 31.1 (Crash) | 3.42 |
| Approach 6: Active Inference Plume Gate + Cont. ZEM/ZEV | 0.33 | 18.41 | 30.7 (Crash) | 0.05 |
| Approach 7: Pontryagin *Bang-Coast-Bang* + HJB (No Flare) | 0.66 | 1.38 | 39.6 (Hard) | 0.07 |
| **Approach 8 (Ours): Active-TRN + 3D HJB Hover-Slam Flare** | **0.68** | **0.32** | **41.1 (Soft)** | **0.10** |

### Fused C++/CUDA Flight Kernel (`csrc/lunar_trn_hjb_kernel.cu`)
- **Batch Latency ($B = 4{,}096$ parallel spacecraft):** `0.0846 ms` (`0.021 µs / lander`) vs. `1608.47 ms` in CPU/NumPy (**19,022.2× speedup**)
- **Large-Batch Scaling ($B = 16{,}384$):** **35,728× speedup** (`0.1801 ms`)
- **Numerical Equivalence (FP32 vs. FP64):** `1.2e-5 m` maximum position discrepancy

## Quickstart & Reproducibility
```bash
# 1. Compile register-resident C++/CUDA flight kernel
nvcc -O3 --use_fast_math --shared -Xcompiler -fPIC csrc/lunar_trn_hjb_kernel.cu -o csrc/lunar_trn_hjb_kernel.so

# 2. Run 25-Mission Monte Carlo Champion vs. Baselines (Experiment 8)
PYTHONPATH=. python3 scripts/exp8_tsiolkovsky_hjb_champion.py

# 3. Run Industry 6-DOF EKF Baseline & 8-Approach Evolutionary Ablation
PYTHONPATH=. python3 scripts/run_industry_ekf_baseline.py
PYTHONPATH=. python3 scripts/exp1_to_exp8_ablation.py

# 4. Run C++/CUDA Flight Kernel Hardware Benchmark (Experiment 9)
PYTHONPATH=. python3 scripts/exp9_cuda_flight_benchmark.py
```

## Data Provenance
Crater catalogs are sampled from the open-access **NASA LRO LROC / JAXA Kaguya** lunar crater dataset (`118 m/pixel`, `data/lunar_trn/post-processed_test_craters.npy`).
