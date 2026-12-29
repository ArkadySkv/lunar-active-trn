# Sub-Microsecond Projective–Tropical Crater Navigation, Variational Plume Gating, and 3D HJB Hover-Slam for Autonomous Lunar Landing

[![DOI][[https://doi.org](https://zenodo.org/records/25741229)]
[![License: MIT](https://shields.io)](LICENSE)

**Author:** Arkadii O. Skvortsov  
**Preprint (Zenodo):** [https://doi.org](https://doi.org)

## Overview
This repository provides the mathematical formulation, 6-DOF powered-descent simulator, register-resident C++/CUDA flight kernel (`csrc/lunar_trn_hjb_kernel.cu`), and reproducible verification suite for autonomous pinpoint lunar landing without external GNSS.

### Large-Scale Monte Carlo Benchmark ($N = 500$ Missions from 2,000 m, 35° Tilt, 40% Shadow, $h < 35\text{ m}$ Plume Blinding)

| Architecture | Mean Miss (m) | P99 Miss (m) | Touchdown $V_z$ (m/s) | Propellant (kg) | Nav Error (m) | Safe Landing Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Industry Baseline 1: 6-DOF EKF + Crater TRN + Apollo ZEM/ZEV* | *1.04* | *2.83* | *21.34 (Crash)* | *34.4* | *5.21* | *0.0%* |
| *Modern SOTA Baseline 2: True SOCP Lossless Convexification (LCvx)* | *16.96* | *65.66* | *2.81 (Hard)* | *127.5* | *21.24* | *0.8%* |
| **Approach 8 (Ours): Active-TRN + 3D HJB Hover-Slam Flare** | **0.90** | **3.55** | **0.37 (Soft)** | **40.8** | **0.11** | **99.2%** |

### Evolutionary Ablation ($N = 25$ Nominal Missions)

| Milestone | Landing Miss (m) | Touchdown $V_z$ (m/s) | Fuel Burned (kg) | Nav Error (m) |
| :--- | :---: | :---: | :---: | :---: |
| Approach 1: Blind IMU Dead-Reckoning + Continuous ZEM/ZEV | 296.64 | 24.09 | 30.0 (Crash) | 271.06 |
| Approach 3: Frame-by-Frame $\mathrm{PGL}(3)$ TRN + ZEM/ZEV | 3.26 | 18.82 | 31.1 (Crash) | 3.42 |
| Approach 6: Active Inference Plume Gate + Cont. ZEM/ZEV | 0.33 | 18.41 | 30.7 (Crash) | 0.05 |
| Approach 7: Pontryagin *Bang-Coast-Bang* + HJB (No Flare) | 0.66 | 1.38 | 39.6 (Hard) | 0.07 |
| **Approach 8 (Ours): Active-TRN + 3D HJB Hover-Slam Flare** | **0.68** | **0.32** | **41.1 (Soft)** | **0.10** |

### Hardware Acceleration (`csrc/lunar_trn_hjb_kernel.cu`)
- **Target Hardware:** NVIDIA CUDA GPU (`nvcc -O3 --use_fast_math`)
- **Batch Latency ($B = 4{,}096$ parallel spacecraft):** `0.0846 ms` (`0.021 µs / lander`) vs. `1608.47 ms` in CPU/NumPy (**19,022.2× speedup**)
- **Large-Batch Scaling ($B = 16{,}384$):** **35,728× speedup** (`0.1801 ms`)
- **Numerical Equivalence (FP32 vs. FP64):** `1.2e-5 m` maximum position discrepancy

## Installation & Reproducibility
```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Compile register-resident C++/CUDA flight kernel
nvcc -O3 --use_fast_math --shared -Xcompiler -fPIC csrc/lunar_trn_hjb_kernel.cu -o csrc/lunar_trn_hjb_kernel.so

# 3. Run N=500 Monte Carlo Benchmark (Ours vs. 6-DOF EKF vs. True SOCP LCvx)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 scripts/exp10_sota_500mc_lcvx.py

# 4. Run 8-Approach Evolutionary Ablation & C++/CUDA Hardware Benchmark
PYTHONPATH=. python3 scripts/exp1_to_exp8_ablation.py
PYTHONPATH=. python3 scripts/exp9_cuda_flight_benchmark.py
```

## Data Provenance & Scope
Crater catalogs are sampled from the open-access **NASA LRO LROC / JAXA Kaguya** lunar crater dataset (`118 m/pixel`, `data/lunar_trn/post-processed_test_craters.npy`). All experiments evaluate closed-loop 6-DOF physics without proprietary flight telemetry; hardware-in-the-loop optical testbed validation is planned for Version 2.0.
