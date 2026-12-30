# Sub-Microsecond Projective–Tropical Crater Navigation, Variational Plume Gating, and 3D HJB Hover-Slam for Autonomous Lunar Landing

[![DOI][[https://doi.org](https://zenodo.org/records/25781174)] 
[![License: MIT](https://shields.io)](LICENSE)

## Overview
This repository provides the mathematical formulation, zero-confound 6-DOF powered-descent simulation suite, register-resident C++/CUDA flight kernel (`csrc/lunar_trn_hjb_kernel.cu`), and SHA-256 provenance records (`PROVENANCE.md`) for autonomous pinpoint lunar landing without external GNSS.

All comparative baselines share strict zero-confound experimental invariants (Δ t = 0.05 s, identical plume-corrupted altimeter noise \(\sigma_h(h) = 0.025 + 1.5\,\tau_{\mathrm{dust}}(h)\,\text{m}\), zero ground-truth velocity leakage, and full-trajectory 3D RMSE from t = 0 s).

---

### 1. Perturbed Monte Carlo SOTA Benchmark (N = 500 Missions, `results/exp10_500mc.json`)

| Navigation & Guidance Architecture | Mean Miss | P₉₉ Miss | Max Miss | Mean \(\vert{}V_z\vert{}\) | Fuel (kg) | Nav RMSE | Safe Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *1. 6-DOF EKF (6× 6 Cov) + Apollo ZEM/ZEV* | *0.45 m* | *1.21 m* | *1.53 m* | *19.46 m/s* | *30.8* | *0.86 m* | *0.0%* |
| *2. 6-DOF EKF (6× 6 Cov) + 30-Node Clarabel LCvx* | *9.72 m* | *29.09 m* | *34.42 m* | *4.39 m/s* | *103.5* | *0.30 m* | *7.4%* |
| *3. Ours-Nav (Active-TRN) + 30-Node Clarabel LCvx* | *10.48 m* | *30.02 m* | *33.01 m* | *5.89 m/s* | *110.1* | *0.03 m* | *2.8%* |
| **4. Ours-Full (Active-TRN + 3D HJB Flare)** | **1.14 m** | **3.45 m** | **4.92 m** | **0.39 m/s** | **43.1** | **0.13 m** | **100.0%** |

### 2. Eight-Stage Evolutionary Ablation (N = 25 Nominal Missions, `results/exp8_ablation.json`)

| Architecture Stage | Mean Miss (m) | Touchdown \(\vert{}V_z\vert{}\) (m/s) | Fuel (kg) | Nav RMSE (m) | Safe Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| App. 1: Blind IMU + Continuous ZEM/ZEV | 299.30 | 21.51 | 31.2 | 270.53 | 0.0% |
| App. 2: 6-DOF EKF + Apollo ZEM/ZEV | 0.49 | 19.47 | 30.7 | 1.29 | 0.0% |
| App. 3: Frame-by-Frame \(\mathrm{PGL}(3)\) TRN + ZEM/ZEV | 0.75 | 21.74 | 34.1 | 4.06 | 0.0% |
| App. 4: Joint 3-Crater Rim (No Plume Gate) | 1.23 | 20.10 | 30.7 | 0.24 | 0.0% |
| App. 6: Active Inference Plume Gate + ZEM/ZEV | 0.37 | 18.38 | 30.7 | 0.04 | 0.0% |
| App. 7: Pontryagin *Bang-Coast-Bang* + HJB (No Flare) | 0.57 | 2.42 | 38.1 | 0.06 | 0.0% |
| **App. 8 (Ours): Active-TRN + 3D HJB Hover-Slam Flare** | **1.23** | **0.40** | **42.8** | **0.14** | **100.0%** |

### 3. Single-Lander Latency (B = 1) & Register-Resident C++/CUDA Kernel (`results/exp9_latency.json`)
- **Single Flight Processor (B = 1):** Analytical HJB guidance executes in sub-microsecond time (**`0.44 µs`**), and the complete perception-to-thrust loop runs in **`0.238 ms`** (`0.212 ms` zig-zag conic fitting, `0.026 ms` \(\mathrm{PGL}(3)\) invariants, `0.44 µs` HJB guidance) — **210× real-time margin** inside a 20 Hz (50 ms) avionics budget.
- **Parallel Batch Reachability (B = 4,096 trajectories):** Register-resident CUDA kernel (`nvcc -O3 --use_fast_math`) executes in **`0.0226 ms`** (**`0.006 µs / lander`**) with **`1.2e-5 m`** FP32–FP64 position equivalence.

### 4. Full 6-DOF Rigid-Body Euler Dynamics & 1280× 1024 Image Sobel Pipeline (N = 50, `results/exp11_full6dof_vision.json`)
- **Closed-Loop 6-DOF Rotational Physics:** Rigid-body Euler dynamics (\(\mathbf{J} = \mathrm{diag}(850, 850, 620)\,\text{kg}\cdot\text{m}^2\)) with 3.5 cm CG thrust-vector offset (224 N⋅m disturbance torque) stabilized by an \(\mathrm{SO}(3)\) PID controller at **0.175° mean attitude tracking error**.
- **Pixel-Level Image Front-End:** On-the-fly 1280× 1024 shaded lunar frame rendering, subpixel 3× 3 Sobel rim-crest extraction, and multi-scale WAC → NAC crater handover at h = 300 m achieving **100.0% safe landings** (`2.09 m` mean miss, `4.79 m` max miss, `0.38 m/s` touchdown speed, `43.4 kg` propellant).

---

## Repository Structure
```text
├── csrc/lunar_trn_hjb_kernel.cu                 # Register-resident C++/CUDA flight kernel
├── notebooks/01_zero_confound_sota_verification.ipynb  # Canonical verification notebook
├── paper/
│   ├── main.tex                                 # IEEE conference manuscript
│   └── fig1..fig6.{pdf,png}                     # Publication-grade figures
├── results/
│   ├── exp8_ablation.json                       # Canonical N=25 evolutionary ablation archive
│   ├── exp9_latency.json                        # Single-lander (B=1) & CUDA batch (B=4096) latency
│   ├── exp10_500mc.json                         # Canonical N=500 SOTA & 30-node CLARABEL LCvx archive
│   └── exp11_full6dof_vision.json               # Canonical N=50 Full 6-DOF Euler + 1280x1024 Sobel archive
├── scripts/                                     # Zero-confound simulation & benchmark scripts
├── CITATION.cff                                 # Citation metadata for Zenodo / GitHub
└── PROVENANCE.md                                # SHA-256 checksums & protocol invariants
```

## Installation & Reproducibility
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run all zero-confound canonical benchmarks (N=25 ablation, B=1/B=4096 latency, N=500 SOTA)
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 scripts/run_canonical_benchmarks.py

# 3. Run N=50 Full 6-DOF Rigid-Body Euler + 1280x1024 Sobel Vision Stress-Test
RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 scripts/exp11_full6dof_image_pipeline.py
```

## Data Provenance
Crater catalogs are derived from the open-access **NASA LRO LROC / JAXA Kaguya** lunar crater dataset (`data/lunar_trn/post-processed_test_craters.npy`). Cryptographic digests of all result archives are recorded in [`PROVENANCE.md`](PROVENANCE.md).
