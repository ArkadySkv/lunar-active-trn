# Artifact Provenance & Zero-Confound Reproducibility Manifest
Generated: 2026-12-29 15:44:43 UTC

## Canonical Result Archives (SHA-256 Verified)

| Archive | Generating Script | SHA-256 Digest |
|---|---|---|
| results/exp8_ablation.json | scripts/debug_and_finalize_sota.py | `dfcef01b52ae2b8842e09a71f182bfb7daaeca7c6fe413861e3d70b05442d88b` |
| results/exp9_latency.json | scripts/exp9_gpu_benchmark.py (inline manifest) | `10341595a4135b367e4387c6ff8a485600145381eac82e41779d228e978916dc` |
| results/exp10_500mc.json | scripts/debug_and_finalize_sota.py | `37400556a647c3e484666dfb8df6d2d8161cd957abb08e7d61d149f5874d6660` |

| `results/exp11_full6dof_vision.json` | `scripts/exp11_full6dof_image_pipeline.py` | `fef5d516225e09eb46f609f85103358aae4fe15d70592ac3a1a261dd92e3f3dd` |

## Zero-Confound Experimental Protocol Invariants

1. **Identical Integration Step:** $\Delta t = 0.05\,\text{s}$ ($20\,\text{Hz}$) across all baselines and proposed architectures.
2. **Identical Sensor Noise:** Plume-corrupted altimeter $\sigma_h(h) = 0.025 + 1.5\,d(h)\,\text{m}$ applied uniformly to all architectures.
3. **Zero Ground-Truth Velocity Leakage:** No state reset to `vel_true` upon triad acquisition; 3D velocity is estimated strictly from observations.
4. **Identical Navigation Window:** 3D RMSE evaluated across every simulation step from $t = 0\,\text{s}$ to touchdown.
5. **Textbook Cone Solver Baseline:** 30-node Lossless Convexification (LCvx) solved via CLARABEL primal-dual interior-point cone solver with coupled log-mass dynamics and deep-throttle/coast capability ($T_{\min} = 0\,\text{N}$).
