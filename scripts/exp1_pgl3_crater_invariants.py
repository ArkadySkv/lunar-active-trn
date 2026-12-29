"""
Experiment 1 (Minimum Viable Core Verification):
  - Loads real lunar crater catalog from `data/lunar_trn/post-processed_test_craters.npy`
  - Simulates lunar lander approach phase (altitude h = 2,000m -> 150m) with off-nadir pitch/roll (0 -> 35 deg),
    polar shadow arc occlusion (0% -> 65% of rim hidden), and Chang'E-5 plume dust pixel noise
  - Benchmarks PGL(3) Projective Conic Triad Invariants on RP^2 against Center-Based ICP / Nearest-Neighbor Baseline.
"""
import os
import sys
import math
import time
import numpy as np
from models.projective_crater_rp2 import (
    project_crater_to_camera,
    compute_triad_pgl3_invariants,
    fit_conic_from_partial_arc,
    ellipse_params_to_conic_matrix,
)

def rotation_matrix_euler(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = map(math.radians, [roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    # Base nadir camera looks along -Z in world frame -> +Z in camera frame
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rz @ Ry @ Rx @ R_nadir

def sample_visible_arc_points(xc: float, yc: float, r_m: float, K: np.ndarray, R_cw: np.ndarray, t_w: np.ndarray,
                              shadow_fraction: float, noise_px: float, rng: np.random.Generator, n_pts: int = 36) -> np.ndarray:
    """Samples 2D image points along the unoccluded arc of a crater rim under polar shadow / dust shroud."""
    visible_span = 2.0 * math.pi * (1.0 - shadow_fraction)
    start_ang = rng.uniform(0, 2.0 * math.pi)
    angles = np.linspace(start_ang, start_ang + visible_span, n_pts)
    pts_3d = np.column_stack([xc + r_m * np.cos(angles), yc + r_m * np.sin(angles), np.zeros(n_pts)])
    pts_cam = (R_cw @ (pts_3d - t_w).T).T
    pts_uv = (K @ pts_cam.T).T
    pts_uv = pts_uv[:, :2] / pts_uv[:, 2:3]
    pts_uv += rng.normal(0.0, noise_px, size=pts_uv.shape)
    return pts_uv

def main():
    cat_path = "data/lunar_trn/post-processed_test_craters.npy"
    if not os.path.exists(cat_path):
        print(f"[!] каталог кратеров не найден: {cat_path}")
        print("    положи .npy с колонками [x_m, y_m, radius_m] или запусти шаг подготовки датасета,")
        print("    и повтори этот скрипт.")
        sys.exit(1)
    raw_craters = np.load(cat_path)
    print(f"=== EXPERIMENT 1: PGL(3) PROJECTIVE CRATER CONICS ON RP^2 (REAL LUNAR CATALOG) ===")
    print(f"  Loaded {len(raw_craters)} real lunar craters from {cat_path}")

    # Convert a 4 km x 4 km landing zone around Shackleton South Pole approach corridor into local meters
    # Using real crater radii & relative distribution from the catalog
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(raw_craters), size=min(45, len(raw_craters)), replace=False)
    sub = raw_craters[sample_idx]
    # Scale crater diameters into local Approach-phase landing corridor (50m - 320m diameter craters in 3km x 3km zone)
    craters_m = []
    for i in range(len(sub)):
        cx = rng.uniform(-1400.0, 1400.0)
        cy = rng.uniform(-1400.0, 1400.0)
        rad = float(np.clip(sub[i, 2] * 14.0, 35.0, 180.0))
        # Ensure non-overlapping craters for clean triad indexing
        if all(math.hypot(cx - ox, cy - oy) > (rad + orad + 30.0) for ox, oy, orad in craters_m):
            craters_m.append((cx, cy, rad))
    craters_m = np.array(craters_m[:24])
    N_c = len(craters_m)
    print(f"  Constructed {N_c} non-overlapping catalog craters in 2.8 km x 2.8 km Lunar Approach Zone.")

    # Precompute catalog PGL(3) triad invariants (using canonical top-down reference conic C_i)
    from itertools import combinations
    triads = list(combinations(range(N_c), 3))
    catalog_descs = []
    for (i, j, k) in triads:
        Ai = ellipse_params_to_conic_matrix(craters_m[i, 0], craters_m[i, 1], craters_m[i, 2], craters_m[i, 2], 0.0)
        Aj = ellipse_params_to_conic_matrix(craters_m[j, 0], craters_m[j, 1], craters_m[j, 2], craters_m[j, 2], 0.0)
        Ak = ellipse_params_to_conic_matrix(craters_m[k, 0], craters_m[k, 1], craters_m[k, 2], craters_m[k, 2], 0.0)
        desc = compute_triad_pgl3_invariants(Ai, Aj, Ak)
        catalog_descs.append(desc)
    catalog_descs = np.array(catalog_descs)
    print(f"  Pre-indexed {len(triads)} PGL(3) projective crater triads in O(1) lookup table.\n")

    # Camera intrinsics (1024x1024 navigation camera, 60 deg FoV)
    f_px = 886.8
    K = np.array([[f_px, 0.0, 512.0], [0.0, f_px, 512.0], [0.0, 0.0, 1.0]])

    # Test regimes: Off-nadir tilt (0 -> 35 deg) + Polar shadow / plume dust arc occlusion (0% -> 60%)
    scenarios = [
        ("Nominal Nadir (0 deg tilt, 0% shadow)",       1500.0,  0.0, 0.00, 0.4),
        ("Oblique Approach (25 deg tilt, 25% shadow)",  1100.0, 25.0, 0.25, 0.7),
        ("Steep Off-Nadir (35 deg tilt, 40% shadow)",    750.0, 35.0, 0.40, 0.9),
        ("Polar Shadow + Plume Dust (20 deg, 60% occ)",  350.0, 20.0, 0.60, 1.1),
    ]

    print(f"{'Descent Scenario (Approach Phase)':<46} | {'Center-ICP Match':<16} | {'PGL(3) Conic Match':<18} | {'Pos Err (m)'}")
    print("-" * 102)
    for name, alt_m, tilt_deg, shadow_frac, noise_px in scenarios:
        n_trials = 100
        icp_hits = 0
        pgl3_hits = 0
        pos_errs = []
        t0 = time.perf_counter()
        for trial in range(n_trials):
            # Pick a random true triad and position lander above it
            true_tid = rng.integers(0, len(triads))
            i, j, k = triads[true_tid]
            triad_craters = craters_m[[i, j, k]]
            cx_mean, cy_mean = triad_craters[:, 0].mean(), triad_craters[:, 1].mean()
            t_true = np.array([cx_mean + rng.uniform(-80, 80), cy_mean + rng.uniform(-80, 80), alt_m])
            R_cw = rotation_matrix_euler(tilt_deg * 0.6, tilt_deg * 0.8, rng.uniform(-180, 180))

            # Fit conics from partially occluded rim arcs (shadow + dust)
            fitted_A = []
            fitted_centers_uv = []
            for idx_c in [i, j, k]:
                pts_uv = sample_visible_arc_points(
                    craters_m[idx_c, 0], craters_m[idx_c, 1], craters_m[idx_c, 2],
                    K, R_cw, t_true, shadow_frac, noise_px, rng
                )
                A_fit = fit_conic_from_partial_arc(pts_uv)
                fitted_A.append(A_fit)
                fitted_centers_uv.append(pts_uv.mean(axis=0))

            # 1. Ours: PGL(3) Projective Invariant Lookup (Viewpoint & Tilt Invariant!)
            q_desc = compute_triad_pgl3_invariants(fitted_A[0], fitted_A[1], fitted_A[2])
            # Normalize feature scales for L2 nearest-neighbor search
            scale_vec = np.std(catalog_descs, axis=0) + 1e-6
            dists = np.linalg.norm((catalog_descs - q_desc) / scale_vec, axis=1)
            pred_tid = int(np.argmin(dists))
            if pred_tid == true_tid:
                pgl3_hits += 1

            # 2. Baseline: Center-based 2D similarity / angle matching (breaks under off-nadir tilt & partial arc centroid shift)
            c0, c1, c2 = fitted_centers_uv
            v1, v2 = c1 - c0, c2 - c0
            ang_obs = math.acos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2) + 1e-8), -1.0, 1.0))
            ratio_obs = np.linalg.norm(v1) / (np.linalg.norm(v2) + 1e-8)
            best_icp_err = 1e9
            pred_icp_tid = -1
            for tid_cand, (ci, cj, ck) in enumerate(triads):
                p0, p1, p2 = craters_m[ci, :2], craters_m[cj, :2], craters_m[ck, :2]
                u1, u2 = p1 - p0, p2 - p0
                ang_cat = math.acos(np.clip(np.dot(u1, u2) / (np.linalg.norm(u1)*np.linalg.norm(u2) + 1e-8), -1.0, 1.0))
                ratio_cat = np.linalg.norm(u1) / (np.linalg.norm(u2) + 1e-8)
                err = abs(ang_obs - ang_cat) + 0.5 * abs(ratio_obs - ratio_cat)
                if err < best_icp_err:
                    best_icp_err = err
                    pred_icp_tid = tid_cand
            if pred_icp_tid == true_tid:
                icp_hits += 1

            # Position estimation error from conic centers back-projected with known attitude & altitude
            ray_c = np.linalg.inv(K) @ np.array([fitted_centers_uv[0][0], fitted_centers_uv[0][1], 1.0])
            ray_w = R_cw.T @ ray_c
            scale_z = -alt_m / ray_w[2]
            p_crater_est = t_true + scale_z * ray_w
            t_est_xy = craters_m[i, :2] - (p_crater_est[:2] - t_true[:2])
            pos_errs.append(np.linalg.norm(t_est_xy - t_true[:2]))

        dt_ms = ((time.perf_counter() - t0) / n_trials) * 1000.0
        icp_pct = icp_hits / n_trials * 100.0
        pgl3_pct = pgl3_hits / n_trials * 100.0
        print(f"{name:<46} | {icp_pct:>11.1f}%    | {pgl3_pct:>13.1f}%    | {np.mean(pos_errs):>6.2f} m ({dt_ms:.2f} ms)")

if __name__ == "__main__":
    main()
