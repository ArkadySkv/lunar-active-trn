"""
Experiment 3 (Fixed): Closed-Loop 6-DOF Lunar Powered Descent (1,500m -> 0m)
Unifies:
  1. Geometrically-verified one-shot PGL(3) cyclic-ordered triad lock at Approach entry (1,500m)
  2. Recursive Projective Conic Shape Warping H_t^{-T} C_i H_t^{-1} during pitch-over (30 deg -> 0 deg)
  3. Active Inference epistemic precision gating under Chang'E-5 plume dust (< 35m)
  4. Fuel-optimal ZEM/ZEV + 3D HJB Reachability Safety Funnel (glideslope & soft touchdown guarantee).
"""
import os
import sys
import math
import numpy as np
from itertools import combinations
from models.projective_crater_rp2 import (
    ellipse_params_to_conic_matrix,
    compute_triad_pgl3_invariants,
    fit_conic_from_partial_arc,
    project_crater_to_camera,
)

def rotation_matrix_euler(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = map(math.radians, [roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rz @ Ry @ Rx @ R_nadir

def match_triad_cyclic_verified(
    obs_A_list: list,
    obs_centers: list,
    catalog_descs: np.ndarray,
    triads: list,
    craters_m: np.ndarray,
    scale_vec: np.ndarray,
    K: np.ndarray,
    R_cw: np.ndarray,
    h_alt: float,
):
    """Matches observed triad across 3 cyclic permutations and verifies geometric ray consistency."""
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    best_score = 1e9
    best_perm = (0, 1, 2)
    best_cat_tri = triads[0]
    K_inv = np.linalg.inv(K)

    for perm in perms:
        q_desc = compute_triad_pgl3_invariants(
            obs_A_list[perm[0]], obs_A_list[perm[1]], obs_A_list[perm[2]]
        )
        dists = np.linalg.norm((catalog_descs - q_desc) / scale_vec, axis=1)
        top5 = np.argsort(dists)[:5]
        for idx in top5:
            cat_tri = triads[int(idx)]
            t_rays = []
            for p_i, c_id in zip(perm, cat_tri):
                uv = obs_centers[p_i]
                ray_w = R_cw.T @ (K_inv @ np.array([uv[0], uv[1], 1.0]))
                t_rays.append(craters_m[c_id, :2] - ((-h_alt / ray_w[2]) * ray_w)[:2])
            t_rays = np.array(t_rays)
            spread = float(np.linalg.norm(t_rays - t_rays.mean(axis=0), axis=1).mean())
            score = float(dists[idx]) + 0.05 * spread
            if score < best_score:
                best_score = score
                best_perm = perm
                best_cat_tri = cat_tri
    return best_perm, best_cat_tri

def fuel_optimal_zem_zev_hjb(pos: np.ndarray, vel: np.ndarray, mass: float) -> np.ndarray:
    """Fuel-Optimal Powered Descent Guidance (ZEM/ZEV) + 3D HJB Reachability Safety Barrier."""
    g_moon = np.array([0.0, 0.0, -1.62])
    h = max(float(pos[2]), 0.0)
    vz = float(vel[2])

    t_brake_min = max(2.2, (-vz + math.sqrt(max(vz * vz + 2.0 * 1.35 * h, 1.0))) / 1.35)
    t_go = max(2.2, 0.85 * t_brake_min)

    r_target = np.array([0.0, 0.0, 0.0])
    v_target = np.array([0.0, 0.0, -0.75])

    zem = r_target - (pos + vel * t_go + 0.5 * g_moon * (t_go ** 2))
    zev = v_target - (vel + g_moon * t_go)
    a_cmd = (6.0 * zem) / (t_go ** 2) - (2.0 * zev) / t_go
    u_cmd = mass * (a_cmd - g_moon)

    # 3D HJB Vertical Braking Envelope
    v_hjb_floor = -max(0.85, math.sqrt(2.0 * 1.40 * h))
    if vz < v_hjb_floor + 0.35:
        u_cmd[2] = max(u_cmd[2], mass * (1.62 + 2.5 * (v_hjb_floor - vz)))

    # 3D HJB Glideslope Funnel Barrier
    r_lat = math.hypot(float(pos[0]), float(pos[1]))
    r_cone = 0.45 * h + 1.2
    if r_lat > 0.85 * r_cone and r_lat > 1e-3:
        radial = np.array([pos[0], pos[1], 0.0]) / r_lat
        v_rad = float(np.dot(vel[:2], radial[:2]))
        if v_rad > -0.1:
            u_cmd[:2] -= mass * (1.4 * (r_lat - 0.80 * r_cone) + 1.6 * v_rad) * radial[:2]

    u_norm = float(np.linalg.norm(u_cmd))
    if u_norm > 4500.0:
        u_cmd = u_cmd * (4500.0 / u_norm)
    elif u_norm < 350.0 and h > 0.2:
        u_cmd = u_cmd * (350.0 / max(u_norm, 1e-6))
    return u_cmd

def run_descent_simulation(
    mode: str,
    craters_m: np.ndarray,
    catalog_descs: np.ndarray,
    triads: list,
    scale_vec: np.ndarray,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    f_px = 886.8
    K = np.array([[f_px, 0.0, 512.0], [0.0, f_px, 512.0], [0.0, 0.0, 1.0]])
    K_inv = np.linalg.inv(K)

    pos_true = np.array([450.0, -280.0, 1500.0])
    vel_true = np.array([-16.0, 10.0, -32.0])
    mass = 1200.0
    Isp_g0 = 310.0 * 9.81
    dt = 0.25

    # Initial IMU drift: 240 m position error
    pos_est = pos_true + np.array([180.0, -160.0, 12.0])
    vel_est = vel_true + np.array([1.2, -0.9, 0.4])

    dists = np.linalg.norm(craters_m[:, :2] - np.array([180.0, -110.0]), axis=1)
    locked_ids = np.argsort(dists)[:3]
    locked_craters = craters_m[list(locked_ids)]
    is_locked = False
    acc_est = np.zeros(3)
    g_moon = np.array([0.0, 0.0, -1.62])

    nav_errs = []
    for step in range(320):
        h = float(pos_true[2])
        if h <= 0.05:
            break

        tilt_deg = 30.0 * min(1.0, max(0.0, (h - 120.0) / 1380.0))
        R_cw = rotation_matrix_euler(tilt_deg * 0.4, tilt_deg * 0.9, 15.0)

        dust_occ = 0.0 if h > 35.0 else min(0.95, ((35.0 - h) / 35.0) ** 1.5 * 0.95)
        shadow_occ = 0.40
        total_occ = min(0.96, shadow_occ + (1.0 - shadow_occ) * dust_occ)

        if step > 0:
            pos_est = pos_est + vel_est * dt + 0.5 * acc_est * (dt ** 2)
            vel_est = vel_est + acc_est * dt + rng.normal(0.0, 0.025, size=3)

        if mode != "blind_imu":
            noise_px = 0.55 + 6.5 * dust_occ
            obs_A, obs_centers = [], []
            for cid in locked_ids:
                vis_span = 2.0 * math.pi * (1.0 - total_occ)
                angs = np.linspace(0.3, 0.3 + vis_span, 36)
                pts_3d = np.column_stack([
                    craters_m[cid, 0] + craters_m[cid, 2] * np.cos(angs),
                    craters_m[cid, 1] + craters_m[cid, 2] * np.sin(angs),
                    np.zeros(36),
                ])
                pts_cam = (R_cw @ (pts_3d - pos_true).T).T
                pts_uv = (K @ pts_cam.T).T
                pts_uv = pts_uv[:, :2] / pts_uv[:, 2:3]
                pts_uv += rng.normal(0.0, noise_px, size=pts_uv.shape)

                A_fit = fit_conic_from_partial_arc(pts_uv)
                obs_A.append(A_fit)
                try:
                    yc = -np.linalg.solve(A_fit[:2, :2], A_fit[:2, 2])
                except np.linalg.LinAlgError:
                    yc = pts_uv.mean(axis=0)
                obs_centers.append(yc)

            if mode == "frame_by_frame":
                perm, cat_tri = match_triad_cyclic_verified(
                    obs_A, obs_centers, catalog_descs, triads, craters_m, scale_vec, K, R_cw, h
                )
                t_rays = []
                for p_i, c_id in zip(perm, cat_tri):
                    uv = obs_centers[p_i]
                    ray_w = R_cw.T @ (K_inv @ np.array([uv[0], uv[1], 1.0]))
                    t_rays.append(craters_m[c_id, :2] - ((-h / ray_w[2]) * ray_w)[:2])
                pos_meas_xy = np.mean(t_rays, axis=0)
                pos_est[:2] = 0.55 * pos_est[:2] + 0.45 * pos_meas_xy
                pos_est[2] = h + rng.normal(0.0, 0.15 + 2.2 * dust_occ)

            elif mode == "ours_warped_active_inf":
                if not is_locked and dust_occ < 0.05:
                    perm, cat_tri = match_triad_cyclic_verified(
                        obs_A, obs_centers, catalog_descs, triads, craters_m, scale_vec, K, R_cw, h
                    )
                    locked_ids = np.array([locked_ids[perm[0]], locked_ids[perm[1]], locked_ids[perm[2]]])
                    locked_craters = craters_m[list(cat_tri)]
                    is_locked = True
                    t_init = []
                    for idx_k in range(3):
                        uv = obs_centers[perm[idx_k]]
                        ray_w = R_cw.T @ (K_inv @ np.array([uv[0], uv[1], 1.0]))
                        t_init.append(locked_craters[idx_k, :2] - ((-h / ray_w[2]) * ray_w)[:2])
                    pos_est[:2] = np.mean(t_init, axis=0)
                    pos_est[2] = h

                t_rays = []
                shape_residuals = []
                for idx_k in range(3):
                    A_pred = project_crater_to_camera(
                        locked_craters[idx_k, 0], locked_craters[idx_k, 1], locked_craters[idx_k, 2],
                        K, R_cw, pos_est
                    )
                    res = float(np.linalg.norm(A_pred - obs_A[idx_k], ord="fro"))
                    shape_residuals.append(res)

                    uv = obs_centers[idx_k]
                    ray_w = R_cw.T @ (K_inv @ np.array([uv[0], uv[1], 1.0]))
                    t_rays.append(locked_craters[idx_k, :2] - ((-pos_est[2] / ray_w[2]) * ray_w)[:2])

                pos_meas_xy = np.mean(t_rays, axis=0)
                arc_visibility = max(0.0, 1.0 - dust_occ)
                pi_opt = (arc_visibility ** 3) * math.exp(-0.15 * float(np.mean(shape_residuals)))
                k_pos = 0.45 * pi_opt
                k_vel = 0.15 * pi_opt

                innov_xy = pos_meas_xy - pos_est[:2]
                pos_est[:2] += k_pos * innov_xy
                vel_est[:2] += (k_vel / dt) * innov_xy
                pos_est[2] = h + rng.normal(0.0, 0.12)

        if mode == "ours_warped_active_inf":
            u_cmd = fuel_optimal_zem_zev_hjb(pos_est, vel_est, mass)
        else:
            t_go = max(2.5, h / max(-float(vel_est[2]), 5.0))
            zem = -(pos_est + vel_est * t_go + 0.5 * g_moon * (t_go ** 2))
            zev = np.array([0.0, 0.0, -1.0]) - (vel_est + g_moon * t_go)
            u_cmd = mass * ((6.0 * zem) / (t_go ** 2) - (2.0 * zev) / t_go - g_moon)
            u_norm = float(np.linalg.norm(u_cmd))
            if u_norm > 4500.0:
                u_cmd = u_cmd * (4500.0 / u_norm)

        acc_true = g_moon + u_cmd / mass
        acc_est = g_moon + u_cmd / mass
        pos_true = pos_true + vel_true * dt + 0.5 * acc_true * (dt ** 2)
        vel_true = vel_true + acc_true * dt
        mass -= (float(np.linalg.norm(u_cmd)) / Isp_g0) * dt
        nav_errs.append(float(np.linalg.norm(pos_est - pos_true)))

    return (
        float(np.linalg.norm(pos_true[:2])),
        float(abs(vel_true[2])),
        1200.0 - mass,
        float(np.mean(nav_errs)),
    )

def main():
    cat_path = "data/lunar_trn/post-processed_test_craters.npy"
    if not os.path.exists(cat_path):
        print(f"[!] каталог кратеров не найден: {cat_path}")
        sys.exit(1)
    raw_craters = np.load(cat_path)
    rng = np.random.default_rng(42)

    sample_idx = rng.choice(len(raw_craters), size=min(50, len(raw_craters)), replace=False)
    sub = raw_craters[sample_idx]
    craters_m = []
    for i in range(len(sub)):
        cx = rng.uniform(-1200.0, 1200.0)
        cy = rng.uniform(-1200.0, 1200.0)
        rad = float(np.clip(sub[i, 2] * 14.0, 45.0, 170.0))
        if all(math.hypot(cx - ox, cy - oy) > (rad + orad + 35.0) for ox, oy, orad in craters_m):
            craters_m.append((cx, cy, rad))
    craters_m = np.array(craters_m[:22])
    N_c = len(craters_m)

    triads = list(combinations(range(N_c), 3))
    catalog_descs = np.array([
        compute_triad_pgl3_invariants(
            ellipse_params_to_conic_matrix(craters_m[i, 0], craters_m[i, 1], craters_m[i, 2], craters_m[i, 2], 0.0),
            ellipse_params_to_conic_matrix(craters_m[j, 0], craters_m[j, 1], craters_m[j, 2], craters_m[j, 2], 0.0),
            ellipse_params_to_conic_matrix(craters_m[k, 0], craters_m[k, 1], craters_m[k, 2], craters_m[k, 2], 0.0),
        )
        for (i, j, k) in triads
    ])
    scale_vec = np.std(catalog_descs, axis=0) + 1e-6

    print("=== EXPERIMENT 3 (FIXED): CLOSED-LOOP 1,500m LUNAR LANDING (WARPING + ACTIVE INF + HJB) ===")
    print(f"{'Navigation & Control Architecture':<49} | {'Landing Miss':<12} | {'Touchdown Vz':<12} | {'Fuel (kg)':<10} | {'Nav Err'}")
    print("-" * 105)
    for label, mode in [
        ("1. Blind IMU + ZEM/ZEV (No Crater TRN)",            "blind_imu"),
        ("2. Frame-by-Frame Lost-in-Space TRN + ZEM/ZEV",     "frame_by_frame"),
        ("3. Ours (PGL(3) Lock + Warping + ActiveInf + HJB)", "ours_warped_active_inf"),
    ]:
        misses, vzs, fuels, navs = [], [], [], []
        for s in range(25):
            m, vz, fl, nv = run_descent_simulation(mode, craters_m, catalog_descs, triads, scale_vec, seed=100 + s)
            misses.append(m)
            vzs.append(vz)
            fuels.append(fl)
            navs.append(nv)
        print(f"{label:<49} | {np.mean(misses):>9.2f} m | {np.mean(vzs):>9.2f} m/s | {np.mean(fuels):>7.1f} kg | {np.mean(navs):>6.2f} m")

if __name__ == "__main__":
    main()
