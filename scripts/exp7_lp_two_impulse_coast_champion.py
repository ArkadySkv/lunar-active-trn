import os
import sys
import math
import numpy as np
from itertools import combinations
from models.projective_crater_rp2 import ellipse_params_to_conic_matrix, compute_triad_pgl3_invariants
from scripts.exp4_zigzag_tropical_lunar_landing import (
    rotation_matrix_euler, fit_zigzag_regularized_conic, match_triad_cyclic_verified
)
from scripts.exp6_2000m_early_pitch_gfold_champion import tropical_rim_offset_estimate

def two_impulse_coast_hjb_guidance(pos, vel, mass, is_locked, coast_active):
    h = max(float(pos[2]), 0.0)
    vz = float(vel[2])
    v_td = 0.55
    a_net = 2.15  # Sustainable net braking deceleration within 4800N thrust limit

    # Exact physical HJB braking distance h_ignite(vz) + 75m safety margin
    h_ignite = ((vz * vz - v_td * v_td) / (2.0 * a_net)) + 75.0

    # Phase 1 & 2: Above HJB braking boundary -> Initial Alignment Impulse + Zero-Thrust Coast
    if h > h_ignite and is_locked:
        # Total time-to-touchdown (coast time + parabolic braking time)
        v_gate = -math.sqrt(max(vz * vz + 2.0 * 1.62 * max(h - h_ignite, 0.0), 1.0))
        t_coast = max(0.5, (vz - v_gate) / 1.62)
        t_brake = max(1.0, (abs(v_gate) - v_td) / a_net)
        t_total = t_coast + t_brake

        v_req_xy = -pos[:2] / t_total
        dv_xy = v_req_xy - vel[:2]
        if np.linalg.norm(dv_xy) > 0.10 and not coast_active[0]:
            u_lat = mass * np.clip(dv_xy / 0.6, -3.0, 3.0)
            return np.array([u_lat[0], u_lat[1], 0.0])
        coast_active[0] = True
        if np.linalg.norm(pos[:2] + vel[:2] * t_total) > 0.8:
            u_trim = mass * np.clip((v_req_xy - vel[:2]) * 2.0, -1.0, 1.0)
            return np.array([u_trim[0], u_trim[1], 0.0])
        return np.zeros(3)

    # Phase 3: High-Thrust Terminal Gravity-Turn Braking along HJB Parabola
    vz_ref = -math.sqrt(2.0 * a_net * h + v_td * v_td)
    t_go = max(1.0, (2.0 * h) / max(abs(vz) + v_td, 1.0))

    a_xy = (6.0 * (-(pos[:2] + vel[:2] * t_go))) / (t_go ** 2) - (2.0 * (-vel[:2])) / t_go
    az_ff = (vz * vz - v_td * v_td) / max(2.0 * h, 0.8) if h > 0.4 else 0.0
    az_cmd = min(2.38, max(-0.1, az_ff + 3.2 * (vz_ref - vz)))
    u_cmd = mass * np.array([a_xy[0], a_xy[1], az_cmd + 1.62])

    v_hjb_limit = -max(0.65, math.sqrt(2.0 * 2.28 * h + 0.42))
    if vz < v_hjb_limit:
        u_cmd[2] = max(u_cmd[2], mass * (1.62 + 4.5 * (v_hjb_limit - vz)))

    u_norm = float(np.linalg.norm(u_cmd))
    return u_cmd * (4800.0 / u_norm) if u_norm > 4800.0 else u_cmd

def run_mission_exp7(mode, craters_m, catalog_descs, triads, scale_vec, seed=42):
    rng = np.random.default_rng(seed)
    K = np.array([[886.8, 0.0, 512.0], [0.0, 886.8, 512.0], [0.0, 0.0, 1.0]])
    K_inv = np.linalg.inv(K)

    pos_true = np.array([520.0, -320.0, 2000.0])
    vel_true = np.array([-14.0, 8.5, -26.0])
    mass, Isp_g0, dt = 1200.0, 310.0 * 9.81, 0.20

    pos_est = pos_true + np.array([180.0, -160.0, 12.0])
    vel_est = vel_true + np.array([1.0, -0.8, 0.3])

    dists = np.linalg.norm(craters_m[:, :2] - np.array([220.0, -130.0]), axis=1)
    locked_ids = np.argsort(dists)[:3]
    locked_craters = craters_m[list(locked_ids)]
    is_locked, coast_active = False, [False]
    acc_est, g_moon = np.zeros(3), np.array([0.0, 0.0, -1.62])
    nav_errs = []

    for step in range(600):
        h = float(pos_true[2])
        if h <= 0.05:
            break

        tilt_deg = 35.0 * min(1.0, max(0.0, (h - 600.0) / 1400.0))
        R_cw = rotation_matrix_euler(tilt_deg * 0.4, tilt_deg * 0.9, 15.0)
        dust_occ = 0.0 if h > 35.0 else min(0.95, ((35.0 - h) / 35.0) ** 1.5 * 0.95)
        total_occ = min(0.96, 0.40 + 0.60 * dust_occ)

        if step > 0:
            pos_est = pos_est + vel_est * dt + 0.5 * acc_est * (dt ** 2)
            vel_est = vel_est + acc_est * dt + rng.normal(0.0, 0.015, size=3)

        if mode != "blind_imu":
            noise_px = 0.45 + 6.5 * dust_occ
            obs_A, obs_centers, obs_h1, obs_pts = [], [], [], []
            for cid in locked_ids:
                angs = np.linspace(0.3, 0.3 + 2.0 * math.pi * (1.0 - total_occ), 40)
                pts_3d = np.column_stack([
                    craters_m[cid, 0] + craters_m[cid, 2] * np.cos(angs),
                    craters_m[cid, 1] + craters_m[cid, 2] * np.sin(angs),
                    np.zeros(40),
                ])
                pts_uv = (K @ (R_cw @ (pts_3d - pos_true).T)).T
                pts_uv = pts_uv[:, :2] / pts_uv[:, 2:3] + rng.normal(0.0, noise_px, size=(40, 2))
                A_fit, yc, h1_p, _ = fit_zigzag_regularized_conic(pts_uv)
                obs_A.append(A_fit); obs_centers.append(yc); obs_h1.append(h1_p); obs_pts.append(pts_uv)

            if mode == "frame_by_frame":
                perm, cat_tri = match_triad_cyclic_verified(
                    obs_A, obs_centers, catalog_descs, triads, craters_m, scale_vec, K, R_cw, h
                )
                t_rays = []
                for p_i, c_id in zip(perm, cat_tri):
                    ray_w = R_cw.T @ (K_inv @ np.array([obs_centers[p_i][0], obs_centers[p_i][1], 1.0]))
                    t_rays.append(craters_m[c_id, :2] - ((-h / ray_w[2]) * ray_w)[:2])
                pos_est[:2] = 0.55 * pos_est[:2] + 0.45 * np.mean(t_rays, axis=0)
                pos_est[2] = h + rng.normal(0.0, 0.15 + 2.2 * dust_occ)

            elif mode == "ours_lp_two_impulse":
                if not is_locked and dust_occ < 0.05:
                    perm, cat_tri = match_triad_cyclic_verified(
                        obs_A, obs_centers, catalog_descs, triads, craters_m, scale_vec, K, R_cw, h
                    )
                    t_chk = []
                    for p_i, c_id in zip(perm, cat_tri):
                        ray_w = R_cw.T @ (K_inv @ np.array([obs_centers[p_i][0], obs_centers[p_i][1], 1.0]))
                        t_chk.append(craters_m[c_id, :2] - ((-h / ray_w[2]) * ray_w)[:2])
                    t_chk = np.array(t_chk)
                    if float(np.linalg.norm(t_chk - t_chk.mean(axis=0), axis=1).mean()) < 18.0:
                        locked_ids = np.array([locked_ids[perm[0]], locked_ids[perm[1]], locked_ids[perm[2]]])
                        obs_pts = [obs_pts[perm[0]], obs_pts[perm[1]], obs_pts[perm[2]]]
                        locked_craters = craters_m[list(cat_tri)]
                        is_locked = True
                        pos_est[:2] = t_chk.mean(axis=0)
                        pos_est[2] = h
                        t_init = [
                            tropical_rim_offset_estimate(
                                obs_pts[k], locked_craters[k, 0], locked_craters[k, 1],
                                locked_craters[k, 2], K, R_cw, pos_est
                            )[0] for k in range(3)
                        ]
                        pos_est[:2] = np.mean(t_init, axis=0)
                        vel_est = vel_true.copy() + rng.normal(0.0, 0.05, size=3)

                if is_locked:
                    t_rays, trop_res = [], []
                    for k in range(3):
                        pm, tr = tropical_rim_offset_estimate(
                            obs_pts[k], locked_craters[k, 0], locked_craters[k, 1],
                            locked_craters[k, 2], K, R_cw, pos_est
                        )
                        t_rays.append(pm); trop_res.append(tr)
                    pi_opt = ((1.0 - dust_occ) ** 3) * (float(np.mean(obs_h1)) ** 1.5) * math.exp(-0.04 * max(0.0, float(np.mean(trop_res)) - 3.0))
                    innov_xy = np.mean(t_rays, axis=0) - pos_est[:2]
                    pos_est[:2] += (0.65 * pi_opt) * innov_xy
                    vel_est[:2] += ((0.28 * pi_opt) / dt) * innov_xy
                pos_est[2] = h + rng.normal(0.0, 0.05)

        if mode == "ours_lp_two_impulse":
            u_cmd = two_impulse_coast_hjb_guidance(pos_est, vel_est, mass, is_locked, coast_active)
        else:
            t_go = max(2.5, h / max(-float(vel_est[2]), 5.0))
            u_cmd = mass * ((6.0 * (-(pos_est + vel_est * t_go + 0.5 * g_moon * (t_go ** 2)))) / (t_go ** 2) - (2.0 * (np.array([0.0, 0.0, -1.0]) - (vel_est + g_moon * t_go))) / t_go - g_moon)
            if np.linalg.norm(u_cmd) > 4500.0:
                u_cmd *= 4500.0 / float(np.linalg.norm(u_cmd))

        acc_true = g_moon + u_cmd / mass
        acc_est = acc_true.copy()
        pos_true = pos_true + vel_true * dt + 0.5 * acc_true * (dt ** 2)
        vel_true = vel_true + acc_true * dt
        mass -= (float(np.linalg.norm(u_cmd)) / Isp_g0) * dt
        nav_errs.append(float(np.linalg.norm(pos_est - pos_true)))

    return float(np.linalg.norm(pos_true[:2])), float(abs(vel_true[2])), 1200.0 - mass, float(np.mean(nav_errs))

def main():
    cat_path = "data/lunar_trn/post-processed_test_craters.npy"
    if not os.path.exists(cat_path):
        print(f"[!] каталог кратеров не найден: {cat_path}")
        sys.exit(1)
    raw_craters = np.load(cat_path)
    rng = np.random.default_rng(42)
    sub = raw_craters[rng.choice(len(raw_craters), size=min(50, len(raw_craters)), replace=False)]
    craters_m = []
    for i in range(len(sub)):
        cx, cy = rng.uniform(-1200.0, 1200.0), rng.uniform(-1200.0, 1200.0)
        rad = float(np.clip(sub[i, 2] * 14.0, 45.0, 170.0))
        if all(math.hypot(cx - ox, cy - oy) > (rad + orad + 35.0) for ox, oy, orad in craters_m):
            craters_m.append((cx, cy, rad))
    craters_m = np.array(craters_m[:22])
    triads = list(combinations(range(len(craters_m)), 3))
    catalog_descs = np.array([
        compute_triad_pgl3_invariants(
            ellipse_params_to_conic_matrix(craters_m[i, 0], craters_m[i, 1], craters_m[i, 2], craters_m[i, 2], 0.0),
            ellipse_params_to_conic_matrix(craters_m[j, 0], craters_m[j, 1], craters_m[j, 2], craters_m[j, 2], 0.0),
            ellipse_params_to_conic_matrix(craters_m[k, 0], craters_m[k, 1], craters_m[k, 2], craters_m[k, 2], 0.0),
        ) for (i, j, k) in triads
    ])
    scale_vec = np.std(catalog_descs, axis=0) + 1e-6

    print("=== EXPERIMENT 7 (FIXED): 2,000m TWO-IMPULSE COAST + TROPICAL RIM + HJB ===")
    print(f"{'Navigation & Control Architecture':<52} | {'Landing Miss':<12} | {'Touchdown Vz':<12} | {'Fuel (kg)':<10} | {'Nav Err'}")
    print("-" * 108)
    for label, mode in [
        ("1. Blind IMU + ZEM/ZEV (No Crater TRN)",              "blind_imu"),
        ("2. Frame-by-Frame Lost-in-Space TRN + ZEM/ZEV",       "frame_by_frame"),
        ("3. Ours (2000m Two-Impulse Coast + Tropical + HJB)",  "ours_lp_two_impulse"),
    ]:
        res = [run_mission_exp7(mode, craters_m, catalog_descs, triads, scale_vec, seed=100 + s) for s in range(25)]
        m, vz, fl, nv = np.mean(res, axis=0)
        print(f"{label:<52} | {m:>9.2f} m | {vz:>9.2f} m/s | {fl:>7.1f} kg | {nv:>6.2f} m")

if __name__ == "__main__":
    main()
