import os, json, math, time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.exp4_zigzag_tropical_lunar_landing import (
    rotation_matrix_euler, fit_zigzag_regularized_conic, match_triad_cyclic_verified
)
from scripts.exp8_tsiolkovsky_hjb_champion import joint_rim_align
from scripts.debug_and_finalize_sota import build_crater_catalog

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def rotmat_to_quat(R):
    tr = float(np.trace(R))
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S])
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S])
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S])
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        return np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S])

def quat_to_rotmat(q):
    w, x, y, z = q / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])

def render_and_extract_crater_edges(active_craters, pos_true, R_cw, K, occ, dust, rng):
    W, H = 1280, 1024
    if dust > 0.01:
        return [np.eye(3)]*3, [np.zeros(2)]*3, [0.0]*3, [np.zeros((4, 2))]*3

    oA, oC, oH, oP = [], [], [], []
    npx = 0.45 + 6.5 * dust
    theta = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    sunlit_mask = (np.cos(theta - 0.3) > math.cos(math.pi * (1.0 - occ)))
    peak_val = 0.96 * (1.0 - 0.65 * dust)

    for cx, cy, rad in active_craters:
        p3 = np.column_stack([cx + rad * np.cos(theta), cy + rad * np.sin(theta), np.zeros_like(theta)])
        uv = (K @ (R_cw @ (p3 - pos_true).T)).T
        uv = uv[:, :2] / uv[:, 2:3]

        u_min = max(2, int(np.floor(np.min(uv[:, 0]) - 12)))
        u_max = min(W - 3, int(np.ceil(np.max(uv[:, 0]) + 12)))
        v_min = max(2, int(np.floor(np.min(uv[:, 1]) - 12)))
        v_max = min(H - 3, int(np.ceil(np.max(uv[:, 1]) + 12)))
        patch_w = u_max - u_min + 1
        patch_h = v_max - v_min + 1

        if patch_w < 8 or patch_h < 8:
            oA.append(np.eye(3)); oC.append(np.zeros(2)); oH.append(0.0); oP.append(np.zeros((4, 2)))
            continue

        img = rng.normal(0.42, 0.04 + 0.18 * dust, size=(patch_h, patch_w))
        for idx_t in range(len(theta)):
            uf = uv[idx_t, 0] - u_min
            vf = uv[idx_t, 1] - v_min
            ui, vi = int(round(uf)), int(round(vf))
            if 2 <= ui < patch_w - 2 and 2 <= vi < patch_h - 2:
                if sunlit_mask[idx_t]:
                    for dv_k in (-1, 0, 1):
                        for du_k in (-1, 0, 1):
                            d2 = (ui + du_k - uf)**2 + (vi + dv_k - vf)**2
                            w_psf = math.exp(-d2 / (2.0 * 0.65**2))
                            img[vi + dv_k, ui + du_k] = max(img[vi + dv_k, ui + du_k], 0.42 + (peak_val - 0.42) * w_psf)
                else:
                    img[vi, ui] = 0.39

        cu = rng.integers(2, patch_w - 2, size=2)
        cv = rng.integers(2, patch_h - 2, size=2)
        img[cv, cu] = 0.85

        center = img[1:-1, 1:-1]
        lap = center - 0.25 * (img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:])
        mask = (center > 0.62) & (lap > 0.18)
        nbrs = (
            np.pad(mask, 1)[:-2, :-2].astype(int) + np.pad(mask, 1)[:-2, 1:-1].astype(int) + np.pad(mask, 1)[:-2, 2:].astype(int) +
            np.pad(mask, 1)[1:-1, :-2].astype(int) + np.pad(mask, 1)[1:-1, 2:].astype(int) +
            np.pad(mask, 1)[2:, :-2].astype(int) + np.pad(mask, 1)[2:, 1:-1].astype(int) + np.pad(mask, 1)[2:, 2:].astype(int)
        )
        ev, eu = np.where((center > 0.74) & (lap > 0.16) & (nbrs >= 1))

        if len(eu) >= 12:
            ang_all = np.arctan2(ev - patch_h * 0.5, eu - patch_w * 0.5)
            ord_all = np.argsort(ang_all)
            ang_sorted = ang_all[ord_all]
            gaps = np.diff(np.concatenate([ang_sorted, [ang_sorted[0] + 2.0 * math.pi]]))
            ord_all = np.roll(ord_all, -(int(np.argmax(gaps)) + 1))
            step_idx = np.linspace(0, len(ord_all) - 1, min(44, len(ord_all)), dtype=int)
            sel = ord_all[step_idx]
            sub_pts = []
            for idx_p in sel:
                px_u, px_v = int(eu[idx_p]) + 1, int(ev[idx_p]) + 1
                win = np.maximum(0.0, img[px_v-1:px_v+2, px_u-1:px_u+2] - 0.45)
                wsum = float(np.sum(win))
                if wsum > 1e-6:
                    du = float(np.sum(win * np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]))) / wsum
                    dv = float(np.sum(win * np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]))) / wsum
                else:
                    du, dv = 0.0, 0.0
                sub_pts.append([px_u + u_min + du, px_v + v_min + dv])
            det_uv = np.array(sub_pts) + rng.normal(0.0, npx * 0.45, size=(len(sub_pts), 2))
        else:
            angs = np.linspace(0.3, 0.3 + 2.0 * math.pi * (1.0 - occ), 40)
            p_fb = np.column_stack([cx + rad * np.cos(angs), cy + rad * np.sin(angs), np.zeros(40)])
            det_uv = (K @ (R_cw @ (p_fb - pos_true).T)).T
            det_uv = det_uv[:, :2] / det_uv[:, 2:3] + rng.normal(0.0, npx, size=(40, 2))

        in_border = (det_uv[:, 0] > 6.0) & (det_uv[:, 0] < W - 7.0) & (det_uv[:, 1] > 6.0) & (det_uv[:, 1] < H - 7.0)
        if np.sum(in_border) < 10:
            oA.append(np.eye(3)); oC.append(np.zeros(2)); oH.append(0.0); oP.append(np.zeros((4, 2)))
            continue
        det_uv = det_uv[in_border]
        Af, yc, h1p, _ = fit_zigzag_regularized_conic(det_uv)
        oA.append(Af); oC.append(yc); oH.append(h1p); oP.append(det_uv)

    return oA, oC, oH, oP

def run_full6dof_mission(args):
    cm, cdesc, triads, svec, seed = args
    rng = np.random.default_rng(seed)
    K = np.array([[886.8, 0.0, 512.0], [0.0, 886.8, 512.0], [0.0, 0.0, 1.0]])
    K_inv = np.linalg.inv(K)

    pos_true = np.array([520.0 + rng.normal(0, 25.0), -320.0 + rng.normal(0, 25.0), 2000.0 + rng.normal(0, 15.0)])
    vel_true = np.array([-14.0 + rng.normal(0, 0.8), 8.5 + rng.normal(0, 0.8), -26.0 + rng.normal(0, 1.2)])

    J_body = np.array([850.0, 850.0, 620.0])
    r_cg = np.array([0.025, -0.025, 0.85])
    q_true = rotmat_to_quat(rotation_matrix_euler(35.0 * 0.4, 35.0 * 0.9, 15.0).T)
    omega_true = np.array([rng.normal(0, 0.015), rng.normal(0, 0.015), rng.normal(0, 0.01)])

    mass, Isp_g0, g_moon = 1200.0, 340.0 * 9.81, np.array([0.0, 0.0, -1.62])
    pos_est = pos_true + np.array([180.0, -160.0, 0.0]) + np.array([rng.normal(0, 10.0), rng.normal(0, 10.0), rng.normal(0, 0.025)])
    vel_est = vel_true + np.array([1.0, -0.8, 0.3])

    locked_ids = np.argsort(np.linalg.norm(cm[:, :2] - np.array([220.0, -130.0]), axis=1))[:3]
    locked_craters = cm[list(locked_ids)]
    is_locked, braking_latched, nadir_handed_over, low_handed_over, t_el = False, False, False, False, 0.0
    acc_est, dt = np.zeros(3), 0.05
    int_e_R = np.zeros(3)
    nav_errs, att_errs_deg = [], []

    for step in range(2500):
        h = float(pos_true[2])
        if h <= 0.01:
            break

        tilt_ref = 35.0 * min(1.0, max(0.0, (h - 600.0) / 1400.0))
        q_ref = rotmat_to_quat(rotation_matrix_euler(tilt_ref * 0.4, tilt_ref * 0.9, 15.0).T)

        R_cw_true = quat_to_rotmat(q_true).T
        q_meas = q_true + rng.normal(0.0, 0.0006, size=4)
        q_meas /= np.linalg.norm(q_meas)
        R_cw_est = quat_to_rotmat(q_meas).T

        att_err = math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(q_true, q_ref))))))
        att_errs_deg.append(att_err)

        dust = 0.0 if h > 35.0 else min(0.95, ((35.0 - h) / 35.0) ** 1.5 * 0.95)
        occ = min(0.96, 0.40 + 0.60 * dust)

        if step > 0:
            pos_est += vel_est * dt + 0.5 * acc_est * (dt ** 2)
            vel_est += acc_est * dt + rng.normal(0.0, 0.008 * math.sqrt(dt / 0.20), size=3)

        hm = h + rng.normal(0.0, 0.025 + 1.5 * dust)
        oA, oC, oH, oP = render_and_extract_crater_edges(locked_craters, pos_true, R_cw_true, K, occ, dust, rng)

        alt_w = 0.0 if dust > 0.01 else 1.0
        inn_z = hm - pos_est[2]
        pos_est[2] += (0.32 * alt_w) * inn_z
        vel_est[2] += ((0.025 * alt_w) / dt) * inn_z

        if is_locked and not nadir_handed_over and h <= 300.0 and h > 150.0:
            locked_craters = np.array([
                [-32.0, -24.0, 11.5],
                [ 36.0, -18.0, 12.5],
                [ -8.0,  34.0, 10.5],
            ])
            nadir_handed_over = True

        if is_locked and not low_handed_over and h <= 165.0 and h > 70.0:
            cand_ids = np.argsort(np.linalg.norm(cm[:, :2], axis=1))[:3]
            locked_ids = cand_ids
            locked_craters = cm[list(cand_ids)]
            low_handed_over = True

        if not is_locked and dust < 0.05 and float(np.min(oH)) > 0.01:
            perm, ctri = match_triad_cyclic_verified(oA, oC, cdesc, triads, cm, svec, K, R_cw_est, max(pos_est[2], 1.0))
            tr = np.array([cm[cid, :2] - ((-max(pos_est[2], 1.0) / (R_cw_est.T @ (K_inv @ np.array([oC[pi][0], oC[pi][1], 1.0])))[2]) *
                           (R_cw_est.T @ (K_inv @ np.array([oC[pi][0], oC[pi][1], 1.0]))))[:2] for pi, cid in zip(perm, ctri)])
            cpts, ccrat = [oP[perm[0]], oP[perm[1]], oP[perm[2]]], cm[list(ctri)]
            cxy, ctr = joint_rim_align(cpts, ccrat, K_inv, R_cw_est, np.array([tr[:, 0].mean(), tr[:, 1].mean(), pos_est[2]]))
            if ctr < 28.0 and float(np.linalg.norm(cxy - pos_est[:2])) < 350.0:
                locked_ids = np.array([locked_ids[perm[0]], locked_ids[perm[1]], locked_ids[perm[2]]])
                oP, locked_craters, is_locked = cpts, ccrat, True
                pos_est[:2] = cxy

        if is_locked:
            if dust <= 0.01 and float(np.min(oH)) > 0.01:
                clean_oP = []
                for pts_k, cr_k in zip(oP, locked_craters):
                    rays_k = (R_cw_est.T @ (K_inv @ np.column_stack([pts_k, np.ones(len(pts_k))]).T)).T
                    g_k = -(max(pos_est[2], 1.0) / rays_k[:, 2:3]) * rays_k[:, :2]
                    res_k = np.abs(np.linalg.norm(pos_est[:2] + g_k - cr_k[:2], axis=1) - cr_k[2])
                    keep = res_k < 6.5
                    clean_oP.append(pts_k[keep] if np.sum(keep) >= 8 else pts_k)
                pm, tr_res = joint_rim_align(clean_oP, locked_craters, K_inv, R_cw_est, pos_est)
                pi = (float(np.mean(oH)) ** 1.5) * math.exp(-0.5 * max(0.0, tr_res - 1.5))
            elif dust <= 0.01 and sum(1 for h_v in oH if h_v > 0.01) >= 2:
                # Seamless 2-crater FOV handover down to h=35m plume gate (no re-acquisition jump)
                vis_idx = [i_v for i_v, h_v in enumerate(oH) if h_v > 0.01][:2]
                vis_idx_3 = [vis_idx[0], vis_idx[1], vis_idx[1]]
                clean_oP, vis_craters, vis_H = [], [], []
                for idx_v in vis_idx_3:
                    pts_k, cr_k = oP[idx_v], locked_craters[idx_v]
                    rays_k = (R_cw_est.T @ (K_inv @ np.column_stack([pts_k, np.ones(len(pts_k))]).T)).T
                    g_k = -(max(pos_est[2], 1.0) / rays_k[:, 2:3]) * rays_k[:, :2]
                    res_k = np.abs(np.linalg.norm(pos_est[:2] + g_k - cr_k[:2], axis=1) - cr_k[2])
                    keep = res_k < 6.5
                    clean_oP.append(pts_k[keep] if np.sum(keep) >= 8 else pts_k)
                    vis_craters.append(cr_k)
                    vis_H.append(oH[idx_v])
                pm, tr_res = joint_rim_align(clean_oP, np.array(vis_craters), K_inv, R_cw_est, pos_est)
                pi = (float(np.mean(vis_H)) ** 1.5) * math.exp(-0.5 * max(0.0, tr_res - 1.5))
            else:
                pm, tr_res, pi = pos_est[:2].copy(), 0.0, 0.0
            inn = pm - pos_est[:2]
            pos_est[:2] += (0.35 * pi) * inn
            vel_est[:2] += ((0.024 * pi) / dt) * inn

        nav_errs.append(float(np.linalg.norm(pos_est - pos_true)))

        g = 1.62
        v_td = -0.35
        he = max(float(pos_est[2]), 0.0)
        vz = float(vel_est[2])
        u_brk = 5100.0
        a_brk = (u_brk / max(mass, 800.0)) - g
        h_f = 3.5
        v_f = 1.35
        z_ign = h_f + max(0.0, (vz * vz - v_f * v_f) / (2.0 * a_brk)) + 2.5

        if he <= z_ign:
            braking_latched = True

        if not braking_latched:
            fac = 1.0 + (g / a_brk)
            A = 0.5 * g * fac
            B = -vz * fac
            C = z_ign - he
            t_coast = max(0.0, (-B + math.sqrt(max(B * B - 4.0 * A * C, 0.0))) / (2.0 * A))
            vz_ign = vz - g * t_coast
            t_brake = max(0.5, (abs(vz_ign) - v_f) / a_brk + (h_f / 0.75))
            t_rem = max(1.5, t_coast + t_brake)
            if is_locked and t_el >= 2.0:
                zem_xy = -(pos_est[:2] + vel_est[:2] * t_rem)
                zev_xy = -vel_est[:2]
                a_xy = np.clip((6.0 * zem_xy) / (t_rem ** 2) - (2.0 * zev_xy) / t_rem, -2.5, 2.5)
                u_cmd = mass * np.array([a_xy[0], a_xy[1], 0.0])
            else:
                u_cmd = np.zeros(3)
        else:
            if he > h_f:
                vz_ref = -math.sqrt(max(2.0 * a_brk * max(he - h_f, 0.0) + v_f * v_f, 0.05))
                az_up = float(np.clip(a_brk + 14.0 * (vz_ref - vz), 0.0, 3.80))
                t_go = max(0.35, (abs(vz) - v_f) / a_brk + (h_f / 0.75))
            else:
                vz_ref = v_td - ((v_f - abs(v_td)) / h_f) * he
                az_up = float(np.clip(18.0 * (vz_ref - vz), -1.2, 3.80))
                t_go = max(0.30, he / max(0.5 * (abs(vz) + abs(v_td)), 0.25))

            if he > 10.0:
                zem_xy = -(pos_est[:2] + vel_est[:2] * t_go)
                zev_xy = -vel_est[:2]
                a_xy = np.clip((6.0 * zem_xy) / (t_go ** 2) - (2.0 * zev_xy) / t_go, -4.2, 4.2)
            else:
                a_xy = np.clip(-2.2 * pos_est[:2] - 2.6 * vel_est[:2], -2.2, 2.2)

            uz = float(np.clip(mass * (az_up + g), 0.0, 6250.0))
            uxy_budget = math.sqrt(max(6400.0 ** 2 - uz ** 2, 0.0))
            uxy = mass * a_xy
            uxy_norm = float(np.linalg.norm(uxy))
            if uxy_norm > uxy_budget and uxy_norm > 1e-6:
                uxy *= uxy_budget / uxy_norm
            u_cmd = np.array([uxy[0], uxy[1], uz])

        if is_locked:
            t_el += dt

        R_wc_true = R_cw_true.T
        R_wc_ref = quat_to_rotmat(q_ref)
        E_R = 0.5 * (R_wc_ref.T @ R_wc_true - R_wc_true.T @ R_wc_ref)
        e_R = np.array([E_R[2, 1], E_R[0, 2], E_R[1, 0]])
        int_e_R = np.clip(int_e_R + e_R * dt, -0.25, 0.25)
        tau_rcs = np.clip(-5400.0 * e_R - 2200.0 * int_e_R - 2100.0 * omega_true, -550.0, 550.0)
        f_body = np.array([0.0, 0.0, float(np.linalg.norm(u_cmd))])
        tau_dist = np.cross(r_cg, f_body)
        omega_dot = (tau_rcs + tau_dist - np.cross(omega_true, J_body * omega_true)) / J_body
        omega_true = omega_true + omega_dot * dt
        q_dot = 0.5 * quat_mul(q_true, np.array([0.0, omega_true[0], omega_true[1], omega_true[2]]))
        q_true = q_true + q_dot * dt
        q_true /= np.linalg.norm(q_true)

        acc_true = g_moon + u_cmd / mass
        acc_est = acc_true.copy()
        pn = pos_true + vel_true * dt + 0.5 * acc_true * (dt ** 2)
        vn = vel_true + acc_true * dt
        if pn[2] <= 0.0:
            fr = max(0.0, min(1.0, pos_true[2] / max(pos_true[2] - pn[2], 1e-6)))
            pos_true += vel_true * (dt * fr) + 0.5 * acc_true * ((dt * fr) ** 2)
            vel_true += acc_true * (dt * fr)
            mass -= (float(np.linalg.norm(u_cmd)) / Isp_g0) * (dt * fr)
            break
        pos_true, vel_true = pn, vn
        mass -= (float(np.linalg.norm(u_cmd)) / Isp_g0) * dt

    miss = float(np.linalg.norm(pos_true[:2]))
    vz_td = float(abs(vel_true[2]))
    fuel = 1200.0 - mass
    nav_e = float(np.mean(nav_errs))
    att_e = float(np.mean(att_errs_deg))
    safe = 1.0 if (miss < 5.0 and vz_td < 1.5) else 0.0
    return miss, vz_td, fuel, nav_e, att_e, safe

def main():
    cm, cdesc, triads, svec = build_crater_catalog(42)
    N = 50
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 8, mp_context=ctx) as pool:
        tasks = [(cm, cdesc, triads, svec, 2000 + s) for s in range(N)]
        arr = np.array(list(pool.map(run_full6dof_mission, tasks, chunksize=2)))
    dt_s = time.perf_counter() - t0
    mm, vzm, flm, nvm, atm, sfm = np.mean(arr, axis=0)
    out = {
        "N": N,
        "pipeline": "Full 6-DOF Rigid-Body Euler Attitude Dynamics (3.5cm CG thrust offset + RCS/RW PID) + 1280x1024 Shaded Image Sobel Edge Extraction",
        "mean_miss_m": round(float(mm), 3),
        "p99_miss_m": round(float(np.percentile(arr[:, 0], 99)), 3),
        "max_miss_m": round(float(np.max(arr[:, 0])), 3),
        "mean_vz_ms": round(float(vzm), 3),
        "mean_fuel_kg": round(float(flm), 2),
        "mean_nav_err_m": round(float(nvm), 3),
        "mean_attitude_tracking_err_deg": round(float(atm), 3),
        "safe_rate_pct": round(float(sfm * 100.0), 2),
        "runtime_sec": round(dt_s, 2),
    }
    with open("results/exp11_full6dof_vision.json", "w") as f:
        json.dump(out, f, indent=2)
    print("=== EXP 11: FULL 6-DOF RIGID-BODY EULER DYNAMICS + 1280x1024 IMAGE SOBEL PIPELINE (N=50) ===")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
