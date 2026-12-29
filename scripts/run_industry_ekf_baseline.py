import math
import numpy as np
from itertools import combinations
from models.projective_crater_rp2 import ellipse_params_to_conic_matrix, compute_triad_pgl3_invariants
from scripts.exp4_zigzag_tropical_lunar_landing import (
    rotation_matrix_euler, fit_zigzag_regularized_conic, match_triad_cyclic_verified
)

def run_industry_ekf_mission(cm, cdesc, triads, svec, seed=100):
    """
    Industry Standard Baseline (NASA ALHAT / JPL Trawny et al. 2007 + Klumpp 1974):
      - Full 6-DOF Extended Kalman Filter (6x6 covariance P) fusing IMU + crater center rays
      - Standard Apollo / ZEM-ZEV polynomial powered descent guidance
    """
    rng = np.random.default_rng(seed)
    K = np.array([[886.8, 0.0, 512.0], [0.0, 886.8, 512.0], [0.0, 0.0, 1.0]])
    K_inv = np.linalg.inv(K)
    pos_true, vel_true = np.array([520.0, -320.0, 2000.0]), np.array([-14.0, 8.5, -26.0])
    mass, Isp_g0, g_moon = 1200.0, 340.0 * 9.81, np.array([0.0, 0.0, -1.62])

    x_hat = np.concatenate([pos_true + np.array([180.0, -160.0, 12.0]), vel_true + np.array([1.0, -0.8, 0.3])])
    P = np.diag([200.0**2, 200.0**2, 15.0**2, 2.0**2, 2.0**2, 1.0**2])
    Q_base = np.diag([0.05, 0.05, 0.01, 0.02, 0.02, 0.01])

    locked_ids = np.argsort(np.linalg.norm(cm[:, :2] - np.array([220.0, -130.0]), axis=1))[:3]
    acc_est = np.zeros(3)
    dt = 0.20
    nav_errs = []

    for step in range(1500):
        h = float(pos_true[2])
        if h <= 0.01:
            break
        tilt = 35.0 * min(1.0, max(0.0, (h - 600.0) / 1400.0))
        R_cw = rotation_matrix_euler(tilt * 0.4, tilt * 0.9, 15.0)
        dust = 0.0 if h > 35.0 else min(0.95, ((35.0 - h) / 35.0) ** 1.5 * 0.95)
        occ = min(0.96, 0.40 + 0.60 * dust)

        # 1. EKF Time Update (6x6 state transition F)
        if step > 0:
            F = np.eye(6)
            F[0, 3] = F[1, 4] = F[2, 5] = dt
            x_hat[:3] += x_hat[3:] * dt + 0.5 * acc_est * (dt ** 2)
            x_hat[3:] += acc_est * dt + rng.normal(0.0, 0.008, size=3)
            P = F @ P @ F.T + Q_base

        # 2. EKF Measurement Update (3D position from laser altimeter + crater centroid rays)
        hm = h + rng.normal(0.0, 0.025 + 1.8 * dust)
        npx = 0.35 + 6.5 * dust
        oA, oC = [], []
        for cid in locked_ids:
            angs = np.linspace(0.3, 0.3 + 2.0 * math.pi * (1.0 - occ), 40)
            p3 = np.column_stack([cm[cid, 0] + cm[cid, 2] * np.cos(angs),
                                  cm[cid, 1] + cm[cid, 2] * np.sin(angs), np.zeros(40)])
            uv = (K @ (R_cw @ (p3 - pos_true).T)).T
            uv = uv[:, :2] / uv[:, 2:3] + rng.normal(0.0, npx, size=(40, 2))
            Af, yc, _, _ = fit_zigzag_regularized_conic(uv)
            oA.append(Af); oC.append(yc)

        perm, ctri = match_triad_cyclic_verified(oA, oC, cdesc, triads, cm, svec, K, R_cw, max(hm, 1.0))
        tr = [cm[cid, :2] - ((-max(hm, 1.0) / (R_cw.T @ (K_inv @ np.array([oC[pi][0], oC[pi][1], 1.0])))[2]) *
              (R_cw.T @ (K_inv @ np.array([oC[pi][0], oC[pi][1], 1.0]))))[:2] for pi, cid in zip(perm, ctri)]
        z_meas = np.array([np.mean(tr, axis=0)[0], np.mean(tr, axis=0)[1], hm])

        # Fixed nominal measurement noise covariance R_meas (unaware of plume dust)
        H_obs = np.hstack([np.eye(3), np.zeros((3, 3))])
        R_meas = np.diag([4.5**2, 4.5**2, 0.25**2])
        S = H_obs @ P @ H_obs.T + R_meas
        K_gain = P @ H_obs.T @ np.linalg.inv(S)
        x_hat = x_hat + K_gain @ (z_meas - H_obs @ x_hat)
        P = (np.eye(6) - K_gain @ H_obs) @ P

        pos_est, vel_est = x_hat[:3], x_hat[3:]
        nav_errs.append(float(np.linalg.norm(pos_est - pos_true)))

        # 3. Apollo / ZEM-ZEV Polynomial Guidance Law
        t_go = max(1.2, 48.5 - step * dt)
        u_cmd = mass * ((6.0 * (-(pos_est + vel_est * t_go + 0.5 * g_moon * (t_go ** 2)))) / (t_go ** 2) -
                        (2.0 * (np.array([0.0, 0.0, -0.35]) - (vel_est + g_moon * t_go))) / t_go - g_moon)
        u_cmd[2] = max(0.0, u_cmd[2])
        if np.linalg.norm(u_cmd) > 6400.0:
            u_cmd *= 6400.0 / float(np.linalg.norm(u_cmd))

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

    return float(np.linalg.norm(pos_true[:2])), float(abs(vel_true[2])), 1200.0 - mass, float(np.mean(nav_errs))

def main():
    raw = np.load("data/lunar_trn/post-processed_test_craters.npy")
    rng = np.random.default_rng(42)
    sub = raw[rng.choice(len(raw), size=50, replace=False)]
    cm = []
    for i in range(len(sub)):
        cx, cy = rng.uniform(-1200.0, 1200.0), rng.uniform(-1200.0, 1200.0)
        rad = float(np.clip(sub[i, 2] * 14.0, 45.0, 170.0))
        if all(math.hypot(cx - ox, cy - oy) > (rad + orad + 35.0) for ox, oy, orad in cm):
            cm.append((cx, cy, rad))
    cm = np.array(cm[:22])
    triads = list(combinations(range(len(cm)), 3))
    cdesc = np.array([
        compute_triad_pgl3_invariants(
            ellipse_params_to_conic_matrix(cm[i, 0], cm[i, 1], cm[i, 2], cm[i, 2], 0.0),
            ellipse_params_to_conic_matrix(cm[j, 0], cm[j, 1], cm[j, 2], cm[j, 2], 0.0),
            ellipse_params_to_conic_matrix(cm[k, 0], cm[k, 1], cm[k, 2], cm[k, 2], 0.0),
        ) for (i, j, k) in triads
    ])
    svec = np.std(cdesc, axis=0) + 1e-6

    res = [run_industry_ekf_mission(cm, cdesc, triads, svec, seed=100 + s) for s in range(25)]
    m, vz, fl, nv = np.mean(res, axis=0)
    print(f"Industry Baseline (6-DOF EKF + Crater TRN + Apollo ZEM/ZEV): Miss = {m:.2f} m | Vz = {vz:.2f} m/s | Fuel = {fl:.1f} kg | Nav Err = {nv:.2f} m")

if __name__ == "__main__":
    main()
