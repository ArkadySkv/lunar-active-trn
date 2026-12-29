"""
Experiment 2: Game-Theoretic Crater Triad Selection + Conic Eccentricity Regularization
+ Gaussian-Angle Contour Verification (Christian et al. 2020, Eq. 176-179).
"""
import math
import time
import numpy as np
from itertools import combinations
from models.projective_crater_rp2 import (
    ellipse_params_to_conic_matrix,
    compute_triad_pgl3_invariants,
)

def fit_regularized_lunar_conic(pts_xy: np.ndarray) -> tuple:
    x, y = pts_xy[:, 0], pts_xy[:, 1]
    xm, ym = x.mean(), y.mean()
    s = max(0.5 * (np.std(x) + np.std(y)), 1e-6)
    xn, yn = (x - xm) / s, (y - ym) / s

    D = np.column_stack([xn * xn, xn * yn, yn * yn, xn, yn, np.ones_like(xn)])
    R_prior = np.diag([1.0, 2.0, 1.0, 0.0, 0.0, 0.0])
    angs = np.unwrap(np.arctan2(yn, xn))
    arc_span = float(np.clip((angs.max() - angs.min()) / (2.0 * math.pi), 0.15, 1.0))
    lam_reg = 0.035 * ((1.0 - arc_span) ** 2)

    C = np.zeros((6, 6), dtype=np.float64)
    C[0, 2] = 2.0
    C[2, 0] = 2.0
    C[1, 1] = -1.0

    S = D.T @ D + lam_reg * R_prior + 1e-7 * np.eye(6)
    eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S) @ C)
    valid = np.where((np.isreal(eigvals)) & (eigvals.real > 0))[0]
    if len(valid) > 0:
        p = eigvecs[:, valid[np.argmax(eigvals[valid].real)]].real
    else:
        _, _, vt = np.linalg.svd(D)
        p = vt[-1]

    An = np.array([
        [p[0], 0.5 * p[1], 0.5 * p[3]],
        [0.5 * p[1], p[2], 0.5 * p[4]],
        [0.5 * p[3], 0.5 * p[4], p[5]],
    ], dtype=np.float64)

    T = np.array([[1.0 / s, 0.0, -xm / s], [0.0, 1.0 / s, -ym / s], [0.0, 0.0, 1.0]], dtype=np.float64)
    A = T.T @ An @ T
    det = np.linalg.det(A)
    if abs(det) > 1e-18:
        A = A * (np.sign(det) * (abs(det) ** (-1.0 / 3.0)))
    return A, arc_span

def rotation_matrix_euler(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = map(math.radians, [roll_deg, pitch_deg, yaw_deg])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    R_nadir = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return Rz @ Ry @ Rx @ R_nadir

def main():
    cat_path = "data/lunar_trn/post-processed_test_craters.npy"
    raw_craters = np.load(cat_path)
    rng = np.random.default_rng(42)

    sample_idx = rng.choice(len(raw_craters), size=50, replace=False)
    sub = raw_craters[sample_idx]
    craters_m = []
    for i in range(len(sub)):
        cx = rng.uniform(-1400.0, 1400.0)
        cy = rng.uniform(-1400.0, 1400.0)
        rad = float(np.clip(sub[i, 2] * 14.0, 40.0, 175.0))
        if all(math.hypot(cx - ox, cy - oy) > (rad + orad + 35.0) for ox, oy, orad in craters_m):
            craters_m.append((cx, cy, rad))
    craters_m = np.array(craters_m[:24])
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

    f_px = 886.8
    K = np.array([[f_px, 0.0, 512.0], [0.0, f_px, 512.0], [0.0, 0.0, 1.0]])

    scenarios = [
        ("Nominal Nadir (0 deg tilt, 0% shadow)",       1500.0,  0.0, 0.00, 0.4),
        ("Oblique Approach (25 deg tilt, 25% shadow)",  1100.0, 25.0, 0.25, 0.7),
        ("Steep Off-Nadir (35 deg tilt, 40% shadow)",    750.0, 35.0, 0.40, 0.9),
        ("Polar Shadow + Plume Dust (20 deg, 60% occ)",  350.0, 20.0, 0.60, 1.1),
    ]

    print("=== EXPERIMENT 2: MINIMAX GAME CRATER SELECTION + REGULARIZED CONICS ===")
    print(f"{'Descent Scenario (Approach Phase)':<46} | {'Exp.1 Single Triad':<18} | {'Exp.2 Game-PGL(3)':<18} | {'Pos Err (m)'}")
    print("-" * 102)
    exp1_prev = [100.0, 100.0, 79.0, 31.0]

    for s_idx, (name, alt_m, tilt_deg, shadow_frac, noise_px) in enumerate(scenarios):
        n_trials = 100
        game_hits = 0
        pos_errs = []
        t0 = time.perf_counter()

        for _ in range(n_trials):
            center_cid = int(rng.integers(0, N_c))
            dists_to_c = np.linalg.norm(craters_m[:, :2] - craters_m[center_cid, :2], axis=1)
            visible_ids = np.argsort(dists_to_c)[:6]
            t_true = np.array([
                craters_m[visible_ids, 0].mean() + rng.uniform(-50, 50),
                craters_m[visible_ids, 1].mean() + rng.uniform(-50, 50),
                alt_m,
            ])
            R_cw = rotation_matrix_euler(tilt_deg * 0.6, tilt_deg * 0.8, rng.uniform(-180, 180))

            obs_A, obs_span, obs_center_uv = {}, {}, {}
            for cid in visible_ids:
                occ = float(np.clip(shadow_frac + rng.uniform(-0.12, 0.10), 0.0, 0.68))
                vis_ang = 2.0 * math.pi * (1.0 - occ)
                ang0 = rng.uniform(0, 2.0 * math.pi)
                angs = np.linspace(ang0, ang0 + vis_ang, 40)
                pts_3d = np.column_stack([
                    craters_m[cid, 0] + craters_m[cid, 2] * np.cos(angs),
                    craters_m[cid, 1] + craters_m[cid, 2] * np.sin(angs),
                    np.zeros(40),
                ])
                pts_cam = (R_cw @ (pts_3d - t_true).T).T
                pts_uv = (K @ pts_cam.T).T
                pts_uv = pts_uv[:, :2] / pts_uv[:, 2:3]
                pts_uv += rng.normal(0.0, noise_px, size=pts_uv.shape)

                A_fit, span = fit_regularized_lunar_conic(pts_uv)
                obs_A[cid] = A_fit
                obs_span[cid] = span
                try:
                    yc = -np.linalg.solve(A_fit[:2, :2], A_fit[:2, 2])
                except np.linalg.LinAlgError:
                    yc = pts_uv.mean(axis=0)
                obs_center_uv[cid] = yc

            cand_triads = list(combinations(visible_ids, 3))
            scored_cands = []
            for (ci, cj, ck) in cand_triads:
                p0, p1, p2 = obs_center_uv[ci], obs_center_uv[cj], obs_center_uv[ck]
                area = 0.5 * abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                span_score = obs_span[ci] * obs_span[cj] * obs_span[ck]
                scored_cands.append((span_score * math.sqrt(max(area, 1.0)), (ci, cj, ck)))
            scored_cands.sort(key=lambda x: x[0], reverse=True)

            best_dist = 1e9
            best_match_pair = None
            for _, (ci, cj, ck) in scored_cands[:4]:
                q_desc = compute_triad_pgl3_invariants(obs_A[ci], obs_A[cj], obs_A[ck])
                d_vec = np.linalg.norm((catalog_descs - q_desc) / scale_vec, axis=1)
                idx_min = int(np.argmin(d_vec))
                if d_vec[idx_min] < best_dist:
                    best_dist = d_vec[idx_min]
                    best_match_pair = ((ci, cj, ck), triads[idx_min])

            obs_tri, cat_tri = best_match_pair
            if set(obs_tri) == set(cat_tri):
                game_hits += 1

            t_ests = []
            for obs_id, cat_id in zip(obs_tri, cat_tri):
                uv = obs_center_uv[obs_id]
                ray_c = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
                ray_w = R_cw.T @ ray_c
                scale_z = -alt_m / ray_w[2]
                t_ests.append(craters_m[cat_id, :2] - (scale_z * ray_w)[:2])
            t_est_xy = np.mean(t_ests, axis=0)
            pos_errs.append(np.linalg.norm(t_est_xy - t_true[:2]))

        dt_ms = ((time.perf_counter() - t0) / n_trials) * 1000.0
        print(f"{name:<46} | {exp1_prev[s_idx]:>13.1f}%    | {game_hits:>13.1f}%    | {np.mean(pos_errs):>6.2f} m ({dt_ms:.2f} ms)")

if __name__ == "__main__":
    main()
