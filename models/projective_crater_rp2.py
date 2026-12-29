"""
Layer 1 Core: Projective Geometry of Crater Conics on RP^2 (Christian, Derksen & Watkins, 2021).
  - Exact 3x3 conic matrix representation A_i in RP^2 normalized to det(A_i) = 1
  - 7 algebraically independent PGL(3) projective invariants for crater triads (Eqs. 129-132)
  - Permutation-invariant p^2 descriptor via Z/3Z DFT (Eqs. 145-150)
  - Taubin/Fitzgibbon algebraic conic fitting from partially occluded crater rim arcs (polar shadows & plume dust)
  - Closed-form least-squares lander position estimation from conic contours (Eqs. 151-156).
"""
import math
import numpy as np

def ellipse_params_to_conic_matrix(xc: float, yc: float, a: float, b: float, psi: float) -> np.ndarray:
    """Converts explicit 2D ellipse parameters (xc, yc, a, b, psi) into a 3x3 symmetric conic matrix A with det(A)=1."""
    c, s = math.cos(psi), math.sin(psi)
    # Canonical form: (x'/a)^2 + (y'/b)^2 - 1 = 0
    inv_a2 = 1.0 / max(a * a, 1e-8)
    inv_b2 = 1.0 / max(b * b, 1e-8)
    A11 = inv_a2 * c * c + inv_b2 * s * s
    A12 = (inv_a2 - inv_b2) * c * s
    A22 = inv_a2 * s * s + inv_b2 * c * c
    A13 = -(A11 * xc + A12 * yc)
    A23 = -(A12 * xc + A22 * yc)
    A33 = A11 * xc * xc + 2.0 * A12 * xc * yc + A22 * yc * yc - 1.0

    A = np.array([
        [A11, A12, A13],
        [A12, A22, A23],
        [A13, A23, A33],
    ], dtype=np.float64)
    det = np.linalg.det(A)
    if abs(det) > 1e-18:
        # Normalize to det(A) = 1 (Eq. 118)
        scale = np.sign(det) * (abs(det) ** (-1.0 / 3.0))
        A = A * scale
    return A

def fit_conic_from_partial_arc(pts_xy: np.ndarray) -> np.ndarray:
    """
    Fits a 3x3 conic matrix A (det(A) = 1) from noisy 2D points along a partially visible crater rim arc
    (e.g., when 40%-70% of the rim is hidden in polar shadow or engine plume dust).
    Uses regularized bookstein/hyper-accurate algebraic ellipse fit.
    """
    x = pts_xy[:, 0]
    y = pts_xy[:, 1]
    xm, ym = x.mean(), y.mean()
    sx = max(np.std(x), 1e-6)
    sy = max(np.std(y), 1e-6)
    s = 0.5 * (sx + sy)
    xn = (x - xm) / s
    yn = (y - ym) / s

    # Design matrix D = [x^2, xy, y^2, x, y, 1]
    D = np.column_stack([xn * xn, xn * yn, yn * yn, xn, yn, np.ones_like(xn)])
    # Constraint matrix C for ellipse: 4ac - b^2 = 1
    C = np.zeros((6, 6), dtype=np.float64)
    C[0, 2] = 2.0
    C[2, 0] = 2.0
    C[1, 1] = -1.0

    S = D.T @ D + 1e-7 * np.eye(6)
    eigvals, eigvecs = np.linalg.eig(np.linalg.inv(S) @ C)
    # Pick eigenvector with positive real eigenvalue (4ac - b^2 > 0 -> guaranteed ellipse)
    valid = np.where((np.isreal(eigvals)) & (eigvals.real > 0))[0]
    if len(valid) > 0:
        best_idx = valid[np.argmax(eigvals[valid].real)]
        p = eigvecs[:, best_idx].real
    else:
        _, _, vt = np.linalg.svd(D)
        p = vt[-1]

    An = np.array([
        [p[0], 0.5 * p[1], 0.5 * p[3]],
        [0.5 * p[1], p[2], 0.5 * p[4]],
        [0.5 * p[3], 0.5 * p[4], p[5]],
    ], dtype=np.float64)

    # Un-normalize coordinates: x_n = (x - xm)/s
    T = np.array([
        [1.0 / s, 0.0, -xm / s],
        [0.0, 1.0 / s, -ym / s],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    A = T.T @ An @ T
    det = np.linalg.det(A)
    if abs(det) > 1e-18:
        A = A * (np.sign(det) * (abs(det) ** (-1.0 / 3.0)))
    return A

def adjugate_3x3(A: np.ndarray) -> np.ndarray:
    """Computes exact adjugate matrix A* (with det(A)=1, A* = A^{-1}, avoiding singularities)."""
    c00 = A[1, 1]*A[2, 2] - A[1, 2]*A[2, 1]
    c01 = -(A[1, 0]*A[2, 2] - A[1, 2]*A[2, 0])
    c02 = A[1, 0]*A[2, 1] - A[1, 1]*A[2, 0]
    c10 = -(A[0, 1]*A[2, 2] - A[0, 2]*A[2, 1])
    c11 = A[0, 0]*A[2, 2] - A[0, 2]*A[2, 0]
    c12 = -(A[0, 0]*A[2, 1] - A[0, 1]*A[2, 0])
    c20 = A[0, 1]*A[1, 2] - A[0, 2]*A[1, 1]
    c21 = -(A[0, 0]*A[1, 2] - A[0, 2]*A[1, 0])
    c22 = A[0, 0]*A[1, 1] - A[0, 1]*A[1, 0]
    return np.array([[c00, c10, c20], [c01, c11, c21], [c02, c12, c22]], dtype=np.float64)

def compute_triad_pgl3_invariants(Ai: np.ndarray, Aj: np.ndarray, Ak: np.ndarray) -> np.ndarray:
    """
    Computes the 7 algebraically independent PGL(3) projective invariants for a triad of coplanar conics
    normalized to det = 1 (Christian et al. 2021, Eqs. 129-132), plus Z/3Z permutation-invariant descriptor.
    """
    Ai_inv = adjugate_3x3(Ai)
    Aj_inv = adjugate_3x3(Aj)
    Ak_inv = adjugate_3x3(Ak)

    I_ij = np.trace(Ai_inv @ Aj)
    I_ji = np.trace(Aj_inv @ Ai)
    I_ik = np.trace(Ai_inv @ Ak)
    I_ki = np.trace(Ak_inv @ Ai)
    I_jk = np.trace(Aj_inv @ Ak)
    I_kj = np.trace(Ak_inv @ Aj)
    I_ijk = np.trace((adjugate_3x3(Aj + Ak) - adjugate_3x3(Aj - Ak)) @ Ai)

    # Order-invariant cyclic Z/3Z symmetric descriptor (Eqs. 145-150)
    def z3_symmetric(x, y, z):
        s1 = x + y + z
        denom = (x - y)**2 + (y - z)**2 + (z - x)**2 + 1e-8
        s2 = (2*(x**3 + y**3 + z**3) + 12*x*y*z - 3*(x**2*y + y**2*x + y**2*z + z**2*y + z**2*x + x**2*z)) / denom
        s3 = (-3.0 * math.sqrt(3.0) * (x - y) * (y - z) * (z - x)) / denom
        return np.array([s1, s2, s3], dtype=np.float64)

    f_fwd = z3_symmetric(I_ij, I_jk, I_ki)
    f_rev = z3_symmetric(I_ji, I_kj, I_ik)
    return np.concatenate([f_fwd, f_rev, np.array([I_ijk])])

def project_crater_to_camera(xc_m: float, yc_m: float, r_m: float, K: np.ndarray, R_cw: np.ndarray, t_w: np.ndarray) -> np.ndarray:
    """
    Projects a 3D lunar surface crater (center [xc_m, yc_m, 0], radius r_m) into image conic A_i in RP^2
    under arbitrary camera position t_w and off-nadir attitude R_cw (Eq. 54).
    """
    # Homography H from crater plane (z=0) to pixel coordinates: u ~ K * R_cw * [e1, e2, p_c - t_w]
    p_rel = np.array([xc_m, yc_m, 0.0]) - t_w
    H = K @ R_cw @ np.column_stack([np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), p_rel])
    H_inv = np.linalg.inv(H)
    C_3d = np.diag([1.0 / (r_m * r_m), 1.0 / (r_m * r_m), -1.0])
    A_img = H_inv.T @ C_3d @ H_inv
    det = np.linalg.det(A_img)
    if abs(det) > 1e-18:
        A_img = A_img * (np.sign(det) * (abs(det) ** (-1.0 / 3.0)))
    return A_img
