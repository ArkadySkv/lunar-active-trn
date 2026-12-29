import os, time, math, ctypes
import numpy as np
from scripts.exp8_tsiolkovsky_hjb_champion import joint_rim_align, compute_hjb_hover_slam_thrust
from scripts.exp4_zigzag_tropical_lunar_landing import rotation_matrix_euler

def compile_if_needed():
    so_path = "csrc/lunar_trn_hjb_kernel.so"
    cu_path = "csrc/lunar_trn_hjb_kernel.cu"
    if not os.path.exists(so_path):
        print("[*] Compiling csrc/lunar_trn_hjb_kernel.cu ...")
        ret = os.system(f"nvcc -O3 --shared -Xcompiler -fPIC {cu_path} -o {so_path}")
        if ret != 0:
            raise RuntimeError("nvcc compilation failed. Check CUDA toolkit availability.")
    return so_path

def main():
    so_path = compile_if_needed()
    lib = ctypes.CDLL(os.path.abspath(so_path))

    f32_p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i32_p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.benchmark_cuda_lunar_trn_hjb.argtypes = [
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, i32_p,
        ctypes.c_float, f32_p, f32_p, f32_p, i32_p, f32_p, ctypes.c_int, ctypes.c_int
    ]
    lib.benchmark_cuda_lunar_trn_hjb.restype = ctypes.c_float

    B = 4096
    rng = np.random.default_rng(42)
    K = np.array([[886.8, 0.0, 512.0], [0.0, 886.8, 512.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_inv = np.linalg.inv(K).astype(np.float32)

    craters = np.zeros((B, 3, 3), dtype=np.float32)
    craters[:, 0] = [180.0, -90.0, 95.0]
    craters[:, 1] = [260.0, -170.0, 110.0]
    craters[:, 2] = [140.0, -210.0, 85.0]

    pos_true = np.tile(np.array([210.0, -145.0, 480.0], dtype=np.float32), (B, 1))
    pos_true[:, :2] += rng.normal(0.0, 15.0, size=(B, 2)).astype(np.float32)
    pos_est = pos_true + rng.normal(0.0, 2.5, size=(B, 3)).astype(np.float32)
    pos_est[:, 2] = pos_true[:, 2]
    vel_est = np.tile(np.array([-6.5, 4.2, -38.0], dtype=np.float32), (B, 1))
    mass = np.full(B, 1175.0, dtype=np.float32)
    h1_bar = np.full(B, 0.92, dtype=np.float32)
    t_el = np.full(B, 26.5, dtype=np.float32)
    latched = np.ones(B, dtype=np.int32)
    dt = 0.05

    R_single = rotation_matrix_euler(3.5, 7.0, 15.0).astype(np.float32)
    R_cw = np.tile(R_single.reshape(1, 9), (B, 1))

    # Project noisy 3x40 rim pixels
    pts_uv = np.zeros((B, 3, 40, 2), dtype=np.float32)
    angs = np.linspace(0.3, 0.3 + 2.0 * math.pi * 0.60, 40, dtype=np.float32)
    for k in range(3):
        p3 = np.column_stack([
            craters[0, k, 0] + craters[0, k, 2] * np.cos(angs),
            craters[0, k, 1] + craters[0, k, 2] * np.sin(angs),
            np.zeros(40, dtype=np.float32),
        ])
        for b in range(min(B, 64)):
            uv = (K @ (R_single @ (p3 - pos_true[b]).T)).T
            pts_uv[b, k] = uv[:, :2] / uv[:, 2:3] + rng.normal(0.0, 0.4, size=(40, 2)).astype(np.float32)
        for b in range(64, B):
            pts_uv[b, k] = pts_uv[b % 64, k]

    pos_out = np.zeros_like(pos_est)
    vel_out = np.zeros_like(vel_est)
    u_out = np.zeros_like(vel_est)
    lat_out = np.zeros_like(latched)
    pi_out = np.zeros_like(mass)

    # 1. Run GPU CUDA kernel benchmark (200 iterations)
    gpu_ms = lib.benchmark_cuda_lunar_trn_hjb(
        np.ascontiguousarray(pts_uv.reshape(-1)),
        np.ascontiguousarray(craters.reshape(-1)),
        np.ascontiguousarray(K_inv.reshape(-1)),
        np.ascontiguousarray(R_cw.reshape(-1)),
        np.ascontiguousarray(pos_est.reshape(-1)),
        np.ascontiguousarray(vel_est.reshape(-1)),
        np.ascontiguousarray(mass),
        np.ascontiguousarray(h1_bar),
        np.ascontiguousarray(t_el),
        np.ascontiguousarray(latched),
        ctypes.c_float(dt),
        np.ascontiguousarray(pos_out.reshape(-1)),
        np.ascontiguousarray(vel_out.reshape(-1)),
        np.ascontiguousarray(u_out.reshape(-1)),
        np.ascontiguousarray(lat_out),
        np.ascontiguousarray(pi_out),
        ctypes.c_int(B),
        ctypes.c_int(200),
    )

    # 2. Run CPU Python/NumPy reference on first 64 landers & scale to B=4096
    n_cpu = 64
    t0 = time.perf_counter()
    cpu_pos = np.zeros((n_cpu, 3), dtype=np.float64)
    cpu_u = np.zeros((n_cpu, 3), dtype=np.float64)
    for b in range(n_cpu):
        pm, tr = joint_rim_align(
            [pts_uv[b, 0], pts_uv[b, 1], pts_uv[b, 2]],
            craters[b].astype(np.float64),
            K_inv.astype(np.float64),
            R_single.astype(np.float64),
            pos_est[b].astype(np.float64),
        )
        dust = 0.0
        pi = ((1.0 - dust) ** 3) * (float(h1_bar[b]) ** 1.5) * math.exp(-0.04 * max(0.0, tr - 3.0))
        pe = pos_est[b].astype(np.float64).copy()
        ve = vel_est[b].astype(np.float64).copy()
        inn = pm - pe[:2]
        pe[:2] += (0.75 * pi) * inn
        ve[:2] += ((0.08 * pi) / dt) * inn
        bl = [bool(latched[b])]
        u_c = compute_hjb_hover_slam_thrust(pe, ve, float(mass[b]), bl, float(t_el[b]))
        cpu_pos[b] = pe
        cpu_u[b] = u_c
    cpu_ms = ((time.perf_counter() - t0) * 1000.0) * (B / n_cpu)

    pos_err = float(np.max(np.abs(pos_out[:n_cpu] - cpu_pos)))
    u_rel_err = float(np.max(np.linalg.norm(u_out[:n_cpu] - cpu_u, axis=1) / np.maximum(np.linalg.norm(cpu_u, axis=1), 1.0)))
    speedup = cpu_ms / max(gpu_ms, 1e-6)
    per_lander_us = (gpu_ms * 1000.0) / B

    print("=== EXPERIMENT 9: C++/CUDA FUSED FLIGHT KERNEL BENCHMARK (B = 4,096 LANDERS) ===")
    print(f"CPU Python/NumPy Batch Latency (4,096 landers) : {cpu_ms:>8.2f} ms")
    print(f"GPU CUDA Fused Kernel Latency  (4,096 landers) : {gpu_ms:>8.4f} ms ({per_lander_us:.3f} us / lander)")
    print(f"Hardware Acceleration Speedup (CPU vs GPU)     : {speedup:>8.1f}x")
    print(f"Max Position Equivalence Error (FP32 vs FP64)  : {pos_err:>8.6f} m")
    print(f"Max Thrust Command Relative Error              : {u_rel_err:>8.6f}")

if __name__ == "__main__":
    main()
