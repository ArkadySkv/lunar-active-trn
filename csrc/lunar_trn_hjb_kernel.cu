#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_lunar_trn_hjb_kernel(
    const float* __restrict__ pts_uv,        // [B, 3, 40, 2]
    const float* __restrict__ craters_xyr,   // [B, 3, 3]
    const float* __restrict__ K_inv,         // [9]
    const float* __restrict__ R_cw,          // [B, 9]
    const float* __restrict__ pos_est_in,    // [B, 3]
    const float* __restrict__ vel_est_in,    // [B, 3]
    const float* __restrict__ mass_in,       // [B]
    const float* __restrict__ h1_bar,        // [B]
    const float* __restrict__ t_el_in,       // [B]
    const int*   __restrict__ latched_in,    // [B]
    float dt,
    float* __restrict__ pos_est_out,         // [B, 3]
    float* __restrict__ vel_est_out,         // [B, 3]
    float* __restrict__ u_cmd_out,           // [B, 3]
    int*   __restrict__ latched_out,         // [B]
    float* __restrict__ pi_opt_out,          // [B]
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    float px = pos_est_in[b * 3 + 0];
    float py = pos_est_in[b * 3 + 1];
    float pz = fmaxf(pos_est_in[b * 3 + 2], 0.1f);
    float vx = vel_est_in[b * 3 + 0];
    float vy = vel_est_in[b * 3 + 1];
    float vz = vel_est_in[b * 3 + 2];
    float mass = mass_in[b];
    float t_el = t_el_in[b];
    int latched = latched_in[b];

    const float* R = R_cw + b * 9;
    float R00 = R[0], R01 = R[3], R02 = R[6];
    float R10 = R[1], R11 = R[4], R12 = R[7];
    float R20 = R[2], R21 = R[5], R22 = R[8];
    float ki00 = K_inv[0], ki02 = K_inv[2], ki11 = K_inv[4], ki12 = K_inv[5];

    float c_x[3], c_y[3], c_r[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        c_x[k] = craters_xyr[b * 9 + k * 3 + 0];
        c_y[k] = craters_xyr[b * 9 + k * 3 + 1];
        c_r[k] = craters_xyr[b * 9 + k * 3 + 2];
    }

    // Zero-local-memory 6-iteration Gauss-Newton Joint 3-Crater Rim Triangulation using rsqrtf
    float est_x = px, est_y = py, trop_max = 0.0f;
    const float* uv_base = pts_uv + b * 240;

    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        float H00 = 1e-6f, H01 = 0.0f, H11 = 1e-6f, g0 = 0.0f, g1 = 0.0f, max_res = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float cxk = c_x[k], cyk = c_y[k], crk = c_r[k];
            float max_d = 3.0f * crk;
            const float* uv_k = uv_base + k * 80;
            for (int j = 0; j < 40; ++j) {
                float u = uv_k[j * 2 + 0];
                float v = uv_k[j * 2 + 1];
                float rc_x = __fmaf_rn(ki00, u, ki02);
                float rc_y = __fmaf_rn(ki11, v, ki12);
                float rw_x = __fmaf_rn(R00, rc_x, __fmaf_rn(R01, rc_y, R02));
                float rw_y = __fmaf_rn(R10, rc_x, __fmaf_rn(R11, rc_y, R12));
                float rw_z = fminf(__fmaf_rn(R20, rc_x, __fmaf_rn(R21, rc_y, R22)), -1e-4f);
                float sc = -pz / rw_z;
                float dx = __fmaf_rn(rw_x, sc, est_x) - cxk;
                float dy = __fmaf_rn(rw_y, sc, est_y) - cyk;
                float d2 = __fmaf_rn(dx, dx, dy * dy);
                if (d2 > 25.0f && d2 < max_d * max_d) {
                    float inv_d = rsqrtf(d2);
                    float dist = d2 * inv_d;
                    float ux = dx * inv_d;
                    float uy = dy * inv_d;
                    float res = dist - crk;
                    H00 = __fmaf_rn(ux, ux, H00);
                    H01 = __fmaf_rn(ux, uy, H01);
                    H11 = __fmaf_rn(uy, uy, H11);
                    g0  = __fmaf_rn(ux, -res, g0);
                    g1  = __fmaf_rn(uy, -res, g1);
                    float ares = fabsf(res);
                    if (ares > max_res) max_res = ares;
                }
            }
        }
        float det = H00 * H11 - H01 * H01;
        if (fabsf(det) > 1e-8f) {
            float inv_det = 1.0f / det;
            est_x = __fmaf_rn(H11 * g0 - H01 * g1, inv_det, est_x);
            est_y = __fmaf_rn(-H01 * g0 + H00 * g1, inv_det, est_y);
        }
        trop_max = max_res;
    }

    float dust = (pz <= 35.0f) ? fminf(0.95f, powf((35.0f - pz) * (1.0f / 35.0f), 1.5f) * 0.95f) : 0.0f;
    float om_dust = 1.0f - dust;
    float pi_opt = (om_dust * om_dust * om_dust) * powf(h1_bar[b], 1.5f) * expf(-0.04f * fmaxf(0.0f, trop_max - 3.0f));

    float inn_x = est_x - px, inn_y = est_y - py;
    px = __fmaf_rn(0.75f * pi_opt, inn_x, px);
    py = __fmaf_rn(0.75f * pi_opt, inn_y, py);
    float kv = (0.08f * pi_opt) / dt;
    vx = __fmaf_rn(kv, inn_x, vx);
    vy = __fmaf_rn(kv, inn_y, vy);

    const float g = 1.62f, v_td = -0.35f, u_brk = 5800.0f;
    float a_brk = (u_brk / fmaxf(mass, 800.0f)) - g;
    float z_ign = 1.8f + ((vz * vz - 1.35f * 1.35f) / (2.0f * a_brk)) + 0.6f;
    if (pz <= z_ign) latched = 1;

    float ux_cmd = 0.0f, uy_cmd = 0.0f, uz_cmd = 0.0f;
    if (latched == 0) {
        float fac = 1.0f + (g / a_brk);
        float A = 0.5f * g * fac, B_coef = -vz * fac, C = z_ign - pz;
        float disc = fmaxf(B_coef * B_coef - 4.0f * A * C, 0.0f);
        float t_coast = fmaxf(0.0f, (-B_coef + sqrtf(disc)) / (2.0f * A));
        float vz_ign = vz - g * t_coast;
        float t_brake = fmaxf(0.5f, (fabsf(vz_ign) - 1.35f) / a_brk + 1.8f);
        float t_rem = fmaxf(1.0f, t_coast + t_brake);
        if (t_el < 2.5f || (t_el >= 10.0f && t_el <= 10.25f)) {
            float dvx = (-px / t_rem) - vx, dvy = (-py / t_rem) - vy;
            if (hypotf(dvx, dvy) > 0.008f) {
                ux_cmd = mass * fminf(4.0f, fmaxf(-4.0f, dvx * 5.0f));
                uy_cmd = mass * fminf(4.0f, fmaxf(-4.0f, dvy * 5.0f));
            }
        }
    } else {
        float vz_ref, az_up, t_go;
        if (pz > 1.8f) {
            vz_ref = -sqrtf(2.0f * a_brk * (pz - 1.8f) + 1.35f * 1.35f);
            az_up = fminf(3.88f, fmaxf(0.0f, a_brk + 10.0f * (vz_ref - vz)));
            t_go = fmaxf(0.30f, (fabsf(vz) - 1.35f) / a_brk + 1.8f);
        } else {
            vz_ref = v_td - 0.55f * pz;
            az_up = fminf(3.88f, fmaxf(-1.2f, 14.0f * (vz_ref - vz)));
            t_go = fmaxf(0.25f, pz / (0.5f * (fabsf(vz) + 0.35f)));
        }
        float ax, ay;
        if (pz > 0.8f) {
            float inv_t = 1.0f / t_go;
            float inv_t2 = inv_t * inv_t;
            ax = fminf(4.2f, fmaxf(-4.2f, 6.0f * (-(px + vx * t_go)) * inv_t2 + 2.0f * vx * inv_t));
            ay = fminf(4.2f, fmaxf(-4.2f, 6.0f * (-(py + vy * t_go)) * inv_t2 + 2.0f * vy * inv_t));
        } else {
            ax = fminf(4.2f, fmaxf(-4.2f, -5.0f * px - 5.0f * vx));
            ay = fminf(4.2f, fmaxf(-4.2f, -5.0f * py - 5.0f * vy));
        }
        ux_cmd = mass * ax; uy_cmd = mass * ay; uz_cmd = mass * (az_up + g);
        float unorm2 = ux_cmd * ux_cmd + uy_cmd * uy_cmd + uz_cmd * uz_cmd;
        if (unorm2 > 6400.0f * 6400.0f) {
            float s = 6400.0f * rsqrtf(unorm2);
            ux_cmd *= s; uy_cmd *= s; uz_cmd *= s;
        }
    }

    pos_est_out[b * 3 + 0] = px; pos_est_out[b * 3 + 1] = py; pos_est_out[b * 3 + 2] = pz;
    vel_est_out[b * 3 + 0] = vx; vel_est_out[b * 3 + 1] = vy; vel_est_out[b * 3 + 2] = vz;
    u_cmd_out[b * 3 + 0] = ux_cmd; u_cmd_out[b * 3 + 1] = uy_cmd; u_cmd_out[b * 3 + 2] = uz_cmd;
    latched_out[b] = latched; pi_opt_out[b] = pi_opt;
}

extern "C" float benchmark_cuda_lunar_trn_hjb(
    const float* h_pts_uv, const float* h_craters, const float* h_K_inv,
    const float* h_R_cw, const float* h_pos, const float* h_vel,
    const float* h_mass, const float* h_h1, const float* h_tel,
    const int* h_latched, float dt,
    float* h_pos_out, float* h_vel_out, float* h_u_out,
    int* h_latched_out, float* h_pi_out, int B, int n_iters
) {
    float *d_pts, *d_crat, *d_Kinv, *d_Rcw, *d_pos, *d_vel, *d_mass, *d_h1, *d_tel;
    int *d_lat, *d_lat_out;
    float *d_pos_out, *d_vel_out, *d_u_out, *d_pi_out;

    cudaMalloc(&d_pts, B * 240 * sizeof(float)); cudaMalloc(&d_crat, B * 9 * sizeof(float));
    cudaMalloc(&d_Kinv, 9 * sizeof(float));      cudaMalloc(&d_Rcw, B * 9 * sizeof(float));
    cudaMalloc(&d_pos, B * 3 * sizeof(float));   cudaMalloc(&d_vel, B * 3 * sizeof(float));
    cudaMalloc(&d_mass, B * sizeof(float));      cudaMalloc(&d_h1, B * sizeof(float));
    cudaMalloc(&d_tel, B * sizeof(float));       cudaMalloc(&d_lat, B * sizeof(int));
    cudaMalloc(&d_pos_out, B * 3 * sizeof(float)); cudaMalloc(&d_vel_out, B * 3 * sizeof(float));
    cudaMalloc(&d_u_out, B * 3 * sizeof(float));   cudaMalloc(&d_lat_out, B * sizeof(int));
    cudaMalloc(&d_pi_out, B * sizeof(float));

    cudaMemcpy(d_pts, h_pts_uv, B * 240 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_crat, h_craters, B * 9 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Kinv, h_K_inv, 9 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Rcw, h_R_cw, B * 9 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos, B * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vel, h_vel, B * 3 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mass, h_mass, B * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h1, h_h1, B * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tel, h_tel, B * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_latched, B * sizeof(int), cudaMemcpyHostToDevice);

    int blocks = (B + 255) / 256;
    fused_lunar_trn_hjb_kernel<<<blocks, 256>>>(d_pts, d_crat, d_Kinv, d_Rcw, d_pos, d_vel, d_mass, d_h1, d_tel, d_lat, dt, d_pos_out, d_vel_out, d_u_out, d_lat_out, d_pi_out, B);
    cudaDeviceSynchronize();

    cudaEvent_t st, sp; cudaEventCreate(&st); cudaEventCreate(&sp);
    cudaEventRecord(st);
    for (int it = 0; it < n_iters; ++it) {
        fused_lunar_trn_hjb_kernel<<<blocks, 256>>>(d_pts, d_crat, d_Kinv, d_Rcw, d_pos, d_vel, d_mass, d_h1, d_tel, d_lat, dt, d_pos_out, d_vel_out, d_u_out, d_lat_out, d_pi_out, B);
    }
    cudaEventRecord(sp); cudaEventSynchronize(sp);
    float ms = 0.0f; cudaEventElapsedTime(&ms, st, sp);
    cudaMemcpy(h_pos_out, d_pos_out, B * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vel_out, d_vel_out, B * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_u_out, d_u_out, B * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_latched_out, d_lat_out, B * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pi_out, d_pi_out, B * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_pts); cudaFree(d_crat); cudaFree(d_Kinv); cudaFree(d_Rcw);
    cudaFree(d_pos); cudaFree(d_vel); cudaFree(d_mass); cudaFree(d_h1); cudaFree(d_tel);
    cudaFree(d_lat); cudaFree(d_pos_out); cudaFree(d_vel_out); cudaFree(d_u_out);
    cudaFree(d_lat_out); cudaFree(d_pi_out);
    return ms / (float)n_iters;
}
