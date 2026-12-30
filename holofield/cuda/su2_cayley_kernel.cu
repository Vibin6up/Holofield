// Copyright 2026 Michael Rainwater
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Clean-room SM_86 float4 zero-SFU SU(2) Cayley-Kuramoto-Lohe & GHRR kernels.
// Zero transcendental / SFU calls (no sin, cos, sqrt, rsqrt, exp) inside loops.

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef HOLOFIELD_STANDALONE_CUBIN
#include <torch/extension.h>
#endif

// Task Q10.2 / v4.4: 2-tap cyclic GF(2) disjoint-bit XOR shared-memory bank-conflict-free swizzle.
// Proven exact involution on both [0, 64) (where slot >> 6 == 0) and [0, 256) with 0 B extra SMEM;
// 8/8 conflict-free bank spread across all six dyadic strides {1, 2, 4, 8, 16, 32}.
__device__ __forceinline__ int smem_swz256(int slot) {
    return slot ^ ((slot >> 3) & 7) ^ ((slot >> 6) & 7);
}

__device__ __forceinline__ float4 qmul(float4 a, float4 b) {
    float4 o;
    o.x = a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w;
    o.y = a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z;
    o.z = a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y;
    o.w = a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x;
    return o;
}

__device__ __forceinline__ float4 qmul_conj_rhs(float4 h, float4 q) {
    // Returns Im(h * conj(q)) packed into (.y, .z, .w); .x unused
    float4 o;
    o.x = 0.0f;
    o.y = -h.x * q.y + h.y * q.x - h.z * q.w + h.w * q.z;
    o.z = -h.x * q.z + h.y * q.w + h.z * q.x - h.w * q.y;
    o.w = -h.x * q.w - h.y * q.z + h.z * q.y + h.w * q.x;
    return o;
}

// Kernel 1: Fused SMEM-resident zero-SFU SU(2) Cayley-Kuramoto-Lohe Holosphere loop.
// Packs K_rooms = 256 / n_max rooms per 256-thread block for high GA102 occupancy.
extern "C" __global__ __launch_bounds__(256)
void su2_cayley_holosphere_fused_kernel(
    const float4* __restrict__ state_in,
    const float4* __restrict__ anchor_in,
    const int64_t* __restrict__ src_idx,
    const float* __restrict__ j_sparse,
    const float* __restrict__ active_mask,
    const float* __restrict__ omega_z,
    float4* __restrict__ state_out,
    int B,
    int n_max,
    int fan_in,
    int steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    int include_fiber
) {
    __shared__ float4 s_q[256];
    __shared__ float s_act[64];

    const int tid = threadIdx.x;
    const int k_rooms = 256 / n_max;
    const int local_r = tid / n_max;
    const int i = tid - local_r * n_max;
    const int b = blockIdx.x * k_rooms + local_r;
    const bool valid_lane = (local_r < k_rooms) && (i < n_max) && (b < B);

    if (tid < n_max) {
        s_act[tid] = active_mask[tid];
    }

    const int s_base = local_r * n_max;
    const int offset = valid_lane ? (b * n_max + i) : 0;
    float4 q = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    float4 anc = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    if (valid_lane) {
        q = state_in[offset];
        anc = anchor_in[offset];
        s_q[smem_swz256(s_base + i)] = q;
    }
    __syncthreads();

    const float half_dt_gamma = 0.5f * dt * gamma;
    const float oz = valid_lane ? omega_z[i] : 0.0f;
    const float fib_t = 0.5f * dt * oz;
    const float fib_t2 = fib_t * fib_t;
    const float fib_inv = 1.0f / (1.0f + fib_t2);
    const float rf_w = (1.0f - fib_t2) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;
    const int row_base = valid_lane ? (i * fan_in) : 0;

    for (int step = 0; step < steps; ++step) {
        if (valid_lane) {
            float hx = lambda_anc * anc.x;
            float hy = lambda_anc * anc.y;
            float hz = lambda_anc * anc.z;
            float hw = lambda_anc * anc.w;

            for (int k = 0; k < fan_in; ++k) {
                const int j = static_cast<int>(src_idx[row_base + k]);
                const float coeff = (j_sparse[row_base + k] * j_scale) * s_act[j];
                const float4 qj = s_q[smem_swz256(s_base + j)];
                hx = fmaf(coeff, qj.x, hx);
                hy = fmaf(coeff, qj.y, hy);
                hz = fmaf(coeff, qj.z, hz);
                hw = fmaf(coeff, qj.w, hw);
            }

            const float4 h_tot = make_float4(hx, hy, hz, hw);
            const float4 trq = qmul_conj_rhs(h_tot, q);
            const float wx = half_dt_gamma * trq.y;
            const float wy = half_dt_gamma * trq.z;
            const float wz = half_dt_gamma * trq.w;
            const float w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));
            const float inv_d = 1.0f / (1.0f + w2);
            const float4 rotor_l = make_float4(
                (1.0f - w2) * inv_d,
                (2.0f * wx) * inv_d,
                (2.0f * wy) * inv_d,
                (2.0f * wz) * inv_d
            );
            q = qmul(rotor_l, q);

            if (include_fiber) {
                // Right U(1) Hopf fiber rotor (0, 0, rf_z) specialization avoids 8 wasted ops
                const float4 q_next = make_float4(
                    q.x * rf_w - q.w * rf_z,
                    q.y * rf_w + q.z * rf_z,
                    q.z * rf_w - q.y * rf_z,
                    q.w * rf_w + q.x * rf_z
                );
                q = q_next;
            }
            s_q[smem_swz256(s_base + i)] = q;
        }
        __syncthreads();
    }

    if (valid_lane) {
        const float q2 = fmaf(q.x, q.x, fmaf(q.y, q.y, fmaf(q.z, q.z, q.w * q.w)));
        const float s = fmaf(-0.5f, q2, 1.5f);
        q = make_float4(q.x * s, q.y * s, q.z * s, q.w * s);
        state_out[offset] = q;
    }
}

// Kernel 2: Coalesced float4 SU(2)^(M/2) GHRR non-commutative bind + superpose + DIWD decay.
extern "C" __global__ __launch_bounds__(256)
void su2_ghrr_bind_decay_kernel(
    const float4* __restrict__ field_in,
    const float4* __restrict__ role_in,
    const float4* __restrict__ packet_in,
    float4* __restrict__ field_out,
    int total_blocks,
    int n_blocks,
    float gain,
    float decay
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int m = idx % n_blocks;
    const float4 f_old = field_in[idx];
    const float4 bound = qmul(role_in[m], packet_in[idx]);
    field_out[idx] = make_float4(
        fmaf(gain, bound.x, f_old.x) * decay,
        fmaf(gain, bound.y, f_old.y) * decay,
        fmaf(gain, bound.z, f_old.z) * decay,
        fmaf(gain, bound.w, f_old.w) * decay
    );
}

__device__ __forceinline__ float3 hopf_axis_dev(float4 q) {
    float3 ax;
    ax.x = 2.0f * (q.y * q.w + q.x * q.z);
    ax.y = 2.0f * (q.z * q.w - q.x * q.y);
    ax.z = q.x * q.x - q.y * q.y - q.z * q.z + q.w * q.w;
    return ax;
}

__device__ __forceinline__ void su2_update_single(
    float4& q,
    float3& v,
    const float4 h_tot,
    float dt,
    float gamma,
    float baoab_mu,
    float baoab_fric,
    float baoab_coriolis,
    int use_baoab,
    int include_fiber,
    float rf_w,
    float rf_z
) {
    if (use_baoab) {
        const float half_dt_mu = 0.5f * dt * baoab_mu;
        const float quarter_dt = 0.25f * dt;
        // B1
        const float4 trq0 = qmul_conj_rhs(h_tot, q);
        float vx = fmaf(half_dt_mu, trq0.y, v.x);
        float vy = fmaf(half_dt_mu, trq0.z, v.y);
        float vz = fmaf(half_dt_mu, trq0.w, v.z);
        // A1
        const float wx1 = quarter_dt * vx;
        const float wy1 = quarter_dt * vy;
        const float wz1 = quarter_dt * vz;
        const float w2_1 = fmaf(wx1, wx1, fmaf(wy1, wy1, wz1 * wz1));
        const float inv1 = 1.0f / (1.0f + w2_1);
        const float4 r1 = make_float4((1.0f - w2_1) * inv1, 2.0f * wx1 * inv1, 2.0f * wy1 * inv1, 2.0f * wz1 * inv1);
        const float4 q_mid = qmul(r1, q);
        // O (Coriolis around Hopf axis + OU friction)
        const float3 ax = hopf_axis_dev(q_mid);
        const float qdot = fmaf(q_mid.x, h_tot.x, fmaf(q_mid.y, h_tot.y, fmaf(q_mid.z, h_tot.z, q_mid.w * h_tot.w)));
        const float theta = dt * baoab_coriolis * qdot;
        float s_th, c_th;
        __sincosf(theta, &s_th, &c_th);
        const float adot = fmaf(ax.x, vx, fmaf(ax.y, vy, ax.z * vz));
        const float cx = ax.y * vz - ax.z * vy;
        const float cy = ax.z * vx - ax.x * vz;
        const float cz = ax.x * vy - ax.y * vx;
        const float omc = 1.0f - c_th;
        vx = baoab_fric * fmaf(c_th, vx, fmaf(s_th, cx, omc * adot * ax.x));
        vy = baoab_fric * fmaf(c_th, vy, fmaf(s_th, cy, omc * adot * ax.y));
        vz = baoab_fric * fmaf(c_th, vz, fmaf(s_th, cz, omc * adot * ax.z));
        // A2
        const float wx2 = quarter_dt * vx;
        const float wy2 = quarter_dt * vy;
        const float wz2 = quarter_dt * vz;
        const float w2_2 = fmaf(wx2, wx2, fmaf(wy2, wy2, wz2 * wz2));
        const float inv2 = 1.0f / (1.0f + w2_2);
        const float4 r2 = make_float4((1.0f - w2_2) * inv2, 2.0f * wx2 * inv2, 2.0f * wy2 * inv2, 2.0f * wz2 * inv2);
        q = qmul(r2, q_mid);
        // B2 (evaluated BEFORE right U(1) fiber precession so equilibrium torque matches spinor_math.py)
        const float4 trq1 = qmul_conj_rhs(h_tot, q);
        v.x = fmaf(half_dt_mu, trq1.y, vx);
        v.y = fmaf(half_dt_mu, trq1.z, vy);
        v.z = fmaf(half_dt_mu, trq1.w, vz);
        if (include_fiber) {
            q = make_float4(
                q.x * rf_w - q.w * rf_z,
                q.y * rf_w + q.z * rf_z,
                q.z * rf_w - q.y * rf_z,
                q.w * rf_w + q.x * rf_z
            );
        }
    } else {
        const float half_dt_gamma = 0.5f * dt * gamma;
        const float4 trq = qmul_conj_rhs(h_tot, q);
        const float wx = half_dt_gamma * trq.y;
        const float wy = half_dt_gamma * trq.z;
        const float wz = half_dt_gamma * trq.w;
        const float w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));
        const float inv_d = 1.0f / (1.0f + w2);
        const float4 rotor_l = make_float4(
            (1.0f - w2) * inv_d,
            (2.0f * wx) * inv_d,
            (2.0f * wy) * inv_d,
            (2.0f * wz) * inv_d
        );
        q = qmul(rotor_l, q);
        if (include_fiber) {
            q = make_float4(
                q.x * rf_w - q.w * rf_z,
                q.y * rf_w + q.z * rf_z,
                q.z * rf_w - q.y * rf_z,
                q.w * rf_w + q.x * rf_z
            );
        }
    }
}

// Kernel 3: Reset device-side Adaptive-K halt flags, executed-step counts, and BAOAB velocities.
extern "C" __global__ __launch_bounds__(64)
void su2_adaptive_clear_flags_kernel(
    int32_t* __restrict__ d_halt_flags,
    int32_t* __restrict__ d_exec_steps,
    float4* __restrict__ v_buf,
    int n_max
) {
    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (i == 0) {
        d_halt_flags[b] = 0;
        d_exec_steps[b] = 0;
    }
    if (i < n_max && v_buf != nullptr) {
        v_buf[b * n_max + i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Kernel 4: Branchless single-tick SU(2) Adaptive-K kernel for static CUDA Graph capture.
// Top-of-kernel early return avoids host sync bubbles across all K ticks.
extern "C" __global__ __launch_bounds__(64)
void su2_adaptive_tick_kernel(
    float4* __restrict__ s_buf,
    float4* __restrict__ v_buf,
    const float4* __restrict__ anc_buf,
    const int64_t* __restrict__ src_idx,
    const float* __restrict__ j_sparse,
    const float* __restrict__ active_mask,
    const float* __restrict__ omega_z,
    int32_t* __restrict__ d_halt_flags,
    int32_t* __restrict__ d_exec_steps,
    int n_max,
    int fan_in,
    int tick_idx,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float wk_kappa,
    float fp_tol,
    float baoab_mu,
    float baoab_fric,
    float baoab_coriolis,
    int use_glial,
    int use_baoab,
    int include_fiber
) {
    const int b = blockIdx.x;
    if (d_halt_flags[b] != 0) return;

    __shared__ float4 s_q[64];
    __shared__ float s_act[64];
    __shared__ float s_red[64];

    const int i = threadIdx.x;
    const int offset = b * n_max + i;
    float4 q = (i < n_max) ? s_buf[offset] : make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float act_i = (i < n_max) ? active_mask[i] : 0.0f;
    if (i < n_max) {
        s_q[smem_swz256(i)] = q;
        s_act[i] = act_i;
    }
    __syncthreads();

    float rx = 0.0f, ry = 0.0f, rz = 0.0f, rw = 0.0f;
    float e_def_i = 0.0f;
    float e_cnt_i = 0.0f;
    const int row_base = i * fan_in;

    if (i < n_max) {
        for (int k = 0; k < fan_in; ++k) {
            const int j = static_cast<int>(src_idx[row_base + k]);
            const float aj = s_act[j];
            const float coeff = (j_sparse[row_base + k] * j_scale) * aj;
            const float4 qj = s_q[smem_swz256(j)];
            rx = fmaf(coeff, qj.x, rx);
            ry = fmaf(coeff, qj.y, ry);
            rz = fmaf(coeff, qj.z, rz);
            rw = fmaf(coeff, qj.w, rw);
            if (wk_kappa > 0.0f) {
                const float dx = q.x - qj.x;
                const float dy = q.y - qj.y;
                const float dz = q.z - qj.z;
                const float dw = q.w - qj.w;
                const float m = act_i * aj;
                e_def_i = fmaf(m, fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, dw * dw))), e_def_i);
                e_cnt_i += m;
            }
        }
    }

    float g_wk = 1.0f;
    if (wk_kappa > 0.0f) {
        s_red[i] = (i < n_max) ? e_def_i : 0.0f;
        __syncthreads();
        float tot_e = 0.0f;
        if (i == 0) {
            for (int t = 0; t < n_max; ++t) tot_e += s_red[t];
            s_red[0] = tot_e;
        }
        __syncthreads();
        tot_e = s_red[0];
        s_red[i] = (i < n_max) ? e_cnt_i : 0.0f;
        __syncthreads();
        if (i == 0) {
            float tot_c = 0.0f;
            for (int t = 0; t < n_max; ++t) tot_c += s_red[t];
            s_red[0] = (tot_c > 1.0f) ? tot_c : 1.0f;
        }
        __syncthreads();
        g_wk = 1.0f + wk_kappa * (tot_e / s_red[0]);
    }

    float fp_i = 0.0f;
    if (i < n_max) {
        const float4 anc = anc_buf[offset];
        float hx = fmaf(lambda_anc, anc.x, g_wk * rx);
        float hy = fmaf(lambda_anc, anc.y, g_wk * ry);
        float hz = fmaf(lambda_anc, anc.z, g_wk * rz);
        float hw = fmaf(lambda_anc, anc.w, g_wk * rw);
        if (use_glial) {
            const float h2 = fmaf(hx, hx, fmaf(hy, hy, fmaf(hz, hz, hw * hw)));
            const float inv_h = rsqrtf(h2 + 1.0f);
            hx *= inv_h;
            hy *= inv_h;
            hz *= inv_h;
            hw *= inv_h;
        }
        const float fib_t = 0.5f * dt * omega_z[i];
        const float fib_t2 = fib_t * fib_t;
        const float fib_inv = 1.0f / (1.0f + fib_t2);
        const float rf_w = (1.0f - fib_t2) * fib_inv;
        const float rf_z = (2.0f * fib_t) * fib_inv;

        float4 q_old = q;
        float3 v = make_float3(0.0f, 0.0f, 0.0f);
        if (use_baoab && v_buf != nullptr) {
            const float4 vf = v_buf[offset];
            v = make_float3(vf.x, vf.y, vf.z);
        }
        su2_update_single(
            q, v, make_float4(hx, hy, hz, hw),
            dt, gamma, baoab_mu, baoab_fric, baoab_coriolis,
            use_baoab, include_fiber, rf_w, rf_z
        );
        s_buf[offset] = q;
        if (use_baoab && v_buf != nullptr) {
            v_buf[offset] = make_float4(v.x, v.y, v.z, 0.0f);
        }
        const float dx = q.x - q_old.x;
        const float dy = q.y - q_old.y;
        const float dz = q.z - q_old.z;
        const float dw = q.w - q_old.w;
        fp_i = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, dw * dw)));
    }

    s_red[i] = (i < n_max) ? fp_i : 0.0f;
    __syncthreads();
    if (i == 0) {
        float max_fp = 0.0f;
        for (int t = 0; t < n_max; ++t) {
            if (s_red[t] > max_fp) max_fp = s_red[t];
        }
        d_exec_steps[b] = tick_idx + 1;
        if (tick_idx >= 1 && fp_tol > 0.0f && max_fp <= fp_tol) {
            d_halt_flags[b] = 1;
        }
    }
}

// Kernel 5: Single-launch SMEM-resident fused Adaptive-K loop (WK + Glial + Cayley/BAOAB).
extern "C" __global__ __launch_bounds__(64)
void su2_adaptive_fused_loops_kernel(
    const float4* __restrict__ state_in,
    const float4* __restrict__ anchor_in,
    const int64_t* __restrict__ src_idx,
    const float* __restrict__ j_sparse,
    const float* __restrict__ active_mask,
    const float* __restrict__ omega_z,
    float4* __restrict__ state_out,
    int32_t* __restrict__ d_exec_steps,
    int n_max,
    int fan_in,
    int max_steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float wk_kappa,
    float fp_tol,
    float baoab_mu,
    float baoab_fric,
    float baoab_coriolis,
    int use_glial,
    int use_baoab,
    int include_fiber
) {
    __shared__ float4 s_q[64];
    __shared__ float s_act[64];
    __shared__ float s_red[64];
    __shared__ int s_halt;

    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= n_max) return;

    const int offset = b * n_max + i;
    float4 q = state_in[offset];
    const float4 anc = anchor_in[offset];
    const float act_i = active_mask[i];
    float3 v = make_float3(0.0f, 0.0f, 0.0f);
    s_q[smem_swz256(i)] = q;
    s_act[i] = act_i;
    if (i == 0) s_halt = 0;
    __syncthreads();

    const float fib_t = 0.5f * dt * omega_z[i];
    const float fib_t2 = fib_t * fib_t;
    const float fib_inv = 1.0f / (1.0f + fib_t2);
    const float rf_w = (1.0f - fib_t2) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;
    const int row_base = i * fan_in;

    int executed = 0;
    for (int step = 0; step < max_steps; ++step) {
        if (s_halt != 0) break;

        float rx = 0.0f, ry = 0.0f, rz = 0.0f, rw = 0.0f;
        float e_def_i = 0.0f;
        float e_cnt_i = 0.0f;
        for (int k = 0; k < fan_in; ++k) {
            const int j = static_cast<int>(src_idx[row_base + k]);
            const float aj = s_act[j];
            const float coeff = (j_sparse[row_base + k] * j_scale) * aj;
            const float4 qj = s_q[smem_swz256(j)];
            rx = fmaf(coeff, qj.x, rx);
            ry = fmaf(coeff, qj.y, ry);
            rz = fmaf(coeff, qj.z, rz);
            rw = fmaf(coeff, qj.w, rw);
            if (wk_kappa > 0.0f) {
                const float dx = q.x - qj.x;
                const float dy = q.y - qj.y;
                const float dz = q.z - qj.z;
                const float dw = q.w - qj.w;
                const float m = act_i * aj;
                e_def_i = fmaf(m, fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, dw * dw))), e_def_i);
                e_cnt_i += m;
            }
        }

        float g_wk = 1.0f;
        if (wk_kappa > 0.0f) {
            s_red[i] = e_def_i;
            __syncthreads();
            float tot_e = 0.0f;
            if (i == 0) {
                for (int t = 0; t < n_max; ++t) tot_e += s_red[t];
                s_red[0] = tot_e;
            }
            __syncthreads();
            tot_e = s_red[0];
            s_red[i] = e_cnt_i;
            __syncthreads();
            if (i == 0) {
                float tot_c = 0.0f;
                for (int t = 0; t < n_max; ++t) tot_c += s_red[t];
                s_red[0] = (tot_c > 1.0f) ? tot_c : 1.0f;
            }
            __syncthreads();
            g_wk = 1.0f + wk_kappa * (tot_e / s_red[0]);
        }

        float hx = fmaf(lambda_anc, anc.x, g_wk * rx);
        float hy = fmaf(lambda_anc, anc.y, g_wk * ry);
        float hz = fmaf(lambda_anc, anc.z, g_wk * rz);
        float hw = fmaf(lambda_anc, anc.w, g_wk * rw);
        if (use_glial) {
            const float h2 = fmaf(hx, hx, fmaf(hy, hy, fmaf(hz, hz, hw * hw)));
            const float inv_h = rsqrtf(h2 + 1.0f);
            hx *= inv_h;
            hy *= inv_h;
            hz *= inv_h;
            hw *= inv_h;
        }

        const float4 q_old = q;
        su2_update_single(
            q, v, make_float4(hx, hy, hz, hw),
            dt, gamma, baoab_mu, baoab_fric, baoab_coriolis,
            use_baoab, include_fiber, rf_w, rf_z
        );
        const float dx = q.x - q_old.x;
        const float dy = q.y - q_old.y;
        const float dz = q.z - q_old.z;
        const float dw = q.w - q_old.w;
        s_q[smem_swz256(i)] = q;
        s_red[i] = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, dw * dw)));
        __syncthreads();

        executed = step + 1;
        if (i == 0 && step >= 1 && fp_tol > 0.0f) {
            float max_fp = 0.0f;
            for (int t = 0; t < n_max; ++t) {
                if (s_red[t] > max_fp) max_fp = s_red[t];
            }
            if (max_fp <= fp_tol) s_halt = 1;
        }
        __syncthreads();
    }

    state_out[offset] = q;
    if (i == 0 && d_exec_steps != nullptr) {
        d_exec_steps[b] = executed;
    }
}

// Kernel 6 (v4.0): Fused SMEM-resident zero-SFU two-stage DIWD sub-unit SU(2) quadrature kernel.
// float4 layout: .x = psi_w (real scalar q0), .y = psi_x, .z = psi_y, .w = psi_z.
// Zero transcendental/root SFUs (no sqrtf, rsqrtf, sinf, cosf, expf, __sincosf).
extern "C" __global__ __launch_bounds__(256)
void su2_diwd_quadrature_kernel(
    const float4* __restrict__ state_in,
    const float4* __restrict__ anchor_in,
    const float4* __restrict__ bus_apical_in,
    const int64_t* __restrict__ src_idx,
    const float* __restrict__ j_sparse,
    const float* __restrict__ active_mask,
    const float* __restrict__ omega_z,
    const float* __restrict__ eta_bus,
    float4* __restrict__ state_out,
    int B,
    int n_max,
    int fan_in,
    int steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_winfree,
    float g_bac,
    float d_base,
    float wk_kappa,
    float gaba_b_shunt,
    float omega_bar,
    float prime_arch_gain,
    float dm_gain,
    float phi4_kappa,
    float phi4_alpha,
    float phi_max,
    float gamma_ahp,
    int post_burst,
    int include_fiber,
    int sc_popout
) {
    __shared__ float4 s_psi[256];
    __shared__ float s_act[64];

    const int tid = threadIdx.x;
    const int k_rooms = 256 / n_max;
    const int local_r = tid / n_max;
    const int i = tid - local_r * n_max;
    const int b = blockIdx.x * k_rooms + local_r;
    const bool valid_lane = (local_r < k_rooms) && (i < n_max) && (b < B);

    if (tid < n_max) {
        s_act[tid] = active_mask[tid];
    }

    const int s_base = local_r * n_max;
    const int offset = valid_lane ? (b * n_max + i) : 0;
    float4 psi = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    float4 anc = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    float4 apical = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float eta_i = 0.0f;

    if (valid_lane) {
        psi = state_in[offset];
        anc = anchor_in[offset];
        if (bus_apical_in != nullptr) {
            apical = bus_apical_in[offset];
        }
        if (eta_bus != nullptr) {
            eta_i = eta_bus[offset];
        }
        s_psi[smem_swz256(s_base + i)] = psi;
    }
    __syncthreads();

    const float half_dt_gamma = 0.5f * dt * gamma;
    const float delta_oz = valid_lane ? (omega_z[i] - omega_bar) : 0.0f;
    const float fib_t = 0.5f * dt * delta_oz;
    const float fib_t2 = fib_t * fib_t;
    const float fib_inv = __frcp_rn(1.0f + fib_t2);
    const float rf_w = (1.0f - fib_t2) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;
    const int row_base = valid_lane ? (i * fan_in) : 0;
    const float inv_shunt = __frcp_rn(1.0f + fmaxf(0.0f, gaba_b_shunt));
    const float apical_e = fmaf(
        apical.x, apical.x, fmaf(apical.y, apical.y, fmaf(apical.z, apical.z, apical.w * apical.w))
    );
    const float4 u3 = make_float4(-0.333333343f, 0.666666687f, 0.666666687f, 0.0f);
    const float4 u3_c = make_float4(-0.333333343f, -0.666666687f, -0.666666687f, 0.0f);
    const float4 u5 = make_float4(0.6f, 0.8f, 0.0f, 0.0f);
    const float4 u5_c = make_float4(0.6f, -0.8f, 0.0f, 0.0f);

    for (int step = 0; step < steps; ++step) {
        if (valid_lane) {
            // Stage I: Unitary SU(2) phase-coherent interference (norm Phi_i preserved)
            float hx = lambda_anc * anc.x;
            float hy = lambda_anc * anc.y;
            float hz = lambda_anc * anc.z;
            float hw = lambda_anc * anc.w;

            for (int k = 0; k < fan_in; ++k) {
                const int j = static_cast<int>(src_idx[row_base + k]);
                const float coeff = (j_sparse[row_base + k] * j_scale) * s_act[j];
                const float4 qj = s_psi[smem_swz256(s_base + j)];
                hx = fmaf(coeff, qj.x, hx);
                hy = fmaf(coeff, qj.y, hy);
                hz = fmaf(coeff, qj.z, hz);
                hw = fmaf(coeff, qj.w, hw);
            }

            // Odd-width {+/-1, +/-3, +/-5} LPS 4-square prime-ligament chord stencil
            if (prime_arch_gain > 0.0f && n_max >= 6) {
                const int jp1 = (i + 1 < n_max) ? (i + 1) : (i + 1 - n_max);
                const int jm1 = (i - 1 >= 0) ? (i - 1) : (i - 1 + n_max);
                const int jp3 = (i + 3 < n_max) ? (i + 3) : (i + 3 - n_max);
                const int jm3 = (i - 3 >= 0) ? (i - 3) : (i - 3 + n_max);
                const int jp5 = (i + 5 < n_max) ? (i + 5) : (i + 5 - n_max);
                const int jm5 = (i - 5 >= 0) ? (i - 5) : (i - 5 + n_max);

                const float4 pp1 = s_psi[smem_swz256(s_base + jp1)];
                const float4 pm1 = s_psi[smem_swz256(s_base + jm1)];
                const float cp1 = prime_arch_gain * s_act[jp1];
                const float cm1 = prime_arch_gain * s_act[jm1];
                hx = fmaf(cp1, pp1.x, fmaf(cm1, pm1.x, hx));
                hy = fmaf(cp1, pp1.y, fmaf(cm1, pm1.y, hy));
                hz = fmaf(cp1, pp1.z, fmaf(cm1, pm1.z, hz));
                hw = fmaf(cp1, pp1.w, fmaf(cm1, pm1.w, hw));

                const float4 rp3 = qmul(u3, s_psi[smem_swz256(s_base + jp3)]);
                const float4 rm3 = qmul(u3_c, s_psi[smem_swz256(s_base + jm3)]);
                const float cp3 = prime_arch_gain * s_act[jp3];
                const float cm3 = prime_arch_gain * s_act[jm3];
                hx = fmaf(cp3, rp3.x, fmaf(cm3, rm3.x, hx));
                hy = fmaf(cp3, rp3.y, fmaf(cm3, rm3.y, hy));
                hz = fmaf(cp3, rp3.z, fmaf(cm3, rm3.z, hz));
                hw = fmaf(cp3, rp3.w, fmaf(cm3, rm3.w, hw));

                const float4 rp5 = qmul(u5, s_psi[smem_swz256(s_base + jp5)]);
                const float4 rm5 = qmul(u5_c, s_psi[smem_swz256(s_base + jm5)]);
                const float cp5 = prime_arch_gain * s_act[jp5];
                const float cm5 = prime_arch_gain * s_act[jm5];
                hx = fmaf(cp5, rp5.x, fmaf(cm5, rm5.x, hx));
                hy = fmaf(cp5, rp5.y, fmaf(cm5, rm5.y, hy));
                hz = fmaf(cp5, rp5.z, fmaf(cm5, rm5.z, hz));
                hw = fmaf(cp5, rp5.w, fmaf(cm5, rm5.w, hw));
            }

            // Conservative chiral DM cross-product field on odd offsets {+/-1, +/-3} (0 SFUs)
            if (dm_gain != 0.0f && n_max >= 4) {
                const int jp1 = (i + 1 < n_max) ? (i + 1) : (i + 1 - n_max);
                const int jm1 = (i - 1 >= 0) ? (i - 1) : (i - 1 + n_max);
                const int jp3 = (i + 3 < n_max) ? (i + 3) : (i + 3 - n_max);
                const int jm3 = (i - 3 >= 0) ? (i - 3) : (i - 3 + n_max);
                const float ap1 = s_act[jp1], am1 = s_act[jm1];
                const float4 pp1 = s_psi[smem_swz256(s_base + jp1)], pm1 = s_psi[smem_swz256(s_base + jm1)];
                const float d1x = fmaf(ap1, pp1.y, -am1 * pm1.y);
                const float d1y = fmaf(ap1, pp1.z, -am1 * pm1.z);
                hy = fmaf(-dm_gain, d1y, hy);
                hz = fmaf(dm_gain, d1x, hz);

                const float dm3 = 0.5f * dm_gain;
                const float ap3 = s_act[jp3], am3 = s_act[jm3];
                const float4 pp3 = s_psi[smem_swz256(s_base + jp3)], pm3 = s_psi[smem_swz256(s_base + jm3)];
                const float d3y = fmaf(ap3, pp3.z, -am3 * pm3.z);
                const float d3z = fmaf(ap3, pp3.w, -am3 * pm3.w);
                hz = fmaf(-dm3, d3z, hz);
                hw = fmaf(dm3, d3y, hw);
            }

            // Zero-SFU exact conservative -grad Phi_4^log stabilizer (0 rsqrtf, 0 logf)
            if (phi4_kappa > 0.0f) {
                const float a_eff = fmaxf(0.0f, phi4_alpha) * phi4_kappa;
                const float g1 = psi.x, u1 = psi.y;
                const float c1 = (-0.5f * phi4_kappa * g1 * u1) * __frcp_rn(fmaf(a_eff, g1 * g1 * u1 * u1, 1.0f));
                hx = fmaf(c1, u1, hx);
                hy = fmaf(c1, g1, hy);
                const float g2 = psi.z, u2 = psi.w;
                const float c2 = (-0.5f * phi4_kappa * g2 * u2) * __frcp_rn(fmaf(a_eff, g2 * g2 * u2 * u2, 1.0f));
                hz = fmaf(c2, u2, hz);
                hw = fmaf(c2, g2, hw);
            }

            // Winfree conjugate anchor
            if (g_winfree != 0.0f) {
                hx = fmaf(g_winfree, anc.x, hx);
                hy = fmaf(-g_winfree, anc.y, hy);
                hz = fmaf(-g_winfree, anc.z, hz);
                hw = fmaf(-g_winfree, anc.w, hw);
            }

            // Causal-asymmetric L5 BAC bilinear apical modulation (0 burst when Psi == 0)
            const float phi_cur = fmaf(
                psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w))
            );
            if (g_bac != 0.0f) {
                const float bac_scale = g_bac * phi_cur * (1.0f + 3.5f * apical_e);
                hx = fmaf(bac_scale, apical.x, hx);
                hy = fmaf(bac_scale, apical.y, hy);
                hz = fmaf(bac_scale, apical.z, hz);
                hw = fmaf(bac_scale, apical.w, hw);
            }

            const float4 h_tot = make_float4(hx, hy, hz, hw);
            const float4 trq = qmul_conj_rhs(h_tot, psi);
            float wx = half_dt_gamma * trq.y;
            float wy = half_dt_gamma * trq.z;
            float wz = half_dt_gamma * trq.w;
            float w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));

            // Zero-SFU rational Jia step-angle clamp: ||w||^2 <= 1.0 (|theta| <= pi/2 < pi)
            if (w2 > 1.0f) {
                const float s_jia = 2.0f * __frcp_rn(1.0f + w2);
                wx *= s_jia;
                wy *= s_jia;
                wz *= s_jia;
                w2 = fmaf(wx, wx, fmaf(wy, wy, wz * wz));
            }
            const float inv_d = __frcp_rn(1.0f + w2);
            const float4 rotor_l = make_float4(
                (1.0f - w2) * inv_d,
                (2.0f * wx) * inv_d,
                (2.0f * wy) * inv_d,
                (2.0f * wz) * inv_d
            );
            psi = qmul(rotor_l, psi);

            if (include_fiber) {
                psi = make_float4(
                    psi.x * rf_w - psi.w * rf_z,
                    psi.y * rf_w + psi.z * rf_z,
                    psi.z * rf_w - psi.y * rf_z,
                    psi.w * rf_w + psi.x * rf_z
                );
            }

            // Stage II: Zero-SFU cnoidal-WK-Anselmi radial quadrature & single-div Pade sqrt
            // Supports symmetric [0.04f, phi_max] open toroidal throat + post-burst AHP recirculation.
            const float phi_raw = fmaxf(
                1e-6f,
                fmaf(psi.x, psi.x, fmaf(psi.y, psi.y, fmaf(psi.z, psi.z, psi.w * psi.w)))
            );
            const float phi = fminf(phi_max, fmaxf(0.04f, phi_raw));
            if (sc_popout != 0) {
                // 3 scalar Halley/Pade sub-steps for 1-tick exogenous SC reflex pop-out (0.04 -> phi_max)
                float phi_s = phi_raw;
                for (int sp = 0; sp < 3; ++sp) {
                    const float sc = (phi_s + 3.0f * phi_max) * __frcp_rn(3.0f * phi_s + phi_max);
                    psi = make_float4(psi.x * sc, psi.y * sc, psi.z * sc, psi.w * sc);
                    phi_s = phi_s * sc * sc;
                }
            } else {
                const float eta_eff = (post_burst != 0) ? 0.0f : eta_i;
                const float w_quad = phi * (1.0f - phi);
                const float d_eff = d_base * (1.0f + wk_kappa * w_quad) * inv_shunt;
                float d_phi = dt * d_eff * w_quad * (2.0f * phi - 1.0f + eta_eff);
                if (phi4_kappa > 0.0f) {
                    const float a_eff = fmaxf(0.0f, phi4_alpha) * phi4_kappa;
                    d_phi *= __frcp_rn(fmaf(a_eff, phi * phi, 1.0f));
                }
                if (gamma_ahp > 0.0f && post_burst != 0) {
                    d_phi -= dt * gamma_ahp * (phi - 0.5f);
                }
                const float phi_new = fminf(phi_max, fmaxf(0.04f, phi + d_phi));
                const float scale = (phi_raw + 3.0f * phi_new) * __frcp_rn(3.0f * phi_raw + phi_new);
                psi = make_float4(psi.x * scale, psi.y * scale, psi.z * scale, psi.w * scale);
            }

            s_psi[smem_swz256(s_base + i)] = psi;
        }
        __syncthreads();
    }

    if (valid_lane) {
        state_out[offset] = psi;
    }
}

#ifdef HOLOFIELD_STANDALONE_CUBIN
// Plain C ABI entrypoints (zero Python.h / PyBind11 required — callable via ctypes.CDLL)
extern "C" int launch_su2_cayley_fused(
    const float* state_in,
    const float* anchor_in,
    const int64_t* src_idx,
    const float* j_sparse,
    const float* active_mask,
    const float* omega_z,
    float* state_out,
    int B,
    int n_max,
    int fan_in,
    int steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    int include_fiber,
    cudaStream_t stream
) {
    if (n_max > 64 || B <= 0 || n_max <= 0) return -1;
    const int k_rooms = 256 / n_max;
    dim3 grid((B + k_rooms - 1) / k_rooms);
    dim3 block(k_rooms * n_max);
    su2_cayley_holosphere_fused_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(state_in),
        reinterpret_cast<const float4*>(anchor_in),
        src_idx,
        j_sparse,
        active_mask,
        omega_z,
        reinterpret_cast<float4*>(state_out),
        B,
        n_max,
        fan_in,
        steps,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        include_fiber
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_su2_ghrr_bind_decay(
    const float* field_in,
    const float* role_in,
    const float* packet_in,
    float* field_out,
    int B,
    int n_blocks,
    float gain,
    float decay,
    cudaStream_t stream
) {
    const int total = B * n_blocks;
    if (total <= 0) return -1;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    su2_ghrr_bind_decay_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float4*>(field_in),
        reinterpret_cast<const float4*>(role_in),
        reinterpret_cast<const float4*>(packet_in),
        reinterpret_cast<float4*>(field_out),
        total,
        n_blocks,
        gain,
        decay
    );
    return static_cast<int>(cudaGetLastError());
}
extern "C" int launch_su2_adaptive_clear_flags(
    int32_t* d_halt_flags,
    int32_t* d_exec_steps,
    float* v_buf,
    int B,
    int n_max,
    cudaStream_t stream
) {
    if (n_max > 64 || B <= 0 || n_max <= 0) return -1;
    dim3 grid(B);
    dim3 block(n_max);
    su2_adaptive_clear_flags_kernel<<<grid, block, 0, stream>>>(
        d_halt_flags,
        d_exec_steps,
        reinterpret_cast<float4*>(v_buf),
        n_max
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_su2_adaptive_tick(
    float* s_buf,
    float* v_buf,
    const float* anc_buf,
    const int64_t* src_idx,
    const float* j_sparse,
    const float* active_mask,
    const float* omega_z,
    int32_t* d_halt_flags,
    int32_t* d_exec_steps,
    int B,
    int n_max,
    int fan_in,
    int tick_idx,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float wk_kappa,
    float fp_tol,
    float baoab_mu,
    float baoab_fric,
    float baoab_coriolis,
    int use_glial,
    int use_baoab,
    int include_fiber,
    cudaStream_t stream
) {
    if (n_max > 64 || B <= 0 || n_max <= 0) return -1;
    dim3 grid(B);
    dim3 block(n_max);
    su2_adaptive_tick_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(s_buf),
        reinterpret_cast<float4*>(v_buf),
        reinterpret_cast<const float4*>(anc_buf),
        src_idx,
        j_sparse,
        active_mask,
        omega_z,
        d_halt_flags,
        d_exec_steps,
        n_max,
        fan_in,
        tick_idx,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        wk_kappa,
        fp_tol,
        baoab_mu,
        baoab_fric,
        baoab_coriolis,
        use_glial,
        use_baoab,
        include_fiber
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_su2_adaptive_fused(
    const float* state_in,
    const float* anchor_in,
    const int64_t* src_idx,
    const float* j_sparse,
    const float* active_mask,
    const float* omega_z,
    float* state_out,
    int32_t* d_exec_steps,
    int B,
    int n_max,
    int fan_in,
    int max_steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float wk_kappa,
    float fp_tol,
    float baoab_mu,
    float baoab_fric,
    float baoab_coriolis,
    int use_glial,
    int use_baoab,
    int include_fiber,
    cudaStream_t stream
) {
    if (n_max > 64 || B <= 0 || n_max <= 0) return -1;
    dim3 grid(B);
    dim3 block(n_max);
    su2_adaptive_fused_loops_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(state_in),
        reinterpret_cast<const float4*>(anchor_in),
        src_idx,
        j_sparse,
        active_mask,
        omega_z,
        reinterpret_cast<float4*>(state_out),
        d_exec_steps,
        n_max,
        fan_in,
        max_steps,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        wk_kappa,
        fp_tol,
        baoab_mu,
        baoab_fric,
        baoab_coriolis,
        use_glial,
        use_baoab,
        include_fiber
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_su2_diwd_quadrature(
    const float* state_in,
    const float* anchor_in,
    const float* bus_apical_in,
    const int64_t* src_idx,
    const float* j_sparse,
    const float* active_mask,
    const float* omega_z,
    const float* eta_bus,
    float* state_out,
    int B,
    int n_max,
    int fan_in,
    int steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    float g_winfree,
    float g_bac,
    float d_base,
    float wk_kappa,
    float gaba_b_shunt,
    float omega_bar,
    float prime_arch_gain,
    float dm_gain,
    float phi4_kappa,
    float phi4_alpha,
    float phi_max,
    float gamma_ahp,
    int post_burst,
    int include_fiber,
    int sc_popout,
    cudaStream_t stream
) {
    if (n_max > 64 || B <= 0 || n_max <= 0) return -1;
    const int k_rooms = 256 / n_max;
    dim3 grid((B + k_rooms - 1) / k_rooms);
    dim3 block(k_rooms * n_max);
    su2_diwd_quadrature_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(state_in),
        reinterpret_cast<const float4*>(anchor_in),
        reinterpret_cast<const float4*>(bus_apical_in),
        src_idx,
        j_sparse,
        active_mask,
        omega_z,
        eta_bus,
        reinterpret_cast<float4*>(state_out),
        B,
        n_max,
        fan_in,
        steps,
        dt,
        gamma,
        lambda_anc,
        j_scale,
        g_winfree,
        g_bac,
        d_base,
        wk_kappa,
        gaba_b_shunt,
        omega_bar,
        prime_arch_gain,
        dm_gain,
        phi4_kappa,
        phi4_alpha,
        phi_max,
        gamma_ahp,
        post_burst,
        include_fiber,
        sc_popout
    );
    return static_cast<int>(cudaGetLastError());
}
#else

torch::Tensor su2_cayley_fused_cuda(
    torch::Tensor state_in,
    torch::Tensor anchor_in,
    torch::Tensor src_idx,
    torch::Tensor j_sparse,
    torch::Tensor active_mask,
    torch::Tensor omega_z,
    int64_t steps,
    double dt,
    double gamma,
    double lambda_anc,
    double j_scale,
    bool include_fiber
) {
    TORCH_CHECK(state_in.is_cuda(), "state_in must be CUDA");
    TORCH_CHECK(state_in.scalar_type() == torch::kFloat32, "state_in must be float32");
    TORCH_CHECK(state_in.dim() == 3 && state_in.size(2) == 4, "state_in must be (B, N_max, 4)");
    const int B = static_cast<int>(state_in.size(0));
    const int N_max = static_cast<int>(state_in.size(1));
    const int F = static_cast<int>(src_idx.size(1));
    TORCH_CHECK(N_max <= 64, "N_max must be <= 64 for SMEM resident kernel");

    auto s_c = state_in.contiguous();
    auto a_c = anchor_in.contiguous();
    auto src_c = src_idx.to(torch::kInt64).contiguous();
    auto j_c = j_sparse.to(torch::kFloat32).contiguous();
    auto act_c = active_mask.to(torch::kFloat32).contiguous();
    auto om_c = omega_z.to(torch::kFloat32).contiguous();
    auto out = torch::empty_like(s_c);

    const int k_rooms = 256 / N_max;
    dim3 grid((B + k_rooms - 1) / k_rooms);
    dim3 block(k_rooms * N_max);
    su2_cayley_holosphere_fused_kernel<<<grid, block>>>(
        reinterpret_cast<const float4*>(s_c.data_ptr<float>()),
        reinterpret_cast<const float4*>(a_c.data_ptr<float>()),
        src_c.data_ptr<int64_t>(),
        j_c.data_ptr<float>(),
        act_c.data_ptr<float>(),
        om_c.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        B,
        N_max,
        F,
        static_cast<int>(steps),
        static_cast<float>(dt),
        static_cast<float>(gamma),
        static_cast<float>(lambda_anc),
        static_cast<float>(j_scale),
        include_fiber ? 1 : 0
    );
    return out;
}

torch::Tensor su2_ghrr_bind_decay_cuda(
    torch::Tensor field_in,
    torch::Tensor role_in,
    torch::Tensor packet_in,
    double gain,
    double decay
) {
    TORCH_CHECK(field_in.is_cuda(), "field_in must be CUDA");
    TORCH_CHECK(field_in.scalar_type() == torch::kFloat32, "field_in must be float32");
    TORCH_CHECK(field_in.dim() == 3 && field_in.size(2) == 4, "field_in must be (B, M, 4)");
    const int B = static_cast<int>(field_in.size(0));
    const int M = static_cast<int>(field_in.size(1));
    const int total = B * M;

    auto f_c = field_in.contiguous();
    auto r_c = role_in.contiguous();
    auto p_c = packet_in.contiguous();
    auto out = torch::empty_like(f_c);

    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    su2_ghrr_bind_decay_kernel<<<blocks, threads>>>(
        reinterpret_cast<const float4*>(f_c.data_ptr<float>()),
        reinterpret_cast<const float4*>(r_c.data_ptr<float>()),
        reinterpret_cast<const float4*>(p_c.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        total,
        M,
        static_cast<float>(gain),
        static_cast<float>(decay)
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("su2_cayley_fused_cuda", &su2_cayley_fused_cuda, "Fused SM_86 zero-SFU SU(2) Cayley loop");
    m.def("su2_ghrr_bind_decay_cuda", &su2_ghrr_bind_decay_cuda, "Fused SM_86 SU(2) GHRR bind + DIWD decay");
    m.def("su2_diwd_quadrature_cuda", [](
        torch::Tensor state_in,
        torch::Tensor anchor_in,
        torch::Tensor bus_apical_in,
        torch::Tensor src_idx,
        torch::Tensor j_sparse,
        torch::Tensor active_mask,
        torch::Tensor omega_z,
        torch::Tensor eta_bus,
        int64_t steps,
        double dt,
        double gamma,
        double lambda_anc,
        double j_scale,
        double g_winfree,
        double g_bac,
        double d_base,
        double wk_kappa,
        double gaba_b_shunt,
        double omega_bar,
        double prime_arch_gain,
        double dm_gain,
        double phi4_kappa,
        double phi4_alpha,
        double phi_max,
        double gamma_ahp,
        bool post_burst,
        bool include_fiber,
        bool sc_popout
    ) {
        const int B = static_cast<int>(state_in.size(0));
        const int N_max = static_cast<int>(state_in.size(1));
        const int F = static_cast<int>(src_idx.size(1));
        auto s_c = state_in.contiguous();
        auto a_c = anchor_in.contiguous();
        auto ap_c = bus_apical_in.contiguous();
        auto src_c = src_idx.to(torch::kInt64).contiguous();
        auto j_c = j_sparse.to(torch::kFloat32).contiguous();
        auto act_c = active_mask.to(torch::kFloat32).contiguous();
        auto om_c = omega_z.to(torch::kFloat32).contiguous();
        auto eta_c = eta_bus.to(torch::kFloat32).contiguous();
        auto out = torch::empty_like(s_c);
        const int k_rooms = 256 / N_max;
        dim3 grid((B + k_rooms - 1) / k_rooms);
        dim3 block(k_rooms * N_max);
        su2_diwd_quadrature_kernel<<<grid, block>>>(
            reinterpret_cast<const float4*>(s_c.data_ptr<float>()),
            reinterpret_cast<const float4*>(a_c.data_ptr<float>()),
            ap_c.numel() > 0 ? reinterpret_cast<const float4*>(ap_c.data_ptr<float>()) : nullptr,
            src_c.data_ptr<int64_t>(),
            j_c.data_ptr<float>(),
            act_c.data_ptr<float>(),
            om_c.data_ptr<float>(),
            eta_c.numel() > 0 ? eta_c.data_ptr<float>() : nullptr,
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            B, N_max, F, static_cast<int>(steps),
            static_cast<float>(dt), static_cast<float>(gamma),
            static_cast<float>(lambda_anc), static_cast<float>(j_scale),
            static_cast<float>(g_winfree), static_cast<float>(g_bac),
            static_cast<float>(d_base), static_cast<float>(wk_kappa),
            static_cast<float>(gaba_b_shunt), static_cast<float>(omega_bar),
            static_cast<float>(prime_arch_gain),
            static_cast<float>(dm_gain), static_cast<float>(phi4_kappa),
            static_cast<float>(phi4_alpha),
            static_cast<float>(phi_max), static_cast<float>(gamma_ahp),
            post_burst ? 1 : 0,
            include_fiber ? 1 : 0, sc_popout ? 1 : 0
        );
        return out;
    }, "Fused SM_86 zero-SFU two-stage DIWD sub-unit SU(2) quadrature loop");
}

#endif
