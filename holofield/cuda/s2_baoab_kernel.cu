// Copyright 2026 Vibin6up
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
// Clean-room SM_86 fused BC3HW S^2 Woinowsky-Krieger + Glial + critically damped
// BAOAB kernels (coalesced HW warp access, SMEM block reductions for d_aniso/d_bias,
// saved h_eff in backward, 0 B register spills).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define S2_C_MAX 16

__device__ __forceinline__ float3 add3(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul3(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ __forceinline__ float3 scale3(float s, float3 a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}

__device__ __forceinline__ float dot3(float3 a, float3 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(
        fmaf(a.y, b.z, -a.z * b.y),
        fmaf(a.z, b.x, -a.x * b.z),
        fmaf(a.x, b.y, -a.y * b.x)
    );
}

__device__ __forceinline__ float3 load_bc3hw(const float* __restrict__ ptr, int base, int HW) {
    return make_float3(ptr[base], ptr[base + HW], ptr[base + 2 * HW]);
}

__device__ __forceinline__ void store_bc3hw(float* __restrict__ ptr, int base, int HW, float3 v) {
    ptr[base] = v.x;
    ptr[base + HW] = v.y;
    ptr[base + 2 * HW] = v.z;
}

__device__ __forceinline__ float3 load_c3(const float* __restrict__ ptr, int c) {
    const int o = c * 3;
    return make_float3(ptr[o], ptr[o + 1], ptr[o + 2]);
}

__device__ __forceinline__ float3 proj_tan_fwd(float3 s, float3 v) {
    return sub3(v, scale3(dot3(s, v), s));
}

__device__ __forceinline__ void proj_tan_bwd(float3 s, float3 v, float3 d_out, float3& d_s, float3& d_v) {
    const float d_sv = dot3(s, v);
    const float d_os = dot3(d_out, s);
    d_v = add3(d_v, sub3(d_out, scale3(d_os, s)));
    d_s = add3(d_s, sub3(scale3(-d_sv, d_out), scale3(d_os, v)));
}

__device__ __forceinline__ float3 par_trans_fwd(float3 s_new, float3 v) {
    const float3 vt = proj_tan_fwd(s_new, v);
    const float vn2 = dot3(v, v);
    const float vtn2 = dot3(vt, vt);
    if (vtn2 > 1e-16f) {
        return scale3(sqrtf(vn2) * rsqrtf(vtn2), vt);
    }
    return vt;
}

__device__ __forceinline__ void par_trans_bwd(float3 s_new, float3 v, float3 d_out, float3& d_snew, float3& d_v) {
    const float3 vt = proj_tan_fwd(s_new, v);
    const float vn2 = dot3(v, v);
    const float vtn2 = dot3(vt, vt);
    float3 d_vt;
    if (vtn2 > 1e-16f) {
        const float inv_vtn = rsqrtf(vtn2);
        const float vn = sqrtf(fmaxf(vn2, 0.0f));
        const float sc = vn * inv_vtn;
        const float d_sc = dot3(d_out, vt);
        const float d_vtn_coeff = -d_sc * sc * inv_vtn * inv_vtn;
        d_vt = add3(scale3(sc, d_out), scale3(d_vtn_coeff, vt));
        if (vn2 > 1e-24f) {
            d_v = add3(d_v, scale3(d_sc * inv_vtn / vn, v));
        }
    } else {
        d_vt = d_out;
    }
    proj_tan_bwd(s_new, v, d_vt, d_snew, d_v);
}

__device__ __forceinline__ float3 rodrigues_norm_fwd(float3 s, float3 w) {
    const float a2 = dot3(w, w);
    float A, B, C;
    if (a2 < 1e-6f) {
        const float a4 = a2 * a2;
        A = 1.0f - a2 * (1.0f / 6.0f) + a4 * (1.0f / 120.0f);
        B = 0.5f - a2 * (1.0f / 24.0f) + a4 * (1.0f / 720.0f);
        C = 1.0f - 0.5f * a2 + a4 * (1.0f / 24.0f);
    } else {
        const float a = sqrtf(a2);
        const float sn = sinf(a);
        const float cs = cosf(a);
        A = sn / a;
        B = (1.0f - cs) / a2;
        C = cs;
    }
    const float3 ws = cross3(w, s);
    const float dws = dot3(w, s);
    const float3 r = add3(add3(scale3(C, s), scale3(A, ws)), scale3(B * dws, w));
    const float r2 = dot3(r, r);
    const float inv_rn = (r2 > 1e-16f) ? rsqrtf(r2) : 1e8f;
    return scale3(inv_rn, r);
}

__device__ __forceinline__ void rodrigues_norm_bwd(
    float3 s, float3 w, float3 d_u, float3& d_s, float3& d_w
) {
    const float a2 = dot3(w, w);
    float A, B, C, dA_da2, dB_da2, dC_da2;
    if (a2 < 1e-6f) {
        const float a4 = a2 * a2;
        A = 1.0f - a2 * (1.0f / 6.0f) + a4 * (1.0f / 120.0f);
        B = 0.5f - a2 * (1.0f / 24.0f) + a4 * (1.0f / 720.0f);
        C = 1.0f - 0.5f * a2 + a4 * (1.0f / 24.0f);
        dA_da2 = -(1.0f / 6.0f) + a2 * (1.0f / 60.0f);
        dB_da2 = -(1.0f / 24.0f) + a2 * (1.0f / 360.0f);
        dC_da2 = -0.5f + a2 * (1.0f / 12.0f);
    } else {
        const float a = sqrtf(a2);
        const float sn = sinf(a);
        const float cs = cosf(a);
        const float inv_a = 1.0f / a;
        const float inv_a2 = 1.0f / a2;
        A = sn * inv_a;
        B = (1.0f - cs) * inv_a2;
        C = cs;
        dA_da2 = (a * cs - sn) * (0.5f * inv_a * inv_a2);
        dB_da2 = (a * sn - 2.0f * (1.0f - cs)) * (0.5f * inv_a2 * inv_a2);
        dC_da2 = -0.5f * sn * inv_a;
    }
    const float3 ws = cross3(w, s);
    const float dws = dot3(w, s);
    const float3 r = add3(add3(scale3(C, s), scale3(A, ws)), scale3(B * dws, w));
    const float r2 = dot3(r, r);
    float3 d_r;
    if (r2 > 1e-16f) {
        const float inv_rn = rsqrtf(r2);
        const float3 u = scale3(inv_rn, r);
        d_r = scale3(inv_rn, sub3(d_u, scale3(dot3(d_u, u), u)));
    } else {
        d_r = scale3(1e8f, d_u);
    }
    const float dC = dot3(d_r, s);
    const float dA = dot3(d_r, ws);
    const float dr_w = dot3(d_r, w);
    const float dB = dr_w * dws;
    const float3 A_dr = scale3(A, d_r);
    d_s = add3(d_s, add3(scale3(C, d_r), add3(cross3(A_dr, w), scale3(B * dr_w, w))));
    const float da2 = dA * dA_da2 + dB * dB_da2 + dC * dC_da2;
    d_w = add3(d_w, add3(cross3(s, A_dr), add3(scale3(B * dws, d_r), add3(scale3(B * dr_w, s), scale3(2.0f * da2, w)))));
}

__device__ __forceinline__ float3 s_bc3hw_at(
    const float* __restrict__ s, int bc_base, int h, int w, int H, int W, int HW
) {
    return load_bc3hw(s, bc_base + h * W + w, HW);
}

__device__ __forceinline__ float3 residual_bc3hw(
    const float* __restrict__ s, int bc_base, int h, int w, int H, int W, int HW
) {
    const int h_up = (h > 0) ? (h - 1) : 0;
    const int h_dn = (h + 1 < H) ? (h + 1) : (H - 1);
    const int w_lt = (w > 0) ? (w - 1) : 0;
    const int w_rt = (w + 1 < W) ? (w + 1) : (W - 1);
    const float3 sc = s_bc3hw_at(s, bc_base, h, w, H, W, HW);
    const float3 n_sum = add3(
        add3(s_bc3hw_at(s, bc_base, h_up, w, H, W, HW), s_bc3hw_at(s, bc_base, h_dn, w, H, W, HW)),
        add3(s_bc3hw_at(s, bc_base, h, w_lt, H, W, HW), s_bc3hw_at(s, bc_base, h, w_rt, H, W, HW))
    );
    return sub3(sc, scale3(0.25f, n_sum));
}

// Kernel 1: Fused BC3HW 2D WK deformation factor g_wk = 1 + kappa * mean(||s - 0.25*n_sum||^2)
extern "C" __global__ __launch_bounds__(256)
void s2_wk_edef_fwd_kernel(
    const float* __restrict__ s,
    float* __restrict__ out_gwk,
    int B, int C, int H, int W,
    float wk_kappa
) {
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int HW = H * W;
    const int total = B * C * HW;
    float local_sq = 0.0f;
    if (idx < total) {
        const int hw = idx % HW;
        const int bc = idx / HW;
        const int h = hw / W;
        const int w = hw % W;
        const int bc_base = bc * 3 * HW;
        const float3 r = residual_bc3hw(s, bc_base, h, w, H, W, HW);
        local_sq = dot3(r, r);
    }
    s_sum[tid] = local_sq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const float inv_n = wk_kappa / static_cast<float>(total);
        atomicAdd(out_gwk, s_sum[0] * inv_n);
    }
}

// Kernel 2: Exact replicate-padded BC3HW adjoint of s2_wk_edef_fwd_kernel
extern "C" __global__ __launch_bounds__(256)
void s2_wk_edef_bwd_kernel(
    const float* __restrict__ s,
    const float* __restrict__ d_gwk,
    float* __restrict__ d_s,
    int B, int C, int H, int W,
    float wk_kappa
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int HW = H * W;
    const int total = B * C * HW;
    if (idx >= total) return;
    const int hw = idx % HW;
    const int bc = idx / HW;
    const int h = hw / W;
    const int w = hw % W;
    const int bc_base = bc * 3 * HW;

    const float scale = (*d_gwk) * (2.0f * wk_kappa / static_cast<float>(total));
    float w_self = 1.0f;
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    if (h == 0) w_self -= 0.25f;
    if (h + 1 < H) acc = add3(acc, scale3(-0.25f, residual_bc3hw(s, bc_base, h + 1, w, H, W, HW)));
    if (h == H - 1) w_self -= 0.25f;
    if (h > 0) acc = add3(acc, scale3(-0.25f, residual_bc3hw(s, bc_base, h - 1, w, H, W, HW)));
    if (w == 0) w_self -= 0.25f;
    if (w + 1 < W) acc = add3(acc, scale3(-0.25f, residual_bc3hw(s, bc_base, h, w + 1, H, W, HW)));
    if (w == W - 1) w_self -= 0.25f;
    if (w > 0) acc = add3(acc, scale3(-0.25f, residual_bc3hw(s, bc_base, h, w - 1, H, W, HW)));
    acc = add3(acc, scale3(w_self, residual_bc3hw(s, bc_base, h, w, H, W, HW)));
    store_bc3hw(d_s, bc_base + hw, HW, scale3(scale, acc));
}

// Kernel 3: Fused BC3HW Glial + critically damped BAOAB tick forward (true 0.5*dt half-steps)
extern "C" __global__ __launch_bounds__(256)
void s2_baoab_tick_fwd_kernel(
    const float* __restrict__ s_in,
    const float* __restrict__ v_in,
    const float* __restrict__ h_ext,
    const float* __restrict__ ex,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ g_wk_ptr,
    float* __restrict__ s_out,
    float* __restrict__ v_out,
    float* __restrict__ h_eff_out,
    float* __restrict__ tens_out,
    int B, int C, int HW,
    float dt, float mu, float damp
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * C * HW;
    if (idx >= total) return;
    const int hw = idx % HW;
    const int bc = idx / HW;
    const int c = bc % C;
    const int base = bc * 3 * HW + hw;

    const float g_wk = *g_wk_ptr;
    const float3 s0 = load_bc3hw(s_in, base, HW);
    const float3 v0 = load_bc3hw(v_in, base, HW);
    const float3 he = load_bc3hw(h_ext, base, HW);
    const float3 exv = load_bc3hw(ex, base, HW);
    const float3 an = load_c3(aniso, c);
    const float3 bi = load_c3(bias, c);

    const float3 h_raw = add3(add3(he, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
    const float h_sq = dot3(h_raw, h_raw);
    const float inv_r = rsqrtf(h_sq + 1.0f);
    const float3 h_eff = scale3(inv_r, h_raw);
    const float tens = sqrtf(fmaxf(h_sq, 1e-12f));

    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.5f * dt;  // matches spinor_math.baoab_step_s2 true 0.5*dt half-steps
    const float c_o = 0.25f * dt;

    const float3 vt0 = proj_tan_fwd(s0, v0);
    const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
    const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
    const float3 v1_t = par_trans_fwd(s_mid, v1);
    const float theta = c_o * dot3(s_mid, h_eff);
    const float ct = cosf(theta);
    const float st = sinf(theta);
    const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
    const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
    const float3 v2_t = par_trans_fwd(s1, v2);
    const float3 v_final = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

    store_bc3hw(s_out, base, HW, s1);
    store_bc3hw(v_out, base, HW, v_final);
    store_bc3hw(h_eff_out, base, HW, h_eff);
    tens_out[idx] = tens;
}

// Kernel 4: Exact BC3HW analytical backward pass (uses saved h_eff + SMEM block reductions for d_aniso/d_bias)
extern "C" __global__ __launch_bounds__(256)
void s2_baoab_tick_bwd_kernel(
    const float* __restrict__ s_in,
    const float* __restrict__ v_in,
    const float* __restrict__ h_ext,
    const float* __restrict__ ex,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ g_wk_ptr,
    const float* __restrict__ h_eff_saved,
    const float* __restrict__ d_s_out,
    const float* __restrict__ d_v_out,
    const float* __restrict__ d_h_eff_out,
    const float* __restrict__ d_tens_out,
    float* __restrict__ d_s_in,
    float* __restrict__ d_v_in,
    float* __restrict__ d_h_ext,
    float* __restrict__ d_ex,
    float* __restrict__ d_aniso,
    float* __restrict__ d_bias,
    float* __restrict__ d_g_wk,
    int B, int C, int HW,
    float dt, float mu, float damp
) {
    __shared__ float s_dgwk[256];
    __shared__ float s_dan[S2_C_MAX * 3];
    __shared__ float s_dbi[S2_C_MAX * 3];

    const int tid = threadIdx.x;
    const int c3 = C * 3;
    if (tid < c3 && C <= S2_C_MAX) {
        s_dan[tid] = 0.0f;
        s_dbi[tid] = 0.0f;
    }
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + tid;
    const int total = B * C * HW;
    float local_dgwk = 0.0f;

    if (idx < total) {
        const int hw = idx % HW;
        const int bc = idx / HW;
        const int c = bc % C;
        const int base = bc * 3 * HW + hw;

        const float g_wk = *g_wk_ptr;
        const float3 s0 = load_bc3hw(s_in, base, HW);
        const float3 v0 = load_bc3hw(v_in, base, HW);
        const float3 h_eff = load_bc3hw(h_eff_saved, base, HW);

        const float c_b = 0.5f * dt * mu;
        const float c_a = 0.5f * dt;
        const float c_o = 0.25f * dt;

        // Recompute A1 -> O -> A2 states from saved h_eff (avoids recomputing h_raw early)
        const float3 vt0 = proj_tan_fwd(s0, v0);
        const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
        const float3 w1 = scale3(c_a, v1);
        const float3 s_mid = rodrigues_norm_fwd(s0, w1);
        const float3 v1_t = par_trans_fwd(s_mid, v1);
        const float theta = c_o * dot3(s_mid, h_eff);
        const float ct = cosf(theta);
        const float st = sinf(theta);
        const float3 cr = cross3(s_mid, v1_t);
        const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cr)));
        const float3 w2 = scale3(c_a, v2);
        const float3 s1 = rodrigues_norm_fwd(s_mid, w2);
        const float3 v2_t = par_trans_fwd(s1, v2);
        const float3 v_pre = add3(v2_t, scale3(c_b, cross3(s1, h_eff)));

        float3 d_s1 = load_bc3hw(d_s_out, base, HW);
        const float3 d_vf = load_bc3hw(d_v_out, base, HW);
        float3 d_heff = load_bc3hw(d_h_eff_out, base, HW);
        const float d_tens = d_tens_out[idx];

        // B2 backward
        float3 d_vpre = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s1, v_pre, d_vf, d_s1, d_vpre);
        float3 d_v2t = d_vpre;
        const float3 cb_dvpre = scale3(c_b, d_vpre);
        d_s1 = add3(d_s1, cross3(h_eff, cb_dvpre));
        d_heff = add3(d_heff, cross3(cb_dvpre, s1));

        // Parallel transport A2 backward
        float3 d_v2 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s1, v2, d_v2t, d_s1, d_v2);

        // A2 Rodrigues backward
        float3 d_smid = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w2 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s_mid, w2, d_s1, d_smid, d_w2);
        d_v2 = add3(d_v2, scale3(c_a, d_w2));

        // O step backward
        const float3 dp = scale3(damp, d_v2);
        const float d_theta = dot3(dp, add3(scale3(-st, v1_t), scale3(ct, cr)));
        const float3 d_cr = scale3(st, dp);
        float3 d_v1t = add3(scale3(ct, dp), cross3(d_cr, s_mid));
        d_smid = add3(d_smid, add3(cross3(v1_t, d_cr), scale3(c_o * d_theta, h_eff)));
        d_heff = add3(d_heff, scale3(c_o * d_theta, s_mid));

        // Parallel transport A1 backward
        float3 d_v1 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s_mid, v1, d_v1t, d_smid, d_v1);

        // A1 Rodrigues backward
        float3 d_s0 = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w1 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s0, w1, d_smid, d_s0, d_w1);
        d_v1 = add3(d_v1, scale3(c_a, d_w1));

        // B1 backward
        const float3 cb_dv1 = scale3(c_b, d_v1);
        d_s0 = add3(d_s0, cross3(h_eff, cb_dv1));
        d_heff = add3(d_heff, cross3(cb_dv1, s0));
        float3 d_v0 = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s0, v0, d_v1, d_s0, d_v0);

        // Glial projection backward (load h_ext/ex/aniso/bias only after BAOAB states are dead)
        const float3 he = load_bc3hw(h_ext, base, HW);
        const float3 exv = load_bc3hw(ex, base, HW);
        const float3 an = load_c3(aniso, c);
        const float3 bi = load_c3(bias, c);
        const float3 h_raw = add3(add3(he, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
        const float h_sq = dot3(h_raw, h_raw);
        const float inv_r = rsqrtf(h_sq + 1.0f);
        float3 d_hraw = scale3(inv_r, sub3(d_heff, scale3(dot3(d_heff, h_raw) * inv_r * inv_r, h_raw)));
        if (h_sq > 1e-12f) {
            d_hraw = add3(d_hraw, scale3(d_tens * rsqrtf(h_sq), h_raw));
        }

        d_s0 = add3(d_s0, mul3(an, d_hraw));
        store_bc3hw(d_s_in, base, HW, d_s0);
        store_bc3hw(d_v_in, base, HW, d_v0);
        store_bc3hw(d_h_ext, base, HW, d_hraw);
        store_bc3hw(d_ex, base, HW, scale3(g_wk, d_hraw));

        const float3 dan_v = mul3(d_hraw, s0);
        if (C <= S2_C_MAX) {
            const int o = c * 3;
            atomicAdd(&s_dan[o], dan_v.x);
            atomicAdd(&s_dan[o + 1], dan_v.y);
            atomicAdd(&s_dan[o + 2], dan_v.z);
            atomicAdd(&s_dbi[o], d_hraw.x);
            atomicAdd(&s_dbi[o + 1], d_hraw.y);
            atomicAdd(&s_dbi[o + 2], d_hraw.z);
        } else {
            const int o = c * 3;
            atomicAdd(&d_aniso[o], dan_v.x);
            atomicAdd(&d_aniso[o + 1], dan_v.y);
            atomicAdd(&d_aniso[o + 2], dan_v.z);
            atomicAdd(&d_bias[o], d_hraw.x);
            atomicAdd(&d_bias[o + 1], d_hraw.y);
            atomicAdd(&d_bias[o + 2], d_hraw.z);
        }
        local_dgwk = dot3(d_hraw, exv);
    }

    s_dgwk[tid] = local_dgwk;
    __syncthreads();
    if (tid < c3 && C <= S2_C_MAX) {
        atomicAdd(&d_aniso[tid], s_dan[tid]);
        atomicAdd(&d_bias[tid], s_dbi[tid]);
    }
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_dgwk[tid] += s_dgwk[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(d_g_wk, s_dgwk[0]);
    }
}

extern "C" int launch_s2_wk_edef_fwd(
    const float* s, float* out_gwk, int B, int C, int H, int W, float wk_kappa, cudaStream_t stream
) {
    const int total = B * C * H * W;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_wk_edef_fwd_kernel<<<blocks, threads, 0, stream>>>(s, out_gwk, B, C, H, W, wk_kappa);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_wk_edef_bwd(
    const float* s, const float* d_gwk, float* d_s, int B, int C, int H, int W, float wk_kappa, cudaStream_t stream
) {
    const int total = B * C * H * W;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_wk_edef_bwd_kernel<<<blocks, threads, 0, stream>>>(s, d_gwk, d_s, B, C, H, W, wk_kappa);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_baoab_tick_fwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* aniso, const float* bias, const float* g_wk_ptr,
    float* s_out, float* v_out, float* h_eff_out, float* tens_out,
    int B, int C, int HW, float dt, float mu, float damp, cudaStream_t stream
) {
    const int total = B * C * HW;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_baoab_tick_fwd_kernel<<<blocks, threads, 0, stream>>>(
        s_in, v_in, h_ext, ex, aniso, bias, g_wk_ptr,
        s_out, v_out, h_eff_out, tens_out, B, C, HW, dt, mu, damp
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_baoab_tick_bwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* aniso, const float* bias, const float* g_wk_ptr,
    const float* h_eff_saved,
    const float* d_s_out, const float* d_v_out, const float* d_h_eff_out, const float* d_tens_out,
    float* d_s_in, float* d_v_in, float* d_h_ext, float* d_ex,
    float* d_aniso, float* d_bias, float* d_g_wk,
    int B, int C, int HW, float dt, float mu, float damp, cudaStream_t stream
) {
    const int total = B * C * HW;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_baoab_tick_bwd_kernel<<<blocks, threads, 0, stream>>>(
        s_in, v_in, h_ext, ex, aniso, bias, g_wk_ptr, h_eff_saved,
        d_s_out, d_v_out, d_h_eff_out, d_tens_out,
        d_s_in, d_v_in, d_h_ext, d_ex, d_aniso, d_bias, d_g_wk,
        B, C, HW, dt, mu, damp
    );
    return static_cast<int>(cudaGetLastError());
}
