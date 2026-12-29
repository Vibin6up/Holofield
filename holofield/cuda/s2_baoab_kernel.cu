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
        float sn, cs;
        __sincosf(a, &sn, &cs);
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
        float sn, cs;
        __sincosf(a, &sn, &cs);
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
    float st, ct;
    __sincosf(theta, &st, &ct);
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
        float st, ct;
        __sincosf(theta, &st, &ct);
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

// ============================================================================
// Stage Mono-Kernel Suite (C <= 6, HW <= 144, D = 3*C <= 18, 0 B register spills)
// Keeps s, v, h_ext, ex_d, and weights strictly in SMEM/registers across ALL K ticks!
// ============================================================================
#define S2_MONO_C_MAX 6
#define S2_MONO_D_MAX 18
#define S2_MONO_HW_MAX 144
#define S2_MONO_MAX_PER_T 3  // 256 * 3 = 768 >= 4*144 = 576 & 5*36 = 180

__device__ __forceinline__ float3 s_smem_at(
    const float* __restrict__ s_buf, int c, int h, int w, int H, int W, int HW
) {
    const int base = c * 3 * HW + h * W + w;
    return make_float3(s_buf[base], s_buf[base + HW], s_buf[base + 2 * HW]);
}

__device__ __forceinline__ float3 residual_smem(
    const float* __restrict__ s_buf, int c, int h, int w, int H, int W, int HW
) {
    const int h_up = (h > 0) ? (h - 1) : 0;
    const int h_dn = (h + 1 < H) ? (h + 1) : (H - 1);
    const int w_lt = (w > 0) ? (w - 1) : 0;
    const int w_rt = (w + 1 < W) ? (w + 1) : (W - 1);
    const float3 sc = s_smem_at(s_buf, c, h, w, H, W, HW);
    const float3 n_sum = add3(
        add3(s_smem_at(s_buf, c, h_up, w, H, W, HW), s_smem_at(s_buf, c, h_dn, w, H, W, HW)),
        add3(s_smem_at(s_buf, c, h, w_lt, H, W, HW), s_smem_at(s_buf, c, h, w_rt, H, W, HW))
    );
    return sub3(sc, scale3(0.25f, n_sum));
}

// Kernel 5: Fused Stage Mono-Kernel Forward (SMEM-only state: 0 B stack, 0 B spills)
extern "C" __global__ __launch_bounds__(256)
void s2_stage_mono_fwd_kernel(
    const float* __restrict__ h_ext_in,   // (B, C, 3, H, W)
    const float* __restrict__ w_dw,       // (D, 9)
    const float* __restrict__ w_pw,       // (D, D)
    const float* __restrict__ aniso,      // (C, 3)
    const float* __restrict__ bias,       // (C, 3)
    const float* __restrict__ w_global,   // (C, 3) or nullptr
    float* __restrict__ s_out,            // (B, C, 3, H, W)
    float* __restrict__ s_prev_out,       // (B, C, 3, H, W)
    float* __restrict__ v_out,            // (B, C, 3, H, W)
    float* __restrict__ h_eff_out,        // (B, C, 3, H, W)
    float* __restrict__ tens_out,         // (B, C, H, W)
    float* __restrict__ g_wk_tick0_out,   // (B,)
    // Optional training trajectory buffers (nullptr when save_traj == 0 -> inference!)
    float* __restrict__ s_traj,           // (K, B, C, 3, H, W)
    float* __restrict__ v_traj,           // (K, B, C, 3, H, W)
    float* __restrict__ ex_traj,          // (K, B, C, 3, H, W)
    float* __restrict__ heff_traj,        // (K, B, C, 3, H, W)
    float* __restrict__ smean_traj,       // (K, B, C, 3)
    float* __restrict__ gwk_traj,         // (K, B)
    int B, int C, int H, int W, int k_ticks,
    float dt, float mu, float damp, float wk_kappa,
    int use_dilated_wave, int use_mean_field, int save_traj
) {
    // Store s_cur, s_v, s_exd in SMEM (0 local arrays -> 0 B stack frame, 0 B spills)
    __shared__ float s_cur[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_v[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_exd[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_wdw[S2_MONO_D_MAX * 9];
    __shared__ float s_wpw[S2_MONO_D_MAX * S2_MONO_D_MAX];
    __shared__ float s_an[S2_MONO_D_MAX];
    __shared__ float s_bi[S2_MONO_D_MAX];
    __shared__ float s_wg[S2_MONO_D_MAX];
    __shared__ float s_mean[S2_MONO_D_MAX];
    __shared__ float s_red[256];
    __shared__ float s_gwk_b;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int HW = H * W;
    const int D = C * 3;
    const int CHW = C * HW;
    const int DHW = D * HW;
    const int sample_off = b * DHW;
    const int tens_off = b * CHW;
    const int BDHW = B * DHW;

    for (int i = tid; i < D * 9; i += 256) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 256) s_wpw[i] = w_pw[i];
    if (tid < D) {
        s_an[tid] = aniso[tid];
        s_bi[tid] = bias[tid];
        s_wg[tid] = (use_mean_field && w_global != nullptr) ? w_global[tid] : 0.0f;
    }

    for (int i = tid; i < DHW; i += 256) {
        s_cur[i] = h_ext_in[sample_off + i];
        s_v[i] = 0.0f;
    }
    __syncthreads();

    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.5f * dt;
    const float c_o = 0.25f * dt;
    const float inv_chw = 1.0f / static_cast<float>(CHW);
    const float inv_hw = 1.0f / static_cast<float>(HW);

    for (int k = 0; k < k_ticks; ++k) {
        float local_sq = 0.0f;
        for (int idx = tid; idx < CHW; idx += 256) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int h = hw / W;
            const int w = hw - h * W;
            const float3 r = residual_smem(s_cur, c, h, w, H, W, HW);
            local_sq += dot3(r, r);
        }
        s_red[tid] = local_sq;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) s_red[tid] += s_red[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            const float g_val = 1.0f + wk_kappa * (s_red[0] * inv_chw);
            s_gwk_b = g_val;
            if (k == 0 && g_wk_tick0_out != nullptr) g_wk_tick0_out[b] = g_val;
            if (save_traj && gwk_traj != nullptr) gwk_traj[k * B + b] = g_val;
        }

        if (use_mean_field) {
            for (int d = tid; d < D; d += 256) {
                float acc = 0.0f;
                const int d_base = d * HW;
                for (int hw = 0; hw < HW; ++hw) acc += s_cur[d_base + hw];
                const float mv = acc * inv_hw;
                s_mean[d] = mv;
                if (save_traj && smean_traj != nullptr) smean_traj[(k * B + b) * D + d] = mv;
            }
        }
        __syncthreads();

        const int dil = (use_dilated_wave && (k & 1)) ? 2 : 1;
        for (int i = tid; i < DHW; i += 256) {
            const int d = i / HW;
            const int hw = i - d * HW;
            const int h = hw / W;
            const int w = hw - h * W;
            const int d_base = d * HW;
            const int w_base = d * 9;
            float acc = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = h + (kh - 1) * dil;
                if (ih >= 0 && ih < H) {
                    const int row_base = d_base + ih * W;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = w + (kw - 1) * dil;
                        if (iw >= 0 && iw < W) {
                            acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_cur[row_base + iw], acc);
                        }
                    }
                }
            }
            s_exd[i] = acc;
        }
        __syncthreads();

        const float g_wk = s_gwk_b;
        const int tk_off = k * BDHW + sample_off;
        for (int idx = tid; idx < CHW; idx += 256) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int lo = c * 3 * HW + hw;
            const int o = c * 3;
            const float3 s0 = make_float3(s_cur[lo], s_cur[lo + HW], s_cur[lo + 2 * HW]);
            const float3 v0 = make_float3(s_v[lo], s_v[lo + HW], s_v[lo + 2 * HW]);

            float ex0 = 0.0f, ex1 = 0.0f, ex2 = 0.0f;
            const float* wp0 = &s_wpw[(o + 0) * D];
            const float* wp1 = &s_wpw[(o + 1) * D];
            const float* wp2 = &s_wpw[(o + 2) * D];
            for (int di = 0; di < D; ++di) {
                const float xv = s_exd[di * HW + hw];
                ex0 = fmaf(wp0[di], xv, ex0);
                ex1 = fmaf(wp1[di], xv, ex1);
                ex2 = fmaf(wp2[di], xv, ex2);
            }
            const float3 exv = make_float3(ex0, ex1, ex2);

            float3 he_eff = load_bc3hw(h_ext_in, sample_off + lo, HW);
            if (use_mean_field) {
                he_eff = make_float3(
                    fmaf(s_wg[o], s_mean[o], he_eff.x),
                    fmaf(s_wg[o + 1], s_mean[o + 1], he_eff.y),
                    fmaf(s_wg[o + 2], s_mean[o + 2], he_eff.z)
                );
            }
            const float3 an = make_float3(s_an[o], s_an[o + 1], s_an[o + 2]);
            const float3 bi = make_float3(s_bi[o], s_bi[o + 1], s_bi[o + 2]);
            const float3 h_raw = add3(add3(he_eff, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
            const float h_sq = dot3(h_raw, h_raw);
            const float inv_r = rsqrtf(h_sq + 1.0f);
            const float3 h_eff = scale3(inv_r, h_raw);

            const float3 vt0 = proj_tan_fwd(s0, v0);
            const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
            const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
            const float3 v1_t = par_trans_fwd(s_mid, v1);
            const float theta = c_o * dot3(s_mid, h_eff);
            float st, ct;
            __sincosf(theta, &st, &ct);
            const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
            const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
            const float3 v2_t = par_trans_fwd(s1, v2);
            const float3 vf = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

            if (save_traj) {
                store_bc3hw(s_traj, tk_off + lo, HW, s0);
                store_bc3hw(v_traj, tk_off + lo, HW, v0);
                store_bc3hw(ex_traj, tk_off + lo, HW, exv);
                store_bc3hw(heff_traj, tk_off + lo, HW, h_eff);
            }
            // Write back after read; sync before next tick (use s_exd? No, barrier protects below)
            s_v[lo] = vf.x;
            s_v[lo + HW] = vf.y;
            s_v[lo + 2 * HW] = vf.z;
            if (k == k_ticks - 1) {
                store_bc3hw(s_out, sample_off + lo, HW, s1);
                store_bc3hw(s_prev_out, sample_off + lo, HW, s0);
                store_bc3hw(v_out, sample_off + lo, HW, vf);
                store_bc3hw(h_eff_out, sample_off + lo, HW, h_eff);
                tens_out[tens_off + idx] = sqrtf(fmaxf(h_sq, 1e-12f));
            } else {
                // Safe only if s_cur is updated after all threads finish reading s_cur!
                s_cur[lo] = s1.x;
                s_cur[lo + HW] = s1.y;
                s_cur[lo + 2 * HW] = s1.z;
            }
        }
        __syncthreads();
    }
}

// Templated fast-path SM_86 Stage Mono Forward (BLOCK=192, HW_PAD=TH*TW|1, warp-parallel s_mean, 0 B stack, 0 div)
template <int TC, int TH, int TW, bool USE_MF, bool SAVE_TRAJ>
__global__ __launch_bounds__(192)
void s2_stage_mono_fwd_tmpl(
    const float* __restrict__ h_ext_in,
    const float* __restrict__ w_dw,
    const float* __restrict__ w_pw,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ w_global,
    float* __restrict__ s_out,
    float* __restrict__ s_prev_out,
    float* __restrict__ v_out,
    float* __restrict__ h_eff_out,
    float* __restrict__ tens_out,
    float* __restrict__ g_wk_tick0_out,
    float* __restrict__ s_traj,
    float* __restrict__ v_traj,
    float* __restrict__ ex_traj,
    float* __restrict__ heff_traj,
    float* __restrict__ smean_traj,
    float* __restrict__ gwk_traj,
    int B, int k_ticks,
    float dt, float mu, float damp, float wk_kappa,
    int use_dilated_wave
) {
    constexpr int HW = TH * TW;
    constexpr int HW_PAD = HW | 1;
    constexpr int D = TC * 3;
    constexpr int CHW = TC * HW;
    constexpr int DHW = D * HW;
    constexpr int D_PAD = D * HW_PAD;

    __shared__ float s_cur[D_PAD];
    __shared__ float s_nxt[D_PAD];
    __shared__ float s_v[D_PAD];
    __shared__ float s_exd[D_PAD];
    __shared__ float s_wdw[D * 9];
    __shared__ float s_wpw[D * D];
    __shared__ float s_an[D];
    __shared__ float s_bi[D];
    __shared__ float s_wg[D];
    __shared__ float s_mean[D];
    __shared__ float s_red[6];
    __shared__ float s_gwk_b;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int sample_off = b * DHW;
    const int tens_off = b * CHW;
    const int BDHW = B * DHW;

    for (int i = tid; i < D * 9; i += 192) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 192) s_wpw[i] = w_pw[i];
    if (tid < D) {
        s_an[tid] = aniso[tid];
        s_bi[tid] = bias[tid];
        s_wg[tid] = (USE_MF && w_global != nullptr) ? w_global[tid] : 0.0f;
    }

    for (int idx = tid; idx < CHW; idx += 192) {
        const int c = idx / HW;
        const int hw = idx - c * HW;
        const int g_lo = sample_off + c * 3 * HW + hw;
        const int s_lo = c * 3 * HW_PAD + hw;
        const float3 hev = load_bc3hw(h_ext_in, g_lo, HW);
        s_cur[s_lo] = hev.x;
        s_cur[s_lo + HW_PAD] = hev.y;
        s_cur[s_lo + 2 * HW_PAD] = hev.z;
        s_v[s_lo] = 0.0f;
        s_v[s_lo + HW_PAD] = 0.0f;
        s_v[s_lo + 2 * HW_PAD] = 0.0f;
    }
    __syncthreads();

    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.5f * dt;
    const float c_o = 0.25f * dt;
    constexpr float inv_chw = 1.0f / static_cast<float>(CHW);
    constexpr float inv_hw = 1.0f / static_cast<float>(HW);

    for (int k = 0; k < k_ticks; ++k) {
        float local_sq = 0.0f;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int base_c = c * 3 * HW_PAD;
            const int hu = (h > 0) ? (h - 1) : 0;
            const int hd = (h + 1 < TH) ? (h + 1) : (TH - 1);
            const int wl = (w > 0) ? (w - 1) : 0;
            const int wr = (w + 1 < TW) ? (w + 1) : (TW - 1);
            const float3 sc = make_float3(s_cur[base_c + hw], s_cur[base_c + HW_PAD + hw], s_cur[base_c + 2 * HW_PAD + hw]);
            const int i0 = hu * TW + w, i1 = hd * TW + w, i2 = h * TW + wl, i3 = h * TW + wr;
            const float rx = sc.x - 0.25f * (s_cur[base_c + i0] + s_cur[base_c + i1] + s_cur[base_c + i2] + s_cur[base_c + i3]);
            const float ry = sc.y - 0.25f * (s_cur[base_c + HW_PAD + i0] + s_cur[base_c + HW_PAD + i1] + s_cur[base_c + HW_PAD + i2] + s_cur[base_c + HW_PAD + i3]);
            const float rz = sc.z - 0.25f * (s_cur[base_c + 2 * HW_PAD + i0] + s_cur[base_c + 2 * HW_PAD + i1] + s_cur[base_c + 2 * HW_PAD + i2] + s_cur[base_c + 2 * HW_PAD + i3]);
            local_sq = fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, local_sq)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
        if (lane == 0) s_red[warp] = local_sq;

        // Parallel warp-per-channel mean field (no 144-step serial loop!)
        if constexpr (USE_MF) {
            for (int d = warp; d < D; d += 6) {
                const int d_base = d * HW_PAD;
                float acc = 0.0f;
                for (int hw = lane; hw < HW; hw += 32) acc += s_cur[d_base + hw];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
                if (lane == 0) {
                    const float mv = acc * inv_hw;
                    s_mean[d] = mv;
                    if constexpr (SAVE_TRAJ) {
                        if (smean_traj != nullptr) smean_traj[(k * B + b) * D + d] = mv;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
            const float g_val = 1.0f + wk_kappa * (tot * inv_chw);
            s_gwk_b = g_val;
            if (k == 0 && g_wk_tick0_out != nullptr) g_wk_tick0_out[b] = g_val;
            if constexpr (SAVE_TRAJ) {
                if (gwk_traj != nullptr) gwk_traj[k * B + b] = g_val;
            }
        }

        const int dil = (use_dilated_wave && (k & 1)) ? 2 : 1;
        for (int i = tid; i < DHW; i += 192) {
            const int d = i / HW;
            const int hw = i - d * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int d_base = d * HW_PAD;
            const int w_base = d * 9;
            float acc = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = h + (kh - 1) * dil;
                if (ih >= 0 && ih < TH) {
                    const int row_base = d_base + ih * TW;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = w + (kw - 1) * dil;
                        if (iw >= 0 && iw < TW) {
                            acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_cur[row_base + iw], acc);
                        }
                    }
                }
            }
            s_exd[d_base + hw] = acc;
        }
        __syncthreads();

        const float g_wk = s_gwk_b;
        const int tk_off = k * BDHW + sample_off;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int lo_s = c * 3 * HW_PAD + hw;
            const int lo_g = c * 3 * HW + hw;
            const int o = c * 3;
            const float3 s0 = make_float3(s_cur[lo_s], s_cur[lo_s + HW_PAD], s_cur[lo_s + 2 * HW_PAD]);
            const float3 v0 = make_float3(s_v[lo_s], s_v[lo_s + HW_PAD], s_v[lo_s + 2 * HW_PAD]);

            float ex0 = 0.0f, ex1 = 0.0f, ex2 = 0.0f;
            const float* wp0 = &s_wpw[(o + 0) * D];
            const float* wp1 = &s_wpw[(o + 1) * D];
            const float* wp2 = &s_wpw[(o + 2) * D];
            #pragma unroll
            for (int di = 0; di < D; ++di) {
                const float xv = s_exd[di * HW_PAD + hw];
                ex0 = fmaf(wp0[di], xv, ex0);
                ex1 = fmaf(wp1[di], xv, ex1);
                ex2 = fmaf(wp2[di], xv, ex2);
            }
            const float3 exv = make_float3(ex0, ex1, ex2);

            float3 he_eff = load_bc3hw(h_ext_in, sample_off + lo_g, HW);
            if constexpr (USE_MF) {
                he_eff = make_float3(
                    fmaf(s_wg[o], s_mean[o], he_eff.x),
                    fmaf(s_wg[o + 1], s_mean[o + 1], he_eff.y),
                    fmaf(s_wg[o + 2], s_mean[o + 2], he_eff.z)
                );
            }
            const float3 an = make_float3(s_an[o], s_an[o + 1], s_an[o + 2]);
            const float3 bi = make_float3(s_bi[o], s_bi[o + 1], s_bi[o + 2]);
            const float3 h_raw = add3(add3(he_eff, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
            const float h_sq = dot3(h_raw, h_raw);
            const float inv_r = rsqrtf(h_sq + 1.0f);
            const float3 h_eff = scale3(inv_r, h_raw);

            const float3 vt0 = proj_tan_fwd(s0, v0);
            const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
            const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
            const float3 v1_t = par_trans_fwd(s_mid, v1);
            const float theta = c_o * dot3(s_mid, h_eff);
            float st, ct;
            __sincosf(theta, &st, &ct);
            const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
            const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
            const float3 v2_t = par_trans_fwd(s1, v2);
            const float3 vf = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

            if constexpr (SAVE_TRAJ) {
                store_bc3hw(s_traj, tk_off + lo_g, HW, s0);
                store_bc3hw(v_traj, tk_off + lo_g, HW, v0);
                store_bc3hw(ex_traj, tk_off + lo_g, HW, exv);
                store_bc3hw(heff_traj, tk_off + lo_g, HW, h_eff);
            }
            s_nxt[lo_s] = s1.x;
            s_nxt[lo_s + HW_PAD] = s1.y;
            s_nxt[lo_s + 2 * HW_PAD] = s1.z;
            s_v[lo_s] = vf.x;
            s_v[lo_s + HW_PAD] = vf.y;
            s_v[lo_s + 2 * HW_PAD] = vf.z;

            if (k == k_ticks - 1) {
                store_bc3hw(s_out, sample_off + lo_g, HW, s1);
                store_bc3hw(s_prev_out, sample_off + lo_g, HW, s0);
                store_bc3hw(v_out, sample_off + lo_g, HW, vf);
                store_bc3hw(h_eff_out, sample_off + lo_g, HW, h_eff);
                tens_out[tens_off + idx] = sqrtf(fmaxf(h_sq, 1e-12f));
            }
        }
        __syncthreads();
        if (k + 1 < k_ticks) {
            for (int i = tid; i < D_PAD; i += 192) s_cur[i] = s_nxt[i];
            __syncthreads();
        }
    }
}

// Kernel 6: Per-sample g_wk & optional mean-field BAOAB tick backward (<= 80 regs, 0 B spills)
extern "C" __global__ __launch_bounds__(256)
void s2_baoab_tick_ps_bwd_kernel(
    const float* __restrict__ s_in,
    const float* __restrict__ v_in,
    const float* __restrict__ h_ext,
    const float* __restrict__ ex,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ w_global,   // (C, 3) or nullptr
    const float* __restrict__ s_mean,     // (B, C, 3) or nullptr
    const float* __restrict__ g_wk_ps,    // (B,)
    const float* __restrict__ h_eff_saved,
    const float* __restrict__ d_s_out,
    const float* __restrict__ d_v_out,
    const float* __restrict__ d_h_eff_out,
    const float* __restrict__ d_tens_out,
    float* __restrict__ d_s_in,
    float* __restrict__ d_v_in,
    float* __restrict__ d_h_ext_acc,      // ACCUMULATES across ticks!
    float* __restrict__ d_ex,
    float* __restrict__ d_aniso,
    float* __restrict__ d_bias,
    float* __restrict__ d_w_global,       // may be nullptr
    float* __restrict__ d_s_mean,         // (B, C, 3), may be nullptr
    float* __restrict__ d_g_wk_ps,        // (B,)
    int B, int C, int HW,
    float dt, float mu, float damp,
    int use_mean_field
) {
    __shared__ float s_dan[S2_MONO_D_MAX];
    __shared__ float s_dbi[S2_MONO_D_MAX];
    __shared__ float s_dwg[S2_MONO_D_MAX];

    const int tid = threadIdx.x;
    const int c3 = C * 3;
    if (tid < c3) {
        s_dan[tid] = 0.0f;
        s_dbi[tid] = 0.0f;
        s_dwg[tid] = 0.0f;
    }
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + tid;
    const int total = B * C * HW;
    if (idx < total) {
        const int hw = idx % HW;
        const int bc = idx / HW;
        const int c = bc % C;
        const int b = bc / C;
        const int base = bc * 3 * HW + hw;
        const int o = c * 3;

        const float g_wk = g_wk_ps[b];
        const float3 s0 = load_bc3hw(s_in, base, HW);
        const float3 v0 = load_bc3hw(v_in, base, HW);
        const float3 h_eff = load_bc3hw(h_eff_saved, base, HW);

        const float c_b = 0.5f * dt * mu;
        const float c_a = 0.5f * dt;
        const float c_o = 0.25f * dt;

        const float3 vt0 = proj_tan_fwd(s0, v0);
        const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
        const float3 w1 = scale3(c_a, v1);
        const float3 s_mid = rodrigues_norm_fwd(s0, w1);
        const float3 v1_t = par_trans_fwd(s_mid, v1);
        const float theta = c_o * dot3(s_mid, h_eff);
        float st, ct;
        __sincosf(theta, &st, &ct);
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

        float3 d_vpre = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s1, v_pre, d_vf, d_s1, d_vpre);
        float3 d_v2t = d_vpre;
        const float3 cb_dvpre = scale3(c_b, d_vpre);
        d_s1 = add3(d_s1, cross3(h_eff, cb_dvpre));
        d_heff = add3(d_heff, cross3(cb_dvpre, s1));

        float3 d_v2 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s1, v2, d_v2t, d_s1, d_v2);

        float3 d_smid = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w2 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s_mid, w2, d_s1, d_smid, d_w2);
        d_v2 = add3(d_v2, scale3(c_a, d_w2));

        const float3 dp = scale3(damp, d_v2);
        const float d_theta = dot3(dp, add3(scale3(-st, v1_t), scale3(ct, cr)));
        const float3 d_cr = scale3(st, dp);
        float3 d_v1t = add3(scale3(ct, dp), cross3(d_cr, s_mid));
        d_smid = add3(d_smid, add3(cross3(v1_t, d_cr), scale3(c_o * d_theta, h_eff)));
        d_heff = add3(d_heff, scale3(c_o * d_theta, s_mid));

        float3 d_v1 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s_mid, v1, d_v1t, d_smid, d_v1);

        float3 d_s0 = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w1 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s0, w1, d_smid, d_s0, d_w1);
        d_v1 = add3(d_v1, scale3(c_a, d_w1));

        const float3 cb_dv1 = scale3(c_b, d_v1);
        d_s0 = add3(d_s0, cross3(h_eff, cb_dv1));
        d_heff = add3(d_heff, cross3(cb_dv1, s0));
        float3 d_v0 = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s0, v0, d_v1, d_s0, d_v0);

        float3 he = load_bc3hw(h_ext, base, HW);
        float3 sm_v = make_float3(0.0f, 0.0f, 0.0f);
        float3 wg_v = make_float3(0.0f, 0.0f, 0.0f);
        if (use_mean_field && w_global != nullptr && s_mean != nullptr) {
            wg_v = load_c3(w_global, c);
            sm_v = load_c3(s_mean, bc);
            he = add3(he, mul3(wg_v, sm_v));
        }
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
        const float3 prev_dhe = load_bc3hw(d_h_ext_acc, base, HW);
        store_bc3hw(d_h_ext_acc, base, HW, add3(prev_dhe, d_hraw));
        store_bc3hw(d_ex, base, HW, scale3(g_wk, d_hraw));

        const float3 dan_v = mul3(d_hraw, s0);
        atomicAdd(&s_dan[o], dan_v.x);
        atomicAdd(&s_dan[o + 1], dan_v.y);
        atomicAdd(&s_dan[o + 2], dan_v.z);
        atomicAdd(&s_dbi[o], d_hraw.x);
        atomicAdd(&s_dbi[o + 1], d_hraw.y);
        atomicAdd(&s_dbi[o + 2], d_hraw.z);
        if (use_mean_field && d_w_global != nullptr && d_s_mean != nullptr) {
            const float3 dwg_v = mul3(d_hraw, sm_v);
            atomicAdd(&s_dwg[o], dwg_v.x);
            atomicAdd(&s_dwg[o + 1], dwg_v.y);
            atomicAdd(&s_dwg[o + 2], dwg_v.z);
            const float3 dsm_v = mul3(d_hraw, wg_v);
            atomicAdd(&d_s_mean[bc * 3 + 0], dsm_v.x);
            atomicAdd(&d_s_mean[bc * 3 + 1], dsm_v.y);
            atomicAdd(&d_s_mean[bc * 3 + 2], dsm_v.z);
        }
        atomicAdd(&d_g_wk_ps[b], dot3(d_hraw, exv));
    }
    __syncthreads();
    if (tid < c3) {
        atomicAdd(&d_aniso[tid], s_dan[tid]);
        atomicAdd(&d_bias[tid], s_dbi[tid]);
        if (use_mean_field && d_w_global != nullptr) atomicAdd(&d_w_global[tid], s_dwg[tid]);
    }
}

// Kernel 7: Fused per-sample 1x1 PW + 3x3 DW (dilated) + WK + mean-field backward (1 block = 1 sample)
extern "C" __global__ __launch_bounds__(256)
void s2_ex_dw_pw_wk_bwd_kernel(
    const float* __restrict__ s_in,       // (B, C, 3, H, W)
    const float* __restrict__ w_dw,       // (D, 9)
    const float* __restrict__ w_pw,       // (D, D)
    const float* __restrict__ d_ex,       // (B, C, 3, H, W)
    const float* __restrict__ d_s_mean,   // (B, C, 3) or nullptr
    const float* __restrict__ d_g_wk_ps,  // (B,)
    float* __restrict__ d_s_inout,        // (B, C, 3, H, W) IN/OUT (+= conv/wk/mf grads)
    float* __restrict__ d_w_dw,           // (D, 9)
    float* __restrict__ d_w_pw,           // (D, D)
    int B, int C, int H, int W, int dil, float wk_kappa, int use_mean_field
) {
    __shared__ float s_cur[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_exd[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_dexd[S2_MONO_D_MAX * S2_MONO_HW_MAX];
    __shared__ float s_wdw[S2_MONO_D_MAX * 9];
    __shared__ float s_wpw[S2_MONO_D_MAX * S2_MONO_D_MAX];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int HW = H * W;
    const int D = C * 3;
    const int CHW = C * HW;
    const int DHW = D * HW;
    const int sample_off = b * DHW;

    for (int i = tid; i < DHW; i += 256) s_cur[i] = s_in[sample_off + i];
    for (int i = tid; i < D * 9; i += 256) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 256) s_wpw[i] = w_pw[i];
    __syncthreads();

    // 1. Recompute ex_d (zero-padded 3x3 DW) into s_exd AND d_ex_d = W_pw^T @ d_ex into s_dexd
    for (int i = tid; i < DHW; i += 256) {
        const int d = i / HW;
        const int hw = i - d * HW;
        const int h = hw / W;
        const int w = hw - h * W;
        const int d_base = d * HW;
        const int w_base = d * 9;
        float acc = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = h + (kh - 1) * dil;
            if (ih >= 0 && ih < H) {
                const int row_base = d_base + ih * W;
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = w + (kw - 1) * dil;
                    if (iw >= 0 && iw < W) {
                        acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_cur[row_base + iw], acc);
                    }
                }
            }
        }
        s_exd[i] = acc;

        float g_acc = 0.0f;
        for (int dout = 0; dout < D; ++dout) {
            g_acc = fmaf(s_wpw[dout * D + d], d_ex[sample_off + dout * HW + hw], g_acc);
        }
        s_dexd[i] = g_acc;
    }
    __syncthreads();

    // 2. Weight grads d_w_pw[dout, din] (1 atomicAdd per block per weight!)
    for (int idx = tid; idx < D * D; idx += 256) {
        const int dout = idx / D;
        const int din = idx - dout * D;
        const int o_base = sample_off + dout * HW;
        const int i_base = din * HW;
        float acc = 0.0f;
        for (int hw = 0; hw < HW; ++hw) acc = fmaf(d_ex[o_base + hw], s_exd[i_base + hw], acc);
        if (acc != 0.0f) atomicAdd(&d_w_pw[idx], acc);
    }

    // 3. Weight grads d_w_dw[d, kh*3+kw] (1 atomicAdd per block per weight!)
    for (int idx = tid; idx < D * 9; idx += 256) {
        const int d = idx / 9;
        const int kk = idx - d * 9;
        const int kh = kk / 3;
        const int kw = kk - kh * 3;
        const int oh = (kh - 1) * dil;
        const int ow = (kw - 1) * dil;
        const int d_base = d * HW;
        float acc = 0.0f;
        for (int h = 0; h < H; ++h) {
            const int ih = h + oh;
            if (ih >= 0 && ih < H) {
                for (int w = 0; w < W; ++w) {
                    const int iw = w + ow;
                    if (iw >= 0 && iw < W) {
                        acc = fmaf(s_dexd[d_base + h * W + w], s_cur[d_base + ih * W + iw], acc);
                    }
                }
            }
        }
        if (acc != 0.0f) atomicAdd(&d_w_dw[idx], acc);
    }

    // 4. Input grad d_s_in += (3x3 DW^T @ d_ex_d) + (WK_bwd) + (mean_field_bwd)
    const float wk_scale = d_g_wk_ps[b] * (2.0f * wk_kappa / static_cast<float>(CHW));
    const float inv_hw = 1.0f / static_cast<float>(HW);
    for (int i = tid; i < DHW; i += 256) {
        const int d = i / HW;
        const int hw = i - d * HW;
        const int h = hw / W;
        const int w = hw - h * W;
        const int d_base = d * HW;
        const int w_base = d * 9;
        float g_dw = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int oh = h - (kh - 1) * dil;
            if (oh >= 0 && oh < H) {
                const int row_base = d_base + oh * W;
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int ow = w - (kw - 1) * dil;
                    if (ow >= 0 && ow < W) {
                        g_dw = fmaf(s_wdw[w_base + kh * 3 + kw], s_dexd[row_base + ow], g_dw);
                    }
                }
            }
        }
        // Per-sample WK scalar adjoint for component (d % 3) of channel (d / 3)
        const int c = d / 3;
        const int comp = d - c * 3;
        const int c_off = c * 3 * HW + comp * HW;
        auto res_at = [&](int hh, int ww) -> float {
            const int hu = (hh > 0) ? (hh - 1) : 0;
            const int hd = (hh + 1 < H) ? (hh + 1) : (H - 1);
            const int wl = (ww > 0) ? (ww - 1) : 0;
            const int wr = (ww + 1 < W) ? (ww + 1) : (W - 1);
            const float nsum = s_cur[c_off + hu * W + ww] + s_cur[c_off + hd * W + ww]
                             + s_cur[c_off + hh * W + wl] + s_cur[c_off + hh * W + wr];
            return s_cur[c_off + hh * W + ww] - 0.25f * nsum;
        };
        float w_self = 1.0f;
        float wk_acc = 0.0f;
        if (h == 0) w_self -= 0.25f;
        if (h + 1 < H) wk_acc += -0.25f * res_at(h + 1, w);
        if (h == H - 1) w_self -= 0.25f;
        if (h > 0) wk_acc += -0.25f * res_at(h - 1, w);
        if (w == 0) w_self -= 0.25f;
        if (w + 1 < W) wk_acc += -0.25f * res_at(h, w + 1);
        if (w == W - 1) w_self -= 0.25f;
        if (w > 0) wk_acc += -0.25f * res_at(h, w - 1);
        wk_acc += w_self * res_at(h, w);

        float g_mf = (use_mean_field && d_s_mean != nullptr) ? (d_s_mean[b * D + d] * inv_hw) : 0.0f;
        d_s_inout[sample_off + i] += g_dw + wk_scale * wk_acc + g_mf;
    }
}

// 3D Reduced-SMEM (6->3) Dynamic-Shared-Memory Stage Mono-Kernel Forward (D=24 @ 16x16, D=36 @ 8x8)
// Stores only s_cur + s_exd + small weights in dynamic SMEM; streams h_ext directly from L1/L2.
// Keeps FP32 register BAOAB + Rodrigues + parallel transport + Weil-Kahler + optional mean-field.
template <int TC, int TH, int TW, bool USE_MF, bool SAVE_TRAJ>
__global__ __launch_bounds__(192)
void s2_stage_mono_fwd_3d_tmpl(
    const float* __restrict__ h_ext_in,
    const float* __restrict__ w_dw,
    const float* __restrict__ w_pw,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ w_global,
    float* __restrict__ s_out,
    float* __restrict__ s_prev_out,
    float* __restrict__ v_out,
    float* __restrict__ h_eff_out,
    float* __restrict__ tens_out,
    float* __restrict__ g_wk_tick0_out,
    float* __restrict__ s_traj,
    float* __restrict__ v_traj,
    float* __restrict__ ex_traj,
    float* __restrict__ heff_traj,
    float* __restrict__ smean_traj,
    float* __restrict__ gwk_traj,
    int B, int k_ticks,
    float dt, float mu, float damp, float wk_kappa,
    int use_dilated_wave
) {
    constexpr int D = TC * 3;
    constexpr int HW = TH * TW;
    constexpr int HW_PAD = HW | 1;
    constexpr int CHW = TC * HW;
    constexpr int DHW = D * HW;
    constexpr int D_PAD = D * HW_PAD;

    extern __shared__ float smem[];
    float* s_cur = smem;                                       // D_PAD
    float* s_exd = s_cur + D_PAD;                              // D_PAD
    float* s_wdw = s_exd + D_PAD;                              // D * 9
    float* s_wpw = s_wdw + (D * 9);                            // D * D
    float* s_an  = s_wpw + (D * D);                            // D
    float* s_bi  = s_an + D;                                   // D
    float* s_wg  = s_bi + D;                                   // D
    float* s_mean = s_wg + D;                                  // D
    __shared__ float s_red[6];
    __shared__ float s_gwk_b;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sample_off = b * DHW;
    const int tens_off = b * CHW;
    const int BDHW = B * DHW;

    for (int i = tid; i < D * 9; i += 192) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 192) s_wpw[i] = w_pw[i];
    if (tid < D) {
        s_an[tid] = aniso[tid];
        s_bi[tid] = bias[tid];
        s_wg[tid] = USE_MF ? w_global[tid] : 0.0f;
    }
    for (int i = tid; i < DHW; i += 192) {
        const int d = i / HW;
        const int hw = i - d * HW;
        s_cur[d * HW_PAD + hw] = h_ext_in[sample_off + i];
        v_out[sample_off + i] = 0.0f;
    }
    __syncthreads();

    const float c_a = 0.5f * dt;
    const float c_b = 0.5f * dt * mu;
    const float c_o = 0.25f * dt;
    const float inv_chw = 1.0f / static_cast<float>(CHW);
    const float inv_hw = 1.0f / static_cast<float>(HW);

    for (int k = 0; k < k_ticks; ++k) {
        // 1. Weil-Kahler spatial spin frustration energy e_def
        float local_e = 0.0f;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int hu = (h > 0) ? (h - 1) : 0;
            const int hd = (h + 1 < TH) ? (h + 1) : (TH - 1);
            const int wl = (w > 0) ? (w - 1) : 0;
            const int wr = (w + 1 < TW) ? (w + 1) : (TW - 1);
            const int b0 = (c * 3) * HW_PAD;
            const int b1 = b0 + HW_PAD;
            const int b2 = b1 + HW_PAD;
            const float sx = s_cur[b0 + hw];
            const float sy = s_cur[b1 + hw];
            const float sz = s_cur[b2 + hw];
            const float nx = 0.25f * (s_cur[b0 + hu * TW + w] + s_cur[b0 + hd * TW + w] + s_cur[b0 + h * TW + wl] + s_cur[b0 + h * TW + wr]);
            const float ny = 0.25f * (s_cur[b1 + hu * TW + w] + s_cur[b1 + hd * TW + w] + s_cur[b1 + h * TW + wl] + s_cur[b1 + h * TW + wr]);
            const float nz = 0.25f * (s_cur[b2 + hu * TW + w] + s_cur[b2 + hd * TW + w] + s_cur[b2 + h * TW + wl] + s_cur[b2 + h * TW + wr]);
            const float dx = sx - nx, dy = sy - ny, dz = sz - nz;
            local_e += dx * dx + dy * dy + dz * dz;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_e += __shfl_xor_sync(0xffffffffu, local_e, off);
        if (lane == 0) s_red[warp] = local_e;

        if constexpr (USE_MF) {
            for (int d = warp; d < D; d += 6) {
                const int d_base = d * HW_PAD;
                float acc = 0.0f;
                for (int hw = lane; hw < HW; hw += 32) acc += s_cur[d_base + hw];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
                if (lane == 0) s_mean[d] = acc * inv_hw;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
            const float g = 1.0f + wk_kappa * (tot * inv_chw);
            s_gwk_b = g;
            if (k == 0) g_wk_tick0_out[b] = g;
            if constexpr (SAVE_TRAJ) gwk_traj[k * B + b] = g;
        }
        if constexpr (SAVE_TRAJ && USE_MF) {
            if (tid < D) smean_traj[k * B * D + b * D + tid] = s_mean[tid];
        }

        // 2. Zero-padded 3x3 depthwise exchange conv -> s_exd
        const int dil = (use_dilated_wave && (k & 1)) ? 2 : 1;
        for (int i = tid; i < DHW; i += 192) {
            const int d = i / HW;
            const int hw = i - d * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int d_base = d * HW_PAD;
            const int w_base = d * 9;
            float acc = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = h + (kh - 1) * dil;
                if (ih >= 0 && ih < TH) {
                    const int row_base = d_base + ih * TW;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = w + (kw - 1) * dil;
                        if (iw >= 0 && iw < TW) {
                            acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_cur[row_base + iw], acc);
                        }
                    }
                }
            }
            s_exd[d_base + hw] = acc;
        }
        __syncthreads();

        // 3. Pointwise exchange + Glial + FP32 BAOAB tick (streaming h_ext from L1/L2, writing global outputs)
        const float g_wk = s_gwk_b;
        const int t_base = k * BDHW + sample_off;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int o = c * 3;
            const int lo_s = o * HW_PAD + hw;
            const int lo_g = sample_off + o * HW + hw;

            const float3 s0 = make_float3(s_cur[lo_s], s_cur[lo_s + HW_PAD], s_cur[lo_s + 2 * HW_PAD]);
            const float3 v0 = make_float3(v_out[lo_g], v_out[lo_g + HW], v_out[lo_g + 2 * HW]);
            const float3 he = make_float3(h_ext_in[lo_g], h_ext_in[lo_g + HW], h_ext_in[lo_g + 2 * HW]);

            float ex0 = 0.0f, ex1 = 0.0f, ex2 = 0.0f;
            const float* wp0 = &s_wpw[(o + 0) * D];
            const float* wp1 = &s_wpw[(o + 1) * D];
            const float* wp2 = &s_wpw[(o + 2) * D];
            for (int di = 0; di < D; ++di) {
                const float xv = s_exd[di * HW_PAD + hw];
                ex0 = fmaf(wp0[di], xv, ex0);
                ex1 = fmaf(wp1[di], xv, ex1);
                ex2 = fmaf(wp2[di], xv, ex2);
            }

            float3 he_eff = he;
            if constexpr (USE_MF) {
                he_eff = make_float3(
                    fmaf(s_wg[o], s_mean[o], he.x),
                    fmaf(s_wg[o + 1], s_mean[o + 1], he.y),
                    fmaf(s_wg[o + 2], s_mean[o + 2], he.z)
                );
            }
            const float3 h_raw = make_float3(
                he_eff.x + s_bi[o] + s_an[o] * s0.x + g_wk * ex0,
                he_eff.y + s_bi[o + 1] + s_an[o + 1] * s0.y + g_wk * ex1,
                he_eff.z + s_bi[o + 2] + s_an[o + 2] * s0.z + g_wk * ex2
            );
            const float h_sq = dot3(h_raw, h_raw);
            const float3 h_eff = scale3(rsqrtf(h_sq + 1.0f), h_raw);

            const float3 v1 = add3(proj_tan_fwd(s0, v0), scale3(c_b, cross3(s0, h_eff)));
            const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
            const float3 v1_t = par_trans_fwd(s_mid, v1);
            const float theta = c_o * dot3(s_mid, h_eff);
            float st, ct;
            __sincosf(theta, &st, &ct);
            const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
            const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
            const float3 v2_t = par_trans_fwd(s1, v2);
            const float3 vf = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

            if constexpr (SAVE_TRAJ) {
                const int lo_t = t_base + o * HW + hw;
                s_traj[lo_t] = s0.x;          s_traj[lo_t + HW] = s0.y;          s_traj[lo_t + 2 * HW] = s0.z;
                v_traj[lo_t] = v0.x;          v_traj[lo_t + HW] = v0.y;          v_traj[lo_t + 2 * HW] = v0.z;
                ex_traj[lo_t] = ex0;          ex_traj[lo_t + HW] = ex1;          ex_traj[lo_t + 2 * HW] = ex2;
                heff_traj[lo_t] = h_eff.x;    heff_traj[lo_t + HW] = h_eff.y;    heff_traj[lo_t + 2 * HW] = h_eff.z;
            }
            if (k == k_ticks - 1) {
                s_prev_out[lo_g] = s0.x;     s_prev_out[lo_g + HW] = s0.y;     s_prev_out[lo_g + 2 * HW] = s0.z;
                h_eff_out[lo_g] = h_eff.x;   h_eff_out[lo_g + HW] = h_eff.y;   h_eff_out[lo_g + 2 * HW] = h_eff.z;
                tens_out[tens_off + idx] = sqrtf(fmaxf(h_sq, 1e-12f));
            }
            s_out[lo_g] = s1.x;              s_out[lo_g + HW] = s1.y;          s_out[lo_g + 2 * HW] = s1.z;
            v_out[lo_g] = vf.x;              v_out[lo_g + HW] = vf.y;          v_out[lo_g + 2 * HW] = vf.z;
        }
        __syncthreads();
        if (k + 1 < k_ticks) {
            for (int i = tid; i < DHW; i += 192) {
                const int d = i / HW;
                const int hw = i - d * HW;
                s_cur[d * HW_PAD + hw] = s_out[sample_off + i];
            }
            __syncthreads();
        }
    }
}

extern "C" int launch_s2_stage_mono_fwd(
    const float* h_ext_in, const float* w_dw, const float* w_pw,
    const float* aniso, const float* bias, const float* w_global,
    float* s_out, float* s_prev_out, float* v_out, float* h_eff_out,
    float* tens_out, float* g_wk_tick0_out,
    float* s_traj, float* v_traj, float* ex_traj, float* heff_traj,
    float* smean_traj, float* gwk_traj,
    int B, int C, int H, int W, int k_ticks,
    float dt, float mu, float damp, float wk_kappa,
    int use_dilated_wave, int use_mean_field, int save_traj,
    cudaStream_t stream
) {
    if (C == 4 && H == 12 && W == 12) {
        if (use_mean_field && w_global != nullptr) {
            if (save_traj) {
                s2_stage_mono_fwd_tmpl<4, 12, 12, true, true><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_tmpl<4, 12, 12, true, false><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        } else {
            if (save_traj) {
                s2_stage_mono_fwd_tmpl<4, 12, 12, false, true><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_tmpl<4, 12, 12, false, false><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (C == 5 && H == 6 && W == 6) {
        if (use_mean_field && w_global != nullptr) {
            if (save_traj) {
                s2_stage_mono_fwd_tmpl<5, 6, 6, true, true><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_tmpl<5, 6, 6, true, false><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        } else {
            if (save_traj) {
                s2_stage_mono_fwd_tmpl<5, 6, 6, false, true><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_tmpl<5, 6, 6, false, false><<<B, 192, 0, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (C == 8 && H == 16 && W == 16) {
        constexpr int D = 24;
        constexpr int HW_PAD = 257;
        constexpr size_t SMEM_BYTES = static_cast<size_t>(2 * D * HW_PAD + D * 9 + D * D + 4 * D) * sizeof(float);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<8, 16, 16, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<8, 16, 16, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<8, 16, 16, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<8, 16, 16, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            attr_set = true;
        }
        if (use_mean_field && w_global != nullptr) {
            if (save_traj) {
                s2_stage_mono_fwd_3d_tmpl<8, 16, 16, true, true><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_3d_tmpl<8, 16, 16, true, false><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        } else {
            if (save_traj) {
                s2_stage_mono_fwd_3d_tmpl<8, 16, 16, false, true><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_3d_tmpl<8, 16, 16, false, false><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (C == 12 && H == 8 && W == 8) {
        constexpr int D = 36;
        constexpr int HW_PAD = 65;
        constexpr size_t SMEM_BYTES = static_cast<size_t>(2 * D * HW_PAD + D * 9 + D * D + 4 * D) * sizeof(float);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<12, 8, 8, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<12, 8, 8, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<12, 8, 8, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            cudaFuncSetAttribute(s2_stage_mono_fwd_3d_tmpl<12, 8, 8, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            attr_set = true;
        }
        if (use_mean_field && w_global != nullptr) {
            if (save_traj) {
                s2_stage_mono_fwd_3d_tmpl<12, 8, 8, true, true><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_3d_tmpl<12, 8, 8, true, false><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        } else {
            if (save_traj) {
                s2_stage_mono_fwd_3d_tmpl<12, 8, 8, false, true><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            } else {
                s2_stage_mono_fwd_3d_tmpl<12, 8, 8, false, false><<<B, 192, SMEM_BYTES, stream>>>(
                    h_ext_in, w_dw, w_pw, aniso, bias, w_global,
                    s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
                    s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
                    B, k_ticks, dt, mu, damp, wk_kappa, use_dilated_wave);
            }
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (C > S2_MONO_C_MAX || H * W > S2_MONO_HW_MAX || C * H * W > 256 * S2_MONO_MAX_PER_T) return -1;
    s2_stage_mono_fwd_kernel<<<B, 256, 0, stream>>>(
        h_ext_in, w_dw, w_pw, aniso, bias, w_global,
        s_out, s_prev_out, v_out, h_eff_out, tens_out, g_wk_tick0_out,
        s_traj, v_traj, ex_traj, heff_traj, smean_traj, gwk_traj,
        B, C, H, W, k_ticks, dt, mu, damp, wk_kappa,
        use_dilated_wave, use_mean_field, save_traj
    );
    return static_cast<int>(cudaGetLastError());
}

// Templated per-sample fused backward mono-kernel: BAOAB + PW + DW + WK + MF in 1 launch!
// Eliminates d_ex_buf, d_g_wk_ps, d_s_mean DRAM traffic and 32/576-way serialized atomics.
template <int TC, int TH, int TW, bool USE_MF>
__global__ __launch_bounds__(192)
void s2_stage_mono_bwd_tmpl(
    const float* __restrict__ s_in,
    const float* __restrict__ v_in,
    const float* __restrict__ h_ext,
    const float* __restrict__ ex,
    const float* __restrict__ w_dw,
    const float* __restrict__ w_pw,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ w_global,
    const float* __restrict__ s_mean,
    const float* __restrict__ g_wk_ps,
    const float* __restrict__ h_eff_saved,
    const float* __restrict__ d_s_out,
    const float* __restrict__ d_v_out,
    const float* __restrict__ d_h_eff_out,
    const float* __restrict__ d_tens_out,
    float* __restrict__ d_s_in,
    float* __restrict__ d_v_in,
    float* __restrict__ d_h_ext_acc,
    float* __restrict__ d_w_dw,
    float* __restrict__ d_w_pw,
    float* __restrict__ d_aniso,
    float* __restrict__ d_bias,
    float* __restrict__ d_w_global,
    int dil, float dt, float mu, float damp, float wk_kappa
) {
    constexpr int HW = TH * TW;
    constexpr int HW_PAD = HW | 1;
    constexpr int D = TC * 3;
    constexpr int CHW = TC * HW;
    constexpr int DHW = D * HW;
    constexpr int D_PAD = D * HW_PAD;

    __shared__ float s_sin[D_PAD];
    __shared__ float s_buf0[D_PAD];   // d_hraw -> overwritten by d_ex_d
    __shared__ float s_buf1[D_PAD];   // d_ex
    __shared__ float s_buf2[D_PAD];   // ex_d
    __shared__ float s_wdw[D * 9];
    __shared__ float s_wpw[D * D];
    __shared__ float s_an[D];
    __shared__ float s_bi[D];
    __shared__ float s_wg[D];
    __shared__ float s_smean[D];
    __shared__ float s_dsmean[D];
    __shared__ float s_red[6];
    __shared__ float s_dgwk_b;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sample_off = b * DHW;
    const int tens_off = b * CHW;
    const float g_wk = g_wk_ps[b];
    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.5f * dt;
    const float c_o = 0.25f * dt;

    for (int i = tid; i < DHW; i += 192) {
        const int d = i / HW;
        const int hw = i - d * HW;
        s_sin[d * HW_PAD + hw] = s_in[sample_off + i];
    }
    for (int i = tid; i < D * 9; i += 192) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 192) s_wpw[i] = w_pw[i];
    if (tid < D) {
        s_an[tid] = aniso[tid];
        s_bi[tid] = bias[tid];
        if constexpr (USE_MF) {
            s_wg[tid] = w_global[tid];
            s_smean[tid] = s_mean[b * D + tid];
        }
    }
    __syncthreads();

    // 1. BAOAB + Glial + Tension backward (0 global atomics!)
    float dgwk_acc = 0.0f;
    for (int idx = tid; idx < CHW; idx += 192) {
        const int c = idx / HW;
        const int hw = idx - c * HW;
        const int o = c * 3;
        const int lo_s = o * HW_PAD + hw;
        const int lo_g = sample_off + o * HW + hw;

        const float3 s0 = make_float3(s_sin[lo_s], s_sin[lo_s + HW_PAD], s_sin[lo_s + 2 * HW_PAD]);
        const float3 v0 = load_bc3hw(v_in, lo_g, HW);
        const float3 h_eff = load_bc3hw(h_eff_saved, lo_g, HW);

        const float3 vt0 = proj_tan_fwd(s0, v0);
        const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
        const float3 w1 = scale3(c_a, v1);
        const float3 s_mid = rodrigues_norm_fwd(s0, w1);
        const float3 v1_t = par_trans_fwd(s_mid, v1);
        const float theta = c_o * dot3(s_mid, h_eff);
        float st, ct;
        __sincosf(theta, &st, &ct);
        const float3 cr = cross3(s_mid, v1_t);
        const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cr)));
        const float3 w2 = scale3(c_a, v2);
        const float3 s1 = rodrigues_norm_fwd(s_mid, w2);
        const float3 v2_t = par_trans_fwd(s1, v2);
        const float3 v_pre = add3(v2_t, scale3(c_b, cross3(s1, h_eff)));

        float3 d_s1 = load_bc3hw(d_s_out, lo_g, HW);
        const float3 d_vf = load_bc3hw(d_v_out, lo_g, HW);
        float3 d_heff = load_bc3hw(d_h_eff_out, lo_g, HW);
        const float d_tens = d_tens_out[tens_off + idx];

        float3 d_vpre = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s1, v_pre, d_vf, d_s1, d_vpre);
        float3 d_v2t = d_vpre;
        const float3 cb_dvpre = scale3(c_b, d_vpre);
        d_s1 = add3(d_s1, cross3(h_eff, cb_dvpre));
        d_heff = add3(d_heff, cross3(cb_dvpre, s1));

        float3 d_v2 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s1, v2, d_v2t, d_s1, d_v2);

        float3 d_smid = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w2 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s_mid, w2, d_s1, d_smid, d_w2);
        d_v2 = add3(d_v2, scale3(c_a, d_w2));

        const float3 dp = scale3(damp, d_v2);
        const float d_theta = dot3(dp, add3(scale3(-st, v1_t), scale3(ct, cr)));
        const float3 d_cr = scale3(st, dp);
        float3 d_v1t = add3(scale3(ct, dp), cross3(d_cr, s_mid));
        d_smid = add3(d_smid, add3(cross3(v1_t, d_cr), scale3(c_o * d_theta, h_eff)));
        d_heff = add3(d_heff, scale3(c_o * d_theta, s_mid));

        float3 d_v1 = make_float3(0.0f, 0.0f, 0.0f);
        par_trans_bwd(s_mid, v1, d_v1t, d_smid, d_v1);

        float3 d_s0 = make_float3(0.0f, 0.0f, 0.0f);
        float3 d_w1 = make_float3(0.0f, 0.0f, 0.0f);
        rodrigues_norm_bwd(s0, w1, d_smid, d_s0, d_w1);
        d_v1 = add3(d_v1, scale3(c_a, d_w1));

        const float3 cb_dv1 = scale3(c_b, d_v1);
        d_s0 = add3(d_s0, cross3(h_eff, cb_dv1));
        d_heff = add3(d_heff, cross3(cb_dv1, s0));
        float3 d_v0 = make_float3(0.0f, 0.0f, 0.0f);
        proj_tan_bwd(s0, v0, d_v1, d_s0, d_v0);

        float3 he = load_bc3hw(h_ext, lo_g, HW);
        if constexpr (USE_MF) {
            he = make_float3(
                fmaf(s_wg[o], s_smean[o], he.x),
                fmaf(s_wg[o + 1], s_smean[o + 1], he.y),
                fmaf(s_wg[o + 2], s_smean[o + 2], he.z)
            );
        }
        const float3 exv = load_bc3hw(ex, lo_g, HW);
        const float3 an = make_float3(s_an[o], s_an[o + 1], s_an[o + 2]);
        const float3 bi = make_float3(s_bi[o], s_bi[o + 1], s_bi[o + 2]);
        const float3 h_raw = add3(add3(he, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
        const float h_sq = dot3(h_raw, h_raw);
        const float inv_r = rsqrtf(h_sq + 1.0f);
        float3 d_hraw = scale3(inv_r, sub3(d_heff, scale3(dot3(d_heff, h_raw) * inv_r * inv_r, h_raw)));
        if (h_sq > 1e-12f) {
            d_hraw = add3(d_hraw, scale3(d_tens * rsqrtf(h_sq), h_raw));
        }

        d_s0 = add3(d_s0, mul3(an, d_hraw));
        store_bc3hw(d_s_in, lo_g, HW, d_s0);
        store_bc3hw(d_v_in, lo_g, HW, d_v0);
        const float3 prev_dhe = load_bc3hw(d_h_ext_acc, lo_g, HW);
        store_bc3hw(d_h_ext_acc, lo_g, HW, add3(prev_dhe, d_hraw));

        s_buf0[lo_s] = d_hraw.x;
        s_buf0[lo_s + HW_PAD] = d_hraw.y;
        s_buf0[lo_s + 2 * HW_PAD] = d_hraw.z;
        s_buf1[lo_s] = g_wk * d_hraw.x;
        s_buf1[lo_s + HW_PAD] = g_wk * d_hraw.y;
        s_buf1[lo_s + 2 * HW_PAD] = g_wk * d_hraw.z;
        dgwk_acc += dot3(d_hraw, exv);
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        dgwk_acc += __shfl_xor_sync(0xffffffffu, dgwk_acc, mask);
    }
    if (lane == 0) s_red[warp] = dgwk_acc;
    __syncthreads();
    if (tid == 0) {
        s_dgwk_b = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
    }

    // 2. Warp-parallel channel reduction for d_aniso, d_bias, d_w_global, s_dsmean (16 lanes/channel!)
    const int hw_group = tid >> 4;
    const int l16 = tid & 15;
    const unsigned int hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    for (int d = hw_group; d < D; d += 12) {
        const int base = d * HW_PAD;
        float db = 0.0f, da = 0.0f;
        for (int hw = l16; hw < HW; hw += 16) {
            const float dh = s_buf0[base + hw];
            db += dh;
            da = fmaf(dh, s_sin[base + hw], da);
        }
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            db += __shfl_xor_sync(hmask, db, mask);
            da += __shfl_xor_sync(hmask, da, mask);
        }
        if (l16 == 0) {
            atomicAdd(&d_bias[d], db);
            atomicAdd(&d_aniso[d], da);
            if constexpr (USE_MF) {
                atomicAdd(&d_w_global[d], db * s_smean[d]);
                s_dsmean[d] = db * s_wg[d];
            }
        }
    }
    __syncthreads();

    // 3. Recompute zero-padded 3x3 DW into s_buf2 AND d_ex_d = W_pw^T @ d_ex into s_buf0
    for (int i = tid; i < DHW; i += 192) {
        const int d = i / HW;
        const int hw = i - d * HW;
        const int h = hw / TW;
        const int w = hw - h * TW;
        const int d_base = d * HW_PAD;
        const int w_base = d * 9;
        float acc = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = h + (kh - 1) * dil;
            if (ih >= 0 && ih < TH) {
                const int row_base = d_base + ih * TW;
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = w + (kw - 1) * dil;
                    if (iw >= 0 && iw < TW) {
                        acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_sin[row_base + iw], acc);
                    }
                }
            }
        }
        s_buf2[d_base + hw] = acc;

        float g_acc = 0.0f;
        #pragma unroll
        for (int dout = 0; dout < D; ++dout) {
            g_acc = fmaf(s_wpw[dout * D + d], s_buf1[dout * HW_PAD + hw], g_acc);
        }
        s_buf0[d_base + hw] = g_acc;
    }
    __syncthreads();

    // 4. Weight grads d_w_pw & d_w_dw (1 atomicAdd per CTA per weight!)
    for (int idx = tid; idx < D * D; idx += 192) {
        const int dout = idx / D;
        const int din = idx - dout * D;
        const int o_base = dout * HW_PAD;
        const int i_base = din * HW_PAD;
        float acc = 0.0f;
        for (int hw = 0; hw < HW; ++hw) acc = fmaf(s_buf1[o_base + hw], s_buf2[i_base + hw], acc);
        if (acc != 0.0f) atomicAdd(&d_w_pw[idx], acc);
    }
    for (int idx = tid; idx < D * 9; idx += 192) {
        const int d = idx / 9;
        const int kk = idx - d * 9;
        const int kh = kk / 3;
        const int kw = kk - kh * 3;
        const int oh = (kh - 1) * dil;
        const int ow = (kw - 1) * dil;
        const int d_base = d * HW_PAD;
        float acc = 0.0f;
        for (int h = 0; h < TH; ++h) {
            const int ih = h + oh;
            if (ih >= 0 && ih < TH) {
                for (int w = 0; w < TW; ++w) {
                    const int iw = w + ow;
                    if (iw >= 0 && iw < TW) {
                        acc = fmaf(s_buf0[d_base + h * TW + w], s_sin[d_base + ih * TW + iw], acc);
                    }
                }
            }
        }
        if (acc != 0.0f) atomicAdd(&d_w_dw[idx], acc);
    }

    // 5. Input grad d_s_in += DW^T @ d_ex_d + WK_bwd + mean_field_bwd
    const float wk_scale = s_dgwk_b * (2.0f * wk_kappa / static_cast<float>(CHW));
    const float inv_hw = 1.0f / static_cast<float>(HW);
    for (int i = tid; i < DHW; i += 192) {
        const int d = i / HW;
        const int hw = i - d * HW;
        const int h = hw / TW;
        const int w = hw - h * TW;
        const int d_base = d * HW_PAD;
        const int w_base = d * 9;
        float g_dw = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int oh = h - (kh - 1) * dil;
            if (oh >= 0 && oh < TH) {
                const int row_base = d_base + oh * TW;
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int ow = w - (kw - 1) * dil;
                    if (ow >= 0 && ow < TW) {
                        g_dw = fmaf(s_wdw[w_base + kh * 3 + kw], s_buf0[row_base + ow], g_dw);
                    }
                }
            }
        }
        auto res_at = [&](int hh, int ww) -> float {
            const int hu = (hh > 0) ? (hh - 1) : 0;
            const int hd = (hh + 1 < TH) ? (hh + 1) : (TH - 1);
            const int wl = (ww > 0) ? (ww - 1) : 0;
            const int wr = (ww + 1 < TW) ? (ww + 1) : (TW - 1);
            const float nsum = s_sin[d_base + hu * TW + ww] + s_sin[d_base + hd * TW + ww]
                             + s_sin[d_base + hh * TW + wl] + s_sin[d_base + hh * TW + wr];
            return s_sin[d_base + hh * TW + ww] - 0.25f * nsum;
        };
        float w_self = 1.0f;
        float wk_acc = 0.0f;
        if (h == 0) w_self -= 0.25f;
        if (h + 1 < TH) wk_acc += -0.25f * res_at(h + 1, w);
        if (h == TH - 1) w_self -= 0.25f;
        if (h > 0) wk_acc += -0.25f * res_at(h - 1, w);
        if (w == 0) w_self -= 0.25f;
        if (w + 1 < TW) wk_acc += -0.25f * res_at(h, w + 1);
        if (w == TW - 1) w_self -= 0.25f;
        if (w > 0) wk_acc += -0.25f * res_at(h, w - 1);
        wk_acc += w_self * res_at(h, w);

        float g_mf = 0.0f;
        if constexpr (USE_MF) {
            g_mf = s_dsmean[d] * inv_hw;
        }
        d_s_in[sample_off + i] += g_dw + wk_scale * wk_acc + g_mf;
    }
}

extern "C" int launch_s2_stage_mono_bwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* w_dw, const float* w_pw, const float* aniso, const float* bias,
    const float* w_global, const float* s_mean, const float* g_wk_ps, const float* h_eff_saved,
    const float* d_s_out, const float* d_v_out, const float* d_h_eff_out, const float* d_tens_out,
    float* d_s_in, float* d_v_in, float* d_h_ext_acc,
    float* d_w_dw, float* d_w_pw, float* d_aniso, float* d_bias, float* d_w_global,
    int B, int C, int H, int W, int dil,
    float dt, float mu, float damp, float wk_kappa, int use_mean_field,
    cudaStream_t stream
) {
    if (C == 4 && H == 12 && W == 12) {
        if (use_mean_field && w_global != nullptr && s_mean != nullptr && d_w_global != nullptr) {
            s2_stage_mono_bwd_tmpl<4, 12, 12, true><<<B, 192, 0, stream>>>(
                s_in, v_in, h_ext, ex, w_dw, w_pw, aniso, bias, w_global, s_mean, g_wk_ps, h_eff_saved,
                d_s_out, d_v_out, d_h_eff_out, d_tens_out,
                d_s_in, d_v_in, d_h_ext_acc, d_w_dw, d_w_pw, d_aniso, d_bias, d_w_global,
                dil, dt, mu, damp, wk_kappa);
        } else {
            s2_stage_mono_bwd_tmpl<4, 12, 12, false><<<B, 192, 0, stream>>>(
                s_in, v_in, h_ext, ex, w_dw, w_pw, aniso, bias, w_global, s_mean, g_wk_ps, h_eff_saved,
                d_s_out, d_v_out, d_h_eff_out, d_tens_out,
                d_s_in, d_v_in, d_h_ext_acc, d_w_dw, d_w_pw, d_aniso, d_bias, d_w_global,
                dil, dt, mu, damp, wk_kappa);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (C == 5 && H == 6 && W == 6) {
        if (use_mean_field && w_global != nullptr && s_mean != nullptr && d_w_global != nullptr) {
            s2_stage_mono_bwd_tmpl<5, 6, 6, true><<<B, 192, 0, stream>>>(
                s_in, v_in, h_ext, ex, w_dw, w_pw, aniso, bias, w_global, s_mean, g_wk_ps, h_eff_saved,
                d_s_out, d_v_out, d_h_eff_out, d_tens_out,
                d_s_in, d_v_in, d_h_ext_acc, d_w_dw, d_w_pw, d_aniso, d_bias, d_w_global,
                dil, dt, mu, damp, wk_kappa);
        } else {
            s2_stage_mono_bwd_tmpl<5, 6, 6, false><<<B, 192, 0, stream>>>(
                s_in, v_in, h_ext, ex, w_dw, w_pw, aniso, bias, w_global, s_mean, g_wk_ps, h_eff_saved,
                d_s_out, d_v_out, d_h_eff_out, d_tens_out,
                d_s_in, d_v_in, d_h_ext_acc, d_w_dw, d_w_pw, d_aniso, d_bias, d_w_global,
                dil, dt, mu, damp, wk_kappa);
        }
        return static_cast<int>(cudaGetLastError());
    }
    return -1;
}

extern "C" int launch_s2_baoab_tick_ps_bwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* aniso, const float* bias, const float* w_global,
    const float* s_mean, const float* g_wk_ps, const float* h_eff_saved,
    const float* d_s_out, const float* d_v_out, const float* d_h_eff_out, const float* d_tens_out,
    float* d_s_in, float* d_v_in, float* d_h_ext_acc, float* d_ex,
    float* d_aniso, float* d_bias, float* d_w_global, float* d_s_mean, float* d_g_wk_ps,
    int B, int C, int HW, float dt, float mu, float damp, int use_mean_field,
    cudaStream_t stream
) {
    const int total = B * C * HW;
    const int blocks = (total + 255) / 256;
    s2_baoab_tick_ps_bwd_kernel<<<blocks, 256, 0, stream>>>(
        s_in, v_in, h_ext, ex, aniso, bias, w_global, s_mean, g_wk_ps, h_eff_saved,
        d_s_out, d_v_out, d_h_eff_out, d_tens_out,
        d_s_in, d_v_in, d_h_ext_acc, d_ex, d_aniso, d_bias, d_w_global, d_s_mean, d_g_wk_ps,
        B, C, HW, dt, mu, damp, use_mean_field
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_ex_dw_pw_wk_bwd(
    const float* s_in, const float* w_dw, const float* w_pw,
    const float* d_ex, const float* d_s_mean, const float* d_g_wk_ps,
    float* d_s_inout, float* d_w_dw, float* d_w_pw,
    int B, int C, int H, int W, int dil, float wk_kappa, int use_mean_field,
    cudaStream_t stream
) {
    if (C > S2_MONO_C_MAX || H * W > S2_MONO_HW_MAX) return -1;
    s2_ex_dw_pw_wk_bwd_kernel<<<B, 256, 0, stream>>>(
        s_in, w_dw, w_pw, d_ex, d_s_mean, d_g_wk_ps,
        d_s_inout, d_w_dw, d_w_pw, B, C, H, W, dil, wk_kappa, use_mean_field
    );
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Kernel 8: Full-Cortex Binocular S^2 Inference Megakernel (c0=4, c1=5)
// Executes ENTIRE BinocularS2VisualCortex eval() forward in ONE CUDA launch!
// Static SMEM: ~43.7 KiB (< 48 KiB default), BLOCK=192, 0 B stack, 0 B spills.
// ============================================================================
template <int TC, int TH, int TW>
__device__ __forceinline__ void mega_run_stage(
    float* __restrict__ s_cur,
    float* __restrict__ s_nxt,
    float* __restrict__ s_he,
    float* __restrict__ s_v,
    float* __restrict__ s_exd,
    float* __restrict__ s_wdw,
    float* __restrict__ s_wpw,
    float* __restrict__ s_an,
    float* __restrict__ s_bi,
    float* __restrict__ s_wg,
    float* __restrict__ s_mean,
    float* __restrict__ s_red,
    float& s_gwk_b,
    float& s_tens_out,
    const float* __restrict__ w_dw,
    const float* __restrict__ w_pw,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ w_global,
    int k_ticks,
    float c_b, float c_a, float c_o, float damp, float wk_kappa,
    int use_dilated, int use_mf,
    int tid, int warp, int lane
) {
    constexpr int HW = TH * TW;
    constexpr int HW_PAD = HW | 1;
    constexpr int D = TC * 3;
    constexpr int CHW = TC * HW;
    constexpr int D_PAD = D * HW_PAD;
    constexpr float inv_chw = 1.0f / static_cast<float>(CHW);
    constexpr float inv_hw = 1.0f / static_cast<float>(HW);

    for (int i = tid; i < D * 9; i += 192) s_wdw[i] = w_dw[i];
    for (int i = tid; i < D * D; i += 192) s_wpw[i] = w_pw[i];
    if (tid < D) {
        s_an[tid] = aniso[tid];
        s_bi[tid] = bias[tid];
        s_wg[tid] = (use_mf && w_global != nullptr) ? w_global[tid] : 0.0f;
    }
    for (int i = tid; i < D_PAD; i += 192) {
        s_cur[i] = s_he[i];
        s_v[i] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < k_ticks; ++k) {
        float local_sq = 0.0f;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int base_c = c * 3 * HW_PAD;
            const int hu = (h > 0) ? (h - 1) : 0;
            const int hd = (h + 1 < TH) ? (h + 1) : (TH - 1);
            const int wl = (w > 0) ? (w - 1) : 0;
            const int wr = (w + 1 < TW) ? (w + 1) : (TW - 1);
            const int i0 = hu * TW + w, i1 = hd * TW + w, i2 = h * TW + wl, i3 = h * TW + wr;
            const float rx = s_cur[base_c + hw] - 0.25f * (s_cur[base_c + i0] + s_cur[base_c + i1] + s_cur[base_c + i2] + s_cur[base_c + i3]);
            const float ry = s_cur[base_c + HW_PAD + hw] - 0.25f * (s_cur[base_c + HW_PAD + i0] + s_cur[base_c + HW_PAD + i1] + s_cur[base_c + HW_PAD + i2] + s_cur[base_c + HW_PAD + i3]);
            const float rz = s_cur[base_c + 2 * HW_PAD + hw] - 0.25f * (s_cur[base_c + 2 * HW_PAD + i0] + s_cur[base_c + 2 * HW_PAD + i1] + s_cur[base_c + 2 * HW_PAD + i2] + s_cur[base_c + 2 * HW_PAD + i3]);
            local_sq = fmaf(rx, rx, fmaf(ry, ry, fmaf(rz, rz, local_sq)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sq += __shfl_xor_sync(0xffffffff, local_sq, off);
        if (lane == 0) s_red[warp] = local_sq;

        if (use_mf) {
            for (int d = warp; d < D; d += 6) {
                const int d_base = d * HW_PAD;
                float acc = 0.0f;
                for (int hw = lane; hw < HW; hw += 32) acc += s_cur[d_base + hw];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
                if (lane == 0) s_mean[d] = acc * inv_hw;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5];
            s_gwk_b = 1.0f + wk_kappa * (tot * inv_chw);
        }

        const int dil = (use_dilated && (k & 1)) ? 2 : 1;
        for (int i = tid; i < D * HW; i += 192) {
            const int d = i / HW;
            const int hw = i - d * HW;
            const int h = hw / TW;
            const int w = hw - h * TW;
            const int d_base = d * HW_PAD;
            const int w_base = d * 9;
            float acc = 0.0f;
            #pragma unroll
            for (int kh = 0; kh < 3; ++kh) {
                const int ih = h + (kh - 1) * dil;
                if (ih >= 0 && ih < TH) {
                    const int row_base = d_base + ih * TW;
                    #pragma unroll
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = w + (kw - 1) * dil;
                        if (iw >= 0 && iw < TW) {
                            acc = fmaf(s_wdw[w_base + kh * 3 + kw], s_cur[row_base + iw], acc);
                        }
                    }
                }
            }
            s_exd[d_base + hw] = acc;
        }
        __syncthreads();

        const float g_wk = s_gwk_b;
        float local_tens = 0.0f;
        for (int idx = tid; idx < CHW; idx += 192) {
            const int c = idx / HW;
            const int hw = idx - c * HW;
            const int lo = c * 3 * HW_PAD + hw;
            const int o = c * 3;
            const float3 s0 = make_float3(s_cur[lo], s_cur[lo + HW_PAD], s_cur[lo + 2 * HW_PAD]);
            const float3 v0 = make_float3(s_v[lo], s_v[lo + HW_PAD], s_v[lo + 2 * HW_PAD]);

            float ex0 = 0.0f, ex1 = 0.0f, ex2 = 0.0f;
            const float* wp0 = &s_wpw[(o + 0) * D];
            const float* wp1 = &s_wpw[(o + 1) * D];
            const float* wp2 = &s_wpw[(o + 2) * D];
            #pragma unroll
            for (int di = 0; di < D; ++di) {
                const float xv = s_exd[di * HW_PAD + hw];
                ex0 = fmaf(wp0[di], xv, ex0);
                ex1 = fmaf(wp1[di], xv, ex1);
                ex2 = fmaf(wp2[di], xv, ex2);
            }
            float3 he_eff = make_float3(s_he[lo], s_he[lo + HW_PAD], s_he[lo + 2 * HW_PAD]);
            if (use_mf) {
                he_eff = make_float3(
                    fmaf(s_wg[o], s_mean[o], he_eff.x),
                    fmaf(s_wg[o + 1], s_mean[o + 1], he_eff.y),
                    fmaf(s_wg[o + 2], s_mean[o + 2], he_eff.z)
                );
            }
            const float3 h_raw = make_float3(
                he_eff.x + s_bi[o] + s_an[o] * s0.x + g_wk * ex0,
                he_eff.y + s_bi[o + 1] + s_an[o + 1] * s0.y + g_wk * ex1,
                he_eff.z + s_bi[o + 2] + s_an[o + 2] * s0.z + g_wk * ex2
            );
            const float h_sq = dot3(h_raw, h_raw);
            const float3 h_eff = scale3(rsqrtf(h_sq + 1.0f), h_raw);

            const float3 v1 = add3(proj_tan_fwd(s0, v0), scale3(c_b, cross3(s0, h_eff)));
            const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
            const float3 v1_t = par_trans_fwd(s_mid, v1);
            const float theta = c_o * dot3(s_mid, h_eff);
            float st, ct;
            __sincosf(theta, &st, &ct);
            const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
            const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
            const float3 v2_t = par_trans_fwd(s1, v2);
            const float3 vf = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

            s_nxt[lo] = s1.x;
            s_nxt[lo + HW_PAD] = s1.y;
            s_nxt[lo + 2 * HW_PAD] = s1.z;
            s_v[lo] = vf.x;
            s_v[lo + HW_PAD] = vf.y;
            s_v[lo + 2 * HW_PAD] = vf.z;
            if (k == k_ticks - 1) local_tens += sqrtf(fmaxf(h_sq, 1e-12f));
        }
        if (k == k_ticks - 1) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) local_tens += __shfl_xor_sync(0xffffffff, local_tens, off);
            if (lane == 0) s_red[warp] = local_tens;
        }
        __syncthreads();
        for (int i = tid; i < D_PAD; i += 192) s_cur[i] = s_nxt[i];
        if (k == k_ticks - 1 && tid == 0) {
            s_tens_out = (s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5]) * inv_chw;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(192)
void s2_cortex_infer_mega_kernel(
    const float* __restrict__ eye_l,          // (B, 24, 24, 3)
    const float* __restrict__ eye_r,          // (B, 24, 24, 3)
    // Weights (all FP32, ~22.6 KiB total -> L1/RO resident!)
    const float* __restrict__ p0_w, const float* __restrict__ p0_b,
    const float* __restrict__ s0_dw, const float* __restrict__ s0_pw,
    const float* __restrict__ s0_an, const float* __restrict__ s0_bi, const float* __restrict__ s0_wg,
    const float* __restrict__ p1_w, const float* __restrict__ p1_b,
    const float* __restrict__ s1_dw, const float* __restrict__ s1_pw,
    const float* __restrict__ s1_an, const float* __restrict__ s1_bi, const float* __restrict__ s1_wg,
    const float* __restrict__ p2_dw, const float* __restrict__ p2_pw, const float* __restrict__ p2_b,
    const float* __restrict__ s2_dw, const float* __restrict__ s2_pw,
    const float* __restrict__ s2_an, const float* __restrict__ s2_bi, const float* __restrict__ s2_wg,
    const float* __restrict__ ro_w, const float* __restrict__ ro_b,         // (8, 45), (8,)
    const float* __restrict__ dc_w, const float* __restrict__ dc_b,         // (45,), (1,)
    const float* __restrict__ dl_w, const float* __restrict__ dl_b,         // (45,), (1,)
    const float* __restrict__ sl_w, const float* __restrict__ sl_b,         // (45,), (1,)
    const float* __restrict__ loc_w, const float* __restrict__ loc_b,       // (8, 15), (8,)
    // Outputs
    float* __restrict__ logits_out,           // (B, 8)
    float* __restrict__ bearing_out,          // (B, 8, 2)
    float* __restrict__ door_color_out,       // (B,)
    float* __restrict__ door_locked_out,      // (B,)
    float* __restrict__ switch_locked_out,    // (B,)
    float* __restrict__ disp_out,             // (B,)
    float* __restrict__ glial_ps_out,         // (B,)
    float* __restrict__ wk_edef_out,          // (B,)
    int k_ticks, float dt, float mu, float damp, float wk_kappa,
    int use_dilated, int use_mf
) {
    // 12 * 145 = 1740 floats per Stage-0 buffer (total SMEM ~43.7 KiB < 48 KiB)
    __shared__ float s0_l[12 * 145];
    __shared__ float s0_r[12 * 145];
    __shared__ float s_he[12 * 145];
    __shared__ float s_v[12 * 145];
    __shared__ float s_exd[12 * 145];
    __shared__ float s_nxt[12 * 145];
    __shared__ float s_wdw[15 * 9];
    __shared__ float s_wpw[15 * 15];
    __shared__ float s_an[15];
    __shared__ float s_bi[15];
    __shared__ float s_wg[15];
    __shared__ float s_mean[15];
    __shared__ float s_feat[45];
    __shared__ float s_red[6];
    __shared__ float s_gwk_b;
    __shared__ float s_tl0;
    __shared__ float s_tr0;
    __shared__ float s_t1;
    __shared__ float s_t2;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.5f * dt;
    const float c_o = 0.25f * dt;
    // 1. Stage 0 for Left & Right eyes (proj0 3x3 s=2 p=1 + norm_s2 + K ticks)
    for (int side = 0; side < 2; ++side) {
        const float* img = (side == 0) ? (eye_l + b * 24 * 24 * 3) : (eye_r + b * 24 * 24 * 3);
        float* s0_out_ptr = (side == 0) ? s0_l : s0_r;
        for (int idx = tid; idx < 4 * 144; idx += 192) {
            const int c = idx / 144;
            const int hw = idx - c * 144;
            const int oh = hw / 12;
            const int ow = hw - oh * 12;
            const int o = c * 3;
            float z0 = p0_b[o], z1 = p0_b[o + 1], z2 = p0_b[o + 2];
            #pragma unroll
            for (int ic = 0; ic < 3; ++ic) {
                #pragma unroll
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = oh * 2 + kh - 1;
                    if (ih >= 0 && ih < 24) {
                        #pragma unroll
                        for (int kw = 0; kw < 3; ++kw) {
                            const int iw = ow * 2 + kw - 1;
                            if (iw >= 0 && iw < 24) {
                                const float px = img[(ih * 24 + iw) * 3 + ic];
                                const int woff = (ic * 9 + kh * 3 + kw);
                                z0 = fmaf(p0_w[(o + 0) * 27 + woff], px, z0);
                                z1 = fmaf(p0_w[(o + 1) * 27 + woff], px, z1);
                                z2 = fmaf(p0_w[(o + 2) * 27 + woff], px, z2);
                            }
                        }
                    }
                }
            }
            const float inv_n = rsqrtf(z0 * z0 + z1 * z1 + z2 * z2 + 1e-8f);
            const int lo = c * 3 * 145 + hw;
            s_he[lo] = z0 * inv_n;
            s_he[lo + 145] = z1 * inv_n;
            s_he[lo + 290] = z2 * inv_n;
        }
        __syncthreads();
        float& t_ref = (side == 0) ? s_tl0 : s_tr0;
        mega_run_stage<4, 12, 12>(
            s0_out_ptr, s_nxt, s_he, s_v, s_exd, s_wdw, s_wpw, s_an, s_bi, s_wg, s_mean, s_red,
            s_gwk_b, t_ref, s0_dw, s0_pw, s0_an, s0_bi, s0_wg,
            k_ticks, c_b, c_a, c_o, damp, wk_kappa, use_dilated, use_mf, tid, warp, lane
        );
    }

    // 2. Stereo disparity & Stage-0 replicate-up WK frustration OOD metric
    float local_disp = 0.0f;
    float local_wk = 0.0f;
    for (int idx = tid; idx < 4 * 144; idx += 192) {
        const int c = idx / 144;
        const int hw = idx - c * 144;
        const int h = hw / 12;
        const int w = hw - h * 12;
        const int lo = c * 3 * 145 + hw;
        const float3 sl = make_float3(s0_l[lo], s0_l[lo + 145], s0_l[lo + 290]);
        const float3 sr = make_float3(s0_r[lo], s0_r[lo + 145], s0_r[lo + 290]);
        const float3 cr = cross3(sl, sr);
        local_disp += sqrtf(dot3(cr, cr));
        const int hu = (h > 0) ? (h - 1) : 0;
        const int lo_u = c * 3 * 145 + hu * 12 + w;
        const float3 dl_v = make_float3(sl.x - s0_l[lo_u], sl.y - s0_l[lo_u + 145], sl.z - s0_l[lo_u + 290]);
        const float3 dr_v = make_float3(sr.x - s0_r[lo_u], sr.y - s0_r[lo_u + 145], sr.z - s0_r[lo_u + 290]);
        local_wk += 0.5f * (dot3(dl_v, dl_v) + dot3(dr_v, dr_v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_disp += __shfl_xor_sync(0xffffffff, local_disp, off);
        local_wk += __shfl_xor_sync(0xffffffff, local_wk, off);
    }
    if (lane == 0) {
        s_red[warp] = local_disp;
        s_an[warp] = local_wk;  // reuse idle s_an temporarily
    }
    __syncthreads();
    if (tid == 0) {
        const float inv_576 = 1.0f / 576.0f;
        disp_out[b] = (s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5]) * inv_576;
        wk_edef_out[b] = (s_an[0] + s_an[1] + s_an[2] + s_an[3] + s_an[4] + s_an[5]) * inv_576;
    }

    // 3. proj1 (24 -> 15, 3x3 s=2 p=1) fused directly with m0 = 0.5*(s0_l+s0_r) & stereo = s0_l x s0_r
    for (int idx = tid; idx < 5 * 36; idx += 192) {
        const int c = idx / 36;
        const int hw = idx - c * 36;
        const int oh = hw / 6;
        const int ow = hw - oh * 6;
        const int o = c * 3;
        float z0 = p1_b[o], z1 = p1_b[o + 1], z2 = p1_b[o + 2];
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = oh * 2 + kh - 1;
            if (ih >= 0 && ih < 12) {
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = ow * 2 + kw - 1;
                    if (iw >= 0 && iw < 12) {
                        const int ihw = ih * 12 + iw;
                        #pragma unroll
                        for (int ci = 0; ci < 4; ++ci) {
                            const int lo_i = ci * 3 * 145 + ihw;
                            const float3 sl = make_float3(s0_l[lo_i], s0_l[lo_i + 145], s0_l[lo_i + 290]);
                            const float3 sr = make_float3(s0_r[lo_i], s0_r[lo_i + 145], s0_r[lo_i + 290]);
                            const float3 cr = cross3(sl, sr);
                            const float m0 = 0.5f * (sl.x + sr.x), m1 = 0.5f * (sl.y + sr.y), m2 = 0.5f * (sl.z + sr.z);
                            const int w_base_m = (ci * 3) * 9 + kh * 3 + kw;
                            const int w_base_s = (12 + ci * 3) * 9 + kh * 3 + kw;
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_m], m0, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_m], m0, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_m], m0, z2);
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_m + 9], m1, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_m + 9], m1, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_m + 9], m1, z2);
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_m + 18], m2, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_m + 18], m2, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_m + 18], m2, z2);
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_s], cr.x, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_s], cr.x, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_s], cr.x, z2);
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_s + 9], cr.y, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_s + 9], cr.y, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_s + 9], cr.y, z2);
                            z0 = fmaf(p1_w[(o + 0) * 216 + w_base_s + 18], cr.z, z0);
                            z1 = fmaf(p1_w[(o + 1) * 216 + w_base_s + 18], cr.z, z1);
                            z2 = fmaf(p1_w[(o + 2) * 216 + w_base_s + 18], cr.z, z2);
                        }
                    }
                }
            }
        }
        const float inv_n = rsqrtf(z0 * z0 + z1 * z1 + z2 * z2 + 1e-8f);
        const int lo_out = c * 3 * 37 + hw;
        s_he[lo_out] = z0 * inv_n;
        s_he[lo_out + 37] = z1 * inv_n;
        s_he[lo_out + 74] = z2 * inv_n;
    }
    __syncthreads();

    // 4. Stage 1 (C=5, 6x6) -> writes s1 into s0_l
    mega_run_stage<5, 6, 6>(
        s0_l, s_nxt, s_he, s_v, s_exd, s_wdw, s_wpw, s_an, s_bi, s_wg, s_mean, s_red,
        s_gwk_b, s_t1, s1_dw, s1_pw, s1_an, s1_bi, s1_wg,
        k_ticks, c_b, c_a, c_o, damp, wk_kappa, use_dilated, use_mf, tid, warp, lane
    );

    // 5. proj2_dw (3x3 DW, d1=15) -> s_exd, then proj2_pw (1x1 + bias) -> norm_s2 -> s_he
    for (int i = tid; i < 15 * 36; i += 192) {
        const int d = i / 36;
        const int hw = i - d * 36;
        const int h = hw / 6;
        const int w = hw - h * 6;
        const int d_base = d * 37;
        float acc = 0.0f;
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = h + kh - 1;
            if (ih >= 0 && ih < 6) {
                #pragma unroll
                for (int kw = 0; kw < 3; ++kw) {
                    const int iw = w + kw - 1;
                    if (iw >= 0 && iw < 6) {
                        acc = fmaf(p2_dw[d * 9 + kh * 3 + kw], s0_l[d_base + ih * 6 + iw], acc);
                    }
                }
            }
        }
        s_exd[d_base + hw] = acc;
    }
    __syncthreads();
    for (int idx = tid; idx < 5 * 36; idx += 192) {
        const int c = idx / 36;
        const int hw = idx - c * 36;
        const int o = c * 3;
        float z0 = p2_b[o], z1 = p2_b[o + 1], z2 = p2_b[o + 2];
        #pragma unroll
        for (int di = 0; di < 15; ++di) {
            const float xv = s_exd[di * 37 + hw];
            z0 = fmaf(p2_pw[(o + 0) * 15 + di], xv, z0);
            z1 = fmaf(p2_pw[(o + 1) * 15 + di], xv, z1);
            z2 = fmaf(p2_pw[(o + 2) * 15 + di], xv, z2);
        }
        const float inv_n = rsqrtf(z0 * z0 + z1 * z1 + z2 * z2 + 1e-8f);
        const int lo_out = c * 3 * 37 + hw;
        s_he[lo_out] = z0 * inv_n;
        s_he[lo_out + 37] = z1 * inv_n;
        s_he[lo_out + 74] = z2 * inv_n;
    }
    __syncthreads();

    // 6. Stage 2 (C=5, 6x6) -> writes s2 into s0_l
    mega_run_stage<5, 6, 6>(
        s0_l, s_nxt, s_he, s_v, s_exd, s_wdw, s_wpw, s_an, s_bi, s_wg, s_mean, s_red,
        s_gwk_b, s_t2, s2_dw, s2_pw, s2_an, s2_bi, s2_wg,
        k_ticks, c_b, c_a, c_o, damp, wk_kappa, use_dilated, use_mf, tid, warp, lane
    );

    // 7. Antipodal S^2 readout [mean, amax, -amin] -> s_feat[45]
    if (tid < 15) {
        const int d_base = tid * 37;
        float sum = 0.0f;
        float mx = -1e30f;
        float mn = 1e30f;
        #pragma unroll
        for (int hw = 0; hw < 36; ++hw) {
            const float val = s0_l[d_base + hw];
            sum += val;
            if (val > mx) mx = val;
            if (val < mn) mn = val;
        }
        s_feat[tid] = sum * (1.0f / 36.0f);
        s_feat[15 + tid] = mx;
        s_feat[30 + tid] = -mn;
    }
    __syncthreads();

    // 8. Linear readout heads (logits[8], door_color, door_locked, switch_locked)
    if (tid < 11) {
        const float* w_ptr = (tid < 8) ? (ro_w + tid * 45) : (tid == 8 ? dc_w : (tid == 9 ? dl_w : sl_w));
        float acc = (tid < 8) ? ro_b[tid] : (tid == 8 ? dc_b[0] : (tid == 9 ? dl_b[0] : sl_b[0]));
        #pragma unroll
        for (int j = 0; j < 45; ++j) acc = fmaf(w_ptr[j], s_feat[j], acc);
        if (tid < 8) logits_out[b * 8 + tid] = acc;
        else if (tid == 8) door_color_out[b] = acc;
        else if (tid == 9) door_locked_out[b] = acc;
        else switch_locked_out[b] = acc;
    }

    // 9. Unburied 1x1 vMF spatial softmax bearing readout (2-pass online, 0 B stack!)
    if (tid < 8) {
        const float* lw = loc_w + tid * 15;
        const float lb = loc_b[tid];
        float mx = -1e30f;
        for (int hw = 0; hw < 36; ++hw) {
            float acc = lb;
            #pragma unroll
            for (int d = 0; d < 15; ++d) acc = fmaf(lw[d], s0_l[d * 37 + hw], acc);
            if (acc > mx) mx = acc;
        }
        float z_sum = 0.0f, bx = 0.0f, by = 0.0f;
        for (int hw = 0; hw < 36; ++hw) {
            float acc = lb;
            #pragma unroll
            for (int d = 0; d < 15; ++d) acc = fmaf(lw[d], s0_l[d * 37 + hw], acc);
            const float e = __expf(acc - mx);
            const int r = hw / 6;
            const int c = hw - r * 6;
            z_sum += e;
            bx = fmaf(e, -1.0f + 0.4f * static_cast<float>(c), bx);
            by = fmaf(e, -1.0f + 0.4f * static_cast<float>(r), by);
        }
        const float inv_z = 1.0f / z_sum;
        bearing_out[(b * 8 + tid) * 2 + 0] = bx * inv_z;
        bearing_out[(b * 8 + tid) * 2 + 1] = by * inv_z;
    }
    if (tid == 0) {
        glial_ps_out[b] = (0.5f * (s_tl0 + s_tr0) + s_t1 + s_t2) * (1.0f / 3.0f);
    }
}

extern "C" int launch_s2_cortex_infer_mega(
    const float* eye_l, const float* eye_r,
    const float* p0_w, const float* p0_b,
    const float* s0_dw, const float* s0_pw, const float* s0_an, const float* s0_bi, const float* s0_wg,
    const float* p1_w, const float* p1_b,
    const float* s1_dw, const float* s1_pw, const float* s1_an, const float* s1_bi, const float* s1_wg,
    const float* p2_dw, const float* p2_pw, const float* p2_b,
    const float* s2_dw, const float* s2_pw, const float* s2_an, const float* s2_bi, const float* s2_wg,
    const float* ro_w, const float* ro_b,
    const float* dc_w, const float* dc_b,
    const float* dl_w, const float* dl_b,
    const float* sl_w, const float* sl_b,
    const float* loc_w, const float* loc_b,
    float* logits_out, float* bearing_out,
    float* door_color_out, float* door_locked_out, float* switch_locked_out,
    float* disp_out, float* glial_ps_out, float* wk_edef_out,
    int B, int k_ticks, float dt, float mu, float damp, float wk_kappa,
    int use_dilated, int use_mf, cudaStream_t stream
) {
    s2_cortex_infer_mega_kernel<<<B, 192, 0, stream>>>(
        eye_l, eye_r,
        p0_w, p0_b, s0_dw, s0_pw, s0_an, s0_bi, s0_wg,
        p1_w, p1_b, s1_dw, s1_pw, s1_an, s1_bi, s1_wg,
        p2_dw, p2_pw, p2_b, s2_dw, s2_pw, s2_an, s2_bi, s2_wg,
        ro_w, ro_b, dc_w, dc_b, dl_w, dl_b, sl_w, sl_b, loc_w, loc_b,
        logits_out, bearing_out, door_color_out, door_locked_out, switch_locked_out,
        disp_out, glial_ps_out, wk_edef_out,
        k_ticks, dt, mu, damp, wk_kappa, use_dilated, use_mf
    );
    return static_cast<int>(cudaGetLastError());
}
