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
// Clean-room SM_86 fused S^2 Woinowsky-Krieger + Glial + critically damped BAOAB
// kernels (forward + exact analytical reverse-mode AD, zero extra activation buffers).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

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

__device__ __forceinline__ float3 load3(const float* __restrict__ ptr, int idx) {
    const int o = idx * 3;
    return make_float3(ptr[o], ptr[o + 1], ptr[o + 2]);
}

__device__ __forceinline__ void store3(float* __restrict__ ptr, int idx, float3 v) {
    const int o = idx * 3;
    ptr[o] = v.x;
    ptr[o + 1] = v.y;
    ptr[o + 2] = v.z;
}

__device__ __forceinline__ void atomic_add3(float* ptr, int idx, float3 v) {
    const int o = idx * 3;
    atomicAdd(&ptr[o], v.x);
    atomicAdd(&ptr[o + 1], v.y);
    atomicAdd(&ptr[o + 2], v.z);
}

__device__ __forceinline__ float3 proj_tan_fwd(float3 s, float3 v) {
    const float d = dot3(s, v);
    return sub3(v, scale3(d, s));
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
        const float sc = sqrtf(vn2) * rsqrtf(vtn2);
        return scale3(sc, vt);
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
    float3 s,
    float3 w,
    float3 d_u,
    float3& d_s,
    float3& d_w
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

__device__ __forceinline__ float3 s_at(const float* __restrict__ s, int b, int h, int w, int c, int H, int W, int C) {
    const int idx = (((b * H + h) * W + w) * C) + c;
    return load3(s, idx);
}

__device__ __forceinline__ float3 residual_at(
    const float* __restrict__ s,
    int b, int h, int w, int c,
    int H, int W, int C
) {
    const int h_up = (h > 0) ? (h - 1) : 0;
    const int h_dn = (h + 1 < H) ? (h + 1) : (H - 1);
    const int w_lt = (w > 0) ? (w - 1) : 0;
    const int w_rt = (w + 1 < W) ? (w + 1) : (W - 1);
    const float3 sc = s_at(s, b, h, w, c, H, W, C);
    const float3 n_sum = add3(
        add3(s_at(s, b, h_up, w, c, H, W, C), s_at(s, b, h_dn, w, c, H, W, C)),
        add3(s_at(s, b, h, w_lt, c, H, W, C), s_at(s, b, h, w_rt, c, H, W, C))
    );
    return sub3(sc, scale3(0.25f, n_sum));
}

// Kernel 1: Fused 2D WK deformation factor g_wk = 1 + kappa * mean(||s - 0.25*n_sum||^2)
extern "C" __global__ __launch_bounds__(256)
void s2_wk_edef_fwd_kernel(
    const float* __restrict__ s,
    float* __restrict__ out_gwk,
    int B, int H, int W, int C,
    float wk_kappa
) {
    __shared__ float s_sum[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    const int total = B * H * W * C;
    float local_sq = 0.0f;
    if (idx < total) {
        const int c = idx % C;
        int t = idx / C;
        const int w = t % W;
        t /= W;
        const int h = t % H;
        const int b = t / H;
        const float3 r = residual_at(s, b, h, w, c, H, W, C);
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

// Kernel 2: Exact replicate-padded adjoint of s2_wk_edef_fwd_kernel
extern "C" __global__ __launch_bounds__(256)
void s2_wk_edef_bwd_kernel(
    const float* __restrict__ s,
    const float* __restrict__ d_gwk,
    float* __restrict__ d_s,
    int B, int H, int W, int C,
    float wk_kappa
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * H * W * C;
    if (idx >= total) return;
    const int c = idx % C;
    int t = idx / C;
    const int w = t % W;
    t /= W;
    const int h = t % H;
    const int b = t / H;

    const float scale = (*d_gwk) * (2.0f * wk_kappa / static_cast<float>(total));
    float w_self = 1.0f;
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    if (h == 0) w_self -= 0.25f;
    if (h + 1 < H) acc = add3(acc, scale3(-0.25f, residual_at(s, b, h + 1, w, c, H, W, C)));
    if (h == H - 1) w_self -= 0.25f;
    if (h > 0) acc = add3(acc, scale3(-0.25f, residual_at(s, b, h - 1, w, c, H, W, C)));
    if (w == 0) w_self -= 0.25f;
    if (w + 1 < W) acc = add3(acc, scale3(-0.25f, residual_at(s, b, h, w + 1, c, H, W, C)));
    if (w == W - 1) w_self -= 0.25f;
    if (w > 0) acc = add3(acc, scale3(-0.25f, residual_at(s, b, h, w - 1, c, H, W, C)));
    acc = add3(acc, scale3(w_self, residual_at(s, b, h, w, c, H, W, C)));
    store3(d_s, idx, scale3(scale, acc));
}

// Kernel 3: Fused Glial + critically damped BAOAB tick forward (1 thread per spin)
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
    int N, int C,
    float dt, float mu, float damp
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const int c = idx % C;
    const float g_wk = *g_wk_ptr;
    const float3 s0 = load3(s_in, idx);
    const float3 v0 = load3(v_in, idx);
    const float3 he = load3(h_ext, idx);
    const float3 exv = load3(ex, idx);
    const float3 an = load3(aniso, c);
    const float3 bi = load3(bias, c);

    const float3 h_raw = add3(add3(he, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
    const float h_sq = dot3(h_raw, h_raw);
    const float inv_r = rsqrtf(h_sq + 1.0f);
    const float3 h_eff = scale3(inv_r, h_raw);
    const float tens = sqrtf(fmaxf(h_sq, 1e-12f));

    const float c_b = 0.5f * dt * mu;
    const float c_a = 0.25f * dt;

    // B1 -> A1 -> O -> A2 -> B2
    const float3 vt0 = proj_tan_fwd(s0, v0);
    const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
    const float3 s_mid = rodrigues_norm_fwd(s0, scale3(c_a, v1));
    const float3 v1_t = par_trans_fwd(s_mid, v1);
    const float theta = c_a * dot3(s_mid, h_eff);
    const float ct = cosf(theta);
    const float st = sinf(theta);
    const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cross3(s_mid, v1_t))));
    const float3 s1 = rodrigues_norm_fwd(s_mid, scale3(c_a, v2));
    const float3 v2_t = par_trans_fwd(s1, v2);
    const float3 v_final = proj_tan_fwd(s1, add3(v2_t, scale3(c_b, cross3(s1, h_eff))));

    store3(s_out, idx, s1);
    store3(v_out, idx, v_final);
    store3(h_eff_out, idx, h_eff);
    tens_out[idx] = tens;
}

// Kernel 4: Exact analytical backward pass (recomputes forward states in registers)
extern "C" __global__ __launch_bounds__(256)
void s2_baoab_tick_bwd_kernel(
    const float* __restrict__ s_in,
    const float* __restrict__ v_in,
    const float* __restrict__ h_ext,
    const float* __restrict__ ex,
    const float* __restrict__ aniso,
    const float* __restrict__ bias,
    const float* __restrict__ g_wk_ptr,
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
    int N, int C,
    float dt, float mu, float damp
) {
    __shared__ float s_dgwk[256];
    const int tid = threadIdx.x;
    const int idx = blockIdx.x * blockDim.x + tid;
    float local_dgwk = 0.0f;

    if (idx < N) {
        const int c = idx % C;
        const float g_wk = *g_wk_ptr;
        const float3 s0 = load3(s_in, idx);
        const float3 v0 = load3(v_in, idx);
        const float3 he = load3(h_ext, idx);
        const float3 exv = load3(ex, idx);
        const float3 an = load3(aniso, c);
        const float3 bi = load3(bias, c);

        // Recompute forward states in registers (zero activation VRAM checkpointing)
        const float3 h_raw = add3(add3(he, bi), add3(mul3(an, s0), scale3(g_wk, exv)));
        const float h_sq = dot3(h_raw, h_raw);
        const float inv_r = rsqrtf(h_sq + 1.0f);
        const float3 h_eff = scale3(inv_r, h_raw);
        const float tens = sqrtf(fmaxf(h_sq, 1e-12f));

        const float c_b = 0.5f * dt * mu;
        const float c_a = 0.25f * dt;

        const float3 vt0 = proj_tan_fwd(s0, v0);
        const float3 v1 = add3(vt0, scale3(c_b, cross3(s0, h_eff)));
        const float3 w1 = scale3(c_a, v1);
        const float3 s_mid = rodrigues_norm_fwd(s0, w1);
        const float3 v1_t = par_trans_fwd(s_mid, v1);
        const float theta = c_a * dot3(s_mid, h_eff);
        const float ct = cosf(theta);
        const float st = sinf(theta);
        const float3 cr = cross3(s_mid, v1_t);
        const float3 v2 = scale3(damp, add3(scale3(ct, v1_t), scale3(st, cr)));
        const float3 w2 = scale3(c_a, v2);
        const float3 s1 = rodrigues_norm_fwd(s_mid, w2);
        const float3 v2_t = par_trans_fwd(s1, v2);
        const float3 v_pre = add3(v2_t, scale3(c_b, cross3(s1, h_eff)));

        // Load output adjoints
        float3 d_s1 = load3(d_s_out, idx);
        const float3 d_vf = load3(d_v_out, idx);
        float3 d_heff = load3(d_h_eff_out, idx);
        const float d_tens = d_tens_out[idx];

        // B2 backward: v_final = proj_tan(s1, v_pre)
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
        d_smid = add3(d_smid, add3(cross3(v1_t, d_cr), scale3(c_a * d_theta, h_eff)));
        d_heff = add3(d_heff, scale3(c_a * d_theta, s_mid));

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

        // Glial projection backward
        float3 d_hraw = scale3(inv_r, sub3(d_heff, scale3(dot3(d_heff, h_raw) * inv_r * inv_r, h_raw)));
        if (h_sq > 1e-12f) {
            d_hraw = add3(d_hraw, scale3(d_tens / tens, h_raw));
        }

        // h_raw backward
        d_s0 = add3(d_s0, mul3(an, d_hraw));
        store3(d_s_in, idx, d_s0);
        store3(d_v_in, idx, d_v0);
        store3(d_h_ext, idx, d_hraw);
        store3(d_ex, idx, scale3(g_wk, d_hraw));
        atomic_add3(d_aniso, c, mul3(d_hraw, s0));
        atomic_add3(d_bias, c, d_hraw);
        local_dgwk = dot3(d_hraw, exv);
    }

    s_dgwk[tid] = local_dgwk;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) s_dgwk[tid] += s_dgwk[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(d_g_wk, s_dgwk[0]);
    }
}

extern "C" int launch_s2_wk_edef_fwd(
    const float* s, float* out_gwk, int B, int H, int W, int C, float wk_kappa, cudaStream_t stream
) {
    const int total = B * H * W * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_wk_edef_fwd_kernel<<<blocks, threads, 0, stream>>>(s, out_gwk, B, H, W, C, wk_kappa);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_wk_edef_bwd(
    const float* s, const float* d_gwk, float* d_s, int B, int H, int W, int C, float wk_kappa, cudaStream_t stream
) {
    const int total = B * H * W * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    s2_wk_edef_bwd_kernel<<<blocks, threads, 0, stream>>>(s, d_gwk, d_s, B, H, W, C, wk_kappa);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_baoab_tick_fwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* aniso, const float* bias, const float* g_wk_ptr,
    float* s_out, float* v_out, float* h_eff_out, float* tens_out,
    int N, int C, float dt, float mu, float damp, cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    s2_baoab_tick_fwd_kernel<<<blocks, threads, 0, stream>>>(
        s_in, v_in, h_ext, ex, aniso, bias, g_wk_ptr,
        s_out, v_out, h_eff_out, tens_out, N, C, dt, mu, damp
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_s2_baoab_tick_bwd(
    const float* s_in, const float* v_in, const float* h_ext, const float* ex,
    const float* aniso, const float* bias, const float* g_wk_ptr,
    const float* d_s_out, const float* d_v_out, const float* d_h_eff_out, const float* d_tens_out,
    float* d_s_in, float* d_v_in, float* d_h_ext, float* d_ex,
    float* d_aniso, float* d_bias, float* d_g_wk,
    int N, int C, float dt, float mu, float damp, cudaStream_t stream
) {
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    s2_baoab_tick_bwd_kernel<<<blocks, threads, 0, stream>>>(
        s_in, v_in, h_ext, ex, aniso, bias, g_wk_ptr,
        d_s_out, d_v_out, d_h_eff_out, d_tens_out,
        d_s_in, d_v_in, d_h_ext, d_ex, d_aniso, d_bias, d_g_wk,
        N, C, dt, mu, damp
    );
    return static_cast<int>(cudaGetLastError());
}
