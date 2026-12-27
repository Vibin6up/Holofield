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
// Clean-room SM_86 float4 zero-SFU SU(2) Cayley-Kuramoto-Lohe & GHRR kernels.
// Zero transcendental / SFU calls (no sin, cos, sqrt, rsqrt, exp) inside loops.

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef HOLOFIELD_STANDALONE_CUBIN
#include <torch/extension.h>
#endif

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
// Grid: (batch_size,), Block: (n_max,) where n_max <= 64.
extern "C" __global__ __launch_bounds__(64)
void su2_cayley_holosphere_fused_kernel(
    const float4* __restrict__ state_in,
    const float4* __restrict__ anchor_in,
    const int64_t* __restrict__ src_idx,
    const float* __restrict__ j_sparse,
    const float* __restrict__ active_mask,
    const float* __restrict__ omega_z,
    float4* __restrict__ state_out,
    int n_max,
    int fan_in,
    int steps,
    float dt,
    float gamma,
    float lambda_anc,
    float j_scale,
    int include_fiber
) {
    __shared__ float4 s_q[64];
    __shared__ float s_act[64];

    const int b = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= n_max) return;

    const int offset = b * n_max + i;
    float4 q = state_in[offset];
    const float4 anc = anchor_in[offset];
    s_q[i] = q;
    s_act[i] = active_mask[i];
    __syncthreads();

    const float half_dt_gamma = 0.5f * dt * gamma;
    const float fib_t = 0.5f * dt * omega_z[i];
    const float fib_t2 = fib_t * fib_t;
    const float fib_inv = 1.0f / (1.0f + fib_t2);
    const float rf_w = (1.0f - fib_t2) * fib_inv;
    const float rf_z = (2.0f * fib_t) * fib_inv;
    const int row_base = i * fan_in;

    for (int step = 0; step < steps; ++step) {
        float hx = lambda_anc * anc.x;
        float hy = lambda_anc * anc.y;
        float hz = lambda_anc * anc.z;
        float hw = lambda_anc * anc.w;

        for (int k = 0; k < fan_in; ++k) {
            const int j = static_cast<int>(src_idx[row_base + k]);
            const float coeff = (j_sparse[row_base + k] * j_scale) * s_act[j];
            const float4 qj = s_q[j];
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

        s_q[i] = q;
        __syncthreads();
    }

    state_out[offset] = q;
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
    dim3 grid(B);
    dim3 block(n_max);
    su2_cayley_holosphere_fused_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const float4*>(state_in),
        reinterpret_cast<const float4*>(anchor_in),
        src_idx,
        j_sparse,
        active_mask,
        omega_z,
        reinterpret_cast<float4*>(state_out),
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

    dim3 grid(B);
    dim3 block(N_max);
    su2_cayley_holosphere_fused_kernel<<<grid, block>>>(
        reinterpret_cast<const float4*>(s_c.data_ptr<float>()),
        reinterpret_cast<const float4*>(a_c.data_ptr<float>()),
        src_c.data_ptr<int64_t>(),
        j_c.data_ptr<float>(),
        act_c.data_ptr<float>(),
        om_c.data_ptr<float>(),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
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
}

#endif
