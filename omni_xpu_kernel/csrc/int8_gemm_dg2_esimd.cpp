// ============================================================================
// DG2/A770 ESIMD GRF=256 INT8 Scaled GEMM (A[M, K] x W[N, K]^T -> bf16/f16/f32)
// ============================================================================
// Targets the DG2 L3/DRAM bank-conflict cliff on large K multiples of 2048
// (K in {8192, 10240, 12288, 16384}: zimage/qwen21/krea2 ffn_down).
// Geometry: BM=256, BN=128, BK=64, WG=32 (8x4), TM=32, TN=32, SLM=48 KB
// (2 WGs/Xe-core = 64/64 HW threads), 0-Dummy 2x8 dpasw<8,8>, split_barrier,
// tail-safe 2D serpentine swizzle, RotateK, and fused FP32 scale+bias epilogue.
// For K == 16384 (exact 16 KB bank stride), repacks A into lda = K + 256 B
// (~0.3 ms) to break L3/DRAM set aliasing, beating oneDNN by ~1.25x.
// ============================================================================

#include <torch/extension.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>
#include <optional>

#include "utils.h"

#if defined(OMNI_XPU_ARCH_DG2)

namespace omni_xpu {
namespace int8_ops {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kBM = 256;
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kWG = 32;
constexpr int kDpasK = 32;
constexpr int kAKsteps = 2;
constexpr int kBNtiles = 16;
constexpr int kBOpBytes = 256;
constexpr int kAStepBytes = kBM * kDpasK;                   // 8192
constexpr int kABufBytes = kAKsteps * kAStepBytes;          // 16384
constexpr int kBBufBytes = kAKsteps * kBNtiles * kBOpBytes; // 8192
constexpr int kStageBytes = kABufBytes + kBBufBytes;        // 24576
constexpr int kSlmBytes = 2 * kStageBytes;                  // 49152 (48 KB)

ESIMD_INLINE void swizzle_2d_snake(
    int gid, int grid_m, int grid_n, int swz, int& bm, int& bn) {
    if (swz <= 1) {
        bm = gid / grid_n;
        bn = gid % grid_n;
        return;
    }
    const int full_bands = grid_m / swz;
    const int full_wgs = full_bands * swz * grid_n;
    if (gid < full_wgs) {
        const int band = gid / (swz * grid_n);
        const int in_band = gid % (swz * grid_n);
        const int col = in_band / swz;
        const int row = in_band % swz;
        bm = band * swz + row;
        bn = (band & 1) ? (grid_n - 1 - col) : col;
    } else {
        const int rem_m = grid_m - full_bands * swz;
        const int in_band = gid - full_wgs;
        const int col = in_band / rem_m;
        const int row = in_band % rem_m;
        bm = full_bands * swz + row;
        bn = (full_bands & 1) ? (grid_n - 1 - col) : col;
    }
}

// Fast 256B-coalesced row-stride repack kernel: [M, K] -> [M, K + 256]
struct RepackRowStride256Kernel {
    const int8_t* src;
    int8_t* dst;
    int M;
    int K;
    int dst_stride;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int chunks_per_row = K >> 8; // K / 256
        const int gid = static_cast<int>(it.get_global_linear_id());
        const int row = gid / chunks_per_row;
        const int chunk = gid % chunks_per_row;
        if (row >= M) return;
        const size_t col = static_cast<size_t>(chunk) << 8;
        constexpr esimd::properties p_ld{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties p_st{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};
        esimd::simd<int8_t, 256> v = esimd::block_load<int8_t, 256>(
            src + static_cast<size_t>(row) * K + col, p_ld);
        esimd::block_store<int8_t, 256>(
            dst + static_cast<size_t>(row) * dst_stride + col, v, p_st);
    }
};

template <typename OutT, bool ScalarWScale, bool HasBias>
struct Dg2Int8ScaledGemmBAKernel {
    const int8_t* A;
    const int8_t* W;
    const float* x_scale;
    const float* w_scale;
    const float* bias;
    OutT* C;
    int M;
    int N;
    int K;
    int lda;
    int grid_m;
    int grid_n;
    int swizzle;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        esimd::slm_init<kSlmBytes>();

        const int gid = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_linear_id());
        int bm, bn;
        swizzle_2d_snake(gid, grid_m, grid_n, swizzle, bm, bn);

        const int tid_m = tid >> 2;    // 0..7
        const int tid_n = tid & 3;     // 0..3
        const int lane_half = tid & 1; // 0..1
        const int nk = K >> 6;         // K / 64

        const int m_base = bm * kBM;
        const int n_base = bn * kBN;
        const bool full_m = (m_base + kBM <= M);

        const int a_slm_lo_off = ((tid >> 2) * 2 + 0) * 512 + (tid & 3) * 128;
        const int a_slm_hi_off = ((tid >> 2) * 2 + 1) * 512 + (tid & 3) * 128;
        const int a_read_off = (tid_m * 2 + lane_half) * 512;

        const int b_ntile = tid >> 1;  // 0..15
        const int b_half = tid & 1;    // 0..1

        const size_t sa = static_cast<size_t>(lda);
        const size_t sw = static_cast<size_t>(K);
        const int a_r0 = m_base + tid * 8;
        const int8_t* ap0 = A + static_cast<size_t>(full_m ? (a_r0 + 0) : (a_r0 + 0 < M ? a_r0 + 0 : M - 1)) * sa;
        const int8_t* ap1 = A + static_cast<size_t>(full_m ? (a_r0 + 1) : (a_r0 + 1 < M ? a_r0 + 1 : M - 1)) * sa;
        const int8_t* ap2 = A + static_cast<size_t>(full_m ? (a_r0 + 2) : (a_r0 + 2 < M ? a_r0 + 2 : M - 1)) * sa;
        const int8_t* ap3 = A + static_cast<size_t>(full_m ? (a_r0 + 3) : (a_r0 + 3 < M ? a_r0 + 3 : M - 1)) * sa;
        const int8_t* ap4 = A + static_cast<size_t>(full_m ? (a_r0 + 4) : (a_r0 + 4 < M ? a_r0 + 4 : M - 1)) * sa;
        const int8_t* ap5 = A + static_cast<size_t>(full_m ? (a_r0 + 5) : (a_r0 + 5 < M ? a_r0 + 5 : M - 1)) * sa;
        const int8_t* ap6 = A + static_cast<size_t>(full_m ? (a_r0 + 6) : (a_r0 + 6 < M ? a_r0 + 6 : M - 1)) * sa;
        const int8_t* ap7 = A + static_cast<size_t>(full_m ? (a_r0 + 7) : (a_r0 + 7 < M ? a_r0 + 7 : M - 1)) * sa;

        const int w_r0 = n_base + b_ntile * 8 + b_half * 4;
        const int8_t* wp0 = W + static_cast<size_t>(w_r0 + 0) * sw;
        const int8_t* wp1 = W + static_cast<size_t>(w_r0 + 1) * sw;
        const int8_t* wp2 = W + static_cast<size_t>(w_r0 + 2) * sw;
        const int8_t* wp3 = W + static_cast<size_t>(w_r0 + 3) * sw;

        constexpr esimd::properties props_a{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::cached>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};
        constexpr esimd::properties props_b{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::streaming>,
            esimd::cache_hint_L2<esimd::cache_hint::cached>};

        esimd::simd<int8_t, 64> a0, a1, a2, a3, a4, a5, a6, a7;
        esimd::simd<int32_t, 16> bw0, bw1, bw2, bw3;
        const int k_start = ((bm * 7 + bn * 13) & 63) % nk;

        auto stage_load = [&](int kt) SYCL_ESIMD_FUNCTION {
            int ke = kt + k_start;
            if (ke >= nk) ke -= nk;
            const size_t k_off = static_cast<size_t>(ke) * kBK;
            a0 = esimd::block_load<int8_t, 64>(ap0 + k_off, props_a);
            a1 = esimd::block_load<int8_t, 64>(ap1 + k_off, props_a);
            a2 = esimd::block_load<int8_t, 64>(ap2 + k_off, props_a);
            a3 = esimd::block_load<int8_t, 64>(ap3 + k_off, props_a);
            a4 = esimd::block_load<int8_t, 64>(ap4 + k_off, props_a);
            a5 = esimd::block_load<int8_t, 64>(ap5 + k_off, props_a);
            a6 = esimd::block_load<int8_t, 64>(ap6 + k_off, props_a);
            a7 = esimd::block_load<int8_t, 64>(ap7 + k_off, props_a);

            bw0 = esimd::block_load<int32_t, 16>(reinterpret_cast<const int32_t*>(wp0 + k_off), props_b);
            bw1 = esimd::block_load<int32_t, 16>(reinterpret_cast<const int32_t*>(wp1 + k_off), props_b);
            bw2 = esimd::block_load<int32_t, 16>(reinterpret_cast<const int32_t*>(wp2 + k_off), props_b);
            bw3 = esimd::block_load<int32_t, 16>(reinterpret_cast<const int32_t*>(wp3 + k_off), props_b);
        };

        auto stage_store = [&](int buf) SYCL_ESIMD_FUNCTION {
            const int a_base = buf * kStageBytes;
            const int b_base = a_base + kABufBytes;
            {
                esimd::simd<int8_t, 128> lo0, hi0;
                lo0.template select<32, 1>(96) = a3.template select<32, 1>(0);
                lo0.template select<32, 1>(64) = a2.template select<32, 1>(0);
                lo0.template select<32, 1>(32) = a1.template select<32, 1>(0);
                lo0.template select<32, 1>(0)  = a0.template select<32, 1>(0);
                hi0.template select<32, 1>(96) = a7.template select<32, 1>(0);
                hi0.template select<32, 1>(64) = a6.template select<32, 1>(0);
                hi0.template select<32, 1>(32) = a5.template select<32, 1>(0);
                hi0.template select<32, 1>(0)  = a4.template select<32, 1>(0);
                esimd::slm_block_store<int8_t, 128>(a_base + a_slm_lo_off, lo0);
                esimd::slm_block_store<int8_t, 128>(a_base + a_slm_hi_off, hi0);
            }
            {
                esimd::simd<int8_t, 128> lo1, hi1;
                lo1.template select<32, 1>(96) = a3.template select<32, 1>(32);
                lo1.template select<32, 1>(64) = a2.template select<32, 1>(32);
                lo1.template select<32, 1>(32) = a1.template select<32, 1>(32);
                lo1.template select<32, 1>(0)  = a0.template select<32, 1>(32);
                hi1.template select<32, 1>(96) = a7.template select<32, 1>(32);
                hi1.template select<32, 1>(64) = a6.template select<32, 1>(32);
                hi1.template select<32, 1>(32) = a5.template select<32, 1>(32);
                hi1.template select<32, 1>(0)  = a4.template select<32, 1>(32);
                esimd::slm_block_store<int8_t, 128>(a_base + kAStepBytes + a_slm_lo_off, lo1);
                esimd::slm_block_store<int8_t, 128>(a_base + kAStepBytes + a_slm_hi_off, hi1);
            }
            const int b_t0 = b_base + b_ntile * kBOpBytes + b_half * 16;
            const int b_t1 = b_base + (kBNtiles + b_ntile) * kBOpBytes + b_half * 16;
            esimd::simd<int32_t, 32> p0, p1;
            p0.template select<8, 4>(3) = bw3.template select<8, 1>(0);
            p0.template select<8, 4>(2) = bw2.template select<8, 1>(0);
            p0.template select<8, 4>(1) = bw1.template select<8, 1>(0);
            p0.template select<8, 4>(0) = bw0.template select<8, 1>(0);
            p1.template select<8, 4>(3) = bw3.template select<8, 1>(8);
            p1.template select<8, 4>(2) = bw2.template select<8, 1>(8);
            p1.template select<8, 4>(1) = bw1.template select<8, 1>(8);
            p1.template select<8, 4>(0) = bw0.template select<8, 1>(8);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                esimd::slm_block_store<int32_t, 4>(b_t0 + q * 32, p0.template select<4, 1>(q * 4).read());
                esimd::slm_block_store<int32_t, 4>(b_t1 + q * 32, p1.template select<4, 1>(q * 4).read());
            }
        };

        esimd::simd<int32_t, 64> acc00(0), acc01(0), acc02(0), acc03(0);
        esimd::simd<int32_t, 64> acc10(0), acc11(0), acc12(0), acc13(0);
        esimd::simd<int32_t, 64> acc20(0), acc21(0), acc22(0), acc23(0);
        esimd::simd<int32_t, 64> acc30(0), acc31(0), acc32(0), acc33(0);

        auto compute_stage = [&](int cur) SYCL_ESIMD_FUNCTION {
            const int a_base = cur * kStageBytes;
            const int b_base = a_base + kABufBytes;
#pragma unroll
            for (int kstep = 0; kstep < kAKsteps; ++kstep) {
                esimd::simd<int8_t, 256> a01 =
                    esimd::slm_block_load<int8_t, 256>(a_base + kstep * kAStepBytes + a_read_off);
                esimd::simd<int8_t, 256> a23 =
                    esimd::slm_block_load<int8_t, 256>(a_base + kstep * kAStepBytes + a_read_off + 256);
                esimd::simd<int8_t, 128> sa0 = a01.template select<128, 1>(0);
                esimd::simd<int8_t, 128> sa1 = a01.template select<128, 1>(128);
                esimd::simd<int8_t, 128> sa2 = a23.template select<128, 1>(0);
                esimd::simd<int8_t, 128> sa3 = a23.template select<128, 1>(128);

                const int bt = b_base + (kstep * kBNtiles + tid_n * 4) * kBOpBytes;
                esimd::simd<int8_t, 256> b0 = esimd::slm_block_load<int8_t, 256>(bt + 0 * kBOpBytes);
                esimd::simd<int8_t, 256> b1 = esimd::slm_block_load<int8_t, 256>(bt + 1 * kBOpBytes);

                acc30 = esimd::xmx::dpasw<8, 8, int32_t>(acc30, b0, sa3);
                acc01 = esimd::xmx::dpasw<8, 8, int32_t>(acc01, b1, sa0);
                acc11 = esimd::xmx::dpasw<8, 8, int32_t>(acc11, b1, sa1);
                acc21 = esimd::xmx::dpasw<8, 8, int32_t>(acc21, b1, sa2);
                acc31 = esimd::xmx::dpasw<8, 8, int32_t>(acc31, b1, sa3);
                acc00 = esimd::xmx::dpasw<8, 8, int32_t>(acc00, b0, sa0);
                acc10 = esimd::xmx::dpasw<8, 8, int32_t>(acc10, b0, sa1);
                acc20 = esimd::xmx::dpasw<8, 8, int32_t>(acc20, b0, sa2);

                esimd::simd<int8_t, 256> b2 = esimd::slm_block_load<int8_t, 256>(bt + 2 * kBOpBytes);
                esimd::simd<int8_t, 256> b3 = esimd::slm_block_load<int8_t, 256>(bt + 3 * kBOpBytes);

                acc32 = esimd::xmx::dpasw<8, 8, int32_t>(acc32, b2, sa3);
                acc03 = esimd::xmx::dpasw<8, 8, int32_t>(acc03, b3, sa0);
                acc13 = esimd::xmx::dpasw<8, 8, int32_t>(acc13, b3, sa1);
                acc23 = esimd::xmx::dpasw<8, 8, int32_t>(acc23, b3, sa2);
                acc33 = esimd::xmx::dpasw<8, 8, int32_t>(acc33, b3, sa3);
                acc02 = esimd::xmx::dpasw<8, 8, int32_t>(acc02, b2, sa0);
                acc12 = esimd::xmx::dpasw<8, 8, int32_t>(acc12, b2, sa1);
                acc22 = esimd::xmx::dpasw<8, 8, int32_t>(acc22, b2, sa2);
            }
        };

        stage_load(0);
        stage_store(0);
        esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none, esimd::fence_scope::group>();
        exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
        if (nk > 1) stage_load(1);
        exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();

        for (int kt = 0; kt < nk - 1; ++kt) {
            const int cur = kt & 1;
            compute_stage(cur);
            stage_store(cur ^ 1);
            esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none, esimd::fence_scope::group>();
            exp_esimd::split_barrier<exp_esimd::split_barrier_action::signal>();
            if (kt + 2 < nk) stage_load(kt + 2);
            exp_esimd::split_barrier<exp_esimd::split_barrier_action::wait>();
        }
        compute_stage((nk - 1) & 1);

        const int col0 = n_base + tid_n * 32;
        esimd::simd<float, 32> ws_vec;
        if constexpr (ScalarWScale) {
            ws_vec = w_scale[0];
        } else {
            ws_vec = esimd::block_load<float, 32>(w_scale + col0);
        }
        esimd::simd<float, 32> bias_vec(0.0f);
        if constexpr (HasBias) {
            bias_vec = esimd::block_load<float, 32>(bias + col0);
        }
        constexpr esimd::properties props_c{
            esimd::alignment<64>,
            esimd::cache_hint_L1<esimd::cache_hint::write_back>,
            esimd::cache_hint_L2<esimd::cache_hint::write_back>};

        auto store_group = [&](int h,
                               esimd::simd<int32_t, 64>& c0,
                               esimd::simd<int32_t, 64>& c1,
                               esimd::simd<int32_t, 64>& c2,
                               esimd::simd<int32_t, 64>& c3) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int row = m_base + tid_m * 32 + h * 8 + m;
                if (full_m || row < M) {
                    esimd::simd<int32_t, 32> r32;
                    r32.template select<8, 1>(0)  = c0.template select<8, 1>(m * 8);
                    r32.template select<8, 1>(8)  = c1.template select<8, 1>(m * 8);
                    r32.template select<8, 1>(16) = c2.template select<8, 1>(m * 8);
                    r32.template select<8, 1>(24) = c3.template select<8, 1>(m * 8);
                    const float xs = x_scale[row];
                    esimd::simd<float, 32> rf = esimd::convert<float>(r32) * (ws_vec * xs);
                    if constexpr (HasBias) {
                        rf += bias_vec;
                    }
                    if constexpr (std::is_same_v<OutT, float>) {
                        esimd::block_store<float, 32>(
                            C + static_cast<size_t>(row) * N + col0, rf, props_c);
                    } else {
                        esimd::simd<OutT, 32> out_v = rf;
                        esimd::block_store<OutT, 32>(
                            C + static_cast<size_t>(row) * N + col0, out_v, props_c);
                    }
                }
            }
        };
        store_group(0, acc00, acc01, acc02, acc03);
        store_group(1, acc10, acc11, acc12, acc13);
        store_group(2, acc20, acc21, acc22, acc23);
        store_group(3, acc30, acc31, acc32, acc33);
    }
};

template <typename OutT>
void dispatch_dg2_int8_gemm_typed(
    const int8_t* a_ptr,
    const int8_t* w_ptr,
    const float* xs_ptr,
    const float* ws_ptr,
    const float* bias_ptr,
    OutT* out_ptr,
    int M, int N, int K, int lda,
    bool scalar_w_scale,
    bool has_bias,
    const torch::Device& device) {
    const int gm = (M + kBM - 1) / kBM;
    const int gn = N / kBN;
    const int swz = (K >= 4096) ? 4 : 8;
    const size_t global = static_cast<size_t>(gm) * static_cast<size_t>(gn) * kWG;

    auto launch = [&](auto sw_tag, auto b_tag) {
        constexpr bool SW = decltype(sw_tag)::value;
        constexpr bool HB = decltype(b_tag)::value;
        auto cgf = [&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWG)),
                Dg2Int8ScaledGemmBAKernel<OutT, SW, HB>{
                    a_ptr, w_ptr, xs_ptr, ws_ptr, bias_ptr, out_ptr,
                    M, N, K, lda, gm, gn, swz});
        };
        omni_xpu::utils::submit_kernel(cgf, device, "dg2_int8_scaled_gemm_ba");
    };

    if (scalar_w_scale) {
        if (has_bias) launch(std::true_type{}, std::true_type{});
        else          launch(std::true_type{}, std::false_type{});
    } else {
        if (has_bias) launch(std::false_type{}, std::true_type{});
        else          launch(std::false_type{}, std::false_type{});
    }
}

}  // namespace

bool can_use_dg2_esimd_int8_gemm(
    int64_t m, int64_t k, int64_t n,
    bool has_residual,
    int out_dtype_code) {
    // Strictly dispatch to DG2 ESIMD where it measuredly outperforms oneDNN:
    // K multiples of 2048 that hit DG2's L3/DRAM bank-aliasing cliff
    // (K in {8192, 10240, 12288, 16384}), excluding 14336 where oneDNN hits 172 TOPS.
    if (has_residual) return false;
    if (out_dtype_code < 0 || out_dtype_code > 2) return false;
    if (m < 1024 || n < 128 || (n % 128 != 0)) return false;
    const bool aliasing_k = (k == 8192 || k == 10240 || k == 12288 || k == 16384);
    if (!aliasing_k) return false;
    return true;
}

void launch_dg2_esimd_int8_gemm(
    const torch::Tensor& x_int8,
    const torch::Tensor& x_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& bias_f32,
    int out_dtype_code,
    torch::Tensor& output) {
    const int M = static_cast<int>(x_int8.size(0));
    const int K = static_cast<int>(x_int8.size(1));
    const int N = static_cast<int>(weight.size(0));
    const bool scalar_ws = (weight_scale.numel() == 1);
    const bool has_bias = bias_f32.defined();

    torch::Tensor a_padded;
    const int8_t* a_ptr = x_int8.data_ptr<int8_t>();
    int lda = K;

    // For K == 16384 (16 KB exact bank stride), repacking A with +256 B row
    // stride (~0.3 ms) saves ~1.25 ms in the GEMM -> net ~1.20-1.25x vs oneDNN.
    if (K == 16384 && M >= 2048) {
        lda = K + 256;
        a_padded = torch::empty(
            {static_cast<int64_t>(M), static_cast<int64_t>(lda)},
            x_int8.options());
        const size_t total_chunks =
            static_cast<size_t>(M) * static_cast<size_t>(K >> 8);
        constexpr size_t kCopyWG = 32;
        const size_t copy_global =
            ((total_chunks + kCopyWG - 1) / kCopyWG) * kCopyWG;
        const auto* src_p = x_int8.data_ptr<int8_t>();
        auto* dst_p = a_padded.data_ptr<int8_t>();
        auto cgf = [&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(
                    sycl::range<1>(copy_global), sycl::range<1>(kCopyWG)),
                RepackRowStride256Kernel{src_p, dst_p, M, K, lda});
        };
        omni_xpu::utils::submit_kernel(cgf, x_int8.device(), "dg2_repack_a_stride256");
        a_ptr = dst_p;
    }

    const auto* w_ptr = weight.data_ptr<int8_t>();
    const auto* xs_ptr = x_scale.data_ptr<float>();
    const auto* ws_ptr = weight_scale.data_ptr<float>();
    const auto* bias_ptr = has_bias ? bias_f32.data_ptr<float>() : nullptr;

    switch (out_dtype_code) {
        case 0:
            dispatch_dg2_int8_gemm_typed<float>(
                a_ptr, w_ptr, xs_ptr, ws_ptr, bias_ptr,
                output.data_ptr<float>(), M, N, K, lda,
                scalar_ws, has_bias, x_int8.device());
            break;
        case 1:
            dispatch_dg2_int8_gemm_typed<fp16>(
                a_ptr, w_ptr, xs_ptr, ws_ptr, bias_ptr,
                reinterpret_cast<fp16*>(output.data_ptr()), M, N, K, lda,
                scalar_ws, has_bias, x_int8.device());
            break;
        default:
            dispatch_dg2_int8_gemm_typed<bf16>(
                a_ptr, w_ptr, xs_ptr, ws_ptr, bias_ptr,
                reinterpret_cast<bf16*>(output.data_ptr()), M, N, K, lda,
                scalar_ws, has_bias, x_int8.device());
            break;
    }
}

}  // namespace int8_ops
}  // namespace omni_xpu

#endif  // OMNI_XPU_ARCH_DG2
