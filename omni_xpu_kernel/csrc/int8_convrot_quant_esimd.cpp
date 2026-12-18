#include <torch/extension.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <tuple>
#include <vector>
#include <cmath>
#include <functional>

#include "kernel_tuning_overrides.h"
#include "utils.h"

using fp16 = sycl::half;
using bf16 = sycl::ext::oneapi::bfloat16;
using namespace sycl::ext::intel::esimd;

namespace omni_xpu {
namespace int8_ops {
namespace {

template<int Stride, int GroupSize>
ESIMD_INLINE void radix4_hadamard_stage(simd<float, GroupSize>& values) {
#pragma unroll
    for (int base = 0; base < GroupSize; base += 4 * Stride) {
        simd<float, Stride> a = values.template select<Stride, 1>(base);
        simd<float, Stride> b =
            values.template select<Stride, 1>(base + Stride);
        simd<float, Stride> c =
            values.template select<Stride, 1>(base + 2 * Stride);
        simd<float, Stride> d =
            values.template select<Stride, 1>(base + 3 * Stride);
        values.template select<Stride, 1>(base) = a + b + c - d;
        values.template select<Stride, 1>(base + Stride) = a + b - c + d;
        values.template select<Stride, 1>(base + 2 * Stride) = a - b + c + d;
        values.template select<Stride, 1>(base + 3 * Stride) = -a + b + c + d;
    }
    if constexpr (Stride * 4 < GroupSize) {
        radix4_hadamard_stage<Stride * 4, GroupSize>(values);
    }
}

template<typename InputT, int GroupSize>
ESIMD_INLINE simd<InputT, GroupSize> load_group_vec(
    const InputT* __restrict__ ptr) {
    constexpr properties load_props{
        alignment<16>,
        cache_hint_L1<cache_hint::streaming>,
        cache_hint_L2<cache_hint::cached>};
    if constexpr (GroupSize == 256) {
        // Keep each LSC block load <= 256 B (128 x 2 B = 256 B) on DG2.
        simd<InputT, 256> out;
        out.template select<128, 1>(0) =
            block_load<InputT, 128>(ptr, load_props);
        out.template select<128, 1>(128) =
            block_load<InputT, 128>(ptr + 128, load_props);
        return out;
    } else {
        return block_load<InputT, GroupSize>(ptr, load_props);
    }
}

template<typename InputT, int GroupSize>
ESIMD_INLINE simd<InputT, GroupSize> load_rotated_rounded(
    const InputT* __restrict__ input) {
    simd<InputT, GroupSize> source = load_group_vec<InputT, GroupSize>(input);
    simd<float, GroupSize> values = source;
    radix4_hadamard_stage<1, GroupSize>(values);
    values *= 1.0f / sycl::sqrt(static_cast<float>(GroupSize));

    // The composed path materializes the matmul result in the input dtype
    // before rowwise quantization. Preserve that rounding boundary exactly.
    simd<InputT, GroupSize> rounded = values;
    return rounded;
}

template<typename InputT, int GroupSize>
ESIMD_INLINE simd<float, GroupSize> load_rotated(
    const InputT* __restrict__ input) {
    simd<InputT, GroupSize> rounded =
        load_rotated_rounded<InputT, GroupSize>(input);
    simd<float, GroupSize> result = rounded;
    return result;
}

template<typename InputT, int GroupSize>
ESIMD_INLINE simd<InputT, GroupSize> load_rms_rotated_rounded(
    const InputT* __restrict__ input,
    const InputT* __restrict__ norm_weight,
    float inverse_rms) {
    const simd<InputT, GroupSize> source =
        load_group_vec<InputT, GroupSize>(input);
    const simd<InputT, GroupSize> gamma =
        load_group_vec<InputT, GroupSize>(norm_weight);
    simd<float, GroupSize> normalized = source;
    normalized *= inverse_rms;
    normalized *= simd<float, GroupSize>(gamma);
    // Match the separate RMSNorm output's input-dtype rounding before rotation.
    const simd<InputT, GroupSize> norm_rounded = normalized;
    simd<float, GroupSize> values = norm_rounded;
    radix4_hadamard_stage<1, GroupSize>(values);
    values *= 1.0f / sycl::sqrt(static_cast<float>(GroupSize));
    const simd<InputT, GroupSize> rotated_rounded = values;
    return rotated_rounded;
}

template<typename InputT, int GroupSize>
ESIMD_INLINE simd<float, GroupSize> load_rms_rotated(
    const InputT* __restrict__ input,
    const InputT* __restrict__ norm_weight,
    float inverse_rms) {
    return simd<float, GroupSize>(
        load_rms_rotated_rounded<InputT, GroupSize>(
            input, norm_weight, inverse_rms));
}

#if defined(OMNI_XPU_ARCH_DG2)
// DG2 single-pass register-cached ConvRot + rowwise INT8 quantization:
// RowsPerWG rows share one WG of (RowsPerWG * ThreadsPerRow) ESIMD HW threads
// with GRF=256 (0 register spills). Each thread holds at most 2 rounded rotated
// groups strictly in GRFs (32 GRFs out of 256 -> zero spill, zero SLM row traffic),
// reduces row absmax via <=128 B SLM in 1 barrier, then quantizes directly from
// registers with 256 B coalesced INT8 stores.
template<typename InputT, int GroupSize, int RowsPerWG, int ThreadsPerRow>
void quantize_convrot_reg_dg2_kernel(
    const InputT* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t groups,
    const at::Device& device) {
    constexpr int WG = RowsPerWG * ThreadsPerRow;
    constexpr uint32_t kReduceSlmBytes = static_cast<uint32_t>(WG) * 4u;
    const int64_t num_wgs = (rows + RowsPerWG - 1) / RowsPerWG;
    const size_t global = static_cast<size_t>(num_wgs) * static_cast<size_t>(WG);
    auto cgf = [&](sycl::handler& handle) {
        sycl::ext::oneapi::experimental::properties kprops{
            sycl::ext::intel::experimental::grf_size<256>};
        handle.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
            kprops,
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                slm_init<kReduceSlmBytes>();
                const int lid = static_cast<int>(item.get_local_id(0));
                const int sub_row = (RowsPerWG == 1) ? 0 : (lid / ThreadsPerRow);
                const int lane = (RowsPerWG == 1) ? lid : (lid % ThreadsPerRow);
                const int64_t row =
                    static_cast<int64_t>(item.get_group(0)) * RowsPerWG + sub_row;
                const bool valid_row = row < rows;
                const int64_t row_start =
                    (valid_row ? row : (rows - 1)) * groups * GroupSize;

                // At most 2 named SSA registers per thread -> 0 register spills.
                simd<InputT, GroupSize> r0;
                simd<InputT, GroupSize> r1;
                float local_max = 0.0f;

                const int64_t g0 = lane;
                if (valid_row && g0 < groups) {
                    r0 = load_rotated_rounded<InputT, GroupSize>(
                        input + row_start + g0 * GroupSize);
                    const simd<float, GroupSize> v0 = r0;
                    local_max = hmax<float>(
                        sycl::ext::intel::esimd::abs<float, GroupSize>(v0));
                }
                const int64_t g1 = lane + ThreadsPerRow;
                if (valid_row && g1 < groups) {
                    r1 = load_rotated_rounded<InputT, GroupSize>(
                        input + row_start + g1 * GroupSize);
                    const simd<float, GroupSize> v1 = r1;
                    const float m1 = hmax<float>(
                        sycl::ext::intel::esimd::abs<float, GroupSize>(v1));
                    local_max = m1 > local_max ? m1 : local_max;
                }

                slm_scalar_store<float>(
                    static_cast<uint32_t>(lid) * 4u, local_max);
                barrier();

                if (!valid_row) return;

                const simd<float, ThreadsPerRow> all_max =
                    slm_block_load<float, ThreadsPerRow>(
                        static_cast<uint32_t>(sub_row * ThreadsPerRow) * 4u,
                        overaligned_tag<16>{});
                const float row_max = hmax<float>(all_max);
                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                if (lane == 0) {
                    scales[row] = scale;
                }
                const float inv_scale = 1.0f / scale;

                const simd<float, GroupSize> clamp_lo(-128.0f);
                const simd<float, GroupSize> clamp_hi(127.0f);
                constexpr properties store_props{
                    alignment<16>,
                    cache_hint_L1<cache_hint::write_back>,
                    cache_hint_L2<cache_hint::write_back>};

                if (g0 < groups) {
                    const simd<float, GroupSize> v0 = r0;
                    simd<float, GroupSize> q0 =
                        sycl::ext::intel::esimd::rnde<float, GroupSize>(
                            v0 * inv_scale);
                    q0 = sycl::ext::intel::esimd::max<float, GroupSize>(
                        sycl::ext::intel::esimd::min<float, GroupSize>(
                            q0, clamp_hi),
                        clamp_lo);
                    const simd<int8_t, GroupSize> p0 = q0;
                    block_store<int8_t, GroupSize>(
                        output + row_start + g0 * GroupSize, p0, store_props);
                }
                if (g1 < groups) {
                    const simd<float, GroupSize> v1 = r1;
                    simd<float, GroupSize> q1 =
                        sycl::ext::intel::esimd::rnde<float, GroupSize>(
                            v1 * inv_scale);
                    q1 = sycl::ext::intel::esimd::max<float, GroupSize>(
                        sycl::ext::intel::esimd::min<float, GroupSize>(
                            q1, clamp_hi),
                        clamp_lo);
                    const simd<int8_t, GroupSize> p1 = q1;
                    block_store<int8_t, GroupSize>(
                        output + row_start + g1 * GroupSize, p1, store_props);
                }
            });
    };
    utils::submit_kernel(cgf, device, "int8_convrot_quantize_fused_reg_dg2");
}

template<typename InputT, int GroupSize, int WG, int MaxGroupsPerThread>
void rms_norm_convrot_quantize_reg_dg2_kernel(
    const InputT* __restrict__ input,
    const InputT* __restrict__ norm_weight,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t groups,
    float epsilon,
    const at::Device& device) {
    constexpr uint32_t kSqOff = 0u;
    constexpr uint32_t kMaxOff = static_cast<uint32_t>(WG) * 4u;
    constexpr uint32_t kTotalSlmBytes = static_cast<uint32_t>(WG) * 8u;
    const size_t global = static_cast<size_t>(rows) * static_cast<size_t>(WG);
    auto cgf = [&](sycl::handler& handle) {
        sycl::ext::oneapi::experimental::properties kprops{
            sycl::ext::intel::experimental::grf_size<256>};
        handle.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
            kprops,
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                slm_init<kTotalSlmBytes>();
                const int64_t row = static_cast<int64_t>(item.get_group(0));
                const int lid = static_cast<int>(item.get_local_id(0));
                const int64_t width = groups * GroupSize;
                const int64_t row_start = row * width;

                simd<InputT, GroupSize> r0;
                simd<InputT, GroupSize> r1;
                float local_sq = 0.0f;

                const int64_t g0 = lid;
                if (g0 < groups) {
                    r0 = load_group_vec<InputT, GroupSize>(
                        input + row_start + g0 * GroupSize);
                    const simd<float, GroupSize> v0 = r0;
                    local_sq += reduce<float>(v0 * v0, std::plus<>{});
                }
                if constexpr (MaxGroupsPerThread >= 2) {
                    const int64_t g1 = lid + WG;
                    if (g1 < groups) {
                        r1 = load_group_vec<InputT, GroupSize>(
                            input + row_start + g1 * GroupSize);
                        const simd<float, GroupSize> v1 = r1;
                        local_sq += reduce<float>(v1 * v1, std::plus<>{});
                    }
                }

                slm_scalar_store<float>(
                    kSqOff + static_cast<uint32_t>(lid) * 4u, local_sq);
                barrier();

                const simd<float, WG> all_sq =
                    slm_block_load<float, WG>(kSqOff, overaligned_tag<16>{});
                const float square_sum = reduce<float>(all_sq, std::plus<>{});
                const float inverse_rms = 1.0f / sycl::sqrt(
                    square_sum / static_cast<float>(width) + epsilon);

                auto apply_rms_rot = [&](simd<InputT, GroupSize>& reg, int64_t g) SYCL_ESIMD_FUNCTION {
                    const simd<InputT, GroupSize> gamma =
                        load_group_vec<InputT, GroupSize>(norm_weight + g * GroupSize);
                    simd<float, GroupSize> normalized = reg;
                    normalized *= inverse_rms;
                    normalized *= simd<float, GroupSize>(gamma);
                    const simd<InputT, GroupSize> norm_rounded = normalized;
                    simd<float, GroupSize> values = norm_rounded;
                    radix4_hadamard_stage<1, GroupSize>(values);
                    values *= 1.0f / sycl::sqrt(static_cast<float>(GroupSize));
                    reg = values;
                    const simd<float, GroupSize> rf = reg;
                    return hmax<float>(
                        sycl::ext::intel::esimd::abs<float, GroupSize>(rf));
                };

                float local_max = 0.0f;
                if (g0 < groups) {
                    local_max = apply_rms_rot(r0, g0);
                }
                if constexpr (MaxGroupsPerThread >= 2) {
                    const int64_t g1 = lid + WG;
                    if (g1 < groups) {
                        const float m1 = apply_rms_rot(r1, g1);
                        local_max = m1 > local_max ? m1 : local_max;
                    }
                }

                slm_scalar_store<float>(
                    kMaxOff + static_cast<uint32_t>(lid) * 4u, local_max);
                barrier();

                const simd<float, WG> all_max =
                    slm_block_load<float, WG>(kMaxOff, overaligned_tag<16>{});
                const float row_max = hmax<float>(all_max);
                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                if (lid == 0) {
                    scales[row] = scale;
                }
                const float inv_scale = 1.0f / scale;

                const simd<float, GroupSize> clamp_lo(-128.0f);
                const simd<float, GroupSize> clamp_hi(127.0f);
                if (g0 < groups) {
                    const simd<float, GroupSize> v0 = r0;
                    simd<float, GroupSize> q0 =
                        sycl::ext::intel::esimd::rnde<float, GroupSize>(
                            v0 * inv_scale);
                    q0 = sycl::ext::intel::esimd::max<float, GroupSize>(
                        sycl::ext::intel::esimd::min<float, GroupSize>(
                            q0, clamp_hi),
                        clamp_lo);
                    const simd<int8_t, GroupSize> p0 = q0;
                    block_store<int8_t, GroupSize>(
                        output + row_start + g0 * GroupSize, p0,
                        overaligned_tag<16>{});
                }
                if constexpr (MaxGroupsPerThread >= 2) {
                    const int64_t g1 = lid + WG;
                    if (g1 < groups) {
                        const simd<float, GroupSize> v1 = r1;
                        simd<float, GroupSize> q1 =
                            sycl::ext::intel::esimd::rnde<float, GroupSize>(
                                v1 * inv_scale);
                        q1 = sycl::ext::intel::esimd::max<float, GroupSize>(
                            sycl::ext::intel::esimd::min<float, GroupSize>(
                                q1, clamp_hi),
                            clamp_lo);
                        const simd<int8_t, GroupSize> p1 = q1;
                        block_store<int8_t, GroupSize>(
                            output + row_start + g1 * GroupSize, p1,
                            overaligned_tag<16>{});
                    }
                }
            });
    };
    utils::submit_kernel(
        cgf, device, "kitchen_rms_norm_convrot_quantize_int8_reg_dg2");
}
#endif

template<typename InputT, int GroupSize>
void rms_norm_convrot_quantize_kernel(
    const InputT* __restrict__ input,
    const InputT* __restrict__ norm_weight,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t groups,
    float epsilon,
    const at::Device& device) {
    constexpr int WorkGroupSize = OMNI_CONVROT_QUANT_WG_SIZE;
    const int64_t padded =
        (rows + WorkGroupSize - 1) / WorkGroupSize * WorkGroupSize;
    auto cgf = [&](sycl::handler& handle) {
        handle.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(padded),
                              sycl::range<1>(WorkGroupSize)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int64_t row = item.get_global_id(0);
                if (row >= rows) return;
                const int64_t width = groups * GroupSize;
                const int64_t row_start = row * width;
                float square_sum = 0.0f;
                for (int64_t group = 0; group < groups; ++group) {
                    const int64_t offset = group * GroupSize;
                    const simd<InputT, GroupSize> source =
                        block_load<InputT, GroupSize>(input + row_start + offset);
                    const simd<float, GroupSize> values = source;
                    square_sum += reduce<float>(
                        values * values, std::plus<>{});
                }
                const float inverse_rms = 1.0f / sycl::sqrt(
                    square_sum / static_cast<float>(width) + epsilon);

                float row_max = 0.0f;
                for (int64_t group = 0; group < groups; ++group) {
                    const int64_t offset = group * GroupSize;
                    const simd<float, GroupSize> values =
                        load_rms_rotated<InputT, GroupSize>(
                            input + row_start + offset,
                            norm_weight + offset, inverse_rms);
                    const float group_max = hmax<float>(
                        sycl::ext::intel::esimd::abs<float, GroupSize>(values));
                    row_max = group_max > row_max ? group_max : row_max;
                }
                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                const float inverse_scale = 1.0f / scale;
                scales[row] = scale;

                const simd<float, GroupSize> clamp_lo(-128.0f);
                const simd<float, GroupSize> clamp_hi(127.0f);
                for (int64_t group = 0; group < groups; ++group) {
                    const int64_t offset = group * GroupSize;
                    const simd<float, GroupSize> values =
                        load_rms_rotated<InputT, GroupSize>(
                            input + row_start + offset,
                            norm_weight + offset, inverse_rms);
                    simd<float, GroupSize> quantized =
                        sycl::ext::intel::esimd::rnde<float, GroupSize>(
                            values * inverse_scale);
                    quantized = sycl::ext::intel::esimd::max<float, GroupSize>(
                        sycl::ext::intel::esimd::min<float, GroupSize>(
                            quantized, clamp_hi), clamp_lo);
                    const simd<int8_t, GroupSize> packed = quantized;
                    block_store<int8_t, GroupSize>(
                        output + row_start + offset, packed);
                }
            });
    };
    utils::submit_kernel(
        cgf, device, "kitchen_rms_norm_convrot_quantize_int8");
}

template<typename InputT, int GroupSize>
void quantize_convrot_kernel(
    const InputT* __restrict__ input,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int64_t rows,
    int64_t groups,
    const at::Device& device) {
    constexpr int WorkGroupSize = OMNI_CONVROT_QUANT_WG_SIZE;
    const int64_t padded =
        (rows + WorkGroupSize - 1) / WorkGroupSize * WorkGroupSize;
    auto cgf = [&](sycl::handler& handle) {
        handle.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(padded), sycl::range<1>(WorkGroupSize)),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const int64_t row = item.get_global_id(0);
                if (row >= rows) return;
                const int64_t row_start = row * groups * GroupSize;

                float row_max = 0.0f;
                for (int64_t group = 0; group < groups; ++group) {
                    simd<float, GroupSize> values =
                        load_rotated<InputT, GroupSize>(
                            input + row_start + group * GroupSize);
                    simd<float, GroupSize> magnitudes =
                        sycl::ext::intel::esimd::abs<float, GroupSize>(values);
                    const float group_max = hmax<float>(magnitudes);
                    row_max = group_max > row_max ? group_max : row_max;
                }

                float scale = row_max / 127.0f;
                if (scale < 1e-30f) scale = 1e-30f;
                const float inv_scale = 1.0f / scale;
                scales[row] = scale;

                simd<float, GroupSize> clamp_lo(-128.0f);
                simd<float, GroupSize> clamp_hi(127.0f);
                for (int64_t group = 0; group < groups; ++group) {
                    const int64_t offset = row_start + group * GroupSize;
                    simd<float, GroupSize> values =
                        load_rotated<InputT, GroupSize>(input + offset);
                    simd<float, GroupSize> quantized =
                        sycl::ext::intel::esimd::rnde<float, GroupSize>(
                            values * inv_scale);
                    quantized = sycl::ext::intel::esimd::max<float, GroupSize>(
                        sycl::ext::intel::esimd::min<float, GroupSize>(
                            quantized, clamp_hi),
                        clamp_lo);
                    simd<int8_t, GroupSize> packed = quantized;
                    block_store<int8_t, GroupSize>(output + offset, packed);
                }
            });
    };
    utils::submit_kernel(cgf, device, "int8_convrot_quantize_fused");
}

template<typename InputT>
void dispatch_group(
    const torch::Tensor& input,
    torch::Tensor& output,
    torch::Tensor& scales,
    int64_t group_size) {
    const int64_t rows = input.size(0);
    const int64_t groups = input.size(1) / group_size;
    const auto* input_ptr = reinterpret_cast<const InputT*>(input.data_ptr());
    auto* output_ptr = reinterpret_cast<int8_t*>(output.data_ptr());
    auto* scales_ptr = scales.data_ptr<float>();
#if defined(OMNI_XPU_ARCH_DG2)
    if (group_size == 256) {
        if (groups <= 16) {
            // 2 rows/WG x 8 threads/row (WG=16), <=2 groups/thread -> 0 spill, zero idle lanes
            quantize_convrot_reg_dg2_kernel<InputT, 256, 2, 8>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
        if (groups <= 32) {
            // 1 row/WG x 16 threads/row (WG=16), <=2 groups/thread -> 0 spill
            quantize_convrot_reg_dg2_kernel<InputT, 256, 1, 16>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
        if (groups <= 64) {
            // 1 row/WG x 32 threads/row (WG=32), <=2 groups/thread -> 0 spill, 378 GB/s peak
            quantize_convrot_reg_dg2_kernel<InputT, 256, 1, 32>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
    } else if (group_size == 64) {
        if (groups <= 16) {
            quantize_convrot_reg_dg2_kernel<InputT, 64, 2, 8>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
        if (groups <= 32) {
            quantize_convrot_reg_dg2_kernel<InputT, 64, 1, 16>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
        if (groups <= 64) {
            quantize_convrot_reg_dg2_kernel<InputT, 64, 1, 32>(
                input_ptr, output_ptr, scales_ptr, rows, groups,
                input.device());
            return;
        }
    }
#endif
    if (group_size == 64) {
        quantize_convrot_kernel<InputT, 64>(
            input_ptr, output_ptr, scales_ptr, rows, groups,
            input.device());
    } else {
        quantize_convrot_kernel<InputT, 256>(
            input_ptr, output_ptr, scales_ptr, rows, groups,
            input.device());
    }
}

template<typename InputT>
void dispatch_rms_group(
    const InputT* x_ptr,
    const InputT* w_ptr,
    int8_t* q_ptr,
    float* scale_ptr,
    int64_t rows,
    int64_t groups,
    float epsilon,
    int64_t group_size,
    const at::Device& device) {
#if defined(OMNI_XPU_ARCH_DG2)
    if (group_size == 256) {
        if (groups <= 16) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 256, 16, 1>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
        if (groups <= 32) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 256, 32, 1>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
        if (groups <= 64) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 256, 32, 2>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
    } else if (group_size == 64) {
        if (groups <= 16) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 64, 16, 1>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
        if (groups <= 32) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 64, 32, 1>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
        if (groups <= 64) {
            rms_norm_convrot_quantize_reg_dg2_kernel<InputT, 64, 32, 2>(
                x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
            return;
        }
    }
#endif
    if (group_size == 64) {
        rms_norm_convrot_quantize_kernel<InputT, 64>(
            x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
    } else {
        rms_norm_convrot_quantize_kernel<InputT, 256>(
            x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon, device);
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> quantize_int8_convrot_fused(
    torch::Tensor input,
    int64_t group_size) {
    TORCH_CHECK(input.device().is_xpu(), "input must be on XPU");
    TORCH_CHECK(input.dim() == 2, "input must be 2D");
    TORCH_CHECK(
        input.scalar_type() == torch::kBFloat16 ||
            input.scalar_type() == torch::kFloat16,
        "input must be bf16 or fp16");
    TORCH_CHECK(
        group_size == 64 || group_size == 256,
        "fused ConvRot quantization supports group sizes 64 and 256");
    TORCH_CHECK(input.size(1) % group_size == 0, "invalid group size");
    input = input.contiguous();
    auto output = torch::empty_like(
        input, input.options().dtype(torch::kInt8));
    auto scales = torch::empty(
        {input.size(0), 1}, input.options().dtype(torch::kFloat));
    if (input.numel() == 0) return {output, scales};
    if (input.scalar_type() == torch::kBFloat16) {
        dispatch_group<bf16>(input, output, scales, group_size);
    } else {
        dispatch_group<fp16>(input, output, scales, group_size);
    }
    return {output, scales};
}

std::tuple<torch::Tensor, torch::Tensor> rms_norm_convrot_quantize_int8(
    torch::Tensor input,
    torch::Tensor norm_weight,
    double eps,
    int64_t group_size) {
    TORCH_CHECK(input.device().is_xpu() && input.dim() >= 1 &&
                    input.is_contiguous() && input.size(-1) > 0,
                "input must be contiguous XPU [...,K] with K>0");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 ||
                    input.scalar_type() == torch::kFloat16,
                "input must be BF16 or FP16");
    TORCH_CHECK(norm_weight.device() == input.device() &&
                    norm_weight.scalar_type() == input.scalar_type() &&
                    norm_weight.dim() == 1 &&
                    norm_weight.numel() == input.size(-1) &&
                    norm_weight.is_contiguous(),
                "norm_weight must be contiguous input-dtype [K] on XPU");
    TORCH_CHECK(group_size == 64 || group_size == 256,
                "group_size must be 64 or 256");
    TORCH_CHECK(input.size(-1) % group_size == 0,
                "group_size must divide the input width");
    TORCH_CHECK(std::isfinite(eps) && eps >= 0.0,
                "eps must be finite and nonnegative");
    const int64_t width = input.size(-1);
    const int64_t rows = input.numel() / width;
    auto output = torch::empty(input.sizes(), input.options().dtype(torch::kInt8));
    std::vector<int64_t> scale_sizes = input.sizes().vec();
    scale_sizes.back() = 1;
    auto scales = torch::empty(scale_sizes, input.options().dtype(torch::kFloat));
    if (rows == 0) return {output, scales};
    const int64_t groups = width / group_size;
    const float epsilon = static_cast<float>(eps);
    auto* q_ptr = output.data_ptr<int8_t>();
    auto* scale_ptr = scales.data_ptr<float>();
    if (input.scalar_type() == torch::kBFloat16) {
        const auto* x_ptr = reinterpret_cast<const bf16*>(input.data_ptr());
        const auto* w_ptr = reinterpret_cast<const bf16*>(norm_weight.data_ptr());
        dispatch_rms_group<bf16>(
            x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon,
            group_size, input.device());
    } else {
        const auto* x_ptr = reinterpret_cast<const fp16*>(input.data_ptr());
        const auto* w_ptr = reinterpret_cast<const fp16*>(norm_weight.data_ptr());
        dispatch_rms_group<fp16>(
            x_ptr, w_ptr, q_ptr, scale_ptr, rows, groups, epsilon,
            group_size, input.device());
    }
    return {output, scales};
}

}  // namespace int8_ops
}  // namespace omni_xpu
