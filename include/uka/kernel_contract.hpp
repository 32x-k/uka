#pragma once

#include <array>
#include <cstdint>

namespace uka::kernel {

// Narrow source profiles, not blanket claims about every variant of an op.
// Build identity must cover FP flags, denorm mode, compiler and target.
// Reference identity must cover shape, specialization, scales and codebook.
enum class Profile { Exl3Gemv, Exl3Prefill, DsaScore, GdnStep };
enum class Order {
  ProjectK64,
  K16Ascending,
  LaneStride32HeadAscending,
  KvDeltaUpdateAtt
};
enum class Product { Fdot2NoClamp, Wmma16, SeparateMulAdd, ExplicitFmaf };
enum class Partial { F32, F16 };
enum class Reduction {
  Lane4ThenFourWavesAscending,
  MatrixIntrinsic,
  LaneZero,
  AllLanes
};
enum class Round {
  RotatedHalfThenDot,
  RotatedHalfThenMatrix,
  E4M3ScaleQThenK,
  ExpDeltaBetaDecayUpdate
};
enum class Exchange { Xor12, Fragment, Down168421, Xor168421 };
enum class Nan { ReferenceBits, FmaxZeroThenReferenceBits, Ignore };
enum class Zero { ReferenceSign, Canonical };

struct Arithmetic {
  Profile profile;
  Order order;
  Product product;
  Partial partial;
  Reduction reduction;
  Round rounding;
  // 128 = local XOR 1,2 then wave XOR 1,2,4,8,16 on both sides.
  unsigned hadamard;
  unsigned wave;
  Exchange exchange;
  Nan nan;
  Zero zero;
  constexpr bool operator==(const Arithmetic &) const = default;
};

inline constexpr std::array registry{
    // exl3_ops.hip: fused<Split=false> / project, not split-K or project_rows.
    Arithmetic{Profile::Exl3Gemv, Order::ProjectK64, Product::Fdot2NoClamp,
               Partial::F32, Reduction::Lane4ThenFourWavesAscending,
               Round::RotatedHalfThenDot, 128, 32, Exchange::Xor12,
               Nan::ReferenceBits, Zero::ReferenceSign},
    // gemm FP16 WMMA only. Never interchangeable with scalar, FP8 or GEMV.
    Arithmetic{Profile::Exl3Prefill, Order::K16Ascending, Product::Wmma16,
               Partial::F32, Reduction::MatrixIntrinsic,
               Round::RotatedHalfThenMatrix, 128, 32, Exchange::Fragment,
               Nan::ReferenceBits, Zero::ReferenceSign},
    // dsa_stream.hpp: rank_keys, only for a contraction-disabled build.
    Arithmetic{Profile::DsaScore, Order::LaneStride32HeadAscending,
               Product::SeparateMulAdd, Partial::F32, Reduction::LaneZero,
               Round::E4M3ScaleQThenK, 0, 32, Exchange::Down168421,
               Nan::FmaxZeroThenReferenceBits, Zero::ReferenceSign},
    // qwen4_ops.hip: gdn_step_kernel, S=128. TreeWY has a different order.
    Arithmetic{Profile::GdnStep, Order::KvDeltaUpdateAtt, Product::ExplicitFmaf,
               Partial::F32, Reduction::AllLanes,
               Round::ExpDeltaBetaDecayUpdate, 0, 32, Exchange::Xor168421,
               Nan::ReferenceBits, Zero::ReferenceSign},
};

constexpr bool registered(const Arithmetic &candidate) {
  for (const auto &known : registry)
    if (candidate == known)
      return true;
  return false;
}

constexpr bool compatible(const Arithmetic &required,
                          const Arithmetic &candidate) {
  return required == candidate && registered(required);
}

// Supplied by a trusted, successfully completed hardware test. Neither a
// source declaration nor matching disassembly can supply this evidence.
struct Parity {
  std::uint64_t kernel, build, reference;
  unsigned greedy_matches, greedy_total;
  bool output_bits_equal, completed;
  constexpr bool verified(std::uint64_t id, std::uint64_t binary,
                          std::uint64_t ref) const {
    return completed && output_bits_equal && greedy_total == 256 &&
           greedy_matches == 256 && id && kernel == id && binary &&
           build == binary && ref && reference == ref;
  }
};

} // namespace uka::kernel
