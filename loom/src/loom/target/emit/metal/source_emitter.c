// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/source_emitter.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/internal/arena.h"
#include "loom/codegen/low/function.h"
#include "loom/ir/ir.h"
#include "loom/ir/local_value_domain.h"
#include "loom/ir/module.h"
#include "loom/ir/types.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/spirv/bda_abi.h"
#include "loom/target/arch/spirv/extended_instruction.h"
#include "loom/target/arch/spirv/isa.h"
#include "loom/target/arch/spirv/packet_rows.h"
#include "loom/target/arch/spirv/registers.h"
#include "loom/target/arch/spirv/scalar_types.h"
#include "loom/target/arch/spirv/value_types.h"
#include "loom/target/artifact_diagnostics.h"
#include "loom/target/emit/spirv/module_values.h"
#include "loom/target/emit/spirv/program.h"

//===----------------------------------------------------------------------===//
// Fixed MSL support code
//===----------------------------------------------------------------------===//

// Helpers shared by every emitted module. SIMD-group permutes widen types the
// Metal intrinsics do not accept, and the reduction templates expand clustered
// reductions and scans that have no single MSL builtin.
static const char kLoomMetalPrelude[] =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    // MSL contracts a*b+c by default, even in safe math mode. Operations whose
    // packets permit contraction opt back in through loom_contract_* helpers,
    // which fuse only when both the product and the sum allow it.
    "#pragma METAL fp contract(off)\n"
    "#pragma clang diagnostic ignored \"-Wunused-function\"\n"
    "#pragma clang diagnostic ignored \"-Wunused-variable\"\n"
    "#pragma clang diagnostic ignored \"-Wunused-but-set-variable\"\n"
    "\n"
    "struct iree_hal_metal_bda_root_v1 {\n"
    "  ulong binding_table_address;\n"
    "  ulong constants_address;\n"
    "  uint binding_base;\n"
    "  uint constant_base;\n"
    "  uint flags;\n"
    "  uint reserved0;\n"
    "};\n"
    "\n"
    "struct loom_builtins_t {\n"
    "  uint3 workgroup_id;\n"
    "  uint3 local_id;\n"
    "  uint3 global_id;\n"
    "  uint3 workgroup_count;\n"
    "  uint lane;\n"
    "  uint subgroup_size;\n"
    "  uint subgroup_id;\n"
    "  uint subgroup_count;\n"
    "};\n"
    "\n"
    "static inline uint loom_word(constant uchar* push, uint index) {\n"
    "  return reinterpret_cast<constant uint*>(push + 32)[index];\n"
    "}\n"
    "\n"
    "// SIMD-group intrinsics reject vectors of these element types, so the\n"
    "// vector forms permute each component through the scalar widening.\n"
    "#define LOOM_SIMD_PERMUTE_VECTOR(name, E) \\\n"
    "  template <int N> \\\n"
    "  static inline vec<E, N> name(vec<E, N> x, ushort l) { \\\n"
    "    vec<E, N> r; \\\n"
    "    for (int i = 0; i < N; ++i) r[i] = name(E(x[i]), l); \\\n"
    "    return r; \\\n"
    "  }\n"
    "#define LOOM_SIMD_PERMUTE(name, intrinsic) \\\n"
    "  template <typename T> \\\n"
    "  static inline T name(T x, ushort l) { return intrinsic(x, l); } \\\n"
    "  static inline bool name(bool x, ushort l) { \\\n"
    "    return intrinsic(ushort(x), l) != 0; \\\n"
    "  } \\\n"
    "  static inline char name(char x, ushort l) { \\\n"
    "    return char(intrinsic(short(x), l)); \\\n"
    "  } \\\n"
    "  static inline uchar name(uchar x, ushort l) { \\\n"
    "    return uchar(intrinsic(ushort(x), l)); \\\n"
    "  } \\\n"
    "  static inline bfloat name(bfloat x, ushort l) { \\\n"
    "    return as_type<bfloat>(intrinsic(as_type<ushort>(x), l)); \\\n"
    "  } \\\n"
    "  static inline long name(long x, ushort l) { \\\n"
    "    return as_type<long>(intrinsic(as_type<uint2>(x), l)); \\\n"
    "  } \\\n"
    "  static inline ulong name(ulong x, ushort l) { \\\n"
    "    return as_type<ulong>(intrinsic(as_type<uint2>(x), l)); \\\n"
    "  } \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, bool) \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, char) \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, uchar) \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, bfloat) \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, long) \\\n"
    "  LOOM_SIMD_PERMUTE_VECTOR(name, ulong)\n"
    "LOOM_SIMD_PERMUTE(loom_shuffle, simd_shuffle)\n"
    "LOOM_SIMD_PERMUTE(loom_shuffle_xor, simd_shuffle_xor)\n"
    "LOOM_SIMD_PERMUTE(loom_shuffle_up, simd_shuffle_up)\n"
    "LOOM_SIMD_PERMUTE(loom_shuffle_down, simd_shuffle_down)\n"
    "#undef LOOM_SIMD_PERMUTE\n"
    "#undef LOOM_SIMD_PERMUTE_VECTOR\n"
    "\n"
    "template <typename T>\n"
    "static inline T loom_broadcast_first(T x) {\n"
    "  return simd_broadcast_first(x);\n"
    "}\n"
    "static inline bool loom_broadcast_first(bool x) {\n"
    "  return simd_broadcast_first(ushort(x)) != 0;\n"
    "}\n"
    "static inline char loom_broadcast_first(char x) {\n"
    "  return char(simd_broadcast_first(short(x)));\n"
    "}\n"
    "static inline uchar loom_broadcast_first(uchar x) {\n"
    "  return uchar(simd_broadcast_first(ushort(x)));\n"
    "}\n"
    "static inline bfloat loom_broadcast_first(bfloat x) {\n"
    "  return as_type<bfloat>(simd_broadcast_first(as_type<ushort>(x)));\n"
    "}\n"
    "static inline long loom_broadcast_first(long x) {\n"
    "  return as_type<long>(simd_broadcast_first(as_type<uint2>(x)));\n"
    "}\n"
    "static inline ulong loom_broadcast_first(ulong x) {\n"
    "  return as_type<ulong>(simd_broadcast_first(as_type<uint2>(x)));\n"
    "}\n"
    "#define LOOM_BROADCAST_FIRST_VECTOR(E) \\\n"
    "  template <int N> \\\n"
    "  static inline vec<E, N> loom_broadcast_first(vec<E, N> x) { \\\n"
    "    vec<E, N> r; \\\n"
    "    for (int i = 0; i < N; ++i) r[i] = loom_broadcast_first(E(x[i])); \\\n"
    "    return r; \\\n"
    "  }\n"
    "LOOM_BROADCAST_FIRST_VECTOR(bool)\n"
    "LOOM_BROADCAST_FIRST_VECTOR(char)\n"
    "LOOM_BROADCAST_FIRST_VECTOR(uchar)\n"
    "LOOM_BROADCAST_FIRST_VECTOR(bfloat)\n"
    "LOOM_BROADCAST_FIRST_VECTOR(long)\n"
    "LOOM_BROADCAST_FIRST_VECTOR(ulong)\n"
    "#undef LOOM_BROADCAST_FIRST_VECTOR\n"
    "\n"
    "static inline uint4 loom_ballot(bool x) {\n"
    "  return uint4(uint(static_cast<ulong>(simd_ballot(x))), 0u, 0u, 0u);\n"
    "}\n"
    "\n"
    "struct loom_op_add {\n"
    "  template <typename T> static T apply(T a, T b) { return a + b; }\n"
    "};\n"
    "struct loom_op_mul {\n"
    "  template <typename T> static T apply(T a, T b) { return a * b; }\n"
    "};\n"
    "struct loom_op_min {\n"
    "  template <typename T> static T apply(T a, T b) { return min(a, b); }\n"
    "};\n"
    "struct loom_op_max {\n"
    "  template <typename T> static T apply(T a, T b) { return max(a, b); }\n"
    "};\n"
    "struct loom_op_and {\n"
    "  template <typename T> static T apply(T a, T b) { return a & b; }\n"
    "};\n"
    "struct loom_op_or {\n"
    "  template <typename T> static T apply(T a, T b) { return a | b; }\n"
    "};\n"
    "struct loom_op_xor {\n"
    "  template <typename T> static T apply(T a, T b) { return a ^ b; }\n"
    "};\n"
    "\n"
    "template <typename Op, typename T>\n"
    "static inline T loom_reduce(T x) {\n"
    "  for (ushort m = 1; m < 32; m <<= 1) {\n"
    "    x = Op::apply(x, loom_shuffle_xor(x, m));\n"
    "  }\n"
    "  return x;\n"
    "}\n"
    "template <typename Op, typename T>\n"
    "static inline T loom_clustered_reduce(T x, ushort cluster) {\n"
    "  for (ushort m = 1; m < cluster; m <<= 1) {\n"
    "    x = Op::apply(x, loom_shuffle_xor(x, m));\n"
    "  }\n"
    "  return x;\n"
    "}\n"
    "template <typename Op, typename T>\n"
    "static inline T loom_inclusive_scan(T x, ushort lane) {\n"
    "  for (ushort d = 1; d < 32; d <<= 1) {\n"
    "    const T y = loom_shuffle_up(x, d);\n"
    "    if (lane >= d) x = Op::apply(x, y);\n"
    "  }\n"
    "  return x;\n"
    "}\n"
    "template <typename Op, typename T>\n"
    "static inline T loom_exclusive_scan(T x, ushort lane, T identity) {\n"
    "  const T inclusive = loom_inclusive_scan<Op>(x, lane);\n"
    "  const T shifted = loom_shuffle_up(inclusive, ushort(1));\n"
    "  return lane == 0 ? identity : shifted;\n"
    "}\n"
    "\n"
    "template <typename T>\n"
    "static inline T loom_fadd(T a, T b) {\n"
    "  return a + b;\n"
    "}\n"
    "template <typename A, typename B>\n"
    "static inline auto loom_contract_add(A a, B b) {\n"
    "  _Pragma(\"clang fp contract(fast)\") return a + b;\n"
    "}\n"
    "template <typename A, typename B>\n"
    "static inline auto loom_contract_sub(A a, B b) {\n"
    "  _Pragma(\"clang fp contract(fast)\") return a - b;\n"
    "}\n"
    "template <typename A, typename B>\n"
    "static inline auto loom_contract_mul(A a, B b) {\n"
    "  _Pragma(\"clang fp contract(fast)\") return a * b;\n"
    "}\n"
    "// Exact f32 operations for rows that promise subnormal preservation. Apple\n"
    "// GPUs flush f32 subnormal inputs and results in arithmetic, compares and\n"
    "// fmin/fmax, so these rows compute on bit patterns where the hardware would\n"
    "// flush. loom_fma_soft_bits is a correctly rounded binary32 fma.\n"
    "static inline uint loom_fma_msb64(ulong x) {\n"
    "  uint hi = (uint)(x >> 32);\n"
    "  return hi != 0u ? 63u - (uint)clz(hi) : 31u - (uint)clz((uint)x);\n"
    "}\n"
    "\n"
    "static inline uint loom_fma_soft_bits(uint ua, uint ub, uint uc) {\n"
    "  const uint sa = ua >> 31, sb = ub >> 31, sc = uc >> 31;\n"
    "  const int ea = (int)((ua >> 23) & 0xffu);\n"
    "  const int eb = (int)((ub >> 23) & 0xffu);\n"
    "  const int ec = (int)((uc >> 23) & 0xffu);\n"
    "  const uint fa = ua & 0x7fffffu, fb = ub & 0x7fffffu, fc = uc & 0x7fffffu;\n"
    "  const uint sp = sa ^ sb;\n"
    "  const bool a_zero = (ua & 0x7fffffffu) == 0u;\n"
    "  const bool b_zero = (ub & 0x7fffffffu) == 0u;\n"
    "  const bool c_zero = (uc & 0x7fffffffu) == 0u;\n"
    "  if ((ea == 255 && fa != 0u) || (eb == 255 && fb != 0u) ||\n"
    "      (ec == 255 && fc != 0u)) {\n"
    "    return 0x7fc00000u;\n"
    "  }\n"
    "  if (ea == 255 || eb == 255) {\n"
    "    if ((ea == 255 && b_zero) || (eb == 255 && a_zero)) return 0x7fc00000u;\n"
    "    if (ec == 255 && sc != sp) return 0x7fc00000u;\n"
    "    return (sp << 31) | 0x7f800000u;\n"
    "  }\n"
    "  if (ec == 255) return uc;\n"
    "  if (a_zero || b_zero) {\n"
    "    // The product is an exact signed zero.\n"
    "    if (c_zero) return ((sp & sc) << 31);\n"
    "    return uc;\n"
    "  }\n"
    "  // value = mantissa * 2^(exponent - 150)\n"
    "  const ulong ma = (ulong)(ea != 0 ? (fa | 0x800000u) : fa);\n"
    "  const ulong mb = (ulong)(eb != 0 ? (fb | 0x800000u) : fb);\n"
    "  const int xa = (ea != 0 ? ea : 1) - 150;\n"
    "  const int xb = (eb != 0 ? eb : 1) - 150;\n"
    "  ulong mp = ma * mb;\n"
    "  int xp = xa + xb;\n"
    "  uint shift = 61u - loom_fma_msb64(mp);\n"
    "  mp <<= shift;\n"
    "  xp -= (int)shift;\n"
    "  ulong mc = 0ul;\n"
    "  int xc = xp;\n"
    "  if (!c_zero) {\n"
    "    mc = (ulong)(ec != 0 ? (fc | 0x800000u) : fc);\n"
    "    xc = (ec != 0 ? ec : 1) - 150;\n"
    "    const uint cshift = 61u - loom_fma_msb64(mc);\n"
    "    mc <<= cshift;\n"
    "    xc -= (int)cshift;\n"
    "  }\n"
    "  // Align to the larger exponent, folding shifted-out bits into a sticky bit.\n"
    "  int x = xp;\n"
    "  if (xp >= xc) {\n"
    "    const int d = xp - xc;\n"
    "    if (d >= 63) {\n"
    "      mc = mc != 0ul ? 1ul : 0ul;\n"
    "    } else if (d > 0) {\n"
    "      const ulong lost = mc & ((1ul << d) - 1ul);\n"
    "      mc = (mc >> d) | (lost != 0ul ? 1ul : 0ul);\n"
    "    }\n"
    "  } else {\n"
    "    const int d = xc - xp;\n"
    "    x = xc;\n"
    "    if (d >= 63) {\n"
    "      mp = 1ul;\n"
    "    } else {\n"
    "      const ulong lost = mp & ((1ul << d) - 1ul);\n"
    "      mp = (mp >> d) | (lost != 0ul ? 1ul : 0ul);\n"
    "    }\n"
    "  }\n"
    "  ulong s;\n"
    "  uint sign;\n"
    "  if (sp == sc) {\n"
    "    s = mp + mc;\n"
    "    sign = sp;\n"
    "  } else if (mp >= mc) {\n"
    "    s = mp - mc;\n"
    "    sign = sp;\n"
    "  } else {\n"
    "    s = mc - mp;\n"
    "    sign = sc;\n"
    "  }\n"
    "  if (s == 0ul) return 0u;  // Exact cancellation rounds to +0.\n"
    "  const int k = (int)loom_fma_msb64(s);\n"
    "  int drop = k - 23;\n"
    "  if (drop < -149 - x) drop = -149 - x;\n"
    "  ulong q;\n"
    "  if (drop > 0) {\n"
    "    if (drop >= 64) {\n"
    "      q = 0ul;\n"
    "      // The value is below half the smallest subnormal: rounds to zero.\n"
    "    } else {\n"
    "      q = s >> drop;\n"
    "      const ulong rem = s & ((1ul << drop) - 1ul);\n"
    "      const ulong midpoint = 1ul << (drop - 1);\n"
    "      if (rem > midpoint || (rem == midpoint && (q & 1ul) != 0ul)) q += 1ul;\n"
    "    }\n"
    "  } else {\n"
    "    q = s << (-drop);\n"
    "  }\n"
    "  int unit = x + drop;  // value = q * 2^unit\n"
    "  if (q == 0ul) return sign << 31;\n"
    "  if (q >= (1ul << 24)) {\n"
    "    q >>= 1;\n"
    "    unit += 1;\n"
    "  }\n"
    "  if (q < (1ul << 23)) {\n"
    "    return (sign << 31) | (uint)q;  // Subnormal: unit is -149.\n"
    "  }\n"
    "  const int biased = unit + 23 + 127;\n"
    "  if (biased >= 255) return (sign << 31) | 0x7f800000u;\n"
    "  return (sign << 31) | ((uint)biased << 23) | ((uint)q & 0x7fffffu);\n"
    "}\n"
    "\n"
    "static inline float loom_fma_exact(float a, float b, float c) {\n"
    "  const float r = fma(a, b, c);\n"
    "  const uint ua = as_type<uint>(a), ub = as_type<uint>(b);\n"
    "  const uint uc = as_type<uint>(c);\n"
    "  const bool subnormal_input =\n"
    "      ((ua & 0x7f800000u) == 0u && (ua & 0x7fffffu) != 0u) ||\n"
    "      ((ub & 0x7f800000u) == 0u && (ub & 0x7fffffu) != 0u) ||\n"
    "      ((uc & 0x7f800000u) == 0u && (uc & 0x7fffffu) != 0u);\n"
    "  if (!subnormal_input && (as_type<uint>(r) & 0x7fffffffu) >= 0x00800000u) {\n"
    "    return r;\n"
    "  }\n"
    "  return as_type<float>(loom_fma_soft_bits(ua, ub, uc));\n"
    "}\n"
    "static inline float loom_fadd_exact(float a, float b) {\n"
    "  return loom_fma_exact(a, 1.0f, b);\n"
    "}\n"
    "static inline bool loom_f32_is_nan(float x) {\n"
    "  return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u;\n"
    "}\n"
    "// Orders finite and infinite values by magnitude and sign; +0 and -0 tie.\n"
    "static inline int loom_f32_order_key(float x) {\n"
    "  const uint u = as_type<uint>(x);\n"
    "  const int magnitude = int(u & 0x7fffffffu);\n"
    "  return (u >> 31) != 0u ? -magnitude : magnitude;\n"
    "}\n"
    "static inline bool loom_flt_exact(float a, float b) {\n"
    "  return !loom_f32_is_nan(a) && !loom_f32_is_nan(b) &&\n"
    "         loom_f32_order_key(a) < loom_f32_order_key(b);\n"
    "}\n"
    "static inline bool loom_fgt_exact(float a, float b) {\n"
    "  return loom_flt_exact(b, a);\n"
    "}\n"
    "static inline float loom_fminnum_exact(float a, float b) {\n"
    "  if (loom_f32_is_nan(a)) return b;\n"
    "  if (loom_f32_is_nan(b)) return a;\n"
    "  return loom_f32_order_key(b) < loom_f32_order_key(a) ? b : a;\n"
    "}\n"
    "static inline float loom_fmaxnum_exact(float a, float b) {\n"
    "  if (loom_f32_is_nan(a)) return b;\n"
    "  if (loom_f32_is_nan(b)) return a;\n"
    "  return loom_f32_order_key(b) > loom_f32_order_key(a) ? b : a;\n"
    "}\n"
    "template <int N>\n"
    "static inline vec<float, N> loom_fma_exact(vec<float, N> a, vec<float, N> b,\n"
    "                                           vec<float, N> c) {\n"
    "  vec<float, N> r;\n"
    "  for (int i = 0; i < N; ++i) r[i] = loom_fma_exact(a[i], b[i], c[i]);\n"
    "  return r;\n"
    "}\n"
    "#define LOOM_EXACT_VECTOR_BINARY(name, R)                                  \\\n"
    "  template <int N>                                                         \\\n"
    "  static inline vec<R, N> name(vec<float, N> a, vec<float, N> b) {         \\\n"
    "    vec<R, N> r;                                                           \\\n"
    "    for (int i = 0; i < N; ++i) r[i] = name(a[i], b[i]);                   \\\n"
    "    return r;                                                              \\\n"
    "  }\n"
    "LOOM_EXACT_VECTOR_BINARY(loom_flt_exact, bool)\n"
    "LOOM_EXACT_VECTOR_BINARY(loom_fgt_exact, bool)\n"
    "LOOM_EXACT_VECTOR_BINARY(loom_fminnum_exact, float)\n"
    "LOOM_EXACT_VECTOR_BINARY(loom_fmaxnum_exact, float)\n"
    "#undef LOOM_EXACT_VECTOR_BINARY\n"
    "template <typename T>\n"
    "static inline T loom_fminimum(T a, T b) {\n"
    "  if (isnan(a) || isnan(b)) return T(NAN);\n"
    "  if (a == b) return signbit(a) ? a : b;\n"
    "  return a < b ? a : b;\n"
    "}\n"
    "template <typename T>\n"
    "static inline T loom_fmaximum(T a, T b) {\n"
    "  if (isnan(a) || isnan(b)) return T(NAN);\n"
    "  if (a == b) return signbit(a) ? b : a;\n"
    "  return a > b ? a : b;\n"
    "}\n"
    "\n";

//===----------------------------------------------------------------------===//
// Emission state
//===----------------------------------------------------------------------===//

typedef struct loom_metal_module_state_t {
  // Planned program shared with the SPIR-V binary emitter.
  const loom_spirv_program_plan_t* program;
  // Source-scoped sink for unsupported constructs.
  iree_diagnostic_emitter_t diagnostic_emitter;
  // Scratch arena for per-function tables.
  iree_arena_allocator_t* arena;
  // Dispatch metadata comment lines.
  iree_string_builder_t metadata;
  // Function definitions in callee-before-caller order.
  iree_string_builder_t code;
  // Cleared by the first structured rejection.
  bool accepted;
} loom_metal_module_state_t;

typedef struct loom_metal_storage_binding_t {
  // Low storage value produced by a low.storage.reserve.
  loom_value_id_t storage_value_id;
  // Emitted array variable ordinal, or UINT32_MAX before the first address.
  uint32_t variable;
} loom_metal_storage_binding_t;

typedef struct loom_metal_direct_arg_t {
  // Entry block argument materialized from inline constants.
  loom_value_id_t value_id;
  // Semantic value type of the argument.
  loom_spirv_value_type_t value_type;
  // First 32-bit inline constant word.
  uint16_t constant_word_offset;
  // Number of 32-bit inline constant words.
  uint8_t constant_word_count;
} loom_metal_direct_arg_t;

typedef struct loom_metal_function_state_t {
  loom_metal_module_state_t* module_state;
  loom_module_t* module;
  const loom_spirv_function_plan_t* plan;
  const loom_op_t* function_op;
  loom_local_value_domain_t value_domain;
  // Low value to MSL variable ordinal. |id| holds the ordinal.
  loom_spirv_module_value_table_t values;
  // Declarations hoisted to function scope (threadgroup and private arrays).
  iree_string_builder_t prologue;
  // Statements in program order.
  iree_string_builder_t body;
  // Next fresh variable ordinal.
  uint32_t next_variable;
  // Current statement nesting depth.
  uint32_t indent;
  // Storage reservations seen by this function.
  loom_metal_storage_binding_t* storage;
  iree_host_size_t storage_count;
  iree_host_size_t storage_capacity;
  // Raw-BDA entry ABI.
  loom_metal_direct_arg_t* direct_args;
  uint16_t direct_arg_count;
  uint16_t bda_binding_count;
  uint16_t bda_constant_word_count;
} loom_metal_function_state_t;

#define LOOM_METAL_APPEND(state, ...)                                    \
  do {                                                                   \
    IREE_RETURN_IF_ERROR(                                                \
        iree_string_builder_append_format(&(state)->body, __VA_ARGS__)); \
  } while (0)

static iree_status_t loom_metal_reject(loom_metal_function_state_t* state,
                                       const loom_op_t* op,
                                       const char* requirement) {
  state->module_state->accepted = false;
  return loom_target_artifact_emit_requirement(
      state->module_state->diagnostic_emitter, op, IREE_SV("Metal"),
      iree_make_cstring_view(requirement));
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

typedef struct loom_metal_shape_t {
  // Component scalar type, or UNKNOWN for booleans.
  loom_spirv_scalar_type_t scalar_type;
  // Component count; 1 for scalars.
  uint8_t lanes;
  // True for bool and bool vectors.
  bool is_bool;
} loom_metal_shape_t;

static loom_metal_shape_t loom_metal_value_shape(loom_spirv_value_type_t type) {
  switch (type.value_class) {
    case LOOM_SPIRV_VALUE_CLASS_SCALAR:
      return (loom_metal_shape_t){type.scalar_type, 1, false};
    case LOOM_SPIRV_VALUE_CLASS_VECTOR:
      return (loom_metal_shape_t){type.scalar_type, type.vector.lane_count,
                                  false};
    case LOOM_SPIRV_VALUE_CLASS_BOOL:
      return (loom_metal_shape_t){0, 1, true};
    case LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR:
      return (loom_metal_shape_t){0, type.vector.lane_count, true};
    case LOOM_SPIRV_VALUE_CLASS_OFFSET64:
    case LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS:
      return (loom_metal_shape_t){LOOM_SPIRV_SCALAR_TYPE_U64, 1, false};
    default:
      return (loom_metal_shape_t){type.scalar_type, 1, false};
  }
}

static uint8_t loom_metal_scalar_bit_width(loom_spirv_scalar_type_t type) {
  const loom_spirv_scalar_type_descriptor_t* descriptor =
      loom_spirv_scalar_type_descriptor(type);
  return descriptor != NULL ? descriptor->bit_width : 0;
}

static bool loom_metal_scalar_is_float(loom_spirv_scalar_type_t type) {
  return type == LOOM_SPIRV_SCALAR_TYPE_F16 ||
         type == LOOM_SPIRV_SCALAR_TYPE_F32 ||
         type == LOOM_SPIRV_SCALAR_TYPE_F64 ||
         type == LOOM_SPIRV_SCALAR_TYPE_BF16;
}

static const char* loom_metal_integer_name(uint8_t bit_width, bool is_signed) {
  switch (bit_width) {
    case 8:
      return is_signed ? "char" : "uchar";
    case 16:
      return is_signed ? "short" : "ushort";
    case 32:
      return is_signed ? "int" : "uint";
    case 64:
      return is_signed ? "long" : "ulong";
    default:
      return "int";
  }
}

static const char* loom_metal_scalar_name(loom_spirv_scalar_type_t type) {
  switch (type) {
    case LOOM_SPIRV_SCALAR_TYPE_F16:
      return "half";
    case LOOM_SPIRV_SCALAR_TYPE_F32:
      return "float";
    case LOOM_SPIRV_SCALAR_TYPE_F64:
      return "double";
    case LOOM_SPIRV_SCALAR_TYPE_BF16:
      return "bfloat";
    case LOOM_SPIRV_SCALAR_TYPE_S8:
      return "char";
    case LOOM_SPIRV_SCALAR_TYPE_S16:
      return "short";
    case LOOM_SPIRV_SCALAR_TYPE_S32:
      return "int";
    case LOOM_SPIRV_SCALAR_TYPE_S64:
      return "long";
    case LOOM_SPIRV_SCALAR_TYPE_U8:
      return "uchar";
    case LOOM_SPIRV_SCALAR_TYPE_U16:
      return "ushort";
    case LOOM_SPIRV_SCALAR_TYPE_U32:
      return "uint";
    case LOOM_SPIRV_SCALAR_TYPE_U64:
      return "ulong";
    default:
      return "uint";
  }
}

static iree_status_t loom_metal_append_lanes(iree_string_builder_t* builder,
                                             uint8_t lanes) {
  return lanes > 1
             ? iree_string_builder_append_format(builder, "%u", (unsigned)lanes)
             : iree_ok_status();
}

static iree_status_t loom_metal_append_shape(iree_string_builder_t* builder,
                                             loom_metal_shape_t shape) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      builder,
      shape.is_bool ? "bool" : loom_metal_scalar_name(shape.scalar_type)));
  return loom_metal_append_lanes(builder, shape.lanes);
}

static const char* loom_metal_address_space(
    loom_spirv_value_class_t value_class) {
  switch (value_class) {
    case LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER:
      return "device";
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY:
      return "threadgroup";
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY:
      return "thread";
    default:
      return NULL;
  }
}

static bool loom_metal_value_type_is_pointer(loom_spirv_value_type_t type) {
  return loom_metal_address_space(type.value_class) != NULL;
}

// Pointee lane count of a pointer; zero and one denote a scalar.
static uint8_t loom_metal_pointee_lanes(loom_spirv_value_type_t type) {
  return type.vector.lane_count > 1 ? type.vector.lane_count : 1;
}

static iree_status_t loom_metal_append_pointee(iree_string_builder_t* builder,
                                               loom_spirv_value_type_t type) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      builder, loom_metal_scalar_name(type.scalar_type)));
  return loom_metal_append_lanes(builder, loom_metal_pointee_lanes(type));
}

static iree_status_t loom_metal_append_pointer_type(
    iree_string_builder_t* builder, loom_spirv_value_type_t type,
    bool is_volatile) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      builder, "%s %s", loom_metal_address_space(type.value_class),
      is_volatile ? "volatile " : ""));
  IREE_RETURN_IF_ERROR(loom_metal_append_pointee(builder, type));
  return iree_string_builder_append_cstring(builder, "*");
}

static bool loom_metal_value_type_supported(loom_spirv_value_type_t type) {
  switch (type.value_class) {
    case LOOM_SPIRV_VALUE_CLASS_SCALAR:
    case LOOM_SPIRV_VALUE_CLASS_VECTOR:
    case LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP:
    case LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION:
    case LOOM_SPIRV_VALUE_CLASS_PTR_FUNCTION_ARRAY:
      return type.scalar_type != LOOM_SPIRV_SCALAR_TYPE_F64;
    case LOOM_SPIRV_VALUE_CLASS_BOOL:
    case LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR:
    case LOOM_SPIRV_VALUE_CLASS_OFFSET64:
    case LOOM_SPIRV_VALUE_CLASS_STORAGE_BUFFER_ADDRESS:
      return true;
    default:
      return false;
  }
}

static iree_status_t loom_metal_append_type(iree_string_builder_t* builder,
                                            loom_spirv_value_type_t type) {
  if (loom_metal_value_type_is_pointer(type)) {
    return loom_metal_append_pointer_type(builder, type, false);
  }
  return loom_metal_append_shape(builder, loom_metal_value_shape(type));
}

// Type of a variable assigned on several paths: loop-carried values, region
// results and their parallel-assignment temporaries. Apple's GPU compiler
// loses copies among scalar bool variables rotated across a loop back-edge,
// so those carry scalar bools as uchar; uses convert implicitly.
static iree_status_t loom_metal_append_variable_type(
    iree_string_builder_t* builder, loom_spirv_value_type_t type) {
  if (type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL) {
    return iree_string_builder_append_cstring(builder, "uchar");
  }
  return loom_metal_append_type(builder, type);
}

typedef enum loom_metal_cast_e {
  // Use the value as declared.
  LOOM_METAL_CAST_NONE = 0,
  // Signed integer of the same width and lane count.
  LOOM_METAL_CAST_SIGNED,
  // Unsigned integer of the same width and lane count.
  LOOM_METAL_CAST_UNSIGNED,
  // Unsigned integer of at least 32 bits: wrap-around arithmetic without
  // integer promotion to signed int.
  LOOM_METAL_CAST_WIDE,
} loom_metal_cast_t;

static iree_status_t loom_metal_append_cast_type(iree_string_builder_t* builder,
                                                 loom_metal_shape_t shape,
                                                 loom_metal_cast_t cast) {
  const uint8_t bit_width = loom_metal_scalar_bit_width(shape.scalar_type);
  const char* name = NULL;
  switch (cast) {
    case LOOM_METAL_CAST_SIGNED:
      name = loom_metal_integer_name(bit_width, true);
      break;
    case LOOM_METAL_CAST_UNSIGNED:
      name = loom_metal_integer_name(bit_width, false);
      break;
    case LOOM_METAL_CAST_WIDE:
      name = bit_width <= 32 ? "uint" : "ulong";
      break;
    case LOOM_METAL_CAST_NONE:
      return loom_metal_append_shape(builder, shape);
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, name));
  return loom_metal_append_lanes(builder, shape.lanes);
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

static uint32_t loom_metal_new_variable(loom_metal_function_state_t* state) {
  return state->next_variable++;
}

static void loom_metal_define(loom_metal_function_state_t* state,
                              loom_value_id_t value_id,
                              loom_spirv_value_type_t value_type,
                              uint32_t variable) {
  loom_spirv_module_value_table_define(
      &state->values, value_id,
      (loom_spirv_module_value_ref_t){
          .id = variable, .type_id = 1, .value_type = value_type});
}

static loom_spirv_module_value_ref_t loom_metal_lookup(
    loom_metal_function_state_t* state, loom_value_id_t value_id) {
  return loom_spirv_module_value_table_lookup(&state->values, value_id);
}

static bool loom_metal_low_value_type(loom_metal_function_state_t* state,
                                      loom_value_id_t value_id,
                                      loom_spirv_value_type_t* out_type) {
  *out_type = (loom_spirv_value_type_t){0};
  const loom_type_t type = loom_module_value_type(state->module, value_id);
  if (!loom_low_type_is_register(type)) {
    return false;
  }
  return loom_spirv_value_type_from_low_register_type(type, out_type);
}

static iree_status_t loom_metal_indent(loom_metal_function_state_t* state) {
  for (uint32_t i = 0; i < state->indent + 1; ++i) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(&state->body, "  "));
  }
  return iree_ok_status();
}

// Starts `T vN = ` for |value_id| and defines it.
static iree_status_t loom_metal_begin_value(loom_metal_function_state_t* state,
                                            loom_value_id_t value_id,
                                            loom_spirv_value_type_t value_type,
                                            uint32_t* out_variable) {
  const uint32_t variable = loom_metal_new_variable(state);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, value_type));
  LOOM_METAL_APPEND(state, " v%u = ", variable);
  loom_metal_define(state, value_id, value_type, variable);
  if (out_variable) {
    *out_variable = variable;
  }
  return iree_ok_status();
}

// Declares an uninitialized variable of |value_type| for |value_id|.
static iree_status_t loom_metal_declare_value(
    loom_metal_function_state_t* state, loom_value_id_t value_id,
    loom_spirv_value_type_t value_type, uint32_t* out_variable) {
  const uint32_t variable = loom_metal_new_variable(state);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  IREE_RETURN_IF_ERROR(
      loom_metal_append_variable_type(&state->body, value_type));
  LOOM_METAL_APPEND(state, " v%u;\n", variable);
  loom_metal_define(state, value_id, value_type, variable);
  if (out_variable) {
    *out_variable = variable;
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_end_statement(
    loom_metal_function_state_t* state) {
  return iree_string_builder_append_cstring(&state->body, ";\n");
}

static iree_status_t loom_metal_append_operand(
    loom_metal_function_state_t* state, loom_spirv_module_value_ref_t ref,
    loom_metal_cast_t cast) {
  const loom_metal_shape_t shape = loom_metal_value_shape(ref.value_type);
  if (cast == LOOM_METAL_CAST_NONE || shape.is_bool ||
      loom_metal_scalar_is_float(shape.scalar_type) ||
      loom_metal_value_type_is_pointer(ref.value_type)) {
    LOOM_METAL_APPEND(state, "v%u", ref.id);
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(&state->body, shape, cast));
  LOOM_METAL_APPEND(state, "(v%u)", ref.id);
  return iree_ok_status();
}

static void loom_metal_load_operands(loom_metal_function_state_t* state,
                                     const loom_op_t* op,
                                     loom_spirv_module_value_ref_t* out_refs) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  for (uint16_t i = 0;
       i < op->operand_count && i < LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT + 1;
       ++i) {
    out_refs[i] = loom_metal_lookup(state, operands[i]);
  }
}

//===----------------------------------------------------------------------===//
// Packets
//===----------------------------------------------------------------------===//

static loom_named_attr_slice_t loom_metal_packet_attrs(
    const loom_low_descriptor_packet_t* packet) {
  return packet->kind == LOOM_LOW_DESCRIPTOR_PACKET_CONST
             ? loom_low_const_attrs(packet->op)
             : loom_low_op_attrs(packet->op);
}

static int64_t loom_metal_packet_immediate(
    const loom_low_descriptor_packet_t* packet) {
  return loom_metal_packet_attrs(packet).entries[0].value.i64;
}

// Mirrors the SPIR-V emitter's NoContraction decision for the same packet.
static bool loom_metal_packet_allows_contraction(
    const loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  if (iree_any_bit_set(row->flags, LOOM_SPIRV_PACKET_FLAG_FP_FAST_MATH_NONE)) {
    return false;
  }
  if (!iree_any_bit_set(row->flags, LOOM_SPIRV_PACKET_FLAG_NO_CONTRACTION)) {
    return true;
  }
  if (!iree_any_bit_set(row->flags,
                        LOOM_SPIRV_PACKET_FLAG_CONTRACTION_CONTROLLED)) {
    return false;
  }
  const loom_named_attr_slice_t attrs = loom_metal_packet_attrs(packet);
  if (attrs.count != 0) {
    return attrs.entries[0].value.i64 != 0;
  }
  const loom_low_descriptor_set_t* descriptor_set = state->plan->descriptor_set;
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, packet->descriptor);
  return descriptor_set->immediates[layout->immediate_start].default_value != 0;
}

// True when the packet's descriptor promises f32 subnormal preservation. The
// GPU flushes f32 subnormals, so these rows print the exact prelude helpers.
static bool loom_metal_packet_preserves_f32_subnormals(
    const loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet) {
  const loom_low_descriptor_set_t* descriptor_set = state->plan->descriptor_set;
  const loom_low_descriptor_layout_t* layout =
      loom_low_descriptor_layout(descriptor_set, packet->descriptor);
  for (uint8_t i = 0; i < layout->feature_mask_word_count; ++i) {
    if (descriptor_set
            ->feature_mask_words[layout->feature_mask_word_start + i] &
        LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE) {
      return true;
    }
  }
  return false;
}

static loom_value_id_t loom_metal_packet_result(
    const loom_low_descriptor_packet_t* packet) {
  return loom_op_const_results(packet->op)[0];
}

static iree_status_t loom_metal_emit_scalar_constant(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const loom_metal_shape_t shape = loom_metal_value_shape(type);
  const uint64_t literal = (uint64_t)loom_metal_packet_immediate(packet);
  const uint8_t bit_width = loom_metal_scalar_bit_width(shape.scalar_type);
  const uint64_t bits =
      bit_width >= 64 ? literal : (literal & ((UINT64_C(1) << bit_width) - 1));
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  switch (shape.scalar_type) {
    case LOOM_SPIRV_SCALAR_TYPE_F32:
      LOOM_METAL_APPEND(state, "as_type<float>(0x%08" PRIx64 "u)", bits);
      break;
    case LOOM_SPIRV_SCALAR_TYPE_F16:
      LOOM_METAL_APPEND(state, "as_type<half>(ushort(0x%04" PRIx64 "u))", bits);
      break;
    case LOOM_SPIRV_SCALAR_TYPE_BF16:
      LOOM_METAL_APPEND(state, "as_type<bfloat>(ushort(0x%04" PRIx64 "u))",
                        bits);
      break;
    case LOOM_SPIRV_SCALAR_TYPE_S8:
    case LOOM_SPIRV_SCALAR_TYPE_S16:
    case LOOM_SPIRV_SCALAR_TYPE_S32:
    case LOOM_SPIRV_SCALAR_TYPE_S64:
      LOOM_METAL_APPEND(state, "as_type<%s>(%s(0x%" PRIx64 "ul))",
                        loom_metal_integer_name(bit_width, true),
                        loom_metal_integer_name(bit_width, false), bits);
      break;
    default: {
      IREE_RETURN_IF_ERROR(loom_metal_append_shape(&state->body, shape));
      LOOM_METAL_APPEND(state, "(0x%" PRIx64 "ul)", bits);
      break;
    }
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_boolean_constant(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(
      loom_metal_append_shape(&state->body, loom_metal_value_shape(type)));
  LOOM_METAL_APPEND(
      state, "(%s)",
      row->opcode == LOOM_SPIRV_OP_CONSTANT_TRUE ? "true" : "false");
  return loom_metal_end_statement(state);
}

// Emits `RT(L(a) op R(b))`.
static iree_status_t loom_metal_emit_binary_expression(
    loom_metal_function_state_t* state, loom_spirv_value_type_t result_type,
    loom_spirv_module_value_ref_t lhs, loom_metal_cast_t lhs_cast,
    const char* op, loom_spirv_module_value_ref_t rhs,
    loom_metal_cast_t rhs_cast) {
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, result_type));
  LOOM_METAL_APPEND(state, "(");
  IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, lhs, lhs_cast));
  LOOM_METAL_APPEND(state, " %s ", op);
  IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, rhs, rhs_cast));
  LOOM_METAL_APPEND(state, ")");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_binary_lhs_type(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const char* op = NULL;
  loom_metal_cast_t lhs_cast = LOOM_METAL_CAST_NONE;
  loom_metal_cast_t rhs_cast = LOOM_METAL_CAST_NONE;
  bool fmod_call = false;
  switch (row->opcode) {
    case LOOM_SPIRV_OP_BITWISE_AND:
      op = "&";
      break;
    case LOOM_SPIRV_OP_BITWISE_OR:
      op = "|";
      break;
    case LOOM_SPIRV_OP_BITWISE_XOR:
      op = "^";
      break;
    case LOOM_SPIRV_OP_F_ADD:
      op = "+";
      break;
    case LOOM_SPIRV_OP_F_SUB:
      op = "-";
      break;
    case LOOM_SPIRV_OP_F_MUL:
    case LOOM_SPIRV_OP_VECTOR_TIMES_SCALAR:
      op = "*";
      break;
    case LOOM_SPIRV_OP_F_DIV:
      op = "/";
      break;
    case LOOM_SPIRV_OP_F_REM:
      fmod_call = true;
      break;
    case LOOM_SPIRV_OP_I_ADD:
      op = "+";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_WIDE;
      break;
    case LOOM_SPIRV_OP_I_SUB:
      op = "-";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_WIDE;
      break;
    case LOOM_SPIRV_OP_I_MUL:
      op = "*";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_WIDE;
      break;
    case LOOM_SPIRV_OP_LOGICAL_AND:
      op = "&&";
      break;
    case LOOM_SPIRV_OP_LOGICAL_OR:
      op = "||";
      break;
    case LOOM_SPIRV_OP_LOGICAL_NOT_EQUAL:
      op = "!=";
      break;
    case LOOM_SPIRV_OP_SHIFT_LEFT_LOGICAL:
      op = "<<";
      lhs_cast = LOOM_METAL_CAST_WIDE;
      rhs_cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_SHIFT_RIGHT_ARITHMETIC:
      op = ">>";
      lhs_cast = LOOM_METAL_CAST_SIGNED;
      rhs_cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_SHIFT_RIGHT_LOGICAL:
      op = ">>";
      lhs_cast = LOOM_METAL_CAST_UNSIGNED;
      rhs_cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_S_DIV:
      op = "/";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_S_REM:
      op = "%";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_U_DIV:
      op = "/";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_U_MOD:
      op = "%";
      lhs_cast = rhs_cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported binary SPIR-V opcode");
  }
  const loom_metal_shape_t shape = loom_metal_value_shape(type);
  if (shape.is_bool && shape.lanes > 1) {
    // Component-wise boolean vector logic.
    if (row->opcode == LOOM_SPIRV_OP_LOGICAL_AND) {
      op = "&";
    }
    if (row->opcode == LOOM_SPIRV_OP_LOGICAL_OR) {
      op = "|";
    }
  }
  const char* contract_call = NULL;
  if (loom_metal_packet_allows_contraction(state, packet, row)) {
    switch (row->opcode) {
      case LOOM_SPIRV_OP_F_ADD:
        contract_call = "loom_contract_add";
        break;
      case LOOM_SPIRV_OP_F_SUB:
        contract_call = "loom_contract_sub";
        break;
      case LOOM_SPIRV_OP_F_MUL:
      case LOOM_SPIRV_OP_VECTOR_TIMES_SCALAR:
        contract_call = "loom_contract_mul";
        break;
      default:
        break;
    }
  }
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  if (fmod_call) {
    LOOM_METAL_APPEND(state, "fmod(v%u, v%u)", ops[0].id, ops[1].id);
  } else if (contract_call) {
    LOOM_METAL_APPEND(state, "%s(v%u, v%u)", contract_call, ops[0].id,
                      ops[1].id);
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_emit_binary_expression(
        state, type, ops[0], lhs_cast, op, ops[1], rhs_cast));
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_unary_typed(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[1];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const loom_metal_shape_t result_shape = loom_metal_value_shape(type);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  switch (row->opcode) {
    case LOOM_SPIRV_OP_BITCAST:
      if (loom_metal_value_type_is_pointer(type) ||
          loom_metal_value_type_is_pointer(ops[0].value_type)) {
        LOOM_METAL_APPEND(state, "reinterpret_cast<");
        IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
        LOOM_METAL_APPEND(state, ">(v%u)", ops[0].id);
      } else {
        LOOM_METAL_APPEND(state, "as_type<");
        IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
        LOOM_METAL_APPEND(state, ">(v%u)", ops[0].id);
      }
      break;
    case LOOM_SPIRV_OP_BIT_COUNT: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(popcount(v%u))", ops[0].id);
      break;
    }
    case LOOM_SPIRV_OP_CONVERT_F_TO_S:
    case LOOM_SPIRV_OP_CONVERT_F_TO_U: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(");
      IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(
          &state->body, result_shape,
          row->opcode == LOOM_SPIRV_OP_CONVERT_F_TO_S
              ? LOOM_METAL_CAST_SIGNED
              : LOOM_METAL_CAST_UNSIGNED));
      LOOM_METAL_APPEND(state, "(v%u))", ops[0].id);
      break;
    }
    case LOOM_SPIRV_OP_CONVERT_S_TO_F:
    case LOOM_SPIRV_OP_S_CONVERT: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(");
      IREE_RETURN_IF_ERROR(
          loom_metal_append_operand(state, ops[0], LOOM_METAL_CAST_SIGNED));
      LOOM_METAL_APPEND(state, ")");
      break;
    }
    case LOOM_SPIRV_OP_CONVERT_U_TO_F:
    case LOOM_SPIRV_OP_U_CONVERT: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(");
      IREE_RETURN_IF_ERROR(
          loom_metal_append_operand(state, ops[0], LOOM_METAL_CAST_UNSIGNED));
      LOOM_METAL_APPEND(state, ")");
      break;
    }
    case LOOM_SPIRV_OP_COPY_OBJECT:
      LOOM_METAL_APPEND(state, "v%u", ops[0].id);
      break;
    case LOOM_SPIRV_OP_F_CONVERT: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(v%u)", ops[0].id);
      break;
    }
    case LOOM_SPIRV_OP_F_NEGATE:
      LOOM_METAL_APPEND(state, "-v%u", ops[0].id);
      break;
    case LOOM_SPIRV_OP_S_NEGATE: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(");
      IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(
          &state->body, loom_metal_value_shape(ops[0].value_type),
          LOOM_METAL_CAST_WIDE));
      LOOM_METAL_APPEND(state, "(0) - ");
      IREE_RETURN_IF_ERROR(
          loom_metal_append_operand(state, ops[0], LOOM_METAL_CAST_WIDE));
      LOOM_METAL_APPEND(state, ")");
      break;
    }
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported unary SPIR-V opcode");
  }
  return loom_metal_end_statement(state);
}

static const char* loom_metal_component(uint32_t index) {
  static const char* const kComponents[] = {"x", "y", "z", "w"};
  return index < 4 ? kComponents[index] : "x";
}

// Integer dot product of four 8-bit lanes or of two same-width vectors.
static iree_status_t loom_metal_emit_integer_dot(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row,
    const loom_spirv_module_value_ref_t* ops) {
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const bool lhs_signed = row->opcode != LOOM_SPIRV_OP_U_DOT;
  const bool rhs_signed = row->opcode == LOOM_SPIRV_OP_S_DOT;
  const bool packed = row->form == LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL;
  uint32_t lanes[2] = {0};
  uint32_t lane_count = 4;
  for (int i = 0; i < 2; ++i) {
    const bool is_signed = i == 0 ? lhs_signed : rhs_signed;
    const loom_metal_shape_t shape = loom_metal_value_shape(ops[i].value_type);
    lanes[i] = loom_metal_new_variable(state);
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    if (packed) {
      LOOM_METAL_APPEND(state, "%s4 v%u = as_type<%s4>(v%u);\n",
                        is_signed ? "char" : "uchar", lanes[i],
                        is_signed ? "char" : "uchar", ops[i].id);
    } else {
      lane_count = shape.lanes;
      IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(
          &state->body, shape,
          is_signed ? LOOM_METAL_CAST_SIGNED : LOOM_METAL_CAST_UNSIGNED));
      LOOM_METAL_APPEND(state, " v%u = ", lanes[i]);
      IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(
          &state->body, shape,
          is_signed ? LOOM_METAL_CAST_SIGNED : LOOM_METAL_CAST_UNSIGNED));
      LOOM_METAL_APPEND(state, "(v%u);\n", ops[i].id);
    }
  }
  const loom_metal_shape_t result_shape = loom_metal_value_shape(type);
  const char* accumulator = loom_metal_integer_name(
      loom_metal_scalar_bit_width(result_shape.scalar_type) > 32 ? 64 : 32,
      true);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, "(");
  for (uint32_t i = 0; i < lane_count; ++i) {
    LOOM_METAL_APPEND(state, "%s%s(v%u.%s) * %s(v%u.%s)", i ? " + " : "",
                      accumulator, lanes[0], loom_metal_component(i),
                      accumulator, lanes[1], loom_metal_component(i));
  }
  LOOM_METAL_APPEND(state, ")");
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_typed(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT + 1];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  switch (row->opcode) {
    case LOOM_SPIRV_OP_S_DOT:
    case LOOM_SPIRV_OP_U_DOT:
    case LOOM_SPIRV_OP_SU_DOT:
      return loom_metal_emit_integer_dot(state, packet, row, ops);
    case LOOM_SPIRV_OP_VECTOR_INSERT_DYNAMIC: {
      uint32_t variable = 0;
      IREE_RETURN_IF_ERROR(loom_metal_begin_value(
          state, loom_metal_packet_result(packet), type, &variable));
      LOOM_METAL_APPEND(state, "v%u;\n", ops[0].id);
      IREE_RETURN_IF_ERROR(loom_metal_indent(state));
      LOOM_METAL_APPEND(state, "v%u[v%u] = v%u;\n", variable, ops[2].id,
                        ops[1].id);
      return iree_ok_status();
    }
    default:
      break;
  }
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  switch (row->opcode) {
    case LOOM_SPIRV_OP_COMPOSITE_CONSTRUCT: {
      IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
      LOOM_METAL_APPEND(state, "(");
      for (uint16_t i = 0; i < packet->op->operand_count; ++i) {
        LOOM_METAL_APPEND(state, "%sv%u", i ? ", " : "", ops[i].id);
      }
      LOOM_METAL_APPEND(state, ")");
      break;
    }
    case LOOM_SPIRV_OP_FMA_KHR:
      LOOM_METAL_APPEND(
          state, "%s(v%u, v%u, v%u)",
          loom_metal_packet_preserves_f32_subnormals(state, packet)
              ? "loom_fma_exact"
              : "fma",
          ops[0].id, ops[1].id, ops[2].id);
      break;
    case LOOM_SPIRV_OP_VECTOR_EXTRACT_DYNAMIC:
      LOOM_METAL_APPEND(state, "v%u[v%u]", ops[0].id, ops[1].id);
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported typed SPIR-V opcode");
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_composite_extract(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[1];
  loom_metal_load_operands(state, packet->op, ops);
  IREE_RETURN_IF_ERROR(
      loom_metal_begin_value(state, loom_metal_packet_result(packet),
                             loom_spirv_packet_row_result_type(row), NULL));
  LOOM_METAL_APPEND(state, "v%u[%" PRId64 "]", ops[0].id,
                    loom_metal_packet_immediate(packet));
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_composite_insert(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  uint32_t variable = 0;
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet),
      loom_spirv_packet_row_result_type(row), &variable));
  LOOM_METAL_APPEND(state, "v%u;\n", ops[1].id);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "v%u[%" PRId64 "] = v%u;\n", variable,
                    loom_metal_packet_immediate(packet), ops[0].id);
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_vector_shuffle(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const uint32_t lhs_lanes = loom_metal_value_shape(ops[0].value_type).lanes;
  const loom_named_attr_slice_t selectors = loom_metal_packet_attrs(packet);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, "(");
  for (uint16_t i = 0; i < type.vector.lane_count; ++i) {
    uint32_t selector = (uint32_t)selectors.entries[i].value.i64;
    if (selector == UINT32_MAX) {
      selector = 0;
    }
    if (selector < lhs_lanes) {
      LOOM_METAL_APPEND(state, "%sv%u[%u]", i ? ", " : "", ops[0].id, selector);
    } else {
      LOOM_METAL_APPEND(state, "%sv%u[%u]", i ? ", " : "", ops[1].id,
                        selector - lhs_lanes);
    }
  }
  LOOM_METAL_APPEND(state, ")");
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_load_builtin(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  static const char* const kFields[LOOM_SPIRV_BUILTIN_VARIABLE_COUNT] = {
      "workgroup_id", "local_id",      "global_id",   "workgroup_count",
      "lane",         "subgroup_size", "subgroup_id", "subgroup_count",
  };
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  const loom_spirv_builtin_variable_t variable = payload->builtin_load.variable;
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  LOOM_METAL_APPEND(state, "as_type<");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, ">(lb.%s", kFields[variable]);
  if (loom_spirv_builtin_variables[variable].component_count > 1) {
    LOOM_METAL_APPEND(
        state, ".%s",
        loom_metal_component(payload->builtin_load.component_index));
  }
  LOOM_METAL_APPEND(state, ")");
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_integer_mul_add(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[3];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, "(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, ops[0], LOOM_METAL_CAST_WIDE));
  LOOM_METAL_APPEND(state, " * ");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, ops[1], LOOM_METAL_CAST_WIDE));
  LOOM_METAL_APPEND(state, " + ");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, ops[2], LOOM_METAL_CAST_WIDE));
  LOOM_METAL_APPEND(state, ")");
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_compare(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const char* op = NULL;
  loom_metal_cast_t cast = LOOM_METAL_CAST_NONE;
  bool negate = false;
  bool ordered_not_equal = false;
  switch (row->opcode) {
    case LOOM_SPIRV_OP_F_ORD_EQUAL:
    case LOOM_SPIRV_OP_I_EQUAL:
      op = "==";
      break;
    case LOOM_SPIRV_OP_I_NOT_EQUAL:
    case LOOM_SPIRV_OP_F_UNORD_NOT_EQUAL:
      op = "!=";
      break;
    case LOOM_SPIRV_OP_F_ORD_NOT_EQUAL:
      ordered_not_equal = true;
      break;
    case LOOM_SPIRV_OP_F_UNORD_EQUAL:
      ordered_not_equal = true;
      negate = true;
      break;
    case LOOM_SPIRV_OP_F_ORD_LESS_THAN:
      op = "<";
      break;
    case LOOM_SPIRV_OP_F_ORD_LESS_THAN_EQUAL:
      op = "<=";
      break;
    case LOOM_SPIRV_OP_F_ORD_GREATER_THAN:
      op = ">";
      break;
    case LOOM_SPIRV_OP_F_ORD_GREATER_THAN_EQUAL:
      op = ">=";
      break;
    case LOOM_SPIRV_OP_F_UNORD_LESS_THAN:
      op = ">=";
      negate = true;
      break;
    case LOOM_SPIRV_OP_F_UNORD_LESS_THAN_EQUAL:
      op = ">";
      negate = true;
      break;
    case LOOM_SPIRV_OP_F_UNORD_GREATER_THAN:
      op = "<=";
      negate = true;
      break;
    case LOOM_SPIRV_OP_F_UNORD_GREATER_THAN_EQUAL:
      op = "<";
      negate = true;
      break;
    case LOOM_SPIRV_OP_S_LESS_THAN:
      op = "<";
      cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_S_LESS_THAN_EQUAL:
      op = "<=";
      cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_S_GREATER_THAN:
      op = ">";
      cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_S_GREATER_THAN_EQUAL:
      op = ">=";
      cast = LOOM_METAL_CAST_SIGNED;
      break;
    case LOOM_SPIRV_OP_U_LESS_THAN:
      op = "<";
      cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_U_LESS_THAN_EQUAL:
      op = "<=";
      cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_U_GREATER_THAN:
      op = ">";
      cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    case LOOM_SPIRV_OP_U_GREATER_THAN_EQUAL:
      op = ">=";
      cast = LOOM_METAL_CAST_UNSIGNED;
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported comparison SPIR-V opcode");
  }
  const bool is_vector = loom_metal_value_shape(type).lanes > 1;
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  if ((row->opcode == LOOM_SPIRV_OP_F_ORD_LESS_THAN ||
       row->opcode == LOOM_SPIRV_OP_F_ORD_GREATER_THAN) &&
      loom_metal_packet_preserves_f32_subnormals(state, packet)) {
    LOOM_METAL_APPEND(
        state, "%s(v%u, v%u)",
        row->opcode == LOOM_SPIRV_OP_F_ORD_LESS_THAN ? "loom_flt_exact"
                                                     : "loom_fgt_exact",
        ops[0].id, ops[1].id);
    return loom_metal_end_statement(state);
  }
  if (negate) {
    LOOM_METAL_APPEND(state, "!(");
  }
  if (ordered_not_equal) {
    LOOM_METAL_APPEND(state, "(v%u < v%u) %s (v%u > v%u)", ops[0].id, ops[1].id,
                      is_vector ? "|" : "||", ops[0].id, ops[1].id);
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, ops[0], cast));
    LOOM_METAL_APPEND(state, " %s ", op);
    IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, ops[1], cast));
  }
  if (negate) {
    LOOM_METAL_APPEND(state, ")");
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_select(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[3];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  if (ops[0].value_type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL_VECTOR) {
    LOOM_METAL_APPEND(state, "select(v%u, v%u, v%u)", ops[2].id, ops[1].id,
                      ops[0].id);
  } else {
    LOOM_METAL_APPEND(state, "v%u ? v%u : v%u", ops[0].id, ops[1].id,
                      ops[2].id);
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_storage_buffer_byte_offset(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  LOOM_METAL_APPEND(state, "reinterpret_cast<");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, ">(v%u + ulong(v%u))", ops[0].id, ops[1].id);
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_access_chain(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const uint8_t shift =
      loom_spirv_packet_row_payload(row)->access_chain.coordinate_byte_shift;
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  LOOM_METAL_APPEND(state, "reinterpret_cast<");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  if (shift != 0) {
    LOOM_METAL_APPEND(state, ">(v%u + (ulong(v%u) >> %u))", ops[0].id,
                      ops[1].id, (unsigned)shift);
  } else {
    LOOM_METAL_APPEND(state, ">(v%u + v%u)", ops[0].id, ops[1].id);
  }
  return loom_metal_end_statement(state);
}

static uint32_t loom_metal_natural_alignment(loom_spirv_value_type_t pointer) {
  const uint32_t element = loom_metal_scalar_bit_width(pointer.scalar_type) / 8;
  const uint8_t lanes = loom_metal_pointee_lanes(pointer);
  return element * (lanes == 3 ? 4 : lanes);
}

// Appends an lvalue for |pointer| honoring volatility.
static iree_status_t loom_metal_append_deref(
    loom_metal_function_state_t* state, loom_spirv_module_value_ref_t pointer,
    bool is_volatile) {
  if (!is_volatile) {
    LOOM_METAL_APPEND(state, "(*v%u)", pointer.id);
    return iree_ok_status();
  }
  LOOM_METAL_APPEND(state, "(*reinterpret_cast<");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_pointer_type(&state->body, pointer.value_type, true));
  LOOM_METAL_APPEND(state, ">(v%u))", pointer.id);
  return iree_ok_status();
}

// Appends a component pointer `reinterpret_cast<AS S*>(vP)`.
static iree_status_t loom_metal_append_component_pointer(
    loom_metal_function_state_t* state, loom_spirv_module_value_ref_t pointer,
    bool is_volatile) {
  LOOM_METAL_APPEND(state, "reinterpret_cast<%s %s%s*>(v%u)",
                    loom_metal_address_space(pointer.value_type.value_class),
                    is_volatile ? "volatile " : "",
                    loom_metal_scalar_name(pointer.value_type.scalar_type),
                    pointer.id);
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_load(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[1];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const bool is_volatile = iree_any_bit_set(packet->op->instance_flags,
                                            LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  const uint8_t lanes = loom_metal_pointee_lanes(ops[0].value_type);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  if (lanes > 1 &&
      row->memory_alignment < loom_metal_natural_alignment(ops[0].value_type)) {
    IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
    LOOM_METAL_APPEND(state, "(");
    for (uint8_t i = 0; i < lanes; ++i) {
      if (i) {
        LOOM_METAL_APPEND(state, ", ");
      }
      IREE_RETURN_IF_ERROR(
          loom_metal_append_component_pointer(state, ops[0], is_volatile));
      LOOM_METAL_APPEND(state, "[%u]", (unsigned)i);
    }
    LOOM_METAL_APPEND(state, ")");
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_append_deref(state, ops[0], is_volatile));
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_store(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const bool is_volatile = iree_any_bit_set(packet->op->instance_flags,
                                            LOOM_MEMORY_ACCESS_FLAG_VOLATILE);
  const uint8_t lanes = loom_metal_pointee_lanes(ops[0].value_type);
  if (lanes > 1 &&
      row->memory_alignment < loom_metal_natural_alignment(ops[0].value_type)) {
    for (uint8_t i = 0; i < lanes; ++i) {
      IREE_RETURN_IF_ERROR(loom_metal_indent(state));
      IREE_RETURN_IF_ERROR(
          loom_metal_append_component_pointer(state, ops[0], is_volatile));
      LOOM_METAL_APPEND(state, "[%u] = v%u[%u];\n", (unsigned)i, ops[1].id,
                        (unsigned)i);
    }
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  IREE_RETURN_IF_ERROR(loom_metal_append_deref(state, ops[0], is_volatile));
  LOOM_METAL_APPEND(state, " = v%u;\n", ops[1].id);
  return iree_ok_status();
}

static iree_status_t loom_metal_append_memory_flags(
    loom_metal_function_state_t* state, uint32_t semantics) {
  const uint32_t device_bits =
      LOOM_SPIRV_MEMORY_SEMANTICS_UNIFORM_MEMORY_MASK |
      LOOM_SPIRV_MEMORY_SEMANTICS_CROSS_WORKGROUP_MEMORY_MASK;
  const bool device = iree_any_bit_set(semantics, device_bits);
  const bool threadgroup = iree_any_bit_set(
      semantics, LOOM_SPIRV_MEMORY_SEMANTICS_WORKGROUP_MEMORY_MASK);
  if (!device && !threadgroup) {
    LOOM_METAL_APPEND(state, "mem_flags::mem_none");
  } else if (device && threadgroup) {
    LOOM_METAL_APPEND(state,
                      "mem_flags::mem_device | mem_flags::mem_threadgroup");
  } else {
    LOOM_METAL_APPEND(
        state, device ? "mem_flags::mem_device" : "mem_flags::mem_threadgroup");
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_control_barrier(
    loom_metal_function_state_t* state, const loom_op_t* op,
    const loom_spirv_packet_row_t* row) {
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  const char* function = NULL;
  switch (payload->barrier.execution_scope) {
    case LOOM_SPIRV_SCOPE_WORKGROUP:
      function = "threadgroup_barrier";
      break;
    case LOOM_SPIRV_SCOPE_SUBGROUP:
      function = "simdgroup_barrier";
      break;
    default:
      return loom_metal_reject(state, op,
                               "a workgroup or subgroup barrier scope");
  }
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "%s(", function);
  IREE_RETURN_IF_ERROR(
      loom_metal_append_memory_flags(state, payload->barrier.memory_semantics));
  LOOM_METAL_APPEND(state, ");\n");
  return iree_ok_status();
}

typedef struct loom_metal_group_op_t {
  // Native MSL SIMD-group reduction, or NULL when expanded by the prelude.
  const char* native_reduce;
  // Native inclusive and exclusive scan prefixes, or NULL.
  const char* native_scan;
  // Prelude operation tag.
  const char* tag;
  // Integer view used for the operation.
  loom_metal_cast_t cast;
  // True for logical operations on booleans.
  bool logical;
} loom_metal_group_op_t;

static bool loom_metal_group_op_lookup(uint16_t opcode,
                                       loom_metal_group_op_t* out_op) {
  switch (opcode) {
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_I_ADD:
      *out_op = (loom_metal_group_op_t){"simd_sum", "sum", "loom_op_add",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_F_ADD:
      *out_op = (loom_metal_group_op_t){"simd_sum", "sum", "loom_op_add",
                                        LOOM_METAL_CAST_NONE, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_I_MUL:
      *out_op =
          (loom_metal_group_op_t){"simd_product", "product", "loom_op_mul",
                                  LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_F_MUL:
      *out_op =
          (loom_metal_group_op_t){"simd_product", "product", "loom_op_mul",
                                  LOOM_METAL_CAST_NONE, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_S_MIN:
      *out_op = (loom_metal_group_op_t){"simd_min", NULL, "loom_op_min",
                                        LOOM_METAL_CAST_SIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_U_MIN:
      *out_op = (loom_metal_group_op_t){"simd_min", NULL, "loom_op_min",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_S_MAX:
      *out_op = (loom_metal_group_op_t){"simd_max", NULL, "loom_op_max",
                                        LOOM_METAL_CAST_SIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_U_MAX:
      *out_op = (loom_metal_group_op_t){"simd_max", NULL, "loom_op_max",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BITWISE_AND:
      *out_op = (loom_metal_group_op_t){"simd_and", NULL, "loom_op_and",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BITWISE_OR:
      *out_op = (loom_metal_group_op_t){"simd_or", NULL, "loom_op_or",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BITWISE_XOR:
      *out_op = (loom_metal_group_op_t){"simd_xor", NULL, "loom_op_xor",
                                        LOOM_METAL_CAST_UNSIGNED, false};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_LOGICAL_AND:
      *out_op = (loom_metal_group_op_t){"simd_and", NULL, "loom_op_and",
                                        LOOM_METAL_CAST_NONE, true};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_LOGICAL_OR:
      *out_op = (loom_metal_group_op_t){"simd_or", NULL, "loom_op_or",
                                        LOOM_METAL_CAST_NONE, true};
      return true;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_LOGICAL_XOR:
      *out_op = (loom_metal_group_op_t){"simd_xor", NULL, "loom_op_xor",
                                        LOOM_METAL_CAST_NONE, true};
      return true;
    default:
      return false;
  }
}

// Identity element text for exclusive scans over |shape| viewed as |cast|.
static iree_status_t loom_metal_append_identity(
    loom_metal_function_state_t* state, uint16_t opcode,
    loom_metal_shape_t shape, loom_metal_cast_t cast) {
  IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(&state->body, shape, cast));
  switch (opcode) {
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_I_MUL:
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_F_MUL:
      LOOM_METAL_APPEND(state, "(1)");
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BITWISE_AND:
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_U_MIN:
      LOOM_METAL_APPEND(state, "(~0ull)");
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_LOGICAL_AND:
      LOOM_METAL_APPEND(state, "(1u)");
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_S_MIN:
      LOOM_METAL_APPEND(state, "(~0ull >> 1)");
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_S_MAX:
      LOOM_METAL_APPEND(
          state, "(1ull << %u)",
          (unsigned)(loom_metal_scalar_bit_width(shape.scalar_type) - 1));
      break;
    default:
      LOOM_METAL_APPEND(state, "(0)");
      break;
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_group_arithmetic(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row, loom_spirv_module_value_ref_t value) {
  loom_metal_group_op_t group_op;
  if (!loom_metal_group_op_lookup(row->opcode, &group_op)) {
    return loom_metal_reject(state, packet->op,
                             "a supported subgroup arithmetic opcode");
  }
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const loom_metal_shape_t shape = loom_metal_value_shape(type);
  const uint32_t operation =
      loom_spirv_packet_row_payload(row)->group_non_uniform.operation;
  const uint8_t bit_width = loom_metal_scalar_bit_width(shape.scalar_type);
  // Booleans operate as 32-bit integers; narrow and wide integers use the
  // shuffle expansion because the native reductions accept 16/32-bit lanes.
  const bool native_ok = shape.is_bool ||
                         loom_metal_scalar_is_float(shape.scalar_type) ||
                         bit_width == 16 || bit_width == 32;
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, "(");
  // Operand text.
  char operand[64];
  if (shape.is_bool) {
    snprintf(operand, sizeof(operand), "uint(v%u)", value.id);
  } else {
    operand[0] = 0;
  }
  iree_string_builder_t* body = &state->body;
  switch (operation) {
    case LOOM_SPIRV_GROUP_OPERATION_REDUCE:
      if (native_ok) {
        LOOM_METAL_APPEND(state, "%s(", group_op.native_reduce);
      } else {
        LOOM_METAL_APPEND(state, "loom_reduce<%s>(", group_op.tag);
      }
      break;
    case LOOM_SPIRV_GROUP_OPERATION_INCLUSIVE_SCAN:
      if (native_ok && group_op.native_scan) {
        LOOM_METAL_APPEND(state, "simd_prefix_inclusive_%s(",
                          group_op.native_scan);
      } else {
        LOOM_METAL_APPEND(state, "loom_inclusive_scan<%s>(", group_op.tag);
      }
      break;
    case LOOM_SPIRV_GROUP_OPERATION_EXCLUSIVE_SCAN:
      if (native_ok && group_op.native_scan) {
        LOOM_METAL_APPEND(state, "simd_prefix_exclusive_%s(",
                          group_op.native_scan);
      } else {
        LOOM_METAL_APPEND(state, "loom_exclusive_scan<%s>(", group_op.tag);
      }
      break;
    case LOOM_SPIRV_GROUP_OPERATION_CLUSTERED_REDUCE:
      LOOM_METAL_APPEND(state, "loom_clustered_reduce<%s>(", group_op.tag);
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported subgroup group operation");
  }
  if (shape.is_bool) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(body, operand));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_metal_append_operand(state, value, group_op.cast));
  }
  const bool native_scan =
      native_ok && group_op.native_scan &&
      (operation == LOOM_SPIRV_GROUP_OPERATION_INCLUSIVE_SCAN ||
       operation == LOOM_SPIRV_GROUP_OPERATION_EXCLUSIVE_SCAN);
  if (operation == LOOM_SPIRV_GROUP_OPERATION_CLUSTERED_REDUCE) {
    LOOM_METAL_APPEND(state, ", ushort(%" PRId64 ")",
                      loom_metal_packet_immediate(packet));
  } else if (!native_scan &&
             (operation == LOOM_SPIRV_GROUP_OPERATION_INCLUSIVE_SCAN ||
              operation == LOOM_SPIRV_GROUP_OPERATION_EXCLUSIVE_SCAN)) {
    LOOM_METAL_APPEND(state, ", ushort(lb.lane)");
    if (operation == LOOM_SPIRV_GROUP_OPERATION_EXCLUSIVE_SCAN) {
      LOOM_METAL_APPEND(state, ", ");
      IREE_RETURN_IF_ERROR(loom_metal_append_identity(
          state, row->opcode,
          shape.is_bool
              ? (loom_metal_shape_t){LOOM_SPIRV_SCALAR_TYPE_U32, 1, false}
              : shape,
          shape.is_bool ? LOOM_METAL_CAST_UNSIGNED : group_op.cast));
    }
  }
  LOOM_METAL_APPEND(state, ")");
  if (shape.is_bool) {
    LOOM_METAL_APPEND(
        state,
        group_op.logical &&
                row->opcode == LOOM_SPIRV_OP_GROUP_NON_UNIFORM_LOGICAL_XOR
            ? " & 1u"
            : " != 0u");
  }
  LOOM_METAL_APPEND(state, ")");
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_group_non_uniform(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  if (payload->group_non_uniform.execution_scope != LOOM_SPIRV_SCOPE_SUBGROUP) {
    return loom_metal_reject(state, packet->op,
                             "subgroup execution scope for group operations");
  }
  if (row->form == LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC) {
    return loom_metal_emit_group_arithmetic(state, packet, row, ops[0]);
  }
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  switch (row->opcode) {
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_ALL:
      LOOM_METAL_APPEND(state, "simd_all(v%u)", ops[0].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_ANY:
      LOOM_METAL_APPEND(state, "simd_any(v%u)", ops[0].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BALLOT:
      LOOM_METAL_APPEND(state, "loom_ballot(v%u)", ops[0].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BROADCAST_FIRST:
      LOOM_METAL_APPEND(state, "loom_broadcast_first(v%u)", ops[0].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT:
      LOOM_METAL_APPEND(
          state, "((v%u[uint(v%u) >> 5] >> (uint(v%u) & 31u)) & 1u) != 0u",
          ops[0].id, ops[1].id, ops[1].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE:
      LOOM_METAL_APPEND(state, "loom_shuffle(v%u, ushort(v%u))", ops[0].id,
                        ops[1].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE_XOR:
      LOOM_METAL_APPEND(state, "loom_shuffle_xor(v%u, ushort(v%u))", ops[0].id,
                        ops[1].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE_UP:
      LOOM_METAL_APPEND(state, "loom_shuffle_up(v%u, ushort(v%u))", ops[0].id,
                        ops[1].id);
      break;
    case LOOM_SPIRV_OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN:
      LOOM_METAL_APPEND(state, "loom_shuffle_down(v%u, ushort(v%u))", ops[0].id,
                        ops[1].id);
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported subgroup opcode");
  }
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_extended_instruction(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[LOOM_SPIRV_PACKET_MAX_OPERAND_COUNT + 1];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_packet_payload_t* payload =
      loom_spirv_packet_row_payload(row);
  if (payload->extended_instruction.component_function != 0 ||
      payload->extended_instruction.instruction_set !=
          LOOM_SPIRV_EXTENDED_INSTRUCTION_SET_GLSL_STD_450) {
    return loom_metal_reject(
        state, packet->op, "a GLSL.std.450 instruction on scalars or vectors");
  }
  const char* function = NULL;
  switch (payload->extended_instruction.instruction) {
    case LOOM_SPIRV_GLSL_STD_450_SIN:
      function = "precise::sin";
      break;
    case LOOM_SPIRV_GLSL_STD_450_COS:
      function = "precise::cos";
      break;
    case LOOM_SPIRV_GLSL_STD_450_EXP:
      function = "exp";
      break;
    case LOOM_SPIRV_GLSL_STD_450_EXP2:
      function = "exp2";
      break;
    case LOOM_SPIRV_GLSL_STD_450_LOG:
      function = "log";
      break;
    case LOOM_SPIRV_GLSL_STD_450_LOG2:
      function = "log2";
      break;
    case LOOM_SPIRV_GLSL_STD_450_SQRT:
      function = "sqrt";
      break;
    case LOOM_SPIRV_GLSL_STD_450_INVERSE_SQRT:
      function = "rsqrt";
      break;
    case LOOM_SPIRV_GLSL_STD_450_FLOOR:
      function = "floor";
      break;
    case LOOM_SPIRV_GLSL_STD_450_CEIL:
      function = "ceil";
      break;
    case LOOM_SPIRV_GLSL_STD_450_TRUNC:
      function = "trunc";
      break;
    case LOOM_SPIRV_GLSL_STD_450_ROUND_EVEN:
      function = "rint";
      break;
    case LOOM_SPIRV_GLSL_STD_450_NMIN:
      function = loom_metal_packet_preserves_f32_subnormals(state, packet)
                     ? "loom_fminnum_exact"
                     : "fmin";
      break;
    case LOOM_SPIRV_GLSL_STD_450_NMAX:
      function = loom_metal_packet_preserves_f32_subnormals(state, packet)
                     ? "loom_fmaxnum_exact"
                     : "fmax";
      break;
    case LOOM_SPIRV_GLSL_STD_450_FIND_UMSB:
      function = NULL;
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported GLSL.std.450 instruction");
  }
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  const loom_metal_shape_t shape = loom_metal_value_shape(type);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  if (function == NULL) {
    // FindUMsb(0) is -1, which 31 - clz(0) produces.
    LOOM_METAL_APPEND(state, "(int");
    IREE_RETURN_IF_ERROR(loom_metal_append_lanes(&state->body, shape.lanes));
    LOOM_METAL_APPEND(state, "(31) - int");
    IREE_RETURN_IF_ERROR(loom_metal_append_lanes(&state->body, shape.lanes));
    LOOM_METAL_APPEND(state, "(clz(");
    IREE_RETURN_IF_ERROR(
        loom_metal_append_operand(state, ops[0], LOOM_METAL_CAST_UNSIGNED));
    LOOM_METAL_APPEND(state, ")))");
    return loom_metal_end_statement(state);
  }
  // bfloat has no MSL math library overloads, and the precise:: functions have
  // no half overloads; compute those in float.
  const bool widen = shape.scalar_type == LOOM_SPIRV_SCALAR_TYPE_BF16 ||
                     (shape.scalar_type == LOOM_SPIRV_SCALAR_TYPE_F16 &&
                      strncmp(function, "precise::", 9) == 0);
  LOOM_METAL_APPEND(state, "(%s(", function);
  for (uint16_t i = 0; i < packet->op->operand_count; ++i) {
    if (i) {
      LOOM_METAL_APPEND(state, ", ");
    }
    if (widen) {
      LOOM_METAL_APPEND(state, "float");
      IREE_RETURN_IF_ERROR(loom_metal_append_lanes(&state->body, shape.lanes));
      LOOM_METAL_APPEND(state, "(v%u)", ops[i].id);
    } else {
      LOOM_METAL_APPEND(state, "v%u", ops[i].id);
    }
  }
  LOOM_METAL_APPEND(state, "))");
  return loom_metal_end_statement(state);
}

//===----------------------------------------------------------------------===//
// Atomics
//===----------------------------------------------------------------------===//

enum {
  LOOM_METAL_ATOMIC_ORDERING_RELAXED = 0,
};

enum {
  LOOM_METAL_ATOMIC_FLOAT_EXCHANGE = 0,
  LOOM_METAL_ATOMIC_FLOAT_ADD = 1,
  LOOM_METAL_ATOMIC_FLOAT_MINIMUM = 2,
  LOOM_METAL_ATOMIC_FLOAT_MAXIMUM = 3,
  LOOM_METAL_ATOMIC_FLOAT_MINNUM = 4,
  LOOM_METAL_ATOMIC_FLOAT_MAXNUM = 5,
};

static const char* loom_metal_atomic_type_name(loom_spirv_scalar_type_t type,
                                               bool force_signed,
                                               bool force_unsigned) {
  switch (type) {
    case LOOM_SPIRV_SCALAR_TYPE_F32:
      return "atomic_float";
    case LOOM_SPIRV_SCALAR_TYPE_S32:
    case LOOM_SPIRV_SCALAR_TYPE_U32:
      if (force_signed) {
        return "atomic_int";
      }
      if (force_unsigned) {
        return "atomic_uint";
      }
      return type == LOOM_SPIRV_SCALAR_TYPE_S32 ? "atomic_int" : "atomic_uint";
    case LOOM_SPIRV_SCALAR_TYPE_S64:
    case LOOM_SPIRV_SCALAR_TYPE_U64:
      return "atomic_ulong";
    default:
      return NULL;
  }
}

static iree_status_t loom_metal_append_atomic_pointer(
    loom_metal_function_state_t* state, loom_spirv_module_value_ref_t pointer,
    const char* atomic_type) {
  LOOM_METAL_APPEND(state, "reinterpret_cast<%s %s*>(v%u)",
                    loom_metal_address_space(pointer.value_type.value_class),
                    atomic_type, pointer.id);
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_atomic_fence(
    loom_metal_function_state_t* state, const loom_spirv_packet_row_t* row,
    loom_spirv_module_value_ref_t pointer, int64_t ordering) {
  if (ordering == LOOM_METAL_ATOMIC_ORDERING_RELAXED) {
    return iree_ok_status();
  }
  const bool threadgroup =
      pointer.value_type.value_class == LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP ||
      pointer.value_type.value_class ==
          LOOM_SPIRV_VALUE_CLASS_PTR_WORKGROUP_ARRAY;
  const uint32_t scope =
      loom_spirv_packet_row_payload(row)->atomic.memory_scope;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(
      state, "atomic_thread_fence(%s, memory_order_seq_cst, %s);\n",
      threadgroup ? "mem_flags::mem_threadgroup" : "mem_flags::mem_device",
      scope == LOOM_SPIRV_SCOPE_WORKGROUP || scope == LOOM_SPIRV_SCOPE_SUBGROUP
          ? "thread_scope_threadgroup"
          : "thread_scope_device");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_float_cas_loop(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row,
    const loom_spirv_module_value_ref_t* ops, const char* combine,
    bool has_result);

static iree_status_t loom_metal_emit_atomic(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const int64_t ordering = loom_metal_packet_immediate(packet);
  const loom_spirv_scalar_type_t scalar = ops[1].value_type.scalar_type;
  const char* function = NULL;
  bool force_signed = false;
  bool force_unsigned = false;
  switch (row->opcode) {
    case LOOM_SPIRV_OP_ATOMIC_I_ADD:
    case LOOM_SPIRV_OP_ATOMIC_F_ADD_EXT:
      function = "atomic_fetch_add_explicit";
      break;
    case LOOM_SPIRV_OP_ATOMIC_I_SUB:
      function = "atomic_fetch_sub_explicit";
      break;
    case LOOM_SPIRV_OP_ATOMIC_AND:
      function = "atomic_fetch_and_explicit";
      break;
    case LOOM_SPIRV_OP_ATOMIC_OR:
      function = "atomic_fetch_or_explicit";
      break;
    case LOOM_SPIRV_OP_ATOMIC_XOR:
      function = "atomic_fetch_xor_explicit";
      break;
    case LOOM_SPIRV_OP_ATOMIC_S_MAX:
      function = "atomic_fetch_max_explicit";
      force_signed = true;
      break;
    case LOOM_SPIRV_OP_ATOMIC_S_MIN:
      function = "atomic_fetch_min_explicit";
      force_signed = true;
      break;
    case LOOM_SPIRV_OP_ATOMIC_U_MAX:
      function = "atomic_fetch_max_explicit";
      force_unsigned = true;
      break;
    case LOOM_SPIRV_OP_ATOMIC_U_MIN:
      function = "atomic_fetch_min_explicit";
      force_unsigned = true;
      break;
    case LOOM_SPIRV_OP_ATOMIC_EXCHANGE:
      function = "atomic_exchange_explicit";
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported atomic SPIR-V opcode");
  }
  if (row->opcode == LOOM_SPIRV_OP_ATOMIC_F_ADD_EXT &&
      scalar == LOOM_SPIRV_SCALAR_TYPE_F32 &&
      ops[0].value_type.value_class !=
          LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER) {
    // MSL provides atomic_float addition only in device memory.
    return loom_metal_emit_float_cas_loop(
        state, packet, row, ops, "loom_fadd",
        row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN);
  }
  const char* atomic_type =
      loom_metal_atomic_type_name(scalar, force_signed, force_unsigned);
  if (atomic_type == NULL || (loom_metal_scalar_bit_width(scalar) == 64 &&
                              row->opcode != LOOM_SPIRV_OP_ATOMIC_U_MAX &&
                              row->opcode != LOOM_SPIRV_OP_ATOMIC_U_MIN)) {
    return loom_metal_reject(
        state, packet->op,
        "32-bit atomics (64-bit atomics support only unsigned min/max)");
  }
  const char* value_type = strcmp(atomic_type, "atomic_int") == 0     ? "int"
                           : strcmp(atomic_type, "atomic_uint") == 0  ? "uint"
                           : strcmp(atomic_type, "atomic_float") == 0 ? "float"
                                                                      : "ulong";
  IREE_RETURN_IF_ERROR(
      loom_metal_emit_atomic_fence(state, row, ops[0], ordering));
  const bool has_result =
      row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN;
  if (has_result) {
    const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
    IREE_RETURN_IF_ERROR(loom_metal_begin_value(
        state, loom_metal_packet_result(packet), type, NULL));
    IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
    LOOM_METAL_APPEND(state, "(");
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  }
  if (strcmp(atomic_type, "atomic_ulong") == 0) {
    // Apple GPUs expose 64-bit atomic min/max without a fetched result.
    if (has_result) {
      return loom_metal_reject(state, packet->op,
                               "64-bit atomic min/max without a result");
    }
    LOOM_METAL_APPEND(state, "%s(",
                      row->opcode == LOOM_SPIRV_OP_ATOMIC_U_MAX
                          ? "atomic_max_explicit"
                          : "atomic_min_explicit");
  } else {
    LOOM_METAL_APPEND(state, "%s(", function);
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_append_atomic_pointer(state, ops[0], atomic_type));
  LOOM_METAL_APPEND(state, ", %s(v%u), memory_order_relaxed)", value_type,
                    ops[1].id);
  if (has_result) {
    LOOM_METAL_APPEND(state, ")");
  }
  IREE_RETURN_IF_ERROR(loom_metal_end_statement(state));
  return loom_metal_emit_atomic_fence(state, row, ops[0], ordering);
}

// Emits a strong compare-exchange on |integer_type| words returning the
// observed value in a fresh variable.
static iree_status_t loom_metal_emit_compare_exchange_loop(
    loom_metal_function_state_t* state, loom_spirv_module_value_ref_t pointer,
    const char* integer_type, const char* replacement, const char* expected,
    uint32_t* out_observed) {
  const char* atomic_type =
      strcmp(integer_type, "int") == 0 ? "atomic_int" : "atomic_uint";
  const uint32_t observed = loom_metal_new_variable(state);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "%s v%u = %s;\n", integer_type, observed, expected);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "while (!atomic_compare_exchange_weak_explicit(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_atomic_pointer(state, pointer, atomic_type));
  LOOM_METAL_APPEND(state,
                    ", &v%u, %s, memory_order_relaxed, memory_order_relaxed) "
                    "&& v%u == %s) {}\n",
                    observed, replacement, observed, expected);
  *out_observed = observed;
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_atomic_compare_exchange(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row, bool is_float) {
  loom_spirv_module_value_ref_t ops[3];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_scalar_type_t scalar = ops[1].value_type.scalar_type;
  if (loom_metal_scalar_bit_width(scalar) != 32) {
    return loom_metal_reject(state, packet->op, "32-bit compare-exchange");
  }
  const char* integer_type =
      scalar == LOOM_SPIRV_SCALAR_TYPE_S32 ? "int" : "uint";
  char replacement[48];
  char expected[48];
  if (is_float) {
    snprintf(replacement, sizeof(replacement), "as_type<uint>(v%u)", ops[1].id);
    snprintf(expected, sizeof(expected), "as_type<uint>(v%u)", ops[2].id);
    integer_type = "uint";
  } else {
    snprintf(replacement, sizeof(replacement), "%s(v%u)", integer_type,
             ops[1].id);
    snprintf(expected, sizeof(expected), "%s(v%u)", integer_type, ops[2].id);
  }
  uint32_t observed = 0;
  IREE_RETURN_IF_ERROR(loom_metal_emit_compare_exchange_loop(
      state, ops[0], integer_type, replacement, expected, &observed));
  if (row->result_type_ref == LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN) {
    return iree_ok_status();
  }
  const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_metal_packet_result(packet), type, NULL));
  LOOM_METAL_APPEND(state, "as_type<");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, ">(v%u)", observed);
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_atomic_float_bitcast(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  if (row->opcode != LOOM_SPIRV_OP_ATOMIC_EXCHANGE ||
      loom_metal_scalar_bit_width(ops[1].value_type.scalar_type) != 32) {
    return loom_metal_reject(state, packet->op,
                             "a 32-bit floating-point atomic exchange");
  }
  const bool has_result =
      row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN;
  if (has_result) {
    const loom_spirv_value_type_t type = loom_spirv_packet_row_result_type(row);
    IREE_RETURN_IF_ERROR(loom_metal_begin_value(
        state, loom_metal_packet_result(packet), type, NULL));
    LOOM_METAL_APPEND(state, "as_type<");
    IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
    LOOM_METAL_APPEND(state, ">(");
  } else {
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  }
  LOOM_METAL_APPEND(state, "atomic_exchange_explicit(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_atomic_pointer(state, ops[0], "atomic_uint"));
  LOOM_METAL_APPEND(state, ", as_type<uint>(v%u), memory_order_relaxed)",
                    ops[1].id);
  if (has_result) {
    LOOM_METAL_APPEND(state, ")");
  }
  return loom_metal_end_statement(state);
}

// Emits a 32-bit float read-modify-write as a compare-exchange loop on the
// word's bits. |combine| names `T f(T observed, T operand)`, or NULL for an
// exchange.
static iree_status_t loom_metal_emit_float_cas_loop(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row,
    const loom_spirv_module_value_ref_t* ops, const char* combine,
    bool has_result) {
  const uint32_t observed = loom_metal_new_variable(state);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "uint v%u = atomic_load_explicit(", observed);
  IREE_RETURN_IF_ERROR(
      loom_metal_append_atomic_pointer(state, ops[0], "atomic_uint"));
  LOOM_METAL_APPEND(state, ", memory_order_relaxed);\n");
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  if (combine == NULL) {
    LOOM_METAL_APPEND(state, "while (!atomic_compare_exchange_weak_explicit(");
    IREE_RETURN_IF_ERROR(
        loom_metal_append_atomic_pointer(state, ops[0], "atomic_uint"));
    LOOM_METAL_APPEND(state,
                      ", &v%u, as_type<uint>(v%u), memory_order_relaxed, "
                      "memory_order_relaxed)) {}\n",
                      observed, ops[1].id);
  } else {
    LOOM_METAL_APPEND(state, "while (!atomic_compare_exchange_weak_explicit(");
    IREE_RETURN_IF_ERROR(
        loom_metal_append_atomic_pointer(state, ops[0], "atomic_uint"));
    LOOM_METAL_APPEND(state,
                      ", &v%u, as_type<uint>(%s(as_type<float>(v%u), v%u)), "
                      "memory_order_relaxed, memory_order_relaxed)) {}\n",
                      observed, combine, observed, ops[1].id);
  }
  if (!has_result) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_begin_value(state, loom_metal_packet_result(packet),
                             loom_spirv_packet_row_result_type(row), NULL));
  LOOM_METAL_APPEND(state, "as_type<float>(v%u)", observed);
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_atomic_float_cas(
    loom_metal_function_state_t* state,
    const loom_low_descriptor_packet_t* packet,
    const loom_spirv_packet_row_t* row) {
  loom_spirv_module_value_ref_t ops[2];
  loom_metal_load_operands(state, packet->op, ops);
  const loom_spirv_scalar_type_t scalar = ops[1].value_type.scalar_type;
  const uint8_t operation =
      loom_spirv_packet_row_payload(row)->atomic.float_operation;
  if (scalar != LOOM_SPIRV_SCALAR_TYPE_F32) {
    return loom_metal_reject(state, packet->op,
                             "32-bit floating-point atomic read-modify-write");
  }
  const bool has_result =
      row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN;
  const bool device_memory = ops[0].value_type.value_class ==
                             LOOM_SPIRV_VALUE_CLASS_PTR_PHYSICAL_STORAGE_BUFFER;
  const bool preserve_subnormals =
      loom_metal_packet_preserves_f32_subnormals(state, packet);
  if (operation == LOOM_METAL_ATOMIC_FLOAT_ADD &&
      (!device_memory || preserve_subnormals)) {
    // MSL provides atomic_float addition only in device memory, and that
    // addition flushes subnormals.
    return loom_metal_emit_float_cas_loop(
        state, packet, row, ops,
        preserve_subnormals ? "loom_fadd_exact" : "loom_fadd", has_result);
  }
  if (operation == LOOM_METAL_ATOMIC_FLOAT_ADD) {
    if (has_result) {
      IREE_RETURN_IF_ERROR(
          loom_metal_begin_value(state, loom_metal_packet_result(packet),
                                 loom_spirv_packet_row_result_type(row), NULL));
    } else {
      IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    }
    LOOM_METAL_APPEND(state, "atomic_fetch_add_explicit(");
    IREE_RETURN_IF_ERROR(
        loom_metal_append_atomic_pointer(state, ops[0], "atomic_float"));
    LOOM_METAL_APPEND(state, ", v%u, memory_order_relaxed)", ops[1].id);
    return loom_metal_end_statement(state);
  }
  const char* combine = NULL;
  switch (operation) {
    case LOOM_METAL_ATOMIC_FLOAT_EXCHANGE:
      combine = NULL;
      break;
    case LOOM_METAL_ATOMIC_FLOAT_MINIMUM:
      combine = "loom_fminimum";
      break;
    case LOOM_METAL_ATOMIC_FLOAT_MAXIMUM:
      combine = "loom_fmaximum";
      break;
    case LOOM_METAL_ATOMIC_FLOAT_MINNUM:
      combine = "fmin";
      break;
    case LOOM_METAL_ATOMIC_FLOAT_MAXNUM:
      combine = "fmax";
      break;
    default:
      return loom_metal_reject(state, packet->op,
                               "a supported floating-point atomic operation");
  }
  return loom_metal_emit_float_cas_loop(state, packet, row, ops, combine,
                                        has_result);
}

static iree_status_t loom_metal_emit_packet(
    loom_metal_function_state_t* state, const loom_op_t* op,
    const loom_low_descriptor_packet_t* packet) {
  const loom_spirv_packet_row_t* row =
      loom_spirv_packet_row_for_descriptor_ordinal(packet->descriptor_ordinal);
  if (row == NULL) {
    return loom_metal_reject(state, op, "a SPIR-V packet row");
  }
  if (row->result_type_ref != LOOM_SPIRV_PACKET_VALUE_TYPE_REF_UNKNOWN &&
      !loom_metal_value_type_supported(
          loom_spirv_packet_row_result_type(row))) {
    return loom_metal_reject(
        state, op, "scalar, vector, or pointer values without float64");
  }
  switch (row->form) {
    case LOOM_SPIRV_PACKET_FORM_SCALAR_CONSTANT:
      return loom_metal_emit_scalar_constant(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_BOOLEAN_CONSTANT:
      return loom_metal_emit_boolean_constant(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_BINARY_LHS_TYPE:
      return loom_metal_emit_binary_lhs_type(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_UNARY_TYPED:
      return loom_metal_emit_unary_typed(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_CONSTRUCT:
    case LOOM_SPIRV_PACKET_FORM_TYPED:
    case LOOM_SPIRV_PACKET_FORM_TYPED_LITERAL:
      return loom_metal_emit_typed(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_EXTRACT:
      return loom_metal_emit_composite_extract(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPOSITE_INSERT:
      return loom_metal_emit_composite_insert(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_VECTOR_SHUFFLE:
      return loom_metal_emit_vector_shuffle(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_LOAD_BUILTIN:
      return loom_metal_emit_load_builtin(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_INTEGER_MUL_ADD:
      return loom_metal_emit_integer_mul_add(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COMPARE_SAME_TYPE:
      return loom_metal_emit_compare(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_SELECT:
      return loom_metal_emit_select(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_PHYSICAL_STORAGE_BUFFER_BYTE_OFFSET:
      return loom_metal_emit_storage_buffer_byte_offset(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ACCESS_CHAIN:
      return loom_metal_emit_access_chain(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_LOAD_ALIGNED:
      return loom_metal_emit_load(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_STORE_ALIGNED:
      return loom_metal_emit_store(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_CONTROL_BARRIER:
      return loom_metal_emit_control_barrier(state, op, row);
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_UNARY:
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_ARITHMETIC:
    case LOOM_SPIRV_PACKET_FORM_GROUP_NON_UNIFORM_BINARY:
      return loom_metal_emit_group_non_uniform(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC:
      return loom_metal_emit_atomic(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_COMPARE_EXCHANGE:
      return loom_metal_emit_atomic_compare_exchange(state, packet, row,
                                                     /*is_float=*/false);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_COMPARE_EXCHANGE:
      return loom_metal_emit_atomic_compare_exchange(state, packet, row,
                                                     /*is_float=*/true);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_BITCAST:
      return loom_metal_emit_atomic_float_bitcast(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_ATOMIC_FLOAT_CAS:
      return loom_metal_emit_atomic_float_cas(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_EXTENDED_INSTRUCTION:
      return loom_metal_emit_extended_instruction(state, packet, row);
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_LOAD:
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_STORE:
    case LOOM_SPIRV_PACKET_FORM_COOPERATIVE_MATRIX_MUL_ADD:
      return loom_metal_reject(state, op,
                               "cooperative matrices lowered to SIMD-group "
                               "matrices (not yet supported)");
    case LOOM_SPIRV_PACKET_FORM_UNSUPPORTED:
      break;
  }
  return loom_metal_reject(state, op, "a supported SPIR-V packet form");
}

//===----------------------------------------------------------------------===//
// Storage
//===----------------------------------------------------------------------===//

static iree_status_t loom_metal_storage_reserve(
    loom_metal_function_state_t* state, const loom_op_t* op) {
  if (state->storage_count == state->storage_capacity) {
    const iree_host_size_t capacity =
        state->storage_capacity ? state->storage_capacity * 2 : 8;
    loom_metal_storage_binding_t* storage = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(state->module_state->arena,
                                                   capacity, sizeof(*storage),
                                                   (void**)&storage));
    if (state->storage_count) {
      memcpy(storage, state->storage, state->storage_count * sizeof(*storage));
    }
    state->storage = storage;
    state->storage_capacity = capacity;
  }
  state->storage[state->storage_count++] = (loom_metal_storage_binding_t){
      .storage_value_id = loom_low_storage_reserve_storage(op),
      .variable = UINT32_MAX,
  };
  return iree_ok_status();
}

static iree_status_t loom_metal_storage_address(
    loom_metal_function_state_t* state, const loom_op_t* op) {
  const loom_value_id_t storage_value_id = loom_low_storage_address_storage(op);
  loom_metal_storage_binding_t* binding = NULL;
  for (iree_host_size_t i = 0; i < state->storage_count; ++i) {
    if (state->storage[i].storage_value_id == storage_value_id) {
      binding = &state->storage[i];
      break;
    }
  }
  if (binding == NULL || loom_low_storage_address_offset(op) != 0) {
    return loom_metal_reject(state, op,
                             "a zero-offset address of a local reservation");
  }
  const loom_value_t* storage_value =
      loom_module_value(state->module, storage_value_id);
  const loom_op_t* reserve_op = loom_value_def_op(storage_value);
  loom_spirv_value_type_t type = {0};
  if (!loom_metal_low_value_type(state, loom_low_storage_address_result(op),
                                 &type) ||
      !loom_metal_value_type_supported(type)) {
    return loom_metal_reject(state, op, "a typed workgroup or function array");
  }
  const loom_storage_space_t space = loom_type_storage_space(
      loom_module_value_type(state->module, storage_value_id));
  const bool workgroup = space == LOOM_STORAGE_SPACE_WORKGROUP;
  if (!workgroup && space != LOOM_STORAGE_SPACE_PRIVATE) {
    return loom_metal_reject(state, op, "workgroup or private storage");
  }
  if (workgroup && !state->plan->is_entry) {
    return loom_metal_reject(state, op,
                             "workgroup storage reserved by a kernel entry");
  }
  if (binding->variable == UINT32_MAX) {
    binding->variable = loom_metal_new_variable(state);
    const uint64_t byte_length =
        (uint64_t)loom_low_storage_reserve_byte_length(reserve_op);
    uint64_t alignment =
        (uint64_t)loom_low_storage_reserve_byte_alignment(reserve_op);
    const uint32_t element_bytes =
        loom_metal_scalar_bit_width(type.scalar_type) / 8 *
        loom_metal_pointee_lanes(type);
    if (alignment < element_bytes) {
      alignment = element_bytes;
    }
    if (alignment > 16) {
      alignment = 16;
    }
    const uint64_t count =
        element_bytes ? (byte_length + element_bytes - 1) / element_bytes : 1;
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        &state->prologue, "  alignas(%" PRIu64 ") %s ", alignment,
        workgroup ? "threadgroup" : "thread"));
    IREE_RETURN_IF_ERROR(loom_metal_append_pointee(&state->prologue, type));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        &state->prologue, " s%u[%" PRIu64 "];\n", binding->variable,
        count ? count : 1));
  }
  IREE_RETURN_IF_ERROR(loom_metal_begin_value(
      state, loom_low_storage_address_result(op), type, NULL));
  LOOM_METAL_APPEND(state, "reinterpret_cast<");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, type));
  LOOM_METAL_APPEND(state, ">(s%u)", binding->variable);
  return loom_metal_end_statement(state);
}

//===----------------------------------------------------------------------===//
// Functions and control flow
//===----------------------------------------------------------------------===//

static iree_string_view_t loom_metal_string_or_empty(
    const loom_module_t* module, loom_string_id_t string_id) {
  if (string_id == LOOM_STRING_ID_INVALID ||
      string_id >= module->strings.count) {
    return iree_string_view_empty();
  }
  return loom_string_table_get(&module->strings, string_id);
}

static iree_string_view_t loom_metal_symbol_name(const loom_module_t* module,
                                                 loom_symbol_ref_t ref) {
  if (!loom_symbol_ref_is_valid(ref) || ref.module_id != 0 ||
      ref.symbol_id >= module->symbols.count) {
    return IREE_SV("unnamed");
  }
  return loom_metal_string_or_empty(
      module, module->symbols.entries[ref.symbol_id].name_id);
}

static iree_string_view_t loom_metal_export_name(
    const loom_module_t* module, const loom_spirv_function_plan_t* plan) {
  const iree_string_view_t export_symbol =
      loom_spirv_function_plan_target_bundle(plan)->export_plan->export_symbol;
  if (!iree_string_view_is_empty(export_symbol)) {
    return export_symbol;
  }
  return loom_metal_symbol_name(module,
                                loom_low_function_callee(plan->function_op));
}

static bool loom_metal_is_identifier(iree_string_view_t name) {
  if (name.size == 0) {
    return false;
  }
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const char c = name.data[i];
    const bool alpha =
        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    const bool digit = c >= '0' && c <= '9';
    if (!alpha && !(digit && i != 0)) {
      return false;
    }
  }
  return true;
}

// Appends the C identifier of an internal function.
static iree_status_t loom_metal_append_internal_name(
    iree_string_builder_t* builder, const loom_module_t* module,
    loom_symbol_ref_t ref) {
  const iree_string_view_t name = loom_metal_symbol_name(module, ref);
  char sanitized[49];
  iree_host_size_t length = 0;
  for (; length < name.size && length + 1 < sizeof(sanitized); ++length) {
    const char c = name.data[length];
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '_';
    sanitized[length] = keep ? c : '_';
  }
  return iree_string_builder_append_format(builder, "loom_f%u_%.*s",
                                           (unsigned)ref.symbol_id, (int)length,
                                           sanitized);
}

static iree_status_t loom_metal_emit_op(loom_metal_function_state_t* state,
                                        const loom_op_t* op);

static iree_status_t loom_metal_emit_region(loom_metal_function_state_t* state,
                                            const loom_region_t* region,
                                            const loom_op_t** out_terminator) {
  *out_terminator = NULL;
  const loom_block_t* block = loom_region_const_entry_block(region);
  if (block == NULL) {
    return iree_ok_status();
  }
  for (const loom_op_t* op = block->first_op; op != NULL; op = op->next_op) {
    if (loom_low_scf_yield_isa(op) || loom_low_scf_condition_isa(op)) {
      *out_terminator = op;
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(loom_metal_emit_op(state, op));
    if (!state->module_state->accepted) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

// Assigns |values| to |variables| through temporaries so that values that
// read other targets observe their previous contents.
static iree_status_t loom_metal_emit_parallel_assign(
    loom_metal_function_state_t* state, const uint32_t* variables,
    loom_value_slice_t values) {
  if (values.count == 0) {
    return iree_ok_status();
  }
  uint32_t first_temp = state->next_variable;
  for (uint16_t i = 0; i < values.count; ++i) {
    const loom_spirv_module_value_ref_t ref =
        loom_metal_lookup(state, values.values[i]);
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    IREE_RETURN_IF_ERROR(
        loom_metal_append_variable_type(&state->body, ref.value_type));
    LOOM_METAL_APPEND(state, " v%u = v%u;\n", loom_metal_new_variable(state),
                      ref.id);
  }
  for (uint16_t i = 0; i < values.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    LOOM_METAL_APPEND(state, "v%u = v%u;\n", variables[i], first_temp + i);
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_declare_results(
    loom_metal_function_state_t* state, loom_value_slice_t results,
    uint32_t** out_variables) {
  *out_variables = NULL;
  if (results.count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->module_state->arena, results.count, sizeof(**out_variables),
      (void**)out_variables));
  for (uint16_t i = 0; i < results.count; ++i) {
    loom_spirv_value_type_t type = {0};
    if (!loom_metal_low_value_type(state, results.values[i], &type)) {
      return loom_metal_reject(state, NULL, "register-typed region results");
    }
    IREE_RETURN_IF_ERROR(loom_metal_declare_value(state, results.values[i],
                                                  type, &(*out_variables)[i]));
  }
  return iree_ok_status();
}

// Opens every loop body. Apple's GPU compiler otherwise miscompiles some
// loops: a load from storage stored by an earlier iteration through a device
// pointer can read a stale value, and while loops carrying a 64-bit offset
// produce wrong results. A thread-scope fence that orders no memory blocks
// those transformations.
static iree_status_t loom_metal_emit_loop_fence(
    loom_metal_function_state_t* state) {
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state,
                    "atomic_thread_fence(mem_flags::mem_none, "
                    "memory_order_relaxed, thread_scope_thread);\n");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_scf_if(loom_metal_function_state_t* state,
                                            const loom_op_t* op) {
  const loom_spirv_module_value_ref_t condition =
      loom_metal_lookup(state, loom_low_scf_if_condition(op));
  const loom_value_slice_t results = loom_low_scf_if_results(op);
  uint32_t* variables = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_declare_results(state, results, &variables));
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "if (v%u) {\n", condition.id);
  ++state->indent;
  const loom_op_t* terminator = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_emit_region(
      state, loom_low_scf_if_then_region(op), &terminator));
  if (results.count && terminator) {
    IREE_RETURN_IF_ERROR(loom_metal_emit_parallel_assign(
        state, variables, loom_low_scf_yield_values(terminator)));
  }
  --state->indent;
  const loom_region_t* else_region = loom_low_scf_if_else_region(op);
  if (else_region != NULL) {
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    LOOM_METAL_APPEND(state, "} else {\n");
    ++state->indent;
    IREE_RETURN_IF_ERROR(
        loom_metal_emit_region(state, else_region, &terminator));
    if (results.count && terminator) {
      IREE_RETURN_IF_ERROR(loom_metal_emit_parallel_assign(
          state, variables, loom_low_scf_yield_values(terminator)));
    }
    --state->indent;
  }
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "}\n");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_scf_for(loom_metal_function_state_t* state,
                                             const loom_op_t* op) {
  const loom_spirv_module_value_ref_t lower =
      loom_metal_lookup(state, loom_low_scf_for_lower_bound(op));
  const loom_spirv_module_value_ref_t upper =
      loom_metal_lookup(state, loom_low_scf_for_upper_bound(op));
  const loom_spirv_module_value_ref_t step =
      loom_metal_lookup(state, loom_low_scf_for_step(op));
  const bool is_unsigned =
      loom_low_scf_for_signedness(op) == LOOM_LOW_SCF_FOR_SIGNEDNESS_UNSIGNED;
  const loom_region_t* body = loom_low_scf_for_body(op);
  const loom_block_t* body_block = loom_region_const_entry_block(body);
  const loom_value_slice_t iter_args = loom_low_scf_for_iter_args(op);
  const loom_value_slice_t results = loom_low_scf_for_results(op);

  // Loop-carried variables, also naming the results.
  uint32_t* carried = NULL;
  if (iter_args.count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->module_state->arena, iter_args.count,
                                  sizeof(*carried), (void**)&carried));
  }
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    const loom_spirv_module_value_ref_t initial =
        loom_metal_lookup(state, iter_args.values[i]);
    carried[i] = loom_metal_new_variable(state);
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    IREE_RETURN_IF_ERROR(
        loom_metal_append_variable_type(&state->body, initial.value_type));
    LOOM_METAL_APPEND(state, " v%u = v%u;\n", carried[i], initial.id);
    loom_metal_define(state, results.values[i], initial.value_type, carried[i]);
    loom_metal_define(state, loom_block_arg_id(body_block, i + 1),
                      initial.value_type, carried[i]);
  }

  const loom_metal_shape_t iv_shape = loom_metal_value_shape(lower.value_type);
  const loom_metal_cast_t compare_cast =
      is_unsigned ? LOOM_METAL_CAST_UNSIGNED : LOOM_METAL_CAST_SIGNED;
  const uint32_t threshold = loom_metal_new_variable(state);
  const uint32_t iv = loom_metal_new_variable(state);
  loom_metal_define(state, loom_block_arg_id(body_block, 0), lower.value_type,
                    iv);

  // if (lb < ub) {
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "if (");
  IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, lower, compare_cast));
  LOOM_METAL_APPEND(state, " < ");
  IREE_RETURN_IF_ERROR(loom_metal_append_operand(state, upper, compare_cast));
  LOOM_METAL_APPEND(state, ") {\n");
  ++state->indent;
  // In a nonempty domain unsigned(ub - lb) is the exact distance; another
  // iteration exists exactly when iv < (step < distance ? ub - step : lb).
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, lower.value_type));
  LOOM_METAL_APPEND(state, " v%u = (", threshold);
  IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(&state->body, iv_shape,
                                                   LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, "(v%u) < ", step.id);
  IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(&state->body, iv_shape,
                                                   LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, "(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, upper, LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, " - ");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, lower, LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, ")) ? ");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, lower.value_type));
  LOOM_METAL_APPEND(state, "(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, upper, LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, " - ");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, step, LOOM_METAL_CAST_UNSIGNED));
  LOOM_METAL_APPEND(state, ") : v%u;\n", lower.id);
  // for (iv = lb;; iv += step) {
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "for (");
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, lower.value_type));
  LOOM_METAL_APPEND(state, " v%u = v%u;; v%u = ", iv, lower.id, iv);
  IREE_RETURN_IF_ERROR(loom_metal_append_type(&state->body, lower.value_type));
  LOOM_METAL_APPEND(state, "(");
  IREE_RETURN_IF_ERROR(loom_metal_append_cast_type(&state->body, iv_shape,
                                                   LOOM_METAL_CAST_WIDE));
  LOOM_METAL_APPEND(state, "(v%u) + ", iv);
  IREE_RETURN_IF_ERROR(
      loom_metal_append_operand(state, step, LOOM_METAL_CAST_WIDE));
  LOOM_METAL_APPEND(state, ")) {\n");
  ++state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_emit_loop_fence(state));
  const loom_op_t* terminator = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_emit_region(state, body, &terminator));
  if (iter_args.count && terminator) {
    IREE_RETURN_IF_ERROR(loom_metal_emit_parallel_assign(
        state, carried, loom_low_scf_yield_values(terminator)));
  }
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "if (!(");
  IREE_RETURN_IF_ERROR(
      loom_metal_append_cast_type(&state->body, iv_shape, compare_cast));
  LOOM_METAL_APPEND(state, "(v%u) < ", iv);
  IREE_RETURN_IF_ERROR(
      loom_metal_append_cast_type(&state->body, iv_shape, compare_cast));
  LOOM_METAL_APPEND(state, "(v%u))) break;\n", threshold);
  --state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "}\n");
  --state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "}\n");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_scf_while(
    loom_metal_function_state_t* state, const loom_op_t* op) {
  const loom_region_t* before = loom_low_scf_while_before(op);
  const loom_region_t* after = loom_low_scf_while_after(op);
  const loom_block_t* before_block = loom_region_const_entry_block(before);
  const loom_block_t* after_block = loom_region_const_entry_block(after);
  const loom_value_slice_t iter_args = loom_low_scf_while_iter_args(op);
  const loom_value_slice_t results = loom_low_scf_while_results(op);

  uint32_t* carried = NULL;
  if (iter_args.count) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(state->module_state->arena, iter_args.count,
                                  sizeof(*carried), (void**)&carried));
  }
  for (uint16_t i = 0; i < iter_args.count; ++i) {
    const loom_spirv_module_value_ref_t initial =
        loom_metal_lookup(state, iter_args.values[i]);
    carried[i] = loom_metal_new_variable(state);
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    IREE_RETURN_IF_ERROR(
        loom_metal_append_variable_type(&state->body, initial.value_type));
    LOOM_METAL_APPEND(state, " v%u = v%u;\n", carried[i], initial.id);
    loom_metal_define(state, loom_block_arg_id(before_block, i),
                      initial.value_type, carried[i]);
  }
  uint32_t* forwarded = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_declare_results(state, results, &forwarded));
  for (uint16_t i = 0; i < results.count; ++i) {
    const loom_spirv_module_value_ref_t ref =
        loom_metal_lookup(state, results.values[i]);
    loom_metal_define(state, loom_block_arg_id(after_block, i), ref.value_type,
                      forwarded[i]);
  }
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "while (true) {\n");
  ++state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_emit_loop_fence(state));
  const loom_op_t* condition_op = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_emit_region(state, before, &condition_op));
  if (condition_op == NULL || !loom_low_scf_condition_isa(condition_op)) {
    return loom_metal_reject(state, op, "a low.scf.condition terminator");
  }
  IREE_RETURN_IF_ERROR(loom_metal_emit_parallel_assign(
      state, forwarded, loom_low_scf_condition_forwarded(condition_op)));
  const loom_spirv_module_value_ref_t condition =
      loom_metal_lookup(state, loom_low_scf_condition_condition(condition_op));
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "if (!v%u) break;\n", condition.id);
  const loom_op_t* yield_op = NULL;
  IREE_RETURN_IF_ERROR(loom_metal_emit_region(state, after, &yield_op));
  if (iter_args.count && yield_op) {
    IREE_RETURN_IF_ERROR(loom_metal_emit_parallel_assign(
        state, carried, loom_low_scf_yield_values(yield_op)));
  }
  --state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "}\n");
  return iree_ok_status();
}

static const loom_spirv_function_plan_t* loom_metal_lookup_function(
    loom_metal_function_state_t* state, loom_symbol_ref_t ref) {
  const loom_spirv_program_plan_t* program = state->module_state->program;
  if (!loom_symbol_ref_is_valid(ref) || ref.module_id != 0 ||
      ref.symbol_id >= program->symbol_count) {
    return NULL;
  }
  const uint32_t index = program->function_indices_by_symbol[ref.symbol_id];
  if (index == LOOM_SPIRV_PROGRAM_FUNCTION_INDEX_NONE) {
    return NULL;
  }
  return &program->functions[index];
}

static iree_status_t loom_metal_emit_call(loom_metal_function_state_t* state,
                                          const loom_op_t* op) {
  const loom_symbol_ref_t callee_ref = loom_low_func_call_callee(op);
  const loom_spirv_function_plan_t* callee =
      loom_metal_lookup_function(state, callee_ref);
  if (callee == NULL || callee->is_entry) {
    return loom_metal_reject(state, op, "calls to internal functions");
  }
  const loom_value_slice_t arguments = loom_low_func_call_operands(op);
  const loom_value_slice_t results = loom_low_func_call_results(op);
  uint32_t aggregate = 0;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  if (results.count == 1) {
    const uint32_t variable = loom_metal_new_variable(state);
    IREE_RETURN_IF_ERROR(
        loom_metal_append_type(&state->body, callee->result_types[0]));
    LOOM_METAL_APPEND(state, " v%u = ", variable);
    loom_metal_define(state, results.values[0], callee->result_types[0],
                      variable);
  } else if (results.count > 1) {
    aggregate = loom_metal_new_variable(state);
    IREE_RETURN_IF_ERROR(loom_metal_append_internal_name(
        &state->body, state->module, callee_ref));
    LOOM_METAL_APPEND(state, "_result v%u = ", aggregate);
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_append_internal_name(&state->body, state->module, callee_ref));
  LOOM_METAL_APPEND(state, "(lb");
  for (uint16_t i = 0; i < arguments.count; ++i) {
    LOOM_METAL_APPEND(state, ", v%u",
                      loom_metal_lookup(state, arguments.values[i]).id);
  }
  LOOM_METAL_APPEND(state, ");\n");
  for (uint16_t i = 0; results.count > 1 && i < results.count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_begin_value(state, results.values[i],
                                                callee->result_types[i], NULL));
    LOOM_METAL_APPEND(state, "v%u.r%u", aggregate, (unsigned)i);
    IREE_RETURN_IF_ERROR(loom_metal_end_statement(state));
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_return(loom_metal_function_state_t* state,
                                            const loom_op_t* op) {
  const loom_value_slice_t values = loom_low_return_values(op);
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  if (state->plan->is_entry || values.count == 0) {
    LOOM_METAL_APPEND(state, "return;\n");
    return iree_ok_status();
  }
  if (values.count == 1) {
    LOOM_METAL_APPEND(state, "return v%u;\n",
                      loom_metal_lookup(state, values.values[0]).id);
    return iree_ok_status();
  }
  LOOM_METAL_APPEND(state, "return ");
  IREE_RETURN_IF_ERROR(loom_metal_append_internal_name(
      &state->body, state->module,
      loom_low_function_callee(state->function_op)));
  LOOM_METAL_APPEND(state, "_result{");
  for (uint16_t i = 0; i < values.count; ++i) {
    LOOM_METAL_APPEND(state, "%sv%u", i ? ", " : "",
                      loom_metal_lookup(state, values.values[i]).id);
  }
  LOOM_METAL_APPEND(state, "};\n");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_func_exit(
    loom_metal_function_state_t* state, const loom_op_t* op) {
  const loom_spirv_module_value_ref_t condition =
      loom_metal_lookup(state, loom_low_func_exit_condition(op));
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "if (v%u) {\n", condition.id);
  ++state->indent;
  const loom_block_t* block =
      loom_region_const_entry_block(loom_low_func_exit_body(op));
  for (const loom_op_t* nested = block->first_op; nested != NULL;
       nested = nested->next_op) {
    if (loom_low_return_isa(nested)) {
      IREE_RETURN_IF_ERROR(loom_metal_emit_return(state, nested));
      break;
    }
    IREE_RETURN_IF_ERROR(loom_metal_emit_op(state, nested));
  }
  --state->indent;
  IREE_RETURN_IF_ERROR(loom_metal_indent(state));
  LOOM_METAL_APPEND(state, "}\n");
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_resource(
    loom_metal_function_state_t* state, const loom_op_t* op) {
  if (!state->plan->is_entry || loom_low_resource_import_kind(op) !=
                                    LOOM_LOW_RESOURCE_IMPORT_KIND_HAL_BINDING) {
    return loom_metal_reject(state, op, "HAL binding resources in kernels");
  }
  loom_spirv_value_type_t type = {0};
  if (!loom_metal_low_value_type(state, loom_low_resource_result(op), &type)) {
    return loom_metal_reject(state, op, "a storage-buffer address resource");
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_begin_value(state, loom_low_resource_result(op), type, NULL));
  LOOM_METAL_APPEND(state, "loom_table[root.binding_base + %" PRId64 "u]",
                    loom_low_resource_index(op));
  return loom_metal_end_statement(state);
}

static iree_status_t loom_metal_emit_op(loom_metal_function_state_t* state,
                                        const loom_op_t* op) {
  if (loom_traits_are_compile_time_only(op->traits)) {
    const loom_value_id_t* operands = loom_op_const_operands(op);
    const loom_value_id_t* results = loom_op_const_results(op);
    for (uint16_t i = 0; i < op->result_count && i < op->operand_count; ++i) {
      const loom_spirv_module_value_ref_t ref =
          loom_metal_lookup(state, operands[i]);
      loom_metal_define(state, results[i], ref.value_type, ref.id);
    }
    return iree_ok_status();
  }
  if (loom_low_scf_if_isa(op)) {
    return loom_metal_emit_scf_if(state, op);
  }
  if (loom_low_scf_for_isa(op)) {
    return loom_metal_emit_scf_for(state, op);
  }
  if (loom_low_scf_while_isa(op)) {
    return loom_metal_emit_scf_while(state, op);
  }
  if (loom_low_func_call_isa(op)) {
    return loom_metal_emit_call(state, op);
  }
  if (loom_low_func_exit_isa(op)) {
    return loom_metal_emit_func_exit(state, op);
  }
  if (loom_low_return_isa(op)) {
    return loom_metal_emit_return(state, op);
  }
  if (loom_low_unreachable_isa(op)) {
    IREE_RETURN_IF_ERROR(loom_metal_indent(state));
    LOOM_METAL_APPEND(state, "/* unreachable */\n");
    return iree_ok_status();
  }
  if (loom_low_resource_isa(op)) {
    return loom_metal_emit_resource(state, op);
  }
  if (loom_low_storage_reserve_isa(op)) {
    return loom_metal_storage_reserve(state, op);
  }
  if (loom_low_storage_address_isa(op)) {
    return loom_metal_storage_address(state, op);
  }
  if (loom_low_copy_isa(op) || loom_low_move_isa(op)) {
    const loom_spirv_module_value_ref_t ref =
        loom_metal_lookup(state, loom_op_const_operands(op)[0]);
    loom_metal_define(state, loom_op_const_results(op)[0], ref.value_type,
                      ref.id);
    return iree_ok_status();
  }
  if (loom_low_live_in_isa(op)) {
    return loom_metal_reject(state, op, "functions without live-in values");
  }
  loom_low_descriptor_packet_t packet = {0};
  loom_low_descriptor_packet_initialize(state->plan->descriptor_set, op,
                                        &packet);
  if (packet.kind == LOOM_LOW_DESCRIPTOR_PACKET_NONE) {
    return loom_metal_reject(state, op, "a SPIR-V descriptor packet");
  }
  return loom_metal_emit_packet(state, op, &packet);
}

//===----------------------------------------------------------------------===//
// Raw-BDA entry ABI
//===----------------------------------------------------------------------===//

static uint8_t loom_metal_constant_word_count(loom_spirv_value_type_t type) {
  if (type.value_class == LOOM_SPIRV_VALUE_CLASS_OFFSET64) {
    return 2;
  }
  if (type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL) {
    return 1;
  }
  return loom_metal_scalar_bit_width(type.scalar_type) == 64 ? 2 : 1;
}

static iree_status_t loom_metal_plan_entry_abi(
    loom_metal_function_state_t* state, const loom_block_t* entry_block) {
  if (entry_block->arg_count) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        state->module_state->arena, entry_block->arg_count,
        sizeof(*state->direct_args), (void**)&state->direct_args));
  }
  uint16_t word_count = 0;
  for (uint16_t i = 0; i < entry_block->arg_count; ++i) {
    loom_metal_direct_arg_t* arg = &state->direct_args[i];
    arg->value_id = loom_block_arg_id(entry_block, i);
    if (!loom_metal_low_value_type(state, arg->value_id, &arg->value_type)) {
      return loom_metal_reject(state, state->function_op,
                               "register-typed kernel arguments");
    }
    switch (arg->value_type.value_class) {
      case LOOM_SPIRV_VALUE_CLASS_SCALAR:
      case LOOM_SPIRV_VALUE_CLASS_BOOL:
      case LOOM_SPIRV_VALUE_CLASS_OFFSET64:
        break;
      default:
        return loom_metal_reject(state, state->function_op,
                                 "scalar raw-BDA kernel arguments");
    }
    arg->constant_word_count = loom_metal_constant_word_count(arg->value_type);
    arg->constant_word_offset = word_count;
    word_count = (uint16_t)(word_count + arg->constant_word_count);
  }
  state->direct_arg_count = entry_block->arg_count;
  state->bda_constant_word_count = word_count;

  const loom_func_type_data_t* signature = state->plan->logical_signature;
  uint16_t binding_count = 0;
  if (signature != NULL) {
    for (uint16_t i = 0; i < signature->arg_count; ++i) {
      binding_count += loom_type_is_buffer(signature->types[i]);
    }
  } else {
    for (const loom_op_t* op = entry_block->first_op; op != NULL;
         op = op->next_op) {
      if (!loom_low_resource_isa(op)) {
        continue;
      }
      const int64_t index = loom_low_resource_index(op);
      if (index >= 0 && index + 1 > binding_count) {
        binding_count = (uint16_t)(index + 1);
      }
    }
  }
  state->bda_binding_count = binding_count;
  return iree_ok_status();
}

static iree_status_t loom_metal_materialize_direct_args(
    loom_metal_function_state_t* state) {
  for (uint16_t i = 0; i < state->direct_arg_count; ++i) {
    const loom_metal_direct_arg_t* arg = &state->direct_args[i];
    IREE_RETURN_IF_ERROR(
        loom_metal_begin_value(state, arg->value_id, arg->value_type, NULL));
    const unsigned word = arg->constant_word_offset;
    if (arg->value_type.value_class == LOOM_SPIRV_VALUE_CLASS_BOOL) {
      LOOM_METAL_APPEND(state, "loom_word(iree_push, %uu) != 0u", word);
    } else if (arg->constant_word_count == 2) {
      LOOM_METAL_APPEND(state, "as_type<");
      IREE_RETURN_IF_ERROR(
          loom_metal_append_type(&state->body, arg->value_type));
      LOOM_METAL_APPEND(state,
                        ">(ulong(loom_word(iree_push, %uu)) | "
                        "(ulong(loom_word(iree_push, %uu)) << 32))",
                        word, word + 1);
    } else {
      const uint8_t bit_width =
          loom_metal_scalar_bit_width(arg->value_type.scalar_type);
      if (bit_width == 32) {
        LOOM_METAL_APPEND(state, "as_type<%s>(loom_word(iree_push, %uu))",
                          loom_metal_scalar_name(arg->value_type.scalar_type),
                          word);
      } else {
        LOOM_METAL_APPEND(state, "as_type<%s%u>(loom_word(iree_push, %uu)).x",
                          loom_metal_scalar_name(arg->value_type.scalar_type),
                          (unsigned)(32 / bit_width), word);
      }
    }
    IREE_RETURN_IF_ERROR(loom_metal_end_statement(state));
  }
  return iree_ok_status();
}

static uint8_t loom_metal_logical_parameter_byte_length(
    loom_type_t logical_type, const loom_metal_direct_arg_t* arg) {
  const loom_scalar_type_t element_type = loom_type_element_type(logical_type);
  if (element_type == LOOM_SCALAR_TYPE_INDEX ||
      element_type == LOOM_SCALAR_TYPE_OFFSET) {
    return (uint8_t)(arg->constant_word_count * sizeof(uint32_t));
  }
  const int32_t bit_width = loom_scalar_type_bitwidth(element_type);
  return (uint8_t)iree_max(1, bit_width / 8);
}

static iree_status_t loom_metal_emit_entry_metadata(
    loom_metal_function_state_t* state, iree_string_view_t name) {
  iree_string_builder_t* metadata = &state->module_state->metadata;
  uint32_t size[3] = {1, 1, 1};
  if (loom_low_kernel_def_isa(state->function_op)) {
    const int64_t x = loom_low_kernel_def_workgroup_size_x(state->function_op);
    const int64_t y = loom_low_kernel_def_workgroup_size_y(state->function_op);
    const int64_t z = loom_low_kernel_def_workgroup_size_z(state->function_op);
    size[0] = x > 0 ? (uint32_t)x : 1u;
    size[1] = y > 0 ? (uint32_t)y : 1u;
    size[2] = z > 0 ? (uint32_t)z : 1u;
  }
  const char* prefix = "// iree.metal.bda.v1";
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].workgroup_size=%u,%u,%u\n", prefix, (int)name.size,
      name.data, size[0], size[1], size[2]));
  const uint32_t subgroup_size =
      loom_spirv_function_plan_target_bundle(state->plan)
          ->snapshot->subgroup_size;
  if (subgroup_size != 0) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        metadata, "%s[%.*s].subgroup_size=%u\n", prefix, (int)name.size,
        name.data, subgroup_size));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].root=0,%u\n", prefix, (int)name.size, name.data,
      (unsigned)LOOM_SPIRV_BDA_ROOT_BYTE_LENGTH));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].constant_offset=%u\n", prefix, (int)name.size,
      name.data, (unsigned)LOOM_SPIRV_BDA_ROOT_CONSTANT_BYTE_OFFSET));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].constant_length=%u\n", prefix, (int)name.size,
      name.data, (unsigned)state->bda_constant_word_count * 4u));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "%s[%.*s].bindings=%u\n", prefix, (int)name.size, name.data,
      (unsigned)state->bda_binding_count));
  const loom_func_type_data_t* signature = state->plan->logical_signature;
  if (signature == NULL) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      metadata, "// iree.metal.bda.parameters.v1[%.*s]=", (int)name.size,
      name.data));
  uint16_t binding_ordinal = 0;
  uint16_t direct_ordinal = 0;
  for (uint16_t i = 0; i < signature->arg_count; ++i) {
    if (i) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(metadata, ";"));
    }
    if (loom_type_is_buffer(signature->types[i])) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          metadata, "b%u", (unsigned)binding_ordinal++));
      continue;
    }
    if (direct_ordinal >= state->direct_arg_count) {
      return loom_metal_reject(state, state->function_op,
                               "a logical signature matching the entry ABI");
    }
    const loom_metal_direct_arg_t* arg = &state->direct_args[direct_ordinal++];
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        metadata, "c%u,%u", (unsigned)(arg->constant_word_offset * 4u),
        (unsigned)loom_metal_logical_parameter_byte_length(signature->types[i],
                                                           arg)));
  }
  return iree_string_builder_append_cstring(metadata, "\n");
}

static iree_status_t loom_metal_emit_function_body(
    loom_metal_function_state_t* state, const loom_block_t* entry_block) {
  if (state->plan->is_entry) {
    IREE_RETURN_IF_ERROR(loom_metal_materialize_direct_args(state));
  } else {
    // Parameters were declared by the signature.
  }
  for (const loom_op_t* op = entry_block->first_op; op != NULL;
       op = op->next_op) {
    IREE_RETURN_IF_ERROR(loom_metal_emit_op(state, op));
    if (!state->module_state->accepted) {
      return iree_ok_status();
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_emit_function(
    loom_metal_module_state_t* module_state,
    const loom_spirv_function_plan_t* plan) {
  loom_metal_function_state_t state = {
      .module_state = module_state,
      .module = module_state->program->module,
      .plan = plan,
      .function_op = plan->function_op,
  };
  iree_allocator_t allocator = iree_allocator_system();
  iree_string_builder_initialize(allocator, &state.prologue);
  iree_string_builder_initialize(allocator, &state.body);
  const loom_region_t* body = loom_low_function_const_body(plan->function_op);
  const loom_block_t* entry_block = loom_region_const_entry_block(body);
  iree_status_t status = loom_local_value_domain_acquire_for_region_tree(
      state.module, body, module_state->arena, &state.value_domain);
  if (iree_status_is_ok(status)) {
    status = loom_spirv_module_value_table_initialize(
        &state.value_domain, module_state->arena, &state.values);
  }

  iree_string_builder_t* code = &module_state->code;
  iree_string_view_t entry_name = iree_string_view_empty();
  if (iree_status_is_ok(status) && plan->is_entry) {
    entry_name = loom_metal_export_name(state.module, plan);
    if (!loom_metal_is_identifier(entry_name)) {
      status = loom_metal_reject(&state, plan->function_op,
                                 "a C identifier export name");
    } else {
      status = loom_metal_plan_entry_abi(&state, entry_block);
    }
  }
  // Signature.
  iree_string_builder_t signature;
  iree_string_builder_initialize(allocator, &signature);
  if (iree_status_is_ok(status) && module_state->accepted) {
    if (plan->is_entry) {
      uint32_t threads = 1;
      if (loom_low_kernel_def_isa(plan->function_op)) {
        const int64_t x =
            loom_low_kernel_def_workgroup_size_x(plan->function_op);
        const int64_t y =
            loom_low_kernel_def_workgroup_size_y(plan->function_op);
        const int64_t z =
            loom_low_kernel_def_workgroup_size_z(plan->function_op);
        threads =
            (uint32_t)((x > 0 ? x : 1) * (y > 0 ? y : 1) * (z > 0 ? z : 1));
      }
      status = iree_string_builder_append_format(
          &signature,
          "[[max_total_threads_per_threadgroup(%u)]]\n"
          "kernel void %.*s(\n"
          "    constant uchar* iree_push [[buffer(0)]],\n"
          "    uint3 loom_workgroup_id [[threadgroup_position_in_grid]],\n"
          "    uint3 loom_local_id [[thread_position_in_threadgroup]],\n"
          "    uint3 loom_global_id [[thread_position_in_grid]],\n"
          "    uint3 loom_workgroup_count [[threadgroups_per_grid]],\n"
          "    uint loom_lane [[thread_index_in_simdgroup]],\n"
          "    uint loom_subgroup_size [[threads_per_simdgroup]],\n"
          "    uint loom_subgroup_id [[simdgroup_index_in_threadgroup]],\n"
          "    uint loom_subgroup_count [[simdgroups_per_threadgroup]]) {\n"
          "  const loom_builtins_t lb = {loom_workgroup_id, loom_local_id,\n"
          "      loom_global_id, loom_workgroup_count, loom_lane,\n"
          "      loom_subgroup_size, loom_subgroup_id, loom_subgroup_count};\n"
          "  constant iree_hal_metal_bda_root_v1& root =\n"
          "      *reinterpret_cast<constant iree_hal_metal_bda_root_v1*>("
          "iree_push);\n"
          "  device const ulong* loom_table =\n"
          "      reinterpret_cast<device const ulong*>("
          "root.binding_table_address);\n",
          threads, (int)entry_name.size, entry_name.data);
    } else {
      const loom_symbol_ref_t ref = loom_low_function_callee(plan->function_op);
      if (plan->result_count > 1) {
        status = iree_string_builder_append_cstring(&signature, "struct ");
        if (iree_status_is_ok(status)) {
          status =
              loom_metal_append_internal_name(&signature, state.module, ref);
        }
        if (iree_status_is_ok(status)) {
          status = iree_string_builder_append_cstring(&signature, "_result {");
        }
        for (uint16_t i = 0;
             i < plan->result_count && iree_status_is_ok(status); ++i) {
          status = iree_string_builder_append_cstring(&signature, " ");
          if (iree_status_is_ok(status)) {
            status = loom_metal_append_type(&signature, plan->result_types[i]);
          }
          if (iree_status_is_ok(status)) {
            status = iree_string_builder_append_format(&signature, " r%u;",
                                                       (unsigned)i);
          }
        }
        if (iree_status_is_ok(status)) {
          status = iree_string_builder_append_cstring(&signature, " };\n");
        }
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(&signature, "static ");
      }
      if (iree_status_is_ok(status)) {
        if (plan->result_count == 0) {
          status = iree_string_builder_append_cstring(&signature, "void");
        } else if (plan->result_count == 1) {
          status = loom_metal_append_type(&signature, plan->result_types[0]);
        } else {
          status =
              loom_metal_append_internal_name(&signature, state.module, ref);
          if (iree_status_is_ok(status)) {
            status = iree_string_builder_append_cstring(&signature, "_result");
          }
        }
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(&signature, " ");
      }
      if (iree_status_is_ok(status)) {
        status = loom_metal_append_internal_name(&signature, state.module, ref);
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(
            &signature, "(thread const loom_builtins_t& lb");
      }
      for (uint16_t i = 0;
           i < entry_block->arg_count && iree_status_is_ok(status); ++i) {
        const loom_spirv_value_type_t type = plan->parameter_types[i];
        const uint32_t variable = loom_metal_new_variable(&state);
        loom_metal_define(&state, loom_block_arg_id(entry_block, i), type,
                          variable);
        status = iree_string_builder_append_cstring(&signature, ", ");
        if (iree_status_is_ok(status)) {
          status = loom_metal_append_type(&signature, type);
        }
        if (iree_status_is_ok(status)) {
          status =
              iree_string_builder_append_format(&signature, " v%u", variable);
        }
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(&signature, ") {\n");
      }
    }
  }
  if (iree_status_is_ok(status) && module_state->accepted) {
    status = loom_metal_emit_function_body(&state, entry_block);
  }
  if (iree_status_is_ok(status) && module_state->accepted) {
    status = iree_string_builder_append_string(
        code, iree_string_builder_view(&signature));
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          code, iree_string_builder_view(&state.prologue));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          code, iree_string_builder_view(&state.body));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(code, "}\n\n");
    }
  }
  if (iree_status_is_ok(status) && module_state->accepted && plan->is_entry) {
    status = loom_metal_emit_entry_metadata(&state, entry_name);
  }
  iree_string_builder_deinitialize(&signature);
  iree_string_builder_deinitialize(&state.body);
  iree_string_builder_deinitialize(&state.prologue);
  if (loom_local_value_domain_is_acquired(&state.value_domain)) {
    loom_local_value_domain_release(&state.value_domain);
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Module
//===----------------------------------------------------------------------===//

static iree_status_t loom_metal_emit_program(
    const loom_spirv_program_plan_t* program,
    iree_diagnostic_emitter_t diagnostic_emitter, iree_arena_allocator_t* arena,
    iree_allocator_t allocator, bool* out_emitted,
    iree_string_builder_t* out_text) {
  *out_emitted = false;
  loom_metal_module_state_t module_state = {
      .program = program,
      .diagnostic_emitter = diagnostic_emitter,
      .arena = arena,
      .accepted = true,
  };
  iree_string_builder_initialize(allocator, &module_state.metadata);
  iree_string_builder_initialize(allocator, &module_state.code);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < program->function_count && iree_status_is_ok(status) &&
       module_state.accepted;
       ++i) {
    status = loom_metal_emit_function(&module_state, &program->functions[i]);
  }
  if (iree_status_is_ok(status) && module_state.accepted) {
    status = iree_string_builder_append_cstring(
        out_text, "// loom.metal.v1 language=3.2 math=safe\n");
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          out_text, iree_string_builder_view(&module_state.metadata));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(out_text, kLoomMetalPrelude);
    }
    if (iree_status_is_ok(status)) {
      // Divides the fixed support code from the module's own functions.
      status = iree_string_builder_append_cstring(out_text,
                                                  "// loom.metal.module\n");
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_string(
          out_text, iree_string_builder_view(&module_state.code));
    }
    *out_emitted = iree_status_is_ok(status);
  }
  iree_string_builder_deinitialize(&module_state.code);
  iree_string_builder_deinitialize(&module_state.metadata);
  return status;
}

iree_status_t loom_metal_compile_source_artifact(
    const loom_target_emit_request_t* request,
    const loom_spirv_compile_options_t* options, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  *out_emitted = false;
  *out_artifact = (loom_target_emit_artifact_t){0};
  loom_spirv_compile_options_t planner_options = *options;
  planner_options.artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METAL_SOURCE;

  loom_spirv_program_plan_t program = {0};
  bool accepted = false;
  IREE_RETURN_IF_ERROR(loom_spirv_program_plan_build(
      request->module, request->low_descriptor_registry,
      request->diagnostic_emitter, request->scratch_arena, &planner_options,
      &accepted, &program));
  if (!accepted) {
    return iree_ok_status();
  }

  iree_string_builder_t text;
  iree_string_builder_initialize(request->allocator, &text);
  bool emitted = false;
  iree_status_t status = loom_metal_emit_program(
      &program, request->diagnostic_emitter, request->scratch_arena,
      request->allocator, &emitted, &text);
  loom_target_emit_artifact_t artifact = {0};
  if (iree_status_is_ok(status) && emitted) {
    const iree_host_size_t length = iree_string_builder_size(&text);
    char* storage = iree_string_builder_take_storage(&text);
    iree_byte_span_t contents = iree_make_byte_span((uint8_t*)storage, length);
    status = iree_byte_sequence_create_from_span_move(
        &contents, request->allocator, &artifact.contents);
    if (iree_status_is_ok(status)) {
      artifact.target_artifact_format =
          LOOM_TARGET_ARTIFACT_FORMAT_METAL_SOURCE;
    } else {
      iree_allocator_free(request->allocator, storage);
    }
  }
  if (iree_status_is_ok(status) && emitted) {
    status = loom_spirv_program_attach_artifact_metadata(
        request, &program, LOOM_TARGET_ARTIFACT_FORMAT_METAL_SOURCE, &artifact);
  }
  if (iree_status_is_ok(status) && emitted) {
    loom_spirv_program_record_compile_report(request, &program);
    *out_artifact = artifact;
    artifact = (loom_target_emit_artifact_t){0};
    *out_emitted = true;
  }
  loom_target_emit_artifact_release(&artifact);
  iree_string_builder_deinitialize(&text);
  return status;
}

static iree_status_t loom_metal_source_emit(
    const loom_target_emit_request_t* request, bool* out_emitted,
    loom_target_emit_artifact_t* out_artifact) {
  const loom_spirv_compile_options_t options = {
      .function_versions = request->function_versions,
  };
  return loom_metal_compile_source_artifact(request, &options, out_emitted,
                                            out_artifact);
}

const loom_target_emitter_t loom_metal_source_emitter = {
    .name = IREE_SVL("metal"),
    .public_artifact_format = IREE_SVL("metal"),
    .default_identifier = IREE_SVL("module.metal"),
    .target_artifact_format = LOOM_TARGET_ARTIFACT_FORMAT_METAL_SOURCE,
    .default_pipeline_options =
        {
            .control_flow_lowering =
                LOOM_TARGET_CONTROL_FLOW_LOWERING_STRUCTURED_LOW,
        },
    .emit = loom_metal_source_emit,
};
