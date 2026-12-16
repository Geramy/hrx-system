// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// In-memory AIR module builder and bitcode serializer.
//
// AIR is Apple's dialect of LLVM IR. The Metal runtime compiles AIR bitcode
// produced by a reader whose horizon is roughly LLVM 15, so this builder
// produces exactly that dialect:
//   - typed pointers (`T addrspace(N)*`); opaque pointers are not expressible;
//   - LLVM 15 record layouts, attribute kind codes and fast-math encodings;
//   - no attribute kinds or instruction flags introduced after LLVM 15
//     (memory, writable, nneg, samesign and the like have no spelling here);
//   - IDENTIFICATION, MODULE (VERSION 2: relative value ids, names in STRTAB)
//     and STRTAB blocks inside the Darwin wrapper with cputype 0xFFFFFFFF.
//
// One module is built per compilation and serialized once. All module storage
// lives in an arena drawn from the caller's block pool; deinitialize returns
// it. Statuses report infrastructure failures (allocation and container
// limits). Operand types, block ownership and API ordering rules are producer
// invariants checked by debug assertions only.
//
// Entities are named by 32-bit handles. Handle zero is "none" for every handle
// kind (LOOM_METAL_AIR_NONE). Final type ids, value ids and metadata ids are
// assigned during serialization, so handles may be created in any order the
// rules below allow and later-created values may be referenced by phis.
//
// Ordering rules:
//   - Types and constants are interned: building the same type or constant
//     twice returns the same handle. Composite types and aggregate constants
//     take handles of existing components, so creation order is a valid
//     definition order.
//   - The first block appended to a function is its entry block. Blocks are
//     laid out in append order.
//   - Instructions append to the end of their block. Phis are inserted after
//     the existing phis of their block, so a block's phis may be created after
//     its other instructions. Phi incoming edges are added at any time before
//     serialization, which is how a single-pass emitter closes loop
//     back-edges: create the phi, emit the loop body, then add the latch edge.
//   - Every non-phi operand must be a handle that already exists when the
//     instruction is built. The serialized layout may still place a use before
//     its definition (for example a value defined in a later-appended block);
//     the record encodings for forward references handle that.
//   - Each block ends in exactly one terminator (br, cond_br, ret,
//     unreachable); the builder does not insert one.
//
// Typical kernel construction:
//   loom_metal_air_module_t module;
//   loom_metal_air_module_initialize(block_pool, &module);
//   loom_metal_air_module_add_air_metadata(&module, NULL);
//   ... types, kernel function, blocks, instructions ...
//   loom_metal_air_module_add_kernel(&module, kernel, args, arg_count, 0);
//   loom_metal_air_module_serialize(&module, allocator, &air_file);
//   loom_metal_air_module_deinitialize(&module);
// The resulting file is a complete wrapped AIR module, ready for
// loom_metal_metallib_build.

#ifndef LOOM_TARGET_EMIT_METAL_AIR_MODULE_H_
#define LOOM_TARGET_EMIT_METAL_AIR_MODULE_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Handles and vocabulary
//===----------------------------------------------------------------------===//

// Absent entity for every handle kind.
#define LOOM_METAL_AIR_NONE 0u

// Interned type.
typedef uint32_t loom_metal_air_type_t;
// Value: constant, global variable, function, parameter or instruction result.
typedef uint32_t loom_metal_air_value_t;
// Basic block of a function definition.
typedef uint32_t loom_metal_air_block_t;
// Metadata: string, value wrapper or tuple node.
typedef uint32_t loom_metal_air_metadata_t;
// Interned set of attributes attached to one position (function, return or
// one parameter).
typedef uint32_t loom_metal_air_attribute_set_t;
// Interned attribute list: one attribute set per position of a function or
// call site.
typedef uint32_t loom_metal_air_attribute_list_t;

// Type constructors. Struct types are not representable.
typedef enum loom_metal_air_type_kind_e {
  LOOM_METAL_AIR_TYPE_VOID = 0,
  LOOM_METAL_AIR_TYPE_LABEL,
  LOOM_METAL_AIR_TYPE_METADATA,
  LOOM_METAL_AIR_TYPE_INTEGER,
  LOOM_METAL_AIR_TYPE_HALF,
  LOOM_METAL_AIR_TYPE_BFLOAT,
  LOOM_METAL_AIR_TYPE_FLOAT,
  LOOM_METAL_AIR_TYPE_DOUBLE,
  LOOM_METAL_AIR_TYPE_VECTOR,
  LOOM_METAL_AIR_TYPE_ARRAY,
  LOOM_METAL_AIR_TYPE_POINTER,
  LOOM_METAL_AIR_TYPE_FUNCTION,
  // Literal (unnamed, unpacked) structure.
  LOOM_METAL_AIR_TYPE_STRUCT,
  // Named opaque structure (`%name = type opaque`), used for Metal handles
  // such as acceleration structures and intersection function tables.
  LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT,
} loom_metal_air_type_kind_t;

// Metal address spaces as AIR numbers them.
enum {
  LOOM_METAL_AIR_ADDRESS_SPACE_PRIVATE = 0,
  LOOM_METAL_AIR_ADDRESS_SPACE_DEVICE = 1,
  LOOM_METAL_AIR_ADDRESS_SPACE_CONSTANT = 2,
  LOOM_METAL_AIR_ADDRESS_SPACE_THREADGROUP = 3,
};

// Binary operators, valued as LLVM bitcode binop codes. Floating operands
// select the floating operation sharing the code.
typedef enum loom_metal_air_binop_e {
  LOOM_METAL_AIR_BINOP_ADD = 0,
  LOOM_METAL_AIR_BINOP_FADD = 0,
  LOOM_METAL_AIR_BINOP_SUB = 1,
  LOOM_METAL_AIR_BINOP_FSUB = 1,
  LOOM_METAL_AIR_BINOP_MUL = 2,
  LOOM_METAL_AIR_BINOP_FMUL = 2,
  LOOM_METAL_AIR_BINOP_UDIV = 3,
  LOOM_METAL_AIR_BINOP_SDIV = 4,
  LOOM_METAL_AIR_BINOP_FDIV = 4,
  LOOM_METAL_AIR_BINOP_UREM = 5,
  LOOM_METAL_AIR_BINOP_SREM = 6,
  LOOM_METAL_AIR_BINOP_FREM = 6,
  LOOM_METAL_AIR_BINOP_SHL = 7,
  LOOM_METAL_AIR_BINOP_LSHR = 8,
  LOOM_METAL_AIR_BINOP_ASHR = 9,
  LOOM_METAL_AIR_BINOP_AND = 10,
  LOOM_METAL_AIR_BINOP_OR = 11,
  LOOM_METAL_AIR_BINOP_XOR = 12,
} loom_metal_air_binop_t;

// Integer binop flags. NUW/NSW apply to add, sub, mul and shl; EXACT applies
// to udiv, sdiv, lshr and ashr.
enum {
  LOOM_METAL_AIR_BINOP_FLAG_NUW = 1u << 0,
  LOOM_METAL_AIR_BINOP_FLAG_NSW = 1u << 1,
  LOOM_METAL_AIR_BINOP_FLAG_EXACT = 1u << 0,
};

// Fast-math flags in LLVM 15 bitcode encoding. Valid on floating binops,
// fneg, fcmp, select and calls returning floating values.
enum {
  LOOM_METAL_AIR_FMF_NNAN = 1u << 1,
  LOOM_METAL_AIR_FMF_NINF = 1u << 2,
  LOOM_METAL_AIR_FMF_NSZ = 1u << 3,
  LOOM_METAL_AIR_FMF_ARCP = 1u << 4,
  LOOM_METAL_AIR_FMF_CONTRACT = 1u << 5,
  LOOM_METAL_AIR_FMF_AFN = 1u << 6,
  LOOM_METAL_AIR_FMF_REASSOC = 1u << 7,
  // Every flag; LLVM's `fast`.
  LOOM_METAL_AIR_FMF_FAST = 0xFEu,
};

// Cast operators, valued as LLVM bitcode cast codes.
typedef enum loom_metal_air_cast_op_e {
  LOOM_METAL_AIR_CAST_TRUNC = 0,
  LOOM_METAL_AIR_CAST_ZEXT = 1,
  LOOM_METAL_AIR_CAST_SEXT = 2,
  LOOM_METAL_AIR_CAST_FPTOUI = 3,
  LOOM_METAL_AIR_CAST_FPTOSI = 4,
  LOOM_METAL_AIR_CAST_UITOFP = 5,
  LOOM_METAL_AIR_CAST_SITOFP = 6,
  LOOM_METAL_AIR_CAST_FPTRUNC = 7,
  LOOM_METAL_AIR_CAST_FPEXT = 8,
  LOOM_METAL_AIR_CAST_PTRTOINT = 9,
  LOOM_METAL_AIR_CAST_INTTOPTR = 10,
  LOOM_METAL_AIR_CAST_BITCAST = 11,
  LOOM_METAL_AIR_CAST_ADDRSPACECAST = 12,
} loom_metal_air_cast_op_t;

// Comparison predicates, valued as LLVM CmpInst predicates. FCMP predicates
// compare floating operands, ICMP predicates integer or pointer operands.
typedef enum loom_metal_air_predicate_e {
  LOOM_METAL_AIR_FCMP_FALSE = 0,
  LOOM_METAL_AIR_FCMP_OEQ = 1,
  LOOM_METAL_AIR_FCMP_OGT = 2,
  LOOM_METAL_AIR_FCMP_OGE = 3,
  LOOM_METAL_AIR_FCMP_OLT = 4,
  LOOM_METAL_AIR_FCMP_OLE = 5,
  LOOM_METAL_AIR_FCMP_ONE = 6,
  LOOM_METAL_AIR_FCMP_ORD = 7,
  LOOM_METAL_AIR_FCMP_UNO = 8,
  LOOM_METAL_AIR_FCMP_UEQ = 9,
  LOOM_METAL_AIR_FCMP_UGT = 10,
  LOOM_METAL_AIR_FCMP_UGE = 11,
  LOOM_METAL_AIR_FCMP_ULT = 12,
  LOOM_METAL_AIR_FCMP_ULE = 13,
  LOOM_METAL_AIR_FCMP_UNE = 14,
  LOOM_METAL_AIR_FCMP_TRUE = 15,
  LOOM_METAL_AIR_ICMP_EQ = 32,
  LOOM_METAL_AIR_ICMP_NE = 33,
  LOOM_METAL_AIR_ICMP_UGT = 34,
  LOOM_METAL_AIR_ICMP_UGE = 35,
  LOOM_METAL_AIR_ICMP_ULT = 36,
  LOOM_METAL_AIR_ICMP_ULE = 37,
  LOOM_METAL_AIR_ICMP_SGT = 38,
  LOOM_METAL_AIR_ICMP_SGE = 39,
  LOOM_METAL_AIR_ICMP_SLT = 40,
  LOOM_METAL_AIR_ICMP_SLE = 41,
} loom_metal_air_predicate_t;

// Global value linkage, valued as LLVM bitcode linkage codes.
typedef enum loom_metal_air_linkage_e {
  LOOM_METAL_AIR_LINKAGE_EXTERNAL = 0,
  LOOM_METAL_AIR_LINKAGE_INTERNAL = 3,
} loom_metal_air_linkage_t;

// Enum and integer attribute kinds, valued as LLVM 15 attribute kind codes.
// Only kinds Apple's reader accepts are listed. Kinds marked "integer" carry
// loom_metal_air_attribute_t::int_value.
typedef enum loom_metal_air_attribute_kind_e {
  // String attribute: key and optional value.
  LOOM_METAL_AIR_ATTRIBUTE_STRING = 0,
  LOOM_METAL_AIR_ATTRIBUTE_ALIGN = 1,  // integer: byte alignment
  LOOM_METAL_AIR_ATTRIBUTE_ALWAYS_INLINE = 2,
  LOOM_METAL_AIR_ATTRIBUTE_NO_ALIAS = 9,
  LOOM_METAL_AIR_ATTRIBUTE_NO_CAPTURE = 11,
  LOOM_METAL_AIR_ATTRIBUTE_NO_INLINE = 14,
  LOOM_METAL_AIR_ATTRIBUTE_NO_RETURN = 17,
  LOOM_METAL_AIR_ATTRIBUTE_NO_UNWIND = 18,
  LOOM_METAL_AIR_ATTRIBUTE_READ_NONE = 20,
  LOOM_METAL_AIR_ATTRIBUTE_READ_ONLY = 21,
  LOOM_METAL_AIR_ATTRIBUTE_ZERO_EXT = 34,
  LOOM_METAL_AIR_ATTRIBUTE_DEREFERENCEABLE = 41,  // integer: byte count
  LOOM_METAL_AIR_ATTRIBUTE_CONVERGENT = 43,
  LOOM_METAL_AIR_ATTRIBUTE_ARGMEMONLY = 45,
  LOOM_METAL_AIR_ATTRIBUTE_NO_RECURSE = 48,
  LOOM_METAL_AIR_ATTRIBUTE_INACCESSIBLEMEM_ONLY = 49,
  LOOM_METAL_AIR_ATTRIBUTE_WRITE_ONLY = 52,
  LOOM_METAL_AIR_ATTRIBUTE_SPECULATABLE = 53,
  LOOM_METAL_AIR_ATTRIBUTE_WILL_RETURN = 61,
  LOOM_METAL_AIR_ATTRIBUTE_NO_FREE = 62,
  LOOM_METAL_AIR_ATTRIBUTE_NO_SYNC = 63,
  LOOM_METAL_AIR_ATTRIBUTE_NO_UNDEF = 68,
  LOOM_METAL_AIR_ATTRIBUTE_MUST_PROGRESS = 70,
} loom_metal_air_attribute_kind_t;

// One attribute. Strings are copied when the containing set is interned.
typedef struct loom_metal_air_attribute_t {
  // Attribute kind; LOOM_METAL_AIR_ATTRIBUTE_STRING selects |key|/|value|.
  loom_metal_air_attribute_kind_t kind;
  // Value of integer kinds; zero otherwise.
  uint64_t int_value;
  // String attribute key, e.g. "air-buffer-no-alias".
  iree_string_view_t key;
  // String attribute value; empty emits a key-only attribute.
  iree_string_view_t value;
} loom_metal_air_attribute_t;

static inline loom_metal_air_attribute_t loom_metal_air_attribute_enum(
    loom_metal_air_attribute_kind_t kind) {
  loom_metal_air_attribute_t attribute = {kind, 0, iree_string_view_empty(),
                                          iree_string_view_empty()};
  return attribute;
}

static inline loom_metal_air_attribute_t loom_metal_air_attribute_int(
    loom_metal_air_attribute_kind_t kind, uint64_t value) {
  loom_metal_air_attribute_t attribute = {kind, value, iree_string_view_empty(),
                                          iree_string_view_empty()};
  return attribute;
}

static inline loom_metal_air_attribute_t loom_metal_air_attribute_string(
    const char* key, const char* value) {
  loom_metal_air_attribute_t attribute = {
      LOOM_METAL_AIR_ATTRIBUTE_STRING, 0, iree_make_cstring_view(key),
      value ? iree_make_cstring_view(value) : iree_string_view_empty()};
  return attribute;
}

//===----------------------------------------------------------------------===//
// Module
//===----------------------------------------------------------------------===//

// Default target triple accepted by macOS 26 (AIR 2.8).
#define LOOM_METAL_AIR_TRIPLE_MACOS26 "air64_v28-apple-macosx26.0.0"

// Data layout string Apple's compiler writes for air64.
#define LOOM_METAL_AIR_DATALAYOUT                                           \
  "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-"     \
  "f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-" \
  "v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-"     \
  "n8:16:32"

// Growable arena-backed array of fixed-size records.
typedef struct loom_metal_air_table_t {
  // Element storage; reallocated geometrically from the module arena.
  void* data;
  // Number of live elements.
  uint32_t count;
  // Allocated element capacity.
  uint32_t capacity;
} loom_metal_air_table_t;

// Open-addressing index from a structural key to an element of a table.
typedef struct loom_metal_air_index_t {
  // Power-of-two slot array of {hash, element index + 1}; zero is empty.
  uint64_t* slots;
  // Slot count; zero before the first insertion.
  uint32_t capacity;
  // Occupied slot count, kept at most half of |capacity|.
  uint32_t count;
} loom_metal_air_index_t;

typedef struct loom_metal_air_module_t {
  // Owner of every allocation below; draws from the caller's block pool.
  iree_arena_allocator_t arena;

  // Target triple and data layout written to the module block. Default to
  // LOOM_METAL_AIR_TRIPLE_MACOS26 and LOOM_METAL_AIR_DATALAYOUT.
  iree_string_view_t triple;
  iree_string_view_t datalayout;
  // Optional SOURCE_FILENAME record; empty omits it.
  iree_string_view_t source_filename;

  // Type records indexed by handle - 1, in creation (definition) order.
  loom_metal_air_table_t types;
  loom_metal_air_index_t type_index;
  // Values of every kind indexed by handle - 1.
  loom_metal_air_table_t values;
  // Interning index over constant values.
  loom_metal_air_index_t constant_index;
  // Constant handles in creation order; serialized as the module constants.
  loom_metal_air_table_t constants;
  // Global variable handles in creation order.
  loom_metal_air_table_t globals;
  // Function handles in creation order.
  loom_metal_air_table_t functions;
  // Index of function names to function handles.
  loom_metal_air_index_t function_index;
  // Basic blocks indexed by handle - 1.
  loom_metal_air_table_t blocks;
  // Instructions of every function; values reference them by index.
  loom_metal_air_table_t instructions;
  // Operand handles of instructions and constants, addressed by offset.
  loom_metal_air_table_t operands;
  // Phi incoming edges: linked {value, block, next} entries.
  loom_metal_air_table_t phi_edges;

  // Attribute sets indexed by handle - 1, with their interning index.
  loom_metal_air_table_t attribute_sets;
  loom_metal_air_index_t attribute_set_index;
  // Attributes of every set, addressed by offset.
  loom_metal_air_table_t attributes;
  // Attribute lists indexed by handle - 1, with their interning index.
  loom_metal_air_table_t attribute_lists;
  loom_metal_air_index_t attribute_list_index;
  // Attribute set handles of every list, addressed by offset.
  loom_metal_air_table_t attribute_list_sets;

  // Metadata records indexed by handle - 1, with their interning index.
  loom_metal_air_table_t metadata;
  loom_metal_air_index_t metadata_index;
  // Operand handles of metadata nodes, addressed by offset.
  loom_metal_air_table_t metadata_operands;
  // Named metadata in creation order.
  loom_metal_air_table_t named_metadata;
} loom_metal_air_module_t;

// Initializes an empty module whose storage is drawn from |block_pool|. The
// pool must outlive the module.
void loom_metal_air_module_initialize(iree_arena_block_pool_t* block_pool,
                                      loom_metal_air_module_t* out_module);

// Returns all module storage to the block pool. Safe on a zero-initialized
// module.
void loom_metal_air_module_deinitialize(loom_metal_air_module_t* module);

// Copies |filename| into the module and emits it as SOURCE_FILENAME.
iree_status_t loom_metal_air_module_set_source_filename(
    loom_metal_air_module_t* module, iree_string_view_t filename);

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

// Returns the void, label, metadata, half, bfloat, float or double type.
iree_status_t loom_metal_air_type_get(loom_metal_air_module_t* module,
                                      loom_metal_air_type_kind_t kind,
                                      loom_metal_air_type_t* out_type);

// Returns the integer type of |bit_width| in [1, 64].
iree_status_t loom_metal_air_type_integer(loom_metal_air_module_t* module,
                                          uint32_t bit_width,
                                          loom_metal_air_type_t* out_type);

// Returns <|element_count| x |element_type|>. |element_type| is an integer,
// floating or pointer type.
iree_status_t loom_metal_air_type_vector(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t element_type,
                                         uint32_t element_count,
                                         loom_metal_air_type_t* out_type);

// Returns [|element_count| x |element_type|].
iree_status_t loom_metal_air_type_array(loom_metal_air_module_t* module,
                                        loom_metal_air_type_t element_type,
                                        uint64_t element_count,
                                        loom_metal_air_type_t* out_type);

// Returns the typed pointer |pointee| addrspace(|address_space|)*.
iree_status_t loom_metal_air_type_pointer(loom_metal_air_module_t* module,
                                          loom_metal_air_type_t pointee,
                                          uint32_t address_space,
                                          loom_metal_air_type_t* out_type);

// Returns the non-variadic function type |result|(|params|...).
iree_status_t loom_metal_air_type_function(
    loom_metal_air_module_t* module, loom_metal_air_type_t result,
    const loom_metal_air_type_t* params, iree_host_size_t param_count,
    loom_metal_air_type_t* out_type);

// Returns the literal structure type { |members|... }, as Apple's compiler
// spells multi-value function returns.
iree_status_t loom_metal_air_type_struct(loom_metal_air_module_t* module,
                                         const loom_metal_air_type_t* members,
                                         iree_host_size_t member_count,
                                         loom_metal_air_type_t* out_type);

// Returns the named opaque structure type %|name| = type opaque.
iree_status_t loom_metal_air_type_opaque_struct(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t* out_type);

// Returns member |index| of structure type |type|.
loom_metal_air_type_t loom_metal_air_type_struct_member(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type,
    uint32_t index);

// Returns the kind of |type|.
loom_metal_air_type_kind_t loom_metal_air_type_kind(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type);

// Returns the bit width of an integer type, the element count of a vector or
// array type, the address space of a pointer type, the parameter count of a
// function type, the member count of a structure type, and zero otherwise.
uint64_t loom_metal_air_type_count(const loom_metal_air_module_t* module,
                                   loom_metal_air_type_t type);

// Returns the element type of a vector or array, the pointee of a pointer, the
// result type of a function, and NONE otherwise.
loom_metal_air_type_t loom_metal_air_type_element(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type);

// Returns the type of |value|. Global variables and functions have pointer
// type.
loom_metal_air_type_t loom_metal_air_value_type(
    const loom_metal_air_module_t* module, loom_metal_air_value_t value);

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

// Returns the integer constant of integer type |type| holding the low bits of
// |value|.
iree_status_t loom_metal_air_const_int(loom_metal_air_module_t* module,
                                       loom_metal_air_type_t type,
                                       uint64_t value,
                                       loom_metal_air_value_t* out_value);

// Returns the floating constant of half, bfloat, float or double type |type|
// with IEEE bit pattern |bits| in the low bits.
iree_status_t loom_metal_air_const_float_bits(
    loom_metal_air_module_t* module, loom_metal_air_type_t type, uint64_t bits,
    loom_metal_air_value_t* out_value);

// Returns the float constant |value|.
iree_status_t loom_metal_air_const_f32(loom_metal_air_module_t* module,
                                       float value,
                                       loom_metal_air_value_t* out_value);

// Returns undef, poison, or the null value (zero, null pointer or
// zeroinitializer) of any first-class |type|.
iree_status_t loom_metal_air_const_undef(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t type,
                                         loom_metal_air_value_t* out_value);
iree_status_t loom_metal_air_const_poison(loom_metal_air_module_t* module,
                                          loom_metal_air_type_t type,
                                          loom_metal_air_value_t* out_value);
iree_status_t loom_metal_air_const_null(loom_metal_air_module_t* module,
                                        loom_metal_air_type_t type,
                                        loom_metal_air_value_t* out_value);

// Returns the vector or array constant of |type| with |elements|, which are
// constants of its element type. Integer or floating elements without undef or
// poison serialize as a data sequence; others as an aggregate.
iree_status_t loom_metal_air_const_aggregate(
    loom_metal_air_module_t* module, loom_metal_air_type_t type,
    const loom_metal_air_value_t* elements, iree_host_size_t element_count,
    loom_metal_air_value_t* out_value);

// Returns the vector constant of |vector_type| with every lane |element|.
iree_status_t loom_metal_air_const_splat(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t vector_type,
                                         loom_metal_air_value_t element,
                                         loom_metal_air_value_t* out_value);

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

// Returns the interned set of |attributes|; an empty set is NONE. Attribute
// order is preserved in the output.
iree_status_t loom_metal_air_attribute_set(
    loom_metal_air_module_t* module,
    const loom_metal_air_attribute_t* attributes,
    iree_host_size_t attribute_count, loom_metal_air_attribute_set_t* out_set);

// Returns the interned attribute list of a function or call site: attributes
// of the function itself, of its result, and of each parameter in order. Any
// set may be NONE; a list of only NONE sets is NONE.
iree_status_t loom_metal_air_attribute_list(
    loom_metal_air_module_t* module,
    loom_metal_air_attribute_set_t function_set,
    loom_metal_air_attribute_set_t result_set,
    const loom_metal_air_attribute_set_t* param_sets,
    iree_host_size_t param_count, loom_metal_air_attribute_list_t* out_list);

//===----------------------------------------------------------------------===//
// Global variables and functions
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_global_options_t {
  // Symbol name; copied.
  iree_string_view_t name;
  // Type of the stored value; the global itself has pointer type.
  loom_metal_air_type_t value_type;
  // Address space of the global, e.g. THREADGROUP for workgroup memory.
  uint32_t address_space;
  // Constant initializer, or NONE for a declaration.
  loom_metal_air_value_t initializer;
  // Byte alignment (power of two), or zero for none.
  uint32_t alignment;
  // True for an immutable global.
  bool is_constant;
  // Linkage; threadgroup arrays are INTERNAL.
  loom_metal_air_linkage_t linkage;
} loom_metal_air_global_options_t;

// Adds a global variable and returns it as a pointer-typed value. Apple
// spells threadgroup memory as an internal unnamed_addr addrspace(3) global
// with an undef initializer and no metadata.
iree_status_t loom_metal_air_module_add_global(
    loom_metal_air_module_t* module,
    const loom_metal_air_global_options_t* options,
    loom_metal_air_value_t* out_global);

// Returns the function named |name|, declaring it with |function_type| and
// |attributes| on first use. Later calls return the same function; the type
// must match. Intended for `air.*` intrinsic declarations.
iree_status_t loom_metal_air_module_get_or_declare_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function);

// Section of declarations that Apple's pipeline compiler resolves when it
// builds the pipeline rather than at metallib link time. Metal 4 tensor
// operations (MetalPerformancePrimitives, `__tensorops_impl_*`) are spelled
// this way; without the section the metallib linker reports them undefined.
#define LOOM_METAL_AIR_EXTERNALLY_DEFINED_SECTION "air.externally_defined"

// As loom_metal_air_module_get_or_declare_function, and places the declaration
// in LOOM_METAL_AIR_EXTERNALLY_DEFINED_SECTION.
iree_status_t loom_metal_air_module_get_or_declare_externally_defined_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function);

// Defines a function with external linkage and a body. The name must not
// already name a function.
iree_status_t loom_metal_air_module_define_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function);

// Returns parameter |index| of a defined function.
loom_metal_air_value_t loom_metal_air_function_parameter(
    const loom_metal_air_module_t* module, loom_metal_air_value_t function,
    uint32_t index);

// Appends a basic block to a defined function. The first block is the entry.
iree_status_t loom_metal_air_function_append_block(
    loom_metal_air_module_t* module, loom_metal_air_value_t function,
    loom_metal_air_block_t* out_block);

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//
// Each builder appends to |block| and returns the result value, or NONE for
// instructions without a result. Result types are derived from operands.

// Integer or floating binary operation. |flags| holds BINOP_FLAG_* for integer
// operations and FMF_* for floating ones.
iree_status_t loom_metal_air_build_binop(loom_metal_air_module_t* module,
                                         loom_metal_air_block_t block,
                                         loom_metal_air_binop_t op,
                                         uint32_t flags,
                                         loom_metal_air_value_t lhs,
                                         loom_metal_air_value_t rhs,
                                         loom_metal_air_value_t* out_value);

// Floating negation with fast-math |flags|.
iree_status_t loom_metal_air_build_fneg(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        uint32_t flags,
                                        loom_metal_air_value_t operand,
                                        loom_metal_air_value_t* out_value);

// Conversion of |operand| to |result_type|.
iree_status_t loom_metal_air_build_cast(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        loom_metal_air_cast_op_t op,
                                        loom_metal_air_value_t operand,
                                        loom_metal_air_type_t result_type,
                                        loom_metal_air_value_t* out_value);

// Conversion of |operand| to |result_type| placed directly after the
// operand's definition: after its instruction, after the phis of its block
// for a phi, or after the phis of |entry_block| for any other value. The cast
// is available wherever the operand is, so one cast serves every use.
iree_status_t loom_metal_air_build_cast_after_definition(
    loom_metal_air_module_t* module, loom_metal_air_block_t entry_block,
    loom_metal_air_cast_op_t op, loom_metal_air_value_t operand,
    loom_metal_air_type_t result_type, loom_metal_air_value_t* out_value);

// icmp or fcmp, selected by |predicate|; |flags| are fast-math flags for
// fcmp. The result is i1 or a vector of i1.
iree_status_t loom_metal_air_build_cmp(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_predicate_t predicate,
                                       uint32_t flags,
                                       loom_metal_air_value_t lhs,
                                       loom_metal_air_value_t rhs,
                                       loom_metal_air_value_t* out_value);

// select |condition|, |true_value|, |false_value| with fast-math |flags|.
iree_status_t loom_metal_air_build_select(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    uint32_t flags, loom_metal_air_value_t condition,
    loom_metal_air_value_t true_value, loom_metal_air_value_t false_value,
    loom_metal_air_value_t* out_value);

iree_status_t loom_metal_air_build_extract_element(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t vector, loom_metal_air_value_t index,
    loom_metal_air_value_t* out_value);

iree_status_t loom_metal_air_build_insert_element(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t vector, loom_metal_air_value_t element,
    loom_metal_air_value_t index, loom_metal_air_value_t* out_value);

// extractvalue of member |index| of the structure |aggregate|.
iree_status_t loom_metal_air_build_extract_value(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t aggregate, uint32_t index,
    loom_metal_air_value_t* out_value);

// insertvalue of |element| as member |index| of the structure |aggregate|.
iree_status_t loom_metal_air_build_insert_value(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t aggregate, loom_metal_air_value_t element,
    uint32_t index, loom_metal_air_value_t* out_value);

// shufflevector of two vectors of one type. |mask| holds lane indices into
// the concatenation of |lhs| and |rhs|, or -1 for a poison lane.
iree_status_t loom_metal_air_build_shuffle_vector(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t lhs, loom_metal_air_value_t rhs,
    const int32_t* mask, iree_host_size_t mask_count,
    loom_metal_air_value_t* out_value);

// getelementptr over the pointee of |pointer|. The first index steps over the
// pointer; later indices step into arrays and vectors. The result points at
// the indexed type in the same address space.
iree_status_t loom_metal_air_build_gep(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       bool inbounds,
                                       loom_metal_air_value_t pointer,
                                       const loom_metal_air_value_t* indices,
                                       iree_host_size_t index_count,
                                       loom_metal_air_value_t* out_value);

// Non-volatile load of the pointee of |pointer| with byte |alignment| (power
// of two, or zero for none).
iree_status_t loom_metal_air_build_load(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        loom_metal_air_value_t pointer,
                                        uint32_t alignment,
                                        loom_metal_air_value_t* out_value);

// Non-volatile store of |value| through |pointer|.
iree_status_t loom_metal_air_build_store(loom_metal_air_module_t* module,
                                         loom_metal_air_block_t block,
                                         loom_metal_air_value_t value,
                                         loom_metal_air_value_t pointer,
                                         uint32_t alignment);

// Static alloca of one |allocated_type| in addrspace(0) with byte |alignment|,
// placed after the phis at the head of |entry_block|, which must be the
// function's entry block. The result points at |allocated_type|.
iree_status_t loom_metal_air_build_alloca(loom_metal_air_module_t* module,
                                          loom_metal_air_block_t entry_block,
                                          loom_metal_air_type_t allocated_type,
                                          uint32_t alignment,
                                          loom_metal_air_value_t* out_value);

typedef struct loom_metal_air_call_options_t {
  // Call-site attributes, or NONE.
  loom_metal_air_attribute_list_t attributes;
  // Fast-math flags; only for calls returning floating values.
  uint32_t fast_math_flags;
  // Marks the call `tail`, as Apple's compiler does for intrinsic calls.
  bool tail;
} loom_metal_air_call_options_t;

// Calls the function |callee| with |args| matching its parameter types.
// |options| may be NULL. Returns NONE for void callees.
iree_status_t loom_metal_air_build_call(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t callee, const loom_metal_air_value_t* args,
    iree_host_size_t arg_count, const loom_metal_air_call_options_t* options,
    loom_metal_air_value_t* out_value);

// Creates a phi of |type| without incoming edges.
iree_status_t loom_metal_air_build_phi(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_type_t type,
                                       loom_metal_air_value_t* out_value);

// Adds the incoming edge (|value| from |predecessor|) to |phi|. |value| may be
// created after the phi.
iree_status_t loom_metal_air_phi_add_incoming(
    loom_metal_air_module_t* module, loom_metal_air_value_t phi,
    loom_metal_air_value_t value, loom_metal_air_block_t predecessor);

iree_status_t loom_metal_air_build_freeze(loom_metal_air_module_t* module,
                                          loom_metal_air_block_t block,
                                          loom_metal_air_value_t operand,
                                          loom_metal_air_value_t* out_value);

// Terminators.
iree_status_t loom_metal_air_build_br(loom_metal_air_module_t* module,
                                      loom_metal_air_block_t block,
                                      loom_metal_air_block_t target);
iree_status_t loom_metal_air_build_cond_br(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t condition, loom_metal_air_block_t true_target,
    loom_metal_air_block_t false_target);
// Returns |value|, or void when |value| is NONE.
iree_status_t loom_metal_air_build_ret(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_value_t value);
iree_status_t loom_metal_air_build_unreachable(loom_metal_air_module_t* module,
                                               loom_metal_air_block_t block);

//===----------------------------------------------------------------------===//
// Metadata
//===----------------------------------------------------------------------===//
// Metadata is module-level and uniqued: equal strings, value wrappers and
// tuples return the same handle. Distinct nodes and function-local metadata
// are not representable. NONE as a tuple operand is a null operand.

iree_status_t loom_metal_air_md_string(loom_metal_air_module_t* module,
                                       iree_string_view_t string,
                                       loom_metal_air_metadata_t* out_md);

// Wraps a constant, global variable or function (ValueAsMetadata).
iree_status_t loom_metal_air_md_value(loom_metal_air_module_t* module,
                                      loom_metal_air_value_t value,
                                      loom_metal_air_metadata_t* out_md);

// Wraps an i32 constant; the common case of AIR metadata integers.
iree_status_t loom_metal_air_md_i32(loom_metal_air_module_t* module,
                                    uint32_t value,
                                    loom_metal_air_metadata_t* out_md);

// Returns the tuple !{|operands|...}.
iree_status_t loom_metal_air_md_node(loom_metal_air_module_t* module,
                                     const loom_metal_air_metadata_t* operands,
                                     iree_host_size_t operand_count,
                                     loom_metal_air_metadata_t* out_md);

// Appends |operands| to the named metadata |name|, creating it (empty) on
// first use. Named metadata serializes in creation order.
iree_status_t loom_metal_air_md_named_append(
    loom_metal_air_module_t* module, iree_string_view_t name,
    const loom_metal_air_metadata_t* operands, iree_host_size_t operand_count);

//===----------------------------------------------------------------------===//
// AIR kernel metadata
//===----------------------------------------------------------------------===//
// Apple's compiler service reflects kernels from metadata and crashes on
// incomplete key sets, so these helpers write the exact keys, operand order
// and named metadata order of Apple-compiled modules (metal 32023.922).

// Module-wide AIR metadata values.
typedef struct loom_metal_air_module_metadata_options_t {
  // AIR version written to !air.version, e.g. {2, 8, 0}.
  uint32_t air_version[3];
  // Metal language version written to !air.language_version, e.g. {4, 0, 0}.
  uint32_t language_version[3];
  // SDK version module flag, e.g. {27, 2}.
  uint32_t sdk_version[2];
  // !air.compile_options entries.
  bool denorms_disable;
  bool fast_math_enable;
  bool framebuffer_fetch_enable;
  // Optional !air.source_file_name; empty omits it.
  iree_string_view_t source_file_name;
} loom_metal_air_module_metadata_options_t;

// Options matching Apple's macOS 26 compiler with default flags: AIR 2.8,
// Metal 4.0, SDK 27.2, all three compile options set.
loom_metal_air_module_metadata_options_t
loom_metal_air_module_metadata_options_default(void);

// Creates Apple's named metadata in Apple's order: !llvm.module.flags (SDK
// Version, wchar_size, frame-pointer and the air.max_* resource limits),
// !air.kernel (empty until kernels are added), !air.compile_options,
// !air.version, !air.language_version and, when set, !air.source_file_name.
// Call once, before adding kernels. |options| may be NULL for the defaults.
iree_status_t loom_metal_air_module_add_air_metadata(
    loom_metal_air_module_t* module,
    const loom_metal_air_module_metadata_options_t* options);

typedef enum loom_metal_air_kernel_argument_kind_e {
  // Buffer pointer bound at a [[buffer(N)]] slot.
  LOOM_METAL_AIR_KERNEL_ARGUMENT_BUFFER = 0,
  // Builtin input such as air.thread_position_in_grid.
  LOOM_METAL_AIR_KERNEL_ARGUMENT_BUILTIN = 1,
} loom_metal_air_kernel_argument_kind_t;

typedef enum loom_metal_air_buffer_access_e {
  LOOM_METAL_AIR_BUFFER_ACCESS_READ = 0,
  LOOM_METAL_AIR_BUFFER_ACCESS_READ_WRITE = 1,
} loom_metal_air_buffer_access_t;

// One kernel parameter, in parameter order.
typedef struct loom_metal_air_kernel_argument_t {
  loom_metal_air_kernel_argument_kind_t kind;
  // BUILTIN: AIR builtin key, e.g. "air.thread_position_in_grid".
  iree_string_view_t builtin;
  // BUFFER: [[buffer(N)]] slot written as air.location_index.
  uint32_t location_index;
  // BUFFER: access qualifier; Apple writes READ for `const` pointees and
  // READ_WRITE otherwise.
  loom_metal_air_buffer_access_t access;
  // BUFFER: pointer address space (DEVICE or CONSTANT).
  uint32_t address_space;
  // BUFFER: byte size and alignment of the pointee type.
  uint32_t type_size;
  uint32_t type_align;
  // BUFFER: byte size of a reference binding (`constant T&`), written as
  // air.buffer_size; zero omits it.
  uint32_t buffer_size;
  // MSL spelling of the pointee or builtin type, e.g. "float", "uint3".
  iree_string_view_t type_name;
  // Parameter name.
  iree_string_view_t name;
  // BUFFER: appends air.arg_unused, as Apple does for unreferenced buffers.
  bool unused;
} loom_metal_air_kernel_argument_t;

// Appends |kernel| to !air.kernel as Apple writes it:
//   !{fn, !{}, !{arg nodes...}[, !{!"air.max_work_group_size", i32 N}]}
// Buffer arg node:
//   !{i32 idx, !"air.buffer", [!"air.buffer_size", i32 B,]
//     !"air.location_index", i32 slot, i32 1, !"air.read"|"air.read_write",
//     !"air.address_space", i32 AS, !"air.arg_type_size", i32 S,
//     !"air.arg_type_align_size", i32 A, !"air.arg_type_name", !"T",
//     !"air.arg_name", !"name"[, !"air.arg_unused"]}
// Builtin arg node:
//   !{i32 idx, !"air.<builtin>", !"air.arg_type_name", !"T",
//     !"air.arg_name", !"name"}
// |max_work_group_size| of zero omits the fourth operand. Apple also writes
// the limit as the function attribute "max-work-group-size"="N", which the
// runtime honors over the metadata; callers put it in the kernel's attribute
// list.
iree_status_t loom_metal_air_module_add_kernel(
    loom_metal_air_module_t* module, loom_metal_air_value_t kernel,
    const loom_metal_air_kernel_argument_t* arguments,
    iree_host_size_t argument_count, uint32_t max_work_group_size);

//===----------------------------------------------------------------------===//
// Serialization
//===----------------------------------------------------------------------===//

// Serializes the module as a complete wrapped AIR bitcode file padded to 16
// bytes. |out_contents| is owned by |allocator|. The module is unchanged and
// may be serialized again.
iree_status_t loom_metal_air_module_serialize(
    const loom_metal_air_module_t* module, iree_allocator_t allocator,
    iree_byte_span_t* out_contents);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_EMIT_METAL_AIR_MODULE_H_
