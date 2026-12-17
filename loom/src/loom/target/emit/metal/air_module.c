// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/emit/metal/air_module.h"

#include <string.h>

#include "loom/target/emit/metal/bitstream_writer.h"

//===----------------------------------------------------------------------===//
// LLVM 15 bitcode vocabulary
//===----------------------------------------------------------------------===//

enum {
  LOOM_METAL_AIR_BLOCK_MODULE = 8,
  LOOM_METAL_AIR_BLOCK_PARAMATTR = 9,
  LOOM_METAL_AIR_BLOCK_PARAMATTR_GROUP = 10,
  LOOM_METAL_AIR_BLOCK_CONSTANTS = 11,
  LOOM_METAL_AIR_BLOCK_FUNCTION = 12,
  LOOM_METAL_AIR_BLOCK_IDENTIFICATION = 13,
  LOOM_METAL_AIR_BLOCK_VALUE_SYMTAB = 14,
  LOOM_METAL_AIR_BLOCK_METADATA = 15,
  LOOM_METAL_AIR_BLOCK_TYPE = 17,
  LOOM_METAL_AIR_BLOCK_OPERAND_BUNDLE_TAGS = 21,
  LOOM_METAL_AIR_BLOCK_METADATA_KIND = 22,
  LOOM_METAL_AIR_BLOCK_STRTAB = 23,
  LOOM_METAL_AIR_BLOCK_SYNC_SCOPE_NAMES = 26,
};

enum {
  LOOM_METAL_AIR_IDENTIFICATION_STRING = 1,
  LOOM_METAL_AIR_IDENTIFICATION_EPOCH = 2,
};

enum {
  LOOM_METAL_AIR_MODULE_VERSION = 1,
  LOOM_METAL_AIR_MODULE_TRIPLE = 2,
  LOOM_METAL_AIR_MODULE_DATALAYOUT = 3,
  LOOM_METAL_AIR_MODULE_SECTIONNAME = 5,
  LOOM_METAL_AIR_MODULE_GLOBALVAR = 7,
  LOOM_METAL_AIR_MODULE_FUNCTION = 8,
  LOOM_METAL_AIR_MODULE_VSTOFFSET = 13,
  LOOM_METAL_AIR_MODULE_SOURCE_FILENAME = 16,
};

enum {
  LOOM_METAL_AIR_TYPE_CODE_NUMENTRY = 1,
  LOOM_METAL_AIR_TYPE_CODE_VOID = 2,
  LOOM_METAL_AIR_TYPE_CODE_FLOAT = 3,
  LOOM_METAL_AIR_TYPE_CODE_DOUBLE = 4,
  LOOM_METAL_AIR_TYPE_CODE_LABEL = 5,
  LOOM_METAL_AIR_TYPE_CODE_OPAQUE = 6,
  LOOM_METAL_AIR_TYPE_CODE_INTEGER = 7,
  LOOM_METAL_AIR_TYPE_CODE_POINTER = 8,
  LOOM_METAL_AIR_TYPE_CODE_HALF = 10,
  LOOM_METAL_AIR_TYPE_CODE_ARRAY = 11,
  LOOM_METAL_AIR_TYPE_CODE_VECTOR = 12,
  LOOM_METAL_AIR_TYPE_CODE_METADATA = 16,
  LOOM_METAL_AIR_TYPE_CODE_STRUCT_ANON = 18,
  LOOM_METAL_AIR_TYPE_CODE_STRUCT_NAME = 19,
  LOOM_METAL_AIR_TYPE_CODE_FUNCTION = 21,
  LOOM_METAL_AIR_TYPE_CODE_BFLOAT = 23,
};

enum {
  LOOM_METAL_AIR_PARAMATTR_CODE_ENTRY = 2,
  LOOM_METAL_AIR_PARAMATTR_GROUP_CODE_ENTRY = 3,
};

// Function position of an attribute group.
#define LOOM_METAL_AIR_ATTRIBUTE_INDEX_FUNCTION 0xFFFFFFFFu

enum {
  LOOM_METAL_AIR_CST_SETTYPE = 1,
  LOOM_METAL_AIR_CST_NULL = 2,
  LOOM_METAL_AIR_CST_UNDEF = 3,
  LOOM_METAL_AIR_CST_INTEGER = 4,
  LOOM_METAL_AIR_CST_FLOAT = 6,
  LOOM_METAL_AIR_CST_AGGREGATE = 7,
  LOOM_METAL_AIR_CST_DATA = 22,
  LOOM_METAL_AIR_CST_POISON = 26,
};

enum {
  LOOM_METAL_AIR_METADATA_VALUE = 2,
  LOOM_METAL_AIR_METADATA_NODE = 3,
  LOOM_METAL_AIR_METADATA_NAME = 4,
  LOOM_METAL_AIR_METADATA_KIND = 6,
  LOOM_METAL_AIR_METADATA_NAMED_NODE = 10,
  LOOM_METAL_AIR_METADATA_STRINGS = 35,
};

enum {
  LOOM_METAL_AIR_FUNC_DECLAREBLOCKS = 1,
  LOOM_METAL_AIR_FUNC_BINOP = 2,
  LOOM_METAL_AIR_FUNC_CAST = 3,
  LOOM_METAL_AIR_FUNC_EXTRACTELT = 6,
  LOOM_METAL_AIR_FUNC_INSERTELT = 7,
  LOOM_METAL_AIR_FUNC_SHUFFLEVEC = 8,
  LOOM_METAL_AIR_FUNC_RET = 10,
  LOOM_METAL_AIR_FUNC_BR = 11,
  LOOM_METAL_AIR_FUNC_UNREACHABLE = 15,
  LOOM_METAL_AIR_FUNC_PHI = 16,
  LOOM_METAL_AIR_FUNC_ALLOCA = 19,
  LOOM_METAL_AIR_FUNC_LOAD = 20,
  LOOM_METAL_AIR_FUNC_EXTRACTVAL = 26,
  LOOM_METAL_AIR_FUNC_INSERTVAL = 27,
  LOOM_METAL_AIR_FUNC_CMP2 = 28,
  LOOM_METAL_AIR_FUNC_VSELECT = 29,
  LOOM_METAL_AIR_FUNC_CALL = 34,
  LOOM_METAL_AIR_FUNC_GEP = 43,
  LOOM_METAL_AIR_FUNC_STORE = 44,
  LOOM_METAL_AIR_FUNC_UNOP = 56,
  LOOM_METAL_AIR_FUNC_FREEZE = 58,
};

// ALLOCA record flag bits beside the low five alignment bits.
enum {
  LOOM_METAL_AIR_ALLOCA_EXPLICIT_TYPE_BIT = 6,
};

// CALL record flag bits.
enum {
  LOOM_METAL_AIR_CALL_TAIL_BIT = 0,
  LOOM_METAL_AIR_CALL_EXPLICIT_TYPE_BIT = 15,
  LOOM_METAL_AIR_CALL_FMF_BIT = 17,
};

enum {
  LOOM_METAL_AIR_VST_FNENTRY = 3,
  LOOM_METAL_AIR_STRTAB_BLOB = 1,
  LOOM_METAL_AIR_SYNC_SCOPE_NAME = 1,
  LOOM_METAL_AIR_OPERAND_BUNDLE_TAG = 1,
};

// Fixed metadata kinds, operand bundle tags and sync scopes, in the order
// Apple's compiler writes them.
static const char* const loom_metal_air_metadata_kind_names[] = {
    "dbg",
    "tbaa",
    "prof",
    "fpmath",
    "range",
    "tbaa.struct",
    "invariant.load",
    "alias.scope",
    "noalias",
    "nontemporal",
    "llvm.mem.parallel_loop_access",
    "nonnull",
    "dereferenceable",
    "dereferenceable_or_null",
    "make.implicit",
    "unpredictable",
    "invariant.group",
    "align",
    "llvm.loop",
    "type",
    "section_prefix",
    "absolute_symbol",
    "associated",
    "callees",
    "irr_loop",
    "llvm.access.group",
    "callback",
    "llvm.preserve.access.index",
    "vcall_visibility",
    "noundef",
    "annotation",
};

static const char* const loom_metal_air_operand_bundle_tags[] = {
    "deopt",          "funclet", "gc-transition",
    "cfguardtarget",  "preallocated", "gc-live",
    "clang.arc.attachedcall", "ptrauth",
};

static const char* const loom_metal_air_sync_scope_names[] = {
    "singlethread",
    "",
};

// Byte offset of the bitcode magic in a wrapped file. Function and symbol
// table offsets count 32-bit words from the magic.
#define LOOM_METAL_AIR_MAGIC_BIT_OFFSET \
  ((uint64_t)LOOM_METAL_BITCODE_WRAPPER_HEADER_SIZE * 8)

// Darwin wrapper cputype Apple writes for AIR.
#define LOOM_METAL_AIR_WRAPPER_CPU_TYPE 0xFFFFFFFFu

//===----------------------------------------------------------------------===//
// Records
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_type_record_t {
  loom_metal_air_type_kind_t kind;
  // Element, pointee or result type.
  loom_metal_air_type_t element;
  // Bit width, element count, address space, parameter or member count.
  uint64_t count;
  // Offset of function parameter or structure member types in |operands|.
  uint32_t param_offset;
  // Struct name for LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT.
  iree_string_view_t name;
} loom_metal_air_type_record_t;

typedef enum loom_metal_air_value_kind_e {
  LOOM_METAL_AIR_VALUE_CONSTANT = 0,
  LOOM_METAL_AIR_VALUE_GLOBAL,
  LOOM_METAL_AIR_VALUE_FUNCTION,
  LOOM_METAL_AIR_VALUE_PARAMETER,
  LOOM_METAL_AIR_VALUE_INSTRUCTION,
} loom_metal_air_value_kind_t;

typedef enum loom_metal_air_constant_kind_e {
  LOOM_METAL_AIR_CONSTANT_INT = 0,
  LOOM_METAL_AIR_CONSTANT_FLOAT,
  LOOM_METAL_AIR_CONSTANT_UNDEF,
  LOOM_METAL_AIR_CONSTANT_POISON,
  LOOM_METAL_AIR_CONSTANT_NULL,
  LOOM_METAL_AIR_CONSTANT_AGGREGATE,
} loom_metal_air_constant_kind_t;

typedef struct loom_metal_air_value_record_t {
  loom_metal_air_value_kind_t kind;
  // Constant kind for constants.
  loom_metal_air_constant_kind_t constant_kind;
  loom_metal_air_type_t type;
  // Global, function, parameter or instruction ordinal; for aggregate
  // constants the offset of the elements in |operands|.
  uint32_t index;
  // Integer or floating bits; for aggregate constants the element count.
  uint64_t payload;
} loom_metal_air_value_record_t;

typedef struct loom_metal_air_global_record_t {
  loom_metal_air_value_t value;
  iree_string_view_t name;
  loom_metal_air_type_t value_type;
  uint32_t address_space;
  loom_metal_air_value_t initializer;
  uint32_t alignment;
  bool is_constant;
  loom_metal_air_linkage_t linkage;
} loom_metal_air_global_record_t;

typedef struct loom_metal_air_function_record_t {
  loom_metal_air_value_t value;
  iree_string_view_t name;
  loom_metal_air_type_t function_type;
  loom_metal_air_attribute_list_t attributes;
  bool is_definition;
  // Declaration placed in the "air.externally_defined" section, which Apple's
  // pipeline compiler resolves (Metal 4 tensor operations).
  bool is_externally_defined;
  // Handle of parameter 0; parameters have consecutive handles.
  loom_metal_air_value_t first_parameter;
  // Blocks of a definition in layout order, as a linked list of handles.
  loom_metal_air_block_t first_block;
  loom_metal_air_block_t last_block;
  uint32_t block_count;
} loom_metal_air_function_record_t;

typedef struct loom_metal_air_block_record_t {
  // Owning function ordinal.
  uint32_t function;
  // Position in the function's layout; the bitcode block id.
  uint32_t ordinal;
  loom_metal_air_block_t next;
  // Instruction indices + 1 of the first, last and last phi instruction.
  uint32_t first_instruction;
  uint32_t last_instruction;
  uint32_t last_phi;
} loom_metal_air_block_record_t;

typedef enum loom_metal_air_opcode_e {
  LOOM_METAL_AIR_OP_BINOP = 0,
  LOOM_METAL_AIR_OP_FNEG,
  LOOM_METAL_AIR_OP_CAST,
  LOOM_METAL_AIR_OP_CMP,
  LOOM_METAL_AIR_OP_SELECT,
  LOOM_METAL_AIR_OP_EXTRACT_ELEMENT,
  LOOM_METAL_AIR_OP_INSERT_ELEMENT,
  LOOM_METAL_AIR_OP_SHUFFLE_VECTOR,
  LOOM_METAL_AIR_OP_EXTRACT_VALUE,
  LOOM_METAL_AIR_OP_INSERT_VALUE,
  LOOM_METAL_AIR_OP_GEP,
  LOOM_METAL_AIR_OP_LOAD,
  LOOM_METAL_AIR_OP_STORE,
  LOOM_METAL_AIR_OP_ALLOCA,
  LOOM_METAL_AIR_OP_CALL,
  LOOM_METAL_AIR_OP_PHI,
  LOOM_METAL_AIR_OP_FREEZE,
  LOOM_METAL_AIR_OP_BR,
  LOOM_METAL_AIR_OP_COND_BR,
  LOOM_METAL_AIR_OP_RET,
  LOOM_METAL_AIR_OP_UNREACHABLE,
} loom_metal_air_opcode_t;

// Operand layout by opcode (handles in |operands|):
//   BINOP [lhs, rhs]; FNEG/CAST/FREEZE [x]; CMP [lhs, rhs];
//   SELECT [cond, true, false]; EXTRACT_ELEMENT [vector, index];
//   INSERT_ELEMENT [vector, element, index]; SHUFFLE_VECTOR [lhs, rhs, mask];
//   EXTRACT_VALUE [aggregate]; INSERT_VALUE [aggregate, element], member
//   index in |sub|;
//   GEP [pointer, indices...]; LOAD [pointer]; STORE [value, pointer];
//   ALLOCA [element count];
//   CALL [callee, args...]; BR [target]; COND_BR [cond, true, false];
//   RET [] or [value]. PHI edges live in |phi_edges|.
typedef struct loom_metal_air_instruction_record_t {
  loom_metal_air_opcode_t opcode;
  // Binop code, cast code or predicate.
  uint32_t sub;
  // Binop flags or fast-math flags; GEP inbounds; CALL tail.
  uint32_t flags;
  // Result value, or NONE.
  loom_metal_air_value_t result;
  loom_metal_air_block_t block;
  // Next instruction index + 1 within the block.
  uint32_t next;
  // Operand offset and count in |operands|; for PHI the first edge index + 1
  // and the edge count.
  uint32_t operand_offset;
  uint32_t operand_count;
  // LOAD/STORE/ALLOCA alignment; GEP source element type; CALL attribute list
  // and fast-math flags in |flags| with tail in |sub|; PHI last edge index + 1.
  uint32_t aux;
} loom_metal_air_instruction_record_t;

typedef struct loom_metal_air_phi_edge_t {
  loom_metal_air_value_t value;
  loom_metal_air_block_t block;
  // Next edge index + 1.
  uint32_t next;
} loom_metal_air_phi_edge_t;

typedef struct loom_metal_air_stored_attribute_t {
  loom_metal_air_attribute_kind_t kind;
  uint64_t int_value;
  iree_string_view_t key;
  iree_string_view_t value;
} loom_metal_air_stored_attribute_t;

typedef struct loom_metal_air_span_record_t {
  uint32_t offset;
  uint32_t count;
} loom_metal_air_span_record_t;

typedef enum loom_metal_air_metadata_kind_e {
  LOOM_METAL_AIR_MD_STRING = 0,
  LOOM_METAL_AIR_MD_VALUE,
  LOOM_METAL_AIR_MD_NODE,
} loom_metal_air_metadata_kind_t;

typedef struct loom_metal_air_metadata_record_t {
  loom_metal_air_metadata_kind_t kind;
  iree_string_view_t string;
  loom_metal_air_value_t value;
  uint32_t operand_offset;
  uint32_t operand_count;
} loom_metal_air_metadata_record_t;

typedef struct loom_metal_air_named_metadata_t {
  iree_string_view_t name;
  // Metadata handles.
  loom_metal_air_table_t operands;
} loom_metal_air_named_metadata_t;

#define LOOM_METAL_AIR_AT(table, type, index) \
  (((type*)(table)->data)[(index)])

//===----------------------------------------------------------------------===//
// Storage
//===----------------------------------------------------------------------===//

void loom_metal_air_module_initialize(iree_arena_block_pool_t* block_pool,
                                      loom_metal_air_module_t* out_module) {
  memset(out_module, 0, sizeof(*out_module));
  iree_arena_initialize(block_pool, &out_module->arena);
  out_module->triple = iree_make_cstring_view(LOOM_METAL_AIR_TRIPLE_MACOS26);
  out_module->datalayout = iree_make_cstring_view(LOOM_METAL_AIR_DATALAYOUT);
}

void loom_metal_air_module_deinitialize(loom_metal_air_module_t* module) {
  if (!module || !module->arena.block_pool) {
    return;
  }
  iree_arena_deinitialize(&module->arena);
  memset(module, 0, sizeof(*module));
}

static iree_status_t loom_metal_air_table_reserve(
    loom_metal_air_module_t* module, loom_metal_air_table_t* table,
    iree_host_size_t additional, iree_host_size_t element_size) {
  if (additional <= (iree_host_size_t)(table->capacity - table->count)) {
    return iree_ok_status();
  }
  const uint64_t needed = (uint64_t)table->count + additional;
  if (needed > UINT32_MAX / 2) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "AIR module table exceeds 2^31 entries");
  }
  uint64_t capacity = iree_max(table->capacity, 16u);
  while (capacity < needed) {
    capacity *= 2;
  }
  void* data = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, (iree_host_size_t)capacity * element_size, &data));
  if (table->count) {
    memcpy(data, table->data, (iree_host_size_t)table->count * element_size);
  }
  table->data = data;
  table->capacity = (uint32_t)capacity;
  return iree_ok_status();
}

// Appends |count| zeroed elements and returns the index of the first.
static iree_status_t loom_metal_air_table_append(
    loom_metal_air_module_t* module, loom_metal_air_table_t* table,
    iree_host_size_t count, iree_host_size_t element_size,
    uint32_t* out_index) {
  *out_index = table->count;
  if (!count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_air_table_reserve(module, table, count, element_size));
  *out_index = table->count;
  memset((uint8_t*)table->data + (iree_host_size_t)table->count * element_size,
         0, count * element_size);
  table->count += (uint32_t)count;
  return iree_ok_status();
}

// Appends |count| uint32 operands copied from |values|.
static iree_status_t loom_metal_air_append_operands(
    loom_metal_air_module_t* module, loom_metal_air_table_t* table,
    const uint32_t* values, iree_host_size_t count, uint32_t* out_offset) {
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(module, table, count,
                                                   sizeof(uint32_t),
                                                   out_offset));
  if (count) {
    memcpy(&LOOM_METAL_AIR_AT(table, uint32_t, *out_offset), values,
           count * sizeof(uint32_t));
  }
  return iree_ok_status();
}

static iree_status_t loom_metal_air_copy_string(loom_metal_air_module_t* module,
                                                iree_string_view_t string,
                                                iree_string_view_t* out_copy) {
  *out_copy = iree_string_view_empty();
  if (!string.size) {
    return iree_ok_status();
  }
  char* data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&module->arena, string.size, (void**)&data));
  memcpy(data, string.data, string.size);
  *out_copy = iree_make_string_view(data, string.size);
  return iree_ok_status();
}

iree_status_t loom_metal_air_module_set_source_filename(
    loom_metal_air_module_t* module, iree_string_view_t filename) {
  return loom_metal_air_copy_string(module, filename,
                                    &module->source_filename);
}

//===----------------------------------------------------------------------===//
// Interning index
//===----------------------------------------------------------------------===//

static inline uint64_t loom_metal_air_hash_mix(uint64_t hash, uint64_t value) {
  hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
  hash *= 0xFF51AFD7ED558CCDull;
  return hash ^ (hash >> 33);
}

static uint64_t loom_metal_air_hash_bytes(uint64_t hash,
                                          iree_string_view_t bytes) {
  hash = loom_metal_air_hash_mix(hash, bytes.size);
  for (iree_host_size_t i = 0; i < bytes.size; ++i) {
    hash = (hash ^ (uint8_t)bytes.data[i]) * 0x100000001B3ull;
  }
  return hash;
}

static uint64_t loom_metal_air_hash_u32s(uint64_t hash, const uint32_t* values,
                                         iree_host_size_t count) {
  hash = loom_metal_air_hash_mix(hash, count);
  for (iree_host_size_t i = 0; i < count; ++i) {
    hash = loom_metal_air_hash_mix(hash, values[i]);
  }
  return hash;
}

typedef bool (*loom_metal_air_index_equal_fn_t)(
    const loom_metal_air_module_t* module, uint32_t element, const void* key);

static inline uint32_t loom_metal_air_index_fold(uint64_t hash) {
  return (uint32_t)(hash ^ (hash >> 32));
}

static bool loom_metal_air_index_find(const loom_metal_air_module_t* module,
                                      const loom_metal_air_index_t* index,
                                      uint64_t hash,
                                      loom_metal_air_index_equal_fn_t equal,
                                      const void* key, uint32_t* out_element) {
  if (!index->capacity) {
    return false;
  }
  const uint32_t folded = loom_metal_air_index_fold(hash);
  const uint32_t mask = index->capacity - 1;
  for (uint32_t slot = folded & mask;; slot = (slot + 1) & mask) {
    const uint64_t entry = index->slots[slot];
    if (!entry) {
      return false;
    }
    if ((uint32_t)(entry >> 32) == folded &&
        equal(module, (uint32_t)entry - 1, key)) {
      *out_element = (uint32_t)entry - 1;
      return true;
    }
  }
}

static void loom_metal_air_index_place(uint64_t* slots, uint32_t capacity,
                                       uint64_t entry) {
  const uint32_t mask = capacity - 1;
  uint32_t slot = (uint32_t)(entry >> 32) & mask;
  while (slots[slot]) {
    slot = (slot + 1) & mask;
  }
  slots[slot] = entry;
}

static iree_status_t loom_metal_air_index_insert(
    loom_metal_air_module_t* module, loom_metal_air_index_t* index,
    uint64_t hash, uint32_t element) {
  if ((index->count + 1) * 2 > index->capacity) {
    const uint32_t capacity = index->capacity ? index->capacity * 2 : 64;
    uint64_t* slots = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        &module->arena, capacity * sizeof(uint64_t), (void**)&slots));
    memset(slots, 0, capacity * sizeof(uint64_t));
    for (uint32_t i = 0; i < index->capacity; ++i) {
      if (index->slots[i]) {
        loom_metal_air_index_place(slots, capacity, index->slots[i]);
      }
    }
    index->slots = slots;
    index->capacity = capacity;
  }
  loom_metal_air_index_place(
      index->slots, index->capacity,
      ((uint64_t)loom_metal_air_index_fold(hash) << 32) | (element + 1));
  ++index->count;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

static inline const loom_metal_air_type_record_t* loom_metal_air_type_at(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  IREE_ASSERT(type != LOOM_METAL_AIR_NONE && type <= module->types.count);
  return &LOOM_METAL_AIR_AT(&module->types, loom_metal_air_type_record_t,
                            type - 1);
}

typedef struct loom_metal_air_type_key_t {
  loom_metal_air_type_kind_t kind;
  loom_metal_air_type_t element;
  uint64_t count;
  const loom_metal_air_type_t* params;
  iree_string_view_t name;
} loom_metal_air_type_key_t;

static uint64_t loom_metal_air_type_key_hash(
    const loom_metal_air_type_key_t* key) {
  uint64_t hash = loom_metal_air_hash_mix(key->kind, key->element);
  hash = loom_metal_air_hash_mix(hash, key->count);
  if (key->kind == LOOM_METAL_AIR_TYPE_FUNCTION ||
      key->kind == LOOM_METAL_AIR_TYPE_STRUCT) {
    hash = loom_metal_air_hash_u32s(hash, key->params,
                                    (iree_host_size_t)key->count);
  } else if (key->kind == LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT) {
    hash = loom_metal_air_hash_bytes(hash, key->name);
  }
  return hash;
}

static bool loom_metal_air_type_equal(const loom_metal_air_module_t* module,
                                      uint32_t element, const void* opaque) {
  const loom_metal_air_type_key_t* key = opaque;
  const loom_metal_air_type_record_t* record = &LOOM_METAL_AIR_AT(
      &module->types, loom_metal_air_type_record_t, element);
  if (record->kind != key->kind || record->element != key->element ||
      record->count != key->count) {
    return false;
  }
  if ((key->kind == LOOM_METAL_AIR_TYPE_FUNCTION ||
       key->kind == LOOM_METAL_AIR_TYPE_STRUCT) &&
      key->count) {
    return memcmp(&LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                                     record->param_offset),
                  key->params, (iree_host_size_t)key->count *
                                   sizeof(uint32_t)) == 0;
  }
  if (key->kind == LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT) {
    return iree_string_view_equal(record->name, key->name);
  }
  return true;
}

static iree_status_t loom_metal_air_type_intern(
    loom_metal_air_module_t* module, const loom_metal_air_type_key_t* key,
    loom_metal_air_type_t* out_type) {
  const uint64_t hash = loom_metal_air_type_key_hash(key);
  uint32_t element = 0;
  if (loom_metal_air_index_find(module, &module->type_index, hash,
                                loom_metal_air_type_equal, key, &element)) {
    *out_type = element + 1;
    return iree_ok_status();
  }
  uint32_t param_offset = 0;
  if (key->kind == LOOM_METAL_AIR_TYPE_FUNCTION ||
      key->kind == LOOM_METAL_AIR_TYPE_STRUCT) {
    IREE_RETURN_IF_ERROR(loom_metal_air_append_operands(
        module, &module->operands, key->params, (iree_host_size_t)key->count,
        &param_offset));
  }
  iree_string_view_t copied_name = iree_string_view_empty();
  if (key->kind == LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT) {
    IREE_RETURN_IF_ERROR(
        loom_metal_air_copy_string(module, key->name, &copied_name));
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->types, 1, sizeof(loom_metal_air_type_record_t),
      &element));
  loom_metal_air_type_record_t* record = &LOOM_METAL_AIR_AT(
      &module->types, loom_metal_air_type_record_t, element);
  record->kind = key->kind;
  record->element = key->element;
  record->count = key->count;
  record->param_offset = param_offset;
  record->name = copied_name;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_index_insert(module, &module->type_index, hash, element));
  *out_type = element + 1;
  return iree_ok_status();
}

iree_status_t loom_metal_air_type_get(loom_metal_air_module_t* module,
                                      loom_metal_air_type_kind_t kind,
                                      loom_metal_air_type_t* out_type) {
  IREE_ASSERT(kind != LOOM_METAL_AIR_TYPE_INTEGER &&
              kind != LOOM_METAL_AIR_TYPE_VECTOR &&
              kind != LOOM_METAL_AIR_TYPE_ARRAY &&
              kind != LOOM_METAL_AIR_TYPE_POINTER &&
              kind != LOOM_METAL_AIR_TYPE_FUNCTION &&
              kind != LOOM_METAL_AIR_TYPE_STRUCT &&
              kind != LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT);
  loom_metal_air_type_key_t key = {
      kind, LOOM_METAL_AIR_NONE, 0, NULL, iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_integer(loom_metal_air_module_t* module,
                                          uint32_t bit_width,
                                          loom_metal_air_type_t* out_type) {
  IREE_ASSERT(bit_width >= 1 && bit_width <= 64);
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_INTEGER,
                                   LOOM_METAL_AIR_NONE, bit_width, NULL,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_vector(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t element_type,
                                         uint32_t element_count,
                                         loom_metal_air_type_t* out_type) {
  IREE_ASSERT(element_count > 0);
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_VECTOR, element_type,
                                   element_count, NULL,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_array(loom_metal_air_module_t* module,
                                        loom_metal_air_type_t element_type,
                                        uint64_t element_count,
                                        loom_metal_air_type_t* out_type) {
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_ARRAY, element_type,
                                   element_count, NULL,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_pointer(loom_metal_air_module_t* module,
                                          loom_metal_air_type_t pointee,
                                          uint32_t address_space,
                                          loom_metal_air_type_t* out_type) {
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_POINTER, pointee,
                                   address_space, NULL,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_function(
    loom_metal_air_module_t* module, loom_metal_air_type_t result,
    const loom_metal_air_type_t* params, iree_host_size_t param_count,
    loom_metal_air_type_t* out_type) {
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_FUNCTION, result,
                                   param_count, params,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_struct(loom_metal_air_module_t* module,
                                         const loom_metal_air_type_t* members,
                                         iree_host_size_t member_count,
                                         loom_metal_air_type_t* out_type) {
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_STRUCT,
                                   LOOM_METAL_AIR_NONE, member_count, members,
                                   iree_string_view_empty()};
  return loom_metal_air_type_intern(module, &key, out_type);
}

iree_status_t loom_metal_air_type_opaque_struct(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t* out_type) {
  IREE_ASSERT(name.size > 0);
  loom_metal_air_type_key_t key = {LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT,
                                   LOOM_METAL_AIR_NONE, 0, NULL, name};
  return loom_metal_air_type_intern(module, &key, out_type);
}

loom_metal_air_type_t loom_metal_air_type_struct_member(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type,
    uint32_t index) {
  const loom_metal_air_type_record_t* record =
      loom_metal_air_type_at(module, type);
  IREE_ASSERT(record->kind == LOOM_METAL_AIR_TYPE_STRUCT);
  IREE_ASSERT_LT((uint64_t)index, record->count);
  return LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                           record->param_offset + index);
}

loom_metal_air_type_kind_t loom_metal_air_type_kind(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  return loom_metal_air_type_at(module, type)->kind;
}

uint64_t loom_metal_air_type_count(const loom_metal_air_module_t* module,
                                   loom_metal_air_type_t type) {
  return loom_metal_air_type_at(module, type)->count;
}

loom_metal_air_type_t loom_metal_air_type_element(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  return loom_metal_air_type_at(module, type)->element;
}

IREE_ATTRIBUTE_UNUSED static bool loom_metal_air_type_is_floating(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  const loom_metal_air_type_record_t* record =
      loom_metal_air_type_at(module, type);
  if (record->kind == LOOM_METAL_AIR_TYPE_VECTOR) {
    record = loom_metal_air_type_at(module, record->element);
  }
  return record->kind == LOOM_METAL_AIR_TYPE_HALF ||
         record->kind == LOOM_METAL_AIR_TYPE_BFLOAT ||
         record->kind == LOOM_METAL_AIR_TYPE_FLOAT ||
         record->kind == LOOM_METAL_AIR_TYPE_DOUBLE;
}

static const loom_metal_air_type_t* loom_metal_air_function_type_params(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  const loom_metal_air_type_record_t* record =
      loom_metal_air_type_at(module, type);
  IREE_ASSERT(record->kind == LOOM_METAL_AIR_TYPE_FUNCTION);
  return &LOOM_METAL_AIR_AT(&module->operands, uint32_t, record->param_offset);
}

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

static inline const loom_metal_air_value_record_t* loom_metal_air_value_at(
    const loom_metal_air_module_t* module, loom_metal_air_value_t value) {
  IREE_ASSERT(value != LOOM_METAL_AIR_NONE && value <= module->values.count);
  return &LOOM_METAL_AIR_AT(&module->values, loom_metal_air_value_record_t,
                            value - 1);
}

loom_metal_air_type_t loom_metal_air_value_type(
    const loom_metal_air_module_t* module, loom_metal_air_value_t value) {
  return loom_metal_air_value_at(module, value)->type;
}

static iree_status_t loom_metal_air_value_append(
    loom_metal_air_module_t* module, loom_metal_air_value_kind_t kind,
    loom_metal_air_type_t type, uint32_t index,
    loom_metal_air_value_t* out_value) {
  uint32_t element = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->values, 1, sizeof(loom_metal_air_value_record_t),
      &element));
  loom_metal_air_value_record_t* record = &LOOM_METAL_AIR_AT(
      &module->values, loom_metal_air_value_record_t, element);
  record->kind = kind;
  record->type = type;
  record->index = index;
  *out_value = element + 1;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_constant_key_t {
  loom_metal_air_constant_kind_t kind;
  loom_metal_air_type_t type;
  uint64_t payload;
  const loom_metal_air_value_t* elements;
} loom_metal_air_constant_key_t;

static uint64_t loom_metal_air_constant_key_hash(
    const loom_metal_air_constant_key_t* key) {
  uint64_t hash = loom_metal_air_hash_mix(key->kind, key->type);
  hash = loom_metal_air_hash_mix(hash, key->payload);
  if (key->kind == LOOM_METAL_AIR_CONSTANT_AGGREGATE) {
    hash = loom_metal_air_hash_u32s(hash, key->elements,
                                    (iree_host_size_t)key->payload);
  }
  return hash;
}

static bool loom_metal_air_constant_equal(const loom_metal_air_module_t* module,
                                          uint32_t element,
                                          const void* opaque) {
  const loom_metal_air_constant_key_t* key = opaque;
  const loom_metal_air_value_t value =
      LOOM_METAL_AIR_AT(&module->constants, uint32_t, element);
  const loom_metal_air_value_record_t* record =
      loom_metal_air_value_at(module, value);
  if (record->constant_kind != key->kind || record->type != key->type ||
      record->payload != key->payload) {
    return false;
  }
  if (key->kind == LOOM_METAL_AIR_CONSTANT_AGGREGATE && key->payload) {
    return memcmp(&LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                                     record->index),
                  key->elements, (iree_host_size_t)key->payload *
                                     sizeof(uint32_t)) == 0;
  }
  return true;
}

static iree_status_t loom_metal_air_constant_intern(
    loom_metal_air_module_t* module, const loom_metal_air_constant_key_t* key,
    loom_metal_air_value_t* out_value) {
  const uint64_t hash = loom_metal_air_constant_key_hash(key);
  uint32_t element = 0;
  if (loom_metal_air_index_find(module, &module->constant_index, hash,
                                loom_metal_air_constant_equal, key,
                                &element)) {
    *out_value = LOOM_METAL_AIR_AT(&module->constants, uint32_t, element);
    return iree_ok_status();
  }
  uint32_t element_offset = 0;
  if (key->kind == LOOM_METAL_AIR_CONSTANT_AGGREGATE) {
    IREE_RETURN_IF_ERROR(loom_metal_air_append_operands(
        module, &module->operands, key->elements,
        (iree_host_size_t)key->payload, &element_offset));
  }
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_value_append(
      module, LOOM_METAL_AIR_VALUE_CONSTANT, key->type, element_offset,
      &value));
  loom_metal_air_value_record_t* record = &LOOM_METAL_AIR_AT(
      &module->values, loom_metal_air_value_record_t, value - 1);
  record->constant_kind = key->kind;
  record->payload = key->payload;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->constants, 1, sizeof(uint32_t), &element));
  LOOM_METAL_AIR_AT(&module->constants, uint32_t, element) = value;
  IREE_RETURN_IF_ERROR(loom_metal_air_index_insert(
      module, &module->constant_index, hash, element));
  *out_value = value;
  return iree_ok_status();
}

static uint64_t loom_metal_air_low_bits(uint64_t value, uint64_t bit_width) {
  return bit_width >= 64 ? value : (value & ((1ull << bit_width) - 1));
}

iree_status_t loom_metal_air_const_int(loom_metal_air_module_t* module,
                                       loom_metal_air_type_t type,
                                       uint64_t value,
                                       loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_record_t* record =
      loom_metal_air_type_at(module, type);
  IREE_ASSERT(record->kind == LOOM_METAL_AIR_TYPE_INTEGER);
  loom_metal_air_constant_key_t key = {
      LOOM_METAL_AIR_CONSTANT_INT, type,
      loom_metal_air_low_bits(value, record->count), NULL};
  return loom_metal_air_constant_intern(module, &key, out_value);
}

static uint32_t loom_metal_air_float_bit_width(loom_metal_air_type_kind_t kind) {
  switch (kind) {
    case LOOM_METAL_AIR_TYPE_HALF:
    case LOOM_METAL_AIR_TYPE_BFLOAT:
      return 16;
    case LOOM_METAL_AIR_TYPE_FLOAT:
      return 32;
    case LOOM_METAL_AIR_TYPE_DOUBLE:
      return 64;
    default:
      return 0;
  }
}

iree_status_t loom_metal_air_const_float_bits(
    loom_metal_air_module_t* module, loom_metal_air_type_t type, uint64_t bits,
    loom_metal_air_value_t* out_value) {
  const uint32_t bit_width =
      loom_metal_air_float_bit_width(loom_metal_air_type_kind(module, type));
  IREE_ASSERT(bit_width != 0);
  loom_metal_air_constant_key_t key = {
      LOOM_METAL_AIR_CONSTANT_FLOAT, type,
      loom_metal_air_low_bits(bits, bit_width), NULL};
  return loom_metal_air_constant_intern(module, &key, out_value);
}

iree_status_t loom_metal_air_const_f32(loom_metal_air_module_t* module,
                                       float value,
                                       loom_metal_air_value_t* out_value) {
  loom_metal_air_type_t type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_type_get(module, LOOM_METAL_AIR_TYPE_FLOAT, &type));
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  return loom_metal_air_const_float_bits(module, type, bits, out_value);
}

static iree_status_t loom_metal_air_const_simple(
    loom_metal_air_module_t* module, loom_metal_air_constant_kind_t kind,
    loom_metal_air_type_t type, loom_metal_air_value_t* out_value) {
  loom_metal_air_constant_key_t key = {kind, type, 0, NULL};
  return loom_metal_air_constant_intern(module, &key, out_value);
}

iree_status_t loom_metal_air_const_undef(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t type,
                                         loom_metal_air_value_t* out_value) {
  return loom_metal_air_const_simple(module, LOOM_METAL_AIR_CONSTANT_UNDEF,
                                     type, out_value);
}

iree_status_t loom_metal_air_const_poison(loom_metal_air_module_t* module,
                                          loom_metal_air_type_t type,
                                          loom_metal_air_value_t* out_value) {
  return loom_metal_air_const_simple(module, LOOM_METAL_AIR_CONSTANT_POISON,
                                     type, out_value);
}

iree_status_t loom_metal_air_const_null(loom_metal_air_module_t* module,
                                        loom_metal_air_type_t type,
                                        loom_metal_air_value_t* out_value) {
  return loom_metal_air_const_simple(module, LOOM_METAL_AIR_CONSTANT_NULL,
                                     type, out_value);
}

iree_status_t loom_metal_air_const_aggregate(
    loom_metal_air_module_t* module, loom_metal_air_type_t type,
    const loom_metal_air_value_t* elements, iree_host_size_t element_count,
    loom_metal_air_value_t* out_value) {
  IREE_ASSERT(loom_metal_air_type_kind(module, type) ==
                  LOOM_METAL_AIR_TYPE_VECTOR ||
              loom_metal_air_type_kind(module, type) ==
                  LOOM_METAL_AIR_TYPE_ARRAY);
  IREE_ASSERT_EQ(loom_metal_air_type_count(module, type),
                 (uint64_t)element_count);
  loom_metal_air_constant_key_t key = {LOOM_METAL_AIR_CONSTANT_AGGREGATE, type,
                                       element_count, elements};
  return loom_metal_air_constant_intern(module, &key, out_value);
}

iree_status_t loom_metal_air_const_splat(loom_metal_air_module_t* module,
                                         loom_metal_air_type_t vector_type,
                                         loom_metal_air_value_t element,
                                         loom_metal_air_value_t* out_value) {
  const uint32_t count =
      (uint32_t)loom_metal_air_type_count(module, vector_type);
  loom_metal_air_value_t* elements = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, count * sizeof(*elements), (void**)&elements));
  for (uint32_t i = 0; i < count; ++i) {
    elements[i] = element;
  }
  return loom_metal_air_const_aggregate(module, vector_type, elements, count,
                                        out_value);
}

//===----------------------------------------------------------------------===//
// Attributes
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_attribute_set_key_t {
  const loom_metal_air_attribute_t* attributes;
  iree_host_size_t count;
} loom_metal_air_attribute_set_key_t;

static uint64_t loom_metal_air_attribute_hash(
    uint64_t hash, loom_metal_air_attribute_kind_t kind, uint64_t int_value,
    iree_string_view_t key, iree_string_view_t value) {
  hash = loom_metal_air_hash_mix(hash, kind);
  hash = loom_metal_air_hash_mix(hash, int_value);
  hash = loom_metal_air_hash_bytes(hash, key);
  return loom_metal_air_hash_bytes(hash, value);
}

static bool loom_metal_air_attribute_set_equal(
    const loom_metal_air_module_t* module, uint32_t element,
    const void* opaque) {
  const loom_metal_air_attribute_set_key_t* key = opaque;
  const loom_metal_air_span_record_t* set = &LOOM_METAL_AIR_AT(
      &module->attribute_sets, loom_metal_air_span_record_t, element);
  if (set->count != key->count) {
    return false;
  }
  for (uint32_t i = 0; i < set->count; ++i) {
    const loom_metal_air_stored_attribute_t* stored = &LOOM_METAL_AIR_AT(
        &module->attributes, loom_metal_air_stored_attribute_t,
        set->offset + i);
    const loom_metal_air_attribute_t* attribute = &key->attributes[i];
    if (stored->kind != attribute->kind ||
        stored->int_value != attribute->int_value ||
        !iree_string_view_equal(stored->key, attribute->key) ||
        !iree_string_view_equal(stored->value, attribute->value)) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_metal_air_attribute_set(
    loom_metal_air_module_t* module,
    const loom_metal_air_attribute_t* attributes,
    iree_host_size_t attribute_count, loom_metal_air_attribute_set_t* out_set) {
  *out_set = LOOM_METAL_AIR_NONE;
  if (!attribute_count) {
    return iree_ok_status();
  }
  uint64_t hash = 0;
  for (iree_host_size_t i = 0; i < attribute_count; ++i) {
    hash = loom_metal_air_attribute_hash(hash, attributes[i].kind,
                                         attributes[i].int_value,
                                         attributes[i].key,
                                         attributes[i].value);
  }
  loom_metal_air_attribute_set_key_t key = {attributes, attribute_count};
  uint32_t element = 0;
  if (loom_metal_air_index_find(module, &module->attribute_set_index, hash,
                                loom_metal_air_attribute_set_equal, &key,
                                &element)) {
    *out_set = element + 1;
    return iree_ok_status();
  }
  uint32_t offset = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->attributes, attribute_count,
      sizeof(loom_metal_air_stored_attribute_t), &offset));
  for (iree_host_size_t i = 0; i < attribute_count; ++i) {
    loom_metal_air_stored_attribute_t* stored = &LOOM_METAL_AIR_AT(
        &module->attributes, loom_metal_air_stored_attribute_t, offset + i);
    stored->kind = attributes[i].kind;
    stored->int_value = attributes[i].int_value;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_copy_string(module, attributes[i].key, &stored->key));
    IREE_RETURN_IF_ERROR(loom_metal_air_copy_string(
        module, attributes[i].value, &stored->value));
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->attribute_sets, 1, sizeof(loom_metal_air_span_record_t),
      &element));
  loom_metal_air_span_record_t* set = &LOOM_METAL_AIR_AT(
      &module->attribute_sets, loom_metal_air_span_record_t, element);
  set->offset = offset;
  set->count = (uint32_t)attribute_count;
  IREE_RETURN_IF_ERROR(loom_metal_air_index_insert(
      module, &module->attribute_set_index, hash, element));
  *out_set = element + 1;
  return iree_ok_status();
}

typedef struct loom_metal_air_attribute_list_key_t {
  const uint32_t* sets;
  iree_host_size_t count;
} loom_metal_air_attribute_list_key_t;

static bool loom_metal_air_attribute_list_equal(
    const loom_metal_air_module_t* module, uint32_t element,
    const void* opaque) {
  const loom_metal_air_attribute_list_key_t* key = opaque;
  const loom_metal_air_span_record_t* list = &LOOM_METAL_AIR_AT(
      &module->attribute_lists, loom_metal_air_span_record_t, element);
  return list->count == key->count &&
         memcmp(&LOOM_METAL_AIR_AT(&module->attribute_list_sets, uint32_t,
                                   list->offset),
                key->sets, key->count * sizeof(uint32_t)) == 0;
}

iree_status_t loom_metal_air_attribute_list(
    loom_metal_air_module_t* module,
    loom_metal_air_attribute_set_t function_set,
    loom_metal_air_attribute_set_t result_set,
    const loom_metal_air_attribute_set_t* param_sets,
    iree_host_size_t param_count, loom_metal_air_attribute_list_t* out_list) {
  *out_list = LOOM_METAL_AIR_NONE;
  // Positions: function, result, params...; trailing empty sets are trimmed
  // so equal lists intern identically.
  iree_host_size_t count = 2 + param_count;
  while (count > 0) {
    const iree_host_size_t i = count - 1;
    const uint32_t set =
        i == 0 ? function_set : (i == 1 ? result_set : param_sets[i - 2]);
    if (set != LOOM_METAL_AIR_NONE) {
      break;
    }
    --count;
  }
  if (!count) {
    return iree_ok_status();
  }
  uint32_t* sets = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(&module->arena,
                                           count * sizeof(uint32_t),
                                           (void**)&sets));
  for (iree_host_size_t i = 0; i < count; ++i) {
    sets[i] = i == 0 ? function_set : (i == 1 ? result_set : param_sets[i - 2]);
  }
  const uint64_t hash = loom_metal_air_hash_u32s(0, sets, count);
  loom_metal_air_attribute_list_key_t key = {sets, count};
  uint32_t element = 0;
  if (loom_metal_air_index_find(module, &module->attribute_list_index, hash,
                                loom_metal_air_attribute_list_equal, &key,
                                &element)) {
    *out_list = element + 1;
    return iree_ok_status();
  }
  uint32_t offset = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_append_operands(
      module, &module->attribute_list_sets, sets, count, &offset));
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->attribute_lists, 1, sizeof(loom_metal_air_span_record_t),
      &element));
  loom_metal_air_span_record_t* list = &LOOM_METAL_AIR_AT(
      &module->attribute_lists, loom_metal_air_span_record_t, element);
  list->offset = offset;
  list->count = (uint32_t)count;
  IREE_RETURN_IF_ERROR(loom_metal_air_index_insert(
      module, &module->attribute_list_index, hash, element));
  *out_list = element + 1;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Global variables and functions
//===----------------------------------------------------------------------===//

iree_status_t loom_metal_air_module_add_global(
    loom_metal_air_module_t* module,
    const loom_metal_air_global_options_t* options,
    loom_metal_air_value_t* out_global) {
  loom_metal_air_type_t pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      module, options->value_type, options->address_space, &pointer_type));
  uint32_t ordinal = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->globals, 1, sizeof(loom_metal_air_global_record_t),
      &ordinal));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_value_append(
      module, LOOM_METAL_AIR_VALUE_GLOBAL, pointer_type, ordinal, &value));
  loom_metal_air_global_record_t* record = &LOOM_METAL_AIR_AT(
      &module->globals, loom_metal_air_global_record_t, ordinal);
  record->value = value;
  record->value_type = options->value_type;
  record->address_space = options->address_space;
  record->initializer = options->initializer;
  record->alignment = options->alignment;
  record->is_constant = options->is_constant;
  record->linkage = options->linkage;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_copy_string(module, options->name, &record->name));
  *out_global = value;
  return iree_ok_status();
}

static bool loom_metal_air_function_name_equal(
    const loom_metal_air_module_t* module, uint32_t element,
    const void* opaque) {
  const iree_string_view_t* name = opaque;
  return iree_string_view_equal(
      LOOM_METAL_AIR_AT(&module->functions, loom_metal_air_function_record_t,
                        element)
          .name,
      *name);
}

static bool loom_metal_air_function_lookup(
    const loom_metal_air_module_t* module, iree_string_view_t name,
    uint32_t* out_ordinal) {
  return loom_metal_air_index_find(
      module, &module->function_index, loom_metal_air_hash_bytes(0, name),
      loom_metal_air_function_name_equal, &name, out_ordinal);
}

static iree_status_t loom_metal_air_function_create(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes, bool is_definition,
    loom_metal_air_value_t* out_function) {
  loom_metal_air_type_t pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      module, function_type, LOOM_METAL_AIR_ADDRESS_SPACE_PRIVATE,
      &pointer_type));
  uint32_t ordinal = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->functions, 1, sizeof(loom_metal_air_function_record_t),
      &ordinal));
  loom_metal_air_value_t value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_value_append(
      module, LOOM_METAL_AIR_VALUE_FUNCTION, pointer_type, ordinal, &value));
  iree_string_view_t name_copy = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_metal_air_copy_string(module, name, &name_copy));
  loom_metal_air_value_t first_parameter = LOOM_METAL_AIR_NONE;
  if (is_definition) {
    const uint32_t param_count =
        (uint32_t)loom_metal_air_type_count(module, function_type);
    const loom_metal_air_type_t* params =
        loom_metal_air_function_type_params(module, function_type);
    for (uint32_t i = 0; i < param_count; ++i) {
      loom_metal_air_value_t parameter = LOOM_METAL_AIR_NONE;
      IREE_RETURN_IF_ERROR(loom_metal_air_value_append(
          module, LOOM_METAL_AIR_VALUE_PARAMETER, params[i], i, &parameter));
      if (i == 0) {
        first_parameter = parameter;
      }
    }
  }
  loom_metal_air_function_record_t* record = &LOOM_METAL_AIR_AT(
      &module->functions, loom_metal_air_function_record_t, ordinal);
  record->value = value;
  record->name = name_copy;
  record->function_type = function_type;
  record->attributes = attributes;
  record->is_definition = is_definition;
  record->first_parameter = first_parameter;
  IREE_RETURN_IF_ERROR(loom_metal_air_index_insert(
      module, &module->function_index, loom_metal_air_hash_bytes(0, name),
      ordinal));
  *out_function = value;
  return iree_ok_status();
}

iree_status_t loom_metal_air_module_get_or_declare_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function) {
  uint32_t ordinal = 0;
  if (loom_metal_air_function_lookup(module, name, &ordinal)) {
    const loom_metal_air_function_record_t* record = &LOOM_METAL_AIR_AT(
        &module->functions, loom_metal_air_function_record_t, ordinal);
    IREE_ASSERT_EQ(record->function_type, function_type);
    *out_function = record->value;
    return iree_ok_status();
  }
  return loom_metal_air_function_create(module, name, function_type,
                                        attributes, false, out_function);
}

iree_status_t loom_metal_air_module_get_or_declare_externally_defined_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function) {
  IREE_RETURN_IF_ERROR(loom_metal_air_module_get_or_declare_function(
      module, name, function_type, attributes, out_function));
  loom_metal_air_function_record_t* record =
      &LOOM_METAL_AIR_AT(&module->functions, loom_metal_air_function_record_t,
                         loom_metal_air_value_at(module, *out_function)->index);
  IREE_ASSERT(!record->is_definition);
  record->is_externally_defined = true;
  return iree_ok_status();
}

iree_status_t loom_metal_air_module_define_function(
    loom_metal_air_module_t* module, iree_string_view_t name,
    loom_metal_air_type_t function_type,
    loom_metal_air_attribute_list_t attributes,
    loom_metal_air_value_t* out_function) {
  uint32_t existing = 0;
  (void)existing;
  IREE_ASSERT(!loom_metal_air_function_lookup(module, name, &existing));
  return loom_metal_air_function_create(module, name, function_type,
                                        attributes, true, out_function);
}

static loom_metal_air_function_record_t* loom_metal_air_function_at(
    const loom_metal_air_module_t* module, loom_metal_air_value_t function) {
  const loom_metal_air_value_record_t* value =
      loom_metal_air_value_at(module, function);
  IREE_ASSERT(value->kind == LOOM_METAL_AIR_VALUE_FUNCTION);
  return &LOOM_METAL_AIR_AT(&module->functions,
                            loom_metal_air_function_record_t, value->index);
}

loom_metal_air_value_t loom_metal_air_function_parameter(
    const loom_metal_air_module_t* module, loom_metal_air_value_t function,
    uint32_t index) {
  const loom_metal_air_function_record_t* record =
      loom_metal_air_function_at(module, function);
  IREE_ASSERT(record->is_definition);
  IREE_ASSERT_LT((uint64_t)index,
                 loom_metal_air_type_count(module, record->function_type));
  return record->first_parameter + index;
}

iree_status_t loom_metal_air_function_append_block(
    loom_metal_air_module_t* module, loom_metal_air_value_t function,
    loom_metal_air_block_t* out_block) {
  const uint32_t function_ordinal =
      loom_metal_air_value_at(module, function)->index;
  uint32_t element = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->blocks, 1, sizeof(loom_metal_air_block_record_t),
      &element));
  loom_metal_air_function_record_t* record =
      loom_metal_air_function_at(module, function);
  IREE_ASSERT(record->is_definition);
  loom_metal_air_block_record_t* block = &LOOM_METAL_AIR_AT(
      &module->blocks, loom_metal_air_block_record_t, element);
  block->function = function_ordinal;
  block->ordinal = record->block_count++;
  const loom_metal_air_block_t handle = element + 1;
  if (record->last_block) {
    LOOM_METAL_AIR_AT(&module->blocks, loom_metal_air_block_record_t,
                      record->last_block - 1)
        .next = handle;
  } else {
    record->first_block = handle;
  }
  record->last_block = handle;
  *out_block = handle;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

static inline loom_metal_air_block_record_t* loom_metal_air_block_at(
    const loom_metal_air_module_t* module, loom_metal_air_block_t block) {
  IREE_ASSERT(block != LOOM_METAL_AIR_NONE && block <= module->blocks.count);
  return &LOOM_METAL_AIR_AT(&module->blocks, loom_metal_air_block_record_t,
                            block - 1);
}

static inline loom_metal_air_instruction_record_t* loom_metal_air_instruction_at(
    const loom_metal_air_module_t* module, uint32_t index) {
  return &LOOM_METAL_AIR_AT(&module->instructions,
                            loom_metal_air_instruction_record_t, index);
}

// Appends an instruction to |block| with |operands| and, when |result_type|
// is not void or NONE, a result value. Phis are linked after the block's
// existing phis; everything else at the end.
// Creates an instruction record owned by |block| without linking it into the
// block's instruction list.
static iree_status_t loom_metal_air_instruction_create(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_opcode_t opcode, loom_metal_air_type_t result_type,
    const uint32_t* operands, iree_host_size_t operand_count,
    uint32_t* out_index, loom_metal_air_value_t* out_value) {
  uint32_t operand_offset = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_append_operands(
      module, &module->operands, operands, operand_count, &operand_offset));
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->instructions, 1,
      sizeof(loom_metal_air_instruction_record_t), &index));
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  if (result_type != LOOM_METAL_AIR_NONE &&
      loom_metal_air_type_kind(module, result_type) !=
          LOOM_METAL_AIR_TYPE_VOID) {
    IREE_RETURN_IF_ERROR(loom_metal_air_value_append(
        module, LOOM_METAL_AIR_VALUE_INSTRUCTION, result_type, index,
        &result));
  }
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  instruction->opcode = opcode;
  instruction->result = result;
  instruction->block = block;
  instruction->operand_offset = operand_offset;
  instruction->operand_count = (uint32_t)operand_count;
  *out_index = index;
  if (out_value) {
    *out_value = result;
  }
  return iree_ok_status();
}

// Links the instruction at |index| into |block| directly after the link
// |after|, or at the block start when |after| is 0.
static void loom_metal_air_instruction_link_after(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    uint32_t index, uint32_t after) {
  loom_metal_air_block_record_t* record = loom_metal_air_block_at(module, block);
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  const uint32_t link = index + 1;
  if (after) {
    loom_metal_air_instruction_record_t* anchor =
        loom_metal_air_instruction_at(module, after - 1);
    instruction->next = anchor->next;
    anchor->next = link;
  } else {
    instruction->next = record->first_instruction;
    record->first_instruction = link;
  }
  if (record->last_instruction == after) {
    record->last_instruction = link;
  }
}

static iree_status_t loom_metal_air_instruction_append(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_opcode_t opcode, loom_metal_air_type_t result_type,
    const uint32_t* operands, iree_host_size_t operand_count,
    uint32_t* out_index, loom_metal_air_value_t* out_value) {
  uint32_t index = 0;
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_create(
      module, block, opcode, result_type, operands, operand_count, &index,
      &result));
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  loom_metal_air_block_record_t* record = loom_metal_air_block_at(module, block);
  const uint32_t link = index + 1;
  if (opcode == LOOM_METAL_AIR_OP_PHI) {
    if (record->last_phi) {
      loom_metal_air_instruction_record_t* previous =
          loom_metal_air_instruction_at(module, record->last_phi - 1);
      instruction->next = previous->next;
      previous->next = link;
    } else {
      instruction->next = record->first_instruction;
      record->first_instruction = link;
    }
    if (record->last_instruction == record->last_phi) {
      record->last_instruction = link;
    }
    record->last_phi = link;
  } else {
    if (record->last_instruction) {
      loom_metal_air_instruction_at(module, record->last_instruction - 1)
          ->next = link;
    } else {
      record->first_instruction = link;
    }
    record->last_instruction = link;
  }
  if (out_index) {
    *out_index = index;
  }
  if (out_value) {
    *out_value = result;
  }
  return iree_ok_status();
}

// Returns i1, or <N x i1> when |shape| is a vector of N lanes.
static iree_status_t loom_metal_air_bool_type_like(
    loom_metal_air_module_t* module, loom_metal_air_type_t shape,
    loom_metal_air_type_t* out_type) {
  loom_metal_air_type_t i1 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(module, 1, &i1));
  if (loom_metal_air_type_kind(module, shape) == LOOM_METAL_AIR_TYPE_VECTOR) {
    return loom_metal_air_type_vector(
        module, i1, (uint32_t)loom_metal_air_type_count(module, shape),
        out_type);
  }
  *out_type = i1;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_binop(loom_metal_air_module_t* module,
                                         loom_metal_air_block_t block,
                                         loom_metal_air_binop_t op,
                                         uint32_t flags,
                                         loom_metal_air_value_t lhs,
                                         loom_metal_air_value_t rhs,
                                         loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type = loom_metal_air_value_type(module, lhs);
  IREE_ASSERT_EQ(type, loom_metal_air_value_type(module, rhs));
  const uint32_t operands[2] = {lhs, rhs};
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_BINOP, type, operands, 2, &index,
      out_value));
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  instruction->sub = (uint32_t)op;
  instruction->flags = flags;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_fneg(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        uint32_t flags,
                                        loom_metal_air_value_t operand,
                                        loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type = loom_metal_air_value_type(module, operand);
  IREE_ASSERT(loom_metal_air_type_is_floating(module, type));
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_FNEG, type, &operand, 1, &index,
      out_value));
  loom_metal_air_instruction_at(module, index)->flags = flags;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_cast(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        loom_metal_air_cast_op_t op,
                                        loom_metal_air_value_t operand,
                                        loom_metal_air_type_t result_type,
                                        loom_metal_air_value_t* out_value) {
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_CAST, result_type, &operand, 1, &index,
      out_value));
  loom_metal_air_instruction_at(module, index)->sub = (uint32_t)op;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_cast_after_definition(
    loom_metal_air_module_t* module, loom_metal_air_block_t entry_block,
    loom_metal_air_cast_op_t op, loom_metal_air_value_t operand,
    loom_metal_air_type_t result_type, loom_metal_air_value_t* out_value) {
  loom_metal_air_block_t block = entry_block;
  uint32_t after = loom_metal_air_block_at(module, entry_block)->last_phi;
  const loom_metal_air_value_record_t* value_record =
      loom_metal_air_value_at(module, operand);
  if (value_record->kind == LOOM_METAL_AIR_VALUE_INSTRUCTION) {
    const loom_metal_air_instruction_record_t* definition =
        loom_metal_air_instruction_at(module, value_record->index);
    block = definition->block;
    after = definition->opcode == LOOM_METAL_AIR_OP_PHI
                ? loom_metal_air_block_at(module, block)->last_phi
                : value_record->index + 1;
  }
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_create(
      module, block, LOOM_METAL_AIR_OP_CAST, result_type, &operand, 1, &index,
      out_value));
  loom_metal_air_instruction_at(module, index)->sub = (uint32_t)op;
  loom_metal_air_instruction_link_after(module, block, index, after);
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_cmp(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_predicate_t predicate,
                                       uint32_t flags,
                                       loom_metal_air_value_t lhs,
                                       loom_metal_air_value_t rhs,
                                       loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type = loom_metal_air_value_type(module, lhs);
  IREE_ASSERT_EQ(type, loom_metal_air_value_type(module, rhs));
  IREE_ASSERT((predicate <= LOOM_METAL_AIR_FCMP_TRUE) ==
              loom_metal_air_type_is_floating(module, type));
  loom_metal_air_type_t result_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(
      loom_metal_air_bool_type_like(module, type, &result_type));
  const uint32_t operands[2] = {lhs, rhs};
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_CMP, result_type, operands, 2, &index,
      out_value));
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  instruction->sub = (uint32_t)predicate;
  instruction->flags = flags;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_select(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    uint32_t flags, loom_metal_air_value_t condition,
    loom_metal_air_value_t true_value, loom_metal_air_value_t false_value,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t type =
      loom_metal_air_value_type(module, true_value);
  IREE_ASSERT_EQ(type, loom_metal_air_value_type(module, false_value));
  const uint32_t operands[3] = {condition, true_value, false_value};
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_SELECT, type, operands, 3, &index,
      out_value));
  loom_metal_air_instruction_at(module, index)->flags = flags;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_extract_element(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t vector, loom_metal_air_value_t index_value,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t vector_type =
      loom_metal_air_value_type(module, vector);
  IREE_ASSERT(loom_metal_air_type_kind(module, vector_type) ==
              LOOM_METAL_AIR_TYPE_VECTOR);
  const uint32_t operands[2] = {vector, index_value};
  return loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_EXTRACT_ELEMENT,
      loom_metal_air_type_element(module, vector_type), operands, 2, NULL,
      out_value);
}

iree_status_t loom_metal_air_build_extract_value(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t aggregate, uint32_t index,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t member_type = loom_metal_air_type_struct_member(
      module, loom_metal_air_value_type(module, aggregate), index);
  const uint32_t operands[1] = {aggregate};
  uint32_t instruction = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_EXTRACT_VALUE, member_type, operands, 1,
      &instruction, out_value));
  loom_metal_air_instruction_at(module, instruction)->sub = index;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_insert_value(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t aggregate, loom_metal_air_value_t element,
    uint32_t index, loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t aggregate_type =
      loom_metal_air_value_type(module, aggregate);
  IREE_ASSERT_EQ(
      loom_metal_air_type_struct_member(module, aggregate_type, index),
      loom_metal_air_value_type(module, element));
  const uint32_t operands[2] = {aggregate, element};
  uint32_t instruction = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_INSERT_VALUE, aggregate_type, operands,
      2, &instruction, out_value));
  loom_metal_air_instruction_at(module, instruction)->sub = index;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_insert_element(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t vector, loom_metal_air_value_t element,
    loom_metal_air_value_t index_value, loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t vector_type =
      loom_metal_air_value_type(module, vector);
  IREE_ASSERT_EQ(loom_metal_air_type_element(module, vector_type),
                 loom_metal_air_value_type(module, element));
  const uint32_t operands[3] = {vector, element, index_value};
  return loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_INSERT_ELEMENT, vector_type, operands,
      3, NULL, out_value);
}

iree_status_t loom_metal_air_build_shuffle_vector(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t lhs, loom_metal_air_value_t rhs,
    const int32_t* mask, iree_host_size_t mask_count,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t vector_type =
      loom_metal_air_value_type(module, lhs);
  IREE_ASSERT_EQ(vector_type, loom_metal_air_value_type(module, rhs));
  loom_metal_air_type_t i32 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(module, 32, &i32));
  loom_metal_air_type_t mask_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_vector(module, i32,
                                                  (uint32_t)mask_count,
                                                  &mask_type));
  loom_metal_air_type_t result_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_vector(
      module, loom_metal_air_type_element(module, vector_type),
      (uint32_t)mask_count, &result_type));
  loom_metal_air_value_t* lanes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, mask_count * sizeof(*lanes), (void**)&lanes));
  for (iree_host_size_t i = 0; i < mask_count; ++i) {
    if (mask[i] < 0) {
      IREE_RETURN_IF_ERROR(loom_metal_air_const_undef(module, i32, &lanes[i]));
    } else {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_const_int(module, i32, (uint32_t)mask[i], &lanes[i]));
    }
  }
  loom_metal_air_value_t mask_value = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_aggregate(
      module, mask_type, lanes, mask_count, &mask_value));
  const uint32_t operands[3] = {lhs, rhs, mask_value};
  return loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_SHUFFLE_VECTOR, result_type, operands,
      3, NULL, out_value);
}

iree_status_t loom_metal_air_build_gep(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       bool inbounds,
                                       loom_metal_air_value_t pointer,
                                       const loom_metal_air_value_t* indices,
                                       iree_host_size_t index_count,
                                       loom_metal_air_value_t* out_value) {
  IREE_ASSERT(index_count >= 1);
  const loom_metal_air_type_t pointer_type =
      loom_metal_air_value_type(module, pointer);
  IREE_ASSERT(loom_metal_air_type_kind(module, pointer_type) ==
              LOOM_METAL_AIR_TYPE_POINTER);
  const loom_metal_air_type_t source_type =
      loom_metal_air_type_element(module, pointer_type);
  loom_metal_air_type_t indexed_type = source_type;
  for (iree_host_size_t i = 1; i < index_count; ++i) {
    IREE_ASSERT(loom_metal_air_type_kind(module, indexed_type) ==
                    LOOM_METAL_AIR_TYPE_ARRAY ||
                loom_metal_air_type_kind(module, indexed_type) ==
                    LOOM_METAL_AIR_TYPE_VECTOR);
    indexed_type = loom_metal_air_type_element(module, indexed_type);
  }
  loom_metal_air_type_t result_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      module, indexed_type,
      (uint32_t)loom_metal_air_type_count(module, pointer_type),
      &result_type));
  uint32_t* operands = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, (index_count + 1) * sizeof(uint32_t), (void**)&operands));
  operands[0] = pointer;
  memcpy(operands + 1, indices, index_count * sizeof(uint32_t));
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_GEP, result_type, operands,
      index_count + 1, &index, out_value));
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  instruction->flags = inbounds ? 1 : 0;
  instruction->aux = source_type;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_load(loom_metal_air_module_t* module,
                                        loom_metal_air_block_t block,
                                        loom_metal_air_value_t pointer,
                                        uint32_t alignment,
                                        loom_metal_air_value_t* out_value) {
  const loom_metal_air_type_t pointer_type =
      loom_metal_air_value_type(module, pointer);
  IREE_ASSERT(loom_metal_air_type_kind(module, pointer_type) ==
              LOOM_METAL_AIR_TYPE_POINTER);
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_LOAD,
      loom_metal_air_type_element(module, pointer_type), &pointer, 1, &index,
      out_value));
  loom_metal_air_instruction_at(module, index)->aux = alignment;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_store(loom_metal_air_module_t* module,
                                         loom_metal_air_block_t block,
                                         loom_metal_air_value_t value,
                                         loom_metal_air_value_t pointer,
                                         uint32_t alignment) {
  IREE_ASSERT_EQ(loom_metal_air_type_element(
                     module, loom_metal_air_value_type(module, pointer)),
                 loom_metal_air_value_type(module, value));
  const uint32_t operands[2] = {value, pointer};
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_STORE, LOOM_METAL_AIR_NONE, operands, 2,
      &index, NULL));
  loom_metal_air_instruction_at(module, index)->aux = alignment;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_alloca(loom_metal_air_module_t* module,
                                          loom_metal_air_block_t entry_block,
                                          loom_metal_air_type_t allocated_type,
                                          uint32_t alignment,
                                          loom_metal_air_value_t* out_value) {
  loom_metal_air_type_t pointer_type = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_pointer(
      module, allocated_type, LOOM_METAL_AIR_ADDRESS_SPACE_PRIVATE,
      &pointer_type));
  loom_metal_air_type_t i32 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(module, 32, &i32));
  loom_metal_air_value_t count = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(module, i32, 1, &count));
  uint32_t index = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_create(
      module, entry_block, LOOM_METAL_AIR_OP_ALLOCA, pointer_type, &count, 1,
      &index, out_value));
  loom_metal_air_instruction_at(module, index)->aux = alignment;
  loom_metal_air_instruction_link_after(
      module, entry_block, index,
      loom_metal_air_block_at(module, entry_block)->last_phi);
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_call(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t callee, const loom_metal_air_value_t* args,
    iree_host_size_t arg_count, const loom_metal_air_call_options_t* options,
    loom_metal_air_value_t* out_value) {
  const loom_metal_air_function_record_t* function =
      loom_metal_air_function_at(module, callee);
  const loom_metal_air_type_t function_type = function->function_type;
  IREE_ASSERT_EQ(loom_metal_air_type_count(module, function_type),
                 (uint64_t)arg_count);
  uint32_t* operands = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, (arg_count + 1) * sizeof(uint32_t), (void**)&operands));
  operands[0] = callee;
  if (arg_count) {
    memcpy(operands + 1, args, arg_count * sizeof(uint32_t));
  }
  uint32_t index = 0;
  loom_metal_air_value_t result = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_CALL,
      loom_metal_air_type_element(module, function_type), operands,
      arg_count + 1, &index, &result));
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, index);
  if (options) {
    instruction->aux = options->attributes;
    instruction->flags = options->fast_math_flags;
    instruction->sub = options->tail ? 1 : 0;
  }
  if (out_value) {
    *out_value = result;
  }
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_phi(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_type_t type,
                                       loom_metal_air_value_t* out_value) {
  return loom_metal_air_instruction_append(module, block, LOOM_METAL_AIR_OP_PHI,
                                           type, NULL, 0, NULL, out_value);
}

iree_status_t loom_metal_air_phi_add_incoming(
    loom_metal_air_module_t* module, loom_metal_air_value_t phi,
    loom_metal_air_value_t value, loom_metal_air_block_t predecessor) {
  const loom_metal_air_value_record_t* phi_value =
      loom_metal_air_value_at(module, phi);
  IREE_ASSERT(phi_value->kind == LOOM_METAL_AIR_VALUE_INSTRUCTION);
  IREE_ASSERT_EQ(phi_value->type, loom_metal_air_value_type(module, value));
  const uint32_t instruction_index = phi_value->index;
  uint32_t edge = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->phi_edges, 1, sizeof(loom_metal_air_phi_edge_t),
      &edge));
  loom_metal_air_phi_edge_t* record =
      &LOOM_METAL_AIR_AT(&module->phi_edges, loom_metal_air_phi_edge_t, edge);
  record->value = value;
  record->block = predecessor;
  loom_metal_air_instruction_record_t* instruction =
      loom_metal_air_instruction_at(module, instruction_index);
  IREE_ASSERT(instruction->opcode == LOOM_METAL_AIR_OP_PHI);
  if (instruction->aux) {
    LOOM_METAL_AIR_AT(&module->phi_edges, loom_metal_air_phi_edge_t,
                      instruction->aux - 1)
        .next = edge + 1;
  } else {
    instruction->operand_offset = edge + 1;
  }
  instruction->aux = edge + 1;
  ++instruction->operand_count;
  return iree_ok_status();
}

iree_status_t loom_metal_air_build_freeze(loom_metal_air_module_t* module,
                                          loom_metal_air_block_t block,
                                          loom_metal_air_value_t operand,
                                          loom_metal_air_value_t* out_value) {
  return loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_FREEZE,
      loom_metal_air_value_type(module, operand), &operand, 1, NULL,
      out_value);
}

iree_status_t loom_metal_air_build_br(loom_metal_air_module_t* module,
                                      loom_metal_air_block_t block,
                                      loom_metal_air_block_t target) {
  return loom_metal_air_instruction_append(module, block, LOOM_METAL_AIR_OP_BR,
                                           LOOM_METAL_AIR_NONE, &target, 1,
                                           NULL, NULL);
}

iree_status_t loom_metal_air_build_cond_br(
    loom_metal_air_module_t* module, loom_metal_air_block_t block,
    loom_metal_air_value_t condition, loom_metal_air_block_t true_target,
    loom_metal_air_block_t false_target) {
  const uint32_t operands[3] = {condition, true_target, false_target};
  return loom_metal_air_instruction_append(module, block,
                                           LOOM_METAL_AIR_OP_COND_BR,
                                           LOOM_METAL_AIR_NONE, operands, 3,
                                           NULL, NULL);
}

iree_status_t loom_metal_air_build_ret(loom_metal_air_module_t* module,
                                       loom_metal_air_block_t block,
                                       loom_metal_air_value_t value) {
  return loom_metal_air_instruction_append(
      module, block, LOOM_METAL_AIR_OP_RET, LOOM_METAL_AIR_NONE, &value,
      value == LOOM_METAL_AIR_NONE ? 0 : 1, NULL, NULL);
}

iree_status_t loom_metal_air_build_unreachable(loom_metal_air_module_t* module,
                                               loom_metal_air_block_t block) {
  return loom_metal_air_instruction_append(module, block,
                                           LOOM_METAL_AIR_OP_UNREACHABLE,
                                           LOOM_METAL_AIR_NONE, NULL, 0, NULL,
                                           NULL);
}

//===----------------------------------------------------------------------===//
// Metadata
//===----------------------------------------------------------------------===//

typedef struct loom_metal_air_metadata_key_t {
  loom_metal_air_metadata_kind_t kind;
  iree_string_view_t string;
  loom_metal_air_value_t value;
  const loom_metal_air_metadata_t* operands;
  iree_host_size_t operand_count;
} loom_metal_air_metadata_key_t;

static uint64_t loom_metal_air_metadata_key_hash(
    const loom_metal_air_metadata_key_t* key) {
  uint64_t hash = loom_metal_air_hash_mix(key->kind, key->value);
  hash = loom_metal_air_hash_bytes(hash, key->string);
  return loom_metal_air_hash_u32s(hash, key->operands, key->operand_count);
}

static bool loom_metal_air_metadata_equal(const loom_metal_air_module_t* module,
                                          uint32_t element,
                                          const void* opaque) {
  const loom_metal_air_metadata_key_t* key = opaque;
  const loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
      &module->metadata, loom_metal_air_metadata_record_t, element);
  if (record->kind != key->kind || record->value != key->value ||
      record->operand_count != key->operand_count ||
      !iree_string_view_equal(record->string, key->string)) {
    return false;
  }
  return !key->operand_count ||
         memcmp(&LOOM_METAL_AIR_AT(&module->metadata_operands, uint32_t,
                                   record->operand_offset),
                key->operands, key->operand_count * sizeof(uint32_t)) == 0;
}

static iree_status_t loom_metal_air_metadata_intern(
    loom_metal_air_module_t* module, const loom_metal_air_metadata_key_t* key,
    loom_metal_air_metadata_t* out_md) {
  const uint64_t hash = loom_metal_air_metadata_key_hash(key);
  uint32_t element = 0;
  if (loom_metal_air_index_find(module, &module->metadata_index, hash,
                                loom_metal_air_metadata_equal, key,
                                &element)) {
    *out_md = element + 1;
    return iree_ok_status();
  }
  uint32_t operand_offset = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_append_operands(
      module, &module->metadata_operands, key->operands, key->operand_count,
      &operand_offset));
  iree_string_view_t string = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_metal_air_copy_string(module, key->string, &string));
  IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
      module, &module->metadata, 1, sizeof(loom_metal_air_metadata_record_t),
      &element));
  loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
      &module->metadata, loom_metal_air_metadata_record_t, element);
  record->kind = key->kind;
  record->string = string;
  record->value = key->value;
  record->operand_offset = operand_offset;
  record->operand_count = (uint32_t)key->operand_count;
  IREE_RETURN_IF_ERROR(loom_metal_air_index_insert(
      module, &module->metadata_index, hash, element));
  *out_md = element + 1;
  return iree_ok_status();
}

iree_status_t loom_metal_air_md_string(loom_metal_air_module_t* module,
                                       iree_string_view_t string,
                                       loom_metal_air_metadata_t* out_md) {
  loom_metal_air_metadata_key_t key = {LOOM_METAL_AIR_MD_STRING, string,
                                       LOOM_METAL_AIR_NONE, NULL, 0};
  return loom_metal_air_metadata_intern(module, &key, out_md);
}

iree_status_t loom_metal_air_md_value(loom_metal_air_module_t* module,
                                      loom_metal_air_value_t value,
                                      loom_metal_air_metadata_t* out_md) {
  IREE_ASSERT(loom_metal_air_value_at(module, value)->kind <=
              LOOM_METAL_AIR_VALUE_FUNCTION);
  loom_metal_air_metadata_key_t key = {
      LOOM_METAL_AIR_MD_VALUE, iree_string_view_empty(), value, NULL, 0};
  return loom_metal_air_metadata_intern(module, &key, out_md);
}

iree_status_t loom_metal_air_md_i32(loom_metal_air_module_t* module,
                                    uint32_t value,
                                    loom_metal_air_metadata_t* out_md) {
  loom_metal_air_type_t i32 = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(module, 32, &i32));
  loom_metal_air_value_t constant = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_const_int(module, i32, value, &constant));
  return loom_metal_air_md_value(module, constant, out_md);
}

iree_status_t loom_metal_air_md_node(loom_metal_air_module_t* module,
                                     const loom_metal_air_metadata_t* operands,
                                     iree_host_size_t operand_count,
                                     loom_metal_air_metadata_t* out_md) {
  loom_metal_air_metadata_key_t key = {LOOM_METAL_AIR_MD_NODE,
                                       iree_string_view_empty(),
                                       LOOM_METAL_AIR_NONE, operands,
                                       operand_count};
  return loom_metal_air_metadata_intern(module, &key, out_md);
}

iree_status_t loom_metal_air_md_named_append(
    loom_metal_air_module_t* module, iree_string_view_t name,
    const loom_metal_air_metadata_t* operands, iree_host_size_t operand_count) {
  loom_metal_air_named_metadata_t* named = NULL;
  for (uint32_t i = 0; i < module->named_metadata.count; ++i) {
    loom_metal_air_named_metadata_t* candidate = &LOOM_METAL_AIR_AT(
        &module->named_metadata, loom_metal_air_named_metadata_t, i);
    if (iree_string_view_equal(candidate->name, name)) {
      named = candidate;
      break;
    }
  }
  if (!named) {
    uint32_t element = 0;
    IREE_RETURN_IF_ERROR(loom_metal_air_table_append(
        module, &module->named_metadata, 1,
        sizeof(loom_metal_air_named_metadata_t), &element));
    named = &LOOM_METAL_AIR_AT(&module->named_metadata,
                               loom_metal_air_named_metadata_t, element);
    IREE_RETURN_IF_ERROR(
        loom_metal_air_copy_string(module, name, &named->name));
  }
  uint32_t offset = 0;
  return loom_metal_air_append_operands(module, &named->operands, operands,
                                        operand_count, &offset);
}

//===----------------------------------------------------------------------===//
// AIR kernel metadata
//===----------------------------------------------------------------------===//

loom_metal_air_module_metadata_options_t
loom_metal_air_module_metadata_options_default(void) {
  loom_metal_air_module_metadata_options_t options = {
      .air_version = {2, 8, 0},
      .language_version = {4, 0, 0},
      .sdk_version = {27, 2},
      .denorms_disable = true,
      .fast_math_enable = true,
      .framebuffer_fetch_enable = true,
      .source_file_name = iree_string_view_empty(),
  };
  return options;
}

static iree_status_t loom_metal_air_md_cstring(loom_metal_air_module_t* module,
                                               const char* string,
                                               loom_metal_air_metadata_t* out) {
  return loom_metal_air_md_string(module, iree_make_cstring_view(string), out);
}

// Appends !{i32 |behavior|, !"|key|", i32 |value|} to !llvm.module.flags.
static iree_status_t loom_metal_air_module_flag_i32(
    loom_metal_air_module_t* module, uint32_t behavior, const char* key,
    uint32_t value) {
  loom_metal_air_metadata_t operands[3];
  IREE_RETURN_IF_ERROR(loom_metal_air_md_i32(module, behavior, &operands[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_md_cstring(module, key, &operands[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_md_i32(module, value, &operands[2]));
  loom_metal_air_metadata_t node = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_md_node(module, operands, 3, &node));
  return loom_metal_air_md_named_append(
      module, iree_make_cstring_view("llvm.module.flags"), &node, 1);
}

static iree_status_t loom_metal_air_append_named_tuple(
    loom_metal_air_module_t* module, const char* name,
    const loom_metal_air_metadata_t* operands, iree_host_size_t count) {
  loom_metal_air_metadata_t node = LOOM_METAL_AIR_NONE;
  IREE_RETURN_IF_ERROR(loom_metal_air_md_node(module, operands, count, &node));
  return loom_metal_air_md_named_append(module, iree_make_cstring_view(name),
                                        &node, 1);
}

iree_status_t loom_metal_air_module_add_air_metadata(
    loom_metal_air_module_t* module,
    const loom_metal_air_module_metadata_options_t* options) {
  const loom_metal_air_module_metadata_options_t defaults =
      loom_metal_air_module_metadata_options_default();
  if (!options) {
    options = &defaults;
  }

  // !{i32 2, !"SDK Version", [2 x i32] [major, minor]}
  {
    loom_metal_air_type_t i32 = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(loom_metal_air_type_integer(module, 32, &i32));
    loom_metal_air_type_t array_type = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_type_array(module, i32, 2, &array_type));
    loom_metal_air_value_t elements[2];
    IREE_RETURN_IF_ERROR(loom_metal_air_const_int(
        module, i32, options->sdk_version[0], &elements[0]));
    IREE_RETURN_IF_ERROR(loom_metal_air_const_int(
        module, i32, options->sdk_version[1], &elements[1]));
    loom_metal_air_value_t sdk = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_const_aggregate(module, array_type, elements, 2, &sdk));
    loom_metal_air_metadata_t operands[3];
    IREE_RETURN_IF_ERROR(loom_metal_air_md_i32(module, 2, &operands[0]));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_cstring(module, "SDK Version", &operands[1]));
    IREE_RETURN_IF_ERROR(loom_metal_air_md_value(module, sdk, &operands[2]));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_append_named_tuple(module, "llvm.module.flags",
                                          operands, 3));
  }
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_flag_i32(module, 1, "wchar_size", 4));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_flag_i32(module, 7, "frame-pointer", 2));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_flag_i32(module, 7, "air.max_device_buffers", 31));
  IREE_RETURN_IF_ERROR(loom_metal_air_module_flag_i32(
      module, 7, "air.max_constant_buffers", 31));
  IREE_RETURN_IF_ERROR(loom_metal_air_module_flag_i32(
      module, 7, "air.max_threadgroup_buffers", 31));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_flag_i32(module, 7, "air.max_textures", 128));
  IREE_RETURN_IF_ERROR(loom_metal_air_module_flag_i32(
      module, 7, "air.max_read_write_textures", 8));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_module_flag_i32(module, 7, "air.max_samplers", 16));

  IREE_RETURN_IF_ERROR(loom_metal_air_md_named_append(
      module, iree_make_cstring_view("air.kernel"), NULL, 0));

  const struct {
    bool enabled;
    const char* name;
  } compile_options[] = {
      {options->denorms_disable, "air.compile.denorms_disable"},
      {options->fast_math_enable, "air.compile.fast_math_enable"},
      {options->framebuffer_fetch_enable,
       "air.compile.framebuffer_fetch_enable"},
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(compile_options); ++i) {
    if (!compile_options[i].enabled) {
      continue;
    }
    loom_metal_air_metadata_t name = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_cstring(module, compile_options[i].name, &name));
    IREE_RETURN_IF_ERROR(loom_metal_air_append_named_tuple(
        module, "air.compile_options", &name, 1));
  }

  {
    loom_metal_air_metadata_t operands[3];
    for (int i = 0; i < 3; ++i) {
      IREE_RETURN_IF_ERROR(
          loom_metal_air_md_i32(module, options->air_version[i], &operands[i]));
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_air_append_named_tuple(module, "air.version", operands, 3));
  }
  {
    loom_metal_air_metadata_t operands[4];
    IREE_RETURN_IF_ERROR(loom_metal_air_md_cstring(module, "Metal", &operands[0]));
    for (int i = 0; i < 3; ++i) {
      IREE_RETURN_IF_ERROR(loom_metal_air_md_i32(
          module, options->language_version[i], &operands[i + 1]));
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_append_named_tuple(
        module, "air.language_version", operands, 4));
  }
  if (options->source_file_name.size) {
    loom_metal_air_metadata_t name = LOOM_METAL_AIR_NONE;
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_string(module, options->source_file_name, &name));
    IREE_RETURN_IF_ERROR(loom_metal_air_append_named_tuple(
        module, "air.source_file_name", &name, 1));
  }
  return iree_ok_status();
}

// Builds the metadata node describing one kernel argument at |index|.
static iree_status_t loom_metal_air_kernel_argument_node(
    loom_metal_air_module_t* module, uint32_t index,
    const loom_metal_air_kernel_argument_t* argument,
    loom_metal_air_metadata_t* out_node) {
  loom_metal_air_metadata_t operands[24];
  iree_host_size_t count = 0;
#define LOOM_METAL_AIR_PUSH_I32(v) \
  IREE_RETURN_IF_ERROR(loom_metal_air_md_i32(module, (v), &operands[count++]))
#define LOOM_METAL_AIR_PUSH_STR(s) \
  IREE_RETURN_IF_ERROR(loom_metal_air_md_cstring(module, (s), &operands[count++]))
#define LOOM_METAL_AIR_PUSH_VIEW(s) \
  IREE_RETURN_IF_ERROR(loom_metal_air_md_string(module, (s), &operands[count++]))
  LOOM_METAL_AIR_PUSH_I32(index);
  if (argument->kind == LOOM_METAL_AIR_KERNEL_ARGUMENT_BUILTIN) {
    LOOM_METAL_AIR_PUSH_VIEW(argument->builtin);
  } else {
    LOOM_METAL_AIR_PUSH_STR("air.buffer");
    if (argument->buffer_size) {
      LOOM_METAL_AIR_PUSH_STR("air.buffer_size");
      LOOM_METAL_AIR_PUSH_I32(argument->buffer_size);
    }
    LOOM_METAL_AIR_PUSH_STR("air.location_index");
    LOOM_METAL_AIR_PUSH_I32(argument->location_index);
    LOOM_METAL_AIR_PUSH_I32(1);
    LOOM_METAL_AIR_PUSH_STR(argument->access == LOOM_METAL_AIR_BUFFER_ACCESS_READ
                                ? "air.read"
                                : "air.read_write");
    LOOM_METAL_AIR_PUSH_STR("air.address_space");
    LOOM_METAL_AIR_PUSH_I32(argument->address_space);
    LOOM_METAL_AIR_PUSH_STR("air.arg_type_size");
    LOOM_METAL_AIR_PUSH_I32(argument->type_size);
    LOOM_METAL_AIR_PUSH_STR("air.arg_type_align_size");
    LOOM_METAL_AIR_PUSH_I32(argument->type_align);
  }
  LOOM_METAL_AIR_PUSH_STR("air.arg_type_name");
  LOOM_METAL_AIR_PUSH_VIEW(argument->type_name);
  LOOM_METAL_AIR_PUSH_STR("air.arg_name");
  LOOM_METAL_AIR_PUSH_VIEW(argument->name);
  if (argument->kind == LOOM_METAL_AIR_KERNEL_ARGUMENT_BUFFER &&
      argument->unused) {
    LOOM_METAL_AIR_PUSH_STR("air.arg_unused");
  }
#undef LOOM_METAL_AIR_PUSH_I32
#undef LOOM_METAL_AIR_PUSH_STR
#undef LOOM_METAL_AIR_PUSH_VIEW
  IREE_ASSERT_LE(count, IREE_ARRAYSIZE(operands));
  return loom_metal_air_md_node(module, operands, count, out_node);
}

iree_status_t loom_metal_air_module_add_kernel(
    loom_metal_air_module_t* module, loom_metal_air_value_t kernel,
    const loom_metal_air_kernel_argument_t* arguments,
    iree_host_size_t argument_count, uint32_t max_work_group_size) {
  loom_metal_air_metadata_t* argument_nodes = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      &module->arena, iree_max(argument_count, (iree_host_size_t)1) *
                          sizeof(loom_metal_air_metadata_t),
      (void**)&argument_nodes));
  for (iree_host_size_t i = 0; i < argument_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_metal_air_kernel_argument_node(
        module, (uint32_t)i, &arguments[i], &argument_nodes[i]));
  }
  loom_metal_air_metadata_t operands[4];
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(loom_metal_air_md_value(module, kernel, &operands[0]));
  IREE_RETURN_IF_ERROR(loom_metal_air_md_node(module, NULL, 0, &operands[1]));
  IREE_RETURN_IF_ERROR(loom_metal_air_md_node(module, argument_nodes,
                                              argument_count, &operands[2]));
  count = 3;
  if (max_work_group_size) {
    loom_metal_air_metadata_t limit[2];
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_cstring(module, "air.max_work_group_size", &limit[0]));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_i32(module, max_work_group_size, &limit[1]));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_md_node(module, limit, 2, &operands[count++]));
  }
  return loom_metal_air_append_named_tuple(module, "air.kernel", operands,
                                           count);
}

//===----------------------------------------------------------------------===//
// Serialization
//===----------------------------------------------------------------------===//

// Growable record operand buffer reused across records.
typedef struct loom_metal_air_record_t {
  iree_allocator_t allocator;
  uint64_t* values;
  iree_host_size_t count;
  iree_host_size_t capacity;
} loom_metal_air_record_t;

// Clears the record and guarantees room for |count| pushes.
static iree_status_t loom_metal_air_record_begin(loom_metal_air_record_t* record,
                                                 iree_host_size_t count) {
  record->count = 0;
  if (count <= record->capacity) {
    return iree_ok_status();
  }
  return iree_allocator_grow_array(record->allocator, iree_max(count, 64),
                                   sizeof(uint64_t), &record->capacity,
                                   (void**)&record->values);
}

static inline void loom_metal_air_record_push(loom_metal_air_record_t* record,
                                              uint64_t value) {
  IREE_ASSERT_LT(record->count, record->capacity);
  record->values[record->count++] = value;
}

typedef struct loom_metal_air_serializer_t {
  const loom_metal_air_module_t* module;
  iree_allocator_t allocator;
  loom_metal_bitstream_writer_t writer;
  loom_metal_air_record_t record;
  // Bitcode value id of every value handle - 1; function-local entries are
  // rewritten as each function body is emitted.
  uint32_t* value_ids;
  // Bitcode metadata id of every metadata handle - 1.
  uint32_t* metadata_ids;
  // Number of module-level values (globals, functions, constants).
  uint32_t module_value_count;
  // STRTAB contents and per-symbol offsets.
  char* strtab;
  iree_host_size_t strtab_length;
  uint32_t* global_name_offsets;
  uint32_t* function_name_offsets;
  // Word offsets of function blocks from the magic, by function ordinal.
  uint64_t* function_offsets;
  // Attribute groups: (set handle, position index) pairs, 1-based ids.
  uint32_t* group_sets;
  uint32_t* group_positions;
  uint32_t group_count;
} loom_metal_air_serializer_t;

static iree_status_t loom_metal_air_emit(loom_metal_air_serializer_t* s,
                                         uint32_t code) {
  return loom_metal_bitstream_emit_record(&s->writer, code, s->record.values,
                                          s->record.count);
}

// Emits |code| with the bytes of |string| as operands.
static iree_status_t loom_metal_air_emit_string_record(
    loom_metal_air_serializer_t* s, uint32_t code, const uint64_t* prefix,
    iree_host_size_t prefix_count, iree_string_view_t string) {
  IREE_RETURN_IF_ERROR(
      loom_metal_air_record_begin(&s->record, prefix_count + string.size));
  for (iree_host_size_t i = 0; i < prefix_count; ++i) {
    loom_metal_air_record_push(&s->record, prefix[i]);
  }
  for (iree_host_size_t i = 0; i < string.size; ++i) {
    loom_metal_air_record_push(&s->record, (uint8_t)string.data[i]);
  }
  return loom_metal_air_emit(s, code);
}

static uint64_t loom_metal_air_encode_alignment(uint32_t alignment) {
  if (!alignment) {
    return 0;
  }
  IREE_ASSERT((alignment & (alignment - 1)) == 0);
  uint64_t log2 = 0;
  while ((1u << log2) < alignment) {
    ++log2;
  }
  return log2 + 1;
}

static uint64_t loom_metal_air_encode_signed(int64_t value) {
  return value >= 0 ? ((uint64_t)value << 1)
                    : (((uint64_t)(-(value + 1)) + 1) << 1) | 1;
}

static int64_t loom_metal_air_sign_extend(uint64_t value, uint64_t bit_width) {
  if (bit_width >= 64) {
    return (int64_t)value;
  }
  const uint64_t sign = 1ull << (bit_width - 1);
  return (int64_t)((value ^ sign) - sign);
}

//===----------------------------------------------------------------------===//
// Module-level tables

static iree_status_t loom_metal_air_build_strtab(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  iree_host_size_t length = 0;
  for (uint32_t i = 0; i < module->globals.count; ++i) {
    length += LOOM_METAL_AIR_AT(&module->globals,
                                loom_metal_air_global_record_t, i)
                  .name.size;
  }
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    length += LOOM_METAL_AIR_AT(&module->functions,
                                loom_metal_air_function_record_t, i)
                  .name.size;
  }
  if (length > UINT32_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AIR string table exceeds 4 GiB");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      s->allocator, iree_max(length, (iree_host_size_t)1), (void**)&s->strtab));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      s->allocator,
      iree_max(module->globals.count, 1u) * sizeof(uint32_t),
      (void**)&s->global_name_offsets));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      s->allocator,
      iree_max(module->functions.count, 1u) * sizeof(uint32_t),
      (void**)&s->function_name_offsets));
  for (uint32_t i = 0; i < module->globals.count; ++i) {
    const iree_string_view_t name =
        LOOM_METAL_AIR_AT(&module->globals, loom_metal_air_global_record_t, i)
            .name;
    s->global_name_offsets[i] = (uint32_t)s->strtab_length;
    if (name.size) {
      memcpy(s->strtab + s->strtab_length, name.data, name.size);
    }
    s->strtab_length += name.size;
  }
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    const iree_string_view_t name =
        LOOM_METAL_AIR_AT(&module->functions, loom_metal_air_function_record_t,
                          i)
            .name;
    s->function_name_offsets[i] = (uint32_t)s->strtab_length;
    if (name.size) {
      memcpy(s->strtab + s->strtab_length, name.data, name.size);
    }
    s->strtab_length += name.size;
  }
  return iree_ok_status();
}

// Assigns ids to globals, functions and constants in record order.
static void loom_metal_air_assign_module_value_ids(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  uint32_t next = 0;
  for (uint32_t i = 0; i < module->globals.count; ++i) {
    s->value_ids[LOOM_METAL_AIR_AT(&module->globals,
                                   loom_metal_air_global_record_t, i)
                     .value -
                 1] = next++;
  }
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    s->value_ids[LOOM_METAL_AIR_AT(&module->functions,
                                   loom_metal_air_function_record_t, i)
                     .value -
                 1] = next++;
  }
  for (uint32_t i = 0; i < module->constants.count; ++i) {
    s->value_ids[LOOM_METAL_AIR_AT(&module->constants, uint32_t, i) - 1] =
        next++;
  }
  s->module_value_count = next;
}

// Strings first, then value wrappers, then nodes, each in creation order.
// Creation order is a definition order because operands precede their users.
static void loom_metal_air_assign_metadata_ids(loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  uint32_t next = 0;
  for (int pass = 0; pass < 3; ++pass) {
    for (uint32_t i = 0; i < module->metadata.count; ++i) {
      if ((int)LOOM_METAL_AIR_AT(&module->metadata,
                                 loom_metal_air_metadata_record_t, i)
              .kind == pass) {
        s->metadata_ids[i] = next++;
      }
    }
  }
}

static iree_status_t loom_metal_air_collect_attribute_groups(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  const iree_host_size_t capacity =
      iree_max(module->attribute_list_sets.count, 1u);
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      s->allocator, capacity * sizeof(uint32_t), (void**)&s->group_sets));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      s->allocator, capacity * sizeof(uint32_t), (void**)&s->group_positions));
  for (uint32_t list = 0; list < module->attribute_lists.count; ++list) {
    const loom_metal_air_span_record_t* record = &LOOM_METAL_AIR_AT(
        &module->attribute_lists, loom_metal_air_span_record_t, list);
    for (uint32_t i = 0; i < record->count; ++i) {
      const uint32_t set = LOOM_METAL_AIR_AT(&module->attribute_list_sets,
                                             uint32_t, record->offset + i);
      if (set == LOOM_METAL_AIR_NONE) {
        continue;
      }
      const uint32_t position =
          i == 0 ? LOOM_METAL_AIR_ATTRIBUTE_INDEX_FUNCTION : i - 1;
      bool found = false;
      for (uint32_t g = 0; g < s->group_count && !found; ++g) {
        found = s->group_sets[g] == set && s->group_positions[g] == position;
      }
      if (!found) {
        s->group_sets[s->group_count] = set;
        s->group_positions[s->group_count] = position;
        ++s->group_count;
      }
    }
  }
  return iree_ok_status();
}

static uint32_t loom_metal_air_group_id(const loom_metal_air_serializer_t* s,
                                        uint32_t set, uint32_t position) {
  for (uint32_t g = 0; g < s->group_count; ++g) {
    if (s->group_sets[g] == set && s->group_positions[g] == position) {
      return g + 1;
    }
  }
  IREE_ASSERT_UNREACHABLE("attribute group not collected");
  return 0;
}

//===----------------------------------------------------------------------===//
// Module blocks

static iree_status_t loom_metal_air_emit_identification(
    loom_metal_air_serializer_t* s) {
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_IDENTIFICATION, 5));
  IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
  IREE_RETURN_IF_ERROR(
      loom_metal_air_emit(s, LOOM_METAL_AIR_IDENTIFICATION_STRING));
  loom_metal_air_record_push(&s->record, 0);
  IREE_RETURN_IF_ERROR(
      loom_metal_air_emit(s, LOOM_METAL_AIR_IDENTIFICATION_EPOCH));
  return loom_metal_bitstream_exit_block(&s->writer);
}

static iree_status_t loom_metal_air_emit_types(loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_TYPE, 4));
  IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
  loom_metal_air_record_push(&s->record, module->types.count);
  IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_TYPE_CODE_NUMENTRY));
  for (uint32_t i = 0; i < module->types.count; ++i) {
    const loom_metal_air_type_record_t* type = &LOOM_METAL_AIR_AT(
        &module->types, loom_metal_air_type_record_t, i);
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(
        &s->record, type->kind == LOOM_METAL_AIR_TYPE_FUNCTION ||
                            type->kind == LOOM_METAL_AIR_TYPE_STRUCT
                        ? 2 + type->count
                        : 2));
    uint32_t code = 0;
    switch (type->kind) {
      case LOOM_METAL_AIR_TYPE_VOID:
        code = LOOM_METAL_AIR_TYPE_CODE_VOID;
        break;
      case LOOM_METAL_AIR_TYPE_LABEL:
        code = LOOM_METAL_AIR_TYPE_CODE_LABEL;
        break;
      case LOOM_METAL_AIR_TYPE_METADATA:
        code = LOOM_METAL_AIR_TYPE_CODE_METADATA;
        break;
      case LOOM_METAL_AIR_TYPE_HALF:
        code = LOOM_METAL_AIR_TYPE_CODE_HALF;
        break;
      case LOOM_METAL_AIR_TYPE_BFLOAT:
        code = LOOM_METAL_AIR_TYPE_CODE_BFLOAT;
        break;
      case LOOM_METAL_AIR_TYPE_FLOAT:
        code = LOOM_METAL_AIR_TYPE_CODE_FLOAT;
        break;
      case LOOM_METAL_AIR_TYPE_DOUBLE:
        code = LOOM_METAL_AIR_TYPE_CODE_DOUBLE;
        break;
      case LOOM_METAL_AIR_TYPE_INTEGER:
        code = LOOM_METAL_AIR_TYPE_CODE_INTEGER;
        loom_metal_air_record_push(&s->record, type->count);
        break;
      case LOOM_METAL_AIR_TYPE_VECTOR:
        code = LOOM_METAL_AIR_TYPE_CODE_VECTOR;
        loom_metal_air_record_push(&s->record, type->count);
        loom_metal_air_record_push(&s->record, type->element - 1);
        break;
      case LOOM_METAL_AIR_TYPE_ARRAY:
        code = LOOM_METAL_AIR_TYPE_CODE_ARRAY;
        loom_metal_air_record_push(&s->record, type->count);
        loom_metal_air_record_push(&s->record, type->element - 1);
        break;
      case LOOM_METAL_AIR_TYPE_POINTER:
        code = LOOM_METAL_AIR_TYPE_CODE_POINTER;
        loom_metal_air_record_push(&s->record, type->element - 1);
        loom_metal_air_record_push(&s->record, type->count);
        break;
      case LOOM_METAL_AIR_TYPE_STRUCT: {
        code = LOOM_METAL_AIR_TYPE_CODE_STRUCT_ANON;
        loom_metal_air_record_push(&s->record, 0);  // packed
        for (uint64_t m = 0; m < type->count; ++m) {
          loom_metal_air_record_push(
              &s->record, LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                                            type->param_offset + m) -
                              1);
        }
        break;
      }
      case LOOM_METAL_AIR_TYPE_OPAQUE_STRUCT: {
        IREE_RETURN_IF_ERROR(
            loom_metal_air_record_begin(&s->record, type->name.size));
        for (iree_host_size_t c = 0; c < type->name.size; ++c) {
          loom_metal_air_record_push(&s->record, (uint8_t)type->name.data[c]);
        }
        IREE_RETURN_IF_ERROR(
            loom_metal_air_emit(s, LOOM_METAL_AIR_TYPE_CODE_STRUCT_NAME));
        IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
        loom_metal_air_record_push(&s->record, 0);
        code = LOOM_METAL_AIR_TYPE_CODE_OPAQUE;
        break;
      }
      case LOOM_METAL_AIR_TYPE_FUNCTION: {
        code = LOOM_METAL_AIR_TYPE_CODE_FUNCTION;
        loom_metal_air_record_push(&s->record, 0);  // vararg
        loom_metal_air_record_push(&s->record, type->element - 1);
        for (uint64_t p = 0; p < type->count; ++p) {
          loom_metal_air_record_push(
              &s->record, LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                                            type->param_offset + p) -
                              1);
        }
        break;
      }
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, code));
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

static iree_status_t loom_metal_air_emit_attributes(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  if (!module->attribute_lists.count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_PARAMATTR_GROUP, 3));
  for (uint32_t g = 0; g < s->group_count; ++g) {
    const loom_metal_air_span_record_t* set = &LOOM_METAL_AIR_AT(
        &module->attribute_sets, loom_metal_air_span_record_t,
        s->group_sets[g] - 1);
    iree_host_size_t length = 2;
    for (uint32_t i = 0; i < set->count; ++i) {
      const loom_metal_air_stored_attribute_t* attribute = &LOOM_METAL_AIR_AT(
          &module->attributes, loom_metal_air_stored_attribute_t,
          set->offset + i);
      length += 3 + attribute->key.size + attribute->value.size + 2;
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, length));
    loom_metal_air_record_push(&s->record, g + 1);
    loom_metal_air_record_push(&s->record, s->group_positions[g]);
    for (uint32_t i = 0; i < set->count; ++i) {
      const loom_metal_air_stored_attribute_t* attribute = &LOOM_METAL_AIR_AT(
          &module->attributes, loom_metal_air_stored_attribute_t,
          set->offset + i);
      if (attribute->kind == LOOM_METAL_AIR_ATTRIBUTE_STRING) {
        loom_metal_air_record_push(&s->record, attribute->value.size ? 4 : 3);
        for (iree_host_size_t c = 0; c < attribute->key.size; ++c) {
          loom_metal_air_record_push(&s->record,
                                     (uint8_t)attribute->key.data[c]);
        }
        loom_metal_air_record_push(&s->record, 0);
        if (attribute->value.size) {
          for (iree_host_size_t c = 0; c < attribute->value.size; ++c) {
            loom_metal_air_record_push(&s->record,
                                       (uint8_t)attribute->value.data[c]);
          }
          loom_metal_air_record_push(&s->record, 0);
        }
      } else if (attribute->kind == LOOM_METAL_AIR_ATTRIBUTE_ALIGN ||
                 attribute->kind == LOOM_METAL_AIR_ATTRIBUTE_DEREFERENCEABLE) {
        loom_metal_air_record_push(&s->record, 1);
        loom_metal_air_record_push(&s->record, attribute->kind);
        loom_metal_air_record_push(&s->record, attribute->int_value);
      } else {
        loom_metal_air_record_push(&s->record, 0);
        loom_metal_air_record_push(&s->record, attribute->kind);
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_air_emit(s, LOOM_METAL_AIR_PARAMATTR_GROUP_CODE_ENTRY));
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_exit_block(&s->writer));

  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_PARAMATTR, 3));
  for (uint32_t list = 0; list < module->attribute_lists.count; ++list) {
    const loom_metal_air_span_record_t* record = &LOOM_METAL_AIR_AT(
        &module->attribute_lists, loom_metal_air_span_record_t, list);
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, record->count));
    for (uint32_t i = 0; i < record->count; ++i) {
      const uint32_t set = LOOM_METAL_AIR_AT(&module->attribute_list_sets,
                                             uint32_t, record->offset + i);
      if (set != LOOM_METAL_AIR_NONE) {
        loom_metal_air_record_push(
            &s->record,
            loom_metal_air_group_id(
                s, set,
                i == 0 ? LOOM_METAL_AIR_ATTRIBUTE_INDEX_FUNCTION : i - 1));
      }
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_air_emit(s, LOOM_METAL_AIR_PARAMATTR_CODE_ENTRY));
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

static iree_status_t loom_metal_air_emit_global_values(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  for (uint32_t i = 0; i < module->globals.count; ++i) {
    const loom_metal_air_global_record_t* global = &LOOM_METAL_AIR_AT(
        &module->globals, loom_metal_air_global_record_t, i);
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 18));
    loom_metal_air_record_push(&s->record, s->global_name_offsets[i]);
    loom_metal_air_record_push(&s->record, global->name.size);
    loom_metal_air_record_push(&s->record, global->value_type - 1);
    loom_metal_air_record_push(
        &s->record, ((uint64_t)global->address_space << 2) | 2 |
                        (global->is_constant ? 1 : 0));
    loom_metal_air_record_push(
        &s->record, global->initializer
                        ? (uint64_t)s->value_ids[global->initializer - 1] + 1
                        : 0);
    loom_metal_air_record_push(&s->record, global->linkage);
    loom_metal_air_record_push(&s->record,
                               loom_metal_air_encode_alignment(
                                   global->alignment));
    loom_metal_air_record_push(&s->record, 0);  // section
    loom_metal_air_record_push(&s->record, 0);  // visibility
    loom_metal_air_record_push(&s->record, 0);  // thread_local
    // unnamed_addr for internal globals, as Apple writes threadgroup arrays.
    loom_metal_air_record_push(
        &s->record, global->linkage == LOOM_METAL_AIR_LINKAGE_INTERNAL ? 1 : 0);
    loom_metal_air_record_push(&s->record, 0);  // externally_initialized
    loom_metal_air_record_push(&s->record, 0);  // dllstorageclass
    loom_metal_air_record_push(&s->record, 0);  // comdat
    loom_metal_air_record_push(&s->record, 0);  // attributes
    loom_metal_air_record_push(
        &s->record, global->linkage == LOOM_METAL_AIR_LINKAGE_INTERNAL ? 1 : 0);
    loom_metal_air_record_push(&s->record, 0);  // partition offset
    loom_metal_air_record_push(&s->record, 0);  // partition size
    IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_MODULE_GLOBALVAR));
  }
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    const loom_metal_air_function_record_t* function = &LOOM_METAL_AIR_AT(
        &module->functions, loom_metal_air_function_record_t, i);
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 21));
    loom_metal_air_record_push(&s->record, s->function_name_offsets[i]);
    loom_metal_air_record_push(&s->record, function->name.size);
    loom_metal_air_record_push(&s->record, function->function_type - 1);
    loom_metal_air_record_push(&s->record, 0);  // calling convention
    loom_metal_air_record_push(&s->record, function->is_definition ? 0 : 1);
    loom_metal_air_record_push(&s->record, LOOM_METAL_AIR_LINKAGE_EXTERNAL);
    loom_metal_air_record_push(&s->record, function->attributes);
    loom_metal_air_record_push(&s->record, 0);  // alignment
    loom_metal_air_record_push(&s->record,
                               function->is_externally_defined ? 1 : 0);
    loom_metal_air_record_push(&s->record, 0);  // visibility
    loom_metal_air_record_push(&s->record, 0);  // gc
    loom_metal_air_record_push(&s->record, 2);  // local_unnamed_addr
    loom_metal_air_record_push(&s->record, 0);  // prologue data
    loom_metal_air_record_push(&s->record, 0);  // dllstorageclass
    loom_metal_air_record_push(&s->record, 0);  // comdat
    loom_metal_air_record_push(&s->record, 0);  // prefix data
    loom_metal_air_record_push(&s->record, 0);  // personality
    loom_metal_air_record_push(&s->record, 0);  // dso_local
    loom_metal_air_record_push(&s->record, 0);  // address space
    loom_metal_air_record_push(&s->record, 0);  // partition offset
    loom_metal_air_record_push(&s->record, 0);  // partition size
    IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_MODULE_FUNCTION));
  }
  return iree_ok_status();
}

static bool loom_metal_air_is_data_element(
    const loom_metal_air_module_t* module, loom_metal_air_type_t type) {
  const loom_metal_air_type_record_t* record =
      loom_metal_air_type_at(module, type);
  switch (record->kind) {
    case LOOM_METAL_AIR_TYPE_INTEGER:
      return record->count == 8 || record->count == 16 || record->count == 32 ||
             record->count == 64;
    case LOOM_METAL_AIR_TYPE_HALF:
    case LOOM_METAL_AIR_TYPE_BFLOAT:
    case LOOM_METAL_AIR_TYPE_FLOAT:
    case LOOM_METAL_AIR_TYPE_DOUBLE:
      return true;
    default:
      return false;
  }
}

// True when every element is an integer or floating constant of a data
// element type, so the aggregate serializes as CST_CODE_DATA.
static bool loom_metal_air_is_data_aggregate(
    const loom_metal_air_module_t* module,
    const loom_metal_air_value_record_t* record) {
  if (!loom_metal_air_is_data_element(
          module, loom_metal_air_type_element(module, record->type))) {
    return false;
  }
  for (uint64_t i = 0; i < record->payload; ++i) {
    const loom_metal_air_value_record_t* element = loom_metal_air_value_at(
        module,
        LOOM_METAL_AIR_AT(&module->operands, uint32_t, record->index + i));
    if (element->kind != LOOM_METAL_AIR_VALUE_CONSTANT ||
        (element->constant_kind != LOOM_METAL_AIR_CONSTANT_INT &&
         element->constant_kind != LOOM_METAL_AIR_CONSTANT_FLOAT &&
         element->constant_kind != LOOM_METAL_AIR_CONSTANT_NULL)) {
      return false;
    }
  }
  return true;
}

static iree_status_t loom_metal_air_emit_constants(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  if (!module->constants.count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_CONSTANTS, 4));
  loom_metal_air_type_t current_type = LOOM_METAL_AIR_NONE;
  for (uint32_t i = 0; i < module->constants.count; ++i) {
    const loom_metal_air_value_record_t* constant = loom_metal_air_value_at(
        module, LOOM_METAL_AIR_AT(&module->constants, uint32_t, i));
    if (constant->type != current_type) {
      IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
      loom_metal_air_record_push(&s->record, constant->type - 1);
      IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_CST_SETTYPE));
      current_type = constant->type;
    }
    const uint64_t element_count =
        constant->constant_kind == LOOM_METAL_AIR_CONSTANT_AGGREGATE
            ? constant->payload
            : 1;
    IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, element_count));
    uint32_t code = 0;
    switch (constant->constant_kind) {
      case LOOM_METAL_AIR_CONSTANT_INT:
        if (!constant->payload) {
          code = LOOM_METAL_AIR_CST_NULL;
        } else {
          code = LOOM_METAL_AIR_CST_INTEGER;
          loom_metal_air_record_push(
              &s->record,
              loom_metal_air_encode_signed(loom_metal_air_sign_extend(
                  constant->payload,
                  loom_metal_air_type_count(module, constant->type))));
        }
        break;
      case LOOM_METAL_AIR_CONSTANT_FLOAT:
        if (!constant->payload) {
          code = LOOM_METAL_AIR_CST_NULL;
        } else {
          code = LOOM_METAL_AIR_CST_FLOAT;
          loom_metal_air_record_push(&s->record, constant->payload);
        }
        break;
      case LOOM_METAL_AIR_CONSTANT_UNDEF:
        code = LOOM_METAL_AIR_CST_UNDEF;
        break;
      case LOOM_METAL_AIR_CONSTANT_POISON:
        code = LOOM_METAL_AIR_CST_POISON;
        break;
      case LOOM_METAL_AIR_CONSTANT_NULL:
        code = LOOM_METAL_AIR_CST_NULL;
        break;
      case LOOM_METAL_AIR_CONSTANT_AGGREGATE: {
        const bool is_data = loom_metal_air_is_data_aggregate(module, constant);
        code = is_data ? LOOM_METAL_AIR_CST_DATA : LOOM_METAL_AIR_CST_AGGREGATE;
        for (uint64_t e = 0; e < constant->payload; ++e) {
          const loom_metal_air_value_t element = LOOM_METAL_AIR_AT(
              &module->operands, uint32_t, constant->index + e);
          if (is_data) {
            const loom_metal_air_value_record_t* record =
                loom_metal_air_value_at(module, element);
            loom_metal_air_record_push(
                &s->record,
                record->constant_kind == LOOM_METAL_AIR_CONSTANT_NULL
                    ? 0
                    : record->payload);
          } else {
            loom_metal_air_record_push(&s->record,
                                       s->value_ids[element - 1]);
          }
        }
        break;
      }
    }
    IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, code));
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

static iree_status_t loom_metal_air_emit_name_list_block(
    loom_metal_air_serializer_t* s, uint32_t block_id, uint32_t abbrev_width,
    uint32_t code, const char* const* names, iree_host_size_t count,
    bool with_index) {
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_enter_subblock(&s->writer, block_id, abbrev_width));
  for (iree_host_size_t i = 0; i < count; ++i) {
    const uint64_t index = i;
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
        s, code, &index, with_index ? 1 : 0, iree_make_cstring_view(names[i])));
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

// Emits METADATA_STRINGS: [count, offset, blob] where the blob holds the
// VBR6 string lengths, word aligned, followed by the string bytes.
static iree_status_t loom_metal_air_emit_metadata_strings(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  uint32_t string_count = 0;
  iree_host_size_t character_count = 0;
  for (uint32_t i = 0; i < module->metadata.count; ++i) {
    const loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
        &module->metadata, loom_metal_air_metadata_record_t, i);
    if (record->kind == LOOM_METAL_AIR_MD_STRING) {
      ++string_count;
      character_count += record->string.size;
    }
  }
  if (!string_count) {
    return iree_ok_status();
  }
  loom_metal_bitstream_writer_t lengths;
  loom_metal_bitstream_writer_initialize(s->allocator, &lengths);
  uint8_t* blob = NULL;
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < module->metadata.count && iree_status_is_ok(status);
       ++i) {
    const loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
        &module->metadata, loom_metal_air_metadata_record_t, i);
    if (record->kind == LOOM_METAL_AIR_MD_STRING) {
      status = loom_metal_bitstream_emit_vbr(&lengths, record->string.size, 6);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_metal_bitstream_align_to_word(&lengths);
  }
  iree_const_byte_span_t length_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    length_bytes = loom_metal_bitstream_writer_contents(&lengths);
    status = iree_allocator_malloc(s->allocator,
                                   length_bytes.data_length + character_count,
                                   (void**)&blob);
  }
  uint32_t abbrev_id = 0;
  if (iree_status_is_ok(status)) {
    memcpy(blob, length_bytes.data, length_bytes.data_length);
    iree_host_size_t cursor = length_bytes.data_length;
    for (uint32_t i = 0; i < module->metadata.count; ++i) {
      const loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
          &module->metadata, loom_metal_air_metadata_record_t, i);
      if (record->kind == LOOM_METAL_AIR_MD_STRING && record->string.size) {
        memcpy(blob + cursor, record->string.data, record->string.size);
        cursor += record->string.size;
      }
    }
    const loom_metal_bitstream_abbrev_op_t ops[] = {
        loom_metal_bitstream_abbrev_op_literal(LOOM_METAL_AIR_METADATA_STRINGS),
        loom_metal_bitstream_abbrev_op_vbr(6),
        loom_metal_bitstream_abbrev_op_vbr(6),
        loom_metal_bitstream_abbrev_op_blob(),
    };
    status = loom_metal_bitstream_define_abbrev(&s->writer, ops,
                                                IREE_ARRAYSIZE(ops), &abbrev_id);
  }
  if (iree_status_is_ok(status)) {
    const uint64_t values[2] = {string_count, length_bytes.data_length};
    status = loom_metal_bitstream_emit_abbrev_record(
        &s->writer, abbrev_id, LOOM_METAL_AIR_METADATA_STRINGS, values, 2,
        iree_make_const_byte_span(blob,
                                  length_bytes.data_length + character_count));
  }
  iree_allocator_free(s->allocator, blob);
  loom_metal_bitstream_writer_deinitialize(&lengths);
  return status;
}

static iree_status_t loom_metal_air_emit_metadata(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  if (!module->metadata.count && !module->named_metadata.count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_METADATA, 3));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_metadata_strings(s));
  for (int pass = LOOM_METAL_AIR_MD_VALUE; pass <= LOOM_METAL_AIR_MD_NODE;
       ++pass) {
    for (uint32_t i = 0; i < module->metadata.count; ++i) {
      const loom_metal_air_metadata_record_t* record = &LOOM_METAL_AIR_AT(
          &module->metadata, loom_metal_air_metadata_record_t, i);
      if ((int)record->kind != pass) {
        continue;
      }
      if (record->kind == LOOM_METAL_AIR_MD_VALUE) {
        IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 2));
        loom_metal_air_record_push(
            &s->record, loom_metal_air_value_type(module, record->value) - 1);
        loom_metal_air_record_push(&s->record,
                                   s->value_ids[record->value - 1]);
        IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_METADATA_VALUE));
      } else {
        IREE_RETURN_IF_ERROR(
            loom_metal_air_record_begin(&s->record, record->operand_count));
        for (uint32_t o = 0; o < record->operand_count; ++o) {
          const loom_metal_air_metadata_t operand =
              LOOM_METAL_AIR_AT(&module->metadata_operands, uint32_t,
                                record->operand_offset + o);
          loom_metal_air_record_push(
              &s->record,
              operand ? (uint64_t)s->metadata_ids[operand - 1] + 1 : 0);
        }
        IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_METADATA_NODE));
      }
    }
  }
  for (uint32_t i = 0; i < module->named_metadata.count; ++i) {
    const loom_metal_air_named_metadata_t* named = &LOOM_METAL_AIR_AT(
        &module->named_metadata, loom_metal_air_named_metadata_t, i);
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
        s, LOOM_METAL_AIR_METADATA_NAME, NULL, 0, named->name));
    IREE_RETURN_IF_ERROR(
        loom_metal_air_record_begin(&s->record, named->operands.count));
    for (uint32_t o = 0; o < named->operands.count; ++o) {
      loom_metal_air_record_push(
          &s->record,
          s->metadata_ids[LOOM_METAL_AIR_AT(&named->operands, uint32_t, o) -
                          1]);
    }
    IREE_RETURN_IF_ERROR(
        loom_metal_air_emit(s, LOOM_METAL_AIR_METADATA_NAMED_NODE));
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

//===----------------------------------------------------------------------===//
// Function bodies

// Assigns ids to the parameters and instruction results of |function| after
// the module values. Returns the number of function-local values.
static uint32_t loom_metal_air_assign_function_value_ids(
    loom_metal_air_serializer_t* s,
    const loom_metal_air_function_record_t* function) {
  const loom_metal_air_module_t* module = s->module;
  uint32_t next = s->module_value_count;
  const uint32_t param_count =
      (uint32_t)loom_metal_air_type_count(module, function->function_type);
  for (uint32_t i = 0; i < param_count; ++i) {
    s->value_ids[function->first_parameter + i - 1] = next++;
  }
  for (loom_metal_air_block_t block = function->first_block; block;
       block = loom_metal_air_block_at(module, block)->next) {
    for (uint32_t link = loom_metal_air_block_at(module, block)->first_instruction;
         link; link = loom_metal_air_instruction_at(module, link - 1)->next) {
      const loom_metal_air_instruction_record_t* instruction =
          loom_metal_air_instruction_at(module, link - 1);
      if (instruction->result) {
        s->value_ids[instruction->result - 1] = next++;
      }
    }
  }
  return next - s->module_value_count;
}

static inline uint32_t loom_metal_air_value_id(
    const loom_metal_air_serializer_t* s, loom_metal_air_value_t value) {
  return s->value_ids[value - 1];
}

// Pushes the relative id of |value|: InstID - ValueID in 32-bit arithmetic.
static void loom_metal_air_push_value(loom_metal_air_serializer_t* s,
                                      uint32_t inst_id,
                                      loom_metal_air_value_t value) {
  loom_metal_air_record_push(
      &s->record, (uint32_t)(inst_id - loom_metal_air_value_id(s, value)));
}

// Pushes the relative id of |value| and, for forward references, its type.
static void loom_metal_air_push_value_and_type(loom_metal_air_serializer_t* s,
                                               uint32_t inst_id,
                                               loom_metal_air_value_t value) {
  loom_metal_air_push_value(s, inst_id, value);
  if (loom_metal_air_value_id(s, value) >= inst_id) {
    loom_metal_air_record_push(
        &s->record, loom_metal_air_value_type(s->module, value) - 1);
  }
}

static iree_status_t loom_metal_air_emit_instruction(
    loom_metal_air_serializer_t* s,
    const loom_metal_air_instruction_record_t* instruction, uint32_t inst_id) {
  const loom_metal_air_module_t* module = s->module;
  const uint32_t* operands =
      instruction->opcode == LOOM_METAL_AIR_OP_PHI
          ? NULL
          : &LOOM_METAL_AIR_AT(&module->operands, uint32_t,
                               instruction->operand_offset);
  IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(
      &s->record, 8 + 2 * (iree_host_size_t)instruction->operand_count));
  uint32_t code = 0;
  switch (instruction->opcode) {
    case LOOM_METAL_AIR_OP_BINOP:
      code = LOOM_METAL_AIR_FUNC_BINOP;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value(s, inst_id, operands[1]);
      loom_metal_air_record_push(&s->record, instruction->sub);
      if (instruction->flags) {
        loom_metal_air_record_push(&s->record, instruction->flags);
      }
      break;
    case LOOM_METAL_AIR_OP_FNEG:
      code = LOOM_METAL_AIR_FUNC_UNOP;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_record_push(&s->record, 0);
      if (instruction->flags) {
        loom_metal_air_record_push(&s->record, instruction->flags);
      }
      break;
    case LOOM_METAL_AIR_OP_CAST:
      code = LOOM_METAL_AIR_FUNC_CAST;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_value_type(module, instruction->result) -
                          1);
      loom_metal_air_record_push(&s->record, instruction->sub);
      break;
    case LOOM_METAL_AIR_OP_CMP:
      code = LOOM_METAL_AIR_FUNC_CMP2;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value(s, inst_id, operands[1]);
      loom_metal_air_record_push(&s->record, instruction->sub);
      if (instruction->flags) {
        loom_metal_air_record_push(&s->record, instruction->flags);
      }
      break;
    case LOOM_METAL_AIR_OP_SELECT:
      code = LOOM_METAL_AIR_FUNC_VSELECT;
      loom_metal_air_push_value_and_type(s, inst_id, operands[1]);
      loom_metal_air_push_value(s, inst_id, operands[2]);
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      if (instruction->flags) {
        loom_metal_air_record_push(&s->record, instruction->flags);
      }
      break;
    case LOOM_METAL_AIR_OP_EXTRACT_ELEMENT:
      code = LOOM_METAL_AIR_FUNC_EXTRACTELT;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value_and_type(s, inst_id, operands[1]);
      break;
    case LOOM_METAL_AIR_OP_INSERT_ELEMENT:
      code = LOOM_METAL_AIR_FUNC_INSERTELT;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value(s, inst_id, operands[1]);
      loom_metal_air_push_value_and_type(s, inst_id, operands[2]);
      break;
    case LOOM_METAL_AIR_OP_SHUFFLE_VECTOR:
      code = LOOM_METAL_AIR_FUNC_SHUFFLEVEC;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value(s, inst_id, operands[1]);
      loom_metal_air_push_value(s, inst_id, operands[2]);
      break;
    case LOOM_METAL_AIR_OP_EXTRACT_VALUE:
      code = LOOM_METAL_AIR_FUNC_EXTRACTVAL;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_record_push(&s->record, instruction->sub);
      break;
    case LOOM_METAL_AIR_OP_INSERT_VALUE:
      code = LOOM_METAL_AIR_FUNC_INSERTVAL;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_push_value_and_type(s, inst_id, operands[1]);
      loom_metal_air_record_push(&s->record, instruction->sub);
      break;
    case LOOM_METAL_AIR_OP_GEP:
      code = LOOM_METAL_AIR_FUNC_GEP;
      loom_metal_air_record_push(&s->record, instruction->flags);
      loom_metal_air_record_push(&s->record, instruction->aux - 1);
      for (uint32_t i = 0; i < instruction->operand_count; ++i) {
        loom_metal_air_push_value_and_type(s, inst_id, operands[i]);
      }
      break;
    case LOOM_METAL_AIR_OP_LOAD:
      code = LOOM_METAL_AIR_FUNC_LOAD;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_value_type(module, instruction->result) -
                          1);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_encode_alignment(instruction->aux));
      loom_metal_air_record_push(&s->record, 0);  // volatile
      break;
    case LOOM_METAL_AIR_OP_STORE:
      code = LOOM_METAL_AIR_FUNC_STORE;
      loom_metal_air_push_value_and_type(s, inst_id, operands[1]);
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_encode_alignment(instruction->aux));
      loom_metal_air_record_push(&s->record, 0);  // volatile
      break;
    case LOOM_METAL_AIR_OP_ALLOCA:
      // Allocated type, count type, absolute count id, alignment and flags.
      code = LOOM_METAL_AIR_FUNC_ALLOCA;
      loom_metal_air_record_push(
          &s->record,
          loom_metal_air_type_element(
              module, loom_metal_air_value_type(module, instruction->result)) -
              1);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_value_type(module, operands[0]) - 1);
      loom_metal_air_record_push(&s->record,
                                 loom_metal_air_value_id(s, operands[0]));
      loom_metal_air_record_push(
          &s->record, loom_metal_air_encode_alignment(instruction->aux) |
                          (1ull << LOOM_METAL_AIR_ALLOCA_EXPLICIT_TYPE_BIT));
      break;
    case LOOM_METAL_AIR_OP_CALL: {
      code = LOOM_METAL_AIR_FUNC_CALL;
      const loom_metal_air_function_record_t* callee =
          loom_metal_air_function_at(module, operands[0]);
      loom_metal_air_record_push(&s->record, instruction->aux);
      loom_metal_air_record_push(
          &s->record,
          (1ull << LOOM_METAL_AIR_CALL_EXPLICIT_TYPE_BIT) |
              ((uint64_t)instruction->sub << LOOM_METAL_AIR_CALL_TAIL_BIT) |
              (instruction->flags ? (1ull << LOOM_METAL_AIR_CALL_FMF_BIT)
                                  : 0));
      if (instruction->flags) {
        loom_metal_air_record_push(&s->record, instruction->flags);
      }
      loom_metal_air_record_push(&s->record, callee->function_type - 1);
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      for (uint32_t i = 1; i < instruction->operand_count; ++i) {
        loom_metal_air_push_value(s, inst_id, operands[i]);
      }
      break;
    }
    case LOOM_METAL_AIR_OP_PHI: {
      code = LOOM_METAL_AIR_FUNC_PHI;
      loom_metal_air_record_push(
          &s->record, loom_metal_air_value_type(module, instruction->result) -
                          1);
      for (uint32_t edge = instruction->operand_offset; edge;) {
        const loom_metal_air_phi_edge_t* record = &LOOM_METAL_AIR_AT(
            &module->phi_edges, loom_metal_air_phi_edge_t, edge - 1);
        loom_metal_air_record_push(
            &s->record,
            loom_metal_air_encode_signed(
                (int64_t)inst_id -
                (int64_t)loom_metal_air_value_id(s, record->value)));
        loom_metal_air_record_push(
            &s->record, loom_metal_air_block_at(module, record->block)->ordinal);
        edge = record->next;
      }
      break;
    }
    case LOOM_METAL_AIR_OP_FREEZE:
      code = LOOM_METAL_AIR_FUNC_FREEZE;
      loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      break;
    case LOOM_METAL_AIR_OP_BR:
      code = LOOM_METAL_AIR_FUNC_BR;
      loom_metal_air_record_push(
          &s->record, loom_metal_air_block_at(module, operands[0])->ordinal);
      break;
    case LOOM_METAL_AIR_OP_COND_BR:
      code = LOOM_METAL_AIR_FUNC_BR;
      loom_metal_air_record_push(
          &s->record, loom_metal_air_block_at(module, operands[1])->ordinal);
      loom_metal_air_record_push(
          &s->record, loom_metal_air_block_at(module, operands[2])->ordinal);
      loom_metal_air_push_value(s, inst_id, operands[0]);
      break;
    case LOOM_METAL_AIR_OP_RET:
      code = LOOM_METAL_AIR_FUNC_RET;
      if (instruction->operand_count) {
        loom_metal_air_push_value_and_type(s, inst_id, operands[0]);
      }
      break;
    case LOOM_METAL_AIR_OP_UNREACHABLE:
      code = LOOM_METAL_AIR_FUNC_UNREACHABLE;
      break;
  }
  return loom_metal_air_emit(s, code);
}

static iree_status_t loom_metal_air_emit_function_body(
    loom_metal_air_serializer_t* s, uint32_t ordinal) {
  const loom_metal_air_module_t* module = s->module;
  const loom_metal_air_function_record_t* function = &LOOM_METAL_AIR_AT(
      &module->functions, loom_metal_air_function_record_t, ordinal);
  loom_metal_air_assign_function_value_ids(s, function);
  s->function_offsets[ordinal] =
      (loom_metal_bitstream_writer_bit_position(&s->writer) -
       LOOM_METAL_AIR_MAGIC_BIT_OFFSET) /
      32;
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_FUNCTION, 4));
  IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
  loom_metal_air_record_push(&s->record, function->block_count);
  IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_FUNC_DECLAREBLOCKS));
  uint32_t inst_id =
      s->module_value_count +
      (uint32_t)loom_metal_air_type_count(module, function->function_type);
  for (loom_metal_air_block_t block = function->first_block; block;
       block = loom_metal_air_block_at(module, block)->next) {
    for (uint32_t link = loom_metal_air_block_at(module, block)->first_instruction;
         link; link = loom_metal_air_instruction_at(module, link - 1)->next) {
      const loom_metal_air_instruction_record_t* instruction =
          loom_metal_air_instruction_at(module, link - 1);
      IREE_RETURN_IF_ERROR(
          loom_metal_air_emit_instruction(s, instruction, inst_id));
      if (instruction->result) {
        ++inst_id;
      }
    }
  }
  return loom_metal_bitstream_exit_block(&s->writer);
}

//===----------------------------------------------------------------------===//
// Driver

static iree_status_t loom_metal_air_serialize_module(
    loom_metal_air_serializer_t* s) {
  const loom_metal_air_module_t* module = s->module;
  IREE_RETURN_IF_ERROR(
      loom_metal_bitstream_emit_wrapper_header_placeholder(&s->writer));
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_emit_magic(&s->writer));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_identification(s));

  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_MODULE, 3));
  IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 1));
  loom_metal_air_record_push(&s->record, 2);
  IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_MODULE_VERSION));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_types(s));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_attributes(s));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
      s, LOOM_METAL_AIR_MODULE_TRIPLE, NULL, 0, module->triple));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
      s, LOOM_METAL_AIR_MODULE_DATALAYOUT, NULL, 0, module->datalayout));
  if (module->source_filename.size) {
    IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
        s, LOOM_METAL_AIR_MODULE_SOURCE_FILENAME, NULL, 0,
        module->source_filename));
  }
  // One section name, referenced as section 1 by externally defined
  // declarations.
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    if (LOOM_METAL_AIR_AT(&module->functions, loom_metal_air_function_record_t,
                          i)
            .is_externally_defined) {
      IREE_RETURN_IF_ERROR(loom_metal_air_emit_string_record(
          s, LOOM_METAL_AIR_MODULE_SECTIONNAME, NULL, 0,
          IREE_SV(LOOM_METAL_AIR_EXTERNALLY_DEFINED_SECTION)));
      break;
    }
  }
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_global_values(s));

  // VSTOFFSET is a fixed 32-bit field so the symbol table offset can be
  // backpatched once the function bodies are written.
  bool has_definitions = false;
  for (uint32_t i = 0; i < module->functions.count; ++i) {
    has_definitions |= LOOM_METAL_AIR_AT(&module->functions,
                                         loom_metal_air_function_record_t, i)
                           .is_definition;
  }
  uint64_t vst_offset_field = 0;
  if (has_definitions) {
    const loom_metal_bitstream_abbrev_op_t ops[] = {
        loom_metal_bitstream_abbrev_op_literal(LOOM_METAL_AIR_MODULE_VSTOFFSET),
        loom_metal_bitstream_abbrev_op_fixed(32),
    };
    uint32_t abbrev_id = 0;
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_define_abbrev(
        &s->writer, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
    vst_offset_field = loom_metal_bitstream_writer_bit_position(&s->writer) +
                       s->writer.abbrev_width;
    const uint64_t placeholder = 0;
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_emit_abbrev_record(
        &s->writer, abbrev_id, LOOM_METAL_AIR_MODULE_VSTOFFSET, &placeholder,
        1, iree_const_byte_span_empty()));
  }

  IREE_RETURN_IF_ERROR(loom_metal_air_emit_constants(s));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_name_list_block(
      s, LOOM_METAL_AIR_BLOCK_METADATA_KIND, 3, LOOM_METAL_AIR_METADATA_KIND,
      loom_metal_air_metadata_kind_names,
      IREE_ARRAYSIZE(loom_metal_air_metadata_kind_names), true));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_metadata(s));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_name_list_block(
      s, LOOM_METAL_AIR_BLOCK_OPERAND_BUNDLE_TAGS, 3,
      LOOM_METAL_AIR_OPERAND_BUNDLE_TAG, loom_metal_air_operand_bundle_tags,
      IREE_ARRAYSIZE(loom_metal_air_operand_bundle_tags), false));
  IREE_RETURN_IF_ERROR(loom_metal_air_emit_name_list_block(
      s, LOOM_METAL_AIR_BLOCK_SYNC_SCOPE_NAMES, 2,
      LOOM_METAL_AIR_SYNC_SCOPE_NAME, loom_metal_air_sync_scope_names,
      IREE_ARRAYSIZE(loom_metal_air_sync_scope_names), false));

  for (uint32_t i = 0; i < module->functions.count; ++i) {
    if (LOOM_METAL_AIR_AT(&module->functions, loom_metal_air_function_record_t,
                          i)
            .is_definition) {
      IREE_RETURN_IF_ERROR(loom_metal_air_emit_function_body(s, i));
    }
  }

  if (has_definitions) {
    const uint64_t vst_offset =
        (loom_metal_bitstream_writer_bit_position(&s->writer) -
         LOOM_METAL_AIR_MAGIC_BIT_OFFSET) /
        32;
    loom_metal_bitstream_backpatch_u32(&s->writer, vst_offset_field,
                                       (uint32_t)vst_offset);
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
        &s->writer, LOOM_METAL_AIR_BLOCK_VALUE_SYMTAB, 4));
    for (uint32_t i = 0; i < module->functions.count; ++i) {
      const loom_metal_air_function_record_t* function = &LOOM_METAL_AIR_AT(
          &module->functions, loom_metal_air_function_record_t, i);
      if (!function->is_definition) {
        continue;
      }
      IREE_RETURN_IF_ERROR(loom_metal_air_record_begin(&s->record, 2));
      loom_metal_air_record_push(&s->record,
                                 loom_metal_air_value_id(s, function->value));
      loom_metal_air_record_push(&s->record, s->function_offsets[i]);
      IREE_RETURN_IF_ERROR(loom_metal_air_emit(s, LOOM_METAL_AIR_VST_FNENTRY));
    }
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_exit_block(&s->writer));
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_exit_block(&s->writer));

  IREE_RETURN_IF_ERROR(loom_metal_bitstream_enter_subblock(
      &s->writer, LOOM_METAL_AIR_BLOCK_STRTAB, 3));
  {
    const loom_metal_bitstream_abbrev_op_t ops[] = {
        loom_metal_bitstream_abbrev_op_literal(LOOM_METAL_AIR_STRTAB_BLOB),
        loom_metal_bitstream_abbrev_op_blob(),
    };
    uint32_t abbrev_id = 0;
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_define_abbrev(
        &s->writer, ops, IREE_ARRAYSIZE(ops), &abbrev_id));
    IREE_RETURN_IF_ERROR(loom_metal_bitstream_emit_abbrev_record(
        &s->writer, abbrev_id, LOOM_METAL_AIR_STRTAB_BLOB, NULL, 0,
        iree_make_const_byte_span(s->strtab, s->strtab_length)));
  }
  IREE_RETURN_IF_ERROR(loom_metal_bitstream_exit_block(&s->writer));
  return loom_metal_bitstream_finalize_wrapper(&s->writer,
                                               LOOM_METAL_AIR_WRAPPER_CPU_TYPE);
}

iree_status_t loom_metal_air_module_serialize(
    const loom_metal_air_module_t* module, iree_allocator_t allocator,
    iree_byte_span_t* out_contents) {
  *out_contents = iree_make_byte_span(NULL, 0);
  loom_metal_air_serializer_t s = {
      .module = module,
      .allocator = allocator,
      .record = {.allocator = allocator},
  };
  loom_metal_bitstream_writer_initialize(allocator, &s.writer);
  iree_status_t status = iree_allocator_malloc(
      allocator, iree_max(module->values.count, 1u) * sizeof(uint32_t),
      (void**)&s.value_ids);
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        allocator, iree_max(module->metadata.count, 1u) * sizeof(uint32_t),
        (void**)&s.metadata_ids);
  }
  if (iree_status_is_ok(status)) {
    status = iree_allocator_malloc(
        allocator, iree_max(module->functions.count, 1u) * sizeof(uint64_t),
        (void**)&s.function_offsets);
  }
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_build_strtab(&s);
  }
  if (iree_status_is_ok(status)) {
    status = loom_metal_air_collect_attribute_groups(&s);
  }
  if (iree_status_is_ok(status)) {
    loom_metal_air_assign_module_value_ids(&s);
    loom_metal_air_assign_metadata_ids(&s);
    status = loom_metal_air_serialize_module(&s);
  }
  if (iree_status_is_ok(status)) {
    loom_metal_bitstream_writer_release_contents(&s.writer, out_contents);
  }
  loom_metal_bitstream_writer_deinitialize(&s.writer);
  iree_allocator_free(allocator, s.record.values);
  iree_allocator_free(allocator, s.value_ids);
  iree_allocator_free(allocator, s.metadata_ids);
  iree_allocator_free(allocator, s.function_offsets);
  iree_allocator_free(allocator, s.strtab);
  iree_allocator_free(allocator, s.global_name_offsets);
  iree_allocator_free(allocator, s.function_name_offsets);
  iree_allocator_free(allocator, s.group_sets);
  iree_allocator_free(allocator, s.group_positions);
  return status;
}
