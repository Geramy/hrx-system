# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.dialect.globals import defs as globals_defs
from loom.dialect.index import defs as index
from loom.dialect.kernel import defs as kernel
from loom.dialect.scalar import conversion
from loom.dialect.scf import defs as scf
from loom.dialect.vector import defs as vector
from loom.dialect.view import defs as view
from loom.target.arch.metal.contracts import (
    METAL_AIR_CORE_CONTRACT_DIALECT_OPS,
    METAL_AIR_CORE_CONTRACT_FRAGMENT,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorMatrixRule,
    DescriptorRule,
    GuardKind,
    RecipeRule,
    SourceMemoryAddressBase,
    SourceMemoryAddressLayout,
    SourceMemoryOperation,
    SourceMemoryRootKind,
    compile_lower_rule_set,
)

_CASES = METAL_AIR_CORE_CONTRACT_FRAGMENT.cases


def _rules(source_op) -> list[DescriptorRule]:
    return [
        case
        for case in _CASES
        if isinstance(case, DescriptorRule) and case.source_op is source_op
    ]


def _emitted_keys(rule: DescriptorRule) -> list[str]:
    return [emit.descriptor.key for emit in rule.emit]


def _enum_guard(rule: DescriptorRule, field: str) -> str | None:
    for guard in rule.guards:
        if guard.kind is GuardKind.ENUM_ATTR_EQUALS and guard.field == field:
            return guard.enum_keyword
    return None


def test_fragment_compiles_to_lower_rules():
    compiled = compile_lower_rule_set(
        METAL_AIR_CORE_CONTRACT_FRAGMENT,
        dialect_ops=METAL_AIR_CORE_CONTRACT_DIALECT_OPS,
    )
    assert compiled.name == "metal.air.core"
    assert compiled.rules


def test_fragment_publishes_the_air_core_header():
    assert METAL_AIR_CORE_CONTRACT_FRAGMENT.name == "metal.air.core"
    assert (
        METAL_AIR_CORE_CONTRACT_FRAGMENT.public_header
        == "loom/target/arch/metal/contracts/air_core.h"
    )
    assert sorted(METAL_AIR_CORE_CONTRACT_DIALECT_OPS) == [
        "buffer",
        "global",
        "index",
        "kernel",
        "scalar",
        "scf",
        "vector",
        "view",
    ]


def test_constants_emit_one_const_packet():
    for source_op in (conversion.scalar_constant, index.index_constant):
        rules = _rules(source_op)
        assert rules
        for rule in rules:
            (emit,) = rule.emit
            assert emit.descriptor.key == "metal.const"
            assert emit.form is DescriptorEmitForm.CONST
            assert "bits" in emit.immediates


def test_index_division_uses_unsigned_forms_without_sign_facts():
    # index.div/rem are defined on non-negative coordinates with positive
    # divisors, so they need no value facts.
    for source_op, key in ((index.index_div, "metal.udiv"), (index.index_rem, "metal.urem")):
        (rule,) = _rules(source_op)
        assert _emitted_keys(rule) == [key]
        assert all(guard.kind is GuardKind.VALUE_TYPE for guard in rule.guards)


def test_index_scale_sign_extends_before_the_offset_multiply():
    (rule,) = _rules(index.index_scale)
    assert _emitted_keys(rule) == ["metal.sext", "metal.mul"]


def test_global_and_workgroup_accesses_address_from_distinct_roots():
    seen = set()
    for source_op in (view.view_load, view.view_store):
        for rule in _rules(source_op):
            (emit,) = rule.emit
            memory = emit.source_memory
            materializer = emit.source_memory_address_materializer
            space = emit.descriptor.key.rsplit(".", 1)[1]
            # Byte coordinates are root-relative in both spaces, so a view at
            # a nonzero offset into threadgroup storage is not offset twice.
            assert materializer.base is SourceMemoryAddressBase.ROOT
            if space == "device":
                assert memory.root_kind is SourceMemoryRootKind.ANY
                assert "global" in memory.memory_spaces
            else:
                assert space == "threadgroup"
                assert memory.root_kind is SourceMemoryRootKind.ALLOCA
                assert memory.memory_spaces == ("workgroup",)
            assert materializer.address.key == f"metal.ptr.offset.{space}"
            assert emit.immediates["alignment"] == memory.element_byte_count
            seen.add((source_op.name, space, memory.operation))
    assert seen == {
        ("view.load", "device", SourceMemoryOperation.LOAD),
        ("view.load", "threadgroup", SourceMemoryOperation.LOAD),
        ("view.store", "device", SourceMemoryOperation.STORE),
        ("view.store", "threadgroup", SourceMemoryOperation.STORE),
    }


def test_builtins_cover_every_dimension():
    for source_op, name in (
        (kernel.kernel_workitem_id, "thread_position_in_threadgroup"),
        (kernel.kernel_workgroup_id, "threadgroup_position_in_grid"),
        (kernel.kernel_workgroup_size, "threads_per_threadgroup"),
    ):
        keys = {
            (_enum_guard(rule, "dimension"), _emitted_keys(rule)[0])
            for rule in _rules(source_op)
        }
        assert keys == {(d, f"metal.{name}.{d}") for d in ("x", "y", "z")}


def test_subgroup_shuffles_require_full_width_and_lower_used_validity():
    rules = _rules(kernel.kernel_subgroup_shuffle)
    modes = {_enum_guard(rule, "mode") for rule in rules}
    assert modes == {"xor", "up", "down", "index"}
    for rule in rules:
        kinds = {guard.kind for guard in rule.guards}
        assert GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE in kinds
        emitted = [emit.descriptor.key for emit in rule.emit]
        if GuardKind.VALUE_NO_USES in kinds:
            assert len(emitted) == 1
        else:
            # A used validity result is computed by the companion descriptor.
            assert emitted == [emitted[0], f"{emitted[0]}_valid"]


def test_atomics_admit_only_relaxed_ordering():
    for source_op in (view.view_atomic_rmw, view.view_atomic_reduce):
        rules = _rules(source_op)
        assert rules
        for rule in rules:
            assert _enum_guard(rule, "ordering") == "relaxed"


def test_vector_construction_inserts_each_lane_after_the_first():
    rules = _rules(vector.vector_from_elements)
    assert rules
    four_lane = [
        rule
        for rule in rules
        if any(
            guard.kind is GuardKind.OPERAND_SEGMENT_COUNT and guard.count == 4
            for guard in rule.guards
        )
    ]
    assert four_lane
    for rule in four_lane:
        assert _emitted_keys(rule) == ["metal.splat"] + ["metal.insertelement"] * 3


def test_vector_mma_selects_through_the_descriptor_matrix_query():
    rules = [
        case
        for case in _CASES
        if isinstance(case, DescriptorMatrixRule)
        and case.source_op is vector.vector_mma
    ]
    assert len(rules) == 1


def test_simdgroup_matrix_memory_covers_spaces_elements_and_layouts():
    seen = set()
    for source_op, operation in (
        (vector.vector_fragment_load, "load"),
        (vector.vector_fragment_store, "store"),
    ):
        for rule in _rules(source_op):
            (emit,) = rule.emit
            space = emit.descriptor.key.rsplit(".", 1)[1]
            assert emit.descriptor.key == (
                f"metal.simdgroup_matrix_{operation}.{space}"
            )
            memory = emit.source_memory
            transpose = emit.immediates["transpose"]
            assert memory.address_layout is (
                SourceMemoryAddressLayout.COLUMN_MAJOR
                if transpose
                else SourceMemoryAddressLayout.ROW_MAJOR
            )
            assert memory.require_subgroup_uniform
            assert emit.source_memory_address_materializer.base is (
                SourceMemoryAddressBase.ROOT
            )
            seen.add((operation, space, memory.element_byte_count, transpose))
    assert seen == {
        (operation, space, byte_count, transpose)
        for operation in ("load", "store")
        for space in ("device", "threadgroup")
        for byte_count in (2, 4)
        for transpose in (0, 1)
    }


def test_read_only_global_loads_lower_through_the_target_recipe():
    recipes = [
        case
        for case in _CASES
        if isinstance(case, RecipeRule) and case.source_op is globals_defs.global_load
    ]
    assert len(recipes) == 1
    assert "global" in METAL_AIR_CORE_CONTRACT_DIALECT_OPS


def test_buffer_select_uses_the_device_pointer_select():
    keys = [_emitted_keys(rule) for rule in _rules(scf.scf_select)]
    assert ["metal.select.device"] in keys
