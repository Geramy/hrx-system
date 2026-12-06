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
    _BYTE_WIDTH,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorMatrixRule,
    DescriptorRule,
    Guard,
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
    carrier_guards = (
        GuardKind.VALUE_TYPE,
        GuardKind.VALUE_MATERIALIZABLE,
        GuardKind.LOW_VALUE_REPRESENTATION,
    )
    for source_op, key in ((index.index_div, "metal.udiv"), (index.index_rem, "metal.urem")):
        rules = _rules(source_op)
        assert rules
        for rule in rules:
            assert _emitted_keys(rule)[0] == key
            assert all(guard.kind in carrier_guards for guard in rule.guards)


def test_index_arithmetic_varies_only_its_carriers():
    # Widest variant first: wide computation into a wide result, wide
    # computation truncated into a native result, native computation extended
    # into a wide result, and native computation.
    rules = sorted(_rules(index.index_add), key=lambda rule: -rule.priority)
    index_rules = [
        rule
        for rule in rules
        if any(
            guard.kind is GuardKind.VALUE_TYPE
            and guard.type_pattern.elements == ("index",)
            for guard in rule.guards
        )
    ]
    assert [(rule.priority, _emitted_keys(rule)) for rule in index_rules] == [
        (3, ["metal.add"]),
        (2, ["metal.add", "metal.trunc"]),
        (1, ["metal.add", "metal.sext"]),
        (0, ["metal.add"]),
    ]
    for rule in index_rules:
        wide = rule.priority >= 2
        materializer = "metal.wide_index" if wide else "metal.native_index"
        operands = rule.emit[0].operands
        assert {value.materializer for value in operands.values()} == {materializer}


def test_index_bit_counts_compute_on_the_native_carrier():
    for source_op in (index.index_ctpopi, index.index_ctlzi, index.index_cttzi):
        for rule in _rules(source_op):
            for emit in rule.emit:
                for value in emit.operands.values():
                    assert value.materializer in (None, "metal.native_index")


def test_index_scale_sign_extends_before_the_offset_multiply():
    (rule,) = _rules(index.index_scale)
    assert _emitted_keys(rule) == ["metal.sext", "metal.mul"]


def test_device_threadgroup_and_thread_accesses_address_from_their_roots():
    seen = set()
    for source_op in (view.view_load, view.view_store):
        for rule in _rules(source_op):
            (emit,) = rule.emit
            memory = emit.source_memory
            materializer = emit.source_memory_address_materializer
            space = emit.descriptor.key.rsplit(".", 1)[1]
            # Byte coordinates are root-relative in every space, so a view at
            # a nonzero offset into an allocation is not offset twice.
            assert materializer.base is SourceMemoryAddressBase.ROOT
            # Every root of a space is a pointer of that space, including a
            # selected or loop-carried allocation.
            assert memory.root_kind is SourceMemoryRootKind.ANY
            if space == "device":
                assert "global" in memory.memory_spaces
            elif space == "threadgroup":
                assert memory.memory_spaces == ("workgroup",)
            else:
                assert space == "thread"
                assert memory.memory_spaces == ("private",)
            assert materializer.address.key == f"metal.ptr.offset.{space}"
            # An access states the alignment its rule requires: a power of two
            # up to the access width (at most one 16-byte packet). Tiers below
            # the element width serve reduced view alignments.
            alignment = emit.immediates["alignment"]
            access_bytes = memory.element_byte_count * memory.vector_lane_count
            assert (
                alignment <= 16
                and alignment & (alignment - 1) == 0
                and access_bytes % alignment == 0
            )
            assert memory.minimum_alignment == alignment
            seen.add((source_op.name, space, memory.operation))
    assert seen == {
        (source_op, space, operation)
        for source_op, operation in (
            ("view.load", SourceMemoryOperation.LOAD),
            ("view.store", SourceMemoryOperation.STORE),
        )
        for space in ("device", "threadgroup", "thread")
    }


def test_unaligned_accesses_follow_their_element_aligned_rule():
    for source_op in (view.view_load, view.view_store):
        rules = _rules(source_op)
        aligned = [
            index
            for index, rule in enumerate(rules)
            if rule.emit[0].immediates["alignment"] > 1
        ]
        for index in aligned:
            memory = rules[index].emit[0].source_memory
            # The byte-aligned fallback for the same access comes later, so an
            # element-aligned access never selects it.
            assert any(
                later.emit[0].source_memory.minimum_alignment == 1
                and later.emit[0].source_memory.element_byte_count
                == memory.element_byte_count
                and later.emit[0].source_memory.vector_lane_count
                == memory.vector_lane_count
                and later.emit[0].descriptor.key == rules[index].emit[0].descriptor.key
                for later in rules[index + 1 :]
            )


def test_vector_accesses_select_their_strongest_proven_alignment():
    def alignments(source_op, space, element, lanes):
        return [
            rule.emit[0].immediates["alignment"]
            for rule in _rules(source_op)
            if rule.emit[0].descriptor.key.endswith(f".{space}")
            and rule.emit[0].source_memory.element_byte_count == _BYTE_WIDTH[element]
            and rule.emit[0].source_memory.vector_lane_count == lanes
        ]

    # Rules are tried in order, so the strongest alignment comes first and an
    # access takes the widest packet its address facts prove.
    for source_op in (vector.vector_load, vector.vector_store):
        for space in ("device", "threadgroup"):
            assert alignments(source_op, space, "i8", 16)[:5] == [16, 8, 4, 2, 1]
            assert alignments(source_op, space, "f32", 4)[:5] == [16, 8, 4, 2, 1]
            assert alignments(source_op, space, "bf16", 4)[:4] == [8, 4, 2, 1]
            assert alignments(source_op, space, "f32", 3)[:3] == [4, 2, 1]
            assert alignments(source_op, space, "f32", 16)[:3] == [16, 8, 4]
            # view<4xi32, align(2)> states two bytes instead of collapsing to
            # one, and view<4xi64, align(4)> states four.
            assert 2 in alignments(source_op, space, "i32", 4)
            assert alignments(source_op, space, "i64", 2)[:4] == [16, 8, 4, 2]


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
        emitted = [emit.descriptor.key for emit in rule.emit]
        if emitted[-1] in ("metal.sext", "metal.trunc"):
            # An index result whose carrier differs from the exchanged one.
            emitted.pop()
        if GuardKind.VALUE_I64_EQUALS_TARGET_SUBGROUP_SIZE not in kinds:
            # A narrower width needs a constant XOR that stays in its cluster.
            assert emitted == ["metal.simd.shuffle_xor"]
            assert GuardKind.VALUE_NO_USES in kinds
            assert GuardKind.VALUE_EXACT_I64 in kinds
            ranges = {
                guard.field: (guard.minimum, guard.maximum)
                for guard in rule.guards
                if guard.kind is GuardKind.VALUE_I64_RANGE
            }
            width, _ = ranges["width"]
            assert width & (width - 1) == 0
            assert ranges == {"width": (width, width), "offset": (0, width - 1)}
            continue
        if GuardKind.VALUE_NO_USES in kinds:
            assert len(emitted) == 1
        else:
            # A used validity result is computed by the companion descriptor.
            assert emitted == [emitted[0], f"{emitted[0]}_valid"]


def test_subgroup_sums_reject_preserved_subnormals():
    for source_op in (kernel.kernel_subgroup_reduce, kernel.kernel_subgroup_scan):
        for rule in _rules(source_op):
            rejects_preserve = (
                Guard.instance_flags_has_none("math", "preserve") in rule.guards
            )
            assert rejects_preserve == (_enum_guard(rule, "kind") in ("addf", "mulf"))


def test_atomics_forward_every_ordering_to_the_emitter():
    for source_op, ordering, immediates in (
        (view.view_atomic_rmw, "ordering", {"ordering", "scope"}),
        (view.view_atomic_reduce, "ordering", {"ordering", "scope"}),
        (view.view_atomic_load, "ordering", {"ordering", "scope"}),
        (view.view_atomic_store, "ordering", {"ordering", "scope"}),
        (
            view.view_atomic_cmpxchg,
            "success_ordering",
            {"ordering", "scope", "failure_ordering"},
        ),
    ):
        rules = _rules(source_op)
        assert rules
        for rule in rules:
            assert _enum_guard(rule, ordering) is None
            assert _enum_guard(rule, "failure_ordering") is None
            (emit,) = rule.emit
            assert set(emit.immediates) == immediates
            assert emit.source_memory.cache_policy_build_flags is None


def test_atomic_loads_stores_and_compare_exchanges_have_no_64_bit_rows():
    for source_op in (
        view.view_atomic_load,
        view.view_atomic_store,
        view.view_atomic_cmpxchg,
    ):
        rules = _rules(source_op)
        assert rules
        for rule in rules:
            for guard in rule.guards:
                if guard.kind is GuardKind.VALUE_TYPE and guard.field == "view":
                    assert "i64" not in repr(guard.type_pattern)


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


def test_wide_lane_rows_gate_on_the_tensor_operation_feature_first():
    # Rows for 17-32 lane values exist only for targets with the
    # tensor-operation descriptor. The feature guard comes first so that on
    # other targets these rows fail before their type guards and diagnostics
    # still report the ordinary lane rows.
    wide_rules = [
        rule
        for source_op in (
            vector.vector_extract,
            vector.vector_insert,
            vector.vector_splat,
            vector.vector_splati,
            vector.vector_splatf,
        )
        for rule in _rules(source_op)
        if any(guard.kind is GuardKind.DESCRIPTOR_AVAILABLE for guard in rule.guards)
    ]
    assert {rule.source_op for rule in wide_rules} == {
        vector.vector_extract,
        vector.vector_insert,
        vector.vector_splat,
        vector.vector_splati,
        vector.vector_splatf,
    }
    for rule in wide_rules:
        assert rule.guards[0].kind is GuardKind.DESCRIPTOR_AVAILABLE
        assert rule.guards[0].field == "metal.tensor_ops_matmul2d"
