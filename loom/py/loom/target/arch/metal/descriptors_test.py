# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor invariants consumed by the Metal AIR emitter."""

from loom.target.arch.metal.descriptors import (
    ATOMIC_OPERATIONS,
    BUILTIN_DIMENSIONS,
    CONVERSION_OPERATIONS,
    FLOAT_UNARY_OPERATIONS,
    INTEGER_PREDICATES,
    METAL_AIR_CORE_DESCRIPTOR_SET,
    REG_DEVICE_POINTER,
    REG_THREAD_POINTER,
    REG_THREADGROUP_POINTER,
    REG_VALUE,
)
from loom.target.low_descriptors import ImmediateFlag, ImmediateKind

_DESCRIPTORS = {
    descriptor.key: descriptor for descriptor in METAL_AIR_CORE_DESCRIPTOR_SET.descriptors
}
_POINTER_CLASSES = {
    "device": REG_DEVICE_POINTER,
    "threadgroup": REG_THREADGROUP_POINTER,
}
# Function-private storage addresses through thread pointers and has no
# atomic or matrix forms.
_SPACE_POINTER_CLASSES = {**_POINTER_CLASSES, "thread": REG_THREAD_POINTER}


def _operand(key: str, field: str):
    return next(
        operand for operand in _DESCRIPTORS[key].operands if operand.field_name == field
    )


def _classes(key: str, field: str) -> set[str | None]:
    return {alt.reg_class for alt in _operand(key, field).reg_alts}


def test_keys_are_unique_and_namespaced():
    keys = [descriptor.key for descriptor in METAL_AIR_CORE_DESCRIPTOR_SET.descriptors]
    assert len(keys) == len(set(keys))
    assert all(key.startswith("metal.") for key in keys)


def test_every_operand_uses_a_metal_register_class():
    allowed = {
        REG_VALUE,
        REG_DEVICE_POINTER,
        REG_THREADGROUP_POINTER,
        REG_THREAD_POINTER,
    }
    for descriptor in METAL_AIR_CORE_DESCRIPTOR_SET.descriptors:
        for operand in descriptor.operands:
            for alt in operand.reg_alts:
                assert alt.reg_class in allowed, (descriptor.key, operand.field_name)


def test_constant_bits_accept_sign_extended_integers_and_float_encodings():
    (bits,) = _DESCRIPTORS["metal.const"].immediates
    assert bits.field_name == "bits"
    assert bits.kind is ImmediateKind.SIGNED
    assert bits.bit_width == 64
    assert bits.signed_min == -(1 << 63)


def test_float_truncation_is_distinct_from_integer_truncation():
    assert "ftrunc" in FLOAT_UNARY_OPERATIONS
    assert "trunc" not in FLOAT_UNARY_OPERATIONS
    assert "trunc" in CONVERSION_OPERATIONS
    assert "metal.ftrunc" in _DESCRIPTORS
    assert "metal.trunc" in _DESCRIPTORS


def test_memory_descriptors_address_through_their_space_pointer_class():
    for space, pointer_class in _SPACE_POINTER_CLASSES.items():
        assert _classes(f"metal.ptr.offset.{space}", "dst") == {pointer_class}
        assert _classes(f"metal.ptr.offset.{space}", "base") == {pointer_class}
        assert _classes(f"metal.ptr.offset.{space}", "byte_offset") == {REG_VALUE}
        assert _classes(f"metal.load.{space}", "address") == {pointer_class}
        assert _classes(f"metal.store.{space}", "address") == {pointer_class}
        assert _classes(f"metal.null.{space}", "dst") == {pointer_class}
        for predicate in ("eq", "ne"):
            for field in ("lhs", "rhs"):
                assert _classes(f"metal.icmp.{predicate}.{space}", field) == {
                    pointer_class
                }
            assert _classes(f"metal.icmp.{predicate}.{space}", "dst") == {REG_VALUE}
        for field in ("dst", "true_value", "false_value"):
            assert _classes(f"metal.select.{space}", field) == {pointer_class}


def test_space_atomics_address_through_their_space_pointer_class():
    for space, pointer_class in _POINTER_CLASSES.items():
        for operation in (*ATOMIC_OPERATIONS, "cmpxchg"):
            assert _classes(f"metal.atomic.{operation}.{space}", "address") == {
                pointer_class
            }


def test_compare_and_builtin_families_are_complete():
    for predicate in INTEGER_PREDICATES:
        assert f"metal.icmp.{predicate}" in _DESCRIPTORS
    for name in (
        "thread_position_in_grid",
        "thread_position_in_threadgroup",
        "threadgroup_position_in_grid",
        "threadgroups_per_grid",
        "threads_per_threadgroup",
    ):
        for dimension in BUILTIN_DIMENSIONS:
            descriptor = _DESCRIPTORS[f"metal.{name}.{dimension}"]
            assert [operand.field_name for operand in descriptor.operands] == ["dst"]


def test_simdgroup_collectives_cover_source_reduction_and_broadcast_forms():
    for operation in ("sum", "product", "min", "max", "umin", "umax", "and", "or", "xor"):
        assert f"metal.simd.{operation}" in _DESCRIPTORS
    assert [
        operand.field_name for operand in _DESCRIPTORS["metal.simd.broadcast_first"].operands
    ] == ["dst", "value"]


def test_simdgroup_matrix_descriptors_take_space_pointers_and_lane_values():
    for space, pointer_class in _POINTER_CLASSES.items():
        load = f"metal.simdgroup_matrix_load.{space}"
        store = f"metal.simdgroup_matrix_store.{space}"
        assert _classes(load, "address") == {pointer_class}
        assert _classes(load, "stride") == {REG_VALUE}
        assert _classes(load, "dst") == {REG_VALUE}
        assert _classes(store, "address") == {pointer_class}
        assert _classes(store, "value") == {REG_VALUE}
        for key in (load, store):
            (transpose,) = _DESCRIPTORS[key].immediates
            assert transpose.field_name == "transpose"
            assert transpose.unsigned_max == 1
    mma = _DESCRIPTORS["metal.simdgroup_matrix_mma"]
    assert [operand.field_name for operand in mma.operands] == [
        "dst",
        "lhs",
        "rhs",
        "acc",
    ]


def test_global_address_names_a_read_only_data_symbol():
    descriptor = _DESCRIPTORS["metal.global_address"]
    assert _classes("metal.global_address", "dst") == {REG_DEVICE_POINTER}
    (symbol,) = descriptor.immediates
    assert symbol.field_name == "symbol"
    assert ImmediateFlag.DATA_SYMBOL in symbol.flags


def test_device_select_chooses_between_device_pointers():
    for field in ("dst", "true_value", "false_value"):
        assert _classes("metal.select.device", field) == {REG_DEVICE_POINTER}
    assert _classes("metal.select.device", "condition") == {REG_VALUE}
