# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Metal (Apple GPU) target-family record dialect."""

from loom.assembly import AttrDict, SymbolRef, TemplateParam
from loom.dialect.target import target_record_attrs
from loom.dsl import (
    SYMBOL_DEFINE,
    Dialect,
    EnumCase,
    EnumDef,
    Op,
    OpPhase,
    SymbolDefinition,
    TargetFactSpecialization,
    TargetLikeInterface,
)

metal_ops = Dialect(
    "metal",
    dialect_id=0x27,
    doc="Metal target-family records.",
    default_phase=OpPhase.MODULE_METADATA,
    c_path="target/arch/metal/ops",
    register_by_default=False,
)

MetalTargetKind = EnumDef(
    "MetalTargetKind",
    [
        EnumCase(
            "apple9",
            1,
            doc=(
                "Apple GPU family 9 and later (M3, M4 and M5 class) loading AIR "
                "v2.8 libraries."
            ),
        ),
        EnumCase(
            "apple10",
            2,
            doc=(
                "Apple GPU family 10 (M5 class) loading AIR v2.8 libraries, with "
                "GPU neural accelerators reached through Metal 4 tensor "
                "operations on macOS 26.2 and later."
            ),
        ),
    ],
    doc="Metal target row selected by metal.target.",
)

metal_target = Op(
    "metal.target",
    group=metal_ops,
    doc=(
        "Metal target-family record. The selector chooses an authored Apple GPU "
        "row; optional attrs structurally override common target fields."
    ),
    traits=[SYMBOL_DEFINE],
    interfaces=[
        TargetLikeInterface(
            symbol="symbol",
            selector="kind",
            bundle_table="loom_metal_target_bundles",
            fact_specialization=TargetFactSpecialization.STRUCTURAL,
            matrix_mma_evaluator="loom_metal_target_facts_evaluate_matrix_mma",
        )
    ],
    symbol_def=SymbolDefinition(
        field="symbol",
        name="target",
        interfaces=["target", "record"],
        bytecode_kind="LOOM_SYMBOL_RECORD",
        fact_domain="loom_target_symbol_fact_domain",
    ),
    attrs=target_record_attrs(MetalTargetKind),
    verify="loom_target_record_verify",
    format=[
        TemplateParam("kind"),
        SymbolRef("symbol"),
        AttrDict(),
    ],
    examples=[
        "metal.target<apple9> @metal",
    ],
)

ALL_METAL_OPS: tuple[Op, ...] = (metal_target,)
