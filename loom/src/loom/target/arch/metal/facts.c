// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/metal/facts.h"

#include "loom/target/arch/metal/records/matrix.h"
#include "loom/target/arch/metal/records/target_records.h"

static bool loom_metal_target_facts_satisfy_identity_requirement(
    const loom_target_facts_t* effective,
    const loom_target_facts_t* requirement) {
  return effective->fact_type == requirement->fact_type &&
         loom_metal_target_kind_satisfies(effective->selector,
                                          requirement->selector);
}

// The structural relation of generated fact types, with the Apple GPU family
// relation in place of selector equality.
static bool loom_metal_target_facts_satisfy_specialization_requirement(
    const loom_target_facts_t* effective,
    const loom_target_facts_t* requirement) {
  return loom_metal_target_facts_satisfy_identity_requirement(effective,
                                                              requirement) &&
         loom_target_snapshot_satisfies_specialization_requirement(
             &effective->storage.snapshot, &requirement->storage.snapshot) &&
         effective->storage.config.contract_set.stable_id ==
             requirement->storage.config.contract_set.stable_id &&
         iree_all_bits_set(effective->storage.config.contract_feature_bits,
                           requirement->storage.config.contract_feature_bits);
}

const loom_target_fact_type_t loom_metal_target_fact_type = {
    .name = IREE_SVL("metal"),
    .storage_size = sizeof(loom_target_facts_t),
    .satisfies_identity_requirement =
        loom_metal_target_facts_satisfy_identity_requirement,
    .satisfies_specialization_requirement =
        loom_metal_target_facts_satisfy_specialization_requirement,
    .evaluate_matrix_mma = loom_metal_target_facts_evaluate_matrix_mma,
};
