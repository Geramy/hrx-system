#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Lists the AIR instructions Apple ships and the ones Loom emits.

Apple side, always read from the installed toolchain and operating system:
  frontend   air.* names in the Metal frontend binary
  headers    air.* calls that the Metal standard library headers compile to
  rtlib      air.* symbols that the tensor operation library calls
  backend    air.* names in the GPU backend for the deployed OS
  matmul2d   operand types listed in MPPTensorOpsMatMul2d.h

Loom side, read from the source tree:
  emitter    air.* names that the Metal emitter can produce
  matrix     the matrix type table of the Metal target

The script fails if any source is missing or looks truncated, and if an Apple
name belongs to no known group, so nothing can drop out silently.

  inventory.py                 print the comparison
  inventory.py --oracle        also ask Apple's offline GPU compiler which
                               16x16x16 type combinations it accepts (CPU only)
  inventory.py --json=FILE     write everything as JSON
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
EMITTER = ROOT / "loom/src/loom/target/emit/metal/air_kernel.c"
MATRIX_RECORDS = ROOT / "loom/src/loom/target/arch/metal/records/matrix.c"
RTLIB = pathlib.Path(
    "/System/Library/Frameworks/MetalPerformancePrimitives.framework"
    "/Versions/A/Resources/libTensorOps.rtlib"
)
MATMUL_HEADER = (
    "System/Library/Frameworks/MetalPerformancePrimitives.framework"
    "/Versions/A/Headers/MPPTensorOpsMatMul2d.h"
)

# A source with fewer names than this was not read completely.
MINIMUM_NAMES = {
    "frontend": 15000,
    "headers": 1000,
    "rtlib": 60,
    "backend": 200,
    "matmul2d": 50,
    "emitter": 60,
}

TYPE_TOKEN = re.compile(
    r"^(v\d+)?(i\d+|f\d+\w*|bf\d+|pn\d+\w+|p\d*(v?\d*[if]\d+)?)$|^[usf]$"
)
SPACE_TOKENS = {"global", "local", "private", "constant", "generic"}
VARIANT_TOKENS = {
    "volatile",
    "device_coherent",
    "system_coherent",
    "threadgroup_coherent",
    "rte",
    "rtn",
    "rtp",
    "rtz",
    "sat",
}

# Names that are not compute instructions, in match order.
OUT_OF_SCOPE = [
    ("command encoding", r"air\.\w*(compute_command|command_buffer)\b.*"),
    (
        "ray tracing",
        r"air\..*(intersect|acceleration|raytrac|curve|triangle|bounding|"
        r"primitive|opacity|motion|instanc|key_frame|geometry_id|"
        r"world_space|payload|ray_|min_distance|max_distance).*",
    ),
    (
        "textures and samplers",
        r"air\..*(texture|sampler|depth_|gather|calculate_\w*clamped_lod).*",
    ),
    (
        "render pipeline",
        r"air\..*(render|fragment|vertex|mesh|patch|tess|imageblock|pixel|"
        r"interpolat|discard|dfd[xy]|fwidth|barycentric|viewport|stencil|"
        r"amplification|raster|clip_|point_|helper_thread|front_facing|"
        r"centroid|center|perspective|flat|stage_in|invariant|base_instance|"
        r"sample|position|color|depth|object|tile_|screen_coord|shared|"
        r"render_target|physical_coord|image|user_).*",
    ),
    (
        "metadata",
        r"air\.(address_spacinfo|\w+_type|\w*arg_\w+|compile\..*|compile_options|buffer|"
        r"buffer_size|buffer_stride|kernel|version|language_version|"
        r"source_file_name|location\w*|address_space|read|write|binding|"
        r"global_binding\w*|bitcode.*|byval|ci|ci_\w+|center|constant|"
        r"direction|origin|disabled|dyld_\w+|dylib|emulat\w+|extended_limits|"
        r"external\w*|fc_initializer|forward_progress_usage|function_\w+|"
        r"get_private_data|greater|less|line|point|time|indirect_\w+|"
        r"inline_type\w*|max_\w+|min_\w+|normalize_function\w*|persistent|"
        r"projective_coordinates|record_\w+|rename\w+|request|rounding_mode|"
        r"shader|signature|static_init|tls_static_init|stitching_\w+|"
        r"struct_\w+|tensor\.element_type|tensor|tensor_\w+|"
        r"uniform_atomics_mode|array_\w+|vec_type_hint|visible\w*|work_group\w+|"
        r"lvalue\w+|rvalue\w+|no_perspective|multi_level\w+|atomic|"
        r"continue_search|gpe\..*|get_work_dim|get_unique_identifier\w*|"
        r"get_null_\w*|is_null_\w*|is_equal_\w+|get_size_\w+|get_data_pointer_|"
        r"load_aligned_|store_aligned_|load_|store_|atomic_\w*|load|store|"
        r"compute_pipeline\w*|write_\w+|read_\w+|"
        r"is_uniform|vprintf|get_quad_element|get_quad_group|shuffle2?|"
        r"get_global_\w+|get_group_id|get_local_\w+|get_num_groups|"
        r"get_device_pointer|get_threadgroup_pointer|"
        r"get_buffer_visible_function_table|set_buffer_visible_function_table|"
        r"get_unique_identifier|extents_type)",
    ),
    (
        "OpenCL library names",
        r"air\.(vload\w*|vstore\w*|half_\w+|native_\w+|erf|erfc|expm1|log1p|"
        r"cbrt|hypot|tgamma|lgamma\w*|logb|remainder|remquo|rootn|pown|"
        r"\w+pi|mad|distance|async_wg_\w+|wait_wg_events)",
    ),
]
# sinpi, cospi and tanpi are Metal functions as well.
IN_SCOPE = re.compile(
    r"air\.(fast_)?(sinpi|cospi|tanpi)|air\.get_extent_.*|air\.get_stride.*|"
    r"air\.get_data_pointer_(typed_)?(global|private)_tensor.*|"
    r"air\.(load|store)(_aligned)?_(global|private)_tensor.*|"
    r"air\.(load|store|memcpy)\.\w+_coherent.*|"
    r"air\.(thread_|threads_|threadgroup|simdgroup|quadgroup|dispatch_\w+_per).*|"
    r"air\.is_(device|threadgroup)_pointer|air\.is_function_constant_defined|"
    r"air\.get_function_pointer_visible_function_table|air\.function_constant|"
    r"air\..*compute_command|air\.os_log|air\.atomic\..*|air\.simd.*|air\.quad_.*|"
    r"air\.get_dispatch_.*|air\.get_descriptor_size_tensor|air\.max3|air\.min3"
)


class InventoryError(RuntimeError):
    pass


def run(*command: str, **kwargs) -> str:
    result = subprocess.run(
        [str(c) for c in command], capture_output=True, text=True, **kwargs
    )
    if result.returncode:
        raise InventoryError(
            f"{' '.join(str(c) for c in command)} failed:\n{result.stderr}"
        )
    return result.stdout


def air_strings(path: pathlib.Path) -> set[str]:
    """NUL-terminated air.* strings; partial strings inside code do not count."""
    if not path.exists():
        raise InventoryError(f"missing source: {path}")
    pattern = rb"(?<=\x00)air\.[a-z0-9_]+(?:\.[a-z0-9_]+)*\.?(?=\x00)"
    names = {
        match.decode("ascii").rstrip(".")
        for match in re.findall(pattern, path.read_bytes())
    }
    # Two constants that the compiler merged into one are not a name.
    return {name for name in names if "air." not in name[4:]}


def toolchain_bin() -> pathlib.Path:
    return pathlib.Path(run("xcrun", "-f", "metal").strip()).parent


def toolchain_root() -> pathlib.Path:
    """Directory that holds the frontend binary, headers and GPU backends."""
    start = toolchain_bin().parent / "metal" / "current"
    if not start.exists():
        raise InventoryError(f"missing Metal toolchain directory: {start}")
    return start


def frontend_names() -> set[str]:
    return air_strings(toolchain_root() / "bin" / "metal")


def header_names() -> set[str]:
    source = "#include <metal_stdlib>\n#include <metal_tensor>\n"
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory)
        (path / "all.metal").write_text(source)
        run(
            "xcrun",
            "metal",
            "-std=metal4.1",
            "-fno-modules",
            "-Xclang",
            "-femit-all-decls",
            "-O0",
            "-S",
            "-emit-llvm",
            path / "all.metal",
            "-o",
            path / "all.ll",
        )
        text = (path / "all.ll").read_text()
    return set(re.findall(r"^declare [^@]*@(air\.[\w.]+)", text, re.M))


def rtlib_names() -> set[str]:
    if not RTLIB.exists():
        raise InventoryError(f"missing source: {RTLIB}")
    text = subprocess.run(
        ["xcrun", "metal-nm", "-u", RTLIB], capture_output=True, text=True
    ).stdout
    return set(re.findall(r"\b(air\.[\w.]+)", text))


def backend_names() -> set[str]:
    libraries = sorted((toolchain_root() / "lib").glob("libapplegpu*-nt.dylib"))
    if not libraries:
        raise InventoryError("missing source: GPU backend (libapplegpu*-nt.dylib)")
    numbered = [p for p in libraries if re.search(r"applegpu\d+-nt", p.name)]
    return air_strings((numbered or libraries)[-1])


def matmul_types() -> list[tuple[str, str, str]]:
    sdk = pathlib.Path(run("xcrun", "--sdk", "macosx", "--show-sdk-path").strip())
    path = sdk / MATMUL_HEADER
    if not path.exists():
        raise InventoryError(f"missing source: {path}")
    text = path.read_text()
    rows = []
    table = text[text.index("Data type combinations") :]
    lines = table.split("\n")
    start = next(i for i, line in enumerate(lines) if "-----" in line)
    for line in lines[start + 1 :]:
        match = re.match(r"//\s+(\w+)\s+(\w+)\s+(\w+)\s*$", line)
        if not match:
            break
        rows.append(match.groups())
    return rows


def stem(name: str) -> str:
    """The name without operand types and, where they vary, address spaces."""
    parts = name.split(".")
    if parts[1] == "memcpy":
        return "air.memcpy.coherent"
    if len(parts) > 2 and parts[1] in ("load", "store") and "_coherent" in parts[2]:
        return ".".join(parts[:3])
    spaced = parts[1] == "atomic" or re.search(
        r"tensor|vload|vstore|convert|critical", name
    )
    kept = []
    for index, part in enumerate(parts):
        if index and TYPE_TOKEN.match(part):
            continue
        if index and spaced and (part in SPACE_TOKENS or part in VARIANT_TOKENS):
            continue
        kept.append(part)
    return ".".join(kept)


def scope(name: str) -> str:
    """'compute', or the name of the out-of-scope group."""
    if IN_SCOPE.fullmatch(name):
        if not re.search(r"texture|intersection|helper_thread|render", name):
            return "compute"
    for group, pattern in OUT_OF_SCOPE:
        if re.fullmatch(pattern, name):
            return group
    return "compute"


def loom_names() -> dict[str, list[int]]:
    """AIR stems the emitter can produce, with the source lines they come from."""
    if not EMITTER.exists():
        raise InventoryError(f"missing source: {EMITTER}")
    found: dict[str, list[int]] = collections.defaultdict(list)
    patterns = [
        (r'"(air\.[a-z0-9_.]+[a-z0-9_])\.?"', ("{}",)),
        (r'emit_math\(\s*state, packet, "(\w+)"', ("air.{}", "air.fast_{}")),
        (r'emit_atomic\w*\(\s*state, packet, "(\w+)"', ("air.atomic.{}",)),
        (r'emit_simd\w*\(\s*state, packet,\s*"([a-z_]+)"', ("air.simd_{}",)),
        (r'is_maximum \? "(air\.\w+)"', ("{}",)),
        (r'\? "([a-z]+)" : "[a-z]+",\s*true\)', ()),
    ]
    text = EMITTER.read_text()
    for pattern, forms in patterns:
        for match in re.finditer(pattern, text):
            line = text.count("\n", 0, match.start()) + 1
            for form in forms:
                found[stem(form.format(match[1]))].append(line)
    for match in re.finditer(r'"(air\.simdgroup_matrix_16x16x16_)%s\."', text):
        line = text.count("\n", 0, match.start()) + 1
        for suffix in ("multiply_accumulate", "widening_multiply_accumulate"):
            if f'"{suffix}.' in text:
                found[match[1] + suffix].append(line)
    for word in ("atomic.load", "atomic.store", "atomic.xchg"):
        match = re.search(rf'"{word.split(".")[1]}"', text)
        if match:
            found[f"air.{word}"].append(text.count("\n", 0, match.start()) + 1)
    if '"air.convert.%s."' in text:
        match = re.search(r'"air\.convert\.%s\."', text)
        found["air.convert"].append(text.count("\n", 0, match.start()) + 1)
    return dict(found)


NUMERIC = {
    "F16": "f16",
    "BF16": "bf16",
    "F32": "f32",
    "TF32": "f32",
    "I8": "i8",
    "I32": "i32",
}


def loom_matrix_types() -> list[tuple[str, str, str, str]]:
    """(operation, lhs, rhs, accumulator) of every native 16x16x16 form."""
    if not MATRIX_RECORDS.exists():
        raise InventoryError(f"missing source: {MATRIX_RECORDS}")
    text = MATRIX_RECORDS.read_text()
    table = re.search(
        r"kLoomMetalTensorOpsTypes\[\] = \{(.*?)\n\};", text, re.S
    )
    if not table:
        raise InventoryError("the tensor operation type table moved in matrix.c")
    rows = []
    for entry in re.findall(r"\{([^{}]*)\}", table[1]):
        types = [
            NUMERIC.get(t, t.lower())
            for t in re.findall(r"LOOM_CONTRACT_NUMERIC_(\w+)", entry)
        ]
        if len(types) == 2:
            types = [types[0], types[0], types[1]]
        if types[2] != "i32":
            # 16-bit accumulators are widened to f32 around the native call.
            rows.append(("multiply_accumulate", types[0], types[1], "f32"))
        else:
            rows.append(("widening_multiply_accumulate", *types))
    return sorted(set(rows))


def rtlib_matrix_types(names: set[str]) -> list[tuple[str, str, str, str]]:
    rows = set()
    for name in names:
        match = re.fullmatch(
            r"air\.simdgroup_matrix_16x16x16_(\w+)\.([fsu])\.([fsu])"
            r"\.v8(\w+)\.v8(\w+)\.v8(\w+)\.v8\4",
            name,
        )
        if match:
            operation, left, right, acc, lhs, rhs = match.groups()
            fix = lambda sign, t: "u8" if sign == "u" and t == "i8" else t
            rows.add((operation, fix(left, lhs), fix(right, rhs), acc))
    return sorted(rows)


# ---------------------------------------------------------------------------
# Offline acceptance check

IR_TEMPLATE = """target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @probe(i8 addrspace(1)* %in, i8 addrspace(1)* %out) {{
{body}
  ret void
}}
{declaration}
!air.kernel = !{{!0}}
!air.version = !{{!5}}
!air.language_version = !{{!6}}
!0 = !{{void (i8 addrspace(1)*, i8 addrspace(1)*)* @probe, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"a"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"b"}}
!5 = !{{i32 2, i32 8, i32 0}}
!6 = !{{!"Metal", i32 4, i32 0, i32 0}}
"""
PIPELINE_SCRIPT = (
    '{ "pipelines": { "compute_pipelines": [ { "compute_function":'
    ' "alias:lib#probe" } ] }, "libraries": { "paths": [ { "label": "lib",'
    ' "path": "k.metallib" } ] } }'
)
LLVM_TYPE = {
    "f16": "half",
    "bf16": "bfloat",
    "f32": "float",
    "i8": "i8",
    "u8": "i8",
    "i16": "i16",
    "i32": "i32",
}


def accepts(name: str, result: str, args: list[str], os_version: str) -> bool:
    """True if Apple's GPU compiler translates a kernel that calls |name|."""
    lines, operands = [], []
    for index, arg in enumerate(args):
        if "=" in arg:
            operands.append(arg.replace("=", " "))
            continue
        lines += [
            f"  %g{index} = getelementptr i8, i8 addrspace(1)* %in, i32 {index * 4096}",
            f"  %p{index} = bitcast i8 addrspace(1)* %g{index} to {arg} addrspace(1)*",
            f"  %v{index} = load {arg}, {arg} addrspace(1)* %p{index}, align 1",
        ]
        operands.append(f"{arg} %v{index}")
    lines += [
        f"  %r = call {result} @{name}({', '.join(operands)})",
        f"  %po = bitcast i8 addrspace(1)* %out to {result} addrspace(1)*",
        f"  store {result} %r, {result} addrspace(1)* %po, align 1",
    ]
    types = ", ".join(a.split("=")[0].strip() for a in args)
    text = IR_TEMPLATE.format(
        body="\n".join(lines), declaration=f"declare {result} @{name}({types})"
    )
    tools = toolchain_bin()
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory)
        (path / "k.ll").write_text(text)
        (path / "p.mtlp-json").write_text(PIPELINE_SCRIPT)
        for command in (
            [tools / "metal", "-x", "ir", "-c", "k.ll", "-o", "k.air"],
            [tools / "metallib", "k.air", "-o", "k.metallib"],
            [tools / "metal-tt", "-arch", "applegpu_g17s", "-platform_version"]
            + ["macos", os_version, os_version, "k.metallib", "p.mtlp-json"]
            + ["-o", "o"],
        ):
            result_code = subprocess.run(
                [str(c) for c in command], cwd=path, capture_output=True, timeout=300
            ).returncode
            if result_code:
                return False
    return True


def oracle_matrix(os_version: str) -> list[tuple[str, str, str, str]]:
    """16x16x16 forms the offline GPU compiler accepts for |os_version|."""
    floats = ("f16", "bf16", "f32")
    specs = []
    for lhs in floats:
        for rhs in floats:
            for acc in floats:
                specs.append(("multiply_accumulate", "f", "f", lhs, rhs, acc))
    for operation in (
        "multiply_accumulate",
        "widening_multiply_accumulate",
        "fast_multiply_accumulate",
        "multiply_accumulate_saturate",
        "widening_multiply_accumulate_saturate",
        "fast_multiply_accumulate_saturate",
    ):
        for lhs in ("i8", "u8"):
            for rhs in ("i8", "u8"):
                specs.append((operation, lhs, rhs, lhs, rhs, "i32"))
    specs.append(("multiply_accumulate", "s", "s", "i16", "i16", "i32"))

    def check(spec) -> bool:
        operation, _, _, lhs, rhs, acc = spec
        sign = lambda t: "f" if "f" in t else t[0].replace("i", "s")
        bits = lambda t: t.replace("u", "i")
        name = (
            f"air.simdgroup_matrix_16x16x16_{operation}.{sign(lhs)}.{sign(rhs)}"
            f".v8{acc}.v8{bits(lhs)}.v8{bits(rhs)}.v8{acc}"
        )
        vector = lambda t: f"<8 x {LLVM_TYPE[t]}>"
        args = [vector(lhs), "i1=false", vector(rhs), "i1=false", vector(acc)]
        return accepts(name, vector(acc), args, os_version)

    if not accepts("air.simd_sum.f32", "float", ["float"], os_version):
        raise InventoryError("the offline GPU compiler rejects a known instruction")
    if accepts("air.no_such_instruction.f32", "float", ["float"], os_version):
        raise InventoryError("the offline GPU compiler accepts an unknown instruction")
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, specs))
    return [(s[0], s[3], s[4], s[5]) for s, ok in zip(specs, results) if ok]


# ---------------------------------------------------------------------------


def collect(oracle: bool, os_version: str) -> dict:
    sources = {
        "frontend": frontend_names(),
        "headers": header_names(),
        "rtlib": rtlib_names(),
        "backend": backend_names(),
    }
    combos = matmul_types()
    emitted = loom_names()
    counts = {k: len(v) for k, v in sources.items()}
    counts["matmul2d"] = len(combos)
    counts["emitter"] = len(emitted)
    for key, count in counts.items():
        if count < MINIMUM_NAMES[key]:
            raise InventoryError(
                f"source '{key}' gave {count} names, expected at least "
                f"{MINIMUM_NAMES[key]}: it was not read completely"
            )
    families: dict[str, dict] = {}
    groups = collections.Counter()
    for source, names in sources.items():
        for name in names:
            base = stem(name)
            group = scope(base)
            entry = families.setdefault(
                base, {"group": group, "names": set(), "sources": set()}
            )
            entry["names"].add(name)
            entry["sources"].add(source)
    for entry in families.values():
        groups[entry["group"]] += len(entry["names"])
    data = {
        "counts": counts,
        "groups": dict(groups),
        "families": {
            k: {
                "group": v["group"],
                "names": sorted(v["names"]),
                "sources": sorted(v["sources"]),
            }
            for k, v in sorted(families.items())
        },
        "loom": {k: sorted(set(v)) for k, v in sorted(emitted.items())},
        "matmul2d": combos,
        "matrix": {
            "apple_rtlib": rtlib_matrix_types(sources["rtlib"]),
            "loom": loom_matrix_types(),
        },
    }
    if oracle:
        data["matrix"]["apple_compiler"] = oracle_matrix(os_version)
        data["matrix"]["os_version"] = os_version
    return data


def report(data: dict) -> None:
    compute = {k: v for k, v in data["families"].items() if v["group"] == "compute"}
    loom = set(data["loom"])
    print("Sources (names read)")
    for key, count in data["counts"].items():
        print(f"  {key:10} {count}")
    print("\nApple names by group")
    for key, count in sorted(data["groups"].items()):
        print(f"  {key:24} {count}")
    missing = sorted(set(compute) - loom)
    unknown = sorted(k for k in loom if k not in data["families"])
    print(f"\nCompute families Apple ships: {len(compute)}")
    print(f"Compute families Loom emits:  {len(loom & set(compute))}")
    print(f"\nShipped by Apple, not emitted by Loom ({len(missing)})")
    for name in missing:
        print(f"  {name}")
    if unknown:
        print("\nEmitted by Loom, not in the Apple lists (check for typos)")
        for name in unknown:
            print(f"  {name}")
    matrix = data["matrix"]
    for key, title in (
        ("apple_rtlib", "used by Apple's tensor operation library"),
        ("apple_compiler", "accepted by Apple's offline GPU compiler"),
    ):
        if key not in matrix:
            continue
        have = {tuple(r) for r in matrix["loom"]}
        rows = [tuple(r) for r in matrix[key]]
        gaps = [r for r in rows if r not in have]
        print(f"\n16x16x16 matrix forms {title}: {len(rows)}; missing in Loom:")
        for operation, lhs, rhs, acc in gaps:
            print(f"  MISSING {operation:36} {lhs:>4} x {rhs:<4} -> {acc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--os-version", default="26.6")
    parser.add_argument("--json", type=pathlib.Path)
    args = parser.parse_args()
    try:
        data = collect(args.oracle, args.os_version)
    except InventoryError as error:
        print(f"inventory: {error}", file=sys.stderr)
        return 1
    if args.json:
        args.json.write_text(json.dumps(data, indent=1))
    report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
