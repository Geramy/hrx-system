#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Writes loom_ops.txt: what Loom makes of each operation on metal:apple10.

Compiles one small kernel per operation and type. A line gives the operation,
the type, and either the diagnostic that rejected it or the AIR calls and the
LLVM instructions of the kernel with their counts. Address arithmetic is in the
counts as well: two or three shl and inttoptr are not from the operation.

Usage: loom_ops.py LOOM_COMPILE [TEXT]   (TEXT: only operations that contain it,
printed and not written)
"""

import collections
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
P = []  # (operation, type, statement, input types, result type)


def un(op, t, out=None, extra=''):
    P.append((op, t, f'%r = {op} %a : {t}{extra}', [t], out or t))


def bi(op, t, out=None):
    P.append((op, t, f'%r = {op} %a, %b : {t}', [t, t], out or t))


V = 'vector<4xf32>'; VI = 'vector<4xi32>'
for t, p in (('f32', 'scalar'), (V, 'vector')):
    for f in 'expm1f log10f log1pf cbrtf sinturnsf costurnsf asinf acosf atanf sinhf coshf asinhf acoshf atanhf erff erfcf logisticf siluf softplusf signf expf logf sqrtf tanhf sinf rsqrtf exp2f log2f tanf cosf roundf roundevenf floorf'.split():
        for fl in ('', '<afn>'):
            if fl and f in ('signf', 'roundf', 'roundevenf', 'floorf'): continue
            P.append((f'{p}.{f}{fl}', t, f'%r = {p}.{f}{fl} %a : {t}', [t], t))
    P.append((f'{p}.geluf<erf,afn>', t, f'%r = {p}.geluf<erf, afn> %a : {t}', [t], t))
    for f in 'copysignf atan2f powf remf minimumf minnumf divf'.split(): bi(f'{p}.{f}', t)
    P.append((f'{p}.powf<afn>', t, f'%r = {p}.powf<afn> %a, %b : {t}', [t, t], t))
    P.append((f'{p}.clampf<ordered>', t, f'%r = {p}.clampf<ordered> %a, %b, %c : {t}', [t] * 3, t))
    P.append((f'{p}.clampf<number>', t, f'%r = {p}.clampf<number, nnan|nsz> %a, %b, %c : {t}', [t] * 3, t))
    it = 'i32' if p == 'scalar' else VI
    P.append((f'{p}.ldexpf', t, f'%r = {p}.ldexpf %a, %b : {t}, {it}', [t, it], t))
    P.append((f'{p}.frexpf', t, f'%r, %r2 = {p}.frexpf %a : {t}, {it}', [t], t))
    if p == 'scalar':
        for f in ('isnanf', 'isinff', 'isfinitef'):
            P.append((f'{p}.{f}', t, f'%q = {p}.{f} %a : f32\n  %r = scalar.extui %q : i1 to i32', [t], 'i32'))
    else:
        for f in ('isnanf', 'isinff', 'isfinitef'):
            P.append((f'{p}.{f}', t, f'%q = {p}.{f} %a : {V} -> vector<4xi1>\n  %r = vector.extui %q : vector<4xi1> to {VI}', [t], VI))
for t, p in (('i32', 'scalar'), (VI, 'vector')):
    for f in 'negi signi absi ctlzi cttzi ctpopi'.split(): un(f'{p}.{f}', t)
    for f in 'rotli rotri ceildivsi ceildivui floordivsi minsi maxui divsi'.split(): bi(f'{p}.{f}', t)
    P.append((f'{p}.fmai', t, f'%r = {p}.fmai %a, %b, %c : {t}', [t] * 3, t))
    P.append((f'{p}.bitfield.extractu', t, f'%r = {p}.bitfield.extractu %a {{offset = 4, width = 4}} : {t} -> {t}', [t], t))
    P.append((f'{p}.bitfield.extracts', t, f'%r = {p}.bitfield.extracts %a {{offset = 4, width = 4}} : {t} -> {t}', [t], t))
    P.append((f'{p}.divremsi', t, f'%r, %r2 = {p}.divremsi %a, %b : {t}', [t, t], t))
P.append(('scalar.addcarryui', 'i32', '%r, %q = scalar.addcarryui %a, %b : i32', ['i32'] * 2, 'i32'))
P.append(('vector.bitfield.insert', VI, f'%r = vector.bitfield.insert %a into %b {{offset = 4, width = 2}} : {VI}, {VI}', [VI, VI], VI))
P.append(('vector.bitunpacku<4>', 'i8', '%r = vector.bitunpacku<4> %a : vector<8xi8> -> vector<16xi8>', ['vector<8xi8>'], 'vector<16xi8>'))
P.append(('vector.bitunpacks<4>', 'i8', '%r = vector.bitunpacks<4> %a : vector<8xi8> -> vector<16xi8>', ['vector<8xi8>'], 'vector<16xi8>'))
P.append(('vector.bitpack<4>', 'i8', '%r = vector.bitpack<4> %a : vector<16xi8> -> vector<8xi8>', ['vector<16xi8>'], 'vector<8xi8>'))
P.append(('vector.interleave', 'f16', '%r = vector.interleave<0> %a, %b : vector<4xf16>, vector<4xf16> -> vector<8xf16>', ['vector<4xf16>'] * 2, 'vector<8xf16>'))
P.append(('vector.deinterleave', 'i8', '%r, %r2 = vector.deinterleave<0> %a : vector<16xi8> -> vector<8xi8>, vector<8xi8>', ['vector<16xi8>'], 'vector<8xi8>'))
P.append(('vector.transpose', 'f32', '%m = vector.bitcast %a : vector<4xf32> to vector<2x2xf32>\n  %t = vector.transpose<[1, 0]> %m : vector<2x2xf32> -> vector<2x2xf32>\n  %r = vector.bitcast %t : vector<2x2xf32> to vector<4xf32>', [V], V))
P.append(('vector.shuffle', 'f32', '%r = vector.shuffle<[3, 2, 1, 0]> %a : vector<4xf32>', [V], V))
P.append(('vector.table.lookup', 'i8', '%r = vector.table.lookup %a[%b] : vector<16xi8>, vector<8xi8> -> vector<8xi8>', ['vector<16xi8>', 'vector<8xi8>'], 'vector<8xi8>'))
P.append(('vector.dot2f', 'bf16', '%r = vector.dot2f %a, %b, %c : vector<8xbf16>, vector<8xbf16>, vector<4xf32>', ['vector<8xbf16>', 'vector<8xbf16>', V], V))
P.append(('vector.dot8i4<s4s4>', 'i32', f'%r = vector.dot8i4<s4s4> %a, %b, %c : {VI}', [VI] * 3, VI))
P.append(('vector.reduce<addf>', 'f32', '%r = vector.reduce<addf> %a, %b : vector<4xf32>, f32', [V, 'f32'], 'f32'))
for k, t in (('addf', 'f32'), ('addf', 'f16'), ('addf', 'bf16'), ('addf', V), ('addi', 'i32'), ('addi', 'i64'), ('maxnumf', 'f32'), ('minsi', 'i32'), ('maxui', 'i32'), ('mulf', 'f32'), ('muli', 'i32'), ('andi', 'i32'), ('ori', 'i32'), ('xori', 'i32'), ('maximumf', 'f32'), ('addi', 'i8'), ('addi', 'i16')):
    P.append((f'kernel.subgroup.reduce<{k}>', t, f'%r = kernel.subgroup.reduce<{k}> %a : {t}', [t], t))
for k, t in (('addi', 'i32'), ('addf', 'f32'), ('mulf', 'f32'), ('maxsi', 'i32'), ('muli', 'i32'), ('addf', 'f16'), ('maxnumf', 'f32')):
    for m in ('inclusive', 'exclusive'):
        P.append((f'kernel.subgroup.scan<{k},{m}>', t, f'%r = kernel.subgroup.scan<{k}> %a {{direction = forward, mode = {m}}} : {t}', [t], t))
for k in ('xor', 'up', 'down', 'index'):
    for t in ('f32', 'f16', 'bf16', 'i64', 'i8', V, 'vector<16xf16>'):
        P.append((f'kernel.subgroup.shuffle<{k}>', t, f'%w = scalar.constant 32 : i32\n  %d = scalar.constant 1 : i32\n  %r, %v = kernel.subgroup.shuffle<{k}> %a, %d, %w : {t}, i32, i32', [t], t))
for t in ('f32', 'bf16', 'i64', V):
    P.append(('kernel.subgroup.broadcast', t, f'%d = scalar.constant 3 : i32\n  %r = kernel.subgroup.broadcast %a from %d : {t}, i32', [t], t))
P.append(('kernel.subgroup.match.any', 'i32', '%q = kernel.subgroup.match.any %a : i32 -> i64\n  %r = scalar.trunci %q : i64 to i32', ['i32'], 'i32'))
P.append(('kernel.workgroup.reduce<addf>', 'f32', '%r = kernel.workgroup.reduce<addf> %a : f32', ['f32'], 'f32'))
P.append(('kernel.workgroup.scan<addi>', 'i32', '%r = kernel.workgroup.scan<addi> %a {direction = forward, mode = inclusive} : i32', ['i32'], 'i32'))
P.append(('kernel.workgroup.vote.any', 'i32', '%z = scalar.constant 0 : i32\n  %p = scalar.cmpi ne, %a, %z : i32\n  %q = kernel.workgroup.vote.any %p : i1\n  %r = scalar.extui %q : i1 to i32', ['i32'], 'i32'))
for k, t in (('addi', 'i32'), ('subi', 'i32'), ('andi', 'i32'), ('ori', 'i32'), ('xori', 'i32'), ('minsi', 'i32'), ('maxsi', 'i32'), ('minui', 'i32'), ('maxui', 'i32'), ('xchgi', 'i32'), ('addf', 'f32'), ('minnumf', 'f32'), ('maxnumf', 'f32'), ('addi', 'i64'), ('maxui', 'i64'), ('addi', 'i16'), ('addi', 'i8'), ('addf', 'f16')):
    P.append((f'view.atomic.rmw<{k}>', t, f'%cells = buffer.view %out_b[%o] : buffer -> view<32x{t}>\n  %r = view.atomic.rmw<{k}> %a, %cells[1] {{ordering = relaxed, scope = device}} : {t}, view<32x{t}> -> {t}', [t], t))
P.append(('view.atomic.reduce<maxui>', 'i64', '%cells = buffer.view %out_b[%o] : buffer -> view<32xi64>\n  view.atomic.reduce<maxui> %a, %cells[1] {ordering = relaxed, scope = device} : i64, view<32xi64>\n  %r = scalar.constant 0 : i32', ['i64'], 'i32'))
P.append(('view.prefetch', 'f32', '%cells = buffer.view %a_b[%o] : buffer -> view<32xf32>\n  view.prefetch %cells[0] {intent = read, locality = l2} : view<32xf32>\n  %r = scalar.addf %a, %a : f32', ['f32'], 'f32'))
P.append(('vector.load.mask', 'i32', f'%cells = buffer.view %a_b[%o] : buffer -> view<256xi32>\n  %n = vector.splati 0 : {VI}\n  %m = vector.cmpi ne, %a, %n : {VI} -> vector<4xi1>\n  %r = vector.load.mask %cells[0], %m, %a : view<256xi32>, vector<4xi1>, {VI}', [VI], VI))
for o in ('mulf', 'addf', 'minnumf', 'maximumf', 'divf'):
    for t in ('bf16', 'f16', 'vector<8xbf16>', 'vector<16xf16>', 'vector<32xf16>'):
        bi(('vector.' if 'vec' in t else 'scalar.') + o, t)
for t in ('bf16', 'f16', 'vector<8xbf16>'):
    P.append((('vector.' if 'vec' in t else 'scalar.') + 'fmaf', t, f'%r = {"vector" if "vec" in t else "scalar"}.fmaf %a, %b, %c : {t}', [t] * 3, t))
for a, b in (('f32', 'bf16'), ('f32', 'f16'), ('vector<8xf32>', 'vector<8xbf16>'), ('vector<8xf32>', 'vector<8xf16>')):
    pp = 'vector' if 'vec' in a else 'scalar'
    P.append((f'{pp}.fptrunc', f'{a} to {b}', f'%r = {pp}.fptrunc %a : {a} to {b}', [a], b))
    P.append((f'{pp}.extf', f'{b} to {a}', f'%r = {pp}.extf %a : {b} to {a}', [b], a))
for a, b in (('vector<8xi8>', 'vector<8xf16>'), ('vector<8xi8>', 'vector<8xbf16>'), ('vector<16xi8>', 'vector<16xf32>')):
    P.append(('vector.sitofp', f'{a} to {b}', f'%r = vector.sitofp %a : {a} to {b}', [a], b))
for o in ('addi', 'muli', 'minsi', 'divsi', 'shli'):
    for t in ('i8', 'i16', 'i64'):
        bi('scalar.' + o, t)


def kernel(stmt, ins, out):
    lines = ['kernel.def @probe() {', '  %u = index.constant 1 : index', '  %w = index.constant 32 : index',
             '  kernel.launch.config workgroups(%u, %u, %u) workgroup_size(%w, %u, %u) : index',
             '} launch(%a_b: buffer, %b_b: buffer, %c_b: buffer, %out_b: buffer) {', '  %o = index.constant 0 : offset',
             '  %l0 = kernel.subgroup.lane.id : index', '  %l = index.assume %l0 [range(%l0, 0, 31)] : index']
    for n, t in zip('abc', ins):
        m = re.match(r'vector<(\d+)x(\w+)>', t)
        if m:
            vt = f'view<32x{m[1]}x{m[2]}>'
            lines += [f'  %z{n} = index.constant 0 : index', f'  %v{n} = buffer.view %{n}_b[%o] : buffer -> {vt}',
                      f'  %{n} = vector.load %v{n}[%l, %z{n}] : {vt} -> {t}']
        else:
            lines += [f'  %v{n} = buffer.view %{n}_b[%o] : buffer -> view<32x{t}>', f'  %{n} = view.load %v{n}[%l] : view<32x{t}> -> {t}']
    lines.append('  ' + stmt.replace('%w = scalar', '%wc = scalar').replace(', %w :', ', %wc :'))
    m = re.match(r'vector<(\d+)x(\w+)>', out)
    if m:
        vt = f'view<32x{m[1]}x{m[2]}>'
        lines += ['  %zo = index.constant 0 : index', f'  %vo = buffer.view %out_b[%o] : buffer -> {vt}', f'  vector.store %r, %vo[%l, %zo] : {out}, {vt}']
    else:
        lines += [f'  %vo = buffer.view %out_b[%o] : buffer -> view<32x{out}>', f'  view.store %r, %vo[%l] : {out}, view<32x{out}>']
    return '\n'.join(lines + ['  kernel.return', '}']) + '\n'


def air(path: pathlib.Path) -> str:
    raw = path.read_bytes()
    stripped = path.with_suffix(".stripped")
    stripped.write_bytes(raw[raw.find(b"MTLB") :])
    return subprocess.run(
        ["xcrun", "metal-objdump", "-d", stripped], capture_output=True, text=True
    ).stdout


def probe(compiler: str, work: pathlib.Path, row: tuple) -> str:
    op, type_name, statement, inputs, result = row
    source, output = work / "p.loom", work / "p.metallib"
    source.write_text(kernel(statement, inputs, result))
    done = subprocess.run(
        [compiler, source, "--target=metal:apple10", f"--output={output}"],
        capture_output=True,
        text=True,
    )
    if done.returncode:
        text = done.stdout + done.stderr
        message = (re.findall(r"error[^\n]*", text) or text.strip().split("\n"))[0]
        message = re.sub(r"target '\w+' export '\w+' config '\w+' ", "", message)
        return f"{op} ; {type_name} ; rejected ; {message[:150]}"
    listing = air(output)
    start = listing.find("define void @")
    body = listing[start : listing.find("\n}", start)]
    calls = collections.Counter(re.findall(r'@"?(air\.[\w.]+)', body))
    skip = ("load", "getelementptr", "bitcast", "call", "tail")
    ops = re.findall(r"= (?:tail )?(\w+)", body)
    plain = collections.Counter(o for o in ops if o not in skip)
    text = " ".join(f"{k}:{v}" for k, v in calls.items())
    return (f"{op} ; {type_name} ; {text} | "
            + " ".join(f"{k}:{v}" for k, v in plain.items()))


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    with tempfile.TemporaryDirectory() as work:
        lines = [
            probe(sys.argv[1], pathlib.Path(work), row) for row in P if only in row[0]
        ]
    if only:
        print("\n".join(lines))
    else:
        (HERE / "loom_ops.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
