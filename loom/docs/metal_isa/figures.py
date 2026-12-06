# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Vector drawings for the Metal instruction set manual.

Each public function returns one SVG element. Coordinates are in units of which
640 span the width of the text.
"""

from __future__ import annotations

ACCENT = "#14566b"
ACCENT2 = "#2b8a9e"
TINT = "#dcebee"
TINT2 = "#b5d7dd"
WARM = "#f3e3d1"
WARM_LINE = "#b4713d"
SOFT = "#f4f6f7"
LINE = "#8c9aa3"
INK = "#1d2327"
MUTED = "#5d6a72"


def _svg(width: int, height: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">{"".join(body)}</svg>'
    )


def _rect(x, y, w, h, fill="#fff", stroke=LINE, r=0, sw=1.0) -> str:
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>'
    )


def _text(x, y, text, size=12, anchor="middle", weight=400, fill=INK, mono=False) -> str:
    css = ' class="mono"' if mono else ""
    text = str(text).replace("&", "&amp;").replace("<", "&lt;")
    return (
        f'<text{css} x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
        f'font-weight="{weight}" fill="{fill}">{text}</text>'
    )


def _line(x1, y1, x2, y2, stroke=LINE, sw=1.0, dash="") -> str:
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
        f'stroke-width="{sw}"{extra}/>'
    )


def _arrow(x1, y1, x2, y2, both=False, stroke=MUTED) -> str:
    """Straight horizontal or vertical arrow."""

    def head(x, y, dx, dy):
        return (
            f'<path d="M{x},{y} L{x - 7 * dx - 4 * dy},{y - 7 * dy - 4 * dx} '
            f'L{x - 7 * dx + 4 * dy},{y - 7 * dy + 4 * dx} Z" fill="{stroke}"/>'
        )

    dx = (x2 > x1) - (x2 < x1)
    dy = (y2 > y1) - (y2 < y1)
    out = _line(x1, y1, x2 - 4 * dx, y2 - 4 * dy, stroke, 1.3) + head(x2, y2, dx, dy)
    if both:
        out += head(x1, y1, -dx, -dy)
    return out


def _box(x, y, w, h, title, lines=(), fill="#fff", stroke=LINE, r=4, size=12) -> str:
    out = [_rect(x, y, w, h, fill, stroke, r)]
    total = 15 + 13.5 * len(lines)
    top = y + (h - total) / 2 + 12
    out.append(_text(x + w / 2, top, title, size, weight=600))
    for index, line in enumerate(lines):
        out.append(_text(x + w / 2, top + 14 + 13.5 * index, line, 10.5, fill=MUTED))
    return "".join(out)


def cover() -> str:
    """Full-page background: a 16x16 block and the share of one lane."""
    body = [
        '<defs><linearGradient id="cg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0d3c4c"/><stop offset="1" stop-color="#176a7d"/>'
        "</linearGradient></defs>",
        '<rect x="0" y="0" width="850" height="1100" fill="url(#cg)"/>',
    ]
    cell, left, top = 33, 352, 596
    for row in range(16):
        for col in range(16):
            lane = _lane16(row, col)[0]
            opacity = 0.05 + 0.011 * lane
            if lane in (5, 18):
                opacity = 0.62
            body.append(
                f'<rect x="{left + col * cell}" y="{top + row * cell}" width="{cell - 3}" '
                f'height="{cell - 3}" rx="2" fill="#8fd3de" opacity="{opacity:.3f}"/>'
            )
    body.append('<rect x="0" y="960" width="850" height="140" fill="#0d3c4c" opacity="0.86"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 1100" '
        f'preserveAspectRatio="none">{"".join(body)}</svg>'
    )


# ---------------------------------------------------------------------------
# Architecture


def compile_path() -> str:
    b = []
    b.append(_box(5, 8, 128, 46, "Loom source", [".loom"], TINT, ACCENT2))
    b.append(_box(5, 76, 128, 46, "Metal source", [".metal"], WARM, WARM_LINE))
    b.append(_box(206, 42, 118, 46, "AIR", ["LLVM IR, air64_v28"], "#e9e6f3", "#6a5aa0"))
    b.append(_box(384, 42, 98, 46, "metallib", ["container"], SOFT))
    b.append(_box(542, 42, 94, 46, "GPU code", ["not documented"], SOFT))
    b.append('<path d="M133,31 H166 V58 H196" fill="none" stroke="%s" stroke-width="1.3"/>' % MUTED)
    b.append('<path d="M133,99 H166 V72 H196" fill="none" stroke="%s" stroke-width="1.3"/>' % MUTED)
    b.append(_arrow(190, 58, 206, 58) + _arrow(190, 72, 206, 72))
    b.append(_arrow(324, 65, 384, 65) + _arrow(482, 65, 542, 65))
    b.append(_text(170, 24, "loom-compile", 10, fill=MUTED))
    b.append(_text(170, 115, "metal", 10, fill=MUTED))
    b.append(_text(512, 56, "macOS", 10, fill=MUTED))
    return _svg(640, 130, b)


def gpu_overview() -> str:
    b = []
    b.append(_rect(5, 5, 300, 298, SOFT, LINE, 6))
    b.append(_text(155, 25, "GPU: 40 cores", 13, weight=600))
    for row in range(5):
        for col in range(8):
            chosen = row == 1 and col == 7
            b.append(
                _rect(22 + col * 33.5, 40 + row * 31, 28, 25,
                      ACCENT2 if chosen else TINT, ACCENT2, 3)
            )
    b.append(_box(22, 206, 262, 36, "GPU last-level cache", [], "#fff"))
    b.append(_box(22, 254, 262, 36, "Command processing", [], "#fff"))
    b.append(_box(5, 318, 300, 40, "System-level cache", ["shared with the CPU"], WARM, WARM_LINE))
    b.append(_box(5, 372, 300, 40, "Unified memory", ["one address space for CPU and GPU"], WARM, WARM_LINE))
    b.append(_arrow(155, 303, 155, 318, True) + _arrow(155, 358, 155, 372, True))
    # One core.
    b.append(f'<path d="M284.5,71 L345,5 M284.5,96 L345,412" stroke="{ACCENT2}" stroke-width="0.8" stroke-dasharray="3 3"/>')
    b.append(_rect(345, 5, 290, 407, "#fff", ACCENT2, 6, 1.4))
    b.append(_text(490, 25, "One shader core", 13, weight=600))
    b.append(_box(361, 38, 258, 62, "Resident SIMD-groups", ["32 lanes each; the scheduler picks", "one that is ready"], TINT, ACCENT2))
    b.append(_box(361, 114, 258, 44, "Scheduler", ["issues to several pipelines at once"], SOFT))
    for index, (name, detail) in enumerate(
        (("FP16", "ALU"), ("FP32", "ALU"), ("Integer,", "complex"))
    ):
        b.append(_box(361 + index * 88, 172, 82, 44, name, [detail], SOFT))
    b.append(_box(361, 228, 258, 50, "Neural accelerator", ["16x16x16 matrix multiply-add"], TINT2, ACCENT))
    b.append(_box(361, 290, 126, 42, "Memory unit", ["load, store, atomic"], SOFT))
    b.append(_box(493, 290, 126, 42, "Texture, ray", ["not covered here"], "#fff", "#c3cbd0"))
    b.append(_box(361, 344, 258, 56, "On-chip memory", ["registers, threadgroup memory, stack", "and buffer cache share it"], WARM, WARM_LINE))
    return _svg(640, 418, b)


def thread_hierarchy() -> str:
    b = []
    b.append(_text(90, 14, "Grid", 12, weight=600))
    for row in range(3):
        for col in range(4):
            on = row == 1 and col == 2
            b.append(_rect(8 + col * 41, 24 + row * 41, 37, 37, ACCENT2 if on else TINT, ACCENT2, 3))
    b.append(_text(90, 168, "split into threadgroups", 10.5, fill=MUTED))
    b.append(f'<path d="M127,65 L222,24 M127,102 L222,147" stroke="{ACCENT2}" stroke-width="0.8" stroke-dasharray="3 3"/>')
    b.append(_text(310, 14, "Threadgroup", 12, weight=600))
    b.append(_rect(222, 24, 176, 123, "#fff", ACCENT2, 4))
    for index in range(4):
        on = index == 1
        b.append(_rect(230, 31 + index * 22, 160, 18, ACCENT2 if on else TINT, ACCENT2, 3))
        b.append(_text(310, 44 + index * 22, f"SIMD-group {index}", 10.5, fill="#fff" if on else INK))
    b.append(_rect(230, 121, 160, 20, WARM, WARM_LINE, 3))
    b.append(_text(310, 135, "threadgroup memory", 10.5))
    b.append(_text(310, 168, "runs on one core", 10.5, fill=MUTED))
    b.append(f'<path d="M390,53 L442,24 M390,71 L442,147" stroke="{ACCENT2}" stroke-width="0.8" stroke-dasharray="3 3"/>')
    b.append(_text(538, 14, "SIMD-group", 12, weight=600))
    b.append(_rect(442, 24, 192, 123, "#fff", ACCENT2, 4))
    for lane in range(32):
        x, y = 450 + lane % 8 * 22.4, 33 + lane // 8 * 27.5
        b.append(_rect(x, y, 19, 23, TINT, ACCENT2, 2))
        b.append(_text(x + 9.5, y + 15, lane, 9.5))
    b.append(_text(538, 168, "32 threads (lanes), one instruction stream", 10.5, fill=MUTED))
    return _svg(640, 176, b)


def memory_levels() -> str:
    rows = [
        ("Registers", "values of one thread", "16-bit and 32-bit values", TINT),
        ("Threadgroup memory", "shared by one threadgroup", "32,768 bytes at most", TINT),
        ("Buffer data in on-chip memory", "cached in the core", "size not documented", TINT),
        ("GPU and system-level caches", "shared by all cores", "752 GB/s measured when data is resident", WARM),
        ("Unified memory", "shared with the CPU", "about 590 GB/s measured", WARM),
    ]
    b = []
    for index, (name, who, note, fill) in enumerate(rows):
        width = 300 + index * 34
        x = 226 - width / 2 + 0
        y = 6 + index * 50
        b.append(_rect(x + 4, y, width, 40, fill, ACCENT2 if fill == TINT else WARM_LINE, 4))
        b.append(_text(x + 4 + width / 2, y + 17, name, 12, weight=600))
        b.append(_text(x + 4 + width / 2, y + 32, who, 10.5, fill=MUTED))
        b.append(_text(462, y + 24, note, 11, "start"))
        if index:
            b.append(_arrow(230, y - 10, 230, y, False) if False else _line(230, y - 10, 230, y, MUTED, 1.3))
    return _svg(690, 256, b)


def ordering() -> str:
    b = []
    b.append(_text(8, 18, "Without a barrier", 12, "start", 600))
    b.append(_rect(130, 30, 210, 26, TINT, ACCENT2, 3) + _text(235, 47, "dispatch A writes x", 11))
    b.append(_rect(160, 62, 210, 26, WARM, WARM_LINE, 3) + _text(265, 79, "dispatch B reads x: undefined", 11))
    b.append(_text(8, 118, "With a barrier", 12, "start", 600))
    b.append(_rect(130, 130, 180, 26, TINT, ACCENT2, 3) + _text(220, 147, "dispatch A writes x", 11))
    b.append(_rect(316, 124, 12, 70, ACCENT, ACCENT, 2))
    b.append(_text(322, 208, "memoryBarrier(buffers)", 10.5))
    b.append(_rect(334, 162, 180, 26, WARM, WARM_LINE, 3) + _text(424, 179, "dispatch B reads x", 11))
    b.append(_arrow(130, 224, 600, 224) + _text(612, 228, "time", 11, "start", fill=MUTED))
    return _svg(640, 234, b)


def host_objects() -> str:
    b = []
    b.append(_rect(5, 5, 630, 168, SOFT, LINE, 6) + _text(18, 24, "Command queue", 12, "start", 600))
    for index in range(2):
        x = 18 + index * 312
        b.append(_rect(x, 34, 298, 128, "#fff", ACCENT2, 5) + _text(x + 12, 52, f"Command buffer {index + 1}", 11.5, "start", 600))
        b.append(_rect(x + 12, 60, 274, 62, TINT, ACCENT2, 4) + _text(x + 22, 75, "Compute encoder (concurrent dispatch)", 10.5, "start"))
        for step, (name, width) in enumerate((("dispatch", 62), ("dispatch", 62), ("barrier", 52), ("dispatch", 62))):
            dx = x + 20 + [0, 66, 132, 188][step]
            fill = ACCENT if name == "barrier" else "#fff"
            b.append(_rect(dx, 84, width, 28, fill, ACCENT, 3))
            b.append(_text(dx + width / 2, 102, name, 10, fill="#fff" if name == "barrier" else INK))
        label = "encodeSignalEvent(e, 7)" if index == 0 else "encodeWaitForEvent(e, 7) comes first"
        b.append(_text(x + 12, 148, label, 10.5, "start", mono=False, fill=MUTED))
    return _svg(640, 180, b)


# ---------------------------------------------------------------------------
# Formats


def _bits(y, name, fields, unit, note) -> list[str]:
    """One format row; |fields| are (label, bits, fill)."""
    out = [_text(4, y + 18, name, 12, "start", 600)]
    x = 110.0
    position = sum(f[1] for f in fields)
    total = position
    for label, count, fill in fields:
        width = count * unit
        out.append(_rect(x, y, width, 26, fill, LINE))
        out.append(_text(x + width / 2, y + 17, label if width > 26 else label[:1], 10.5))
        high = position - 1
        low = position - count
        out.append(_text(x + 1, y - 3, high, 8.5, "start", fill=MUTED))
        if count > 1 and width > 22:
            out.append(_text(x + width - 1, y - 3, low, 8.5, "end", fill=MUTED))
        position -= count
        x += width
    del total
    out.append(_text(x + 12, y + 17, note, 10.5, "start", fill=MUTED))
    return out


SIGN, EXP, MAN = "#e8d5d5", TINT2, SOFT


def formats_float() -> str:
    b = []
    b += _bits(18, "f32", [("s", 1, SIGN), ("exponent 8", 8, EXP), ("mantissa 23", 23, MAN)], 14, "")
    b += _bits(70, "f16", [("s", 1, SIGN), ("exponent 5", 5, EXP), ("mantissa 10", 10, MAN)], 14, "bias 15, largest 65504")
    b += _bits(122, "bf16", [("s", 1, SIGN), ("exponent 8", 8, EXP), ("mantissa 7", 7, MAN)], 14, "upper half of an f32")
    b += _bits(174, "fp8 e5m2", [("s", 1, SIGN), ("exponent 5", 5, EXP), ("m. 2", 2, MAN)], 14, "bias 15")
    b += _bits(226, "fp8 e4m3", [("s", 1, SIGN), ("exponent 4", 4, EXP), ("mant. 3", 3, MAN)], 14, "bias 7")
    b += _bits(278, "fp4 e2m1", [("s", 1, SIGN), ("ex. 2", 2, EXP), ("m", 1, MAN)], 14, "bias 1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives")
    b += _bits(330, "fp8 ue8m0", [("exponent 8", 8, EXP)], 14, "scale 2^(e-127)")
    return _svg(640, 362, b)


def formats_int() -> str:
    b = []
    items = [
        ("i8", [("value", 8, MAN)], "-128 to 127, or 0 to 255 for u8"),
        ("i4", [("second", 4, EXP), ("first", 4, MAN)], "two per byte, first element in the low four bits"),
        ("i2", [("3", 2, EXP), ("2", 2, MAN), ("1", 2, EXP), ("0", 2, MAN)], "four per byte, first element in the low two bits"),
    ]
    for index, (name, fields, note) in enumerate(items):
        b += _bits(18 + index * 52, name, fields, 22, note)
    return _svg(640, 154, b)


def _segments(y, name, size, parts, scale) -> list[str]:
    out = [_text(4, y + 16, name, 12, "start", 600), _text(4, y + 31, size, 10, "start", fill=MUTED)]
    x = 104.0
    offset = 0
    for label, count, width, fill in parts:
        out.append(_rect(x, y, width, 30, fill, LINE))
        out.append(_text(x + width / 2, y + 19, label, 10))
        out.append(_text(x + 1, y + 41, offset, 8.5, "start", fill=MUTED))
        offset += count
        x += width
    del scale
    out.append(_text(x, y + 41, offset, 8.5, "end", fill=MUTED))
    return out


def block_formats() -> str:
    b = []
    b += _segments(6, "Q8_0", "34 B / 32", [("d", 2, 34, SIGN), ("32 x i8 codes", 32, 220, MAN)], 1)
    b += _segments(66, "Q4_K", "144 B / 256", [("d", 2, 34, SIGN), ("dmin", 2, 38, SIGN), ("scales", 12, 62, EXP), ("256 x u4 codes", 128, 396, MAN)], 1)
    b += _segments(126, "Q5_K", "176 B / 256", [("d", 2, 34, SIGN), ("dmin", 2, 38, SIGN), ("scales", 12, 62, EXP), ("high bits", 32, 100, TINT), ("256 x low 4 bits", 128, 296, MAN)], 1)
    b += _segments(186, "Q6_K", "210 B / 256", [("256 x low 4 bits", 128, 280, MAN), ("256 x high 2 bits", 64, 138, TINT), ("16 x i8 scales", 16, 72, EXP), ("d", 2, 40, SIGN)], 1)
    return _svg(640, 236, b)


# ---------------------------------------------------------------------------
# Lane layouts


def _lane8(row: int, col: int) -> tuple[int, int]:
    for lane in range(32):
        if (lane >> 1) % 4 + 4 * (lane >> 4) == row:
            first = 2 * (lane % 2 + 2 * ((lane >> 3) & 1))
            if first <= col < first + 2:
                return lane, col - first
    raise ValueError


def _lane16(row: int, col: int) -> tuple[int, int]:
    for lane in range(32):
        for element in range(8):
            if (
                (lane >> 1) % 4 + 4 * (lane >> 4) + 8 * (element >> 2) == row
                and 4 * (lane & 1) + 8 * ((lane >> 3) & 1) + (element & 3) == col
            ):
                return lane, element
    raise ValueError


def lanes_8x8() -> str:
    b = []
    cell, left, top = 34, 190, 24
    for col in range(8):
        b.append(_text(left + col * cell + cell / 2, top - 7, col, 10, fill=MUTED))
    for row in range(8):
        b.append(_text(left - 9, top + row * cell + 21, row, 10, "end", fill=MUTED))
        for col in range(0, 8, 2):
            lane, _ = _lane8(row, col)
            fill = ACCENT2 if lane == 5 else (TINT if (lane // 2 + lane) % 2 else "#fff")
            b.append(_rect(left + col * cell, top + row * cell, 2 * cell, cell, fill, LINE))
            b.append(_text(left + (col + 1) * cell, top + row * cell + 21, f"lane {lane}", 11, fill="#fff" if lane == 5 else INK))
    b.append(_text(left - 34, top + 4 * cell, "row", 11, "end", fill=MUTED))
    b.append(_text(left + 8 * cell + 12, top + 21, "Each lane holds", 11, "start"))
    b.append(_text(left + 8 * cell + 12, top + 36, "two columns of", 11, "start"))
    b.append(_text(left + 8 * cell + 12, top + 51, "one row.", 11, "start"))
    return _svg(640, top + 8 * cell + 6, b)


def lanes_16x16() -> str:
    b = []
    width, height, left, top = 136, 22, 66, 24
    for run in range(4):
        b.append(_text(left + run * width + width / 2, top - 7, f"columns {run * 4}-{run * 4 + 3}", 10, fill=MUTED))
    for row in range(16):
        b.append(_text(left - 8, top + row * height + 15, f"row {row}", 10, "end", fill=MUTED))
        for run in range(4):
            lane, element = _lane16(row, run * 4)
            on = lane == 5
            fill = ACCENT2 if on else (TINT if row >= 8 else "#fff")
            b.append(_rect(left + run * width, top + row * height, width, height, fill, LINE))
            b.append(_text(left + (run + 0.5) * width, top + row * height + 15, f"lane {lane}, e{element}-e{element + 3}", 10.5, fill="#fff" if on else INK))
    b.append(_line(left, top + 8 * height, left + 4 * width, top + 8 * height, ACCENT, 2))
    b.append(_line(left + 2 * width, top, left + 2 * width, top + 16 * height, ACCENT, 2))
    return _svg(640, top + 16 * height + 6, b)


def matmul_shapes() -> str:
    b = []

    def grid(x, y, rows, cols, label, name, fill):
        for r in range(rows):
            for c in range(cols):
                b.append(_rect(x + c * 46, y + r * 46, 46, 46, fill, ACCENT2))
                b.append(_text(x + c * 46 + 23, y + r * 46 + 28, f"{name}{r}{c}", 12))
        b.append(_text(x + cols * 23, y + rows * 46 + 18, label, 11, fill=MUTED))

    grid(60, 8, 2, 2, "left, 32x32", "A", TINT)
    b.append(_text(176, 60, "x", 18))
    grid(196, 8, 2, 2, "right, 32x32", "B", WARM)
    b.append(_text(318, 60, "+", 18))
    grid(342, 8, 2, 2, "accumulator, 32x32", "C", SOFT)
    b.append(_text(462, 40, "Eight 16x16x16 calls:", 11.5, "start", 600))
    b.append(_text(462, 58, "Cij += Ai0 x B0j", 11, "start", mono=True))
    b.append(_text(462, 74, "Cij += Ai1 x B1j", 11, "start", mono=True))
    b.append(_text(462, 92, "for i, j in 0, 1", 11, "start", fill=MUTED))
    return _svg(640, 124, b)


def shuffles() -> str:
    b = []
    rows = [
        ("value", list("abcdefgh")),
        ("simd_shuffle_up(v, 1)", ["?"] + list("abcdefg")),
        ("simd_shuffle_down(v, 1)", list("bcdefgh") + ["?"]),
        ("simd_shuffle_rotate_up(v, 1)", list("habcdefg")),
        ("simd_shuffle_xor(v, 1)", list("badcfehg")),
        ("simd_broadcast(v, 2)", list("cccccccc")),
    ]
    for index, (name, values) in enumerate(rows):
        y = 22 + index * 30
        b.append(_text(206, y + 16, name, 11, "end", mono=True))
        for lane, value in enumerate(values):
            x = 220 + lane * 50
            fill = "#fff" if index == 0 else (SIGN if value == "?" else TINT)
            b.append(_rect(x, y, 44, 24, fill, LINE, 2) + _text(x + 22, y + 16, value, 12))
    for lane in range(8):
        b.append(_text(242 + lane * 50, 14, f"lane {lane}", 9.5, fill=MUTED))
    return _svg(640, 206, b)


# ---------------------------------------------------------------------------
# Charts


def _bars(rows, top_value, unit, width=640) -> str:
    left, right = 250, width - 96
    b = []
    height = 24
    for index, (label, value, shown) in enumerate(rows):
        y = 8 + index * height
        length = (right - left) * value / top_value
        b.append(_text(left - 10, y + 13, label, 11, "end"))
        b.append(
            f'<path d="M{left},{y + 3} h{length - 4:.1f} q4,0 4,4 v5 q0,4 -4,4 h-{length - 4:.1f} z" fill="{ACCENT2}"/>'
        )
        b.append(_text(left + length + 7, y + 13, f"{shown} {unit}", 11, "start"))
    bottom = 8 + len(rows) * height
    b.append(_line(left, 4, left, bottom, LINE))
    return _svg(width, bottom + 4, b)


def rates_chart() -> str:
    return _bars(
        [
            ("i8 x i8, 16x16x16, i32 sums", 112.0, "112.0"),
            ("f16 x f16, 16x16x16, f32 sums", 60.1, "60.1"),
            ("f16 multiply-add, vectors of 2", 21.7, "21.7"),
            ("f16 multiply-add, scalar", 16.14, "16.1"),
            ("f32 multiply-add, scalar", 14.9, "14.9"),
            ("f32 x f32, 8x8x8", 12.3, "12.3"),
            ("bf16 arithmetic", 1.97, "2.0"),
        ],
        112.0,
        "T/s",
    )


def tile_chart() -> str:
    return _bars(
        [
            ("128x64, four SIMD-groups", 64.67, "64.7"),
            ("64x64, two SIMD-groups", 64.48, "64.5"),
            ("32x32, one SIMD-group", 57.0, "57.0"),
        ],
        64.67,
        "TFLOP/s",
    )
