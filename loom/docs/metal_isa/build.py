#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Builds the Metal instruction set reference manual as a PDF.

The text comes from text/*.md, the drawings from figures.py, the code from
examples/ and the instruction tables from inventory.py. Every example is
compiled during the build; the build stops if one does not compile, and if the
toolchain has a compute instruction that no entry covers.

Needs: macOS with the Metal toolchain, a built loom-compile, the pypdf package
and Google Chrome (or chrome-headless-shell), which does the typesetting.

  build.py --loom-compile=PATH --output=loom-metal-isa.pdf
"""

from __future__ import annotations

import argparse
import collections
import datetime
import html
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import figures  # noqa: E402
import inventory  # noqa: E402

TITLE = "Loom Metal Instruction Set Reference"
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
]


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Examples


class Example:
    """One compiled example: its source without directives, and its AIR lines."""

    def __init__(self, name: str, source: str, air: list[str], standard: str):
        self.name = name
        self.source = source
        self.air = air
        self.standard = standard


def directives(text: str) -> tuple[dict[str, str], str]:
    found = dict(re.findall(r"^(?://|;)@ (\w+): (.*)$", text, re.M))
    body = re.sub(r"^(?://|;)@ .*\n", "", text, flags=re.M)
    return found, body


ATTRIBUTES = re.compile(
    r" (nocapture|noundef|nonnull|readonly|writeonly|readnone|zeroext|signext|"
    r"local_unnamed_addr|\"air-buffer-no-alias\"|dereferenceable\(\d+\)|"
    r"align \d+(?= [%@])|#\d+)"
)


def clean_air(line: str) -> str:
    line = re.sub(r"(, ![a-z.]+ !\d+)+", "", line.strip())
    line = ATTRIBUTES.sub("", ATTRIBUTES.sub("", line))
    return line.replace("tail call", "call").replace("{", "").rstrip()


def air_lines(listing: str, pattern: str, limit: int = 6) -> list[str]:
    expression = re.compile(pattern)
    lines: list[str] = []
    for line in listing.split("\n"):
        if re.match(r"declare|attributes|;|source_filename|target|0x", line):
            continue
        if line.startswith("!") and not pattern.startswith("^!"):
            continue
        if line.startswith("define") and not pattern.startswith("^define"):
            continue
        if not expression.search(line):
            continue
        text = clean_air(line)
        shape = re.sub(r"[%!]\d[\w.]*", "%", text)
        if shape not in {re.sub(r"[%!]\d[\w.]*", "%", other) for other in lines}:
            lines.append(text)
    return lines[:limit]


def run(command: list, what: str) -> str:
    result = subprocess.run(
        [str(c) for c in command], capture_output=True, text=True
    )
    if result.returncode:
        raise BuildError(f"{what} does not compile:\n{result.stdout}{result.stderr}")
    return result.stdout


def disassemble(metallib: pathlib.Path, work: pathlib.Path) -> str:
    """Prints the AIR of a .metallib, skipping Loom's text header."""
    data = metallib.read_bytes()
    stripped = work / "stripped.metallib"
    stripped.write_bytes(data[data.index(b"MTLB") :])
    return run(["xcrun", "metal-objdump", "-d", stripped], "disassembly")


def compile_examples(loom_compile: pathlib.Path) -> dict[str, Example]:
    examples: dict[str, Example] = {}
    with tempfile.TemporaryDirectory() as directory:
        work = pathlib.Path(directory)
        for path in sorted((HERE / "examples").rglob("*")):
            if path.suffix not in (".metal", ".loom", ".ll"):
                continue
            name = str(path.relative_to(HERE / "examples"))
            options, source = directives(path.read_text())
            standard = options.get("std", "metal4.0")
            if path.suffix == ".metal":
                run(
                    ["xcrun", "metal", f"-std={standard}"]
                    + options.get("flags", "").split()
                    + ["-S", "-emit-llvm", path, "-o", work / "o.ll"],
                    name,
                )
                listing = (work / "o.ll").read_text()
            elif path.suffix == ".loom":
                run(
                    [loom_compile, path, "--target=metal:apple10"]
                    + [f"--output={work / 'o.metallib'}"],
                    name,
                )
                listing = disassemble(work / "o.metallib", work)
            else:
                run(
                    ["xcrun", "metal", "-x", "ir", "-c", path, "-o", work / "o.air"],
                    name,
                )
                listing = source
            lines = air_lines(listing, options.get("air", "^$"))
            if not lines:
                raise BuildError(f"{name}: no AIR line matches '{options.get('air')}'")
            source = re.sub(
                r"\A(#include <metal_stdlib>\n)?(using namespace metal;\n)?\n*",
                "",
                source,
            )
            if path.suffix == ".metal" and "MetalPerformancePrimitives" in source:
                source = re.sub(
                    r"#include <MetalPerf\S+>\nusing namespace metal;\n", "", source
                )
            # Only the function matters in an AIR example.
            if path.suffix == ".ll":
                source = source[source.index("define") :]
                source = source[: source.index("\n}") + 2]
            examples[name] = Example(name, source.strip("\n"), lines, standard)
            print(f"  compiled {name}", flush=True)
    return examples


# ---------------------------------------------------------------------------
# Markup

KEYWORDS = {
    "msl": r"kernel|void|device|constant|threadgroup|thread|const|constexpr|"
    r"using|namespace|struct|return|if|else|for|while|auto|static_cast|coherent|"
    r"template|typename|uint[234]?|int[234]?|float[234]?|half[234]?|bfloat[234]?|"
    r"ushort[234]?|uchar[234]?|char[234]?|bool[234]?|ulong[234]?|tensor|matmul2d",
    "air": r"call|void|define|declare|load|store|float|half|bfloat|i1|i8|i16|i32|"
    r"i64|double|fast|addrspace|bitcast|getelementptr|ret|select|align",
    "loom": r"launch|target|shape|workgroups|workgroup_size|scope|ordering|"
    r"range|step|to|from",
    "op": r"for|if|else|each|return|in|and|or|not|while|lane|sum",
    "c": r"id|void|if|for|return|uint\w*|NSUInteger",
}


def highlight(code: str, language: str) -> str:
    escape = lambda text: html.escape(text, quote=False)
    if language not in KEYWORDS:
        return escape(code)
    comment = r";[^\n]*" if language == "air" else r"//[^\n]*"
    pattern = re.compile(
        rf"(?P<c>{comment})|(?P<a>\[\[\w+(?:\(\d+\))?\]\])|"
        r"(?P<f>@?(?:air|llvm)\.[\w.]+|(?:vector|scalar|kernel|view|buffer|index|scf|"
        r"metal)\.[a-z_0-9.]+)|"
        rf"(?P<k>\b(?:{KEYWORDS[language]})\b)"
    )

    out = []
    position = 0
    for match in pattern.finditer(code):
        out.append(escape(code[position : match.start()]))
        kind = match.lastgroup
        text = escape(match[0])
        plain = kind == "f" and language not in ("air", "loom")
        out.append(text if plain else f'<span class="t{kind}">{text}</span>')
        position = match.end()
    out.append(escape(code[position:]))
    return "".join(out)


def code_block(code: str, language: str, label: str = "") -> str:
    long = " long" if code.count("\n") > 44 else ""
    tag = f'<div class="codetag">{html.escape(label)}</div>' if label else ""
    # AIR lines are long: each is a block of its own, for a hanging indent.
    lines = code.split("\n") if language == "air" and not long else [code]
    body = "".join(f"<pre>{highlight(line, language) or ' '}</pre>" for line in lines)
    return f'<div class="code {language}{long}">{tag}{body}</div>'


class Manual:
    """Collects the HTML of the book and the data for its contents and index."""

    def __init__(self, examples: dict[str, Example], data: dict):
        self.examples = examples
        self.data = data
        self.toc: list[tuple[int, str, str, str]] = []
        self.tables: list[tuple[str, str]] = []
        self.figures: list[tuple[str, str]] = []
        self.index: dict[str, set[str]] = collections.defaultdict(set)
        self.entries: list[dict] = []
        self.links: set[str] = set()
        self.ids: set[str] = set()
        self.used: set[str] = set()
        self.chapter = ""
        self.section = 0
        self.subsection = 0
        self.appendix = False
        self.chapter_number = 0

    # Inline text -----------------------------------------------------------

    def inline(self, text: str) -> str:
        codes: list[str] = []

        def keep(match: re.Match) -> str:
            codes.append(html.escape(match[1], quote=False))
            return f"\0{len(codes) - 1}\0"

        text = re.sub(r"`([^`]+)`", keep, text)
        text = html.escape(text, quote=False)
        text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", text)

        def link(match: re.Match) -> str:
            if match[2].startswith("#"):
                self.links.add(match[2][1:])
            return f'<a href="{match[2]}">{match[1]}</a>'

        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, text)
        text = re.sub(r"(?<=\w)\^(-?\w+)", r"<sup>\1</sup>", text)
        text = text.replace("...", "&hellip;")

        def restore(match: re.Match) -> str:
            value = codes[int(match[1])]
            # Long dotted names may break after a dot or an underscore.
            if len(value) > 22 and " " not in value:
                value = re.sub(r"([._])", r"\1<wbr>", value)
            return f"<code>{value}</code>"

        return re.sub("\0(\\d+)\0", restore, text)

    # Blocks ----------------------------------------------------------------

    def heading(self, level: int, text: str, anchor: str) -> str:
        text = text.strip()
        if level == 1:
            self.chapter_number += 1
            self.section = self.subsection = 0
            number = (
                chr(64 + self.chapter_number)
                if self.appendix
                else str(self.chapter_number)
            )
            self.chapter = number
            label = f"Appendix {number}" if self.appendix else f"Chapter {number}"
            body = (
                f'<span class="chaplabel">{label}</span> {self.inline(text)}'
            )
        else:
            if level == 2:
                self.section += 1
                self.subsection = 0
                number = f"{self.chapter}.{self.section}"
            else:
                self.subsection += 1
                number = f"{self.chapter}.{self.section}.{self.subsection}"
            body = f'<span class="num">{number}</span> {self.inline(text)}'
        if not anchor:
            anchor = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
            if anchor in self.ids:
                anchor = f"{anchor}-{number.replace('.', '-').lower()}"
        if anchor in self.ids:
            raise BuildError(f"duplicate anchor '{anchor}'")
        self.ids.add(anchor)
        if level <= 2:
            self.toc.append((level, number, text, anchor))
        return f'<h{level} id="{anchor}">{body}</h{level}>'

    def table(self, rows: list[str], caption: str) -> str:
        split = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in rows]
        head, body = split[0], split[2:]
        cells = lambda row, tag: "".join(
            f"<{tag}>{self.inline(c.replace(chr(92) + '|', '|'))}</{tag}>" for c in row
        )
        keep = " class='keep'" if len(body) <= 12 else ""
        out = [f"<table{keep}>"]
        if caption:
            number = f"{self.chapter}-{sum(1 for t, _ in self.tables if t.startswith(self.chapter + '-')) + 1}"
            anchor = f"table-{number}"
            self.tables.append((number, caption))
            self.ids.add(anchor)
            out = [
                f'<table id="{anchor}"{keep}><caption>Table {number}. '
                f"{self.inline(caption)}</caption>"
            ]
        out.append(f"<thead><tr>{cells(head, 'th')}</tr></thead><tbody>")
        out += [f"<tr>{cells(row, 'td')}</tr>" for row in body]
        out.append("</tbody></table>")
        return "".join(out)

    def figure(self, name: str, caption: str) -> str:
        number = f"{self.chapter}-{sum(1 for t, _ in self.figures if t.startswith(self.chapter + '-')) + 1}"
        anchor = f"figure-{number}"
        self.figures.append((number, caption))
        self.ids.add(anchor)
        svg = getattr(figures, name)()
        return (
            f'<figure id="{anchor}">{svg}<figcaption>Figure {number}. '
            f"{self.inline(caption)}</figcaption></figure>"
        )

    def example(self, name: str, label: str) -> str:
        if name not in self.examples:
            raise BuildError(f"no such example: {name}")
        self.used.add(name)
        item = self.examples[name]
        language = {"metal": "msl", "loom": "loom", "ll": "air"}[name.split(".")[-1]]
        return code_block(item.source, language, label)

    def blocks(self, text: str) -> str:
        lines = text.split("\n")
        out: list[str] = []
        caption = ""
        i = 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
            elif match := re.match(r"(#{1,4}) (.*?)(?:\s*\{#([\w-]+)\})?$", line):
                out.append(self.heading(len(match[1]), match[2], match[3] or ""))
                i += 1
            elif line.startswith("```"):
                language = line[3:].strip()
                end = lines.index("```", i + 1)
                out.append(code_block("\n".join(lines[i + 1 : end]), language))
                i = end + 1
            elif match := re.match(r"!table: (.*)", line):
                caption = match[1]
                i += 1
            elif match := re.match(r"!figure (\w+): (.*)", line):
                out.append(self.figure(match[1], match[2]))
                i += 1
            elif match := re.match(r"!example (\S+)(?: (.*))?", line):
                out.append(self.example(match[1], match[2] or ""))
                i += 1
            elif match := re.match(r"!air (\S+)(?: (.*))?", line):
                item = self.examples[match[1]]
                out.append(
                    code_block("\n".join(item.air), "air", match[2] or "AIR")
                )
                i += 1
            elif match := re.match(r"!covers (\S+) (.*)", line):
                out.append(self.covers(match[1], match[2].split()))
                i += 1
            elif match := re.match(r"!insert (\w+)", line):
                out.append(getattr(self, f"insert_{match[1]}")())
                i += 1
            elif line.startswith("!note "):
                end = i + 1
                while end < len(lines) and lines[end].strip():
                    end += 1
                body = " ".join(lines[i:end])[6:]
                out.append(f'<div class="note">{self.inline(body)}</div>')
                i = end
            elif line.startswith("|"):
                end = i
                while end < len(lines) and lines[end].startswith("|"):
                    end += 1
                out.append(self.table(lines[i:end], caption))
                caption = ""
                i = end
            elif re.match(r"(- |\d+\. )", line):
                tag = "ul" if line.startswith("- ") else "ol"
                items: list[str] = []
                while i < len(lines) and lines[i].strip():
                    if match := re.match(r"(?:- |\d+\. )(.*)", lines[i]):
                        items.append(match[1])
                    else:
                        items[-1] += " " + lines[i].strip()
                    i += 1
                out.append(
                    f"<{tag}>" + "".join(f"<li>{self.inline(x)}</li>" for x in items)
                    + f"</{tag}>"
                )
            else:
                end = i
                while (
                    end < len(lines)
                    and lines[end].strip()
                    and not re.match(r"```|!|\||#|- ", lines[end])
                ):
                    end += 1
                if end == i:
                    raise BuildError(f"cannot read this line: {line}")
                out.append(f"<p>{self.inline(' '.join(lines[i:end]))}</p>")
                i = end
        return "\n".join(out)

    # Instruction entries ----------------------------------------------------

    def entry(self, text: str) -> str:
        head, _, body = text.partition("\n---\n")
        fields: dict[str, list[str]] = collections.defaultdict(list)
        name = head.split("\n")[0].strip()
        for line in head.split("\n")[1:]:
            if line.strip():
                key, _, value = line.partition(":")
                fields[key.strip()].append(value.strip())
        title = fields["title"][0]
        anchor = f"i-{name}"
        self.entries.append({"name": name, "anchor": anchor, "fields": fields})
        self.ids.add(anchor)
        self.links.add(anchor)
        self.section += 1
        number = f"{self.chapter}.{self.section}"
        self.toc.append((2, number, title, anchor))
        for value in fields.get("msl", []):
            for word in re.findall(r"`([a-z_][\w:]*)", value):
                if not word.endswith("_"):
                    self.index[word].add(anchor)
        for value in fields.get("loom", []):
            for word in re.findall(r"`((?:vector|scalar|kernel|view|buffer|index|scf)\.[\w.]+)", value):
                self.index[word].add(anchor)
        for value in fields.get("also", []):
            for word in value.split(","):
                self.index[word.strip()].add(anchor)
        out = [
            f'<section class="entry"><div class="head"><h2 id="{anchor}"><span class="num">{number}</span> '
            f"{self.inline(title)}</h2>"
        ]
        if fields.get("air"):
            lines = "".join(
                f"<pre>{highlight(value, 'air')}</pre>" for value in fields["air"]
            )
            out.append(f'<div class="sig">{lines}</div>')
        description, _, rest = body.partition("\n@")
        out.append(self.blocks(description.strip("\n")))
        rows = []
        for key, label in (
            ("msl", "MSL"),
            ("loom", "Loom"),
            ("operands", "Operands"),
            ("types", "Types"),
            ("since", "Availability"),
            ("rate", "Measured rate"),
        ):
            if fields.get(key):
                value = "<br>".join(self.inline(v) for v in fields[key])
                rows.append(f"<tr><th>{label}</th><td>{value}</td></tr>")
        out.append(f'<table class="facts">{"".join(rows)}</table></div>')
        for part in re.split(r"\n@", "\n@" + rest) if rest else []:
            kind, _, content = part.partition("\n")
            content = content.strip("\n")
            if kind == "op":
                out.append("<h4>Operation</h4>" + code_block(content, "op"))
            elif kind == "notes":
                out.append("<h4>Notes</h4>" + self.blocks(content))
            elif kind == "more":
                out.append(self.blocks(content))
            elif kind:
                raise BuildError(f"{name}: unknown part @{kind}")
        listed = [e for value in fields.get("examples", []) for e in value.split()]
        if not listed:
            raise BuildError(f"{name}: no example")
        out.append("<h4>Example</h4>")
        # Show the AIR of the first Loom example, or else of the first in MSL.
        sources = {
            kind: next((e for e in listed if e.endswith(kind)), None)
            for kind in (".loom", ".metal", ".ll")
        }
        choice = (fields.get("airfrom") or [""])[0]
        if choice == "msl":
            shown = {sources[".metal"]}
        elif choice == "both":
            shown = {sources[".metal"], sources[".loom"]}
        elif sources[".loom"] or sources[".ll"]:
            shown = {sources[".loom"]}
        else:
            shown = {sources[".metal"]}
        for path in listed:
            item = self.examples.get(path)
            if item is None:
                raise BuildError(f"{name}: no such example: {path}")
            if path.endswith(".metal"):
                version = item.standard.removeprefix("metal")
                label = "MSL" if version <= "4.0" else f"MSL {version} (macOS 27)"
                out.append(self.example(path, label))
            elif path.endswith(".loom"):
                out.append(self.example(path, "Loom"))
            else:
                out.append(self.example(path, "AIR"))
            if path in shown:
                label = "Loom" if path.endswith(".loom") else "MSL"
                out.append(
                    code_block("\n".join(item.air), "air", f"AIR of the {label} kernel")
                )
        out.append("</section>")
        return "\n".join(out)

    # Generated inserts ------------------------------------------------------

    def covers(self, anchor: str, patterns: list[str]) -> str:
        """Indexes names at |anchor| without entries, and lists them."""
        self.entries.append({"anchor": anchor, "fields": {"covers": patterns}})
        names = [
            name
            for name, item in self.data["families"].items()
            if item["group"] == "compute"
            and any(re.fullmatch(pattern, name) for pattern in patterns)
        ]
        return f"<p class='names'>{'<br>'.join(html.escape(n) for n in names)}</p>"

    def insert_index(self) -> str:
        return "<!--INDEX-->"

    def insert_matmul_types(self) -> str:
        macos27 = re.compile(r"int2b|fp[48]")
        macos264 = re.compile(r"int4b|uint8")
        rows = []
        for lhs, rhs, dst in self.data["matmul2d"]:
            joined = lhs + rhs + dst
            since = (
                "27.0"
                if macos27.search(joined)
                else "26.4"
                if macos264.search(joined)
                else "26.1"
                if "bfloat" in joined
                else "26.0"
            )
            short = lambda t: t.replace("_format", "").replace("metal_", "").replace("_t", "")
            rows.append(f"| `{short(lhs)}` | `{short(rhs)}` | `{short(dst)}` | {since} |")
        head = "| Left | Right | Destination | macOS |"
        half = (len(rows) + 1) // 2
        left, right = rows[:half], rows[half:]
        right += ["|  |  |  |  |"] * (half - len(right))
        merged = [a.rstrip("|") + b for a, b in zip(left, right)]
        double = head.rstrip("|") + head
        return self.table(
            [double, "|" + "---|" * 8] + merged,
            f"Operand types of `matmul2d` ({len(rows)} combinations)",
        )

    def insert_matrix_forms(self) -> str:
        """Two grids: floating-point inputs by sum, integer inputs by operation."""
        accepted = {tuple(x) for x in self.data["matrix"]["apple_compiler"]}
        library = {tuple(x) for x in self.data["matrix"]["apple_rtlib"]}
        loom = {tuple(x) for x in self.data["matrix"]["loom"]}
        shown = set()

        def mark(form: tuple) -> str:
            shown.add(form)
            if form not in accepted:
                return "no"
            notes = [n for n, g in (("library", library), ("Loom", loom)) if form in g]
            return "yes" + (f" ({', '.join(notes)})" if notes else "")

        floats = ("f16", "bf16", "f32")
        rows = ["| Left | Right | f16 sum | bf16 sum | f32 sum |", "|---|---|---|---|---|"]
        for lhs in floats:
            for rhs in floats:
                cells = [mark(("multiply_accumulate", lhs, rhs, acc)) for acc in floats]
                rows.append(f"| {lhs} | {rhs} | {' | '.join(cells)} |")
        os_version = self.data["matrix"]["os_version"]
        out = self.table(
            rows, f"16x16x16 floating-point forms accepted on macOS {os_version}"
        )
        pairs = [(a, b) for a in ("i8", "u8") for b in ("i8", "u8")]
        rows = [
            "| Operation | " + " | ".join(f"{a} x {b}" for a, b in pairs) + " |",
            "|---|---|---|---|---|",
        ]
        for prefix in ("widening_", "", "fast_"):
            for suffix in ("", "_saturate"):
                name = f"{prefix}multiply_accumulate{suffix}"
                cells = [mark((name, a, b, "i32")) for a, b in pairs]
                rows.append(f"| `{name}` | {' | '.join(cells)} |")
        out += self.table(
            rows, f"16x16x16 integer forms accepted on macOS {os_version}, i32 sums"
        )
        if not accepted <= shown:
            raise BuildError(f"matrix forms without a cell: {sorted(accepted - shown)}")
        return out

    def insert_other_names(self) -> str:
        groups: dict[str, dict[str, int]] = collections.defaultdict(dict)
        for name, item in self.data["families"].items():
            if item["group"] != "compute":
                base = ".".join(name.split(".")[:2])
                base = re.sub(r"_(texture|depth)_\w*$", r"_\1_*", base)
                groups[item["group"]][base] = groups[item["group"]].get(base, 0) + len(item["names"])
        out = []
        for group in sorted(groups):
            names = groups[group]
            total = sum(names.values())
            out.append(
                f"<h3 class='plain'>{group[0].upper() + group[1:]} ({total} names)</h3>"
                "<p class='names'>" + ", ".join(
                    f"<span>{html.escape(n.removeprefix('air.'))}</span>"
                    for n in sorted(names)
                ) + "</p>"
            )
        return "\n".join(out)

    def assign_families(self) -> dict[str, list[str]]:
        """Maps each compute family to the entries that cover it; all must map."""
        coverage: dict[str, list[str]] = {}
        missing = []
        for name, item in self.data["families"].items():
            if item["group"] != "compute":
                continue
            anchors = [
                e["anchor"]
                for e in self.entries
                if any(
                    re.fullmatch(pattern, name)
                    for value in e["fields"].get("covers", [])
                    for pattern in value.split()
                )
            ]
            if not anchors:
                missing.append(name)
            coverage[name] = anchors
        if missing:
            raise BuildError("no entry covers: " + " ".join(missing))
        for name in self.data["loom"]:
            if name in coverage:
                continue
            if not any(
                re.fullmatch(pattern, name)
                for e in self.entries
                for value in e["fields"].get("covers", [])
                for pattern in value.split()
            ):
                raise BuildError(f"no entry covers '{name}', which Loom emits")
        return coverage


# ---------------------------------------------------------------------------
# Assembly


def source_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(inventory.ROOT), "log", "-1", "--format=%h"]
        + ["--", ".", ":!loom/docs"],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "unknown"


def entry_text(manual: Manual, text: str) -> str:
    """Renders a text file: plain markup with @entry sections."""
    parts = re.split(r"^@entry ", text, flags=re.M)
    out = [manual.blocks(parts[0])]
    for part in parts[1:]:
        body, _, tail = part.partition("\n@end")
        out.append(manual.entry(body))
        if tail.strip():
            out.append(manual.blocks(tail))
    return "\n".join(out)


def render_book(manual: Manual) -> list[tuple[str, str]]:
    """Returns (chapter title, HTML) pairs."""
    chapters = []
    for path in sorted((HERE / "text").glob("*.md")):
        text = path.read_text()
        if path.name.startswith("9") and not manual.appendix:
            manual.appendix = True
            manual.chapter_number = 0
        title = re.search(r"^# (.*?)(\s*\{.*)?$", text, re.M)[1]
        chapters.append((title, entry_text(manual, text)))
    return chapters


def contents_html(manual: Manual, pages: dict[str, int]) -> str:
    def row(css: str, number: str, text: str, anchor: str) -> str:
        page = pages.get(anchor, "")
        return (
            f'<a class="{css}" href="#{anchor}"><span class="n">{number}</span>'
            f'<span class="t">{manual.inline(text)}</span><span class="d"></span>'
            f'<span class="p">{page}</span></a>'
        )

    out = ['<h1 class="front" id="contents">Contents</h1><nav class="toc">']
    for level, number, text, anchor in manual.toc:
        out.append(row(f"l{level}", number, text, anchor))
    out.append("</nav>")
    for title, items, prefix in (
        ("Figures", manual.figures, "figure"),
        ("Tables", manual.tables, "table"),
    ):
        out.append(f'<h1 class="front sub" id="list-{prefix}">{title}</h1><nav class="toc lists">')
        for number, caption in items:
            out.append(row("l2", number, caption, f"{prefix}-{number}"))
        out.append("</nav>")
    return "".join(out)


def index_html(
    manual: Manual, coverage: dict[str, list[str]], pages: dict[str, int]
) -> str:
    terms: dict[str, set[str]] = {}
    for name, anchors in coverage.items():
        terms[name] = set(anchors)
    for name, anchors in manual.index.items():
        terms.setdefault(name, set()).update(anchors)
    out = ['<div class="index">']
    letter = ""
    sort_key = lambda t: re.sub(r"^(air|kernel|vector|scalar|view|buffer|index|scf)\.", "", t).lower()
    for term in sorted(terms, key=lambda t: (sort_key(t), t)):
        first = sort_key(term)[0].upper()
        if first != letter:
            letter = first
            out.append(f"<h3 class='plain'>{letter}</h3>")
        links = ", ".join(
            f'<a href="#{a}">{pages.get(a, 0)}</a>'
            for a in sorted(terms[term], key=lambda a: pages.get(a, 0))
        )
        breakable = re.sub(r"([._])", r"\1<wbr>", html.escape(term))
        out.append(f"<div><code>{breakable}</code> {links}</div>")
    out.append("</div>")
    return "".join(out)


def page_css(chapters: list[tuple[str, str]]) -> str:
    rules = []
    for index, (title, _) in enumerate(chapters):
        plain = re.sub(r"[`\"]", "", title)
        rules.append(
            f"@page ch{index} {{ @bottom-left {{ content: \"{plain}\"; }} }}\n"
            f".ch{index} {{ page: ch{index}; }}"
        )
    return "\n".join(rules)


def document(
    manual: Manual,
    chapters: list[tuple[str, str]],
    coverage: dict[str, list[str]],
    pages: dict[str, int],
    version: dict[str, str],
) -> str:
    css = (HERE / "style.css").read_text()
    out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{TITLE}</title><style>{css}\n{page_css(chapters)}</style></head><body>",
        '<section class="cover">' + figures.cover() + '<div class="covertext">'
        f"<div class='kicker'>{version['target']}</div>"
        "<div class='covertitle'>Loom Metal<br>Instruction Set<br>Reference</div>"
        f"<div class='coversub'>Compute instructions of the Apple M5 GPU family, as seen through AIR, "
        "the Metal Shading Language and Loom</div>"
        f"<div class='coverdate'>{version['date']}<br>Source revision {version['commit']}</div>"
        "</div><div class='covernote'>This is an independent, unofficial reference. Apple does not "
        "publish the machine instruction set of its GPUs.</div></section>",
        f'<section class="frontmatter">{contents_html(manual, pages)}</section>',
    ]
    for index, (_, body) in enumerate(chapters):
        body = body.replace("<!--INDEX-->", index_html(manual, coverage, pages))
        out.append(f'<section class="chapter ch{index}">{body}</section>')
    # Chrome records a destination for every target of a link.
    anchors = sorted(manual.ids)
    out.append(
        '<div class="anchors">'
        + "".join(f'<a href="#{a}">.</a>' for a in anchors)
        + "</div></body></html>"
    )
    return "".join(out)


def print_pdf(chrome: str, source: pathlib.Path, target: pathlib.Path) -> None:
    with tempfile.TemporaryDirectory() as profile:
        result = subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--generate-pdf-document-outline",
                f"--print-to-pdf={target}",
                source.as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
    if not target.exists():
        raise BuildError(f"Chrome wrote no PDF:\n{result.stderr}")


def destinations(pdf: pathlib.Path) -> tuple[dict[str, int], int]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    pages = {
        name.lstrip("/"): reader.get_destination_page_number(item) + 1
        for name, item in reader.named_destinations.items()
    }
    return pages, len(reader.pages)


def outline_items(parent):
    """Yields the bookmarks below one, depth first."""
    item = parent.get_object().get("/First") if parent else None
    while item:
        item = item.get_object()
        yield item
        yield from outline_items(item)
        item = item.get("/Next")


def finish_pdf(source: pathlib.Path, target: pathlib.Path) -> None:
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject, TextStringObject

    writer = PdfWriter(clone_from=PdfReader(str(source)))
    writer.add_metadata(
        {
            "/Title": TITLE,
            "/Subject": "Compute instructions of the Apple M5 GPU family",
            "/Author": "The Loom project",
            "/Creator": "loom/docs/metal_isa/build.py",
        }
    )
    # Chrome repeats the text of a heading that starts a page, and drops the space
    # after the chapter label.
    for item in outline_items(writer.root_object.get("/Outlines")):
        title = re.sub(r"^(.{5,})\1", r"\1", item["/Title"])
        title = re.sub(r"^((?:Chapter|Appendix) (?:\d+|[A-Z](?=[A-Z])))\s*", r"\1: ", title)
        item[NameObject("/Title")] = TextStringObject(title)
        # The headings inside an entry are not worth a bookmark.
        first = item.get("/First")
        if first and first.get_object()["/Title"] in ("Operation", "Notes", "Example"):
            for key in ("/First", "/Last", "/Count"):
                item.pop(key, None)
    writer.page_mode = "/UseOutlines"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as stream:
        writer.write(stream)


def build(args: argparse.Namespace) -> None:
    print("Reading the toolchain", flush=True)
    data = inventory.collect(oracle=True, os_version=args.os_version)
    print("Compiling examples", flush=True)
    examples = compile_examples(args.loom_compile)
    manual = Manual(examples, data)
    chapters = render_book(manual)
    coverage = manual.assign_families()
    unused = sorted(set(examples) - manual.used)
    if unused:
        raise BuildError("examples that no page shows: " + " ".join(unused))
    dangling = sorted(manual.links - manual.ids)
    if dangling:
        raise BuildError("links to nowhere: " + " ".join(dangling))
    version = {
        "target": "metal:apple10 &middot; AIR 2.8 &middot; Metal 4.0",
        "date": args.date,
        "commit": source_commit(),
    }
    work = args.work or pathlib.Path(tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    pages: dict[str, int] = {}
    for attempt in range(4):
        page = work / "manual.html"
        page.write_text(document(manual, chapters, coverage, pages, version))
        raw = work / "manual.pdf"
        raw.unlink(missing_ok=True)
        print_pdf(args.chrome, page.resolve(), raw.resolve())
        found, count = destinations(raw)
        print(f"Pass {attempt + 1}: {count} pages", flush=True)
        if found == pages:
            break
        pages = found
    else:
        raise BuildError("page numbers did not settle")
    missing = sorted(a for _, _, _, a in manual.toc if a not in pages)
    if missing:
        raise BuildError(f"no page for: {missing}")
    finish_pdf(raw, args.output)
    compute = [v for v in data["families"].values() if v["group"] == "compute"]
    print(
        f"{args.output}: {count} pages, "
        f"{sum('name' in e for e in manual.entries)} instruction entries, "
        f"{len(examples)} examples, {len(compute)} AIR instruction families "
        f"({sum(len(v['names']) for v in compute)} typed names) indexed"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--loom-compile", type=pathlib.Path, default=shutil.which("loom-compile"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("loom-metal-isa.pdf"))
    parser.add_argument("--chrome", default=next((c for c in CHROME_CANDIDATES if pathlib.Path(c).exists()), None))
    parser.add_argument("--os-version", default="26.6")
    parser.add_argument("--date", default=datetime.date.today().strftime("%B %-d, %Y"))
    parser.add_argument("--work", type=pathlib.Path, help="keep intermediate files here")
    args = parser.parse_args()
    try:
        if not args.loom_compile or not pathlib.Path(args.loom_compile).exists():
            raise BuildError("loom-compile not found; pass --loom-compile=PATH")
        if not args.chrome:
            raise BuildError("Chrome not found; pass --chrome=PATH")
        build(args)
    except (BuildError, inventory.InventoryError) as error:
        print(f"build: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
