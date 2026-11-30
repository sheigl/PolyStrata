#!/usr/bin/env python3
"""Write the SYCL poly stub files from the headers that declare their entry points.

A backend has to define every entry point of the contract it does not implement, and the definitions have to match the
headers exactly.  Doing that by hand drifts: a signature changes, the stub keeps compiling because it is only linked
where it is called, and the difference shows up as a link error in someone else's build.  So the stubs are generated:

  unported.dp.cpp         - the strata::poly::kernels entry points (strata/poly/kernels.hpp) not defined elsewhere in
                            src/poly/*.cpp
  inkling_kernels.dp.cpp  - Inkling 2's own kernels (src/poly/inkling2_kernels.hpp) and the flash-attention calls
                            (src/poly/fattn.hpp) not defined elsewhere

Both branches of an #if are kept, because which one a build sees is not what this script knows.  A name that is defined
in another file of src/poly is skipped, so when a kernel lands in kernels.dp.cpp its stub disappears on the next run.

Usage: python3 engine/sycl/tools/gen_poly_stubs.py [--check]
  --check   exit 1 if a generated file would change (for a CI or a pre-commit hook)
"""
from __future__ import annotations

import glob
import re
import sys

ROOT = __file__.rsplit("/engine/sycl/tools/", 1)[0]
POLY = ROOT + "/engine/sycl/src/poly"

HEAD = """{comment}
{includes}

#include <cstddef>
#include <stdexcept>
#include <string>

namespace strata::poly {{
namespace {{

[[noreturn]] void unported(const char* what) {{
    throw std::invalid_argument(std::string("SYCL has no ") + what + " yet");
}}

}}  // namespace
"""


def parse(path: str) -> list[tuple[str, str, str]]:
    """(return type, name, parameters) of every function declared at file scope."""
    src = open(path).read()
    src = re.sub(r"//[^\n]*", "", src)
    src = re.sub(r"^\s*#.*$", "", src, flags=re.M)          # #pragma once glued to a declaration would hide it
    src = re.sub(r"namespace\s+[\w:]+\s*\{", "", src)
    # drop complete struct/class definitions, keep function declarations
    i = 0
    while i < len(src):
        if src.startswith("struct ", i) or src.startswith("class ", i):
            j, k = src.find("{", i), src.find(";", i)
            if j != -1 and (k == -1 or j < k):
                depth = 0
                while j < len(src):
                    if src[j] == "{":
                        depth += 1
                    elif src[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                src = src[:i] + src[j + 1 :]
                continue
        i += 1
    stmts, cur, dp, db = [], [], 0, 0
    for ch in src:
        if ch == "(":
            dp += 1
        elif ch == ")":
            dp -= 1
        elif ch == "{":
            db += 1
        elif ch == "}":
            db -= 1
            if db == 0 and dp == 0:
                # an inline function's body closed: that ends its statement, which has no ';' of its own.  Without
                # this the next declaration is glued onto it and, starting with "inline", skipped entirely.
                cur.append(ch)
                stmts.append("".join(cur))
                cur = []
                continue
        if ch == ";" and dp == 0 and db == 0:
            stmts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    stmts.append("".join(cur))

    skip = ("using", "enum", "inline", "template", "struct", "class", "namespace", "#", "static inline")
    out = []
    for st in stmts:
        t = " ".join(st.split())
        if not t or "(" not in t or t.startswith(skip):
            continue
        i = t.index("(")
        m = re.search(r"([A-Za-z_][A-Za-z_0-9]*)\s*$", t[:i])
        if not m:
            continue
        name, ret = m.group(1), t[: m.start()].strip()
        if not ret:
            continue
        depth, j = 0, i
        while j < len(t):
            if t[j] == "(":
                depth += 1
            elif t[j] == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        params = t[i + 1 : j]
        parts, buf, d = [], [], 0
        for ch in params:
            if ch in "(<{":
                d += 1
            elif ch in ")>}":
                d -= 1
            if ch == "," and d == 0:
                parts.append("".join(buf))
                buf = []
            else:
                buf.append(ch)
        parts.append("".join(buf))
        clean = [p.split("=")[0].strip() for p in parts]     # defaults live in the declaration only
        out.append((ret, name, ", ".join(p for p in clean if p)))
    return out


def defined_names(exclude: str) -> set[str]:
    have = set()
    for f in glob.glob(POLY + "/*.cpp"):
        if f.endswith(exclude):
            continue
        for line in open(f):
            m = re.match(r"^[A-Za-z_][\w:<>,*& ]*\s([a-z_0-9]+)\(", line)
            if m:
                have.add(m.group(1))
    return have


def emit(path: str, decls, exclude: str, comment: str, includes: str, inkling: bool) -> int:
    have = defined_names(exclude)
    seen, todo = set(), []
    for d in decls:
        key = (d[1], d[2])
        if d[1] in have or key in seen:
            continue
        seen.add(key)
        todo.append(d)
    body = [HEAD.format(comment=comment, includes=includes)]
    for ret, name, params in todo:
        # a query answers "no": fits, ok and supported are questions, and a bool-returning entry point in this API is
        # a fast-path gate its caller falls back from (ink_ctrl_down, ink_ctrl_up_gate) - throwing there would take
        # down a call that has a path without it
        if inkling and (name.endswith(("_fits", "_ok", "_supported")) or ret == "bool"):
            body.append(f"{ret} {name}({params}) {{ return false; }}\n")
        elif inkling and name.endswith(("_bytes", "_floats", "_scratch")):
            body.append(f"{ret} {name}({params}) {{ return 0; }}\n")
        else:
            body.append(f'{ret} {name}({params}) {{ unported("{name}"); }}\n')
    body.append("\n}  // namespace strata::poly\n")
    text = "".join(body)
    if "--check" in sys.argv:
        return 0 if open(path).read() == text else 1
    open(path, "w").write(text)
    return 0


def main() -> int:
    rc = 0
    rc |= emit(
        POLY + "/unported.dp.cpp",
        parse(ROOT + "/engine/include/strata/poly/kernels.hpp"),
        "unported.dp.cpp",
        "// sycl/src/poly/unported.dp.cpp - the strata::poly entry points the SYCL kernel layer does not have yet.\n"
        "//\n"
        "// Generated by engine/sycl/tools/gen_poly_stubs.py from kernels.hpp, so the list cannot drift from the\n"
        "// contract.  A call that would need a kernel which is not here says what is missing instead of computing\n"
        "// something else, as metal/src/poly/unported.cpp does; when a kernel lands in kernels.dp.cpp its stub is\n"
        "// dropped on the next run.",
        '#include "strata/poly/kernels.hpp"',
        False,
    )
    rc |= emit(
        POLY + "/inkling_kernels.dp.cpp",
        parse(ROOT + "/engine/src/poly/inkling2_kernels.hpp") + parse(ROOT + "/engine/src/poly/fattn.hpp"),
        "inkling_kernels.dp.cpp",
        "// sycl/src/poly/inkling_kernels.dp.cpp - Inkling 2's own kernels and the flash-attention entry points.\n"
        "//\n"
        "// Generated by engine/sycl/tools/gen_poly_stubs.py from inkling2_kernels.hpp and fattn.hpp.  None is ported\n"
        "// yet.  A caller that asks whether a shape fits gets \"no\" and keeps to a path it has; a call that would\n"
        "// compute says what is missing.",
        '#include "fattn.hpp"\n#include "inkling2_kernels.hpp"',
        True,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())
