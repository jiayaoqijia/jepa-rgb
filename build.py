"""Build both self-contained Python files deterministically from policy_src.py.

All byte counts include the decoder. No external code is read at inference.
"""

import argparse
import ast
import hashlib
import re
from pathlib import Path
import zopfli.zlib

ROOT = Path(__file__).resolve().parent
NAMES = "ABDFGLMOPRVXZabcdefghijklmoprstuvwxyz"
MAPPING = "VpdYuvwXTsQWPfZUyeqlmrcoRgSnhxkiaLbtj"
TRIAL_MAPPING = "midVykpYLnxwTeczujXtorRfAUWlZQshagbvS"


def compact(src, mapping=MAPPING):
    """Tab-indent and apply the fixed one-to-one spelling chosen for DEFLATE."""
    table = dict(zip(NAMES, mapping, strict=True))
    if len(set(mapping)) != len(NAMES):
        raise ValueError("Non-unique names")
    lines = src.strip().splitlines()
    text = "\n".join("\t" * (len(s) - len(s.lstrip())) + s.lstrip() for s in lines)
    pattern = r"(?<!\.)\b[a-zA-Z]\b"
    # This template uses single-letter names and has no string literals.
    text = re.sub(pattern, lambda m: table[m[0]], text)
    ast.parse(text)
    return text.encode()


def standalone(data):
    """Represent a raw DEFLATE stream as a Latin-1 literal in Python source."""
    literal = data.replace(b"\\", b"\\\\").replace(b"\r", b"\\r")
    literal = re.sub(rb"\x00(?=[0-7])", lambda m: b"\\000", literal)
    literal = literal.replace(b"\0", b"\\0")
    start = b"#coding:L1\nimport zlib;exec(zlib.decompress('''"
    end = b"'''.encode('L1'),-9))"
    return start + literal + end


def pack(data, order="big"):
    # In bijective radix 139, low digits 1..13 pair with a following digit
    # to form a two-byte UTF-8 character. The rest occupy a single byte.
    n = int.from_bytes(data, order)
    digits = []
    while n >= 10:
        n, d = divmod(n - 1, 139)
        digits.append(d + 1)
    out = []
    while digits:
        d = digits.pop()
        if d < 14:
            if not digits:
                return
            out.append(chr(139 * d + digits.pop()))
        else:
            out.append(chr(d - 13 + (d >= 26)))
    text = "".join(out)
    if text.endswith("\\") or "'''" in text or text.endswith("'"):
        return
    endian = "" if order == "big" else ",'little'"
    return (
        f"import zlib;n={n}\n"
        f"for x in map(ord,r'''{text}'''):n=n*139+x+13-(x>13)if x<128 else n*19321+x\n"
        f"exec(zlib.decompress(n.to_bytes({len(data)}{endian}),-15))"
    ).encode()


def build(root=ROOT, mapping=MAPPING):
    plain = compact((root / "policy_src.py").read_text(), mapping)
    stream = zopfli.zlib.compress(plain, numiterations=3)[2:-4]
    files = {
        "compact.py": plain,
        "entry.py": standalone(stream),
        "main.py": pack(stream),
    }
    for name, code in files.items():
        if code is None:
            raise ValueError(f"Cannot encode {name}")
        compile(code, name, "exec")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write to a new directory instead of checking the release",
    )
    parser.add_argument(
        "--two-scans", action="store_true", help="Check the earlier experiment"
    )
    a = parser.parse_args()
    root = ROOT / "studies/two_scans" if a.two_scans else ROOT
    files = build(root, TRIAL_MAPPING if a.two_scans else MAPPING)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        if a.out:
            (a.out / name).write_bytes(data)
        elif data != (root / name).read_bytes():
            raise ValueError(f"Rebuild mismatch for {name}")
        print(len(data), hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    main()
