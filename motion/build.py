"""Build one complete five-task policy with the learned visual and temporal heads."""

import argparse
import json
import re
from pathlib import Path

import zopfli.zlib
import build as release

HERE = Path(__file__).resolve().parent


def vector(values):
    return str(values).replace(" ", "")


def complex_vector(values):
    return "[" + ",".join(f"{a}{b:+}j" for a, b in values) + "]"


def source(params):
    src = (HERE.parent / "policy_src.py").read_text()
    a, w = complex_vector(params["action"]), complex_vector(params["rgb"])
    h, p, b, c = (vector(params[k]) for k in ("guide", "projection", "bias", "output"))
    # C is the order photograph. H is the three-frame RGB guide history.
    src = src.replace(
        "def policy():",
        f"""def policy(C=None,H=None):
 N=0
 if H is not None:
  I=(H.sum(1)@{h})@(arange(320)-159.5)@{p}/2e13;K=array({b})/1000;N=(tanh(I+K)+tanh(I-K))@{c}/100
 E=lambda x:x[192:232,80:240].reshape(40,4,40,3).mean((0,2))@{w}""",
    )
    src = src.replace("return r,g,b,(", "return x.T,r,g,b,(")
    src = src.replace("r,g,b,l=yield from V(0);", "I,r,g,b,l=yield from V(0);")
    src = src.replace("u,g,r,v=yield from V(i+1)", "K,u,g,r,v=yield from V(i+1)")
    src = src.replace(
        "    p,a=O(G(v[j]));",
        f"""    J=j if C is None else abs(E(C/median(C,(0,1)))-E(I)-{a}[j]).argmin()
    p,a=O(G(v[j]));""",
        1,
    )
    return src.replace("P(v+90*j-135-75j", "P(v+90*J+N-135-75j")


def make():
    raw = source(json.loads((HERE / "weights.json").read_text()))
    table = dict(zip(release.NAMES, release.MAPPING, strict=True))
    if set(table.values()) & set("CEHIJKN"):
        raise ValueError("Name conflict")
    plain = re.sub(
        r"(?<!\.)\b[a-zA-Z]\b", lambda m: table.get(m[0], m[0]), raw.strip()
    ).encode()
    plain = b"\n".join(
        b"\t" * (len(line) - len(line.lstrip())) + line.lstrip()
        for line in plain.splitlines()
    )
    data = zopfli.zlib.compress(plain, numiterations=3)[2:-4]
    code = release.standalone(data)
    compile(code, "motion/entry.py", "exec")
    return {"readable.py": raw.encode(), "compact.py": plain, "entry.py": code}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    for name, code in make().items():
        target = HERE / name
        if parser.parse_args().write:
            target.write_bytes(code)
        if code != target.read_bytes():
            raise ValueError(f"Rebuild mismatch {name}")
        print(name, len(code))
