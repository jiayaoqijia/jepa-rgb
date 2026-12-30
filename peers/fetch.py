"""Fetch the named public implementations into external/, checking code provenance.

Run from the repository root with .venv/bin/python peers/fetch.py. No policy is executed here.
Cached copies of the two posts, if available, can be supplied offline.
"""

import argparse, base64, hashlib, html, io, lzma, re, subprocess, tempfile, zipfile
from pathlib import Path
from urllib.request import urlopen, Request

EXT = Path(__file__).resolve().parents[1] / "external"
REPOS = {
    "myjepa": ("HaochenZhao/myjepa", "e95d4ab2b841a7b1eec80c48d42be0c1657407fc"),
    "5kb-robot": ("ziangit/5kb-robot", "399c40902f9535fe8506730e3f0efdbcb32bf3bb"),
    "intact-zero-hl": (
        "copula-lab/intact-zero-hl",
        "6163712ea9c57bcf71b48c3b0063f58a51e15a58",
    ),
    "copula-new": (
        "copula-lab/intact-zero-hl",
        "6d3aab1c63415b4f43f90dcffc9310c2437832cb",
    ),
    "code-to-jepa-without-nn": (
        "CoreSheep/code-to-jepa-without-nn",
        "a04f0f09d80d6582e5739b97fea94de06033c051",
    ),
    "lab-sim": (
        "ZhiyaoWen999/intact-zero-5kb",
        "4a611fdd5a1fe1f1a2d8d29bc0f31a300db659f5",
    ),
    "code2jepa": ("LinghaoChan/code2jepa", "fafabb14dea6f3e115ccf520ff78235f52577b4a"),
}
GAO = "8d125687823fb99efc4f3b76533c9977b80827b8f498ee585762ec192b6e55d8"
TANG_JPG = "cabe169c824effaf5db4d504fab48113deda64c04d7f909e6e5961ecb7b8d003"
TANG = "30a532c19f684ade7fa4c35daf10e6611bf509d29b1ed4a11a038cab75569aee"
CHENG = "f34274748530ef92f6d8e7abdb5f6574bacd31a051ed377b9242795296385972"


def validate(data, want):
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"Expected SHA-256 {want}, received {got}")
    return data


def read(path, url):
    if path:
        return path.read_bytes()
    with urlopen(
        Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40
    ) as response:
        return response.read()


def extract_cheng(data):
    raw = data.decode()
    tweets = re.findall(r'class="tweet-content[^"]*"[^>]*>(.*?)</div>', raw, flags=re.S)
    if tweets:
        raw = next(t for t in tweets if "from numpy import" in t)
        raw = html.unescape(re.sub(r"<[^>]*>", "", raw))
    text = raw
    i = text.index("from numpy import*")
    s = (
        text[i : text.index("Z(99)", i) + 5]
        .replace("http://y.top", "y.top")
        .replace("\r", "")
    )
    return validate((s + "\n").encode(), CHENG)


def extract_tang(data):
    """Group repeated glyphs on the fixed grid, in order of first occurrence."""
    import numpy as np
    from PIL import Image

    validate(data, TANG_JPG)
    image = np.array(Image.open(io.BytesIO(data)).convert("L"), float)
    a = image[321:2371, 90:3366].reshape(41, 50, 117, 28).transpose(0, 2, 1, 3)
    a -= np.median(a[:, :, :2, :], axis=(2, 3))[:, :, None, None]
    a = a[np.max(a, axis=(2, 3)) > 19].reshape(-1, 1400)
    a /= np.linalg.norm(a, axis=1)[:, None]
    sim = a @ a.T
    ids = np.full(len(a), -1)
    n = 0
    for i in range(len(a)):
        if ids[i] == -1:
            ids[(ids == -1) & (sim[i] > 0.972)] = n
            n += 1
    alphabet = "0stTYR9|NC{S-`Z+X(1!gqw?~vB@L3A=Eiey#<;pKrJ2aFG$)OIknf*^u>&Mm8zjVxdb45PQlcU%7hWHDo_}6`"
    if n != len(alphabet) or len(a) != 3063:
        raise ValueError("Unexpected glyphs")
    text = "".join(alphabet[i] for i in ids)
    return validate(lzma.decompress(base64.b85decode(text)), TANG)


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def fetch_git(name, repo, sha):
    path = EXT / name
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=EXT) as tmp:
            src = Path(tmp) / name
            src.mkdir()
            git(src, "init", "-q")
            git(src, "remote", "add", "origin", f"https://github.com/{repo}.git")
            git(src, "fetch", "--depth=1", "origin", sha)
            git(src, "checkout", "-q", "--detach", "FETCH_HEAD")
            src.rename(path)
    if git(path, "rev-parse", "HEAD") != sha:
        raise RuntimeError(f"Different revision at {path}")
    git(path, "diff", "--quiet", "HEAD", "--", "*.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for file in ("cheng", "tang", "gao"):
        parser.add_argument("--" + file, type=Path)
    parser.add_argument("--only", choices=["posts", "git", "gao"])
    args = parser.parse_args()
    EXT.mkdir(exist_ok=True)
    if args.only in (None, "git"):
        for name, (repo, sha) in REPOS.items():
            print(name, sha, flush=True)
            fetch_git(name, repo, sha)
        link = EXT / "code-to-jepa-without-nn/sim"
        if not link.exists():
            link.symlink_to("../lab-sim", target_is_directory=True)
        if git(link, "rev-parse", "HEAD") != REPOS["lab-sim"][1]:
            raise ValueError("sim revision")
    if args.only in (None, "gao"):
        d = EXT / "code-solve-jepa"
        data = validate(
            read(
                args.gao,
                "https://gaoypeng.github.io/code-solve-jepa/code-solve-jepa.zip?v=12",
            ),
            GAO,
        )
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if not d.exists():
                z.extractall(EXT)
            for name in z.namelist():
                if name.endswith(".py") and z.read(name) != (EXT / name).read_bytes():
                    raise ValueError(name)
    if args.only in (None, "posts"):
        for name, local, url, fn, sha in [
            (
                "tang",
                args.tang,
                "https://pbs.twimg.com/media/HauFWRlXIAAGQ3F.jpg?name=orig",
                extract_tang,
                TANG,
            ),
            (
                "cheng",
                args.cheng,
                "https://www.nitter.gq/cheng_zhenglin/status/2137841881212150237",
                extract_cheng,
                CHENG,
            ),
        ]:
            path = EXT / name / "policy.py"
            if local or not path.exists():
                code = fn(read(local, url))
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    path.write_bytes(code)
            print(name, len(validate(path.read_bytes(), sha)), sha)


if __name__ == "__main__":
    main()
