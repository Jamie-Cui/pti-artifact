"""Stage the four pinned Qwen files for Day 1b using only the standard library."""

import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

REPO = "Qwen/Qwen3.5-0.8B"
REVISION = "2b48083dfa97c3cbf0220cf1a5e6cffe0a511157"
BASE = f"https://huggingface.co/{REPO}"
SHARD = "model.safetensors-00001-of-00001.safetensors"
LFS = {
    "tokenizer.json": (12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
    SHARD: (1746942600, "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"),
}
SMALL = ("config.json", "tokenizer_config.json")
LIMIT = 14_000_000_000
RESERVE = 16 * 1024**2
METADATA_MAX = 1024**2


@dataclass(frozen=True)
class Pin:
    size: int
    sha256: str


def check_url(url):
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (parts.scheme != "https" or parts.port not in (None, 443)
            or parts.username is not None or parts.password is not None
            or not (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))):
        raise ValueError("Expected an HTTPS Hugging Face endpoint")


class HFRedirect(HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def transfer(url, consume):
    check_url(url)
    proxy = os.environ.get("DAY1B_HTTPS_PROXY") or os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    for route in (None, proxy) if proxy else (None,):
        opener = build_opener(ProxyHandler({"https": route} if route else {}), HFRedirect())
        try:
            request = Request(url, headers={"Accept-Encoding": "identity"})
            with opener.open(request, timeout=60) as response:
                if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Expected an uncompressed HTTP 200 response")
                return consume(response)
        except (URLError, TimeoutError, ConnectionError):
            continue
    raise RuntimeError("Hugging Face request failed on available routes") from None


def read_bounded(stream):
    data = stream.read(METADATA_MAX + 1)
    if len(data) > METADATA_MAX:
        raise ValueError("Hugging Face metadata exceeds size limit")
    return data


def git_blob_pin(data, entry):
    size, oid = entry["size"], entry["oid"]
    git_header = f"blob {len(data)}\0".encode("ascii")
    if (not isinstance(size, int) or not 0 < size <= METADATA_MAX
            or not re.fullmatch(r"[0-9a-f]{40}", oid)
            or len(data) != size or hashlib.sha1(git_header + data).hexdigest() != oid):
        raise ValueError("Ordinary Git blob failed pinned tree verification")
    return Pin(size, hashlib.sha256(data).hexdigest())


def manifest():
    # HF exposes SHA-256 for LFS, and Git blob IDs for ordinary files. Derive
    # the latter SHA-256 pins from /raw bytes checked against the immutable tree.
    tree_url = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}"
    tree = json.loads(transfer(tree_url, read_bounded))
    entries = {item["path"]: item for item in tree if item["type"] == "file"}
    pins = {}
    for name in SMALL:
        entry = entries[name]
        if "lfs" in entry:
            raise ValueError(f"Unexpected LFS entry for {name}")
        raw = transfer(f"{BASE}/raw/{REVISION}/{name}", read_bounded)
        pins[name] = git_blob_pin(raw, entry)
    for name, (size, oid) in LFS.items():
        entry = entries[name]
        if (entry["size"], entry["lfs"]["size"], entry["lfs"]["oid"]) != (size, size, oid):
            raise ValueError(f"Pinned LFS metadata mismatch for {name}")
        pins[name] = Pin(size, oid)
    return pins


def verify_stream(source, pin, output=None):
    digest = hashlib.sha256()
    count = 0
    while True:
        data = source.read(1024**2)
        if not data:
            break
        count += len(data)
        if count > pin.size:
            raise ValueError("Object exceeds pinned byte size")
        digest.update(data)
        if output is not None:
            output.write(data)
    if count != pin.size or digest.hexdigest() != pin.sha256:
        raise ValueError("Object failed pinned size or SHA-256 verification")


def usage(root):
    # Count only the selected staging directory, without following symbolic links.
    total = 0
    for path in root.rglob("*"):
        info = path.lstat()
        total += max(info.st_size, getattr(info, "st_blocks", 0) * 512)
    return total


def check_capacity(used, pending):
    if used + pending + RESERVE > LIMIT:
        raise RuntimeError("Staging would exceed the 14 GB experiment budget")


def stage(out):
    import fcntl

    if out.is_symlink() or out.parent.is_symlink():
        raise ValueError("Expected a real staging directory")
    out.mkdir(parents=True, exist_ok=True)
    root = out
    # Lock the existing experiment directory during this script's quota check
    # and publication. Concurrent writers outside this script need coordination.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        before = usage(root)
        check_capacity(before, 0)
        pins = manifest()
        pending = {}
        for name, pin in pins.items():
            print(f"{name}\t{pin.size}\t{pin.sha256}", flush=True)
            path = out / name
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Unexpected cache object: {name}")
            if path.exists():
                with path.open("rb") as stream:
                    verify_stream(stream, pin)
            else:
                pending[name] = pin
        check_capacity(before, sum(pin.size for pin in pending.values()))
        for name, pin in pending.items():
            check_capacity(usage(root), pin.size)
            if pin.size > os.statvfs(out).f_bavail * os.statvfs(out).f_frsize:
                raise RuntimeError("Insufficient filesystem space for pinned object")

            def consume(response):
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != pin.size:
                    raise ValueError(f"Unexpected Content-Length for {name}")
                with tempfile.NamedTemporaryFile(dir=out, prefix=".day1b-", delete=False) as file:
                    temp = Path(file.name)
                    try:
                        verify_stream(response, pin, file)
                        file.flush()
                        os.fsync(file.fileno())
                        temp.replace(out / name)
                    finally:
                        temp.unlink(missing_ok=True)

            transfer(f"{BASE}/resolve/{REVISION}/{name}", consume)
            print(f"Verified {name}", flush=True)
        after = usage(root)
        if after > LIMIT:
            raise RuntimeError("Experiment directory now exceeds the 14 GB budget")
        print(f"{out} ({before} -> {after} bytes)")
    finally:
        os.close(fd)


def selftest():
    payload = b"{}\n"
    oid = hashlib.sha1(b"blob 3\0" + payload).hexdigest()
    pin = git_blob_pin(payload, {"oid": oid, "size": 3})
    verify_stream(io.BytesIO(payload), pin)
    check_capacity(LIMIT - RESERVE, 0)
    check_url("https://cas-bridge.xethub.hf.co/file")
    check_url("https://cdn.huggingface.co/file")
    for test in (
        lambda: verify_stream(io.BytesIO(b"{ }"), pin),
        lambda: verify_stream(io.BytesIO(payload * 2), pin),
        lambda: git_blob_pin(payload, {"oid": "0" * 40, "size": 3}),
        lambda: check_url("https://hf.co.example.org/file"),
        lambda: check_url("https://hf.co@127.0.0.1/file"),
        lambda: check_url("http://huggingface.co/file"),
        lambda: check_capacity(LIMIT - RESERVE, 1),
    ):
        try:
            test()
        except (ValueError, RuntimeError):
            continue
        raise AssertionError("Expected staging validation to fail")
    print("Staging self-test passed (offline)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--out", type=Path, help="directory to receive pinned model files")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.out is not None:
        stage(args.out)
    else:
        parser.error("supply --out DIRECTORY or --selftest")
