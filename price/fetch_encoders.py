"""Download only public model artifacts, with resumable chunks and pinned weight hashes."""
import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

MODELS = {
    "modern": ("deepvk/RuModernBERT-base", "797f7ff2a4c6e873525e7c3f0a2afb5746bd226f",
               "model.safetensors", 598635032, "3d219e3777862dbe138159400dc2088428fc8bd2171bbbc3d0b533f729c639ad",
               ["config.json", "tokenizer.json", "special_tokens_map.json", "tokenizer_config.json"]),
    "large": ("ai-forever/ruRoberta-large", "5192d064ca6ac67c14c40e017ce41612e010f05f",
              "pytorch_model.bin", 1421754926, "291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d",
              ["config.json", "vocab.json", "merges.txt"]),
}
ROOT = Path("artifacts/encoders")
CHUNK = 8 * 2**20


def check(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {path}")


def download(url, path, start=None, end=None):
    if path.exists() and (start is None or path.stat().st_size == end-start+1):
        return
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(12):
        try:
            with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60) as response:
                response.raise_for_status()
                if start is not None and not response.headers.get("content-range", "").startswith(f"bytes {start}-{end}/"):
                    raise ValueError("Unexpected range response")
                body = response.read()
                if not body or (start is not None and len(body) != end-start+1):
                    raise ValueError("Incomplete response")
                path.write_bytes(body)
                return
        except (ValueError, httpx.HTTPError) as err:
            print(path.name, type(err).__name__, str(err).split(" for url")[0][:100], flush=True)
            time.sleep(min(10, attempt+1))
    raise RuntimeError(f"Could not download {path}")


def fetch(key):
    repo, rev, filename, size, digest, extra = MODELS[key]
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    directory = ROOT / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    with ThreadPoolExecutor(max_workers=4) as pool:
        other = [pool.submit(download, base + name, directory / name) for name in extra]
        if not target.is_file() or target.stat().st_size != size:
            parts = []
            for start in range(0, size, CHUNK):
                path = directory / f"{start}.part"
                parts.append((path, pool.submit(download, base + filename, path,
                                                start, min(start+CHUNK, size)-1)))
            for i, (_, task) in enumerate(parts):
                task.result()
                if i % 8 == 0:
                    print(key, i+1, "/", len(parts), flush=True)
            with target.open("wb") as stream:
                for path, _ in parts:
                    stream.write(path.read_bytes())
            check(target, digest)
            for path, _ in parts:
                path.unlink()
        for task in other:
            task.result()
    check(target, digest)
    print(key, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=MODELS)
    fetch(parser.parse_args().encoder)
