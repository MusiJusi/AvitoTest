"""Download pinned public Qwen files. No dataset or model code is loaded here."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .fetch_encoders import CHUNK, check, download

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
ROOT = Path("artifacts/qwen4b")
WEIGHTS = [
    (3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
    (3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
    (99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
]


def fetch():
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = ("config.json", "generation_config.json", "tokenizer_config.json",
                 "tokenizer.json", "model.safetensors.index.json", "LICENSE")
        list(pool.map(lambda name: download(BASE + name, ROOT / name), files))
        check(ROOT / "tokenizer.json", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4")
        for idx, (size, digest) in enumerate(WEIGHTS, 1):
            name = f"model-{idx:05d}-of-00003.safetensors"
            target = ROOT / name
            if target.is_file() and target.stat().st_size == size:
                check(target, digest)
                continue
            parts = []
            for start in range(0, size, CHUNK):
                path = ROOT / f"{idx}-{start}.part"
                parts.append((path, pool.submit(download, BASE + name, path,
                                                start, min(start + CHUNK, size) - 1)))
            with target.with_suffix(".tmp").open("wb") as stream:
                for i, (path, job) in enumerate(parts, 1):
                    job.result()
                    stream.write(path.read_bytes())
                    if i % 32 == 0:
                        print(name, i, "/", len(parts), flush=True)
            check(target.with_suffix(".tmp"), digest)
            target.with_suffix(".tmp").replace(target)
            for path, _ in parts:
                path.unlink()
            print(name, "verified", flush=True)


if __name__ == "__main__":
    fetch()
