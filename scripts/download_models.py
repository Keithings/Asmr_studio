"""Fetch revision-pinned inference assets, resume by range, verify upstream hashes."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1] / "models"
MODELS = {
    "vox": ("openbmb/VoxCPM2", "7936080b41163874f38610f46f438e2c0757f9fd"),
    "nvv": ("NVVSpeech-Challenge/NVVSpeech-Challenge-Track2-Baseline", "daab4a19ddb6f7241b8e536b110b516bb90fff7e"),
    "fish": ("fishaudio/s2-pro", "1de9996b6be38b745688de084d87a5633f714e4e"),
}
CHUNK = 16 * 1024 * 1024


def fetch_part(url, target, start, end, total, direct):
    if target.exists() and target.stat().st_size == end - start + 1:
        return
    for attempt in range(10):
        try:
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with requests.Session() as session:
                session.trust_env = not direct
                response = session.get(url, params={"part": f"{start}-{time.time_ns()}"}, headers=headers,
                                       timeout=(20, 50), stream=True)
            with response:
                response.raise_for_status()
                if response.status_code == 206:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise IOError("Range mismatch")
                elif not (response.status_code == 200 and start == 0 and end + 1 == total):
                    raise IOError("Server ignored byte range")
                temp = target.with_suffix(".writing")
                with temp.open("wb") as out:
                    for block in response.iter_content(512 * 1024):
                        out.write(block)
                if temp.stat().st_size != end - start + 1:
                    raise IOError("Incomplete response")
                temp.replace(target)
                return
        except (OSError, requests.RequestException) as exc:
            if attempt == 9:
                raise
            print(f"Retry {target.name}: {type(exc).__name__}", flush=True)
            time.sleep(min(attempt + 1, 5))


def verify(path, item):
    size = item["size"]
    if not path.is_file() or path.stat().st_size != size:
        return False
    if "lfs" in item:
        digest, expected = hashlib.sha256(), item["lfs"]["sha256"]
    else:
        digest, expected = hashlib.sha1(f"blob {size}\0".encode()), item["blobId"]
    with path.open("rb") as src:
        while block := src.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest() == expected


def download(key, workers, endpoint, direct):
    repo, revision = MODELS[key]
    folder = ROOT / key
    folder.mkdir(parents=True, exist_ok=True)
    api = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                       params={"blobs": "true"}, timeout=45)
    api.raise_for_status()
    metadata = api.json()
    assert metadata["sha"] == revision
    selected = [r for r in metadata["siblings"] if not r["rfilename"].endswith((".png", ".gitattributes"))]
    for item in selected:
        name, size = item["rfilename"], item["size"]
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if verify(dest, item):
            continue
        if name == "audiovae.pth":
            other = ROOT / ("vox" if key == "nvv" else "nvv") / name
            if verify(other, item) and not dest.exists():
                os.link(other, dest)
                continue
        chunks = folder / ".parts" / name
        chunks.mkdir(parents=True, exist_ok=True)
        parts = []
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            jobs = []
            for offset in range(0, size, CHUNK):
                part = chunks / f"{offset:014d}.part"
                parts.append(part)
                jobs.append(pool.submit(fetch_part, f"{endpoint}/{repo}/resolve/{revision}/{name}",
                                        part, offset, min(offset + CHUNK, size) - 1, size, direct))
            for count, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                job.result()
                if count % 32 == 0:
                    print(f"{key}/{name}: {count}/{len(jobs)} chunks", flush=True)
        temp = dest.with_name(dest.name + ".incomplete")
        with temp.open("wb") as out:
            for part in parts:
                with part.open("rb") as src:
                    while block := src.read(1024 * 1024):
                        out.write(block)
        if not verify(temp, item):
            raise IOError(f"Checksum mismatch for {dest}")
        temp.replace(dest)
        for part in parts:
            part.unlink()
        chunks.rmdir()
        print(f"Verified {key}/{name} ({size:,} bytes)", flush=True)
    (folder / "source.json").write_text(json.dumps({"repo": repo, "revision": revision, "files": selected},
                                                  indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    for model_key in args.models:
        download(model_key, args.workers, args.endpoint.rstrip("/"), args.direct)
