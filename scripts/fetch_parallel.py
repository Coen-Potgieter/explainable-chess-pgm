"""Download a large file with parallel HTTP range requests and write it to stdout in order.

database.lichess.org throttles a single long connection (about 135 KB/s observed on
2026-12-23) but serves parallel range requests at 1.5-2 MB/s each. Chunks go to a temporary
directory, are streamed to stdout in order and deleted, so disk use stays at about
(workers + ahead) x chunk size.

Usage:
    python scripts/fetch_parallel.py URL [--workers 8] | zstd -dc | ...
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def size_of(url: str) -> int:
    out = subprocess.run(["curl", "-sI", url], capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            return int(line.split(":")[1])
    raise RuntimeError("no content-length")


def fetch(url: str, start: int, end: int, path: Path, tries: int = 50) -> Path:
    """Fetch bytes start..end into path. Connections that stall (< 20 KB/s for 30 s) are dropped
    and the rest of the range is requested again; partial data is kept."""
    want = end - start + 1
    part = path.with_suffix(".part")
    with open(path, "wb"):
        pass
    for k in range(tries):
        have = path.stat().st_size
        if have == want:
            return path
        r = subprocess.run(["curl", "-s", "--fail", "--speed-limit", "20000", "--speed-time", "30",
                            "-r", f"{start + have}-{end}", "-o", str(part), url])
        if part.exists():
            with open(path, "ab") as f, open(part, "rb") as g:
                f.write(g.read())
            part.unlink()
        if r.returncode not in (0, 28, 18, 56):
            time.sleep(min(60, 2 ** min(k, 6)))
    if path.stat().st_size == want:
        return path
    raise RuntimeError(f"chunk {start}-{end} failed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--ahead", type=int, default=8, help="extra chunks queued beyond the workers")
    ap.add_argument("--tmp", default="data/v3/chunks")
    args = ap.parse_args()
    total = size_of(args.url)
    cs = args.chunk_mb * 2**20
    ranges = [(s, min(s + cs, total) - 1) for s in range(0, total, cs)]
    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=args.tmp))
    out = sys.stdout.buffer
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {}
        nxt = 0

        def submit_until(limit: int) -> None:
            nonlocal nxt
            while nxt < len(ranges) and nxt < limit:
                s, e = ranges[nxt]
                futs[nxt] = pool.submit(fetch, args.url, s, e, tmp / f"{nxt:06d}")
                nxt += 1

        for i in range(len(ranges)):
            submit_until(i + args.workers + args.ahead)
            path = futs.pop(i).result()
            with open(path, "rb") as f:
                while True:
                    buf = f.read(1 << 20)
                    if not buf:
                        break
                    out.write(buf)
            path.unlink()
            if i % 10 == 0:
                done = ranges[i][1] + 1
                el = time.time() - t0
                print(f"fetch: {done / 2**30:.1f}/{total / 2**30:.1f} GiB, {done / el / 2**20:.1f} MiB/s",
                      file=sys.stderr, flush=True)
    out.flush()
    tmp.rmdir()


if __name__ == "__main__":
    main()
