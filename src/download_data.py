"""Download the MIT-BIH Arrhythmia Database from PhysioNet into a local folder.

    python src/download_data.py --out data/mitdb

The script fetches the three files of every record (header .hea, signal .dat and
annotation .atr) from https://physionet.org/files/mitdb/1.0.0/ so that the
experiment needs no extra dependency beyond the Python standard library.  Files
already present and non-empty are skipped, so the script can be re-run safely.
The full download is about 88 MB.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import urllib.request

BASE = "https://physionet.org/files/mitdb/1.0.0/"

# official RECORDS file of the database (48 records)
RECORDS = (
    "100 101 102 103 104 105 106 107 108 109 111 112 113 114 115 116 117 118 119 "
    "121 122 123 124 200 201 202 203 205 207 208 209 210 212 213 214 215 217 219 "
    "220 221 222 223 228 230 231 232 233 234"
).split()
EXT = ("hea", "dat", "atr")


def fetch(fn: str, out_dir: str) -> tuple:
    dst = os.path.join(out_dir, fn)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return fn, 0
    for _ in range(3):
        try:
            with urllib.request.urlopen(BASE + fn, timeout=60) as resp:
                data = resp.read()
            with open(dst, "wb") as fh:
                fh.write(data)
            return fn, len(data)
        except Exception as exc:                      # retry three times
            last = str(exc)
    return fn, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mitdb")
    ap.add_argument("--records", nargs="*", default=RECORDS)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = [f"{r}.{e}" for r in args.records for e in EXT]
    bad = []
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for fn, n in pool.map(lambda fn: fetch(fn, args.out), jobs):
            if n < 0:
                bad.append(fn)
    print(f"downloaded/skipped {len(jobs) - len(bad)} of {len(jobs)} files "
          f"into {args.out}")
    if bad:
        raise SystemExit(f"failed: {bad}")


if __name__ == "__main__":
    main()
