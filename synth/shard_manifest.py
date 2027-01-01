#!/usr/bin/env python
"""Split a JSONL manifest into N round-robin shards for parallel generation.

    python synth/shard_manifest.py --manifest .../real_manifest.jsonl --shards 8 \
        --out-dir .../shards

Writes <out-dir>/<stem>_<i>.jsonl for i in [0, N). Row order inside each shard follows
the input, so shard i holds rows i, i+N, i+2N, ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.manifest_io import read_jsonl, write_jsonl


def shard_rows(rows: List[Dict[str, Any]], shards: int) -> List[List[Dict[str, Any]]]:
    if shards <= 0:
        raise ValueError("shards must be positive")
    return [rows[i::shards] for i in range(shards)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a JSONL manifest into round-robin shards")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = read_jsonl(args.manifest)
    counts = []
    for i, part in enumerate(shard_rows(rows, args.shards)):
        write_jsonl(args.out_dir / f"{args.manifest.stem}_{i}.jsonl", part)
        counts.append(len(part))
    print(json.dumps({"manifest": str(args.manifest), "rows": len(rows), "shard_rows": counts}))


if __name__ == "__main__":
    main()
