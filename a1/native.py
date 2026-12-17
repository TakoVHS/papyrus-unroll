"""Fetch native boxes for the annotated w027 fixture, no full-volume download."""

import itertools, hashlib, concurrent.futures, urllib.request, time
from pathlib import Path
import numpy as np
from PIL import Image

root = Path("experiments/w027/cache")
base = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/0/"
manifest = Path("docs/native.sha256")


def grid():
    return np.stack(
        [np.asarray(Image.open(root / "start" / f"{k}.tif"), float) for k in "xyz"], -1
    )


def keys():
    a = grid()[..., ::-1]
    blocks = set()
    for i, j in np.ndindex(9, 19):
        q = a[i : i + 2, j : j + 2].reshape(-1, 3)
        blocks.update(
            itertools.product(
                *(
                    range(int((x - 46) // 128), int((y + 46) // 128) + 1)
                    for x, y in zip(q.min(0), q.max(0))
                )
            )
        )
    return sorted(blocks)


def name(k):
    return "n" + ("_" if k[0] == 127 else str(k[0]) + "_") + str(k[1]) + "_" + str(k[2])


def get(k):
    p = root / name(k)
    for attempt in range(4):
        try:
            b = (
                p.read_bytes()
                if p.exists()
                else urllib.request.urlopen(
                    base + "/".join(map(str, k)), timeout=55
                ).read()
            )
            if len(b) != 128**3:
                raise ValueError("Wrong chunk size")
            if not p.exists():
                p.write_bytes(b)
            return hashlib.sha256(b).hexdigest() + " " + p.name
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2)


if __name__ == "__main__":
    print(len(keys()), "chunks", flush=True)
    with concurrent.futures.ThreadPoolExecutor(14) as pool:
        record = "\n".join(pool.map(get, keys())) + "\n"
    if manifest.exists() and manifest.read_text() != record:
        raise ValueError("SHA mismatch")
    manifest.write_text(record)

