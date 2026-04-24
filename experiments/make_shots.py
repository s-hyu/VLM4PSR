from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.schema import normalize_image_id


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="data/json/cropped_images_structure_Training.json")
    ap.add_argument("--image-dir", required=True, help="psr_v2/cropped_images/images")
    ap.add_argument("--k", type=int, required=True, help="number of exemplars")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output shots json")
    args = ap.parse_args()

    with open(args.gt, "r", encoding="utf-8") as f:
        gt = json.load(f)
    if not isinstance(gt, list):
        raise ValueError("GT must be a list.")

    rng = random.Random(args.seed)
    rng.shuffle(gt)

    shots: List[Dict[str, Any]] = []
    for item in gt:
        if not isinstance(item, dict):
            continue
        image_id = item.get("image_id")
        if not image_id:
            continue
        image_id_norm = normalize_image_id(image_id)
        image_path = os.path.join(args.image_dir, f"{image_id_norm}.jpg")
        if not os.path.exists(image_path):
            continue

        hus = item.get("handling_units") or []
        if not hus:
            continue
        hu0 = hus[0]
        label = {
            "rows": int(hu0["rows"]),
            "cols": int(hu0["cols"]),
            "layers": int(hu0["layers"]),
            "total_packages": int(hu0["total_packages"]),
        }

        shots.append({"image_path": image_path, "label": label})
        if len(shots) >= args.k:
            break

    if len(shots) < args.k:
        raise RuntimeError(f"Only found {len(shots)} usable exemplars (requested {args.k}).")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "k": args.k,
                "seed": args.seed,
                "gt": args.gt,
                "image_dir": args.image_dir,
                "shots": shots,
            },
            f,
            indent=2,
        )
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
