from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def bbox_center(bbox: List[float]) -> Tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2, y + h / 2


def bbox_method(coco_path: str) -> List[Dict[str, Any]]:
    """
    Dependency-light GT extraction (no cv2) based on bbox heuristics:
    - requires 2 side boxes and >=1 package box (unit/tray)
    - layers ~ side_height / package_height
    - rows/cols inferred by splitting packages to nearest side and dividing by layers
    """
    import numpy as np

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img.get("file_name", img["id"]) for img in coco.get("images", [])}
    anns_by_image: Dict[str, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    results: List[Dict[str, Any]] = []
    for image_id, anns in anns_by_image.items():
        sides = [a for a in anns if a.get("category_id") == "side"]
        packages = [a for a in anns if a.get("category_id") in ("unit", "tray")]

        if len(sides) != 2 or len(packages) == 0:
            continue

        side_centers = [bbox_center(s["bbox"]) for s in sides]
        side_packages: List[List[Dict[str, Any]]] = [[], []]
        for p in packages:
            cx, _ = bbox_center(p["bbox"])
            idx = 0 if abs(cx - side_centers[0][0]) < abs(cx - side_centers[1][0]) else 1
            side_packages[idx].append(p)

        pkg_h = float(np.mean([p["bbox"][3] for p in packages]))
        side_h = float(np.mean([s["bbox"][3] for s in sides]))
        if pkg_h <= 0:
            continue

        layers_raw = side_h / pkg_h + 0.6
        layers = int(round(layers_raw))
        if layers <= 0:
            continue

        rows = int(round(len(side_packages[0]) / layers_raw))
        cols = int(round(len(side_packages[1]) / layers_raw))

        if cols > 2:
            rows += cols - 2
            cols = 2

        if rows <= 0 or cols <= 0:
            continue

        results.append(
            {
                "image_id": images.get(image_id, image_id),
                "handling_units": [
                    {
                        "rows": rows,
                        "cols": cols,
                        "layers": layers,
                        "total_packages": rows * cols * layers,
                    }
                ],
            }
        )

    return results


def mask_method(coco_path: str) -> List[Dict[str, Any]]:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    psr_pkg_root = os.path.join(repo_root, "psr_data-master")
    if psr_pkg_root not in sys.path:
        sys.path.insert(0, psr_pkg_root)

    from psr_data.coco_data.psr_data_coco import PSRDataCOCO
    from psr_data.models.psr_annotation import ImagePackagingStructureAnnotations

    coco = PSRDataCOCO(coco_path)
    results: List[Dict[str, Any]] = []

    for image_id in coco.get_image_ids():
        seg_regions = coco.get_image_annotations_as_segmentation_regions(
            image_id=image_id,
            relative_coordinates=True,
        )
        image_annos = ImagePackagingStructureAnnotations.from_segmentation_regions(seg_regions)

        hu_list: List[Dict[str, Any]] = []
        for hu_anno in image_annos.handling_units:
            width_a, width_b, package_layers = hu_anno.get_total_package_number()
            r = int(round(width_a))
            c = int(round(width_b))
            l = int(round(package_layers))
            hu_list.append(
                {
                    "rows": r,
                    "cols": c,
                    "layers": l,
                    "total_packages": r * c * l,
                }
            )

        results.append({"image_id": image_id, "handling_units": hu_list})

    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="COCO-style annotation json (cropped_images)")
    ap.add_argument("--out", required=True, help="Output structure json")
    ap.add_argument(
        "--method",
        choices=("bbox", "mask"),
        default="bbox",
        help="bbox: no cv2, heuristic; mask: uses psr_data (requires opencv-python/pycocotools)",
    )
    args = ap.parse_args()

    failures: List[Dict[str, Any]] = []

    try:
        if args.method == "bbox":
            results = bbox_method(args.coco)
        else:
            results = mask_method(args.coco)
    except Exception as e:
        raise RuntimeError(str(e)) from e

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Wrote {out_path} ({len(results)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
