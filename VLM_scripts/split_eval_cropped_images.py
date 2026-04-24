#!/usr/bin/env python3
import json
from pathlib import Path

import cv2


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    json_path = project_root / "data" / "json" / "cropped_images_structure_Evaluation.json"
    src_dir = project_root / "psr_v2" / "cropped_images" / "images"
    dst_dir = project_root / "psr_v2" / "cropped_images" / "halves"
    preview_dir = project_root / "psr_v2" / "cropped_images" / "halves_preview"

    if not json_path.exists():
        raise FileNotFoundError(f"Missing JSON: {json_path}")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source dir: {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    missing = []
    written = 0
    for item in data:
        image_id = item.get("image_id")
        if not image_id:
            continue

        src_path = src_dir / f"{image_id}.jpg"
        if not src_path.exists():
            missing.append(str(src_path))
            continue

        img = cv2.imread(str(src_path))
        if img is None:
            missing.append(str(src_path))
            continue

        height, width = img.shape[:2]
        mid = width // 2

        left = img[:, :mid]
        right = img[:, mid:]

        left_path = dst_dir / f"{image_id}_left.jpg"
        right_path = dst_dir / f"{image_id}_right.jpg"

        cv2.imwrite(str(left_path), left)
        cv2.imwrite(str(right_path), right)

        preview = img.copy()
        cv2.line(preview, (mid, 0), (mid, height), (0, 0, 255), 3)
        cv2.imwrite(str(preview_dir / f"{image_id}_split.jpg"), preview)

        written += 2

    print(f"written: {written}")
    if missing:
        print("missing files:")
        for p in missing:
            print(p)


if __name__ == "__main__":
    main()
