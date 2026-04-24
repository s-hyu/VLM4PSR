#!/usr/bin/env python3
import json
import shutil
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "psr_v2" / "cropped_images" / "images"

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Missing source images dir: {src_dir}")

    splits = {
        "Training": "train_images",
        "Validation": "validate_images",
        "Evaluation": "evaluate_images",
    }

    for split, out_dirname in splits.items():
        json_path = project_root / f"cropped_images_structure_{split}.json"
        if not json_path.exists():
            raise FileNotFoundError(f"Missing JSON: {json_path}")

        dst_dir = project_root / "psr_v2" / "cropped_images" / out_dirname
        dst_dir.mkdir(parents=True, exist_ok=True)

        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        missing = []
        copied = 0
        for item in data:
            image_id = item.get("image_id")
            if not image_id:
                continue
            src = src_dir / f"{image_id}.jpg"
            dst = dst_dir / f"{image_id}.jpg"
            if not src.exists():
                missing.append(str(src))
                continue
            shutil.copy2(src, dst)
            copied += 1

        print(f"{split}: copied {copied} -> {dst_dir}")
        if missing:
            print(f"{split}: missing files:")
            for p in missing:
                print(p)


if __name__ == "__main__":
    main()
