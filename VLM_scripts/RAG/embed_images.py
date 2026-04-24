#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import json

def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    train_dir = project_root / "psr_v2" / "cropped_images" / "train_images"
    val_dir = project_root / "psr_v2" / "cropped_images" / "validate_images"
    train_json = project_root / "data" / "json" / "cropped_images_structure_Training.json"
    val_json = project_root / "data" / "json" / "cropped_images_structure_Validation.json"
    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "images_embedings.npz"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing image dir: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Missing image dir: {val_dir}")
    if not train_json.exists():
        raise FileNotFoundError(f"Missing JSON: {train_json}")
    if not val_json.exists():
        raise FileNotFoundError(f"Missing JSON: {val_json}")

    model_name = "openai/clip-vit-base-patch32"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = CLIPProcessor.from_pretrained(model_name, use_fast=True)
    model = CLIPModel.from_pretrained(model_name).to(device)
    model.eval()

    def load_structures(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        out = {}
        for item in data:
            image_id = item.get("image_id")
            hus = item.get("handling_units", [])
            if not image_id or not hus:
                continue
            hu0 = hus[0]
            out[str(image_id)] = [int(hu0["rows"]), int(hu0["cols"]), int(hu0["layers"])]
        return out

    struct_map = {}
    struct_map.update(load_structures(train_json))
    struct_map.update(load_structures(val_json))

    image_paths = sorted(list(train_dir.glob("*.jpg")) + list(val_dir.glob("*.jpg")))
    embeddings = []
    image_ids = []
    structures = []

    for img_path in image_paths:
        image = Image.open(img_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            feats = model.get_image_features(**inputs)
        feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
        embeddings.append(feats.squeeze(0).cpu().numpy())
        image_ids.append(img_path.stem)
        structures.append(struct_map.get(img_path.stem, [-1, -1, -1]))

    if not embeddings:
        raise RuntimeError("No images found to embed.")

    emb_array = np.stack(embeddings, axis=0)
    np.savez_compressed(
        out_path,
        embeddings=emb_array,
        image_ids=np.array(image_ids),
        structures=np.array(structures, dtype=np.int32),
    )

    print(f"Saved embeddings: {out_path}")


if __name__ == "__main__":
    main()
