#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


LEFT_PROMPT = """
You are given the LEFT half of a palletized transport unit image.
Treat it as a SIDE view.

Estimate:
- cols: number of packages along pallet depth (front-to-back).
- layers: number of vertical stacked layers.

Return ONLY a valid JSON object with keys:
- cols (int)
- layers (int)

No explanations. No markdown. Only JSON.
"""

RIGHT_PROMPT = """
You are given the RIGHT half of a palletized transport unit image.
Treat it as a FRONT view.

Estimate:
- rows: number of packages along pallet width (left-to-right).
- layers: number of vertical stacked layers.

Return ONLY a valid JSON object with keys:
- rows (int)
- layers (int)

No explanations. No markdown. Only JSON.
"""


def extract_json(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def infer_one(
    processor: AutoProcessor,
    model: AutoModelForImageTextToText,
    img_path: Path,
    prompt: str,
) -> Dict[str, Any]:
    image = Image.open(img_path).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=256)
    response_text = processor.decode(
        outputs[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    ).strip()

    json_text = extract_json(response_text)
    return json.loads(json_text)


def merge_one(
    base_id: str,
    left: Optional[Dict[str, Any]],
    right: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    rows = right.get("rows") if right else None
    cols = left.get("cols") if left else None
    layers_left = left.get("layers") if left else None
    layers_right = right.get("layers") if right else None

    if layers_left is not None and layers_right is not None:
        layers = int(round((layers_left + layers_right) / 2))
        layers_ok = abs(layers_left - layers_right) <= 1
        layers_diff = abs(layers_left - layers_right)
    elif layers_left is not None:
        layers = layers_left
        layers_ok = True
        layers_diff = None
    elif layers_right is not None:
        layers = layers_right
        layers_ok = True
        layers_diff = None
    else:
        layers = None
        layers_ok = False
        layers_diff = None

    if rows is not None and cols is not None and layers is not None:
        total_packages = int(rows) * int(cols) * int(layers)
        valid = True
    else:
        total_packages = None
        valid = False

    return {
        "image_id": f"{base_id}.jpg",
        "handling_units": [
            {
                "rows": rows,
                "cols": cols,
                "layers": layers,
                "total_packages": total_packages,
            }
        ],
    }


def main() -> None:
    script_dir = Path(__file__).resolve()
    project_root = script_dir.parents[1]

    os.environ["HF_HOME"] = str(project_root / ".hf_cache")

    image_dir = project_root / "psr_v2" / "cropped_images" / "halves"
    out_dir = project_root / "vlm_anno"
    out_dir.mkdir(parents=True, exist_ok=True)

    intermediate_path = out_dir / "qwen3_halves_outputs.json"
    merged_path = out_dir / "qwen3_merged_outputs.json"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing halves dir: {image_dir}")

    model_name = "Qwen/Qwen3-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(model_name)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    results = []
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    failures = 0
    processed = 0

    for img_path in sorted(image_dir.glob("*.jpg")):
        name = img_path.stem
        if name.endswith("_left"):
            base_id = name[:-5]
            view = "left"
            prompt = LEFT_PROMPT
        elif name.endswith("_right"):
            base_id = name[:-6]
            view = "right"
            prompt = RIGHT_PROMPT
        else:
            continue

        # print(f"Processing {img_path.name}")

        try:
            anno = infer_one(processor, model, img_path, prompt)
            result = {
                "image_id": img_path.name,
                "base_id": base_id,
                "view": view,
                "prediction": anno,
            }
            results.append(result)
            grouped.setdefault(base_id, {})[view] = anno
            processed += 1
            if processed % 50 == 0:
                print(f"Progress: processed {processed} images")
        except Exception as e:
            failures += 1
            print(f"Failed on {img_path.name}: {e}")

    with intermediate_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} predictions to {intermediate_path}")

    merged = []
    for base_id, views in grouped.items():
        merged.append(merge_one(base_id, views.get("left"), views.get("right")))

    with merged_path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    print(f"Saved {len(merged)} merged results to {merged_path}")
    if failures:
        print(f"Failures: {failures}")


if __name__ == "__main__":
    main()
