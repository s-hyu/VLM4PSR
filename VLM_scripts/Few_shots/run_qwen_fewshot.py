#!/usr/bin/env python3
import json
import os
import re
from pathlib import Path

from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText


PROMPT = """
You are given an image that may include a main palletized stack and small partial stacks near edges.
Focus ONLY on the largest, most central stack. Ignore any other partial or secondary stacks.

Estimate the packaging structure:
- rows: number of packages along pallet width (left-to-right).
- cols: number of packages along pallet depth (front-to-back).
- layers: vertical stacked layers.

Count by visible grid lines/edges. If not fully visible, infer the most likely integer.
Always ensure total_packages = rows * cols * layers.

Return ONLY valid JSON with integer values:
{"rows": 4, "cols": 2, "layers": 3, "total_packages": 24}
No explanations. No markdown. Only output JSON.
"""

FEWSHOT = [
    {
        "image_id": "2019-05-14_FeP_Huawei_03_crop_01",
        "rows": 2,
        "cols": 4,
        "layers": 3,
        "total_packages": 24,
    },
    {
        "image_id": "2019-05-14_FeP_S5_100_crop_01",
        "rows": 2,
        "cols": 2,
        "layers": 9,
        "total_packages": 36,
    },
    {
        "image_id": "2019-10-15_FeP_S8_307_crop_01",
        "rows": 4,
        "cols": 2,
        "layers": 2,
        "total_packages": 16,
    },
]


def _extract_json(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    image_dir = project_root / "psr_v2" / "cropped_images" / "images"
    eval_dir = project_root / "psr_v2" / "cropped_images" / "evaluate_images"
    out_path = project_root / "vlm_anno" / "fewshot_qwen_outputs.json"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image dir: {image_dir}")
    if not eval_dir.is_dir():
        raise FileNotFoundError(f"Missing eval dir: {eval_dir}")

    model_name = "Qwen/Qwen3-VL-2B-Instruct"
    os.environ["HF_HOME"] = str(project_root / ".hf_cache")
    processor = AutoProcessor.from_pretrained(model_name)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    results = []

    for img_path in sorted(eval_dir.glob("*.jpg")):
        print(f"Processing {img_path.name}")
        try:
            messages = []

            # Few-shot examples.
            for ex in FEWSHOT:
                ex_path = image_dir / f"{ex['image_id']}.jpg"
                if not ex_path.exists():
                    raise FileNotFoundError(f"Missing few-shot image: {ex_path}")
                ex_image = Image.open(ex_path).convert("RGB")
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": ex_image},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "rows": ex["rows"],
                                        "cols": ex["cols"],
                                        "layers": ex["layers"],
                                        "total_packages": ex["total_packages"],
                                    }
                                ),
                            }
                        ],
                    }
                )

            # Query image.
            image = Image.open(img_path).convert("RGB")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            )

            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)

            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=256)
            response_text = processor.decode(
                output_ids[0][inputs["input_ids"].shape[-1]:],
                skip_special_tokens=True,
            ).strip()
            json_text = _extract_json(response_text)
            anno = json.loads(json_text)

            rows = int(anno["rows"])
            cols = int(anno["cols"])
            layers = int(anno["layers"])

            results.append(
                {
                    "image_id": img_path.stem,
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
        except Exception as e:
            print(f"❌ Failed on {img_path.name}: {e}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} predictions to {out_path}")


if __name__ == "__main__":
    main()
