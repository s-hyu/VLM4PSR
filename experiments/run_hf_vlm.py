from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def extract_json_object(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_shots(path: Optional[str]) -> List[Dict[str, Any]]:
    if not path:
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    shots = data.get("shots") if isinstance(data, dict) else data
    if not isinstance(shots, list):
        raise ValueError("Shots must be a list or a dict with key 'shots'.")
    out: List[Dict[str, Any]] = []
    for s in shots:
        if not isinstance(s, dict):
            continue
        if "image_path" not in s or "label" not in s:
            continue
        out.append(s)
    return out


def normalize_image_id(image_id: str) -> str:
    image_id = str(image_id)
    image_id = os.path.basename(image_id)
    image_id = re.sub(r"\.(jpg|jpeg|png|webp)$", "", image_id, flags=re.IGNORECASE)
    return image_id


def load_image_paths(
    image_dir: Path,
    glob_pattern: str,
    gt_list: Optional[str],
) -> Tuple[List[Path], List[str]]:
    """
    Returns (image_paths, missing_image_ids).
    If gt_list is provided, only run those images (cropped-only).
    """
    if not gt_list:
        image_paths = sorted(image_dir.glob(glob_pattern))
        return image_paths, []

    with open(gt_list, "r", encoding="utf-8") as f:
        gt = json.load(f)
    if not isinstance(gt, list):
        raise ValueError("--gt-list must be a list JSON (cropped_images_structure_*.json).")

    image_paths: List[Path] = []
    missing: List[str] = []
    for item in gt:
        if not isinstance(item, dict) or "image_id" not in item:
            continue
        image_id = normalize_image_id(item["image_id"])
        p = image_dir / f"{image_id}.jpg"
        if p.exists():
            image_paths.append(p)
        else:
            missing.append(image_id)

    return image_paths, missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local checkpoint path")
    ap.add_argument("--image-dir", required=True, help="Directory with cropped images (.jpg)")
    ap.add_argument("--prompt-file", required=True, help="Prompt txt file")
    ap.add_argument("--shots", default=None, help="Optional few-shot exemplars JSON from make_shots.py")
    ap.add_argument("--glob", default="*.jpg", help="Image glob within image-dir")
    ap.add_argument(
        "--gt-list",
        default=None,
        help="Optional GT structure JSON; if set, only run images from this list (e.g. data/json/cropped_images_structure_Validation.json).",
    )
    ap.add_argument("--out", required=True, help="Output predictions JSON")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    ap.add_argument(
        "--device-map",
        default=None,
        help="Optional HF device_map, e.g. auto. Recommended for large models; implies accelerate.",
    )
    ap.add_argument("--load-in-8bit", action="store_true", help="Load model in 8-bit (bitsandbytes).")
    ap.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit (bitsandbytes).")
    ap.add_argument(
        "--dtype",
        default=None,
        choices=("auto", "float16", "bfloat16", "float32"),
        help="Force dtype (default: auto based on CUDA availability).",
    )
    args = ap.parse_args()

    prompt = load_prompt(args.prompt_file)
    shots = load_shots(args.shots)

    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except Exception as e:
        raise RuntimeError(
            "Missing dependencies for HF VLM runner. Install at least: pillow torch transformers"
        ) from e

    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Choose at most one of --load-in-4bit / --load-in-8bit.")

    model_name = args.model
    processor = AutoProcessor.from_pretrained(model_name)

    if args.dtype is None or args.dtype == "auto":
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    elif args.dtype == "float16":
        dtype = torch.float16
    elif args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype: {args.dtype}")

    quantization_config = None
    if args.load_in_4bit or args.load_in_8bit:
        try:
            from transformers import BitsAndBytesConfig
        except Exception as e:
            raise RuntimeError(
                "Quantization requested but BitsAndBytesConfig is unavailable. Install bitsandbytes."
            ) from e
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=bool(args.load_in_4bit),
            load_in_8bit=bool(args.load_in_8bit),
        )

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=dtype,
        device_map=args.device_map,
        quantization_config=quantization_config,
    )

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device_map is None:
        model = model.to(device)

    image_dir = Path(args.image_dir)
    image_paths, missing_image_ids = load_image_paths(image_dir, args.glob, args.gt_list)
    if not image_paths:
        raise RuntimeError(f"No images found: {image_dir} / {args.glob}")

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    generation_kwargs: Dict[str, Any] = {"max_new_tokens": args.max_new_tokens}
    if args.temperature and args.temperature > 0:
        generation_kwargs.update(
            do_sample=True,
            temperature=float(args.temperature),
            top_p=float(args.top_p),
        )
    else:
        generation_kwargs.update(do_sample=False)

    for img_path in image_paths:
        image_id = img_path.name
        print(f"Processing {image_id}")
        try:
            image = Image.open(img_path).convert("RGB")

            messages: List[Dict[str, Any]] = []
            for shot in shots:
                shot_image = Image.open(shot["image_path"]).convert("RGB")
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": shot_image},
                            {"type": "text", "text": prompt},
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": json.dumps(shot["label"])}],
                    }
                )

            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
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

            outputs = model.generate(**inputs, **generation_kwargs)
            response_text = processor.decode(
                outputs[0][inputs["input_ids"].shape[-1] :],
                skip_special_tokens=True,
            ).strip()

            json_text = extract_json_object(response_text)
            anno = json.loads(json_text)

            rows = int(anno["rows"])
            cols = int(anno["cols"])
            layers = int(anno["layers"])
            total_packages = int(anno.get("total_packages", rows * cols * layers))

            results.append(
                {
                    "image_id": image_id,
                    "handling_units": [
                        {
                            "rows": rows,
                            "cols": cols,
                            "layers": layers,
                            "total_packages": total_packages,
                        }
                    ],
                }
            )
        except Exception as e:
            errors.append({"image_id": image_id, "error": str(e)})
            print(f"Failed on {image_id}: {e}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    meta = {
        "model": args.model,
        "image_dir": args.image_dir,
        "glob": args.glob,
        "gt_list": args.gt_list,
        "prompt_file": args.prompt_file,
        "shots": args.shots,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "device": device,
        "device_map": args.device_map,
        "load_in_8bit": args.load_in_8bit,
        "load_in_4bit": args.load_in_4bit,
        "dtype": str(dtype),
        "n_images": len(image_paths),
        "n_ok": len(results),
        "n_failed": len(errors),
        "n_missing_images": len(missing_image_ids),
        "missing_image_ids_sample": missing_image_ids[:50],
        "errors": errors[:50],
    }
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved {len(results)} predictions to {out_path}")
    if errors:
        print(f"{len(errors)} failures (see {out_path.with_suffix('.meta.json')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
