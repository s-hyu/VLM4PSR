from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-2.0-flash", help="Gemini model name")
    ap.add_argument("--image-dir", required=True, help="Directory with cropped images (.jpg)")
    ap.add_argument("--prompt-file", required=True, help="Prompt txt file")
    ap.add_argument("--shots", default=None, help="Optional few-shot exemplars JSON from make_shots.py")
    ap.add_argument("--glob", default="*.jpg", help="Image glob within image-dir")
    ap.add_argument("--out", required=True, help="Output predictions JSON")
    args = ap.parse_args()

    if "GEMINI_API_KEY" not in os.environ:
        raise RuntimeError("Set GEMINI_API_KEY in the environment.")

    try:
        from PIL import Image
        from google import genai
    except Exception as e:
        raise RuntimeError("Missing dependencies for Gemini runner. Install: pillow google-genai") from e

    prompt = load_prompt(args.prompt_file)
    shots = load_shots(args.shots)

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    image_dir = Path(args.image_dir)
    image_paths = sorted(image_dir.glob(args.glob))
    if not image_paths:
        raise RuntimeError(f"No images found: {image_dir} / {args.glob}")

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for img_path in image_paths:
        print(f"Processing {img_path.name}")
        try:
            contents: List[Any] = []

            for shot in shots:
                shot_img = Image.open(shot["image_path"]).convert("RGB")
                contents.extend([prompt, shot_img, json.dumps(shot["label"])])

            img = Image.open(img_path).convert("RGB")
            contents.extend([prompt, img])

            response = client.models.generate_content(model=args.model, contents=contents)
            anno = json.loads(response.text)

            rows = int(anno["rows"])
            cols = int(anno["cols"])
            layers = int(anno["layers"])
            total_packages = int(anno.get("total_packages", rows * cols * layers))

            results.append(
                {
                    "image_id": img_path.name,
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
            errors.append({"image_id": img_path.name, "error": str(e)})
            print(f"Failed on {img_path.name}: {e}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    meta = {
        "model": args.model,
        "image_dir": args.image_dir,
        "glob": args.glob,
        "prompt_file": args.prompt_file,
        "shots": args.shots,
        "n_images": len(image_paths),
        "n_ok": len(results),
        "n_failed": len(errors),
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
