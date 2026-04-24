import json
import os
from pathlib import Path
from PIL import Image
from google import genai

#Important: Make sure to set the GEMINI_API_KEY environment variable before running this script.
#Important: Adjust the file path and name based on your own directory structure.
# -------------------------------------------------
# paths
# -------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_DIR.parents[1]

IMAGE_DIR = (
    PROJECT_ROOT
    / "psr_v2"
    / "cropped_images"
    / "evaluate_images"
)

OUT_PATH = PROJECT_ROOT / "vlm_anno" /"gemini3_outputs.json"

# -------------------------------------------------
# prompt
# -------------------------------------------------

PROMPT = """
You are given an image that may include a main palletized stack and small partial stacks near edges.
Focus ONLY on the largest, most central stack. Ignore any other partial or secondary stacks.

Estimate the packaging structure:
- rows: number of packages along pallet width (left-to-right).
- cols: number of packages along pallet depth (front-to-back).
- layers: vertical stacked layers.

Count by visible grid lines/edges. If not fully visible, infer the most likely integer.
Always ensure num_packages = rows * cols * layers.

Return ONLY valid JSON with integer values:
{"rows": 4, "cols": 2, "layers": 3, "num_packages": 24}
No explanations. No markdown. Only output JSON.
"""


# -------------------------------------------------
# Gemini client init (NEW SDK)
# -------------------------------------------------

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


results = []
existing_ids = set()
if OUT_PATH.exists():
    try:
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if isinstance(existing, list):
            for item in existing:
                if isinstance(item, dict) and "image_id" in item:
                    existing_ids.add(str(item["image_id"]))
            results.extend(existing)
    except Exception as e:
        print(f"⚠️ Failed to read existing output {OUT_PATH}: {e}")


def _save_results() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


# -------------------------------------------------
# main loop
# -------------------------------------------------

for img_path in sorted(IMAGE_DIR.glob("*.jpg")):
    print(f"Processing {img_path.name}")

    try:
        if img_path.name in existing_ids:
            print(f"Skipping {img_path.name} (already processed)")
            continue
        image = Image.open(img_path)

        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=[
                PROMPT,
                image,
            ],
        )

        anno = json.loads(response.text)

        # minimal sanity check
        rows = int(anno["rows"])
        cols = int(anno["cols"])
        layers = int(anno["layers"])

        anno_out = {
            "image_id": img_path.name,
            "handling_units": [
                {
                    "rows": rows,
                    "cols": cols,
                    "layers": layers,
                    "total_packages": rows * cols * layers,
                }
            ],
        }

        results.append(anno_out)
        _save_results()

        if len(results) % 30 == 0:
            print(f"Progress: processed {len(results)//30} / {163//30 +1}")

    except Exception as e:
        print(f"❌ Failed on {img_path.name}: {e}")


print(f"Saved {len(results)} annotations to {OUT_PATH}")
