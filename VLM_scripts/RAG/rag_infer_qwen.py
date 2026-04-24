#!/usr/bin/env python3
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, CLIPModel, CLIPProcessor


BASE_PROMPT = """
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


def _extract_json(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def load_embeddings(npz_path: Path) -> Tuple[np.ndarray, List[str]]:
    data = np.load(npz_path)
    embeddings = data["embeddings"].astype(np.float32)
    image_ids = [str(x) for x in data["image_ids"].tolist()]
    return embeddings, image_ids


def build_id_to_structure(gt_json: Path) -> Dict[str, Tuple[int, int, int]]:
    with gt_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for item in data:
        image_id = item.get("image_id")
        hus = item.get("handling_units", [])
        if not image_id or not hus:
            continue
        hu0 = hus[0]
        out[str(image_id)] = (int(hu0["rows"]), int(hu0["cols"]), int(hu0["layers"]))
    return out


def embed_query(image_path: Path, processor: CLIPProcessor, model: CLIPModel, device: str) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        feats = model.get_image_features(**inputs)
    feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
    return feats.squeeze(0).cpu().numpy().astype(np.float32)


def search_index(query_emb: np.ndarray, embeddings: np.ndarray, k: int) -> List[Tuple[int, float]]:
    scores = embeddings @ query_emb
    top_idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in top_idx]


def build_candidate_stats(structures: List[Tuple[int, int, int]], weights: List[float]) -> Dict:
    stats: Dict = {
        "freqs": {},
        "min": None,
        "max": None,
        "mode": None,
        "top_structs": [],
        "weighted": {},
    }
    if not structures:
        return stats
    counts = Counter(structures)
    stats["freqs"] = {str(k): v for k, v in counts.items()}
    rows = [s[0] for s in structures]
    cols = [s[1] for s in structures]
    layers = [s[2] for s in structures]
    stats["min"] = [min(rows), min(cols), min(layers)]
    stats["max"] = [max(rows), max(cols), max(layers)]
    stats["mode"] = list(counts.most_common(1)[0][0])
    stats["top_structs"] = [list(k) for k, _ in counts.most_common(5)]
    weighted = {}
    for s, w in zip(structures, weights):
        weighted[s] = weighted.get(s, 0.0) + float(w)
    stats["weighted"] = {str(k): v for k, v in weighted.items()}
    return stats


def build_rag_prompt(base_prompt: str, neighbors: List[Dict], stats: Dict) -> str:
    if not neighbors:
        return base_prompt.strip()
    examples = []
    for n in neighbors:
        struct = n.get("structure", [])
        if struct:
            examples.append(f"- {n['image_id']}: rows={struct[0]}, cols={struct[1]}, layers={struct[2]}")
    examples_block = "\n".join(examples)
    top_structs = stats.get("top_structs", [])
    top_structs_str = ", ".join([f"({r},{c},{l})" for r, c, l in top_structs])

    rag_block = f"""
Reference structures from similar images:
{examples_block}

Candidate structures (Top-K distribution):
{top_structs_str}

Choose a final structure consistent with the candidate set above.
"""
    return base_prompt.strip() + "\n\n" + rag_block.strip()


def vlm_infer(image_path: Path, prompt: str, processor, model) -> Dict[str, int]:
    image = Image.open(image_path).convert("RGB")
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
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=256)
    response_text = processor.decode(
        output_ids[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
    ).strip()
    json_text = _extract_json(response_text)
    pred = json.loads(json_text)
    return {
        "rows": int(pred["rows"]),
        "cols": int(pred["cols"]),
        "layers": int(pred["layers"]),
    }


def clamp_or_validate(pred: Dict[str, int], stats: Dict) -> Dict[str, int]:
    top_structs = stats.get("top_structs", [])
    pred_tuple = [pred["rows"], pred["cols"], pred["layers"]]
    if top_structs and pred_tuple not in top_structs:
        mode = stats.get("mode")
        if mode:
            return {"rows": mode[0], "cols": mode[1], "layers": mode[2]}
    return pred


def choose_without_qwen(
    candidates: List[Tuple[int, int, int]],
    weights: List[float],
    score_gap: float = 0.02,
) -> Dict[str, int] | None:
    if not candidates:
        return None

    # If all top-3 are identical, skip Qwen.
    if len(set(candidates)) == 1:
        r, c, l = candidates[0]
        return {"rows": r, "cols": c, "layers": l}

    # If majority exists (2 of 3), pick majority.
    counts = Counter(candidates)
    (major, major_cnt) = counts.most_common(1)[0]
    if major_cnt >= 2:
        r, c, l = major
        return {"rows": r, "cols": c, "layers": l}

    # If top-1 similarity is much higher than top-2, pick top-1.
    if len(weights) >= 2:
        if (weights[0] - weights[1]) >= score_gap:
            r, c, l = candidates[0]
            return {"rows": r, "cols": c, "layers": l}

    return None


def choose_without_qwen_soft(
    qwen_pred: Dict[str, int],
    candidates: List[Tuple[int, int, int]],
    weights: List[float],
    score_thresh: float = 0.85,
    qwen_w: float = 0.4,
    rag_w: float = 0.6,
) -> Dict[str, int]:
    if not candidates:
        return qwen_pred

    max_score = max(weights) if weights else 0.0
    counts = Counter(candidates)
    (major, major_cnt) = counts.most_common(1)[0]

    # If top-3 has majority, pick majority.
    if major_cnt >= 2:
        return {"rows": major[0], "cols": major[1], "layers": major[2]}

    # If similarity is low, trust Qwen.
    if max_score < score_thresh:
        return qwen_pred

    # Otherwise blend Qwen with weighted RAG vote.
    weighted = {}
    for s, w in zip(candidates, weights):
        weighted[s] = weighted.get(s, 0.0) + float(w)
    rag_choice = max(weighted.items(), key=lambda x: x[1])[0]

    fused = {
        "rows": round(qwen_w * qwen_pred["rows"] + rag_w * rag_choice[0]),
        "cols": round(qwen_w * qwen_pred["cols"] + rag_w * rag_choice[1]),
        "layers": round(qwen_w * qwen_pred["layers"] + rag_w * rag_choice[2]),
    }
    return fused


def choose_by_weighted_vote(
    candidates: List[Tuple[int, int, int]],
    weights: List[float],
) -> Tuple[int, int, int] | None:
    if not candidates:
        return None
    weighted = {}
    for s, w in zip(candidates, weights):
        weighted[s] = weighted.get(s, 0.0) + float(w)
    return max(weighted.items(), key=lambda x: x[1])[0]


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    image_dir = project_root / "psr_v2" / "cropped_images" / "evaluate_images"
    embeddings_path = Path(__file__).resolve().parent / "images_embedings.npz"
    gt_json = project_root / "data" / "json" / "cropped_images_structure_Training+Validation.json"
    out_path = project_root / "vlm_anno" / "RAG_qwen_outputs.json"
    log_path = project_root / "vlm_anno" / "RAG_qwen_top3_log.json"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image dir: {image_dir}")
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Missing embeddings: {embeddings_path}")
    if not gt_json.exists():
        raise FileNotFoundError(f"Missing GT JSON: {gt_json}")

    embeddings, image_ids = load_embeddings(embeddings_path)
    id_to_struct = build_id_to_structure(gt_json)

    clip_model_name = "openai/clip-vit-base-patch32"
    clip_device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name,use_fast=True)
    clip_model = CLIPModel.from_pretrained(clip_model_name).to(clip_device)
    clip_model.eval()

    model_name = "Qwen/Qwen3-VL-2B-Instruct"
    os.environ["HF_HOME"] = str(project_root / ".hf_cache")
    processor = AutoProcessor.from_pretrained(model_name)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    results = []
    logs = []
    k = 3
    image_paths = sorted(image_dir.glob("*.jpg"))
    total = len(image_paths)
    total_batches = (total + 29) // 30
    # strategy: "hard" uses choose_without_qwen + clamp fallback
    #           "soft" uses choose_without_qwen_soft (blend with Qwen)
    #           "limit" uses Qwen + clamp_or_validate (mode fallback only)
    strategy = "limit"

    for idx, img_path in enumerate(image_paths, start=1):
        image_id = img_path.stem
        query_emb = embed_query(img_path, clip_processor, clip_model, clip_device)
        neighbors_idx = search_index(query_emb, embeddings, k)
        neighbors = []
        top_ids = []
        candidates = []
        weights = []
        for i, score in neighbors_idx:
            nid = image_ids[i]
            top_ids.append(nid)
            struct = id_to_struct.get(nid)
            neighbors.append(
                {
                    "image_id": nid,
                    "score": score,
                    "structure": list(struct) if struct else [],
                }
            )
            if struct:
                candidates.append(struct)
                weights.append(score)

        stats = build_candidate_stats(candidates, weights)
        prompt = build_rag_prompt(BASE_PROMPT, neighbors, stats)

        try:
            if strategy == "hard":
                fast_pred = choose_without_qwen(candidates, weights)
                if fast_pred is None:
                    pred = vlm_infer(img_path, prompt, processor, model)
                    pred = clamp_or_validate(pred, stats)
                    if candidates:
                        pred_tuple = (pred["rows"], pred["cols"], pred["layers"])
                        if pred_tuple not in set(candidates):
                            wv = choose_by_weighted_vote(candidates, weights)
                            if wv:
                                pred = {"rows": wv[0], "cols": wv[1], "layers": wv[2]}
                else:
                    pred = fast_pred
            elif strategy == "soft":
                fast_pred = choose_without_qwen(candidates, weights)
                if fast_pred is None:
                    qwen_pred = vlm_infer(img_path, prompt, processor, model)
                    pred = choose_without_qwen_soft(qwen_pred, candidates, weights)
                else:
                    pred = fast_pred
            else:
                pred = vlm_infer(img_path, prompt, processor, model)
                pred = clamp_or_validate(pred, stats)
            results.append(
                {
                    "image_id": image_id,
                    "handling_units": [
                        {
                            "rows": pred["rows"],
                            "cols": pred["cols"],
                            "layers": pred["layers"],
                            "total_packages": pred["rows"] * pred["cols"] * pred["layers"],
                        }
                    ],
                }
            )
            logs.append(
                {
                    "image_id": image_id,
                    "top3_ids": top_ids,
                    "neighbors": neighbors,
                }
            )
        except Exception as e:
            print(f"❌ Failed on {img_path.name}: {e}")

        if idx % 30 == 0 or idx == total:
            batch_idx = (idx + 29) // 30
            print(f"Process: {batch_idx}/{total_batches}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2)
    print(f"Saved {len(results)} predictions to {out_path}")
    print(f"Saved {len(logs)} logs to {log_path}")


if __name__ == "__main__":
    main()
