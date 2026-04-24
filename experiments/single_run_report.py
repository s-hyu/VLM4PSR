from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_metrics(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def load_per_image_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _to_int(x: Optional[str]) -> Optional[int]:
    if x is None:
        return None
    x = str(x).strip()
    if x == "" or x.lower() == "none":
        return None
    return int(float(x))


def _to_float(x: Optional[str]) -> Optional[float]:
    if x is None:
        return None
    x = str(x).strip()
    if x == "" or x.lower() == "none":
        return None
    return float(x)


def ensure_image_copied(image_dir: Path, out_images_dir: Path, image_id: str) -> Optional[str]:
    src = image_dir / f"{image_id}.jpg"
    if not src.exists():
        return None
    dst = out_images_dir / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
    return f"images/{dst.name}"


def infer_abs_err_total(row: Dict[str, str]) -> Optional[float]:
    v = _to_float(row.get("abs_err_total_packages"))
    if v is not None:
        return v
    et = _to_float(row.get("err_total_packages"))
    if et is None:
        return None
    return abs(et)

def infer_abs_err_layers(row: Dict[str, str]) -> Optional[float]:
    v = _to_float(row.get("abs_err_layers"))
    if v is not None:
        return v
    el = _to_float(row.get("err_layers"))
    if el is None:
        return None
    return abs(el)


def subset(rows: List[Dict[str, str]], pred_only: bool = True) -> List[Dict[str, str]]:
    if not pred_only:
        return rows
    return [r for r in rows if _to_int(r.get("pred_rows")) is not None]


def filter_mode(rows: List[Dict[str, str]], mode: str) -> List[Dict[str, str]]:
    rows = subset(rows, pred_only=(mode != "missing_pred"))

    if mode == "all":
        return rows
    if mode == "exact_wrong":
        return [r for r in rows if _to_int(r.get("exact_match")) == 0]
    if mode == "structure_wrong":
        return [r for r in rows if _to_int(r.get("structure_match")) == 0]
    if mode == "count_wrong":
        return [r for r in rows if _to_int(r.get("count_match")) == 0]
    if mode == "count_right_structure_wrong":
        return [r for r in rows if _to_int(r.get("count_match")) == 1 and _to_int(r.get("structure_match")) == 0]
    if mode == "layers_off_2plus":
        return [r for r in rows if abs(_to_float(r.get("err_layers")) or 0) >= 2]
    if mode == "missing_pred":
        return [r for r in rows if _to_int(r.get("pred_rows")) is None]

    raise ValueError(f"Unknown mode: {mode}")


def basic_counts(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    pred_rows = subset(rows, pred_only=True)
    n = len(rows)
    n_pred = len(pred_rows)
    out = {
        "n_rows": n,
        "n_with_pred": n_pred,
        "n_missing_pred": n - n_pred,
        "n_exact_match": sum(1 for r in pred_rows if _to_int(r.get("exact_match")) == 1),
        "n_structure_match": sum(1 for r in pred_rows if _to_int(r.get("structure_match")) == 1),
        "n_count_match": sum(1 for r in pred_rows if _to_int(r.get("count_match")) == 1),
    }
    out["exact_match_acc"] = out["n_exact_match"] / n_pred if n_pred else None
    out["structure_acc"] = out["n_structure_match"] / n_pred if n_pred else None
    out["count_acc"] = out["n_count_match"] / n_pred if n_pred else None
    return out


def make_table(
    title: str,
    rows: List[Dict[str, str]],
    image_dir: Path,
    out_images_dir: Path,
    k: int,
    seed: int,
    sort_by: Optional[str],
) -> str:
    picked = rows[:]
    if sort_by == "abs_err_total":
        picked.sort(key=lambda r: infer_abs_err_total(r) if infer_abs_err_total(r) is not None else -1, reverse=True)
    elif sort_by == "abs_err_layers":
        picked.sort(key=lambda r: infer_abs_err_layers(r) if infer_abs_err_layers(r) is not None else -1, reverse=True)
    elif sort_by == "random":
        rng = random.Random(seed)
        rng.shuffle(picked)

    picked = picked[:k]

    parts: List[str] = []
    parts.append(f"<h3>{html.escape(title)} (n={len(rows)}, showing {len(picked)})</h3>")
    parts.append("<table>")
    parts.append(
        "<tr><th>image</th><th>GT (r,c,l,t)</th><th>Pred (r,c,l,t)</th><th>structure/count/exact</th><th>errors</th></tr>"
    )
    for r in picked:
        image_id = r["image_id"]
        src = ensure_image_copied(image_dir, out_images_dir, image_id)

        gt = (r.get("gt_rows"), r.get("gt_cols"), r.get("gt_layers"), r.get("gt_total_packages"))
        pr = (r.get("pred_rows"), r.get("pred_cols"), r.get("pred_layers"), r.get("pred_total_packages"))

        flags = (
            r.get("structure_match"),
            r.get("count_match"),
            r.get("exact_match"),
        )
        errs = (
            r.get("err_rows"),
            r.get("err_cols"),
            r.get("err_layers"),
            r.get("err_total_packages"),
            r.get("abs_err_total_packages"),
            r.get("abs_err_layers"),
        )

        parts.append("<tr>")
        parts.append(
            f"<td><div><b>{html.escape(image_id)}</b></div>"
            + (f"<img src='{html.escape(src)}'/>" if src else "<div>(image missing)</div>")
            + "</td>"
        )
        parts.append(f"<td>{html.escape(str(gt))}</td>")
        parts.append(f"<td>{html.escape(str(pr))}</td>")
        parts.append(f"<td>{html.escape(str(flags))}</td>")
        parts.append(f"<td>{html.escape(str(errs))}</td>")
        parts.append("</tr>")

    parts.append("</table>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image-csv", required=True, help="per_image.csv from experiments/evaluate.py")
    ap.add_argument("--metrics-json", default=None, help="Optional metrics.json from experiments/evaluate.py")
    ap.add_argument("--image-dir", required=True, help="psr_v2/cropped_images/images")
    ap.add_argument("--out-dir", required=True, help="Output directory for report")
    ap.add_argument("--k", type=int, default=30, help="Number of examples per section")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_per_image_csv(args.per_image_csv)
    metrics = load_metrics(args.metrics_json)
    counts = basic_counts(rows)

    out_dir = Path(args.out_dir)
    out_images_dir = out_dir / "images"
    out_images_dir.mkdir(parents=True, exist_ok=True)

    sections: List[str] = []
    sections.append(make_table("Top abs total_packages error", filter_mode(rows, "count_wrong"), Path(args.image_dir), out_images_dir, args.k, args.seed, "abs_err_total"))
    sections.append(make_table("Top abs layers error", filter_mode(rows, "structure_wrong"), Path(args.image_dir), out_images_dir, args.k, args.seed, "abs_err_layers"))
    sections.append(make_table("Structure wrong (random)", filter_mode(rows, "structure_wrong"), Path(args.image_dir), out_images_dir, args.k, args.seed, "random"))
    sections.append(make_table("Count right but structure wrong (random)", filter_mode(rows, "count_right_structure_wrong"), Path(args.image_dir), out_images_dir, args.k, args.seed, "random"))
    sections.append(make_table("Layers off by >=2 (random)", filter_mode(rows, "layers_off_2plus"), Path(args.image_dir), out_images_dir, args.k, args.seed, "random"))

    parts: List[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'/>")
    parts.append(
        "<style>"
        "body{font-family:system-ui,Arial,sans-serif} "
        "table{border-collapse:collapse;width:100%} "
        "td,th{border:1px solid #ddd;padding:8px;vertical-align:top;font-size:12px} "
        "th{background:#f6f6f6;text-align:left} "
        "img{max-width:420px;height:auto} "
        "code{font-family:ui-monospace, SFMono-Regular, Menlo, monospace;font-size:12px}"
        "</style>"
    )
    parts.append("</head><body>")
    parts.append("<h2>Single-run Analysis Report (cropped-only)</h2>")
    parts.append(f"<div><b>per_image</b>: <code>{html.escape(args.per_image_csv)}</code></div>")
    if args.metrics_json:
        parts.append(f"<div><b>metrics</b>: <code>{html.escape(args.metrics_json)}</code></div>")
    parts.append("<h3>Quick Summary</h3>")
    parts.append("<pre>")
    parts.append(html.escape(json.dumps(counts, indent=2)))
    parts.append("</pre>")
    if metrics:
        parts.append("<h3>metrics.json</h3>")
        parts.append("<pre>")
        parts.append(html.escape(json.dumps(metrics, indent=2)))
        parts.append("</pre>")

    parts.extend(sections)
    parts.append("</body></html>")

    out_path = out_dir / "report.html"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
