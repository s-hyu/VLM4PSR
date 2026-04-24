from __future__ import annotations

import argparse
import csv
import html
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_per_image_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r)


def _to_int(x: Optional[str]) -> Optional[int]:
    if x is None:
        return None
    x = str(x).strip()
    if x == "" or x.lower() == "none":
        return None
    return int(float(x))


def select_rows(rows: List[Dict[str, str]], mode: str) -> List[Dict[str, str]]:
    if mode == "all":
        return rows
    if mode == "structure_wrong":
        return [r for r in rows if _to_int(r.get("structure_match")) == 0 and _to_int(r.get("pred_rows")) is not None]
    if mode == "count_wrong":
        return [r for r in rows if _to_int(r.get("count_match")) == 0 and _to_int(r.get("pred_rows")) is not None]
    if mode == "count_right_structure_wrong":
        return [
            r
            for r in rows
            if _to_int(r.get("count_match")) == 1 and _to_int(r.get("structure_match")) == 0 and _to_int(r.get("pred_rows")) is not None
        ]
    if mode == "missing_pred":
        return [r for r in rows if _to_int(r.get("pred_rows")) is None]
    raise ValueError(f"Unknown mode: {mode}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image-csv", required=True, help="Path to per_image.csv from experiments/evaluate.py")
    ap.add_argument("--image-dir", required=True, help="psr_v2/cropped_images/images")
    ap.add_argument("--out-dir", required=True, help="Output dir (will include report.html + copied images)")
    ap.add_argument(
        "--mode",
        default="structure_wrong",
        choices=("all", "structure_wrong", "count_wrong", "count_right_structure_wrong", "missing_pred"),
        help="Which cases to include",
    )
    ap.add_argument("--k", type=int, default=50, help="Max number of examples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_per_image_csv(args.per_image_csv)
    rows = select_rows(rows, args.mode)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.k]

    out_dir = Path(args.out_dir)
    img_out_dir = out_dir / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    def img_src(image_id: str) -> str:
        src = Path(args.image_dir) / f"{image_id}.jpg"
        if not src.exists():
            return ""
        dst = img_out_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        return f"images/{dst.name}"

    html_path = out_dir / "report.html"

    parts: List[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'/>")
    parts.append("<style>body{font-family:system-ui,Arial,sans-serif} table{border-collapse:collapse;width:100%} td,th{border:1px solid #ddd;padding:8px;vertical-align:top} img{max-width:420px;height:auto}</style>")
    parts.append("</head><body>")
    parts.append(f"<h2>Qualitative Report</h2>")
    parts.append(f"<div><b>mode</b>: {html.escape(args.mode)} | <b>k</b>: {len(rows)} | <b>source</b>: {html.escape(args.per_image_csv)}</div>")
    parts.append("<table>")
    parts.append(
        "<tr><th>image</th><th>GT (r,c,l,t)</th><th>Pred (r,c,l,t)</th><th>Flags / Errors</th></tr>"
    )

    for r in rows:
        image_id = r["image_id"]
        src = img_src(image_id)

        gt = (r.get("gt_rows"), r.get("gt_cols"), r.get("gt_layers"), r.get("gt_total_packages"))
        pr = (r.get("pred_rows"), r.get("pred_cols"), r.get("pred_layers"), r.get("pred_total_packages"))

        flags = {
            "structure_match": r.get("structure_match"),
            "count_match": r.get("count_match"),
            "exact_match": r.get("exact_match"),
            "err_rows": r.get("err_rows"),
            "err_cols": r.get("err_cols"),
            "err_layers": r.get("err_layers"),
            "err_total": r.get("err_total_packages"),
            "abs_err_total": r.get("abs_err_total_packages"),
        }

        parts.append("<tr>")
        parts.append(
            f"<td><div><b>{html.escape(image_id)}</b></div>"
            + (f"<img src='{html.escape(src)}'/>" if src else "<div>(image missing)</div>")
            + "</td>"
        )
        parts.append(f"<td>{html.escape(str(gt))}</td>")
        parts.append(f"<td>{html.escape(str(pr))}</td>")
        parts.append(f"<td><pre>{html.escape(str(flags))}</pre></td>")
        parts.append("</tr>")

    parts.append("</table></body></html>")

    html_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

