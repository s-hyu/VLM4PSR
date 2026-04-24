from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.schema import HandlingUnit, PredictionItem, index_first_hu, normalize_image_id, normalize_predictions


def load_gt(path: str) -> Dict[str, HandlingUnit]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("GT JSON must be a list.")

    gt: Dict[str, HandlingUnit] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        image_id = item.get("image_id")
        if image_id is None:
            continue
        image_id = normalize_image_id(image_id)
        hus = item.get("handling_units", [])
        if not hus:
            continue
        hu0 = hus[0]
        gt[image_id] = HandlingUnit(
            rows=int(hu0["rows"]),
            cols=int(hu0["cols"]),
            layers=int(hu0["layers"]),
            total_packages=int(hu0["total_packages"]),
        )
    return gt


def _mae(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(abs(v) for v in values) / len(values)

def _mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _p90_abs(values: List[float]) -> Optional[float]:
    """
    90th percentile of absolute values using the nearest-rank method.
    """
    if not values:
        return None
    abs_vals = sorted(abs(v) for v in values)
    # nearest-rank: k = ceil(p*n), 1-indexed
    n = len(abs_vals)
    k = int((0.9 * n + 0.9999999999))  # ceil without importing math
    k = max(1, min(n, k))
    return float(abs_vals[k - 1])


def evaluate(gt: Dict[str, HandlingUnit], pred: Dict[str, HandlingUnit]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    keys = sorted(set(gt.keys()))
    per_image: List[Dict[str, Any]] = []

    structure_exact = 0
    exact = 0
    rows_ok = 0
    cols_ok = 0
    layers_ok = 0
    total_ok = 0
    self_consistent_ok = 0

    rows_errs: List[float] = []
    cols_errs: List[float] = []
    layers_errs: List[float] = []
    total_errs: List[float] = []

    layers_tol1 = 0
    total_rel_errs: List[float] = []
    count_correct_structure_wrong = 0

    missing_pred = 0
    invalid_pred = 0

    for image_id in keys:
        gt_hu = gt[image_id]
        pred_hu = pred.get(image_id)

        row: Dict[str, Any] = {
            "image_id": image_id,
            "gt_rows": gt_hu.rows,
            "gt_cols": gt_hu.cols,
            "gt_layers": gt_hu.layers,
            "gt_total_packages": gt_hu.total_packages,
        }

        if pred_hu is None:
            missing_pred += 1
            row.update(
                pred_rows=None,
                pred_cols=None,
                pred_layers=None,
                pred_total_packages=None,
                exact_match=0,
                err_rows=None,
                err_cols=None,
                err_layers=None,
                err_total_packages=None,
            )
            per_image.append(row)
            continue

        row.update(
            pred_rows=pred_hu.rows,
            pred_cols=pred_hu.cols,
            pred_layers=pred_hu.layers,
            pred_total_packages=pred_hu.total_packages,
        )

        er = pred_hu.rows - gt_hu.rows
        ec = pred_hu.cols - gt_hu.cols
        el = pred_hu.layers - gt_hu.layers
        et = pred_hu.total_packages - gt_hu.total_packages

        row.update(
            err_rows=er,
            err_cols=ec,
            err_layers=el,
            err_total_packages=et,
        )

        is_structure_exact = int(er == 0 and ec == 0 and el == 0)
        is_exact = int(er == 0 and ec == 0 and el == 0 and et == 0)
        row["exact_match"] = is_exact
        row["structure_match"] = is_structure_exact
        row["count_match"] = int(et == 0)
        row["self_consistent"] = int(pred_hu.total_packages == pred_hu.rows * pred_hu.cols * pred_hu.layers)
        row["abs_err_total_packages"] = abs(et)
        row["abs_err_layers"] = abs(el)

        structure_exact += is_structure_exact
        exact += is_exact
        rows_ok += int(er == 0)
        cols_ok += int(ec == 0)
        layers_ok += int(el == 0)
        total_ok += int(et == 0)
        self_consistent_ok += row["self_consistent"]

        layers_tol1 += int(abs(el) <= 1)
        count_correct_structure_wrong += int((et == 0) and (is_structure_exact == 0))

        rows_errs.append(er)
        cols_errs.append(ec)
        layers_errs.append(el)
        total_errs.append(et)

        if gt_hu.total_packages != 0:
            total_rel_errs.append(et / gt_hu.total_packages)

        per_image.append(row)

    n_gt = len(gt)
    n_pred = len(pred)
    n_matched = n_gt - missing_pred

    metrics: Dict[str, Any] = {
        "n_gt": n_gt,
        "n_pred_indexed_first_hu": n_pred,
        "n_matched": n_matched,
        "coverage": (n_matched / n_gt) if n_gt else None,
        "structure_acc": (structure_exact / n_matched) if n_matched else None,
        "exact_match_acc": (exact / n_matched) if n_matched else None,
        "rows_acc": (rows_ok / n_matched) if n_matched else None,
        "cols_acc": (cols_ok / n_matched) if n_matched else None,
        "layers_acc": (layers_ok / n_matched) if n_matched else None,
        "layers_tol1_acc": (layers_tol1 / n_matched) if n_matched else None,
        "total_packages_acc": (total_ok / n_matched) if n_matched else None,
        "self_consistency_rate": (self_consistent_ok / n_matched) if n_matched else None,
        "count_correct_structure_wrong": count_correct_structure_wrong,
        "count_correct_structure_wrong_rate": (count_correct_structure_wrong / n_matched) if n_matched else None,
        "rows_mae": _mae(rows_errs),
        "cols_mae": _mae(cols_errs),
        "layers_mae": _mae(layers_errs),
        "total_packages_mae": _mae(total_errs),
        "total_packages_rel_mae": (_mae(total_rel_errs) if total_rel_errs else None),
        "rows_mean_error": _mean(rows_errs),
        "cols_mean_error": _mean(cols_errs),
        "layers_mean_error": _mean(layers_errs),
        "total_packages_mean_error": _mean(total_errs),
        "rows_p90_abs_error": _p90_abs(rows_errs),
        "cols_p90_abs_error": _p90_abs(cols_errs),
        "layers_p90_abs_error": _p90_abs(layers_errs),
        "total_packages_p90_abs_error": _p90_abs(total_errs),
        "missing_pred": missing_pred,
    }
    return metrics, per_image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="GT structure JSON (cropped_images_structure_*.json)")
    ap.add_argument("--pred", required=True, help="Predictions JSON (various supported schemas)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    gt = load_gt(args.gt)

    with open(args.pred, "r", encoding="utf-8") as f:
        pred_raw = json.load(f)
    pred_items = normalize_predictions(pred_raw)
    pred = index_first_hu(pred_items)

    metrics, per_image = evaluate(gt, pred)

    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    csv_path = os.path.join(args.out_dir, "per_image.csv")
    preferred = [
        "image_id",
        "gt_rows",
        "gt_cols",
        "gt_layers",
        "gt_total_packages",
        "pred_rows",
        "pred_cols",
        "pred_layers",
        "pred_total_packages",
        "structure_match",
        "count_match",
        "self_consistent",
        "exact_match",
        "err_rows",
        "err_cols",
        "err_layers",
        "err_total_packages",
        "abs_err_total_packages",
        "abs_err_layers",
    ]
    keys = set().union(*(row.keys() for row in per_image)) if per_image else set(preferred)
    fieldnames = preferred + sorted(k for k in keys if k not in preferred)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(per_image)

    run_info = {
        "gt": args.gt,
        "pred": args.pred,
        "out_dir": args.out_dir,
    }
    with open(os.path.join(args.out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Wrote {os.path.join(args.out_dir, 'metrics.json')}")
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
