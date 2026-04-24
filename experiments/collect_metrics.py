from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Any, Dict, List


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/**/metrics.json", help="Glob to metrics.json files")
    ap.add_argument("--out", default="runs/summary.csv", help="Output CSV path")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.glob, recursive=True))
    if not paths:
        raise RuntimeError(f"No files matched: {args.glob}")

    rows: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            m = json.load(f)
        m = dict(m)
        m["metrics_path"] = p
        m["run_dir"] = os.path.dirname(p)
        rows.append(m)

    # stable columns
    preferred = [
        "run_dir",
        "metrics_path",
        "n_gt",
        "n_pred_indexed_first_hu",
        "n_matched",
        "coverage",
        "exact_match_acc",
        "rows_acc",
        "cols_acc",
        "layers_acc",
        "layers_tol1_acc",
        "total_packages_acc",
        "rows_mae",
        "cols_mae",
        "layers_mae",
        "total_packages_mae",
        "total_packages_rel_mae",
        "missing_pred",
    ]
    keys = set().union(*(r.keys() for r in rows))
    fieldnames = preferred + sorted(k for k in keys if k not in preferred)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {args.out} ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

