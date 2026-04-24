from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


def load_per_image_csv(path: str) -> Dict[str, Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return {row["image_id"]: row for row in r}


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

def infer_structure_match(row: Dict[str, str]) -> Optional[int]:
    v = _to_int(row.get("structure_match"))
    if v is not None:
        return v
    er = _to_float(row.get("err_rows"))
    ec = _to_float(row.get("err_cols"))
    el = _to_float(row.get("err_layers"))
    if None in (er, ec, el):
        return None
    return int(er == 0 and ec == 0 and el == 0)


def infer_count_match(row: Dict[str, str]) -> Optional[int]:
    v = _to_int(row.get("count_match"))
    if v is not None:
        return v
    et = _to_float(row.get("err_total_packages"))
    if et is None:
        return None
    return int(et == 0)


def mcnemar_exact(b: int, c: int) -> float:
    """
    Exact (two-sided) McNemar p-value using binomial distribution on discordant pairs.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided p = 2 * P(X <= k) for X~Bin(n,0.5)
    p = 0.0
    for i in range(0, k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def bootstrap_ci(values: List[float], n: int = 2000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    rng = random.Random(seed)
    if not values:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    mean = sum(values) / len(values)
    boots: List[float] = []
    for _ in range(n):
        sample = [values[rng.randrange(len(values))] for _ in range(len(values))]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo = boots[int((alpha / 2) * n)]
    hi = boots[int((1 - alpha / 2) * n) - 1]
    return {"mean": mean, "lo": lo, "hi": hi}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="per_image.csv for run A")
    ap.add_argument("--b", required=True, help="per_image.csv for run B")
    ap.add_argument("--out", required=True, help="output json")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a = load_per_image_csv(args.a)
    b = load_per_image_csv(args.b)

    common = sorted(set(a.keys()) & set(b.keys()))
    if not common:
        raise RuntimeError("No common image_ids between A and B.")

    # Exact match paired comparison
    b01 = 0  # A wrong, B right
    c10 = 0  # A right, B wrong
    diffs_exact: List[float] = []

    # Structure match paired comparison (rows/cols/layers)
    b01_struct = 0
    c10_struct = 0
    diffs_struct: List[float] = []

    # Count match paired comparison (total_packages)
    b01_count = 0
    c10_count = 0
    diffs_count: List[float] = []

    diffs_total_mae: List[float] = []
    diffs_layers_mae: List[float] = []

    n_valid_exact = 0
    n_valid_struct = 0
    n_valid_count = 0
    n_valid_mae = 0

    for image_id in common:
        a_row = a[image_id]
        b_row = b[image_id]
        a_exact = _to_int(a_row.get("exact_match"))
        b_exact = _to_int(b_row.get("exact_match"))
        if a_exact is not None and b_exact is not None:
            n_valid_exact += 1
            if a_exact == 0 and b_exact == 1:
                b01 += 1
            elif a_exact == 1 and b_exact == 0:
                c10 += 1
            diffs_exact.append((b_exact - a_exact))

        a_struct = infer_structure_match(a_row)
        b_struct = infer_structure_match(b_row)
        if a_struct is not None and b_struct is not None:
            n_valid_struct += 1
            if a_struct == 0 and b_struct == 1:
                b01_struct += 1
            elif a_struct == 1 and b_struct == 0:
                c10_struct += 1
            diffs_struct.append(b_struct - a_struct)

        a_count = infer_count_match(a_row)
        b_count = infer_count_match(b_row)
        if a_count is not None and b_count is not None:
            n_valid_count += 1
            if a_count == 0 and b_count == 1:
                b01_count += 1
            elif a_count == 1 and b_count == 0:
                c10_count += 1
            diffs_count.append(b_count - a_count)

        a_et = _to_float(a_row.get("err_total_packages"))
        b_et = _to_float(b_row.get("err_total_packages"))
        a_el = _to_float(a_row.get("err_layers"))
        b_el = _to_float(b_row.get("err_layers"))
        if None not in (a_et, b_et, a_el, b_el):
            n_valid_mae += 1
            diffs_total_mae.append(abs(b_et) - abs(a_et))
            diffs_layers_mae.append(abs(b_el) - abs(a_el))

    out = {
        "n_common": len(common),
        "structure_match": {
            "n_valid": n_valid_struct,
            "discordant_A0_B1": b01_struct,
            "discordant_A1_B0": c10_struct,
            "mcnemar_p_exact": mcnemar_exact(b01_struct, c10_struct),
            "delta_acc_bootstrap": bootstrap_ci(diffs_struct, n=args.bootstrap, seed=args.seed),
        },
        "count_match": {
            "n_valid": n_valid_count,
            "discordant_A0_B1": b01_count,
            "discordant_A1_B0": c10_count,
            "mcnemar_p_exact": mcnemar_exact(b01_count, c10_count),
            "delta_acc_bootstrap": bootstrap_ci(diffs_count, n=args.bootstrap, seed=args.seed),
        },
        "exact_match": {
            "n_valid": n_valid_exact,
            "discordant_A0_B1": b01,
            "discordant_A1_B0": c10,
            "mcnemar_p_exact": mcnemar_exact(b01, c10),
            "delta_acc_bootstrap": bootstrap_ci(diffs_exact, n=args.bootstrap, seed=args.seed),
        },
        "mae_diff": {
            "n_valid": n_valid_mae,
            "delta_abs_err_total_packages_bootstrap": bootstrap_ci(diffs_total_mae, n=args.bootstrap, seed=args.seed),
            "delta_abs_err_layers_bootstrap": bootstrap_ci(diffs_layers_mae, n=args.bootstrap, seed=args.seed),
            "note": "Negative mean => run B improves (lower absolute error).",
        },
        "inputs": {"a": args.a, "b": args.b},
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
