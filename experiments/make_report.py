from __future__ import annotations

import argparse
import glob
import html
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {"_value": data}
    except Exception:
        return None


def _fmt(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.4f}"
    return str(x)


@dataclass
class RunRow:
    run_dir: str
    metrics_path: str
    metrics: Dict[str, Any]
    run_info: Optional[Dict[str, Any]]
    pred_meta: Optional[Dict[str, Any]]


def discover_runs(metrics_glob: str) -> List[RunRow]:
    rows: List[RunRow] = []
    for metrics_path in sorted(glob.glob(metrics_glob, recursive=True)):
        metrics = _read_json(metrics_path)
        if not metrics:
            continue
        run_dir = os.path.dirname(metrics_path)
        run_info = _read_json(os.path.join(run_dir, "run_info.json"))
        pred_meta = None
        if run_info and isinstance(run_info.get("pred"), str):
            pred_path = run_info["pred"]
            pred_meta = _read_json(pred_path + ".meta.json")
        rows.append(RunRow(run_dir=run_dir, metrics_path=metrics_path, metrics=metrics, run_info=run_info, pred_meta=pred_meta))
    return rows


def sort_key_primary(metrics: Dict[str, Any]) -> Tuple[float, float]:
    # Prefer structure_acc, then exact_match_acc
    s = metrics.get("structure_acc")
    e = metrics.get("exact_match_acc")
    s = float(s) if s is not None else -1.0
    e = float(e) if e is not None else -1.0
    return (s, e)


def make_html_report(runs: List[RunRow], out_path: str, title: str) -> None:
    runs_sorted = sorted(runs, key=lambda r: sort_key_primary(r.metrics), reverse=True)

    cols = [
        ("run_dir", lambda r: r.run_dir),
        ("model", lambda r: (r.pred_meta or {}).get("model", "")),
        ("gt", lambda r: ((r.run_info or {}).get("gt")) if r.run_info else ""),
        ("pred", lambda r: ((r.run_info or {}).get("pred")) if r.run_info else ""),
        ("n_gt", lambda r: r.metrics.get("n_gt")),
        ("coverage", lambda r: r.metrics.get("coverage")),
        ("structure_acc", lambda r: r.metrics.get("structure_acc")),
        ("exact_match_acc", lambda r: r.metrics.get("exact_match_acc")),
        ("total_packages_acc", lambda r: r.metrics.get("total_packages_acc")),
        ("layers_mae", lambda r: r.metrics.get("layers_mae")),
        ("total_packages_mae", lambda r: r.metrics.get("total_packages_mae")),
        ("count_correct_structure_wrong_rate", lambda r: r.metrics.get("count_correct_structure_wrong_rate")),
    ]

    parts: List[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'/>")
    parts.append(
        "<style>"
        "body{font-family:system-ui,Arial,sans-serif;padding:16px}"
        "table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ddd;padding:6px;vertical-align:top;font-size:12px}"
        "th{background:#f6f6f6;text-align:left}"
        "code{font-family:ui-monospace, SFMono-Regular, Menlo, monospace;font-size:12px}"
        ".small{color:#555;font-size:12px}"
        "</style>"
    )
    parts.append("</head><body>")
    parts.append(f"<h2>{html.escape(title)}</h2>")
    parts.append(f"<div class='small'>Found {len(runs_sorted)} runs (from metrics glob).</div>")

    parts.append("<h3>Leaderboard</h3>")
    parts.append("<table><tr>")
    for name, _ in cols:
        parts.append(f"<th>{html.escape(name)}</th>")
    parts.append("</tr>")
    for r in runs_sorted:
        parts.append("<tr>")
        for name, getter in cols:
            val = getter(r)
            if name in ("run_dir", "gt", "pred", "metrics_path"):
                parts.append(f"<td><code>{html.escape(_fmt(val))}</code></td>")
            else:
                parts.append(f"<td>{html.escape(_fmt(val))}</td>")
        parts.append("</tr>")
    parts.append("</table>")

    parts.append("<h3>Per-run details</h3>")
    for r in runs_sorted:
        parts.append("<hr/>")
        parts.append(f"<div><b>run_dir</b>: <code>{html.escape(r.run_dir)}</code></div>")
        if r.run_info:
            parts.append(f"<div><b>gt</b>: <code>{html.escape(str(r.run_info.get('gt','')))}</code></div>")
            parts.append(f"<div><b>pred</b>: <code>{html.escape(str(r.run_info.get('pred','')))}</code></div>")
        if r.pred_meta:
            parts.append(f"<div><b>model</b>: <code>{html.escape(str(r.pred_meta.get('model','')))}</code></div>")
            shots = r.pred_meta.get("shots")
            if shots:
                parts.append(f"<div><b>shots</b>: <code>{html.escape(str(shots))}</code></div>")
        parts.append("<pre>")
        parts.append(html.escape(json.dumps(r.metrics, indent=2)))
        parts.append("</pre>")

        qual = os.path.join(r.run_dir, "qualitative", "report.html")
        if os.path.exists(qual):
            parts.append(f"<div><b>qualitative</b>: <code>{html.escape(qual)}</code></div>")

    parts.append("</body></html>")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="runs/**/metrics.json", help="Glob to metrics.json files (recursive)")
    ap.add_argument("--out", default="runs/report.html", help="Output HTML report path")
    ap.add_argument("--title", default="PSR VLM Report (cropped-only)", help="Report title")
    args = ap.parse_args()

    runs = discover_runs(args.glob)
    if not runs:
        raise RuntimeError(f"No metrics found for glob: {args.glob}")
    make_html_report(runs, args.out, args.title)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

