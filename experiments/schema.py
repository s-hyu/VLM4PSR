from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


def normalize_image_id(image_id: str) -> str:
    image_id = str(image_id)
    image_id = os.path.basename(image_id)
    image_id = re.sub(r"\.(jpg|jpeg|png|webp)$", "", image_id, flags=re.IGNORECASE)
    return image_id


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int,)):
        return int(value)
    if isinstance(value, (float,)):
        if value != value:  # NaN
            return None
        return int(round(value))
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            return int(value)
        except ValueError:
            try:
                return int(round(float(value)))
            except ValueError:
                return None
    return None


@dataclass(frozen=True)
class HandlingUnit:
    rows: int
    cols: int
    layers: int
    total_packages: int


@dataclass(frozen=True)
class PredictionItem:
    image_id: str  # normalized (no extension)
    handling_units: List[HandlingUnit]


def parse_prediction_json(path: str) -> List[PredictionItem]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return normalize_predictions(data)


def normalize_predictions(data: Any) -> List[PredictionItem]:
    """
    Accepts several common schemas and normalizes to:
      [{"image_id": "...", "handling_units": [{"rows":..,"cols":..,"layers":..,"total_packages":..}]}]

    Supported inputs:
    - list of items with "handling_units"
    - list of items with flat "rows/cols/layers/(total_packages|num_packages)"
    """
    if isinstance(data, dict):
        # allow {"predictions":[...]} or similar wrappers
        for key in ("predictions", "items", "data", "results"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError("Predictions JSON must be a list (or a dict wrapping a list).")

    items: List[PredictionItem] = []

    for raw in data:
        if not isinstance(raw, dict):
            continue

        raw_image_id = raw.get("image_id") or raw.get("id") or raw.get("image")
        if raw_image_id is None:
            continue
        image_id = normalize_image_id(str(raw_image_id))

        hus: List[HandlingUnit] = []

        if "handling_units" in raw and isinstance(raw["handling_units"], list):
            for hu in raw["handling_units"]:
                if not isinstance(hu, dict):
                    continue
                rows = _coerce_int(hu.get("rows"))
                cols = _coerce_int(hu.get("cols"))
                layers = _coerce_int(hu.get("layers"))
                total = _coerce_int(hu.get("total_packages"))
                if total is None:
                    total = _coerce_int(hu.get("num_packages"))
                if None in (rows, cols, layers, total):
                    continue
                hus.append(HandlingUnit(rows=rows, cols=cols, layers=layers, total_packages=total))

        else:
            rows = _coerce_int(raw.get("rows"))
            cols = _coerce_int(raw.get("cols"))
            layers = _coerce_int(raw.get("layers"))
            total = _coerce_int(raw.get("total_packages"))
            if total is None:
                total = _coerce_int(raw.get("num_packages"))
            if None not in (rows, cols, layers, total):
                hus.append(HandlingUnit(rows=rows, cols=cols, layers=layers, total_packages=total))

        items.append(PredictionItem(image_id=image_id, handling_units=hus))

    return items


def index_first_hu(items: Iterable[PredictionItem]) -> Dict[str, HandlingUnit]:
    """
    Cropped-only evaluation: use handling_units[0] if present.
    """
    out: Dict[str, HandlingUnit] = {}
    for item in items:
        if item.handling_units:
            out[item.image_id] = item.handling_units[0]
    return out

