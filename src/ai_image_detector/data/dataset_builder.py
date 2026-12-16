"""Reproducible stratified benchmark dataset builder from public Hugging Face datasets.

Downloads a balanced 600-image benchmark spanning authentic camera photographs
(MS-COCO via Defactify and Google DOCCI via OpenFake) and synthetic images across
two generator eras:
  - legacy_diffusion: Stable Diffusion 2.1 (n=75), SDXL (n=75)
  - modern_2025_2026: FLUX.2-klein-9B (n=50), Midjourney v7 (n=50), GPT-Image-1.5 (n=50)

Uses paginated Hugging Face datasets-server `/rows` calls with retry/backoff and
saves complete provenance metadata in data/manifest.csv.
"""

from __future__ import annotations

import csv
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"

DEFACTIFY_DATASET = "Rajarshi-Roy-research/Defactify_Image_Dataset"
DEFACTIFY_URL = "https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset"
DEFACTIFY_LICENSE = "Research / Academic (Defactify_Image_Dataset, Roy et al., 2026)"

OPENFAKE_DATASET = "ComplexDataLab/OpenFake"
OPENFAKE_URL = "https://huggingface.co/datasets/ComplexDataLab/OpenFake"
OPENFAKE_LICENSE = "Public research benchmark (ComplexDataLab/OpenFake, 2026)"

MANIFEST_COLUMNS = [
    "image_id",
    "filename",
    "label",
    "label_name",
    "generator_family",
    "generator_era",
    "dataset_name",
    "source_row_id",
    "source_url",
    "source_type",
    "license",
    "date_captured",
    "orig_width",
    "orig_height",
    "orig_format",
    "sha256",
    "split",
]


def _get_json_with_retry(
    session: requests.Session, url: str, params: dict[str, Any], retries: int = 5
) -> dict[str, Any]:
    for attempt in range(retries):
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(1.5 * (attempt + 1))
            continue
        resp.raise_for_status()
    resp.raise_for_status()
    return {}


def _download_bytes_with_retry(url: str, retries: int = 3) -> bytes:
    headers = {"User-Agent": "ai-image-detector-research-benchmark/0.2"}
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=25)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(1.0)
    raise RuntimeError(f"Failed to download {url}")


def _validate_and_save_raw(raw_bytes: bytes, dest_stem: Path) -> tuple[int, int, str, str, str]:
    """Verify payload decodes as a valid image >= 128 px and save raw bytes."""
    with Image.open(BytesIO(raw_bytes)) as img:
        img.load()
        fmt = (img.format or "PNG").upper()
        width, height = img.size
        if min(width, height) < 128:
            raise ValueError(f"Image too small ({width}x{height})")
    ext = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"
    final_path = dest_stem.with_suffix(ext)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_bytes(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    return width, height, fmt, sha256, final_path.name


def _collect_from_rows_stream(
    dataset: str,
    config: str,
    split: str,
    targets: dict[str, dict[str, Any]],
    match_fn,
    raw_dir: Path,
    dataset_url: str,
    dataset_license: str,
    capture_date: str,
    max_pages: int = 120,
    page_size: int = 100,
) -> list[dict[str, Any]]:
    """Scan paginated `/rows` once and fill all matching target buckets concurrently."""
    session = requests.Session()
    session.headers.update({"User-Agent": "ai-image-detector-research-benchmark/0.2"})

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in targets}
    seen_hashes: set[str] = set()
    offset = 0

    for page_idx in range(max_pages):
        if all(len(buckets[k]) >= int(targets[k]["count"]) for k in targets):
            break

        data = _get_json_with_retry(
            session,
            HF_ROWS_API,
            params={
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": page_size,
            },
        )
        rows = data.get("rows", [])
        if not rows:
            break
        offset += len(rows)

        candidates: list[tuple[str, str, str]] = []
        pending_need = {k: int(targets[k]["count"]) - len(buckets[k]) for k in targets}

        for item in rows:
            row = item["row"]
            matched = match_fn(row, item.get("row_idx", offset))
            if matched is None:
                continue
            bucket_key, img_url, source_row_id = matched
            if pending_need.get(bucket_key, 0) <= 0:
                continue
            candidates.append((bucket_key, img_url, source_row_id))
            pending_need[bucket_key] -= 1

        if not candidates:
            continue

        def _fetch_one(cand: tuple[str, str, str]):
            bkey, url, src_id = cand
            try:
                raw_bytes = _download_bytes_with_retry(url)
                return bkey, src_id, raw_bytes
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            fetched = list(pool.map(_fetch_one, candidates))

        for res in fetched:
            if res is None:
                continue
            bkey, src_id, raw_bytes = res
            if len(buckets[bkey]) >= int(targets[bkey]["count"]):
                continue
            sha_preview = hashlib.sha256(raw_bytes).hexdigest()
            if sha_preview in seen_hashes:
                continue
            meta = targets[bkey]
            img_id = f"{bkey}_{len(buckets[bkey]) + 1:03d}"
            try:
                w, h, fmt, sha, fname = _validate_and_save_raw(raw_bytes, raw_dir / img_id)
            except Exception:
                continue
            seen_hashes.add(sha)
            buckets[bkey].append(
                {
                    "image_id": img_id,
                    "filename": fname,
                    "label": int(meta["label"]),
                    "label_name": "ai" if int(meta["label"]) == 1 else "real",
                    "generator_family": bkey,
                    "generator_era": str(meta["era"]),
                    "dataset_name": dataset,
                    "source_row_id": src_id,
                    "source_url": dataset_url,
                    "source_type": "public_hf_dataset",
                    "license": dataset_license,
                    "date_captured": capture_date,
                    "orig_width": w,
                    "orig_height": h,
                    "orig_format": fmt,
                    "sha256": sha,
                    "split": "",
                }
            )

        if (page_idx + 1) % 5 == 0 or all(
            len(buckets[k]) >= int(targets[k]["count"]) for k in targets
        ):
            status = ", ".join(f"{k}={len(buckets[k])}/{targets[k]['count']}" for k in targets)
            print(f"  [{dataset} offset={offset}] {status}", flush=True)

    out: list[dict[str, Any]] = []
    for k in targets:
        out.extend(buckets[k])
    return out


def assign_stratified_splits(
    rows: list[dict[str, Any]], test_ratio: float = 0.4, seed: int = 42
) -> list[dict[str, Any]]:
    """Assign deterministic image-level train/test splits stratified by generator_family."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_group.setdefault(str(row["generator_family"]), []).append(row)

    for group_name in sorted(by_group):
        group_rows = by_group[group_name]
        idx = np.arange(len(group_rows))
        rng.shuffle(idx)
        n_test = max(1, int(round(len(group_rows) * test_ratio)))
        test_set = set(idx[:n_test].tolist())
        for i, row in enumerate(group_rows):
            row["split"] = "test" if i in test_set else "train"
    return rows


def build_benchmark_dataset(
    data_dir: Path,
    seed: int = 42,
    test_ratio: float = 0.4,
    scale: float = 1.0,
) -> Path:
    """Download the stratified 600-image benchmark and write data/manifest.csv."""
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    capture_date = date.today().isoformat()

    def _n(base: int) -> int:
        return max(2, int(round(base * scale)))

    # 1. Defactify_Image_Dataset: MS-COCO real + legacy diffusion (SD 2.1, SDXL).
    defactify_targets = {
        "real_coco": {"count": _n(150), "label": 0, "era": "real_camera"},
        "sd21": {"count": _n(75), "label": 1, "era": "legacy_diffusion"},
        "sdxl": {"count": _n(75), "label": 1, "era": "legacy_diffusion"},
    }
    label_b_map = {0: "real_coco", 1: "sd21", 2: "sdxl"}

    def _match_defactify(row: dict[str, Any], row_idx: int):
        lb = row.get("Label_B")
        if lb not in label_b_map:
            return None
        img_info = row.get("Image")
        if not isinstance(img_info, dict) or not img_info.get("src"):
            return None
        return label_b_map[lb], img_info["src"], f"defactify-test-{row_idx}"

    print("Collecting Defactify_Image_Dataset slices (real_coco, sd21, sdxl)...", flush=True)
    defactify_rows = _collect_from_rows_stream(
        dataset=DEFACTIFY_DATASET,
        config="default",
        split="test",
        targets=defactify_targets,
        match_fn=_match_defactify,
        raw_dir=raw_dir,
        dataset_url=DEFACTIFY_URL,
        dataset_license=DEFACTIFY_LICENSE,
        capture_date=capture_date,
        max_pages=60,
    )

    # 2. ComplexDataLab/OpenFake: Google DOCCI real + modern 2025-2026 generators.
    openfake_targets = {
        "real_docci": {"count": _n(150), "label": 0, "era": "real_camera"},
        "flux2_klein": {"count": _n(50), "label": 1, "era": "modern_2025_2026"},
        "midjourney_v7": {"count": _n(50), "label": 1, "era": "modern_2025_2026"},
        "gpt_image_1_5": {"count": _n(50), "label": 1, "era": "modern_2025_2026"},
    }
    openfake_model_map = {
        "docci": "real_docci",
        "flux.2-klein-9b": "flux2_klein",
        "midjourney-7": "midjourney_v7",
        "gpt-image-1.5": "gpt_image_1_5",
    }

    def _match_openfake(row: dict[str, Any], row_idx: int):
        if str(row.get("type", "")).lower() == "video":
            return None
        model_val = str(row.get("model", "")).strip()
        if model_val not in openfake_model_map:
            return None
        img_info = row.get("image")
        if not isinstance(img_info, dict) or not img_info.get("src"):
            return None
        src_id = str(row.get("row_id", f"openfake-test-{row_idx}"))
        return openfake_model_map[model_val], img_info["src"], src_id

    print("Collecting OpenFake slices (real_docci, flux2_klein, midjourney_v7, gpt_image_1_5)...", flush=True)
    openfake_rows = _collect_from_rows_stream(
        dataset=OPENFAKE_DATASET,
        config="core",
        split="test",
        targets=openfake_targets,
        match_fn=_match_openfake,
        raw_dir=raw_dir,
        dataset_url=OPENFAKE_URL,
        dataset_license=OPENFAKE_LICENSE,
        capture_date=capture_date,
        max_pages=80,
    )

    all_rows = defactify_rows + openfake_rows
    assign_stratified_splits(all_rows, test_ratio=test_ratio, seed=seed)

    manifest_path = data_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote manifest with {len(all_rows)} rows to {manifest_path}", flush=True)
    return manifest_path
