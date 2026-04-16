#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
OVR Ensemble Image Sorter
- Recursively scans subfolders for images (.jpg/.png/.tif/.bmp/.npy...)
- Loads your OVR ensemble from ensemble_manifest.json or ovr_index.json
- Runs GPU inference and sorts files into class-named folders
- Writes a CSV manifest of outputs for auditing

Designed to be run inside your NVIDIA PyTorch container where CUDA is available.
"""

import os
import re
import json
import math
import csv
import time
import shutil
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch

# ---- Import the model + preprocessing utilities from your training script ----
# This keeps inference consistent with training (resize/normalize/FFT channels/FNO support).
import Binary_Model_Test_V15_PyTorch as train


# ------------------------- Helpers: loading definitions -------------------------

def _read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_ovr_definition(path: str) -> Dict[str, Any]:
    """
    Supports:
      - ensemble_manifest.json  (format.name == 'ovr_ensemble_manifest')
      - ovr_index.json          (format.name == 'ovr_index')
    Returns a normalized dict:
      {
        "labels": [str, ...],
        "img_size": int,
        "thresholds": {label: float},
        "temperature": {label: float},
        "class_to_ckpts": {label: [ckpt_path, ...]},
        "tta_num": int,
        "tta_combine": str
      }
    """
    d = _read_json(path)
    fmt = (d.get("format") or {}).get("name", "")

    if fmt == "ovr_index":
        labels = [c["name"] for c in d.get("classes", [])]
        class_to_ckpts = {c["name"]: list(c.get("files", [])) for c in d.get("classes", [])}
        thresholds = d.get("thresholds", {}) or {}
        temperature = d.get("temperature", {}) or {}
        # img_size is not explicitly stored in ovr_index.json in your current script,
        # so we infer it from the first checkpoint we load later.
        return {
            "labels": labels,
            "img_size": None,
            "thresholds": thresholds,
            "temperature": temperature,
            "class_to_ckpts": class_to_ckpts,
            "tta_num": 1,
            "tta_combine": "uniform",
        }

    if fmt == "ovr_ensemble_manifest":
        labels = list(d.get("classes", []))
        img_size = int(d.get("img_size", 224))
        thresholds = d.get("thresholds", {}) or {}

        head_cal = d.get("head_calibration", {}) or {}
        # manifest stores per class temps under head_calibration.per_class
        per_class = head_cal.get("per_class", head_cal) or {}
        temperature = {k: float((per_class.get(k, {}) or {}).get("T", 1.0)) for k in labels}

        # group checkpoints by class
        class_to_ckpts: Dict[str, List[str]] = {}
        for m in d.get("models", []) or []:
            lbl = m["class"]
            class_to_ckpts.setdefault(lbl, []).append(m["path"])

        tta = d.get("tta", {}) or {}
        return {
            "labels": labels,
            "img_size": img_size,
            "thresholds": thresholds,
            "temperature": temperature,
            "class_to_ckpts": class_to_ckpts,
            "tta_num": int(tta.get("num_augmentations", 1)),
            "tta_combine": str(tta.get("combine", "uniform")),
        }

    raise ValueError(f"Unrecognized format.name in {path}: {fmt!r}")


# ------------------------- Helpers: file walking / naming -------------------------

def is_image_path(p: str) -> bool:
    return p.lower().endswith(train.IMG_EXTS)

def walk_images(root: str, max_files: int = 0) -> List[str]:
    out = []
    root = os.path.abspath(root)
    for dirpath, dirnames, filenames in os.walk(root):
        # skip hidden dirs by default
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if is_image_path(fp):
                out.append(fp)
                if max_files and len(out) >= max_files:
                    return out
    return out

def safe_folder_name(label: str, mode: str) -> str:
    """
    mode:
      - "label": keep as-is
      - "underscore": spaces -> underscores
      - "sanitize": keep letters/numbers/._- and replace others with _
    """
    if mode == "label":
        return label
    if mode == "underscore":
        return label.replace(" ", "_")
    if mode == "sanitize":
        s = re.sub(r"[^A-Za-z0-9._ -]+", "_", label)
        return s.replace(" ", "_")
    raise ValueError(f"Unknown folder mode: {mode}")


# ------------------------- Model loading and inference -------------------------

def load_models_for_ovr(defn: Dict[str, Any],
                        device: torch.device,
                        weights_dtype: str = "fp16",
                        compile_model: bool = False) -> Tuple[Dict[str, List[Tuple[torch.nn.Module, int]]], int]:
    """
    Returns:
      loaded[label] = [(model, in_ch), ...]   (one per fold checkpoint)
      img_size inferred from first checkpoint if not provided
    """
    loaded: Dict[str, List[Tuple[torch.nn.Module, int]]] = {}
    img_size = defn.get("img_size", None)

    for label in defn["labels"]:
        ckpts = defn["class_to_ckpts"].get(label, [])
        if not ckpts:
            continue
        loaded[label] = []
        for ckpt_path in ckpts:
            state = torch.load(ckpt_path, map_location="cpu")
            in_ch = int(state.get("in_ch", 3))
            if img_size is None:
                img_size = int(state.get("img_size", 224))

            model = train.OVRModel(
                backbone_name=str(state.get("backbone", "mbv3l")),
                use_fno=bool(state.get("use_fno", False)),
                in_ch=in_ch,
                fno_width=int(state.get("fno_w", 64)),
                fno_blocks=int(state.get("fno_b", 3)),
                fno_modes=int(state.get("fno_m", 16)),
            ).to(device)

            sd = train._clean_state_dict(state["state_dict"])
            model.load_state_dict(sd, strict=False)
            model.eval()

            if weights_dtype == "fp16":
                model = model.half()
            elif weights_dtype == "fp32":
                pass
            else:
                raise ValueError("weights_dtype must be fp16 or fp32")

            if compile_model and hasattr(torch, "compile"):
                try:
                    model = torch.compile(model, mode="max-autotune")
                except Exception:
                    # compilation is optional; ignore failures
                    pass

            loaded[label].append((model, in_ch))

    if img_size is None:
        raise RuntimeError("Could not infer img_size (no checkpoints loaded).")

    return loaded, int(img_size)

def tensor_from_arr(arr: np.ndarray, in_ch: int, img_size: int, dtype: torch.dtype) -> torch.Tensor:
    """
    Matches the training script’s preprocessing:
      - resize already done in train.read_stack
      - /255 scaling
      - ImageNet normalize RGB
      - if in_ch==6: append FFT spectrum channels standardized
    """
    # arr expected float32 HWC ~ [0..255] after train.read_stack
    if in_ch == 6:
        fft_img = train.compute_fft_features(arr)
        arr6 = np.concatenate([arr, fft_img], axis=-1)  # (H,W,6)
        t = torch.from_numpy(arr6.transpose(2, 0, 1)).float() / 255.0  # (6,H,W)
        rgb = train.imagenet_normalize(t[:3].unsqueeze(0)).squeeze(0)
        fft = (t[3:] - t[3:].mean()) / (t[3:].std() + 1e-6)
        x = torch.cat([rgb, fft], dim=0)  # (6,H,W)
    else:
        t = torch.from_numpy(arr.transpose(2, 0, 1)).float() / 255.0   # (3,H,W)
        x = train.imagenet_normalize(t.unsqueeze(0)).squeeze(0)        # (3,H,W)
    return x.to(dtype=dtype)

@torch.inference_mode()
def predict_batch(paths: List[str],
                  loaded: Dict[str, List[Tuple[torch.nn.Module, int]]],
                  labels: List[str],
                  temperature: Dict[str, float],
                  thresholds: Dict[str, float],
                  img_size: int,
                  device: torch.device,
                  tta_num: int = 1,
                  tta_combine: str = "uniform") -> List[Dict[str, Any]]:
    """
    Predicts top-1 per path.
    Returns list of dicts with details for sorting/auditing.
    """
    # Determine required channels among all models
    required_in_ch = sorted({in_ch for lst in loaded.values() for (_, in_ch) in lst})
    use_fp16 = next(iter(next(iter(loaded.values()))))[0].parameters().__next__().dtype == torch.float16
    x_dtype = torch.float16 if use_fp16 else torch.float32

    # Pre-read all arrays once (I/O bound)
    arrs: List[Optional[np.ndarray]] = []
    for p in paths:
        a = train.read_stack(p, img_size)
        arrs.append(a)

    # Build tensors for each required in_ch
    # If both 3 and 6 are needed, compute both; otherwise only compute what you need.
    tensors_by_in_ch: Dict[int, torch.Tensor] = {}
    for in_ch in required_in_ch:
        xs = []
        for a in arrs:
            if a is None:
                a = np.zeros((img_size, img_size, 3), np.float32)
            xs.append(tensor_from_arr(a, in_ch=in_ch, img_size=img_size, dtype=x_dtype))
        tensors_by_in_ch[in_ch] = torch.stack(xs, dim=0).to(device, non_blocking=True)

    # Compute per-class probs (B, L) by averaging over fold models
    B = len(paths)
    L = len(labels)
    probs = torch.zeros((B, L), device="cpu", dtype=torch.float32)

    for j, lbl in enumerate(labels):
        fold_models = loaded.get(lbl, [])
        if not fold_models:
            continue
        T = float(temperature.get(lbl, 1.0))
        fold_ps = []
        for model, in_ch in fold_models:
            x = tensors_by_in_ch[in_ch]
            # AMP autocast for speed on GPU
            with torch.autocast(device_type="cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                z, _ = model(x)
            z = z.detach().float().cpu().view(-1).numpy()
            # temperature-scaled sigmoid
            z = np.clip(z, -60, 60)
            p = 1.0 / (1.0 + np.exp(-z / max(T, 1e-6)))
            fold_ps.append(p)

        p_mean = np.mean(np.stack(fold_ps, axis=0), axis=0).astype(np.float32)
        probs[:, j] = torch.from_numpy(p_mean)

    # Decide label per sample using thresholds + argmax
    results = []
    for i, pth in enumerate(paths):
        row = probs[i].numpy()
        # determine which classes pass their thresholds
        pass_mask = []
        for j, lbl in enumerate(labels):
            thr = float(thresholds.get(lbl, 0.5))
            pass_mask.append(row[j] >= thr)
        pass_mask = np.array(pass_mask, dtype=bool)

        top_idx = int(np.argmax(row))
        top_lbl = labels[top_idx]
        top_p = float(row[top_idx])
        top_thr = float(thresholds.get(top_lbl, 0.5))
        top_pass = bool(pass_mask[top_idx])

        # Also keep top-3 for review
        top3_idx = np.argsort(-row)[:3].tolist()
        top3 = [(labels[k], float(row[k]), float(thresholds.get(labels[k], 0.5))) for k in top3_idx]

        results.append({
            "path": pth,
            "pred_label": top_lbl,
            "pred_prob": top_p,
            "pred_threshold": top_thr,
            "pred_pass": top_pass,
            "top3": top3,
        })
    return results


# ------------------------- Main sorting loop -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--definition", required=True,
                    help="Path to ensemble_manifest.json OR ovr_index.json")
    ap.add_argument("--input_root", required=True,
                    help="Root folder to scan recursively for images")
    ap.add_argument("--output_root", required=True,
                    help="Root folder where sorted images will be written")
    ap.add_argument("--mode", choices=["copy", "move"], default="copy",
                    help="Whether to copy or move files into output folders")
    ap.add_argument("--folder_mode", choices=["label", "underscore", "sanitize"], default="label",
                    help="How to name class folders on disk")
    ap.add_argument("--unknown_policy", choices=["unknown", "argmax"], default="unknown",
                    help="If the top class does not pass threshold: route to UNKNOWN/ or still use argmax")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_files", type=int, default=0,
                    help="Optional limit for debugging; 0 means no limit")
    ap.add_argument("--weights_dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--csv_out", default="sort_results.csv")
    args = ap.parse_args()

    device = train.device  # your training script enforces CUDA availability
    defn = load_ovr_definition(args.definition)

    loaded, img_size = load_models_for_ovr(
        defn=defn,
        device=device,
        weights_dtype=args.weights_dtype,
        compile_model=args.compile
    )

    # Fill in img_size if ovr_index.json was used
    defn["img_size"] = int(defn["img_size"] or img_size)

    labels = sorted(list(loaded.keys()))
    if not labels:
        raise RuntimeError("No labels/models loaded. Check your definition file and ckpt paths.")

    tta_num = int(defn.get("tta_num", 1))
    tta_combine = str(defn.get("tta_combine", "uniform"))

    # Scan files
    all_files = walk_images(args.input_root, max_files=args.max_files)
    if not all_files:
        print("No images found under:", args.input_root)
        return

    out_root = os.path.abspath(args.output_root)
    Path(out_root).mkdir(parents=True, exist_ok=True)

    csv_path = os.path.join(out_root, args.csv_out)
    print(f"Found {len(all_files)} files. Writing CSV to: {csv_path}")
    print(f"Labels loaded ({len(labels)}): {labels}")
    print(f"Using img_size={defn['img_size']}  batch_size={args.batch_size}  weights_dtype={args.weights_dtype}")

    t0 = time.time()
    n_done = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["src_path", "dst_path", "pred_label", "pred_prob", "pred_threshold", "pred_pass",
                    "top1", "top1_p", "top1_thr", "top2", "top2_p", "top2_thr", "top3", "top3_p", "top3_thr"])

        for i in range(0, len(all_files), args.batch_size):
            batch_paths = all_files[i:i+args.batch_size]
            preds = predict_batch(
                paths=batch_paths,
                loaded=loaded,
                labels=labels,
                temperature=defn["temperature"],
                thresholds=defn["thresholds"],
                img_size=defn["img_size"],
                device=device,
                tta_num=tta_num,
                tta_combine=tta_combine
            )

            for r in preds:
                src = r["path"]
                rel = os.path.relpath(src, start=os.path.abspath(args.input_root))

                label = r["pred_label"]
                if args.unknown_policy == "unknown" and (not r["pred_pass"]):
                    label_for_disk = "UNKNOWN"
                else:
                    label_for_disk = safe_folder_name(label, args.folder_mode)

                dst = os.path.join(out_root, label_for_disk, rel)
                Path(os.path.dirname(dst)).mkdir(parents=True, exist_ok=True)

                if args.mode == "move":
                    shutil.move(src, dst)
                else:
                    shutil.copy2(src, dst)

                top3 = r["top3"]
                w.writerow([
                    src, dst, r["pred_label"], f"{r['pred_prob']:.6f}",
                    f"{r['pred_threshold']:.6f}", int(r["pred_pass"]),
                    top3[0][0], f"{top3[0][1]:.6f}", f"{top3[0][2]:.6f}",
                    top3[1][0], f"{top3[1][1]:.6f}", f"{top3[1][2]:.6f}",
                    top3[2][0], f"{top3[2][1]:.6f}", f"{top3[2][2]:.6f}",
                ])
                n_done += 1

            if (i // args.batch_size) % 10 == 0:
                elapsed = time.time() - t0
                print(f"Processed {n_done}/{len(all_files)} files in {elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"Done. Sorted {n_done} files in {elapsed:.1f}s. Output root: {out_root}")


if __name__ == "__main__":
    main()
