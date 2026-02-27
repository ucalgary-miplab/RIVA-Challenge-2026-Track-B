#!/usr/bin/env python
"""
Run optimized inference for each subclass (NILM, HSIL, SCC, etc.) by splitting images
into groups and applying class-specific TTA and NMS thresholds.
Finally merges and refines detections.
"""
import os
import shutil
import argparse
import subprocess
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torchvision.ops import nms
from concurrent.futures import ThreadPoolExecutor

# Project root setup
PROJECT_ROOT = Path(__file__).parent.parent

# --- CONFIGURATION (Based on Grid Search) ---
# Each subclass gets its own optimized settings
# SUBCLASS_CONFIGS = {
#     'NILM':      {'tta': 'none',     'iou': 0.85, 'conf': 0.001},
#     'HSIL':      {'tta': 'none',     'iou': 0.60, 'conf': 0.001},
#     'SCC':       {'tta': 'rot_flip', 'iou': 0.60, 'conf': 0.001},
#     'ASCH':      {'tta': 'none',     'iou': 0.77, 'conf': 0.001},
#     'LSIL':      {'tta': 'rot_flip', 'iou': 0.60, 'conf': 0.001},
#     'HSIL_LSIL': {'tta': 'none',     'iou': 0.70, 'conf': 0.001},
#     'ASCUS':     {'tta': 'rot_flip', 'iou': 0.60, 'conf': 0.001},
#     'ENDO':      {'tta': 'none',     'iou': 0.70, 'conf': 0.001}, # Default
#     'INFL':      {'tta': 'none',     'iou': 0.70, 'conf': 0.001}, # Default
#     'DEFAULT':   {'tta': 'none',     'iou': 0.70, 'conf': 0.001}  # Fallback
# }

# SUBCLASS_CONFIGS = {
#     'NILM':      {'tta': 'none',     'iou': 0.85, 'conf': 0.001},
#     'HSIL':      {'tta': 'flip_only',     'iou': 0.60, 'conf': 0.001},
#     'SCC':       {'tta': 'rot_flip_scale', 'iou': 0.77, 'conf': 0.001},
#     'ASCH':      {'tta': 'none',     'iou': 0.77, 'conf': 0.001},
#     'LSIL':      {'tta': 'rot_flip_scale', 'iou': 0.77, 'conf': 0.001},
#     'HSIL_LSIL': {'tta': 'none',     'iou': 0.70, 'conf': 0.001},
#     'ASCUS':     {'tta': 'd4_clahe_scale', 'iou': 0.6, 'conf': 0.001},
#     'ENDO':      {'tta': 'none',     'iou': 0.70, 'conf': 0.001}, # Default
#     'INFL':      {'tta': 'none',     'iou': 0.70, 'conf': 0.001}, # Default
#     'DEFAULT':   {'tta': 'none',     'iou': 0.70, 'conf': 0.001}  # Fallback
# }

# Default model for "Other" classes
EP9_MODEL = "/data/Projects/RIVA-Challenge/riva-challenge/yolo11x_riva_finetune_10epoch/weights/epoch9.pt"
BASE_MODEL = "/data/Projects/RIVA-Challenge/riva-challenge/yolo11x_riva_finetune_10epoch/weights/epoch7.pt"
# BASE_MODEL = "/data/Projects/RIVA-Challenge/riva-challenge/riva-challenge/yolo11x_focused_patch_aware_v2/weights/epoch4.pt"
SCC_MODEL = "/data/Projects/RIVA-Challenge/riva-challenge/yolo11x_scc_finetune/weights/epoch5.pt"
HSIL_MODEL = "/data/Projects/RIVA-Challenge/riva-challenge/yolo11x_hsil_finetune/weights/epoch0.pt"

SUBCLASS_CONFIGS = {
    'HSIL':      {'model': BASE_MODEL, 'tta': 'flip_only',     'iou': 0.6, 'conf': 0.001},
    'SCC':       {'model': BASE_MODEL, 'tta': 'rot_flip_scale', 'iou': 0.6 , 'conf': 0.001, 'use_dynamic_iou': False},
    'LSIL':      {'model': BASE_MODEL, 'tta': 'rot_flip_scale', 'iou': 0.77, 'conf': 0.001, 'use_dynamic_iou': False},
    'ASCUS':     {'model': BASE_MODEL, 'tta': 'd4_clahe_scale', 'iou': 0.6, 'conf': 0.001},
    'DEFAULT':   {'model': EP9_MODEL, 'tta': 'd4_clahe_scale', 'iou': 0.77, 'conf': 0.001}
}

KNOWN_SUBGROUPS = list(SUBCLASS_CONFIGS.keys())

def apply_dynamic_nms(df, base_iou=0.77, alpha=0.0005, ref_density=268):
    """Apply density-based NMS per image."""
    results = []
    for filename in df['image_filename'].unique():
        img_df = df[df['image_filename'] == filename]
        
        # Mapping: high density -> lower IoU (stricter)
        density = len(img_df)
        iou_thresh = base_iou - alpha * (density - ref_density)
        iou_thresh = float(np.clip(iou_thresh, 0.3, 0.95))
        
        boxes = []
        for _, row in img_df.iterrows():
            cx, cy, w, h = row['x'], row['y'], row['width'], row['height']
            boxes.append([cx - w/2, cy - h/2, cx + w/2, cy + h/2])
        
        if not boxes:
            continue
            
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(img_df['conf'].values, dtype=torch.float32)
        
        keep = nms(boxes_tensor, scores_tensor, iou_thresh)
        results.append(img_df.iloc[keep.numpy()])
        
    return pd.concat(results) if results else pd.DataFrame()

def get_subgroup(filename):
    """Extract subgroup from filename."""
    stem = Path(filename).stem.upper()
    for sg in KNOWN_SUBGROUPS:
        # Match longest prefixes first (e.g. HSIL_LSIL before HSIL)
        if stem.startswith(sg + '_') or stem == sg:
            return sg
    return 'DEFAULT'

def run_inference_job(job_args):
    """Worker function for parallel inference."""
    subclass, img_dir, _, config, output_csv, batch_size = job_args
    
    # Use config-specific model (override passed global model arg)
    if config:
        model_path = config.get('model', job_args[2])
    else:
        model_path = job_args[2]
        # Create a default config if None
        config = {'tta': 'none', 'iou': 0.70, 'conf': 0.001}
    
    cmd = [
        "python", str(PROJECT_ROOT / "scripts/infer.py"),
        "--model", model_path,
        "--test-dir", str(img_dir),
        "--img-size", "1024",
        "--conf", str(config['conf']),
        "--iou", str(config['iou']),
        "--fixed-size", "100",
        "--ensemble-method", "nms",
        "--output", str(output_csv),
        "--batch-size", str(job_args[5])
    ]
    
    if config['tta'] != 'none':
        cmd.extend(["--tta-method", config['tta']])
        
    log_file = output_csv.with_suffix('.log')
    print(f"[{subclass}] Starting inference... (Model={Path(model_path).name}, TTA={config['tta']}, IoU={config['iou']})")
    
    with open(log_file, 'w') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    
    print(f"[{subclass}] Inference complete.")
    return output_csv

def main():
    parser = argparse.ArgumentParser(description="Run split inference for RIVA challenge")
    parser.add_argument("--img-dir", required=True, help="Input image directory")
    parser.add_argument("--model", required=True, help="Path to best model (epoch7 or specialist)")
    parser.add_argument("--output", required=True, help="Final output CSV path")
    parser.add_argument("--tmp-dir", default="/tmp/riva_split_inference", help="Temp dir for splits")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (default: 1 for safety)")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for each inference job")
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    tmp_dir = Path(args.tmp_dir)
    final_output = Path(args.output)
    
    # 1. Clean and Setup Temp Dirs
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    
    preds_dir = tmp_dir / "predictions"
    preds_dir.mkdir()

    # 2. Split Images
    print(f"Splitting images from {img_dir} into {tmp_dir}...")
    file_counts = {}
    
    for img_file in img_dir.glob("*.png"):
        sub = get_subgroup(img_file.name)
        sub_dir = tmp_dir / sub
        sub_dir.mkdir(exist_ok=True)
        
        # Symlink
        dest = sub_dir / img_file.name
        if not dest.exists():
            os.symlink(img_file, dest)
            
        file_counts[sub] = file_counts.get(sub, 0) + 1
        
    print("Split counts:")
    for sub, count in file_counts.items():
        print(f"  {sub}: {count}")

    # 3. Launch Inference
    jobs = []
    for sub in file_counts.keys():
        config = SUBCLASS_CONFIGS.get(sub)
        sub_preds_csv = preds_dir / f"{sub}.csv"
        jobs.append((sub, tmp_dir / sub, args.model, config, sub_preds_csv, args.batch_size))
    
    print(f"\nLaunching {len(jobs)} inference jobs using {args.workers} workers...")
    csv_files = []
    
    # Use ThreadPool to launch subprocesses (since subprocess works in background effectively)
    # But for heavy GPU load, maybe sequential or limited concurrency is better.
    # GPU VRAM might be issue if 8 jobs run at once.
    # Args.workers default 4.
    
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(run_inference_job, jobs)
        csv_files = list(results)

    # 4. Merge Results
    print("\nMerging predictions...")
    dfs = []
    for csv_f, job in zip(csv_files, jobs):
        subclass = job[0]
        config = job[3]
        
        if csv_f.exists():
            try:
                df = pd.read_csv(csv_f)
                
                # Apply Dynamic IoU if configured
                if config and config.get('use_dynamic_iou'):
                    print(f"  [{subclass}] Applying Image-wise Dynamic NMS...")
                    df = apply_dynamic_nms(df)
                
                dfs.append(df)
            except Exception as e:
                print(f"Warning: Failed to read {csv_f}: {e}")
                
    if not dfs:
        print("Error: No predictions generated!")
        return

    merged_df = pd.concat(dfs, ignore_index=True)
    merged_path = preds_dir / "merged.csv"
    merged_df['id'] = range(len(merged_df))
    merged_df.to_csv(merged_path, index=False)
    print(f"Merged CSV saved to {merged_path} ({len(merged_df)} detections)")

    # 5. Refine (Nucleus Centering)
    print("\nRefining detections (Nucleus Centering)...")
    refine_cmd = [
        "python", str(PROJECT_ROOT / "scripts/refine_detections.py"),
        "--csv", str(merged_path),
        "--img-dir", str(img_dir),
        "--output", str(final_output),
        "--center-on-nucleus",
        "--max-shift", "5"
    ]
    subprocess.run(refine_cmd, check=True)
    
    print(f"\nProcess Complete! Final submission: {final_output}")

if __name__ == "__main__":
    main()
