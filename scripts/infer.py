#!/usr/bin/env python
import os
import sys
from pathlib import Path

# Add project root to sys.path to enable loading models trained with 'src' modules
# scripts/infer.py -> .../scripts/infer.py -> .../ (ROOT)
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import cv2
import torch
import numpy as np
from torchvision.ops import nms
from ultralytics import YOLO, RTDETR

CLASS_NAMES = ['NILM', 'ENDO', 'INFL', 'ASCUS', 'LSIL', 'HSIL', 'ASCH', 'SCC']

# Computed from training data analysis
# Group Name -> [Count for Class 0, Count for Class 1, ..., Count for Class 7]
# Classes: NILM, ENDO, INFL, ASCUS, LSIL, HSIL, ASCH, SCC
PRIOR_COUNTS = {
    'ASCH':  [374, 4, 380, 11, 132, 36, 11, 1],
    'ASCUS': [100, 7, 537, 24, 195, 57, 15, 8],
    'HSIL':  [1106, 173, 1494, 54, 642, 599, 147, 801],
    'LSIL':  [2436, 457, 2248, 125, 689, 314, 93, 67],
    'NILM':  [61, 7, 24, 3, 20, 12, 1, 7],
    'SCC':   [25, 14, 44, 6, 11, 267, 43, 250]
}

def get_prior_dist(group_name):
    """Returns probability distribution for a given group."""
    if group_name not in PRIOR_COUNTS:
        return None
    counts = np.array(PRIOR_COUNTS[group_name], dtype=np.float32)
    total = counts.sum()
    if total == 0:
        return None
    return counts / total


def find_nucleus_center(crop, max_shift=20):
    """
    Heuristically find the center of the nucleus (dark blob) in the crop.
    Returns (cx, cy) in crop coordinates, or None if no suitable nucleus found.
    """
    if crop is None or crop.size == 0:
        return None

    h, w = crop.shape[:2]
    crop_cx, crop_cy = w / 2, h / 2
    
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Nuclei are dark purple/blue against lighter cytoplasm/background
    # Invert so nuclei become bright
    inv = cv2.bitwise_not(gray)

    # Thresholding
    # Adaptive thresholding or simple Otsu?
    # Otsu is good for bimodal (fg/bg). Cells are often multimodal (cyto, nuc, bg).
    # Let's try Otsu on the inverted image.
    try:
         # Blur slightly to reduce noise
        blurred = cv2.GaussianBlur(inv, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    except Exception:
        return None

    # Morphological opening to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Filter contours
    # We want a blob that is:
    # 1. Reasonably sized (not a speck, not the whole image)
    # 2. Close to the center of the crop (since the detector likely centered on the cell)
    
    best_cnt = None
    best_dist = float('inf')
    
    # Heuristic parameters
    min_area = 50   # roughly 7x7 pixels
    max_area = w * h * 0.4 # reduced from 0.5 to exclude massive overlaps

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
            
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
            
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        
        # Distance to crop center
        dist = np.hypot(cx - crop_cx, cy - crop_cy)
        
        # Filter by Max Shift immediately
        if max_shift is not None and dist > max_shift:
             continue
        
        # Identify the "main" nucleus. 
        # Closest valid blob to center.
        if dist < best_dist:
            best_dist = dist
            best_cnt = (cx, cy)

    return best_cnt


def normalize_image(img):
    """
    Min-Max normalization to stretch contrast to 0-255.
    """
    return cv2.normalize(img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

def get_tiles(img, tile_size=512, stride=256):
    h, w = img.shape[:2]
    tiles = []
    coords = []
    
    x_steps = list(range(0, w - tile_size + 1, stride))
    if x_steps[-1] + tile_size < w:
        x_steps.append(w - tile_size)
        
    y_steps = list(range(0, h - tile_size + 1, stride))
    if y_steps[-1] + tile_size < h:
        y_steps.append(h - tile_size)
    
    x_steps = sorted(list(set(x_steps)))
    y_steps = sorted(list(set(y_steps)))
    
    for y in y_steps:
        for x in x_steps:
            tile = img[y:y+tile_size, x:x+tile_size]
            tiles.append(tile)
            coords.append((x, y))
            
    return tiles, coords

def apply_clahe(img, tile_grid_size=(4,4), clip_limit=2.0):
    """
    Apply CLAHE to L-channel of LAB image.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    # Apply gains
    # h = h * h_gain # Skip Hue for safety or small jitter
    s = s.astype(np.float32) * s_gain
    v = v.astype(np.float32) * v_gain
    
    # Clip
    s = np.clip(s, 0, 255).astype(np.uint8)
    v = np.clip(v, 0, 255).astype(np.uint8)
    
    hsv_aug = cv2.merge((h, s, v))
    return cv2.cvtColor(hsv_aug, cv2.COLOR_HSV2BGR)

def get_d4_transforms(img0):
    H_orig, W_orig = img0.shape[:2]
    transforms = []
    
    # 1. Original
    transforms.append({
        'name': 'orig',
        'img': img0,
        'inv': lambda b, h, w, ho, wo: b
    })
    
    # 2. Rot 90 CW
    transforms.append({
        'name': 'rot90',
        'img': cv2.rotate(img0, cv2.ROTATE_90_CLOCKWISE),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            b[:, 1],          # x1 = y1'
            ho - b[:, 2],     # y1 = ho - x2'
            b[:, 3],          # x2 = y2'
            ho - b[:, 0]      # y2 = ho - x1'
        ], dim=1)
    })
    
    # 3. Rot 180
    transforms.append({
        'name': 'rot180',
        'img': cv2.rotate(img0, cv2.ROTATE_180),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            wo - b[:, 2],     # x1 = wo - x2'
            ho - b[:, 3],     # y1 = ho - y2'
            wo - b[:, 0],     # x2 = wo - x1'
            ho - b[:, 1]      # y2 = ho - y1'
        ], dim=1)
    })
    
    # 4. Rot 270 CW
    transforms.append({
        'name': 'rot270',
        'img': cv2.rotate(img0, cv2.ROTATE_90_COUNTERCLOCKWISE),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            wo - b[:, 3],     # x1 = wo - y2'
            b[:, 0],          # y1 = x1'
            wo - b[:, 1],     # x2 = wo - y1'
            b[:, 2]           # y2 = x2'
        ], dim=1)
    })
    
    # 5. Flip LR
    transforms.append({
        'name': 'flip_lr',
        'img': cv2.flip(img0, 1),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            wo - b[:, 2],
            b[:, 1],
            wo - b[:, 0],
            b[:, 3]
        ], dim=1)
    })
    
    # 6. Flip UD
    transforms.append({
        'name': 'flip_ud',
        'img': cv2.flip(img0, 0),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            b[:, 0],
            ho - b[:, 3],
            b[:, 2],
            ho - b[:, 1]
        ], dim=1)
    })
    
    # 7. Rot 90 + Flip LR
    img_flr = cv2.flip(img0, 1)
    transforms.append({
        'name': 'rot90_fliplr',
        'img': cv2.rotate(img_flr, cv2.ROTATE_90_CLOCKWISE),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            wo - b[:, 3],     # x1 = wo - y2'
            ho - b[:, 2],     # y1 = ho - x2'
            wo - b[:, 1],     # x2 = wo - y1'
            ho - b[:, 0]      # y2 = ho - x1'
        ], dim=1)
    })
    
    # 8. Rot 270 + Flip LR
    transforms.append({
        'name': 'rot270_fliplr',
        'img': cv2.rotate(img_flr, cv2.ROTATE_90_COUNTERCLOCKWISE),
        'inv': lambda b, h, w, ho, wo: torch.stack([
            b[:, 1],          # x1 = y1'
            b[:, 0],          # y1 = x1'
            b[:, 3],          # x2 = y2'
            b[:, 2]           # y2 = x2'
        ], dim=1)
    })
    
    return transforms


def get_multi_scale_transforms(img0, scales=[0.5, 0.75, 1.0, 1.25, 1.5]):
    H_orig, W_orig = img0.shape[:2]
    transforms = []
    
    for s in scales:
        if s == 1.0:
            transforms.append({
                'name': 'scale_1.0',
                'img': img0,
                'inv': lambda b, h, w, ho, wo: b
            })
            continue
            
        new_w = int(W_orig * s)
        new_h = int(H_orig * s)
        img_s = cv2.resize(img0, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        transforms.append({
            'name': f'scale_{s}',
            'img': img_s,
            'inv': lambda b, h, w, ho, wo, s=s: b / s
        })
        
    return transforms



def weighted_boxes_fusion_pure_python(boxes_list, scores_list, labels_list, weights=None, iou_thr=0.55, skip_box_thr=0.0):
    """
    Pure Python implementation of Weighted Boxes Fusion.
    boxes_list: list of np.arrays [[x1, y1, x2, y2], ...] normalized 0-1
    scores_list: list of np.arrays [0.9, 0.8, ...]
    labels_list: list of np.arrays [0, 1, ...]
    """
    if weights is None:
        weights = np.ones(len(boxes_list))
    if len(weights) != len(boxes_list):
        print("Warning: weights size does not match boxes_list size")
        weights = np.ones(len(boxes_list))

    # Flatten inputs
    overall_boxes = []
    for i in range(len(boxes_list)):
        for j in range(len(boxes_list[i])):
            if scores_list[i][j] < skip_box_thr:
                continue
            box = boxes_list[i][j]
            score = scores_list[i][j]
            label = labels_list[i][j]
            overall_boxes.append({
                'box': box,
                'score': score,
                'label': label,
                'weight': weights[i],
                'index': i
            })

    overall_boxes = sorted(overall_boxes, key=lambda x: x['score'], reverse=True)
    
    clusters = [] 

    for item in overall_boxes:
        box = item['box']
        label = item['label']
        
        found_cluster = False
        for cluster in clusters:
            if cluster['label'] != label:
                continue
            
            avg_box = cluster['avg_box']
            
            # IoU calculation
            xA = max(box[0], avg_box[0])
            yA = max(box[1], avg_box[1])
            xB = min(box[2], avg_box[2])
            yB = min(box[3], avg_box[3])
            
            interArea = max(0, xB - xA) * max(0, yB - yA)
            boxArea = (box[2] - box[0]) * (box[3] - box[1])
            avgBoxArea = (avg_box[2] - avg_box[0]) * (avg_box[3] - avg_box[1])
            
            iou = interArea / float(boxArea + avgBoxArea - interArea + 1e-6)
            
            if iou > iou_thr:
                cluster['boxes'].append(box)
                cluster['scores'].append(item['score'])
                cluster['weights'].append(item['weight'])
                
                # Recalculate avg_box
                c_boxes = np.array(cluster['boxes'])
                c_scores = np.array(cluster['scores'])
                
                cluster['avg_box'] = np.average(c_boxes, axis=0, weights=c_scores)
                
                found_cluster = True
                break
        
        if not found_cluster:
            new_cluster = {
                'label': label,
                'boxes': [box],
                'scores': [item['score']],
                'weights': [item['weight']],
                'avg_box': box
            }
            clusters.append(new_cluster)

    # Calculate final boxes
    out_boxes = []
    out_scores = []
    out_labels = []
    
    for cluster in clusters:
        N = len(boxes_list)
        final_score = sum(cluster['scores']) / N
        final_score = min(final_score, 1.0)
        
        out_boxes.append(cluster['avg_box'])
        out_scores.append(final_score)
        out_labels.append(cluster['label'])
        
    return np.array(out_boxes), np.array(out_scores), np.array(out_labels)

def consensus_voting(boxes_list, scores_list, labels_list, iou_thr=0.5, vote_thr=3):
    """
    Consensus Voting: Only keep boxes that appear in at least 'vote_thr' models.
    """
    # Flatten inputs
    overall_boxes = []
    for i in range(len(boxes_list)):
        for j in range(len(boxes_list[i])):
            box = boxes_list[i][j]
            score = scores_list[i][j]
            label = labels_list[i][j]
            overall_boxes.append({
                'box': box,
                'score': score,
                'label': label,
                'model_idx': i
            })

    overall_boxes = sorted(overall_boxes, key=lambda x: x['score'], reverse=True)
    clusters = [] 

    for item in overall_boxes:
        box = item['box']
        label = item['label']
        model_idx = item['model_idx']
        
        found_cluster = False
        for cluster in clusters:
            if cluster['label'] != label:
                continue
            
            avg_box = cluster['avg_box']
            
            xA = max(box[0], avg_box[0])
            yA = max(box[1], avg_box[1])
            xB = min(box[2], avg_box[2])
            yB = min(box[3], avg_box[3])
            
            interArea = max(0, xB - xA) * max(0, yB - yA)
            boxArea = (box[2] - box[0]) * (box[3] - box[1])
            avgBoxArea = (avg_box[2] - avg_box[0]) * (avg_box[3] - avg_box[1])
            
            iou = interArea / float(boxArea + avgBoxArea - interArea + 1e-6)
            
            if iou > iou_thr:
                cluster['boxes'].append(box)
                cluster['scores'].append(item['score'])
                cluster['model_indices'].add(model_idx)
                
                c_boxes = np.array(cluster['boxes'])
                cluster['avg_box'] = np.mean(c_boxes, axis=0)
                
                found_cluster = True
                break
        
        if not found_cluster:
            clusters.append({
                'label': label,
                'boxes': [box],
                'scores': [item['score']],
                'model_indices': {model_idx},
                'avg_box': box
            })

    out_boxes = []
    out_scores = []
    out_labels = []
    
    for cluster in clusters:
        votes = len(cluster['model_indices'])
        if votes >= vote_thr:
            out_boxes.append(cluster['avg_box'])
            out_scores.append(np.mean(cluster['scores']))
            out_labels.append(cluster['label'])
            
    if len(out_boxes) == 0:
        return np.array([]), np.array([]), np.array([])
        
    return np.array(out_boxes), np.array(out_scores), np.array(out_labels)


def predict_in_batches(model, images, batch_size, **kwargs):
    """
    Run inference in batches to avoid OOM.
    """
    results = []
    for i in range(0, len(images), batch_size):
        batch = images[i:i+batch_size]
        batch_results = model.predict(batch, **kwargs)
        results.extend(batch_results)
    return results


def generate_submission(
    model_path: list, # Changed to list
    test_dir: str,
    output_path: str,
    img_size: int = 1024,
    conf_thres: float = 0.05,
    iou_thres: float = 0.45,
    device: str = 'cuda',
    save_txt: bool = False,
    fixed_size: int = None,
    force_single_cls: bool = False,
    augment: bool = False,
    tta_method: str = None,
    do_normalize: bool = False,
    # wbf: bool = False,  <-- Replaced/Augmented by ensemble_method
    ensemble_method: str = 'nms',
    vote_thresh: int = 3,
    soft_nms: bool = False, # Deprecated/Secondary
    filename_prior: bool = False,
    prior_boost: float = 1.25,
    center_on_nucleus: bool = False,
    model_weights: list = None,
    max_shift: float = 20.0,
    batch_size: int = 16,
    max_det: int = 300
):
    models = []
    
    # Handle single path or list
    if isinstance(model_path, str):
        model_paths = [model_path]
    else:
        model_paths = model_path

    # Expand directories
    final_model_paths = []
    for p in model_paths:
        path_obj = Path(p)
        if path_obj.is_dir():
            print(f"Expanding directory: {p}")
            # Recursively find all best.pt files, fallback to all .pt
            found = sorted(list(path_obj.glob("**/*.pt")))
            if not found:
                print(f"Warning: No .pt files found in {p}")
            for f in found:
                # Optional: Filter for 'best.pt' if multiple exist to pick best one?
                # For now let's just use what is given.
                final_model_paths.append(str(f))
        else:
            final_model_paths.append(str(p))

    print(f"Loading {len(final_model_paths)} models...")
    for mp in final_model_paths:
        print(f"  - {mp}")
        if 'rtdetr' in mp.lower():
            m = RTDETR(mp)
        else:
            m = YOLO(mp)
        models.append(m)
        
    if not models:
        print("Error: No models loaded!")
        return

    print(f"Device: {device}")
    print(f"Confidence threshold: {conf_thres}")
    print(f"IoU threshold: {iou_thres}")
    print(f"Ensemble Method: {ensemble_method.upper()}")
    if ensemble_method == 'voting':
        print(f"Vote Threshold: {vote_thresh}/{len(models)}")
    
    if fixed_size:
        print(f"Forcing fixed box size: {fixed_size}x{fixed_size}")
    if force_single_cls:
        print("Forcing all classes to 0")
    
    if tta_method:
        print(f"TTA Mode: {tta_method}")
        augment = False
    elif augment:
        print("TTA Mode: Default")
    
    if do_normalize:
        print("Enabled Min-Max Normalization")
    

    
    if filename_prior:
        print(f"Enabled Filename Prior (Boost factor: {prior_boost})")

    if center_on_nucleus:
        print(f"Enabled Nucleus Centering Heuristic (Max shift: {max_shift}px)")
    
    test_path = Path(test_dir)
    test_images = sorted([
        f for f in test_path.iterdir()
        if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
    ])
    print(f"Found {len(test_images)} test images")
    
    submission_rows = []
    pred_id = 0
    
    for img_path in tqdm(test_images, desc="Predicting"):
        
        all_boxes = []
        all_scores = []
        all_classes = []
        
        # Read image once mostly for dims if needed
        # We can optimize this by only reading if needed, but for TTA we need it
        if tta_method in ['tiled', 'flip_only', 'rot_flip', 'rot_flip_hsv', 'rot_flip_scale', 'd4_clahe', 'd4_clahe_scale', 'clahe', 'default'] or do_normalize:
             img0 = cv2.imread(str(img_path))
             H, W = img0.shape[:2]
        
        all_model_indices = [] # Track which model each box set belongs to
        
        # Iterate over ALL models (Ensemble)
        for m_idx, model in enumerate(models):
            
            if tta_method == 'tiled':
                if do_normalize:
                    img0 = normalize_image(img0)
                # Generate tiles
                tiles, coords = get_tiles(img0, tile_size=512, stride=256)
                
                # Batch predict
                # Batch predict
                results_list = predict_in_batches(model, tiles, batch_size, imgsz=512, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
                
                for res, (tx, ty) in zip(results_list, coords):
                     if len(res.boxes) > 0:
                         # Shift boxes
                         b = res.boxes.xyxy.cpu().clone()
                         b[:, 0] += tx
                         b[:, 1] += ty
                         b[:, 2] += tx
                         b[:, 3] += ty
                         
                         all_boxes.append(b)
                         all_model_indices.append(m_idx)
                         all_scores.append(res.boxes.conf.cpu())
                         all_classes.append(res.boxes.cls.cpu())
                         
            elif tta_method == 'flip_only':
                if do_normalize:
                    img0 = normalize_image(img0)
                
                images_to_predict = [
                    img0,                   # Original
                    cv2.flip(img0, 1),      # Flip LR
                    cv2.flip(img0, 0)       # Flip UD
                ]
                
                # Predict all
                # Predict all
                results_list = predict_in_batches(model, images_to_predict, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
                
                # 1. Original
                if len(results_list[0].boxes) > 0:
                    all_boxes.append(results_list[0].boxes.xyxy.cpu())
                    all_model_indices.append(m_idx)
                    all_scores.append(results_list[0].boxes.conf.cpu())
                    all_classes.append(results_list[0].boxes.cls.cpu())
                    
                # 2. Flip LR
                if len(results_list[1].boxes) > 0:
                    boxes_lr = results_list[1].boxes.xyxy.cpu().clone()
                    # Flip x coords: x' = W - x
                    boxes_lr[:, [0, 2]] = W - boxes_lr[:, [2, 0]]
                    all_boxes.append(boxes_lr)
                    all_model_indices.append(m_idx)
                    all_scores.append(results_list[1].boxes.conf.cpu())
                    all_classes.append(results_list[1].boxes.cls.cpu())
                    
                # 3. Flip UD
                if len(results_list[2].boxes) > 0:
                    boxes_ud = results_list[2].boxes.xyxy.cpu().clone()
                    # Flip y coords: y' = H - y
                    boxes_ud[:, [1, 3]] = H - boxes_ud[:, [3, 1]]
                    all_boxes.append(boxes_ud)
                    all_model_indices.append(m_idx)
                    all_scores.append(results_list[2].boxes.conf.cpu())
                    all_classes.append(results_list[2].boxes.cls.cpu())
    
            elif tta_method in ['rot_flip', 'rot_flip_hsv']:
                if do_normalize:
                    img0 = normalize_image(img0)
                H_orig, W_orig = img0.shape[:2]
    
                transforms = get_d4_transforms(img0)
                
                if tta_method == 'rot_flip_hsv':
                    # Add HSV augmented versions of the D4 set
                    augmented_transforms = []
                    for t in transforms:
                        t_new = t.copy()
                        t_new['name'] = t['name'] + '_hsv'
                        t_new['img'] = apply_hsv(t['img'], s_gain=1.2, v_gain=1.1) 
                        augmented_transforms.append(t_new)
                    
                    transforms.extend(augmented_transforms)
    
                # BATCH PREDICT
                batch_imgs = [item['img'] for item in transforms]
                
                # Run inference (stream=False to get list)
                results = predict_in_batches(model, batch_imgs, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
                
                # Process results
                for i, res in enumerate(results):
                    if len(res.boxes) > 0:
                        item = transforms[i]
                        current_h, current_w = item['img'].shape[:2]
                        boxes = res.boxes.xyxy.cpu()
                        # Apply inverse
                        orig_boxes = item['inv'](boxes, current_h, current_w, H_orig, W_orig)
                        
                        all_boxes.append(orig_boxes)
                        all_model_indices.append(m_idx)
                        all_scores.append(res.boxes.conf.cpu())
                        all_classes.append(res.boxes.cls.cpu())
            
            elif tta_method == 'rot_flip_scale':
                if do_normalize:
                    img0 = normalize_image(img0)
                H_orig, W_orig = img0.shape[:2]

                # Base D4 transforms
                base_transforms = get_d4_transforms(img0)
                
                # Scales to apply
                scales = [0.5, 0.75, 1.0, 1.25, 1.5]
                
                final_transforms = []
                for t in base_transforms:
                    # For each D4 transform, apply scaling
                    img_t = t['img']
                    h_t, w_t = img_t.shape[:2]
                    
                    for s in scales:
                        if s == 1.0:
                            final_transforms.append({
                                'name': f"{t['name']}_s1.0",
                                'img': img_t,
                                'inv': t['inv'] # Just inverse D4
                            })
                        else:
                            new_w = int(w_t * s)
                            new_h = int(h_t * s)
                            img_s = cv2.resize(img_t, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                            
                            # Inverse: First scale back, then D4 inverse
                            final_transforms.append({
                                'name': f"{t['name']}_s{s}",
                                'img': img_s,
                                'inv': lambda b, h, w, ho, wo, t_inv=t['inv'], s=s: t_inv(b / s, h, w, ho, wo)
                            })
                            
                # BATCH PREDICT
                batch_imgs = [item['img'] for item in final_transforms]
                
                # Run inference
                results = predict_in_batches(model, batch_imgs, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, max_det=max_det, device=device, verbose=False)
                
                # Process results
                for i, res in enumerate(results):
                    if len(res.boxes) > 0:
                        item = final_transforms[i]
                        current_h, current_w = item['img'].shape[:2]
                        boxes = res.boxes.xyxy.cpu()
                        
                        orig_boxes = item['inv'](boxes, current_h, current_w, H_orig, W_orig)
                        
                        all_boxes.append(orig_boxes)
                        all_model_indices.append(m_idx)
                        all_scores.append(res.boxes.conf.cpu())
                        all_classes.append(res.boxes.cls.cpu())
                        
            elif tta_method == 'd4_clahe':
                # D4 + CLAHE
                if do_normalize:
                    img0 = normalize_image(img0)
                
                H_orig, W_orig = img0.shape[:2]
                
                # 1. Standard D4
                transforms_d4 = get_d4_transforms(img0)
                
                # 2. CLAHE D4
                img_clahe = apply_clahe(img0)
                transforms_clahe = get_d4_transforms(img_clahe)
                
                # Merge
                for t in transforms_clahe:
                    t['name'] += '_clahe'
                    # inv is same
                
                combined_transforms = transforms_d4 + transforms_clahe
                
                # BATCH PREDICT
                batch_imgs = [item['img'] for item in combined_transforms]
                
                results = predict_in_batches(model, batch_imgs, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, max_det=max_det, device=device, verbose=False)

                # Process results
                for i, res in enumerate(results):
                    if len(res.boxes) > 0:
                        item = combined_transforms[i]
                        current_h, current_w = item['img'].shape[:2]
                        boxes = res.boxes.xyxy.cpu()
                        orig_boxes = item['inv'](boxes, current_h, current_w, H_orig, W_orig)
                        
                        all_boxes.append(orig_boxes)
                        all_model_indices.append(m_idx)
                        all_scores.append(res.boxes.conf.cpu())
                        all_classes.append(res.boxes.cls.cpu())

            elif tta_method == 'clahe':
                # CLAHE only (Original + CLAHE)
                if do_normalize:
                    img0 = normalize_image(img0)
                
                # 1. Original
                # 2. CLAHE
                img_clahe = apply_clahe(img0)
                
                start_transforms = [
                    {'name': 'orig', 'img': img0, 'inv': lambda b, h, w, ho, wo: b},
                    {'name': 'clahe', 'img': img_clahe, 'inv': lambda b, h, w, ho, wo: b}
                ]
                
                # BATCH PREDICT
                batch_imgs = [item['img'] for item in start_transforms]
                
                results = predict_in_batches(model, batch_imgs, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, max_det=max_det, device=device, verbose=False)
                
                # Process results
                for i, res in enumerate(results):
                    if len(res.boxes) > 0:
                        item = start_transforms[i]
                        boxes = res.boxes.xyxy.cpu()
                        # No geometric inversion needed
                        
                        all_boxes.append(boxes)
                        all_model_indices.append(m_idx)
                        all_scores.append(res.boxes.conf.cpu())
                        all_classes.append(res.boxes.cls.cpu())

            elif tta_method == 'd4_clahe_scale':
                # D4 + CLAHE + Multi-Scale
                if do_normalize:
                    img0 = normalize_image(img0)
                H_orig, W_orig = img0.shape[:2]

                # 1. Base D4
                base_transforms = get_d4_transforms(img0)
                
                # 2. CLAHE D4
                img_clahe = apply_clahe(img0)
                clahe_transforms = get_d4_transforms(img_clahe)
                for t in clahe_transforms:
                    t['name'] += '_clahe'
                    
                all_base_transforms = base_transforms + clahe_transforms
                
                # 3. Apply Multi-Scale to ALL base transforms
                scales = [0.5, 0.75, 1.0, 1.25, 1.5]
                final_transforms = []
                
                for t in all_base_transforms:
                    img_t = t['img']
                    h_t, w_t = img_t.shape[:2]
                    
                    for s in scales:
                        if s == 1.0:
                            final_transforms.append({
                                'name': f"{t['name']}_s1.0",
                                'img': img_t,
                                'inv': t['inv']
                            })
                        else:
                            new_w = int(w_t * s)
                            new_h = int(h_t * s)
                            img_s = cv2.resize(img_t, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                            
                            final_transforms.append({
                                'name': f"{t['name']}_s{s}",
                                'img': img_s,
                                # Properly bind loop variables in lambda
                                'inv': lambda b, h, w, ho, wo, t_inv=t['inv'], s=s: t_inv(b / s, h, w, ho, wo)
                            })
                            
                # BATCH PREDICT
                batch_imgs = [item['img'] for item in final_transforms]
                
                results = predict_in_batches(model, batch_imgs, batch_size, imgsz=img_size, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
                
                # Process results
                for i, res in enumerate(results):
                    if len(res.boxes) > 0:
                        item = final_transforms[i]
                        current_h, current_w = item['img'].shape[:2]
                        boxes = res.boxes.xyxy.cpu()
                        
                        orig_boxes = item['inv'](boxes, current_h, current_w, H_orig, W_orig)
                        
                        all_boxes.append(orig_boxes)
                        all_model_indices.append(m_idx)
                        all_scores.append(res.boxes.conf.cpu())
                        all_classes.append(res.boxes.cls.cpu())
                

                
            else:
                # Standard prediction
                if do_normalize:
                    img0 = cv2.imread(str(img_path))
                    img0 = normalize_image(img0)
                    source = img0
                else:
                    source = str(img_path)
                    # Need img shape for WBF/Voting normalization if not already read
                    if ensemble_method in ['wbf', 'voting'] and 'H' not in locals():
                         temp_img = cv2.imread(str(img_path))
                         H, W = temp_img.shape[:2]
    
                results = model.predict(
                    source,
                    imgsz=img_size,
                    conf=conf_thres,
                    iou=iou_thres,
                    device=device,
                    augment=augment,
                    verbose=False
                )
                result = results[0]
                if len(result.boxes) > 0:
                    all_boxes.append(result.boxes.xyxy.cpu())
                    all_model_indices.append(m_idx)
                    all_scores.append(result.boxes.conf.cpu())
                    if augment and len(result.boxes.conf.cpu()) == 0:
                         # Handle rare case where TTA might return strange structure?
                         # Usually standard augment handled by Ultralytics
                         pass
                         
                    all_classes.append(result.boxes.cls.cpu())

        # Filename Prior Boosting
        if filename_prior:
            prior_dist = None
            lname = img_path.name.upper()
            
            # Identify group
            detected_group = None
            for gname in PRIOR_COUNTS.keys():
                if gname in lname:
                    detected_group = gname
                    break # Take first match or could prioritize
            
            if detected_group:
                prior_dist = get_prior_dist(detected_group)
                if prior_dist is not None:
                     # prior_dist is array of shape (8,)
                     # Apply boost: score_new = score * (1 + prob * boost_factor)
                     # Or user might want direct proportionality. Let's use additive boost to be safe.
                     # If prior_boost = 1.0 (default), and prob is 0.4, multiplier is 1.4.
                     
                     for i in range(len(all_classes)):
                         cls_ids = all_classes[i].long()
                         
                         # Vectorized boost
                         # Create multiplier vector for this set of boxes
                         # priors for these classes
                         box_priors = torch.tensor(prior_dist, device=all_scores[i].device)[cls_ids]
                         
                         # Multiplier
                         multipliers = 1.0 + (box_priors * prior_boost)
                         
                         all_scores[i] *= multipliers
                         all_scores[i] = torch.clamp(all_scores[i], max=1.0)


        # Apply Nucleus Centering + Fixed Size
        # If fixed_size is NOT set, we can still theoretically center on nucleus but keep original size?
        # User requested: "chosse the 100x100 box centerd on the nuclues" -> Implies fixed size.
        # We will apply this logic safely if fixed_size is present OR if we just want to shift center.
        
        if center_on_nucleus:
            
            # We need to process boxes individually again.
            # Currently all_boxes is a list of Tensors (one per TTA/Model pass) or fused? 
            # Wait, the logic below (Collect and Fuse) expects all_boxes to be list of Tensors from models.
            # We should probably do this AFTER fusion?
            # User said: "chosse the 100x100 prioir to fixnig the bboxes"
            # If we do it effectively, we should do it on the final set of boxes.
            # BUT, the user prompt says: "When infereing the detection boxes for track B we're just fixing it to 100x100 of the detected box."
            # The current script has `fixed_size` BEFORE fusion (lines 761-781).
            # So we should modify that block.
            pass # Logic handled below in the replaced block
            
        if fixed_size or center_on_nucleus:
            start_boxes = all_boxes
            start_indices = all_model_indices
            all_boxes = []
            all_model_indices = []
            
            # Ensure we have image for cropping if doing nucleus centering
            if center_on_nucleus:
                 if 'img0' not in locals():
                     img0 = cv2.imread(str(img_path))
                 H_img, W_img = img0.shape[:2]

            for b_idx, b in enumerate(start_boxes):
                if len(b) > 0:
                    # b is xyxy tensor
                    
                    if center_on_nucleus:
                        # Process each box in the tensor
                        new_boxes = []
                        for box_i in range(len(b)):
                            coords = b[box_i]
                            x1, y1, x2, y2 = coords[0].item(), coords[1].item(), coords[2].item(), coords[3].item()
                            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                            w_box, h_box = x2 - x1, y2 - y1
                            
                            # Extract crop
                            # Clamp crop bounds
                            cx_int, cy_int = int(cx), int(cy)
                            # Take a crop slightly larger than the box to ensure we capture nucleus if slightly off
                            # Or just detection box? 
                            # Let's take the detection box.
                            bx1, by1 = int(max(0, x1)), int(max(0, y1))
                            bx2, by2 = int(min(W_img, x2)), int(min(H_img, y2))
                            
                            if bx2 > bx1 and by2 > by1:
                                crop = img0[by1:by2, bx1:bx2]
                                
                                # Find nucleus center relative to crop top-left (bx1, by1)
                                nuc_rel = find_nucleus_center(crop, max_shift=max_shift)
                                
                                if nuc_rel:
                                    # Update cx, cy
                                    nuc_cx, nuc_cy = nuc_rel
                                    cx = bx1 + nuc_cx
                                    cy = by1 + nuc_cy
                                else:
                                    # Fallback: keep original cx, cy
                                    pass
                            
                            # Apply fixed size if requested
                            target_w = fixed_size if fixed_size else w_box
                            target_h = fixed_size if fixed_size else h_box
                            
                            half_w = target_w / 2
                            half_h = target_h / 2
                            
                            new_boxes.append([cx - half_w, cy - half_h, cx + half_w, cy + half_h])
                            
                        # Convert back to tensor
                        if new_boxes:
                             b_new = torch.tensor(new_boxes, device=b.device, dtype=b.dtype)
                        else:
                             b_new = b.clone() # Should not happen if len(b)>0
                             
                        all_boxes.append(b_new)
                        all_model_indices.append(start_indices[b_idx])

                    elif fixed_size:
                        # Just fixed size centered on original box
                        cx = (b[:, 0] + b[:, 2]) / 2
                        cy = (b[:, 1] + b[:, 3]) / 2
                        
                        half = fixed_size / 2
                        
                        b_new = b.clone()
                        b_new[:, 0] = cx - half
                        b_new[:, 1] = cy - half
                        b_new[:, 2] = cx + half
                        b_new[:, 3] = cy + half
                        all_boxes.append(b_new)
                        all_model_indices.append(start_indices[b_idx])
                    else:
                        all_boxes.append(b)
                        all_model_indices.append(start_indices[b_idx])
                else:
                    all_boxes.append(b)
                    all_model_indices.append(start_indices[b_idx])

        # Collect and Fuse (NMS or WBF)
        final_boxes, final_scores, final_classes = [], [], []
        
        if len(all_boxes) > 0:
            if ensemble_method in ['wbf', 'voting']:
                # Prepare lists for fusion (normalized 0-1)
                
                boxes_list = []
                scores_list = []
                labels_list = []
                weights_list = []
                
                for i in range(len(all_boxes)):
                    b = all_boxes[i]
                    s = all_scores[i]
                    c = all_classes[i]
                    
                    if len(b) > 0:
                        b_norm = b.clone().numpy()
                        b_norm[:, [0, 2]] /= W
                        b_norm[:, [1, 3]] /= H
                        b_norm = np.clip(b_norm, 0, 1)
                        
                        boxes_list.append(b_norm)
                        scores_list.append(s.numpy())
                        labels_list.append(c.numpy())
                        
                        # Get weight
                        w = 1.0
                        if model_weights and len(model_weights) > all_model_indices[i]:
                             w = model_weights[all_model_indices[i]]
                        weights_list.append(w)

                if len(boxes_list) > 0:
                    if ensemble_method == 'wbf':
                        weights_arr = np.array(weights_list)
                        
                        fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion_pure_python(
                           boxes_list,
                           scores_list,
                           labels_list,
                           weights=weights_arr,
                           iou_thr=iou_thres,
                           skip_box_thr=conf_thres
                       )
                    elif ensemble_method == 'voting':
                        fused_boxes, fused_scores, fused_labels = consensus_voting(
                           boxes_list,
                           scores_list,
                           labels_list,
                           iou_thr=iou_thres,
                           vote_thr=vote_thresh
                        )
                    
                    # Denormalize
                    if len(fused_boxes) > 0:
                        fused_boxes[:, [0, 2]] *= W
                        fused_boxes[:, [1, 3]] *= H
                         
                        final_boxes = torch.from_numpy(fused_boxes)
                        final_scores = torch.from_numpy(fused_scores)
                        final_classes = torch.from_numpy(fused_labels)

            else:
                # Standard Global NMS
                all_boxes = torch.cat(all_boxes)
                all_scores = torch.cat(all_scores)
                all_classes = torch.cat(all_classes)
                
                keep = nms(all_boxes, all_scores, iou_thres)
                
                final_boxes = all_boxes[keep]
                final_scores = all_scores[keep]
                final_classes = all_classes[keep]
            
        if len(final_boxes) > 0:
            for i in range(len(final_boxes)):
                x1, y1, x2, y2 = final_boxes[i].numpy()
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                width = x2 - x1
                height = y2 - y1
                
                cls_id = int(final_classes[i].numpy())
                conf = float(final_scores[i].numpy())

                # Removed fixed_size application here (moved to before NMS)
                
                if force_single_cls:
                    cls_id = 0
                
                submission_rows.append({
                    'id': pred_id,
                    'image_filename': img_path.name,
                    'class': cls_id,
                    'x': float(x_center),
                    'y': float(y_center),
                    'width': float(width),
                    'height': float(height),
                    'conf': conf
                })
                pred_id += 1
    
    df = pd.DataFrame(submission_rows)
    
    
    if len(df) > 0:
        # Reorder columns
        column_order = ['id', 'image_filename', 'class', 'x', 'y', 'width', 'height', 'conf']
        df = df[column_order]
        
        print("\nClass distribution:")
        print(df['class'].value_counts().sort_index())
    
    df.to_csv(output_path, index=False)
    print(f"\nSubmission saved to {output_path}")
    print(f"Total predictions: {len(df)}")
    
    # Auto-Visualization
    try:
        print("\nGenerating Visualizations...")
        from visualize_submission_grouped import visualize_grouped
        
        vis_name = Path(output_path).stem
        vis_dir = os.path.join("visualizations", vis_name)
        
        visualize_grouped(output_path, test_dir, vis_dir)
        print(f"Visualizations saved to {vis_dir}")
    except ImportError:
        print("Warning: Could not import visualize_submission_grouped. Make sure it is in the same directory.")
    except Exception as e:
        print(f"Warning: Visualization failed: {e}")
    
    return df

def main():
    parser = argparse.ArgumentParser(
        description='Generate submission with simple detection logic'
    )
    # Changed type and nargs
    parser.add_argument('--model', nargs='+', required=True, help='Path to model weights (file, dir, or list)')
    parser.add_argument('--test-dir', type=str, required=True, help='Path to test images')
    parser.add_argument('--output', type=str, default='submissions/submission.csv', help='Output CSV path')
    parser.add_argument('--img-size', type=int, default=1024, help='Inference image size')
    parser.add_argument('--conf', type=float, default=0.05, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='JoU threshold for NMS')
    parser.add_argument('--cpu', action='store_true', help='Force CPU usage')
    parser.add_argument('--fixed-size', type=int, default=None, help='Force fixed box size (e.g. 100)')
    parser.add_argument('--force-single-cls', action='store_true', help='Force all classes to 0')
    parser.add_argument('--tta', action='store_true', help='Enable default TTA (Multi-scale)')
    parser.add_argument('--tta-method', type=str, choices=['default', 'flip_only', 'tiled', 'rot_flip', 'rot_flip_hsv', 'rot_flip_scale', 'd4_clahe', 'd4_clahe_scale', 'clahe'], default=None, help='TTA method override')
    parser.add_argument('--normalize', action='store_true', help='Enable Min-Max normalization')
    
    # Ensemble args
    parser.add_argument('--ensemble-method', type=str, choices=['nms', 'wbf', 'voting'], default='nms', help='Ensemble fusion strategy')
    parser.add_argument('--vote-thresh', type=int, default=3, help='Minimum votes for voting method')
    parser.add_argument('--wbf', action='store_true', help='(Deprecated) Alias for --ensemble-method wbf')
    
    parser.add_argument('--filename-prior', action='store_true', help='Enable prior boosting based on filename')
    parser.add_argument('--prior-boost', type=float, default=1.25, help='Boost factor for filename prior')
    parser.add_argument('--center-on-nucleus', action='store_true', help='Enable nucleus centering heuristic')
    parser.add_argument('--max-shift', type=float, default=20.0, help='Max pixels to shift center for nucleus')
    parser.add_argument('--model-weights', nargs='+', type=float, default=None, help='Weights for ensemble (WBF)')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size for inference')
    parser.add_argument('--max-det', type=int, default=300, help='Maximum detections per image')
    
    args = parser.parse_args()
    
    # Backwards compatibility for --wbf flag
    method = args.ensemble_method
    if args.wbf:
        method = 'wbf'
        
    generate_submission(
        model_path=args.model,
        test_dir=args.test_dir,
        output_path=args.output,
        img_size=args.img_size,
        conf_thres=args.conf,
        iou_thres=args.iou,
        device='cpu' if args.cpu else 'cuda',
        fixed_size=args.fixed_size,
        force_single_cls=args.force_single_cls,
        augment=args.tta,
        tta_method=args.tta_method,
        do_normalize=args.normalize,
        ensemble_method=method,
        vote_thresh=args.vote_thresh,
        filename_prior=args.filename_prior,
        prior_boost=args.prior_boost,
        center_on_nucleus=args.center_on_nucleus,
        model_weights=args.model_weights,
        max_shift=args.max_shift,
        batch_size=args.batch_size,
        max_det=args.max_det
    )

if __name__ == '__main__':
    main()
