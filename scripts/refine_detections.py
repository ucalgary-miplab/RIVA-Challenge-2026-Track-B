import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import os
import sys

# Defaults
# Defaults
DEFAULT_IMG_SIZE = 100 # Default to 100 as per RIVA/User specs for patches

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
    best_cnt = None
    best_dist = float('inf')
    
    # Heuristic parameters
    min_area = 50   # roughly 7x7 pixels
    max_area = w * h * 0.4 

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
        
        if dist < best_dist:
            best_dist = dist
            best_cnt = (cx, cy)

    return best_cnt

class CropDataset(Dataset):
    def __init__(self, data_csv, img_dir, expand_ratio=1.5, center_on_nucleus=False, max_shift=20.0, output_size=100):
        self.df = pd.read_csv(data_csv)
        self.img_dir = Path(img_dir)
        self.expand_ratio = expand_ratio
        self.center_on_nucleus = center_on_nucleus
        self.max_shift = max_shift
        self.output_size = output_size
        
        # Determine column names
        self.img_col = 'image_id' if 'image_id' in self.df.columns else 'image_filename'
        if self.img_col not in self.df.columns:
            if 'image' in self.df.columns: self.img_col = 'image'
            else: raise KeyError(f"Could not find image identifier column. Available: {self.df.columns.tolist()}")

        self.indices_by_image = self.df.groupby(self.img_col).groups
        self.unique_images = list(self.indices_by_image.keys())
        
        self.items = []
        for img_id, indices in self.indices_by_image.items():
            for idx in indices:
                self.items.append((img_id, idx))
                
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = row[self.img_col]
        
        # Construct image path
        img_path = self.img_dir / f"{image_id}"
        if not img_path.exists() and not img_path.suffix:
             for ext in ['.jpg', '.png', '.jpeg', '.tiff', '.bmp']:
                 if (self.img_dir / f"{image_id}{ext}").exists():
                     img_path = self.img_dir / f"{image_id}{ext}"
                     break
        
        # Only load image if we need to refine center
        if not self.center_on_nucleus and self.expand_ratio <= 1.0:
            # If no refinement logic, just check existing coords
             if 'xmin' in row:
                x1, y1, x2, y2 = row['xmin'], row['ymin'], row['xmax'], row['ymax']
             elif 'x' in row:
                x, y, w_b, h_b = row['x'], row['y'], row['width'], row['height']
                x1, y1 = x, y
                x2 = x + w_b
                y2 = y + h_b
             else:
                x1, y1, x2, y2 = 0, 0, 0, 0
                
             return idx, float(x1), float(y1)
             
        img = cv2.imread(str(img_path))
        if img is None:
            # Return dummy coords (probably 0,0)
            return idx, 0.0, 0.0
            
        h_img, w_img = img.shape[:2]
        
        try:
            # Handle box columns
            if 'xmin' in row:
                x1, y1, x2, y2 = row['xmin'], row['ymin'], row['xmax'], row['ymax']
            elif 'x' in row:
                # Assume provided submission includes x, y, width, height
                x, y, w_b, h_b = row['x'], row['y'], row['width'], row['height']
                x1, y1 = x, y
                x2 = x + w_b
                y2 = y + h_b
            else:
                x1, y1, x2, y2 = 0, 0, 0, 0
            
            # Expand logic depends on if using nucleus centering
            if self.center_on_nucleus:
                 # If using nucleus centering, we want to extract a crop AROUND the detection
                 # that is large enough to find the nucleus, then refine, then crop to output_size.
                 # Current detection is x1, y1, x2, y2.
                 w_box = x2 - x1
                 h_box = y2 - y1
                 cx = x1 + w_box / 2
                 cy = y1 + h_box / 2
                 
                 # Extract a temporary large crop to find nucleus
                 # Make it large enough: max(w_box, output_size) + padding
                 search_size = int(max(w_box, h_box, self.output_size) * 1.5)
                 
                 sx1 = int(cx - search_size / 2)
                 sy1 = int(cy - search_size / 2)
                 sx2 = sx1 + search_size
                 sy2 = sy1 + search_size
                 
                 # Clip search area
                 sx1_c = max(0, sx1)
                 sy1_c = max(0, sy1)
                 sx2_c = min(w_img, sx2)
                 sy2_c = min(h_img, sy2)
                 
                 # Check if valid crop
                 if sx2_c > sx1_c and sy2_c > sy1_c:
                     bx1 = int(max(0, x1))
                     by1 = int(max(0, y1))
                     bx2 = int(min(w_img, x2))
                     by2 = int(min(h_img, y2))
                     
                     if bx2 > bx1 and by2 > by1:
                         det_crop = img[by1:by2, bx1:bx2]
                         nuc_rel = find_nucleus_center(det_crop, max_shift=self.max_shift)
                         
                         if nuc_rel:
                             nuc_cx, nuc_cy = nuc_rel
                             # Update cx, cy to be absolute standard coords
                             cx = bx1 + nuc_cx
                             cy = by1 + nuc_cy
                             # (cx, cy) is now centered on nucleus
                 
                 # Final Crop at (cx, cy) with output_size
                 final_half = self.output_size / 2
                 x1 = cx - final_half
                 y1 = cy - final_half
                 x2 = cx + final_half
                 y2 = cy + final_half
                 
            elif self.expand_ratio > 1.0:
                w_box = x2 - x1
                h_box = y2 - y1
                cx = x1 + w_box / 2
                cy = y1 + h_box / 2
                
                new_w = w_box * self.expand_ratio
                new_h = h_box * self.expand_ratio
                
                x1 = cx - new_w / 2
                y1 = cy - new_h / 2
                x2 = cx + new_w / 2
                y2 = cy + new_h / 2
            
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Clip
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w_img, x2)
            y2 = min(h_img, y2)
            
            # We don't return the crop image anymore, just coords
            
        except Exception:
            # Fallback to defaults or nothing
            pass

        return idx, float(x1), float(y1)

def main():
    parser = argparse.ArgumentParser(description="Refine detections (coordinates only)")
    parser.add_argument('--csv', type=str, required=True, help='Path to detection CSV')
    parser.add_argument('--img-dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--output', type=str, default='refined_submission.csv', help='Output CSV path')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--center-on-nucleus', action='store_true', help='Enable nucleus centering')
    parser.add_argument('--max-shift', type=float, default=float(20.0), help='Max shift for nucleus centering')
    
    args = parser.parse_args()
    
    # Dataset
    dataset = CropDataset(
        args.csv, 
        args.img_dir, 
        center_on_nucleus=args.center_on_nucleus,
        max_shift=args.max_shift,
        output_size=DEFAULT_IMG_SIZE
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # Inference
    all_indices = []
    all_xs = []
    all_ys = []
    
    print("Starting refinement (coordinate adjustment)...")
    for idxs, xs, ys in tqdm(loader):
        # Always collect coords
        all_indices.extend(idxs.numpy())
        all_xs.extend(xs.numpy())
        all_ys.extend(ys.numpy())
            
    # Update DataFrame
    print("Updating CSV...")
    df = pd.read_csv(args.csv)
    
    # Create output_cols list to preserve order if possible
    # We will update x, y, width, height (fixed size)
    
    # Helper to clamp if needed, but we already got refined xs, ys
    # Wait, the dataset returns top-left coords (x1, y1) of the FINAL CROP.
    
    for i, idx in enumerate(all_indices):
        refined_x = all_xs[i]
        refined_y = all_ys[i]
        
        # Update coord columns
        df.at[idx, 'x'] = refined_x
        df.at[idx, 'y'] = refined_y
        
    # Set fixed size
    FIXED_SIZE = DEFAULT_IMG_SIZE
    df['width'] = FIXED_SIZE
    df['height'] = FIXED_SIZE

    # Ensure integer or float as needed, usually submission format allows float
    # If xmin/xmax are needed for submission, update them too just in case
    if 'xmin' in df.columns:
        df['xmin'] = df['x']
        df['ymin'] = df['y']
        df['xmax'] = df['x'] + FIXED_SIZE
        df['ymax'] = df['y'] + FIXED_SIZE

    # Save
    out_cols = ['id', 'image_filename', 'class', 'x', 'y', 'width', 'height', 'conf']
    # Keep other cols if exist
    for c in df.columns:
        if c not in out_cols:
            out_cols.append(c)
            
    df.to_csv(args.output, index=False, columns=out_cols)
    print(f"Saved refined coordinates to {args.output}")

if __name__ == '__main__':
    main()
