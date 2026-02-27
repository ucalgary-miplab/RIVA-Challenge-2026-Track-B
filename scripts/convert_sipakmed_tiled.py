
import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
import argparse

# Normalization Constants (Will be updated based on stats analysis)
# Placeholder values
RIVA_ALREADY_NORMALIZED = False 

def get_tiles(img_h, img_w, tile_size=1024):
    """
    Returns a list of (x, y, w, h) for tiles.
    Strategy: 2x2 with overlap for 2048x1536 image.
    
    Cols:
    0 - 1024
    1024 - 2048 (Total 2048) -> No overlap needed horizontally if image is exactly 2048.
    
    Rows:
    0 - 1024
    512 - 1536 (Total 1536) -> Ends at 1536. 1536-512=1024.
    
    So 4 tiles:
    (0, 0), (1024, 0), (0, 512), (1024, 512)
    """
    tiles = []
    # Top-Left
    tiles.append((0, 0, tile_size, tile_size))
    # Top-Right
    tiles.append((1024, 0, tile_size, tile_size))
    # Bottom-Left
    tiles.append((0, 512, tile_size, tile_size))
    # Bottom-Right
    tiles.append((1024, 512, tile_size, tile_size))
    
    return tiles

def normalize_image(img, stats):
    """
    Normalize image to match RIVA stats (RGB).
    img: BGR image (0-255 uint8)
    stats: dict with 'rgb_scale' and 'rgb_offset' (per channel BGR or RGB)
    """
    if stats is None:
        return img
        
    img = img.astype(np.float32) / 255.0
    # RGB or BGR? OpenCV uses BGR.
    # We computed stats on RGB.
    # So convert BGR->RGB, Normalize, RGB->BGR.
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply normalization: new = old * scale + offset
    # scale and offset should be np arrays of shape (3,)
    
    # Scale and offset are derived from means/stds below
    
    input_mean = np.array(stats['sipak_mean'])
    input_std = np.array(stats['sipak_std'])
    target_mean = np.array(stats['riva_mean'])
    target_std = np.array(stats['riva_std'])
    
    # (x - mean_src) / std_src * std_tgt + mean_tgt
    # = x * (std_tgt/std_src) + (mean_tgt - mean_src * (std_tgt/std_src))
    
    img_norm = (img_rgb - input_mean) / (input_std + 1e-8) * target_std + target_mean
    
    img_norm = np.clip(img_norm, 0.0, 1.0).astype(np.float32)
    
    img_bgr_norm = cv2.cvtColor(img_norm, cv2.COLOR_RGB2BGR)
    img_bgr_norm = (img_bgr_norm * 255).astype(np.uint8)
    
    return img_bgr_norm

def convert_sipakmed_tiled(args):
    sipakmed_root = args.root
    output_dir = args.output
    
    # Load Stats if provided (we will hardcode or pass via args)
    # For now, we will construct stats dictionary from args
    stats = None
    if args.normalize:
        stats = {
            'sipak_mean': args.sipak_mean,
            'sipak_std': args.sipak_std,
            'riva_mean': args.riva_mean,
            'riva_std': args.riva_std
        }
    
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    classes = [
        "im_Dyskeratotic",
        "im_Koilocytotic",
        "im_Metaplastic",
        "im_Parabasal",
        "im_Superficial-Intermediate"
    ]
    
    # Stats for Nucleus Check
    nucleus_count = 0
    total_images = 0

    for cls in classes:
        search_path = os.path.join(sipakmed_root, cls, cls)
        bmp_files = glob.glob(os.path.join(search_path, "*.bmp"))
        
        print(f"Processing {cls}: {len(bmp_files)} images found.")
        
        for bmp_path in tqdm(bmp_files):
            basename = os.path.splitext(os.path.basename(bmp_path))[0]
            total_images += 1
            
            # Read Image
            img = cv2.imread(bmp_path)
            if img is None:
                print(f"Failed to read {bmp_path}")
                continue
                
            img_h, img_w = img.shape[:2]
            
            # Check for Nucleus data
            nuc_files = glob.glob(os.path.join(search_path, "CROPPED", f"{basename}_nuc*.dat"))
            # Sometimes they might be in the same dir?
            if not nuc_files:
                nuc_files = glob.glob(os.path.join(search_path, f"{basename}_nuc*.dat"))
            
            if nuc_files:
                nucleus_count += 1
                
            # Normalize
            if stats:
                img = normalize_image(img, stats)
                
            # Read Cytoplasm Labels
            # The original script looked for `_cyt*.dat`
            # Load Nucleus Annotations (100x100 Fixed)
            # Check for Nucleus data in both CROPPED and current dir
            nuc_files = glob.glob(os.path.join(search_path, "CROPPED", f"{basename}_nuc*.dat"))
            if not nuc_files:
                nuc_files = glob.glob(os.path.join(search_path, f"{basename}_nuc*.dat"))

            all_boxes = [] # List of [cls_id, x, y, w, h] (normalized 0-1 relative to 2048x1536)
            
            # Use Nucleus for bbox center, set fixed size 100x100
            for dat_path in nuc_files:
                try:
                    coords = []
                    with open(dat_path, 'r') as f:
                        for line in f:
                            parts = line.strip().split(',')
                            if len(parts) == 2:
                                coords.append([float(parts[0]), float(parts[1])])
                    if not coords: continue
                    coords = np.array(coords)
                    
                    min_x = np.min(coords[:, 0])
                    max_x = np.max(coords[:, 0])
                    min_y = np.min(coords[:, 1])
                    max_y = np.max(coords[:, 1])
                    
                    center_x = (min_x + max_x) / 2
                    center_y = (min_y + max_y) / 2
                    
                    # FIXED 100x100 SIZE
                    width = 100.0
                    height = 100.0
                    
                    # Normalize to image size
                    norm_cx = center_x / img_w
                    norm_cy = center_y / img_h
                    norm_w = width / img_w
                    norm_h = height / img_h
                    
                    all_boxes.append([0, norm_cx, norm_cy, norm_w, norm_h]) # Class 0
                    
                except:
                    pass
            
            # Tiling
            tiles = get_tiles(img_h, img_w, 1024)
            
            for i, (tx, ty, tw, th) in enumerate(tiles):
                # Crop Image
                tile_img = img[ty:ty+th, tx:tx+tw]
                
                # Save Image
                tile_name = f"{cls}_{basename}_tile{i}"
                cv2.imwrite(os.path.join(images_dir, f"{tile_name}.jpg"), tile_img)
                
                # Process Labels for this tile
                tile_labels = []
                for box in all_boxes:
                    cls_id, cx, cy, w, h = box
                    
                    # Convert back to absolute
                    abs_cx = cx * img_w
                    abs_cy = cy * img_h
                    abs_w = w * img_w
                    abs_h = h * img_h
                    
                    # Box boundaries
                    x1 = abs_cx - abs_w/2
                    x2 = abs_cx + abs_w/2
                    y1 = abs_cy - abs_h/2
                    y2 = abs_cy + abs_h/2
                    
                    # Intersection with tile
                    ix1 = max(x1, tx)
                    iy1 = max(y1, ty)
                    ix2 = min(x2, tx+tw)
                    iy2 = min(y2, ty+th)
                    
                    if ix2 > ix1 and iy2 > iy1:
                        # Box overlaps with tile
                        # Calculate new center and size relative to tile
                        
                        # New absolute coords (clipped to tile)
                        new_w = min(x2, tx+tw) - max(x1, tx)
                        new_h = min(y2, ty+th) - max(y1, ty)
                        new_cx = (max(x1, tx) + min(x2, tx+tw)) / 2
                        new_cy = (max(y1, ty) + min(y2, ty+th)) / 2
                        
                        # Adjust relative to tile top-left
                        rel_cx = new_cx - tx
                        rel_cy = new_cy - ty
                        
                        # Visualize check: if box is mostly outside?
                        # For now keep all fragments.
                        
                        # Normalize to 1024
                        n_cx = rel_cx / tw
                        n_cy = rel_cy / th
                        n_w = new_w / tw
                        n_h = new_h / th
                        
                        tile_labels.append(f"{cls_id} {n_cx:.6f} {n_cy:.6f} {n_w:.6f} {n_h:.6f}")
                
                # Save Labels
                if tile_labels:
                    with open(os.path.join(labels_dir, f"{tile_name}.txt"), 'w') as f:
                        f.write("\n".join(tile_labels))

    print(f"Total Images: {total_images}")
    print(f"Images with Nucleus annotations found: {nucleus_count}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/data/Data/riva_challenge/SipakMed")
    parser.add_argument("--output", default="/data/Projects/RIVA-Challenge/data/SipakMed_Tiled_Norm")
    parser.add_argument("--normalize", action="store_true")
    
    # Args for stats (lists)
    parser.add_argument("--sipak-mean", type=float, nargs=3, default=[0,0,0])
    parser.add_argument("--sipak-std", type=float, nargs=3, default=[1,1,1])
    parser.add_argument("--riva-mean", type=float, nargs=3, default=[0,0,0])
    parser.add_argument("--riva-std", type=float, nargs=3, default=[1,1,1])
    
    args = parser.parse_args()
    convert_sipakmed_tiled(args)
