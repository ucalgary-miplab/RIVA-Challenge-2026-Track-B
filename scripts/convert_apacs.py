
import os
import glob
import numpy as np
import cv2
from tqdm import tqdm
from PIL import Image
import argparse

def convert_apacs(apacs_root, output_dir, fixed_size=None):
    """
    Converts APACS23 dataset to YOLO format.
    Binary masks are processed to find connected components (cells).
    If fixed_size is provided, creates fixed-size boxes around centroids.
    Otherwise, creates tight bounding boxes around masks.
    """
    os.makedirs(output_dir, exist_ok=True)
    images_output_dir = os.path.join(output_dir, "images")
    labels_output_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_output_dir, exist_ok=True)
    os.makedirs(labels_output_dir, exist_ok=True)

    splits = ["training"]
    
    for split in splits:
        img_dir = os.path.join(apacs_root, "images", split, "images")
        mask_dir = os.path.join(apacs_root, "images", split, "masks")
        
        if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
            print(f"Skipping {split} - directory not found.")
            continue

        image_files = glob.glob(os.path.join(img_dir, "*.jpg"))
        print(f"Processing APACS {split}: {len(image_files)} images found.")

        for img_path in tqdm(image_files):
            basename = os.path.splitext(os.path.basename(img_path))[0]
            mask_path = os.path.join(mask_dir, basename + ".png")

            if not os.path.exists(mask_path):
                continue

            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img_h, img_w = img.shape[:2]
                
                target_image_path = os.path.join(images_output_dir, f"apacs_{split}_{basename}.jpg")
                cv2.imwrite(target_image_path, img)
            except Exception as e:
                print(f"Error processing image {img_path}: {e}")
                continue

            try:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                
                _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
                
                yolo_labels = []
                
                # stats: [x, y, width, height, area]
                for i in range(1, num_labels):
                    area = stats[i, cv2.CC_STAT_AREA]
                    if area < 50:
                        continue

                    if fixed_size is not None:
                        # Fixed size around centroid
                        cx, cy = centroids[i]
                        norm_x = cx / img_w
                        norm_y = cy / img_h
                        norm_w = fixed_size / img_w
                        norm_h = fixed_size / img_h
                    else:
                        # True BBox
                        x, y, w, h = stats[i][:4]
                        center_x = x + w / 2
                        center_y = y + h / 2
                        
                        norm_x = center_x / img_w
                        norm_y = center_y / img_h
                        norm_w = w / img_w
                        norm_h = h / img_h
                    
                    norm_x = max(0, min(1, norm_x))
                    norm_y = max(0, min(1, norm_y))
                    norm_w = max(0, min(1, norm_w))
                    norm_h = max(0, min(1, norm_h))
                    
                    yolo_labels.append(f"0 {norm_x:.6f} {norm_y:.6f} {norm_w:.6f} {norm_h:.6f}")

                if yolo_labels:
                    target_label_path = os.path.join(labels_output_dir, f"apacs_{split}_{basename}.txt")
                    with open(target_label_path, 'w') as f:
                        f.write("\n".join(yolo_labels))

            except Exception as e:
                print(f"Error processing mask {mask_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert APACS23 to YOLO format")
    parser.add_argument("--root", default="/data/Data/riva_challenge/APACS23", help="APACS23 root directory")
    parser.add_argument("--output", default="/data/Projects/RIVA-Challenge/data/APACS_YOLO_Agnostic", help="Output directory")
    parser.add_argument("--fixed-size", type=int, default=None, help="Force fixed box size (e.g. 100). If not set, uses true bbox.")
    
    args = parser.parse_args()
    
    print(f"Converting APACS23...")
    print(f"Root: {args.root}")
    print(f"Output: {args.output}")
    print(f"Fixed Size: {args.fixed_size if args.fixed_size else 'False (True BBox)'}")
    
    convert_apacs(args.root, args.output, args.fixed_size)
