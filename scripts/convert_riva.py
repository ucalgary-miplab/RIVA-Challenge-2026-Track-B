
import os
import csv
import glob
from tqdm import tqdm
from PIL import Image

def convert_riva(riva_root, output_dir):
    """
    Converts RIVA dataset to YOLO format.
    Separates into train/val/test subdirectories.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        print(f"Processing RIVA {split}...")
        img_src_dir = os.path.join(riva_root, 'images', 'images', split)
        csv_path = os.path.join(riva_root, 'annotations', 'annotations', f'{split}.csv')
        
        # Define output dirs for this split
        curr_img_out = os.path.join(output_dir, "images", split)
        curr_lbl_out = os.path.join(output_dir, "labels", split)
        os.makedirs(curr_img_out, exist_ok=True)
        os.makedirs(curr_lbl_out, exist_ok=True)

        annotations_by_file = {}
        if os.path.exists(csv_path):
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fn = row['image_filename']
                    if fn not in annotations_by_file:
                        annotations_by_file[fn] = []
                    
                    try:
                        cx = float(row['x'])
                        cy = float(row['y'])
                        w = float(row['width'])
                        h = float(row['height'])
                        annotations_by_file[fn].append([cx, cy, w, h])
                    except ValueError:
                        continue

        if not os.path.isdir(img_src_dir):
            continue
            
        image_files = glob.glob(os.path.join(img_src_dir, "*.png"))
        
        for img_path in tqdm(image_files):
            basename = os.path.basename(img_path)
            
            # Symlink image
            target_img_path = os.path.join(curr_img_out, basename)
            if not os.path.exists(target_img_path):
                os.symlink(img_path, target_img_path)

            # Create Label File
            if basename in annotations_by_file:
                # Assume 1024x1024 as per RIVA specs for speed, 
                # checking every file is slow and specs are standard.
                img_w, img_h = 1024, 1024 
                
                yolo_labels = []
                for ann in annotations_by_file[basename]:
                    cx, cy, w, h = ann
                    norm_x = cx / img_w
                    norm_y = cy / img_h
                    norm_w = w / img_w
                    norm_h = h / img_h
                    
                    yolo_labels.append(f"0 {norm_x:.6f} {norm_y:.6f} {norm_w:.6f} {norm_h:.6f}")
                
                if yolo_labels:
                    txt_filename = os.path.splitext(basename)[0] + ".txt"
                    target_txt_path = os.path.join(curr_lbl_out, txt_filename)
                    with open(target_txt_path, 'w') as f:
                        f.write("\n".join(yolo_labels))

if __name__ == "__main__":
    RIVA_ROOT = "/data/Data/riva_challenge/riva"
    OUTPUT_DIR = "/data/Projects/RIVA-Challenge/data/RIVA_YOLO_Agnostic"
    convert_riva(RIVA_ROOT, OUTPUT_DIR)
