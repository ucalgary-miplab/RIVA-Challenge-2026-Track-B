
import os
import shutil
import random
import yaml
from pathlib import Path
from tqdm import tqdm

# Config
# Specific prefixes identified by user/counts
# ASCUS: 21 (ASCUS_1: 12 + ASCUS_3: 9 = 21)
# LSIL: 25 (LSIL_3: 11 + LSIL_8: 14 = 25)
# HSIL: 11 (HSIL_12: 11)
# SCC: 12 (SCC_1: 12)
TARGET_PREFIXES = [
    'ASCUS_', 
    'LSIL_', 
    'HSIL_', 
    'SCC_'
]

# Exclude mixed/other classes that might match prefixes
EXCLUDE_PREFIXES = ['HSIL_LSIL_']

# Source Data
SOURCE_ROOT = Path('/data/Projects/RIVA-Challenge/data/rivav2_agnostic')
OUTPUT_DIR = Path('/data/Projects/RIVA-Challenge/riva-challenge/yolo_dataset_specific_finetune')

def main():
    # 1. Setup Directories
    if OUTPUT_DIR.exists():
        print(f"Removing existing output dir: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)
    
    (OUTPUT_DIR / 'images/train').mkdir(parents=True)
    (OUTPUT_DIR / 'images/val').mkdir(parents=True)
    (OUTPUT_DIR / 'labels/train').mkdir(parents=True)
    (OUTPUT_DIR / 'labels/val').mkdir(parents=True)

    # 2. Collect All Matching Data (Train + Val)
    # rivav2_agnostic has images/train and images/val
    
    found_items = [] # list of (img_path, label_path)
    
    for split in ['train', 'val']:
        img_dir = SOURCE_ROOT / 'images' / split
        label_dir = SOURCE_ROOT / 'labels' / split
        
        if not img_dir.exists():
            continue
            
        print(f"Scanning {split}...")
        for img_path in img_dir.glob('*.png'):
            fname = img_path.name
            
            # Check prefix
            if any(fname.startswith(prefix) for prefix in TARGET_PREFIXES):
                # Check exclusions
                if any(fname.startswith(ex) for ex in EXCLUDE_PREFIXES):
                    continue
                    
                # Check for corresponding label
                label_name = img_path.stem + '.txt'
                label_path = label_dir / label_name
                
                if label_path.exists():
                    found_items.append((img_path, label_path))
                else:
                    print(f"Warning: Label not found for {fname}")

    print(f"Found {len(found_items)} matching images/labels.")
    
    # 3. Stratified Split (by group)
    # We want 80/20 split generally. 
    # Stratifying by group ensures we don't accidentally put all SCC_1 in Val.
    
    # Group items by prefix
    grouped_items = {}
    for prefix in TARGET_PREFIXES:
        grouped_items[prefix] = []
        
    for item in found_items:
        img_name = item[0].name
        assigned = False
        for prefix in TARGET_PREFIXES:
            if img_name.startswith(prefix):
                grouped_items[prefix].append(item)
                assigned = True
                break
        if not assigned:
            print(f"Error: {img_name} matched initial filter but not grouping loop.")

    train_set = []
    val_set = []
    
    print("\nSplit details:")
    for prefix, items in grouped_items.items():
        random.shuffle(items)
        n_total = len(items)
        n_train = int(n_total * 0.8)
        
        # Ensure at least 1 in val if possible, unless n_total is very small
        if n_total > 1 and n_train == n_total:
             n_train -= 1
             
        group_train = items[:n_train]
        group_val = items[n_train:]
        
        train_set.extend(group_train)
        val_set.extend(group_val)
        
        print(f"  {prefix}: {n_total} total -> {len(group_train)} Train, {len(group_val)} Val")

    print(f"\nTotal: {len(train_set)} Train, {len(val_set)} Val")

    # 4. Copy Files
    def copy_files(dataset, split_name):
        for img_path, label_path in dataset:
            shutil.copy(img_path, OUTPUT_DIR / 'images' / split_name / img_path.name)
            shutil.copy(label_path, OUTPUT_DIR / 'labels' / split_name / label_path.name)
            
    copy_files(train_set, 'train')
    copy_files(val_set, 'val')

    # 5. Create data.yaml
    data_yaml = {
        'path': str(OUTPUT_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 8,
        'names': ['NILM', 'ENDO', 'INFL', 'ASCUS', 'LSIL', 'HSIL', 'ASCH', 'SCC']
    }
    
    with open(OUTPUT_DIR / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f)
        
    print(f"Dataset prepared at {OUTPUT_DIR}")
    print(f"Data YAML: {OUTPUT_DIR}/data.yaml")

if __name__ == "__main__":
    main()
