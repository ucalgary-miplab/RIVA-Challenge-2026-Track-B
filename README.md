# RIVA Challenge - Inference Optimization

This repository contains the necessary scripts and configurations to run the inference pipeline and reproduce the optimized testing methodology for the RIVA Challenge (Cervical Cytology Object Detection) final evaluation phase.

## Prerequisites
Ensure you have the required dependencies installed:
```bash
pip install -r requirements.txt
```

## Directory Structure
- `scripts/`: Contains the core Python scripts for data preparation, inference, and predictions refinement.
- `configs/`: Contains the necessary YAML configuration files defining dataset splits and labels.

## Methodology Steps

### 1. Dataset Preparation
Convert the varied raw datasets into a standardized format with fixed 100x100 bounding boxes centered on the nuclei.
- **RIVA Dataset:** `python scripts/convert_riva.py`
- **APACS Dataset:** `python scripts/convert_apacs.py`
- **SipakMed Dataset:** `python scripts/convert_sipakmed_tiled.py`

### 2. Inference Pipeline (Hyperparameter Optimization)
To generate predictions using the subclass-specific ensemble and density-based dynamic non-maximum suppression (NMS):
```bash
python scripts/run_split_inference.py
```
This script dynamically applies specialized Test-Time Augmentations (TTA) based on the image's suspected diagnosis. You may adjust parameters such as base IoU thresholds inside the script or configure different Test-Time Augmentation strategies (`flip_only`, `rot_flip_scale`, `d4_clahe_scale`) to optimize test-time latency and recall.

### 3. Nucleus Centering Refinement
To apply the final structural heuristic that translates bounding boxes to perfectly center the densest chromocenter in the localized patch:
```bash
python scripts/refine_detections.py
```

## Referencing
This codebase is an accompaniment to the full methodology report outlining the data augmentation, cascades, and conditional inference strategies used for the RIVA challenge.
