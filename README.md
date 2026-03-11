# RIVA Challenge 2026 — Track B: Detection Solution

8-class cell detection and classification in Pap smear images using YOLO11x, developed for the [RIVA Cervical Cytology Challenge](https://lia-ditella.github.io/rivachallenge/) (ISBI 2026).

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ with a CUDA-capable GPU.

## Directory Structure

```
├── api.py                     # FastAPI prediction server with web UI
├── static/
│   └── index.html             # Web UI for interactive detection
├── checkpoints/
│   ├── epoch7.pt              # YOLO11x fine-tuned weights (LFS)
│   └── epoch7_fp16.onnx       # FP16 ONNX model for faster inference (LFS)
├── configs/
│   └── yolo11x_finetune_riva_all_20epochs_final.yaml
├── scripts/
│   ├── convert_apacs.py       # Convert APACS dataset
│   ├── convert_riva.py        # Convert RIVA dataset
│   ├── convert_sipakmed_tiled.py  # Convert SipakMed dataset
│   ├── prepare_specific_finetune_data.py
│   ├── infer.py               # Single-image inference with prior-guided NMS
│   ├── run_split_inference.py  # Full split inference pipeline
│   └── refine_detections.py   # Nucleus centering refinement
├── export_onnx.py             # Export .pt to ONNX (FP32 + FP16)
└── requirements.txt
```

## Web UI

Start the API server and open `http://localhost:8000` in a browser:

```bash
python api.py
```

The UI lets you upload an image, adjust detection parameters (confidence threshold, IoU threshold, flip TTA, fixed box size), and visualize bounding box predictions overlaid on the image.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Redirects to the web UI |
| `GET` | `/health` | Health check and model status |
| `POST` | `/predict` | Run detection on an uploaded image |

## Methodology

### 1. Dataset Preparation
Convert raw datasets into a standardized format with fixed 100x100 bounding boxes centered on nuclei:
- **RIVA:** `python scripts/convert_riva.py`
- **APACS:** `python scripts/convert_apacs.py`
- **SipakMed:** `python scripts/convert_sipakmed_tiled.py`

### 2. Inference Pipeline
Generate predictions using subclass-specific TTA and density-based dynamic NMS:
```bash
python scripts/run_split_inference.py \
    --img-dir /path/to/test/images \
    --model checkpoints/epoch7.pt \
    --output submission.csv
```

The pipeline:
1. **Splits** images into subgroups by filename prefix (HSIL, SCC, LSIL, ASCUS, DEFAULT)
2. **Detects** each subgroup with per-class TTA strategies (`flip_only`, `rot_flip_scale`, `d4_clahe_scale`) and optimized NMS thresholds
3. **Merges** all subgroup detections

### 3. Nucleus Centering Refinement
Apply a structural heuristic to center bounding boxes on the densest chromocenter:
```bash
python scripts/refine_detections.py
```

### 4. ONNX Export (Optional)
Export the model to ONNX format for faster inference:
```bash
python export_onnx.py
```
Produces both FP32 and FP16 variants with dynamic batch size.

## Classes

| ID | Class | Description |
|----|-------|-------------|
| 0 | NILM | Negative for Intraepithelial Lesion or Malignancy |
| 1 | ENDO | Endocervical cells |
| 2 | INFL | Inflammatory cells |
| 3 | ASCUS | Atypical Squamous Cells of Undetermined Significance |
| 4 | LSIL | Low-grade Squamous Intraepithelial Lesion |
| 5 | HSIL | High-grade Squamous Intraepithelial Lesion |
| 6 | ASCH | Atypical Squamous Cells, cannot exclude HSIL |
| 7 | SCC | Squamous Cell Carcinoma |

## License

See [LICENSE](LICENSE).
