#!/usr/bin/env python
"""Export YOLO11x model from PyTorch (.pt) to ONNX format.

Exports two variants with dynamic batch size:
  - FP32 (epoch7.onnx)        — full precision, maximum accuracy
  - FP16 (epoch7_fp16.onnx)   — half precision, ~2x faster, ~half size
"""
import shutil
from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = "riva-challenge/yolo11x_riva_finetune_10epoch/weights/epoch7.pt"
WEIGHTS_DIR = Path(MODEL_PATH).parent

# Common export kwargs — dynamic batch for TTA compatibility
EXPORT_KWARGS = dict(format="onnx", imgsz=1024, opset=17, simplify=True, dynamic=True)

# FP32 export
print("=== Exporting FP32 (dynamic batch) ===")
model = YOLO(MODEL_PATH)
model.export(**EXPORT_KWARGS, half=False)
fp32_path = WEIGHTS_DIR / "epoch7.onnx"

# FP16 export
print("\n=== Exporting FP16 (dynamic batch) ===")
model = YOLO(MODEL_PATH)
model.export(**EXPORT_KWARGS, half=True)
# ultralytics exports to same name, rename it
fp16_path = WEIGHTS_DIR / "epoch7_fp16.onnx"
shutil.move(str(fp32_path), str(fp16_path))

# Re-export FP32 (since FP16 overwrote it)
print("\n=== Re-exporting FP32 (dynamic batch) ===")
model = YOLO(MODEL_PATH)
model.export(**EXPORT_KWARGS, half=False)

print(f"\n{'='*50}")
print(f"FP32: {fp32_path} ({fp32_path.stat().st_size / 1024 / 1024:.1f} MB)")
print(f"FP16: {fp16_path} ({fp16_path.stat().st_size / 1024 / 1024:.1f} MB)")
print(f"Original .pt: {Path(MODEL_PATH).stat().st_size / 1024 / 1024:.1f} MB")
