"""FastAPI prediction API for RIVA Cell Detection (YOLO11x, 8 classes)."""

import os
import threading
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from torchvision.ops import nms
from ultralytics import YOLO

CLASS_NAMES = ["NILM", "ENDO", "INFL", "ASCUS", "LSIL", "HSIL", "ASCH", "SCC"]

MODEL_PATH = os.environ.get("MODEL_PATH", "checkpoints/epoch7_fp16.onnx")

model = None
model_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print(f"Loading model from {MODEL_PATH} ...")
    model = YOLO(MODEL_PATH)
    # Warm up with a dummy image
    dummy = np.zeros((64, 64, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=64, verbose=False)
    print("Model loaded and warmed up.")
    yield


app = FastAPI(title="RIVA Cell Detection API", lifespan=lifespan)


@app.get("/health")
def health():
    import onnxruntime as ort
    providers = ort.get_available_providers()
    device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": MODEL_PATH,
        "device": device,
        "onnx_providers": providers,
    }


@app.get("/")
def root():
    return RedirectResponse(url="/static/index.html")


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    conf_threshold: float = Query(0.001, ge=0.0, le=1.0),
    iou_threshold: float = Query(0.7, ge=0.0, le=1.0),
    flip_tta: bool = Query(False),
    fixed_size: int = Query(100, ge=0),
):
    contents = await file.read()
    img = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse(status_code=400, content={"error": "Could not decode image"})

    H, W = img.shape[:2]

    start = time.perf_counter()
    with model_lock:
        if flip_tta:
            all_boxes, all_scores, all_classes = _predict_flip_tta(
                img, W, H, conf_threshold, iou_threshold
            )
        else:
            all_boxes, all_scores, all_classes = _predict_single(
                img, conf_threshold, iou_threshold
            )
    inference_time_ms = (time.perf_counter() - start) * 1000

    # Fixed box size (applied before NMS)
    if fixed_size > 0 and len(all_boxes) > 0:
        all_boxes = _apply_fixed_size(all_boxes, fixed_size)

    # Global NMS
    if len(all_boxes) > 0:
        boxes_cat = torch.cat(all_boxes)
        scores_cat = torch.cat(all_scores)
        classes_cat = torch.cat(all_classes)

        keep = nms(boxes_cat, scores_cat, iou_threshold)
        final_boxes = boxes_cat[keep]
        final_scores = scores_cat[keep]
        final_classes = classes_cat[keep]
    else:
        final_boxes, final_scores, final_classes = [], [], []

    # Format output
    detections = []
    for i in range(len(final_boxes)):
        x1, y1, x2, y2 = final_boxes[i].numpy()
        cls_id = int(final_classes[i].numpy())
        detections.append(
            {
                "class_id": cls_id,
                "class_name": CLASS_NAMES[cls_id],
                "x": float((x1 + x2) / 2),
                "y": float((y1 + y2) / 2),
                "width": float(x2 - x1),
                "height": float(y2 - y1),
                "confidence": float(final_scores[i].numpy()),
            }
        )

    return {
        "filename": file.filename,
        "image_width": W,
        "image_height": H,
        "num_detections": len(detections),
        "inference_time_ms": round(inference_time_ms, 2),
        "detections": detections,
    }


def _predict_single(img, conf, iou):
    results = model.predict(img, imgsz=1024, conf=conf, iou=iou, max_det=300, verbose=False)
    res = results[0]
    boxes, scores, classes = [], [], []
    if len(res.boxes) > 0:
        boxes.append(res.boxes.xyxy.cpu())
        scores.append(res.boxes.conf.cpu())
        classes.append(res.boxes.cls.cpu())
    return boxes, scores, classes


def _predict_flip_tta(img, W, H, conf, iou):
    images = [img, cv2.flip(img, 1), cv2.flip(img, 0)]
    results_list = [
        model.predict(im, imgsz=1024, conf=conf, iou=iou, max_det=300, verbose=False)[0]
        for im in images
    ]

    all_boxes, all_scores, all_classes = [], [], []

    # Original
    if len(results_list[0].boxes) > 0:
        all_boxes.append(results_list[0].boxes.xyxy.cpu())
        all_scores.append(results_list[0].boxes.conf.cpu())
        all_classes.append(results_list[0].boxes.cls.cpu())

    # Flip LR — invert x: x' = W - x
    if len(results_list[1].boxes) > 0:
        boxes_lr = results_list[1].boxes.xyxy.cpu().clone()
        boxes_lr[:, [0, 2]] = W - boxes_lr[:, [2, 0]]
        all_boxes.append(boxes_lr)
        all_scores.append(results_list[1].boxes.conf.cpu())
        all_classes.append(results_list[1].boxes.cls.cpu())

    # Flip UD — invert y: y' = H - y
    if len(results_list[2].boxes) > 0:
        boxes_ud = results_list[2].boxes.xyxy.cpu().clone()
        boxes_ud[:, [1, 3]] = H - boxes_ud[:, [3, 1]]
        all_boxes.append(boxes_ud)
        all_scores.append(results_list[2].boxes.conf.cpu())
        all_classes.append(results_list[2].boxes.cls.cpu())

    return all_boxes, all_scores, all_classes


def _apply_fixed_size(box_list, fixed_size):
    half = fixed_size / 2
    new_list = []
    for b in box_list:
        cx = (b[:, 0] + b[:, 2]) / 2
        cy = (b[:, 1] + b[:, 3]) / 2
        b_new = b.clone()
        b_new[:, 0] = cx - half
        b_new[:, 1] = cy - half
        b_new[:, 2] = cx + half
        b_new[:, 3] = cy + half
        new_list.append(b_new)
    return new_list


app.mount("/static", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
