FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch (only needed for torchvision.ops.nms / torch.cat)
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir onnxruntime onnx

# Remaining deps (torch/torchvision already installed above)
COPY requirements.txt /tmp/requirements.txt
RUN grep -v -E '^(torch|torchvision)' /tmp/requirements.txt > /tmp/reqs_filtered.txt && \
    pip install --no-cache-dir -r /tmp/reqs_filtered.txt && \
    rm /tmp/requirements.txt /tmp/reqs_filtered.txt

COPY api.py benchmark.py ./
COPY static/ static/

EXPOSE 8000

ENTRYPOINT ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
