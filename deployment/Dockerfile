# Image backend REST API (FastAPI + YOLOv8n-cls)
# Build dari root repo: docker build -f deployment/Dockerfile -t sawit-api .
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch versi CPU supaya image jauh lebih kecil
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir ultralytics fastapi uvicorn python-multipart pillow

WORKDIR /app
COPY models/best.pt models/best.pt
COPY deployment/backend/main.py deployment/backend/main.py

WORKDIR /app/deployment/backend
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
