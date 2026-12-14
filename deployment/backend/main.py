from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

LOCAL_MODEL = Path(__file__).parent / "best.pt"
REPO_MODEL = Path(__file__).resolve().parents[2] / "models" / "best.pt"
MODEL_PATH = LOCAL_MODEL if LOCAL_MODEL.exists() else REPO_MODEL

app = FastAPI(title="Palm Leaf Disease Classifier API")

model = YOLO(str(MODEL_PATH))


@app.get("/")
def health_check():
    return {"status": "ok", "classes": list(model.names.values())}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar")

    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Gambar tidak bisa dibaca")

    result = model.predict(image, imgsz=224, verbose=False)[0]
    probs = result.probs

    return {
        "class": model.names[probs.top1],
        "confidence": round(float(probs.top1conf), 4),
        "probabilities": {
            model.names[i]: round(float(p), 4) for i, p in enumerate(probs.data.tolist())
        },
    }
