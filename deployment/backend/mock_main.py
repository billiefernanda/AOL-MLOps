import random

from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="Palm Leaf Disease Classifier API (MOCK)")

CLASSES = ["daun_sakit", "daun_sehat"]


@app.get("/")
def health_check():
    return {"status": "ok (mock)", "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar")

    await file.read()
    p_sakit = round(random.uniform(0.0, 1.0), 4)
    probabilities = {"daun_sakit": p_sakit, "daun_sehat": round(1 - p_sakit, 4)}
    top_class = max(probabilities, key=probabilities.get)

    return {
        "class": top_class,
        "confidence": probabilities[top_class],
        "probabilities": probabilities,
    }
