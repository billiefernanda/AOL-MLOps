import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from src.prepare_data import CLASS_MAP, prepare
from src.validate_data import validate

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best.pt"
METRICS_PATH = ROOT / "metrics.json"
API_PATH = ROOT / "deployment" / "backend" / "main.py"

MIN_TOP1_ACCURACY = 0.90
EXPECTED_CLASSES = {"daun_sakit", "daun_sehat"}


def _create_image(path: Path, size=(24, 24), color=(20, 140, 20)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")


def _image_bytes(size=(224, 224), color=(40, 140, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


# ---------- Data ----------

def test_unit_validate_valid_dataset(tmp_path: Path):
    _create_image(tmp_path / "daun_sehat" / "img_1.jpg", color=(0, 150, 0))
    _create_image(tmp_path / "daun_sakit" / "img_2.jpg", color=(150, 90, 0))

    validate(str(tmp_path))


def test_integration_prepare_and_validate(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    clean_dir = tmp_path / "clean_sawit"
    output_dir = tmp_path / "sawit_dataset"

    for raw_folder in CLASS_MAP:
        for i in range(10):
            _create_image(raw_dir / raw_folder / f"sample_{i}.jpg")

    prepare(str(raw_dir), str(clean_dir), str(output_dir))

    assert output_dir.exists()
    for split_name in ("train", "val", "test"):
        assert (output_dir / split_name).exists()

    validate(str(output_dir))


def test_quality_gate_rejects_corrupted_file(tmp_path: Path):
    bad_file = tmp_path / "daun_sakit" / "broken.jpg"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_bytes(b"")

    with pytest.raises(SystemExit) as exc_info:
        validate(str(tmp_path))

    assert exc_info.value.code == 1


# ---------- Model ----------

def test_quality_gate_metrics_threshold():
    assert METRICS_PATH.exists(), "metrics.json tidak ada"

    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert "top1_accuracy" in data
    assert "top5_accuracy" in data

    top1 = float(data["top1_accuracy"])
    assert 0.0 <= top1 <= 1.0
    assert top1 >= MIN_TOP1_ACCURACY


def test_model_artifact_loads_with_expected_classes():
    from ultralytics import YOLO

    assert MODEL_PATH.exists(), "best.pt tidak ada"

    model = YOLO(str(MODEL_PATH))
    assert model.task == "classify"
    assert set(model.names.values()) == EXPECTED_CLASSES


# ---------- API ----------

@pytest.fixture(scope="module")
def api_client():
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("deployment_api", API_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return TestClient(module.app)


def test_api_health_check(api_client):
    response = api_client.get("/")
    assert response.status_code == 200
    assert set(response.json()["classes"]) == EXPECTED_CLASSES


def test_api_predict_returns_valid_prediction(api_client):
    response = api_client.post(
        "/predict",
        files={"file": ("leaf.jpg", _image_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200

    body = response.json()
    assert body["class"] in EXPECTED_CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == EXPECTED_CLASSES
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_api_rejects_non_image_file(api_client):
    response = api_client.post(
        "/predict",
        files={"file": ("notes.txt", b"bukan gambar", "text/plain")},
    )
    assert response.status_code == 400
