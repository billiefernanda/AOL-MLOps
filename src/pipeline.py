import argparse
import json
import shutil
from pathlib import Path

from prefect import flow, task

from src.evaluate import evaluate
from src.prepare_data import prepare
from src.train import train
from src.validate_data import validate


@task(name="prepare")
def prepare_task(raw_dir: str, clean_dir: str, data_dir: str):
    prepare(raw_dir, clean_dir, data_dir)


@task(name="validate")
def validate_task(data_dir: str):
    try:
        validate(data_dir)
    except SystemExit as e:
        if e.code:
            raise RuntimeError("Validasi data gagal")


@task(name="train", retries=1)
def train_task(data_dir: str, epochs: int, imgsz: int, batch: int, lr0: float, project: str):
    train(data_dir, epochs, imgsz, batch, lr0, project)


@task(name="evaluate")
def evaluate_task(model_path: str, data_dir: str, metrics_path: str) -> dict:
    evaluate(model_path, data_dir, metrics_path)
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


MODEL_PATH = Path("models/best.pt")
METRICS_PATH = Path("metrics.json")
BACKUP_DIR = Path("models/backup")


@task(name="backup")
def backup_task():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for path in (MODEL_PATH, METRICS_PATH):
        if path.exists():
            shutil.copy2(path, BACKUP_DIR / path.name)


@task(name="restore")
def restore_task():
    for path in (MODEL_PATH, METRICS_PATH):
        backup = BACKUP_DIR / path.name
        if backup.exists():
            shutil.copy2(backup, path)
    print("Model lama dikembalikan")


@task(name="quality-gate")
def quality_gate_task(metrics: dict, min_acc: float):
    top1 = float(metrics["top1_accuracy"])
    print(f"top1: {top1:.4f} (min {min_acc})")
    if top1 < min_acc:
        raise RuntimeError(f"Akurasi {top1:.2%} di bawah ambang {min_acc:.0%}")


@flow(name="sawit-pipeline", log_prints=True)
def sawit_pipeline(
    raw_dir: str = "data/raw",
    clean_dir: str = "data/clean_sawit",
    data_dir: str = "data/sawit_dataset",
    epochs: int = 15,
    imgsz: int = 224,
    batch: int = 16,
    lr0: float = 0.001,
    project: str = "sawit-mlops",
    min_acc: float = 0.90,
):
    prepare_task(raw_dir, clean_dir, data_dir)
    validate_task(data_dir)
    backup_task()
    train_task(data_dir, epochs, imgsz, batch, lr0, project)
    metrics = evaluate_task(str(MODEL_PATH), data_dir, str(METRICS_PATH))

    try:
        quality_gate_task(metrics, min_acc)
    except Exception:
        restore_task()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--min-acc", type=float, default=0.90)
    args = parser.parse_args()

    sawit_pipeline(
        raw_dir=args.raw,
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        min_acc=args.min_acc,
    )
