"""Resumable inland-water detector experiments for a 4 GiB MangoLab GPU."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import time

import torch
import yaml
from ultralytics import YOLO
import hydrobots_train as ht

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "HydroBots/dataset/bottle_v3"
OUT = ROOT / "HydroBots/experiments/mango_bottle_v3"
MODELS = ROOT / "HydroBots/models/detection"
LOGS = ROOT / "HydroBots/logs"


def wait_for_dataset():
    while not (DATA / "data.yaml").exists():
        print("Waiting for prepared labelled dataset", flush=True)
        time.sleep(30)
    for name in ("train", "val", "test"):
        assert (DATA / f"{name}.txt").exists()
        print(name, len((DATA / f"{name}.txt").read_text().splitlines()), flush=True)
    assert (OUT / "manifest.csv").exists()


def train_stage(name, config, initial, epochs, image_size, learning_rate=None):
    run = OUT / "runs" / name
    best, last = run / "weights/best.pt", run / "weights/last.pt"
    marker = run / "completed.json"
    if marker.exists():
        assert best.exists()
        return best
    resume = False
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        resume = saved.get("optimizer") is not None and saved.get("epoch", -1) >= 0
        del saved
        if not resume:
            raise RuntimeError(f"Existing stage is finished or stripped: {last}. Review it before starting another stage.")
    if resume:
        YOLO(str(last)).train(resume=True, data=str(config), device=0, batch=8, workers=1)
    else:
        options = dict(data=str(config), epochs=epochs, imgsz=image_size, batch=8,
                       device=0, workers=1, seed=42, project=str(OUT/"runs"),
                       name=name, exist_ok=True, save=True, save_period=5, patience=15,
                       degrees=5.0, hsv_h=.015, hsv_s=.35, hsv_v=.35, fliplr=.5,
                       flipud=0.0, mosaic=.5, close_mosaic=min(10, epochs//2),
                       cache=False, plots=True)
        if learning_rate is not None:
            options.update(optimizer="AdamW", lr0=learning_rate, lrf=.1, warmup_epochs=1)
        YOLO(str(initial)).train(**options)
    assert best.exists()
    marker.write_text(json.dumps({"path": str(best), "sha256": hashlib.sha256(best.read_bytes()).hexdigest()}, indent=2))
    return best


def val_metrics(weights, config, split, image_size, name):
    metrics = YOLO(str(weights)).val(data=str(config), split=split, imgsz=image_size,
                                    batch=8, workers=1, device=0, plots=True,
                                    project=str(OUT/"evaluation"), name=name, exist_ok=True)
    return {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
            "inference_ms_gpu": float(metrics.speed["inference"])}


def main():
    wait_for_dataset()
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    # CLIP ranks water scenes; its scene score is a heuristic. Review gallery
    # and preserve source data, including negative frames, in broad training.
    if not (OUT/"scene_scores.csv").exists():
        ht.audit(DATA, OUT, batch=8)
    natural_config = DATA/"natural.yaml"
    natural_config.write_text(yaml.safe_dump({"path":str(DATA), "train":"natural_train.txt",
                   "val":"natural_val.txt", "test":"natural_test.txt", "names":{0:"bottle"}}))
    assert len((DATA/"natural_train.txt").read_text().splitlines()) > 100
    # Start from the official nano model if previous Colab weights weren't recovered.
    previous = MODELS/"previous_selected_bottle_yolo11n.pt"
    origin = previous if previous.exists() else "yolo11n.pt"
    full = train_stage("full_768", DATA/"data.yaml", origin, 60, 768)
    focus = train_stage("natural_768_low_lr", natural_config, full, 15, 768, .0003)

    candidates = {}
    for name, weights in (("full_768", full), ("natural_768_low_lr", focus)):
        for size in (640, 768):
            key = f"{name}_{size}"
            candidates[key] = {"weights": str(weights), "imgsz": size,
                 "natural_val": val_metrics(weights, natural_config, "val", size, key+"_natural_val"),
                 "all_val": val_metrics(weights, DATA/"data.yaml", "val", size, key+"_all_val")}
    (OUT/"candidate_validation.json").write_text(json.dumps(candidates, indent=2))
    # Selection uses only validation. Prefer the faster input size if the
    # natural-domain mAP50-95 is within 0.5 percentage points of the best.
    best_score = max(v["natural_val"]["map50_95"] for v in candidates.values())
    eligible = [(key,v) for key,v in candidates.items()
                if v["natural_val"]["map50_95"] >= best_score-.005]
    name, selected = min(eligible, key=lambda item:(item[1]["imgsz"], -item[1]["natural_val"]["map50_95"]))
    final = MODELS/"selected_bottle_mango_v3.pt"
    shutil.copy2(selected["weights"], final)
    evidence = {"selected":name,"sha256":hashlib.sha256(final.read_bytes()).hexdigest(),
                "all_test": val_metrics(final, DATA/"data.yaml", "test", selected["imgsz"], "selected_all_test"),
                "natural_test": val_metrics(final, natural_config, "test", selected["imgsz"], "selected_natural_test")}
    (OUT/"selected_evaluation.json").write_text(json.dumps(evidence, indent=2))
    print("FINAL", json.dumps(evidence, indent=2), flush=True)
    ht.video_check(final, ROOT/"HydroBots/videos/original", OUT, selected["imgsz"], "0")
    print("COMPLETED", final, flush=True)


if __name__ == "__main__":
    main()

