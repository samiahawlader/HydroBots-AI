"""HydroBots floating-bottle training, reproducible and restartable."""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars

REPO = "gatilin/rf100-vl"
SPLITS = {"train": "train", "valid": "val", "test": "test"}
disable_progress_bars()


def fetch(split, filename):
    return Path(hf_hub_download(
        repo_id=REPO, filename=f"floating-waste/{split}/{filename}",
        repo_type="dataset", token=False,
    ))


def label_rows(boxes, width, height):
    rows = []
    for x, y, w, h in boxes:
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x+w), min(height, y+h)
        if right > left and bottom > top:
            coords = ((left+right)/(2*width), (top+bottom)/(2*height),
                      (right-left)/width, (bottom-top)/height)
            rows.append("0 " + " ".join(f"{v:.6f}" for v in coords))
    return "\n".join(rows)


def prepare(data, backup, pilot=False, workers=8):
    """Preserve source partitions, normalized labels, and full provenance."""
    data.mkdir(parents=True, exist_ok=True)
    backup.mkdir(parents=True, exist_ok=True)
    manifest = []
    seen = set()
    # Test first, then validation, then training. Exact duplicate images
    # crossing partitions are removed from the later partition.
    for split in ("test", "valid", "train"):
        target = SPLITS[split]
        source_ann = fetch(split, "_annotations.coco.json")
        shutil.copy2(source_ann, backup / f"{split}_annotations.coco.json")
        source = json.loads(source_ann.read_text())
        class_id = next(c["id"] for c in source["categories"] if c["name"].lower() == "bottle")
        boxes = defaultdict(list)
        for ann in source["annotations"]:
            if ann["category_id"] == class_id:
                boxes[ann["image_id"]].append(ann["bbox"])
        images = source["images"]
        if pilot:
            positive = [im for im in images if boxes[im["id"]]]
            negative = [im for im in images if not boxes[im["id"]]]
            p, n = {"train": (160, 40), "valid": (45, 15), "test": (15, 5)}[split]
            rng = random.Random(42)
            images = rng.sample(positive, min(p, len(positive))) + rng.sample(negative, min(n, len(negative)))
        image_dir, label_dir = data / "images" / target, data / "labels" / target
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        def download(im):
            name = f"{im['id']}_{Path(im['file_name']).name}"
            output = image_dir / name
            if not output.exists():
                shutil.copy2(fetch(split, im["file_name"]), output)
            rows = label_rows(boxes[im["id"]], im["width"], im["height"])
            (label_dir / output.with_suffix(".txt").name).write_text(rows)
            digest = hashlib.sha256(output.read_bytes()).hexdigest()
            return im, output, digest, len(rows.splitlines())

        count = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for im, output, digest, instances in pool.map(download, images):
                include = digest not in seen
                seen.add(digest)
                manifest.append({
                    "source_split": split, "image_id": im["id"],
                    "source_filename": im["file_name"], "file": str(output.relative_to(data)),
                    "bottles": instances, "sha256": digest, "included": include,
                })
                count += include
        print(target, count, "unique images", flush=True)
        paths = [row["file"] for row in manifest if row["source_split"] == split and row["included"]]
        (data / f"{target}.txt").write_text("\n".join(str(data / p) for p in paths)+"\n")
    with (backup / "manifest.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    dataset = {"path": str(data), "train": "train.txt", "val": "val.txt",
               "test": "test.txt", "names": {0: "bottle"}}
    (data / "data.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False))
    shutil.copy2(Path(hf_hub_download(REPO, "floating-waste/README.dataset.txt", repo_type="dataset", token=False)), backup / "README.dataset.txt")
    return data / "data.yaml"


def audit(data, backup, batch=32):
    """Rank natural-water views using CLIP as a scene heuristic; inspect gallery."""
    import torch
    import numpy as np
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    import matplotlib.pyplot as plt
    device = "cuda" if torch.cuda.is_available() else "cpu"
    identifier = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(identifier).to(device).eval()
    processor = CLIPProcessor.from_pretrained(identifier)
    prompts = [
        "a forward facing view of a natural pond or river at water level from a small boat, with floating debris",
        "a view of a natural lake or canal from above, looking straight down from a bridge or drone",
        "a swimming pool or artificial tank with bright tile walls and clear blue water",
        "a dry indoor scene or land with no surrounding water",
    ]
    scores = []
    with (backup / "manifest.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["included"] == "True"]
    for start in range(0, len(rows), batch):
        chunk = rows[start:start+batch]
        imgs = []
        for r in chunk:
            with Image.open(data / r["file"]) as im:
                imgs.append(im.convert("RGB"))
        inputs = processor(text=prompts, images=imgs, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            probs = model(**inputs).logits_per_image.softmax(dim=1).cpu().numpy()
        for r, prob in zip(chunk, probs):
            scores.append({**r, "natural_forward_score": float(prob[0]), "scene_argmax": int(np.argmax(prob))})
        if start % 256 == 0:
            print("Scene audit", min(start+batch,len(rows)), "/", len(rows), flush=True)
    with (backup / "scene_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    for split, target in SPLITS.items():
        group = [r for r in scores if r["source_split"] == split]
        chosen = [r for r in group if r["scene_argmax"] == 0 and r["natural_forward_score"] >= .40]
        print("Natural heuristic", target, len(chosen), "of", len(group))
        (data / f"natural_{target}.txt").write_text("\n".join(str(data/r["file"]) for r in chosen)+"\n")
    group = sorted([r for r in scores if r["source_split"] == "train"], key=lambda r: r["natural_forward_score"], reverse=True)
    candidates = group[:12] + group[-12:]
    fig, axes = plt.subplots(6,4,figsize=(14,13))
    for ax, r in zip(axes.flat, candidates):
        with Image.open(data/r["file"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{r['image_id']} / {r['natural_forward_score']:.2f}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(backup / "scene_audit_gallery.jpg", dpi=130)
    plt.close(fig)
    # Preserve all source training data in the main stage; the ranked subset
    # is an optional second stage only after the gallery is reviewed.
    dataset = {"path": str(data), "train": "natural_train.txt", "val": "val.txt",
               "test": "test.txt", "names": {0: "bottle"}}
    (data / "natural.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False))
    shutil.copy2(data/"natural.yaml", backup/"natural.yaml")
    return data / "natural.yaml"


def train(data, backup, stage, epochs=50, imgsz=640, batch=16, device="0", init="yolo11n.pt"):
    """Save last/best each epoch into the persistent backup directory."""
    import torch
    from ultralytics import YOLO
    run = backup / "runs" / stage
    run.mkdir(parents=True, exist_ok=True)
    dataset = data / ("natural.yaml" if stage == "natural" else "data.yaml")
    last = run / "weights" / "last.pt"
    marker = run / "completed.json"
    if marker.exists():
        print("Already completed:", marker.read_text())
        return run / "weights" / "best.pt"
    if last.exists():
        # An unfinished Ultralytics checkpoint retains its optimizer state.
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        resumable = checkpoint.get("optimizer") is not None and checkpoint.get("epoch", -1) >= 0
        del checkpoint
        if resumable:
            model = YOLO(str(last))
            model.train(resume=True, data=str(dataset), device=device)
        else:
            # Completed/stripped prior checkpoint can initialize a new run.
            raise RuntimeError(f"{last} has no optimizer state; evaluate it or choose a new stage.")
    else:
        model = YOLO(init)
        model.train(data=str(dataset), epochs=epochs, imgsz=imgsz, batch=batch,
                    device=device, seed=42, project=str(backup/"runs"), name=stage,
                    exist_ok=True, workers=2, patience=15, save=True, save_period=5,
                    plots=True, degrees=5.0, hsv_h=0.015, hsv_s=0.35, hsv_v=0.35,
                    fliplr=0.5, flipud=0.0, mosaic=0.5, close_mosaic=10)
    best = run / "weights" / "best.pt"
    assert best.exists(), best
    marker.write_text(json.dumps({"best": str(best), "sha256": hashlib.sha256(best.read_bytes()).hexdigest()}, indent=2))
    print("Verified persistent checkpoint:", marker.read_text())
    return best


def evaluate(data, backup, checkpoint, imgsz=640, device="0"):
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    output = {}
    for name, test_list in (("source_test", "test.txt"), ("natural_heuristic_test", "natural_test.txt")):
        candidate = data/test_list
        if not candidate.exists() or not candidate.read_text().strip():
            continue
        cfg = data / f"{name}.yaml"
        cfg.write_text(yaml.safe_dump({"path": str(data), "train": "train.txt",
                 "val": "val.txt", "test": test_list, "names": {0:"bottle"}}))
        metrics = model.val(data=str(cfg), split="test", imgsz=imgsz, device=device, plots=True,
                            project=str(backup/"evaluations"), name=name, exist_ok=True)
        output[name] = {"precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                         "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
                         "images": len(candidate.read_text().splitlines())}
    (backup/"evaluation.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))
    return output


def video_check(checkpoint, video_folder, backup, imgsz=640, device="0"):
    from ultralytics import YOLO
    import cv2
    detector = YOLO(str(checkpoint))
    output = []
    previews = backup/"flow_video_predictions"
    previews.mkdir(parents=True,exist_ok=True)
    for video in sorted(Path(video_folder).glob("*.avi")):
        cap = cv2.VideoCapture(str(video))
        total, hits = 0, 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        writer = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = detector.predict(frame, conf=.25, imgsz=imgsz, device=device, verbose=False)[0]
                hits += bool(len(result.boxes))
                total += 1
                if writer is None:
                    h,w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(previews/(video.stem+".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot create video preview")
                writer.write(result.plot())
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        output.append({"video":video.name,"frames":total,"frames_with_prediction":hits})
        print(output[-1],flush=True)
    (previews/"summary.json").write_text(json.dumps(output,indent=2))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","audit","train","evaluate","videos"])
    parser.add_argument("--data",type=Path,default=Path("./data/bottles"))
    parser.add_argument("--backup",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--stage",default="full")
    parser.add_argument("--epochs",type=int,default=50)
    parser.add_argument("--imgsz",type=int,default=640)
    parser.add_argument("--batch",type=int,default=16)
    parser.add_argument("--device",default="0")
    parser.add_argument("--init",default="yolo11n.pt")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--videos",type=Path)
    args=parser.parse_args()
    args.backup.mkdir(parents=True,exist_ok=True)
    if args.action=="prepare": prepare(args.data,args.backup,args.pilot,args.workers)
    elif args.action=="audit": audit(args.data,args.backup)
    elif args.action=="train": train(args.data,args.backup,args.stage,args.epochs,args.imgsz,args.batch,args.device,args.init)
    elif args.action=="evaluate": evaluate(args.data,args.backup,args.checkpoint,args.imgsz,args.device)
    else: video_check(args.checkpoint,args.videos,args.backup,args.imgsz,args.device)


if __name__=="__main__":
    main()

