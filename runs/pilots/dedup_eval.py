"""Sensitivity check: A and D on the test split without the 23 images that have a near-identical copy (dHash
distance <= 1) in train/val. CPU only (GPU busy). Output: runs/pilots/dedup_eval.json"""
import json
from pathlib import Path
from ultralytics import RTDETR, YOLO
R = Path(__file__).resolve().parents[2]
dup = set(json.loads((R / "runs/pilots/near_duplicates.json").read_text())["test_images_with_match_d<=1"])
img_dir = R / "data/processed/yolo_format/images/test"
keep = [str(p) for p in sorted(img_dir.iterdir()) if p.name not in dup]
lst = R / "runs/pilots/test_dedup.txt"
lst.write_text("\n".join(keep))
names = ['Bicycle', 'Boat', 'Bottle', 'Bus', 'Car', 'Cat', 'Chair', 'Cup', 'Dog', 'Motorbike', 'People', 'Table']
yml = R / "runs/pilots/test_dedup.yaml"
yml.write_text(f"path: {R}\ntrain: {lst}\nval: {lst}\ntest: {lst}\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
out = {"n_images": len(keep), "excluded": len(dup)}
for e, w, cls in (("A", "runs/train/yolov8n_raw_baseline-2/weights/best.pt", YOLO),
                  ("D", "runs/train/rtdetr_raw_experiment/weights/best.pt", RTDETR)):
    m = cls(str(R / w)).val(data=str(yml), split="test", imgsz=640, batch=8, conf=0.001, iou=0.7, device="cpu",
                            plots=False, verbose=False, project=str(R / "runs/pilots/val"), name=f"dedup_{e}", exist_ok=True)
    out[e] = {"map50": float(m.box.map50), "map50_95": float(m.box.map)}
    print(e, out[e], flush=True)
    (R / "runs/pilots/dedup_eval.json").write_text(json.dumps(out, indent=1))
