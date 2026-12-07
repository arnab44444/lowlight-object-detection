"""
Bengali PDF for the supervisor: what was used for the proposed model (RT-DETR-L, Exp D) and what was optimised,
with code snippets. Numbers are read from runs/optimize_D/*.json and runs/external_cv/summary.csv.
HTML is printed to PDF with Microsoft Edge (headless), which shapes Bengali correctly.

    python make_supervisor_pdf.py   -> RT-DETR-L_Optimization_Report_Bangla.pdf
"""
import csv
import html
import json
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parent
O = R / "runs/optimize_D"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT_PDF = R / "RT-DETR-L_Optimization_Report_Bangla.pdf"


def j(name):
    return json.loads((O / f"{name}.json").read_text())


def code(s):
    return f"<pre><code>{html.escape(s.strip())}</code></pre>"


def table(head, rows, hl=None):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr{}>{}</tr>".format(' class="hl"' if hl and hl(r) else "", "".join(f"<td>{x}</td>" for x in r))
                for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def build():
    base, thr, fp, im, t30, comb = (j(n) for n in ("baseline", "threshold", "fp16", "imgsz", "train30", "combined"))
    f32, f16 = fp["fp32"], fp["fp16"]
    b, a = thr["test_at_0_25"], comb["fp16_test_at_chosen"]
    th = comb["threshold"]
    pct = lambda x: f"{x * 100:.2f}"  # noqa: E731
    args = {k.split(":")[0]: k.split(":", 1)[1].strip() for k in
            (R / "runs/train/rtdetr_raw_experiment/args.yaml").read_text().splitlines() if ":" in k}
    ext = list(csv.DictReader(open(R / "runs/external_cv/summary.csv", encoding="utf-8")))

    summary = table(["", "mAP@50", "mAP@50-95", "Precision", "Recall", "ভুল ডিটেকশন (FP)", "F1", "সময়/ছবি", "FPS"], [
        ("<b>আগে</b> (FP32, conf 0.25)", pct(f32["map50"]), pct(f32["map50_95"]), f"{b['precision'] * 100:.1f}%",
         f"{b['recall'] * 100:.1f}%", f"{b['fp']:,}", f"{b['f1']:.3f}", f"{f32['latency_ms']:.1f} ms", f"{f32['fps']:.1f}"),
        (f"<b>পরে</b> (FP16, conf {th:.2f})", pct(f16["map50"]), pct(f16["map50_95"]), f"{a['precision'] * 100:.1f}%",
         f"{a['recall'] * 100:.1f}%", f"{a['fp']:,}", f"{a['f1']:.3f}", f"{f16['latency_ms']:.1f} ms", f"{f16['fps']:.1f}"),
    ], hl=lambda r: "পরে" in r[0])

    train_rows = [("Model", "RT-DETR-L (Ultralytics 8.4.150), ~32.8M প্যারামিটার, COCO-তে pre-trained <code>rtdetr-l.pt</code> থেকে শুরু"),
                  ("Dataset", "ExDark, ১২টি class; split: train 3,670 / val 1,701 / test 1,991 ছবি (random, seed নির্দিষ্ট)"),
                  ("ইনপুট", "কাঁচা অন্ধকার ছবি, কোনো enhancement (CLAHE/Zero-DCE) ছাড়া; 640 px letterbox"),
                  ("Epoch / Batch", f"{args.get('epochs')} / {args.get('batch')}"),
                  ("Optimizer", "optimizer=auto → AdamW, lr 0.000625, momentum 0.9; warmup 3 epoch; AMP (mixed precision)"),
                  ("Augmentation", f"mosaic (শেষ {args.get('close_mosaic')} epoch বন্ধ), HSV (h 0.015, s 0.7, v {args.get('hsv_v')}), "
                                   "horizontal flip 0.5, translate 0.1, scale 0.5"),
                  ("Loss", "Hungarian (bipartite) matching; classification + L1 box + GIoU loss"),
                  ("Seed", f"{args.get('seed')} (deterministic=True)"),
                  ("Hardware / Software", "NVIDIA RTX 3060 12 GB · PyTorch 2.14.0+cu126 · Python 3.14")]

    thr_rows = [(f"{r['threshold']:.2f}", f"{r['precision'] * 100:.1f}%", f"{r['recall'] * 100:.1f}%", f"{r['f1']:.3f}")
                for r in thr["val_curve"] if r["threshold"] in (0.25, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)]
    im_rows = [(s + (" (val-এ সেরা)" if int(s) == im["chosen_on_val"] else ""), pct(im[s]["val"]["map50_95"]),
                pct(im[s]["test"]["map50"]), pct(im[s]["test"]["map50_95"]),
                f"{im[s]['test_counts_at_0_25']['recall_by_size']['small'] * 100:.1f}%", f"{im[s]['fps']:.1f}")
               for s in ("640", "800", "960")]
    ext_rows = [(r["dataset"], r["n"], r["top1_acc"], r["hit@0.25"], r["image_mAP"])
                for r in ext if r["model"] == "D-opt"]
    ext_a = {r["dataset"]: r["top1_acc"] for r in ext if r["model"] == "A"}

    body = f"""
<h1>প্রস্তাবিত মডেল RT-DETR-L: কী কী ব্যবহার করা হয়েছে এবং কী কী অপ্টিমাইজ করা হয়েছে</h1>
<p class="sub">কম আলোর ছবিতে অবজেক্ট ডিটেকশন (ExDark) · প্রস্তাবিত মডেল = Exp D (RT-DETR-L) · সব সংখ্যা টেস্ট সেটে (১,৯৯১টি ছবি) মাপা, যদি না অন্যভাবে বলা থাকে</p>

<h2>১. সারসংক্ষেপ</h2>
<p>RT-DETR-L-এর উপর চারটি অপ্টিমাইজেশন পরীক্ষা করা হয়েছে। এর মধ্যে দুটি গ্রহণ করা হয়েছে—<b>FP16 inference</b> এবং
<b>validation সেটে বাছাই করা confidence threshold ({th:.2f})</b>। ফলে mAP অপরিবর্তিত রেখে মডেলটি রিয়েল-টাইম
(৩০ FPS-এর উপরে) হয়েছে এবং ভুল ডিটেকশন প্রায় {round(b['fp'] / a['fp'])} ভাগের ১ ভাগে নেমেছে। বাকি দুটি (বড় ইনপুট সাইজ, ৩০ epoch + cosine LR)
উন্নতি দেয়নি, তাই বাতিল।</p>
{summary}
<p class="note">Precision/Recall/FP/F1 এখানে নির্দিষ্ট confidence সীমায় গোনা (TP = সঠিক class এবং IoU ≥ 0.5)। গতি একই সেশনে, একই ২০০টি টেস্ট ছবিতে,
batch 1-এ মাপা। mAP threshold-এর উপর নির্ভর করে না।</p>

<h2>২. কী কী ব্যবহার করা হয়েছে</h2>
{table(["বিষয়", "বিবরণ"], train_rows)}
<h3>ট্রেনিং কোড</h3>
{code('''
from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")                       # COCO pre-trained
model.train(data="data/processed/yolo_format/data.yaml",
            epochs=15, batch=8, imgsz=640,
            optimizer="auto", lr0=0.01,              # auto -> AdamW (lr 0.000625)
            close_mosaic=10, hsv_v=0.4,
            seed=0, deterministic=True)
''')}
<h3>মূল্যায়নের কোড (টেস্ট সেট)</h3>
{code('''
model = RTDETR("runs/train/rtdetr_raw_experiment/weights/best.pt")
m = model.val(data="data/processed/yolo_format/data.yaml", split="test",
              imgsz=640, batch=16, conf=0.001, iou=0.7)
print(m.box.map50, m.box.map)     # 0.8017, 0.5306
''')}

<h2>৩. অপ্টিমাইজেশন ১: Confidence threshold (গৃহীত)</h2>
<p><b>সমস্যা:</b> ডিফল্ট সীমা 0.25-এ RT-DETR-L অনেক অনিশ্চিত বক্সও দেখায়—টেস্টে {b['fp']:,}টি ভুল ডিটেকশন, Precision মাত্র {b['precision'] * 100:.1f}%।
RT-DETR-এর স্কোর YOLO-র মতো করে ক্যালিব্রেট করা নয়, তাই YOLO-র সীমা এর জন্য উপযুক্ত নয়।</p>
<p><b>পদ্ধতি:</b> শুধু <b>validation</b> সেটে 0.05 থেকে 0.95 পর্যন্ত প্রতিটি সীমায় F1 হিসাব করে সর্বোচ্চ F1-এর সীমা বাছাই; তারপর টেস্টে একবার মাপা।</p>
{code('''
THRESHOLDS = np.arange(0.05, 0.96, 0.05)
preds_val, gt_val = predict_split(model, "val")           # conf=0.001 তে সব বক্স
val = [counts(preds_val, gt_val, t) for t in THRESHOLDS]   # TP/FP/FN, IoU >= 0.5
best = max(val, key=lambda r: r["f1"])                    # validation-এ সর্বোচ্চ F1
preds_test, gt_test = predict_split(model, "test")
before = counts(preds_test, gt_test, 0.25)
after  = counts(preds_test, gt_test, best["threshold"])   # শুধু টেস্টে রিপোর্ট
''')}
<p>Validation সেটে বিভিন্ন সীমায় ফল (বাছাই হয়েছে {thr['chosen_threshold']:.2f}):</p>
{table(["Threshold", "Precision", "Recall", "F1"], thr_rows, hl=lambda r: float(r[0]) == thr["chosen_threshold"])}
<p><b>ফল (টেস্ট):</b> ভুল ডিটেকশন {b['fp']:,} → {thr['test_at_chosen']['fp']:,}; Precision {b['precision'] * 100:.1f}% → {thr['test_at_chosen']['precision'] * 100:.1f}%;
F1 {b['f1']:.3f} → {thr['test_at_chosen']['f1']:.3f}। বিনিময়ে Recall {b['recall'] * 100:.1f}% → {thr['test_at_chosen']['recall'] * 100:.1f}%।</p>

<h2>৪. অপ্টিমাইজেশন ২: FP16 (half precision) inference (গৃহীত)</h2>
<p>জিপিইউ-তে ৩২-বিটের বদলে ১৬-বিট সংখ্যায় হিসাব। মডেল বা ওজন বদলায় না, শুধু inference-এর সময় একটি প্যারামিটার।</p>
{code('''
# আগে (FP32)
model.predict(frame, imgsz=640, conf=0.25, device=0)
# পরে (FP16)
model.predict(frame, imgsz=640, conf=0.25, device=0, half=True)

# গতি মাপা: ২০০টি টেস্ট ছবি, ২০টি warm-up, batch 1, CUDA synchronize সহ
for f in frames:
    t0 = time.perf_counter()
    model.predict(f, imgsz=640, conf=0.25, half=True, device=0)
    torch.cuda.synchronize()
    times.append((time.perf_counter() - t0) * 1000)
''')}
{table(["", "mAP@50", "mAP@50-95", "সময়/ছবি", "FPS"], [
        ("FP32", pct(f32["map50"]), pct(f32["map50_95"]), f"{f32['latency_ms']:.1f} ms", f"{f32['fps']:.1f}"),
        ("FP16", pct(f16["map50"]), pct(f16["map50_95"]), f"{f16['latency_ms']:.1f} ms", f"{f16['fps']:.1f}")],
        hl=lambda r: r[0] == "FP16")}
<p><b>ফল:</b> অ্যাকুরেসি অপরিবর্তিত, গতি প্রায় {round((f32['latency_ms'] / f16['latency_ms'] - 1) * 100)}% বেশি—৩০ FPS সীমা পার।</p>

<h2>৫. যা পরীক্ষা করা হয়েছে কিন্তু গ্রহণ করা হয়নি</h2>
<h3>৫.১ বড় ইনপুট সাইজ (inference-এ, নতুন ট্রেনিং ছাড়া)</h3>
{code('model.val(data=..., split="val", imgsz=s)   # s = 640, 800, 960; সেরা সাইজ validation-এ বাছাই')}
{table(["ইনপুট সাইজ", "val mAP@50-95", "টেস্ট mAP@50", "টেস্ট mAP@50-95", "ছোট বস্তু খুঁজে পাওয়া", "FPS"], im_rows,
       hl=lambda r: "সেরা" in r[0])}
<p>800-এ ছোট বস্তু একটু বেশি ধরা পড়ে, কিন্তু validation-এ সামগ্রিক ফল 640-এর চেয়ে ভালো নয় এবং গতি কমে; 960 সবদিকে খারাপ। তাই 640 রাখা হয়েছে।</p>
<h3>৫.২ বেশি ট্রেনিং: ৩০ epoch + cosine learning rate</h3>
{code('''
model = RTDETR("rtdetr-l.pt")
model.train(data=..., epochs=30, cos_lr=True, batch=8, imgsz=640,
            optimizer="auto", close_mosaic=10, hsv_v=0.4, seed=0, deterministic=True)
''')}
{table(["", "টেস্ট mAP@50", "টেস্ট mAP@50-95"], [
        ("১৫ epoch (আগের)", pct(base["test"]["map50"]), pct(base["test"]["map50_95"])),
        ("৩০ epoch + cosine", pct(t30["test"]["map50"]), pct(t30["test"]["map50_95"]))])}
<p>ফল কমেছে (validation-এও), তাই বাতিল। একটিমাত্র ট্রেনিং রান (single seed)-এর ফল।</p>

<h2>৬. চূড়ান্ত অপ্টিমাইজড কনফিগারেশন (ব্যবহারের কোড)</h2>
{code(f'''
from ultralytics import RTDETR

model = RTDETR("runs/train/rtdetr_raw_experiment/weights/best.pt")
results = model.predict(frame,          # কাঁচা অন্ধকার ছবি, enhancement ছাড়া
                        imgsz=640,
                        conf={th:.2f},          # validation-এ বাছাই করা
                        half=True,              # FP16
                        device=0)
''')}

<h2>৭. নতুন ডেটাসেটে যাচাই (cross-dataset, 5-fold cross-validation)</h2>
<p>অপ্টিমাইজড মডেলটি ExDark-এর বাইরে আগে না দেখা তিনটি ডেটাসেটে পরীক্ষা করা হয়েছে (ছবি-ভিত্তিক লেবেল, বক্স নেই; তাই ছবি-স্তরের মাপকাঠি):</p>
{table(["ডেটাসেট", "ছবি", "Top-1 accuracy", "Hit@0.25", "Image mAP"], ext_rows)}
<p>তুলনার জন্য বেসলাইন YOLOv8n-এর top-1 accuracy: real {ext_a.get('real', '-')}, edited {ext_a.get('edited', '-')},
real+edited {ext_a.get('real+edited', '-')}। প্রস্তাবিত মডেল তিনটিতেই এগিয়ে। (এই রানটি CPU-তে, যেখানে FP16 প্রযোজ্য নয়; আগের GPU রানে FP16 ও FP32-এর ফল হুবহু এক ছিল।)</p>

<h2>৮. যাচাইয়ের নিয়ম</h2>
<ul>
<li>প্রতিটি সেটিং শুধু validation সেট দেখে বাছাই করা; টেস্ট সেট কেবল চূড়ান্ত রিপোর্টের জন্য, একবার।</li>
<li>‘আগে’-র ফল নতুন করে মেপে বেঞ্চমার্কের সাথে মিলিয়ে দেখা হয়েছে (mAP@50 {pct(base['test']['map50'])}, mAP@50-95 {pct(base['test']['map50_95'])})।</li>
<li>গতির তুলনা সবসময় একই সেশনে, একই ২০০টি ছবিতে।</li>
<li>কোড: <code>src/evaluation/optimize_rtdetr.py</code>; ফলাফল: <code>runs/optimize_D/</code>; cross-dataset: <code>src/evaluation/external_cv.py</code>।</li>
</ul>
<p class="note">সীমাবদ্ধতা: ৩০-epoch পরীক্ষা একটি seed-এ; TensorRT ইনস্টল না থাকায় শুধু FP16 পরীক্ষা করা হয়েছে।</p>
"""
    css = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: 'Nirmala UI', 'Vrinda', sans-serif; font-size: 10.5pt; line-height: 1.55; color: #1f2933; }
h1 { font-size: 17pt; color: #1b365d; margin: 0 0 4px; }
.sub { color: #52606d; font-size: 9.5pt; margin-top: 0; border-bottom: 2px solid #1b365d; padding-bottom: 6px; }
h2 { font-size: 13pt; color: #1b365d; margin: 16px 0 6px; border-left: 4px solid #1b365d; padding-left: 6px; page-break-after: avoid; }
h3 { font-size: 11pt; color: #2c3e50; margin: 10px 0 4px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 8px; font-size: 9pt; page-break-inside: avoid; }
th { background: #1b365d; color: #fff; padding: 4px 6px; text-align: left; }
td { border-bottom: 1px solid #d9e2ec; padding: 3px 6px; vertical-align: top; }
tr.hl td { background: #e8f4fd; font-weight: 600; }
pre { background: #f4f6f8; border: 1px solid #d9e2ec; border-radius: 4px; padding: 7px 9px; font-size: 8.4pt; line-height: 1.4;
      white-space: pre-wrap; page-break-inside: avoid; margin: 4px 0 8px; }
code { font-family: Consolas, 'Nirmala UI', monospace; }
.note { font-size: 8.8pt; color: #52606d; }
"""
    htm = f'<!doctype html><html lang="bn"><head><meta charset="utf-8"><style>{css}</style></head><body>{body}</body></html>'
    src = R / "runs/optimize_D/supervisor_report.html"
    src.write_text(htm, encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}",
                    src.as_uri()], check=True, timeout=120)
    print("saved", OUT_PDF)


if __name__ == "__main__":
    build()
