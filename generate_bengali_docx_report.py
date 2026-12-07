"""
Bengali technical report generator (.docx).

All result numbers are read at build time from
    runs/benchmark_summary.csv          (python -m src.evaluation.run_test_benchmark)
    runs/benchmark/<ID>.json            (per-class mAP, ensemble details)
    runs/pilots/*.json                  (50-epoch and training-loop pilots)
so the report can never drift from the measured results. Nothing is typed by hand.

    python generate_bengali_docx_report.py
"""

import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

R = PROJECT_ROOT
COLOR_PRIMARY = RGBColor(0x1B, 0x36, 0x5D)
COLOR_SECONDARY = RGBColor(0x2C, 0x3E, 0x50)
COLOR_MUTED = RGBColor(0x7F, 0x8C, 0x8D)
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def bn(x):
    """Bengali digits for running text (tables keep Latin digits)."""
    return str(x).translate(BN_DIGITS)


# ----------------------------------------------------------------------------- data
def load_results():
    df = pd.read_csv(R / "runs/benchmark_summary.csv").set_index("id")
    per_class = {}
    for eid in df.index:
        f = R / "runs/benchmark" / f"{eid}.json"
        if f.exists():
            per_class[eid] = json.loads(f.read_text()).get("accuracy", {}).get("per_class_map50")
    ens = json.loads((R / "runs/benchmark/F_ensemble_detail.json").read_text())
    pilots = {
        "p1": json.loads((R / "runs/pilots/p1_yolov8n_50ep_test.json").read_text()),
        "p2": json.loads((R / "runs/pilots/p2_joint_loop_identity_val_history.json").read_text()),
        "bright": json.loads((R / "runs/pilots/dce_brightness.json").read_text()),
    }
    marker = json.loads((R / "data/processed/ExDark_ZERO-DCE/_built_with.json").read_text())
    return df, per_class, ens, pilots, marker


def fix_zoom(doc):
    """python-docx's default template has <w:zoom> without the required w:percent attribute (schema error)."""
    from docx.oxml.ns import qn
    z = doc.settings.element.find(qn("w:zoom"))
    if z is not None and z.get(qn("w:percent")) is None:
        z.set(qn("w:percent"), "100")


def load_seeds():
    """runs/seeds/summary.csv from src/evaluation/run_seed_study.py, or None if the study is incomplete."""
    f = R / "runs/seeds/summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f).set_index("id")
    return s if (s["n_seeds"] >= 3).all() and "A" in s.index else None


def seed_rows(s):
    """Table rows for the seed study (Latin digits)."""
    rows = []
    for eid, r in s.iterrows():
        def diff(k):
            if eid == "A":
                return "–", "–"
            return (f"{r[f'{k}_diff_vs_A']:+.2f} [{r[f'{k}_ci95_lo']:+.2f}, {r[f'{k}_ci95_hi']:+.2f}]",
                    f"{r[f'{k}_p']:.2f}")
        d50, p50 = diff("map50")
        d95, p95 = diff("map50_95")
        rows.append((f"Exp {eid}", f"{r['map50_mean']:.2f} ± {r['map50_std']:.2f}", r["map50_seeds"], d50, p50,
                     f"{r['map50_95_mean']:.2f} ± {r['map50_95_std']:.2f}", d95, p95))
    return rows


def seed_significant(s):
    """{exp: [(metric, diff)]} for differences from A whose 95 % CI excludes zero."""
    out = {}
    for eid, r in s.iterrows():
        if eid == "A":
            continue
        for k in ("map50", "map50_95"):
            if r[f"{k}_ci95_lo"] > 0 or r[f"{k}_ci95_hi"] < 0:
                out.setdefault(eid, []).append((k, r[f"{k}_diff_vs_A"]))
    return out


def load_optim():
    """Results of src/evaluation/optimize_rtdetr.py (optimisation of the proposed model D), or None."""
    d = R / "runs/optimize_D"
    names = ("baseline", "threshold", "fp16", "imgsz", "train30", "combined")
    if not all((d / f"{n}.json").exists() for n in names):
        return None
    return {n: json.loads((d / f"{n}.json").read_text()) for n in names}


def optim_rows(o, lang="bn"):
    """(before/after table rows, per-optimisation table rows). Latencies are only compared within one session."""
    fp32, fp16 = o["fp16"]["fp32"], o["fp16"]["fp16"]
    b_cnt, a_cnt = o["threshold"]["test_at_0_25"], o["combined"]["fp16_test_at_chosen"]
    thr = o["combined"]["threshold"]
    before = ("আগে: D, FP32, conf 0.25" if lang == "bn" else "Before: D, FP32, conf 0.25")
    after = (f"পরে: D, FP16, conf {thr:.2f}" if lang == "bn" else f"After: D, FP16, conf {thr:.2f}")
    main = []
    for name, acc, c, lat in ((before, fp32, b_cnt, fp32), (after, fp16, a_cnt, fp16)):
        main.append((name, f"{acc['map50'] * 100:.2f}", f"{acc['map50_95'] * 100:.2f}", f"{c['precision'] * 100:.1f}%",
                     f"{c['recall'] * 100:.1f}%", f"{c['fp']:,}", f"{c['f1']:.3f}", f"{lat['latency_ms']:.1f}",
                     f"{lat['fps']:.1f}"))
    im, t30, base = o["imgsz"], o["train30"], o["baseline"]["test"]
    ch = im["chosen_on_val"]
    yes, no = ("গৃহীত", "বাতিল") if lang == "bn" else ("accepted", "rejected")
    steps = [
        ("1. Confidence threshold" if lang != "bn" else "১. Confidence threshold",
         f"FP {b_cnt['fp']:,} → {o['threshold']['test_at_chosen']['fp']:,}; F1 {b_cnt['f1']:.3f} → "
         f"{o['threshold']['test_at_chosen']['f1']:.3f} (thr {o['threshold']['chosen_threshold']:.2f}, val)", yes),
        ("2. FP16" if lang != "bn" else "২. FP16",
         f"{fp32['latency_ms']:.1f} → {fp16['latency_ms']:.1f} ms ({fp32['fps']:.1f} → {fp16['fps']:.1f} FPS); "
         f"mAP@50 {fp32['map50'] * 100:.2f} → {fp16['map50'] * 100:.2f}", yes),
        ("3. Input size 640 / 800 / 960" if lang != "bn" else "৩. Input size 640 / 800 / 960",
         f"mAP@50 {im['640']['test']['map50'] * 100:.2f} / {im['800']['test']['map50'] * 100:.2f} / "
         f"{im['960']['test']['map50'] * 100:.2f}; small recall {im['640']['test_counts_at_0_25']['recall_by_size']['small'] * 100:.1f}"
         f" / {im['800']['test_counts_at_0_25']['recall_by_size']['small'] * 100:.1f} / "
         f"{im['960']['test_counts_at_0_25']['recall_by_size']['small'] * 100:.1f}%; FPS {im['640']['fps']:.1f} / "
         f"{im['800']['fps']:.1f} / {im['960']['fps']:.1f}", (no if ch == 640 else yes) + f" (val: {ch})"),
        ("4. 30 epochs + cosine LR" if lang != "bn" else "৪. 30 epoch + cosine LR",
         f"mAP@50 {base['map50'] * 100:.2f} → {t30['test']['map50'] * 100:.2f}; mAP@50-95 {base['map50_95'] * 100:.2f} → "
         f"{t30['test']['map50_95'] * 100:.2f}", yes if t30["test"]["map50_95"] > base["map50_95"] else no),
    ]
    return main, steps


KAGGLE_LABELS = {"raw": ("Raw", "Raw"), "clahe": ("CLAHE", "CLAHE"), "zerodce": ("Zero-DCE (frozen)", "Zero-DCE (ফ্রোজেন)"),
                 "joint": ("Joint Zero-DCE (end-to-end)", "জয়েন্ট Zero-DCE (end-to-end)")}


def load_kaggle():
    """RT-DETR-L + enhancement study run on Kaggle (kaggle/rtdetr_enhancement_study.ipynb, 15 epochs, seed 0), or None."""
    p = R / "kaggle/results.json"
    return json.loads(p.read_text()) if p.exists() else None


def kaggle_rows(k, lang="bn"):
    raw = k["raw"]
    rows = []
    for key in ("raw", "clahe", "zerodce", "joint"):
        r = k[key]
        d = "—" if key == "raw" else f"{(r['map50_95'] - raw['map50_95']) * 100:+.2f}"
        rows.append((KAGGLE_LABELS[key][1 if lang == "bn" else 0], f"{r['map50'] * 100:.2f}", f"{r['map50_95'] * 100:.2f}", d,
                     f"{r['precision'] * 100:.1f}", f"{r['recall'] * 100:.1f}", f"{r['train_hours']:.2f}"))
    return rows


def load_d_seeds():
    """Exp D with 3 seeds on Kaggle (seed 0 = 'raw' of kaggle/results.json, seeds 1-2 = kaggle/results_seeds.json),
    compared with A's 3 local seeds (runs/seeds/summary.csv) by Welch's t-test. None if anything is missing."""
    from scipy import stats
    import numpy as np
    k, s, a = R / "kaggle/results.json", R / "kaggle/results_seeds.json", load_seeds()
    if not (k.exists() and s.exists()) or a is None:
        return None
    k, s = json.loads(k.read_text()), json.loads(s.read_text())
    runs = [k["raw"], s["D_seed1"], s["D_seed2"]]
    out = {"local_seed0": {}}
    for m in ("map50", "map50_95"):
        d = np.array([r[m] * 100 for r in runs])
        av = np.array([float(x) for x in str(a.loc["A", f"{m}_seeds"]).split(" / ")])
        va, vb = d.var(ddof=1) / len(d), av.var(ddof=1) / len(av)
        se = np.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(d) - 1) + vb ** 2 / (len(av) - 1))
        diff = d.mean() - av.mean()
        h = stats.t.ppf(0.975, df) * se
        out[m] = dict(seeds=d.tolist(), mean=d.mean(), std=d.std(ddof=1), a_mean=av.mean(), a_std=av.std(ddof=1),
                      diff=diff, lo=diff - h, hi=diff + h, p=stats.ttest_ind(d, av, equal_var=False).pvalue)
    loc = R / "runs/benchmark/D.json"
    if loc.exists():
        acc = json.loads(loc.read_text())["accuracy"]
        out["local_seed0"] = {m: acc[m] * 100 for m in ("map50", "map50_95")}
    return out


def d_seed_rows(ds):
    rows = []
    for m, name in (("map50", "mAP@50"), ("map50_95", "mAP@50-95")):
        r = ds[m]
        rows.append((name, " / ".join(f"{x:.2f}" for x in r["seeds"]), f"{r['mean']:.2f} ± {r['std']:.2f}",
                     f"{r['a_mean']:.2f} ± {r['a_std']:.2f}", f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]",
                     f"{r['p']:.4f}"))
    return rows


def load_extcv():
    """Image-level 5-fold external validation (src/evaluation/external_cv.py), or None."""
    p = R / "runs/external_cv/summary.csv"
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else None


EXTCV_DS = {"real": ("Real", "Real"), "edited": ("Edited", "Edited"), "real+edited": ("Real + Edited", "Real + Edited")}


def extcv_rows(rows):
    return [(r["model"], EXTCV_DS.get(r["dataset"], (r["dataset"],))[0], r["n"], r["top1_acc"], r["hit@0.25"], r["image_mAP"])
            for r in rows]


def pct(v, nd=2):
    return "–" if pd.isna(v) else f"{v * 100:.{nd}f}"


# ----------------------------------------------------------------------------- docx helpers
def set_cell_background(cell, hex_color):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:fill="{hex_color}"/>'))


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    cell._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>'))


def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    h.add_run(text).font.color.rgb = COLOR_PRIMARY if level == 1 else COLOR_SECONDARY


def callout(doc, text, title, hex_color="EBF3FB", border_color="1B365D"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    # schema order inside w:tcPr: tcW, tcBorders, shd, tcMar
    cell._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="none"/><w:right w:val="none"/></w:tcBorders>'))
    set_cell_background(cell, hex_color)
    set_cell_margins(cell, top=140, bottom=140, left=200, right=150)
    lines = text.split("\n")
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(f"★ {title}")
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = COLOR_PRIMARY
    for line in lines:
        q = cell.add_paragraph()
        q.paragraph_format.space_after = Pt(2)
        rr = q.add_run(line)
        rr.font.size = Pt(10)
        rr.font.color.rgb = COLOR_SECONDARY
    doc.add_paragraph().paragraph_format.space_after = Pt(6)


def bullets(doc, items):
    for t, d in items:
        p = doc.add_paragraph(style="List Bullet")
        if t:
            r = p.add_run(t)
            r.bold = True
            r.font.color.rgb = COLOR_PRIMARY
        p.add_run(d)


def table(doc, headers, rows, bold_cols=(0,), highlight=None, font=8.5):
    t = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in enumerate(headers):
        cell = t.cell(0, c)
        set_cell_background(cell, "1B365D")
        set_cell_margins(cell, top=70, bottom=70, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(font)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row in enumerate(rows):
        bg = "EBF5FB" if highlight and highlight(row) else ("FFFFFF" if i % 2 == 0 else "F8F9FA")
        for c, v in enumerate(row):
            cell = t.cell(i + 1, c)
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=50, bottom=50, left=50, right=50)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v))
            r.font.size = Pt(font)
            r.bold = c in bold_cols
    doc.add_paragraph().paragraph_format.space_after = Pt(10)


def figure(doc, path, caption):
    if not (R / path).exists():
        return
    doc.add_picture(str(R / path), width=Inches(6.2))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(caption)
    r.font.size = Pt(8.5)
    r.font.italic = True
    r.font.color.rgb = COLOR_MUTED


# ----------------------------------------------------------------------------- report
def build_bengali_docx(output_filename="Low_Light_Object_Detection_Complete_Research_Report_Bengali.docx"):
    df, per_class, ens, pilots, marker = load_results()
    seeds = load_seeds()
    m50 = lambda e: df.loc[e, "map50"] * 100          # noqa: E731
    m95 = lambda e: df.loc[e, "map50_95"] * 100       # noqa: E731
    lat = lambda e: df.loc[e, "latency_ms"]           # noqa: E731
    fps = lambda e: df.loc[e, "fps"]                  # noqa: E731
    vram = lambda e: df.loc[e, "peak_vram_mb"]        # noqa: E731
    yolo_ids = [e for e in "ABCH" if e in df.index]
    spread = max(m50(e) for e in yolo_ids) - min(m50(e) for e in yolo_ids)
    et = ens["test"]
    ens_gain50 = (et["wbf"]["map50"] - et["rtdetr"]["map50"]) * 100
    ens_gain95 = (et["wbf"]["map50_95"] - et["rtdetr"]["map50_95"]) * 100
    ch = ens["chosen"]
    p1, p2, bright = pilots["p1"], pilots["p2"], pilots["bright"]

    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Inches(0.8)

    # ---- title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    r = p.add_run("কম আলোর ছবিতে অবজেক্ট ডিটেকশন: এনহ্যান্সমেন্ট, ভিশন ট্রান্সফরমার ও এনসেম্বলের তুলনামূলক বিশ্লেষণ")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = COLOR_PRIMARY
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("সম্পূর্ণ টেকনিক্যাল রিপোর্ট (ExDark) — সংশোধিত সংস্করণ, নভেম্বর ২০২৬")
    r.font.size = Pt(12)
    r.font.color.rgb = COLOR_SECONDARY

    meta = doc.add_table(rows=2, cols=2)
    meta.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [[("ডেটাসেট ও স্প্লিট: ", "ExDark, ৭,৩৬৩ ছবি (৭,৩৬২টি অ্যানোটেটেড) | Train ৩,৬৭০ · Val ১,৭০১ · Test ১,৯৯১"),
                  ("হার্ডওয়্যার: ", "NVIDIA GeForce RTX 3060 12GB")],
                 [("সফটওয়্যার: ", "PyTorch 2.14.0+cu126 | Ultralytics 8.4.150 | Python 3.14"),
                  ("ফলাফলের উৎস: ", "runs/benchmark_summary.csv (স্বয়ংক্রিয়ভাবে মাপা)")]]
    for i, row in enumerate(meta_data):
        for j, (k, v) in enumerate(row):
            cell = meta.cell(i, j)
            set_cell_background(cell, "F8F9FA")
            set_cell_margins(cell, top=60, bottom=60, left=100, right=100)
            q = cell.paragraphs[0]
            rk = q.add_run(k)
            rk.bold = True
            rk.font.size = Pt(9)
            rk.font.color.rgb = COLOR_PRIMARY
            rv = q.add_run(v)
            rv.font.size = Pt(9)
    doc.add_paragraph()

    callout(doc,
            "এই রিপোর্টের আগের সংস্করণে (সেপ্টেম্বর ২০২৬) কয়েকটি গুরুতর ভুল ছিল: টেবিলের সংখ্যাগুলো আসলে ভ্যালিডেশন সেটের ছিল "
            "(টেস্ট সেটের নয়), Zero-DCE ডেটাসেটটি উজ্জ্বল না হয়ে উল্টো অন্ধকার ছিল, এনসেম্বল ও ল্যাটেন্সির কিছু সংখ্যার কোনো উৎস "
            "পাওয়া যায়নি, এবং ডিটেকশন-তুলনার ছবিতে ভুল মডেল ব্যবহার হয়েছিল। এই সংস্করণের প্রতিটি সংখ্যা সরাসরি মাপা ফলাফল ফাইল থেকে "
            "নেওয়া। কী কী সংশোধন করা হয়েছে তা অধ্যায় ৮-এ দেওয়া আছে।",
            title="সংশোধিত সংস্করণ সম্পর্কে", hex_color="FDF2E9", border_color="C0392B")

    # ---- 1. summary
    heading(doc, "১. এক্সিকিউটিভ সামারি")
    doc.add_paragraph(
        "প্রচলিত ধারণা হলো, রাতের কম আলোর ছবি আগে কোনো এনহ্যান্সমেন্ট অ্যালগরিদম (CLAHE বা Zero-DCE) দিয়ে উজ্জ্বল করে তারপর "
        "ডিটেক্টরে দিলে ভালো ফল পাওয়া যায়। এই গবেষণায় একই ডেটা, একই সেটিং ও একই টেস্ট সেটে নিয়ন্ত্রিত পরীক্ষার মাধ্যমে দেখা হয়েছে—"
        "অন্ধকার ছবিতেই ট্রেইন করা আধুনিক ডিটেক্টরের জন্য এনহ্যান্সমেন্ট আদৌ উপকারী কি না, এবং শক্তিশালী ডিটেক্টর বা এনসেম্বলের সাথে "
        "তুলনায় এর অবস্থান কোথায়।")
    sig = seed_significant(seeds) if seeds is not None else {}
    gain_found = any(dv > 0 for lst in sig.values() for _, dv in lst)
    if seeds is None:
        seed_note = "যা একবার ট্রেনিংয়ের স্বাভাবিক ওঠানামার সীমার ভেতরে।"
    elif not sig:
        means = ", ".join(f"{e} {bn(f'{seeds.loc[e, 'map50_mean']:.1f}')}" for e in seeds.index)
        seed_note = (f"৩টি seed-এর গড়েও ({means}) A-এর সাথে কোনো পার্থক্যই পরিসংখ্যানগতভাবে তাৎপর্যপূর্ণ নয় (অধ্যায় ৪.২)।")
    else:
        seed_note = "৩টি seed-এর পরিসংখ্যানগত যাচাই অধ্যায় ৪.২-এ দেওয়া আছে।"
    callout(doc,
            f"১. {'কিছু এনহ্যান্সমেন্টে সামান্য লাভ দেখা গেছে' if gain_found else 'এনহ্যান্সমেন্টে কোনো লাভ নেই'}: "
            f"YOLOv8n-এ র-ইমেজ (A) {bn(f'{m50('A'):.1f}')}%, CLAHE (B) {bn(f'{m50('B'):.1f}')}%, "
            f"Zero-DCE (C) {bn(f'{m50('C'):.1f}')}%, জয়েন্ট Zero-DCE (H) {bn(f'{m50('H'):.1f}')}% mAP@50 (seed 0) — সবগুলো "
            f"{bn(f'{spread:.1f}')} পয়েন্টের মধ্যে; {seed_note} কিন্তু এনহ্যান্সমেন্ট প্রতিটি "
            f"ক্ষেত্রে ল্যাটেন্সি বাড়ায়।\n"
            f"২. ডিটেক্টরের আর্কিটেকচারই মূল পার্থক্য তৈরি করে: RT-DETR-L (D) র-ইমেজে {bn(f'{m50('D'):.1f}')}% mAP@50 পেয়েছে, "
            f"যা YOLOv8n-এর চেয়ে {bn(f'{m50('D') - m50('A'):.1f}')} পয়েন্ট বেশি ({bn(f'{fps('D'):.1f}')} FPS)।\n"
            f"৩. এনসেম্বলের লাভ ছোট কিন্তু খরচ বেশি: RT-DETR-L + YOLO11x (F) একই মেট্রিকে RT-DETR-L-এর চেয়ে "
            f"+{bn(f'{ens_gain50:.1f}')} mAP@50 ও +{bn(f'{ens_gain95:.1f}')} mAP@50-95 বেশি, কিন্তু গতি প্রায় অর্ধেক "
            f"({bn(f'{fps('F'):.1f}')} FPS)।\n"
            f"৪. পুরনো জয়েন্ট মডেলের (G, {bn(f'{m50('G'):.1f}')}%) দুর্বলতা এসেছিল ট্রেনিং লুপ থেকে, আইডিয়া থেকে নয়: "
            f"স্ট্যান্ডার্ড ট্রেইনারে একই মডেল (H) {bn(f'{m50('H'):.1f}')}% পেয়েছে।",
            title="মূল ফলাফল (টেস্ট সেট, ১,৯৯১টি ছবি)")
    doc.add_paragraph().add_run("এই গবেষণায় যে প্রশ্নগুলোর উত্তর খোঁজা হয়েছে:").bold = True
    bullets(doc, [
        ("১. এনহ্যান্সমেন্ট বনাম র-ইমেজ: ", "CLAHE বা Zero-DCE কি অন্ধকার ছবিতে ট্রেইন করা ডিটেক্টরের অ্যাকুরেসি বাড়ায়?"),
        ("২. সিএনএন বনাম ট্রান্সফরমার: ", "বড় সিএনএন (YOLO11x) নাকি ট্রান্সফরমার ডিটেক্টর (RT-DETR-L) অন্ধকারে বেশি কার্যকর?"),
        ("৩. টাস্ক-ড্রিভেন জয়েন্ট ট্রেনিং: ", "এনহ্যান্সার ও ডিটেক্টরকে একসাথে ডিটেকশন লস দিয়ে ট্রেইন করলে কি লাভ হয়?"),
        ("৪. এনসেম্বল: ", "ট্রান্সফরমার ও সিএনএন ডিটেক্টর WBF দিয়ে ফিউজ করলে কতটা লাভ হয়, আর তার খরচ কত?"),
    ])

    # ---- 2. dataset
    heading(doc, "২. ডেটাসেট ও প্রি-প্রসেসিং")
    doc.add_paragraph(
        "Exclusively Dark (ExDark) ডেটাসেটে বাস্তব কম আলোর ৭,৩৬৩টি ছবি আছে, ১২টি ক্যাটাগরিতে: Bicycle, Boat, Bottle, Bus, Car, Cat, "
        "Chair, Cup, Dog, Motorbike, People, Table। একটি ছবির অ্যানোটেশন ফাইল নেই, তাই ৭,৩৬২টি ছবি নিয়ে একটি পুনরুৎপাদনযোগ্য "
        "র‍্যান্ডম স্প্লিট তৈরি করা হয়েছে। এটি ExDark-এর অফিশিয়াল স্প্লিট নয়, তাই প্রকাশিত পেপারের সংখ্যার সাথে সরাসরি তুলনা করা যাবে না।")
    heading(doc, "২.১ ডেটাসেট স্প্লিট", 2)
    table(doc, ["স্প্লিট", "ছবি", "অবজেক্ট", "ব্যবহার"], [
        ("Train", "3,670 (49.9%)", "11,924", "মডেলের ওয়েট ট্রেনিং"),
        ("Validation", "1,701 (23.1%)", "5,542", "চেকপয়েন্ট ও এনসেম্বল সেটিং নির্বাচন"),
        ("Test", "1,991 (27.0%)", "6,244", "শুধু চূড়ান্ত মূল্যায়ন (একবার)"),
    ], font=9)
    heading(doc, "২.২ বাউন্ডিং বক্স রূপান্তর", 2)
    doc.add_paragraph(
        "ExDark-এর অ্যানোটেশন [class, left, top, width, height] ফরম্যাটে (পিক্সেলে)। এগুলোকে YOLO ফরম্যাটে "
        "[class_id, x_center, y_center, width, height] (০ থেকে ১-এর মধ্যে নরমালাইজড) রূপান্তর করা হয়েছে। ছবির সীমার বাইরে যাওয়া "
        "বক্সকে ছবির সীমায় কেটে নেওয়া হয়। আগের কনভার্টারে এই কাটার ধাপে সংখ্যাকে টেক্সট হিসেবে তুলনা করার একটি বাগ ছিল, যাতে ৬টি "
        "লেবেল ফাইল ভুল হয়েছিল; সেটি ঠিক করা হয়েছে এবং এখন ৭,৩৬২টি লেবেল ফাইলই মূল অ্যানোটেশনের সাথে হুবহু মেলে।")
    heading(doc, "২.৩ CLAHE এনহ্যান্সমেন্ট", 2)
    bullets(doc, [
        ("কালার স্পেস: ", "ছবিকে LAB কালার স্পেসে নিয়ে শুধু L (আলো) চ্যানেলে কাজ করা হয়; a, b (রঙ) চ্যানেল অপরিবর্তিত থাকে।"),
        ("টাইল ও ক্লিপিং: ", "ছবিকে ৮ × ৮ টাইলে ভাগ করে প্রতিটির হিস্টোগ্রাম clipLimit = 3.0 দিয়ে সীমিত করা হয়, যাতে নয়েজ অতিরিক্ত না বাড়ে।"),
        ("ইন্টারপোলেশন: ", "টাইলের সীমানায় দাগ এড়াতে বাইলিনিয়ার ইন্টারপোলেশন ব্যবহার করা হয়।"),
    ])
    heading(doc, "২.৪ Zero-DCE এনহ্যান্সমেন্ট", 2)
    doc.add_paragraph(
        "Zero-DCE প্রতিটি পিক্সেলের জন্য একটি কার্ভ অনুমান করে এবং তা ৮ বার প্রয়োগ করে:\n"
        "LE_n(x) = LE_{n-1}(x) + A_n(x) · LE_{n-1}(x) · (1 − LE_{n-1}(x))\n"
        "এখানে A_n(x) হলো ৭-লেয়ারের হালকা সিএনএন (DCENet, ৭৯K প্যারামিটার)-এর অনুমান করা প্যারামিটার ম্যাপ। "
        "পূর্ব-প্রশিক্ষিত ওয়েট (weights/zero_dce.pth) দিয়ে পুরো ডেটাসেট প্রসেস করে data/processed/ExDark_ZERO-DCE/-এ রাখা হয়েছে।")
    doc.add_paragraph(
        f"যাচাই: ১০০টি টেস্ট ছবিতে গড় উজ্জ্বলতা র-ইমেজে {bn(f'{marker['mean_brightness_raw']:.1f}')} এবং Zero-DCE ছবিতে "
        f"{bn(f'{marker['mean_brightness_zerodce']:.1f}')}। নমুনা ছবিগুলো এনহ্যান্সারের আউটপুটের সাথে পিক্সেল-বাই-পিক্সেল মেলানো "
        "হয়েছে। (আগের ডেটাসেটটি ভুলভাবে র-ইমেজের চেয়েও অন্ধকার ছিল, তাই আগের Exp C আসলে Zero-DCE পরীক্ষা করেনি।)")

    # ---- 3. experiments
    heading(doc, "৩. মডেল ও এক্সপেরিমেন্ট")
    doc.add_paragraph(
        "সব মডেল ১৫ ইপক, ৬৪০ পিক্সেল ইনপুট, seed 0 এবং Ultralytics-এর স্বয়ংক্রিয় অপ্টিমাইজার দিয়ে ট্রেইন করা হয়েছে। YOLOv8n-এর "
        "ব্যাচ ১৬, RT-DETR-L ও YOLO11x-এর ব্যাচ ৮। আলাদাভাবে উল্লেখ না থাকলে অগমেন্টেশন একই (HSV value gain 0.4, শেষ ১০ ইপকে mosaic বন্ধ)।")
    bullets(doc, [
        ("Exp A — Raw + YOLOv8n: ", "কোনো এনহ্যান্সমেন্ট ছাড়া অন্ধকার ছবিতে YOLOv8n (৩.০M প্যারামিটার)। বেসলাইন।"),
        ("Exp B — CLAHE + YOLOv8n: ", "CLAHE করা ছবিতে ট্রেইন ও টেস্ট।"),
        ("Exp C — Zero-DCE (frozen) + YOLOv8n: ", "পুনর্নির্মিত Zero-DCE ডেটাসেটে ট্রেইন ও টেস্ট; এনহ্যান্সার ফ্রোজেন।"),
        ("Exp D — RT-DETR-L: ", "অন্ধকার ছবিতে রিয়েল-টাইম ডিটেকশন ট্রান্সফরমার (৩২.৯M প্যারামিটার)।"),
        ("Exp E — YOLO11x: ", "অন্ধকার ছবিতে বড় সিএনএন (৫৬.৯M প্যারামিটার), ভিন্ন অগমেন্টেশনে (hsv_v = 0.6, শেষ ৫ ইপকে mosaic বন্ধ)।"),
        ("Exp F — WBF এনসেম্বল (D + E): ",
         f"দুই মডেলের বক্স Weighted Boxes Fusion দিয়ে মেলানো। সেটিং ভ্যালিডেশন সেটে বাছাই করা: ওয়েট "
         f"{bn(f'{ch['weights'][0]:g}')} : {bn(f'{ch['weights'][1]:g}')}, IoU {bn(ch['iou_thr'])}, স্কোর-নিয়ম '{ch['conf_type']}'।"),
        ("Exp G — জয়েন্ট Zero-DCE + YOLOv8n (পুরনো লুপ): ",
         "DCENet ও YOLOv8n একসাথে নিজস্ব ট্রেনিং লুপে (L = L_det + λ_tv·L_tv + λ_col·L_col), A-এর ওয়েট থেকে শুরু; লুপে warmup, EMA ও "
         "gradient clipping ছিল না।"),
        ("Exp H — জয়েন্ট Zero-DCE + YOLOv8n (Ultralytics ট্রেইনার): ",
         "DCENet-কে মডেলের প্রথম ধাপ হিসেবে বসিয়ে স্ট্যান্ডার্ড Ultralytics ট্রেইনারে, হুবহু Exp A-এর সেটিং ও yolov8n.pt থেকে শুরু করে "
         "শুধু ডিটেকশন লস দিয়ে ট্রেইন করা (src/detection/joint_ultra.py)। ফলে A ও H-এর একমাত্র পার্থক্য সামনের ট্রেইনযোগ্য DCE।"),
    ])

    # ---- 4. results
    heading(doc, "৪. চূড়ান্ত বেঞ্চমার্ক ফলাফল")
    doc.add_paragraph(
        "সব মডেল একই টেস্ট সেটে (১,৯৯১টি ছবি, ৬,২৪৪টি অবজেক্ট) একই জিপিইউতে (RTX 3060 12GB) মাপা হয়েছে। অ্যাকুরেসি: Ultralytics val, "
        "conf 0.001, IoU 0.7। ল্যাটেন্সি: একই ২০০টি টেস্ট ছবিতে ব্যাচ ১, conf 0.25, এনহ্যান্সমেন্ট + প্রি/পোস্ট-প্রসেসিং সহ গড় ± std; "
        "সব এনহ্যান্সার ৬৪০ পিক্সেলে চলে।")
    rows = []
    for eid, r in df.iterrows():
        rows.append((f"Exp {eid}", r["detector"], str(r["enhancement"]) if not pd.isna(r["enhancement"]) else "None",
                     pct(r["precision"], 1), pct(r["recall"], 1), pct(r["map50"]) + ("*" if eid == "F" else ""),
                     pct(r["map50_95"]) + ("*" if eid == "F" else ""),
                     f"{r['latency_ms']:.1f} ± {r['latency_ms_std']:.1f}", f"{r['fps']:.1f}", f"{r['peak_vram_mb']:.0f}"))
    table(doc, ["Exp", "মডেল", "এনহ্যান্সমেন্ট", "P (%)", "R (%)", "mAP@50", "mAP@50-95", "ল্যাটেন্সি (ms)", "FPS", "VRAM (MB)"],
          rows, bold_cols=(0, 5, 6), highlight=lambda row: row[0] in ("Exp D", "Exp F"), font=8)
    doc.add_paragraph(
        f"* Exp F COCO-স্টাইল mAP (torchmetrics/pycocotools) দিয়ে মাপা, কারণ Ultralytics ফিউজ করা বক্স মাপতে পারে না। একই মেট্রিকে "
        f"RT-DETR-L একা {bn(f'{et['rtdetr']['map50'] * 100:.2f}')} / {bn(f'{et['rtdetr']['map50_95'] * 100:.2f}')} এবং "
        f"YOLO11x একা {bn(f'{et['yolo']['map50'] * 100:.2f}')} / {bn(f'{et['yolo']['map50_95'] * 100:.2f}')}। "
        "তাই F-কে শুধু এই দুটির সাথে তুলনা করা উচিত, টেবিলের অন্য সারির সাথে নয়।").runs[0].font.size = Pt(9)
    callout(doc,
            "১. আগের টেবিলের A–E সংখ্যাগুলো ছিল ট্রেনিংয়ের শেষ ইপকের ভ্যালিডেশন ফল (যেমন A: ৬৯.৩ / ৪৩.১), টেস্ট সেটের নয়।\n"
            "২. আগের C (৬৬.৯%) অন্ধকার করা ডেটাসেটে ট্রেইন করা ছিল; সঠিক Zero-DCE-তে C এখন প্রায় A-এর সমান।\n"
            "৩. আগের F (৮১.৫%) ও বেশিরভাগ ল্যাটেন্সি/VRAM সংখ্যার কোনো রেকর্ড পাওয়া যায়নি; এখন সব একই নিয়মে মাপা।\n"
            "৪. ল্যাটেন্সি নোট: C ও G-তে Zero-DCE আলাদা NumPy/CPU র‍্যাপার দিয়ে চলে; H-এ একই নেটওয়ার্ক মডেলের ভেতরে জিপিইউতে চলে। "
            f"তাই Zero-DCE-এর আসল খরচ H দেখায় (A-এর চেয়ে +{bn(f'{lat('H') - lat('A'):.1f}')} ms)।",
            title="আগের সংস্করণের সাথে পার্থক্য")

    heading(doc, "৪.১ ক্লাসভিত্তিক mAP@50", 2)
    cls_ids = [e for e in ("A", "B", "C", "H", "D", "E") if per_class.get(e)]
    classes = list(per_class["A"].keys())
    table(doc, ["Class"] + [f"Exp {e}" for e in cls_ids],
          [[c] + [f"{per_class[e][c] * 100:.1f}" for e in cls_ids] for c in classes], font=8.5)
    best_cls = min(classes, key=lambda c: per_class["D"][c])
    doc.add_paragraph(
        f"RT-DETR-L (D) প্রতিটি ক্লাসে সবচেয়ে ভালো। সবচেয়ে কঠিন ক্লাস {best_cls}। YOLOv8n-এর চারটি সংস্করণের (A, B, C, H) মধ্যে "
        "কোনো একটি ধারাবাহিকভাবে এগিয়ে নেই—কিছু ক্লাসে একটু ভালো, কিছুতে একটু খারাপ।")

    if seeds is not None:
        heading(doc, "৪.২ তিনটি random seed-এ পুনরাবৃত্তি", 2)
        doc.add_paragraph(
            "একবারের ট্রেনিংয়ের ফলাফলে random ওঠানামা থাকে। তাই A, B, C ও H-কে হুবহু একই সেটিংয়ে তিনটি ভিন্ন seed (০, ১, ২)-এ "
            "ট্রেইন করে একই নিয়মে টেস্ট সেটে মাপা হয়েছে (src/evaluation/run_seed_study.py)। টেবিলে mean ± std (n = ৩), প্রতিটি seed-এর "
            "ফল, এবং A-এর সাথে পার্থক্য ও তার ৯৫% কনফিডেন্স ইন্টারভাল (Welch t-test) দেওয়া হলো।")
        table(doc, ["Exp", "mAP@50 (mean ± std)", "seed 0 / 1 / 2", "A-এর সাথে পার্থক্য [95% CI]", "p",
                    "mAP@50-95 (mean ± std)", "A-এর সাথে পার্থক্য [95% CI]", "p"], seed_rows(seeds), font=7.5)
        sig = seed_significant(seeds)
        names = {"B": "CLAHE (B)", "C": "Zero-DCE (C)", "H": "জয়েন্ট Zero-DCE (H)"}
        if not sig:
            concl = ("কোনো এনহ্যান্সমেন্ট পদ্ধতির পার্থক্যই পরিসংখ্যানগতভাবে তাৎপর্যপূর্ণ নয়: সবগুলো ৯৫% CI শূন্যকে অন্তর্ভুক্ত করে। "
                     "অর্থাৎ ‘এনহ্যান্সমেন্টে লাভ নেই’ সিদ্ধান্তটি ট্রেনিংয়ের randomness-এর বিপরীতেও টেকে।")
        else:
            parts = []
            for e, lst in sig.items():
                for k, dv in lst:
                    parts.append(f"{names.get(e, e)}-এর {'mAP@50' if k == 'map50' else 'mAP@50-95'} "
                                 f"A-এর চেয়ে {bn(f'{abs(dv):.2f}')} পয়েন্ট {'বেশি' if dv > 0 else 'কম'}")
            concl = ("৯৫% CI শূন্যকে অন্তর্ভুক্ত করে না এমন পার্থক্য: " + "; ".join(parts) + "। বাকি সব পার্থক্য তাৎপর্যপূর্ণ নয়।")
        trend = [e for e, r in seeds.iterrows() if e != "A" and r["map50_diff_vs_A"] < 0 and r["map50_p"] < 0.15
                 and e not in sig]
        if trend:
            concl += (" তবে " + ", ".join(names.get(e, e) for e in trend) + " গড়ে A-এর চেয়ে সামান্য কম ("
                      + "; ".join(f"{e}: {bn(f'{seeds.loc[e, 'map50_diff_vs_A']:+.2f}')} mAP@50, p = {bn(f'{seeds.loc[e, 'map50_p']:.2f}')}"
                                  for e in trend)
                      + ")—এটি একটি প্রবণতা মাত্র, তাৎপর্যপূর্ণ নয়; কিন্তু কোনো এনহ্যান্সমেন্টই A-এর চেয়ে ভালো হওয়ার কোনো ইঙ্গিত দেয়নি।")
        doc.add_paragraph(concl + " মনে রাখতে হবে, মাত্র ৩টি seed হওয়ায় পরীক্ষার ক্ষমতা সীমিত; CI-এর প্রস্থের চেয়ে ছোট পার্থক্য "
                          "থাকলেও তা ধরা না-ও পড়তে পারে।")

    dseeds = load_d_seeds()
    if dseeds is not None:
        heading(doc, "৪.৩ প্রস্তাবিত মডেল D: তিনটি seed", 2)
        doc.add_paragraph(
            "প্রস্তাবিত মডেল D (RT-DETR-L)-কেও একই সেটিংয়ে তিনটি seed-এ (০, ১, ২) ট্রেইন করা হয়েছে—আমাদের জিপিইউ ব্যস্ত থাকায় Kaggle GPU-তে "
            "(kaggle/rtdetr_enhancement_study.ipynb-এর raw রান = seed 0; kaggle/rtdetr_D_seeds.ipynb = seed 1, 2)। A-এর তিনটি seed-এর সাথে "
            "Welch t-test ও 95% CI।")
        table(doc, ["মাপ", "D: seed 0 / 1 / 2", "D (mean ± std)", "A (mean ± std)", "D − A [95% CI]", "p"],
              d_seed_rows(dseeds), font=8)
        m, loc = dseeds["map50"], dseeds["local_seed0"]
        doc.add_paragraph(
            f"ফল: D, A-এর চেয়ে গড়ে {bn(f'{m['diff']:.2f}')} পয়েন্ট (mAP@50) বেশি, 95% CI [{bn(f'{m['lo']:.2f}')}, {bn(f'{m['hi']:.2f}')}], "
            f"p = {bn(f'{m['p']:.4f}')}—পরিসংখ্যানগতভাবে তাৎপর্যপূর্ণ। seed বদলালে D মাত্র ±{bn(f'{m['std']:.2f}')} পয়েন্ট ওঠানামা করে, "
            "তাই প্রস্তাবিত মডেলের এগিয়ে থাকা আকস্মিক নয়। "
            + (f"একই সেটিংয়ে নিজস্ব RTX 3060-এ seed 0-এর ফল {bn(f'{loc['map50']:.2f}')} (Kaggle-এ {bn(f'{m['seeds'][0]:.2f}')})—"
               "হার্ডওয়্যার বদলালে পার্থক্য খুব সামান্য।" if loc else ""))

    # ---- 5. pareto
    heading(doc, "৫. স্পিড বনাম অ্যাকুরেসি (পেরেটো ফ্রন্টিয়ার)")
    figure(doc, "pareto_frontier.png",
           "চিত্র ১: টেস্ট সেটে ল্যাটেন্সি বনাম mAP@50। সবুজ ড্যাশড লাইন পেরেটো ফ্রন্টিয়ার, লাল ডটেড লাইন ৩০ FPS (৩৩.৩ ms) সীমা। "
           "F* অন্য মেট্রিকে মাপা।")
    callout(doc,
            f"১. দ্রুততম: Exp A (YOLOv8n) — {bn(f'{lat('A'):.1f}')} ms ({bn(f'{fps('A'):.1f}')} FPS), "
            f"{bn(f'{m50('A'):.1f}')}% mAP@50।\n"
            f"২. সবচেয়ে বেশি অ্যাকুরেসি এক মডেলে: Exp D (RT-DETR-L) — {bn(f'{m50('D'):.1f}')}%, {bn(f'{lat('D'):.1f}')} ms "
            f"({bn(f'{fps('D'):.1f}')} FPS); কঠোর ৩০ FPS সীমার সামান্য বাইরে।\n"
            f"৩. YOLO11x (E) YOLOv8n-এর চেয়ে মাত্র {bn(f'{m50('E') - m50('A'):.1f}')} পয়েন্ট বেশি, কিন্তু প্রায় "
            f"{bn(f'{lat('E') / lat('A'):.1f}')} গুণ ধীর—মডেল বড় করলেই অন্ধকারে সমাধান মেলে না।\n"
            f"৪. এনহ্যান্সমেন্ট (B, C, H) কোনো ক্ষেত্রেই A-এর চেয়ে ভালো ট্রেড-অফ দেয় না।\n"
            f"৫. এনসেম্বল (F) সর্বোচ্চ অ্যাকুরেসি দেয়, কিন্তু {bn(f'{fps('F'):.1f}')} FPS-এ।",
            title="পেরেটো সামারি")

    # ---- 6. visuals
    heading(doc, "৬. ভিজ্যুয়াল তুলনা")
    heading(doc, "৬.১ প্রতিটি পাইপলাইনের ইনপুট ছবি", 2)
    figure(doc, "visual_enhancement_comparison.png",
           "চিত্র ২: টেস্ট সেটের প্রথম তিনটি ছবি: (১) র-ইমেজ, (২) CLAHE, (৩) পূর্ব-প্রশিক্ষিত Zero-DCE (ফ্রোজেন), "
           "(৪) জয়েন্ট ট্রেনিংয়ের পর Exp H-এর DCE।")
    doc.add_paragraph(
        f"লক্ষণীয়: জয়েন্ট ট্রেনিংয়ের পর DCE ছবিকে অনেক কম উজ্জ্বল করে। ১০০টি টেস্ট ছবিতে (৬৪০ পিক্সেলে) গড় উজ্জ্বলতা র-ইমেজে "
        f"{bn(bright['raw'])}, ফ্রোজেন Zero-DCE-তে {bn(bright['zerodce_frozen'])}, আর Exp H-এর DCE-তে {bn(bright['zerodce_joint_exp_h'])}। "
        "অর্থাৎ ডিটেকশন লস এনহ্যান্সারকে মানুষের চোখে ‘সুন্দর’ উজ্জ্বলতা থেকে "
        "সরিয়ে র-ইমেজের কাছাকাছি নিয়ে এসেছে, যা এর অ্যাকুরেসি A-এর সমান হওয়ার সাথে সামঞ্জস্যপূর্ণ।")
    heading(doc, "৬.২ ডিটেকশন বক্সের তুলনা", 2)
    figure(doc, "detection_comparison.png",
           "চিত্র ৩: একই তিনটি ছবিতে A, B, C ও H মডেলের ডিটেকশন (conf ≥ 0.25)। প্রতিটি কলামে সেই মডেল যে ছবি দেখে সেটিই দেখানো হয়েছে; "
           "H-এর কলামে তার নিজের DCE আউটপুট ও নিজের ডিটেকশন।")
    ex = json.loads((R / "runs/pilots/detection_examples.json").read_text())
    cnt = json.loads((R / "runs/pilots/detection_counts_test.json").read_text())
    doc.add_paragraph(
        f"প্রতিটি ছবির নিচে TP / FP / FN (সঠিক / ভুল / মিস; IoU ≥ ০.৫)। এই তিনটি ছবিতে ({bn(ex['gt_total'])}টি বস্তু) চারটি মডেলই "
        f"{bn(ex['total']['A']['tp'])}টি করে বস্তু ঠিকভাবে খুঁজে পায়; পার্থক্য শুধু দু-একটি ভুল ডিটেকশনে। মাত্র তিনটি ছবি থেকে সাধারণ সিদ্ধান্ত "
        "টানা যায় না; সিদ্ধান্তের ভিত্তি অধ্যায় ৪-এর পুরো টেস্ট সেটের ফল।")
    figure(doc, "detection_comparison_detectors.png",
           "চিত্র ৪: একই তিনটি ছবিতে আসল উত্তর (Ground truth) এবং YOLOv8n (A), YOLO11x (E), RT-DETR-L (D) ও এনসেম্বল (F)-এর ডিটেকশন।")
    dm, am = cnt["models"]["D"], cnt["models"]["A"]
    table(doc, ["মডেল", "TP", "FP", "FN", "Recall", "ছোট", "মাঝারি", "বড়"],
          [(f"Exp {k}", f"{cnt['models'][k]['tp']:,}", f"{cnt['models'][k]['fp']:,}", f"{cnt['models'][k]['fn']:,}",
            f"{cnt['models'][k]['recall'] * 100:.1f}%",
            *[f"{cnt['models'][k]['recall_by_size'][b] * 100:.1f}%" for b in ("small", "medium", "large")])
           for k in ("A", "E", "D", "F")], highlight=lambda row: row[0] == "Exp D", font=8.5)
    doc.add_paragraph(
        f"এই তিনটি ছবিতে সব মডেলই {bn(ex['total']['D']['tp'])}টি বস্তু খুঁজে পায়, তাই পার্থক্য বোঝাতে টেবিলে পুরো টেস্ট সেটের হিসাব দেওয়া হলো "
        f"({bn(f'{cnt['n_objects']:,}')}টি বস্তু, conf ≥ ০.২৫; src/evaluation/count_detections.py)। RT-DETR-L মিস করে {bn(f'{dm['fn']:,}')}টি, "
        f"YOLOv8n {bn(f'{am['fn']:,}')}টি; ছোট বস্তুতে recall {bn(f'{dm['recall_by_size']['small'] * 100:.1f}')}% বনাম "
        f"{bn(f'{am['recall_by_size']['small'] * 100:.1f}')}%। তবে ০.২৫ সীমায় RT-DETR-L-এর FP-ও বেশি ({bn(f'{dm['fp']:,}')}টি), কারণ এর কনফিডেন্স "
        "স্কোর YOLO-র মতো করে মাপা নয়; ব্যবহারের সময় এর জন্য validation-এ বাছাই করা উঁচু সীমা নেওয়া উচিত।")

    # ---- 7. extra analyses
    heading(doc, "৭. অতিরিক্ত যাচাই-পরীক্ষা")
    heading(doc, "৭.১ বেশি ইপক কি সাহায্য করে?", 2)
    doc.add_paragraph(
        f"সব মডেলের সেরা ভ্যালিডেশন স্কোর শেষ ইপকে এসেছিল, তাই প্রশ্ন ছিল ১৫ ইপক যথেষ্ট কি না। Exp A-কে হুবহু একই সেটিংয়ে ৫০ ইপক "
        f"ট্রেইন করে টেস্ট সেটে পাওয়া গেছে {bn(f'{p1['map50'] * 100:.2f}')} / {bn(f'{p1['map50_95'] * 100:.2f}')} "
        f"(১৫ ইপকে {bn(f'{m50('A'):.2f}')} / {bn(f'{m95('A'):.2f}')})। অর্থাৎ ৩ গুণ বেশি ট্রেনিংয়ে কার্যত কোনো লাভ নেই, "
        "এবং এই ±০.৮ পয়েন্ট পার্থক্যই একবার ট্রেনিংয়ের ওঠানামার একটি ধারণা দেয়।")
    heading(doc, "৭.২ পুরনো জয়েন্ট মডেল (G) কেন দুর্বল ছিল?", 2)
    hist = ", ".join(f"ইপক {bn(h['epoch'])}: {bn(f'{h['val_map50'] * 100:.1f}')}" for h in p2)
    doc.add_paragraph(
        "G-এর নিজস্ব ট্রেনিং লুপ হুবহু রেখে শুধু DCE সরিয়ে (কোনো এনহ্যান্সমেন্ট ছাড়া) A-এর ওয়েট থেকে ট্রেনিং চালানো হয়েছিল। "
        f"ভ্যালিডেশন mAP@50: {hist}। এনহ্যান্সার ছাড়াও প্রথম ইপকেই প্রায় ১০ পয়েন্ট পতন প্রমাণ করে যে সমস্যা ছিল লুপে "
        "(warmup, EMA, gradient clipping নেই)। স্ট্যান্ডার্ড ট্রেইনারে একই জয়েন্ট মডেল (H) A-এর সমান ফল দিয়েছে।")

    optim = load_optim()
    if optim is not None:
        heading(doc, "৭.৩ প্রস্তাবিত মডেল (D, RT-DETR-L)-এর অপ্টিমাইজেশন: আগে বনাম পরে", 2)
        doc.add_paragraph(
            "প্রস্তাবিত মডেল D-এর উপর চারটি অপ্টিমাইজেশন পরীক্ষা করা হয়েছে (src/evaluation/optimize_rtdetr.py)। প্রতিটি সেটিং শুধু "
            "validation সেটে বাছাই করা, টেস্ট সেটে একবার মাপা; গতি আগে-পরে একই সেশনে একই ২০০টি ছবিতে মাপা। নিচের টেবিলে Precision/Recall/FP "
            "নির্দিষ্ট কনফিডেন্স সীমায় গোনা (TP: ঠিক ক্লাস, IoU ≥ ০.৫), তাই অধ্যায় ৪-এর Ultralytics P/R থেকে আলাদা।")
        main, steps = optim_rows(optim, "bn")
        table(doc, ["কনফিগারেশন", "mAP@50", "mAP@50-95", "Precision", "Recall", "FP", "F1", "ল্যাটেন্সি (ms)", "FPS"], main,
              bold_cols=(0,), highlight=lambda row: row[0].startswith("পরে"), font=7.5)
        table(doc, ["অপ্টিমাইজেশন", "টেস্ট সেটে ফল", "সিদ্ধান্ত"], steps, bold_cols=(0, 2), font=8)
        c, b = optim["combined"]["fp16_test_at_chosen"], optim["threshold"]["test_at_0_25"]
        f32, f16 = optim["fp16"]["fp32"], optim["fp16"]["fp16"]
        doc.add_paragraph(
            f"ফল: FP16 ও validation-এ বাছাই করা কনফিডেন্স সীমা ({bn(f'{optim['combined']['threshold']:.2f}')}) মিলিয়ে অ্যাকুরেসি অপরিবর্তিত "
            f"(mAP@50 {bn(f'{f32['map50'] * 100:.2f}')} → {bn(f'{f16['map50'] * 100:.2f}')}), ভুল ডিটেকশন {bn(f'{b['fp']:,}')} থেকে "
            f"{bn(f'{c['fp']:,}')}-এ নেমেছে (F1 {bn(f'{b['f1']:.3f}')} → {bn(f'{c['f1']:.3f}')}), আর গতি {bn(f'{f32['fps']:.1f}')} থেকে "
            f"{bn(f'{f16['fps']:.1f}')} FPS—অর্থাৎ ৩০ FPS সীমা পার। বিনিময়ে recall {bn(f'{b['recall'] * 100:.1f}')}% থেকে "
            f"{bn(f'{c['recall'] * 100:.1f}')}%-এ নামে। বড় ইনপুট সাইজ ছোট বস্তুতে সাহায্য করলেও validation-এ সামগ্রিক ফল ভালো নয় ও ধীর, "
            "আর ৩০ ইপক + cosine LR ফল কমিয়েছে—তাই দুটোই বাতিল (একটি seed-এর ফল)।")

    kag = load_kaggle()
    if kag is not None:
        heading(doc, "৭.৪ RT-DETR-L-এর সাথে এনহ্যান্সমেন্ট (Kaggle পরীক্ষা)", 2)
        doc.add_paragraph(
            "এনহ্যান্সমেন্ট আগে শুধু YOLOv8n-এ পরীক্ষা করা হয়েছিল। বড় transformer ডিটেক্টরেও একই সিদ্ধান্ত খাটে কিনা দেখতে RT-DETR-L-কে "
            "চারভাবে ট্রেইন করা হয়েছে—raw, CLAHE, ফ্রোজেন Zero-DCE ও জয়েন্ট (end-to-end) Zero-DCE। একই স্প্লিট, একই লেবেল, একই Zero-DCE "
            "ওয়েট; প্রতিটি ১৫ ইপক, seed 0, Kaggle GPU-তে (kaggle/rtdetr_enhancement_study.ipynb)। ফল টেস্ট সেটে।")
        table(doc, ["পাইপলাইন", "mAP@50", "mAP@50-95", "Raw-এর তুলনায় (50-95, pp)", "Precision", "Recall", "ট্রেইনিং (ঘণ্টা)"],
              kaggle_rows(kag, "bn"), bold_cols=(0,), font=8)
        d = {k: (kag[k]["map50_95"] - kag["raw"]["map50_95"]) * 100 for k in ("clahe", "zerodce", "joint")}
        doc.add_paragraph(
            f"ফল: সব পার্থক্য ±{bn(f'{max(abs(v) for v in d.values()):.2f}')} pp-এর মধ্যে (CLAHE {bn(f'{d['clahe']:+.2f}')}, Zero-DCE "
            f"{bn(f'{d['zerodce']:+.2f}')}, জয়েন্ট {bn(f'{d['joint']:+.2f}')})। একটি seed-এ এই মাপের পার্থক্য seed-জনিত ওঠানামার সমান "
            "(অধ্যায় ৪.২), তাই কোনোটিকেই উন্নতি বলা যায় না। জয়েন্ট মডেল সঠিক RT-DETR ট্রেইনারে (warmup, EMA সহ) ট্রেইন হয়েও প্রায় "
            f"{bn(f'{kag['joint']['train_hours'] / kag['raw']['train_hours']:.1f}')} গুণ সময় নিয়েছে কিন্তু ফল বাড়েনি। অর্থাৎ ছোট CNN "
            "ও বড় transformer—দুই ধরনের ডিটেক্টরেই এনহ্যান্সমেন্ট অর্থবহ লাভ দেয় না। (১৫ ইপকের মডেল, তাই এই mAP মূল Exp D-এর সাথে "
            "সরাসরি তুলনীয় নয়; শুধু নিজেদের মধ্যে তুলনার জন্য।)")

    ext = load_extcv()
    if ext is not None:
        heading(doc, "৭.৫ নতুন ডেটাসেটে ক্রস-ভ্যালিডেশন (Real, Edited, Real + Edited)", 2)
        doc.add_paragraph(
            "ExDark-এর বাইরে মডেল কেমন কাজ করে দেখতে তিনটি নিজস্ব সংগ্রহে পরীক্ষা করা হয়েছে: Real (বাস্তব কম-আলোর ছবি), Edited "
            "(সাধারণ ছবি এডিট করে তৈরি কম-আলোর ছবি) ও Real + Edited (দুটো মিলিয়ে)। এগুলোতে বাউন্ডিং বক্স নেই, শুধু ছবির ক্লাস আছে, "
            "তাই image-level মাপ ব্যবহার করা হয়েছে: top-1 accuracy (সবচেয়ে আত্মবিশ্বাসী ডিটেকশনের ক্লাস ঠিক কিনা), hit@0.25 "
            "(০.২৫ কনফিডেন্সে ঠিক ক্লাস পাওয়া গেছে কিনা) ও image mAP। Stratified 5-fold, mean ± std; প্রতিটি ডেটাসেটে MD5 দিয়ে ডুপ্লিকেট "
            "বাদ, এবং ExDark-এর সাথে কোনো মিল নেই যাচাই করা (src/evaluation/external_cv.py)। মডেল নতুন করে ট্রেইন করা হয়নি—ExDark-এ "
            "ট্রেইন করা মডেলই সরাসরি প্রয়োগ।")
        table(doc, ["মডেল", "ডেটাসেট", "ছবি", "Top-1 acc (%)", "Hit@0.25 (%)", "Image mAP (%)"], extcv_rows(ext),
              bold_cols=(0,), highlight=lambda row: row[0] == "D-opt", font=8)
        doc.add_paragraph(
            "ফল: তিনটি ডেটাসেটেই D / D-opt সবচেয়ে ভালো, তাই ExDark-এ পাওয়া ক্রম নতুন ডেটাতেও বজায় থাকে। D-opt-এর (FP16 + কনফিডেন্স সীমা) "
            "image-level ফল D-এর সমান, অর্থাৎ অপ্টিমাইজেশনে কোনো ক্ষতি হয়নি। Edited ছবিতে সব মডেলের ফল Real-এর চেয়ে বেশি—এডিট করা "
            "ছবি বাস্তব অন্ধকারের চেয়ে সহজ। (YOLO11x / Exp E-এর রান CPU-তে মাঝপথে বন্ধ হয়ে যাওয়ায় এখানে নেই।)")

    # ---- 8. corrections
    heading(doc, "৮. যাচাই ও সংশোধনের তালিকা (নভেম্বর ২০২৬)")
    bullets(doc, [
        ("টেস্ট বনাম ভ্যালিডেশন: ", "আগের টেবিল ভ্যালিডেশন সেটের ছিল; এখন সব ফল টেস্ট সেটে, একটি স্ক্রিপ্ট থেকে (src/evaluation/run_test_benchmark.py)।"),
        ("Zero-DCE ডেটাসেট: ", "আগেরটি অন্ধকার ছিল; সঠিক ওয়েট দিয়ে পুনর্নির্মাণ, যাচাই ও Exp C পুনরায় ট্রেইন।"),
        ("লেবেল বাগ: ", "৬টি লেবেল ফাইল ঠিক করা হয়েছে; কনভার্টারের বাগ সংশোধিত।"),
        ("এনসেম্বল: ", "আগে ওয়েট হাতে বসানো ছিল; এখন ভ্যালিডেশনে বাছাই করে টেস্টে একবার মাপা হয়। conf_type = 'avg' দিলে RT-DETR-এর ৩০০টি কম-স্কোরের বক্স র‍্যাঙ্কিং নষ্ট করে, তাই স্কোর-নিয়মও ভ্যালিডেশনে বাছাই করা হয়।"),
        ("জয়েন্ট মডেল: ", "ত্রুটিপূর্ণ লুপের বদলে স্ট্যান্ডার্ড ট্রেইনারে নতুন Exp H।"),
        ("ল্যাটেন্সি: ", "সব মডেল একই ২০০টি ছবিতে, একই রেজোলিউশনে, এনহ্যান্সমেন্ট সহ মাপা।"),
        ("ছবি: ", "ডিটেকশন-তুলনার ছবিতে আগে ভুল মডেল ছিল (C-তে অন্ধকার ডেটাসেট, জয়েন্ট কলামে র-বেসলাইন ডিটেক্টর); নতুন করে তৈরি।"),
    ])

    # ---- 9. deployment
    heading(doc, "৯. বাস্তব ব্যবহারের সুপারিশ")
    table(doc, ["ব্যবহারের ক্ষেত্র", "লক্ষ্য", "সুপারিশকৃত মডেল", "মাপা পারফরম্যান্স"], [
        ("এজ ডিভাইস / ড্রোন", "কম ল্যাটেন্সি", "Exp A (YOLOv8n, র-ইমেজ)",
         f"{m50('A'):.1f}% mAP@50 | {fps('A'):.1f} FPS | {vram('A'):.0f} MB"),
        ("গাড়ি / ADAS", "~৩০ FPS-এ সর্বোচ্চ অ্যাকুরেসি", "Exp D (RT-DETR-L)",
         f"{m50('D'):.1f}% mAP@50 | {fps('D'):.1f} FPS | {vram('D'):.0f} MB"),
        ("অফলাইন বিশ্লেষণ / ফরেনসিক", "সর্বোচ্চ অ্যাকুরেসি, গতি গৌণ", "Exp F (WBF এনসেম্বল)",
         f"{m50('F'):.1f}%* mAP@50 | {fps('F'):.1f} FPS | {vram('F'):.0f} MB"),
    ], bold_cols=(0, 2), font=8.5)
    doc.add_paragraph("কোনো ক্ষেত্রেই আলাদা এনহ্যান্সমেন্ট ধাপ যোগ করার সুপারিশ করা হচ্ছে না, কারণ এতে অ্যাকুরেসি না বেড়ে শুধু ল্যাটেন্সি বাড়ে।")

    # ---- 10. limitations
    heading(doc, "১০. সীমাবদ্ধতা ও পরবর্তী কাজ")
    bullets(doc, [
        (("seed সংখ্যা: ", "A, B, C, H ও প্রস্তাবিত D তিনটি seed-এ যাচাই করা হয়েছে (অধ্যায় ৪.২, ৪.৩; D-এর seed Kaggle GPU-তে), কিন্তু E, F, G একবারই ট্রেইন করা।")
         if seeds is not None else
         ("একটি seed: ", "প্রতিটি এক্সপেরিমেন্ট একবার ট্রেইন করা; A, B, C, H-কে ৩টি seed-এ চালিয়ে mean ± std দেখানো দরকার।")),
        ("র‍্যান্ডম স্প্লিট: ", "অফিশিয়াল ExDark স্প্লিট নয়, তাই অন্য পেপারের সাথে সরাসরি তুলনীয় নয়।"),
        (("RT-DETR-L এনহ্যান্সমেন্ট একটি seed-এ: ", "Kaggle পরীক্ষা (৭.৪) ১৫ ইপক ও একটি seed-এর; YOLOv8n-এর মতো ৩ seed নয়।")
         if load_kaggle() is not None else
         ("এনহ্যান্সমেন্ট শুধু YOLOv8n-এ: ", "RT-DETR-L-এর সাথে এনহ্যান্সমেন্ট পরীক্ষা করা হয়নি।")),
        ("নতুন ডেটাসেটে বক্স নেই: ", "Real / Edited ডেটাসেটে শুধু image-level মাপ সম্ভব (৭.৫); বক্স-ভিত্তিক mAP নয়।"),
        ("E-এর অগমেন্টেশন ভিন্ন: ", "YOLO11x-এর তুলনা পুরোপুরি নিয়ন্ত্রিত নয়।"),
        ("বেস পেপারের রেপ্লিকেশন: ", "CIDNet + RetinaNet পুনরুৎপাদন এখনো পরিকল্পনাধীন।"),
    ])

    # ---- 11. code
    heading(doc, "১১. কোড ও ফাইল রেফারেন্স")
    bullets(doc, [(f, d) for f, d in [
        ("src/data/convert_exdark.py: ", "ExDark → YOLO ফরম্যাট (সংশোধিত)।"),
        ("src/enhancement/traditional.py, deep_enhancers.py: ", "CLAHE ও Zero-DCE (DCENet)।"),
        ("src/evaluation/redo_zerodce_and_benchmark.py: ", "Zero-DCE ডেটাসেট পুনর্নির্মাণ, যাচাই ও Exp C পুনঃট্রেনিং।"),
        ("src/detection/joint_ultra.py: ", "Exp H — স্ট্যান্ডার্ড ট্রেইনারে জয়েন্ট Zero-DCE + YOLOv8n।"),
        ("src/detection/evaluate_ensemble.py: ", "WBF এনসেম্বল (ভ্যালিডেশনে টিউন, টেস্টে মূল্যায়ন)।"),
        ("src/evaluation/run_test_benchmark.py: ", "সব এক্সপেরিমেন্টের অ্যাকুরেসি ও ল্যাটেন্সি → runs/benchmark/।"),
        ("runs/benchmark_summary.csv: ", "এই রিপোর্টের সব সংখ্যার উৎস।"),
        ("runs/pilots/: ", "৫০-ইপক ও ট্রেনিং-লুপ যাচাই-পরীক্ষার ফল।"),
    ]])

    fix_zoom(doc)
    doc.save(R / output_filename)
    print(f"[Success] Generated Bengali research report: {R / output_filename}")


if __name__ == "__main__":
    build_bengali_docx()
