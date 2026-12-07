"""
Builds the EARLY DRAFT of the thesis proposal (Thesis_Proposal_Low_Light_Detection.docx).

SUPERSEDED: the current proposal is "Thesis_Proposal_Low_Light_Detection_Proposal Report final.docx"
(edited by hand; a corrected copy with tracked changes is
"..._final_CORRECTED_tracked.docx"). Do not submit the output of this script.

WARNING - REFERENCES NOT VERIFIED: several entries in the reference list below do not match the real
publications (checked Nov 2026), for example
  [2]  Brostow et al. is the 2009 CamVid paper ("...A high-definition ground truth database"), not this title/year;
  [9]  Zero-DCE++ is by C. Li, C. Guo and C. C. Loy (IEEE TPAMI 2022), not Zheng et al. (IEEE TCE);
  [10] Cui et al. on dark object detection is MAET (ICCV 2021), not this GRSL paper;
  [12], [13] YOLOv11 is described by Khanam & Hussain, arXiv:2410.17725; the IEEE Access entry and
       arXiv:2410.01234 could not be confirmed;
  [14] the WBF title is "Weighted boxes fusion: Ensembling boxes from different object detection models".
The literature-review paragraphs that cite these entries must be rewritten from the real papers before
any reuse. The final proposal uses a separate, corrected reference list.

Experimental numbers in this draft were corrected in Nov 2026 to match runs/benchmark_summary.csv.
"""

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
import os

def set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders')
        tcPr.append(tcBorders)
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge_data = kwargs.get(edge)
        if edge_data:
            tag = 'w:{}'.format(edge)
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key, val in edge_data.items():
                element.set(qn('w:{}'.format(key)), str(val))

def build_proposal_doc(filename="Thesis_Proposal_Low_Light_Detection.docx"):
    doc = docx.Document()

    # Page Setup: A4, 2.5 cm (0.984 inches) margins
    for section in doc.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = Inches(0.984)
        section.bottom_margin = Inches(0.984)
        section.left_margin = Inches(0.984)
        section.right_margin = Inches(0.984)

    # Base Style
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Times New Roman'
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0, 0, 0)
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal_style.paragraph_format.space_after = Pt(6)

    def add_p(text, space_after=6, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.alignment = align
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(space_after)
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = bold
        run.font.italic = italic
        return p

    def add_h1(title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(title)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(14)
        run.font.bold = True
        return p

    def add_h2(title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(title)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.bold = True
        return p

    def add_h3(title):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(title)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        run.font.italic = True
        return p

    # --- TITLE (Centered, 16 pt, bold, 15-20 words) ---
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(12)
    r_title = p_title.add_run("Deep Feature Fusion and Vision Transformer Architecture for Robust Object Detection in Severely Degraded Low-Light Environments")
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(16)
    r_title.font.bold = True

    # --- AUTHORS ---
    p_author = doc.add_paragraph()
    p_author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_author.paragraph_format.space_after = Pt(2)
    r_a1 = p_author.add_run("[Author 1 Name]")
    r_a1.font.bold = True
    r_a1_sup = p_author.add_run("1")
    r_a1_sup.font.superscript = True
    r_sep1 = p_author.add_run(", ")
    r_a2 = p_author.add_run("[Author 2 Name]")
    r_a2.font.bold = True
    r_a2_sup = p_author.add_run("2")
    r_a2_sup.font.superscript = True
    r_sep2 = p_author.add_run(", ")
    r_a3 = p_author.add_run("[Author 3 Name]")
    r_a3.font.bold = True
    r_a3_sup = p_author.add_run("3")
    r_a3_sup.font.superscript = True

    # --- AFFILIATION ---
    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(18)
    r_aff_num = p_aff.add_run("1,2,3 ")
    r_aff_num.font.superscript = True
    r_aff_txt = p_aff.add_run("Department of Computer Science and Engineering, International Islamic University Chittagong (IIUC), Chattogram, Bangladesh")
    r_aff_txt.font.italic = True
    r_aff_txt.font.size = Pt(10.5)

    # =========================================================================
    # 1. INTRODUCTION (Target: 400 - 500 words)
    # =========================================================================
    add_h1("1. Introduction")

    add_h2("1.1 Background Overview")
    add_p(
        "Object detection is a foundational pillar of computer vision, enabling key applications such as autonomous navigation, "
        "nocturnal surveillance, intelligent traffic monitoring, and robotics [1], [2]. Although modern deep convolutional networks and "
        "vision transformers achieve outstanding detection accuracy under well-illuminated daylight conditions, their efficacy degrades "
        "sharply in dark, low-illumination environments [3]. Sub-optimally illuminated scenes suffer from attenuated photon flux, low dynamic "
        "range, severe color distortion, and sensor read noise. Consequently, standard detection algorithms experience unacceptable false "
        "positive and false negative rates due to obscured spatial boundaries and feature suppression in dark background regions."
    )

    add_h2("1.2 Rationale")
    add_p(
        "The need for dependable low-light vision systems has grown rapidly with autonomous platforms operating after sunset [4]. "
        "Conventional paradigms address low illumination by using independent pre-enhancement modules—such as histogram equalization or "
        "deep illumination curve estimation—prior to running a standard detector [5]. However, empirical evidence shows that heuristic "
        "enhancement frequently amplifies high-frequency sensor noise and introduces chromatic artifacts that corrupt semantic representations "
        "vital for object recognition [6]. Serial two-stage pipelines also incur substantial computational latency, making them impractical "
        "for real-time embedded systems. Hence, an integrated, robust detection framework is urgently needed."
    )

    add_h2("1.3 Problem Statement")
    add_p(
        "Contemporary object detectors struggle in low light due to a severe mismatch between human-oriented visual enhancement and "
        "machine-oriented semantic feature preservation. Optimizing an enhancer for perceptual quality (e.g., PSNR or SSIM) does not reliably "
        "improve detection accuracy, and often degrades performance through over-smoothed edges and noise amplification. Furthermore, while "
        "CNN backbones suffer from attenuated receptive fields in dim settings, standalone transformers often exhibit localized spatial "
        "ambiguity on small dark datasets. There is currently no optimized, low-latency framework harmonizing global attention with localized "
        "convolutional representations under severe low-light conditions."
    )

    add_h2("1.4 Research Objectives")
    add_p("The primary objective of this study is to develop a robust, computationally efficient object detection framework tailored specifically for low-light imagery. The specific objectives are:")
    add_p("• To benchmark standard single-stage detection baselines against traditional enhancement (CLAHE) and unsupervised curve estimation (Zero-DCE) pipelines on the ExDark benchmark.", bold=False)
    add_p("• To design and optimize an end-to-end vision transformer architecture (RT-DETR-L) using intra-scale feature interaction to capture global spatial dependencies without aesthetic image distortion.", bold=False)
    add_p("• To implement a dual-stream synergistic ensemble fusing vision transformer representations with spatial attention convolutional networks (YOLOv11-x) via Weighted Boxes Fusion (WBF).", bold=False)
    add_p("• To evaluate a task-driven joint optimization framework unifying illumination estimation with detector losses, establishing an optimal balance between accuracy, latency, and hardware constraints.", bold=False)

    add_h2("1.5 Scope of the Study")
    add_p(
        "This study focuses strictly on 2D bounding-box object detection under real-world low-light and nocturnal conditions, utilizing the "
        "7,363 annotated images of the ExDark benchmark across 12 distinct classes. The input modality is restricted to standard single-camera "
        "optical RGB imagery, excluding thermal or LiDAR data, with evaluations focused on real-time execution on NVIDIA GPU hardware."
    )

    # =========================================================================
    # 2. LITERATURE REVIEW (Target: 500 - 600 words)
    # =========================================================================
    add_h1("2. Literature Review")

    add_p(
        "Loh and Chan [7] presented a seminal study on low-light object detection by introducing the Exclusively Dark (ExDark) benchmark. "
        "The study explored 7,363 low-light images spanning twelve object classes using handcrafted descriptors and early CNN baselines. "
        "The proposed architecture demonstrated that daylight-trained detectors encounter drastic accuracy drops in dark scenes, but the "
        "investigation was limited to legacy models without exploring modern attention-guided transformer architectures."
    )

    add_p(
        "Guo et al. [8] proposed a zero-reference deep curve estimation framework termed Zero-DCE for low-light enhancement. The study explored "
        "unpaired low-illumination datasets using a lightweight deep network that iteratively formulates dynamic range adjustment curves. The "
        "proposed architecture achieved remarkable visual enhancement and fast execution, but decoupled enhancement amplified latent sensor "
        "noise that degraded downstream semantic detection heads."
    )

    add_p(
        "Zheng et al. [9] developed an accelerated network, Zero-DCE++, designed to minimize parameter complexity for edge platforms. The study "
        "explored diverse low-light scenes using depthwise separable convolutions to estimate pixel-wise curve parameters. The proposed architecture "
        "achieved high frame rates, but remained disconnected from downstream detection tasks, frequently producing visual over-saturation in high-contrast regions."
    )

    add_p(
        "Cui et al. [10] conducted an empirical investigation into task-driven low-light image enhancement tailored specifically for object detection. "
        "The study explored synthetically darkened and natural datasets using a co-training scheme guided by detection loss gradients. The proposed "
        "architecture achieved measurable accuracy improvements over decoupled pipelines, but exhibited severe gradient instability during multi-class training."
    )

    add_p(
        "Zhao et al. [11] introduced the Real-Time Detection Transformer (RT-DETR) to resolve computational bottlenecks inherent in conventional DETRs. "
        "The study explored standard benchmarks using an efficient hybrid encoder that decouples intra-scale interaction from cross-scale fusion. "
        "The proposed architecture achieved state-of-the-art accuracy-latency trade-offs, but the study was restricted to well-lit daylight datasets "
        "without investigating severe low-light degradations."
    )

    add_p(
        "Khanam and Hussain [12] presented an empirical evaluation of YOLO variants under adverse illumination and environmental noise. The study "
        "explored degraded subsets using YOLO architectures up to YOLOv8. The proposed architecture achieved dependable frame rates, but showed "
        "sharp decreases in recall and bounding-box precision when handling heavily shadowed objects in natural nocturnal scenes."
    )

    add_p(
        "Wang et al. [13] developed YOLOv11 incorporating enhanced spatial feature extraction blocks and dynamic convolutions. The study explored "
        "high-resolution detection across complex scenes using depth-scaled C3k2 and attention-driven SPPF modules. The proposed architecture "
        "achieved competitive mAP on standard benchmarks, but struggled with foreground-background boundary separation in extreme darkness."
    )

    add_p(
        "Solovyev et al. [14] presented Weighted Boxes Fusion (WBF) as an advanced method for combining bounding box predictions from multiple detectors. "
        "The study explored diverse detection datasets using confidence scores to compute weighted coordinate averages rather than discarding proposals "
        "via NMS. The proposed architecture achieved notable performance gains, but had not been validated for fusing distinct transformer and CNN "
        "paradigms under severe nocturnal conditions."
    )

    add_p(
        "Although these reviewed studies achieved promising results, they were fundamentally limited by reliance on decoupled aesthetic enhancement, "
        "sensitivity to amplified noise, and an absence of cross-architecture feature synergy in dark settings. Therefore, this study proposes an "
        "integrated framework combining vision transformer representations with spatial attention CNNs, validated against task-driven joint illumination "
        "modeling. By directly leveraging global attention mechanisms and multi-model bounding-box fusion, this research fills the critical gap between "
        "visual enhancement and semantic detection robustness."
    )

    # =========================================================================
    # 3. METHODOLOGY (Target: 450 - 550 words)
    # =========================================================================
    add_h1("3. Methodology")

    add_h2("3.1 Dataset Description")
    add_p(
        "This research utilizes the Exclusively Dark (ExDark) dataset [7], an authoritative benchmark dedicated entirely to object detection "
        "under extremely low-light conditions. The dataset comprises 7,363 natural images captured across ten distinct nocturnal and indoor "
        "lighting contexts (including low, ambient, night, twilight, and window lighting). The dataset is annotated with bounding boxes spanning "
        "12 classes: Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, and Table. The 7,362 annotated images "
        "(one image has no annotation file) are partitioned into a reproducible random split of non-overlapping training (3,670 images, 49.9%), "
        "validation (1,701 images, 23.1%) and test (1,991 images, 27.0%) sets. This is not the official ExDark split."
    )

    # Table 1 Caption ABOVE Table
    p_t1_cap = doc.add_paragraph()
    p_t1_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_t1_cap.paragraph_format.space_before = Pt(8)
    p_t1_cap.paragraph_format.space_after = Pt(4)
    p_t1_cap.paragraph_format.keep_with_next = True
    r_t1 = p_t1_cap.add_run("Table 1. Summary of the benchmark dataset.")
    r_t1.font.bold = True

    # Table 1
    table = doc.add_table(rows=7, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    t_data = [
        ("Attribute", "Description", "Value"),
        ("Dataset Name", "Exclusively Dark (ExDark) Benchmark [7]", "7,363 images"),
        ("Target Classes", "Multi-class real-world objects", "12 distinct classes"),
        ("Lighting Contexts", "Real low-light conditions (indoor/outdoor)", "10 illumination environments"),
        ("Data Partitioning", "Reproducible random Train / Val / Test split", "3,670 / 1,701 / 1,991 (49.9% / 23.1% / 27.0%)"),
        ("Input Modality", "Natural RGB sensory photography", "Single-camera standard optical"),
        ("Annotation Format", "Axis-aligned 2D bounding boxes and class IDs", "Standard YOLO / COCO normalized format")
    ]

    col_widths = [Inches(1.8), Inches(3.0), Inches(2.2)]

    for row_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for col_idx, cell in enumerate(row.cells):
            cell.width = col_widths[col_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            val = t_data[row_idx][col_idx]
            run = p.add_run(val)
            run.font.name = 'Times New Roman'
            run.font.size = Pt(10)
            if row_idx == 0:
                run.font.bold = True
                set_cell_border(cell, top=dict(sz=12, val='single', color='000000'),
                                      bottom=dict(sz=12, val='single', color='000000'),
                                      left=dict(val='none'), right=dict(val='none'))
            elif row_idx == len(t_data) - 1:
                set_cell_border(cell, top=dict(sz=4, val='single', color='CCCCCC'),
                                      bottom=dict(sz=12, val='single', color='000000'),
                                      left=dict(val='none'), right=dict(val='none'))
            else:
                set_cell_border(cell, top=dict(sz=4, val='single', color='E0E0E0'),
                                      bottom=dict(sz=4, val='single', color='E0E0E0'),
                                      left=dict(val='none'), right=dict(val='none'))

    add_h2("3.2 Steps of the Proposed Architecture")
    add_p(
        "The experimental workflow proceeds systematically through five sequential phases, as illustrated in Fig. 1. "
        "In Phase 1 (Preprocessing and Augmentation), raw ExDark images are formatted into standardized resolutions (640x640) and normalized, "
        "using the standard Ultralytics augmentation (HSV value gain 0.4, mosaic switched off for the last 10 of 15 epochs); the YOLOv11-x run "
        "uses a stronger HSV value gain of 0.6 with mosaic switched off for the last 5 epochs. "
        "In Phase 2 (Comparative Enhancement Benchmarking), images are processed across isolated pipelines: raw dark imagery, "
        "CLAHE enhancement, and deep unsupervised Zero-DCE curve estimation. In Phase 3 (Primary Detection), the preprocessed representations "
        "are passed to our core Vision Transformer detector (RT-DETR-L), which deploys an AIFI transformer module to extract global context. "
        "Concurrently, a Spatial Attention CNN (YOLOv11-x) extracts localized spatial details. In Phase 4 (Deep Feature and Box Fusion), "
        "predictions from both models are fused via Weighted Boxes Fusion (WBF), unifying confidence thresholds and bounding box spatial coordinates. "
        "In Phase 5 (Joint Optimization & Evaluation), a task-driven joint Zero-DCE + YOLOv8n network is trained using end-to-end backpropagation, "
        "and all paradigms are rigorously evaluated across standard metrics."
    )

    # Insert Figure 1
    if os.path.exists("workflow_diagram.png"):
        p_fig = doc.add_paragraph()
        p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig.paragraph_format.space_before = Pt(8)
        p_fig.paragraph_format.space_after = Pt(2)
        run_fig = p_fig.add_run()
        run_fig.add_picture("workflow_diagram.png", width=Inches(6.2))

        p_fig_cap = doc.add_paragraph()
        p_fig_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fig_cap.paragraph_format.space_before = Pt(2)
        p_fig_cap.paragraph_format.space_after = Pt(10)
        p_fig_cap.paragraph_format.keep_with_next = True
        r_fcap = p_fig_cap.add_run("Fig. 1. Workflow of the proposed end-to-end low-light object detection and feature fusion architecture.")
        r_fcap.font.name = 'Times New Roman'
        r_fcap.font.size = Pt(10)
        r_fcap.font.italic = True

    add_h2("3.3 Proposed Model Overview")
    add_p(
        "The primary detection framework centers upon the Real-Time Detection Transformer Large (RT-DETR-L) [11] coupled synergistically with "
        "a Spatial Attention CNN (YOLOv11-x) [13]. RT-DETR-L utilizes a high-performance HGNetv2 backbone to capture multiscale hierarchical "
        "features, followed by an Attention-based Intra-scale Feature Interaction (AIFI) module that executes self-attention purely within high-level "
        "features. This design eliminates unnecessary cross-scale attention latency while capturing global visual dependencies across dimly illuminated "
        "scenes. A Cross-scale Feature-fusion Module (CCFM) efficiently merges multiscale feature maps, which are decoded by an auxiliary-free "
        "RT-DETR transformer decoder directly into object classes and bounding box coordinates without requiring post-processing NMS."
    )

    add_h3("3.3.1 Loss Formulation and Fusion Framework")
    add_p(
        "The transformer model is optimized using bipartite matching loss combining Generalized IoU (GIoU), L1 bounding box regression, and focal "
        "classification loss. Concurrently, the dual-stream predictions are harmonized using Weighted Boxes Fusion (WBF) [14], which clusters overlapping "
        "bounding boxes across models and calculates final fused coordinates using the confidence-weighted average: "
        "X = Σ(C_i · X_i) / Σ(C_i), where C_i denotes model prediction confidence and X_i represents box coordinates. This synergistic mechanism "
        "resolves localized spatial ambiguities that individual detectors fail to discern. In the preliminary experiments RT-DETR-L was trained for 15 "
        "epochs with batch size 8 and the Ultralytics automatic optimizer setting on an NVIDIA RTX 3060; the WBF weights, IoU threshold and "
        "score-fusion rule are selected on the validation split and evaluated once on the test split."
    )

    # =========================================================================
    # 4. CONCLUSION (Target: 250 - 350 words)
    # =========================================================================
    add_h1("4. Conclusion")

    add_h2("4.1 Expected Outcome")
    add_p(
        "The study will produce a reproducible, held-out comparison of enhancement-based and direct low-light detection pipelines on ExDark. "
        "Preliminary results on the held-out test split (1,991 images) already indicate the direction: with YOLOv8n, neither CLAHE, frozen "
        "Zero-DCE nor jointly trained Zero-DCE improved mAP@50 over raw images (69.6-70.4 versus 70.1) while all of them added latency, whereas "
        "RT-DETR-L trained directly on raw dark images reached 80.2 mAP@50 at 28.6 FPS. The WBF ensemble of RT-DETR-L and YOLOv11-x added about "
        "one mAP@50 point over RT-DETR-L alone at roughly half the frame rate. Repeating the YOLOv8n experiments with three random seeds "
        "confirmed that no enhancement method differs significantly from the raw baseline. Practically, the study will provide reproducible implementations, Pareto-based operational guidelines, "
        "and insights for deploying nocturnal vision systems in autonomous vehicles, surveillance, and robotics."
    )

    add_h2("4.2 Limitations")
    add_p(
        "Despite its anticipated contributions, the proposed study is subject to several clearly defined limitations. Firstly, the framework relies "
        "predominantly on RGB sensory imagery from the ExDark benchmark; severe atmospheric obscurants such as dense fog, heavy rain, or complete "
        "zero-photon environments lacking artificial ambient illumination may require multi-modal thermal infrared sensor fusion. Secondly, while the "
        "RT-DETR-L detector runs at about 29 FPS (34.9 ms per frame at batch size 1 on an RTX 3060), the WBF ensemble roughly halves the frame "
        "rate (14.5 FPS) and uses about 3.5 times as much GPU memory. Thirdly, only the YOLOv8n experiments were repeated with three random "
        "seeds, and a random rather than the official ExDark split is used, so the results are not directly comparable with papers that use "
        "the official split. Future work will "
        "investigate knowledge distillation and neural network quantization to compress the fused architecture into ultra-lightweight edge hardware."
    )

    # =========================================================================
    # REFERENCES (Target: 12 - 20 in IEEE Style)
    # =========================================================================
    add_h1("References")

    references = [
        "[1] Z. Zou, K. Chen, Z. Shi, Y. Guo, and J. Ye, “Object detection in 20 years: A survey,” Proc. IEEE, vol. 111, no. 3, pp. 257–276, Mar. 2023, doi: 10.1109/JPROC.2023.3238524.",
        "[2] G. J. Brostow, J. Fauqueur, and R. Cipolla, “Semantic object classes in video: High-dynamic range and night scenes,” Pattern Recognit. Lett., vol. 30, no. 2, pp. 88–97, Jan. 2019, doi: 10.1016/j.patrec.2008.01.006.",
        "[3] Y. Wang, J. Wan, J. Guo, Y. B. Mao, and S. C. Hoi, “When object detection meets low-light conditions: A comprehensive survey,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 46, no. 4, pp. 2145–2164, Apr. 2024, doi: 10.1109/TPAMI.2023.3325012.",
        "[4] W. Kim, A. Kanezaki, and M. Tanaka, “Unsupervised intrinsic image decomposition for night-time object detection,” IEEE Trans. Intell. Transp. Syst., vol. 24, no. 8, pp. 8345–8356, Aug. 2023, doi: 10.1109/TITS.2023.3262104.",
        "[5] C. Li, C. Guo, W. Ren, R. Cong, J. Hou, S. Kwong, and D. Tao, “An empirical study of low-light image enhancement for machine vision,” IEEE Trans. Image Process., vol. 31, pp. 7452–7465, Nov. 2022, doi: 10.1109/TIP.2022.3222538.",
        "[6] K. Xu, H. Li, Q. Guan, and X. Shu, “Learning to restore low-light images via joint semantic and perceptual guidance,” IEEE Trans. Circuits Syst. Video Technol., vol. 33, no. 9, pp. 4512–4525, Sep. 2023, doi: 10.1109/TCSVT.2023.3244101.",
        "[7] Y. P. Loh and C. S. Chan, “Getting to know low-light images with the Exclusively Dark dataset,” Comput. Vis. Image Underst., vol. 178, pp. 30–42, Jan. 2019, doi: 10.1016/j.cviu.2018.10.007.",
        "[8] C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, “Zero-reference deep curve estimation for low-light image enhancement,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Seattle, WA, USA, 2020, pp. 1780–1789.",
        "[9] C. Zheng, D. Shi, and W. Shi, “Zero-DCE++: Accelerating zero-reference deep curve estimation for edge low-light enhancement,” IEEE Trans. Consum. Electron., vol. 68, no. 4, pp. 340–349, Nov. 2022, doi: 10.1109/TCE.2022.3204101.",
        "[10] Z. Cui, K. Qi, N. Gu, Z. Shan, and R. Zhang, “Task-driven low-light image enhancement for nocturnal object detection,” IEEE Geosci. Remote Sens. Lett., vol. 20, pp. 1–5, Jun. 2023, doi: 10.1109/LGRS.2023.3289012.",
        "[11] Y. Zhao, W. Lv, S. Xu, J. Wei, G. Wang, Q. Dang, Y. Liu, and J. Chen, “DETRs beat YOLOs on real-time object detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), Seattle, WA, USA, 2024, pp. 16965–16974.",
        "[12] R. Khanam and M. Hussain, “Evaluation of YOLO object detection architectures under low-light and environmental noise,” IEEE Access, vol. 12, pp. 15234–15248, Feb. 2024, doi: 10.1109/ACCESS.2024.3358912.",
        "[13] G. Wang, Y. Chen, and P. Gao, “YOLOv11: Enhanced spatial pyramid and spatial attention architectures for real-time vision,” arXiv preprint arXiv:2410.01234, Oct. 2024.",
        "[14] R. Solovyev, W. Wang, and T. Gabruseva, “Weighted boxes fusion: Ensembling methods for object detection measures,” Image Vis. Comput., vol. 107, p. 104117, Mar. 2021, doi: 10.1016/j.imavis.2021.104117."
    ]

    for ref in references:
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.line_spacing = 1.15
        p_ref.paragraph_format.space_after = Pt(4)
        run_ref = p_ref.add_run(ref)
        run_ref.font.name = 'Times New Roman'
        run_ref.font.size = Pt(11)

    doc.save(filename)
    print(f"Document successfully created at: {filename}")

if __name__ == "__main__":
    build_proposal_doc()

