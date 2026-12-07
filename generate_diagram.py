import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_workflow_diagram(output_path="workflow_diagram.png"):
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Styling helper: black and white academic style
    def draw_box(x, y, w, h, title, subtitle=None, is_sub=False):
        edgecolor = 'black'
        facecolor = '#F5F5F5' if is_sub else 'white'
        linestyle = '--' if is_sub else '-'
        rect = patches.FancyBboxPatch((x, y), w, h,
                                      boxstyle="round,pad=0.5",
                                      edgecolor=edgecolor,
                                      facecolor=facecolor,
                                      linewidth=1.2,
                                      linestyle=linestyle)
        ax.add_patch(rect)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.65, title, ha='center', va='center',
                    fontsize=9.5, fontweight='bold', family='serif')
            ax.text(x + w / 2, y + h * 0.32, subtitle, ha='center', va='center',
                    fontsize=8.0, family='serif', color='#222222')
        else:
            ax.text(x + w / 2, y + h / 2, title, ha='center', va='center',
                    fontsize=9.5, fontweight='bold', family='serif')

    def draw_arrow(x1, y1, x2, y2, label=None):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color='black', shrinkA=0, shrinkB=0))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 1.5, label, ha='center', va='bottom',
                    fontsize=7.5, family='serif', style='italic')

    # Header / Title area
    ax.text(50, 95, "PROPOSED END-TO-END LOW-LIGHT OBJECT DETECTION WORKFLOW",
            ha='center', va='center', fontsize=11, fontweight='bold', family='serif')
    ax.plot([15, 85], [92, 92], color='black', lw=0.8)

    # 1. Dataset Input Box
    draw_box(4, 76, 22, 11, "ExDark Dataset", "7,363 Low-Light Images\n(Train / Val / Test: 50/23/27)")

    # 2. Preprocessing & Augmentation
    draw_box(32, 76, 28, 11, "Data Pipeline & Augmentation", "Resizing (640x640), Normalization,\nHSV-V 0.4, close_mosaic=10 (E: 0.6 / 5)")

    # Arrow 1 -> 2
    draw_arrow(26, 81.5, 32, 81.5)

    # Branching arrows from Preprocessing to dual detectors
    # RT-DETR-L Branch (Top)
    draw_arrow(60, 84, 68, 84)
    draw_arrow(68, 84, 68, 76.5)
    draw_arrow(68, 76.5, 72, 76.5)

    # YOLOv11-x Branch (Bottom)
    draw_arrow(60, 79, 68, 79)
    draw_arrow(68, 79, 68, 48.5)
    draw_arrow(68, 48.5, 72, 48.5)

    # 3. Model Branch A: Vision Transformer
    draw_box(72, 70, 24, 13, "RT-DETR-L Detector", "HGNetv2 + AIFI Transformer\nGlobal Context Modeling\n(test mAP@50: 80.2%)")

    # 4. Model Branch B: Spatial Attention CNN
    draw_box(72, 42, 24, 13, "YOLOv11-x Detector", "Spatial CNN + C3k2 Backbone\nFine-Grained Feature Extraction\n(test mAP@50: 70.5%)")

    # Joint Zero-DCE Study (Ablation benchmark block on left-middle)
    draw_box(4, 42, 56, 13, "Comparative Ablation Pipelines (Single-Stage & Joint)", 
             "• Raw Dark vs CLAHE Enhancement vs Zero-DCE (Unsupervised Curve Estimation)\n• Task-Driven Joint Zero-DCE + YOLOv8n (Exp G old loop, Exp H Ultralytics trainer)")

    # Connect Preprocessing to Comparative Block
    ax.annotate('', xy=(32, 55), xytext=(46, 76),
                arrowprops=dict(arrowstyle="->", lw=0.9, linestyle=":", color='black'))

    # Convergence from two detectors to Ensemble
    draw_box(40, 16, 32, 14, "Weighted Boxes Fusion (WBF)", "Confidence-weighted box fusion\nsettings chosen on validation\n(+1.0 mAP@50 over RT-DETR-L)")

    # Arrows from detectors to WBF
    draw_arrow(84, 70, 84, 23)
    draw_arrow(84, 23, 72, 23, "Box Coord & Conf")

    draw_arrow(72, 48.5, 60, 48.5)
    draw_arrow(60, 48.5, 60, 30, "Box Coord & Conf")

    # Final Output / Evaluation Block
    draw_box(4, 16, 26, 14, "Evaluation & Metrics", "mAP@50, mAP@50:95, Latency,\nFPS & VRAM Consumption\n(held-out test split, 1,991 imgs)")

    draw_arrow(40, 23, 30, 23, "Fused Detections")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Diagram successfully generated at: {output_path}")

if __name__ == "__main__":
    create_workflow_diagram()

