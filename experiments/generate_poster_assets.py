"""Sinh trọn bộ tài nguyên đồ họa 300 DPI cho Poster Canva (STUDD).

Tạo các ảnh PNG 300 DPI sẵn sàng kéo-thả vào Canva (khổ A2 dọc):
    1. results/poster_assets/fig_poster_architecture.png : Sơ đồ kiến trúc STUDD + chỉ điểm 2 điểm yếu
    2. results/poster_assets/fig_poster_strengths.png    : Biểu đồ tóm tắt 3 điểm mạnh (19 datasets)
    3. results/poster_assets/qr_github_repo.png          : QR Code dẫn tới GitHub Repo
    4. results/poster_assets/qr_wandb_project.png        : QR Code dẫn tới W&B Project
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import qrcode
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "results" / "poster_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def generate_architecture_diagram(out_path: Path) -> None:
    """Vẽ sơ đồ cơ chế STUDD (tự vẽ hoàn toàn, không copy bài báo) + đánh dấu 2 điểm yếu."""
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", lw=1.6):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center",
                fontsize=8.5, color="#334155", linespacing=1.38)

    def draw_arrow(x1, y1, x2, y2, color="#475569", label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color=color, lw=1.8),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=color)

    # Stage 1: Offline Fit
    draw_box(
        0.15, 0.95, 2.35, 1.90,
        "1. Offline Fit (Window W)",
        "Train Teacher T on (X_W, y_W)\nPredict pseudo-labels ŷ_T = T(X_W)\nTrain Student S on (X_W, ŷ_T)",
        fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A",
    )

    # Stage 2: Frozen Online Monitoring
    draw_box(
        2.92, 0.95, 2.75, 1.90,
        "2. Frozen Online Monitoring",
        "Stream x_t arrives (NO label y_t)\nBoth T & S remain FROZEN\nMimicry Loss: L_t = I(T(x_t) ≠ S(x_t))",
        fc="#F8FAFC", ec="#475569", title_color="#0F172A",
    )

    # Stage 3: Page-Hinkley
    draw_box(
        6.12, 0.95, 2.55, 1.90,
        "3. Page–Hinkley Test",
        "Track cumulative drift\nm_t = max(0, αm_{t-1} + L_t − L̄_t − δ)\nTrigger if m_t > λ (50)",
        fc="#FFFBEB", ec="#D97706", title_color="#92400E",
    )

    # Stage 4: Adaptive Retrain
    draw_box(
        9.12, 0.95, 1.92, 1.90,
        "4. Adapt (On Alarm)",
        "Request true labels\nfor last W samples\nRetrain T & S",
        fc="#F0FDF4", ec="#15803D", title_color="#166534",
    )

    draw_arrow(2.55, 1.90, 2.87, 1.90)
    draw_arrow(5.72, 1.90, 6.07, 1.90, label="L_t")
    draw_arrow(8.72, 1.90, 9.07, 1.90, color="#15803D", label="Alarm")

    # Callout badges cho 2 điểm yếu ngay dưới sơ đồ
    w1_box = patches.FancyBboxPatch(
        (2.85, 0.08), 3.00, 0.62, boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.3,
    )
    ax.add_patch(w1_box)
    ax.text(4.35, 0.39, "WEAKNESS 1: L_t ignores Y_t\nPure Real Drift (P(X) fixed) → ΔE[L_t] = 0",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#B91C1C")
    ax.annotate("", xy=(4.35, 0.92), xytext=(4.35, 0.72),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5))

    w2_box = patches.FancyBboxPatch(
        (0.10, 0.08), 2.48, 0.62, boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.3,
    )
    ax.add_patch(w2_box)
    ax.text(1.34, 0.39, "WEAKNESS 2: Sec. 5.6.2 Trap\nSame-family T=S → S≡T → L_t≡0",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#B91C1C")
    ax.annotate("", xy=(1.34, 0.92), xytext=(1.34, 0.72),
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.5))

    # Feedback loop arrow cong lên TRÊN toàn bộ hộp (không cắt ngang chữ)
    ax.annotate(
        "", xy=(4.30, 2.92), xytext=(10.08, 2.92),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#15803D", lw=1.6, ls="--",
                        connectionstyle="arc3,rad=0.14"),
    )
    ax.text(7.19, 3.44, "Reset PH & resume monitoring with updated (T, S)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color="#15803D")

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI] {out_path}")


def generate_strengths_chart(out_path: Path) -> None:
    """Vẽ biểu đồ mini gọn đẹp cho 3 điểm mạnh (Labeling Efficiency & Cost Rank trên 19 bộ)."""
    methods = ["STUDD", "DWS", "WS", "OS", "DSS", "SS"]
    eff_mean = [0.717, 0.612, 0.582, 0.530, 0.480, 0.436]
    colors = ["#1D4ED8", "#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    fig.patch.set_facecolor("white")
    y_pos = np.arange(len(methods))
    bars = ax.barh(y_pos, eff_mean, color=colors, height=0.62, edgecolor="white")
    ax.invert_yaxis()

    for bar, val, m in zip(bars, eff_mean, methods):
        ax.text(
            val + 0.015, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}" + ("  (#1)" if m == "STUDD" else ""),
            va="center", ha="left",
            fontsize=9.5, fontweight="bold" if m == "STUDD" else "normal",
            color="#1E3A8A" if m == "STUDD" else "#475569",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods, fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 0.90)
    ax.set_xlabel("Mean Labeling Efficiency (19 Datasets, W&B: 5nfgcfv6)", fontsize=9.2, fontweight="bold", color="#334155")
    ax.set_title("Proven Strength: #1 Labeling Efficiency & FAR = 0.000", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI] {out_path}")


def generate_qr(url: str, out_path: Path) -> None:
    """Sinh QR code sắc nét 300 DPI cho footer của Poster Canva."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=14,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="#0F172A", back_color="white").convert("RGB")
    img.save(out_path, dpi=(300, 300))
    print(f"[Saved 300 DPI QR] {out_path} -> {url}")


if __name__ == "__main__":
    generate_architecture_diagram(ASSETS_DIR / "fig_poster_architecture.png")
    generate_strengths_chart(ASSETS_DIR / "fig_poster_strengths.png")
    generate_qr("https://github.com/LGKAI/STUDD", ASSETS_DIR / "qr_github_repo.png")
    generate_qr("https://wandb.ai/lgkai-hcmus/STUDD", ASSETS_DIR / "qr_wandb_project.png")
    print("=== HOÀN TẤT SINH TÀI NGUYÊN CANVA (300 DPI) ===")
