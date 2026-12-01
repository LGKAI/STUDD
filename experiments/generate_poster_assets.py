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
    """Vẽ sơ đồ cơ chế STUDD với ô gọn chặt, cỡ chữ cực lớn dễ đọc A2 & font toán học STIX (300 DPI)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
    })
    fig, ax = plt.subplots(figsize=(10.2, 3.05))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.05)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", lw=1.9):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="center",
                fontsize=12.6, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 0.36) / 2, body, ha="center", va="center",
                fontsize=11.6, color="#0F172A", linespacing=1.30)

    def draw_arrow(x1, y1, x2, y2, color="#475569", label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.33", color=color, lw=2.1),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom",
                    fontsize=10.6, fontweight="bold", color=color)

    # 4 hộp gọn chặt (height = 1.32) — chữ lớn lấp đầy hộp cân đối, không thừa khoảng trống
    box_y, box_h = 1.04, 1.32

    # Stage 1: Offline Fit (width 2.28)
    draw_box(
        0.08, box_y, 2.28, box_h,
        r"1. Offline Fit ($W$)",
        r"Train $T$ on $(X_W, y_W)$" + "\n"
        + r"$\hat{y}_T = T(X_W)$" + "\n"
        + r"Train $S$ on $(X_W, \hat{y}_T)$",
        fc="#EFF6FF", ec="#1D4ED8", title_color="#1E3A8A",
    )

    # Stage 2: Frozen Monitoring (width 2.58)
    draw_box(
        2.70, box_y, 2.58, box_h,
        "2. Frozen Monitoring",
        r"Stream $x_t$ (no $y_t$)" + "\n"
        + r"Both $T, S$ FROZEN" + "\n"
        + r"$L_t = \mathbb{I}(T(x_t) \neq S(x_t))$",
        fc="#F8FAFC", ec="#475569", title_color="#0F172A",
    )

    # Stage 3: Page-Hinkley (width 2.34)
    draw_box(
        5.72, box_y, 2.34, box_h,
        "3. Page–Hinkley",
        r"$m_t = \max(0,\, \alpha m_{t-1}$" + "\n"
        + r"$+\, L_t - \bar{L}_t - \delta)$" + "\n"
        + r"Alarm if $m_t > \lambda\ (50)$",
        fc="#FFFBEB", ec="#D97706", title_color="#92400E",
    )

    # Stage 4: Adaptive Retrain (gap 0.62 cho chữ Alarm thoáng đẹp!)
    draw_box(
        8.68, box_y, 1.44, box_h,
        "4. Adapt",
        r"Query $W$" + "\n"
        + r"true labels" + "\n"
        + r"Retrain $T, S$",
        fc="#F0FDF4", ec="#15803D", title_color="#166534",
    )

    mid_y = box_y + box_h / 2
    draw_arrow(2.41, mid_y, 2.65, mid_y)
    draw_arrow(5.33, mid_y, 5.67, mid_y, label=r"$L_t$")
    draw_arrow(8.11, mid_y, 8.63, mid_y, color="#15803D", label="Alarm")

    # 2 Callout badges gọn chặt, chữ lớn 11.2 pt
    w2_box = patches.FancyBboxPatch(
        (0.08, 0.08), 2.52, 0.68, boxstyle="round,pad=0.04,rounding_size=0.11",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.6,
    )
    ax.add_patch(w2_box)
    ax.text(1.34, 0.42,
            "WEAKNESS 2 (Sec. 5.6.2)\n"
            + r"$T=S \Rightarrow S \equiv T \Rightarrow L_t \equiv 0$",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#B91C1C", linespacing=1.25)
    ax.annotate("", xy=(1.22, box_y - 0.04), xytext=(1.22, 0.79),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#DC2626", lw=1.9))

    w1_box = patches.FancyBboxPatch(
        (2.74, 0.08), 3.16, 0.68, boxstyle="round,pad=0.04,rounding_size=0.11",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.6,
    )
    ax.add_patch(w1_box)
    ax.text(4.32, 0.42,
            r"WEAKNESS 1: $L_t$ ignores $Y_t$" + "\n"
            + r"$P(X)$ fixed $\Rightarrow\ \Delta\mathbb{E}[L_t] = 0$",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#B91C1C", linespacing=1.25)
    ax.annotate("", xy=(3.99, box_y - 0.04), xytext=(3.99, 0.79),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#DC2626", lw=1.9))

    # Feedback loop arrow cong lên trên
    ax.annotate(
        "", xy=(3.99, box_y + box_h + 0.06), xytext=(9.40, box_y + box_h + 0.06),
        arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.32", color="#15803D", lw=2.0, ls="--",
                        connectionstyle="arc3,rad=0.11"),
    )
    ax.text(6.70, 2.90, r"Reset PH & resume monitoring with updated $(T, S)$",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color="#15803D")

    plt.tight_layout(pad=0.15)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI] {out_path}")


def generate_math_equation_banners() -> None:
    """Sinh 2 banner công thức toán học chuẩn LaTeX STIX (300 DPI) cho Ô 2 và Ô 3 trên Poster."""
    plt.rcParams.update({
        "mathtext.fontset": "stix",
        "font.family": "STIXGeneral",
    })

    # Banner 1 (Box 2 — Weakness 1 Invariance Theorem)
    fig, ax = plt.subplots(figsize=(6.5, 0.82))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    box = patches.FancyBboxPatch(
        (0.08, 0.08), 9.84, 1.14,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(
        5.0, 0.65,
        r"$\mathbb{E}_{P_t}[L_t] = \int\,\mathbb{I}\!\left(T(x) \neq S(x)\right)\, dP_t(x)"
        r"\quad \Longrightarrow \quad"
        r"P_1(X) = P_0(X) \;\Rightarrow\; \Delta\mathbb{E}[L_t] = 0$",
        ha="center", va="center", fontsize=12.6, color="#991B1B",
    )
    p1 = ASSETS_DIR / "eq_poster_weakness1_invariance.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI Math Banner] {p1}")

    # Banner 2 (Box 3 — Weakness 2 Degenerate Mimicry Trap)
    fig, ax = plt.subplots(figsize=(6.5, 0.82))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.3)
    ax.axis("off")
    box = patches.FancyBboxPatch(
        (0.08, 0.08), 9.84, 1.14,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(
        5.0, 0.65,
        r"$S^* = \arg\max_{S}\;\kappa_{\mathrm{val}}\!\left(T(x),\, S(x)\right)"
        r"\;\Longrightarrow\;"
        r"S(x) \equiv T(x) \;\Rightarrow\; L_t \equiv 0\;\;(\mathrm{0\ alarms})$",
        ha="center", va="center", fontsize=12.4, color="#991B1B",
    )
    p2 = ASSETS_DIR / "eq_poster_weakness2_mimicry_trap.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI Math Banner] {p2}")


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
    generate_math_equation_banners()
    generate_strengths_chart(ASSETS_DIR / "fig_poster_strengths.png")
    generate_qr("https://github.com/LGKAI/STUDD", ASSETS_DIR / "qr_github_repo.png")
    generate_qr("https://wandb.ai/lgkai-hcmus/STUDD", ASSETS_DIR / "qr_wandb_project.png")
    print("=== HOÀN TẤT SINH TÀI NGUYÊN CANVA (300 DPI) ===")
