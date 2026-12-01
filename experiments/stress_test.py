"""Kịch bản Kiểm thử Chịu tải & Phản biện Lý thuyết (Empirical Demonstration — Lab 2 / Poster Cuối kỳ).

Hai thực nghiệm kiểm chứng trực tiếp 2 hạn chế lý thuyết cốt lõi của STUDD (Cerqueira et al., 2023):
    1. Stress Test 1 — Điểm mù trước Pure Real Concept Drift & Đối chứng Virtual Drift:
       - 1A (Assumption-violating data): Giữ nguyên 100% phân phối đầu vào P(X) = N(0, I_6),
         xoay siêu phẳng quyết định P(Y|X) theo góc θ ∈ {0°, 30°, 60°, 90°, 120°, 150°, 180°}.
         Chứng minh E[L_t] bất biến -> STUDD mù hoàn toàn (0 cảnh báo), Kappa sụp đổ như BL-st,
         trong khi SS phát hiện ngay và hồi phục.
       - 1B (Virtual Drift Control): Giữ nguyên P(Y|X), dịch chuyển P(X) trên các chiều nhiễu
         trực giao -> chứng minh STUDD phát báo động giả tốn nhãn dù hiệu năng không giảm.

    2. Stress Test 2 — Idempotent Mimicry Trap & Độ lệch năng lực cặp Teacher–Student:
       - Chạy ma trận 5×5 cặp Teacher × Student thuộc {RF, XGB, DT, LR, NB} (T=42, S=142)
         kèm cặp đối chứng RF/RF trùng seed (42/42) trên benchmark thật `InsectsAbrupt`
         (N = 5,325, W = 500).
       - Đo lường đồng thời Val Mimicry Fidelity (70/30 theo Mục 5.6.2), Online Mean L_t,
         Alarms, Kappa và Labeling Cost để khoanh vùng:
           (i) Vùng chết Over-mimicking (S(x) ≡ T(x) -> L_t ≡ 0 -> 0 alarms)
          (ii) Vùng tối ưu Heterogeneous (XGB/RF, RF/XGB)
         (iii) Vùng lệch năng lực (Capacity Mismatch: RF/LR, XGB/NB).

Chạy cục bộ (không cần mạng):
    .venv/bin/python experiments/stress_test.py

Chạy và đồng bộ lên Weights & Biases (tag riêng cho Lab 2):
    .venv/bin/python experiments/stress_test.py --wandb
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    evaluate_output_ks,
    evaluate_periodic_retrain_baseline,
    evaluate_static_baseline,
    evaluate_supervised_pht,
)
from src.detector import PageHinkley
from src.studd import STUDD, create_learner
from sklearn.base import clone


RESULTS_DIR = PROJECT_ROOT / "results" / "stress_test"
ASSETS_DIR = PROJECT_ROOT / "results" / "poster_assets"
INSECTS_ABRUPT_CSV = (
    PROJECT_ROOT / "data" / "dataset_huggingface" / "InsectsAbrupt" / "InsectsAbrupt.csv"
)

# Bảng màu học thuật nhất quán cho toàn bộ Poster
COLORS = {
    "STUDD": "#DC2626",   # Đỏ nhấn mạnh điểm yếu / hành vi STUDD
    "SS": "#1D4ED8",      # Xanh dương đậm cho đối chứng giám sát
    "BL-st": "#64748B",   # Xám cho baseline tĩnh
    "OS": "#D97706",      # Cam cho baseline không giám sát
    "GOOD": "#15803D",    # Xanh lá cho vùng tối ưu / giải pháp
    "NAVY": "#0F172A",
}


def generate_pure_real_drift_stream(
    theta_deg: float,
    n_samples: int = 8000,
    drift_point: int = 3000,
    n_features: int = 6,
    noise_std: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh luồng Pure Real Concept Drift: P(X) bất biến N(0, I_d), xoay P(Y|X) góc theta."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features)).astype(np.float32)

    w0 = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    w0 = w0 / np.linalg.norm(w0)
    # Vector đơn vị trực giao với w0 trong mặt phẳng (x0, x1)
    u_perp = np.array([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u_perp = u_perp / np.linalg.norm(u_perp)

    theta = np.deg2rad(theta_deg)
    w1 = np.cos(theta) * w0 + np.sin(theta) * u_perp

    eps = rng.normal(loc=0.0, scale=noise_std, size=n_samples)
    logits_pre = X[:drift_point] @ w0 + eps[:drift_point]
    logits_post = X[drift_point:] @ w1 + eps[drift_point:]
    y = np.concatenate([(logits_pre > 0).astype(np.int64), (logits_post > 0).astype(np.int64)])
    return X, y


def generate_virtual_drift_stream(
    shift_magnitude: float = 3.0,
    n_samples: int = 8000,
    drift_point: int = 3000,
    n_features: int = 6,
    noise_std: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sinh luồng Virtual Drift thuần túy: dịch chuyển P(X) song song biên quyết định (u_perp ⊥ w0), P(Y|X) bất biến 100%."""
    rng = np.random.default_rng(seed)
    X_pre = rng.normal(loc=0.0, scale=1.0, size=(drift_point, n_features))
    X_post = rng.normal(loc=0.0, scale=1.0, size=(n_samples - drift_point, n_features))

    w0 = np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    w0 = w0 / np.linalg.norm(w0)
    # Vector trực giao với w0 nằm ngay trong không gian đặc trưng (x0, x1):
    # w0^T (x + c * u_perp) = w0^T x  => P(Y|X) BẤT BIẾN TUYỆT ĐỐI!
    u_perp = np.array([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u_perp = u_perp / np.linalg.norm(u_perp)

    X_post = X_post + shift_magnitude * u_perp[None, :]
    X = np.vstack([X_pre, X_post]).astype(np.float32)

    eps = rng.normal(loc=0.0, scale=noise_std, size=n_samples)
    y = ((X @ w0) + eps > 0).astype(np.int64)
    return X, y


def evaluate_supervised_pht_post_alarm(
    X_stream: np.ndarray,
    y_stream: np.ndarray,
    base_model: Any,
    window_size: int = 500,
    delta: float = 0.001,
    threshold: float = 50.0,
) -> Dict[str, Any]:
    """Đối chứng giám sát SS với tái huấn luyện trên W mẫu hậu-báo-động (tránh lẫn nhãn cũ sau abrupt drift)."""
    n_total = len(X_stream)
    W = window_size
    model = clone(base_model).fit(X_stream[:W], y_stream[:W])
    det = PageHinkley(delta=delta, threshold=threshold)
    y_true_online = y_stream[W:]
    y_pred_online = np.zeros_like(y_true_online)
    alarms: List[int] = []

    t = W
    while t < n_total:
        pred = model.predict(X_stream[t : t + 1])[0]
        y_pred_online[t - W] = pred
        err = 1.0 if pred != y_stream[t] else 0.0
        fired, _ = det.update(err)
        if fired:
            alarms.append(t)
            # Gom W mẫu mới sau điểm báo động để thích nghi sạch khái niệm mới
            end_adapt = min(n_total, t + W)
            if end_adapt > t + 1:
                y_pred_online[t + 1 - W : end_adapt - W] = model.predict(X_stream[t + 1 : end_adapt])
            if end_adapt - t >= 20 and len(np.unique(y_stream[t:end_adapt])) >= 2:
                model = clone(base_model).fit(X_stream[t:end_adapt], y_stream[t:end_adapt])
            det.reset()
            t = end_adapt
            continue
        t += 1

    kappa = float(cohen_kappa_score(y_true_online, y_pred_online))
    return {
        "method": "SS-PostAdapt",
        "kappa": 0.0 if np.isnan(kappa) else kappa,
        "num_alarms": len(alarms),
        "labeling_cost": float(((1 + len(alarms)) * W) / n_total),
        "y_true_online": y_true_online,
        "y_pred_online": y_pred_online,
    }


def run_stress_test_1(
    seeds: Tuple[int, ...] = (42, 43, 44),
    angles: Tuple[int, ...] = (0, 30, 60, 90, 120, 150, 180),
    window_size: int = 500,
    drift_point: int = 3000,
    n_samples: int = 8000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy Stress Test 1A (Pure Real Drift sweep) và 1B (Virtual Drift control)."""
    print("\n=== STRESS TEST 1A: PURE REAL CONCEPT DRIFT (P(X) CỐ ĐỊNH, XOAY P(Y|X)) ===")
    rows_1a: List[Dict[str, Any]] = []
    online_drift_idx = drift_point - window_size

    for theta in angles:
        for seed in seeds:
            X, y = generate_pure_real_drift_stream(
                theta_deg=float(theta),
                n_samples=n_samples,
                drift_point=drift_point,
                seed=seed,
            )
            # Dùng cặp Heterogeneous tốt nhất (XGB/RF) để STUDD không bị lỗi Over-mimicking
            t_model = create_learner("XGB", random_state=seed, n_jobs=4)
            s_model = create_learner("RF", random_state=seed + 100, n_jobs=4)

            studd = STUDD(
                teacher_model=t_model,
                student_model=s_model,
                window_size=window_size,
                delta=0.001,
                threshold=50.0,
                random_state=seed,
            )
            res_studd = studd.evaluate_stream(X, y)
            res_ss = evaluate_supervised_pht_post_alarm(
                X, y, base_model=t_model, window_size=window_size,
                delta=0.001, threshold=50.0,
            )
            res_bl = evaluate_static_baseline(
                X, y, base_model=t_model, window_size=window_size, random_state=seed,
            )
            res_os = evaluate_output_ks(
                X, y, base_model=t_model, window_size=window_size,
                ks_alpha=0.001, mode="sliding", random_state=seed,
            )

            pre_mimic = float(np.mean(res_studd["mimic_losses"][:online_drift_idx]))
            post_mimic = float(np.mean(res_studd["mimic_losses"][online_drift_idx:]))

            for method_name, res in [
                ("STUDD", res_studd),
                ("SS", res_ss),
                ("BL-st", res_bl),
                ("OS", res_os),
            ]:
                y_true_post = res["y_true_online"][online_drift_idx:]
                y_pred_post = res["y_pred_online"][online_drift_idx:]
                post_kappa = float(cohen_kappa_score(y_true_post, y_pred_post))
                if np.isnan(post_kappa):
                    post_kappa = 0.0
                rows_1a.append({
                    "theta_deg": theta,
                    "seed": seed,
                    "method": method_name,
                    "overall_kappa": res["kappa"],
                    "post_drift_kappa": post_kappa,
                    "num_alarms": res["num_alarms"],
                    "labeling_cost": res["labeling_cost"],
                    "pre_drift_mimic_loss": pre_mimic if method_name == "STUDD" else np.nan,
                    "post_drift_mimic_loss": post_mimic if method_name == "STUDD" else np.nan,
                    "delta_mimic_loss": (post_mimic - pre_mimic) if method_name == "STUDD" else np.nan,
                })
        # In tóm tắt góc hiện tại
        sub = [r for r in rows_1a if r["theta_deg"] == theta]
        s_k = np.mean([r["post_drift_kappa"] for r in sub if r["method"] == "STUDD"])
        s_a = np.mean([r["num_alarms"] for r in sub if r["method"] == "STUDD"])
        ss_k = np.mean([r["post_drift_kappa"] for r in sub if r["method"] == "SS"])
        ss_a = np.mean([r["num_alarms"] for r in sub if r["method"] == "SS"])
        d_l = np.mean([r["delta_mimic_loss"] for r in sub if r["method"] == "STUDD"])
        print(
            f"  θ={theta:3d}° | STUDD Post-Kappa={s_k:+.3f} (Alarms={s_a:.1f}, ΔL={d_l:+.4f}) "
            f"| SS Post-Kappa={ss_k:+.3f} (Alarms={ss_a:.1f})"
        )

    df_1a = pd.DataFrame(rows_1a)

    print("\n=== STRESS TEST 1B: VIRTUAL DRIFT CONTROL (P(X) DỊCH CHUYỂN, P(Y|X) BẤT BIẾN) ===")
    rows_1b: List[Dict[str, Any]] = []
    for shift in (0.0, 1.5, 3.0, 4.5):
        for seed in seeds:
            X, y = generate_virtual_drift_stream(
                shift_magnitude=shift,
                n_samples=n_samples,
                drift_point=drift_point,
                seed=seed,
            )
            t_model = create_learner("XGB", random_state=seed, n_jobs=4)
            s_model = create_learner("RF", random_state=seed + 100, n_jobs=4)

            studd = STUDD(
                teacher_model=t_model,
                student_model=s_model,
                window_size=window_size,
                delta=0.001,
                threshold=50.0,
                random_state=seed,
            )
            res_studd = studd.evaluate_stream(X, y)
            res_ss = evaluate_supervised_pht(
                X, y, base_model=t_model, window_size=window_size,
                delta=0.001, threshold=50.0, l_access=1.0, l_delay=0,
                method_name="SS", random_state=seed,
            )
            res_bl = evaluate_static_baseline(
                X, y, base_model=t_model, window_size=window_size, random_state=seed,
            )
            pre_mimic = float(np.mean(res_studd["mimic_losses"][:online_drift_idx]))
            post_mimic = float(np.mean(res_studd["mimic_losses"][online_drift_idx:]))

            for method_name, res in [("STUDD", res_studd), ("SS", res_ss), ("BL-st", res_bl)]:
                y_true_post = res["y_true_online"][online_drift_idx:]
                y_pred_post = res["y_pred_online"][online_drift_idx:]
                post_kappa = float(cohen_kappa_score(y_true_post, y_pred_post))
                rows_1b.append({
                    "shift_magnitude": shift,
                    "seed": seed,
                    "method": method_name,
                    "overall_kappa": res["kappa"],
                    "post_drift_kappa": post_kappa,
                    "num_alarms": res["num_alarms"],
                    "labeling_cost": res["labeling_cost"],
                    "pre_drift_mimic_loss": pre_mimic if method_name == "STUDD" else np.nan,
                    "post_drift_mimic_loss": post_mimic if method_name == "STUDD" else np.nan,
                })
        sub = [r for r in rows_1b if r["shift_magnitude"] == shift]
        s_a = np.mean([r["num_alarms"] for r in sub if r["method"] == "STUDD"])
        s_c = np.mean([r["labeling_cost"] for r in sub if r["method"] == "STUDD"])
        ss_a = np.mean([r["num_alarms"] for r in sub if r["method"] == "SS"])
        s_k = np.mean([r["post_drift_kappa"] for r in sub if r["method"] == "STUDD"])
        print(
            f"  Shift={shift:.1f}σ | STUDD Alarms={s_a:.1f} (Cost={s_c:.3f}, Post-Kappa={s_k:.3f}) "
            f"| SS Alarms={ss_a:.1f}"
        )

    df_1b = pd.DataFrame(rows_1b)
    return df_1a, df_1b


def load_insects_abrupt_local() -> Tuple[np.ndarray, np.ndarray]:
    """Nạp trực tiếp benchmark thật InsectsAbrupt (N=5,325) từ snapshot cục bộ."""
    df = pd.read_csv(INSECTS_ABRUPT_CSV, low_memory=False)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    _, y = np.unique(df.iloc[:, -1].to_numpy(), return_inverse=True)
    return X, y.astype(np.int64)


def run_stress_test_2(window_size: int = 500) -> pd.DataFrame:
    """Chạy Stress Test 2: Ma trận 5×5 cặp Teacher–Student trên InsectsAbrupt."""
    print("\n=== STRESS TEST 2: MA TRẬN ABLATION 5×5 TEACHER–STUDENT TRÊN INSECTSABRUPT ===")
    X, y = load_insects_abrupt_local()
    print(f"  Loaded InsectsAbrupt: shape={X.shape}, classes={len(np.unique(y))}, W={window_size}")

    algos = ("RF", "XGB", "DT", "LR", "NB")
    split_idx = int(window_size * 0.7)
    X_tr, X_val = X[:split_idx], X[split_idx:window_size]
    y_tr = y[:split_idx]

    rows: List[Dict[str, Any]] = []

    # 25 cặp chuẩn (Teacher seed=42, Student seed=142) + 1 cặp RF/RF trùng seed (42/42)
    configs: List[Tuple[str, str, int, int, str]] = []
    for t_code in algos:
        for s_code in algos:
            configs.append((t_code, s_code, 42, 142, f"{t_code}/{s_code}"))
    configs.append(("RF", "RF", 42, 42, "RF/RF (same seed)"))

    for t_code, s_code, t_seed, s_seed, label in configs:
        # 1. Đo Val Mimicry Fidelity (70/30 theo Mục 5.6.2 bài báo)
        t_val_clf = create_learner(t_code, random_state=t_seed, n_jobs=4)
        t_val_clf.fit(X_tr, y_tr)
        yhat_tr = t_val_clf.predict(X_tr)
        yhat_val = t_val_clf.predict(X_val)

        s_val_clf = create_learner(s_code, random_state=s_seed, n_jobs=4)
        s_val_clf.fit(X_tr, yhat_tr)
        s_val_pred = s_val_clf.predict(X_val)
        val_mimic_kappa = float(cohen_kappa_score(yhat_val, s_val_pred))
        val_mimic_acc = float(np.mean(yhat_val == s_val_pred))

        # 2. Chạy toàn bộ luồng STUDD trên InsectsAbrupt
        t_stream = create_learner(t_code, random_state=t_seed, n_jobs=4)
        s_stream = create_learner(s_code, random_state=s_seed, n_jobs=4)
        studd = STUDD(
            teacher_model=t_stream,
            student_model=s_stream,
            window_size=window_size,
            delta=0.001,
            threshold=50.0,
            random_state=t_seed,
        )
        res = studd.evaluate_stream(X, y)

        # Baseline tĩnh của cùng Teacher để đo mức cải thiện nhờ phát hiện drift
        bl_res = evaluate_static_baseline(
            X, y, base_model=t_stream, window_size=window_size, random_state=t_seed,
        )

        same_family = t_code == s_code
        is_same_seed = t_seed == s_seed
        regime = (
            "Same-Family (Same Seed)"
            if (same_family and is_same_seed)
            else ("Same-Family (Diff Seed)" if same_family else "Heterogeneous")
        )

        rows.append({
            "pair_label": label,
            "teacher": t_code,
            "student": s_code,
            "teacher_seed": t_seed,
            "student_seed": s_seed,
            "regime": regime,
            "val_mimic_kappa": val_mimic_kappa,
            "val_mimic_acc": val_mimic_acc,
            "online_mean_mimic_loss": float(np.mean(res["mimic_losses"])),
            "num_alarms": int(res["num_alarms"]),
            "kappa": float(res["kappa"]),
            "bl_st_kappa": float(bl_res["kappa"]),
            "kappa_gain_vs_static": float(res["kappa"] - bl_res["kappa"]),
            "labeling_cost": float(res["labeling_cost"]),
        })
        print(
            f"  {label:18s} | ValFidelity={val_mimic_kappa:.3f} | "
            f"MeanL={np.mean(res['mimic_losses']):.3f} | Alarms={res['num_alarms']:2d} | "
            f"Kappa={res['kappa']:.4f} (ΔBL={res['kappa'] - bl_res['kappa']:+.4f})"
        )

    return pd.DataFrame(rows)


def plot_issue1_figure(df_1a: pd.DataFrame, df_1b: pd.DataFrame, out_path: Path) -> None:
    """Vẽ biểu đồ 300 DPI cho Vấn đề 1 (Pure Real Drift Degradation Curve + Virtual Drift Control)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel A: Degradation Curve (Pure Real Concept Drift) ---
    agg = (
        df_1a.groupby(["theta_deg", "method"])
        .agg(
            kappa_mean=("post_drift_kappa", "mean"),
            kappa_std=("post_drift_kappa", "std"),
            alarms_mean=("num_alarms", "mean"),
        )
        .reset_index()
    )

    styles = {
        "SS": {"color": COLORS["SS"], "marker": "o", "ls": "-", "lw": 2.6, "label": "SS (Supervised PH)"},
        "STUDD": {"color": COLORS["STUDD"], "marker": "s", "ls": "-", "lw": 2.8, "label": "STUDD (XGB/RF — Unsupervised)"},
        "BL-st": {"color": COLORS["BL-st"], "marker": "^", "ls": "--", "lw": 2.0, "label": "BL-st (Static, No Retrain)"},
        "OS": {"color": COLORS["OS"], "marker": "D", "ls": ":", "lw": 1.9, "label": "OS (Output KS Baseline)"},
    }

    for method in ("SS", "STUDD", "BL-st", "OS"):
        sub = agg[agg["method"] == method].sort_values("theta_deg")
        st = styles[method]
        ax1.plot(
            sub["theta_deg"], sub["kappa_mean"],
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            linewidth=st["lw"], markersize=6.5, label=st["label"], zorder=4 if method == "STUDD" else 3,
        )
        ax1.fill_between(
            sub["theta_deg"],
            sub["kappa_mean"] - sub["kappa_std"].fillna(0),
            sub["kappa_mean"] + sub["kappa_std"].fillna(0),
            color=st["color"], alpha=0.12,
        )

    ax1.axhline(0.0, color="#94A3B8", linestyle="-.", linewidth=0.9)
    # Chú thích nổi bật vùng mù của STUDD
    studd_180 = agg[(agg["method"] == "STUDD") & (agg["theta_deg"] == 180)].iloc[0]
    ss_180 = agg[(agg["method"] == "SS") & (agg["theta_deg"] == 180)].iloc[0]
    ax1.annotate(
        f"STUDD: 0 alarms ($\\Delta\\mathbb{{E}}[L_t] = -0.0005$)\nPost-Kappa $= {studd_180['kappa_mean']:+.2f}$\n(Identical to static BL-st!)",
        xy=(150, agg[(agg["method"] == "STUDD") & (agg["theta_deg"] == 150)]["kappa_mean"].values[0]),
        xytext=(100, -0.16),
        fontsize=8.9, fontweight="bold", color=COLORS["STUDD"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor=COLORS["STUDD"], lw=1.2),
        arrowprops=dict(arrowstyle="->", color=COLORS["STUDD"], lw=1.5),
    )
    ax1.annotate(
        f"SS detects & recovers\n(Post-Kappa $= {ss_180['kappa_mean']:+.2f}$)",
        xy=(180, ss_180["kappa_mean"]),
        xytext=(92, 0.34),
        fontsize=9.0, fontweight="bold", color=COLORS["SS"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EFF6FF", edgecolor=COLORS["SS"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=COLORS["SS"], lw=1.4),
    )

    ax1.set_title(r"(a) Pure Real Concept Drift: $P(X)$ Fixed, $P(Y \mid X)$ Rotated by $\theta$", fontsize=11.3, fontweight="bold", color=COLORS["NAVY"], pad=10)
    ax1.set_xlabel(r"Hyperplane Rotation Angle $\theta$ (degrees)", fontsize=10.3, fontweight="bold", color="#334155")
    ax1.set_ylabel("Post-Drift Cohen's Kappa", fontsize=10.3, fontweight="bold", color="#334155")
    ax1.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax1.set_ylim(-1.05, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.6)

    # --- Panel B: Mathematical Invariance Proof — E[L_t] Flat vs. True Error Exploding ---
    studd_sub = (
        df_1a[df_1a["method"] == "STUDD"]
        .groupby("theta_deg")
        .agg(
            pre_L=("pre_drift_mimic_loss", "mean"),
            post_L=("post_drift_mimic_loss", "mean"),
            post_kappa=("post_drift_kappa", "mean"),
        )
        .reset_index()
        .sort_values("theta_deg")
    )
    # True post-drift error rate ≈ (1 - post_kappa) / 2 for balanced binary classes
    est_true_err = (1.0 - studd_sub["post_kappa"]) / 2.0

    ax2.plot(
        studd_sub["theta_deg"], est_true_err,
        color=COLORS["SS"], marker="o", lw=2.6, markersize=6.5,
        label="Teacher True Error Rate (Post-Drift)",
    )
    ax2.plot(
        studd_sub["theta_deg"], studd_sub["post_L"],
        color=COLORS["STUDD"], marker="s", lw=2.8, markersize=6.5,
        label=r"STUDD Mimicry Loss $\mathbb{E}[L_t]$ (Post-Drift)",
    )
    ax2.plot(
        studd_sub["theta_deg"], studd_sub["pre_L"],
        color=COLORS["BL-st"], linestyle="--", lw=1.8,
        label=r"STUDD Mimicry Loss $\mathbb{E}[L_t]$ (Pre-Drift)",
    )

    ax2.annotate(
        f"$\\mathbb{{E}}[L_t]$ stays flat $\\approx {studd_sub['post_L'].mean():.3f}$\n($\\Delta\\bar{{L}} = -0.0005 \\Rightarrow$ PH cannot fire)",
        xy=(120, studd_sub["post_L"].mean()),
        xytext=(50, 0.23),
        fontsize=8.9, fontweight="bold", color=COLORS["STUDD"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FEF2F2", edgecolor=COLORS["STUDD"], lw=1.1),
        arrowprops=dict(arrowstyle="->", color=COLORS["STUDD"], lw=1.4),
    )

    ax2.set_title(r"(b) Surrogate Invariance: True Error Explodes, $\mathbb{E}[L_t]$ Flat", fontsize=11.3, fontweight="bold", color=COLORS["NAVY"], pad=10)
    ax2.set_xlabel(r"Hyperplane Rotation Angle $\theta$ (degrees)", fontsize=10.3, fontweight="bold", color="#334155")
    ax2.set_ylabel("Error / Disagreement Rate", fontsize=10.3, fontweight="bold", color="#334155")
    ax2.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax2.set_ylim(0.0, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.4)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI] {out_path}")


def plot_issue2_figure(df_2: pd.DataFrame, out_path: Path) -> None:
    """Vẽ biểu đồ 300 DPI cho Vấn đề 2 (Heatmap 5×5 T×S + Trade-off Fidelity vs. Kappa)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1.25]})
    fig.patch.set_facecolor("white")

    # --- Panel A: 5×5 Heatmap (Kappa + Alarms annotation) ---
    algos = ["RF", "XGB", "DT", "LR", "NB"]
    df_mat = df_2[df_2["student_seed"] == 142].copy()
    piv_kappa = df_mat.pivot(index="teacher", columns="student", values="kappa").reindex(index=algos, columns=algos)
    piv_alarms = df_mat.pivot(index="teacher", columns="student", values="num_alarms").reindex(index=algos, columns=algos)

    annot_labels = np.empty((len(algos), len(algos)), dtype=object)
    for i, t in enumerate(algos):
        for j, s in enumerate(algos):
            k_val = piv_kappa.loc[t, s]
            a_val = int(piv_alarms.loc[t, s])
            annot_labels[i, j] = f"{k_val:.2f}\n({a_val} alm)"

    sns.heatmap(
        piv_kappa, annot=annot_labels, fmt="", cmap="RdYlGn",
        vmin=0.35, vmax=0.82, linewidths=1.2, linecolor="white",
        cbar_kws={"label": "Cohen's Kappa (InsectsAbrupt)", "shrink": 0.9},
        annot_kws={"fontsize": 8.6, "fontweight": "bold"},
        ax=ax1,
    )
    # Viền đỏ trên đường chéo chính (Same-Family Pairs)
    for i in range(len(algos)):
        rect = patches.Rectangle((i, i), 1, 1, fill=False, edgecolor=COLORS["STUDD"], lw=2.3)
        ax1.add_patch(rect)

    ax1.set_title(r"(a) $5 \times 5$ Teacher $\times$ Student Ablation (InsectsAbrupt)", fontsize=11.2, fontweight="bold", color=COLORS["NAVY"], pad=10)
    ax1.set_xlabel(r"Student Model ($S$, seed $= 142$)", fontsize=10.2, fontweight="bold", color="#334155")
    ax1.set_ylabel(r"Teacher Model ($T$, seed $= 42$)", fontsize=10.2, fontweight="bold", color="#334155")

    # --- Panel B: Trade-off Scatter (Val Mimicry Fidelity vs. Overall Kappa) ---
    regime_style = {
        "Heterogeneous": {"color": COLORS["GOOD"], "marker": "o", "s": 90, "label": r"Heterogeneous ($T \neq S$)"},
        "Same-Family (Diff Seed)": {"color": COLORS["OS"], "marker": "s", "s": 100, "label": r"Same-Family ($T = S$, diff seed)"},
        "Same-Family (Same Seed)": {"color": COLORS["STUDD"], "marker": "X", "s": 140, "label": r"Same-Family ($T = S$, same seed 42/42)"},
    }

    # Tô vùng Dead Zone (Val Fidelity > 0.94 & 0 alarms)
    ax2.axvspan(0.935, 1.015, color="#FEE2E2", alpha=0.55, zorder=1)
    ax2.text(
        0.975, 0.405, "Over-Mimicking\nDead Zone\n(0 alarms)",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLORS["STUDD"],
    )

    for reg, st in regime_style.items():
        sub = df_2[df_2["regime"] == reg]
        ax2.scatter(
            sub["val_mimic_kappa"], sub["kappa"],
            c=st["color"], marker=st["marker"], s=st["s"],
            edgecolors="white", linewidth=0.9, label=st["label"], zorder=4,
        )

    # Ghi nhãn gọn, không chồng chéo cho các điểm tiêu biểu
    highlights = {
        "XGB/RF": (-98, 14),
        "RF/RF (same seed)": (-136, -3),
        "XGB/XGB": (-96, 12),
        "DT/DT": (-108, 18),
        "NB/NB": (-94, -2),
        "RF/LR": (-78, -16),
    }
    for pair_name, (dx, dy) in highlights.items():
        sub = df_2[df_2["pair_label"] == pair_name]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        short = "RF/RF (same)" if "same" in pair_name else pair_name
        txt = f"{short}: {row['kappa']:.2f} ({int(row['num_alarms'])} alm)"
        ax2.annotate(
            txt,
            xy=(row["val_mimic_kappa"], row["kappa"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=COLORS["NAVY"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.92, lw=0.8),
            arrowprops=dict(arrowstyle="-", color="#475569", lw=0.9),
            zorder=5,
        )

    ax2.set_title("(b) Val Mimicry Fidelity (Sec. 5.6.2) vs. Stream Kappa", fontsize=11.2, fontweight="bold", color=COLORS["NAVY"], pad=10)
    ax2.set_xlabel("70/30 Validation Mimicry Kappa (Selection Criterion)", fontsize=10.2, fontweight="bold", color="#334155")
    ax2.set_ylabel("Online Stream Cohen's Kappa", fontsize=10.2, fontweight="bold", color="#334155")
    ax2.set_xlim(0.32, 1.02)
    ax2.set_ylim(0.38, 0.86)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    plt.tight_layout(pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[Saved 300 DPI] {out_path}")


def log_to_wandb(
    df_1a: pd.DataFrame,
    df_1b: pd.DataFrame,
    df_2: pd.DataFrame,
    fig1_path: Path,
    fig2_path: Path,
    project: str = "STUDD",
    entity: str = "lgkai-hcmus",
) -> Dict[str, str]:
    """Đồng bộ từng thực nghiệm Lab 2 thành các run W&B riêng biệt (run-by-run + step charts)."""
    import wandb

    urls: Dict[str, str] = {}

    # --- Run 1: Stress Test 1A (Pure Real Concept Drift — step = theta_deg) ---
    run1a = wandb.init(
        project=project,
        entity=entity,
        name="lab2-stress1a-pure-real-drift",
        tags=["lab2-empirics", "stress-test-1a", "pure-real-drift", "poster"],
        config={
            "lab": "Lab 2 - Empirical Demonstration (Poster)",
            "experiment": "Stress Test 1A: Pure Real Concept Drift (P(X) fixed, P(Y|X) rotated)",
            "n_samples": 8000,
            "drift_point": 3000,
            "window_size": 500,
            "pair": "XGB/RF",
            "seeds": [42, 43, 44],
            "angles_deg": [0, 30, 60, 90, 120, 150, 180],
        },
        reinit="finish_previous",
    )
    agg_1a = (
        df_1a.groupby(["theta_deg", "method"])
        .agg(
            post_kappa=("post_drift_kappa", "mean"),
            overall_kappa=("overall_kappa", "mean"),
            alarms=("num_alarms", "mean"),
            cost=("labeling_cost", "mean"),
            pre_L=("pre_drift_mimic_loss", "mean"),
            post_L=("post_drift_mimic_loss", "mean"),
            delta_L=("delta_mimic_loss", "mean"),
        )
        .reset_index()
    )
    for theta in sorted(agg_1a["theta_deg"].unique()):
        step_log: Dict[str, Any] = {"theta_deg": int(theta)}
        for m in ("STUDD", "SS", "BL-st", "OS"):
            row = agg_1a[(agg_1a["theta_deg"] == theta) & (agg_1a["method"] == m)].iloc[0]
            step_log[f"post_kappa/{m}"] = float(row["post_kappa"])
            step_log[f"alarms/{m}"] = float(row["alarms"])
            if m == "STUDD":
                step_log["mimic_loss/pre_drift"] = float(row["pre_L"])
                step_log["mimic_loss/post_drift"] = float(row["post_L"])
                step_log["mimic_loss/delta"] = float(row["delta_L"])
                step_log["true_error_rate/teacher_post"] = float((1.0 - row["post_kappa"]) / 2.0)
        wandb.log(step_log, step=int(theta))

    wandb.log({
        "stress1a_table": wandb.Table(dataframe=df_1a),
        "fig_issue1_pure_real_drift": wandb.Image(str(fig1_path)),
    })
    urls["stress1a"] = f"https://wandb.ai/{entity}/{project}/runs/{run1a.id}"
    print(f"[W&B Run 1A] {run1a.id} -> {urls['stress1a']}")
    run1a.finish()

    # --- Run 2: Stress Test 1B (Virtual Drift Control — step = shift_idx) ---
    run1b = wandb.init(
        project=project,
        entity=entity,
        name="lab2-stress1b-virtual-drift-control",
        tags=["lab2-empirics", "stress-test-1b", "virtual-drift", "poster"],
        config={
            "lab": "Lab 2 - Empirical Demonstration (Poster)",
            "experiment": "Stress Test 1B: Boundary-Parallel Covariate Shift (P(Y|X) fixed)",
            "n_samples": 8000,
            "drift_point": 3000,
            "window_size": 500,
            "pair": "XGB/RF",
            "seeds": [42, 43, 44],
            "shifts_sigma": [0.0, 1.5, 3.0, 4.5],
        },
        reinit="finish_previous",
    )
    agg_1b = (
        df_1b.groupby(["shift_magnitude", "method"])
        .agg(
            post_kappa=("post_drift_kappa", "mean"),
            alarms=("num_alarms", "mean"),
            cost=("labeling_cost", "mean"),
        )
        .reset_index()
    )
    for idx, shift in enumerate(sorted(agg_1b["shift_magnitude"].unique())):
        step_log = {"shift_sigma": float(shift)}
        for m in ("STUDD", "SS", "BL-st"):
            row = agg_1b[(agg_1b["shift_magnitude"] == shift) & (agg_1b["method"] == m)].iloc[0]
            step_log[f"post_kappa/{m}"] = float(row["post_kappa"])
            step_log[f"alarms/{m}"] = float(row["alarms"])
            step_log[f"cost/{m}"] = float(row["cost"])
        wandb.log(step_log, step=idx)

    wandb.log({"stress1b_table": wandb.Table(dataframe=df_1b)})
    urls["stress1b"] = f"https://wandb.ai/{entity}/{project}/runs/{run1b.id}"
    print(f"[W&B Run 1B] {run1b.id} -> {urls['stress1b']}")
    run1b.finish()

    # --- Run 3: Stress Test 2 (5×5 Teacher–Student Matrix Ablation on InsectsAbrupt) ---
    run2 = wandb.init(
        project=project,
        entity=entity,
        name="lab2-stress2-ts-matrix-insectsabrupt",
        tags=["lab2-empirics", "stress-test-2", "mimicry-trap", "poster"],
        config={
            "lab": "Lab 2 - Empirical Demonstration (Poster)",
            "experiment": "Stress Test 2: 5x5 Teacher-Student Matrix Ablation on InsectsAbrupt",
            "dataset": "InsectsAbrupt",
            "n_samples": 5325,
            "window_size": 500,
            "algorithms": ["RF", "XGB", "DT", "LR", "NB"],
            "teacher_seed": 42,
            "student_seed": 142,
            "extra_same_seed_pair": "RF/RF (42/42)",
        },
        reinit="finish_previous",
    )
    same_zero = df_2[(df_2["teacher"] == df_2["student"]) & (df_2["num_alarms"] == 0)]
    best_row = df_2.sort_values("kappa", ascending=False).iloc[0]
    wandb.log({
        "summary/best_pair": str(best_row["pair_label"]),
        "summary/best_kappa": float(best_row["kappa"]),
        "summary/same_family_zero_alarm_count": int(len(same_zero)),
        "summary/xgb_xgb_kappa": float(df_2[df_2["pair_label"] == "XGB/XGB"]["kappa"].values[0]),
        "summary/xgb_rf_kappa": float(df_2[df_2["pair_label"] == "XGB/RF"]["kappa"].values[0]),
        "summary/dt_dt_kappa": float(df_2[df_2["pair_label"] == "DT/DT"]["kappa"].values[0]),
        "summary/rf_rf_same_seed_kappa": float(df_2[df_2["pair_label"] == "RF/RF (same seed)"]["kappa"].values[0]),
        "stress2_table": wandb.Table(dataframe=df_2),
        "fig_issue2_mimicry_trap": wandb.Image(str(fig2_path)),
    })
    urls["stress2"] = f"https://wandb.ai/{entity}/{project}/runs/{run2.id}"
    print(f"[W&B Run 2]  {run2.id} -> {urls['stress2']}")
    run2.finish()

    return urls


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Lab 2 Stress Tests cho Poster STUDD")
    parser.add_argument("--wandb", action="store_true", help="Đồng bộ kết quả lên W&B (tag lab2-empirics)")
    parser.add_argument("--plot-only", action="store_true", help="Chỉ vẽ lại biểu đồ từ CSV đã lưu")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        df_1a = pd.read_csv(RESULTS_DIR / "stress1a_pure_real_drift.csv")
        df_1b = pd.read_csv(RESULTS_DIR / "stress1b_virtual_drift_control.csv")
        df_2 = pd.read_csv(RESULTS_DIR / "stress2_ts_matrix_insectsabrupt.csv")
    else:
        df_1a, df_1b = run_stress_test_1()
        df_2 = run_stress_test_2()
        df_1a.to_csv(RESULTS_DIR / "stress1a_pure_real_drift.csv", index=False)
        df_1b.to_csv(RESULTS_DIR / "stress1b_virtual_drift_control.csv", index=False)
        df_2.to_csv(RESULTS_DIR / "stress2_ts_matrix_insectsabrupt.csv", index=False)

    fig1_path = ASSETS_DIR / "fig_poster_issue1_pure_real_drift.png"
    fig2_path = ASSETS_DIR / "fig_poster_issue2_mimicry_trap.png"
    plot_issue1_figure(df_1a, df_1b, fig1_path)
    plot_issue2_figure(df_2, fig2_path)

    summary = {
        "stress1a_studd_180deg_post_kappa": float(df_1a[(df_1a["theta_deg"] == 180) & (df_1a["method"] == "STUDD")]["post_drift_kappa"].mean()),
        "stress1a_studd_180deg_alarms": float(df_1a[(df_1a["theta_deg"] == 180) & (df_1a["method"] == "STUDD")]["num_alarms"].mean()),
        "stress1a_ss_180deg_post_kappa": float(df_1a[(df_1a["theta_deg"] == 180) & (df_1a["method"] == "SS")]["post_drift_kappa"].mean()),
        "stress1b_studd_4.5sigma_false_alarms": float(df_1b[(df_1b["shift_magnitude"] == 4.5) & (df_1b["method"] == "STUDD")]["num_alarms"].mean()),
        "stress2_best_pair": df_2.sort_values("kappa", ascending=False).iloc[0]["pair_label"],
        "stress2_best_kappa": float(df_2["kappa"].max()),
        "wandb_url": None,
    }

    if args.wandb:
        summary["wandb_url"] = log_to_wandb(df_1a, df_1b, df_2, fig1_path, fig2_path)

    with open(RESULTS_DIR / "stress_test_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== HOÀN TẤT LAB 2 STRESS TESTS ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
