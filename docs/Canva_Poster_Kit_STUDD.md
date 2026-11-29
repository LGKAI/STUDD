# Canva Poster Resource Kit — STUDD (Khổ A2 Dọc)

Tài liệu này gom **đầy đủ 100% tài nguyên (hình 300 DPI, bảng màu, cỡ chữ, nội dung copy-paste từng khung và mã W&B)** để bạn lên Canva thiết kế Poster Cuối kỳ (1 slide `.pptx`, khổ A2 dọc `42.0 cm × 59.4 cm`) nhanh, đẹp và bám sát chấm điểm Course Lab Book.

---

## 1. Thiết lập trang trên Canva (Bắt buộc)

1. Mở Canva → **Create a design** → **Custom size** → chọn đơn vị **`cm`** → nhập **`42` × `59.4`** (Portrait A2).
2. **Bảng màu thống nhất với toàn bộ biểu đồ đã xuất:**
   * **Header / Tiêu đề chính (Navy):** `#0F172A`
   * **Màu nhấn chính / Điểm mạnh / Đối chứng SS (Academic Blue):** `#1D4ED8` (nền nhạt `#EFF6FF`)
   * **Màu nhấn Điểm yếu / Lỗi STUDD (Alert Red):** `#DC2626` (nền nhạt `#FEF2F2`)
   * **Màu Giải pháp / Vùng tối ưu (Emerald Green):** `#15803D` (nền nhạt `#F0FDF4`)
   * **Nền khung nội dung (Light Slate):** `#F8FAFC` (viền `#CBD5E1`)
   * **Chữ thân bài:** `#1E293B` (chú thích phụ `#475569`)
3. **Font chữ & Cỡ chữ chuẩn A2 (đọc rõ ở khoảng cách 1m):**
   * Font: **`Inter`** hoặc **`Roboto`** (hỗ trợ tiếng Việt & ký hiệu toán tốt).
   * Tiêu đề chính Poster: **`48 – 54 pt`** (ExtraBold)
   * Tiêu đề khung lớn: **`24 – 28 pt`** (Bold)
   * Nội dung gạch đầu dòng: **`15 – 17 pt`** (Regular/SemiBold)
   * Chú thích biểu đồ & W&B Run ID: **`12 – 13 pt`**

---

## 2. Danh sách 6 file ảnh 300 DPI cần Upload lên Canva

Toàn bộ nằm trong thư mục `results/poster_assets/` — chỉ cần chọn cả 6 file kéo thả vào tab **Uploads** của Canva:

| # | Tên file (300 DPI PNG) | Vị trí đặt trên Poster |
| :---: | :--- | :--- |
| 1 | `fig_poster_architecture.png` | **Khối 1 (Trái):** Sơ đồ 4 bước STUDD + chỉ điểm 2 điểm yếu |
| 2 | `fig_poster_strengths.png` | **Khối 1 (Phải):** Biểu đồ #1 Labeling Efficiency (19 datasets) |
| 3 | `fig_poster_issue1_pure_real_drift.png` | **Cột Trái (Vấn đề 1):** Degradation Curve + Surrogate Invariance |
| 4 | `fig_poster_issue2_mimicry_trap.png` | **Cột Phải (Vấn đề 2):** Heatmap 5×5 `T×S` + Scatter Dead Zone |
| 5 | `qr_github_repo.png` | **Footer (Trái):** QR dẫn tới `https://github.com/LGKAI/STUDD` |
| 6 | `qr_wandb_project.png` | **Footer (Phải):** QR dẫn tới `https://wandb.ai/lgkai-hcmus/STUDD` |

---

## 3. Nội dung Copy-Paste từng khung lên Canva

### HEADER (8–10% chiều cao, nền `#0F172A`, chữ trắng)
* **Title:**
  > **When Mimicry Goes Blind: Critical Analysis & Stress Testing of STUDD**
* **Subtitle:**
  > *Evaluating Cerqueira et al. (Machine Learning, 2023) — Unsupervised Concept Drift Detection via Student–Teacher Learning*
* **Meta line:**
  > Nhóm [Điền tên & MSSV: Khoa · Khánh · Đạt] | Introduction to Machine Learning — HCMUS | Poster Workshop

---

### KHỐI 1: MECHANISM & 3 PROVEN STRENGTHS (18% chiều cao)
* **Bên trái (58% chiều rộng):** Chèn ảnh `fig_poster_architecture.png`
* **Bên phải (40% chiều rộng):** Chèn ảnh `fig_poster_strengths.png` + 3 gạch đầu dòng ngắn gọn ngay dưới:
  * **#1 Label Efficiency:** Ranks #2 in labeling cost (`3.45` vs. paper `3.37`) and **#1 in Labeling Efficiency** (`Mean = 0.717`, `Median = 1.000` across 19 benchmarks — *W&B `5nfgcfv6`*).
  * **Zero False Alarms:** Achieves **`FAR = 0.000`** on Table 5 (matching paper `0.00` — *W&B `he47zwzd`*), avoiding wasted labeling budgets on stationary streams.
  * **Model-Agnostic & Low-Label Resilience:** Works with any batch classifier (`RF`, `XGB`, `DT`, `LR`, `SVC`, `NB`, `RC`); strongest under extreme label scarcity (`l_access = 1%`: Avg Rank **`3.53`** vs. `4.74` at `50%`; Mean Kappa `0.5166`, `-0.15%` vs. paper — *W&B `3qfje87x`*).

---

### CỘT TRÁI — VẤN ĐỀ 1 (48% chiều cao, viền nhấn `#DC2626`)
* **Tiêu đề khung:**
  > **Weakness 1: Structural Blind Spot to Pure Real Concept Drift**
* **1. Theoretical Critique (Hidden Assumption & Surrogate Objective):**
  * STUDD advertises unsupervised *Concept Drift* detection ($P(X, Y) = P(X)P(Y \mid X)$), yet its surrogate objective monitors mimicry loss $L_t = \mathbb{I}(T(x_t) \neq S(x_t))$ with **both $T$ and $S$ frozen**.
  * Because $L_t$ depends **only on $x_t$** and is completely independent of $Y_t$:
    $$\mathbb{E}_{P_t}[L_t] = \int \mathbb{I}(T(x) \neq S(x)) \, dP_t(x)$$
  * Under **Pure Real Concept Drift** ($P_1(X) = P_0(X)$, $P_1(Y \mid X) \neq P_0(Y \mid X)$), $\Delta\mathbb{E}[L_t] = 0$ identically $\Rightarrow$ Page–Hinkley is **mathematically blind**. STUDD is a *boundary covariate-shift detector*, not a general real-drift detector.
* **2. Empirical Demonstration (Chèn ảnh `fig_poster_issue1_pure_real_drift.png`):**
  * **Setup:** $N = 8,000$, $W = 500$, $X_t \sim \mathcal{N}(0, I_6)$ fixed, hyperplane $P(Y \mid X)$ rotated by $\theta \in [0^\circ, 180^\circ]$ at $t = 3,000$ (`XGB/RF`, 3 seeds `42–44`).
  * **Result:** Across all $\theta \in [30^\circ, 180^\circ]$, STUDD fires **`0.0` alarms** with flat $\mathbb{E}[L_t] \approx 0.043$ ($\Delta\bar{L} = -0.0005$). At $\theta = 180^\circ$, Post-Drift Kappa collapses to **`-0.83`** (identical to static `BL-st`), while supervised `SS` detects immediately and recovers to **`+0.64`** (`+1.47` gap).
  * **Traceability:** *W&B Run `lmakbofe` (tags: `lab2-empirics`, `stress-test-1a`, `pure-real-drift`, `poster`).*

---

### CỘT PHẢI — VẤN ĐỀ 2 (48% chiều cao, viền nhấn `#DC2626`)
* **Tiêu đề khung:**
  > **Weakness 2: Idempotent Mimicry Trap & Capacity Mismatch**
* **1. Theoretical Critique (Degenerate Surrogate Solution):**
  * STUDD requires $S$ to match $T$ *in-distribution* ($L_t \approx 0$) yet **disagree** with $T$ *out-of-distribution* when drift occurs.
  * However, **Sec. 5.6.2** selects $S$ solely by maximizing 70/30 validation mimicry Kappa.
  * **Failure Mode:** Deterministic/same-family pairs (`XGB/XGB`, `DT/DT`, `NB/NB`, or same-seed `RF/RF`) yield a degenerate solution $S(x) \equiv T(x)$ everywhere $\Rightarrow L_t \equiv 0$ **even under strong covariate shift**, permanently disabling Page–Hinkley.
* **2. Empirical Demonstration (Chèn ảnh `fig_poster_issue2_mimicry_trap.png`):**
  * **5×5 Ablation on Real Benchmark (`InsectsAbrupt`, $N=5,325, W=500$):**
    * **Over-Mimicking Dead Zone:** `XGB/XGB` (`ValFidelity = 1.000`), `RF/RF same seed` (`1.000`), `NB/NB` (`0.941`), `DT/DT` (`0.883`) all fire **`0` alarms** ($\Delta\text{Kappa vs. static} = 0.000$).
    * **Optimal Heterogeneous Zone:** **`XGB/RF`** (`ValFidelity = 0.932`) fires `1` alarm and achieves the **#1 highest Kappa (`0.8031`, `+0.185` over `XGB/XGB`)** — yet Sec. 5.6.2 rejects it in favor of `XGB/XGB`!
    * **Cross-Dataset Evidence (*W&B `yiouyosl`*):** Separating `RF/RF` seed (`42/42 → 42/142`) rescues `InsectsAbrupt` (`0.577 → 0.779`), but deterministic `DT/DT` (`Poker`, `0.296` vs. `SS 0.766`) and `XGB/XGB` (`Arabic`) remain trapped at `0` alarms.
  * **Traceability:** *W&B Runs `9ejkapca` (Lab 2 matrix, tag `lab2-empirics`) & `yiouyosl` (Lab 1–2 seed ablation).*

---

### KHỐI 3: FUTURE DIRECTIONS (14% chiều cao, 2 cột xanh lá `#F0FDF4`, viền `#15803D`)
* **Trái (Giải quyết Weakness 1):**
  > **Direction 1: Hybrid Active-Auditing Trigger**  
  > Pair STUDD's unsupervised stream monitor with a tiny fixed-budget active label audit (e.g., querying `1–2%` of near-boundary/uncertain samples) to directly track true error on $P(Y \mid X)$ even when $P(X)$ is stationary.
* **Phải (Giải quyết Weakness 2):**
  > **Direction 2: Diversity-Constrained Student Selection**  
  > Replace pure fidelity maximization (Sec. 5.6.2) with a **heterogeneous family constraint** ($S \notin \text{family}(T)$, e.g., `XGB/RF`) or controlled regularization/subsampling so $S$ preserves in-distribution fidelity while guaranteeing out-of-distribution disagreement $> 0$.

---

### FOOTER (8% chiều cao, nền `#F1F5F9`)
* **Trái:** Chèn `qr_github_repo.png` + chữ: `GitHub Repo: github.com/LGKAI/STUDD`
* **Giữa:**
  > *Additional Proven Weakness (#3 — Page–Hinkley `max(0)` clamp & `W=2000` vs. `W=1000` protocol sensitivity, W&B `yiouyosl`) is documented with full evidence in the repository `README.md`.*
* **Phải:** Chèn `qr_wandb_project.png` + chữ: `W&B Lab 2: lmakbofe · j3cut8xe · 9ejkapca (lgkai-hcmus/STUDD)`

---

## 4. Checklist xuất file từ Canva trước khi nộp Moodle (Quan trọng!)

1. Trên Canva chọn **Share → Download → Microsoft PowerPoint (`.pptx`)** (hoặc tải **PNG 300 DPI** làm nền tĩnh rồi chèn text/biểu đồ trong PowerPoint nếu muốn tránh tuyệt đối lỗi font).
2. **BẮT BUỘC mở file `.pptx` bằng Microsoft PowerPoint** để kiểm tra:
   * Đúng **1 slide duy nhất**, khổ **A2 dọc (`42.0 cm × 59.4 cm`)**.
   * Không bị nhảy font tiếng Việt, không vỡ khung chữ, không mất ký hiệu toán ($\theta, \mathbb{E}, \Delta, \neq, \equiv$).
   * Bật **Embed fonts in the file** khi lưu lại thành `ID.pptx`.
3. Xuất thử ra PDF, zoom 100% kiểm tra độ nét của cả 4 biểu đồ và 2 mã QR (quét thử QR bằng điện thoại!).
