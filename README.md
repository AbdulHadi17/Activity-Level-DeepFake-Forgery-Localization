# GI-Forensics: Generator-Invariant Activity-Level Forgery Localization with Frozen Foundation-Model Features

**National University of Sciences and Technology (NUST) — Deep Learning Semester Project**

| Group Member | CMS ID | Primary Contributions |
| :--- | :---: | :--- |
| **Abdul Hadi Saqib** | `467626` | Pipeline orchestration, M1–M7 architecture patching, B→A sweeps, Kaggle M11 & M9/M10 verification |
| **Muhammad Ahmad Raza** | `466747` | Environment & Kaggle GPU runs (Intra, Open-World Vidu, LOGO, Multi-Expert, Demo & Probe runs) |
| **Daud Shafi Khan** | `455901` | Shared Google Drive feature staging, A→B cross-domain training & evaluation runs, validation checks |

Built on top of **ActivityForensics (CVPR 2026)** (`ActivityForensics/activityforensics`, pinned commit `8717fdbe20ef973c9ef079542a027cf15ef9773a`).

---

## 1. Overview & Motivation

Modern video generative models (`Wan`, `SciFi`, `VACE-1.3B`, `FCVG`, `LTX`, `Vidu`) can re-synthesize short temporal intervals of a real video so that a person performs a different action while keeping facial identity, lighting, and background authentic. Unlike face-swap deepfakes, these **activity-level forgeries** evade frame-level face detectors and require predicting exact temporal start/end intervals `[t_start, t_end]` in untrimmed videos.

On the ActivityForensics benchmark, strong localizers (`ActionFormer`, `TADiff`) suffer severe cross-generator degradation (especially **Domain B→A**: `FCVG+LTX` → `Wan+SciFi+VACE`). **GI-Forensics** investigates whether **Forged-Frames-Only Masked Gradient Reversal (GRL)** and low-level vision/motion backbones (`DINOv2`, `RAFT`) reduce generator-fingerprint overfitting and improve unseen-generator localization.

---

## 2. Key Contributions & Methodology

1. **Leak-Free Audit & Deterministic Protocol Splits:**
   - Caught a **181-video source-ID overlap** between official `test@fcvg`/`test@ltx` and Target A (`test@wan`, `test@scifi`, `test@vace-1.3B`), plus `out_domain` checkpoint selection in upstream `train.py`.
   - Constructed deterministic SHA-256 `10%` source-ID holdout splits (`m5-btoa-v1`, `m8-atob`, `m8-intra`, `m11-logo-scifi`) with strict `in_domain` validation selection (`best_source.pt`).
2. **Forged-Frames-Only Masked GRL:**
   - Attaches a generator-ID adversary (`Conv1d(256→128→K)` or 4-expert `MultiExpertGRLHead`) via `GradientReversalFunction` onto post-refinement `fpn_feats[0]` (`[B, 256, 192]`).
   - Masks the adversarial cross-entropy strictly to **valid temporal points inside ground-truth forged segments** (`pt_mask = valid_pts & in_gt_segment & 0 <= gen_id < K`), preventing authentic background frames and padding from corrupting real-vs-fake boundaries.
   - Ramps reversal strength via DANN annealing: `α(p) = α_max · (2 / (1 + exp(-10p)) - 1)`, with **0.0 ms inference overhead** (`grl_head` skipped at test time).
3. **Empirical Generator-Leakage & Backbone Analysis:**
   - Quantified generator-ID separability before and after GRL (`97.60% → 50.0%` chance) and benchmarked `CLIP ViT-L/14` vs. `DINOv2 ViT-S/14` vs. `RAFT-Small` optical flow on a matched 40-video raw `.mp4` subset.

---

## 3. Hypotheses Validation Scorecard

| Hypothesis | Status | Verified Empirical Verdict |
| :--- | :--- | :--- |
| **H1:** Masked GRL invariance narrows the cross-generator gap. | **Confirmed (Scoped)** | Improves `TADiff` on **B→A** (`+0.86` mAP, `+1.71` AP@0.95), **Open-World Vidu** (`+1.31` mAP, `+3.05` AP@0.95), and **LOGO SciFi AP@0.95** (`+0.76`); degrades **A→B** (`-2.66`) and **ActionFormer+GRL** (`-2.58`). |
| **H2:** Frozen DINO features reduce semantic generator bias. | **Verified via Probe** | On 40 matched raw `.mp4` videos, `DINOv2 ViT-S/14` drops generator leakage from `99.89%` (CLIP) to `79.21%` Linear / `83.17%` MLP (`8,375.1 ms/video`). Full-dataset retraining deferred due to `>100 GB` raw video scale. |
| **H3:** Frozen RAFT optical flow provides generator-invariant motion cues. | **Verified via Probe** | `RAFT-Small` (`8-d` flow stats) achieves near-chance `62.79%` Linear / `60.53%` MLP leakage (`2,099.6 ms/video`), confirming motion cues carry minimal generator fingerprints compared to RGB CLIP features. |

---

## 4. Complete Experimental Results

### 4.1 Core `B→A` 2×2 Matrix & `α_max` Sweep (`FCVG+LTX` → `Wan+SciFi+VACE`, 35 Epochs)

| Model Variant | Src Val mAP | Target-A mAP | Target-A AP@0.95 | Target-A mAR | Probe Lin / MLP (Pt) | Probe Vid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ActionFormer` (Baseline) | 72.95% | 34.08% | 9.83% | 47.42% | 96.98% / 97.01% | 98.12% |
| `ActionFormer + GRL (α=0.1)` | 70.22% | 31.50% (`-2.58`) | 8.42% | 46.68% | 98.06% / 98.27% | 98.75% |
| `TADiff` (Baseline) | 75.06% | 38.32% | 13.57% | 51.04% | 97.42% / 97.60% | 98.12% |
| `TADiff + GRL (α=0.1)` | 74.30% | 38.83% (`+0.51`) | 12.95% | 50.71% | 97.70% / 97.60% | 98.12% |
| **`TADiff + GRL (α=0.5)`** | **75.32%** | **39.18% (`+0.86`)** | **15.28% (`+1.71`)** | **51.60% (`+0.56`)** | 89.10% / 92.46% | 95.85% |
| `TADiff + GRL (α=1.0)` | 75.11% | 38.48% (`+0.16`) | 13.86% (`+0.29`) | 51.21% | **50.00% / 50.00%** | **50.00%** |

### 4.2 Reverse Cross-Domain `A→B` (`Wan+SciFi+VACE` → `FCVG+LTX`, 35 Epochs)

| Model | Src Val mAP | Target-B mAP | Target-B AP@0.95 | Target-B mAR |
| :--- | :---: | :---: | :---: | :---: |
| `TADiff` (Baseline) | 68.29% | **67.09%** | **38.94%** | **73.13%** |
| `TADiff + GRL (α=0.5)` | 68.42% | 64.43% (`-2.66`) | 33.07% (`-5.87`) | 71.92% (`-1.21`) |

### 4.3 Full-Open-Set Intra-Domain & Open-World `Vidu` (5 Source Generators, 35 Epochs)

| Model & Protocol | mAP | mAP@0.75 | mAP@0.85 | mAP@0.95 | AR@1 | AR@5 | AR@10 | mAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TADiff` — Intra (5 Seen) | 72.98% | 85.50% | 79.98% | 53.46% | 65.70% | 80.55% | 81.99% | 76.08% |
| **`TADiff + GRL (α=0.5)` — Intra** | **73.10%** | **85.87%** | 79.75% | **53.68%** | 65.47% | 80.12% | 81.86% | 75.82% |
| `TADiff` — Open-World `Vidu` | 79.76% | 89.50% | **86.56%** | 63.21% | 83.40% | 85.16% | 85.53% | 84.70% |
| **`TADiff + GRL (α=0.5)` — Open-World `Vidu`** | **81.07%** | **91.08%** | 85.87% | **66.26%** | **83.52%** | 85.16% | **86.16%** | **84.95%** |

### 4.4 Leave-One-Generator-Out (`LOGO`, Held-Out `SciFi`) & `B→A` Multi-Expert Ablation (20 Epochs)

| Experiment & Variant | mAP | mAP@0.75 | mAP@0.85 | mAP@0.95 | AR@1 | AR@5 | AR@10 | mAR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LOGO (SciFi)` — `TADiff` | **38.31%** | 54.03% | 44.25% | 16.67% | 36.48% | 55.27% | 57.31% | 49.69% |
| `LOGO (SciFi)` — `TADiff + GRL (α=0.5)` | 37.03% | 52.22% | 41.44% | **17.43% (`+0.76`)** | **36.73%** | 52.64% | 55.02% | 48.13% |
| `B→A` Multi-Expert GRL (`E=4, α=0.5`) | 37.56% | 56.93% | 44.33% | 11.40% | 42.05% | 54.21% | 56.66% | 50.97% |

### 4.5 M9/M10 Matched-Subset Raw-Video Probe (`40` `.mp4` Videos: `20 FCVG` vs. `20 LTX`)

| Feature Representation | Dims | Linear Bal. Acc | MLP Bal. Acc | Extraction Latency |
| :--- | :---: | :---: | :---: | :---: |
| `CLIP ViT-L/14` (Released Features) | `768-d` | 99.89% | 99.78% | Pre-extracted |
| `DINOv2 ViT-S/14` (`vit_small_patch14_dinov2.lvd142m`) | `384-d` | 79.21% | 83.17% | `8,375.1 ms / video` |
| **`RAFT-Small` Optical Flow** (`Raft_Small_Weights.DEFAULT`) | `8-d` | **62.79%** | **60.53%** | **`2,099.6 ms / video`** |
| `CLIP + RAFT` Concatenation (No GRL) | `776-d` | 99.89% | 99.66% | Pre + `2.1s / video` |

### 4.6 Qualitative Localization Demo on Unseen Commercial `Vidu`

![Qualitative Timeline Demo on Unseen Commercial Vidu](results/m11_qualitative_demo.png)

*In Samples 1–3, both `TADiff` and `TADiff + GRL (α=0.5)` tightly bracket ground truth (`1.00` confidence). In the challenging 38.8s Sample 4, baseline `TADiff` predicts a false region (`~12.2s–24.6s`) with zero ground-truth overlap, whereas `Ours (GRL)` localizes the true early forged segment overlapping ground truth (`~3.5s–9.5s`).*

---

## 5. Repository Structure

```text
Activity-Level-DeepFake-Forgery-Localization/
├── README.md                                  # Complete project documentation
├── GI_Forensics_Final_Report_Reference.pdf    # 11-page comprehensive final report dossier
├── GI_Forensics_Project_Handoff_Guide.pdf     # Onboarding & project handoff guide
├── GI_Forensics_Implementation_Plan_Lean.md   # Milestone specification (M1–M11)
├── configs/
│   ├── m5_btoa_actionformer.yaml              # B→A ActionFormer baseline (denoise_steps=0)
│   ├── m5_btoa_tadiff.yaml                    # B→A TADiff baseline (denoise_steps=3)
│   ├── m7_btoa_actionformer_grl.yaml          # B→A ActionFormer + Masked GRL
│   └── m7_btoa_tadiff_grl.yaml                # B→A TADiff + Masked GRL
├── patches/
│   └── m5_btoa_training.patch                 # Single-GPU patch, atomic resume & source-only val
├── notebooks/
│   ├── 00_colab.ipynb – 02_tadiff_smoke.ipynb # M1–M4 setup, HF feat.zip staging, smoke run
│   ├── 03_m5_trace.ipynb – 08_m5_eval_btoa.ipynb # Tensor trace, leak-free split, B→A baselines
│   ├── 09_m6_grl_and_probe.ipynb              # Autograd check & pre-GRL probe (97.60%)
│   ├── 10_m7_grl_smoke.ipynb                  # Masked GRL CUDA verification (PASS 1–3)
│   ├── 11_m8_core_btoa_train.ipynb            # B→A 2×2 + alpha sweep training
│   ├── 12_m8_eval_probe_tsne.ipynb            # B→A evaluation, post-GRL probes & t-SNE
│   ├── 13_m8_atob_and_raw_check.ipynb         # Reverse A→B training/eval & HF storage audit
│   ├── 14_m11_intra_openworld_logo.ipynb      # Colab: Intra, Open-World Vidu, LOGO & Multi-Expert
│   ├── 14_kaggle_m11_intra_openworld_logo.ipynb # Kaggle fast edition (zero Drive dependency)
│   └── 15_m9_m10_dinov3_raft_and_demo.ipynb   # DINOv2 + RAFT pipeline & qualitative demo
└── results/
    ├── m8-intra/m11_intra_openworld_results.json
    ├── m5-btoa/m11_multiexpert_results.json
    ├── m11_logo_results.json
    ├── m9_m10_subset_probe.json
    └── m11_qualitative_demo.png
```

---

## 6. Setup & Reproduction Instructions

### 6.1 Prerequisites
- **Hardware:** Single CUDA GPU with ≥12 GB VRAM (tested on Google Colab **T4 15 GB** and Kaggle **P100 / T4**; peak training VRAM at `batch_size=32` is `1.24 GB`).
- **Storage:** ~3 GB free space for pre-extracted CLIP features (`feat.zip` = `1.93 GB`) and checkpoints (`~124 MB` each).
- **Important OS Note:** Upstream `ActivityForensics` builds a Linux C++/CUDA NMS extension (`libs/utils/setup.py`). Run all training/evaluation on **Google Colab** or **Kaggle** (Linux + CUDA) rather than building CUDA extensions locally on Windows.

---

### 6.2 Option A — Fast Setup on Kaggle (Recommended, No Google Drive Needed)
1. Create a new Kaggle Notebook and enable **Accelerator → GPU (T4 or P100)** and **Internet → On** in the right-hand Settings panel.
2. Upload or import [`notebooks/14_kaggle_m11_intra_openworld_logo.ipynb`](notebooks/14_kaggle_m11_intra_openworld_logo.ipynb).
3. Run **Cell 1 (Setup)**:
   - Clones `ActivityForensics/activityforensics` at pinned commit `8717fdbe20ef973c9ef079542a027cf15ef9773a`.
   - Downloads `feat.zip` (`1.93 GB`) and `annot.zip` (`144 KB`) directly from Hugging Face into `/kaggle/working/GI-Forensics/`.
   - Applies all Masked GRL, `MultiExpertGRLHead`, DANN annealing, and source-only checkpoint patches cleanly in a git worktree (`activityforensics-m11`).
   - Compiles the C++ NMS extension (`python setup.py build_ext --inplace` inside `libs/utils`) and installs `terminaltables`.
4. Run **Cells 2–4** (`Intra + Open-World Vidu`, `LOGO SciFi`, and `Multi-Expert GRL Ablation`).
5. Download your generated `.json` / `.png` / `.pt` files from `/kaggle/working/GI-Forensics/` before closing the session.

---

### 6.3 Option B — Google Colab + Google Drive Setup (via Browser or VS Code)
1. **Clone this repository locally** (if editing or running from VS Code):
   ```bash
   git clone https://github.com/AbdulHadi17/Activity-Level-DeepFake-Forgery-Localization.git
   cd Activity-Level-DeepFake-Forgery-Localization
   ```
   *(Optional VS Code remote execution: install the official **Google Colab** VS Code extension, open any notebook in `notebooks/`, click **Select Kernel → Colab → GPU T4**).*
2. **Initialize Drive & Environment (`notebooks/00_colab.ipynb` – `02_tadiff_smoke.ipynb`):**
   - Select a **GPU (T4)** runtime, mount Google Drive (`/content/drive/MyDrive/GI-Forensics`), and stage `feat.zip` (`1.93 GB`) + `annot.zip` from Hugging Face.
   - Verify CUDA + compiled NMS extension (`libs/utils/setup.py build_ext --inplace`).
3. **Run Milestones in Order:**
   - **Baselines (`M5`):** Run `notebooks/04_m5_source_split.ipynb` (creates leak-free SHA-256 `m5-btoa-v1` splits), then `06_m5_tadiff_btoa.ipynb`, `07_m5_actionformer_btoa.ipynb`, and `08_m5_eval_btoa.ipynb`.
   - **Probes & GRL Verification (`M6`–`M7`):** Run `notebooks/09_m6_grl_and_probe.ipynb` and `10_m7_grl_smoke.ipynb`.
   - **Core `B→A` Matrix & `α` Sweep (`M8`):** Run `notebooks/11_m8_core_btoa_train.ipynb` followed by `12_m8_eval_probe_tsne.ipynb`.
   - **Reverse `A→B` (`M8`):** Run `notebooks/13_m8_atob_and_raw_check.ipynb`.
   - **DINOv2 + RAFT Probe & Qualitative Demo (`M9`–`M11`):** Run `notebooks/15_m9_m10_dinov3_raft_and_demo.ipynb` (installs `timm` and downloads 40 small `<15 MB` raw `.mp4` clips from Hugging Face `video/03_fcvg` and `video/05_ltx`).

---

### 6.4 Manual CLI Training Command (Inside Patched Worktree)
Once the patched worktree (`activityforensics-m7` or `activityforensics-m11`) and compiled `libs/utils` are ready:
```bash
PYTHONPATH=libs/utils python train.py \
  --config configs/m7_btoa_tadiff_grl.yaml \
  --output /path/to/checkpoints/tadiff_grl_a0.5
```
To resume from an interrupted run, append `--resume /path/to/checkpoints/tadiff_grl_a0.5/last.pt`.

---

## 7. Limitations & Future Work

- **B→A Gain vs. Initial Proposal Target:** Removing generator identity inside semantic CLIP features (`97.6% → 50.0%` probe) yielded `+0.86` mAP / `+1.71` AP@0.95 on B→A, showing that adversarial alignment on CLIP alone cannot replace low-level spatial/motion cues.
- **M9/M10 Raw-Video Scope:** Full raw `.mp4` videos exceed 100 GB, so DINOv2 and RAFT were benchmarked on a 40-video matched subset; training a joint `CLIP + DINOv2 + RAFT + Masked GRL` adapter on A100/V100 hardware is the immediate next step.
- **LOGO & Multi-Seed Expansion:** Remaining LOGO folds (`wan`, `vace-1.3B`, `fcvg`, `ltx`) and multi-seed runs can be launched directly by updating `LOGO_HELD_OUT` in `14_kaggle_m11_intra_openworld_logo.ipynb`.

---

## 8. References

1. P. Bao, A. Luo, G. Pan, A. C. Kot, and X. Jiang, *"ActivityForensics: A Comprehensive Benchmark for Localizing Manipulated Activity in Videos,"* CVPR 2026 (`arXiv:2604.03819`).
2. C.-L. Zhang, J. Wu, and Y. Li, *"ActionFormer: Localizing Moments of Actions with Transformers,"* ECCV 2022.
3. S. Nag, X. Zhu, J. Deng, Y.-Z. Song, and T. Xiang, *"DiffTAD: Temporal Action Detection with Proposal Denoising Diffusion,"* ICCV 2023.
4. R. Zhang et al., *"UMMAFormer: A Universal Multimodal-adaptive Transformer Framework for Temporal Forgery Localization,"* ACM MM 2023.
5. B. Zhao et al., *"DDNet: A Dual-Stream Graph Learning and Disentanglement Framework for Temporal Forgery Localization,"* `arXiv:2601.01784`, 2026.
6. Y. Ganin et al., *"Domain-Adversarial Training of Neural Networks,"* JMLR, 2016.
7. O. Siméoni et al., *"DINOv3,"* TMLR, 2026 (paired with DINOv2 ViT-S/14).
8. Z. Teed and J. Deng, *"RAFT: Recurrent All-Pairs Field Transforms for Optical Flow,"* ECCV 2020.
