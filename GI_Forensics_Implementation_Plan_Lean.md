# GI-Forensics — Practical Implementation Plan

## 1. Objective

Extend the official ActivityForensics TADiff model to improve temporal forgery localization on unseen generators. Given video features, predict manipulated intervals with start, end and confidence.

Research hypotheses:
- H1: Masked generator-adversarial learning (GRL) improves cross-generator generalization.
- H2: Frozen DINOv3 features improve strict boundary localization.
- H3: Frozen RAFT motion features improve short-forgery localization.

Primary model: TADiff + masked GRL. ActionFormer + GRL is a controlled comparison. DINOv3 and RAFT are secondary extensions, not prerequisites for the core model.

## 2. Instructions for Antigravity

This is an undergraduate research project, not a production application. Work on exactly one milestone at a time. Prefer existing upstream implementations and minimal changes. Do not exhaustively audit the repository, build a new training framework, create a custom CLI, or scaffold unused modules.

At the start of each milestone, explain the objective, relevant concept, files and commands in plain language. Inspect only the source needed for the current task. Let me execute or inspect at least one meaningful verification step. At the end, report changed files, actual outputs, blockers and whether the acceptance criteria passed. Wait for my approval before the next milestone. Ask before large downloads, long training runs, dependency changes or remote pushes. Never fabricate data fields, dimensions, results or compatibility.

## 3. Minimal development setup

Use Antigravity for editing, VS Code with the official Google Colab extension for remote notebook execution, uv for local Python environment management, Git for source versioning and Google Drive for persistent datasets and checkpoints.

Suggested layout (create directories only as needed):

```text
gi-forensics/
  IMPLEMENTATION_PLAN.md
  README.md
  .gitignore
  pyproject.toml             # if needed for local dependencies
  .venv/                     # ignored
  upstream/                  # pinned ActivityForensics source
  notebooks/
    00_colab.ipynb
  tests/
  data/                      # ignored
  results/                   # large outputs ignored
```

Keep upstream attribution, license and data policy. Preserve a clean baseline revision and track our modifications using a fork, tracked patches or an attributed vendored copy. Avoid accidental nested Git repositories or untracked submodule changes. No secrets, datasets or model weights in Git.

## 4. Milestones

### M1 — Get the environment ready

- Clone https://github.com/ActivityForensics/activityforensics if not already present; record commit SHA.
- Read only installation instructions, dependency files and relevant build requirements.
- Check local Python 3.14.6 compatibility. Recommend a compatible interpreter before installation. Use `uv python install <version>` and `uv venv --python <version>` after approval; leave system Python unchanged.
- Install only compatible local development dependencies. Do not waste time forcing Linux/CUDA extensions to build on Windows; use Colab for these.
- Verify Python, PyTorch imports and a tensor operation where supported.

My task: run the environment verification and understand local versus remote Python.

Done when: local development environment works, or specific Windows limitations are documented with a Colab alternative. No full repository audit.

### M2 — Execute Python on Colab from VS Code

- Install official Google Colab extension: https://marketplace.visualstudio.com/items?itemName=Google.colab
- Create a small notebook, select a Colab GPU kernel and check `torch.cuda.is_available()` and `!nvidia-smi`.
- Sync the repository to Colab using Git (or supported file upload for quick tests). Notebook cells execute remotely; the normal VS Code terminal remains local.
- Mount Google Drive and verify a file can be saved and read. Keep active data in `/content` if space permits; persist checkpoints in Drive.
- Install upstream dependencies and build required extensions using verified upstream instructions. Reuse installed torch if compatible. Record the working versions.

My task: execute a small Python script on the remote GPU and inspect its device output.

Done when: a remote Python script runs on GPU and persistent storage works. TPU is not part of this milestone.

### M3 — Obtain and understand the dataset

- Use the official released CLIP features and annotations first, not raw videos. Check download size and storage before downloading. Official README documents `data/feat/` and `data/annot/`; verify actual release layout.
- Open a few real annotations and feature tensors. Identify video ID, duration, manipulated interval, generator ID, feature shape and timestamp mapping. Verify official split names and generator label availability; do not guess from filenames.
- Run the existing dataset loader on a small batch. Inspect padding, valid masks and feature time grid.
- Check official train/test separation and source-video grouping where available. Do not tune on target test data.

My task: manually explain one video annotation and trace its forged interval to feature positions.

Done when: actual features and annotations load correctly and generator labels/timestamps are understood. If generator metadata is missing, stop and resolve before GRL.

### M4 — Run the original TADiff model

- Use upstream training and evaluation commands, not a new trainer. The original plan records the documented Linux build in `libs/utils` using `python setup.py build` and `python setup.py install`, followed by `python train.py --config configs/tadiff.yaml` from the upstream root. Verify against the pinned revision.
- Start with a tiny real-data smoke run: one forward/backward step, finite losses, optimizer update and valid predicted intervals.
- Overfit a tiny subset if needed to debug plumbing. Test saving/loading a checkpoint and running the official evaluator.
- Measure GPU memory and seconds per step before approving a full run. Use smaller batch size if necessary and record effective batch size.

My task: run training, inspect classification/regression losses and one decoded prediction.

Done when: the original TADiff can train and evaluate on Colab. A smoke run is not a reproduced benchmark.

### M5 — Understand the model and establish baselines

- Trace only the active forward path: input CLIP features, projection, temporal Transformer/pyramid, TADiff refinement, classification and boundary regression, loss and decoding.
- Print actual tensor shapes for a sample. Identify the finest post-refinement feature tensor and corresponding temporal centers/masks.
- Run official ActionFormer and TADiff configurations on B→A first, using the same features, split, seed and evaluator. Preserve clean baseline behavior.
- Select checkpoints on source-only validation; do not select by target-test performance. If official validation mixes target data, audit and separate development selection from official reporting.

My task: explain how one feature tensor becomes a predicted time interval and compare the two baselines.

Done when: relevant model interfaces are understood and measured baseline scores/configs are saved, or deviations from published results are documented.

### M6 — Implement and understand GRL independently

- Before adversarial training, fit a lightweight generator-ID probe on frozen baseline features from known forged positions. Use disjoint source train/validation videos. Report balanced accuracy, chance level and confusion matrix.
- Implement GRL as a small PyTorch autograd function: forward identity, backward `-alpha * gradient`.
- Build a toy example and verify the shared feature gradient is reversed, classifier gradient remains normal, and alpha=0 removes the adversarial shared gradient.

My task: calculate a toy gradient manually and compare it with PyTorch output.

Done when: GRL tests pass and pre-GRL generator probe results are recorded. Probe accuracy indicates decodability, not proof of harmful generator dependence.

### M7 — Integrate masked GRL into TADiff

- Attach a small generator classifier to the finest trainable post-refinement pyramid representation. If that location is not accessible, explain and document the alternative.
- Start with a simple MLP: Linear(C,128), ReLU, Linear(128,K), using actual feature width C and number of source generators K.
- Map each valid temporal point to ground-truth manipulated intervals and known generator IDs using verified timestamp alignment. Exclude authentic points, padding, unknown IDs and ambiguous overlaps from generator loss.
- Use cross entropy with a safe masked reduction. Empty masks must produce finite zero generator loss.
- Preserve upstream localization losses. Use `loss = loss_localization + loss_generator` when GRL already applies alpha. Do not subtract generator loss again.
- Anneal alpha using DANN: `alpha = alpha_max * (2/(1+exp(-10*p))-1)` with p equal to optimizer progress. Start alpha_max=0.1 as a trial, not a proven optimum.
- Add a config switch to disable the branch. Verify baseline parity when disabled, mask gradients, finite losses and inference without generator labels. Run a small CUDA training test.
- Apply the equivalent branch to ActionFormer for the controlled comparison.

My task: inspect the generator mask, loss values and gradient behavior on one actual batch.

Done when: both GRL variants can train and evaluate; inference uses only the original localization outputs.

### M8 — Run core experiments

Start with B→A and the following four configurations:

| Model | Diffusion | GRL |
|---|---|---|
| ActionFormer | No | No |
| TADiff | Yes | No |
| ActionFormer + GRL | No | Yes |
| GI-Forensics core | Yes | Yes |

Use identical split, feature inputs, evaluator and comparable optimization budget. Tune alpha on source-only validation (small sweep such as 0.05, 0.1, 0.2 if affordable). Freeze settings before target evaluation. Repeat key runs with additional seeds if feasible. Run a fresh generator probe after training using the same probe protocol; compare localization and generator decodability. Save actual results and failures.

My task: compare four result rows and explain whether diffusion and GRL help individually or jointly.

Done when: core B→A comparison is complete and reproducible. Then run A→B and intra-domain as budget permits. Do not hide negative results.

### M9 — Add DINOv3 features

- Check raw-video availability and checkpoint license. If unavailable, report H2 as blocked rather than inventing features.
- Start with 10–20 videos and a small frozen DINOv3 checkpoint. Extract patch tokens and pool to frame-level embeddings. Benchmark extraction time.
- Align features to the verified CLIP time grid; cache offline. Do not run the frozen backbone during every training epoch.
- Project CLIP and DINO to a common dimension and start with concat+linear or gated fusion. Compare on identical available examples against the CLIP-only baseline.

My task: inspect one DINO tensor, pooled representation and fused tensor shape.

Done when: matched-subset boundary AP@0.95 comparison is recorded. Expand only if compute and data permit.

### M10 — Add motion features

- Optional cheap first test: adjacent CLIP differences/cosine distance. This is embedding change, not optical flow.
- For H3, run frozen lightweight RAFT on adjacent raw frames. Start with 10–20 videos; benchmark before bulk extraction.
- Summarize flow magnitude, variation and direction; align frame-pair times to CLIP grid, explicitly handle missing/boundary features and cache results.
- Fuse motion features through a simple projection. Compare matched CLIP-only, +flow and core+flow configurations; test combined DINO/flow only if justified.

My task: visualize an optical flow example and understand the compact feature vector.

Done when: short-segment recall and localization comparisons are recorded on the same samples. If raw videos or compute are unavailable, report H3 as incomplete.

### M11 — Final evaluation and demo

- Complete feasible official protocols and leave-one-generator-out (LOGO) experiments. For LOGO, hold out one of five open generators per run, excluding held-out data from fit/tune and grouping source-video variants where possible.
- Report AP@0.75, AP@0.85, AP@0.95, average AP and official AR (verify evaluator definition). Include per-generator and short-segment results (forgery length <=30% of video duration), counts and false positives.
- Report actual training time, peak GPU memory, feature extraction time, inference time and seed variability where available.
- Produce a simple notebook demo showing ground-truth and predicted intervals with confidence on cached features. Raw-video inference only if extraction is actually supported.
- Prepare result tables, ablations, limitations and reproducible commands. No web application required.

My task: explain results and limitations and demonstrate the final model.

Done when: final report and demo use actual measured results, including negative or incomplete experiments.

## 5. Evaluation reference

Domain A: Wan, SciFi, VACE. Domain B: FCVG, LTX. Intra: separate train/test samples from five open generators. Open-world: train on five, test on Vidu. LOGO: train on four open generators and test on the fifth.

Published average AP from the original plan (not reproduced results):

| Model | Intra | A→B | B→A | Vidu |
|---|---:|---:|---:|---:|
| ActionFormer | 70.67 | 67.18 | 37.14 | 77.82 |
| TADiff | 75.05 | 69.63 | 40.89 | 83.64 |

Target B→A gain: +5–10 absolute AP points over published TADiff (45.89–50.89). This is a hypothesis, not a guarantee. Compare against our own reproduced baseline as well. A negative result is valid research.

## 6. Compute and scope rules

CUDA first. TPU is optional only after the core GPU implementation works. PyTorch/XLA compatibility, DataParallel, custom compiled operations and variable shapes need testing; changing the device string alone is insufficient. Do not block the project on TPU.

Persist checkpoints, configs, seed, optimizer/scheduler state, epoch, model revision and actual results in Drive. Verify resume before long runs. Benchmark before estimating training time. Colab GPU availability and runtime duration are not guaranteed.

Minimum viable research deliverable: E0–E3 core comparisons on B→A, correct GRL and masks, generator probes, official evaluation and honest analysis. Aim to add A→B and intra-domain. DINOv3, RAFT, Vidu, LOGO and repeated seeds are resource-dependent; retain them as goals and disclose incomplete work. This prioritization does not remove H2/H3 from the proposal.

Do not compromise on timestamp alignment, correct labels, gradient direction, baseline parity, matched data, or train/test isolation. Defer everything else until needed.

## 7. First prompt to Antigravity

Read this implementation plan. Start M1 only. Inspect the installation instructions and dependency files, clone upstream if needed, check Python 3.14.6 compatibility and propose the minimal uv environment. Do not audit the entire codebase. Show the proposed Python version and installation commands, then wait for my approval before installing. Do not start dataset downloads, Colab training or model changes. Keep explanations brief and focused on the task at hand.

## References

- ActivityForensics: https://github.com/ActivityForensics/activityforensics
- Paper: https://arxiv.org/abs/2604.03819
- Data policy: https://github.com/ActivityForensics/activityforensics/blob/main/DATA_POLICY.md
- ActionFormer: https://arxiv.org/abs/2202.07925
- DANN: https://www.jmlr.org/papers/v17/15-239.html
- DINOv3: https://arxiv.org/abs/2508.10104
- RAFT: https://arxiv.org/abs/2003.12039
- Colab VS Code: https://github.com/googlecolab/colab-vscode
- PyTorch/XLA: https://docs.pytorch.org/xla/master/index.html

This revised plan is a specification, not implemented code. Exact dependencies, dataset schema, raw-video availability, runtime compatibility and training time remain unverified. It intentionally replaces exhaustive upfront inspection with targeted checks at the milestone where each is needed.
