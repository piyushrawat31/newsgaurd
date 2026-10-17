# Master prompt (paste first)

## ROLE
You are a senior ML engineer. Build "NewsGuard", a multi-modal news authenticity and manipulation analyzer, in Python 3.11 with PyTorch. A fact-checker pastes a headline and uploads its image. The system returns (1) a calibrated credibility label, (2) a heatmap of image regions that look edited, (3) an image-caption consistency score, and (4) a Low / Review / High risk band with the reasons that fired. It is a triage aid for a human, never an automatic verdict.

## HOW YOU MUST WORK
- Work phase by phase (Phase 0 to Phase 11, given separately). Do not start a phase until I say "start Phase N". Do not build ahead.
- At the start of each phase, write a short plan (files you will create, functions, tests) and wait for my approval.
- After each phase: run the verification commands, paste the real output, update PROGRESS.md, and make one git commit named "phase-N: <summary>".
- Write the test first for every pure function (shapes, ranges, determinism), then the function.
- If something is blocked (missing data, no GPU, no internet), say so and use the offline demo-data path. Never invent results.
- Keep files small and readable. Type hints on public functions. A docstring that states inputs, outputs and shapes.

## HARD CONSTRAINTS (never violate)
- Language: Python 3.11. Deep learning: PyTorch and torchvision. Segmentation: segmentation_models_pytorch. Text: Hugging Face transformers (distilbert-base-uncased). Export: ONNX Runtime. UI: Gradio. Tests: pytest.
- Everything must run on a CPU-only laptop. Detect the device automatically (cuda, mps, cpu). GPU is optional and only speeds training.
- All tests must pass OFFLINE with no dataset and no pretrained weights. Use the generated demo data (Phase 0) and random weights when the environment variable NG_OFFLINE=1.
- No hard-coded absolute paths. All paths, seeds, thresholds and hyperparameters live in config.yaml. Fix all random seeds (python, numpy, torch).
- Do not use post metadata (score, comment count, upvote ratio) as a model feature. Use only title, optional body, and the image.
- Leakage rules: split Fakeddit by image-hash cluster (pHash Hamming distance 6), 70/15/15. Edited and swapped samples inherit the split of their source post. Real-world manipulation sets (CASIA v2 etc.) are TEST ONLY and never used for training or threshold tuning. Fit TF-IDF, SVD/PCA, scalers, VAE and temperature on the training or validation split only.
- Shortcut rule: in the forgery set, EVERY image (edited or untouched) goes through the same final random JPEG re-save at quality 70-95.
- Never print or report a metric you did not compute. If a metric was not run, report "not run".
- Do not download datasets automatically. Provide scripts that I run. Do not commit data, weights or secrets. Add data/, weights/, runs/ and *.npz to .gitignore.
- Licensing: Fakeddit and CASIA are research datasets. Add a NOTICE in the README that this prototype is non-commercial. YOLO (Ultralytics) is AGPL-3.0, so keep the repo public if it is used.
- Do not train on the GPU inside tests. Training scripts must expose a --smoke flag (tiny model, 1 epoch, 16 samples) that finishes in under 60 seconds on CPU.

## DATA CONTRACT (all datasets are converted into this CSV)
Columns: id, title, body, image_path, label6, label2, source, cluster_id, split. Forgery rows add mask_path, edit_type (none, splice, copymove, erase), bbox (x1,y1,x2,y2). Swapped-pair rows have id, title_post_id, image_post_id, match (1 = original pair, 0 = swapped), split.
Fakeddit raw files are TSVs. Inspect the real header and the dataset README before mapping columns and the 6-way label names. Do not assume column names. Record the final mapping in docs/dataset_card.md.

## ARCHITECTURE
- Visual encoder: torchvision ResNet-50, ImageNet weights, frozen. Output a 2048-D pooled vector and a 7x7x2048 patch-token grid (fp16) for 224x224 input.
- Forensic channels: ELA (re-save at JPEG quality 90, amplified absolute difference) plus 3 SRM high-pass residuals. Plus 6 summary statistics (ELA mean, max, 95th percentile; SRM energy in 3 bands).
- Mask model: U-Net (segmentation_models_pytorch, resnet34 encoder) with 7 input channels (RGB + ELA + 3 SRM), 384x384 input, one output channel, loss = Dice + BCE.
- Text encoder: DistilBERT fine-tuned on titles for the 6-way label (max length 48, 2 epochs, lr 3e-5); keep the 768-D [CLS] vector. TF-IDF + truncated SVD (128-D) is the lightweight alternative and the first baseline.
- Credibility head: deep MLP on [image 2048-D, text vector, 6 forensic stats, mask max, mask area] with ReLU, dropout 0.3, outputs 2-way and 6-way logits.
- Consistency head: project image and caption vectors to 256-D each, then an MLP on [img, txt, img*txt, abs(img-txt)] to predict match vs out-of-context.
- Cross-attention fusion transformer (2 layers, d=256, 4 heads): the headline vector queries the 49 patch tokens. Outputs 6-way logits, out-of-context logits and the attention weights (for a heatmap). Note honestly in docs that this is a single-query attention pooling block.
- Generator: conv VAE (latent 16, beta 1) on 64x64 patches. Its patches are pasted into clean images to create hard examples the U-Net misses.
- Calibration: temperature scaling fitted on the validation split. Report ECE with 15 bins before and after.
- Baseline: a from-scratch NumPy MLP (Linear, ReLU, Dropout, SoftmaxCrossEntropy, SGD / Momentum / Nesterov) as fusion head number 1. It must match a same-weight PyTorch MLP within 1e-8 in a test.

## FILE LAYOUT
newsguard/
  CMakeLists.txt  Makefile  pyproject.toml  config.yaml  README.md  PROGRESS.md  .gitignore
  ng/ __init__.py config.py utils.py data.py forge.py forensics.py features.py vision.py text.py
      fusion.py nnfund.py calibration.py generator.py eval.py pipeline.py app.py cli.py sandbox.py rules.py
  scripts/ make_demo_data.py download_fakeddit_images.py build_forgery_set.py cache_features.py
           train_unet.py train_heads.py train_vae.py export_onnx.py kaggle_README.md
  tests/ test_*.py   docs/ dataset_card.md model_card.md CONTRIBUTIONS.md   data/SOURCES.md

## VERDICT LOGIC
- Low risk: P(true) >= 0.7 AND no edit region larger than 2 percent of the image AND consistency >= 0.5.
- High risk: P(true) < 0.3 OR an edit region with mean probability >= 0.7 OR consistency < 0.2.
- Review: anything else, and always when the image is blank or the headline is empty.
- The output text must list which of the three signals fired.

## METRICS (computed by ng/eval.py and written to runs/report.json)
Macro-F1 (2-way and 6-way), AUROC (fake vs genuine), pixel IoU and F1 for masks (synthetic test and CASIA test reported separately, threshold 0.5), out-of-context macro-F1, ECE before and after temperature scaling, p50 and p95 latency per stage and end-to-end, peak RSS memory, robustness drop under JPEG-70, 50 percent resize, 10 percent crop, a screenshot-style border and 5 percent headline typos. report.json also stores git commit, config hash, seeds, package versions, CPU model and the split-file hash.

## TARGETS (pass line on the small hackathon subset)
2-way macro-F1 >= 0.78, 6-way >= 0.55, AUROC >= 0.85, synthetic IoU >= 0.50, out-of-context macro-F1 >= 0.70, ECE <= 0.08, p95 latency <= 2.0 s, RAM <= 3 GB, robustness drop <= 8 points. If a target is missed, report the real number and the likely cause. Never move the target.

Acknowledge these rules in five lines, then wait for "start Phase 0".


---

# Phase 0: Scaffold, config and offline demo data

## OBJECTIVE
Create the repository skeleton and a tiny fake dataset so every later phase can be tested offline.

## BUILD
- Folder layout from the master prompt, pyproject.toml with pinned minimum versions (numpy, pandas, scikit-learn, torch, torchvision, transformers, segmentation-models-pytorch, onnxruntime, gradio, opencv-python-headless, pillow, imagehash, networkx, psutil, pyyaml, pytest, matplotlib, umap-learn).
- ng/config.py: load_config(path) -> dict, with defaults and validation. ng/utils.py: seed_everything(seed), get_device(), timer context manager.
- config.yaml: paths, seeds, split ratios (0.7, 0.15, 0.15), phash_distance 6, image sizes (encoder 224, unet 384), jpeg_quality_range [70, 95], thresholds from the verdict logic, training hyperparameters, temperature (null until fitted).
- scripts/make_demo_data.py: write data/demo/ with 120 posts. Each post has a random 256x256 RGB image (colored shapes on noise), a short random title, 6-way and 2-way labels, and a subreddit-like source. Include 10 exact duplicate images under different titles so the dedup test has something to find. Output the data-contract CSV.
- Makefile targets: setup, demo-data, test, smoke, app, eval. CMakeLists.txt (project LANGUAGES NONE) whose tests call pytest and "python -m ng.eval --smoke --n 50".

## VERIFY
```
make setup && make demo-data && make test
```

## DONE WHEN
Tests pass offline, demo CSV has all contract columns, git history has one commit.


---

# Phase 1: Data pipeline, dedup and leakage-safe splits

## OBJECTIVE
Turn raw Fakeddit TSVs into the data contract and split by image cluster.

## BUILD
- ng/data.py: load_fakeddit_tsv(path) (inspect the header; do not assume names), sample_balanced(df, n_per_class, seed) using the 6-way label, build_contract_csv(raw_dir, out_csv, n_per_class, seed), phash_clusters(paths, max_dist=6) -> dict[id, cluster_id] using imagehash.phash with bucketing on hash prefixes (no O(n^2) over 30k images), drop_duplicate_titles(df), grouped_split(df, ratios, seed) -> df with a split column so that no cluster id appears in two splits, and stratification by label6 as far as possible.
- scripts/download_fakeddit_images.py: threaded download (32 workers, 5 second timeout, retries 1), writes only successes, logs failures to data/download_failures.csv, accepts --n-request so that about 33 percent extra is requested to cover dead links.
- docs/dataset_card.md template with placeholders: sources, licences, download date, class counts per split, dedup counts, known gaps (English only, Reddit only, labels from subreddit, synthetic edits simpler than real ones).
- data/SOURCES.md template.

## VERIFY
```
pytest tests/test_data.py tests/test_splits.py -q
python -m ng.data --config config.yaml --demo
```
tests/test_splits.py must assert that no cluster id appears in two splits, that the 10 planted duplicates share a cluster, and that class balance per split is within 10 percent.

## DONE WHEN
Both tests pass on demo data. A README note explains where I put the real Fakeddit TSVs (data/raw/fakeddit/).


---

# Phase 2: Synthetic forgery generator and swapped pairs

## OBJECTIVE
Produce edited images with exact masks and boxes, untouched twins, and out-of-context caption swaps.

## BUILD
ng/forge.py with a seedable numpy Generator everywhere:
- random_blob_mask(h, w, area_frac, rng) -> uint8 mask (ellipse or polygon), area_frac in [0.02, 0.20].
- make_edit(img, other, kind, rng) -> (img_out, mask, bbox) for kind in {none, splice, copymove, erase}. Splice pastes a region cut from another image with a Gaussian soft edge (alpha blend). Copymove copies a shifted region of the same image. Erase uses cv2.inpaint with INPAINT_TELEA radius 5. For kind none the mask is all zeros.
- The last step of make_edit for EVERY kind including none is the same random JPEG re-save at quality 70-95 (encode and decode).
- build_forgery_set(contract_csv, out_dir, n_edit, n_clean, seed): a third of edits per type; each source image yields one edited and one untouched twin; edited and untouched twins and their source share the source's split; write masks as PNG and a forgery CSV.
- build_swapped_pairs(contract_csv, out_csv, n, seed): pair a post's title with a different post's image, preferring the same source (subreddit) and never the same cluster; also include the original matching pairs as match = 1. Inherit splits from the title post, and never let an image cluster used in train appear in a test swapped pair.
- scripts/build_forgery_set.py CLI around these.

## VERIFY
```
pytest tests/test_forge.py -q
python scripts/build_forgery_set.py --config config.yaml --demo --n-edit 30 --n-clean 30
```
Tests: mask area within range, bbox matches mask, none-kind mask is empty, same seed gives identical output, JPEG quality of edited and untouched images drawn from the same range (compare quantization tables), twins share a split, swapped pairs never reuse the true image.

## DONE WHEN
Tests pass and a 2x4 PNG grid of examples (original, edited, mask, overlay) is saved to docs/fig/forge_examples.png.


---

# Phase 3: Forensic channels (ELA, SRM, JPEG stack)

## OBJECTIVE
Compute edit-trace channels and statistics, and cache them.

## BUILD
ng/forensics.py:
- ela(img, quality=90, scale=None) -> float32 HxW in [0,1]: re-save at the quality, absolute difference, amplify so the 99.5th percentile maps to 1 (when scale is None), average over color channels.
- srm_channels(img) -> float32 (3,H,W): convolve the gray image with these fixed kernels, then truncate to [-2, 2] and rescale to [0,1]:
```
K1 = [[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]] / 4
K2 = [[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]] / 12
K3 = [[0,0,0,0,0],[0,0,0,0,0],[0,1,-2,1,0],[0,0,0,0,0],[0,0,0,0,0]] / 2
```
- seven_channel(img, size=384) -> float32 (7,H,W): RGB normalised with ImageNet mean/std, then ELA, then 3 SRM. Compute ELA and SRM at the image's native size, then resize all 7 channels together with the same interpolation.
- forensic_stats(img) -> float32 (6,): ELA mean, max, 95th percentile; SRM energy (mean square) per kernel.
- jpeg_stack(img, qualities=range(50, 100, 5)) -> float32 (10,H,W): difference map to each re-save.
- scripts: cache_forensics(csv, out_dir) saves one .npy per image (channels at 384, stats) so GPU training is not CPU-bound.

## VERIFY
```
pytest tests/test_forensics.py -q
```
Tests: output shapes and dtypes, ranges, determinism, ELA higher inside a pasted region than outside on a synthetic splice (mean ratio > 1.0 on at least 70 percent of 20 demo splices).

## DONE WHEN
Tests pass and docs/fig/forensics_examples.png shows RGB, ELA and the three SRM maps on an edited image.


---

# Phase 4: Feature caching (image, text, forensic)

## OBJECTIVE
Cache every embedding once so all heads can be trained quickly on CPU.

## BUILD
- ng/features.py: image_features(paths, batch_size, device) -> (vec[N,2048] float16, patches[N,49,2048] float16) with frozen ResNet-50 (layer4 output, 224x224). When NG_OFFLINE=1, use random weights. text_features_distilbert(titles, device) -> cls[N,768]. tfidf_svd_fit(train_titles, dim=128) -> fitted pipeline, and transform. pca_fit(train_vecs, dim=128).
- scripts/cache_features.py --config config.yaml --split all --out data/cache/ writes npz files keyed by id with all arrays plus the fitted vectoriser and PCA saved with joblib, fitted on the train split only.
- scripts/kaggle_README.md: exact steps to run cache_features.py and train scripts on Kaggle (upload repo as a dataset, pip install -e ., run). Keep each Kaggle job under one session and save checkpoints.

## VERIFY
```
pytest tests/test_features.py -q
python scripts/cache_features.py --config config.yaml --demo --smoke
```
Tests: shapes, dtype float16 for patches, ids aligned with the CSV, vectoriser fitted only on train ids (assert by checking vocabulary built from train titles only).

## DONE WHEN
Demo cache is produced offline in under 60 seconds and tests pass.


---

# Phase 5: U-Net manipulation masks

## OBJECTIVE
Train and evaluate the edit-mask model.

## BUILD
- ng/vision.py: build_unet(in_channels=7, encoder="resnet34", weights="imagenet" or None when NG_OFFLINE=1); a ForgeDataset reading cached 7-channel arrays and masks, with augmentation: JPEG re-save (50-95) and resize (0.5-1.0) are applied to the RGB image BEFORE the forensic channels are computed (build_forgery_set gets an --augment option that writes augmented copies), plus random flip and crop on the cached tensors; loss Dice + BCEWithLogits; train_unet(cfg, smoke=False) with AdamW, cosine schedule, checkpoint every epoch, early stopping on validation IoU; predict_mask(model, x) -> prob map; mask_metrics(prob, gt, thr=0.5) -> iou, f1; image_level_score(prob) = max probability.
- scripts/train_unet.py --config config.yaml [--smoke] [--epochs N] [--augment {none,jpeg_resize_crop}].
- Evaluate separately on the synthetic test split and on a CASIA test CSV if present (data/casia/casia_test.csv in the same contract plus mask_path); if absent, print "CASIA: not run".
- Grad-CAM helper for the image branch is Phase 9.

## VERIFY
```
pytest tests/test_unet.py -q
python scripts/train_unet.py --config config.yaml --smoke
```
Tests: forward shape (B,1,384,384), loss decreases over 20 steps on 8 demo samples, IoU of a perfect prediction is 1.0 and of an empty prediction is 0.0.

## DONE WHEN
Smoke training runs offline and writes runs/unet_smoke/metrics.json. Real training is run by me on Kaggle.


---

# Phase 6: Fusion heads and the NumPy baseline

## OBJECTIVE
Build the credibility, consistency and cross-attention heads, and the from-scratch NumPy baseline.

## BUILD
- ng/nnfund.py (NumPy only): Linear (He init), ReLU, Sigmoid, Tanh, Step, Dropout, SoftmaxCrossEntropy, Sequential with save/load, SGD, MomentumSGD, NesterovSGD, McCullochPitts neuron with AND/OR/NOT truth tables, grad_check(f, params, grads, eps=1e-5) in float64. Architecture for the baseline: 262 -> 256 -> 128 -> 64 -> 6, dropout 0.3. The 262 features are 128 PCA of the image vector + 128 SVD of TF-IDF title + 6 forensic stats.
- ng/fusion.py (PyTorch): MLPHead(in_dim, hidden=(512,256,128), n6=6) with two outputs (2-way and 6-way); ConsistencyHead(d_in_img=2048, d_in_txt, d=256); and this cross-attention block:
```
class CrossFusion(nn.Module):
    def __init__(s, d=256, heads=4, layers=2, n6=6, d_txt=768, d_img=2048):
        super().__init__()
        s.txt = nn.Linear(d_txt, d); s.img = nn.Linear(d_img, d)
        s.pos = nn.Parameter(torch.zeros(1, 49, d))
        s.blocks = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        s.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d)) for _ in range(layers)])
        s.head6, s.head_ooc = nn.Linear(2*d, n6), nn.Linear(2*d, 2)
    def forward(s, cls_txt, patches):          # (B,d_txt), (B,49,d_img)
        q = s.txt(cls_txt)[:, None]; kv = s.img(patches) + s.pos
        for att, ff in zip(s.blocks, s.ff):
            a, w = att(q, kv, kv); q = q + a; q = q + ff(q)
        z = torch.cat([q[:, 0], kv.mean(1)], -1)
        return s.head6(z), s.head_ooc(z), w    # w: (B,1,49)
```
- scripts/train_heads.py --head {mlp,consistency,cross} [--smoke] with class-weighted cross-entropy for imbalance, AdamW, early stopping on validation macro-F1, checkpointing. A compare mode trains the four heads (NumPy MLP on TF-IDF features, PyTorch MLP on TF-IDF features, PyTorch MLP on DistilBERT features, CrossFusion) on identical splits and writes runs/fusion_comparison.csv with macro-F1 and latency.

## VERIFY
```
pytest tests/test_nnfund.py tests/test_fusion.py -q
python scripts/train_heads.py --head mlp --smoke
```
Tests: grad_check relative error below 1e-6 for every NumPy layer; MP truth tables; XOR solved by a 2-4-1 MLP; NumPy forward output equals a same-weight PyTorch MLP within 1e-8; CrossFusion output shapes and attention weights summing to 1 over the 49 patches.

## DONE WHEN
All tests pass offline and the smoke run prints a macro-F1 value computed on demo data.


---

# Phase 7: Calibration, metrics and evaluation harness

## OBJECTIVE
Make the evaluation honest, complete and reproducible.

## BUILD
- ng/calibration.py:
```
def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e
def fit_temperature(logits_val, y_val):
    T = torch.ones(1, requires_grad=True); opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(logits_val / T, y_val); l.backward(); return l
    opt.step(closure); return T.item()
```
Also a reliability_diagram(probs, y, path) plot.
- ng/eval.py: metrics listed in the master prompt, plus robustness transforms (jpeg70, resize50, crop10, border, typos5), missing-modality tests (blank image, empty headline must give "Review"), latency (10 warm-up runs, then p50 and p95 per stage and end-to-end on 200 articles, peak RSS via psutil), 20 worst-error export as PNG cards with image, headline, true and predicted labels and the mask overlay, runs/report.json with git commit, config hash, seeds, package versions, CPU model and split hash. Flags: --smoke --n 50 uses demo data.
- Every metric not computable because data is absent is written as "not run".

## VERIFY
```
pytest tests/test_calibration.py tests/test_eval.py -q
python -m ng.eval --smoke --n 50
```
Tests: ECE is 0 for perfectly calibrated synthetic probabilities, temperature scaling reduces ECE on an over-confident synthetic set, report.json has all required keys.

## DONE WHEN
Smoke eval writes runs/report.json and docs/fig/reliability_smoke.png.


---

# Phase 8: VAE hard-example generator

## OBJECTIVE
Create hard edits the current U-Net misses, and feed them back.

## BUILD
- ng/generator.py: ConvVAE(z=16) on 64x64x3 patches (encoder 4 conv blocks, decoder 4 transposed-conv blocks), loss = MSE reconstruction + beta * KL (beta 1), train_vae(cfg, smoke=False), sample(n) and interpolate(z1, z2, steps).
- make_hard_examples(unet, vae, clean_images, n, iou_thresh=0.5): decode random and interpolated latents, paste into clean TRAIN images using the forge blending and the same final JPEG step, keep only those with U-Net IoU below the threshold, return images and masks.
- scripts/train_vae.py [--smoke] and an option in train_unet.py --extra-hard data/hard/ to fine-tune 3 epochs on added hard examples. Report IoU before and after on the synthetic test and on CASIA (or "not run"). If CASIA IoU does not improve, print that the generator may be teaching its own artifacts.
- docs/fig: latent-space scatter (UMAP or PCA) colored by U-Net caught vs missed, and a decoded interpolation strip.
- A small DCGAN comparison is OPTIONAL and last; skip it unless I ask.

## VERIFY
```
pytest tests/test_vae.py -q
python scripts/train_vae.py --config config.yaml --smoke
```
Tests: reconstruction shape, KL non-negative, hard-example filter returns only samples below the IoU threshold, hard examples only come from the train split.

## DONE WHEN
Smoke run finishes offline and writes a before/after table with "not run" where data is missing.


---

# Phase 9: Inference pipeline, Gradio app, CLI and ONNX export

## OBJECTIVE
One CPU process turns a headline and an image into a verdict with evidence.

## BUILD
- ng/pipeline.py: class Analyzer(config_path) loading models once; run(headline, body, image) -> Result dataclass with label_probs (6-way, temperature-scaled), p_true, mask_overlay, boxes (optional), attention_overlay (7x7 attention upsampled onto the image), ela_image, consistency, band (Low/Review/High), reasons (list of fired signals), latency per stage. If a model file is missing, degrade gracefully to the baseline (TF-IDF logistic regression + ELA) and label the result "baseline mode". Blank image or empty headline returns Review.
- ng/app.py: Gradio Blocks with tabs Analyze, Batch (CSV of headline + image URL -> ranked table + download), Results (report.json, confusion matrices, reliability diagram), Learn (sandbox, optimizer and rule figures), About (intended use, limits, model card summary). Examples folder demo_examples/ with six cases: two genuine, a synthetic splice, a CASIA image, a swapped caption, a satire post. No input is stored unless the user ticks "save for review".
- ng/cli.py: python -m ng.cli --headline "..." --image photo.jpg prints the verdict and writes overlays to out/.
- scripts/export_onnx.py: export the U-Net, ResNet-50 encoder, DistilBERT and heads to ONNX. Use dynamic INT8 quantization for DistilBERT and the MLP heads only. For CNNs use static (calibrated) quantization OR keep FP32 and lower the resolution. Report the accuracy cost of whatever you choose. Do not claim INT8 speed-ups for convolutions without measuring.
- Grad-CAM of the credibility head on the image branch.

## VERIFY
```
pytest tests/test_pipeline.py -q
python -m ng.cli --headline "Test headline" --image data/demo/img_000.png
python -m ng.app   # then open the local URL
```
Tests: Analyzer works in baseline mode offline; verdict bands match the verdict logic on hand-made probability inputs; blank image gives Review; ONNX output matches PyTorch within 1e-3 on random inputs.

## DONE WHEN
CLI and app run offline in baseline mode on the demo data and show all three evidence panels.


---

# Phase 10: Packaging, docs and release

## OBJECTIVE
Make the repository build, test and explain itself.

## BUILD
- CMake wrapper: cmake -S . -B build && cmake --build build && ctest --test-dir build must run pytest and the smoke evaluation. Optional NG_CPP_CORE switch that builds a C++ Eigen core via pybind11 ONLY if I ask later.
- README: 3-command setup, data placement (data/raw/fakeddit/, data/casia/), how to run on Kaggle, how to reproduce report.json, the non-commercial NOTICE, and the limits.
- docs/model_card.md and docs/dataset_card.md filled from real files where available and "TBD" where not. docs/CONTRIBUTIONS.md with a table (member, module, commits) that I will fill in. data/SOURCES.md with dataset, URL, licence, download date placeholders.
- A final pass: remove dead code, run formatter (ruff or black), run the full test suite, tag m2-freeze.

## VERIFY
```
cmake -S . -B build && cmake --build build && ctest --test-dir build
make test && make smoke
```

## DONE WHEN
Everything passes on a fresh clone in a clean virtual environment.


---

# Phase 11 (optional): Fundamentals, optimizers and learning rules

## OBJECTIVE
Produce the course-required foundation experiments on the project's own features.

## BUILD
- ng/sandbox.py (python -m ng.sandbox): four demos each saving one PNG to docs/fig/: broadcasting (L2-normalise an N x 2048 batch and subtract the training mean), inner products and reshape (cosine similarity of near-duplicate headlines; image HxWx3 -> 3xHxW -> 1x3xHxW), truncated SVD of the TF-IDF matrix and of ResNet embeddings (scree plot, top words per singular vector), gradient check plot.
- ng/nnfund.py --compare: train the NumPy fusion MLP with batch GD, SGD (batch 1), mini-batch SGD, Momentum 0.9 and Nesterov 0.9 over 3 seeds; plot validation loss vs epochs and vs wall-clock; report epochs to 95 percent of best validation macro-F1 and final F1 mean and std. Also a 2-parameter logistic model with a loss contour and each optimizer path.
- Ablations (3 seeds each): regularization (none, L2 1e-4, dropout 0.3, both, plus one overfit run on 5 percent of data); activation (step via perceptron rule, sigmoid, tanh); initialization (zeros, small normal, Xavier, He) with activation std per layer at step 0; normalization (with and without BatchNorm); augmentation (none vs JPEG 50-95 + resize 0.5-1.0 + crop) on the U-Net.
- ng/rules.py: Hebbian (one linear unit on the 262 features, weights grow without bound), Oja's rule (use MEAN-CENTERED inputs; converge to the first singular vector from the sandbox), perceptron / LMS on the 6 forensic stats, competitive learning with 6 prototypes, and an RBM (CD-1) on 16x16 binarised ELA patches with 32 hidden units, showing higher free energy on edited patches.
- Every run saves a JSON with parameters (shapes, counts, norms) and hyperparameters (sizes, activation, optimizer, learning rate, batch size, epochs, seed).

## VERIFY
```
pytest tests/test_rules.py tests/test_sandbox.py -q
python -m ng.sandbox && python -m ng.nnfund --compare --smoke
```
Tests: Oja's weight converges to the first singular vector direction (cosine above 0.95) on centered demo data; Hebbian norm grows; all figures are written.

## DONE WHEN
All figures exist in docs/fig/ and the JSON logs exist in runs/.
