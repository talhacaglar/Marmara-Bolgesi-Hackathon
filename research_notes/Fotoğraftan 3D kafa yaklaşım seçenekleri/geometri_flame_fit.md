# Fitting a person-specific FLAME head to 3–5 phone photos (and an optional short video): methods, codebases, accuracy (state as of 6 Dec 2026)

Scope: geometry only, on a fixed FLAME topology. Texture and nose-editing tools are covered by other researchers. Repo metadata (stars, last push, SPDX license) was read live from the GitHub API on 2026-12-06. Local asset facts were checked directly in `/home/clar/Projects/Hackathon/vision/models/`.

## Q1. Which approach gives the most person-specific shape (especially the nose) from 3–5 phone photos in under ~1 minute end-to-end on an RTX 4060 (8 GB) or CPU?

### Takeaway
The best bet for this hackathon is a custom multi-view landmark fit written from scratch. It shares FLAME 2023 Open shape across views, gives each view its own perspective camera, and fits to MediaPipe landmarks with a visibility mask. Optionally it adds a silhouette/profile-contour term for the ±90° shots. This is the only option that is both fast (seconds) and commercially clean, and it uses only assets already on disk. The published evidence that multi-view landmark fitting beats single-image regressors is strong: Wood et al. got 0.81 mm NoW median from multiple views versus 1.02 mm from a single view. Pixel3DMM's multi-image mode is the most accurate off-the-shelf FLAME fitter, but it is non-commercial, needs a heavy install, and takes about 30 s per image, so it cannot meet the <1 min speed tier.

### Cited Findings
- **Leaderboard context, NoW non-metrical (last updated 27.10.2025; median/mean/std in mm).** TokenFace 0.76/0.95/0.82 (ICCV 2023), FlowFace 0.87/1.07/0.88 (CVPR 2024), LookMa 0.89/1.11/0.93 (SIGGRAPH Asia 2024), MICA 0.90/1.11/0.92 (ECCV 2022), SHeaP 0.95/1.18/0.99 (ICCV 2025), Wood et al. 1.02/1.28/1.08 (ECCV 2022), BeautyNet 1.03 (IEEE TMM 2026), DECA 1.09/1.38/1.18, and the **plain FLAME 2020 template 1.21/1.53/1.31**. The non-metrical evaluation is scale-invariant. — [NoW non-metrical leaderboard](https://now.is.tue.mpg.de/nonmetricalevaluation.html)
- **NoW metrical (absolute mm, no scale in the rigid alignment; page last updated 26.08.2022, so it is stale).** TokenFace 0.97/1.24/1.07, MICA 1.08/1.37/1.17, DECA 1.35/1.80/1.64, FLAME 2020 template 1.49/1.92/1.68. — [NoW metrical leaderboard](https://now.is.tue.mpg.de/metricalevaluation.html)
- **Pixel3DMM on NoW is 0.87/1.07/0.89**, on par with FlowFace. On its own NeRSemble benchmark (L1 in mm) it scores 1.66 for neutral faces against MICA's 1.68, FlowFace's 1.93 and DECA's 2.07; for posed faces it scores 1.66 against FlowFace's 1.96, Metrical Tracker's 2.03, DECA's 2.38 and EMOCAv2's 2.63. The authors note that the gains on posed faces "do not fully carry over" to neutral reconstruction. — [Pixel3DMM arXiv 2505.00615](https://arxiv.org/html/2505.00615v1)
- **Pixel3DMM fitting takes about 30 s per image** (500 Adam steps, "unoptimized implementation"; the GPU is not stated). — [Pixel3DMM arXiv](https://arxiv.org/html/2505.00615v1)
- **Wood et al., dense-landmark fitting with identity shared across views/frames, on NoW:** single view 1.02/1.28/1.08 mm, **multi-view 0.81/1.01/0.84 mm**. On MICC, multi-view mean error is about 1.42–1.43 mm versus 1.61–1.64 mm single-view. — [Wood et al. 2022, arXiv 2204.02776](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **Landmark density matters (Wood et al. NoW validation ablation, mean error):** 68 landmarks 1.38 mm, 320 landmarks 1.24 mm, 703 landmarks 1.17 mm; 703 landmarks without per-landmark uncertainty 1.26 mm. — [Wood et al.](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **Landmark fitting is cheap.** Wood et al.'s real-time system runs at 6.5 ms per frame on a single CPU thread (i5-11600K): 4.1 ms for landmarks and 2.3 ms for the Levenberg–Marquardt fit. The offline multi-view run on a 520-frame sequence took about 3 min for landmarks and about 9 min to optimize. — [Wood et al.](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **Nose-region accuracy on the REALY benchmark (frontal view, mm; nose / cheek / average).** PRNet 1.923 / 1.863 / 2.013; 3DDFA-v2 1.903 / 1.757 / 1.926; Deep3D 1.719 / 1.528 / 1.657; HRN 1.722 / 1.072 / 1.537; DECA 1.694 / 1.479 / 2.010; 3DDFA-V3 1.586 / 1.111 / 1.436. Side view: HRN nose 1.642, 3DDFA-V3 nose 1.623, DECA nose 1.903. — [3DDFA-V3 paper, Table 2 (arXiv 2312.00311v3)](https://arxiv.org/html/2312.00311)
- **Assets on disk** (local inspection of `/home/clar/Projects/Hackathon/vision/models/`):
  - `flame2023_Open.pkl` has 5023 vertices, 9976 faces and `shapedirs` of shape (5023, 3, 400). That is the same topology as FLAME 2020, so barycentric landmark embeddings carry over.
  - The template's bounding box is about 0.218 × 0.319 × 0.228, i.e. the model is in metres.
  - `mediapipe_landmark_embedding.npz` maps only **105 of the 478** MediaPipe points to FLAME barycentric coordinates. Thirteen of them are nose points: MP 2, 4, 5, 6, 97, 98, 129, 168, 195, 197, 326, 327, 358. **No iris points (468–477) are included.**
- **The embedding's origin.** It comes from Zielon's metrical-tracker (`flame/mediapipe/`), whose readme says it holds `lmk_face_idx`, `lmk_b_coords` and `landmark_indices`. Metrical-tracker hard-codes the iris correspondences separately: FLAME vertices left `[4597, 4542, 4510, 4603, 4570]` and right `[4051, 3996, 3964, 3932, 4028]` map to MP 468–472 and 473–477. — [metrical-tracker tracker.py](https://github.com/Zielon/metrical-tracker/blob/master/tracker.py), [mediapipe folder](https://github.com/Zielon/metrical-tracker/tree/master/flame/mediapipe)

### Inferences
- **Regressors pull toward the mean, and the numbers show it.** On NoW non-metrical, the mean FLAME template alone scores 1.21 mm median. DECA is only about 10% better (1.09), MICA about 26% (0.90), SHeaP about 21% (0.95), Pixel3DMM and FlowFace about 28% (0.87), and TokenFace about 37% (0.76). Metrically, DECA is about 9% better than the template and MICA about 28%. Most of each face's error is still the "average face" error.
- **On REALY the nose barely separates methods.** The spread of nose error across very different methods (1.59–1.92 mm) is much narrower than the spread of cheek error (1.07–1.86). HRN, the top method overall in 2023, is *worse* on the nose than DECA (1.722 vs 1.694 frontal). This is consistent with the user's observation that single-image methods land near-average noses. It is circumstantial evidence, not a measured "nose shrinkage" statistic.
- **Multi-view helps, and the effect is large.** Wood et al. gained about 21% from multiple views (1.02 to 0.81 mm). That puts a classic landmark optimizer with views ahead of every single-image regressor except TokenFace. Wood et al. had 703 landmarks with uncertainty; the on-disk embedding has only 105 MediaPipe points, between their 68- and 320-landmark ablation points. So a MediaPipe-105 fit should expect a smaller absolute quality (roughly in the 1.2–1.4 mm mean band per view before multi-view gains). That is an extrapolation, not measured.
- **Recommended primary path for the speed bonus.** Run MediaPipe on 3–5 photos (CPU), then a closed-form/Gauss–Newton fit of 300 shape coefficients plus per-view pose and focal length. This should finish in about 1–5 s, comfortably inside "<1 min upload → editable model". Pixel3DMM would cost about 30 s × 3–5 images plus preprocessing (cropping, segmentation, MICA, two ViT passes) per run, i.e. likely 2–4+ min on a 4060. It fits at most the <5 min or <3 min tier, and it is NC.
- **The profiles (±90°) are what give a person-specific nose profile.** Nose projection, dorsum and tip angle are constrained mainly by the side silhouette. In frontal and 45° views, MediaPipe's nose points mostly constrain width and position, not projection depth. A silhouette/contour term on the profile image is therefore the highest-value addition for the "nose profile ±90°" judging criterion.
- **Iris and a scale prior need to be added by hand.** The on-disk embedding has no iris points. Use the five iris vertex IDs per eye listed above, or pupil centres, plus an iris-diameter prior; see Q4.

### Gaps
- No public benchmark reports nose-only error for FLAME fitting from 3–5 phone photos. REALY reports per-region nose error, but its leaderboard site (realy3dface.com) renders via JS and could not be read. The REALY numbers above come from the 3DDFA-V3 paper's table, which does not include MICA, EMOCA, SHeaP or Pixel3DMM.
- No measured runtime for Pixel3DMM on an 8 GB RTX 4060 was found, nor whether its DINO-ViT inference plus fitting fits in 8 GB VRAM.
- TokenFace (NoW #1) and FlowFace (#2): code and weight availability were not verified in this pass.
- LookMa (Hewitt et al., SIGGRAPH Asia 2024, NoW 0.89): code release status was not verified.
- Wood et al. do not appear to have released code (the paper only points to a project page). Their dense landmark model is not available as a drop-in replacement.

## Q2. For each option: expected quality, runtime, robustness on real phone photos, implementation effort, install friction, license, maturity

### Takeaway
Every learned FLAME regressor or tracker with released weights is non-commercial in practice. Some, like SMIRK and flame-head-tracker, are MIT-coded, but they still need FLAME 2020 and DECA/MICA weights. The only clean commercial path is FLAME 2023 Open (CC-BY-4.0-based, with use restrictions), MediaPipe, and your own fitting code. The embedding `.npz` itself comes from an NC-licensed repo, so declare it in the README or regenerate it. Among reusable repos, SHeaP is by far the easiest install (pure PyTorch); Pixel3DMM is the most accurate but the hardest install; VHAP's multi-view mode assumes calibrated multi-camera rigs.

### Cited Findings

**FLAME 2023 Open (on disk).** The license page says it is "under a Creative Commons Attribution license", usable "for any purpose, including commercial use". It also forbids pornographic content and "fake, libelous, misleading, or defamatory content". FLAME 2017/2019/2020/2023 (non-open) fall under the academic non-commercial license. — [FLAME model license](https://flame.is.tue.mpg.de/modellicense.html)

**Pixel3DMM** (Giebenhain et al., arXiv May 2025; ICLR 2026 poster). Repo: 547 stars, last push 2026-01-12.
- License: **CC BY-NC 4.0**. The author said in issue #1 that "We can currently only publish for non-commercial use"; an earlier Apache-2.0 tag was a copy-paste mistake.
- Install: conda with the CUDA 11.8 nvcc toolchain, `pytorch3d` built from git, `nvdiffrast` from git, an `install_preprocessing_pipeline.sh` that pulls in MICA and other preprocessors, and a FLAME account. FLAME2023_no_jaw is supported via `use_flame2023=True ignore_mica=True`.
- **It has a dedicated multi-image mode.** The suggested command is `track.py ... iters=1500 include_neck=False w_exp=0.1 use_mouth_lmk=False w_shape=0.01 w_shape_general=0.001 normal_super=2000.0 sil_super=1000.0 use_flame2023=True ignore_mica=True is_discontinuous=True`. Default config: `iters 200`, `global_iters 5000`, `size 256`. Losses are UV-correspondence 2000, normal 1000 and silhouette 500, plus eye/iris/lid landmark terms; `global_camera: True`, optimizable focal length (`lr_f 0.1`).
- Preprocessing still "executes MICA".
- Sources: [repo README](https://github.com/SimonGiebenhain/pixel3dmm), [tracking.yaml](https://github.com/SimonGiebenhain/pixel3dmm/blob/main/configs/tracking.yaml), [issue #1 (licensing)](https://github.com/SimonGiebenhain/pixel3dmm/issues/1), [ICLR 2026 listing](https://iclr.cc/virtual/2026/poster/10009198)
- In the paper, the final energy uses UV and normal terms with a MICA identity prior; landmarks and photometric terms appear only as baselines and ablations. The authors say the prior networks "cannot currently use multi-view information"; only the optimization energy extends to multiple views. — [arXiv 2505.00615](https://arxiv.org/html/2505.00615v1)

**SHeaP** (Schoneveld et al., ICCV 2025). Repo: 42 stars, last push 2026-05-04.
- License: **CC BY-NC 4.0**.
- Single-image ViT that regresses FLAME shape, expression and pose; trained only on 2D data via 2D Gaussian splatting.
- NoW: 0.95 median on the leaderboard (paper validation 0.93/1.16).
- Install: "We just require `torch>=2.0.0`", then `pip install .` or `uv sync`. Input is a 224×224 head crop. Needs FLAME2020 `generic_model.pkl` (NC) converted with `convert_flame.py`.
- Two checkpoints: "paper" (best on NoW) and "expressive".
- Sources: [repo](https://github.com/nlml/SHeaP), [paper](https://arxiv.org/html/2504.12292v2), [ICCV page](https://openaccess.thecvf.com/content/ICCV2025/html/Schoneveld_SHeaP_Self-Supervised_Head_Geometry_Predictor_Learned_via_2D_Gaussians_ICCV_2025_paper.html)

**MICA** (ECCV 2022). Repo: 667 stars, last push 2025-03-17.
- License: MPI "Software Copyright License for non-commercial scientific research purposes".
- Uses an ArcFace (insightface) identity backbone; the models go in `~/.insightface/models/`. Demo is `demo.py` on a folder of images and outputs a `.ply` plus `.npy` per subject. Uses FLAME2020.
- NoW: 0.90 non-metrical, 1.08 metrical.
- Sources: [repo](https://github.com/Zielon/MICA), [LICENSE](https://github.com/Zielon/MICA/blob/master/LICENSE)

**Metrical Photometric Tracker** (ECCV 2022). Repo: 409 stars, **last push 2023-07-23**, so not maintained.
- MPI NC license.
- Monocular video only; needs MICA `identity.npy`. Optimizes FLAME, texture and pinhole intrinsics (focal length initialized as 5000/image size) using 68-point and MediaPipe dense landmark losses plus photometric terms.
- Source: [repo](https://github.com/Zielon/metrical-tracker)

**flame-head-tracker** (Peizhi Yan; v4.1, 2 Aug 2025). Repo: 166 stars, last push 2026-06-28.
- Code is MIT, but the LICENSE says it "contains dependencies (such as FLAME, DECA, MICA, etc.) that are subject to their own license terms". The ear landmarker is "for RESEARCH purpose ONLY".
- Single-image reconstruction plus monocular video tracking. **No multi-view mode.**
- About **0.9 s/frame** in landmark mode and 1.9 s/frame photometric (RTX 4090). Optimizable FOV; outputs a 300-dim shape and 100-dim expression.
- Needs CUDA 11.7, torch 2.0.1, FLAME 2020, DECA tar, MICA tar, BFM albedo conversion, face parsing, and MediaPipe `face_landmarker.task`. Recommends ≥8 GB GPU memory.
- Source: [repo](https://github.com/PeizhiYan/flame-head-tracker)

**VHAP** (Shenhan Qian). Repo: 390 stars, last push 2026-08-24.
- License: **CC-BY-NC-SA-4.0**, plus a Toyota Motor Europe statement that "Any commercial use ... without an express license" is prohibited.
- Photometric FLAME tracking via differentiable rasterization. Multi-view mode is built for **NeRSemble (16 calibrated views)**; monocular videos are also supported. Batching (2025-07-08) gave about 3× speed-up for monocular video.
- Needs a CUDA 12.1 toolkit, a **custom nvdiffrast fork** (back-face culling), and the STAR landmark detector. The README warns that photometric alignment is "sometimes sensitive" and that fewer views need lower texture-TV regularization.
- Source: [repo](https://github.com/ShenhanQian/VHAP)

**DECA** (SIGGRAPH 2021). Repo: 2544 stars, last push 2023-07. MPI NC license. NoW 1.09 / metrical 1.35. — [repo](https://github.com/yfeng95/DECA), [NoW](https://now.is.tue.mpg.de/nonmetricalevaluation.html)

**EMOCA v2.** Repo: 865 stars, last push 2024-12. MPI NC license. NeRSemble L1: neutral 2.21, posed 2.63 (it exaggerates expressions per the Pixel3DMM authors). — [repo](https://github.com/radekd91/emoca), [Pixel3DMM](https://arxiv.org/html/2505.00615v1)

**SMIRK** (CVPR 2024). Repo: 408 stars, last push 2024-05. **MIT code**, but needs FLAME (registration) and a pytorch3d wheel for py39/cu117/pt201; weights come from Google Drive. Expression-focused; not on the NoW leaderboard. — [repo](https://github.com/georgeretsi/smirk)

**SPECTRE.** Repo: 311 stars. **CC BY-NC-SA 4.0**. Visual-speech / lip-focused video method. — [repo](https://github.com/filby89/spectre)

**3DDFA-V3** (CVPR 2024; arXiv v3 17 Apr 2024). Repo: 404 stars, last push 2024-11. Repo SPDX is **MIT**; the paper on arXiv is CC BY-NC-ND 4.0. Old torch 1.12/cu102 stack, nvdiffrast or a CPU renderer. REALY frontal nose 1.586 mm, the best in that table. — [repo](https://github.com/wang-zidu/3DDFA-V3), [paper](https://arxiv.org/html/2312.00311)

**HRN** (CVPR 2023). Repo: 549 stars, last push 2024-07. **Apache-2.0** code. Needs pytorch3d, nvdiffrast and several apt GL packages. "Top-1" on REALY in 2023; REALY frontal nose 1.722. — [repo](https://github.com/youngLBW/HRN), [3DDFA-V3 Table 2](https://arxiv.org/html/2312.00311)

**TEASER** (ICLR 2025, arXiv 2502.10982). Expression-focused FLAME regressor with implicit tokens; code is said to be available. Repo and license not verified. — [arXiv](https://arxiv.org/abs/2502.10982v3), [project page](https://julia-cherry.github.io/TEASER-PAGE)

**MediaPipe Iris metric scale** (2020). Assumes a horizontal iris diameter of **11.7 ± 0.5 mm**. Distance-to-camera error was a mean relative 4.3% (std 2.4%), validated against an iPhone 11 depth sensor with over 200 participants; uses EXIF focal length for single photos. — [Google Research blog](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)

### Inferences

Per-option summary for a 4060 / 24 h hackathon (efforts and runtimes are estimates):

1. **Custom multi-view landmark fit** (FLAME 2023 Open + MediaPipe + 105-point embedding + iris vertices + optional silhouette).
   - Effort: about 4–8 h from scratch in NumPy/PyTorch. No CUDA compile.
   - Runtime: well under 10 s for 3–5 images on CPU, with MediaPipe dominating.
   - Robustness: inherits MediaPipe's robustness on frontal and 45° phone photos; weaker at 90°.
   - License: commercial-friendly, apart from the NC provenance of the embedding file (see Q4/R).
   - Quality: noticeably more person-specific than single-image regressors for global shape (multi-view gain per Wood et al.). The nose profile depends on adding the profile silhouette term.
2. **Pixel3DMM multi-image.**
   - Quality: highest of the off-the-shelf options (NoW 0.87; best NeRSemble numbers).
   - Install: about 2–4 h, with real risk of pytorch3d/nvdiffrast/CUDA 11.8 build trouble on a 2026 Linux distro.
   - Runtime: about 30 s per image plus preprocessing, i.e. minutes per person.
   - License: CC BY-NC; MICA in the preprocessing is NC.
   - Best used as an offline "quality" comparison, not for the timed Person-1 path.
3. **SHeaP** (or another feed-forward regressor) as initializer or fallback.
   - Install under 1 h; runs in milliseconds per image.
   - License: NC (code and weights CC BY-NC; needs FLAME 2020 NC).
   - Gives only near-average noses (NoW 0.95). Predicting per view and averaging shape codes is a cheap baseline but does not enforce geometric consistency.
   - Its FLAME 2020 parameters are not the FLAME 2023 Open basis (2023 Open has 400 combined components). Converting means a vertex-level least-squares refit, which is trivial since the topology is identical.
4. **flame-head-tracker.** Easiest "complete" tracker with MediaPipe built in and about 1 s/frame on a 4090, but it has no multi-view support and depends on the NC DECA/MICA/FLAME 2020 stack. Adapting it to unordered multi-view photos means rewriting its loop, which is about as much work as option 1.
5. **VHAP and metrical-tracker.** Not a fit. VHAP multi-view expects calibrated rigs and photometric optimization, with an NC/Toyota license. Metrical-tracker is a monocular, video-only, unmaintained NC repo.
6. **3DDFA-V3 and HRN.** Permissive code and good REALY nose numbers. They are likely not on FLAME topology (REALY lists BFM/Deep3D/HIFI3D-style templates; see Gaps). Using them would require a cross-topology registration, which defeats the fixed-topology requirement.

### Gaps
- Not verified whether 3DDFA-V3 and HRN output BFM / HIFI3D++ topology; the base models' own licenses (e.g. BFM is typically non-commercial) were not checked in this pass.
- The license of the insightface/ArcFace weights used by MICA was not checked here; it is commonly reported as non-commercial research only.
- The MediaPipe Face Landmarker model license (Apache-2.0 per MediaPipe) was not re-fetched in this pass.
- TEASER, TokenFace, FlowFace and LookMa: repo and license status are unverified.
- No hard numbers on 4060-vs-4090 slowdown for these trackers.

## Q3. How do the best recent (2024–2026) methods use multiple views or video frames? Can video frames be added cheaply as extra views?

### Takeaway
Released state-of-the-art FLAME fitters still use per-image priors and do the multi-view fusion only in the optimization. That means one shared identity (shape) vector, per-view (or per-frame) pose, expression and camera, and a joint energy. This is exactly the structure of a custom landmark fitter. Video frames are almost free to add as extra views: sample 8–15 frames spread over yaw, run MediaPipe, and add their rows to the same least-squares system with per-frame pose and expression. Feed-forward multi-view FLAME estimators appeared in 2026 (FFAvatar), but they target avatar appearance and their code and licenses were not verified.

### Cited Findings
- **Wood et al. share one identity across frames and cameras; expression and pose vary per frame.** In multi-view mode they optimize each camera's rotation, translation and focal length; with unknown focal they initialize to a 45° horizontal FOV, principal point at the image centre. Optimizers: L-BFGS offline, Levenberg–Marquardt with Cholesky in real time. Multi-view NoW is 0.81 vs 1.02 mm single-view. — [Wood et al.](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **Pixel3DMM extends only its optimization energy to multiple views.** Its priors are single-image, and the authors list DUSt3R-like multi-view and RollingDepth-like video inputs as future work. Video tracking has an online per-frame stage (`iters`) and a joint stage (`global_iters 5000`, `batch_size 16`; the script "will crash" when the video has fewer frames than `batch_size`). Multi-image mode sets `is_discontinuous=True`. — [paper](https://arxiv.org/html/2505.00615v1), [README](https://github.com/SimonGiebenhain/pixel3dmm), [tracking.yaml](https://github.com/SimonGiebenhain/pixel3dmm/blob/main/configs/tracking.yaml)
- **flame-head-tracker video mode** saves per-frame `.npz` files in which "shape coefficients and texture coefficients ... are actually same (canonical shape and texture)"; expression, jaw, eye, light and camera are per-frame. — [repo](https://github.com/PeizhiYan/flame-head-tracker)
- **VHAP multi-view** initializes shape and appearance on the first frame and then tracks sequentially, using all 16 NeRSemble views in the optimization. — [VHAP NeRSemble doc](https://github.com/ShenhanQian/VHAP/blob/main/doc/nersemble.md)
- **FFAvatar (arXiv 2605.15320, 2026)** fuses several unposed portraits with a "Multi-view Query-Former" and a learned FLAME estimator, end-to-end. A separate FFAvatar (arXiv 2606.30347) does feed-forward 4D avatars from one or more portraits. **Head Anything (arXiv 2611.31143)** generates heads from a few images and uses Pixel3DMM for per-image FLAME fitting. **3DRealHead (arXiv 2604.13171)** takes 1–3 neutral images. These details come from search snippets only, not full texts. — [FFAvatar 2605.15320](https://arxiv.org/html/2605.15320), [FFAvatar 2606.30347](https://arxiv.org/html/2606.30347v1), [Head Anything](https://arxiv.org/html/2611.31143), [3DRealHead](https://arxiv.org/html/2604.13171)
- **Pix2NPHM (arXiv 2512.17773, Dec 2025)** regresses NPHM (neural implicit, not fixed FLAME topology). It reports +21% on the NeRSemble single-image benchmark and +6% on NoW neutral versus the best public method. — [arXiv 2512.17773](https://arxiv.org/html/2512.17773v1)
- **Profile views.** A 2026 CVPR-workshop preprint proposes a profile-specific FLAME regressor with visibility-aware jawline regularization. It notes that "most learning-based 3DMM regressors are developed and evaluated on near-frontal images" and that at near-90° yaw the signal is mostly boundary/silhouette. No code or numbers were found. — [Kanaya & Saito, arXiv 2605.01746](https://arxiv.org/abs/2605.01746)

### Inferences
- **Shared identity, per-view nuisance parameters.** With fixed per-view rotation R_v, translation t_v and focal length f_v, each perspective landmark equation u·(r₃·x + t_z) = f·(r₁·x + t_x) is linear in the 3D point x. Because x = μ_l + B_l·β (barycentric-interpolated FLAME template plus shape blendshapes; neutral pose, so LBS reduces to a rigid transform), it is linear in β. So the fit can alternate:
  - (a) per-view PnP (`cv2.solvePnP` or a small Gauss–Newton step, including f if EXIF is missing), given the current shape;
  - (b) one regularized linear solve for β (Tikhonov / Gaussian prior on the 300 coefficients), optionally re-weighted by 1/depth to approximate true reprojection error.

  Five to ten alternations should converge in milliseconds. This is a standard DLT-style reformulation and was not taken from a specific paper.
- **Video as extra views is cheap with this structure.** Each extra frame adds about 2 × (number of visible landmarks) rows plus 6–7 pose/focal unknowns; MediaPipe runs in real time. The risk is motion blur and expression change during a head turn. Use per-frame expression with a strong prior, or keep only frames with low blendshape scores, which MediaPipe's face landmarker exposes; flame-head-tracker stores those 52 scores.
- **Choosing frames.** Prefer frames that fill yaw gaps (about ±20°, ±30°, ±60°) over many near-duplicate frames. The nose profile gains most from frames near ±60–90°, where MediaPipe still detects the face plus the silhouette.

### Gaps
- No verified released code for a feed-forward multi-view FLAME regressor in 2025–2026; FFAvatar code and license status unknown.
- No source quantifies how much of Wood et al.'s 21% multi-view gain carries over to sparse MediaPipe landmarks with 3–5 views.

## Q4. What are the concrete failure modes (45° self-occlusion, MediaPipe depth bias, expression leakage, selfie perspective distortion) and their mitigations?

### Takeaway
The four practical killers, with fixes:
- **Hallucinated occluded landmarks at 45°/90°:** mask by FLAME vertex visibility per view, and use silhouette/contour at profiles.
- **Wrong focal length or selfie distance:** use a perspective camera initialized from EXIF and optimize f; tell users to shoot at ≥1 m. At 30 cm the nasal base looks about 30% wider than at 5 ft.
- **Expression leakage into shape:** per-view expression with a strong prior, or a shared neutral expression, and no mouth landmarks.
- **Scale ambiguity:** FLAME is metric; add the 11.7 mm iris prior and the identity prior.

Never fit MediaPipe's z coordinate as metric depth.

### Cited Findings
- **Selfie perspective.** Ward et al. (JAMA Facial Plastic Surgery, 2018) modelled projection versus camera distance. Media summaries report the nasal base appearing about 30% wider at about 12 in (30 cm) than at 5 ft (CBC: 30% for males, 29% for females). At standard portrait distance the difference is essentially zero. A published letter disputes that the photos themselves are "distorted" and attributes the effect to the viewing distance. — [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC5876805), [CBC](https://amp.cbc.ca/news/health/selfies-distort-nose-1.4566113), [Live Science](https://www.livescience.com/61896-why-selfies-distort-your-face-math.html)
- **Metric scale from the iris.** Horizontal iris diameter is about 11.7 ± 0.5 mm across a wide population. MediaPipe Iris uses it with EXIF focal length to get metric distance (4.3% mean relative error in Google's evaluation). — [Google Research blog](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)
- **Focal length is optimized in all serious trackers:**
  - metrical-tracker optimizes `focal_length` (Adam lr 0.05 in `optimize_camera`, initialized as 5000/image size);
  - Pixel3DMM optimizes focal length (`lr_f 0.1`);
  - flame-head-tracker v4.1 "supports optimizable camera FOV";
  - Wood et al. initialize unknown focal length to a 45° HFOV.
  - Sources: [metrical-tracker](https://github.com/Zielon/metrical-tracker/blob/master/tracker.py), [Pixel3DMM config](https://github.com/SimonGiebenhain/pixel3dmm/blob/main/configs/tracking.yaml), [flame-head-tracker](https://github.com/PeizhiYan/flame-head-tracker), [Wood et al.](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **Expression/identity entanglement.** The Pixel3DMM authors state that optimization-based fitting cannot fully disentangle identity and expression without special priors. Their multi-image recipe lowers shape regularization (`w_shape=0.01`) and disables mouth landmarks and the neck (`use_mouth_lmk=False`, `include_neck=False`, "Often the neck is underconstraint"). — [paper](https://arxiv.org/html/2505.00615v1), [README](https://github.com/SimonGiebenhain/pixel3dmm)
- **Occlusion and silhouettes.** Pixel3DMM uses an occlusion filter (`occ_filter: True`), outlier rejection on UV correspondences (`dist_uv 20`, `delta_uv`) and a silhouette loss (`sil_super`). VHAP notes that contour colours close to the background make static offsets "go wild", and that collars occluding the neck distort it. — [Pixel3DMM config](https://github.com/SimonGiebenhain/pixel3dmm/blob/main/configs/tracking.yaml), [VHAP README](https://github.com/ShenhanQian/VHAP)
- **Profile views.** At near-90° yaw the face is largely occluded and the signal is dominated by the boundary. Landmark-based methods there rely on 2D cues (eyes, mouth, ears, silhouette). — [arXiv 2605.01746](https://arxiv.org/abs/2605.01746)
- **Landmark uncertainty.** Weighting landmarks by learned uncertainty improved NoW validation mean from 1.26 to 1.17 mm (703 landmarks). — [Wood et al.](https://ar5iv.labs.arxiv.org/html/2204.02776)
- **License failure mode.** The `mediapipe_landmark_embedding.npz` on disk is distributed inside metrical-tracker, whose LICENSE is the MPI "non-commercial scientific research purposes" license. — [metrical-tracker LICENSE](https://github.com/Zielon/metrical-tracker/blob/master/LICENSE)

### Inferences

Failure-mode list (codes for later reference):

- **F1, self-occlusion at ±45°.** MediaPipe always outputs all 478 points, including far-side cheek/jaw points it cannot see; these are template guesses.
  - Mitigation: per view, keep only embedded landmarks whose FLAME vertex normal faces the camera (after the first pose estimate), plus midline points. The nose midline points MP 4/5/6/168/195/197 stay visible at 45°.
  - Down-weight the jaw/cheek contour, which slides along the occluding contour.
- **F2, MediaPipe depth bias.** MediaPipe z is relative, not metric depth. Use only 2D (x, y) reprojection residuals; let multi-view triangulation supply depth. At ±90°, MediaPipe may fail or produce degenerate meshes; fall back to segmentation-mask silhouette fitting for those images. The selfie_multiclass model on disk gives the face/hair/body mask.
- **F3, perspective / unknown intrinsics.** EXIF `FocalLengthIn35mmFilm` → f_px ≈ f35 · diag_px / 43.27 mm (the full-frame diagonal) is a good initialization. Phone main cameras are about 24–26 mm equivalent, i.e. a wide FOV, so distance matters more than lens.
  - Weak-perspective is acceptable only at ≥1 m. Selfie-distance images need a full perspective model, and a weak-perspective fit would bake the "wider nose" into the identity.
  - Optimize f per image with a prior around the EXIF value.
- **F4, expression leakage.** Ask for a neutral, closed-mouth expression. Fit per-view expression with a strong L2 prior, or one shared expression. Exclude mouth landmarks from the shape solve. Optionally gate frames by MediaPipe blendshape scores.
- **F5, scale and depth ambiguity with few views.** FLAME's metric template plus the shape prior fixes the rough scale. Add an iris-diameter term (11.7 mm) using MP iris points 468–477 and the FLAME iris vertex IDs from metrical-tracker. Inter-view baseline (45°) fixes depth far better than any single-image cue.
- **F6, shape-prior strength.** A strong prior reproduces the "average nose". Lower the shape regularization as the number of views grows (Pixel3DMM's multi-image recipe drops `w_shape` from 0.2 to 0.01). Consider a nose-region-only extra freedom (per-vertex offsets on the FLAME nose mask from `FLAME_masks.pkl` with a Laplacian smoothness term) driven by the profile silhouette. That keeps topology fixed while escaping the PCA span. This idea is not tested by any cited source.
- **F7, licensing.** For a project whose rights pass to Pro Sicht, the clean stack is FLAME 2023 Open + MediaPipe + own code. The embedding npz should either be declared (NC origin) or regenerated: pick barycentric points on the FLAME 2023 Open template for the MediaPipe canonical points, which takes about 1–2 h. Any use of SHeaP, Pixel3DMM, MICA, DECA, EMOCA, VHAP or SPECTRE must be flagged NC in the README.

### Gaps
- No primary source was found that quantifies MediaPipe landmark/depth error as a function of yaw, or MediaPipe's detection rate on true 90° profiles.
- No primary source was found for a typical interpupillary-distance prior (often quoted as about 63 mm for adults); not verified, so it is not used as a citation here.
- The Ward et al. "30%" figure is reported via secondary press; the PMC full text was not fetched to confirm exact per-feature numbers (nasal base vs tip).
