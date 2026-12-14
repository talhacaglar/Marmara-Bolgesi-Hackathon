# 3D Nose Simulation

[Turkish documentation](README.md) · [Geometry measurements](geometry/DURUM.md) · [Synthetic checks](geometry/tests/test_profile_refine.py)

Four of us built a local 3D face editor in 24 hours at the Marmara Region AI Hackathon, Sakarya University, December 5–6, 2026. Pro Sicht sponsored the challenge. The app reconstructs a textured head from photos and provides twelve editing tools in millimetres and degrees. It is a hackathon prototype with no clinical validation.

![Five input views from a licensed scan](docs/ekran/girdi-gorunumleri.jpg)

![Original and edited 3D head with the same camera](docs/ekran/model.png)

The example views were rendered from the [Lee Perry-Smith scan](https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith) by Infinite, sourced from triplegangers.com, under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The reconstruction uses those views. No volunteers’ images are included.

## How the pipeline works

1. The local FastAPI server checks orientation, blur and pose. The minimum input is a frontal photo and two oblique views. Profiles and a short video are optional.
2. The geometry stage fits one FLAME 2023 Open identity across views using 105 MediaPipe landmarks. It estimates camera parameters for each view and uses the iris diameter as a scale check.
3. Profile silhouettes constrain the nose region. A quality check rejects poor alignment or distorted triangles and preserves the initial fit. Video adds sharp frames from distinct viewing angles.
4. Texture projection and blending produce the textured head. A three.js viewer supports comparisons, measurements, a difference map and export.

![Displacement map in millimetres](docs/ekran/fark-haritasi.png)

## Contributions

- [Talha Çağlar](https://github.com/talhacaglar) implemented multi-view fitting, profile refinement and video frame selection.
- [Musa Emre Toprak](https://github.com/MEmretoprak) built the frontend and handled integration and presentation.
- [Abdulsamet Develi](https://github.com/AbdulsametDeveli) handled texture and backend work.
- [Enes Çatalca](https://github.com/EnesCatalca) developed the editing tools and quality layer.

## What the measurements mean

On one synthetic example with a known 3 mm deformation, the 3D nose midline error fell from **1.94 mm to 0.73 mm**. The recorded measurement comes from the team’s geometry log. The test also checks that vertices outside the nose stay fixed. Separate cases cover a reversed profile, a corrupted contour and a fit with no useful gain. These figures cannot establish accuracy on real patients.

The team recorded 5.1–6.0 seconds for geometry from five photos on an NVIDIA GTX 1650 and i5-11400H. One run with nine additional video frames took 8.1 seconds. These timings exclude texture creation and the rest of the application.

## Run locally

Use Python, Node.js and Git LFS. Start in the repository root.

```bash
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy opencv-python pillow trimesh fastapi uvicorn python-multipart mediapipe torch pytest
cp .env.example .env
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Copy only files you are entitled to use into `assets/`. The following external assets are required for the full workflow.

- `flame2023_Open.pkl` and `FLAME_masks.pkl` from the FLAME distribution
- `mediapipe_landmark_embedding.npz` for the 105-point mapping and `flame_uv.npz` for UV coordinates
- `face_landmarker.task` and `selfie_multiclass_256x256.tflite` from MediaPipe

For the optional dense support and HEIC dependencies see the [installation and licence notes](README.md). Photos and locally supplied assets are excluded from the repository. For the core test and local server use the following commands.

```bash
python -m nosetools.tests.run_all
python -m geometry.tests.run_all
python -m server --mode safe --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The quality preset uses `--mode quality`. The CLI accepts a prepared folder via `python -m server.cli --input data/test/p1 --out jobs/cli_p1 --mode safe`. Inspect the GLB, geometry, overlay images and run summary under the output directory.

## Attribution and limitations

FLAME 2023 Open © Max Planck Institute for Intelligent Systems, [CC BY 4.0](https://flame.is.tue.mpg.de/modellicense.html). Li, T., Bolkart, T., Black, M. J., Li, H., & Romero, J. (2017). *Learning a model of facial shape and expression from 4D scans*. ACM Transactions on Graphics, SIGGRAPH Asia.

The landmark embedding has unresolved redistribution and commercial-use terms. Check the original [model inventory and attribution notes](README.md) before reuse. Side views with occlusions or inconsistent lighting may reduce alignment quality.
