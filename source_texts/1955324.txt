# Text-to-3D via Gaussian Splats — Minimal, Ready-to-Run

This repo gives you a **fully runnable 3D Gaussian Splatting pipeline** with two modes:

**A) Offline Toy Demo (bundled dataset, no internet/GPU build required):**  
Fits a small set of 3D Gaussians to **12 synthetic views** we ship inside `data/toy_multiview`.  
Use this to verify everything works on CPU or GPU without any external downloads.

**B) Text→Multi-View→3D (optional, internet required):**  
Generates an image from a text prompt using Stable Diffusion, converts it to **novel views** via Zero123-XL, then optimizes a 3D Gaussian scene to match those views. This step auto-downloads open weights from Hugging Face (not bundled here).

> This project is designed for **clarity + reproducibility** over raw speed. The splat renderer here is a naive but **fully PyTorch** differentiable renderer—no custom CUDA builds. It is slower than research repos but runs everywhere.

---

## Quickstart (Offline toy demo)

```bash
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Fit 3D Gaussians to the included toy multiview dataset (fast demo config)
python src/train_fit_multiview.py --data data/toy_multiview --iters 300 --H 64 --W 64 --num_gauss 800
# Export .ply and preview renders
python src/export_and_preview.py --checkpoint outputs/ckpt.pt --H 64 --W 64
```

Outputs:
- `outputs/ckpt.pt` — learned 3D Gaussians (PyTorch state dict)
- `outputs/preview_*.png` — renders from random views
- `outputs/scene.ply` — point cloud export for viewers like MeshLab/CloudCompare

## Text→3D mode (optional)

```bash
# Requires internet: downloads SD + Zero123-XL via Hugging Face on first run
pip install -r requirements_text2mv.txt
python src/text_to_multiview.py --prompt "a small red toy car" --out_dir data/generated_views --num_views 12 --H 128 --W 128
python src/train_fit_multiview.py --data data/generated_views --iters 800 --H 128 --W 128 --num_gauss 2000
```

> Tip: Start with small `--iters` and `--num_gauss` to test, then scale.

## Requirements

- **Core (offline demo)**: PyTorch (CPU or CUDA), NumPy, Pillow, Tqdm, Matplotlib, Trimesh
- **Text→3D mode (optional):** Diffusers, Transformers, Accelerate (auto-downloads open weights)

See `requirements.txt` and `requirements_text2mv.txt`.

## Repo layout

```
src/
  gaussian_model.py         # 3D Gaussian parameterization
  splat_renderer.py         # naive differentiable renderer (pure PyTorch)
  cameras.py                # pinhole intrinsics, look-at camera sampler
  train_fit_multiview.py    # optimize Gaussians to match multiview images
  export_and_preview.py     # export .ply + random view renders
  text_to_multiview.py      # (optional) SD + Zero123-XL pipeline
data/
  toy_multiview/            # bundled multiview dataset (images + cameras.json)
outputs/
  ...                       # checkpoints, previews, .ply
```

## Notes & Limits

- This is a **teaching-first** baseline. It is NOT a speed-optimized reproduction of DreamGaussian/DreamFusion.
- The renderer uses a weighted-kernel splat that is differentiable and simple; for research-grade speed/quality, swap with a CUDA rasterizer.
- The optional text→multiview step relies on public model weights and may require a GPU to be practical.

## License

Code is MIT. Generated weights/artifacts are yours.
