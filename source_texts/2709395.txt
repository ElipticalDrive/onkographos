# SeaAnchor-GS

Project repository for:

**SeaAnchor-GS: Identity-Anchored Gaussian Splatting for High-Fidelity Dynamic Underwater Scene Reconstruction**

Accepted by **IEEE Signal Processing Letters (SPL), 2026**.

<p align="center">
  <img src="assets/seaanchorgs_overview.jpg" width="820" alt="SeaAnchor-GS method overview">
</p>

SeaAnchor-GS is a dynamic underwater 3D Gaussian splatting framework. It assigns each Gaussian a persistent identity embedding and predicts time-dependent deformation through identity-time conditioning. The implementation includes dual-branch residual dynamics, confidence-guided multi-view density control, progressive deformation activation, and neighborhood-consistency regularization.

<p align="center">
  <img src="assets/seaanchorgs_comparison.jpg" width="820" alt="Dynamic underwater reconstruction comparison">
</p>

<p align="center">
  <img src="assets/seaanchorgs_results.jpg" width="820" alt="SeaAnchor-GS qualitative results">
</p>

## Abstract

Dynamic underwater novel-view synthesis remains challenging because refraction, scattering, and particle interference undermine correspondence reliability, geometric consistency, and appearance stability. We propose SeaAnchor-GS, an identity-anchored dynamic 3D Gaussian splatting framework for high-fidelity underwater reconstruction. Each Gaussian is associated with a persistent identity embedding and deformed via identity-time conditioning, which improves motion estimation under unstable underwater observations. A dual-branch residual dynamics module captures both dominant motion and fine-scale variations, while confidence-guided sampling, progressive deformation activation, and neighborhood-consistency regularization enhance optimization robustness and model compactness. Extensive experiments on dynamic underwater benchmarks show consistent improvements in reconstruction fidelity and perceptual quality, with a favorable balance between quality, efficiency, and representation compactness. Additional results on a static underwater benchmark further demonstrate strong generalization and competitive reconstruction performance.

## Environment

```bash
conda env create --file environment.yml
conda activate sea-anchor-gs
```

## Data Layout

Put datasets under `data/`:

```text
data/
  <dataset_name>/
    images/
    sparse/
```

COLMAP-style datasets should contain `images/` and `sparse/`.

## Acknowledgements

We thank the authors of [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), [Deformable 3D Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians), and [FastGS](https://github.com/fastgs/FastGS) for their inspiring works and open-source contributions.

## Citation

```bibtex
@article{zhuang2026seaanchorgs,
  author  = {Yaoming Zhuang and Tongrui Liu and Yifan Chao and Li Li and Hao Wu and Chengdong Wu and Zhanlin Liu},
  title   = {{SeaAnchor-GS}: Identity-Anchored Gaussian Splatting for High-Fidelity Dynamic Underwater Scene Reconstruction},
  journal = {IEEE Signal Processing Letters},
  volume  = {33},
  pages   = {2450--2454},
  year    = {2026},
  month   = jun,
  doi     = {10.1109/LSP.2026.3701832}
}
```
