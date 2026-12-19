# Blur and Transient Modeling
## Overview
This family addresses temporal dynamics and transient artifacts in 3D reconstruction, specifically handling moving occluders, non-line-of-sight (NLOS) phenomena, and real-world capture imperfections like motion blur [S1]. It distinguishes itself from static reconstruction methods by explicitly modeling time-varying components or transient signals, either through neural fields for NLOS [Neural Transient Field (NeTF)](4692-neural-transient-field-netf.md) or via unsupervised Gaussian separation for dynamic scenes [SWAG](6875-swag.md) [G]. See also sibling methods [Projected Color-Guided Dynamic NeRF](7523-projected-color-guided-dynamic-nerf.md), [On-the-Fly Dynamic NeRF Training](7582-on-the-fly-dynamic-nerf-training.md), [Temporal 3D Gaussian Splatting](9169-temporal-3d-gaussian-splatting.md), [3DGStream](9203-3dgstream.md), [Deformation Field Modeling](13852-deformation-field-modeling.md), [4D-GS](17368-4d-gs.md), and [Temporal Input Conditioning](17390-temporal-input-conditioning.md) [G].

## Shared principles
Builds on [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md) [G].

## Subtopics

### [Neural Transient Field (NeTF)](4692-neural-transient-field-netf.md)
NeTF is a neural modeling framework for Non-Line-of-Sight (NLOS) imaging that recovers the 5D transient function in both spatial location and direction, implicitly represented by a Multi-Layer Perceptron (MLP). Unlike NeRF, which parametrizes input training data along lines (rays), NeTF parametrizes input training data on spherical wavefronts. It sets itself apart by producing sharper edges for semi-occluded scenes and separating different parts of a mesh without adhesion, whereas methods like DLCT exhibit adhesion. Choose it when reconstructing hidden scenes from sparse SPAD measurements where spherical wavefront parameterization is required. See [Neural Transient Field (NeTF)](4692-neural-transient-field-netf.md).

### [SWAG](6875-swag.md)
SWAG is a method for unsupervised transient Gaussian splatting that extends 3D Gaussian Splatting (3DGS) by conditioning Gaussians on learned appearance embeddings and training unsupervised transient Gaussians to ignore occluders. It distinguishes itself from siblings like NeTF by operating directly in the Gaussian splatting domain rather than a neural field, yielding state-of-the-art results on diverse photo scenes by explicitly modeling and discarding transient distractors. Choose it for dynamic scene reconstruction where occluders or transient objects must be isolated from the static scene representation. See [SWAG](6875-swag.md).

### Blur Modeling in 3D GS
Techniques to explicitly incorporate blur modeling during training to address real-world capture issues like motion blur and defocus blur [S1]. The method employs coarse-to-fine kernel optimization [S1] and photometric bundle adjustment [S1].

### Blur Simulation and Detection
A strategy to mitigate the negative influence of blurry training data by simulating blur on rendered images and down-weighting blurry reference images during training [S2]. The approach injects blur into the rendered image patch $C$ to obtain blurred rendered image $\hat{C}$, mimicking real-world blurry effects [S2]. It calculates rendering loss by comparing $\hat{C}$ with the ground-truth image patch $C_{gt}$ [S2]. It calculates blurriness scores for images using a content-aware blur detection approach [S2], and down-weights the importance of samples during training using pre-computed quality-aware weights $\omega^t_b$ [S2].

## Background
The challenge of modeling transients and blur in 3D reconstruction arises from the limitations of standard static assumptions [G]. In NLOS imaging, standard ray-based parameterizations fail to capture the complex wavefront interactions, necessitating spherical parameterization as introduced in NeTF [S1]. In general 3D Gaussian Splatting, while efficient, the approximations contribute to artifacts such as aliasing and blur, limiting accuracy in real-world captures with motion or defocus [S1]. Recent approaches address these by incorporating blur modeling via kernel optimization and bundle adjustment [S1]. Furthermore, in-the-wild data inevitably contains artifacts like motion blur, which deteriorates rendering quality; strategies to simulate and detect these blurs allow for robust training by down-weighting low-quality samples [S2].

## Sources
[S1] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S2] Hybrid Neural Rendering for Large-Scale Scenes with Motion Blur, http://arxiv.org/abs/2304.12652v1, fetched 2026-10-27
