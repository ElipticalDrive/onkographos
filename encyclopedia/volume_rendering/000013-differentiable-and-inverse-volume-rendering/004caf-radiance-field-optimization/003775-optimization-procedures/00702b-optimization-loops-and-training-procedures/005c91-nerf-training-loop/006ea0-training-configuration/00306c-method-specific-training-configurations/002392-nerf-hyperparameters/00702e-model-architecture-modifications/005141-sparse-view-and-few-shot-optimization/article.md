# Sparse View and Few-Shot Optimization
## Overview
Sparse View and Few-Shot Optimization addresses the severe overfitting, geometry breakdown, and artifact generation (such as floaters) that occur when training Neural Radiance Fields (NeRF) with a drastically reduced number of input viewpoints, typically $|S| < 20$ [S1, unofficial]. Unlike standard NeRF training which relies on dense multi-view consistency, this family of methods introduces various regularization strategies—such as in-situ depth priors, deformable sampling, pseudo-observation generation via diffusion, or auxiliary reflection rays—to stabilize optimization without requiring large-scale external pre-training datasets [S1, unofficial].

## Shared principles

## Subtopics

### [Simple-NeRF](7371-simple-nerf.md)
Simple-NeRF is a regularization method for sparse-input NeRF that trains two simpler augmented NeRF models in tandem with a main NeRF to provide in-situ depth supervision, mitigating overfitting and shape-radiance ambiguity [Simple-NeRF](7371-simple-nerf.md). It sets itself apart from siblings like WaH-NeRF and FlipNeRF by explicitly constraining the capacity of auxiliary networks (via reduced positional encoding and disabled view-dependence) to provide reliable depth gradients [Simple-NeRF](7371-simple-nerf.md). Choose it when you need a lightweight, training-time depth prior without external models or pre-training.

### [WaH-NeRF](11548-wah-nerf.md)
WaH-NeRF is a training framework designed to mitigate rendering confusion from sparse inputs by addressing sample-position confusion ("WHERE to Sample?") and prediction confusion ("HOW to Predict?") [WaH-NeRF](11548-wah-nerf.md). It sets itself apart from siblings by intervening during the sampling and prediction phases using a Deformable Sampling strategy for seen viewpoints and a Semi-Supervised NeRF paradigm based on pose perturbation for unseen viewpoints, rather than regularizing rendered images post-hoc [WaH-NeRF](11548-wah-nerf.md). Choose it when pose perturbation and adaptive sampling are preferred over auxiliary networks or diffusion models.

### [Deceptive-NeRF/3DGS](11859-deceptive-nerf-3dgs.md)
Deceptive-NeRF/3DGS is a sparse-view reconstruction method that mitigates overfitting and artifacts by densifying input observations with photorealistic pseudo-observations generated via a 2D diffusion model [Deceptive-NeRF/3DGS](11859-deceptive-nerf-3dgs.md). It sets itself apart from siblings like SDS-based regularizers by treating generated pseudo-observations as real training data and alternating between generation and optimization to progressively enrich the training set [Deceptive-NeRF/3DGS](11859-deceptive-nerf-3dgs.md). Choose it when you can afford iterative diffusion generation and need strong 3D consistency for both NeRF and 3DGS.

### [FlipNeRF](12967-flipnerf.md)
FlipNeRF is a regularization method for few-shot novel view synthesis that generates auxiliary 'flipped reflection rays' from original input rays and estimated surface normals to improve rendering quality and surface normal accuracy [FlipNeRF](12967-flipnerf.md). It sets itself apart from siblings by explicitly deriving additional training rays from geometry estimates rather than relying on heuristic unseen viewpoint sampling or pre-training on large datasets [FlipNeRF](12967-flipnerf.md). Choose it when accurate surface normal estimation is critical and you want to avoid external depth priors or diffusion models.

### Few-shot NeRF
#### definition
- NeRF represents a scene as a continuous function $F_\Theta(\cdot)$ implemented by a neural network with parameters $\Theta$, taking 3D coordinates $\mathbf{x}$ and viewing direction $\mathbf{d}$ with positional encoding $\gamma(\cdot)$ to output color $\mathbf{c}$ and density $\sigma$ [S1, unofficial].
#### parameter
- Few-shot NeRF setting: number of input viewpoints $|S|$ is drastically reduced to a few viewpoints, specifically $|S| < 20$ [S1, unofficial].

## Background
The term "Few-shot NeRF" refers to the specific optimization regime where the number of input viewpoints is drastically reduced to a few (e.g., $|S| < 20$), compared to the standard NeRF setting where $|S|$ is normally higher than one hundred [S1, unofficial]. In this regime, NeRF exhibits high divergent behaviors such as geometry breakdown, overfitting to input viewpoints, and generation of artifacts that cloud the empty space between the camera and object, causing performance to drop sharply [S1, unofficial]. Existing frameworks attempted to overcome this by applying regularization techniques at unknown viewpoints to constrain NeRF with additional 3D priors, but these showed limited performance [S1, unofficial]. Subsequent developments in this family, including Simple-NeRF, WaH-NeRF, Deceptive-NeRF, and FlipNeRF, were designed to directly remove ambiguity present in few-shot optimization through in-situ adaptation, deformable sampling, or pseudo-observation generation [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
