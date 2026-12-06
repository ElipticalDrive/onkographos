# Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging

Also called: Compact FF-3DGS

## Overview
Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging is a post-processing pipeline that consolidates redundant per-pixel 3D Gaussians produced by feed-forward neural networks into a compact, content-adaptive set [S1]. It solves the inefficiency of per-pixel primitive generation, which yields highly redundant representations, by achieving comparable novel view synthesis quality with approximately 1/20th of the Gaussians [S1]. Unlike uniform discretization or detection-based reduction methods, it uses saliency-guided superpixel segmentation to allocate fine segments to textured regions and coarse segments to homogeneous areas, attaching to any feed-forward backbone without retraining [S1].

## How it works
The method takes per-pixel 3D Gaussians from a feed-forward backbone and outputs a compact set of $K$ Gaussians per cluster/scene [S1]. The pipeline consists of seven stages: per-view preprocessing, segmentation, encoding, matching, merging, refinement, and decoding [S1].

### Inputs and Outputs
- **Input:** Input views $I_v$ and a frozen feed-forward Gaussian prediction backbone $f_{FF}$ [S1].
- **Output:** A compact set of 3D Gaussians $G_K = \{G_1, \dots, G_K\}$, where $K$ is a controllable resolution parameter [S1].

### Data Structures
Each Gaussian $G_i$ is parameterized by:
- Mean $\mu_i \in \mathbb{R}^3$ [S1]
- Rotation $q_i \in \mathbb{R}^4$ (quaternion) [S1]
- Scale $s_i \in \mathbb{R}^3$ (diagonal scale vector) [S1]
- Opacity $\alpha_i \in \mathbb{R}$ [S1]
- Spherical Harmonic (SH) coefficients $\hat{c}_{0,i}, \dots, \hat{c}_{M,i}$ for view-dependent color [S1].

The 3D covariance is decomposed as $\Sigma_i = R_i S_i S_i^\top R_i$, where $R_i$ is the rotation matrix derived from $q_i$ and $S_i$ is the diagonal scale matrix derived from $s_i$ [S1]. The color is computed as $c_i = \sum_{k=0}^M \hat{c}_{k,i} H_k(d)$ for view direction $d$ [S1].

### Steps

1. **Per-view Preprocessing:**
   Input views $I_v$ are processed by the frozen feed-forward backbone $f_{FF}$ to produce a set of per-pixel 3D Gaussians $G_{FF}$ [S1].

2. **Segmentation:**
   A saliency map $\lambda_v$ is computed for each view [S1]. This map guides an adaptive superpixel segmentation $M_v$, which groups spatially coherent and perceptually similar per-pixel Gaussians into variable-size clusters [S1]. The segmentation allocates fine segments to textured regions and coarse segments to homogeneous areas [S1].

3. **Encoding:**
   A learned set-attention encoder $M_{enc}$ processes each cluster from $M_v$ [S1]. It compresses the group of per-pixel Gaussians into a compact latent representation $\tilde{G}$ [S1].

4. **Matching:**
   The latent representations $\tilde{G}$ from different views are matched based on geometric overlap and feature similarity [S1].

5. **Merging:**
   A learned merger $M_{mrg}$ consolidates the matched representations from multiple views into a single unified representation [S1].

6. **Refinement:**
   A local self-attention module refines the merged representation [S1].

7. **Decoding:**
   A level-of-detail decoder $M_{dec}$ produces the final set of 3D Gaussians $G_K$ from the refined latent representation [S1].

### Parameters
- **K:** The controllable resolution or number of output Gaussians per cluster/scene, allowing a flexible quality-efficiency trade-off at inference [S1]. Typical values shown in the source are $K=1, K=2, K=4$ [S1].

### Edge Cases and Pitfalls
- **Resolution Control:** The choice of $K$ directly impacts the trade-off between rendering speed and visual quality [S1].

## Operating characteristics
- **Compression Ratio:** The method retains the bulk of novel view synthesis quality at just 1/20th of the Gaussians of a per-pixel method [S1].
- **Rendering Speed:** By reducing the primitive count, the method vastly increases rendering speed for downstream applications [S1].
- **Quality:** It provides better and more robust quality than previous approaches that target primitive reduction, particularly in sparse-view settings [S1].
- **Flexibility:** As a post-processing module, it is backbone-agnostic and attaches to any per-pixel Gaussian predictor without retraining the backbone [S1].
- **Limitations:** The method adds a post-processing step to the inference pipeline, which may increase latency compared to direct feed-forward prediction without merging [S1].

## Background
The method was introduced by Faasch, Kall, and Stachniss in "Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging" [S1]. It addresses the inefficiency of feed-forward 3D Gaussian Splatting variants, which produce per-pixel primitives that are highly redundant [S1]. The work builds on the premise that 3D Gaussian Splatting (3DGS) [17] is a standard choice for scene representation, but its feed-forward variants lack compactness [S1]. The authors propose a structure-aware, superpixel-based primitive merging strategy to consolidate these primitives into a highly compact representation [S1].

## Sources
[S1] Compact Feed-Forward 3D Gaussians via Saliency-Guided Primitive Merging, https://arxiv.org/abs/2608.10712, fetched 2026-10-29
