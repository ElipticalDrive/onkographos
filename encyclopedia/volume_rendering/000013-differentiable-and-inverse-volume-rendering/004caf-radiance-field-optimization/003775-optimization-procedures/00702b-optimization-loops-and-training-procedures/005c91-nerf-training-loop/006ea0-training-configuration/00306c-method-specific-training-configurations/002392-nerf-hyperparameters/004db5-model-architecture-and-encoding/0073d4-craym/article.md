# CRAYM
Also called: Neural Field Optimization via Camera RAY Matching

## Overview
CRAYM is a method for 3D neural field optimization that jointly optimizes camera poses and an implicit field to handle noisy camera poses [S1]. It constructs a 3D feature volume $V$ and optimizes it by matching rays across different images, using key rays for structural priors and auxiliary rays for contextual enrichment [S1]. Unlike standard NeRF approaches that assume known poses or use ray-wise networks, CRAYM explicitly parameterizes camera transformations as optimization variables and enforces coherency between matched rays [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images with initial (potentially noisy) camera poses [S1].
*   **Outputs:** A 3D feature volume $V$, optimized camera poses, and trained geometry network $\Phi_g$ and texture network $\Phi_t$ for novel view synthesis or 3D reconstruction [S1].

**Data Structures:**
*   **Feature Volume $V$:** Represented using multi-resolution hash encoding [S1]. Exact layout details (fields, sizes, bit packing) are not given in the sources [S1].
*   **Progressive Feature Mask $M$:** A mask used to filter out fine-level features during early iterations of coarse-to-fine training [S1]. Exact layout details are not given in the sources [S1].
*   **Key Rays $\{r_k\}$:** Rays issued from cameras through pixel centers, associated with surface points having rich textures and sharp features [S1].
*   **Auxiliary Rays $\{r_a\}$:** Rays sampled around keypoints to provide contextual or local structural information [S1].
*   **Geometry Network $\Phi_g$:** Takes a 3D point $p$ and its feature as input [S1].
*   **Texture Network $\Phi_t$:** Takes output features from $\Phi_g$, ray directions, and normal at $p$ as input [S1].

**Steps:**
1.  **Ray Selection:** Detect keypoints on input images using SuperPoint and perform point-to-point matching between image pairs using SuperGlue to obtain sparse ray-to-ray matchings [S1]. Define the set of key rays $\{r_k\}$ from these matches [S1]. Sample auxiliary rays $\{r_a\}$ around the keypoints [S1].
2.  **Feature Extraction:** For a point $p$ in the 3D feature volume, extract the feature $f(p)$ using the multi-resolution hash encoding $V$ and the progressive feature mask $M$ [S1].
3.  **Key Rays Enrichment (KRE):** For each point $p_k$ along a key ray $r_k$, sample points $q_j$ around $p_k$ along the $j$-th auxiliary ray [S1]. Fuse the feature $f(p_k)$ and the features $f(q_j)$ using a fusion function $g$ to obtain the enriched feature $f'(p_k)$ [S1].
4.  **Geometry Prediction:** Input the point $p_k$ and the enriched feature $f'(p_k)$ into the geometry network $\Phi_g$ [S1]. $\Phi_g$ outputs an SDF value and a feature vector $f''(p_k)$ [S1]. Convert the SDF value to opaque density $\sigma$ for rendering [S1].
5.  **Color Prediction:** Input the output features from $\Phi_g$, the ray direction, and the normal at $p_k$ into the texture network $\Phi_t$ [S1]. $\Phi_t$ predicts the color $c(p_k)$ [S1].
6.  **Matched Rays Coherency (MRC):** For a pair of matched key rays $r_k$ and $r'_k$, sample corresponding auxiliary rays during each iteration [S1]. Learn the coherency of features accumulated in the 3D feature volume between the matched key rays to enhance ray matching and account for imprecise matches [S1]. This module disambiguates camera ray matchings and reduces the influence of mismatched rays [S1].
7.  **Joint Optimization:** Optimize the feature volume $V$, the geometry network $\Phi_g$, the texture network $\Phi_t$, and the camera poses jointly [S1]. Camera poses are parameterized as variables in the optimization [S1]. Use coarse-to-fine training with the progressive feature mask $M$ [S1].

**Formulas:**
*   Feature extraction: $f(p) = M(V(p))$, where $f(p)$ is the feature of point $p$, $V(p)$ is the value in the feature volume at $p$, and $M$ is the progressive feature mask [S1].
*   Key Rays Enrichment: $f'(p_k) = \sum_j g(f(p_k), f(q_j))$, where $p_k$ is a point along key ray $r_k$, $\{q_j\}$ are points around $p_k$ sampled along the $j$-th auxiliary ray, and $g$ is the feature fusion function [S1].

**Parameters:**
*   Multi-resolution hash encoding: Used to represent $V$ [S1].
*   SuperPoint/SuperGlue: Used for keypoint detection and matching [S1].
*   Progressive feature mask $M$: Filters fine-level features during early iterations of coarse-to-fine training [S1].
*   Typical values: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Poses:** The method is designed to handle noisy camera poses via joint optimization, but initial matches from SuperGlue may be unreliable due to occlusion or poor matching [S1].
*   **Coarse-to-Fine Training:** The progressive feature mask $M$ is critical for stabilizing early training by filtering fine details [S1].
*   **Precision, Boundaries, Degenerate Input:** Not given in the sources [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Handles noisy camera poses; robust to mismatched rays via MRC; provides structural priors via KRE [S1].
*   **Limitations:** Relies on keypoint detection and matching which may be inaccurate; complexity of joint optimization [S1].
*   **When to use:** When camera poses are noisy or unknown; when robustness to mismatched features is required [S1].
*   **When not:** When high-quality poses are already available and computational resources are limited [S1].

## Background
CRAYM was proposed to address the failure of existing methods at high noise levels in camera poses [S1]. It builds on the idea of mapping rays to density and color implicitly but introduces ray matching across images to formulate geometric priors [S1]. The method uses multi-resolution hash encoding for the feature volume, building on prior work [27] [S1]. It was developed to improve robustness in 3D neural field optimization [S1].

## Sources
[S1] CRAYM: Neural Field Optimization via Camera RAY Matching, https://core.ac.uk/works/318675119, fetched 2026-10-31
