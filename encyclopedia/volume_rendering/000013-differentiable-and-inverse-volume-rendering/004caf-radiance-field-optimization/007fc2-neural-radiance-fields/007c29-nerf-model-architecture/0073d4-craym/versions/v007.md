# CRAYM

Also called: Neural Field Optimization via Camera RAY Matching

## Overview
CRAYM is a method for 3D neural field optimization that jointly optimizes camera poses and an implicit field by matching rays across different images to handle noisy camera poses [S1]. It constructs a 3D feature volume to represent the target object, distinguishing itself from standard NeRF approaches by explicitly incorporating geometric priors derived from keypoint-based ray matching to stabilize optimization under pose noise [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images, initial camera poses, and intrinsic parameters [S1].
*   **Outputs:** A 3D feature volume $V$, optimized camera poses, and rendered novel views or 3D reconstructions [S1].

**Data Structures:**
1.  **Feature Volume ($V$):** Represents the 3D feature space, implemented using multi-resolution hash encoding [S1].
2.  **Progressive Feature Mask ($M$):** A mask used to filter out fine-level features during the early iterations of coarse-to-fine training [S1].
3.  **Key Rays ($\{r_k\}$):** Rays issued from cameras through pixel centers associated with surface points having rich textures and sharp features [S1].
4.  **Auxiliary Rays ($\{r_a\}$):** Rays sampled around keypoints to provide contextual or local structural information [S1].

**Network Components:**
1.  **Geometry Network ($\Phi_g$):** Takes a 3D point $p$ sampled along a ray and the feature at $p$ as input to produce an SDF value and opaque density $\sigma$ [S1].
2.  **Texture Network ($\Phi_t$):** Takes output features from the geometry network, ray directions, and the normal at $p$ as inputs to predict color $c(p)$ [S1].

**Algorithm Steps:**

1.  **Key Ray Extraction:**
    *   Detect keypoints on each input image using SuperPoint [S1].
    *   Perform point-to-point matching between image pairs using SuperGlue [S1].
    *   Construct the set of key rays $\{r_k\}$ from the matched points [S1].

2.  **Auxiliary Ray Sampling:**
    *   Sample auxiliary rays $\{r_a\}$ around the keypoints identified in Step 1 to provide contextual information [S1].

3.  **Feature Extraction:**
    *   For a 3D point $p$, extract the feature $f(p)$ from the feature volume $V$ using the progressive feature mask $M$:
        $$ f(p) = M(V(p)) $$
        where $V(p)$ is the value in the feature volume at $p$ [S1].

4.  **Key Rays Enrichment (KRE):**
    *   For each point $p_k$ along a key ray $r_k$, sample points $q_j$ around $p_k$ along the $j$-th auxiliary ray [S1].
    *   Fuse the feature at $p_k$ with the features at $q_j$ using a fusion function $g$ to obtain the enriched feature $f'(p_k)$:
        $$ f'(p_k) = \sum_j g(f(p_k), f(q_j)) $$
        where $f(p_k)$ is the feature of point $p_k$ and $f(q_j)$ is the feature of point $q_j$ [S1].

5.  **Geometry and Texture Prediction:**
    *   Input the enriched feature $f'(p_k)$ and the 3D point $p_k$ into the geometry network $\Phi_g$ to predict the SDF value and a feature vector $f''(p_k)$ [S1].
    *   Input the output features from $\Phi_g$, the ray direction, and the normal at $p_k$ into the texture network $\Phi_t$ to predict the color $c(p_k)$ [S1].

6.  **Matched Rays Coherency (MRC):**
    *   Sample a pair of matched key rays, $r_k$ and $r'_k$, along with their corresponding auxiliary rays during each iteration [S1].
    *   Learn the coherency of features accumulated in the 3D feature volume between the matched key rays to enhance ray matching and account for imprecise matches [S1].

7.  **Joint Optimization:**
    *   End-to-end optimize the feature volume $V$, the geometry network $\Phi_g$, the texture network $\Phi_t$, and the camera poses jointly [S1].
    *   Parameterize the transformation matrices of the cameras as variables in the optimization to account for noise in the initial camera poses [S1].

**Parameters:**
*   **Feature Volume Resolution:** Determined by the multi-resolution hash encoding settings [S1].
*   **Masking Schedule:** The progressive feature mask $M$ is adjusted during training to filter fine-level features in early iterations [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Poses:** Standard methods may fail at high noise levels; CRAYM addresses this by treating poses as optimization variables [S1].
*   **Unreliable Matching:** Keypoint matches may be inaccurate due to occlusion or textureless regions. The MRC module helps disambiguate these mismatches [S1].

## Operating characteristics
Not given in the sources.

## Background
CRAYM was introduced in the paper "CRAYM: Neural Field Optimization via Camera RAY Matching" [S1]. It addresses the limitation of existing approaches that map rays to density and color implicitly without considering geometric priors from multi-view consistency, particularly when camera poses are noisy [S1].

## Sources
[S1] CRAYM: Neural Field Optimization via Camera RAY Matching, https://core.ac.uk/works/318675119, fetched 2026-10-31
