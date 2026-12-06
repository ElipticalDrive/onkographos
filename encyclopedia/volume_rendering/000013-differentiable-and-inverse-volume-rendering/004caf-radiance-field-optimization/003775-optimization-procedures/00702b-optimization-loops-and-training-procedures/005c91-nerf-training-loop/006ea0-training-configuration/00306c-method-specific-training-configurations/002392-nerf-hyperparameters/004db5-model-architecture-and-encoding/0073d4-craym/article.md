# CRAYM
Also called: Neural Field Optimization via Camera RAY Matching

## Overview
CRAYM is a method for 3D neural field optimization that jointly optimizes camera poses and an implicit field to handle noisy camera poses [S1]. It constructs a 3D feature volume $V$ and optimizes it by matching rays across different images [S1]. It differs from standard NeRF by explicitly parameterizing camera transformation matrices as optimization variables and using a Key Rays Enrichment (KRE) module to stabilize training against pose noise [S1].

## How it works
**Inputs:** A set of input images with initial (potentially noisy) camera poses [S1].
**Outputs:** A 3D feature volume $V$, optimized camera poses, and a trained geometry network $\Phi_g$ and texture network $\Phi_t$ [S1].

**Data Structures:**
1.  **Feature Volume $V$:** Represented using multi-resolution hash encoding [S1].
2.  **Progressive Feature Mask $M$:** A mask used to filter out fine-level features during early iterations of coarse-to-fine training [S1].
3.  **Key Rays $\{r_k\}$:** Rays issued from cameras through pixel centers associated with surface points having rich textures and sharp features [S1].
4.  **Auxiliary Rays $\{r_a\}$:** Rays sampled around keypoints to provide contextual or local structural information [S1].

**Steps:**
1.  **Ray Selection:**
    *   Detect keypoints on input images using SuperPoint [S1].
    *   Perform point-to-point matching between image pairs using SuperGlue [S1].
    *   Identify matched key rays $\{r_k\}$ and $\{r'_k\}$ from the matches [S1].
    *   Sample auxiliary rays $\{r_a\}$ around the keypoints [S1].
2.  **Feature Extraction:**
    For a 3D point $p$, extract the feature $f(p)$ from the feature volume $V$ [S1]:
    $$ f(p) = M(V(p)) $$
    where $V(p)$ is the value in the feature volume at $p$, and $M$ is the progressive feature mask [S1].
3.  **Key Rays Enrichment (KRE):**
    For each point $p_k$ along a key ray $r_k$:
    *   Sample points $q_j$ around $p_k$ along the $j$-th auxiliary ray [S1].
    *   Fuse features using function $g$ to get the enriched feature $f'(p_k)$ [S1]:
        $$ f'(p_k) = \sum_j g(f(p_k), f(q_j)) $$
        where $f(p_k)$ is the feature at $p_k$, $f(q_j)$ is the feature at $q_j$, and $g$ is a fusion function [S1].
4.  **Geometry Network $\Phi_g$:**
    *   Input: 3D point $p$ (sampled along ray $r$) and the feature $f'(p)$ (or $f(p)$ if KRE is not applied) [S1].
    *   Output: Signed Distance Field (SDF) value and opaque density $\sigma$ [S1].
5.  **Texture Network $\Phi_t$:**
    *   Input: Output features from $\Phi_g$, ray direction, and normal at $p$ [S1].
    *   Output: Color $c(p)$ [S1].
6.  **Joint Optimization:**
    *   Optimize the feature volume $V$, camera poses (parameterized as transformation matrices), $\Phi_g$, and $\Phi_t$ end-to-end [S1].
    *   Use the Matched Rays Coherency (MRC) module to enhance rendering quality by maintaining coherency between matched key rays and reducing the influence of mismatched rays [S1].

**Parameters:**
*   **Multi-resolution hash encoding:** Used for $V$ [S1].
*   **Progressive feature mask $M$:** Filters fine-level features in early iterations [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Poses:** Standard methods may fail at high noise levels; CRAYM is designed to handle this via joint pose optimization [S1].
*   **Unreliable Matching:** Matches from SuperGlue may be inaccurate due to occlusion or unreliable matching; the MRC module helps disambiguate this [S1].

## Operating characteristics
Not given in the sources.

## Background
CRAYM was introduced in the paper "CRAYM: Neural Field Optimization via Camera RAY Matching" [S1]. It addresses the limitation of existing approaches that map rays to density and color implicitly with a ray-wise network, proposing instead to learn the implicit field by matching rays across images and formulating geometric priors [S1].

## Sources
[S1] CRAYM: Neural Field Optimization via Camera RAY Matching, https://core.ac.uk/works/318675119, fetched 2026-10-31
