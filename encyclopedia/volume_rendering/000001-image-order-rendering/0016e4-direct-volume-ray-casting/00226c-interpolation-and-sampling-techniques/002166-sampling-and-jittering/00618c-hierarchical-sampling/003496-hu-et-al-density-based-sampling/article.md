# Hu et al. Density-based Sampling

Also called: Density-based Sampling, Hierarchical Sampling (HS)

## Overview
Hu et al. Density-based Sampling is a hierarchical sampling strategy for neural volume rendering that optimizes computational cost by restricting expensive fine-network evaluations to geometrically significant regions [S2]. It differs from its parent [Hierarchical Sampling](4865-hierarchical-sampling.md) by using a hard density threshold to define "pivotal" points rather than a continuous inverse-CDF importance sampling distribution [S2].

## How it works
**Inputs and Outputs:**
*   Input: A ray $r(t) = o + td$, a coarse NeRF model $F_c$ predicting density $\sigma$ and color $c$, and a fine NeRF model $F_f$ predicting color $c$ [S2].
*   Output: Rendered pixel color $C$ [G].

**Data Structures:**
*   Ray parameters: origin $o$, direction $d$, near $t_n$, far $t_f$ [G].
*   Threshold: $\tau$ (predefined density threshold) [S2].

**Steps:**
1.  **Coarse Sampling:** Generate $N_c$ stratified samples along the ray within $[t_n, t_f]$ [G].
2.  **Coarse Evaluation:** Evaluate the coarse network $F_c$ at each sample $t_i$ to obtain density $\sigma_i = F_c(t_i, d)$ [S2].
3.  **Point Classification:** Identify valid points where $\sigma_i > 0$ and pivotal points where $\sigma_i > \tau$ [S2].
4.  **Fine Evaluation:** Evaluate the fine network $F_f$ only at the pivotal points [S2]. The exact spatial distribution of additional fine samples around pivotal points is not specified in the sources [G].
5.  **Compositing:** Compute the final color using standard volume rendering integration over all evaluated points [G].

**Parameters:**
*   $\tau$: Density threshold. Value not given in the sources.
*   $N_c, N_f$: Number of coarse and fine samples. Values not given in the sources.

**Edge Cases and Pitfalls:**
*   Regions with zero density are skipped by the coarse network, and regions below $\tau$ skip the fine network, which is the intended optimization [S2].

## Subtopics

### Density-based Region Proposal
A variant that uses the NeRF density field to propose regions of interest for object detection [S3]. It relies solely on the view-independent density field rather than view-dependent radiance, concluding that density alone is the optimal strategy for this proposal task [S3].

## Operating characteristics
*   **Runtime:** HS is slower than simple sampling (SS) but preserves rendering quality while improving runtime efficiency compared to full NeRF [S1]. For a 1024×667 image, NeRF takes >25s while the method takes 3.6s [S1].
*   **Quality:** Maintains similar or slightly lower quality compared to simple sampling in dynamic head rendering contexts [S1].
*   **Complexity:** Not given in the sources.

## Background
Proposed by Hu et al. in the context of generalizable radiance fields [S2]. The method addresses the observation that many 3D points have zero density and do not contribute to geometry or radiance, allowing for computational savings by skipping these regions [S2].

## Sources
[S1] Learning Compositional Radiance Fields of Dynamic Human Heads, https://arxiv.org/abs/2012.09955v1, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] NeRF-RPN: A general framework for object detection in NeRFs, https://doi.org/10.1109/cvpr52729.2023.02253, fetched 2026-10-26
