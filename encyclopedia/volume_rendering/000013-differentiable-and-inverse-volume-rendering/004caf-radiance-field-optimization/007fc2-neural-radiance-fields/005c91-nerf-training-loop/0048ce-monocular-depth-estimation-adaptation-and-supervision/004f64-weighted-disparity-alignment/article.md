# Weighted Disparity Alignment


## Overview
Weighted Disparity Alignment is a method for supervising the geometry of a Neural Radiance Field (NeRF) in masked regions using a monocular depth estimator (MDE) [S1]. It solves the problem of aligning uncalibrated, relative MDE outputs with the metric depth rendered by the NeRF, specifically addressing the need for tight alignment around mask boundaries where geometry is under-fitted [S1]. It sets itself apart from standard affine alignment by introducing spatially varying alignment parameters (tilts) and weighting pixels by their proximity to the mask center-of-mass to prioritize boundary accuracy [S1].

## How it works
**Inputs and Outputs:**
*   Input: Source view image $I_r$, binary mask $M_r$ (where 1 indicates masked/unseen regions), and a frozen MDE network $D(\cdot)$ [S1].
*   Output: Aligned disparity map $D_r$ and smoothed disparity map $D_r^{smooth}$ used for supervision [S1].

**Data Structures:**
*   $D_e$: Uncalibrated disparity map predicted by MDE, $D_e = D(I_r)$, size $H \times W$ [S1].
*   $H$: Height coordinate matrix, size $H \times W$, where $H(p) = p_x$ for pixel $p=(p_x, p_y)$ [S1].
*   $V$: Width coordinate matrix, size $H \times W$, where $V(p) = p_y$ for pixel $p=(p_x, p_y)$ [S1].
*   $\mathbf{1}_{HW}$: All-one matrix of size $H \times W$ [S1].
*   $w(p)$: Weight for pixel $p$, scalar value [S1].

**Parameters:**
*   $a_0, a_1, a_2, a_3$: Alignment scalars. $a_0$ is scale, $a_1$ is offset, $a_2$ and $a_3$ are tilt parameters [S1].
*   $N_{depth}$: Number of iterations for supervised training on unmasked pixels before applying depth loss [S1].

**Steps:**
1.  **Predict Disparity:** Compute uncalibrated disparity $D_e$ from the source view $I_r$ using the MDE: $D_e = D(I_r)$ [S1].
2.  **Compute Weights:** For each pixel $p$ in the unmasked region ($I_r(1-M_r)$), calculate the weight $w(p)$ as the inverse of the Euclidean distance between $p$ and the centre-of-mass of the mask $M_r$ [S1].
3.  **Optimize Alignment:** Solve for scalars $a_0, a_1, a_2, a_3$ by minimizing the weighted objective function $F_{wf}$ over unmasked pixels $p \in I_r(1-M_r)$ [S1]:
    $$ F_{wf}(\{a_i\}) = \sum_{p \in I_r(1-M_r)} w(p) \left( D_r(p) - \bar{D}_r(p) \right)^2 $$
    where $D_r = a_0 D_e + a_1 \mathbf{1}_{HW} + a_2 H + a_3 V$, and $\bar{D}_r$ is the rendered NeRF disparity at pixel $p$ [S1]. This is solved as a weighted least-squares problem [G].
4.  **Generate Aligned Disparity:** Compute $D_r$ using the optimized parameters [S1].
5.  **Smooth Disparity:** Perform an additional optimization step to correct $D_r$ and encourage smoothness around the mask boundary, yielding $D_r^{smooth}$ (details provided in the supplementary material) [S1].
6.  **Supervision:** Use $D_r^{smooth}$ to supervise the masked region of the reference view via the depth loss:
    $$ L_{masked}^{depth}(r') = \mathbb{E}_{r' \in R_{masked}} \left[ D_r^{smooth}(r') - \bar{D}_r'(r') \right]^2 $$
    where $R_{masked}$ is the set of rays corresponding to masked pixels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def weighted_disparity_alignment(D_e, H_mat, V_mat, mask, D_r_rendered):
    # Identify unmasked pixels
    unmasked = mask == 0
    # Compute mask centre-of-mass
    com_y, com_x = np.mean(np.argwhere(mask == 1), axis=0)
    # Compute weights: inverse distance to centre-of-mass
    ys, xs = np.where(unmasked)
    dists = np.sqrt((xs - com_x)**2 + (ys - com_y)**2)
    w = 1.0 / dists
    # Build weighted design matrix A and target vector b
    A = np.column_stack([D_e[unmasked], np.ones(len(unmasked)), H_mat[unmasked], V_mat[unmasked]])
    b = D_r_rendered[unmasked]
    W = np.diag(w)
    # Solve weighted least squares: (A^T W A) a = A^T W b
    ATA = A.T @ W @ A
    ATb = A.T @ W @ b
    a = np.linalg.solve(ATA, ATb)
    a0, a1, a2, a3 = a
    # Compute aligned disparity
    D_r = a0 * D_e + a1 * np.ones_like(D_e) + a2 * H_mat + a3 * V_mat
    return D_r
```

**Edge Cases and Pitfalls:**
*   Misalignments may persist near mask edges even after alignment, necessitating the smoothing step [S1].
*   The method assumes masks are given; if obtained automatically, errors in segmentation may propagate [S1].
*   The MDE output is non-metric and in a different coordinate system, requiring this alignment before supervision [S1].

## Subtopics

### Disparity Check
A baseline method that computes optical flow between estimated and ground truth images ($I_{est}$ and $I_{gt}$), determines mean disparity from sparse flow, and uses a folded normal distribution to compute confidence in pose correctness [S2]. It does not handle scale ambiguity and does not generalize well across varying scene sizes [S2]. Standard deviation for the folded normal distribution is 4 pixels [S2]. A 0.5 cutoff confidence level is used to estimate if the pose is correct [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Requires solving a weighted least-squares problem for alignment parameters $a_i$ [S1]. The smoothing step adds additional optimization cost [S1].
*   **Memory Complexity:** Not given in the sources. Requires storing matrices $H$, $V$, and $\mathbf{1}_{HW}$, plus the disparity maps [S1].
*   **Strengths:** Provides tighter alignment around mask edges compared to standard affine alignment by using tilt parameters $a_2, a_3$ and proximity-based weighting [S1].
*   **Limitations:** Relies on the accuracy of the monocular depth estimator and the quality of the mask [S1]. Does not handle scale ambiguity inherently [S2].

## Background
Weighted Disparity Alignment was introduced in "Reference-guided Controllable Inpainting of Neural Radiance Fields" [S1]. It is designed for inpainting applications where geometry in masked regions needs to be guided by monocular cues while maintaining consistency with unmasked regions [S1]. The method builds on the principle that masked pixels are under-fitted by standard NeRF reconstruction and require external guidance [S1].

## Sources
[S1] Reference-guided Controllable Inpainting of Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.01633, fetched 2026-10-29
[S2] VERF: Runtime Monitoring of Pose Estimation With Neural Radiance Fields, https://doi.org/10.1109/lra.2023.3341765, fetched 2026-10-30
