# CBARF

Also called: CBARF, Cascaded BA

## Overview
CBARF is a 3D reconstruction method that optimizes imperfect camera poses using a cascaded bundle-adjustment (BA) structure to progressively refine poses and rectify erroneous ones [S1]. It builds on [BARF](6872-barf-bundle-adjusting-neural-radiance-fields.md) by introducing a coarse-to-fine optimization strategy with distinct modulation factors for each stage, allowing it to handle larger initial pose errors (e.g., ~30° rotation deviation) where standard BARF may overfit [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of images with imperfect reference camera poses $\hat{P}$, and a NeRF backbone (typically BARF).
- **Outputs:** Refined camera poses $Q$ and a reconstructed 3D scene representation.

**Data Structures:**
- **Camera Pose $P$:** Represented as a $3 \times 4$ matrix $P = [R_p \ t_p]$, where $R_p \in SO(3)$ and $t_p \in \mathbb{R}^3$ [S1]. The last row of the standard $4 \times 4$ projection matrix is dropped [S1].
- **Lie Algebra Noise $n$:** A 6-dimensional vector $n \in \mathbb{R}^6$ representing rotation and translation perturbations in the Lie algebra $\mathfrak{se}(3)$ [S1].
- **Refine Parameters $p$:** A 6-dimensional vector $p \in \mathbb{R}^6$ optimized during training to correct poses [S1].

**Numbered Steps:**

1.  **Simulate Imperfect Poses (Training Setup):**
    Generate noise $n$ from a 6-dimensional normal distribution scaled by a coefficient $\alpha = 0.35$:
    $$ n = 0.35 \mathcal{N}(0, I) \in \mathbb{R}^6 $$
    [S1] This corresponds to an average deviation of $30.4^\circ$ in rotation and $0.56$ in translation [S1]. Transform $n$ into a camera transform matrix $N = [R_n \ t_n]$ [S1]. Compose with the reference pose $P$ to get the imperfect pose $\hat{P}$:
    $$ \hat{P} = [R_p R_n \ t_p + t_n] $$
    [S1]

2.  **Cascaded BA Optimization Structure:**
    The method uses a coarse-to-fine structure with compact BA modules, using BARF as the backbone [S1]. The optimization proceeds in three stages: Coarse, Recursive, and Fine [S1].
    
    For each stage, optimize camera refine parameters $p \in \mathfrak{se}(3)$ [S1]. Convert $p$ to a transform matrix $P_r = [R_r \ t_r]$ [S1]. Compose with the current imperfect pose $\hat{P}$ (or the output of the previous stage) to obtain refined poses $Q$:
    $$ Q = [R_p R_n R_r \ t_p + t_n + t_r] $$
    [S1] Note: In subsequent stages, $R_p R_n$ represents the accumulated rotation from previous refinements.

3.  **Learning Rate Schedule:**
    Use exponential interpolation with a modulation factor $\mu$ to bias learning towards the initial high value [S1]. The modulation factors for the three stages are:
    - Coarse stage: $\mu = 10.0$
    - Recursive stage: $\mu = 3.0$
    - Fine stage: $\mu = 1.0$
    [S1] A factor of $1.0$ corresponds to the original exponential learning rate used in BARF [S1].

4.  **Iteration and Resolution:**
    - **Coarse and Recursive Stages:** 20,000 iterations each [S1].
    - **Fine Stage:** 200,000 iterations [S1].
    - **Image Resolution:** Reduce image size by half during pose optimization to 400×400 (from the standard 800×800 training resolution) [S1].

5.  **Handling Incomplete Poses (Optional):**
    If some camera poses are missing, randomly drop 10% of poses to form a test set $F$, assigning an initial pose $P_{ini}$ to them [S1]. The remaining poses form the training set $T$ [S1]. Jointly optimize poses for both $T$ and $F$ during training [S1].

6.  **Evaluation Alignment:**
    Use Procrustes analysis to align optimized poses with ground-truth before evaluation to remove global offset and coordinate misalignment [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.linalg import svd

def se3_to_SE3(vec):
    """Convert 6D se(3) vector [omega, t] to 3x4 SE(3) matrix [R, t] [G]."""
    omega, t = vec[:3], vec[3:]
    return np.hstack([R.from_rotvec(omega).as_matrix(), t.reshape(3, 1)])

def compose_poses(P1, P2):
    """Compose two 3x4 poses: P_new = [R1 R2, R1 t2 + t1]"""
    R1, t1 = P1[:, :3], P1[:, 3:]
    R2, t2 = P2[:, :3], P2[:, 3:]
    return np.hstack([R1 @ R2, R1 @ t2 + t1])

def exponential_lr(step, total, base, mod):
    """Exponential interpolation with modulation bias [G]."""
    return base * (mod * np.exp(-step / total) + (1 - mod))

def procrustes_align(A, B):
    """Align A to B via Procrustes analysis [G]."""
    cov = A.T @ B
    U, _, Vt = svd(cov)
    return A @ (Vt.T @ U.T)

def cbarf_optimize(reference_poses, images, rays, nerf_params, stages_config):
    current_poses = reference_poses.copy()
    for stage in stages_config:
        iters, mod = stage['iterations'], stage['modulation_factor']
        p = np.zeros(6)
        for step in range(iters):
            lr = exponential_lr(step, iters, base_lr=0.01, mod=mod)
            rendered = differentiable_volume_render(current_poses, nerf_params, rays)
            loss = np.mean((rendered - images) ** 2)
            grad_p, grad_nerf = compute_gradients(loss, current_poses, nerf_params)
            p -= lr * grad_p
            current_poses = compose_poses(current_poses, se3_to_SE3(p))
            nerf_params -= lr * grad_nerf
    return current_poses, nerf_params

def evaluate_aligned(optimized_poses, gt_poses):
    aligned = procrustes_align(optimized_poses, gt_poses)
    return np.mean(np.linalg.norm(aligned - gt_poses, axis=1))

def differentiable_volume_render(pos, nerf, rays):
    """Differentiable volume rendering per parent article [G]."""
    # C(r) = sum_{i=1}^N T_i (1 - exp(-sigma_i delta_i)) c_i
    # T_i = exp(-sum_{j=1}^{i-1} sigma_j delta_j)
    return nerf.sample_and_render(pos, rays)

def compute_gradients(loss, pos, nerf):
    """Standard autograd for differentiable renderer [G]."""
    return loss.gradient(pos), loss.gradient(nerf)
```

## Operating characteristics
- **Time Complexity:** The cascaded structure increases total training time compared to single-stage BA, with the fine stage dominating at 200k iterations [S1].
- **Memory Complexity:** Uses half-resolution images (400×400) during optimization to improve efficiency [S1].
- **Strengths:** Successfully optimizes poses with large initial errors (~30° rotation) where BARF overfits [S1]. Handles incomplete camera poses by jointly optimizing known and unknown poses [S1].
- **Limitations:** Requires careful tuning of modulation factors for each stage [S1]. Uses Procrustes analysis as a post-processing step to align optimized poses with ground-truth before evaluation [S1].
- **When to use:** When camera poses are significantly inaccurate (e.g., from poor SfM initialization) and standard BA fails to converge [S1].
- **When not to use:** When poses are already accurate, as the cascaded structure adds unnecessary complexity [S1].

## Background
CBARF addresses the limitation of BARF, which struggles with large initial pose errors [S1]. The method builds on the BARF network architecture [S1] and incorporates techniques from Procrustes analysis for evaluation [S1].

## Sources
[S1] CBARF: Cascaded Bundle-Adjusting Neural Radiance Fields From Imperfect Camera Poses, https://doi.org/10.1109/tmm.2024.3388929, fetched 2026-10-26
