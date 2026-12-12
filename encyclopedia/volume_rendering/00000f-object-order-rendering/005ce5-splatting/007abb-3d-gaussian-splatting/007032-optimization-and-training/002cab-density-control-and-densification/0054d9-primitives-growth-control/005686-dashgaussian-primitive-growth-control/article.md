# DashGaussian Primitive Growth Control

Also called: Double-condition Densification, Primitive Scheduler

## Overview
DashGaussian Primitive Growth Control is a densification scheme that limits the final number of 3D Gaussian primitives ($N_{GS}$) by combining a threshold-based selection with a top-$k$ selection, preventing primitive explosion while maintaining reconstruction quality [S1]. It sets itself apart from standard 3D Gaussian Splatting densification by introducing a primitive budget upper-bound ($P_{fin}$) and a scheduler that dynamically constrains growth in both early low-resolution (LR) and late high-resolution (HR) optimization stages [S1].

## How it works

### Inputs and Outputs
*   **Inputs:** Current set of 3D Gaussian primitives, densification scores for each primitive, current primitive count $N_{GS}$, target primitive budget upper-bound $P_{fin}$, hyper-parameters $\gamma$ and $\eta$, initial resolution factor $a$, and a densification threshold [S1].
*   **Outputs:** A subset of primitives selected for densification (splitting or cloning), constrained such that the final primitive count does not exceed $P_{fin}$ significantly, and the optimization continues with the Adam optimizer [S1].

### Data Structures
*   **Primitive List:** A collection of 3D Gaussians [S1].
*   **Densification Scores:** A scalar value per primitive indicating its need for densification [S1].
*   **Scheduler State:** Tracks the current primitive count $N_{GS}$ [S1].

### Numbered Steps
1.  **Evaluate Densification:** Compute densification score for each primitive based on the backbone's criteria [S1].
2.  **Threshold Selection:** Identify primitives that pass a predefined densification threshold [S1].
3.  **Top-$k$ Selection:** From the union of primitives passing the threshold, select the top-$k$ primitives with the highest densification scores [S1].
4.  **Constraint Check (Late HR Stage):** In the late high-resolution optimization stage, ensure that the number of primitives passing the threshold is fewer than $P_{fin} - N_{GS}$, allowing the threshold-based densification and the top-$k$ selection to mutually constrain densification [S1].
5.  **Final Selection:** Randomly select up to $P_{fin} - N_{GS}$ primitives from the top candidates for densification [S1].
6.  **Densify:** Split or clone the selected primitives [S1].
7.  **Optimize:** Update primitive parameters using the Adam optimizer [S1].

### Formulas
The primitive budget upper-bound $P_{fin}$ is determined by the scheduler equation [S1]. When stable, it converges to:

$$
P_{fin} = \frac{\eta}{1 - \gamma} P_{add} \quad \text{(Eq. 8 in [S1])}
$$

This implies that changing $\gamma$ and $\eta$ is equivalent to changing the ratio $\frac{\eta}{1-\gamma}$ [S1].

### Parameters
*   **$P_{fin}$:** Primitive number upper-bound used in the scheduler [S1].
*   **$\gamma$ (gamma):** Hyper-parameter controlling the primitive budget convergence. Larger $\gamma$ increases $P_{fin}$, leading to larger $N_{GS}$, higher quality, and longer optimization time. Typical value: 0.98 [S1].
*   **$\eta$ (eta):** Hyper-parameter in the primitive scheduler equation. Combined with $\gamma$ as $\eta/(1-\gamma)$ to determine $P_{fin}$ relative to $P_{add}$ [S1].
*   **$a$:** Hyper-parameter determining initial rendering resolution. Larger $a$ means smaller initial resolution. Typical value: 4 [S1].
*   **$P_{add}$:** The number of primitives added in a specific densification step [S1].

### Edge Cases and Pitfalls
*   **Primitive Explosion:** Setting $P_{fin}$ too large can cause primitive explosion and Out-Of-Memory (OOM) errors [S1]. However, the double-condition densification scheme prevents this by capping growth via top-$k$ selection [S1].
*   **Removing Threshold:** Removing the threshold condition and keeping only top-$k$ selection forces $N_{GS}$ to exactly equal $P_{fin}$ after optimization, which may be undesirable if $P_{fin}$ is too large [S1].
*   **Scheduler Removal:** Setting $P_{fin}$ to infinity (removing the scheduler) still yields stable $N_{GS}$ approximating the backbone's primitive count, indicating the growth is stable and safe [S1].
*   **Hyper-parameter Sensitivity:** A larger $\gamma$ increases $P_{fin}$, leading to larger $N_{GS}$, higher quality, and longer optimization time [S1]. A larger $a$ reduces initial resolution, significantly reducing optimization time with little impact on quality [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def dashgaussian_densification(primitives, scores, n_gs, p_fin, threshold):
    """
    Perform densification with primitive growth control.
    
    Args:
        primitives: List of Gaussian primitives.
        scores: List of densification scores corresponding to primitives.
        n_gs: Current number of Gaussian primitives.
        p_fin: Primitive number upper-bound.
        threshold: Densification threshold value.
        
    Returns:
        indices_to_densify: Indices of primitives selected for densification.
    """
    # Step 1 & 2: Threshold Selection
    passing_indices = [i for i, s in enumerate(scores) if s > threshold]

    # Step 3: Top-k Selection (sort by score descending)
    passing_indices.sort(key=lambda i: scores[i], reverse=True)

    # Step 4 & 5: Constraint and Final Selection
    budget_remaining = p_fin - n_gs
    if budget_remaining <= 0:
        return []

    num_to_select = min(len(passing_indices), budget_remaining)
    if num_to_select == 0:
        return []

    # Randomly select from the top candidates
    selected_indices = random.sample(passing_indices, num_to_select)
    return selected_indices

def get_initial_resolution(base_resolution, a):
    """
    Determine initial rendering resolution based on hyper-parameter a.
    Larger a means smaller initial resolution [S1].
    """
    return base_resolution / a  # [G] Standard scaling convention
```

## Operating characteristics

### Time and Memory Complexity
*   **Time:** DashGaussian reduces training time compared to the backbone baseline [S1]. On the MatrixCity large-scale dataset, it reduces training time by 41.6% per block [S1]. On MipNeRF 360, it achieves 3.49 min training time with $\gamma=0.98$ [S1].
*   **Memory:** By controlling $N_{GS}$, it prevents OOM errors that would occur with uncontrolled densification [S1].

### Measured Performance
*   **MipNeRF 360 (Taming-3DGS backbone, $\gamma=0.98$):**
    *   $N_{GS}$: 2.17M
    *   PSNR: 27.98
    *   SSIM: 0.828
    *   LPIPS: 0.204
    *   Time: 3.49 min [S1]
*   **MatrixCity (9 blocks, 1080P rendering, Taming-3DGS backbone):**
    *   Training time reduction: 41.6% per block [S1]
    *   Quality: Slightly improved [S1]
*   **Deep Blending (Taming-3DGS backbone):**
    *   Example: `drjohnson` scene, NGS reduced from 3.31M to 2.47M, PSNR 29.09 vs 28.75, Time 19.47 vs 2.32 [S1].

### Scaling
*   DashGaussian scales from room-scale (MipNeRF 360, Deep Blending, Tanks&Temples) to large-scale reconstruction (MatrixCity) [S1].

### Strengths and Limitations
*   **Strengths:** Prevents primitive explosion, accelerates optimization, maintains or improves reconstruction quality, generalized plugin for various backbones [S1].
*   **Limitations:** Requires tuning of $\gamma$ and $\eta$ [S1]. Removing the scheduler or threshold can lead to undesirable primitive counts or OOM if not careful [S1].

### When to Use
*   Use when you need to accelerate 3D Gaussian Splatting optimization and control the final number of primitives to prevent OOM [S1].
*   Use when applying to backbones like Taming-3DGS, Mip-Splatting, or Revising-3DGS [S1].

### When Not to Use
*   Avoid if you require exact control over the final primitive count equal to a specific $P_{fin}$ without the stochastic nature of the random selection (though removing threshold achieves this, it may be undesirable) [S1].

## Background

### Origin
DashGaussian was introduced in the paper "DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds" [S1].

### History and Development
The method builds on 3D Gaussian Splatting and its variants (Taming-3DGS, Mip-Splatting, Revising-3DGS) [S1]. It addresses the issue of primitive explosion and slow optimization in large-scale scenes [S1].

### Usage
It is used as a generalized plugin to accelerate 3D Gaussian Splatting backbones on datasets like MipNeRF 360, Deep Blending, Tanks&Temples, and MatrixCity [S1].

## Sources

[S1] DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds, https://doi.org/10.1109/cvpr52734.2025.01041, fetched 2026-10-31
