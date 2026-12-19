# Standard 3DGS Training Configuration
Also called: Standard 3DGS Training

## Overview
The Standard 3DGS Training Configuration specifies the canonical hyperparameter schedule and optimization protocol for training 3D Gaussian Splatting (3DGS) models [S1]. It addresses the trade-off between reconstruction fidelity and computational cost by defining a fixed iteration count, loss weighting, and adaptive densification schedule [S1]. It differs from variants like [Modified 3DGS Densification](19024-modified-3dgs-densification.md) by adhering to the default official implementation settings without altering pruning thresholds or opacity reset logic [S1].

## How it works
The method optimizes a set of 3D Gaussians to minimize the difference between rendered images and ground truth images [G].

**Inputs and Outputs:**
- **Inputs:** A set of calibrated input images (intrinsics, extrinsics), a background color, and hyperparameters [G].
- **Outputs:** A set of optimized 3D Gaussians (position, covariance, opacity, spherical harmonics coefficients) stored in a PLY file [G].

**Data Structures:**
- **Gaussian:** Each Gaussian is defined by a mean position $\mu \in \mathbb{R}^3$, a covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized as a rotation matrix $R \in SO(3)$ and a scaling vector $s \in \mathbb{R}^3$), an opacity $\alpha \in [0, 1]$, and spherical harmonics coefficients $c_{lm}$ for color [G].
- **Scene:** The collection of all Gaussians [G].

**Parameters:**
- **Maximum Iterations ($I_{max}$):** 30,000 [S1].
- **D-SSIM Loss Weight ($\lambda_{ssim}$):** 0.2 [S1].
- **Spherical Harmonics Degree ($L$):** 3 [S1].
- **Densification Gradient Threshold ($\tau_{grad}$):** 0.0002 [S1].
- **Background Color:** Black [S1].
- **Densification Interval:** Every 100 iterations [S1].
- **Densification Start Iteration ($I_{start}$):** 500 [S1].
- **Opacity Reset Interval ($I_{reset}$):** 3,000 iterations [S1].
- **Densify Until Iteration ($I_{densify}$):** 30,000 (Standard) [S1].

**Steps:**
1. **Initialization:** Initialize Gaussians from Structure-from-Motion (SfM) points [G]. Set background color to black [S1].
2. **Optimization Loop:** For iteration $i$ from 1 to $I_{max}$:
    a. **Rendering:** Render the current scene from a random camera view [G]. Compute the loss combining L1 and differentiable SSIM components with weight $\lambda_{ssim}$ [S1].
    b. **Gradient Update:** Perform gradient descent on Gaussian parameters ($\mu, R, s, \alpha, c_{lm}$) using the computed loss [G].
    c. **Densification Check:** If $i \ge I_{start}$ and $i \pmod{100} == 0$ and $i \le I_{densify}$:
       i. Accumulate gradient magnitudes for each Gaussian [S1].
       ii. **Split:** For Gaussians with gradient magnitude $> \tau_{grad}$ and scale below a threshold, split the Gaussian into two [G].
       iii. **Clone:** For Gaussians with gradient magnitude $> \tau_{grad}$ and scale above a threshold, clone the Gaussian [G].
       iv. **Prune:** Remove Gaussians with opacity below a threshold [G].
    d. **Opacity Reset:** Periodically reset the opacity of all Gaussians to a small initial value every $I_{reset}$ iterations to prevent saturation [S1].
3. **Finalization:** Export the final set of Gaussians to a PLY file [G].

**Edge Cases and Pitfalls:**
- **Precision:** Use float32 for standard training; float64 may be required for high-precision gradient accumulation if supported by hardware [G].
- **Boundaries:** Ensure camera frustums are correctly defined to avoid rendering artifacts at scene boundaries [G].
- **Degenerate Input:** If SfM points are sparse, initialization may fail; densification cannot create Gaussians where no initial points exist [G].

## Subtopics

### [Modified 3DGS Densification](19024-modified-3dgs-densification.md)
A variant that reduces Gaussian count and sorting time by deactivating opacity resets and using stricter splitting/cloning thresholds. Choose when computational efficiency is prioritized over maximum fidelity.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Standard settings yield high PSNR/SSIM on synthetic and real-world scenes [S1]. Training was conducted on NVIDIA A100 and H100 GPUs [S1].
- **Strengths:** Robust, well-understood, produces high-quality results out-of-the-box [G].
- **Limitations:** High memory usage due to large Gaussian counts; training time scales with scene complexity [G].

## Background
The Standard 3DGS Training Configuration originates from the official 3D Gaussian Splatting implementation [G]. It has become a baseline for evaluating new radiance field methods [G]. Recent studies, such as [S1], have analyzed its impact on spatial error and computational records, providing detailed metrics across multiple runs [S1].

## Sources
[S1] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
