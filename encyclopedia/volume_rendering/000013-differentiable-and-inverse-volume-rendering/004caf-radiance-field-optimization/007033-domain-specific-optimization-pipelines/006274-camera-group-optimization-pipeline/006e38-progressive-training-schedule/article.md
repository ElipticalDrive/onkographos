# Progressive Training Schedule

Also called: Multi-stage Training, Stage-wise Optimization

## Overview
Progressive Training Schedule partitions radiance field optimization into sequential stages with distinct active parameters and loss functions to stabilize convergence and handle complex components like reflections [S1, unofficial]. It differs from standard end-to-end optimization by decoupling geometry initialization, structural regularization, and fine-tuning to prevent gradient conflicts [G]. It builds on [Camera Group Optimization Pipeline](18643-camera-group-optimization-pipeline.md) by applying staged parameter activation within each group's optimization loop [G].

## How it works
**Inputs and Outputs**
Inputs are the training image dataset and initial 3D Gaussian primitives [S1, unofficial]. Outputs are the optimized Gaussian attributes (position, scale, rotation, opacity, color) and, in reflection-aware variants, the mirror plane equation and virtual camera poses [S1, unofficial].

**Data Structures**
*   **Gaussian Attributes**: Position $\mathbf{p}$, Scale $\mathbf{s}$, Rotation $\mathbf{q}$, Opacity $\alpha$, Color $\mathbf{c}$ [S1, unofficial].
*   **Mirror Plane Parameters**: Normal vector $\mathbf{n}$, distance $d$ (defining plane $\mathbf{n}^T \mathbf{x} + d = 0$) [G].
*   **Virtual Camera Pose**: Rotation $\mathbf{R}_v$, Translation $\mathbf{t}_v$ [G].
*   **Loss Weights**: $\lambda_n, \lambda_s, \lambda_{pc}$ (scalar hyperparameters) [S1, unofficial].
Exact sizes and bit packing are Not given in the sources.

**Numbered Steps**
1.  **Stage 1: Initialization**
    *   Active Parameters: All Gaussian attributes ($\mathbf{p}, \mathbf{s}, \mathbf{q}, \alpha, \mathbf{c}$) [S1, unofficial].
    *   Loss Function: Original 3D-GS regularization loss [S1, unofficial].
    *   Masking: No mirror masking [S1, unofficial].
    *   Goal: Initialize the scene geometry and appearance using the full training image dataset [S1, unofficial].
2.  **Stage 2: Structural Regularization and Mirror Prediction**
    *   Active Parameters: All Gaussian attributes [S1, unofficial].
    *   Loss Function: Mirror Plane Prediction Loss ($L_{mpp}$) [S1, unofficial].
    *   Goal: Activate depth and normal regularization to enforce structural consistency while predicting the mirror plane [S1, unofficial].
3.  **Stage 3: Virtual Camera and Mirror Refinement**
    *   Active Parameters: Virtual camera pose ($\mathbf{R}_v, \mathbf{t}_v$) and mirror plane parameters ($\mathbf{n}, d$) [S1, unofficial].
    *   Inactive Parameters: Gradients to Gaussian attributes are disabled [S1, unofficial].
    *   Loss Function: Virtual Camera Optimization Loss ($L_{vco}$) [S1, unofficial].
    *   Goal: Estimate the mirror plane and optimize the virtual camera pose to refine the mirror plane estimate [S1, unofficial].
4.  **Stage 4: Fine-Tuning**
    *   Active Parameters: All Gaussian attributes [S1, unofficial].
    *   Inactive Parameters: Virtual camera pose optimization is disabled [S1, unofficial].
    *   Loss Function: Standard reconstruction losses [S1, unofficial].
    *   Goal: Assume mirror plane and virtual camera poses have converged. Optimize Gaussian attributes to fine-tune both non-reflective and reflective regions for photo-realistic novel-view synthesis [S1, unofficial].

**Formulas**
The Mirror Plane Prediction Loss is defined as:
$$L_{mpp} = L_{rgb}(\hat{C}_{pred,r}, C'_{gt}) + \lambda_n L_n + \lambda_s L_{smooth} + \lambda_{pc} L_{pc}$$
where $L_{rgb}$ is the RGB reconstruction loss between predicted reflective color $\hat{C}_{pred,r}$ and ground truth $C'_{gt}$ [S1, unofficial], $L_n$ is normal regularization [S1, unofficial], $L_{smooth}$ is smoothness regularization [S1, unofficial], $L_{pc}$ is point cloud consistency loss [S1, unofficial], and $\lambda_n, \lambda_s, \lambda_{pc}$ are weighting factors [S1, unofficial].

**Parameters**
*   $\lambda_s = 0.01$ [S1, unofficial].
*   $\lambda_n = 0.005$ [S1, unofficial].
*   Total training steps: 60,000 [S1, unofficial].
*   Hardware: Single V100 GPU for training; RTX 4090 for rendering speed tests [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Gradient Conflict**: Disabling gradients to Gaussian attributes in Stage 3 is critical to prevent the optimization of virtual camera/mirror parameters from destabilizing the already learned geometry [S1, unofficial].
*   **Convergence Assumption**: Stage 4 assumes Stage 3 has converged; if mirror estimation is inaccurate, fine-tuning may amplify artifacts in reflective regions [S1, unofficial].

## Subtopics

### Motion-Aware Iteration Schedule
A method to dynamically adjust the number of optimization iterations per frame based on head movement magnitude, balancing tracking accuracy for rapid movements against computational cost [S2]. It computes a per-iteration proposal $N^{\text{cur}}$ based on the average distance $d_{\text{lmk}}$ between current eye landmarks and reference frontal frame landmarks:
$$N^{\text{cur}} = \begin{cases} N_0 + \lfloor \Delta (d_{\text{lmk}} - d_{\text{th}}) \rfloor, & d_{\text{lmk}} > d_{\text{th}}, \\ N_0, & \text{otherwise,} \end{cases}$$
where $d_{\text{th}}$ is a distance threshold, $N_0$ is the base number of iterations, and $\Delta$ is a scaling factor [S2]. This proposal is smoothed using exponential smoothing with an upper bound $N_{\max}$:
$$N_t = \min ( \lfloor \lambda N_{t-1} + (1 - \lambda) N_t^{\text{cur}} \rfloor, N_{\max} ),$$
where $\lambda$ is the smoothing weight [S2]. This allows the tracker to follow rapid head movements while keeping computational cost moderate [S2].

## Operating characteristics
*   **Time Complexity**: Linear with respect to the total number of training steps (60,000 steps in reported experiments) [S1, unofficial]. The motion-aware variant adds $O(1)$ overhead per frame for landmark distance calculation and iteration scheduling [S2].
*   **Memory Complexity**: Standard 3D-GS memory footprint plus storage for mirror plane and virtual camera parameters [G].
*   **Performance**: Tested on single V100 GPU for training; rendering speed tested on RTX 4090 [S1, unofficial].
*   **Strengths**: Stabilizes training for complex scenes with reflections; prevents gradient conflicts; adapts computational budget to motion intensity in avatar contexts [S1, unofficial][S2].
*   **Limitations**: Requires careful tuning of stage transitions and loss weights; assumes convergence between stages which may not hold for highly dynamic scenes without motion-aware scheduling [S1, unofficial][S2].

## Background
Originated in the context of reflection-aware 3D Gaussian Splatting, specifically in the paper "Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization" [S1, unofficial]. The method was developed to address the difficulty of jointly optimizing scene geometry, mirror planes, and virtual camera poses in a single optimization step [S1, unofficial]. It builds on the standard 3D-GS regularization framework [7] and extends it with specialized losses for mirror prediction and virtual camera optimization [S1, unofficial]. The motion-aware variant was introduced in "FHAvatar: Fast and High-Fidelity Reconstruction of Face-and-Hair Composable 3D Head Avatar from Few Casual Captures" [S2] to handle dynamic head movements in facial avatar reconstruction [S2].

## Sources
[S1] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S2] FHAvatar: Fast and High-Fidelity Reconstruction of Face-and-Hair Composable 3D Head Avatar from Few Casual Captures, https://doi.org/10.48550/arXiv.2603.23345, fetched 2026-11-04
