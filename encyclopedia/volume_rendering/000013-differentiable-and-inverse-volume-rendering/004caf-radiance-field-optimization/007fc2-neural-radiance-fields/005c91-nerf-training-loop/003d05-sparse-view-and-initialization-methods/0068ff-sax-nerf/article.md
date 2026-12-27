# SAX-NeRF

Also called: NAF, Neural Attenuation Fields, Structure-Aware X-ray Neural Radiodensity Fields

## Overview
SAX-NeRF is a neural field method for sparse-view Cone-Beam CT (CBCT) reconstruction that models the 3D volume as a continuous radiodensity field, addressing the limitations of standard NeRFs that overlook X-ray penetration and attenuation properties [S2]. It differs from visible-light NeRFs by predicting a scalar radiodensity $\rho$ dependent only on position, rather than view-dependent color and density, and uses a Lineformer backbone to capture internal 3D structures via line-segment attention [S2]. Unlike traditional iterative reconstruction algorithms, it learns a continuous representation from sparse projections, though it is computationally expensive compared to differentiable voxel-based methods like DiffVox [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** $K$ sparse 2D X-ray projections $I$. Each projection corresponds to a set of X-ray paths $r(t) = \mathbf{o} + t\mathbf{d}$, where $\mathbf{o}$ is the source origin, $\mathbf{d}$ is the direction vector, and $t$ is the distance along the ray [S2].
*   **Outputs:** A continuous radiodensity field $F_{\Theta_L}: \mathbb{R}^3 \rightarrow \mathbb{R}$, where $\rho = F_{\Theta_L}(\mathbf{x})$ represents the radiodensity at point $\mathbf{x}$ [S2].

**Data Structures**
*   **Lineformer:** The core neural network backbone [S2]. It consists of stacked Line Segment-based Attention Blocks (LSAB) [S2].
*   **LSAB Unit:** Contains a fully connected (fc) layer, two Layer Normalization (LN) layers, a Feed-Forward Network (FFN), and a Line Segment-based Multi-head Self-Attention (LS-MSA) module [S2].
*   **LS-MSA:** Splits query, key, and value projections into $k$ heads [S2]. For each head $i$, learnable weights $WQ_i, WK_i, WVi \in \mathbb{R}^{C \times C}$ are split into $\mathbf{Q}_i^j, \mathbf{K}_i^j, \mathbf{V}_i^j$ for $j=1 \dots k$ [S2].

**Algorithm Steps**
1.  **Ray Sampling (MLG Strategy):** Use the Masked Local-Global (MLG) strategy to sample a batch of X-rays $\mathcal{R}$ landing on the 2D projections [S2]. This extracts contextual and geometric information from the 2D projection space [S2].
2.  **Point Sampling:** For each X-ray $r \in \mathcal{R}$, sample $N$ point positions $\mathcal{P} = \{\mathbf{p}_1, \dots, \mathbf{p}_N\} \in \mathbb{R}^{N \times 3}$ along the ray path between near bound $t_n$ and far bound $t_f$ [S2].
3.  **Radiodensity Prediction:** Feed the point positions $\mathcal{P}$ into the Lineformer $F_{\Theta_L}$ to produce the radiodensity values $\mathcal{D} = \{\rho_1, \dots, \rho_N\}$ for each point [S2].
4.  **Rendering (Beer-Lambert Law):** Compute the predicted intensity $I_{pred}(r)$ for each X-ray using the discrete approximation of the Beer-Lambert law [S2]:
    $$ I_{pred}(r) = I_0 \cdot \exp\left(-\sum_{i=1}^{N} \rho_i \cdot \Delta t_i\right) $$
    where $I_0$ is the initial intensity [S2], and $\rho_i$ and $\Delta t_i$ are the radiodensity and step size at point $i$, respectively [G].
5.  **Loss Calculation:** Minimize the difference between $I_{pred}(r)$ and the ground-truth intensity $I_{gt}(r)$ from the input projections [S2]. The ground-truth intensity is defined as:
    $$ I_{gt}(r) = I_0 \cdot \exp\left(-\int_{t_n}^{t_f} \rho(r(t)) dt\right) $$
    [S2].

**Parameters**
*   $N$: Number of points sampled per ray. Not given in the sources.
*   $k$: Number of attention heads in LS-MSA. Not given in the sources.
*   $C$: Channel dimension in LSAB. Not given in the sources.

**Edge Cases and Pitfalls**
*   **Precision:** The exponential integration in the Beer-Lambert law can lead to vanishing gradients if the total attenuation is high [G]. Standard NeRF sampling strategies (e.g., stratified sampling) are not explicitly described; the MLG strategy focuses on 2D projection context [S2].
*   **Boundaries:** The near ($t_n$) and far ($t_f$) bounds must be correctly defined for each ray to ensure the integration covers the object of interest [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple

def sax_nerf_forward(projections: List, camera_params: List[Tuple], lineformer, num_points: int) -> float:
    """
    Forward pass for SAX-NeRF.
    projections: List of 2D X-ray images.
    camera_params: List of tuples (origin: List[float], direction: List[float], t_near: float, t_far: float, gt_intensity: float, initial_intensity: float).
    lineformer: The SAX-NeRF Lineformer model.
    num_points: N, number of points sampled per ray.
    """
    batch_loss = 0.0
    num_rays = len(camera_params)

    for i in range(num_rays):
        origin, direction, t_near, t_far, gt_intensity, initial_intensity = camera_params[i]
        t_near, t_far = float(t_near), float(t_far)

        if num_points == 1:
            dt = t_far - t_near
            t_values = [t_near]
        else:
            dt = (t_far - t_near) / num_points
            t_values = [t_near + j * dt for j in range(num_points)]

        points = [[origin[0] + t * direction[0],
                   origin[1] + t * direction[1],
                   origin[2] + t * direction[2]] for t in t_values]

        radiodensities = lineformer(points)

        total_attenuation = sum(r * dt for r in radiodensities)
        predicted_intensity = initial_intensity * math.exp(-total_attenuation)

        loss = (predicted_intensity - gt_intensity) ** 2
        batch_loss += loss

    return batch_loss / num_rays
```

## Subtopics

### [DIF-Net](19518-dif-net.md)
DIF-Net is a supervised deep learning method for sparse-view Cone-Beam CT (CBCT) reconstruction that formulates the CT volume as a continuous intensity field $g: \mathbb{R}^3 \rightarrow \mathbb{R}$, regressing the intensity value $v$ of an arbitrary 3D point $p$ from $K$ 2D projections $I$. Unlike NeRF-based methods that require per-patient optimization, DIF-Net learns prior knowledge from a large dataset, enabling high-quality reconstruction from extremely sparse views ($\le 10$) without per-scan training. It differs from voxel-based methods by avoiding 3D CNNs for feature decoding, thereby reducing memory requirements and enabling scalable output resolutions without model retraining.

## Operating characteristics
*   **Time Complexity:** SAX-NeRF is computationally expensive, taking approximately 10.3 hours to reconstruct a volume from 60 input views on an RTX A6000 GPU [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On 30-60 views, SAX-NeRF achieves higher PSNR than DiffVox [S1, unofficial]. However, across other view counts and metrics, DiffVox outperforms SAX-NeRF in both reconstruction and novel view synthesis [S1, unofficial].
*   **Strengths:** Captures 2D and 3D structures in X-ray imaging better than existing NeRF methods by explicitly modeling radiodensity and using Lineformer for structural dependencies [S2].
*   **Limitations:** Prohibitively slow for real-world deployment compared to differentiable voxel-based methods like DiffVox, which take no more than 5 minutes for any number of views on the same hardware [S1, unofficial].
*   **When to use:** When high-fidelity reconstruction from sparse views is required and computational time is not a constraint, or as a baseline for comparison in research [S1, unofficial].
*   **When not to use:** When real-time or near-real-time reconstruction is needed, or when deploying on clinical scanners with strict time limits [S1, unofficial].

## Background
SAX-NeRF was proposed to address the limitations of existing NeRF methods in X-ray imaging, which often overlook the physical properties of X-ray penetration and attenuation [S2]. It introduces a Structure-Aware X-ray Neural Radiodensity Fields framework, utilizing a Lineformer backbone to model dependencies within each line segment of an X-ray [S2]. The method was evaluated on a large-scale dataset called X3D, covering wider X-ray applications [S2]. It is cited as a baseline in evaluations of differentiable voxel-based methods like DiffVox [S1, unofficial].

## Sources
[S1] Differentiable Voxel-based X-ray Rendering Improves Sparse-View 3D CBCT Reconstruction, https://doi.org/10.48550/arxiv.2411.19224, fetched 2026-10-26 (unofficial)
[S2] Structure-Aware Sparse-View X-Ray 3D Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01062, fetched 2026-10-26
