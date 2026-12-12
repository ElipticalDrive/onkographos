# Normal Alignment Regularization

Also called: Normal Alignment Loss

## Overview
Normal Alignment Regularization is a geometric regularization technique that aligns Gaussian orientations with the underlying scene surface by penalizing deviations between rendered normals and geometric priors [S1, unofficial]. Unlike sibling methods that align normals with ground-truth data [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md) or ray directions [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md), this approach relies on internal consistency cues such as planar constraints, rendered depth buffers, or normal priors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D Gaussian parameters (position, covariance, opacity, color), camera parameters, and optionally segmented regions or depth maps [G].
*   **Outputs:** A scalar loss value $\mathcal{L}_{na}$ added to the total objective function [G].

**Data Structures:**
*   **Rendered Normals ($\mathbf{N}$):** A 2D image buffer where each pixel $(x,y)$ stores a 3D unit normal vector $\mathbf{n}_{x,y}$, computed during the differentiable rasterization pass [G].
*   **Depth Buffer ($\mathbf{D}$):** A 2D image buffer storing depth values $d_{x,y}$ for each pixel [G].

**Steps:**
1.  **Render Normals:** Perform a differentiable rendering pass to compute the per-pixel normal map $\mathbf{N}$ from the current Gaussian scene parameters [G].
2.  **Compute Reference:** Generate a reference normal field based on available priors: planar constraints for specific regions, gradients of the rendered depth buffer, or external normal priors [S1, unofficial].
3.  **Calculate Loss:** Compute the angular difference between the rendered normals and the reference normals [S2, unofficial].
4.  **Backpropagate:** Add the gradient of the loss to the optimizer's buffer to update Gaussian parameters [G].

**Formulas:**
The general loss minimizes the angular difference between rendered normals $\mathbf{n}_i$ and reference normals $\mathbf{r}_i$:
$$ \mathcal{L}_{na} = \frac{1}{N} \sum_{i=1}^{N} (1 - \langle \mathbf{n}_i, \mathbf{r}_i \rangle) $$
where $\langle \cdot, \cdot \rangle$ denotes the dot product and $N$ is the number of pixels [S1, unofficial].
When deriving normals from depth buffers, the pseudo-ground truth normal is computed via spatial gradients:
$$ \tilde{\mathbf{n}}(x,y) = \frac{\nabla_x d \times \nabla_y d}{\|\nabla_x d \times \nabla_y d\|} $$
where $d$ represents nearby depth points [S2, unofficial].

**Parameters:**
*   **Weight ($\lambda_{na}$):** Scalar hyperparameter balancing the regularization term against the photometric loss. Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Trade-off with Opacity:** Strong normal alignment may conflict with opacity regularization (e.g., entropy loss) intended to remove floaters, potentially preserving unwanted geometry if not balanced [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_normal_alignment_loss(rendered_normals, reference_normals):
    # 1. Compute dot product per pixel
    dot_product = np.sum(rendered_normals * reference_normals, axis=-1)
    # 2. Clamp to [-1, 1] to avoid numerical instability in acos
    dot_product = np.clip(dot_product, -1.0, 1.0)
    # 3. Compute mean angular difference loss
    loss = np.mean(1.0 - dot_product)
    return loss
```

## Subtopics

### Planar-Constraint Loss for Mirror Regions
Enforces that segmented mirror regions have a consistent normal direction by penalizing angular differences between sampled normals within the mirror region [S2, unofficial]. The loss is computed by randomly sampling $p$ pixels from the segmented mirror region and calculating the pairwise angular differences [S2, unofficial]:
$$ L_{pc} = \frac{1}{N_p^2} \sum_{k=1}^{p} \sum_{q=1}^{p} (1 - \cos(\langle n_k, n_q \rangle)) $$
where $n_k, n_q$ are per-pixel normals and $N_p$ is the number of sampled normals [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Aligns Gaussians with surface geometry via normal regularization [S1, unofficial]. Enforces planar consistency in reflective regions [S2, unofficial].
*   **Limitations:** Dependent on the quality of the reference normals (depth or priors) [S2, unofficial].
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
The method is discussed in modular frameworks for 3D Gaussian Splatting as a technique to align Gaussians with surfaces using rendered normals [S1, unofficial]. It was notably adapted for mirror regions in "Gaussian Splatting in Mirrors" to enforce planar consistency via virtual camera optimization [S2, unofficial].

## Sources
[S1] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
[S2] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
