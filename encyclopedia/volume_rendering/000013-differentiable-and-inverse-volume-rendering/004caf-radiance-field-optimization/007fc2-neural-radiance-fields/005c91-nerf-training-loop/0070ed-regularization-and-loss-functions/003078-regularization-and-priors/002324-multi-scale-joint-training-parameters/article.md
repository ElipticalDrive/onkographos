# Multi-scale Joint Training Parameters

Also called: Multi-scale joint training loss weights

## Overview
Multi-scale joint training parameters are hyperweights used to balance loss components across different spatial resolutions or training stages in radiance field optimization [S1]. This method addresses optimization instability by enforcing consistent learning across a hierarchy of scales, reinforcing scene features while minimizing view-dependent noise [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Rendered images, ground truth images, and uncertainty estimates for each scale $i \in \{1, \dots, D\}$, plus hyperparameters $\beta_1$ and $\beta_2$ [S1].
*   **Outputs:** A scalar total loss $\mathcal{L}$ for backpropagation [S1].

**Data Structures:**
*   $\mathcal{L}_{MSE}^i$: Mean squared error between the rendered image and ground truth at scale $i$ [S1].
*   $\mathcal{L}_{unct}^i$: Uncertainty loss at scale $i$ [S1].
*   $D$: Current number of stages, equal to $D-1$ times the network growth depth [S1].

**Formulas:**
The total loss is defined as [S1]:
$$
\mathcal{L} = \sum_{i=1}^D \left( \beta_1 \mathcal{L}_{MSE}^i + \beta_2 \mathcal{L}_{unct}^i \right)
$$

**Parameters:**
*   $\beta_1 = 1.0$
*   $\beta_2 = 0.1$ [S1].

**Steps:**
1. Initialize the network with $D=1$ [S1].
2. For each training iteration:
   a. Compute $\mathcal{L}_{MSE}^i$ for each active scale $i$ [S1].
   b. Compute $\mathcal{L}_{unct}^i$ for each active scale $i$ from the provided uncertainty estimates [S1].
   c. Calculate the weighted sum using $\beta_1$ and $\beta_2$ to obtain $\mathcal{L}$ [S1].
   d. Backpropagate the total loss $\mathcal{L}$ [S1].
3. If dynamic growth is employed, after $I_1$ iterations, sample points in space, calculate their uncertainties, cluster points with uncertainty above a threshold, and grow the network to increase $D$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_scale_loss(rendered_images, ground_truth_images, uncertainties, beta1=1.0, beta2=0.1):
    """
    Computes the multi-scale joint training loss.
    
    Args:
        rendered_images: List of rendered images for each scale i=1..D.
        ground_truth_images: List of ground truth images for each scale i=1..D.
        uncertainties: List of uncertainty loss values for each scale i=1..D.
        beta1: Weight for MSE loss.
        beta2: Weight for uncertainty loss.
        
    Returns:
        Total scalar loss.
    """
    total_loss = 0.0
    D = len(rendered_images)
    
    for i in range(D):
        r = rendered_images[i]
        g = ground_truth_images[i]
        # Mean squared error over all pixels
        mse_loss = sum((r - g) ** 2 for pixel in r) / len(r)
        
        # L_unct formulation is not specified in the sources [S1]
        unct_loss = uncertainties[i]
        
        # Weighted sum for this scale
        scale_loss = beta1 * mse_loss + beta2 * unct_loss
        total_loss += scale_loss
        
    return total_loss
```

## Subtopics

### Cross-intrinsic Guidance
A coarse-to-fine training scheme that uses different camera intrinsic parameters to construct an image pyramid, enhancing multi-scale feature learning [S2].

**Definition:**
Constructs a 4-layer image pyramid with downsampling factors $S = \{2^{k-1} \mid k = 4, 3, 2, 1\}$ by reconfiguring the intrinsic matrix $K$ [S2].

**Steps:**
1. Define downsampling factors $S = \{1, 2, 4, 8\}$ [S2].
2. For each layer $s \in S$, reconfigure the intrinsic matrix $K$ by dividing focal length $f$ and principal point coordinates $c_x, c_y$ by $s$:
   $$
   K'_s = \begin{bmatrix} f/s & 0 & c_x/s \\ 0 & f/s & c_y/s \\ 0 & 0 & 1 \end{bmatrix}
   $$
3. Assign matched multi-view settings $M_s = \{M_4, M_3, M_2, M_1\}$ to each layer, where larger downsampling factors use more views for stronger constraints [S2].
4. Run coarse training for the first three stages ($s=8, 4, 2$) for only a few thousand iterations each [S2].
5. Start fine training ($s=1$) to refine details [S2].

**Parameters:**
*   $S$: Set of downsampling factors $\{1, 2, 4, 8\}$. The largest factor $s=8$ is empirically sufficient [S2].

**Pitfalls:**
*   Excessively large downsampling factors lead to blurry ground truth, decreasing fidelity and increasing refinement difficulty [S2].

## Operating characteristics
Time and memory complexity: Not given in the sources.
The method stabilizes gradient-based optimization in multi-view settings and improves novel view synthesis quality [S2]. The number of scales $D$ grows dynamically during training rather than remaining fixed [S1].

## Background
The concept originates from Recursive-NeRF, which introduced dynamic network growth with uncertainty-based weighting [S1]. It was later adapted in MVGS for multi-view regulated Gaussian Splatting, where it was combined with cross-intrinsic guidance to handle multi-view consistency [S2].

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis, https://doi.org/10.48550/arXiv.2410.02103, fetched 2026-11-03
