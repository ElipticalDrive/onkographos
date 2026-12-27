# Selective Gaussian Densification

Also called: Non-steady state densification

## Overview
Selective Gaussian Densification is a training strategy for 3D Gaussian Splatting that classifies Gaussians into 'steady' and 'non-steady' states to determine if densification is needed, replacing the vanilla 3DGS view-space position gradient threshold with a sum-of-norms metric to avoid redundant Gaussians [S1]. It selectively splits or creates new Gaussians only for non-steady-state Gaussians exhibiting a large magnitude of internal conflicts, while preserving converged steady-state Gaussians to reduce redundant processing and Gaussian count [S1]. Unlike vanilla 3DGS, which uses the magnitude of the sum of view-space position gradients, this method calculates the sum of the norms of individual pixel gradients, preventing the under-densification of Gaussians that cover multiple pixels with conflicting color errors despite having a near-zero net gradient vector [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** The set of 3D Gaussians $\mathcal{G}$, the accumulated per-Gaussian gradient information from the current training iteration, and the threshold $\tau_s$ [S1].
*   **Outputs:** A modified set of Gaussians $\mathcal{G}'$ where specific non-steady-state Gaussians have been split or cloned [S1].

**Data Structures:**
*   **Gaussian State:** Each Gaussian $k$ maintains its position $\mathbf{p}_k$, covariance $\mathbf{\Sigma}_k$, opacity $\alpha_k$, and spherical harmonic coefficients [G].
*   **Gradient Accumulation:** For each Gaussian $k$, a scalar metric $S_g$ is maintained, representing the sum of the norms of the view-space position gradients from all pixels it splats onto [S1].

**Parameters:**
*   $\tau_s$: The threshold to divide steady and non-steady states. Typical value: $0.0007$ [S1].
*   Densification Interval: Executed periodically (e.g., every 100–3,000 iterations) as per the parent [G].

**Algorithm Steps:**
1.  **Gradient Norm Accumulation:** During the forward and backward pass of rendering, for each Gaussian $k$, accumulate the Euclidean norm $\| \nabla_{\mathbf{p}} I_i \|$ of the view-space position gradient for every pixel $i$ covered by the Gaussian's splat [S1].
2.  **Compute Conflict Metric:** Calculate the metric $S_g$ for each Gaussian $k$ [S1]. Let $M_k$ be the set of pixel indices covered by Gaussian $k$ [S1]. The metric is defined as:
    $$ S_g = \frac{1}{|M_k|} \sum_{i \in M_k} \| \nabla_{\mathbf{p}} I_i \| $$
    where $\| \cdot \|$ denotes the Euclidean norm of the gradient vector for pixel $i$ with respect to the Gaussian's position [S1].
3.  **State Classification:** Classify Gaussian $k$ as **non-steady** if $S_g > \tau_s$, and **steady** otherwise [S1].
4.  **Selection:** Identify the subset of Gaussians that are classified as non-steady [S1].
5.  **Densification Decision:** For each selected non-steady Gaussian, decide whether to clone or split it based on its scale (covariance determinant), identical to the vanilla 3DGS strategy [S1].
    *   If the scale is small (under-reconstructed), clone the Gaussian [G].
    *   If the scale is large (over-reconstructed), split the Gaussian into two [G].
6.  **Execution:** Perform the cloning or splitting operations [S1]. New Gaussians inherit properties based on the parent's distribution (e.g., position sampled from scaled random Gaussian distribution) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def selective_densification(gaussians, tau_s=0.0007):
    """
    Performs selective densification on a list of Gaussians.
    
    Args:
        gaussians: List of Gaussian objects, each having:
            - id: Unique identifier
            - pos: Position vector (3,)
            - cov: Covariance matrix (3,3)
            - alpha: Opacity (scalar)
            - grad_norm_sum: Accumulated sum of gradient norms (scalar, reset per interval)
            - pixel_count: Number of pixels covered (scalar, reset per interval)
            - scale: Scalar representing size (e.g., sqrt of covariance determinant)
        tau_s: Threshold for non-steady state classification.
        
    Returns:
        new_gaussians: List of Gaussians including original and newly created ones.
    """
    new_gaussians = []
    to_densify = []
    
    # Step 1 & 2: Identify non-steady Gaussians
    # Note: grad_norm_sum and pixel_count are assumed to be accumulated 
    # during the forward/backward pass of the current training step.
    for g in gaussians:
        if g.pixel_count == 0:
            continue
            
        # Calculate average norm of gradients: S_g = (1 / |M_k|) * sum(||grad_i||)
        avg_grad_norm = g.grad_norm_sum / g.pixel_count
        
        # Step 3: State Classification
        if avg_grad_norm > tau_s:
            to_densify.append(g)
            
    # Step 4 & 5: Densify selected Gaussians
    for g in to_densify:
        # Step 6: Decide clone vs split based on scale
        # [G] Vanilla 3DGS uses a scale threshold (typically ~0.01) to decide clone vs split.
        SCALE_THRESHOLD = 0.01
        if g.scale < SCALE_THRESHOLD:
            # Clone: Create a copy with slight position perturbation
            child = clone_gaussian(g)
            new_gaussians.append(child)
        else:
            # Split: Create two children from the parent
            children = split_gaussian(g)
            new_gaussians.extend(children)
            
    # Add non-densified Gaussians to the output
    for g in gaussians:
        if g not in to_densify:
            new_gaussians.append(g)
            
    return new_gaussians

def clone_gaussian(g):
    # [G] Standard 3DGS clone: copy attributes, perturb position by small random vector
    child = Gaussian()
    child.id = g.id
    child.pos = g.pos + np.random.normal(0, 0.001, 3)
    child.cov = g.cov
    child.alpha = g.alpha
    return child

def split_gaussian(g):
    # [G] Standard 3DGS split: create two Gaussians, positions sampled from 
    # scaled random Gaussian distribution around parent center, halve opacity
    children = []
    for _ in range(2):
        child = Gaussian()
        child.id = g.id
        child.pos = g.pos + np.random.normal(0, g.scale, 3)
        child.cov = g.cov
        child.alpha = g.alpha / 2.0
        children.append(child)
    return children

class Gaussian:
    def __init__(self):
        self.id = None
        self.pos = None
        self.cov = None
        self.alpha = None
```

**Edge Cases and Pitfalls:**
*   **Vanilla Gradient Failure:** Vanilla 3DGS uses the magnitude of the sum of view-space position gradients ($\|\sum \nabla_{\mathbf{p}} I\|$) [S1]. This fails because a Gaussian can have a near-zero sum gradient (appearing steady) while still having large individual pixel gradients (non-steady), leading to under-densification [S1]. Conversely, a too-low threshold in vanilla methods can over-densify steady Gaussians [S1].
*   **Redundant Processing:** By preserving steady-state Gaussians, this method reduces the generation of redundant points, which otherwise puts a huge strain on rendering and training [S1].
*   **New Redundancy:** Even with selective densification, the splitting process samples new positions from a scaled random Gaussian distribution, which can still lead to some redundant Gaussians [S1]. This is often addressed by companion strategies like Gaussian Pruning [G].

## Operating characteristics
*   **Time Complexity:** Training and rendering time are reduced compared to vanilla 3DGS [S1]. In ablation studies on Mip-NeRF360, training time decreased from 25m57s (baseline) to 19m41s (with selective densification, pruning, and SH increment) [S1]. Rendering FPS increased from 125 to 218 [S1].
*   **Memory Complexity:** Peak GPU memory overhead is lower [S1]. In the same ablation study, peak GPU memory dropped from 12.8GB to 8.8GB [S1]. Storage requirements are also significantly reduced (742MB to 98MB in the full EfficientGS configuration) [S1].
*   **Quality:** Rendering quality improves or remains stable [S1]. SSIM increased from 0.812 to 0.821, and LPIPS decreased from 0.222 to 0.209 in the ablation study [S1].
*   **Scalability:** The method is designed to be more friendly to large-scale high-resolution scene representation by reducing the total Gaussian count [S1].

## Background
Selective Gaussian Densification was proposed in the paper "EfficientGS: Streamlining Gaussian Splatting for Large-Scale High-Resolution Scene Representation" [S1]. It addresses the limitations of the original 3DGS densification heuristic, which relies on the magnitude of the sum of view-space position gradients [S1]. The authors observed that this metric is insufficient because it can mask internal conflicts within a Gaussian's coverage area [S1]. The method was introduced to handle high-resolution large-scale scenes more efficiently by reducing redundant processing and Gaussian count while maintaining or improving rendering quality [S1].

## Sources
[S1] EfficientGS: Streamlining Gaussian Splatting for Large-Scale High-Resolution Scene Representation, https://doi.org/10.1109/mmul.2025.3543224, fetched 2026-10-30
