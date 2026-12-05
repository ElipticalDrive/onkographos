# GSGEN Appearance Refinement

Also called: GSGEN refinement stage, compactness-based densification

## Overview
GSGEN Appearance Refinement is an iterative optimization stage designed to improve fine-grained visual details in 3D Gaussian Splatting models while preserving the fundamental geometric structure established during prior geometry optimization [S1]. It distinguishes itself from standard densification strategies by introducing compactness-based densification to fill geometric holes and employing specific regularization losses to prevent deviation from the optimized geometry, thereby mitigating artifacts common in text-to-3D generation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians $\{g_i\}$ with positions $\mathbf{p}_i$, opacities $o_i$, scales, and orientations, resulting from the geometry optimization stage [S1].
*   **Output:** Refined Gaussians with improved appearance and denser coverage in under-reconstructed regions [S1].

**Data Structures:**
*   **KD-Tree:** Used to store Gaussian positions for efficient nearest-neighbor queries [S1]. Each node contains the position $\mathbf{p}_i$ and associated Gaussian parameters [S1].

**Parameters:**
*   $\lambda_{SDS} = 0.1$: Weight for the 3D Score Distillation Sampling loss [S1].
*   $\lambda_{mean} = 1.0$: Weight for the mean position regularization loss [S1].
*   $\lambda_{opacity} = 100.0$: Weight for the opacity regularization loss [S1].
*   $\alpha_{min}$: Threshold for opacity pruning. Not given in the sources.
*   $K$: Number of nearest neighbors to query. Not given in the sources.

**Steps:**
1.  **Compactness-Based Densification:**
    *   Construct a KD-Tree from the current Gaussian positions $\{\mathbf{p}_i\}$ [S1].
    *   For each Gaussian $g_i$ with radius $r_i$:
        *   Query the $K$ nearest neighbors $\{g_j\}$ using the KD-Tree [S1].
        *   For each neighbor $g_j$ with radius $r_j$:
            *   Calculate the Euclidean distance $d_{ij} = \|\mathbf{p}_i - \mathbf{p}_j\|$ [S1].
            *   If $d_{ij} < r_i + r_j$:
                *   Create a new Gaussian $g_{new}$ positioned midway between $\mathbf{p}_i$ and $\mathbf{p}_j$ [S1].
                *   Set the radius of $g_{new}$ to the residual $r_{new} = (r_i + r_j) - d_{ij}$ [S1].
                *   Add $g_{new}$ to the Gaussian set [S1].
    *   This step "fills the holes" in the geometry structure [S1].

2.  **Loss Calculation:**
    *   Compute the total refinement loss $L_{refine}$ as defined by the formula below [S1].

3.  **Optimization Step:**
    *   Perform gradient descent on the Gaussian parameters $\theta$ (positions, opacities, etc.) using $\nabla_\theta L_{refine}$ [S1].

4.  **Pruning:**
    *   Periodically, remove any Gaussian $g_i$ where its opacity $o_i < \alpha_{min}$ [S1].
    *   Opacity is regularized by the loss term to encourage sparsity [S1].

5.  **Geometry Consistency Enforcement:**
    *   The loss function penalizes significant deviations of Gaussian positions from those obtained during the preceding geometry optimization stage [S1].

**Formula:**
The total loss for the appearance refinement stage is:

$$
\nabla_\theta L_{refine} = \lambda_{SDS} \mathbb{E}_{\epsilon_I, t} w_I(t)(\epsilon_\phi(x_t; y, t) - \epsilon_I) \frac{\partial x}{\partial \theta} + \lambda_{mean} \sum_i \nabla_\theta \|\mathbf{p}_i\| + \lambda_{opacity} \sum_i \nabla_\theta \text{sg}(\|\mathbf{p}_i\|) \cdot o_i
$$

Where:
*   $\theta$: The set of differentiable parameters of the Gaussians (positions, opacities, etc.) [S1].
*   $\lambda_{SDS}$: Weight for the SDS term [S1].
*   $\epsilon_I, t$: Noise and timestep sampled for the diffusion model [S1].
*   $w_I(t)$: Weight function for the diffusion timestep [S1].
*   $\epsilon_\phi(x_t; y, t)$: Predicted noise from the pre-trained point cloud diffusion model $\phi$ given noisy latent $x_t$, text prompt $y$, and timestep $t$ [S1].
*   $\epsilon_I$: Sampled noise [S1].
*   $\frac{\partial x}{\partial \theta}$: Gradient of the rendered image (or latent) with respect to Gaussian parameters [S1].
*   $\lambda_{mean}$: Weight for the mean position regularization [S1].
*   $\mathbf{p}_i$: Position of the $i$-th Gaussian [S1].
*   $\lambda_{opacity}$: Weight for the opacity regularization [S1].
*   $\text{sg}(\cdot)$: Stop gradient operation [S1].
*   $o_i$: Opacity of the $i$-th Gaussian [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import KDTree

def build_kd_tree(points):
    """Builds a KD-Tree from an array of 3D points."""
    return KDTree(points)

def knn_query(tree, point, k):
    """Returns indices of k nearest neighbors."""
    distances, indices = tree.query(point, k=k)
    return indices

def render(gaussians):
    """Renders the current set of Gaussians to an image tensor."""
    # Standard 3DGS rasterization pipeline
    return rasterize_gaussians(gaussians)

def diffusion_predict(model, x, prompt, t):
    """Predicts noise from a pre-trained diffusion model."""
    return model.predict_noise(x, prompt, t)

def diffusion_weight(t):
    """Computes the timestep weighting function w_I(t)."""
    # Standard cosine or linear weighting schedule
    return 1.0 / (t + 1e-8)

def render_gradient(loss, gaussians):
    """Computes gradients of the rendering loss w.r.t Gaussian parameters."""
    return compute_gradients(loss, gaussians)

def stop_gradient(x):
    """Stops gradient flow through x."""
    return x.detach()

def l2_norm(x):
    """Computes L2 norm of a vector."""
    return np.linalg.norm(x)

def gsgen_appearance_refinement(gaussians, diffusion_model, text_prompt, 
                                lambda_sds, lambda_mean, lambda_opacity, 
                                k_neighbors, alpha_min, num_iterations, learning_rate):
    """
    Iterative refinement of 3D Gaussians using compactness-based densification and regularization.
    """
    # Initialize KD-Tree
    points = np.array([g.pos for g in gaussians])
    kd_tree = build_kd_tree(points)
    
    for iteration in range(num_iterations):
        # 1. Compactness-Based Densification
        new_gaussians = list(gaussians)
        for i, g_i in enumerate(gaussians):
            # Query K nearest neighbors
            neighbor_indices = knn_query(kd_tree, g_i.pos, k_neighbors + 1)
            # Exclude self if present in indices
            neighbor_indices = [idx for idx in neighbor_indices if idx != i]
            
            for j in neighbor_indices:
                g_j = gaussians[j]
                dist = l2_norm(g_i.pos - g_j.pos)
                sum_radii = g_i.radius + g_j.radius
                
                if dist < sum_radii:
                    # Add new Gaussian between them
                    mid_pos = (g_i.pos + g_j.pos) / 2.0
                    residual_radius = sum_radii - dist
                    g_new = Gaussian()
                    g_new.pos = mid_pos
                    g_new.radius = residual_radius
                    g_new.opacity = 0.5  # [G] Default initialization for new primitives
                    new_gaussians.append(g_new)
        
        gaussians = new_gaussians
        # Rebuild KD-Tree after densification
        points = np.array([g.pos for g in gaussians])
        kd_tree = build_kd_tree(points)
        
        # 2. Compute Loss and Gradients
        # SDS Term
        epsilon_I = np.random.randn(*render(gaussians).shape)  # [G] Standard normal noise sampling
        t = np.random.uniform(0.0, 1.0)  # [G] Standard timestep sampling
        
        x = render(gaussians)
        epsilon_pred = diffusion_predict(diffusion_model, x, text_prompt, t)
        w_t = diffusion_weight(t)
        sds_loss = w_t * np.sum((epsilon_pred - epsilon_I) ** 2)
        sds_grad = render_gradient(sds_loss, gaussians)
        
        # Mean Position Regularization: gradient of ||p_i|| w.r.t p_i is p_i / ||p_i||
        mean_pos_grad = np.zeros_like(points)
        for i, g in enumerate(gaussians):
            norm_p = l2_norm(g.pos)
            if norm_p > 0:
                mean_pos_grad[i] = g.pos / norm_p
        mean_pos_grad = lambda_mean * mean_pos_grad
        
        # Opacity Regularization: gradient of sg(||p_i||) * o_i w.r.t o_i is sg(||p_i||)
        opacity_grad = np.zeros(len(gaussians))
        for i, g in enumerate(gaussians):
            norm_p = l2_norm(g.pos)
            opacity_grad[i] = lambda_opacity * stop_gradient(norm_p)
            
        # 3. Update Gaussians
        for i, g in enumerate(gaussians):
            # Apply position gradient (SDS + Mean)
            g.pos -= learning_rate * (sds_grad.pos[i] + mean_pos_grad[i])
            # Apply opacity gradient
            g.opacity -= learning_rate * opacity_grad[i]
            
        # 4. Pruning
        gaussians = [g for g in gaussians if g.opacity >= alpha_min]
        
        # Rebuild KD-Tree after pruning
        points = np.array([g.pos for g in gaussians])
        kd_tree = build_kd_tree(points)
        
    return gaussians

class Gaussian:
    """Simple container for Gaussian parameters."""
    def __init__(self):
        self.pos = np.zeros(3)
        self.opacity = 0.0
        self.radius = 0.0
```

## Subtopics

### [GAINS Stage II: Material Properties](17159-gains-stage-ii-material-properties.md)
This method jointly optimizes material properties and environment lighting to resolve the ill-posed nature of inverse rendering from sparse views, preventing overfitting and enabling robust relighting. It distinguishes itself from its parent [GSGEN Appearance Refinement](15753-gsgen-appearance-refinement.md) by introducing segmentation-based intra-class consistency, intrinsic image decomposition priors, and multi-illuminated score distillation to regularize material estimates.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effectively fills geometric holes and improves fine-grained details without collapsing the geometry, addressing the Janus problem in text-to-3D generation [S1].
*   **Limitations:** Relies on a pre-trained diffusion model, which may introduce biases [S1]. The compactness-based densification can increase the number of Gaussians significantly, requiring careful pruning [S1].
*   **When to use:** When generating 3D assets from text prompts using 3D Gaussian Splatting, specifically to refine appearance and geometry after an initial optimization stage [S1].

## Background
GSGEN Appearance Refinement was introduced in the paper "Text-to-3D using Gaussian Splatting" [S1]. It addresses the challenge of overfitting to several views and the Janus problem (multiple faces) in text-to-3D generation [S1]. The method builds upon 3D Gaussian Splatting and integrates a 3D SDS loss with a pre-trained point cloud diffusion model to shape 3D-consistent geometry [S1].

## Sources
[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
