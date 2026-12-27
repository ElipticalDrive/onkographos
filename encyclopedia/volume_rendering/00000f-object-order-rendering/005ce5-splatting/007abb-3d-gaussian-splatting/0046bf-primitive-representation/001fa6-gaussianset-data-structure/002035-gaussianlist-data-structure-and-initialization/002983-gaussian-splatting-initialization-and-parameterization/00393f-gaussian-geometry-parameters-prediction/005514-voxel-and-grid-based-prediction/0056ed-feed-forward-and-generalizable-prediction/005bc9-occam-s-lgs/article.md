# Occam's LGS

Also called: Language Gaussian Splatting via weighted multi-view feature aggregation, Occam LGS

## Overview
Occam's LGS is a training-free method for lifting 2D language features to 3D Gaussian representations [S1, unofficial]. It solves the problem of expensive iterative optimization in feature space by using a probabilistic formulation of the Gaussian Splatting forward process to compute weighted multi-view feature aggregation [S1, unofficial]. Unlike methods using scene-specific autoencoders (LangSplat) or quantization (LE Gaussians), Occam's LGS supports arbitrary-dimensional uncompressed features without compromising training speed [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained 3D Gaussian Splatting model (geometry: $\mu, \Sigma, \alpha$) and a set of input views with corresponding 2D semantic feature maps [S1, unofficial].
*   **Output:** A set of 3D Gaussians augmented with high-dimensional semantic feature vectors $f \in \mathbb{R}^d$ [S1, unofficial].

**Data Structures:**
The primitive Gaussian representation is defined as $G = \{x, \Sigma, c, o\}$, where $x \in \mathbb{R}^3$ is position, $\Sigma \in \mathbb{R}^{6}$ (or $\mathbb{R}^{2\times2}$ projected) is covariance, $c$ is color (or SH parameters), and $o \in \mathbb{R}$ is opacity [S1, unofficial]. For language splatting, this is augmented to include a semantic feature vector $f_i$ for each Gaussian $G_i$ [S1, unofficial].

**Parameters:**
*   **Tile size:** The image is partitioned into tiles, typically spanning 16x16 pixels [S1, unofficial].
*   **Feature dimension $d$:** Arbitrary, but examples use 512 [S1, unofficial].

**Algorithm:**
The method leverages the existing tile-based rendering architecture to record projection locations and alpha values during a standard rendering pass, avoiding complex back-projection or iterative optimization [S1, unofficial].

1.  **Forward Rendering Pass:** Render the scene using the pre-trained 3DGS geometry. For each Gaussian $G_i$, identify the set of views $S_i$ where $G_i$ is visible (within the view frustum) [S1, unofficial].
2.  **Projection and Weight Extraction:** For each visible view $s \in S_i$, determine the Gaussian’s center projected pixel location $p_{i,s} = \lfloor x'_i \rfloor$ in that view [S1, unofficial]. Record the alpha blending weight $w_{i,s}$ and extract the 2D feature $f_{i,s}$ at each center projected pixel [S1, unofficial].
3.  **Weighted Aggregation:** Compute the weighted average of the multi-view features for each Gaussian [S1, unofficial].

The alpha blending weight for Gaussian $i$ is defined as:
$$ w_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
where $\alpha_i$ is the opacity contribution of Gaussian $i$ [S1, unofficial].

The opacity contribution $\alpha_i$ of the $i$-th Gaussian to pixel $p$ is:
$$ \alpha_i = o_i \cdot e^{-\frac{1}{2} (p-x'_i)^\top \Sigma'^{-1} (p-x'_i)} $$
where $o_i$ is opacity, $x'_i$ is projected 2D center, and $\Sigma'$ is projected covariance [S1, unofficial].

The final semantic feature $f_i$ for Gaussian $G_i$ is computed by aggregating features from all visible views $S_i$:
$$ f_i = \frac{\sum_{s \in S_i} w_{i,s} f_{i,s}}{\sum_{s \in S_i} w_{i,s}} $$
Note: The source text references "Equation 7" for the weighted average but defines the weight $w_i$ in Equation 5 context. The formula above represents the logical weighted average implied by the text "Compute the weighted average following Equation 7" and the definition of $w_i$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def occam_lgs_aggregation(gaussians, views, feature_extractor, tile_size=16):
    """
    Aggregates 2D features to 3D Gaussians using Occam's LGS.
    
    Args:
        gaussians: List of 3D Gaussian objects with attributes:
                   - x: position (3,)
                   - cov: covariance matrix (3,3) or scale/rotation
                   - alpha: opacity scalar
                   - visible_views: list of view indices where Gaussian is visible
        views: List of view objects with attributes:
               - camera: camera matrix
               - feature_map: 2D feature tensor (H, W, d)
               - height, width: image dimensions
        feature_extractor: Function to get 2D features if not pre-computed.
        tile_size: Integer, size of tiles for rendering (default 16).
        
    Returns:
        gaussians: Updated list of Gaussians with semantic feature f.
    """
    for G in gaussians:
        # Step 1: Identify visible views (already provided in G.visible_views)
        visible_view_indices = G.visible_views
        
        sum_weighted_feature = None
        sum_weights = 0.0
        
        # Step 2 & 3: Project, extract weight and feature for each visible view
        for s_idx in visible_view_indices:
            view = views[s_idx]
            
            # Project 3D center to 2D pixel coordinates
            x_prime = project_3d_to_2d(G.x, view.camera)
            
            # Determine pixel location (floor)
            p_i = np.floor(x_prime).astype(int)
            
            # Check if projection is within image bounds
            if not is_within_bounds(p_i, view.height, view.width):
                continue
                
            # Compute alpha contribution at the center pixel
            # Sigma_prime is the projected 2D covariance
            sigma_prime = project_covariance(G.cov, view.camera) # [G] Standard 3DGS projection formula
            
            # Alpha = o * exp(-0.5 * (p - x')^T Sigma'^-1 (p - x'))
            diff = p_i - x_prime
            alpha_i = G.alpha * np.exp(-0.5 * diff @ matrix_inverse(sigma_prime) @ diff)
            
            # Compute blending weight w_i
            # In the context of aggregation across views, we use the alpha 
            # contribution as the weight for that specific view's feature.
            w_is = alpha_i
            
            # Extract 2D feature at the projected pixel
            f_is = view.feature_map[p_i[1], p_i[0]]
            
            # Accumulate weighted sum
            if sum_weighted_feature is None:
                sum_weighted_feature = w_is * f_is
                sum_weights = w_is
            else:
                sum_weighted_feature = sum_weighted_feature + w_is * f_is
                sum_weights = sum_weights + w_is
        
        # Step 4: Compute weighted average
        if sum_weights > 0:
            G.f = sum_weighted_feature / sum_weights
        else:
            # Fallback if no visible views or zero alpha
            G.f = zeros_vector(G.f.shape[0]) # [G] Initialize to zero if no valid aggregation
            
    return gaussians

def project_3d_to_2d(x_3d, camera):
    """Projects 3D point to 2D pixel coordinates."""
    x_homo = camera.K @ x_3d
    x_2d = x_homo[:2] / x_homo[2]
    return x_2d

def project_covariance(cov_3d, camera):
    """Projects 3D covariance to 2D image plane."""
    # [G] Standard 3DGS projection formula: Sigma_2d = J @ Sigma_3d @ J^T
    pass

def is_within_bounds(p, h, w):
    return 0 <= p[1] < h and 0 <= p[0] < w

def matrix_inverse(M):
    """Computes the inverse of a 2x2 matrix."""
    return np.linalg.inv(M)

def zeros_vector(n):
    """Returns a zero vector of length n."""
    return np.zeros(n)
```

**Edge Cases and Pitfalls:**
*   **Memory/Compute:** Explicit rendering of semantics is expensive in memory and computation because the high dimensionality of features ($d >> 3$) prevents the GPU from fitting all required data in the shader L1 cache [S1, unofficial]. Occam's LGS avoids this by aggregating during the standard color rendering pass or via a lightweight forward pass, rather than explicit high-dimensional feature rendering [S1, unofficial].
*   **Occlusion:** View frustum culling and tile-based sorting naturally handle occluded Gaussians, ensuring only visible features are processed [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training-free. The lifting of 512-dimensional features to 3D completes in less than one minute [S1, unofficial].
*   **Speed-up:** Offers a speed-up of two orders of magnitude compared to existing methods that rely on cumbersome techniques (e.g., iterative optimization) [S1, unofficial].
*   **Memory:** Supports arbitrary-dimensional uncompressed features without compromising training speed, avoiding the need for compression or quantization [S1, unofficial].
*   **Strengths:** High efficiency, training-free, supports open-vocabulary generalization, enables scene editing [S1, unofficial].
*   **Limitations:** The method depends on a pre-trained 3DGS model and a 2D feature extractor [S1, unofficial].

## Background
Occam's LGS was introduced by Jan-Nico Zaech and Jiahuan Cheng from the INSPIRE Institute [S1, unofficial]. The paper "Occam's LGS: An Efficient Approach for Language Gaussian Splatting" was published on arXiv in December 2024 (v2 in March 2025) [S1, unofficial]. It applies Occam's razor to language 3D Gaussian Splatting, arguing that complicated pipelines for language 3DGS are unnecessary [S1, unofficial].

## Sources
[S1] Occam's LGS: An Efficient Approach for Language Gaussian Splatting, https://arxiv.org/abs/2412.01807v2, fetched 2026-10-26 (unofficial)
