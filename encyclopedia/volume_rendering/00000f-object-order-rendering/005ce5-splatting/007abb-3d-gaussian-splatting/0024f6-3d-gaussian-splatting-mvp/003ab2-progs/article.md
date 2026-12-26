# PRoGS

Also called: PRoGS (Progressive Rendering of Gaussian Splats), contribution-based prioritization method, importance-based sampling method

## Overview
PRoGS is a post-training technique for 3D Gaussian Splatting that approximates each Gaussian's contribution to the final scene to construct a prioritization order, enabling progressive rendering or streaming by dynamically selecting splats to display or transmit [S1]. Unlike existing web-viewers that require full scene retrieval before rendering, PRoGS loads a representative subset early, significantly reducing time-to-first-paint while maintaining perceptual quality [S1]. It is designed for on-device rendering applications constrained by memory and streaming applications requiring minimal bandwidth [S1].

## How it works
**Inputs:** A trained set of 3D Gaussians (positions, covariances, opacities, spherical harmonics coefficients) and a set of training views (camera poses and intrinsics) [G].
**Outputs:** A static global ordering of splats based on contribution, and a dynamic rendering pipeline that selects splats based on this order and viewport context [S1].

**Data Structures:**
1. **Training Views:** A list of camera parameters and image dimensions [G].
2. **Contribution Aggregator:** A global array storing a contribution score for each Gaussian index, initialized to zero [G].
3. **Splat Order:** A sorted list of Gaussian indices, ordered descending by their aggregated contribution score [S1].

**Parameters:**
* $k$: Number of contributing splats to return per pixel per training image during the contribution calculation phase. Typical value: 20 [S1].
* $p$: Progression percentage, the fraction of the total splats used for initial rendering or streaming chunks. Typical values tested: 0.2%, 0.5%, 1.0%, 10.0% [S1].

**Steps:**

1. **Render Training Views:** Render all training views to compute per-pixel contributions for every Gaussian in the scene [S1].
2. **Collect Top Contributors:** For each pixel in each training image, collect the top-$k$ contributing splats [S1].
3. **Aggregate Contributions:** Aggregate the collected contributions to create a global ordering of splats [S1].
4. **Dynamic Selection:** Dynamically select the number of splats to render or transmit based on the precomputed ordering, starting with a small fraction to achieve fast time-to-first-paint [S1].
5. **Viewport Integration:** Integrate the static ordering with real-time viewport context to prioritize relevant content during rendering [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_contribution_order(gaussians, training_views, k=20):
    """
    Computes a global ordering of splats based on their contribution to training views.
    
    Args:
        gaussians: List of Gaussian objects with properties (position, covariance, opacity, etc.)
        training_views: List of camera parameters and image dimensions
        k: Number of top contributing splats per pixel to track
        
    Returns:
        ordered_indices: List of Gaussian indices sorted by contribution (descending)
    """
    n_gaussians = len(gaussians)
    contribution_scores = [0.0] * n_gaussians
    
    # Step 1 & 2: Render and collect top-k per pixel
    for view in training_views:
        for y in range(view.height):
            for x in range(view.width):
                # Standard 3DGS splatting contribution calculation [G]
                pixel_contributions = []
                for i, g in enumerate(gaussians):
                    # Check if Gaussian 2D projection covers the pixel [G]
                    if covers_pixel(g, view, x, y):
                        # Compute contribution weight (e.g., opacity * 2D Gaussian value) [G]
                        weight = compute_contribution_weight(g, view, x, y)
                        pixel_contributions.append((weight, i))
                
                # Sort by weight descending and take top-k
                pixel_contributions.sort(key=lambda pair: pair[0], reverse=True)
                top_k = pixel_contributions[:k]
                
                # Step 3: Aggregate contributions
                # Note: The exact aggregation metric is not specified in the sources [G]
                for weight, idx in top_k:
                    contribution_scores[idx] += weight
                    
    # Step 3 continued: Create Ordering
    # Sort all Gaussian indices based on aggregated scores in descending order
    ordered_indices = sorted(range(n_gaussians), key=lambda i: contribution_scores[i], reverse=True)
    
    return ordered_indices

def covers_pixel(g, view, x, y):
    """Standard 2D Gaussian projection coverage check [G]."""
    # Projects 3D Gaussian to 2D image plane and checks if pixel (x,y) falls within the covariance ellipse
    return True  # Placeholder for standard projection math [G]

def compute_contribution_weight(g, view, x, y):
    """Standard 3DGS splatting contribution weight calculation [G]."""
    # Returns opacity * 2D Gaussian density at pixel (x,y)
    return 1.0  # Placeholder for standard weight math [G]

def progressive_render(gaussians, ordered_indices, view, progression_percentage=0.01):
    """
    Renders a view using a subset of splats determined by the precomputed order.
    
    Args:
        gaussians: List of Gaussian objects
        ordered_indices: Precomputed global ordering of Gaussian indices
        view: Current camera parameters
        progression_percentage: Fraction of total splats to use (e.g., 0.01 for 1%)
        
    Returns:
        image: Rendered image
    """
    n_gaussians = len(gaussians)
    num_splats_to_render = int(progression_percentage * n_gaussians)
    
    # Step 4: Dynamic Selection
    selected_indices = ordered_indices[:num_splats_to_render]
    selected_gaussians = [gaussians[i] for i in selected_indices]
    
    # Render using only the selected splats via standard 3DGS rasterization [G]
    image = standard_3dgs_rasterize(selected_gaussians, view)
    
    return image

def standard_3dgs_rasterize(gaussians, view):
    """Standard 3DGS rasterization returning final image [G]."""
    # Projects selected Gaussians, sorts by depth, accumulates color/alpha per pixel
    return None  # Placeholder for standard rasterization [G]
```

**Edge Cases and Pitfalls:**
*   **Degenerate Input:** If training views do not cover the entire scene, Gaussians outside the training view frustums may have zero contribution and be placed at the end of the order [G]. Ensure training views are representative of the final intended viewing angles [G].
*   **Precision:** Contribution scores are floating-point values [G]. For very large scenes, use 64-bit floats to avoid precision loss during accumulation [G].
*   **Boundaries:** The method assumes a fixed set of training views [G]. Changing the training set requires recomputing the order [G].

## Operating characteristics
*   **Time Complexity:** The pre-processing step requires rendering all training views with all Gaussians to compute contributions [S1]. The rendering step scales linearly with the number of splats selected for the current chunk [G].
*   **Memory Complexity:** Requires storing the contribution scores ($O(N)$) and the ordered indices ($O(N)$) [G]. The rendering memory scales with the active splat subset [G].
*   **Measured Performance:** At 0.2% of splats, PRoGS loads a basic level of the scene (e.g., a truck) while alternative approaches show it as completely missing [S1]. It significantly reduces time-to-first-paint compared to loading the full scene [S1].
*   **Strengths:** Reduces initial load time and bandwidth usage [S1]. Works with existing compression methods [S1]. Applicable to both complete scenes and individual objects [S1].
*   **Limitations:** Requires a post-training pass over all training views [S1]. The initial quality is an approximation; fine details may be missing until more splats are loaded [G].
*   **When to use:** On-device rendering with memory constraints, streaming applications with bandwidth limits, web-based viewers requiring fast initial paint [S1].
*   **When not to use:** When full fidelity is required immediately without progressive refinement [G].

## Background
PRoGS was introduced by Zoomers et al. in September 2024 as the first academic work to bring progressive rendering of 3DGS to an academic context [S1]. It addresses the substantial storage requirements of 3DGS, where each splat's individual data must be stored, and the limitation of compression techniques that still necessitate retrieving the entire scene before any part can be rendered [S1]. The method establishes a foundation for making remotely hosted 3DGS content more quickly accessible to end-users in over-the-top consumption scenarios [S1].

## Sources
[S1] PRoGS: Progressive Rendering of Gaussian Splats, https://doi.org/10.1109/wacv61041.2025.00308, fetched 2026-10-26
