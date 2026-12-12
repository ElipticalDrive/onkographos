# Frustum Culling Integration

Also called: Base+Frustum culling

## Overview
Frustum Culling Integration is a visibility optimization technique applied during the progressive loading of 3D Gaussian Splatting (3DGS) representations [S1]. It filters splats based on their projection into the viewing frustum to prioritize data transmission and rendering for visible regions [S1]. It differs from its sibling [Bounding-Sphere Tree Traversal with Frame-Rate Control](7227-bounding-sphere-tree-traversal-with-frame-rate-control.md) by focusing on geometric visibility rather than frame-rate stability, and from [Frustum-Occlusion Culling for Octree Traversal](12324-frustum-occlusion-culling-for-octree-traversal.md) by not accounting for depth-based occlusions within the current frame [S1].

## How it works
**Inputs:**
- A pre-sorted list of 3D Gaussians (splats) based on global contribution ordering [S1].
- The current camera view matrix and projection matrix [S1].
- A frustum margin parameter [S1].

**Outputs:**
- A filtered subset of splats that are deemed visible within the viewing frustum [S1].

**Data Structures:**
- The splat list is assumed to be ordered by contribution (e.g., based on the contribution of the 20 highest contributing Gaussians per pixel as a proxy for importance) [S1].

**Steps:**
1. **Projection:** Project all splats onto the image plane using the current view and projection matrices [S1].
2. **Frustum Test:** Determine if the projected splat lies within the viewing frustum boundaries [S1].
3. **Margin Application:** Expand the frustum boundaries by a specified margin percentage before performing the test [S1]. This accounts for the fact that Gaussians cover areas rather than points, so a Gaussian whose mean falls outside the frustum may still contribute to the image [S1].
4. **Filtering:** Discard splats that fall outside the expanded frustum boundaries [S1].
5. **Prioritization (Optional):** If "In-frustum prioritization" is active, select a specific percentage of the remaining splats from within the frustum to allow for rapid movement while focusing on visible content [S1].

**Parameters:**
- **Frustum Margin:** The percentage by which frustum boundaries are increased. Typical value: 30% [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def frustum_cull_splats(splats, view_matrix, proj_matrix, margin_percent=0.3):
    """
    Filters splats based on viewing frustum visibility.
    
    Args:
        splats: List of Gaussian splats, each with 'mean' (vec3), 'cov' (mat3), etc.
        view_matrix: 4x4 view matrix.
        proj_matrix: 4x4 projection matrix.
        margin_percent: Fraction to expand frustum boundaries (e.g., 0.3 for 30%).
        
    Returns:
        List of splats inside the frustum.
    """
    visible_splats = []
    margin = margin_percent
    
    for splat in splats:
        # 1. Project mean position to clip space
        pos_homogeneous = [splat.mean[0], splat.mean[1], splat.mean[2], 1.0]
        clip_pos = mat_vec_mul(proj_matrix, mat_vec_mul(view_matrix, pos_homogeneous))
        
        # 2. Perspective divide to get NDC
        if clip_pos[3] <= 0.0:
            continue # Behind camera or invalid
            
        ndc_x = clip_pos[0] / clip_pos[3]
        ndc_y = clip_pos[1] / clip_pos[3]
        ndc_z = clip_pos[2] / clip_pos[3]
        
        # 3. Check bounds with margin
        # Standard NDC range is [-1, 1]. 
        # Expanded range: [-1-margin, 1+margin]
        if (-1.0 - margin <= ndc_x <= 1.0 + margin) and \
           (-1.0 - margin <= ndc_y <= 1.0 + margin) and \
           (-1.0 - margin <= ndc_z <= 1.0 + margin):
            visible_splats.append(splat)
            
    return visible_splats
```

**Edge Cases and Pitfalls:**
- **Occlusion Ignorance:** Frustum culling occurs after global ordering is determined [S1]. It does not account for occlusions from the current viewpoint [S1]. If more than 10% of splats are visible, small background splats may still not be selected because the culling does not re-order based on depth [S1].
- **Partial Visibility:** Since Gaussians cover areas, a splat whose mean is outside the frustum might still contribute to the image [S1]. The margin parameter mitigates this [S1].

## Subtopics

### In-frustum prioritization
A technique to fine-tune ordering based on the user's initial pose, selecting a percentage of splats from within the viewing frustum to allow rapid movement [S1]. It projects all splats onto the image plane and filters those outside the frustum [S1]. It uses a frustum margin (typically 30%) to count Gaussians as inside even if their mean falls outside, since Gaussians cover areas rather than points [S1].

## Operating characteristics
**Performance:** The complete approach (with octree and frustum culling) performs better when user-specific view information is available [S1]. However, if more than 10% of splats are visible, small background splats may still not be selected due to the lack of occlusion awareness [S1].
**Strengths:** Improves foreground quality and reduces bandwidth for visible regions [S1].
**Limitations:** Does not handle occlusions; effectiveness depends on the percentage of visible splats [S1].
**When to use:** When user-specific view information is available and the goal is to prioritize visible foreground content [S1].

## Background
Originating from the PRoGS (Progressive Rendering of Gaussian Splats) paper, this technique was introduced to address the challenges of progressive rendering of 3DGS [S1]. It builds on the base approach of global ordering and integrates frustum culling to optimize data loading based on the user's viewpoint [S1]. The method was developed to allow rapid movement and focus on visible content in dynamic scenes [S1].

## Sources
[S1] PRoGS: Progressive Rendering of Gaussian Splats, https://doi.org/10.1109/wacv61041.2025.00308, fetched 2026-10-26
