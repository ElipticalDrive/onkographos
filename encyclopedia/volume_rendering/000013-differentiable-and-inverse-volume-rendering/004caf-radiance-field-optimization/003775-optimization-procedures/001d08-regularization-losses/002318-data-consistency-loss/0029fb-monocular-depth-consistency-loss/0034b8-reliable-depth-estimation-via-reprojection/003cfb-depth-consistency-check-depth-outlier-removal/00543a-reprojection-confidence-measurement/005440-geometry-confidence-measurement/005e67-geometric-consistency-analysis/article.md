# Geometric Consistency Analysis

Also called: Opacity and Geometric Consistency Evaluation

## Overview
Geometric Consistency Analysis evaluates the reliability of predicted depth and opacity in multi-view reconstruction by assigning geometric labels to points based on their agreement with ground-truth data across multiple views [S1, unofficial]. It distinguishes between accurate surface predictions, free-space errors, and uncertain regions to identify outliers that violate observed geometry [S1, unofficial]. It sets itself apart from sibling methods like [Depth-free motion evidence (Epipolar Residual)](20194-depth-free-motion-evidence-epipolar-residual.md) by relying on explicit ground-truth depth comparisons rather than motion or epipolar constraints [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Predicted depth values for a set of 3D points across $N$ views; Ground-truth (GT) depth maps for the same views; Camera poses for all views [S1, unofficial].
- **Outputs:** A geometric label for each point: `inconsistent`, `surface-consistent`, or `uncertain` [S1, unofficial].

**Data Structures:**
- A list or array of points, where each point is associated with a set of depth predictions $d_i^v$ from view $v$ and a GT depth $d_{gt}^v$ [S1, unofficial].
- A boolean mask for depth-edge samples to be excluded [S1, unofficial].

**Parameters:**
- **Depth tolerance threshold ($\tau$):** $\tau = \max(0.03 \text{ m}, 0.01 \cdot d)$, where $d$ is the depth value [S1, unofficial].
- **View count threshold ($k$):** 2 views [S1, unofficial].

**Steps:**
1. **Exclude Depth Edges:** Identify samples located at depth edges in the GT depth maps and exclude them from the analysis [S1, unofficial].
2. **Initialize Labels:** For each remaining point, initialize its status as `uncertain` [S1, unofficial].
3. **Check Free-Space Violations:** For each view $v$, let $d_{pred}^v$ be the predicted depth and $d_{gt}^v$ be the GT depth. If $|d_{pred}^v - d_{gt}^v| > \tau$, the point violates the GT-observed free space in view $v$ [S1, unofficial].
4. **Check Surface Agreement:** For each view $v$, if $|d_{pred}^v - d_{gt}^v| \le \tau$, the point agrees with the observed surface depth in view $v$ [S1, unofficial].
5. **Assign Labels:** Classify a point as `inconsistent` if it violates GT-observed free space in at least $k$ views and agrees with no observed surface depth [S1, unofficial]. Classify a point as `surface-consistent` if it agrees with at least $k$ views and has no free-space violations [S1, unofficial]. Classify all remaining points as `uncertain` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_geometric_labels(points, gt_depths, pred_depths, camera_poses, tolerance_func, is_edge_mask):
    """
    Assigns geometric labels to points based on multi-view consistency with GT depth.
    """
    labels = {}
    k = 2  # Minimum number of views for consistency
    
    for point_id in points:
        if is_edge_mask.get(point_id, False):
            continue  # Exclude depth-edge samples [S1, unofficial]
            
        violations = 0
        agreements = 0
        
        for view_id in camera_poses:
            # Standard pinhole projection: p_2d = K * R * (p_3d - C)
            u, v = project_point(points[point_id], camera_poses[view_id])
            
            # Bilinear sampling from depth maps
            gt_d = sample_depth(gt_depths[view_id], u, v)
            pred_d = sample_depth(pred_depths[view_id], u, v)
            
            if gt_d is None or pred_d is None:
                continue
            
            tau = tolerance_func(gt_d)
            
            if abs(pred_d - gt_d) > tau:
                violations += 1
            else:
                agreements += 1
        
        if violations >= k and agreements == 0:
            labels[point_id] = 'inconsistent'
        elif agreements >= k and violations == 0:
            labels[point_id] = 'surface_consistent'
        else:
            labels[point_id] = 'uncertain'
            
    return labels

def project_point(point_3d, camera_pose):
    """Projects a 3D point to 2D pixel coordinates using camera intrinsics and extrinsics [G]."""
    # Returns (u, v)
    pass

def sample_depth(depth_map, u, v):
    """Samples depth value at pixel coordinates (u, v) from a depth map [G]."""
    # Returns depth value or None if out of bounds
    pass
```

**Edge Cases and Pitfalls:**
- **Depth Edges:** Samples at depth edges must be excluded to avoid ambiguous labeling due to partial volume effects or occlusion boundaries [S1, unofficial].
- **Tolerance Scaling:** The tolerance scales with depth ($0.01d$), so deeper points require larger absolute errors to be considered inconsistent [S1, unofficial].

## Subtopics

### Cycle Reprojection Error
A metric to evaluate geometric consistency across views by measuring the Euclidean distance between original and reprojected pixel locations after a round-trip projection [S2, unofficial]. It is used to evaluate geometric consistency during training and to compare depth-rendering methods [S2, unofficial]. The procedure follows these steps: 1. Render depth maps for a reference view [S2, unofficial]. 2. Back-project pixels from the reference view depth map into 3D space [S2, unofficial]. 3. Project the 3D points into a neighboring view to sample the corresponding depth value [S2, unofficial]. 4. Back-project the sampled depth into the neighboring view, then reproject back to the reference view [S2, unofficial]. 5. Compute the Euclidean distance between the original pixel location and the reprojected pixel location to obtain the cycle error [S2, unofficial].

## Operating characteristics
- **Measured Performance:** On held-out Hypersim validation scenes, this procedure identifies 36,125 inconsistent points [S1, unofficial].
- **Strengths:** Provides a clear, interpretable classification of prediction reliability based on ground truth [S1, unofficial].
- **When to use:** When evaluating the accuracy of feed-forward depth/opacity predictions against known ground truth [S1, unofficial].

## Background
Developed for analyzing feed-forward 3D Gaussian Splatting methods [S1, unofficial]. It was introduced to analyze and improve the reliability of opacity and depth predictions by explicitly labeling geometric consistency [S1, unofficial]. The method is used in the evaluation of multi-view reconstruction accuracy, particularly in scenes from the Hypersim dataset [S1, unofficial].

## Sources
[S1] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
[S2] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
