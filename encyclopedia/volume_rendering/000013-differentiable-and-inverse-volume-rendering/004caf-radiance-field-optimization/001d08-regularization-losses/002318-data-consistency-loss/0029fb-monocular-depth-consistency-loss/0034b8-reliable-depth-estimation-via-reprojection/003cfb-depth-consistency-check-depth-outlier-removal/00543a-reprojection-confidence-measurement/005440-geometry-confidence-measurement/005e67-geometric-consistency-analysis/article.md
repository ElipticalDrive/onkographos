# Geometric Consistency Analysis

Also called: Opacity and Geometric Consistency Evaluation

## Overview
Geometric Consistency Analysis evaluates the reliability of predicted depth and opacity in multi-view reconstruction by assigning geometric labels to points based on their agreement with ground-truth data across multiple views [S1, unofficial]. It distinguishes between accurate surface predictions, free-space errors, and uncertain regions to identify outliers that violate observed geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Predicted depth values for a set of 3D points across $N$ views; ground-truth (GT) depth maps for the same views; camera poses for all views [S1, unofficial].
- **Outputs:** A geometric label for each point: `inconsistent`, `surface-consistent`, or `uncertain` [S1, unofficial].

**Data Structures:**
- A list or array of points, where each point is associated with a set of depth predictions $d_{pred}^v$ from view $v$ and a GT depth $d_{gt}^v$ [S1, unofficial].
- A boolean mask for depth-edge samples to be excluded [S1, unofficial].

**Parameters:**
- **Depth tolerance threshold:** $\tau = \max(0.03 \text{ m}, 0.01 \cdot d)$, where $d$ is the depth value [S1, unofficial].

**Steps:**
1. **Exclude Depth Edges:** Identify samples located at depth edges in the GT depth maps and exclude them from the analysis [S1, unofficial].
2. **Count View Agreements and Violations:** For each remaining point, iterate over all views and compare the predicted depth against the GT depth using the tolerance threshold [S1, unofficial].
3. **Classify Points:** Assign labels based on the counts: a point is `inconsistent` if it violates GT-observed free space in at least two views and agrees with no observed surface depth [S1, unofficial]. A point is `surface-consistent` if it agrees with at least two views and has no free-space violations [S1, unofficial]. All remaining points are classified as `uncertain` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def assign_geometric_labels(points, gt_depths, pred_depths, camera_poses, is_edge_mask):
    """
    Assigns geometric labels to points based on multi-view consistency with GT depth.
    """
    labels = {}
    
    for point_id in points:
        if is_edge_mask.get(point_id, False):
            continue  # Exclude depth-edge samples [S1, unofficial]
            
        violations = 0
        agreements = 0
        
        for view_id in camera_poses:
            u, v = project_3d_to_2d(points[point_id], camera_poses[view_id])
            gt_d = sample_depth_map(gt_depths[view_id], u, v)
            pred_d = sample_depth_map(pred_depths[view_id], u, v)
            
            if gt_d is None or pred_d is None:
                continue
            
            tau = max(0.03, 0.01 * gt_d)
            
            if abs(pred_d - gt_d) > tau:
                violations += 1
            else:
                agreements += 1
        
        if violations >= 2 and agreements == 0:
            labels[point_id] = 'inconsistent'
        elif agreements >= 2 and violations == 0:
            labels[point_id] = 'surface_consistent'
        else:
            labels[point_id] = 'uncertain'
            
    return labels

def project_3d_to_2d(point_3d, camera_pose):
    """Projects a 3D point to 2D pixel coordinates using standard pinhole camera model [G]."""
    # Returns (u, v)
    pass

def sample_depth_map(depth_map, u, v):
    """Samples depth value at pixel coordinates (u, v) from a depth map using bilinear interpolation [G]."""
    # Returns depth value or None if out of bounds
    pass
```

**Edge Cases and Pitfalls:**
- **Depth Edges:** Samples at depth edges must be excluded to avoid ambiguous labeling due to partial volume effects or occlusion boundaries [S1, unofficial].
- **Tolerance Scaling:** The tolerance scales linearly with depth ($0.01d$), so deeper points require larger absolute errors to be considered inconsistent [S1, unofficial].

## Subtopics

### Cycle Reprojection Error
A metric to evaluate geometric consistency across views by measuring the Euclidean distance between original and reprojected pixel locations after a round-trip projection [S2, unofficial]. The procedure renders depth maps for a reference view, back-projects pixels into 3D space, projects the 3D points into a neighboring view to sample the corresponding depth, back-projects the sampled depth into the neighboring view, and reprojects back to the reference view [S2, unofficial]. The cycle error is computed as the Euclidean distance between the original and reprojected pixel locations [S2, unofficial]. It is used to evaluate geometric consistency during training and to compare depth-rendering methods [S2, unofficial].

## Operating characteristics
- **Time and Memory Complexity:** Not given in the sources.
- **Measured Performance:** On held-out Hypersim validation scenes, this procedure identifies 36,125 inconsistent points [S1, unofficial].
- **Strengths:** Provides a clear, interpretable classification of prediction reliability based on ground truth [S1, unofficial].
- **When to use:** When evaluating the accuracy of feed-forward depth/opacity predictions against known ground truth [S1, unofficial].

## Background
Developed for analyzing feed-forward 3D Gaussian Splatting methods [S1, unofficial]. It was introduced to analyze and improve the reliability of opacity and depth predictions by explicitly labeling geometric consistency [S1, unofficial]. The method is used in the evaluation of multi-view reconstruction accuracy, particularly in scenes from the Hypersim dataset [S1, unofficial].

## Sources
[S1] InfiniSplat v2: Analyzing and Improving Feed-Forward 3DGS from Any Views, https://arxiv.org/abs/2610.20341, fetched 2026-10-29 (unofficial)
[S2] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)
