# Ray Angle Computation

Also called: Angular Difference Computation, Ray-to-Ray Angle Calculation

## Overview
Ray Angle Computation calculates the angular relationship between a query ray and reference rays originating from different camera poses to encode viewing geometry [S1, unofficial]. It solves the problem of capturing multi-view consistency by explicitly measuring the divergence between the direction from a query camera to a 3D point and the direction from training cameras to that same point [S1, unofficial]. Unlike sibling methods that rely on coordinate transformation matrices or implicit feature generation, this method directly computes the dot product and Euclidean distance between normalized direction vectors [S1, unofficial].

## How it works
**Inputs:**
- `xyz`: A tensor of 3D points with shape $(N, 3)$, where $N$ is the number of points [S1, unofficial].
- `query_camera`: A tensor containing the query camera pose, typically a $4 \times 4$ transformation matrix flattened or reshaped, with shape $(1, 16)$ or $(4, 4)$ [S1, unofficial].
- `train_cameras`: A tensor containing training camera poses, shape $(M, 16)$ or $(M, 4, 4)$, where $M$ is the number of training views [S1, unofficial].

**Outputs:**
- `ray_diff_dot`: The dot product between the query ray direction and each training ray direction, shape $(N, M)$ [S1, unofficial].
- `ray_diff_norm`: The Euclidean distance between the query ray direction and each training ray direction, shape $(N, M)$ [S1, unofficial].

**Data Structures:**
- Camera poses are represented as $4 \times 4$ homogeneous transformation matrices [S1, unofficial].
- The translation component is located at indices `[0:3, 3]` (or flattened indices corresponding to the last column) [S1, unofficial].
- Directions are 3D vectors [G].

**Steps:**
1. **Extract Poses:** Reshape `train_cameras` into shape $(M, 4, 4)$ and `query_camera` into shape $(1, 4, 4)$ [S1, unofficial]. Repeat the query pose $M$ times to align with training views, resulting in shape $(M, 4, 4)$ for both, or broadcast appropriately during subtraction [S1, unofficial].
2. **Compute Query Ray Direction:** Calculate the vector from the query camera center to the 3D points:
   $$ \mathbf{v}_{query} = \mathbf{xyz} - \mathbf{t}_{query} $$
   where $\mathbf{t}_{query}$ is the translation part of the query camera pose [S1, unofficial]. Normalize $\mathbf{v}_{query}$:
   $$ \mathbf{d}_{query} = \frac{\mathbf{v}_{query}}{\|\mathbf{v}_{query}\| + \epsilon} $$
3. **Compute Training Ray Directions:** Calculate the vector from each training camera center to the 3D points:
   $$ \mathbf{v}_{train}^{(i)} = \mathbf{xyz} - \mathbf{t}_{train}^{(i)} $$
   where $\mathbf{t}_{train}^{(i)}$ is the translation of the $i$-th training camera [S1, unofficial]. Normalize each:
   $$ \mathbf{d}_{train}^{(i)} = \frac{\mathbf{v}_{train}^{(i)}}{\|\mathbf{v}_{train}^{(i)}\| + \epsilon} $$
4. **Compute Difference Vector:** Calculate the vector difference between the normalized query direction and each normalized training direction:
   $$ \mathbf{diff}^{(i)} = \mathbf{d}_{query} - \mathbf{d}_{train}^{(i)} $$
5. **Compute Norm of Difference:** Calculate the Euclidean norm of the difference vector:
   $$ \text{ray\_diff\_norm}^{(i)} = \|\mathbf{diff}^{(i)}\| $$
6. **Compute Dot Product:** Calculate the dot product between the normalized directions:
   $$ \text{ray\_diff\_dot}^{(i)} = \mathbf{d}_{query} \cdot \mathbf{d}_{train}^{(i)} $$

**Parameters:**
- $\epsilon$: A small constant for numerical stability, typically $10^{-6}$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Vectors:** If a point coincides with a camera center, the direction vector becomes zero [G]. The addition of $\epsilon$ in the denominator prevents division by zero [S1, unofficial].
- **Precision:** Normalization should be performed before dot product and difference calculations to ensure angular metrics are scale-invariant [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def compute_ray_angles(xyz, query_camera, train_cameras, eps=1e-6):
    """
    Compute angular difference between query ray and training rays.
    
    Args:
        xyz: Tensor of shape (N, 3) representing 3D points.
        query_camera: Tensor of shape (1, 16) or (4, 4) representing query pose.
        train_cameras: Tensor of shape (M, 16) or (M, 4, 4) representing training poses.
        eps: Small constant for numerical stability.
        
    Returns:
        ray_diff_dot: Tensor of shape (N, M) with dot products.
        ray_diff_norm: Tensor of shape (N, M) with Euclidean distances between directions.
    """
    # Reshape poses to (N_cam, 4, 4)
    if query_camera.dim() == 2 and query_camera.shape[1] == 16:
        query_pose = query_camera.view(1, 4, 4)
    else:
        query_pose = query_camera.unsqueeze(0)
        
    if train_cameras.dim() == 2 and train_cameras.shape[1] == 16:
        train_poses = train_cameras.view(-1, 4, 4)
    else:
        train_poses = train_cameras
        
    # Extract translation vectors (last column of the 4x4 matrix)
    # Shape: (1, 3) and (M, 3)
    t_query = query_pose[:, :3, 3]  # (1, 3)
    t_train = train_poses[:, :3, 3] # (M, 3)
    
    # Compute direction from query camera to points
    # xyz: (N, 3), t_query: (1, 3) -> broadcast to (N, 3)
    ray2tar_raw = xyz - t_query  # (N, 3)
    ray2tar_norm = torch.norm(ray2tar_raw, dim=1, keepdim=True) # (N, 1)
    ray2tar_pose = ray2tar_raw / (ray2tar_norm + eps)  # (N, 3)
    
    # Compute direction from train cameras to points
    # t_train: (M, 3), xyz: (N, 3) -> need to broadcast correctly
    # We want result (N, M, 3)
    # Reshape for broadcasting: xyz (N, 1, 3), t_train (1, M, 3)
    xyz_expanded = xyz.unsqueeze(1)  # (N, 1, 3)
    t_train_expanded = t_train.unsqueeze(0) # (1, M, 3)
    
    ray2train_raw = xyz_expanded - t_train_expanded # (N, M, 3)
    ray2train_norm = torch.norm(ray2train_raw, dim=2, keepdim=True) # (N, M, 1)
    ray2train_pose = ray2train_raw / (ray2train_norm + eps) # (N, M, 3)
    
    # Compute difference vector
    # ray2tar_pose: (N, 3) -> (N, 1, 3)
    ray2tar_expanded = ray2tar_pose.unsqueeze(1) # (N, 1, 3)
    ray_diff = ray2tar_expanded - ray2train_pose # (N, M, 3)
    
    # Compute norm of difference
    ray_diff_norm = torch.norm(ray_diff, dim=2) # (N, M)
    
    # Compute dot product
    # ray2tar_pose: (N, 3), ray2train_pose: (N, M, 3)
    ray_diff_dot = torch.sum(ray2tar_expanded * ray2train_pose, dim=2) # (N, M)
    
    return ray_diff_dot, ray_diff_norm
```

## Subtopics

### [Angle Feature Generation](7126-angle-feature-generation.md)
Creates explicit feature vectors from angular differences for multi-view stereo. It builds on [Ray Angle Computation](3156-ray-angle-computation.md) by converting the computed angles into features that encode viewing geometry, explicitly using dot products to capture angular similarity.

### [Ray-Confidence Modeling](17098-ray-confidence-modeling.md)
Estimates the reliability of volumetric primitives based on ray coverage. It uses angular relationships to assign higher confidence to well-observed regions and lower confidence to occluded areas, adapting regularization strength.

## Operating characteristics
- **Time Complexity:** $O(N \cdot M)$, where $N$ is the number of points and $M$ is the number of training cameras [G]. Each point requires a direction calculation and comparison against all training views [G].
- **Memory Complexity:** $O(N \cdot M)$ to store the intermediate direction tensors and the resulting difference metrics [G].
- **Strengths:** Explicitly captures geometric consistency between views [G]. Simple to implement using standard vector operations [G].
- **Limitations:** Computationally expensive for large numbers of training views or points [G]. Sensitive to the accuracy of the 3D point positions and camera poses [G].
- **When to use:** Multi-view stereo reconstruction, NeRF-based methods requiring view-dependent features, or any scenario where angular consistency between views is a strong prior [G].
- **When not to use:** Real-time applications with strict latency constraints and many views, or when camera poses are highly inaccurate [G].

## Background
The method is used in multi-view reconstruction frameworks to compute angular differences between rays from different camera poses [S1, unofficial]. It addresses the need to distinguish between different viewing angles in sparse-view reconstruction tasks [S1, unofficial].

## Sources
[S1] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
