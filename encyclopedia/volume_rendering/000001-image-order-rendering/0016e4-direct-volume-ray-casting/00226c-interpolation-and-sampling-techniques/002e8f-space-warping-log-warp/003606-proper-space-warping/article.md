# Proper Space Warping

Also called: 3D Perspective Warping Construction, F(x), F(x) = MG(x), PCA-based Proper Warping, PCA-based Warping

## Overview
Proper Space Warping constructs a local 3D-to-3D mapping $F: \mathbb{R}^3 \to \mathbb{R}^3$ that approximates a "proper" warping function, where the squared Euclidean distance in warp space equals the sum of squared distances across all visible cameras [S1][S2, unofficial]. It solves the problem of aligning grid-based scene representations with multi-view geometry by ensuring that axis-aligned grids in the warp space align with camera rays [S2, unofficial].

## How it works
**Inputs:**
- A local 3D region $S$ (typically a leaf node in a spatial hierarchy) [S2, unofficial].
- A set of $n_c$ visible cameras $\{C_i\}_{i=1}^{n_c}$ for region $S$ [S1][S2, unofficial].
- Number of sampled points $n_p$: Not given in the sources. [G]

**Outputs:**
- A warping function $F(x) = M G(x)$, where $M$ is a projection matrix and $G(x)$ maps 3D points to concatenated 2D projected coordinates [S1][S2, unofficial].
- The projection matrix $M \in \mathbb{R}^{3 \times 2n_c}$ [S1][S2, unofficial].

**Data Structures:**
- Camera Projection $C_i(x)$: Returns the 2D coordinates of 3D point $x$ in camera $i$'s image plane [S1][S2, unofficial].
- Mapping Function $G(x)$: Concatenates projections from all $n_c$ cameras.
  $$ G(x) = [C_1(x), C_2(x), \dots, C_{n_c}(x)] \in \mathbb{R}^{2n_c} $$
  [S2, unofficial]
- Projection Matrix $M$: A $3 \times 2n_c$ matrix constructed from the first three eigenvectors of the covariance matrix of sampled projected points [S1][S2, unofficial].
- Warp Space Points $z_j$: The result $z_j = F(x_j) \in \mathbb{R}^3$ [S1][S2, unofficial].

**Parameters:**
- $n_c$: Number of visible cameras. Typically set to 4 for leaf nodes visible by more than 4 cameras [S2, unofficial].
- Camera Selection: If $n_c > 4$, cameras are selected by maximizing the minimal pairwise distance between them [S2, unofficial].

**Steps:**
1. **Sampling**: Sample $n_p$ evenly-spaced points $\{x_j\}_{j=1}^{n_p}$ within the local region $S$ [S2, unofficial].
2. **Projection**: Compute the projected coordinates for all sampled points across all $n_c$ visible cameras:
   $$ y_j = G(x_j) = [C_1(x_j), \dots, C_{n_c}(x_j)] \in \mathbb{R}^{2n_c} $$
   [S2, unofficial]
3. **PCA**: Perform Principal Component Analysis on the set of points $\{y_j\}_{j=1}^{n_p}$ [S2, unofficial].
   - Compute the covariance matrix of $\{y_j\}$ [S2, unofficial].
   - Extract the first three eigenvectors corresponding to the largest eigenvalues [S1][S2, unofficial].
   - Construct $M$ by stacking these three eigenvectors as rows, yielding a $3 \times 2n_c$ matrix [S1][S2, unofficial].
4. **Warping Function Definition**: Define the warping function as:
   $$ F(x) = M G(x) $$
   [S1][S2, unofficial]
5. **Post-Normalization**: Apply post-normalization to $F(x)$ to ensure the resulting points $\{z_j\}$ in the warp space are located around the origin [S1][S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_proper_warping(region_points, cameras, n_c=4):
    """
    Computes the Proper Space Warping function F(x) = M * G(x) for a local region.
    
    Args:
        region_points: Array of shape (n_p, 3) containing evenly-spaced 3D points x_j in region S.
        cameras: List of camera objects or functions, each providing a project(x) method returning 2D coords.
        n_c: Number of cameras to use. If len(cameras) > n_c, select best n_c.
        
    Returns:
        M: Projection matrix of shape (3, 2 * n_c).
        selected_cameras: List of selected camera indices or objects.
        Z_centered: Warp space points centered around the origin.
    """
    # Step 0: Camera Selection (max-min distance heuristic)
    if len(cameras) > n_c:
        selected_cameras = _select_cameras_max_min(cameras, n_c)
    else:
        selected_cameras = cameras
        n_c = len(cameras)
        
    # Step 1 & 2: Project sampled points
    # y_j shape: (n_p, 2 * n_c)
    projected_points = []
    for x in region_points:
        y_j = []
        for cam in selected_cameras:
            coords = cam.project(x) 
            y_j.extend(coords)
        projected_points.append(y_j)
        
    Y = np.array(projected_points) # Shape (n_p, 2 * n_c)
    
    # Step 3: PCA
    # Center Y (standard PCA practice)
    Y_centered = Y - np.mean(Y, axis=0)
    cov_matrix = np.cov(Y_centered, rowvar=False)
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # Select first three eigenvectors (largest eigenvalues)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    top_3_indices = sorted_indices[:3]
    
    # M is constructed from the first three eigenvectors
    # eigenvectors are columns of shape (2n_c, n_eigenvalues), transpose to get rows
    M = eigenvectors[:, top_3_indices].T # Shape (3, 2 * n_c)
    
    # Step 4 & 5: Post-Normalization
    # Compute warp space points and center them around the origin
    Z = Y @ M.T # Shape (n_p, 3)
    Z_centered = Z - np.mean(Z, axis=0)
    
    return M, selected_cameras, Z_centered

def _select_cameras_max_min(cameras, n_c):
    """
    Greedy selection of n_c cameras to maximize the minimal pairwise distance.
    """
    selected = [cameras[0]]
    remaining = cameras[1:]
    
    while len(selected) < n_c and remaining:
        best_cam = None
        best_min_dist = -1.0
        
        for cam in remaining:
            min_dist = min(_camera_distance(cam, sel) for sel in selected)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_cam = cam
                
        selected.append(best_cam)
        remaining.remove(best_cam)
        
    return selected

def _camera_distance(c1, c2):
    """
    Computes angular distance between camera optical axes [G].
    """
    v1 = np.array(c1.optical_axis)
    v2 = np.array(c2.optical_axis)
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    return np.linalg.norm(v1 - v2)
```

**Edge Cases and Pitfalls:**
- **Fewer than 3 visible cameras**: PCA requires sufficient rank to produce a full-rank $M$. The source specifies $n_c=4$ typically, implying robustness [S2, unofficial]. Standard implementations require at least 3 cameras to resolve 3D structure [G].
- **Degenerate Camera Configurations**: If cameras are collinear or coplanar in a way that reduces the rank of the projected point cloud, PCA may fail to produce a full-rank $M$ [S2, unofficial].
- **Precision**: The source notes that $F(x)$ is an *approximately* proper warping function, relaxing the strict definition to sampled points [S1][S2, unofficial].

## Subtopics

### NDC Warping
Uses a fixed normalized device coordinate transformation for warping [G]. Choose when a simple, non-data-driven approach is sufficient [G]. [Link](7267-ndc-warping.md)

### Space Warping (Log+Warp)
Uses radial distortion to warp space towards the view cell center [G]. Choose when background dampening is prioritized over multi-view distance preservation [G]. [Link](5815-space-warping-log-warp.md)

## Operating characteristics
- **Time Complexity**: Not given in the sources. [G]
- **Memory Complexity**: Not given in the sources. [G]
- **Strengths**: Aligns grid-based representations with camera rays, reducing interpolation artifacts. Improves training stability for NeRFs with free camera trajectories [S2, unofficial].
- **Limitations**: Requires visible cameras for each region. Approximate, not exact, proper warping [S1][S2, unofficial].
- **When to Use**: When training NeRFs with diverse camera trajectories and using grid-based scene representations [S2, unofficial].
- **When Not to Use**: Not given in the sources. [G]

## Background
Proper Space Warping was introduced in the F2-NeRF paper (Wang et al., CVPR 2023) to enable fast neural radiance field training with free camera trajectories [S1][S2, unofficial]. It addresses the misalignment between axis-aligned grids and camera rays in multi-view settings by constructing a warping function that preserves multi-view distances [S2, unofficial]. The method relaxes the strict definition of proper warping to an approximate version solvable via PCA [S1][S2, unofficial].

## Sources
[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
