# Iterative Closest Point (ICP)

Also called: ICP Alignment, Iterative Closest Point (ICP) Alignment, Point-to-Point ICP Alignment

## Overview
Iterative Closest Point (ICP) is a registration algorithm that computes an optimal rigid transformation to align two point sets, typically a reconstructed point cloud and a ground truth mesh or reference point cloud [S2, S3]. It solves the spatial alignment problem by iteratively minimizing the distance between corresponding points in the two sets [S3]. Unlike [Rigid Parametric Alignment](8609-rigid-parametric-alignment.md), which requires explicit correspondences and solves for the transformation in closed form via Singular Value Decomposition, ICP automatically establishes correspondences by finding nearest neighbors in each iteration [S2]. It is primarily used to align reconstructed meshes or point clouds to a ground truth metric space for geometric evaluation [S1, unofficial][S3].

## How it works
**Inputs:**
1. Two point sets: a source set (e.g., vertices from a reconstructed mesh or point cloud) and a target set (e.g., vertices from a ground truth mesh or reference point cloud) [S2, S3].
2. `threshold`: Maximum correspondence distance for point matching. Default value is 0.1 [S1, unofficial].

**Outputs:**
1. A 4x4 rigid transformation matrix containing rotation and translation that aligns the source set to the target set [S1, unofficial].

**Data Structures:**
*   Source and target point arrays containing 3D coordinates [S2, S3].
*   4x4 transformation matrix, initialized as identity [S1, unofficial].

**Steps:**
1. **Preprocessing:** Convert input triangle meshes into point clouds using their vertex coordinates [S1, unofficial].
2. **Initialization:** Initialize the transformation matrix $T$ to a 4x4 identity matrix $I$ [S1, unofficial].
3. **Iteration:** Repeat the following steps until convergence or a maximum number of iterations is reached:
    a. **Correspondence:** For each point in the source set, find the closest point in the target set based on Euclidean distance [S2, S3]. If the distance exceeds `threshold`, the correspondence is discarded [S1, unofficial].
    b. **Transformation Estimation:** Compute the optimal rigid transformation (rotation $R$ and translation $t$) that minimizes the sum of squared distances between the corresponding points [S2, S3].
    c. **Update:** Compose the newly computed transformation with the current $T$ [G].
    d. **Apply:** Transform the source points using the updated $T$ for the next iteration [G].
4. **Output:** Return the final transformation matrix $T$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def icp(source_points, target_points, threshold=0.1, max_iterations=100):
    """
    Perform Iterative Closest Point registration.
    
    Args:
        source_points: np.ndarray of shape (N, 3), points to align.
        target_points: np.ndarray of shape (M, 3), reference points.
        threshold: float, maximum distance for valid correspondence.
        max_iterations: int, maximum number of iterations.
        
    Returns:
        T: np.ndarray of shape (4, 4), rigid transformation matrix.
    """
    # Initialize transformation matrix as identity
    T = np.eye(4)
    current_source = source_points.copy()
    prev_T = np.eye(4)

    for i in range(max_iterations):
        # Step 1: Find closest points (Correspondence)
        # Compute pairwise distances (N, M)
        diff = current_source[:, np.newaxis, :] - target_points[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=2)
        
        # Find index of minimum distance for each source point
        closest_indices = np.argmin(dists, axis=1)
        closest_points = target_points[closest_indices]
        
        # Filter correspondences based on threshold
        distances = np.min(dists, axis=1)
        valid_mask = distances <= threshold
        valid_source = current_source[valid_mask]
        valid_target = closest_points[valid_mask]
        
        # If no valid correspondences, stop
        if len(valid_source) == 0:
            break
            
        # Step 2: Compute optimal rigid transformation (Procrustes)
        # Center the points
        mean_source = np.mean(valid_source, axis=0)
        mean_target = np.mean(valid_target, axis=0)
        
        centered_source = valid_source - mean_source
        centered_target = valid_target - mean_target
        
        # Compute covariance matrix
        H = centered_source.T @ centered_target
        
        # SVD to find rotation
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Check for reflection (determinant -1) and correct if necessary
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
            
        # Compute translation
        t = mean_target - R @ mean_source
        
        # Step 3: Update transformation
        # Create 4x4 rotation matrix
        R_4x4 = np.eye(4)
        R_4x4[:3, :3] = R
        R_4x4[:3, 3] = t
        
        # Compose transformations: T_new = T_old @ R_4x4
        T = R_4x4 @ T
        
        # Apply transformation to source points for next iteration
        current_source = (R @ current_source.T).T + t
        
        # Check convergence (change in transformation matrix) [G]
        if np.linalg.norm(T - prev_T) < 1e-6:
            break
        prev_T = T.copy()
        
    return T
```

**Edge Cases and Pitfalls:**
*   **Singularities and Bad Correspondences:** ICP methods can exhibit singularities and establish bad correspondences in noise-free dense point clouds [S4].
*   **Local Minima:** ICP may find poor local minima, leading to suboptimal alignment on average [S4].
*   **Noise Sensitivity:** Under synthetic depth noise, Point-to-Plane ICP degrades significantly [S4]. Adding noise breaks symmetry and improves lower-quartile performance by helping avoid singularities [S4].

## Subtopics

### Point-to-Point ICP
In noise-free conditions, Point-to-Point ICP outperforms Point-to-Plane ICP and differentiable renderers, achieving errors to fractions of a degree [S4]. However, it suffers from poor local minima on average [S4].

### Point-to-Plane ICP
Under synthetic depth noise, Point-to-Plane ICP degrades significantly compared to differentiable renderers [S4]. It performs better than Point-to-Point ICP when noise is present, but still suffers large degradation in peak performance under noisy conditions [S4].

### Pose Estimation with ICP and Differentiable Renderers
The literature compares ICP variants against differentiable renderers for pose estimation tasks [S4]. While ICP provides high accuracy in noise-free scenarios, differentiable renderers are more robust to noise [S4]. Fuzzy Metaballs, a low-fidelity model using algebraic surfaces, show higher robustness under noise, achieving lower mean and percentile errors than ICP in noisy conditions [S4].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
*   **Noise-Free:** Point-to-Point ICP achieves errors to fractions of a degree, outperforming differentiable renderers by an order of magnitude [S4]. Fuzzy Metaballs have a median error 8x higher and a 25th percentile error 10x higher than ICP in these cases [S4].
*   **Noisy:** Under synthetic depth noise, ICP results see a large degradation in peak performance [S4]. Fuzzy Metaballs achieve the lowest mean, median, 25th, and 75th percentile errors, typically 2x better than ICP [S4].

**Strengths and Limitations:**
*   **Strengths:** High accuracy in noise-free, dense point cloud scenarios [S4].
*   **Limitations:** Prone to poor local minima on average [S4]. Sensitive to noise, with performance degrading significantly under synthetic depth noise [S4].

**When to Use:**
*   Use when high accuracy is required in noise-free or low-noise environments and the point clouds are dense [S4].
*   Use for aligning reconstructed point clouds to ground truth meshes for geometric evaluation [S1, unofficial][S3].

**When Not to Use:**
*   Use when the input data contains significant noise, as differentiable renderers or Fuzzy Metaballs may be more robust [S4].

## Background
ICP was introduced by Besl and McKay in 1992 [S2]. It is commonly used to align reconstructed meshes or point clouds to a ground truth metric space for evaluation purposes [S1, unofficial][S2, S3]. The method is often employed in the context of evaluating Neural Radiance Fields (NeRFs) and other 3D reconstruction techniques against terrestrial laser scanning (TLS) data [S2, S3].

## Sources
[S1] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)
[S2] GEOMETRIC ACCURACY ANALYSIS BETWEEN NEURAL RADIANCE FIELDS (NERFS) AND TERRESTRIAL LASER SCANNING (TLS), https://doi.org/10.5194/isprs-archives-xlviii-1-w3-2023-153-2023, fetched 2026-10-29
[S3] Vision through Obstacles—3D Geometric Reconstruction and Evaluation of Neural Radiance Fields (NeRFs), https://doi.org/10.3390/rs16071188, fetched 2026-10-30
[S4] Approximate Differentiable Rendering with Algebraic Surfaces, https://doi.org/10.1007/978-3-031-19824-3_35, fetched 2026-10-26
