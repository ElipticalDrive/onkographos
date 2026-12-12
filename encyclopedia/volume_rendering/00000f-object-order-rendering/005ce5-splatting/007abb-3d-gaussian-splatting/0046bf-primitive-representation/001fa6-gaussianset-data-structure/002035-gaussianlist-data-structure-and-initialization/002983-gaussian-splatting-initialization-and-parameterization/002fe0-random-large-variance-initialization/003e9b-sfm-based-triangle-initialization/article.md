# SfM-Based Triangle Initialization

Also called: Initialization and Training, SfM Triangle Init, Triangle Initialization

## Overview
SfM-Based Triangle Initialization is a method for initializing 3D triangle primitives for differentiable rendering using Structure-from-Motion (SfM) point clouds [S1]. It generates a geometrically plausible starting configuration by sizing triangles proportionally to local point density and orienting them randomly to avoid bias [S1]. Unlike [Random Large-Variance Initialization](6129-random-large-variance-initialization.md), which relies on sparse random sampling with large variance, this method uses deterministic SfM positions and local nearest-neighbor distances to set primitive scale [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of 3D points $Q = \{q_1, \dots, q_N\}$ from an SfM reconstruction [S1].
- Output: A set of triangles, each defined by three vertices $V_i = \{v_{i,1}, v_{i,2}, v_{i,3}\}$, along with initial parameters for sharpness $\sigma$, opacity $o$, and spherical harmonic color coefficients $c$ [S1].

**Data Structures:**
- Each triangle stores three 3D vertices [S1].
- Associated scalar/vector attributes ($\sigma, o, c$) are stored per triangle [S1].

**Steps:**
1. **Point Sampling:** [S2, unofficial] selects $2/3$ of target points using farthest point sampling (FPS) on $Q$, and the remaining $1/3$ uniformly at random. [S1] initializes triangles for every SfM point. [G] The method operates on the selected subset $Q'$, and unsampled points are discarded in the [S2, unofficial] variant.
2. **Local Density Estimation:** For each point $q \in Q'$, compute $d$ as the average Euclidean distance to its three nearest neighbors in $Q$ [S1].
3. **Vertex Initialization:** Sample three vertices $\{u_1, u_2, u_3\}$ uniformly at random from the unit sphere. Scale and center them to form the triangle: $v_j = q + k \cdot d \cdot u_j$ for $j \in \{1, 2, 3\}$, where $k$ is a scaling constant [S1]. This creates an approximately equilateral, randomly oriented triangle with size proportional to $d$ [S1]. [S2, unofficial] sets the radius to $d/4$, implying $k=0.25$ [S2, unofficial].
4. **Parameter Initialization:** [G] Initialize $\sigma, o, c$ to standard defaults (e.g., $o=1.0$, SH to white, $\sigma$ to a standard value) as required by differentiable rendering pipelines [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def farthest_point_sampling(points, n_samples):
    """Standard FPS implementation [G]."""
    N = points.shape[0]
    indices = [np.random.randint(N)]
    dists = np.full(N, np.inf)
    for _ in range(n_samples - 1):
        dists_to_sampled = np.linalg.norm(points[indices[-1]] - points, axis=1)
        dists = np.minimum(dists, dists_to_sampled)
        next_idx = np.argmax(dists)
        indices.append(next_idx)
    return np.array(indices)

def initialize_triangles(sfm_points, k=1.0, use_fps=False, fps_ratio=2/3):
    """Initialize 3D triangles from SfM points."""
    N = sfm_points.shape[0]
    vertices = np.zeros((N, 3, 3))
    
    # Step 1: Point Sampling
    if use_fps:
        n_fps = int(fps_ratio * N)
        fps_idx = farthest_point_sampling(sfm_points, n_fps)
        n_rand = N - n_fps
        rand_idx = np.random.choice(N, n_rand, replace=False)
        selected_idx = np.concatenate([fps_idx, rand_idx])
        selected_points = sfm_points[selected_idx]
    else:
        selected_points = sfm_points
        selected_idx = np.arange(N)
        
    # Step 2 & 3: For each selected point
    for i, q in enumerate(selected_points):
        # Find 3 nearest neighbors
        diffs = sfm_points - q
        dists = np.linalg.norm(diffs, axis=1)
        dists[i] = np.inf  # Exclude self
        nearest_idx = np.argsort(dists)[:3]
        nearest_points = sfm_points[nearest_idx]
        
        # Average distance d
        d = np.mean(np.linalg.norm(nearest_points - q, axis=1))
        
        # Sample 3 vertices from unit sphere
        u = np.random.randn(3, 3)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        
        # Scale and center
        vertices[selected_idx[i]] = q + k * d * u
        
    return vertices
```

**Parameters:**
- $k$: Scaling constant for triangle size relative to neighbor distance $d$ [S1]. [S2, unofficial] uses $k=0.25$ [S2, unofficial].

**Edge Cases:**
- Sparse SfM points: $d$ may be large, leading to oversized triangles [S1].
- Dense clusters: $d$ may be small, leading to tiny triangles [S1].
- Degenerate triangles: Random sampling on the unit sphere is unlikely to produce collinear points, but precision issues could arise [G].

## Subtopics

### [HDR-GS Initialization and Optimization](19685-hdr-gs-initialization-and-optimization.md)
HDR-GS initialization and optimization is a method for initializing 3D Gaussian primitives and training a Gaussian Splatting model for High Dynamic Range (HDR) novel view synthesis. It addresses the limitation of standard 3D Gaussian Splatting which relies on Low Dynamic Range images and often lacks accurate SfM point clouds for initialization in HDR datasets. Unlike standard 3DGS which initializes from SfM points of LDR inputs, HDR-GS recalibrates camera parameters using SfM on LDR views captured at a single exposure time to generate initial 3D Gaussian positions, then optimizes the scene using a combined pixel-wise loss and a µ-law domain constraint loss. This approach establishes a robust data foundation for 3DGS-based algorithms in 3D HDR imaging.

## Operating characteristics
- Time and memory complexity: Not given in the sources.
- Strengths: Geometrically aware initialization; adapts to local scene density [S1].
- Limitations: Requires high-quality SfM point cloud; sensitive to SfM noise/outliers [G].

## Background
Proposed in the context of differentiable triangle splatting to replace Gaussian initialization with triangle primitives [S1]. Adapted for extreme radiance field simplification using a hybrid sampling strategy [S2, unofficial].

## Sources
[S1] Triangle Splatting for Real-Time Radiance Field Rendering, https://doi.org/10.1109/3DV69130.2026.00123, fetched 2026-10-27
[S2] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
