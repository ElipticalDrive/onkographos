# Voronoi-like Segmentation Volume Generation

Also called: Synthetic Segmentation Volume Generation, Voronoi-like volume creation

## Overview
Voronoi-like Segmentation Volume Generation creates a 3D volume where each voxel is assigned a label corresponding to the index of its nearest neighbor in a synthetic, Poisson-distributed point set [S1, unofficial]. It solves the problem of generating structured, spatially coherent segmentation labels for volume data without relying on input geometry [S1, unofficial].

## How it works
**Inputs:**
- Grid dimensions: $\text{dim\_x}, \text{dim\_y}, \text{dim\_z}$ (width, height, depth in voxels) [S1, unofficial].
- `points_per_million_voxels`: Number of seed points per million voxels (default: 100) [S1, unofficial].
- `candidate_count`: Number of random candidates generated per point to find the one with maximum distance to existing points (default: 16) [S1, unofficial].

**Outputs:**
- A 1D array `m_data` of size $\text{dim\_x} \times \text{dim\_y} \times \text{dim\_z}$, storing integer labels (indices of the nearest seed point) [S1, unofficial].

**Data Structures:**
- `points`: A list of 3D coordinates $(x, y, z)$ representing the generated seed points.
- `m_data`: A flat array indexed by voxel position. The index for voxel $(x, y, z)$ is calculated as:
  $$ idx = z \cdot (\text{dim\_x} \cdot \text{dim\_y}) + y \cdot \text{dim\_z} + x $$
  [S1, unofficial]

**Steps:**
1. **Calculate Point Count**: Determine the total number of seed points $M$ to generate:
   $$ M = \left\lfloor \frac{\text{dim\_x} \cdot \text{dim\_y} \cdot \text{dim\_z}}{1,000,000.0} \cdot \text{points\_per\_million\_voxels} \right\rfloor $$
   [S1, unofficial]
2. **Generate Poisson-like Point Set**: Construct a set of $M$ points using a rejection-sampling approach to maximize spacing:
   - Initialize an empty list `points`.
   - For $i$ from 0 to $M - 1$:
       - Initialize `max_min_sq_dist` to $-\infty$ and `max_candidate` to null.
       - For $c$ from 0 to `candidate_count` - 1:
           - Generate a random candidate point $p_c = (x_c, y_c, z_c)$ where $x_c \in [0, \text{dim\_x})$, $y_c \in [0, \text{dim\_y})$, $z_c \in [0, \text{dim\_z})$ [S1, unofficial].
           - Compute the squared Euclidean distance from $p_c$ to all existing points $p_j \in \text{points}$ (where $j < i$) [S1, unofficial].
           - Find the minimum squared distance $d_{min}^2 = \min_{j < i} \| p_c - p_j \|^2$ [S1, unofficial].
           - If $d_{min}^2 > \text{max\_min\_sq\_dist}$:
               - Set `max_min_sq_dist` = $d_{min}^2$.
               - Set `max_candidate` = $p_c$.
       - Add `max_candidate` to `points` [S1, unofficial].
3. **Assign Voxel Labels**: For each voxel in the grid:
   - For each voxel $(x, y, z)$:
       - Compute the squared Euclidean distance from $(x, y, z)$ to all points $p_k \in \text{points}$ [S1, unofficial].
       - Find the index $k$ of the point with the minimum squared distance [S1, unofficial].
       - Set `m_data[z * (dim_x * dim_y) + y * dim_z + x]` = $k$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def generate_voronoi_segmentation_volume(dim_x, dim_y, dim_z, points_per_million=100, candidate_count=16):
    # Step 1: Calculate total point count
    total_voxels = dim_x * dim_y * dim_z
    point_count = int((total_voxels / 1_000_000.0) * points_per_million)

    points = []

    # Step 2: Generate Poisson-like point set
    for i in range(point_count):
        max_min_sq_dist = float('-inf')
        max_candidate = None

        for _ in range(candidate_count):
            # Generate random candidate within bounds [0, dim_x), [0, dim_y), [0, dim_z)
            cx = random.uniform(0, dim_x)
            cy = random.uniform(0, dim_y)
            cz = random.uniform(0, dim_z)
            candidate = (cx, cy, cz)

            # Compute squared distance to all existing points p_j where j < i
            min_sq_dist = float('inf')
            for px, py, pz in points:
                dx = cx - px
                dy = cy - py
                dz = cz - pz
                sq_dist = dx*dx + dy*dy + dz*dz
                if sq_dist < min_sq_dist:
                    min_sq_dist = sq_dist

            # Select candidate with maximum minimum distance
            if min_sq_dist > max_min_sq_dist:
                max_min_sq_dist = min_sq_dist
                max_candidate = candidate

        if max_candidate is not None:
            points.append(max_candidate)

    # Step 3: Assign voxel labels
    m_data = [0] * total_voxels

    for z in range(dim_z):
        for y in range(dim_y):
            for x in range(dim_x):
                # Compute squared Euclidean distance to all points
                min_sq_dist = float('inf')
                nearest_idx = -1

                for k, (px, py, pz) in enumerate(points):
                    dx = x - px
                    dy = y - py
                    dz = z - pz
                    sq_dist = dx*dx + dy*dy + dz*dz

                    if sq_dist < min_sq_dist:
                        min_sq_dist = sq_dist
                        nearest_idx = k

                # Store label in flat array using evidence index formula
                idx = z * (dim_x * dim_y) + y * dim_z + x
                m_data[idx] = nearest_idx

    return m_data, points
```

**Edge Cases and Pitfalls:**
- **Performance**: The point generation step has complexity $O(M^2 \cdot C)$ where $M$ is point count and $C$ is candidate count, due to checking distances to all existing points for every candidate [S1, unofficial]. The label assignment step has complexity $O(\text{dim\_x} \cdot \text{dim\_y} \cdot \text{dim\_z} \cdot M)$, which takes a long time for large volumes [S1, unofficial]. The source explicitly notes that an acceleration structure is required to speed up the nearest neighbor search [S1, unofficial].
- **Empty Grids**: If `point_count` is 0 (e.g., very small volume), the point generation loop is skipped, and the label assignment loop will fail to find a nearest neighbor without a guard [G].

## Subtopics

### [Voronoi-based Customization Volume Generation](5278-voronoi-based-customization-volume-generation.md)
Generates a low-resolution 3D customization volume by computing a discrete Voronoi diagram on the GPU, assigning each voxel to its nearest seed point, and subsequently deriving customization parameters via natural neighbor interpolation. It solves the performance bottleneck of calculating position-dependent transfer function parameters for large volume datasets by decoupling the customization resolution from the input data size. Unlike its sibling [Soft Voronoi Decomposition](7634-soft-voronoi-decomposition.md), this method produces a hard segmentation where each voxel belongs exclusively to one Voronoi cell, enabling interactive frame rates through trilinear interpolation of the low-resolution result during rendering. Choose this method when hardware-accelerated, low-resolution segmentation is required for real-time transfer function customization.

### [Soft Voronoi Decomposition](7634-soft-voronoi-decomposition.md)
Soft Voronoi Decomposition is a differentiable spatial partitioning method that decomposes a scene into $N$ regions (Voronoi cells) defined by a set of $N$ sites $\phi \in \mathbb{R}^{N \times 3}$. It solves the problem of creating a smooth, differentiable approximation of a hard Voronoi diagram, allowing gradients to flow to the site positions $\phi$ during training while maintaining spatial coherence. Unlike MLP-based decomposition methods which use softmax activations and suffer from random memory access patterns during integration, Soft Voronoi provides cache-friendly memory access and accelerates inference by ensuring that for any query point $x$, only one rendering head needs to be evaluated in the limit. Choose this method when differentiable spatial partitioning and gradient-based optimization of site positions are required.

## Operating characteristics
- **Time Complexity**: The naive implementation is $O(N^2)$ for point generation (where $N$ is the number of seed points) and $O(V \cdot N)$ for label assignment (where $V$ is the number of voxels) [S1, unofficial]. The source notes that "A better implementation would use an acceleration structure to speed up the nearest neighbor search" and that the label assignment "can take a long time for large volumes" [S1, unofficial].
- **Limitations**: Extremely slow for large volumes or high point densities due to brute-force nearest neighbor search; does not scale well without acceleration structures like KD-trees or spatial hashing [S1, unofficial].
- **When to use**: Suitable for small-to-medium volumes where simplicity is prioritized over performance, or as a baseline for synthetic data generation [S1, unofficial].
- **When not to use**: Unsuitable for large-scale production volumes or real-time applications without significant algorithmic optimization [S1, unofficial].

## Background
The method is implemented in the `max-pio/compressed-segmentation-volumes` repository [S1, unofficial]. It mimics Poisson disk sampling to ensure seed points are well-distributed, avoiding clustering artifacts common in purely random distributions [S1, unofficial].

## Sources
[S1] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
