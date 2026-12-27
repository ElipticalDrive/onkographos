# Adaptive Triangle Resampling
## Overview
Adaptive Triangle Resampling is a dynamic mesh optimization technique used in differentiable rendering to maintain a consistent triangle count while avoiding unnecessary geometry [S1]. It solves the problem of inefficient triangle distribution by removing transparent primitives and refining dense regions through iterative edge splitting [S1]. It is specifically designed for triangle-soup radiance field representations like MobileNeRF [S1].
## How it works
**Inputs:** A triangle mesh (or soup), a target triangle count $N_{\text{target}}$, and a set of training images with known camera poses [S1].
**Outputs:** A resampled triangle mesh with approximately $N_{\text{target}}$ triangles [S1].

**Data Structures:**
* **Triangle:** Defined by 3 vertex indices. Each vertex stores 3 floating-point coordinates $(x, y, z)$, totaling 9 floats per triangle [S1].
* **Edge:** Defined by two vertex indices within a triangle. Length is computed to identify the longest edges for splitting [S1].

**Steps:**
1. **Transparency Culling:** Iterate through all triangles. Remove any triangle that receives zero pixel coverage in every training image [S1].
2. **Edge Splitting Loop:** While the current triangle count $N_{\text{current}} < N_{\text{target}}$:
   a. Identify all edges across all triangles.
   b. Compute the length of each edge.
   c. Find the edge with the maximum length.
   d. Split the triangle containing this edge at the midpoint of the longest edge, replacing the original triangle with two new triangles [S1].
   e. Increment $N_{\text{current}}$.
3. **Termination:** Stop when $N_{\text{current}} = N_{\text{target}}$ [S1].

**Parameters:**
* $N_{\text{target}}$: The desired number of triangles. Typical values depend on the scene and hardware budget [S1].

**Edge Cases and Pitfalls:**
* **Tight Budgets:** In scenes with large spatial extent, a tight triangle budget may cause fine geometric structures (e.g., thin spokes) to be missed because the average screen-space footprint remains too large [S1].
* **Remedy:** To recover fine structures, decrease the average screen-space footprint by increasing $N_{\text{target}}$ (e.g., by 4x), halving the screen-space edge-split threshold, and reducing the texture resolution by one subdivision level [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_triangle_resampling(triangles, vertices, target_count, training_views):
    """
    Resample a triangle soup to a target count by culling transparent triangles
    and iteratively splitting the longest edges.
    
    Args:
        triangles: List of [v0, v1, v2] vertex index triples.
        vertices: List of [x, y, z] coordinate arrays.
        target_count: Integer, the desired number of triangles.
        training_views: List of camera projection matrices and image dimensions.
        
    Returns:
        Updated triangles and vertices lists.
    """
    # Step 1: Transparency Culling
    # Remove triangles with zero pixel coverage across all training images [S1]
    valid_triangles = []
    for tri in triangles:
        v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
        has_coverage = False
        for view in training_views:
            # [G] Standard rasterization check: project vertices to screen space,
            # test if any pixel falls inside the triangle
            if rasterize_triangle(v0, v1, v2, view):
                has_coverage = True
                break
        if has_coverage:
            valid_triangles.append(tri)
    triangles = valid_triangles

    # Step 2: Iterative Edge Splitting [S1]
    while len(triangles) < target_count:
        max_len = 0.0
        split_tri_idx = -1
        split_edge_local = -1

        for i, tri in enumerate(triangles):
            for j in range(3):
                v0_idx, v1_idx = tri[j], tri[(j + 1) % 3]
                v0, v1 = vertices[v0_idx], vertices[v1_idx]
                # Compute Euclidean length of the edge
                length = math.sqrt(sum((v0[k] - v1[k])**2 for k in range(3)))
                if length > max_len:
                    max_len = length
                    split_tri_idx = i
                    split_edge_local = j

        if split_tri_idx == -1:
            break

        # Split the triangle along the longest edge [S1]
        tri = triangles[split_tri_idx]
        edge_v0_idx = tri[split_edge_local]
        edge_v1_idx = tri[(split_edge_local + 1) % 3]
        other_v_idx = tri[(split_edge_local + 2) % 3]

        # Create new vertex at midpoint
        new_v = [(vertices[edge_v0_idx][k] + vertices[edge_v1_idx][k]) / 2.0 for k in range(3)]
        new_v_idx = len(vertices)
        vertices.append(new_v)

        # Replace original triangle with two new triangles
        triangles.pop(split_tri_idx)
        triangles.append([edge_v0_idx, edge_v1_idx, new_v_idx])
        triangles.append([edge_v1_idx, other_v_idx, new_v_idx])

    return triangles, vertices

def rasterize_triangle(v0, v1, v2, view):
    # [G] Standard differentiable rasterization: transform vertices to screen space,
    # barycentric test against image grid, return True if any pixel is covered.
    return True
```
## Subtopics

### Random Triangle Soup Initialization
An initialization method for synthetic data experiments that generates a random triangle-soup geometry to be refined by adaptive resampling [S1]. It is used specifically for synthetic data experiments to report baseline results [S1]. It differs from structured initialization by using uniform sampling and random orientation [S1].
* **Definition:** Generate a random set of triangles within a bounding box [S1].
* **Steps:**
  1. Uniformly sample seed points inside the bounding box (scale typically ranges from 2 to 4) [S1].
  2. Place a triangle around each point with a random orientation and a fixed radius of 0.01 [S1].
  3. Apply the Adaptive Triangle Resampling procedure (culling and splitting) to refine this soup [S1].
* **Parameters:** Triangle radius: 0.01 [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** The representation uses 9 floating-point numbers per triangle (3 per vertex) [S1]. This matches the data footprint of standard 3D Gaussian Splatting variants [S1].
* **Strengths:** Ensures a consistent number of triangles, avoiding over-rendering of transparent areas and under-rendering of dense areas [S1]. Efficient use of texture resolution by encouraging uniform pixel coverage [S1].
* **Limitations:** In extreme cases with large spatial extent and tight triangle budgets, fine geometric structures can be missed [S1]. Requires careful tuning of the screen-space threshold and target count to recover these details [S1].
* **When to use:** When training differentiable radiance field representations (like MobileNeRF) where triangle count is constrained and transparency culling is beneficial [S1].
* **When not to use:** When preserving fine geometric details is critical and the triangle budget is insufficient to represent them at the given screen-space threshold [S1].
## Background
Adaptive Triangle Resampling is used in the context of "DiffSoup," a method for direct differentiable rasterization of triangle soup for extreme radiance field simplification [S1]. It was introduced in the paper "DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification" [S1]. The method is designed to work with MobileNeRF and aims to simplify radiance fields by optimizing the triangle distribution dynamically during training [S1].
## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30
