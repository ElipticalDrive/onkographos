# Adaptive Triangle Resampling
## Overview
Adaptive Triangle Resampling is a dynamic mesh optimization technique used in differentiable rendering to maintain a consistent triangle count while avoiding unnecessary geometry [S1, unofficial]. It solves the problem of inefficient triangle distribution by removing transparent primitives and refining dense regions through iterative edge splitting [S1, unofficial].
## How it works
**Inputs:** A triangle mesh (or soup), a target triangle count $N_{\text{target}}$, a screen-space edge-split threshold $T_{\text{screen}}$ in pixels, and a set of training images with known camera poses [S1, unofficial].
**Outputs:** A resampled triangle mesh with approximately $N_{\text{target}}$ triangles [S1, unofficial].

**Data Structures:**
* **Triangle:** Defined by 3 vertices. Each vertex stores 3 floating-point coordinates $(x, y, z)$, totaling 9 floats per triangle [S1, unofficial].
* **Edge:** Defined by two vertex indices. Length is computed in screen space for splitting decisions [S1, unofficial].
* **Coverage Map:** Tracks which triangles receive pixel coverage in any training image [S1, unofficial].

**Steps:**
1. **Transparency Culling:** Iterate through all triangles. Render each triangle against all training images. Remove any triangle that receives zero pixel coverage in every training image [S1, unofficial].
2. **Edge Splitting Loop:** While the current triangle count $N_{\text{current}} < N_{\text{target}}$:
   a. Identify all edges in the mesh.
   b. Calculate the screen-space footprint for each edge by projecting its endpoints to the image plane and measuring the Euclidean distance in pixels [S1, unofficial].
   c. Find the edge with the maximum screen-space length $L_{\text{max}}$.
   d. If $L_{\text{max}} > T_{\text{screen}}$, split the edge at its midpoint, replacing the affected triangles with new ones to maintain mesh connectivity [S1, unofficial].
   e. Increment $N_{\text{current}}$.
3. **Termination:** Stop when $N_{\text{current}} \approx N_{\text{target}}$ [S1, unofficial].

**Parameters:**
* $N_{\text{target}}$: The desired number of triangles. Typical values depend on the scene and hardware budget [S1, unofficial].
* $T_{\text{screen}}$: The screen-space edge-split threshold in pixels [S1, unofficial].

**Edge Cases and Pitfalls:**
* **Tight Budgets:** In scenes with large spatial extent, a tight triangle budget may cause fine geometric structures (e.g., thin spokes) to be missed because the average screen-space footprint remains too large [S1, unofficial].
* **Remedy:** To recover fine structures, decrease the average screen-space footprint by increasing $N_{\text{target}}$ (e.g., by 4x), halving $T_{\text{screen}}$, and reducing the texture resolution by one subdivision level [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_triangle_resampling(triangles, vertices, target_count, screen_threshold, training_views):
    """
    Resample a mesh to a target triangle count by culling transparent triangles
    and splitting long edges.
    
    Args:
        triangles: List of [v0, v1, v2] vertex index triples.
        vertices: List of [x, y, z] coordinate arrays.
        target_count: Integer, the desired number of triangles.
        screen_threshold: Float, max screen-space edge length in pixels before splitting.
        training_views: List of camera projection matrices and image dimensions.
        
    Returns:
        Updated triangles and vertices lists.
    """
    # Step 1: Transparency Culling
    keep_mask = []
    for tri in triangles:
        has_coverage = False
        for view in training_views:
            # [G] Rasterize triangle to view; check if any pixel is covered
            if rasterize_triangle_has_coverage(tri, vertices, view):
                has_coverage = True
                break
        keep_mask.append(has_coverage)
    
    triangles = [t for t, keep in zip(triangles, keep_mask) if keep]
    
    # Step 2: Iterative Edge Splitting
    while len(triangles) < target_count:
        edges = get_all_edges(triangles)
        if not edges:
            break
            
        max_len = 0.0
        max_edge_idx = -1
        for i, (v0, v1) in enumerate(edges):
            # Project edge endpoints to screen space for each view
            screen_lens = []
            for view in training_views:
                p0_screen = project_to_screen(vertices[v0], view)
                p1_screen = project_to_screen(vertices[v1], view)
                length = math.sqrt((p0_screen[0]-p1_screen[0])**2 + (p0_screen[1]-p1_screen[1])**2)
                screen_lens.append(length)
            current_max = max(screen_lens)
            if current_max > max_len:
                max_len = current_max
                max_edge_idx = i
                
        if max_len > screen_threshold:
            v0, v1 = edges[max_edge_idx]
            mid_idx = len(vertices)
            vertices.append([(vertices[v0][i] + vertices[v1][i]) / 2.0 for i in range(3)])
            
            # Replace triangles sharing the edge with two new triangles
            new_triangles = []
            for tri in triangles:
                if v0 in tri and v1 in tri:
                    # Find the third vertex
                    v2 = [v for v in tri if v != v0 and v != v1][0]
                    new_triangles.append([v0, v1, mid_idx])
                    new_triangles.append([v1, v2, mid_idx])
                else:
                    new_triangles.append(tri)
            triangles = new_triangles
        else:
            # No edge exceeds threshold; split longest anyway to reach target
            v0, v1 = edges[max_edge_idx]
            mid_idx = len(vertices)
            vertices.append([(vertices[v0][i] + vertices[v1][i]) / 2.0 for i in range(3)])
            new_triangles = []
            for tri in triangles:
                if v0 in tri and v1 in tri:
                    v2 = [v for v in tri if v != v0 and v != v1][0]
                    new_triangles.append([v0, v1, mid_idx])
                    new_triangles.append([v1, v2, mid_idx])
                else:
                    new_triangles.append(tri)
            triangles = new_triangles
            
    return triangles, vertices

def rasterize_triangle_has_coverage(tri, vertices, view):
    # [G] Standard differentiable rasterization check
    return True

def project_to_screen(vertex, view):
    # [G] Standard perspective projection
    return [0.0, 0.0]

def get_all_edges(triangles):
    edges = []
    for tri in triangles:
        for i in range(3):
            edges.append((tri[i], tri[(i+1)%3]))
    return edges
```
## Subtopics

### Random Triangle Soup Initialization
An initialization method for synthetic data experiments that generates a random triangle-soup geometry to be refined by adaptive resampling [S1, unofficial]. It is chosen when starting from a non-geometric prior or when testing the robustness of the resampling procedure [S1, unofficial]. It differs from structured initialization by using uniform sampling and random orientation [S1, unofficial].
* **Definition:** Generate a random set of triangles within a bounding box [S1, unofficial].
* **Steps:**
  1. Uniformly sample seed points inside the bounding box (scale typically ranges from 2 to 4) [S1, unofficial].
  2. Place a triangle around each point with a random orientation and a fixed radius of 0.01 [S1, unofficial].
  3. Apply the Adaptive Triangle Resampling procedure (culling and splitting) to refine this soup [S1, unofficial].
* **Parameters:** Triangle radius: 0.01 [S1, unofficial].

## Operating characteristics
* **Time Complexity:** The transparency culling step requires rendering each triangle against all training images, which is $O(N \cdot I)$ where $N$ is the number of triangles and $I$ is the number of images [S1, unofficial]. The splitting loop runs until the target count is reached, requiring edge length calculations and mesh updates [S1, unofficial].
* **Memory Complexity:** The representation uses 9 floating-point numbers per triangle (3 per vertex) [S1, unofficial]. This matches the data footprint of standard 3D Gaussian Splatting variants [S1, unofficial].
* **Strengths:** Ensures a consistent number of triangles, avoiding over-rendering of transparent areas and under-rendering of dense areas [S1, unofficial]. Efficient use of texture resolution by encouraging uniform pixel coverage [S1, unofficial].
* **Limitations:** In extreme cases with large spatial extent and tight triangle budgets, fine geometric structures can be missed [S1, unofficial]. Requires careful tuning of the screen-space threshold and target count to recover these details [S1, unofficial].
* **When to use:** When training differentiable radiance field representations (like MobileNeRF) where triangle count is constrained and transparency culling is beneficial [S1, unofficial].
* **When not to use:** When preserving fine geometric details is critical and the triangle budget is insufficient to represent them at the given screen-space threshold [S1, unofficial].
## Background
Adaptive Triangle Resampling is used in the context of "DiffSoup," a method for direct differentiable rasterization of triangle soup for extreme radiance field simplification [S1, unofficial]. It was introduced in the paper "DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification" [S1, unofficial]. The method is designed to work with MobileNeRF and aims to simplify radiance fields by optimizing the triangle distribution dynamically during training [S1, unofficial].
## Sources
[S1] DiffSoup: Direct Differentiable Rasterization of Triangle Soup for Extreme Radiance Field Simplification, https://doi.org/10.48550/arXiv.2603.27151, fetched 2026-10-30 (unofficial)
